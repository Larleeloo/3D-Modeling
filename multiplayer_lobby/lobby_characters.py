"""
The multiplayer lobby's EARLIER two people (v1): mid-poly versions of the
generic feminine and masculine models, with the lobby's animations and a
wardrobe of new optional cosmetics, exported as one glTF binary each, into
export/v1/. Since the v2 models (Dec 2026) the game's characters are built by
lobby_characters_v2.py, which takes the v2 models as they are and carries this
wardrobe over onto them from export/v1/lobby_<body>.glb: run this script (and
then lobby_characters_v2.py) to change the earlier wardrobe.

What is built, for each body:

  * the body - the generic model's skin with its nose, mouth and the caps
    welded into it, brought down to about half its triangles (the same rig,
    proportions and UVs; the eyelids and the nose's and mouth's seams left as
    made), then cut into regions (body_head, body_chest ... body_feet) so that
    the game can leave out what clothes cover; the nose and mouth are cut back
    out of the head at the end;
  * the face's features, every variant a part the player picks from: eyes in
    17 colours (eyes_<colour>), brows, ears, noses and mouths (brows_arched,
    ears_pointed, nose_button, mouth_heart with its teeth ~1 and tongue ~2);
  * the lobby's 16 animations (lobby_animations.py), on the same rig;
  * the wardrobe, every item a mesh named <slot>_<style>, skinned to the rig:
      clothes made from the body's own surface, cut along planes square to
      the bones (so a sleeve ends in a straight hem), lifted off the skin and
      given a hem: shirts, pants, socks, shoes, underwear;
      hats, glasses, jewellery built round the head, ears, neck and wrists;
      hair: the generic models' hair, rebuilt light;
    each item's object carries "covers" (the body regions it hides) and its
    materials a "tint" (which of the player's colours it takes).

Units: the generic models are 1 unit tall in Blender; the export scales the
armature by 1.70, so the game's units are metres (lobby_animations.py and
the rig's scripts use the same METRES_PER_UNIT).

Each body is also saved as lobby_<body>.blend beside its .glb: the character
as exported, to open in Blender (see README.md for exporting it again).

Run (Blender as a Python module, or blender -b --python ... -- args):
    python lobby_characters.py [feminine|masculine|both] [out_dir] [--fast]
--fast skips the animations (for checking the meshes).
"""

import math
import os
import sys
import time

import bpy  # noqa: I001  (bpy first: as a Python module it brings bmesh and mathutils)
import bmesh
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform
from mathutils.kdtree import KDTree

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import glb_finish  # noqa: E402
import lobby_animations as LA  # noqa: E402
import lobby_textures as TX  # noqa: E402

METRES = 1.70
U = 1.0 / METRES            # a metre, in Blender units
ARM = "Armature.001"
BODY_MESH = {"feminine": "tripo_node_bae24199", "masculine": "tripo_node_f83c536a"}
BODY_RATIO = 0.5            # the body's triangles kept
TEXTURES = os.path.join(HERE, "textures")
EXPORT = os.path.join(HERE, "export", "v1")     # (lobby_characters_v2.py reads it there)

REGIONS = ("head", "chest", "belly", "hips", "groin", "shoulders", "upperarms", "forearms", "hands",
           "thighs_top", "thighs", "shins", "calves", "feet")
TORSO = {"chest", "belly", "hips", "groin"}
HIPS = {"hips", "groin"}
GROIN_DROP = 0.04       # metres below the hips' joint: the groin, always under underwear (and so never drawn)
ARMS = {"shoulders", "upperarms", "forearms", "hands"}
LEGS = {"thighs_top", "thighs", "shins", "calves", "feet"}


def log(*a):
    print("[lobby]", *a, flush=True)


def tris(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def B(name):
    return name if ":" in name or "." in name or name.startswith(("hair_", "jaw", "lip", "tongue")) \
        else "mixamorig:" + name


# ================================================================== the body's frame
class Rig:
    """The armature's rest pose in world space, and the body's own axes there
    (the generic rigs' rest lies on its back: up is not the world's Z)."""

    def __init__(self, arm, posed=False):
        self.arm = arm
        W = arm.matrix_world
        self.W = W
        if posed:
            # (as the armature is posed now: Planted's frame, the model standing)
            self.bones = {b.name: (W @ b.head, W @ b.tail) for b in arm.pose.bones}
        else:
            self.bones = {b.name: (W @ b.head_local, W @ b.tail_local) for b in arm.data.bones}
        feet = (self.head("LeftToeBase") + self.head("RightToeBase")) / 2
        top = self.tail("HeadTop_End") if B("HeadTop_End") in self.bones else self.head("HeadTop_End")
        self.up = (top - feet).normalized()
        if posed and abs(self.up.z) > 0.9:
            # standing, up is the world's: a lean of the head is no tilt of the floor
            self.up = Vector((0.0, 0.0, math.copysign(1.0, self.up.z)))
        lr = self.head("eye.L") - self.head("eye.R")
        self.left = (lr - self.up * lr.dot(self.up)).normalized()
        self.fwd = self.left.cross(self.up).normalized()
        # the ground: the lowest point of the feet's bones, along up
        self.ground = min(self.level(self.tail("LeftToeBase")), self.level(self.head("LeftFoot"))) - 0.012
        self.mid = self.head("Hips")

    def head(self, n):
        return self.bones[B(n)][0].copy()

    def tail(self, n):
        return self.bones[B(n)][1].copy()

    def level(self, p):
        return p.dot(self.up)

    def along(self, n, t):
        h, tl = self.bones[B(n)]
        return h + (tl - h) * t

    def axis(self, n):
        h, tl = self.bones[B(n)]
        return (tl - h).normalized()

    def t_of(self, n, p):
        h, tl = self.bones[B(n)]
        d = tl - h
        return (p - h).dot(d) / max(d.length_squared, 1e-12)

    def local(self, p):
        d = p - self.mid
        return Vector((d.dot(self.left), d.dot(self.fwd), d.dot(self.up)))

    def world(self, x, y, z):
        return self.mid + self.left * x + self.fwd * y + self.up * z


def bone_region(name, t):
    n = name.split(":")[-1]
    if n.endswith("ForeArm"):
        return "forearms"
    if n.endswith("Arm"):
        return "shoulders" if t < 0.40 else "upperarms"
    if "Hand" in n:
        return "hands"
    if n.endswith("UpLeg"):
        return "thighs_top" if t < 0.45 else "thighs"
    if n.endswith("Leg"):
        return "shins" if t < 0.55 else "calves"
    if n.endswith(("Foot", "ToeBase", "Toe_End")):
        return "feet"
    if n in ("Spine2", "LeftShoulder", "RightShoulder"):
        return "chest"
    if n in ("Spine1", "Spine"):
        return "belly"
    if n == "Hips":
        return "hips"
    if n in ("Neck", "Head", "HeadTop_End"):
        return "head"
    return None


def mapped_bone(arm, name):
    """The bone a vertex group counts as: itself, or the nearest bone above it
    that has a region (soft tissue, the face's and the hair's bones)."""
    b = arm.data.bones.get(name)
    while b is not None:
        if bone_region(b.name, 0.0) is not None:
            return b.name
        b = b.parent
    return None


# ================================================================== object plumbing
def collection(name):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
    return c


def show_all_collections():
    def walk(lc):
        lc.exclude = False
        lc.hide_viewport = False
        for ch in lc.children:
            walk(ch)
    walk(bpy.context.view_layer.layer_collection)
    for c in bpy.data.collections:
        c.hide_viewport = False
        c.hide_render = False


def evaluated_mesh(ob, keep=()):
    """ob's mesh with its modifiers applied but the armature (and the masks,
    caches and smoothing made for the sprite renders), in world space."""
    saved = []
    if ob.hide_viewport or ob.hide_get():
        # (a mesh hidden in the viewport is not evaluated: its place would be stale -
        # the masculine model's hair is kept hidden so)
        ob.hide_viewport = False
        ob.hide_set(False)
        bpy.context.view_layer.update()
    for m in ob.modifiers:
        if m.type in ('ARMATURE', 'MASK', 'MESH_CACHE', 'CORRECTIVE_SMOOTH') and m.name not in keep:
            saved.append((m, m.show_viewport))
            m.show_viewport = False
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    me.transform(ob.matrix_world)
    for m, v in saved:
        m.show_viewport = v
    return me


def place(ob, arm):
    """Parent ob to the armature keeping its world transform identity (its
    mesh is in world space), skinned by an armature modifier."""
    ob.parent = arm
    ob.matrix_parent_inverse = arm.matrix_world.inverted()
    ob.matrix_basis = Matrix.Identity(4)
    for m in list(ob.modifiers):
        ob.modifiers.remove(m)
    mod = ob.modifiers.new("Armature", 'ARMATURE')
    mod.object = arm


def new_object(name, me, groups, arm, coll):
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    for g in groups:
        ob.vertex_groups.new(name=g)
    place(ob, arm)
    return ob


def rebuilt(src, name, arm, coll, ratio=1.0):
    """A world-space, modifier-applied copy of src (optionally decimated)."""
    me = evaluated_mesh(src)
    ob = new_object(name, me, [g.name for g in src.vertex_groups], arm, coll)
    if ratio < 1.0:
        decimate(ob, ratio)
    return ob


def decimate(ob, ratio, keep=None):
    """ob's triangles cut to ratio of them; keep: a vertex group (weight 1) left exactly as it is."""
    before = tris(ob)
    m = ob.modifiers.new("Decimate", 'DECIMATE')
    m.ratio = ratio
    m.use_collapse_triangulate = True
    if keep:
        m.vertex_group = keep
        m.invert_vertex_group = True
        m.vertex_group_factor = 1000.0
    ob.modifiers.move(len(ob.modifiers) - 1, 0)
    arm_mod = [x for x in ob.modifiers if x.type == 'ARMATURE']
    for x in arm_mod:
        x.show_viewport = False
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    for x in arm_mod:
        x.show_viewport = True
    ob.modifiers.remove(m)
    old = ob.data
    ob.data = me
    bpy.data.meshes.remove(old)
    log(f"  {ob.name}: {before} -> {tris(ob)} triangles")


def join(objs, name):
    """Join objs into the first (Blender's own join: groups and materials merge)."""
    target = objs[0]
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = target
    with bpy.context.temp_override(active_object=target, object=target, selected_objects=objs,
                                   selected_editable_objects=objs):
        bpy.ops.object.join()
    target.name = name
    return target


def set_weights(ob, bone_weights):
    """Every vertex of ob weighted to the given bones only: {bone: weight}."""
    for g in list(ob.vertex_groups):
        ob.vertex_groups.remove(g)
    idx = list(range(len(ob.data.vertices)))
    for bone, w in bone_weights.items():
        g = ob.vertex_groups.new(name=bone)
        g.add(idx, w, 'REPLACE')


# ================================================================== materials
_images = {}


def image(name):
    if name in _images:
        return _images[name]
    path = os.path.join(TEXTURES, name + ".png")
    if not os.path.exists(path):
        TX.save(name, TEXTURES)
    img = bpy.data.images.load(path, check_existing=True)
    img.name = "lobby_" + name
    has_alpha = name.startswith(("print_", "mesh_"))
    img.file_format = 'PNG' if has_alpha else 'JPEG'
    img.pack()
    _images[name] = img
    return img


def material(name, tex=None, tint=None, color=(1.0, 1.0, 1.0), rough=0.8, metal=0.0, double=True,
             alpha=None, emit=None, emit_strength=0.0, opacity=1.0, scale=(1.0, 1.0)):
    """A Principled material for glTF: base colour (and texture), roughness,
    metal, emission; alpha 'MASK' (a print's cut-out) or 'BLEND' (glass);
    custom property tint = the player's colour it takes."""
    full = "Lobby_" + name
    m = bpy.data.materials.get(full)
    if m is not None:
        return m
    m = bpy.data.materials.new(full)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if tex:
        ti = nt.nodes.new("ShaderNodeTexImage")
        ti.image = image(tex)
        nt.links.new(ti.outputs["Color"], bsdf.inputs["Base Color"])
        if color != (1.0, 1.0, 1.0):
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = 'RGBA'
            mix.blend_type = 'MULTIPLY'
            mix.inputs["Factor"].default_value = 1.0
            nt.links.new(ti.outputs["Color"], mix.inputs["A"])
            mix.inputs["B"].default_value = (*color, 1.0)
            nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        if alpha == 'MASK' and not tex.startswith("mesh_"):
            ti.extension = 'EXTEND'         # (a print: clear past its edges, not repeated; a net repeats)
        if alpha == 'MASK':
            rnd = nt.nodes.new("ShaderNodeMath")
            rnd.operation = 'ROUND'
            nt.links.new(ti.outputs["Alpha"], rnd.inputs[0])
            nt.links.new(rnd.outputs[0], bsdf.inputs["Alpha"])
    if alpha == 'BLEND':
        bsdf.inputs["Alpha"].default_value = opacity
    if emit is not None:
        bsdf.inputs["Emission Color"].default_value = (*emit, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit_strength
    m.use_backface_culling = not double
    if tint:
        m["tint"] = tint
    return m


def mats():
    """The wardrobe's materials, by key."""
    return {
        "jersey": material("Jersey", "jersey", tint="shirt", rough=0.9),
        "jersey2": material("Jersey_Lower", "jersey", tint="pants", rough=0.9),
        "fleece": material("Fleece", "fleece", tint="shirt", rough=0.95),
        "fleece2": material("Fleece_Lower", "fleece", tint="pants", rough=0.95),
        "rib": material("Rib", "rib", tint="shirt", rough=0.95),
        "rib2": material("Rib_Lower", "rib", tint="pants", rough=0.95),
        "denim": material("Denim", "denim", tint="pants", rough=0.85),
        "jacket_body": material("Jacket_Wool", "fleece", tint="shirt", rough=0.9),
        "jacket_sleeve": material("Jacket_Leather", "leather", color=(0.93, 0.91, 0.86), rough=0.55),
        "socks": material("Sock_Knit", "rib", tint="socks", rough=0.95),
        "sock_stripes": material("Sock_Stripes", "stripes_trim", rough=0.95),
        "canvas": material("Sneaker_Canvas", "canvas", tint="shoes", rough=0.85),
        "rubber": material("Sneaker_Sole", "rubber", rough=0.7),
        "rubber_dark": material("Boot_Sole", "rubber", color=(0.16, 0.14, 0.13), rough=0.8),
        "laces": material("Shoe_Laces", None, color=(0.93, 0.93, 0.91), rough=0.9),
        "laces_boot": material("Boot_Laces", None, color=(0.42, 0.28, 0.16), rough=0.85),
        "knit_cuff": material("Hat_Knit_Cuff", "rib", tint="hat", rough=0.95),
        "leather_boot": material("Boot_Leather", "leather", tint="shoes", rough=0.5),
        "under": material("Underwear_Cotton", "jersey", tint="underwear", rough=0.9),
        "under_band": material("Underwear_Band", "rib", color=(0.95, 0.95, 0.95), rough=0.9),
        "print_joystick": material("Print_Joystick", "print_joystick", rough=0.8, alpha='MASK', double=False),
        "print_arcade": material("Print_Arcade", "print_arcade", rough=0.8, alpha='MASK', double=False),
        "print_1up": material("Print_1UP", "print_1up", rough=0.8, alpha='MASK', double=False),
        "knit_hat": material("Hat_Knit", "knit_hat", tint="hat", rough=0.95),
        "cap": material("Cap_Twill", "canvas", tint="hat", rough=0.85),
        "cap_brim": material("Cap_Brim", "canvas", tint="hat", color=(0.85, 0.85, 0.85), rough=0.85),
        "felt": material("Hat_Felt", "fleece", tint="hat", rough=0.95),
        "hat_band": material("Hat_Band", None, color=(0.08, 0.08, 0.09), rough=0.6),
        "phones": material("Headphones_Shell", None, tint="hat", rough=0.35),
        "phones_pad": material("Headphones_Pad", "leather", color=(0.12, 0.12, 0.13), rough=0.7),
        "frame_metal": material("Glasses_Metal", None, tint="glasses", color=(0.9, 0.9, 0.9), rough=0.25, metal=1.0),
        "frame_acetate": material("Glasses_Acetate", None, tint="glasses", rough=0.3),
        "lens_clear": material("Lens_Clear", None, color=(0.85, 0.92, 1.0), rough=0.05, alpha='BLEND',
                               opacity=0.18),
        "lens_dark": material("Lens_Dark", None, color=(0.05, 0.06, 0.08), rough=0.05, alpha='BLEND',
                              opacity=0.85),
        "visor": material("Visor_Neon", None, color=(0.1, 0.9, 1.0), rough=0.1, alpha='BLEND', opacity=0.55,
                          emit=(0.1, 0.9, 1.0), emit_strength=2.0),
        "gold": material("Jewellery", None, tint="jewelry", color=(1.0, 1.0, 1.0), rough=0.2, metal=1.0),
        "gem": material("Jewellery_Gem", None, color=(0.75, 0.05, 0.25), rough=0.05, metal=0.0),
        "watch_face": material("Watch_Face", None, color=(0.05, 0.05, 0.06), rough=0.15,
                               emit=(0.2, 1.0, 0.4), emit_strength=0.6),
        "hair": material("Hair", "hair", tint="hair", rough=0.55),
        # the prize counter's clothes (Larsons-Multiplayer-Game's tokens/Unlockables)
        # glowing ones: their glow (and colour) the wearer's colour made vivid ("<tint>_glow", the game's
        # Avatar.GLOWS): the shader adds emission times the tint
        "tophat": material("Tophat_Satin", None, color=(0.035, 0.035, 0.04), rough=0.3),
        "glow_hat": material("Hat_Glow", None, tint="hat_glow", rough=0.3, emit=(1.0, 1.0, 1.0), emit_strength=2.2),
        "mesh_top": material("Mesh_Top", "mesh_net", tint="shirt_glow", rough=0.45, alpha='MASK',
                             emit=(1.0, 1.0, 1.0), emit_strength=1.3),
        "mesh_bottom": material("Mesh_Bottom", "mesh_net", tint="pants_glow", rough=0.45, alpha='MASK',
                                emit=(1.0, 1.0, 1.0), emit_strength=1.3),
        "glow_band_top": material("Mesh_Band_Top", "rib", tint="shirt_glow", rough=0.6, emit=(1.0, 1.0, 1.0),
                                  emit_strength=1.6),
        "glow_band_bottom": material("Mesh_Band_Bottom", "rib", tint="pants_glow", rough=0.6,
                                     emit=(1.0, 1.0, 1.0), emit_strength=1.6),
        # light-up soles: the game sets each foot's tint ("lights_l", "lights_r") as it comes down
        "lights_l": material("Sole_Lights_L", None, tint="lights_l", rough=0.25, emit=(1.0, 1.0, 1.0),
                             emit_strength=3.5),
        "lights_r": material("Sole_Lights_R", None, tint="lights_r", rough=0.25, emit=(1.0, 1.0, 1.0),
                             emit_strength=3.5),
        "clown_upper": material("Clown_Leather", "leather", tint="shoes", rough=0.28),
        "clown_sole": material("Clown_Sole", "rubber", color=(1.0, 0.80, 0.10), rough=0.6),
        "clown_laces": material("Clown_Laces", None, color=(0.97, 0.97, 0.95), rough=0.9),
        "sheriff": material("Sheriff_Twill", "canvas", tint="shirt", rough=0.85),
        "sheriff_trim": material("Sheriff_Trim", "canvas", tint="shirt", color=(0.80, 0.78, 0.74), rough=0.85),
        "snaps": material("Pearl_Snaps", "snaps_pearl", rough=0.2),
        "felt_ten": material("Hat_Felt_Tall", "fleece", tint="hat", rough=0.9),
    }


# ================================================================== the body
COLLAR_TILT = 22.0      # degrees: a neckline dips this much lower at the front


COLLAR_ABOVE_SHOULDERS = 0.039      # metres: the base of the neck, above the shoulder joints


def collar_plane(rig, lift_m, tilt):
    """A plane round the base of the neck, lift_m metres up, lower at the
    front by tilt degrees; its normal points up (away from the body). The
    base of the neck is found from the shoulder joints (the rigs put the
    neck's joint higher or lower on its neck). Once the neck has been
    measured (neck_fit), the plane tips about the neck's middle rather than
    its joint, and no more than COLLAR_DROP down to the throat: a deep neck
    would otherwise have its crew neck low on the chest."""
    neck = rig.head("Neck")
    base = rig.level(rig.head("LeftArm")) + COLLAR_ABOVE_SHOULDERS * U
    ahead, half = getattr(rig, "neck_fit", None) or (0.0, None)
    t = math.radians(tilt)
    if half:
        t = min(t, math.atan(COLLAR_DROP * U / half))
    centre = neck + rig.fwd * ahead
    co = centre + rig.up * (base - rig.level(centre) + lift_m * U)
    no = (rig.up * math.cos(t) + rig.fwd * math.sin(t)).normalized()
    return co, no


COLLAR_DROP = 0.026     # metres: the most a crew neck dips from the neck's middle to the throat


COLLAR_RADIUS = 0.48    # of the way out from the neck's line to the shoulder joint
# How far beyond the throat and the nape the round the collar follows reaches.
COLLAR_DEPTH = 1.15


def neck_fit(ob, rig):
    """Where the neck meets the collar plane, along the body's middle line:
    how far ahead of the neck's joint its middle is, and half its depth
    there. The joint lies toward the back of the neck, and a neck is deeper
    than it is wide where it meets the chest, so the round the collar
    follows is centred and sized from the mesh itself (kept on the rig)."""
    fit = getattr(rig, "neck_fit", None)
    if fit is not None:
        return fit
    co, no = collar_plane(rig, 0.0, COLLAR_TILT)
    neck_o, ax = rig.head("Neck"), rig.axis("Neck")
    front, back = None, None
    me = ob.data
    for e in me.edges:
        a, b = me.vertices[e.vertices[0]].co, me.vertices[e.vertices[1]].co
        sa, sb = (a - co).dot(no), (b - co).dot(no)
        if (sa > 0) == (sb > 0):
            continue
        p = a + (b - a) * (sa / (sa - sb))
        d = p - neck_o
        d = d - ax * d.dot(ax)
        side, f = d.dot(rig.left), d.dot(rig.fwd)
        if abs(side) > 0.015 * U or abs(f) > 0.25 * U:
            continue
        if f > 0 and (front is None or f < front):
            front = f
        if f < 0 and (back is None or f > back):
            back = f
    if front is None or back is None:
        fit = (0.0, None)
    else:
        fit = ((front + back) / 2, (front - back) / 2)
    rig.neck_fit = fit
    log(f"  the neck at the collar: {(front or 0) * METRES * 100:.1f} cm ahead of its joint, "
        f"{-(back or 0) * METRES * 100:.1f} cm behind")
    return fit


def collar_field(rig, ob):
    """The neckline as a field: g(p) > 0 on the neck above it (above the
    collar plane and within an oval round the neck: COLLAR_RADIUS of the
    way to the shoulders across, just beyond the throat and the nape from
    front to back), < 0 below and round it. Its zero is the line a crew neck
    follows: the plane at the front and back, round the neck's side where
    the shoulders rise. zone(p): whether p is round the base of the neck,
    where g decides."""
    co, no = collar_plane(rig, 0.0, COLLAR_TILT)
    neck_o, ax = rig.head("Neck"), rig.axis("Neck")
    head_o = rig.head("Head")
    arm = rig.head("LeftArm") - neck_o
    r_c = COLLAR_RADIUS * (arm - ax * arm.dot(ax)).length
    ahead, half = neck_fit(ob, rig)
    depth = max(r_c, (half or r_c) * COLLAR_DEPTH)
    centre = neck_o + rig.fwd * ahead

    def radial(p):
        # (in the side's measure: the oval's front-to-back made as round as its width)
        d = p - centre
        d = d - ax * d.dot(ax)
        return math.hypot(d.dot(rig.left), d.dot(rig.fwd) * r_c / depth)

    def g(p):
        return min((p - co).dot(no), r_c - radial(p))

    def zone(p):
        # round the neck, from the top of the chest up to the skull's joint
        return radial(p) < 2.2 * r_c and rig.level(p - co) > -0.08 and rig.level(p - head_o) < 0.006
    return g, zone, (lambda p: (p - co).dot(no))


def split_by_field(bm, g, faces):
    """Split faces along the zero of g: each edge that crosses it split there,
    the two new vertices of a face joined, so that a region ends in a clean line."""
    edges = {e for f in faces for e in f.edges}
    made = set()
    for e in list(edges):
        a, b = e.verts
        ga, gb = g(a.co), g(b.co)
        if (ga > 0) == (gb > 0) or abs(ga - gb) < 1e-12:
            continue
        t = ga / (ga - gb)
        if t < 0.02:
            made.add(a)
        elif t > 0.98:
            made.add(b)
        else:
            _e, v = bmesh.utils.edge_split(e, a, t)
            made.add(v)
    joined = 0
    for f in list({f for v in made for f in v.link_faces}):
        if not f.is_valid:
            continue
        on = [v for v in f.verts if v in made]
        if len(on) == 2 and not any(on[1] in (e.other_vert(on[0]),) for e in on[0].link_edges):
            bmesh.ops.connect_verts(bm, verts=on)
            joined += 1
    return joined


def split_at_collar(ob, rig):
    """The faces round the neck split along the neckline (collar_field), so
    that the chest region ends there in a clean line (a crew neck's edge)."""
    g, zone, _above = collar_field(rig, ob)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    faces = [f for f in bm.faces if zone(f.calc_center_median())]
    n0 = len(bm.faces)
    split_by_field(bm, g, faces)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    log(f"  the collar: {len(bm.faces) - n0} faces more round the neck")
    bm.to_mesh(ob.data)
    bm.free()


def body_regions(ob, rig):
    """Each face's region (by the bone that moves it most, and how far along
    that bone it is), stored as the face attribute 'region' (REGIONS index)."""
    me = ob.data
    arm = rig.arm
    gname = {g.index: g.name for g in ob.vertex_groups}
    mapped = {i: mapped_bone(arm, n) for i, n in gname.items()}
    nv = len(me.vertices)
    wsum = [dict() for _ in range(nv)]
    for v in me.vertices:
        for ge in v.groups:
            b = mapped.get(ge.group)
            if b and ge.weight > 0:
                wsum[v.index][b] = wsum[v.index].get(b, 0.0) + ge.weight
    attr = me.attributes.get("region") or me.attributes.new("region", 'INT', 'FACE')
    collar, round_neck, above_collar = collar_field(rig, ob)
    vals = []
    counts = {}
    for p in me.polygons:
        acc = {}
        for vi in p.vertices:
            for b, w in wsum[vi].items():
                acc[b] = acc.get(b, 0.0) + w
        if not acc:
            r = "head"
        else:
            b = max(acc, key=acc.get)
            r = bone_region(b, rig.t_of(b, p.center)) or "chest"
        if r == "hips" and rig.level(p.center - rig.mid) < -GROIN_DROP * U:
            r = "groin"
        if r in ("head", "chest", "shoulders") and round_neck(p.center):
            # round the neck, the neckline decides: a crew neck's edge is the chest's edge
            if collar(p.center) > 0:
                r = "head"
            elif r == "head" and above_collar(p.center) < 0:
                # (the neck's weight reaches over the shoulders): what else moves it most
                rest = [(w, bone_region(n, rig.t_of(n, p.center))) for n, w in acc.items()]
                rest = [(w, rr) for w, rr in rest if rr not in (None, "head")]
                r = max(rest)[1] if rest else "chest"
        vals.append(REGIONS.index(r))
        counts[r] = counts.get(r, 0) + 1
    attr.data.foreach_set("value", vals)
    log("  regions:", ", ".join(f"{r} {counts.get(r, 0)}" for r in REGIONS))


def face_mask(bm, pred):
    return [f for f in bm.faces if pred(f)]


def keep_faces(bm, keep):
    keep = set(keep)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f not in keep], context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')


def split_regions(src, rig, arm, coll):
    """body_<region> objects, one per region, from the welded, lighter body."""
    out = {}
    for ri, r in enumerate(REGIONS):
        me = src.data.copy()
        bm = bmesh.new()
        bm.from_mesh(me)
        lay = bm.faces.layers.int.get("region")
        keep_faces(bm, [f for f in bm.faces if f[lay] == ri])
        if not bm.faces:
            bm.free()
            bpy.data.meshes.remove(me)
            continue
        bm.to_mesh(me)
        bm.free()
        ob = new_object(f"body_{r}", me, [g.name for g in src.vertex_groups], arm, coll)
        ob["covers"] = ""
        out[r] = ob
    return out


def soften(ob, centre, radius, kernel, passes):
    """The body smoothed round centre (within radius, fading out to it; each
    point averaged with the body within kernel that faces its way): what
    underwear always covers is not modelled in detail, so that it lies flat
    under the thinnest layer."""
    me = ob.data
    co = [v.co.copy() for v in me.vertices]
    nrm = [v.normal.copy() for v in me.vertices]
    near = [i for i, c in enumerate(co) if (c - centre).length < radius + kernel]
    if not near:
        return 0
    kd = KDTree(len(near))
    for k, i in enumerate(near):
        kd.insert(co[i], k)
    kd.balance()
    moved = 0
    for _ in range(passes):
        out = {}
        for i in near:
            fall = 1.0 - (co[i] - centre).length / radius
            if fall <= 0:
                continue
            acc, wsum = Vector(), 0.0
            for q, k, d in kd.find_range(co[i], kernel):
                j = near[k]
                if nrm[j].dot(nrm[i]) < 0.3:
                    continue
                w = 1.0 - (d / kernel) ** 2
                acc += co[j] * w
                wsum += w
            if wsum > 0:
                out[i] = co[i].lerp(acc / wsum, min(1.0, fall * 1.6))
        for i, c in out.items():
            co[i] = c
        moved = len(out)
        kd = KDTree(len(near))
        for k, i in enumerate(near):
            kd.insert(co[i], k)
        kd.balance()
    for i in near:
        me.vertices[i].co = co[i]
    me.update()
    return moved


def soften_covered(ob, rig, body):
    """The groin (and, on the feminine body, the nipples: always under an
    undershirt or a top) smoothed flat, so nothing shows through clothes."""
    groin = rig.mid - rig.up * (0.10 * U) + rig.fwd * (0.05 * U)
    n = soften(ob, groin, 0.10 * U, 0.045 * U, 6)
    log(f"  softened the groin: {n} vertices")
    if True:
        me = ob.data
        for sgn in (1, -1):
            # the breast's tip: the furthest forward of the chest, on this side
            pts = [v.co for v in me.vertices
                   if 0.02 * U < (v.co - rig.mid).dot(rig.left) * sgn < 0.16 * U
                   and 0.20 * U < (v.co - rig.mid).dot(rig.up) < 0.42 * U]
            if not pts:
                continue
            tip = max(pts, key=lambda c: (c - rig.mid).dot(rig.fwd))
            n = soften(ob, tip, 0.03 * U, 0.018 * U, 4 if body == "feminine" else 2)
            log(f"  softened the nipple ({'left' if sgn > 0 else 'right'}): {n} vertices")


def build_body(body, rig, arm, coll):
    """The welded, decimated body: the template the clothes are cut from (and, once they are
    made, cut into the cells the game draws: body_cells)."""
    skin = bpy.data.objects[BODY_MESH[body]]
    parts = [skin]
    for n in ("Nose_Straight", "Mouth_Full", "Body_Caps"):
        o = bpy.data.objects.get(n)
        if o is not None:
            parts.append(o)
    copies = [rebuilt(o, o.name + "_lobby", arm, coll) for o in parts]
    # the nose and the mouth: welded in while the clothes are made (the head closed), cut back out of the
    # head at the end (face_holes), where whichever of their variants is worn closes it
    _FACE_PART.clear()
    for c in copies:
        if c.name.startswith(("Nose_", "Mouth_")):
            bm = bmesh.new()
            bm.from_mesh(c.data)
            for v in bm.verts:
                _FACE_PART.setdefault("pts", []).append(v.co.copy())
                if v.is_boundary:
                    _FACE_PART.setdefault("rim", []).append(v.co.copy())
            bm.free()
    whole = join(copies, "body_template")
    bm = bmesh.new()
    bm.from_mesh(whole.data)
    n0 = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    log(f"  welded the nose, mouth and caps in: {n0 - len(bm.verts)} vertices merged")
    bm.to_mesh(whole.data)
    bm.free()
    keep_face(whole, rig)
    decimate(whole, BODY_RATIO, keep="keep_face")
    soften_covered(whole, rig, body)
    split_at_collar(whole, rig)
    body_regions(whole, rig)
    return whole


_FACE_PART = {}          # the nose's and mouth's vertices ("pts") and their seams ("rim"), as made
EYE_KEEP = 0.024         # metres round each eye's centre left as made (the lids must meet in a blink)


def part_tree(key):
    pts = _FACE_PART.get(key, [])
    kd = KDTree(len(pts))
    for i, p in enumerate(pts):
        kd.insert(p, i)
    kd.balance()
    return kd, len(pts)


def keep_face(ob, rig):
    """The vertex group "keep_face": what the decimation must leave exactly as made - the nose and the
    mouth with a ring round them (every variant of each closes the head along the same seam) and the
    eyelids."""
    me = ob.data
    kd, n = part_tree("pts")
    nb = [[] for _ in me.vertices]
    for e in me.edges:
        a, b = e.vertices
        nb[a].append(b)
        nb[b].append(a)
    keep = {v.index for v in me.vertices if n and kd.find(v.co)[2] < 1e-6}
    for _ in range(2):
        keep |= {j for i in list(keep) for j in nb[i]}
    eyes = [rig.head("eye.L"), rig.head("eye.R")]
    r = EYE_KEEP * U
    keep |= {v.index for v in me.vertices if min((v.co - c).length for c in eyes) < r}
    g = ob.vertex_groups.get("keep_face") or ob.vertex_groups.new(name="keep_face")
    g.add(sorted(keep), 1.0, 'REPLACE')
    log(f"  {len(keep)} vertices of the face kept as made (the nose's and mouth's seams, the eyelids)")


def face_holes(objs):
    """The nose and the mouth cut out of the head (the faces whose corners are all theirs, one at least
    inside their seam): the variant worn fills the hole."""
    kd, n = part_tree("pts")
    rim, m = part_tree("rim")
    if not n:
        return
    for ob in objs:
        if game_item(ob.name) != "body_head":
            continue
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        part = {v for v in bm.verts if kd.find(v.co)[2] < 1e-6}
        inner = {v for v in part if not m or rim.find(v.co)[2] > 1e-6}
        gone = [f for f in bm.faces if all(v in part for v in f.verts) and any(v in inner for v in f.verts)]
        if gone:
            bmesh.ops.delete(bm, geom=gone, context='FACES')
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
            bm.to_mesh(ob.data)
            log(f"  {ob.name}: the nose and mouth cut out ({len(gone)} faces)")
        bm.free()


def game_item(name):
    """What the game calls the item a part belongs to (its name up to a ~ or an @)."""
    for ch in "~@":
        name = name.split(ch)[0]
    return name


def without_lids(ob):
    """A brow that stays put in a blink: its share of the eyelids' bones (the face rig weighted the
    brows' shell from the skin under it, lids and all) given to the head."""
    lids = {g.index for g in ob.vertex_groups if g.name.startswith(("lid_up", "lid_lo"))}
    head = next((g for g in ob.vertex_groups if g.name.endswith("Head")), None)
    if not lids or head is None:
        return
    moved = 0
    for v in ob.data.vertices:
        w = sum(ge.weight for ge in v.groups if ge.group in lids)
        if w <= 0:
            continue
        for gi in lids:
            ob.vertex_groups[gi].remove([v.index])
        head.add([v.index], w, 'ADD')
        moved += 1
    log(f"  {ob.name}: {moved} vertices no longer follow the eyelids")


BLINK_UP, BLINK_LO = 58.0, 10.0   # the face rig's Pose_Blink: the upper and lower lids' turns (degrees)
BROW_GAP = 0.001         # metres below a brow's lowest drawn hair where the upper lid has let go of the skin
LID_FADE = 0.003         # metres over which it lets go (the lid above the fold must still come down over the eye)
LID_CLEAR = 0.0008       # metres the shut upper lid keeps in front of the (shrunk) eye
BROW_BIN = 0.002         # metres: the brows' lowest hair is found in strips this wide across the face
BROW_REACH = 4           # strips past a brow's end that still take its lowest hair as theirs
LID_SEEN_TURN = 30.0     # degrees: the most a lid normal that shows with the eye open is turned for the shut lid


def drawn_brow(ob, threshold=0.25):
    """The vertices of a brow's shell under its drawn hairs (the shell is a patch of the face whose
    texture is clear but for the hairs)."""
    img = None
    for m in ob.data.materials:
        for nd in (m.node_tree.nodes if m and m.node_tree else ()):
            if nd.type == 'TEX_IMAGE' and nd.image is not None:
                img = nd.image
    if img is None or not ob.data.uv_layers or not img.size[0]:
        return set(range(len(ob.data.vertices)))
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    alpha = px.reshape(h, w, 4)[:, :, 3]
    uv = ob.data.uv_layers.active.data
    drawn = set()
    for p in ob.data.polygons:
        uvs = [Vector(uv[li].uv) for li in p.loop_indices]
        cu = sum(uvs, Vector((0.0, 0.0))) / len(uvs)
        for u in uvs + [cu] + [(a + cu) / 2 for a in uvs]:
            if alpha[min(h - 1, max(0, int(u.y * h))), min(w - 1, max(0, int(u.x * w)))] > threshold:
                drawn.update(p.vertices)
                break
    return drawn


def lids_below_brows(template, face, rig):
    """The upper lids let go of the skin below the brows. The face rig's lids pull on the skin nearly
    up to the brows, so in a blink the skin there came forward over the brows (which stay put, see
    without_lids): a lid's weight now fades out between LID_FADE + BROW_GAP and BROW_GAP below the
    lowest drawn hair of any brow over each point, its share given to the head; and none is left on
    the corners of the skin's faces under the hairs (a face reaching from under a brow down to the
    lid, near the nose, still came forward over the brow's end)."""
    head = next((g for g in template.vertex_groups if g.name.endswith("Head")), None)
    if head is None:
        return
    W = template.matrix_world
    me = template.data
    skin = BVHTree.FromPolygons([W @ v.co for v in me.vertices], [tuple(p.vertices) for p in me.polygons])
    step = BROW_BIN * U
    hairs = []                       # points of the brows' drawn hairs, in the world
    for name, ob in face.items():
        if not name.startswith("brows_"):
            continue
        Wb, drawn = ob.matrix_world, drawn_brow(ob)
        hairs += [Wb @ ob.data.vertices[i].co for i in drawn]
        hairs += [Wb @ p.center for p in ob.data.polygons if all(i in drawn for i in p.vertices)]
    under = set()
    for q in hairs:
        i = skin.find_nearest(q)[2]
        if i is not None:
            under.update(me.polygons[i].vertices)
    for side in "LR":
        g = template.vertex_groups.get(f"lid_up.{side}")
        if g is None:
            continue
        c = rig.head(f"eye.{side}")
        floor = {}
        for q in hairs:
            p = q - c
            k = round(p.dot(rig.left) / step)
            floor[k] = min(floor.get(k, math.inf), p.dot(rig.up))
        moved = 0
        for v in me.vertices:
            w = next((e.weight for e in v.groups if e.group == g.index), 0.0)
            if w <= 0:
                continue
            if v.index in under:
                g.remove([v.index])
                head.add([v.index], w, 'ADD')
                moved += 1
                continue
            p = W @ v.co - c
            k = round(p.dot(rig.left) / step)
            f = min(floor.get(k + d, math.inf) for d in (-1, 0, 1))
            if f == math.inf:
                # past a brow's end (towards the nose, where the lid pulls highest): the nearest strip's
                near = [(abs(d), floor[k + d]) for d in range(-BROW_REACH, BROW_REACH + 1) if k + d in floor]
                if not near:
                    continue
                f = min(near)[1]
            t = min(1.0, max(0.0, (p.dot(rig.up) - (f - (BROW_GAP + LID_FADE) * U)) / (LID_FADE * U)))
            keep = 1.0 - t * t * (3 - 2 * t)
            if keep >= 1.0:
                continue
            g.add([v.index], w * keep, 'REPLACE')
            head.add([v.index], w * (1.0 - keep), 'ADD')
            moved += 1
        log(f"  lid_up.{side}: lets go of {moved} vertices of skin below the brows")


def eyes_behind_lids(made, template, face, rig, arm):
    """The eyes drawn smaller while the lids are shut, behind them. The lids turn on the eye's centre,
    nearer to it than the front of the eye (its cornea stands out past them), so they shut behind the
    eye's front and it showed through. By then the eye is hidden, so shrinking it about its centre (as
    the lids close the last of the way) cannot be seen. Scale keys on the eye bones, in every action,
    from the upper lid's turn."""
    eye = next((ob for n, ob in face.items() if n.startswith("eyes_")), None)
    if not made or eye is None:
        return
    We, W = eye.matrix_world, template.matrix_world
    pts = [We @ v.co for v in eye.data.vertices]
    for side in "LR":
        g = template.vertex_groups.get(f"lid_up.{side}")
        if g is None or f"eye.{side}" not in arm.pose.bones:
            continue
        c = rig.head(f"eye.{side}")
        near = [p - c for p in pts if (p - c).length < 0.03 * U]
        r_eye = max((d.length for d in near), default=0.0)
        front = [d for d in near if d.dot(rig.fwd) > 0.8 * r_eye]          # the cornea
        span = max((abs(d.dot(rig.left)) for d in front), default=0.0) + 0.001 * U
        r_lid = min(((W @ v.co - c).length for v in template.data.vertices
                     if (W @ v.co - c).dot(rig.fwd) > 0 and abs((W @ v.co - c).dot(rig.left)) < span
                     and any(e.group == g.index and e.weight > 0.8 for e in v.groups)), default=r_eye)
        small = min(1.0, (r_lid - LID_CLEAR * U) / max(r_eye, 1e-9))
        log(f"  eye.{side}: stands {(r_eye - r_lid) / U * 1000:.1f} mm out past its lid; "
            f"drawn {small:.2f} of its size while shut")
        if small >= 1.0:
            continue
        path = f'pose.bones["lid_up.{side}"].rotation_euler'
        pb = arm.pose.bones[f"eye.{side}"]
        for act in made.values():
            rot = next((fc for fc in LA.fcurves(act) if fc.data_path == path and fc.array_index == 0), None)
            if rot is None:
                continue
            LA.use(arm, act)
            for f in sorted({round(k.co[0]) for k in rot.keyframe_points}):
                shut = min(1.0, max(0.0, -rot.evaluate(f) / math.radians(BLINK_UP)))
                t = min(1.0, max(0.0, (shut - 0.4) / 0.5))
                pb.scale = (1.0 - (1.0 - small) * t * t * (3 - 2 * t),) * 3
                pb.keyframe_insert("scale", frame=f, group=pb.name)
            for fc in LA.fcurves(act):
                if fc.data_path == f'pose.bones["eye.{side}"].scale':
                    for k in fc.keyframe_points:
                        k.interpolation = 'LINEAR'
    # back to the rest pose, unanimated, for what is made after
    arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()


def lid_normals(objs, face, rig, arm):
    """The lids' skin given the normals of its shut shape. The game turns a vertex's normal with its
    bones, as it moves it, so the upper lid (stretched down over the eye from its fold, its weights
    falling away towards the brow) was shaded as though it faced the way its bones had turned it: down
    and unlit, a dark band across every shut eye. Each lid vertex now has the normal that its bones turn
    into the shut skin's own, as far as its weight goes; where the skin shows with the eye open (the
    eye's corners) it is turned by LID_SEEN_TURN degrees at most."""
    heads = [o for o in objs if game_item(o.name) == "body_head"
             and any(g.name.startswith("lid_") for g in o.vertex_groups)]
    if not heads:
        return
    bones = {b.name for b in arm.data.bones}
    if arm.animation_data:
        arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    # how much of each lid vertex shows with the eyes open: rays from it towards cameras round the front
    dg = bpy.context.evaluated_depsgraph_get()
    firsts = {}
    for name, ob in face.items():
        firsts.setdefault(name.split("_")[0], ob)
    trees = []
    for ob in heads + [firsts[k] for k in ("eyes", "nose") if k in firsts]:
        e = ob.evaluated_get(dg)
        me = e.to_mesh()
        trees.append(BVHTree.FromPolygons([ob.matrix_world @ v.co for v in me.vertices],
                                          [tuple(p.vertices) for p in me.polygons]))
        e.to_mesh_clear()
    looks = []
    for yaw in (-40.0, 0.0, 40.0):
        for pitch in (-10.0, 20.0):
            d = Matrix.Rotation(math.radians(yaw), 3, rig.up) @ rig.fwd
            looks.append((Matrix.Rotation(math.radians(pitch), 3, d.cross(rig.up)) @ d).normalized())
    seen = {}
    for ob in heads:
        lid = {g.index for g in ob.vertex_groups if g.name.startswith("lid_")}
        W, N3 = ob.matrix_world, ob.matrix_world.to_3x3().inverted().transposed()
        for v in ob.data.vertices:
            if not any(e.group in lid and e.weight > 0.02 for e in v.groups):
                continue
            n = (N3 @ v.normal).normalized()
            o = W @ v.co + n * (0.0003 * U)
            seen[ob.name, v.index] = sum(1 for d in looks if d.dot(n) > 0.05 and all(
                t.ray_cast(o, d, 0.08 * U)[0] is None for t in trees)) / len(looks)
    # the shut pose (the face rig's Pose_Blink) and each bone's turn from rest, in the world
    for side in "LR":
        for name, deg in ((f"lid_up.{side}", -BLINK_UP), (f"lid_lo.{side}", BLINK_LO)):
            pb = arm.pose.bones.get(name)
            if pb is not None:
                pb.rotation_mode = 'XYZ'
                pb.rotation_euler = (math.radians(deg), 0.0, 0.0)
    bpy.context.view_layer.update()
    Wa = arm.matrix_world
    turn = {pb.name: (Wa @ pb.matrix @ pb.bone.matrix_local.inverted() @ Wa.inverted()).to_3x3()
            for pb in arm.pose.bones}
    dg = bpy.context.evaluated_depsgraph_get()
    turned = 0
    for ob in heads:
        me = ob.data
        inner = {i for i, m in enumerate(me.materials) if m and m.name.startswith(("Body_Socket", "Mouth_Inside"))}
        e = ob.evaluated_get(dg)
        em = e.to_mesh()
        shut = {}                     # the shut skin's normal at each vertex (its socket's faces apart)
        for p in em.polygons:
            if p.material_index not in inner:
                for i in p.vertices:
                    shut[i] = shut.get(i, Vector()) + p.normal * p.area
        e.to_mesh_clear()
        W3 = ob.matrix_world.to_3x3()
        names = {g.index: g.name for g in ob.vertex_groups}
        normals = [Vector(c.vector) for c in me.corner_normals]
        want = {}
        for i, s in shut.items():
            gs = sorted(((x.weight, names[x.group]) for x in me.vertices[i].groups
                         if names[x.group] in bones and x.weight > 0), reverse=True)[:4]   # as exported
            tot = sum(w for w, _ in gs)
            k = sum(w for w, n in gs if n.startswith("lid_")) / tot if tot > 0 else 0.0
            if k < 0.02 or s.length == 0:
                continue
            M = Matrix(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
            for w, n in gs:
                M += turn[n] * (w / tot)
            back = (W3.inverted() @ (M.inverted() @ (W3 @ s).normalized())).normalized()
            vis = seen.get((ob.name, i), 0.0)
            cap = math.pi if vis <= 1 / 6 else math.radians(LID_SEEN_TURN) if vis >= 0.5 else \
                math.radians(LID_SEEN_TURN) + (math.pi - math.radians(LID_SEEN_TURN)) * (0.5 - vis) / (0.5 - 1 / 6)
            want[i] = (back, min(1.0, k / 0.5), cap)
        for p in me.polygons:
            if p.material_index in inner:
                continue
            for li in p.loop_indices:
                got = want.get(me.loops[li].vertex_index)
                if got is None:
                    continue
                back, k, cap = got
                r = normals[li].normalized()
                n = (r * (1.0 - k) + back * k).normalized()
                a = r.angle(n, 0.0)
                normals[li] = r.slerp(n, cap / a) if a > cap else n
                turned += 1
        me.normals_split_custom_set(normals)
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    log(f"  the lids: {turned} corners given the shut skin's normals "
        f"({sum(1 for x in seen.values() if x > 1 / 6)} of {len(seen)} vertices show with the eyes open)")


# The face: every variant of each feature, a part of its own (the game draws the one chosen). The eyes in
# each colour the generic model has; three brows (tinted by the hair's colour), ears, noses and mouths (a
# mouth's teeth and tongue are its cells ~1 and ~2).
EYE_COLOURS = ("Hazel", "Brown", "Black", "Auburn", "Copper", "HoneyBlonde", "Emerald", "Mint", "GreenOmbre",
               "IceBlue", "RoyalBlue", "ElectricBlue", "VioletOmbre", "Pink", "CherryRed", "AmberSlit", "Platinum")
FEATURES = {"brows": ("Arched", "Soft", "Thin"), "ears": ("Round", "Pointed", "Elven"),
            "nose": ("Straight", "Button", "Aquiline"), "mouth": ("Full", "Wide", "Heart")}


def build_face(body, arm, coll):
    """Every variant of the eyes, brows, ears, nose and mouth, lighter."""
    obj = bpy.data.objects.get
    picks = {}
    for c in EYE_COLOURS:
        picks[f"eyes_{c.lower()}"] = ([o for o in bpy.data.objects if o.name.startswith(f"Eye_{c}.")], 0.30)
    for v in FEATURES["brows"]:
        picks[f"brows_{v.lower()}"] = ([obj(f"Brows_{v}")], 0.6)
    for v in FEATURES["ears"]:
        picks[f"ears_{v.lower()}"] = ([obj(f"Ears_{v}")], 0.35)
    for v in FEATURES["nose"]:
        picks[f"nose_{v.lower()}"] = ([obj(f"Nose_{v}")], 1.0)          # (whole: its seam is the head's)
    for v in FEATURES["mouth"]:
        picks[f"mouth_{v.lower()}"] = ([obj(f"Mouth_{v}")], 1.0)
        picks[f"mouth_{v.lower()}~1"] = ([obj(f"Teeth_Upper_{v}"), obj(f"Teeth_Lower_{v}")], 0.3)
        picks[f"mouth_{v.lower()}~2"] = ([obj(f"Tongue_{v}")], 1.0)
    out = {}
    for name, (srcs, ratio) in picks.items():
        srcs = [s for s in srcs if s is not None]
        if not srcs:
            log(f"  {name}: nothing to build it from")
            continue
        copies = [rebuilt(s, s.name + "_lobby", arm, coll) for s in srcs]
        ob = join(copies, name) if len(copies) > 1 else copies[0]
        ob.name = name
        if ratio < 1:
            decimate(ob, ratio)
        if name.startswith("brows_"):
            without_lids(ob)
        ob["covers"] = ""
        out[name] = ob
    return out


# ================================================================== clothes from the body's surface
# A garment is cut from the body's own surface (so it carries the body's weights and moves with it),
# lifted off it, let out where it is not meant to be tight, and given a hem. Where it covers the skin
# by more than a margin from its edges, that skin is cut away into cells of the body the game leaves
# out while it is worn (body_cells); a garment worn over another hides the inner one there the same way
# (garment_cells) and keeps clear of it near its own edges, where both are seen. What is worn over what
# is fixed (LAYERS): underwear, undershirts, leggings, socks, shoes, trousers, tops.
def region_set(names):
    return {REGIONS.index(r) for r in names}


def cut_plane(bm, co, no, restrict):
    """Split the faces restrict(face) picks by the plane (co, no) and delete
    those of them on the side no points to."""
    flag = bm.faces.layers.int.get("cut") or bm.faces.layers.int.new("cut")
    for f in bm.faces:
        f[flag] = 1 if restrict(f) else 0
    faces = [f for f in bm.faces if f[flag]]
    if not faces:
        return
    edges = {e for f in faces for e in f.edges}
    verts = {v for f in faces for v in f.verts}
    bmesh.ops.bisect_plane(bm, geom=list(verts) + list(edges) + faces, plane_co=co, plane_no=no, dist=1e-7)
    gone = [f for f in bm.faces if f[flag] and (f.calc_center_median() - co).dot(no) > 0]
    bmesh.ops.delete(bm, geom=gone, context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')


def field_cut(bm, g, restrict):
    """Split the faces restrict(face) picks along the zero of g and delete those where g > 0."""
    faces = [f for f in bm.faces if restrict(f)]
    if not faces:
        return
    split_by_field(bm, g, faces)
    gone = [f for f in bm.faces if restrict(f) and g(f.calc_center_median()) > 0]
    bmesh.ops.delete(bm, geom=gone, context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')


def side_of(rig, p):
    return "Left" if (p - rig.mid).dot(rig.left) > 0 else "Right"


class Cut:
    """One line a garment was cut along: dist(p) > 0 on the side cut away (a plane's signed distance,
    or a field's value), the faces it applied to, and the kind of edge it leaves: "tight" (a collar, a
    waistband, a cuff: held against the skin) or "free" (a hem that hangs)."""

    def __init__(self, dist, restrict, kind):
        self.dist, self.restrict, self.kind = dist, restrict, kind


def plane_dist(co, no):
    return lambda p: (p - co).dot(no)


def neck_centre(rig):
    """The middle of the neck where it meets the chest (the collar's middle)."""
    ahead = (getattr(rig, "neck_fit", None) or (0.0, None))[0]
    centre = rig.head("Neck") + rig.fwd * ahead
    base = rig.level(rig.head("LeftArm")) + COLLAR_ABOVE_SHOULDERS * U
    return centre + rig.up * (base - rig.level(centre))


def scoop_field(rig, depth_m, tilt, radius):
    """A scoop neckline as a field (> 0 cut away): above a plane depth_m below the collar's middle,
    tipped tilt degrees lower at the front, and within radius (of the way out to the shoulder joints)
    of the neck's line - the straps beyond it go on over the shoulders. The corners rounded."""
    mid = neck_centre(rig)
    t = math.radians(tilt)
    no = (rig.up * math.cos(t) + rig.fwd * math.sin(t)).normalized()
    co = mid - rig.up * depth_m * U
    ax = rig.axis("Neck")
    arm = rig.head("LeftArm") - rig.head("Neck")
    r = radius * (arm - ax * arm.dot(ax)).length
    k = 0.025 * U

    def g(p):
        d = p - mid
        d = d - rig.up * d.dot(rig.up)
        a = (p - co).dot(no)
        b = r - math.hypot(d.dot(rig.left), d.dot(rig.fwd) * 0.55)
        h = max(k - abs(a - b), 0.0) / k
        return min(a, b) - h * h * k / 4
    return g


def expand_cut(c, rig):
    """The cuts a spec names by a word, as plain cuts: armholes, a scoop, a crop's hem, a bandeau's band."""
    kind = c[0]
    if kind == "armhole":
        edge = c[1] if len(c) > 1 else "tight"
        out = []
        for side, sgn in (("Left", 1), ("Right", -1)):
            co = rig.head(side + "Arm") - rig.left * sgn * 0.012 - rig.up * 0.006
            no = (rig.left * sgn * 0.85 + rig.up * 0.53).normalized()
            out.append(("plane", co, no, ["chest", "shoulders", "belly", "upperarms"], edge))
        return out
    if kind == "scoop":
        depth, tilt, radius = c[1], c[2], c[3]
        return [("field", scoop_field(rig, depth, tilt, radius), ["chest", "shoulders", "belly", "head"], "tight"),
                ("neck", -0.02, 0.0)]
    if kind == "crop":
        depth, edge = c[1], (c[2] if len(c) > 2 else "free")
        co = rig.head("Spine2") - rig.up * depth
        return [("plane", co, -rig.up, ["chest", "belly", "hips", "groin"], edge)]
    if kind == "band":
        # from under the bust (about 10 cm below the chest's joint) to over its top
        lo = rig.head("Spine2") - rig.up * 0.060
        hi = rig.head("LeftArm") - rig.up * 0.016
        return [("plane", lo, -rig.up, ["chest", "belly", "hips"], "tight"),
                ("plane", hi, rig.up, ["chest", "belly", "head", "shoulders"], "tight")]
    return [c]


def apply_cuts(bm, rig, cuts):
    """The cuts applied, in order; the lines made (one list per cut: one Cut per side for a limb's)."""
    reg = bm.faces.layers.int.get("region")
    arm_idx, leg_idx, torso_idx = region_set(ARMS), region_set(LEGS), region_set(TORSO)
    made = []
    for c in cuts:
        kind, a = c[0], list(c[1:])
        edge = "tight"
        if a and isinstance(a[-1], str) and a[-1] in ("tight", "free"):
            edge = a.pop()
        lines = []
        if kind in ("arm", "forearm", "thigh", "leg", "thigh_tilt"):
            t = a[0]
            bone = {"arm": "Arm", "forearm": "ForeArm", "thigh": "UpLeg", "thigh_tilt": "UpLeg", "leg": "Leg"}[kind]
            pool = arm_idx if kind in ("arm", "forearm") else (leg_idx | region_set(["hips", "groin"])
                                                               if kind == "thigh_tilt" else leg_idx)
            for side in ("Left", "Right"):
                co = rig.along(side + bone, t)
                no = rig.axis(side + bone)
                sgn = 1 if side == "Left" else -1
                if kind == "thigh_tilt":
                    # a brief's leg: high over the hip at the front and side, low round the seat
                    tilt = math.radians(a[1])
                    no = (no * math.cos(tilt) + rig.fwd * math.sin(tilt)).normalized()
                    restrict = (lambda f, side=side, pool=pool, sgn=sgn: f[reg] in pool
                                and (f.calc_center_median() - rig.mid).dot(rig.left) * sgn > 0.004 * U)
                else:
                    if len(a) > 1 and a[1] == "below":       # keep the far side (a sock's top)
                        no = -no
                    restrict = (lambda f, side=side, pool=pool: f[reg] in pool
                                and side_of(rig, f.calc_center_median()) == side)
                cut_plane(bm, co, no, restrict)
                lines.append(Cut(plane_dist(co, no), restrict, edge))
        elif kind == "brief_leg":
            # (t down the thigh, tilt forward, the gusset's half width in metres, tilt out): the plane tipped
            # forward (high at the front, low round the seat) and out (high over the hip, down along the
            # groin's crease), but never nearer the middle than the gusset's edge - so the briefs go on down
            # between the legs; the corner rounded
            t, tilt, half = a[0], math.radians(a[1]), a[2] * U
            out_tilt = math.radians(a[3]) if len(a) > 3 else 0.0
            pool = leg_idx | region_set(["hips", "groin"])
            k = 0.02 * U
            # (the gusset ends where the groin does, between the legs: the inner thighs below it are cut)
            groin = REGIONS.index("groin")
            crotch = min((rig.level(v.co) for f in bm.faces if f[reg] == groin for v in f.verts),
                         default=rig.level(rig.mid) - 0.08 * U) - 0.004 * U
            for side in ("Left", "Right"):
                sgn = 1 if side == "Left" else -1
                co = rig.along(side + "UpLeg", t)
                no = (rig.axis(side + "UpLeg") + rig.fwd * math.tan(tilt)
                      + rig.left * sgn * math.tan(out_tilt)).normalized()

                def g(p, co=co, no=no, sgn=sgn):
                    a_ = (p - co).dot(no)
                    b_ = max((p - rig.mid).dot(rig.left) * sgn - half, crotch - rig.level(p))
                    h = max(k - abs(a_ - b_), 0.0) / k
                    return min(a_, b_) - h * h * k / 4
                restrict = (lambda f, pool=pool, sgn=sgn: f[reg] in pool
                            and (f.calc_center_median() - rig.mid).dot(rig.left) * sgn > 0)
                field_cut(bm, g, restrict)
                lines.append(Cut(g, restrict, edge))
        elif kind == "neck":
            # (lift m above the collar, tilt): only the head's faces - the chest under a
            # top ends at the collar and stays whole
            only_head = region_set(["head"])
            if a[0] <= 0.001:
                # at the collar or below it: the head's region ends on the collar line already
                bmesh.ops.delete(bm, geom=[f for f in bm.faces if f[reg] in only_head], context='FACES')
                bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
            else:
                co, no = collar_plane(rig, a[0], a[1])
                restrict = (lambda f: f[reg] in only_head)
                cut_plane(bm, co, no, restrict)
                lines.append(Cut(plane_dist(co, no), restrict, "tight"))
        elif kind == "waist":
            # a level (units above the hips' joint), "below" or "above" removed, a tilt down at the front
            dz, gone, tilt = a[0], a[1], (a[2] if len(a) > 2 else 0.0)
            co = rig.mid + rig.up * dz
            up = (rig.up * math.cos(math.radians(tilt)) + rig.fwd * math.sin(math.radians(tilt))).normalized()
            no = -up if gone == "below" else up
            pool = torso_idx | (region_set(["thighs_top"]) if gone == "below" else set())
            restrict = (lambda f, pool=pool: f[reg] in pool)
            cut_plane(bm, co, no, restrict)
            lines.append(Cut(plane_dist(co, no), restrict, edge))
        elif kind == "plane":
            co, no, pool = a[0], a[1], a[2]
            pidx = region_set(pool)
            restrict = (lambda f, pidx=pidx: f[reg] in pidx)
            cut_plane(bm, co, no, restrict)
            lines.append(Cut(plane_dist(co, no), restrict, edge))
        elif kind == "field":
            g, pool = a[0], a[1]
            pidx = region_set(pool)
            restrict = (lambda f, pidx=pidx: f[reg] in pidx)
            field_cut(bm, g, restrict)
            lines.append(Cut(g, restrict, edge))
        else:
            raise ValueError(kind)
        made.append(lines)
    return made


def keep_largest_islands(bm, min_faces=12):
    """Drop crumbs the cuts left (islands of a few faces)."""
    seen = set()
    for f in list(bm.faces):
        if f in seen or not f.is_valid:
            continue
        island, stack = [], [f]
        seen.add(f)
        while stack:
            g = stack.pop()
            island.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h not in seen:
                        seen.add(h)
                        stack.append(h)
        if len(island) < min_faces:
            bmesh.ops.delete(bm, geom=island, context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')


def smooth(bm, iterations, factor=0.5, keep_boundary=True):
    for _ in range(iterations):
        new = {}
        for v in bm.verts:
            if keep_boundary and v.is_boundary:
                continue
            nb = [e.other_vert(v).co for e in v.link_edges]
            if nb:
                avg = sum(nb, Vector()) / len(nb)
                new[v] = v.co.lerp(avg, factor)
        for v, co in new.items():
            v.co = co


def smoothed_normals(bm, rings=3):
    """Vertex normals averaged over a few rings of neighbours: an offset along
    them does not fold in the creases (the neck's base, the armpits)."""
    bm.normal_update()
    n = {v: v.normal.copy() for v in bm.verts}
    for _ in range(rings):
        m = {}
        for v in bm.verts:
            acc = n[v].copy()
            for e in v.link_edges:
                acc += n[e.other_vert(v)]
            m[v] = acc.normalized() if acc.length > 1e-9 else n[v]
        n = m
    return n


def taubin(bm, iterations, lam=0.5, mu=-0.53):
    """Smoothing that does not shrink (Taubin's lambda|mu): a garment drapes
    over small bumps instead of copying them."""
    for _ in range(iterations):
        smooth(bm, 1, lam)
        smooth(bm, 1, mu)


def smooth_boundary(bm, iterations, factor=0.5):
    """Each open edge (a neckline, a cuff) made an even line: its vertices
    drawn towards their two neighbours along it."""
    for _ in range(iterations):
        new = {}
        for v in bm.verts:
            if not v.is_boundary:
                continue
            nb = [e.other_vert(v).co for e in v.link_edges if e.is_boundary]
            if len(nb) == 2:
                new[v] = v.co.lerp((nb[0] + nb[1]) / 2, factor)
        for v, co in new.items():
            v.co = co


def push_out(bm, tree, gap, verts=None):
    """Every vertex at least gap off the surface (along the surface's normal
    there); gap a number, or a function of the vertex."""
    moved = 0
    for v in (verts if verts is not None else bm.verts):
        hit = tree.find_nearest(v.co)
        if hit[0] is None:
            continue
        loc, nrm = hit[0], hit[1]
        g = gap(v) if callable(gap) else gap
        d = (v.co - loc).dot(nrm)
        if d < g:
            v.co += nrm * (g - d)
            moved += 1
    return moved


_SIDE_TREES = {}


def side_trees(template, rig):
    """BVHs of each half of the body (Left, Right)."""
    if template.name not in _SIDE_TREES:
        me = template.data
        co = [v.co.copy() for v in me.vertices]
        _SIDE_TREES[template.name] = {
            sd: BVHTree.FromPolygons(co, [tuple(p.vertices) for p in me.polygons if side_of(rig, p.center) == sd])
            for sd in ("Left", "Right")}
    return _SIDE_TREES[template.name]


def leg_of(weights, names):
    """The leg (Left, Right) whose bones weights follow most ((group, weight) pairs; names: each
    group's name), or None: neither much (the torso)."""
    side = {"Left": 0.0, "Right": 0.0}
    for g, w in weights:
        n = names.get(g, "")
        if "Leg" in n or "Foot" in n or "Toe" in n:
            for sd in side:
                if sd in n:
                    side[sd] += w
    sd = max(side, key=side.get)
    return sd if side[sd] >= 0.5 else None


def leg_sides(bm, template, charts):
    """The side each vertex of a trouser leg keeps to: the leg it follows (where the thighs touch, a
    little of each thigh's skin is over the body's middle, and charts go by that), else its chart's."""
    dl = bm.verts.layers.deform.active
    names = {g.index: g.name for g in template.vertex_groups}
    out = {}
    for v, c in charts.items():
        if c.endswith("_leg"):
            out[v] = (leg_of(v[dl].items(), names) if dl is not None else None) or c.split("_")[0]
    return out


def settle(bm, weight, passes=30):
    """The cloth over a hollow or a bulge (the crotch) made one smooth sheet: smoothed without
    shrinking (each pass drawn toward its neighbours' middle, then pushed a little the other way),
    weight: how freely each vertex moves, 0..1. It is not pushed back out of the skin after (each
    vertex pushed out on its own, along the skin's normal where the skin is nearest, crumples the
    cloth again where those normals turn sharply: between a bulge and the thighs); the skin under
    it is hidden there."""
    ring = {v: [e.other_vert(v) for e in v.link_edges] for v in weight}
    for _ in range(passes):
        for f in (0.5, -0.53):
            nxt = {}
            for v, w in weight.items():
                nb = ring[v]
                if nb:
                    nxt[v] = v.co.lerp(sum((u.co for u in nb), Vector()) / len(nb), f * w)
            for v, c in nxt.items():
                v.co = c


def untangle(bm, ref, passes=24):
    """Cloth the steps before turned over on itself (a face facing against the way it faced on the
    skin, ref: in a crease the offset is deeper than wide) smoothed out with the cloth round it,
    until none is."""
    left = 0
    for _ in range(passes):
        bm.normal_update()
        bad = [f for f in bm.faces if f in ref and f.normal.dot(ref[f]) < 0.0]
        left = len(bad)
        if not bad:
            break
        verts = {v for f in bad for v in f.verts}
        verts |= {e.other_vert(v) for v in list(verts) for e in v.link_edges}
        verts = [v for v in verts if not v.is_boundary]
        for _ in range(2):
            nxt = {}
            for v in verts:
                nb = [e.other_vert(v).co for e in v.link_edges]
                nxt[v] = v.co.lerp(sum(nb, Vector()) / len(nb), 0.5)
            for v, c in nxt.items():
                v.co = c
    return left


def crotch_weights(bm, orig, cover, reach):
    """How freely each vertex of a garment over the crotch may settle: 1 over the groin (the skin it
    was made from), fading to 0 reach from it; held near the garment's edges, and wherever the skin
    under it is drawn (near an edge: there it must stay out of the skin)."""
    reg = bm.faces.layers.int.get("region")
    groin = REGIONS.index("groin")
    core = {v for f in bm.faces if f[reg] == groin for v in f.verts}
    if not core:
        return {}
    kd = KDTree(len(core))
    for i, v in enumerate(core):
        kd.insert(orig[v], i)
    kd.balance()
    edge = {v: 0 for v in bm.verts if v.is_boundary}
    frontier = list(edge)
    for k in range(1, 4):
        nxt = []
        for v in frontier:
            for e in v.link_edges:
                u = e.other_vert(v)
                if u not in edge:
                    edge[u] = k
                    nxt.append(u)
        frontier = nxt
    out = {}
    for v in bm.verts:
        if v.is_boundary:
            continue
        d = 0.0 if v in core else kd.find(orig[v])[2]
        if d >= reach:
            continue
        w = 1.0 - d / reach
        w = w * w * (3 - 2 * w)
        seen = min(1.0, max(0.0, cover(orig[v]) / (0.02 * U)))
        out[v] = w * min(1.0, edge.get(v, 4) / 4) * seen
    return out


def smooth_weights(bm, weight, passes=10):
    """The skin weights of the vertices weight names blended with their neighbours' (as freely as
    weight says): cloth spanning the crotch moves as one sheet, not each vertex with the skin it was
    cut from (the inside of a thigh, the hips, the other thigh)."""
    dl = bm.verts.layers.deform.active
    if dl is None:
        return
    ring = {v: [e.other_vert(v) for e in v.link_edges] for v in weight}
    for _ in range(passes):
        new = {}
        for v, w in weight.items():
            nb = ring[v]
            if not nb:
                continue
            acc = {}
            for u in nb:
                for gi, x in u[dl].items():
                    acc[gi] = acc.get(gi, 0.0) + x / len(nb)
            mine = dict(v[dl].items())
            f = 0.5 * w
            new[v] = {k: mine.get(k, 0.0) * (1 - f) + acc.get(k, 0.0) * f for k in set(acc) | set(mine)}
        for v, d in new.items():
            dv = v[dl]
            for k, x in d.items():
                dv[k] = x


def hem(bm, depth):
    """Fold every open edge back inside by depth (a hem's thickness)."""
    bm.normal_update()
    edges = [e for e in bm.edges if e.is_boundary]
    if not edges:
        return
    inward = {}
    for e in edges:
        for v in e.verts:
            inward[v] = -v.normal
    ret = bmesh.ops.extrude_edge_only(bm, edges=edges)
    new_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    # each new vertex was made from one of the old: find it by position
    kd = KDTree(len(inward))
    olds = list(inward)
    for i, v in enumerate(olds):
        kd.insert(v.co, i)
    kd.balance()
    for nv in new_verts:
        src = olds[kd.find(nv.co)[1]]
        nv.co = nv.co + inward[src] * (depth(src) if callable(depth) else depth)


def body_tree(template):
    me = template.data
    verts = [v.co.copy() for v in me.vertices]
    polys = [tuple(p.vertices) for p in me.polygons]
    return BVHTree.FromPolygons(verts, polys)


def bm_tree(bm):
    """A BVH of a bmesh's faces as they are now."""
    verts = [v.co.copy() for v in bm.verts]
    bm.verts.index_update()
    polys = [[v.index for v in f.verts] for f in bm.faces]
    return BVHTree.FromPolygons(verts, polys)


DRAPE_RADIUS = 0.025     # metres: bumps narrower than about this are smoothed away under cloth


def drape_tree(template, radius_m=DRAPE_RADIUS, passes=2):
    """The body with its small bumps smoothed away: what a garment's shape
    follows, so that cloth lies over the body rather than copying it. Each
    point is averaged with the body round it (within radius, facing the same
    way: not an arm with the side it hangs by), however finely it is made."""
    me = template.data
    co = [v.co.copy() for v in me.vertices]
    nrm = [v.normal.copy() for v in me.vertices]
    r = radius_m * U
    for _ in range(passes):
        kd = KDTree(len(co))
        for i, c in enumerate(co):
            kd.insert(c, i)
        kd.balance()
        out = []
        for i, c in enumerate(co):
            acc, wsum = Vector(), 0.0
            for q, j, d in kd.find_range(c, r):
                if nrm[j].dot(nrm[i]) < 0.5:
                    continue
                w = 1.0 - (d / r) ** 2
                acc += q * w
                wsum += w
            out.append(acc / wsum if wsum > 0 else c)
        co = out
    polys = [tuple(p.vertices) for p in me.polygons]
    return BVHTree.FromPolygons(co, polys)


def drape(bm, smooth, off):
    """Every vertex off out from the smoothed body (along its normal there)."""
    for v in bm.verts:
        loc, nrm, _i, _d = smooth.find_nearest(v.co)
        if loc is not None:
            v.co = loc + nrm * off


def chart_axes(rig):
    """Each chart's axis: (origin, direction (from the root outward; the torso's upward), the
    direction angle 0 points)."""
    out = {"torso": (rig.mid.copy(), rig.up.copy(), rig.fwd.copy())}
    for side in ("Left", "Right"):
        a = rig.head(side + "Arm")
        out[side + "_arm"] = (a, (rig.head(side + "Hand") - a).normalized(), rig.up.copy())
        h = rig.head(side + "UpLeg")
        out[side + "_leg"] = (h, (rig.head(side + "Foot") - h).normalized(), rig.fwd.copy())
    return out


def cylinder_uv(bm, rig, tile, chart_of):
    """UVs that wrap each chart (the torso round the body's axis, each limb
    round its bone line) a whole number of fabric tiles round."""
    uv = bm.loops.layers.uv.verify()
    charts = {
        "torso": (rig.head("Hips"), rig.head("Neck"), 0.10),
        "Left_arm": (rig.head("LeftArm"), rig.head("LeftHand"), 0.045),
        "Right_arm": (rig.head("RightArm"), rig.head("RightHand"), 0.045),
        "Left_leg": (rig.head("LeftUpLeg"), rig.head("LeftFoot"), 0.06),
        "Right_leg": (rig.head("RightUpLeg"), rig.head("RightFoot"), 0.06),
    }
    for f in bm.faces:
        key = chart_of(f)
        a, b, r = charts[key]
        ax = (b - a).normalized()
        ref = rig.fwd - ax * rig.fwd.dot(ax)
        ref.normalize()
        side = ax.cross(ref)
        k = max(1, round(2 * math.pi * r / tile))
        us = []
        for lp in f.loops:
            d = lp.vert.co - a
            s = d.dot(ax)
            rr = d - ax * s
            theta = math.atan2(rr.dot(side), rr.dot(ref))
            us.append((theta / (2 * math.pi) * k, s / tile))
        lo = min(u for u, _ in us)
        hi = max(u for u, _ in us)
        if hi - lo > k / 2:
            us = [(u + k if u < 0 else u, v) for u, v in us]
        for lp, (u, v) in zip(f.loops, us):
            lp[uv].uv = (u, v)


def chart_by_region(rig, reg):
    arm_idx, leg_idx = region_set(ARMS), region_set(LEGS)

    def chart(f):
        r = f[reg]
        if r in arm_idx:
            return side_of(rig, f.calc_center_median()) + "_arm"
        if r in leg_idx:
            return side_of(rig, f.calc_center_median()) + "_leg"
        return "torso"
    return chart


def vertex_charts(bm, chart_of):
    """Each vertex's chart: the one most of its faces are in."""
    out = {}
    for v in bm.verts:
        votes = {}
        for f in v.link_faces:
            c = chart_of(f)
            votes[c] = votes.get(c, 0) + 1
        out[v] = max(votes, key=votes.get) if votes else "torso"
    return out


def add_print(bm, rig, mat_index, width, low, high):
    """A chest print: the front faces between low and high (units above the
    chest bone) copied a hair outside, planar-mapped to the print."""
    reg = bm.faces.layers.int.get("region")
    chest = rig.head("Spine2")
    picked = []
    for f in bm.faces:
        c = f.calc_center_median()
        d = c - chest
        mid = (low + high) / 2
        if f[reg] in region_set(TORSO) and d.dot(rig.fwd) > 0 and abs(d.dot(rig.left)) < width * 0.62 \
                and abs(d.dot(rig.up) - mid) < width * 0.58 and f.normal.dot(rig.fwd) > 0.3:
            picked.append(f)
    if not picked:
        return
    ret = bmesh.ops.duplicate(bm, geom=picked)
    new_faces = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMFace)]
    new_verts = {v for f in new_faces for v in f.verts}
    for v in new_verts:
        v.co += rig.fwd * 0.0012
    uv = bm.loops.layers.uv.verify()
    centre = chest + rig.up * (low + high) / 2
    for f in new_faces:
        f.material_index = mat_index
        f[reg] = REGIONS.index("chest")
        for lp in f.loops:
            d = lp.vert.co - centre
            lp[uv].uv = (0.5 + d.dot(rig.left) / width, 0.5 + d.dot(rig.up) / width)


# ------------------------------------------------------------------ the loose fit
def convex_radius(points, thetas):
    """The convex hull of 2D points (round an axis at the origin), as its distance from the
    origin at each of thetas (None where the origin is not inside it)."""
    pts = sorted(set((round(x, 7), round(y, 7)) for x, y in points))
    if len(pts) < 3:
        return None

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
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return None
    out = []
    for th in thetas:
        dx, dy = math.cos(th), math.sin(th)
        best = None
        for i in range(len(hull)):
            ax, ay = hull[i]
            bx, by = hull[(i + 1) % len(hull)]
            ex, ey = bx - ax, by - ay
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            t = (ax * ey - ay * ex) / den           # along the ray
            u = (ax * dy - ay * dx) / den           # along the edge
            if t > 0 and -1e-9 <= u <= 1 + 1e-9:
                best = t if best is None else max(best, t)
        out.append(best)
    return out


LEG_CLEAR = 0.015     # metres a trouser leg's cloth keeps from the body's middle
LEG_MID = 0.0015      # metres: the least, where the thighs meet (the other leg's cloth is on the other side)
CROTCH_FADE = 0.08    # metres above the crotch over which trousers' bridging of the hollows fades out


def keep_to_side(bm, rig, charts, deep, margin=LEG_MID):
    """Each trouser leg's cloth kept to its own side of the body's middle where the thighs meet (offset
    each along its own normals, the two legs' cloth would cross there). Only up where the skin under
    it is hidden (deep: how far, 0..1): nearer the hem the cloth keeps its room off the skin (the
    thighs move in toward each other as the legs move)."""
    for v in bm.verts:
        c = charts.get(v, "torso")
        if not c.endswith("_leg"):
            continue
        sgn = 1 if c.startswith("Left") else -1
        lat = (v.co - rig.mid).dot(rig.left) * sgn
        if lat < margin * U:
            v.co += rig.left * sgn * (margin * U - lat) * deep.get(v, 0.0)


def loosen(bm, rig, spec, charts, tight_dist):
    """A garment let out from the skin: each chart (the torso, each arm, each leg) taken in
    slices across its axis, each slice made convex (cloth bridges a hollow: the cleavage, the
    small of the back, the seat's cleft), the cloth hanging from what juts out above it (a
    shirt falls from the chest, trousers from the seat) and coming back in only slowly
    (spec "hang": metres in per metre down), then eased out (spec "ease": metres, or a pair
    for a limb: at its root and at its end). Near a tight edge (a collar, a waistband, a
    cuff) all but the convex slice fades out, so the edge still sits on the skin. The moves
    are smoothed over the cloth before they are made, so the charts meet without a step."""
    loose = spec.get("loose")
    if not loose:
        return
    axes = chart_axes(rig)
    nth = 64
    thetas = [2 * math.pi * i / nth - math.pi for i in range(nth)]
    ramp_len = loose.get("ramp", 0.07) * U
    by_chart = {}
    for v in bm.verts:
        by_chart.setdefault(charts.get(v, "torso"), []).append(v)
    disp = {v: Vector() for v in bm.verts}
    for chart, verts in by_chart.items():
        o, ax, ref = axes[chart]
        ref = (ref - ax * ref.dot(ax)).normalized()
        side = ax.cross(ref)
        limb = chart != "torso"
        conf = loose.get("limbs" if limb else "torso")
        if conf is None:
            continue
        hull_on, hang, ease = conf.get("hull", True), conf.get("hang"), conf.get("ease", 0.0)
        lo = conf.get("from")                 # (the torso: no lower than this, metres from the hips' joint)
        fade = conf.get("fade", 0.0) * U      # (and what it bridges fading out over this far above that)
        polar = {}
        for v in verts:
            d = v.co - o
            s = d.dot(ax)
            rr = d - ax * s
            polar[v] = (math.atan2(rr.dot(side), rr.dot(ref)), s, rr.length)
        ss = [p[1] for p in polar.values()]
        s0, s1 = min(ss), max(ss)
        step = 0.008 * U
        nb = max(1, int((s1 - s0) / step) + 1)
        slices = [[] for _ in range(nb)]
        for v, (th, s, r) in polar.items():
            if lo is not None and s < lo * U:
                continue
            slices[min(nb - 1, int((s - s0) / step))].append((th, r))
        H = []
        for sl in slices:
            if len(sl) < 6:
                H.append(None)
                continue
            hr = convex_radius([(r * math.cos(t), r * math.sin(t)) for t, r in sl], thetas) if hull_on else None
            if hr is None or any(x is None for x in hr):
                # (no hull round the axis: the furthest out in each direction)
                hr = [0.0] * nth
                for t, r in sl:
                    k = int((t + math.pi) / (2 * math.pi) * nth) % nth
                    hr[k] = max(hr[k], r)
                for _ in range(nth):
                    filled = True
                    for k in range(nth):
                        if hr[k] == 0.0:
                            hr[k] = max(hr[(k - 1) % nth], hr[(k + 1) % nth])
                            filled = filled and hr[k] > 0.0
                    if filled:
                        break
            H.append(hr)
        # the hang: down the torso (from the top), out along a limb (from its root)
        G = [h[:] if h else None for h in H]
        if hang is not None:
            order = range(nb - 1, -1, -1) if not limb else range(nb)
            prev = None
            for i in order:
                if G[i] is None:
                    continue
                if prev is not None:
                    gap = abs(i - prev) * step
                    G[i] = [max(G[i][k], G[prev][k] - hang * gap) for k in range(nth)]
                prev = i
        for v, (th, s, r) in polar.items():
            if lo is not None and s < lo * U:
                continue
            i = min(nb - 1, int((s - s0) / step))
            if H[i] is None:
                continue
            k = (th + math.pi) / (2 * math.pi) * nth
            k0 = int(math.floor(k)) % nth
            k1 = (k0 + 1) % nth
            fk = k - math.floor(k)
            hull_r = H[i][k0] * (1 - fk) + H[i][k1] * fk
            hang_r = G[i][k0] * (1 - fk) + G[i][k1] * fk
            if isinstance(ease, (tuple, list)):
                along = (s - s0) / max(1e-9, s1 - s0)
                e = (ease[0] + (ease[1] - ease[0]) * along) * U
            else:
                e = ease * U
            near = tight_dist.get(v, 1e9)
            w = 1.0 if ramp_len <= 0 else min(1.0, near / ramp_len)
            w = w * w * (3 - 2 * w)
            f = 1.0
            if lo is not None and fade > 0:
                # down at the crotch the cloth follows the body in between the legs (bridged to the
                # bottom, the V at the front and the seat's cleft would end in a shelf there)
                f = min(1.0, max(0.0, (s - lo * U) / fade))
                f = f * f * (3 - 2 * f)
            target = r + (max(r, hull_r) - r) * f + (max(0.0, hang_r - hull_r) * f + e) * w
            if target > r + 1e-7:
                d = v.co - o
                rr = d - ax * d.dot(ax)
                if rr.length > 1e-9:
                    disp[v] = rr.normalized() * (target - r)
                    if chart.endswith("_leg"):
                        # a trouser leg is let out round its own leg, in toward the other only as far
                        # as keeps it clear of the middle (where the other leg's cloth comes)
                        sgn = 1 if chart.startswith("Left") else -1
                        inward = disp[v].dot(rig.left) * sgn
                        room = max(0.0, (v.co - rig.mid).dot(rig.left) * sgn - LEG_CLEAR * U)
                        if inward < -room:
                            disp[v] -= rig.left * sgn * (inward + room)
    # the moves smoothed over the cloth (the charts meet without a step), then made
    for _ in range(loose.get("blend", 4)):
        nxt = {}
        for v in bm.verts:
            nb_ = [disp[e.other_vert(v)] for e in v.link_edges]
            nxt[v] = disp[v] * 0.5 + (sum(nb_, Vector()) / len(nb_)) * 0.5 if nb_ else disp[v]
        disp = nxt
    for v in bm.verts:
        v.co += disp[v]


# ------------------------------------------------------------------ where a garment hides what is under it
class Coverage:
    """Where a garment covers the body, as a field over the body's surface: > 0 on the skin the
    garment covers by more than its margin from the garment's nearest edge (that skin is never
    seen while it is worn, so it is not drawn), < 0 elsewhere. Made from the body's own faces the
    garment was cut from, before it is lifted off them. The margins: "tight" for edges held to the
    skin, "free" for hems that hang (more of what is under them is drawn: it can be seen up them)."""

    def __init__(self, name, bm, kinds, margins):
        self.name = name
        bm.verts.index_update()
        verts = [v.co.copy() for v in bm.verts]
        polys = [[v.index for v in f.verts] for f in bm.faces]
        self.tree = BVHTree.FromPolygons(verts, polys)
        self.edges = {}
        step = 0.003 * U
        for kind in ("tight", "free"):
            pts = []
            for e in bm.edges:
                if not e.is_boundary:
                    continue
                a, b = e.verts
                if kinds.get(a, "tight") != kind and kinds.get(b, "tight") != kind:
                    continue
                n = max(1, int((b.co - a.co).length / step))
                for i in range(n + 1):
                    pts.append(a.co.lerp(b.co, i / n))
            if pts:
                kd = KDTree(len(pts))
                for i, p in enumerate(pts):
                    kd.insert(p, i)
                kd.balance()
                self.edges[kind] = (kd, margins[kind] * U)

    def on(self, p, tol=3e-5):
        """Whether p (a point of the body's surface) is skin the garment lies over."""
        loc, _n, _i, d = self.tree.find_nearest(p, tol)
        return loc is not None

    def __call__(self, p):
        """(Off the garment: minus how far beyond its edge, so the field runs on smoothly across it.)"""
        if not self.edges:
            f = 1.0 if self.on(p) else -1.0
        elif self.on(p):
            f = min(kd.find(p)[2] - m for kd, m in self.edges.values())
        else:
            f = -min(kd.find(p)[2] + m for kd, m in self.edges.values())
        g = self.over(p) if f <= 0 else None
        return f if g is None else max(f, g)

    def drape(self, ob, skin):
        """The garment as made (ob, at rest; skin: a BVH of the body): skin that its cloth lies over, within
        DRAPE_REACH along the skin's normal and more than its margin inside its open edges, is covered
        too. The cloth bridges hollows (the crease at the top of each leg) past the line it was cut
        along, and the skin left drawn under it there came through it as the legs moved."""
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
        step = 0.003 * U
        pts = []
        for e in bm.edges:
            if e.is_boundary:
                a, b = e.verts
                n = max(1, int((b.co - a.co).length / step))
                pts += [a.co.lerp(b.co, i / n) for i in range(n + 1)]
        if pts and self.edges:
            kd = KDTree(len(pts))
            for i, q in enumerate(pts):
                kd.insert(q, i)
            kd.balance()
            # each open edge's margin: that of the cut it was made from
            self.cloth_margin = [min((k.find(q)[2], m) for k, m in self.edges.values())[1] for q in pts]
            self.cloth, self.cloth_edges, self.skin = BVHTree.FromBMesh(bm), kd, skin
        bm.free()

    def over(self, p):
        """Where the cloth (drape) lies over p, a point of the skin: how far inside its open edges the
        cloth is there, less the margin; or None."""
        if getattr(self, "cloth", None) is None:
            return None
        _loc, n, _i, _d = self.skin.find_nearest(p)
        if n is None:
            return None
        hit, hn, _j, _e = self.cloth.ray_cast(p + n * (0.0002 * U), n, DRAPE_REACH * U)
        if hit is None or hn.dot(n) < 0.5:
            return None
        _q, k, d = self.cloth_edges.find(hit)
        return d - self.cloth_margin[k]

    def depth(self, p):
        """How far inside the garment's edges p is (the margins left out), or -1 off it."""
        if not self.on(p):
            return -1.0
        return min((kd.find(p)[2] for kd, _m in self.edges.values()), default=1.0)


def boundary_kinds(bm, cuts):
    """Each open edge's vertex: the kind of the cut it lies on (the collar's line: tight)."""
    out = {}
    for v in bm.verts:
        if not v.is_boundary:
            continue
        best, kind = 1e9, "tight"
        for c in cuts:
            d = abs(c.dist(v.co))
            if d < best:
                best, kind = d, c.kind
        out[v] = kind if best < 2e-4 else "tight"
    return out


def tight_distances(bm, kinds):
    """How far each vertex is from the garment's nearest tight edge (a collar, a waistband, a cuff)."""
    pts = [v.co.copy() for v, k in kinds.items() if k == "tight"]
    if not pts:
        return {}
    kd = KDTree(len(pts))
    for i, p in enumerate(pts):
        kd.insert(p, i)
    kd.balance()
    return {v: kd.find(v.co)[2] for v in bm.verts}


# What is worn over what, from the skin out. A garment is worn over one of a lower layer (and keeps
# clear of it, and hides it where it covers it), unless the game leaves that one off under it:
# underwear under trousers, an undershirt under a top.
LAYERS = (("underwear_", 0), ("undertop_", 1), ("pants_leggings", 2), ("socks_", 3), ("shoes_", 4),
          ("pants_", 5), ("shirt_", 6))


def layer_of(name):
    for prefix, k in LAYERS:
        if name.startswith(prefix):
            return k
    return 9


def worn_over(outer, inner):
    slot_o, slot_i = outer.split("_")[0], inner.split("_")[0]
    if slot_o == slot_i:
        return False
    if (slot_o, slot_i) in (("shirt", "undertop"), ("pants", "underwear")):
        return outer in SHEER           # (the game leaves these off under any other top or trousers)
    return layer_of(outer) > layer_of(inner)


class Worn:
    """A garment as built: its object, where it covers the skin (its Coverage), its outer surface
    (before the hem: what another worn over it keeps clear of)."""

    def __init__(self, name, ob, cover, surface):
        self.name, self.ob, self.cover, self.surface = name, ob, cover, surface
        self.cells = [ob]


DRAPE_REACH = 0.030         # metres off the skin a garment's cloth still covers what is under it (drape)
GLUE_OFF = 0.0015           # metres off the skin an elastic edge's band is held (glue)
GLUE_MID = 0.025            # metres either side of the middle between the legs that edges are not held (glue)
GLUE_LOW = 0.080            # ... below this far under the hips' joint (fading in over the next 4 cm up)
CLEAR_GAP = 0.0025          # metres: the least room between a garment and one under it, where both are seen
SHOE_GAP = 0.004            # the same over a shoe
CLEAR_REACH = 0.012         # metres inside a garment's margin it still keeps clear of what is under it
SHOE_SPREAD = 3             # rings of cloth round what a shoe lifts that lift with it (clear_of)
OUTERMOST_STACK = 0.015     # metres: how far past one layer of a shoe another still counts as lying on it


def outermost(surface, o, n, reach):
    """How far along n from o the outside of surface is, within reach: where the ray last comes out of
    it (a shoe's tongue and laces lie over its upper: the first of it along a ray is not always the
    outside), or None. Past the first, only what lies on that within OUTERMOST_STACK counts (not the
    other shoe across the gap between the feet: going into it, the ray does not come out in time)."""
    far, at, left = None, o + n * 1e-6, reach
    while left > 0:
        hit = surface.ray_cast(at, n, left)
        if hit[0] is None:
            break
        if hit[1].dot(n) > 0.0:             # (coming out through it)
            far = (hit[0] - o).dot(n)
        step = (hit[0] - at).dot(n) + 1e-5 * U
        at, left = at + n * step, min(left - step, OUTERMOST_STACK * U)
    return far


def clear_of(bm, body, outer_cover, inner, gap, sheer=False, legs=None):
    """Every vertex at least gap outside the garment under it, where that one is seen (inside the
    outer's margin, and a little beyond): measured along the skin's normal from the skin under the
    vertex. Further in, the inner garment is not drawn (garment_cells) and need not be cleared - but
    under a see-through one (sheer: SHEER) it is drawn all over, and is cleared all over (loose boxers
    came out through the mesh pants between the legs). Over a shoe, the lift is spread a little over
    the cloth round it, so that a hem rides over the shoe in one even line, not vertex by vertex.
    legs: (the side each leg's vertex keeps to, each side's half of the body) - each measured from its
    own leg's skin (wrap_over)."""
    reach = CLEAR_REACH * U
    lift, way = {}, {}
    for v in bm.verts:
        b, n, _i, _d = nearest_skin(v, body, legs)
        if b is None:
            continue
        way[v] = n
        if not inner.cover.on(b):
            continue
        inside = outer_cover(b)
        if inside > reach and not sheer:
            continue
        w = 1.0 if inside <= 0 or sheer else 1.0 - inside / reach
        far = outermost(inner.surface, b, n, 0.08 * U)
        if far is None:
            continue
        need = far + gap
        have = (v.co - b).dot(n)
        if have < need:
            lift[v] = (need - have) * w
    if inner.name.startswith("shoes_") and lift:
        least = dict(lift)
        for _ in range(SHOE_SPREAD):
            nxt = dict(lift)
            for v in {e.other_vert(u) for u in lift for e in u.link_edges} | set(lift):
                nb = [lift.get(e.other_vert(v), 0.0) for e in v.link_edges]
                if nb:
                    nxt[v] = max(least.get(v, 0.0), (lift.get(v, 0.0) + max(nb) * 0.8 + sum(nb) / len(nb)) / 3)
            lift = {v: a for v, a in nxt.items() if a > 1e-7 * U}
    moved = 0
    for v, a in lift.items():
        if v in way:
            v.co += way[v] * a
            moved += 1
    return moved


WRAP_REACH = 0.016          # metres round a vertex of a see-through garment that what is under it lifts it (wrap_over)
WRAP_GAP = 0.005            # metres: the least room it is lifted to over the skin under it
WRAP_UNDER = 0.008          # ... over a garment under it (the two follow their bones a little differently)


def surface_points(ob, keep):
    """Points of ob's surface where keep(point): its vertices and its faces' middles (the decimated
    body's vertices are centimetres apart), each with the leg it follows (leg_of; a face's: that its
    vertices all follow, or None)."""
    me = ob.data
    names = {g.index: g.name for g in ob.vertex_groups}
    side = [leg_of([(g.group, g.weight) for g in v.groups], names) for v in me.vertices]
    out = [(v.co.copy(), side[v.index]) for v in me.vertices if keep(v.co)]
    for p in me.polygons:
        c = p.center.copy()
        if keep(c):
            sides = {side[i] for i in p.vertices}
            out.append((c, sides.pop() if len(sides) == 1 else None))
    return out


def nearest_skin(v, body, legs=None):
    """The skin nearest a garment's vertex (find_nearest's): a trouser leg's (legs: the side each of
    its vertices keeps to, each side's half of the body), its own leg's - where the thighs touch, the
    other thigh's is as near, and its normal leads into this one."""
    sd = legs[0].get(v) if legs else None
    return (legs[1][sd] if sd else body).find_nearest(v.co)


def wrap_over(bm, body, inside, gap, passes=2, legs=None):
    """A see-through garment (SHEER) lifted over everything under it that is drawn through it (inside:
    (point, leg it follows or None, least room over it) of the skin and of what is worn under it,
    beneath it): each vertex out along the skin's normal under it until neither the skin there (gap)
    nor any of those within WRAP_REACH of it (across that normal) has less room below it - all of them
    for the nearest half of that, fading out beyond. Cloth draped and pushed out vertex by vertex skims
    over a narrow bump (the bulge in front of the masculine body) that then comes out between its
    vertices. A trouser leg's vertex (legs: as nearest_skin) over its own leg only. How many vertices
    moved."""
    if not inside:
        return 0

    def kd_of(sd):
        idx = [i for i, (_p, s, _g) in enumerate(inside) if sd is None or s in (sd, None)]
        kd = KDTree(len(idx))
        for i in idx:
            kd.insert(inside[i][0], i)
        kd.balance()
        return kd
    kds = {sd: kd_of(sd) for sd in (None, "Left", "Right")}
    reach = WRAP_REACH * U
    moved = set()
    for _ in range(passes):
        lift = {}
        for v in bm.verts:
            hit = nearest_skin(v, body, legs)
            if hit[0] is None:
                continue
            n = hit[1]
            best = max(0.0, gap - (v.co - hit[0]).dot(n))
            for co, i, _d in kds[legs[0].get(v) if legs else None].find_range(v.co, reach):
                r = co - v.co
                h = r.dot(n) + inside[i][2]
                if h <= best:
                    continue
                t = min(1.0, max(0.0, 2.0 - 2.0 * (r - n * r.dot(n)).length / reach))
                best = max(best, h * t * t * (3 - 2 * t))
            if best > 0:
                lift[v] = n * best
        if not lift:
            break
        for v, d in lift.items():
            v.co += d
            moved.add(v)
    return len(moved)


TUCK_REACH = 0.015          # metres round where something came out through a see-through garment that it is tucked in (tuck)


def tuck(outer, body, outer_cover, inner, gap):
    """A see-through garment (SHEER) over another: wherever the inner one, under the outer's cover,
    is not gap inside it (loose boxers at the inside of a thigh, which the skin's normals there do not
    lead to from the cloth: clear_of), the inner pressed in toward the skin until it is - the cloth
    round that spot with it, less and less to TUCK_REACH away - and never nearer the skin than 1 mm.
    Under anything else the inner is hidden there, and on its own it is a little snugger there.
    outer: the outer's finished surface (a BVH). How many vertices of the inner moved."""
    me = inner.ob.data
    under = {}
    for v in me.vertices:
        b, bn, _i, _d = body.find_nearest(v.co)
        if b is not None and outer_cover(b) > 0:
            under[v.index] = (b, bn)
    need = {}
    for i, (b, bn) in under.items():
        p = me.vertices[i].co
        loc, n, _f, _d = outer.find_nearest(p)
        if loc is not None:
            a = (p - loc).dot(n) + gap
            if a > 0:
                need[i] = a
    if not need:
        return 0
    kd = KDTree(len(under))
    for i in under:
        kd.insert(me.vertices[i].co, i)
    kd.balance()
    reach = TUCK_REACH * U
    move = {}
    for i, a in need.items():
        for _co, j, d in kd.find_range(me.vertices[i].co, reach):
            t = 1.0 - d / reach
            move[j] = max(move.get(j, 0.0), a * t * t * (3 - 2 * t))
    for j, a in move.items():
        b, bn = under[j]
        v = me.vertices[j]
        room = (v.co - b).dot(bn) - 0.001 * U
        v.co -= bn * max(0.0, min(a, room))
    me.update()
    return len(move)


# ------------------------------------------------------------------ the garments
# Everything a garment is, from the skin out:
#   start    the body's regions it is cut from (more than it covers: its edges are the cuts')
#   cuts     arm/forearm/thigh/leg: t along the bone; waist: units above the hips' joint; neck: above
#            the collar; scoop (metres below the collar's middle, tilt, radius); crop (units below the
#            chest's joint); each leaving a "tight" or a "free" edge
#   offset   metres off the skin along the smoothed normals; loose: the loose fit (loosen)
#   margin   how far inside its (tight, free) edges what is under it is hidden, metres
#   bands    (cut, metres, material): a band of another cloth along a cut's edge, split on a
#            clean line (a cuff, a waistband, a sock's stripes)
TOP_LOOSE = dict(torso=dict(hull=True, hang=0.14, ease=0.010), limbs=dict(hull=True, hang=0.25, ease=(0.008, 0.016)),
                 ramp=0.07)
GARMENTS = [
    dict(name="underwear_briefs", start=HIPS | {"thighs_top", "belly"},
         cuts=[("waist", 0.004, "above", 8.0, "tight"), ("brief_leg", 0.10, 22.0, 0.030, 38.0, "tight")],
         offset=0.0022, loose=dict(torso=dict(hull=True), ramp=0.0, blend=2, seat=0.020), crotch=0.025,
         tile=0.08, mats=["under"], glue=0.015, margin=(0.008, 0.008), bands=[(0, 0.016, "under_band")]),
    dict(name="underwear_boxers", start=HIPS | {"thighs_top", "thighs", "belly"},
         cuts=[("waist", 0.010, "above", 6.0, "tight"), ("thigh", 0.38, "tight")],
         offset=0.0035, loose=dict(torso=dict(hull=True), limbs=dict(hull=True, ease=(0.001, 0.004)), ramp=0.03,
                                   seat=0.010),
         tile=0.08, mats=["under"], glue=0.015, margin=(0.008, 0.008), bands=[(0, 0.020, "under_band")]),
    dict(name="undertop_bandeau", start={"chest", "belly", "shoulders"},
         cuts=[("band",)],
         offset=0.0028, loose=dict(torso=dict(hull=True, hang=0.9), ramp=0.0, blend=2),
         tile=0.08, mats=["under"], glue=0.012, margin=(0.007, 0.007)),
    dict(name="undertop_tank", start=TORSO | {"shoulders", "head", "thighs_top"},
         cuts=[("scoop", 0.020, 35.0, 0.60), ("waist", 0.0, "below", -4.0, "tight"), ("armhole",)],
         offset=0.003, loose=dict(torso=dict(hull=True, hang=0.8), ramp=0.0, blend=2),
         tile=0.08, mats=["under"], glue=0.012, margin=(0.008, 0.008)),
    dict(name="pants_leggings", start=HIPS | LEGS - {"feet"} | {"belly"},
         cuts=[("waist", 0.024, "above", 4.0, "tight"), ("leg", 0.90, "tight")],
         offset=0.0025, loose=dict(torso=dict(hull=True), limbs=dict(hull=True), ramp=0.0, blend=2, seat=0.010),
         tile=0.10, mats=["jersey2"], glue=0.015, margin=(0.008, 0.008)),
    dict(name="socks_ankle", start={"feet", "calves"},
         cuts=[("leg", 0.90, "below", "tight")],
         offset=0.0042, loose=dict(limbs=dict(hull=True), ramp=0.0, blend=2),
         tile=0.06, mats=["socks"], glue=0.015, margin=(0.008, 0.008), bands=[(0, 0.020, "sock_stripes")]),
    dict(name="socks_crew", start={"feet", "calves", "shins"},
         cuts=[("leg", 0.50, "below", "tight")],
         offset=0.0045, loose=dict(limbs=dict(hull=True), ramp=0.0, blend=2),
         tile=0.06, mats=["socks"], glue=0.015, margin=(0.008, 0.008), bands=[(0, 0.045, "sock_stripes")]),
    dict(name="socks_knee", start={"feet", "calves", "shins", "thighs"},
         cuts=[("leg", 0.10, "below", "tight")],
         offset=0.0048, loose=dict(limbs=dict(hull=True), ramp=0.0, blend=2),
         tile=0.06, mats=["socks"], glue=0.015, margin=(0.008, 0.008), bands=[(0, 0.05, "sock_stripes")]),
    dict(name="pants_jeans", start=HIPS | LEGS - {"feet"} | {"belly"},
         cuts=[("waist", 0.018, "above", 6.0, "tight"), ("leg", 0.94, "free")],
         offset=0.008, loose=dict(torso=dict(hull=True, hang=0.35, ease=0.004),
                                  limbs=dict(hull=True, hang=0.10, ease=(0.006, 0.020)), ramp=0.09, seat=-0.010),
         tile=0.10, mats=["denim"], margin=(0.012, 0.030)),
    dict(name="pants_joggers", start=HIPS | LEGS - {"feet"} | {"belly"},
         cuts=[("waist", 0.022, "above", 6.0, "tight"), ("leg", 0.90, "tight")],
         offset=0.010, loose=dict(torso=dict(hull=True, hang=0.35, ease=0.006),
                                  limbs=dict(hull=True, hang=0.14, ease=(0.010, 0.016)), ramp=0.08, seat=-0.010),
         tile=0.12, mats=["fleece2"], margin=(0.012, 0.030), bands=[(1, 0.045, "rib2")]),
    dict(name="pants_shorts", start=HIPS | {"thighs_top", "thighs", "belly"},
         cuts=[("waist", 0.018, "above", 6.0, "tight"), ("thigh", 0.58, "free")],
         offset=0.008, loose=dict(torso=dict(hull=True, hang=0.35, ease=0.004),
                                  limbs=dict(hull=True, hang=0.06, ease=(0.008, 0.026)), ramp=0.09, seat=-0.010),
         tile=0.10, mats=["denim"], margin=(0.012, 0.030)),
    dict(name="shirt_tee", start=TORSO | {"shoulders", "upperarms", "head", "thighs_top"},
         cuts=[("arm", 0.58, "free"), ("neck", 0.0, COLLAR_TILT), ("waist", -0.030, "below", -4.0, "free")],
         offset=0.009, loose=TOP_LOOSE, tile=0.10, mats=["jersey", "print_joystick"],
         margin=(0.012, 0.030), print=(0.19, -0.06, 0.10)),
    dict(name="shirt_longsleeve", start=TORSO | {"shoulders", "upperarms", "forearms", "head", "thighs_top"},
         cuts=[("forearm", 0.94, "tight"), ("neck", 0.0, COLLAR_TILT), ("waist", -0.030, "below", -4.0, "free")],
         offset=0.009, loose=dict(TOP_LOOSE, limbs=dict(hull=True, hang=0.2, ease=(0.008, 0.010)), ramp=0.06),
         tile=0.10, mats=["jersey", "print_arcade"], margin=(0.014, 0.030), print=(0.19, -0.06, 0.10)),
    dict(name="shirt_tank", start=TORSO | {"shoulders", "head", "thighs_top"},
         cuts=[("scoop", 0.0, 32.0, 0.52), ("waist", -0.028, "below", -4.0, "free"), ("armhole", "free")],
         offset=0.008, loose=dict(torso=dict(hull=True, hang=0.16, ease=0.008), ramp=0.07),
         tile=0.10, mats=["jersey"], margin=(0.012, 0.030)),
    dict(name="shirt_sweatshirt", start=TORSO | {"shoulders", "upperarms", "forearms", "head", "thighs_top"},
         cuts=[("forearm", 0.95, "tight"), ("neck", 0.014, 18.0), ("waist", -0.036, "below", -3.0, "tight")],
         offset=0.012, loose=dict(torso=dict(hull=True, hang=0.14, ease=0.012),
                                  limbs=dict(hull=True, hang=0.2, ease=(0.010, 0.014)), ramp=0.07),
         tile=0.12, mats=["fleece", "print_1up"], margin=(0.014, 0.030), print=(0.17, -0.06, 0.09),
         bands=[(0, 0.045, "rib"), (2, 0.05, "rib"), (1, 0.018, "rib")]),
    dict(name="shirt_jacket", start=TORSO | {"shoulders", "upperarms", "forearms", "head", "thighs_top"},
         cuts=[("forearm", 0.96, "tight"), ("neck", 0.026, 10.0), ("waist", -0.040, "below", -3.0, "tight")],
         offset=0.018, loose=dict(torso=dict(hull=True, hang=0.12, ease=0.012),
                                  limbs=dict(hull=True, hang=0.18, ease=(0.010, 0.012)), ramp=0.07),
         tile=0.12, mats=["jacket_body", "jacket_sleeve"], margin=(0.016, 0.030), sleeves=1,
         bands=[(0, 0.05, "rib"), (2, 0.055, "rib"), (1, 0.028, "rib")]),
    dict(name="shirt_crop", start={"chest", "belly", "shoulders", "upperarms", "head"},
         cuts=[("arm", 0.56, "free"), ("neck", 0.0, COLLAR_TILT), ("crop", 0.066, "free")],
         offset=0.006, loose=dict(torso=dict(hull=True, hang=0.40, ease=0.002),
                                  limbs=dict(hull=True, hang=0.3, ease=(0.004, 0.008)), ramp=0.05),
         tile=0.10, mats=["jersey"], margin=(0.010, 0.016)),
    # the prize counter's: see-through glowing mesh (what is under it still shows: SHEER), and a sheriff's
    # western shirt (its collar, pockets, placket and snaps added: sheriff_details)
    dict(name="shirt_mesh", start=TORSO | {"shoulders", "upperarms", "forearms", "head", "thighs_top"},
         cuts=[("forearm", 0.93, "tight"), ("neck", 0.0, COLLAR_TILT), ("waist", -0.030, "below", -4.0, "free")],
         offset=0.007, loose=dict(TOP_LOOSE, limbs=dict(hull=True, hang=0.2, ease=(0.006, 0.008)), ramp=0.06),
         tile=0.07, mats=["mesh_top"], margin=(0.014, 0.030),
         bands=[(1, 0.012, "glow_band_top"), (0, 0.016, "glow_band_top"), (2, 0.016, "glow_band_top")]),
    dict(name="pants_mesh", start=HIPS | LEGS - {"feet"} | {"belly"},
         cuts=[("waist", 0.022, "above", 6.0, "tight"), ("leg", 0.90, "tight")],
         offset=0.009, loose=dict(torso=dict(hull=True, hang=0.35, ease=0.005),
                                  limbs=dict(hull=True, hang=0.14, ease=(0.008, 0.014)), ramp=0.08, seat=-0.010),
         tile=0.07, mats=["mesh_bottom"], margin=(0.012, 0.030),
         bands=[(0, 0.026, "glow_band_bottom"), (1, 0.020, "glow_band_bottom")]),
    dict(name="shirt_sheriff", start=TORSO | {"shoulders", "upperarms", "forearms", "head", "thighs_top"},
         cuts=[("forearm", 0.95, "tight"), ("neck", 0.004, COLLAR_TILT), ("waist", -0.036, "below", -4.0, "free")],
         offset=0.011, loose=dict(torso=dict(hull=True, hang=0.14, ease=0.010),
                                  limbs=dict(hull=True, hang=0.2, ease=(0.008, 0.012)), ramp=0.07),
         tile=0.10, mats=["sheriff", "sheriff_trim", "snaps"], margin=(0.014, 0.030),
         bands=[(0, 0.045, "sheriff_trim")], details="sheriff"),
]
# see-through: hides nothing (the skin and what is worn under it are drawn, and not cut for it), and is
# worn over an undershirt or underwear (which the game draws under it: Cosmetics.sheer)
SHEER = {"shirt_mesh", "pants_mesh"}


def sleeve_seam(bm, rig):
    """A seam round the top of each arm (a plane through the shoulder joint):
    the faces it crosses split along it, so a sleeve of another cloth ends
    in a clean line. The sleeves' faces are marked in the face layer 'sleeve'."""
    planes = {}
    for side, sgn in (("Left", 1), ("Right", -1)):
        co = rig.head(side + "Arm") + rig.left * sgn * 0.004
        no = (rig.left * sgn * 0.85 + rig.up * 0.53).normalized()
        planes[side] = (co, no)
        faces = [f for f in bm.faces if side_of(rig, f.calc_center_median()) == side]
        edges = list({e for f in faces for e in f.edges})
        verts = list({v for f in faces for v in f.verts})
        bmesh.ops.bisect_plane(bm, geom=verts + edges + faces, plane_co=co, plane_no=no, dist=1e-7)
    mark = bm.faces.layers.int.get("sleeve") or bm.faces.layers.int.new("sleeve")
    for f in bm.faces:
        c = f.calc_center_median()
        co, no = planes[side_of(rig, c)]
        f[mark] = 1 if (c - co).dot(no) > 0 else 0
    return mark


def band_uv(bm, faces, cut, width):
    """A band's V runs across it, 0 at the cut's edge to 1 at its inner line."""
    uv = bm.loops.layers.uv.verify()
    for f in faces:
        for lp in f.loops:
            lp[uv].uv = (lp[uv].uv[0], min(1.0, max(0.0, -cut.dist(lp.vert.co) / width)))


def make_garment(spec, template, rig, arm, coll, M, tree, smooth_tree, worn):
    """The garment spec names, cut from the body's surface; worn: those built before it (it is worn
    over those of a lower layer)."""
    name = spec["name"]
    me = template.data.copy()
    me.materials.clear()
    bm = bmesh.new()
    bm.from_mesh(me)
    reg = bm.faces.layers.int.get("region")
    keep_faces(bm, [f for f in bm.faces if f[reg] in region_set(spec["start"])])
    groups = [expand_cut(c, rig) for c in spec["cuts"]]
    made = apply_cuts(bm, rig, [c for g in groups for c in g])
    keep_largest_islands(bm)
    cuts, i = [], 0
    for g in groups:
        cuts.append([c for k in range(len(g)) for c in made[i + k]])
        i += len(g)
    # bands of other cloth: split on a clean line while the cloth is still on the skin
    band = bm.faces.layers.int.get("band") or bm.faces.layers.int.new("band")
    for bi, (ci, width, _mat) in enumerate(spec.get("bands", [])):
        for c in cuts[ci]:
            w = width * U
            split_by_field(bm, lambda p, c=c, w=w: c.dist(p) + w, [f for f in bm.faces if c.restrict(f)])
            for f in bm.faces:
                if c.restrict(f) and c.dist(f.calc_center_median()) > -w:
                    f[band] = bi + 1
    sleeve = sleeve_seam(bm, rig) if spec.get("sleeves") else None
    flat = [c for cs in cuts for c in cs]
    kinds = boundary_kinds(bm, flat)
    cover = Coverage(name, bm, kinds, dict(tight=spec["margin"][0], free=spec["margin"][1]))
    tdist = tight_distances(bm, kinds)
    charts = vertex_charts(bm, chart_by_region(rig, reg))
    loose = spec.get("loose")
    if loose and loose.get("seat"):
        # trousers: down to just above the crotch the hips and the tops of the legs are one round (the
        # cloth bridges the seat's cleft and the V at the front); below it, two legs
        groin = REGIONS.index("groin")
        crotch = min((rig.level(v.co) for f in bm.faces if f[reg] == groin for v in f.verts),
                     default=rig.level(rig.mid) - 0.08 * U) + loose["seat"] * U
        for v in bm.verts:
            if charts[v].endswith("_leg") and rig.level(v.co) > crotch:
                charts[v] = "torso"
        torso = dict(loose.get("torso") or {}, **{"from": (crotch - rig.level(rig.mid)) / U,
                                                    "fade": loose.get("fade", CROTCH_FADE)})
        spec = dict(spec, loose=dict(loose, torso=torso))
    orig = {v: v.co.copy() for v in bm.verts}
    # the way each face should face: as the skin it is cut from, wherever that faces the way the body
    # does when smoothed (not under a bulge, or between the toes: cloth bridges those, and faces out)
    bm.normal_update()
    facing = {}
    for f in bm.faces:
        hit = smooth_tree.find_nearest(f.calc_center_median())
        if hit[0] is not None and hit[1].dot(f.normal) > 0.3:
            facing[f] = f.normal.copy()
    band_lines = {}
    for bi, (ci, width, _mat) in enumerate(spec.get("bands", [])):
        band_lines[bi + 1] = (cuts[ci], width * U)
    # out from the skin along normals smoothed over the creases, then draped: smoothed (without
    # shrinking) so that it skims over small bumps; then let out where it is loose
    off = spec["offset"] * U
    nrm = smoothed_normals(bm, 3)
    for v in bm.verts:
        v.co += nrm[v] * off
    taubin(bm, 4)
    drape(bm, smooth_tree, off)
    taubin(bm, 3)
    loosen(bm, rig, spec, charts, tdist)
    taubin(bm, 2)
    # off the skin: where the skin under it is drawn (near its edges) further than where it is hidden
    # (under a see-through one it is drawn all over)
    hidden = {v: cover(orig[v]) > 0 for v in bm.verts} if name not in SHEER else {}
    gap = lambda v: off * (0.35 if hidden.get(v) else 0.8)  # noqa: E731
    # (a trouser leg off its own leg only: pushed off whatever skin is nearest, the inside of one leg
    # can be pushed away from the other thigh and into its own)
    legs = {v for v in bm.verts if charts.get(v, "torso").endswith("_leg")}
    own = leg_sides(bm, template, charts) if name in SHEER else {v: charts[v].split("_")[0] for v in legs}
    push_out(bm, tree, gap, [v for v in bm.verts if v not in legs])
    halves = side_trees(template, rig)
    for sd in ("Left", "Right"):
        push_out(bm, halves[sd], gap, [v for v in legs if own[v] == sd])
    deep = {}
    for v in bm.verts:
        d = min(1.0, max(0.0, cover(orig[v]) / (0.03 * U)))
        deep[v] = d * d * (3 - 2 * d)
    # (a see-through leg is not: the skin where the thighs meet is drawn under it, so each leg wraps
    # its own thigh there - the two legs' cloth crossing inside the other thigh, where neither is seen)
    sided = name not in SHEER
    if sided:
        keep_to_side(bm, rig, charts, deep)
    if any(f[reg] == REGIONS.index("groin") for f in bm.faces):
        # the crotch: one smooth sheet over the hollow between the legs (and the bulge in front) - not
        # see-through cloth: settled, it sank into the bulge, drawn under it (settle)
        cw = crotch_weights(bm, orig, cover, spec.get("crotch", 0.04) * U)
        settle(bm, cw if name not in SHEER else {}, passes=30)
        if name not in SHEER:
            # (see-through cloth moves as the skin it was cut from: smoothed, the crotch of the mesh
            # pants moved unlike the underwear drawn under it, which came through it in a crouch)
            smooth_weights(bm, cw)
        if sided:
            keep_to_side(bm, rig, charts, deep)
    left = untangle(bm, facing)
    if left:
        log(f"  {name}: {left} faces still turned over")
    # clear of what it is worn over, where that is seen
    under = [w for w in worn if worn_over(name, w.name)]
    own_legs = (own, halves) if name in SHEER else None
    for w in under:
        n = clear_of(bm, tree, cover, w, (SHOE_GAP if w.name.startswith("shoes_") else CLEAR_GAP) * U,
                     sheer=name in SHEER, legs=own_legs)
        if n:
            log(f"  {name}: {n} vertices kept clear of {w.name}")
    if name in SHEER:
        # over all that is drawn through it: the skin, and what it is worn over (each point with the
        # leg it follows)
        inside = []
        for ob, room in [(template, WRAP_GAP)] + [(w.ob, WRAP_UNDER) for w in under]:
            inside += [(p, sd, room * U) for p, sd in surface_points(ob, lambda p: cover(tree.find_nearest(p)[0]) > 0)]
        n = wrap_over(bm, tree, inside, WRAP_GAP * U, legs=own_legs)
        if n:
            log(f"  {name}: {n} vertices lifted over the skin and what is under it")
    if under:
        untangle(bm, facing, passes=8)
    smooth_boundary(bm, 3)
    if name in SHEER:
        # (untangled, the cloth can be drawn back in under what it was lifted over: lifted once more)
        wrap_over(bm, tree, inside, WRAP_GAP * U, passes=4, legs=own_legs)
    if spec.get("glue") and tdist:
        # an elastic edge (a waistband, a leg opening, a sock's top) held to the skin it was cut from,
        # fading back to the drape glue metres in: there it moves just as that skin does, and the skin
        # beside it cannot come up through it in a pose (draped, it bridged the creases and moved as
        # the skin it was cut from, not the skin under it, and the top of the thigh came through it)
        # (not between the legs: the cloth there is one sheet over the hollow, settled above, and held
        # to the skin each side of it would fold; the creases at the tops of the legs are held)
        reach = spec["glue"] * U
        crotch = any(f[reg] == REGIONS.index("groin") for f in bm.faces)
        hips = rig.head("Hips")

        def ease(a):
            a = min(1.0, max(0.0, a))
            return a * a * (3 - 2 * a)
        for v in bm.verts:
            d = tdist.get(v)
            if d is None or d >= reach:
                continue
            t = ease(1.0 - d / reach)
            if crotch:
                r = orig[v] - hips
                t *= max(ease((abs(r.dot(rig.left)) - GLUE_MID * U) / (0.030 * U)),
                         ease((r.dot(rig.up) + GLUE_LOW * U) / (0.040 * U)))
            v.co = v.co.lerp(orig[v] + nrm[v] * (GLUE_OFF * U), t)
    # materials: slot 0 the fabric, then whatever else the spec names
    keys = list(spec["mats"])
    for f in bm.faces:
        f.material_index = 0
    tile = spec["tile"] * U
    cylinder_uv(bm, rig, tile, chart_by_region(rig, reg))
    if sleeve is not None:
        for f in bm.faces:
            if f[sleeve]:
                f.material_index = spec["sleeves"]
    for bi, (ci, width, mat) in enumerate(spec.get("bands", [])):
        if mat not in keys:
            keys.append(mat)
        faces = [f for f in bm.faces if f[band] == bi + 1]
        for f in faces:
            f.material_index = keys.index(mat)
        if mat == "sock_stripes":
            # the stripes run round the leg: V across the band (measured on the skin it came from)
            uv = bm.loops.layers.uv.verify()
            lines, w = band_lines[bi + 1]
            for f in faces:
                for lp in f.loops:
                    p = orig.get(lp.vert, lp.vert.co)
                    d = max((c.dist(p) for c in lines if c.restrict(f)), default=-w)
                    lp[uv].uv = (lp[uv].uv[0], min(1.0, max(0.0, -d / w)))
    if spec.get("print"):
        w, lo, hi = spec["print"]
        pk = [k for k in keys if k.startswith("print_")][0]
        add_print(bm, rig, keys.index(pk), w * U, lo * U, hi * U)
    surface = bm_tree(bm)
    hem(bm, off * 0.9 + 0.003 * U)
    bm.normal_update()
    if name in SHEER:
        # what is worn under it and drawn through it, kept inside it
        done = bm_tree(bm)
        for w in under:
            if not w.name.startswith("shoes_"):
                n = tuck(done, tree, cover, w, CLEAR_GAP * U)
                if n:
                    log(f"  {name}: {n} vertices of {w.name} tucked in under it")
    bm.to_mesh(me)
    bm.free()
    ob = new_object(name, me, [g.name for g in template.vertex_groups], arm, coll)
    for k in keys:
        ob.data.materials.append(M[k])
    log(f"  {name}: {tris(ob)} triangles" + (f", over {', '.join(w.name for w in under)}" if under else ""))
    return Worn(name, ob, cover, surface)


# ------------------------------------------------------------------ a sheriff's shirt
def on_surface(tree, o, d, reach=0.5):
    """Where the ray from o along d first meets tree: (point, normal), or None."""
    hit = tree.ray_cast(o, d, reach)
    if hit[0] is None:
        return None
    n = hit[1]
    return hit[0], (n if n.dot(d) < 0 else -n)


def weights_from(ob, src, k=4):
    """ob's vertices weighted as the nearest of src's, so that it moves with src: the bones' weights
    (the four strongest of the k nearest vertices', the nearer counting more) and src's other groups
    (the template's marks, Cover_...) as the nearest vertex has them. (Summed together, a vertex's
    marks - each 1.0 - crowd its bones out of the four kept, and a vertex left with no bone stays
    behind where the armature stands.)"""
    sm = src.data
    kd = KDTree(len(sm.vertices))
    for v in sm.vertices:
        kd.insert(v.co, v.index)
    kd.balance()
    names = {g.index: g.name for g in src.vertex_groups}
    rig = src.find_armature()
    bones = {b.name for b in rig.data.bones if b.use_deform} if rig is not None else set(names.values())
    for g in list(ob.vertex_groups):
        ob.vertex_groups.remove(g)
    groups = {g.name: ob.vertex_groups.new(name=g.name) for g in src.vertex_groups}
    for v in ob.data.vertices:
        acc = {}
        near = kd.find_n(v.co, k)
        for co, i, d in near:
            for ge in sm.vertices[i].groups:
                if names[ge.group] in bones:
                    acc[ge.group] = acc.get(ge.group, 0.0) + ge.weight / (d + 1e-5)
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(x for _, x in top) or 1.0
        for gi, x in top:
            groups[names[gi]].add([v.index], x / tot, 'REPLACE')
        if near:
            for ge in sm.vertices[near[0][1]].groups:
                if names[ge.group] not in bones:
                    groups[names[ge.group]].add([v.index], ge.weight, 'REPLACE')


def patch(s, tree, rig, outline, off, mat, uv_scale=0.05, rows=6, cols=6, thick=0.0012):
    """A flat piece laid on the front of tree (a pocket, its flap, the placket): outline(u, v) gives the
    point (x across to the body's left, z up, in units) of the piece at u, v in 0..1; each is cast
    back onto the surface along -fwd and lifted off it by off (units); a little edge round it."""
    hits = []
    for r in range(rows + 1):
        row = []
        for c in range(cols + 1):
            x, z = outline(c / cols, r / rows)
            o = rig.mid + rig.left * x + rig.up * (z - rig.level(rig.mid)) + rig.fwd * 0.4
            hit = on_surface(tree, o, -rig.fwd)
            if hit is None:
                log(f"  (a patch missed the surface at {x / U:+.3f} m across, {z / U:.3f} m up: left off)")
                return None
            row.append(hit)
        hits.append(row)
    # the surface's normals are its facets': each eased over its neighbours' (twice), so that the piece
    # lies smooth on it, not in steps, and is set off along those
    ns = [[n.copy() for _p, n in row] for row in hits]
    for _ in range(2):
        ns = [[sum((ns[rr][cc] for rr in range(max(0, r - 1), min(rows, r + 1) + 1)
                    for cc in range(max(0, c - 1), min(cols, c + 1) + 1)), Vector()).normalized()
               for c in range(cols + 1)] for r in range(rows + 1)]
    grid = [[(hits[r][c][0] + ns[r][c] * off, ns[r][c]) for c in range(cols + 1)] for r in range(rows + 1)]
    top = [[s.bm.verts.new(p) for p, _n in row] for row in grid]
    low = [[s.bm.verts.new(p - n * thick) for p, n in row] for row in grid]
    for r in range(rows):
        for c in range(cols):
            f = s.bm.faces.new((top[r][c], top[r][c + 1], top[r + 1][c + 1], top[r + 1][c]))
            f.material_index = mat
            f.smooth = True
            for lp in f.loops:
                lp[s.uv].uv = (lp.vert.co.dot(rig.left) / (uv_scale * U), lp.vert.co.dot(rig.up) / (uv_scale * U))
    # its edge, down to the back face (the back itself left open: it lies on the shirt); the fold
    # round the top kept sharp
    ring = [(0, c) for c in range(cols)] + [(r, cols) for r in range(rows)] + \
           [(rows, c) for c in range(cols, 0, -1)] + [(r, 0) for r in range(rows, 0, -1)]
    for i, (r, c) in enumerate(ring):
        r2, c2 = ring[(i + 1) % len(ring)]
        f = s.bm.faces.new((low[r][c], low[r2][c2], top[r2][c2], top[r][c]))
        f.material_index = mat
        e = s.bm.edges.get((top[r][c], top[r2][c2]))
        if e is not None:
            e.smooth = False
    return grid


def snap(s, p, n, rig, radius=0.0032, mat=2):
    """A pearl snap at p on a surface facing n: a low domed button."""
    ref = rig.up - n * rig.up.dot(n)
    s.cylinder(p - n * 0.0006, p + n * 0.0016, radius, seg=12, mat=mat, ref=ref)
    s.disc(p + n * 0.0019, n, ref, radius * 0.82, seg=12, mat=mat)


def sheriff_details(w, rig, template, arm, coll, M):
    """A sheriff's shirt's own parts, on the shirt w as made: a collar (a stand round the neckline and a
    fall turned down over it, pointed at the front), two chest pockets with pointed flaps and a snap
    each, a placket down the front with its snaps, and a strap on each shoulder - each laid on the
    shirt's surface and weighted as the shirt beneath it, then joined to it (one part)."""
    tree = w.surface
    s = Shape()
    nc = neck_centre(rig)

    def above(p, gap):
        """p, or the point gap out from the shirt's surface where p is nearer it than that (or inside)."""
        loc, nrm, _i, _d = tree.find_nearest(p)
        if loc is None:
            return p
        if nrm.dot(p - nc - rig.up * (p - nc).dot(rig.up)) < 0:
            nrm = -nrm
        return p if (p - loc).dot(nrm) >= gap else loc + nrm * gap

    # the collar: round the shirt's neckline (its highest open edge), a stand and a fall turned down
    # over it, pointed at the front
    bm = bmesh.new()
    bm.from_mesh(w.ob.data)
    loops = rim_loops(bm, 24)
    bm.free()
    neck = max(loops, key=lambda lp: sum(rig.level(p) for p in lp) / len(lp)) if loops else None
    if neck is not None:
        def ang(p):
            d = p - nc
            return math.atan2(d.dot(rig.left), d.dot(rig.fwd))
        pts = sorted(neck, key=ang)
        angs = [ang(p) for p in pts]
        two_pi = 2 * math.pi

        def on_neck(th):
            # the neckline where it crosses the half-plane at th: between the points either side of it
            j = next((k for k, a in enumerate(angs) if a >= th), 0)
            i = (j - 1) % len(pts)
            span = (angs[j] - angs[i]) % two_pi or 1e-9
            t = ((th - angs[i]) % two_pi) / span
            return pts[i].lerp(pts[j], min(1.0, max(0.0, t)))
        K = 72
        ring = [-math.pi + two_pi * (i + 0.5) / K for i in range(K)]
        base = [on_neck(th) for th in ring]
        for _ in range(4):          # (the cut neckline is ragged at this scale)
            base = [(base[i - 1] + base[i] * 2 + base[(i + 1) % K]) / 4 for i in range(K)]
        rows = []
        for th, p in zip(ring, base):
            out = (p - nc) - rig.up * (p - nc).dot(rig.up)
            out = out.normalized() if out.length > 1e-6 else rig.fwd
            front = max(0.0, math.cos(th)) ** 2                     # 1 at the front, 0 from the sides back
            pt = min(1.0, max(0.0, (math.radians(42) - abs(th)) / math.radians(30)))
            pt = pt * pt * (3 - 2 * pt)                             # 1 at the points, 0 past 42 degrees
            stand = (0.025 - 0.008 * front) * U
            b0 = p + out * 0.0015 * U
            top = b0 + rig.up * stand - out * 0.002 * U             # (leaning in to the neck a little)
            fold = top + out * 0.007 * U + rig.up * 0.0025 * U
            tip = b0 + out * (0.024 + 0.030 * pt) * U + rig.up * (stand - (0.040 + 0.046 * pt) * U)
            rows.append([b0, top, fold, None, tip])
        keep = [i for i, th in enumerate(ring) if abs(th) > math.radians(6)]
        # the fall lies over the shirt: its edge and its middle kept off it, then evened out round the neck
        for i in keep:
            r = rows[i]
            r[4] = above(r[4], 0.0035 * U)
        for _ in range(3):
            tips = {i: rows[i][4] for i in keep}
            for a, i in enumerate(keep):
                if 0 < a < len(keep) - 1:
                    rows[i][4] = (tips[keep[a - 1]] + tips[i] * 2 + tips[keep[a + 1]]) / 4
            for i in keep:
                rows[i][4] = above(rows[i][4], 0.003 * U)
        for i in keep:
            r = rows[i]
            r[3] = above(r[2].lerp(r[4], 0.5), 0.0045 * U)
        cols = {i: [s.bm.verts.new(q) for q in rows[i]] for i in keep}
        along = 0.0
        for a in range(len(keep) - 1):
            i, j = keep[a], keep[a + 1]
            if j != i + 1:
                continue
            nxt = along + (rows[j][2] - rows[i][2]).length / (0.05 * U)
            for k in range(4):
                f = s.bm.faces.new((cols[i][k], cols[j][k], cols[j][k + 1], cols[i][k + 1]))
                f.material_index = 1
                for lp in f.loops:
                    lp[s.uv].uv = (along if lp.vert in cols[i] else nxt, k / 4.0)
            along = nxt
        # (round the back the ring closes)
        i, j = keep[-1], keep[0]
        if (j - i) % K == 1:
            for k in range(4):
                f = s.bm.faces.new((cols[i][k], cols[j][k], cols[j][k + 1], cols[i][k + 1]))
                f.material_index = 1
    # the chest's height: the pockets' tops a little under the shoulders' line; as wide as the chest
    # there allows (a narrow chest under the arms leaves room for less)
    sh = rig.level(rig.head("LeftArm"))
    chest_top = sh - 0.060 * U

    def half_width(level, sgn):
        x = 0.0
        while x < 0.30 * U:
            o = rig.mid + rig.left * (sgn * x) + rig.up * (level - rig.level(rig.mid)) + rig.fwd * 0.4
            if on_surface(tree, o, -rig.fwd) is None:
                break
            x += 0.004 * U
        return x
    wt = min(half_width(chest_top - 0.034 * U, sgn) for sgn in (1, -1))
    for sgn in (1, -1):
        cx = sgn * 0.50 * wt
        pw, ph = min(0.088 * U, 0.52 * wt), 0.100 * U

        def pocket(u, v, cx=cx, pw=pw, ph=ph):
            return cx + (u - 0.5) * pw, chest_top - 0.040 * U - v * ph

        def flap(u, v, cx=cx, pw=pw):
            # the western flap: straight across the top, down to a point in the middle
            depth = 0.028 * U + 0.018 * U * (1.0 - abs(u - 0.5) * 2)
            return cx + (u - 0.5) * (pw + 0.006 * U), chest_top - 0.034 * U - v * depth

        patch(s, tree, rig, pocket, 0.0025 * U, 1, rows=6, cols=6, thick=0.0025 * U)
        g = patch(s, tree, rig, flap, 0.0050 * U, 1, rows=3, cols=6, thick=0.0030 * U)
        if g is not None:
            p, nrm = g[-1][3]
            snap(s, p + nrm * 0.0005 * U, nrm, rig)
    # the placket down the middle, from the collar to the hem, with its snaps
    low = min(rig.level(v.co) for v in w.ob.data.vertices) + 0.030 * U
    top = rig.level(nc) - 0.030 * U

    def placket(u, v):
        return (u - 0.5) * 0.030 * U, top - v * (top - low)
    g = patch(s, tree, rig, placket, 0.0014 * U, 1, rows=12, cols=2)
    if g is not None:
        for k in range(1, 12, 2):
            p, nrm = g[k][1]
            snap(s, p + nrm * 0.0004 * U, nrm, rig)
    # a strap on each shoulder: from beside the collar out to the top of the arm, a snap at its inner end
    for side, sgn in (("Left", 1), ("Right", -1)):
        a = nc + rig.left * sgn * 0.045 * U
        b = rig.head(side + "Arm") + rig.left * sgn * 0.010 * U
        pts = []
        for i in range(7):
            t = i / 6
            q = a.lerp(b, t)
            row = []
            for e in (-1, 1):
                o = q + rig.fwd * e * 0.016 * U + rig.up * 0.3
                hit = on_surface(tree, o, -rig.up)
                if hit is None:
                    break
                row.append(hit)
            if len(row) == 2:
                pts.append(row)
        if len(pts) < 2:
            continue
        top_v = [[s.bm.verts.new(p + nrm * 0.0028 * U) for p, nrm in row] for row in pts]
        for i in range(len(pts) - 1):
            f = s.bm.faces.new((top_v[i][0], top_v[i + 1][0], top_v[i + 1][1], top_v[i][1]))
            f.material_index = 1
        p, nrm = pts[0][0][0].lerp(pts[0][1][0], 0.5), pts[0][0][1]
        snap(s, p + nrm * 0.0032 * U + (b - a).normalized() * 0.010 * U, nrm, rig, radius=0.0028)
    bmesh.ops.recalc_face_normals(s.bm, faces=s.bm.faces)
    me = bpy.data.meshes.new(w.name + "_details")
    s.bm.to_mesh(me)
    s.bm.free()
    det = new_object(w.name + "_details", me, [], arm, coll)
    for m in w.ob.data.materials:
        det.data.materials.append(m)
    weights_from(det, w.ob)
    name = w.name
    ob = join([w.ob, det], name)
    w.ob, w.cells = ob, [ob]
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    w.surface = bm_tree(bm)             # (a necklace lies over the collar and the placket)
    bm.free()
    log(f"  {name}: collar, pockets, placket and straps added ({tris(ob)} triangles)")


# ------------------------------------------------------------------ the cells
REFINE = 0.020           # metres: the longest edge left where a garment's coverage may cross the skin


def refine(bm, g, flag, longest, rounds=6):
    """The flagged faces of bm cut smaller, flat (each long edge halved), wherever the zero of g may
    run through one unseen. g is a distance (it changes no faster than one along the surface), so a
    face can hold some of its zero only if a corner or an edge's middle is nearer it than half the
    face's longest edge. Left
    whole, a big face of the decimated body over a narrow panel of a garment (the briefs' sides) has
    every corner outside the panel's margins and is drawn, though most of it is under the cloth (and
    shows through it)."""
    for _ in range(rounds):
        edges, at = set(), {}
        for f in bm.faces:
            if not f[flag]:
                continue
            ls = [e.calc_length() for e in f.edges]
            if max(ls) <= longest:
                continue
            # (every point of a triangle is within half its longest edge of a corner or an edge's middle)
            for k in list(f.verts) + list(f.edges):
                if k not in at:
                    at[k] = abs(g(k.co if isinstance(k, bmesh.types.BMVert) else
                                  (k.verts[0].co + k.verts[1].co) / 2))
            if min(at[k] for k in list(f.verts) + list(f.edges)) < 0.5 * max(ls):
                edges.update(e for e, ln in zip(f.edges, ls) if ln > longest)
        if not edges:
            return
        bmesh.ops.subdivide_edges(bm, edges=list(edges), cuts=1, use_grid_fill=False)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])


def split_fields(bm, fields, skin=None):
    """bm's faces split along the zero of each field (name -> Coverage), cut finer first where one
    crosses them (refine). skin maps a point of bm to the body's surface, where the fields are
    measured (None: bm is the body)."""
    at = skin or (lambda p: p)
    if bm.faces.layers.int.get("cell") is None:
        bm.faces.layers.int.new("cell")         # (made now: a new layer later loses the faces' handles)
    near = bm.faces.layers.int.get("near") or bm.faces.layers.int.new("near")
    for name, cov in fields.items():
        g = (lambda p, cov=cov: cov(at(p)))
        for f in bm.faces:
            f[near] = int(any(cov.on(at(v.co), 0.02 * U) or cov.over(at(v.co)) is not None for v in f.verts))
        refine(bm, g, near, REFINE * U)
        faces = [f for f in bm.faces if f[near]]
        if faces:
            split_by_field(bm, g, faces)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])


def hide_sets(bm, fields, skin=None):
    """Each face's set of the fields > 0 at its middle: what hides it."""
    at = skin or (lambda p: p)
    out = {}
    for f in bm.faces:
        c = at(f.calc_center_median())
        out[f] = frozenset(n for n, cov in fields.items()
                           if (cov.on(c, 0.03 * U) or cov.over(c) is not None) and cov(c) > 0)
    return out


def cell_objects(bm, sets, base_of, src_me, groups, arm, coll):
    """One object per (base name, hide set): <base> for what nothing hides, <base>~1, ~2 ... for the
    rest (in a fixed order: fewer hiders first). Returns [(object, hide set)]."""
    keys = sorted({(base_of(f), s) for f, s in sets.items()},
                  key=lambda k: (k[0], len(k[1]), sorted(k[1])))
    cell = bm.faces.layers.int.get("cell") or bm.faces.layers.int.new("cell")
    index = {k: i for i, k in enumerate(keys)}
    for f, s in sets.items():
        f[cell] = index[(base_of(f), s)]
    out, count = [], {}
    for k in keys:
        base, s = k
        if s:
            count[base] = count.get(base, 0) + 1
            name = f"{base}~{count[base]}"
        else:
            name = base
        part = bm.copy()
        lay = part.faces.layers.int.get("cell")
        bmesh.ops.delete(part, geom=[f for f in part.faces if f[lay] != index[k]], context='FACES')
        bmesh.ops.delete(part, geom=[v for v in part.verts if not v.link_faces], context='VERTS')
        me = bpy.data.meshes.new(name)
        part.to_mesh(me)
        part.free()
        for m in src_me.materials:
            me.materials.append(m)
        ob = new_object(name, me, groups, arm, coll)
        out.append((ob, s))
    return out


def body_cells(template, worn, arm, coll):
    """The body cut along every garment's coverage (exactly where each starts hiding the skin), in
    cells named by what hides them: body_head (above the collar: left out in the first person) and
    body, and body_head~k / body~k for each set of garments that hides some of it. Each garment's
    "covers" gains the cells it hides."""
    bm = bmesh.new()
    bm.from_mesh(template.data)
    reg = bm.faces.layers.int.get("region")
    head = REGIONS.index("head")
    fields = {w.name: w.cover for w in worn if w.name not in SHEER}
    split_fields(bm, fields)
    sets = hide_sets(bm, fields)
    cells = cell_objects(bm, sets, lambda f: "body_head" if f[reg] == head else "body", template.data,
                         [g.name for g in template.vertex_groups], arm, coll)
    bm.free()
    covers = {}
    for ob, s in cells:
        ob["covers"] = ""
        for n in s:
            covers.setdefault(n, []).append(ob.name)
    log("  body cells: " + ", ".join(f"{ob.name} ({len(ob.data.polygons)}: {'+'.join(sorted(s)) or '-'})"
                                     for ob, s in cells))
    return [ob for ob, _s in cells], covers


def garment_cells(w, worn, tree, arm, coll):
    """w cut along the coverage of each garment worn over it, in cells named <name>, <name>~1 ...
    (by what hides them). Returns what each outer garment hides of it."""
    outers = {o.name: o.cover for o in worn if worn_over(o.name, w.name) and o.name not in SHEER}
    if not outers:
        return {}
    bm = bmesh.new()
    bm.from_mesh(w.ob.data)

    def skin(p):
        loc = tree.find_nearest(p)[0]
        return loc if loc is not None else p
    split_fields(bm, outers, skin)
    sets = hide_sets(bm, outers, skin)
    if not any(sets.values()):
        bm.free()
        return {}
    groups = [g.name for g in w.ob.vertex_groups]
    old = w.ob
    old.name = w.name + "_uncut"            # (its name goes to the cell nothing hides)
    cells = cell_objects(bm, sets, lambda f: w.name, old.data, groups, arm, coll)
    bm.free()
    bpy.data.objects.remove(old, do_unlink=True)
    covers = {}
    for ob, s in cells:
        for n in s:
            covers.setdefault(n, []).append(ob.name)
    w.cells = [ob for ob, _s in cells]
    w.ob = w.cells[0]
    log(f"  {w.name}: cells " + ", ".join(f"{ob.name} ({'+'.join(sorted(s)) or '-'})" for ob, s in cells))
    return covers


def dress(template, worn, rig, arm, coll, tree):
    """The body's cells and each garment's, and what each garment hides ("covers": the cells' names,
    on every cell of the garment)."""
    covers = {w.name: [] for w in worn}
    for w in worn:
        w.cover.drape(w.ob, tree)
    for w in worn:
        for outer, names in garment_cells(w, worn, tree, arm, coll).items():
            covers[outer] += names
    body, hidden = body_cells(template, worn, arm, coll)
    for n, names in hidden.items():
        covers[n] += names
    for w in worn:
        for ob in w.cells:
            ob["covers"] = ",".join(covers[w.name])
        log(f"  {w.name} covers {len(covers[w.name])} cells")
    return body + [ob for w in worn for ob in w.cells]


# ================================================================== shoes
SHOES = (
    # collar: the opening's rim, metres above the floor (at the back, the sides, the front: a low shoe's
    # dips under the ankle bones); sole: metres thick (the foot stands down in it); toe_room: metres
    # of shoe in front of the toes; spring: how far the toe of the sole turns up; toe_cap: a rubber
    # cap this high round the toe (0: none); arch: a boot sole's gap under the arch (a heel block in
    # front of it); laces: how many, up the lacing from the toe box to the collar's front
    # front of the foot (over the instep: the tongue's top); tongue: its half width, metres; roll: the
    # padded rim round the opening, its radius
    dict(name="shoes_sneakers", collar=(0.070, 0.058, 0.098), off=0.008, sole=0.024, toe_room=0.020,
         spring=0.010, toe_cap=0.040, arch=0.0, laces=6, tongue=0.020, roll=0.0055, upper="canvas",
         bottom="rubber", lace="laces", covers="feet"),
    dict(name="shoes_hightops", collar=(0.142, 0.136, 0.152), off=0.009, sole=0.024, toe_room=0.020,
         spring=0.010, toe_cap=0.040, arch=0.0, laces=9, tongue=0.020, roll=0.006, upper="canvas",
         bottom="rubber", lace="laces", covers="feet"),
    dict(name="shoes_boots", collar=(0.196, 0.190, 0.200), off=0.009, sole=0.030, toe_room=0.016,
         spring=0.006, toe_cap=0.0, arch=0.008, laces=10, tongue=0.019, roll=0.0045, upper="leather_boot",
         bottom="rubber_dark", lace="laces_boot", covers="feet,calves"),
    # the prize counter's: sneakers with a strip of lights round each sole (lights: each foot's own
    # material, lit by the game as that foot comes down), and clown shoes - a round toe twice the foot's
    # width far out in front (bulb: how much wider than the ball its round is; bulb_out: how much of that
    # goes to the outside), turned out (splay, degrees) so the two toes stand apart, a thick yellow sole
    dict(name="shoes_lightup", collar=(0.074, 0.062, 0.100), off=0.008, sole=0.030, toe_room=0.020,
         spring=0.010, toe_cap=0.040, arch=0.0, laces=6, tongue=0.020, roll=0.0055, upper="canvas",
         bottom="rubber", lace="laces", covers="feet", lights=True),
    dict(name="shoes_clown", collar=(0.072, 0.060, 0.100), off=0.010, sole=0.028, toe_room=0.110,
         spring=0.022, toe_cap=0.0, arch=0.0, laces=4, tongue=0.024, roll=0.0075, upper="clown_upper",
         bottom="clown_sole", lace="clown_laces", covers="feet", bulb=0.55, bulb_out=1.0, splay=7.0),
)
SHIN_FRONT = 0.034          # metres from the ankle's joint forward to the front of the shin
SHOE_VOXEL = 0.003          # metres: the remesh that melts the last, the foot and the leg into one upper
SHOE_TRIS = 3600            # the uppers of both feet
SHAFT_TAPER = 0.050         # metres above the ankle's joint where a high shoe's walls have closed in to the leg
HEEL_HUG = 0.035            # metres above the floor where a low shoe's heel counter starts to close in (shoe_last)
COLLAR_HUG = 0.020          # metres below its collar that a shoe's upper is drawn in to the ankle (hug_collar)
COLLAR_SNUG = 0.5           # ... to this much of its room off the skin (a padded collar hugs the ankle)


class Planted:
    """The model standing (its idle's first frame), where the shoes are made: round feet set down flat
    on the floor. The generic models' rest pose has the feet tipped up onto the toes (the masculine's
    heel 7 cm off the floor, the feminine's 3), and shoes made round that with a flat sole sank their
    heels into the floor once the feet were set down, and let the heel out of their backs. Each shoe
    made here is taken back to the rest pose through its own weights (the skinning undone: unpose),
    so that standing poses it as it was made. Here: the template posed (a copy: the same vertices,
    groups and regions), the rig posed, a BVH of the posed skin; the socks posed for the shoes to keep
    clear of (worn); and to_rest, from a point of the posed skin to the same point of the skin at rest
    (the coverage is made posed and kept at rest, as every garment's is)."""

    def __init__(self, arm, action, template):
        frame = bpy.context.scene.frame_current
        LA.use(arm, action)
        bpy.context.scene.frame_set(int(action.frame_range[0]))
        bpy.context.view_layer.update()
        W, Wi = arm.matrix_world, arm.matrix_world.inverted()
        self.M = {b.name: W @ b.matrix @ b.bone.matrix_local.inverted() @ Wi
                  for b in arm.pose.bones if b.bone.use_deform}
        self.rig = Rig(arm, posed=True)
        arm.animation_data.action = None
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.scene.frame_set(frame)
        bpy.context.view_layer.update()
        rest = [v.co.copy() for v in template.data.vertices]
        posed = self.posed(template)
        me = template.data.copy()
        me.name = "planted_template"
        for v, p in zip(me.vertices, posed):
            v.co = p
        me.update()
        ob = bpy.data.objects.new("planted_template", me)
        for g in template.vertex_groups:
            ob.vertex_groups.new(name=g.name)
        m = ob.modifiers.new("Armature", 'ARMATURE')       # (what transfer_weights reads the bones from)
        m.object = arm
        m.show_viewport = m.show_render = False
        self.template = ob
        self.tree = body_tree(ob)
        tris = []
        for p in template.data.polygons:
            vs = p.vertices
            tris += [(vs[0], vs[i], vs[i + 1]) for i in range(1, len(vs) - 1)]
        self._tris, self._rest, self._posed = tris, rest, posed
        self._ptree = BVHTree.FromPolygons(posed, tris)
        log(f"  the feet planted for the shoes ({action.name}, frame {int(action.frame_range[0])})")

    def skinning(self, ob, v, names):
        """The blend of its bones' moves that skins vertex v of ob (None: no bone weighs on it)."""
        S, tot = None, 0.0
        for ge in v.groups:
            Mb = self.M.get(names[ge.group])
            if Mb is None or ge.weight <= 0.0:
                continue
            S = Mb * ge.weight if S is None else S + Mb * ge.weight
            tot += ge.weight
        return None if S is None else S * (1.0 / tot)

    def posed(self, ob):
        """ob's vertices (world space, at rest) as the pose puts them."""
        names = {g.index: g.name for g in ob.vertex_groups}
        out = []
        for v in ob.data.vertices:
            S = self.skinning(ob, v, names)
            out.append(v.co.copy() if S is None else S @ v.co)
        return out

    def unpose(self, ob):
        """ob made posed: each vertex moved to where the pose takes it from (its weights' skinning undone)."""
        names = {g.index: g.name for g in ob.vertex_groups}
        for v in ob.data.vertices:
            S = self.skinning(ob, v, names)
            if S is not None:
                v.co = S.inverted_safe() @ v.co
        ob.data.update()

    def to_rest(self, p):
        """A point of the posed skin (or near it): the same place on the skin at rest."""
        loc, _n, i, _d = self._ptree.find_nearest(p)
        if loc is None:
            return p.copy()
        a, b, c = self._tris[i]
        P, R = self._posed, self._rest
        return barycentric_transform(p, P[a], P[b], P[c], R[a], R[b], R[c])

    def worn(self, w):
        """w (worn under the shoes) as posed: its surface posed, its coverage read where on the skin at
        rest a posed point is."""
        polys = [tuple(p.vertices) for p in w.ob.data.polygons]
        return Worn(w.name, w.ob, ThroughRest(w.cover, self.to_rest), BVHTree.FromPolygons(self.posed(w.ob), polys))

    def free(self):
        me = self.template.data
        bpy.data.objects.remove(self.template, do_unlink=True)
        bpy.data.meshes.remove(me)


class ThroughRest:
    """A coverage (made at rest) read at points of the posed skin (Planted.to_rest)."""

    def __init__(self, cover, to_rest):
        self.cover, self.to_rest = cover, to_rest

    def on(self, p, tol=3e-5):
        return self.cover.on(self.to_rest(p), tol)

    def __call__(self, p):
        return self.cover(self.to_rest(p))


def shoe_frame(template, rig, side, splay=0.0):
    """One foot's frame: O at the back of its heel, on the floor (the foot's lowest point); X along the
    foot (toward the toes, level), Y to its left, Z up; length: heel to toe tip; pts: (x, y, z) of the
    foot's skin in it; ankle: its joint. splay: degrees X is turned out from the foot's line (a long
    shoe's toe kept clear of the other shoe's)."""
    me = template.data
    reg = me.attributes["region"].data
    feet = REGIONS.index("feet")
    idx = set()
    for p in me.polygons:
        if reg[p.index].value == feet and side_of(rig, p.center) == side:
            idx.update(p.vertices)
    pts = [me.vertices[i].co.copy() for i in idx]
    floor = min(rig.level(p) for p in pts)
    X = rig.head(side + "ToeBase") - rig.head(side + "Foot")
    X = (X - rig.up * X.dot(rig.up)).normalized()
    if splay:
        out = rig.up.cross(X).normalized() * (1.0 if side == "Left" else -1.0)
        X = (X * math.cos(math.radians(splay)) + out * math.sin(math.radians(splay))).normalized()
    Y = rig.up.cross(X).normalized()
    x0 = min(p.dot(X) for p in pts)
    heel = [p for p in pts if p.dot(X) < x0 + 0.03 * U]
    O = X * x0 + Y * (sum(p.dot(Y) for p in heel) / len(heel)) + rig.up * floor
    loc = [((p - O).dot(X), (p - O).dot(Y), (p - O).dot(rig.up)) for p in pts]
    return dict(O=O, X=X, Y=Y, Z=rig.up.copy(), floor=floor, length=max(q[0] for q in loc), pts=loc,
                ankle=rig.head(side + "Foot"), knee=rig.head(side + "Leg"), side=side)


def shoe_at(fr, x, y, z):
    return fr["O"] + fr["X"] * x + fr["Y"] * y + fr["Z"] * z


def shoe_collar(rig, fr, spec):
    """> 0 above the shoe's opening: its rim runs round the ankle at the collar's heights (back,
    sides, front), smoothly between."""
    back, sides, front = spec["collar"]
    a1 = (front - back) / 2
    a0 = ((front + back) / 2 + sides) / 2
    a2 = ((front + back) / 2 - sides) / 2
    A, X, Y, floor = fr["ankle"], fr["X"], fr["Y"], fr["floor"]
    shin = SHIN_FRONT * U

    def g(p):
        d = p - A
        dx = d.dot(X)
        phi = math.atan2(d.dot(Y), dx)
        rim = (a0 + a1 * math.cos(phi) + a2 * math.cos(2 * phi)) * U
        # in front of the shin the rim climbs steeply: the upper closes over the instep (the tongue
        # and the laces lie on it), the opening is only round the ankle
        rim += 1.5 * max(0.0, dx - shin)
        return (rig.level(p) - floor) - rim
    return g


def shoe_top(rig, side, spec, fr=None):
    """A level plane above the whole collar (what of the leg the upper takes in before the collar cuts
    it), normal up."""
    fr = fr or {"ankle": rig.head(side + "Foot"), "floor": None}
    floor = fr["floor"] if fr["floor"] is not None else rig.level(rig.head(side + "Foot")) - 0.08 * U
    co = fr["ankle"] + rig.up * (floor + (max(spec["collar"]) + 0.04) * U - rig.level(fr["ankle"]))
    return co, rig.up.copy()


def last_outline(fr, spec, off):
    """The shoe's plan round one foot: f(x) -> (centre y, half width) along its length, x from the
    back of the heel (a little behind the foot) to the toe (toe_room in front of the toes): narrow and
    round at the heel, widest across the ball, a broad round toe; clear of the foot by off."""
    L = fr["length"]
    heel_room, toe_room = 0.004 * U, spec["toe_room"] * U
    K = 28
    xs = [L * (k + 0.5) / K for k in range(K)]
    lo, hi = [], []
    for x in xs:
        sel = [q for q in fr["pts"] if abs(q[0] - x) < L / K]
        lo.append(min((q[1] for q in sel), default=0.0))
        hi.append(max((q[1] for q in sel), default=0.0))
    for _ in range(2):
        lo = [lo[0]] + [(lo[i - 1] + lo[i] * 2 + lo[i + 1]) / 4 for i in range(1, K - 1)] + [lo[-1]]
        hi = [hi[0]] + [(hi[i - 1] + hi[i] * 2 + hi[i + 1]) / 4 for i in range(1, K - 1)] + [hi[-1]]
    hw_m = [(h - l) / 2 + off for l, h in zip(lo, hi)]
    yc_m = [(h + l) / 2 for l, h in zip(lo, hi)]
    kb = max(range(K // 2, K), key=lambda i: hw_m[i])          # the ball: widest
    kh = max(1, int(0.16 * K))
    x_h, x_b = xs[kh], xs[kb]
    hw_h, hw_b = hw_m[kh], hw_m[kb]
    end = L + toe_room

    def interp(arr, x):
        t = min(K - 1.0, max(0.0, x / L * K - 0.5))
        i = min(K - 2, int(t))
        return arr[i] + (arr[i + 1] - arr[i]) * (t - i)

    def f(x):
        if x <= x_h:
            hw = hw_h * math.sqrt(max(0.0, 1.0 - ((x_h - x) / (x_h + heel_room)) ** 2))
            return yc_m[kh], hw
        if x >= x_b:
            u = min(1.0, (x - x_b) / (end - x_b))
            hw = hw_b * max(0.0, 1.0 - u ** 2.4) ** (1 / 2.4)
            if not bulb:
                return yc_m[kb], hw
            # a round toe, wider than the ball: a circle at the shoe's end, its middle moved out from the
            # foot's by out (and the narrowing front with it past the toes, so the two end in one tip)
            v = min(1.0, max(0.0, (x - L) / (end - L)))
            yt = yc_m[kb] + out * v * v * (3 - 2 * v)
            lo, hi = yt - hw, yt + hw
            d = (x - xc) / R
            c = R * math.sqrt(max(0.0, 1.0 - d * d))
            if c > 0:
                lo, hi = min(lo, yc_m[kb] + out - c), max(hi, yc_m[kb] + out + c)
            return (lo + hi) / 2, (hi - lo) / 2
        t = (x - x_h) / (x_b - x_h)
        sm = t * t * (3 - 2 * t)
        return interp(yc_m, x), max(interp(hw_m, x), hw_h + (hw_b - hw_h) * sm)
    bulb = spec.get("bulb", 0.0)
    R = hw_b * (1.0 + bulb)
    xc = end - R
    # (bulb_out: the share of the round's width past the ball's that goes to the outside of the foot)
    out = (1.0 if fr["side"] == "Left" else -1.0) * (R - hw_b) * spec.get("bulb_out", 0.0)
    f.bulb = (xc, R) if bulb else None
    return f, -heel_room, end


def shoe_last(fr, spec, off, outline):
    """The shoe's own shape round one foot (closed): the plan lofted in rounded sections from inside
    the sole up to a low toe box, over the instep, and high at the back (the collar cuts the walls
    down later)."""
    f, x_start, x_end = outline
    L = fr["length"]
    K = 28
    xs = [L * (k + 0.5) / K for k in range(K)]
    top = []
    for x in xs:
        top.append(max((q[2] for q in fr["pts"] if abs(q[0] - x) < L / K), default=0.03 * U))
    for _ in range(2):
        top = [top[0]] + [(top[i - 1] + top[i] * 2 + top[i + 1]) / 4 for i in range(1, K - 1)] + [top[-1]]

    def top_at(x):
        t = min(K - 1.0, max(0.0, x / L * K - 0.5))
        i = min(K - 2, int(t))
        return top[i] + (top[i + 1] - top[i]) * (t - i)
    rear = (max(spec["collar"]) + 0.03) * U
    x_throat, x_box = 0.42 * L, 0.74 * L
    base = spec["sole"] * U - 0.004 * U
    box_h = top_at(x_box) + off

    bulb = getattr(f, "bulb", None)

    def height(x):
        if x <= x_throat:
            return rear
        if x < x_box:
            t = (x - x_throat) / (0.08 * L)
            h = top_at(x) + off
            h = h if t >= 1 else rear + (h - rear) * (t * t * (3 - 2 * t))
        else:
            u = min(1.0, (x - x_box) / (x_end - x_box))
            tip = base + 0.018 * U
            h = tip + (box_h - tip) * max(0.0, 1.0 - u ** 2.6) ** (1 / 2.6)
            h = max(h, top_at(x) + off) if x <= L else h
        if bulb:
            # the clown's toe: a dome over its round, nearly as high as it is wide
            xc, R = bulb
            d = (x - xc) / R
            h = max(h, base + 0.85 * R * math.sqrt(max(0.0, 1.0 - d * d)))
        return h
    # a high shoe's walls (the plan of the heel and the midfoot, stood up to the collar) drawn in above
    # the ankle to the leg's line, closing on it SHAFT_TAPER up: above that the shaft is the leg's own
    # (foot_volume's tube round it), as a boot's or a high-top's is, not a block round the whole heel
    # A low shoe's heel counter and sides close in round the ankle likewise, from above the heel's bulge
    # to the collar, behind the front of the shin (stood straight up from the plan, the back of a
    # sneaker's collar stood 2 cm off the Achilles, open like a slipper's)
    local = lambda p: Vector(((p - fr["O"]).dot(fr["X"]), (p - fr["O"]).dot(fr["Y"]), (p - fr["O"]).dot(fr["Z"])))  # noqa: E731
    ank, knee = local(fr["ankle"]), local(fr["knee"])
    high = min(spec["collar"]) > 0.10
    z0, z1 = (ank.z, ank.z + SHAFT_TAPER * U) if high else (HEEL_HUG * U, spec["collar"][0] * U)
    shin = SHIN_FRONT * U

    def drawn_in(x, y, z):
        if z <= z0:
            return x, y
        s = min(1.0, (z - z0) / (z1 - z0))
        s = s * s * (3 - 2 * s)
        if not high:
            u = min(1.0, max(0.0, (ank.x + shin - x) / shin))
            s *= u * u * (3 - 2 * u)
        t = (z - ank.z) / (knee.z - ank.z)
        ax, ay = ank.x + (knee.x - ank.x) * t, ank.y + (knee.y - ank.y) * t
        return x + (ax - x) * s, y + (ay - y) * s
    bm = bmesh.new()
    M, n = 24, 2.6
    rings = []
    N = 34
    for k in range(1, N):
        x = x_start + (x_end - x_start) * (0.5 - 0.5 * math.cos(math.pi * k / N))
        yc, hw = f(x)
        hw = max(hw, 0.002 * U)
        H = height(x)
        ring = []
        for i in range(M):
            th = 2 * math.pi * i / M
            cy, sy = math.cos(th), math.sin(th)
            y = yc + hw * math.copysign(abs(cy) ** (2 / n), cy)
            z = base + (H - base) * abs(sy) ** (2 / n) if sy >= 0 else base - 0.004 * U * abs(sy)
            px, py = drawn_in(x, y, z)
            ring.append(bm.verts.new(shoe_at(fr, px, py, z)))
        rings.append(ring)
    for r0, r1 in zip(rings, rings[1:]):
        for i in range(M):
            j = (i + 1) % M
            bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
    for ring, x, flip in ((rings[0], x_start, True), (rings[-1], x_end, False)):
        yc, _hw = f(x)
        tip = bm.verts.new(shoe_at(fr, x, yc, (base + min(height(x), 0.05 * U)) / 2))
        for i in range(M):
            j = (i + 1) % M
            bm.faces.new((ring[j], ring[i], tip) if flip else (ring[i], ring[j], tip))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm, height


def shoe_sole(bm, fr, spec, outline, mat, band=None):
    """The sole (closed): the plan's outline a little wider than the upper, from just under the floor
    to sole high, its edges rounded; the toe turned up; a boot's with a gap under the arch. band: a
    material for a strip round the middle of its wall (a light-up sole's lights), a little set in."""
    f, x_start, x_end = outline
    L = fr["length"]
    lip, h = 0.004 * U, spec["sole"] * U
    spring, arch = spec["spring"] * U, spec["arch"] * U
    N = 40
    xs = [x_start + (x_end - x_start) * (0.5 - 0.5 * math.cos(math.pi * k / N)) for k in range(1, N)]

    def lift(x):
        u = (x - (L - 0.01 * U)) / (x_end - (L - 0.01 * U))
        return spring * max(0.0, u) ** 2

    def gap(x):
        if arch <= 0:
            return 0.0
        a, b = 0.30 * L, 0.54 * L
        if x <= a or x >= b:
            return 0.0
        t = (x - a) / (b - a)
        return arch * min(1.0, t / 0.12, (1 - t) / 0.25)
    pts = [(x, -1) for x in xs] + [(x, 1) for x in reversed(xs)]
    loops = []
    # (inset, height): the bottom's face, its rounded edge, the wall (a strip of lights in it), the top
    rings = [(0.004, -0.003, True), (0.0, 0.001, True)]
    if band is not None:
        rings += [(0.0, h / U * 0.30, False), (0.0006, h / U * 0.32, False), (0.0006, h / U * 0.68, False),
                  (0.0, h / U * 0.70, False)]
    rings += [(0.0, h / U - 0.004, False), (0.002, h / U, False)]
    for inset, z, follows_gap in rings:
        ring = []
        for x, sgn in pts:
            yc, hw = f(x)
            hw = max(0.0, hw + lip - inset * U)
            zz = z * U + lift(x) + (gap(x) if follows_gap else 0.0)
            ring.append(bm.verts.new(shoe_at(fr, x, yc + sgn * hw, zz)))
        loops.append(ring)
    n = len(pts)
    made, lit = [], []
    for k, (r0, r1) in enumerate(zip(loops, loops[1:])):
        for i in range(n):
            j = (i + 1) % n
            fc = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            (lit if band is not None and k == 3 else made).append(fc)
    made.append(bm.faces.new(list(reversed(loops[0]))))
    made.append(bm.faces.new(loops[-1]))
    ret = bmesh.ops.triangulate(bm, faces=made[-2:], quad_method='BEAUTY', ngon_method='BEAUTY')
    for fc in made[:-2] + ret["faces"]:
        fc.material_index = mat
    for fc in lit:
        fc.material_index = band
    return made + lit


def lacing(fr, spec, height):
    """The lacing's line up the top of the foot (from behind the toe box to over the collar's front):
    its start and stop (x, z in the shoe's frame), its direction and the way out from it."""
    L = fr["length"]
    start = (0.68 * L, height(0.68 * L))
    stop = ((fr["ankle"] - fr["O"]).dot(fr["X"]) + 0.030 * U, spec["collar"][2] * U + 0.010 * U)
    tan = (fr["X"] * (stop[0] - start[0]) + fr["Z"] * (stop[1] - start[1])).normalized()
    out = (fr["Z"] - tan * fr["Z"].dot(tan)).normalized()
    return start, stop, tan, out


def shoe_tongue(bm, fr, spec, tree, outline, height, mat):
    """The tongue: a padded strip lying on the upper along the lacing (centred on the instep's ridge),
    standing a little proud of the collar at its top. Returns its sections (each a row of points
    across it, from its inside edge to its outside), for the laces."""
    f, _x0, _x1 = outline
    start, stop, tan, out = lacing(fr, spec, height)
    S, J = 16, 4
    rows = []
    prev = None
    for k in range(S + 1):
        t = k / S
        x = start[0] + (stop[0] - start[0]) * t
        z = start[1] + (stop[1] - start[1]) * t
        yc, _hw = f(min(x, 0.7 * fr["length"]))
        p = shoe_at(fr, x, yc, z)
        # the ridge: where across the foot the upper stands highest
        best = None
        for i in range(-6, 7):
            q = p + fr["Y"] * (0.005 * U * i)
            hit = tree.ray_cast(q + out * 0.06 * U, -out, 0.12 * U)
            if hit[0] is not None and (best is None or (hit[0] - p).dot(out) > best[0]):
                best = ((hit[0] - p).dot(out), i)
        ridge = yc + (0.005 * U * best[1] if best else 0.0)
        rows.append([ridge, x, z])
    for _ in range(3):
        ys = [r[0] for r in rows]
        for k in range(1, S):
            rows[k][0] = (ys[k - 1] + ys[k] * 2 + ys[k + 1]) / 4
    w = spec["tongue"] * U
    lift = 0.0026 * U
    grid = []
    for k, (ridge, x, z) in enumerate(rows):
        hw = w * (1.0 - 0.18 * k / S)
        row = []
        for j in range(-J, J + 1):
            q = shoe_at(fr, x, ridge + hw * j / J, z)
            hit = tree.ray_cast(q + out * 0.06 * U, -out, 0.12 * U)
            if hit[0] is not None:
                c = hit[0] + out * lift
            elif prev is not None:
                # above the upper (the tongue's top, over the collar): carried on up the lacing's line
                c = prev[j + J] + tan * ((stop[0] - start[0]) ** 2 + (stop[1] - start[1]) ** 2) ** 0.5 / S
            else:
                c = q
            row.append(c)
        grid.append(row)
        prev = row
    # its top rounded off
    top, under = [], []
    for row in grid:
        top.append([bm.verts.new(c) for c in row])
        under.append([bm.verts.new(c - out * 0.0018 * U) for c in row])
    faces = []
    for a, b in zip(range(S), range(1, S + 1)):
        for j in range(2 * J):
            faces.append(bm.faces.new((top[a][j], top[a][j + 1], top[b][j + 1], top[b][j])))
            faces.append(bm.faces.new((under[a][j + 1], under[a][j], under[b][j], under[b][j + 1])))
    for a, b in zip(range(S), range(1, S + 1)):
        for j in (0, 2 * J):
            faces.append(bm.faces.new((top[a][j], top[b][j], under[b][j], under[a][j])))
    for k in (0, S):
        for j in range(2 * J):
            faces.append(bm.faces.new((top[k][j], under[k][j], under[k][j + 1], top[k][j + 1])))
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    uv = bm.loops.layers.uv.verify()
    for fc in faces:
        fc.material_index = mat
        for lp in fc.loops:
            c = lp.vert.co - fr["O"]
            lp[uv].uv = (c.dot(fr["Y"]) / (0.08 * U), c.dot(tan) / (0.08 * U))
    return grid


def shoe_laces(bm, fr, spec, grid, mat):
    """Laces across the tongue, count of them up its length, each a cord from one edge of it to the
    other, lying over it."""
    count = spec["laces"]
    S = len(grid) - 1
    r = 0.0016 * U
    for k in range(count):
        t = 0.06 + 0.80 * k / max(1, count - 1)
        i = min(S - 1, int(t * S))
        u = t * S - i
        row = [a.lerp(b, u) for a, b in zip(grid[i], grid[i + 1])]
        a_, b_ = row[0], row[-1]
        mid = row[len(row) // 2]
        across = (b_ - a_).normalized()
        nrm = (row[len(row) // 2 + 1] - row[len(row) // 2 - 1]).cross(
            grid[i + 1][len(row) // 2] - grid[i][len(row) // 2]).normalized()
        if nrm.dot(fr["Z"]) < 0:
            nrm = -nrm
        ends = (a_ - across * 0.002 * U - nrm * 0.0008 * U, b_ + across * 0.002 * U - nrm * 0.0008 * U)
        lift = nrm * (r + 0.0006 * U)
        pts = [ends[0], row[1] + lift, mid + lift * 1.3, row[-2] + lift, ends[1]]
        for a2, b2 in zip(pts, pts[1:]):
            s_ = Shape()
            s_.cylinder(a2, b2, r, seg=6, mat=mat, ref=fr["X"])
            tmp = bpy.data.meshes.new("lace")
            s_.bm.to_mesh(tmp)
            s_.bm.free()
            bm.from_mesh(tmp)
            bpy.data.meshes.remove(tmp)


def rim_loops(bm, min_len=16):
    """The open edges' loops (each a list of vertices in order round it)."""
    edges = [e for e in bm.edges if e.is_boundary]
    nxt = {}
    for e in edges:
        a, b = e.verts
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)
    seen, loops = set(), []
    for v0 in nxt:
        if v0 in seen:
            continue
        loop, prev, v = [v0], None, v0
        seen.add(v0)
        while True:
            cand = [u for u in nxt[v] if u is not prev and u not in seen]
            if not cand:
                break
            prev, v = v, cand[0]
            seen.add(v)
            loop.append(v)
        if len(loop) >= min_len:
            loops.append([u.co.copy() for u in loop])
    return loops


def collar_roll(bm, loop, up, radius, mat, seg=72, sides=8):
    """A padded roll round a shoe's opening (loop: the rim's points in order): a tube sitting on the
    rim, a little outside it."""
    n = len(loop)
    per = [0.0]
    for i in range(1, n + 1):
        per.append(per[-1] + (loop[i % n] - loop[i - 1]).length)
    total = per[-1]
    pts = []
    j = 0
    for k in range(seg):
        d = total * k / seg
        while per[j + 1] < d:
            j += 1
        u = (d - per[j]) / max(1e-12, per[j + 1] - per[j])
        pts.append(loop[j].lerp(loop[(j + 1) % n], u))
    for _ in range(4):
        pts = [(pts[i - 1] + pts[i] * 2 + pts[(i + 1) % seg]) / 4 for i in range(seg)]
    centre = sum(pts, Vector()) / seg
    rings = []
    for i, p in enumerate(pts):
        t = (pts[(i + 1) % seg] - pts[i - 1]).normalized()
        o = p - centre
        o = (o - t * o.dot(t) - up * o.dot(up))
        o = o.normalized() if o.length > 1e-9 else up.cross(t).normalized()
        u2 = t.cross(o).normalized()
        if u2.dot(up) < 0:
            u2 = -u2
        c = p + o * radius * 0.45 - u2 * radius * 0.25
        rings.append([bm.verts.new(c + (o * math.cos(2 * math.pi * s / sides) +
                                        u2 * math.sin(2 * math.pi * s / sides)) * radius) for s in range(sides)])
    uv = bm.loops.layers.uv.verify()
    faces = []
    for i in range(seg):
        r0, r1 = rings[i], rings[(i + 1) % seg]
        for s_ in range(sides):
            fc = bm.faces.new((r0[s_], r0[(s_ + 1) % sides], r1[(s_ + 1) % sides], r1[s_]))
            fc.material_index = mat
            for lp, (a, b) in zip(fc.loops, ((i, s_), (i, s_ + 1), (i + 1, s_ + 1), (i + 1, s_))):
                lp[uv].uv = (a * total / seg / (0.05 * U), b / sides * 2 * math.pi * radius / (0.05 * U))
            faces.append(fc)
    bmesh.ops.recalc_face_normals(bm, faces=faces)


def shoe_lines(rig, fr, spec):
    """The upper's rubber, as fields (< 0 inside): its bottom (in the sole, to just under the sole's
    top: a clean line round the shoe) and a sneaker's toe cap (an oval round the toe's tip)."""
    x_end = fr["length"] + spec["toe_room"] * U

    def sole(p):
        return rig.level(p) - fr["floor"] - (spec["sole"] - 0.003) * U

    def cap(p):
        x = (p - fr["O"]).dot(fr["X"])
        z = rig.level(p) - fr["floor"]
        return ((x - x_end) / (0.062 * U)) ** 2 + (z / (spec["toe_cap"] * U)) ** 2 - 1.0
    return sole, (cap if spec["toe_cap"] > 0 else None)


def hug_collar(bm, tree, collars, rig, off, reach=COLLAR_HUG):
    """The upper's last reach below its collar drawn in to COLLAR_SNUG of off from the skin, all the way
    at the rim: a shoe's opening closes round the ankle as a real one's padded collar does (the foot's
    hull stood a centimetre and more off the hollow under the inner ankle bone, and the lining showed
    past it; a high-top's collar stood off the sock like a loop). collars: each side's collar field
    (shoe_collar: 0 on the rim, < 0 below it)."""
    r = reach * U
    for v in bm.verts:
        g = collars[side_of(rig, v.co)](v.co)
        if g < -r:
            continue
        w = min(1.0, 1.0 + g / r)
        w = w * w * (3 - 2 * w)
        loc, nrm, _i, _d = tree.find_nearest(v.co)
        if loc is None:
            continue
        have, want = (v.co - loc).dot(nrm), off * (1.0 - (1.0 - COLLAR_SNUG) * w)
        if have > want:
            v.co -= nrm * ((have - want) * w)


def foot_volume(template, rig, side, co, no, off):
    """A closed mesh round one foot, off outside the skin: the foot's convex
    hull (a shoe last: no toes, the arch filled) and, when the shoe climbs
    the leg, a capped tube round the leg below the top."""
    me = template.data
    reg = me.attributes["region"].data
    feet, legs = REGIONS.index("feet"), region_set(["calves", "shins"])
    vnorm = [v.normal.copy() for v in me.vertices]
    foot_pts, leg_faces = set(), []
    for p in me.polygons:
        r = reg[p.index].value
        if side_of(rig, p.center) != side:
            continue
        if r == feet:
            foot_pts.update(p.vertices)
        elif r in legs and (p.center - co).dot(no) < 0.02 * U:
            leg_faces.append(p)
    bm = bmesh.new()
    hull_verts = [bm.verts.new(me.vertices[i].co + vnorm[i] * off) for i in foot_pts]
    ret = bmesh.ops.convex_hull(bm, input=hull_verts)
    bmesh.ops.delete(bm, geom=[g for g in ret["geom_interior"] if isinstance(g, bmesh.types.BMVert)],
                     context='VERTS')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    if leg_faces and (rig.head(side + "Foot") - co).dot(no) < -0.03 * U:
        made = {}
        for p in leg_faces:
            vs = []
            for i in p.vertices:
                if i not in made:
                    made[i] = bm.verts.new(me.vertices[i].co + vnorm[i] * off)
                vs.append(made[i])
            try:
                bm.faces.new(vs)
            except ValueError:
                pass
        cap_holes(bm)
    return bm


def cap_holes(bm):
    """Every open loop of bm closed by a fan to its middle, wound as the faces beside it: watertight for
    the remesh, however crooked the loop (holes_fill left a leg's top open where it was cut along a
    slant, and the remesh then dropped the whole shaft)."""
    loops = {}
    for e in bm.edges:
        if e.is_boundary and e.link_loops:
            lp = e.link_loops[0]
            loops[lp.vert] = lp.link_loop_next.vert        # (the face beside it runs a -> b)
    while loops:
        a0 = next(iter(loops))
        ring, a = [], a0
        while a in loops:
            ring.append(a)
            a = loops.pop(a)
        if len(ring) < 3 or a is not a0:
            continue
        mid = bm.verts.new(sum((v.co for v in ring), Vector()) / len(ring))
        for i, a in enumerate(ring):
            b = ring[(i + 1) % len(ring)]
            try:
                bm.faces.new((b, a, mid))
            except ValueError:
                pass


def remeshed(bm, voxel):
    """bm's volume, remeshed in voxels (overlapping parts become one skin)."""
    me = bpy.data.meshes.new("shoe_tmp")
    bm.to_mesh(me)
    ob = bpy.data.objects.new("shoe_tmp", me)
    bpy.context.scene.collection.objects.link(ob)
    mod = ob.modifiers.new("Remesh", 'REMESH')
    mod.mode = 'VOXEL'
    mod.voxel_size = voxel
    mod.adaptivity = 0.0
    mod.use_smooth_shade = True
    dg = bpy.context.evaluated_depsgraph_get()
    out = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), depsgraph=dg)
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.meshes.remove(me)
    res = bmesh.new()
    res.from_mesh(out)
    bpy.data.meshes.remove(out)
    return res


def box_uv(bm, rig, tile):
    uv = bm.loops.layers.uv.verify()
    axes = (rig.left, rig.fwd, rig.up)
    for f in bm.faces:
        k = max(range(3), key=lambda i: abs(f.normal.dot(axes[i])))
        a, b = [axes[i] for i in range(3) if i != k]
        for lp in f.loops:
            lp[uv].uv = (lp.vert.co.dot(a) / tile, lp.vert.co.dot(b) / tile)


def transfer_weights(ob, template, k=4, rig=None, sides=None, only=None):
    """Each vertex of ob weighted as the nearest skin around it (inverse
    distance over the k nearest of the template's vertices). Given the rig
    and each vertex's side ("Left" or "Right", by vertex index), only the
    skin on that side, and no bone of the other side: a shoe follows its own
    foot, however close the other foot stands (the masculine body's feet are
    close enough that the inside of one shoe would otherwise take the other
    foot's bones, and stretch across to it as the legs part). A skin vertex's
    side is its bones' (the side of the one weighing most), else where it is.
    only: the vertices to weight (all, if None)."""
    tm = template.data
    # bones only: the template also has masks (the generic model's Cover_* groups, 1 wherever its
    # costumes cover the skin) that would crowd the bones out of a vertex's four
    rigged = next((m.object for m in template.modifiers if m.type == 'ARMATURE' and m.object), None)
    bones = {b.name for b in rigged.data.bones if b.use_deform} if rigged else None
    names = {g.index: g.name for g in template.vertex_groups}

    def sided(n):
        return "Left" if "Left" in n else "Right" if "Right" in n else None

    def side_of_skin(v):
        best = max(((ge.weight, sided(names[ge.group])) for ge in v.groups
                    if sided(names[ge.group]) and (bones is None or names[ge.group] in bones)), default=None)
        return best[1] if best else side_of(rig, v.co)
    trees = {}
    for sd in (("Left", "Right") if sides else (None,)):
        members = [v for v in tm.vertices if sd is None or side_of_skin(v) == sd]
        kd = KDTree(len(members))
        for v in members:
            kd.insert(v.co, v.index)
        kd.balance()
        trees[sd] = kd
    groups = {g.name: g for g in ob.vertex_groups}
    verts = ob.data.vertices if only is None else [ob.data.vertices[i] for i in only]
    for v in verts:
        acc = {}
        sd = sides[v.index] if sides else None
        for co, i, d in trees[sd].find_n(v.co, k):
            w = 1.0 / (d + 1e-5)
            for ge in tm.vertices[i].groups:
                n = names[ge.group]
                if (bones is None or n in bones) and (sd is None or sided(n) in (None, sd)):
                    acc[ge.group] = acc.get(ge.group, 0.0) + w * ge.weight
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(w for _, w in top) or 1.0
        for gi, w in top:
            groups[names[gi]].add([v.index], w / tot, 'REPLACE')


def follow_upper(ob, n, sides, k=4):
    """A shoe's parts added to its upper (the collar's roll, the sole, the tongue, the laces: vertices n
    on) weighted as the upper beside them (vertices before n, on their side), so they move with it.
    Weighted from the skin themselves, the roll (nearer the shin than the heel it sits on) followed the
    shin and stood off the shoe as the ankle bent, and the laces lifted off the tongue."""
    me = ob.data
    trees = {}
    for sd in ("Left", "Right"):
        idx = [i for i in range(n) if sides[i] == sd]
        kd = KDTree(len(idx))
        for i in idx:
            kd.insert(me.vertices[i].co, i)
        kd.balance()
        trees[sd] = kd
    src = [[(g.group, g.weight) for g in me.vertices[i].groups] for i in range(n)]
    for v in me.vertices[n:]:
        acc = {}
        for co, i, d in trees[sides[v.index]].find_n(v.co, k):
            for gi, x in src[i]:
                acc[gi] = acc.get(gi, 0.0) + x / (d + 1e-5)
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(x for _, x in top) or 1.0
        for gi, x in top:
            ob.vertex_groups[gi].add([v.index], x / tot, 'REPLACE')


def island_sides(me, rig):
    """Each vertex's side ("Left" or "Right"): the side its island - one shoe of
    the pair - stands on, whichever side of the middle the vertex itself is."""
    parent = list(range(len(me.vertices)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for e in me.edges:
        a, b = find(e.vertices[0]), find(e.vertices[1])
        if a != b:
            parent[a] = b
    sums = {}
    for v in me.vertices:
        s = sums.setdefault(find(v.index), [Vector((0.0, 0.0, 0.0)), 0])
        s[0] += v.co
        s[1] += 1
    side = {r: side_of(rig, s[0] / s[1]) for r, s in sums.items()}
    return [side[find(v.index)] for v in me.vertices]


def shoe_cover(spec, template, rig, frames, to_rest=None):
    """Where a pair of shoes covers the skin: each foot and the leg up to the shoe's collar. to_rest: made
    on the posed template (Planted), each point taken back to where it is on the skin at rest."""
    bm = bmesh.new()
    bm.from_mesh(template.data)
    reg = bm.faces.layers.int.get("region")
    keep_faces(bm, [f for f in bm.faces if f[reg] in region_set(["feet", "calves", "shins"])])
    for side in ("Left", "Right"):
        field_cut(bm, shoe_collar(rig, frames[side], spec),
                  lambda f, side=side: side_of(rig, f.calc_center_median()) == side)
    keep_largest_islands(bm, 30)
    kinds = {v: "tight" for v in bm.verts if v.is_boundary}
    if to_rest is not None:
        for v in bm.verts:
            v.co = to_rest(v.co)
    cover = Coverage(spec["name"], bm, kinds, dict(tight=0.010, free=0.010))
    bm.free()
    return cover


def make_shoe(spec, template, rig, arm, coll, M, tree, worn, plant=None):
    """A pair. Each shoe's upper: its own last (a plan round the foot with room at the toe, lofted into
    a low toe box, the vamp and the heel's walls), the foot (its hull, so that none of it shows
    through) and, for a high shoe, the leg - melted into one smooth skin, opened along the collar's
    line round the ankle, decimated, its rim hemmed; a rubber toe cap on a sneaker. Then the sole
    under it (the foot stands down in it, its toe turned up) and the laces across the top.
    plant (Planted): all of it made round the feet set down flat, as the model stands, and taken back
    to the rest pose at the end (the rest pose's feet are tipped up onto their toes)."""
    name, off = spec["name"], spec["off"] * U
    if plant is not None:
        template, rig, tree = plant.template, plant.rig, plant.tree
    frames = {sd: shoe_frame(template, rig, sd, spec.get("splay", 0.0)) for sd in ("Left", "Right")}
    outlines = {sd: last_outline(frames[sd], spec, off) for sd in frames}
    cover = shoe_cover(spec, template, rig, frames, plant.to_rest if plant else None)
    bm = bmesh.new()
    heights = {}
    for side, fr in frames.items():
        last, heights[side] = shoe_last(fr, spec, off, outlines[side])
        co, no = shoe_top(rig, side, spec, fr)
        vol = foot_volume(template, rig, side, co, no, off)
        tmp = bpy.data.meshes.new("shoe_last")
        last.to_mesh(tmp)
        last.free()
        vol.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
        one = remeshed(vol, SHOE_VOXEL * U)
        vol.free()
        field_cut(one, shoe_collar(rig, fr, spec), lambda f: True)
        keep_largest_islands(one, 50)
        tmp = bpy.data.meshes.new("shoe_side")
        one.to_mesh(tmp)
        one.free()
        bm.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = new_object(name, me, [g.name for g in template.vertex_groups], arm, coll)
    decimate(ob, min(1.0, SHOE_TRIS / max(1, tris(ob))))
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    smooth(bm, 2, 0.4)
    push_out(bm, tree, off * 0.8)
    hug_collar(bm, tree, {sd: shoe_collar(rig, fr, spec) for sd, fr in frames.items()}, rig, off)
    # the upper no lower than the sole's bottom (it stands on the same floor as the bare foot)
    for v in bm.verts:
        fr = frames[side_of(rig, v.co)]
        lowest = fr["floor"] + 0.001 * U
        if rig.level(v.co) < lowest:
            v.co += rig.up * (lowest - rig.level(v.co))
    bm.normal_update()
    # the rubber: split from the canvas on clean lines (round the bottom, round a sneaker's toe)
    lines = {sd: shoe_lines(rig, fr, spec) for sd, fr in frames.items()}
    for sd in frames:
        for g in lines[sd]:
            if g is not None:
                split_by_field(bm, g, [f for f in bm.faces if side_of(rig, f.calc_center_median()) == sd])
    for f in bm.faces:
        c = f.calc_center_median()
        f.material_index = 1 if any(g is not None and g(c) < 0 for g in lines[side_of(rig, c)]) else 0
    box_uv(bm, rig, 0.08 * U)
    under = [w for w in worn if worn_over(name, w.name)]
    covered = cover if plant is None else ThroughRest(cover, plant.to_rest)
    for w in under:
        clear_of(bm, tree, covered, w if plant is None else plant.worn(w), CLEAR_GAP * U)
    surface = bm_tree(bm)
    rims = rim_loops(bm)
    hem(bm, off * 0.9)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    n_upper = len(bm.verts)             # (what follows is weighted as the upper: follow_upper)
    for loop in rims:
        collar_roll(bm, loop, rig.up, spec["roll"] * U, 0)
    for side, fr in frames.items():
        # (a light-up sole's strip: the left foot's lights material 3, the right's 4)
        shoe_sole(bm, fr, spec, outlines[side], 1, band=(3 if side == "Left" else 4) if spec.get("lights") else None)
        grid = shoe_tongue(bm, fr, spec, surface, outlines[side], heights[side], 0)
        shoe_laces(bm, fr, spec, grid, 2)
    uv = bm.loops.layers.uv.verify()
    for f in bm.faces:
        if f.material_index == 2:
            for lp in f.loops:
                lp[uv].uv = (0.5, 0.5)
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.materials.append(M[spec["upper"]])
    ob.data.materials.append(M[spec["bottom"]])
    ob.data.materials.append(M[spec["lace"]])
    if spec.get("lights"):
        ob.data.materials.append(M["lights_l"])
        ob.data.materials.append(M["lights_r"])
    for g in list(ob.vertex_groups):
        ob.vertex_groups.remove(g)
    for g in template.vertex_groups:
        ob.vertex_groups.new(name=g.name)
    sides = island_sides(ob.data, rig)
    transfer_weights(ob, template, rig=rig, sides=sides, only=range(n_upper))
    follow_upper(ob, n_upper, sides)
    if plant is not None:
        plant.unpose(ob)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    outside = bm_tree(bm)               # (what is worn over it keeps clear of all of it)
    bm.free()
    log(f"  {name}: {tris(ob)} triangles")
    return Worn(name, ob, cover, outside)


# ================================================================== built from shapes (hats, glasses, jewellery)
class Shape:
    """A bmesh in world space, made of simple solids, with one material index per solid."""

    def __init__(self):
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.verify()

    def ring_tube(self, centre, axis, ref, radius, thick, seg=24, sides=6, mat=0, arc=(0.0, 2 * math.pi),
                  squash=1.0):
        """A torus (or an arc of one) about axis, through ref's direction at angle 0."""
        axis = axis.normalized()
        ref = (ref - axis * ref.dot(axis)).normalized()
        other = axis.cross(ref)
        closed = abs(arc[1] - arc[0] - 2 * math.pi) < 1e-6
        n = seg if closed else seg + 1
        rings = []
        for i in range(n):
            a = arc[0] + (arc[1] - arc[0]) * i / seg
            d = ref * math.cos(a) + other * math.sin(a) * squash
            c = centre + d * radius
            rv = []
            for j in range(sides):
                b = 2 * math.pi * j / sides
                rv.append(self.bm.verts.new(c + d.normalized() * math.cos(b) * thick + axis * math.sin(b) * thick))
            rings.append(rv)
        span = range(n) if closed else range(n - 1)
        for i in span:
            r0, r1 = rings[i], rings[(i + 1) % n]
            for j in range(sides):
                f = self.bm.faces.new((r0[j], r0[(j + 1) % sides], r1[(j + 1) % sides], r1[j]))
                f.material_index = mat
        if not closed:
            for r in (rings[0], rings[-1]):
                f = self.bm.faces.new(r if r is rings[-1] else list(reversed(r)))
                f.material_index = mat
        return rings

    def tube(self, path, thick, sides=5, mat=0):
        """A closed tube of radius thick along the closed path (a list of points)."""
        n = len(path)
        rings = []
        for i in range(n):
            t = (path[(i + 1) % n] - path[i - 1]).normalized()
            ref = Vector((0, 0, 1)) if abs(t.z) < 0.9 else Vector((1, 0, 0))
            a = (ref - t * ref.dot(t)).normalized()
            b = t.cross(a)
            rings.append([self.bm.verts.new(path[i] + (a * math.cos(2 * math.pi * j / sides)
                                                       + b * math.sin(2 * math.pi * j / sides)) * thick)
                          for j in range(sides)])
        # (each ring turned to meet the next without a twist)
        for i in range(n):
            r0, r1 = rings[i], rings[(i + 1) % n]
            best = min(range(sides), key=lambda k: sum((r0[j].co - r1[(j + k) % sides].co).length for j in range(sides)))
            for j in range(sides):
                f = self.bm.faces.new((r0[j], r0[(j + 1) % sides], r1[(j + 1 + best) % sides], r1[(j + best) % sides]))
                f.material_index = mat
                for lp in f.loops:
                    lp[self.uv].uv = (i / n * 20, j / sides)

    def disc(self, centre, normal, ref, radius, seg=20, mat=0, shape=None):
        normal = normal.normalized()
        ref = (ref - normal * ref.dot(normal)).normalized()
        other = normal.cross(ref)
        vs = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            r = radius if shape is None else shape(a) * radius
            vs.append(self.bm.verts.new(centre + (ref * math.cos(a) + other * math.sin(a)) * r))
        f = self.bm.faces.new(vs)
        f.material_index = mat
        for lp in f.loops:
            d = lp.vert.co - centre
            lp[self.uv].uv = (0.5 + d.dot(ref) / (2 * radius), 0.5 + d.dot(other) / (2 * radius))
        return f, vs

    def outline(self, vs, normal, thick, depth, mat=0):
        """A frame round a loop of vertices: a flat band thick wide, depth deep."""
        n = len(vs)
        c = sum((v.co for v in vs), Vector()) / n
        inner = [v.co.copy() for v in vs]
        outer = [c + (p - c) * (1 + thick / max((p - c).length, 1e-6)) for p in inner]
        rows = [inner, outer, [p + normal * depth for p in outer], [p + normal * depth for p in inner]]
        made = [[self.bm.verts.new(p) for p in row] for row in rows]
        for r in range(4):
            a, b = made[r], made[(r + 1) % 4]
            for i in range(n):
                f = self.bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
                f.material_index = mat

    def box(self, centre, x, y, z, mat=0):
        """A box with half-extents along the (scaled) vectors x, y, z."""
        cs = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    cs.append(self.bm.verts.new(centre + x * sx + y * sy + z * sz))
        idx = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        for q in idx:
            f = self.bm.faces.new([cs[i] for i in q])
            f.material_index = mat

    def cylinder(self, a, b, radius, seg=16, mat=0, caps=True, ref=None):
        ax = (b - a)
        L = ax.length
        ax.normalize()
        ref = ref or (Vector((1, 0, 0)) if abs(ax.x) < 0.9 else Vector((0, 1, 0)))
        ref = (ref - ax * ref.dot(ax)).normalized()
        other = ax.cross(ref)
        r0, r1 = [], []
        for i in range(seg):
            t = 2 * math.pi * i / seg
            d = (ref * math.cos(t) + other * math.sin(t)) * radius
            r0.append(self.bm.verts.new(a + d))
            r1.append(self.bm.verts.new(b + d))
        for i in range(seg):
            f = self.bm.faces.new((r0[i], r0[(i + 1) % seg], r1[(i + 1) % seg], r1[i]))
            f.material_index = mat
            for lp, uvv in zip(f.loops, ((i / seg, 0), ((i + 1) / seg, 0), ((i + 1) / seg, 1), (i / seg, 1))):
                lp[self.uv].uv = (uvv[0] * 2 * math.pi * radius / (0.05 * U), uvv[1] * L / (0.05 * U))
        if caps:
            f = self.bm.faces.new(list(reversed(r0)))
            f.material_index = mat
            f = self.bm.faces.new(r1)
            f.material_index = mat

    def prism(self, centre, normal, ref, outline, depth, mat=0):
        """A flat piece: outline (a loop of (x, y) in the plane, along ref and normal x ref) given depth
        along normal, from centre back. Returns the front's vertices."""
        normal = normal.normalized()
        ref = (ref - normal * ref.dot(normal)).normalized()
        other = normal.cross(ref)
        front = [self.bm.verts.new(centre + ref * x + other * y) for x, y in outline]
        back = [self.bm.verts.new(v.co - normal * depth) for v in front]
        n = len(front)
        f = self.bm.faces.new(front)
        f.material_index = mat
        f = self.bm.faces.new(list(reversed(back)))
        f.material_index = mat
        for i in range(n):
            j = (i + 1) % n
            f = self.bm.faces.new((front[j], front[i], back[i], back[j]))
            f.material_index = mat
        return front

    def ball(self, centre, radius, mat=0, seg=8, rings=5):
        """A small sphere."""
        made = bmesh.ops.create_uvsphere(self.bm, u_segments=seg, v_segments=rings, radius=radius,
                                         matrix=Matrix.Translation(centre))
        for v in made["verts"]:
            for f in v.link_faces:
                f.material_index = mat

    def finish(self, name, arm, coll, materials, weights, covers=""):
        bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces)
        me = bpy.data.meshes.new(name)
        self.bm.to_mesh(me)
        self.bm.free()
        ob = new_object(name, me, [], arm, coll)
        for m in materials:
            ob.data.materials.append(m)
        set_weights(ob, weights)
        ob["covers"] = covers
        log(f"  {name}: {tris(ob)} triangles")
        return ob


def head_shell(template, rig, arm, coll, name, low_front, low_back, off_m, mats, smooth_iter=10, extra=None):
    """A shell over the scalp: the head's faces above a plane that runs from
    low_front (units above the eyes) to low_back (above the nape), lifted off
    by off_m metres."""
    off = off_m * U
    me = template.data.copy()
    me.materials.clear()
    bm = bmesh.new()
    bm.from_mesh(me)
    reg = bm.faces.layers.int.get("region")
    keep_faces(bm, [f for f in bm.faces if f[reg] == REGIONS.index("head")])
    eyes = (rig.head("eye.L") + rig.head("eye.R")) / 2
    back = eyes - rig.fwd * 0.10
    front_pt = eyes + rig.up * low_front
    back_pt = back + rig.up * low_back
    slope = (front_pt - back_pt)
    no = slope.cross(rig.left).normalized()
    if no.dot(rig.up) < 0:
        no = -no
    cut_plane(bm, front_pt, -no, lambda f: True)
    keep_largest_islands(bm, 30)
    bm.normal_update()
    for v in bm.verts:
        v.co += v.normal * off
    smooth(bm, smooth_iter, 0.5)
    tree = body_tree(template)
    push_out(bm, tree, off * 0.8)
    centre = rig.head("Head") + rig.up * 0.045
    uv = bm.loops.layers.uv.verify()
    for f in bm.faces:
        f.material_index = 0
        for lp in f.loops:
            d = lp.vert.co - centre
            lp[uv].uv = (math.atan2(d.dot(rig.left), d.dot(rig.fwd)) / (2 * math.pi) * 6,
                         d.dot(rig.up) / (0.06 * U))
    if extra:
        extra(bm, (front_pt, no))
    hem(bm, off * 0.9)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    ob = new_object(name, me, [], arm, coll)
    for m in mats:
        ob.data.materials.append(m)
    set_weights(ob, {B("Head"): 1.0})
    ob["covers"] = ""
    log(f"  {name}: {tris(ob)} triangles")
    return ob


def head_metrics(rig, template):
    """The head's centre and radius at brow level, from the skin."""
    reg_idx = REGIONS.index("head")
    me = template.data
    attr = me.attributes["region"].data
    pts = []
    for p in me.polygons:
        if attr[p.index].value == reg_idx:
            pts.append(p.center.copy())
    eyes = (rig.head("eye.L") + rig.head("eye.R")) / 2
    lvl = rig.level(eyes) + 0.02
    ring = [p for p in pts if abs(rig.level(p) - lvl) < 0.006]
    c = sum(ring, Vector()) / len(ring)
    rad = sum(((p - c) - rig.up * (p - c).dot(rig.up)).length for p in ring) / len(ring)
    top = max(rig.level(p) for p in pts)
    return c, rad, top


def head_section(template, rig, level, band=0.008):
    """The head's cross-section at level (along up): its middle and half its width and depth (units)."""
    reg_idx = REGIONS.index("head")
    me = template.data
    attr = me.attributes["region"].data
    pts = [v.co for p in me.polygons if attr[p.index].value == reg_idx for v in (me.vertices[i] for i in p.vertices)
           if abs(rig.level(v.co) - level) < band]
    xs = [p.dot(rig.left) for p in pts]
    ys = [p.dot(rig.fwd) for p in pts]
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    centre = rig.left * cx + rig.fwd * cy + rig.up * level
    return centre, (max(xs) - min(xs)) / 2, (max(ys) - min(ys)) / 2


def ear_places(rig):
    """Each ear's middle and how far out from the body's middle it reaches: {side sign: (centre, reach)}."""
    ears = bpy.data.objects.get("ears_round") or bpy.data.objects.get("Ears_Round")
    if ears is None:
        return {}
    me = evaluated_mesh(ears) if ears.name == "Ears_Round" else ears.data
    out = {}
    for sgn in (1, -1):
        vs = [v.co.copy() for v in me.vertices if (v.co - rig.mid).dot(rig.left) * sgn > 0]
        if vs:
            c = sum(vs, Vector()) / len(vs)
            out[sgn] = (c, max((p - rig.mid).dot(rig.left) * sgn for p in vs))
    if ears.name == "Ears_Round":
        bpy.data.meshes.remove(me)
    return out


def lathe(s, base, axis, fwd, radii, profile, seg=40, mat=0, tile=0.05):
    """A surface turned round axis through base: profile is a list of (scale of the ellipse radii (half
    width, half depth), extra metres out, height along axis in units) from the top down; rings of seg."""
    axis = axis.normalized()
    fwd = (fwd - axis * fwd.dot(axis)).normalized()
    left = axis.cross(fwd).normalized()
    a, b = radii
    rings = []
    for scale, extra, h in profile:
        ring = []
        for i in range(seg):
            th = 2 * math.pi * i / seg
            d = fwd * math.cos(th) * b + left * math.sin(th) * a
            dn = d.normalized()
            ring.append(s.bm.verts.new(base + axis * h + d * scale + dn * extra * U))
        rings.append(ring)
    arc = 0.0
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        step = (r0[0].co - r1[0].co).length
        for i in range(seg):
            j = (i + 1) % seg
            f = s.bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.material_index = mat
            for lp, (u, v) in zip(f.loops, ((i, arc), (i + 1, arc), (i + 1, arc + step), (i, arc + step))):
                lp[s.uv].uv = (u / seg * 8, v / (tile * U))
        arc += step
    return rings


def make_hats(template, rig, arm, coll, M):
    out = []
    eyes = (rig.head("eye.L") + rig.head("eye.R")) / 2
    c, rad, top = head_metrics(rig, template)

    # the baseball cap: a crown over the scalp and a curved bill in front - under 6 cm out at the middle,
    # tapering into the crown at the temples, sloping down a little and bent down at its sides
    bill_level = rig.level(eyes) + 0.026
    sec_c, half_w, half_d = head_section(template, rig, bill_level)

    def brim(bm, plane):
        uv = bm.loops.layers.uv.verify()
        crown_off = 0.018 * U
        n, rows = 24, 5
        reach, thick = 0.056 * U, 0.003 * U
        spread = math.radians(60)
        grid_top, grid_bot = [], []
        for r in range(rows + 1):
            t = r / rows
            top_row, bot_row = [], []
            for i in range(n + 1):
                a = -spread + 2 * spread * i / n
                d = rig.fwd * math.cos(a) * half_d + rig.left * math.sin(a) * half_w
                inner = sec_c + d + d.normalized() * crown_off
                length = reach * max(0.0, math.cos(a / spread * math.pi / 2)) ** 0.7
                out_dir = (rig.fwd * math.cos(a) + rig.left * math.sin(a) * 0.55).normalized()
                p = inner + out_dir * length * t
                # down at the front (8 degrees) and bent down at the sides
                p -= rig.up * (length * t * math.tan(math.radians(9)) + 0.016 * U * (math.sin(a) ** 2) * t * t)
                top_row.append(bm.verts.new(p))
                bot_row.append(bm.verts.new(p - rig.up * thick))
            grid_top.append(top_row)
            grid_bot.append(bot_row)
        for r in range(rows):
            for i in range(n):
                for g, flip in ((grid_top, False), (grid_bot, True)):
                    q = (g[r][i], g[r][i + 1], g[r + 1][i + 1], g[r + 1][i])
                    f = bm.faces.new(tuple(reversed(q)) if flip else q)
                    f.material_index = 1
                    for lp in f.loops:
                        lp[uv].uv = (i / n * 3, r / rows)
        # the bill's rim
        for i in range(n):
            q = (grid_top[rows][i], grid_bot[rows][i], grid_bot[rows][i + 1], grid_top[rows][i + 1])
            f = bm.faces.new(q)
            f.material_index = 1
            for lp in f.loops:
                lp[uv].uv = (i / n * 3, 1.0)
    out.append(head_shell(template, rig, arm, coll, "hat_cap", 0.026, -0.012, 0.018,
                          [M["cap"], M["cap_brim"]], extra=brim))
    # the beanie: down to the brows, thick knit, a turned-up cuff and a little slouch
    def beanie(bm, plane):
        co, no = plane
        bm.normal_update()
        cuff = 0.045 * U
        hts = [(v.co - co).dot(no) for v in bm.verts]
        top_h = max(hts)
        for v, h in zip(bm.verts, hts):
            if h < cuff:
                v.co += v.normal * 0.007 * U * (1.0 - (h / cuff) ** 6)
            if h > top_h * 0.55:
                v.co += no * 0.016 * U * ((h - top_h * 0.55) / (top_h * 0.45)) ** 2
        for f in bm.faces:
            f.material_index = 1 if (f.calc_center_median() - co).dot(no) < cuff else 0
    out.append(head_shell(template, rig, arm, coll, "hat_beanie", 0.020, -0.028, 0.020,
                          [M["knit_hat"], M["knit_cuff"]], smooth_iter=14, extra=beanie))

    # the bucket hat: a soft crown, narrower at its top than round the head (its sides lean in, its top
    # edge rounded, the top a little domed), sitting low on the brow over the hair, and a brim about 5 cm
    # wide sloping down all round and drooping more at its edge (turned on a lathe round the head,
    # tipped back a little)
    base_level = rig.level(eyes) + 0.022
    bc, bw, bd = head_section(template, rig, base_level + 0.010)
    tip = math.radians(9)
    axis = (rig.up * math.cos(tip) - rig.fwd * math.sin(tip)).normalized()
    base = bc + rig.up * (base_level - rig.level(bc)) - rig.fwd * 0.004
    radii = (bw + 0.022 * U, bd + 0.022 * U)
    crown_h = (top - base_level) + 0.014 * U
    brim_w, slope, thick = 0.050, math.radians(24), 0.0035

    def brim_at(t):
        """(out, down) at t of the way across the brim: the slope steepening toward its edge"""
        return brim_w * t, brim_w * (math.tan(slope) * t + 0.35 * t * t) * U

    s = Shape()
    profile = [
        (0.02, 0.0, crown_h + 0.004 * U), (0.45, 0.0, crown_h + 0.003 * U), (0.72, 0.0, crown_h),
        (0.82, 0.0, crown_h - 0.004 * U), (0.87, 0.0, crown_h - 0.012 * U), (0.90, 0.0, crown_h - 0.024 * U),
        (0.95, 0.0, crown_h * 0.5), (1.0, 0.0, 0.0),
        (1.0, *[brim_at(0.35)[0], -brim_at(0.35)[1]]), (1.0, *[brim_at(0.7)[0], -brim_at(0.7)[1]]),
        (1.0, brim_at(1.0)[0], -brim_at(1.0)[1]), (1.0, brim_at(1.0)[0], -brim_at(1.0)[1] - thick * U),
        (1.0, brim_at(0.5)[0], -brim_at(0.5)[1] - thick * U),
        (1.0, 0.004, -thick * U), (0.97, 0.004, 0.006 * U),
    ]
    lathe(s, base, axis, rig.fwd, radii, profile, seg=40, mat=0)
    out.append(s.finish("hat_bucket", arm, coll, [M["felt"]], {B("Head"): 1.0}))

    # headphones: a cup over each ear (outside it, round its middle) and a band over the crown, clear of
    # the hair
    ears = ear_places(rig)
    s = Shape()
    cups = {}
    for sgn in (1, -1):
        if sgn in ears:
            ec, reach = ears[sgn]
            p = ec + rig.left * sgn * (reach - (ec - rig.mid).dot(rig.left) * sgn + 0.004 * U)
        else:
            p = c + rig.left * sgn * (rad + 0.012) - rig.up * 0.010 - rig.fwd * 0.02
        cups[sgn] = p
        s.cylinder(p, p + rig.left * sgn * 0.011, 0.025, seg=20, mat=0, ref=rig.fwd)
        s.cylinder(p - rig.left * sgn * 0.004, p + rig.left * sgn * 0.0005, 0.022, seg=20, mat=1, ref=rig.fwd)
    band_c = (cups[1] + cups[-1]) / 2
    half = (cups[1] - cups[-1]).length / 2 + 0.006
    rise = (top - rig.level(band_c)) + 0.022
    s.ring_tube(band_c, rig.fwd, rig.left, half, 0.0045, seg=24, sides=6, mat=0,
                arc=(0.0, math.pi), squash=rise / half)
    out.append(s.finish("hat_headphones", arm, coll, [M["phones"], M["phones_pad"]], {B("Head"): 1.0}))
    out.append(make_tophat(template, rig, arm, coll, M, eyes))
    out.append(make_tengallon(template, rig, arm, coll, M, eyes))
    return out


def lathed_hat(s, template, rig, eyes, level, tip_deg, room, profile, brim_w, curl, glow=(), seg=48):
    """A hat turned on a lathe round the head (as the bucket hat is): its crown's foot level (units above
    the eyes), tipped back tip_deg, room metres round the head for the hair; profile as lathe()'s, the
    brim's rings marked by their way out (metres) from the crown; curl(th, t) metres the brim's ring at
    t of the way out (0..1) is lifted at th round the head (0 the front, pi/2 its left); glow: the
    profile's segments (between ring k and k + 1) made of material 1. Returns (rings, base, axis)."""
    base_level = rig.level(eyes) + level
    c, w, d = head_section(template, rig, base_level + 0.010)
    tip = math.radians(tip_deg)
    axis = (rig.up * math.cos(tip) - rig.fwd * math.sin(tip)).normalized()
    base = c + rig.up * (base_level - rig.level(c)) - rig.fwd * 0.004
    radii = (w + room * U, d + room * U)
    rings = lathe(s, base, axis, rig.fwd, radii, profile, seg=seg, mat=0)
    fwd = (rig.fwd - axis * rig.fwd.dot(axis)).normalized()
    left = axis.cross(fwd).normalized()
    for k, ((_scale, extra, h), ring) in enumerate(zip(profile, rings)):
        if h > 0.0005 * U or brim_w <= 0:
            continue                      # (the crown)
        t = min(1.1, extra / brim_w)
        for i, v in enumerate(ring):
            th = 2 * math.pi * i / seg
            v.co += axis * curl(th, t) * U
    ring_of = {v: k for k, ring in enumerate(rings) for v in ring}
    for f in s.bm.faces:
        ks = [ring_of.get(v) for v in f.verts]
        if None not in ks and min(ks) in glow:
            f.material_index = 1
    return rings, base, axis, fwd, left, radii


def make_tophat(template, rig, arm, coll, M, eyes):
    """The glowing top hat: a tall crown of black satin, a little narrower at its waist than at its top,
    a flat top with a rounded edge, and a narrow brim curled up at the sides and dipping front and back;
    the band round the crown's foot, the top's edge and the brim's rim glow in the hat's colour."""
    H, bw, thick = 0.150 * U, 0.048, 0.004
    profile = [
        (0.02, 0.0, H), (0.60, 0.0, H), (0.95, 0.0, H),                                   # 0-2 the top
        (1.020, 0.0, H - 0.003 * U), (1.045, 0.0, H - 0.008 * U), (1.040, 0.0, H - 0.016 * U),  # 3-5 its edge
        (1.0, 0.0, H * 0.55), (0.985, 0.0, H * 0.30), (1.0, 0.0, 0.036 * U),              # 6-8 the crown
        (1.0, 0.0018, 0.034 * U), (1.0, 0.0018, 0.008 * U), (1.0, 0.0, 0.006 * U),        # 9-11 the band
        (1.0, 0.0, 0.0),                                                                  # 12 its foot
        (1.0, bw * 0.5, -0.0005 * U), (1.0, bw, 0.0),                                     # 13-14 the brim
        (1.0, bw + 0.0025, -0.0025 * U), (1.0, bw, -thick * U),                           # 15-16 its rim
        (1.0, bw * 0.5, -thick * U - 0.0008 * U), (1.0, 0.004, -thick * U),               # 17-18 under it
        (0.97, 0.004, 0.006 * U),
    ]

    def curl(th, t):
        return 0.016 * math.sin(th) ** 2 * t * t - 0.004 * math.cos(th) ** 2 * t

    s = Shape()
    lathed_hat(s, template, rig, eyes, 0.030, 5.0, 0.018, profile, bw, curl, glow={2, 3, 4, 8, 9, 10, 14, 15})
    return s.finish("hat_tophat", arm, coll, [M["tophat"], M["glow_hat"]], {B("Head"): 1.0})


def make_tengallon(template, rig, arm, coll, M, eyes):
    """The 10 gallon hat: a tall, rounded crown with a crease down its middle from front to back and its
    front pinched in either side, a dark band round its foot, and a wide brim curled up hard at the sides
    and dipping at the front and back."""
    H, bw, thick = 0.140 * U, 0.088, 0.0045
    profile = [
        (0.02, 0.0, H + 0.004 * U), (0.25, 0.0, H + 0.004 * U), (0.45, 0.0, H + 0.002 * U),
        (0.62, 0.0, H - 0.002 * U), (0.78, 0.0, H - 0.010 * U), (0.90, 0.0, H - 0.024 * U),
        (0.97, 0.0, H - 0.044 * U), (1.0, 0.0, H * 0.52), (1.0, 0.0, 0.032 * U),            # 0-8 the crown
        (1.0, 0.0015, 0.030 * U), (1.0, 0.0015, 0.004 * U), (1.0, 0.0, 0.002 * U),          # 9-11 the band
        (1.0, 0.0, 0.0),                                                                  # 12 its foot
        (1.0, bw * 0.3, -0.0006 * U), (1.0, bw * 0.65, -0.0006 * U), (1.0, bw, 0.0),        # 13-15 the brim
        (1.0, bw + 0.003, -0.003 * U), (1.0, bw, -thick * U),                             # 16-17 its edge
        (1.0, bw * 0.65, -thick * U - 0.001 * U), (1.0, bw * 0.3, -thick * U - 0.001 * U),
        (1.0, 0.004, -thick * U), (0.97, 0.004, 0.006 * U),
    ]

    def curl(th, t):
        return 0.042 * math.sin(th) ** 2 * t ** 1.6 - 0.012 * math.cos(th) ** 2 * t

    s = Shape()
    rings, base, axis, fwd, left, radii = lathed_hat(s, template, rig, eyes, 0.024, 6.0, 0.022, profile, bw, curl,
                                                     glow={9})
    # the crease down the top, front to back, and the front pinched in either side of it
    a, b = radii
    for k in range(0, 8):
        for v in rings[k]:
            p = v.co - base
            h = p.dot(axis) / H
            x, y = p.dot(left) / a, p.dot(fwd) / b
            up = min(1.0, max(0.0, (h - 0.62) / 0.38))
            v.co -= axis * 0.034 * U * math.exp(-(x / 0.30) ** 2) * up * up * (1.0 - 0.35 * max(0.0, -y))
            if y > 0.25:
                pinch = math.exp(-((abs(x) - 0.42) / 0.18) ** 2) * min(1.0, (y - 0.25) / 0.4)
                pinch *= min(1.0, max(0.0, (h - 0.45) / 0.3))
                v.co -= (left * math.copysign(1.0, x) * a * 0.20 + fwd * b * 0.06) * pinch
    return s.finish("hat_tengallon", arm, coll, [M["felt_ten"], M["hat_band"]], {B("Head"): 1.0})


def make_glasses(rig, template, arm, coll, M):
    out = []
    eL, eR = rig.head("eye.L"), rig.head("eye.R")
    c, rad, top = head_metrics(rig, template)
    front = rig.fwd * 0.020
    lens_r = 0.0135
    temple_back = c - rig.fwd * rad * 0.25

    def temples(s, mat, thick, out_by):
        for e, sgn in ((eL, 1), (eR, -1)):
            hinge = e + front + rig.left * sgn * (lens_r + out_by)
            ear = temple_back + rig.left * sgn * (rad + 0.004) + rig.up * (rig.level(e) - rig.level(temple_back))
            s.cylinder(hinge, ear, thick, seg=6, mat=mat, ref=rig.up)

    # round wire frames
    s = Shape()
    for e in (eL, eR):
        s.ring_tube(e + front, rig.fwd, rig.up, lens_r, 0.0011, seg=28, sides=5, mat=0)
        s.disc(e + front, rig.fwd, rig.up, lens_r, seg=28, mat=1)
    s.ring_tube((eL + eR) / 2 + front + rig.up * 0.003, rig.fwd, rig.left,
                ((eL - eR).length / 2 - lens_r) * 1.05, 0.0010, seg=8, sides=5, mat=0, arc=(0.2, math.pi - 0.2))
    temples(s, 0, 0.0010, 0.0)
    out.append(s.finish("glasses_round", arm, coll, [M["frame_metal"], M["lens_clear"]], {B("Head"): 1.0}))

    # square acetate frames
    s = Shape()

    def rect(a):
        ca, sa = math.cos(a), math.sin(a)
        k = 6.0
        return 1.0 / ((abs(ca) ** k + abs(sa / 0.78) ** k) ** (1 / k))
    for e in (eL, eR):
        f, vs = s.disc(e + front, rig.fwd, rig.left, lens_r * 1.12, seg=32, mat=1, shape=rect)
        s.outline(vs, rig.fwd, 0.0028, 0.003, mat=0)
    s.box((eL + eR) / 2 + front + rig.up * 0.004, rig.left * ((eL - eR).length / 2 - lens_r * 1.1),
          rig.up * 0.0018, rig.fwd * 0.0015, mat=0)
    temples(s, 0, 0.0016, 0.003)
    out.append(s.finish("glasses_square", arm, coll, [M["frame_acetate"], M["lens_clear"]], {B("Head"): 1.0}))

    # sunglasses: aviator drops, dark
    s = Shape()

    def drop(a):
        # wider at the top outer corner, a teardrop at the bottom
        return 1.0 + 0.18 * math.sin(a) ** 2 - 0.08 * math.cos(a)
    for e, sgn in ((eL, 1), (eR, -1)):
        f, vs = s.disc(e + front - rig.up * 0.002, rig.fwd, rig.left * sgn, lens_r * 1.15, seg=30, mat=1,
                       shape=drop)
        s.outline(vs, rig.fwd, 0.0011, 0.0015, mat=0)
    s.ring_tube((eL + eR) / 2 + front + rig.up * 0.006, rig.fwd, rig.left,
                ((eL - eR).length / 2 - lens_r) * 1.1, 0.0009, seg=8, sides=5, mat=0, arc=(0.15, math.pi - 0.15))
    temples(s, 0, 0.0009, 0.003)
    out.append(s.finish("glasses_aviator", arm, coll, [M["frame_metal"], M["lens_dark"]], {B("Head"): 1.0}))

    # the neon visor: one band of glass across both eyes, wrapping round
    s = Shape()
    bm = s.bm
    rows = []
    for j, dz in enumerate((-0.012, 0.012)):
        row = []
        for i in range(17):
            a = math.radians(-62 + 124 * i / 16)
            d = rig.fwd * math.cos(a) + rig.left * math.sin(a)
            p = c + rig.up * (rig.level(eL) - rig.level(c) + dz) + d * (rad + 0.022)
            row.append(bm.verts.new(p))
        rows.append(row)
    for i in range(16):
        f = bm.faces.new((rows[0][i], rows[0][i + 1], rows[1][i + 1], rows[1][i]))
        f.material_index = 0
    temples(s, 1, 0.0013, 0.012)
    out.append(s.finish("glasses_visor", arm, coll, [M["visor"], M["frame_acetate"]], {B("Head"): 1.0}))
    return out


def chain_path(rig, body, top, drop_front, seg=72):
    """A chain's line round the base of the neck, resting on the outermost of the skin (body) and a top
    worn over it (top, or None): at the back on the base of the neck, over the tops of the shoulders a
    little out from the neck, down to drop_front metres below the collar's middle at the front. Found by
    rays out from the neck's line, level, at the height the chain hangs at each way round; then evened out."""
    mid = neck_centre(rig)
    h_back, h_side, h_front = 0.012, -0.012, -drop_front
    radii = []
    for i in range(seg):
        th = 2 * math.pi * i / seg
        cth = math.cos(th)
        h = h_side + ((h_front - h_side) * cth ** 1.4 if cth >= 0 else (h_back - h_side) * (-cth) ** 1.4)
        d = rig.fwd * cth + rig.left * math.sin(th)
        o = mid + rig.up * h * U
        best = None
        for tree in (body, top):
            if tree is None:
                continue
            # (from the neck's line outward: the first of each surface, so an arm further out never counts)
            hit = tree.ray_cast(o, d, 0.25)
            if hit[0] is not None:
                r = (hit[0] - o).dot(d)
                best = r if best is None else max(best, r)
        radii.append((h, d, best if best is not None else 0.06))
    # evened out round the loop (a chain does not follow every dip), and never inside what it rests on
    r = [x[2] for x in radii]
    for _ in range(6):
        r = [max(r[i], (r[i - 1] + 2 * r[i] + r[(i + 1) % seg]) / 4) for i in range(seg)]
    return [mid + rig.up * h * U + d * (rr + 0.0028) for (h, d, _), rr in zip(radii, r)]


def make_jewelry(rig, template, arm, coll, M, worn=None):
    out = []
    ears = bpy.data.objects.get("ears_round")
    lobes = {}
    if ears is not None:
        for sgn, side in ((1, "L"), (-1, "R")):
            vs = [v.co for v in ears.data.vertices if (v.co - rig.mid).dot(rig.left) * sgn > 0]
            low = min(vs, key=lambda p: rig.level(p))
            lobes[side] = low
    if len(lobes) < 2:
        c, rad, _ = head_metrics(rig, template)
        lobes = {"L": c + rig.left * rad - rig.up * 0.03, "R": c - rig.left * rad - rig.up * 0.03}
    # hoops
    s = Shape()
    for side in ("L", "R"):
        p = lobes[side]
        s.ring_tube(p - rig.up * 0.010, rig.left, rig.up, 0.010, 0.0009, seg=24, sides=6, mat=0)
    out.append(s.finish("earrings_hoops", arm, coll, [M["gold"]], {B("Head"): 1.0}))
    # studs
    s = Shape()
    for side in ("L", "R"):
        p = lobes[side] + rig.up * 0.002
        s.cylinder(p - rig.left * 0.0005 * (1 if side == "L" else -1), p + rig.left * 0.002 * (1 if side == "L" else -1),
                   0.0022, seg=10, mat=1)
    out.append(s.finish("earrings_studs", arm, coll, [M["gold"], M["gem"]], {B("Head"): 1.0}))

    tree = body_tree(template)

    def radius_round(centre, axis, ref, start=0.02):
        """The skin's distance from centre, measured outward round axis (mean)."""
        rs = []
        for i in range(16):
            a = 2 * math.pi * i / 16
            ref2 = (ref - axis * ref.dot(axis)).normalized()
            d = ref2 * math.cos(a) + axis.cross(ref2) * math.sin(a)
            hit = tree.ray_cast(centre + d * 0.2, -d)
            if hit[0] is not None:
                rs.append((hit[0] - centre).length)
        return sum(rs) / len(rs) if rs else start

    # necklaces: a chain resting round the base of the neck - on the base of the neck at the back, over
    # the tops of the shoulders, down onto the chest - on whatever is outermost there: the skin, or the top
    # worn over it (a variant for each top that reaches there: necklace_<style>@<top>, which the game draws
    # instead while that top is worn)
    surfaces = [None] + [w for w in (worn or []) if w.name.startswith(("shirt_", "undertop_"))]
    for style, drop, mats, weights_note in (("chain", 0.060, ["gold"], None), ("pendant", 0.105, ["gold", "gem"], None),
                                            ("badge", 0.110, ["gold"], None)):
        made = {}
        for w in surfaces:
            path = chain_path(rig, tree, None if w is None else w.surface, drop)
            if w is not None and max((p - q).length for p, q in zip(path, made[None])) < 0.0015 * U:
                continue                    # (that top does not reach the chain)
            made[None if w is None else w.name] = path
            s = Shape()
            s.tube(path, 0.0011 if style == "chain" else 0.0010, sides=5, mat=0)
            if style == "pendant":
                low = min(path, key=lambda p: rig.level(p))
                k = path.index(low)
                nrm = (path[k] - neck_centre(rig)) - rig.up * (path[k] - neck_centre(rig)).dot(rig.up)
                nrm = nrm.normalized()
                pend = low + nrm * 0.004 - rig.up * 0.010
                s.disc(pend + nrm * 0.0022, nrm, rig.up, 0.008, seg=6, mat=1)
                s.ring_tube(pend, nrm, rig.up, 0.008, 0.0012, seg=6, sides=4, mat=0)
                s.ring_tube(low - rig.up * 0.0015, rig.left, rig.up, 0.0022, 0.0006, seg=8, sides=4, mat=0)
            if style == "badge":
                sheriff_star(s, rig, path, tree if w is None else w.surface)
            name = f"necklace_{style}" + ("" if w is None else "@" + w.name)
            ob = s.finish(name, arm, coll, [M[m] for m in mats], {B("Spine2"): 1.0})
            for g in list(ob.vertex_groups):
                ob.vertex_groups.remove(g)
            for g in template.vertex_groups:
                ob.vertex_groups.new(name=g.name)
            transfer_weights(ob, template, k=6)
            out.append(ob)
    # wrists: a bangle on the right, a watch on the left
    for side, sgn in (("Left", 1), ("Right", -1)):
        wrist = rig.along(side + "ForeArm", 0.90)
        wax = rig.axis(side + "ForeArm")
        wr = radius_round(wrist, wax, rig.up, 0.02)
        if side == "Right":
            s = Shape()
            s.ring_tube(wrist, wax, rig.up, wr + 0.006, 0.0022, seg=28, sides=6, mat=0)
            out.append(s.finish("wrist_bangle", arm, coll, [M["gold"]],
                                {B(side + "ForeArm"): 0.7, B(side + "Hand"): 0.3}))
        else:
            s = Shape()
            s.ring_tube(wrist, wax, rig.up, wr + 0.004, 0.0024, seg=24, sides=4, mat=0, squash=1.0)
            topdir = (rig.fwd - wax * rig.fwd.dot(wax)).normalized()
            face_c = wrist + topdir * (wr + 0.007)
            s.cylinder(face_c - topdir * 0.003, face_c + topdir * 0.002, 0.009, seg=20, mat=0)
            s.disc(face_c + topdir * 0.0022, topdir, wax, 0.0075, seg=20, mat=1)
            out.append(s.finish("wrist_watch", arm, coll, [M["gold"], M["watch_face"]],
                                {B(side + "ForeArm"): 0.7, B(side + "Hand"): 0.3}))
    return out


def sheriff_star(s, rig, path, surface):
    """A sheriff's six-pointed star, a ball on each point and a raised boss in the middle, hung from the
    chain's lowest point on a little ring and lying flat on what is under it."""
    low = min(path, key=lambda p: rig.level(p))
    mid = neck_centre(rig)
    out = (low - mid) - rig.up * (low - mid).dot(rig.up)
    out = out.normalized() if out.length > 1e-6 else rig.fwd
    R, r = 0.0170, 0.0090                       # units: the points' and the notches' radius
    c = low - rig.up * (R + 0.0040)
    hit = on_surface(surface, c + out * 0.10, -out)
    nrm = out
    if hit is not None:
        nrm = (hit[1] + out * 0.5).normalized()
        c = hit[0] + hit[1] * 0.0026
    up = rig.up - nrm * rig.up.dot(nrm)
    outline = []
    for i in range(12):
        a = math.pi / 2 + 2 * math.pi * i / 12
        rad = R if i % 2 == 0 else r
        outline.append((math.cos(a) * rad, math.sin(a) * rad))
    s.prism(c, nrm, up.cross(nrm), outline, 0.0016, mat=0)
    other = nrm.cross(up.cross(nrm).normalized())
    ref = up.cross(nrm).normalized()
    for i in range(0, 12, 2):
        a = math.pi / 2 + 2 * math.pi * i / 12
        s.ball(c + (ref * math.cos(a) + other * math.sin(a)) * (R + 0.0012) - nrm * 0.0008, 0.0021, mat=0)
    s.cylinder(c - nrm * 0.0004, c + nrm * 0.0012, 0.0062, seg=16, mat=0, ref=ref)
    s.ring_tube(c + nrm * 0.0012, nrm, ref, 0.0055, 0.0007, seg=16, sides=4, mat=0)
    # the ring it hangs from, on the chain
    s.ring_tube(low - rig.up * 0.0022, ref, rig.up, 0.0026, 0.0007, seg=10, sides=4, mat=0)


# ================================================================== hair
HAIR = [
    # style, the generic model's meshes, triangles to keep of the base
    ("bob", ("HairCap_Bob", "HairBase_Bob"), 5000),
    ("ponytail", ("HairCap_Ponytail", "HairBase_Ponytail", "HairTie_Ponytail"), 5000),
    ("braids", ("HairCap_Braids", "HairBase_Braids", "HairTie_Braid.L", "HairTie_Braid.R",
                "HairTie_BraidTop.L", "HairTie_BraidTop.R"), 5000),
    ("long", ("HairCap_Curls", "HairBase_Curls"), 5500),
    ("waves", ("HairCap_LongWaves", "HairBase_LongWaves"), 6500),     # (its strands melted into one: HAIR_MELT)
    # the short styles: the scalp's cap and the style's own strands (the generic model renders them as
    # strands; here they are melted into one shape - each style's own: the pixie's crop, the crew cut's
    # brush, the side part's sweep, the undercut's long top over shaved sides)
    ("pixie", ("HairCap_Pixie", "HairRig_Pixie"), 4000),
    ("crew", ("HairCap_CrewCut", "HairRig_CrewCut"), 3500),
    ("sidepart", ("HairCap_SidePart", "HairRig_SidePart"), 4000),
    ("undercut", ("HairCap_Undercut", "HairRig_Undercut"), 4000),
]


# hair too fine to decimate (hundreds of thousands of strand triangles): its
# strands melted into one volume first (voxels of this many metres)
HAIR_MELT = {"HairBase_LongWaves": 0.006, "HairRig_Pixie": 0.0035, "HairRig_CrewCut": 0.003,
             "HairRig_SidePart": 0.0035, "HairRig_Undercut": 0.0035}


def strand_tubes(me, radius, sides=3):
    """A mesh of strands drawn as lines only (a short style's HairRig: each
    strand a run of edges, no faces) with each edge made a closed prism of
    this radius, a little longer than the edge so that the next one overlaps
    it: a volume the voxels can melt."""
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    ev = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(-1, 2)
    a, b = co[ev[:, 0]], co[ev[:, 1]]
    t = b - a
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    ref = np.where(np.abs(t[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    u = np.cross(t, ref)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(t, u)
    ang = np.arange(sides) * 2 * math.pi / sides
    ring = (np.cos(ang)[None, :, None] * u[:, None, :] + np.sin(ang)[None, :, None] * w[:, None, :]) * radius
    ext = t[:, None, :] * radius * 0.5
    verts = np.concatenate([a[:, None, :] + ring - ext, b[:, None, :] + ring + ext], axis=1).reshape(-1, 3)
    base = (np.arange(len(ev)) * 2 * sides)[:, None]
    i = np.arange(sides)
    j = (i + 1) % sides
    quads = np.stack([base + i, base + j, base + sides + j, base + sides + i], axis=-1).reshape(-1)
    caps = np.concatenate([base + i[::-1], base + sides + i], axis=1).reshape(-1)
    out = bpy.data.meshes.new("strand_tubes")
    out.vertices.add(len(verts))
    out.vertices.foreach_set("co", verts.ravel())
    loops = np.concatenate([quads, caps])
    out.loops.add(len(loops))
    out.loops.foreach_set("vertex_index", loops)
    nq, nc = len(quads) // 4, len(caps) // sides
    out.polygons.add(nq + nc)
    out.polygons.foreach_set("loop_start", np.concatenate([np.arange(nq) * 4, nq * 4 + np.arange(nc) * sides]))
    out.update(calc_edges=True)
    return out


def melted(src, voxel, arm, coll):
    """src as one remeshed volume (its strands merged), weighted as src was."""
    me = evaluated_mesh(src)
    bm = bmesh.new()
    lines = len(me.polygons) == 0 and len(me.edges) > 0
    if lines:
        # strands as lines (no faces, nothing to melt): each a thin tube first
        tubes = strand_tubes(me, voxel * U * 0.6)
        bm.from_mesh(tubes)
        bpy.data.meshes.remove(tubes)
    else:
        bm.from_mesh(me)
    one = remeshed(bm, voxel * U)
    bm.free()
    keep_largest_islands(one, 400)          # (strands that melted on their own: crumbs)
    smooth(one, 4 if lines else 2, 0.5 if lines else 0.4)   # (the tips' ragged ends rounded)
    out = bpy.data.meshes.new(src.name + "_melted")
    one.to_mesh(out)
    one.free()
    ob = new_object(src.name + "_lobby", out, [g.name for g in src.vertex_groups], arm, coll)
    ref = new_object(src.name + "_ref", me, [g.name for g in src.vertex_groups], arm, coll)
    transfer_weights(ob, ref)
    bpy.data.objects.remove(ref, do_unlink=True)
    bpy.data.meshes.remove(me)
    return ob


def hair_uv(ob, rig):
    """Strands from the crown down: u round the head, v down from the top."""
    me = ob.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv = me.uv_layers.active.data
    c = rig.head("Head") + rig.up * 0.05
    for p in me.polygons:
        us = []
        for li in p.loop_indices:
            d = me.vertices[me.loops[li].vertex_index].co - c
            u = math.atan2(d.dot(rig.left), -d.dot(rig.fwd)) / (2 * math.pi) * 3
            v = math.acos(max(-1, min(1, d.normalized().dot(rig.up)))) / math.pi * 4
            us.append([u, v])
        lo = min(x[0] for x in us)
        hi = max(x[0] for x in us)
        if hi - lo > 1.5:
            for x in us:
                if x[0] < 0:
                    x[0] += 3
        for li, x in zip(p.loop_indices, us):
            uv[li].uv = x


def make_hair(rig, arm, coll, M):
    out = []
    for style, names, budget in HAIR:
        srcs = [bpy.data.objects.get(n) for n in names]
        srcs = [s for s in srcs if s is not None and s.type == 'MESH']
        if not srcs:
            log(f"  hair_{style}: not in this model")
            continue
        parts = []
        for s in srcs:
            ob = melted(s, HAIR_MELT[s.name], arm, coll) if s.name in HAIR_MELT else \
                rebuilt(s, s.name + "_lobby", arm, coll)
            t = tris(ob)
            share = budget if s.name.startswith(("HairBase", "HairRig")) else \
                (1500 if s.name.startswith("HairCap") else 300)
            if t > share:
                decimate(ob, share / t)
            parts.append(ob)
        ob = join(parts, f"hair_{style}") if len(parts) > 1 else parts[0]
        ob.name = f"hair_{style}"
        ob.data.materials.clear()
        ob.data.materials.append(M["hair"])
        for p in ob.data.polygons:
            p.material_index = 0
        hair_uv(ob, rig)
        ob["covers"] = ""
        log(f"  hair_{style}: {tris(ob)} triangles")
        out.append(ob)
    return out


# ================================================================== the skin's materials
def lighten_skin(body):
    """The skin and face textures at 2048 (from 4096), stored as JPEG; the
    materials take the player's skin tint."""
    done = set()
    for m in bpy.data.materials:
        if not m.node_tree:
            continue
        if not (m.name.startswith(("tripo_mat", "Face_Skin", "Ear_Skin", "Mouth_Skin"))):
            continue
        m["tint"] = "skin"
        for n in m.node_tree.nodes:
            if n.type == 'TEX_IMAGE' and n.image and n.image.name not in done:
                img = n.image
                done.add(img.name)
                if img.size[0] > 2048:
                    img.scale(2048, 2048 * img.size[1] // img.size[0])
                img.file_format = 'JPEG'
    for m in bpy.data.materials:
        if m.name.startswith("Brows_") or m.name.startswith("Hair"):
            m["tint"] = "hair"
        if m.name.startswith(("Mouth_Inside", "Body_Socket")) and m.node_tree:
            for n in m.node_tree.nodes:
                if n.type == 'BSDF_PRINCIPLED':
                    for l in list(n.inputs["Base Color"].links):
                        m.node_tree.links.remove(l)
                    n.inputs["Base Color"].default_value = (0.32, 0.07, 0.08, 1.0)
                    n.inputs["Roughness"].default_value = 0.6


# ================================================================== export
def export(body, made_actions, keep_objects, out_path):
    arm = bpy.data.objects[ARM]
    keep = set(keep_objects) | {arm}
    for o in list(bpy.data.objects):
        if o not in keep:
            bpy.data.objects.remove(o, do_unlink=True)
    ad = arm.animation_data
    if ad:
        for t in list(ad.nla_tracks):
            ad.nla_tracks.remove(t)
    names = {a.name for a in made_actions.values()} if made_actions else set()
    for a in list(bpy.data.actions):
        if a.name not in names:
            bpy.data.actions.remove(a)
    if made_actions:
        LA.use(arm, made_actions.get("idle", next(iter(made_actions.values()))))
    for o in keep:
        o.hide_viewport = False
        o.hide_render = False
        try:
            o.hide_set(False)
        except RuntimeError:
            pass
    arm.scale = tuple(s * METRES for s in arm.scale)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=out_path, export_format='GLB', export_animation_mode='ACTIONS',
                              # every object is already a plain mesh on an armature (and with modifiers
                              # applied the exporter loses the materials' custom properties)
                              export_apply=False, export_yup=True, export_skins=True, export_influence_nb=4,
                              export_morph=False, export_extras=True, export_force_sampling=True,
                              export_optimize_animation_size=True, export_image_format='AUTO',
                              export_vertex_color='NONE',
                              export_jpeg_quality=88, export_def_bones=False, export_lights=False,
                              export_cameras=False)
    log(f"exported {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB); finishing it for the game")
    blend = os.path.splitext(out_path)[0] + ".blend"
    save_blend(blend)
    log(f"saved {blend} ({os.path.getsize(blend) / 1e6:.1f} MB)")
    glb_finish.finish(out_path, log=log)


def save_blend(path):
    """Saves the character as exported (to open and change in Blender): its animations kept,
    nothing the export left out (the generic model's other clothes and their images), its own
    images found from the .blend's folder so that it opens anywhere."""
    for a in bpy.data.actions:
        a.use_fake_user = True
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    bpy.data.use_autopack = False
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_mainfile(filepath=path, compress=True)
    backup = path + "1"
    if os.path.isfile(backup):
        os.remove(backup)


def build(body, out_dir, fast=False):
    t0 = time.time()
    path = os.path.join(REPO, f"generic_{body}_model", f"generic_{body}_model.blend")
    bpy.ops.wm.open_mainfile(filepath=path)
    _images.clear()                     # (the last body's images went with its file)
    log(f"{body}: opened in {time.time() - t0:.0f} s")
    show_all_collections()
    arm = bpy.data.objects[ARM]
    # LOBBY_ONLY=shirt_mesh,shoes_clown,...: a quick look at a few clothes (only those garments and shoes,
    # and of the animations the idle alone, or those LOBBY_CLIPS=walk,crouch_idle,... names too; not a
    # model for the game)
    only = {n for n in os.environ.get("LOBBY_ONLY", "").split(",") if n} or None
    clips = ("idle",) + tuple(n for n in os.environ.get("LOBBY_CLIPS", "").split(",") if n and n != "idle")
    made = {} if fast else LA.author(body, names=clips if only else LA.NAMES)
    log(f"{body}: animations in {time.time() - t0:.0f} s")
    if arm.animation_data:
        arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    rig = Rig(arm)
    coll = collection("Lobby")
    M = mats()
    lighten_skin(body)
    log("body")
    template = build_body(body, rig, arm, coll)
    face = build_face(body, arm, coll)
    lids_below_brows(template, face, rig)
    eyes_behind_lids(made, template, face, rig, arm)
    tree, smooth_tree = body_tree(template), drape_tree(template)
    log("clothes")
    # from the skin out, so that each is made over what it is worn over
    items = sorted([("garment", s) for s in GARMENTS if only is None or s["name"] in only]
                   + [("shoe", s) for s in SHOES if only is None or s["name"] in only],
                   key=lambda it: layer_of(it[1]["name"]))
    worn = []
    plant = Planted(arm, made["idle"], template) if made.get("idle") else None
    for kind, spec in items:
        if kind == "garment":
            worn.append(make_garment(spec, template, rig, arm, coll, M, tree, smooth_tree, worn))
            if spec.get("details") == "sheriff":
                sheriff_details(worn[-1], rig, template, arm, coll, M)
        else:
            worn.append(make_shoe(spec, template, rig, arm, coll, M, tree, worn, plant))
    if plant is not None:
        plant.free()
    log("the body's cells")
    clothes = dress(template, worn, rig, arm, coll, tree)
    log("hats, glasses, jewellery")
    hats = make_hats(template, rig, arm, coll, M)
    glasses = make_glasses(rig, template, arm, coll, M)
    jewels = make_jewelry(rig, template, arm, coll, M, worn)
    log("hair")
    hair = make_hair(rig, arm, coll, M)
    face_holes(clothes)
    lid_normals(clothes, face, rig, arm)
    keep = list(face.values()) + clothes + hats + glasses + jewels + hair
    out = os.path.join(out_dir, f"lobby_{body}.glb")
    export(body, made, keep, out)
    log(f"{body}: done in {time.time() - t0:.0f} s")
    return out


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    which = [a for a in argv if a in ("feminine", "masculine", "both")]
    fast = "--fast" in argv
    rest = [a for a in argv if a not in ("feminine", "masculine", "both", "--fast")]
    out_dir = rest[0] if rest else EXPORT
    bodies = ("feminine", "masculine") if not which or which[0] == "both" else (which[0],)
    for b in bodies:
        build(b, out_dir, fast)


if __name__ == "__main__":
    main()
