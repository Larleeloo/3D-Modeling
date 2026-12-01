"""
The multiplayer lobby's two people: mid-poly versions of the generic feminine
and masculine models, with the lobby's animations and a wardrobe of new
optional cosmetics, exported as one glTF binary each for the game
(Larsons-Multiplayer-Game's assets/models/lobby_<body>.glb).

What is built, for each body:

  * the body - the generic model's skin with its nose, mouth and the caps
    welded into it, brought down to about half its triangles (the same rig,
    proportions and UVs), then cut into regions (body_head, body_chest ...
    body_feet) so that the game can leave out what clothes cover;
  * the face's own parts - eyes, brows, teeth, tongue, ears - lighter;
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
EXPORT = os.path.join(HERE, "export")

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

    def __init__(self, arm):
        self.arm = arm
        W = arm.matrix_world
        self.W = W
        self.bones = {b.name: (W @ b.head_local, W @ b.tail_local) for b in arm.data.bones}
        feet = (self.head("LeftToeBase") + self.head("RightToeBase")) / 2
        top = self.tail("HeadTop_End") if B("HeadTop_End") in self.bones else self.head("HeadTop_End")
        self.up = (top - feet).normalized()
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


def decimate(ob, ratio):
    before = tris(ob)
    m = ob.modifiers.new("Decimate", 'DECIMATE')
    m.ratio = ratio
    m.use_collapse_triangulate = True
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
    has_alpha = name.startswith("print_")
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
        if alpha == 'MASK':
            ti.extension = 'EXTEND'         # (a print: clear past its edges, not repeated)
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
    """The welded, decimated body (kept as the template the clothes are cut
    from) and its region parts."""
    skin = bpy.data.objects[BODY_MESH[body]]
    parts = [skin]
    for n in ("Nose_Straight", "Mouth_Full", "Body_Caps"):
        o = bpy.data.objects.get(n)
        if o is not None:
            parts.append(o)
    copies = [rebuilt(o, o.name + "_lobby", arm, coll) for o in parts]
    whole = join(copies, "body_template")
    bm = bmesh.new()
    bm.from_mesh(whole.data)
    n0 = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    log(f"  welded the nose, mouth and caps in: {n0 - len(bm.verts)} vertices merged")
    bm.to_mesh(whole.data)
    bm.free()
    decimate(whole, BODY_RATIO)
    soften_covered(whole, rig, body)
    split_at_collar(whole, rig)
    body_regions(whole, rig)
    parts = split_regions(whole, rig, arm, coll)
    return whole, parts


def build_face(body, arm, coll):
    """Eyes, brows, teeth, tongue and ears: the first of each kind the generic
    model wears, lighter."""
    out = {}
    eyes = [o for o in bpy.data.objects if o.name.startswith("Eye_Hazel.")]
    if body == "masculine":
        eyes = [o for o in bpy.data.objects if o.name.startswith("Eye_Brown.")] or eyes
    picks = {
        "face_eyes": (eyes, 0.30),
        "face_brows": ([bpy.data.objects.get("Brows_Arched" if body == "feminine" else "Brows_Soft")], 0.6),
        "face_teeth": ([bpy.data.objects.get("Teeth_Upper_Full"), bpy.data.objects.get("Teeth_Lower_Full")], 0.3),
        "face_tongue": ([bpy.data.objects.get("Tongue_Full")], 1.0),
        "face_ears": ([bpy.data.objects.get("Ears_Round")], 0.35),
    }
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
        ob["covers"] = ""
        out[name] = ob
    return out


# ================================================================== clothes from the body's surface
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


def side_of(rig, p):
    return "Left" if (p - rig.mid).dot(rig.left) > 0 else "Right"


def apply_cuts(bm, rig, cuts):
    reg = bm.faces.layers.int.get("region")
    arm_idx, leg_idx, torso_idx = region_set(ARMS), region_set(LEGS), region_set(TORSO)
    for kind, *a in cuts:
        if kind in ("arm", "forearm", "thigh", "leg"):
            t = a[0]
            bone = {"arm": "Arm", "forearm": "ForeArm", "thigh": "UpLeg", "leg": "Leg"}[kind]
            pool = arm_idx if kind in ("arm", "forearm") else leg_idx
            for side in ("Left", "Right"):
                co = rig.along(side + bone, t)
                no = rig.axis(side + bone)
                if len(a) > 1:          # flip: keep the far side (a sock's top, a shoe's)
                    no = -no if a[1] == "below" else no
                cut_plane(bm, co, no, lambda f, side=side, pool=pool: f[reg] in pool
                          and side_of(rig, f.calc_center_median()) == side)
        elif kind == "neck":
            # (lift m above the collar, tilt): only the head's faces - the chest under a
            # top ends at the collar and stays whole, so it can be hidden
            only_head = region_set(["head"])
            if a[0] <= 0.001:
                # at the collar or below it: the head's region ends on the collar line already
                bmesh.ops.delete(bm, geom=[f for f in bm.faces if f[reg] in only_head], context='FACES')
                bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
                continue
            co, no = collar_plane(rig, a[0], a[1])
            cut_plane(bm, co, no, lambda f: f[reg] in only_head)
        elif kind == "waist":
            # a level (units above the hips' bone), "below" or "above" removed, a tilt down at the front
            dz, gone, tilt = a[0], a[1], (a[2] if len(a) > 2 else 0.0)
            co = rig.mid + rig.up * dz
            up = (rig.up * math.cos(math.radians(tilt)) + rig.fwd * math.sin(math.radians(tilt))).normalized()
            no = -up if gone == "below" else up
            pool = torso_idx | (region_set(["thighs_top"]) if gone == "below" else set())
            cut_plane(bm, co, no, lambda f: f[reg] in pool)
        elif kind == "plane":
            co, no, pool = a
            pidx = region_set(pool)
            cut_plane(bm, co, no, lambda f: f[reg] in pidx)
        else:
            raise ValueError(kind)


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


def push_out(bm, tree, gap):
    """Every vertex at least gap off the skin (along the skin's normal there);
    gap a number, or a function of the vertex."""
    moved = 0
    for v in bm.verts:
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
    for nv in new_verts:
        src = min(inward, key=lambda v: (v.co - nv.co).length_squared)
        nv.co = nv.co + inward[src] * depth


def body_tree(template):
    me = template.data
    verts = [v.co.copy() for v in me.vertices]
    polys = [tuple(p.vertices) for p in me.polygons]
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


GARMENTS = [
    # name, start regions, cuts, offset (m), fabric tile (m), materials, covers, extra
    dict(name="shirt_tee", start=TORSO | {"shoulders", "upperarms", "head"},
         cuts=[("arm", 0.55), ("neck", 0.0, COLLAR_TILT), ("waist", -0.004, "below", -4.0)],
         offset=0.007, tile=0.10, mats=["jersey", "print_joystick"], covers=["chest", "belly", "shoulders"],
         print=(0.19, -0.06, 0.10)),
    dict(name="shirt_longsleeve", start=TORSO | {"shoulders", "upperarms", "forearms", "head"},
         cuts=[("forearm", 0.93), ("neck", 0.0, COLLAR_TILT), ("waist", -0.004, "below", -4.0)],
         offset=0.008, tile=0.10, mats=["jersey", "print_arcade"],
         covers=["chest", "belly", "shoulders", "upperarms"], print=(0.19, -0.06, 0.10)),
    dict(name="shirt_tank", start=TORSO,
         cuts=[("scoop", 0.030, 40.0), ("waist", -0.004, "below", -4.0), ("armhole",)],
         offset=0.006, tile=0.10, mats=["jersey"], covers=["belly"]),
    dict(name="shirt_sweatshirt", start=TORSO | {"shoulders", "upperarms", "forearms", "head"},
         cuts=[("forearm", 0.95), ("neck", 0.014, 18.0), ("waist", -0.016, "below", -3.0)],
         offset=0.012, tile=0.12, mats=["fleece", "print_1up"],
         covers=["chest", "belly", "shoulders", "upperarms", "forearms"], print=(0.17, -0.06, 0.09), cuffs="rib"),
    dict(name="shirt_jacket", start=TORSO | {"shoulders", "upperarms", "forearms", "head"},
         cuts=[("forearm", 0.96), ("neck", 0.026, 10.0), ("waist", -0.022, "below", -3.0)],
         offset=0.018, tile=0.12, mats=["jacket_body", "jacket_sleeve"],
         covers=["chest", "belly", "shoulders", "upperarms", "forearms"], sleeves=1, cuffs="rib"),
    dict(name="shirt_crop", start={"chest", "belly", "shoulders", "upperarms", "head"},
         cuts=[("arm", 0.50), ("neck", 0.0, COLLAR_TILT), ("plane_spine1",)],
         offset=0.006, tile=0.10, mats=["jersey"], covers=["shoulders"]),
    dict(name="pants_jeans", start=HIPS | LEGS - {"feet"},
         cuts=[("waist", 0.018, "above", 6.0), ("leg", 0.94)],
         offset=0.008, tile=0.10, mats=["denim"], covers=["groin", "thighs_top", "thighs", "shins"]),
    dict(name="pants_joggers", start=HIPS | LEGS - {"feet"},
         cuts=[("waist", 0.022, "above", 6.0), ("leg", 0.90)],
         offset=0.011, tile=0.12, mats=["fleece2"], covers=["groin", "thighs_top", "thighs", "shins"], cuffs="rib2"),
    dict(name="pants_shorts", start=HIPS | {"thighs_top", "thighs"},
         cuts=[("waist", 0.018, "above", 6.0), ("thigh", 0.58)],
         offset=0.009, tile=0.10, mats=["denim"], covers=["groin", "thighs_top"]),
    dict(name="pants_leggings", start=HIPS | LEGS - {"feet"},
         cuts=[("waist", 0.024, "above", 4.0), ("leg", 0.90)],
         offset=0.003, tile=0.10, mats=["jersey2"], covers=["groin", "thighs_top", "thighs", "shins"]),
    dict(name="socks_ankle", start={"feet", "calves"},
         cuts=[("leg", 0.90, "below")],
         offset=0.002, tile=0.06, mats=["socks"], covers=[], band=0.02),
    dict(name="socks_crew", start={"feet", "calves"},
         cuts=[("leg", 0.50, "below")],
         offset=0.0025, tile=0.06, mats=["socks", "sock_stripes"], covers=["feet", "calves"], band=0.045),
    dict(name="socks_knee", start={"feet", "calves", "shins"},
         cuts=[("leg", 0.10, "below")],
         offset=0.003, tile=0.06, mats=["socks", "sock_stripes"], covers=["feet", "calves"],
         band=0.05),
    dict(name="underwear_briefs", start=HIPS | {"thighs_top", "belly"},
         cuts=[("waist", 0.004, "above", 8.0), ("thigh", 0.10)],
         offset=0.0025, tile=0.08, mats=["under"], covers=["groin"], waistband=0.018),
    dict(name="underwear_boxers", start=HIPS | {"thighs_top", "thighs", "belly"},
         cuts=[("waist", 0.010, "above", 6.0), ("thigh", 0.38)],
         offset=0.005, tile=0.08, mats=["under"], covers=["groin"], waistband=0.02),
    dict(name="undertop_bandeau", start={"chest", "belly"},
         cuts=[("band",)],
         offset=0.003, tile=0.08, mats=["under"], covers=[]),
    dict(name="undertop_tank", start=TORSO,
         cuts=[("scoop", 0.036, 45.0), ("waist", 0.0, "below", -4.0), ("armhole",)],
         offset=0.003, tile=0.08, mats=["under"], covers=[]),
]


def extra_cuts(spec, rig):
    """The cuts a spec names by a word: armholes, a crop's hem, a bandeau's band."""
    out = []
    for c in spec["cuts"]:
        if c[0] == "armhole":
            for side, sgn in (("Left", 1), ("Right", -1)):
                co = rig.head(side + "Arm") - rig.left * sgn * 0.012 - rig.up * 0.006
                no = (rig.left * sgn * 0.85 + rig.up * 0.53).normalized()
                out.append(("plane", co, no, ["chest", "shoulders", "belly"]))
        elif c[0] == "scoop":
            depth, angle = c[1], c[2]
            co = rig.head("Neck") - rig.up * depth
            no = (rig.up * math.cos(math.radians(angle)) + rig.fwd * math.sin(math.radians(angle))).normalized()
            out.append(("plane", co, no, ["chest", "shoulders", "belly", "head"]))
            out.append(("neck", -0.02, 0.0))
        elif c[0] == "plane_spine1":
            co = rig.head("Spine2") - rig.up * 0.012
            out.append(("plane", co, -rig.up, ["chest", "belly", "hips"]))
        elif c[0] == "band":
            lo = rig.head("Spine2") - rig.up * 0.016
            hi = rig.head("LeftArm") - rig.up * 0.026
            out.append(("plane", lo, -rig.up, ["chest", "belly", "hips"]))
            out.append(("plane", hi, rig.up, ["chest", "belly", "head", "shoulders"]))
        else:
            out.append(c)
    return out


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


def band_at_edge(bm, mat_index, pick, dist):
    """Faces within dist of the open edges whose vertices pick accepts take
    mat_index (a cuff, a waistband)."""
    edge = [v for v in bm.verts if v.is_boundary and pick(v)]
    if not edge:
        return
    kd = KDTree(len(edge))
    for i, v in enumerate(edge):
        kd.insert(v.co, i)
    kd.balance()
    for f in bm.faces:
        if f.material_index == 0 and kd.find(f.calc_center_median())[2] < dist:
            f.material_index = mat_index


def assign_band(bm, rig, mat_index, bone, dist, frm):
    """Faces within dist (units) of the garment's open end along a limb bone
    take the band's material (a sock's stripes, a cuff)."""
    reg = bm.faces.layers.int.get("region")
    uv = bm.loops.layers.uv.verify()
    for side in ("Left", "Right"):
        ax = rig.axis(side + bone)
        h = rig.head(side + bone)
        faces = [f for f in bm.faces if side_of(rig, f.calc_center_median()) == side and f[reg] in region_set(LEGS)]
        if not faces:
            continue
        top = min((v.co - h).dot(ax) for f in faces for v in f.verts) if frm == "top" else None
        for f in faces:
            s = (f.calc_center_median() - h).dot(ax)
            if top is not None and s - top < dist:
                f.material_index = mat_index
                for lp in f.loops:
                    lp[uv].uv = (lp[uv].uv[0], ((lp.vert.co - h).dot(ax) - top) / dist)


def make_garment(spec, template, rig, arm, coll, M, tree, smooth_tree):
    me = template.data.copy()
    me.materials.clear()
    bm = bmesh.new()
    bm.from_mesh(me)
    reg = bm.faces.layers.int.get("region")
    start = region_set(spec["start"])
    keep_faces(bm, [f for f in bm.faces if f[reg] in start])
    apply_cuts(bm, rig, extra_cuts(spec, rig))
    keep_largest_islands(bm)
    sleeve = sleeve_seam(bm, rig) if spec.get("sleeves") else None
    off = spec["offset"] * U
    # out from the skin along normals smoothed over the creases, then draped:
    # smoothed (without shrinking) so that it skims over small bumps
    nrm = smoothed_normals(bm, 3)
    for v in bm.verts:
        v.co += nrm[v] * off
    taubin(bm, 4)
    drape(bm, smooth_tree, off)
    taubin(bm, 3)
    # where the body is hidden under it the cloth may skim it; where the body is
    # drawn under it (a sleeve over an arm, trousers over the ankle) it keeps off
    covered = region_set(spec["covers"])
    push_out(bm, tree, lambda v: off * (0.25 if all(f[reg] in covered for f in v.link_faces) else 0.8))
    smooth_boundary(bm, 3)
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
    if spec.get("band"):
        keys.append("sock_stripes") if "sock_stripes" not in keys else None
        assign_band(bm, rig, keys.index("sock_stripes") if "sock_stripes" in keys else 0, "Leg",
                    spec["band"] * U, "top")
    if spec.get("print"):
        w, lo, hi = spec["print"]
        pk = [k for k in keys if k.startswith("print_")][0]
        add_print(bm, rig, keys.index(pk), w * U, lo * U, hi * U)
    if spec.get("cuffs"):
        # ribbed cuffs at the sleeves' and the legs' ends
        keys.append(spec["cuffs"])
        ends = region_set(["forearms", "hands", "shins", "calves", "feet"])
        band_at_edge(bm, len(keys) - 1, lambda v: any(f[reg] in ends for f in v.link_faces), 0.045 * U)
    if spec.get("waistband"):
        keys.append("under_band")
        top = region_set(["belly", "hips", "chest"])
        band_at_edge(bm, len(keys) - 1, lambda v: any(f[reg] in top for f in v.link_faces) and
                     rig.level(v.co) > rig.level(rig.mid) - 0.02 * U, spec["waistband"] * U)
    hem(bm, off * 0.9 + 0.003 * U)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    ob = new_object(spec["name"], me, [g.name for g in template.vertex_groups], arm, coll)
    for k in keys:
        ob.data.materials.append(M[k])
    ob["covers"] = ",".join(spec["covers"])
    log(f"  {spec['name']}: {tris(ob)} triangles, covers {ob['covers'] or 'nothing'}")
    return ob


# ================================================================== shoes
SHOES = (
    # the top: ("ankle", metres above the ankle joint) or ("leg", t down the shin);
    # tilt: degrees lower at the front; off/sole/toe in metres
    dict(name="shoes_sneakers", top=("ankle", 0.018), tilt=14.0, off=0.009, sole=0.020, toe=0.045,
         upper="canvas", bottom="rubber", covers="feet"),
    dict(name="shoes_hightops", top=("leg", 0.80), tilt=8.0, off=0.009, sole=0.020, toe=0.045,
         upper="canvas", bottom="rubber", covers="feet"),
    dict(name="shoes_boots", top=("leg", 0.52), tilt=4.0, off=0.008, sole=0.024, toe=0.0,
         upper="leather_boot", bottom="rubber_dark", covers="feet,calves"),
)
SHOE_VOXEL = 0.004          # metres: the remesh that melts the toes into a toe box
SHOE_TRIS = 2600            # both feet


def shoe_top(rig, side, spec):
    """The plane the shoe ends at (normal pointing up the leg)."""
    kind, v = spec["top"]
    leg_up = -rig.axis(side + "Leg")
    tilt = math.radians(spec["tilt"])
    if kind == "ankle":
        co = rig.head(side + "Foot") + rig.up * v * U
        no = rig.up * math.cos(tilt) + rig.fwd * math.sin(tilt)
    else:
        co = rig.along(side + "Leg", v)
        no = leg_up * math.cos(tilt) + rig.fwd * math.sin(tilt)
    return co, no.normalized()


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
        tube_edges = [e for e in bm.edges if e.is_boundary]
        bmesh.ops.holes_fill(bm, edges=tube_edges, sides=0)
    return bm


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


def transfer_weights(ob, template, k=4, rig=None, sides=None):
    """Each vertex of ob weighted as the nearest skin around it (inverse
    distance over the k nearest of the template's vertices). Given the rig
    and each vertex's side ("Left" or "Right", by vertex index), only the
    skin on that side: a shoe follows its own foot, however close the other
    foot stands (the masculine body's feet are close enough that the inside
    of one shoe would otherwise take the other foot's bones, and stretch
    across to it as the legs part)."""
    tm = template.data
    trees = {}
    for sd in (("Left", "Right") if sides else (None,)):
        members = [v for v in tm.vertices if sd is None or side_of(rig, v.co) == sd]
        kd = KDTree(len(members))
        for v in members:
            kd.insert(v.co, v.index)
        kd.balance()
        trees[sd] = kd
    names = {g.index: g.name for g in template.vertex_groups}
    groups = {g.name: g for g in ob.vertex_groups}
    for v in ob.data.vertices:
        acc = {}
        kd = trees[sides[v.index] if sides else None]
        for co, i, d in kd.find_n(v.co, k):
            w = 1.0 / (d + 1e-5)
            for ge in tm.vertices[i].groups:
                acc[ge.group] = acc.get(ge.group, 0.0) + w * ge.weight
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(w for _, w in top) or 1.0
        for gi, w in top:
            groups[names[gi]].add([v.index], w / tot, 'REPLACE')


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


def make_shoe(spec, template, rig, arm, coll, M, tree):
    """A pair: each foot's last (its hull) and the leg up to the top,
    remeshed into one smooth skin, opened at the top, decimated; the sole and
    a sneaker's toe cap in rubber."""
    name, off = spec["name"], spec["off"] * U
    bm = bmesh.new()
    for side in ("Left", "Right"):
        co, no = shoe_top(rig, side, spec)
        vol = foot_volume(template, rig, side, co, no, off)
        one = remeshed(vol, SHOE_VOXEL * U)
        vol.free()
        cut_plane(one, co, no, lambda f: True)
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
    # the bottom no lower than a few millimetres under the bare foot (it stands on the same floor)
    feet = REGIONS.index("feet")
    reg = template.data.attributes["region"].data
    floor = {}
    for p in template.data.polygons:
        if reg[p.index].value == feet:
            sd = side_of(rig, p.center)
            lv = min(rig.level(template.data.vertices[i].co) for i in p.vertices)
            floor[sd] = min(floor.get(sd, 1e9), lv)
    for v in bm.verts:
        lowest = floor.get(side_of(rig, v.co), -1e9) - 0.003 * U
        lv = rig.level(v.co)
        if lv < lowest:
            v.co += rig.up * (lowest - lv)
    bm.normal_update()
    tip = {sd: max((v.co.dot(rig.fwd) for v in bm.verts if side_of(rig, v.co) == sd), default=0.0)
           for sd in ("Left", "Right")}
    for f in bm.faces:
        c = f.calc_center_median()
        sd = side_of(rig, c)
        h = rig.level(c) - floor.get(sd, 0.0)
        toe = spec["toe"] > 0 and c.dot(rig.fwd) > tip[sd] - spec["toe"] * U and h < 0.035 * U
        f.material_index = 1 if h < spec["sole"] * U or toe else 0
    box_uv(bm, rig, 0.08 * U)
    hem(bm, off * 0.9)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.materials.append(M[spec["upper"]])
    ob.data.materials.append(M[spec["bottom"]])
    for g in list(ob.vertex_groups):
        ob.vertex_groups.remove(g)
    for g in template.vertex_groups:
        ob.vertex_groups.new(name=g.name)
    transfer_weights(ob, template, rig=rig, sides=island_sides(ob.data, rig))
    ob["covers"] = spec["covers"]
    log(f"  {name}: {tris(ob)} triangles")
    return ob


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


def make_hats(template, rig, arm, coll, M):
    out = []
    eyes = (rig.head("eye.L") + rig.head("eye.R")) / 2
    c, rad, top = head_metrics(rig, template)

    # the baseball cap: a crown over the scalp and a brim in front
    def brim(bm, plane):
        uv = bm.loops.layers.uv.verify()
        base = eyes + rig.up * 0.024 + rig.fwd * 0.0
        ring, outer = [], []
        for i in range(13):
            a = math.radians(-75 + 150 * i / 12)
            d = rig.fwd * math.cos(a) + rig.left * math.sin(a)
            p_in = c + rig.up * (rig.level(base) - rig.level(c)) + d * (rad + 0.006)
            p_out = p_in + d * 0.05 * (0.6 + 0.4 * math.cos(a)) + rig.fwd * 0.012 - rig.up * 0.010
            ring.append(bm.verts.new(p_in))
            outer.append(bm.verts.new(p_out))
        for i in range(12):
            f = bm.faces.new((ring[i], ring[i + 1], outer[i + 1], outer[i]))
            f.material_index = 1
            for lp in f.loops:
                lp[uv].uv = (i / 12.0, 0.0)
    out.append(head_shell(template, rig, arm, coll, "hat_cap", 0.024, -0.012, 0.020,
                          [M["cap"], M["cap_brim"]], extra=brim))
    # the beanie: down to the brows, thick knit, a turned-up cuff and a little slouch
    def beanie(bm, plane):
        co, no = plane
        bm.normal_update()
        cuff = 0.045 * U
        hts = [(v.co - co).dot(no) for v in bm.verts]
        top = max(hts)
        for v, h in zip(bm.verts, hts):
            if h < cuff:
                v.co += v.normal * 0.007 * U * (1.0 - (h / cuff) ** 6)
            if h > top * 0.55:
                v.co += no * 0.016 * U * ((h - top * 0.55) / (top * 0.45)) ** 2
        for f in bm.faces:
            f.material_index = 1 if (f.calc_center_median() - co).dot(no) < cuff else 0
    out.append(head_shell(template, rig, arm, coll, "hat_beanie", 0.020, -0.028, 0.020,
                          [M["knit_hat"], M["knit_cuff"]], smooth_iter=14, extra=beanie))
    # the bucket hat: a crown and a brim sloping down all round
    def bucket_brim(bm, plane):
        uv = bm.loops.layers.uv.verify()
        lvl = c + rig.up * 0.032
        inner, outer = [], []
        for i in range(32):
            a = 2 * math.pi * i / 32
            d = rig.fwd * math.cos(a) + rig.left * math.sin(a)
            inner.append(bm.verts.new(lvl + d * (rad + 0.008)))
            outer.append(bm.verts.new(lvl + d * (rad + 0.040) - rig.up * 0.020))
        for i in range(32):
            j = (i + 1) % 32
            f = bm.faces.new((inner[i], inner[j], outer[j], outer[i]))
            f.material_index = 0
            for lp, (u, v) in zip(f.loops, ((i / 8, 0), ((i + 1) / 8, 0), ((i + 1) / 8, 1), (i / 8, 1))):
                lp[uv].uv = (u, v)
    out.append(head_shell(template, rig, arm, coll, "hat_bucket", 0.034, 0.010, 0.022,
                          [M["felt"]], smooth_iter=16, extra=bucket_brim))
    # headphones: a band over the crown and a cup on each ear
    s = Shape()
    ear_l = c + rig.left * (rad + 0.012) - rig.up * 0.010
    ear_r = c - rig.left * (rad + 0.012) - rig.up * 0.010
    band_c = c - rig.up * 0.010
    s.ring_tube(band_c, rig.fwd, rig.left, rad + 0.018, 0.0045, seg=20, sides=6, mat=0,
                arc=(0.0, math.pi), squash=(top - rig.level(band_c) + 0.010) / (rad + 0.018))
    for p, sgn in ((ear_l, 1), (ear_r, -1)):
        s.cylinder(p - rig.left * sgn * 0.002, p + rig.left * sgn * 0.014, 0.024, seg=18, mat=0, ref=rig.fwd)
        s.cylinder(p - rig.left * sgn * 0.004, p - rig.left * sgn * 0.0005, 0.021, seg=18, mat=1, ref=rig.fwd)
    out.append(s.finish("hat_headphones", arm, coll, [M["phones"], M["phones_pad"]], {B("Head"): 1.0}))
    return out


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


def make_jewelry(rig, template, arm, coll, M):
    out = []
    ears = bpy.data.objects.get("face_ears")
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

    # the neck's ring at its base, from the skin
    neck_base = rig.head("Neck")
    ax = rig.axis("Neck")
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

    nc = neck_base + ax * 0.004
    nr = radius_round(nc, ax, rig.fwd)
    tilt = (ax * math.cos(math.radians(30)) + rig.fwd * math.sin(math.radians(30))).normalized()
    s = Shape()
    s.ring_tube(nc - rig.fwd * 0.004, tilt, rig.fwd, nr + 0.010, 0.0011, seg=40, sides=5, mat=0)
    push_out(s.bm, tree, 0.0022)
    out.append(s.finish("necklace_chain", arm, coll, [M["gold"]],
                        {B("Neck"): 0.5, B("Spine2"): 0.5}))
    s = Shape()
    s.ring_tube(nc - rig.fwd * 0.004, tilt, rig.fwd, nr + 0.010, 0.0010, seg=40, sides=5, mat=0)
    pend = nc + rig.fwd * (nr + 0.012) - rig.up * 0.045
    s.disc(pend + rig.fwd * 0.002, rig.fwd, rig.up, 0.008, seg=6, mat=1)
    s.ring_tube(pend, rig.fwd, rig.up, 0.008, 0.0012, seg=6, sides=4, mat=0)
    push_out(s.bm, tree, 0.0022)
    out.append(s.finish("necklace_pendant", arm, coll, [M["gold"], M["gem"]], {B("Neck"): 0.4, B("Spine2"): 0.6}))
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


# ================================================================== hair
HAIR = [
    # style, the generic model's meshes, triangles to keep of the base
    ("bob", ("HairCap_Bob", "HairBase_Bob"), 5000),
    ("ponytail", ("HairCap_Ponytail", "HairBase_Ponytail", "HairTie_Ponytail"), 5000),
    ("braids", ("HairCap_Braids", "HairBase_Braids", "HairTie_Braid.L", "HairTie_Braid.R",
                "HairTie_BraidTop.L", "HairTie_BraidTop.R"), 5000),
    ("long", ("HairCap_Curls", "HairBase_Curls"), 5500),
    ("waves", ("HairCap_LongWaves", "HairBase_LongWaves"), 6500),     # (its strands melted into one: HAIR_MELT)
    ("pixie", ("HairCap_Pixie",), 2500),
    ("crew", ("HairCap_CrewCut",), 2500),
    ("sidepart", ("HairCap_SidePart",), 2500),
    ("undercut", ("HairCap_Undercut",), 2500),
]


# hair too fine to decimate (hundreds of thousands of strand triangles): its
# strands melted into one volume first (voxels of this many metres)
HAIR_MELT = {"HairBase_LongWaves": 0.006}


def melted(src, voxel, arm, coll):
    """src as one remeshed volume (its strands merged), weighted as src was."""
    me = evaluated_mesh(src)
    bm = bmesh.new()
    bm.from_mesh(me)
    one = remeshed(bm, voxel * U)
    bm.free()
    keep_largest_islands(one, 400)          # (strands that melted on their own: crumbs)
    smooth(one, 2, 0.4)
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
            share = budget if s.name.startswith("HairBase") else (1500 if s.name.startswith("HairCap") else 300)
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
    made = {} if fast else LA.author(body)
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
    template, regions = build_body(body, rig, arm, coll)
    face = build_face(body, arm, coll)
    tree, smooth_tree = body_tree(template), drape_tree(template)
    log("clothes")
    clothes = [make_garment(spec, template, rig, arm, coll, M, tree, smooth_tree) for spec in GARMENTS]
    clothes += [make_shoe(spec, template, rig, arm, coll, M, tree) for spec in SHOES]
    log("hats, glasses, jewellery")
    hats = make_hats(template, rig, arm, coll, M)
    glasses = make_glasses(rig, template, arm, coll, M)
    jewels = make_jewelry(rig, template, arm, coll, M)
    log("hair")
    hair = make_hair(rig, arm, coll, M)
    keep = list(regions.values()) + list(face.values()) + clothes + hats + glasses + jewels + hair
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
