"""
Step 14a - what the pixel-art sprites are drawn from.

For every item, state, view and frame of the game sprites (step 13), render
the item and what can hide it once more - not as a picture, but as data:
which object each pixel shows (the item, one of its holdouts, or nothing), the
surface's own colours (Cycles' diffuse + transmission colour passes, and the
glossy colour separately - that is where metal keeps its colour), its glow,
its normal and its depth. Rendered at 256 x 256 with the sprites' framing and
reduced to a 128 x 128 summary (every summary pixel is a 2 x 2 block: how
much of it is the item and how much a holdout, their mean colour, normal and
depth), which is all masculine_model_pixel_art.py needs to draw the 128- and
64-pixel sprites - and lets that step be rerun without rendering again.

Nothing is lit (the colour passes are the materials' own colours), so a render
is one sample with no bounces. The holdouts are ordinary visible objects here,
marked by their object index: pixel art needs to know not just that something
hides the item but whether it is in front of it or behind it, to know where an
outline belongs.

Usage:
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_pixel_passes.py -- CACHE_DIR [items=body,sword] \\
      [states=walk] [views=side:s,middle:e] [threads=2] [closeup] [packed] [step=2]

With packed the items that switch no collections on (everything but the
hair styles, the makeup and what is cut against them) are rendered together,
their boxes packed into one picture a frame (see "packed frames" below): many
times faster for small things, the passes the same.

With closeup it renders the cutscene close-ups instead (the conversation clips
of masculine_model_conversation.py, close framed, from their one view, of every
item a close-up can show) - into a cache of their own.

CACHE_DIR/<slot>/<item>/<state>_<elevation>_<direction>.npz, one per sheet;
existing files are skipped, so an interrupted run resumes. CACHE_DIR/holdouts.json
says which items (of the outfit) can stand in front of each item.
"""

import bpy
import json
import math
import os
import sys
import time
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_sprites as S              # noqa: E402
from exr_passes import read_exr                  # noqa: E402

RES = 256          # rendered
OUT = 128          # summary (2 x 2 rendered pixels each)
Z0 = 5.0           # the camera is 5 units from the pivot: depths are stored as z - Z0
# every how many frames of a state is rendered (step=2: every other one - the
# wardrobe's close-ups of "rest", 45 frames played at 15 a second)
FRAME_STEP = 1

# Colour channels, for recolouring the pixel art (masculine_model_pixel_art.py):
# every material says which of an item's colours it is - "own" (the colour
# the item's slot picks: a shirt's cloth, a mouth's lips, hair), "skin" (the
# body's skin tone, wherever skin is: body, ears, nose, round the lips) or
# "fixed" (never recoloured: teeth, a boot's sole, brass) - plus a sub-colour
# (0..3) for parts that recolour together but stay apart (the dress's hem
# band, the hair's underlayer, the areolas). Written as an AOV, code =
# channel * 4 + sub.
OWN, SKIN, FIXED = 0, 1, 2
CHANNEL = {
    "tripo_mat_bae24199": (SKIN, 0), "Face_Skin": (SKIN, 0), "Ear_Skin": (SKIN, 0),
    "Mouth_Inside": (FIXED, 0), "Teeth": (FIXED, 1), "Tongue": (FIXED, 2), "Body_Socket": (FIXED, 0),
    "Boots_Sole": (FIXED, 0), "Cape_Trim": (FIXED, 0), "Hair_Tie": (FIXED, 0),
    "Shirt_Lace": (FIXED, 0), "Belt_Leather": (FIXED, 0), "Belt_Buckle": (FIXED, 1),
    "Scabbard_Leather": (FIXED, 0), "Hat_Straw": (FIXED, 0), "Hat_Ribbon": (FIXED, 1),
    "Sword_Steel": (FIXED, 0), "Sword_Brass": (FIXED, 1), "Sword_Grip": (FIXED, 2),
    "Shield_Wood": (FIXED, 0), "Shield_Iron": (FIXED, 1),
    "Dress_Band": (FIXED, 2), "Beanie_Rib": (OWN, 0), "Hair_Base": (OWN, 1),
    "Axe_Tex": (FIXED, 0), "Bow_Tex": (FIXED, 0), "Bow_String": (FIXED, 1), "Arrow_Tex": (FIXED, 2),
    "Crossbow_Tex": (FIXED, 0), "Staff_Tex": (FIXED, 0),
    "Wand_Wood": (FIXED, 0), "Wand_Grip": (FIXED, 1), "Wand_Tip": (FIXED, 2),
    "Mace_Head": (FIXED, 0), "Mace_Haft": (FIXED, 1), "Mace_Grip": (FIXED, 2),
    "Dagger_Blade": (FIXED, 0), "Dagger_Hilt": (FIXED, 1), "Dagger_Grip": (FIXED, 2),
    # the armour (its own colours: no dyes)
    "Mail_Iron": (FIXED, 0), "Mail_Brass": (FIXED, 1), "Mail_Leather": (FIXED, 2),
    "Iron_Plate": (FIXED, 0), "Iron_Trim": (FIXED, 1), "Steel_Plate": (FIXED, 0), "Steel_Trim": (FIXED, 1),
    "Gauntlet_Leather": (FIXED, 2),
    # the outfits (masculine_model_outfits.py): their metal, leather, gems' settings
    # and trims keep their colours; the cloth, the felt, the silk and the gems
    # themselves take the dyes
    "Bronze_Plate": (FIXED, 0), "Bronze_Trim": (FIXED, 1), "Horn_Bone": (FIXED, 2),
    "Cap_Leather": (FIXED, 0), "Cap_Trim": (FIXED, 1),
    "Wizard_Band": (FIXED, 1), "TopHat_Band": (FIXED, 1), "Tricorn_Trim": (FIXED, 1),
    "Hood_Lining": (FIXED, 1), "Crown_Gold": (FIXED, 0), "Circlet_Silver": (FIXED, 0),
    "Flower_Leaf": (FIXED, 0), "Flower_Heart": (FIXED, 1),
    "Goggle_Brass": (FIXED, 0), "Goggle_Lens": (FIXED, 1), "Patch_Strap": (FIXED, 0),
    "Mask_Trim": (FIXED, 0), "Mask_Ribbon": (FIXED, 1), "Monocle_Gold": (FIXED, 0), "Monocle_Lens": (FIXED, 1),
    "Amulet_Gem": (FIXED, 1), "Choker_Cameo": (FIXED, 0), "Scarf_Stripe": (FIXED, 0),
    "Stud_Setting": (FIXED, 0), "Drop_Gold": (FIXED, 0),
    "Gambeson_Quilt": (FIXED, 0), "Gambeson_Trim": (FIXED, 1),
    "Waistcoat_Trim": (FIXED, 0), "Waistcoat_Button": (FIXED, 1),
    "Robe_Trim": (FIXED, 0), "Coat_Lining": (FIXED, 0), "Breeches_Band": (FIXED, 0), "Skirt_Band": (FIXED, 0),
    "RidingBoots_Cuff": (FIXED, 1), "Sandal_Sole": (FIXED, 0),
    "Gear_Brass": (FIXED, 0), "Gear_Copper": (FIXED, 1),
    "Corset_Boning": (FIXED, 0), "Corset_Lace": (FIXED, 1), "Sash_Fringe": (FIXED, 0),
    "Pouch_Brass": (FIXED, 2), "Pouch_Leather": (FIXED, 3),
    "Scale_Bronze": (FIXED, 0), "Scale_Trim": (FIXED, 1),
    "Jerkin_Leather": (FIXED, 0), "Jerkin_Trim": (FIXED, 1),
    "Greave_Leather": (FIXED, 0), "Greave_Strap": (FIXED, 1),
    "Bracer_Leather": (FIXED, 0), "Bracer_Lace": (FIXED, 1),
    "Pack_Leather": (FIXED, 0), "Pack_Bedroll": (FIXED, 1),
    "Wing_Brass": (FIXED, 0), "Wing_Copper": (FIXED, 1),
    # the shields (masculine_model_shields.py, shield_shapes.py): the face 0, the rim
    # 1, the boss or the charge 2, the wooden back 3 (as the Tailor tints them)
    "Buckler_Steel": (FIXED, 0), "Buckler_Brass": (FIXED, 1),
    "Wicker_Weave": (FIXED, 0), "Wicker_Rim": (FIXED, 1), "Wicker_Boss": (FIXED, 2),
    "Targe_Leather": (FIXED, 0), "Targe_Rim": (FIXED, 1), "Targe_Stud": (FIXED, 2),
    "Heater_Paint": (FIXED, 0), "Heater_Rim": (FIXED, 1), "Heater_Charge": (FIXED, 2), "Heater_Wood": (FIXED, 3),
    "Kite_Paint": (FIXED, 0), "Kite_Rim": (FIXED, 1), "Kite_Cross": (FIXED, 2), "Kite_Wood": (FIXED, 3),
    "Spiked_Wood": (FIXED, 0), "Spiked_Iron": (FIXED, 1),
    "Tower_Paint": (FIXED, 0), "Tower_Brass": (FIXED, 1), "Tower_Wood": (FIXED, 3),
    "GearShield_Brass": (FIXED, 0), "GearShield_Copper": (FIXED, 1), "GearShield_Steel": (FIXED, 2),
    "Lantern_Steel": (FIXED, 0), "Lantern_Brass": (FIXED, 1), "Lantern_Glass": (FIXED, 2),
    "Aegis_Crystal": (FIXED, 0), "Aegis_Silver": (FIXED, 1),
    "Mirror_Silver": (FIXED, 0), "Mirror_Gold": (FIXED, 1),
}
AOV_CHANNEL = "chn"
AOV_HAIR = "hair"


def log(*a):
    print("[pixel]", *a, flush=True)


def setup(sc, threads):
    S.RES = RES                                    # the sprites module projects borders with it
    S.render_setup(sc, 1, threads)
    r = sc.render
    im = r.image_settings
    im.media_type = 'MULTI_LAYER_IMAGE'
    im.exr_codec = 'NONE'
    im.color_depth = '32'
    c = sc.cycles
    # one sample: every pass is then that one ray's (Cycles averages the AOVs
    # over samples, which would blur the channel codes at every edge); the 2 x 2
    # reduction to the summary is the antialiasing
    c.samples = 1
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.max_bounces = 0
    c.transparent_max_bounces = 16
    c.pixel_filter_type = 'BOX'
    c.filter_width = 1.0
    sc.view_settings.view_transform = 'Standard'
    sc.view_settings.look = 'None'
    r.use_compositing = False                  # the passes are read raw
    r.use_sequencer = False
    vl = bpy.context.view_layer
    vl.use_pass_z = True
    vl.use_pass_normal = True
    vl.use_pass_object_index = True
    vl.use_pass_emit = True
    vl.use_pass_diffuse_color = True
    vl.use_pass_glossy_color = True
    vl.use_pass_transmission_color = True
    vl.cycles.denoising_store_passes = False
    vl.pass_alpha_threshold = 0.3            # (the makeup's soft edges count)
    have = {a.name for a in vl.aovs}
    for name, kind in ((AOV_CHANNEL, 'VALUE'), (AOV_HAIR, 'COLOR')):
        if name not in have:
            a = vl.aovs.add()
            a.name = name
            a.type = kind


def _aov_node(nt, name):
    n = next((x for x in nt.nodes if x.type == 'OUTPUT_AOV' and x.aov_name == name), None)
    if n is None:
        n = nt.nodes.new("ShaderNodeOutputAOV")
        n.aov_name = name
    return n


def mark_materials(obs):
    """Every material of `obs` writes its channel code (and a hair strand
    material where it is along the strand) into the AOVs. Temporary: the
    renderer's copy of the file is never saved."""
    done = set()
    for ob in obs:
        for slot in getattr(ob, "material_slots", []):
            mat = slot.material
            if mat is None or mat.name in done or not mat.use_nodes:
                continue
            done.add(mat.name)
            nt = mat.node_tree
            ch, sub = CHANNEL.get(mat.name, (OWN, 0))
            aov = _aov_node(nt, AOV_CHANNEL)
            for lk in list(aov.inputs["Value"].links):
                nt.links.remove(lk)
            aov.inputs["Value"].default_value = float(ch * 4 + sub)
            # the lips (own) inside the mouth's skin, by the lipstick's mask
            if mat.name.startswith("Mouth_Skin"):
                grp = next((n for n in nt.nodes if n.type == 'GROUP' and "Lip Mask" in n.inputs), None)
                src = grp.inputs["Lip Mask"].links[0].from_socket \
                    if grp is not None and grp.inputs["Lip Mask"].links else None
                aov.inputs["Value"].default_value = float(SKIN * 4)
                if src is not None:
                    # (the Lipstick group reads the mask from the red channel)
                    sep = nt.nodes.new("ShaderNodeSeparateColor")
                    nt.links.new(src, sep.inputs["Color"])
                    gt = nt.nodes.new("ShaderNodeMath")
                    gt.operation = 'GREATER_THAN'
                    gt.inputs[1].default_value = 0.5
                    nt.links.new(sep.outputs["Red"], gt.inputs[0])
                    m = nt.nodes.new("ShaderNodeMath")
                    m.operation = 'MULTIPLY_ADD'
                    m.use_clamp = False
                    m.inputs[1].default_value = -4.0 * SKIN
                    m.inputs[2].default_value = 4.0 * SKIN
                    nt.links.new(gt.outputs[0], m.inputs[0])
                    nt.links.new(m.outputs[0], aov.inputs["Value"])
            # the areolas: skin, sub-colour 1
            att = nt.nodes.get("Areola_Attr")
            if att is not None:
                gt = nt.nodes.new("ShaderNodeMath")
                gt.operation = 'GREATER_THAN'
                gt.inputs[1].default_value = 0.5
                nt.links.new(att.outputs["Fac"], gt.inputs[0])
                m = nt.nodes.new("ShaderNodeMath")
                m.operation = 'ADD'
                m.inputs[1].default_value = float(ch * 4 + sub)
                nt.links.new(gt.outputs[0], m.inputs[0])
                nt.links.new(m.outputs[0], aov.inputs["Value"])
            # hair strands: (length from the root, fraction of the strand, 1)
            dye = next((n for n in nt.nodes if n.type == 'GROUP' and n.node_tree
                        and n.node_tree.name == "Hair_Dye"), None)
            if dye is not None and "Shade" in dye.inputs and dye.inputs["Shade"].links:
                hv = _aov_node(nt, AOV_HAIR)
                comb = nt.nodes.new("ShaderNodeCombineXYZ")
                nt.links.new(dye.inputs["Shade"].links[0].from_socket, comb.inputs[0])
                if dye.inputs["Intercept"].links:
                    nt.links.new(dye.inputs["Intercept"].links[0].from_socket, comb.inputs[1])
                comb.inputs[2].default_value = 1.0
                nt.links.new(comb.outputs[0], hv.inputs["Color"])


def visibility(key):
    """The item (object index 1) and what can hide it (2), all visible."""
    show, hold = S.setup_visibility(key)
    for ob in bpy.data.objects:
        ob.is_holdout = False
        ob.pass_index = 1 if ob in show else 2 if ob in hold else 0
    mark_materials(show)
    return show, hold


def _find(p, stem):
    """A pass by its name, whatever the channel letters are."""
    for k in p:
        if k.split(".")[0] == stem:
            return k
    return None


def summarise(p, cam_rot):
    """One rendered frame's passes -> the 128 x 128 summary (float32 arrays)."""
    idx = np.rint(p["Object Index.X"]).astype(np.int8)
    L, H = idx == 1, idx == 2
    col = sum(np.stack([p[f"{n}.{c}"] for c in "RGB"], -1)
              for n in ("Diffuse Color", "Transmission Color"))
    gls = np.stack([p[f"Glossy Color.{c}"] for c in "RGB"], -1)
    emi = np.stack([p[f"Emission.{c}"] for c in "RGB"], -1)
    nw = np.stack([p[f"Normal.{c}"] for c in "XYZ"], -1)
    ncam = nw @ cam_rot                            # world -> camera (x right, y up, z to the viewer)
    z = p["Depth.Z"] - Z0
    k = RES // OUT
    kc = _find(p, AOV_CHANNEL)
    code = np.rint(p[kc]).astype(np.int16) if kc else np.zeros(L.shape, np.int16)
    hair = np.zeros(L.shape + (3,))
    for letters in ("RGB", "XYZ"):
        ks = [f"{AOV_HAIR}.{c}" for c in letters]
        if all(k_ in p for k_ in ks):
            hair = np.stack([p[k_] for k_ in ks], -1)
            break

    def blocks(a):
        if k == 2:
            # (four strided adds: much faster than a sum over two reshaped axes)
            return a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]
        return a.reshape(OUT, k, OUT, k, *a.shape[2:]).sum((1, 3))

    cl, ch = blocks(L.astype(np.float32)), blocks(H.astype(np.float32))
    nl, nh = np.maximum(cl, 1), np.maximum(ch, 1)
    Lf = L[..., None].astype(np.float32)
    # the channel code of a block: the commonest among its item pixels
    counts = np.stack([blocks((L & (code == c)).astype(np.float32)) for c in range(12)], -1)
    chn = np.where(cl > 0, counts.argmax(-1), 255).astype(np.float32)
    return dict(cl=cl, ch=ch,
                col=blocks(col * Lf) / nl[..., None],
                gls=blocks(gls * Lf) / nl[..., None],
                emi=blocks(emi * Lf) / nl[..., None],
                nrm=blocks(ncam * Lf) / nl[..., None],
                zl=blocks(np.where(L, z, 0)) / nl,
                zh=blocks(np.where(H, z, 0)) / nh,
                chn=chn,
                hair=blocks(hair * Lf) / nl[..., None])


# ================================================================== frozen, tiled frames
# A render is mostly Blender re-evaluating what is animated (the cloth caches,
# the subdivision under them, the hair strands grown from their rig) and Cycles
# rebuilding its trees: for a heavy item that is a second a view, whatever the
# view. So for those, each frame is frozen - every object in the picture copied
# as it stands into a plain mesh (or plain curves) - and the copies are laid
# out in a grid, one cell a view, each turned to show the camera that view, in
# front of one fixed camera: one render for all the views of a frame, the
# copies sharing their meshes. Each cell is then cut to the box the item covers
# in that view, which is all the per-view render ever drew.
GAP = 16           # pixels between the cells: what may stick out of a frame before it bleeds
# the cells in one row (the close-ups): a close frame is the head and shoulders,
# and the rest of her would reach down into the cell under it
ONE_ROW = False


class Snapshot:
    """Plain copies of objects as they are evaluated now; the originals out of
    the render until restore()."""

    def __init__(self, obs):
        dg = bpy.context.evaluated_depsgraph_get()
        coll = bpy.data.collections.get("_Snap") or bpy.data.collections.new("_Snap")
        if coll.name not in bpy.context.scene.collection.children:
            bpy.context.scene.collection.children.link(coll)
        self.copies, self.hidden = [], []
        for ob in obs:
            if ob.hide_render or ob.type not in ('MESH', 'CURVES'):
                continue
            ev = ob.evaluated_get(dg)
            if ob.type == 'MESH':
                data = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
            else:
                data = ev.data.copy()
            cp = bpy.data.objects.new("_snap_" + ob.name, data)
            cp.matrix_world = ev.matrix_world.copy()
            for i, sl in enumerate(ob.material_slots):
                if i < len(cp.material_slots):
                    cp.material_slots[i].link = sl.link
                    cp.material_slots[i].material = sl.material
            cp.pass_index = ob.pass_index
            for a in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                      "visible_volume_scatter", "visible_shadow"):
                setattr(cp, a, getattr(ob, a))
            coll.objects.link(cp)
            cp.hide_render = True                    # only the grid's copies of it are drawn
            self.copies.append(cp)
            ob.hide_render = True
            self.hidden.append(ob)

    def restore(self):
        for ob in self.hidden:
            ob.hide_render = False
        for cp in self.copies:
            data = cp.data
            bpy.data.objects.remove(cp, do_unlink=True)
            if data.users == 0:
                (bpy.data.meshes if isinstance(data, bpy.types.Mesh) else bpy.data.hair_curves).remove(data)


class Tiled:
    """The grid: one cell per view, a fixed camera, the copies turned in each."""

    def __init__(self, sc, views):
        self.sc, self.views = sc, views
        self.cols = len(views) if ONE_ROW else 6
        self.rows = (len(views) + self.cols - 1) // self.cols
        self.cell = RES + GAP
        unit = S.FRAME_WORLD / RES
        self.pivot = Vector((0.0, -0.1347, S.PIVOT_Z))
        cd = bpy.data.cameras.get("TileCam") or bpy.data.cameras.new("TileCam")
        cd.type = 'ORTHO'
        cd.clip_start, cd.clip_end = 0.01, 20.0
        self.cam = bpy.data.objects.get("TileCam") or bpy.data.objects.new("TileCam", cd)
        if self.cam.name not in sc.collection.objects:
            sc.collection.objects.link(self.cam)
        self.coll = bpy.data.collections.get("_Tiles") or bpy.data.collections.new("_Tiles")
        if self.coll.name not in sc.collection.children:
            sc.collection.children.link(self.coll)
        gw, gh = self.cols * self.cell, self.rows * self.cell
        cd.ortho_scale = gw * unit
        self.size = (gw, gh)
        # looking along +Y from -Y like the rig's side/s camera: screen right +X, up +Z
        self.cam.matrix_world = Matrix.Translation(self.pivot + Vector((0.0, -Z0, 0.0))) @ \
            Matrix.Rotation(math.radians(90), 4, 'X')
        self.cam_rot = np.array(self.cam.matrix_world.to_3x3())
        self.place = {}
        for i, (elev, d) in enumerate(views):
            r, c = divmod(i, self.cols)
            cx, cy = c * self.cell + self.cell / 2, r * self.cell + self.cell / 2
            off = Vector(((cx - gw / 2) * unit, 0.0, (gh / 2 - cy) * unit))
            e = math.radians(S.ELEVATIONS[elev])
            a = -math.radians(S.DIRECTIONS[d])
            Rv = (Matrix.Rotation(a, 4, 'Z') @ Matrix.Rotation(-e, 4, 'X')).inverted()
            M = Matrix.Translation(self.pivot + off) @ Rv @ Matrix.Translation(-self.pivot)
            self.place[(elev, d)] = (M, int(round(cx - RES / 2)), int(round(cy - RES / 2)))
        self.objs = []

    def begin(self):
        r = self.sc.render
        self.saved = (r.resolution_x, r.resolution_y, r.use_border, self.sc.camera)
        r.resolution_x, r.resolution_y = self.size
        r.use_border = False
        self.sc.camera = self.cam

    def end(self):
        r = self.sc.render
        r.resolution_x, r.resolution_y, r.use_border, self.sc.camera = self.saved

    def build(self, sources):
        for src in sources:
            for M, _, _ in self.place.values():
                ob = bpy.data.objects.new(src.name + "_t", src.data)
                ob.matrix_world = M @ src.matrix_world
                for i, sl in enumerate(src.material_slots):
                    if i < len(ob.material_slots):
                        ob.material_slots[i].link = sl.link
                        ob.material_slots[i].material = sl.material
                ob.pass_index = src.pass_index
                for a in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                          "visible_volume_scatter", "visible_shadow"):
                    setattr(ob, a, getattr(src, a))
                self.coll.objects.link(ob)
                self.objs.append(ob)

    def clear(self):
        if self.objs:
            bpy.data.batch_remove(self.objs)
        self.objs = []

    def cut(self, p, view, border):
        """One view's cell of the rendered passes, RES x RES, only inside the
        item's box (border, Blender's fractions, bottom-up) as the per-view
        render would have drawn it."""
        _, x0, y0 = self.place[view]
        bx0, bx1, by0, by1 = border
        X0, X1 = int(bx0 * RES), int(math.ceil(bx1 * RES))
        Y0, Y1 = int((1 - by1) * RES), int(math.ceil((1 - by0) * RES))
        m = np.zeros((RES, RES), bool)
        m[Y0:Y1, X0:X1] = True
        out = {}
        for k, a in p.items():
            c = a[y0:y0 + RES, x0:x0 + RES]
            out[k] = np.where(m if c.ndim == 2 else m[..., None], c, 0)
        return out


def heavy(show, hold):
    """Whether an item is worth the tiled render: hair strands in the picture,
    or cloth (and the subdivision on it)."""
    for ob in list(show) + list(hold):
        if ob.type == 'CURVES':
            return True
        if any(m.type in ('MESH_CACHE', 'SUBSURF') for m in getattr(ob, "modifiers", [])):
            return True
    return False


def render_state_tiled(sc, rig, show, hold, state, views, tmp, tiled):
    """render_state, a frame at a time in one render (Tiled); a frame where
    the item reaches past its cell into the next is rendered view by view."""
    N = S.SA.STATE[state]["frames"]
    per_view = {v: [] for v in views}
    tiled.begin()
    for f in range(1, N + 1, FRAME_STEP):
        sc.frame_set(f)
        P = S.world_points(show)
        borders = {}
        bleed = False
        for v in views:
            place(rig, *v)
            borders[v], over = S.border_for(rig, P)
            bleed |= over > GAP - 2
        if bleed:
            tiled.end()
            one = render_frames(sc, rig, show, views, tmp, [f])
            tiled.begin()
            for v in views:
                per_view[v].append(one[v][0])
            continue
        snap = Snapshot(set(show) | set(hold))
        tiled.build(snap.copies)
        sc.render.filepath = tmp
        bpy.ops.render.render(write_still=True)
        tiled.clear()
        snap.restore()
        p = read_exr(tmp)
        for v in views:
            if borders[v] is None:
                per_view[v].append(None)
                continue
            s_ = summarise(tiled.cut(p, v, borders[v]), tiled.cam_rot)
            per_view[v].append({n: x.astype(np.float16) for n, x in s_.items()})
    tiled.end()
    return stack_views(per_view)



# ================================================================== packed frames
# Most of a render is Cycles starting one (about 0.09 s, whatever is in the
# picture) and its pixels (about 0.85 us each at one sample). A per-view
# render of a hat pays the start eighteen times a frame for a few thousand
# pixels each; a tiled one pays it once but renders the whole of every cell.
# Packed renders pay it once a frame for many items: each item's box in each
# view - all the per-view render ever drew - is packed tight into one picture,
# with the copies of the item and what can hide it turned for that view and
# placed so that box lands in its place. Every copy is masked to its own box
# (its materials see through it outside the box: PackMask, below), so the
# copies of a body standing beside a box do not show in it. The items of a
# batch share the frame's evaluation and its snapshot too.
PACK_W = 2048      # the packed picture's width (pixels); it grows taller as needed
PACK_GAP = 2       # pixels between boxes
PACK_MASK = "PackMask"


def pack_mask_group():
    """A node group whose Inside is 1 where the shading point is inside its
    object's box - the object's custom properties win_lo, win_hi (window
    coordinates, 0..1 bottom-up) - and everywhere for an object without
    win_on, so the original objects shade as ever."""
    g = bpy.data.node_groups.get(PACK_MASK)
    if g is not None:
        return g
    g = bpy.data.node_groups.new(PACK_MASK, "ShaderNodeTree")
    g.interface.new_socket("Inside", in_out="OUTPUT", socket_type="NodeSocketFloat")
    n, L = g.nodes, g.links
    out = n.new("NodeGroupOutput")
    tc = n.new("ShaderNodeTexCoord")
    sw = n.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Window"], sw.inputs[0])

    def attr(name):
        a = n.new("ShaderNodeAttribute")
        a.attribute_type = 'OBJECT'
        a.attribute_name = name
        return a

    lo, hi, on = attr("win_lo"), attr("win_hi"), attr("win_on")
    slo, shi = n.new("ShaderNodeSeparateXYZ"), n.new("ShaderNodeSeparateXYZ")
    L.new(lo.outputs["Vector"], slo.inputs[0])
    L.new(hi.outputs["Vector"], shi.inputs[0])

    def math(op, a, b):
        m = n.new("ShaderNodeMath")
        m.operation = op
        for i, x in enumerate((a, b)):
            if isinstance(x, float):
                m.inputs[i].default_value = x
            else:
                L.new(x, m.inputs[i])
        return m.outputs[0]

    inside = None
    for axis in (0, 1):
        ge = math('GREATER_THAN', sw.outputs[axis], slo.outputs[axis])
        lt = math('LESS_THAN', sw.outputs[axis], shi.outputs[axis])
        both = math('MULTIPLY', ge, lt)
        inside = both if inside is None else math('MULTIPLY', inside, both)
    # 1 - on * (1 - inside)
    off = math('SUBTRACT', 1.0, inside)
    cut = math('MULTIPLY', on.outputs["Fac"], off)
    L.new(math('SUBTRACT', 1.0, cut), out.inputs["Inside"])
    return g


def mask_materials(obs):
    """Every material of `obs` sees through outside its object's box (and
    writes nothing to the AOVs there). Temporary, like mark_materials."""
    grp = pack_mask_group()
    done = set()
    for ob in obs:
        for slot in getattr(ob, "material_slots", []):
            mat = slot.material
            if mat is None or mat.name in done or not mat.use_nodes or mat.get("_packmask"):
                continue
            done.add(mat.name)
            nt = mat.node_tree
            gn = nt.nodes.new("ShaderNodeGroup")
            gn.node_tree = grp
            inside = gn.outputs["Inside"]
            for node in list(nt.nodes):
                if node.type == 'OUTPUT_MATERIAL' and node.target in ('ALL', 'CYCLES'):
                    sock = node.inputs["Surface"]
                    if not sock.links:
                        continue
                    src = sock.links[0].from_socket
                    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
                    mix = nt.nodes.new("ShaderNodeMixShader")
                    nt.links.new(inside, mix.inputs[0])
                    nt.links.new(tr.outputs[0], mix.inputs[1])
                    nt.links.new(src, mix.inputs[2])
                    nt.links.new(mix.outputs[0], sock)
                elif node.type == 'OUTPUT_AOV':
                    for name in ("Value", "Color"):
                        sock = node.inputs[name]
                        if name == "Value":
                            m = nt.nodes.new("ShaderNodeMath")
                            m.operation = 'MULTIPLY'
                            if sock.links:
                                nt.links.new(sock.links[0].from_socket, m.inputs[0])
                            else:
                                m.inputs[0].default_value = sock.default_value
                            nt.links.new(inside, m.inputs[1])
                            nt.links.new(m.outputs[0], sock)
                        else:
                            m = nt.nodes.new("ShaderNodeVectorMath")
                            m.operation = 'SCALE'
                            if sock.links:
                                nt.links.new(sock.links[0].from_socket, m.inputs[0])
                            else:
                                m.inputs[0].default_value = tuple(sock.default_value)[:3]
                            nt.links.new(inside, m.inputs["Scale"])
                            nt.links.new(m.outputs[0], sock)
            mat["_packmask"] = 1


def pack_rects(sizes, width):
    """Shelf-pack (w, h) boxes into a picture `width` wide: their top-left
    corners and the height used."""
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i][1])
    at = [None] * len(sizes)
    x = y = shelf = 0
    for i in order:
        w, h = sizes[i]
        if x + w > width:
            x, y, shelf = 0, y + shelf + PACK_GAP, 0
        at[i] = (x, y)
        x += w + PACK_GAP
        shelf = max(shelf, h)
    return at, y + shelf


def box_px(border):
    """A view's box (Blender's border fractions, bottom-up) as pixel rows and
    columns of the frame, widened to whole 2 x 2 summary blocks."""
    bx0, bx1, by0, by1 = border
    X0, X1 = int(bx0 * RES), int(math.ceil(bx1 * RES))
    Y0, Y1 = int((1 - by1) * RES), int(math.ceil((1 - by0) * RES))
    X0, Y0 = X0 - X0 % 2, Y0 - Y0 % 2
    X1, Y1 = min(RES, X1 + X1 % 2), min(RES, Y1 + Y1 % 2)
    return X0, X1, Y0, Y1


class Packed:
    """The packed picture's camera: fixed, looking along +Y like the rig's side/s camera."""

    def __init__(self, sc):
        self.sc = sc
        self.unit = S.FRAME_WORLD / RES
        self.pivot = Vector((0.0, -0.1347, S.PIVOT_Z))
        cd = bpy.data.cameras.get("PackCam") or bpy.data.cameras.new("PackCam")
        cd.type = 'ORTHO'
        cd.clip_start, cd.clip_end = 0.01, 20.0
        cd.sensor_fit = 'HORIZONTAL'
        self.cd = cd
        self.cam = bpy.data.objects.get("PackCam") or bpy.data.objects.new("PackCam", cd)
        if self.cam.name not in sc.collection.objects:
            sc.collection.objects.link(self.cam)
        self.cam.matrix_world = Matrix.Translation(self.pivot + Vector((0.0, -Z0, 0.0))) @ \
            Matrix.Rotation(math.radians(90), 4, 'X')
        self.cam_rot = np.array(self.cam.matrix_world.to_3x3())
        self.coll = bpy.data.collections.get("_Packed") or bpy.data.collections.new("_Packed")
        if self.coll.name not in sc.collection.children:
            sc.collection.children.link(self.coll)
        self.objs = []
        self.turn = {}
        for elev in S.ELEVATIONS:
            for d in S.DIRECTIONS:
                e = math.radians(S.ELEVATIONS[elev])
                a = -math.radians(S.DIRECTIONS[d])
                self.turn[(elev, d)] = (Matrix.Rotation(a, 4, 'Z') @ Matrix.Rotation(-e, 4, 'X')).inverted()

    def place(self, view, fx, fy, W, H):
        """The transform that shows view's frame with its top-left corner at (fx, fy) of the picture."""
        cx, cy = fx + RES / 2, fy + RES / 2
        off = Vector(((cx - W / 2) * self.unit, 0.0, (H / 2 - cy) * self.unit))
        return Matrix.Translation(self.pivot + off) @ self.turn[view] @ Matrix.Translation(-self.pivot)

    def copy(self, src, M, index, lo, hi):
        ob = bpy.data.objects.new(src.name + "_p", src.data)
        ob.matrix_world = M @ src.matrix_world
        for i, sl in enumerate(src.material_slots):
            if i < len(ob.material_slots):
                ob.material_slots[i].link = sl.link
                ob.material_slots[i].material = sl.material
        ob.pass_index = index
        for a in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                  "visible_volume_scatter", "visible_shadow"):
            setattr(ob, a, getattr(src, a))
        ob["win_lo"] = lo
        ob["win_hi"] = hi
        ob["win_on"] = 1.0
        self.coll.objects.link(ob)
        self.objs.append(ob)

    def clear(self):
        if self.objs:
            bpy.data.batch_remove(self.objs)
        self.objs = []


def packed_visibility(keys):
    """Each item's (show, hold), all of them visible at once - the item's
    objects and its holdouts, as visibility() would have for each alone."""
    sets = {}
    for key in keys:
        show, hold = S.setup_visibility(key)
        sets[key] = (set(show), set(hold))
    needed = set()
    for show, hold in sets.values():
        needed |= show | hold
    for ob in bpy.data.objects:
        if ob.type in {'MESH', 'CURVES', 'CURVE', 'SURFACE', 'META', 'FONT', 'VOLUME'}:
            on = ob in needed
            ob.hide_render = not on
            ob.is_holdout = False
            ob.pass_index = 0
            ob.hide_viewport = False if ob.name.startswith("HairRig_") else not on
    for show, _hold in sets.values():
        mark_materials(show)
    mask_materials(needed)
    return sets


def collections_of(key):
    """The collections an item's render switches on: its own and its holdouts'
    (a hair style and colour, a makeup look)."""
    out = set(S.ITEMS[key].get("collections", []))
    for h in S.holdout_items(key):
        out |= set(S.ITEMS[h].get("collections", []))
    return frozenset(out)


def covers_of(key):
    """The masks the body's skin is cut with while the item renders (its
    garments' Cover_<object>, masculine_model_cover.py): one body is evaluated
    for a packed render, so items share one only with those cut alike."""
    body = bpy.data.objects.get(S.BODY)
    if body is None:
        return frozenset()
    return frozenset(m.name for m in body.modifiers
                     if m.name in {f"Cover_{n}" for n in S.ITEMS[key]["objects"]})


def packable(key):
    """Whether an item can share a packed render: not a hair style or a
    makeup look itself (their collections drive their own shading) - those
    only stand in front of it. Items share a render with those whose
    collections are the same (collections_of)."""
    return not S.ITEMS[key].get("collections")


def render_state_packed(sc, rig, sets, state, todo, tmp, packed):
    """Every frame of one state, from the views each item still needs
    (todo: key -> views), the items' boxes packed into one render a frame:
    {key: {view: arrays}} as render_state's."""
    N = S.SA.STATE[state]["frames"]
    per = {k: {v: [] for v in vs} for k, vs in todo.items()}
    r = sc.render
    saved = (r.resolution_x, r.resolution_y, r.use_border, sc.camera)
    r.use_border = False
    sc.camera = packed.cam
    union = set()
    for k in todo:
        union |= sets[k][0] | sets[k][1]
    for f in range(1, N + 1, FRAME_STEP):
        sc.frame_set(f)
        pts = {}
        boxes = []                                  # (key, view, X0, X1, Y0, Y1)
        for k, vs in todo.items():
            show = sets[k][0]
            for ob in show:
                if ob.name not in pts:
                    pts[ob.name] = S.world_points([ob])
            P = np.vstack([pts[ob.name] for ob in show]) if show else np.zeros((0, 3))
            for v in vs:
                place(rig, *v)
                border, _ = S.border_for(rig, P)
                if border is None:
                    continue
                boxes.append((k, v) + box_px(border))
        if not boxes:
            for k, vs in todo.items():
                for v in vs:
                    per[k][v].append(None)
            continue
        sizes = [(b[3] - b[2], b[5] - b[4]) for b in boxes]
        # about square: every pixel of the picture costs, filled or not
        area = sum(w * (h + PACK_GAP) for w, h in sizes)
        W = max(max(w for w, _ in sizes), int(math.sqrt(area) * 1.05))
        W += W % 2
        at, H = pack_rects(sizes, W)
        H += H % 2
        W = max(W, H)
        snap = Snapshot(union)
        copies = {cp.name[len("_snap_"):]: cp for cp in snap.copies}
        for (k, v, X0, X1, Y0, Y1), (ax, ay) in zip(boxes, at):
            w, h = X1 - X0, Y1 - Y0
            M = packed.place(v, ax - X0, ay - Y0, W, H)
            lo = (ax / W, 1.0 - (ay + h) / H, 0.0)
            hi = ((ax + w) / W, 1.0 - ay / H, 0.0)
            show, hold = sets[k]
            for ob in show:
                if ob.name in copies:
                    packed.copy(copies[ob.name], M, 1, lo, hi)
            for ob in hold - show:
                if ob.name in copies:
                    packed.copy(copies[ob.name], M, 2, lo, hi)
        r.resolution_x, r.resolution_y = W, H
        packed.cd.ortho_scale = W * packed.unit
        r.filepath = tmp
        bpy.ops.render.render(write_still=True)
        packed.clear()
        snap.restore()
        p = read_exr(tmp)
        got = {}
        for (k, v, X0, X1, Y0, Y1), (ax, ay) in zip(boxes, at):
            w, h = X1 - X0, Y1 - Y0
            crop = {n: a[ay:ay + h, ax:ax + w] for n, a in p.items()}
            s_ = summarise(crop, packed.cam_rot)
            full = {n: x.copy() for n, x in summarise_empty().items()}     # (its arrays are shared)
            for n, a in s_.items():
                full[n][Y0 // 2:Y1 // 2, X0 // 2:X1 // 2] = a
            got[(k, v)] = {n: x.astype(np.float16) for n, x in full.items()}
        for k, vs in todo.items():
            for v in vs:
                per[k][v].append(got.get((k, v)))
    r.resolution_x, r.resolution_y, r.use_border, sc.camera = saved
    return {k: stack_views(pv) for k, pv in per.items()}


def place(rig, elev, direction):
    """Turn the camera rig to a view - its lights out of the render, which the
    passes need none of. (rig.view switches the side and top lights over on
    every call: a visibility change, and a visibility change has Blender
    rebuild the render's whole scene, frozen data or not.)"""
    for lo in rig.lights + rig.top_lights:
        if not lo.hide_render:
            lo.hide_render = True
    e = math.radians(S.ELEVATIONS[elev])
    a = -math.radians(S.DIRECTIONS[direction])
    rig.root.matrix_world = (Matrix.Translation(rig.pivot) @
                             Matrix.Rotation(a, 4, 'Z') @ Matrix.Rotation(-e, 4, 'X'))


def render_frames(sc, rig, show, views, tmp, frames):
    """Per view, the summaries of the given frames, rendered view by view."""
    per_view = {v: [] for v in views}
    for f in frames:
        sc.frame_set(f)
        P = S.world_points(show)
        for elev, direction in views:
            place(rig, elev, direction)
            border, _ = S.border_for(rig, P)
            if border is None:
                per_view[(elev, direction)].append(None)
                continue
            r = sc.render
            r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = border
            r.filepath = tmp
            bpy.ops.render.render(write_still=True)
            cam_rot = np.array(rig.cam.matrix_world.to_3x3())
            s = summarise(read_exr(tmp), cam_rot)
            per_view[(elev, direction)].append({n: v.astype(np.float16) for n, v in s.items()})
    return per_view


def render_state(sc, rig, show, state, views, tmp):
    """Every frame of one state from every view in views: per view, a
    dict of arrays with a leading frame axis. Each frame is evaluated once
    (armature, cloth, hair) and rendered from all the views."""
    N = S.SA.STATE[state]["frames"]
    return stack_views(render_frames(sc, rig, show, views, tmp, range(1, N + 1, FRAME_STEP)))


def stack_views(per_view):
    # stacked as they are (float16, what save() stores), each view's frames let
    # go as soon as they are stacked: a 60-frame state of a heavy garment
    # otherwise briefly holds three copies of itself
    out = {}
    blank = {n: np.zeros_like(v, dtype=np.float16) for n, v in summarise_empty().items()}
    for view in list(per_view):
        frames = per_view.pop(view)
        out[view] = {n: np.stack([(s if s is not None else blank)[n] for s in frames]) for n in blank}
    return out


def summarise_empty():
    z = np.zeros((OUT, OUT), np.float32)
    z3 = np.zeros((OUT, OUT, 3), np.float32)
    return dict(cl=z, ch=z, col=z3, gls=z3, emi=z3, nrm=z3, zl=z, zh=z, chn=z + 255, hair=z3)


def save(path, arrays):
    """Crop to the box anything (item or holdout) covers in any frame, and pack small."""
    any_ = (arrays["cl"] + arrays["ch"]).sum(0) > 0
    ys, xs = np.nonzero(any_)
    if len(ys):
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    else:
        y0 = y1 = x0 = x1 = 0
    crop = {n: v[:, y0:y1, x0:x1] for n, v in arrays.items()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path + ".tmp.npz", box=np.array([y0, x0, OUT], np.int32),
        cl=crop["cl"].astype(np.uint8), ch=crop["ch"].astype(np.uint8),
        col=crop["col"].astype(np.float16), gls=crop["gls"].astype(np.float16),
        emi=crop["emi"].astype(np.float16),
        nrm=crop["nrm"].astype(np.float16),
        zl=crop["zl"].astype(np.float16), zh=crop["zh"].astype(np.float16),
        chn=crop["chn"].astype(np.uint8), hair=crop["hair"].astype(np.float16))
    os.replace(path + ".tmp.npz", path)


def holdout_items():
    """{item: [the outfit's items that can stand in front of it]} (see masculine_model_sprites)."""
    return {key: S.holdout_items(key) for key in S.ITEMS}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    cache = os.path.abspath(argv[0])
    os.makedirs(cache, exist_ok=True)
    opts = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    closeup = "closeup" in opts or "closeup" in argv
    global FRAME_STEP, ONE_ROW
    FRAME_STEP = max(1, int(opts.get("step", 1)))
    ONE_ROW = closeup
    if closeup:
        import masculine_model_conversation as C
        S.HOLDOUT.update(C.CLOSEUP_HOLDOUT)
    with open(os.path.join(cache, "holdouts.json"), "w") as fh:
        json.dump(holdout_items(), fh, indent=1)
    items = opts["items"].split(",") if "items" in opts else None
    keys = [k for k in S.ITEMS if items is None or k in items or k.split("/")[1] in items
            or k.split("/")[0] in items]
    states = opts["states"].split(",") if "states" in opts else [s[0] for s in S.SA.STATES]
    views = S.parse_views(opts["views"]) if "views" in opts else S.all_views()
    if closeup:
        # the cutscene close-ups (masculine_model_conversation.py): the
        # conversation clips, from their one view, in the close framing, of
        # every item that can show in it (some cut against more of the outfit:
        # C.CLOSEUP_HOLDOUT, above)
        S.FRAME_WORLD = C.CLOSEUP["frame"] / S.SA.METRES_PER_UNIT
        S.PIVOT_Z = C.CLOSEUP["pivot"] / S.SA.METRES_PER_UNIT
        if "states" not in opts:
            states = [c[0] for c in S.SA.CLIPS]
        if "views" not in opts:
            views = list(C.CLOSEUP["views"])
        keys = [k for k in keys if k in C.closeup_items(S.ITEMS)]
        # what masculine_model_pixel_art.py needs to know of them
        # (asked for other states or views - the wardrobe's close-up of the
        # sprites' "rest", from all round - it says those, so they are drawn)
        clips = {c[0]: c[1] for c in S.SA.CLIPS}
        if "states" in opts:
            clips = {st: clips[st] if st in clips else S.SA.STATE[st]["frames"] for st in states}
        clips = {st: (n + FRAME_STEP - 1) // FRAME_STEP for st, n in clips.items()}
        with open(os.path.join(cache, "framing.json"), "w") as fh:
            json.dump({"frameWorldSize": C.CLOSEUP["frame"], "pivotHeight": C.CLOSEUP["pivot"],
                       "views": [list(v) for v in views], "clips": clips}, fh, indent=1)
    sc = bpy.context.scene
    setup(sc, int(opts.get("threads", 2)))
    rig = S.Rig(sc)
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    # each render's passes go through a file: in memory where there is a RAM disk
    tmp_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else cache
    tmp = os.path.join(tmp_dir, f"_render_{os.getpid()}.exr")
    # a render killed for memory leaves its file behind, and on the RAM disk it
    # holds memory (~150 MB) until it is deleted: clear those of dead processes
    for f in os.listdir(tmp_dir):
        pid = f[len("_render_"):-len(".exr")]
        if f.startswith("_render_") and f.endswith(".exr") and pid.isdigit() and not os.path.exists(f"/proc/{pid}"):
            try:
                os.remove(os.path.join(tmp_dir, f))
            except OSError:
                pass
    os.makedirs(cache, exist_ok=True)
    tiled = None
    if "packed" in argv and (not closeup or "views" in opts):
        # (the close-ups pack too when asked for several views: the wardrobe's, from all round)
        # the items that can share a render, all at once, state by state
        packs = {}
        for k in keys:
            if packable(k):
                packs.setdefault((collections_of(k), covers_of(k)), []).append(k)
        keys = [k for k in keys if not packable(k)]
        for batch in packs.values():
            sc.cycles.transparent_max_bounces = 64      # (through the masked copies beside a box)
            sets = packed_visibility(batch)
            packed = Packed(sc)
            for state in states:
                todo = {}
                for key in batch:
                    if not closeup and not S.SA.ST.renders(key, state):
                        continue
                    vs = [v for v in views
                          if not os.path.exists(os.path.join(cache, key, f"{state}_{v[0]}_{v[1]}.npz"))]
                    if vs:
                        todo[key] = vs
                if not todo:
                    continue
                S.set_state(state)
                t0 = time.time()
                done = render_state_packed(sc, rig, sets, state, todo, tmp, packed)
                for key, per_view in done.items():
                    for (elev, direction), arrays in per_view.items():
                        save(os.path.join(cache, key, f"{state}_{elev}_{direction}.npz"), arrays)
                log(f"{len(todo)} items {state}: {sum(len(v) for v in todo.values())} views in "
                    f"{time.time() - t0:.0f} s (packed: {', '.join(todo)})")
            sc.cycles.transparent_max_bounces = 16
    for key in keys:
        show, hold = visibility(key)
        fast = heavy(show, hold) and "per_view" not in argv
        for state in states:
            if not closeup and not S.SA.ST.renders(key, state):
                continue
            todo = [v for v in views
                    if not os.path.exists(os.path.join(cache, key, f"{state}_{v[0]}_{v[1]}.npz"))]
            if not todo:
                continue
            S.set_state(state)
            t0 = time.time()
            if fast:
                if tiled is None or tiled.views != todo:
                    tiled = Tiled(sc, todo)
                done = render_state_tiled(sc, rig, show, hold, state, todo, tmp, tiled)
            else:
                done = render_state(sc, rig, show, state, todo, tmp)
            for (elev, direction), arrays in done.items():
                save(os.path.join(cache, key, f"{state}_{elev}_{direction}.npz"), arrays)
            log(f"{key} {state}: {len(todo)} views in {time.time() - t0:.0f} s" + (" (tiled)" if fast else ""))
    if os.path.exists(tmp):
        os.remove(tmp)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
