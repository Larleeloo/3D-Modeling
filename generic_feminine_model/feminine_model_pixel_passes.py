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
depth), which is all feminine_model_pixel_art.py needs to draw the 128- and
64-pixel sprites - and lets that step be rerun without rendering again.

Nothing is lit (the colour passes are the materials' own colours), so a render
is one sample with no bounces. The holdouts are ordinary visible objects here,
marked by their object index: pixel art needs to know not just that something
hides the item but whether it is in front of it or behind it, to know where an
outline belongs.

Usage:
  blender -b generic_feminine_model.blend --factory-startup \\
      --python feminine_model_pixel_passes.py -- CACHE_DIR [items=body,sword] \\
      [states=walk] [views=side:s,middle:e] [threads=2] [closeup]

With closeup it renders the cutscene close-ups instead (the conversation clips
of feminine_model_conversation.py, close framed, from their one view, of every
item a close-up can show) - into a cache of their own.

CACHE_DIR/<slot>/<item>/<state>_<elevation>_<direction>.npz, one per sheet;
existing files are skipped, so an interrupted run resumes. CACHE_DIR/holdouts.json
says which items (of the outfit) can stand in front of each item.
"""

import bpy
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feminine_model_sprites as S              # noqa: E402
from exr_passes import read_exr                  # noqa: E402

RES = 256          # rendered
OUT = 128          # summary (2 x 2 rendered pixels each)
Z0 = 5.0           # the camera is 5 units from the pivot: depths are stored as z - Z0

# Colour channels, for recolouring the pixel art (feminine_model_pixel_art.py):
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


def render_state(sc, rig, show, state, views, tmp):
    """Every frame of one state from every view in views: per view, a
    dict of arrays with a leading frame axis. Each frame is evaluated once
    (armature, cloth, hair) and rendered from all the views."""
    N = S.SA.STATE[state]["frames"]
    per_view = {v: [] for v in views}
    for f in range(1, N + 1):
        sc.frame_set(f)
        P = S.world_points(show)
        for elev, direction in views:
            rig.view(elev, direction)
            for lo in rig.lights + rig.top_lights:
                lo.hide_render = True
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
    """{item: [the outfit's items that can stand in front of it]} (see feminine_model_sprites)."""
    return {key: S.holdout_items(key) for key in S.ITEMS}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    cache = os.path.abspath(argv[0])
    os.makedirs(cache, exist_ok=True)
    opts = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    closeup = "closeup" in opts or "closeup" in argv
    if closeup:
        import feminine_model_conversation as C
        S.HOLDOUT.update(C.CLOSEUP_HOLDOUT)
    with open(os.path.join(cache, "holdouts.json"), "w") as fh:
        json.dump(holdout_items(), fh, indent=1)
    items = opts["items"].split(",") if "items" in opts else None
    keys = [k for k in S.ITEMS if items is None or k in items or k.split("/")[1] in items
            or k.split("/")[0] in items]
    states = opts["states"].split(",") if "states" in opts else [s[0] for s in S.SA.STATES]
    views = S.parse_views(opts["views"]) if "views" in opts else S.all_views()
    if closeup:
        # the cutscene close-ups (feminine_model_conversation.py): the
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
        # what feminine_model_pixel_art.py needs to know of them
        with open(os.path.join(cache, "framing.json"), "w") as fh:
            json.dump({"frameWorldSize": C.CLOSEUP["frame"], "pivotHeight": C.CLOSEUP["pivot"],
                       "views": [list(v) for v in C.CLOSEUP["views"]],
                       "clips": {c[0]: c[1] for c in S.SA.CLIPS}}, fh, indent=1)
    sc = bpy.context.scene
    setup(sc, int(opts.get("threads", 2)))
    rig = S.Rig(sc)
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    tmp = os.path.join(cache, f"_render_{os.getpid()}.exr")
    os.makedirs(cache, exist_ok=True)
    for key in keys:
        show, hold = visibility(key)
        for state in states:
            todo = [v for v in views
                    if not os.path.exists(os.path.join(cache, key, f"{state}_{v[0]}_{v[1]}.npz"))]
            if not todo:
                continue
            S.set_state(state)
            t0 = time.time()
            for (elev, direction), arrays in render_state(sc, rig, show, state, todo, tmp).items():
                save(os.path.join(cache, key, f"{state}_{elev}_{direction}.npz"), arrays)
            log(f"{key} {state}: {len(todo)} views in {time.time() - t0:.0f} s")
    if os.path.exists(tmp):
        os.remove(tmp)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
