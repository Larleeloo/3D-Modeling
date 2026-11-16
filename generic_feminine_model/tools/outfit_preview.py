"""
Close-up contact sheets of wearables, to look at their fit before anything
is rendered for the game: a row per item (its objects shown on the body in
briefs, bralette and boots, with a hair style), a column per view and state.

Run inside Blender on the working file (tools/run_in_blender.sh):

  tools/run_in_blender.sh generic_feminine_model.blend outfit_preview /tmp/op.log \
      /tmp/hats.png items=TopHat;Tricorn,Hood views=side:s,side:se,side:e,side:n \
      states=idle:1,walk:9 crop=0.36,0.10,0.64,0.34 res=900 hair=LongWaves

  items=A;B,C      one row per ';'-separated group of objects (comma-separated)
  views            elevation:direction pairs
  states           state:frame pairs (every view in every state)
  crop             the part of the frame shown (x0,y0,x1,y1 from the top left)
  res              the full frame's size (the crop is cut from it)
  hair             the hair style shown (none for none)
  hide             objects of the base outfit to leave off (e.g. AnkleBoots)
"""

import os
import sys
import importlib
import bpy
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("MODEL_DIR", os.path.dirname(HERE))
PREFIX = os.environ.get("PREFIX", "feminine_model")
sys.path.insert(0, MODEL)
S = importlib.import_module(f"{PREFIX}_sprites")
SA = S.SA
BASE = {S.BODY, "Body_Caps", "Briefs", "Bralette", "AnkleBoots", "Ears_Round", "Nose_Straight",
        "Eye_Hazel.L", "Eye_Hazel.R", "Brows_Soft", "Mouth_Full", "Teeth_Upper_Full", "Teeth_Lower_Full"}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    out = os.path.abspath(argv[0])
    o = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    groups = [g.split(",") for g in o["items"].split(";")]
    views = [tuple(v.split(":")) for v in o.get("views", "side:s,side:se,side:e,side:n").split(",")]
    states = [(s.split(":")[0], int(s.split(":")[1])) for s in o.get("states", "idle:1").split(",")]
    crop = [float(x) for x in o.get("crop", "0,0,1,1").split(",")]
    res = int(o.get("res", 600))
    hair = o.get("hair", "Pixie")
    hide = set(o.get("hide", "").split(","))
    sc = bpy.context.scene
    S.render_setup(sc, 6, 4)
    sc.render.film_transparent = False
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.use_border = True
    sc.render.use_crop_to_border = True
    sc.render.border_min_x, sc.render.border_max_x = crop[0], crop[2]
    sc.render.border_min_y, sc.render.border_max_y = 1 - crop[3], 1 - crop[1]
    rig = S.Rig(sc)
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.7
    vl = bpy.context.view_layer
    for grp in ("Hairstyles", "HairColors"):
        lc = S.lc_find(vl.layer_collection, grp)
        if lc:
            for ch in lc.children:
                if ch.name.startswith(("Hair_", "HairColor_")):
                    ch.exclude = not (hair != "none" and (ch.name.endswith(hair) or ch.name == "HairColor_01_Brown"))
    for grp in ("Eyes", "Mouths", "Noses", "Ears", "Eyebrows", "Wardrobe"):
        lc = S.lc_find(vl.layer_collection, grp)
        if lc is not None:
            lc.exclude = False
            for ch in lc.children:
                ch.exclude = False
    tmp = f"{os.path.splitext(out)[0]}_{os.getpid()}_cell.png"
    rows = []
    for g in groups:
        show = (BASE - hide) | set(g)
        for ob in bpy.data.objects:
            if ob.type in {'MESH', 'CURVES'}:
                on = ob.name in show or (hair != "none" and ob.name in (f"Hair_{hair}", f"HairBase_{hair}", f"HairCap_{hair}"))
                ob.hide_render = not on
                ob.hide_viewport = not on and not ob.name.startswith("HairRig_")
                ob.is_holdout = False
        row = []
        for st, f in states:
            S.set_state(st)
            sc.frame_set(f)
            for v in views:
                rig.view(*v)
                sc.render.filepath = tmp
                bpy.ops.render.render(write_still=True)
                im = Image.open(tmp).convert("RGB")
                ImageDraw.Draw(im).text((3, 3), f"{g[0]} {st}:{f} {v[0]}_{v[1]}", fill=(255, 255, 255))
                row.append(im)
        rows.append(row)
        print("row", g, flush=True)
    if os.path.exists(tmp):
        os.remove(tmp)
    cw = max(im.size[0] for r in rows for im in r)
    ch = max(im.size[1] for r in rows for im in r)
    cols = max(len(r) for r in rows)
    Wim = Image.new("RGB", (cols * cw, len(rows) * ch), (40, 40, 40))
    for j, r in enumerate(rows):
        for i, im in enumerate(r):
            Wim.paste(im, (i * cw, j * ch))
    Wim.save(out)
    print("preview", out, Wim.size)
