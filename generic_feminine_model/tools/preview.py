"""
Quick Cycles contact sheets of animation states, to look at the motion before
anything long is baked or rendered: the body in briefs, bralette and boots,
one hair style, and whatever else is named, from the sprite rig's views.

Run inside Blender on the working file (tools/run_in_blender.sh):

  tools/run_in_blender.sh generic_feminine_model.blend preview /tmp/pv.log \
      /tmp/axe.png states=axe_attack,axe_jump step=4 views=side:se,side:e show=BattleAxe

  OUT.png             the sheet (a row per state and view, a column per frame)
  states=a,b          the states (feminine_model_states.py names)
  frames=1,5,9        the frames (1-based) - or step=4 (every fourth; default N/8)
  views=side:se,...   elevation:direction pairs (default side:se,side:e,middle:s)
  show=Obj1,Obj2      more objects to show (the weapons: BattleAxe, Longbow,
                      BowString, Arrow, Crossbow, Bolt; a garment; ...)
  hair=Pixie          the hair style shown (default Pixie; hair= for none)
  res=200             pixels a cell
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
BASE = {S.BODY, "Body_Caps", "Briefs", "Bralette", "AnkleBoots"}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    out = os.path.abspath(argv[0])
    o = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    states = o["states"].split(",")
    views = [tuple(v.split(":")) for v in o.get("views", "side:se,side:e,middle:s").split(",")]
    res = int(o.get("res", 200))
    sc = bpy.context.scene
    S.render_setup(sc, 6, 4)
    sc.render.use_border = False
    sc.render.film_transparent = False
    sc.render.resolution_x = sc.render.resolution_y = res
    rig = S.Rig(sc)
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.7
    show = set(o.get("show", "").split(",")) | BASE
    hair = o.get("hair", "Pixie")
    for ob in bpy.data.objects:
        if ob.type in {'MESH', 'CURVES'}:
            on = ob.name in show or bool(hair and ob.name in (f"Hair_{hair}", f"HairBase_{hair}", f"HairCap_{hair}"))
            ob.hide_render = not on
            ob.hide_viewport = not on and not ob.name.startswith("HairRig_")
            ob.is_holdout = False
    vl = bpy.context.view_layer
    for grp in ("Hairstyles", "HairColors"):
        lc = S.lc_find(vl.layer_collection, grp)
        if lc:
            for ch in lc.children:
                if ch.name.startswith(("Hair_", "HairColor_")):
                    ch.exclude = not (hair and (ch.name.endswith(hair) or ch.name == "HairColor_01_Brown"
                                                 or ch.name.split("_", 2)[-1] == hair))
    tmp = f"{os.path.splitext(out)[0]}_{os.getpid()}_cell.png"
    rows = []
    for st in states:
        S.set_state(st)
        N = SA.STATE[st]["frames"]
        if "frames" in o:
            fl = [int(x) for x in o["frames"].split(",")]
        else:
            step = int(o.get("step", max(1, N // 8)))
            fl = list(range(1, N + 1, step))
        for v in views:
            row = []
            for f in fl:
                sc.frame_set(f)
                rig.view(*v)
                sc.render.filepath = tmp
                bpy.ops.render.render(write_still=True)
                im = Image.open(tmp).convert("RGB")
                ImageDraw.Draw(im).text((3, 3), f"{st} {v[0]}_{v[1]} {f}", fill=(255, 255, 255))
                row.append(im)
            rows.append(row)
    if os.path.exists(tmp):
        os.remove(tmp)
    cols = max(len(r) for r in rows)
    W = Image.new("RGB", (cols * res, len(rows) * res), (40, 40, 40))
    for j, r in enumerate(rows):
        for i, im in enumerate(r):
            W.paste(im, (i * res, j * res))
    W.save(out)
    print("preview", out, W.size)
