"""
Close-up previews of animation states - a contact sheet, or a side-by-side
video of two versions of the same states (the A/B of a re-authored state and
the one it replaced, which the working file keeps as Sprite_<State>_v1).

Run inside Blender on the working file (tools/run_in_blender.sh):

  tools/run_in_blender.sh generic_feminine_model.blend ab_preview /tmp/ab.log \
      /tmp/axe.png states=axe_attack step=2 views=side:e,side:se
  tools/run_in_blender.sh generic_feminine_model.blend ab_preview /tmp/ab.log \
      /tmp/axe_ab.mp4 states=axe_attack,axe_walk versions=v1,new views=side:se,side:e

  OUT.png | OUT.mp4 | OUT.gif   a contact sheet (a row per state, view and
                      version, a column per frame) or a video (a cell per
                      view and version, the states one after another, each
                      played `loops` times)
  states=a,b          the states (feminine_model_states.py names)
  versions=new,v1     which actions: new is Sprite_<State>, v1 Sprite_<State>_v1
                      (default new)
  frames=1,5,9 | step=2   the sheet's frames (1-based; default every frame / 8)
  views=side:se,...   elevation:direction pairs (default side:se,side:e)
  zoom=1.7            metres across the frame (the game's frame is 2.4)
  aim=0.95            metres above the feet the frame is centred on
  show=Obj1,Obj2      more objects to show; the state's own weapon is always shown
  hair=Pixie          the hair style shown (hair= for none)
  res=240             pixels a cell
  samples=6           Cycles samples
  loops=2             (video) times each state plays
"""

import os
import sys
import shutil
import subprocess
import importlib
import bpy
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("MODEL_DIR", os.path.dirname(HERE))
PREFIX = os.environ.get("PREFIX", "feminine_model")
sys.path.insert(0, MODEL)
S = importlib.import_module(f"{PREFIX}_sprites")
ST = importlib.import_module(f"{PREFIX}_states")
SA = S.SA
BASE = {S.BODY, "Body_Caps", "Briefs", "Bralette", "AnkleBoots"}
STANCE_OBJECTS = {"sword": ["Sword", "RoundShield"], "blade": ["Sword"], "axe": ["BattleAxe"],
                  "bow": ["Longbow", "BowString", "Arrow"], "crossbow": ["Crossbow", "Bolt"], "staff": ["CrystalStaff"],
                  "wand": ["Wand"], "mace": ["Mace"], "dagger": ["Dagger"], "free": [],
                  "all": ["Sword"]}


def action_name(state, version):
    base = f"Sprite_{state.capitalize()}"
    return base if version == "new" else f"{base}_{version}"


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    out = os.path.abspath(argv[0])
    o = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    states = o["states"].split(",")
    versions = o.get("versions", "new").split(",")
    views = [tuple(v.split(":")) for v in o.get("views", "side:se,side:e").split(",")]
    res = int(o.get("res", 240))
    zoom = float(o.get("zoom", 1.7)) / SA.METRES_PER_UNIT
    aim = float(o.get("aim", 0.95)) / SA.METRES_PER_UNIT
    video = out.lower().endswith((".mp4", ".gif"))
    sc = bpy.context.scene
    S.render_setup(sc, int(o.get("samples", 6)), 4)
    sc.render.use_border = False
    sc.render.film_transparent = False
    sc.render.resolution_x = sc.render.resolution_y = res
    rig = S.Rig(sc)
    rig.cam.data.ortho_scale = zoom
    rig.pivot = rig.pivot.copy()
    rig.pivot.z = aim
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.7
    extra = set(x for x in o.get("show", "").split(",") if x)
    hair = o.get("hair", "Pixie")
    vl = bpy.context.view_layer
    for grp in ("Hairstyles", "HairColors"):
        lc = S.lc_find(vl.layer_collection, grp)
        if lc:
            for ch in lc.children:
                if ch.name.startswith(("Hair_", "HairColor_")):
                    ch.exclude = not (hair and (ch.name.endswith(hair) or ch.name == "HairColor_01_Brown"
                                                 or ch.name.split("_", 2)[-1] == hair))
    for lc_name in ("CarryLeft_A_RoundShield", "CarryRight_A_Sword", "CarryRight_C_BattleAxe",
                    "CarryLeft_C_Longbow", "CarryRight_D_Crossbow", "CarryRight_F_Wand", "CarryRight_G_Mace",
                    "CarryRight_H_Dagger"):
        lc = S.lc_find(vl.layer_collection, lc_name)
        if lc:
            lc.exclude = False

    def show_for(state):
        show = BASE | extra | set(STANCE_OBJECTS[ST.STATE[state]["stance"]])
        for ob in bpy.data.objects:
            if ob.type in {'MESH', 'CURVES'}:
                on = ob.name in show or bool(hair and ob.name in (f"Hair_{hair}", f"HairBase_{hair}",
                                                                  f"HairCap_{hair}"))
                ob.hide_render = not on
                ob.hide_viewport = not on and not ob.name.startswith("HairRig_")
                ob.is_holdout = False

    arm = bpy.data.objects[SA.ARM_NAME]
    ad = arm.animation_data
    for t in ad.nla_tracks:
        t.mute = True
    tmp = f"{os.path.splitext(out)[0]}_{os.getpid()}_cell.png"

    def cell(state, version, view, f):
        act = bpy.data.actions.get(action_name(state, version))
        if act is None:
            im = Image.new("RGB", (res, res), (60, 40, 40))
            ImageDraw.Draw(im).text((3, 3), f"{state} {version}: none", fill=(255, 255, 255))
            return im
        ad.action = act
        sc.frame_set(f)
        rig.view(*view)
        sc.render.filepath = tmp
        bpy.ops.render.render(write_still=True)
        im = Image.open(tmp).convert("RGB")
        ImageDraw.Draw(im).text((3, 3), f"{state} [{version}] {view[0]}_{view[1]} {f}", fill=(255, 255, 255))
        return im

    if not video:
        rows = []
        for st in states:
            show_for(st)
            N = ST.frames(st)
            if "frames" in o:
                fl = [int(x) for x in o["frames"].split(",")]
            else:
                step = int(o.get("step", max(1, N // 8)))
                fl = list(range(1, N + 1, step))
            for v in views:
                for ver in versions:
                    rows.append([cell(st, ver, v, f) for f in fl])
        cols = max(len(r) for r in rows)
        W = Image.new("RGB", (cols * res, len(rows) * res), (40, 40, 40))
        for j, r in enumerate(rows):
            for i, im in enumerate(r):
                W.paste(im, (i * res, j * res))
        W.save(out)
    else:
        fdir = f"{os.path.splitext(out)[0]}_{os.getpid()}_frames"
        os.makedirs(fdir, exist_ok=True)
        k = 0
        loops = int(o.get("loops", 2))
        for st in states:
            show_for(st)
            N = ST.frames(st)
            cache = {}
            for f in range(1, N + 1):
                cells = [[cell(st, ver, v, f) for ver in versions] for v in views]
                W = Image.new("RGB", (len(versions) * res, len(views) * res), (40, 40, 40))
                for j, row in enumerate(cells):
                    for i, im in enumerate(row):
                        W.paste(im, (i * res, j * res))
                cache[f] = W
            for _ in range(loops):
                for f in range(1, N + 1):
                    cache[f].save(os.path.join(fdir, f"{k:05d}.png"))
                    k += 1
        if out.lower().endswith(".gif"):
            ims = [Image.open(os.path.join(fdir, f"{i:05d}.png")) for i in range(k)]
            ims[0].save(out, save_all=True, append_images=ims[1:], duration=1000 // ST.FPS, loop=0)
        else:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(ST.FPS),
                            "-i", os.path.join(fdir, "%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "20", out], check=True)
        shutil.rmtree(fdir, ignore_errors=True)
    if os.path.exists(tmp):
        os.remove(tmp)
    print("preview", out)
