"""Render feedback screenshots of the character build.

Run with Blender (normally via tools/blender_runner.py):

    blender --background --factory-startup --python blender/render_feedback.py -- [options]

Options (after the "--"):
    --blend PATH     .blend to render (default: output/tiefling_rogue.blend)
    --out DIR        screenshot folder (default: output/screenshots)
    --engine NAME    eevee (default) | workbench (fast, solid colours) | cycles
    --quick          half resolution, fewer samples
    --only LIST      comma separated subset of: turnaround,face,details,props,
                     silhouette,clay,body,skin,scale,sheet

Produces individual PNGs plus contact sheets; 00_feedback_sheet.png lays the
views out like the reference character sheet and is the one to upload for
review (upload the individual images for close inspection).
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from charlib import config, feedback as FB, head, proportions, scene_setup  # noqa: E402
from charlib.util import collection, log  # noqa: E402

TURNAROUND = [  # file, label, azimuth (0 = front, +90 = camera on her left side)
    ("turn_01_front", "FRONT", 0), ("turn_02_left34", "LEFT 3/4", 45),
    ("turn_03_side_left", "SIDE (LEFT)", 90), ("turn_04_back", "BACK", 180),
    ("turn_05_side_right", "SIDE (RIGHT)", 270), ("turn_06_right34", "RIGHT 3/4", 315),
]
BODY = [("BODY FRONT", 0, 0), ("BODY LEFT 3/4", 45, 0), ("BODY SIDE", 90, 0), ("BODY BACK", 180, 0)]
TORSO = [("TORSO FRONT", 0, 4), ("TORSO LEFT 3/4", 40, 4), ("TORSO SIDE", 90, 0)]
SKIN = [  # label, azimuth, elevation, region (clothing and hair hidden)
    ("FACE", 0, 0, "face"), ("FACE 3/4", 35, 4, "face"), ("EYE MAKE-UP", 15, 5, "eye"), ("LIPS", 12, 0, "lips"),
    ("STOMACH", 0, 0, "stomach"), ("STOMACH 3/4", 30, 0, "stomach"), ("BACK", 180, 0, "back"),
]
SKIN_MAPS = [("Skin_BaseColor", "BASE COLOUR MAP"), ("Skin_Normal", "NORMAL MAP"), ("Skin_Roughness", "ROUGHNESS MAP")]
FACE = [("FACE FRONT", 0, 0), ("FACE LEFT 3/4", 40, 4), ("FACE PROFILE", 90, 0),
        ("FACE RIGHT 3/4", 320, 4), ("FACE HIGH", 20, 30)]
DETAILS = [  # label, objects, azimuth, elevation
    ("TOP DETAIL", ["Top", "Top_Lacing", "Top_LaceBow"], 0, 8),
    ("BELT DETAIL", ["Belt_Buckle", "Belt_Tongue"], 0, 4),
    ("SKIRT DETAIL", ["Skirt", "Shorts"], 65, 5),
    ("BRACER DETAIL", ["Bracer.L"], 55, 10),
    ("ARM BAND DETAIL", ["ArmBand.L"], 70, 10),
    ("BOOT DETAIL", ["Boot.L", "BootCuff.L", "BootSole.L", "BootLaces.L"], 25, 10),
    ("TAIL DETAIL", ["Tail"], 110, 5),
    ("HORN DETAIL", ["Horn.L", "Ear.L"], 75, 10),
    ("HAIR BACK", ["HairBase", "HairCap"], 180, 10),
    ("HAND DETAIL", ["Bracer.L"], 35, 5),
]


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blend", default=config.DEFAULT_BLEND)
    ap.add_argument("--out", default=config.SCREENSHOT_DIR)
    ap.add_argument("--engine", default="eevee", choices=["eevee", "workbench", "cycles"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="")
    return ap.parse_args(argv)


class Shooter:
    def __init__(self, args):
        self.args = args
        self.scene = bpy.context.scene
        self.out = os.path.abspath(args.out)
        os.makedirs(self.out, exist_ok=True)
        self.res_scale = 0.5 if args.quick else 1.0
        self.engine = args.engine
        self.manifest = []
        cam_data = bpy.data.cameras.new("FeedbackCam")
        self.cam = bpy.data.objects.new("FeedbackCam", cam_data)
        self.scene.collection.objects.link(self.cam)
        self.scene.camera = self.cam
        self.rig = bpy.data.objects.new("FeedbackLightRig", None)
        self.scene.collection.objects.link(self.rig)
        lights_col = collection("FeedbackLights")
        # replace scene lights with a camera-following rig
        for o in list(bpy.data.objects):
            if o.type == "LIGHT":
                bpy.data.objects.remove(o)
        self.lights = scene_setup.studio_lights(lights_col, center=(0, 0, 0), scale=1.0)
        for li in self.lights:
            li.parent = self.rig
        scene_setup.setup_world()
        self.char_objs = [o for o in bpy.data.collections[config.CHARACTER_NAME].all_objects if o.type == "MESH"]
        self._configure_engine()

    # -- engine ---------------------------------------------------------------
    def _configure_engine(self):
        sc = self.scene
        scene_setup.configure_hair_render(sc)
        sc.render.film_transparent = False
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGB"
        sc.view_settings.view_transform = "Standard"  # true palette colours
        sc.view_settings.look = "None"
        if self.engine == "eevee":
            scene_setup.set_engine(sc, "EEVEE")
            ee = sc.eevee
            if hasattr(ee, "taa_render_samples"):
                ee.taa_render_samples = 16 if self.args.quick else 48
            for attr, val in (("use_gtao", True), ("use_shadows", True), ("use_raytracing", False)):
                if hasattr(ee, attr):
                    try:
                        setattr(ee, attr, val)
                    except (AttributeError, TypeError):
                        pass
        elif self.engine == "cycles":
            scene_setup.set_engine(sc, "CYCLES")
            sc.cycles.samples = 32 if self.args.quick else 96
            sc.cycles.use_denoising = True
            try:
                sc.cycles.device = "GPU"
            except TypeError:
                pass
        else:
            self._workbench(material=True)

    def _workbench(self, material=True, flat=False, color=(0.8, 0.8, 0.8), cavity=True):
        sc = self.scene
        scene_setup.set_engine(sc, "WORKBENCH")
        sc.view_settings.view_transform = "Standard"
        sh = sc.display.shading
        sh.light = "FLAT" if flat else "STUDIO"
        sh.color_type = "MATERIAL" if material else "SINGLE"
        sh.single_color = color
        sh.show_cavity = cavity and not flat
        if sh.show_cavity:
            sh.cavity_type = "BOTH"
        sh.show_object_outline = False
        sh.show_shadows = False
        sh.show_specular_highlight = not flat
        sc.display.render_aa = "8"

    # -- visibility ---------------------------------------------------------------
    def show(self, character=True, props=False, reference=False):
        vis = {config.CHARACTER_NAME: character, "Props": props, "Reference": reference}
        for name, on in vis.items():
            col = bpy.data.collections.get(name)
            if col is None:
                continue
            col.hide_render = not on
            self._exclude(name, not on)
        sim = bpy.data.collections.get("SimHelpers")
        if sim:
            sim.hide_render = True

    def _exclude(self, name, exclude):
        def walk(lc):
            if lc.collection.name == name:
                return lc
            for ch in lc.children:
                r = walk(ch)
                if r:
                    return r
            return None
        lc = walk(bpy.context.view_layer.layer_collection)
        if lc:
            lc.exclude = exclude

    # -- rendering ------------------------------------------------------------------
    def render(self, name, label, objs, azimuth, elevation=0.0, res=(600, 1200), ortho=True, lens=70.0,
               margin=1.08, pts=None):
        sc = self.scene
        rx, ry = int(res[0] * self.res_scale), int(res[1] * self.res_scale)
        sc.render.resolution_x, sc.render.resolution_y = rx, ry
        sc.render.resolution_percentage = 100
        if pts is None:
            pts = FB.world_bbox(objs)
        center = FB.fit_camera(self.cam, pts, azimuth, elevation, rx / ry, margin=margin, ortho=ortho, lens=lens)
        self.rig.location = center
        self.rig.rotation_euler = (0.0, 0.0, math.radians(azimuth))
        path = os.path.join(self.out, name + ".png")
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        self.manifest.append({"file": name + ".png", "label": label, "azimuth": azimuth,
                              "elevation": elevation, "ortho": ortho})
        log(f"render: {name}")
        return path

    def character_pts(self):
        return FB.world_bbox([o for o in self.char_objs if not o.hide_render])


def run(args):
    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(args.blend))
    only = set(s.strip() for s in args.only.split(",") if s.strip())

    def want(k):
        return not only or k in only

    sh = Shooter(args)
    sheets = {}

    # turnaround ---------------------------------------------------------------------
    sh.show(character=True)
    pts = sh.character_pts()
    if want("turnaround") or want("sheet"):
        paths = [sh.render(fname, lab, None, az, 0.0, res=(600, 1200), pts=pts, margin=1.05)
                 for fname, lab, az in TURNAROUND]
        sheets["turnaround"] = (paths, [t[1] for t in TURNAROUND])

    # face -----------------------------------------------------------------------------
    if want("face") or want("sheet"):
        hp = _head_pts(with_ears=True)
        paths = [sh.render(f"face_{i + 1:02d}", lab, None, az, el, res=(700, 700), ortho=False, lens=85,
                           pts=hp, margin=1.08) for i, (lab, az, el) in enumerate(FACE)]
        sheets["face"] = (paths, [f[0] for f in FACE])

    # details -------------------------------------------------------------------------
    if want("details") or want("sheet"):
        paths, labels = [], []
        for i, (lab, names, az, el) in enumerate(DETAILS):
            objs = [bpy.data.objects[n] for n in names if n in bpy.data.objects]
            if not objs:
                continue
            p = FB.world_bbox(objs)
            if lab == "HAND DETAIL":  # frame the fingers as well as the glove
                b = FB.world_bbox([bpy.data.objects["Body"]])
                p = np.concatenate([p[p[:, 2] < 0.93], b[(b[:, 0] > 0.26) & (b[:, 2] < 0.93)]])
            paths.append(sh.render(f"detail_{i + 1:02d}_{lab.split()[0].lower()}", lab, objs, az, el,
                                   res=(600, 700), ortho=False, lens=60, pts=p, margin=1.15))
            labels.append(lab)
        sheets["details"] = (paths, labels)

    # props ------------------------------------------------------------------------------
    if (want("props") or want("sheet")) and bpy.data.collections.get("Props"):
        sh.show(character=False, props=True)
        props = [o for o in bpy.data.collections["Props"].all_objects if o.type == "MESH" and not o.hide_render]
        if props:
            pp = FB.world_bbox(props)
            paths = [sh.render("props_01_overview", "GEAR & PROPS", props, 0, 35, res=(1600, 800), ortho=False,
                               lens=50, pts=pp, margin=1.05),
                     sh.render("props_02_top", "PROPS TOP", props, 0, 80, res=(1600, 800), ortho=True, pts=pp),
                     sh.render("props_03_backpack", "BACKPACK", None, 30, 15, res=(800, 800), ortho=False, lens=60,
                               pts=FB.world_bbox([o for o in props if o.name.startswith("Backpack")]), margin=1.1)]
            sheets["props"] = (paths, ["GEAR & PROPS", "PROPS TOP", "BACKPACK"])
        sh.show(character=True)

    # silhouettes ----------------------------------------------------------------------------
    if want("silhouette") or want("sheet"):
        world = bpy.context.scene.world
        old = tuple(world.color)
        world.color = (1, 1, 1)
        sh._workbench(material=False, flat=True, color=(0.015, 0.015, 0.015))
        paths = [sh.render(f"silhouette_{i + 1:02d}", lab, None, az, 0.0, res=(400, 800), pts=pts)
                 for i, (lab, az) in enumerate([("FRONT", 0), ("LEFT 3/4", 45), ("SIDE", 90), ("BACK", 180),
                                                 ("RIGHT 3/4", 315)])]
        sheets["silhouette"] = (paths, ["FRONT", "LEFT 3/4", "SIDE", "BACK", "RIGHT 3/4"])
        world.color = old
        sh._configure_engine()

    # clay --------------------------------------------------------------------------------------
    if want("clay") or want("sheet"):
        world = bpy.context.scene.world
        old = tuple(world.color)
        world.color = (0.30, 0.30, 0.30)
        sh._workbench(material=False, color=(0.78, 0.76, 0.74))
        paths = [sh.render(f"clay_{i + 1:02d}", lab, None, az, 0.0, res=(500, 1000), pts=pts)
                 for i, (lab, az) in enumerate([("CLAY FRONT", 0), ("CLAY LEFT 3/4", 45), ("CLAY SIDE", 90),
                                                 ("CLAY BACK", 180)])]
        hp_paths = [sh.render("clay_face_front", "CLAY FACE", None, 0, 0, res=(600, 600), ortho=False, lens=85,
                              pts=_head_pts(), margin=1.1),
                    sh.render("clay_face_34", "CLAY FACE 3/4", None, 40, 4, res=(600, 600), ortho=False, lens=85,
                              pts=_head_pts(), margin=1.1)]
        sheets["clay"] = (paths + hp_paths, ["CLAY FRONT", "CLAY LEFT 3/4", "CLAY SIDE", "CLAY BACK",
                                             "CLAY FACE", "CLAY FACE 3/4"])
        world.color = old
        sh._configure_engine()

    # bare body (clothing and hair hidden) ---------------------------------------------------------
    if want("body") or want("sheet"):
        for name in ("Clothing", "Hair"):
            sh._exclude(name, True)
        body = bpy.data.objects.get("Body")
        co = np.array([v.co for v in body.data.vertices]) if body else pts
        full = [sh.render(f"body_{i + 1:02d}", lab, None, az, el, res=(500, 1000), pts=pts)
                for i, (lab, az, el) in enumerate(BODY)]
        z0, z1 = co[:, 2].min(), co[:, 2].max()
        tp = co[(co[:, 2] > z0 + 0.45 * (z1 - z0)) & (co[:, 2] < z0 + 0.87 * (z1 - z0)) & (np.abs(co[:, 0]) < 0.24)]
        close = [sh.render(f"body_{len(BODY) + i + 1:02d}", lab, None, az, el, res=(700, 800), ortho=False,
                           lens=70, pts=tp, margin=1.04) for i, (lab, az, el) in enumerate(TORSO)]
        sheets["body"] = (full + close, [b[0] for b in BODY] + [t[0] for t in TORSO])
        for name in ("Clothing", "Hair"):
            sh._exclude(name, False)

    # skin close-ups (baked skin textures) and the texture maps ------------------------------------
    if (want("skin") or want("sheet")) and bpy.data.objects.get("Body"):
        for name in ("Clothing", "Hair"):
            sh._exclude(name, True)
        co = np.array([v.co for v in bpy.data.objects["Body"].data.vertices])
        paths = [sh.render(f"skin_{i + 1:02d}", lab, None, az, el, res=(600, 600), ortho=False, lens=85,
                           pts=_skin_pts(region, co), margin=1.06) for i, (lab, az, el, region) in enumerate(SKIN)]
        labels = [s[0] for s in SKIN]
        for name, lab in SKIN_MAPS:
            im = bpy.data.images.get(name)
            if im is None:
                continue
            w, h = im.size
            px = np.empty(w * h * 4, np.float32)
            im.pixels.foreach_get(px)
            step = max(1, w // 1024)
            thumb = px.reshape(h, w, 4)[::-step, ::step].copy()   # top-down
            path = os.path.join(sh.out, f"skin_map_{name.split('_')[1].lower()}.png")
            FB.save_image(thumb, path)
            paths.append(path)
            labels.append(lab)
        sheets["skin"] = (paths, labels)
        for name in ("Clothing", "Hair"):
            sh._exclude(name, False)

    # scale reference ----------------------------------------------------------------------------
    if (want("scale") or want("sheet")) and bpy.data.collections.get("Reference"):
        sh.show(character=True, reference=True)
        ref = [o for o in bpy.data.collections["Reference"].all_objects if o.type == "MESH"]
        sp = np.concatenate([pts, FB.world_bbox(ref)])
        world = bpy.context.scene.world
        old = tuple(world.color)
        world.color = (1, 1, 1)
        sh._workbench(material=True, flat=False)
        paths = [sh.render("scale_reference", "SCALE REFERENCE (1.83 M)", None, 0, 0.0, res=(900, 900), pts=sp)]
        sheets["scale"] = (paths, ["SCALE REFERENCE 1.83 M"])
        world.color = old
        sh._configure_engine()
        sh.show(character=True)

    # contact sheets ------------------------------------------------------------------------------
    write_sheets(sh, sheets)
    with open(os.path.join(sh.out, "manifest.json"), "w") as fh:
        json.dump({"blend": os.path.relpath(os.path.abspath(args.blend), config.REPO_ROOT).replace(os.sep, "/"),
                   "engine": args.engine,
                   "blender": bpy.app.version_string, "images": sh.manifest,
                   "seconds": round(time.time() - t0, 1)}, fh, indent=2)
    log(f"feedback renders written to {sh.out} in {time.time() - t0:.0f} s")


def _final(p):
    """Modelling-space points -> the finished character (torso lift, leg stretch)."""
    p = np.atleast_2d(np.asarray(p, dtype=np.float64))
    return proportions.warp_points(proportions.lift_points(p, config.TORSO_LIFT), config.LEG_STRETCH, config.Z_CROWN)


def _skin_pts(region, co):
    """Body vertices framing a skin close-up."""
    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    if region == "face":
        return _head_pts()
    if region == "eye":
        eye = bpy.data.objects.get("Eye.L")
        c = FB.world_bbox([eye]).mean(0) if eye else _final([(0.0325, -0.06, head.EYE_Z)])[0]
        return co[np.linalg.norm(co - c, axis=1) < 0.024]
    if region == "lips":
        m = _final([(0.0, -0.07, head.MOUTH_Z)])[0]
        return co[(np.hypot(x - m[0], z - m[2]) < 0.026) & (y < m[1] + 0.04)]
    if region == "stomach":
        z0, z1 = _final([(0, 0, 0.93), (0, 0, 1.25)])[:, 2]
        return co[(np.abs(x) < 0.15) & (z > z0) & (z < z1) & (y < 0.02)]
    z0, z1 = _final([(0, 0, 0.95), (0, 0, 1.44)])[:, 2]    # back
    return co[(np.abs(x) < 0.2) & (z > z0) & (z < z1) & (y > -0.02)]


def _head_pts(with_ears=False):
    """Points framing the head (face, plus ears and horn bases if requested)."""
    hp = FB.world_bbox([bpy.data.objects["Body"]])
    hp = hp[(hp[:, 2] > 1.47) & (hp[:, 1] < 0.12)]
    if with_ears:
        extra = FB.world_bbox([bpy.data.objects[n] for n in ("Horn.L", "Horn.R", "Ear.L", "Ear.R")
                               if n in bpy.data.objects])
        if extra is not None:
            hp = np.concatenate([hp, extra[extra[:, 2] < 1.72]])
    return hp


def write_sheets(sh, sheets):
    out = sh.out

    def load(paths):
        return [FB.load_image(p) for p in paths]

    rows = []
    if "turnaround" in sheets:
        p, lab = sheets["turnaround"]
        rows.append(FB.row(load(p), lab, 820))
    if "face" in sheets and "details" in sheets:
        fp, fl = sheets["face"]
        dp, dl = sheets["details"]
        rows.append(FB.row(load(fp), fl, 300))
        rows.append(FB.row(load(dp), dl, 300, label_scale=2))
    bottom_imgs, bottom_labels = [], []
    if "props" in sheets:
        bottom_imgs.append(FB.load_image(sheets["props"][0][0]))
        bottom_labels.append("GEAR & PROPS")
    pal = [FB.hex_to_srgb(h) for h in config.PALETTE_HEX.values()]
    names = [k.replace("leather_", "").replace("_", " ") for k in config.PALETTE_HEX]
    bottom_imgs.append(FB.swatch_strip(pal, names, size=60))
    bottom_labels.append("PALETTE")
    if "silhouette" in sheets:
        sil = load(sheets["silhouette"][0])
        bottom_imgs.append(FB.row(sil, [""] * len(sil), 500, gap=0, bg=(1, 1, 1)))
        bottom_labels.append("SILHOUETTE")
    if "scale" in sheets:
        bottom_imgs.append(FB.load_image(sheets["scale"][0][0]))
        bottom_labels.append("SCALE REFERENCE")
    rows.append(FB.row(bottom_imgs, bottom_labels, 460))
    title = f"{config.CHARACTER_NAME} - FEEDBACK SHEET ({sh.engine.upper()})"
    FB.save_image(FB.stack(rows, title=title), os.path.join(out, "00_feedback_sheet.png"))
    if "clay" in sheets:
        p, lab = sheets["clay"]
        FB.save_image(FB.stack([FB.row(load(p), lab, 520)], title="CLAY / FORM CHECK"),
                      os.path.join(out, "01_clay_sheet.png"))
    if "details" in sheets:
        p, lab = sheets["details"]
        imgs = load(p)
        half = (len(imgs) + 1) // 2
        FB.save_image(FB.stack([FB.row(imgs[:half], lab[:half], 520), FB.row(imgs[half:], lab[half:], 520)],
                               title="DETAILS"), os.path.join(out, "02_details_sheet.png"))
    if "face" in sheets:
        p, lab = sheets["face"]
        FB.save_image(FB.stack([FB.row(load(p), lab, 520)], title="FACE"), os.path.join(out, "03_face_sheet.png"))
        write_reference_compare(sh, p)
    if "body" in sheets:
        p, lab = sheets["body"]
        imgs = load(p)
        n = len(BODY)
        FB.save_image(FB.stack([FB.row(imgs[:n], lab[:n], 640), FB.row(imgs[n:], lab[n:], 520)],
                               title="BODY (NO CLOTHING / HAIR)"), os.path.join(out, "05_body_sheet.png"))
    if "skin" in sheets:
        p, lab = sheets["skin"]
        imgs = load(p)
        FB.save_image(FB.stack([FB.row(imgs[:4], lab[:4], 520), FB.row(imgs[4:], lab[4:], 520)],
                               title="SKIN (BAKED TEXTURES)"), os.path.join(out, "06_skin_sheet.png"))
    log("contact sheets written")


# Head crops of the reference character sheet as fractions of its size
# (x0, y0, x1, y1), paired with the face render that uses the same view.
REFERENCE_CROPS = [
    ("FRONT", (0.023, 0.008, 0.130, 0.125), 0),     # front view head   <-> face_01 (front)
    ("3/4", (0.423, 0.475, 0.508, 0.626), 1),       # 6th expression    <-> face_02 (left 3/4)
    ("PROFILE", (0.305, 0.008, 0.396, 0.125), 2),   # side (left) head  <-> face_03 (profile)
    ("SMILE 3/4", (0.000, 0.475, 0.085, 0.626), 4),  # 1st expression    <-> face_05 (high)
]


def find_reference():
    folder = os.path.join(config.REPO_ROOT, "reference")
    for name in ("character_sheet.png", "character_sheet.jpg", "character_sheet.jpeg", "character_sheet.webp"):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return None


def write_reference_compare(sh, face_paths):
    """04_face_vs_reference.png: reference head crops next to the matching renders.

    Only written when the character sheet is saved as reference/character_sheet.*
    """
    ref_path = find_reference()
    if ref_path is None:
        return
    sheet = FB.load_image(ref_path)
    h, w = sheet.shape[:2]
    rows = []
    for label, (x0, y0, x1, y1), idx in REFERENCE_CROPS:
        if idx >= len(face_paths):
            continue
        crop = sheet[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        rows.append(FB.row([crop, FB.load_image(face_paths[idx])], [f"REF {label}", "MODEL"], 420))
    if rows:
        half = (len(rows) + 1) // 2
        grid = [np.concatenate([a, b], axis=1) if b is not None else a
                for a, b in zip(rows[:half], rows[half:] + [None] * (2 * half - len(rows)))]
        FB.save_image(FB.stack(grid, title="FACE VS REFERENCE"), os.path.join(sh.out, "04_face_vs_reference.png"))


if __name__ == "__main__":
    run(parse_args())
