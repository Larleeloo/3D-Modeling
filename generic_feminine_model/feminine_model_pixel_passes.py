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
is two samples with no bounces. The holdouts are ordinary visible objects here,
marked by their object index: pixel art needs to know not just that something
hides the item but whether it is in front of it or behind it, to know where an
outline belongs.

Usage:
  blender -b generic_feminine_model.blend --factory-startup \\
      --python feminine_model_pixel_passes.py -- CACHE_DIR [items=body,sword] \\
      [states=walk] [views=side:s,middle:e] [threads=2]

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


def log(*a):
    print("[pixel]", *a, flush=True)


def setup(sc, threads):
    S.RES = RES                                    # the sprites module projects borders with it
    S.render_setup(sc, 2, threads)
    r = sc.render
    im = r.image_settings
    im.media_type = 'MULTI_LAYER_IMAGE'
    im.exr_codec = 'NONE'
    im.color_depth = '32'
    c = sc.cycles
    c.samples = 2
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


def visibility(key):
    """The item (object index 1) and what can hide it (2), all visible."""
    show, hold = S.setup_visibility(key)
    for ob in bpy.data.objects:
        ob.is_holdout = False
        ob.pass_index = 1 if ob in show else 2 if ob in hold else 0
    return show, hold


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

    def blocks(a):
        return a.reshape(OUT, k, OUT, k, *a.shape[2:]).sum((1, 3))

    cl, ch = blocks(L.astype(np.float32)), blocks(H.astype(np.float32))
    nl, nh = np.maximum(cl, 1), np.maximum(ch, 1)
    Lf = L[..., None].astype(np.float32)
    return dict(cl=cl, ch=ch,
                col=blocks(col * Lf) / nl[..., None],
                gls=blocks(gls * Lf) / nl[..., None],
                emi=blocks(emi * Lf) / nl[..., None],
                nrm=blocks(ncam * Lf) / nl[..., None],
                zl=blocks(np.where(L, z, 0)) / nl,
                zh=blocks(np.where(H, z, 0)) / nh)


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
    out = {}
    for view, frames in per_view.items():
        blank = {n: np.zeros_like(v) for n, v in summarise_empty().items()}
        out[view] = {n: np.stack([(s if s is not None else blank)[n] for s in frames]).astype(np.float32)
                     for n in blank}
    return out


def summarise_empty():
    z = np.zeros((OUT, OUT), np.float32)
    z3 = np.zeros((OUT, OUT, 3), np.float32)
    return dict(cl=z, ch=z, col=z3, gls=z3, emi=z3, nrm=z3, zl=z, zh=z)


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
        zl=crop["zl"].astype(np.float16), zh=crop["zh"].astype(np.float16))
    os.replace(path + ".tmp.npz", path)


def holdout_items():
    """{item: [the outfit's items that can stand in front of it]} (see feminine_model_sprites)."""
    return {key: [S.REFERENCE[s] for s in S.HOLDOUT[key.split("/")[0]]] for key in S.ITEMS}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    cache = os.path.abspath(argv[0])
    os.makedirs(cache, exist_ok=True)
    with open(os.path.join(cache, "holdouts.json"), "w") as fh:
        json.dump(holdout_items(), fh, indent=1)
    opts = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    items = opts["items"].split(",") if "items" in opts else None
    keys = [k for k in S.ITEMS if items is None or k in items or k.split("/")[1] in items
            or k.split("/")[0] in items]
    states = opts["states"].split(",") if "states" in opts else [s[0] for s in S.SA.STATES]
    views = S.parse_views(opts["views"]) if "views" in opts else S.all_views()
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
