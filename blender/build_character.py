"""Build the tiefling rogue character and save it as a .blend file.

Run with Blender (normally via tools/blender_runner.py):

    blender --background --factory-startup --python blender/build_character.py -- [options]

Options (after the "--"):
    --out PATH      output .blend (default: output/tiefling_rogue.blend)
    --quick         lower resolution / shorter simulations for fast iteration
    --seed N        random seed for tatters, hair and props (default 7)
    --no-props      skip the gear & props set
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from charlib import (body, config, edits, garments, hair, head, horns_tail, materials,  # noqa: E402
                     proportions, props, reference, sculpt, scene_setup, skin_texture, util)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=config.DEFAULT_BLEND)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-props", action="store_true")
    return ap.parse_args(argv)


def make_proxy(body_obj, settings, col):
    """Low resolution collision body used by the cloth simulations."""
    proxy = util.duplicate_object(body_obj, "Body_CollisionProxy", col)
    util.voxel_remesh(proxy, settings.voxel_proxy)
    util.taubin_smooth(proxy.data, iterations=4)
    proxy.hide_render = True
    proxy.display_type = "WIRE"
    return proxy


def build(args):
    t0 = time.time()
    settings = config.BuildSettings.make(quick=args.quick, seed=args.seed, props=not args.no_props)
    util.log(f"Blender {bpy.app.version_string} | quick={settings.quick} seed={settings.seed}")
    util.reset_scene()
    mats = materials.build_materials()

    root = util.collection(config.CHARACTER_NAME)
    c_body = util.collection("Body", root)
    c_hair = util.collection("Hair", root)
    c_cloth = util.collection("Clothing", root)
    c_props = util.collection("Props")
    c_ref = util.collection("Reference")
    c_sim = util.collection("SimHelpers")
    c_pat = util.collection("ClothPatterns")
    util.exclude_collection(c_pat)

    # --- body ---------------------------------------------------------------
    body_obj, rig = body.build_body(settings, mats["skin"], c_body)
    sculpt.sculpt_body(body_obj, rig)
    sf, eye_centres = head.sculpt_face(body_obj)
    head.paint_skin(body_obj, eye_centres, config.PALETTE["skin"], config.EXTRA["lips"], (0.10, 0.03, 0.03, 1),
                    lip_material=mats["lips"], breasts=rig["breasts"], areola_material=mats["areola"])
    # hand edits made in Blender (blender/assets, see charlib/edits.py): the face
    # sculpt moves the painted skin with it; eyes and ears move as objects
    rest_co = util.get_co(body_obj.data)       # the skin textures are laid out on these
    eyes_rest = [np.array(c) for c in eye_centres]
    hand = edits.HandEdits(config.HAND_EDITS)
    if hand.names:
        moved = hand.apply_mesh(body_obj, "Body")
        sf.refresh()
        util.log(f"edits: {', '.join(hand.names)} ({moved} body vertices)")
    eye_centres = [np.array(c) + hand.offset(n) for c, n in zip(eye_centres, ("Eye.L", "Eye.R"))]
    head.build_eyes(eye_centres, (mats["eye"], mats["eye_iris"], mats["eye_pupil"]), c_body)
    for side in ("L", "R"):
        ear = head.build_ear(side, mats["skin"], c_body)
        util.fill_color_attribute(ear, "SkinColor", config.PALETTE["skin"])
        hand.apply_object(ear)
    head.build_eyebrows(sf, mats["brow"], c_body)
    head.build_eyelashes(eye_centres, mats["brow"], c_body)
    horns_tail.build_horns(mats["horn"], c_body)
    tail = horns_tail.build_tail(mats["skin"], c_body)
    util.fill_color_attribute(tail, "SkinColor", config.PALETTE["skin"])

    # --- baked skin textures (base colour, normal, roughness) -----------------
    parts_mat = materials.solid_view_variant(mats["skin"], "Skin_Parts", config.PALETTE["skin"])
    skin_texture.bake_skin(body_obj, rest_co, eyes_rest, rig["breasts"], [mats["skin"], mats["lips"], mats["areola"]],
                           [bpy.data.objects["Ear.L"], bpy.data.objects["Ear.R"], tail], parts_mat,
                           os.path.join(os.path.dirname(os.path.abspath(args.out)), "textures"), quick=settings.quick)

    # --- clothing (cloth simulated) -------------------------------------------
    proxy = make_proxy(body_obj, settings, c_sim)
    gb = garments.GarmentBuilder(body_obj, proxy, rig, mats, c_cloth, c_pat, settings, tail=tail)
    clothes = gb.build_all()

    # --- hair ------------------------------------------------------------------
    hair_bvh = util.bvh_from_objects([body_obj, clothes["Top"]])
    hair.build_hair(hair_bvh, body_obj, settings, mats, c_hair, ear_offset=hand.offset("Ear.L"))

    # --- proportions (legs), applied to everything that belongs to the character --
    warp = list(root.all_objects) + list(c_pat.all_objects) + list(c_sim.all_objects)
    proportions.lift_torso(warp, config.TORSO_LIFT)
    proportions.stretch_legs(warp, config.LEG_STRETCH, config.Z_CROWN)

    # --- gear & props ------------------------------------------------------------
    if settings.props:
        props.build_props(mats, c_props, c_pat, settings)

    # --- reference / scene -------------------------------------------------------
    reference.build_mannequin(mats["mannequin"], c_ref)
    util.exclude_collection(c_ref)
    for o in c_sim.objects:
        o.hide_set(True)
    scene_setup.setup_scene()

    # --- save ----------------------------------------------------------------------
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    report = {
        "blend": os.path.relpath(out, config.REPO_ROOT).replace(os.sep, "/"),
        "blender": bpy.app.version_string,
        "quick": settings.quick,
        "seed": settings.seed,
        "seconds": round(time.time() - t0, 1),
        "objects": {o.name: {"verts": len(o.data.vertices) if o.type == "MESH" else 0,
                             "collection": o.users_collection[0].name if o.users_collection else ""}
                    for o in bpy.data.objects},
    }
    with open(os.path.join(os.path.dirname(out), "build_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    util.log(f"saved {out} in {report['seconds']} s")


if __name__ == "__main__":
    build(parse_args())
