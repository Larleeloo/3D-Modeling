"""Master reproducible Blender build pipeline for feminine_model_v2.

Usage (from repository root):
    blender --background --factory-startup --python feminine_model_v2/build_all.py
    blender --background --factory-startup --python feminine_model_v2/build_all.py -- --samples 24
    blender --background --factory-startup --python feminine_model_v2/build_all.py -- --skip-renders

Outputs in feminine_model_v2/:
    textures/                  2K skin (albedo, normal, roughness, AO) + 6x1K eye colors, hair, wisps, wardrobe PBR
    feminine_model_v2.blend    Packed Blender scene with organized collections, 40 facial variants, 25 lobby animations & 7 pose actions
    feminine_model_v2.glb      Game-engine-ready glTF 2.0 binary (< 25,000 tris, Mixamo + Face Rig, Morphs + KHR variants + 25 lobby clips)
    renders/                   11 multi-angle studio showcase & verification sheets (40 facial variants + all 25 lobby animations)
"""

import argparse
import os
import sys
import time
import bpy

# Ensure repository root is on sys.path so package imports work regardless of CWD
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from feminine_model_v2.lib.math_utils import mesh_stats
from feminine_model_v2.lib.body_mesh import build_body_mesh
from feminine_model_v2.lib.head_mesh import build_all_head_features
from feminine_model_v2.lib.hair_mesh import build_hair_mesh, build_hair_wisps
from feminine_model_v2.lib.facial_hair_mesh import build_all_facial_hair
from feminine_model_v2.lib.wardrobe_base import build_base_wardrobe, conform_base_wardrobe_zero_clipping
from feminine_model_v2.lib.uv_and_sculpt import setup_all_pbr_materials
from feminine_model_v2.lib.face_variants import build_all_facial_variants, reset_facial_variants
from feminine_model_v2.lib.rigging import (
    build_armature,
    skin_all_character_parts,
    create_pose_actions,
    reset_pose,
)
from feminine_model_v2.lib.lobby_animations import build_all_lobby_animations
from feminine_model_v2.lib.render_preview import (
    setup_studio_scene,
    render_all_showcase_sheets,
)


def _parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Build feminine_model_v2 from scratch in Blender.")
    p.add_argument("--samples", type=int, default=24, help="Cycles render samples for showcase sheets (default: 24)")
    p.add_argument("--skip-renders", action="store_true", help="Skip rendering showcase sheets")
    return p.parse_args(argv)


def _move_to_collection(obj, col_name):
    col = bpy.data.collections.get(col_name)
    if col is None:
        col = bpy.data.collections.new(col_name)
        bpy.context.scene.collection.children.link(col)
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return col


def _audit_topology_and_weights(mesh_objs):
    print("\n" + "=" * 72)
    print("  TOPOLOGY & RIG BUDGET AUDIT (Target: < 25,000 tris, <= 4 bones/vert)")
    print("=" * 72)
    grand_tris = 0
    grand_verts = 0
    max_inf_global = 0
    for obj in mesh_objs:
        st = mesh_stats(obj)
        grand_tris += st["tris"]
        grand_verts += st["verts"]
        max_inf = max((len(v.groups) for v in obj.data.vertices), default=0)
        max_inf_global = max(max_inf_global, max_inf)
        n_sk = (len(obj.data.shape_keys.key_blocks) - 1) if obj.data.shape_keys else 0
        print(
            f"  {obj.name:24s} | {st['tris']:5d} tris | {st['verts']:4d} verts | "
            f"tri={st['tri_faces']} ngon={st['ngons']} nm={st['non_manifold']} bnd={st['boundary_edges']} | "
            f"max_inf={max_inf} | morphs={n_sk}"
        )
    print("-" * 72)
    print(f"  {'GRAND TOTAL':24s} | {grand_tris:5d} tris | {grand_verts:4d} verts | max_bones/vert={max_inf_global}")
    print("=" * 72 + "\n", flush=True)
    assert grand_tris < 25000, f"Triangle budget exceeded: {grand_tris} >= 25000!"
    assert max_inf_global <= 4, f"GPU skinning influence limit exceeded: {max_inf_global} > 4!"
    return grand_tris


def export_glb(char_objs, arm_obj, glb_path):
    """Export character + armature + 40 facial variants + all 25 multiplayer lobby animations as .glb."""
    bpy.context.scene.render.fps = 30
    bpy.context.scene.render.fps_base = 1.0
    if arm_obj.animation_data:
        arm_obj.animation_data.action = None
    reset_pose(arm_obj)
    addon = bpy.context.preferences.addons.get("io_scene_gltf2")
    if addon and hasattr(addon.preferences, "KHR_materials_variants_ui"):
        addon.preferences.KHR_materials_variants_ui = True

    prev_vis = {obj: (obj.hide_viewport, obj.hide_render) for obj in char_objs}
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    for obj in char_objs:
        obj.hide_viewport = False
        obj.hide_render = False
        obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.export_scene.gltf(
        filepath=glb_path,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_skins=True,
        export_all_influences=False,
        export_def_bones=False,
        export_morph=True,
        export_morph_normal=True,
        export_morph_reset_sk_data=True,
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_force_sampling=True,
        export_optimize_animation_size=True,
        export_anim_slide_to_zero=True,
        export_lights=False,
        export_cameras=False,
    )
    for obj, (hv, hr) in prev_vis.items():
        obj.hide_viewport = hv
        obj.hide_render = hr
    mb = os.path.getsize(glb_path) / (1024 * 1024)
    print(f"[export] Exported {glb_path} ({mb:.2f} MB)", flush=True)


def main():
    args = _parse_args()
    t0 = time.time()

    tex_dir = os.path.join(SCRIPT_DIR, "textures")
    render_dir = os.path.join(SCRIPT_DIR, "renders")
    blend_path = os.path.join(SCRIPT_DIR, "feminine_model_v2.blend")
    glb_path = os.path.join(SCRIPT_DIR, "feminine_model_v2.glb")
    ref_glb = os.path.join(REPO_ROOT, "multiplayer_lobby", "export", "lobby_feminine.glb")

    # 1. Start from completely empty scene
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    # 2. Build 100% pure-quad procedural geometry from scratch (wardrobe BEFORE hair so hair drapes over bralette!)
    body_obj, neck_idx = build_body_mesh("Body")
    feat = build_all_head_features(body_obj, neck_idx)
    ward = build_base_wardrobe(body_obj)
    hair_obj = build_hair_mesh(body_obj, "Hair", extra_colliders=[ward["bralette"]])
    hair_wisps_obj = build_hair_wisps(body_obj, "Hair_Wisps")
    facial_hair = build_all_facial_hair(body_obj)

    all_meshes = [
        body_obj,
        feat["eye_l"], feat["eye_r"], feat["lashes"], feat["brows"],
        feat["teeth_upper"], feat["teeth_lower"], feat["tongue"],
        hair_obj, hair_wisps_obj,
        *facial_hair["meshes"],
        ward["bralette"], ward["briefs"],
    ]

    # 3. Clean UV Unwrap, High-Poly Sculpt (~145k tris), Cycles Normal/AO Bake & PBR Materials (+ 6 KHR Eye Colors!)
    pbr_info = setup_all_pbr_materials(
        body_obj, feat, hair_obj, ward, tex_dir,
        hair_wisps_obj=hair_wisps_obj, facial_hair=facial_hair,
    )

    # 4. Build All 40 In-Game Toggleable Facial Variations (Shape Keys + KHR Eye Colors + 5 Facial Hair Styles!)
    build_all_facial_variants(body_obj, feat, facial_hair=facial_hair)

    # 5. Build Mixamo + Expressive Face Rig, Compute Strict <=4-Bone Weights, Pose Actions & 25 Lobby Animations
    arm_obj = build_armature("Armature")
    skin_all_character_parts(
        arm_obj, body_obj, feat, hair_obj, ward,
        hair_wisps_obj=hair_wisps_obj, facial_hair=facial_hair,
    )
    create_pose_actions(arm_obj)
    build_all_lobby_animations(arm_obj, body_obj, gender="feminine")
    conform_base_wardrobe_zero_clipping(ward, body_obj, arm_obj)

    # 6. Organize clean Outliner Collections (Facial_Hair & Wardrobe_Base toggleable!)
    _move_to_collection(arm_obj, "Rig")
    _move_to_collection(body_obj, "Character_Body")
    for k in ("eye_l", "eye_r", "lashes", "brows", "teeth_upper", "teeth_lower", "tongue"):
        _move_to_collection(feat[k], "Face_Features")
    _move_to_collection(hair_obj, "Hair")
    _move_to_collection(hair_wisps_obj, "Hair")
    for fh_obj in facial_hair["meshes"]:
        _move_to_collection(fh_obj, "Facial_Hair")
    _move_to_collection(ward["bralette"], "Wardrobe_Base")
    _move_to_collection(ward["briefs"], "Wardrobe_Base")

    # 7. Strict Topology & GPU Weight Audit
    _audit_topology_and_weights(all_meshes)

    # 8. Setup Studio Lighting/Camera for the .blend viewport & Pack all PBR textures (Facial_Hair hidden by default)
    bpy.context.scene.render.fps = 30
    bpy.context.scene.render.fps_base = 1.0
    reset_facial_variants(body_obj, feat, eye_mats=pbr_info["eye_mats"], facial_hair=facial_hair)
    setup_studio_scene(samples=args.samples, exposure=0.02)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    mb_blend = os.path.getsize(blend_path) / (1024 * 1024)
    print(f"[save] Saved packed {blend_path} ({mb_blend:.2f} MB)", flush=True)

    # 9. Export Game-Engine-Ready glTF 2.0 Binary (.glb)
    export_glb(all_meshes, arm_obj, glb_path)

    # 10. Render Studio Showcase & Verification Sheets (40 Facial Variants + Facial Hair + 25 Lobby Animations!)
    if not args.skip_renders:
        render_all_showcase_sheets(
            arm_obj, body_obj, feat, hair_obj, ward,
            out_dir=render_dir,
            ref_glb_path=ref_glb if os.path.exists(ref_glb) else None,
            samples=args.samples,
            hair_wisps_obj=hair_wisps_obj,
            eye_mats=pbr_info["eye_mats"],
            facial_hair=facial_hair,
        )

    print(f"\n[DONE] Built feminine_model_v2 completely from scratch in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
