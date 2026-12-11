"""Standalone glTF 2.0 (.glb) round-trip integrity verifier for feminine_model_v2.

Verifies:
  - All 12 expected meshes (< 25,000 tris total, <= 4 bone influences/vert, UVs & PBR mats)
  - All Mixamo + Face Rig + Secondary bones
  - All 35 in-game toggleable facial feature variations:
      * 25 Morph Targets on Body (5 Eye Shapes, 5 Mouth Shapes, 5 Noses, 5 Jawlines, 5 Ears)
      * 5 Synchronized Eye Shape Morph Targets on Eye_L, Eye_R, and Eyelashes
      * 10 Morph Targets on Eyebrows (5 Eye Shape sync + 5 Eyebrow Styles)
      * 6 Eye Colors (Default + 5 Alternatives) via glTF KHR_materials_variants on Eye_L & Eye_R

Usage:
    blender --background --factory-startup --python feminine_model_v2/verify_glb.py
"""

import json
import os
import struct
import sys
import bpy

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from feminine_model_v2.lib.face_variants import (
    ALL_BODY_MORPHS,
    ALL_EYE_MORPHS,
    ALL_BROW_MORPHS,
    ALL_FACIAL_HAIR_MORPHS,
    EYE_COLOR_NAMES,
    FACIAL_HAIR_NAMES,
)

GLB_PATH = os.path.join(SCRIPT_DIR, "feminine_model_v2.glb")

REQUIRED_MESHES = {
    "Body", "Eye_L", "Eye_R", "Eyelashes", "Eyebrows",
    "Teeth_Upper", "Teeth_Lower", "Tongue",
    "Hair", "Hair_Wisps", "Base_Bralette", "Base_Briefs",
    *FACIAL_HAIR_NAMES,
}

REQUIRED_BONES = [
    "mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2",
    "mixamorig:Neck", "mixamorig:Head", "mixamorig:HeadTop_End",
    "mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand",
    "mixamorig:RightShoulder", "mixamorig:RightArm", "mixamorig:RightForeArm", "mixamorig:RightHand",
    "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot", "mixamorig:LeftToeBase",
    "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot", "mixamorig:RightToeBase",
    "jaw", "tongue", "eye.L", "eye.R", "lid_up.L", "lid_up.R", "lid_lo.L", "lid_lo.R",
    "brow_in.L", "brow_mid.L", "brow_out.L", "brow_in.R", "brow_mid.R", "brow_out.R",
    "lip_up", "lip_lo", "lip_corner.L", "lip_corner.R", "cheek.L", "cheek.R",
    "jig_breast.L", "jig_breast.R",
]


def _read_glb_json(glb_path):
    with open(glb_path, "rb") as f:
        magic, version, length = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF", f"Not a valid GLB file: {magic}"
        chunk_len, chunk_type = struct.unpack("<I4s", f.read(8))
        assert chunk_type == b"JSON", f"Expected JSON chunk, got {chunk_type}"
        return json.loads(f.read(chunk_len).decode("utf-8"))


def main():
    assert os.path.exists(GLB_PATH), f"Missing GLB: {GLB_PATH}"

    # 1. Verify raw glTF 2.0 JSON chunk for KHR_materials_variants (6 Eye Colors!)
    gltf = _read_glb_json(GLB_PATH)
    ext_used = gltf.get("extensionsUsed", [])
    assert "KHR_materials_variants" in ext_used, f"Missing KHR_materials_variants in glTF extensionsUsed: {ext_used}"
    khr_vars = gltf.get("extensions", {}).get("KHR_materials_variants", {}).get("variants", [])
    khr_names = [v["name"] for v in khr_vars]
    missing_ec = [c for c in EYE_COLOR_NAMES if c not in khr_names]
    assert not missing_ec, f"Missing Eye Color KHR_materials_variants in GLB: {missing_ec}"

    # Verify Eye_L & Eye_R mesh primitives carry all 6 KHR material mappings
    eye_khr_counts = {}
    for m_def in gltf.get("meshes", []):
        m_name = m_def.get("name", "")
        if m_name in ("Eye_L", "Eye_R"):
            mappings = m_def["primitives"][0].get("extensions", {}).get("KHR_materials_variants", {}).get("mappings", [])
            mapped_vids = {vid for mp in mappings for vid in mp.get("variants", [])}
            eye_khr_counts[m_name] = len(mapped_vids)
            assert len(mapped_vids) == len(EYE_COLOR_NAMES), (
                f"{m_name} only maps {len(mapped_vids)}/{len(EYE_COLOR_NAMES)} KHR eye color variants!"
            )

    # 2. Full Blender Round-Trip Import Verification
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    addon = bpy.context.preferences.addons.get("io_scene_gltf2")
    if addon and hasattr(addon.preferences, "KHR_materials_variants_ui"):
        addon.preferences.KHR_materials_variants_ui = True

    bpy.ops.import_scene.gltf(filepath=GLB_PATH)
    bpy.context.view_layer.update()

    meshes = [
        o for o in bpy.data.objects
        if o.type == "MESH" and not any(c.name == "glTF_not_exported" for c in o.users_collection)
        and o.name != "Icosphere"
    ]
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    assert len(arms) == 1, f"Expected 1 Armature in GLB, found {len(arms)}"
    arm = arms[0]

    by_name = {m.name: m for m in meshes}
    missing_m = REQUIRED_MESHES - set(by_name.keys())
    assert not missing_m, f"Missing expected meshes in GLB: {missing_m}"

    bone_names = set(arm.data.bones.keys())
    missing_b = [b for b in REQUIRED_BONES if b not in bone_names]
    assert not missing_b, f"Missing expected bones in GLB: {missing_b}"

    # 3. Verify all geometric Facial Variant Morph Targets survived GLB round-trip!
    expected_morphs = {
        "Body": ALL_BODY_MORPHS,
        "Eye_L": ALL_EYE_MORPHS,
        "Eye_R": ALL_EYE_MORPHS,
        "Eyelashes": ALL_EYE_MORPHS,
        "Eyebrows": ALL_BROW_MORPHS,
        **{fh: ALL_FACIAL_HAIR_MORPHS for fh in FACIAL_HAIR_NAMES},
    }
    for m_name, req_keys in expected_morphs.items():
        obj = by_name[m_name]
        sk = obj.data.shape_keys
        assert sk is not None, f"{m_name} missing Shape Keys (Morph Targets) in GLB!"
        found_keys = set(sk.key_blocks.keys())
        missing_k = [k for k in req_keys if k not in found_keys]
        assert not missing_k, f"{m_name} missing morph targets in GLB: {missing_k}"

    total_tris = 0
    max_inf = 0
    z_min, z_max = 1e9, -1e9
    x_min, x_max = 1e9, -1e9

    print("\n=== FEMININE GLB ROUND-TRIP VERIFICATION ===")
    for m in sorted(meshes, key=lambda o: o.name):
        me = m.data
        me.calc_loop_triangles()
        tris = len(me.loop_triangles)
        total_tris += tris
        m_inf = max((len(v.groups) for v in me.vertices), default=0)
        max_inf = max(max_inf, m_inf)
        n_sk = (len(me.shape_keys.key_blocks) - 1) if me.shape_keys else 0
        has_uv = len(me.uv_layers) > 0
        has_mat = len(me.materials) > 0
        assert has_uv, f"{m.name} missing UV map in GLB!"
        assert has_mat, f"{m.name} missing PBR material in GLB!"
        assert m_inf <= 4, f"{m.name} exceeds 4 bone influences/vert: {m_inf}"

        mw = m.matrix_world
        for v in me.vertices:
            wp = mw @ v.co
            z_min = min(z_min, wp.z)
            z_max = max(z_max, wp.z)
            x_min = min(x_min, wp.x)
            x_max = max(x_max, wp.x)
        print(f"  {m.name:24s} | {tris:5d} tris | max_inf={m_inf} | morphs={n_sk:2d} | mat={me.materials[0].name}")

    height = z_max - z_min
    wingspan = x_max - x_min
    print("-" * 82)
    print(f"  TOTAL TRIANGLES : {total_tris}  (Budget: < 25,000 -> {'PASS' if total_tris < 25000 else 'FAIL'})")
    print(f"  TOTAL BONES     : {len(arm.data.bones)}")
    print(f"  MAX BONES/VERT  : {max_inf} (GPU limit <= 4 -> PASS)")
    print(f"  BODY MORPHS     : {len(ALL_BODY_MORPHS)} verified (5 EyeShapes, 5 Mouths, 5 Noses, 5 Jaws, 5 Ears)")
    print(f"  EYE/LASH MORPHS : {len(ALL_EYE_MORPHS)} synchronized EyeShape morphs on Eye_L, Eye_R, Eyelashes")
    print(f"  BROW MORPHS     : {len(ALL_BROW_MORPHS)} verified (5 EyeShape sync + 5 Eyebrow Styles)")
    print(f"  FACIAL HAIR     : {len(FACIAL_HAIR_NAMES)} styles ({FACIAL_HAIR_NAMES}) + {len(ALL_FACIAL_HAIR_MORPHS)} Jaw/Mouth sync morphs each")
    print(f"  KHR EYE COLORS  : {len(khr_names)} verified ({khr_names}) mapped={eye_khr_counts}")
    print(f"  ACTIONS IN GLB  : {len(bpy.data.actions)} ({[a.name for a in bpy.data.actions]})")
    print(f"  TEXTURES IN GLB : {len(bpy.data.images)}")
    print(f"  WORLD HEIGHT    : {height:.4f} m (z: {z_min:.4f} -> {z_max:.4f})")
    print(f"  T-POSE WINGSPAN : {wingspan:.4f} m (x: {x_min:.4f} -> {x_max:.4f})")
    print("=" * 82)

    assert total_tris < 25000, f"GLB total triangles {total_tris} >= 25,000!"
    assert 1.65 <= height <= 1.75, f"Unexpected character height: {height:.4f} m"
    print("[verify_glb] ALL CHECKS (INCLUDING ALL 40 TOGGLEABLE FACIAL VARIANTS) PASSED 100%!")


if __name__ == "__main__":
    main()
