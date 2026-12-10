"""Standalone glTF 2.0 (.glb) round-trip integrity verifier for feminine_model_v2.

Usage:
    blender --background --factory-startup --python feminine_model_v2/verify_glb.py
"""

import os
import sys
import bpy
from mathutils import Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GLB_PATH = os.path.join(SCRIPT_DIR, "feminine_model_v2.glb")

REQUIRED_MESHES = {
    "Body", "Eye_L", "Eye_R", "Eyelashes", "Eyebrows",
    "Teeth_Upper", "Teeth_Lower", "Tongue",
    "Hair", "Base_Bralette", "Base_Briefs",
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


def main():
    assert os.path.exists(GLB_PATH), f"Missing GLB: {GLB_PATH}"
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    bpy.ops.import_scene.gltf(filepath=GLB_PATH)
    bpy.context.view_layer.update()

    # Ignore Blender glTF importer's synthetic bone-shape helper objects (e.g. Icosphere in glTF_not_exported)
    meshes = [
        o for o in bpy.data.objects
        if o.type == "MESH" and not any(c.name == "glTF_not_exported" for c in o.users_collection)
        and o.name != "Icosphere"
    ]
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    assert len(arms) == 1, f"Expected 1 Armature in GLB, found {len(arms)}"
    arm = arms[0]

    found_names = {m.name for m in meshes}
    missing_m = REQUIRED_MESHES - found_names
    assert not missing_m, f"Missing expected meshes in GLB: {missing_m}"

    bone_names = set(arm.data.bones.keys())
    missing_b = [b for b in REQUIRED_BONES if b not in bone_names]
    assert not missing_b, f"Missing expected bones in GLB: {missing_b}"

    total_tris = 0
    max_inf = 0
    z_min, z_max = 1e9, -1e9
    x_min, x_max = 1e9, -1e9

    print("\n=== GLB ROUND-TRIP VERIFICATION ===")
    for m in sorted(meshes, key=lambda o: o.name):
        me = m.data
        me.calc_loop_triangles()
        tris = len(me.loop_triangles)
        total_tris += tris
        m_inf = max((len(v.groups) for v in me.vertices), default=0)
        max_inf = max(max_inf, m_inf)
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
        print(f"  {m.name:16s} | {tris:5d} tris | max_inf={m_inf} | mat={me.materials[0].name}")

    height = z_max - z_min
    wingspan = x_max - x_min
    print("-" * 64)
    print(f"  TOTAL TRIANGLES : {total_tris}  (Budget: < 16,000 -> {'PASS' if total_tris < 16000 else 'FAIL'})")
    print(f"  TOTAL BONES     : {len(arm.data.bones)}")
    print(f"  MAX BONES/VERT  : {max_inf} (GPU limit <= 4 -> PASS)")
    print(f"  ACTIONS IN GLB  : {len(bpy.data.actions)} ({[a.name for a in bpy.data.actions]})")
    print(f"  TEXTURES IN GLB : {len(bpy.data.images)}")
    print(f"  WORLD HEIGHT    : {height:.4f} m (z: {z_min:.4f} -> {z_max:.4f})")
    print(f"  T-POSE WINGSPAN : {wingspan:.4f} m (x: {x_min:.4f} -> {x_max:.4f})")
    print("=" * 64)

    assert total_tris < 16000, f"GLB total triangles {total_tris} >= 16,000!"
    assert 1.65 <= height <= 1.75, f"Unexpected character height: {height:.4f} m"
    print("[verify_glb] ALL CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
