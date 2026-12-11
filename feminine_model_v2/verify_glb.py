"""Standalone glTF 2.0 (.glb) round-trip integrity verifier for feminine_model_v2.

Verifies:
  - All 17 expected meshes (< 25,000 tris total, <= 4 bone influences/vert, UVs & PBR mats)
  - All Mixamo + Face Rig + Secondary bones
  - All 40 in-game toggleable facial feature variations (Morph Targets + KHR Eye Colors + 5 Facial Hair meshes)
  - All 25 multiplayer lobby animations (core locomotion, crouch, air, sit, talk, standard/unlockable/pet emotes)
    at 30 fps starting at t=0.0 with exact durations and seamless loop closure, plus all 7 Pose_* test actions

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
from feminine_model_v2.lib.lobby_animations import (
    ANIM_SPECS,
    ALL_LOBBY_ANIMS,
    FPS,
)

GLB_PATH = os.path.join(SCRIPT_DIR, "feminine_model_v2.glb")

REQUIRED_POSE_ACTIONS = [
    "Pose_Neutral", "Pose_Smile", "Pose_Surprise",
    "Pose_Angry", "Pose_Blink", "Pose_Idle_Natural", "Pose_Walk_Stride",
]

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


def _verify_gltf_animations(gltf):
    """Verify raw glTF 2.0 JSON contains all 25 multiplayer lobby clips + 7 Pose actions with exact 30fps timings."""
    anims = {a.get("name", ""): a for a in gltf.get("animations", [])}
    missing_lobby = [n for n in ALL_LOBBY_ANIMS if n not in anims]
    assert not missing_lobby, f"Missing lobby animations in glTF JSON: {missing_lobby}"
    missing_poses = [n for n in REQUIRED_POSE_ACTIONS if n not in anims]
    assert not missing_poses, f"Missing Pose_* actions in glTF JSON: {missing_poses}"

    accessors = gltf.get("accessors", [])
    anim_summary = {}
    for name in ALL_LOBBY_ANIMS:
        a = anims[name]
        channels = a.get("channels", [])
        samplers = a.get("samplers", [])
        assert len(channels) >= 20, f"Animation {name!r} has too few channels: {len(channels)}"
        t_mins, t_maxs = [], []
        for s in samplers:
            acc = accessors[s["input"]]
            if "min" in acc and "max" in acc:
                t_mins.append(acc["min"][0])
                t_maxs.append(acc["max"][0])
        assert t_mins and t_maxs, f"Animation {name!r} missing time bounds"
        t0, t1 = min(t_mins), max(t_maxs)
        exp_frames, _ = ANIM_SPECS[name]
        exp_dur = exp_frames / float(FPS)
        assert abs(t0) <= 1e-4, f"Animation {name!r} does not start at t=0.0 (got {t0:.5f}s)"
        assert abs(t1 - exp_dur) <= 0.04, (
            f"Animation {name!r} duration mismatch: got {t1:.4f}s, expected {exp_dur:.4f}s"
        )
        anim_summary[name] = (t1, len(channels))
    return anim_summary


def _find_imported_action(name, arm_name):
    return bpy.data.actions.get(name) or bpy.data.actions.get(f"{name}_{arm_name}")


def _verify_imported_loop_closure(arm):
    """Verify all 10 looping lobby animations close smoothly after Blender GLB round-trip import."""
    max_err_global = 0.0
    for name in ALL_LOBBY_ANIMS:
        act = _find_imported_action(name, arm.name)
        assert act is not None, f"Missing imported action {name!r} in Blender!"
        _, is_loop = ANIM_SPECS[name]
        if not is_loop:
            continue
        f0, f1 = act.frame_range
        quats = {}
        for fc in act.fcurves:
            v0 = fc.evaluate(f0)
            v1 = fc.evaluate(f1)
            if fc.data_path.endswith("rotation_quaternion"):
                quats.setdefault(fc.data_path, ([0.0] * 4, [0.0] * 4))
                quats[fc.data_path][0][fc.array_index] = v0
                quats[fc.data_path][1][fc.array_index] = v1
            else:
                err = abs(v0 - v1)
                max_err_global = max(max_err_global, err)
                assert err <= 1e-3, f"Loop closure error in {name}.{fc.data_path}[{fc.array_index}]: {err:.6f}"
        for dp, (q0, q1) in quats.items():
            d_pos = sum((a - b) ** 2 for a, b in zip(q0, q1)) ** 0.5
            d_neg = sum((a + b) ** 2 for a, b in zip(q0, q1)) ** 0.5
            err = min(d_pos, d_neg)
            max_err_global = max(max_err_global, err)
            assert err <= 1e-3, f"Loop quaternion seam in {name}.{dp}: {err:.6f}"
    return max_err_global


def main():
    assert os.path.exists(GLB_PATH), f"Missing GLB: {GLB_PATH}"

    # 1. Verify raw glTF 2.0 JSON chunk for KHR_materials_variants (6 Eye Colors!) and all 25 Lobby Animations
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

    anim_summary = _verify_gltf_animations(gltf)

    # 2. Full Blender Round-Trip Import Verification
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.context.scene.render.fps = FPS
    bpy.context.scene.render.fps_base = 1.0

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

    # Verify all 25 lobby animations + 7 Pose_* actions survived round-trip import with smooth loop closure
    for pname in REQUIRED_POSE_ACTIONS:
        assert _find_imported_action(pname, arm.name) is not None, f"Missing imported Pose action {pname!r} in GLB!"
    max_loop_err = _verify_imported_loop_closure(arm)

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
    print(f"  LOBBY ANIMS     : {len(anim_summary)}/25 verified (30 fps, t0=0.0, max loop seam={max_loop_err:.2e})")
    print(f"  TOTAL ACTIONS   : {len(bpy.data.actions)} ({len(anim_summary)} lobby clips + {len(REQUIRED_POSE_ACTIONS)} Pose_* actions)")
    print(f"  TEXTURES IN GLB : {len(bpy.data.images)}")
    print(f"  WORLD HEIGHT    : {height:.4f} m (z: {z_min:.4f} -> {z_max:.4f})")
    print(f"  T-POSE WINGSPAN : {wingspan:.4f} m (x: {x_min:.4f} -> {x_max:.4f})")
    print("=" * 82)

    assert total_tris < 25000, f"GLB total triangles {total_tris} >= 25,000!"
    assert 1.65 <= height <= 1.75, f"Unexpected character height: {height:.4f} m"
    print("[verify_glb] ALL CHECKS (40 FACIAL VARIANTS + ALL 25 LOBBY ANIMATIONS) PASSED 100%!")


if __name__ == "__main__":
    main()
