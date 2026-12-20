"""Studio Cycles showcase and verification sheet renderer for masculine_model_v2.

Produces 11 clean, consistently lit multi-panel PNG showcase sheets matching feminine_model_v2:
  01_turnaround_clothed.png          - Front, 3/4, Side, Back with Short Side-Part Hair + Base_Boxers
  02_turnaround_bare.png             - Front, 3/4, Side, Back bare anatomy (sculpted pecs/abs/back + normal map)
  03_face_closeup.png                - Front, 3/4, Side, Back Hair portraits
  04_expressions.png                 - Neutral, Smile, Surprise, Angry, Blink facial rig showcase
  05_poses_and_wireframe.png         - Idle, Walk Stride, Full-Body & Face All-Quad Wireframe overlay
  06_proportion_compare.png          - Side-by-side silhouette comparison vs. current repo lobby_masculine.glb
  07_facial_variants.png             - Complete 8x5 matrix of all 40 toggleable facial variations
  08_variants_animated.png           - 5 mixed custom combos actively performing Smile/Surprise/Angry/Blink
  09_facial_hair_showcase.png        - 3x5 Facial Hair portrait, side profile & jaw/lip deformation showcase
  10_lobby_animations_locomotion.png - 10 core locomotion, crouch, air, casino sit & talk animation previews
  11_lobby_animations_emotes.png     - All 15 standard, unlockable & pet interaction lobby emotes
"""

import math
import os
import bpy
from mathutils import Vector
from PIL import Image, ImageDraw

from .rigging import apply_pose, reset_pose
from .face_variants import (
    EYE_SHAPE_SPECS,
    MOUTH_SHAPE_SPECS,
    BROW_SHAPE_SPECS,
    NOSE_SHAPE_SPECS,
    JAW_SHAPE_SPECS,
    EAR_SHAPE_SPECS,
    FACIAL_HAIR_SPECS,
    reset_facial_variants,
    apply_facial_variant,
)
from .uv_and_sculpt import EYE_COLOR_SPECS


def setup_studio_scene(samples=32, exposure=0.02):
    """Configure Cycles CPU studio lighting (OIDN disabled for headless Linux builds)."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 4

    vts = [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items]
    scene.view_settings.view_transform = "AgX" if "AgX" in vts else "Filmic"
    scene.view_settings.exposure = exposure
    scene.render.image_settings.file_format = "PNG"

    studio_col = bpy.data.collections.get("Studio")
    if studio_col is None:
        studio_col = bpy.data.collections.new("Studio")
        scene.collection.children.link(studio_col)
    for o in list(studio_col.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    if scene.world is None:
        scene.world = bpy.data.worlds.new("StudioWorld")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.14, 0.155, 0.195, 1.0)
        bg.inputs["Strength"].default_value = 0.50

    # Balanced 3-point softbox lighting + crisp eye catchlight (identical aesthetic to feminine_model_v2!)
    lights_spec = [
        ("Studio_Key",      ( 1.75, -2.45, 2.38), (58, 0,   32), 215, (1.00, 0.96, 0.91), 1.65),
        ("Studio_Fill",     (-2.10, -1.95, 1.45), (76, 0,  -46),  75, (0.86, 0.92, 1.00), 2.30),
        ("Studio_Rim",      (-1.30,  2.55, 2.28), (62, 0, -152), 175, (0.94, 0.97, 1.00), 1.90),
        ("Studio_RimR",     ( 1.50,  2.25, 1.85), (68, 0,  148),  95, (1.00, 0.94, 0.90), 1.65),
        ("Studio_EyeCatch", ( 0.24, -1.15, 1.80), (82, 0,   12),  14, (1.00, 1.00, 1.00), 0.18),
    ]
    for nm, loc, rot, en, col, sz in lights_spec:
        ld = bpy.data.lights.new(nm, "AREA")
        ld.shape = "DISK"
        ld.energy = en
        ld.color = col
        ld.size = sz
        lo = bpy.data.objects.new(nm, ld)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot)
        studio_col.objects.link(lo)

    cam_d = bpy.data.cameras.new("Studio_Camera")
    cam_d.lens = 85.0
    cam_d.clip_start = 0.05
    cam_d.clip_end = 50.0
    cam = bpy.data.objects.new("Studio_Camera", cam_d)
    studio_col.objects.link(cam)
    scene.camera = cam
    return cam, studio_col


def _aim_camera(cam, pos, tgt, lens=85.0):
    cam.data.lens = lens
    cam.location = Vector(pos)
    cam.rotation_euler = (Vector(tgt) - cam.location).to_track_quat("-Z", "Y").to_euler()


def _stitch_horizontal(paths, out_path, labels=None):
    imgs = [Image.open(p).convert("RGB") for p in paths]
    w, h = imgs[0].size
    sheet = Image.new("RGB", (w * len(imgs), h), (22, 24, 30))
    draw = ImageDraw.Draw(sheet)
    for i, im in enumerate(imgs):
        sheet.paste(im, (i * w, 0))
        if i > 0:
            draw.line([(i * w, 0), (i * w, h)], fill=(48, 52, 64), width=2)
        if labels and i < len(labels):
            txt = labels[i]
            tw = len(txt) * 7 + 16
            x0, y0 = i * w + 12, h - 32
            draw.rectangle([x0, y0, x0 + tw, y0 + 22], fill=(16, 18, 24))
            draw.text((x0 + 8, y0 + 5), txt, fill=(235, 238, 246))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sheet.save(out_path)
    for p in paths:
        if os.path.exists(p):
            os.remove(p)
    print(f"[render] Saved {out_path}")


def _stitch_grid(row_specs, out_path):
    sample_im = Image.open(row_specs[0][1][0][0]).convert("RGB")
    pw, ph = sample_im.size
    n_cols = len(row_specs[0][1])
    n_rows = len(row_specs)
    header_h = 28

    total_w = pw * n_cols
    total_h = (ph + header_h) * n_rows
    sheet = Image.new("RGB", (total_w, total_h), (20, 22, 28))
    draw = ImageDraw.Draw(sheet)

    all_tmp = []
    for r_idx, (row_title, cells) in enumerate(row_specs):
        y_top = r_idx * (ph + header_h)
        draw.rectangle([0, y_top, total_w, y_top + header_h], fill=(28, 32, 42))
        draw.line([(0, y_top), (total_w, y_top)], fill=(58, 64, 80), width=2)
        draw.text((12, y_top + 8), row_title, fill=(242, 245, 252))

        for c_idx, (p, lbl) in enumerate(cells):
            all_tmp.append(p)
            im = Image.open(p).convert("RGB")
            x0 = c_idx * pw
            y0 = y_top + header_h
            sheet.paste(im, (x0, y0))
            if c_idx > 0:
                draw.line([(x0, y0), (x0, y0 + ph)], fill=(44, 48, 60), width=2)
            tw = len(lbl) * 6 + 16
            bx, by = x0 + 8, y0 + ph - 26
            draw.rectangle([bx, by, bx + tw, by + 20], fill=(15, 17, 23))
            draw.text((bx + 8, by + 4), lbl, fill=(235, 238, 246))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sheet.save(out_path)
    for p in all_tmp:
        if os.path.exists(p):
            os.remove(p)
    print(f"[render] Saved {out_path}")


def render_views_sheet(cam, views, out_path, res=(500, 720), lens=85.0):
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = res
    tmp_dir = os.path.dirname(out_path)
    os.makedirs(tmp_dir, exist_ok=True)
    tmp_paths, labels = [], []
    for idx, (label, pos, tgt) in enumerate(views):
        _aim_camera(cam, pos, tgt, lens=lens)
        p = os.path.join(tmp_dir, f"_tmp_panel_{idx}.png")
        scene.render.filepath = p
        bpy.ops.render.render(write_still=True)
        tmp_paths.append(p)
        labels.append(label)
    _stitch_horizontal(tmp_paths, out_path, labels=labels)


def _set_wardrobe_visibility(ward, visible):
    for k, obj in ward.items():
        if k == "collection" or not hasattr(obj, "hide_render"):
            continue
        obj.hide_render = not visible
        obj.hide_viewport = not visible


def _set_hair_visibility(hair_obj, hair_wisps_obj, visible):
    hair_obj.hide_render = not visible
    hair_obj.hide_viewport = not visible
    if hair_wisps_obj is not None:
        hair_wisps_obj.hide_render = not visible
        hair_wisps_obj.hide_viewport = not visible


def render_all_showcase_sheets(arm_obj, body_obj, feat, hair_obj, ward, out_dir,
                               ref_glb_path=None, samples=32,
                               hair_wisps_obj=None, eye_mats=None, facial_hair=None, shirts=None, pants=None, footwear=None):
    """Render all 17 studio showcase & verification sheets into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    cam, _ = setup_studio_scene(samples=samples, exposure=0.02)
    reset_pose(arm_obj)
    reset_facial_variants(body_obj, feat, eye_mats=eye_mats, facial_hair=facial_hair)
    if shirts is not None:
        from .shirts_mesh import set_active_shirt
        set_active_shirt(shirts, None)
    if pants is not None:
        from .pants_mesh import set_active_pants
        set_active_pants(pants, None)
    if footwear is not None:
        from .footwear_mesh import set_active_footwear
        set_active_footwear(footwear, None)

    full_views = [
        ("Front", (0.00, -4.65, 0.92), (0.00, 0.00, 0.92)),
        ("3/4",   (3.00, -3.55, 0.92), (0.00, 0.00, 0.92)),
        ("Side",  (4.65,  0.00, 0.92), (0.00, 0.00, 0.92)),
        ("Back",  (0.00,  4.65, 0.92), (0.00, 0.00, 0.92)),
    ]

    # 1. Clothed full-body turnaround (Short Side-Part Hair + Hair_Wisps + Base_Boxers)
    _set_wardrobe_visibility(ward, True)
    _set_hair_visibility(hair_obj, hair_wisps_obj, True)
    render_views_sheet(cam, full_views, os.path.join(out_dir, "01_turnaround_clothed.png"), res=(500, 720))

    # 2. Bare anatomical turnaround (shows sculpted pectorals, abs, back, glutes & baked normals)
    _set_wardrobe_visibility(ward, False)
    _set_hair_visibility(hair_obj, hair_wisps_obj, False)
    render_views_sheet(cam, full_views, os.path.join(out_dir, "02_turnaround_bare.png"), res=(500, 720))
    _set_wardrobe_visibility(ward, True)
    _set_hair_visibility(hair_obj, hair_wisps_obj, True)

    # 3. Expressive Face Close-up Sheet (Front, 3/4, Side, Back Hair Taper)
    face_views = [
        ("Portrait Front", (0.00, -0.82, 1.656), (0.00, 0.00, 1.648)),
        ("Portrait 3/4",   (0.48, -0.66, 1.656), (0.00, 0.00, 1.648)),
        ("Portrait Side",  (0.82,  0.00, 1.656), (0.00, 0.00, 1.648)),
        ("Hair Back",      (0.00,  0.84, 1.665), (0.00, 0.00, 1.655)),
    ]
    render_views_sheet(cam, face_views, os.path.join(out_dir, "03_face_closeup.png"), res=(520, 600))

    # 4. Facial Expression Sheet (Neutral, Smile, Surprise, Angry, Blink)
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = (420, 500)
    expr_poses = [
        ("Neutral",  "Pose_Neutral"),
        ("Smile",    "Pose_Smile"),
        ("Surprise", "Pose_Surprise"),
        ("Angry",    "Pose_Angry"),
        ("Blink",    "Pose_Blink"),
    ]
    tmp_paths, labels = [], []
    for idx, (lbl, pname) in enumerate(expr_poses):
        apply_pose(arm_obj, pname)
        _aim_camera(cam, (0.15, -0.68, 1.654), (0.00, -0.02, 1.648), lens=85.0)
        p = os.path.join(out_dir, f"_tmp_expr_{idx}.png")
        scene.render.filepath = p
        bpy.ops.render.render(write_still=True)
        tmp_paths.append(p)
        labels.append(lbl)
    _stitch_horizontal(tmp_paths, os.path.join(out_dir, "04_expressions.png"), labels=labels)
    reset_pose(arm_obj)

    # 5. Poses + All-Quad Topology Wireframe Sheet (Idle, Walk Stride, Wireframe Full, Wireframe Face)
    scene.render.resolution_x, scene.render.resolution_y = (500, 700)
    pw_paths, pw_labels = [], []

    apply_pose(arm_obj, "Pose_Idle_Natural")
    _aim_camera(cam, (2.20, -4.05, 0.92), (0.00, 0.00, 0.92), lens=85.0)
    p0 = os.path.join(out_dir, "_tmp_pw_0.png")
    scene.render.filepath = p0
    bpy.ops.render.render(write_still=True)
    pw_paths.append(p0); pw_labels.append("Pose: Idle")

    apply_pose(arm_obj, "Pose_Walk_Stride")
    _aim_camera(cam, (3.00, -3.55, 0.92), (0.00, 0.00, 0.92), lens=85.0)
    p1 = os.path.join(out_dir, "_tmp_pw_1.png")
    scene.render.filepath = p1
    bpy.ops.render.render(write_still=True)
    pw_paths.append(p1); pw_labels.append("Pose: Walk Stride")

    reset_pose(arm_obj)
    wire_clay_mat = bpy.data.materials.new("_TmpClayWire")
    wire_clay_mat.use_nodes = True
    bsdf = wire_clay_mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.72, 0.69, 0.66, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55

    wire_edge_mat = bpy.data.materials.new("_TmpWireEdge")
    wire_edge_mat.use_nodes = True
    wbsdf = wire_edge_mat.node_tree.nodes["Principled BSDF"]
    wbsdf.inputs["Base Color"].default_value = (0.06, 0.08, 0.14, 1.0)
    wbsdf.inputs["Roughness"].default_value = 0.4

    prev_body_mats = list(body_obj.data.materials)
    body_obj.data.materials.clear()
    body_obj.data.materials.append(wire_clay_mat)

    wire_copy = body_obj.copy()
    wire_copy.data = body_obj.data.copy()
    wire_copy.modifiers.clear()
    wmod = wire_copy.modifiers.new("WireOverlay", "WIREFRAME")
    wmod.thickness = 0.0012
    wmod.offset = 1.0
    wmod.use_replace = True
    wire_copy.data.materials.clear()
    wire_copy.data.materials.append(wire_edge_mat)
    bpy.context.scene.collection.objects.link(wire_copy)

    _set_wardrobe_visibility(ward, False)
    _set_hair_visibility(hair_obj, hair_wisps_obj, False)

    _aim_camera(cam, (0.00, -4.65, 0.92), (0.00, 0.00, 0.92), lens=85.0)
    p2 = os.path.join(out_dir, "_tmp_pw_2.png")
    scene.render.filepath = p2
    bpy.ops.render.render(write_still=True)
    pw_paths.append(p2); pw_labels.append("All-Quad Topology (Body)")

    wmod.thickness = 0.00045
    _aim_camera(cam, (0.30, -0.62, 1.658), (0.00, -0.01, 1.654), lens=85.0)
    p3 = os.path.join(out_dir, "_tmp_pw_3.png")
    scene.render.filepath = p3
    bpy.ops.render.render(write_still=True)
    pw_paths.append(p3); pw_labels.append("All-Quad Topology (Face)")

    bpy.data.objects.remove(wire_copy, do_unlink=True)
    body_obj.data.materials.clear()
    for m in prev_body_mats:
        body_obj.data.materials.append(m)
    bpy.data.materials.remove(wire_clay_mat)
    bpy.data.materials.remove(wire_edge_mat)
    _set_wardrobe_visibility(ward, True)
    _set_hair_visibility(hair_obj, hair_wisps_obj, True)

    _stitch_horizontal(pw_paths, os.path.join(out_dir, "05_poses_and_wireframe.png"), labels=pw_labels)

    # 6. Side-by-Side Proportion Comparison vs. Current Repo Model (`lobby_masculine.glb`)
    if ref_glb_path and os.path.exists(ref_glb_path):
        pre_objs = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=ref_glb_path)
        ref_objs = [o for o in bpy.data.objects if o not in pre_objs]
        keep_prefixes = (
            "body", "body_head", "underwear_boxers",
            "eyes_emerald", "brows_arched", "ears_round", "mouth_full", "nose_straight", "hair_sidepart",
        )
        ref_kept = []
        for o in ref_objs:
            if o.type == "ARMATURE":
                o.data.pose_position = "REST"
                o.animation_data_clear()
                o.rotation_mode = "XYZ"
                o.rotation_euler = (0.0, 0.0, 0.0)
            elif o.type == "MESH":
                keep = any(o.name == p or o.name.startswith(p + "~") or o.name.startswith(p + ".") for p in keep_prefixes)
                o.hide_render = not keep
                o.hide_viewport = not keep
                if keep:
                    ref_kept.append(o)
        bpy.context.view_layer.update()
        z_min_ref = min(
            ((m.matrix_world @ v.co).z for m in ref_kept for v in m.data.vertices),
            default=0.0,
        )
        ref_roots = [o for o in ref_objs if o.parent is None]
        for r in ref_roots:
            r.location.x = -0.86
            r.location.z -= z_min_ref
        arm_obj.location.x = +0.86
        bpy.context.view_layer.update()

        cmp_views = [
            ("Current Repo (L) vs New v2 (R) - Front", (0.00, -6.20, 0.92), (0.00, 0.00, 0.92)),
            ("Current Repo (L) vs New v2 (R) - Back",  (0.00,  6.20, 0.92), (0.00, 0.00, 0.92)),
        ]
        render_views_sheet(cam, cmp_views, os.path.join(out_dir, "06_proportion_compare.png"), res=(860, 720))

        arm_obj.location.x = 0.0
        for o in ref_objs:
            if o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        bpy.context.view_layer.update()

    # 7. Complete 8x5 Toggleable Facial Feature Variations Matrix (ALL 40 Alternatives!)
    prev_samples = scene.cycles.samples
    scene.cycles.samples = min(samples, 12)
    scene.render.resolution_x, scene.render.resolution_y = (300, 260)

    eye_color_alts = [
        (EYE_COLOR_SPECS[1][0], "Sapphire Blue"),
        (EYE_COLOR_SPECS[2][0], "Emerald Green"),
        (EYE_COLOR_SPECS[3][0], "Honey Amber"),
        (EYE_COLOR_SPECS[4][0], "Deep Espresso"),
        (EYE_COLOR_SPECS[5][0], "Silver Grey"),
    ]
    variant_rows_def = [
        ("1. EYE SHAPES / POSITIONS (Synchronized Body + Eyes + Lashes + Brows)",
         [(s[0], s[1]) for s in EYE_SHAPE_SPECS], (0.00, -0.40, 1.656), (0.00, -0.05, 1.654), 95.0, True),
        ("2. EYE COLORS (glTF 2.0 KHR_materials_variants - Default: Chestnut Hazel)",
         eye_color_alts, (0.00, -0.37, 1.655), (0.00, -0.06, 1.654), 100.0, True),
        ("3. MOUTH SHAPES (Slit-Preserving Morph Targets - Jaw & Smile Safe)",
         [(s[0], s[1]) for s in MOUTH_SHAPE_SPECS], (0.03, -0.37, 1.594), (0.00, -0.06, 1.594), 100.0, True),
        ("4. EYEBROWS (BVH-Snapped Morph Targets on Feathered 3D Brows)",
         [(s[0], s[1]) for s in BROW_SHAPE_SPECS], (0.00, -0.40, 1.670), (0.00, -0.05, 1.668), 95.0, True),
        ("5. NOSES (Seamless 3/4 Profile Morph Targets)",
         [(s[0], s[1]) for s in NOSE_SHAPE_SPECS], (0.30, -0.26, 1.632), (0.00, -0.06, 1.630), 95.0, True),
        ("6. JAWLINES & CHINS (Seamless Mandible & Chin Contour Morphs)",
         [(s[0], s[1]) for s in JAW_SHAPE_SPECS], (0.16, -0.62, 1.615), (0.00, -0.02, 1.610), 85.0, True),
        ("7. EARS (Exact 3D Pinna Morph Targets incl. Elven Ears - Visible With Hair)",
         [(s[0], s[1]) for s in EAR_SHAPE_SPECS], (0.32, -0.34, 1.650), (0.050, 0.018, 1.648), 85.0, True),
    ]
    if facial_hair is not None:
        variant_rows_def.append((
            "8. FACIAL HAIR (5 Toggleable Meshes - Jaw/Mouth Morph & Expression Synced)",
            [(s[0], s[1]) for s in FACIAL_HAIR_SPECS], (0.24, -0.76, 1.588), (0.00, -0.02, 1.572), 85.0, True,
        ))

    grid_rows = []
    for r_i, (title, items, cpos, ctgt, lens, show_hair) in enumerate(variant_rows_def):
        _set_hair_visibility(hair_obj, hair_wisps_obj, show_hair)
        _aim_camera(cam, cpos, ctgt, lens=lens)
        cells = []
        for c_i, (vname, lbl) in enumerate(items):
            reset_facial_variants(body_obj, feat, eye_mats=eye_mats, facial_hair=facial_hair)
            apply_facial_variant(body_obj, feat, vname, 1.0, eye_mats=eye_mats, facial_hair=facial_hair)
            bpy.context.view_layer.update()
            p = os.path.join(out_dir, f"_tmp_var_{r_i}_{c_i}.png")
            scene.render.filepath = p
            bpy.ops.render.render(write_still=True)
            cells.append((p, lbl))
        grid_rows.append((title, cells))

    reset_facial_variants(body_obj, feat, eye_mats=eye_mats, facial_hair=facial_hair)
    _set_hair_visibility(hair_obj, hair_wisps_obj, True)
    _stitch_grid(grid_rows, os.path.join(out_dir, "07_facial_variants.png"))

    # 8. Mixed Custom Facial Combinations Actively Performing Expression Animations (covering ALL 40 variants!)
    scene.cycles.samples = samples
    scene.render.resolution_x, scene.render.resolution_y = (420, 500)
    animated_combos = [
        ("Custom A: Smile + Stubble", "Pose_Smile", [
            "EyeShape_01_HunterSharp", "EyeColor_02_EmeraldGreen", "Mouth_03_WideConfident",
            "Brow_02_AngledDefined", "Nose_01_ClassicStraight", "Jaw_01_ChiseledSquare",
            "Ear_01_PetiteTucked", "FacialHair_01_Stubble",
        ]),
        ("Custom B: Surprise + Goatee", "Pose_Surprise", [
            "EyeShape_02_OpenExpressive", "EyeColor_01_SapphireBlue", "Mouth_01_FullDefined",
            "Brow_05_SoftArched", "Nose_03_BroadAthletic", "Jaw_02_StrongBroad",
            "Ear_02_FullSoftLobe", "FacialHair_05_Goatee",
        ]),
        ("Custom C: Angry + Short Beard", "Pose_Angry", [
            "EyeShape_03_DeepHooded", "EyeColor_03_HoneyAmber", "Mouth_04_FirmTrim",
            "Brow_01_StraightStrong", "Nose_02_StrongAquiline", "Jaw_03_TaperedAthletic",
            "Ear_03_SlenderHigh", "FacialHair_02_ShortBeard",
        ]),
        ("Custom D: Blink + Long Beard", "Pose_Blink", [
            "EyeShape_04_WideBalanced", "EyeColor_05_SilverGrey", "Mouth_02_ClassicSculpted",
            "Brow_03_ThickRugged", "Nose_04_RefinedNarrow", "Jaw_04_SoftOval",
            "Ear_04_SubtleFlared", "FacialHair_03_LongBeard",
        ]),
        ("Custom E: Elven Smile + Mustache", "Pose_Smile", [
            "EyeShape_05_SoftWarm", "EyeColor_04_DeepEspresso", "Mouth_05_SoftRelaxed",
            "Brow_04_TrimClean", "Nose_05_ShortUpturned", "Jaw_05_LongAngular",
            "Ear_05_ElvenPointed", "FacialHair_04_Mustache",
        ]),
    ]
    anim_paths, anim_labels = [], []
    for idx, (lbl, pname, vlist) in enumerate(animated_combos):
        reset_facial_variants(body_obj, feat, eye_mats=eye_mats, facial_hair=facial_hair)
        for vn in vlist:
            apply_facial_variant(body_obj, feat, vn, 1.0, eye_mats=eye_mats, facial_hair=facial_hair)
        apply_pose(arm_obj, pname)
        _aim_camera(cam, (0.16, -0.78, 1.632), (0.00, -0.02, 1.615), lens=85.0)
        p = os.path.join(out_dir, f"_tmp_vanim_{idx}.png")
        scene.render.filepath = p
        bpy.ops.render.render(write_still=True)
        anim_paths.append(p)
        anim_labels.append(lbl)

    reset_pose(arm_obj)
    reset_facial_variants(body_obj, feat, eye_mats=eye_mats, facial_hair=facial_hair)
    _stitch_horizontal(anim_paths, os.path.join(out_dir, "08_variants_animated.png"), labels=anim_labels)

    # 9. Dedicated High-Detail Facial Hair Showcase (3/4 Neutral, Side Profile & Open-Mouth Surprise Rig Test)
    if facial_hair is not None:
        scene.cycles.samples = min(samples, 16)
        scene.render.resolution_x, scene.render.resolution_y = (340, 380)
        fh_rows_def = [
            ("FACIAL HAIR - 3/4 PORTRAIT (NEUTRAL)", "Pose_Neutral",
             (0.32, -0.78, 1.608), (0.00, -0.02, 1.592), 85.0),
            ("FACIAL HAIR - SIDE PROFILE (JAWLINE, LIP & CHEST FIT)", "Pose_Neutral",
             (0.84, -0.04, 1.604), (0.00, -0.02, 1.590), 85.0),
            ("FACIAL HAIR - OPEN-MOUTH SURPRISE (JAW & LIP RIG DEFORMATION)", "Pose_Surprise",
             (0.20, -0.80, 1.604), (0.00, -0.02, 1.588), 85.0),
        ]
        fh_grid = []
        for r_i, (r_title, pose_nm, cpos, ctgt, lens) in enumerate(fh_rows_def):
            _aim_camera(cam, cpos, ctgt, lens=lens)
            cells = []
            for c_i, (vname, lbl) in enumerate(FACIAL_HAIR_SPECS):
                reset_facial_variants(body_obj, feat, eye_mats=eye_mats, facial_hair=facial_hair)
                apply_facial_variant(body_obj, feat, vname, 1.0, eye_mats=eye_mats, facial_hair=facial_hair)
                apply_pose(arm_obj, pose_nm)
                p = os.path.join(out_dir, f"_tmp_fh_{r_i}_{c_i}.png")
                scene.render.filepath = p
                bpy.ops.render.render(write_still=True)
                cells.append((p, lbl))
            fh_grid.append((r_title, cells))
        reset_pose(arm_obj)
        reset_facial_variants(body_obj, feat, eye_mats=eye_mats, facial_hair=facial_hair)
        _stitch_grid(fh_grid, os.path.join(out_dir, "09_facial_hair_showcase.png"))

    # 10 & 11. All 25 Multiplayer Lobby Animations Showcase (Locomotion/Air/Sit/Talk + All 15 Emotes!)
    render_lobby_animation_sheets(arm_obj, out_dir, samples=min(samples, 12))

    # 12 & 13. 5 Detailed Toggleable Shirts Showcase & Extreme Animation Stress Matrix!
    if shirts is not None:
        render_shirt_showcase_sheets(arm_obj, shirts, ward, out_dir, samples=min(samples, 14))

    # 14 & 15. 5 Detailed Toggleable Pants Showcase & Extreme Lower-Body Animation Stress Matrix!
    if pants is not None:
        render_pants_showcase_sheets(arm_obj, pants, ward, out_dir, samples=min(samples, 14))

    # 16 & 17. 5 Detailed Toggleable Footwear Showcase & Extreme Foot/Ankle/Toe Animation Stress Matrix!
    if footwear is not None:
        render_footwear_showcase_sheets(arm_obj, footwear, ward, out_dir, samples=min(samples, 14))
    scene.cycles.samples = prev_samples


def render_lobby_animation_sheets(arm_obj, out_dir, samples=12):
    """Render sheets 10 (locomotion/air/sit/talk) and 11 (all 15 standard/unlockable/pet emotes)."""
    if "idle" not in bpy.data.actions:
        return
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        cam, _ = setup_studio_scene(samples=samples, exposure=0.02)
    prev_samples = scene.cycles.samples
    scene.cycles.samples = samples
    scene.render.resolution_x, scene.render.resolution_y = (300, 400)
    scene.render.fps = 30
    scene.render.fps_base = 1.0

    def _render_anim_grid(row_defs, out_name):
        grid = []
        for r_i, (r_title, specs) in enumerate(row_defs):
            cells = []
            for c_i, (aname, fr, lbl, cpos, ctgt, lens) in enumerate(specs):
                act = bpy.data.actions.get(aname)
                if act is None:
                    continue
                arm_obj.animation_data_create()
                arm_obj.animation_data.action = act
                scene.frame_set(fr)
                bpy.context.view_layer.update()
                _aim_camera(cam, cpos, ctgt, lens=lens)
                p = os.path.join(out_dir, f"_tmp_lob_{out_name}_{r_i}_{c_i}.png")
                scene.render.filepath = p
                bpy.ops.render.render(write_still=True)
                cells.append((p, lbl))
            if cells:
                grid.append((r_title, cells))
        if grid:
            _stitch_grid(grid, os.path.join(out_dir, out_name))

    cam_front = ((0.44, -3.45, 1.12), (0.00, 0.00, 0.92), 55.0)
    cam_tall  = ((0.48, -3.85, 1.22), (0.00, 0.00, 1.02), 52.0)
    cam_side  = ((2.70, -2.05, 1.08), (0.00, 0.00, 0.92), 55.0)
    cam_low   = ((1.42, -2.60, 0.94), (0.00, -0.05, 0.66), 55.0)
    cam_mid   = ((0.38, -1.95, 1.32), (0.00, 0.00, 1.24), 60.0)

    loco_rows = [
        ("CORE LOCOMOTION & GAITS (30 FPS SEAMLESS LOOPS)", [
            ("idle",        24, "idle (90f loop)",       *cam_front),
            ("walk",         1, "walk (28f loop)",       *cam_side),
            ("run",          6, "run (20f loop)",        *cam_side),
            ("sprint",       5, "sprint (16f loop)",     *cam_side),
            ("crouch_idle", 16, "crouch_idle (48f)",     *cam_low),
        ]),
        ("CROUCH, AIR, CASINO SIT & CONVERSATION", [
            ("crouch_walk",  9, "crouch_walk (32f)",     *cam_side),
            ("jump",        14, "jump (27f)",            *cam_side),
            ("fall",        11, "fall (20f loop)",       *cam_front),
            ("sit",         35, "sit (120f casino)",     *cam_low),
            ("talk",        52, "talk (120f visemes)",   *cam_mid),
        ]),
    ]
    emote_rows = [
        ("STANDARD LOBBY EMOTES (1/2)", [
            ("emote_wave",     18, "emote_wave (66f)",     *cam_front),
            ("emote_laugh",    26, "emote_laugh (48f)",    *cam_front),
            ("emote_cheer",    12, "emote_cheer (60f)",    *cam_tall),
            ("emote_surprise", 16, "emote_surprise (36f)", *cam_front),
            ("emote_cry",      24, "emote_cry (60f)",      *cam_front),
        ]),
        ("STANDARD & UNLOCKABLE PRIZE-COUNTER EMOTES", [
            ("emote_angry",     24, "emote_angry (48f)",     *cam_front),
            ("emote_dance",     22, "emote_dance (120f)",    *cam_front),
            ("emote_fingergun", 15, "emote_fingergun (66f)", *cam_front),
            ("emote_ballet",    50, "emote_ballet (120f)",   *cam_tall),
            ("emote_dap",       31, "emote_dap (72f)",       *cam_front),
        ]),
        ("VOICE-LINE UNLOCKABLES & PET INTERACTIONS", [
            ("emote_bruh",     18, "emote_bruh (60f)",     *cam_front),
            ("emote_tacobell", 40, "emote_tacobell (60f)", *cam_front),
            ("emote_sixseven", 24, "emote_sixseven (66f)", *cam_front),
            ("emote_pet",      32, "emote_pet (78f)",      *cam_low),
            ("emote_feed",     34, "emote_feed (72f)",     *cam_low),
        ]),
    ]
    _render_anim_grid(loco_rows, "10_lobby_animations_locomotion.png")
    _render_anim_grid(emote_rows, "11_lobby_animations_emotes.png")

    if arm_obj.animation_data:
        arm_obj.animation_data.action = None
    scene.frame_set(1)
    reset_pose(arm_obj)
    scene.cycles.samples = prev_samples


def render_shirt_showcase_sheets(arm_obj, shirts, ward, out_dir, samples=14):
    """Render sheets 12 (5 detailed masculine shirts front 3/4, back 3/4 & detail closeup) and 13 (5x5 animation stress matrix)."""
    from .shirts_mesh import SHIRT_SPECS, set_active_shirt
    if shirts is None:
        return
    os.makedirs(out_dir, exist_ok=True)
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        cam, _ = setup_studio_scene(samples=samples, exposure=0.02)
    prev_samples = scene.cycles.samples
    scene.cycles.samples = samples
    scene.render.fps = 30
    scene.render.fps_base = 1.0

    # Keep Base_Boxers visible beneath all 5 masculine shirts!
    boxers = ward.get("boxers") if ward else None
    prev_box = (boxers.hide_viewport, boxers.hide_render) if boxers else None
    if boxers is not None:
        boxers.hide_viewport = False
        boxers.hide_render = False

    # --- Sheet 12: 3x5 Detailed Shirts Showcase (Idle Front 3/4, Idle Back 3/4, Upper Torso Detail Close-Up) ---
    scene.render.resolution_x, scene.render.resolution_y = (340, 440)
    showcase_rows = [
        ("5 DETAILED SHIRTS - FRONT 3/4 (NATURAL IDLE POSE)",
         "idle", 24, (0.74, -2.20, 1.32), (0.00, 0.00, 1.22), 68.0),
        ("5 DETAILED SHIRTS - BACK 3/4 (HOOD, YOKE, SLEEVES & HEM FIT)",
         "idle", 24, (-0.84, +2.15, 1.34), (0.00, 0.00, 1.23), 68.0),
        ("5 DETAILED SHIRTS - UPPER TORSO DETAIL CLOSE-UP (COLLARS, BUTTONS, POCKETS, CUFFS)",
         "idle", 24, (0.30, -1.28, 1.35), (0.00, -0.02, 1.30), 78.0),
    ]
    grid_12 = []
    for r_i, (r_title, aname, fr, cpos, ctgt, lens) in enumerate(showcase_rows):
        act = bpy.data.actions.get(aname)
        if act is not None:
            arm_obj.animation_data_create()
            arm_obj.animation_data.action = act
            scene.frame_set(fr)
            bpy.context.view_layer.update()
        _aim_camera(cam, cpos, ctgt, lens=lens)
        cells = []
        for c_i, (sname, lbl) in enumerate(SHIRT_SPECS):
            set_active_shirt(shirts, sname)
            p = os.path.join(out_dir, f"_tmp_sh12_{r_i}_{c_i}.png")
            scene.render.filepath = p
            bpy.ops.render.render(write_still=True)
            cells.append((p, lbl))
        grid_12.append((r_title, cells))
    _stitch_grid(grid_12, os.path.join(out_dir, "12_shirts_showcase.png"))

    # --- Sheet 13: 5x5 Extreme Animation Stress-Test Matrix (All 5 Shirts x 5 Extreme Animation States) ---
    scene.cycles.samples = min(samples, 10)
    scene.render.resolution_x, scene.render.resolution_y = (300, 380)
    stress_rows = [
        ("SPRINT (DEEP LEAN, PUMPING ELBOWS & STRIDE)",
         "sprint", 5, (2.10, -1.90, 1.15), (0.00, 0.00, 1.02), 58.0),
        ("EMOTE_CHEER (OVERHEAD ARMS 160 DEG - ARMPIT & SHOULDER STRESS)",
         "emote_cheer", 12, (0.52, -3.15, 1.32), (0.00, 0.00, 1.18), 56.0),
        ("EMOTE_CRY (HUNCHED TORSO & CROSSED ELBOWS 130 DEG - CHEST & SLEEVE STRESS)",
         "emote_cry", 24, (0.46, -2.50, 1.30), (0.00, 0.00, 1.18), 62.0),
        ("CASINO SIT (SEATED POSTURE & TABLE-RAIL FOREARMS - HEM & ELBOW STRESS)",
         "sit", 35, (1.12, -2.30, 1.02), (0.00, -0.04, 0.84), 58.0),
        ("EMOTE_PET (DEEP CROUCH SQUAT & FORWARD REACH - WAIST, HEM & SHOULDER STRESS)",
         "emote_pet", 32, (1.22, -2.25, 0.94), (0.00, -0.04, 0.72), 58.0),
    ]
    grid_13 = []
    for r_i, (r_title, aname, fr, cpos, ctgt, lens) in enumerate(stress_rows):
        act = bpy.data.actions.get(aname)
        if act is None:
            continue
        arm_obj.animation_data_create()
        arm_obj.animation_data.action = act
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        _aim_camera(cam, cpos, ctgt, lens=lens)
        cells = []
        for c_i, (sname, lbl) in enumerate(SHIRT_SPECS):
            set_active_shirt(shirts, sname)
            p = os.path.join(out_dir, f"_tmp_sh13_{r_i}_{c_i}.png")
            scene.render.filepath = p
            bpy.ops.render.render(write_still=True)
            cells.append((p, lbl))
        grid_13.append((r_title, cells))
    _stitch_grid(grid_13, os.path.join(out_dir, "13_shirts_animations.png"))

    # Restore clean default state (all shirts hidden, Base_Boxers restored, rest T-pose)
    set_active_shirt(shirts, None)
    if boxers is not None and prev_box is not None:
        boxers.hide_viewport, boxers.hide_render = prev_box
    if arm_obj.animation_data:
        arm_obj.animation_data.action = None
    scene.frame_set(1)
    reset_pose(arm_obj)
    scene.cycles.samples = prev_samples


def render_pants_showcase_sheets(arm_obj, pants, ward, out_dir, samples=14):
    """Render sheets 14 (5 detailed masculine pants front 3/4, back 3/4 & detail closeup) and 15 (5x5 animation stress matrix)."""
    from .pants_mesh import PANTS_SPECS, set_active_pants
    if pants is None:
        return
    os.makedirs(out_dir, exist_ok=True)
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        cam, _ = setup_studio_scene(samples=samples, exposure=0.02)
    prev_samples = scene.cycles.samples
    scene.cycles.samples = samples
    scene.render.fps = 30
    scene.render.fps_base = 1.0

    # Hide Base_Boxers while displaying outer pants so waistbands & legs render cleanly!
    boxers = ward.get("boxers") if ward else None
    prev_box = (boxers.hide_viewport, boxers.hide_render) if boxers else None
    if boxers is not None:
        boxers.hide_viewport = True
        boxers.hide_render = True

    # --- Sheet 14: 3x5 Detailed Pants Showcase (Idle Front 3/4, Idle Back 3/4, Waist/Pockets/Hardware Close-Up) ---
    scene.render.resolution_x, scene.render.resolution_y = (340, 440)
    showcase_rows = [
        ("5 DETAILED PANTS - FRONT 3/4 (NATURAL IDLE POSE)",
         "idle", 24, (0.88, -2.72, 0.66), (0.00, 0.00, 0.59), 58.0),
        ("5 DETAILED PANTS - BACK 3/4 (REAR POCKETS, SEAT, CALF & CUFF FIT)",
         "idle", 24, (-0.94, +2.68, 0.66), (0.00, 0.00, 0.59), 58.0),
        ("5 DETAILED PANTS - WAIST, POCKETS & HARDWARE CLOSE-UP (LOOPS, BUTTONS, CARGO, DRAWSTRINGS)",
         "idle", 24, (0.62, -1.52, 0.92), (0.00, -0.02, 0.84), 70.0),
    ]
    grid_14 = []
    for r_i, (r_title, aname, fr, cpos, ctgt, lens) in enumerate(showcase_rows):
        act = bpy.data.actions.get(aname)
        if act is not None:
            arm_obj.animation_data_create()
            arm_obj.animation_data.action = act
            scene.frame_set(fr)
            bpy.context.view_layer.update()
        _aim_camera(cam, cpos, ctgt, lens=lens)
        cells = []
        for c_i, (pname, lbl) in enumerate(PANTS_SPECS):
            set_active_pants(pants, pname)
            p = os.path.join(out_dir, f"_tmp_pt14_{r_i}_{c_i}.png")
            scene.render.filepath = p
            bpy.ops.render.render(write_still=True)
            cells.append((p, lbl))
        grid_14.append((r_title, cells))
    _stitch_grid(grid_14, os.path.join(out_dir, "14_pants_showcase.png"))

    # --- Sheet 15: 5x5 Extreme Lower-Body Animation Stress-Test Matrix (All 5 Pants x 5 Extreme Animations) ---
    scene.cycles.samples = min(samples, 10)
    scene.render.resolution_x, scene.render.resolution_y = (300, 380)
    stress_rows = [
        ("SPRINT (DEEP STRIDE, HIP FLEXION & REAR LEG EXTENSION)",
         "sprint", 5, (2.20, -1.92, 0.92), (0.00, 0.00, 0.76), 54.0),
        ("CROUCH_IDLE (DEEP 120 DEG KNEE & HIP FLEXION SQUAT)",
         "crouch_idle", 13, (1.45, -2.08, 0.76), (0.00, 0.00, 0.60), 56.0),
        ("CASINO SIT (SEATED 90 DEG HIP, SEAT & KNEE FLEXION)",
         "sit", 35, (1.35, -2.20, 0.88), (0.00, -0.04, 0.68), 56.0),
        ("EMOTE_BALLET (HIGH PASSE LEG LIFT & ABDUCTION - GROIN & INNER-THIGH STRESS)",
         "emote_ballet", 45, (1.75, -2.28, 0.96), (0.00, 0.00, 0.78), 54.0),
        ("EMOTE_PET (DEEP ASYMMETRIC CROUCH-SQUAT - MAX KNEE & ANKLE STRESS)",
         "emote_pet", 32, (1.40, -2.14, 0.75), (0.00, -0.04, 0.58), 56.0),
    ]
    grid_15 = []
    for r_i, (r_title, aname, fr, cpos, ctgt, lens) in enumerate(stress_rows):
        act = bpy.data.actions.get(aname)
        if act is None:
            continue
        arm_obj.animation_data_create()
        arm_obj.animation_data.action = act
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        _aim_camera(cam, cpos, ctgt, lens=lens)
        cells = []
        for c_i, (pname, lbl) in enumerate(PANTS_SPECS):
            set_active_pants(pants, pname)
            p = os.path.join(out_dir, f"_tmp_pt15_{r_i}_{c_i}.png")
            scene.render.filepath = p
            bpy.ops.render.render(write_still=True)
            cells.append((p, lbl))
        grid_15.append((r_title, cells))
    _stitch_grid(grid_15, os.path.join(out_dir, "15_pants_animations.png"))

    # Restore clean default state (all pants hidden, Base_Boxers restored, rest T-pose)
    set_active_pants(pants, None)
    if boxers is not None and prev_box is not None:
        boxers.hide_viewport, boxers.hide_render = prev_box
    if arm_obj.animation_data:
        arm_obj.animation_data.action = None
    scene.frame_set(1)
    reset_pose(arm_obj)
    scene.cycles.samples = prev_samples


def render_footwear_showcase_sheets(arm_obj, footwear, ward, out_dir, samples=14):
    """Render sheets 16 (5 detailed masculine footwear Front 3/4, Side Profile & Back 3/4) and 17 (5x5 animation stress matrix)."""
    from .footwear_mesh import FOOTWEAR_SPECS, set_active_footwear
    if footwear is None:
        return
    os.makedirs(out_dir, exist_ok=True)
    scene = bpy.context.scene
    cam = scene.camera
    if cam is None:
        cam, _ = setup_studio_scene(samples=samples, exposure=0.02)
    prev_samples = scene.cycles.samples
    scene.cycles.samples = samples
    scene.render.fps = 30
    scene.render.fps_base = 1.0

    # --- Sheet 16: 3x5 Detailed Footwear Showcase (Front 3/4 Close-Up, Side Profile, Back 3/4 Close-Up) ---
    scene.render.resolution_x, scene.render.resolution_y = (340, 360)
    showcase_rows = [
        ("5 DETAILED FOOTWEAR - FRONT 3/4 CLOSE-UP (NATURAL IDLE POSE)",
         "idle", 24, (0.42, -0.59, 0.27), (0.00, -0.02, 0.065), 62.0),
        ("5 DETAILED FOOTWEAR - SIDE PROFILE (LAST SILHOUETTE, SOLE, HEEL & SHAFT FIT)",
         "idle", 24, (0.74, -0.04, 0.15), (0.00, -0.02, 0.065), 60.0),
        ("5 DETAILED FOOTWEAR - BACK 3/4 CLOSE-UP (HEEL COUNTERS, PULL-TABS, BADGES & SLING)",
         "idle", 24, (-0.40, +0.59, 0.26), (0.00, 0.01, 0.075), 62.0),
    ]
    grid_16 = []
    for r_i, (r_title, aname, fr, cpos, ctgt, lens) in enumerate(showcase_rows):
        act = bpy.data.actions.get(aname)
        if act is not None:
            arm_obj.animation_data_create()
            arm_obj.animation_data.action = act
            scene.frame_set(fr)
            bpy.context.view_layer.update()
        _aim_camera(cam, cpos, ctgt, lens=lens)
        cells = []
        for c_i, (fname, lbl) in enumerate(FOOTWEAR_SPECS):
            set_active_footwear(footwear, fname)
            p = os.path.join(out_dir, f"_tmp_fw16_{r_i}_{c_i}.png")
            scene.render.filepath = p
            bpy.ops.render.render(write_still=True)
            cells.append((p, lbl))
        grid_16.append((r_title, cells))
    _stitch_grid(grid_16, os.path.join(out_dir, "16_footwear_showcase.png"))

    # --- Sheet 17: 5x5 Extreme Foot/Ankle/Toe Animation Stress-Test Matrix ---
    scene.cycles.samples = min(samples, 10)
    scene.render.resolution_x, scene.render.resolution_y = (300, 320)
    stress_rows = [
        ("SPRINT (57 DEG ANKLE & 46 DEG TOE PUSH-OFF STRESS)",
         "sprint", 2, (1.28, -0.48, 0.32), (0.00, 0.02, 0.19), 56.0),
        ("CROUCH_WALK (55 DEG DEEP ANKLE DORSIFLEXION CREASE)",
         "crouch_walk", 9, (1.06, -0.66, 0.26), (0.00, 0.00, 0.15), 58.0),
        ("CASINO SIT (SEATED ANKLE & HEEL POISE)",
         "sit", 35, (0.84, -1.02, 0.28), (0.00, -0.24, 0.13), 60.0),
        ("EMOTE_BALLET (EN POINTE 49 DEG PLANTARFLEXION & 48 DEG TOE BEND)",
         "emote_ballet", 41, (1.04, -0.84, 0.38), (0.00, 0.00, 0.26), 54.0),
        ("EMOTE_PET (DEEP CROUCH-SQUAT 48 DEG REAR TOE FLEX)",
         "emote_pet", 11, (1.04, -0.66, 0.26), (0.00, -0.02, 0.15), 58.0),
    ]
    grid_17 = []
    for r_i, (r_title, aname, fr, cpos, ctgt, lens) in enumerate(stress_rows):
        act = bpy.data.actions.get(aname)
        if act is None:
            continue
        arm_obj.animation_data_create()
        arm_obj.animation_data.action = act
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        _aim_camera(cam, cpos, ctgt, lens=lens)
        cells = []
        for c_i, (fname, lbl) in enumerate(FOOTWEAR_SPECS):
            set_active_footwear(footwear, fname)
            p = os.path.join(out_dir, f"_tmp_fw17_{r_i}_{c_i}.png")
            scene.render.filepath = p
            bpy.ops.render.render(write_still=True)
            cells.append((p, lbl))
        grid_17.append((r_title, cells))
    _stitch_grid(grid_17, os.path.join(out_dir, "17_footwear_animations.png"))

    # Restore clean default state (all footwear hidden, rest T-pose)
    set_active_footwear(footwear, None)
    if arm_obj.animation_data:
        arm_obj.animation_data.action = None
    scene.frame_set(1)
    reset_pose(arm_obj)
    scene.cycles.samples = prev_samples


