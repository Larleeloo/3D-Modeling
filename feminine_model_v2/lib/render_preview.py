"""Studio Cycles showcase and verification sheet renderer for feminine_model_v2.

Produces clean, consistently lit multi-panel PNG showcase sheets:
  01_turnaround_clothed.png    - Front, 3/4, Side, Back with Hair + Base Athletic Layer
  02_turnaround_bare.png       - Front, 3/4, Side, Back bare anatomy (showing baked normal detail)
  03_face_closeup.png          - Front, 3/4, Profile portraits with hair + tight face detail
  04_expressions.png           - Neutral, Smile, Surprise, Angry, Blink facial rig showcase
  05_poses_and_wireframe.png   - Idle, Walk Stride, Full-Body & Face All-Quad Wireframe overlay
  06_proportion_compare.png    - Side-by-side silhouette comparison vs. original repo model
"""

import math
import os
import bpy
from mathutils import Vector
from PIL import Image, ImageDraw

from .rigging import apply_pose, reset_pose


def setup_studio_scene(samples=32, exposure=0.02):
    """Configure Cycles CPU studio lighting (with OIDN disabled for headless Linux builds)."""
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

    # Remove old studio lights/camera if present
    studio_col = bpy.data.collections.get("Studio")
    if studio_col is None:
        studio_col = bpy.data.collections.new("Studio")
        scene.collection.children.link(studio_col)
    for o in list(studio_col.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    # Clean neutral charcoal-blue studio environment
    if scene.world is None:
        scene.world = bpy.data.worlds.new("StudioWorld")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.14, 0.155, 0.195, 1.0)
        bg.inputs["Strength"].default_value = 0.50

    # Balanced 3-point softbox lighting + crisp subtle eye catchlight (sculptural shading, zero blowout!)
    lights_spec = [
        ("Studio_Key",      ( 1.65, -2.35, 2.25), (58, 0,   32), 205, (1.00, 0.96, 0.91), 1.65),
        ("Studio_Fill",     (-2.00, -1.85, 1.35), (76, 0,  -46),  72, (0.86, 0.92, 1.00), 2.30),
        ("Studio_Rim",      (-1.25,  2.45, 2.15), (62, 0, -152), 165, (0.94, 0.97, 1.00), 1.90),
        ("Studio_RimR",     ( 1.45,  2.15, 1.75), (68, 0,  148),  90, (1.00, 0.94, 0.90), 1.65),
        ("Studio_EyeCatch", ( 0.24, -1.10, 1.72), (82, 0,   12),  14, (1.00, 1.00, 1.00), 0.18),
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
            # Subtle dark pill badge at bottom-left of each panel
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


def render_views_sheet(cam, views, out_path, res=(500, 720), lens=85.0):
    """Render a list of (label, cam_pos, cam_target) tuples and stitch horizontally."""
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
    for obj in ward.values():
        obj.hide_render = not visible
        obj.hide_viewport = not visible


def render_all_showcase_sheets(arm_obj, body_obj, feat, hair_obj, ward, out_dir,
                               ref_glb_path=None, samples=32):
    """Render all 6 studio showcase & verification sheets into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    cam, _ = setup_studio_scene(samples=samples, exposure=0.02)
    reset_pose(arm_obj)

    full_views = [
        ("Front", (0.00, -4.30, 0.86), (0.00, 0.00, 0.86)),
        ("3/4",   (2.75, -3.25, 0.86), (0.00, 0.00, 0.86)),
        ("Side",  (4.30,  0.00, 0.86), (0.00, 0.00, 0.86)),
        ("Back",  (0.00,  4.30, 0.86), (0.00, 0.00, 0.86)),
    ]

    # 1. Clothed full-body turnaround (Hair + Base Athletic Layer)
    _set_wardrobe_visibility(ward, True)
    hair_obj.hide_render = False
    render_views_sheet(
        cam, full_views, os.path.join(out_dir, "01_turnaround_clothed.png"),
        res=(500, 720),
    )

    # 2. Bare anatomical turnaround (proves clean seamless anatomy & baked normal detail)
    _set_wardrobe_visibility(ward, False)
    hair_obj.hide_render = True
    render_views_sheet(
        cam, full_views, os.path.join(out_dir, "02_turnaround_bare.png"),
        res=(500, 720),
    )
    _set_wardrobe_visibility(ward, True)
    hair_obj.hide_render = False

    # 3. Expressive Face Close-up Sheet (Front, 3/4, Side, Back Hair)
    face_views = [
        ("Portrait Front", (0.00, -0.76, 1.560), (0.00, 0.00, 1.552)),
        ("Portrait 3/4",   (0.45, -0.62, 1.560), (0.00, 0.00, 1.552)),
        ("Portrait Side",  (0.76,  0.00, 1.560), (0.00, 0.00, 1.552)),
        ("Hair Back",      (0.00,  0.80, 1.510), (0.00, 0.00, 1.495)),
    ]
    render_views_sheet(
        cam, face_views, os.path.join(out_dir, "03_face_closeup.png"),
        res=(520, 600),
    )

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
        _aim_camera(cam, (0.14, -0.64, 1.565), (0.00, -0.02, 1.560), lens=85.0)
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

    # 5a. Natural Idle Pose (3/4 view)
    apply_pose(arm_obj, "Pose_Idle_Natural")
    _aim_camera(cam, (2.05, -3.75, 0.86), (0.00, 0.00, 0.86), lens=85.0)
    p0 = os.path.join(out_dir, "_tmp_pw_0.png")
    scene.render.filepath = p0
    bpy.ops.render.render(write_still=True)
    pw_paths.append(p0); pw_labels.append("Pose: Idle")

    # 5b. Walk Stride Pose (3/4 view)
    apply_pose(arm_obj, "Pose_Walk_Stride")
    _aim_camera(cam, (2.75, -3.25, 0.86), (0.00, 0.00, 0.86), lens=85.0)
    p1 = os.path.join(out_dir, "_tmp_pw_1.png")
    scene.render.filepath = p1
    bpy.ops.render.render(write_still=True)
    pw_paths.append(p1); pw_labels.append("Pose: Walk Stride")

    # 5c & 5d. Clean Clay + Crisp Quad Wireframe Overlay (Rest T-Pose)
    reset_pose(arm_obj)
    wire_clay_mat = bpy.data.materials.new("_TmpClayWire")
    wire_clay_mat.use_nodes = True
    nt = wire_clay_mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.72, 0.69, 0.66, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55

    wire_edge_mat = bpy.data.materials.new("_TmpWireEdge")
    wire_edge_mat.use_nodes = True
    wbsdf = wire_edge_mat.node_tree.nodes["Principled BSDF"]
    wbsdf.inputs["Base Color"].default_value = (0.06, 0.08, 0.14, 1.0)
    wbsdf.inputs["Roughness"].default_value = 0.4

    # Create temporary wireframe cage overlay on Body (using Wireframe modifier on a copy so real Body stays untouched!)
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
    hair_obj.hide_render = True

    _aim_camera(cam, (0.00, -4.30, 0.86), (0.00, 0.00, 0.86), lens=85.0)
    p2 = os.path.join(out_dir, "_tmp_pw_2.png")
    scene.render.filepath = p2
    bpy.ops.render.render(write_still=True)
    pw_paths.append(p2); pw_labels.append("All-Quad Topology (Body)")

    # Thinner crisp wireframe for tight face close-up!
    wmod.thickness = 0.00045
    _aim_camera(cam, (0.28, -0.58, 1.572), (0.00, -0.01, 1.568), lens=85.0)
    p3 = os.path.join(out_dir, "_tmp_pw_3.png")
    scene.render.filepath = p3
    bpy.ops.render.render(write_still=True)
    pw_paths.append(p3); pw_labels.append("All-Quad Topology (Face)")

    # Clean up wireframe temp objects & restore materials
    bpy.data.objects.remove(wire_copy, do_unlink=True)
    body_obj.data.materials.clear()
    for m in prev_body_mats:
        body_obj.data.materials.append(m)
    bpy.data.materials.remove(wire_clay_mat)
    bpy.data.materials.remove(wire_edge_mat)
    _set_wardrobe_visibility(ward, True)
    hair_obj.hide_render = False

    _stitch_horizontal(pw_paths, os.path.join(out_dir, "05_poses_and_wireframe.png"), labels=pw_labels)

    # 6. Side-by-Side Proportion Comparison vs. Original Repo Model (if lobby_feminine.glb exists!)
    if ref_glb_path and os.path.exists(ref_glb_path):
        pre_objs = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=ref_glb_path)
        ref_objs = [o for o in bpy.data.objects if o not in pre_objs]
        # Put reference model cleanly into REST T-pose and show only base body + base underwear + hair/face
        keep_prefixes = (
            "body", "undertop_bandeau", "underwear_briefs",
            "eyes_emerald", "brows_arched", "ears_round", "mouth_full", "nose_straight", "hair_waves",
        )
        ref_arms = []
        ref_kept = []
        for o in ref_objs:
            if o.type == "ARMATURE":
                o.data.pose_position = "REST"
                o.animation_data_clear()
                o.rotation_mode = "XYZ"
                o.rotation_euler = (0.0, 0.0, 0.0)
                ref_arms.append(o)
            elif o.type == "MESH":
                keep = any(o.name == p or o.name.startswith(p + "~") for p in keep_prefixes)
                o.hide_render = not keep
                o.hide_viewport = not keep
                if keep:
                    ref_kept.append(o)
        bpy.context.view_layer.update()
        # Ground reference model feet cleanly to Z=0.0 and center X at -0.74
        z_min_ref = min(
            ((m.matrix_world @ v.co).z for m in ref_kept for v in m.data.vertices),
            default=0.0,
        )
        ref_roots = [o for o in ref_objs if o.parent is None]
        for r in ref_roots:
            r.location.x = -0.74
            r.location.z -= z_min_ref
        arm_obj.location.x = +0.74
        bpy.context.view_layer.update()

        cmp_views = [
            ("Current Repo (L) vs New v2 (R) - Front", (0.00, -5.60, 0.86), (0.00, 0.00, 0.86)),
            ("Current Repo (L) vs New v2 (R) - Back",  (0.00,  5.60, 0.86), (0.00, 0.00, 0.86)),
        ]
        render_views_sheet(
            cam, cmp_views, os.path.join(out_dir, "06_proportion_compare.png"),
            res=(840, 720),
        )

        # Restore arm_obj to origin and delete temporary reference import
        arm_obj.location.x = 0.0
        for o in ref_objs:
            if o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        bpy.context.view_layer.update()
