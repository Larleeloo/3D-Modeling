"""Clean anatomical UV unwrap, high-poly detail sculpt, Cycles Normal/AO baking,
and high-resolution PBR texture generation (Skin, Eyes, Hair, Base Wardrobe).

Produces game-engine-ready PBR textures (glTF 2.0 Metallic-Roughness + Tangent
Normal + Ambient Occlusion) saved to textures/ and packed into the .blend file.
"""

import math
import os
import bpy
import bmesh
import numpy as np
from PIL import Image
from mathutils import Vector

from . import proportions as P
from .math_utils import smoothstep, gauss

H = P.HEAD


# =====================================================================
# 1. CLEAN ANATOMICAL UV UNWRAP (HIGH TEXEL DENSITY FOR HEAD/FACE!)
# =====================================================================
def unwrap_body_clean(body_obj):
    """Mark clean anatomical seams on Body+Head, unwrap angle-based, and boost Head/Face texel density."""
    bpy.context.view_layer.objects.active = body_obj
    bpy.ops.object.mode_set(mode="EDIT")
    me = body_obj.data
    bm = bmesh.from_edit_mesh(me)
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Clear existing seams
    for e in bm.edges:
        e.seam = False

    for e in bm.edges:
        v0, v1 = e.verts[0].co, e.verts[1].co
        mid = (v0 + v1) * 0.5
        dz = abs(v0.z - v1.z)
        dx = abs(v0.x - v1.x)

        # 1. Neck-to-head loop seam at Z ~ 1.454..1.464
        if 1.454 < mid.z < 1.466 and dz < 0.008 and abs(mid.x) < 0.06:
            e.seam = True
        # 2. Vertical back midline seam (X=0, Y > 0) from crotch up to crown!
        if abs(v0.x) < 0.003 and abs(v1.x) < 0.003 and mid.y > 0.015 and mid.z > 0.815:
            e.seam = True
        # 3. Shoulder arm-root loop seams (|X| ~ 0.145..0.165)
        if 0.148 < abs(mid.x) < 0.166 and dx < 0.008 and mid.z > 1.30:
            e.seam = True
        # 4. Arm underside seam (along back-bottom of arms from shoulder to wrist)
        if 0.160 < abs(mid.x) < 0.545 and mid.z < 1.350 and mid.y > 0.012:
            if dx > dz * 1.2:
                e.seam = True
        # 5. Wrist perimeter seam (|X| ~ 0.538..0.548)
        if 0.536 < abs(mid.x) < 0.548 and dx < 0.006:
            e.seam = True
        # 6. Hand perimeter seam (splits dorsal +Z and palmar -Z cleanly along fingers & palm edges!)
        if abs(mid.x) > 0.546 and abs(mid.z - 1.348) < 0.008 and abs(mid.y - 0.006) > 0.015:
            if dx > dz:
                e.seam = True
        # 7. Hip/upper thigh leg-root loop (Z ~ 0.800..0.815)
        if 0.796 < mid.z < 0.814 and dz < 0.008:
            e.seam = True
        # 8. Leg inner seam (medial side from crotch down to ankle)
        if 0.088 < mid.z < 0.805 and abs(mid.x) < 0.048 and abs(mid.y - 0.015) < 0.025:
            if dz > dx * 1.2:
                e.seam = True
        # 9. Ankle perimeter seam (Z ~ 0.080..0.092)
        if 0.080 < mid.z < 0.092 and dz < 0.007:
            e.seam = True
        # 10. Foot sole rim seam (Z ~ 0.004..0.012)
        if 0.002 < mid.z < 0.012 and dz < 0.006 and mid.y < 0.082:
            e.seam = True

    bmesh.update_edit_mesh(me)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.008)

    # Boost Head/Face UV island scale by 2.1x so face/eyes/lips get super crisp 2K texel density!
    bm = bmesh.from_edit_mesh(me)
    uv_layer = bm.loops.layers.uv.verify()
    head_uvs = []
    for f in bm.faces:
        c = f.calc_center_median()
        if c.z > 1.460:
            for lp in f.loops:
                head_uvs.append(lp[uv_layer].uv)
    if head_uvs:
        cx = sum(u.x for u in head_uvs) / len(head_uvs)
        cy = sum(u.y for u in head_uvs) / len(head_uvs)
        for u in head_uvs:
            u.x = cx + (u.x - cx) * 2.15
            u.y = cy + (u.y - cy) * 2.15

    bmesh.update_edit_mesh(me)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(margin=0.010)
    bpy.ops.object.mode_set(mode="OBJECT")
    print("[uv] Unwrapped Body+Head with 2.15x face texel priority!")


# =====================================================================
# 2. HIGH-POLY SCULPT + CYCLES NORMAL & AO BAKING ONTO LOW-POLY MESH
# =====================================================================
def _highpoly_detail_displace(hp_obj):
    """Apply crisp high-frequency anatomical & micro-skin sculpting onto subdivided Body_HighPoly."""
    me = hp_obj.data
    n = len(me.vertices)
    co = np.empty((n, 3), dtype=np.float64)
    nor = np.empty((n, 3), dtype=np.float64)
    me.vertices.foreach_get("co", co.ravel())
    me.vertices.foreach_get("normal", nor.ravel())

    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    ax = np.abs(x)
    disp = np.zeros(n, dtype=np.float64)

    # 1. Crisp clavicle ridges & sternal notch hollow (front upper chest)
    front_m = smoothstep(0.01, -0.04, y)
    clav_z = 1.384 + 0.015 * smoothstep(0.015, 0.125, ax)
    disp += 0.0024 * gauss(z, clav_z, 0.0065) * smoothstep(0.014, 0.028, ax) * (1.0 - smoothstep(0.115, 0.140, ax)) * front_m
    disp -= 0.0022 * gauss(z, clav_z + 0.014, 0.0075) * smoothstep(0.025, 0.050, ax) * (1.0 - smoothstep(0.100, 0.125, ax)) * front_m
    disp -= 0.0026 * gauss(z, 1.384, 0.009) * gauss(ax, 0.0, 0.012) * front_m

    # 2. Subtle sternum valley, ribcage arch & sculpted navel rim
    disp -= 0.0014 * gauss(z, 1.265, 0.042) * gauss(ax, 0.0, 0.014) * front_m
    disp -= 0.0032 * gauss(z, 1.076, 0.006) * gauss(ax, 0.0, 0.006) * front_m
    disp += 0.0010 * gauss(z, 1.084, 0.004) * gauss(ax, 0.0, 0.008) * front_m  # navel upper hood!
    disp -= 0.0012 * smoothstep(1.03, 1.07, z) * (1.0 - smoothstep(1.18, 1.22, z)) * gauss(ax, 0.0, 0.009) * front_m

    # 3. Back anatomical detail: spine furrow, scapulae borders, dimples of Venus, infragluteal line
    back_m = smoothstep(0.02, 0.07, y)
    disp -= 0.0022 * smoothstep(0.95, 1.02, z) * (1.0 - smoothstep(1.33, 1.40, z)) * gauss(ax, 0.0, 0.011) * back_m
    disp += 0.0018 * gauss(z, 1.292, 0.036) * gauss(ax, 0.058, 0.022) * back_m
    disp -= 0.0022 * gauss(z, 0.986, 0.009) * gauss(ax, 0.042, 0.010) * back_m  # Venus dimples!

    # 4. Kneecap border & Achilles tendon crispness
    disp += 0.0016 * gauss(z, 0.488, 0.012) * gauss(ax - 0.073, 0.0, 0.014) * smoothstep(0.0, -0.03, y)
    disp -= 0.0014 * gauss(z, 0.130, 0.030) * gauss(np.abs(ax - 0.068) - 0.016, 0.0, 0.007) * smoothstep(0.03, 0.06, y)

    # 5. Crisp facial micro-detail: philtrum columns, lip vermilion edge ridge, gentle nose alar crease!
    face_m = smoothstep(1.468, 1.485, z) * smoothstep(-0.045, -0.072, y)
    # Philtrum columns flanking central philtrum hollow
    phil_z = H["mouth_z"] + 0.009
    disp += 0.00055 * gauss(z, phil_z, 0.0045) * gauss(ax, 0.0045, 0.0022) * face_m
    disp -= 0.00055 * gauss(z, phil_z, 0.0045) * gauss(ax, 0.0, 0.0022) * face_m
    # Crisp subtle vermilion roll along upper Cupid's bow & lower lip border
    disp += 0.00055 * gauss(z, H["mouth_z"] + 0.0066, 0.0015) * smoothstep(0.022, 0.004, ax) * face_m
    disp += 0.00045 * gauss(z, H["mouth_z"] - 0.0082, 0.0016) * smoothstep(0.020, 0.004, ax) * face_m
    # Soft delicate alar-cheek contour flanking nostrils (subtle, zero dark pinch!)
    disp -= 0.00045 * gauss(z, H["nose_base_z"] + 0.005, 0.0055) * gauss(ax, 0.0155, 0.0028) * face_m

    # 6. Finger & toe knuckle creases + delicate raised fingernail plates!
    hand_m = smoothstep(0.61, 0.63, ax) * smoothstep(1.30, 1.33, z)
    # Subtle dorsal fingernail lip on fingertips (|x| > 0.678, top normal +Z)
    nail_m = smoothstep(0.672, 0.684, ax) * smoothstep(0.55, 0.85, nor[:, 2]) * hand_m
    disp += 0.0005 * nail_m

    # 7. Fine procedural organic skin micro-relief (3D trigonometric multi-frequency grain - zero UV seams!)
    s1 = np.sin(x * 420.0 + np.cos(z * 390.0)) * np.cos(y * 410.0 + z * 370.0)
    s2 = np.sin(x * 880.0 - y * 830.0) * np.sin(z * 860.0 + x * 790.0)
    # Finer/subtler on stylized face (0.04 mm), gentle satin texture on body (0.07 mm)
    grain_amp = np.where(z > 1.465, 0.000045, 0.000075)
    disp += grain_amp * (0.65 * s1 + 0.35 * s2)

    co_new = co + nor * disp[:, None]
    me.vertices.foreach_set("co", co_new.ravel())
    me.update()


def bake_body_normal_and_ao(body_obj, tex_dir, size=2048):
    """Create subdivided sculpted Body_HighPoly, bake Tangent Normal & AO onto Body, and save PNGs."""
    os.makedirs(tex_dir, exist_ok=True)
    scene = bpy.context.scene

    # Duplicate Body -> Body_HighPoly and apply Subsurf level 2 + fine anatomical sculpt!
    hp_me = body_obj.data.copy()
    hp_obj = bpy.data.objects.new("Body_HighPoly", hp_me)
    scene.collection.objects.link(hp_obj)

    sub = hp_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    bpy.context.view_layer.objects.active = hp_obj
    bpy.ops.object.modifier_apply(modifier="Subsurf")
    _highpoly_detail_displace(hp_obj)
    print(f"[bake] High-poly sculpt ready: {len(hp_obj.data.polygons)} quads (~{len(hp_obj.data.polygons)*2} tris)")

    # Give HighPoly a clean material so Cycles ray intersection always evaluates cleanly
    hp_mat = bpy.data.materials.new("_TempHPMat")
    hp_mat.use_nodes = True
    hp_obj.data.materials.clear()
    hp_obj.data.materials.append(hp_mat)

    # Prepare temporary bake material on Body
    orig_mats = list(body_obj.data.materials)
    bake_mat = bpy.data.materials.new("_TempBakeMat")
    bake_mat.use_nodes = True
    nt = bake_mat.node_tree
    img_node = nt.nodes.new("ShaderNodeTexImage")
    for nd in nt.nodes:
        nd.select = False
    img_node.select = True
    nt.nodes.active = img_node
    body_obj.data.materials.clear()
    body_obj.data.materials.append(bake_mat)

    # Configure fast Cycles CPU baking (MUST disable OIDN denoising on Ubuntu Blender builds!)
    prev_engine = scene.render.engine
    prev_samples = scene.cycles.samples
    prev_denoise = scene.cycles.use_denoising
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.bake_type = "NORMAL"
    scene.render.bake.normal_space = "TANGENT"

    # Hide all objects except Body & Body_HighPoly during bake!
    prev_hide = {o: o.hide_render for o in bpy.data.objects}
    for o in bpy.data.objects:
        if o not in (body_obj, hp_obj):
            o.hide_render = True
    body_obj.hide_render = False
    hp_obj.hide_render = False
    bpy.context.view_layer.update()

    bpy.ops.object.select_all(action="DESELECT")
    hp_obj.select_set(True)
    body_obj.select_set(True)
    bpy.context.view_layer.objects.active = body_obj

    # --- A. Bake 2048x2048 Tangent-Space Normal Map ---
    scene.cycles.samples = 4
    img_norm = bpy.data.images.new("body_normal", width=size, height=size, alpha=False, float_buffer=False)
    img_norm.colorspace_settings.name = "Non-Color"
    img_node.image = img_norm
    bpy.ops.object.bake(
        type="NORMAL",
        use_selected_to_active=True,
        cage_extrusion=0.0045,
        max_ray_distance=0.014,
        margin=16,
        margin_type="EXTEND",
    )
    # Sanitize any stray back-hit pixels (e.g. tight lip slit / deep sockets where B < 0.52) -> flat tangent (0.5, 0.5, 1.0)
    n_px = np.empty(size * size * 4, dtype=np.float32)
    img_norm.pixels.foreach_get(n_px)
    n_rgb = n_px.reshape((size, size, 4))[:, :, :3]
    bad = n_rgb[:, :, 2] < 0.52
    if np.any(bad):
        n_rgb[bad, 0] = 0.5
        n_rgb[bad, 1] = 0.5
        n_rgb[bad, 2] = 1.0
    norm_path = os.path.join(tex_dir, "body_normal.png")
    Image.fromarray((np.flipud(n_rgb) * 255.0).clip(0, 255).astype(np.uint8), "RGB").save(norm_path)
    print(f"[bake] Saved {norm_path} (sanitized {int(np.sum(bad))} tight-crevice pixels)")

    # --- B. Bake 2048x2048 Ambient Occlusion Map ---
    scene.cycles.samples = 16
    img_ao = bpy.data.images.new("body_ao", width=size, height=size, alpha=False, float_buffer=False)
    img_ao.colorspace_settings.name = "Non-Color"
    img_node.image = img_ao
    bpy.ops.object.bake(
        type="AO",
        use_selected_to_active=True,
        cage_extrusion=0.0045,
        max_ray_distance=0.014,
        margin=16,
        margin_type="EXTEND",
    )
    ao_path = os.path.join(tex_dir, "body_ao.png")
    img_ao.filepath_raw = ao_path
    img_ao.file_format = "PNG"
    img_ao.save()
    print(f"[bake] Saved {ao_path}")

    # --- C. Bake 3D Object-Space Position Map (float32) so we paint 100% SEAM-FREE Albedo & Roughness! ---
    pos_mat = bpy.data.materials.new("_PosBakeMat")
    pos_mat.use_nodes = True
    pnt = pos_mat.node_tree
    pnt.nodes.clear()
    out_n = pnt.nodes.new("ShaderNodeOutputMaterial")
    em_n = pnt.nodes.new("ShaderNodeEmission")
    geom_n = pnt.nodes.new("ShaderNodeNewGeometry")
    vadd = pnt.nodes.new("ShaderNodeVectorMath"); vadd.operation = "ADD"; vadd.inputs[1].default_value = (1.0, 1.0, 0.0)
    vscale = pnt.nodes.new("ShaderNodeVectorMath"); vscale.operation = "SCALE"; vscale.inputs["Scale"].default_value = 0.5
    pnt.links.new(geom_n.outputs["Position"], vadd.inputs[0])
    pnt.links.new(vadd.outputs["Vector"], vscale.inputs[0])
    pnt.links.new(vscale.outputs["Vector"], em_n.inputs["Color"])
    pnt.links.new(em_n.outputs["Emission"], out_n.inputs["Surface"])

    img_pos_node = pnt.nodes.new("ShaderNodeTexImage")
    for nd in pnt.nodes:
        nd.select = False
    img_pos_node.select = True
    pnt.nodes.active = img_pos_node
    img_pos = bpy.data.images.new("_tmp_pos", width=size, height=size, alpha=False, float_buffer=True)
    img_pos.colorspace_settings.name = "Non-Color"
    img_pos_node.image = img_pos

    body_obj.data.materials.clear()
    body_obj.data.materials.append(pos_mat)
    scene.cycles.samples = 1
    bpy.ops.object.select_all(action="DESELECT")
    body_obj.select_set(True)
    bpy.context.view_layer.objects.active = body_obj
    bpy.ops.object.bake(type="EMIT", use_selected_to_active=False, margin=16, margin_type="EXTEND")

    pos_px = np.empty(size * size * 4, dtype=np.float32)
    img_pos.pixels.foreach_get(pos_px)
    pos_rgb = pos_px.reshape((size, size, 4))[:, :, :3]
    wx = pos_rgb[:, :, 0] * 2.0 - 1.0
    wy = pos_rgb[:, :, 1] * 2.0 - 1.0
    wz = pos_rgb[:, :, 2] * 2.0

    ao_px = np.empty(size * size * 4, dtype=np.float32)
    img_ao.pixels.foreach_get(ao_px)
    ao_g = ao_px.reshape((size, size, 4))[:, :, 0]

    albedo_path, rough_path = _generate_skin_pbr_maps(wx, wy, wz, ao_g, tex_dir, size)

    for o, h_flag in prev_hide.items():
        if o.name in bpy.data.objects:
            o.hide_render = h_flag
    bpy.data.objects.remove(hp_obj, do_unlink=True)
    bpy.data.meshes.remove(hp_me)
    bpy.data.images.remove(img_norm)
    bpy.data.images.remove(img_ao)
    bpy.data.images.remove(img_pos)
    bpy.data.materials.remove(hp_mat)
    bpy.data.materials.remove(bake_mat)
    bpy.data.materials.remove(pos_mat)
    body_obj.data.materials.clear()
    for m in orig_mats:
        body_obj.data.materials.append(m)
    scene.render.engine = prev_engine
    scene.cycles.samples = prev_samples
    scene.cycles.use_denoising = prev_denoise

    return dict(albedo=albedo_path, normal=norm_path, roughness=rough_path, ao=ao_path)


def _generate_skin_pbr_maps(wx, wy, wz, ao_g, tex_dir, size):
    """Synthesize seam-free 2K stylized PBR skin albedo + anatomical roughness from 3D position + AO."""
    ax = np.abs(wx)
    # Warm sun-kissed peach stylized skin base (rich, vibrant & sculptural under studio lighting — never chalky!)
    base = np.zeros((size, size, 3), dtype=np.float32)
    base[:, :, 0] = 0.795
    base[:, :, 1] = 0.590
    base[:, :, 2] = 0.490

    # Subtle 3D seam-free organic skin undertone mottling (warm peach & soft cool-rose variation)
    m1 = 0.5 + 0.5 * np.sin(wx * 38.0 + np.cos(wz * 34.0)) * np.cos(wy * 36.0 - wz * 29.0)
    m2 = 0.5 + 0.5 * np.sin(wx * 95.0 - wy * 88.0 + wz * 82.0)
    mottle = (m1 * 0.65 + m2 * 0.35) - 0.5
    base[:, :, 0] += mottle * 0.020
    base[:, :, 1] += mottle * 0.014
    base[:, :, 2] += mottle * 0.016

    # Subtle luminous face warmth gradient
    face_zone = smoothstep(1.468, 1.500, wz)
    base[:, :, 0] += 0.015 * face_zone
    base[:, :, 1] += 0.013 * face_zone
    base[:, :, 2] += 0.011 * face_zone

    front_face = smoothstep(-0.025, -0.065, wy) * face_zone

    # === 1. FACIAL COLOR ZONES (blush, eye shadow, lash line, nose warmth, natural rose lips, oral pocket!) ===
    # Luminous rosy-peach blush across cheekbones!
    blush = gauss(ax, 0.043, 0.019) * gauss(wz, H["eye_z"] - 0.020, 0.016) * front_face
    # Soft nose tip & bridge warmth
    nose_warm = gauss(ax, 0.0, 0.012) * gauss(wz, H["nose_tip_z"], 0.012) * front_face
    # Outer ear warmth
    ear_warm = smoothstep(0.066, 0.076, ax) * gauss(wz, H["ear_z_mid"], 0.028)
    rosy_w = np.clip(blush * 0.65 + nose_warm * 0.34 + ear_warm * 0.35, 0.0, 1.0)
    rose_col = np.array([0.78, 0.42, 0.38], dtype=np.float32)
    base = base * (1.0 - rosy_w[:, :, None] * 0.44) + rose_col * (rosy_w[:, :, None] * 0.44)

    # Warm bronze-mauve eyeshadow tucked softly in the upper eyelid crease & lash line!
    eye_dx = (ax - H["eye_x"]) / 0.018
    eye_dz = (wz - (H["eye_z"] + 0.0055)) / 0.0072
    lid_shadow = np.exp(-0.5 * (eye_dx * eye_dx + eye_dz * eye_dz)) * front_face
    shadow_col = np.array([0.46, 0.30, 0.27], dtype=np.float32)
    base = base * (1.0 - lid_shadow[:, :, None] * 0.42) + shadow_col * (lid_shadow[:, :, None] * 0.42)

    # Crisp dark lash-root accent right on the eyelid margin!
    lash_dz = (wz - (H["eye_z"] + 0.0024)) / 0.0026
    lash_line = np.exp(-0.5 * ((ax - H["eye_x"]) / 0.015) ** 2 - 0.5 * lash_dz * lash_dz) * smoothstep(-0.058, -0.072, wy)
    base *= (1.0 - lash_line[:, :, None] * 0.40)

    # Subtle warm brow skin undertone behind 3D eyebrows
    brow_u = (ax - 0.030) / 0.020
    brow_z_curve = H["brow_z"] + 0.0025 * np.exp(-0.5 * ((ax - 0.035) / 0.014) ** 2)
    brow_tone = np.exp(-0.5 * brow_u * brow_u - 0.5 * ((wz - brow_z_curve) / 0.0032) ** 2) * front_face
    base = base * (1.0 - brow_tone[:, :, None] * 0.25) + np.array([0.36, 0.24, 0.19], dtype=np.float32) * (brow_tone[:, :, None] * 0.25)

    # Natural stylized velvety rose-berry lips (matching exact Cupid's bow & lower lip silhouette from head_mesh.py!)
    mz = H["mouth_z"]
    my = H["mouth_y"]
    mw = H["mouth_hw"]
    t_lip = np.clip(ax / mw, 0.0, 1.0)
    slit_z = mz - 0.0006 * np.exp(-0.5 * (t_lip / 0.22) ** 2) + 0.0018 * (t_lip ** 2.1)
    cyl_y = my + 0.0140 * (t_lip ** 1.85)
    # Exact Cupid's bow upper (peaks ~7.4 mm at t=0.22) & plush lower lip (~8.8 mm at t=0)
    up_h = (0.0058 + 0.0018 * np.exp(-0.5 * ((t_lip - 0.24) / 0.20) ** 2)) * (1.0 - t_lip ** 1.85)
    lo_h = 0.0088 * (1.0 - t_lip ** 1.75)
    lip_x_m = smoothstep(mw * 1.06, mw * 0.90, ax)
    lip_up_m = smoothstep(slit_z + up_h + 0.0010, slit_z + up_h - 0.0008, wz) * smoothstep(slit_z - 0.0006, slit_z + 0.0004, wz)
    lip_lo_m = smoothstep(slit_z - lo_h - 0.0010, slit_z - lo_h + 0.0008, wz) * smoothstep(slit_z + 0.0006, slit_z - 0.0004, wz)
    lip_front = smoothstep(cyl_y + 0.0065, cyl_y + 0.0015, wy)
    lip_mask = np.clip((lip_up_m + lip_lo_m) * lip_x_m * lip_front, 0.0, 1.0)
    lip_col = np.array([0.66, 0.27, 0.30], dtype=np.float32)
    # Slightly richer deeper rose along the center lip seam
    seam_m = np.exp(-0.5 * ((wz - slit_z) / 0.0016) ** 2) * lip_mask
    base = base * (1.0 - lip_mask[:, :, None] * 0.82) + lip_col * (lip_mask[:, :, None] * 0.82)
    base *= (1.0 - seam_m[:, :, None] * 0.20)

    # Interior mouth pocket ONLY (behind lip slit, strictly front half of head wy < -0.015!) -> deep warm oral pink-red!
    oral_m = (
        smoothstep(cyl_y + 0.0035, cyl_y + 0.0095, wy)
        * smoothstep(-0.015, -0.025, wy)
        * smoothstep(mw * 1.10, mw * 0.85, ax)
        * gauss(wz, mz, 0.014)
    )
    oral_col = np.array([0.38, 0.12, 0.14], dtype=np.float32)
    base = base * (1.0 - oral_m[:, :, None]) + oral_col * oral_m[:, :, None]

    # === 2. BODY ANATOMICAL COLOR ZONES (joints, hands, feet, nails, areolae) ===
    # Soft rosy warmth on knees, elbows, shoulders, fingertips, and toes
    knee_w = gauss(wz, 0.488, 0.032) * smoothstep(0.01, -0.04, wy)
    elbow_w = gauss(ax, 0.352, 0.030) * gauss(wz, 1.355, 0.035)
    hand_tip = smoothstep(0.61, 0.69, ax) * smoothstep(1.28, 1.33, wz)
    foot_warm = smoothstep(0.06, 0.01, wz)
    joint_w = np.clip(knee_w * 0.25 + elbow_w * 0.22 + hand_tip * 0.26 + foot_warm * 0.22, 0.0, 0.45)
    base = base * (1.0 - joint_w[:, :, None]) + np.array([0.82, 0.56, 0.50], dtype=np.float32) * joint_w[:, :, None]

    # Natural delicate areola & nipple tint on bare anatomical body (covered cleanly when Bralette is toggled on!)
    r_areola = np.hypot((ax - (P.BREAST_X + 0.004)) / 0.019, (wz - (P.BREAST_Z - 0.014)) / 0.019)
    areola_m = smoothstep(1.05, 0.72, r_areola) * smoothstep(-0.085, -0.118, wy)
    areola_col = np.array([0.70, 0.45, 0.42], dtype=np.float32)
    base = base * (1.0 - areola_m[:, :, None] * 0.65) + areola_col * (areola_m[:, :, None] * 0.65)

    # Pearlescent soft pink fingernails & toenails
    fnail_m = smoothstep(0.674, 0.684, ax) * smoothstep(1.345, 1.354, wz)
    tnail_m = smoothstep(-0.125, -0.140, wy) * smoothstep(0.009, 0.015, wz) * smoothstep(0.025, 0.018, wz)
    nail_m = np.clip(fnail_m + tnail_m, 0.0, 1.0)
    nail_col = np.array([0.93, 0.80, 0.77], dtype=np.float32)
    base = base * (1.0 - nail_m[:, :, None] * 0.55) + nail_col * (nail_m[:, :, None] * 0.55)

    # Multiply subtle warm-tinted Ambient Occlusion (never muddy grey — warm terracotta shadow tint!)
    ao_soft = np.clip(ao_g, 0.15, 1.0)
    ao_tint = np.stack([
        0.82 + 0.18 * ao_soft,
        0.74 + 0.26 * ao_soft,
        0.70 + 0.30 * ao_soft,
    ], axis=-1)
    base = np.clip(base * ao_tint, 0.0, 1.0)

    # === 3. ANATOMICAL ROUGHNESS MAP ===
    # Satin skin ~0.46, dewier T-zone/cheekbones ~0.37, hydrated glossy lips ~0.23, glossy nails ~0.18!
    rough = np.full((size, size), 0.47, dtype=np.float32)
    rough += mottle * 0.04
    t_zone = (gauss(ax, 0.0, 0.020) * gauss(wz, 1.59, 0.048) + blush * 0.6) * front_face
    rough -= 0.09 * np.clip(t_zone, 0.0, 1.0)
    rough = rough * (1.0 - lip_mask) + 0.23 * lip_mask
    rough = rough * (1.0 - nail_m) + 0.18 * nail_m
    rough = rough * (1.0 - oral_m) + 0.18 * oral_m
    rough = np.clip(rough, 0.15, 0.75)

    # Flip vertically because Blender image pixels start bottom-left while PIL saves top-left!
    albedo_u8 = (np.flipud(base) * 255.0).clip(0, 255).astype(np.uint8)
    rough_u8 = (np.flipud(rough) * 255.0).clip(0, 255).astype(np.uint8)

    albedo_path = os.path.join(tex_dir, "body_albedo.png")
    rough_path = os.path.join(tex_dir, "body_roughness.png")
    Image.fromarray(albedo_u8, "RGB").save(albedo_path)
    Image.fromarray(rough_u8, "L").save(rough_path)
    print(f"[tex] Saved {albedo_path} and {rough_path}")
    return albedo_path, rough_path


# =====================================================================
# 3. HIGH-DETAIL EYE IRIS, STYLIZED HAIR & ATHLETIC FABRIC PBR MAPS
# =====================================================================
def generate_eye_iris_texture(tex_dir, size=1024):
    """Generate a rich, luminous stylized hazel-emerald iris texture (1024x1024)."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    # Center at (0.5, 0.5)
    dx = (xx / size) - 0.5
    dy = (0.5 - (yy / size))  # +Y is UP in UV!
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    # Multi-frequency radial iris stroma fibers & crypts
    fibers = (
        0.50 * np.sin(ang * 38.0 + 1.8 * np.sin(ang * 7.0))
        + 0.30 * np.sin(ang * 86.0 - 2.4 * np.cos(ang * 13.0) + r * 35.0)
        + 0.20 * np.cos(ang * 144.0 + r * 60.0)
    )
    fibers = 0.5 + 0.5 * fibers  # [0..1]

    # Radial zones (matching eyeball UV where r=0.36 is 32 deg from gaze pole!):
    #   r < 0.125: crisp deep black pupil
    #   0.125..0.195: warm golden-amber collarette starburst
    #   0.195..0.310: rich luminous emerald-hazel outer iris with bright lower crescent light-catch!
    #   0.310..0.355: deep charcoal-teal limbal ring (gives vivid stylized clarity!)
    #   r > 0.355: clean warm-ivory sclera with subtle peripheral warmth & upper-lid shadow!
    img = np.zeros((size, size, 3), dtype=np.float32)

    # Sclera base
    sclera = np.array([0.955, 0.945, 0.935], dtype=np.float32)
    # Subtle warm vascular tint far toward edge (r > 0.39)
    edge_pink = smoothstep(0.38, 0.48, r)
    sclera_px = sclera * (1.0 - edge_pink[:, :, None] * 0.14) + np.array([0.92, 0.72, 0.70]) * (edge_pink[:, :, None] * 0.14)
    # Subtle upper-eyelid ambient shadow baked gently on top of sclera/iris!
    top_shadow = smoothstep(0.08, 0.34, dy) * 0.18
    sclera_px *= (1.0 - top_shadow[:, :, None])
    img[:] = sclera_px

    # Iris color composition
    t_iris = np.clip((r - 0.12) / (0.34 - 0.12), 0.0, 1.0)
    inner_col = np.array([0.52, 0.36, 0.14], dtype=np.float32)   # warm honey-amber ring
    mid_col = np.array([0.16, 0.42, 0.29], dtype=np.float32)     # vibrant emerald-hazel
    outer_col = np.array([0.07, 0.22, 0.18], dtype=np.float32)   # deep jade outer
    limbal_col = np.array([0.03, 0.07, 0.08], dtype=np.float32)  # crisp dark limbal ring!

    c_ir = (inner_col * (1.0 - smoothstep(0.05, 0.42, t_iris))[:, :, None]
            + mid_col * (smoothstep(0.05, 0.42, t_iris) * (1.0 - smoothstep(0.45, 0.85, t_iris)))[:, :, None]
            + outer_col * smoothstep(0.45, 0.85, t_iris)[:, :, None])

    # Add luminous radial stroma fiber contrast & lower-crescent subsurface glow (classic stylized beauty!)
    c_ir *= (0.72 + 0.56 * fibers[:, :, None])
    lower_glow = smoothstep(0.02, -0.22, dy) * (1.0 - smoothstep(0.28, 0.34, r)) * smoothstep(0.11, 0.17, r)
    c_ir += np.array([0.16, 0.24, 0.12], dtype=np.float32) * lower_glow[:, :, None]
    # Darken upper iris slightly under upper-lid shadow
    c_ir *= (1.0 - smoothstep(0.04, 0.26, dy)[:, :, None] * 0.36)

    # Limbal ring
    limbal_w = smoothstep(0.285, 0.325, r) * (1.0 - smoothstep(0.350, 0.365, r))
    c_ir = c_ir * (1.0 - limbal_w[:, :, None] * 0.80) + limbal_col * (limbal_w[:, :, None] * 0.80)

    # Blend iris cleanly into sclera
    iris_mask = 1.0 - smoothstep(0.345, 0.368, r)
    img = img * (1.0 - iris_mask[:, :, None]) + c_ir * iris_mask[:, :, None]

    # Crisp dark pupil
    pupil_mask = 1.0 - smoothstep(0.118, 0.132, r)
    img = img * (1.0 - pupil_mask[:, :, None]) + np.array([0.015, 0.015, 0.022], dtype=np.float32) * pupil_mask[:, :, None]

    out_path = os.path.join(tex_dir, "eye_iris.png")
    Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8), "RGB").save(out_path)
    print(f"[tex] Saved {out_path}")
    return out_path


def generate_hair_textures(tex_dir, size=1024):
    """Generate velvety painterly stylized chestnut-auburn hair PBR maps (1024x1024, zero zebra stripes!)."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size  # across strand width
    v = yy / size  # 0 = root -> 1 = tip!

    # Ultra-smooth directional silk hair flow (low-contrast painterly ribbons, zero high-contrast zebra lines!)
    wiggle = 0.012 * np.sin(v * 7.0 + u * 4.0)
    uu = u + wiggle
    s1 = np.sin(uu * 2.0 * np.pi * 6.0)
    s2 = np.sin(uu * 2.0 * np.pi * 16.0 + 1.1)
    s3 = np.sin(uu * 2.0 * np.pi * 38.0 + v * 2.5)
    height = 0.50 * s1 + 0.32 * s2 + 0.18 * s3
    h01 = np.clip(0.5 + 0.35 * height, 0.0, 1.0)

    # Lush painterly deep espresso roots -> warm chocolate-chestnut mid-lengths -> sunlit auburn-honey tips!
    root_dark = 0.62 + 0.38 * smoothstep(0.0, 0.38, v)
    tip_warm = smoothstep(0.42, 1.0, v)
    c_dark = np.array([0.095, 0.046, 0.028], dtype=np.float32)
    c_mid  = np.array([0.165, 0.082, 0.048], dtype=np.float32)
    c_hi   = np.array([0.235, 0.122, 0.068], dtype=np.float32)

    albedo = c_dark * (1.0 - h01)[:, :, None] + c_mid * h01[:, :, None]
    hi_mask = np.clip((h01 - 0.55) / 0.45, 0.0, 1.0) ** 1.6
    albedo = albedo * (1.0 - hi_mask[:, :, None] * 0.35) + c_hi * (hi_mask[:, :, None] * 0.35)
    albedo *= root_dark[:, :, None]
    albedo += np.array([0.055, 0.025, 0.010], dtype=np.float32) * (tip_warm * (0.45 + 0.55 * h01))[:, :, None]

    # Ultra-soft silk normal map (subtle anisotropic flow, zero glittery specular noise!)
    dh_du = np.gradient(height, axis=1) * 1.8
    dh_dv = np.gradient(height, axis=0) * 0.6
    nx = -dh_du
    ny = dh_dv
    nz = np.ones_like(nx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    normal = np.stack([nx / nlen * 0.5 + 0.5, ny / nlen * 0.5 + 0.5, nz / nlen * 0.5 + 0.5], axis=-1)

    # Velvety stylized satin hair roughness (smooth soft halo band, NO glaring white stripes!)
    halo = np.exp(-0.5 * ((v - 0.36) / 0.14) ** 2)
    rough = 0.58 + 0.06 * (1.0 - h01) - 0.11 * halo
    rough = np.clip(rough, 0.44, 0.68)

    p_alb = os.path.join(tex_dir, "hair_albedo.png")
    p_nrm = os.path.join(tex_dir, "hair_normal.png")
    p_rgh = os.path.join(tex_dir, "hair_roughness.png")
    Image.fromarray((np.clip(albedo, 0, 1) * 255).astype(np.uint8), "RGB").save(p_alb)
    Image.fromarray((np.clip(normal, 0, 1) * 255).astype(np.uint8), "RGB").save(p_nrm)
    Image.fromarray((rough * 255).astype(np.uint8), "L").save(p_rgh)
    print(f"[tex] Saved hair PBR textures in {tex_dir}")
    return dict(albedo=p_alb, normal=p_nrm, roughness=p_rgh)


def generate_wardrobe_textures(tex_dir, size=1024):
    """Generate sleek charcoal-navy fine athletic knit fabric PBR maps (1024x1024)."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size

    # Fine athletic micro-rib knit (sleek performance spandex-jersey, NOT chunky corduroy!)
    rib = np.sin(u * 2.0 * np.pi * 160.0)
    weave = 0.45 * np.sin(v * 2.0 * np.pi * 220.0 + u * 2.0 * np.pi * 160.0)
    h = 0.65 * rib + 0.35 * weave

    # Sleek matte-satin deep charcoal-navy with delicate tonal athletic band trim
    base = np.zeros((size, size, 3), dtype=np.float32)
    heather = 0.008 * np.sin(u * 48.0) * np.cos(v * 64.0) + 0.005 * rib
    base[:, :, 0] = 0.088 + heather
    base[:, :, 1] = 0.104 + heather
    base[:, :, 2] = 0.142 + heather * 1.1
    # Subtle tonal athletic trim line near bottom elastic band (v ~ 0.15..0.18)
    trim = gauss(v, 0.17, 0.007)
    base += np.array([0.045, 0.060, 0.085], dtype=np.float32) * trim[:, :, None]

    dh_du = np.gradient(h, axis=1) * 7.5
    dh_dv = np.gradient(h, axis=0) * 5.0
    nx, ny, nz = -dh_du, dh_dv, np.ones_like(dh_du)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    normal = np.stack([nx / nlen * 0.5 + 0.5, ny / nlen * 0.5 + 0.5, nz / nlen * 0.5 + 0.5], axis=-1)

    rough = np.clip(0.66 - 0.05 * rib, 0.56, 0.78)

    p_alb = os.path.join(tex_dir, "wardrobe_albedo.png")
    p_nrm = os.path.join(tex_dir, "wardrobe_normal.png")
    p_rgh = os.path.join(tex_dir, "wardrobe_roughness.png")
    Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8), "RGB").save(p_alb)
    Image.fromarray((np.clip(normal, 0, 1) * 255).astype(np.uint8), "RGB").save(p_nrm)
    Image.fromarray((rough * 255).astype(np.uint8), "L").save(p_rgh)
    print(f"[tex] Saved wardrobe PBR textures in {tex_dir}")
    return dict(albedo=p_alb, normal=p_nrm, roughness=p_rgh)


# =====================================================================
# 4. BUILD GAME-READY PBR MATERIALS (glTF 2.0 + CYCLES COMPATIBLE!)
# =====================================================================
def _load_img(path, colorspace="sRGB"):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def setup_all_pbr_materials(body_obj, feat, hair_obj, ward, tex_dir):
    """Unwrap Body, bake HighPoly Normal & AO, generate PBR maps, and wire all Principled BSDF materials."""
    unwrap_body_clean(body_obj)
    body_tex = bake_body_normal_and_ao(body_obj, tex_dir, size=2048)
    eye_tex = generate_eye_iris_texture(tex_dir, size=1024)
    hair_tex = generate_hair_textures(tex_dir, size=1024)
    ward_tex = generate_wardrobe_textures(tex_dir, size=1024)

    # --- 1. Skin PBR Material (Principled BSDF with Subsurface + Normal + Roughness) ---
    m_skin = bpy.data.materials.new("Skin_PBR")
    m_skin.use_nodes = True
    nt = m_skin.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    n_alb = nt.nodes.new("ShaderNodeTexImage"); n_alb.image = _load_img(body_tex["albedo"], "sRGB")
    n_rgh = nt.nodes.new("ShaderNodeTexImage"); n_rgh.image = _load_img(body_tex["roughness"], "Non-Color")
    n_nrm = nt.nodes.new("ShaderNodeTexImage"); n_nrm.image = _load_img(body_tex["normal"], "Non-Color")
    n_nmap = nt.nodes.new("ShaderNodeNormalMap"); n_nmap.inputs["Strength"].default_value = 0.85

    nt.links.new(n_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(n_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(n_nrm.outputs["Color"], n_nmap.inputs["Color"])
    nt.links.new(n_nmap.outputs["Normal"], bsdf.inputs["Normal"])

    # Soft warm subsurface scattering in Cycles (balanced for fast rendering & warm skin glow!)
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.14
        bsdf.inputs["Subsurface Scale"].default_value = 0.006
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.22)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.36

    body_obj.data.materials.clear()
    body_obj.data.materials.append(m_skin)

    # --- 2. Eye PBR Material (glossy clearcoat cornea + detailed 1K iris map!) ---
    m_eye = bpy.data.materials.new("Eye_PBR")
    m_eye.use_nodes = True
    nt = m_eye.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    n_e = nt.nodes.new("ShaderNodeTexImage"); n_e.image = _load_img(eye_tex, "sRGB")
    nt.links.new(n_e.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.04
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.85
        bsdf.inputs["Coat Roughness"].default_value = 0.02
    feat["eye_l"].data.materials.clear(); feat["eye_l"].data.materials.append(m_eye)
    feat["eye_r"].data.materials.clear(); feat["eye_r"].data.materials.append(m_eye)

    # --- 3. Eyelashes & Eyebrows (deep rich espresso matching hair!) ---
    m_lash = bpy.data.materials.new("Eyelashes_PBR")
    m_lash.use_nodes = True
    b = m_lash.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.022, 0.012, 0.010, 1.0)
    b.inputs["Roughness"].default_value = 0.42
    feat["lashes"].data.materials.clear(); feat["lashes"].data.materials.append(m_lash)

    m_brow = bpy.data.materials.new("Eyebrows_PBR")
    m_brow.use_nodes = True
    b = m_brow.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.055, 0.026, 0.015, 1.0)
    b.inputs["Roughness"].default_value = 0.58
    feat["brows"].data.materials.clear(); feat["brows"].data.materials.append(m_brow)

    # --- 4. Teeth & Tongue ---
    m_teeth = bpy.data.materials.new("Teeth_PBR")
    m_teeth.use_nodes = True
    b = m_teeth.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.94, 0.91, 0.85, 1.0)
    b.inputs["Roughness"].default_value = 0.16
    feat["teeth_upper"].data.materials.clear(); feat["teeth_upper"].data.materials.append(m_teeth)
    feat["teeth_lower"].data.materials.clear(); feat["teeth_lower"].data.materials.append(m_teeth)

    m_tongue = bpy.data.materials.new("Tongue_PBR")
    m_tongue.use_nodes = True
    b = m_tongue.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.64, 0.24, 0.26, 1.0)
    b.inputs["Roughness"].default_value = 0.25
    feat["tongue"].data.materials.clear(); feat["tongue"].data.materials.append(m_tongue)

    # --- 5. Stylized Hair PBR Material (Velvety Rich Chestnut-Auburn + Subtle Silk Normal) ---
    m_hair = bpy.data.materials.new("Hair_PBR")
    m_hair.use_nodes = True
    nt = m_hair.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    n_ha = nt.nodes.new("ShaderNodeTexImage"); n_ha.image = _load_img(hair_tex["albedo"], "sRGB")
    n_hr = nt.nodes.new("ShaderNodeTexImage"); n_hr.image = _load_img(hair_tex["roughness"], "Non-Color")
    n_hn = nt.nodes.new("ShaderNodeTexImage"); n_hn.image = _load_img(hair_tex["normal"], "Non-Color")
    n_hnm = nt.nodes.new("ShaderNodeNormalMap"); n_hnm.inputs["Strength"].default_value = 0.16
    nt.links.new(n_ha.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(n_hr.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(n_hn.outputs["Color"], n_hnm.inputs["Color"])
    nt.links.new(n_hnm.outputs["Normal"], bsdf.inputs["Normal"])
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.18
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0
    hair_obj.data.materials.clear()
    hair_obj.data.materials.append(m_hair)

    # --- 6. Base Athletic Wardrobe PBR Material (Fine Knit Charcoal-Navy) ---
    m_ward = bpy.data.materials.new("Wardrobe_Base_PBR")
    m_ward.use_nodes = True
    nt = m_ward.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    n_wa = nt.nodes.new("ShaderNodeTexImage"); n_wa.image = _load_img(ward_tex["albedo"], "sRGB")
    n_wr = nt.nodes.new("ShaderNodeTexImage"); n_wr.image = _load_img(ward_tex["roughness"], "Non-Color")
    n_wn = nt.nodes.new("ShaderNodeTexImage"); n_wn.image = _load_img(ward_tex["normal"], "Non-Color")
    n_wnm = nt.nodes.new("ShaderNodeNormalMap"); n_wnm.inputs["Strength"].default_value = 0.26
    nt.links.new(n_wa.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(n_wr.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(n_wn.outputs["Color"], n_wnm.inputs["Color"])
    nt.links.new(n_wnm.outputs["Normal"], bsdf.inputs["Normal"])
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.25
    ward["bralette"].data.materials.clear(); ward["bralette"].data.materials.append(m_ward)
    ward["briefs"].data.materials.clear(); ward["briefs"].data.materials.append(m_ward)

    print("[pbr] Wired all game-ready PBR materials!")
    return dict(body=body_tex, eye=eye_tex, hair=hair_tex, wardrobe=ward_tex)
