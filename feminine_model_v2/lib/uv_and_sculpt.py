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
    """Synthesize seam-free 2K natural bare-skin PBR albedo + roughness (ZERO makeup!)."""
    ax = np.abs(wx)
    # Warm, luminous natural bare skin base (sculptural healthy peach-ivory — never chalky/washed-out!)
    base = np.zeros((size, size, 3), dtype=np.float32)
    base[:, :, 0] = 0.775
    base[:, :, 1] = 0.578
    base[:, :, 2] = 0.482

    # Subtle 3D seam-free organic skin undertone variation
    m1 = 0.5 + 0.5 * np.sin(wx * 38.0 + np.cos(wz * 34.0)) * np.cos(wy * 36.0 - wz * 29.0)
    m2 = 0.5 + 0.5 * np.sin(wx * 95.0 - wy * 88.0 + wz * 82.0)
    mottle = (m1 * 0.65 + m2 * 0.35) - 0.5
    base[:, :, 0] += mottle * 0.014
    base[:, :, 1] += mottle * 0.010
    base[:, :, 2] += mottle * 0.011

    # Gentle healthy face luminosity
    face_zone = smoothstep(1.468, 1.500, wz)
    base[:, :, 0] += 0.010 * face_zone
    base[:, :, 1] += 0.008 * face_zone
    base[:, :, 2] += 0.006 * face_zone

    front_face = smoothstep(-0.025, -0.062, wy) * face_zone

    # === 1. NATURAL BARE-FACE ANATOMICAL COLOR ZONES (ZERO MAKEUP!) ===
    # Ultra-subtle natural skin blood-flow warmth across cheeks, nose tip & outer ears (NOT blush makeup!)
    cheek_warm = gauss(ax, 0.042, 0.024) * gauss(wz, H["eye_z"] - 0.020, 0.020) * front_face
    nose_warm = gauss(ax, 0.0, 0.011) * gauss(wz, H["nose_tip_z"], 0.012) * front_face
    ear_warm = smoothstep(0.065, 0.075, ax) * gauss(wz, H["ear_z_mid"], 0.028)
    warm_w = np.clip(cheek_warm * 0.28 + nose_warm * 0.24 + ear_warm * 0.26, 0.0, 0.48)
    warm_col = np.array([0.78, 0.50, 0.44], dtype=np.float32)
    base = base * (1.0 - warm_w[:, :, None] * 0.44) + warm_col * (warm_w[:, :, None] * 0.44)

    # Subtle natural anatomical shading under petite nose tip & recessed nostril hollows (helps nose read clearly!)
    nos_hole = gauss(ax, 0.0058, 0.0024) * gauss(wz, H["nose_base_z"] + 0.0012, 0.0020) * smoothstep(-0.078, -0.084, wy) * front_face
    alar_sh  = gauss(ax, 0.0126, 0.0028) * gauss(wz, H["nose_base_z"] + 0.0040, 0.0038) * smoothstep(-0.074, -0.081, wy) * front_face
    nos_col  = np.array([0.45, 0.29, 0.25], dtype=np.float32)
    base = base * (1.0 - nos_hole[:, :, None] * 0.50) + nos_col * (nos_hole[:, :, None] * 0.50)
    base = base * (1.0 - alar_sh[:, :, None] * 0.18) + np.array([0.60, 0.43, 0.37], dtype=np.float32) * (alar_sh[:, :, None] * 0.18)

    # Whisper-soft natural anatomical eyelid crease & upper-socket depth (thin eyelid skin — ZERO eyeshadow!)
    eye_dx = (ax - H["eye_x"]) / 0.0155
    eye_dz = (wz - (H["eye_z"] + 0.0058)) / 0.0052
    lid_nat = np.exp(-0.5 * (eye_dx * eye_dx + eye_dz * eye_dz)) * front_face
    lid_col = np.array([0.65, 0.46, 0.39], dtype=np.float32)
    base = base * (1.0 - lid_nat[:, :, None] * 0.24) + lid_col * (lid_nat[:, :, None] * 0.24)

    # Very subtle 1 mm natural lash-root ambient occlusion right along upper eyelid margin (ZERO dark eyeliner!)
    eye_w = max(1e-4, H["eye_out_x"] - H["eye_in_x"])
    t_ey = np.clip((ax - H["eye_in_x"]) / eye_w, 0.0, 1.0)
    up_arch_z = H["eye_z"] + H["eye_top_h"] * (np.maximum(0.0, np.sin(np.pi * (t_ey ** 0.86))) ** 0.76) + H["eye_tilt"] * (t_ey - 0.42)
    lash_ao = (
        np.exp(-0.5 * ((wz - (up_arch_z + 0.0003)) / 0.0010) ** 2)
        * smoothstep(0.0, 0.14, t_ey) * smoothstep(1.0, 0.86, t_ey)
        * smoothstep(-0.068, -0.074, wy) * front_face
    )
    base = base * (1.0 - lash_ao[:, :, None] * 0.28) + np.array([0.28, 0.18, 0.15], dtype=np.float32) * (lash_ao[:, :, None] * 0.28)

    # Very subtle natural brow hair-follicle undertone directly beneath 3D eyebrows
    brow_u = (ax - 0.030) / 0.018
    brow_z_curve = H["brow_z"] + 0.0018 * np.exp(-0.5 * ((ax - 0.034) / 0.014) ** 2)
    brow_tone = np.exp(-0.5 * brow_u * brow_u - 0.5 * ((wz - brow_z_curve) / 0.0022) ** 2) * front_face
    base = base * (1.0 - brow_tone[:, :, None] * 0.14) + np.array([0.44, 0.32, 0.26], dtype=np.float32) * (brow_tone[:, :, None] * 0.14)

    # Natural bare rose-peach lips (softly feathered natural vermilion — ZERO lipstick!)
    mz = H["mouth_z"]
    my = H["mouth_y"]
    mw = H["mouth_hw"]
    t_lip = np.clip(ax / mw, 0.0, 1.0)
    slit_z = mz - 0.0004 * np.exp(-0.5 * (t_lip / 0.22) ** 2) + 0.0012 * (t_lip ** 2.1)
    cyl_y = my + 0.0120 * (t_lip ** 1.85)
    up_h = (0.0062 + 0.0018 * np.exp(-0.5 * ((t_lip - 0.24) / 0.20) ** 2)) * (1.0 - t_lip ** 1.85)
    lo_h = 0.0088 * (1.0 - t_lip ** 1.75)
    lip_x_m = smoothstep(mw * 1.02, mw * 0.82, ax)
    lip_up_m = smoothstep(slit_z + up_h + 0.0016, slit_z + up_h - 0.0009, wz) * smoothstep(slit_z - 0.0005, slit_z + 0.0004, wz)
    lip_lo_m = smoothstep(slit_z - lo_h - 0.0016, slit_z - lo_h + 0.0009, wz) * smoothstep(slit_z + 0.0005, slit_z - 0.0004, wz)
    lip_front = smoothstep(cyl_y + 0.0065, cyl_y + 0.0015, wy)
    lip_mask = np.clip((lip_up_m + lip_lo_m) * lip_x_m * lip_front, 0.0, 1.0)
    # Healthy natural bare rose-peach lips (softly rosier than skin, zero harsh dark slit!)
    lip_col = np.array([0.71, 0.42, 0.40], dtype=np.float32)
    seam_m = np.exp(-0.5 * ((wz - slit_z) / 0.0012) ** 2) * lip_mask
    base = base * (1.0 - lip_mask[:, :, None] * 0.64) + lip_col * (lip_mask[:, :, None] * 0.64)
    base *= (1.0 - seam_m[:, :, None] * 0.10)

    # Interior mouth pocket ONLY (behind lip slit, strictly front half of head wy < -0.015!)
    oral_m = (
        smoothstep(cyl_y + 0.0040, cyl_y + 0.0095, wy)
        * smoothstep(-0.015, -0.025, wy)
        * smoothstep(mw * 1.10, mw * 0.85, ax)
        * gauss(wz, mz, 0.014)
    )
    oral_col = np.array([0.44, 0.17, 0.19], dtype=np.float32)
    base = base * (1.0 - oral_m[:, :, None]) + oral_col * oral_m[:, :, None]

    # Subtle organic scalp hairline & temple root shadow matching hair_mesh._hairline_z_at_theta!
    th_h = np.arctan2(wx, np.maximum(0.005, -(wy - 0.005)))
    ang_f_h = np.abs(th_h)
    part_th = math.radians(18.0)
    d_part_h = np.abs(((th_h - part_th + np.pi) % (2.0 * np.pi)) - np.pi)
    front_wh = smoothstep(math.radians(72.0), math.radians(14.0), ang_f_h)
    side_wh  = smoothstep(math.radians(125.0), math.radians(62.0), ang_f_h) * (1.0 - front_wh)
    arch_oval_h = 0.006 * np.cos(np.minimum(np.pi * 0.5, ang_f_h * 1.6)) * front_wh
    z_hl = (
        1.536 + 0.036 * side_wh + 0.079 * front_wh + arch_oval_h
        + 0.005 * np.exp(-0.5 * (d_part_h / 0.20) ** 2) * front_wh
        - 0.010 * np.exp(-0.5 * ((ang_f_h - math.radians(48.0)) / 0.28) ** 2) * smoothstep(math.radians(82.0), math.radians(24.0), ang_f_h)
    )
    hl_wave = 0.0016 * np.sin(th_h * 29.0) + 0.0009 * np.cos(th_h * 63.0)
    scalp_root = smoothstep(z_hl - 0.004 + hl_wave, z_hl + 0.006 + hl_wave, wz) * smoothstep(1.52, 1.56, wz)
    scalp_col = np.array([0.28, 0.17, 0.12], dtype=np.float32)
    base = base * (1.0 - scalp_root[:, :, None] * 0.34) + scalp_col * (scalp_root[:, :, None] * 0.34)

    # === 2. BODY ANATOMICAL COLOR ZONES (joints, hands, feet, nails, areolae) ===
    knee_w = gauss(wz, 0.488, 0.032) * smoothstep(0.01, -0.04, wy)
    elbow_w = gauss(ax, 0.352, 0.030) * gauss(wz, 1.355, 0.035)
    hand_tip = smoothstep(0.61, 0.69, ax) * smoothstep(1.28, 1.33, wz)
    foot_warm = smoothstep(0.06, 0.01, wz)
    joint_w = np.clip(knee_w * 0.22 + elbow_w * 0.18 + hand_tip * 0.22 + foot_warm * 0.18, 0.0, 0.40)
    base = base * (1.0 - joint_w[:, :, None]) + np.array([0.79, 0.54, 0.48], dtype=np.float32) * joint_w[:, :, None]

    # Natural delicate areola & nipple tint aligned to natural teardrop v2.2 bust
    r_areola = np.hypot((ax - (P.BREAST_X + 0.005)) / 0.019, (wz - (P.BREAST_Z - 0.011)) / 0.019)
    areola_m = smoothstep(1.05, 0.72, r_areola) * smoothstep(-0.095, -0.125, wy)
    areola_col = np.array([0.68, 0.45, 0.42], dtype=np.float32)
    base = base * (1.0 - areola_m[:, :, None] * 0.58) + areola_col * (areola_m[:, :, None] * 0.58)

    # Natural clean fingernails & toenails
    fnail_m = smoothstep(0.674, 0.684, ax) * smoothstep(1.345, 1.354, wz)
    tnail_m = smoothstep(-0.125, -0.140, wy) * smoothstep(0.009, 0.015, wz) * smoothstep(0.025, 0.018, wz)
    nail_m = np.clip(fnail_m + tnail_m, 0.0, 1.0)
    nail_col = np.array([0.90, 0.78, 0.75], dtype=np.float32)
    base = base * (1.0 - nail_m[:, :, None] * 0.48) + nail_col * (nail_m[:, :, None] * 0.48)

    # Multiply subtle warm-tinted Ambient Occlusion (never muddy grey — soft warm terracotta shadow!)
    ao_soft = np.clip(ao_g, 0.24, 1.0)
    ao_tint = np.stack([
        0.87 + 0.13 * ao_soft,
        0.80 + 0.20 * ao_soft,
        0.76 + 0.24 * ao_soft,
    ], axis=-1)
    base = np.clip(base * ao_tint, 0.0, 1.0)

    # === 3. ANATOMICAL ROUGHNESS MAP ===
    rough = np.full((size, size), 0.47, dtype=np.float32)
    rough += mottle * 0.035
    t_zone = (gauss(ax, 0.0, 0.020) * gauss(wz, 1.59, 0.048) + cheek_warm * 0.5) * front_face
    rough -= 0.07 * np.clip(t_zone, 0.0, 1.0)
    rough = rough * (1.0 - lip_mask) + 0.30 * lip_mask
    rough = rough * (1.0 - nail_m) + 0.22 * nail_m
    rough = rough * (1.0 - oral_m) + 0.18 * oral_m
    rough = np.clip(rough, 0.16, 0.75)

    albedo_u8 = (np.flipud(base) * 255.0).clip(0, 255).astype(np.uint8)
    rough_u8 = (np.flipud(rough) * 255.0).clip(0, 255).astype(np.uint8)

    albedo_path = os.path.join(tex_dir, "body_albedo.png")
    rough_path = os.path.join(tex_dir, "body_roughness.png")
    Image.fromarray(albedo_u8, "RGB").save(albedo_path)
    Image.fromarray(rough_u8, "L").save(rough_path)
    print(f"[tex] Saved {albedo_path} and {rough_path}")
    return albedo_path, rough_path


# =====================================================================
# 3. HIGH-DETAIL EYE IRIS (6 NATURAL COLORS), HAIR, WISPS & FABRIC MAPS
# =====================================================================
# Default + 5 toggleable realistic natural eye colors (exported via glTF KHR_materials_variants!)
EYE_COLOR_SPECS = [
    # (variant_name, filename, inner_rgb, mid_rgb, outer_rgb, limbal_rgb, glow_rgb)
    ("EyeColor_00_ChestnutHazel", "eye_iris.png",
     (0.42, 0.26, 0.11), (0.25, 0.16, 0.085), (0.125, 0.090, 0.058), (0.045, 0.032, 0.024), (0.14, 0.10, 0.04)),
    ("EyeColor_01_SapphireBlue", "eye_iris_01_sapphire_blue.png",
     (0.32, 0.54, 0.72), (0.14, 0.34, 0.58), (0.075, 0.18, 0.36), (0.032, 0.068, 0.145), (0.08, 0.16, 0.24)),
    ("EyeColor_02_EmeraldGreen", "eye_iris_02_emerald_green.png",
     (0.44, 0.38, 0.14), (0.14, 0.38, 0.22), (0.070, 0.21, 0.13), (0.028, 0.082, 0.055), (0.09, 0.18, 0.08)),
    ("EyeColor_03_HoneyAmber", "eye_iris_03_honey_amber.png",
     (0.62, 0.42, 0.12), (0.44, 0.27, 0.075), (0.24, 0.14, 0.045), (0.078, 0.046, 0.024), (0.22, 0.14, 0.04)),
    ("EyeColor_04_DeepEspresso", "eye_iris_04_deep_espresso.png",
     (0.22, 0.12, 0.065), (0.125, 0.072, 0.044), (0.068, 0.042, 0.030), (0.028, 0.020, 0.018), (0.08, 0.045, 0.025)),
    ("EyeColor_05_SilverGrey", "eye_iris_05_silver_grey.png",
     (0.50, 0.54, 0.58), (0.31, 0.36, 0.42), (0.18, 0.22, 0.27), (0.068, 0.082, 0.105), (0.13, 0.15, 0.18)),
]


def _render_single_iris_texture(out_path, inner_rgb, mid_rgb, outer_rgb, limbal_rgb, glow_rgb, size=1024):
    """Synthesize a crisp, lifelike 1024x1024 iris texture (bright sclera + realistic r=0.365 iris!)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = (xx / size) - 0.5
    dy = (0.5 - (yy / size))  # +Y is UP in UV!
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    # Organic multi-frequency radial iris stroma fibers & delicate crypts
    fibers = (
        0.48 * np.sin(ang * 42.0 + 1.6 * np.sin(ang * 7.0))
        + 0.32 * np.sin(ang * 92.0 - 2.2 * np.cos(ang * 13.0) + r * 34.0)
        + 0.20 * np.cos(ang * 156.0 + r * 58.0)
    )
    fibers = 0.5 + 0.5 * fibers

    img = np.zeros((size, size, 3), dtype=np.float32)

    # Bright, clean, luminous natural off-white sclera (crisp contrast around realistic 10.6 mm iris!)
    sclera = np.array([0.955, 0.944, 0.932], dtype=np.float32)
    edge_pink = smoothstep(0.41, 0.495, r)
    sclera_px = sclera * (1.0 - edge_pink[:, :, None] * 0.14) + np.array([0.90, 0.72, 0.70]) * (edge_pink[:, :, None] * 0.14)
    top_shadow = smoothstep(0.08, 0.36, dy) * 0.18
    sclera_px *= (1.0 - top_shadow[:, :, None])
    img[:] = sclera_px

    # Realistic natural iris boundary at r = 0.365 (matches build_eyeball th <= 0.435 -> 10.6 mm iris!)
    t_iris = np.clip((r - 0.125) / (0.362 - 0.125), 0.0, 1.0)
    inner_col  = np.array(inner_rgb, dtype=np.float32)
    mid_col    = np.array(mid_rgb, dtype=np.float32)
    outer_col  = np.array(outer_rgb, dtype=np.float32)
    limbal_col = np.array(limbal_rgb, dtype=np.float32)

    c_ir = (inner_col * (1.0 - smoothstep(0.05, 0.42, t_iris))[:, :, None]
            + mid_col * (smoothstep(0.05, 0.42, t_iris) * (1.0 - smoothstep(0.46, 0.85, t_iris)))[:, :, None]
            + outer_col * smoothstep(0.46, 0.85, t_iris)[:, :, None])

    fiber_env = 1.0 - 0.80 * smoothstep(0.28, 0.355, r)
    c_ir *= (1.0 + (0.48 * fibers - 0.24)[:, :, None] * fiber_env[:, :, None])
    lower_glow = smoothstep(0.00, -0.22, dy) * (1.0 - smoothstep(0.28, 0.350, r)) * smoothstep(0.12, 0.18, r)
    c_ir += np.array(glow_rgb, dtype=np.float32) * lower_glow[:, :, None]
    # Natural upper-lid shadow darkening upper 30% of iris for depth & warmth
    c_ir *= (1.0 - smoothstep(0.03, 0.25, dy)[:, :, None] * 0.36)

    limbal_w = smoothstep(0.312, 0.348, r) * (1.0 - smoothstep(0.362, 0.372, r))
    c_ir = c_ir * (1.0 - limbal_w[:, :, None] * 0.85) + limbal_col * (limbal_w[:, :, None] * 0.85)

    iris_mask = 1.0 - smoothstep(0.360, 0.370, r)
    img = img * (1.0 - iris_mask[:, :, None]) + c_ir * iris_mask[:, :, None]

    # Crisp proportionate natural pupil (r = 0.125 -> ~3.6 mm natural daylight pupil!)
    pupil_mask = 1.0 - smoothstep(0.118, 0.132, r)
    img = img * (1.0 - pupil_mask[:, :, None]) + np.array([0.014, 0.013, 0.017], dtype=np.float32) * pupil_mask[:, :, None]

    Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8), "RGB").save(out_path)
    print(f"[tex] Saved {out_path}")
    return out_path


def generate_eye_iris_texture(tex_dir, size=1024):
    """Generate the default Chestnut-Hazel iris texture (kept for backward compatibility)."""
    os.makedirs(tex_dir, exist_ok=True)
    _, fname, c_in, c_mid, c_out, c_lim, c_glw = EYE_COLOR_SPECS[0]
    return _render_single_iris_texture(os.path.join(tex_dir, fname), c_in, c_mid, c_out, c_lim, c_glw, size=size)


def generate_all_eye_color_textures(tex_dir, size=1024):
    """Generate all 6 realistic Eye Color 1K iris textures (default + 5 in-game toggleable colors)."""
    os.makedirs(tex_dir, exist_ok=True)
    out = {}
    for vname, fname, c_in, c_mid, c_out, c_lim, c_glw in EYE_COLOR_SPECS:
        out[vname] = _render_single_iris_texture(
            os.path.join(tex_dir, fname), c_in, c_mid, c_out, c_lim, c_glw, size=size
        )
    return out


def generate_hair_textures(tex_dir, size=1024):
    """Generate velvety painterly stylized chestnut-auburn hair PBR maps (1024x1024, zero zebra stripes!)."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)          # across strand width
    v = 1.0 - (yy / float(size))  # Blender UV v=0 at bottom of PNG = crown root -> v=1 at top = tips!

    # Ultra-smooth directional silk hair flow (low-contrast painterly ribbons, zero high-contrast zebra lines!)
    wiggle = 0.012 * np.sin(v * 7.0 + u * 4.0)
    uu = u + wiggle
    s1 = np.sin(uu * 2.0 * np.pi * 6.0)
    s2 = np.sin(uu * 2.0 * np.pi * 16.0 + 1.1)
    s3 = np.sin(uu * 2.0 * np.pi * 38.0 + v * 2.5)
    height = 0.50 * s1 + 0.32 * s2 + 0.18 * s3
    h01 = np.clip(0.5 + 0.35 * height, 0.0, 1.0)

    # Lush painterly deep espresso roots -> warm chocolate-chestnut mid-lengths -> sunlit auburn-honey tips!
    root_dark = 0.68 + 0.32 * smoothstep(0.0, 0.36, v)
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
    """Generate sleek charcoal-navy ultra-fine matte performance athletic knit PBR maps (1024x1024)."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = yy / size

    # Ultra-fine silky performance spandex micro-weave (sleek modern activewear, zero chunky corduroy stripes!)
    rib = np.sin(u * 2.0 * np.pi * 340.0)
    weave = 0.50 * np.sin(v * 2.0 * np.pi * 380.0 + u * 2.0 * np.pi * 340.0)
    h = 0.55 * rib + 0.45 * weave

    base = np.zeros((size, size, 3), dtype=np.float32)
    heather = 0.004 * np.sin(u * 60.0) * np.cos(v * 80.0) + 0.002 * rib
    base[:, :, 0] = 0.088 + heather
    base[:, :, 1] = 0.104 + heather
    base[:, :, 2] = 0.142 + heather * 1.1
    trim = gauss(v, 0.17, 0.007)
    base += np.array([0.042, 0.056, 0.080], dtype=np.float32) * trim[:, :, None]

    dh_du = np.gradient(h, axis=1) * 3.8
    dh_dv = np.gradient(h, axis=0) * 3.0
    nx, ny, nz = -dh_du, dh_dv, np.ones_like(dh_du)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    normal = np.stack([nx / nlen * 0.5 + 0.5, ny / nlen * 0.5 + 0.5, nz / nlen * 0.5 + 0.5], axis=-1)

    rough = np.clip(0.68 - 0.03 * rib, 0.60, 0.78)

    p_alb = os.path.join(tex_dir, "wardrobe_albedo.png")
    p_nrm = os.path.join(tex_dir, "wardrobe_normal.png")
    p_rgh = os.path.join(tex_dir, "wardrobe_roughness.png")
    Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8), "RGB").save(p_alb)
    Image.fromarray((np.clip(normal, 0, 1) * 255).astype(np.uint8), "RGB").save(p_nrm)
    Image.fromarray((rough * 255).astype(np.uint8), "L").save(p_rgh)
    print(f"[tex] Saved wardrobe PBR textures in {tex_dir}")
    return dict(albedo=p_alb, normal=p_nrm, roughness=p_rgh)


def generate_eyebrow_texture(tex_dir, size=512):
    """Generate a soft, feathery natural eyebrow hair-stroke RGBA texture (zero hard sticker edge!)."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)          # 0 = inner head -> 1 = outer tail
    v = 1.0 - (yy / float(size))  # 0 = bottom edge -> 1 = top edge

    # Diagonal feathery brow hair strands angled naturally from inner-upward to outer-swept!
    shear = 0.22 + 0.55 * u
    coord = u * 95.0 - v * 28.0 * shear
    strands = (
        0.55 * np.sin(coord * 2.0 * np.pi)
        + 0.30 * np.sin(coord * 4.3 * np.pi + v * 11.0)
        + 0.15 * np.cos(coord * 8.1 * np.pi - u * 17.0)
    )
    strands_01 = np.clip(0.55 + 0.45 * strands, 0.0, 1.0)

    # Soft feathered alpha envelope: gentle airy inner start, silky top/bottom edge fade, wispy tail!
    a_inner = smoothstep(0.00, 0.18, u)
    a_outer = 1.0 - smoothstep(0.84, 1.00, u)
    a_vert  = smoothstep(0.02, 0.28, v) * (1.0 - smoothstep(0.72, 0.98, v))
    alpha = np.clip(a_inner * a_outer * a_vert * (0.64 + 0.36 * strands_01), 0.0, 0.96)

    # Natural warm chestnut-espresso brow hair variation (matches hair roots!)
    c_dark = np.array([0.072, 0.038, 0.022], dtype=np.float32)
    c_mid  = np.array([0.135, 0.074, 0.044], dtype=np.float32)
    rgb = c_dark * (1.0 - strands_01)[:, :, None] + c_mid * strands_01[:, :, None]

    rgba = np.concatenate([np.clip(rgb, 0.0, 1.0), alpha[:, :, None]], axis=-1)
    p_brow = os.path.join(tex_dir, "eyebrow_albedo.png")
    Image.fromarray((rgba * 255.0).astype(np.uint8), "RGBA").save(p_brow)
    print(f"[tex] Saved {p_brow}")
    return p_brow


def generate_eyelash_texture(tex_dir, size=512):
    """Generate a soft feathery individual-strand natural eyelash RGBA texture (ZERO solid eyeliner bar!)."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)          # 0 = inner corner -> 1 = outer corner
    v = 1.0 - (yy / float(size))  # 0 = eyelid root -> 1 = delicate lash tips

    # Fine delicate fanning individual lashes angled gently outward along eyelid!
    fan = u + 0.055 * (u - 0.35) * v
    s1 = 0.5 + 0.5 * np.sin(fan * 2.0 * np.pi * 46.0)
    s2 = 0.5 + 0.5 * np.sin(fan * 2.0 * np.pi * 78.0 + 1.4)
    clump = 0.5 + 0.5 * np.sin(fan * 2.0 * np.pi * 19.0 + 0.6)
    lash_len = 0.42 + 0.48 * (0.55 * s1 + 0.30 * s2 + 0.15 * clump)
    # Taper gently shorter at inner corner & extreme outer corner
    edge_env = smoothstep(0.00, 0.16, u) * (1.0 - smoothstep(0.90, 1.00, u))
    lash_len = lash_len * (0.35 + 0.65 * edge_env)

    # Dense soft root along eyelid margin (v < 0.25) -> feathery tapering tips fading cleanly to alpha=0!
    strand_mask = smoothstep(0.28, 0.72, 0.60 * s1 + 0.40 * s2)
    tip_fade = 1.0 - smoothstep(lash_len * 0.55, lash_len, v)
    root_solid = 1.0 - smoothstep(0.05, 0.30, v)
    alpha = np.clip((root_solid * 0.88 + (1.0 - root_solid) * strand_mask * 0.92) * tip_fade * (0.25 + 0.75 * edge_env), 0.0, 0.94)

    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb[:, :, 0] = 0.036 + 0.014 * v
    rgb[:, :, 1] = 0.022 + 0.009 * v
    rgb[:, :, 2] = 0.016 + 0.006 * v

    rgba = np.concatenate([rgb, alpha[:, :, None]], axis=-1)
    p_lash = os.path.join(tex_dir, "eyelash_albedo.png")
    Image.fromarray((rgba * 255.0).astype(np.uint8), "RGBA").save(p_lash)
    print(f"[tex] Saved {p_lash}")
    return p_lash


def generate_hair_wisps_texture(tex_dir, width=1024, height=512):
    """Generate whisper-soft, ultra-fine feathered baby-hair hairline blend RGBA texture (ZERO barcode stripes!)."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / float(width)           # across hairline width
    v = 1.0 - (yy / float(height))  # Blender UV v=0 at bottom of PNG = crown root -> v=1 at top = wispy forehead tips!

    # Organic high-frequency micro-hair feathering with gentle side-swept curvature (NO coarse vertical comb bars!)
    uu = u + 0.055 * (v ** 1.3) + 0.009 * np.sin(v * 6.0 + u * 18.0)
    f1 = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 68.0 + 0.7 * np.sin(u * 2.0 * np.pi * 7.0))
    f2 = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 145.0 - 1.2 * np.cos(u * 2.0 * np.pi * 13.0))
    f3 = 0.5 + 0.5 * np.cos(uu * 2.0 * np.pi * 240.0 + v * 5.0)
    micro = 0.42 * f1 + 0.36 * f2 + 0.22 * f3

    # Organic soft scalloped baby-hair edge variation (breaks hairline into natural feathery micro-clumps)
    clump = (
        0.50
        + 0.22 * np.sin(u * 2.0 * np.pi * 5.0 + 0.4)
        + 0.16 * np.sin(u * 2.0 * np.pi * 11.0 - 1.1)
        + 0.12 * np.cos(u * 2.0 * np.pi * 23.0 + 0.8)
    )
    tip_reach = np.clip(0.45 + 0.46 * clump + 0.10 * f1, 0.35, 0.96)

    # Silky smooth fade-in from tucked crown root (v=0..0.18) -> whisper-soft feathered dissolve to 0 by tip_reach!
    root_fade = smoothstep(0.00, 0.18, v)
    tip_fade  = (1.0 - smoothstep(0.24, tip_reach, v)) ** 1.35
    soft_base = (1.0 - smoothstep(0.18, 0.52, v)) * 0.42
    strand_w  = smoothstep(0.36, 0.78, micro) * 0.58
    alpha = np.clip(root_fade * tip_fade * (soft_base + strand_w), 0.0, 0.74)

    # Match warm dark espresso-chestnut hair root color seamlessly
    c_dark = np.array([0.078, 0.040, 0.025], dtype=np.float32)
    c_mid  = np.array([0.145, 0.076, 0.046], dtype=np.float32)
    rgb = c_dark * (1.0 - micro)[:, :, None] + c_mid * micro[:, :, None]

    rgba = np.concatenate([np.clip(rgb, 0.0, 1.0), alpha[:, :, None]], axis=-1)
    p_wisp = os.path.join(tex_dir, "hair_wisps_albedo.png")
    Image.fromarray((rgba * 255.0).astype(np.uint8), "RGBA").save(p_wisp)
    print(f"[tex] Saved {p_wisp}")
    return p_wisp


def generate_stubble_texture(tex_dir, size=1024):
    """Generate 1024x1024 feathered RGBA designer stubble bristle map matching Hair_PBR color."""
    os.makedirs(tex_dir, exist_ok=True)
    rng = np.random.default_rng(707)

    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]

    bristle = np.zeros((size, size), dtype=np.float32)
    n_hairs = 34000
    xs = rng.uniform(0.03, 0.97, n_hairs)
    ys = rng.uniform(0.03, 0.97, n_hairs)
    lens = rng.integers(3, 7, n_hairs)
    intens = rng.uniform(0.65, 1.00, n_hairs).astype(np.float32)
    ix = (xs * (size - 3)).astype(np.int32)
    iy = (ys * (size - 7)).astype(np.int32)
    for dy in range(6):
        mask = dy < lens
        yy = np.clip(iy[mask] + dy, 0, size - 1)
        xx = np.clip(ix[mask] + (dy // 3), 0, size - 1)
        w = intens[mask] * (1.0 - 0.14 * dy)
        np.maximum.at(bristle, (yy, xx), w)
        xx2 = np.clip(xx + 1, 0, size - 1)
        np.maximum.at(bristle, (yy, xx2), w * 0.65)

    fine_noise = (
        0.5
        + 0.25 * np.sin(u * 2.0 * np.pi * 83.0 + np.cos(v * 2.0 * np.pi * 61.0) * 1.4)
        + 0.25 * np.cos(v * 2.0 * np.pi * 97.0 - np.sin(u * 2.0 * np.pi * 71.0) * 1.2)
    )
    haze = 0.34 * (0.65 + 0.35 * fine_noise)

    edge_jit = 0.030 * np.sin(u * 2.0 * np.pi * 11.0 + 0.7) + 0.018 * np.cos(v * 2.0 * np.pi * 13.0)
    fade_u = smoothstep(0.02, 0.14, u + edge_jit * 0.6) * smoothstep(0.02, 0.14, (1.0 - u) - edge_jit * 0.6)
    fade_v = smoothstep(0.02, 0.15, v + edge_jit) * smoothstep(0.02, 0.20, (1.0 - v) - edge_jit)
    density = 0.82 + 0.18 * np.sin(np.pi * u) * (0.55 + 0.45 * np.sin(np.pi * v))

    alpha = np.clip(fade_u * fade_v * density * (haze + 0.72 * bristle), 0.0, 0.86)

    c_dark = np.array([0.058, 0.031, 0.019], dtype=np.float32)
    c_mid  = np.array([0.128, 0.072, 0.045], dtype=np.float32)
    rgb = c_dark * (1.0 - bristle * 0.60)[:, :, None] + c_mid * (bristle * 0.60)[:, :, None]

    rgba = np.concatenate([np.clip(rgb, 0.0, 1.0), alpha[:, :, None]], axis=-1)
    p_stub = os.path.join(tex_dir, "facial_hair_stubble_albedo.png")
    Image.fromarray((rgba * 255.0).astype(np.uint8), "RGBA").save(p_stub)
    print(f"[tex] Saved {p_stub}")
    return p_stub


# =====================================================================
# 4. BUILD GAME-READY PBR MATERIALS (glTF 2.0 + CYCLES COMPATIBLE!)
# =====================================================================
def _load_img(path, colorspace="sRGB"):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def _make_eye_material(mat_name, img_path):
    m = bpy.data.materials.new(mat_name)
    m.use_nodes = True
    m.use_fake_user = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    n_e = nt.nodes.new("ShaderNodeTexImage"); n_e.image = _load_img(img_path, "sRGB")
    nt.links.new(n_e.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.055
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.74
        bsdf.inputs["Coat Roughness"].default_value = 0.048
    return m


def _register_eye_color_variants(eye_objs, eye_mats):
    """Register all 6 Eye Color PBR materials via official glTF 2.0 KHR_materials_variants!"""
    addon = bpy.context.preferences.addons.get("io_scene_gltf2")
    if addon and hasattr(addon.preferences, "KHR_materials_variants_ui"):
        addon.preferences.KHR_materials_variants_ui = True

    scene = bpy.context.scene
    if not hasattr(scene, "gltf2_KHR_materials_variants_variants"):
        print("[pbr] Warning: KHR_materials_variants extension not available on scene")
        return

    sc_vars = scene.gltf2_KHR_materials_variants_variants
    sc_vars.clear()
    var_names = list(eye_mats.keys())
    for idx, vname in enumerate(var_names):
        v = sc_vars.add()
        v.name = vname
        v.variant_idx = idx

    for obj in eye_objs:
        me = obj.data
        me.materials.clear()
        me.materials.append(eye_mats[var_names[0]])  # Default Chestnut-Hazel in slot 0
        if hasattr(me, "gltf2_variant_mesh_data"):
            me.gltf2_variant_mesh_data.clear()
            for idx, vname in enumerate(var_names):
                vd = me.gltf2_variant_mesh_data.add()
                vd.material_slot_index = 0
                vd.material = eye_mats[vname]
                vp = vd.variants.add()
                vp.variant.variant_idx = idx
                vp.variant.name = vname
    print(f"[pbr] Registered {len(var_names)} glTF KHR_materials_variants Eye Colors on Eye_L & Eye_R!")


def setup_all_pbr_materials(body_obj, feat, hair_obj, ward, tex_dir, hair_wisps_obj=None, facial_hair=None, shirts=None, pants=None, footwear=None):
    """Unwrap Body, bake HighPoly Normal & AO, generate PBR maps, and wire all Principled BSDF materials."""
    unwrap_body_clean(body_obj)
    body_tex = bake_body_normal_and_ao(body_obj, tex_dir, size=2048)
    eye_tex_map = generate_all_eye_color_textures(tex_dir, size=1024)
    brow_tex = generate_eyebrow_texture(tex_dir, size=512)
    lash_tex = generate_eyelash_texture(tex_dir, size=512)
    hair_tex = generate_hair_textures(tex_dir, size=1024)
    hair_wisp_tex = generate_hair_wisps_texture(tex_dir, width=1024, height=512)
    stubble_tex = generate_stubble_texture(tex_dir, size=1024) if facial_hair is not None else None
    ward_tex = generate_wardrobe_textures(tex_dir, size=1024)

    # --- 1. Skin PBR Material (Principled BSDF with Subsurface + Normal + Roughness) ---
    m_skin = bpy.data.materials.new("Skin_PBR")
    m_skin.use_nodes = True
    nt = m_skin.node_tree
    bsdf = nt.nodes["Principled BSDF"]

    n_alb = nt.nodes.new("ShaderNodeTexImage"); n_alb.image = _load_img(body_tex["albedo"], "sRGB")
    n_rgh = nt.nodes.new("ShaderNodeTexImage"); n_rgh.image = _load_img(body_tex["roughness"], "Non-Color")
    n_nrm = nt.nodes.new("ShaderNodeTexImage"); n_nrm.image = _load_img(body_tex["normal"], "Non-Color")
    n_nmap = nt.nodes.new("ShaderNodeNormalMap"); n_nmap.inputs["Strength"].default_value = 0.82

    nt.links.new(n_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(n_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(n_nrm.outputs["Color"], n_nmap.inputs["Color"])
    nt.links.new(n_nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.14
        bsdf.inputs["Subsurface Scale"].default_value = 0.006
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.22)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35

    body_obj.data.materials.clear()
    body_obj.data.materials.append(m_skin)

    # --- 2. Eye PBR Materials (Default + 5 Toggleable Eye Colors via KHR_materials_variants!) ---
    eye_mats = {}
    for idx, (vname, _fname, *_rest) in enumerate(EYE_COLOR_SPECS):
        m_name = "Eye_PBR" if idx == 0 else f"Eye_PBR_{vname}"
        eye_mats[vname] = _make_eye_material(m_name, eye_tex_map[vname])
    _register_eye_color_variants([feat["eye_l"], feat["eye_r"]], eye_mats)

    # --- 3. Feathered Natural Eyelashes & Eyebrows (soft espresso/chestnut brown, zero stark black slab!) ---
    m_lash = bpy.data.materials.new("Eyelashes_PBR")
    m_lash.use_nodes = True
    m_lash.blend_method = "BLEND"
    nt_l = m_lash.node_tree
    b = nt_l.nodes["Principled BSDF"]
    n_ls = nt_l.nodes.new("ShaderNodeTexImage"); n_ls.image = _load_img(lash_tex, "sRGB")
    nt_l.links.new(n_ls.outputs["Color"], b.inputs["Base Color"])
    nt_l.links.new(n_ls.outputs["Alpha"], b.inputs["Alpha"])
    b.inputs["Roughness"].default_value = 0.48
    feat["lashes"].data.materials.clear(); feat["lashes"].data.materials.append(m_lash)

    m_brow = bpy.data.materials.new("Eyebrows_PBR")
    m_brow.use_nodes = True
    m_brow.blend_method = "BLEND"
    nt_b = m_brow.node_tree
    b = nt_b.nodes["Principled BSDF"]
    n_br = nt_b.nodes.new("ShaderNodeTexImage"); n_br.image = _load_img(brow_tex, "sRGB")
    nt_b.links.new(n_br.outputs["Color"], b.inputs["Base Color"])
    nt_b.links.new(n_br.outputs["Alpha"], b.inputs["Alpha"])
    b.inputs["Roughness"].default_value = 0.64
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

    # --- 5. Stylized Hair, Feathered Hairline Wisps & 5 Facial Hair Variants ---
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

    if hair_wisps_obj is not None:
        m_hw = bpy.data.materials.new("Hair_Wisps_PBR")
        m_hw.use_nodes = True
        m_hw.blend_method = "BLEND"
        nt_w = m_hw.node_tree
        bw = nt_w.nodes["Principled BSDF"]
        n_hwa = nt_w.nodes.new("ShaderNodeTexImage"); n_hwa.image = _load_img(hair_wisp_tex, "sRGB")
        nt_w.links.new(n_hwa.outputs["Color"], bw.inputs["Base Color"])
        nt_w.links.new(n_hwa.outputs["Alpha"], bw.inputs["Alpha"])
        bw.inputs["Roughness"].default_value = 0.56
        if "Specular IOR Level" in bw.inputs:
            bw.inputs["Specular IOR Level"].default_value = 0.14
        hair_wisps_obj.data.materials.clear()
        hair_wisps_obj.data.materials.append(m_hw)

    if facial_hair is not None:
        m_stub = bpy.data.materials.new("FacialHair_Stubble_PBR")
        m_stub.use_nodes = True
        m_stub.blend_method = "BLEND"
        nt_s = m_stub.node_tree
        bs = nt_s.nodes["Principled BSDF"]
        n_sa = nt_s.nodes.new("ShaderNodeTexImage"); n_sa.image = _load_img(stubble_tex, "sRGB")
        nt_s.links.new(n_sa.outputs["Color"], bs.inputs["Base Color"])
        nt_s.links.new(n_sa.outputs["Alpha"], bs.inputs["Alpha"])
        bs.inputs["Roughness"].default_value = 0.62
        if "Specular IOR Level" in bs.inputs:
            bs.inputs["Specular IOR Level"].default_value = 0.14
        for fh_name, fh_obj in facial_hair["by_name"].items():
            fh_obj.data.materials.clear()
            fh_obj.data.materials.append(m_stub if fh_name == "FacialHair_01_Stubble" else m_hair)

    # --- 6. Base Athletic Wardrobe PBR Material (Ultra-Fine Matte Performance Knit) ---
    m_ward = bpy.data.materials.new("Wardrobe_Base_PBR")
    m_ward.use_nodes = True
    nt = m_ward.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    n_wa = nt.nodes.new("ShaderNodeTexImage"); n_wa.image = _load_img(ward_tex["albedo"], "sRGB")
    n_wr = nt.nodes.new("ShaderNodeTexImage"); n_wr.image = _load_img(ward_tex["roughness"], "Non-Color")
    n_wn = nt.nodes.new("ShaderNodeTexImage"); n_wn.image = _load_img(ward_tex["normal"], "Non-Color")
    n_wnm = nt.nodes.new("ShaderNodeNormalMap"); n_wnm.inputs["Strength"].default_value = 0.14
    nt.links.new(n_wa.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(n_wr.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(n_wn.outputs["Color"], n_wnm.inputs["Color"])
    nt.links.new(n_wnm.outputs["Normal"], bsdf.inputs["Normal"])
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.22
    ward["bralette"].data.materials.clear(); ward["bralette"].data.materials.append(m_ward)
    ward["briefs"].data.materials.clear(); ward["briefs"].data.materials.append(m_ward)

    shirt_tex = {}
    if shirts is not None:
        from .shirt_textures import setup_shirt_pbr_materials
        shirt_tex = setup_shirt_pbr_materials(shirts, tex_dir, size=1024)

    pants_tex = {}
    if pants is not None:
        from .pants_textures import setup_pants_pbr_materials
        pants_tex = setup_pants_pbr_materials(pants, tex_dir, size=1024)

    footwear_tex = {}
    if footwear is not None:
        from .footwear_textures import setup_footwear_pbr_materials
        footwear_tex = setup_footwear_pbr_materials(footwear, tex_dir, size=1024)

    print("[pbr] Wired all game-ready PBR materials (including 6 Eye Colors, Hair_Wisps, 5 Facial Hair, 5 Shirts, 5 Pants & 5 Footwear)!")
    return dict(
        body=body_tex, eye=eye_tex_map, eye_mats=eye_mats,
        hair=hair_tex, hair_wisps=hair_wisp_tex, stubble=stubble_tex,
        wardrobe=ward_tex, shirts=shirt_tex, pants=pants_tex, footwear=footwear_tex,
    )
