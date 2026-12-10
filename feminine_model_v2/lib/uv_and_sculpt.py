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
    t_ey = np.clip((ax - (H["eye_x"] - 0.0122)) / 0.0246, 0.0, 1.0)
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

    # === 2. BODY ANATOMICAL COLOR ZONES (joints, hands, feet, nails, areolae) ===
    knee_w = gauss(wz, 0.488, 0.032) * smoothstep(0.01, -0.04, wy)
    elbow_w = gauss(ax, 0.352, 0.030) * gauss(wz, 1.355, 0.035)
    hand_tip = smoothstep(0.61, 0.69, ax) * smoothstep(1.28, 1.33, wz)
    foot_warm = smoothstep(0.06, 0.01, wz)
    joint_w = np.clip(knee_w * 0.22 + elbow_w * 0.18 + hand_tip * 0.22 + foot_warm * 0.18, 0.0, 0.40)
    base = base * (1.0 - joint_w[:, :, None]) + np.array([0.79, 0.54, 0.48], dtype=np.float32) * joint_w[:, :, None]

    # Natural delicate areola & nipple tint on bare anatomical body (aligned to fuller v2.1 bust!)
    r_areola = np.hypot((ax - (P.BREAST_X + 0.006)) / 0.020, (wz - (P.BREAST_Z - 0.018)) / 0.020)
    areola_m = smoothstep(1.05, 0.72, r_areola) * smoothstep(-0.105, -0.135, wy)
    areola_col = np.array([0.68, 0.44, 0.41], dtype=np.float32)
    base = base * (1.0 - areola_m[:, :, None] * 0.62) + areola_col * (areola_m[:, :, None] * 0.62)

    # Natural clean fingernails & toenails
    fnail_m = smoothstep(0.674, 0.684, ax) * smoothstep(1.345, 1.354, wz)
    tnail_m = smoothstep(-0.125, -0.140, wy) * smoothstep(0.009, 0.015, wz) * smoothstep(0.025, 0.018, wz)
    nail_m = np.clip(fnail_m + tnail_m, 0.0, 1.0)
    nail_col = np.array([0.90, 0.78, 0.75], dtype=np.float32)
    base = base * (1.0 - nail_m[:, :, None] * 0.48) + nail_col * (nail_m[:, :, None] * 0.48)

    # Multiply subtle warm-tinted Ambient Occlusion (never muddy grey — soft warm terracotta shadow!)
    ao_soft = np.clip(ao_g, 0.22, 1.0)
    ao_tint = np.stack([
        0.86 + 0.14 * ao_soft,
        0.78 + 0.22 * ao_soft,
        0.74 + 0.26 * ao_soft,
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
# 3. HIGH-DETAIL EYE IRIS, STYLIZED HAIR & ATHLETIC FABRIC PBR MAPS
# =====================================================================
def generate_eye_iris_texture(tex_dir, size=1024):
    """Generate a soulful, luminous natural warm chestnut-hazel iris texture (1024x1024)."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = (xx / size) - 0.5
    dy = (0.5 - (yy / size))  # +Y is UP in UV!
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    # Organic multi-frequency radial iris stroma fibers & delicate crypts
    fibers = (
        0.48 * np.sin(ang * 42.0 + 1.6 * np.sin(ang * 7.0))
        + 0.32 * np.sin(ang * 92.0 - 2.2 * np.cos(ang * 13.0) + r * 32.0)
        + 0.20 * np.cos(ang * 156.0 + r * 55.0)
    )
    fibers = 0.5 + 0.5 * fibers

    img = np.zeros((size, size, 3), dtype=np.float32)

    # Soft natural warm off-white sclera with delicate peripheral warmth & upper-lid shadow
    sclera = np.array([0.925, 0.912, 0.898], dtype=np.float32)
    edge_pink = smoothstep(0.39, 0.49, r)
    sclera_px = sclera * (1.0 - edge_pink[:, :, None] * 0.16) + np.array([0.88, 0.68, 0.66]) * (edge_pink[:, :, None] * 0.16)
    top_shadow = smoothstep(0.06, 0.34, dy) * 0.28
    sclera_px *= (1.0 - top_shadow[:, :, None])
    img[:] = sclera_px

    # Full, soulful, appealing iris radius (r_iris = 0.382 -> ~12.8 mm natural-pretty proportion!)
    t_iris = np.clip((r - 0.138) / (0.378 - 0.138), 0.0, 1.0)
    inner_col  = np.array([0.40, 0.25, 0.11], dtype=np.float32)   # warm honey-amber ring
    mid_col    = np.array([0.24, 0.155, 0.085], dtype=np.float32) # rich soulful chestnut-hazel
    outer_col  = np.array([0.12, 0.088, 0.058], dtype=np.float32) # deep warm espresso-olive outer
    limbal_col = np.array([0.042, 0.030, 0.024], dtype=np.float32)

    c_ir = (inner_col * (1.0 - smoothstep(0.05, 0.42, t_iris))[:, :, None]
            + mid_col * (smoothstep(0.05, 0.42, t_iris) * (1.0 - smoothstep(0.45, 0.84, t_iris)))[:, :, None]
            + outer_col * smoothstep(0.45, 0.84, t_iris)[:, :, None])

    c_ir *= (0.76 + 0.48 * fibers[:, :, None])
    lower_glow = smoothstep(0.00, -0.24, dy) * (1.0 - smoothstep(0.30, 0.37, r)) * smoothstep(0.13, 0.19, r)
    c_ir += np.array([0.14, 0.10, 0.04], dtype=np.float32) * lower_glow[:, :, None]
    # Natural upper-lid shadow darkening upper 35% of iris for depth & warmth!
    c_ir *= (1.0 - smoothstep(0.02, 0.26, dy)[:, :, None] * 0.45)

    limbal_w = smoothstep(0.315, 0.360, r) * (1.0 - smoothstep(0.376, 0.394, r))
    c_ir = c_ir * (1.0 - limbal_w[:, :, None] * 0.82) + limbal_col * (limbal_w[:, :, None] * 0.82)

    iris_mask = 1.0 - smoothstep(0.374, 0.396, r)
    img = img * (1.0 - iris_mask[:, :, None]) + c_ir * iris_mask[:, :, None]

    # Soft, expressive natural pupil
    pupil_mask = 1.0 - smoothstep(0.134, 0.148, r)
    img = img * (1.0 - pupil_mask[:, :, None]) + np.array([0.014, 0.013, 0.017], dtype=np.float32) * pupil_mask[:, :, None]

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
    brow_tex = generate_eyebrow_texture(tex_dir, size=512)
    lash_tex = generate_eyelash_texture(tex_dir, size=512)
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

    # --- 2. Eye PBR Material (luminous wet cornea + detailed 1K warm hazel iris map!) ---
    m_eye = bpy.data.materials.new("Eye_PBR")
    m_eye.use_nodes = True
    nt = m_eye.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    n_e = nt.nodes.new("ShaderNodeTexImage"); n_e.image = _load_img(eye_tex, "sRGB")
    nt.links.new(n_e.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.06
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.72
        bsdf.inputs["Coat Roughness"].default_value = 0.055
    feat["eye_l"].data.materials.clear(); feat["eye_l"].data.materials.append(m_eye)
    feat["eye_r"].data.materials.clear(); feat["eye_r"].data.materials.append(m_eye)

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

    print("[pbr] Wired all game-ready PBR materials!")
    return dict(body=body_tex, eye=eye_tex, hair=hair_tex, wardrobe=ward_tex)
