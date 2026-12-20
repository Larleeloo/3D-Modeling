"""Clean anatomical UV unwrap, high-poly masculine anatomical sculpt (~145k tris),
Cycles Normal/AO baking, and high-resolution PBR texture generation (Skin, 6 KHR Eye
Colors, Hair, Hair_Wisps, Eyebrows, Eyelashes, Base_Boxers).

Matches feminine_model_v2's exact stylized bare-skin PBR standard (clean-shaven,
zero makeup) with sculpted athletic masculine anatomy baked into 2K Normal & AO maps.
"""

import math
import os
import bpy
import bmesh
import numpy as np
from PIL import Image

from . import proportions as P
from .hair_mesh import hairline_z_at_theta
from .math_utils import smoothstep, gauss

H = P.HEAD


# =====================================================================
# 1. CLEAN ANATOMICAL UV UNWRAP (2.15x FACE TEXEL PRIORITY!)
# =====================================================================
def unwrap_body_clean(body_obj):
    """Mark clean anatomical seams on Body+Head, unwrap angle-based, and boost Head/Face texel density."""
    bpy.context.view_layer.objects.active = body_obj
    bpy.ops.object.mode_set(mode="EDIT")
    me = body_obj.data
    bm = bmesh.from_edit_mesh(me)
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    for e in bm.edges:
        e.seam = False

    for e in bm.edges:
        v0, v1 = e.verts[0].co, e.verts[1].co
        mid = (v0 + v1) * 0.5
        dz = abs(v0.z - v1.z)
        dx = abs(v0.x - v1.x)

        # 1. Neck-to-head loop seam at Z ~ 1.524..1.536
        if 1.524 < mid.z < 1.536 and dz < 0.008 and abs(mid.x) < 0.08:
            e.seam = True
        # 2. Vertical back midline seam (X=0, Y > 0) from crotch up to crown
        if abs(v0.x) < 0.003 and abs(v1.x) < 0.003 and mid.y > 0.015 and mid.z > 0.850:
            e.seam = True
        # 3. Shoulder arm-root loop seams (|X| ~ 0.194..0.214)
        if 0.194 < abs(mid.x) < 0.214 and dx < 0.008 and mid.z > 1.34:
            e.seam = True
        # 4. Arm underside seam (along back-bottom of arms from shoulder to wrist)
        if 0.205 < abs(mid.x) < 0.630 and mid.z < 1.404 and mid.y > 0.012:
            if dx > dz * 1.2:
                e.seam = True
        # 5. Wrist perimeter seam (|X| ~ 0.620..0.632)
        if 0.620 < abs(mid.x) < 0.632 and dx < 0.006:
            e.seam = True
        # 6. Hand perimeter seam (splits dorsal +Z and palmar -Z cleanly)
        if abs(mid.x) > 0.630 and abs(mid.z - 1.400) < 0.010 and abs(mid.y - 0.006) > 0.016:
            if dx > dz:
                e.seam = True
        # 7. Hip/upper thigh leg-root loop (Z ~ 0.834..0.854)
        if 0.834 < mid.z < 0.854 and dz < 0.008:
            e.seam = True
        # 8. Leg inner seam (medial side from crotch down to ankle)
        if 0.095 < mid.z < 0.842 and abs(mid.x) < 0.052 and abs(mid.y - 0.015) < 0.028:
            if dz > dx * 1.2:
                e.seam = True
        # 9. Ankle perimeter seam (Z ~ 0.086..0.100)
        if 0.086 < mid.z < 0.100 and dz < 0.007:
            e.seam = True
        # 10. Foot sole rim seam (Z ~ 0.002..0.014)
        if 0.002 < mid.z < 0.014 and dz < 0.006 and mid.y < 0.095:
            e.seam = True

    bmesh.update_edit_mesh(me)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.008)

    # Boost Head/Face UV island scale by 2.15x for crisp facial PBR detail!
    bm = bmesh.from_edit_mesh(me)
    uv_layer = bm.loops.layers.uv.verify()
    head_uvs = []
    for f in bm.faces:
        c = f.calc_center_median()
        if c.z > 1.530:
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
    print("[uv] Unwrapped masculine Body+Head with 2.15x face texel priority!")


# =====================================================================
# 2. HIGH-POLY MASCULINE SCULPT + CYCLES NORMAL & AO BAKING
# =====================================================================
def _highpoly_detail_displace(hp_obj):
    """Apply crisp athletic masculine anatomical & micro-skin sculpting onto subdivided Body_HighPoly."""
    me = hp_obj.data
    n = len(me.vertices)
    co = np.empty((n, 3), dtype=np.float64)
    nor = np.empty((n, 3), dtype=np.float64)
    me.vertices.foreach_get("co", co.ravel())
    me.vertices.foreach_get("normal", nor.ravel())

    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    ax = np.abs(x)
    disp = np.zeros(n, dtype=np.float64)

    # 1. Prominent masculine clavicles, sternal notch & deltopectoral groove
    front_m = smoothstep(0.01, -0.045, y)
    clav_z = 1.440 + 0.015 * smoothstep(0.018, 0.160, ax)
    disp += 0.0032 * gauss(z, clav_z, 0.0068) * smoothstep(0.016, 0.032, ax) * (1.0 - smoothstep(0.148, 0.178, ax)) * front_m
    disp -= 0.0028 * gauss(z, clav_z + 0.015, 0.0080) * smoothstep(0.028, 0.056, ax) * (1.0 - smoothstep(0.120, 0.152, ax)) * front_m
    disp -= 0.0032 * gauss(z, 1.442, 0.010) * gauss(ax, 0.0, 0.013) * front_m

    # 2. Sculpted pectoral lower edge, sternal cleft, serratus ribs, athletic 6-pack abs & Apollo's belt
    pec_bot_z = 1.280 + 0.024 * smoothstep(0.090, 0.180, ax)
    disp -= 0.0024 * gauss(z, pec_bot_z, 0.0070) * smoothstep(0.018, 0.040, ax) * (1.0 - smoothstep(0.155, 0.190, ax)) * front_m
    disp -= 0.0022 * gauss(z, 1.336, 0.046) * gauss(ax, 0.0, 0.014) * front_m
    # Linea alba & linea semilunaris + 3-tier athletic rectus abdominis intersections (tasteful, sculpted!)
    ab_z_env = smoothstep(1.04, 1.08, z) * (1.0 - smoothstep(1.25, 1.29, z))
    disp -= 0.0020 * ab_z_env * gauss(ax, 0.0, 0.0085) * front_m
    disp -= 0.0016 * ab_z_env * gauss(ax, 0.068, 0.010) * front_m
    # Tendinous horizontal divisions between upper/mid/lower abs
    for z_div in (1.236, 1.184, 1.132):
        disp -= 0.0014 * gauss(z, z_div, 0.0065) * smoothstep(0.006, 0.018, ax) * (1.0 - smoothstep(0.056, 0.072, ax)) * front_m
    # Subtle serratus anterior rib digits along lateral ribcage
    for k_rib, z_rib in enumerate((1.225, 1.250, 1.274)):
        disp += 0.0013 * gauss(z, z_rib, 0.0065) * gauss(ax, 0.132, 0.018) * smoothstep(0.02, -0.04, y)
    # Sculpted navel & Apollo's belt (iliac V furrow)
    disp -= 0.0036 * gauss(z, 1.118, 0.0065) * gauss(ax, 0.0, 0.0065) * front_m
    disp += 0.0011 * gauss(z, 1.126, 0.0042) * gauss(ax, 0.0, 0.0085) * front_m
    apollo_z = 0.905 + 0.115 * smoothstep(0.030, 0.132, ax)
    disp -= 0.0018 * gauss(z, apollo_z, 0.009) * smoothstep(0.032, 0.052, ax) * (1.0 - smoothstep(0.118, 0.145, ax)) * front_m

    # 3. Athletic back anatomy: deep spinal furrow, erectors, scapular borders, trapezius, sacral dimples
    back_m = smoothstep(0.02, 0.075, y)
    disp -= 0.0028 * smoothstep(0.99, 1.06, z) * (1.0 - smoothstep(1.39, 1.46, z)) * gauss(ax, 0.0, 0.012) * back_m
    disp += 0.0024 * gauss(z, 1.356, 0.038) * gauss(ax, 0.072, 0.026) * back_m
    disp -= 0.0020 * gauss(z, 1.022, 0.010) * gauss(ax, 0.044, 0.010) * back_m

    # 4. Arm & Leg muscular landmarks (deltoid cap split, patella, vastus medialis, calves, Achilles)
    disp -= 0.0016 * gauss(ax, 0.278, 0.014) * gauss(z, 1.410, 0.036) * smoothstep(0.03, -0.02, y)
    disp += 0.0022 * gauss(z, 0.520, 0.013) * gauss(ax - 0.078, 0.0, 0.016) * smoothstep(0.0, -0.035, y)
    disp += 0.0018 * gauss(z, 0.580, 0.022) * gauss(ax - 0.044, 0.0, 0.015) * smoothstep(0.0, -0.035, y)
    disp -= 0.0018 * gauss(z, 0.145, 0.034) * gauss(np.abs(ax - 0.074) - 0.018, 0.0, 0.008) * smoothstep(0.03, 0.065, y)

    # 5. Crisp masculine facial micro-detail: philtrum columns, lip border, alar crease, brow-bone
    face_m = smoothstep(1.538, 1.556, z) * smoothstep(-0.048, -0.078, y)
    phil_z = H["mouth_z"] + 0.010
    disp += 0.00060 * gauss(z, phil_z, 0.0048) * gauss(ax, 0.0052, 0.0024) * face_m
    disp -= 0.00060 * gauss(z, phil_z, 0.0048) * gauss(ax, 0.0, 0.0024) * face_m
    disp += 0.00048 * gauss(z, H["mouth_z"] + 0.0050, 0.0015) * smoothstep(0.025, 0.005, ax) * face_m
    disp += 0.00042 * gauss(z, H["mouth_z"] - 0.0066, 0.0016) * smoothstep(0.023, 0.005, ax) * face_m
    disp -= 0.00055 * gauss(z, H["nose_base_z"] + 0.0055, 0.0058) * gauss(ax, 0.0175, 0.0030) * face_m

    # 6. Finger knuckle & fingernail plate detail (|x| > 0.770)
    hand_m = smoothstep(0.70, 0.72, ax) * smoothstep(1.35, 1.38, z)
    nail_m = smoothstep(0.768, 0.782, ax) * smoothstep(0.55, 0.85, nor[:, 2]) * hand_m
    disp += 0.00055 * nail_m

    # 7. Fine procedural organic skin micro-relief (3D trigonometric grain - zero UV seams!)
    s1 = np.sin(x * 420.0 + np.cos(z * 390.0)) * np.cos(y * 410.0 + z * 370.0)
    s2 = np.sin(x * 880.0 - y * 830.0) * np.sin(z * 860.0 + x * 790.0)
    grain_amp = np.where(z > 1.535, 0.000050, 0.000080)
    disp += grain_amp * (0.65 * s1 + 0.35 * s2)

    co_new = co + nor * disp[:, None]
    me.vertices.foreach_set("co", co_new.ravel())
    me.update()


def bake_body_normal_and_ao(body_obj, tex_dir, size=2048):
    """Create subdivided sculpted Body_HighPoly, bake Tangent Normal & AO onto Body, and save PNGs."""
    os.makedirs(tex_dir, exist_ok=True)
    scene = bpy.context.scene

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

    hp_mat = bpy.data.materials.new("_TempHPMat")
    hp_mat.use_nodes = True
    hp_obj.data.materials.clear()
    hp_obj.data.materials.append(hp_mat)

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

    prev_engine = scene.render.engine
    prev_samples = scene.cycles.samples
    prev_denoise = scene.cycles.use_denoising
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.bake_type = "NORMAL"
    scene.render.bake.normal_space = "TANGENT"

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
        cage_extrusion=0.0048,
        max_ray_distance=0.015,
        margin=16,
        margin_type="EXTEND",
    )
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
        cage_extrusion=0.0048,
        max_ray_distance=0.015,
        margin=16,
        margin_type="EXTEND",
    )
    ao_path = os.path.join(tex_dir, "body_ao.png")
    img_ao.filepath_raw = ao_path
    img_ao.file_format = "PNG"
    img_ao.save()
    print(f"[bake] Saved {ao_path}")

    # --- C. Bake 3D Object-Space Position Map (float32) for 100% SEAM-FREE Albedo & Roughness! ---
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
    """Synthesize seam-free 2K clean-shaven natural masculine skin PBR albedo + roughness."""
    ax = np.abs(wx)
    # Healthy natural warm stylized bare skin matching feminine_model_v2's world palette
    base = np.zeros((size, size, 3), dtype=np.float32)
    base[:, :, 0] = 0.758
    base[:, :, 1] = 0.562
    base[:, :, 2] = 0.464

    # Subtle 3D seam-free organic skin undertone variation
    m1 = 0.5 + 0.5 * np.sin(wx * 38.0 + np.cos(wz * 34.0)) * np.cos(wy * 36.0 - wz * 29.0)
    m2 = 0.5 + 0.5 * np.sin(wx * 95.0 - wy * 88.0 + wz * 82.0)
    mottle = (m1 * 0.65 + m2 * 0.35) - 0.5
    base[:, :, 0] += mottle * 0.015
    base[:, :, 1] += mottle * 0.011
    base[:, :, 2] += mottle * 0.011

    face_zone = smoothstep(1.536, 1.568, wz)
    base[:, :, 0] += 0.008 * face_zone
    base[:, :, 1] += 0.006 * face_zone
    base[:, :, 2] += 0.005 * face_zone

    front_face = smoothstep(-0.025, -0.068, wy) * face_zone

    # === 1. CLEAN-SHAVEN NATURAL MASCULINE FACIAL COLOR ZONES (ZERO MAKEUP!) ===
    cheek_warm = gauss(ax, 0.046, 0.026) * gauss(wz, H["eye_z"] - 0.022, 0.022) * front_face
    nose_warm = gauss(ax, 0.0, 0.012) * gauss(wz, H["nose_tip_z"], 0.013) * front_face
    ear_warm = smoothstep(0.072, 0.084, ax) * gauss(wz, H["ear_z_mid"], 0.030)
    warm_w = np.clip(cheek_warm * 0.22 + nose_warm * 0.22 + ear_warm * 0.24, 0.0, 0.42)
    warm_col = np.array([0.76, 0.49, 0.42], dtype=np.float32)
    base = base * (1.0 - warm_w[:, :, None] * 0.42) + warm_col * (warm_w[:, :, None] * 0.42)

    # Subtle anatomical nostril hollows & alar contour
    nos_hole = gauss(ax, 0.0068, 0.0028) * gauss(wz, H["nose_base_z"] + 0.0014, 0.0022) * smoothstep(-0.084, -0.092, wy) * front_face
    alar_sh  = gauss(ax, 0.0145, 0.0032) * gauss(wz, H["nose_base_z"] + 0.0045, 0.0042) * smoothstep(-0.080, -0.088, wy) * front_face
    nos_col  = np.array([0.43, 0.27, 0.23], dtype=np.float32)
    base = base * (1.0 - nos_hole[:, :, None] * 0.52) + nos_col * (nos_hole[:, :, None] * 0.52)
    base = base * (1.0 - alar_sh[:, :, None] * 0.18) + np.array([0.58, 0.41, 0.35], dtype=np.float32) * (alar_sh[:, :, None] * 0.18)

    # Natural upper orbital socket shading beneath masculine brow ridge
    eye_dx = (ax - H["eye_x"]) / 0.0165
    eye_dz = (wz - (H["eye_z"] + 0.0056)) / 0.0055
    lid_nat = np.exp(-0.5 * (eye_dx * eye_dx + eye_dz * eye_dz)) * front_face
    lid_col = np.array([0.62, 0.44, 0.37], dtype=np.float32)
    base = base * (1.0 - lid_nat[:, :, None] * 0.26) + lid_col * (lid_nat[:, :, None] * 0.26)

    # Very subtle 1 mm natural lash-root ambient occlusion right along upper eyelid margin
    eye_w = max(1e-4, H["eye_out_x"] - H["eye_in_x"])
    t_ey = np.clip((ax - H["eye_in_x"]) / eye_w, 0.0, 1.0)
    up_arch_z = H["eye_z"] + H["eye_top_h"] * (np.maximum(0.0, np.sin(np.pi * (t_ey ** 0.90))) ** 0.78) + H["eye_tilt"] * (t_ey - 0.45)
    lash_ao = (
        np.exp(-0.5 * ((wz - (up_arch_z + 0.0003)) / 0.0010) ** 2)
        * smoothstep(0.0, 0.14, t_ey) * smoothstep(1.0, 0.86, t_ey)
        * smoothstep(-0.072, -0.079, wy) * front_face
    )
    base = base * (1.0 - lash_ao[:, :, None] * 0.24) + np.array([0.28, 0.18, 0.15], dtype=np.float32) * (lash_ao[:, :, None] * 0.24)

    # Subtle natural brow hair-follicle undertone beneath 3D masculine eyebrows
    brow_u = (ax - 0.032) / 0.020
    brow_z_curve = H["brow_z"] + 0.0012 * np.exp(-0.5 * ((ax - 0.036) / 0.015) ** 2)
    brow_tone = np.exp(-0.5 * brow_u * brow_u - 0.5 * ((wz - brow_z_curve) / 0.0028) ** 2) * front_face
    base = base * (1.0 - brow_tone[:, :, None] * 0.16) + np.array([0.40, 0.29, 0.23], dtype=np.float32) * (brow_tone[:, :, None] * 0.16)

    # Natural bare masculine lips (subtle warm muted terracotta-skin rose — zero lipstick!)
    mz = H["mouth_z"]
    my = H["mouth_y"]
    mw = H["mouth_hw"]
    t_lip = np.clip(ax / mw, 0.0, 1.0)
    slit_z = mz - 0.0003 * np.exp(-0.5 * (t_lip / 0.22) ** 2) + 0.0006 * (t_lip ** 2.2)
    cyl_y = my + 0.0135 * (t_lip ** 1.85)
    up_h = (0.0046 + 0.0012 * np.exp(-0.5 * ((t_lip - 0.24) / 0.20) ** 2)) * (1.0 - t_lip ** 1.85)
    lo_h = 0.0068 * (1.0 - t_lip ** 1.75)
    lip_x_m = smoothstep(mw * 1.02, mw * 0.82, ax)
    lip_up_m = smoothstep(slit_z + up_h + 0.0015, slit_z + up_h - 0.0008, wz) * smoothstep(slit_z - 0.0005, slit_z + 0.0004, wz)
    lip_lo_m = smoothstep(slit_z - lo_h - 0.0015, slit_z - lo_h + 0.0008, wz) * smoothstep(slit_z + 0.0005, slit_z - 0.0004, wz)
    lip_front = smoothstep(cyl_y + 0.0068, cyl_y + 0.0015, wy)
    lip_mask = np.clip((lip_up_m + lip_lo_m) * lip_x_m * lip_front, 0.0, 1.0)
    lip_col = np.array([0.68, 0.42, 0.39], dtype=np.float32)
    seam_m = np.exp(-0.5 * ((wz - slit_z) / 0.0011) ** 2) * lip_mask
    base = base * (1.0 - lip_mask[:, :, None] * 0.50) + lip_col * (lip_mask[:, :, None] * 0.50)
    base *= (1.0 - seam_m[:, :, None] * 0.11)

    # Interior mouth pocket ONLY
    oral_m = (
        smoothstep(cyl_y + 0.0040, cyl_y + 0.0095, wy)
        * smoothstep(-0.018, -0.028, wy)
        * smoothstep(mw * 1.10, mw * 0.85, ax)
        * gauss(wz, mz, 0.015)
    )
    oral_col = np.array([0.44, 0.17, 0.19], dtype=np.float32)
    base = base * (1.0 - oral_m[:, :, None]) + oral_col * oral_m[:, :, None]

    # Subtle organic scalp root undertone strictly at/inside hairline (zero detached dark line below nape!)
    th_h = np.arctan2(wx, -(wy - 0.006))
    z_hl, _, _, _ = hairline_z_at_theta(th_h)
    not_ear = 1.0 - smoothstep(0.075, 0.081, ax) * gauss(wz, H["ear_z_mid"], 0.032)
    scalp_root = smoothstep(z_hl - 0.0012, z_hl + 0.0075, wz) * smoothstep(1.584, 1.594, wz) * not_ear
    scalp_col = np.array([0.28, 0.18, 0.12], dtype=np.float32)
    base = base * (1.0 - scalp_root[:, :, None] * 0.24) + scalp_col * (scalp_root[:, :, None] * 0.24)

    # === 2. BODY ANATOMICAL COLOR ZONES (joints, hands, feet, nails, discreet male areolae) ===
    knee_w = gauss(wz, 0.520, 0.035) * smoothstep(0.01, -0.045, wy)
    elbow_w = gauss(ax, 0.418, 0.034) * gauss(wz, 1.406, 0.038)
    hand_tip = smoothstep(0.70, 0.79, ax) * smoothstep(1.33, 1.38, wz)
    foot_warm = smoothstep(0.065, 0.012, wz)
    joint_w = np.clip(knee_w * 0.22 + elbow_w * 0.18 + hand_tip * 0.22 + foot_warm * 0.18, 0.0, 0.38)
    base = base * (1.0 - joint_w[:, :, None]) + np.array([0.77, 0.52, 0.46], dtype=np.float32) * joint_w[:, :, None]

    # Discreet anatomical male areola & nipple tint
    r_areola = np.hypot((ax - P.NIPPLE_X) / 0.0115, (wz - P.NIPPLE_Z) / 0.0105)
    areola_m = smoothstep(1.05, 0.68, r_areola) * smoothstep(-0.085, -0.108, wy)
    areola_col = np.array([0.62, 0.41, 0.37], dtype=np.float32)
    base = base * (1.0 - areola_m[:, :, None] * 0.52) + areola_col * (areola_m[:, :, None] * 0.52)

    # Clean natural fingernails & toenails
    fnail_m = smoothstep(0.770, 0.785, ax) * smoothstep(1.396, 1.408, wz)
    tnail_m = smoothstep(-0.140, -0.158, wy) * smoothstep(0.010, 0.017, wz) * smoothstep(0.028, 0.020, wz)
    nail_m = np.clip(fnail_m + tnail_m, 0.0, 1.0)
    nail_col = np.array([0.88, 0.76, 0.73], dtype=np.float32)
    base = base * (1.0 - nail_m[:, :, None] * 0.44) + nail_col * (nail_m[:, :, None] * 0.44)

    # Multiply warm-tinted Ambient Occlusion (sculptural muscular depth without muddy grey!)
    ao_soft = np.clip(ao_g, 0.24, 1.0)
    ao_tint = np.stack([
        0.86 + 0.14 * ao_soft,
        0.79 + 0.21 * ao_soft,
        0.75 + 0.25 * ao_soft,
    ], axis=-1)
    base = np.clip(base * ao_tint, 0.0, 1.0)

    # === 3. ANATOMICAL ROUGHNESS MAP ===
    rough = np.full((size, size), 0.49, dtype=np.float32)
    rough += mottle * 0.038
    t_zone = (gauss(ax, 0.0, 0.022) * gauss(wz, 1.675, 0.050) + cheek_warm * 0.45) * front_face
    rough -= 0.065 * np.clip(t_zone, 0.0, 1.0)
    rough = rough * (1.0 - lip_mask) + 0.36 * lip_mask  # matte-natural bare male lips (not glossy!)
    rough = rough * (1.0 - nail_m) + 0.24 * nail_m
    rough = rough * (1.0 - oral_m) + 0.18 * oral_m
    rough = np.clip(rough, 0.18, 0.76)

    albedo_u8 = (np.flipud(base) * 255.0).clip(0, 255).astype(np.uint8)
    rough_u8 = (np.flipud(rough) * 255.0).clip(0, 255).astype(np.uint8)

    albedo_path = os.path.join(tex_dir, "body_albedo.png")
    rough_path = os.path.join(tex_dir, "body_roughness.png")
    Image.fromarray(albedo_u8, "RGB").save(albedo_path)
    Image.fromarray(rough_u8, "L").save(rough_path)
    print(f"[tex] Saved {albedo_path} and {rough_path}")
    return albedo_path, rough_path


# =====================================================================
# 3. 6 NATURAL EYE COLORS (KHR_materials_variants), HAIR, WISPS & BOXERS MAPS
# =====================================================================
EYE_COLOR_SPECS = [
    # Exact canonical parity with feminine_model_v2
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
    """Synthesize a crisp, lifelike 1024x1024 iris texture (bright sclera + realistic r=0.365 iris)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = (xx / size) - 0.5
    dy = (0.5 - (yy / size))
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    fibers = (
        0.48 * np.sin(ang * 42.0 + 1.6 * np.sin(ang * 7.0))
        + 0.32 * np.sin(ang * 92.0 - 2.2 * np.cos(ang * 13.0) + r * 34.0)
        + 0.20 * np.cos(ang * 156.0 + r * 58.0)
    )
    fibers = 0.5 + 0.5 * fibers

    img = np.zeros((size, size, 3), dtype=np.float32)
    sclera = np.array([0.955, 0.944, 0.932], dtype=np.float32)
    edge_pink = smoothstep(0.41, 0.495, r)
    sclera_px = sclera * (1.0 - edge_pink[:, :, None] * 0.14) + np.array([0.90, 0.72, 0.70]) * (edge_pink[:, :, None] * 0.14)
    top_shadow = smoothstep(0.08, 0.36, dy) * 0.18
    sclera_px *= (1.0 - top_shadow[:, :, None])
    img[:] = sclera_px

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
    c_ir *= (1.0 - smoothstep(0.03, 0.25, dy)[:, :, None] * 0.36)

    limbal_w = smoothstep(0.312, 0.348, r) * (1.0 - smoothstep(0.362, 0.372, r))
    c_ir = c_ir * (1.0 - limbal_w[:, :, None] * 0.85) + limbal_col * (limbal_w[:, :, None] * 0.85)

    iris_mask = 1.0 - smoothstep(0.360, 0.370, r)
    img = img * (1.0 - iris_mask[:, :, None]) + c_ir * iris_mask[:, :, None]

    pupil_mask = 1.0 - smoothstep(0.118, 0.132, r)
    img = img * (1.0 - pupil_mask[:, :, None]) + np.array([0.014, 0.013, 0.017], dtype=np.float32) * pupil_mask[:, :, None]

    Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8), "RGB").save(out_path)
    print(f"[tex] Saved {out_path}")
    return out_path


def generate_all_eye_color_textures(tex_dir, size=1024):
    os.makedirs(tex_dir, exist_ok=True)
    out = {}
    for vname, fname, c_in, c_mid, c_out, c_lim, c_glw in EYE_COLOR_SPECS:
        out[vname] = _render_single_iris_texture(
            os.path.join(tex_dir, fname), c_in, c_mid, c_out, c_lim, c_glw, size=size
        )
    return out


def generate_hair_textures(tex_dir, size=1024):
    """Generate velvety painterly dark espresso-chestnut short hair PBR maps (matches feminine_model_v2)."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = 1.0 - (yy / float(size))

    wiggle = 0.010 * np.sin(v * 6.5 + u * 4.0)
    uu = u + wiggle
    s1 = np.sin(uu * 2.0 * np.pi * 8.0)
    s2 = np.sin(uu * 2.0 * np.pi * 20.0 + 1.1)
    s3 = np.sin(uu * 2.0 * np.pi * 46.0 + v * 2.2)
    height = 0.48 * s1 + 0.34 * s2 + 0.18 * s3
    h01 = np.clip(0.5 + 0.36 * height, 0.0, 1.0)

    root_dark = 0.72 + 0.28 * smoothstep(0.0, 0.40, v)
    tip_warm = smoothstep(0.48, 1.0, v)
    c_dark = np.array([0.088, 0.044, 0.027], dtype=np.float32)
    c_mid  = np.array([0.155, 0.078, 0.046], dtype=np.float32)
    c_hi   = np.array([0.220, 0.114, 0.064], dtype=np.float32)

    albedo = c_dark * (1.0 - h01)[:, :, None] + c_mid * h01[:, :, None]
    hi_mask = np.clip((h01 - 0.55) / 0.45, 0.0, 1.0) ** 1.6
    albedo = albedo * (1.0 - hi_mask[:, :, None] * 0.34) + c_hi * (hi_mask[:, :, None] * 0.34)
    albedo *= root_dark[:, :, None]
    albedo += np.array([0.042, 0.019, 0.008], dtype=np.float32) * (tip_warm * (0.45 + 0.55 * h01))[:, :, None]

    dh_du = np.gradient(height, axis=1) * 1.9
    dh_dv = np.gradient(height, axis=0) * 0.6
    nx, ny, nz = -dh_du, dh_dv, np.ones_like(dh_du)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    normal = np.stack([nx / nlen * 0.5 + 0.5, ny / nlen * 0.5 + 0.5, nz / nlen * 0.5 + 0.5], axis=-1)

    halo = np.exp(-0.5 * ((v - 0.38) / 0.15) ** 2)
    rough = np.clip(0.60 + 0.06 * (1.0 - h01) - 0.10 * halo, 0.46, 0.70)

    p_alb = os.path.join(tex_dir, "hair_albedo.png")
    p_nrm = os.path.join(tex_dir, "hair_normal.png")
    p_rgh = os.path.join(tex_dir, "hair_roughness.png")
    Image.fromarray((np.clip(albedo, 0, 1) * 255).astype(np.uint8), "RGB").save(p_alb)
    Image.fromarray((np.clip(normal, 0, 1) * 255).astype(np.uint8), "RGB").save(p_nrm)
    Image.fromarray((rough * 255).astype(np.uint8), "L").save(p_rgh)
    print(f"[tex] Saved hair PBR textures in {tex_dir}")
    return dict(albedo=p_alb, normal=p_nrm, roughness=p_rgh)


def generate_wardrobe_textures(tex_dir, size=1024):
    """Generate sleek charcoal-navy matte performance athletic knit PBR maps for Base_Boxers."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / size
    v = 1.0 - (yy / size)  # v=1.0 is top waistband, v=0.0 is lower leg cuff!

    rib = np.sin(u * 2.0 * np.pi * 340.0)
    weave = 0.50 * np.sin(v * 2.0 * np.pi * 380.0 + u * 2.0 * np.pi * 340.0)
    h = 0.55 * rib + 0.45 * weave

    base = np.zeros((size, size, 3), dtype=np.float32)
    heather = 0.004 * np.sin(u * 60.0) * np.cos(v * 80.0) + 0.002 * rib
    base[:, :, 0] = 0.088 + heather
    base[:, :, 1] = 0.104 + heather
    base[:, :, 2] = 0.142 + heather * 1.1

    # Tailored elastic athletic waistband band (v in 0.88..1.00) with subtle crisp contrast trim stripe!
    wb_band = smoothstep(0.87, 0.90, v)
    base *= (1.0 - 0.18 * wb_band[:, :, None])
    trim = gauss(v, 0.892, 0.008)
    base += np.array([0.055, 0.072, 0.102], dtype=np.float32) * trim[:, :, None]

    dh_du = np.gradient(h, axis=1) * 3.8
    dh_dv = np.gradient(h, axis=0) * 3.0
    nx, ny, nz = -dh_du, dh_dv, np.ones_like(dh_du)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    normal = np.stack([nx / nlen * 0.5 + 0.5, ny / nlen * 0.5 + 0.5, nz / nlen * 0.5 + 0.5], axis=-1)

    rough = np.clip(0.68 - 0.03 * rib + 0.04 * wb_band, 0.60, 0.80)

    p_alb = os.path.join(tex_dir, "wardrobe_albedo.png")
    p_nrm = os.path.join(tex_dir, "wardrobe_normal.png")
    p_rgh = os.path.join(tex_dir, "wardrobe_roughness.png")
    Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8), "RGB").save(p_alb)
    Image.fromarray((np.clip(normal, 0, 1) * 255).astype(np.uint8), "RGB").save(p_nrm)
    Image.fromarray((rough * 255).astype(np.uint8), "L").save(p_rgh)
    print(f"[tex] Saved wardrobe PBR textures in {tex_dir}")
    return dict(albedo=p_alb, normal=p_nrm, roughness=p_rgh)


def generate_eyebrow_texture(tex_dir, size=512):
    """Generate fuller, natural feathered masculine eyebrow hair-stroke RGBA texture."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = 1.0 - (yy / float(size))

    shear = 0.25 + 0.52 * u
    coord = u * 102.0 - v * 30.0 * shear
    strands = (
        0.54 * np.sin(coord * 2.0 * np.pi)
        + 0.30 * np.sin(coord * 4.3 * np.pi + v * 11.0)
        + 0.16 * np.cos(coord * 8.1 * np.pi - u * 17.0)
    )
    strands_01 = np.clip(0.56 + 0.44 * strands, 0.0, 1.0)

    a_inner = smoothstep(0.00, 0.15, u)
    a_outer = 1.0 - smoothstep(0.84, 1.00, u)
    a_vert  = smoothstep(0.02, 0.24, v) * (1.0 - smoothstep(0.76, 0.98, v))
    alpha = np.clip(a_inner * a_outer * a_vert * (0.70 + 0.30 * strands_01), 0.0, 0.96)

    c_dark = np.array([0.068, 0.036, 0.021], dtype=np.float32)
    c_mid  = np.array([0.128, 0.070, 0.042], dtype=np.float32)
    rgb = c_dark * (1.0 - strands_01)[:, :, None] + c_mid * strands_01[:, :, None]

    rgba = np.concatenate([np.clip(rgb, 0.0, 1.0), alpha[:, :, None]], axis=-1)
    p_brow = os.path.join(tex_dir, "eyebrow_albedo.png")
    Image.fromarray((rgba * 255.0).astype(np.uint8), "RGBA").save(p_brow)
    print(f"[tex] Saved {p_brow}")
    return p_brow


def generate_eyelash_texture(tex_dir, size=512):
    """Generate subtle, short natural masculine individual-strand eyelash RGBA texture."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = 1.0 - (yy / float(size))

    fan = u + 0.040 * (u - 0.40) * v
    s1 = 0.5 + 0.5 * np.sin(fan * 2.0 * np.pi * 48.0)
    s2 = 0.5 + 0.5 * np.sin(fan * 2.0 * np.pi * 82.0 + 1.4)
    clump = 0.5 + 0.5 * np.sin(fan * 2.0 * np.pi * 20.0 + 0.6)
    lash_len = 0.36 + 0.42 * (0.55 * s1 + 0.30 * s2 + 0.15 * clump)
    edge_env = smoothstep(0.00, 0.16, u) * (1.0 - smoothstep(0.90, 1.00, u))
    lash_len = lash_len * (0.35 + 0.65 * edge_env)

    strand_mask = smoothstep(0.32, 0.75, 0.60 * s1 + 0.40 * s2)
    tip_fade = 1.0 - smoothstep(lash_len * 0.50, lash_len, v)
    root_solid = 1.0 - smoothstep(0.05, 0.26, v)
    alpha = np.clip((root_solid * 0.78 + (1.0 - root_solid) * strand_mask * 0.80) * tip_fade * (0.25 + 0.75 * edge_env), 0.0, 0.86)

    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb[:, :, 0] = 0.038 + 0.014 * v
    rgb[:, :, 1] = 0.023 + 0.009 * v
    rgb[:, :, 2] = 0.017 + 0.006 * v

    rgba = np.concatenate([rgb, alpha[:, :, None]], axis=-1)
    p_lash = os.path.join(tex_dir, "eyelash_albedo.png")
    Image.fromarray((rgba * 255.0).astype(np.uint8), "RGBA").save(p_lash)
    print(f"[tex] Saved {p_lash}")
    return p_lash


def generate_hair_wisps_texture(tex_dir, width=1024, height=512):
    """Generate whisper-soft feathered baby-hair & tapered-fade hairline RGBA texture."""
    os.makedirs(tex_dir, exist_ok=True)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / float(width)
    v = 1.0 - (yy / float(height))

    uu = u + 0.045 * (v ** 1.3) + 0.008 * np.sin(v * 6.0 + u * 18.0)
    f1 = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 72.0 + 0.7 * np.sin(u * 2.0 * np.pi * 7.0))
    f2 = 0.5 + 0.5 * np.sin(uu * 2.0 * np.pi * 150.0 - 1.2 * np.cos(u * 2.0 * np.pi * 13.0))
    f3 = 0.5 + 0.5 * np.cos(uu * 2.0 * np.pi * 245.0 + v * 5.0)
    micro = 0.42 * f1 + 0.36 * f2 + 0.22 * f3

    clump = (
        0.50
        + 0.22 * np.sin(u * 2.0 * np.pi * 5.0 + 0.4)
        + 0.16 * np.sin(u * 2.0 * np.pi * 11.0 - 1.1)
        + 0.12 * np.cos(u * 2.0 * np.pi * 23.0 + 0.8)
    )
    tip_reach = np.clip(0.44 + 0.44 * clump + 0.10 * f1, 0.34, 0.94)

    root_fade = smoothstep(0.00, 0.18, v)
    tip_fade  = (1.0 - smoothstep(0.24, tip_reach, v)) ** 1.35
    soft_base = (1.0 - smoothstep(0.18, 0.52, v)) * 0.40
    strand_w  = smoothstep(0.36, 0.78, micro) * 0.56
    alpha = np.clip(root_fade * tip_fade * (soft_base + strand_w), 0.0, 0.74)

    c_dark = np.array([0.075, 0.039, 0.024], dtype=np.float32)
    c_mid  = np.array([0.140, 0.072, 0.044], dtype=np.float32)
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

    # 1. High-density micro-bristle follicle field (short downward-angled 2-4 px stubble hairs)
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]

    # Grid-jittered short hair bristles: cell size ~4x8 px -> ~32,000 crisp tiny stubble bristles!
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

    # Soft fine follicle shadow haze underneath crisp bristles (gives natural 2-3 day stubble depth!)
    fine_noise = (
        0.5
        + 0.25 * np.sin(u * 2.0 * np.pi * 83.0 + np.cos(v * 2.0 * np.pi * 61.0) * 1.4)
        + 0.25 * np.cos(v * 2.0 * np.pi * 97.0 - np.sin(u * 2.0 * np.pi * 71.0) * 1.2)
    )
    haze = 0.34 * (0.65 + 0.35 * fine_noise)

    # Organic feathered fade around all 4 UV boundaries (cheek line, sideburns, lip margin & neck fade!)
    edge_jit = 0.030 * np.sin(u * 2.0 * np.pi * 11.0 + 0.7) + 0.018 * np.cos(v * 2.0 * np.pi * 13.0)
    fade_u = smoothstep(0.02, 0.14, u + edge_jit * 0.6) * smoothstep(0.02, 0.14, (1.0 - u) - edge_jit * 0.6)
    fade_v = smoothstep(0.02, 0.15, v + edge_jit) * smoothstep(0.02, 0.20, (1.0 - v) - edge_jit)
    density = 0.82 + 0.18 * np.sin(np.pi * u) * (0.55 + 0.45 * np.sin(np.pi * v))

    alpha = np.clip(fade_u * fade_v * density * (haze + 0.72 * bristle), 0.0, 0.86)

    c_dark = np.array([0.055, 0.030, 0.019], dtype=np.float32)
    c_mid  = np.array([0.125, 0.070, 0.044], dtype=np.float32)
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
    """Register all 6 Eye Color PBR materials via official glTF 2.0 KHR_materials_variants."""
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
        me.materials.append(eye_mats[var_names[0]])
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


def setup_all_pbr_materials(body_obj, feat, hair_obj, ward, tex_dir,
                            hair_wisps_obj=None, facial_hair=None, shirts=None, pants=None, footwear=None):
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

    # --- 1. Skin PBR Material ---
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

    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.13
        bsdf.inputs["Subsurface Scale"].default_value = 0.006
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.22)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.34

    body_obj.data.materials.clear()
    body_obj.data.materials.append(m_skin)

    # --- 2. Eye PBR Materials (6 KHR Eye Colors) ---
    eye_mats = {}
    for idx, (vname, _fname, *_rest) in enumerate(EYE_COLOR_SPECS):
        m_name = "Eye_PBR" if idx == 0 else f"Eye_PBR_{vname}"
        eye_mats[vname] = _make_eye_material(m_name, eye_tex_map[vname])
    _register_eye_color_variants([feat["eye_l"], feat["eye_r"]], eye_mats)

    # --- 3. Feathered Eyelashes & Eyebrows ---
    m_lash = bpy.data.materials.new("Eyelashes_PBR")
    m_lash.use_nodes = True
    m_lash.blend_method = "BLEND"
    nt_l = m_lash.node_tree
    b = nt_l.nodes["Principled BSDF"]
    n_ls = nt_l.nodes.new("ShaderNodeTexImage"); n_ls.image = _load_img(lash_tex, "sRGB")
    nt_l.links.new(n_ls.outputs["Color"], b.inputs["Base Color"])
    nt_l.links.new(n_ls.outputs["Alpha"], b.inputs["Alpha"])
    b.inputs["Roughness"].default_value = 0.50
    feat["lashes"].data.materials.clear(); feat["lashes"].data.materials.append(m_lash)

    m_brow = bpy.data.materials.new("Eyebrows_PBR")
    m_brow.use_nodes = True
    m_brow.blend_method = "BLEND"
    nt_b = m_brow.node_tree
    b = nt_b.nodes["Principled BSDF"]
    n_br = nt_b.nodes.new("ShaderNodeTexImage"); n_br.image = _load_img(brow_tex, "sRGB")
    nt_b.links.new(n_br.outputs["Color"], b.inputs["Base Color"])
    nt_b.links.new(n_br.outputs["Alpha"], b.inputs["Alpha"])
    b.inputs["Roughness"].default_value = 0.66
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
    n_hnm = nt.nodes.new("ShaderNodeNormalMap"); n_hnm.inputs["Strength"].default_value = 0.18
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
        bw.inputs["Roughness"].default_value = 0.58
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

    # --- 6. Base_Boxers PBR Material ---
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
    ward["boxers"].data.materials.clear(); ward["boxers"].data.materials.append(m_ward)

    # --- 7. 5 Detailed Toggleable Shirts, 5 Detailed Toggleable Pants & 5 Detailed Toggleable Footwear PBR ---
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

    print("[pbr] Wired all game-ready PBR materials (including 6 KHR Eye Colors, Hair_Wisps, 5 Facial Hair, 5 Shirts, 5 Pants & 5 Footwear)!")
    return dict(
        body=body_tex, eye=eye_tex_map, eye_mats=eye_mats,
        hair=hair_tex, hair_wisps=hair_wisp_tex, stubble=stubble_tex,
        wardrobe=ward_tex, shirts=shirt_tex, pants=pants_tex, footwear=footwear_tex,
    )
