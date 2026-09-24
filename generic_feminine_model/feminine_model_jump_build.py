"""
Build a jump animation for the feminine base model.

  * strips the Freestyle line-art / posterize NPR stack left over from the old project
  * rebuilds the cel-shaded materials as physically-based skin
  * replaces the flat 1000W sun with a realistic key/fill/rim + sky setup
  * adds soft-tissue jiggle bones (chest, glutes, belly) with baked spring dynamics
  * authors a countermovement jump with ballistic flight and planted feet
  * fits two alternate outfits - the gothic dress and a plaid shirt - and shows
    one of them (the shirt unless `outfit=dress` is passed)

Usage:
  blender -b feminine_model.blend --factory-startup --python feminine_model_jump_build.py \
      -- out.blend feminine_model_textures [outfit=shirt|dress]

Spaces (verified against the file):
  bone REST space  = Z up, +X character's left, -Y forward   (bone.matrix_local, edit bones)
  the Hips channel carries a -90 deg X correction that stands the rig up in world
"""

import bpy
import math
import os
import sys
import numpy as np
from mathutils import Vector, Matrix, Quaternion

ARM_NAME = "Armature.001"
MESH_NAME = "tripo_node_bae24199"
FPS = 30

TEXDIR = None          # set from argv; holds skin_basecolor/roughness/bump.png
BRALETTE_FBX = (r"C:\Users\Larle\Desktop\Game Assets\leather+lace-up+bralette+3d+model"
                r"\tripo_convert_fa10b5d2-87e3-42c3-8718-381f947a86ba.fbx")

# ---------------------------------------------------------------- key frames
F_START, F_END = 1, 62
F_TAIL = 3                   # the head/hand drag lands after the body does
F_LAST = F_END + F_TAIL      # clip end, so the settle plays out and loops clean
F_TAKEOFF, F_LAND = 23, 39
APEX_WORLD = 0.225           # hip rise above takeoff, world units (~22% of body height)
GROUND_Z = 0.0               # world height the feet plant at

D = math.radians


def log(*a):
    print("[build]", *a)


# ================================================================= 1. cleanup
def strip_lineart(sc):
    """Freestyle + the posterize/glare compositor were the old project's toon pass."""
    removed = []

    sc.render.use_freestyle = False
    for vl in sc.view_layers:
        vl.use_freestyle = False
        fs = vl.freestyle_settings
        while fs.linesets:
            removed.append("lineset " + fs.linesets[0].name)
            fs.linesets.remove(fs.linesets[0])

    for ls in list(bpy.data.linestyles):
        removed.append("linestyle " + ls.name)
        bpy.data.linestyles.remove(ls)

    sc.compositing_node_group = None
    sc.render.use_compositing = False
    for ng in list(bpy.data.node_groups):
        if ng.bl_idname == "CompositorNodeTree":
            removed.append("compositor group " + ng.name)
            bpy.data.node_groups.remove(ng)

    # freestyle marks baked into the meshes (attribute layers in 5.x)
    for me in bpy.data.meshes:
        for attr in ("freestyle_edge", "freestyle_face"):
            layer = me.attributes.get(attr)
            if layer is not None:
                me.attributes.remove(layer)
                removed.append(f"{attr} on {me.name}")

    # inverted-hull outlines, if any
    for ob in bpy.data.objects:
        for m in list(getattr(ob, "modifiers", [])):
            if m.type == 'SOLIDIFY' and getattr(m, "use_flip_normals", False):
                removed.append(f"solidify outline on {ob.name}")
                ob.modifiers.remove(m)

    log("line art removed:", removed or "nothing found")


# =============================================================== 2. materials
def pbr_skin(mat, tex_img):
    """Replace a ShaderToRGB cel graph with a Principled skin shader."""
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (700, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (380, 0)

    if tex_img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.location = (-120, 120)
        tex.image = tex_img
        tex.interpolation = 'Cubic'
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        # skin is glossier where it is thinner; drive a little roughness break-up
        # off the map so the key light does not read as plastic
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.location = (120, -220)
        ramp.color_ramp.elements[0].position = 0.25
        ramp.color_ramp.elements[0].color = (0.34, 0.34, 0.34, 1)
        ramp.color_ramp.elements[1].position = 0.95
        ramp.color_ramp.elements[1].color = (0.58, 0.58, 0.58, 1)
        nt.links.new(tex.outputs["Color"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.78, 0.68, 0.62, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.48

    # fine pore break-up: tiny bump, just enough to kill the vinyl look
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-120, -420)
    noise.inputs["Scale"].default_value = 320.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.55
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (120, -440)
    bump.inputs["Strength"].default_value = 0.055
    bump.inputs["Distance"].default_value = 0.0015
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    def setv(name, val):
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = val

    setv("IOR", 1.4)
    setv("Subsurface Weight", 0.14)
    setv("Subsurface Radius", (0.36, 0.14, 0.09))
    setv("Subsurface Scale", 0.012)
    setv("Specular IOR Level", 0.45)
    setv("Coat Weight", 0.0)

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mat.use_backface_culling = False
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = 'DITHERED'


def textured_skin(mat, texdir):
    """Wire the generated skin_* maps in as a proper PBR skin shader."""
    def img(name, non_color):
        im = bpy.data.images.load(os.path.join(texdir, name), check_existing=False)
        if non_color:
            im.colorspace_settings.name = 'Non-Color'
        im.pack()
        return im

    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (900, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (560, 0)

    tb = nt.nodes.new("ShaderNodeTexImage"); tb.location = (-60, 260)
    tb.image = img("skin_basecolor.png", False); tb.interpolation = 'Cubic'
    tr = nt.nodes.new("ShaderNodeTexImage"); tr.location = (-60, -40)
    tr.image = img("skin_roughness.png", True); tr.interpolation = 'Cubic'
    tp = nt.nodes.new("ShaderNodeTexImage"); tp.location = (-60, -340)
    tp.image = img("skin_bump.png", True); tp.interpolation = 'Cubic'

    nt.links.new(tb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])

    # baked mid-scale detail, then object-space pores on top. Pore-scale content
    # cannot live in the baked map: the UV islands are tiny and it just aliases.
    bmp = nt.nodes.new("ShaderNodeBump"); bmp.location = (300, -300)
    bmp.inputs["Strength"].default_value = 0.16
    bmp.inputs["Distance"].default_value = 0.0012
    nt.links.new(tp.outputs["Color"], bmp.inputs["Height"])

    noise = nt.nodes.new("ShaderNodeTexNoise"); noise.location = (60, -640)
    noise.inputs["Scale"].default_value = 380.0
    noise.inputs["Detail"].default_value = 4.0
    noise.inputs["Roughness"].default_value = 0.55
    pore = nt.nodes.new("ShaderNodeBump"); pore.location = (300, -620)
    pore.inputs["Strength"].default_value = 0.06
    pore.inputs["Distance"].default_value = 0.0006
    nt.links.new(noise.outputs["Fac"], pore.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], pore.inputs["Normal"])
    nt.links.new(pore.outputs["Normal"], bsdf.inputs["Normal"])

    def setv(name, val):
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = val

    setv("IOR", 1.4)
    setv("Subsurface Weight", 0.22)
    setv("Subsurface Radius", (0.40, 0.16, 0.10))
    setv("Subsurface Scale", 0.016)
    setv("Specular IOR Level", 0.46)

    # The eyes are the only thing in the roughness map below 0.18, so that map
    # doubles as an eye mask - no fourth 4K texture needed. Eyes get a coat
    # (cornea) and almost no subsurface; skin keeps both as they were.
    eye = nt.nodes.new("ShaderNodeMapRange"); eye.location = (180, -120)
    eye.inputs["From Min"].default_value = 0.18
    eye.inputs["From Max"].default_value = 0.08
    eye.inputs["To Min"].default_value = 0.0
    eye.inputs["To Max"].default_value = 1.0
    eye.clamp = True
    nt.links.new(tr.outputs["Color"], eye.inputs["Value"])

    if "Coat Weight" in bsdf.inputs:
        coat = nt.nodes.new("ShaderNodeMath"); coat.location = (370, -120)
        coat.operation = 'MULTIPLY'
        coat.inputs[1].default_value = 0.9
        nt.links.new(eye.outputs["Result"], coat.inputs[0])
        nt.links.new(coat.outputs["Value"], bsdf.inputs["Coat Weight"])
        if "Coat Roughness" in bsdf.inputs:
            bsdf.inputs["Coat Roughness"].default_value = 0.03
    if "Subsurface Weight" in bsdf.inputs:
        ss = nt.nodes.new("ShaderNodeMapRange"); ss.location = (370, -280)
        ss.inputs["From Min"].default_value = 0.0
        ss.inputs["From Max"].default_value = 1.0
        ss.inputs["To Min"].default_value = 0.22
        ss.inputs["To Max"].default_value = 0.02
        ss.clamp = True
        nt.links.new(eye.outputs["Result"], ss.inputs["Value"])
        nt.links.new(ss.outputs["Result"], bsdf.inputs["Subsurface Weight"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mat.use_backface_culling = False


def realistic_materials(body_mat_name):
    for mat in bpy.data.materials:
        if not mat.node_tree:
            continue
        if mat.name == body_mat_name and TEXDIR:
            textured_skin(mat, TEXDIR)
            log(f"material {mat.name}: generated skin texture set")
            continue
        img = None
        for n in mat.node_tree.nodes:
            if n.type == 'TEX_IMAGE' and n.image and min(n.image.size) >= 1024:
                img = n.image
                break
        pbr_skin(mat, img)
        log(f"material {mat.name}: PBR skin, texture={img.name if img else 'none'}")


# ================================================================ 3. lighting
def realistic_lighting(sc, focus_world, body_h):
    for ob in list(bpy.data.objects):
        if ob.type == 'LIGHT':
            bpy.data.objects.remove(ob, do_unlink=True)

    # --- sky: gives true ambient + something for the skin to reflect
    w = sc.world
    nt = w.node_tree
    nt.nodes.clear()
    wout = nt.nodes.new("ShaderNodeOutputWorld")
    wout.location = (400, 0)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (180, 0)
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.location = (-80, 0)
    for t in ('MULTIPLE_SCATTERING', 'SINGLE_SCATTERING', 'HOSEK_WILKIE'):
        try:
            sky.sky_type = t
            break
        except TypeError:
            continue
    for k, v in (("sun_elevation", D(15)), ("sun_rotation", D(-35)), ("altitude", 220.0),
                 ("air_density", 1.1), ("dust_density", 2.4),
                 ("sun_intensity", 0.25),   # the sun lamp does the direct lighting
                 ("sun_disc", False)):
        if hasattr(sky, k):
            try:
                setattr(sky, k, v)
            except Exception:
                pass
    # a physical sky is *bright*: left near 1.0 its ambient swamps the sun and
    # everything renders cold blue-grey, skin included
    bg.inputs["Strength"].default_value = 0.09
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], wout.inputs["Surface"])

    def add_light(name, ltype, loc, aim, **kw):
        ld = bpy.data.lights.new(name, ltype)
        for k, v in kw.items():
            if hasattr(ld, k):
                setattr(ld, k, v)
        ob = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(ob)
        ob.location = loc
        d = (Vector(aim) - Vector(loc)).normalized()
        ob.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
        return ob

    f = Vector(focus_world)
    s = body_h

    # key: rakes across the camera axis so the form actually models, rather than
    # sitting behind the lens and flattening everything
    # levels are set for a real skin albedo (~0.5), not the 0.74 flat grey the
    # model shipped with - the old levels drove AgX into its desaturated top end
    # and everything read as white plastic
    add_light("Key_Sun", 'SUN', f + Vector((-2.4, -1.6, 2.5)) * s, f,
              energy=5.5, angle=D(2.0), color=(1.0, 0.90, 0.76))
    # fill: soft cool bounce opposite the key, kept well under it
    add_light("Fill_Area", 'AREA', f + Vector((2.4, -2.1, 0.6)) * s, f,
              energy=4.5 * s * s, size=2.4 * s, color=(0.80, 0.86, 1.0), shape='SQUARE')
    # rim: behind and high, separates the silhouette from the sky
    add_light("Rim_Area", 'AREA', f + Vector((1.3, 2.6, 2.1)) * s, f,
              energy=16.0 * s * s, size=1.0 * s, color=(1.0, 0.96, 0.9), shape='SQUARE')
    # bounce: dim uplight off the floor, keeps the underside of the jump readable
    add_light("Bounce_Area", 'AREA', f + Vector((-0.5, -1.4, -0.45)) * s, f,
              energy=3.0 * s * s, size=3.0 * s, color=(0.95, 0.92, 0.88), shape='SQUARE')
    # face fill: the wig shadows the face off the key, so give it its own soft
    # frontal source at head height
    add_light("Face_Fill", 'AREA', f + Vector((-0.55, -1.7, 1.35)) * s,
              f + Vector((0, 0, 0.88)) * s,
              energy=7.0 * s * s, size=0.9 * s, color=(1.0, 0.95, 0.89), shape='SQUARE')

    # --- floor, so the jump has contact shadow and something to leave
    me = bpy.data.meshes.new("Ground")
    gr = bpy.data.objects.new("Ground", me)
    sc.collection.objects.link(gr)
    size = 40 * s
    me.from_pydata([(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)],
                   [], [(0, 1, 2, 3)])
    me.update()
    gr.location = (focus_world[0], focus_world[1], GROUND_Z)
    gm = bpy.data.materials.new("Ground_Mat")
    gm.use_nodes = True
    gnt = gm.node_tree
    gnt.nodes.clear()
    go = gnt.nodes.new("ShaderNodeOutputMaterial")
    gb = gnt.nodes.new("ShaderNodeBsdfPrincipled")
    gb.inputs["Base Color"].default_value = (0.135, 0.130, 0.122, 1.0)
    gb.inputs["Roughness"].default_value = 0.58
    gnt.links.new(gb.outputs["BSDF"], go.inputs["Surface"])
    me.materials.append(gm)

    # --- engine
    sc.render.engine = 'BLENDER_EEVEE'
    ee = sc.eevee
    for k, v in (("taa_render_samples", 128), ("taa_samples", 32), ("use_raytracing", True),
                 ("use_shadows", True), ("shadow_ray_count", 4), ("shadow_step_count", 12),
                 ("use_volumetric_lights", False)):
        if hasattr(ee, k):
            setattr(ee, k, v)
    if hasattr(ee, "ray_tracing_options"):
        rt = ee.ray_tracing_options
        for k, v in (("use_denoise", True), ("screen_trace_quality", 0.5), ("resolution_scale", "1")):
            if hasattr(rt, k):
                try:
                    setattr(rt, k, v)
                except Exception:
                    pass

    sc.render.film_transparent = False
    sc.view_settings.view_transform = 'AgX'
    for look in ("AgX - Medium Contrast", "Medium Contrast", "None"):
        try:
            sc.view_settings.look = look
            break
        except Exception:
            continue
    sc.view_settings.exposure = 0.0
    sc.render.resolution_x, sc.render.resolution_y = 1080, 1350
    sc.render.resolution_percentage = 100
    sc.render.fps = FPS
    log("lighting rebuilt: sky + key sun + fill/rim/bounce, AgX, EEVEE raytracing")


# ============================================================= rig math utils
class Rig:
    def __init__(self, arm):
        self.arm = arm
        self.Mw3 = arm.matrix_world.to_3x3()
        self.rest = {}
        for b in arm.data.bones:
            self.rest[b.name] = b.matrix_local.to_3x3().normalized()

    def local_quat(self, bone, ops):
        """`ops` = [(axis, degrees), ...] applied in order, in bone-REST space."""
        R = Matrix.Identity(3)
        for axis, deg in ops:
            R = Matrix.Rotation(D(deg), 3, axis) @ R
        M = self.rest[bone]
        return (M.inverted() @ R @ M).to_quaternion()

    def hips_loc_from_world(self, world_delta):
        """Hips pose-location that translates the whole rig by `world_delta`."""
        M = self.Mw3 @ self.rest["mixamorig:Hips"]
        return M.inverted() @ Vector(world_delta)


def bone_world(rig, pb):
    return rig.arm.matrix_world @ pb.matrix.translation


# ============================================================== 4. jump poses
SHORT = {
    "hips": "mixamorig:Hips", "spine": "mixamorig:Spine", "spine1": "mixamorig:Spine1",
    "spine2": "mixamorig:Spine2", "neck": "mixamorig:Neck", "head": "mixamorig:Head",
}
for s in ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase"):
    for side in ("Left", "Right"):
        SHORT[f"{side[0].lower()}_{s.lower()}"] = f"mixamorig:{side}{s}"

# Per key: leg = (thigh_flex, knee_flex, ankle, toe), arm = (swing_phi, elbow, adduct)
# thigh_flex  -  negative lifts the knee forward
# knee_flex   +  heel toward the seat
# ankle       +  plantarflex (toe down)
# arm phi     +  arm swings behind the body, - swings forward/overhead
# adduct      90 = straight down at the side (keep it near 90 so the swing
#             stays in the sagittal plane and the X rotation is well conditioned)
# fist        0 = open hand, 1 = closed
KEYS = [
    # frame  legL                    legR                    armL             armR             spine(sp,sp1,sp2) neck head  hipsRot      fist
    (1,  (-2, 4, -2, 0),   (-2, 4, -2, 0),   (2, 12, 82),   (3, 13, 82),   (2, 1, 1),    -1, 0,   (0, 0, 0),  0.22),
    (5,  (-5, 8, -3, 0),   (-4, 7, -3, 0),   (5, 14, 81),   (4, 13, 82),   (3, 2, 1),    -2, -1,  (1, 0, 1),  0.26),
    (10, (-20, 34, -14, -1), (-19, 33, -13, -1), (25, 18, 80), (23, 17, 81), (9, 5, 4),  -5, -6,  (3, 0, -1), 0.48),
    (16, (-48, 82, -34, -3), (-46, 80, -33, -3), (52, 24, 78), (50, 23, 79), (20, 10, 6), -12, -14, (7, 0, 2), 0.70),
    (18, (-52, 88, -36, -4), (-51, 87, -35, -4), (58, 26, 77), (57, 25, 78), (22, 11, 6), -13, -15, (8, 0, -2), 0.78),
    (21, (-22, 36, 2, 2),  (-21, 35, 3, 2),  (-15, 22, 79), (-14, 21, 80), (6, 2, 1),   -6, -8,  (3, 0, 1),  0.92),
    (23, (4, 3, 44, 16),   (4, 3, 43, 15),   (-105, 16, 80), (-103, 17, 81), (-6, -3, -2), 4, 6,  (-3, 0, 0), 1.00),
    (27, (-34, 52, 24, 8), (-31, 49, 23, 7), (-128, 22, 76), (-125, 24, 77), (-3, -2, -1), 2, 4,  (-2, 2, 1), 1.00),
    (31, (-46, 72, 16, 6), (-42, 68, 15, 5), (-112, 30, 72), (-109, 32, 74), (4, 2, 1),   0, 1,   (1, 3, -1), 1.00),
    (35, (-26, 40, 22, 8), (-24, 38, 21, 7), (-72, 34, 76),  (-69, 36, 77),  (8, 4, 2),   -3, -4, (2, 1, 1),  0.96),
    (37, (-10, 14, 34, 10), (-9, 13, 33, 9), (-48, 32, 78),  (-46, 33, 79),  (6, 3, 2),   -4, -6, (1, 0, 0),  0.88),
    (39, (-6, 10, 26, 6),  (-6, 10, 25, 6),  (-34, 30, 79),  (-32, 31, 80),  (5, 3, 2),   -4, -6, (0, 0, 0),  0.76),
    (43, (-40, 68, -26, -2), (-38, 66, -25, -2), (-20, 40, 80), (-18, 41, 81), (18, 9, 5), -10, -12, (6, 0, 1), 0.52),
    (46, (-46, 78, -32, -3), (-45, 77, -31, -3), (-12, 42, 81), (-11, 43, 82), (21, 10, 6), -11, -13, (7, 0, -1), 0.44),
    (52, (-16, 26, -10, -1), (-15, 25, -9, -1), (0, 26, 82), (1, 25, 82),   (8, 4, 2),   -4, -4, (2, 0, 0),  0.32),
    (56, (2, 2, 3, 1),     (2, 2, 3, 1),     (6, 16, 83),   (5, 16, 83),   (-2, -1, 0),  1, 2,   (-1, 0, 0), 0.24),
    (62, (-2, 4, -2, 0),   (-2, 4, -2, 0),   (2, 12, 82),   (3, 13, 82),   (2, 1, 1),    -1, 0,   (0, 0, 0),  0.22),
]

# degrees per joint at fist = 1.0, which has to be a real closed fist
FINGER_CURL = {"1": 68.0, "2": 88.0, "3": 62.0}
THUMB_CURL = {"1": 26.0, "2": 38.0, "3": 30.0}
FINGERS = ("Index", "Middle", "Ring", "Pinky")
# the rest pose fans the fingers apart; pull them back together
FINGER_SPREAD = {"Index": 12.0, "Middle": 0.0, "Ring": 10.0, "Pinky": 18.0}

# a few degrees of drift so the two sides never fire in lockstep
LEG_ABDUCT = {"l": -4.0, "r": 4.0}


def _best_sign(head, tail, axis, deg, target):
    """Which rotation direction about `axis` moves this bone's tip toward `target`."""
    best, bs = None, 1.0
    for s in (1.0, -1.0):
        tip = head + Matrix.Rotation(D(deg) * s, 3, axis) @ (tail - head)
        d = (tip - target).length
        if best is None or d < best:
            best, bs = d, s
    return bs


def hand_axes(arm):
    """Per hand: the knuckle-line curl axis and a per-finger de-splay axis,
    both signed by testing which way actually moves the tip where it should go."""
    out = {}
    B = arm.data.bones
    for side in ("Left", "Right"):
        k = side[0].lower()
        wrist = B[f"mixamorig:{side}Hand"].head_local
        idx = B[f"mixamorig:{side}HandIndex1"].head_local
        pnk = B[f"mixamorig:{side}HandPinky1"].head_local
        curl = (idx - pnk).normalized()

        probe = B[f"mixamorig:{side}HandMiddle2"]
        curl = curl * _best_sign(probe.head_local, probe.tail_local, curl, 50, wrist)

        hand_dir = (B[f"mixamorig:{side}Hand"].tail_local - wrist).normalized()
        palm_n = curl.cross(hand_dir).normalized()

        spread = {}
        mid_tip = B[f"mixamorig:{side}HandMiddle1"].tail_local
        for f in FINGERS:
            b = B[f"mixamorig:{side}Hand{f}1"]
            spread[f] = palm_n * _best_sign(b.head_local, b.tail_local, palm_n, 10, mid_tip)

        hbone = B[f"mixamorig:{side}Hand"]
        hdir = (hbone.tail_local - hbone.head_local).normalized()

        th = B[f"mixamorig:{side}HandThumb1"]
        thumb_opp = palm_n * _best_sign(th.head_local, th.tail_local, palm_n, 20,
                                        B[f"mixamorig:{side}HandPinky1"].head_local)

        out[k] = {"curl": curl, "spread": spread, "palm_n": palm_n,
                  "hdir": hdir, "thumb_opp": thumb_opp, "pronate": 0.0}
        log(f"{side} hand: curl axis {tuple(round(v,3) for v in curl)} "
            f"palm normal {tuple(round(v,3) for v in palm_n)} "
            f"hand axis {tuple(round(v,3) for v in hdir)}")
    return out


def solve_pronation(rig, hands, probe_frames=(23, 31, 39, 46)):
    """Find the forearm twist that turns the palms down through the jump.

    The rest pose leaves the palms facing up; rather than guess a sign, scan the
    twist and keep whichever angle points the palm normal most at the floor.
    """
    arm = rig.arm
    keys = {k[0]: k for k in KEYS}
    probes = [keys[f] for f in probe_frames if f in keys]
    Mw3 = arm.matrix_world.to_3x3()
    DOWN = Vector((0, 0, -1))

    for side in ("l", "r"):
        sidename = "Left" if side == "l" else "Right"
        hb = arm.data.bones[f"mixamorig:{sidename}Hand"]
        Mrest_inv = hb.matrix_local.to_3x3().inverted()
        pn = hands[side]["palm_n"]
        best, best_a = -9e9, 0.0

        for a in range(-180, 180, 6):
            hands[side]["pronate"] = float(a)
            score = 0.0
            for key in probes:
                p = pose_at(rig, key, hands)
                for pb in arm.pose.bones:
                    pb.rotation_quaternion = (1, 0, 0, 0)
                for bname, ops in p.items():
                    q = rig.local_quat(bname, ops)
                    if bname == SHORT["hips"]:
                        q = HIPS_CORR @ q
                    arm.pose.bones[bname].rotation_quaternion = q
                bpy.context.view_layer.update()
                pbh = arm.pose.bones[f"mixamorig:{sidename}Hand"]
                world_n = (Mw3 @ (pbh.matrix.to_3x3() @ Mrest_inv @ pn)).normalized()
                score += world_n.dot(DOWN)
            if score > best:
                best, best_a = score, float(a)

        hands[side]["pronate"] = best_a
        log(f"{sidename} forearm pronation {best_a:+.0f} deg "
            f"(palm-down score {best/len(probes):+.2f})")

    for pb in arm.pose.bones:
        pb.rotation_quaternion = (1, 0, 0, 0)
    bpy.context.view_layer.update()
    return hands


def pose_at(rig, key, hands):
    """Turn one KEYS row into {bone_name: [(axis, deg), ...]}."""
    (fr, legL, legR, armL, armR, spine, neck, head, hipsrot, fist) = key
    p = {}

    for side, leg, arm_ in (("l", legL, armL), ("r", legR, armR)):
        thigh, knee, ankle, toe = leg
        phi, elbow, adduct = arm_
        sgn = 1.0 if side == "l" else -1.0
        cax = hands[side]["curl"]

        p[SHORT[f"{side}_upleg"]] = [("X", thigh), ("Y", LEG_ABDUCT[side])]
        p[SHORT[f"{side}_leg"]] = [("X", knee)]
        p[SHORT[f"{side}_foot"]] = [("X", ankle)]
        p[SHORT[f"{side}_toebase"]] = [("X", toe)]

        # The forearm carries NO twist at all - it only flexes at the elbow -
        # so there is nothing to blend across its length. Splitting a ~180 degree
        # twist between two bones is what strangled it: linear blend skinning
        # averages two frames 180 degrees apart to almost nothing, wherever the
        # seam is put. Pronation goes on the hand, whose own axis is genuinely
        # perpendicular to the palm (the upper arm's is not, so twisting there
        # cannot orient the palm at all). The wrist takes the relative twist and
        # holds up because the skinning is dual-quaternion.
        p[SHORT[f"{side}_arm"]] = [("Y", adduct * sgn), ("X", phi)]
        p[SHORT[f"{side}_forearm"]] = [("Z", -elbow * sgn)]
        p[SHORT[f"{side}_hand"]] = [(hands[side]["hdir"], hands[side]["pronate"]),
                                    (cax, elbow * 0.16 - 6.0)]
        p[SHORT[f"{side}_shoulder"]] = [("Z", -phi * 0.06 * sgn), ("Y", -phi * 0.05 * sgn)]

        sidename = "Left" if side == "l" else "Right"
        for f in FINGERS:
            for j, base in FINGER_CURL.items():
                ops = [(cax, base * fist)]
                if j == "1":
                    ops.insert(0, (hands[side]["spread"][f], FINGER_SPREAD[f]))
                p[f"mixamorig:{sidename}Hand{f}{j}"] = ops
        # the thumb has to swing across the palm as well as curl, or a closed
        # fist reads as a hand with the thumb sticking straight out
        opp = hands[side]["thumb_opp"]
        for j, base in THUMB_CURL.items():
            ops = [(cax, base * fist * 0.7)]
            if j == "1":
                ops.insert(0, (opp, 34.0 * fist))
            p[f"mixamorig:{sidename}HandThumb{j}"] = ops

    sp, sp1, sp2 = spine
    p[SHORT["spine"]] = [("X", sp)]
    p[SHORT["spine1"]] = [("X", sp1)]
    p[SHORT["spine2"]] = [("X", sp2)]
    p[SHORT["neck"]] = [("X", neck)]
    p[SHORT["head"]] = [("X", head)]
    hx, hy, hz = hipsrot
    p[SHORT["hips"]] = [("X", hx), ("Y", hy), ("Z", hz)]
    return p


HIPS_CORR = Quaternion((1, 0, 0), D(-90))   # stands the rig up in world


def author_jump(rig):
    arm = rig.arm
    arm.animation_data_clear()
    arm.animation_data_create()

    for pb in arm.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)

    hands = hand_axes(arm)
    solve_pronation(rig, hands)
    for key in KEYS:
        fr = key[0]
        p = pose_at(rig, key, hands)
        for bname, ops in p.items():
            pb = arm.pose.bones[bname]
            q = rig.local_quat(bname, ops)
            if bname == SHORT["hips"]:
                q = HIPS_CORR @ q
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=fr)

    arm.animation_data.action.name = "Jump_Feminine"
    log("authored", len(KEYS), "key poses")
    return arm.animation_data.action


def iter_fcurves(action):
    if hasattr(action, "layers") and action.layers:
        for lay in action.layers:
            for st in lay.strips:
                for cb in st.channelbags:
                    for fc in cb.fcurves:
                        yield fc
    else:
        for fc in action.fcurves:
            yield fc


def offset_overlap(action):
    """Drag: let the spine, neck, head and forearms arrive a frame or two late."""
    lag = {
        "Spine1": 1, "Spine2": 1, "Neck": 2, "Head": 3,
        "LeftForeArm": 1, "RightForeArm": 1, "LeftHand": 2, "RightHand": 2,
        "LeftShoulder": 1, "RightShoulder": 1,
    }
    n = 0
    for fc in iter_fcurves(action):
        if '["' not in fc.data_path:
            continue
        bone = fc.data_path.split('"')[1].replace("mixamorig:", "")
        d = lag.get(bone)
        if not d:
            continue
        for kp in fc.keyframe_points:
            kp.co.x += d
            kp.handle_left.x += d
            kp.handle_right.x += d
        n += 1
    log(f"overlap: shifted {n} curves on {len(lag)} bones")


def smooth_handles(action):
    for fc in iter_fcurves(action):
        for kp in fc.keyframe_points:
            kp.interpolation = 'BEZIER'
            kp.handle_left_type = 'AUTO_CLAMPED'
            kp.handle_right_type = 'AUTO_CLAMPED'
        fc.update()


# ================================================= 5. foot planting + ballistics
def foot_probe_points(rig, mesh):
    """Heel / ball / toe samples taken off the mesh, in their foot bone's local space."""
    arm = rig.arm
    A = arm.matrix_world.inverted() @ mesh.matrix_world
    co = [A @ v.co for v in mesh.data.vertices]
    probes = []
    for side, sgn in (("Left", 1), ("Right", -1)):
        sel = [c for c in co if c.z < -42 and (c.x * sgn) > 0]
        if not sel:
            continue
        heel = max(sel, key=lambda c: c.y)          # +Y is behind
        toe = min(sel, key=lambda c: c.y)
        ball = min(sel, key=lambda c: (c.y - (toe.y * 0.7 + heel.y * 0.3)) ** 2 + c.z)
        for label, pt, bone in (("heel", heel, f"mixamorig:{side}Foot"),
                                ("ball", ball, f"mixamorig:{side}ToeBase"),
                                ("toe", toe, f"mixamorig:{side}ToeBase")):
            Mb = arm.data.bones[bone].matrix_local
            probes.append((f"{side}_{label}", bone, Mb.inverted() @ pt, label))
        log(f"{side} foot probes: heel={tuple(round(v,1) for v in heel)} "
            f"ball={tuple(round(v,1) for v in ball)} toe={tuple(round(v,1) for v in toe)}")
    return probes


def probe_world(rig, probes):
    arm = rig.arm
    out = []
    for name, bone, local, label in probes:
        pb = arm.pose.bones[bone]
        out.append((label, arm.matrix_world @ (pb.matrix @ local)))
    return out


def solve_contacts(rig, mesh, action, sc):
    """Key the Hips so planted feet stay planted and the flight path is ballistic."""
    arm = rig.arm
    probes = foot_probe_points(rig, mesh)
    hips = arm.pose.bones[SHORT["hips"]]

    def eval_frame(f):
        sc.frame_set(f)
        bpy.context.view_layer.update()

    # neutral stance defines where "on the ground, in place" is
    hips.location = (0, 0, 0)
    eval_frame(F_START)
    pts = probe_world(rig, probes)
    balls = [p for lbl, p in pts if lbl == "ball"]
    anchor_xy = Vector((sum(b.x for b in balls) / len(balls),
                        sum(b.y for b in balls) / len(balls)))
    log("stance anchor xy", tuple(round(v, 4) for v in anchor_xy),
        "lowest z", round(min(p.z for _, p in pts), 4))

    contact = list(range(F_START, F_TAKEOFF + 1)) + list(range(F_LAND, F_LAST + 1))
    solved = {}
    for f in contact:
        hips.location = (0, 0, 0)
        eval_frame(f)
        pts = probe_world(rig, probes)
        balls = [p for lbl, p in pts if lbl == "ball"]
        cur_xy = Vector((sum(b.x for b in balls) / len(balls),
                         sum(b.y for b in balls) / len(balls)))
        low = min(p.z for _, p in pts)
        solved[f] = Vector((anchor_xy.x - cur_xy.x, anchor_xy.y - cur_xy.y, GROUND_Z - low))

    # ballistic arc between the last and first contact
    d0, d1 = solved[F_TAKEOFF], solved[F_LAND]
    T = F_LAND - F_TAKEOFF
    # z(t) = d0.z + a t + b t^2, peak = d0.z + APEX, z(T) = d1.z
    dz = d1.z - d0.z
    # b from requiring peak height APEX:  -a^2/(4b) = APEX, a = (dz - b T^2)/T
    aa = T * T * T * T
    bb = 2 * T * T * (-dz) + 4 * APEX_WORLD * T * T
    cc = dz * dz
    disc = max(bb * bb - 4 * aa * cc, 0.0)
    b = (-bb - math.sqrt(disc)) / (2 * aa)
    a = (dz - b * T * T) / T
    log(f"flight: T={T}f  apex={APEX_WORLD:.3f}  a={a:.4f} b={b:.5f} "
        f"peak={-a*a/(4*b) if b else 0:.3f}")

    for f in range(F_TAKEOFF + 1, F_LAND):
        t = f - F_TAKEOFF
        u = t / T
        s = u * u * (3 - 2 * u)
        solved[f] = Vector((d0.x + (d1.x - d0.x) * s,
                            d0.y + (d1.y - d0.y) * s,
                            d0.z + a * t + b * t * t))

    for f in range(F_START, F_LAST + 1):
        hips.location = rig.hips_loc_from_world(solved[f])
        hips.keyframe_insert("location", frame=f)

    for fc in iter_fcurves(action):
        if fc.data_path.endswith("location") and "Hips" in fc.data_path:
            for kp in fc.keyframe_points:
                kp.interpolation = 'BEZIER'
                kp.handle_left_type = 'AUTO_CLAMPED'
                kp.handle_right_type = 'AUTO_CLAMPED'
            fc.update()

    log(f"hips solved over {len(solved)} frames; "
        f"apex hip lift {max(v.z for v in solved.values()) - solved[F_START].z:.3f} world units")
    return solved, probes


def verify_contacts(rig, probes, sc):
    """Planted feet must sit on the ground; airborne feet must clear it."""
    worst_contact, slide, min_air = 0.0, 0.0, 1e9
    prev_xy = None
    for f in range(F_START, F_LAST + 1):
        sc.frame_set(f)
        bpy.context.view_layer.update()
        pts = probe_world(rig, probes)
        low = min(p.z for _, p in pts)
        balls = [p for lbl, p in pts if lbl == "ball"]
        xy = Vector((sum(b.x for b in balls) / len(balls),
                     sum(b.y for b in balls) / len(balls)))
        if F_START <= f <= F_TAKEOFF or F_LAND <= f <= F_LAST:
            worst_contact = max(worst_contact, abs(low - GROUND_Z))
            if prev_xy is not None:
                slide = max(slide, (xy - prev_xy).length)
            prev_xy = xy
        else:
            min_air = min(min_air, low - GROUND_Z)
            prev_xy = None
    log(f"CHECK planted feet: max ground error {worst_contact*1000:.2f} mm, "
        f"max slide/frame {slide*1000:.2f} mm")
    log(f"CHECK airborne: min ground clearance {min_air*1000:.1f} mm")


def verify_loop(rig, sc):
    """First and last frame should match, or the clip won't cycle."""
    arm = rig.arm
    snap = {}
    for f in (F_START, F_LAST):
        sc.frame_set(f)
        bpy.context.view_layer.update()
        snap[f] = {pb.name: pb.matrix.translation.copy() for pb in arm.pose.bones}
    worst, where = 0.0, ""
    for name, a in snap[F_START].items():
        d = (a - snap[F_LAST][name]).length
        if d > worst:
            worst, where = d, name
    log(f"CHECK loop f{F_START} vs f{F_LAST}: max bone drift "
        f"{worst*10:.2f} mm ({where})")


def verify_elbows(rig, mesh, sc):
    """Elbow cross-section radius vs rest, plus the relative twist at the joint.

    A candy-wrapper collapse shows up as the radius falling well below rest
    while the Arm->ForeArm twist is large.
    """
    arm = rig.arm
    A = arm.matrix_world.inverted() @ mesh.matrix_world
    rest = [A @ v.co for v in mesh.data.vertices]
    gidx = {g.index: g.name for g in mesh.vertex_groups}

    for side in ("Left", "Right"):
        ab = arm.data.bones[f"mixamorig:{side}Arm"]
        fb = arm.data.bones[f"mixamorig:{side}ForeArm"]
        elbow = fb.head_local
        axis = (fb.tail_local - elbow).normalized()
        want = {f"mixamorig:{side}Arm", f"mixamorig:{side}ForeArm", f"twist_fore.{side[0]}"}

        ring = []
        for v in mesh.data.vertices:
            if not v.groups:
                continue
            dom = max(v.groups, key=lambda g: g.weight)
            if gidx.get(dom.group) not in want:
                continue
            d = rest[v.index] - elbow
            if abs(d.dot(axis)) < 1.2:
                ring.append(v.index)
        if len(ring) < 8:
            log(f"CHECK elbow {side}: too few ring verts ({len(ring)})")
            continue
        r0 = np.mean([ (rest[i] - elbow - axis * (rest[i] - elbow).dot(axis)).length
                       for i in ring ])

        worst, worst_f, tw_at_worst = 1e9, None, 0.0
        for f in range(F_START, F_LAST + 1):
            sc.frame_set(f)
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            ev = mesh.evaluated_get(dg)
            me = ev.to_mesh()
            pa = arm.pose.bones[f"mixamorig:{side}Arm"]
            pf = arm.pose.bones[f"mixamorig:{side}ForeArm"]
            e = pf.head
            ax = (pf.tail - e).normalized()
            rs = []
            for i in ring:
                p = A @ me.vertices[i].co        # deformed, into armature space
                d = p - e
                rs.append((d - ax * d.dot(ax)).length)
            ev.to_mesh_clear()
            r = float(np.mean(rs))
            rel = pa.matrix.to_3x3().inverted() @ pf.matrix.to_3x3()
            q = rel.to_quaternion()
            aq, ang = q.to_axis_angle()
            twist = math.degrees(ang * aq.dot(Vector((0, 1, 0))))
            if r / r0 < worst:
                worst, worst_f, tw_at_worst = r / r0, f, twist
        log(f"CHECK elbow {side}: {len(ring)} ring verts, worst radius "
            f"{worst*100:.1f}% of rest at f{worst_f} (joint twist {tw_at_worst:+.1f} deg)")


def verify_garment(rig, mesh, bra, sc, label="garment", bodice_only=False):
    """How snug is it, and do the straps sit on the shoulders or above them?

    For a dress, only the bodice is measured - a skirt is meant to stand well
    off the body and would swamp the average.
    """
    if bra is None or bra.hide_viewport:
        return
    from mathutils.bvhtree import BVHTree
    arm = rig.arm
    worst_gap, worst_f = None, None
    for f in (F_START, F_TAKEOFF, 31, F_LAND, 46):
        sc.frame_set(f)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        bev = mesh.evaluated_get(dg)
        bm = bev.to_mesh()
        bm.calc_loop_triangles()
        bvh = BVHTree.FromPolygons([tuple(mesh.matrix_world @ v.co) for v in bm.vertices],
                                   [tuple(t.vertices) for t in bm.loop_triangles],
                                   all_triangles=True)
        bev.to_mesh_clear()
        gev = bra.evaluated_get(dg)
        gm = gev.to_mesh()
        pts = [bra.matrix_world @ v.co for v in gm.vertices]
        top = max(p.z for p in pts)
        cut = -1e9
        if bodice_only:
            lo = min(p.z for p in pts)
            cut = lo + 0.62 * (top - lo)
        gaps = []
        for p in pts:
            if p.z < cut:
                continue
            hit = bvh.find_nearest(p)
            if hit[0] is not None:
                gaps.append((p - hit[0]).length)
        gev.to_mesh_clear()
        gaps = np.array(gaps) * 1000.0
        med, p90 = float(np.median(gaps)), float(np.percentile(gaps, 90))
        if worst_gap is None or p90 > worst_gap[1]:
            worst_gap, worst_f = (med, p90, float(gaps.max())), f
        if f == F_START:
            sh = max((arm.matrix_world @ arm.pose.bones[f"mixamorig:{s}Shoulder"].head).z
                     for s in ("Left", "Right"))
            log(f"CHECK {label} straps: top z {top:.3f} vs shoulder joint {sh:.3f} "
                f"-> {(top - sh)*1000:+.0f} mm")
    log(f"CHECK {label} fit: gap median {worst_gap[0]:.1f} mm, p90 {worst_gap[1]:.1f} mm, "
        f"max {worst_gap[2]:.1f} mm (worst frame f{worst_f})")


def verify_extent(objs, sc):
    """Real deformed vertex extents - bound_box can hide a stray vertex."""
    for ob in objs:
        # a viewport-hidden object does not evaluate its modifiers, so its
        # "extent" would just be the undeformed rest mesh
        if ob is None or ob.hide_viewport:
            continue
        worst = None
        for f in (F_START, F_TAKEOFF, 31, F_LAND, F_LAST):
            sc.frame_set(f)
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            ev = ob.evaluated_get(dg)
            me = ev.to_mesh()
            pts = [ob.matrix_world @ v.co for v in me.vertices]
            lo = Vector((min(p[i] for p in pts) for i in range(3)))
            hi = Vector((max(p[i] for p in pts) for i in range(3)))
            ev.to_mesh_clear()
            if worst is None:
                worst = [lo, hi]
            else:
                worst[0] = Vector((min(worst[0][i], lo[i]) for i in range(3)))
                worst[1] = Vector((max(worst[1][i], hi[i]) for i in range(3)))
        log(f"CHECK extent {ob.name}: {tuple(round(v,3) for v in worst[0])} .. "
            f"{tuple(round(v,3) for v in worst[1])}")


# =================================================================== 6. jiggle
JIGGLE = [
    # name            parent               region test                                  radius cap  freq zeta  along gain
    ("jig_breast.L", "mixamorig:Spine2", dict(side=1, zlo=19, zhi=34, front=True), 7.0, 0.82, 4.3, 0.15, 0.40, 1.75),
    ("jig_breast.R", "mixamorig:Spine2", dict(side=-1, zlo=19, zhi=34, front=True), 7.0, 0.82, 4.1, 0.16, 0.40, 1.75),
    ("jig_glute.L", "mixamorig:Hips", dict(side=1, zlo=0, zhi=17, front=False), 8.5, 0.78, 5.6, 0.24, 0.35, 1.45),
    ("jig_glute.R", "mixamorig:Hips", dict(side=-1, zlo=0, zhi=17, front=False), 8.5, 0.78, 5.4, 0.25, 0.35, 1.45),
    ("jig_belly", "mixamorig:Spine", dict(side=0, zlo=12, zhi=22, front=True), 7.0, 0.46, 3.4, 0.42, 0.50, 0.75),
]
MAX_SWING = 0.38          # cap the spring offset at this fraction of the bone length
MAX_SQUASH = 0.11         # volume squash on the jiggle bone, +/- fraction


def find_apex(co, region):
    side, zlo, zhi, front = region["side"], region["zlo"], region["zhi"], region["front"]
    sel = []
    for c in co:
        if not (zlo <= c.z <= zhi):
            continue
        if side and c.x * side < 1.2:
            continue
        if side == 0 and abs(c.x) > 7.0:
            continue
        if abs(c.x) > 16.0:            # stay off the arms
            continue
        if front and c.y > 1.0:
            continue
        if not front and c.y < 0.0:
            continue
        sel.append(c)
    if not sel:
        return None
    return min(sel, key=lambda c: c.y) if front else max(sel, key=lambda c: c.y)


def add_jiggle_bones(rig, mesh):
    arm = rig.arm
    A = arm.matrix_world.inverted() @ mesh.matrix_world
    co = [A @ v.co for v in mesh.data.vertices]

    specs = []
    for name, parent, region, radius, cap, freq, zeta, along, gain in JIGGLE:
        apex = find_apex(co, region)
        if apex is None:
            log("!! no apex found for", name)
            continue
        front = region["front"]
        depth = 6.0 if "breast" in name else (7.5 if "glute" in name else 6.5)
        n = Vector((0, -1, 0)) if front else Vector((0, 1, 0))
        head = apex - n * depth + Vector((0, 0, 1.0))
        tail = apex + n * 1.5
        specs.append(dict(name=name, parent=parent, head=head, tail=tail, apex=apex,
                          radius=radius, cap=cap, freq=freq, zeta=zeta, along=along,
                          gain=gain, region=region))
        log(f"{name}: apex={tuple(round(v,1) for v in apex)} "
            f"head={tuple(round(v,1) for v in head)} len={(tail-head).length:.1f}")

    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for s in specs:
        eb = arm.data.edit_bones.new(s["name"])
        eb.head = s["head"]
        eb.tail = s["tail"]
        eb.roll = 0.0
        eb.parent = arm.data.edit_bones[s["parent"]]
        eb.use_connect = False
        eb.use_deform = True
    bpy.ops.object.mode_set(mode='OBJECT')

    # ---- weights, with the existing deform groups scaled back so nothing doubles up
    vgs = {s["name"]: mesh.vertex_groups.new(name=s["name"]) for s in specs}
    other = [g for g in mesh.vertex_groups if g.name not in vgs]

    for s in specs:
        region, r, cap = s["region"], s["radius"], s["cap"]
        apex = s["apex"]
        side, zlo, zhi, front = region["side"], region["zlo"], region["zhi"], region["front"]
        n_hit = 0
        for i, c in enumerate(co):
            if side and c.x * side < 0.0:
                continue
            if side == 0 and abs(c.x) > 11.0:
                continue
            if abs(c.x) > 17.0:
                continue
            if front and c.y > 3.0:
                continue
            if not front and c.y < -2.0:
                continue
            if not (zlo - 5 <= c.z <= zhi + 5):
                continue
            d = (c - apex).length
            if d >= r:
                continue
            t = 1.0 - d / r
            w = cap * (t * t * (3 - 2 * t))
            if w <= 0.001:
                continue
            vgs[s["name"]].add([i], w, 'REPLACE')
            v = mesh.data.vertices[i]
            for g in v.groups:
                gname = mesh.vertex_groups[g.group].name
                if gname in vgs:
                    continue
                g.weight *= (1.0 - w)
            n_hit += 1
        log(f"{s['name']}: weighted {n_hit} verts (r={r}, cap={cap})")

    return specs


def bake_springs(rig, specs, sc, action):
    """Damped spring per bone, driven by that bone's own rigid motion.

    Bones are baked one at a time in parent-before-child order: a chain link
    only sees its parent's motion once the parent's curves are already in the
    action, which is what makes the hair chains propagate down their length.
    """
    arm = rig.arm
    dt = 1.0 / FPS
    SUB = 8
    h = dt / SUB

    def depth(name):
        d, b = 0, arm.data.bones[name]
        while b.parent:
            d += 1
            b = b.parent
        return d

    for s in sorted(specs, key=lambda s: depth(s["name"])):
        name = s["name"]
        pb = arm.pose.bones[name]
        pb.rotation_mode = 'QUATERNION'
        L = arm.data.bones[name].length
        w0 = 2 * math.pi * s["freq"]
        k = w0 * w0
        c = 2 * s["zeta"] * w0
        maxd = s.get("max_swing", MAX_SWING) * L
        squash = s.get("squash", MAX_SQUASH)

        st = None
        out = []
        # run the clip twice and keep only the second pass: by then the spring
        # has settled onto the periodic orbit, so frame 1 and the last frame
        # agree and the cycle loops without a jolt
        for rep in range(2):
            for f in range(F_START, F_LAST + 1):
                sc.frame_set(f)
                bpy.context.view_layer.update()
                M = pb.matrix                 # armature space, rigid for this bone
                target = M @ Vector((0, L, 0))
                if st is None:
                    st = {"x": target.copy(), "v": Vector((0, 0, 0))}
                collide = s.get("collide")
                for _ in range(SUB):
                    acc = (target - st["x"]) * k - st["v"] * c
                    st["v"] += acc * h
                    st["x"] += st["v"] * h
                    # enforce every substep, not once per frame: the spring is
                    # stiff enough to walk straight back through a knee otherwise
                    if collide is not None:
                        fixed = collide(st["x"])
                        d = fixed - st["x"]
                        if d.length > 1e-9:
                            n = d.normalized()
                            vn = st["v"].dot(n)
                            if vn < 0:
                                st["v"] -= n * vn
                            st["x"] = fixed

                if rep == 0:
                    continue

                d = (st["x"] - target) * s["gain"]
                if d.length > maxd:
                    d = d.normalized() * maxd
                d_local = M.to_3x3().inverted() @ d
                # tissue resists stretching along the bone more than it swings
                d_local.y *= s["along"]
                tail_rest = Vector((0, L, 0))
                q = tail_rest.rotation_difference(tail_rest + d_local)
                stretch = 1.0
                if squash > 0:
                    stretch = min(max(1.0 + (d_local.y / L) * 0.6, 1 - squash), 1 + squash)
                out.append((f, q, stretch))

        for f, q, stretch in out:
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f)
            if squash > 0:
                inv = 1.0 / math.sqrt(stretch)
                pb.scale = (inv, stretch, inv)
                pb.keyframe_insert("scale", frame=f)
        amp = max(abs(q.to_axis_angle()[1]) for _, q, _ in out) if out else 0.0
        log(f"{name}: baked {len(out)} frames, peak swing {math.degrees(amp):.1f} deg")

    names = {s["name"] for s in specs}
    for fc in iter_fcurves(action):
        if '["' in fc.data_path and fc.data_path.split('"')[1] in names:
            for kp in fc.keyframe_points:
                kp.interpolation = 'BEZIER'
                kp.handle_left_type = 'AUTO_CLAMPED'
                kp.handle_right_type = 'AUTO_CLAMPED'
            fc.update()


# ============================================================ 6b. deformation
def improve_deformation(objs, mesh):
    """Dual-quaternion skinning plus a corrective smooth over the fingers.

    Linear blend skinning collapses cross-sections wherever two influences
    differ by a large rotation - the shoulder now carries the whole pronation
    twist, and the finger joints have only a couple of edge loops to bend over.
    Dual quaternions interpolate rotation properly instead of averaging
    positions, which fixes both without touching the weights.
    """
    for ob in objs:
        if ob is None:
            continue
        for m in ob.modifiers:
            if m.type == 'ARMATURE':
                m.use_deform_preserve_volume = True
        log(f"{ob.name}: dual-quaternion skinning on")

    # fingers get a light relax pass - their topology is ~2 loops per joint and
    # a closed fist beads at the knuckles no matter how the weights are set
    g = mesh.vertex_groups.new(name="smooth_fingers")
    gidx = {vg.index: vg.name for vg in mesh.vertex_groups}
    n = 0
    for v in mesh.data.vertices:
        w = 0.0
        for grp in v.groups:
            name = gidx.get(grp.group, "")
            if "Hand" in name and name[-1].isdigit():      # finger segments only
                w = max(w, grp.weight)
        if w > 0.02:
            g.add([v.index], min(1.0, w), 'REPLACE')
            n += 1
    if n:
        cs = mesh.modifiers.new("Finger_Smooth", 'CORRECTIVE_SMOOTH')
        cs.vertex_group = g.name
        cs.factor = 0.55
        cs.iterations = 12
        cs.smooth_type = 'LENGTH_WEIGHTED'
        cs.use_only_smooth = False
        # new modifiers append to the end, i.e. after the armature, which is
        # where a corrective smooth has to sit to see the deformed result
        log(f"finger corrective smooth over {n} verts; "
            f"stack = {[m.type for m in mesh.modifiers]}")
    return n


# ===================================================================== 7. hair
N_STRANDS = 470
STRAND_SEGS = 15
STRAND_W0 = 0.78          # ribbon half-width at the root, rest-space units
HAIR_OFFSET = 0.35        # how far the strands stand off the scalp
# chain name, root-x sign, root-y sign (-Y is the face side)
HAIR_CLUSTERS = [("FL", 1, -1), ("FR", -1, -1), ("BL", 1, 1), ("BR", -1, 1)]
HAIR_LINKS = 3
# per link: spring frequency, damping ratio, gain - tips swing loosest
HAIR_SPRING = [(3.4, 0.28, 0.50), (2.9, 0.24, 0.72), (2.4, 0.20, 0.95)]


FACE_HALF_X = 6.4         # hair is kept outside this column in front of the face
FACE_TOP_Z = 47.5         # above this it may lie across the crown


def _smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def _smooth01(a):
    a = np.clip(a, 0.0, 1.0)
    return a * a * (3 - 2 * a)


def face_clear(p):
    """Push a strand point out of the column in front of the face.

    Collision alone only stops hair entering the head - it happily hangs as a
    curtain right across the face. Real hair parts around it, so force that.
    """
    if p.y >= -1.5 or p.z >= FACE_TOP_Z or abs(p.x) >= FACE_HALF_X:
        return p
    w = _smoothstep((FACE_TOP_Z - p.z) / 4.0) * _smoothstep((-1.5 - p.y) / 2.5)
    if w <= 0.0:
        return p
    s = 1.0 if p.x >= 0 else -1.0
    p.x = p.x * (1 - w) + s * FACE_HALF_X * w
    return p


def scalp_points(rig, mesh):
    """Vertices on top of the skull, with a hairline that rides higher in front."""
    arm = rig.arm
    A = arm.matrix_world.inverted() @ mesh.matrix_world
    nA = A.to_3x3().inverted().transposed()
    co = [A @ v.co for v in mesh.data.vertices]
    no = [(nA @ v.normal).normalized() for v in mesh.data.vertices]

    gi = mesh.vertex_groups["mixamorig:Head"].index
    hw = {}
    for v in mesh.data.vertices:
        for g in v.groups:
            if g.group == gi:
                hw[v.index] = g.weight

    sel = []
    for i, c in enumerate(co):
        if hw.get(i, 0.0) < 0.6:
            continue
        # front (-Y) hairline sits ~6 units higher than the nape
        zt = 43.2 - 3.0 * max(-1.0, min(1.0, c.y / 8.0))
        if c.z < zt:
            continue
        if no[i].z < -0.15:            # skip anything facing downward (under-jaw)
            continue
        sel.append(i)
    log(f"scalp: {len(sel)} candidate vertices")
    return sel, co, no


def farthest_point_sample(pts, idxs, n, seed=3):
    if len(idxs) <= n:
        return list(idxs)
    rnd = np.random.default_rng(seed)
    chosen = [int(idxs[rnd.integers(len(idxs))])]
    P = np.array([tuple(pts[i]) for i in idxs])
    d = np.linalg.norm(P - np.array(tuple(pts[chosen[0]])), axis=1)
    for _ in range(n - 1):
        k = int(np.argmax(d))
        chosen.append(int(idxs[k]))
        d = np.minimum(d, np.linalg.norm(P - P[k], axis=1))
    return chosen


def trace_strands(rig, mesh, roots, co, no):
    """Grow each strand off the scalp, keeping it outside the body surface."""
    from mathutils.bvhtree import BVHTree
    mesh.data.calc_loop_triangles()
    A = rig.arm.matrix_world.inverted() @ mesh.matrix_world
    verts = [tuple(A @ v.co) for v in mesh.data.vertices]
    tris = [tuple(t.vertices) for t in mesh.data.loop_triangles]
    bvh = BVHTree.FromPolygons(verts, tris, all_triangles=True)

    head_ctr = Vector((0.0, 1.0, 41.0))       # skull centre in rest space
    rnd = np.random.default_rng(11)
    strands = []
    for ri in roots:
        r = co[ri].copy()
        n = no[ri].copy()
        radial = Vector((r.x - head_ctr.x, r.y - head_ctr.y, 0.0))
        radial = radial.normalized() if radial.length > 1e-4 else Vector((0, 1, 0))

        back = max(0.0, min(1.0, (r.y + 8.0) / 16.0))
        length = 32.0 * (0.70 + 0.52 * back) * float(rnd.uniform(0.88, 1.12))
        step = length / STRAND_SEGS

        # strands rooted over the forehead have to sweep out around the face;
        # left to fall straight they just curtain across it
        front = max(0.0, min(1.0, -(r.y + 1.0) / 6.0))
        side = Vector((1.0 if r.x >= 0 else -1.0, 0, 0))
        fall = (Vector((0, 0, -1)) + radial * 0.22 + side * (0.62 * front)).normalized()

        # hair leaves the scalp along the surface, not along its normal - take
        # the tangential part of "down"; at the crown that degenerates, so the
        # strands flow outward from the whorl instead
        t0 = fall - n * fall.dot(n)
        if t0.length < 0.25:
            t0 = radial - n * radial.dot(n)
        t0 = t0.normalized() if t0.length > 1e-4 else radial

        jitter = Vector(tuple(rnd.normal(0, 1, 3))) * 0.10
        phase = float(rnd.uniform(0, 6.28))
        amp = float(rnd.uniform(0.25, 0.85))

        p = r + n * HAIR_OFFSET
        d = t0.copy()
        pts = [p.copy()]
        for s in range(1, STRAND_SEGS + 1):
            t = s / STRAND_SEGS
            # gravity takes over quickly, otherwise crown strands sail outward
            # and the whole wig flares into a cone
            f = _smoothstep((t - 0.04) / 0.34)
            want = (t0 * (1 - f) + fall * f + jitter * f).normalized()
            # gentle wave so the mass does not read as a helmet
            want = (want + radial * (amp * 0.07 * math.sin(t * 5.0 + phase))).normalized()
            d = (d * 0.36 + want * 0.64).normalized()

            q = p + d * step
            hit = bvh.find_nearest(q)
            if hit[0] is not None:
                loc, nrm = hit[0], hit[1]
                off = HAIR_OFFSET + 0.55 * t
                if (q - loc).dot(nrm) < off:
                    q = loc + nrm * off
                    nd = q - p
                    if nd.length > 1e-5:
                        d = nd.normalized()
            p = face_clear(q)
            pts.append(p.copy())
        strands.append({"pts": pts, "root": r, "radial": radial, "nroot": n})

    clump_strands(strands, bvh)
    return strands


N_CLUMPS = 34
CLUMP_PULL = 0.50


def clump_strands(strands, bvh):
    """Pull strands toward shared clump paths - loose hair gathers into locks,
    and without this the wig reads as an even fan of separate ribbons."""
    roots = [s["root"] for s in strands]
    seeds = farthest_point_sample(roots, list(range(len(strands))), N_CLUMPS, seed=5)
    seed_pts = [roots[i] for i in seeds]

    groups = [[] for _ in seeds]
    for si, s in enumerate(strands):
        k = min(range(len(seed_pts)), key=lambda j: (s["root"] - seed_pts[j]).length)
        groups[k].append(si)

    for g in groups:
        if not g:
            continue
        mean = []
        for i in range(STRAND_SEGS + 1):
            c = Vector((0, 0, 0))
            for si in g:
                c += strands[si]["pts"][i]
            mean.append(c / len(g))
        for si in g:
            pts = strands[si]["pts"]
            for i in range(STRAND_SEGS + 1):
                t = i / STRAND_SEGS
                w = CLUMP_PULL * _smoothstep(t / 0.8)
                p = pts[i].lerp(mean[i], w)
                hit = bvh.find_nearest(p)
                if hit[0] is not None:
                    loc, nrm = hit[0], hit[1]
                    off = HAIR_OFFSET + 0.5 * t
                    if (p - loc).dot(nrm) < off:
                        p = loc + nrm * off
                pts[i] = face_clear(p)


def build_hair(rig, mesh, sc):
    arm = rig.arm
    A = arm.matrix_world.inverted() @ mesh.matrix_world
    Ainv = A.inverted()

    sel, co, no = scalp_points(rig, mesh)
    if not sel:
        log("!! no scalp found, skipping hair")
        return None, []
    roots = farthest_point_sample(co, sel, N_STRANDS)
    strands = trace_strands(rig, mesh, roots, co, no)
    log(f"traced {len(strands)} strands x {STRAND_SEGS + 1} points")

    # ---- cluster centroids for weighting
    cl_ctr = []
    for name, sx, sy in HAIR_CLUSTERS:
        pick = [s for s in strands if (1 if s["root"].x >= 0 else -1) == sx
                and (1 if s["root"].y >= 0 else -1) == sy]
        if not pick:
            pick = strands
        c = Vector((0, 0, 0))
        for s in pick:
            c += s["root"]
        cl_ctr.append(c / len(pick))
    sigma = 9.0

    for s in strands:
        w = np.array([math.exp(-((s["root"] - c).length / sigma) ** 2) for c in cl_ctr])
        s["cw"] = w / w.sum()

    # ---- ribbon mesh
    verts, faces, uvs = [], [], []
    for s in strands:
        pts = s["pts"]
        base = len(verts)
        # keep the ribbon facing the way it did at the root; deriving "outward"
        # per point flips the ribbon edge-on once the strand hangs past the head
        outw = s["nroot"]
        for i, p in enumerate(pts):
            t = i / STRAND_SEGS
            tan = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)])
            tan = tan.normalized() if tan.length > 1e-6 else Vector((0, 0, -1))
            wdir = tan.cross(outw)
            wdir = wdir.normalized() if wdir.length > 1e-6 else Vector((1, 0, 0))
            hw = STRAND_W0 * (1.0 - 0.72 * t)
            verts.append(p - wdir * hw)
            verts.append(p + wdir * hw)
            uvs.append((0.0, t))
            uvs.append((1.0, t))
        for i in range(STRAND_SEGS):
            a = base + i * 2
            faces.append((a, a + 1, a + 3, a + 2))
        s["vbase"] = base

    hm = bpy.data.meshes.new("Hair_Mesh")
    hm.from_pydata([tuple(Ainv @ v) for v in verts], [], faces)
    hm.update()
    uvlay = hm.uv_layers.new(name="UVMap")
    for poly in hm.polygons:
        for li in poly.loop_indices:
            uvlay.data[li].uv = uvs[hm.loops[li].vertex_index]
    hair = bpy.data.objects.new("Hair", hm)
    sc.collection.objects.link(hair)
    hair.matrix_world = mesh.matrix_world.copy()

    # ---- hair bone chains
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.data.edit_bones
    chain_names = []
    for ci, (name, sx, sy) in enumerate(HAIR_CLUSTERS):
        pick = [s for s in strands if int(np.argmax(s["cw"])) == ci] or strands
        ts = [0.16, 0.46, 0.74, 1.0]
        nodes = []
        for t in ts:
            k = min(int(round(t * STRAND_SEGS)), STRAND_SEGS)
            c = Vector((0, 0, 0))
            for s in pick:
                c += s["pts"][k]
            nodes.append(c / len(pick))
        names = []
        prev = None
        for li in range(HAIR_LINKS):
            bn = f"hair_{name}_{li+1}"
            b = eb.new(bn)
            b.head = nodes[li]
            b.tail = nodes[li + 1]
            if (b.tail - b.head).length < 0.5:
                b.tail = b.head + Vector((0, 0, -1.5))
            b.use_deform = True
            b.parent = eb["mixamorig:Head"] if prev is None else eb[prev]
            b.use_connect = False
            prev = bn
            names.append(bn)
        chain_names.append(names)
    bpy.ops.object.mode_set(mode='OBJECT')

    # ---- skin the ribbons: root holds to the head, the rest rides the chains
    vg = {"mixamorig:Head": hair.vertex_groups.new(name="mixamorig:Head")}
    for names in chain_names:
        for bn in names:
            vg[bn] = hair.vertex_groups.new(name=bn)

    centers = [0.34, 0.63, 0.90]
    width = 0.36
    for s in strands:
        for i in range(STRAND_SEGS + 1):
            t = i / STRAND_SEGS
            idx = [s["vbase"] + i * 2, s["vbase"] + i * 2 + 1]
            w_head = 1.0 - _smoothstep((t - 0.12) / 0.28)
            vg["mixamorig:Head"].add(idx, w_head, 'REPLACE')
            rest = 1.0 - w_head
            if rest <= 1e-4:
                continue
            tent = np.array([max(0.0, 1.0 - abs(t - c) / width) for c in centers])
            if tent.sum() <= 1e-6:
                tent = np.array([0.0, 0.0, 1.0])
            tent = tent / tent.sum()
            for ci, names in enumerate(chain_names):
                cw = s["cw"][ci]
                if cw < 0.02:
                    continue
                for li, bn in enumerate(names):
                    w = rest * cw * tent[li]
                    if w > 1e-4:
                        vg[bn].add(idx, w, 'REPLACE')

    md = hair.modifiers.new("Armature", 'ARMATURE')
    md.object = arm
    hair.parent = arm
    hair.matrix_parent_inverse = arm.matrix_world.inverted() @ mesh.matrix_world.copy()
    hair.matrix_world = mesh.matrix_world.copy()

    # ---- scalp cap so the skull never shows between strands
    scalp_set = set(sel)
    cap_v, cap_f, remap = [], [], {}
    for poly in mesh.data.polygons:
        vs = list(poly.vertices)
        if not all(v in scalp_set for v in vs):
            continue
        f = []
        for v in vs:
            if v not in remap:
                remap[v] = len(cap_v)
                cap_v.append(co[v] + no[v] * (HAIR_OFFSET * 0.55))
            f.append(remap[v])
        cap_f.append(tuple(f))
    if cap_f:
        cm = bpy.data.meshes.new("Hair_Cap_Mesh")
        cm.from_pydata([tuple(Ainv @ v) for v in cap_v], [], cap_f)
        cm.update()
        cap = bpy.data.objects.new("Hair_Cap", cm)
        sc.collection.objects.link(cap)
        g = cap.vertex_groups.new(name="mixamorig:Head")
        g.add(list(range(len(cap_v))), 1.0, 'REPLACE')
        cmd = cap.modifiers.new("Armature", 'ARMATURE')
        cmd.object = arm
        cap.parent = arm
        cap.matrix_parent_inverse = arm.matrix_world.inverted() @ mesh.matrix_world.copy()
        cap.matrix_world = mesh.matrix_world.copy()
        log(f"scalp cap: {len(cap_f)} faces")
    else:
        cap = None

    # ---- material
    mat = bpy.data.materials.new("Hair")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (300, 0)
    uvn = nt.nodes.new("ShaderNodeUVMap"); uvn.location = (-420, 0); uvn.uv_map = "UVMap"
    sep = nt.nodes.new("ShaderNodeSeparateXYZ"); sep.location = (-240, 0)
    nt.links.new(uvn.outputs["UV"], sep.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB"); ramp.location = (-60, 0)
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.020, 0.010, 0.006, 1)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.085, 0.042, 0.021, 1)
    nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.42
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.40
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.25
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    hm.materials.append(mat)
    if cap:
        cm.materials.append(mat)

    # smooth shading: Mesh has no shade_smooth() method, the flag lives on the
    # polygons, so the previous call was silently doing nothing and the ribbons
    # rendered faceted
    for o in (hair, cap):
        if o:
            o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
            o.data.update()

    flat = [bn for names in chain_names for bn in names]
    log(f"hair: {len(hm.vertices)} verts, {len(hm.polygons)} faces, bones {flat}")
    return hair, chain_names


# ================================================================ 8. bralette
# the garment model faces +X with +Z up; the rig's rest space is -Y forward, +Z up
BRA_ROT = Matrix(((0, 1, 0), (-1, 0, 0), (0, 0, 1)))
BRA_SKIN_OFFSET = 0.26           # inner surface sits this far off the skin
# Soft-tissue jiggle groups belong here too: after add_jiggle_bones the breast
# vertices are *dominated* by jig_breast, so leaving them out would hide the
# bust from both the landmark scan and the collision mesh, and the cups would
# conform to the ribcage behind it.
BRA_TORSO = {"mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1",
             "mixamorig:Spine2", "mixamorig:Neck",
             "mixamorig:LeftShoulder", "mixamorig:RightShoulder",
             "jig_breast.L", "jig_breast.R", "jig_belly"}


def _neighbour_sum(vals, e0, e1, n):
    """Sum of each vertex's neighbours, plus the neighbour count."""
    flat = vals.ndim == 1
    v = vals[:, None] if flat else vals
    acc = np.zeros_like(v)
    cnt = np.zeros((n, 1), np.float64)
    np.add.at(acc, e0, v[e1])
    np.add.at(acc, e1, v[e0])
    np.add.at(cnt, e0, 1.0)
    np.add.at(cnt, e1, 1.0)
    cnt = np.maximum(cnt, 1.0)
    out = acc / cnt
    return out[:, 0] if flat else out


def _laplacian(vals, e0, e1, n, iters, lam=0.5):
    v = vals.astype(np.float64).copy()
    for _ in range(iters):
        v = v + lam * (_neighbour_sum(v, e0, e1, n) - v)
    return v


def relax_weighted(gv, gob, w, iters=12, lam=0.55, label=""):
    """Laplacian smoothing scaled by a per-vertex weight.

    Used on the bodice/sleeve transition: two different mappings meet there and
    stretch the faces between them into thin blades, which read as spikes. The
    weight peaks in the middle of the band and falls to zero at both ends, so
    nothing outside the transition is softened.
    """
    n = len(gv)
    P = np.array([tuple(v) for v in gv], np.float64)
    ed = np.empty(len(gob.data.edges) * 2, np.int32)
    gob.data.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    e0, e1 = ed[:, 0], ed[:, 1]
    w = np.clip(np.asarray(w, np.float64), 0.0, 1.0)[:, None]
    for _ in range(iters):
        P = P + (lam * w) * (_neighbour_sum(P, e0, e1, n) - P)
    log(f"relax{label}: {int((w[:,0] > 0.05).sum())} verts in the transition band")
    return [Vector(v) for v in P]


def despike(gv, gob, thresh=5.0, rounds=6, label=""):
    """Pull back vertices that stand far off their neighbours.

    The regional warp leaves a few dozen verts flung out as needles, mostly
    around the sleeves. Relaxing only the outliers fixes them without softening
    the garment everywhere.
    """
    n = len(gv)
    P = np.array([tuple(v) for v in gv], np.float64)
    ed = np.empty(len(gob.data.edges) * 2, np.int32)
    gob.data.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    e0, e1 = ed[:, 0], ed[:, 1]
    med = float(np.median(np.linalg.norm(P[e0] - P[e1], axis=1)))
    total = 0
    for _ in range(rounds):
        nb = _neighbour_sum(P, e0, e1, n)
        dev = np.linalg.norm(P - nb, axis=1)
        bad = dev > thresh * med
        if not bad.any():
            break
        total = max(total, int(bad.sum()))
        P[bad] = nb[bad] * 0.75 + P[bad] * 0.25
    log(f"despike{label}: relaxed {total} verts (median edge {med:.3f})")
    return [Vector(v) for v in P]


def push_outside(gv, bvh, off, label=""):
    """Hard guarantee: no vertex sits inside the body or closer than `off`.

    The conform handles the overall shape; this is the backstop that stops skin
    showing through a garment. Cheap, local, and can't make things worse.
    """
    fixed = 0
    out = list(gv)
    off = np.broadcast_to(np.asarray(off, np.float64), (len(out),))
    for i, p in enumerate(out):
        hit = bvh.find_nearest(p)
        if hit[0] is None:
            continue
        loc, nrm = hit[0], hit[1]
        if (p - loc).dot(nrm) < off[i]:
            out[i] = loc + nrm * float(off[i])
            fixed += 1
    log(f"push out{label}: {fixed}/{len(out)} verts lifted clear")
    return out


def torso_landmarks(mesh, A, log_it=True):
    """Shoulder top and the inframammary fold, measured off the body."""
    gidx = {g.index: g.name for g in mesh.vertex_groups}
    body = [A @ v.co for v in mesh.data.vertices]
    dom = {}
    for v in mesh.data.vertices:
        if v.groups:
            dom[v.index] = gidx.get(max(v.groups, key=lambda g: g.weight).group, "")

    sh = [body[i].z for i, nm in dom.items()
          if nm in ("mixamorig:LeftShoulder", "mixamorig:RightShoulder")]
    shoulder_top = float(np.percentile(sh, 92)) if sh else 32.0

    ribs = [body[i] for i, nm in dom.items() if nm in BRA_TORSO]
    chest = [c for c in ribs if 20 <= c.z <= 32 and abs(c.x) < 12]
    apex_z = min(chest, key=lambda c: c.y).z if chest else 25.0

    # the underbust is where the front surface tucks furthest back below the bust
    best = None
    z = apex_z - 9.0
    while z < apex_z - 1.0:
        sl = [c for c in ribs if z <= c.z < z + 0.9 and abs(c.x) < 6.0]
        if len(sl) >= 5:
            miny = min(c.y for c in sl)
            if best is None or miny > best[1]:
                best = (z + 0.45, miny)
        z += 0.4
    underbust = best[0] if best else apex_z - 5.0
    if log_it:
        log(f"landmarks: shoulder top z={shoulder_top:.1f}, bust apex z={apex_z:.1f}, "
            f"underbust z={underbust:.1f}")
    return shoulder_top, apex_z, underbust


def conform_garment(gv, gob, bvh, off, nmat, mask=None):
    """Shrink the garment onto the body without flattening its detail.

    Each vertex slides along the body normal by however much the *smoothed*
    garment surface is away from the target offset. Because neighbours get
    nearly the same correction, buckles, laces and the shell's own thickness
    survive; because the correction follows a smoothed distance field, the
    back panel bends to the spine and the straps drop onto the shoulders.

    `off` may be a single number or one value per vertex - a shirt wants more
    standoff at the hem than over the shoulders, or it reads as body paint.
    """
    n = len(gv)
    off = np.broadcast_to(np.asarray(off, np.float64), (n,))
    P = np.array([tuple(v) for v in gv], np.float64)
    ed = np.empty(len(gob.data.edges) * 2, np.int32)
    gob.data.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    if mask is not None:
        # keep the solve inside the masked region: a dress's sleeves and skirt
        # stand far off the body, and letting those distances diffuse into the
        # bodice drives it straight through the skin
        mk = np.asarray(mask, np.float64) > 0.35
        ed = ed[mk[ed[:, 0]] & mk[ed[:, 1]]]
    e0, e1 = ed[:, 0], ed[:, 1]

    # vertex normals come out in the mesh's own local space; the garment is
    # being measured in rest space, and that transform includes an axis flip
    gn = np.empty(n * 3, np.float32)
    gob.data.vertex_normals.foreach_get("vector", gn)
    gn = np.array([tuple((nmat @ Vector(v)).normalized())
                   for v in gn.reshape(n, 3)], np.float64)

    bp = np.zeros((n, 3))
    bn = np.zeros((n, 3))
    d = np.zeros(n)
    miss = 0
    for i in range(n):
        hit = bvh.find_nearest(Vector(P[i]))
        if hit[0] is None:
            bp[i], bn[i], d[i] = P[i], (0.0, 0.0, 1.0), off[i]
            miss += 1
            continue
        loc, nv = hit[0], hit[1]
        bp[i] = tuple(loc)
        bn[i] = tuple(nv)
        d[i] = (Vector(P[i]) - loc).dot(nv)

    # a smoothed normal field, so neighbouring verts move together
    bn = _laplacian(bn, e0, e1, n, iters=6, lam=0.5)
    bn /= np.maximum(np.linalg.norm(bn, axis=1, keepdims=True), 1e-9)

    # Solve the base distance from the INNER shell only (verts whose normal
    # faces the body), so the garment's thickness ends up outside the skin
    # rather than straddling it.
    inner = (gn * bn).sum(1) < 0.0
    if mask is not None:
        inner = inner & (np.asarray(mask, np.float64) > 0.35)
    if inner.sum() < n * 0.02:
        inner = np.ones(n, bool)
    val = d.copy()
    for _ in range(60):
        val = np.where(inner, d, _neighbour_sum(val, e0, e1, n))
    d_base = _laplacian(val, e0, e1, n, iters=12, lam=0.5)

    shift = off - d_base
    if mask is not None:
        # only conform the masked region (a dress bodice, say) - the skirt and
        # sleeves must stay free of the body
        shift = shift * np.asarray(mask, np.float64)
    out = P + bn * shift[:, None]

    # safety: nothing may end up under the skin
    fixed = 0
    for i in range(n):
        if mask is not None and mask[i] <= 0.01:
            continue
        hit = bvh.find_nearest(Vector(out[i]))
        if hit[0] is None:
            continue
        loc, nv = hit[0], hit[1]
        sd = (Vector(out[i]) - loc).dot(nv)
        if sd < off[i] * 0.45:
            out[i] = np.array(tuple(loc + nv * (off[i] * 0.45)))
            fixed += 1
    log(f"conform: {int(inner.sum())}/{n} inner verts, shift median "
        f"{np.median(shift):+.2f} range {shift.min():+.2f}..{shift.max():+.2f}, "
        f"{fixed} pushed clear, {miss} unmatched")
    return [Vector(v) for v in out]


def build_bralette(rig, mesh, sc, fbx_path):
    from mathutils.bvhtree import BVHTree

    if not os.path.exists(fbx_path):
        log("!! bralette fbx not found:", fbx_path)
        return None

    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=fbx_path)
    new = [o for o in bpy.data.objects if o not in before]
    gob = next((o for o in new if o.type == 'MESH'), None)
    if gob is None:
        log("!! no mesh in bralette fbx")
        return None
    for o in new:
        if o is not gob:
            bpy.data.objects.remove(o, do_unlink=True)

    arm = rig.arm
    A = arm.matrix_world.inverted() @ mesh.matrix_world
    Ainv = A.inverted()

    # --- garment geometry into rest space, oriented and scaled onto the chest
    gv = [BRA_ROT @ (gob.matrix_world @ v.co) for v in gob.data.vertices]
    gmn = Vector((min(v[i] for v in gv) for i in range(3)))
    gmx = Vector((max(v[i] for v in gv) for i in range(3)))
    gsize = gmx - gmn
    gctr = (gmn + gmx) * 0.5

    # measure the ribcage only - anything weighted to an arm would drag the
    # bounding box out past the shoulders and stretch the garment sideways
    gidx = {g.index: g.name for g in mesh.vertex_groups}
    body = [A @ v.co for v in mesh.data.vertices]
    shoulder_top, apex_z, underbust = torso_landmarks(mesh, A)
    zlo, zhi = underbust, shoulder_top + 0.3

    torso = []
    for v in mesh.data.vertices:
        if not v.groups:
            continue
        dom = max(v.groups, key=lambda g: g.weight)
        if gidx.get(dom.group) not in BRA_TORSO:
            continue
        c = body[v.index]
        if zlo - 1 <= c.z <= zhi + 1:
            torso.append(c)
    tmn = Vector((min(c[i] for c in torso) for i in range(3)))
    tmx = Vector((max(c[i] for c in torso) for i in range(3)))
    tctr = (tmn + tmx) * 0.5
    log(f"ribcage band {tuple(round(v,1) for v in tmn)} .. {tuple(round(v,1) for v in tmx)} "
        f"({len(torso)} verts)")

    # Anchor the garment vertically between the underbust and the shoulder, so
    # the strap loops land ON the shoulders instead of hanging over them. Width
    # and depth follow the ribcage; anisotropy is clamped so nothing looks
    # squashed. The conform below takes care of the rest of the fit.
    sx = (tmx.x - tmn.x) * 1.04 / gsize.x
    sy = (tmx.y - tmn.y) * 1.06 / gsize.y
    sz = (zhi - zlo) / gsize.z
    # bound the actual max/min ratio - clamping each axis about the mean still
    # lets the spread reach lim squared
    lim = 1.28
    s = [sx, sy, sz]
    if max(s) / min(s) > lim:
        g = math.sqrt(min(s) * max(s))
        r = math.sqrt(lim)
        s = [min(max(v, g / r), g * r) for v in s]
    sx, sy, sz = s
    centre = Vector((tctr.x, tctr.y, zhi - gsize.z * sz * 0.5))
    log(f"bralette scale x{sx:.2f} y{sy:.2f} z{sz:.2f} "
        f"(anisotropy {max(sx,sy,sz)/min(sx,sy,sz):.2f}), "
        f"spans z {centre.z - gsize.z*sz*0.5:.1f}..{centre.z + gsize.z*sz*0.5:.1f}")

    gv = [Vector((centre.x + (v.x - gctr.x) * sx,
                  centre.y + (v.y - gctr.y) * sy,
                  centre.z + (v.z - gctr.z) * sz)) for v in gv]

    # --- conform to the torso only: with the rig in its T-pose rest the arms
    # stick straight out, and a whole-body nearest-surface would snap the straps
    # onto the deltoid instead of the shoulder
    mesh.data.calc_loop_triangles()
    keep = set()
    for i, nm in ((v.index, gidx.get(max(v.groups, key=lambda g: g.weight).group))
                  for v in mesh.data.vertices if v.groups):
        if nm in BRA_TORSO:
            keep.add(i)
    # two of three vertices, not all three: requiring all three punches holes
    # along the torso/arm seam that the nearest-point query then falls into
    tris = [tuple(t.vertices) for t in mesh.data.loop_triangles
            if sum(1 for x in t.vertices if x in keep) >= 2]
    log(f"torso collision mesh: {len(tris)} of {len(mesh.data.loop_triangles)} triangles")
    bvh = BVHTree.FromPolygons([tuple(c) for c in body], tris, all_triangles=True)

    gob.data.vertices.foreach_set("co", [c for v in gv for c in (Ainv @ v)])
    gob.data.update()
    gv = conform_garment(gv, gob, bvh, BRA_SKIN_OFFSET,
                         A.to_3x3().inverted().transposed())

    gob.data.vertices.foreach_set("co", [c for v in gv for c in (Ainv @ v)])
    gob.data.update()
    gob.matrix_world = mesh.matrix_world.copy()
    gob.name = "Bralette"
    gob.data.name = "Bralette_Mesh"
    if gob.name not in sc.collection.objects:
        for c in list(gob.users_collection):
            c.objects.unlink(gob)
        sc.collection.objects.link(gob)

    # --- inherit the body's skinning, jiggle groups included, so it moves with
    #     the chest instead of floating rigidly on the spine
    # data_transfer samples the EVALUATED source. The body is still carrying the
    # old mixamo pose at this point, so with the armature live the garment (which
    # is in undeformed rest coordinates) matches against a posed body and every
    # vertex ends up weighted to whatever is nearest - the feet, as it happens.
    # Mute the deformer so both meshes are in the same rest space.
    armmods = [(m, m.show_viewport) for m in mesh.modifiers if m.type == 'ARMATURE']
    for m, _ in armmods:
        m.show_viewport = False
    bpy.context.view_layer.update()

    bpy.ops.object.select_all(action='DESELECT')
    mesh.select_set(True)
    gob.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    bpy.ops.object.data_transfer(
        data_type='VGROUP_WEIGHTS', use_create=True,
        vert_mapping='POLYINTERP_NEAREST', layers_select_src='ALL',
        layers_select_dst='NAME', mix_mode='REPLACE')
    bpy.ops.object.select_all(action='DESELECT')

    for m, vis in armmods:
        m.show_viewport = vis
    bpy.context.view_layer.update()
    from collections import Counter
    pre = Counter()
    nw = 0
    for v in gob.data.vertices:
        if not v.groups:
            nw += 1
        for g in v.groups:
            if g.weight > 0.01:
                pre[gob.vertex_groups[g.group].name] += 1
    log(f"bralette: {len(gob.vertex_groups)} groups transferred, "
        f"{nw} verts unweighted, top: {pre.most_common(6)}")

    # Nearest-surface transfer hands strap vertices the weights of whatever body
    # polygon happens to be closest - which near the shoulder is the upper arm.
    # Those verts then fly overhead with the arm swing. A bralette hangs off the
    # ribcage, so keep only torso influences and renormalise.
    allowed = set(BRA_TORSO)
    names = {g.index: g.name for g in gob.vertex_groups}
    fallback = gob.vertex_groups.get("mixamorig:Spine2")
    stripped, orphans = 0, 0
    for v in gob.data.vertices:
        keep = [g for g in v.groups if names.get(g.group) in allowed]
        drop = [g for g in v.groups if names.get(g.group) not in allowed]
        if drop:
            stripped += 1
        tot = sum(g.weight for g in keep)
        if tot <= 1e-5:
            orphans += 1
            for g in v.groups:
                g.weight = 0.0
            if fallback:
                fallback.add([v.index], 1.0, 'REPLACE')
            continue
        for g in drop:
            g.weight = 0.0
        for g in keep:
            g.weight = g.weight / tot
    log(f"bralette: torso-only weights ({stripped} verts trimmed, {orphans} re-pinned)")

    md = gob.modifiers.new("Armature", 'ARMATURE')
    md.object = arm
    gob.parent = arm
    gob.matrix_parent_inverse = arm.matrix_world.inverted() @ mesh.matrix_world.copy()
    gob.matrix_world = mesh.matrix_world.copy()

    for m in gob.data.materials:
        if m and m.node_tree:
            for n in m.node_tree.nodes:
                if n.type == 'TEX_IMAGE' and n.image:
                    n.image.pack()
            m.use_backface_culling = False
    log(f"bralette bound: {len(gob.data.vertices)} verts")
    return gob


# =================================================================== 9. dress
DRESS_FBX = (r"C:\Users\Larle\Desktop\Game Assets\gothic embroidered dress 3d model"
             r"\gothic+embroidered+dress+3d+model.fbx")
DRESS_HEM_Z = -30.0        # rest-space height of the hem (mid-calf)
DRESS_HEM_HW = 28.0        # hem half-width, i.e. how much the skirt flares
DRESS_LOOSE = 1.16         # bodice ease over the body's own cross-section
DRESS_SUBDIV = 2           # Catmull-Clark levels before fitting
DRESS_SKIN_OFFSET = 0.50   # bodice standoff
DRESS_SLEEVE_END = 30.0    # |x| the cuff reaches (past the wrist, over the hand)
DRESS_SLEEVE_LOOSE = 1.45  # sleeve radius vs the arm it covers
DRESS_BELL = 0.85          # how much the sleeve widens from seam to cuff
DRESS_SLEEVE_MAXR = 13.0   # hard cap on sleeve radius, rest-space units
SKIRT_COLS = 10            # spring chains around the skirt
SKIRT_LINKS = 3
# cloth is heavier and slower than hair; the hem swings most
SKIRT_LEG_FOLLOW = 0.72    # how much the lower skirt is carried by the thigh
SKIRT_GLUTE_FOLLOW = 0.75  # how much the back panel rides the seat
DRESS_SLEEVE_CLEAR = 1.45  # sleeve radius vs the arm radius it must contain
DRESS_SHOULDER_EASE = 0.40 # extra bodice ease over the deltoid
SKIRT_SPRING = [(2.6, 0.38, 0.45), (2.1, 0.32, 0.75), (1.7, 0.27, 1.05)]


def boundary_loops(me, pts):
    """Open edge loops, largest first - the hem, neck and two cuffs."""
    from collections import defaultdict
    cnt = defaultdict(int)
    for p in me.polygons:
        vs = list(p.vertices)
        for i in range(len(vs)):
            a, b = vs[i], vs[(i + 1) % len(vs)]
            cnt[(min(a, b), max(a, b))] += 1
    border = [e for e, c in cnt.items() if c == 1]
    adj = defaultdict(list)
    for a, b in border:
        adj[a].append(b)
        adj[b].append(a)
    seen, loops = set(), []
    for s in list(adj):
        if s in seen:
            continue
        comp, stack = [s], [s]
        seen.add(s)
        while stack:
            n = stack.pop()
            for m in adj[n]:
                if m not in seen:
                    seen.add(m)
                    comp.append(m)
                    stack.append(m)
        loops.append(comp)
    out = []
    for comp in loops:
        P = np.array([tuple(pts[v]) for v in comp])
        out.append({"verts": comp, "n": len(comp), "c": P.mean(0),
                    "zmin": P[:, 2].min(), "zmax": P[:, 2].max(),
                    "absx": np.abs(P[:, 0]).max()})
    out.sort(key=lambda d: -d["n"])
    return out


def body_waist(mesh, A):
    """Narrowest torso cross-section between hips and underbust."""
    gidx = {g.index: g.name for g in mesh.vertex_groups}
    body = [A @ v.co for v in mesh.data.vertices]
    ribs = []
    for v in mesh.data.vertices:
        if not v.groups:
            continue
        if gidx.get(max(v.groups, key=lambda g: g.weight).group) in BRA_TORSO:
            ribs.append(body[v.index])
    best = None
    z = 12.0
    while z < 22.0:
        sl = [c for c in ribs if z <= c.z < z + 1.2]
        if len(sl) >= 6:
            hw = float(np.percentile([abs(c.x) for c in sl], 90))
            if best is None or hw < best[1]:
                best = (z + 0.6, hw)
        z += 0.5
    return best if best else (16.5, 6.5)


def build_dress(rig, mesh, sc, fbx_path):
    from mathutils.bvhtree import BVHTree
    if not os.path.exists(fbx_path):
        log("!! dress fbx not found:", fbx_path)
        return None, []

    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=fbx_path)
    new = [o for o in bpy.data.objects if o not in before]
    gob = next((o for o in new if o.type == 'MESH'), None)
    if gob is None:
        return None, []
    for o in new:
        if o is not gob:
            bpy.data.objects.remove(o, do_unlink=True)

    arm = rig.arm
    A = arm.matrix_world.inverted() @ mesh.matrix_world
    Ainv = A.inverted()

    gv = [BRA_ROT @ (gob.matrix_world @ v.co) for v in gob.data.vertices]
    loops = boundary_loops(gob.data, gv)
    hem_l = min(loops[:6], key=lambda d: d["c"][2])
    neck_l = max(loops[:6], key=lambda d: d["c"][2])
    cuffs = sorted([d for d in loops[:6] if d is not hem_l and d is not neck_l],
                   key=lambda d: -abs(d["c"][0]))[:2]
    hem_d, hem_hw_d = float(hem_l["c"][2]), float(hem_l["absx"])
    neck_d = float(neck_l["c"][2])
    cuff_d = float(max(c["absx"] for c in cuffs))
    cuff_cz = float(np.mean([c["c"][2] for c in cuffs]))
    cuff_cy = float(np.mean([c["c"][1] for c in cuffs]))
    log(f"dress loops: hem z={hem_d:.3f} hw={hem_hw_d:.3f}, neck z={neck_d:.3f}, "
        f"cuff |x|={cuff_d:.3f} at z={cuff_cz:.3f} y={cuff_cy:.3f}")

    Pd = np.array([tuple(v) for v in gv])
    xd, yd, zd = Pd[:, 0], Pd[:, 1], Pd[:, 2]

    # Waist = where the skirt starts flaring, so search BELOW the sleeves and
    # use the full cross-section. Searching the whole height instead finds the
    # corseted bodice, which is narrower still and sits far too high.
    cuff_bottom = float(min(c["zmin"] for c in cuffs))
    best = None
    step = (neck_d - hem_d) / 40.0
    z = hem_d + step
    while z < cuff_bottom:
        m = (zd >= z) & (zd < z + step * 2)
        if m.sum() >= 6:
            hw = float(np.percentile(np.abs(xd[m]), 90))
            if best is None or hw < best[1]:
                best = (z + step, hw)
        z += step
    waist_d, waist_hw_d = best if best else (0.0, 0.23)

    # where the sleeve leaves the bodice
    sleeve_start_d = max(waist_hw_d * 1.15, cuff_d * 0.40)
    shoulder_d = neck_d - 0.10 * (neck_d - hem_d)
    m = (zd > shoulder_d - 0.02) & (np.abs(xd) < sleeve_start_d)
    shoulder_hw_d = float(np.percentile(np.abs(xd[m]), 90)) if m.sum() > 4 else waist_hw_d
    log(f"dress: waist z={waist_d:.3f} hw={waist_hw_d:.3f}, "
        f"shoulder z={shoulder_d:.3f} hw={shoulder_hw_d:.3f}, "
        f"sleeve starts |x|>{sleeve_start_d:.3f}")

    # ---- body landmarks
    shoulder_top, apex_z, underbust = torso_landmarks(mesh, A, log_it=False)
    waist_b, waist_hw_b = body_waist(mesh, A)
    neck_b = shoulder_top - 1.0
    shoulder_b = shoulder_top - 1.5
    B = arm.data.bones
    arm_head = B["mixamorig:LeftArm"].head_local
    hand_head = B["mixamorig:LeftHand"].head_local
    arm_x0, arm_x1 = abs(arm_head.x), DRESS_SLEEVE_END
    # upper-arm radius, for how wide the sleeve should be where it starts
    gidx = {g.index: g.name for g in mesh.vertex_groups}
    body = [A @ v.co for v in mesh.data.vertices]
    ar = []
    for v in mesh.data.vertices:
        if not v.groups:
            continue
        if gidx.get(max(v.groups, key=lambda g: g.weight).group) == "mixamorig:LeftArm":
            c = body[v.index]
            ar.append(math.hypot(c.y - arm_head.y, c.z - arm_head.z))
    arm_r = float(np.percentile(ar, 80)) if ar else 4.5
    log(f"body: waist z={waist_b:.1f} hw={waist_hw_b:.1f}, shoulder z={shoulder_b:.1f}, "
        f"arm x {arm_x0:.1f}->{arm_x1:.1f}, upper-arm radius {arm_r:.1f}")

    # ---- soft region weights. Hard regions tear the mesh: two neighbouring
    # verts either side of a boundary get completely different mappings and the
    # seam rips open. Everything below is evaluated for every vertex and blended.
    a0, a1 = sleeve_start_d * 0.80, sleeve_start_d * 1.35
    w_arm = np.clip((np.abs(xd) - a0) / max(a1 - a0, 1e-6), 0.0, 1.0)
    w_arm = w_arm * w_arm * (3 - 2 * w_arm)
    # ...but only up where the sleeves actually are. The flared skirt reaches
    # |x| 0.345, wider than the sleeve threshold, so without a height gate its
    # outer verts get mapped onto the arms and the skirt rips into flat panels.
    zg0 = waist_d + 0.30 * (neck_d - waist_d)
    zg1 = waist_d + 0.50 * (neck_d - waist_d)
    gz = np.clip((zd - zg0) / max(zg1 - zg0, 1e-6), 0.0, 1.0)
    w_arm = w_arm * (gz * gz * (3 - 2 * gz))
    band = 0.06 * (neck_d - hem_d)
    w_skirt = np.clip((waist_d + band - zd) / (2 * band), 0.0, 1.0)
    w_skirt = w_skirt * w_skirt * (3 - 2 * w_skirt) * (1.0 - w_arm)
    is_sleeve = w_arm > 0.5
    is_skirt = w_skirt > 0.5
    is_bodice = ~is_sleeve & ~is_skirt
    log(f"dress regions: bodice {int(is_bodice.sum())}, sleeve {int(is_sleeve.sum())}, "
        f"skirt {int(is_skirt.sum())}")

    # ---- cross-section profiles, so the bodice follows the body's actual
    # silhouette (bust included) instead of one scale per landmark
    def profile(pts, zs, lo, hi, nbin=26, core=None):
        """Half-width plus the separate front and back extents at each height.

        A single depth scale about a centre cannot fit both: this bodice is
        shallow at the back and deep at the bust, so one scale puts the back
        panel inside the ribcage."""
        zc = np.linspace(lo, hi, nbin)
        hw = np.zeros(nbin)
        yf = np.zeros(nbin)
        yb = np.zeros(nbin)
        step = (hi - lo) / (nbin - 1) * 1.6
        for i, z in enumerate(zc):
            m = np.abs(zs - z) < step
            if core is not None:
                m = m & core
            if m.sum() < 4:
                hw[i] = yf[i] = yb[i] = np.nan
                continue
            hw[i] = np.percentile(np.abs(pts[m, 0]), 92)
            yf[i] = np.percentile(pts[m, 1], 4)      # front (-y)
            yb[i] = np.percentile(pts[m, 1], 96)     # back  (+y)
        for arr in (hw, yf, yb):
            ok = ~np.isnan(arr)
            arr[~ok] = np.interp(zc[~ok], zc[ok], arr[ok]) if ok.sum() > 1 else 0.0
        return zc, hw, yf, yb

    Pb = np.array([tuple(c) for c in body])
    torso_m = np.zeros(len(Pb), bool)
    for v in mesh.data.vertices:
        if v.groups and gidx.get(max(v.groups, key=lambda g: g.weight).group) in BRA_TORSO:
            torso_m[v.index] = True
    bz, bhw, byf, byb = profile(Pb, Pb[:, 2], waist_b - 2.0, neck_b, core=torso_m)
    core_d = np.abs(xd) < sleeve_start_d
    dz, dhw, dyf, dyb = profile(Pd, zd, waist_d, neck_d, core=core_d)

    # ---- vertical map through the landmarks
    zs_d = [hem_d, waist_d, neck_d]
    zs_b = [DRESS_HEM_Z, waist_b, neck_b]
    z_new = np.interp(zd, zs_d, zs_b)

    # body-following mapping (bodice): x scales, y maps front->front back->back
    # Extra ease towards the shoulders: the model's armhole is an open boundary,
    # so a tight bodice there leaves the deltoid showing between the bodice edge
    # and the sleeve cap.
    sh_ease = 1.0 + DRESS_SHOULDER_EASE * _smooth01(
        (z_new - (waist_b + 0.55 * (neck_b - waist_b))) / (0.45 * (neck_b - waist_b)))
    sxb = (DRESS_LOOSE * sh_ease * np.interp(z_new, bz, bhw)
           / np.maximum(np.interp(zd, dz, dhw), 1e-6))
    bf = np.interp(z_new, bz, byf)
    bb = np.interp(z_new, bz, byb)
    bc = 0.5 * (bf + bb)
    bf = bc + (bf - bc) * DRESS_LOOSE
    bb = bc + (bb - bc) * DRESS_LOOSE
    df = np.interp(zd, dz, dyf)
    db = np.interp(zd, dz, dyb)
    ty = np.clip((yd - df) / np.maximum(db - df, 1e-6), -0.35, 1.35)
    # Clamp the bodice to the body's real half-width. sxb comes from the bodice
    # CORE width, so applying it to verts out at the armhole extrapolates them
    # to |x| ~20 while the sleeve cap sits at ~7 - which is exactly the gap over
    # the shoulder, and the stretched slivers either side of it.
    body_hw = np.interp(z_new, bz, bhw) * DRESS_LOOSE * sh_ease * 1.18
    pos_body = np.empty_like(Pd)
    pos_body[:, 0] = np.sign(xd) * np.minimum(np.abs(xd * sxb), body_hw)
    pos_body[:, 1] = bf + ty * (bb - bf)
    pos_body[:, 2] = z_new

    # skirt mapping: a cone hung off the waist, continuous with the bodice there
    k_waist = DRESS_LOOSE * float(np.interp(waist_b, bz, bhw)) / max(waist_hw_d, 1e-6)
    k_hem = DRESS_HEM_HW / max(hem_hw_d, 1e-6)
    u = np.clip((waist_d - zd) / max(waist_d - hem_d, 1e-6), 0.0, 1.0)
    k_sk = k_waist + (k_hem - k_waist) * u
    yc_waist = 0.5 * (float(np.interp(waist_b, bz, byf)) + float(np.interp(waist_b, bz, byb)))
    yc_dwaist = 0.5 * (float(np.interp(waist_d, dz, dyf)) + float(np.interp(waist_d, dz, dyb)))
    pos_skirt = np.empty_like(Pd)
    pos_skirt[:, 0] = xd * k_sk
    pos_skirt[:, 1] = yc_waist + (yd - yc_dwaist) * k_sk
    pos_skirt[:, 2] = z_new

    # Sleeve mapping, built as a CONTINUATION of the bodice seam rather than an
    # independent arm-space map. Starting the sleeve at the arm joint instead
    # leaves a gap at the shoulder, because the two mappings put the same seam
    # ring in two different places.
    t = np.clip((np.abs(xd) - sleeve_start_d) / max(cuff_d - sleeve_start_d, 1e-6), 0.0, 1.0)
    sgn = np.where(xd >= 0, 1.0, -1.0)
    seam = (np.abs(xd) > sleeve_start_d * 0.92) & (np.abs(xd) < sleeve_start_d * 1.12) \
        & (zd > waist_d)
    if seam.sum() > 6:
        y_s, z_s = float(yd[seam].mean()), float(zd[seam].mean())
    else:
        y_s, z_s = cuff_cy, float(np.interp(shoulder_d, dz, dyf))
    # the dress sleeve's own axis, from the seam centre out to the cuff centre
    y_ax_d = y_s + (cuff_cy - y_s) * t
    z_ax_d = z_s + (cuff_cz - z_s) * t
    # The seam sits where the bodice edge actually is on the body - the shoulder
    # half-width. Scaling the dress's own seam radius by the bodice scale
    # overshoots badly (the bodice narrows at the top, so its scale is large)
    # and launches the sleeve off into space.
    seam_x = float(DRESS_LOOSE * np.interp(shoulder_b, bz, bhw)) * 0.86
    # The sleeve has to track the REAL arm axis or the arm simply walks out
    # through the side of it. Start at the bodice's own centre so the seam does
    # not step (the shoulder joint sits ~3 units behind it), then converge onto
    # the arm by about a third of the way down.
    yc_sh = 0.5 * (float(np.interp(shoulder_b, bz, byf))
                   + float(np.interp(shoulder_b, bz, byb)))
    fore_head = B["mixamorig:LeftForeArm"].head_local
    ax_x = np.array([abs(arm_head.x), abs(fore_head.x), abs(hand_head.x), arm_x1 + 4.0])
    ax_y = np.array([arm_head.y, fore_head.y, hand_head.y,
                     hand_head.y + (hand_head.y - fore_head.y) * 0.4])
    ax_z = np.array([arm_head.z, fore_head.z, hand_head.z,
                     hand_head.z + (hand_head.z - fore_head.z) * 0.4])
    def sleeve_axis(Xv):
        tt = np.clip((Xv - seam_x) / max(arm_x1 - seam_x, 1e-6), 0.0, 1.0)
        cv = np.clip(tt / 0.20, 0.0, 1.0)
        cv = cv * cv * (3 - 2 * cv)
        return (yc_sh * (1 - cv) + np.interp(Xv, ax_x, ax_y) * cv,
                shoulder_b * (1 - cv) + np.interp(Xv, ax_x, ax_z) * cv)

    X = seam_x + (arm_x1 - seam_x) * t
    y_ax_b, z_ax_b = sleeve_axis(X)

    # arm radius along its length, so the sleeve can be forced to contain it
    ARMG = {"mixamorig:LeftArm", "mixamorig:RightArm", "mixamorig:LeftForeArm",
            "mixamorig:RightForeArm", "mixamorig:LeftHand", "mixamorig:RightHand"}
    # Radius the sleeve must clear, measured about the axis the sleeve ACTUALLY
    # uses (which blends off the arm near the shoulder). Measuring against the
    # true arm axis instead leaves the whole upper arm outside the sleeve.
    apx, apy, apz = [], [], []
    for v in mesh.data.vertices:
        if not v.groups:
            continue
        if gidx.get(max(v.groups, key=lambda g: g.weight).group) not in ARMG:
            continue
        c = body[v.index]
        if abs(c.x) < seam_x - 1.0:
            continue
        apx.append(abs(c.x)); apy.append(c.y); apz.append(c.z)
    apx, apy, apz = np.array(apx), np.array(apy), np.array(apz)
    prof_x = np.linspace(seam_x, arm_x1, 14)
    pay, paz = sleeve_axis(prof_x)
    prof_r = np.full(len(prof_x), arm_r * 1.5)
    for i, px in enumerate(prof_x):
        m = np.abs(apx - px) < 2.6
        if m.sum() > 4:
            prof_r[i] = float(np.percentile(
                np.hypot(apy[m] - pay[i], apz[m] - paz[i]), 99))
    log("sleeve clearance profile: " + " ".join(f"{r:.1f}" for r in prof_r))
    # measured sleeve radii: at the seam it should hug the shoulder, at the cuff
    # it should be a bell a few times the wrist
    if seam.sum() > 6:
        r_seam_d = float(np.mean(np.hypot(yd[seam] - y_s, zd[seam] - z_s)))
    else:
        r_seam_d = 0.06
    # Flare is expressed relative to the seam, not measured off the cuff loop:
    # that loop is a long angled opening, so its y-z radius badly under-reads
    # the bell and scaling by it detonates the sleeve.
    k_seam = (arm_r * 1.55) / max(r_seam_d, 1e-6)
    k_sl = k_seam * (1.0 + DRESS_BELL * t)
    log(f"sleeve: dress seam radius {r_seam_d:.3f}, scale {k_seam:.1f} "
        f"-> {k_seam * (1 + DRESS_BELL):.1f}")
    ry, rz = yd - y_ax_d, zd - z_ax_d
    rr = np.maximum(np.hypot(ry, rz), 1e-6)
    # Target radius: the dress's own shape, but never tighter than the arm it
    # has to cover, and never wider than the cap (stray verts fly out as needles).
    want = rr * k_sl
    floor_r = np.interp(X, prof_x, prof_r) * DRESS_SLEEVE_CLEAR
    want = np.clip(np.maximum(want, floor_r), 0.0, DRESS_SLEEVE_MAXR)
    k_eff = want / rr
    pos_arm = np.empty_like(Pd)
    pos_arm[:, 0] = sgn * X
    pos_arm[:, 1] = y_ax_b + ry * k_eff
    pos_arm[:, 2] = z_ax_b + rz * k_eff

    out = (pos_body * (1 - w_skirt)[:, None] + pos_skirt * w_skirt[:, None])
    out = out * (1 - w_arm)[:, None] + pos_arm * w_arm[:, None]
    log(f"scales: bodice x{np.median(sxb):.1f}, "
        f"waist {k_waist:.1f} -> hem {k_hem:.1f}, "
        f"sleeve seam x {seam_x:.1f}")

    gv = [Vector(v) for v in out]
    gob.data.vertices.foreach_set("co", [c for v in gv for c in (Ainv @ v)])
    gob.data.update()
    gob.name = "Dress"
    gob.data.name = "Dress_Mesh"
    for c in list(gob.users_collection):
        c.objects.unlink(gob)
    sc.collection.objects.link(gob)
    gob.matrix_world = mesh.matrix_world.copy()

    # ---- subdivide before fitting. At 2475 verts the bodice triangles are
    # bigger than the shoulder blades, so the body pokes through the middle of
    # a face even when all three corners are clear of it - pushing vertices out
    # cannot fix that. Finer geometry also drapes better.
    if DRESS_SUBDIV:
        bpy.ops.object.select_all(action='DESELECT')
        gob.select_set(True)
        bpy.context.view_layer.objects.active = gob
        sub = gob.modifiers.new("Subsurf", 'SUBSURF')
        sub.subdivision_type = 'CATMULL_CLARK'
        sub.levels = sub.render_levels = DRESS_SUBDIV
        bpy.ops.object.modifier_apply(modifier=sub.name)
        bpy.ops.object.select_all(action='DESELECT')
        gv = [A @ v.co for v in gob.data.vertices]
        log(f"dress subdivided x{DRESS_SUBDIV}: {len(gv)} verts, "
            f"{len(gob.data.polygons)} faces")

        # masks have to be rebuilt for the new vertices - do it in body space
        Pn = np.array([tuple(v) for v in gv])
        zb_n, xb_n = Pn[:, 2], np.abs(Pn[:, 0])
        band_b = 0.07 * (neck_b - DRESS_HEM_Z)
        w_skirt = np.clip((waist_b + band_b - zb_n) / (2 * band_b), 0.0, 1.0)
        w_skirt = w_skirt * w_skirt * (3 - 2 * w_skirt)
        sx0 = float(np.interp(shoulder_b, bz, bhw)) * DRESS_LOOSE
        wa = np.clip((xb_n - sx0 * 0.95) / max(sx0 * 0.6, 1e-6), 0.0, 1.0)
        wa = wa * wa * (3 - 2 * wa)
        gzb = np.clip((zb_n - (waist_b + 0.25 * (neck_b - waist_b)))
                      / max(0.25 * (neck_b - waist_b), 1e-6), 0.0, 1.0)
        w_arm = wa * (gzb * gzb * (3 - 2 * gzb))
        w_skirt = w_skirt * (1.0 - w_arm)
        is_sleeve = w_arm > 0.5
        is_skirt = w_skirt > 0.5
        is_bodice = ~is_sleeve & ~is_skirt
        log(f"post-subdiv regions: bodice {int(is_bodice.sum())}, "
            f"sleeve {int(is_sleeve.sum())}, skirt {int(is_skirt.sum())}")

        gv = relax_weighted(gv, gob, 4.0 * w_arm * (1.0 - w_arm),
                            label=" (shoulder seam)")
        gob.data.vertices.foreach_set("co", [c for v in gv for c in (Ainv @ v)])
        gob.data.update()

    # ---- conform the bodice only; sleeves and skirt must hang free
    mesh.data.calc_loop_triangles()
    keep = set()
    for v in mesh.data.vertices:
        if v.groups and gidx.get(max(v.groups, key=lambda g: g.weight).group) in BRA_TORSO:
            keep.add(v.index)
    tris = [tuple(t.vertices) for t in mesh.data.loop_triangles
            if sum(1 for x in t.vertices if x in keep) >= 2]
    bvh = BVHTree.FromPolygons([tuple(c) for c in body], tris, all_triangles=True)
    bodice_mask = np.clip(1.0 - w_arm - w_skirt, 0.0, 1.0)
    gv = conform_garment(gv, gob, bvh, DRESS_SKIN_OFFSET,
                         A.to_3x3().inverted().transposed(), mask=bodice_mask)
    # backstop against the WHOLE body, so sleeves clear the arms and nothing
    # anywhere ends up under the skin
    full_bvh = BVHTree.FromPolygons(
        [tuple(c) for c in body],
        [tuple(t.vertices) for t in mesh.data.loop_triangles], all_triangles=True)
    gv = push_outside(gv, full_bvh, DRESS_SKIN_OFFSET * 0.7, " (dress)")
    gv = despike(gv, gob, label=" (dress)")
    gv = push_outside(gv, full_bvh, DRESS_SKIN_OFFSET * 0.55, " (dress, after despike)")
    gob.data.vertices.foreach_set("co", [c for v in gv for c in (Ainv @ v)])
    gob.data.update()

    # ---- skirt bones: a ring of spring chains hanging off the hips
    r0 = waist_hw_b * 1.18
    chains = []
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.data.edit_bones
    for c in range(SKIRT_COLS):
        th = 2 * math.pi * c / SKIRT_COLS
        d = Vector((math.cos(th), math.sin(th), 0.0))
        nodes = []
        for li in range(SKIRT_LINKS + 1):
            u = li / SKIRT_LINKS
            r = r0 + (DRESS_HEM_HW - r0) * u
            nodes.append(Vector((d.x * r, d.y * r,
                                 waist_b + (DRESS_HEM_Z - waist_b) * u)))
        names, prev = [], None
        for li in range(SKIRT_LINKS):
            bn = f"skirt_{c:02d}_{li+1}"
            b = eb.new(bn)
            b.head, b.tail = nodes[li], nodes[li + 1]
            b.use_deform = True
            b.parent = eb["mixamorig:Hips"] if prev is None else eb[prev]
            b.use_connect = False
            prev = bn
            names.append(bn)
        chains.append(names)
    bpy.ops.object.mode_set(mode='OBJECT')

    # ---- weights
    #  bodice/sleeves inherit the body's skinning; the skirt is driven entirely
    #  by its own chains
    armmods = [(m, m.show_viewport) for m in mesh.modifiers if m.type == 'ARMATURE']
    for m, _ in armmods:
        m.show_viewport = False
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action='DESELECT')
    mesh.select_set(True)
    gob.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    bpy.ops.object.data_transfer(
        data_type='VGROUP_WEIGHTS', use_create=True,
        vert_mapping='POLYINTERP_NEAREST', layers_select_src='ALL',
        layers_select_dst='NAME', mix_mode='REPLACE')
    bpy.ops.object.select_all(action='DESELECT')
    for m, vis in armmods:
        m.show_viewport = vis
    bpy.context.view_layer.update()

    ARMSET = {"mixamorig:LeftShoulder", "mixamorig:RightShoulder",
              "mixamorig:LeftArm", "mixamorig:RightArm",
              "mixamorig:LeftForeArm", "mixamorig:RightForeArm",
              "mixamorig:LeftHand", "mixamorig:RightHand"}
    names = {g.index: g.name for g in gob.vertex_groups}
    spine2 = gob.vertex_groups.get("mixamorig:Spine2")
    for v in gob.data.vertices:
        i = v.index
        allow = ARMSET if is_sleeve[i] else BRA_TORSO
        keepg = [g for g in v.groups if names.get(g.group) in allow]
        tot = sum(g.weight for g in keepg)
        for g in v.groups:
            if names.get(g.group) not in allow:
                g.weight = 0.0
        if tot > 1e-5:
            for g in keepg:
                g.weight /= tot
        elif spine2 is not None and not is_skirt[i]:
            spine2.add([i], 1.0, 'REPLACE')

    sg = {}
    for nm in (n for ch in chains for n in ch):
        sg[nm] = gob.vertex_groups.new(name=nm)
    hips_g = gob.vertex_groups.get("mixamorig:Hips") or \
        gob.vertex_groups.new(name="mixamorig:Hips")
    centers = [0.30, 0.62, 0.90]
    width = 0.38
    span = max(waist_b - DRESS_HEM_Z, 1e-6)
    nskirt = 0
    legL_axis = (B["mixamorig:LeftUpLeg"].head_local,
                 (B["mixamorig:LeftLeg"].tail_local
                  - B["mixamorig:LeftUpLeg"].head_local).normalized(),
                 (B["mixamorig:LeftLeg"].tail_local
                  - B["mixamorig:LeftUpLeg"].head_local).length)
    legR_axis = (B["mixamorig:RightUpLeg"].head_local,
                 (B["mixamorig:RightLeg"].tail_local
                  - B["mixamorig:RightUpLeg"].head_local).normalized(),
                 (B["mixamorig:RightLeg"].tail_local
                  - B["mixamorig:RightUpLeg"].head_local).length)
    for v in gob.data.vertices:
        i = v.index
        if not is_skirt[i]:
            continue
        p = gv[i]
        for g in v.groups:
            g.weight = 0.0
        th = math.atan2(p.y, p.x)
        u = min(max((waist_b - p.z) / span, 0.0), 1.0)
        w_hip = 1.0 - _smoothstep((u - 0.02) / 0.18)
        # The seat sits right where the skirt is pinned to the hips, so the
        # pinned share itself has to ride the glutes - otherwise the buttocks
        # flex and jiggle straight out through the back panel.
        gfrac = 0.0
        if p.y > 1.0:
            gfrac = SKIRT_GLUTE_FOLLOW * _smoothstep((p.y - 1.0) / 5.0)
        if gfrac > 1e-3:
            for nm in ("jig_glute.L", "jig_glute.R"):
                if nm not in gob.vertex_groups:
                    gob.vertex_groups.new(name=nm)
            sw = {"jig_glute.L": max(0.0, p.x), "jig_glute.R": max(0.0, -p.x)}
            st = sum(sw.values()) or 1.0
            for nm, s_ in sw.items():
                gob.vertex_groups[nm].add(
                    [i], w_hip * gfrac * (0.5 + 0.5 * s_ / st) / 1.5, 'REPLACE')
        hips_g.add([i], w_hip * (1.0 - gfrac), 'REPLACE')
        rest = 1.0 - w_hip
        if rest <= 1e-4:
            nskirt += 1
            continue
        # A real skirt is carried along by the thigh when the knee lifts. Give
        # the lower skirt a little leg influence; bone collision alone leaves
        # the knees punching through the front at the apex tuck.
        # blend BOTH thighs - picking just the nearest flips at the midline and
        # tears the skirt into panels down the front
        lw = {}
        for side, lb in (("Left", legL_axis), ("Right", legR_axis)):
            h0, ax, L = lb
            uu = max(0.0, min(1.0, (p - h0).dot(ax) / L))
            dd = ((p - h0) - ax * (uu * L)).length
            # Band, not a ramp: the thighs live in the UPPER skirt, so follow
            # has to be strongest there and fade out again towards the hem,
            # which needs to stay free to swing.
            band = _smoothstep((u - 0.05) / 0.20) * (1.0 - _smoothstep((u - 0.55) / 0.30))
            w = (1.0 - _smoothstep((dd - 6.0) / 14.0)) * band
            if w > 1e-3:
                lw[f"mixamorig:{side}UpLeg"] = w
        # the seat pushes the back of the skirt out as the glutes flex and
        # jiggle; let the upper back panel ride them the same way
        if p.y > 1.0 and u < 0.45:
            gw = (_smoothstep((p.y - 1.0) / 5.0)
                  * (1.0 - _smoothstep((u - 0.10) / 0.30)))
            if gw > 1e-3:
                share = SKIRT_GLUTE_FOLLOW * gw
                for nm in ("jig_glute.L", "jig_glute.R"):
                    if nm not in gob.vertex_groups:
                        gob.vertex_groups.new(name=nm)
                side_w = {"jig_glute.L": max(0.0, p.x), "jig_glute.R": max(0.0, -p.x)}
                s_tot = sum(side_w.values()) or 1.0
                for nm, sw in side_w.items():
                    gob.vertex_groups[nm].add(
                        [i], rest * share * (0.5 + 0.5 * sw / s_tot) / 1.5, 'REPLACE')
                rest *= (1.0 - share)

        tot_lw = sum(lw.values())
        if tot_lw > 1e-3:
            share = min(SKIRT_LEG_FOLLOW, SKIRT_LEG_FOLLOW * min(tot_lw, 1.0))
            for nm, w in lw.items():
                lg = gob.vertex_groups.get(nm) or gob.vertex_groups.new(name=nm)
                lg.add([i], rest * share * (w / tot_lw), 'REPLACE')
            rest *= (1.0 - share)

        cw = np.zeros(SKIRT_COLS)
        for c in range(SKIRT_COLS):
            a = 2 * math.pi * c / SKIRT_COLS
            dth = abs((th - a + math.pi) % (2 * math.pi) - math.pi)
            cw[c] = max(0.0, 1.0 - dth / (2 * math.pi / SKIRT_COLS))
        if cw.sum() <= 1e-6:
            cw[0] = 1.0
        cw /= cw.sum()
        tent = np.array([max(0.0, 1.0 - abs(u - c) / width) for c in centers])
        if tent.sum() <= 1e-6:
            tent = np.array([0.0, 0.0, 1.0])
        tent /= tent.sum()
        for c in range(SKIRT_COLS):
            if cw[c] < 0.02:
                continue
            for li, bn in enumerate(chains[c]):
                w = rest * cw[c] * tent[li]
                if w > 1e-4:
                    sg[bn].add([i], w, 'REPLACE')
        nskirt += 1
    log(f"skirt: {nskirt} verts on {SKIRT_COLS}x{SKIRT_LINKS} chains")

    md = gob.modifiers.new("Armature", 'ARMATURE')
    md.object = arm
    gob.parent = arm
    gob.matrix_parent_inverse = arm.matrix_world.inverted() @ mesh.matrix_world.copy()
    gob.matrix_world = mesh.matrix_world.copy()
    # The FBX ships colour only, so Principled defaults leave it glossy as wet
    # plastic - the hard specular streaks across the folds read as blades.
    # Dress it as cloth instead.
    for m in gob.data.materials:
        if m and m.node_tree:
            for nd in m.node_tree.nodes:
                if nd.type == 'TEX_IMAGE' and nd.image:
                    nd.image.pack()
                if nd.type == 'BSDF_PRINCIPLED':
                    if not nd.inputs["Roughness"].is_linked:
                        nd.inputs["Roughness"].default_value = 0.74
                    for k, v in (("Specular IOR Level", 0.22), ("Sheen Weight", 0.30),
                                 ("Sheen Roughness", 0.5), ("Metallic", 0.0)):
                        if k in nd.inputs and not nd.inputs[k].is_linked:
                            nd.inputs[k].default_value = v
            m.use_backface_culling = False
    gob.data.polygons.foreach_set("use_smooth", [True] * len(gob.data.polygons))
    gob.data.update()
    log(f"dress bound: {len(gob.data.vertices)} verts")
    return gob, chains


# =================================================================== 10. shirt
SHIRT_FBX = (r"C:\Users\Larle\Desktop\Game Assets\plaid+shirt+3d+model"
             r"\tripo_convert_1e41d981-f1df-416a-93b0-c2c09d9ae74c.fbx")
SHIRT_HEM_Z = 7.0          # rest-space height the hem hangs to (over the hip)
SHIRT_TOP_Z = 36.6         # top of the collar, just under the jaw
SHIRT_LOOSE = 1.28         # torso ease over the body's own cross-section
SHIRT_OFFSET_CHEST = 0.80  # standoff over the shoulders and chest
SHIRT_OFFSET_HEM = 1.30    # ...and at the hem, where a shirt hangs free
SHIRT_SLEEVE_END = 27.2    # |x| the cuff reaches (the wrist joint is at 25.8)
SHIRT_SLEEVE_LOOSE = 1.45  # sleeve radius vs the arm, measured near the deltoid
SHIRT_SLEEVE_CLEAR = 1.25  # hard floor: sleeve radius vs the arm radius inside it
SHIRT_SLEEVE_MAXR = 9.0    # cap, so a stray vertex cannot fly out as a needle
SHIRT_CUT_DEPTH = 1.10     # faces this far under the skin are Tripo's seals
SHIRT_CUFF_PAST = 0.7      # the cuff opening, this far past the wrist joint
SHIRT_ARM_BIAS = 0.10      # how far the sleeve region reaches over the shoulder
SHIRT_T_MIN = -0.35        # how far the sleeve parameter runs past the seam, over the cap
SHIRT_GUARD_R = 6.0        # armpit guard: full strength within this radius of the armpit
SHIRT_UNFOLD_R = 9.0       # fold-overs are flattened within this radius of an armpit
SHIRT_GUARD_OFFSET = 0.35  # ...and how far off the skin it holds the cloth
SHIRT_GUARD_FALL = 4.0     # ...fading out over this much further
SHIRT_PIT_BLUR = 14        # extra weight-smoothing passes around the armpit folds
SHIRT_PIT_BLUR_R = 7.0     # ...within this radius of the armpit
# the body a shirt actually touches: torso plus the hip and seat the hem covers
SHIRT_BODY = BRA_TORSO | {"jig_glute.L", "jig_glute.R",
                          "mixamorig:LeftUpLeg", "mixamorig:RightUpLeg"}


def _largest_gap(vals, lo_f=0.22, hi_f=0.95, nbin=140):
    """The air gap in a 1-D spread - here torso |x| vs hanging-sleeve |x|.

    It has to be the longest run of *empty* bins, not the emptiest bin. The
    biggest jump between consecutive samples is meaningless with 19k verts, and
    a sleeve is a tube, so the density dips in the middle of the tube as well -
    aiming at the sparsest bin lands the split inside the sleeve itself.
    Between the torso and a sleeve hanging beside it the count is exactly zero.
    """
    v = np.asarray(vals, np.float64)
    if len(v) < 32:
        return (float(v.max()) * 0.62 if len(v) else 0.0), 0.0
    hi = float(np.percentile(v, 99.7))
    h, edges = np.histogram(v, bins=nbin, range=(0.0, hi))
    ctr = 0.5 * (edges[:-1] + edges[1:])
    band = np.nonzero((ctr > hi * lo_f) & (ctr < hi * hi_f))[0]
    if not len(band):
        return hi * 0.62, 0.0
    best, run = (0, -1), 0
    for i in band:
        run = run + 1 if h[i] == 0 else 0
        if run > best[0]:
            best = (run, int(i))
    if best[0] >= 2:
        j0 = best[1] - best[0] + 1
        return float(0.5 * (ctr[j0] + ctr[best[1]])), float(best[0] * hi / nbin)
    j = int(band[int(np.argmin(h[band]))])
    return float(ctr[j]), 0.0


def _components(ed, mask, n, floor=40):
    """Connected components of the sub-mesh selected by `mask`."""
    sel = ed[mask[ed[:, 0]] & mask[ed[:, 1]]]
    par = np.arange(n)

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b in sel:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            par[ra] = rb
    g = {}
    for i in np.nonzero(mask)[0]:
        g.setdefault(int(find(int(i))), []).append(i)
    return [np.array(c) for c in g.values() if len(c) > floor]


def sleeve_pieces(gob, Pd, hem_d, H):
    """Split the shirt into torso and hanging sleeves, by connectivity.

    Below the armpit the shirt is three disconnected pieces, so the mesh's own
    edges answer this exactly. Thresholding |x| cannot: this shirt's hem flares
    out to within 7 mm of the hanging sleeve, so any threshold wide enough to
    catch the whole sleeve also catches the hem corners and flings them onto
    the arms.
    """
    n = len(Pd)
    zd, axd = Pd[:, 2], np.abs(Pd[:, 0])
    ed = np.empty(len(gob.data.edges) * 2, np.int32)
    gob.data.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2).astype(np.int64)

    chosen = None
    for f in (0.52, 0.47, 0.42, 0.37, 0.32):
        comps = _components(ed, zd < hem_d + f * H, n)
        if len(comps) < 3:
            continue
        lo = np.array([axd[c].min() for c in comps])
        order = np.argsort(lo)
        j = int(np.argmax(np.diff(lo[order]))) + 1
        sl = [comps[i] for i in order[j:]]
        if len(sl) >= 2 and min(Pd[c, 0].mean() for c in sl) < 0 \
                < max(Pd[c, 0].mean() for c in sl):
            chosen = (f, comps, [comps[i] for i in order[:j]], sl)
            break
    if chosen is None:
        log("!! sleeve pieces: could not separate the sleeves, using |x| alone")
        xs, _ = _largest_gap(axd[(zd > hem_d + 0.16 * H) & (zd < hem_d + 0.38 * H)])
        return np.nonzero(axd > xs)[0], np.nonzero(axd <= xs)[0], xs, ed

    f, comps, torso_c, sleeve_c = chosen
    sleeve_i = np.concatenate(sleeve_c)
    torso_i = np.concatenate(torso_c)
    x_split = 0.5 * (float(np.percentile(axd[torso_i], 99.5))
                     + float(np.percentile(axd[sleeve_i], 0.5)))
    log(f"sleeve pieces: below z={hem_d + f * H:.3f} the shirt is "
        f"{len(comps)} pieces ({', '.join(str(len(c)) for c in comps)} verts); "
        f"{len(sleeve_i)} sleeve / {len(torso_i)} torso seeds, split |x|={x_split:.3f}")
    return sleeve_i, torso_i, x_split, ed


def sleeve_weight(ed, Pd, sleeve_i, torso_i, extra_sleeve, x_split):
    """Per-vertex "this is sleeve, not torso", 0..1, blended across the armhole.

    The connectivity pieces only cover the sleeve BELOW the armpit, and the
    torso core is graph-near the sleeve cap over the top of the shoulder, so a
    harmonic fill seeded from those alone leaves the cap sitting at 0.2-0.4 and
    spreads the transition half way down the arm. `extra_sleeve` (everything
    within the armhole by surface distance from the cuff) pins the whole sleeve
    to 1, which confines the blend to the armhole where it belongs.
    """
    n = len(Pd)
    axd = np.abs(Pd[:, 0])
    w = np.zeros(n)
    fixed = np.zeros(n, bool)
    fixed[torso_i] = True                       # stays 0
    fixed[axd < x_split * 0.72] = True          # the torso core, at any height
    fixed[sleeve_i] = True
    w[sleeve_i] = 1.0
    fixed[extra_sleeve] = True
    w[extra_sleeve] = 1.0
    e0, e1 = ed[:, 0], ed[:, 1]
    for _ in range(600):
        w = np.where(fixed, w, _neighbour_sum(w, e0, e1, n))
    amb = int(((w > 0.02) & (w < 0.98) & ~fixed).sum())
    w = _smooth01((w - SHIRT_ARM_BIAS) / 0.35)
    log(f"sleeve weight: {int(np.asarray(extra_sleeve).sum())} verts pinned by "
        f"arclength, {amb} in the armhole blend, {int((w > 0.5).sum())} sleeve-side")
    return w


def _graph_distance(ed, pts, seeds, n):
    """Distance along the mesh surface from a seed set (Dijkstra over edges)."""
    import heapq
    wlen = np.linalg.norm(pts[ed[:, 0]] - pts[ed[:, 1]], axis=1)
    adj = [[] for _ in range(n)]
    for (a, b), l in zip(ed, wlen):
        adj[a].append((b, l))
        adj[b].append((a, l))
    d = np.full(n, np.inf)
    h = []
    for s in seeds:
        d[s] = 0.0
        heapq.heappush(h, (0.0, int(s)))
    while h:
        dv, v = heapq.heappop(h)
        if dv > d[v]:
            continue
        for u, l in adj[v]:
            nd = dv + l
            if nd < d[u]:
                d[u] = nd
                heapq.heappush(h, (nd, u))
    return d


def _frame(t, ref=(0.0, -1.0, 0.0)):
    """Right-handed frame from an axis: (tangent, front, side).

    `ref` is the shirt's own forward, which is perpendicular to both a hanging
    sleeve (-Z) and a T-posed arm (+X), so the same reference keeps the cuff
    placket and the elbow crease pointing the right way through the re-pose.
    """
    t = np.asarray(t, np.float64)
    t = t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-9)
    r = np.broadcast_to(np.asarray(ref, np.float64), t.shape)
    f = r - t * np.sum(r * t, axis=-1, keepdims=True)
    nf = np.linalg.norm(f, axis=-1, keepdims=True)
    alt = np.broadcast_to(np.array([0.0, 0.0, 1.0]), t.shape)
    f = np.where(nf < 1e-6, alt - t * np.sum(alt * t, axis=-1, keepdims=True), f)
    f = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-9)
    return t, f, np.cross(t, f)


def cut_openings(gob, gv, bvh, depth, trim_v, torso_v, label=""):
    """Open the neck, the hem and both cuffs.

    The Tripo shirt is watertight - every opening is sealed by an internal cap,
    and the neckline funnels down to a hole a couple of centimetres across.
    Nothing can be worn over that. Two different tests are needed:

      * the neck funnel and the hem cap end up deep under the skin once the
        shirt is on, so burying depth finds them and the cut then follows the
        body's own silhouette;
      * a cuff cap does NOT, because the disc is wider than the wrist - its rim
        stands out in the open air as a plaid lid, and edge-on it reads as a
        blade sticking out of each sleeve. Visibility is no help either (you
        really can see it, looking up the sleeve), and neither is its normal -
        the fitted sleeve has thousands of faces facing along the arm. So the
        sleeve is simply trimmed by a plane just past the wrist, which is what
        a cuff opening is anyway.
    """
    import bmesh
    from collections import defaultdict
    me = gob.data
    nf = len(me.polygons)
    cen = np.zeros((nf, 3))
    for p in me.polygons:
        vs = list(p.vertices)
        c = Vector((0.0, 0.0, 0.0))
        for vi in vs:
            c += gv[vi]
        cen[p.index] = tuple(c / len(vs))

    buried = np.zeros(nf, bool)
    sdist = np.zeros(nf)
    for i in range(nf):
        hit = bvh.find_nearest(Vector(cen[i]))
        if hit[0] is not None:
            sdist[i] = (Vector(cen[i]) - hit[0]).dot(hit[1])
            if sdist[i] < -depth:
                buried[i] = True
    for nm_, m_ in (("neck", (cen[:, 2] > 29) & (np.abs(cen[:, 0]) < 4.5)),
                    ("hem", cen[:, 2] < 15),
                    ("underarm", (cen[:, 2] >= 15) & (cen[:, 2] <= 29)
                     & (np.abs(cen[:, 0]) >= 4.5)),
                    ("other", ~((cen[:, 2] > 29) & (np.abs(cen[:, 0]) < 4.5))
                     & ~(cen[:, 2] < 15)
                     & ~((cen[:, 2] <= 29) & (np.abs(cen[:, 0]) >= 4.5)))):
        b_ = buried & m_
        if b_.any():
            log(f"cut{label}: {nm_:8s} {int(b_.sum()):4d} buried, depth "
                f"{-np.percentile(sdist[b_], 50):.1f} median / {-sdist[b_].min():.1f} max")

    # trim_v marks sleeve vertices past the cuff station; a face goes when most
    # of its corners do
    tv = np.asarray(trim_v, np.float64)
    cap = np.array([tv[list(p.vertices)].mean() > 0.5 for p in me.polygons])
    # Burying depth may only remove the neck and hem seals, which are pure
    # torso cloth. Where the two maps blend across the armhole some cloth
    # starts out inside the armpit; cutting it punched a hole there that
    # opened up whenever the arm swung back. That cloth gets pushed out instead.
    tov = np.asarray(torso_v, np.float64)
    pure = np.array([tov[list(p.vertices)].min() > 0.5 for p in me.polygons])
    spared = int((buried & ~pure).sum())
    buried &= pure
    if spared:
        log(f"cut{label}: {spared} buried faces in the armhole/sleeve kept (pushed out later)")
    kill = np.nonzero(buried | cap)[0]
    if not len(kill):
        log(f"cut{label}: nothing found - the seals are NOT being removed")
        return gv
    kz, kx = cen[kill, 2], np.abs(cen[kill, 0])
    log(f"cut{label}: {int(buried.sum())} buried (z {cen[buried,2].min():.0f}.."
        f"{cen[buried,2].max():.0f}) + {int((cap & ~buried).sum())} past the cuff; "
        f"{int((kz > 27).sum())} at shoulder height, {int((kx > 15).sum())} out on a forearm")
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[int(i)] for i in kill], context='FACES')
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context='VERTS')
    bm.to_mesh(me)
    bm.free()
    me.update()
    log(f"cut{label}: removed {len(kill)} faces, "
        f"{len(me.vertices)} verts / {len(me.polygons)} faces remain")
    return None                      # caller must re-read the coordinates


def unfold(gv, gob, region, rounds=6, label=""):
    """Flatten places where the cloth folds back over itself.

    Where the torso map and the sleeve map cross (the back of the armhole) the
    blend can turn a strip of faces inside out, and the result is a crumpled
    flap standing off the shoulder blade. A seam relax only evens out spacing;
    it cannot turn inverted faces back. Here: find edges whose two faces point
    against each other, grow that patch a few rings, and Laplace-relax it until
    no fold is left. `region` excludes the hem and cuffs, which really do fold
    back on themselves (the model's lining).
    """
    me = gob.data
    n = len(gv)
    P = np.array([tuple(v) for v in gv], np.float64)
    polys = [list(p.vertices) for p in me.polygons]
    ed = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2).astype(np.int64)
    e0, e1 = ed[:, 0], ed[:, 1]
    edge_faces = {}
    for fi, vs in enumerate(polys):
        for k in range(len(vs)):
            a, b = vs[k], vs[(k + 1) % len(vs)]
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(fi)
    pairs = np.array([f for f in edge_faces.values() if len(f) == 2], np.int64)
    region = np.asarray(region, bool)
    first = None
    for r in range(rounds):
        fn = np.zeros((len(polys), 3))
        for fi, vs in enumerate(polys):
            q = P[vs]
            fn[fi] = np.cross(q[1] - q[0], q[-1] - q[0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        dots = np.sum(fn[pairs[:, 0]] * fn[pairs[:, 1]], axis=1)
        bad_f = np.unique(pairs[dots < -0.2].ravel())
        bad = np.zeros(n, bool)
        for fi in bad_f:
            bad[polys[fi]] = True
        bad &= region
        if first is None:
            first = int(bad.sum())
        if not bad.any():
            break
        grow = bad.astype(np.float64)
        for _ in range(4):
            grow = np.maximum(grow, _neighbour_sum(grow, e0, e1, n) > 0)
        mv = (grow > 0) & region
        for _ in range(30):
            P = np.where(mv[:, None], P + 0.6 * (_neighbour_sum(P, e0, e1, n) - P), P)
    log(f"unfold{label}: {first} verts on folds, {int(bad.sum())} left after {r + 1} rounds")
    return [Vector(v) for v in P]


def refine_long_edges(gob, factor=2.4, rounds=5, label=""):
    """Split edges much longer than the mesh's median, a few rounds deep.

    Where two mappings meet (the armhole) the faces get stretched to several
    times the normal size, and the body then pokes through the MIDDLE of a
    face even when all three corners are held clear - push-out can only move
    vertices. Adaptive, so the other 95% of the shirt keeps its topology.
    Vertex attributes (the sleeve field) and UVs interpolate with the split.
    """
    import bmesh
    me = gob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    med = float(np.median([e.calc_length() for e in bm.edges]))
    total = 0
    for _ in range(rounds):
        long_e = [e for e in bm.edges if e.calc_length() > factor * med]
        if not long_e:
            break
        total += len(long_e)
        bmesh.ops.subdivide_edges(bm, edges=long_e, cuts=1, use_grid_fill=True)
    bm.to_mesh(me)
    bm.free()
    me.update()
    log(f"refine{label}: split {total} long edges (> {factor:.1f}x median), "
        f"{len(me.vertices)} verts / {len(me.polygons)} faces")
    return total


def build_shirt(rig, mesh, sc, fbx_path):
    """Fit the plaid shirt - an alternate outfit to the dress.

    The model is a Tripo shirt made arms-down; the rig rests in a T-pose. The
    torso is mapped onto the body by cross-section, the hanging sleeves are
    re-posed along the arms as tubes, and the two are blended across the
    armhole by a harmonic weight. Tripo's seals over the neck, hem and cuffs
    are cut away, the cloth is conformed and held clear of the skin, folds
    and stretched faces at the armhole are repaired, and the body's own
    skinning is copied on - with an armpit guard for the crease the arm
    closes when it comes down.
    """
    from mathutils.bvhtree import BVHTree
    if not os.path.exists(fbx_path):
        log("!! shirt fbx not found:", fbx_path)
        return None

    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=fbx_path)
    new = [o for o in bpy.data.objects if o not in before]
    gob = next((o for o in new if o.type == 'MESH'), None)
    if gob is None:
        log("!! no mesh in shirt fbx")
        return None
    for o in new:
        if o is not gob:
            bpy.data.objects.remove(o, do_unlink=True)

    # The Tripo mesh is watertight except for two pinholes at one armpit and a
    # 16-vertex floating sliver. The armhole mapping stretches a pinhole into a
    # visible gap, and the sliver is not part of any surface: fill one, drop
    # the other.
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(gob.data)
    border = [e for e in bm.edges if e.is_boundary]
    if border:
        bmesh.ops.holes_fill(bm, edges=border, sides=0)
    islands, seen = [], set()
    for v in bm.verts:
        if v.index in seen:
            continue
        comp, stack = [], [v]
        seen.add(v.index)
        while stack:
            u = stack.pop()
            comp.append(u)
            for e in u.link_edges:
                w_ = e.other_vert(u)
                if w_.index not in seen:
                    seen.add(w_.index)
                    stack.append(w_)
        islands.append(comp)
    islands.sort(key=len, reverse=True)
    drop = [v for comp in islands[1:] for v in comp]
    if drop:
        bmesh.ops.delete(bm, geom=drop, context='VERTS')
    bm.to_mesh(gob.data)
    bm.free()
    gob.data.update()
    log(f"shirt source: filled {len(border)} pinhole edges, dropped "
        f"{len(drop)} floating verts in {len(islands) - 1} islands")

    arm = rig.arm
    A = arm.matrix_world.inverted() @ mesh.matrix_world
    Ainv = A.inverted()
    Bn = arm.data.bones

    gv = [BRA_ROT @ (gob.matrix_world @ v.co) for v in gob.data.vertices]
    Pd = np.array([tuple(v) for v in gv])
    xd, yd, zd = Pd[:, 0], Pd[:, 1], Pd[:, 2]
    hem_d, top_d = float(zd.min()), float(zd.max())
    H = top_d - hem_d

    # ---- the shirt is modelled with its sleeves hanging at the sides, so the
    #      torso and the sleeves are separated by an air gap in |x|
    sleeve_i, torso_i, x_split, ed = sleeve_pieces(gob, Pd, hem_d, H)
    z_sh_d = float(np.percentile(zd[np.abs(xd) > x_split], 99.5))   # shoulder seam
    z_cuff_d = float(np.percentile(zd[sleeve_i], 0.5))              # cuff

    # ---- source sleeve centreline. The axial coordinate is distance along the
    #      surface from the cuff, not height: where the sleeve bends over the
    #      shoulder a horizontal slice is not a cross-section at all, and using
    #      z there maps the whole cap under the arm and tears the seam open.
    mx = np.abs(xd)
    sgn = np.where(xd >= 0, 1.0, -1.0)
    cuff_seed = sleeve_i[zd[sleeve_i] < z_cuff_d + 0.045]
    s = _graph_distance(ed, Pd, cuff_seed, len(Pd))
    s[~np.isfinite(s)] = np.nanmax(s[np.isfinite(s)]) if np.isfinite(s).any() else 1.0
    # Where does the sleeve end? Up to the armhole every level set of s is a
    # ring around a sleeve; past it the level set wraps the torso and its
    # circumference - so the vertex count in the band - jumps several-fold.
    span = (z_sh_d - z_cuff_d) * 1.30
    NH = 52
    hs, he = np.histogram(s, bins=NH, range=(0.0, span))
    i0, i1 = int(0.15 * NH), int(0.58 * NH)
    baseline = max(float(np.median(hs[i0:i1])), 1.0)
    s_max = span
    for i in range(i1, NH):
        if hs[i] > baseline * 2.5:
            s_max = float(he[i])
            break
    log("sleeve ring counts: " + " ".join(str(int(v)) for v in hs[::2]))
    log(f"armhole at s={s_max:.3f} of {span:.3f} (sleeve ring ~{baseline:.0f} verts)")
    # 0 at the seam, 1 at the cuff - and allowed to run a little NEGATIVE, past
    # the seam over the top of the shoulder. Clamping at 0 folds the whole cap
    # dome onto a single station, where it collapses into the shoulder.
    t = np.clip(1.0 - s / max(s_max, 1e-9), SHIRT_T_MIN, 1.0)

    # Pin as sleeve only what is ALSO out beyond the torso/sleeve split. The
    # underarm path from the cuff is short, so surface distance keeps growing
    # slowly past the armpit and down the torso's side panel - pinned on s
    # alone, the upper side panel was mapped onto the arm, and that is the web
    # of stretched streaks that hung under the arm.
    w_arm = sleeve_weight(ed, Pd, sleeve_i, torso_i,
                          (s < s_max * 0.95) & (np.abs(xd) > x_split), x_split)
    sleeve_g = (mx > x_split * 0.85) & (w_arm > 0.02)
    core = (w_arm < 0.2) & (mx < x_split * 0.95)
    log(f"shirt: z {hem_d:.3f}..{top_d:.3f}; sleeve z {z_cuff_d:.3f}..{z_sh_d:.3f}; "
        f"{int(sleeve_g.sum())} sleeve / {int(core.sum())} core verts")

    NB = 30
    s_bins = np.linspace(0.0, s_max, NB)
    C = np.full((NB, 3), np.nan)
    step = s_max / (NB - 1) * 1.5
    for i, sv in enumerate(s_bins):
        m = (w_arm > 0.05) & (np.abs(s - sv) < step)
        if m.sum() >= 6:
            C[i] = (np.mean(mx[m]), np.mean(yd[m]), np.mean(zd[m]))
    for k in range(3):
        ok = ~np.isnan(C[:, k])
        C[~ok, k] = np.interp(s_bins[~ok], s_bins[ok], C[ok, k])
    C = _laplacian(C, np.arange(NB - 1), np.arange(1, NB), NB, 10, 0.5)
    log(f"sleeve arclength {s_max:.3f} ({len(cuff_seed)} cuff seeds); centreline "
        + " ".join(f"({v[0]:.2f},{v[2]:+.2f})" for v in C[::5]))

    # ---- body landmarks
    shoulder_top, apex_z, underbust = torso_landmarks(mesh, A, log_it=False)
    waist_b, waist_hw_b = body_waist(mesh, A)
    shoulder_b = shoulder_top - 1.5     # the joint, i.e. where the sleeve's axis runs
    # A shirt's shoulder seam lies ON TOP of the shoulder, not at the joint.
    # Anchoring the torso map to the joint drops the whole yoke ~2 units into
    # the body, and the cut then eats the shoulder and leaves the deltoid bare.
    sh_map_z = shoulder_top + 0.5
    gidx = {g.index: g.name for g in mesh.vertex_groups}
    body = [A @ v.co for v in mesh.data.vertices]
    Pb = np.array([tuple(c) for c in body])
    torso_m = np.zeros(len(Pb), bool)
    armv = np.zeros(len(Pb), bool)
    ARMG = {"mixamorig:LeftArm", "mixamorig:RightArm", "mixamorig:LeftForeArm",
            "mixamorig:RightForeArm", "mixamorig:LeftHand", "mixamorig:RightHand"}
    # A shirt hem hangs over the hip, and BRA_TORSO stops at the waist: below
    # z~10 the only body vertices left are glutes and thighs, so a torso-only
    # profile reads a half-width of 1.2 units there and pinches the hem shut.
    for v in mesh.data.vertices:
        if not v.groups:
            continue
        nm = gidx.get(max(v.groups, key=lambda g: g.weight).group)
        if nm in SHIRT_BODY:
            torso_m[v.index] = True
        elif nm in ARMG:
            armv[v.index] = True

    # the armpit: lowest point of the arm where it joins the torso (+x side;
    # the -x one is its mirror)
    ap = np.array([np.inf, 0.0, 0.0])
    pit_c = np.nonzero(armv & (Pb[:, 0] > 0)
                       & (Pb[:, 0] < float(Bn["mixamorig:LeftArm"].head_local.x) + 4.0))[0]
    if len(pit_c):
        ap = Pb[pit_c[int(np.argmin(Pb[pit_c, 2]))]].copy()

    def near_pit(Q, r):
        Q = np.asarray(Q, np.float64)
        d = np.minimum(np.linalg.norm(Q - ap, axis=1),
                       np.linalg.norm(Q - ap * np.array([-1.0, 1.0, 1.0]), axis=1))
        return d < r

    def profile(pts, zs, lo, hi, nbin=26, core=None):
        zc = np.linspace(lo, hi, nbin)
        hw = np.zeros(nbin); yf = np.zeros(nbin); yb = np.zeros(nbin)
        st = (hi - lo) / (nbin - 1) * 1.6
        for i, z in enumerate(zc):
            m = np.abs(zs - z) < st
            if core is not None:
                m = m & core
            if m.sum() < 4:
                hw[i] = yf[i] = yb[i] = np.nan
                continue
            hw[i] = np.percentile(np.abs(pts[m, 0]), 92)
            yf[i] = np.percentile(pts[m, 1], 4)
            yb[i] = np.percentile(pts[m, 1], 96)
        for a in (hw, yf, yb):
            ok = ~np.isnan(a)
            a[~ok] = np.interp(zc[~ok], zc[ok], a[ok]) if ok.sum() > 1 else 0.0
        return zc, hw, yf, yb

    # up to the collar, not just the shoulder joint: clamping the profile at the
    # joint keeps the body's half-width at its widest all the way to the top, so
    # the yoke stays square instead of tapering into the neck
    bz, bhw, byf, byb = profile(Pb, Pb[:, 2], SHIRT_HEM_Z - 1.0, SHIRT_TOP_Z,
                                nbin=32, core=torso_m)
    dz, dhw, dyf, dyb = profile(Pd, zd, hem_d, z_sh_d, core=core)
    log(f"body: shoulder z={shoulder_b:.1f} hw={np.interp(shoulder_b, bz, bhw):.1f}, "
        f"waist z={waist_b:.1f} hw={waist_hw_b:.1f}, "
        f"hip hw={np.interp(SHIRT_HEM_Z, bz, bhw):.1f}")

    # ---- torso map: heights through the landmarks, width from the body's own
    #      cross-section, depth front->front and back->back (one depth scale
    #      about a centre puts the back panel inside the ribcage)
    z_new = np.interp(zd, [hem_d, z_sh_d, top_d],
                          [SHIRT_HEM_Z, sh_map_z, SHIRT_TOP_Z])
    b_hw = np.interp(np.clip(z_new, bz[0], bz[-1]), bz, bhw)
    sxb = SHIRT_LOOSE * b_hw / np.maximum(np.interp(zd, dz, dhw), 1e-6)
    bf = np.interp(np.clip(z_new, bz[0], bz[-1]), bz, byf)
    bb = np.interp(np.clip(z_new, bz[0], bz[-1]), bz, byb)
    bc = 0.5 * (bf + bb)
    bf = bc + (bf - bc) * SHIRT_LOOSE
    bb = bc + (bb - bc) * SHIRT_LOOSE
    df = np.interp(zd, dz, dyf)
    db = np.interp(zd, dz, dyb)
    ty = np.clip((yd - df) / np.maximum(db - df, 1e-6), -0.35, 1.35)
    pos_body = np.empty_like(Pd)
    # clamp to the body's real half-width: the scale comes from the torso CORE,
    # so applying it out at the armhole extrapolates those verts into space
    pos_body[:, 0] = sgn * np.minimum(mx * sxb, b_hw * SHIRT_LOOSE * 1.20)
    pos_body[:, 1] = bf + ty * (bb - bf)
    pos_body[:, 2] = z_new

    # ---- sleeve map: the hanging sleeve is re-posed onto the T-posed arm.
    #      Axial parameter is height down the sleeve; the radial offset is
    #      carried across in a frame built from the same forward reference, so
    #      the sleeve rotates exactly as an arm does when it is abducted.
    sv = np.clip(s, 0.0, s_max)
    cen = np.stack([np.interp(sv, s_bins, C[:, k]) for k in range(3)], axis=1)
    dC = np.stack([np.gradient(C[:, k], s_bins) for k in range(3)], axis=1)
    # past the seam the centreline carries straight on, matching t < 0 above
    dtop = dC[-1] / max(np.linalg.norm(dC[-1]), 1e-9)
    extra = np.clip(s - s_max, 0.0, -SHIRT_T_MIN * s_max)
    cen = cen + dtop[None, :] * extra[:, None]
    # s grows from the cuff towards the seam, so the sleeve's own direction
    # (seam -> cuff) is the other way round
    Ts = -np.stack([np.interp(sv, s_bins, dC[:, k]) for k in range(3)], axis=1)
    Ts, Fs, Ss = _frame(Ts)
    rel = np.stack([mx, yd, zd], axis=1) - cen
    rel = rel - Ts * np.sum(rel * Ts, axis=1, keepdims=True)
    ra = np.sum(rel * Fs, axis=1)
    rb = np.sum(rel * Ss, axis=1)
    r_src = np.hypot(ra, rb)

    # the arm this sleeve has to cover
    hand_head = Bn["mixamorig:LeftHand"].head_local
    seam_x = float(np.interp(shoulder_b, bz, bhw)) * SHIRT_LOOSE * 0.90

    # The sleeve's axis is the arm's own measured centreline (the middle of its
    # cross-section at each station). Arm vertices only - letting the shoulder
    # group in drags the trapezius into the clearance ring and the cap balloons.
    apx = np.abs(Pb[armv, 0]); apy = Pb[armv, 1]; apz = Pb[armv, 2]
    ax_xs = np.linspace(seam_x, SHIRT_SLEEVE_END + 2.0, 18)
    ax_cy = np.full(len(ax_xs), np.nan)
    ax_cz = np.full(len(ax_xs), np.nan)
    for i, px in enumerate(ax_xs):
        m = np.abs(apx - px) < 1.6
        if m.sum() > 6:
            ax_cy[i] = 0.5 * (np.percentile(apy[m], 4) + np.percentile(apy[m], 96))
            ax_cz[i] = 0.5 * (np.percentile(apz[m], 4) + np.percentile(apz[m], 96))
    for a in (ax_cy, ax_cz):
        ok = ~np.isnan(a)
        a[~ok] = np.interp(ax_xs[~ok], ax_xs[ok], a[ok])
    n_ax = len(ax_xs)
    ax_cy = _laplacian(ax_cy, np.arange(n_ax - 1), np.arange(1, n_ax), n_ax, 4, 0.5)
    ax_cz = _laplacian(ax_cz, np.arange(n_ax - 1), np.arange(1, n_ax), n_ax, 4, 0.5)
    log("arm centreline (x: y,z): " + " ".join(
        f"{x:.0f}:{y:.1f},{z:.1f}" for x, y, z in zip(ax_xs[::3], ax_cy[::3], ax_cz[::3])))

    def sleeve_axis(Xv):
        return np.interp(Xv, ax_xs, ax_cy), np.interp(Xv, ax_xs, ax_cz)

    X = seam_x + (SHIRT_SLEEVE_END - seam_x) * t
    y_ax, z_ax = sleeve_axis(X)
    dX = max(SHIRT_SLEEVE_END - seam_x, 1e-6) * 1e-3
    y2, z2 = sleeve_axis(X + dX)
    Tt = np.stack([np.ones_like(X) * dX, y2 - y_ax, z2 - z_ax], axis=1)
    Tt, Ft, St = _frame(Tt)

    # radius the sleeve must never fall below, about the axis it actually uses
    prof_x = np.linspace(seam_x, SHIRT_SLEEVE_END, 16)
    pay, paz = sleeve_axis(prof_x)
    prof_r = np.full(len(prof_x), 4.0)
    for i, px in enumerate(prof_x):
        m = np.abs(apx - px) < 2.4
        if m.sum() > 4:
            prof_r[i] = float(np.percentile(np.hypot(apy[m] - pay[i],
                                                     apz[m] - paz[i]), 99))
    log("arm clearance profile: " + " ".join(f"{r:.1f}" for r in prof_r))

    # one global scale keeps the sleeve's own taper and cuff shape; the floor
    # below guarantees the arm still fits inside it
    ref_t = 0.18
    sel = sleeve_g & (np.abs(t - ref_t) < 0.06)
    r_ref = float(np.median(r_src[sel])) if sel.sum() > 8 else 0.05
    k_glob = (float(np.interp(seam_x + (SHIRT_SLEEVE_END - seam_x) * ref_t,
                              prof_x, prof_r)) * SHIRT_SLEEVE_LOOSE) / max(r_ref, 1e-9)

    # The clearance floor is applied per STATION, as a scale on the whole
    # cross-section. Per vertex it would be `floor / r_src`, and Tripo's seal
    # discs sit ON the sleeve axis, so r_src there is ~0 and they get fired out
    # of the sleeve as metre-long needles.
    NT = 26
    t_bins = np.linspace(0.0, 1.0, NT)
    ring = np.full(NT, np.nan)
    for i, tb in enumerate(t_bins):
        m = (w_arm > 0.5) & (np.abs(t - tb) < 1.2 / (NT - 1))
        if m.sum() > 8:
            ring[i] = np.median(r_src[m])
    ok = ~np.isnan(ring)
    ring[~ok] = np.interp(t_bins[~ok], t_bins[ok], ring[ok]) if ok.sum() > 1 else r_ref
    floor_at = np.interp(seam_x + (SHIRT_SLEEVE_END - seam_x) * t_bins,
                         prof_x, prof_r) * SHIRT_SLEEVE_CLEAR
    k_st = np.clip(floor_at / np.maximum(ring * k_glob, 1e-9), 1.0, 2.2)
    k_eff = (k_glob * np.interp(t, t_bins, k_st))[:, None]

    # the body's deform weights, sampled onto the shirt further down
    deform = {b.name for b in Bn if b.use_deform}
    gnames = [g.name for g in mesh.vertex_groups]
    Wb = np.zeros((len(Pb), len(gnames)))
    for v in mesh.data.vertices:
        for g in v.groups:
            Wb[v.index, g.group] = g.weight
    isdef = np.array([n in deform for n in gnames], float)

    base = np.stack([X, y_ax, z_ax], axis=1)
    offs = (ra[:, None] * Ft + rb[:, None] * St) * k_eff
    rn = np.linalg.norm(offs, axis=1)
    offs *= np.minimum(1.0, SHIRT_SLEEVE_MAXR / np.maximum(rn, 1e-9))[:, None]
    pos_arm = base + offs
    pos_arm[:, 0] *= sgn                     # back to the side it came from
    log(f"sleeve: seam x={seam_x:.1f}, source radius {r_ref:.3f} at t={ref_t}, "
        f"scale {k_glob:.1f} (station boost up to {k_st.max():.2f}), "
        f"mapped radius {np.median(rn[w_arm > 0.5]):.1f} median, "
        f"{np.percentile(rn[w_arm > 0.5], 99):.1f} p99")

    # ---- blend. Two mappings that meet at a hard edge rip the mesh open, so
    #      everything is evaluated everywhere and mixed. They disagree by a few
    #      units across the armhole - the model was made arms-down and the rig
    #      rests in a T-pose - which the seam relax, unfold() and refinement
    #      below absorb. (Fitting arms-down and un-posing was tried and is
    #      worse: the hanging hands sit right beside the hem, the hem picks up
    #      forearm weights, and un-posing tears it into 30-unit spikes.)
    gap0 = np.linalg.norm(pos_arm - pos_body, axis=1)
    out = pos_body + (pos_arm - pos_body) * w_arm[:, None]
    seam = (w_arm > 0.2) & (w_arm < 0.8)
    top = seam & (zd > z_sh_d - 0.12)
    log(f"regions: sleeve {int((w_arm > 0.5).sum())}, torso {int((w_arm <= 0.5).sum())}; "
        f"map disagreement over the seam band: median {np.median(gap0[seam]):.1f}, "
        f"p95 {np.percentile(gap0[seam], 95):.1f} units "
        f"(shoulder top {np.median(gap0[top]) if top.any() else 0:.1f})")

    gv = [Vector(v) for v in out]
    gob.data.vertices.foreach_set("co", [c for v in gv for c in (Ainv @ v)])
    gob.data.update()
    gob.name = "Shirt"
    gob.data.name = "Shirt_Mesh"
    for c in list(gob.users_collection):
        c.objects.unlink(gob)
    sc.collection.objects.link(gob)
    gob.matrix_world = mesh.matrix_world.copy()

    # relax the shoulder seam, where the two mappings meet
    gv = relax_weighted(gv, gob, 4.0 * w_arm * (1.0 - w_arm),
                        iters=18, label=" (shirt seam)")
    gv = unfold(gv, gob, near_pit(gv, SHIRT_UNFOLD_R), label=" (armhole, mapped)")
    gob.data.vertices.foreach_set("co", [c for v in gv for c in (Ainv @ v)])
    gob.data.update()

    # Carry the sleeve field through the cut on the mesh itself. Re-deriving it
    # from |x| afterwards cannot work: at the shoulder the sleeve and the side
    # of the ribcage are at the same |x|, and the hem reaches further out than
    # either.
    for nm_, arr_ in (("shirt_w_arm", w_arm), ("shirt_t", t)):
        att = gob.data.attributes.new(nm_, 'FLOAT', 'POINT')
        att.data.foreach_set("value", np.asarray(arr_, np.float32))

    # ---- open Tripo's seals: neck, hem and both cuffs. The cuff is trimmed by
    #      station along the sleeve, which is valid in any pose.
    mesh.data.calc_loop_triangles()
    full_bvh = BVHTree.FromPolygons(
        [tuple(c) for c in body],
        [tuple(t_.vertices) for t_ in mesh.data.loop_triangles], all_triangles=True)
    trim_v = (w_arm > 0.5) & (X > abs(hand_head.x) + SHIRT_CUFF_PAST)
    if cut_openings(gob, gv, full_bvh, SHIRT_CUT_DEPTH, trim_v, w_arm < 0.05,
                    " (shirt)") is None:
        gv = [A @ v.co for v in gob.data.vertices]
    if refine_long_edges(gob, label=" (shirt)"):
        gv = [A @ v.co for v in gob.data.vertices]
    lp_ = boundary_loops(gob.data, gv)
    log(f"openings after the cut: {len(lp_)} - " + ", ".join(
        f"n{d['n']}@({d['c'][0]:+.0f},{d['c'][1]:+.0f},{d['c'][2]:+.0f})" for d in lp_[:10]))

    Pn = np.array([tuple(v) for v in gv])

    def _attr(nm_):
        a_ = np.empty(len(gv), np.float32)
        gob.data.attributes[nm_].data.foreach_get("value", a_)
        return a_.astype(np.float64)
    w_arm, t = _attr("shirt_w_arm"), _attr("shirt_t")
    is_sleeve = w_arm > 0.5
    log(f"post-cut regions: sleeve {int(is_sleeve.sum())}, "
        f"torso {int((~is_sleeve).sum())}")

    # ---- conform the torso AND the shoulder cap; only the free sleeve is left
    #      to hang. The cap has to be in: its outer corner is mapped by the
    #      torso map out at the body's widest half-width and at collar height,
    #      which is off the shoulder in mid-air, and it reads as a spike.
    shoulder_g = {"mixamorig:LeftShoulder", "mixamorig:RightShoulder",
                  "mixamorig:LeftArm", "mixamorig:RightArm"}
    keep = set(np.nonzero(torso_m)[0].tolist())
    for v in mesh.data.vertices:
        if v.groups and gidx.get(max(v.groups, key=lambda g: g.weight).group) in shoulder_g:
            keep.add(v.index)
    tris = [tuple(t_.vertices) for t_ in mesh.data.loop_triangles
            if sum(1 for x in t_.vertices if x in keep) >= 2]
    bvh = BVHTree.FromPolygons([tuple(c) for c in body], tris, all_triangles=True)
    # a shirt hangs off the shoulders: snug up top, loose at the hem
    hemness = 1.0 - _smooth01((Pn[:, 2] - SHIRT_HEM_Z) / max(waist_b - SHIRT_HEM_Z, 1e-6))
    off = SHIRT_OFFSET_CHEST + (SHIRT_OFFSET_HEM - SHIRT_OFFSET_CHEST) * hemness
    # by station along the sleeve: the cap (t < ~0.06) is pulled onto the
    # deltoid, the rest of the sleeve (t > ~0.22) hangs free around the arm
    cmask = 1.0 - w_arm * _smooth01((t - 0.06) / 0.16)
    # ...and everything around the armpit, whatever region it is in. In the
    # T-pose rest the cloth there spans the hollow as a web; when the arm comes
    # down the ribs push straight through it. Pulled into the hollow, it sits
    # on the skin, and the skin's own weights then carry it correctly.
    if np.isfinite(ap[0]):
        d_pit = np.minimum(np.linalg.norm(Pn - ap, axis=1),
                           np.linalg.norm(Pn - ap * np.array([-1.0, 1.0, 1.0]), axis=1))
        cmask = np.maximum(cmask, 1.0 - _smooth01((d_pit - 4.0) / 3.0))
        log(f"armpit at {tuple(round(v, 1) for v in ap)}: "
            f"{int((d_pit < 5.5).sum())} verts pulled into the hollow")
    gv = conform_garment(gv, gob, bvh, off, A.to_3x3().inverted().transposed(),
                         mask=cmask)
    gv = push_outside(gv, full_bvh, off * 0.72, " (shirt)")
    gv = despike(gv, gob, label=" (shirt)")
    gv = push_outside(gv, full_bvh, off * 0.58, " (shirt, after despike)")
    gob.data.vertices.foreach_set("co", [c for v in gv for c in (Ainv @ v)])
    gob.data.update()

    # push-out itself can stretch faces, sending neighbours to different skin
    # (arm vs ribs); refine once more and hold the new vertices clear too
    if refine_long_edges(gob, label=" (shirt, after push-out)"):
        gv = [A @ v.co for v in gob.data.vertices]
        Pn = np.array([tuple(v) for v in gv])
        w_arm, t = _attr("shirt_w_arm"), _attr("shirt_t")
        is_sleeve = w_arm > 0.5
        hemness = 1.0 - _smooth01((Pn[:, 2] - SHIRT_HEM_Z)
                                  / max(waist_b - SHIRT_HEM_Z, 1e-6))
        off = SHIRT_OFFSET_CHEST + (SHIRT_OFFSET_HEM - SHIRT_OFFSET_CHEST) * hemness
        gv = push_outside(gv, full_bvh, off * 0.58, " (shirt, refined)")
        gob.data.vertices.foreach_set("co", [c for v in gv for c in (Ainv @ v)])
        gob.data.update()
    # push-out can fold the cloth too, where neighbours go to different skin
    gv = unfold(gv, gob, near_pit(gv, SHIRT_UNFOLD_R), label=" (armhole, fitted)")
    gv = push_outside(gv, full_bvh, off * 0.58, " (shirt, unfolded)")
    gob.data.vertices.foreach_set("co", [c for v in gv for c in (Ainv @ v)])
    gob.data.update()

    # ---- weights: the body's own skinning, sampled barycentrically on the
    #      nearest rest-pose body triangle (what data_transfer's nearest-face
    #      mode does, done here so the region rules below can see the raw
    #      samples and the distance they came from).
    tris_all = np.array([tuple(t_.vertices) for t_ in mesh.data.loop_triangles], np.int64)
    P = np.array([tuple(v) for v in gv])
    nv = len(P)
    ngp = len(gnames)
    W = np.zeros((nv, ngp))
    dist_b = np.full(nv, 99.0)
    for i in range(nv):
        loc, _n, ti, _d = full_bvh.find_nearest(Vector(P[i]))
        if loc is None:
            continue
        dist_b[i] = _d
        tri = tris_all[ti]
        a_, b_, c_ = Pb[tri[0]], Pb[tri[1]], Pb[tri[2]]
        v0, v1, v2 = b_ - a_, c_ - a_, np.array(tuple(loc)) - a_
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        d20, d21 = v2 @ v0, v2 @ v1
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-12:
            bw = np.array([1.0, 0.0, 0.0])
        else:
            vb = (d11 * d20 - d01 * d21) / den
            wb = (d00 * d21 - d01 * d20) / den
            bw = np.clip(np.array([1.0 - vb - wb, vb, wb]), 0.0, 1.0)
            bw /= max(bw.sum(), 1e-9)
        W[i] = bw @ Wb[tri]
    W *= isdef[None, :]                 # vertex groups that drive no bone

    # The hand carries this rig's ~180 deg of pronation (see solve_pronation),
    # so any hand weight on the cuff candy-wraps it. A cuff sits on the wrist:
    # fold hand and finger weights into the forearm.
    for side in ("Left", "Right"):
        fa = gnames.index(f"mixamorig:{side}ForeArm")
        for gi, nm_ in enumerate(gnames):
            if nm_.startswith(f"mixamorig:{side}Hand"):
                W[:, fa] += W[:, gi]
                W[:, gi] = 0.0

    # A torso panel stays on the torso. The sleeve past its cap belongs to the
    # arm (anything else drags it off the arm when the arm swings); the cap
    # and armpit follow whatever the body under them follows.
    ARMSET = {"mixamorig:LeftShoulder", "mixamorig:RightShoulder",
              "mixamorig:LeftArm", "mixamorig:RightArm",
              "mixamorig:LeftForeArm", "mixamorig:RightForeArm"}
    GLUTES = {"jig_glute.L", "jig_glute.R"}     # the hem covers the seat
    ok_tor = np.array([n in BRA_TORSO or n in GLUTES for n in gnames])
    ok_cap = np.array([n in BRA_TORSO or n in ARMSET or n in GLUTES for n in gnames])
    ok_slv = np.array([n in ARMSET for n in gnames])
    free_sleeve = is_sleeve & (t > 0.22)
    allow = np.where(free_sleeve[:, None], ok_slv[None, :],
                     np.where(is_sleeve[:, None], ok_cap[None, :], ok_tor[None, :]))
    # the body's own weights under the cloth, within the region's bones
    W_raw = W * allow
    W_raw /= np.maximum(W_raw.sum(1, keepdims=True), 1e-9)

    # For sleeve cloth the skin to copy is not the NEAREST skin - near the
    # armpit that is the ribs - but the skin straight under it, towards the
    # sleeve's own axis. Cast from each sleeve vertex at its axis point and take
    # the arm's weights where the ray lands: the sleeve then turns with the arm
    # station by station, and the arm cannot push through its underside when it
    # comes down from the T-pose.
    Xs = seam_x + (SHIRT_SLEEVE_END - seam_x) * t
    ya_, za_ = sleeve_axis(Xs)
    axis_pt = np.stack([np.sign(P[:, 0]) * Xs, ya_, za_], axis=1)
    W_rad = np.zeros_like(W)
    got = np.zeros(nv, bool)
    for i in np.nonzero(w_arm > 0.05)[0]:
        dv = axis_pt[i] - P[i]
        L_ = float(np.linalg.norm(dv))
        if L_ < 1e-6:
            continue
        hit = full_bvh.ray_cast(Vector(P[i]), Vector(dv / L_), L_ + 1.0)
        if hit[0] is None:
            continue
        tri = tris_all[hit[2]]
        a_, b_, c_ = Pb[tri[0]], Pb[tri[1]], Pb[tri[2]]
        v0, v1, v2 = b_ - a_, c_ - a_, np.array(tuple(hit[0])) - a_
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-12:
            continue
        vb = (d11 * (v2 @ v0) - d01 * (v2 @ v1)) / den
        wb = (d00 * (v2 @ v1) - d01 * (v2 @ v0)) / den
        bw = np.clip(np.array([1.0 - vb - wb, vb, wb]), 0.0, 1.0)
        W_rad[i] = (bw / max(bw.sum(), 1e-9)) @ Wb[tri]
        got[i] = True
    W_rad *= isdef[None, :]
    for side in ("Left", "Right"):
        fa = gnames.index(f"mixamorig:{side}ForeArm")
        for gi, nm_ in enumerate(gnames):
            if nm_.startswith(f"mixamorig:{side}Hand"):
                W_rad[:, fa] += W_rad[:, gi]
                W_rad[:, gi] = 0.0
    W_rad *= allow
    got &= W_rad.sum(1) > 1e-6
    W_rad /= np.maximum(W_rad.sum(1, keepdims=True), 1e-9)
    wa_ = np.where(got, w_arm, 0.0)[:, None]
    W_raw = W_rad * wa_ + W_raw * (1.0 - wa_)
    W_raw /= np.maximum(W_raw.sum(1, keepdims=True), 1e-9)
    log(f"shirt weights: {int(got.sum())} sleeve verts take the arm's weights "
        f"straight under them")
    names = dict(enumerate(gnames))
    from collections import Counter
    lost = Counter()
    for i in np.nonzero((W * allow).sum(1) <= 1e-5)[0]:
        r = W[i]
        lost[names.get(int(np.argmax(r)), "?") if r.max() > 0 else "NONE"] += 1
    stripped = int(((W > 0) & ~allow).any(1).sum())
    W *= allow

    ed2 = np.empty(len(gob.data.edges) * 2, np.int32)
    gob.data.edges.foreach_get("vertices", ed2)
    ed2 = ed2.reshape(-1, 2).astype(np.int64)
    e0, e1 = ed2[:, 0], ed2[:, 1]

    # Vertices the transfer left with nothing usable inherit their neighbours'
    # weights. The obvious fallback - pin them to the spine - puts a CUFF
    # vertex on the chest, and the edge from it to the hand-weighted vertex
    # beside it becomes a 30-unit blade straight across the render. (Here they
    # are cuff verts whose nearest body polygon was the THUMB.)
    n_orph = 0
    for _ in range(14):
        empty = W.sum(1) <= 1e-6
        if not empty.any():
            break
        n_orph = max(n_orph, int(empty.sum()))
        W = np.where(empty[:, None], _neighbour_sum(W, e0, e1, nv) * allow, W)

    # Smooth. Nearest-polygon transfer flips between Arm and Shoulder (and
    # between ForeArm and Hand) from one vertex to the next, because the shirt
    # stands off the body and either side is equally near. Neighbours a frame
    # apart in the swing then tear a 14-unit blade out of the armpit.
    for _ in range(10):
        W = W + 0.5 * (_neighbour_sum(W, e0, e1, nv) - W)
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)

    # Cloth lying close to the skin takes the skin's own weights, unsmoothed:
    # driven by the same bones in the same proportions, it cannot be crossed
    # by the skin under it. The region rules and smoothing above are for cloth
    # that stands well off the body, where "nearest skin" is ill-defined and
    # flips between arm and ribs. Without this, the side panel (torso bones)
    # meets the sleeve underside (arm bones) in a smoothed hinge that the ribs
    # cut through whenever the arm swings back.
    raw_n = W_raw.sum(1) > 1e-6
    lam = np.maximum(1.0 - _smooth01((dist_b - 1.2) / 1.6),
                     np.where(got, w_arm, 0.0)) * raw_n
    W_near = W_raw.copy()
    for _ in range(2):                 # just enough to kill one-vertex flicker
        W_near = W_near + 0.5 * (_neighbour_sum(W_near, e0, e1, nv) - W_near)
    # Except around the armpit folds. In a concave crease the nearest skin
    # point jumps from chest to arm between two neighbouring vertices, the arm
    # weight steps from 0 to ~0.5 across one edge, and when the arm swings back
    # that single edge takes the whole stretch (measured 10x). Spread the step.
    if np.isfinite(ap[0]):
        d_ap = np.minimum(np.linalg.norm(P - ap, axis=1),
                          np.linalg.norm(P - ap * np.array([-1.0, 1.0, 1.0]), axis=1))
        zone = (1.0 - _smooth01((d_ap - SHIRT_PIT_BLUR_R) / 3.0))[:, None]
        for _ in range(SHIRT_PIT_BLUR):
            W_near = W_near + 0.5 * zone * (_neighbour_sum(W_near, e0, e1, nv) - W_near)
    W = W_near * lam[:, None] + W * (1.0 - lam)[:, None]
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    W[W < 0.004] = 0.0
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    log(f"shirt weights: {int((lam > 0.9).sum())} verts on the skin's own weights, "
        f"{int((lam < 0.1).sum())} on region weights")

    vgs = {}
    for gi in np.nonzero(W.any(0))[0]:
        vgs[int(gi)] = gob.vertex_groups.new(name=gnames[int(gi)])
    for i in range(nv):
        for gi in np.nonzero(W[i])[0]:
            vgs[int(gi)].add([i], float(W[i, gi]), 'REPLACE')
    log(f"shirt weights: {stripped} verts trimmed, {n_orph} orphans refilled "
        f"(they had {lost.most_common(3)}), {int((W > 0).sum(1).mean() * 10) / 10} "
        f"bones per vertex after smoothing, {len(vgs)} groups")

    md = gob.modifiers.new("Armature", 'ARMATURE')
    md.object = arm
    gob.parent = arm
    gob.matrix_parent_inverse = arm.matrix_world.inverted() @ mesh.matrix_world.copy()
    gob.matrix_world = mesh.matrix_world.copy()

    # ---- armpit guard. The rest fit covers the body completely, but when the
    #      arm drops 80 deg from the T-pose the armpit skin folds into a crease,
    #      and no offset surface can follow a closing crease by skinning alone -
    #      the ribs showed through there in every arms-down frame. A shrinkwrap
    #      AFTER the armature, in OUTSIDE mode, moves only vertices that ended
    #      up inside the deformed body, and a soft group keeps it to the armpits.
    if np.isfinite(ap[0]):
        Pr = np.array([tuple(v) for v in gv])
        d_pit = np.minimum(np.linalg.norm(Pr - ap, axis=1),
                           np.linalg.norm(Pr - ap * np.array([-1.0, 1.0, 1.0]), axis=1))
        wg = 1.0 - _smooth01((d_pit - SHIRT_GUARD_R) / SHIRT_GUARD_FALL)
        guard = gob.vertex_groups.new(name="shirt_armpit_guard")
        for i in np.nonzero(wg > 0.01)[0]:
            guard.add([int(i)], float(wg[i]), 'REPLACE')
        unit = float(Ainv.to_scale()[0])
        sw = gob.modifiers.new("Armpit_Guard", 'SHRINKWRAP')
        sw.target = mesh
        sw.vertex_group = guard.name
        # Along the cloth's own normal, both ways. Neighbours have near-equal
        # normals, so they land together. The nearest-point mode sends two
        # neighbours in a crease to different skin (one to the arm, the next
        # to the ribs) and tears 7-unit slivers between them; a tighter guard
        # radius stops that but lets skin show under the raised arms at the
        # apex. This keeps the cloth whole and only crumples it in the fold.
        sw.wrap_method = 'PROJECT'
        sw.use_negative_direction = True
        sw.use_positive_direction = True
        sw.cull_face = 'OFF'
        sw.project_limit = 4.0 * unit
        sw.wrap_mode = 'OUTSIDE'
        sw.offset = SHIRT_GUARD_OFFSET * unit
        log(f"armpit guard: shrinkwrap on {int((wg > 0.01).sum())} verts, "
            f"offset {SHIRT_GUARD_OFFSET} units; stack {[m.type for m in gob.modifiers]}")

    # flannel, not wet plastic: hard specular streaks across the folds read
    # exactly like geometry spikes
    for m in gob.data.materials:
        if m and m.node_tree:
            for nd in m.node_tree.nodes:
                if nd.type == 'TEX_IMAGE' and nd.image:
                    nd.image.pack()
                if nd.type == 'BSDF_PRINCIPLED':
                    if not nd.inputs["Roughness"].is_linked:
                        nd.inputs["Roughness"].default_value = 0.78
                    for k, v in (("Specular IOR Level", 0.22), ("Sheen Weight", 0.35),
                                 ("Sheen Roughness", 0.5), ("Metallic", 0.0)):
                        if k in nd.inputs and not nd.inputs[k].is_linked:
                            nd.inputs[k].default_value = v
                    if "Metallic" in nd.inputs and nd.inputs["Metallic"].is_linked:
                        # the Tripo metallic map is noise on a cotton shirt
                        for l in list(nd.inputs["Metallic"].links):
                            m.node_tree.links.remove(l)
                        nd.inputs["Metallic"].default_value = 0.0
            m.use_backface_culling = False
    gob.data.polygons.foreach_set("use_smooth", [True] * len(gob.data.polygons))
    gob.data.update()
    log(f"shirt bound: {len(gob.data.vertices)} verts")
    return gob


def make_skirt_collider(rig, mesh):
    """Keep skirt bone tips out of the legs and off the floor.

    Without this the knees drive straight through the skirt in the crouch and
    at the apex tuck, and the hem sinks into the ground when the hips drop.
    """
    arm = rig.arm
    A = arm.matrix_world.inverted() @ mesh.matrix_world
    body = [A @ v.co for v in mesh.data.vertices]
    gidx = {g.index: g.name for g in mesh.vertex_groups}

    segs = []
    # the pelvis, so the seat does not push out through the back of the skirt
    hb = arm.data.bones["mixamorig:Hips"]
    prs = []
    for v in mesh.data.vertices:
        if not v.groups:
            continue
        nm = gidx.get(max(v.groups, key=lambda g: g.weight).group)
        if nm not in ("mixamorig:Hips", "jig_glute.L", "jig_glute.R"):
            continue
        d = body[v.index] - hb.head_local
        ax = (hb.tail_local - hb.head_local).normalized()
        prs.append((d - ax * d.dot(ax)).length)
    pelvis_r = (float(np.percentile(prs, 98)) if len(prs) > 8 else 9.0) * 1.22
    segs.append(("mixamorig:Hips", "mixamorig:Spine", pelvis_r))

    for side in ("Left", "Right"):
        for lo, hi, pad in (("UpLeg", "Leg", 1.95), ("Leg", "Foot", 1.70)):
            bname = f"mixamorig:{side}{lo}"
            b = arm.data.bones[bname]
            axis = (b.tail_local - b.head_local).normalized()
            rs = []
            for v in mesh.data.vertices:
                if not v.groups:
                    continue
                if gidx.get(max(v.groups, key=lambda g: g.weight).group) != bname:
                    continue
                d = body[v.index] - b.head_local
                rs.append((d - axis * d.dot(axis)).length)
            r = float(np.percentile(rs, 80)) if len(rs) > 6 else 4.0
            segs.append((bname, f"mixamorig:{side}{hi}", r * pad))
    log("skirt collider radii: " +
        ", ".join(f"{n.replace('mixamorig:','')}={r:.1f}" for n, _, r in segs))

    Mw = arm.matrix_world
    Mwi = Mw.inverted()
    FLOOR = GROUND_Z + 0.004

    def push(p):
        q = p.copy()
        for a, b, r in segs:
            h = arm.pose.bones[a].head
            t = arm.pose.bones[b].head
            ab = t - h
            L2 = ab.length_squared
            if L2 < 1e-9:
                continue
            u = max(0.0, min(1.0, (q - h).dot(ab) / L2))
            c = h + ab * u
            d = q - c
            dl = d.length
            if dl < r:
                if dl < 1e-6:
                    d = Vector((0, 0, 1))
                    dl = 1.0
                q = c + d * (r / dl)
        w = Mw @ q
        if w.z < FLOOR:
            w.z = FLOOR
            q = Mwi @ w
        return q

    return push


# ====================================================================== main
def main():
    global TEXDIR
    argv = sys.argv[sys.argv.index("--") + 1:]
    # outfit=shirt (default) or outfit=dress picks which one is shown; both are
    # built into the file either way, and swapping is just their visibility
    outfit = next((a.split("=", 1)[1] for a in argv if a.startswith("outfit=")), "shirt")
    argv = [a for a in argv if not a.startswith("outfit=")]
    out_path = argv[0]
    TEXDIR = argv[1] if len(argv) > 1 else None

    sc = bpy.context.scene
    arm = bpy.data.objects[ARM_NAME]
    mesh = bpy.data.objects[MESH_NAME]

    for a in bpy.data.actions:
        a.use_fake_user = True          # keep the original mixamo clips in the file

    sc.frame_start, sc.frame_end = F_START, F_LAST
    sc.frame_set(F_START)

    strip_lineart(sc)
    realistic_materials(mesh.data.materials[0].name if mesh.data.materials else "")

    # the old project's duplicate character - out of the viewport too, it was
    # already excluded from renders
    for ob in bpy.data.objects:
        if ob.type in {'MESH', 'ARMATURE'} and ob.hide_render and ob is not mesh:
            ob.hide_viewport = True

    rig = Rig(arm)
    specs = add_jiggle_bones(rig, mesh)
    hair, hair_chains = build_hair(rig, mesh, sc)
    bra = build_bralette(rig, mesh, sc, BRALETTE_FBX)
    dress, skirt_chains = build_dress(rig, mesh, sc, DRESS_FBX)
    if dress is not None and bra is not None:
        # the gown covers the same torso; leaving the bralette on just
        # z-fights through the bodice
        bra.hide_render = bra.hide_viewport = True
        log("bralette hidden (worn under the dress)")
    shirt = build_shirt(rig, mesh, sc, SHIRT_FBX)
    if shirt is not None and dress is not None:
        # alternate outfits over the same torso: show one, keep the other in
        # the file (a viewport-hidden object skips its modifiers, so the
        # swapped-out one costs nothing)
        worn, spare = (shirt, dress) if outfit == "shirt" else (dress, shirt)
        worn.hide_render = worn.hide_viewport = False
        spare.hide_render = spare.hide_viewport = True
        log(f"outfit: {worn.name} shown, {spare.name} kept hidden")
    rig = Rig(arm)                      # refresh: rest matrices now include the new bones

    action = author_jump(rig)
    offset_overlap(action)
    smooth_handles(action)
    _, probes = solve_contacts(rig, mesh, action, sc)
    verify_contacts(rig, probes, sc)

    springs = [dict(name=s["name"], freq=s["freq"], zeta=s["zeta"],
                    gain=s["gain"], along=s["along"]) for s in specs]
    for names in hair_chains:
        for li, bn in enumerate(names):
            fr, ze, ga = HAIR_SPRING[li]
            springs.append(dict(name=bn, freq=fr, zeta=ze, gain=ga, along=0.30,
                                max_swing=0.50, squash=0.0))
    if skirt_chains:
        collide = make_skirt_collider(rig, mesh)
        for names in skirt_chains:
            for li, bn in enumerate(names):
                fr, ze, ga = SKIRT_SPRING[li]
                springs.append(dict(name=bn, freq=fr, zeta=ze, gain=ga, along=0.25,
                                    max_swing=0.45, squash=0.0, collide=collide))
    bake_springs(rig, springs, sc, action)
    improve_deformation([mesh, hair, bra, dress, shirt,
                         bpy.data.objects.get("Hair_Cap")], mesh)
    verify_loop(rig, sc)
    verify_elbows(rig, mesh, sc)
    verify_garment(rig, mesh, bra, sc, 'bralette')
    verify_garment(rig, mesh, dress, sc, 'dress', bodice_only=True)
    verify_garment(rig, mesh, shirt, sc, 'shirt')
    verify_extent([mesh, hair, bra, dress, shirt, bpy.data.objects.get("Hair_Cap")], sc)

    sc.frame_set(F_START)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    pts = [mesh.matrix_world @ Vector(c) for c in ev.bound_box]
    lo = Vector((min(p[i] for p in pts) for i in range(3)))
    hi = Vector((max(p[i] for p in pts) for i in range(3)))
    body_h = (hi - lo).z
    focus = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, GROUND_Z))
    log("standing bounds", tuple(round(v, 3) for v in lo), tuple(round(v, 3) for v in hi))

    realistic_lighting(sc, focus, body_h)

    # camera: 3/4 view, framed to the actual arc the animation sweeps
    lo2 = Vector((1e9, 1e9, 1e9))
    hi2 = Vector((-1e9, -1e9, -1e9))
    shown = [o for o in (mesh, hair, bra) if o is not None]
    for f in range(F_START, F_LAST + 1):
        sc.frame_set(f)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        for ob in shown:
            ev = ob.evaluated_get(dg)
            for c in ev.bound_box:
                w = ob.matrix_world @ Vector(c)
                for i in range(3):
                    lo2[i] = min(lo2[i], w[i])
                    hi2[i] = max(hi2[i], w[i])
    sc.frame_set(F_START)
    arc_ctr = (lo2 + hi2) * 0.5
    arc_h = (hi2 - lo2).z
    log("arc bounds", tuple(round(v, 3) for v in lo2), tuple(round(v, 3) for v in hi2))

    cam = bpy.data.objects.get("Camera")
    if cam is None:
        cd = bpy.data.cameras.new("Camera")
        cam = bpy.data.objects.new("Camera", cd)
        sc.collection.objects.link(cam)
    cam.data.sensor_width = 36
    cam.data.clip_start = 0.01
    cam.location = arc_ctr + Vector((-1.15, -2.55, 0.35)) * body_h
    cam.rotation_euler = (arc_ctr - cam.location).to_track_quat('-Z', 'Y').to_euler()
    dist = (arc_ctr - cam.location).length
    sensor_h = 36.0 * sc.render.resolution_y / sc.render.resolution_x
    cam.data.lens = sensor_h * dist / (arc_h * 1.22)     # 22% margin
    sc.camera = cam
    log(f"camera: lens {cam.data.lens:.1f}mm at {dist:.2f} covering {arc_h*1.22:.2f} units")

    bpy.ops.wm.save_as_mainfile(filepath=out_path)
    log("saved", out_path)


if __name__ == "__main__":
    main()
    print("=== DONE ===")



