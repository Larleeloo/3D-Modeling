"""Principled-BSDF materials with light procedural detail.

Every material also sets `diffuse_color` so Workbench (solid) renders and the
viewport show the palette colour.
"""
import bpy

from .config import EXTRA, PALETTE


def _input(node, names):
    for n in names:
        if n in node.inputs:
            return node.inputs[n]
    return None


def _set(node, names, value):
    sock = _input(node, names if isinstance(names, (list, tuple)) else [names])
    if sock is not None:
        try:
            sock.default_value = value
        except (TypeError, ValueError):
            pass
    return sock


def _new_material(name):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    return mat, nt, bsdf


def _bump(nt, bsdf, scale=60.0, strength=0.15, detail=6.0, distance=0.002, coord="Object"):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-800, -200)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-600, -200)
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = detail
    nt.links.new(tc.outputs[coord], noise.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-300, -250)
    bump.inputs["Strength"].default_value = strength
    if "Distance" in bump.inputs:
        bump.inputs["Distance"].default_value = distance
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return noise


def principled(name, color, roughness=0.5, metallic=0.0, bump=0.0, bump_scale=60.0,
               specular=0.5, subsurface=0.0, transmission=0.0, alpha=1.0, emission=None,
               emission_strength=0.0, sheen=0.0):
    mat, nt, bsdf = _new_material(name)
    _set(bsdf, "Base Color", color)
    _set(bsdf, "Roughness", roughness)
    _set(bsdf, "Metallic", metallic)
    _set(bsdf, ["Specular IOR Level", "Specular"], specular)
    if subsurface:
        _set(bsdf, ["Subsurface Weight", "Subsurface"], subsurface)
        _set(bsdf, "Subsurface Radius", (1.0, 0.35, 0.25))
        _set(bsdf, "Subsurface Scale", 0.006)
    if transmission:
        _set(bsdf, ["Transmission Weight", "Transmission"], transmission)
        _set(bsdf, "IOR", 1.45)
    if sheen:
        _set(bsdf, ["Sheen Weight", "Sheen"], sheen)
    if emission is not None:
        _set(bsdf, ["Emission Color", "Emission"], emission)
        _set(bsdf, "Emission Strength", emission_strength)
    if alpha < 1.0:
        _set(bsdf, "Alpha", alpha)
        for attr, val in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
            if hasattr(mat, attr):
                try:
                    setattr(mat, attr, val)
                    break
                except TypeError:
                    pass
    if bump:
        _bump(nt, bsdf, scale=bump_scale, strength=bump)
    mat.diffuse_color = color
    mat.roughness = roughness
    mat.metallic = metallic
    return mat


def skin_material():
    mat = principled("Skin", PALETTE["skin"], roughness=0.48, subsurface=0.12, bump=0.05, bump_scale=900)
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    attr = nt.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "SkinColor"
    attr.location = (-400, 200)
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def eye_material():
    """Sclera / hazel-green iris / pupil from object space (-Y is the gaze)."""
    from .head import EYE_R
    mat, nt, bsdf = _new_material("Eye")
    _set(bsdf, "Roughness", 0.08)
    _set(bsdf, ["Coat Weight", "Clearcoat"], 1.0)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    norm = nt.nodes.new("ShaderNodeMath")
    norm.operation = "MULTIPLY"
    norm.inputs[1].default_value = -1.0 / EYE_R
    nt.links.new(sep.outputs["Y"], norm.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.interpolation = "EASE"
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.80, 0.76, 0.74, 1)
    cr.elements[1].position = 0.812
    cr.elements[1].color = (0.78, 0.73, 0.70, 1)
    # hazel-green iris: dark limbal ring, green body, golden-brown ring round the pupil
    for pos, c in ((0.832, (0.04, 0.05, 0.02, 1)), (0.848, EXTRA["iris"]), (0.93, (0.30, 0.36, 0.13, 1)),
                   (0.955, (0.36, 0.24, 0.08, 1)), (0.966, (0.02, 0.02, 0.02, 1)), (1.0, (0.0, 0.0, 0.0, 1))):
        cr.elements.new(pos).color = c
    nt.links.new(norm.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    mat.diffuse_color = (0.85, 0.82, 0.8, 1)
    return mat


def horn_material():
    mat = principled("Horn", PALETTE["horn"], roughness=0.38, bump=0.25, bump_scale=140)
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    # darker, glossier tips using the stored 'HornUV' v coordinate (0 base -> 1 tip)
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "HornUV"
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = PALETTE["horn"]
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.25, 0.05, 0.06, 1.0)
    ramp.color_ramp.elements.new(0.6).color = (0.52, 0.16, 0.17, 1)
    nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def build_materials():
    m = {}
    m["skin"] = skin_material()
    m["eye"] = eye_material()
    m["horn"] = horn_material()
    m["hair"] = principled("Hair", PALETTE["hair"], roughness=0.55, specular=0.3, bump=0.3, bump_scale=300)
    m["brow"] = principled("Eyebrow", (0.045, 0.024, 0.017, 1), roughness=0.7)
    m["leather_dark"] = principled("Leather_Dark", PALETTE["leather_dark"], roughness=0.62, bump=0.35, bump_scale=180)
    m["leather_taupe"] = principled("Leather_Taupe", PALETTE["leather_taupe"], roughness=0.66, bump=0.35, bump_scale=180)
    m["leather_boot"] = principled("Leather_Boot", EXTRA["leather_boot"], roughness=0.55, bump=0.35, bump_scale=160)
    m["leather_belt"] = principled("Leather_Belt", EXTRA["leather_belt"], roughness=0.5, bump=0.3, bump_scale=160)
    m["leather_pack"] = principled("Leather_Pack", EXTRA["leather_pack"], roughness=0.52, bump=0.35, bump_scale=120)
    m["lace"] = principled("Lace", EXTRA["lace"], roughness=0.7)
    m["sole"] = principled("Sole", (0.03, 0.022, 0.018, 1), roughness=0.8, bump=0.2, bump_scale=300)
    m["brass"] = principled("Brass", EXTRA["brass"], roughness=0.3, metallic=1.0, bump=0.1, bump_scale=200)
    m["steel"] = principled("Steel", EXTRA["steel"], roughness=0.22, metallic=1.0)
    m["dark_iron"] = principled("DarkIron", (0.05, 0.05, 0.055, 1), roughness=0.4, metallic=1.0, bump=0.2)
    m["glass"] = principled("Glass", (0.9, 0.95, 0.92, 1), roughness=0.05, transmission=1.0, alpha=0.3)
    m["potion"] = principled("Potion", EXTRA["potion"], roughness=0.1, transmission=0.6, subsurface=0.3)
    m["paper"] = principled("Paper", EXTRA["paper"], roughness=0.85, bump=0.2, bump_scale=90)
    m["cloth_red"] = principled("Cloth_Red", EXTRA["cloth_red"], roughness=0.8, sheen=0.5, bump=0.1, bump_scale=400)
    m["blanket"] = principled("Blanket", EXTRA["blanket"], roughness=0.9, sheen=0.5, bump=0.2, bump_scale=300)
    m["canvas"] = principled("Canvas", EXTRA["canvas"], roughness=0.85, sheen=0.3, bump=0.2, bump_scale=350)
    m["olive"] = principled("Cloth_Olive", PALETTE["olive"], roughness=0.85, sheen=0.3, bump=0.2, bump_scale=350)
    m["wood"] = principled("Wood", EXTRA["wood"], roughness=0.6, bump=0.2, bump_scale=40)
    m["cork"] = principled("Cork", (0.45, 0.30, 0.17, 1), roughness=0.9, bump=0.3, bump_scale=300)
    m["flame"] = principled("Flame", EXTRA["flame"], roughness=1.0, emission=EXTRA["flame"], emission_strength=12.0)
    m["horn_cup"] = principled("DrinkingHorn", EXTRA["horn_cup"], roughness=0.35, bump=0.1)
    m["mannequin"] = principled("Mannequin", PALETTE["grey"], roughness=0.7)
    return m
