"""Default scene: studio world, lights, camera and render settings."""
import bpy
from mathutils import Vector

from .util import collection, look_rotation


def set_engine(scene, engine):
    engine = engine.upper()
    candidates = {
        "EEVEE": ["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"],
        "WORKBENCH": ["BLENDER_WORKBENCH"],
        "CYCLES": ["CYCLES"],
    }.get(engine, [engine])
    for name in candidates:
        try:
            scene.render.engine = name
            return name
        except TypeError:
            continue
    raise RuntimeError(f"render engine {engine} not available")


def setup_world(color=(0.93, 0.925, 0.91), strength=1.0, light_strength=0.35):
    """Studio backdrop: `color` as seen by the camera, but only a dim ambient
    (`light_strength`) actually lights the model, so the lights do the shaping."""
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("Studio")
    scene.world = world
    try:
        world.use_nodes = True
    except AttributeError:
        pass
    nt = world.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputWorld")
    cam_bg = nt.nodes.new("ShaderNodeBackground")
    cam_bg.inputs[0].default_value = (*color, 1.0)
    cam_bg.inputs[1].default_value = strength
    amb = nt.nodes.new("ShaderNodeBackground")
    amb.inputs[0].default_value = (*color, 1.0)
    amb.inputs[1].default_value = light_strength
    path = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(amb.outputs[0], mix.inputs[1])
    nt.links.new(cam_bg.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    world.color = color
    return world


def add_area_light(name, col, location, target, energy, size, color=(1, 1, 1)):
    data = bpy.data.lights.get(name) or bpy.data.lights.new(name, "AREA")
    data.energy = energy
    data.size = size
    data.color = color
    obj = bpy.data.objects.get(name) or bpy.data.objects.new(name, data)
    if obj.name not in col.objects:
        col.objects.link(obj)
    obj.location = Vector(location)
    obj.rotation_euler = look_rotation(Vector(target) - Vector(location)).to_euler()
    return obj


def studio_lights(col, center=(0, 0, 0.95), scale=1.0):
    c = Vector(center)
    lights = [
        add_area_light("Key", col, c + Vector((-2.2, -3.0, 1.6)) * scale, c, 130 * scale ** 2, 2.5 * scale),
        add_area_light("Fill", col, c + Vector((2.8, -2.4, 0.4)) * scale, c, 40 * scale ** 2, 3.0 * scale,
                       color=(0.92, 0.95, 1.0)),
        add_area_light("Rim", col, c + Vector((0.8, 3.0, 1.8)) * scale, c, 140 * scale ** 2, 2.0 * scale,
                       color=(1.0, 0.95, 0.9)),
    ]
    return lights


def configure_hair_render(scene):
    """Strand hair drawn as camera-facing strips, subdivided once for smooth waves."""
    for attr, val in (("hair_type", "STRIP"), ("hair_subdiv", 1)):
        if hasattr(scene.render, attr):
            try:
                setattr(scene.render, attr, val)
            except (TypeError, ValueError):
                pass


def configure_viewports(center=(0.0, 0.0, 0.95), distance=3.4):
    """Make the saved 3D views open in Material Preview, framed on the
    character, so shader colours (skin painting, lips, eyes, hair) show as
    soon as the .blend is opened."""
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if space.type != "VIEW_3D":
                    continue
                space.shading.type = "MATERIAL"
                space.shading.color_type = "MATERIAL"
                if space.region_3d is not None:
                    space.region_3d.view_location = center
                    space.region_3d.view_distance = distance


def setup_scene():
    scene = bpy.context.scene
    col = collection("Studio")
    setup_world()
    studio_lights(col)
    cam_data = bpy.data.cameras.get("MainCamera") or bpy.data.cameras.new("MainCamera")
    cam_data.lens = 50
    cam = bpy.data.objects.get("MainCamera") or bpy.data.objects.new("MainCamera", cam_data)
    if cam.name not in col.objects:
        col.objects.link(cam)
    cam.location = Vector((0.0, -5.2, 1.0))
    cam.rotation_euler = look_rotation(Vector((0, 0, 0.95)) - cam.location).to_euler()
    scene.camera = cam
    set_engine(scene, "EEVEE")
    configure_hair_render(scene)
    scene.render.resolution_x = 1080
    scene.render.resolution_y = 1920
    # Standard keeps the palette colours true (AgX/Filmic desaturate them)
    scene.view_settings.view_transform = "Standard"
    scene.display.shading.color_type = "MATERIAL"
    configure_viewports()
    return cam
