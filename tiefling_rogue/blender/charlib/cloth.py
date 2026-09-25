"""Cloth simulation helpers.

Every garment and soft prop is created as a flat/loose "pattern" mesh, given
a Cloth modifier (pinning, shrink-to-fit, pressure, collisions) and stepped
through the simulation frame by frame. The draped result of the last frame is
applied as the final mesh. A copy of each un-simulated pattern, with the same
cloth settings still live, is kept in the excluded "ClothPatterns" collection
so the drape can be re-run or tweaked interactively in Blender.
"""
from dataclasses import dataclass, field

import bmesh
import bpy
import numpy as np

from .util import apply_modifiers, duplicate_object, log, set_smooth


@dataclass
class ClothPreset:
    mass: float = 0.3
    tension: float = 15.0
    compression: float = 15.0
    shear: float = 5.0
    bending: float = 0.5
    air: float = 1.0
    quality: int = 8
    collision_quality: int = 4
    distance: float = 0.004
    friction: float = 5.0
    extra: dict = field(default_factory=dict)


LEATHER = ClothPreset(mass=0.45, tension=45, compression=45, shear=25, bending=6.0, quality=10)
SOFT_LEATHER = ClothPreset(mass=0.35, tension=30, compression=30, shear=15, bending=2.0, quality=10)
STIFF_LEATHER = ClothPreset(mass=0.6, tension=80, compression=80, shear=40, bending=25.0, quality=10)
FABRIC = ClothPreset(mass=0.2, tension=12, compression=12, shear=4, bending=0.3, quality=8)
PAPER = ClothPreset(mass=0.12, tension=60, compression=60, shear=40, bending=1.5, quality=8)


def make_collider(obj, thickness=0.0025, friction=5.0, damping=0.1):
    mod = next((m for m in obj.modifiers if m.type == "COLLISION"), None)
    if mod is None:
        mod = obj.modifiers.new("Collision", "COLLISION")
    col = obj.collision
    col.thickness_outer = thickness
    col.thickness_inner = 0.02
    col.cloth_friction = friction
    col.damping = damping
    if hasattr(col, "use_culling"):
        col.use_culling = False
    return mod


def remove_collider(obj):
    for m in list(obj.modifiers):
        if m.type == "COLLISION":
            obj.modifiers.remove(m)


def set_vertex_group(obj, name, weights):
    vg = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
    weights = np.asarray(weights, dtype=np.float64)
    for w in np.unique(np.round(weights, 3)):
        if w <= 0:
            continue
        idx = np.nonzero(np.abs(np.round(weights, 3) - w) < 1e-6)[0].tolist()
        vg.add(idx, float(w), "REPLACE")
    return vg


def _configure(obj, preset, frames, pin_group, pin_stiffness, shrink, gravity, pressure,
               self_collision, shrink_group=None):
    mod = obj.modifiers.new("Cloth", "CLOTH")
    mod.show_viewport = True
    cs = mod.settings
    cs.quality = preset.quality
    cs.mass = preset.mass
    cs.air_damping = preset.air
    cs.tension_stiffness = preset.tension
    cs.compression_stiffness = preset.compression
    cs.shear_stiffness = preset.shear
    cs.bending_stiffness = preset.bending
    cs.shrink_min = shrink
    if shrink_group:
        cs.vertex_group_shrink = shrink_group
        cs.shrink_max = 0.0
    cs.effector_weights.gravity = gravity
    if pin_group:
        cs.vertex_group_mass = pin_group
        cs.pin_stiffness = pin_stiffness
    if pressure is not None:
        cs.use_pressure = True
        cs.uniform_pressure_force = pressure
        cs.pressure_factor = 1.0
    cc = mod.collision_settings
    cc.use_collision = True
    cc.distance_min = preset.distance
    cc.collision_quality = preset.collision_quality
    cc.friction = preset.friction
    cc.use_self_collision = self_collision
    if self_collision:
        cc.self_distance_min = preset.distance * 0.6
    mod.point_cache.frame_start = 1
    mod.point_cache.frame_end = frames + 1
    for k, v in preset.extra.items():
        setattr(cs, k, v)
    return mod


def simulate(obj, frames=30, preset=FABRIC, pin_group=None, pin_stiffness=1.0, shrink=0.0,
             gravity=1.0, pressure=None, colliders=(), self_collision=False, patterns=None,
             shrink_group=None):
    """Run a cloth simulation on `obj` and apply the final frame."""
    scene = bpy.context.scene
    frames = max(4, int(frames))
    for c in colliders:
        make_collider(c)
    if patterns is not None:
        pat = duplicate_object(obj, obj.name + "_pattern", patterns)
        _configure(pat, preset, frames, pin_group, pin_stiffness, shrink, gravity, pressure,
                   self_collision, shrink_group)
        pat["cloth_colliders"] = ", ".join(c.name for c in colliders)
    _configure(obj, preset, frames, pin_group, pin_stiffness, shrink, gravity, pressure,
               self_collision, shrink_group)
    old_end = scene.frame_end
    scene.frame_end = max(old_end, frames + 1)
    scene.frame_set(1)
    for f in range(2, frames + 2):
        scene.frame_set(f)
    apply_modifiers(obj)
    scene.frame_set(1)
    scene.frame_end = old_end
    set_smooth(obj.data)
    log(f"cloth: {obj.name} simulated {frames} frames ({len(obj.data.vertices)} verts)")
    return obj


def orient_outward(obj, bvh):
    """Flip face winding so normals point away from the body surface."""
    me = obj.data
    score = 0.0
    polys = list(me.polygons)
    for p in polys[:: max(1, len(polys) // 400)]:
        loc, nor, _, _ = bvh.find_nearest(p.center)
        if loc is None:
            continue
        score += np.sign((p.center - loc).dot(p.normal) if (p.center - loc).length > 1e-5 else nor.dot(p.normal))
    if score < 0:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        me.update()


def finish_garment(obj, thickness=0.002, subsurf=1, offset=1.0):
    """Give the draped cloth thickness and smoothness (kept as live modifiers)."""
    sol = obj.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = thickness
    sol.offset = offset
    sol.use_even_offset = False       # even offset explodes on folded cloth
    sol.use_quality_normals = True
    if hasattr(sol, "thickness_clamp"):
        sol.thickness_clamp = 1.0
    if subsurf:
        sub = obj.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = subsurf
        sub.render_levels = subsurf
    return obj
