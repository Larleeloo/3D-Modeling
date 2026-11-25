"""
The shields for the feminine model (and, run by masculine_model_shields.py,
for the masculine one): eleven more beside the round shield, so that Larson's
Game has twelve kinds - each held on the back of the left forearm exactly
where the round shield is (feminine_model_wardrobe.build_shield), skinned to
the forearm like it, so it follows the arm through every state the round
shield is drawn in (the sword-and-shield stance's, and the dodges'). Their
shapes are shield_shapes.py's (what each one is, its materials); this script
puts them on the body.

  slot          item             object          collection
  carry_left    buckler          Buckler         CarryLeft_C_Buckler
                wicker_shield    WickerShield    CarryLeft_D_WickerShield
                targe            Targe           CarryLeft_E_Targe
                heater_shield    HeaterShield    CarryLeft_F_HeaterShield
                kite_shield      KiteShield      CarryLeft_G_KiteShield
                spiked_shield    SpikedShield    CarryLeft_H_SpikedShield
                tower_shield     TowerShield     CarryLeft_I_TowerShield
                gear_shield      GearShield      CarryLeft_J_GearShield
                lantern_shield   LanternShield   CarryLeft_K_LanternShield
                crystal_aegis    CrystalAegis    CarryLeft_L_CrystalAegis
                mirror_shield    MirrorShield    CarryLeft_M_MirrorShield

Only the left hand's are made: a left-handed character's shield (in the right
hand) is drawn from the left hand's sheets turned round, as the one-handed
weapons' other hand is (Larson's Game's SpriteLibrary.source).

How each is placed: the round shield's own mesh says where its frame is -
its centre (the middle of its rim), the way across it (the forearm's way)
and out of its face - in the armature's rest space, so the masculine model's
round shield (moved onto him by masculine_model_transfer.py) places his.
A shield's top (shield_shapes' +u) is the side of the round shield's frame
that is up while she carries it and holds it up (its -X: measured on her
idle, walk, attack and shield_ready poses).

Usage (on the working file; can be rerun, items= rebuilds only those):
  tools/run_in_blender.sh generic_feminine_model.blend feminine_model_shields LOG \\
      [out.blend] [items=buckler,kite_shield]
"""

import bpy
import bmesh
import importlib
import os
import sys
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
FEMININE = os.path.join(os.path.dirname(HERE), "generic_feminine_model")
if FEMININE not in sys.path:
    sys.path.append(FEMININE)
import feminine_model_wardrobe as W     # noqa: E402  (materials, the wardrobe's root collection)
import shield_shapes as SS              # noqa: E402

# key: (object, collection) - the objects as the sprite scripts list them
TABLE = {
    "buckler": ("Buckler", "CarryLeft_C_Buckler"),
    "wicker_shield": ("WickerShield", "CarryLeft_D_WickerShield"),
    "targe": ("Targe", "CarryLeft_E_Targe"),
    "heater_shield": ("HeaterShield", "CarryLeft_F_HeaterShield"),
    "kite_shield": ("KiteShield", "CarryLeft_G_KiteShield"),
    "spiked_shield": ("SpikedShield", "CarryLeft_H_SpikedShield"),
    "tower_shield": ("TowerShield", "CarryLeft_I_TowerShield"),
    "gear_shield": ("GearShield", "CarryLeft_J_GearShield"),
    "lantern_shield": ("LanternShield", "CarryLeft_K_LanternShield"),
    "crystal_aegis": ("CrystalAegis", "CarryLeft_L_CrystalAegis"),
    "mirror_shield": ("MirrorShield", "CarryLeft_M_MirrorShield"),
}
assert list(TABLE) == SS.KEYS
ITEMS = list(TABLE)
SPRITE = {k: f"carry_left/{k}" for k in ITEMS}
# the round shield's mesh (feminine_model_wardrobe.build_shield): its rim's
# outer ring of the face, 64 vertices from this index - the first at the
# frame's +X, the 17th at its +Y - then the back's ring and its centre
RIM_RING, RING_N, BACK_CENTRE, FACE_TOP = 640, 64, 768, 0


def log(*a):
    print("[shields]", *a, flush=True)


def materials():
    out = {}
    for key, mats in SS.MATERIALS.items():
        for name, colour, rough, opts in mats:
            o = dict(opts)
            glow = o.pop("emission", 0.0)
            m = W.material(name, colour, rough, **o)
            if glow:
                bs = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
                if bs is not None:
                    if "Emission Color" in bs.inputs:
                        bs.inputs["Emission Color"].default_value = (*colour, 1.0)
                    if "Emission Strength" in bs.inputs:
                        bs.inputs["Emission Strength"].default_value = glow
            out[name] = m
    return out


def round_frame(rs):
    """(centre, up, across, out, scale): the round shield's frame in its
    mesh's space - shield_shapes' +u, +v and +w as vectors, and the length
    of its radius."""
    v = rs.data.vertices
    ring = [v[RIM_RING + i].co.copy() for i in range(RING_N)]
    c = sum(ring, Vector()) / RING_N
    x = v[RIM_RING].co - c
    y = v[RIM_RING + RING_N // 4].co - c
    scale = x.length
    out = (v[FACE_TOP].co - v[BACK_CENTRE].co).normalized()
    # (the across and out of the face square to each other, whatever the mesh's rounding)
    across = (y - out * y.dot(out)).normalized()
    up = -(x - out * x.dot(out) - across * x.dot(across)).normalized()
    return c, up, across, out, scale


def collection_for(key):
    root = bpy.data.collections.get(W.ROOT)
    if root is None:
        root = bpy.data.collections.new(W.ROOT)
        bpy.context.scene.collection.children.link(root)
    name = TABLE[key][1]
    old = bpy.data.collections.get(name)
    if old is not None:
        for ob in list(old.objects):
            me = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if me is not None and me.users == 0 and isinstance(me, bpy.types.Mesh):
                bpy.data.meshes.remove(me)
        bpy.data.collections.remove(old)
    c = bpy.data.collections.new(name)
    root.children.link(c)
    return c


def build(key, rs, frame, mats):
    """Shield `key` as an object made like the round shield `rs`: its parent,
    place, armature and bevel, all of it on the forearm."""
    c, up, across, out, s = frame
    verts, faces, mat_idx, flat = [], [], [], []
    names = []
    for (vs, fs, m, fl) in SS.build(key):
        if m not in names:
            names.append(m)
        base = len(verts)
        verts += [c + (up * u + across * vv + out * w) * s for (u, vv, w) in vs]
        faces += [tuple(i + base for i in f) for f in fs]
        mat_idx += [names.index(m)] * len(fs)
        flat += [fl] * len(fs)
    obj_name = TABLE[key][0]
    me = bpy.data.meshes.new(obj_name)
    me.from_pydata([tuple(p) for p in verts], [], faces)
    me.update()
    for m in names:
        me.materials.append(mats[m])
    for p, k, fl in zip(me.polygons, mat_idx, flat):
        p.material_index = k
        p.use_smooth = not fl
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5 * s)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(obj_name, me)
    collection_for(key).objects.link(ob)
    ob.parent = rs.parent
    ob.matrix_parent_inverse = rs.matrix_parent_inverse.copy()
    ob.matrix_basis = rs.matrix_basis.copy()
    for g in rs.vertex_groups:
        ng = ob.vertex_groups.new(name=g.name)
        ng.add(list(range(len(me.vertices))), 1.0, 'REPLACE')
    for m in rs.modifiers:
        nm = ob.modifiers.new(m.name, m.type)
        for attr in ("object", "use_deform_preserve_volume", "use_vertex_groups", "width", "segments",
                     "limit_method", "angle_limit"):
            if hasattr(m, attr):
                try:
                    setattr(nm, attr, getattr(m, attr))
                except (AttributeError, TypeError):
                    pass
    for a in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
              "visible_volume_scatter", "visible_shadow"):
        if hasattr(rs, a):
            setattr(ob, a, getattr(rs, a))
    log(f"{key}: {len(me.vertices)} vertices, {len(names)} materials, "
        f"{len(ob.vertex_groups)} group(s) {[g.name for g in ob.vertex_groups]}")
    return ob


def setup(prefix):
    SA = importlib.import_module(f"{prefix}_sprite_actions")
    W.ARM_NAME, W.MESH_NAME = SA.ARM_NAME, SA.MESH_NAME


def main(prefix="feminine_model"):
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    only, out = None, None
    for a in argv:
        if a.startswith("items="):
            only = [s for s in a.split("=", 1)[1].split(",") if s]
        elif a.endswith(".blend"):
            out = a
    setup(prefix)
    rs = bpy.data.objects["RoundShield"]
    frame = round_frame(rs)
    c, up, across, out_, s = frame
    log("round shield frame: centre", tuple(round(x, 2) for x in c), "up", tuple(round(x, 3) for x in up),
        "across", tuple(round(x, 3) for x in across), "out", tuple(round(x, 3) for x in out_), "radius", round(s, 3))
    mats = materials()
    for key in ITEMS:
        if only and key not in only:
            continue
        build(key, rs, frame, mats)
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
