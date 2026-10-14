"""
The weapons from ../items/, fitted to the feminine model's hands for Larson's
Game's weapon stances:

  slot          collection                     what it is
  carry_right   CarryRight_C_BattleAxe         the ornate battle axe, 95 cm, two-handed: in the
                                               right fist, the left hand put on the haft by the
                                               actions
  carry_left    CarryLeft_C_Longbow            the medieval recurve bow, 1.30 m, in the left fist,
                                               with a string that draws and an arrow that nocks
  carry_right   CarryRight_D_Crossbow          the crossbow, 85 cm, in the right fist at the
                                               wrist of the stock, with a bolt

The models are the files in ../items/ as they were uploaded (each normalised to
about a unit by the tool that made it); here each is scaled to its real size
and set in the frame of the fist that carries it, like the sword of
feminine_model_wardrobe.py: the axe's haft and the crossbow's stock along the
fist's grip axis (the way a blade leaves it), the bow's handle in the left
fist with its limbs along the grip axis and its string towards the forearm.
Each is weighted 100 % to its hand.

What moves:
  * the bow's string: its own two-segment string (the uploaded one is a
    straight bar, cut out) from tip to tip through a nocking point skinned to
    the bone bow_string - a child of the left hand that the actions slide back
    along the arrow to draw;
  * the arrow (the one that came with the bow, scaled to 76 cm): skinned to
    bow_arrow, which slides with the string and is scaled to nothing while no
    arrow is nocked;
  * the crossbow's bolt (the arrow again, 32 cm): skinned to xbow_bolt, a child
    of the right hand, scaled to nothing once it has been shot.

The materials are renamed (Axe_Tex, Arrow_Tex - the bow's too, as on her -
Crossbow_Tex, Bow_String) so the pixel-art passes know them: fixed colours,
never recoloured.

Usage (on the working file; can be rerun - it rebuilds what it made):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_weapons.py -- [out.blend]
"""

import bpy
import bmesh
import math
import os
import sys
import numpy as np
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_sprite_actions as SA     # noqa: E402
import feminine_model_wardrobe as W            # noqa: E402

ITEMS_DIR = os.path.normpath(os.path.join(HERE, "..", "items"))
SRC = {
    "axe": "ornate fantasy battle axe 3d model/ornate+fantasy+battle+axe+3d+model.obj",
    "bow": "medieval bow 3d model/medieval+bow+3d+model.obj",
    "xbow": "crossbow+3d+model/tripo_convert_ca03d67b-8e8e-469b-b011-7139f2a2d7d8.fbx",
}
COLLECTION = {"axe": "CarryRight_C_BattleAxe", "bow": "CarryLeft_C_Longbow", "xbow": "CarryRight_D_Crossbow"}
U_PER_M = 100.0 / SA.METRES_PER_UNIT           # armature units per metre (100 a world unit, 1.70 m)

# real sizes, metres
AXE_LENGTH = 0.95
AXE_GRIP = 0.36             # the right fist this far up the haft from the butt (the left goes below)
BOW_LENGTH = 1.30           # tip to tip
ARROW_LENGTH = 0.76
ARROW_REST = 0.035          # the arrow passes this far above the bow hand's grip centre
XBOW_LENGTH = 0.85          # butt to stirrup
XBOW_GRIP = 0.40            # the right fist this far from the butt, at the wrist of the stock
BOLT_LENGTH = 0.32
STRING_RADIUS = 0.0015

# bones the weapons add to the armature: name -> parent
BONES = {"bow_string": "mixamorig:LeftHand", "bow_arrow": "mixamorig:LeftHand",
         "xbow_bolt": "mixamorig:RightHand"}


def log(*a):
    print("[weapons]", *a, flush=True)


# ================================================================== import
def load(key):
    """The uploaded model as one mesh object with its transform applied."""
    path = os.path.join(ITEMS_DIR, SRC[key])
    before = set(bpy.data.objects)
    if path.endswith(".obj"):
        bpy.ops.wm.obj_import(filepath=path)
    else:
        bpy.ops.import_scene.fbx(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == 'MESH']
    for o in meshes:
        o.data.transform(o.matrix_world)
        o.parent = None
        o.matrix_world = Matrix.Identity(4)
    for o in new:
        if o.type != 'MESH':
            bpy.data.objects.remove(o, do_unlink=True)
    ob = meshes[0]
    if len(meshes) > 1:
        ctx = {"active_object": ob, "selected_editable_objects": meshes}
        with bpy.context.temp_override(**ctx):
            bpy.ops.object.join()
    for img in bpy.data.images:
        if img.filepath and not img.filepath.startswith("//"):
            try:
                img.filepath = bpy.path.relpath(img.filepath)
            except ValueError:
                pass
    return ob


def points(ob):
    return np.array([tuple(v.co) for v in ob.data.vertices])


def islands(me):
    """Vertex index lists of the mesh's connected pieces."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    seen, out = set(), []
    for v in bm.verts:
        if v.index in seen:
            continue
        stack, comp = [v], []
        seen.add(v.index)
        while stack:
            x = stack.pop()
            comp.append(x.index)
            for e in x.link_edges:
                y = e.other_vert(x)
                if y.index not in seen:
                    seen.add(y.index)
                    stack.append(y)
        out.append(comp)
    bm.free()
    return out


def split_off(ob, verts, name):
    """A new object of the given vertices' faces, those faces taken out of `ob`."""
    keep = set(verts)
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    part = bm.copy()
    part.verts.ensure_lookup_table()
    bmesh.ops.delete(part, geom=[v for v in part.verts if v.index not in keep], context='VERTS')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index in keep], context='VERTS')
    bm.to_mesh(me)
    me.update()
    bm.free()
    pm = bpy.data.meshes.new(name)
    part.to_mesh(pm)
    part.free()
    for m in me.materials:
        pm.materials.append(m)
    o = bpy.data.objects.new(name, pm)
    bpy.context.scene.collection.objects.link(o)
    return o


def delete_verts(ob, verts):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in verts], context='VERTS')
    bm.to_mesh(ob.data)
    ob.data.update()
    bm.free()


def place(ob, M):
    """Mesh coordinates through M (into the armature's rest space)."""
    ob.data.transform(M)
    ob.data.update()


def rename_material(ob, name):
    for i, m in enumerate(ob.data.materials):
        if m is None:
            continue
        if name in bpy.data.materials and bpy.data.materials[name] is not m:
            ob.data.materials[i] = bpy.data.materials[name]
        else:
            m.name = name


def adopt(fr, ob, coll, name, groups):
    """Hand the object to the armature the way feminine_model_wardrobe.py's items are."""
    ob.name = name
    ob.data.name = name
    for c in list(ob.users_collection):
        c.objects.unlink(ob)
    coll.objects.link(ob)
    ob.parent = fr.arm
    ob.matrix_world = fr.arm.matrix_world.copy()
    ob.vertex_groups.clear()
    for gname, idx in groups.items():
        g = ob.vertex_groups.new(name=gname)
        g.add(idx if idx is not None else list(range(len(ob.data.vertices))), 1.0, 'REPLACE')
    mod = ob.modifiers.new("Armature", 'ARMATURE')
    mod.object = fr.arm
    mod.use_deform_preserve_volume = False
    for p in ob.data.polygons:
        p.use_smooth = True
    return ob


def collection(name):
    root = bpy.data.collections.get(W.ROOT)
    c = bpy.data.collections.get(name)
    if c is not None:
        for o in list(c.objects):
            me = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            if me is not None and me.users == 0:
                bpy.data.meshes.remove(me)
    else:
        c = bpy.data.collections.new(name)
        root.children.link(c)
    return c


def frame(origin, axis, up):
    """Rows: x = up x axis, y = up (made square to the axis), z = axis; at origin."""
    z = axis.normalized()
    y = (up - z * up.dot(z)).normalized()
    x = y.cross(z)
    return W.frame_matrix(origin, x, y, z)


# ================================================================== bones
def add_bones(fr, spots):
    """The weapon bones, each at spots[name] = (head, direction) in rest space."""
    arm = fr.arm
    vl = bpy.context.view_layer
    prev = vl.objects.active
    hidden = arm.hide_viewport
    arm.hide_viewport = False
    arm.hide_set(False)
    vl.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.data.edit_bones
    for name, parent in BONES.items():
        if name in eb:
            eb.remove(eb[name])
        head, d = spots[name]
        b = eb.new(name)
        b.head = head
        b.tail = head + d.normalized() * 4.0
        b.roll = 0.0
        b.parent = eb[parent]
        b.use_connect = False
        b.use_deform = True
    bpy.ops.object.mode_set(mode='OBJECT')
    vl.objects.active = prev
    arm.hide_viewport = hidden
    for name in BONES:
        pb = arm.pose.bones[name]
        pb.rotation_mode = 'QUATERNION'
    log("bones: " + ", ".join(f"{n} under {p}" for n, p in BONES.items()))


# ================================================================== the axe
def build_axe(fr, grips):
    ob = load("axe")
    P = points(ob)
    # the haft runs along +Z, butt at the bottom; the blade on the -Y side of the head
    z0, z1 = P[:, 2].min(), P[:, 2].max()
    haft = P[(P[:, 2] < z0 + 0.6 * (z1 - z0)) & (P[:, 2] > z0 + 0.15 * (z1 - z0))]
    cx, cy = float(np.median(haft[:, 0])), float(np.median(haft[:, 1]))
    head = P[P[:, 2] > z0 + 0.5 * (z1 - z0)]
    blade_side = -1.0 if (head[:, 1] < cy - 0.1).sum() >= (head[:, 1] > cy + 0.1).sum() else 1.0
    s = AXE_LENGTH * U_PER_M / (z1 - z0)
    grip = Vector((cx, cy, z0 + AXE_GRIP / AXE_LENGTH * (z1 - z0)))
    src = frame(grip, Vector((0, 0, 1)), Vector((0, blade_side, 0)))
    g = grips["r"]
    blade = g["blade"].normalized()
    dst = frame(g["centre"], blade, g["hdir"])           # the edge leads with the knuckles
    place(ob, dst @ Matrix.Scale(s, 4) @ src.inverted())
    rename_material(ob, "Axe_Tex")
    coll = collection(COLLECTION["axe"])
    adopt(fr, ob, coll, "BattleAxe", {"mixamorig:RightHand": None})
    log(f"battle axe: {len(ob.data.vertices)} vertices, {AXE_LENGTH} m, the right fist "
        f"{AXE_GRIP} m up the haft, the blade on the model's {'-' if blade_side < 0 else '+'}Y")
    return ob


# ================================================================== the bow
def build_bow(fr, grips):
    ob = load("bow")
    P = points(ob)
    pieces = islands(ob.data)
    # the arrow: the long thin pieces lying off to one side of the bow, and what is on them
    big = max(pieces, key=len)
    Pb = P[big]
    side = 1.0 if P[:, 0].max() - Pb[:, 0].max() > Pb[:, 0].min() - P[:, 0].min() else -1.0
    arrow_v = [i for comp in pieces if comp is not big
               for i in comp if (P[i, 0] - Pb[:, 0].mean()) * side > 0.12]
    arrow = split_off(ob, arrow_v, "Arrow")
    P = points(ob)
    # the bow's own frame: limbs along Y; the handle is the thick middle; the
    # string is the straight bar between the tips, farthest from the handle
    y0, y1 = P[:, 1].min(), P[:, 1].max()
    ymid = 0.5 * (y0 + y1)
    hand = P[np.abs(P[:, 1] - ymid) < 0.06 * (y1 - y0)]
    tips = [P[P[:, 1] > y1 - 0.02 * (y1 - y0)].mean(0), P[P[:, 1] < y0 + 0.02 * (y1 - y0)].mean(0)]
    t0, t1 = Vector(tips[0]), Vector(tips[1])
    # the string: vertices near the line between the tips, away from the tips
    line = (t1 - t0).normalized()
    near = []
    for i, p in enumerate(P):
        q = Vector(p) - t0
        along = q.dot(line)
        if 0.06 * (t1 - t0).length < along < 0.94 * (t1 - t0).length and (q - line * along).length < 0.012:
            near.append(i)
    smid = Vector(P[near].mean(0)) if near else (t0 + t1) / 2
    # the handle's centre: the middle of the bow's cross-section away from the string
    hmask = [(Vector(p) - smid).length > 0.08 for p in hand]
    hc = Vector(hand[np.array(hmask)].mean(0))
    to_string = smid - hc
    to_string = to_string - line * to_string.dot(line)
    brace = to_string.length
    delete_verts(ob, near)
    s = BOW_LENGTH * U_PER_M / (t1 - t0).length
    up = Vector((0, 1.0, 0)) if t0.y > t1.y else Vector((0, -1.0, 0))
    src = frame(hc, up, -to_string)                       # axis = limbs up; "up" = towards the target
    g = grips["l"]
    dst = frame(g["centre"], g["blade"], g["hdir"])       # limbs along the grip axis, the back of the bow
    M = dst @ Matrix.Scale(s, 4) @ src.inverted()         #   leading with the knuckles
    place(ob, M)
    rename_material(ob, "Bow_Tex")
    coll = collection(COLLECTION["bow"])
    adopt(fr, ob, coll, "Longbow", {"mixamorig:LeftHand": None})
    # the string: tip -> nocking point -> tip, a thin tube; the middle ring on bow_string
    tip_a, tip_b = M @ t0, M @ t1
    axis_up = (M.to_3x3() @ up).normalized()
    arrow_dir = (M.to_3x3() @ -to_string).normalized()     # towards the target
    nock = M @ (hc + to_string) + axis_up * (ARROW_REST * U_PER_M)
    string = string_tube("BowString", [tip_a, nock, tip_b], STRING_RADIUS * U_PER_M)
    if "Bow_String" not in bpy.data.materials:
        W.material("Bow_String", (0.78, 0.72, 0.58), 0.6)
    string.data.materials.append(bpy.data.materials["Bow_String"])
    n_ring = len(string.data.vertices) // 3
    adopt(fr, string, coll, "BowString", {"mixamorig:LeftHand": list(range(n_ring)) + list(range(2 * n_ring, 3 * n_ring)),
                                          "bow_string": list(range(n_ring, 2 * n_ring))})
    # the arrow: tip forwards along arrow_dir, nock on the nocking point
    Pa = points(arrow)
    a_axis = Vector((0, 1.0, 0))
    ay0, ay1 = Pa[:, 1].min(), Pa[:, 1].max()
    heads = Pa[Pa[:, 1] < ay0 + 0.1 * (ay1 - ay0)]
    tails = Pa[Pa[:, 1] > ay1 - 0.1 * (ay1 - ay0)]
    head_end = ay0 if np.ptp(heads[:, 0]) + np.ptp(heads[:, 2]) < np.ptp(tails[:, 0]) + np.ptp(tails[:, 2]) else ay1
    # (the fletching is the wide end; the head is the narrow one)
    tip_y, nock_y = (ay0, ay1) if head_end == ay0 else (ay1, ay0)
    cxz = Pa[:, [0, 2]].mean(0)
    a_nock = Vector((cxz[0], nock_y, cxz[1]))
    a_dir = Vector((0, 1.0 if tip_y > nock_y else -1.0, 0))
    sa = ARROW_LENGTH * U_PER_M / (ay1 - ay0)
    src_a = frame(a_nock, a_dir, Vector((1.0, 0, 0)))
    dst_a = frame(nock, arrow_dir, axis_up)
    Ma = dst_a @ Matrix.Scale(sa, 4) @ src_a.inverted()
    bolt = arrow.copy()
    bolt.data = arrow.data.copy()
    bpy.context.scene.collection.objects.link(bolt)
    place(arrow, Ma)
    rename_material(arrow, "Arrow_Tex")
    # as hers: the bow and its arrow came with one material, which her run
    # named Bow_Tex for the bow and then Arrow_Tex for the arrow - so her bow is
    # drawn as the arrow's wood, in one colour. Here, run on a file that has
    # her Arrow_Tex already, the arrow took that one and the bow kept its own:
    # the bow is given the arrow's, so his is drawn as hers is
    for i in range(len(ob.data.materials)):
        ob.data.materials[i] = arrow.data.materials[0]
    adopt(fr, arrow, coll, "Arrow", {"bow_arrow": None})
    log(f"bow: {len(ob.data.vertices)} vertices, {BOW_LENGTH} m tip to tip, brace "
        f"{brace * s / U_PER_M * 100:.0f} cm; string cut out ({len(near)} vertices) and made anew; "
        f"arrow {ARROW_LENGTH} m on the nocking point")
    return ob, dict(nock=nock, arrow_dir=arrow_dir, up=axis_up, bolt=bolt,
                    bolt_src=(src_a, (ay1 - ay0)))


def string_tube(name, pts, r, n=6):
    """A thin tube through pts: one ring of n vertices at each point."""
    verts, faces = [], []
    for k, p in enumerate(pts):
        d = (pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)]).normalized()
        a = d.orthogonal().normalized()
        b = d.cross(a)
        for i in range(n):
            t = 2 * math.pi * i / n
            verts.append(p + (a * math.cos(t) + b * math.sin(t)) * r)
    for k in range(len(pts) - 1):
        for i in range(n):
            j = (i + 1) % n
            faces.append((k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i))
    me = W.mesh_from(name, verts, faces)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


# ================================================================== the crossbow
def build_crossbow(fr, grips, bolt, bolt_src):
    ob = load("xbow")
    P = points(ob)
    # the stock runs from the butt (-Z) to the stirrup (+Z), leaning a little in X;
    # its top - where the string crosses it - is the +X side (the trigger hangs at -X)
    z0, z1 = P[:, 2].min(), P[:, 2].max()
    lo = P[P[:, 2] < z0 + 0.06 * (z1 - z0)]
    hi = P[(P[:, 2] > z0 + 0.55 * (z1 - z0)) & (P[:, 2] < z0 + 0.7 * (z1 - z0)) & (np.abs(P[:, 1]) < 0.03)]
    butt = Vector(lo.mean(0))
    fore = Vector(hi.mean(0))
    axis = (fore - butt).normalized()
    length = (z1 - z0) / max(axis.z, 1e-3)
    top = Vector((1.0, 0, 0))
    grip = butt + axis * (XBOW_GRIP / XBOW_LENGTH * length)
    s = XBOW_LENGTH * U_PER_M / length
    src = frame(grip, axis, top)
    g = grips["r"]
    dst = frame(g["centre"], g["blade"], -g["hdir"])      # the top away from the knuckles
    M = dst @ Matrix.Scale(s, 4) @ src.inverted()
    place(ob, M)
    rename_material(ob, "Crossbow_Tex")
    coll = collection(COLLECTION["xbow"])
    adopt(fr, ob, coll, "Crossbow", {"mixamorig:RightHand": None})
    # the bolt sits in the groove on top, its nock where the string crosses the stock
    tips = P[np.abs(P[:, 1]) > 0.9 * np.abs(P[:, 1]).max()]
    string_z = float(tips[:, 2].mean())
    on_axis = butt + axis * ((string_z - butt.z) / axis.z)
    stock_top = P[(np.abs(P[:, 2] - string_z) < 0.03) & (np.abs(P[:, 1]) < 0.02)]
    lift = float(((stock_top - np.array(on_axis)) @ np.array(top)).max()) if len(stock_top) else 0.02
    nock = M @ (on_axis + top * (lift + 0.004))
    fwd = (M.to_3x3() @ axis).normalized()
    up = (M.to_3x3() @ top).normalized()
    src_a, alen = bolt_src
    sb = BOLT_LENGTH * U_PER_M / alen
    Mb = frame(nock, fwd, up) @ Matrix.Scale(sb, 4) @ src_a.inverted()
    place(bolt, Mb)
    rename_material(bolt, "Arrow_Tex")
    adopt(fr, bolt, coll, "Bolt", {"xbow_bolt": None})
    log(f"crossbow: {len(ob.data.vertices)} vertices, {XBOW_LENGTH} m, the right fist "
        f"{XBOW_GRIP} m from the butt; bolt {BOLT_LENGTH} m in the groove")
    return ob, dict(nock=nock, fwd=fwd, up=up)


# ================================================================== main
def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = next((a for a in argv if a.endswith(".blend")), None)
    # the weapon moves' second version (step 3b, masculine_model_armed.py) moved the axe and the
    # crossbow onto bones of their own and keyed every action in their frames;
    # fitting the weapons to the fist again would leave those bones moving
    # nothing, and the armed script cannot move the weapons back onto them
    bones = [b for b in ("axe_haft", "xbow_stock") if b in bpy.data.objects[SA.ARM_NAME].data.bones]
    if bones:
        raise RuntimeError(
            f"this working file has the weapon bones of step 3b ({', '.join(bones)}): "
            "fit the weapons on a file from before it (git history), then run that step again")
    fr = W.Frames()
    grips, sk, ref, hands = W.posed_grip(fr)
    axe = build_axe(fr, grips)
    bow, bow_info = build_bow(fr, grips)
    xbow, xb_info = build_crossbow(fr, grips, bow_info["bolt"], bow_info["bolt_src"])
    back = -bow_info["arrow_dir"]
    add_bones(fr, {"bow_string": (bow_info["nock"], back), "bow_arrow": (bow_info["nock"], back),
                   "xbow_bolt": (xb_info["nock"], -xb_info["fwd"])})
    for o in (axe, bow, xbow):
        o.hide_render = False
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
