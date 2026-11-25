"""
The items of Larson's Game as 128-pixel pixel art that turns in place: every
weapon drawn from the game's three heights - from the side, at 45 degrees and
from above - turning once round in 32 frames, for the item lying in the world
(hovering over its shadow, in the halo of its rarity) and for its icon in the
inventory.

Two steps, like the chest (ornate_treasure_chest/ornate_chest_sprites.py), so
the drawing can change without rendering again:

    passes   (needs Blender)  set the item up as it turns and render, for every
                              height and every frame, where on the item each
                              pixel is, its normal and its colour, into a cache
    draw     (numpy, Pillow)  draw the sheets from the cache: the item's parts
                              (a blade, a handle...) as flat materials, cel
                              shaded in three bands and a glint, with line art,
                              in the art's 128-colour palette

    python item_spin_sprites.py passes /tmp/spin_cache [items=sword,battle_axe] [frames=32] \\
        [models=/path/to/generic_feminine_model]
    python item_spin_sprites.py draw /tmp/spin_cache \\
        /path/to/Larsons-Game/assets/sprites/items [items=...] [preview=item_spin.png]

(`python` with Blender's Python module installed for `passes` - `pip install
bpy` - or `blender -b --factory-startup --python item_spin_sprites.py --
passes ...`; `draw` needs only numpy and Pillow.)

What it writes, for each item, beside the game's old icon.png:

    items/<id>/spin_px128/profile.json        the frame's size in metres, 32 frames a turn
    items/<id>/spin_px128/spin_side.png       32 frames, the item upright, turning
    items/<id>/spin_px128/spin_middle.png     ... seen from 45 degrees up
    items/<id>/spin_px128/spin_top.png        ... lying flat, from above
    items/<id>/spin_px128/variants.json       its colour labels, as every pixel-art sheet has
    items/<id>/spin_px128/parts.json          which of its materials is which part

Sheets are palette PNGs laid out like the character's pixel art: entry 0
transparent, 1 the near-invisible empty-frame marker, then six labels for
every material - shadow, mid, light, glint, inner line, outer line - in the
palette's colours. parts.json names each material's part (handle, blade,
body, prod, wood, fittings, string), which is what the game recolours for a
weapon's tier in the engine: a Sharper Axe's handle black, a Crystal Sword's
blade pink-purple, a Perfect one all gold (Larsons-Game's sprite/TierLook).

The items stand upright, the long way up, and turn about it - the head of
the axe, the point of the sword, the crystal of the staff at the top; the
crossbow lies level. From above (where an upright item would be seen end on)
each lies flat instead. Each frame is square and as wide as the item turning
in it needs, with room round it for the halo the game draws: the frame's
size in metres is in profile.json ("frameWorldSize").

The models are the ones the character holds: the battle axe, the longbow,
the crossbow and the crystal staff from this folder, at their lengths in the
game, the sword as generic_feminine_model/feminine_model_wardrobe.py builds
it (blade, guard, grip, pommel), and the wand, the mace and the dagger as
generic_feminine_model/feminine_model_one_handed.py models them ("models="
names another folder holding that module and the ones it imports). To add
an item, give it a line in ITEMS and a rule in PARTS that says which part
each pixel is.

What is worn - clothes, jewellery, makeup, hair, armour, the dyes - lies in
the world as one of three pickups built here (PICKUPS), which the game
colours for the item: wearable_hanger, a t-shirt on a coat hanger whose
cloth takes the colour of the item's rarity; armour_shield, a heater shield
whose face does; and dye_bottle, a bottle whose liquid is the dye's colour.
These two flat ones lie on their backs from above ("lie": "x"), rather than
on their sides (and so do the cut of meat, the feather and the antler).

The foraged pickings and what a hunted animal leaves are pickups too,
painted by the game for each kind: forage_berries, forage_sprig,
forage_fruit and forage_bloom; hunt_meat (a cut of meat: beef, venison,
pork, mutton, bear), hunt_drumstick (game, fowl), hunt_hide (a hide or
pelt, rolled and tied), hunt_feather, hunt_antler and hunt_wool.

    python item_spin_sprites.py passes /tmp/spin_cache items=wearable_hanger,armour_shield,dye_bottle

The twelve shields lie in the world as themselves, in their own colours
(SHIELD_KEYS): the round shield and generic_feminine_model/shield_shapes.py's
eleven, at their sizes on the character.
"""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PALETTE = os.path.join(HERE, "..", "generic_feminine_model", "pixel_palette.json")

RES = 128                 # the frame
SUPER = 2                 # rendered at RES * SUPER and reduced
FRAMES = 32               # one turn
TURN_SECONDS = 3.2        # how long the game takes over a turn (profile.json's fps)
MARGIN = 1.18             # the frame is this much wider than the item: room for its halo
ELEVATIONS = {"side": 0.0, "middle": 45.0, "top": 90.0}
LABELS_PER_MAT = 6        # shadow, mid, light, glint, inner line, outer line

# id: where the model is (or "build"), its length in metres, how it stands
# ("upright": its long axis vertical, turning about it; "level": lying level,
# turning about the vertical), and the rotation (degrees about x, y, z) that
# stands the imported model the long way up with its front (the blade, the
# string) facing -Y.
ITEMS = {
    "sword": dict(src="build", length=0.66, pose="upright", rotate=(0, 0, 90)),
    "wand": dict(src="one_handed", length=0.30, pose="upright", rotate=(0, 0, 0)),
    "mace": dict(src="one_handed", length=0.63, pose="upright", rotate=(0, 0, 0)),
    "dagger": dict(src="one_handed", length=0.40, pose="upright", rotate=(0, 0, 90)),
    "battle_axe": dict(src="ornate fantasy battle axe 3d model/ornate+fantasy+battle+axe+3d+model.obj",
                       length=0.95, pose="upright", rotate=(0, 0, 0)),
    "longbow": dict(src="medieval bow 3d model/medieval+bow+3d+model.obj",
                    length=1.30, pose="upright", rotate=(90, 0, 0), drop_small=True),
    "crossbow": dict(src="crossbow+3d+model/tripo_convert_ca03d67b-8e8e-469b-b011-7139f2a2d7d8.fbx",
                     length=0.85, pose="upright", rotate=(0, 0, 0), straighten=True),
    "crystal_staff": dict(src="magic crystal staff 3d model/magic+crystal+staff+3d+model.obj",
                          length=1.50, pose="upright", rotate=(0, 0, 0)),
    # the wearables' pickups (built below: PICKUPS), which the game colours
    "wearable_hanger": dict(src="pickup", length=0.55, pose="upright", rotate=(0, 0, 0), lie="x"),
    "armour_shield": dict(src="pickup", length=0.60, pose="upright", rotate=(0, 0, 0), lie="x"),
    "dye_bottle": dict(src="pickup", length=0.26, pose="upright", rotate=(0, 0, 0)),
    # the foraged pickings' (built below too), which the game paints for each kind
    "forage_berries": dict(src="pickup", length=0.20, pose="upright", rotate=(0, 0, 0)),
    "forage_sprig": dict(src="pickup", length=0.22, pose="upright", rotate=(0, 0, 0)),
    "forage_fruit": dict(src="pickup", length=0.16, pose="upright", rotate=(0, 0, 0)),
    "forage_bloom": dict(src="pickup", length=0.20, pose="upright", rotate=(0, 0, 0)),
    # the saddle (the horse's, creatures/animals.py's horse_saddled), standing as it sits on a
    # horse, turning about the vertical from every height
    "saddle": dict(src="pickup", length=0.42, pose="level", rotate=(0, 0, 0)),
    # what a hunted animal leaves (built below too), which the game paints for each kind: the
    # meat (beef, venison, pork ...), the hide (cow, deer, bear, fox ...), the feather (a goose's,
    # an eagle's, a macaw's ...), the antler, the wool
    "hunt_meat": dict(src="pickup", length=0.17, pose="upright", rotate=(0, 0, 0), lie="x"),
    "hunt_drumstick": dict(src="pickup", length=0.22, pose="upright", rotate=(0, 0, 0)),
    "hunt_hide": dict(src="pickup", length=0.15, pose="upright", rotate=(0, 0, 0)),
    "hunt_feather": dict(src="pickup", length=0.26, pose="upright", rotate=(0, 0, 0), lie="x"),
    "hunt_antler": dict(src="pickup", length=0.32, pose="upright", rotate=(0, 0, 0), lie="x"),
    "hunt_wool": dict(src="pickup", length=0.12, pose="upright", rotate=(0, 0, 0)),
    # her supplies (built below too), which the game paints for each: a weapon's ammunition - the
    # whetstone, the iron wedges, the mace studs, a crystal (small for a wand, large for a staff),
    # a bundle of arrows, a bundle of bolts - the upgrade ingot, the reshuffle scroll, the coins
    "supply_whetstone": dict(src="pickup", length=0.16, pose="upright", rotate=(0, 0, 0), lie="x"),
    "supply_wedge": dict(src="pickup", length=0.14, pose="upright", rotate=(0, 0, 0)),
    "supply_studs": dict(src="pickup", length=0.14, pose="upright", rotate=(0, 0, 0), lie="x"),
    "supply_crystal": dict(src="pickup", length=0.16, pose="upright", rotate=(0, 0, 0)),
    "supply_arrows": dict(src="pickup", length=0.42, pose="upright", rotate=(0, 0, 0), lie="x"),
    "supply_bolts": dict(src="pickup", length=0.30, pose="upright", rotate=(0, 0, 0), lie="x"),
    "supply_ingot": dict(src="pickup", length=0.035, pose="level", rotate=(0, 0, 0)),
    "supply_scroll": dict(src="pickup", length=0.22, pose="upright", rotate=(0, 0, 0), lie="x"),
    "supply_coins": dict(src="pickup", length=0.04, pose="level", rotate=(0, 0, 0)),
    # what is crafted, brewed, fished and found (built below too), which the game paints for each kind:
    # a potion's round flask, open and frothing (its brew), a door's key (its metal), an egg (its shell and speckles), a
    # crystal ball on its brass stand, a drinking horn, a fishing rod, a fish, a backpack
    "craft_potion": dict(src="pickup", length=0.40, pose="upright", rotate=(0, 0, 0)),
    "craft_key": dict(src="pickup", length=0.22, pose="upright", rotate=(0, 0, 0), lie="x"),
    "craft_egg": dict(src="pickup", length=0.20, pose="upright", rotate=(0, 0, 0)),
    "craft_orb": dict(src="pickup", length=0.24, pose="upright", rotate=(0, 0, 0)),
    "craft_horn": dict(src="pickup", length=0.30, pose="upright", rotate=(0, 0, 0), lie="x"),
    "craft_rod": dict(src="pickup", length=1.20, pose="upright", rotate=(0, 0, 0), lie="x"),
    "craft_fish": dict(src="pickup", length=0.14, pose="upright", rotate=(0, 0, 0), lie="x"),
    "craft_backpack": dict(src="pickup", length=0.44, pose="upright", rotate=(0, 0, 0)),
}


def frame_angles(n=FRAMES):
    return [360.0 * f / n for f in range(n)]


# ================================================================== passes (Blender)

def _load_model(spec):
    """The model as one mesh object, its transform applied, stood up by
    spec's rotation, scaled to its length and centred on the origin."""
    import bpy
    from mathutils import Euler, Matrix
    path = os.path.join(HERE, spec["src"])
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
        with bpy.context.temp_override(active_object=ob, selected_editable_objects=meshes):
            bpy.ops.object.join()
    if spec.get("drop_small"):
        _drop_small_pieces(ob)
    rx, ry, rz = (math.radians(a) for a in spec["rotate"])
    ob.data.transform(Euler((rx, ry, rz), 'XYZ').to_matrix().to_4x4())
    P = np.array([tuple(v.co) for v in ob.data.vertices])
    if spec.get("straighten"):
        # the upload's stock is not quite straight along z: turn its long axis
        # (that of what lies on the centre line, the prod left out) onto z,
        # the prod's end up
        from mathutils import Vector
        mid = P[np.abs(P[:, 1] - np.median(P[:, 1])) < 0.03]
        _, _, vt = np.linalg.svd(mid - mid.mean(0), full_matrices=False)
        axis = Vector(vt[0].tolist())
        prod = P[np.abs(P[:, 1] - np.median(P[:, 1])) > 0.25].mean(0)
        if Vector((prod - mid.mean(0)).tolist()).dot(axis) < 0:
            axis = -axis
        ob.data.transform(axis.rotation_difference(Vector((0, 0, 1))).to_matrix().to_4x4())
        P = np.array([tuple(v.co) for v in ob.data.vertices])
    lo, hi = P.min(0), P.max(0)
    extent = hi - lo
    long_axis = 2 if spec["pose"] == "upright" else int(np.argmax(extent))
    s = spec["length"] / extent[long_axis]
    centre = (lo + hi) / 2
    ob.data.transform(Matrix.Scale(s, 4) @ Matrix.Translation(-centre))
    return ob


def _drop_small_pieces(ob):
    """Take out the arrow the bow's upload lies beside it with (the
    character's bow does without it): the loose pieces off to the side of
    the bow, as feminine_model_weapons.py finds them."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    seen, pieces = set(), []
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
        pieces.append(comp)
    P = np.array([tuple(v.co) for v in bm.verts])
    big = max(pieces, key=len)
    Pb = P[big]
    side = 1.0 if P[:, 0].max() - Pb[:, 0].max() > Pb[:, 0].min() - P[:, 0].min() else -1.0
    gone = [i for comp in pieces if comp is not big for i in comp
            if (P[i, 0] - Pb[:, 0].mean()) * side > 0.12]
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in gone], context='VERTS')
    bm.to_mesh(ob.data)
    bm.free()
    print(f"[spin] took out the arrow: {len(gone)} vertices", flush=True)


def _build_sword(spec):
    """The arming sword of feminine_model_wardrobe.py's build_sword, upright:
    blade, guard, grip and pommel, each its own flat colour (its albedo),
    turned by spec's rotation (its edges are along x, and an edge is its
    front). Its 0.39 units are the character's 66 cm, so it is scaled to its
    length."""
    import bpy
    U = 1.0
    grip_r = 0.0075
    parts = []
    L_blade, w0, t0 = 0.300 * U, 0.021 * U, 0.0042 * U
    zb = 0.036 * U + 0.008 * U
    nseg = 14
    bv, bf = [], []
    for k in range(nseg + 1):
        u = k / nseg
        z = zb + L_blade * u
        w = w0 * (1.0 - 0.72 * u) if u < 0.88 else w0 * 0.28 * (1.0 - (u - 0.88) / 0.12)
        th = t0 * (1.0 - 0.55 * u)
        bv += [(w, 0, z), (0, th, z), (-w, 0, z), (0, -th, z)]
    for k in range(nseg):
        for i in range(4):
            j = (i + 1) % 4
            bf.append((k * 4 + i, k * 4 + j, (k + 1) * 4 + j, (k + 1) * 4 + i))
    bf.append((0, 3, 2, 1))
    parts.append((bv, bf, "steel"))
    gv, gf = _box((0, 0, 0.040), (0.052, 0.009, 0.008))
    parts.append((gv, gf, "brass"))
    lv, lf = _lathe([(grip_r * 0.9, -0.035), (grip_r * 1.05, -0.02), (grip_r, 0.0),
                     (grip_r * 1.05, 0.02), (grip_r * 0.9, 0.036)], 20)
    parts.append((lv, lf, "grip"))
    pv, pf = _lathe([(0.0001, -0.052), (0.010, -0.049), (0.013, -0.043), (0.010, -0.037), (0.0001, -0.035)], 20)
    parts.append((pv, pf, "brass"))
    colours = {"steel": (0.86, 0.87, 0.9), "brass": (0.85, 0.62, 0.27), "grip": (0.10, 0.05, 0.025)}
    verts, faces, mats = [], [], []
    names = []
    for v, f, m in parts:
        if m not in names:
            names.append(m)
        base = len(verts)
        verts += v
        faces += [tuple(i + base for i in fc) for fc in f]
        mats += [names.index(m)] * len(f)
    me = bpy.data.meshes.new("Sword")
    me.from_pydata(verts, [], faces)
    me.update()
    for m in names:
        mat = bpy.data.materials.new("Sword_" + m)
        mat["albedo"] = colours[m]
        me.materials.append(mat)
    for p, k in zip(me.polygons, mats):
        p.material_index = k
        p.use_smooth = True
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("Sword", me)
    bpy.context.scene.collection.objects.link(ob)
    # turned, centred and as long as it is in the game, as the imported ones are
    from mathutils import Euler, Matrix
    me.transform(Euler([math.radians(a) for a in spec["rotate"]], 'XYZ').to_matrix().to_4x4())
    P = np.array([tuple(v.co) for v in me.vertices])
    lo, hi = P.min(0), P.max(0)
    me.transform(Matrix.Scale(spec["length"] / (hi - lo)[2], 4) @ Matrix.Translation(-(lo + hi) / 2))
    return ob


def _build_one_handed(key, spec, models):
    """The wand, the mace or the dagger as feminine_model_one_handed.py
    models it (in `models`, the folder of that module), in its materials,
    sharp where it is meant to be as there; turned by spec's rotation (its
    edge is along x), centred and scaled to its length (it is modelled at
    it)."""
    import bmesh
    import bpy
    from mathutils import Euler, Matrix
    sys.path.insert(0, models)
    import feminine_model_one_handed as OH
    M, names = OH.MESHES[key]()
    mats = OH.materials()
    me = bpy.data.meshes.new(key)
    me.from_pydata(M.v, [], M.f)
    me.update()
    for n in names:
        me.materials.append(mats[n])
    for poly, mi in zip(me.polygons, M.m):
        poly.material_index = mi
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for poly in me.polygons:
        poly.use_smooth = key == "wand" or poly.material_index == (2 if key == "mace" else 1)
    ob = bpy.data.objects.new(key, me)
    bpy.context.scene.collection.objects.link(ob)
    me.transform(Euler([math.radians(a) for a in spec["rotate"]], 'XYZ').to_matrix().to_4x4())
    P = np.array([tuple(v.co) for v in me.vertices])
    lo, hi = P.min(0), P.max(0)
    me.transform(Matrix.Scale(spec["length"] / (hi - lo)[2], 4) @ Matrix.Translation(-(lo + hi) / 2))
    return ob


# ------------------------------------------------------------------ the wearables' pickups
#
# What is worn is not drawn as itself lying in the world but as one of three
# pickups the game colours for it (Larsons-Game's world/Wearables): clothes,
# jewellery, makeup and hair as a t-shirt on a coat hanger in the colour of
# the item's rarity, armour as a heater shield in it, and a dye as a bottle
# of it. Each is built here in flat colours that its PARTS rule tells apart;
# the part the game recolours is the shirt's cloth, the shield's face and
# the bottle's liquid.

def _object(name, parts, colours, smooth=()):
    """One mesh object of (verts, faces, material) parts, each material its
    flat colour (its albedo), smooth-shaded where named."""
    import bmesh
    import bpy
    verts, faces, mats, names = [], [], [], []
    for v, f, m in parts:
        if m not in names:
            names.append(m)
        base = len(verts)
        verts += [tuple(map(float, p)) for p in v]
        faces += [tuple(int(i) + base for i in fc) for fc in f]
        mats += [names.index(m)] * len(f)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    for m in names:
        mat = bpy.data.materials.new(f"{name}_{m}")
        mat["albedo"] = colours[m]
        me.materials.append(mat)
    for p, k in zip(me.polygons, mats):
        p.material_index = k
        p.use_smooth = names[k] in smooth
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _fit(ob, spec):
    """Turn the built item by spec's rotation, centre it and scale it to its length."""
    from mathutils import Euler, Matrix
    me = ob.data
    me.transform(Euler([math.radians(a) for a in spec["rotate"]], 'XYZ').to_matrix().to_4x4())
    P = np.array([tuple(v.co) for v in me.vertices])
    lo, hi = P.min(0), P.max(0)
    me.transform(Matrix.Scale(spec["length"] / (hi - lo)[2], 4) @ Matrix.Translation(-(lo + hi) / 2))
    return ob


def _inside(poly, x, z):
    """Whether each point (x, z) is inside the closed polygon (even-odd rule)."""
    px, pz = poly[:, 0], poly[:, 1]
    qx, qz = np.roll(px, -1), np.roll(pz, -1)
    out = np.zeros(x.shape, bool)
    for ax, az, bx, bz in zip(px, pz, qx, qz):
        cross = (az > z) != (bz > z)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = ax + (z - az) * (bx - ax) / (bz - az)
        out ^= cross & (x < xi)
    return out


def _edge_distance(poly, x, z):
    """Distance from each point (x, z) to the polygon's outline, and the nearest point on it."""
    best = np.full(x.shape, np.inf)
    nx, nz = np.zeros(x.shape), np.zeros(x.shape)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        d = b - a
        t = np.clip(((x - a[0]) * d[0] + (z - a[1]) * d[1]) / max(d @ d, 1e-12), 0, 1)
        cx, cz = a[0] + t * d[0], a[1] + t * d[1]
        dist = np.hypot(x - cx, z - cz)
        closer = dist < best
        best[closer], nx[closer], nz[closer] = dist[closer], cx[closer], cz[closer]
    return best, nx, nz


def _slab(poly, step, front, back, material):
    """A flat shape of the outline `poly` (x, z) given depth: a grid of
    `step` over it, its outline vertices moved onto the outline, a front
    surface at y = front(x, z, d) and a back one at y = back(x, z, d) (d: how
    far in from the outline), and a side joining them. material(side, x, z,
    d) names each face's material (side: "front", "back" or "side")."""
    lo, hi = poly.min(0) - step, poly.max(0) + step
    xs = np.arange(lo[0], hi[0] + step, step)
    zs = np.arange(lo[1], hi[1] + step, step)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    inside = _inside(poly, X, Z)
    # a cell is the shape's when any of its corners is inside; its corners are its vertices
    cell = inside[:-1, :-1] | inside[1:, :-1] | inside[:-1, 1:] | inside[1:, 1:]
    used = np.zeros(X.shape, bool)
    used[:-1, :-1] |= cell
    used[1:, :-1] |= cell
    used[:-1, 1:] |= cell
    used[1:, 1:] |= cell
    # vertices on the shape's edge (a corner of a cell outside it) go onto the outline
    edge = np.zeros(X.shape, bool)
    padded = np.pad(cell, 1)
    for di in (0, 1):
        for dj in (0, 1):
            edge |= ~padded[di:di + X.shape[0], dj:dj + X.shape[1]]
    edge &= used
    d, nx, nz = _edge_distance(poly, X, Z)
    X = np.where(edge, nx, X)
    Z = np.where(edge, nz, Z)
    d = np.where(edge, 0.0, np.where(inside, d, 0.0))
    ids = -np.ones(X.shape, int)
    ids[used] = np.arange(used.sum())
    xv, zv, dv = X[used], Z[used], d[used]
    n = len(xv)
    yf, yb = front(xv, zv, dv), back(xv, zv, dv)
    verts = [(xv[i], yf[i], zv[i]) for i in range(n)] + [(xv[i], yb[i], zv[i]) for i in range(n)]
    faces, mats = [], []
    for i, j in zip(*np.nonzero(cell)):
        a, b, c, e = ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]
        cx, cz = (xv[a] + xv[c]) / 2, (zv[a] + zv[c]) / 2
        cd = (dv[a] + dv[b] + dv[c] + dv[e]) / 4
        faces.append((a, e, c, b))
        mats.append(material("front", cx, cz, cd))
        faces.append((a + n, b + n, c + n, e + n))
        mats.append(material("back", cx, cz, cd))
    # the side: every cell edge with the shape on one side only
    for i, j in zip(*np.nonzero(cell)):
        for (p, q), (di, dj) in (((ids[i, j], ids[i + 1, j]), (0, -1)), ((ids[i + 1, j], ids[i + 1, j + 1]), (1, 0)),
                                 ((ids[i + 1, j + 1], ids[i, j + 1]), (0, 1)), ((ids[i, j + 1], ids[i, j]), (-1, 0))):
            ni, nj = i + di, j + dj
            if 0 <= ni < cell.shape[0] and 0 <= nj < cell.shape[1] and cell[ni, nj]:
                continue
            faces.append((p, q, q + n, p + n))
            mats.append(material("side", (xv[p] + xv[q]) / 2, (zv[p] + zv[q]) / 2, 0.0))
    out = {}
    for f, m in zip(faces, mats):
        out.setdefault(m, []).append(f)
    return [(verts, fs, m) for m, fs in out.items()]


def _tube(path, r, n=10):
    """A tube of radius r along the polyline `path` (x, y, z points)."""
    path = np.asarray(path, float)
    verts, faces = [], []
    for k, p in enumerate(path):
        t = path[min(k + 1, len(path) - 1)] - path[max(k - 1, 0)]
        t /= np.linalg.norm(t)
        a = np.cross(t, [0.0, 1.0, 0.0])
        if np.linalg.norm(a) < 1e-6:
            a = np.cross(t, [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(t, a)
        for i in range(n):
            w = 2 * math.pi * i / n
            verts.append(tuple(p + r * (math.cos(w) * a + math.sin(w) * b)))
    for k in range(len(path) - 1):
        for i in range(n):
            j = (i + 1) % n
            faces.append((k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i))
    m = len(path) - 1
    faces.append(tuple(range(n - 1, -1, -1)))
    faces.append(tuple(m * n + i for i in range(n)))
    return verts, faces


def _mirrored(half):
    """A left-right symmetric outline from its right half (from the top middle round to the bottom middle)."""
    half = np.asarray(half, float)
    left = half[::-1].copy()
    left[:, 0] *= -1
    pts = np.vstack([half, left[1:-1]])
    return pts


def _build_hanger(spec):
    """A t-shirt on a wooden coat hanger with a brass hook: the shirt a slab
    puffed out towards its middle and curving back at the sleeves, the
    hanger's arms under its shoulders and its hook above the collar."""
    shirt = _mirrored([(0.0, 0.352), (0.035, 0.366), (0.062, 0.388), (0.19, 0.348), (0.272, 0.258),
                       (0.214, 0.214), (0.156, 0.268), (0.150, 0.12), (0.156, 0.0), (0.0, -0.004)])

    def bend(x):
        return 0.045 * (x / 0.27) ** 2

    def puff(d):
        return 0.004 + 0.020 * np.sqrt(np.minimum(d / 0.07, 1.0))

    parts = _slab(shirt, 0.006, lambda x, z, d: bend(x) - puff(d), lambda x, z, d: bend(x) + puff(d),
                  lambda side, x, z, d: "cloth")
    # the hanger: a wooden bar along the shoulders, its middle showing at the collar
    bar = []
    for s in (-1, 1):
        bar.append([(s * 0.19, bend(0.19), 0.325), (s * 0.12, bend(0.12), 0.354), (0.0, 0.0, 0.375)])
    path = bar[0] + bar[1][::-1][1:]
    v, f = _tube(path, 0.0085, 8)
    parts.append((v, f, "wood"))
    hook = [(0.0, 0.0, 0.375), (0.0, 0.0, 0.43)]
    for k in range(1, 15):
        w = math.pi - math.pi * 1.2 * k / 14
        hook.append((0.026 + 0.026 * math.cos(w), 0.0, 0.43 + 0.026 * math.sin(w)))
    v, f = _tube(hook, 0.0045, 8)
    parts.append((v, f, "brass"))
    colours = {"cloth": (0.80, 0.80, 0.80), "wood": (0.30, 0.13, 0.05), "brass": (0.85, 0.62, 0.27)}
    return _fit(_object("Hanger", parts, colours, smooth=("cloth", "wood", "brass")), spec)


def _build_shield(spec):
    """A heater shield, curved across: its face in one colour, a steel rim
    round it and a boss in its middle, its back wooden."""
    top = [(0.0, 0.286), (0.11, 0.282), (0.22, 0.27)]
    side = [(0.22, 0.06)]
    for k in range(1, 13):
        w = -math.radians(63.3) * k / 12
        side.append((-0.18 + 0.40 * math.cos(w), 0.06 + 0.40 * math.sin(w)))
    half = top + side
    half[-1] = (0.0, half[-1][1])
    outline = _mirrored(half)
    rim = 0.024

    def bow(x):
        return 0.05 * (x / 0.22) ** 2

    def front(x, z, d):
        return bow(x) - 0.009 - np.where(d < rim, 0.005, 0.0)

    def back(x, z, d):
        return bow(x) + 0.009

    def material(side, x, z, d):
        if side == "back":
            return "wood"
        return "steel" if side == "side" or d < rim else "face"

    parts = _slab(outline, 0.006, front, back, material)
    # the boss: a dome out of the face, round its middle
    prof = [(0.05 * math.cos(a), 0.05 * math.sin(a) * 0.7) for a in np.linspace(0, math.pi / 2, 7)]
    prof[-1] = (0.0002, prof[-1][1])
    v, f = _lathe([(r, h) for r, h in prof], 20)
    # its axis along -y, at the middle of the face
    v = [(x, bow(0.0) - 0.009 - z, y + 0.03) for x, y, z in v]
    parts.append((v, f, "steel"))
    colours = {"face": (0.05, 0.15, 0.60), "steel": (0.86, 0.87, 0.90), "wood": (0.30, 0.13, 0.05)}
    return _fit(_object("Shield", parts, colours, smooth=("steel",)), spec)


def _build_bottle(spec):
    """A dye's bottle: a flattened flask full of the dye to its shoulder, a
    glass neck, a cork and a cord tied round the neck."""
    body = [(0.0002, 0.0), (0.045, 0.0), (0.07, 0.012), (0.085, 0.05), (0.083, 0.09), (0.072, 0.118),
            (0.05, 0.138), (0.024, 0.152), (0.019, 0.162), (0.019, 0.205), (0.026, 0.21), (0.026, 0.219),
            (0.017, 0.222)]
    level = 0.118
    parts = []
    # the body in two: the dye below its level, the glass over it
    lo = [p for p in body if p[1] <= level]
    hi = [p for p in body if p[1] >= level]
    for prof, mat in ((lo, "liquid"), (hi, "glass")):
        v, f = _lathe(prof, 28)
        # flattened front to back, the neck kept round
        v = [(x, y * (0.62 + 0.38 * min(1.0, max(0.0, (z - 0.12) / 0.03))), z) for x, y, z in v]
        parts.append((v, f, mat))
    v, f = _lathe([(0.0002, 0.214), (0.0175, 0.214), (0.0195, 0.24), (0.0165, 0.252), (0.0002, 0.253)], 20)
    parts.append((v, f, "cork"))
    ring = [(0.0215 * math.cos(a), 0.0215 * math.sin(a), 0.17) for a in np.linspace(0, 2 * math.pi, 25)]
    v, f = _tube(ring, 0.004, 6)
    parts.append((v, f, "cork"))
    tail = [(0.0215, 0.0, 0.17), (0.034, -0.004, 0.155), (0.04, -0.006, 0.132)]
    v, f = _tube(tail, 0.0035, 6)
    parts.append((v, f, "cork"))
    colours = {"liquid": (0.60, 0.02, 0.02), "glass": (0.62, 0.78, 0.86), "cork": (0.45, 0.25, 0.10)}
    return _fit(_object("Bottle", parts, colours, smooth=("liquid", "glass", "cork")), spec)


def _ball(c, r, n=14, stretch=(1.0, 1.0, 1.0)):
    """A ball (or a stretched one) round c."""
    prof = [(max(r * math.cos(a), 0.0002), r * math.sin(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, 9)]
    v, f = _lathe(prof, n)
    return [(c[0] + x * stretch[0], c[1] + y * stretch[1], c[2] + z * stretch[2]) for x, y, z in v], f


def _leaf(base, direction, length, width, thick=0.004, curl=0.15):
    """A leaf: a pointed oval slab from `base` along `direction` (in the
    x-z plane), its face to -y, curling back a little at its tip."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    side = np.array([d[2], 0.0, -d[0]])
    base = np.asarray(base, float)
    n = 9
    verts, faces = [], []
    for i in range(n):
        t = i / (n - 1)
        w = width * math.sin(math.pi * t) ** 0.8 / 2
        mid = base + d * length * t + np.array([0.0, curl * length * t * t, 0.0])
        for sgn in (-1, 1):
            for face in (-thick / 2, thick / 2):
                verts.append(tuple(mid + side * sgn * w + np.array([0.0, face, 0.0])))
    # quads between neighbouring rows: front, back, two edges
    for i in range(n - 1):
        a, b = 4 * i, 4 * (i + 1)
        faces += [(a, a + 2, b + 2, b), (a + 1, b + 1, b + 3, a + 3), (a, b, b + 1, a + 1), (a + 2, a + 3, b + 3, b + 2)]
    faces += [(0, 1, 3, 2), (4 * (n - 1), 4 * (n - 1) + 2, 4 * (n - 1) + 3, 4 * (n - 1) + 1)]
    return verts, faces


def _build_berries(spec):
    """A sprig of berries: a short twig, two leaves and a bunch of seven
    round berries hanging off it - painted the game's colour for each kind
    (wild berries red, bilberries blue, thornberries yellow, sea buckthorn
    orange)."""
    parts = []
    twig = [(0.0, 0.0, 0.16), (0.004, 0.0, 0.12), (0.0, 0.0, 0.085)]
    v, f = _tube(twig, 0.005, 8)
    parts.append((v, f, "stem"))
    for side in (-1, 1):
        v, f = _leaf((0.0, 0.0, 0.14), (side * 0.9, 0.0, 0.45), 0.07, 0.032)
        parts.append((v, f, "leaf"))
    rng = np.random.default_rng(20261118)
    spots = [(0.0, -0.004, 0.06), (-0.022, 0.006, 0.07), (0.022, 0.004, 0.068), (-0.012, -0.012, 0.038),
             (0.013, -0.01, 0.04), (0.0, 0.012, 0.035), (0.0, -0.006, 0.014)]
    for c in spots:
        v, f = _ball(c, 0.0145 + rng.uniform(-0.002, 0.002))
        parts.append((v, f, "fruit"))
        stalk = [(c[0] * 0.4, c[1] * 0.4, 0.088), (c[0], c[1], c[2] + 0.012)]
        v, f = _tube(stalk, 0.0022, 6)
        parts.append((v, f, "stem"))
    colours = {"fruit": (0.75, 0.04, 0.08), "leaf": (0.10, 0.42, 0.10), "stem": (0.30, 0.15, 0.06)}
    return _fit(_object("Berries", parts, colours, smooth=("fruit", "stem")), spec)


def _build_sprig(spec):
    """A sprig of sage: a stem, soft grey-green leaves in pairs up it and a
    spike of purple flowers at its top."""
    parts = []
    v, f = _tube([(0.0, 0.0, 0.0), (0.003, 0.0, 0.1), (0.0, 0.0, 0.2)], 0.004, 8)
    parts.append((v, f, "stem"))
    for k, z in enumerate((0.02, 0.055, 0.09)):
        for side in (-1, 1):
            v, f = _leaf((0.0, 0.0, z), (side * 0.8, 0.0, 0.6), 0.075 - 0.012 * k, 0.03, curl=0.1)
            parts.append((v, f, "leaf"))
    for k in range(9):
        z = 0.125 + 0.009 * k
        a = k * 2.4
        v, f = _ball((0.009 * math.cos(a), 0.009 * math.sin(a), z), 0.0085 - 0.0004 * k, n=10)
        parts.append((v, f, "flower"))
    colours = {"leaf": (0.10, 0.42, 0.10), "flower": (0.45, 0.12, 0.70), "stem": (0.30, 0.15, 0.06)}
    return _fit(_object("Sprig", parts, colours, smooth=("flower", "stem")), spec)


def _build_fruit(spec):
    """A round fruit - the jungle's sunfruit - with a stalk and a leaf,
    painted the game's colour."""
    parts = []
    v, f = _ball((0.0, 0.0, 0.055), 0.055, n=24, stretch=(1.0, 1.0, 0.92))
    parts.append((v, f, "fruit"))
    v, f = _tube([(0.0, 0.0, 0.1), (0.003, 0.0, 0.118), (0.01, 0.0, 0.13)], 0.0045, 8)
    parts.append((v, f, "stem"))
    v, f = _leaf((0.008, 0.0, 0.126), (0.9, 0.0, 0.35), 0.06, 0.03, curl=0.2)
    parts.append((v, f, "leaf"))
    colours = {"fruit": (0.85, 0.20, 0.03), "leaf": (0.10, 0.42, 0.10), "stem": (0.30, 0.15, 0.06)}
    return _fit(_object("Fruit", parts, colours, smooth=("fruit", "stem")), spec)


def _build_bloom(spec):
    """A crystal bloom: a pale crystal stem and five pointed crystal petals
    round a bright heart, painted the game's colour."""
    parts = []
    v, f = _tube([(0.0, 0.0, 0.0), (-0.004, 0.0, 0.07), (0.0, 0.0, 0.13)], 0.005, 6)
    parts.append((v, f, "stem"))
    for k in range(5):
        a = 2 * math.pi * k / 5
        d = (math.cos(a) * 0.8, math.sin(a) * 0.8, 0.6)
        tip = (0.05 * d[0], 0.05 * d[1], 0.13 + 0.05 * d[2])
        # a petal: a four-sided crystal, thick in the middle, pointed at both ends
        P = np.array([(0.0, 0.0, 0.13), tip])
        mid = (P[0] + P[1]) / 2
        out = np.array([math.cos(a), math.sin(a), 0.0])
        across = np.array([-math.sin(a), math.cos(a), 0.0]) * 0.014
        up = np.cross(out, across / 0.014) * 0.007
        verts = [tuple(P[0]), tuple(mid + across), tuple(mid + up), tuple(mid - across), tuple(mid - up), tuple(P[1])]
        faces = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1), (5, 2, 1), (5, 3, 2), (5, 4, 3), (5, 1, 4)]
        parts.append((verts, faces, "petals"))
    v, f = _ball((0.0, 0.0, 0.135), 0.011, n=10)
    parts.append((v, f, "heart"))
    colours = {"petals": (0.80, 0.12, 0.45), "stem": (0.50, 0.55, 0.85), "heart": (1.0, 0.95, 0.75)}
    return _fit(_object("Bloom", parts, colours, smooth=("heart",)), spec)


def _build_saddle(spec):
    """The saddle off the horse: the same pad, seat, flaps and stirrups as
    creatures/animals.py lays over the saddled horse's barrel (SaddledHorse),
    the girth hanging loose and the stirrups run up their leathers, as a
    saddle is put away."""
    sys.path.insert(0, os.path.join(HERE, "..", "creatures"))
    import animals as AN
    h = AN.SaddledHorse()
    y0, y1 = -0.30, 0.10

    def seat_top(u, v):
        mid = math.cos(math.pi * (v - 0.5)) ** 2
        front = max(0.0, 1 - u / 0.22) ** 2
        back = max(0.0, (u - 0.72) / 0.28) ** 2
        return 0.035 + mid * (0.07 * front + 0.10 * back)
    parts = [h.drape(-0.37, 0.17, -66, 66, 0.002, 0.016) + ("blanket",),
             h.drape(y0, y1, -50, 50, 0.012, seat_top, nu=13, nv=13) + ("leather",),
             h.drape(-0.22, 0.0, 46, 86, 0.016, 0.03, nu=6, nv=7) + ("leather",),
             h.drape(-0.22, 0.0, -86, -46, 0.016, 0.03, nu=6, nv=7) + ("leather",)]
    for s in (1, -1):
        top = h.on(-0.11, s * math.radians(80), 0.03)
        foot = top + np.array([s * 0.03, -0.01, -0.09])
        v, f = _tube([top, foot], 0.011, 6)
        parts.append((v, f, "leather"))
        loop = [(foot[0], foot[1] + 0.045 * math.cos(t), foot[2] - 0.04 + 0.04 * math.sin(t))
                for t in np.linspace(0, 2 * math.pi, 13)]
        v, f = _tube(loop, 0.01, 6)
        parts.append((v, f, "iron"))
    parts = [(list(map(tuple, np.asarray(v, float))), f, m) for v, f, m in parts]
    colours = {"blanket": (0.55, 0.06, 0.06), "leather": (0.28, 0.14, 0.05), "iron": (0.62, 0.62, 0.64)}
    return _fit(_object("Saddle", parts, colours, smooth=("blanket", "leather", "iron")), spec)


def _build_meat(spec):
    """A cut of meat, standing on its edge: a thick rounded steak, a rind of
    fat round its top and a round of bone in it - the meat painted the
    game's colour for each kind (beef, venison, pork, mutton, bear)."""
    t = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    # a rounded steak, a little narrower at one end
    r = 0.08 * (1 + 0.12 * np.cos(t) - 0.05 * np.cos(2 * t))
    poly = np.stack([r * np.cos(t), 0.075 * np.sin(t) * (1 + 0.1 * np.cos(t))], axis=1)

    def front(x, z, d):
        return -0.016 - np.minimum(d, 0.02) * 0.6

    def back(x, z, d):
        return 0.016 + np.minimum(d, 0.02) * 0.6

    bone_c, bone_r = np.array([-0.03, 0.008]), 0.017

    def material(side, x, z, d):
        if side != "side" and math.hypot(x - bone_c[0], z - bone_c[1]) < bone_r:
            return "bone"
        if z > 0.045 and (side == "side" or d < 0.012):
            return "fat"
        return "meat"
    parts = _slab(poly, 0.006, front, back, material)
    colours = {"meat": (0.62, 0.07, 0.09), "fat": (0.95, 0.88, 0.68), "bone": (0.86, 0.86, 0.84)}
    return _fit(_object("Meat", parts, colours, smooth=("meat", "fat")), spec)


def _build_drumstick(spec):
    """A drumstick: a plump round of meat on a bone, the bone's knuckle
    below it - the meat painted for each kind (game, fowl)."""
    parts = []
    v, f = _ball((0.0, 0.0, 0.135), 0.05, n=20, stretch=(1.0, 1.0, 1.45))
    parts.append((v, f, "meat"))
    v, f = _tube([(0.0, 0.0, 0.09), (0.0, 0.0, 0.035)], 0.012, 10)
    parts.append((v, f, "bone"))
    for sx in (-1, 1):
        v, f = _ball((sx * 0.012, 0.0, 0.026), 0.016, n=10)
        parts.append((v, f, "bone"))
    colours = {"meat": (0.66, 0.22, 0.12), "bone": (0.88, 0.87, 0.82)}
    return _fit(_object("Drumstick", parts, colours, smooth=("meat", "bone")), spec)


def _build_hide(spec):
    """A hide rolled up and tied: a roll of fur lying level, two leather
    thongs round it - the fur painted for each animal (a cow's, a deer's, a
    bear's or a fox's pelt)."""
    L, R = 0.15, 0.05
    prof = [(0.0002, -L)] + [(R * (0.92 + 0.08 * math.sin(math.pi * k / 8)), -L + 2 * L * k / 8)
                             for k in range(9)] + [(0.0002, L)]
    v, f = _lathe(prof, 24)
    # the roll lies along x: its axis turned from z
    v = [(z, y, x + R) for x, y, z in v]
    parts = [(v, f, "fur")]
    for x0 in (-0.075, 0.075):
        ring = [(x0, (R + 0.004) * math.sin(a), R + (R + 0.004) * math.cos(a)) for a in np.linspace(0, 2 * math.pi, 17)]
        v, f = _tube(ring, 0.006, 6)
        parts.append((v, f, "cord"))
    # the hide's loose edge, a flap along the roll
    v, f = _box((0.0, -R * 0.75, R * 0.25), (2 * L * 0.9, 0.012, R * 0.6))
    parts.append((v, f, "fur"))
    colours = {"fur": (0.72, 0.55, 0.38), "cord": (0.12, 0.06, 0.02)}
    return _fit(_object("Hide", parts, colours, smooth=("fur", "cord")), spec)


def _build_feather(spec):
    """A feather: its quill up the middle and the vane either side of it,
    curving a little - the vane painted for each bird (a plain one's grey, an
    eagle's brown, a peacock's teal, a macaw's red, a flamingo's pink)."""
    parts = []
    quill = [(0.0, 0.0, 0.0), (0.002, 0.0, 0.06), (0.008, 0.0, 0.15), (0.02, 0.0, 0.24)]
    v, f = _tube(quill, 0.0035, 8)
    parts.append((v, f, "quill"))
    v, f = _leaf((0.003, 0.0, 0.045), (0.07, 0.0, 1.0), 0.205, 0.055, thick=0.003, curl=0.0)
    parts.append((v, f, "vane"))
    colours = {"vane": (0.78, 0.08, 0.10), "quill": (0.92, 0.90, 0.84)}
    return _fit(_object("Feather", parts, colours, smooth=("quill",)), spec)


def _build_antler(spec):
    """A shed antler: the beam curving up and back from its burr, three tines
    off its front - painted for each (pale bone)."""
    parts = []
    beam = [(0.0, 0.0, 0.0), (0.03, 0.0, 0.08), (0.04, 0.0, 0.17), (0.02, 0.0, 0.26), (-0.02, 0.0, 0.32)]
    v, f = _tube(beam, 0.013, 10)
    parts.append((v, f, "antler"))
    v, f = _ball((0.0, 0.0, 0.0), 0.022, n=12, stretch=(1.0, 1.0, 0.5))
    parts.append((v, f, "antler"))
    for (x, z), (dx, dz), ln in (((0.025, 0.06), (-1.0, 0.9), 0.09), ((0.04, 0.15), (-1.0, 1.1), 0.08),
                                 ((0.03, 0.23), (-0.8, 1.2), 0.07)):
        d = np.array([dx, 0.0, dz]) / math.hypot(dx, dz)
        tip = np.array([x, 0.0, z]) + d * ln
        v, f = _tube([(x, 0.0, z), tuple((np.array([x, 0.0, z]) + tip) / 2 + np.array([0.0, 0.01, 0.0])),
                      tuple(tip)], 0.008, 8)
        parts.append((v, f, "antler"))
    colours = {"antler": (0.82, 0.72, 0.55)}
    return _fit(_object("Antler", parts, colours, smooth=("antler",)), spec)


def _build_wool(spec):
    """A tuft of wool: soft round clumps heaped together - painted for each
    (a sheep's white)."""
    parts = []
    rng = np.random.default_rng(20261105)
    spots = [(0.0, 0.0, 0.035), (0.03, 0.01, 0.03), (-0.03, -0.005, 0.03), (0.01, -0.03, 0.03),
             (-0.012, 0.03, 0.032), (0.012, 0.004, 0.065), (-0.016, -0.012, 0.062), (0.022, -0.02, 0.055),
             (-0.026, 0.02, 0.058), (0.0, 0.006, 0.09)]
    for c in spots:
        v, f = _ball(c, 0.025 + rng.uniform(-0.004, 0.004), n=12)
        parts.append((v, f, "wool"))
    colours = {"wool": (0.93, 0.92, 0.88)}
    return _fit(_object("Wool", parts, colours, smooth=("wool",)), spec)


def _build_whetstone(spec):
    """A whetstone: a long, flattened, rounded bar of grey stone, standing on
    end, a leather strap round its middle - the stone painted the game's grey."""
    parts = []
    v, f = _ball((0.0, 0.0, 0.08), 0.08, n=20, stretch=(0.32, 0.16, 1.0))
    parts.append((v, f, "stone"))
    ring = [(0.0275 * math.cos(a), 0.0145 * math.sin(a), 0.07) for a in np.linspace(0, 2 * math.pi, 25)]
    v, f = _tube(ring, 0.0045, 6)
    parts.append((v, f, "leather"))
    ring = [(0.0275 * math.cos(a), 0.0145 * math.sin(a), 0.09) for a in np.linspace(0, 2 * math.pi, 25)]
    v, f = _tube(ring, 0.0045, 6)
    parts.append((v, f, "leather"))
    colours = {"stone": (0.42, 0.43, 0.46), "leather": (0.30, 0.15, 0.05)}
    return _fit(_object("Whetstone", parts, colours, smooth=("stone", "leather")), spec)


def _prism(tri, depth, y0=0.0):
    """A triangular prism: the triangle `tri` (x, z) given depth along y."""
    v = [(x, y0 - depth / 2, z) for x, z in tri] + [(x, y0 + depth / 2, z) for x, z in tri]
    f = [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)]
    return v, f


def _build_wedge(spec):
    """A pair of iron splitting wedges, edge down, leaning together - the
    iron painted the game's colour."""
    parts = []
    for dx, lean in ((-0.022, -0.12), (0.022, 0.12)):
        tri = [(-0.018, 0.14), (0.018, 0.14), (0.0, 0.0)]
        tri = [(x * math.cos(lean) - (z - 0.07) * math.sin(lean) + dx, x * math.sin(lean) + (z - 0.07) * math.cos(lean)
                + 0.07) for x, z in tri]
        v, f = _prism(tri, 0.05)
        parts.append((v, f, "iron"))
    colours = {"iron": (0.33, 0.35, 0.38)}
    return _fit(_object("Wedges", parts, colours), spec)


def _build_studs(spec):
    """A strip of leather with five domed mace studs riveted along it."""
    parts = []
    v, f = _box((0.0, 0.004, 0.07), (0.03, 0.006, 0.14))
    parts.append((v, f, "leather"))
    for k in range(5):
        z = 0.014 + 0.028 * k
        prof = [(0.011 * math.cos(a) + 0.0002, 0.011 * math.sin(a)) for a in np.linspace(0, math.pi / 2, 7)]
        prof = [(max(r, 0.0002), h) for r, h in prof]
        vv, ff = _lathe(prof, 14)
        # the dome's axis along -y, out of the strip's face
        vv = [(x, -h, y + z) for x, y, h in vv]
        parts.append((vv, ff, "metal"))
    colours = {"metal": (0.62, 0.62, 0.64), "leather": (0.30, 0.15, 0.05)}
    return _fit(_object("Studs", parts, colours, smooth=("metal",)), spec)


def _crystal_spike(base, axis, length, r):
    """A six-sided crystal: a prism of radius r along `axis` from `base`, pointed at its end."""
    axis = np.asarray(axis, float)
    axis /= np.linalg.norm(axis)
    a = np.cross(axis, [0.0, 1.0, 0.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(axis, [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    base = np.asarray(base, float)
    v = []
    for z in (0.0, length * 0.75):
        for i in range(6):
            w = 2 * math.pi * i / 6
            v.append(tuple(base + axis * z + r * (math.cos(w) * a + math.sin(w) * b)))
    v.append(tuple(base + axis * length))
    f = [tuple(range(5, -1, -1))]
    for i in range(6):
        j = (i + 1) % 6
        f.append((i, j, 6 + j, 6 + i))
        f.append((6 + i, 6 + j, 12))
    return v, f


def _build_crystal(spec):
    """A cluster of three six-sided crystals growing out of a lump of rock -
    the crystal painted the game's colour (a wand's small blue, a staff's
    large violet)."""
    parts = []
    v, f = _ball((0.0, 0.0, 0.018), 0.035, n=10, stretch=(1.2, 1.0, 0.55))
    parts.append((v, f, "rock"))
    for base, axis, ln, r in (((0.0, 0.0, 0.02), (0.0, 0.0, 1.0), 0.14, 0.017),
                              ((0.018, 0.004, 0.02), (0.5, 0.1, 1.0), 0.09, 0.012),
                              ((-0.016, -0.004, 0.02), (-0.55, -0.15, 1.0), 0.08, 0.011)):
        v, f = _crystal_spike(base, axis, ln, r)
        parts.append((v, f, "crystal"))
    colours = {"crystal": (0.15, 0.30, 0.95), "rock": (0.32, 0.30, 0.28)}
    return _fit(_object("Crystal", parts, colours), spec)


def _build_bundle(spec, n, length, shaft, head_len, fletch_len):
    """A bundle of arrows (or bolts) tied with cord: wooden shafts, iron
    heads at the top, the fletching at the bottom painted the game's colour."""
    parts = []
    spots = [(0.0, 0.0)] + [(0.016 * math.cos(2 * math.pi * k / (n - 1)), 0.016 * math.sin(2 * math.pi * k / (n - 1)))
                            for k in range(n - 1)]
    for k, (x, y) in enumerate(spots):
        lift = 0.012 * ((k * 7) % 3)
        v, f = _tube([(x, y, lift), (x, y, lift + length)], shaft, 6)
        parts.append((v, f, "wood"))
        tip = [(x, y, lift + length), (x, y, lift + length + head_len)]
        prof = [(shaft * 2.4, 0.0), (0.0002, head_len)]
        vv, ff = _lathe(prof, 4)
        vv = [(vx + x, vy + y, vz + lift + length) for vx, vy, vz in vv]
        parts.append((vv, ff, "iron"))
        for a in (0.0, 2.1, 4.2):
            dx, dy = math.cos(a + k), math.sin(a + k)
            vv = [(x, y, lift + 0.01), (x + dx * 0.014, y + dy * 0.014, lift + 0.016),
                  (x + dx * 0.014, y + dy * 0.014, lift + 0.01 + fletch_len), (x, y, lift + 0.01 + fletch_len + 0.01)]
            parts.append((vv, [(0, 1, 2, 3), (3, 2, 1, 0)], "fletching"))
    for z in (length * 0.35, length * 0.62):
        ring = [(0.03 * math.cos(a), 0.03 * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, 17)]
        v, f = _tube(ring, 0.004, 6)
        parts.append((v, f, "cord"))
    colours = {"fletching": (0.80, 0.05, 0.08), "wood": (0.45, 0.28, 0.12), "iron": (0.40, 0.41, 0.44),
               "cord": (0.10, 0.06, 0.03)}
    return _fit(_object("Bundle", parts, colours, smooth=("wood", "cord")), spec)


def _build_arrows(spec):
    return _build_bundle(spec, 6, 0.36, 0.0035, 0.035, 0.07)


def _build_bolts(spec):
    return _build_bundle(spec, 5, 0.24, 0.0045, 0.03, 0.045)


def _build_ingot(spec):
    """An ingot: a bar wider at its foot than its top, its edges chamfered -
    painted the game's gold."""
    lo, hi = (0.05, 0.022), (0.04, 0.014)
    v = [(-lo[0], -lo[1], 0.0), (lo[0], -lo[1], 0.0), (lo[0], lo[1], 0.0), (-lo[0], lo[1], 0.0),
         (-hi[0], -hi[1], 0.03), (hi[0], -hi[1], 0.03), (hi[0], hi[1], 0.03), (-hi[0], hi[1], 0.03)]
    f = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    colours = {"metal": (0.85, 0.60, 0.10)}
    return _fit(_object("Ingot", [(v, f, "metal")], colours), spec)


def _build_scroll(spec):
    """A scroll of parchment rolled up, a ribbon tied round its middle - the
    ribbon painted the game's violet."""
    parts = []
    prof = [(0.0002, 0.0), (0.024, 0.0), (0.026, 0.004), (0.024, 0.2), (0.0002, 0.2)]
    v, f = _lathe(prof, 20)
    parts.append((v, f, "paper"))
    for z in (0.09, 0.11):
        ring = [(0.027 * math.cos(a), 0.027 * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, 21)]
        v, f = _tube(ring, 0.006, 6)
        parts.append((v, f, "ribbon"))
    v, f = _tube([(0.027, 0.0, 0.1), (0.05, -0.01, 0.07), (0.055, -0.014, 0.045)], 0.005, 6)
    parts.append((v, f, "ribbon"))
    colours = {"paper": (0.86, 0.78, 0.58), "ribbon": (0.40, 0.08, 0.70)}
    return _fit(_object("Scroll", parts, colours, smooth=("paper", "ribbon")), spec)


def _build_coins(spec):
    """A little stack of gold coins and two more lying by it."""
    parts = []
    prof = [(0.0002, 0.0), (0.016, 0.0), (0.0165, 0.002), (0.016, 0.004), (0.0002, 0.004)]
    for k in range(5):
        v, f = _lathe(prof, 20)
        dx, dy = 0.0015 * math.cos(k * 2.3), 0.0015 * math.sin(k * 2.3)
        parts.append(([(x + dx, y + dy, z + 0.0042 * k) for x, y, z in v], f, "gold"))
    for (cx, cy) in ((0.03, 0.012), (0.012, 0.03)):
        v, f = _lathe(prof, 20)
        parts.append(([(x + cx, y + cy, z) for x, y, z in v], f, "gold"))
    colours = {"gold": (0.85, 0.62, 0.10)}
    return _fit(_object("Coins", parts, colours), spec)


def _bend(verts, length, angle):
    """Bend what stands up z (from 0 to `length`) round an arc of `angle` radians, towards +x."""
    R = length / angle
    out = []
    for x, y, z in verts:
        a = z / length * angle
        r = R - x
        out.append((R - r * math.cos(a), y, r * math.sin(a)))
    return out


def _along_y(verts, at=(0.0, 0.0, 0.0)):
    """A lathed shape laid on its side: its axis along y, at `at`."""
    return [(x + at[0], z + at[1], y + at[2]) for x, y, z in verts]


def _build_potion(spec):
    """A potion, bubbling: a round-bellied flask full to its brim, open - no
    cork - its brew frothing up out of its mouth and bubbles rising off it;
    glass rings at its foot, its shoulder and its lip, and a brass collar
    round its neck. Nothing like a dye's flat, corked bottle: bigger, round,
    and all colour (the game's - "liquid" - glowing and bubbling over it)."""
    parts = []
    R, cz = 0.07, 0.076
    # the belly and the neck, all brew: a sphere sat on a little flat foot, then the neck to the brim
    belly = [(max(R * math.cos(a), 0.0002), cz + R * math.sin(a)) for a in np.linspace(-1.36, 1.24, 17)]
    belly[0] = (0.0002, belly[0][1])
    neck = [(0.0215, 0.150), (0.020, 0.175), (0.0205, 0.200), (0.0002, 0.2005)]
    v, f = _lathe(belly + neck, 32)
    parts.append((v, f, "liquid"))
    # the glass: a ring at the foot, one at the shoulder, the lip at the brim
    for prof in ([(0.0002, 0.0045), (0.026, 0.0045), (0.031, 0.0085), (0.027, 0.013), (0.0002, 0.013)],
                 [(0.024, 0.141), (0.034, 0.143), (0.031, 0.150), (0.0225, 0.152)],
                 [(0.0215, 0.193), (0.0275, 0.195), (0.0285, 0.203), (0.024, 0.207), (0.020, 0.205)]):
        v, f = _lathe(prof, 28)
        parts.append((v, f, "glass"))
    # the brass collar round the neck, with a little lug at the front
    v, f = _lathe([(0.0212, 0.164), (0.0255, 0.165), (0.0262, 0.178), (0.0212, 0.179)], 24)
    parts.append((v, f, "brass"))
    v, f = _ball((0.0, -0.026, 0.1715), 0.0055, 10)
    parts.append((v, f, "brass"))
    # the froth over the brim: a crown of bubbles, and bubbles rising off it
    for k in range(8):
        a = 2 * math.pi * k / 8 + 0.3
        rr = 0.0125 + 0.0025 * (k % 2)
        v, f = _ball((0.016 * math.cos(a), 0.016 * math.sin(a), 0.209 + 0.004 * (k % 3)), rr, 12)
        parts.append((v, f, "liquid"))
    v, f = _ball((0.002, -0.002, 0.224), 0.0145, 12)
    parts.append((v, f, "liquid"))
    for (x, y, z, r) in ((0.015, -0.006, 0.252, 0.0105), (-0.012, 0.007, 0.274, 0.008),
                         (0.007, 0.002, 0.294, 0.006)):
        v, f = _ball((x, y, z), r, 10)
        parts.append((v, f, "liquid"))
    colours = {"liquid": (0.60, 0.02, 0.02), "glass": (0.62, 0.78, 0.86), "brass": (0.80, 0.56, 0.14)}
    return _fit(_object("Potion", parts, colours, smooth=("liquid", "glass", "brass")), spec)


def _build_key(spec):
    """An old door key: a ring of a bow with a stone set in it, a collared shaft and a two-toothed bit."""
    parts = []
    v, f = _lathe([(0.0002, 0.0), (0.0075, 0.0), (0.0075, 0.12), (0.011, 0.123), (0.011, 0.131), (0.0075, 0.134),
                   (0.0075, 0.146), (0.0002, 0.146)], 14)
    parts.append((v, f, "metal"))
    ring = [(0.032 * math.cos(a), 0.0, 0.176 + 0.032 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 29)]
    v, f = _tube(ring, 0.0075, 8)
    parts.append((v, f, "metal"))
    for a in (math.radians(35), math.radians(145), math.radians(90)):
        v, f = _ball((0.036 * math.cos(a), 0.0, 0.176 + 0.036 * math.sin(a)), 0.011, 10)
        parts.append((v, f, "metal"))
    v, f = _ball((0.0, 0.0, 0.176), 0.013, 12, stretch=(1.0, 0.7, 1.0))
    parts.append((v, f, "gem"))
    for z, w in ((0.012, 0.03), (0.034, 0.022)):
        v, f = _box((0.0075 + w / 2, 0.0, z), (w, 0.007, 0.014))
        parts.append((v, f, "metal"))
    v, f = _box((0.0075 + 0.016, 0.0, 0.023), (0.012, 0.007, 0.012))
    parts.append((v, f, "metal"))
    colours = {"metal": (0.85, 0.62, 0.10), "gem": (0.70, 0.04, 0.06)}
    return _fit(_object("Key", parts, colours, smooth=("metal", "gem")), spec)


def _build_egg(spec):
    """A creature's egg: a big speckled egg, its shell and its speckles the game's to paint."""
    prof = []
    for a in np.linspace(-math.pi / 2, math.pi / 2, 17):
        z = math.sin(a)
        r = math.cos(a) * (0.062 - 0.012 * z)              # fuller below its middle
        prof.append((max(r, 0.0002), 0.09 + 0.09 * z))
    parts = []
    v, f = _lathe(prof, 28)
    parts.append((v, f, "shell"))
    rng = np.random.RandomState(7)
    for _ in range(16):
        a, z = rng.uniform(0, 2 * math.pi), rng.uniform(-0.75, 0.8)
        r = math.cos(math.asin(z)) * (0.062 - 0.012 * z)
        c = (r * math.cos(a), r * math.sin(a), 0.09 + 0.09 * z)
        v, f = _ball(c, rng.uniform(0.007, 0.014), 8, stretch=(1.0, 1.0, 1.0))
        parts.append((v, f, "spots"))
    colours = {"shell": (0.10, 0.60, 0.60), "spots": (0.45, 0.10, 0.60)}
    return _fit(_object("Egg", parts, colours, smooth=("shell", "spots")), spec)


def _build_orb(spec):
    """A crystal ball in a brass stand: three claws up from a turned foot."""
    parts = []
    v, f = _ball((0.0, 0.0, 0.135), 0.075, 24)
    parts.append((v, f, "crystal"))
    v, f = _lathe([(0.0002, 0.0), (0.062, 0.0), (0.066, 0.008), (0.05, 0.016), (0.03, 0.022), (0.026, 0.04),
                   (0.04, 0.052), (0.044, 0.06), (0.0002, 0.06)], 24)
    parts.append((v, f, "metal"))
    for k in range(3):
        a = k * 2 * math.pi / 3 + 0.5
        path = [(0.04 * math.cos(a), 0.04 * math.sin(a), 0.056)]
        for t in np.linspace(-0.75, 0.35, 6):
            rr = 0.081 * math.cos(t)
            path.append((rr * math.cos(a), rr * math.sin(a), 0.135 + 0.081 * math.sin(t)))
        v, f = _tube(path, 0.0065, 6)
        parts.append((v, f, "metal"))
    colours = {"crystal": (0.20, 0.35, 0.85), "metal": (0.85, 0.62, 0.10)}
    return _fit(_object("Orb", parts, colours, smooth=("crystal", "metal")), spec)


def _build_horn(spec):
    """A drinking horn: a curved horn, a brass band at its mouth and a cap on its point, a leather strap."""
    L, angle = 0.34, 1.25
    parts = []
    prof = [(0.0002, 0.0), (0.006, 0.0), (0.014, 0.05), (0.024, 0.12), (0.034, 0.2), (0.043, 0.29), (0.046, L),
            (0.04, L), (0.036, L - 0.02), (0.0002, L - 0.03)]
    v, f = _lathe(prof, 20)
    parts.append((_bend(v, L, angle), f, "horn"))
    for z0, z1, extra in ((L - 0.03, L + 0.004, 0.004), (0.0, 0.03, 0.003), (0.15, 0.17, 0.003)):
        r0 = float(np.interp(z0, [p[1] for p in prof[:7]], [p[0] for p in prof[:7]])) + extra
        r1 = float(np.interp(z1, [p[1] for p in prof[:7]], [p[0] for p in prof[:7]])) + extra
        v, f = _lathe([(0.0002, z0), (r0, z0), (r1, z1), (0.0002, z1)] if z0 == 0.0
                      else [(r0 - 0.008, z0), (r0, z0), (r1, z1), (r1 - 0.008, z1)], 20)
        parts.append((_bend(v, L, angle), f, "metal"))
    strap = _bend([(-0.05, 0.0, 0.16), (-0.11, 0.0, 0.2), (-0.12, 0.0, 0.26), (-0.055, 0.0, L - 0.012)], L, angle)
    v, f = _tube(strap, 0.005, 6)
    parts.append((v, f, "leather"))
    colours = {"horn": (0.86, 0.80, 0.66), "metal": (0.85, 0.62, 0.10), "leather": (0.30, 0.16, 0.07)}
    return _fit(_object("Horn", parts, colours, smooth=("horn", "metal", "leather")), spec)


def _build_rod(spec):
    """A fishing rod: a tapering rod with a wound grip, a brass reel, guide rings and its line to a hook."""
    L = 1.2
    parts = []
    v, f = _lathe([(0.0002, 0.0), (0.014, 0.0), (0.015, 0.02), (0.012, 0.22), (0.0085, 0.5), (0.005, 0.9),
                   (0.003, L), (0.0002, L)], 10)
    parts.append((v, f, "wood"))
    v, f = _lathe([(0.0002, 0.03), (0.019, 0.03), (0.02, 0.05), (0.02, 0.2), (0.017, 0.22), (0.0002, 0.22)], 12)
    parts.append((v, f, "grip"))
    v, f = _lathe([(0.0002, -0.012), (0.026, -0.012), (0.03, -0.006), (0.03, 0.006), (0.026, 0.012),
                   (0.0002, 0.012)], 16)
    parts.append((_along_y(v, (0.0, 0.034, 0.27)), f, "metal"))
    v, f = _tube([(0.0, 0.012, 0.27), (0.0, 0.022, 0.27)], 0.008, 8)
    parts.append((v, f, "metal"))
    v, f = _tube([(0.0, 0.046, 0.27), (0.0, 0.058, 0.27), (0.0, 0.058, 0.25)], 0.004, 6)
    parts.append((v, f, "metal"))
    for z in (0.5, 0.78, 1.0, L - 0.01):
        ring = [(0.0, 0.014 + 0.009 * math.cos(a), z + 0.009 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 13)]
        v, f = _tube(ring, 0.002, 5)
        parts.append((v, f, "metal"))
    line = [(0.0, 0.034, 0.3), (0.0, 0.014, 0.5), (0.0, 0.014, 0.78), (0.0, 0.014, 1.0), (0.0, 0.014, L - 0.01),
            (0.0, 0.05, 1.0), (0.0, 0.07, 0.72)]
    v, f = _tube(line, 0.0018, 5)
    parts.append((v, f, "string"))
    hook = [(0.0, 0.07, 0.72), (0.0, 0.07, 0.68), (0.0, 0.082, 0.668), (0.0, 0.092, 0.68), (0.0, 0.09, 0.695)]
    v, f = _tube(hook, 0.003, 5)
    parts.append((v, f, "metal"))
    v, f = _ball((0.0, 0.07, 0.735), 0.014, 10)
    parts.append((v, f, "float"))
    colours = {"wood": (0.45, 0.25, 0.10), "grip": (0.16, 0.10, 0.06), "metal": (0.85, 0.62, 0.10),
               "string": (0.78, 0.78, 0.78), "float": (0.70, 0.04, 0.06)}
    return _fit(_object("Rod", parts, colours, smooth=("wood", "grip", "metal", "string", "float")), spec)


def _build_fish(spec):
    """A fish, on its side as it turns: a deep body, a forked tail, a fin on its back and one below."""
    parts = []
    v, f = _ball((0.0, 0.0, 0.0), 0.05, 18, stretch=(2.4, 0.5, 1.0))
    parts.append((v, f, "body"))
    for tri in ([(-0.10, 0.0), (-0.19, 0.06), (-0.165, 0.0)], [(-0.10, 0.0), (-0.19, -0.06), (-0.165, 0.0)],
                [(0.03, 0.045), (-0.05, 0.085), (-0.06, 0.04)], [(0.0, -0.045), (-0.045, -0.075), (-0.05, -0.04)]):
        v, f = _prism(tri, 0.008)
        parts.append((v, f, "fins"))
    for y in (-0.024, 0.024):
        v, f = _ball((0.075, y, 0.012), 0.008, 8)
        parts.append((v, f, "eye"))
    colours = {"body": (0.15, 0.40, 0.80), "fins": (0.85, 0.50, 0.12), "eye": (0.03, 0.03, 0.03)}
    return _fit(_object("Fish", parts, colours, smooth=("body", "eye")), spec)


def _build_backpack(spec):
    """A leather backpack: its sack, a flap buckled over it, a pocket, two shoulder straps and a bedroll on top."""
    parts = []
    for c, size in (((0.0, 0.0, 0.17), (0.30, 0.17, 0.34)), ((0.0, -0.105, 0.11), (0.2, 0.05, 0.14))):
        v, f = _box(c, size)
        parts.append((v, f, "leather"))
    v, f = _box((0.0, -0.012, 0.3), (0.32, 0.2, 0.1))
    parts.append((v, f, "flap"))
    v, f = _box((0.0, -0.092, 0.24), (0.32, 0.016, 0.12))
    parts.append((v, f, "flap"))
    for x in (-0.085, 0.085):
        v, f = _box((x, -0.102, 0.21), (0.03, 0.012, 0.11))
        parts.append((v, f, "strap"))
        v, f = _box((x, -0.11, 0.185), (0.042, 0.01, 0.034))
        parts.append((v, f, "metal"))
        path = [(x, 0.085, 0.33), (x, 0.13, 0.26), (x, 0.13, 0.1), (x, 0.085, 0.03)]
        v, f = _tube(path, 0.014, 6)
        parts.append((v, f, "strap"))
    v, f = _lathe([(0.0002, -0.18), (0.052, -0.18), (0.056, -0.17), (0.056, 0.17), (0.052, 0.18), (0.0002, 0.18)], 16)
    roll = [(z, y, x + 0.405) for x, y, z in v]
    parts.append((roll, f, "cloth"))
    for x in (-0.1, 0.1):
        ring = [(x, 0.06 * math.cos(a), 0.405 + 0.06 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 17)]
        v, f = _tube(ring, 0.008, 5)
        parts.append((v, f, "strap"))
    colours = {"leather": (0.45, 0.25, 0.10), "flap": (0.36, 0.19, 0.08), "strap": (0.16, 0.10, 0.06),
               "metal": (0.85, 0.62, 0.10), "cloth": (0.20, 0.45, 0.22)}
    return _fit(_object("Backpack", parts, colours, smooth=("cloth", "strap")), spec)


# ------------------------------------------------------------------ the shields' pickups
#
# Each shield lies in the world as itself (Larsons-Game's world/Shields), in
# its own colours, not as the armour's heater shield: the eleven of
# generic_feminine_model/shield_shapes.py, as the characters carry them, and
# the round shield (feminine_model_wardrobe.build_shield: oak planks, an iron
# rim, boss and two bands). Upright, their tops up and their faces to the
# front; from above, lying on their backs.

SHIELD_UNIT = 0.22         # shield_shapes' unit: the round shield's radius, 22 cm
ROUND_SHIELD = [("Shield_Wood", (0.36, 0.20, 0.09), 0.6, {}), ("Shield_Iron", (0.32, 0.32, 0.33), 0.38,
                                                                dict(metal=1.0))]


def _shield_shapes():
    sys.path.insert(0, os.path.join(HERE, "..", "generic_feminine_model"))
    import shield_shapes as SS
    return SS


def _round_shield_parts():
    """The round shield in shield_shapes' frame (u up, v across, w out of
    its face; its radius 1): a gently domed disc of planks with a flat back,
    an iron rim round it, an iron boss and two iron bands across."""
    n, rings = 48, 8
    v, f = [], []
    for k in range(rings + 1):
        r = k / rings
        w = 0.055 * (1 - r ** 2)
        for i in range(n):
            a = 2 * math.pi * i / n
            v.append((r * math.cos(a), r * math.sin(a), w))
    for k in range(rings):
        for i in range(n):
            j = (i + 1) % n
            f.append((k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i))
    b0 = len(v)
    for i in range(n):
        a = 2 * math.pi * i / n
        v.append((math.cos(a), math.sin(a), -0.03))
    v.append((0.0, 0.0, -0.03))
    cb = len(v) - 1
    for i in range(n):
        j = (i + 1) % n
        f.append((rings * n + i, b0 + i, b0 + j, rings * n + j))
        f.append((b0 + j, b0 + i, cb))
    parts = [(v, f, "Shield_Wood", False)]
    # the rim: a ring round the edge, a little proud of the face
    rv, rf = [], []
    tube, m = 0.035, 8
    for i in range(n):
        a = 2 * math.pi * i / n
        for k in range(m):
            t = 2 * math.pi * k / m
            r = 1.0 + tube * math.cos(t)
            rv.append((r * math.cos(a), r * math.sin(a), 0.005 + tube * math.sin(t)))
    for i in range(n):
        for k in range(m):
            i2, k2 = (i + 1) % n, (k + 1) % m
            rf.append((i * m + k, i2 * m + k, i2 * m + k2, i * m + k2))
    parts.append((rv, rf, "Shield_Iron", False))
    # the boss: a dome out of the middle of the face
    prof = [(0.18, 0.04), (0.17, 0.09), (0.13, 0.14), (0.07, 0.17), (0.0005, 0.18)]
    bv, bf = _lathe(prof, 24)
    parts.append(([(x, y, z) for x, y, z in bv], bf, "Shield_Iron", False))
    # two iron bands across the planks
    for u in (-0.32, 0.32):
        half = math.sqrt(1 - u * u) * 0.98
        w = 0.055 * (1 - u * u) + 0.008
        hv, hf = _box((u, 0.0, w), (0.07, 2 * half, 0.016))
        parts.append((hv, hf, "Shield_Iron", True))
    return parts


def _shield_builder(key):
    """A builder for shield `key`'s pickup: its parts in their flat colours,
    stood up (u up, its face to -y), centred and scaled to its length."""
    def build(spec):
        if key == "round_shield":
            parts, mats = _round_shield_parts(), ROUND_SHIELD
        else:
            SS = _shield_shapes()
            parts, mats = SS.build(key), SS.MATERIALS[key]
        out, smooth = [], set()
        for vs, fs, m, flat in parts:
            # (x across - turned so the frame stays right-handed - y out of the face to the front, z up)
            out.append(([(-vv, -w, u) for (u, vv, w) in vs], fs, m))
            if not flat:
                smooth.add(m)
        colours = {name: colour for name, colour, _r, _o in mats}
        return _fit(_object(key, out, colours, smooth=tuple(smooth)), spec)
    return build


def _shield_rule(key):
    """Which material each pixel is: the one whose flat colour is nearest its own."""
    mats = ROUND_SHIELD if key == "round_shield" else _shield_shapes().MATERIALS[key]

    def rule(L, C, h, x, y, z):
        ref = _pa().lin_to_oklab(np.array([c for _n, c, _r, _o in mats], float))
        hr = np.radians(h)
        lab = np.stack([L, C * np.cos(hr), C * np.sin(hr)], -1)
        return ((lab[..., None, :] - ref) ** 2).sum(-1).argmin(-1)
    return rule


def _shield_length(key):
    if key == "round_shield":
        return 2 * SHIELD_UNIT
    lo, hi = _shield_shapes().extent(key)[:2]
    return round((hi - lo) * SHIELD_UNIT, 3)


SHIELD_KEYS = ["round_shield", "buckler", "wicker_shield", "targe", "heater_shield", "kite_shield", "spiked_shield",
               "tower_shield", "gear_shield", "lantern_shield", "crystal_aegis", "mirror_shield"]


PICKUPS = {"wearable_hanger": _build_hanger, "armour_shield": _build_shield, "dye_bottle": _build_bottle,
           "forage_berries": _build_berries, "forage_sprig": _build_sprig, "forage_fruit": _build_fruit,
           "forage_bloom": _build_bloom, "saddle": _build_saddle,
           "hunt_meat": _build_meat, "hunt_drumstick": _build_drumstick, "hunt_hide": _build_hide,
           "hunt_feather": _build_feather, "hunt_antler": _build_antler, "hunt_wool": _build_wool,
           "supply_whetstone": _build_whetstone, "supply_wedge": _build_wedge, "supply_studs": _build_studs,
           "supply_crystal": _build_crystal, "supply_arrows": _build_arrows, "supply_bolts": _build_bolts,
           "supply_ingot": _build_ingot, "supply_scroll": _build_scroll, "supply_coins": _build_coins,
           "craft_potion": _build_potion, "craft_key": _build_key, "craft_egg": _build_egg,
           "craft_orb": _build_orb, "craft_horn": _build_horn, "craft_rod": _build_rod,
           "craft_fish": _build_fish, "craft_backpack": _build_backpack}
for _k in SHIELD_KEYS:
    ITEMS[_k] = dict(src="pickup", length=_shield_length(_k), pose="upright", rotate=(0, 0, 0), lie="x")
    PICKUPS[_k] = _shield_builder(_k)


def _box(c, size):
    x, y, z = size[0] / 2, size[1] / 2, size[2] / 2
    v = [(c[0] + sx * x, c[1] + sy * y, c[2] + sz * z) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return v, f


def _lathe(profile, n=32):
    verts, faces = [], []
    for r, z in profile:
        for i in range(n):
            a = 2 * math.pi * i / n
            verts.append((r * math.cos(a), r * math.sin(a), z))
    for k in range(len(profile) - 1):
        for i in range(n):
            j = (i + 1) % n
            faces.append((k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i))
    return verts, faces


def _emission_material(name, build):
    import bpy
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    nt.links.new(build(nt), em.inputs["Color"])
    return m


def _position_material():
    def build(nt):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        return tc.outputs["Object"]
    return _emission_material("SpinPosition", build)


def _normal_material():
    def build(nt):
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        vt = nt.nodes.new("ShaderNodeVectorTransform")
        vt.vector_type = 'NORMAL'
        vt.convert_from = 'WORLD'
        vt.convert_to = 'CAMERA'
        nt.links.new(geo.outputs["Normal"], vt.inputs[0])
        return vt.outputs[0]
    return _emission_material("SpinNormal", build)


def _albedo_materials(ob):
    """Each of the object's materials as its base colour, emitted: the texture
    the upload's material samples for it, or the flat colour a built part
    carries."""
    import bpy
    out = []
    for i, src in enumerate(ob.data.materials):
        image = None
        flat = src.get("albedo") if src is not None else None
        if flat is not None:
            flat = tuple(flat)
        if src is not None and src.node_tree is not None and flat is None:
            bsdf = next((n for n in src.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if bsdf is not None and bsdf.inputs["Base Color"].is_linked:
                node = bsdf.inputs["Base Color"].links[0].from_node
                # (through any mix or colour nodes to the first image)
                stack = [node]
                while stack and image is None:
                    nd = stack.pop()
                    if nd.type == 'TEX_IMAGE' and nd.image is not None:
                        image = nd.image
                    for inp in nd.inputs:
                        for ln in inp.links:
                            stack.append(ln.from_node)
            if image is None:
                image = next((n.image for n in src.node_tree.nodes
                              if n.type == 'TEX_IMAGE' and n.image is not None), None)
        if image is None and flat is None and src is not None:
            # a procedural material (the wand's, the mace's): its flat colour
            flat = tuple(src.diffuse_color[:3])

        def build(nt, image=image, flat=flat):
            if image is not None:
                tex = nt.nodes.new("ShaderNodeTexImage")
                tex.image = image
                tex.interpolation = 'Closest'
                return tex.outputs["Color"]
            rgb = nt.nodes.new("ShaderNodeRGB")
            rgb.outputs[0].default_value = (*(flat or (0.5, 0.5, 0.5)), 1.0)
            return rgb.outputs[0]

        out.append(_emission_material(f"SpinAlbedo{i}", build))
    return out


def _render_setup(sc, threads):
    r = sc.render
    r.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 1
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 0
    sc.cycles.filter_width = 0.01
    sc.cycles.pixel_filter_type = 'BOX'
    if threads:
        r.threads_mode = 'FIXED'
        r.threads = threads
    r.resolution_x = r.resolution_y = RES * SUPER
    r.resolution_percentage = 100
    r.film_transparent = True
    r.use_persistent_data = True
    s = r.image_settings
    s.file_format = 'OPEN_EXR'
    s.color_depth = '32'
    s.exr_codec = 'NONE'
    sc.view_settings.view_transform = 'Standard'
    sc.view_settings.look = 'None'


def _render_to_array(path):
    import bpy
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path, check_existing=False)
    img.colorspace_settings.is_data = True
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    os.remove(path)
    return px.reshape(h, w, 4)[::-1]           # top row first


def _reduce(pos, normal, albedo, alpha):
    """SUPER x SUPER blocks to one pixel: covered where most of the block is,
    the mean of the covered samples' position, normal and colour."""
    h, w = alpha.shape
    n = SUPER * SUPER

    def blk(a):
        return a.reshape(h // SUPER, SUPER, w // SUPER, SUPER, *a.shape[2:]).swapaxes(1, 2) \
            .reshape(h // SUPER, w // SUPER, n, *a.shape[2:])

    A = blk(alpha) > 0.5
    cnt = A.sum(axis=2)
    keep = cnt * 2 >= n
    wgt = A[..., None].astype(np.float32)
    den = np.maximum(cnt, 1)[..., None]
    P = (blk(pos) * wgt).sum(axis=2) / den
    N = (blk(normal) * wgt).sum(axis=2)
    ln = np.linalg.norm(N, axis=2, keepdims=True)
    N = np.where(ln > 1e-6, N / np.maximum(ln, 1e-6), 0)
    C = (blk(albedo) * wgt).sum(axis=2) / den
    return keep, P.astype(np.float32), N.astype(np.float32), C.astype(np.float32)


class _Camera:
    """An orthographic camera aimed at the origin from an elevation, and the
    world-to-camera matrix the drawing works out depths with."""

    def __init__(self, sc):
        import bpy
        cam = bpy.data.cameras.new("SpinCam")
        cam.type = 'ORTHO'
        cam.clip_start = 0.01
        cam.clip_end = 100.0
        self.ob = bpy.data.objects.new("SpinCam", cam)
        sc.collection.objects.link(self.ob)
        sc.camera = self.ob

    def aim(self, elevation, size):
        from mathutils import Vector
        self.ob.data.ortho_scale = size
        e = math.radians(elevation)
        d = 10.0
        # looking north (+Y) from the south, tipped down by the elevation; from
        # straight above, the picture's up is north
        eye = Vector((0.0, -d * math.cos(e), d * math.sin(e)))
        if elevation >= 89.9:
            eye = Vector((0.0, -1e-4, d))
        self.ob.location = eye
        self.ob.rotation_euler = (Vector((0, 0, 0)) - eye).to_track_quat('-Z', 'Y').to_euler()

    def world_to_camera(self):
        import bpy
        bpy.context.view_layer.update()
        return np.array(self.ob.matrix_world.inverted(), np.float64)


def _frame_size(ob, pose):
    """The frame's width in metres: the item turning in it, from any of the
    three heights, with room round it."""
    P = np.array([tuple(v.co) for v in ob.data.vertices])
    r = float(np.max(np.hypot(P[:, 0], P[:, 1])))
    if pose == "upright":
        half_h = float(np.max(np.abs(P[:, 2])))
        lying = float(np.max(np.linalg.norm(P, axis=1)))
        return 2 * max(half_h, r, lying) * MARGIN
    return 2 * max(r, float(np.max(np.abs(P[:, 2])))) * MARGIN


def passes(cache, items=None, threads=0, frames=FRAMES, models=None):
    import bpy
    from mathutils import Euler
    os.makedirs(cache, exist_ok=True)
    for key, spec in ITEMS.items():
        if items and key not in items:
            continue
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        _render_setup(sc, threads)
        if spec["src"] == "build":
            ob = _build_sword(spec)
        elif spec["src"] == "one_handed":
            ob = _build_one_handed(key, spec, models or os.path.join(HERE, "..", "generic_feminine_model"))
        elif spec["src"] == "pickup":
            ob = PICKUPS[key](spec)
        else:
            ob = _load_model(spec)
        ob.rotation_mode = 'XYZ'
        size = _frame_size(ob, spec["pose"])
        cam = _Camera(sc)
        pos_mat, nrm_mat = _position_material(), _normal_material()
        albedo = _albedo_materials(ob)
        originals = list(ob.data.materials)
        vl = bpy.context.view_layer
        tmp = os.path.join(cache, f"_{key}.exr")
        out_dir = os.path.join(cache, key)
        os.makedirs(out_dir, exist_ok=True)
        # what the cached frames were rendered from: they are rendered again
        # if it has changed (the item's spec, its frame), not kept
        stamp = json.loads(json.dumps({"spec": spec, "frameWorldSize": round(size, 6), "frames": frames}))
        meta_path = os.path.join(out_dir, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as fh:
                if json.load(fh).get("stamp") != stamp:
                    for name in os.listdir(out_dir):
                        if name.endswith(".npz"):
                            os.remove(os.path.join(out_dir, name))
        meta = {"item": key, "length": spec["length"], "pose": spec["pose"], "frameWorldSize": size,
                "frames": frames, "cameras": {}, "tilt": {}, "stamp": stamp}
        for elev, angle in ELEVATIONS.items():
            cam.aim(angle, size)
            meta["cameras"][elev] = cam.world_to_camera().tolist()
            # from above an upright item lies flat (its long axis along x) to be seen at all;
            # a flat one ("lie": "x") on its back, its front up and its top to the north
            tilt = 90.0 if (elev == "top" and spec["pose"] == "upright") else 0.0
            meta["tilt"][elev] = tilt
            meta["lie"] = spec.get("lie", "y")
            for f, spin in enumerate(frame_angles(frames)):
                out = os.path.join(out_dir, f"{elev}_{f:02d}.npz")
                if os.path.exists(out):
                    continue
                if meta["lie"] == "x":
                    ob.rotation_euler = Euler((-math.radians(tilt), 0.0, math.radians(spin)), 'XYZ')
                else:
                    ob.rotation_euler = Euler((0.0, math.radians(tilt), math.radians(spin)), 'XYZ')
                vl.material_override = pos_mat
                a = _render_to_array(tmp)
                vl.material_override = nrm_mat
                b = _render_to_array(tmp)
                vl.material_override = None
                for i, m in enumerate(albedo):
                    ob.data.materials[i] = m
                c = _render_to_array(tmp)
                for i, m in enumerate(originals):
                    ob.data.materials[i] = m
                keep, P, N, C = _reduce(a[:, :, :3], b[:, :, :3], c[:, :, :3], a[:, :, 3])
                np.savez_compressed(out, keep=keep, pos=P, normal=N, albedo=C)
            print(f"[spin] {key} {elev}: {frames} frames", flush=True)
        with open(meta_path, "w") as fh:
            json.dump(meta, fh)


# ================================================================== draw (numpy, Pillow)

# Each item's parts, in order, and the rule that says which part a pixel is,
# from its colour (OKLab lightness L, chroma C, hue h in degrees) and where it
# is on the item at rest (x, y, z over the item's length: z from -0.5 at the
# bottom to 0.5 at the top; the axe's head and the crossbow's prod spread
# along y, the bow bends along x with its string at the -x side). The part
# names are what Larsons-Game's sprite/TierLook recolours for a weapon's
# tier: handle, blade (an edge, a point, the staff's crystal, the mace's
# head), body (a bow's limbs, a crossbow's stock), prod, wood (the staff's
# and the wand's shaft), tip (the wand's), fittings (guard, pommel, bands,
# metal work) and string - which no tier recolours.
def _sword_parts(L, C, h, x, y, z):
    return np.select([C > 0.065, L < 0.6], [1, 2], 0)


def _axe_parts(L, C, h, x, y, z):
    wood = (C > 0.028) & (L < 0.36) & (h > 20) & (h < 75)
    head = ((z > 0.12) & (np.abs(y) > 0.06)) | (z > 0.38)
    return np.select([wood & ~head, head], [0, 1], 2)


def _bow_parts(L, C, h, x, y, z):
    string = (x < -0.08) & (np.abs(z) < 0.44)
    grip = (L < 0.28) & (np.abs(z) < 0.08) & ~string
    return np.select([string, grip], [2, 1], 0)


def _crossbow_parts(L, C, h, x, y, z):
    grey = (C < 0.03) & (L > 0.5)
    string = grey & (np.abs(y) > 0.05)
    prod = (np.abs(y) > 0.08) & (z > 0.15) & ~string
    return np.select([string, grey, prod], [3, 2, 1], 0)


def _staff_parts(L, C, h, x, y, z):
    crystal = (C > 0.09) & (h > 260) & (h < 350)
    return np.where(crystal, 1, 0)


def _wand_parts(L, C, h, x, y, z):
    # its flat colours: the dark handle, the pale tip, the wood between
    return np.select([L < 0.49, L > 0.7], [1, 2], 0)


def _mace_parts(L, C, h, x, y, z):
    # the iron: the flanged head at the top, the knob and the rings below it
    iron = (C < 0.03) & (L > 0.5)
    return np.select([iron & (z > 0.15), iron], [0, 1], 2)


def _dagger_parts(L, C, h, x, y, z):
    # the bright steel blade, the darker iron guard and pommel, the leather grip
    return np.select([L < 0.5, L > 0.85], [2, 0], 1)


def _hanger_parts(L, C, h, x, y, z):
    # the grey shirt, the brown wood, the bright brass hook
    metal = (C > 0.05) & (L > 0.7)
    wood = (C > 0.03) & ~metal
    return np.select([wood, metal], [1, 2], 0)


def _shield_parts(L, C, h, x, y, z):
    # the blue face, the brown wooden back, the steel rim and boss
    face = (C > 0.05) & (h > 200) & (h < 300)
    wood = (C > 0.03) & (h < 120)
    return np.select([face, wood], [0, 2], 1)


def _forage_parts(L, C, h, x, y, z):
    # the painted fruit (red, orange or purple, saturated), the green leaves, the brown stem
    fruit = (C > 0.1) & ((h < 50) | (h > 260))
    leaf = (C > 0.04) & (h > 100) & (h < 175) & ~fruit
    return np.select([fruit, leaf], [0, 1], 2)


def _bloom_parts(L, C, h, x, y, z):
    # the painted pink petals, the pale blue crystal stem, the bright heart
    petals = (C > 0.1) & ((h < 20) | (h > 330))
    heart = (L > 0.9) & ~petals
    return np.select([petals, heart], [0, 2], 1)


def _saddle_parts(L, C, h, x, y, z):
    # the red pad (the part the game keeps red), the brown leather, the grey iron
    blanket = (C > 0.09) & ((h < 40) | (h > 330))
    iron = (C < 0.03) & (L > 0.45)
    return np.select([blanket, iron], [0, 2], 1)


def _meat_parts(L, C, h, x, y, z):
    # the painted red meat, the creamy fat, the pale grey bone
    meat = (C > 0.08) & ((h < 60) | (h > 300))
    fat = (C > 0.03) & ~meat
    return np.select([meat, fat], [0, 1], 2)


def _drumstick_parts(L, C, h, x, y, z):
    # the painted meat, the pale bone
    return np.where(C > 0.07, 0, 1)


def _hide_parts(L, C, h, x, y, z):
    # the painted fur, the dark leather thongs
    return np.where(L < 0.55, 1, 0)


def _feather_parts(L, C, h, x, y, z):
    # the painted vane, the pale quill
    return np.where(C > 0.08, 0, 1)


def _whetstone_parts(L, C, h, x, y, z):
    # the grey stone (the game's), the brown leather strap
    return np.where(C > 0.04, 1, 0)


def _studs_parts(L, C, h, x, y, z):
    # the grey metal domes (the game's), the brown leather strip
    return np.where(C > 0.04, 1, 0)


def _crystal_parts(L, C, h, x, y, z):
    # the saturated crystal (the game's), the grey rock
    return np.where(C > 0.06, 0, 1)


def _bundle_parts(L, C, h, x, y, z):
    # the red fletching (the game's), the brown shafts, the grey iron heads, the dark cord
    fletch = (C > 0.1) & ((h < 45) | (h > 320))
    iron = (C < 0.035) & (L > 0.3)
    cord = (L < 0.3) & ~fletch & ~iron
    return np.select([fletch, iron, cord], [0, 2, 3], 1)


def _scroll_parts(L, C, h, x, y, z):
    # the violet ribbon (the game's), the pale parchment
    ribbon = (C > 0.08) & (h > 260)
    return np.where(ribbon, 0, 1)


def _one_part(L, C, h, x, y, z):
    return np.zeros(np.shape(L), int)


def _bottle_parts(L, C, h, x, y, z):
    # the red dye, the tan cork and cord, the pale glass
    liquid = C > 0.12
    cork = (C > 0.03) & (h < 120) & ~liquid
    return np.select([liquid, cork], [0, 2], 1)


def _potion_parts(L, C, h, x, y, z):
    # the red brew and its froth (the game's), the pale glass, the brass collar
    liquid = (C > 0.12) & ((h < 50) | (h > 300))
    brass = (C > 0.04) & ~liquid & (h >= 50) & (h < 130)
    return np.select([liquid, brass], [0, 2], 1)


def _key_parts(L, C, h, x, y, z):
    # the gold of the key (the game's), the red stone in its bow
    return np.where((C > 0.1) & ((h < 50) | (h > 300)), 1, 0)


def _egg_parts(L, C, h, x, y, z):
    # the teal shell (the game's), the purple speckles (the game's too)
    return np.where((C > 0.05) & (h > 250), 1, 0)


def _orb_parts(L, C, h, x, y, z):
    # the blue crystal (the game's), the brass stand
    return np.where((C > 0.06) & (h > 200) & (h < 320), 0, 1)


def _horn_parts(L, C, h, x, y, z):
    # the pale horn (the game's), the brass bands, the dark strap
    metal = (C > 0.1) & (L > 0.55)
    strap = (L < 0.5) & ~metal
    return np.select([metal, strap], [1, 2], 0)


def _rod_parts(L, C, h, x, y, z):
    # the brown rod (the game's), the brass reel and rings, the pale line, the dark grip, the red float
    red = (C > 0.1) & ((h < 45) | (h > 320))
    metal = (C > 0.1) & (L > 0.55) & ~red
    string = (C < 0.03) & (L > 0.6)
    grip = (L < 0.32) & ~red & ~metal
    return np.select([metal, string, grip, red], [1, 2, 3, 4], 0)


def _fish_parts(L, C, h, x, y, z):
    # the blue body (the game's), the orange fins (the game's too), the dark eye
    fins = (C > 0.06) & (h < 120)
    eye = (C < 0.03) & (L < 0.3)
    return np.select([fins, eye], [1, 2], 0)


def _backpack_parts(L, C, h, x, y, z):
    # the leather sack and its darker flap (the game's), the green bedroll, the brass buckles, the dark straps
    metal = (C > 0.1) & (L > 0.55)
    cloth = (C > 0.05) & (h > 110) & (h < 190)
    strap = (L < 0.3) & ~metal & ~cloth
    return np.select([cloth, metal, strap], [1, 2, 3], 0)


# id: (its parts, the rule, how many shades of its own colour each part keeps)
PARTS = {
    "sword": (["blade", "fittings", "handle"], _sword_parts, [1, 1, 1]),
    "battle_axe": (["handle", "blade", "fittings"], _axe_parts, [2, 2, 2]),
    "longbow": (["body", "handle", "string"], _bow_parts, [2, 1, 1]),
    "crossbow": (["body", "prod", "fittings", "string"], _crossbow_parts, [2, 1, 1, 1]),
    "crystal_staff": (["wood", "blade"], _staff_parts, [3, 2]),
    "wand": (["wood", "handle", "tip"], _wand_parts, [1, 1, 1]),
    "mace": (["blade", "fittings", "handle"], _mace_parts, [1, 1, 2]),
    "dagger": (["blade", "fittings", "handle"], _dagger_parts, [1, 1, 1]),
    # the part the game recolours: the shirt's cloth (the rarity's colour),
    # the shield's face (the rarity's), the bottle's liquid (the dye's)
    "wearable_hanger": (["cloth", "wood", "fittings"], _hanger_parts, [1, 1, 1]),
    "armour_shield": (["face", "fittings", "wood"], _shield_parts, [1, 1, 1]),
    "dye_bottle": (["liquid", "glass", "cork"], _bottle_parts, [1, 1, 1]),
    # the part the game paints for each kind of picking
    "forage_berries": (["fruit", "leaf", "stem"], _forage_parts, [1, 1, 1]),
    "forage_sprig": (["flower", "leaf", "stem"], _forage_parts, [1, 1, 1]),
    "forage_fruit": (["fruit", "leaf", "stem"], _forage_parts, [1, 1, 1]),
    "forage_bloom": (["petals", "stem", "heart"], _bloom_parts, [1, 1, 1]),
    "saddle": (["blanket", "leather", "fittings"], _saddle_parts, [1, 2, 1]),
    # the part the game paints for each kind of thing hunted
    "hunt_meat": (["meat", "fat", "bone"], _meat_parts, [1, 1, 1]),
    "hunt_drumstick": (["meat", "bone"], _drumstick_parts, [1, 1]),
    "hunt_hide": (["fur", "cord"], _hide_parts, [2, 1]),
    "hunt_feather": (["vane", "quill"], _feather_parts, [1, 1]),
    "hunt_antler": (["antler"], _one_part, [2]),
    "hunt_wool": (["wool"], _one_part, [2]),
    # the part the game paints for each supply
    "supply_whetstone": (["stone", "leather"], _whetstone_parts, [2, 1]),
    "supply_wedge": (["iron"], _one_part, [2]),
    "supply_studs": (["metal", "leather"], _studs_parts, [1, 1]),
    "supply_crystal": (["crystal", "rock"], _crystal_parts, [2, 1]),
    "supply_arrows": (["fletching", "wood", "iron", "cord"], _bundle_parts, [1, 1, 1, 1]),
    "supply_bolts": (["fletching", "wood", "iron", "cord"], _bundle_parts, [1, 1, 1, 1]),
    "supply_ingot": (["metal"], _one_part, [2]),
    "supply_scroll": (["ribbon", "paper"], _scroll_parts, [1, 1]),
    "supply_coins": (["gold"], _one_part, [2]),
    # the part the game paints for each thing crafted, brewed, fished or found
    "craft_potion": (["liquid", "glass", "brass"], _potion_parts, [2, 1, 1]),
    "craft_key": (["metal", "gem"], _key_parts, [2, 1]),
    "craft_egg": (["shell", "spots"], _egg_parts, [2, 1]),
    "craft_orb": (["crystal", "metal"], _orb_parts, [2, 1]),
    "craft_horn": (["horn", "metal", "leather"], _horn_parts, [2, 1, 1]),
    "craft_rod": (["wood", "metal", "string", "grip", "float"], _rod_parts, [1, 1, 1, 1, 1]),
    "craft_fish": (["body", "fins", "eye"], _fish_parts, [2, 1, 1]),
    "craft_backpack": (["leather", "cloth", "metal", "strap"], _backpack_parts, [2, 1, 1, 1]),
}
for _k in SHIELD_KEYS:
    _mats = ROUND_SHIELD if _k == "round_shield" else _shield_shapes().MATERIALS[_k]
    PARTS[_k] = ([n.lower() for n, _c, _r, _o in _mats], _shield_rule(_k), [1] * len(_mats))
SHINY = {"blade", "fittings", "glass", "liquid", "fruit", "petals", "heart", "iron", "metal", "crystal", "gold",
         "gem", "shell", "body"}  # metal, crystal and glass: the parts with a glint
for _k in SHIELD_KEYS:
    for _n, _c, _r, _o in (ROUND_SHIELD if _k == "round_shield" else _shield_shapes().MATERIALS[_k]):
        if _o.get("metal") or _o.get("emission") or _o.get("coat", 0) >= 1:
            SHINY.add(_n.lower())
GLINT = 0.9                        # how square to the light a shiny pixel faces for its glint
LIGHT_ABOVE, SHADOW_BELOW = 0.62, -0.05  # a face turned to the viewer stays mid; turned to the light, light
SAME_TONE = 0.045                  # shades of a part closer than this (OKLab) are one
BASE_L = (0.22, 0.80)              # a material's own colour, kept off black and white for its bands
CHROMA = 1.2                       # ... and this much more saturated than the texture's
HUE_WEIGHT = 2.0                   # snapping to the palette: how much more a colour's hue counts than its lightness


def _pa():
    """The character art's colour science, palette and sheet layout
    (generic_feminine_model/feminine_model_pixel_art.py)."""
    sys.path.insert(0, os.path.join(HERE, "..", "generic_feminine_model"))
    import feminine_model_pixel_art as PA
    return PA


def _load_cache(cache, key):
    """meta.json and, per height, the passes of every frame: keep (F, n, n)
    and pos, normal, albedo (F, n, n, 3)."""
    d = os.path.join(cache, key)
    with open(os.path.join(d, "meta.json")) as fh:
        meta = json.load(fh)
    views = {}
    for elev in ELEVATIONS:
        fr = [np.load(os.path.join(d, f"{elev}_{f:02d}.npz")) for f in range(meta["frames"])]
        views[elev] = {k: np.stack([x[k] for x in fr]) for k in ("keep", "pos", "normal", "albedo")}
    return meta, views


def _lch(PA, albedo):
    lab = PA.lin_to_oklab(np.clip(albedo, 0, 1))
    return lab, lab[..., 0], np.hypot(lab[..., 1], lab[..., 2]), np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360


def _part_map(rule, lab_l, lab_c, lab_h, pos, length):
    p = pos / length
    return rule(lab_l, lab_c, lab_h, p[..., 0], p[..., 1], p[..., 2])


def _materials(PA, key, views, length):
    """The item's materials - (part, its colour in OKLab) - from the side
    view: each part's own shades by k-means, shades too alike merged, dark
    to light."""
    names, rule, shades = PARTS[key]
    v = views["side"]
    keep = v["keep"]
    lab, L, C, h = _lch(PA, v["albedo"][keep])
    part = _part_map(rule, L, C, h, v["pos"][keep], length)
    mats = []
    for i, name in enumerate(names):
        x = lab[part == i]
        if len(x) == 0:
            continue
        k = shades[i] if len(x) >= 60 * shades[i] else 1
        c = PA.kmeans(x, k, iters=40) if k > 1 else x.mean(0, keepdims=True)
        c = c[np.argsort(c[:, 0])]
        kept = [c[0]]
        for cc in c[1:]:
            if np.linalg.norm(cc - kept[-1]) < SAME_TONE:
                kept[-1] = (kept[-1] + cc) / 2
            else:
                kept.append(cc)
        mats += [(name, cc) for cc in kept]
    return mats


def _material_map(PA, key, v, mats, length):
    """Material index (F, n, n) of every covered pixel, -1 elsewhere."""
    names, rule, _ = PARTS[key]
    keep = v["keep"]
    out = np.full(keep.shape, -1, np.int16)
    lab, L, C, h = _lch(PA, v["albedo"][keep])
    part = _part_map(rule, L, C, h, v["pos"][keep], length)
    best = np.full(len(lab), -1, np.int16)
    best_d = np.full(len(lab), np.inf)
    for m, (name, c) in enumerate(mats):
        on = part == names.index(name)
        d = ((lab - c) ** 2).sum(-1)
        better = on & (d < best_d)
        best[better], best_d[better] = m, d[better]
    out[keep] = best
    # a lone pixel unlike its four neighbours, which agree, takes theirs
    return PA.despeckle(out, out >= 0).astype(np.int16)


def _rotation(tilt, spin, lie="y"):
    """Blender's Euler((0, tilt, spin), 'XYZ') as a matrix: Rz @ Ry - or, for
    an item that lies on its back, Euler((-tilt, 0, spin)): Rz @ Rx."""
    t, s = math.radians(tilt), math.radians(spin)
    rz = np.array([[math.cos(s), -math.sin(s), 0], [math.sin(s), math.cos(s), 0], [0, 0, 1]])
    if lie == "x":
        t = -t
        rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
        return rz @ rx
    ry = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    return rz @ ry


def _depth(meta, elev, pos):
    """Distance from the camera (metres) of every pixel of every frame."""
    M = np.asarray(meta["cameras"][elev])
    out = np.empty(pos.shape[:3])
    for f, spin in enumerate(frame_angles(meta["frames"])):
        world = pos[f] @ _rotation(meta["tilt"][elev], spin, meta.get("lie", "y")).T
        out[f] = -(world @ M[2, :3] + M[2, 3])
    return out


def _bands(PA, v, mats, mat):
    """0 shadow, 1 mid, 2 light, 3 glint - from the normals, softened over a
    pixel round each so the bands do not break up into specks."""
    keep = v["keep"]
    s, w = PA.box(v["normal"].astype(np.float64), keep.astype(np.float64), 1)
    nrm = s / np.maximum(w, 1e-6)[..., None]
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    # (the normal pass's camera space looks down +z; the light's has z to the viewer)
    d = nrm @ (PA.LIGHT * [1.0, 1.0, -1.0])
    band = np.where(d > LIGHT_ABOVE, 2, np.where(d > SHADOW_BELOW, 1, 0))
    shiny = np.array([n in SHINY for n, _ in mats] + [False])[mat]
    band = np.where(shiny & (d > GLINT), 3, band)
    return PA.despeckle(band, keep)


def _lines(keep, depth, step):
    """0 no line, 1 inner (where the item passes in front of itself), 2 outer
    (round its silhouette) - only where it is three pixels across, so a
    string or a slim limb keeps its colour rather than turning into line."""
    F, n, _ = keep.shape

    def at(a, dy, dx, fill):
        p = np.pad(a, ((0, 0), (2, 2), (2, 2)), constant_values=fill)
        return p[:, 2 + dy:2 + dy + n, 2 + dx:2 + dx + n]

    out = np.zeros(keep.shape, np.int8)
    dep = np.where(keep, depth, np.inf)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        thick = at(keep, -dy, -dx, False) & at(keep, -2 * dy, -2 * dx, False)
        across = at(keep, dy, dx, False) & at(keep, -dy, -dx, False)
        q = at(keep, dy, dx, False)
        back = at(dep, -dy, -dx, np.inf)
        with np.errstate(invalid="ignore"):
            # where its own surface would be over there, from its slope here
            expect = np.where(np.isfinite(back), 2 * dep - back, dep)
            behind = keep & q & (at(dep, dy, dx, np.inf) - expect > step)
        out = np.maximum(out, np.where(keep & ~q & thick, 2, 0))
        out = np.maximum(out, np.where(behind & (thick | across) & (out < 2), 1, 0))
    return out


def _labels(PA, mats):
    """Six colours (OKLab) for every material: shadow, mid, light, glint,
    inner line, outer line - the character art's shading of its own colour,
    a little more saturated, kept off black and white."""
    base = np.array([c for _, c in mats]) * [1.0, CHROMA, CHROMA]
    base[:, 0] = np.clip(base[:, 0], *BASE_L)
    out = []
    for b in base:
        fills = [PA.shade(b[None], np.array([k]))[0] for k in (0, 1, 2, 3)]
        out += fills + [PA.line_colour(b[None], np.array([False]))[0],
                        PA.line_colour(b[None], np.array([True]))[0]]
    return np.array(out)


def _snap(PA, pal, lab):
    """The palette colour (sRGB8) of every label colour: fills (shadow to
    glint) from the palette's fills, lines from its lines - the nearest, with
    hue counting double, so a warm grey's light band does not land on a
    blue-grey a shade lighter, nor a brown's line on a green-black."""
    w = np.sqrt([1.0, HUE_WEIGHT, HUE_WEIGHT])
    fill = np.arange(len(lab)) % LABELS_PER_MAT < 4
    out = np.zeros((len(lab), 3), np.uint8)
    n_fills = len(pal.fills)
    out[fill] = pal.rgb[:n_fills][PA.nearest(lab[fill] * w, pal.fills * w)]
    out[~fill] = pal.rgb[n_fills:][PA.nearest(lab[~fill] * w, pal.lines * w)]
    return out


def draw_item(PA, pal, cache, key, out_root):
    meta, views = _load_cache(cache, key)
    length, size = meta["length"], meta["frameWorldSize"]
    mats = _materials(PA, key, views, length)
    plte = _snap(PA, pal, _labels(PA, mats))
    step = max(0.02, 2.5 * size / RES)
    out_dir = os.path.join(out_root, key, "spin_px128")
    os.makedirs(out_dir, exist_ok=True)
    sheets = {}
    for elev in ELEVATIONS:
        v = views[elev]
        mat = _material_map(PA, key, v, mats, length)
        band = _bands(PA, v, mats, mat)
        ln = _lines(v["keep"], _depth(meta, elev, v["pos"]), step)
        idx = np.where(mat >= 0, mat * LABELS_PER_MAT + band, -1).astype(np.int16)
        on = (ln > 0) & (mat >= 0)
        idx[on] = mat[on] * LABELS_PER_MAT + np.where(ln[on] == 2, 5, 4)
        PA.sheet_image(idx, RES, plte).save(os.path.join(out_dir, f"spin_{elev}.png"), optimize=True)
        sheets[elev] = idx
    with open(os.path.join(out_dir, "profile.json"), "w") as fh:
        json.dump({"frameWidth": RES, "frameHeight": RES, "frameWorldSize": round(size, 4),
                   "pivotHeight": 0.0, "fps": round(meta["frames"] / TURN_SECONDS, 4),
                   "pixelArt": True, "frames": meta["frames"], "length": length}, fh, indent=1)
    with open(os.path.join(out_dir, "variants.json"), "w") as fh:
        json.dump({"version": 1, "labels": len(mats) * LABELS_PER_MAT, "default": {}, "channels": {}}, fh)
    parts = {}
    for m, (name, _) in enumerate(mats):
        parts.setdefault(name, []).append(m)
    with open(os.path.join(out_dir, "parts.json"), "w") as fh:
        json.dump({"labelsPerMaterial": LABELS_PER_MAT, "parts": parts,
                   "materials": [name for name, _ in mats]}, fh, indent=1)
    print(f"[spin] drew {key}: {len(mats)} materials ({', '.join(n for n, _ in mats)})", flush=True)
    return sheets, plte


def draw(cache, out_root, items=None, preview=None, palette=PALETTE):
    PA = _pa()
    pal = PA.load_palette(palette)
    shots = {}
    for key in ITEMS:
        if items and key not in items:
            continue
        shots[key] = draw_item(PA, pal, cache, key, out_root)
    if preview:
        contact_sheet(shots, preview)


def contact_sheet(shots, path, scale=1, every=4):
    """Every fourth frame of every item from each height, over a ground grey."""
    from PIL import Image
    rows = []
    for key, (sheets, plte) in shots.items():
        colours = np.vstack([[[150, 156, 168]], np.asarray(plte, np.int64)])
        for elev, idx in sheets.items():
            tiles = [colours[np.where(fr >= 0, fr + 1, 0)] for fr in idx[::every]]
            rows.append(np.concatenate(tiles, axis=1))
    sheet = np.concatenate(rows, axis=0).astype(np.uint8)
    Image.fromarray(sheet).resize((sheet.shape[1] * scale, sheet.shape[0] * scale), Image.NEAREST).save(path)


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    cmd, rest = argv[0], argv[1:]
    opts = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in rest if "=" in a}
    args = [a for a in rest if "=" not in a]
    items = opts["items"].split(",") if "items" in opts else None
    if cmd == "passes":
        passes(args[0], items, int(opts.get("threads", 0)), int(opts.get("frames", FRAMES)), opts.get("models"))
    elif cmd == "draw":
        draw(args[0], args[1], items, opts.get("preview"), opts.get("palette", PALETTE))
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(argv))
