"""Rooms and surfaces as Larson's Arcade loads them.

  to_game.py surfaces <folder> [key ...]     the textures, each as three pictures the game packs for the graphics card
  to_game.py tomb <folder>                   the crypt one plays in, tomb_hall.py: tomb.shapes, tomb.json and tomb.ground
  to_game.py pieces <folder> [family ...]    the pieces all other rooms are put together from (masonry.py): <family>.shapes, .json and .ground
  to_game.py graveyard <folder>              the churchyard one plays in, churchyard.py: the same three, with the clouds' noise for its sky
  to_game.py guns <folder> [type ...]        the guns of guns.py: all the parts of a type in one file, what moves and what it shoots as well
  to_game.py items <folder>                  the powerups and grenades of items.py, all in one file
  to_game.py shop <folder>                   the cabinet of shop.py, and the lamp in each of its niches
  to_game.py box|shrine|signs <folder>       what relics.py makes, in the pieces that move
  to_game.py ledger|leaf|wing <folder>       what moves in the rooms: the slab over a grave in the tomb's floor, the one in its doorways, a wing of the graveyard's gates
  to_game.py ghost <folder>                  the ghost of monsters.py, its hem at 0, 0, 0
  to_game.py mummy <folder>                  the mummy of monsters.py in mid step, standing at 0, 0, 0

A room is two files. The .shapes holds its shapes, one mesh for each surface, y up: next to where a corner is, which way it
faces and where it lies on a texture, its marks hold the kit's own numbers (the part's ``seed``; ``edge``; ``rim``, or how much
of the ground is path; the fourth is spare). The .json holds everything else: what each surface
is made of (kit.surface's own words), the lamps, the flames, the fog and the sky, where to stand to see the target picture.
"""
import json
import math
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit
from hull import spin as hull_spin

SURFACES = {}                                       # what kit.surface, kit.plain and kit.glow were asked for, by material name
# how many pixels wide each texture is in the game: about 1,000 a metre for what makes up the walls and floors, less for small things
SIZES = {"stone": 2048, "granite": 2048, "blocks": 2048, "flags": 2048, "rock": 2048, "mud": 2048, "soil": 2048, "slate": 1024, "wood": 1024, "bark": 1024,
         "iron": 1024, "steel": 512, "brass": 512, "walnut": 1024, "leather": 512, "bone": 512, "linen": 512, "hide": 1024,
         "brick": 2048, "hewn": 2048, "ossuary": 2048, "tiles": 2048, "trodden": 1024, "plaster": 2048, "straw": 1024}


PICTURES = ("panes", "quarries")                                            # these are one picture each, not something that goes on for ever


def listen():
    """Notes what each material is asked to be, as it is made."""
    def noting(make, note):
        def f(name, *a, **k):
            SURFACES[name] = note(*a, **k)
            return make(name, *a, **k)
        return f
    kit.surface = noting(kit.surface, lambda key, **k: {"texture": key, **k})
    kit.plain = noting(kit.plain, lambda colour, rough=0.5, metal=0.0, glow=0.0, alpha=1.0, glow_colour=None, sub=0.0:
                       {"colour": colour, "rough": rough, "metal": metal, "alpha": alpha, "glow": [*(glow_colour or colour), glow]})
    kit.glow = noting(kit.glow, lambda colour, strength: {"colour": (0, 0, 0), "rough": 1.0, "glow": [*colour, strength]})
    kit.glass = noting(kit.glass, lambda colour=(1, 1, 1), rough=0.03, tint=0.0: {"glass": True, "colour": colour, "rough": rough, "tint": tint})
    kit.spark = noting(kit.spark, lambda colour, strength, scale=60.0, dark=0.15: {"spark": True, "colour": colour, "strength": strength, "scale": scale, "dark": dark})


# ---------------------------------------------------------------------------------------------------------------- shapes

def y_up(P):
    return np.stack([P[..., 0], P[..., 2], -P[..., 1]], -1)


def inside_out(ob, place, vert, start, count):
    """Which faces of a cloth look at what it lies on: each strip as a whole, by most of its faces. (A sheet has two sides, and
    the game works out how open it lies on the side its corners look to.)"""
    from mathutils.bvhtree import BVHTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    V, F = [], []
    for o in kit.bpy.data.objects:                              # everything but the cloth itself
        if o.type == "MESH" and o is not ob:
            n = len(V)
            V += [o.matrix_world @ v.co for v in o.data.vertices]
            F += [[n + i for i in f.vertices] for f in o.data.polygons]
    under = BVHTree.FromPolygons(V, F)
    faces = [vert[a:a + n] for a, n in zip(start, count)]
    first = np.repeat(vert[start], count)
    strip = connected_components(coo_matrix((np.ones(len(vert)), (first, vert)), (len(place), len(place))), directed=False)[1][vert[start]]
    votes = np.zeros(strip.max() + 1)
    for k, f in zip(strip, faces):
        P = place[f]
        n, c = np.cross(P[2] - P[0], P[-1] - P[1]) if len(f) > 3 else np.cross(P[1] - P[0], P[2] - P[0]), P.mean(0)
        near = under.find_nearest(c)[0]
        votes[k] += (n @ (c - np.array(near))) / (np.linalg.norm(c - np.array(near)) + 1e-6)
    kit.log(ob.name, "strips:", len(votes), "inside out:", int((votes < 0).sum()))
    return votes[strip] < 0


def corners(ob, fine=None):
    """An object's triangles by material: {name: (places, ways, uvs, marks, triangles)}, y up. fine: a flat one is cut this small."""
    bpy = kit.bpy
    cloth = False
    for m in list(ob.modifiers):
        if m.type == "SOLIDIFY":                                                    # (cloth has a back in the game without one)
            ob.modifiers.remove(m)
            cloth = True
    if ob.modifiers:
        whole = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        ob.modifiers.clear()
        ob.data = whole
    if fine:
        import bmesh
        b = bmesh.new()
        b.from_mesh(ob.data)
        far = max(e.calc_length() for e in b.edges)
        for axis in range(2):
            lo, hi = min(v.co[axis] for v in b.verts), max(v.co[axis] for v in b.verts)
            for c in np.arange(lo + fine, hi - fine / 2, fine):
                bmesh.ops.bisect_plane(b, geom=b.verts[:] + b.edges[:] + b.faces[:], plane_co=[c if i == axis else 0 for i in range(3)], plane_no=[float(i == axis) for i in range(3)])
        b.to_mesh(ob.data)
        b.free()
    me = ob.data
    me.calc_loop_triangles()
    nt, nl = len(me.loop_triangles), len(me.loops)
    get = lambda what, name, n, t=np.float32: (lambda a: (what.foreach_get(name, a), a)[1])(np.empty(n, t))
    loops, face = get(me.loop_triangles, "loops", nt * 3, np.int32), get(me.loop_triangles, "polygon_index", nt, np.int32)
    vert = get(me.loops, "vertex_index", nl, np.int32)
    place = get(me.vertices, "co", len(me.vertices) * 3).reshape(-1, 3)
    way = get(me.corner_normals, "vector", nl * 3).reshape(-1, 3)
    M = np.array(ob.matrix_world, np.float32)
    place, way = place @ M[:3, :3].T + M[:3, 3], way @ np.linalg.inv(M[:3, :3])
    way /= np.linalg.norm(way, axis=1, keepdims=True) + 1e-12
    if cloth:
        turned = inside_out(ob, place, vert, get(me.polygons, "loop_start", len(me.polygons), np.int32), get(me.polygons, "loop_total", len(me.polygons), np.int32))
        way[np.repeat(turned, get(me.polygons, "loop_total", len(me.polygons), np.int32))] *= -1
        loops = loops.reshape(-1, 3)
        loops[turned[face]] = loops[turned[face]][:, ::-1]
        loops = loops.ravel()
    uv = get(me.uv_layers[0].data, "uv", nl * 2).reshape(-1, 2) if me.uv_layers else np.zeros((nl, 2), np.float32)
    mark = np.zeros((nl, 4), np.float32)
    mark[:, 3] = 1
    of = get(me.polygons, "loop_total", len(me.polygons), np.int32)
    for i, name in enumerate(("seed", "edge")):
        if name in me.attributes:
            mark[:, i] = np.repeat(get(me.attributes[name].data, "value", len(me.polygons)), of)
    for name in ("rim", "path"):
        if name in me.attributes:
            mark[:, 2] = get(me.attributes[name].data, "value", len(me.vertices))[vert]
    mat = get(me.polygons, "material_index", len(me.polygons), np.int32)[face]
    out = {}
    for m in np.unique(mat):
        l = loops.reshape(-1, 3)[mat == m].ravel()
        # (only what is made for it lies where its own coordinates say: wood has its grain along it)
        own = uv[l] * bool(SURFACES.get(me.materials[int(m)].name, {}).get("uv"))
        rows = np.concatenate([place[vert[l]], way[l], own, mark[l]], 1)
        key = np.round(rows * np.array([1e4] * 3 + [500] * 3 + [1e4] * 2 + [255] * 4)).astype(np.int64)
        _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
        r, t = rows[first], back.reshape(-1, 3)
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        out[me.materials[int(m)].name] = (y_up(r[:, :3]), y_up(r[:, 3:6]), r[:, 6:8] * [1, 1], r[:, 8:], t)
    return out


def write_shapes(path, meshes):
    """meshes: [(name, material, places, ways, uvs, marks, triangles)]. A small file for the game: numbers in 16 bits or less,
    each as how far it is from the one before, low bytes and high bytes apart, and all of it packed (RoomFile.java reads it).

    "LSH1", how long the list is, the list of meshes (json), and then, packed as one: for each mesh the places (3 numbers a
    corner, between "lo" and "hi"), the ways (2 a corner, the ball folded out into a square), the uvs (2, only if "uv" says
    between what), the marks (4 bytes), and the triangles (3 corners each)."""
    import zlib
    head, body = [], []

    def put(a, bits):
        """Whole numbers, one row a corner: each column by itself, as steps, its bytes sorted by weight."""
        for c in a.T:
            step = np.diff(c.astype(np.int64), prepend=0)
            step = np.where(step < 0, -2 * step - 1, 2 * step).astype(np.uint32)
            for k in range(0, bits, 8):
                body.append((step >> k & 255).astype(np.uint8).tobytes())

    def even(a):
        lo, hi = a.min(0), a.max(0)
        return np.rint((a - lo) / np.maximum(hi - lo, 1e-9) * 65535).astype(np.int64), [float(v) for v in lo], [float(v) for v in hi]

    for name, mat, P, N, T, C, F in meshes:
        order = np.full(len(P), -1, np.int64)                       # corners in the order the triangles come by them
        flat = F.ravel()
        first = np.sort(np.unique(flat, return_index=True)[1])
        order[flat[first]] = np.arange(len(first))
        old = flat[first]
        P, N, T, C, F = P[old], N[old], T[old], C[old], order[F]
        p, lo, hi = even(P.astype(np.float64))
        n = N / np.maximum(np.abs(N).sum(1, keepdims=True), 1e-9)
        o = n[:, :2].copy()
        under = n[:, 2] < 0
        o[under] = (1 - np.abs(n[under][:, 1::-1])) * np.where(n[under][:, :2] < 0, -1, 1)
        h = {"name": name, "made": mat, "corners": len(P), "triangles": len(F), "lo": lo, "hi": hi}
        put(p, 24)
        put(np.rint((o + 1) / 2 * 2047).astype(np.int64), 16)
        if np.any(T):
            t, a, b = even(T.astype(np.float64))
            h["uv"] = [*a, *b]
            put(t, 24)
        put((np.clip(C, 0, 1) * 255 + 0.5).astype(np.int64), 16)
        put(F.reshape(-1, 1), 24 if len(P) < 1 << 22 else 32)
        head.append(h)
    head = json.dumps(head, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<4sI", b"LSH1", len(head)) + head + zlib.compress(b"".join(body), 9))
    kit.log(path, f"{os.path.getsize(path) / 1e6:.1f} MB,", sum(len(m[6]) for m in meshes), "triangles,", sum(len(m[2]) for m in meshes), "corners")


def tidy(v):
    """Numbers short enough to read, wherever they are."""
    if isinstance(v, dict):
        return {k: tidy(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [tidy(x) for x in v]
    return round(float(v), 5) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, np.integer) else v


def write_room(folder, name, room, fine=()):
    """Every shape in the scene but its cards, and ``room`` (the rest of what the game needs to know) beside it."""
    kit.bpy.context.view_layer.update()                         # (until then Blender has every new one at 0, 0, 0)
    meshes = []
    for ob in kit.bpy.data.objects:
        if ob.type != "MESH" or not ob.data.materials or ob.data.materials[0].name.startswith("card "):
            continue
        for mat, arrays in corners(ob, dict(fine).get(ob.name)).items():
            if SURFACES[mat].get("texture") in PICTURES:
                arrays[3][:, 0] = 0                                                 # (a window's picture sits where it is, in every one)
            meshes.append((ob.name, mat, *arrays))
    for m in meshes:
        kit.log(f"  {m[0]:<20} {m[1]:<16} {len(m[6]):>8} triangles {len(m[2]):>8} corners")
    write_shapes(os.path.join(folder, name + ".shapes"), meshes)
    write_json(folder, name, room, {m[1] for m in meshes})


def write_json(folder, name, room, used):
    room["surfaces"] = {k: dict(v) for k, v in SURFACES.items() if k in used}
    for v in room["surfaces"].values():
        if "texture" in v:
            v["metres"] = 1.0 if v["texture"] in PICTURES else float(open(os.path.join(kit.TEXTURES, v["texture"] + ".txt")).read().split()[0])
    with open(os.path.join(folder, name + ".json"), "w") as f:
        body = json.dumps(tidy(room), indent=1)
        f.write(__import__("re").sub(r"\[\s+([-\d.,\se]+?)\s+\]", lambda m: "[" + " ".join(m.group(1).split()) + "]", body) + "\n")
    kit.log(name + ".json:", ", ".join(sorted(v["texture"] for v in room["surfaces"].values() if "texture" in v)))


def write_thing(folder, name, obs, more=()):
    """One thing that can stand anywhere: its shapes round its own middle, and what they are made of."""
    meshes = [(ob.name, mat, *arrays) for ob in obs for mat, arrays in corners(ob).items()]
    write_shapes(os.path.join(folder, name + ".shapes"), meshes)
    write_json(folder, name, {"name": name, **dict(more)}, {m[1] for m in meshes})


def lamp(at, colour, watts, kind, **more):
    return {"at": y_up(np.array(at, float)), "colour": colour, "watts": watts, "kind": kind, **more}


def cards(folder):
    """The flat pictures in the scene that are not flames (the game draws those itself), each where it hangs; its file goes into the folder."""
    import shutil
    kit.bpy.context.view_layer.update()                         # (as in write_room)
    out = []
    for o in kit.bpy.data.objects:
        if o.type != "MESH" or not o.data.materials or not o.data.materials[0].name.startswith("card ") or o.name.startswith(("flame", "fire")):
            continue
        _, picture, strength = o.data.materials[0].name.split(" ")
        c = [np.array(o.matrix_world @ v.co) for v in o.data.vertices]
        if os.path.abspath(os.path.dirname(picture)) != os.path.abspath(folder):
            shutil.copy(picture, folder)
        out.append({"from": y_up(c[0]), "side": y_up(c[1] - c[0]), "up": y_up(c[3] - c[0]), "picture": os.path.basename(picture), "glow": float(strength)})
    return out


FIRES = 2.4                                                      # so many times stronger than in the picture every lamp of the tomb shines


def tomb(folder):
    """The tomb one plays in (tomb_hall.py), with what the rules know of it in tomb.ground."""
    import tomb as t
    import tomb_hall as hall
    from graveyard import water
    kit.fresh()
    m = {**t.materials(), "water": water(), "glass": kit.glass("lamp glass")}
    light, slabs, hull = hall.build(m)
    SURFACES["water"]["ripples"] = True
    for k, more in (("stone", 1.0), ("floor", 1.0), ("rubble", 1.0), ("vault", 0.6), ("carved stone", 0.6)):          # (grayer stone, for the same reason as the paler fires)
        SURFACES[k]["tint"] = [t * (1 + more * by) for t, by in zip(SURFACES[k].get("tint", (1, 1, 1)), (-0.10, -0.02, 0.10))]
    hx, hy, _ = hall.HOLE
    foot, top = np.array([-0.25, 0.65, 0.9]), np.array([hx, hy, hall.TOP + hall.HIGH])
    hole = foot + (top - foot) * (17.5 - foot[2]) / (top[2] - foot[2])
    south = hall.AISLE + 4 * hall.BAY
    room = {
        "name": "tomb",
        "stand": {"at": y_up(np.array([-0.50, 2.4 - south, 1.65])), "look": y_up(np.array([0.35, -8.0, 1.98])), "across": 80},
        # the way the speed test's camera takes (where, and what it looks at)
        "walk": [-hall.OUT, -hall.OUT, hall.OUT, south],
        "tour": tour([((-0.50, 2.4 - south, 1.65), (0.35, -8.0, 1.98)), ((-0.3, -12.0, 1.65), (0.3, 0.0, 1.7)), ((-2.0, -4.2, 1.65), (0.6, 0.6, 1.4)), ((-4.4, 0.6, 1.65), (-14.0, 0.0, 1.8)),
                      ((-11.6, 1.6, 1.65), (-12.2, 12.0, 1.4)), ((-12.2, 5.0, 1.65), (-12.2, 14.0, 1.2)), ((-12.35, 9.2, 1.65), (-10.5, 15.0, 1.2)), ((-11.8, 12.2, 1.65), (0.0, 12.4, 1.6)), ((-8.6, 12.35, 1.65), (2.0, 12.0, 1.7)), ((-4.6, 12.2, 1.65), (2.0, 8.0, 1.8)), ((-0.6, 11.0, 1.65), (1.5, 2.0, 1.9)), ((4.3, 12.2, 1.65), (14.0, 14.0, 1.2)), ((8.2, 12.35, 1.65), (14.0, 12.4, 1.3)), ((10.6, 12.3, 1.65), (14.5, 9.0, 1.3)), ((11.8, 11.1, 1.65), (12.6, 3.0, 1.5)), ((12.2, 8.0, 1.65), (10.0, 0.0, 1.6)),
                      ((11.8, 3.6, 1.65), (3.0, 0.0, 1.6)), ((8.4, 0.7, 1.65), (0.0, 0.0, 1.5)), ((4.7, -1.2, 1.65), (-0.4, 0.3, 1.7)), ((4.4, -4.2, 1.65), (-0.4, 0.4, 1.8))]),
        "inside": True,
        "exposure": 1.65, "saturation": 1.0,
        # (these halls are wider than the tomb of the picture: with its fires, its haze and all that comes back from the walls they
        # are brown from end to end; so the fires are stronger, and it stays dark between them)
        "bounce": 0.45, "faint": round(0.012 * FIRES, 4),
        "sky": {"colour": [0.05 * 0.35, 0.075 * 0.35, 0.12 * 0.35]},
        "fog": {"thick": 0.0022, "low": 0.020, "top": 0.55, "colour": [0.012, 0.022, 0.034], "lit": 0.0055, "drift": 0.55, "beam": 14.0},
        "beam": {"from": y_up(hole), "to": y_up(foot), "colour": t.MOON, "watts": 34000.0, "cone": 28.0, "soft": 0.35,
                 # (its shaft in the fog, 1.7 m to each side where it ends, a little below the floor: how wide a metre from the lamp)
                 "shaft": round(1.7 / (float(np.linalg.norm(foot - hole)) + 0.9), 4)},
        "lamps": [lamp(a, c, w, "fire" if c == hall.FIRE else "candle") for a, c, w in light.lamps]
                 + [lamp(a, t.MOON, w, "glow", size=s, to=y_up(to)) for a, to, w, s in light.cold]
                 + [lamp((0.2, -0.1, 2.5), t.MOON, 36.0, "glow", size=0.6)],                        # what the lit stones under the hole send out all round
        "flames": [{"at": y_up(np.array(a)), "height": h, "kind": k} for a, h, k in light.flames],
        "things": [{"thing": "ledger", "at": y_up(np.array(a)), "turn": turned((0, 0, r))} for a, r, _ in slabs]
                  + [{"thing": "leaf", "at": y_up(hull_spin((0, hall.AISLE + n * hall.BAY + 0.40, 0), turn)), "turn": turned((0, 0, math.radians(turn)))} for _, turn, n in hall.ARMS],
    }
    for l in room["lamps"]:
        l["watts"] = round(l["watts"] * FIRES, 2)
    write_room(folder, "tomb", room)
    hull.write(os.path.join(folder, "tomb.ground"))
    kit.log("tomb.ground:", hull.triangles(), "triangles,", len(hull.places["graves"]), "graves,", len(room["lamps"]), "lamps,", len(room["flames"]), "flames")


def ledger(folder):
    """The slab over a grave in the floor, its top at 0, 0, 0."""
    import graves as g
    import tomb as t
    kit.fresh()
    p = kit.Piece(5)
    g.ledger(p)
    write_thing(folder, "ledger", [p.make("ledger", [t.materials()["carved"]])])


def leaf(folder):
    """The slab of stone that closes a doorway of the tomb: 2.4 m wide with a pointed top, what is carved on it looking toward -y."""
    import graves as g
    import tomb as t
    kit.fresh()
    p = kit.Piece(6)
    g.leaf(p)
    write_thing(folder, "leaf", [p.make("leaf", [t.materials()["carved"]])])


def outdoors():
    """What the game draws in a way of its own out of doors, after the materials have been made: the ground, water, windows with light behind them."""
    metres, deep = zip(*[(float(x) for x in open(os.path.join(kit.TEXTURES, k + ".txt")).read().split()) for k in ("soil", "mud")])
    # the ground is mud where people walk and dead turf beside it: ground_material() of graveyard.py, which the game has too
    SURFACES["ground"] = {"texture": "soil", "over": "mud", "metres over": metres[1], "bump": 0.075 / deep[0], "bump over": 0.075 / deep[1], "ground": True,
                          "grass": 42, "tall": 0.34}                                               # the game sows it: tufts a square metre, and how tall the tallest are
    SURFACES["water"]["ripples"] = True
    for name, picture, strength in (("chapel glass", "panes", 3.4), ("cold glass", "panes", 0.9), ("moonlit glass", "quarries", 1.0)):
        SURFACES[name] = {"texture": picture, "uv": True, "vary": 0.0, "wear": 0, "grime": 0, "shine": strength}


def graveyard(folder):
    """The graveyard one plays in (churchyard.py), with what the rules know of it in graveyard.ground."""
    import churchyard as c
    import graveyard as gy
    from PIL import Image
    kit.fresh()
    glass = gy.panes(os.path.join(folder, "panes.png"))
    m = {**gy.materials(), "window": gy.lit_glass("chapel glass", glass, 3.4), "cold window": gy.lit_glass("cold glass", glass, 0.9), "coal": kit.glow("coal", (1.0, 0.22, 0.03), 5.0),
         "far window": kit.glow("far window", (1.0, 0.56, 0.20), 2.6), "yard": kit.surface("yard stone", "granite", moss=0.75, low=0.6, grime=0.8, wear=0.45, vary=0.22, tint=(0.86, 0.88, 0.86)),
         "flags": kit.surface("flagstones", "flags", moss=0.35, low=0.0, grime=0.6, wear=0, vary=0.0, tint=(0.74, 0.77, 0.80))}
    light, land, hull = c.build(m)
    outdoors()
    at = lambda x, y, up=1.65: (x, y, land.height(x, y) + up)
    top = lambda x, y, up=1.65: (x, y, c.HIGH + up)
    room = {
        "name": "graveyard",
        "stand": {"at": y_up(np.array(at(0.35, -41.0))), "look": y_up(np.array((-0.6, 0.0, 4.6))), "across": 80},
        "walk": [-c.HALF + 0.6, -c.HALF + 0.6, c.HALF - 0.6, c.HALF - 0.6],
        "tour": tour([(at(0.35, -41.0), (-0.6, 0.0, 4.6)), (at(0.5, -33.0), (-0.8, 0.0, 4.6)), (at(-0.3, -24.0), (8.0, -10.0, 2.0)), (at(-2.0, -15.5), (-22.0, -14.0, 1.2)), (at(-8.0, -9.4), (-30.0, -28.0, 0.4)),
                      (at(-14.5, -7.0), (-24.0, 14.0, 2.0)), (at(-16.4, 4.0), (-28.0, 18.0, 2.2)), (at(-16.8, 16.0), (-27.6, 18.0, 2.0)), (at(-15.6, 28.0), (10.0, 36.0, 2.5)), (at(-3.0, 33.4), (20.0, 32.0, 3.0)),
                      (at(10.0, 33.4), (28.5, 28.0, 3.6)), (at(14.2, 24.0), (22.0, 6.0, 1.2)), (at(13.7, 10.0), (3.0, 4.0, 6.0)), (at(14.2, -2.0), (0.0, -8.0, 3.0)), (at(8.0, -10.6), (-6.0, 6.0, 7.0))]),
        "inside": False,
        "exposure": 1.6, "saturation": 1.03,
        # a night with torn clouds and the moon behind them (kit.night), and its light
        "sky": {"colour": [0.012, 0.024, 0.045], "toward": y_up(np.array(c.TOWARD_MOON)), "size": 1.45, "strength": 0.85, "noise": "clouds.png", "lights": 2.0},
        "moon": {"toward": y_up(np.array(c.TOWARD_MOON)), "colour": c.MOON, "power": 3.0, "wide": math.radians(1.2)},
        "fog": {"thick": 0.0042, "low": 0.040, "top": 0.75, "colour": [0.026, 0.050, 0.082], "lit": 0.017, "drift": 0.80, "ceiling": 26.0, "wide": 2.2, "reach": 90.0},
        # the part of it people walk in: the soft light is worked out here, and the moon's shadows are drawn
        "area": {"from": y_up(np.array([-c.HALF - 2.0, c.HALF + 2.0, -1.8])), "to": y_up(np.array([c.HALF + 2.0, -c.HALF - 2.0, 10.0])), "step": 2.0},
        # (the wet path shines with lamps far off, and the night is dark: their light is drawn as far as it can be seen)
        "faint": 0.0030,
        "lamps": [lamp(a, col, w, "fire" if col == c.FIRE else "lantern" if w > 20 else "candle") for a, col, w in light.lamps] + [lamp(a, (1.0, 0.55, 0.22), w, "glow", size=s) for a, _, w, s in light.cold],
        "flames": [{"at": y_up(np.array(a, float)), "height": k, "kind": kind} for a, k, kind in light.flames],
        "rain": 0.0,
        "things": [{"thing": "wing", "at": y_up(hull_spin((s * -1.17 + float(hull_spin((*c.GATES[name], 0), -turn)[0]), c.HALF + 0.12, 0.02), turn)), "turn": turned((0, 0, math.radians(turn + (0 if s > 0 else 180))))}
                   for name, turn in c.TURNS.items() for s in (1, -1)],
    }
    G = np.random.default_rng(3).random((256, 256)).astype(np.float32)                              # (night()'s own noise)
    Image.fromarray((G * 255 + 0.5).astype(np.uint8)).save(os.path.join(folder, "clouds.png"))
    write_room(folder, "graveyard", room)
    hull.write(os.path.join(folder, "graveyard.ground"))
    kit.log("graveyard.ground:", hull.triangles(), "triangles,", len(hull.places["graves"]), "graves,", len(room["lamps"]), "lamps,", len(room["flames"]), "flames")
    glazing(folder, "panes", glass)
    os.remove(glass)


def glazing(folder, name="quarries", picture=None):
    """The pictures of a window's glass (the chapels': kit_chapel.quarries), as the game wants those of any surface."""
    from PIL import Image
    if picture is None:
        import kit_chapel
        picture = os.path.join(folder, name + ".png")
        kit_chapel.quarries(picture)
    out = os.path.join(folder, "surfaces")
    os.makedirs(out, exist_ok=True)
    Image.open(picture).convert("RGB").save(os.path.join(out, name + "_colour.jpg"), quality=92)
    Image.new("RGB", (64, 64), (128, 128, 255)).save(os.path.join(out, name + "_normal.jpg"), quality=95)
    Image.new("RGB", (64, 64), (46, 128, 0)).save(os.path.join(out, name + "_rough.jpg"), quality=95)


def wing(folder):
    """One wing of an iron gate, which fills half a pointed way 2.4 m wide: it turns about its own upright axis and reaches 1.16 m along +x."""
    kit.fresh()
    p, wide, spring, rise = kit.Piece(8), 1.16, 2.1, 2.28
    arch = kit.half_arch(2.4, rise, 24)                                                             # (along, up) from the side to the middle
    top = lambda x: spring + float(np.interp(x + 0.04, arch[:, 0], arch[:, 1])) - 0.10
    bar = lambda a, b, r=0.012, n=6: p.tube([a, b], r, n, 0)
    p.block((0.045, 0.045, top(0.0)), (0.022, 0, 0.10 + top(0.0) / 2), 0.006, seed=0.4)
    p.block((0.045, 0.045, top(wide - 0.02) - 0.10), (wide - 0.022, 0, 0.10 + top(wide - 0.02) / 2 - 0.05), 0.006, seed=0.4)
    n = 8
    for i in range(1, n):
        x = wide * i / n
        bar((x, 0, 0.16), (x, 0, top(x)))
        p.turned([(0.012, 0), (0.026, 0.03), (0.026, 0.05), (0.012, 0.08)], (x, 0, 1.62), 8, 0)
    p.rib([(-0.020, -0.018), (0.020, -0.018), (0.020, 0.018), (-0.020, 0.018), (-0.020, -0.018)], [(x, 0, top(x) + 0.02) for x in np.linspace(0.0, wide - 0.01, 16)], 0, up=(0, 1, 0))
    for z in (0.16, 1.02, 1.24, 2.12):
        p.block((wide - 0.04, 0.030, 0.040), (wide / 2, 0, z), 0.005, seed=0.4)
    for i in range(n):                                                                              # rings between the two rails, scrolls over them
        x, t = wide * (i + 0.5) / n, np.linspace(0, 2 * np.pi, 13)
        p.tube([(x + math.cos(a) * 0.052, 0, 1.13 + math.sin(a) * 0.075) for a in t], 0.007, 5, 0, ends=False)
    for s in (-1, 1):
        t = np.linspace(0, 1, 18)
        r = 0.20 * (1 - 0.80 * t)
        p.tube([(wide / 2 + s * (0.24 - r_ * math.cos(a)), -0.012, 2.40 + r_ * math.sin(a)) for r_, a in zip(r, t * 8.6)], 0.009, 5, 0)
    p.slab([(-0.10, 0.0), (0.10, 0.0), (0.10, 0.17), (-0.10, 0.17)], 0.05, 0.006, (wide - 0.10, -0.005, 1.02 + 0.03), None, 0)      # the lock
    for z in (0.42, 1.95):                                                                          # what it hangs on
        p.turned([(0.0, 0), (0.036, 0.0), (0.036, 0.12), (0.0, 0.12)], (0.0, 0, z), 10, 0)
    write_thing(folder, "wing", [p.make("wing", [kit.surface("iron", "iron", vary=0.1, wear=0.3, grime=0.3)])])


def ghost(folder):
    import monsters
    kit.fresh()
    monsters.ghost((0, 0, 0), 0.0)
    SURFACES["ghost"] = {"ghost": True, "colour": (0.40, 0.74, 1.0), "strength": 0.80}
    for o in kit.bpy.data.objects:
        o.rotation_euler = (0, 0, 0)
    kit.bpy.context.view_layer.update()
    write_thing(folder, "ghost", [o for o in kit.bpy.data.objects if o.type == "MESH" and o.data.materials], {"casts": False})


def tour(stops):
    """A way for the camera, stop by stop: where it is and what it looks at, six numbers each."""
    return [[*y_up(np.array(a, float)), *y_up(np.array(b, float))] for a, b in stops]


def turned(euler):
    """A turn of Blender's as nine numbers, row after row, for a thing whose own axes are y up as well."""
    from mathutils import Euler
    C = y_up(np.eye(3)).T
    return (C @ np.array(Euler(euler).to_matrix()) @ C.T).ravel()


def gun(folder, kind):
    """All the parts of one type of gun, as the game holds it: x to its left, y up, z the way it shoots, from the middle of the right palm.

    One file for the type, a shape for each part and what it is made of: "frame 0", "barrel 2" ...; what moves is a part of its own:
    "slides 0" (the bolt or the pump of that frame) lies as it does, "hammer 0" lies round what it turns about, "magazine 1" round where
    it goes in unless the gun is loaded one by one, and "round 0" - what it is loaded with, or throws out - round its own middle."""
    import guns
    kit.fresh()
    mats = guns.materials((255, 255, 255), "gun")
    for what in ("gun light", "gun strip"):                             # (its light is the colour of the gun it is)
        SURFACES[what]["dyed"] = True
    held = guns.HELD[kind]
    palm = np.array(held["palm"], float)
    turn = (0, 0, -math.pi / 2)
    own = lambda P, middle=palm: y_up(np.stack([(P := np.array(P, float) - np.asarray(middle, float))[..., 1], -P[..., 0], P[..., 2]], -1))
    obs, most = [], 0

    def put(name, piece, middle):
        obs.append(piece.make(name, mats, tuple(np.array(kit.rot(*turn)) @ -np.asarray(middle, float)), turn))
        return piece.triangles()

    for part, variants in guns.TYPES[kind].items():
        n = []
        for i in range(len(variants)):
            pieces = guns.part(kind, part, i)
            if i > 0:
                pieces.pop("hammer", None)                              # (one for all its frames)
            loose = part == "magazine" and "still" not in held
            n.append(sum(put(f"{name or part} {i}", p, held["hangs"] if name == "hammer" else held["feeds"] if loose else palm) for name, p in pieces.items()))
        most += max(n)
    n = put("round 0", guns.ROUND[kind](), (0, 0, 0))
    kit.log(kind, "at most", most, "triangles, and", n, "a round")
    kit.bpy.context.view_layer.update()
    places = {k: own(v) if np.ndim(v) else v for k, v in held.items() if k != "palm"}
    if kind == "LMG":                                                   # (four places a cartridge: where it is, and how far it has turned over)
        places["belt"] = [[*own(v[:3]), v[3]] for v in guns.BELT]
    if kind == "rocket launcher":
        places["rack"] = own(guns.RACK)
    write_thing(folder, kind.replace(" ", "_").lower(), obs, {"held": places})


def items(folder):
    """The powerups and the grenades, one file for all of them, a shape for each and what it is made of: "health", "blast"; each round its own middle."""
    import items as it
    kit.fresh()
    mats = it.made_of()
    for what in ("item light", "item strip"):                           # (its light is the colour the game gives it; the four elements keep their own)
        SURFACES[what]["dyed"] = True
    obs = []
    for name in it.ALL:
        piece = it.part(name)
        kit.log(name, piece.triangles(), "triangles")
        obs.append(piece.make(name, mats))
    write_thing(folder, "items", obs)


def shop(folder):
    """The shop's cabinet, and a thing for the lamps of each niche, which the game lights in the colour of the gun that hangs there."""
    import shop as sh
    kit.fresh()
    mats = sh.made_of()
    SURFACES["shop lamp"].update(dyed=True, casts=False)
    write_thing(folder, "shop", [sh.cabinet().make("shop", mats)], {"niches": y_up(np.array(sh.niches())), "hoppers": y_up(np.array(sh.hoppers())), "wide": sh.COLUMNS[1] - sh.COLUMNS[0] - 0.10})
    write_thing(folder, "shop_lamps", [p.make(f"lamp {i}", mats) for i, p in enumerate(sh.lamps())], {"casts": False})


def box(folder):
    """A box of ammo: the case itself, what stands in it, and its lid, round what that hangs on."""
    import relics as r
    kit.fresh()
    mats = r.of_box()
    SURFACES["box light"]["dyed"] = True                                # (the light of the door behind which there is more of it)
    for part, piece in r.box().items():
        name = "box" + (part and "_" + part)
        write_thing(folder, name, [piece.make(name, mats)], {} if part else {"hangs": y_up(np.array(r.LID, float))})


def straw(folder):
    """The straw man in the gatehouse, that gets up again."""
    import kit_gate as gate
    kit.fresh()
    write_thing(folder, "straw_man", [gate.straw_man().make("straw man", gate.made_of())])


def chest(folder):
    """The chest with what was sent home."""
    import kit_gate as gate
    kit.fresh()
    write_thing(folder, "chest", [gate.chest().make("chest", gate.chest_of())])


def shrine(folder):
    """The shrine: what stands, and what turns in the air over it, round its own middle."""
    import relics as r
    kit.fresh()
    mats = r.of_shrine()
    for what in ("flows", "core"):
        SURFACES["shrine " + what]["dyed"] = True
    for part, piece in r.shrine().items():
        name = "shrine" + (part and "_" + part)
        write_thing(folder, name, [piece.make(name, mats)], {} if part else {"middle": r.MIDDLE})


def signs(folder):
    """What hangs in the light of a door and says what there is more of behind it."""
    import relics as r
    kit.fresh()
    mats = r.of_signs()
    SURFACES["sign light"].update(dyed=True, casts=False)
    for part, piece in r.signs().items():
        write_thing(folder, "sign_" + part, [piece.make("sign " + part, mats)], {"casts": False})


def mummy(folder):
    import monsters
    kit.fresh()
    m = monsters.Mummy()
    monsters.shamble(m, 0.9)
    m.make(monsters.materials(), light=False)
    write_thing(folder, "mummy", [o for o in kit.bpy.data.objects if o.type == "MESH" and o.data.materials])


# --------------------------------------------------------------------------------------------------------------- textures

def surfaces(folder, keys=()):
    """Each surface as three .jpg: colour; normal (red and green: the way it faces, from its height, x right and y up the
    picture; blue: how long the mean of those ways is, shorter where a smaller picture has smoothed bumps away); rough
    (red: how rough, green: how high, blue: how much metal)."""
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    grey = lambda f: np.asarray(Image.open(f).convert("L"), np.float32) / 255
    for key in keys or SIZES:
        src = os.path.join(kit.TEXTURES, key)
        metres, deep = (float(x) for x in open(src + ".txt").read().split())
        n = SIZES[key]
        h = np.asarray(Image.open(src + "_height.png"), np.float32)
        h = h / (65535 if h.max() > 255 else 255)
        k = h.shape[0] // n
        small = lambda a: a.reshape(n, k, n, k, *a.shape[2:]).mean((1, 3))
        step = metres / h.shape[0]
        dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * deep / (2 * step)
        dy = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * deep / (2 * step)
        N = np.stack([-dx, -dy, np.ones_like(h)], -1)
        N = small(N / np.linalg.norm(N, axis=-1, keepdims=True))
        long = np.clip(np.linalg.norm(N, axis=-1), 0.3, 1)
        N /= long[..., None]
        N[..., 2] = long * 2 - 1
        r = small(grey(src + "_rough.jpg") ** 4) ** 0.25                    # (r^4: the width of the shine, squared)
        metal = small(grey(src + "_metal.jpg")) if os.path.exists(src + "_metal.jpg") else np.zeros_like(r)
        rgb = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
        colour = (np.asarray(Image.open(src + "_albedo.jpg").convert("RGB"), np.float32) / 255) ** 2.2
        out = os.path.join(folder, key)
        rgb(small(colour) ** (1 / 2.2)).save(out + "_colour.jpg", quality=88)
        rgb(N * 0.5 + 0.5).save(out + "_normal.jpg", quality=88, subsampling=0)
        rgb(np.stack([r, small(h), metal], -1)).save(out + "_rough.jpg", quality=86, subsampling=0)
        kit.log(key, n, "x", n, " ".join(f"{os.path.getsize(out + e) / 1e6:.2f}" for e in ("_colour.jpg", "_normal.jpg", "_rough.jpg")), "MB")


def pieces(folder, families=()):
    """The pieces rooms are put together from (masonry.py), family by family: <family>.shapes, .json and .ground."""
    import importlib
    import masonry
    for name in families or FAMILIES:
        kit.fresh()
        k = masonry.Family(name, masonry.materials())
        outdoors()
        importlib.import_module("kit_" + name).pieces(k)
        k.write(folder, sys.modules[__name__])


FAMILIES = ("crypt", "things", "yard", "ruins", "swamp", "catacomb", "chapel", "cistern", "gate")


def main():
    what, folder, *rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    os.makedirs(folder, exist_ok=True)
    if what == "surfaces":
        return surfaces(folder, rest)
    listen()
    if what == "guns":
        import guns
        for kind in rest or guns.TYPES:
            gun(folder, kind)
        return
    if what == "pieces":
        return pieces(folder, rest)
    {"tomb": tomb, "graveyard": graveyard, "ledger": ledger, "leaf": leaf, "wing": wing, "items": items, "shop": shop, "box": box, "straw": straw, "chest": chest, "shrine": shrine, "signs": signs, "mummy": mummy, "ghost": ghost, "glazing": glazing}[what](folder)


if __name__ == "__main__":
    main()
