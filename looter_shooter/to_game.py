"""Rooms and surfaces as Larson's Arcade loads them.

  to_game.py surfaces <folder> [key ...]     the textures, each as three pictures the game packs for the graphics card
  to_game.py tomb <folder>                   the crypt of tomb.py: tomb.shapes and tomb.json
  to_game.py graveyard <folder>              the yard of graveyard.py, with the clouds' noise for its sky
  to_game.py shotgun <folder>                the gun of guns.py, by itself, round its own middle
  to_game.py ghost <folder>                  the ghost of monsters.py, its hem at 0, 0, 0
  to_game.py mummy <folder>                  the mummy of monsters.py in mid step, standing at 0, 0, 0

A room is two files. The .shapes holds its shapes, one mesh for each surface, y up: next to where a corner is, which way it
faces and where it lies on a texture, its marks hold the kit's own numbers (the part's ``seed``; ``edge``; ``rim``, or how much
of the ground is path, or how far up a blade of grass; the fourth is spare). The .json holds everything else: what each surface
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

SURFACES = {}                                       # what kit.surface, kit.plain and kit.glow were asked for, by material name
# how many pixels wide each texture is in the game: about 1,000 a metre for what makes up the walls and floors, less for small things
SIZES = {"stone": 2048, "granite": 2048, "blocks": 2048, "flags": 2048, "rock": 2048, "mud": 2048, "soil": 2048, "slate": 1024, "wood": 1024, "bark": 1024,
         "iron": 1024, "steel": 512, "brass": 512, "walnut": 1024, "leather": 512, "bone": 512, "linen": 512, "hide": 1024}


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
        rows = np.concatenate([place[vert[l]], way[l], uv[l], mark[l]], 1)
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
    meshes = []
    for ob in kit.bpy.data.objects:
        if ob.type != "MESH" or not ob.data.materials or ob.data.materials[0].name.startswith("card "):
            continue
        for mat, arrays in corners(ob, dict(fine).get(ob.name)).items():
            if SURFACES[mat].get("texture") == "panes":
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
            v["metres"] = 1.0 if v["texture"] == "panes" else float(open(os.path.join(kit.TEXTURES, v["texture"] + ".txt")).read().split()[0])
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
    kit.bpy.context.view_layer.update()                         # (until then Blender has every new one at 0, 0, 0)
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


def closed(t, m, lamps):
    """The picture looks into the crypt from a bay that is not there: here it is, so that one can turn round in it, with two
    candles in its corners; the corners of the far wall are shut, and all of it stands in the dark, for its stones have gaps."""
    import graves as g
    st, v, w, c, near, L = kit.Piece(31), kit.Piece(32), kit.Piece(33), kit.Piece(34), -4.2, t.BAY * t.BAYS
    for s in (-1, 1):
        g.column(st, (s * t.NAVE, near, 0), t.TOP, 0.27)
        g.across(st, (s * t.NAVE, near), (s * t.NAVE, 0), t.TOP, 1.9, 0, 9)
        x0, x1 = sorted((s * t.NAVE, s * t.AISLE))
        g.bay(v, x0, x1, near, 0, t.TOP, 1.45, 0, 1, 6)
        g.spandrel(v, (s * t.NAVE, near), (s * t.NAVE, 0), t.TOP, 1.9, 2.95)
        for y in (near, L):
            st.block((0.36, 0.36, 4.6), (s * (t.AISLE - 0.04), y - 0.04 * (1 if y > 0 else -1), 2.3), 0.03)
        kit.wall(w, -near, t.TOP + 1.6, (s * t.AISLE, 0 if s > 0 else near, 0), (0, 0, -s * math.pi / 2), 0.42, 0.35, bevel=0.022)
        f = []
        g.candles(c, (s * 4.75, near + 0.42, 0), 5, 0.13, 0, f)
        x, y, z = np.mean([a for a, _ in f], 0)
        lamps.append(((x, y, z + 0.16), t.CANDLE, 9.0))
        kit.remember("flames", json.loads(kit.bpy.context.scene["flames"]) + [([float(k) for k in a], float(h), "candle") for a, h in f])
    g.bay(v, -t.NAVE, t.NAVE, near, 0, t.TOP, 2.95, 0, 1, 9)
    v.make("vault near", [m["vault"], m["stone"]])
    st.make("columns near", [m["stone"]])
    w.make("walls near", [m["stone"]])
    c.make("candles near", [m["wax"]])
    # behind the stones: a sheet on every side, open at the way out and well round the hole in the vault
    d, X, Y0, Y1, Z = kit.Piece(35), 6.6, near - 0.5, L + 0.46, 6.2
    sheet = lambda *P: d.add(P, [(0, 1, 2, 3)], 0, seed=0.0)
    for x in (-X, X):
        sheet((x, Y0, -0.2), (x, Y1, -0.2), (x, Y1, Z), (x, Y0, Z))
    sheet((-X, Y0, -0.2), (X, Y0, -0.2), (X, Y0, Z), (-X, Y0, Z))
    for x0, x1, z0 in ((-X, -1.5, -0.2), (-1.5, 1.5, 4.5), (1.5, X, -0.2)):
        sheet((x0, Y1, z0), (x1, Y1, z0), (x1, Y1, Z), (x0, Y1, Z))
    x0, x1, y0, y1 = -1.6, 5.6, 5.4, 12.6
    for a, b, e, f in ((-X, Y0, X, y0), (-X, y1, X, Y1), (-X, y0, x0, y1), (x1, y0, X, y1)):
        sheet((a, b, Z), (e, b, Z), (e, f, Z), (a, f, Z))
    d.make("dark", [kit.plain("dark", (0.012, 0.010, 0.008), 1.0)])


def tomb(folder):
    import tomb as t
    kit.fresh()
    m = t.materials()
    lamps = t.crypt(m, folder if os.path.isdir(folder) else "/tmp")
    closed(t, m, lamps)
    L = t.BAY * t.BAYS
    hole, floor = np.array([t.HOLE[0] + 2.1, t.HOLE[1] - 3.0, 17.5]), np.array([0.62, 10.55, 0.4])
    room = {
        "name": "tomb",
        "stand": {"at": y_up(np.array([-0.55, -1.85, 1.65])), "look": y_up(np.array([0.42, 9.0, 1.98])), "across": 80},
        # the floor one can walk on lies between these, and the way the speed test's camera takes (where, and what it looks at)
        "walk": [-5.2, -21.9, 5.2, 4.0],
        "tour": tour([((-0.55, -1.85, 1.65), (0.42, 9.0, 1.98)), ((-0.3, 3.0, 1.65), (0.6, 10.0, 1.6)), ((-1.6, 6.8, 1.65), (1.2, 10.5, 1.0)),
                      ((-2.1, 10.5, 1.65), (1.6, 11.6, 1.1)), ((-0.6, 14.5, 1.65), (2.6, 19.0, 1.7)), ((0.0, 18.0, 1.65), (0.0, 24.0, 1.7)),
                      ((0.3, 19.0, 1.65), (5.0, 19.0, 1.7)), ((0.4, 18.6, 1.65), (0.3, 8.0, 2.4))]),
        "inside": True,
        "exposure": 1.55, "saturation": 1.04,
        "sky": {"colour": [0.05 * 0.35, 0.075 * 0.35, 0.12 * 0.35]},
        "fog": {"thick": 0.006, "low": 0.045, "top": 0.6, "colour": [0.012, 0.022, 0.034], "lit": 0.018, "drift": 0.55, "beam": 14.0},
        "beam": {"from": y_up(hole), "to": y_up(floor), "colour": t.MOON, "watts": 42000.0, "cone": 26.0, "soft": 0.35,
                 # (its shaft in the fog, 1.55 m to each side where it ends, a little below the floor: how wide a metre from the lamp)
                 "shaft": round(1.55 / (float(np.linalg.norm(floor - hole)) + 0.6), 4)},
        # (a candle's lamp, a fire's, and the light that falls in at the way out)
        "lamps": [lamp(a, c, w, "fire" if c == t.FIRE else "candle") for a, c, w in lamps]
                 + [lamp((0, L + 1.6, 2.4), (0.35, 0.75, 1.0), 240.0, "opening", size=0.8, to=y_up(np.array([0, L - 6, 0.6])))],
        "flames": [{"at": y_up(np.array(a)), "height": h, "kind": k} for a, h, k in json.loads(kit.bpy.context.scene["flames"])],
        # what shows through the way out is the graveyard's own target picture, until there is a graveyard behind it
        "cards": cards(folder) + [{"from": y_up(np.array([-4.2, L + 3.2, -0.55])), "side": [8.4, 0, 0], "up": [0, 8.4 * 9 / 16, 0], "picture": "beyond.jpg", "glow": 1.6}],
    }
    import guns
    # the gun someone left, floating and turning, and the mummy on its way, as they are in the picture
    room["things"] = [
        {"thing": "shotgun", "at": y_up(np.array([0.57, 2.26, 1.05])), "turn": turned((0.16, -0.22, math.pi - 0.35)), "floats": True,
         "lamp": lamp((0, -0.1, -0.12), guns.linear(t.GUN), 15.0, "glow", size=0.12)},
        {"thing": "mummy", "at": y_up(np.array([-1.70, 8.20, 0.0])), "turn": turned((0, 0, 0.12))},
    ]
    from PIL import Image
    Image.open(os.path.join(HERE, "pictures", "graveyard.jpg")).resize((1024, 576), Image.LANCZOS).save(os.path.join(folder, "beyond.jpg"), quality=88)
    write_room(folder, "tomb", room, fine={"floor": 0.25}.items())


def behind(gy, h):
    """What the picture does not show, for it is behind who looks: the yard's own wall and its gate, the road outside, and
    hills all the way round."""
    import graves as g
    of = kit.bpy.data.materials
    v = np.linspace(0, 1, 40)
    gy.land(of["ground"], 160, (-5 - 4 * v - 60 * v ** 2)[::-1], "land behind")
    gy.hills(of["hill"], (1.25, 2 * math.pi - 1.25), (200, 30), "hills behind")
    st, ir, Y = kit.Piece(41), kit.Piece(42), -3.7
    gx = float(gy.path_x(Y))
    for s in (-1, 1):
        # (in lengths that go down into the ground where it dips)
        for k in range(3):
            x = gx + s * (1.45 + 8 * k)
            low = min(h(x + s * 8 * t, Y) for t in (0, 0.25, 0.5, 0.75, 1))
            kit.wall(st, 8, 2.52, (x if s < 0 else x + 8, Y, low - 0.1), (0, 0, math.pi), 0.42, 0.45)
            st.block((7.98, 0.16, 2.5), (x + s * 4, Y - 0.24, low + 1.15), 0.01)                      # (no light between its stones)
            for i in range(9):
                st.block((0.88, 0.62, 0.13), (x + s * (i + 0.5) * 8 / 9, Y - 0.22, low + 2.48), 0.03, (0, 0, st.rng.normal(0, 0.01)))
        z = h(gx + s * 1.62, Y)
        for zz, a, b in ((0.15, 0.96, 0.4), (1.35, 0.80, 2.2), (2.52, 0.98, 0.18), (2.66, 0.80, 0.12)):
            st.block((a, a, b), (gx + s * 1.62, Y - 0.2, z + zz), 0.03)
        g.urn(st, (gx + s * 1.62, Y - 0.2, z + 2.72), 1.4)
        g.railing(ir, (gx + s * 1.20, Y - 0.2, h(gx, Y)), (gx + s * 0.03, Y - 0.2, h(gx, Y)), 2.05, 0, 0.13, 0.0, 0.0)
    st.make("yard wall", [of["gravestone"]])
    ir.make("yard gate", [of["iron"]])


def graveyard(folder):
    import graveyard as gy
    from PIL import Image
    kit.fresh()
    flames, glass = [], []
    kit.card = lambda name, picture, size, at, *a, **k: flames.append((at, size[1] / 1.3))        # (the game draws its own)
    lit = gy.lit_glass

    def lit_glass(name, picture, strength=5.0):
        glass.append(picture)
        SURFACES[name] = {"texture": "panes", "uv": True, "vary": 0.0, "wear": 0, "grime": 0, "shine": strength}
        return lit(name, picture, strength)
    gy.lit_glass = lit_glass
    lamps, h = gy.yard(folder)
    behind(gy, h)
    metres, deep = zip(*[(float(x) for x in open(os.path.join(kit.TEXTURES, k + ".txt")).read().split()) for k in ("soil", "mud")])
    # the ground is mud where people walk and dead turf beside it: ground_material() of graveyard.py, which the game has too
    SURFACES["ground"] = {"texture": "soil", "over": "mud", "metres over": metres[1], "bump": 0.075 / deep[0], "bump over": 0.075 / deep[1], "ground": True}
    SURFACES["water"]["ripples"] = True
    SURFACES["dead grass"]["sways"] = True
    grass = kit.bpy.data.objects["grass"].data                                                      # how far up its blade each corner is: the wind bends it there
    grass.attributes.new("rim", "FLOAT", "POINT").data.foreach_set("value", np.tile(np.float32([0, 0, 0.35, 0.35, 1]), len(grass.vertices) // 5))
    windows = lamps[-4:]
    stand = np.array([float(gy.path_x(-1.2)) + 0.15, -1.2, h(float(gy.path_x(-1.2)), -1.2) + 1.65])
    room = {
        "name": "graveyard",
        "stand": {"at": y_up(stand), "look": y_up(np.array(gy.LOOK)), "across": 80},
        "walk": [-21.0, -52.0, 23.0, 3.2],
        "tour": tour([(stand, gy.LOOK), ((0.5, 5.0, 1.43), (-2.5, 14.0, 1.2)), ((1.0, 10.5, 1.42), (6.0, 16.0, 1.2)), ((-0.5, 15.0, 1.46), (-8.0, 19.0, 1.8)),
                      ((0.6, 19.5, 1.6), (0.0, 30.0, 2.6)), ((2.6, 22.5, 1.7), (11.0, 16.0, 2.0)), ((1.6, 21.0, 1.65), (0.0, 4.0, 1.5))]),
        "inside": False,
        "exposure": 1.6, "saturation": 1.03,
        # a night with torn clouds and the moon behind them (kit.night), and its light
        "sky": {"colour": [0.012, 0.024, 0.045], "toward": y_up(np.array(gy.TOWARD_MOON)), "size": 1.45, "strength": 0.85, "noise": "clouds.png"},
        "moon": {"toward": y_up(kit.unit([0.94, -0.30, 0.66])), "colour": gy.MOON, "power": 2.1, "wide": math.radians(1.2)},
        "fog": {"thick": 0.0050, "low": 0.046, "top": 0.75, "colour": [0.026, 0.050, 0.082], "lit": 0.017, "drift": 0.80, "ceiling": 26.0, "wide": 2.2, "reach": 70.0},
        # the part of it people walk in: the soft light is worked out here, and the moon's shadows are drawn
        "area": {"from": y_up(np.array([-23.0, 5.0 + 50.0, -1.6])), "to": y_up(np.array([25.0, -6.0, 13.0])), "step": 1.5},
        # (the wet path shines with lamps far off, and the night is dark: their light is drawn as far as it can be seen)
        "faint": 0.0025,
        "lamps": [lamp(a, c, w, "lantern" if w > 20 else "candle") for a, c, w in lamps[:-4]] + [lamp(a, c, w / 1.3, "glow", size=0.6) for a, c, w in windows],
        "flames": [{"at": y_up(np.array(a, float)), "height": k, "kind": "candle"} for a, k in flames],
        "rain": 0.0,
    }
    path = lambda y: float(gy.path_x(y))
    x, y = path(11.5) + 4.35, 11.8
    room["things"] = [{"thing": "mummy", "at": y_up(np.array([a, b, h(a, b) + 0.02])), "turn": turned((0, 0, t))}
                      for a, b, t in ((path(6.9) + 0.30, 6.9, -0.35), (path(13.8) - 0.60, 13.8, 0.12), (path(11.6) - 3.6, 11.6, 0.35), (path(19.5) + 3.6, 19.5, -0.2), (path(24.8) + 0.2, 24.8, 0.0), (path(22.0) - 5.2, 22.0, 0.3))]
    room["things"].append({"thing": "ghost", "at": y_up(np.array([x, y, h(x, y) + 0.45])), "turn": turned((0.08, 0, -0.95)), "drifts": True,
                           "lamp": lamp((0, 0, 1.25), (0.40, 0.74, 1.0), 16.0, "glow", size=0.25)})
    G = np.random.default_rng(3).random((256, 256)).astype(np.float32)                              # (night()'s own noise)
    Image.fromarray((G * 255 + 0.5).astype(np.uint8)).save(os.path.join(folder, "clouds.png"))
    write_room(folder, "graveyard", room)
    pane = Image.open(glass[0]).convert("RGB")
    os.makedirs(os.path.join(folder, "surfaces"), exist_ok=True)
    pane.save(os.path.join(folder, "surfaces", "panes_colour.jpg"), quality=92)
    Image.new("RGB", (64, 64), (128, 128, 255)).save(os.path.join(folder, "surfaces", "panes_normal.jpg"), quality=95)
    Image.new("RGB", (64, 64), (46, 128, 0)).save(os.path.join(folder, "surfaces", "panes_rough.jpg"), quality=95)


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


def shotgun(folder):
    import guns
    kit.fresh()
    write_thing(folder, "shotgun", [guns.shotgun(7).make("shotgun", guns.materials((176, 92, 255), "gun"))])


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


def main():
    what, folder, *rest = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    os.makedirs(folder, exist_ok=True)
    if what == "surfaces":
        return surfaces(folder, rest)
    listen()
    {"tomb": tomb, "graveyard": graveyard, "shotgun": shotgun, "mummy": mummy, "ghost": ghost}[what](folder)


if __name__ == "__main__":
    main()
