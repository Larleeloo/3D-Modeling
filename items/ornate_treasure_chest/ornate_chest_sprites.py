"""
The ornate treasure chest for Larson's Game: modelled here in Blender and
drawn as 128-pixel pixel art from the game's 24 views - the same 8
directions x 3 heights as the character - in four states, with the magical
smoke that circles it as two layers of its own.

Two steps, like the character's pixel art (feminine_model_pixel_passes.py,
then feminine_model_pixel_art.py), so the look can be changed without
rendering again:

    passes   (needs Blender)  build the chest and render, for every view and
                              every lid angle the animations use, which part
                              each pixel shows, its normal and its depth, into
                              a cache
    draw     (numpy, Pillow)  draw the sheets from the cache: cel-shaded
                              pixel art, line art, the light inside, the
                              smoke, the glints

    blender -b --factory-startup --python ornate_chest_sprites.py -- passes /tmp/chest_cache
    python ornate_chest_sprites.py draw /tmp/chest_cache \\
        /path/to/Larsons-Game/assets/sprites/objects/ornate_chest [preview=chest_views.png]

(`python ornate_chest_sprites.py passes /tmp/chest_cache` works too with
Blender's Python module installed - `pip install bpy`.)

What it writes, the game's object-sprite contract (Larsons-Game
assets/sprites/README.md, "Objects"):

    ornate_chest/profile.json                      2.4 m frame, aimed 0.6 m up, 24 fps
    ornate_chest/chest/idle_<elev>_<dir>.png       48 frames, loops: closed, runes pulsing,
                                                   a glint running over the gems
    ornate_chest/chest/open_<elev>_<dir>.png       20 frames, once: a rattle, the lid thrown
                                                   back, the light inside coming up
    ornate_chest/chest/opened_<elev>_<dir>.png     48 frames, loops: open, lit from inside,
                                                   light rising out of it
    ornate_chest/chest/close_<elev>_<dir>.png      16 frames, once: the lid slams, the light goes
    ornate_chest/smoke_back/swirl_<elev>_<dir>.png   48 frames, loops: the smoke behind the chest
    ornate_chest/smoke_front/swirl_<elev>_<dir>.png  48 frames, loops: the smoke in front of it

The smoke is its own two layers - the part of it behind the chest's middle
and the part in front - so the game draws it under and over the chest and
it swirls on, without a jump, whatever the chest is doing; the game tints
it with the chest's light as the lid opens. Sheets are palette PNGs
(nearest-neighbour pixel art, partly transparent smoke and light), frames
left to right then top to bottom.

The camera is the character's: orthographic, the frame 2.4 m wide, from the
side (0 degrees), at 45 degrees and from straight above, for the directions
s se e ne n nw w sw (the way the chest's front - its lock - faces in the
picture). The chest stands 1.1 m wide and 0.8 m tall, on the character's
scale: 1.875 cm a pixel, like her 128-pixel sprites.
"""

import json
import math
import os
import sys

import numpy as np

RES = 128                 # the frame
SUPER = 2                 # rendered at RES * SUPER and reduced
FRAME_WORLD = 2.4         # metres across a frame
PIVOT_Z = 0.6             # the camera aims this far above the ground
FPS = 24

ELEVATIONS = {"side": 0.0, "middle": 45.0, "top": 90.0}
DIRECTIONS = {"s": 0, "se": 45, "e": 90, "ne": 135, "n": 180, "nw": -135, "w": -90, "sw": -45}

# ------------------------------------------------------------------ dimensions
W = 0.55          # half the body's width
D = 0.35          # half its depth
Z0 = 0.12         # the body's underside (on its plinth and feet)
ZT = 0.56         # the body's top, where the lid hinges
T = 0.045         # wall thickness
H = 0.24          # the lid's arch above ZT
E = 0.012         # how far gold fittings stand proud
OPEN_ANGLE = 104.0

# ------------------------------------------------------------------ animation
IDLE_FRAMES = 48
OPENED_FRAMES = 48
SMOKE_FRAMES = 48


def _ease_out_back(u, c1=1.25):
    c3 = c1 + 1
    return 1 + c3 * (u - 1) ** 3 + c1 * (u - 1) ** 2


def open_angles():
    """The lid, frame by frame, as it opens: a rattle, then thrown back past
    open and settling."""
    rattle = [0.0, 1.5, 0.0, 2.5, 0.5]
    swing = [OPEN_ANGLE * _ease_out_back((f - 4) / 15) for f in range(5, 20)]
    return [round(a * 2) / 2 for a in rattle + swing]


def close_angles():
    """The lid falling shut, faster and faster, and a small bounce."""
    fall = [OPEN_ANGLE * (1 - (f / 12) ** 2.4) for f in range(13)]
    return [round(a * 2) / 2 for a in fall + [3.0, 0.8, 0.0]]


def light_of(angle, opening):
    """How bright the inside is at a lid angle (0 shut, 1 open)."""
    return max(0.0, min(1.0, angle / (30.0 if opening else 45.0)))


def lid_angles():
    return sorted({0.0, OPEN_ANGLE} | set(open_angles()) | set(close_angles()))


# ------------------------------------------------------------------ the parts
#
# Every object is one part (its pass index): what it is made of, and whether
# it is inside the chest (lit when it opens), on the lid, a gem (the glints
# run over these) or a rune (they pulse).
PARTS = []      # dicts: name, mat, inner, lid, gem, rune


def part(name, mat, inner=False, lid=False, gem=False, rune=False):
    PARTS.append(dict(name=name, mat=mat, inner=inner, lid=lid, gem=gem, rune=rune))
    return len(PARTS)          # pass index; 0 is nothing


# Materials: outline, shadow, mid, light, highlight (straight sRGB)
RAMPS = {
    "wood":     ["#24100a", "#4a2214", "#6d351c", "#8c4c26", "#a46030"],
    "wood_end": ["#24100a", "#43200f", "#62301a", "#7f4423", "#965630"],
    "gold":     ["#3d2306", "#875412", "#c48c1c", "#efc23a", "#fff1a6"],
    "iron":     ["#0b0b10", "#17171f", "#25252f", "#363644", "#4a4a5a"],
    "velvet":   ["#22040f", "#3e0a1c", "#5e1229", "#7c1b37", "#962647"],
    "coins":    ["#3d2306", "#9a6614", "#d9a224", "#f6d24a", "#fff6b8"],
    "ruby":     ["#2a0410", "#6c0c1c", "#b81a2c", "#f24a4e", "#ffd2cc"],
    "sapphire": ["#070f33", "#122a72", "#2152c4", "#5f98f8", "#dcefff"],
    "amethyst": ["#1c0730", "#46176e", "#7232a8", "#a868dc", "#f0dcff"],
    "emerald":  ["#04200f", "#0d4a26", "#178a44", "#4fd07a", "#d8ffe4"],
    "rune":     ["#0c2a33", "#1a4d5a", "#2b7a87", "#5fc6cf", "#c8fbff"],
}
# The inside, lit (shadow, mid, light, highlight): warm light from the treasure.
LIT = {
    "velvet": ["#7a1f2c", "#b33a3a", "#e0644a", "#ffa066"],
    "coins":  ["#e0a830", "#ffd85a", "#fff09a", "#ffffff"],
    "ruby":   ["#c0283a", "#ff5a52", "#ff9a8a", "#ffffff"],
    "emerald": ["#2a9a54", "#66e08e", "#b8ffcc", "#ffffff"],
    "gold":   ["#c48c1c", "#efc23a", "#ffe27a", "#fff6c8"],
    "wood":   ["#7a4024", "#9c5a30", "#bc7840", "#d89450"],
}
RUNE_GLOW = ["#2b7a87", "#3f9aa6", "#5fc6cf", "#8eeaf0", "#c8fbff"]  # dim .. bright

# Smoke: deep violet to pale lilac, and the sparkles in it.
SMOKE = ["#3a2068", "#6040a2", "#8a66c8", "#ae90e4", "#dccaff"]
SPARKLE = ["#7fe8ff", "#e8ffff"]
RAY = ["#ffbf3a", "#ffe58a", "#ffffff"]


def hexrgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


# ================================================================== passes (Blender)

def build_chest():
    import bpy
    import bmesh

    PARTS.clear()
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    col = bpy.context.scene.collection
    hinge = bpy.data.objects.new("LidHinge", None)
    col.objects.link(hinge)
    hinge.location = (0.0, D, ZT)

    def add(name, verts, faces, idx, smooth=False, on_lid=False):
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = smooth
        ob = bpy.data.objects.new(name, me)
        col.objects.link(ob)
        ob.pass_index = idx
        if on_lid:
            ob.parent = hinge
            ob.location = (0.0, -D, -ZT)        # in the hinge's frame
        return ob

    def box(name, mat, x0, x1, y0, y1, z0, z1, **kw):
        lid = kw.get("lid", False)
        idx = part(name, mat, **kw)
        v = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
        f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return add(name, v, f, idx, on_lid=lid)

    def prism_x(name, mat, profile, x0, x1, smooth=False, **kw):
        """A closed polygon in (y, z), extruded along x."""
        lid = kw.get("lid", False)
        idx = part(name, mat, **kw)
        n = len(profile)
        v = [(x0, y, z) for y, z in profile] + [(x1, y, z) for y, z in profile]
        f = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
        f += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        return add(name, v, f, idx, smooth=smooth, on_lid=lid)

    def ellipsoid(name, mat, c, r, seg=16, dome=False, **kw):
        """An ellipsoid - or, as a dome, its upper half on a flat base."""
        lid = kw.get("lid", False)
        idx = part(name, mat, **kw)
        rings = seg // 2
        v = [(c[0], c[1], c[2] if dome else c[2] - r[2])]
        for i in range(1, rings):
            th = math.pi * i / rings - math.pi / 2
            if dome:
                th = (th + math.pi / 2) / 2
            for j in range(seg):
                ph = 2 * math.pi * j / seg
                v.append((c[0] + r[0] * math.cos(th) * math.cos(ph),
                          c[1] + r[1] * math.cos(th) * math.sin(ph),
                          c[2] + r[2] * math.sin(th)))
        v.append((c[0], c[1], c[2] + r[2]))
        f = [(0, 1 + (j + 1) % seg, 1 + j) for j in range(seg)]
        for i in range(rings - 2):
            a, b = 1 + i * seg, 1 + (i + 1) * seg
            f += [(a + j, a + (j + 1) % seg, b + (j + 1) % seg, b + j) for j in range(seg)]
        top = len(v) - 1
        a = 1 + (rings - 2) * seg
        f += [(a + j, a + (j + 1) % seg, top) for j in range(seg)]
        return add(name, v, f, idx, smooth=True, on_lid=lid)

    def disc(name, mat, c, normal, r, h, seg=14, **kw):
        lid = kw.get("lid", False)
        idx = part(name, mat, **kw)
        nz = np.array(normal, float)
        nz /= np.linalg.norm(nz)
        ax = np.cross(nz, [0, 0, 1] if abs(nz[2]) < 0.9 else [1, 0, 0])
        ax /= np.linalg.norm(ax)
        ay = np.cross(nz, ax)
        c = np.array(c, float)
        v = []
        for k in (0, 1):
            for j in range(seg):
                ph = 2 * math.pi * j / seg
                p = c + nz * h * k + (ax * math.cos(ph) + ay * math.sin(ph)) * r
                v.append(tuple(p))
        f = [tuple(range(seg)), tuple(range(2 * seg - 1, seg - 1, -1))]
        f += [(j, (j + 1) % seg, seg + (j + 1) % seg, seg + j) for j in range(seg)]
        return add(name, v, f, idx, smooth=False, on_lid=lid)

    def torus_x(name, mat, c, R, r, seg=20, tube=8, **kw):
        """A ring standing in the y-z plane (a handle on a side)."""
        idx = part(name, mat, **kw)
        v = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            for j in range(tube):
                b = 2 * math.pi * j / tube
                rr = R + r * math.cos(b)
                v.append((c[0] + r * math.sin(b), c[1] + rr * math.cos(a), c[2] + rr * math.sin(a)))
        f = []
        for i in range(seg):
            for j in range(tube):
                a0, a1 = i * tube, ((i + 1) % seg) * tube
                f.append((a0 + j, a0 + (j + 1) % tube, a1 + (j + 1) % tube, a1 + j))
        return add(name, v, f, idx, smooth=True)

    # --- the plinth and its feet
    box("plinth", "gold", -W - 0.03, W + 0.03, -D - 0.03, D + 0.03, 0.06, Z0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            ellipsoid(f"foot_{sx}{sy}", "gold", (sx * (W - 0.01), sy * (D - 0.01), 0.055),
                      (0.06, 0.06, 0.055), seg=12)

    # --- the body: planked walls, a floor, gold at every edge
    bands = [(Z0, 0.27), (0.27, 0.415), (0.415, ZT)]
    for k, (z0, z1) in enumerate(bands):
        box(f"front_plank{k}", "wood", -W, W, -D, -D + T, z0, z1)
        box(f"back_plank{k}", "wood", -W, W, D - T, D, z0, z1)
        box(f"left_plank{k}", "wood", -W, -W + T, -D + T, D - T, z0, z1)
        box(f"right_plank{k}", "wood", W - T, W, -D + T, D - T, z0, z1)
    box("floor", "wood", -W + T, W - T, -D + T, D - T, Z0, Z0 + 0.05)
    # the lining, the treasure (lit when the lid opens)
    iw, idp, zf = W - T, D - T, Z0 + 0.05
    box("lining_front", "velvet", -iw, iw, -idp, -idp + 0.008, zf, ZT - 0.004, inner=True)
    box("lining_back", "velvet", -iw, iw, idp - 0.008, idp, zf, ZT - 0.004, inner=True)
    box("lining_left", "velvet", -iw, -iw + 0.008, -idp, idp, zf, ZT - 0.004, inner=True)
    box("lining_right", "velvet", iw - 0.008, iw, -idp, idp, zf, ZT - 0.004, inner=True)
    box("lining_floor", "velvet", -iw, iw, -idp, idp, zf, zf + 0.006, inner=True)
    ellipsoid("hoard", "coins", (0.0, 0.01, zf), (0.43, 0.25, 0.27), seg=20, dome=True, inner=True)
    rng = np.random.default_rng(7)
    for k in range(14):
        a = rng.uniform(0, 2 * math.pi)
        s = rng.uniform(0.15, 0.85)
        x, y = 0.43 * s * math.cos(a), 0.25 * s * math.sin(a) + 0.01
        z = zf + 0.27 * math.sqrt(max(0.0, 1 - s * s))
        nrm = (x / 0.43 ** 2, (y - 0.01) / 0.25 ** 2, (z - zf) / 0.27 ** 2)
        tilt = np.array(nrm) / np.linalg.norm(nrm) + rng.normal(0, 0.25, 3)
        disc(f"coin{k}", "coins", (x, y, z - 0.004), tilt, 0.034, 0.008, inner=True)
    ellipsoid("hoard_ruby", "ruby", (-0.12, -0.04, zf + 0.255), (0.035, 0.035, 0.03), seg=10,
              inner=True, gem=True)
    ellipsoid("hoard_emerald", "emerald", (0.15, 0.06, zf + 0.24), (0.032, 0.032, 0.028), seg=10,
              inner=True, gem=True)
    ellipsoid("hoard_sapphire", "sapphire", (0.02, 0.09, zf + 0.262), (0.03, 0.03, 0.026), seg=10,
              inner=True, gem=True)

    # gold: the rim round the top, corner posts, two straps front and back
    box("rim_front", "gold", -W - E, W + E, -D - E, -D + 0.02, ZT - 0.045, ZT)
    box("rim_back", "gold", -W - E, W + E, D - 0.02, D + E, ZT - 0.045, ZT)
    box("rim_left", "gold", -W - E, -W + 0.02, -D, D, ZT - 0.045, ZT)
    box("rim_right", "gold", W - 0.02, W + E, -D, D, ZT - 0.045, ZT)
    for sx in (-1, 1):
        for sy in (-1, 1):
            x0, x1 = sorted((sx * (W - 0.06), sx * (W + E)))
            y0, y1 = sorted((sy * (D - 0.06), sy * (D + E)))
            box(f"corner_{sx}{sy}", "gold", x0, x1, y0, y1, Z0, ZT - 0.045)
        for sy, nm in ((-1, "front"), (1, "back")):
            y0, y1 = sorted((sy * D, sy * (D + 0.01)))
            box(f"strap_{nm}_{sx}", "gold", sx * 0.27 - 0.03, sx * 0.27 + 0.03, y0, y1, Z0, ZT - 0.045)
    # the lock: a stepped plate, a ruby, the keyhole
    box("lockplate", "gold", -0.085, 0.085, -D - 0.02, -D, 0.30, ZT - 0.045)
    box("lockplate_tip", "gold", -0.05, 0.05, -D - 0.02, -D, 0.255, 0.30)
    ellipsoid("lock_ruby", "ruby", (0.0, -D - 0.03, 0.445), (0.036, 0.022, 0.036), seg=12, gem=True)
    box("keyhole", "iron", -0.013, 0.013, -D - 0.026, -D - 0.019, 0.30, 0.37)
    # runes inlaid in the top front plank, either side of the lock
    for k, x in enumerate((-0.215, -0.165, -0.115, 0.115, 0.165, 0.215)):
        box(f"rune{k}", "rune", x - 0.012, x + 0.012, -D - 0.006, -D, 0.43, 0.48, rune=True)
    # amethysts on the front corner posts, handles on the sides
    for sx in (-1, 1):
        ellipsoid(f"post_gem_{sx}", "amethyst", (sx * (W - 0.02), -D - E - 0.012, 0.34),
                  (0.026, 0.016, 0.03), seg=10, gem=True)
        box(f"handle_mount_{sx}", "gold", min(sx * W, sx * (W + 0.02)), max(sx * W, sx * (W + 0.02)),
            -0.04, 0.04, 0.40, 0.45)
        torus_x(f"handle_{sx}", "gold", (sx * (W + 0.03), 0.0, 0.36), 0.06, 0.013)

    # --- the lid: an arch of planks, gold bands over it, velvet under it
    def arc(a0, a1, ry, rz, n):
        return [(-ry * math.cos(a), ZT + rz * math.sin(a))
                for a in np.linspace(a0, a1, n)]

    planks = 4
    for k in range(planks):
        a0, a1 = math.pi * k / planks, math.pi * (k + 1) / planks
        prof = [(0.0, ZT)] + arc(a0, a1, D, H, 7)
        prism_x(f"lid_plank{k}", "wood", prof, -W + 0.004, W - 0.004, smooth=True, lid=True)
    for sx in (-1, 1):
        prof = arc(0.02, math.pi - 0.02, D - 0.012, H - 0.012, 24)
        x0, x1 = sorted((sx * (W - 0.004), sx * W))
        prism_x(f"lid_end_{sx}", "wood_end", prof, x0, x1, lid=True)

    def band(name, x0, x1, extra=E):
        outer = arc(0, math.pi, D + extra, H + extra, 26)
        inner = arc(math.pi, 0, D - 0.01, H - 0.01, 26)
        prism_x(name, "gold", outer + inner, x0, x1, smooth=True, lid=True)

    band("lid_edge_left", -W - 0.008, -W + 0.045)
    band("lid_edge_right", W - 0.045, W + 0.008)
    for sx in (-1, 1):
        band(f"lid_strap_{sx}", sx * 0.27 - 0.03, sx * 0.27 + 0.03)
    band("lid_spine", -0.022, 0.022, extra=0.008)
    # the lid's own rim, where it meets the body's
    box("lid_rim_front", "gold", -W - E, W + E, -D - E, -D + 0.02, ZT, ZT + 0.04, lid=True)
    box("lid_rim_back", "gold", -W - E, W + E, D - 0.02, D + E, ZT, ZT + 0.04, lid=True)
    # the medallion near the crown, a sapphire in it
    a = math.radians(62)
    cy, cz = -(D + 0.004) * math.cos(a), ZT + (H + 0.004) * math.sin(a)
    nrm = (0.0, -math.cos(a) / D, math.sin(a) / H)
    disc("medallion", "gold", (0.0, cy, cz), nrm, 0.07, 0.018, seg=16, lid=True)
    nn = np.array(nrm) / np.linalg.norm(nrm)
    ellipsoid("lid_sapphire", "sapphire", tuple(np.array((0.0, cy, cz)) + nn * 0.024),
              (0.034, 0.034, 0.034), seg=12, lid=True, gem=True)
    # the hasp, hanging from the lid over the lock plate
    box("hasp", "gold", -0.04, 0.04, -D - 0.032, -D - 0.014, 0.47, ZT + 0.05, lid=True)
    # the velvet under the lid
    box("lid_lining", "velvet", -W + 0.025, W - 0.025, -D + 0.025, D - 0.025, ZT - 0.006, ZT + 0.0005,
        lid=True, inner=True)
    return hinge


class Rig:
    """The character's sprite camera: orthographic, FRAME_WORLD across, aimed
    PIVOT_Z above the ground; turned about the chest for a direction and
    tipped up for an elevation."""

    def __init__(self, sc):
        import bpy
        self.root = bpy.data.objects.new("SpriteRig", None)
        sc.collection.objects.link(self.root)
        cd = bpy.data.cameras.new("SpriteCam")
        cd.type = 'ORTHO'
        cd.ortho_scale = FRAME_WORLD
        cd.clip_start = 0.01
        cd.clip_end = 20.0
        self.cam = bpy.data.objects.new("SpriteCam", cd)
        sc.collection.objects.link(self.cam)
        self.cam.parent = self.root
        self.cam.location = (0.0, -5.0, 0.0)
        self.cam.rotation_euler = (math.radians(90), 0.0, 0.0)
        sc.camera = self.cam

    def view(self, elev, direction):
        from mathutils import Matrix
        e = math.radians(ELEVATIONS[elev])
        a = -math.radians(DIRECTIONS[direction])          # the camera goes the other way round
        self.root.matrix_world = (Matrix.Translation((0.0, 0.0, PIVOT_Z)) @
                                  Matrix.Rotation(a, 4, 'Z') @ Matrix.Rotation(-e, 4, 'X'))

    def world_to_camera(self):
        import bpy
        bpy.context.view_layer.update()
        return np.array(self.cam.matrix_world.inverted())


def project(M, P):
    """World points (n, 3) through a world-to-camera matrix: pixel x, y (y
    down) in a RES frame, and depth along the view."""
    P = np.asarray(P, float).reshape(-1, 3)
    C = P @ M[:3, :3].T + M[:3, 3]
    half = FRAME_WORLD / 2
    return (C[:, 0] / half * 0.5 + 0.5) * RES, (0.5 - C[:, 1] / half * 0.5) * RES, -C[:, 2]


def materials():
    import bpy

    def emit(name, build):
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

    def ids(nt):
        info = nt.nodes.new("ShaderNodeObjectInfo")
        cam = nt.nodes.new("ShaderNodeCameraData")
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(info.outputs["Object Index"], comb.inputs[0])
        nt.links.new(cam.outputs["View Z Depth"], comb.inputs[1])
        return comb.outputs[0]

    def normals(nt):
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        vt = nt.nodes.new("ShaderNodeVectorTransform")
        vt.vector_type = 'NORMAL'
        vt.convert_from = 'WORLD'
        vt.convert_to = 'CAMERA'
        nt.links.new(geo.outputs["Normal"], vt.inputs[0])
        return vt.outputs[0]

    return emit("ChestIds", ids), emit("ChestNormals", normals)


def render_setup(sc, threads):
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


def render_to_array(path):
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


def reduce(ids, depth, normal, alpha):
    """SUPER x SUPER blocks to one pixel: covered when most of the block is,
    the part most of it shows (the nearer on a tie), its mean normal and its
    nearest depth."""
    h, w = ids.shape
    n = SUPER * SUPER
    blk = lambda a: a.reshape(h // SUPER, SUPER, w // SUPER, SUPER, *a.shape[2:]).swapaxes(1, 2) \
        .reshape(h // SUPER, w // SUPER, n, *a.shape[2:])
    I, Dp, N, A = blk(ids), blk(depth), blk(normal), blk(alpha)
    cov = A > 0.5
    I = np.where(cov, I, 0)
    out_id = np.zeros((h // SUPER, w // SUPER), np.uint16)
    out_d = np.full(out_id.shape, np.inf, np.float32)
    out_n = np.zeros(out_id.shape + (3,), np.float32)
    count = np.zeros(out_id.shape, np.int32)
    for k in range(n):
        cand = I[:, :, k]
        votes = (I == cand[:, :, None]).sum(axis=2)
        dk = np.where(cov[:, :, k], Dp[:, :, k], np.inf)
        better = (cand > 0) & ((votes > count) | ((votes == count) & (dk < out_d)))
        out_id = np.where(better, cand, out_id)
        count = np.where(better, votes, count)
        out_d = np.where(better, dk, out_d)
    keep = (cov.sum(axis=2) * 2 >= n) & (out_id > 0)
    for k in range(n):
        same = (I[:, :, k] == out_id) & keep
        out_n += np.where(same[:, :, None], N[:, :, k], 0)
        out_d = np.where(same, np.minimum(out_d, Dp[:, :, k]), out_d)
    ln = np.linalg.norm(out_n, axis=2, keepdims=True)
    out_n = np.where(ln > 1e-6, out_n / np.maximum(ln, 1e-6), 0)
    out_id = np.where(keep, out_id, 0)
    out_d = np.where(keep, out_d, np.inf)
    return out_id.astype(np.uint16), out_d.astype(np.float32), out_n.astype(np.float32)


def passes(cache, threads=0, views=None):
    import bpy
    os.makedirs(cache, exist_ok=True)
    sc = bpy.context.scene
    hinge = build_chest()
    rig = Rig(sc)
    render_setup(sc, threads)
    mat_ids, mat_normals = materials()
    vl = bpy.context.view_layer
    tmp = os.path.join(cache, "_render.exr")
    angles = lid_angles()
    with open(os.path.join(cache, "parts.json"), "w") as f:
        json.dump(PARTS, f, indent=1)
    cams = {}
    for elev in ELEVATIONS:
        for direction in DIRECTIONS:
            rig.view(elev, direction)
            cams[f"{elev}_{direction}"] = rig.world_to_camera().tolist()
            if views and f"{elev}_{direction}" not in views:
                continue
            for ang in angles:
                out = os.path.join(cache, f"{elev}_{direction}_{ang:05.1f}.npz")
                if os.path.exists(out):
                    continue
                hinge.rotation_euler = (-math.radians(ang), 0.0, 0.0)
                vl.material_override = mat_ids
                a = render_to_array(tmp)
                vl.material_override = mat_normals
                b = render_to_array(tmp)
                ids, depth, normal = reduce(np.rint(a[:, :, 0]).astype(np.int32), a[:, :, 1],
                                            b[:, :, :3], a[:, :, 3])
                np.savez_compressed(out, ids=ids, depth=depth, normal=normal)
                print(f"[chest] {elev} {direction} lid {ang:5.1f}", flush=True)
    with open(os.path.join(cache, "cameras.json"), "w") as f:
        json.dump(cams, f)


# ================================================================== draw (numpy, Pillow)

L = np.array([-0.55, 0.62, 0.56])
L = L / np.linalg.norm(L)                 # the light: upper left, towards the viewer


class Chest:
    """Everything drawing needs about the chest's parts."""

    def __init__(self, parts):
        self.parts = parts
        n = len(parts) + 1
        self.mat = [""] + [p["mat"] for p in parts]
        self.inner = np.array([False] + [p["inner"] for p in parts])
        self.gem = np.array([False] + [p["gem"] for p in parts])
        self.rune = np.array([False] + [p["rune"] for p in parts])
        self.metal = np.array([False] + [p["mat"] in ("gold", "coins", "iron") or p["gem"] for p in parts])
        mats = sorted(set(self.mat[1:]))
        self.mat_index = np.array([0] + [mats.index(m) + 1 for m in self.mat[1:]])
        self.mats = [""] + mats
        self.ramp = np.zeros((n, 5, 3))
        self.lit = np.zeros((n, 4, 3))
        for i in range(1, n):
            m = self.mat[i]
            self.ramp[i] = [hexrgb(c) for c in RAMPS[m]]
            self.lit[i] = [hexrgb(c) for c in LIT.get(m, RAMPS[m][1:])]


def shade(ch, ids, normal, lit_strength):
    """Cel-shaded colours (h, w, 3) and how bright each pixel's band is."""
    d = normal @ L
    band = np.where(d < -0.05, 1, np.where(d < 0.38, 2, np.where(d < 0.8, 3, 4)))
    # only metal and gems get the top highlight
    band = np.where((band == 4) & ~ch.metal[ids], 3, band)
    rgb = ch.ramp[ids, band]
    # the inside, lit: lifted a band or two, in the warm ramp
    if lit_strength > 0:
        inner = ch.inner[ids] & (ids > 0)
        lift = 1 if lit_strength < 0.45 else 2
        lb = np.clip(band - 1 + lift - 1, 0, 3)
        lit_rgb = ch.lit[ids, lb]
        rgb = np.where(inner[:, :, None], lit_rgb, rgb)
    return rgb, band


def line_art(ch, ids, depth, rgb):
    """One-pixel lines on the chest's own pixels: round its silhouette, where
    it passes in front of something well behind it, between gold and wood,
    and along the seams between planks."""
    h, w = ids.shape
    out = rgb.copy()
    covered = ids > 0
    outline = ch.ramp[ids, 0]
    line = np.zeros((h, w), bool)
    seam = np.zeros((h, w), bool)
    pad_i = np.pad(ids, 1)
    pad_d = np.pad(depth, 1, constant_values=np.inf)
    mat = ch.mat_index[ids]
    pad_m = np.pad(mat, 1)
    metal = ch.metal[ids]
    # (depths of empty pixels are infinite: comparing two of them is no edge)
    with np.errstate(invalid="ignore"):
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni = pad_i[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            nd = pad_d[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            nm = pad_m[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            line |= covered & (ni == 0)
            line |= covered & (ni > 0) & (nd - depth > 0.07)
            # wood (or velvet) meeting a fitting: the wood side is darkened
            line |= covered & (ni > 0) & ~metal & ch.metal[ni] & (np.abs(nd - depth) < 0.07)
            # the planks: a seam under each one's neighbour above / beside
            seam |= covered & (ni > 0) & (ni != ids) & (nm == mat) & (np.abs(nd - depth) < 0.07) \
                & ~metal & ((dy == -1) | (dx == -1))
    gems = ch.gem[ids]
    out = np.where((seam & ~line)[:, :, None], ch.ramp[ids, 1], out)
    out = np.where((line & ~(gems & ~(np.pad(ids, 1)[0:h, 1:w + 1] == 0)))[:, :, None], outline, out)
    return out


def star(canvas, alpha, x, y, size, colours, a=1.0):
    """A four-pointed glint: a bright core, arms in the second colour."""
    h, w = alpha.shape
    pts = [(0, 0, 1)]
    for r in range(1, size + 1):
        c = 1 if r < size else 0
        pts += [(r, 0, c), (-r, 0, c), (0, r, c), (0, -r, c)]
    for dx, dy, c in pts:
        xx, yy = int(round(x)) + dx, int(round(y)) + dy
        if 0 <= xx < w and 0 <= yy < h:
            canvas[yy, xx] = hexrgb(colours[c])
            alpha[yy, xx] = max(alpha[yy, xx], a)


def gem_points(ch, ids):
    """Where each gem's glint goes in this view (its upper-left lit spot),
    for the gems that show."""
    pts = []
    for i, p in enumerate(ch.parts, start=1):
        if not p["gem"]:
            continue
        ys, xs = np.nonzero(ids == i)
        if len(xs) == 0:
            continue
        k = np.argmin(xs + ys)
        pts.append((i, xs[k] + 0.6 * (np.mean(xs) - xs[k]), ys[k] + 0.6 * (np.mean(ys) - ys[k])))
    return pts


def light_rays(M, depth, t, strength, rng_seed=3):
    """The light rising out of the open chest - a soft glow over the opening
    and brighter shafts in it, flickering - as (alpha, brightness) per pixel,
    hidden behind whatever of the chest is in front of it."""
    h, w = depth.shape
    acc = np.zeros((h, w))
    core = np.zeros((h, w))
    rng = np.random.default_rng(rng_seed)

    def splat(P, a, bright):
        px, py, pd = project(M, P)
        xi, yi = px.astype(int), py.astype(int)
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        xi, yi, pd, a, bright = xi[ok], yi[ok], pd[ok], a[ok], bright[ok]
        vis = pd < depth[yi, xi] + 0.005
        np.maximum.at(acc, (yi[vis], xi[vis]), a[vis])
        np.maximum.at(core, (yi[vis], xi[vis]), bright[vis])

    # the glow: light welling up out of the opening, narrowing and fading as it rises
    gx, gy, gz = np.meshgrid(np.linspace(-0.46, 0.46, 46), np.linspace(-0.27, 0.27, 26),
                             np.linspace(0.40, 1.05, 44), indexing="ij")
    fade = np.clip(1 - (gz - 0.40) / 0.65, 0, 1)
    narrow = 1 - 0.45 * (1 - fade)
    rr = (gx / (0.46 * narrow)) ** 2 + (gy / (0.27 * narrow)) ** 2
    a = 0.62 * fade ** 0.8 * np.clip(1 - rr, 0, 1) ** 0.6
    P = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    splat(P, a.ravel(), (0.15 * fade).ravel())
    # the shafts
    for k in range(7):
        x = -0.38 + 0.76 * (k + 0.5) / 7 + rng.uniform(-0.04, 0.04)
        y = rng.uniform(-0.15, 0.15)
        ph = rng.uniform(0, 2 * math.pi)
        top = ZT + 0.35 + 0.6 * (0.6 + 0.4 * math.sin(2 * math.pi * 2 * t + ph))
        zs = np.linspace(0.38, top, 90)
        fz = 1 - (zs - zs[0]) / (top - zs[0])
        for off, a in ((-0.03, 0.75), (0.0, 1.1), (0.03, 0.75)):
            P = np.stack([np.full_like(zs, x + off), np.full_like(zs, y), zs], axis=1)
            splat(P, fz * a, fz * (1.0 if off == 0 else 0.4))
    return acc * strength, core * strength


def chest_frames(ch, cam, data_for, state):
    """The chest layer's frames for one view and state: RGBA uint8 (n, RES, RES, 4)."""
    M = np.array(cam)
    if state == "idle":
        frames = [(0.0, 0.0, f / IDLE_FRAMES) for f in range(IDLE_FRAMES)]
    elif state == "opened":
        frames = [(OPEN_ANGLE, 1.0, f / OPENED_FRAMES) for f in range(OPENED_FRAMES)]
    elif state == "open":
        frames = [(a, light_of(a, True), f / 20) for f, a in enumerate(open_angles())]
    else:
        frames = [(a, light_of(a, False), f / 16) for f, a in enumerate(close_angles())]
    out = []
    for fi, (ang, light, t) in enumerate(frames):
        d = data_for(ang)
        ids, depth, normal = d["ids"].astype(np.int64), d["depth"], d["normal"]
        rgb, band = shade(ch, ids, normal, light)
        rgb = line_art(ch, ids, depth, rgb)
        alpha = (ids > 0).astype(float)
        # runes: a slow pulse shut, bright and quick open
        rune = ch.rune[ids]
        if rune.any():
            if state == "idle":
                level = 0.5 - 0.5 * math.cos(2 * math.pi * t)
            else:
                level = min(1.0, 0.55 + 0.45 * light + 0.15 * math.sin(2 * math.pi * 3 * t))
            idx = int(round(level * (len(RUNE_GLOW) - 1)))
            rgb = np.where(rune[:, :, None], hexrgb(RUNE_GLOW[idx]), rgb)
        # glints running over the gems
        gems = gem_points(ch, ids)
        if state in ("idle", "opened") and gems:
            g_period = 12
            k = int(t * len(frames)) // g_period
            phase = int(t * len(frames)) % g_period
            order = sorted(gems, key=lambda g: (g[1] + g[2]))
            gi = order[(k * 3 + (1 if state == "opened" else 0)) % len(order)]
            size = [0, 1, 2, 2, 1, 0, -1, -1, -1, -1, -1, -1][phase]
            if size >= 0:
                star(rgb, alpha, gi[1], gi[2], size, SPARKLE[::-1] if size else ["#ffffff", "#ffffff"])
        # the light: shafts rising out of it, sparkles over the hoard
        if light > 0.25:
            acc, core = light_rays(M, depth, t, light)
            ray = np.where(core[:, :, None] > 0.55, hexrgb(RAY[2]),
                           np.where(core[:, :, None] > 0.2, hexrgb(RAY[1]), hexrgb(RAY[0])))
            a_ray = np.clip(np.round(acc * 4) / 4, 0, 0.85)
            over = alpha > 0
            # over the chest the light is mixed into its colours; beside it,
            # it is the light's own colour, partly transparent
            mix = rgb * (1 - a_ray[:, :, None]) + ray * a_ray[:, :, None]
            rgb = np.where((a_ray > 0)[:, :, None], np.where(over[:, :, None], mix, ray), rgb)
            alpha = np.where(over, 1.0, np.maximum(alpha, a_ray))
            if state == "opened":
                rng = np.random.default_rng(fi // 4 + 11)
                hoard = np.argwhere(ch.inner[ids] & (ch.mat_index[ids] == ch.mats.index("coins")))
                if len(hoard):
                    for k in rng.choice(len(hoard), size=min(3, len(hoard)), replace=False):
                        yy, xx = hoard[k]
                        sz = [1, 2, 1, 0][fi % 4]
                        star(rgb, alpha, xx, yy, sz, ["#fff6c8", "#ffffff"])
        out.append(to_rgba(rgb, alpha))
    return np.stack(out)


def to_rgba(rgb, alpha):
    a = np.clip(np.round(alpha * 255), 0, 255).astype(np.uint8)
    c = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    c[a == 0] = 0
    return np.dstack([c, a])


# --- the smoke

def smoke_puffs(t):
    """The smoke at time t (0..1, one loop): three wisps winding round the
    chest, each a ribbon of puffs that twists as it goes, billows (smaller
    puffs turning round it) and breaks up towards its tail - (x, y, z,
    radius, weight). One loop is one turn round the chest, so the sheet loops
    without a jump."""
    puffs = []
    for wsp in range(3):
        ph = wsp * 2 * math.pi / 3
        head = 2 * math.pi * t + ph
        n = 24
        for k in range(n):
            u = k / (n - 1)
            if u > 0.6 and (k * 7 + wsp) % 3 == 0:
                continue                                  # the tail breaking up
            th = head - k * 0.09
            twist = 2 * math.pi * 2 * t - k * 0.6 + wsp * 2.1
            r = 0.86 + 0.045 * math.sin(3 * th + wsp)
            z = (0.32 + 0.19 * math.sin(2 * th + 1.7 * wsp) + 0.045 * math.sin(5 * th + wsp)
                 + 0.09 * u)
            size = (0.105 - 0.07 * u) * (1 + 0.12 * math.sin(2 * math.pi * 3 * t + k * 0.9 + wsp))
            wgt = 1.0 - 0.5 * u
            c, sn = math.cos(th), math.sin(th)
            puffs.append((r * c, r * sn, z, size, wgt))
            # billows: two smaller puffs turning round the ribbon
            for j in (0, 1):
                a = twist + j * math.pi
                off = size * 0.75
                rr, zz = r + off * math.cos(a), z + off * math.sin(a)
                puffs.append((rr * c, rr * sn, zz, size * 0.62, wgt * 0.8))
    return puffs


def smoke_sparkles(t):
    """Sparkles carried along with the wisps, each living a few frames."""
    out = []
    for wsp in range(3):
        for s in range(4):
            life = (t * SMOKE_FRAMES + s * 12 + wsp * 5) % SMOKE_FRAMES
            if life >= 8:
                continue
            born = (t * SMOKE_FRAMES - life) / SMOKE_FRAMES
            th = 2 * math.pi * born + wsp * 2 * math.pi / 3 - 0.25 - 0.3 * s
            r = 0.86 + 0.05 * math.sin(3 * th + wsp) + 0.07 * ((s % 2) * 2 - 1)
            z = 0.32 + 0.19 * math.sin(2 * th + 1.7 * wsp) + 0.09 + life * 0.014
            size = [0, 1, 1, 2, 2, 1, 1, 0][int(life)]
            out.append((r * math.cos(th), r * math.sin(th), z, size))
    return out


def smoke_layer(puffs, px, py, ramp):
    """Puffs melted into one body of smoke (a metaball field), cel-shaded as a
    whole from the upper left, denser in the middle and thinner - more
    transparent - at its edges: (rgb, alpha)."""
    yy, xx = np.mgrid[0:RES, 0:RES] + 0.5
    F = np.zeros((RES, RES))
    for (x, y, z, size, wgt), cx, cy in zip(puffs, px, py):
        R = size / FRAME_WORLD * RES * 1.6
        d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (R * R)
        F += wgt * np.clip(1 - d2, 0, None) ** 2
    covered = F > 0.30
    gy, gx = np.gradient(F)
    nrm = np.dstack([-gx * 6, gy * 6, np.full_like(F, 1.0)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    d = nrm @ L
    band = np.where(d < 0.30, 1, np.where(d < 0.62, 2, np.where(d < 0.86, 3, 4)))
    band = np.where(F < 0.45, np.minimum(band, 2), band)      # the thin edge is never bright
    rgb = ramp[band]
    alpha = np.where(F > 1.0, 0.86, np.where(F > 0.6, 0.7, 0.52)) * covered
    # a darker lip under the smoke
    below = np.roll(covered, -1, 0)
    lip = covered & ~below
    rgb = np.where(lip[:, :, None], ramp[0], rgb)
    return rgb, alpha


def smoke_frames(cam):
    """Both smoke layers for one view: (back, front), each RGBA (n, RES, RES, 4).
    A puff is behind when it is farther than the chest's middle."""
    M = np.array(cam)
    _, _, ref = project(M, [(0.0, 0.0, 0.42)])
    ref = ref[0]
    backs, fronts = [], []
    ramp = np.array([hexrgb(c) for c in SMOKE])
    for f in range(SMOKE_FRAMES):
        t = f / SMOKE_FRAMES
        puffs = smoke_puffs(t)
        px, py, pd = project(M, np.array([p[:3] for p in puffs]))
        sparks = smoke_sparkles(t)
        for side, store in (("back", backs), ("front", fronts)):
            sel = (pd > ref) if side == "back" else (pd <= ref)
            rgb, alpha = smoke_layer([p for p, s in zip(puffs, sel) if s], px[sel], py[sel], ramp)
            for x, y, z, size in sparks:
                sx, sy, sd = project(M, [(x, y, z)])
                if (sd[0] > ref) == (side == "back"):
                    star(rgb, alpha, sx[0], sy[0], size, SPARKLE[::-1] if size else ["#ffffff", "#ffffff"])
            store.append(to_rgba(rgb, alpha))
    return np.stack(backs), np.stack(fronts)


# --- writing sheets

def grid(n):
    """Columns for n frames: the near-square full grid the renders use."""
    best = None
    for cols in range(1, n + 1):
        rows = math.ceil(n / cols)
        waste = cols * rows - n
        score = (waste, abs(cols * RES - rows * RES * 1.4))
        if best is None or score < best[0]:
            best = (score, cols)
    return best[1]


def merge_colours(colours, inverse, limit):
    """Fold the rarest colours into their nearest kept neighbour until no more
    than `limit` are left (the light over the chest mixes a few too many)."""
    counts = np.bincount(inverse, minlength=len(colours)).astype(np.int64)
    keep = np.argsort(-counts)[:limit]
    kept = colours[keep].astype(np.float64)
    target = np.empty(len(colours), np.int64)
    for i, c in enumerate(colours.astype(np.float64)):
        d = ((kept[:, :3] - c[:3]) ** 2).sum(1) + 4 * (kept[:, 3] - c[3]) ** 2
        target[i] = np.argmin(d)
    return colours[keep], target[inverse]


def write_sheet(frames, path):
    """Frames (n, RES, RES, 4) to a palette PNG, left to right then top to
    bottom. A frame with nothing in it is marked with one pixel of alpha
    1/255, so the game does not drop it as an empty trailing cell."""
    from PIL import Image
    n = len(frames)
    cols = grid(n)
    rows = math.ceil(n / cols)
    sheet = np.zeros((rows * RES, cols * RES, 4), np.uint8)
    for i, fr in enumerate(frames):
        fr = fr.copy()
        if fr[:, :, 3].max() == 0:
            fr[RES - 1, RES // 2] = (0, 0, 0, 1)
        r, c = divmod(i, cols)
        sheet[r * RES:(r + 1) * RES, c * RES:(c + 1) * RES] = fr
    flat = sheet.reshape(-1, 4)
    colours, inverse = np.unique(flat, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    # transparent first
    clear = np.nonzero(colours[:, 3] == 0)[0]
    order = list(clear[:1]) + [i for i in range(len(colours)) if i not in set(clear[:1])]
    if len(colours) > 256:
        colours, inverse = merge_colours(colours, inverse, 256)
        clear = np.nonzero(colours[:, 3] == 0)[0]
        order = list(clear[:1]) + [i for i in range(len(colours)) if i not in set(clear[:1])]
    remap = np.zeros(len(colours), np.int64)
    for new, old in enumerate(order):
        remap[old] = new
    idx = remap[inverse].astype(np.uint8).reshape(sheet.shape[:2])
    pal = colours[order]
    im = Image.fromarray(idx, mode="P")
    im.putpalette(pal[:, :3].reshape(-1).tolist())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.save(path, transparency=bytes(pal[:, 3].tolist()), optimize=True)


def draw(cache, out_dir, preview=None, views=None):
    with open(os.path.join(cache, "parts.json")) as f:
        parts = json.load(f)
    with open(os.path.join(cache, "cameras.json")) as f:
        cams = json.load(f)
    ch = Chest(parts)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "profile.json"), "w") as f:
        json.dump({"frameWidth": RES, "frameHeight": RES, "frameWorldSize": FRAME_WORLD,
                   "pivotHeight": PIVOT_Z, "fps": FPS, "pixelArt": True}, f)
    shots = {}
    for elev in ELEVATIONS:
        for direction in DIRECTIONS:
            view = f"{elev}_{direction}"
            if views and view not in views:
                continue
            cache_data = {}

            def data_for(ang, elev=elev, direction=direction, cache_data=cache_data):
                if ang not in cache_data:
                    cache_data[ang] = dict(np.load(os.path.join(cache, f"{elev}_{direction}_{ang:05.1f}.npz")))
                return cache_data[ang]

            for state in ("idle", "open", "opened", "close"):
                frames = chest_frames(ch, cams[view], data_for, state)
                write_sheet(frames, os.path.join(out_dir, "chest", f"{state}_{view}.png"))
                shots[(view, state)] = frames
            back, front = smoke_frames(cams[view])
            write_sheet(back, os.path.join(out_dir, "smoke_back", f"swirl_{view}.png"))
            write_sheet(front, os.path.join(out_dir, "smoke_front", f"swirl_{view}.png"))
            shots[(view, "back")] = back
            shots[(view, "front")] = front
            print(f"[chest] drew {view}", flush=True)
    if preview:
        contact_sheet(shots, preview)


def over(dst, src):
    a = src[:, :, 3:4] / 255.0
    rgb = src[:, :, :3] * a + dst[:, :, :3] * (1 - a)
    alpha = src[:, :, 3:4] + dst[:, :, 3:4] * (1 - a)
    return np.dstack([rgb, alpha]).astype(np.float64)


def composite(shots, view, state, f):
    """A frame as the game draws it: smoke behind, the chest, smoke in front."""
    back, front = shots[(view, "back")], shots[(view, "front")]
    chest = shots[(view, state)]
    img = np.zeros((RES, RES, 4))
    img = over(img, back[f % len(back)].astype(np.float64))
    img = over(img, chest[min(f, len(chest) - 1)].astype(np.float64))
    img = over(img, front[f % len(front)].astype(np.float64))
    return img


def contact_sheet(shots, path, scale=2):
    """Every view drawn (idle and opened) over a ground grey, for the README."""
    from PIL import Image
    views = sorted({v for v, _ in shots}, key=lambda v: (list(ELEVATIONS).index(v.split("_")[0]),
                                                        list(DIRECTIONS).index(v.split("_")[1])))
    rows = []
    for state, f in (("idle", 0), ("opened", 0)):
        for elev in ELEVATIONS:
            row = [v for v in views if v.startswith(elev + "_")]
            if not row:
                continue
            tiles = []
            for v in row:
                img = composite(shots, v, state, f)
                bg = np.zeros((RES, RES, 4)) + [150, 156, 168, 255]
                tiles.append(over(bg, img)[:, :, :3])
            rows.append(np.concatenate(tiles, axis=1))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=150) for r in rows]
    sheet = np.concatenate(rows, axis=0).astype(np.uint8)
    Image.fromarray(sheet).resize((sheet.shape[1] * scale, sheet.shape[0] * scale), Image.NEAREST).save(path)


# ================================================================== command line

def main(argv):
    if not argv or argv[0] not in ("passes", "draw"):
        print(__doc__)
        return 2
    opts = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    args = [a for a in argv[1:] if "=" not in a]
    if argv[0] == "passes":
        views = opts.get("views")
        passes(args[0], int(opts.get("threads", 0)), views.split(",") if views else None)
    else:
        views = opts.get("views")
        draw(args[0], args[1], opts.get("preview"), views.split(",") if views else None)
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(argv))
