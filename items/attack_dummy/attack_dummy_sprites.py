"""
The attack dummy for Larson's Game: a straw training dummy on a stake,
modelled here in Blender and drawn as 128-pixel pixel art from the game's 24
views - the same 8 directions x 3 heights as the character - in the game's
128-colour palette (generic_feminine_model/pixel_palette.json).

Two steps, like the treasure chest's (items/ornate_treasure_chest/), so the
look can be changed without rendering again:

    passes   (needs Blender)  build the dummy and render, for every view and
                              every pose the animations use, which part each
                              pixel shows, its normal and its depth, into a cache
    draw     (numpy, Pillow)  draw the sheets from the cache: cel-shaded pixel
                              art and line art, snapped to the palette

    blender -b --factory-startup --python attack_dummy_sprites.py -- passes /tmp/dummy_cache
    python attack_dummy_sprites.py draw /tmp/dummy_cache \\
        /path/to/Larsons-Game/assets/sprites/objects/attack_dummy [preview=dummy_views.png]

(`python attack_dummy_sprites.py passes /tmp/dummy_cache` works too with
Blender's Python module installed - `pip install bpy`. `views=side_s,middle_se`
limits either step to some views, `threads=N` the renderer's threads.)

What it writes, the game's object-sprite contract (Larsons-Game
assets/sprites/README.md, "Objects"):

    attack_dummy/profile.json                        2.4 m frame, aimed 0.9 m up, 24 fps
    attack_dummy/dummy/idle_<elev>_<dir>.png         48 frames, loops: a slow sway
    attack_dummy/dummy/hit_<side>_<elev>_<dir>.png   16 frames, once: struck on its
                                                     front, back, left or right side,
                                                     it rocks away on its stake and
                                                     wobbles back
    attack_dummy/dummy/fall_<side>_<elev>_<dir>.png  12 frames, once: knocked down -
                                                     the stake tipped over in the
                                                     ground, away from the blow
    attack_dummy/dummy/down_<side>_<elev>_<dir>.png   1 frame: lying over like that
    attack_dummy/dummy/rise_<side>_<elev>_<dir>.png  18 frames, once: springing back
                                                     up, and a wobble

The side is the side that was struck, in the dummy's own terms: "front" is
its face and the target painted on its chest, "left" its left arm.

The camera is the character's: orthographic, the frame 2.4 m wide, from the
side (0 degrees), at 45 degrees and from straight above, for the directions
s se e ne n nw w sw (the way the dummy's face looks in the picture). The
dummy stands 1.62 m tall on the character's scale: 1.875 cm a pixel, like
her 128-pixel sprites. It leans over at most 36 degrees, so it stays inside
the frame from every side.
"""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PALETTE = os.path.join(HERE, "..", "..", "generic_feminine_model", "pixel_palette.json")

RES = 128                 # the frame
SUPER = 2                 # rendered at RES * SUPER and reduced
FRAME_WORLD = 2.4         # metres across a frame
PIVOT_Z = 0.9             # the camera aims this far above the ground
FPS = 24

ELEVATIONS = {"side": 0.0, "middle": 45.0, "top": 90.0}
DIRECTIONS = {"s": 0, "se": 45, "e": 90, "ne": 135, "n": 180, "nw": -135, "w": -90, "sw": -45}

# ------------------------------------------------------------------ animation
#
# A pose is the stake tipped over by a whole number of degrees toward one of
# four ways in the dummy's own frame (its face looks along -Y, its left arm
# is at +X): away from the side struck. Small angles are kept to 2 degrees,
# bigger ones to 4, so the cache holds a few dozen poses, not hundreds.
SIDES = {"front": (0.0, 1.0), "back": (0.0, -1.0), "left": (-1.0, 0.0), "right": (1.0, 0.0)}
OPPOSITE = {"front": "back", "back": "front", "left": "right", "right": "left"}

IDLE_FRAMES = 48
HIT = [6, 12, 14, 11, 6, 0, -4, -6, -4, -2, 1, 3, 2, 1, 0, 0]
FALL = [4, 10, 18, 26, 32, 38, 34, 32, 34, 36, 36, 36]
DOWN = 36
RISE = [36, 34, 30, 22, 14, 6, 0, -6, -8, -6, -2, 2, 4, 3, 1, 0, -1, 0]


def quantise(a):
    step = 1 if abs(a) <= 2 else 2 if abs(a) <= 14 else 4
    return int(math.copysign(step * math.floor(abs(a) / step + 0.5), a))


def pose(side, angle):
    """The pose key for the stake tipped `angle` degrees away from `side`
    (a negative angle: toward it)."""
    a = quantise(angle)
    if a == 0:
        return ("front", 0)
    if a < 0:
        side, a = OPPOSITE[side], -a
    # tipping away from the back is tipping toward the front, and so on:
    # store every pose by the way it tips, named by the side it tips away from
    return (side, a)


def state_poses():
    """Every state's frames as pose keys: {state: [(side, angle), ...]}."""
    out = {"idle": [pose("front", 1.4 * math.sin(2 * math.pi * f / IDLE_FRAMES)) for f in range(IDLE_FRAMES)]}
    for side in SIDES:
        out[f"hit_{side}"] = [pose(side, a) for a in HIT]
        out[f"fall_{side}"] = [pose(side, a) for a in FALL]
        out[f"down_{side}"] = [pose(side, DOWN)]
        out[f"rise_{side}"] = [pose(side, a) for a in RISE]
    return out


def all_poses():
    keys = set()
    for frames in state_poses().values():
        keys.update(frames)
    return sorted(keys, key=lambda k: (k[1] != 0, k[0], k[1]))


def pose_name(key):
    side, a = key
    return "upright" if a == 0 else f"{side}{a:02d}"


# ------------------------------------------------------------------ the parts
PARTS = []      # dicts: name, mat, static (the ground mound: never tips)


def part(name, mat, static=False):
    PARTS.append(dict(name=name, mat=mat, static=static))
    return len(PARTS)          # pass index; 0 is nothing


# Materials: line, shadow, mid, light, highlight - snapped to the palette
# when drawn (the line among its 28 line darks, the rest among its 100 fills).
RAMPS = {
    "burlap":  ["#41362f", "#92592a", "#b98043", "#e0be8f", "#feedc7"],
    "patch":   ["#41362f", "#64412b", "#92592a", "#bea777", "#e0be8f"],
    "straw":   ["#7d5129", "#9a5e00", "#d18806", "#f9c36d", "#fcdd9e"],
    "wood":    ["#270d09", "#4e2507", "#7c3c24", "#9d5e34", "#b56a40"],
    "rope":    ["#41362f", "#665d56", "#918780", "#c2c4cd", "#f1f1f8"],
    "paint":   ["#310303", "#92022c", "#ca1525", "#fa3c28", "#ff9c8a"],
    "cream":   ["#7d5129", "#e0be8f", "#feedc7", "#fff0db", "#ffffff"],
    "thread":  ["#171618", "#130e0f", "#231c18", "#3e3631", "#3e3631"],
    "earth":   ["#231101", "#4e2507", "#64412b", "#80562f", "#92592a"],
    "grass":   ["#011c10", "#355316", "#3ba440", "#7ea644", "#7ee728"],
}
# Which take the bright top highlight (the rest stop at their light band).
SHINY = {"cream", "paint", "rope"}


def hexrgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


# ================================================================== passes (Blender)

def build_dummy():
    import bpy
    import bmesh

    PARTS.clear()
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    col = bpy.context.scene.collection
    tilt = bpy.data.objects.new("Tilt", None)          # the stake's foot, in the ground
    col.objects.link(tilt)

    def add(name, verts, faces, idx, smooth=False, static=False):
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
        if not static:
            ob.parent = tilt
        return ob

    def box(name, mat, x0, x1, y0, y1, z0, z1, **kw):
        idx = part(name, mat, kw.get("static", False))
        v = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
        f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return add(name, v, f, idx, static=kw.get("static", False))

    def frame_of(axis):
        nz = np.array(axis, float)
        nz /= np.linalg.norm(nz)
        ax = np.cross(nz, [0, 0, 1] if abs(nz[2]) < 0.9 else [1, 0, 0])
        ax /= np.linalg.norm(ax)
        return nz, ax, np.cross(nz, ax)

    def tube(name, mat, a, b, ra, rb=None, seg=12, smooth=True, cap=True, **kw):
        """A cylinder (or a cone, rb != ra; rb 0 for a point) from a to b."""
        idx = part(name, mat, kw.get("static", False))
        rb = ra if rb is None else rb
        a, b = np.array(a, float), np.array(b, float)
        nz, ax, ay = frame_of(b - a)
        v = []
        for c, r in ((a, ra), (b, rb)):
            for j in range(seg):
                ph = 2 * math.pi * j / seg
                v.append(tuple(c + (ax * math.cos(ph) + ay * math.sin(ph)) * r))
        f = [(j, (j + 1) % seg, seg + (j + 1) % seg, seg + j) for j in range(seg)]
        if cap:
            f += [tuple(range(seg)), tuple(range(2 * seg - 1, seg - 1, -1))]
        return add(name, v, f, idx, smooth=smooth, static=kw.get("static", False))

    def ellipsoid(name, mat, c, r, seg=16, squash=None, dome=False, **kw):
        """An ellipsoid; `squash(z01)` scales its girth along its height (a
        sack bulging at the middle); as a dome, its upper half on a flat base."""
        idx = part(name, mat, kw.get("static", False))
        rings = seg // 2
        bottom = c[2] if dome else c[2] - r[2]
        v = [(c[0], c[1], bottom)]
        for i in range(1, rings):
            th = math.pi * i / rings - math.pi / 2
            if dome:
                th = (th + math.pi / 2) / 2
            s = squash((math.sin(th) + 1) / 2) if squash else 1.0
            for j in range(seg):
                ph = 2 * math.pi * j / seg
                v.append((c[0] + s * r[0] * math.cos(th) * math.cos(ph),
                          c[1] + s * r[1] * math.cos(th) * math.sin(ph),
                          c[2] + r[2] * math.sin(th)))
        v.append((c[0], c[1], c[2] + r[2]))
        f = [(0, 1 + (j + 1) % seg, 1 + j) for j in range(seg)]
        for i in range(rings - 2):
            a, b = 1 + i * seg, 1 + (i + 1) * seg
            f += [(a + j, a + (j + 1) % seg, b + (j + 1) % seg, b + j) for j in range(seg)]
        top = len(v) - 1
        a = 1 + (rings - 2) * seg
        f += [(a + j, a + (j + 1) % seg, top) for j in range(seg)]
        return add(name, v, f, idx, smooth=True, static=kw.get("static", False))

    def disc(name, mat, c, normal, r, h, seg=18, **kw):
        idx = part(name, mat)
        nz, ax, ay = frame_of(normal)
        c = np.array(c, float)
        v = []
        for k in (0, 1):
            for j in range(seg):
                ph = 2 * math.pi * j / seg
                v.append(tuple(c + nz * h * k + (ax * math.cos(ph) + ay * math.sin(ph)) * r))
        f = [tuple(range(seg)), tuple(range(2 * seg - 1, seg - 1, -1))]
        f += [(j, (j + 1) % seg, seg + (j + 1) % seg, seg + j) for j in range(seg)]
        return add(name, v, f, idx)

    def ring(name, mat, c, R, r, rz=1.0, seg=24, tube_seg=6, ry=None):
        """A rope tied round: a torus lying flat, R across (ry front to back)."""
        idx = part(name, mat)
        ry = R if ry is None else ry
        v = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            for j in range(tube_seg):
                b = 2 * math.pi * j / tube_seg
                v.append((c[0] + (R + r * math.cos(b)) * math.cos(a),
                          c[1] + (ry + r * math.cos(b)) * math.sin(a),
                          c[2] + r * rz * math.sin(b)))
        f = []
        for i in range(seg):
            for j in range(tube_seg):
                a0, a1 = i * tube_seg, ((i + 1) % seg) * tube_seg
                f.append((a0 + j, a0 + (j + 1) % tube_seg, a1 + (j + 1) % tube_seg, a1 + j))
        return add(name, v, f, idx, smooth=True)

    rng = np.random.default_rng(5)

    def tuft(name, base, out, n, length, spread, r0=0.016):
        """A bundle of straw poking out of a sack: thin cones fanned along `out`."""
        out = np.array(out, float)
        out /= np.linalg.norm(out)
        _, ax, ay = frame_of(out)
        for k in range(n):
            d = out + (ax * rng.uniform(-1, 1) + ay * rng.uniform(-1, 1)) * spread
            d /= np.linalg.norm(d)
            a = np.array(base, float) + (ax * rng.uniform(-1, 1) + ay * rng.uniform(-1, 1)) * 0.02
            tube(f"{name}{k}", "straw", a, a + d * length * rng.uniform(0.75, 1.15), r0, 0.0, seg=5,
                 smooth=False)

    # --- the ground: a mound of earth round the stake, a few blades of grass (it never tips)
    ellipsoid("mound", "earth", (0.0, 0.0, -0.01), (0.21, 0.19, 0.07), seg=18, dome=True, static=True)
    for k in range(9):
        a = 2 * math.pi * k / 9 + rng.uniform(-0.2, 0.2)
        r = rng.uniform(0.15, 0.23)
        x, y = r * math.cos(a), r * math.sin(a)
        tube(f"grass{k}", "grass", (x, y, 0.0), (x * 1.18, y * 1.18, rng.uniform(0.07, 0.12)), 0.02, 0.0,
             seg=4, smooth=False, static=True)

    # --- the stake, driven into the mound
    tube("stake", "wood", (0.0, 0.0, 0.02), (0.0, 0.0, 1.30), 0.042, seg=10)
    tube("stake_top", "wood", (0.0, 0.0, 1.30), (0.0, 0.0, 1.38), 0.042, 0.030, seg=10)

    # --- the body: a burlap sack, stuffed, bulging at the middle, tied at the waist
    def sack(z01):
        return 0.82 + 0.26 * math.sin(math.pi * min(1.0, max(0.0, z01)))
    ellipsoid("torso", "burlap", (0.0, 0.0, 1.03), (0.24, 0.16, 0.30), seg=20, squash=sack)
    box("patch", "patch", 0.07, 0.17, -0.145, -0.11, 0.90, 0.99)            # sewn on low on its left
    ring("waist_rope", "rope", (0.0, 0.0, 0.86), 0.205, 0.016, ry=0.138)
    tuft("waist_straw", (0.0, -0.06, 0.76), (0.0, -0.3, -1.0), 7, 0.11, 0.55)
    tuft("waist_straw_b", (0.0, 0.06, 0.76), (0.0, 0.3, -1.0), 6, 0.10, 0.55)
    # the target painted on its chest: red, cream, a red bull's-eye
    front = (0.0, -1.0, 0.12)
    disc("target_ring", "paint", (0.0, -0.163, 1.08), front, 0.115, 0.014)
    disc("target_cream", "cream", (0.0, -0.172, 1.08), front, 0.078, 0.008)
    disc("target_eye", "paint", (0.0, -0.178, 1.08), front, 0.038, 0.006)

    # --- the arms: a crossbar through the shoulders, stuffed sleeves, straw hands
    tube("crossbar", "wood", (-0.50, 0.0, 1.22), (0.50, 0.0, 1.22), 0.024, seg=8)
    for sx in (-1, 1):
        tube(f"sleeve_{sx}", "burlap", (sx * 0.16, 0.0, 1.21), (sx * 0.39, 0.0, 1.19), 0.07, 0.058, seg=12)
        tube(f"cuff_{sx}", "rope", (sx * 0.365, 0.0, 1.19), (sx * 0.395, 0.0, 1.19), 0.064, seg=12)
        tuft(f"hand_{sx}", (sx * 0.40, 0.0, 1.19), (sx * 1.0, 0.0, -0.15), 6, 0.10, 0.45)

    # --- the head: a burlap ball on the stake's top, tied at the neck, a face stitched on
    tube("neck", "burlap", (0.0, 0.0, 1.29), (0.0, 0.0, 1.40), 0.062, seg=12)
    ring("neck_rope", "rope", (0.0, 0.0, 1.355), 0.068, 0.017)
    ellipsoid("head", "burlap", (0.0, 0.0, 1.49), (0.135, 0.125, 0.14), seg=16)
    tuft("hair", (0.0, 0.02, 1.61), (0.0, 0.25, 1.0), 7, 0.08, 0.7, r0=0.014)
    # button eyes and a stitched mouth, on the face's front (-Y)
    for sx in (-1, 1):
        disc(f"eye_{sx}", "thread", (sx * 0.048, -0.118, 1.515), (sx * 0.25, -1.0, 0.1), 0.026, 0.012)
    box("mouth", "thread", -0.052, 0.052, -0.13, -0.108, 1.43, 1.452)
    return tilt


class Rig:
    """The character's sprite camera: orthographic, FRAME_WORLD across, aimed
    PIVOT_Z above the ground; turned about the dummy for a direction and
    tipped up for an elevation (as the chest's)."""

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


def tip(tilt, key):
    """Tip the stake over by the pose's angle, away from its side: about the
    axis on the ground across that way."""
    from mathutils import Matrix, Vector
    side, a = key
    if a == 0:
        tilt.matrix_world = Matrix.Identity(4)
        return
    d = Vector((SIDES[side][0], SIDES[side][1], 0.0))
    axis = Vector((0.0, 0.0, 1.0)).cross(d)
    tilt.matrix_world = Matrix.Rotation(math.radians(a), 4, axis)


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

    return emit("DummyIds", ids), emit("DummyNormals", normals)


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
    nearest depth (as the chest's)."""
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
    tilt = build_dummy()
    rig = Rig(sc)
    render_setup(sc, threads)
    mat_ids, mat_normals = materials()
    vl = bpy.context.view_layer
    tmp = os.path.join(cache, f"_render_{os.getpid()}.exr")
    poses = all_poses()
    with open(os.path.join(cache, "parts.json"), "w") as f:
        json.dump(PARTS, f, indent=1)
    cams = {}
    for elev in ELEVATIONS:
        for direction in DIRECTIONS:
            rig.view(elev, direction)
            cams[f"{elev}_{direction}"] = rig.world_to_camera().tolist()
            if views and f"{elev}_{direction}" not in views:
                continue
            for key in poses:
                out = os.path.join(cache, f"{elev}_{direction}_{pose_name(key)}.npz")
                if os.path.exists(out):
                    continue
                tip(tilt, key)
                vl.material_override = mat_ids
                a = render_to_array(tmp)
                vl.material_override = mat_normals
                b = render_to_array(tmp)
                ids, depth, normal = reduce(np.rint(a[:, :, 0]).astype(np.int32), a[:, :, 1],
                                            b[:, :, :3], a[:, :, 3])
                np.savez_compressed(out, ids=ids, depth=depth, normal=normal)
                print(f"[dummy] {elev} {direction} {pose_name(key)}", flush=True)
    with open(os.path.join(cache, "cameras.json"), "w") as f:
        json.dump(cams, f)


# ================================================================== draw (numpy, Pillow)

L = np.array([-0.55, 0.62, 0.56])
L = L / np.linalg.norm(L)                 # the light: upper left, towards the viewer

# OKLab, for snapping colours to the palette
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def oklab(rgb):
    c = np.asarray(rgb, np.float64) / 255
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return np.cbrt(np.maximum(lin, 0) @ _M1.T) @ _M2.T


class Palette:
    """The game's 128 colours: 100 fills and 28 line darks."""

    def __init__(self, path=PALETTE):
        with open(path) as f:
            d = json.load(f)
        self.fills = np.array(d["fills"], np.float64)
        self.lines = np.array(d["lines"], np.float64)
        self.fills_lab = oklab(self.fills)
        self.lines_lab = oklab(self.lines)

    def snap(self, rgb, line=False):
        pal, lab = (self.lines, self.lines_lab) if line else (self.fills, self.fills_lab)
        d = ((oklab(rgb)[..., None, :] - lab) ** 2).sum(-1)
        return pal[d.argmin(-1)]

    def all(self):
        return {tuple(int(v) for v in c) for c in np.concatenate([self.fills, self.lines])}


class Dummy:
    """Everything drawing needs about the dummy's parts, its colours snapped to the palette."""

    def __init__(self, parts, palette):
        self.parts = parts
        n = len(parts) + 1
        self.mat = [""] + [p["mat"] for p in parts]
        self.shiny = np.array([False] + [p["mat"] in SHINY for p in parts])
        mats = sorted(set(self.mat[1:]))
        self.mat_index = np.array([0] + [mats.index(m) + 1 for m in self.mat[1:]])
        self.ramp = np.zeros((n, 5, 3))
        for i in range(1, n):
            ramp = [hexrgb(c) for c in RAMPS[self.mat[i]]]
            self.ramp[i, 0] = palette.snap(ramp[0], line=True)
            self.ramp[i, 1:] = palette.snap(np.array(ramp[1:]))


def shade(dm, ids, normal):
    """Cel-shaded colours (h, w, 3): three bands by how a pixel faces the
    light, a fourth bright one on the shiny materials."""
    d = normal @ L
    band = np.where(d < -0.05, 1, np.where(d < 0.38, 2, np.where(d < 0.82, 3, 4)))
    band = np.where((band == 4) & ~dm.shiny[ids], 3, band)
    return dm.ramp[ids, band]


def line_art(dm, ids, depth, rgb):
    """One-pixel lines on the dummy's own pixels: round its silhouette, where
    it passes in front of something well behind it, and between materials
    (the darker side of the two gets the line - the rope over the sack, the
    paint on it - unless they lie flush, like the target's rings)."""
    h, w = ids.shape
    covered = ids > 0
    line = np.zeros((h, w), bool)
    pad_i = np.pad(ids, 1)
    pad_d = np.pad(depth, 1, constant_values=np.inf)
    mat = dm.mat_index[ids]
    pad_m = np.pad(mat, 1)
    flat = {"paint", "cream", "thread"}
    flush = np.array([False] + [m in flat for m in dm.mat[1:]])
    with np.errstate(invalid="ignore"):
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni = pad_i[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            nd = pad_d[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            nm = pad_m[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            line |= covered & (ni == 0)
            line |= covered & (ni > 0) & (nd - depth > 0.06)
            # a different material in front of or level with this one, this one behind
            line |= covered & (ni > 0) & (nm != mat) & (depth - nd > 0.004) & ~flush[ids] & ~flush[ni]
    return np.where(line[:, :, None], dm.ramp[ids, 0], rgb)


def to_rgba(rgb, alpha):
    a = np.clip(np.round(alpha * 255), 0, 255).astype(np.uint8)
    c = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    c[a == 0] = 0
    return np.dstack([c, a])


def frames_for(dm, data_for, keys):
    out = []
    for key in keys:
        d = data_for(key)
        ids, depth, normal = d["ids"].astype(np.int64), d["depth"], d["normal"]
        rgb = line_art(dm, ids, depth, shade(dm, ids, normal))
        out.append(to_rgba(rgb, (ids > 0).astype(float)))
    return np.stack(out)


# --- writing sheets (as the chest's)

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


def write_sheet(frames, path):
    """Frames (n, RES, RES, 4) to a palette PNG, left to right then top to bottom."""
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
    palette = Palette()
    dm = Dummy(parts, palette)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "profile.json"), "w") as f:
        json.dump({"frameWidth": RES, "frameHeight": RES, "frameWorldSize": FRAME_WORLD,
                   "pivotHeight": PIVOT_Z, "fps": FPS, "pixelArt": True}, f)
    states = state_poses()
    shots = {}
    allowed = palette.all()
    for elev in ELEVATIONS:
        for direction in DIRECTIONS:
            view = f"{elev}_{direction}"
            if views and view not in views:
                continue
            cache_data = {}

            def data_for(key, view=view, cache_data=cache_data):
                if key not in cache_data:
                    cache_data[key] = dict(np.load(os.path.join(cache, f"{view}_{pose_name(key)}.npz")))
                return cache_data[key]

            for state, keys in states.items():
                frames = frames_for(dm, data_for, keys)
                used = {tuple(int(v) for v in c) for c in frames[frames[:, :, :, 3] > 0][:, :3]}
                assert used <= allowed, f"{state} {view}: colours outside the palette: {used - allowed}"
                write_sheet(frames, os.path.join(out_dir, "dummy", f"{state}_{view}.png"))
                shots[(view, state)] = frames
            print(f"[dummy] drew {view}", flush=True)
    if preview:
        contact_sheet(shots, preview)


def contact_sheet(shots, path, scale=2):
    """Every view, standing and knocked over, over a ground grey, for the README."""
    from PIL import Image
    views = sorted({v for v, _ in shots}, key=lambda v: (list(ELEVATIONS).index(v.split("_")[0]),
                                                        list(DIRECTIONS).index(v.split("_")[1])))
    rows = []
    for state, f in (("idle", 0), ("hit_front", 2), ("down_front", 0)):
        for elev in ELEVATIONS:
            row = [v for v in views if v.startswith(elev + "_")]
            if not row:
                continue
            tiles = []
            for v in row:
                img = shots[(v, state)][min(f, len(shots[(v, state)]) - 1)].astype(np.float64)
                a = img[:, :, 3:4] / 255
                tiles.append(img[:, :, :3] * a + np.array([150, 156, 168]) * (1 - a))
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
    views = opts.get("views")
    if argv[0] == "passes":
        passes(args[0], int(opts.get("threads", 0)), views.split(",") if views else None)
    else:
        draw(args[0], args[1], opts.get("preview"), views.split(",") if views else None)
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(argv))
