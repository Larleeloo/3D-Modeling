"""
The machinery every creature of Larson's Game is drawn with: a creature is a
handful of rigid parts (ellipsoids, tubes, flat plates) hung on a small
skeleton, posed frame by frame by its own code, rendered in Blender from the
game's 24 views (8 directions x 3 heights, the character's camera) and drawn
as pixel art in the game's 128 colours - the object-sprite contract the
chest and the dummies use (Larsons-Game assets/sprites/README.md, "Objects").

A creature module (critters.py, ...) defines classes of `Creature`:

    name            its folder: assets/sprites/objects/<name>/
    res, world      the frame's pixels and the metres it spans (1.875 cm a
                    pixel, the character's scale, unless it says otherwise)
    pivot           how far above the ground the camera aims
    fps             the profile's frame rate
    states          {state: frames}: the sheets it has
    ramps           {material: [line, shadow, mid, light, glint]} hex colours
    shiny           materials that get the glint band
    light           where the light comes from, in the normals' camera space
                    (x right, y up, z into the picture); None: the dummy's AD.L
    alpha           {material: opacity} for see-through parts (wings)
    build(sk)       adds its joints to the Skeleton and returns its parts:
                    [Part(name, material, joint, verts, faces)], each mesh in
                    its joint's own frame
    pose(state, f)  {joint: (rx, ry, rz) degrees, or ((rx, ry, rz), (dx, dy, dz)),
                    or ((rx, ry, rz), (dx, dy, dz), (sx, sy, sz))} for frame f

The creature faces -y (its front towards the camera of the "s" view), +z up,
standing on z = 0 - a flier with its lowest point there; the game moves it.

Two steps, as for the chest, so the look can change without rendering again:

    passes   (needs Blender)  for every view and every frame of every state,
                              which part each pixel shows, its normal and its
                              depth, into a cache
    draw     (numpy, Pillow)  cel-shaded pixel art with a dark outline, the
                              colours snapped to the palette, into sheets

    /opt/bpy52/bin/python creatures/critters.py passes CACHE [only=frog] [views=side_s] [states=lie]
    /opt/bpy52/bin/python creatures/critters.py draw CACHE \\
        /path/to/Larsons-Game/assets/sprites/objects [preview=creatures/previews]
"""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "items", "attack_dummy"))
import attack_dummy_sprites as AD          # noqa: E402  (its palette, its render settings)

ELEVATIONS = {"side": 0.0, "middle": 45.0, "top": 90.0}
DIRECTIONS = {"s": 0, "se": 45, "e": 90, "ne": 135, "n": 180, "nw": -135, "w": -90, "sw": -45}
PIXEL = 2.4 / 128            # metres a pixel: the character's


# ================================================================== geometry (numpy)

def ellipsoid(c, r, seg=12, rings=8):
    """A closed ellipsoid round c with radii r (x, y, z)."""
    c, r = np.asarray(c, float), np.asarray(r, float)
    verts = [c + r * [0, 0, -1]]
    for i in range(1, rings):
        th = math.pi * i / rings - math.pi / 2
        for j in range(seg):
            ph = 2 * math.pi * j / seg
            verts.append(c + r * [math.cos(th) * math.cos(ph), math.cos(th) * math.sin(ph), math.sin(th)])
    verts.append(c + r * [0, 0, 1])
    faces = []
    for j in range(seg):
        faces.append((0, 1 + (j + 1) % seg, 1 + j))
    for i in range(rings - 2):
        a, b = 1 + i * seg, 1 + (i + 1) * seg
        for j in range(seg):
            k = (j + 1) % seg
            faces.append((a + j, a + k, b + k, b + j))
    top = len(verts) - 1
    a = 1 + (rings - 2) * seg
    for j in range(seg):
        faces.append((a + j, a + (j + 1) % seg, top))
    return np.array(verts), faces


def tube(points, radii, seg=8, cap=True):
    """A tube along a polyline, its radius per point (or one radius)."""
    P = np.asarray(points, float)
    R = np.broadcast_to(np.asarray(radii, float), (len(P),))
    verts, faces = [], []
    up = np.array([0.0, 0.0, 1.0])
    for i, p in enumerate(P):
        t = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        t = t / max(np.linalg.norm(t), 1e-9)
        ref = up if abs(t @ up) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(t, ref)
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        for j in range(seg):
            a = 2 * math.pi * j / seg
            verts.append(p + R[i] * (math.cos(a) * u + math.sin(a) * v))
    for i in range(len(P) - 1):
        for j in range(seg):
            k = (j + 1) % seg
            faces.append((i * seg + j, i * seg + k, (i + 1) * seg + k, (i + 1) * seg + j))
    if cap:
        for end, i in ((0, 0), (1, len(P) - 1)):
            verts.append(P[i])
            c = len(verts) - 1
            for j in range(seg):
                k = (j + 1) % seg
                faces.append((c, i * seg + k, i * seg + j) if end == 0 else (c, i * seg + j, i * seg + k))
    return np.array(verts), faces


def plate(outline, thickness=0.002):
    """A thin flat plate (a wing, a leaf) from a closed outline in the xy
    plane, as a slab `thickness` thick."""
    O = np.asarray(outline, float)
    n = len(O)
    c = O.mean(axis=0)
    verts = [np.array([x, y, thickness / 2]) for x, y in O] + [np.array([x, y, -thickness / 2]) for x, y in O]
    verts += [np.array([c[0], c[1], thickness / 2]), np.array([c[0], c[1], -thickness / 2])]
    top, bot = 2 * n, 2 * n + 1
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append((top, i, j))
        faces.append((bot, n + j, n + i))
        faces.append((i, n + i, n + j, j))
    return np.array(verts), faces


def ellipse(cx, cy, rx, ry, n=14, bulge=0.0):
    """An outline: an ellipse, pushed out on its +y side by `bulge` (a wing's leading edge)."""
    out = []
    for k in range(n):
        a = 2 * math.pi * k / n
        y = math.sin(a)
        out.append((cx + rx * math.cos(a), cy + ry * y * (1 + bulge * (y > 0))))
    return out


def merge(*meshes):
    """Several (verts, faces) as one."""
    verts, faces = [], []
    for v, f in meshes:
        base = sum(len(x) for x in verts)
        verts.append(np.asarray(v, float))
        faces += [tuple(i + base for i in fc) for fc in f]
    return np.concatenate(verts), faces


# ================================================================== the skeleton

def rot(rx, ry, rz):
    """A rotation (degrees, applied x then y then z), 3 x 3."""
    a, b, c = (math.radians(v) for v in (rx, ry, rz))
    X = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Z @ Y @ X


class Skeleton:
    """Joints, each at an offset from its parent's origin (in the parent's
    frame at rest); a pose turns each about its own origin."""

    def __init__(self):
        self.joints = {}            # name -> (parent, offset)

    def add(self, name, parent, offset):
        self.joints[name] = (parent, np.asarray(offset, float))
        return name

    def solve(self, pose):
        out = {}

        def world(name):
            if name in out:
                return out[name]
            parent, off = self.joints[name]
            p = pose.get(name, (0, 0, 0))
            if isinstance(p, np.ndarray) and p.shape == (4, 4):       # placed outright, in the world
                out[name] = p
                return p
            M = np.eye(4) if parent is None else world(parent).copy()
            if len(p) == 3 and not isinstance(p[0], (tuple, list)):
                p = (p,)
            angles = p[0]
            move = p[1] if len(p) > 1 else (0, 0, 0)
            scale = p[2] if len(p) > 2 else (1, 1, 1)
            L = np.eye(4)
            L[:3, :3] = rot(*angles) @ np.diag(scale)
            L[:3, 3] = off + np.asarray(move, float)
            out[name] = M @ L
            return out[name]

        for n in self.joints:
            world(n)
        return out


class Part:
    def __init__(self, name, mat, joint, mesh):
        self.name, self.mat, self.joint = name, mat, joint
        self.verts, self.faces = mesh


class Creature:
    name = "creature"
    res = 32
    world = None                 # metres across the frame (res * PIXEL unless set)
    pivot = 0.1
    fps = 12
    states = {}
    ramps = {}
    shiny = set()
    alpha = {}
    super = 4                    # rendered at res * super and reduced
    cover = 0.3                  # a pixel is covered when this much of its block is
    inner_lines = False          # lines between materials, inside the silhouette
    no_line = set()              # materials never outlined (thin legs a pixel wide)
    scale = 1.0                  # the whole creature, larger or smaller than modelled
    light = None                 # (x, y, z) towards the light, camera space; None: the dummy's AD.L
    # the materials of its coat, plumage or skin: the colours the game tints (a herd of bays and greys)
    tint_mats = ("coat", "body", "fur", "wool", "skin", "wing", "yellow")
    smooth_parts = ("neck",)     # part-name prefixes drawn as one smooth surface (no lines between them)

    def waterline(self):
        """How far above its feet the water's surface lies on it swimming (metres, as drawn), or None."""
        return None

    def frame_world(self):
        return self.world if self.world else self.res * PIXEL

    def build(self, sk):
        raise NotImplementedError

    def pose(self, state, f):
        return {}


# ================================================================== passes (Blender)

class Rig:
    """The character's sprite camera, framed for the creature."""

    def __init__(self, sc, creature):
        import bpy
        self.c = creature
        self.root = bpy.data.objects.new("SpriteRig", None)
        sc.collection.objects.link(self.root)
        cd = bpy.data.cameras.new("SpriteCam")
        cd.type = 'ORTHO'
        cd.ortho_scale = creature.frame_world()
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
        a = -math.radians(DIRECTIONS[direction])
        self.root.matrix_world = (Matrix.Translation((0.0, 0.0, self.c.pivot)) @
                                  Matrix.Rotation(a, 4, 'Z') @ Matrix.Rotation(-e, 4, 'X'))


def reduce(ids, depth, normal, alpha, sup, cover):
    """sup x sup blocks to one pixel: covered when `cover` of the block is,
    the part most of it shows (the nearer on a tie), its mean normal and its
    nearest depth."""
    h, w = ids.shape
    n = sup * sup

    def blk(a):
        return a.reshape(h // sup, sup, w // sup, sup, *a.shape[2:]).swapaxes(1, 2) \
            .reshape(h // sup, w // sup, n, *a.shape[2:])

    I, Dp, N, A = blk(ids), blk(depth), blk(normal), blk(alpha)
    cov = A > 0.5
    I = np.where(cov, I, 0)
    out_id = np.zeros((h // sup, w // sup), np.int64)
    out_d = np.full(out_id.shape, np.inf)
    count = np.zeros(out_id.shape, np.int64)
    for k in range(n):
        cand = I[:, :, k]
        votes = (I == cand[:, :, None]).sum(axis=2)
        dk = np.where(cov[:, :, k], Dp[:, :, k], np.inf)
        better = (cand > 0) & ((votes > count) | ((votes == count) & (dk < out_d)))
        out_id = np.where(better, cand, out_id)
        count = np.where(better, votes, count)
        out_d = np.where(better, dk, out_d)
    keep = (cov.sum(axis=2) >= max(1, round(cover * n))) & (out_id > 0)
    out_n = np.zeros(out_id.shape + (3,))
    for k in range(n):
        same = (I[:, :, k] == out_id) & keep
        out_n += np.where(same[:, :, None], N[:, :, k], 0)
        out_d = np.where(same, np.minimum(out_d, Dp[:, :, k]), out_d)
    ln = np.linalg.norm(out_n, axis=2, keepdims=True)
    out_n = np.where(ln > 1e-6, out_n / np.maximum(ln, 1e-6), 0)
    return (np.where(keep, out_id, 0).astype(np.uint16), np.where(keep, out_d, np.inf).astype(np.float32),
            out_n.astype(np.float32))


def _matrix(M):
    from mathutils import Matrix
    return Matrix([list(r) for r in M])


def passes(creature, cache, threads=0, views=None, states=None):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sk = Skeleton()
    parts = creature.build(sk)
    objs = []
    for i, p in enumerate(parts, start=1):
        me = bpy.data.meshes.new(p.name)
        me.from_pydata([tuple(map(float, v)) for v in p.verts], [], [tuple(f) for f in p.faces])
        me.update()
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(me)
        bm.free()
        for poly in me.polygons:
            poly.use_smooth = True
        ob = bpy.data.objects.new(p.name, me)
        ob.pass_index = i
        sc.collection.objects.link(ob)
        objs.append(ob)
    rig = Rig(sc, creature)
    AD.render_setup(sc, threads)
    sc.render.resolution_x = sc.render.resolution_y = creature.res * creature.super
    mat_ids, mat_normals = AD.materials()
    vl = bpy.context.view_layer
    out_dir = os.path.join(cache, creature.name)
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, f"_render_{os.getpid()}.exr")
    stamp = {"res": creature.res, "world": creature.frame_world(), "pivot": creature.pivot,
             "states": creature.states, "parts": [[p.name, p.mat] for p in parts],
             "scale": creature.scale, "version": getattr(creature, "version", 1)}
    meta_path = os.path.join(out_dir, "parts.json")
    if os.path.exists(meta_path):
        with open(meta_path) as fh:
            if json.load(fh).get("stamp") != json.loads(json.dumps(stamp)):
                for f in os.listdir(out_dir):
                    if f.endswith(".npz"):
                        os.remove(os.path.join(out_dir, f))
    with open(meta_path, "w") as fh:
        json.dump({"stamp": stamp, "parts": [{"name": p.name, "mat": p.mat} for p in parts]}, fh, indent=1)
    for elev in ELEVATIONS:
        for direction in DIRECTIONS:
            view = f"{elev}_{direction}"
            if views and view not in views:
                continue
            rig.view(elev, direction)
            n = 0
            for state, frames in creature.states.items():
                if states and state not in states:
                    continue
                for f in range(frames):
                    out = os.path.join(out_dir, f"{view}_{state}_{f:02d}.npz")
                    if os.path.exists(out):
                        continue
                    W = sk.solve(creature.pose(state, f))
                    S = np.diag([creature.scale, creature.scale, creature.scale, 1.0])
                    for p, ob in zip(parts, objs):
                        ob.matrix_world = _matrix(S @ W[p.joint])
                    vl.material_override = mat_ids
                    a = AD.render_to_array(tmp)
                    vl.material_override = mat_normals
                    b = AD.render_to_array(tmp)
                    ids, depth, normal = reduce(np.rint(a[:, :, 0]).astype(np.int64), a[:, :, 1], b[:, :, :3],
                                                a[:, :, 3], creature.super, creature.cover)
                    np.savez_compressed(out, ids=ids, depth=depth, normal=normal)
                    n += 1
            print(f"[{creature.name}] {view}: {n} frames", flush=True)


# ================================================================== draw (numpy, Pillow)

class Look:
    """Each part's colours, snapped to the palette."""

    def __init__(self, creature, parts, palette):
        n = len(parts) + 1
        self.mat = [""] + [p["mat"] for p in parts]
        self.shiny = np.array([False] + [m in creature.shiny for m in self.mat[1:]])
        self.alpha = np.array([1.0] + [creature.alpha.get(m, 1.0) for m in self.mat[1:]])
        self.lined = np.array([False] + [m not in creature.no_line for m in self.mat[1:]])
        mats = sorted(set(self.mat[1:]))
        self.mat_index = np.array([0] + [mats.index(m) + 1 for m in self.mat[1:]])
        # parts that make one smooth surface (a neck of segments), never lined where they meet
        smooth = tuple(getattr(creature, "smooth_parts", ()))
        self.group = np.array([0] + [next((k + 1 for k, pre in enumerate(smooth) if p["name"].startswith(pre)), 0)
                                     for p in parts])
        self.ramp = np.zeros((n, 5, 3))
        light = AD.L if creature.light is None else np.asarray(creature.light, float)
        self.light = light / np.linalg.norm(light)
        for i in range(1, n):
            ramp = [AD.hexrgb(c) for c in creature.ramps[self.mat[i]]]
            self.ramp[i, 0] = palette.snap(ramp[0], line=True)
            self.ramp[i, 1:] = palette.snap(np.array(ramp[1:]))


def shade(look, ids, normal):
    d = normal @ look.light
    band = np.where(d < -0.05, 1, np.where(d < 0.38, 2, np.where(d < 0.82, 3, 4)))
    band = np.where((band == 4) & ~look.shiny[ids], 3, band)
    return look.ramp[ids, band]


def line_art(creature, look, ids, depth, rgb):
    """One-pixel lines round the silhouette (in the part's line dark), where
    a part passes well in front of another, and - for creatures that ask -
    between materials."""
    h, w = ids.shape
    covered = ids > 0
    line = np.zeros((h, w), bool)
    pad_i = np.pad(ids, 1)
    pad_d = np.pad(depth, 1, constant_values=np.inf)
    mat = look.mat_index[ids]
    pad_m = np.pad(mat, 1)
    grp = look.group[ids]
    pad_g = np.pad(grp, 1)
    solid = (look.alpha[ids] >= 0.99) & look.lined[ids]
    with np.errstate(invalid="ignore"):
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni = pad_i[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            nd = pad_d[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            nm = pad_m[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            ng = pad_g[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            joined = (grp > 0) & (ng == grp)
            line |= covered & (ni == 0) & solid
            line |= covered & (ni > 0) & (nd - depth > 0.05) & solid & (look.alpha[ni] >= 0.99) & ~joined
            if creature.inner_lines:
                line |= covered & (ni > 0) & (nm != mat) & (depth - nd > 0.004) & solid
    return np.where(line[:, :, None], look.ramp[ids, 0], rgb)


def frames_for(creature, look, load, state):
    out = []
    for f in range(creature.states[state]):
        d = load(state, f)
        ids, depth, normal = d["ids"].astype(np.int64), d["depth"], d["normal"]
        rgb = line_art(creature, look, ids, depth, shade(look, ids, normal))
        a = np.where(ids > 0, look.alpha[ids], 0.0)
        out.append(AD.to_rgba(rgb, a))
    return np.stack(out)


def grid(n, res):
    best = None
    for cols in range(1, n + 1):
        rows = math.ceil(n / cols)
        score = (cols * rows - n, abs(cols - rows * 1.4))
        if best is None or score < best[0]:
            best = (score, cols)
    return best[1]


def write_sheet(frames, path):
    """Frames (n, h, w, 4) to a palette PNG, left to right then top to bottom."""
    from PIL import Image
    n, h, w = frames.shape[:3]
    cols = grid(n, w)
    rows = math.ceil(n / cols)
    sheet = np.zeros((rows * h, cols * w, 4), np.uint8)
    for i, fr in enumerate(frames):
        fr = fr.copy()
        if fr[:, :, 3].max() == 0:
            fr[h - 1, w // 2] = (0, 0, 0, 1)
        r, c = divmod(i, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = fr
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


def draw(creature, cache, out_root, preview=None, views=None, states=None):
    src = os.path.join(cache, creature.name)
    with open(os.path.join(src, "parts.json")) as fh:
        parts = json.load(fh)["parts"]
    palette = AD.Palette()
    look = Look(creature, parts, palette)
    out_dir = os.path.join(out_root, creature.name)
    os.makedirs(out_dir, exist_ok=True)
    profile = {"frameWidth": creature.res, "frameHeight": creature.res,
               "frameWorldSize": round(creature.frame_world(), 4), "pivotHeight": creature.pivot,
               "fps": creature.fps, "pixelArt": True}
    # the colours of its coat (its main materials), which the game tints to give a herd its colours
    tint = []
    for i, m in enumerate(look.mat):
        if i and m in creature.tint_mats:
            for c in look.ramp[i]:
                h = "#%02x%02x%02x" % tuple(int(round(v)) for v in c)
                if h not in tint:
                    tint.append(h)
    if tint:
        profile["tint"] = tint
    w = creature.waterline()
    if w is not None:
        profile["waterline"] = round(float(w), 3)
    with open(os.path.join(out_dir, "profile.json"), "w") as fh:
        json.dump(profile, fh)
    allowed = palette.all()
    shots = {}
    for elev in ELEVATIONS:
        for direction in DIRECTIONS:
            view = f"{elev}_{direction}"
            if views and view not in views:
                continue

            def load(state, f, view=view):
                return np.load(os.path.join(src, f"{view}_{state}_{f:02d}.npz"))

            for state in creature.states:
                if states and state not in states:
                    continue
                frames = frames_for(creature, look, load, state)
                used = {tuple(int(v) for v in c) for c in frames[frames[:, :, :, 3] > 0][:, :3]}
                assert used <= allowed, f"{creature.name} {state} {view}: off-palette {used - allowed}"
                write_sheet(frames, os.path.join(out_dir, "body", f"{state}_{view}.png"))
                shots[(view, state)] = frames
    print(f"[{creature.name}] drew {out_dir}", flush=True)
    if preview and not states:
        os.makedirs(preview, exist_ok=True)
        contact_sheet(creature, shots, os.path.join(preview, f"{creature.name}.png"))
    return shots


def contact_sheet(creature, shots, path, scale=4, background=(92, 120, 64)):
    """Each state's first frames from the middle height in every direction,
    and the side and top views of the first state, over grass green."""
    from PIL import Image
    rows = []
    first = next(iter(creature.states))
    for state in creature.states:
        row = [shots[(f"middle_{d}", state)][min(len(shots[(f"middle_{d}", state)]) - 1,
                                                 creature.states[state] // 2)] for d in DIRECTIONS
               if (f"middle_{d}", state) in shots]
        if row:
            rows.append(row)
    for elev in ("side", "top"):
        row = [shots[(f"{elev}_{d}", first)][0] for d in DIRECTIONS if (f"{elev}_{d}", first) in shots]
        if row:
            rows.append(row)
    if not rows:
        return
    tiles = []
    for row in rows:
        t = []
        for img in row:
            img = img.astype(np.float64)
            a = img[:, :, 3:4] / 255
            t.append(img[:, :, :3] * a + np.array(background) * (1 - a))
        tiles.append(np.concatenate(t, axis=1))
    width = max(r.shape[1] for r in tiles)
    tiles = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=80) for r in tiles]
    sheet = np.concatenate(tiles, axis=0).astype(np.uint8)
    Image.fromarray(sheet).resize((sheet.shape[1] * scale, sheet.shape[0] * scale), Image.NEAREST).save(path)


# ================================================================== command line

def main(argv, creatures, doc):
    if len(argv) < 2 or argv[0] not in ("passes", "draw"):
        print(doc)
        return 2
    kw = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    pos = [a for a in argv[1:] if "=" not in a]
    only = kw["only"].split(",") if "only" in kw else None
    views = kw["views"].split(",") if "views" in kw else None
    states = kw["states"].split(",") if "states" in kw else None
    for c in creatures:
        if only and c.name not in only:
            continue
        if states and not any(st in c.states for st in states):
            continue
        if argv[0] == "passes":
            passes(c, pos[0], int(kw.get("threads", 0)), views, states)
        else:
            draw(c, pos[0], pos[1], kw.get("preview"), views, states)
    return 0
