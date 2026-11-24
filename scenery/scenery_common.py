"""
What the scenery scripts share: the game's 128-colour palette, the camera the
cross sprites are rendered from, the data passes Blender renders and how they
are reduced to pixels, and writing the sheets.

The scenery of Larson's Game - the trees, the grass tufts, the rocks - is
drawn the way Minecraft draws its flowers and ferns: one picture, stood up
twice in the world as two cards crossing at right angles. So each is rendered
from one view only, from the side, and the same frames go on both cards.

    the camera     orthographic, level, looking along +y (north) at the
                   model; the frame `world` metres across and up, the ground
                   (z = 0) on its bottom edge, x = 0 down its middle
    the light      the character's: from the upper left of the picture,
                   towards the viewer (camera space (-0.55, 0.62, 0.56))
    the passes     data, not pictures, rendered at RES * SUPER and reduced by
                   the majority of each SUPER x SUPER block (as the chest's):
                     ids    which part each pixel shows (a mesh attribute
                            "part", 1.. ; 0 is nothing), its depth and a
                            texture value (attribute "tex", 0..1)
                     normal the shading normal (attribute "snormal", world
                            space - a leaf clump's own round normal, say,
                            rather than each leaf's)
                     ao     ambient occlusion (Cycles, `ao_samples` samples)
    the palette    generic_feminine_model/pixel_palette.json - 100 fills and
                   28 line darks, the colours every sprite of the game is
                   drawn in; every opaque pixel written is one of them
    the sheets     palette PNGs, the frames left to right then top to bottom
                   in a near-square grid, alpha 0 or 255 only

Blender's Python module runs the passes (`pip install bpy`, then plain
`python`); drawing needs only numpy and Pillow.
"""

import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PALETTE_JSON = os.path.join(HERE, "..", "generic_feminine_model", "pixel_palette.json")

# camera space: x right, y up, z towards the viewer (as the character's pixel art)
LIGHT = np.array([-0.55, 0.62, 0.56])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


# ================================================================== palette

def srgb_to_linear(c):
    c = np.asarray(c, np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(rgb):
    """sRGB8 colours (..., 3) to OKLab (..., 3)."""
    lin = srgb_to_linear(rgb)
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                   [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    return np.cbrt(lin @ m1.T) @ m2.T


class Palette:
    """The game's 128 colours: `fills` (100) then `lines` (28), sRGB8."""

    def __init__(self, path=PALETTE_JSON):
        with open(path) as fh:
            j = json.load(fh)
        self.fills = np.array(j["fills"], np.uint8)
        self.lines = np.array(j["lines"], np.uint8)
        self.colours = np.concatenate([self.fills, self.lines])
        self.lab = oklab(self.colours)
        self.families = j.get("families", {})
        self._set = {tuple(int(v) for v in c) for c in self.colours}

    def __contains__(self, rgb):
        return tuple(int(v) for v in rgb) in self._set

    def snap(self, rgb, lines=None):
        """The nearest palette colour (in OKLab) to each of `rgb` (..., 3):
        among all 128, or only the fills (lines=False) or the line darks
        (lines=True)."""
        rgb = np.asarray(rgb, np.float64)
        shape = rgb.shape
        pool = self.colours if lines is None else (self.lines if lines else self.fills)
        lab = self.lab if lines is None else oklab(pool)
        flat = oklab(rgb.reshape(-1, 3))
        out = np.empty((flat.shape[0], 3), np.uint8)
        for s in range(0, flat.shape[0], 65536):
            d = ((flat[s:s + 65536, None, :] - lab[None, :, :]) ** 2).sum(-1)
            out[s:s + 65536] = pool[np.argmin(d, axis=1)]
        return out.reshape(shape)

    def ramp(self, hexes):
        """Hex colours to an (n, 3) float array, each snapped into the palette
        (they should be palette colours already - this keeps them so)."""
        return self.snap(np.array([hexrgb(h) for h in hexes])).astype(np.float64)

    def check(self, rgba):
        """Raise if any opaque pixel of `rgba` (..., 4) is not a palette colour
        or any alpha is neither 0 nor 255."""
        a = rgba[..., 3]
        if not np.isin(a, (0, 255)).all():
            raise ValueError("partly transparent pixels")
        cols = np.unique(rgba[a == 255][:, :3], axis=0)
        bad = [tuple(c) for c in cols if tuple(int(v) for v in c) not in self._set]
        if bad:
            raise ValueError(f"{len(bad)} colours not in the palette, e.g. {bad[:4]}")


def hexrgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


# ================================================================== passes (Blender)

class SideCamera:
    """Orthographic, level, looking along +y; the frame `world` metres
    across (and `height` up: `world` unless given, for a frame taller than
    it is wide - render_setup's res_y to match), the ground on its bottom
    edge."""

    def __init__(self, sc, world, height=None):
        import bpy
        self.world = world
        height = world if height is None else height
        cd = bpy.data.cameras.new("SceneryCam")
        cd.type = 'ORTHO'
        cd.ortho_scale = max(world, height)       # (Blender fits it to the longer side)
        cd.clip_start = 0.01
        cd.clip_end = 60.0
        self.cam = bpy.data.objects.new("SceneryCam", cd)
        sc.collection.objects.link(self.cam)
        self.cam.location = (0.0, -25.0, height / 2)
        self.cam.rotation_euler = (math.radians(90), 0.0, 0.0)
        sc.camera = self.cam


def world_to_camera_normals(n):
    """World-space normals (..., 3) to the side camera's space: x right,
    y up, z towards the viewer (who looks along +y)."""
    n = np.asarray(n, np.float64)
    return np.stack([n[..., 0], n[..., 2], -n[..., 1]], axis=-1)


def pixel_of(P, world, res):
    """World points (n, 3) to (x, y) pixel coordinates (y down) and depth
    (distance in front of the camera plane, along +y) in a `res` frame."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    x = (P[:, 0] / world + 0.5) * res
    y = (1.0 - P[:, 2] / world) * res
    return x, y, P[:, 1] + 25.0


def clear_scene():
    import bpy
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for me in list(bpy.data.meshes):
        bpy.data.meshes.remove(me)


def mesh_object(name, verts, faces, part=None, tex=None, snormal=None, smooth=True, recalc=True):
    """A mesh object from numpy arrays: verts (n, 3), faces (m, k) of one
    size k (3 or 4), with the attributes the passes read: "part" (the part
    index, 1.. - per face, given per face (m) or per vertex (n: each face
    takes its first vertex's), never blended across a face), "tex" (per
    vertex, 0..1) and "snormal" (per vertex, the world-space shading
    normal). Missing ones: part 1, tex 0.5, snormal the mesh's own normals -
    with recalc, after its faces are turned to face outwards (closed meshes;
    leave it off for cards whose winding is meant)."""
    import bpy
    import bmesh
    verts = np.asarray(verts, np.float32).reshape(-1, 3)
    faces = np.asarray(faces, np.int32)
    k = faces.shape[1]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, k, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(faces), k, np.int32))
    me.update(calc_edges=True)
    if recalc:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        me.update()
    me.polygons.foreach_set("use_smooth", np.full(len(me.polygons), smooth))
    nv, nf = len(me.vertices), len(me.polygons)
    if part is None:
        part = np.ones(nf)
    part = np.asarray(part, np.float32).reshape(-1)
    if len(part) != nf:
        if len(part) != nv:
            raise ValueError(f"{name}: {len(part)} part values for {nv} vertices and {nf} faces")
        part = part[faces[:, 0]]
    if snormal is None:
        snormal = np.empty(nv * 3, np.float32)
        me.vertices.foreach_get("normal", snormal)
    for nm, val, typ, dom, width in (("part", part, 'FLOAT', 'FACE', 1),
                                     ("tex", tex if tex is not None else np.full(nv, 0.5), 'FLOAT', 'POINT', 1),
                                     ("snormal", snormal, 'FLOAT_VECTOR', 'POINT', 3)):
        a = me.attributes.new(nm, typ, dom)
        n = nf if dom == 'FACE' else nv
        a.data.foreach_set("value" if width == 1 else "vector",
                           np.asarray(val, np.float32).reshape(-1)[:n * width])
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def set_positions(ob, verts):
    """Move a mesh object's vertices (an animation frame)."""
    me = ob.data
    me.vertices.foreach_set("co", np.asarray(verts, np.float32).ravel())
    me.update()


def pass_materials(ao_distance=0.5):
    """The three override materials: ids (part, depth, tex), the shading
    normal, and ambient occlusion."""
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

    def attr(nt, name):
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_type = 'GEOMETRY'
        a.attribute_name = name
        return a

    def ids(nt):
        cam = nt.nodes.new("ShaderNodeCameraData")
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(attr(nt, "part").outputs["Fac"], comb.inputs[0])
        nt.links.new(cam.outputs["View Z Depth"], comb.inputs[1])
        nt.links.new(attr(nt, "tex").outputs["Fac"], comb.inputs[2])
        return comb.outputs[0]

    def normals(nt):
        return attr(nt, "snormal").outputs["Vector"]

    def ao(nt):
        node = nt.nodes.new("ShaderNodeAmbientOcclusion")
        node.samples = 16
        node.inputs["Distance"].default_value = ao_distance
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        for i in range(3):
            nt.links.new(node.outputs["AO"], comb.inputs[i])
        return comb.outputs[0]

    return emit("SceneryIds", ids), emit("SceneryNormals", normals), emit("SceneryAO", ao)


def render_setup(sc, res, threads=0, res_y=None):
    r = sc.render
    r.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 1
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 0
    sc.cycles.filter_width = 0.01          # every sample through the pixel's centre
    sc.cycles.pixel_filter_type = 'BOX'
    if threads:
        r.threads_mode = 'FIXED'
        r.threads = threads
    r.resolution_x = res
    r.resolution_y = res if res_y is None else res_y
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


def render_passes(tmp, mats, ao=True, ao_samples=32):
    """Render the scene through the three override materials: a dict of
    full-resolution arrays - part (int), depth, tex, normal (camera space),
    ao, alpha."""
    import bpy
    sc = bpy.context.scene
    vl = bpy.context.view_layer
    mat_ids, mat_normals, mat_ao = mats
    vl.material_override = mat_ids
    a = render_to_array(tmp)
    vl.material_override = mat_normals
    b = render_to_array(tmp)
    out = dict(part=np.rint(a[:, :, 0]).astype(np.int32), depth=a[:, :, 1], tex=a[:, :, 2],
               normal=world_to_camera_normals(b[:, :, :3]), alpha=a[:, :, 3])
    if ao:
        vl.material_override = mat_ao
        sc.cycles.samples = ao_samples
        c = render_to_array(tmp)
        sc.cycles.samples = 1
        out["ao"] = c[:, :, 0]
    vl.material_override = None
    return out


def reduce(p, sup, cover=0.5):
    """Full-resolution passes (render_passes) to pixels, sup x sup blocks
    each: covered when at least `cover` of the block is, the part most of it
    shows (the nearer on a tie), and that part's mean normal, tex and ao and
    nearest depth. Returns a dict: part (uint16, 0 = empty), depth (inf
    where empty), tex, normal, ao."""
    ids, depth, alpha = p["part"], p["depth"], p["alpha"]
    h, w = ids.shape
    n = sup * sup

    def blk(a):
        return a.reshape(h // sup, sup, w // sup, sup, *a.shape[2:]).swapaxes(1, 2) \
            .reshape(h // sup, w // sup, n, *a.shape[2:])

    I, Dp, A = blk(ids), blk(depth), blk(alpha)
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
    keep = (cov.sum(axis=2) >= cover * n) & (out_id > 0)
    same = (I == out_id[:, :, None]) & keep[:, :, None]
    cnt = np.maximum(same.sum(axis=2), 1)
    res = dict(part=np.where(keep, out_id, 0).astype(np.uint16))
    res["depth"] = np.where(keep, np.where(same, Dp, np.inf).min(axis=2), np.inf).astype(np.float32)
    for key in ("tex", "ao"):
        if key in p:
            res[key] = (np.where(same, blk(p[key]), 0).sum(axis=2) / cnt).astype(np.float32)
    N = np.where(same[..., None], blk(p["normal"]), 0).sum(axis=2)
    ln = np.linalg.norm(N, axis=2, keepdims=True)
    res["normal"] = np.where(ln > 1e-6, N / np.maximum(ln, 1e-6), 0).astype(np.float32)
    return res


# ================================================================== drawing helpers

def neighbours(a, fill):
    """The four neighbours of every pixel of `a` (h, w, ...): up, down, left,
    right, `fill` beyond the edge."""
    pad = np.pad(a, [(1, 1), (1, 1)] + [(0, 0)] * (a.ndim - 2), constant_values=fill)
    h, w = a.shape[:2]
    return [pad[0:h, 1:w + 1], pad[2:h + 2, 1:w + 1], pad[1:h + 1, 0:w], pad[1:h + 1, 2:w + 2]]


def silhouette(covered):
    """Covered pixels with an empty pixel beside them (4-neighbourhood)."""
    out = np.zeros_like(covered)
    for nb in neighbours(covered, False):
        out |= covered & ~nb
    return out


def depth_edges(part, depth, step):
    """Covered pixels with a covered neighbour at least `step` metres
    farther away: where this pixel passes in front of something."""
    out = np.zeros(part.shape, bool)
    with np.errstate(invalid="ignore"):
        for nb_p, nb_d in zip(neighbours(part, 0), neighbours(depth, np.inf)):
            out |= (part > 0) & (nb_p > 0) & (nb_d - depth > step)
    return out


def remove_lone_pixels(rgb, covered, passes=1):
    """Pixels whose colour none of their four neighbours share take the
    commonest colour among those neighbours - the specks a reduction
    leaves (pixel-art clean-up)."""
    rgb = rgb.copy()
    h, w = covered.shape
    for _ in range(passes):
        key = (rgb[..., 0].astype(np.int64) << 16) | (rgb[..., 1].astype(np.int64) << 8) | rgb[..., 2].astype(np.int64)
        key = np.where(covered, key, -1)
        nbs = neighbours(key, -1)
        lone = covered & np.all([nb != key for nb in nbs], axis=0)
        ys, xs = np.nonzero(lone)
        for y, x in zip(ys, xs):
            vals = [nb[y, x] for nb in nbs if nb[y, x] >= 0]
            if not vals:
                continue
            best = max(set(vals), key=vals.count)
            rgb[y, x] = ((best >> 16) & 255, (best >> 8) & 255, best & 255)
    return rgb


# ================================================================== sheets

def grid_columns(n):
    """Columns for n frames: the near-square full grid the game's sheets use."""
    best = None
    for cols in range(1, n + 1):
        rows = math.ceil(n / cols)
        score = (cols * rows - n, abs(cols - rows * 1.4))
        if best is None or score < best[0]:
            best = (score, cols)
    return best[1]


def to_rgba(rgb, covered):
    c = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    a = np.where(covered, 255, 0).astype(np.uint8)
    c[a == 0] = 0
    return np.dstack([c, a])


def write_sheet(frames, path, palette):
    """Frames (n, h, w, 4) uint8 to a palette PNG, left to right then top to
    bottom; checked against the palette first. Index 0 is transparent."""
    from PIL import Image
    frames = np.asarray(frames, np.uint8)
    for fr in frames:
        palette.check(fr)
    n, fh, fw = frames.shape[:3]
    cols = grid_columns(n)
    rows = math.ceil(n / cols)
    sheet = np.zeros((rows * fh, cols * fw, 4), np.uint8)
    for i, fr in enumerate(frames):
        r, c = divmod(i, cols)
        sheet[r * fh:(r + 1) * fh, c * fw:(c + 1) * fw] = fr
    opaque = sheet[..., 3] == 255
    cols_used = np.unique(sheet[opaque][:, :3], axis=0) if opaque.any() else np.zeros((0, 3), np.uint8)
    if len(cols_used) > 255:
        raise ValueError("more than 255 colours in one sheet")
    lut = {tuple(int(v) for v in c): i + 1 for i, c in enumerate(cols_used)}
    idx = np.zeros(sheet.shape[:2], np.uint8)
    for c, i in lut.items():
        idx[opaque & np.all(sheet[..., :3] == c, axis=-1)] = i
    im = Image.fromarray(idx, mode="P")
    pal = [0, 0, 0] + cols_used.reshape(-1).tolist()
    im.putpalette(pal)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    im.save(path, transparency=bytes([0] + [255] * len(cols_used)), optimize=True)


# What felling each tree with an axe takes and leaves (Larsons-Game world/Felling.java): the
# blows a Basic axe needs, its loot pool (world/Drops: "item xMIN-MAX CHANCE%"), the seconds
# its stump takes to grow back (0: never), and a stump sprite of its own (None: the foot of its
# own picture, cut). The game's Creative Mode can set any one tree's otherwise.
FELL = {
    "oak_tree": (5, "timber x2-4"),
    "autumn_tree": (5, "timber x2-4"),
    "willow_tree": (5, "timber x2-4"),
    "acacia_tree": (5, "timber x2-4"),
    "birch_tree": (4, "timber x2-3"),
    "tall_birch": (6, "timber x3-5"),
    "pine_tree": (5, "timber x2-4, resin 30%"),
    "snowy_pine": (5, "timber x2-4, resin 30%"),
    "tall_pine": (8, "timber x4-6, resin x1-2 40%"),
    "jungle_tree": (6, "timber x3-5"),
    "palm_tree": (4, "timber x1-3"),
    "dead_tree": (3, "timber x1-2"),
    "great_oak": (12, "timber x6-9"),
    "crystal_tree": (8, "raw_crystal x1-3, crystal_dust 15%"),
}
FELL_REGROW = 600


def write_profile(folder, **fields):
    name = os.path.basename(os.path.normpath(folder))
    if fields.get("kind") == "tree" and "fell" not in fields and name in FELL:
        chops, drops = FELL[name]
        fields["fell"] = {"chops": chops, "drops": drops, "regrow": FELL_REGROW}
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "profile.json"), "w") as fh:
        json.dump(fields, fh, indent=1)
        fh.write("\n")


def over(dst, src):
    """src (h, w, 4 uint8 or float 0..255) over dst, straight alpha."""
    a = src[..., 3:4] / 255.0
    rgb = src[..., :3] * a + dst[..., :3] * (1 - a)
    alpha = src[..., 3:4] + dst[..., 3:4] * (1 - a)
    return np.concatenate([rgb, alpha], axis=-1)


def preview_strip(frames, path, scale=3, background=(92, 120, 64), every=1):
    """Frames side by side over a ground colour, scaled up with hard pixels,
    for the README and for looking at."""
    from PIL import Image
    tiles = []
    for fr in frames[::every]:
        bg = np.zeros(fr.shape[:2] + (4,)) + (list(background) + [255])
        tiles.append(over(bg, fr.astype(np.float64))[..., :3])
    img = np.concatenate(tiles, axis=1).astype(np.uint8)
    Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST).save(path)


def write_gif(frames, path, fps, scale=3, background=(92, 120, 64)):
    """An animated preview of a loop."""
    from PIL import Image
    ims = []
    for fr in frames:
        bg = np.zeros(fr.shape[:2] + (4,)) + (list(background) + [255])
        img = over(bg, fr.astype(np.float64))[..., :3].astype(np.uint8)
        ims.append(Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST))
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(round(1000 / fps)), loop=0)
