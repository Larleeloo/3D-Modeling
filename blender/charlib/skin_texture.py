"""Baked skin textures: base colour, normal and roughness maps.

The skin is painted into image textures (instead of vertex colours) so it can
hold detail far below the mesh resolution: pores, crisp eyeliner, lip lines,
the definition of the stomach muscles.

1. UVs: the body is cut into charts along body parts (head front / back,
   torso front / back, each arm and leg cut open along its inner side, hands
   and feet) and unwrapped with low distortion; the head gets twice the texel
   density of the body so the make-up stays sharp. Ears and tail share a
   second, smaller atlas.
2. Data maps: rest position (before the hand edits, so painted features follow
   the edited face exactly like the old vertex colours did), normal, surface
   curvature and ambient occlusion are baked into float images with Cycles.
3. Synthesis (numpy, per texel): tone variation, pores, warmer joints, the
   make-up (eyeshadow, winged liner, brow powder, blush, contour, highlight),
   lips, areolae and the abdomen (linea alba, the rectus segments and their
   outer borders, the iliac "V" lines, the lower ribs) as colour and as a
   height map; plus a roughness map.
4. The height map is baked into a tangent-space normal map with Cycles.

The images are packed into the .blend and also written to output/textures/.
"""
import math
import os

import bpy
import numpy as np

from . import body as B
from . import head as HD
from .config import EXTRA, PALETTE, SOLE
from .util import get_edges, get_co, log, vertex_normals

UV_NAME = "SkinUV"
HEAD_Z = 1.47             # faces above this belong to the head charts (modelling space)
HEAD_TEXEL_SCALE = 2.0    # head texel density relative to the body
PACK_MARGIN = 0.0015      # UV units between islands
BAND_ROWS = 256           # texture rows synthesised per pass (memory)


def _lin(hex_str):
    c = [int(hex_str[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    return np.array([x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c], np.float32)


def _to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def _ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _mix(col, rgb, w):
    """Blend colours col (n,3) towards rgb ((3,) or (n,3)) by weights w (n,)."""
    w = np.clip(w, 0.0, 1.0)[:, None]
    return col * (1.0 - w) + np.asarray(rgb, np.float32) * w


# Colours (linear). Skin from the palette; make-up picked from the reference art.
SKIN = np.array(PALETTE["skin"][:3], np.float32)
SKIN_SHADOW = SKIN * np.array([0.72, 0.50, 0.53], np.float32)     # deeper, redder
SKIN_LIGHT = SKIN * np.array([1.07, 1.11, 1.08], np.float32)      # warmer highlight
BLUSH = SKIN * np.array([1.0, 0.70, 0.72], np.float32)
LINER = _lin("#1C0E0C")
SHADOW_LID = _lin("#7A3A36")         # warm brown-rose lid colour
SHADOW_DEEP = _lin("#4A1F1C")        # outer corner / crease
BROW_POWDER = _lin("#4A2A22")
LIPS = np.array(EXTRA["lips"][:3], np.float32)
LIP_LINE = _lin("#86383D")
LIP_DARK = _lin("#5E2327")
LIP_LIGHT = _lin("#C06C6C")


# ---------------------------------------------------------------------------
# UV charts
# ---------------------------------------------------------------------------
def _seg_dist(p, a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def _poly_dist(p, pts):
    return np.min([_seg_dist(p, pts[i], pts[i + 1]) for i in range(len(pts) - 1)], axis=0)


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def _body_charts(fc):
    """Chart id per face centroid (modelling space) and, for limbs, the angle
    around the limb (the chart is cut open where it wraps from +pi to -pi)."""
    elbow, wrist, _, _ = B.arm_geometry()
    _, T, _, _ = B.hand_frame()
    side = np.where(fc[:, 0] >= 0, 1, -1)
    q = fc * np.stack([side, np.ones_like(side), np.ones_like(side)], axis=1)
    z = q[:, 2]
    inf = np.full(len(q), np.inf)
    arm = [B.SHOULDER, elbow, wrist]
    leg = [B.HIP + np.array([0.0, 0.0, 0.03]), B.KNEE, B.ANKLE]
    toe = np.array([0.120, -0.170, SOLE + 0.02])
    d = np.stack([
        np.where((z > 0.80) & (z < HEAD_Z), _poly_dist(q, [(0, 0, 0.78), (0, 0.004, 1.25), (0, 0.02, 1.47)]) / 0.14, inf),
        _poly_dist(q, arm) / 0.045,
        _seg_dist(q, wrist, wrist + T * 0.19) / 0.035,
        np.where(z < 0.97, _poly_dist(q, leg) / 0.08, inf),
        np.where(z < B.ANKLE[2] + 0.045, _poly_dist(q, [B.ANKLE, (0.110, -0.020, SOLE + 0.03), toe]) / 0.045, inf),
    ], axis=1)
    part = np.argmin(d, axis=1)          # 0 torso, 1 arm, 2 hand, 3 leg, 4 foot
    chart = np.zeros(len(q), np.int32)
    theta = np.zeros(len(q))
    head = z >= HEAD_Z
    chart[head] = np.where(q[head, 1] < 0.02, 0, 1)                      # face / back of the head
    torso = ~head & (part == 0)
    yc = 0.02 * np.clip((z - 0.78) / 0.69, 0.0, 1.0)
    chart[torso] = np.where(q[torso, 1] < yc[torso], 2, 3)               # front / back
    lr = (side < 0).astype(np.int32)
    for pid, base, (a, b) in ((1, 4, (B.SHOULDER, wrist)), (3, 6, (B.HIP, B.ANKLE))):
        m = ~head & (part == pid)
        chart[m] = base + lr[m]
        ax = _unit(np.asarray(b) - np.asarray(a))
        e1 = _unit(np.array([1.0, 0.0, 0.0]) - ax * ax[0])              # outer side: theta 0
        e2 = np.cross(ax, e1)
        r = q[m] - np.asarray(a)
        theta[m] = np.arctan2(r @ e2, r @ e1)                              # cut on the inner side
    for pid, base in ((2, 8), (4, 10)):
        m = ~head & (part == pid)
        chart[m] = base + lr[m]
    return chart, theta


def _loop_arrays(me):
    n = len(me.polygons)
    ls = np.empty(n, np.int64)
    lt = np.empty(n, np.int64)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    loop_face = np.repeat(np.arange(n), lt)
    return ls, lt, loop_face


def _face_centroids(me, co):
    ls, lt, loop_face = _loop_arrays(me)
    lv = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", lv)
    s = np.zeros((len(me.polygons), 3))
    for k in range(3):
        s[:, k] = np.bincount(loop_face, weights=co[lv, k], minlength=len(me.polygons))
    return s / lt[:, None]


def _mark_body_seams(me, chart, theta):
    _, _, loop_face = _loop_arrays(me)
    le = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get("edge_index", le)
    order = np.argsort(le, kind="stable")
    le_s, lf_s = le[order], loop_face[order]
    seam = np.zeros(len(me.edges), bool)
    # manifold: each edge has two loops; compare the faces on both sides
    pair = np.nonzero(le_s[:-1] == le_s[1:])[0]
    e, fa, fb = le_s[pair], lf_s[pair], lf_s[pair + 1]
    limb = (chart[fa] >= 4) & (chart[fa] <= 7)
    cut = (chart[fa] != chart[fb]) | (limb & (np.abs(theta[fa] - theta[fb]) > math.pi))
    seam[e[cut]] = True
    # open (boundary) edges are seams anyway
    me.edges.foreach_set("use_seam", seam)
    return int(seam.sum())


def _edit(objects, active, faces=None):
    """Edit mode on `objects`; faces: optional face selection mask (single object)."""
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="FACE")
    if faces is not None:
        import bmesh
        bpy.ops.mesh.select_all(action="DESELECT")
        bm = bmesh.from_edit_mesh(active.data)
        bm.faces.ensure_lookup_table()
        for i in np.nonzero(faces)[0]:
            bm.faces[int(i)].select_set(True)
        bm.select_flush_mode()
        bmesh.update_edit_mesh(active.data)


def _new_uv(me):
    if UV_NAME in me.uv_layers:
        me.uv_layers.remove(me.uv_layers[UV_NAME])
    me.uv_layers.new(name=UV_NAME)
    me.uv_layers.active = me.uv_layers[UV_NAME]


def _pack():
    bpy.ops.uv.select_all(action="SELECT")
    try:
        bpy.ops.uv.pack_islands(rotate=True, margin=PACK_MARGIN, shape_method="CONCAVE")
    except TypeError:  # older Blender
        bpy.ops.uv.pack_islands(rotate=True, margin=PACK_MARGIN)


def unwrap_body(obj):
    me = obj.data
    co = get_co(me)
    chart, theta = _body_charts(_face_centroids(me, co))
    n_seams = _mark_body_seams(me, chart, theta)
    _new_uv(me)
    small = (chart >= 8)                       # hands and feet: automatic charts
    _edit([obj], obj, faces=~small)
    bpy.ops.uv.unwrap(method="ANGLE_BASED", fill_holes=True, correct_aspect=True, margin=0.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    _edit([obj], obj, faces=small)
    bpy.ops.uv.smart_project(angle_limit=math.radians(50), island_margin=0.0, area_weight=0.0,
                             scale_to_bounds=False)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.object.mode_set(mode="OBJECT")
    # more texels for the head: scale its islands before packing
    me = obj.data
    uv = me.uv_layers[UV_NAME]
    a = np.empty(len(me.loops) * 2, np.float32)
    uv.data.foreach_get("uv", a)
    a = a.reshape(-1, 2)
    _, _, loop_face = _loop_arrays(me)
    a[chart[loop_face] <= 1] *= HEAD_TEXEL_SCALE
    uv.data.foreach_set("uv", a.ravel())
    _edit([obj], obj)
    bpy.ops.mesh.select_all(action="SELECT")
    _pack()
    bpy.ops.object.mode_set(mode="OBJECT")
    log(f"skin: body unwrapped ({n_seams} seam edges, {len(np.unique(chart))} charts, "
        f"packing {_uv_coverage(obj.data):.0%})")


def unwrap_parts(objects):
    """Ears and tail: automatic charts, packed together into one atlas."""
    for o in objects:
        _new_uv(o.data)
    _edit(objects, objects[0])
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(55), island_margin=0.0, area_weight=0.0,
                             scale_to_bounds=False)
    bpy.ops.uv.seams_from_islands(mark_seams=True)
    bpy.ops.uv.unwrap(method="ANGLE_BASED", fill_holes=True, correct_aspect=True, margin=0.0)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    _pack()
    bpy.ops.object.mode_set(mode="OBJECT")


def _uv_coverage(me):
    uv = me.uv_layers[UV_NAME]
    a = np.empty(len(me.loops) * 2, np.float64)
    uv.data.foreach_get("uv", a)
    a = a.reshape(-1, 2)
    ls, lt, _ = _loop_arrays(me)
    tot = 0.0
    for k in range(1, int(lt.max()) - 1):
        m = lt > k + 1
        i0, i1, i2 = ls[m], ls[m] + k, ls[m] + k + 1
        e1, e2 = a[i1] - a[i0], a[i2] - a[i0]
        tot += np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2
    return tot


# ---------------------------------------------------------------------------
# Baking helpers (Cycles)
# ---------------------------------------------------------------------------
class _Baker:
    """Temporarily gives the objects one bake material and bakes into images."""

    def __init__(self, objects, samples=1):
        self.objects = objects
        sc = bpy.context.scene
        self.saved = (sc.render.engine, sc.world)
        sc.render.engine = "CYCLES"
        sc.cycles.device = "CPU"
        sc.cycles.samples = samples
        self.materials = {o.name: list(o.data.materials) for o in objects}

    def image(self, name, res, float_buffer=True, non_color=True):
        old = bpy.data.images.get(name)
        if old is not None:
            bpy.data.images.remove(old)
        im = bpy.data.images.new(name, res, res, alpha=True, float_buffer=float_buffer)
        if non_color:
            im.colorspace_settings.name = "Non-Color"
        im.pixels.foreach_set(np.zeros(res * res * 4, np.float32))
        return im

    def bake(self, image, build, kind="EMIT", samples=1, margin=4, **kw):
        mat = bpy.data.materials.new("_SkinBake")
        mat.use_nodes = True
        nt = mat.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        build(nt, out)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        nt.nodes.active = tex
        for o in self.objects:
            if len(o.data.materials) == 0:
                o.data.materials.append(mat)
            for i in range(len(o.data.materials)):
                o.data.materials[i] = mat
        for o in bpy.context.view_layer.objects:
            o.select_set(False)
        for o in self.objects:
            o.select_set(True)
        bpy.context.view_layer.objects.active = self.objects[0]
        bpy.context.scene.cycles.samples = samples
        bpy.ops.object.bake(type=kind, margin=margin, margin_type="EXTEND", use_clear=False,
                            uv_layer=UV_NAME, **kw)
        bpy.data.materials.remove(mat)
        self.restore_materials()
        res = image.size[0]
        px = np.empty(res * res * 4, np.float32)
        image.pixels.foreach_get(px)
        return px.reshape(res, res, 4)

    def restore_materials(self):
        for o in self.objects:
            mats = self.materials[o.name]
            o.data.materials.clear()
            for m in mats:
                o.data.materials.append(m)

    def done(self):
        sc = bpy.context.scene
        sc.render.engine, world = self.saved
        if sc.world is not world:
            tmp = sc.world
            sc.world = world
            if tmp is not None and tmp.users == 0:
                bpy.data.worlds.remove(tmp)


def _emit(value_node_fn, offset=1.0):
    """Shader: emission = value + offset (keeps baked values positive)."""
    def build(nt, out):
        src = value_node_fn(nt)
        add = nt.nodes.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        add.inputs[1].default_value = (offset, offset, offset)
        nt.links.new(src, add.inputs[0])
        em = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(add.outputs[0], em.inputs["Color"])
        nt.links.new(em.outputs[0], out.inputs["Surface"])
    return build


def _attr(name, output="Vector"):
    def fn(nt):
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_name = name
        return a.outputs[output]
    return fn


def _geo(output):
    def fn(nt):
        return nt.nodes.new("ShaderNodeNewGeometry").outputs[output]
    return fn


def _vertex_cavity(me):
    """Per-vertex surface curvature at two scales (-1 convex .. +1 concave):
    creases and the broad forms."""
    co = get_co(me)
    nor = vertex_normals(me)
    e = get_edges(me)
    nv = len(co)
    cnt = np.bincount(e.ravel(), minlength=nv).astype(np.float64)
    cnt = np.maximum(cnt, 1)

    def avg(v):
        out = np.zeros_like(v)
        for k in range(v.shape[1]):
            out[:, k] = (np.bincount(e[:, 0], weights=v[e[:, 1], k], minlength=nv)
                         + np.bincount(e[:, 1], weights=v[e[:, 0], k], minlength=nv))
        return out / cnt[:, None]

    elen = np.linalg.norm(co[e[:, 0]] - co[e[:, 1]], axis=1)
    h = (np.bincount(e[:, 0], weights=elen, minlength=nv) + np.bincount(e[:, 1], weights=elen, minlength=nv)) / cnt
    k = ((avg(co) - co) * nor).sum(1) / np.maximum(h * h, 1e-10)
    out = []
    for iters in (2, 24):
        v = k[:, None].copy()
        for _ in range(iters):
            v = 0.5 * v + 0.5 * avg(v)
        v = v[:, 0]
        s = np.percentile(np.abs(v), 97) + 1e-9
        out.append(np.clip(v / s, -1.0, 1.0))
    return out


def _set_attrs(me, rest=None):
    fine, broad = _vertex_cavity(me)
    ca = me.color_attributes.get("SkinCavity") or me.color_attributes.new("SkinCavity", "FLOAT_COLOR", "POINT")
    rgba = np.stack([fine * 0.5 + 0.5, broad * 0.5 + 0.5, np.zeros_like(fine), np.ones_like(fine)], axis=1)
    ca.data.foreach_set("color", rgba.astype(np.float32).ravel())
    if rest is not None:
        ra = me.attributes.get("RestPos") or me.attributes.new("RestPos", "FLOAT_VECTOR", "POINT")
        ra.data.foreach_set("vector", np.asarray(rest, np.float32).ravel())


def _drop_attrs(me):
    """Remove the bake-only attributes (they would only bloat the .blend)."""
    ca = me.color_attributes.get("SkinCavity")
    if ca is not None:
        me.color_attributes.remove(ca)
    ra = me.attributes.get("RestPos")
    if ra is not None:
        me.attributes.remove(ra)


def _bake_data(objects, res, rest=True):
    bk = _Baker(objects)
    maps = {}
    pos_src = _attr("RestPos") if rest else _geo("Position")
    maps["pos"] = bk.bake(bk.image("_bake_pos", res), _emit(pos_src))
    if rest:
        maps["cur"] = bk.bake(bk.image("_bake_cur", res), _emit(_geo("Position")))
    maps["nor"] = bk.bake(bk.image("_bake_nor", res), _emit(_geo("Normal")))
    maps["cav"] = bk.bake(bk.image("_bake_cav", res), _emit(_attr("SkinCavity", "Color"), offset=0.0))
    sc = bpy.context.scene
    if sc.world is None:
        sc.world = bpy.data.worlds.new("_BakeWorld")
    sc.world.light_settings.distance = 0.12
    ao = bk.bake(bk.image("_bake_ao", res), lambda nt, out: None, kind="AO", samples=24)
    maps["ao"] = _smooth_valid(ao, radius=2)          # less sampling noise
    bk.done()
    for k in ("_bake_pos", "_bake_cur", "_bake_nor", "_bake_cav", "_bake_ao"):
        if k in bpy.data.images:
            bpy.data.images.remove(bpy.data.images[k])
    return maps


def _smooth_valid(img, radius=2):
    """Box blur that only mixes texels inside the islands (alpha > 0.5)."""
    w = (img[..., 3] > 0.5).astype(np.float32)
    acc = img[..., :3] * w[..., None]
    for axis in (0, 1):
        a2, w2 = np.zeros_like(acc), np.zeros_like(w)
        for d in range(-radius, radius + 1):
            a2 += np.roll(acc, d, axis)
            w2 += np.roll(w, d, axis)
        acc, w = a2, w2
    out = img.copy()
    ok = w > 0
    out[..., :3][ok] = acc[ok] / w[ok][:, None]
    return out


def _bilinear_rows(src, r0, r1, res):
    """Rows r0..r1 of `src` resampled to res x res (bilinear), flattened."""
    hs = src.shape[0]
    f = hs / res
    ys = (np.arange(r0, r1) + 0.5) * f - 0.5
    xs = (np.arange(res) + 0.5) * f - 0.5
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    wy = (ys - y0).astype(np.float32)[:, None, None]
    wx = (xs - x0).astype(np.float32)[None, :, None]
    y0c, y1c = np.clip(y0, 0, hs - 1), np.clip(y0 + 1, 0, hs - 1)
    x0c, x1c = np.clip(x0, 0, hs - 1), np.clip(x0 + 1, 0, hs - 1)
    rows = src[y0c] * (1 - wy) + src[y1c] * wy
    out = rows[:, x0c] * (1 - wx) + rows[:, x1c] * wx
    return out.reshape(-1, src.shape[2])


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------
class _Noise:
    """Smooth 3D value noise on a random lattice; every octave uses its own
    rotation so no lattice direction shows."""

    N = 128

    def __init__(self, seed):
        rs = np.random.RandomState(seed)
        self.lat = rs.rand(self.N ** 3).astype(np.float32)
        self.rot = []
        for _ in range(24):
            q, _ = np.linalg.qr(rs.randn(3, 3))
            self.rot.append((q.astype(np.float32), rs.rand(3).astype(np.float32) * self.N))

    def __call__(self, p, freq, k=0):
        rot, off = self.rot[k % len(self.rot)]
        q = (p @ rot.T) * np.float32(freq) + off
        i0 = np.floor(q)
        f = q - i0
        f = f * f * (3.0 - 2.0 * f)
        i0 = i0.astype(np.int64) & (self.N - 1)
        i1 = (i0 + 1) & (self.N - 1)
        n = self.N
        lat = self.lat
        xa, ya, za = i0[:, 0] * n * n, i0[:, 1] * n, i0[:, 2]
        xb, yb, zb = i1[:, 0] * n * n, i1[:, 1] * n, i1[:, 2]
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        c00 = lat[xa + ya + za] * (1 - fx) + lat[xb + ya + za] * fx
        c10 = lat[xa + yb + za] * (1 - fx) + lat[xb + yb + za] * fx
        c01 = lat[xa + ya + zb] * (1 - fx) + lat[xb + ya + zb] * fx
        c11 = lat[xa + yb + zb] * (1 - fx) + lat[xb + yb + zb] * fx
        c0 = c00 * (1 - fy) + c10 * fy
        c1 = c01 * (1 - fy) + c11 * fy
        return c0 * (1 - fz) + c1 * fz

    def fbm(self, p, freq, octaves, k=0, gain=0.5):
        s = np.zeros(len(p), np.float32)
        amp, tot = 1.0, 0.0
        for o in range(octaves):
            s += np.float32(amp) * (self(p, freq * 2.0 ** o, k + o) - 0.5)
            tot += amp
            amp *= gain
        return s / np.float32(tot) * 2.0     # roughly -1 .. 1


# ---------------------------------------------------------------------------
# Feature helpers (modelling space)
# ---------------------------------------------------------------------------
def _line_dist(x, z, pts):
    """Distance in the (x, z) plane to a polyline."""
    best = np.full(len(x), np.inf, np.float32)
    for (ax, az), (bx, bz) in zip(pts[:-1], pts[1:]):
        dx, dz = bx - ax, bz - az
        t = np.clip(((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz), 0.0, 1.0)
        best = np.minimum(best, np.hypot(x - (ax + t * dx), z - (az + t * dz)))
    return best


def _groove(x, z, pts, width, depth):
    d = _line_dist(x, z, pts)
    return -depth * np.exp(-(d / width) ** 2)


def _blob(p, c, r):
    d = np.linalg.norm(p - np.asarray(c, np.float32), axis=1)
    return np.exp(-(d / r) ** 2)


def _spot(ax, z, cx, cz, r):
    """Soft round spot in the front view (x mirrored)."""
    return np.exp(-(((ax - cx) / r) ** 2 + ((z - cz) / r) ** 2))


class _Skin:
    """Per-texel skin synthesis for one texture."""

    def __init__(self, seed=11, features=None):
        self.noise = _Noise(seed)
        self.f = features or {}

    def __call__(self, P, N, cav, ao, Pc):
        n = len(P)
        noise = self.noise
        col = np.tile(SKIN, (n, 1))
        height = np.zeros(n, np.float32)
        rough = np.full(n, 0.47, np.float32)

        # tone: large soft blotches, finer mottling and a fine speckle
        m1 = noise.fbm(P, 11.0, 3, k=0)
        m2 = noise.fbm(P, 55.0, 2, k=3)
        m3 = noise(P, 420.0, k=5) - 0.5
        lum = 1.0 + 0.045 * m1 + 0.025 * m2 + 0.03 * m3
        red = np.clip(0.05 * m1 + 0.03 * m2, -0.1, 0.1)
        col *= lum[:, None]
        col[:, 1] *= 1.0 - red
        col[:, 2] *= 1.0 - red * 0.9

        # form shading painted in lightly, as in the reference art: creases and
        # occluded areas go deeper and redder, the broad convex forms a little
        # lighter and warmer
        fine, broad = cav[:, 0], cav[:, 1]
        k_shadow = (0.38 * np.clip(fine, 0, 1) + 0.30 * np.clip(broad, 0, 1)
                    + 0.40 * np.clip(1.0 - ao, 0, 1) ** 1.2)
        col = _mix(col, SKIN_SHADOW * lum[:, None], k_shadow)
        col = _mix(col, SKIN_LIGHT, 0.26 * np.clip(-broad, 0, 1))

        # pores (small pits) and fine unevenness
        pn = noise(P, 900.0, k=8)
        pits = _ss(0.30, 0.15, pn)
        bumps = noise.fbm(P, 260.0, 2, k=9)
        pore_amp = np.full(n, 0.000026, np.float32)
        height += -pore_amp * pits + 0.000011 * bumps
        rough += 0.035 * noise.fbm(P, 30.0, 2, k=11) + 0.03 * pits

        if self.f.get("ears"):  # thin ears look warmer (the tail is lower down)
            col = _mix(col, BLUSH, (0.18 + 0.10 * np.clip(broad, 0, 1)) * (P[:, 2] > 1.45))
        if self.f.get("body"):
            col, height, rough = self._body(P, N, col, height, rough, pits, Pc)
        return col, height, np.clip(rough, 0.15, 0.9)

    # -- body only --------------------------------------------------------------
    def _body(self, P, N, col, height, rough, pits, Pc):
        f = self.f
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        ax = np.abs(x)
        front = np.clip(-N[:, 1], 0.0, 1.0)

        # warmer joints and extremities: knees, elbows, knuckles, fingertips
        elbow, wrist, _, d_fore = B.arm_geometry()
        _, T, _, _ = B.hand_frame()
        q = np.stack([ax, y, z], axis=1)
        warm = (0.30 * _blob(q, B.KNEE + np.array([0.0, -0.045, 0.0]), 0.05)
                + 0.30 * _blob(q, elbow + np.array([0.0, 0.03, 0.0]), 0.04)
                + 0.22 * _blob(q, wrist + T * 0.13, 0.07)
                + 0.12 * _blob(q, B.SHOULDER + np.array([0.02, 0.0, 0.03]), 0.06))
        col = _mix(col, BLUSH, warm)
        rough += 0.06 * np.clip(warm, 0, 1)

        # areolae / nipples: deeper rose, soft edge, small raised glands
        for b in f.get("breasts", []):
            apex, axis = np.asarray(b["apex"], np.float32), np.asarray(b["axis"], np.float32)
            rel = P - apex
            along = rel @ axis
            radial = np.linalg.norm(rel - along[:, None] * axis, axis=1)
            near = (along > -0.02) & (np.linalg.norm(rel, axis=1) < 0.03)
            ar = _ss(0.0172, 0.0132, radial) * near
            col = _mix(col, SKIN * np.array([0.80, 0.55, 0.57], np.float32), ar)
            col = _mix(col, SKIN * np.array([0.70, 0.45, 0.48], np.float32), _ss(0.0054, 0.0036, radial) * near * 0.7)
            glands = _ss(0.74, 0.86, self.noise(P, 1100.0, k=14)) * _ss(0.0165, 0.0130, radial) * _ss(0.005, 0.008, radial)
            height += 0.00022 * glands * near
            rough -= 0.05 * ar

        col, height = self._abdomen(P, x, z, ax, front, col, height)
        if f.get("eyes") is not None:
            col, height, rough = self._face(P, x, y, z, ax, col, height, rough, pits, Pc)
        return col, height, rough

    def _abdomen(self, P, x, z, ax, front, col, height):
        """Toned, feminine stomach (as in the reference): a centre line, the
        upper rectus segments, their soft outer borders, the iliac V lines and
        the lower edge of the ribs."""
        fm = _ss(0.25, 0.55, front) * _ss(0.14, 0.11, ax) * _ss(0.84, 0.88, z) * _ss(1.25, 1.21, z)
        if not np.any(fm > 0):
            return col, height
        h = np.zeros(len(x), np.float32)
        h += _groove(ax, z, [(0.0, 1.215), (0.0, 1.090)], 0.0070, 0.00085)          # linea alba
        h += _groove(ax, z, [(0.0, 1.060), (0.0, 0.960)], 0.0060, 0.00025)
        for z0, dep in ((1.182, 0.00050), (1.143, 0.00046), (1.106, 0.00030)):     # tendinous lines
            h += _groove(ax, z, [(0.005, z0 - 0.002), (0.022, z0), (0.044, z0 + 0.005)], 0.0060, dep)
        # the rectus segments between them are gently rounded
        for zc, amp in ((1.201, 0.00030), (1.163, 0.00045), (1.125, 0.00042), (1.080, 0.00020)):
            h += amp * np.exp(-(((ax - 0.024) / 0.017) ** 2 + ((z - zc) / 0.015) ** 2))
        h += _groove(ax, z, [(0.064, 1.200), (0.058, 1.120), (0.049, 1.040), (0.038, 0.960)], 0.0095, 0.00055)
        h += _groove(ax, z, [(0.102, 1.010), (0.076, 0.948), (0.046, 0.888)], 0.0100, 0.00070)   # iliac V
        h += _groove(ax, z, [(0.012, 1.218), (0.050, 1.203), (0.088, 1.178), (0.116, 1.150)], 0.0080, 0.00035)
        # obliques / serratus on the side of the ribs
        for z0 in (1.160, 1.190, 1.220):
            h += _groove(ax, z, [(0.098, z0 - 0.012), (0.118, z0 + 0.004)], 0.0055, 0.00020)
        h *= fm
        height += h
        # painted definition: grooves a little deeper and redder, the rounded
        # segments a touch lighter
        col = _mix(col, SKIN_SHADOW, np.clip(-h / 0.0010, 0, 1) * 0.20)
        col = _mix(col, SKIN_LIGHT, np.clip(h / 0.0005, 0, 1) * 0.10)
        # navel shadow
        navel = np.exp(-((ax / 0.0055) ** 2 + ((z - 1.075) / 0.0075) ** 2)) * _ss(0.2, 0.5, front)
        col = _mix(col, SKIN_SHADOW * 0.8, navel * 0.35)
        return col, height

    def _face(self, P, x, y, z, ax, col, height, rough, pits, Pc):
        f = self.f
        face = (y < -0.02) & (z > 1.49) & (z < 1.68) & (ax < 0.085)
        if not np.any(face):
            return col, height, rough
        # T-zone: a little oilier; nose and cheeks show pores a bit more
        tz = np.clip(_ss(0.012, 0.004, ax) * _ss(1.55, 1.56, z) + _spot(ax, z, 0.0, 1.640, 0.02), 0, 1) * face
        rough -= 0.08 * tz
        nose_cheek = np.clip(_spot(ax, z, 0.0, 1.575, 0.018) + _spot(ax, z, 0.035, 1.565, 0.018), 0, 1) * face
        height -= 0.000025 * pits * nose_cheek

        # contour and highlight
        contour = (_ss(0.009, 0.0, _line_dist(ax, z, [(0.064, 1.556), (0.040, 1.542)])) * 0.20
                   + _ss(0.004, 0.0, np.abs(ax - 0.0095)) * _ss(1.570, 1.580, z) * _ss(1.605, 1.595, z) * 0.10
                   + _spot(ax, z, 0.066, 1.622, 0.012) * 0.10)
        col = _mix(col, SKIN_SHADOW, contour * face)
        high = (_ss(0.0045, 0.0015, ax) * _ss(1.572, 1.580, z) * _ss(1.612, 1.600, z) * 0.10
                + _spot(ax, z, 0.0, 1.638, 0.016) * 0.07 + _spot(ax, z, 0.0, 1.507, 0.007) * 0.08
                + _spot(ax, z, 0.050, 1.581, 0.010) * 0.08
                + _spot(ax, z, 0.0, HD.MOUTH_Z + 0.0088, 0.0025) * 0.10)
        col = _mix(col, SKIN_LIGHT * 1.03, high * face)

        # blush over the cheekbones, sweeping up towards the temples
        blush = (_ss(0.022, 0.0, _line_dist(ax, z, [(0.040, 1.562), (0.060, 1.574)])) * 0.46
                 + _spot(ax, z, 0.0, HD.NOSE_TIP_Z, 0.008) * 0.18)
        col = _mix(col, BLUSH, blush * face)

        # eyes: smoky lid shadow, deeper crease, winged liner, soft lower liner
        for side, c in zip((1, -1), f["eyes"]):
            c = np.asarray(c, np.float32)
            rel = P - c
            u, v, w = rel[:, 0] * side, rel[:, 2], -rel[:, 1]
            reg = (w > -0.004) & (np.linalg.norm(rel, axis=1) < 0.035)
            if not np.any(reg):
                continue
            uc = np.clip(u, -HD.ALMOND_IN, HD.ALMOND_OUT)
            top, bot = HD.lid_curves(uc)
            top, bot = top.astype(np.float32), bot.astype(np.float32)
            dv = v - top
            span = _ss(-HD.ALMOND_IN - 0.003, -HD.ALMOND_IN + 0.002, u) * _ss(HD.ALMOND_OUT + 0.011, HD.ALMOND_OUT + 0.004, u)
            outer = _ss(-0.004, 0.012, u)
            lid = (1.0 - _ss(0.001, 0.0120, dv)) ** 0.8 * _ss(-0.0015, 0.0, dv) * span
            col = _mix(col, SHADOW_LID, lid * (0.72 + 0.20 * outer) * reg)
            crease = np.exp(-((dv - 0.0068) / 0.0026) ** 2) * span * (0.40 + 0.60 * outer)
            col = _mix(col, SHADOW_DEEP, crease * 0.55 * reg)
            corner = np.exp(-(((u - HD.ALMOND_OUT - 0.001) / 0.0065) ** 2 + ((dv - 0.0015) / 0.0045) ** 2))
            col = _mix(col, SHADOW_DEEP, corner * 0.55 * reg)
            # smudged under the outer lower lash line
            under = np.exp(-(((u - HD.ALMOND_OUT + 0.004) / 0.007) ** 2 + ((v - bot + 0.0018) / 0.0022) ** 2))
            col = _mix(col, SHADOW_LID, under * 0.35 * reg)
            # brow bone highlight
            bone = _ss(0.010, 0.0125, dv) * _ss(0.017, 0.014, dv) * _ss(-0.006, 0.0, u) * _ss(0.016, 0.010, u)
            col = _mix(col, SKIN_LIGHT, bone * 0.10 * reg)
            # upper liner: thin at the inner corner, thicker outwards, then a wing
            th = 0.0006 + 0.0015 * _ss(-HD.ALMOND_IN, HD.ALMOND_OUT, u)
            inside_u = _ss(-HD.ALMOND_IN - 0.0004, -HD.ALMOND_IN + 0.0025, u) * (u < HD.ALMOND_OUT + 0.0006)
            liner = _ss(-0.0014, -0.0008, dv) * _ss(th + 0.00022, th - 0.00012, dv) * inside_u
            top_out = float(HD.lid_curves(np.array([HD.ALMOND_OUT]))[0][0])
            wu = u - HD.ALMOND_OUT
            v_up = top_out + 0.0021 + wu * 0.55
            v_lo = top_out - 0.0006 + wu * 0.92
            wing = _ss(-0.0008, 0.0002, wu) * _ss(v_lo - 0.00012, v_lo + 0.00018, v) * _ss(v_up + 0.00018, v_up - 0.00012, v)
            liner = np.maximum(liner, wing)
            col = _mix(col, LINER, liner * 0.96 * reg)
            rough += 0.05 * liner * reg
            # lower liner: soft and smudged, outer two thirds
            dl = bot - v
            lower = _ss(-0.0004, 0.0001, dl) * _ss(0.0011, 0.0004, dl) * _ss(-0.005, 0.001, u) * (u < HD.ALMOND_OUT + 0.001)
            col = _mix(col, SHADOW_DEEP, lower * 0.55 * reg)

        # brows: powder under the brow hairs (placed on the edited face, like the brows)
        path = np.array(HD.BROW_CTRL, np.float32)
        axc, zc = np.abs(Pc[:, 0]), Pc[:, 2]
        t_along = np.clip((axc - path[0, 0]) / (path[-1, 0] - path[0, 0]), 0.0, 1.0)
        bw = np.interp(t_along, HD.BROW_WIDTH[0], HD.BROW_WIDTH[1]).astype(np.float32) * 0.5
        bd = _line_dist(axc, zc, [tuple(p) for p in path])
        brow = _ss(bw + 0.0012, bw * 0.6, bd) * _ss(path[-1, 0] + 0.004, path[-1, 0] - 0.002, axc) * (Pc[:, 1] < -0.03)
        col = _mix(col, BROW_POWDER, brow * 0.35 * face)

        # lips: colour with a darker line and a lighter centre, fine vertical lines
        mz = HD.MOUTH_Z
        dz = z - mz
        up, lo, ml = (HD.lip_upper_border(x).astype(np.float32), HD.lip_lower_border(x).astype(np.float32),
                      HD.mouth_line(x).astype(np.float32))
        inside = np.where(dz > ml, up - dz, dz - lo)
        lipfront = (y < -0.07) & (ax < HD.MOUTH_HALF + 0.003)
        lip = _ss(-0.0004, 0.0006, inside) * lipfront
        if np.any(lip > 0):
            col = _mix(col, LIPS, lip)
            col = _mix(col, LIP_LINE, _ss(0.0010, 0.0, np.abs(inside)) * lipfront * 0.55)
            col = _mix(col, LIP_DARK, _ss(0.0024, 0.0, np.abs(dz - ml)) * lip * 0.55)
            corner = _ss(HD.MOUTH_HALF - 0.006, HD.MOUTH_HALF, ax) * lip
            col = _mix(col, LIP_DARK, corner * 0.35)
            centre = np.exp(-((ax / 0.010) ** 2 + ((dz - (lo * 0.45)) / 0.0035) ** 2)) * lip * (dz < ml)
            col = _mix(col, LIP_LIGHT, centre * 0.45)
            li = np.nonzero(lip > 0)[0]
            wobble = self.noise(P[li], 300.0, k=16)
            lines = 1.0 - _ss(0.0, 0.35, np.abs(np.sin(x[li] * (2 * np.pi / 0.0013) + 3.0 * wobble)))
            height[li] -= 0.000045 * lines * lip[li] * _ss(0.0002, 0.0012, inside[li])
            rough = rough * (1 - lip) + (0.26 - 0.06 * centre) * lip
        return col, height, rough


def _synthesise(maps, res, skin):
    """Run the synthesis over the texture in bands. Returns albedo (linear RGB),
    height (m), roughness and the valid mask, each res x res."""
    albedo = np.empty((res, res, 3), np.float32)
    height = np.zeros((res, res), np.float32)
    rough = np.empty((res, res), np.float32)
    valid = np.zeros((res, res), bool)
    for r0 in range(0, res, BAND_ROWS):
        r1 = min(res, r0 + BAND_ROWS)
        pos = _bilinear_rows(maps["pos"], r0, r1, res)
        ok = pos[:, 3] > 0.5
        a = np.tile(SKIN, (len(pos), 1))
        h = np.zeros(len(pos), np.float32)
        r = np.full(len(pos), 0.47, np.float32)
        if np.any(ok):
            P = pos[ok, :3] - 1.0
            N = _bilinear_rows(maps["nor"], r0, r1, res)[ok, :3] - 1.0
            N /= np.maximum(np.linalg.norm(N, axis=1), 1e-6)[:, None]
            cav = _bilinear_rows(maps["cav"], r0, r1, res)[ok, :2] * 2.0 - 1.0
            ao = _bilinear_rows(maps["ao"], r0, r1, res)[ok, 0]
            Pc = _bilinear_rows(maps["cur"], r0, r1, res)[ok, :3] - 1.0 if "cur" in maps else P
            c, hh, rr = skin(P, N, cav, ao, Pc)
            a[ok], h[ok], r[ok] = c, hh, rr
        albedo[r0:r1] = a.reshape(r1 - r0, res, 3)
        height[r0:r1] = h.reshape(r1 - r0, res)
        rough[r0:r1] = r.reshape(r1 - r0, res)
        valid[r0:r1] = ok.reshape(r1 - r0, res)
    return albedo, height, rough, valid


def _bake_normal(objects, height, res):
    """Tangent-space normal map from the height map (Cycles normal bake of a
    bump node reading it)."""
    bk = _Baker(objects)
    him = bk.image("_height", res)
    rgba = np.empty((res, res, 4), np.float32)
    rgba[..., :3] = height[..., None]
    rgba[..., 3] = 1.0
    him.pixels.foreach_set(rgba.ravel())
    nrm = bk.image("_normal", res, float_buffer=False)

    def build(nt, out):
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = UV_NAME
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = him
        t.interpolation = "Linear"
        nt.links.new(uv.outputs[0], t.inputs[0])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 1.0
        bump.inputs["Distance"].default_value = 1.0
        nt.links.new(t.outputs["Color"], bump.inputs["Height"])
        bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])

    px = bk.bake(nrm, build, kind="NORMAL", normal_space="TANGENT")
    bk.done()
    bpy.data.images.remove(him)
    bpy.data.images.remove(nrm)
    return px[..., :3]


def _fill_invalid(img, valid, iters=6):
    """Grow valid texels into the empty space (so filtering never picks up
    the background)."""
    img = img.copy()
    v = valid.copy()
    for _ in range(iters):
        acc = np.zeros_like(img)
        cnt = np.zeros(v.shape, np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sv = np.roll(v, (dy, dx), (0, 1))
            acc += np.roll(img, (dy, dx), (0, 1)) * sv[..., None]
            cnt += sv
        grow = ~v & (cnt > 0)
        img[grow] = acc[grow] / cnt[grow][:, None]
        v |= grow
    return img


def _save(name, pixels, colorspace, directory, fmt="PNG", quality=92):
    """Store an image in the .blend (packed) and write it to `directory`."""
    res = pixels.shape[0]
    old = bpy.data.images.get(name)
    if old is not None:
        bpy.data.images.remove(old)
    im = bpy.data.images.new(name, res, res, alpha=False)
    im.colorspace_settings.name = colorspace
    rgba = np.ones((res, res, 4), np.float32)
    rgba[..., :3] = pixels if pixels.ndim == 3 else pixels[..., None]
    im.pixels.foreach_set(rgba.ravel())
    ext = ".jpg" if fmt == "JPEG" else ".png"
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name + ext)
    im.filepath_raw = path
    im.file_format = fmt
    try:
        im.save(quality=quality)
    except TypeError:  # older API without quality
        im.save()
    im.pack()
    return im


def _textures(objects, res, bake_res, skin, prefix, directory, rest=True):
    maps = _bake_data(objects, bake_res, rest=rest)
    albedo, height, rough, valid = _synthesise(maps, res, skin)
    del maps
    normal = _bake_normal(objects, height, res)
    baked = normal.sum(axis=2) > 0.05                     # texels the normal bake wrote
    normal = _fill_invalid(normal, baked, iters=8)          # extend them past the island edges
    normal[normal.sum(axis=2) < 0.05] = (0.5, 0.5, 1.0)     # flat everywhere else
    albedo = _fill_invalid(_to_srgb(albedo), valid)
    rough = _fill_invalid(rough[..., None], valid)[..., 0]
    return {
        "base": _save(f"{prefix}_BaseColor", albedo, "sRGB", directory, fmt="JPEG", quality=92),
        "normal": _save(f"{prefix}_Normal", normal, "Non-Color", directory, fmt="PNG"),
        "rough": _save(f"{prefix}_Roughness", rough, "Non-Color", directory, fmt="JPEG", quality=90),
    }


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def textured_skin(mat, images, subsurface=0.12):
    """Rebuild a skin material around the baked images (keeps its viewport colour)."""
    viewport = tuple(mat.diffuse_color)
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (500, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (200, 0)
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = UV_NAME
    uv.location = (-900, 0)

    def tex(img, y, label):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = img
        t.label = label
        t.location = (-600, y)
        t.interpolation = "Linear"
        nt.links.new(uv.outputs[0], t.inputs[0])
        return t

    base = tex(images["base"], 300, "Base Color")
    rough = tex(images["rough"], 0, "Roughness")
    nrm = tex(images["normal"], -300, "Normal")
    nt.links.new(base.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(rough.outputs["Color"], bsdf.inputs["Roughness"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.space = "TANGENT"
    nm.uv_map = UV_NAME
    nm.location = (-250, -300)
    nt.links.new(nrm.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    for names, value in ((("Subsurface Weight", "Subsurface"), subsurface),
                         (("Subsurface Radius",), (1.0, 0.35, 0.25)),
                         (("Subsurface Scale",), 0.006),
                         (("Specular IOR Level", "Specular"), 0.5)):
        for nm_ in names:
            if nm_ in bsdf.inputs:
                bsdf.inputs[nm_].default_value = value
                break
    mat.diffuse_color = viewport
    return mat


def bake_skin(body_obj, rest_co, eyes_rest, breasts, body_mats, parts, parts_mat, directory, quick=False):
    """Unwrap, bake and apply the skin textures.

    body_mats: the body's skin materials (skin, lips, areola: same shader);
    parts: ears and tail, which get `parts_mat` with their own atlas."""
    res = 1024 if quick else 4096
    bake_res = min(res, 2048)
    log(f"skin: textures {res} px (data maps {bake_res} px)")
    unwrap_body(body_obj)
    _set_attrs(body_obj.data, rest=rest_co)
    skin = _Skin(seed=11, features={"body": True, "eyes": [np.asarray(e, np.float32) for e in eyes_rest],
                                    "breasts": breasts})
    imgs = _textures([body_obj], res, bake_res, skin, "Skin", directory)
    _drop_attrs(body_obj.data)
    for m in body_mats:
        textured_skin(m, imgs)
    log("skin: body textures baked")
    if parts:
        unwrap_parts(parts)
        for o in parts:
            _set_attrs(o.data)
        pres = 512 if quick else 2048
        pimgs = _textures(parts, pres, min(pres, 1024), _Skin(seed=23, features={"ears": False}),
                          "SkinParts", directory, rest=False)
        for o in parts:
            _drop_attrs(o.data)
        textured_skin(parts_mat, pimgs)
        for o in parts:
            o.data.materials.clear()
            o.data.materials.append(parts_mat)
        log("skin: ear / tail textures baked")
    return imgs
