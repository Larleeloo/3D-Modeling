"""Scene, mesh and numpy helpers shared by the build modules."""
import math
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

_T0 = time.time()


def log(msg):
    print(f"[tiefling {time.time() - _T0:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Scene / collections
# ---------------------------------------------------------------------------
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.frame_start = 1
    scene.frame_end = 80
    scene.render.fps = 24
    return scene


def collection(name, parent=None):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(col)
    return col


def exclude_collection(col, exclude=True):
    """Exclude a collection from the view layer (hidden and not evaluated)."""
    def walk(layer_col):
        if layer_col.collection == col:
            return layer_col
        for child in layer_col.children:
            found = walk(child)
            if found:
                return found
        return None

    lc = walk(bpy.context.view_layer.layer_collection)
    if lc:
        lc.exclude = exclude


def move_to_collection(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


# ---------------------------------------------------------------------------
# Mesh creation / access
# ---------------------------------------------------------------------------
def set_smooth(me, smooth=True):
    if hasattr(me, "shade_smooth") and smooth:
        me.shade_smooth()
    else:
        me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))


def new_mesh_object(name, verts, faces, col, material=None, smooth=True):
    me = bpy.data.meshes.new(name)
    verts = np.asarray(verts, dtype=np.float64)
    me.from_pydata(verts.tolist(), [], [list(map(int, f)) for f in faces])
    me.validate(clean_customdata=False)
    me.update()
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)
    set_smooth(me, smooth)
    if material is not None:
        me.materials.append(material)
    return obj


def object_from_bmesh(name, bm, col, material=None, smooth=True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    me.update()
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)
    set_smooth(me, smooth)
    if material is not None:
        me.materials.append(material)
    return obj


def get_co(me):
    arr = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", arr)
    return arr.reshape(-1, 3)


def set_co(me, co):
    me.vertices.foreach_set("co", np.asarray(co, dtype=np.float64).ravel())
    me.update()


def get_edges(me):
    arr = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", arr)
    return arr.reshape(-1, 2)


def get_faces(me):
    """List of vertex-index tuples per polygon."""
    return [tuple(p.vertices) for p in me.polygons]


def vertex_normals(me):
    me.update()
    n = len(me.vertices)
    arr = np.empty(n * 3, dtype=np.float64)
    if hasattr(me, "vertex_normals"):
        me.vertex_normals.foreach_get("vector", arr)
    else:  # Blender < 4.1
        me.calc_normals()
        me.vertices.foreach_get("normal", arr)
    return arr.reshape(-1, 3)


def world_co(obj):
    co = get_co(obj.data)
    m = np.array(obj.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


def apply_modifiers(obj):
    """Bake the evaluated (modifier) result into the object's mesh."""
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = obj.evaluated_get(dg)
    new_me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    old = obj.data
    obj.modifiers.clear()
    obj.data = new_me
    name = old.name
    if old.users == 0:
        bpy.data.meshes.remove(old)
    new_me.name = name
    return obj


def apply_transform(obj):
    mw = obj.matrix_world.copy()
    obj.data.transform(mw)
    obj.matrix_world = Matrix.Identity(4)


def join_arrays(parts):
    """Concatenate (verts, faces) pairs into one vertex array and face list."""
    all_v, all_f, off = [], [], 0
    for v, f in parts:
        v = np.asarray(v, dtype=np.float64)
        all_v.append(v)
        all_f.extend([[i + off for i in face] for face in f])
        off += len(v)
    return np.concatenate(all_v, axis=0), all_f


def voxel_remesh(obj, voxel_size):
    mod = obj.modifiers.new("VoxelRemesh", "REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = voxel_size
    mod.adaptivity = 0.0
    if hasattr(mod, "use_smooth_shade"):
        mod.use_smooth_shade = True
    apply_modifiers(obj)
    set_smooth(obj.data)
    return obj


def duplicate_object(obj, name, col, linked_data=False):
    new = obj.copy()
    if not linked_data:
        new.data = obj.data.copy()
    new.name = name
    new.data.name = name
    new.modifiers.clear()
    col.objects.link(new)
    return new


def recalc_normals(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


# ---------------------------------------------------------------------------
# Geometry processing
# ---------------------------------------------------------------------------
def taubin_smooth(me, iterations=10, lam=0.5, mu=-0.53, weights=None):
    """Volume preserving smoothing. `weights` (N,) scales the per-vertex step."""
    co = get_co(me)
    e = get_edges(me)
    n = len(co)
    deg = np.bincount(e.ravel(), minlength=n).astype(np.float64)
    deg[deg == 0] = 1.0
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)

    def lap(c):
        acc = np.zeros_like(c)
        for k in range(3):
            acc[:, k] = (np.bincount(e[:, 0], weights=c[e[:, 1], k], minlength=n)
                         + np.bincount(e[:, 1], weights=c[e[:, 0], k], minlength=n))
        return acc / deg[:, None] - c

    for _ in range(iterations):
        co = co + (lam * w)[:, None] * lap(co)
        co = co + (mu * w)[:, None] * lap(co)
    set_co(me, co)


def crease_fill(me, iterations=30, step=0.5, weights=None, renormal_every=5):
    """Laplacian smoothing applied only to concave vertices.

    Fills the sharp creases left where overlapping parts were fused by the
    voxel remesh (a cheap rolling-ball fillet) without shrinking convex forms.
    """
    co = get_co(me)
    e = get_edges(me)
    n = len(co)
    deg = np.bincount(e.ravel(), minlength=n).astype(np.float64)
    deg[deg == 0] = 1.0
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    nor = vertex_normals(me)
    for it in range(iterations):
        acc = np.zeros_like(co)
        for k in range(3):
            acc[:, k] = (np.bincount(e[:, 0], weights=co[e[:, 1], k], minlength=n)
                         + np.bincount(e[:, 1], weights=co[e[:, 0], k], minlength=n))
        lap = acc / deg[:, None] - co
        concave = np.einsum("ij,ij->i", lap, nor) > 0.0
        co = co + (step * w * concave)[:, None] * lap
        if (it + 1) % renormal_every == 0:
            set_co(me, co)
            nor = vertex_normals(me)
    set_co(me, co)


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bvh_from_objects(objs):
    """World-space BVH over one or more mesh objects (evaluated)."""
    verts, polys, off = [], [], 0
    dg = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        mw = o.matrix_world
        verts.extend([mw @ v.co for v in me.vertices])
        polys.extend([[i + off for i in p.vertices] for p in me.polygons])
        off += len(me.vertices)
        ev.to_mesh_clear()
    return BVHTree.FromPolygons(verts, polys, all_triangles=False)


def push_outside(bvh, p, clearance):
    """Push point p out of the surface so that it keeps `clearance` distance."""
    loc, nor, _, dist = bvh.find_nearest(p)
    if loc is None:
        return p
    d = p - loc
    inside = d.dot(nor) < 0.0
    if inside or dist < clearance:
        return loc + nor * clearance
    return p


def connected_components(num_verts, edges):
    parent = np.arange(num_verts)

    def find(a):
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(num_verts)])


def rotation_between(a, b):
    a = Vector(a).normalized()
    b = Vector(b).normalized()
    return a.rotation_difference(b).to_matrix()


def look_rotation(forward, up=(0, 0, 1)):
    """Matrix whose -Z axis looks along `forward` (camera convention)."""
    f = Vector(forward).normalized()
    u = Vector(up)
    r = f.cross(u)
    if r.length < 1e-6:
        r = f.cross(Vector((0, 1, 0)))
    r.normalize()
    u2 = r.cross(f).normalized()
    m = Matrix(((r.x, u2.x, -f.x), (r.y, u2.y, -f.y), (r.z, u2.z, -f.z)))
    return m


def lerp(a, b, t):
    return a + (b - a) * t


def rng(seed):
    return np.random.default_rng(seed)


def deg(x):
    return math.radians(x)


def fill_color_attribute(obj, name, rgba):
    """Constant per-vertex colour (for skin-material objects without painting)."""
    me = obj.data
    attr = me.color_attributes.get(name) or me.color_attributes.new(name, "FLOAT_COLOR", "POINT")
    data = np.tile(np.asarray(rgba, dtype=np.float32), len(me.vertices))
    attr.data.foreach_set("color", data)
    return attr
