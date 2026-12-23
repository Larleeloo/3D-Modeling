"""Clothes that hang: a shell round a body, cut to shape and torn, let fall on it as cloth (Blender's own) while the body goes from
standing with its arms out into the pose it is mostly seen in. What comes back is that cloth for the body standing again, so that its
bones bring back every fold.
"""
import numpy as np

import kit
from bodies import between
from kit import unit


def skinned(V, W, world):
    X = np.zeros_like(V)
    for i, (R, t) in enumerate(world):
        k = np.nonzero(W[:, i] > 1e-5)[0]
        if len(k):
            X[k] += W[k, i, None] * (V[k] @ R.T + t)
    return X


def unskinned(X, W, world):
    """Where the points X of a posed skin are when the body stands at rest."""
    M, T = np.einsum("vi,ijk->vjk", W, np.array([R for R, _ in world])), np.einsum("vi,ij->vj", W, np.array([t for _, t in world]))
    return np.linalg.solve(M, (X - T)[..., None])[..., 0]


def weights(V, skin, W, k=8, soft=0.012):
    """Bones for points near a skin: those of its nearest corners."""
    from scipy.spatial import cKDTree
    d, i = cKDTree(skin).query(V, k)
    w = 1 / (d + soft) ** 2
    out = np.einsum("ijk,ij->ik", W[i], w / w.sum(1, keepdims=True))
    return out / out.sum(1, keepdims=True)


def neighbours(n, F):
    from scipy.sparse import coo_matrix
    E = np.concatenate([F[:, :2], F[:, 1:], F[:, [2, 0]]])
    A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1
    return A


def cloth(field, keep, even=4):
    """The skin of ``field`` where ``keep`` says so (it is given the middles of the triangles), its triangles evened out."""
    V, F = field.mesh()
    F = F[keep(V[F].mean(1))]
    from scipy.sparse.csgraph import connected_components
    k = connected_components(neighbours(len(V), F), directed=False)[1]
    F = F[np.bincount(k[F[:, 0]], minlength=k.max() + 1)[k[F[:, 0]]] > 60]                            # no crumbs
    used, F = np.unique(F, return_inverse=True)
    V, F = V[used], F.reshape(-1, 3)
    A = neighbours(len(V), F)
    n = np.asarray(A.sum(1)).ravel()[:, None]
    for _ in range(even):
        V = V * 0.5 + 0.5 * (A @ V) / n
    return V, F


def _object(name, V, F, W, poses, first, each):
    """A mesh whose shapes are the body's poses one after the other."""
    bpy = kit.bpy
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], [tuple(int(i) for i in f) for f in F])
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.shape_key_add(name="rest")
    for n, world in enumerate(poses):
        key = ob.shape_key_add(name=f"pose {n}", from_mix=False)
        key.data.foreach_set("co", skinned(V, W, world).ravel())
        for frame, v in ((n, 0.0), (n + 1, 1.0), (n + 2, 0.0)):
            if n < len(poses) - 1 or frame <= n + 1:
                key.value = v
                key.keyframe_insert("value", frame=first + each * frame)
    a = ob.data.shape_keys.animation_data.action
    curves = a.fcurves if hasattr(a, "fcurves") else [c for l in a.layers for s in l.strips for bag in s.channelbags for c in bag.fcurves]
    for c in curves:
        for p in c.keyframe_points:
            p.interpolation = "LINEAR"
    return ob


def drape(V, F, W, body, poses, pins=None, heavy=0.25, stiff=0.35, stretch=18.0, gap=0.004, rough=12, first=12, each=9, settle=12):
    """V, F, W: the cloth round the standing body; body: (V, F, W) of what it hangs on; poses: what every bone does, pose after pose
    (Body.world()); pins: corners that go with the body. The cloth for the standing body again."""
    bpy = kit.bpy
    g, b = _object("cloth", V, F, W, poses, first, each), _object("under it", *body, poses, first, each)
    bpy.context.view_layer.objects.active = b
    b.modifiers.new("c", "COLLISION")
    b.collision.thickness_outer, b.collision.cloth_friction = gap, rough
    m = g.modifiers.new("cloth", "CLOTH")
    s = m.settings
    s.quality, s.mass, s.air_damping = 6, heavy, 1.5
    s.tension_stiffness, s.compression_stiffness, s.shear_stiffness, s.bending_stiffness = stretch, stretch * 0.65, stretch * 0.33, stiff
    if pins is not None and len(pins):
        g.vertex_groups.new(name="pin").add([int(i) for i in pins], 1.0, "REPLACE")
        s.vertex_group_mass, s.pin_stiffness = "pin", 1.0
    c = m.collision_settings
    c.collision_quality, c.distance_min, c.use_self_collision = 3, gap, False
    last = first + each * len(poses) + settle
    m.point_cache.frame_start, m.point_cache.frame_end = 1, last
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, last
    for f in range(1, last + 1):
        scene.frame_set(f)
    me = g.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    X = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", X)
    X = X.reshape(-1, 3)
    for o in (g, b):
        bpy.data.objects.remove(o)
    return unskinned(X, W, poses[-1])


def toward(a, b, k):
    """The direction a share k of the way round from a to b."""
    a, b = unit(a), unit(b)
    R = between(a, b)
    t = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if t < 1e-6:
        return b
    from bodies import spin
    return spin(np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]), t * k) @ a
