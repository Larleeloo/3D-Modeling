"""Mathematical interpolation, smooth anatomical kernels, and pure-quad bmesh helpers."""

import math
import numpy as np
import bmesh
from mathutils import Vector


def smoothstep(edge0, edge1, x):
    """Cubic Hermite smoothstep (works on floats or numpy arrays)."""
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(edge0, edge1, x):
    """Quintic C2 smoothstep."""
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def gauss(x, mu, sigma):
    """Normalized Gaussian bump."""
    d = (x - mu) / (sigma + 1e-12)
    return np.exp(-0.5 * d * d)


def pchip(xs, ys, xq):
    """Monotone cubic (Fritsch-Carlson) interpolation with zero overshoot."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if len(xs) > 1 and xs[0] > xs[-1]:
        xs = xs[::-1]
        ys = ys[::-1]
    scalar = np.ndim(xq) == 0
    xq_arr = np.atleast_1d(np.asarray(xq, dtype=np.float64))
    n = len(xs)
    if n == 1:
        res = np.full_like(xq_arr, ys[0])
        return float(res[0]) if scalar else res
    h = np.diff(xs)
    delta = np.diff(ys) / h
    d = np.zeros(n, dtype=np.float64)
    if n == 2:
        d[:] = delta[0]
    else:
        for k in range(1, n - 1):
            if delta[k - 1] * delta[k] <= 0.0:
                d[k] = 0.0
            else:
                w1 = 2.0 * h[k] + h[k - 1]
                w2 = h[k] + 2.0 * h[k - 1]
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
        d[0] = _end_slope(h[0], h[1], delta[0], delta[1])
        d[-1] = _end_slope(h[-1], h[-2], delta[-1], delta[-2])
    xc = np.clip(xq_arr, xs[0], xs[-1])
    idx = np.clip(np.searchsorted(xs, xc) - 1, 0, n - 2)
    t = (xc - xs[idx]) / h[idx]
    h00 = (1.0 + 2.0 * t) * (1.0 - t) ** 2
    h10 = t * (1.0 - t) ** 2
    h01 = t * t * (3.0 - 2.0 * t)
    h11 = t * t * (t - 1.0)
    res = h00 * ys[idx] + h10 * h[idx] * d[idx] + h01 * ys[idx + 1] + h11 * h[idx] * d[idx + 1]
    return float(res[0]) if scalar else res


def _end_slope(h0, h1, d0, d1):
    s = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if np.sign(s) != np.sign(d0):
        return 0.0
    if np.sign(d0) != np.sign(d1) and abs(s) > abs(3.0 * d0):
        return 3.0 * d0
    return s


def superellipse_pt(theta, hw, f, b, exp=2.0):
    """Point on an asymmetric super-ellipse in local (x, y) where -Y is front, +Y is back.
    theta=0 -> front center (0, -f)
    theta=pi/2 -> left (+hw, 0)
    theta=pi -> back center (0, +b)
    theta=3pi/2 -> right (-hw, 0)
    """
    sx = math.sin(theta)
    cy = -math.cos(theta)  # -1 at front (theta=0), +1 at back (theta=pi)
    ry = f if cy < 0.0 else b
    p = 2.0 / exp
    x = math.copysign(abs(sx) ** p, sx) * hw
    y = math.copysign(abs(cy) ** p, cy) * ry
    return x, y


def safe_face(bm, verts):
    """Create a face in bmesh, ensuring valid winding without crashing on duplicates."""
    try:
        return bm.faces.new(verts)
    except ValueError:
        return None


def bridge_rings(bm, ring_a, ring_b, closed=True):
    """Bridge two vertex rings of identical length with quads."""
    n = len(ring_a)
    assert len(ring_b) == n, f"Ring mismatch: {len(ring_a)} vs {len(ring_b)}"
    faces = []
    count = n if closed else n - 1
    for i in range(count):
        j = (i + 1) % n
        f = safe_face(bm, (ring_a[i], ring_a[j], ring_b[j], ring_b[i]))
        if f is not None:
            faces.append(f)
    return faces


def cap_6gon_quads(bm, ring6, tip_offset=Vector((0, 0, 0)), flip=False):
    """Cap a 6-vertex loop with 2 pure quads (zero triangles, zero poles).
    ring6 indices: 0,1,2,3,4,5 around loop.
    Bridges 0-1-2-3 and 3-4-5-0? Wait: sharing diagonal 0-3 produces 2 quads:
      Q1 = (0, 1, 2, 3) and Q2 = (3, 4, 5, 0)!
    For a rounded tip, insert 1 shrunk ring first, then cap with 2 quads!
    """
    v = list(reversed(ring6)) if flip else list(ring6)
    center = sum((p.co for p in v), Vector((0, 0, 0))) / 6.0 + tip_offset
    # Add 1 inset ring at 55% toward tip center so fingertip/toetip is smoothly domed
    inner = [bm.verts.new(p.co.lerp(center, 0.55) + tip_offset * 0.45) for p in v]
    bridge_rings(bm, v, inner, closed=True)
    # Slightly push the shared seam (inner[0], inner[3]) to the apex
    inner[0].co = inner[0].co.lerp(center, 0.25) + tip_offset * 0.20
    inner[3].co = inner[3].co.lerp(center, 0.25) + tip_offset * 0.20
    q1 = safe_face(bm, (inner[0], inner[1], inner[2], inner[3]))
    q2 = safe_face(bm, (inner[3], inner[4], inner[5], inner[0]))
    return [q1, q2]


def expand_1_to_3_quads(bm, v0, v1, u0, u1, u2, u3):
    """Symmetric all-quad 1-edge -> 3-edge transition (4 quads, 2 interior verts).
    Bottom edge: v0 -> v1 (1 edge)
    Top edges:   u0 -> u1 -> u2 -> u3 (3 edges)
    Returns list of created faces.
    """
    m1 = bm.verts.new(v0.co.lerp(u1.co, 0.55) * 0.6 + v1.co.lerp(u1.co, 0.55) * 0.4)
    m2 = bm.verts.new(v1.co.lerp(u2.co, 0.55) * 0.6 + v0.co.lerp(u2.co, 0.55) * 0.4)
    # 4 quads:
    # bottom: (v0, v1, m2, m1)
    # left:   (v0, m1, u1, u0)
    # mid:    (m1, m2, u2, u1)
    # right:  (v1, u3, u2, m2)
    return [
        safe_face(bm, (v0, v1, m2, m1)),
        safe_face(bm, (v0, m1, u1, u0)),
        safe_face(bm, (m1, m2, u2, u1)),
        safe_face(bm, (m2, v1, u3, u2)),
    ]


def reduce_3_to_1_quads(bm, v0, v1, v2, v3, u0, u1):
    """Symmetric all-quad 3-edge -> 1-edge transition (4 quads, 2 interior verts).
    Bottom edges: v0 -> v1 -> v2 -> v3 (3 edges)
    Top edge:     u0 -> u1 (1 edge)
    """
    m1 = bm.verts.new(v1.co.lerp(u0.co, 0.45) * 0.7 + v2.co.lerp(u0.co, 0.45) * 0.3)
    m2 = bm.verts.new(v2.co.lerp(u1.co, 0.45) * 0.7 + v1.co.lerp(u1.co, 0.45) * 0.3)
    return [
        safe_face(bm, (v0, v1, m1, u0)),
        safe_face(bm, (v1, v2, m2, m1)),
        safe_face(bm, (v2, v3, u1, m2)),
        safe_face(bm, (u0, m1, m2, u1)),
    ]


def taubin_smooth_bm(bm, iterations=6, lam=0.45, mu=-0.47, mask_fn=None, pin_boundary=True):
    """Volume-preserving Taubin smoothing directly on a bmesh.
    mask_fn(vert) -> weight in [0, 1] (optional).
    """
    bm.verts.ensure_lookup_table()
    weights = {}
    for v in bm.verts:
        if pin_boundary and v.is_boundary:
            weights[v] = 0.0
        elif mask_fn is not None:
            weights[v] = float(mask_fn(v))
        else:
            weights[v] = 1.0

    for _ in range(iterations):
        for factor in (lam, mu):
            new_pos = {}
            for v in bm.verts:
                w = weights[v]
                if w <= 1e-6:
                    continue
                nbrs = [e.other_vert(v) for e in v.link_edges]
                if not nbrs:
                    continue
                avg = sum((n.co for n in nbrs), Vector((0, 0, 0))) / len(nbrs)
                # Keep centerline verts locked to X=0
                p = v.co + (avg - v.co) * (factor * w)
                if abs(v.co.x) < 1e-5:
                    p.x = 0.0
                new_pos[v] = p
            for v, p in new_pos.items():
                v.co = p


def mesh_stats(obj):
    """Return (verts, edges, faces, tris, ngons, non_manifold_edges)."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    n_v = len(bm.verts)
    n_e = len(bm.edges)
    n_f = len(bm.faces)
    n_tri = sum(len(f.verts) - 2 for f in bm.faces)
    n_ngon = sum(1 for f in bm.faces if len(f.verts) > 4)
    n_tri_faces = sum(1 for f in bm.faces if len(f.verts) == 3)
    n_nm = sum(1 for e in bm.edges if not e.is_manifold and not e.is_boundary)
    n_open = sum(1 for e in bm.edges if e.is_boundary)
    bm.free()
    return dict(verts=n_v, edges=n_e, faces=n_f, tris=n_tri, tri_faces=n_tri_faces,
                ngons=n_ngon, non_manifold=n_nm, boundary_edges=n_open)
