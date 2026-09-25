"""Procedural lofting: smooth profiles, curves, frames and tube/ellipsoid meshes.

A *loft* sweeps a cross-section along a 3D path. Cross-sections are
asymmetric super-ellipses described by:
    hw  half width along the local X axis (lateral)
    f   extent towards local +Y (front)
    b   extent towards local -Y (back)
    e   super-ellipse exponent (2 = ellipse, >2 = boxier)
    cx, cy  centre offsets in the local frame
"""
import math

import numpy as np

SECTION_KEYS = ("hw", "f", "b", "e", "cx", "cy")
SECTION_DEFAULTS = {"hw": 0.05, "f": 0.05, "b": 0.05, "e": 2.0, "cx": 0.0, "cy": 0.0}


# ---------------------------------------------------------------------------
# Interpolation
# ---------------------------------------------------------------------------
def pchip(xs, ys, xq):
    """Monotone cubic (Fritsch-Carlson) interpolation; no overshoot."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    xq = np.asarray(xq, dtype=np.float64)
    n = len(xs)
    if n == 1:
        return np.full_like(xq, ys[0])
    h = np.diff(xs)
    delta = np.diff(ys) / h
    d = np.zeros(n)
    if n == 2:
        d[:] = delta[0]
    else:
        for k in range(1, n - 1):
            if delta[k - 1] * delta[k] <= 0:
                d[k] = 0.0
            else:
                w1 = 2 * h[k] + h[k - 1]
                w2 = h[k] + 2 * h[k - 1]
                d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
        d[0] = _end_slope(h[0], h[1], delta[0], delta[1])
        d[-1] = _end_slope(h[-1], h[-2], delta[-1], delta[-2])
    xq_c = np.clip(xq, xs[0], xs[-1])
    idx = np.clip(np.searchsorted(xs, xq_c) - 1, 0, n - 2)
    t = (xq_c - xs[idx]) / h[idx]
    h00 = (1 + 2 * t) * (1 - t) ** 2
    h10 = t * (1 - t) ** 2
    h01 = t * t * (3 - 2 * t)
    h11 = t * t * (t - 1)
    return h00 * ys[idx] + h10 * h[idx] * d[idx] + h01 * ys[idx + 1] + h11 * h[idx] * d[idx + 1]


def _end_slope(h0, h1, d0, d1):
    s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if np.sign(s) != np.sign(d0):
        return 0.0
    if np.sign(d0) != np.sign(d1) and abs(s) > abs(3 * d0):
        return 3 * d0
    return s


def catmull_rom(points, samples_per_seg=12):
    """Centripetal-ish uniform Catmull-Rom through control points."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 2:
        return p.copy()
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(p[-1])
    return np.array(out)


def resample_polyline(pts, n):
    """Resample a polyline to n points evenly spaced by arc length."""
    pts = np.asarray(pts, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    total = s[-1]
    sq = np.linspace(0, total, n)
    out = np.empty((n, 3))
    for k in range(3):
        out[:, k] = np.interp(sq, s, pts[:, k])
    return out, total


def smooth_path(control_points, n):
    """Smooth curve through control points, resampled evenly. Returns (pts, length)."""
    dense = catmull_rom(control_points, 16)
    return resample_polyline(dense, n)


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------
def _norm(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n[n < 1e-12] = 1.0
    return v / n


def tangents(pts):
    t = np.gradient(pts, axis=0)
    return _norm(t)


def path_frames(pts, lateral_hint, front_hint=None):
    """Rotation-minimising frames along a path.

    Returns (T, X, Y): tangent, lateral axis (initialised from lateral_hint)
    and Y = the remaining axis, flipped to agree with front_hint if given.
    """
    T = tangents(pts)
    n = len(pts)
    X = np.zeros_like(pts)
    x0 = np.asarray(lateral_hint, dtype=np.float64)
    x0 = x0 - T[0] * np.dot(x0, T[0])
    if np.linalg.norm(x0) < 1e-8:
        x0 = np.cross(T[0], [0, 0, 1.0])
    X[0] = x0 / np.linalg.norm(x0)
    for i in range(1, n):
        # double reflection method (Wang et al. 2008)
        v1 = pts[i] - pts[i - 1]
        c1 = np.dot(v1, v1)
        if c1 < 1e-16:
            X[i] = X[i - 1]
            continue
        rL = X[i - 1] - (2 / c1) * np.dot(v1, X[i - 1]) * v1
        tL = T[i - 1] - (2 / c1) * np.dot(v1, T[i - 1]) * v1
        v2 = T[i] - tL
        c2 = np.dot(v2, v2)
        X[i] = rL - (2 / c2) * np.dot(v2, rL) * v2 if c2 > 1e-16 else rL
        X[i] /= np.linalg.norm(X[i])
    Y = np.cross(T, X)
    if front_hint is not None and np.dot(Y[len(Y) // 2], front_hint) < 0:
        Y = -Y
    return T, X, Y


def fixed_frames(pts, lateral, front):
    """Frames that keep X close to a fixed lateral direction (good for limbs)."""
    T = tangents(pts)
    lat = np.asarray(lateral, dtype=np.float64)
    X = lat[None, :] - T * (T @ lat)[:, None]
    X = _norm(X)
    Y = np.cross(T, X)
    if np.dot(Y[len(Y) // 2], front) < 0:
        Y = -Y
    return T, X, Y


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def interp_sections(stations, s_query):
    """stations: list of dicts with key 's' plus section keys. Returns dict of arrays."""
    ss = [st["s"] for st in stations]
    out = {}
    for k in SECTION_KEYS:
        vals = [st.get(k, SECTION_DEFAULTS[k]) for st in stations]
        out[k] = pchip(ss, vals, s_query)
    return out


def section_ring(n, hw, f, b, e=2.0, cx=0.0, cy=0.0):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    px = cx + hw * np.sign(c) * np.abs(c) ** (2.0 / e)
    py = cy + np.where(s >= 0, f, b) * np.sign(s) * np.abs(s) ** (2.0 / e)
    return px, py


# ---------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------
def loft(pts, X, Y, sections, ring_n=32, cap_start=True, cap_end=True):
    """Build a closed tube. sections: dict of arrays (len = len(pts))."""
    m = len(pts)
    verts = []
    for i in range(m):
        px, py = section_ring(ring_n, sections["hw"][i], sections["f"][i], sections["b"][i],
                              sections["e"][i], sections["cx"][i], sections["cy"][i])
        ring = pts[i][None, :] + px[:, None] * X[i][None, :] + py[:, None] * Y[i][None, :]
        verts.append(ring)
    verts = np.concatenate(verts, axis=0)
    faces = []
    for i in range(m - 1):
        a0, b0 = i * ring_n, (i + 1) * ring_n
        for j in range(ring_n):
            j1 = (j + 1) % ring_n
            faces.append([a0 + j, a0 + j1, b0 + j1, b0 + j])
    extra = []
    if cap_start:
        c = len(verts) + len(extra)
        extra.append(verts[:ring_n].mean(axis=0))
        for j in range(ring_n):
            faces.append([c, (j + 1) % ring_n, j])
    if cap_end:
        c = len(verts) + len(extra)
        base = (m - 1) * ring_n
        extra.append(verts[base:base + ring_n].mean(axis=0))
        for j in range(ring_n):
            faces.append([c, base + j, base + (j + 1) % ring_n])
    if extra:
        verts = np.vstack([verts, np.array(extra)])
    return verts, faces


def loft_stations(control_points, stations, n_rings=40, ring_n=32, lateral=(1, 0, 0),
                  front=(0, -1, 0), fixed=True, caps=(True, True), offset=0.0):
    """Convenience: smooth path through control points + interpolated stations."""
    pts, length = smooth_path(control_points, n_rings)
    if fixed:
        _, X, Y = fixed_frames(pts, lateral, front)
    else:
        _, X, Y = path_frames(pts, lateral, front)
    s = np.linspace(0, 1, n_rings)
    sec = interp_sections(stations, s)
    if offset:
        for k in ("hw", "f", "b"):
            sec[k] = sec[k] + offset
    v, f = loft(pts, X, Y, sec, ring_n, caps[0], caps[1])
    return v, f, {"pts": pts, "X": X, "Y": Y, "s": s, "length": length, "sec": sec}


def tube(pts, radii, ring_n=12, lateral_hint=(1, 0, 0), flatten=None, caps=(True, True),
         X=None, Y=None):
    """Tube with circular (or flattened) section of per-point radius."""
    pts = np.asarray(pts, dtype=np.float64)
    radii = np.broadcast_to(np.asarray(radii, dtype=np.float64), (len(pts),))
    if X is None or Y is None:
        _, X, Y = path_frames(pts, lateral_hint)
    fl = np.ones(len(pts)) if flatten is None else np.broadcast_to(np.asarray(flatten, dtype=np.float64), (len(pts),))
    sec = {"hw": radii, "f": radii * fl, "b": radii * fl,
           "e": np.full(len(pts), 2.0), "cx": np.zeros(len(pts)), "cy": np.zeros(len(pts))}
    return loft(pts, X, Y, sec, ring_n, caps[0], caps[1])


def ellipsoid(center, radii, rot=None, n_u=24, n_v=16):
    """UV ellipsoid. rot: 3x3 matrix (numpy or mathutils) applied before translation."""
    cu = np.linspace(0, 2 * np.pi, n_u, endpoint=False)
    cv = np.linspace(0, np.pi, n_v + 1)[1:-1]
    verts = [[0, 0, -1]]
    for v in cv:
        z = -math.cos(v)
        r = math.sin(v)
        for u in cu:
            verts.append([r * math.cos(u), r * math.sin(u), z])
    verts.append([0, 0, 1])
    verts = np.array(verts) * np.asarray(radii)[None, :]
    if rot is not None:
        verts = verts @ np.asarray(rot, dtype=np.float64).T
    verts += np.asarray(center)[None, :]
    faces = []
    top = len(verts) - 1
    for j in range(n_u):
        faces.append([0, 1 + (j + 1) % n_u, 1 + j])
    for i in range(len(cv) - 1):
        a, b = 1 + i * n_u, 1 + (i + 1) * n_u
        for j in range(n_u):
            j1 = (j + 1) % n_u
            faces.append([a + j, a + j1, b + j1, b + j])
    last = 1 + (len(cv) - 1) * n_u
    for j in range(n_u):
        faces.append([top, last + j, last + (j + 1) % n_u])
    return verts, faces


def rot_xyz(rx=0.0, ry=0.0, rz=0.0):
    """Rotation matrix from Euler XYZ degrees."""
    ax, ay, az = map(math.radians, (rx, ry, rz))
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rxm = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rym = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rzm = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rzm @ rym @ rxm


def rot_align(a, b):
    """Rotation matrix taking unit vector a onto unit vector b."""
    a = np.asarray(a, dtype=np.float64) / np.linalg.norm(a)
    b = np.asarray(b, dtype=np.float64) / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        axis = np.cross(a, [1, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def grid_faces(rows, cols, wrap=False):
    faces = []
    cmax = cols if wrap else cols - 1
    for r in range(rows - 1):
        for c in range(cmax):
            c1 = (c + 1) % cols
            faces.append([r * cols + c, r * cols + c1, (r + 1) * cols + c1, (r + 1) * cols + c])
    return faces


def mirror_x(verts):
    v = np.array(verts, dtype=np.float64)
    v[:, 0] *= -1
    return v


def flip_faces(faces):
    return [list(reversed(f)) for f in faces]
