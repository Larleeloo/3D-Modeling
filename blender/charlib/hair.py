"""Long wavy hair built from flattened mesh clumps plus a scalp cap.

Each clump is grown from a root on the scalp: it starts along the hair flow
(swept back from the forehead, away from a slight side part), bends under
gravity, and is pushed out of the body so it rests on the head, shoulders and
back. A wave pattern is then layered on and the path is swept into a tapered,
flattened tube. Strands are routed behind the pointed ears.
"""
import math

import bmesh
import numpy as np
from mathutils import Vector

from . import loft as L
from .util import log, new_mesh_object, object_from_bmesh, rng, smoothstep

HEAD_CENTER = np.array([0.0, 0.012, 1.618])
PART_X = 0.012
# hairline elevation (degrees) as a function of |azimuth| from the front
_HAIRLINE_AZ = [0, 30, 60, 90, 115, 145, 180]
_HAIRLINE_EL = [30, 27, 20, 14, -12, -34, -42]
# approximate ear obstacles (centre, radii) - strands are pushed behind them
EAR_BOXES = [(np.array([0.084, 0.038, 1.614]), np.array([0.032, 0.036, 0.078]))]


def _az_el(d):
    az = np.degrees(np.arctan2(d[..., 0], -d[..., 1]))
    el = np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
    return az, el


def _in_hair_region(d):
    az, el = _az_el(d)
    el_min = np.interp(np.abs(az), _HAIRLINE_AZ, _HAIRLINE_EL)
    return el > el_min


def _fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def _push_out(bvh, p, clearance):
    loc, nor, _, dist = bvh.find_nearest(Vector(p))
    if loc is None:
        return p, None
    loc, nor = np.array(loc), np.array(nor)
    d = p - loc
    if np.dot(d, nor) < 0 or dist < clearance:
        return loc + nor * clearance, nor
    return p, nor


def _push_behind_ears(p):
    for c, r in EAR_BOXES:
        for sx in (1, -1):
            cc = c * [sx, 1, 1]
            q = (p - cc) / r
            if np.dot(q, q) < 1.0 and abs(p[0]) > 0.055:
                # slide backwards (+y) until outside the ear volume
                need = math.sqrt(max(1.0 - q[0] ** 2 - q[2] ** 2, 0.0))
                p = p.copy()
                p[1] = max(p[1], cc[1] + need * r[1])
    return p


def grow_strand(bvh, root, normal, side, el, rs, length, clearance, front_lock):
    """Grow one clump path. `clearance` is the height it floats above the body
    once away from the root (upstream strands float higher so they lie on top)."""
    n_seg = 56
    seg = length / n_seg
    # initial flow direction
    back_sweep = np.array([side * 0.22, 0.92, 0.22])
    fall = np.array([side * 0.25, 0.35, -0.9])
    k = smoothstep(5.0, 30.0, el)
    d0 = back_sweep * k + fall * (1 - k)
    if front_lock:
        d0 = np.array([side * 0.55, -0.35, -0.75])
    d0 = d0 - normal * np.dot(d0, normal)
    d = d0 / (np.linalg.norm(d0) + 1e-9)
    p = root - normal * 0.002  # bury the root end in the scalp
    pts = [p.copy()]
    for i in range(n_seg):
        # lie flat on the scalp near the root, gain volume further down
        cl = 0.0015 + (clearance - 0.0015) * smoothstep(0.04, 0.30, i / n_seg)
        grav = 0.10 + 0.9 * smoothstep(0.0, 0.35, i / n_seg)
        d = d + np.array([0, 0, -1.0]) * grav * 0.35
        if front_lock:
            d = d + np.array([side * 0.02, -0.06, 0.0])
        d /= np.linalg.norm(d)
        q = p + d * seg
        q = _push_behind_ears(q)
        q, _ = _push_out(bvh, q, cl + 0.002 * i / n_seg)
        step = q - p
        sl = np.linalg.norm(step)
        if sl > 1e-9:
            d = step / sl
            q = p + d * seg  # keep segment length
            q, _ = _push_out(bvh, q, cl)
        p = q
        pts.append(p.copy())
    return np.array(pts)


def add_waves(bvh, pts, rs, amp=0.017, wavelength=0.15, clearance=0.004):
    n = len(pts)
    seglen = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seglen)])
    T = L.tangents(pts)
    phase = rs.uniform(0, 2 * np.pi)
    wl = wavelength * rs.uniform(0.85, 1.2)
    a = amp * smoothstep(0.10, 0.32, s) * rs.uniform(0.7, 1.15)
    out = pts.copy()
    for i in range(n):
        loc, nor, _, _ = bvh.find_nearest(Vector(pts[i]))
        nrm = np.array(nor) if nor is not None else np.array([0, 1.0, 0])
        side = np.cross(T[i], nrm)
        side /= np.linalg.norm(side) + 1e-9
        w = math.sin(2 * np.pi * s[i] / wl + phase)
        out[i] = pts[i] + side * a[i] * w + nrm * a[i] * 0.35 * abs(w)
        out[i], _ = _push_out(bvh, out[i], clearance)
    return out


def clump_mesh(bvh, pts, width, thick):
    n = len(pts)
    T = L.tangents(pts)
    X = np.zeros_like(pts)
    Y = np.zeros_like(pts)
    for i in range(n):
        loc, nor, _, _ = bvh.find_nearest(Vector(pts[i]))
        nrm = np.array(nor) if nor is not None else np.array([0, 1.0, 0])
        nrm = nrm - T[i] * np.dot(nrm, T[i])
        nrm /= np.linalg.norm(nrm) + 1e-9
        Y[i] = nrm
        X[i] = np.cross(T[i], nrm)
    t = np.linspace(0, 1, n)
    w = L.pchip([0, 0.10, 0.25, 0.6, 0.9, 1.0],
                [width * 0.45, width * 0.80, width, width * 0.95, width * 0.5, width * 0.08], t)
    th = L.pchip([0, 0.10, 0.3, 0.6, 1.0], [thick * 0.25, thick * 0.6, thick, thick * 1.1, thick * 0.3], t)
    sec = {"hw": w, "f": th, "b": th, "e": np.full(n, 2.0), "cx": np.zeros(n), "cy": np.zeros(n)}
    return L.loft(pts, X, Y, sec, ring_n=8, cap_start=True, cap_end=True)


def scalp_roots(bvh, count):
    dirs = _fibonacci_sphere(int(count * 2.2))
    dirs = dirs[_in_hair_region(dirs)]
    roots = []
    for d in dirs:
        hit = bvh.ray_cast(Vector(HEAD_CENTER), Vector(d), 0.3)
        if hit[0] is None:
            continue
        roots.append((np.array(hit[0]), np.array(hit[1]), d))
    return roots


def build_scalp_cap(body_obj, mat, col, offset=0.0035):
    """Hair-coloured shell over the scalp so no skin shows between clumps."""
    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    keep = set()
    for v in bm.verts:
        p = np.array(v.co)
        if p[2] < 1.50:
            continue
        d = p - HEAD_CENTER
        d /= np.linalg.norm(d)
        az, el = _az_el(d)
        if el > np.interp(abs(az), _HAIRLINE_AZ, _HAIRLINE_EL) - 1.5:
            keep.add(v.index)
    remove = [f for f in bm.faces if not all(v.index in keep for v in f.verts)]
    bmesh.ops.delete(bm, geom=remove, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.normal_update()
    for v in bm.verts:
        v.co += v.normal * offset
    obj = object_from_bmesh("HairCap", bm, col, material=mat)
    bm.free()
    return obj


def build_hair(bvh, body_obj, settings, mat, col):
    log(f"hair: growing ~{settings.hair_clumps} clumps")
    rs = rng(settings.seed + 11)
    roots = scalp_roots(bvh, settings.hair_clumps)
    # "upstream" roots (front hairline / crown) must lie on top of the hair they
    # pass over, so clearance follows the rank of an upstream score.
    ups = np.array([_az_el(d)[1] / 90.0 + 0.6 * math.cos(math.radians(_az_el(d)[0])) for _, _, d in roots])
    rank = np.argsort(np.argsort(ups)) / max(len(ups) - 1, 1)
    parts = []
    for (root, normal, d), rk in zip(roots, rank):
        az, el = _az_el(d)
        side = 1.0 if root[0] > PART_X else -1.0
        back = abs(az) > 110
        length = rs.uniform(0.50, 0.60) if back else rs.uniform(0.44, 0.55)
        # locks that fall over the front of the shoulders start behind the ears,
        # so the pointed ears stay visible as in the reference
        front_lock = (100 < abs(az) < 135) and el < 20 and rs.random() < 0.45
        if front_lock:
            length = rs.uniform(0.36, 0.46)
        clearance = 0.003 + 0.010 * rk + rs.uniform(0.0, 0.002)
        pts = grow_strand(bvh, root, normal, side, el, rs, length, clearance, front_lock)
        pts = add_waves(bvh, pts, rs, clearance=clearance)
        pts, _ = L.smooth_path(pts[::3], 40)
        # finer clumps along the hairline, fuller ones behind
        near_line = el - float(np.interp(abs(az), _HAIRLINE_AZ, _HAIRLINE_EL)) < 12.0
        width = rs.uniform(0.010, 0.014) if near_line else rs.uniform(0.014, 0.020)
        v, f = clump_mesh(bvh, pts, width, width * 0.19)
        parts.append((v, f))
    verts, faces = [], []
    off = 0
    for v, f in parts:
        verts.append(v)
        faces.extend([[i + off for i in face] for face in f])
        off += len(v)
    hair = new_mesh_object("Hair", np.concatenate(verts), faces, col, material=mat)
    cap = build_scalp_cap(body_obj, mat, col)
    log(f"hair: {len(parts)} clumps, {len(hair.data.vertices)} verts")
    return hair, cap
