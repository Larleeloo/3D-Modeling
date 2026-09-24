"""Long, soft wavy hair: strand hair (Blender hair curves) over a mesh underlayer.

1. Guides - ~600 paths grown from roots on the scalp: they start along the
   hair flow (swept back from the forehead, away from a slight side part),
   bend under gravity, are pushed out of the body so they rest on the head,
   shoulders and back, and are routed behind the pointed ears - except a few
   temple locks that fall just in front of the ears. Strands that
   start further "upstream" float a little higher so they lie on top.
2. Locks - guides are grouped into locks (Voronoi cells on the scalp). Each
   lock shares one soft S-wave (wavelength, phase, amplitude) with a slight
   3D twist, so neighbouring strands wave together as in the reference. The
   waves start below ear level; the top of the head stays smooth.
3. Strands - every guide spawns child strands that fan out from the root,
   spread through the lengths and gather again towards the tips (clumping),
   with small individual variation. They are written to a Curves object.
   Roots are sunk into the scalp and taper, so the hairline stays soft.
4. Underlayer - the guides are also swept into flat ribbons (mesh) in a
   darker tone, lowered a little beneath the strands, which gives them a
   dense backing and a mesh fallback. A scalp cap that thins out towards
   the hairline covers the skin between the roots.
"""
import math

import bmesh
import bpy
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
_EAR_BOXES_BUILT = [(np.array([0.084, 0.038, 1.614]), np.array([0.032, 0.036, 0.078]))]
EAR_BOXES = list(_EAR_BOXES_BUILT)

WAVE_START_Z = 1.575        # waves begin below about ear level
WAVELENGTH = (0.110, 0.150)  # per lock, metres
AMPLITUDE = (0.016, 0.026)   # per lock, metres (grows a little towards the tips)
GUIDES_PER_LOCK = 8
STRAND_RADIUS = 0.00032            # full strand radius (reached just after the root)
STRAND_POINTS = 24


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


def _push_around_ears(p, in_front=False):
    for c, r in EAR_BOXES:
        if in_front:  # a tighter box in front: the ear's front edge, not the whole ear
            r = r * [1.0, 0.55, 1.0]
        for sx in (1, -1):
            cc = c * [sx, 1, 1]
            q = (p - cc) / r
            if np.dot(q, q) < 1.0 and abs(p[0]) > 0.055:
                # slide backwards (+y), or forwards for temple locks, until
                # outside the ear volume
                need = math.sqrt(max(1.0 - q[0] ** 2 - q[2] ** 2, 0.0))
                p = p.copy()
                if in_front:
                    p[1] = min(p[1], cc[1] - need * r[1])
                else:
                    p[1] = max(p[1], cc[1] + need * r[1])
    return p


# ---------------------------------------------------------------------------
# Guides
# ---------------------------------------------------------------------------
def grow_strand(bvh, root, normal, side, el, rs, length, clearance, kind="back"):
    """Grow one guide path. `clearance` is the height it floats above the body
    once away from the root (upstream guides float higher so they lie on top).
    kind: "back" (swept back), "front" (over the front of the shoulder, from
    behind the ear) or "temple" (falls just in front of the ear)."""
    n_seg = 56
    seg = length / n_seg
    back_sweep = np.array([side * 0.30, 0.92, 0.22])
    fall = np.array([side * 0.40, 0.35, -0.9])
    k = smoothstep(5.0, 30.0, el)
    d0 = back_sweep * k + fall * (1 - k)
    if kind == "front":
        d0 = np.array([side * 0.55, -0.22, -0.80])
    elif kind == "temple":
        d0 = np.array([side * 0.30, 0.12, -0.95])
    d0 = d0 - normal * np.dot(d0, normal)
    d = d0 / (np.linalg.norm(d0) + 1e-9)
    p = root - normal * 0.002  # bury the root end in the scalp
    pts = [p.copy()]
    for i in range(n_seg):
        # lie flat on the scalp near the root, gain volume further down
        cl = 0.0015 + (clearance - 0.0015) * smoothstep(0.04, 0.30, i / n_seg)
        grav = 0.10 + 0.9 * smoothstep(0.0, 0.35, i / n_seg)
        d = d + np.array([0, 0, -1.0]) * grav * 0.35
        if kind == "front":
            d = d + np.array([side * 0.02, -0.035, 0.0])
        elif kind == "temple":
            d = d + np.array([side * 0.015, -0.01, 0.0])
        d /= np.linalg.norm(d)
        q = p + d * seg
        q = _push_around_ears(q, in_front=(kind == "temple"))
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


def surface_frames(bvh, pts):
    """Tangent, side (across the hair, along the body surface) and outward normal."""
    T = L.tangents(pts)
    S = np.zeros_like(pts)
    N = np.zeros_like(pts)
    for i, p in enumerate(pts):
        _, nor, _, _ = bvh.find_nearest(Vector(p))
        n = np.array(nor) if nor is not None else np.array([0, 1.0, 0])
        n = n - T[i] * np.dot(n, T[i])
        n /= np.linalg.norm(n) + 1e-9
        N[i] = n
        S[i] = np.cross(T[i], n)
    return T, S, N


def arc_length(pts):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def add_volume(bvh, pts, clearance, rs):
    """Let the lengths fan out and lift away from the back below the neck, so
    the hair falls as a full mass across the shoulder blades (reference back view)."""
    out = pts.copy()
    w = smoothstep(1.47, 1.28, pts[:, 2])            # 0 above the neck -> 1 by the shoulder blades
    horiz = pts[:, :2] - np.array([0.0, 0.03])
    horiz /= np.linalg.norm(horiz, axis=1)[:, None] + 1e-9
    spread = 0.030 * rs.uniform(0.7, 1.2)
    out[:, 0] += horiz[:, 0] * spread * w * (0.6 + 0.4 * np.abs(horiz[:, 0]))
    out[:, 1] += horiz[:, 1] * spread * w * 0.6
    for i in range(len(out)):
        out[i], _ = _push_out(bvh, out[i], clearance)
    return out


def wave_guide(bvh, pts, lock, clearance):
    """Soft S-wave shared by every guide of a lock, starting below ear level."""
    s = arc_length(pts)
    below = np.nonzero(pts[:, 2] < WAVE_START_Z)[0]
    s0 = s[below[0]] if len(below) else s[-1]
    _, S, N = surface_frames(bvh, pts)
    ramp = smoothstep(s0 - 0.02, s0 + 0.07, s) * (1.0 + 0.35 * np.clip((s - s0) / 0.4, 0, 1))
    ang = 2 * np.pi * (s - s0) / lock["wavelength"] + lock["phase"]
    a = lock["amplitude"] * ramp
    out = pts + S * (a * np.sin(ang))[:, None] + N * (0.22 * a * (1 + np.cos(ang)))[:, None]
    for i in range(len(out)):
        out[i], _ = _push_out(bvh, out[i], clearance)
    return out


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


def make_locks(dirs, rs):
    n_locks = max(8, len(dirs) // GUIDES_PER_LOCK)
    centres = dirs[rs.choice(len(dirs), n_locks, replace=False)]
    ids = np.argmax(dirs @ centres.T, axis=1)
    locks = [dict(phase=rs.uniform(0, 2 * np.pi), wavelength=rs.uniform(*WAVELENGTH),
                  amplitude=rs.uniform(*AMPLITUDE)) for _ in range(n_locks)]
    return ids, locks


def grow_guides(bvh, settings, rs):
    roots = scalp_roots(bvh, settings.hair_clumps)
    dirs = np.array([d for _, _, d in roots])
    # "upstream" roots (front hairline / crown) lie on top of the hair they pass over
    az_all, el_all = _az_el(dirs)
    ups = el_all / 90.0 + 0.6 * np.cos(np.radians(az_all))
    rank = np.argsort(np.argsort(ups)) / max(len(ups) - 1, 1)
    lock_ids, locks = make_locks(dirs, rs)
    guides = []
    for (root, normal, d), rk, lid in zip(roots, rank, lock_ids):
        az, el = _az_el(d)
        side = 1.0 if root[0] > PART_X else -1.0
        back = abs(az) > 110
        length = rs.uniform(0.56, 0.66) if back else rs.uniform(0.48, 0.60)
        # locks over the front of the shoulders start behind the ears so the
        # pointed ears stay visible as in the reference; a few temple locks
        # come down just in front of the ears and frame the face
        kind = "back"
        if (100 < abs(az) < 135) and el < 20 and rs.random() < 0.45:
            kind = "front"
            length = rs.uniform(0.40, 0.50)
        elif (70 < abs(az) < 96) and el - float(np.interp(abs(az), _HAIRLINE_AZ, _HAIRLINE_EL)) < 9.0 \
                and rs.random() < 0.32:
            kind = "temple"
            length = rs.uniform(0.30, 0.42)
        clearance = 0.003 + 0.010 * rk + rs.uniform(0.0, 0.002)
        pts = grow_strand(bvh, root, normal, side, el, rs, length, clearance, kind)
        pts = add_volume(bvh, pts, clearance, rs)
        pts = wave_guide(bvh, pts, locks[lid], clearance)
        pts, _ = L.smooth_path(pts, 60)
        near_line = el - float(np.interp(abs(az), _HAIRLINE_AZ, _HAIRLINE_EL)) < 12.0
        guides.append(dict(pts=pts, clearance=clearance, near_line=near_line, lock=lid))
    return guides


# ---------------------------------------------------------------------------
# Strands
# ---------------------------------------------------------------------------
def _resample(pts, n, frac=1.0, start=0.0):
    s = arc_length(pts)
    sq = np.linspace(start, s[-1] * frac, n)
    return np.stack([np.interp(sq, s, pts[:, k]) for k in range(3)], axis=1)


def make_strands(bvh, guides, per_guide, rs):
    """Child strands around each guide: fan out, then clump towards the tips.

    Roots are spread sideways over the scalp and sunk into it, so the strands
    grow out of the skin instead of starting as a blunt brush; along the
    hairline some strands start a little further back for a soft edge. On top
    of the head the strands stay close to the guide (sleek), below ear level
    they may also spread outwards for volume."""
    strands = []
    for g in guides:
        P = g["pts"]
        _, S, N = surface_frames(bvh, P)
        t = np.linspace(0, 1, len(P))
        spread = L.pchip([0, 0.08, 0.3, 0.65, 1.0], [0.0055, 0.0065, 0.011, 0.012, 0.0055], t)
        lift = smoothstep(0.0, 0.08, t) * (1.0 - 0.75 * smoothstep(WAVE_START_Z - 0.05, WAVE_START_Z + 0.02, P[:, 2]))
        for _ in range(per_guide):
            r = math.sqrt(rs.random())
            ang = rs.uniform(0, 2 * np.pi)
            a = r * math.cos(ang)
            b = r * math.sin(ang)
            b = 0.35 * b + 0.25 * abs(b)          # mostly spread sideways, a little outward
            wobble_s = rs.uniform(0.0008, 0.0025) * np.sin(2 * np.pi * t * rs.uniform(1.5, 3.5) + rs.uniform(0, 6.3))
            wobble_n = rs.uniform(0.0005, 0.0015) * np.sin(2 * np.pi * t * rs.uniform(1.5, 3.5) + rs.uniform(0, 6.3))
            off = S * (a * spread + wobble_s * t)[:, None] + N * ((b * spread + wobble_n * t) * lift)[:, None]
            start = rs.uniform(0.0, 0.018) if g["near_line"] else 0.0
            strands.append(_resample(P + off, STRAND_POINTS, rs.uniform(0.86, 1.0), start))
    out = []
    for c in strands:
        loc, nor, _, _ = bvh.find_nearest(Vector(c[0]))
        if loc is not None:                       # root sits just under the skin
            c[0] = np.array(loc) - np.array(nor) * 0.0008
        for i in range(1, len(c)):                # keep strands out of the body
            c[i], _ = _push_out(bvh, c[i], 0.0015)
        out.append(c)
    return out


def build_strand_curves(name, strands, mat, col):
    cv = bpy.data.hair_curves.new(name)
    n = len(strands)
    k = STRAND_POINTS
    cv.add_curves([k] * n)
    pos = np.concatenate(strands).astype(np.float32)
    cv.position_data.foreach_set("vector", pos.ravel())
    rad = cv.attributes.get("radius") or cv.attributes.new("radius", "FLOAT", "POINT")
    # fine where the strand leaves the skin, full just after, thinning to the tip
    taper = STRAND_RADIUS * L.pchip([0, 0.05, 0.14, 0.6, 1.0], [0.25, 0.75, 1.0, 0.8, 0.28], np.linspace(0, 1, k))
    rad.data.foreach_set("value", np.tile(taper, n).astype(np.float32))
    cv.materials.append(mat)
    obj = bpy.data.objects.new(name, cv)
    col.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# Mesh underlayer and scalp
# ---------------------------------------------------------------------------
def sink_path(bvh, pts, depth=0.006):
    """Lower a guide path towards the body (by up to `depth`), so the mesh
    underlayer stays beneath the strands instead of poking through them."""
    out = pts.copy()
    for i, p in enumerate(pts):
        loc, nor, _, _ = bvh.find_nearest(Vector(p))
        if loc is None:
            continue
        loc, nor = np.array(loc), np.array(nor)
        h = float(np.dot(p - loc, nor))
        out[i] = p - nor * min(max(h - 0.0012, 0.0), depth, 0.5 * max(h, 0.0))
    return out


def ribbon_mesh(bvh, pts, width, thick):
    _, X, Y = surface_frames(bvh, pts)   # X across the hair, Y away from the body
    n = len(pts)
    t = np.linspace(0, 1, n)
    # the root end tapers to a sliver, so it disappears under the strands
    w = L.pchip([0, 0.06, 0.18, 0.6, 0.9, 1.0],
                [width * 0.10, width * 0.55, width, width * 0.95, width * 0.5, width * 0.08], t)
    th = L.pchip([0, 0.06, 0.25, 0.6, 1.0], [thick * 0.05, thick * 0.4, thick, thick * 1.1, thick * 0.3], t)
    sec = {"hw": w, "f": th, "b": th, "e": np.full(n, 2.0), "cx": np.zeros(n), "cy": np.zeros(n)}
    return L.loft(pts, X, Y, sec, ring_n=6, cap_start=True, cap_end=True)


def build_scalp_cap(body_obj, mat, col, offset=0.0035):
    """Hair-coloured shell over the scalp so no skin shows between strands.
    It thins out to lie on the skin at the hairline (no visible ledge)."""
    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    keep = {}
    for v in bm.verts:
        p = np.array(v.co)
        if p[2] < 1.50:
            continue
        d = p - HEAD_CENTER
        d /= np.linalg.norm(d)
        az, el = _az_el(d)
        margin = el - np.interp(abs(az), _HAIRLINE_AZ, _HAIRLINE_EL)
        if margin > -1.5:
            keep[v] = margin
    remove = [f for f in bm.faces if not all(v in keep for v in f.verts)]
    bmesh.ops.delete(bm, geom=remove, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.normal_update()
    for v in bm.verts:
        v.co += v.normal * (0.0004 + (offset - 0.0004) * smoothstep(-1.5, 7.0, keep[v]))
    obj = object_from_bmesh("HairCap", bm, col, material=mat)
    bm.free()
    return obj


def build_hair(bvh, body_obj, settings, mats, col, ear_offset=(0.0, 0.0, 0.0)):
    """mats: dict with 'hair' (strands), 'hair_base' (underlayer / cap).
    ear_offset: how far the (left) ear was moved by hand edits; the strands
    are routed around the moved ears."""
    global EAR_BOXES
    EAR_BOXES = [(c + np.asarray(ear_offset, dtype=np.float64), r) for c, r in _EAR_BOXES_BUILT]
    rs = rng(settings.seed + 11)
    log(f"hair: growing ~{settings.hair_clumps} guides")
    guides = grow_guides(bvh, settings, rs)
    parts = []
    for g in guides:
        width = rs.uniform(0.010, 0.014) if g["near_line"] else rs.uniform(0.014, 0.019)
        parts.append(ribbon_mesh(bvh, sink_path(bvh, g["pts"]), width, width * 0.19))
    verts, faces, off = [], [], 0
    for v, f in parts:
        verts.append(v)
        faces.extend([[i + off for i in face] for face in f])
        off += len(v)
    base = new_mesh_object("HairBase", np.concatenate(verts), faces, col, material=mats["hair_base"])
    cap = build_scalp_cap(body_obj, mats["hair_base"], col)
    log(f"hair: {len(guides)} guides in {len(set(g['lock'] for g in guides))} wavy locks")
    strands = make_strands(bvh, guides, settings.hair_strands_per_guide, rs)
    hair = build_strand_curves("Hair", strands, mats["hair"], col)
    log(f"hair: {len(strands)} strands")
    return hair, base, cap
