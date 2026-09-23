"""Face sculpt, eyes, eyelids, ears, eyebrows and skin colour painting."""
import math

import bmesh
import numpy as np
from mathutils import Vector

from . import loft as L
from .sculpt import Sculptor
from .util import get_co, log, new_mesh_object, smoothstep, taubin_smooth

F = (0, -1, 0)
EYE_Z = 1.597
EYE_X = 0.0318
EYE_R = 0.0122
MOUTH_Z = 1.5215


def subdivide_face(obj):
    """Double the resolution of the head/face region for finer features."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)

    def inside(co):
        return co.z > 1.470 and co.y < 0.035

    edges = [e for e in bm.edges if inside(e.verts[0].co) and inside(e.verts[1].co)]
    bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True, smooth=0.0)
    bm.to_mesh(me)
    bm.free()
    me.update()
    co = get_co(me)
    w = smoothstep(1.470, 1.50, co[:, 2]) * smoothstep(0.035, 0.0, co[:, 1])
    taubin_smooth(me, iterations=3, weights=w)


def sculpt_face(obj):
    log("head: face sculpt")
    subdivide_face(obj)
    s = Sculptor(obj)
    # remember the unsculpted eye surface to place the eyeballs
    eye_surface = [s.front(side * EYE_X, EYE_Z) for side in (1, -1)]

    # --- big planes -------------------------------------------------------
    s.bump(s.front(0.0, 1.528), F, (0.030, 0.030, 0.028, 0.024, 0.03, 0.03), 0.0025, mask=F)
    # cheekbones
    s.bump(s.front(0.047, 1.574), (0.55, -1, 0.1), (0.020, 0.022, 0.012, 0.012, 0.03, 0.03), 0.0040,
           mask=(0.6, -1, 0), sym=True)
    # brow ridge + forehead
    s.bump(s.front(0.028, 1.617), F, (0.026, 0.028, 0.008, 0.012, 0.03, 0.03), 0.0028, mask=F, sym=True)
    # eye sockets (the lids are rebuilt around the eyeballs later)
    s.bump(s.front(EYE_X, EYE_Z), F, (0.018, 0.020, 0.012, 0.012, 0.04, 0.04), -0.0080,
           power=1.8, mask=F, mask_min=-0.4, sym=True, up=(0.15, 0, 1))
    s.commit(smooth_iters=1)

    # --- nose ---------------------------------------------------------------
    nose = [s.front(0.0, z) for z in (1.600, 1.588, 1.572, 1.558)]
    s.ridge(nose, [0.0060, 0.0062, 0.0072, 0.0092], [0.0010, 0.0035, 0.0085, 0.0140],
            direction=F, mask=F, power=1.8)
    s.commit(smooth_iters=1)
    s.bump(s.front(0.0, 1.552), (0, -1, -0.45), (0.0085, 0.0085, 0.0070, 0.0085, 0.04, 0.04), 0.0045,
           power=1.8, mask=F)                                                               # tip
    s.bump(s.front(0.0110, 1.5500), (0.35, -1, 0), (0.0055, 0.0065, 0.0055, 0.0065, 0.04, 0.04), 0.0040,
           mask=(0.3, -1, 0), sym=True)                                                      # alae
    s.bump(s.front(0.0058, 1.5450) + [0, 0.003, 0], (0, -0.2, -1), (0.0030, 0.0030, 0.0026, 0.0026, 0.006, 0.006),
           -0.0018, along=(0, 0.2, 1), sym=True)                                             # nostrils
    s.commit(smooth_iters=1)

    # --- mouth --------------------------------------------------------------
    mz = MOUTH_Z
    s.groove(s.front(0.0, 1.543), s.front(0.0, 1.532), 0.0040, -0.0008, mask=F)             # philtrum
    s.bump(s.front(0.0, mz + 0.0052), F, (0.020, 0.020, 0.0045, 0.0045, 0.04, 0.04), 0.0026,
           power=1.6, mask=F)                                                                # upper lip
    s.bump(s.front(0.0042, mz + 0.0072), F, (0.004, 0.004, 0.002, 0.002, 0.04, 0.04), 0.0008,
           mask=F, sym=True)                                                                 # cupid's bow
    s.bump(s.front(0.0, mz - 0.0062), F, (0.0170, 0.0170, 0.0058, 0.0045, 0.04, 0.04), 0.0034,
           power=1.5, mask=F)                                                                # lower lip
    s.groove(s.front(-0.0210, mz), s.front(0.0210, mz), 0.0018, -0.0018, mask=F)             # mouth line
    s.ball(s.front(0.0220, mz), 0.0040, -0.0016, mask=F, sym=True)                           # corners
    s.groove(s.front(-0.011, mz - 0.0140), s.front(0.011, mz - 0.0140), 0.0045, -0.0008, mask=F)
    s.bump(s.front(0.0, 1.494), F, (0.014, 0.014, 0.010, 0.010, 0.04, 0.04), 0.0035, mask=F)  # chin
    s.commit(smooth_iters=1)

    eyes = []
    for side, surf in zip((1, -1), eye_surface):
        eyes.append(surf + np.array([0.0, EYE_R + 0.0005, 0.0]))
    conform_eyelids(s, eyes)
    return s, eyes


def _almond(u, v, side):
    """Signed test for the eye opening; returns >0 inside. u lateral(out), v up."""
    a_in, a_out = 0.0118, 0.0135
    a = np.where(u < 0, a_in, a_out)
    t = np.clip(u / a, -1.0, 1.0)
    tilt = 0.0016 * (u / a_out)  # outer corner higher
    top = 0.0049 * (1 - t * t) ** 0.55 + tilt - 0.0008 * t
    bot = -0.0037 * (1 - t * t) ** 0.8 + tilt
    inside = (np.abs(u) < a) & (v < top) & (v > bot)
    dist_top = top - v
    dist_bot = v - bot
    return inside, np.minimum(dist_top, dist_bot)


def conform_eyelids(s, eyes):
    """Wrap the socket skin onto the eyeball to form lids with an almond opening."""
    co = s.co
    for side, c in zip((1, -1), eyes):
        rel = co - c
        u = rel[:, 0] * side
        v = rel[:, 2]
        w = -rel[:, 1]  # towards the front
        region = ((u / 0.024) ** 2 + (v / 0.018) ** 2)
        cand = (region < 1.0) & (w > -0.004)
        if not np.any(cand):
            continue
        inside, d_edge = _almond(u, v, side)
        r = np.linalg.norm(rel, axis=1)
        lid_th = 0.0017 + 0.0010 * smoothstep(0.0, 0.006, -d_edge)  # thicker away from the margin
        target = np.where(inside, EYE_R - 0.0020, EYE_R + lid_th)
        falloff = np.clip(1.0 - region, 0.0, 1.0) ** 0.6
        # outside the opening only push outward (never dig into brow/cheek)
        new_r = np.where(inside, np.minimum(r, target), r + (target - r) * falloff)
        new_r = np.where(cand, new_r, r)
        scale = np.where(r > 1e-9, new_r / r, 1.0)
        co[:] = c + rel * scale[:, None]
    s.co = co
    s.commit(smooth_iters=0)
    # gentle local smoothing around the eyes
    me = s.me
    cc = get_co(me)
    wgt = np.zeros(len(cc))
    for c in eyes:
        d = np.linalg.norm(cc - c, axis=1)
        wgt = np.maximum(wgt, smoothstep(0.03, 0.018, d) * 0.6)
    taubin_smooth(me, iterations=2, weights=wgt)
    s.refresh()


# ---------------------------------------------------------------------------
# Separate head parts
# ---------------------------------------------------------------------------
def build_eyes(eyes, mat, col):
    objs = []
    for side, c in zip(("L", "R"), eyes):
        v, f = L.ellipsoid((0, 0, 0), (EYE_R, EYE_R, EYE_R), rot=L.rot_xyz(90, 0, 0), n_u=32, n_v=20)
        obj = new_mesh_object(f"Eye.{side}", v, f, col, material=mat)
        obj.location = Vector(c)
        objs.append(obj)
    return objs


def build_ear(side, mat, col):
    """Long pointed tiefling ear: a flattened lofted leaf with a hollow concha."""
    sgn = 1 if side == "L" else -1
    base = np.array([0.064, 0.010, 1.566])
    tip = np.array([0.090, 0.058, 1.648])
    mid = (base + tip) / 2 + np.array([0.010, -0.004, -0.004])
    pts, length = L.smooth_path([base, mid, tip], 34)
    # width axis roughly from the head towards the back, ear plane faces out/front
    normal = np.array([0.88, -0.45, 0.12])
    normal /= np.linalg.norm(normal)
    T = L.tangents(pts)
    Y = normal[None, :] - T * (T @ normal)[:, None]
    Y /= np.linalg.norm(Y, axis=1)[:, None]
    X = np.cross(T, Y)
    s = np.linspace(0, 1, len(pts))
    hw = L.pchip([0, 0.08, 0.30, 0.55, 0.80, 0.93, 1.0], [0.008, 0.013, 0.0150, 0.0125, 0.007, 0.0030, 0.0005], s)
    th = L.pchip([0, 0.5, 1.0], [0.0042, 0.0028, 0.0008], s)
    cx = L.pchip([0, 0.3, 1.0], [-0.004, -0.002, 0.0], s)
    sec = {"hw": hw, "f": th, "b": th, "e": np.full_like(s, 2.2), "cx": cx, "cy": np.zeros_like(s)}
    ring_n = 28
    v, f = L.loft(pts, X, Y, sec, ring_n=ring_n)
    # concha: push the outer-face middle inward, keep a raised rim (helix)
    n_body = len(pts) * ring_n
    th_ang = np.tile(np.linspace(0, 2 * np.pi, ring_n, endpoint=False), len(pts))
    si = np.repeat(s, ring_n)
    front_face = np.sin(th_ang) > 0
    across = np.abs(np.cos(th_ang))
    bowl = (1 - across ** 2) * np.clip(np.sin(np.pi * np.clip((si - 0.05) / 0.7, 0, 1)), 0, 1)
    disp = np.where(front_face, -0.0042 * bowl, 0.0)
    Yr = np.repeat(Y, ring_n, axis=0)
    v[:n_body] += Yr * disp[:, None]
    if sgn < 0:
        v = L.mirror_x(v)
        f = L.flip_faces(f)
    obj = new_mesh_object(f"Ear.{side}", v, f, col, material=mat)
    mod = obj.modifiers.new("Subsurf", "SUBSURF")
    mod.levels = 1
    mod.render_levels = 2
    return obj


def build_eyebrows(sculptor, mat, col):
    verts, faces = [], []
    for side in (1, -1):
        ctrl = [(0.010, 1.6135), (0.022, 1.6180), (0.036, 1.6205), (0.050, 1.6170), (0.058, 1.6105)]
        pts = []
        for x, z in ctrl:
            p = sculptor.front(side * x, z, y0=-0.02)
            pts.append(p)
        path, _ = L.smooth_path(pts, 18)
        widths = L.pchip([0, 0.3, 1.0], [0.0058, 0.0050, 0.0018], np.linspace(0, 1, len(path)))
        base = len(verts)
        for i, p in enumerate(path):
            loc, nor, _, _ = sculptor.bvh.find_nearest(Vector(p))
            n = np.array(nor)
            t = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
            t /= np.linalg.norm(t)
            b = np.cross(n, t)
            b /= np.linalg.norm(b)
            if b[2] < 0:
                b = -b
            c = np.array(loc) + n * 0.0009
            verts += [c - b * widths[i] * 0.5, c + b * widths[i] * 0.5, c + n * 0.0016]
        for i in range(len(path) - 1):
            a, b2 = base + i * 3, base + (i + 1) * 3
            faces += [[a, b2, b2 + 2, a + 2], [a + 2, b2 + 2, b2 + 1, a + 1], [a + 1, b2 + 1, b2, a]]
    return new_mesh_object("Eyebrows", np.array(verts), faces, col, material=mat)


def build_eyelashes(eyes, mat, col):
    """Upper lashes: a thin strip along the upper lid margin, flicked out at the corner."""
    verts, faces = [], []
    a_in, a_out = 0.0118, 0.0135
    for side, c in zip((1, -1), eyes):
        base = len(verts)
        us = np.linspace(-a_in * 0.95, a_out * 0.98, 22)
        for u in us:
            t = u / (a_in if u < 0 else a_out)
            v = 0.0049 * (1 - t * t) ** 0.55 + 0.0016 * (u / a_out) - 0.0008 * t
            r = EYE_R + 0.0019
            w = math.sqrt(max(r * r - u * u - v * v, 1e-8))
            p = np.array(c) + np.array([side * u, -w, v])
            out = (p - np.array(c)) / r
            length = 0.0032 + 0.0022 * max(t, 0.0)
            flick = np.array([side * 0.35 * max(t, 0.0), 0.0, 0.0])
            tip = p + (out * 0.55 + np.array([0, -0.25, 0.75]) + flick) / 1.3 * length
            verts += [p, tip]
        for i in range(len(us) - 1):
            a = base + 2 * i
            faces.append([a, a + 2, a + 3, a + 1])
    return new_mesh_object("Eyelashes", np.array(verts), faces, col, material=mat)


# ---------------------------------------------------------------------------
# Skin colour (vertex colour attribute used by the skin material)
# ---------------------------------------------------------------------------
def paint_skin(obj, eyes, base, lips, dark):
    me = obj.data
    co = get_co(me)
    col = np.tile(np.array(base[:3]), (len(co), 1))

    def blend(mask, rgb):
        m = np.clip(mask, 0, 1)[:, None]
        col[:] = col * (1 - m) + np.array(rgb[:3])[None, :] * m

    # lips
    mz = MOUTH_Z
    rel_x = np.abs(co[:, 0])
    upper = (co[:, 2] > mz) & (co[:, 2] < mz + 0.0095 - 0.004 * (rel_x / 0.021) ** 2)
    lower = (co[:, 2] <= mz) & (co[:, 2] > mz - 0.0115 + 0.005 * (rel_x / 0.018) ** 2)
    lipmask = (upper | lower) & (rel_x < 0.022) & (co[:, 1] < -0.07)
    blend(lipmask * smoothstep(0.022, 0.017, rel_x), lips)
    # darker eyelid margin / lash line and a smoky shadow
    for side, c in zip((1, -1), eyes):
        rel = co - c
        u, v = rel[:, 0] * side, rel[:, 2]
        r = np.linalg.norm(rel, axis=1)
        inside, d_edge = _almond(u, v, side)
        near = (r < EYE_R + 0.004) & (-rel[:, 1] > 0)
        blend(near * smoothstep(0.0032, 0.0, np.abs(d_edge)) * 0.9, dark)
        shadow = smoothstep(0.022, 0.008, np.sqrt((u / 1.2) ** 2 + ((v - 0.004) / 0.9) ** 2)) * (-rel[:, 1] > -0.01)
        blend(shadow * 0.30, dark)
    # warmer, redder extremities
    blush = np.array(lips[:3]) * 0.6 + np.array(base[:3]) * 0.4
    for x, z, r, k in [(0.045, 1.560, 0.020, 0.25), (0.0, 1.553, 0.010, 0.2)]:
        for sx in (1, -1):
            d = np.hypot(co[:, 0] - sx * x, co[:, 2] - z)
            blend(smoothstep(r, 0.0, d) * k * (co[:, 1] < -0.05), blush)
    attr = me.color_attributes.get("SkinColor") or me.color_attributes.new("SkinColor", "FLOAT_COLOR", "POINT")
    rgba = np.concatenate([col, np.ones((len(col), 1))], axis=1).astype(np.float32)
    attr.data.foreach_set("color", rgba.ravel())
    return attr
