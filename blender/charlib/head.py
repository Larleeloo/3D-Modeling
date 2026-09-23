"""Face sculpt, eyes, eyelids, ears, eyebrows, lashes and skin colour painting.

The skull and neck masses come from skull.py; this module carves and adds
the facial features on top of them with displacement kernels (see
sculpt.Sculptor). Feature heights and widths were measured from the
reference sheet (front and profile views) and scaled to the model:

    chin 1.495 | mouth 1.534 | nose base 1.551 | nose tip 1.558
    eyes 1.593 | brow peak 1.624 | hairline ~1.662 | crown 1.708
"""
import math

import bmesh
import numpy as np
from mathutils import Vector

from . import loft as L
from .sculpt import Sculptor
from .util import crease_fill, get_co, log, new_mesh_object, smoothstep, taubin_smooth

F = (0, -1, 0)

EYE_Z = 1.593
EYE_X = 0.0325         # eye centres; inner corners sit ~37 mm apart
EYE_R = 0.0150         # stylised, slightly large eyeball so the whole almond opens
IRIS_R = 0.0063        # iris ~ 0.43 of the eye opening width, as in the reference
PUPIL_R = 0.0022
MOUTH_Z = 1.5340
MOUTH_HALF = 0.0215    # mouth width ~ 0.30 of the face width
NOSE_TIP_Z = 1.5580
NOSE_BASE_Z = 1.5510

# Eye opening (almond) in eye-local coordinates: u lateral (outward), v up
ALMOND_IN = 0.0135     # centre -> inner corner
ALMOND_OUT = 0.0160    # centre -> outer corner
ALMOND_TOP = 0.0049    # upper lid crosses the top of the iris (hooded, sultry look)
ALMOND_BOT = 0.0040
CAT_TILT = 0.0030      # outer corner raised (upturned "cat" eyes)


# Nose as a height field in front of the face: projection along the midline
# (z -> metres forward) and the half width that projection falls off over.
# Straight, slim bridge; the tip is the fullest, roundest part and turns up a
# little; the underside slopes back to the lip.
NOSE_PROFILE = ([1.5490, 1.5515, 1.5545, 1.5575, 1.5610, 1.5680, 1.5800, 1.5950, 1.6070, 1.6140],
                [0.0000, 0.0050, 0.0155, 0.0195, 0.0184, 0.0142, 0.0090, 0.0038, 0.0008, 0.0000])
NOSE_WIDTH = ([1.5490, 1.5540, 1.5590, 1.5670, 1.5800, 1.5950, 1.6070, 1.6140],
              [0.0115, 0.0112, 0.0102, 0.0088, 0.0076, 0.0070, 0.0084, 0.0096])
ALA = (0.0098, 0.0062, 0.0050, 0.0058)   # wing centre x, half width, half height, height


def nose_height(x, z):
    inside = (z > NOSE_PROFILE[0][0]) & (z < NOSE_PROFILE[0][-1])
    zc = np.clip(z, NOSE_PROFILE[0][0], NOSE_PROFILE[0][-1])
    hm = L.pchip(*NOSE_PROFILE, zc) * inside
    t = np.clip(np.abs(x) / L.pchip(*NOSE_WIDTH, zc), 0.0, 1.0)
    h = hm * (1.0 - t * t) ** 2
    q = ((np.abs(x) - ALA[0]) / ALA[1]) ** 2 + ((z - NOSE_BASE_Z - 0.0035) / ALA[2]) ** 2
    return np.maximum(h, ALA[3] * np.clip(1.0 - q, 0.0, 1.0) ** 1.5)


def lip_upper_border(x):
    """Height of the upper lip's border above the mouth line (cupid's bow)."""
    return L.pchip([0, 0.0045, 0.013, MOUTH_HALF], [0.0070, 0.0080, 0.0060, 0.0012], np.abs(x))


def lip_lower_border(x):
    return L.pchip([0, 0.008, 0.016, MOUTH_HALF], [-0.0110, -0.0100, -0.0068, 0.0005], np.abs(x))


def mouth_line(x):
    """The mouth line lifts slightly towards the corners."""
    return L.pchip([0, 0.012, MOUTH_HALF], [0.0, 0.0002, 0.0011], np.abs(x))


def subdivide_face(obj):
    """Double the resolution of the head/face region for finer features."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)

    def inside(co):
        return co.z > 1.470 and co.y < 0.040

    # fill the junctions between the skull masses (temple / cheek / jaw) first
    co = get_co(me)
    head_w = smoothstep(1.47, 1.50, co[:, 2]) * smoothstep(0.06, 0.03, co[:, 1])
    bm.free()
    crease_fill(me, iterations=60, step=0.6, weights=head_w)
    bm = bmesh.new()
    bm.from_mesh(me)
    edges = [e for e in bm.edges if inside(e.verts[0].co) and inside(e.verts[1].co)]
    bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True, smooth=0.0)
    bm.to_mesh(me)
    bm.free()
    me.update()
    co = get_co(me)
    w = smoothstep(1.470, 1.50, co[:, 2]) * smoothstep(0.040, 0.0, co[:, 1])
    taubin_smooth(me, iterations=6, weights=w)


def subdivide_detail(obj, eyes):
    """Double the resolution again (~0.8 mm) around the eyes and the mouth."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    cs = [np.array(c) for c in eyes]

    def inside(co):
        p = np.array(co)
        if any(np.linalg.norm(p - c) < 0.029 and p[1] < c[1] for c in cs):
            return True
        return (abs(p[0]) < 0.034 and MOUTH_Z - 0.022 < p[2] < NOSE_TIP_Z + 0.012 and p[1] < -0.05)

    edges = [e for e in bm.edges if inside(e.verts[0].co) and inside(e.verts[1].co)]
    bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True, smooth=0.0)
    bm.to_mesh(me)
    bm.free()
    me.update()


def lid_curves(u):
    """Upper and lower lid heights (v) for lateral offsets u (outward positive)."""
    a = np.where(u < 0, ALMOND_IN, ALMOND_OUT)
    t = np.clip(u / a, -1.0, 1.0)
    tilt = CAT_TILT * (u / ALMOND_OUT)
    # upper lid peaks slightly towards the inner side, lower lid is flatter
    top = ALMOND_TOP * (1 - t * t) ** 0.55 + tilt - 0.0009 * t
    bot = -ALMOND_BOT * (1 - t * t) ** 0.85 + tilt * 0.8
    return top, bot


def _almond(u, v, side=1):
    """Inside test for the eye opening plus distance (v units) to the nearest lid."""
    a = np.where(u < 0, ALMOND_IN, ALMOND_OUT)
    top, bot = lid_curves(u)
    inside = (np.abs(u) < a) & (v < top) & (v > bot)
    return inside, np.minimum(top - v, v - bot)


def sculpt_face(obj):
    log("head: face sculpt")
    subdivide_face(obj)
    s = Sculptor(obj)
    # unsculpted eye surface decides the eyeball depth
    eye_surface = [s.front(side * EYE_X, EYE_Z) for side in (1, -1)]
    eyes = [surf + np.array([0.0, EYE_R + 0.0003, 0.0]) for surf in eye_surface]
    subdivide_detail(obj, eyes)
    s.refresh()

    # --- brow, temples, cheeks ----------------------------------------------------
    s.bump(s.front(0.030, 1.621), F, (0.024, 0.030, 0.007, 0.012, 0.03, 0.03), 0.0024, mask=F, sym=True)
    s.bump(s.front(0.0, 1.620), F, (0.012, 0.012, 0.010, 0.014, 0.03, 0.03), 0.0012, mask=F)  # glabella
    # high, defined cheekbones: the zygoma under the outer eye, running back
    # towards the ear, and a soft rounded "apple" under the eye
    s.bump(s.front(0.052, 1.574), (0.7, -1, 0.1), (0.018, 0.024, 0.011, 0.010, 0.03, 0.03), 0.0024,
           mask=(0.6, -1, 0), sym=True)
    s.bump(s.front(0.034, 1.566), F, (0.014, 0.014, 0.010, 0.009, 0.03, 0.03), 0.0010, mask=F, sym=True)
    s.commit()
    # broad, shallow hollow below the cheekbone so the cheek turns in towards
    # the jaw instead of puffing out
    for sx in (1, -1):
        c = surface_out(s, sx * 0.049, -0.026, 1.550)
        s.bump(c, (sx * 0.8, -1, 0), (0.020, 0.020, 0.011, 0.012, 0.03, 0.03), -0.0017, along="normal",
               mask=(sx * 0.8, -1, 0), mask_min=0.0)
    s.commit(smooth_iters=2)
    # shallow eye sockets; the face mask already sets the eyes back under the
    # brow, and conform_eyelids wraps the lids onto the eyeballs (a deep carve
    # here would stretch the lid mesh and open the eyes too wide)
    s.bump(s.front(EYE_X, EYE_Z), F, (0.020, 0.022, 0.013, 0.015, 0.04, 0.04), -0.0022,
           power=2.0, mask=F, mask_min=-0.4, sym=True, up=(0.2, 0, 1))
    s.commit(smooth_iters=1)

    # --- nose: slim straight bridge, round slightly upturned tip, tucked wings -----
    front = (s.co[:, 1] < -0.05) & (s.nor @ np.array(F) > 0.2)
    s.co[:, 1] -= nose_height(s.co[:, 0], s.co[:, 2]) * front
    s.commit(smooth_iters=1)
    for sx in (1, -1):  # soft crease where the wings meet the cheek
        crease = [s.front(sx * x, z) for x, z in ((0.0112, NOSE_BASE_Z + 0.0095), (0.0160, NOSE_BASE_Z + 0.0055),
                                                  (0.0165, NOSE_BASE_Z + 0.0010), (0.0128, NOSE_BASE_Z - 0.0022))]
        s.ridge(crease, [0.0016] * 4, [-0.0004, -0.0007, -0.0007, -0.0004], mask=F)
    s.commit()
    # nostrils: only dent the underside of the nose, invisible from the front
    s.bump(s.front(0.0050, NOSE_BASE_Z + 0.0025) + [0, 0.004, 0], (0, 0, -1),
           (0.0026, 0.0026, 0.0030, 0.0030, 0.004, 0.004), -0.0014, along="normal", mask=(0, 0.1, -1),
           mask_min=0.3, sym=True)
    s.commit(smooth_iters=1)

    # --- mouth: philtrum columns, cupid's bow, tubercle, two-lobed lower lip -----------
    mz, hw = MOUTH_Z, MOUTH_HALF
    s.groove(s.front(0.0, NOSE_BASE_Z - 0.001), s.front(0.0, mz + 0.0072), 0.0030, -0.0007, mask=F)
    for sx in (1, -1):  # philtral columns
        s.ridge([s.front(sx * 0.0034, NOSE_BASE_Z - 0.001), s.front(sx * 0.0046, mz + 0.0078)],
                [0.0016, 0.0018], [0.0003, 0.0005], direction=F, mask=F)
    xs = np.array([-hw, -0.0140, -0.0045, 0.0, 0.0045, 0.0140, hw])
    up_z = mz + 0.62 * lip_upper_border(xs) + 0.38 * mouth_line(xs)
    s.ridge([s.front(x, z) for x, z in zip(xs, up_z)], [0.0026, 0.0034, 0.0036, 0.0036, 0.0036, 0.0034, 0.0026],
            [0.0000, 0.0016, 0.0023, 0.0021, 0.0023, 0.0016, 0.0000], direction=F, mask=F, power=1.6)
    s.bump(s.front(0.0, mz + 0.0022), F, (0.0040, 0.0040, 0.0022, 0.0026, 0.04, 0.04), 0.0009, mask=F)  # tubercle
    xl = np.array([-hw, -0.0120, 0.0, 0.0120, hw])
    lo_z = mz + 0.55 * lip_lower_border(xl) + 0.45 * mouth_line(xl)
    s.ridge([s.front(x, z) for x, z in zip(xl, lo_z)], [0.0028, 0.0056, 0.0062, 0.0056, 0.0028],
            [0.0000, 0.0029, 0.0034, 0.0029, 0.0000], direction=F, mask=F, power=1.5)
    s.bump(s.front(0.0060, mz - 0.0055), F, (0.0060, 0.0060, 0.0040, 0.0040, 0.04, 0.04), 0.0007,
           mask=F, sym=True)                                                                  # lower lip lobes
    s.commit()
    # crisp vermilion border ("white roll") along the upper lip
    xb = np.linspace(-hw, hw, 15)
    s.ridge([s.front(x, mz + lip_upper_border(x)) for x in xb], [0.0011] * len(xb), [0.00035] * len(xb),
            mask=F, power=2.0)
    # mouth line curving up into the corners, small dents beside the corners
    xm = np.linspace(-hw, hw, 9)
    s.ridge([s.front(x, mz + mouth_line(x)) for x in xm], [0.0015] * len(xm), [-0.0018] * len(xm), mask=F)
    s.ball(s.front(hw + 0.0016, mz + 0.0013), 0.0036, -0.0009, mask=F, sym=True)
    s.groove(s.front(-0.010, mz - 0.0150), s.front(0.010, mz - 0.0150), 0.0050, -0.0008, mask=F)  # sulcus
    s.commit(smooth_iters=1)

    # --- chin and jaw line -------------------------------------------------------------
    # chin pad pushed forward and up, so the small chin points up at the front
    s.bump(s.front(0.0, 1.5055), (0, -1, 0.55), (0.0105, 0.0105, 0.0085, 0.0080, 0.03, 0.03), 0.0040,
           power=1.6, mask=(0, -1, -0.3))
    # crisp jaw line from the chin to just under the ear lobe, with a slight
    # undercut below it so the edge reads against the neck
    from .skull import JAW_ANGLE, RAMUS_TOP
    for sx in (1, -1):
        jaw = [(0.012, -0.068, 1.5015), (0.024, -0.047, 1.5070), (0.037, -0.020, 1.5185),
               (JAW_ANGLE[0], JAW_ANGLE[1], JAW_ANGLE[2]), (RAMUS_TOP[0] - 0.001, RAMUS_TOP[1] - 0.004, 1.556)]
        edge = [surface_out(s, sx * x, y, z) for x, y, z in jaw]
        s.ridge(edge, [0.0070, 0.0080, 0.0085, 0.0085, 0.0070], [0.0006, 0.0010, 0.0011, 0.0010, 0.0003])
    s.commit(smooth_iters=1)

    conform_eyelids(s, eyes)
    return s, eyes


def surface_out(s, x, y, z, direction=None):
    """Surface point near (x, y, z): cast from inside the head outwards (sideways
    and to the front by default)."""
    p = np.array([x, y, z], dtype=np.float64)
    if direction is None:
        d = np.array([x, min(y, 0.0) - 0.010, 0.0])
        d /= np.linalg.norm(d) + 1e-9
    else:
        d = np.asarray(direction, dtype=np.float64)
    hit = s.surface(p - d * 0.03, d, fallback=p)
    return hit if np.linalg.norm(hit - p) < 0.02 else p


def conform_eyelids(s, eyes):
    """Wrap the socket skin onto the eyeball to form lids with an almond opening,
    then add the upper-lid crease."""
    co = s.co
    for side, c in zip((1, -1), eyes):
        rel = co - c
        u = rel[:, 0] * side
        v = rel[:, 2]
        w = -rel[:, 1]  # towards the front
        region = ((u / 0.026) ** 2 + ((v - 0.001) / 0.019) ** 2)
        cand = (region < 1.0) & (w > -0.004)
        if not np.any(cand):
            continue
        inside, d_edge = _almond(u, v, side)
        r = np.linalg.norm(rel, axis=1)
        lid_th = 0.0017 + 0.0012 * smoothstep(0.0, 0.006, -d_edge)
        target = np.where(inside, EYE_R - 0.0020, EYE_R + lid_th)
        # full effect on the lids only (up to ~3.5 mm from the opening), fading
        # out smoothly so the cheek under the eye keeps its own shape (no bags,
        # no ring-shaped crease where the wrap ends)
        falloff = smoothstep(0.0100, 0.0035, -d_edge) * smoothstep(1.0, 0.4, region)
        new_r = np.where(inside, np.minimum(r, target), r + (target - r) * falloff)
        new_r = np.where(cand, new_r, r)
        scale = np.where(r > 1e-9, new_r / r, 1.0)
        co[:] = c + rel * scale[:, None]
    s.co = co
    s.commit(smooth_iters=0)
    # upper-lid crease: a shallow groove following the upper lid, ~4 mm above it
    for side, c in zip((1, -1), eyes):
        us = np.linspace(-ALMOND_IN * 0.8, ALMOND_OUT * 1.05, 9)
        top, _ = lid_curves(us)
        pts = [s.surface(c + np.array([side * u, 0.0, v + 0.0048]), F) for u, v in zip(us, top)]
        s.ridge(pts, [0.0022] * len(pts), [-0.0006] * len(pts), mask=F)
    s.commit()
    me = s.me
    cc = get_co(me)
    wgt = np.zeros(len(cc))
    for c in eyes:
        d = np.linalg.norm(cc - c, axis=1)
        # smooth the lids' surroundings but keep the lid margins crisp
        wgt = np.maximum(wgt, smoothstep(0.03, 0.020, d) * smoothstep(EYE_R + 0.002, EYE_R + 0.006, d) * 0.5)
    taubin_smooth(me, iterations=2, weights=wgt)
    s.refresh()


# ---------------------------------------------------------------------------
# Separate head parts
# ---------------------------------------------------------------------------
def eyeball_mesh(n_u=48):
    """Sphere of radius EYE_R around the gaze axis (-Y) with rings on the pupil
    and iris edges. Returns verts, faces and a part index per face
    (0 sclera, 1 iris, 2 pupil)."""
    tp, ti = math.asin(PUPIL_R / EYE_R), math.asin(IRIS_R / EYE_R)
    rings = np.concatenate([np.linspace(0, tp, 4)[1:], np.linspace(tp, ti, 6)[1:],
                            np.linspace(ti, np.pi, 22)[1:-1]])
    phi = np.linspace(0, 2 * np.pi, n_u, endpoint=False)
    verts = [(0.0, -EYE_R, 0.0)]
    for th in rings:
        r = EYE_R * math.sin(th)
        verts += [(r * math.cos(p), -EYE_R * math.cos(th), r * math.sin(p)) for p in phi]
    verts.append((0.0, EYE_R, 0.0))
    faces, part = [], []

    def kind(th):
        return 2 if th < tp else (1 if th < ti else 0)

    for j in range(n_u):
        faces.append([0, 1 + j, 1 + (j + 1) % n_u])
        part.append(kind(rings[0] / 2))
    for i in range(len(rings) - 1):
        a, b = 1 + i * n_u, 1 + (i + 1) * n_u
        for j in range(n_u):
            j1 = (j + 1) % n_u
            faces.append([a + j, b + j, b + j1, a + j1])
            part.append(kind((rings[i] + rings[i + 1]) / 2))
    last, top = 1 + (len(rings) - 1) * n_u, len(verts) - 1
    for j in range(n_u):
        faces.append([top, last + (j + 1) % n_u, last + j])
        part.append(0)
    return np.array(verts), faces, np.array(part)


def build_eyes(eyes, mats, col):
    """mats: (sclera, iris, pupil) materials. All three share the procedural
    eye shader; the separate slots only give the Solid viewport its colours."""
    v, f, part = eyeball_mesh()
    objs = []
    for side, c in zip(("L", "R"), eyes):
        obj = new_mesh_object(f"Eye.{side}", v, f, col, material=mats[0])
        for m in mats[1:]:
            obj.data.materials.append(m)
        obj.data.polygons.foreach_set("material_index", part.astype(np.int32))
        for poly in obj.data.polygons:
            poly.use_smooth = True
        obj.location = Vector(c)
        objs.append(obj)
    return objs


def build_ear(side, mat, col):
    """Long pointed tiefling ear: a flattened lofted leaf with a hollow concha.

    From the lobe at mouth/nose level it sweeps up, back and outward so the
    tip reaches above the brow, as in the reference front and profile views.
    """
    sgn = 1 if side == "L" else -1
    base = np.array([0.063, 0.020, 1.546])
    tip = np.array([0.116, 0.056, 1.674])
    mid = (base + tip) / 2 + np.array([0.004, -0.006, -0.004])
    pts, length = L.smooth_path([base, mid, tip], 40)
    # ear plane faces out and to the front
    normal = np.array([0.76, -0.58, 0.28])
    normal /= np.linalg.norm(normal)
    T = L.tangents(pts)
    Y = normal[None, :] - T * (T @ normal)[:, None]
    Y /= np.linalg.norm(Y, axis=1)[:, None]
    X = np.cross(T, Y)
    s = np.linspace(0, 1, len(pts))
    hw = L.pchip([0, 0.06, 0.25, 0.50, 0.75, 0.92, 1.0], [0.008, 0.013, 0.0155, 0.0135, 0.008, 0.0032, 0.0005], s)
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
    bowl = (1 - across ** 2) * np.clip(np.sin(np.pi * np.clip((si - 0.04) / 0.62, 0, 1)), 0, 1)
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


# brow centre line (x, z): straight, thick inner third rising to a peak at ~2/3
BROW_CTRL = [(0.010, 1.6115), (0.021, 1.6160), (0.033, 1.6210), (0.045, 1.6235), (0.055, 1.6195),
             (0.064, 1.6120)]
BROW_WIDTH = ([0, 0.25, 0.6, 1.0], [0.0068, 0.0062, 0.0052, 0.0018])


def build_eyebrows(sculptor, mat, col):
    verts, faces = [], []
    for side in (1, -1):
        pts = [sculptor.front(side * x, z, y0=-0.02) for x, z in BROW_CTRL]
        path, _ = L.smooth_path(pts, 22)
        widths = L.pchip(BROW_WIDTH[0], BROW_WIDTH[1], np.linspace(0, 1, len(path)))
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
    """Upper lashes along the lid margin, longer and flicked out at the outer corner."""
    verts, faces = [], []
    for side, c in zip((1, -1), eyes):
        base = len(verts)
        us = np.linspace(-ALMOND_IN * 0.95, ALMOND_OUT * 1.02, 26)
        tops, _ = lid_curves(us)
        for u, v in zip(us, tops):
            t = u / (ALMOND_IN if u < 0 else ALMOND_OUT)
            r = EYE_R + 0.0019
            w = math.sqrt(max(r * r - u * u - v * v, 1e-8))
            p = np.array(c) + np.array([side * u, -w, v])
            out = (p - np.array(c)) / r
            length = 0.0042 + 0.0034 * max(t, 0.0)
            flick = np.array([side * 0.45 * max(t, 0.0), 0.0, 0.0])
            tip = p + (out * 0.55 + np.array([0, -0.25, 0.75]) + flick) / 1.3 * length
            verts += [p, tip]
        for i in range(len(us) - 1):
            a = base + 2 * i
            faces.append([a, a + 2, a + 3, a + 1])
    return new_mesh_object("Eyelashes", np.array(verts), faces, col, material=mat)


# ---------------------------------------------------------------------------
# Skin colour (vertex colour attribute used by the skin material)
# ---------------------------------------------------------------------------
def paint_skin(obj, eyes, base, lips, dark, lip_material=None, breasts=None, areola_material=None):
    """Paint the SkinColor / Gloss vertex colours. With `lip_material` /
    `areola_material` the lip and areola faces also get their own material
    slot (same shader), so those colours show in the Solid viewport too.
    breasts: [{apex, axis}] from sculpt.sculpt_body."""
    me = obj.data
    co = get_co(me)
    col = np.tile(np.array(base[:3]), (len(co), 1))

    def blend(mask, rgb):
        m = np.clip(mask, 0, 1)[:, None]
        col[:] = col * (1 - m) + np.array(rgb[:3])[None, :] * m

    # lips: soft-edged fill of the sculpted lip outline, darker towards the mouth
    # line, a touch lighter at the border; a separate "Gloss" attribute drives
    # the lips' lower roughness in the skin shader
    mz = MOUTH_Z
    x, dz = co[:, 0], co[:, 2] - mz
    up, lo, ml = lip_upper_border(x), lip_lower_border(x), mouth_line(x)
    inside = np.where(dz > ml, up - dz, dz - lo)            # metres inside the lip outline
    front = (co[:, 1] < -0.07) & (np.abs(x) < MOUTH_HALF + 0.002)
    lipmask = smoothstep(-0.0005, 0.0009, inside) * front
    lip_rgb = np.array(lips[:3])
    blend(lipmask, lip_rgb)
    inner = smoothstep(0.0022, 0.0, np.abs(dz - ml)) * lipmask
    blend(inner * 0.55, lip_rgb * 0.62)
    blend(smoothstep(0.0012, 0.0, np.abs(dz - ml)) * front * smoothstep(MOUTH_HALF + 0.003, MOUTH_HALF - 0.004,
                                                                       np.abs(x)), (0.22, 0.06, 0.06))
    rim = smoothstep(0.0012, 0.0, np.abs(inside)) * front
    blend(rim * 0.25, np.array(base[:3]) * 0.5 + lip_rgb * 0.5)
    gloss = lipmask * (1.0 - 0.6 * inner)
    # lash line, winged liner and a smoky lid shadow
    for side, c in zip((1, -1), eyes):
        rel = co - c
        u, v = rel[:, 0] * side, rel[:, 2]
        r = np.linalg.norm(rel, axis=1)
        front = -rel[:, 1] > 0
        near = (r < EYE_R + 0.0045) & front
        _, d_edge = _almond(u, v, side)
        top, _ = lid_curves(u)
        upper_margin = near & (np.abs(v - top) < 0.0034) & (u > -ALMOND_IN) & (u < ALMOND_OUT)
        blend(upper_margin * smoothstep(0.0034, 0.0006, np.abs(v - top)), dark)
        blend(near * smoothstep(0.0020, 0.0, np.abs(d_edge)) * 0.6, dark)
        # wing: continues the upper lid line up and out past the outer corner
        wu = u - ALMOND_OUT
        wing_v = CAT_TILT + wu * 0.45
        wing = front & (wu > -0.003) & (wu < 0.0095) & (np.abs(v - wing_v) < 0.0020 * (1 - wu / 0.0095))
        blend(wing * 0.95, dark)
        # soft shadow on the upper lid only (no dark circles under the eye)
        shadow = smoothstep(0.016, 0.006, np.sqrt((u / 1.25) ** 2 + ((v - 0.006) / 0.8) ** 2))
        blend(shadow * smoothstep(-0.001, 0.004, v) * (-rel[:, 1] > -0.01) * 0.2, dark)
    # areolae and nipples: deeper rose, with a soft edge
    areola_mask = np.zeros(len(co))
    for b in breasts or []:
        apex, axis = np.array(b["apex"]), np.array(b["axis"])
        rel = co - apex
        along = rel @ axis
        radial = np.linalg.norm(rel - along[:, None] * axis, axis=1)
        near = (along > -0.02) & (np.linalg.norm(rel, axis=1) < 0.03)
        m = smoothstep(0.0170, 0.0138, radial) * near
        areola_mask = np.maximum(areola_mask, m)
        blend(m, np.array(base[:3]) * np.array([0.80, 0.56, 0.58]))
        blend(smoothstep(0.0052, 0.0036, radial) * near * 0.6, np.array(base[:3]) * np.array([0.70, 0.46, 0.49]))
    # blush over the cheekbones and a touch on the nose tip (redder, not darker)
    blush = np.array(base[:3]) * np.array([1.0, 0.72, 0.74])
    for x, z, r, k in [(0.047, 1.567, 0.022, 0.28), (0.0, NOSE_TIP_Z, 0.010, 0.2)]:
        for sx in (1, -1):
            d = np.hypot(co[:, 0] - sx * x, co[:, 2] - z)
            blend(smoothstep(r, 0.0, d) * k * (co[:, 1] < -0.05), blush)
    attr = me.color_attributes.get("SkinColor") or me.color_attributes.new("SkinColor", "FLOAT_COLOR", "POINT")
    rgba = np.concatenate([col, np.ones((len(col), 1))], axis=1).astype(np.float32)
    attr.data.foreach_set("color", rgba.ravel())
    g = me.color_attributes.get("Gloss") or me.color_attributes.new("Gloss", "FLOAT_COLOR", "POINT")
    g.data.foreach_set("color", np.repeat(np.clip(gloss, 0, 1)[:, None], 4, axis=1).astype(np.float32).ravel())
    me.color_attributes.active_color = attr
    for mat, mask in ((lip_material, lipmask), (areola_material, areola_mask)):
        if mat is None:
            continue
        if mat.name not in me.materials:
            me.materials.append(mat)
        slot = list(me.materials).index(mat)
        idx = np.zeros(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("material_index", idx)
        for poly in me.polygons:
            if np.mean(mask[list(poly.vertices)]) > 0.5:
                idx[poly.index] = slot
        me.polygons.foreach_set("material_index", idx)
    return attr
