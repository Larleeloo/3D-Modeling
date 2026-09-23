"""Procedural 'sculpting': smooth displacement kernels applied to the body mesh.

Breasts, glutes, muscle definition and the facial features are added as
compact-support displacement fields, so they blend into the base surface
without the creases a boolean union would leave. Kernel positions are found
by ray casting onto the current surface, so they follow proportion changes
made in body.py automatically.
"""
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .util import crease_fill, get_co, log, set_co, smoothstep, taubin_smooth, vertex_normals


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _frame(direction, up=(0, 0, 1)):
    """Orthonormal (lateral, up, direction) axes for a kernel."""
    w = _unit(direction)
    u = np.cross(np.asarray(up, dtype=np.float64), w)
    if np.linalg.norm(u) < 1e-6:
        u = np.cross([0, 1.0, 0], w)
    u = _unit(u)
    v = np.cross(w, u)
    return u, v, w


class Sculptor:
    def __init__(self, obj):
        self.obj = obj
        self.me = obj.data
        self.refresh()

    # -- state ---------------------------------------------------------------
    def refresh(self):
        self.co = get_co(self.me)
        self.nor = vertex_normals(self.me)
        faces = [tuple(p.vertices) for p in self.me.polygons]
        self.bvh = BVHTree.FromPolygons([Vector(c) for c in self.co], faces, all_triangles=False)

    def commit(self, smooth_iters=0):
        set_co(self.me, self.co)
        if smooth_iters:
            taubin_smooth(self.me, iterations=smooth_iters)
        self.refresh()

    # -- surface queries ---------------------------------------------------
    def surface(self, origin, direction, fallback=None):
        """First hit from origin along direction (origin should be inside)."""
        hit = self.bvh.ray_cast(Vector(origin), Vector(_unit(direction)), 1.0)
        if hit[0] is None:
            return np.asarray(fallback if fallback is not None else origin, dtype=np.float64)
        return np.array(hit[0])

    def front(self, x, z, y0=0.0):
        return self.surface((x, y0, z), (0, -1, 0))

    def back(self, x, z, y0=0.0):
        return self.surface((x, y0, z), (0, 1, 0))

    # -- kernels -------------------------------------------------------------
    def bump(self, center, direction, radii, amp, power=2.0, along=None, up=(0, 0, 1),
             mask=None, mask_min=0.15, sym=False):
        """Ellipsoidal compact kernel.

        radii: (lateral-, lateral+, down, up, back, front) half extents in the
               kernel frame (direction = 'front').
        along: displacement vector (defaults to the kernel direction);
               the string 'normal' displaces along vertex normals.
        mask:  only affect vertices whose normal faces this way.
        sym:   also apply mirrored across X.
        """
        centers = [(np.asarray(center, dtype=np.float64), _unit(direction))]
        if sym:
            c2 = np.array(center, dtype=np.float64)
            c2[0] *= -1
            d2 = np.array(direction, dtype=np.float64)
            d2[0] *= -1
            centers.append((c2, _unit(d2)))
        for idx, (c, d) in enumerate(centers):
            u, v, w = _frame(d, up)
            rel = self.co - c
            pu, pv, pw = rel @ u, rel @ v, rel @ w
            if idx == 1:  # mirrored side: lateral radii swap
                rl, rr = radii[1], radii[0]
            else:
                rl, rr = radii[0], radii[1]
            ru = np.where(pu < 0, rl, rr)
            rv = np.where(pv < 0, radii[2], radii[3])
            rw = np.where(pw < 0, radii[4], radii[5])
            q = (pu / ru) ** 2 + (pv / rv) ** 2 + (pw / rw) ** 2
            wgt = np.clip(1.0 - q, 0.0, None) ** power
            if mask is not None:
                md = np.array(mask, dtype=np.float64)
                if idx == 1:
                    md[0] *= -1
                md = _unit(md)
                f = np.clip((self.nor @ md - mask_min) / (1.0 - mask_min), 0.0, 1.0)
                wgt = wgt * f
            if along == "normal":
                self.co += (amp * wgt)[:, None] * self.nor
            else:
                a = d if along is None else _unit(along if idx == 0 else np.array(along) * [-1, 1, 1])
                self.co += (amp * wgt)[:, None] * a[None, :]

    def ball(self, center, radius, amp, along="normal", mask=None, sym=False, power=2.0,
             direction=(0, -1, 0)):
        r = radius
        rr = r if np.isscalar(r) else None
        radii = (rr,) * 6 if rr is not None else r
        self.bump(center, direction, radii, amp, power=power, along=along, mask=mask, sym=sym)

    def ridge(self, pts, radii, amps, direction=None, mask=None, power=2.0):
        """Tapered ridge along a polyline; radius/amplitude interpolate per point."""
        pts = np.asarray(pts, dtype=np.float64)
        best_q = np.full(len(self.co), np.inf)
        best_a = np.zeros(len(self.co))
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            ab = b - a
            t = np.clip(((self.co - a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
            closest = a[None, :] + t[:, None] * ab[None, :]
            r = radii[i] + (radii[i + 1] - radii[i]) * t
            q = np.sqrt(np.sum((self.co - closest) ** 2, axis=1)) / r
            upd = q < best_q
            best_q = np.where(upd, q, best_q)
            best_a = np.where(upd, amps[i] + (amps[i + 1] - amps[i]) * t, best_a)
        wgt = np.clip(1.0 - best_q ** 2, 0.0, None) ** power
        if mask is not None:
            md = _unit(mask)
            wgt *= np.clip((self.nor @ md - 0.1) / 0.9, 0.0, 1.0)
        vec = self.nor if direction is None else np.broadcast_to(_unit(direction), self.co.shape)
        self.co += (best_a * wgt)[:, None] * vec

    def ellipsoid_union(self, center, axis, radii, focus=0.030, k_top=0.020, k_side=0.010, k_bottom=0.004,
                        mask=None, up=(0, 0, 1), outward=None, side=0):
        """Merge an ellipsoid into the surface with a soft union.

        axis: the ellipsoid's main direction (where a breast points); radii:
        (along the axis, lateral, vertical). Vertices are pushed along rays from
        a focus point inside the ellipsoid (focus metres behind the centre) out
        onto its surface. The blend width of the smooth-max union depends on the
        ray direction: wide towards the top (a soft slope into the body), tight
        at the bottom (a crisp fold underneath). With `outward`, the bottom fold
        fades into the soft side blend towards that direction. With side=+1/-1
        the form stays on that side of the centre plane (x = 0). Returns
        (apex, frame)."""
        C = np.asarray(center, dtype=np.float64)
        ea = _unit(axis)
        el = _unit(np.cross(np.asarray(up, dtype=np.float64), ea))
        ev = np.cross(ea, el)
        E = np.stack([ea / radii[0], el / radii[1], ev / radii[2]])   # world -> normalized
        F = C - ea * focus
        f = E @ (F - C)
        d = self.co - F
        dist = np.linalg.norm(d, axis=1)
        u = d / np.maximum(dist, 1e-9)[:, None]
        w = u @ E.T
        A = np.einsum("ij,ij->i", w, w)
        B = w @ f
        lam = (-B + np.sqrt(np.maximum(B * B - A * (f @ f - 1.0), 0.0))) / A
        t = lam - dist
        g = u @ ev
        k = np.interp(g, [-1.0, -0.55, -0.1, 0.45, 1.0], [k_bottom, k_bottom, k_side, k_top, k_top])
        if outward is not None:
            o = smoothstep(0.05, 0.55, u @ _unit(outward))
            k = k + (np.maximum(k, k_side) - k) * o
        # cubic smooth maximum of (0, t): continuous in slope and curvature, so
        # the blend leaves no visible seam
        h = np.maximum(k - np.abs(t), 0.0) / k
        push = np.maximum(t, 0.0) + h ** 3 * k / 6.0
        if side:
            push *= smoothstep(-0.004, 0.022, side * self.co[:, 0])
        ok = push > 0
        if mask is not None:
            ok &= (self.nor @ _unit(mask)) > -0.15
        self.co[ok] = F + u[ok] * (dist[ok] + push[ok])[:, None]
        return C + ea * radii[0], (ea, el, ev)

    def groove(self, p0, p1, radius, amp, mask=None, sym=False, power=2.0):
        """Displacement along normals around a line segment (negative = groove)."""
        segs = [(np.asarray(p0, float), np.asarray(p1, float))]
        if sym:
            a, b = np.array(p0, float), np.array(p1, float)
            a[0] *= -1
            b[0] *= -1
            segs.append((a, b))
        for a, b in segs:
            ab = b - a
            t = np.clip(((self.co - a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
            closest = a[None, :] + t[:, None] * ab[None, :]
            dist2 = np.sum((self.co - closest) ** 2, axis=1) / (radius * radius)
            wgt = np.clip(1.0 - dist2, 0.0, None) ** power
            if mask is not None:
                md = _unit(mask)
                wgt *= np.clip((self.nor @ md - 0.1) / 0.9, 0.0, 1.0)
            self.co += (amp * wgt)[:, None] * self.nor


# ---------------------------------------------------------------------------
# Body forms
# ---------------------------------------------------------------------------
def subdivide_region(obj, inside, cuts=1):
    """Subdivide the faces whose vertices all satisfy inside(co) (finer detail)."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    edges = [e for e in bm.edges if inside(e.verts[0].co) and inside(e.verts[1].co)]
    bmesh.ops.subdivide_edges(bm, edges=edges, cuts=cuts, use_grid_fill=True, smooth=0.0)
    bm.to_mesh(me)
    bm.free()
    me.update()


# Breasts (left side, mirrored): a shaped height field over the chest, raised
# along the breast axis - a natural teardrop rather than a ball. The upper pole
# is a long, gently concave slope that fades into the chest (no outline at the
# top), the lower pole is full and round and ends in the fold underneath, the
# outer side fades softly towards the armpit and the inner side rises gently
# from the sternum, so the two sit close together with a soft cleavage. The
# extents and the profile change smoothly over the breast (no seams through
# the nipple). The nipple sits on the axis, low on the mound.
BREAST_BASE = (0.068, 1.253)                  # x, z of the point on the ribcage behind the nipple
BREAST_AXIS = (0.12, -1.0, 0.05)              # ~7 deg outwards, ~3 deg up
BREAST_PROJECTION = 0.056                     # apex in front of the ribcage
BREAST_EXTENT = (0.058, 0.066, 0.060, 0.096)  # inner, outer, below, above the nipple
AREOLA_R, NIPPLE_R, NIPPLE_H = 0.0160, 0.0048, 0.0042

# Glutes (left side, mirrored): full and round, crisp fold underneath.
GLUTE_BASE = (0.058, 0.856)
GLUTE_AXIS = (0.20, 1.0, -0.05)
GLUTE_RADII = (0.052, 0.066, 0.080)
GLUTE_PROJECTION = 0.037


def breast_profile(q, u, v):
    """Height (0..1) of the breast at normalized distance q from the nipple
    (1 = edge of the mound); u / v: lateral (outwards) / vertical offset from
    the nipple in metres. The profile (1 - q^2)^p varies smoothly over the
    breast: full and round below (p ~ 1: a fold at the edge), a long, gently
    concave slope above (p ~ 2.3: no rim), a softer fade towards the armpit."""
    q = np.clip(q, 0.0, 1.0)
    p = 1.05 + 1.25 * smoothstep(-0.035, 0.075, v) + 0.35 * smoothstep(0.005, 0.05, u)
    return (1.0 - q * q) ** p


def _blend(x, lo, hi, width):
    """lo for x << 0, hi for x >> 0, smooth in between."""
    return lo + (hi - lo) * smoothstep(-width, width, x)


def _breasts(s):
    """Breast forms, then areolae and nipples on a locally refined mesh.
    Returns the apex / axis of each breast."""
    out = []
    ri, ro, rb, rt = BREAST_EXTENT
    for sx in (1, -1):
        base = s.front(sx * BREAST_BASE[0], BREAST_BASE[1])
        ea = _unit(np.array(BREAST_AXIS) * [sx, 1, 1])
        el = _unit(np.cross([0.0, 0.0, 1.0], ea))
        if el[0] * sx < 0:
            el = -el                                  # lateral axis points outwards
        ev = np.cross(ea, el)
        if ev[2] < 0:
            ev = -ev
        rel = s.co - base
        u, v, w = rel @ el, rel @ ev, rel @ ea
        un = u / _blend(u, ri, ro, 0.02)
        vn = v / _blend(v, rb, rt, 0.03)
        q = np.sqrt(un * un + vn * vn)
        h = BREAST_PROJECTION * breast_profile(q, u, v)
        # fade out where the chest surface turns away from the breast axis
        k = (q < 1.0) & (w > -0.07) & (w < 0.03)
        k = k * smoothstep(-0.15, 0.35, s.nor @ ea)
        s.co += (h * k)[:, None] * ea
        out.append(dict(apex=base + ea * BREAST_PROJECTION, axis=ea, centre=base + ea * 0.02))
    s.commit(smooth_iters=2)
    # refine around the apex (areola / nipple need ~1.5 mm resolution)
    apexes = [b["apex"] for b in out]
    for r in (0.030, 0.024):
        subdivide_region(s.obj, lambda co, r=r: any((Vector(a) - co).length < r for a in apexes))
    s.refresh()
    for b in out:
        rel = s.co - b["apex"]
        along = rel @ b["axis"]
        radial = np.linalg.norm(rel - along[:, None] * b["axis"], axis=1)
        near = (np.linalg.norm(rel, axis=1) < 0.03) & (s.nor @ b["axis"] > 0.2)
        # areola: a slightly raised soft disc; nipple: a short rounded cylinder
        areola = 0.0007 * smoothstep(AREOLA_R, AREOLA_R * 0.55, radial)
        nipple = NIPPLE_H * smoothstep(NIPPLE_R, NIPPLE_R * 0.45, radial) ** 0.8
        nipple += 0.0008 * smoothstep(NIPPLE_R * 0.8, 0.0, radial)          # rounded tip
        s.co[near] += ((areola + nipple)[near])[:, None] * b["axis"]
        b["apex"] = b["apex"] + b["axis"] * (0.0007 + NIPPLE_H + 0.0008)
    s.commit()
    me = s.me
    co = get_co(me)
    w = np.zeros(len(co))
    for b in out:  # smooth the breast forms, but not the nipples
        d = np.linalg.norm(co - b["centre"], axis=1)
        dn = np.linalg.norm(co - b["apex"], axis=1)
        w = np.maximum(w, smoothstep(0.085, 0.05, d) * smoothstep(0.010, 0.020, dn) * 0.6)
    taubin_smooth(me, iterations=3, weights=w)
    s.refresh()
    return [dict(apex=b["apex"].tolist(), axis=b["axis"].tolist()) for b in out]


def _glutes(s):
    for sx in (1, -1):
        base = s.back(sx * GLUTE_BASE[0], GLUTE_BASE[1])
        axis = np.array(GLUTE_AXIS) * [sx, 1, 1]
        c = base + _unit(axis) * (GLUTE_PROJECTION - GLUTE_RADII[0])
        s.ellipsoid_union(c, axis, GLUTE_RADII, focus=0.035, k_top=0.070, k_side=0.045, k_bottom=0.006,
                          mask=(sx * 0.3, 1, 0), outward=(sx, 0, 0), side=sx)
    s.commit()
    # soften the sacrum, where the two forms meet the lower back
    co = s.co
    w = smoothstep(0.06, 0.02, np.abs(co[:, 0])) * smoothstep(0.06, 0.0, np.abs(co[:, 2] - 0.95)) * (co[:, 1] > 0.03)
    taubin_smooth(s.me, iterations=6, weights=w * 0.8)
    s.refresh()
    s.commit(smooth_iters=1)


def limb_frame(info, s):
    """Point on a limb axis at loft parameter s, with the limb's frame
    (T along the limb, X lateral / outwards, Y to the front)."""
    ss = np.asarray(info["s"])
    i = float(np.interp(s, ss, np.arange(len(ss))))
    i0 = int(np.floor(i))
    i1 = min(i0 + 1, len(ss) - 1)
    t = i - i0
    pts, X, Y = np.asarray(info["pts"]), np.asarray(info["X"]), np.asarray(info["Y"])
    p = pts[i0] * (1 - t) + pts[i1] * t
    T = _unit(pts[min(i1 + 1, len(pts) - 1)] - pts[max(i0 - 1, 0)])
    return p, T, _unit(X[i0] * (1 - t) + X[i1] * t), _unit(Y[i0] * (1 - t) + Y[i1] * t)


def muscle(s, info, t, lateral, front, length, width, amp, power=2.0):
    """Soft muscle mass on a limb (left side, mirrored): a kernel stretched
    along the limb, centred on the surface at loft parameter t in the
    direction lateral * X + front * Y. Negative amp carves a groove."""
    p, T, X, Y = limb_frame(info, t)
    d = _unit(lateral * X + front * Y)
    c = s.surface(p, d)
    s.bump(c, d, (width, width, length, length, 0.05, 0.05), amp, power=power, up=-T, mask=d,
           mask_min=0.2, sym=True)


def contour_line(s, info, a, b, radius, amp):
    """Groove between two muscle groups, from surface point a to b; each is
    (t, lateral, front) on the limb (left side, mirrored)."""
    ends = []
    for t, lat, front in (a, b):
        p, _, X, Y = limb_frame(info, t)
        ends.append(s.surface(p, _unit(lat * X + front * Y)))
    s.groove(ends[0], ends[1], radius, amp, sym=True)


def _limbs(s, rig):
    """Arm and leg muscle forms: soft and feminine, but with definite contours
    (outer and inner silhouettes peak at different heights) and the lines
    between the main muscle groups."""
    arm, leg = rig["arm_L"], rig["leg_L"]
    # arm: biceps (front), triceps (back), forearm extensors / brachioradialis
    # (outer front), flexors (inner), elbow point and crease
    muscle(s, arm, 0.36, -0.15, 1.0, 0.055, 0.022, 0.0038)
    muscle(s, arm, 0.29, 0.25, -1.0, 0.065, 0.026, 0.0036)
    muscle(s, arm, 0.64, 0.75, 0.55, 0.055, 0.020, 0.0034)
    muscle(s, arm, 0.66, -0.85, 0.35, 0.050, 0.019, 0.0026)
    muscle(s, arm, 0.555, 0.0, -1.0, 0.014, 0.012, 0.0016)
    muscle(s, arm, 0.545, 0.0, 1.0, 0.012, 0.020, -0.0012)
    muscle(s, arm, 0.20, 0.9, 0.3, 0.022, 0.026, -0.0014)       # deltoid insertion dip
    muscle(s, arm, 0.33, 0.85, -0.5, 0.050, 0.020, 0.0040)      # outer triceps head (front view contour)
    muscle(s, arm, 0.37, -0.9, 0.2, 0.045, 0.018, 0.0026)       # inner upper arm
    s.commit()
    contour_line(s, arm, (0.10, 0.2, 1.0), (0.24, 0.8, 0.6), 0.008, -0.0010)    # deltoid | biceps
    contour_line(s, arm, (0.26, 1.0, -0.1), (0.46, 1.0, 0.1), 0.007, -0.0008)   # biceps | triceps (outer)
    contour_line(s, arm, (0.60, 0.3, 1.0), (0.80, 0.9, 0.2), 0.007, -0.0008)    # forearm: brachioradialis edge
    # leg: vastus lateralis (outer thigh), rectus femoris (front), adductors
    # (inner thigh), hamstrings, vastus medialis teardrop, knee cap and the
    # hollow behind the knee, both calf heads, shin
    muscle(s, leg, 0.22, 0.85, 0.35, 0.130, 0.042, 0.0058)
    muscle(s, leg, 0.26, 0.05, 1.0, 0.110, 0.032, 0.0028)
    muscle(s, leg, 0.10, -1.0, 0.1, 0.080, 0.040, 0.0026)
    muscle(s, leg, 0.30, 0.1, -1.0, 0.110, 0.040, 0.0030)
    muscle(s, leg, 0.33, 1.0, -0.15, 0.090, 0.014, -0.0014)     # IT band groove
    muscle(s, leg, 0.46, -0.75, 0.65, 0.042, 0.027, 0.0070)
    muscle(s, leg, 0.515, 0.0, 1.0, 0.022, 0.020, 0.0030)
    muscle(s, leg, 0.53, 0.0, -1.0, 0.025, 0.022, -0.0024)
    muscle(s, leg, 0.625, 0.55, -0.85, 0.060, 0.024, 0.0058)
    muscle(s, leg, 0.665, -0.55, -0.85, 0.068, 0.026, 0.0070)
    muscle(s, leg, 0.66, 0.35, 1.0, 0.090, 0.016, 0.0020)       # tibialis anterior
    s.commit()
    contour_line(s, leg, (0.15, 0.35, 0.95), (0.44, -0.85, 0.5), 0.010, -0.0009)  # sartorius line
    contour_line(s, leg, (0.18, 0.55, 0.85), (0.40, 0.45, 0.9), 0.008, -0.0007)   # rectus | vastus lateralis
    contour_line(s, leg, (0.58, 0.95, 0.3), (0.80, 0.55, 0.85), 0.007, -0.0010)   # shin | calf (outer)
    s.commit(smooth_iters=1)


def sculpt_body(obj, rig):
    log("sculpt: body forms")
    # extra fillets where the thighs come out of the pelvis and where the arms
    # join the shoulders and armpits (no seam lines)
    from .body import SHOULDER
    co = get_co(obj.data)
    w = smoothstep(0.74, 0.80, co[:, 2]) * smoothstep(1.02, 0.94, co[:, 2]) * (np.abs(co[:, 0]) < 0.21)
    for sx in (1, -1):
        d = np.linalg.norm((co - SHOULDER * [sx, 1, 1]) * [1.0, 1.0, 0.8], axis=1)
        w = np.maximum(w, smoothstep(0.100, 0.055, d))
    crease_fill(obj.data, iterations=80, step=0.6, weights=w)
    # round off the shoulder masses where they meet (deltoid, girdle, armpit)
    co = get_co(obj.data)
    ws = np.zeros(len(co))
    for sx in (1, -1):
        d = np.linalg.norm((co - SHOULDER * [sx, 1, 1]) * [1.0, 1.0, 0.8], axis=1)
        ws = np.maximum(ws, smoothstep(0.095, 0.050, d))
    taubin_smooth(obj.data, iterations=22, weights=ws * 0.8)
    # finer mesh over the chest for round breasts
    subdivide_region(obj, lambda co: 1.16 < co.z < 1.36 and abs(co.x) < 0.17 and co.y < 0.0)
    s = Sculptor(obj)
    rig["breasts"] = _breasts(s)
    _glutes(s)

    # Collarbones (soft ridge with a hollow below) and the pit of the neck.
    s.groove(s.front(0.018, 1.432) + [0, 0.004, 0], s.front(0.118, 1.428) + [0, 0.004, 0],
             0.015, 0.0020, mask=(0, -1, 0.3), sym=True)
    s.groove(s.front(0.028, 1.412), s.front(0.105, 1.408), 0.015, -0.0012, mask=(0, -1, 0.3), sym=True)
    s.ball(s.front(0.0, 1.440), 0.017, -0.0024, mask=(0, -1, 0.2))

    # Abdomen: soft and feminine - navel, a faint centre line, a gentle lower
    # belly curve and soft obliques (no hard muscle lines).
    s.ball(s.front(0.0, 1.075), 0.0095, -0.0045, mask=(0, -1, 0))
    s.groove(s.front(0.0, 1.185), s.front(0.0, 1.092), 0.014, -0.0006, mask=(0, -1, 0))
    s.bump(s.front(0.0, 0.990), (0, -1, 0), (0.060, 0.060, 0.050, 0.045, 0.05, 0.05), 0.0030, mask=(0, -1, 0))
    s.groove(s.front(0.080, 1.130), s.front(0.098, 0.985), 0.022, -0.0009, mask=(0.3, -1, 0), sym=True)

    # Back: soft spine groove, shoulder blades, lower back dimples.
    # the spine groove is shallow between the shoulder blades and deepens over
    # the lower back, between the two long columns of the back muscles
    s.ridge([s.back(0.0, 1.370), s.back(0.0, 1.310), s.back(0.0, 1.200)], [0.010, 0.013, 0.013],
            [0.0, -0.0010, -0.0010], mask=(0, 1, 0))
    s.ridge([s.back(0.0, 1.230), s.back(0.0, 1.110), s.back(0.0, 0.990)], [0.016, 0.020, 0.017],
            [-0.0010, -0.0030, -0.0014], mask=(0, 1, 0))
    for sx in (1, -1):
        s.ridge([s.back(sx * 0.030, 1.220), s.back(sx * 0.032, 1.110), s.back(sx * 0.028, 1.000)],
                [0.016, 0.020, 0.016], [0.0, 0.0015, 0.0006], mask=(0, 1, 0))
    s.ball(s.back(0.062, 1.295), 0.050, 0.0022, mask=(0, 1, 0), sym=True)
    s.ball(s.back(0.030, 0.968), 0.013, -0.0014, mask=(0, 1, 0), sym=True)

    s.commit()
    _limbs(s, rig)
    set_co(s.me, s.co)
    w = np.ones(len(s.co))
    for b in rig["breasts"]:  # keep the nipples crisp
        w = np.minimum(w, smoothstep(0.008, 0.018, np.linalg.norm(s.co - np.array(b["apex"]), axis=1)))
    taubin_smooth(s.me, iterations=3, weights=w)
    s.refresh()
    return s
