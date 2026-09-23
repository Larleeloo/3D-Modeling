"""Procedural 'sculpting': smooth displacement kernels applied to the body mesh.

Breasts, glutes, muscle definition and the facial features are added as
compact-support displacement fields, so they blend into the base surface
without the creases a boolean union would leave. Kernel positions are found
by ray casting onto the current surface, so they follow proportion changes
made in body.py automatically.
"""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .util import get_co, log, set_co, taubin_smooth, vertex_normals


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
def sculpt_body(obj, rig):
    log("sculpt: body forms")
    s = Sculptor(obj)

    # Breasts: soft base plus a rounder core, lifted with a fuller lower pole.
    c = s.front(0.086, 1.248)
    s.bump(c + [0, 0.02, 0], (0.30, -1.0, -0.10), (0.085, 0.095, 0.070, 0.115, 0.25, 0.25),
           0.030, power=2.0, mask=(0.2, -1, 0), mask_min=-0.3, sym=True)
    s.bump(c + [0, 0.02, -0.006], (0.26, -1.0, -0.12), (0.066, 0.074, 0.054, 0.088, 0.25, 0.25),
           0.042, power=1.6, mask=(0.2, -1, 0), mask_min=-0.3, sym=True)
    s.commit(smooth_iters=3)

    # Glutes: round, with a crisper lower fold.
    c = s.back(0.080, 0.866)
    s.bump(c + [0, -0.02, 0], (0.18, 1.0, -0.10), (0.090, 0.100, 0.070, 0.115, 0.25, 0.25),
           0.026, power=2.0, mask=(0.15, 1, 0), mask_min=-0.3, sym=True)
    s.bump(c + [0, -0.02, -0.010], (0.18, 1.0, -0.15), (0.075, 0.085, 0.058, 0.090, 0.25, 0.25),
           0.016, power=2.0, mask=(0.15, 1, 0), mask_min=-0.3, sym=True)
    # hip shelf / upper outer thigh
    c = s.surface((0.10, 0.02, 0.84), (1, 0, 0))
    s.bump(c, (1, 0.2, 0), (0.07, 0.07, 0.09, 0.06, 0.05, 0.05), 0.008, mask=(1, 0, 0), sym=True)
    s.commit(smooth_iters=3)

    # Collarbones (soft ridge with a hollow above/below).
    s.groove(s.front(0.018, 1.430) + [0, 0.004, 0], s.front(0.120, 1.424) + [0, 0.004, 0],
             0.016, 0.0022, mask=(0, -1, 0.3), sym=True)
    s.groove(s.front(0.025, 1.408), s.front(0.110, 1.402), 0.016, -0.0014, mask=(0, -1, 0.3), sym=True)
    s.ball(s.front(0.0, 1.440), 0.018, -0.0025, mask=(0, -1, 0.2))

    # Abdomen: navel, linea alba, gentle six-pack hints, obliques.
    s.ball(s.front(0.0, 1.030), 0.010, -0.0045, mask=(0, -1, 0))
    s.groove(s.front(0.0, 1.170), s.front(0.0, 1.045), 0.016, -0.0014, mask=(0, -1, 0))
    for z in (1.150, 1.105, 1.062):
        s.groove(s.front(0.010, z), s.front(0.058, z - 0.004), 0.013, -0.0004, mask=(0, -1, 0), sym=True)
    s.groove(s.front(0.082, 1.120), s.front(0.100, 0.960), 0.022, -0.0016, mask=(0.3, -1, 0), sym=True)

    # Back: spine groove, shoulder blades, lower back dimples.
    s.groove(s.back(0.0, 1.370), s.back(0.0, 0.990), 0.020, -0.0022, mask=(0, 1, 0))
    s.ball(s.back(0.065, 1.300), 0.055, 0.003, mask=(0, 1, 0), sym=True)
    s.ball(s.back(0.030, 0.965), 0.014, -0.0015, mask=(0, 1, 0), sym=True)

    # Knees and shins.
    for side in (1, -1):
        knee = rig["leg_L"]["pts"][int(0.535 * (len(rig["leg_L"]["pts"]) - 1))] * [side, 1, 1]
        kc = s.surface(knee, (0, -1, 0))
        s.ball(kc + [0, 0.004, 0.004], 0.030, 0.004, mask=(0, -1, 0))
        s.ball(kc + [0, 0.0, -0.034], 0.024, -0.002, mask=(0, -1, 0))
        vm = s.surface(knee + [-side * 0.01, 0, 0.07], (-side * 0.6, -1, 0))
        s.ball(vm, 0.040, 0.005, mask=(-side * 0.5, -1, 0))
    s.commit(smooth_iters=3)
    return s


