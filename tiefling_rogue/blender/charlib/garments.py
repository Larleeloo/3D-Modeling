"""Clothing: every piece is a separate object draped with a cloth simulation.

Two ways of making the initial pattern meshes are used:

* wrap grids - rows x columns of vertices placed by casting rays from a body
  axis (torso centre line or a limb path) onto the collision body, plus an
  offset. Columns can have individual lengths, which gives clean zig-zag,
  tattered hems and V-necklines while keeping a regular quad grid.
* body shells - the collision proxy offset along its normals and trimmed
  with planes (shorts, boot uppers), for shapes that are not star-shaped
  around one axis.

Each pattern then gets pin groups / shrink / gravity settings and is
simulated against the body (and previously simulated layers).
"""
import math
from collections import defaultdict

import bmesh
import numpy as np
from mathutils import Vector

from . import cloth
from . import loft as L
from .body import hand_frame
from .config import SOLE
from .util import (bvh_from_objects, connected_components, log, new_mesh_object,
                   object_from_bmesh, rng, smoothstep)


# ---------------------------------------------------------------------------
# Axes and wrap grids
# ---------------------------------------------------------------------------
class TorsoAxis:
    """Vertical centre line. u = height (z)."""

    def __call__(self, u):
        return np.array([0.0, 0.004, u]), np.array([1.0, 0, 0]), np.array([0, -1.0, 0])


class PathAxis:
    """Axis along a sampled path with frames. u in [0, 1] by arc length."""

    def __init__(self, pts, X, Y):
        self.pts, self.X, self.Y = np.asarray(pts), np.asarray(X), np.asarray(Y)
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        self.s = s / s[-1]
        self.length = s[-1]

    def _interp(self, arr, u):
        return np.array([np.interp(u, self.s, arr[:, k]) for k in range(3)])

    def __call__(self, u):
        uc = min(max(u, 0.0), 1.0)
        P = self._interp(self.pts, uc)
        X = self._interp(self.X, uc)
        Y = self._interp(self.Y, uc)
        if u != uc:  # extrapolate straight off the ends
            i0, i1 = (0, 1) if u < 0 else (-2, -1)
            t = self.pts[i1] - self.pts[i0]
            P = P + t / np.linalg.norm(t) * (u - uc) * self.length
        X /= np.linalg.norm(X)
        Y = Y - X * np.dot(X, Y)
        Y /= np.linalg.norm(Y)
        return P, X, Y

    def u_at_z(self, z):
        zs = self.pts[:, 2]
        order = np.argsort(zs)
        return float(np.interp(z, zs[order], self.s[order]))


def phi_to_theta(phi_deg):
    """phi: 0 = front, +90 = outward/left side. theta: angle in the axis X/Y plane."""
    return np.radians(90.0 - np.asarray(phi_deg, dtype=np.float64))


def wrap_grid(bvh, axis, U, thetas, offset, extra=None, max_dist=0.5, fallback=None, clamp=1.4,
              wrap=True):
    """Vertices (R, C, 3) cast from the axis onto the body. U: (R, C) axis params.

    fallback: optional (bvh, extra_offset) used where the main BVH is missed.
    clamp:    hits further than clamp x the row median (rays that escaped
              through a fused armpit, crotch ...) are replaced by values
              interpolated from their neighbours in the row.
    """
    R, C = U.shape
    P_all = np.zeros((R, C, 3))
    D_all = np.zeros((R, C, 3))
    dist = np.full((R, C), np.nan)
    for c in range(C):
        ct, st = math.cos(thetas[c]), math.sin(thetas[c])
        for r in range(R):
            P, X, Y = axis(U[r, c])
            d = ct * X + st * Y
            P_all[r, c], D_all[r, c] = P, d
            hit = bvh.ray_cast(Vector(P), Vector(d), max_dist)
            if hit[0] is not None:
                dist[r, c] = hit[3]
            elif fallback is not None:
                h2 = fallback[0].ray_cast(Vector(P), Vector(d), max_dist)
                if h2[0] is not None:
                    dist[r, c] = h2[3] + fallback[1]
    idx = np.arange(C)
    for r in range(R):
        row = dist[r]
        ok = np.isfinite(row)
        if ok.sum() == 0:
            dist[r] = 0.05
            continue
        med = np.median(row[ok])
        ok &= row <= clamp * med
        if ok.sum() < C:
            if wrap:
                dist[r] = np.interp(idx, idx[ok], row[ok], period=C)
            else:
                dist[r] = np.interp(idx, idx[ok], row[ok])
    rad = dist + offset + (extra if extra is not None else 0.0)
    return P_all + D_all * rad[:, :, None]


def tri_wave(x):
    """Triangle wave in [0, 1] with period 1."""
    f = np.mod(x, 1.0)
    return 1.0 - np.abs(2.0 * f - 1.0)


def grid_object(name, V, col, mat, wrap, remove_faces=None):
    R, C = V.shape[:2]
    faces = L.grid_faces(R, C, wrap=wrap)
    if remove_faces:
        faces = [f for i, f in enumerate(faces) if i not in remove_faces]
    return new_mesh_object(name, V.reshape(-1, 3), faces, col, material=mat)


def surface_strip(bvh, ctrl, width, offset, n=40, across=3):
    path, _ = L.smooth_path(ctrl, n)
    T = L.tangents(path)
    verts = []
    for i, p in enumerate(path):
        loc, nor, _, _ = bvh.find_nearest(Vector(p))
        nor = np.array(nor)
        c = np.array(loc) + nor * offset
        b = np.cross(nor, T[i])
        b /= np.linalg.norm(b) + 1e-9
        for k in range(across):
            verts.append(c + b * width * (k / (across - 1) - 0.5))
    faces = L.grid_faces(n, across, wrap=False)
    return np.array(verts), faces


def cast(bvh, origin, direction, offset=0.0):
    d = np.asarray(direction, dtype=np.float64)
    d /= np.linalg.norm(d)
    hit = bvh.ray_cast(Vector(origin), Vector(d), 1.0)
    if hit[0] is None:
        return np.asarray(origin, dtype=np.float64)
    return np.array(hit[0]) + np.array(hit[1]) * offset


def lace_mesh(left, right, radius=0.0014, lift=0.0025, normals_l=None, normals_r=None):
    """Criss-cross lacing between two eyelet rows (lists of points, bottom->top)."""
    parts = []
    n = min(len(left), len(right))
    segs = []
    for k in range(n - 1):
        segs.append((left[k], right[k + 1], normals_l[k] if normals_l is not None else None))
        segs.append((right[k], left[k + 1], normals_r[k] if normals_r is not None else None))
    segs.append((left[0], right[0], None))
    for a, b, nrm in segs:
        mid = (a + b) / 2
        if nrm is not None:
            mid = mid + nrm * lift
        pts, _ = L.smooth_path([a, mid, b], 10)
        parts.append(L.tube(pts, radius, ring_n=6))
    return parts


def _join(parts):
    verts, faces, off = [], [], 0
    for v, f in parts:
        verts.append(np.asarray(v))
        faces.extend([[i + off for i in face] for face in f])
        off += len(v)
    return np.concatenate(verts), faces


def pin_weights_rows(R, C, rows_w):
    """rows_w: list of per-row weights (length R)."""
    return np.repeat(np.asarray(rows_w, dtype=np.float64), C)


# ---------------------------------------------------------------------------
# Shell helpers (proxy offset + plane trims)
# ---------------------------------------------------------------------------
def shell_from_proxy(proxy, offset, planes, crop=None):
    """planes: list of (point, normal, keep) where keep = 'below' or 'above'."""
    bm = bmesh.new()
    bm.from_mesh(proxy.data)
    bm.transform(proxy.matrix_world)
    bm.normal_update()
    if crop is not None:
        bad = [v for v in bm.verts if not crop(v.co)]
        bmesh.ops.delete(bm, geom=bad, context="VERTS")
    for v in bm.verts:
        v.co += v.normal * offset
    for co, no, keep in planes:
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-5, plane_co=co, plane_no=no,
                               clear_outer=(keep == "below"), clear_inner=(keep == "above"))
    return bm


def keep_components(bm, predicate=None, largest=1):
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    edges = [(e.verts[0].index, e.verts[1].index) for e in bm.edges]
    comp = connected_components(len(bm.verts), edges)
    labels, counts = np.unique(comp, return_counts=True)
    keep = set()
    if predicate is None:
        keep = set(labels[np.argsort(-counts)[:largest]].tolist())
    else:
        for lab in labels:
            vs = [bm.verts[i].co for i in np.nonzero(comp == lab)[0]]
            if predicate(vs):
                keep.add(lab)
    bad = [v for v in bm.verts if comp[v.index] not in keep]
    bmesh.ops.delete(bm, geom=bad, context="VERTS")
    return bm


def boundary_loops(bm):
    adj = defaultdict(list)
    for e in bm.edges:
        if e.is_boundary:
            a, b = e.verts
            adj[a].append(b)
            adj[b].append(a)
    visited, loops = set(), []
    for start in list(adj):
        if start in visited:
            continue
        loop, prev, cur = [start], None, start
        visited.add(start)
        while True:
            nxt = [n for n in adj[cur] if n is not prev and n not in visited]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            visited.add(cur)
        loops.append(loop)
    return loops


def fringe_loop(bm, loop, lengths, rows=2, direction=(0, 0, -1)):
    """Extrude a boundary loop into a hanging fringe with per-vertex lengths."""
    bm.normal_update()
    down = np.asarray(direction, dtype=np.float64)
    prev_ring = loop
    base = [np.array(v.co) for v in loop]
    dirs = []
    for v in loop:
        n = np.array(v.normal)
        d = down - n * np.dot(down, n)
        d /= np.linalg.norm(d) + 1e-9
        dirs.append(d)
    new_verts = []
    for r in range(1, rows + 1):
        ring = [bm.verts.new(base[i] + dirs[i] * lengths[i] * r / rows) for i in range(len(loop))]
        n = len(loop)
        for i in range(n):
            j = (i + 1) % n
            try:
                bm.faces.new((prev_ring[i], prev_ring[j], ring[j], ring[i]))
            except ValueError:
                pass
        prev_ring = ring
        new_verts.extend(ring)
    return new_verts


# ---------------------------------------------------------------------------
# Garments
# ---------------------------------------------------------------------------
class GarmentBuilder:
    def __init__(self, body, proxy, rig, mats, col, patterns, settings, tail=None):
        self.body, self.proxy, self.rig, self.mats = body, proxy, rig, mats
        self.col, self.patterns, self.settings = col, patterns, settings
        self.tail = tail
        self.rs = rng(settings.seed + 3)
        self.bvh_body = bvh_from_objects([proxy])
        self.objects = {}

    def frames(self, n):
        return max(6, int(n * self.settings.sim_scale))

    def _finish(self, obj, thickness, subsurf=1, collider=True):
        if collider:  # first in the stack: collide with the cheap base surface
            cloth.make_collider(obj, thickness=0.002 + thickness)
        cloth.finish_garment(obj, thickness=thickness, subsurf=subsurf)
        self.objects[obj.name] = obj
        return obj

    # -- crop top ---------------------------------------------------------------
    def top(self):
        log("garment: top")
        bvh = self.bvh_body
        C = 120
        phis = np.linspace(-180, 180, C, endpoint=False)
        aphi = np.abs(phis)
        thetas = phi_to_theta(phis)
        z_top = L.pchip([0, 9, 35, 60, 90, 130, 180],
                        [1.214, 1.298, 1.318, 1.305, 1.312, 1.300, 1.296], aphi)
        z_bot = 1.172 + 0.004 * np.cos(np.radians(phis))
        teeth = C // 5
        jag = 0.005 + 0.015 * tri_wave(np.arange(C) / 5.0) * np.repeat(self.rs.uniform(0.6, 1.3, teeth + 1), 5)[:C]
        RF, RB = 3, 15
        U = np.zeros((RF + RB, C))
        for r in range(RF):
            U[r] = z_bot - jag * (1 - r / RF)
        for r in range(RB):
            U[RF + r] = z_bot + (z_top - z_bot) * r / (RB - 1)
        V = wrap_grid(bvh, TorsoAxis(), U, thetas, offset=0.004)
        R = RF + RB
        w_rows = [0.0] * (R - 3) + [0.25, 0.6, 1.0]
        weights = list(pin_weights_rows(R, C, w_rows))

        # shoulder straps (pinned, part of the same object)
        strap_parts = []
        for sx in (1, -1):
            ctrl = [cast(bvh, (sx * 0.068, 0.0, 1.312), (0, -1, 0)),
                    cast(bvh, (sx * 0.080, 0.0, 1.375), (0, -1, 0.2)),
                    cast(bvh, (sx * 0.092, 0.012, 1.60), (0, 0, -1)),
                    cast(bvh, (sx * 0.090, 0.0, 1.380), (0, 1, 0.2)),
                    cast(bvh, (sx * 0.078, 0.0, 1.298), (0, 1, 0))]
            strap_parts.append(surface_strip(bvh, ctrl, 0.022, 0.0045, n=36, across=3))
        sv, sf = _join(strap_parts)
        base = R * C
        allv = np.concatenate([V.reshape(-1, 3), sv])
        allf = L.grid_faces(R, C, wrap=True) + [[i + base for i in f] for f in sf]
        obj = new_mesh_object("Top", allv, allf, self.col, material=self.mats["leather_dark"])
        weights += [1.0] * len(sv)
        cloth.orient_outward(obj, bvh)
        cloth.set_vertex_group(obj, "Pin", weights)
        cloth.simulate(obj, frames=self.frames(30), preset=cloth.SOFT_LEATHER, pin_group="Pin",
                       shrink=0.04, colliders=[self.proxy], patterns=self.patterns)
        self._finish(obj, 0.0025)
        self._top_laces(obj)
        return obj

    def _top_laces(self, top):
        bvh = bvh_from_objects([top])
        left, right, nl, nr = [], [], [], []
        for z in np.linspace(1.186, 1.292, 7):
            if z > 1.214:
                phi_v = 9.0 * (z - 1.214) / (1.298 - 1.214)
            else:
                phi_v = 0.0
            for sgn, arr, narr in ((1, left, nl), (-1, right, nr)):
                phi = sgn * (phi_v + 3.8)
                th = phi_to_theta(phi)
                d = np.array([math.cos(th), -math.sin(th), 0.0])
                hit = bvh.ray_cast(Vector((0, 0.004, z)), Vector(d), 0.5)
                if hit[0] is None:
                    continue
                arr.append(np.array(hit[0]) + np.array(hit[1]) * 0.0035)
                narr.append(np.array(hit[1]))
        v, f = _join(lace_mesh(left, right, normals_l=nl, normals_r=nr))
        obj = new_mesh_object("Top_Lacing", v, f, self.col, material=self.mats["lace"])
        self.objects[obj.name] = obj
        # small bow at the bottom
        c = (left[0] + right[0]) / 2 + nl[0] * 0.004
        bow = []
        for sx in (1, -1):
            loop = [c, c + np.array([sx * 0.012, -0.004, 0.006]), c + np.array([sx * 0.020, -0.004, 0.0]),
                    c + np.array([sx * 0.012, -0.004, -0.005]), c]
            pts, _ = L.smooth_path(loop, 16)
            bow.append(L.tube(pts, 0.0015, ring_n=6))
            tail = [c, c + np.array([sx * 0.006, -0.003, -0.02]), c + np.array([sx * 0.010, -0.002, -0.04])]
            pts, _ = L.smooth_path(tail, 12)
            bow.append(L.tube(pts, 0.0013, ring_n=6))
        v, f = _join(bow)
        b = new_mesh_object("Top_LaceBow", v, f, self.col, material=self.mats["lace"])
        self.objects[b.name] = b

    # -- shorts -----------------------------------------------------------------
    def shorts(self):
        log("garment: shorts")
        planes = [((0, 0, 0.990), (0, -0.12, 1.0), "below"),
                  ((0, 0, 0.752), (-0.39, 0.10, 1.0), "above"),
                  ((0, 0, 0.752), (0.39, 0.10, 1.0), "above")]
        bm = shell_from_proxy(self.proxy, 0.005, planes,
                              crop=lambda co: abs(co.x) < 0.235 and 0.62 < co.z < 1.08)
        keep_components(bm)
        loops = boundary_loops(bm)
        for loop in loops:
            zs = np.array([v.co.z for v in loop])
            if zs.mean() > 0.9:
                continue
            cx = np.mean([v.co.x for v in loop])
            cy = np.mean([v.co.y for v in loop])
            ang = np.array([math.atan2(v.co.y - cy, v.co.x - cx) for v in loop])
            teeth = 11
            lengths = 0.006 + 0.016 * tri_wave(ang / (2 * np.pi) * teeth) * self.rs.uniform(0.7, 1.2, len(loop))
            fringe_loop(bm, loop, lengths, rows=2)
        obj = object_from_bmesh("Shorts", bm, self.col, material=self.mats["leather_dark"])
        bm.free()
        co = np.array([v.co for v in obj.data.vertices])
        w = smoothstep(0.945, 0.980, co[:, 2] - 0.12 * co[:, 1])
        cloth.orient_outward(obj, self.bvh_body)
        cloth.set_vertex_group(obj, "Pin", w)
        cloth.simulate(obj, frames=self.frames(30), preset=cloth.SOFT_LEATHER, pin_group="Pin",
                       shrink=0.03, colliders=[self.proxy], patterns=self.patterns)
        return self._finish(obj, 0.002)

    # -- belt -------------------------------------------------------------------
    def belt(self):
        log("garment: belt + buckle")
        shorts = self.objects["Shorts"]
        bvh = bvh_from_objects([self.proxy, shorts])
        C, R = 160, 6
        phis = np.linspace(-180, 180, C, endpoint=False)
        thetas = phi_to_theta(phis)
        zc = 0.990 - 0.010 * np.cos(np.radians(phis))
        U = np.array([zc + (r / (R - 1) - 0.5) * 0.044 for r in range(R)])
        V = wrap_grid(bvh, TorsoAxis(), U, thetas, offset=0.004)
        obj = grid_object("Belt", V, self.col, self.mats["leather_belt"], wrap=True)
        cloth.orient_outward(obj, self.bvh_body)
        front = (np.abs(phis) < 14).astype(float)
        cloth.set_vertex_group(obj, "Pin", np.tile(front, R))
        cloth.simulate(obj, frames=self.frames(14), preset=cloth.STIFF_LEATHER, pin_group="Pin",
                       shrink=0.015, colliders=[self.proxy, shorts], patterns=self.patterns)
        self._finish(obj, 0.004)
        # buckle: brass O-ring with a centre bar at the front
        c0 = C // 2
        mid = np.array(obj.data.vertices[(R // 2) * C + c0].co)
        up = np.array(obj.data.vertices[(R - 1) * C + c0].co) - np.array(obj.data.vertices[c0].co)
        up /= np.linalg.norm(up)
        nrm = np.array([0, -1.0, 0])
        nrm = nrm - up * np.dot(nrm, up)
        nrm /= np.linalg.norm(nrm)
        centre = mid + nrm * 0.008
        side = np.cross(up, nrm)
        ring_pts = [centre + (math.cos(a) * side + math.sin(a) * up) * 0.030 for a in np.linspace(0, 2 * np.pi, 49)]
        parts = [L.tube(np.array(ring_pts), 0.0042, ring_n=10, caps=(False, False))]
        bar = np.array([centre - up * 0.030, centre + up * 0.030])
        bar_pts, _ = L.smooth_path(bar, 8)
        parts.append(L.tube(bar_pts, 0.0028, ring_n=8))
        prong, _ = L.smooth_path([centre, centre + side * 0.026 + nrm * 0.002], 8)
        parts.append(L.tube(prong, 0.0022, ring_n=8))
        v, f = _join(parts)
        buckle = new_mesh_object("Belt_Buckle", v, f, self.col, material=self.mats["brass"])
        self.objects[buckle.name] = buckle
        # belt tongue hanging past the buckle
        tongue_ctrl = [centre + side * 0.02, centre + side * 0.05 - up * 0.004, centre + side * 0.075 - up * 0.03]
        tv, tf = surface_strip(bvh_from_objects([obj]), tongue_ctrl, 0.036, 0.004, n=10, across=4)
        tongue = new_mesh_object("Belt_Tongue", tv, tf, self.col, material=self.mats["leather_belt"])
        cloth.finish_garment(tongue, thickness=0.004, subsurf=1)
        self.objects[tongue.name] = tongue
        return obj

    # -- tattered hip flaps -----------------------------------------------------------
    def skirt(self):
        log("garment: tattered hip skirt")
        colliders = [self.proxy, self.objects["Shorts"], self.objects["Belt"]]
        if self.tail is not None:
            colliders.append(self.tail)
        bvh = bvh_from_objects(colliders)
        pieces = []
        for sgn in (1, -1):
            C, R = 44, 16
            phis = sgn * np.linspace(28, 152, C)
            thetas = phi_to_theta(phis)
            teeth = np.repeat(self.rs.uniform(0.75, 1.25, C // 4 + 1), 4)[:C]
            panel = np.repeat(self.rs.uniform(0.8, 1.2, C // 8 + 1), 8)[:C]
            length = (0.14 + 0.06 * tri_wave(np.arange(C) / 8.0 + 0.5) * panel
                      + 0.025 * tri_wave(np.arange(C) / 2.7) * teeth
                      + 0.06 * np.sin(np.radians(np.abs(phis) - 28) * 180 / 124.0))
            z_top = 0.968 - 0.006 * np.cos(np.radians(phis))
            U = np.array([z_top - length * r / (R - 1) for r in range(R)])
            extra = np.array([np.full(C, 0.002 + 0.045 * (r / (R - 1)) ** 1.2) for r in range(R)])
            V = wrap_grid(bvh, TorsoAxis(), U, thetas, offset=0.004, extra=extra, wrap=False)
            # slits between tatters in the lower part
            faces = L.grid_faces(R, C, wrap=False)
            keep = []
            for i, f in enumerate(faces):
                r, c = divmod(i, C - 1)
                if c % 8 == 7 and r > R * 0.35:
                    continue
                keep.append(f)
            pieces.append((V.reshape(-1, 3), keep, R, C))
        verts, faces, weights, off = [], [], [], 0
        for V, f, R, C in pieces:
            verts.append(V)
            faces += [[i + off for i in face] for face in f]
            weights += list(pin_weights_rows(R, C, [1.0, 0.7] + [0.0] * (R - 2)))
            off += len(V)
        obj = new_mesh_object("Skirt", np.concatenate(verts), faces, self.col, material=self.mats["leather_taupe"])
        cloth.orient_outward(obj, self.bvh_body)
        cloth.set_vertex_group(obj, "Pin", weights)
        cloth.simulate(obj, frames=self.frames(40), preset=cloth.STIFF_LEATHER, pin_group="Pin",
                       colliders=colliders, patterns=self.patterns)
        return self._finish(obj, 0.0022, collider=False)

    # -- arm bands ---------------------------------------------------------------------
    def arm_bands(self):
        log("garment: arm bands")
        out = []
        for side in ("L", "R"):
            info = self.rig["arm_" + side]
            axis = PathAxis(info["pts"], info["X"], info["Y"])
            C = 56
            phis = np.linspace(-180, 180, C, endpoint=False)
            thetas = phi_to_theta(phis)
            u0, u1 = 0.255, 0.325
            frill = 0.010 + 0.010 * tri_wave(np.arange(C) / 3.5) * self.rs.uniform(0.7, 1.3, C)
            rows = []
            extra = []
            du = 1.0 / axis.length
            for k in (2, 1):  # top frill
                rows.append(np.full(C, u0) - frill * du * k / 2)
                extra.append(0.003 * k + 0.002)
            for k in range(6):
                rows.append(np.full(C, u0 + (u1 - u0) * k / 5))
                extra.append(0.0)
            for k in (1, 2):  # bottom frill
                rows.append(np.full(C, u1) + frill * du * k / 2)
                extra.append(0.003 * k + 0.002)
            U = np.array(rows)
            E = np.array([np.full(C, e) for e in extra])
            V = wrap_grid(self.bvh_body, axis, U, thetas, offset=0.0035, extra=E)
            R = len(rows)
            obj = grid_object(f"ArmBand.{side}", V, self.col, self.mats["leather_dark"], wrap=True)
            cloth.orient_outward(obj, self.bvh_body)
            cloth.set_vertex_group(obj, "Pin", pin_weights_rows(R, C, [0, 0, 0.3, 1, 1, 1, 1, 0.3, 0, 0]))
            cloth.simulate(obj, frames=self.frames(20), preset=cloth.SOFT_LEATHER, pin_group="Pin",
                           shrink=0.03, colliders=[self.proxy], patterns=self.patterns)
            out.append(self._finish(obj, 0.002, collider=False))
        return out

    # -- bracers / fingerless gloves ------------------------------------------------------
    def bracers(self):
        log("garment: bracers / fingerless gloves")
        out = []
        wrist, T, X, Y = hand_frame()
        for side in ("L", "R"):
            sx = 1 if side == "L" else -1
            info = self.rig["arm_" + side]
            s = np.linspace(0, 1, len(info["pts"]))
            m = s >= 0.72
            hand_t = np.linspace(0.008, 0.086, 9)
            mirror = np.array([sx, 1, 1])
            hp = np.array([(wrist + T * t) * mirror for t in hand_t])
            pts = np.concatenate([info["pts"][m], hp])
            Xs = np.concatenate([info["X"][m], np.repeat((X * mirror)[None, :], len(hp), 0)])
            Ys = np.concatenate([info["Y"][m], np.repeat((Y * mirror)[None, :], len(hp), 0)])
            axis = PathAxis(pts, Xs, Ys)
            C = 44
            phis = np.linspace(-180, 180, C, endpoint=False)
            thetas = phi_to_theta(phis)
            R = 30
            cuff_len = 0.006 + 0.010 * tri_wave(np.arange(C) / 4.0) * self.rs.uniform(0.7, 1.3, C)
            du = 1.0 / axis.length
            U = np.zeros((R, C))
            E = np.zeros((R, C))
            for r in range(R):
                t = r / (R - 1)
                U[r] = t
            U[0] = -cuff_len * du
            U[1] = 0.0
            E[0] = 0.010
            E[1] = 0.005
            E[2] = 0.002
            V = wrap_grid(self.bvh_body, axis, np.clip(U, -0.2, 1.0), thetas, offset=0.003, extra=E)
            obj = grid_object(f"Bracer.{side}", V, self.col, self.mats["leather_dark"], wrap=True)
            cloth.orient_outward(obj, self.bvh_body)
            w_rows = [0.0, 0.0, 0.3] + [1.0] * (R - 3)
            cloth.set_vertex_group(obj, "Pin", pin_weights_rows(R, C, w_rows))
            cloth.simulate(obj, frames=self.frames(18), preset=cloth.LEATHER, pin_group="Pin",
                           pin_stiffness=0.6, shrink=0.02, colliders=[self.proxy], patterns=self.patterns)
            out.append(self._finish(obj, 0.0025, collider=False))
        return out

    # -- boots --------------------------------------------------------------------------
    def boots(self):
        log("garment: boots")
        planes = [((0, 0, 0.432), (0, 0, 1.0), "below"),
                  ((0, 0, SOLE + 0.004), (0, 0, 1.0), "above")]
        out = []
        for side in ("L", "R"):
            sx = 1 if side == "L" else -1
            bm = shell_from_proxy(self.proxy, 0.006, planes,
                                  crop=lambda co, sx=sx: co.x * sx > 0.02 and co.z < 0.5)
            keep_components(bm)
            obj = object_from_bmesh(f"Boot.{side}", bm, self.col, material=self.mats["leather_boot"])
            bm.free()
            co = np.array([v.co for v in obj.data.vertices])
            w = np.maximum(smoothstep(SOLE + 0.035, SOLE + 0.010, co[:, 2]), smoothstep(0.405, 0.428, co[:, 2]))
            cloth.orient_outward(obj, self.bvh_body)
            cloth.set_vertex_group(obj, "Pin", w)
            cloth.simulate(obj, frames=self.frames(20), preset=cloth.STIFF_LEATHER, pin_group="Pin",
                           shrink=-0.025, colliders=[self.proxy], patterns=self.patterns)
            self._finish(obj, 0.0035)
            out.append(obj)
            self._boot_cuff(side, obj)
            self._boot_laces(side, obj)
            self._sole(side)
        return out

    def _boot_cuff(self, side, boot):
        info = self.rig["leg_" + side]
        axis = PathAxis(info["pts"], info["X"], info["Y"])
        bvh = bvh_from_objects([boot])
        C, R = 60, 9
        phis = np.linspace(-180, 180, C, endpoint=False)
        thetas = phi_to_theta(phis)
        u_top, u_bot = axis.u_at_z(0.444), axis.u_at_z(0.370)
        jag = 0.004 + 0.012 * tri_wave(np.arange(C) / 6.0) * self.rs.uniform(0.5, 1.2, C)
        du = 1.0 / axis.length
        U = np.array([np.full(C, u_top + (u_bot - u_top) * r / (R - 1)) + (jag * du if r == R - 1 else 0.0)
                      for r in range(R)])
        E = np.array([np.full(C, 0.002 + 0.016 * (r / (R - 1)) ** 1.3) for r in range(R)])
        V = wrap_grid(bvh, axis, U, thetas, offset=0.004, extra=E, fallback=(self.bvh_body, 0.0095))
        obj = grid_object(f"BootCuff.{side}", V, self.col, self.mats["leather_boot"], wrap=True)
        cloth.orient_outward(obj, self.bvh_body)
        cloth.set_vertex_group(obj, "Pin", pin_weights_rows(R, C, [1.0, 0.5] + [0.0] * (R - 2)))
        cloth.simulate(obj, frames=self.frames(24), preset=cloth.LEATHER, pin_group="Pin",
                       colliders=[self.proxy, boot], patterns=self.patterns)
        self._finish(obj, 0.003, collider=False)

    def _boot_laces(self, side, boot):
        info = self.rig["leg_" + side]
        axis = PathAxis(info["pts"], info["X"], info["Y"])
        bvh = bvh_from_objects([boot])
        left, right, nl, nr = [], [], [], []
        for z in np.linspace(0.125, 0.365, 9):
            P, X, Y = axis(axis.u_at_z(z))
            for sgn, arr, narr in ((1, left, nl), (-1, right, nr)):
                th = phi_to_theta(sgn * 13.0)
                d = math.cos(th) * X + math.sin(th) * Y
                hit = bvh.ray_cast(Vector(P), Vector(d), 0.3)
                if hit[0] is None:
                    continue
                arr.append(np.array(hit[0]) + np.array(hit[1]) * 0.0045)
                narr.append(np.array(hit[1]))
        if len(left) < 2:
            return
        v, f = _join(lace_mesh(left, right, radius=0.0016, normals_l=nl, normals_r=nr))
        obj = new_mesh_object(f"BootLaces.{side}", v, f, self.col, material=self.mats["lace"])
        self.objects[obj.name] = obj

    def _sole(self, side):
        sx = 1 if side == "L" else -1
        n = 40
        u = np.linspace(0, 1, n)
        y = L.pchip([0, 1], [0.080, -0.203], u)
        x = L.pchip([0, 0.5, 1], [0.104, 0.110, 0.123], u)
        hw = L.pchip([0, 0.06, 0.25, 0.5, 0.7, 0.86, 0.96, 1.0], [0.020, 0.036, 0.040, 0.040, 0.051, 0.048, 0.035, 0.012], u)
        zb = L.pchip([0, 0.30, 0.36, 0.52, 0.58, 1.0], [0.0, 0.0, 0.009, 0.009, 0.0, 0.0], u)
        ztop = np.full(n, SOLE + 0.0045)
        zc = (ztop + zb) / 2
        pts = np.stack([x, y, zc], axis=1)
        _, X, Y = L.fixed_frames(pts, (1, 0, 0), (0, 0, 1))
        half = (ztop - zb) / 2
        sec = {"hw": hw, "f": half, "b": half, "e": np.full(n, 7.0), "cx": np.zeros(n), "cy": np.zeros(n)}
        v, f = L.loft(pts, X, Y, sec, ring_n=32)
        if sx < 0:
            v, f = L.mirror_x(v), L.flip_faces(f)
        obj = new_mesh_object(f"BootSole.{side}", v, f, self.col, material=self.mats["sole"])
        bev = obj.modifiers.new("Subsurf", "SUBSURF")
        bev.levels = 1
        bev.render_levels = 2
        self.objects[obj.name] = obj

    def build_all(self):
        self.shorts()
        self.top()
        self.belt()
        self.skirt()
        self.arm_bands()
        self.bracers()
        self.boots()
        return self.objects
