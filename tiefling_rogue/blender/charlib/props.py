"""Gear & props, laid out on the ground to the character's left (+X).

Soft goods are cloth simulated:
  * bags / pouches / bedrolls - closed meshes inflated with cloth *pressure*
    (bedroll straps act as colliders that pinch the roll)
  * flaps, the red cloth and the map - sheets draped with gravity and pins
  * belts and straps - strips dropped onto the ground
Hard goods (lanterns, dagger, drinking horn, potion, coins, buckles) are
modelled directly.
"""
import math

import numpy as np

from . import cloth
from . import loft as L
from .garments import surface_strip
from .util import bvh_from_objects, log, new_mesh_object, rng

PROPS_ORIGIN = np.array([1.35, 0.0, 0.0])


def _join(parts):
    verts, faces, off = [], [], 0
    for v, f in parts:
        verts.append(np.asarray(v, dtype=np.float64))
        faces.extend([[i + off for i in face] for face in f])
        off += len(v)
    return np.concatenate(verts), faces


def _obj(name, parts, col, mat, subsurf=0):
    v, f = _join(parts) if isinstance(parts, list) else parts
    o = new_mesh_object(name, v, f, col, material=mat)
    if subsurf:
        m = o.modifiers.new("Subsurf", "SUBSURF")
        m.levels = subsurf
        m.render_levels = subsurf
    return o


def boxy_ellipsoid(center, radii, e=0.35, n_u=32, n_v=20):
    """Closed rounded box: an ellipsoid pushed towards a super-ellipsoid."""
    v, f = L.ellipsoid((0, 0, 0), (1, 1, 1), n_u=n_u, n_v=n_v)
    v = np.sign(v) * np.abs(v) ** e
    v /= np.max(np.abs(v), axis=0)
    v = v * np.asarray(radii)[None, :] + np.asarray(center)[None, :]
    return v, f


def sheet(center, size_x, size_y, nx, ny, normal="z", rs=None, noise=0.0):
    xs = np.linspace(-size_x / 2, size_x / 2, nx)
    ys = np.linspace(-size_y / 2, size_y / 2, ny)
    verts = []
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            n = rs.normal(0, noise) if (rs is not None and noise) else 0.0
            if normal == "z":
                verts.append([x, y, n])
            else:  # vertical sheet in the XZ plane
                verts.append([x, n, y])
    v = np.array(verts) + np.asarray(center)[None, :]
    return v, L.grid_faces(ny, nx)


def ring_tube(center, axis, radius, thickness, n=40, flat=1.0):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    a = np.cross(axis, [0, 0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(axis, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    pts = np.array([np.asarray(center) + (math.cos(t) * a + math.sin(t) * b) * radius
                    for t in np.linspace(0, 2 * np.pi, n + 1)])
    T = L.tangents(pts)
    X = np.repeat(axis[None, :], len(pts), 0)
    Y = np.cross(T, X)
    sec = {"hw": np.full(len(pts), thickness), "f": np.full(len(pts), thickness * flat),
           "b": np.full(len(pts), thickness * flat), "e": np.full(len(pts), 2.0),
           "cx": np.zeros(len(pts)), "cy": np.zeros(len(pts))}
    return L.loft(pts, X, Y, sec, ring_n=8, cap_start=False, cap_end=False)


def strap_ring(center, axis, radius, width, thickness, n=48):
    """Flat leather band around an axis (for bedroll straps)."""
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    a = np.cross(axis, [0, 0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(axis, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    pts = np.array([np.asarray(center) + (math.cos(t) * a + math.sin(t) * b) * radius
                    for t in np.linspace(0, 2 * np.pi, n + 1)])
    T = L.tangents(pts)
    X = np.repeat(axis[None, :], len(pts), 0)
    Y = np.cross(T, X)
    sec = {"hw": np.full(len(pts), width / 2), "f": np.full(len(pts), thickness),
           "b": np.full(len(pts), thickness), "e": np.full(len(pts), 6.0),
           "cx": np.zeros(len(pts)), "cy": np.zeros(len(pts))}
    return L.loft(pts, X, Y, sec, ring_n=12, cap_start=False, cap_end=False)


def cylinder(p0, p1, r0, r1=None, n=24, caps=True):
    pts = np.array([p0, p1], dtype=np.float64)
    pts, _ = L.smooth_path(pts, 4)
    r1 = r0 if r1 is None else r1
    return L.tube(pts, np.linspace(r0, r1, len(pts)), ring_n=n, caps=(caps, caps))


class PropBuilder:
    def __init__(self, mats, col, patterns, settings):
        self.m, self.col, self.patterns, self.settings = mats, col, patterns, settings
        self.rs = rng(settings.seed + 21)
        self.objects = {}
        v, f = sheet(PROPS_ORIGIN + [1.0, 0, -0.0005], 4.0, 2.0, 2, 2)
        self.ground = new_mesh_object("Props_Ground", v, f, col, material=None)
        self.ground.hide_render = True
        self.ground.display_type = "WIRE"
        cloth.make_collider(self.ground, thickness=0.002, friction=20.0)

    def fr(self, n):
        return max(6, int(n * self.settings.sim_scale))

    def add(self, obj):
        self.objects[obj.name] = obj
        return obj

    # -- generic soft goods ------------------------------------------------------------
    def pressure_bag(self, name, center, radii, mat, pressure=4.0, colliders=(), pin_fn=None,
                     frames=30, gravity=1.0, e=0.4, preset=None):
        v, f = boxy_ellipsoid(center, radii, e=e)
        obj = new_mesh_object(name, v, f, self.col, material=mat)
        pin = None
        if pin_fn is not None:
            cloth.set_vertex_group(obj, "Pin", [pin_fn(p) for p in v])
            pin = "Pin"
        cloth.simulate(obj, frames=self.fr(frames), preset=preset or cloth.SOFT_LEATHER, pin_group=pin,
                       pressure=pressure, gravity=gravity, colliders=[self.ground, *colliders],
                       patterns=self.patterns)
        cloth.make_collider(obj, thickness=0.004)
        cloth.finish_garment(obj, thickness=0.002, subsurf=1)
        return self.add(obj)

    def drape_sheet(self, name, verts, faces, mat, pin_weights, colliders, frames=40, preset=None,
                    thickness=0.002, shrink=0.0, collider=False):
        obj = new_mesh_object(name, verts, faces, self.col, material=mat)
        cloth.set_vertex_group(obj, "Pin", pin_weights)
        cloth.simulate(obj, frames=self.fr(frames), preset=preset or cloth.SOFT_LEATHER, pin_group="Pin",
                       colliders=[self.ground, *colliders], patterns=self.patterns, shrink=shrink)
        if collider:
            cloth.make_collider(obj, thickness=0.002 + thickness)
        cloth.finish_garment(obj, thickness=thickness, subsurf=1)
        return self.add(obj)

    def bedroll(self, name, center, axis, length=0.44, radius=0.058, strap_offsets=(-0.13, 0.13),
                extra_colliders=()):
        """Closed roll inflated against two rigid strap rings, spiral detail at the ends."""
        axis = np.asarray(axis, dtype=np.float64)
        axis /= np.linalg.norm(axis)
        c = np.asarray(center, dtype=np.float64)
        pts = np.array([c + axis * t for t in np.linspace(-length / 2, length / 2, 40)])
        _, X, Y = L.path_frames(pts, (0, 0, 1) if abs(axis[2]) < 0.9 else (1, 0, 0))
        r = radius * np.ones(len(pts))
        v, f = L.tube(pts, r, ring_n=28, X=X, Y=Y)
        roll = new_mesh_object(name, v, f, self.col, material=self.m["blanket"])
        straps = []
        for off in strap_offsets:
            sv, sf = strap_ring(c + axis * off, axis, radius * 1.08, 0.026, 0.0022)
            s = new_mesh_object(f"{name}_Strap", sv, sf, self.col, material=self.m["leather_belt"])
            cloth.make_collider(s, thickness=0.003)
            straps.append(self.add(s))
        cloth.simulate(roll, frames=self.fr(24), preset=cloth.FABRIC, pressure=9.0, gravity=0.6,
                       colliders=[self.ground, *straps, *extra_colliders], patterns=self.patterns)
        sub = roll.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = 1
        sub.render_levels = 1
        # spiral seam lines on both end caps
        spirals = []
        for end in (-1, 1):
            ec = c + axis * end * (length / 2 + 0.002)
            a = X[0]
            b = Y[0]
            sp = [ec + (math.cos(t) * a + math.sin(t) * b) * (0.006 + radius * 0.9 * t / (5 * np.pi))
                  for t in np.linspace(0, 5 * np.pi, 80)]
            spirals.append(L.tube(np.array(sp), 0.0018, ring_n=6))
        self.add(_obj(f"{name}_Spiral", spirals, self.col, self.m["olive"]))
        # strap buckles
        for s_off in strap_offsets:
            p = c + axis * s_off + Y[0] * radius * 1.12
            self.add(_obj(f"{name}_Buckle", [ring_tube(p, Y[0], 0.012, 0.0022)], self.col, self.m["brass"]))
        return self.add(roll)

    # -- backpack ------------------------------------------------------------------------
    def backpack(self, base):
        log("props: backpack")
        m = self.m
        w, d, h = 0.36, 0.22, 0.46
        body = self.pressure_bag("Backpack_Body", base + [0, 0, h / 2 + 0.01], (w / 2, d / 2, h / 2),
                                 m["leather_pack"], pressure=3.0, frames=36, e=0.3)
        top_z = max(v.co.z for v in body.data.vertices)
        # flap draped over the top and down the front
        fv, ff = sheet(base + [0, -0.03, top_z + 0.012], w * 0.96, d + 0.12, 18, 16)
        pin = [1.0 if p[1] > base[1] + d / 2 - 0.02 else 0.0 for p in fv]
        flap = self.drape_sheet("Backpack_Flap", fv, ff, m["leather_pack"], pin, [body], frames=40,
                                preset=cloth.LEATHER, thickness=0.003, collider=True)
        # front pocket and side pockets (pinned against the bag)
        front_y = min(v.co.y for v in body.data.vertices) - base[1]  # relative to base
        pocket = self.pressure_bag("Backpack_FrontPocket", base + [0, front_y - 0.035, 0.15],
                                   (0.10, 0.035, 0.08), m["leather_pack"], pressure=2.5, colliders=[body],
                                   pin_fn=lambda p: 1.0 if p[1] - base[1] > front_y - 0.02 else 0.0, frames=20)
        for sx in (1, -1):
            side_x = max(abs(v.co.x - base[0]) for v in body.data.vertices)
            self.pressure_bag(f"Backpack_SidePocket{'L' if sx > 0 else 'R'}",
                              base + [sx * (side_x + 0.03), 0.0, 0.16], (0.03, 0.07, 0.085),
                              m["leather_pack"], pressure=2.5, colliders=[body],
                              pin_fn=lambda p, sx=sx: 1.0 if sx * (p[0] - base[0]) < side_x + 0.015 else 0.0,
                              frames=20)
        # red cloth hanging from under the flap
        rv, rf = sheet(base + [0.04, front_y - 0.085, 0.24], 0.14, 0.30, 10, 20, normal="y", rs=self.rs,
                       noise=0.004)
        rpin = [1.0 if p[2] > base[2] + 0.38 else 0.0 for p in rv]
        self.drape_sheet("Backpack_RedCloth", rv, rf, m["cloth_red"], rpin, [body, pocket, flap],
                         frames=40, preset=cloth.FABRIC, thickness=0.0015)
        # bedroll on top
        self.bedroll("Backpack_Bedroll", base + [0, 0.0, top_z + 0.075], (1, 0, 0), length=0.46,
                     extra_colliders=[flap, body])
        # vertical straps over the flap with buckles
        bvh = bvh_from_objects([body, flap, pocket])
        for sx in (-0.09, 0.09):
            ctrl = [base + [sx, d / 2 - 0.02, top_z + 0.03], base + [sx, -0.02, top_z + 0.04],
                    base + [sx, front_y - 0.03, top_z - 0.02], base + [sx, front_y - 0.03, 0.26]]
            sv, sf = surface_strip(bvh, ctrl, 0.03, 0.004, n=30, across=3)
            st = _obj("Backpack_Strap", (sv, sf), self.col, m["leather_belt"])
            cloth.finish_garment(st, thickness=0.003)
            self.add(st)
            bp = np.array(sv[len(sv) * 2 // 3])
            self.add(_obj("Backpack_Buckle", [ring_tube(bp + [0, -0.004, 0], (0, 1, 0), 0.016, 0.0025)],
                          self.col, m["brass"]))
        # shoulder straps on the back
        back_y = max(v.co.y for v in body.data.vertices) - base[1]
        for sx in (-0.1, 0.1):
            ctrl = [base + [sx, back_y - 0.01, top_z - 0.03], base + [sx * 1.1, back_y + 0.08, 0.30],
                    base + [sx * 1.1, back_y + 0.03, 0.08], base + [sx, back_y - 0.01, 0.06]]
            pts, _ = L.smooth_path(ctrl, 30)
            v, f = L.tube(pts, 0.018, ring_n=10, flatten=0.18, lateral_hint=(1, 0, 0))
            self.add(_obj("Backpack_ShoulderStrap", (v, f), self.col, m["leather_belt"]))
        # small lantern hanging on the right side
        self.lantern("Backpack_Lantern", base + [-(w / 2 + 0.07), 0.0, 0.10], scale=0.55)

    # -- other soft goods ------------------------------------------------------------------
    def spare_belt(self, c):
        log("props: spare belt")
        n = 90
        pts = []
        for t in np.linspace(0, 2 * np.pi, n, endpoint=False):
            pts.append(c + np.array([math.cos(t) * 0.14, math.sin(t) * 0.035, 0.11 + math.sin(t) * 0.10]))
        pts = np.array(pts)
        T = L.tangents(np.vstack([pts, pts[:1]]))[:-1]
        verts = []
        for i, p in enumerate(pts):
            outward = p - c - np.array([0, 0, 0.11])
            outward /= np.linalg.norm(outward)
            b = np.cross(T[i], outward)
            b /= np.linalg.norm(b)
            for k in range(4):
                verts.append(p + b * 0.04 * (k / 3 - 0.5))
        faces = L.grid_faces(n, 4, wrap=False)
        faces += [[(n - 1) * 4 + k, (n - 1) * 4 + k + 1, k + 1, k] for k in range(3)]
        belt = new_mesh_object("SpareBelt", np.array(verts), faces, self.col, material=self.m["leather_belt"])
        cloth.simulate(belt, frames=self.fr(40), preset=cloth.STIFF_LEATHER, colliders=[self.ground],
                       patterns=self.patterns)
        cloth.finish_garment(belt, thickness=0.004)
        self.add(belt)
        for idx in (0, n // 2):
            p = np.array(belt.data.vertices[idx * 4 + 1].co)
            q = np.array(belt.data.vertices[idx * 4 + 2].co)
            ctr = (p + q) / 2
            nrm = ctr - c
            nrm[2] = 0.3
            self.add(_obj("SpareBelt_Ring", [ring_tube(ctr + nrm / np.linalg.norm(nrm) * 0.006,
                                                       np.cross(q - p, [0, 0, 1.0]) + [0, 0, 1e-3], 0.026, 0.0038)],
                          self.col, self.m["brass"]))

    def coin_purse(self, c):
        log("props: coin purse + coins")
        radius = 0.055

        def pin_top(p):
            return 1.0 if p[2] > c[2] + radius * 1.5 else 0.0

        v, f = L.ellipsoid(c + [0, 0, radius + 0.005], (radius, radius, radius * 0.95), n_u=28, n_v=18)
        # gather the top into a neck
        top = v[:, 2] > c[2] + radius * 1.5
        v[top, 0] = c[0] + (v[top, 0] - c[0]) * 0.35
        v[top, 1] = c[1] + (v[top, 1] - c[1]) * 0.35
        v[top, 2] += 0.02
        purse = new_mesh_object("CoinPurse", v, f, self.col, material=self.m["leather_pack"])
        cloth.set_vertex_group(purse, "Pin", [pin_top(p) for p in v])
        cloth.simulate(purse, frames=self.fr(30), preset=cloth.SOFT_LEATHER, pin_group="Pin", pressure=3.0,
                       colliders=[self.ground], patterns=self.patterns)
        cloth.finish_garment(purse, thickness=0.002)
        self.add(purse)
        neck_z = c[2] + radius * 1.62
        self.add(_obj("CoinPurse_Drawstring", [ring_tube(c + [0, 0, neck_z + 0.01], (0, 0, 1), 0.02, 0.0025)],
                      self.col, self.m["lace"]))
        coins = []
        for i in range(7):
            ang = self.rs.uniform(-1.2, 1.2)
            dist = self.rs.uniform(0.07, 0.14)
            p = c + np.array([math.cos(ang) * dist, -abs(math.sin(ang)) * dist - 0.02, 0.0])
            tilt = self.rs.uniform(-0.2, 0.2)
            coins.append(cylinder(p + [0, 0, 0.0015], p + [tilt * 0.01, 0, 0.0045], 0.012, n=20))
        self.add(_obj("Coins", coins, self.col, self.m["brass"]))

    def satchel(self, c):
        log("props: satchel")
        m = self.m
        bag = self.pressure_bag("Satchel_Body", c + [0, 0, 0.10], (0.12, 0.045, 0.095), m["leather_pack"],
                                pressure=2.5, frames=28, e=0.35)
        top_z = max(v.co.z for v in bag.data.vertices)
        fv, ff = sheet(c + [0, -0.03, top_z + 0.01], 0.23, 0.17, 14, 12)
        pin = [1.0 if p[1] > c[1] + 0.035 else 0.0 for p in fv]
        flap = self.drape_sheet("Satchel_Flap", fv, ff, m["leather_pack"], pin, [bag], preset=cloth.LEATHER,
                                thickness=0.003)
        front_y = min(v.co.y for v in bag.data.vertices) - c[1]
        self.add(_obj("Satchel_Buckle", [ring_tube(c + [0, front_y - 0.012, 0.09], (0, 1, 0), 0.014, 0.0025)],
                      self.col, m["brass"]))
        ctrl = [c + [0.11, 0, top_z - 0.02], c + [0.07, 0, top_z + 0.12], c + [-0.07, 0, top_z + 0.12],
                c + [-0.11, 0, top_z - 0.02]]
        pts, _ = L.smooth_path(ctrl, 30)
        self.add(_obj("Satchel_Strap", [L.tube(pts, 0.012, ring_n=10, flatten=0.25, lateral_hint=(0, 1, 0))],
                      self.col, m["leather_belt"]))
        return flap

    def belt_pouch(self, c):
        log("props: belt pouch")
        m = self.m
        n = 40
        verts = []
        for i, t in enumerate(np.linspace(-0.16, 0.16, n)):
            p = c + np.array([t, 0.02 * math.cos(t * 9), 0.06 + 0.01 * math.sin(t * 7)])
            for k in range(3):
                verts.append(p + np.array([0, 0, 0.034 * (k / 2 - 0.5)]))
        strap = new_mesh_object("BeltPouch_Strap", np.array(verts), L.grid_faces(n, 3), self.col,
                                material=m["leather_belt"])
        cloth.simulate(strap, frames=self.fr(30), preset=cloth.STIFF_LEATHER, colliders=[self.ground],
                       patterns=self.patterns)
        cloth.finish_garment(strap, thickness=0.004)
        self.add(strap)
        self.pressure_bag("BeltPouch_Bag", c + [0.02, -0.03, 0.05], (0.045, 0.025, 0.045), m["leather_pack"],
                          pressure=2.0, frames=20)
        self.add(_obj("BeltPouch_Coin", [cylinder(c + [-0.08, -0.03, 0.001], c + [-0.08, -0.03, 0.004], 0.016)],
                      self.col, m["brass"]))
        self.add(_obj("BeltPouch_Ring", [ring_tube(c + [-0.08, -0.03, 0.02], (1, 0, 0), 0.012, 0.002)],
                      self.col, m["brass"]))

    def map_sheet(self, c):
        log("props: map")
        v, f = sheet(c + [0, 0, 0.05], 0.26, 0.19, 26, 20, rs=self.rs, noise=0.006)
        # curl the short edges so the paper crumples as it settles
        for i, p in enumerate(v):
            dx = (p[0] - c[0]) / 0.13
            v[i, 2] += 0.02 * dx ** 4
        obj = new_mesh_object("Map", v, f, self.col, material=self.m["paper"])
        cloth.simulate(obj, frames=self.fr(40), preset=cloth.PAPER, colliders=[self.ground],
                       patterns=self.patterns)
        cloth.finish_garment(obj, thickness=0.0008)
        return self.add(obj)

    # -- hard goods ---------------------------------------------------------------------------
    def lantern(self, name, c, scale=1.0):
        s = scale
        m = self.m
        c = np.asarray(c, dtype=np.float64)
        metal = [
            cylinder(c + [0, 0, 0], c + [0, 0, 0.03 * s], 0.065 * s, 0.06 * s, n=6),
            cylinder(c + [0, 0, 0.20 * s], c + [0, 0, 0.23 * s], 0.065 * s, 0.07 * s, n=6),
            cylinder(c + [0, 0, 0.23 * s], c + [0, 0, 0.29 * s], 0.07 * s, 0.02 * s, n=6),
            ring_tube(c + [0, 0, 0.33 * s], (1, 0, 0), 0.035 * s, 0.004 * s),
        ]
        for k in range(6):
            a = k * math.pi / 3
            p = np.array([math.cos(a), math.sin(a), 0]) * 0.062 * s
            metal.append(cylinder(c + p + [0, 0, 0.03 * s], c + p + [0, 0, 0.20 * s], 0.004 * s, n=6))
        self.add(_obj(name + "_Frame", metal, self.col, m["dark_iron"]))
        self.add(_obj(name + "_Glass", [cylinder(c + [0, 0, 0.03 * s], c + [0, 0, 0.20 * s], 0.058 * s, n=6)],
                      self.col, m["glass"]))
        self.add(_obj(name + "_Flame", [L.ellipsoid(c + [0, 0, 0.10 * s], (0.012 * s, 0.012 * s, 0.03 * s))],
                      self.col, m["flame"]))
        self.add(_obj(name + "_Candle", [cylinder(c + [0, 0, 0.03 * s], c + [0, 0, 0.07 * s], 0.014 * s)],
                      self.col, m["paper"]))

    def dagger(self, c):
        m = self.m
        n = 30
        t = np.linspace(0, 1, n)
        pts = np.array([c + np.array([0.0, 0.0, 0.006]) + np.array([1, 0, 0]) * 0.21 * tt for tt in t])
        w = L.pchip([0, 0.7, 1.0], [0.015, 0.011, 0.0005], t)
        th = L.pchip([0, 1.0], [0.0035, 0.0006], t)
        sec = {"hw": th, "f": w, "b": w, "e": np.full(n, 1.0), "cx": np.zeros(n), "cy": np.zeros(n)}
        X = np.repeat(np.array([[0, 0, 1.0]]), n, 0)
        Y = np.repeat(np.array([[0, 1.0, 0]]), n, 0)
        blade = L.loft(pts, X, Y, sec, ring_n=16)
        self.add(_obj("Dagger_Blade", [blade], self.col, m["steel"]))
        guard = cylinder(c + [0, -0.045, 0.008], c + [0, 0.045, 0.008], 0.005, n=10)
        pommel = L.ellipsoid(c + [-0.105, 0, 0.012], (0.012, 0.012, 0.012))
        self.add(_obj("Dagger_Fittings", [guard, pommel], self.col, m["brass"]))
        grip = cylinder(c + [-0.005, 0, 0.010], c + [-0.095, 0, 0.010], 0.0105, 0.0095, n=12)
        self.add(_obj("Dagger_Grip", [grip], self.col, m["leather_dark"]))

    def drinking_horn(self, c):
        m = self.m
        ctrl = [c + [0, 0, 0.035], c + [0.08, 0.02, 0.04], c + [0.16, 0.07, 0.03], c + [0.20, 0.14, 0.015]]
        pts, _ = L.smooth_path(ctrl, 40)
        r = L.pchip([0, 0.5, 1.0], [0.034, 0.02, 0.004], np.linspace(0, 1, 40))
        v, f = L.tube(pts, r, ring_n=20, lateral_hint=(0, 0, 1))
        self.add(_obj("DrinkingHorn", (v, f), self.col, m["horn_cup"], subsurf=1))
        rim = ring_tube(pts[1], pts[2] - pts[0], 0.034, 0.004)
        tip = L.ellipsoid(pts[-1], (0.006, 0.006, 0.006))
        self.add(_obj("DrinkingHorn_Brass", [rim, tip], self.col, m["brass"]))

    def potion(self, c):
        m = self.m
        c = np.asarray(c, dtype=np.float64)
        body = L.ellipsoid(c + [0, 0, 0.048], (0.046, 0.046, 0.046))
        neck = cylinder(c + [0, 0, 0.085], c + [0, 0, 0.125], 0.013, n=16, caps=False)
        self.add(_obj("Potion_Glass", [body, neck], self.col, m["glass"], subsurf=1))
        liquid_v, liquid_f = L.ellipsoid(c + [0, 0, 0.048], (0.042, 0.042, 0.042))
        liquid_v[:, 2] = np.minimum(liquid_v[:, 2], c[2] + 0.068)
        self.add(_obj("Potion_Liquid", (liquid_v, liquid_f), self.col, m["potion"], subsurf=1))
        self.add(_obj("Potion_Cork", [cylinder(c + [0, 0, 0.118], c + [0, 0, 0.142], 0.0125, 0.014)],
                      self.col, m["cork"]))

    def build(self):
        o = PROPS_ORIGIN
        self.backpack(o + [0.0, 0.25, 0.0])
        self.bedroll("Bedroll", o + [0.55, 0.30, 0.07], (1, 0, 0))
        self.spare_belt(o + [0.55, -0.10, 0.0])
        self.lantern("Lantern_Small", o + [0.55, -0.42, 0.0], scale=0.6)
        self.coin_purse(o + [0.95, -0.32, 0.0])
        self.satchel(o + [0.98, 0.30, 0.0])
        self.map_sheet(o + [1.00, -0.02, 0.0])
        self.belt_pouch(o + [1.40, 0.30, 0.0])
        self.lantern("Lantern", o + [1.40, -0.05, 0.0])
        self.potion(o + [1.40, -0.40, 0.0])
        self.dagger(o + [1.72, 0.26, 0.0])
        self.drinking_horn(o + [1.70, -0.25, 0.0])
        return self.objects


def build_props(mats, col, patterns, settings):
    log("props: building gear & props")
    pb = PropBuilder(mats, col, patterns, settings)
    return pb.build()
