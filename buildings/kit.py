"""
The building kit: meshes in plain numpy for Larson's Game's buildings -
boxes, walls with gables, roofs, windows, doors, towers, battlements, arches
- each face wound counter-clockwise seen from outside, so no normals need
fixing. A building is built in metres with its front towards -y, +z up and
its ground on z = 0 (buildings.py).
"""

import math

import numpy as np


class Mesh:
    """Vertices and faces (each face a tuple of vertex indices, counter-clockwise from outside)."""

    def __init__(self):
        self.v = []
        self.f = []

    def poly(self, pts):
        i = len(self.v)
        self.v.extend(np.asarray(p, float) for p in pts)
        self.f.append(tuple(range(i, i + len(pts))))
        return self

    def add(self, other, M=None):
        i = len(self.v)
        for p in other.v:
            if M is not None:
                p = (M @ np.append(p, 1.0))[:3]
            self.v.append(np.asarray(p, float))
        for f in other.f:
            self.f.append(tuple(j + i for j in f))
        return self

    def moved(self, M):
        return Mesh().add(self, M)

    def empty(self):
        return not self.f

    def bounds(self):
        a = np.array(self.v)
        return a.min(axis=0), a.max(axis=0)


# ------------------------------------------------------------------ transforms

def T(x=0.0, y=0.0, z=0.0):
    M = np.eye(4)
    M[:3, 3] = (x, y, z)
    return M


def Rz(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[:2, :2] = [[c, -s], [s, c]]
    return M


def Rx(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[1:3, 1:3] = [[c, -s], [s, c]]
    return M


def Ry(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    M = np.eye(4)
    M[0, 0], M[0, 2], M[2, 0], M[2, 2] = c, s, -s, c
    return M


# ------------------------------------------------------------------ solids

def box(x0, x1, y0, y1, z0, z1, skip=()):
    m = Mesh()
    if "bottom" not in skip:
        m.poly([(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)])
    if "top" not in skip:
        m.poly([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)])
    if "front" not in skip:
        m.poly([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)])
    if "back" not in skip:
        m.poly([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)])
    if "left" not in skip:
        m.poly([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)])
    if "right" not in skip:
        m.poly([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)])
    return m


def cbox(cx, cy, cz, sx, sy, sz):
    """A box by its centre and its size."""
    return box(cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz - sz / 2, cz + sz / 2)


def extrude(poly2d, U, V, origin, w0, w1, caps=True):
    """The polygon `poly2d` (counter-clockwise in its own (s, t)) laid on the
    plane origin + s U + t V, pushed from w0 to w1 along U x V."""
    U, V, o = np.asarray(U, float), np.asarray(V, float), np.asarray(origin, float)
    W = np.cross(U, V)
    pts = [o + s * U + t * V for s, t in poly2d]
    a = [p + w0 * W for p in pts]
    b = [p + w1 * W for p in pts]
    m = Mesh()
    if caps:
        m.poly(list(reversed(a)))
        m.poly(b)
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        m.poly([a[i], a[j], b[j], b[i]])
    return m


def cylinder(cx, cy, r0, r1, z0, z1, seg=16, top=True, bottom=True, phase=0.0):
    m = Mesh()
    angs = [2 * math.pi * i / seg + phase for i in range(seg)]
    lo = [(cx + r0 * math.cos(a), cy + r0 * math.sin(a), z0) for a in angs]
    hi = [(cx + r1 * math.cos(a), cy + r1 * math.sin(a), z1) for a in angs]
    for i in range(seg):
        j = (i + 1) % seg
        m.poly([lo[i], lo[j], hi[j], hi[i]])
    if top:
        m.poly(hi)
    if bottom:
        m.poly(list(reversed(lo)))
    return m


def cone(cx, cy, r, z0, h, seg=16, bottom=True, phase=0.0, tip=None):
    m = Mesh()
    angs = [2 * math.pi * i / seg + phase for i in range(seg)]
    ring = [(cx + r * math.cos(a), cy + r * math.sin(a), z0) for a in angs]
    apex = (cx, cy, z0 + h) if tip is None else tip
    for i in range(seg):
        j = (i + 1) % seg
        m.poly([ring[i], ring[j], apex])
    if bottom:
        m.poly(list(reversed(ring)))
    return m


def pyramid(x0, x1, y0, y1, z0, h, bottom=True):
    c = ((x0 + x1) / 2, (y0 + y1) / 2, z0 + h)
    a, b, cc, d = (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)
    m = Mesh()
    m.poly([a, b, c])
    m.poly([b, cc, c])
    m.poly([cc, d, c])
    m.poly([d, a, c])
    if bottom:
        m.poly([a, d, cc, b])
    return m


def ring_battlements(cx, cy, r, z0, wall=0.35, parapet=0.5, merlon=0.6, n=12, depth=0.4):
    """A round tower's top: a low parapet round the rim and merlons on it, n of them."""
    m = Mesh()
    seg = n * 2
    for i in range(seg):
        a0 = 2 * math.pi * i / seg
        a1 = 2 * math.pi * (i + 1) / seg
        hi = z0 + parapet + (merlon if i % 2 == 0 else 0)
        ro, ri = r, r - depth
        p = [(cx + ro * math.cos(a0), cy + ro * math.sin(a0)), (cx + ro * math.cos(a1), cy + ro * math.sin(a1)),
             (cx + ri * math.cos(a1), cy + ri * math.sin(a1)), (cx + ri * math.cos(a0), cy + ri * math.sin(a0))]
        # a wedge: outer face, inner face, top, the two ends
        o0, o1, i1, i0 = p
        m.poly([(o0[0], o0[1], z0), (o1[0], o1[1], z0), (o1[0], o1[1], hi), (o0[0], o0[1], hi)])
        m.poly([(i1[0], i1[1], z0), (i0[0], i0[1], z0), (i0[0], i0[1], hi), (i1[0], i1[1], hi)])
        m.poly([(o0[0], o0[1], hi), (o1[0], o1[1], hi), (i1[0], i1[1], hi), (i0[0], i0[1], hi)])
        m.poly([(i0[0], i0[1], z0), (o0[0], o0[1], z0), (o0[0], o0[1], hi), (i0[0], i0[1], hi)])
        m.poly([(o1[0], o1[1], z0), (i1[0], i1[1], z0), (i1[0], i1[1], hi), (o1[0], o1[1], hi)])
    return m


def straight_battlements(x0, x1, y0, z0, depth=0.4, parapet=0.5, merlon=0.6, width=0.6, gap=0.5, ends=True):
    """Merlons along x from x0 to x1, standing on a parapet, their face at y0 (facing -y), `depth` deep."""
    m = Mesh()
    m.add(box(x0, x1, y0, y0 + depth, z0, z0 + parapet))
    L = x1 - x0
    k = max(1, int(round((L + gap) / (width + gap))))
    w = (L - (k - 1) * gap) / k if ends else width
    x = x0
    for i in range(k):
        m.add(box(x, x + w, y0, y0 + depth, z0 + parapet, z0 + parapet + merlon, skip=("bottom",)))
        x += w + gap
    return m


def gable_roof(W, D, z_eave, pitch, over=0.35, gable_over=0.3, thick=0.14):
    """A roof of two slopes, its ridge along x over a W x D block: its
    eaves at z_eave, `pitch` degrees, `over` past the walls at the eaves and
    `gable_over` past the gable ends. Returns (roof, ridge height)."""
    t = math.tan(math.radians(pitch))
    zr = z_eave + D / 2 * t
    ye = D / 2 + over
    ze = z_eave - over * t
    k = thick / math.cos(math.radians(pitch))
    x0, x1 = -W / 2 - gable_over, W / 2 + gable_over
    m = Mesh()
    # each slope a slab, its profile in (y, z) pushed along x
    front = [(-ye, ze - k), (0.0, zr - k), (0.0, zr), (-ye, ze)]
    back = [(0.0, zr - k), (ye, ze - k), (ye, ze), (0.0, zr)]
    for prof in (front, back):
        m.add(extrude(prof, (0, 1, 0), (0, 0, 1), (0, 0, 0), x0, x1))
    return m, zr


def gable_wall(x, D, z_eave, zr, thick, out=+1):
    """A side wall from the ground to its gable's peak, its outer face at x (facing +x when out > 0)."""
    prof = [(-D / 2, 0.0), (D / 2, 0.0), (D / 2, z_eave), (0.0, zr), (-D / 2, z_eave)]
    m = extrude(prof, (0, 1, 0), (0, 0, 1), (0, 0, 0), x - thick, x)
    return m if out > 0 else m.moved(Rz(180))


def hip_roof(W, D, z_eave, pitch, over=0.35, thick=0.14):
    """A roof sloping on all four sides, its short ridge along x."""
    t = math.tan(math.radians(pitch))
    h = (D / 2 + over) * t
    x0, x1, y0, y1 = -W / 2 - over, W / 2 + over, -D / 2 - over, D / 2 + over
    ze = z_eave - over * t
    rl = max(0.0, (x1 - x0) - (y1 - y0)) / 2
    top = ze + h
    a, b, c, d = (x0, y0, ze), (x1, y0, ze), (x1, y1, ze), (x0, y1, ze)
    r0, r1 = (-rl, 0.0, top), (rl, 0.0, top)
    m = Mesh()
    m.poly([a, b, r1, r0])
    m.poly([c, d, r0, r1])
    m.poly([b, c, r1])
    m.poly([d, a, r0])
    # the eaves' edge, a slab's thickness
    k = thick
    a2, b2, c2, d2 = [(p[0], p[1], p[2] - k) for p in (a, b, c, d)]
    m.poly([a2, b2, b, a])
    m.poly([b2, c2, c, b])
    m.poly([c2, d2, d, c])
    m.poly([d2, a2, a, d])
    m.poly([a2, d2, c2, b2])
    return m, top


def arch_wall(W, D, H, gate_w, spring):
    """A wall W wide (along x), D thick (along y, its front at -D/2), H tall,
    with a round-headed gateway gate_w wide through it, its arch springing at
    `spring`."""
    r = gate_w / 2
    n = 12
    # the arch's points from the left springing over to the right
    pts = [(-r * math.cos(math.pi * i / n), spring + r * math.sin(math.pi * i / n)) for i in range(n + 1)]
    m = Mesh()
    m.add(box(-W / 2, -r, -D / 2, D / 2, 0, spring, skip=("top",)))
    m.add(box(r, W / 2, -D / 2, D / 2, 0, spring, skip=("top",)))
    for i in range(n):
        (xa, za), (xb, zb) = pts[i], pts[i + 1]
        # the face over the arch, front (facing -y) and back, a strip up to the top
        m.poly([(xa, -D / 2, za), (xb, -D / 2, zb), (xb, -D / 2, H), (xa, -D / 2, H)])
        m.poly([(xb, D / 2, zb), (xa, D / 2, za), (xa, D / 2, H), (xb, D / 2, H)])
        # the soffit, facing down into the gateway
        m.poly([(xa, -D / 2, za), (xa, D / 2, za), (xb, D / 2, zb), (xb, -D / 2, zb)])
    m.add(box(-W / 2, -r, -D / 2, D / 2, spring, H, skip=("bottom", "top", "right")))
    m.add(box(r, W / 2, -D / 2, D / 2, spring, H, skip=("bottom", "top", "left")))
    m.poly([(-W / 2, -D / 2, H), (W / 2, -D / 2, H), (W / 2, D / 2, H), (-W / 2, D / 2, H)])
    return m


# ------------------------------------------------------------------ fittings (in a wall's own frame:
# x along the wall, the wall's face at y = 0 facing -y, z up)

def window(w=0.8, h=1.0, sill=0.95, frame=0.08, shutters=True, cross=True):
    """(glass, frame, shutters) meshes of a window."""
    x0, x1, z0, z1 = -w / 2, w / 2, sill, sill + h
    glass = box(x0, x1, -0.02, 0.0, z0, z1)
    fr = Mesh()
    fr.add(box(x0 - frame, x0, -0.07, 0, z0 - frame, z1 + frame))
    fr.add(box(x1, x1 + frame, -0.07, 0, z0 - frame, z1 + frame))
    fr.add(box(x0, x1, -0.07, 0, z1, z1 + frame))
    fr.add(box(x0 - frame - 0.05, x1 + frame + 0.05, -0.13, 0, z0 - frame, z0))
    if cross:
        fr.add(box(-0.025, 0.025, -0.045, 0, z0, z1))
        fr.add(box(x0, x1, -0.045, 0, (z0 + z1) / 2 - 0.025, (z0 + z1) / 2 + 0.025))
    sh = Mesh()
    if shutters:
        sw = w / 2 + 0.02
        sh.add(box(x0 - frame - sw, x0 - frame - 0.01, -0.05, 0, z0, z1))
        sh.add(box(x1 + frame + 0.01, x1 + frame + sw, -0.05, 0, z0, z1))
    return glass, fr, sh


def slit(w=0.16, h=1.0, z0=2.0):
    """An arrow slit: a dark recess, and its stone dressing round it."""
    dark = box(-w / 2, w / 2, -0.015, 0.0, z0, z0 + h)
    dress = Mesh()
    f = 0.1
    dress.add(box(-w / 2 - f, -w / 2, -0.05, 0, z0 - f, z0 + h + f))
    dress.add(box(w / 2, w / 2 + f, -0.05, 0, z0 - f, z0 + h + f))
    dress.add(box(-w / 2, w / 2, -0.05, 0, z0 + h, z0 + h + f))
    dress.add(box(-w / 2, w / 2, -0.05, 0, z0 - f, z0))
    return dark, dress


def door(w=1.0, h=2.05, frame=0.1, arched=False):
    """(door, frame) meshes of a door."""
    d = Mesh()
    d.add(box(-w / 2, w / 2, -0.04, 0, 0, h))
    fr = Mesh()
    fr.add(box(-w / 2 - frame, -w / 2, -0.08, 0, 0, h + frame))
    fr.add(box(w / 2, w / 2 + frame, -0.08, 0, 0, h + frame))
    fr.add(box(-w / 2 - frame, w / 2 + frame, -0.08, 0, h, h + frame))
    if arched:
        # a round head over it, of the door's own boards
        n = 8
        r = w / 2
        pts = [(r * math.cos(math.pi * i / n), h + r * math.sin(math.pi * i / n)) for i in range(n + 1)]
        for i in range(n):
            (xa, za), (xb, zb) = pts[i], pts[i + 1]
            d.poly([(0.0, -0.04, h), (xa, -0.04, za), (xb, -0.04, zb)])
    return d, fr


def on_wall(mesh, side, W, D, along=0.0):
    """A fitting built in a wall's frame put on the side ('front' -y, 'back' +y, 'left' -x, 'right' +x)
    of a W x D block, `along` the wall from its middle (to the right as one faces the wall)."""
    if side == "front":
        M = T(along, -D / 2, 0)
    elif side == "back":
        M = T(-along, D / 2, 0) @ Rz(180)
    elif side == "right":
        M = T(W / 2, along, 0) @ Rz(90)
    else:
        M = T(-W / 2, -along, 0) @ Rz(-90)
    return mesh.moved(M)


def beam(a, b, size=0.14, out=0.05):
    """A square timber from a to b (points in a wall's frame: x along, z up), standing `out` proud of it."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    m = box(0, L, -out, 0, -size / 2, size / 2)
    return m.moved(T(a[0], 0, a[1]) @ Ry(-ang))
