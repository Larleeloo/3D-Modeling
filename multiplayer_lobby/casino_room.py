"""
Larson's Casino: the arcade's casino, made in Blender from code, for Larson's
Multiplayer Game. Players reach it through the free-standing doorway by the
arcade's prize counter (arcade_room.py's casino door): a portal, with the casino
behind it in a space of its own. Run it as the arcade room is run (a Python with
Blender's bpy module):

    python casino_room.py [out_dir]
    blender --background --python casino_room.py -- [out_dir]

It writes, to out_dir (export/ by default):

    casino_room.glb     the casino, decorated, with what the game needs marked in it
    casino_room.blend   the same, to open and change by hand

and the textures it uses to textures/ (made by casino_art.py).

The casino's own coordinates are used throughout: metres, y up, its entrance in
the middle of the front wall (toward +z), a yaw of 0 facing +z. The game stands
the casino in a space of its own, away from the arcade, and joins the two at the
doorway (see PORTAL_arcade below).

The hall is 34 m across, 27.8 m deep and 6 m high, a painted dome over its
middle. From the entrance a red carpet runs between velvet ropes to the domed
middle under the great chandelier. To either side of it stand the slot machines,
four banks of eight; on the left the two craps tables and, along the left wall,
the bar; on the right the two roulette tables and the piano on its stage; in the
back left corner the poker room's three Texas hold'em tables, in the back right
the four blackjack tables, and on the back wall the cashier's cage between the
two big wheels.

What the game reads (as from arcade_room.glb - COL_, USE_ and the lamps, see
arcade_room.py) and:

    PORTAL_arcade   the entrance, a doorway onto the arcade: the middle of its sill, on the plane
                    where the two places meet; custom properties "to" ("arcade"), "yaw" (the way
                    its front faces: into the casino) and "width" and "height" (its opening, metres)
    ENV             the light round the casino, as a theme's THEME empty: sky, ground, fog,
                    fog_density, clear

Its USE_ markers are all of kind "casino": the tables, the slot machines, the big
wheels, the bar and the cashier (the poker, roulette and blackjack tables and the
slot machines are played; the rest's games come later), and SEAT_<table>_<n> marks
where a player sits at the poker, roulette and blackjack tables and on a slot
machine's stool (SEAT_slots_<nn>_0). The roulette wheels' turning parts and their balls,
and the slot machines' reels behind the openings in their bezels, are the game's
to turn and roll (poker_props.glb, casino_props.py). It has no SPAWN_ (players
arrive in the arcade) and no more than 32 lamps (the most the game lights at once).
"""

import math
import os
import sys
import time

import bpy  # (first: bmesh comes with it)
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import arcade_room as AR  # noqa: E402
from arcade_room import G, Builder, material, collection, empty, swatch_uv  # noqa: E402
import casino_art as CA  # noqa: E402

FONTS = os.path.join(HERE, "fonts")


def log(*a):
    print("[casino]", *a, flush=True)


# ------------------------------------------------------------------ the hall's measures

X0, X1, Z0 = -17.0, 17.0, -14.0
ZP = 14.0                   # the plane the casino and the arcade meet on: the doorway's middle
ZF = ZP - AR.CASINO_DOOR_HALF   # the front wall's inside face: the reveal is as deep as the arcade door's
#                                 jambs are in front of their portal, so the two make one doorway
H = 6.0                     # the walls' height (the dome rises over the middle)
DOOR_W, DOOR_H = AR.CASINO_DOOR_W, AR.CASINO_DOOR_H    # the doorway's opening: the arcade's casino door's
DOME_R, DOME_TOP = 5.5, 9.4
WAINSCOT = 1.2
FRIEZE = 5.25               # where the wallpaper stops and the frieze and cornice begin

# the casino's colours (0..1)
GOLD = (0.83, 0.6, 0.22)
WARM = (1.0, 0.82, 0.55)    # the lamps' light


def rgb(c):
    return tuple(v / 255 for v in c)


# ------------------------------------------------------------------ an object's own axes

class Frame:
    """Where an object stands and which way it faces: its origin (x, y, z), its front toward yaw
    (degrees, 0: +z). Its own x is the right of someone facing its front (so its own left), y up, z
    its front: at a yaw of 0, the casino's own x, y and z."""

    def __init__(self, x, z, yaw=0.0, y=0.0):
        a = math.radians(yaw)
        self.yaw = yaw
        self.o = Vector((x, y, z))
        self.f = Vector((math.sin(a), 0.0, math.cos(a)))
        self.r = Vector((math.cos(a), 0.0, -math.sin(a)))

    def p(self, lx, ly, lz):
        return self.o + self.r * lx + Vector((0.0, ly, 0.0)) + self.f * lz

    def d(self, lx, ly, lz):
        return self.r * lx + Vector((0.0, ly, 0.0)) + self.f * lz

    def sub(self, lx, lz, dyaw=0.0, ly=0.0):
        """A frame within this one, at (lx, ly, lz), turned dyaw more."""
        q = self.p(lx, ly, lz)
        return Frame(q.x, q.z, self.yaw + dyaw, q.y)

    def box_bounds(self, lo, hi):
        """The game's axis-aligned bounds of a box from lo to hi in these axes."""
        pts = [self.p(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        return (min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)), \
               (max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))


WORLD = Frame(0, 0, 0)      # the hall's own axes


# ------------------------------------------------------------------ shapes

def face_uv(pts, n, tile=1.0, rect=None):
    """UVs for a face (local points pts, its outward normal n): across and up as someone facing it
    sees them (on a top, up is away: -z; on a bottom, +z), in metres over tile, or rect (u0, v0, u1,
    v1) over the face's extent."""
    if abs(n[1]) > 0.7:
        across, up = Vector((1, 0, 0)), Vector((0, 0, -1 if n[1] > 0 else 1))
    else:
        nn = Vector((n[0], 0, n[2])).normalized()
        across, up = Vector((0, 1, 0)).cross(nn), Vector((0, 1, 0))
    us = [Vector(p).dot(across) for p in pts]
    vs = [Vector(p).dot(up) for p in pts]
    if rect is not None:
        u0, v0, u1, v1 = rect
        return [(u0 + (u1 - u0) * (a - min(us)) / max(1e-9, max(us) - min(us)),
                 v0 + (v1 - v0) * (c - min(vs)) / max(1e-9, max(vs) - min(vs))) for a, c in zip(us, vs)]
    return [(a / tile, c / tile) for a, c in zip(us, vs)]


def obox(b, fr, lo, hi, m, tile=1.0, rects=None, faces="all", swatch=None):
    """A box from lo to hi in fr's axes, its faces outward: textured tile metres to a repeat, or one of
    rects ({"+z": (u0, v0, u1, v1), ...}: that face shows that part of the texture) over a face."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    sides = {
        "+y": ([(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)], (0, 1, 0)),
        "-y": ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0)),
        "+x": ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0)),
        "-x": ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (-1, 0, 0)),
        "+z": ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1)),
        "-z": ([(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)], (0, 0, -1)),
    }
    for key, (pts, n) in sides.items():
        if faces != "all" and key not in faces:
            continue
        if swatch is not None:
            uvs = [swatch_uv(swatch)] * 4
        elif rects is not None and key in rects:
            uvs = face_uv(pts, n, rect=rects[key])
        else:
            uvs = face_uv(pts, n, tile)
        b.face([tuple(fr.p(*p)) for p in pts], m, uvs, tuple(fr.d(*n)))


def lathe(b, fr, prof, m, seg=24, a0=0.0, a1=None, inside=False, v_tile=None, u_tiles=1.0, swatch=None):
    """A surface turned round fr's up axis: prof [(r, y), ...] from its foot up (its outside faces
    out; inside: the other way, a bowl's or a dome's inside). u goes round it (u_tiles times), v up
    the profile (0..1, or metres over v_tile)."""
    full = a1 is None
    a1 = 2 * math.pi if full else a1
    angles = [a0 + (a1 - a0) * k / seg for k in range(seg + 1)]
    lens = [0.0]
    for (ra, ya), (rb, yb) in zip(prof, prof[1:]):
        lens.append(lens[-1] + math.hypot(rb - ra, yb - ya))
    total = max(lens[-1], 1e-9)
    vs = [(L / v_tile) if v_tile else L / total for L in lens]

    def pt(r, y, a):
        return fr.p(r * math.cos(a), y, r * math.sin(a))

    for j in range(len(prof) - 1):
        (ra, ya), (rb, yb) = prof[j], prof[j + 1]
        dr, dy = rb - ra, yb - ya
        if abs(dr) < 1e-9 and abs(dy) < 1e-9:
            continue
        nr, ny = dy, -dr
        if inside:
            nr, ny = -nr, -ny
        for k in range(seg):
            a, c = angles[k], angles[k + 1]
            am = (a + c) / 2
            n = fr.d(nr * math.cos(am), ny, nr * math.sin(am))
            ua, uc = u_tiles * k / seg, u_tiles * (k + 1) / seg
            if swatch is not None:
                uv4 = [swatch_uv(swatch)] * 4
            else:
                uv4 = [(ua, vs[j]), (uc, vs[j]), (uc, vs[j + 1]), (ua, vs[j + 1])]
            if ra < 1e-6:
                b.face([tuple(pt(0, ya, a)), tuple(pt(rb, yb, c)), tuple(pt(rb, yb, a))], m,
                       [uv4[0], uv4[2], uv4[3]], tuple(n))
            elif rb < 1e-6:
                b.face([tuple(pt(ra, ya, a)), tuple(pt(ra, ya, c)), tuple(pt(0, yb, a))], m,
                       [uv4[0], uv4[1], uv4[3]], tuple(n))
            else:
                b.face([tuple(pt(ra, ya, a)), tuple(pt(ra, ya, c)), tuple(pt(rb, yb, c)), tuple(pt(rb, yb, a))], m,
                       uv4, tuple(n))


def curved_back(b, fr, r_in, r_out, y0, y1, a0, a1, pad, shell, seg=8):
    """A chair's curved back round fr's up axis, from angle a0 to a1 (radians: x = r cos a, z = r sin a):
    `pad` on the side leant on (toward the axis), a shell of `shell` round the outside, a rounded top, a flat
    bottom and both ends closed - solid from every side."""
    h = (r_out - r_in) * 0.6
    rm = (r_in + r_out) / 2
    lathe(b, fr, [(r_out, y0), (r_out, y1)], shell, seg=seg, a0=a0, a1=a1)
    lathe(b, fr, [(r_out, y1), (rm, y1 + h), (r_in, y1)], shell, seg=seg, a0=a0, a1=a1)
    lathe(b, fr, [(r_in, y0), (r_in, y1)], pad, seg=seg, a0=a0, a1=a1, inside=True)
    lathe(b, fr, [(r_in, y0), (r_out, y0)], shell, seg=seg, a0=a0, a1=a1)
    end = [(r_in, y0), (r_out, y0), (r_out, y1), (rm, y1 + h), (r_in, y1)]
    for a, s in ((a0, -1.0), (a1, 1.0)):
        b.face([tuple(fr.p(r * math.cos(a), y, r * math.sin(a))) for r, y in end], shell, None,
               tuple(fr.d(-math.sin(a) * s, 0.0, math.cos(a) * s)))


def disc(b, fr, r, y, m, seg=32, down=False, uvf=None, swatch=None):
    """A flat round face at height y in fr's axes, facing up (or down); uvf(lx, lz) gives its UVs."""
    pts = [(r * math.cos(2 * math.pi * k / seg), y, r * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
    if swatch is not None:
        uvs = [swatch_uv(swatch)] * seg
    elif uvf is not None:
        uvs = [uvf(p[0], p[2]) for p in pts]
    else:
        uvs = [(0.5 + p[0] / (2 * r), 0.5 - p[2] / (2 * r)) for p in pts]
    b.face([tuple(fr.p(*p)) for p in pts], m, uvs, tuple(fr.d(0, -1 if down else 1, 0)))


def vdisc(b, fr, r, ly, lz, m, seg=48, uvf=None, back=False):
    """A round face standing upright at (0, ly, lz) in fr's axes, facing fr's front (back: its back)."""
    pts = [(r * math.cos(2 * math.pi * k / seg), ly + r * math.sin(2 * math.pi * k / seg), lz) for k in range(seg)]
    if uvf is None:
        uvs = [(0.5 + p[0] / (2 * r), 0.5 + (p[1] - ly) / (2 * r)) for p in pts]
    else:
        uvs = [uvf(p[0], p[1] - ly) for p in pts]
    b.face([tuple(fr.p(*p)) for p in pts], m, uvs, tuple(fr.d(0, 0, -1 if back else 1)))


def tube(b, p0, p1, r, m, seg=8, caps=True, swatch=None):
    """A rod from p0 to p1 (game coordinates)."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    if d.length < 1e-6:
        return
    b.cylinder(tuple(p0), tuple(d.normalized()), r, d.length, m, seg=seg, caps=caps, swatch=swatch)


def outline_normals(path):
    """The outward normal (x, z) at each point of a closed path [(x, z)] (either way round)."""
    n = len(path)
    area = sum(path[i][0] * path[(i + 1) % n][1] - path[(i + 1) % n][0] * path[i][1] for i in range(n))
    s = 1 if area > 0 else -1
    out = []
    for i in range(n):
        ax, az = path[i - 1]
        bx, bz = path[i]
        cx, cz = path[(i + 1) % n]
        e1 = Vector((bx - ax, bz - az)).normalized()
        e2 = Vector((cx - bx, cz - bz)).normalized()
        n1 = Vector((e1.y, -e1.x)) * s
        n2 = Vector((e2.y, -e2.x)) * s
        m = n1 + n2
        m = m.normalized() if m.length > 1e-9 else n1
        k = max(0.35, m.dot(n1))
        out.append((m.x / k, m.y / k))
    return out


def sweep(b, fr, path, prof, m, tile=None, swatch=None, closed=True):
    """A profile [(out, y), ...] swept round a closed path [(lx, lz)] in fr's axes: each profile point
    out metres outward of the path (negative: inward), y up. Its faces face away from the profile's
    left as it is walked (walk a profile outward and up: the faces look out and up)."""
    nrm = outline_normals(path)
    n = len(path)
    rings = [[(path[i][0] + nrm[i][0] * o, y, path[i][1] + nrm[i][1] * o) for i in range(n)] for o, y in prof]
    seglen = [0.0]
    for i in range(n):
        j = (i + 1) % n
        seglen.append(seglen[-1] + math.hypot(path[j][0] - path[i][0], path[j][1] - path[i][1]))
    plen = [0.0]
    for (oa, ya), (ob, yb) in zip(prof, prof[1:]):
        plen.append(plen[-1] + math.hypot(ob - oa, yb - ya))
    last = n if closed else n - 1
    for j in range(len(prof) - 1):
        do, dy = prof[j + 1][0] - prof[j][0], prof[j + 1][1] - prof[j][1]
        for i in range(last):
            i2 = (i + 1) % n
            mx, mz = (nrm[i][0] + nrm[i2][0]) / 2, (nrm[i][1] + nrm[i2][1]) / 2
            ml = max(1e-9, math.hypot(mx, mz))
            n_local = (dy * mx / ml, -do, dy * mz / ml)
            pts = [rings[j][i], rings[j][i2], rings[j + 1][i2], rings[j + 1][i]]
            if swatch is not None:
                uvs = [swatch_uv(swatch)] * 4
            elif tile is not None:
                uvs = [(seglen[i] / tile, plen[j] / tile), (seglen[i + 1] / tile, plen[j] / tile),
                       (seglen[i + 1] / tile, plen[j + 1] / tile), (seglen[i] / tile, plen[j + 1] / tile)]
            else:
                uvs = None
            b.face([tuple(fr.p(*p)) for p in pts], m, uvs, tuple(fr.d(*n_local)))


def grand_outline():
    """A grand piano's case seen from above, its keyboard along z = 0 (x -0.74..0.74), the straight bass side
    on the left, the bentside curving in on the right and round to the tail."""
    def bez(p0, p1, p2, p3, n):
        out = []
        for i in range(n):
            t = i / n
            a, b_, c, d = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3
            out.append((a * p0[0] + b_ * p1[0] + c * p2[0] + d * p3[0], a * p0[1] + b_ * p1[1] + c * p2[1] + d * p3[1]))
        return out
    return ([(-0.74, 0.0), (0.74, 0.0)]
            + bez((0.74, -0.3), (0.74, -0.75), (0.3, -0.85), (0.22, -1.35), 7)
            + bez((0.22, -1.35), (0.16, -1.75), (-0.2, -1.92), (-0.5, -1.86), 6)
            + bez((-0.5, -1.86), (-0.66, -1.83), (-0.74, -1.74), (-0.74, -1.6), 3)
            + [(-0.74, -1.6)])


def inset(path, d):
    """A closed path [(lx, lz)] moved d metres inward."""
    nrm = outline_normals(path)
    return [(x - nx * d, z - nz * d) for (x, z), (nx, nz) in zip(path, nrm)]


def clip_z(path, zmax):
    """The part of a closed path [(lx, lz)] with lz <= zmax."""
    out = []
    n = len(path)
    for i in range(n):
        a, c = path[i], path[(i + 1) % n]
        ina, inc = a[1] <= zmax, c[1] <= zmax
        if ina:
            out.append(a)
        if ina != inc:
            t = (zmax - a[1]) / (c[1] - a[1])
            out.append((a[0] + t * (c[0] - a[0]), zmax))
    return out


def outline_min_z(path, x):
    """The furthest-back (smallest) lz where the line lx = x crosses a closed path, or None."""
    best = None
    n = len(path)
    for i in range(n):
        (x0, z0), (x1, z1) = path[i], path[(i + 1) % n]
        if (x0 - x) * (x1 - x) <= 0 and x0 != x1:
            z = z0 + (x - x0) / (x1 - x0) * (z1 - z0)
            best = z if best is None else min(best, z)
    return best


def slab(b, fr, pts, n, t, m):
    """A flat polygon pts (fr's coordinates) thickened t metres along the unit normal n: its two faces and
    its edge all round."""
    top = [(x + n[0] * t, y + n[1] * t, z + n[2] * t) for x, y, z in pts]
    b.face([tuple(fr.p(*p)) for p in top], m, None, tuple(fr.d(*n)))
    b.face([tuple(fr.p(*p)) for p in pts], m, None, tuple(fr.d(-n[0], -n[1], -n[2])))
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    cz = sum(p[2] for p in pts) / len(pts)
    k = len(pts)
    for i in range(k):
        a, c = Vector(pts[i]), Vector(pts[(i + 1) % k])
        side = (c - a).cross(Vector(n))
        if side.length < 1e-9:
            continue
        side.normalize()
        if side.dot((a + c) / 2 - Vector((cx, cy, cz))) < 0:
            side = -side
        b.face([tuple(fr.p(*p)) for p in (pts[i], pts[(i + 1) % k], top[(i + 1) % k], top[i])], m, None,
               tuple(fr.d(*side)))


def flat(b, fr, path, y, m, uvf=None, down=False, tile=1.0):
    """A flat face over a convex path [(lx, lz)] at height y, facing up (or down)."""
    pts = [(x, y, z) for x, z in path]
    uvs = [uvf(x, z) for x, z in path] if uvf else [(x / tile, -z / tile) for x, z in path]
    b.face([tuple(fr.p(*p)) for p in pts], m, uvs, tuple(fr.d(0, -1 if down else 1, 0)))


def prism(b, fr, path, y0, y1, m, top=None, top_uvf=None, bottom=False, tile=1.0):
    """A convex path [(lx, lz)] stood up from y0 to y1: its sides in m, its top in top (or m)."""
    sweep(b, fr, path, [(0, y0), (0, y1)], m, tile=tile)
    flat(b, fr, path, y1, top or m, top_uvf, tile=tile)
    if bottom:
        flat(b, fr, path, y0, m, down=True, tile=tile)


def stadium(L, W, n=10):
    """A racetrack's outline, L long (along x) and W wide, its ends round (n points to each)."""
    r = W / 2
    c = L / 2 - r
    pts = []
    for k in range(n + 1):
        a = -math.pi / 2 + math.pi * k / n
        pts.append((c + r * math.cos(a), r * math.sin(a)))
    for k in range(n + 1):
        a = math.pi / 2 + math.pi * k / n
        pts.append((-c + r * math.cos(a), r * math.sin(a)))
    return pts


def rrect(L, W, r, n=5):
    """A rectangle L x W (centred), its corners rounded r."""
    pts = []
    for cx, cz, a0 in ((L / 2 - r, W / 2 - r, 0.0), (-L / 2 + r, W / 2 - r, 90.0), (-L / 2 + r, -W / 2 + r, 180.0),
                       (L / 2 - r, -W / 2 + r, 270.0)):
        for k in range(n + 1):
            a = math.radians(a0 + 90.0 * k / n)
            pts.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    return pts


def circle(r, n=32, cx=0.0, cz=0.0):
    return [(cx + r * math.cos(2 * math.pi * k / n), cz + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def octa(b, c, r, h, m):
    """A crystal drop: an octahedron, r across and h high, at c (game)."""
    x, y, z = c
    top, bot = (x, y + h / 2, z), (x, y - h / 2, z)
    ring = [(x + r, y, z), (x, y, z + r), (x - r, y, z), (x, y, z - r)]
    for i in range(4):
        a, c2 = ring[i], ring[(i + 1) % 4]
        mid = Vector(((a[0] + c2[0]) / 2 - x, 0, (a[2] + c2[2]) / 2 - z))
        b.face([a, c2, top], m, None, tuple(mid + Vector((0, 0.3, 0))))
        b.face([c2, a, bot], m, None, tuple(mid - Vector((0, 0.3, 0))))


# ------------------------------------------------------------------ lettering

_fonts = {}


def font(kind="bold"):
    if kind not in _fonts:
        name = {"bold": "LiberationSerif-Bold.ttf", "regular": "LiberationSerif-Regular.ttf",
                "italic": "LiberationSerif-Italic.ttf"}[kind]
        _fonts[kind] = bpy.data.fonts.load(os.path.join(FONTS, name), check_existing=True)
    return _fonts[kind]


def lettering(name, text, size, m, coll, at, yaw_deg, depth=0.03, kind="bold", spacing=1.0, align='CENTER'):
    """Lettering standing upright at at (the casino's coordinates), facing yaw_deg, size high, in
    Liberation Serif (fonts/), made a mesh."""
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body = text
    cu.font = font(kind)
    cu.size = size
    cu.space_character = spacing
    cu.align_x = align
    cu.align_y = 'CENTER'
    cu.extrude = depth / 2
    cu.resolution_u = 2
    tmp = bpy.data.objects.new(name + "_curve", cu)
    coll.objects.link(tmp)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg))
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    ob.location = G(*at)
    ob.rotation_euler = (math.pi / 2, 0, math.radians(yaw_deg))
    coll.objects.link(ob)
    return ob


# ------------------------------------------------------------------ the casino

# the walls, each as a frame on it facing into the hall: x along it, z out of it (from the back wall
# round by the right one); and where along each the features stand
WALLS = {
    "back": Frame(0.0, Z0, 0.0),
    "front": Frame(0.0, ZF, 180.0),
    "left": Frame(X0, 0.0, 90.0),
    "right": Frame(X1, 0.0, -90.0),
}
# (each wall's extent along its own x: the back and front x itself (the front's reversed), the left -z,
# the right z)
SPAN = {"back": (X0, X1), "front": (-X1, -X0), "left": (-ZF, -Z0), "right": (Z0, ZF)}


class Casino:
    def __init__(self):
        self.coll = collection("casino")
        self.marks = collection("markers")
        self.lights = collection("lights")
        self.b = Builder()
        self.ncol = 0
        self.nuse = 0
        self.nlamp = 0
        wood = dict(tex="casino_wood.jpg", rough=0.38)
        self.m = {
            "carpet": material("casino_carpet", tex="casino_carpet.png", rough=0.92),
            "carpet_blue": material("casino_carpet_blue", tex="casino_carpet_blue.png", rough=0.92),
            "marble_floor": material("casino_marble_floor", tex="casino_marble_floor.jpg", rough=0.18),
            "medallion": material("casino_medallion", tex="casino_medallion.jpg", rough=0.18),
            "marble": material("casino_marble", tex="casino_marble.jpg", rough=0.22),
            "damask": material("casino_damask", tex="casino_damask.jpg", rough=0.75),
            "wainscot": material("casino_wainscot", tex="casino_wainscot.jpg", rough=0.42),
            "wood": material("casino_mahogany", **wood),
            "planks": material("casino_planks", tex="casino_planks.jpg", rough=0.4),
            "coffer": material("casino_coffer", tex="casino_coffer.jpg", rough=0.8),
            "fresco": material("casino_fresco", color=(0.0, 0.0, 0.0), tex="casino_fresco.jpg", rough=0.9,
                               emit_tex=True, strength=0.55),
            "velvet": material("casino_velvet", tex="casino_velvet.png", rough=0.95),
            "runner": material("casino_runner", color=(0.42, 0.03, 0.06), rough=0.95),
            "cream": material("casino_plaster", color=(0.86, 0.8, 0.68), rough=0.7),
            "gold": material("casino_gold", color=GOLD, rough=0.32, metal=0.45, emit=(0.95, 0.68, 0.28),
                             strength=0.12),
            "brass": material("casino_brass", color=(0.72, 0.52, 0.22), rough=0.3, metal=0.55),
            "lacquer": material("casino_lacquer", color=(0.018, 0.016, 0.02), rough=0.18),
            "leather": material("casino_leather", color=(0.2, 0.03, 0.04), rough=0.55),
            "leather_black": material("casino_leather_black", color=(0.035, 0.03, 0.03), rough=0.5),
            "rubber": material("casino_rail_rubber", color=(0.05, 0.05, 0.055), rough=0.7),
            "bulb": material("casino_bulb", color=(1.0, 0.88, 0.62), emit=(1.0, 0.82, 0.5), strength=7.0),
            "shade_glow": material("casino_shade_glow", color=(1.0, 0.9, 0.7), emit=(1.0, 0.85, 0.6),
                                   strength=3.0),
            "crystal": material("casino_crystal", color=(0.92, 0.96, 1.0), rough=0.05, alpha=0.55,
                                emit=(1.0, 0.95, 0.85), strength=0.9),
            "glass": material("casino_glass", color=(0.6, 0.68, 0.72), rough=0.05, alpha=0.22, double=True),
            "mirror": material("casino_mirror", color=(0.75, 0.78, 0.82), rough=0.06, metal=1.0),
            "sign": material("casino_sign_gold", color=(1.0, 0.82, 0.45), emit=(1.0, 0.78, 0.38), strength=3.5),
            "night": material("casino_oculus", color=(0.0, 0.0, 0.0), emit=(0.35, 0.45, 0.8), strength=1.2),
            "white": material("casino_ivory", color=(0.9, 0.87, 0.8), rough=0.35),
            "red": material("casino_red", color=(0.55, 0.03, 0.05), rough=0.3),
            "leaf": material("casino_leaf", color=(0.08, 0.3, 0.1), rough=0.7, double=True),
            "soil": material("casino_soil", color=(0.08, 0.05, 0.03), rough=1.0),
            "banker": material("casino_banker_green", color=(0.02, 0.25, 0.08), emit=(0.1, 0.6, 0.2),
                               strength=0.8, rough=0.2),
            "swatch": material("casino_swatch", tex="arcade_swatch.png", rough=0.3),
            "bottles": material("casino_bottles", tex="arcade_swatch.png", rough=0.08, alpha=0.8),
        }
        for k, theme in enumerate(CA.SLOT_THEMES):
            self.m[f"slot_{k}"] = material(f"casino_slot_{k}", color=(0.05, 0.05, 0.05), tex=f"slot_art_{k}.png",
                                           rough=0.25, emit_tex=True, strength=1.4)
            top = rgb(theme[1])
            self.m[f"slot_body_{k}"] = material(f"casino_slot_body_{k}", color=tuple(v * 0.55 for v in top),
                                                rough=0.22, metal=0.2)
            self.m[f"slot_lamp_{k}"] = material(f"casino_slot_lamp_{k}", color=top, emit=top, strength=5.0)
        # the dark well the reels turn in, and the glass over them (see-through: its picture's own alpha)
        self.m["slot_well"] = material("casino_slot_well", color=(0.012, 0.01, 0.01), rough=0.95)
        glass = material("casino_slot_glass", tex="slot_glass.png", rough=0.06, alpha=1.0)
        nodes = glass.node_tree.nodes
        pic = next(n for n in nodes if n.type == 'TEX_IMAGE')
        glass.node_tree.links.new(pic.outputs["Alpha"], nodes.get("Principled BSDF").inputs["Alpha"])
        self.m["slot_glass"] = glass
        for name, tex in (("felt_poker", "felt_poker.jpg"), ("felt_blackjack", "felt_blackjack.jpg"),
                          ("felt_roulette", "felt_roulette.jpg"), ("felt_craps", "felt_craps.jpg"),
                          ("felt_wheel", "felt_wheel.jpg")):
            self.m[name] = material("casino_" + name, tex=tex, rough=0.95)
        self.m["big_six"] = material("casino_big_six", color=(0.05, 0.05, 0.05), tex="big_six_wheel.png",
                                     rough=0.3, emit_tex=True, strength=0.35)
        self.m["cards"] = material("casino_cards", tex="casino_cards.png", rough=0.4)
        self.m["chips"] = material("casino_chips", tex="casino_chips.png", rough=0.35)
        for name in ("sunset", "harbour"):
            self.m["painting_" + name] = material("casino_painting_" + name, tex=f"casino_painting_{name}.jpg",
                                                  rough=0.5)

    # --- what the game reads

    def col(self, name, lo, hi):
        """A solid box (the casino's coordinates)."""
        self.ncol += 1
        c = [(lo[i] + hi[i]) / 2 for i in range(3)]
        h = [(hi[i] - lo[i]) / 2 for i in range(3)]
        empty(f"COL_{name}", self.marks, G(*c), 'CUBE', 1.0, (h[0], h[2], h[1]))

    def col_box(self, name, fr, lo, hi):
        """A solid box round a box in fr's axes (its bounds, upright)."""
        a, b = fr.box_bounds(lo, hi)
        self.col(name, a, b)

    def use(self, ident, label, x, z, radius, facing):
        """Something to use: walked up to at (x, z) within radius, facing (degrees)."""
        self.nuse += 1
        empty(f"USE_{ident}", self.marks, G(x, 0.0, z), 'SPHERE', 0.25,
              props={"kind": "casino", "label": label, "radius": float(radius), "facing": float(facing)})

    def seat_mark(self, usable, index, fr):
        """A chair to sit in at usable: SEAT_<usable>_<index> on the floor at fr's middle, facing fr's way."""
        empty(f"SEAT_{usable}_{index}", self.marks, G(fr.o.x, 0.0, fr.o.z), 'SINGLE_ARROW', 0.3,
              props={"usable": usable, "index": int(index), "yaw": float(fr.yaw % 360.0)})

    def use_at(self, ident, label, fr, lz, radius):
        """Used from lz in front of fr (facing it)."""
        p = fr.p(0, 0, lz)
        self.use(ident, label, p.x, p.z, radius, (fr.yaw + 180.0) % 360.0)

    def lamp(self, name, x, y, z, color, watts, rng):
        self.nlamp += 1
        AR.lamp(f"casino_{name}", self.lights, x, y, z, color, watts, rng)

    # --- the hall

    def shell(self):
        b, m = self.b, self.m
        # the floor: carpet, and over it the entrance's marble, the runner and the domed middle
        flat(b, WORLD, [(X0, Z0), (X1, Z0), (X1, ZF), (X0, ZF)], 0.0, m["carpet"],
             uvf=lambda x, z: (x / 3.0, -z / 3.0))
        vx = 3.4
        flat(b, WORLD, [(-vx, 9.4), (vx, 9.4), (vx, ZF), (-vx, ZF)], 0.003, m["marble_floor"],
             uvf=lambda x, z: (x / 2.0, -z / 2.0))
        for x0, x1, z0, z1 in ((-vx - 0.1, -vx, 9.3, ZF), (vx, vx + 0.1, 9.3, ZF), (-vx - 0.1, vx + 0.1, 9.3, 9.4)):
            flat(b, WORLD, [(x0, z0), (x1, z0), (x1, z1), (x0, z1)], 0.004, m["gold"])
        plaza = circle(DOME_R, 72)
        flat(b, WORLD, plaza, 0.003, m["marble_floor"], uvf=lambda x, z: (x / 2.0, -z / 2.0))
        sweep(b, WORLD, plaza, [(0.0, 0.004), (0.14, 0.004)], m["gold"])
        flat(b, WORLD, circle(2.3, 64), 0.005, m["medallion"],
             uvf=lambda x, z: (0.5 + x / 4.6, 0.5 - z / 4.6))
        # the red carpet in, edged in gold
        rz1 = math.sqrt(DOME_R ** 2 - 0.9 ** 2) - 0.02
        flat(b, WORLD, [(-0.9, rz1), (0.9, rz1), (0.9, ZF), (-0.9, ZF)], 0.007, m["runner"])
        for x0 in (-0.96, 0.9):
            flat(b, WORLD, [(x0, rz1), (x0 + 0.06, rz1), (x0 + 0.06, ZF), (x0, ZF)], 0.008, m["gold"])
        # the poker room's blue carpet, edged in gold
        px0, px1, pz0, pz1 = -16.9, -6.4, -13.9, -4.4
        flat(b, WORLD, [(px0, pz0), (px1, pz0), (px1, pz1), (px0, pz1)], 0.002, m["carpet_blue"],
             uvf=lambda x, z: (x / 3.0, -z / 3.0))
        sweep(b, WORLD, [(px0, pz0), (px1, pz0), (px1, pz1), (px0, pz1)], [(-0.12, 0.0035), (0.0, 0.0035)],
              m["gold"])

        # the walls: mahogany panelling, a gilt rail, damask, a frieze and a cornice
        for name, fr in WALLS.items():
            a0, a1 = SPAN[name]
            pieces = [(a0, a1)]
            if name == "front":
                pieces = [(a0, -DOOR_W / 2), (DOOR_W / 2, a1)]
            for p0, p1 in pieces:
                obox(b, fr, (p0, 0.0, -0.1), (p1, WAINSCOT, 0.0), m["wainscot"], tile=1.2, faces=("+z",))
                obox(b, fr, (p0, WAINSCOT, -0.1), (p1, FRIEZE, 0.0), m["damask"], tile=1.0, faces=("+z",))
                obox(b, fr, (p0, WAINSCOT - 0.04, 0.0), (p1, WAINSCOT + 0.05, 0.04), m["gold"], faces=("+z", "+y", "-y"))
                obox(b, fr, (p0, 0.0, 0.0), (p1, 0.14, 0.025), m["wood"], tile=0.8, faces=("+z", "+y"))
            obox(b, fr, (a0, FRIEZE, -0.1), (a1, H, 0.0), m["cream"], faces=("+z",))
            # the cornice, stepping out toward the ceiling, gilt edges
            for y0, y1, d, mat in ((FRIEZE, FRIEZE + 0.06, 0.05, m["gold"]), (FRIEZE + 0.3, FRIEZE + 0.38, 0.06, m["gold"]),
                                   (FRIEZE + 0.38, FRIEZE + 0.52, 0.12, m["cream"]),
                                   (FRIEZE + 0.52, FRIEZE + 0.58, 0.2, m["gold"]), (FRIEZE + 0.58, H, 0.26, m["cream"])):
                obox(b, fr, (a0, y0, 0.0), (a1, y1, d), mat, faces=("+z", "-y", "+y"))
            if name == "front":
                obox(b, fr, (-DOOR_W / 2, DOOR_H, -0.1), (DOOR_W / 2, FRIEZE, 0.0), m["damask"], tile=1.0, faces=("+z",))
        # walls players cannot leave by (the front's round the doorway)
        t = 0.4
        self.col("wall_back", (X0 - t, 0, Z0 - t), (X1 + t, H, Z0))
        self.col("wall_left", (X0 - t, 0, Z0), (X0, H, ZF + 0.76))
        self.col("wall_right", (X1, 0, Z0), (X1 + t, H, ZF + 0.76))
        self.col("wall_front_left", (X0, 0, ZF), (-DOOR_W / 2, H, ZF + 0.76))
        self.col("wall_front_right", (DOOR_W / 2, 0, ZF), (X1, H, ZF + 0.76))
        self.col("wall_front_over", (-DOOR_W / 2, DOOR_H, ZF), (DOOR_W / 2, H, ZF + 0.76))

    def ceiling(self):
        """The coffered ceiling, round the dome: a drum of round windows, the painted dome, gilt rings."""
        b, m = self.b, self.m
        corners = [math.atan2(z, x) for x, z in ((X1, ZF), (X0, ZF), (X0, Z0), (X1, Z0))]
        angles = sorted(set([2 * math.pi * k / 72 - math.pi for k in range(72)] + corners))

        def edge(a):
            dx, dz = math.cos(a), math.sin(a)
            ts = []
            if abs(dx) > 1e-9:
                ts += [(X1 if dx > 0 else X0) / dx]
            if abs(dz) > 1e-9:
                ts += [(ZF if dz > 0 else Z0) / dz]
            t = min(v for v in ts if v > 0)
            return dx * t, dz * t

        for i in range(len(angles)):
            a, c = angles[i], angles[(i + 1) % len(angles)]
            if c < a:
                c += 2 * math.pi
            (ex, ez), (fx, fz) = edge(a), edge(c)
            pts = [(DOME_R * math.cos(a), DOME_R * math.sin(a)), (DOME_R * math.cos(c), DOME_R * math.sin(c)),
                   (fx, fz), (ex, ez)]
            b.face([(x, H, z) for x, z in pts], m["coffer"], [(x / 2.0, z / 2.0) for x, z in pts], (0, -1, 0))
        # the gilt rings round the opening, and the drum (a ring of round windows onto the night sky)
        lathe(b, WORLD, [(DOME_R + 0.45, H), (DOME_R + 0.45, H - 0.08), (DOME_R + 0.3, H - 0.14),
                         (DOME_R + 0.12, H - 0.26), (DOME_R, H - 0.26), (DOME_R, H)], m["gold"], seg=72)
        drum = 0.9
        lathe(b, WORLD, [(DOME_R, H), (DOME_R, H + drum)], m["cream"], seg=72, inside=True)
        for k in range(16):
            a = 2 * math.pi * (k + 0.5) / 16
            fr = Frame(DOME_R * math.cos(a), DOME_R * math.sin(a), math.degrees(math.atan2(-math.cos(a), -math.sin(a))))
            vdisc(b, fr, 0.26, H + drum / 2, 0.012, m["night"], seg=20)
            # a gilt ring round each window
            ring = [(0.26 * math.cos(2 * math.pi * j / 20), 0.26 * math.sin(2 * math.pi * j / 20)) for j in range(20)]
            for j in range(20):
                (ax, ay), (cx, cy) = ring[j], ring[(j + 1) % 20]
                pts = [(ax, H + drum / 2 + ay, 0.013), (cx, H + drum / 2 + cy, 0.013),
                       (cx * 1.2, H + drum / 2 + cy * 1.2, 0.02), (ax * 1.2, H + drum / 2 + ay * 1.2, 0.02)]
                b.face([tuple(fr.p(*p)) for p in pts], m["gold"], None, tuple(fr.d(0, 0, 1)))
        lathe(b, WORLD, [(DOME_R, H + drum - 0.05), (DOME_R - 0.18, H + drum - 0.05), (DOME_R - 0.18, H + drum),
                         (DOME_R - 0.08, H + drum + 0.06)], m["gold"], seg=72, inside=True)
        # the dome, painted: an evening sky going to night, clouds, gold stars
        rise = DOME_TOP - (H + drum)
        prof = []
        for k in range(13):
            t = (math.pi / 2) * k / 12
            prof.append((DOME_R * math.cos(t), H + drum + rise * math.sin(t)))
        prof[-1] = (0.0, DOME_TOP)
        lathe(b, WORLD, prof, m["fresco"], seg=72, inside=True, u_tiles=2.0)
        # ribs of gold up the dome, from the drum to a ring at its crown
        for k in range(8):
            a = 2 * math.pi * k / 8
            for j in range(10):
                t0, t1 = (math.pi / 2) * j / 12, (math.pi / 2) * (j + 1) / 12
                r0, r1 = DOME_R * math.cos(t0) - 0.02, DOME_R * math.cos(t1) - 0.02
                y0, y1 = H + drum + rise * math.sin(t0), H + drum + rise * math.sin(t1)
                w = 0.07
                ca, sa = math.cos(a), math.sin(a)
                px, pz = -sa * w, ca * w
                b.face([(r0 * ca - px, y0, r0 * sa - pz), (r0 * ca + px, y0, r0 * sa + pz),
                        (r1 * ca + px, y1, r1 * sa + pz), (r1 * ca - px, y1, r1 * sa - pz)], m["gold"], None,
                       (-ca, -0.3, -sa))
        lathe(b, WORLD, [(1.05, DOME_TOP - 0.25), (0.75, DOME_TOP - 0.18), (0.5, DOME_TOP - 0.1), (0.0, DOME_TOP - 0.06)],
              m["gold"], seg=36, inside=True)

    def entrance(self):
        """The doorway onto the arcade, framed as a grand entrance: mahogany reveals, gilt pilasters, an
        entablature with the casino's name lit over it, drapes tied back either side, a rug of marble."""
        b, m = self.b, self.m
        fr = WALLS["front"]
        hw = DOOR_W / 2
        depth = ZP - ZF
        # the reveal: the opening's sides and head, as deep as the wall to the plane the arcade meets
        for s in (-1, 1):
            x = s * hw
            obox(b, fr, (min(x, x + s * 0.001), 0.0, -depth), (max(x, x + s * 0.001), DOOR_H, 0.0), m["wood"],
                 tile=0.8, faces=("-x",) if s > 0 else ("+x",))
        obox(b, fr, (-hw, DOOR_H, -depth), (hw, DOOR_H + 0.001, 0.0), m["wood"], tile=0.8, faces=("-y",))
        obox(b, fr, (-hw, -0.001, -depth), (hw, 0.006, 0.0), m["brass"], faces=("+y",))
        # the architrave round it: mahogany, a gilt bead
        for s in (-1, 1):
            obox(b, fr, (s * hw if s > 0 else -hw - 0.2, 0.0, 0.0), (hw + 0.2 if s > 0 else -hw, DOOR_H + 0.2, 0.07),
                 m["wood"], tile=0.8)
            obox(b, fr, (s * (hw + 0.005) - 0.015, 0.0, 0.07), (s * (hw + 0.005) + 0.015, DOOR_H + 0.02, 0.085),
                 m["gold"])
        obox(b, fr, (-hw - 0.2, DOOR_H, 0.0), (hw + 0.2, DOOR_H + 0.2, 0.07), m["wood"], tile=0.8)
        obox(b, fr, (-hw - 0.005, DOOR_H + 0.005, 0.07), (hw + 0.005, DOOR_H + 0.035, 0.085), m["gold"])
        # pilasters either side: marble on gilt bases, gilt capitals
        for s in (-1, 1):
            x = s * 1.55
            obox(b, fr, (x - 0.3, 0.0, 0.0), (x + 0.3, 0.42, 0.22), m["gold"])
            obox(b, fr, (x - 0.24, 0.42, 0.0), (x + 0.24, 3.05, 0.15), m["marble"], tile=1.2)
            for k in range(5):
                xx = x - 0.16 + 0.08 * k
                obox(b, fr, (xx - 0.012, 0.6, 0.15), (xx + 0.012, 2.85, 0.165), m["cream"])
            obox(b, fr, (x - 0.3, 3.05, 0.0), (x + 0.3, 3.2, 0.2), m["gold"])
            obox(b, fr, (x - 0.34, 3.2, 0.0), (x + 0.34, 3.3, 0.24), m["gold"])
        # the entablature and the lit name over it
        obox(b, fr, (-2.0, 3.3, 0.0), (2.0, 3.7, 0.2), m["wood"], tile=0.8)
        obox(b, fr, (-2.05, 3.7, 0.0), (2.05, 3.78, 0.26), m["gold"])
        obox(b, fr, (-2.0, 3.25, 0.0), (2.0, 3.3, 0.24), m["gold"])
        lettering("sign_entrance", "LARSON'S CASINO", 0.3, m["sign"], self.coll, tuple(fr.p(0, 3.5, 0.21)), 180,
                  depth=0.03)
        # a crown of bulbs along its top
        for k in range(21):
            x = -1.9 + 3.8 * k / 20
            q = fr.p(x, 3.84, 0.16)
            b.sphere(tuple(q), 0.035, m["bulb"], seg=8, rings=4)
        # drapes tied back either side, from a gilt rod
        for s in (-1, 1):
            self.drape(fr, s * 2.35, 0.75, 3.55, 0.2, gather=-s)
        tube(b, fr.p(-3.0, 3.62, 0.25), fr.p(3.0, 3.62, 0.25), 0.03, m["gold"], seg=10)
        for s in (-1, 1):
            b.sphere(tuple(fr.p(s * 3.04, 3.62, 0.25)), 0.06, m["gold"], seg=10, rings=6)
        self.lamp("entrance", 0.0, 3.1, ZF - 1.6, WARM, 70, 7.0)
        empty("PORTAL_arcade", self.marks, G(0.0, 0.0, ZP), 'PLAIN_AXES', 0.6,
              props={"to": "arcade", "yaw": 180.0, "width": DOOR_W, "height": DOOR_H})

    def drape(self, fr, x, half, top, d, gather=0):
        """A velvet drape on wall fr centred at x (its own x), half wide, hanging from top: folds, tied
        back toward gather (-1/1 its x either way) a third of the way up."""
        b, m = self.b, self.m
        cols, rows = 14, 10
        tie = 1.15
        grid = []
        for j in range(rows + 1):
            y = top * j / rows
            # narrow at the tie, flaring to the floor and to the rod
            if y < tie:
                w = half * (0.55 + 0.45 * (1 - y / tie) ** 1.5)
            else:
                w = half * (0.55 + 0.45 * ((y - tie) / (top - tie)) ** 0.8)
            shift = gather * (half - w) * 0.9
            row = []
            for i in range(cols + 1):
                u = i / cols
                xx = x + shift + (u - 0.5) * 2 * w
                zz = d + 0.06 * math.sin(u * math.pi * 6) * (0.6 + 0.4 * w / half)
                row.append((xx, y, zz))
            grid.append(row)
        for j in range(rows):
            for i in range(cols):
                pts = [grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]]
                uvs = [(i / cols * 3, j / rows), ((i + 1) / cols * 3, j / rows), ((i + 1) / cols * 3, (j + 1) / rows),
                       (i / cols * 3, (j + 1) / rows)]
                b.face([tuple(fr.p(*p)) for p in pts], m["velvet"], uvs, tuple(fr.d(0, 0, 1)))
        # the tie-back: a gold cord
        y = tie
        w = half * 0.55
        shift = gather * (half - w) * 0.9
        tube(b, fr.p(x + shift - w - 0.02, y, d + 0.08), fr.p(x + shift + w + 0.02, y, d + 0.08), 0.025, m["gold"], seg=8)

    def env(self):
        empty("ENV", self.coll, G(0, 0, 0), 'PLAIN_AXES', 0.5,
              props={"sky": [0.17, 0.13, 0.1], "ground": [0.1, 0.06, 0.045], "fog": [0.05, 0.032, 0.022],
                     "fog_density": 0.006, "clear": [0.01, 0.007, 0.005]})

    # --- seats, chips, cards, lamps over the tables

    def stool(self, fr, seat=0.72, back=True, mat=None):
        """A pedestal stool on fr (facing its front): a brass foot and column, a round leather seat, a low
        curved back."""
        b, m = self.b, self.m
        lathe(b, fr, [(0.21, 0.0), (0.21, 0.02), (0.08, 0.05), (0.035, 0.07)], m["brass"], seg=16)
        tube(b, fr.p(0, 0.06, 0), fr.p(0, seat - 0.06, 0), 0.028, m["brass"], seg=10, caps=False)
        lathe(b, fr.sub(0, 0, 0, seat * 0.4), [(0.17, -0.012), (0.17, 0.012), (0.155, 0.012)], m["brass"], seg=16)
        lathe(b, fr, [(0.06, seat - 0.075), (0.2, seat - 0.07), (0.215, seat - 0.035), (0.2, seat - 0.005),
                      (0.0, seat + 0.01)], mat or m["leather"], seg=16)
        if back:
            # (padded where it is leant on, a bentwood shell behind)
            a0, a1 = math.radians(-90 - 50), math.radians(-90 + 50)
            curved_back(b, fr, 0.17, 0.2, seat + 0.04, seat + 0.3, a0, a1, mat or m["leather"], m["wood"], seg=8)
            for a in (a0 + 0.08, a1 - 0.08):
                tube(b, fr.p(0.18 * math.cos(a), seat - 0.04, 0.18 * math.sin(a)),
                     fr.p(0.18 * math.cos(a), seat + 0.06, 0.18 * math.sin(a)), 0.012, m["brass"], seg=6)

    def armchair(self, fr):
        """A poker chair on fr: a mahogany frame on a pedestal, its seat and rounded back in leather."""
        b, m = self.b, self.m
        lathe(b, fr, [(0.26, 0.0), (0.26, 0.025), (0.06, 0.06), (0.045, 0.08)], m["lacquer"], seg=12)
        tube(b, fr.p(0, 0.07, 0), fr.p(0, 0.4, 0), 0.04, m["lacquer"], seg=10, caps=False)
        obox(b, fr, (-0.25, 0.4, -0.22), (0.25, 0.46, 0.24), m["wood"], tile=0.6)
        obox(b, fr, (-0.24, 0.46, -0.2), (0.24, 0.52, 0.23), m["leather"])
        a0, a1 = math.radians(-90 - 70), math.radians(-90 + 70)
        sub = fr.sub(0, 0.06)
        # the back: leather where it is leant on, a mahogany shell behind, under a mahogany top rail
        curved_back(b, sub, 0.24, 0.28, 0.5, 0.87, a0, a1, m["leather"], m["wood"], seg=10)
        curved_back(b, sub, 0.23, 0.29, 0.86, 0.92, a0 - 0.02, a1 + 0.02, m["wood"], m["wood"], seg=10)
        for s in (-1, 1):
            obox(b, fr, (s * 0.25 - 0.03, 0.52, -0.12), (s * 0.25 + 0.03, 0.68, 0.2), m["wood"], tile=0.6)

    def chip_stack(self, x, y, z, n, kind, r=0.021):
        """n chips of kind (CA.CHIPS: 0 white 1, 1 red 5, 2 green 25, 3 black 100, 4 purple 500, 5 gold 1K) at
        (x, y, z) (the casino's coordinates)."""
        b, mat = self.b, self.m["chips"]
        h = max(1, n) * 0.0042
        u0 = kind * 0.125
        seg = 12
        for k in range(seg):
            a, c = 2 * math.pi * k / seg, 2 * math.pi * (k + 1) / seg
            pts = [(x + r * math.cos(a), y, z + r * math.sin(a)), (x + r * math.cos(c), y, z + r * math.sin(c)),
                   (x + r * math.cos(c), y + h, z + r * math.sin(c)), (x + r * math.cos(a), y + h, z + r * math.sin(a))]
            ua, uc = u0 + 0.125 * k / seg, u0 + 0.125 * (k + 1) / seg
            b.face(pts, mat, [(ua, 0.02), (uc, 0.02), (uc, 0.48), (ua, 0.48)],
                   (math.cos((a + c) / 2), 0, math.sin((a + c) / 2)))
        top = [(x + r * math.cos(2 * math.pi * k / seg), y + h, z + r * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
        uvs = [(u0 + 0.0625 + 0.06 * math.cos(2 * math.pi * k / seg), 0.75 - 0.24 * math.sin(2 * math.pi * k / seg))
               for k in range(seg)]
        b.face(top, mat, uvs, (0, 1, 0))

    def card(self, fr, lx, lz, idx, y=0.766, turn=0.0, scale=1.25):
        """A playing card lying on fr's table at (lx, lz), CA.CARDS[idx] up (15: its back), turned turn
        degrees; read from fr's front."""
        w, h = 0.063 * scale / 2, 0.088 * scale / 2
        col, row = idx % 8, idx // 8
        u0, u1 = col / 8 + 0.002, (col + 1) / 8 - 0.002
        v1 = 1.0 - 0.5 * row - 0.002
        v0 = v1 - 180 / 512 + 0.004
        a = math.radians(turn)
        ca, sa = math.cos(a), math.sin(a)
        pts, uvs = [], []
        for (dx, dz), uv in (((-w, h), (u0, v0)), ((w, h), (u1, v0)), ((w, -h), (u1, v1)), ((-w, -h), (u0, v1))):
            pts.append(tuple(fr.p(lx + dx * ca + dz * sa, y, lz - dx * sa + dz * ca)))
            uvs.append(uv)
        self.b.face(pts, self.m["cards"], uvs, tuple(fr.d(0, 1, 0)))

    def pendant(self, name, x, z, yaw, length, y=2.35, width=0.42, watts=60, rng=4.8, lit=True):
        """A lamp hung over a table: a long brass-framed shade, glowing underneath, on two rods from the
        ceiling, and (lit) its light."""
        b, m = self.b, self.m
        fr = Frame(x, z, yaw)
        hl, hw = length / 2, width / 2
        obox(b, fr, (-hl, y, -hw), (hl, y + 0.05, hw), m["shade_glow"], faces=("-y",))
        obox(b, fr, (-hl, y + 0.05, -hw), (hl, y + 0.2, hw), m["lacquer"], faces=("+x", "-x", "+z", "-z", "+y"))
        for yy in (y + 0.03, y + 0.2):
            sweep(b, fr, [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)], [(0.0, yy - 0.03), (0.025, yy - 0.015),
                                                                       (0.0, yy)], m["brass"])
        for s in (-1, 1):
            tube(b, fr.p(s * (hl - 0.15), y + 0.2, 0), fr.p(s * (hl - 0.15), H, 0), 0.012, m["brass"], seg=6, caps=False)
        if lit:
            self.lamp(name, x, y - 0.45, z, WARM, watts, rng)

    # --- the slot machines

    def slot_machine(self, fr, k, ident):
        """A slot machine on fr (its front facing fr's), in theme k (CA.SLOT_THEMES): a lacquered cabinet in
        the theme's colour, its lit art from the cabinet's face up to the topper, three openings in its bezel
        onto the reels (which the game turns), a button deck, a lever, a lamp on top, and a stool before it
        (SEAT_<ident>_0)."""
        b, m = self.b, self.m
        body, art, top = m[f"slot_body_{k % 5}"], m[f"slot_{k % 5}"], m[f"slot_lamp_{k % 5}"]
        w, d = 0.3, 0.25
        obox(b, fr, (-w, 0.0, -d), (w, 0.08, d), m["lacquer"])
        obox(b, fr, (-w, 0.08, -d), (w, 0.74, d), body, faces=("+x", "-x", "-z"))
        obox(b, fr, (-w + 0.02, 0.1, d - 0.01), (w - 0.02, 0.72, d), art, faces=("+z",),
             rects={"+z": (0.02, 0.01, 0.98, 0.245)})
        # the button deck
        b.face([tuple(fr.p(*q)) for q in ((-w, 0.74, d), (w, 0.74, d), (w, 0.8, d + 0.12), (-w, 0.8, d + 0.12))],
               m["lacquer"], None, tuple(fr.d(0, 0.4, 1)))
        b.face([tuple(fr.p(*q)) for q in ((-w, 0.8, d + 0.12), (w, 0.8, d + 0.12), (w, 0.84, d - 0.05),
                                         (-w, 0.84, d - 0.05))], m["lacquer"], None, tuple(fr.d(0, 1, 0.3)))
        for s in (-1, 1):
            b.face([tuple(fr.p(*q)) for q in ((s * w, 0.74, d), (s * w, 0.8, d + 0.12), (s * w, 0.84, d - 0.05),
                                             (s * w, 0.74, d - 0.05))], m["lacquer"], None, tuple(fr.d(s, 0, 0)))
        for i, c in enumerate(("red", "yellow", "green", "white", "cyan")):
            x = -0.2 + 0.1 * i
            obox(b, fr, (x - 0.03, 0.805, d + 0.03), (x + 0.03, 0.83, d + 0.08), m["swatch"], swatch=c)
        # the upper cabinet: the pay table behind its glass, the reels, framed in gold
        obox(b, fr, (-w, 0.84, -d), (w, 1.55, d - 0.05), body, faces=("+x", "-x", "-z"))
        obox(b, fr, (-w + 0.02, 0.86, d - 0.06), (w - 0.02, 1.15, d - 0.05), art, faces=("+z",),
             rects={"+z": (0.02, 0.255, 0.98, 0.495)})
        self.slot_reels(fr, art)
        for lo, hi in (((-w, 1.15, d - 0.08), (w, 1.18, d - 0.04)), ((-w, 1.52, d - 0.08), (w, 1.55, d - 0.04)),
                       ((-w, 1.18, d - 0.08), (-w + 0.025, 1.52, d - 0.04)), ((w - 0.025, 1.18, d - 0.08), (w, 1.52, d - 0.04))):
            obox(b, fr, lo, hi, m["gold"])
        # the topper
        obox(b, fr, (-w - 0.02, 1.55, -d), (w + 0.02, 2.0, d - 0.02), body, faces=("+x", "-x", "-z", "+y", "-y"))
        obox(b, fr, (-w, 1.57, d - 0.03), (w, 1.98, d - 0.02), art, faces=("+z",), rects={"+z": (0.0, 0.755, 1.0, 0.995)})
        for s in (-1, 1):
            obox(b, fr, (s * w - 0.012, 0.08, d - 0.004), (s * w + 0.012, 1.55, d + 0.004), m["gold"])
        obox(b, fr, (-w - 0.03, 1.99, -d - 0.01), (w + 0.03, 2.03, d), m["gold"])
        # the lamp on top, and the lever at its right
        b.cylinder(tuple(fr.p(0, 2.03, 0)), (0, 1, 0), 0.055, 0.03, m["gold"], seg=12)
        b.cylinder(tuple(fr.p(0, 2.06, 0)), (0, 1, 0), 0.045, 0.14, top, seg=12)
        b.sphere(tuple(fr.p(0, 2.2, 0)), 0.045, m["gold"], seg=10, rings=5)
        obox(b, fr, (w, 0.95, -0.06), (w + 0.05, 1.08, 0.06), m["gold"])
        tube(b, fr.p(w + 0.04, 1.02, 0), fr.p(w + 0.07, 1.38, 0.06), 0.012, m["brass"], seg=8)
        b.sphere(tuple(fr.p(w + 0.07, 1.4, 0.06)), 0.04, m["red"], seg=10, rings=6)
        # the stool: as low as the roulette tables' (the sitting clip's seat), the hands on the button deck
        stool = fr.sub(0, d + 0.52, 180)
        self.stool(stool, seat=0.52, back=True)
        self.seat_mark(ident, 0, stool)

    def slot_reels(self, fr, art):
        """A machine's reels' window: the bezel (its art's second quarter) with an opening onto each reel, a dark
        well behind them that the reels turn in (the game draws them: casino_props.py's slot_symbol_<n>, round
        CA.SLOT_AXIS), and the glass over them, shading their top and foot."""
        b, m = self.b, self.m
        x0, x1, y0, y1, z = -0.28, 0.28, 1.18, 1.52, CA.SLOT_BEZEL_Z
        ob, ot = CA.SLOT_OPEN
        edges = [x0]
        for c in CA.SLOT_REEL_X:
            edges += [c - CA.SLOT_REEL_W / 2, c + CA.SLOT_REEL_W / 2]
        edges.append(x1)
        # (the bezel between the openings: the margins at either side and the two bars between, full height;
        # above and below the openings, a strip right across)
        rects = [(edges[2 * i], edges[2 * i + 1], ob, ot) for i in range(len(edges) // 2)]
        rects += [(x0, x1, y0, ob), (x0, x1, ot, y1)]
        for a0, a1, b0, b1 in rects:
            pts = [fr.p(a0, b0, z), fr.p(a1, b0, z), fr.p(a1, b1, z), fr.p(a0, b1, z)]
            uvs = [CA.slot_bezel_uv(a0, b0), CA.slot_bezel_uv(a1, b0), CA.slot_bezel_uv(a1, b1),
                   CA.slot_bezel_uv(a0, b1)]
            b.face([tuple(p) for p in pts], art, uvs, tuple(fr.d(0, 0, 1)))
        # the well: its back, top, foot and sides, all facing in
        zb = -0.24
        well = m["slot_well"]
        for pts, n in (([(x0, y0, zb), (x1, y0, zb), (x1, y1, zb), (x0, y1, zb)], (0, 0, 1)),
                       ([(x0, y1, zb), (x1, y1, zb), (x1, y1, z), (x0, y1, z)], (0, -1, 0)),
                       ([(x0, y0, zb), (x1, y0, zb), (x1, y0, z), (x0, y0, z)], (0, 1, 0)),
                       ([(x0, y0, zb), (x0, y1, zb), (x0, y1, z), (x0, y0, z)], (1, 0, 0)),
                       ([(x1, y0, zb), (x1, y1, zb), (x1, y1, z), (x1, y0, z)], (-1, 0, 0))):
            b.face([tuple(fr.p(*q)) for q in pts], well, None, tuple(fr.d(*n)))
        # the glass, between the reels and the bezel
        zg = CA.SLOT_AXIS[1] + CA.SLOT_DRUM_R + 0.008
        gx0, gx1 = edges[1], edges[-2]
        b.face([tuple(fr.p(gx0, ob, zg)), tuple(fr.p(gx1, ob, zg)), tuple(fr.p(gx1, ot, zg)), tuple(fr.p(gx0, ot, zg))],
               m["slot_glass"], [(0, 0), (1, 0), (1, 1), (0, 1)], tuple(fr.d(0, 0, 1)))

    def slots(self):
        """Four banks of eight slot machines, two each side of the red carpet, back to back, their faces
        to the entrance and to the middle."""
        n = 0
        for bank, (cx, cz) in enumerate(((-6.6, 10.3), (-12.0, 10.3), (6.6, 10.3), (12.0, 10.3))):
            for row, yaw in ((0, 0.0), (1, 180.0)):
                for i in range(4):
                    x = cx + (i - 1.5) * 0.64
                    z = cz + (0.255 if yaw == 0 else -0.255)
                    fr = Frame(x, z, yaw)
                    n += 1
                    k = (bank * 3 + row * 2 + i) % 5
                    self.slot_machine(fr, k, f"slots_{n:02d}")
                    # (the game finds the machine from this: 0.95 m in front of it, facing it - mp/SlotProps)
                    self.use_at(f"slots_{n:02d}", f"Slot machine {n} ({CA.SLOT_THEMES[k][0].title()})", fr, 0.95, 0.75)
            # the bank's ends: mahogany, gilt, a lit finial
            b, m = self.b, self.m
            for s in (-1, 1):
                ex = cx + s * 1.33
                fr = Frame(ex, cz, 90.0 * s)
                obox(b, fr, (-0.52, 0.0, -0.06), (0.52, 2.05, 0.06), m["wood"], tile=0.8)
                obox(b, fr, (-0.4, 0.3, 0.06), (0.4, 1.8, 0.075), m["wainscot"], tile=1.2)
                obox(b, fr, (-0.55, 2.05, -0.08), (0.55, 2.12, 0.08), m["gold"])
                lathe(b, fr.sub(0, 0, 0, 2.12), [(0.08, 0.0), (0.12, 0.08), (0.06, 0.2), (0.0, 0.26)], m["gold"], seg=12)
            self.col(f"slots_bank_{bank + 1}", (cx - 1.41, 0, cz - 0.52), (cx + 1.41, 2.1, cz + 0.52))
            self.lamp(f"slots_{bank + 1}", cx, 3.3, cz, (1.0, 0.85, 0.7), 60, 6.0)

    # --- the tables

    def poker(self):
        """The poker room: three Texas hold'em tables on the blue carpet in the back left corner, nine
        chairs at each, the dealer's place at the middle of a long side."""
        for n, (x, z, yaw) in enumerate(((-13.6, -11.2, 0.0), (-13.6, -7.0, 180.0), (-8.9, -9.1, 90.0)), 1):
            self.poker_table(n, Frame(x, z, yaw))

    def poker_table(self, n, fr):
        b, m = self.b, self.m
        L, W = 2.7, 1.4
        out = stadium(L, W, 10)
        for px in (-0.62, 0.62):
            lathe(b, fr.sub(px, 0), [(0.36, 0.0), (0.36, 0.03), (0.3, 0.05), (0.1, 0.12), (0.08, 0.6), (0.22, 0.65),
                                     (0.22, 0.66)], m["lacquer"], seg=20)
        inner = stadium(L - 0.08, W - 0.08, 10)
        sweep(b, fr, inner, [(0.0, 0.62), (0.0, 0.73)], m["wood"], tile=0.8)
        flat(b, fr, inner, 0.62, m["wood"], down=True)
        sweep(b, fr, out, [(-0.03, 0.72), (0.0, 0.735), (0.02, 0.78), (0.0, 0.81), (-0.06, 0.826), (-0.12, 0.8),
                           (-0.16, 0.766)], m["leather_black"])
        sweep(b, fr, out, [(-0.16, 0.766), (-0.3, 0.766)], m["wood"], tile=0.8)
        sweep(b, fr, out, [(-0.3, 0.766), (-0.3, 0.76)], m["gold"])
        felt = stadium(L - 0.6, W - 0.6, 12)
        flat(b, fr, felt, 0.76, m["felt_poker"], uvf=lambda x, z: (0.5 + x / 2.3, 0.5 - z / 1.15))
        # the dealer's tray of chips (the cards, the bets and the pot are the game's own: it deals them)
        obox(b, fr, (-0.32, 0.765, -0.66), (0.32, 0.79, -0.5), m["lacquer"])
        for i in range(8):
            for j in range(2):
                p = fr.p(-0.27 + 0.077 * i, 0.79, -0.61 + 0.06 * j)
                self.chip_stack(p.x, p.y, p.z, 4 + (i * 3 + j) % 4, (i + j * 3) % 6)
        # the seats, round the table but for the dealer's
        path = stadium(L + 0.9, W + 0.9, 16)
        per = [0.0]
        for i in range(len(path)):
            j = (i + 1) % len(path)
            per.append(per[-1] + math.hypot(path[j][0] - path[i][0], path[j][1] - path[i][1]))
        total = per[-1]
        # the dealer's spot: the middle of the -z side
        start = None
        for i in range(len(path)):
            if abs(path[i][0]) < 0.35 and path[i][1] < 0:
                start = per[i]
                break
        start = start or 0.0
        for k in range(1, 10):
            t = (start + total * k / 10) % total
            i = max(j for j in range(len(path)) if per[j] <= t)
            j2 = (i + 1) % len(path)
            f = (t - per[i]) / max(1e-9, per[i + 1] - per[i])
            sx = path[i][0] + (path[j2][0] - path[i][0]) * f
            sz = path[i][1] + (path[j2][1] - path[i][1]) * f
            # facing the table: toward the nearest point of its middle line
            cx = max(-(L - W) / 2, min((L - W) / 2, sx))
            yaw = math.degrees(math.atan2(-(sx - cx), -sz)) if abs(sz) > 1e-6 or abs(sx - cx) > 1e-6 else 0.0
            p = fr.p(sx, 0, sz)
            seat = Frame(p.x, p.z, fr.yaw + yaw)
            self.armchair(seat)
            # where a player sits: the chair's middle, facing the table (the game seats them there)
            self.seat_mark(f"poker_{n}", k - 1, seat)
        self.col_box(f"poker_{n}", fr, (-L / 2 - 0.55, 0, -W / 2 - 0.55), (L / 2 + 0.55, 0.95, W / 2 + 0.55))
        p = fr.p(0, 0, 0)
        # (facing: the way a player across from the dealer faces - the table's own front turned round)
        self.use(f"poker_{n}", f"Texas hold'em table {n}", p.x, p.z, 2.5, (fr.yaw + 180.0) % 360.0)
        self.pendant(f"poker_{n}", p.x, p.z, fr.yaw, 1.9)

    def blackjack(self):
        """Four blackjack tables in the back right corner, two rows back to back: the dealers in the
        pit between them, seven stools at each table's curve."""
        for n, (x, z, yaw) in enumerate(((10.0, -11.0, 180.0), (14.3, -11.0, 180.0), (10.0, -7.2, 0.0),
                                         (14.3, -7.2, 0.0)), 1):
            self.blackjack_table(n, Frame(x, z, yaw))

    def blackjack_table(self, n, fr):
        b, m = self.b, self.m
        R, zc = 1.05, -0.45            # the curve's radius, and its centre on the dealer's straight edge
        arc = [(R * math.cos(math.pi * k / 24), zc + R * math.sin(math.pi * k / 24)) for k in range(25)]
        for px in (-0.5, 0.5):
            lathe(b, fr.sub(px, -0.05), [(0.3, 0.0), (0.3, 0.03), (0.25, 0.05), (0.09, 0.12), (0.07, 0.6),
                                         (0.2, 0.65), (0.2, 0.66)], m["lacquer"], seg=18)
        body = [(x * 0.96, zc + (z - zc) * 0.96) for x, z in arc]
        sweep(b, fr, body, [(0.0, 0.62), (0.0, 0.73)], m["wood"], tile=0.8)
        flat(b, fr, body, 0.62, m["wood"], down=True)
        # the padded rail round the players' curve; the dealer's edge in mahogany and gold
        sub = fr.sub(0, zc)
        lathe(b, sub, [(R - 0.03, 0.72), (R, 0.735), (R + 0.02, 0.78), (R, 0.81), (R - 0.06, 0.826), (R - 0.12, 0.8),
                       (R - 0.16, 0.766)], m["leather_black"], seg=24, a0=0.0, a1=math.pi)
        lathe(b, sub, [(R - 0.16, 0.766), (R - 0.2, 0.766), (R - 0.2, 0.76)], m["gold"], seg=24, a0=0.0, a1=math.pi)
        obox(b, fr, (-R, 0.66, zc - 0.06), (R, 0.79, zc + 0.02), m["wood"], tile=0.8)
        obox(b, fr, (-R, 0.79, zc - 0.065), (R, 0.8, zc + 0.025), m["gold"])
        for s in (-1, 1):
            b.face([tuple(fr.p(*q)) for q in ((s * (R - 0.16), 0.766, zc + 0.02), (s * (R + 0.02), 0.766, zc + 0.02),
                                             (s * (R + 0.02), 0.826, zc + 0.02), (s * (R - 0.16), 0.826, zc + 0.02))],
                   m["leather_black"], None, tuple(fr.d(0, 0, -1)))
        Rf = R - 0.2
        felt = [(Rf * math.cos(math.pi * k / 24), zc + Rf * math.sin(math.pi * k / 24)) for k in range(25)]
        flat(b, fr, felt, 0.76, m["felt_blackjack"],
             uvf=lambda x, z: (0.5 + x / (2 * Rf / 0.98), 1.0 - (z - zc) / (Rf / 0.98)))
        # the dealer's chip rack, the shoe, the discard tray
        obox(b, fr, (-0.3, 0.76, zc + 0.02), (0.3, 0.79, zc + 0.16), m["lacquer"])
        for i in range(8):
            for j in range(2):
                p = fr.p(-0.26 + 0.074 * i, 0.79, zc + 0.06 + 0.06 * j)
                self.chip_stack(p.x, p.y, p.z, 5 + (i + j) % 3, (i + 2 * j) % 6)
        obox(b, fr, (0.52, 0.76, zc + 0.04), (0.66, 0.86, zc + 0.26), m["red"])
        obox(b, fr, (0.53, 0.86, zc + 0.05), (0.65, 0.87, zc + 0.24), m["lacquer"])
        obox(b, fr, (-0.66, 0.76, zc + 0.05), (-0.54, 0.84, zc + 0.2), m["glass"])
        # the seven stools round the curve, one at each betting circle (casino_art's felt_blackjack), the first
        # on the dealer's left (first base: dealt to first), each with a SEAT_blackjack_<n>_<k> mark. As high as
        # the poker tables' chairs: the game's sitting clip has its hands on the rail. The cards and the bets
        # are the game's to lay on the felt (poker_props.glb's cards and chips).
        for k in range(7):
            a = math.radians(35 + 110 * k / 6)
            sx, sz = math.cos(a), math.sin(a)
            seat = fr.sub(sx * (R + 0.48), zc + sz * (R + 0.48), math.degrees(math.atan2(-sx, -sz)))
            self.stool(seat, seat=0.52)
            self.seat_mark(f"blackjack_{n}", k, seat)
        self.col_box(f"blackjack_{n}", fr, (-R - 0.3, 0, zc - 0.35), (R + 0.3, 0.95, zc + R + 0.7))
        p = fr.p(0, 0, 0)
        # (facing: the way a player on a stool faces - the table's own front turned round, as at the other tables)
        self.use(f"blackjack_{n}", f"Blackjack table {n}", p.x, p.z, 2.5, (fr.yaw + 180.0) % 360.0)
        q = fr.p(0, 0, -0.05)
        self.pendant(f"blackjack_{n}", q.x, q.z, fr.yaw, 1.6)

    def craps(self):
        """Two craps tables on the left, side by side along the hall: sunken beds of felt inside padded
        rails, chips in the rail's groove, a pair of dice and the stickman's stick."""
        for n, z in enumerate((2.35, -2.35), 1):
            self.craps_table(n, Frame(-9.4, z, 0.0 if z > 0 else 180.0))

    def craps_table(self, n, fr):
        b, m = self.b, self.m
        L, W, r = 3.7, 1.75, 0.5
        out = rrect(L, W, r, 6)
        prism(b, fr, rrect(L - 0.5, W - 0.5, 0.3, 4), 0.0, 0.1, m["lacquer"])
        sweep(b, fr, rrect(L - 0.06, W - 0.06, r - 0.03, 6), [(0.0, 0.1), (0.0, 0.84)], m["wood"], tile=0.8)
        # the rail: padded on top, a groove for chips inside it, then down the bumper wall to the bed
        sweep(b, fr, out, [(-0.03, 0.84), (0.0, 0.86), (0.02, 0.91), (0.0, 0.95), (-0.06, 0.965), (-0.12, 0.945),
                           (-0.13, 0.91)], m["leather"])
        sweep(b, fr, out, [(-0.13, 0.91), (-0.14, 0.885), (-0.21, 0.885), (-0.22, 0.92)], m["wood"], tile=0.8)
        sweep(b, fr, out, [(-0.22, 0.92), (-0.24, 0.92), (-0.24, 0.72)], m["rubber"])
        bed = rrect(L - 0.48, W - 0.48, r - 0.24, 6)
        flat(b, fr, bed, 0.72, m["felt_craps"], uvf=lambda x, z: (0.5 + x / (L - 0.48), 0.5 - z / ((L - 0.48) / 2)))
        # chips along the groove
        for i in range(14):
            for side in (-1, 1):
                p = fr.p(-1.3 + 0.2 * i, 0.886, side * (W / 2 - 0.175))
                self.chip_stack(p.x, p.y, p.z, 3 + (i * 5 + side) % 6, (i + (side > 0) * 3) % 6)
        # wagers on the layout
        for lx, lz, kind in ((-1.15, 0.38, 1), (-0.95, 0.12, 2), (1.0, 0.3, 3), (1.2, -0.1, 1), (-1.25, -0.42, 0),
                             (0.95, -0.45, 2), (0.12, 0.2, 4)):
            p = fr.p(lx, 0.721, lz)
            self.chip_stack(p.x, p.y, p.z, 2 + int(abs(lx * 10)) % 4, kind)
        # the dice: red, their pips white
        for i, (lx, lz, turn, pips) in enumerate(((0.32, -0.1, 20, 5), (0.4, 0.02, -15, 2))):
            d = 0.024
            df = fr.sub(lx, lz, turn, 0.72)
            obox(b, df, (-d / 2, 0, -d / 2), (d / 2, d, d / 2), m["red"])
            spots = {2: ((-0.25, -0.25), (0.25, 0.25)), 5: ((-0.25, -0.25), (0.25, 0.25), (0, 0), (-0.25, 0.25),
                                                            (0.25, -0.25))}[pips]
            for sx, sz in spots:
                obox(b, df, (sx * d - 0.0025, d, sz * d - 0.0025), (sx * d + 0.0025, d + 0.0008, sz * d + 0.0025),
                     m["white"])
        # the stick, resting along the rail by the stickman's place
        tube(b, fr.p(-0.75, 0.975, -W / 2 + 0.06), fr.p(0.55, 0.975, -W / 2 + 0.06), 0.008, m["wood"], seg=6)
        obox(b, fr, (0.55, 0.962, -W / 2 + 0.04), (0.62, 0.99, -W / 2 + 0.08), m["wood"])
        self.col_box(f"craps_{n}", fr, (-L / 2, 0, -W / 2), (L / 2, 0.97, W / 2))
        p = fr.p(0, 0, 0)
        self.use(f"craps_{n}", f"Craps table {n}", p.x, p.z, 2.5, 0.0)
        self.pendant(f"craps_{n}", p.x, p.z, fr.yaw, 2.8, width=0.5, watts=75, rng=5.5)

    def roulette(self):
        """Two roulette tables on the right, the wheels at the ends toward the wall, the layouts toward
        the middle, stools along the players' side."""
        for n, z in enumerate((2.3, -2.3), 1):
            self.roulette_table(n, Frame(9.9, z, 0.0 if z > 0 else 180.0))

    def roulette_table(self, n, fr):
        b, m = self.b, self.m
        L, W = 3.3, 1.3
        # the wheel at the end on the players' left (their side is +z), the layout's 0 and 00 by it - so the
        # layout reads the right way round from their stools, as it is painted
        wx = -1.05
        lay0, lay1 = -0.55, 1.6
        prism(b, fr, rrect(L - 0.3, W - 0.3, 0.1, 3), 0.0, 0.08, m["lacquer"])
        sweep(b, fr, rrect(L, W, 0.15, 4), [(0.0, 0.08), (0.0, 0.74)], m["wood"], tile=0.8)
        obox(b, fr, (-L / 2 + 0.2, 0.15, W / 2 - 0.004), (L / 2 - 0.2, 0.65, W / 2 + 0.003), m["wainscot"],
             tile=1.2, faces=("+z",))
        sweep(b, fr, rrect(L, W, 0.15, 4), [(-0.03, 0.73), (0.0, 0.745), (0.02, 0.785), (0.0, 0.815), (-0.06, 0.83),
                                             (-0.12, 0.8), (-0.14, 0.77)], m["leather_black"])
        inner = rrect(L - 0.28, W - 0.28, 0.06, 3)
        flat(b, fr, inner, 0.765, m["wood"], tile=0.8)
        # the layout: the picture's left (0 and 00) by the wheel, its top (the 3, 6, 9 ... row) away from the
        # players
        lw, lh = (lay1 - lay0), W - 0.32
        mid = (lay0 + lay1) / 2
        flat(b, fr, [(lay0, -lh / 2), (lay1, -lh / 2), (lay1, lh / 2), (lay0, lh / 2)], 0.768, m["felt_roulette"],
             uvf=lambda x, z: (0.5 + (x - mid) / (lw * 1.04), 0.5 - z / (lh * 1.04)))
        # the wheel's mahogany bowl: its rim, the ball's track inside it, the slope down past eight gold diamonds
        # and a gilt lip to the turning part - which the game turns (poker_props.glb's roulette_rotor, 0.835 m
        # up), rolling the ball round the track and down into a pocket as the host spins (its casino/Spin rests
        # the ball on these heights)
        wf = fr.sub(wx, 0.0)
        lathe(b, wf, [(0.5, 0.765), (0.5, 0.875), (0.494, 0.886), (0.482, 0.888), (0.476, 0.882), (0.476, 0.867),
                      (0.455, 0.866), (0.42, 0.846)], m["wood"], seg=48)
        lathe(b, wf, [(0.42, 0.846), (0.408, 0.838), (0.406, 0.8)], m["gold"], seg=48)
        disc(b, wf, 0.41, 0.79, m["lacquer"], seg=24)
        for k in range(8):
            a = (k + 0.5) * math.pi / 4
            # (standing along the slope, then across it, by turns)
            turn = 90.0 - math.degrees(a) + (90.0 if k % 2 else 0.0)
            df = wf.sub(0.4375 * math.cos(a), 0.4375 * math.sin(a), turn, 0.856)
            obox(b, df, (-0.0045, 0.0, -0.011), (0.0045, 0.006, 0.011), m["gold"])
        # the stools along the players' side, each at its colour of chips (the game's), as high as the poker
        # tables' chairs: the game's sitting clip has its hands on the rail
        for i, lx in enumerate((1.35, 0.8, 0.25, -0.3, -0.85)):
            seat = fr.sub(lx, W / 2 + 0.45, 180)
            self.stool(seat, seat=0.52)
            self.seat_mark(f"roulette_{n}", i, seat)
        self.col_box(f"roulette_{n}", fr, (-L / 2, 0, -W / 2), (L / 2, 0.98, W / 2 + 0.62))
        p = fr.p(0, 0, 0)
        # (facing: the way a player on a stool faces - the table's own front turned round, as at the poker tables)
        self.use(f"roulette_{n}", f"Roulette table {n}", p.x, p.z, 2.6, (fr.yaw + 180.0) % 360.0)
        q = fr.p(0.2, 0, 0)
        self.pendant(f"roulette_{n}", q.x, q.z, fr.yaw, 2.4, watts=70, rng=5.0)

    def wheels(self):
        """The two big wheels on the back wall, either side of the cashier: fifty-four wedges of money
        behind gilt pegs, a leather clapper at the top, bulbs round their boards, the betting counters
        before them."""
        for n, x in enumerate((-6.3, 6.3), 1):
            self.big_wheel(n, Frame(x, Z0, 0.0))

    def big_wheel(self, n, fr):
        b, m = self.b, self.m
        cy, cz, R = 2.5, 0.34, 1.05
        # the board behind it, bordered in gold and bulbs, its name on top
        obox(b, fr, (-1.38, 0.9, 0.0), (1.38, 3.95, 0.1), m["wood"], tile=0.8)
        for lo, hi in (((-1.38, 0.9, 0.1), (1.38, 0.96, 0.13)), ((-1.38, 3.89, 0.1), (1.38, 3.95, 0.13)),
                       ((-1.38, 0.9, 0.1), (-1.32, 3.95, 0.13)), ((1.32, 0.9, 0.1), (1.38, 3.95, 0.13))):
            obox(b, fr, lo, hi, m["gold"])
        for k in range(13):
            for y in (1.0, 3.85):
                b.sphere(tuple(fr.p(-1.2 + 2.4 * k / 12, y, 0.14)), 0.03, m["bulb"], seg=8, rings=4)
        for k in range(1, 14):
            for x in (-1.28, 1.28):
                b.sphere(tuple(fr.p(x, 1.0 + 2.85 * k / 14, 0.14)), 0.03, m["bulb"], seg=8, rings=4)
        lettering(f"sign_big_six_{n}", "THE BIG SIX", 0.22, m["sign"], self.coll, tuple(fr.p(0, 4.2, 0.08)), 0)
        obox(b, fr, (-1.0, 4.02, 0.0), (1.0, 4.38, 0.06), m["wood"], tile=0.8)
        obox(b, fr, (-1.04, 3.95, 0.0), (1.04, 4.02, 0.1), m["gold"])
        obox(b, fr, (-1.04, 4.38, 0.0), (1.04, 4.42, 0.1), m["gold"])
        # the wheel: its edge, its face, its rim and pegs, its hub
        c = fr.p(0, cy, 0.18)
        b.cylinder(tuple(c), tuple(fr.d(0, 0, 1)), R, cz - 0.18, m["lacquer"], seg=54, caps=False)
        vdisc(b, fr, R, cy, cz, m["big_six"], seg=54)
        AR.torus(b, tuple(fr.p(0, cy, cz)), R + 0.02, 0.035, m["gold"], seg=54, sides=6)
        for k in range(54):
            a = 2 * math.pi * (k + 0.5) / 54
            p0 = fr.p((R - 0.03) * math.cos(a), cy + (R - 0.03) * math.sin(a), cz)
            tube(b, p0, p0 + fr.d(0, 0, 0.05), 0.007, m["brass"], seg=5)
        b.cylinder(tuple(fr.p(0, cy, cz)), tuple(fr.d(0, 0, 1)), 0.13, 0.05, m["gold"], seg=20)
        b.sphere(tuple(fr.p(0, cy, cz + 0.06)), 0.06, m["gold"], seg=12, rings=6)
        # the clapper: a gilt bracket over the wheel, a leather tongue hanging into the pegs
        obox(b, fr, (-0.05, cy + R + 0.08, 0.1), (0.05, cy + R + 0.2, cz + 0.1), m["gold"])
        tip = fr.p(0, cy + R - 0.08, cz + 0.06)
        l0, l1 = fr.p(-0.045, cy + R + 0.09, cz + 0.06), fr.p(0.045, cy + R + 0.09, cz + 0.06)
        b.face([tuple(l0), tuple(l1), tuple(tip)], m["leather_black"], None, tuple(fr.d(0, 0, 1)))
        b.face([tuple(l1), tuple(l0), tuple(tip)], m["leather_black"], None, tuple(fr.d(0, 0, -1)))
        # the betting counter before it
        cf = fr.sub(0, 1.3)
        obox(b, cf, (-1.0, 0.0, -0.42), (1.0, 0.9, 0.42), m["wood"], tile=0.8, faces=("+x", "-x", "+z", "-z"))
        obox(b, cf, (-0.85, 0.12, 0.42), (0.85, 0.78, 0.43), m["wainscot"], tile=1.2, faces=("+z",))
        flat(b, cf, [(-1.0, -0.42), (1.0, -0.42), (1.0, 0.42), (-1.0, 0.42)], 0.9, m["felt_wheel"],
             uvf=lambda x, z: (0.5 + x / 2.0, 0.5 - z / 0.92))
        sweep(b, cf, [(-1.0, -0.42), (1.0, -0.42), (1.0, 0.42), (-1.0, 0.42)],
              [(0.0, 0.88), (0.03, 0.9), (0.02, 0.93), (-0.03, 0.935)], m["brass"])
        for i in range(6):
            p = cf.p(-0.72 + 0.29 * i, 0.9, 0.0)
            self.chip_stack(p.x, p.y, p.z, 2 + i % 3, i)
        self.col_box(f"big_wheel_{n}", fr, (-1.4, 0, 0.0), (1.4, 4.4, 0.5))
        self.col_box(f"big_wheel_counter_{n}", cf, (-1.04, 0, -0.45), (1.04, 0.95, 0.45))
        self.use_at(f"big_six_{n}", f"The Big Six wheel {n}", cf, 1.0, 1.4)
        q = fr.p(0, 0, 1.7)
        self.lamp(f"big_six_{n}", q.x, 3.5, q.z, WARM, 110, 5.5)

    def cashier(self):
        """The cashier's cage in the middle of the back wall: a marble counter, brass bars with three
        windows, a mahogany fascia with its name and a clock over it, banker's lamps within."""
        b, m = self.b, self.m
        fr = Frame(0.0, Z0, 0.0)
        hw = 2.7
        obox(b, fr, (-hw, 0.0, 0.0), (hw, 0.1, 1.5), m["marble"], tile=1.2)
        obox(b, fr, (-hw, 0.1, 1.08), (hw, 1.05, 1.42), m["wood"], tile=0.8, faces=("+x", "-x", "+z", "-z"))
        obox(b, fr, (-hw + 0.1, 0.18, 1.42), (hw - 0.1, 0.98, 1.43), m["wainscot"], tile=1.2, faces=("+z",))
        obox(b, fr, (-hw - 0.05, 1.05, 1.0), (hw + 0.05, 1.12, 1.5), m["marble"], tile=1.2)
        obox(b, fr, (-hw - 0.05, 1.03, 1.47), (hw + 0.05, 1.05, 1.5), m["gold"])
        windows = (-1.6, 0.0, 1.6)
        x = -hw + 0.05
        while x < hw:
            under = any(abs(x - w) < 0.32 for w in windows)
            tube(b, fr.p(x, 1.72 if under else 1.12, 1.2), fr.p(x, 2.62, 1.2), 0.009, m["brass"], seg=6, caps=False)
            x += 0.1
        for y in (1.72, 2.1, 2.6):
            tube(b, fr.p(-hw, y, 1.2), fr.p(hw, y, 1.2), 0.014, m["brass"], seg=8)
        for w in windows:
            obox(b, fr, (w - 0.33, 1.12, 1.17), (w - 0.3, 1.72, 1.23), m["brass"])
            obox(b, fr, (w + 0.3, 1.12, 1.17), (w + 0.33, 1.72, 1.23), m["brass"])
            obox(b, fr, (w - 0.25, 1.12, 1.25), (w + 0.25, 1.15, 1.45), m["brass"])
        for s in (-1, 1):
            obox(b, fr, (s * hw - 0.08, 0.1, 0.0), (s * hw + 0.08, 3.3, 1.5), m["wood"], tile=0.8)
            obox(b, fr, (s * hw - 0.1, 3.0, 0.0), (s * hw + 0.1, 3.1, 1.55), m["gold"])
        obox(b, fr, (-hw - 0.1, 2.62, 0.0), (hw + 0.1, 3.3, 1.5), m["wood"], tile=0.8)
        obox(b, fr, (-hw - 0.12, 2.6, 1.47), (hw + 0.12, 2.65, 1.53), m["gold"])
        obox(b, fr, (-hw - 0.14, 3.28, 0.0), (hw + 0.14, 3.36, 1.56), m["gold"])
        lettering("sign_cashier", "CASHIER", 0.36, m["sign"], self.coll, tuple(fr.p(0, 2.96, 1.51)), 0)
        # the clock on its crest
        obox(b, fr, (-0.8, 3.36, 0.2), (0.8, 3.95, 0.5), m["wood"], tile=0.8)
        obox(b, fr, (-0.84, 3.93, 0.18), (0.84, 3.98, 0.54), m["gold"])
        clock = fr.sub(0, 0.52)
        vdisc(b, clock, 0.24, 3.66, 0.0, m["white"], seg=28)
        AR.torus(b, tuple(clock.p(0, 3.66, 0.0)), 0.26, 0.025, m["gold"], seg=28, sides=6)
        for k in range(12):
            a = 2 * math.pi * k / 12
            p0 = clock.p(0.2 * math.cos(a), 3.66 + 0.2 * math.sin(a), 0.004)
            obox(b, Frame(p0.x, p0.z, 0.0, p0.y), (-0.008, -0.008, 0), (0.008, 0.008, 0.004), m["lacquer"])
        tube(b, clock.p(0, 3.66, 0.008), clock.p(0.08, 3.66 + 0.1, 0.008), 0.008, m["lacquer"], seg=4)
        tube(b, clock.p(0, 3.66, 0.012), clock.p(-0.15, 3.66 - 0.04, 0.012), 0.006, m["lacquer"], seg=4)
        # within: shelves of chip racks on the back wall, banker's lamps on the counter
        for y in (1.25, 1.75, 2.25):
            obox(b, fr, (-2.5, y - 0.03, 0.0), (2.5, y, 0.35), m["wood"], tile=0.8)
            for i in range(14):
                p = fr.p(-2.3 + 0.35 * i, y, 0.17)
                self.chip_stack(p.x, p.y, p.z, 10 + (i * 3) % 7, (i + int(y * 4)) % 6, r=0.03)
        for w in (-0.8, 0.8):
            lf = fr.sub(w, 1.25, 0, 1.12)
            lathe(b, lf, [(0.07, 0.0), (0.07, 0.015), (0.015, 0.03), (0.012, 0.3)], m["brass"], seg=12)
            lathe(b, lf.sub(0, 0, 0, 0.3), [(0.16, -0.03), (0.15, 0.0), (0.05, 0.06), (0.0, 0.07)], m["banker"], seg=16)
            disc(b, lf.sub(0, 0, 0, 0.27), 0.15, 0.0, m["shade_glow"], seg=16, down=True)
        self.col("cashier", (-hw - 0.15, 0, Z0), (hw + 0.15, 3.3, Z0 + 1.52))
        self.use("cashier", "Cashier", 0.0, Z0 + 2.15, 1.7, 180.0)
        self.lamp("cashier", 0.0, 2.6, Z0 + 2.2, WARM, 90, 5.5)

    def bar(self):
        """The bar along the left wall: a back bar of mahogany under a gilt mirror, shelves of bottles, a
        long counter topped in marble with a brass foot rail, stools before it, its name over it."""
        b, m = self.b, self.m
        fr = WALLS["left"]
        hl = 4.4
        obox(b, fr, (-hl, 0.0, 0.0), (hl, 1.0, 0.55), m["wood"], tile=0.8)
        obox(b, fr, (-hl + 0.1, 0.12, 0.55), (hl - 0.1, 0.9, 0.56), m["wainscot"], tile=1.2, faces=("+z",))
        obox(b, fr, (-hl - 0.03, 1.0, 0.0), (hl + 0.03, 1.05, 0.6), m["marble"], tile=1.2)
        obox(b, fr, (-3.6, 1.25, 0.0), (3.6, 3.05, 0.02), m["mirror"], faces=("+z",))
        for lo, hi in (((-3.7, 1.15, 0.0), (3.7, 1.25, 0.06)), ((-3.7, 3.05, 0.0), (3.7, 3.15, 0.06)),
                       ((-3.7, 1.15, 0.0), (-3.6, 3.15, 0.06)), ((3.6, 1.15, 0.0), (3.7, 3.15, 0.06))):
            obox(b, fr, lo, hi, m["gold"])
        colours = ["green", "brown", "yellow", "white", "red", "green", "brown", "cyan", "orange", "violet", "white",
                   "brown"]
        k = 0
        for y in (1.45, 1.9, 2.35):
            obox(b, fr, (-3.4, y - 0.025, 0.02), (3.4, y, 0.27), m["glass"])
            obox(b, fr, (-3.4, y - 0.04, 0.02), (3.4, y - 0.025, 0.27), m["brass"], faces=("+z", "-y"))
            x = -3.25
            while x < 3.3:
                c = colours[k % len(colours)]
                tall = 0.2 + 0.06 * ((k * 7) % 3)
                bf = fr.sub(x, 0.15, 0, y)
                lathe(b, bf, [(0.034, 0.0), (0.036, 0.01), (0.036, tall * 0.65), (0.03, tall * 0.72), (0.012, tall * 0.8),
                              (0.012, tall), (0.0, tall)], m["bottles"], seg=8, swatch=c)
                x += 0.1 + 0.02 * ((k * 5) % 3)
                k += 1
        # the counter
        z0, z1 = 1.55, 2.25
        obox(b, fr, (-hl + 0.4, 0.0, z0), (hl - 0.4, 1.05, z1), m["wood"], tile=0.8, faces=("+x", "-x", "-z"))
        obox(b, fr, (-hl + 0.4, 0.0, z1 - 0.02), (hl - 0.4, 1.05, z1), m["wainscot"], tile=1.05, faces=("+z",))
        obox(b, fr, (-hl + 0.35, 1.02, z1), (hl - 0.35, 1.06, z1 + 0.03), m["gold"])
        obox(b, fr, (-hl + 0.32, 1.06, z0 - 0.06), (hl - 0.32, 1.12, z1 + 0.12), m["marble"], tile=1.2)
        tube(b, fr.p(-hl + 0.45, 0.2, z1 + 0.18), fr.p(hl - 0.45, 0.2, z1 + 0.18), 0.025, m["brass"], seg=10)
        for i in range(7):
            x = -hl + 0.6 + (2 * hl - 1.2) * i / 6
            tube(b, fr.p(x, 0.2, z1), fr.p(x, 0.2, z1 + 0.18), 0.015, m["brass"], seg=6)
        # glasses and a champagne bucket on it
        for i, x in enumerate((-2.9, -1.2, 0.4, 2.2, 3.1)):
            gf = fr.sub(x, z0 + 0.35, 0, 1.12)
            lathe(b, gf, [(0.035, 0.0), (0.035, 0.005), (0.004, 0.012), (0.004, 0.09), (0.04, 0.12), (0.045, 0.17)],
                  m["glass"], seg=10)
        bf = fr.sub(-0.4, z0 + 0.3, 0, 1.12)
        lathe(b, bf, [(0.08, 0.0), (0.1, 0.02), (0.11, 0.22), (0.12, 0.24)], m["brass"], seg=14)
        lathe(b, bf, [(0.032, 0.1), (0.032, 0.3), (0.012, 0.36), (0.012, 0.42), (0.0, 0.42)], m["bottles"], seg=8,
              swatch="green")
        for i in range(9):
            x = -3.6 + 0.9 * i
            self.stool(fr.sub(x, z1 + 0.6, 180), seat=0.76)
        lettering("sign_bar", "LOUNGE BAR", 0.42, m["sign"], self.coll, tuple(fr.p(0, 3.72, 0.06)), fr.yaw)
        self.col("bar", tuple(fr.box_bounds((-hl, 0, 0), (hl, 1.12, z1 + 0.15))[0]),
                 tuple(fr.box_bounds((-hl, 0, 0), (hl, 1.12, z1 + 0.15))[1]))
        for i, x in enumerate((-2.2, 2.2), 1):
            self.use_at(f"bar_{i}", "The lounge bar", fr.sub(x, z1), 0.85, 1.9)
            q = fr.p(x, 0, z0 + 0.3)
            self.lamp(f"bar_{i}", q.x, 2.9, q.z, WARM, 55, 4.5)

    def stage(self):
        """A little stage on the right wall: velvet drapes behind it, a black grand piano with its lid up,
        its bench, a microphone, a spotlight."""
        b, m = self.b, self.m
        fr = WALLS["right"]
        hw, d, h = 3.4, 3.0, 0.18
        stage = rrect(2 * hw, 2 * d, 0.6, 4)
        stage = [(x, z + d) for x, z in stage]
        sweep(b, fr, stage, [(0.0, 0.0), (0.0, h)], m["wood"], tile=0.8)
        flat(b, fr, stage, h, m["planks"], tile=1.2)
        sweep(b, fr, stage, [(0.0, h - 0.03), (0.02, h - 0.015), (0.0, h)], m["gold"])
        self.col("stage", tuple(fr.box_bounds((-hw, 0, 0), (hw, h, 2 * d))[0]),
                 tuple(fr.box_bounds((-hw, 0, 0), (hw, h, 2 * d))[1]))
        for x in (-2.55, -0.85, 0.85, 2.55):
            self.drape(fr, x, 0.88, FRIEZE - 0.1, 0.12, gather=0)
        tube(b, fr.p(-3.6, FRIEZE - 0.05, 0.2), fr.p(3.6, FRIEZE - 0.05, 0.2), 0.035, m["gold"], seg=10)
        # the piano: its keyboard toward the hall's middle
        pf = fr.sub(0.4, 1.75, 150, h)
        case = grand_outline()
        inner = inset(case, 0.04)
        sweep(b, pf, case, [(0.0, 0.6), (0.0, 0.92)], m["lacquer"])
        flat(b, pf, case, 0.6, m["lacquer"], down=True)
        sweep(b, pf, case, [(0.0, 0.92), (-0.04, 0.92)], m["lacquer"])
        sweep(b, pf, case, [(-0.04, 0.92), (-0.04, 0.84)], m["lacquer"])
        flat(b, pf, inner, 0.84, m["wood"])
        # the cast plate, gilt, with its round holes, and the strings over it
        plate = clip_z(inset(case, 0.08), -0.14)
        flat(b, pf, plate, 0.855, m["gold"])
        for hx, hz in ((0.18, -0.42), (-0.02, -0.72), (-0.22, -1.04), (-0.42, -1.36)):
            disc(b, pf.sub(hx, hz), 0.065, 0.857, m["wood"], seg=14)
        for i in range(34):
            x = -0.62 + 1.24 * i / 33
            z1 = outline_min_z(plate, x)
            if z1 is None or z1 > -0.3:
                continue
            mat = m["brass"] if i < 12 else m["white"]
            obox(b, pf, (x - 0.0025, 0.861, z1 + 0.06), (x + 0.0025, 0.864, -0.2), mat, faces=("+y",))
        # the lid, up on its stick: hinged along the straight (left) side, 2.5 cm thick
        th = math.radians(36)
        nrm = (-math.sin(th), math.cos(th), 0.0)
        lid = [(-0.74 + (x + 0.74) * math.cos(th), 0.93 + (x + 0.74) * math.sin(th), z) for x, z in case]
        slab(b, pf, lid, nrm, 0.025, m["lacquer"])
        reach = 1.12
        tube(b, pf.p(0.47, 0.92, -0.78), pf.p(-0.74 + reach * math.cos(th), 0.93 + reach * math.sin(th) - 0.005, -0.78),
             0.012, m["lacquer"], seg=6)
        for lx, lz in ((-0.6, -0.15), (0.6, -0.15), (-0.32, -1.55)):
            lathe(b, pf.sub(lx, lz), [(0.035, 0.0), (0.05, 0.02), (0.06, 0.3), (0.08, 0.55), (0.09, 0.6)], m["lacquer"],
                  seg=10)
            b.sphere(tuple(pf.p(lx, 0.02, lz)), 0.035, m["brass"], seg=8, rings=4)
        obox(b, pf, (-0.66, 0.66, 0.0), (0.66, 0.7, 0.17), m["white"])
        for i in range(36):
            if i % 7 in (2, 6):
                continue
            x = -0.62 + 1.24 * i / 35
            obox(b, pf, (x - 0.007, 0.7, 0.04), (x + 0.007, 0.715, 0.15), m["lacquer"])
        obox(b, pf, (-0.74, 0.6, 0.0), (-0.66, 0.76, 0.2), m["lacquer"])
        obox(b, pf, (0.66, 0.6, 0.0), (0.74, 0.76, 0.2), m["lacquer"])
        obox(b, pf, (-0.66, 0.7, -0.06), (0.66, 0.78, 0.0), m["lacquer"])
        b.face([tuple(pf.p(*q)) for q in ((-0.4, 0.92, -0.1), (0.4, 0.92, -0.1), (0.4, 1.2, -0.2), (-0.4, 1.2, -0.2))],
               m["lacquer"], None, tuple(pf.d(0, 0.35, 1)))
        obox(b, pf, (-0.12, 0.05, -0.12), (0.12, 0.42, -0.06), m["lacquer"])
        for i in range(3):
            obox(b, pf, (-0.06 + 0.05 * i - 0.01, 0.05, -0.06), (-0.06 + 0.05 * i + 0.01, 0.07, 0.02), m["brass"])
        bench = pf.sub(0, 0.62)
        obox(b, bench, (-0.4, 0.42, -0.18), (0.4, 0.5, 0.18), m["leather_black"])
        for sx in (-0.36, 0.36):
            for sz in (-0.14, 0.14):
                obox(b, bench, (sx - 0.025, 0.0, sz - 0.025), (sx + 0.025, 0.42, sz + 0.025), m["lacquer"])
        self.col_box("piano", pf, (-0.76, 0.0, -1.88), (0.76, 1.2, 0.2))
        mf = fr.sub(-1.6, 2.1, 0, h)
        lathe(b, mf, [(0.16, 0.0), (0.16, 0.02), (0.02, 0.04)], m["brass"], seg=12)
        tube(b, mf.p(0, 0.03, 0), mf.p(0, 1.45, 0), 0.012, m["brass"], seg=6)
        tube(b, mf.p(0, 1.45, 0), mf.p(0, 1.58, 0.12), 0.01, m["brass"], seg=6)
        b.sphere(tuple(mf.p(0, 1.6, 0.14)), 0.03, m["lacquer"], seg=8, rings=5)
        q = fr.p(0.0, 0, 2.2)
        self.lamp("stage", q.x, 3.8, q.z, (1.0, 0.8, 0.6), 80, 6.0)

    def chandelier(self, x, z, y_top, y, s=1.0, tiers=2):
        """A crystal chandelier: a gilt column hung on its chain from y_top, rings of candle arms (their
        bulbs lit), strings of crystal drops from each ring, a crystal bowl under it all."""
        b, m = self.b, self.m
        fr = Frame(x, z, 0.0, y)
        tube(b, (x, y + 1.05 * s, z), (x, y_top, z), 0.014 * s, m["gold"], seg=6, caps=False)
        lathe(b, fr, [(0.0, -0.05 * s), (0.07 * s, 0.0), (0.11 * s, 0.12 * s), (0.06 * s, 0.3 * s), (0.13 * s, 0.48 * s),
                      (0.05 * s, 0.68 * s), (0.08 * s, 0.86 * s), (0.03 * s, 1.0 * s), (0.0, 1.06 * s)],
              m["gold"], seg=12)
        for t in range(tiers):
            R = s * (0.78 - 0.26 * t)
            yy = s * (0.18 + 0.36 * t)
            n = 10 - 3 * t
            AR.torus(b, (x, y + yy, z), R, 0.016 * s, m["gold"], seg=24, sides=5, flat=True)
            for k in range(n):
                a = 2 * math.pi * (k + 0.5 * t) / n
                ca, sa = math.cos(a), math.sin(a)
                # the arm: out from the column, curling up to its candle
                pts = [(0.06 * s, 0.1 * s), (0.4 * R, 0.02 * s), (0.75 * R, 0.05 * s), (R, 0.14 * s)]
                for (r0, h0), (r1, h1) in zip(pts, pts[1:]):
                    tube(b, (x + r0 * ca, y + yy + h0 - 0.1 * s, z + r0 * sa), (x + r1 * ca, y + yy + h1 - 0.1 * s, z + r1 * sa),
                         0.012 * s, m["gold"], seg=5)
                cup = Frame(x + R * ca, z + R * sa, 0.0, y + yy + 0.04 * s)
                lathe(b, cup, [(0.0, 0.0), (0.05 * s, 0.01 * s), (0.06 * s, 0.05 * s), (0.035 * s, 0.06 * s)], m["gold"], seg=8)
                b.cylinder((x + R * ca, y + yy + 0.1 * s, z + R * sa), (0, 1, 0), 0.016 * s, 0.11 * s, m["white"], seg=6)
                b.sphere((x + R * ca, y + yy + 0.24 * s, z + R * sa), 0.03 * s, m["bulb"], seg=6, rings=4, squash=1.5)
            # drops round the ring
            nd = int(2 * math.pi * R / (0.11 * s))
            for k in range(nd):
                a = 2 * math.pi * (k + 0.5) / nd
                for j in range(2 + (k % 2)):
                    octa(b, (x + R * math.cos(a), y + yy - 0.04 * s - 0.065 * s * j, z + R * math.sin(a)), 0.016 * s,
                         0.05 * s, m["crystal"])
            # swags of beads between the arms, sagging toward the column's foot
            for k in range(n):
                a0, a1 = 2 * math.pi * (k + 0.5 * t) / n, 2 * math.pi * (k + 1 + 0.5 * t) / n
                for j in range(1, 8):
                    f = j / 8
                    a = a0 + (a1 - a0) * f
                    sag = 0.12 * s * math.sin(math.pi * f)
                    octa(b, (x + R * 1.02 * math.cos(a), y + yy - 0.02 * s - sag, z + R * 1.02 * math.sin(a)), 0.011 * s,
                         0.022 * s, m["crystal"])
        lathe(b, fr, [(0.0, -0.32 * s), (0.08 * s, -0.24 * s), (0.2 * s, -0.12 * s), (0.28 * s, -0.04 * s),
                      (0.3 * s, 0.0)], m["crystal"], seg=16)
        for k in range(16):
            a = 2 * math.pi * k / 16
            for j in range(3):
                octa(b, (x + 0.28 * s * math.cos(a), y - 0.05 * s - 0.06 * s * j, z + 0.28 * s * math.sin(a)), 0.014 * s,
                     0.045 * s, m["crystal"])
        octa(b, (x, y - 0.4 * s, z), 0.04 * s, 0.14 * s, m["crystal"])

    def chandeliers(self):
        """The great chandelier under the dome, and four more over the hall."""
        self.chandelier(0.0, 0.0, DOME_TOP - 0.06, 4.75, s=1.65, tiers=3)
        self.lamp("dome", 0.0, 5.3, 0.0, (1.0, 0.85, 0.65), 420, 15.0)
        for i, (x, z) in enumerate(((-9.8, 7.2), (9.8, 7.2), (-11.4, -9.0), (12.2, -9.1)), 1):
            self.chandelier(x, z, H, 4.55, s=0.95, tiers=2)
            self.lamp(f"chandelier_{i}", x, 4.3, z, (1.0, 0.86, 0.68), 170, 10.5)

    def palm(self, x, z, h=2.2, seed=0):
        """A palm in a gilt urn."""
        b, m = self.b, self.m
        fr = Frame(x, z, 0.0)
        lathe(b, fr, [(0.26, 0.0), (0.26, 0.05), (0.18, 0.1), (0.2, 0.2), (0.32, 0.5), (0.36, 0.68), (0.32, 0.74),
                      (0.3, 0.72)], m["gold"], seg=16)
        disc(b, fr, 0.3, 0.7, m["soil"], seg=16)
        lathe(b, fr, [(0.07, 0.7), (0.06, 1.2), (0.05, h * 0.7), (0.035, h)], m["wood"], seg=8)
        for k in range(9):
            a = 2 * math.pi * k / 9 + seed
            ca, sa = math.cos(a), math.sin(a)
            length = 1.0 + 0.25 * ((k * 5 + seed * 3) % 3)
            prev = None
            for j in range(7):
                t = j / 6
                r = 0.05 + length * t
                y = h + 0.25 * math.sin(math.pi * t * 0.9) - 0.55 * t * t
                w = 0.2 * math.sin(math.pi * min(1, t * 1.1 + 0.08))
                cx, cz = x + r * ca, z + r * sa
                left = (cx - sa * w, y, cz + ca * w)
                right = (cx + sa * w, y - 0.04, cz - ca * w)
                mid = (cx, y + 0.03, cz)
                if prev:
                    pl, pm, pr = prev
                    b.face([pl, left, mid, pm], m["leaf"], None, (0, 1, 0))
                    b.face([pm, mid, right, pr], m["leaf"], None, (0, 1, 0))
                prev = (left, mid, right)
        self.col(f"palm_{x:+.0f}_{z:+.0f}", (x - 0.33, 0, z - 0.33), (x + 0.33, 0.75, z + 0.33))

    def plants(self):
        for i, (x, z) in enumerate(((-3.8, 12.9), (3.8, 12.9), (-16.2, 12.9), (16.2, 12.9), (-3.7, -13.1),
                                    (3.7, -13.1), (-16.2, -3.9), (16.2, -4.3), (16.2, 4.3), (-16.2, 5.2))):
            self.palm(x, z, 2.0 + 0.3 * (i % 3), seed=i)

    def walls_dressing(self):
        """Marble pilasters with gilt capitals along the walls, paintings in gilt frames between them, a
        sconce of two candles on each pilaster, signs over the corners' games."""
        b, m = self.b, self.m
        pil = {
            "back": (-16.4, -12.6, -9.0, -3.85, 3.85, 9.0, 12.6, 16.4),
            "front": (-16.4, -12.6, -8.8, -4.6, 4.6, 8.8, 12.6, 16.4),
            "left": (-13.4, -9.4, -5.2, 5.2, 9.4, 13.6),
            "right": (-13.6, -9.4, -5.2, 5.2, 9.4, 13.4),
        }
        paintings = {
            "back": (-14.5, -10.8, 10.8, 14.5),
            "front": (-14.5, -10.7, -6.7, 6.7, 10.7, 14.5),
            "left": (-11.4, -7.3, 7.3, 11.5),
            "right": (-11.5, -7.3, 7.3, 11.4),
        }
        k = 0
        for wall, xs in pil.items():
            fr = WALLS[wall]
            for x in xs:
                obox(b, fr, (x - 0.32, 0.0, 0.0), (x + 0.32, 0.45, 0.2), m["wood"], tile=0.8)
                obox(b, fr, (x - 0.34, 0.45, 0.0), (x + 0.34, 0.52, 0.22), m["gold"])
                obox(b, fr, (x - 0.26, 0.52, 0.0), (x + 0.26, FRIEZE - 0.32, 0.14), m["marble"], tile=1.2)
                for j in range(4):
                    xx = x - 0.15 + 0.1 * j
                    obox(b, fr, (xx - 0.014, 0.7, 0.14), (xx + 0.014, FRIEZE - 0.5, 0.152), m["cream"])
                obox(b, fr, (x - 0.32, FRIEZE - 0.32, 0.0), (x + 0.32, FRIEZE - 0.18, 0.2), m["gold"])
                obox(b, fr, (x - 0.38, FRIEZE - 0.18, 0.0), (x + 0.38, FRIEZE, 0.25), m["gold"])
                for s in (-1, 1):
                    b.sphere(tuple(fr.p(x + s * 0.3, FRIEZE - 0.26, 0.2)), 0.06, m["gold"], seg=8, rings=5)
                # the sconce
                obox(b, fr, (x - 0.07, 2.35, 0.14), (x + 0.07, 2.7, 0.16), m["gold"])
                for s in (-1, 1):
                    tube(b, fr.p(x, 2.45, 0.16), fr.p(x + s * 0.17, 2.55, 0.3), 0.012, m["gold"], seg=5)
                    cup = fr.p(x + s * 0.17, 2.56, 0.3)
                    b.cylinder(tuple(cup), (0, 1, 0), 0.03, 0.02, m["gold"], seg=8)
                    b.cylinder((cup.x, cup.y + 0.02, cup.z), (0, 1, 0), 0.013, 0.09, m["white"], seg=6)
                    b.sphere((cup.x, cup.y + 0.15, cup.z), 0.022, m["bulb"], seg=6, rings=4, squash=1.6)
            for x in paintings[wall]:
                kind = "sunset" if k % 2 == 0 else "harbour"
                k += 1
                w, h, yc = 0.95, 0.72, 3.25
                obox(b, fr, (x - w - 0.12, yc - h - 0.12, 0.0), (x + w + 0.12, yc + h + 0.12, 0.06), m["gold"])
                obox(b, fr, (x - w - 0.04, yc - h - 0.04, 0.06), (x + w + 0.04, yc + h + 0.04, 0.075), m["wood"])
                obox(b, fr, (x - w, yc - h, 0.075), (x + w, yc + h, 0.08), m["painting_" + kind], faces=("+z",),
                     rects={"+z": (0.0, 0.0, 1.0, 1.0)})
                b.sphere(tuple(fr.p(x, yc + h + 0.2, 0.05)), 0.05, m["gold"], seg=8, rings=4)
        # signs hung over the games, gold on mahogany boards
        for name, text, x, z, yaw in (("poker", "POKER ROOM", -11.3, -4.9, 0.0), ("blackjack", "BLACKJACK", 12.2, -4.9, 0.0),
                                       ("craps", "CRAPS", -12.8, 0.0, 90.0), ("roulette", "ROULETTE", 13.0, 0.0, -90.0)):
            fr = Frame(x, z, yaw)
            wid = 0.26 * len(text) + 0.4
            obox(b, fr, (-wid / 2, 3.95, -0.05), (wid / 2, 4.55, 0.05), m["wood"], tile=0.8)
            sweep(b, fr, [(-wid / 2, -0.05), (wid / 2, -0.05), (wid / 2, 0.05), (-wid / 2, 0.05)],
                  [(0.0, 3.94), (0.025, 3.96), (0.025, 4.54), (0.0, 4.56)], m["gold"])
            for s in (-1, 1):
                tube(b, fr.p(s * (wid / 2 - 0.2), 4.55, 0), fr.p(s * (wid / 2 - 0.2), H, 0), 0.01, m["brass"], seg=6, caps=False)
            for side, dy in ((0.0, 0.051), (180.0, 0.051)):
                p = fr.p(0, 4.25, dy if side == 0.0 else -dy)
                lettering(f"sign_{name}_{int(side)}", text, 0.32, m["sign"], self.coll, tuple(p), (yaw + side) % 360,
                          depth=0.01)

    # --- all of it

    def build(self):
        t0 = time.time()
        for step in ("shell", "ceiling", "entrance", "walls_dressing", "slots", "poker", "blackjack", "craps",
                     "roulette", "wheels", "cashier", "bar", "stage", "chandeliers", "plants", "env"):
            if hasattr(self, step):
                getattr(self, step)()
        ob = self.b.finish("casino_room", self.coll, smooth_angle=35)
        log(f"casino: {len(ob.data.polygons)} faces, {self.ncol} solid boxes, {self.nuse} things to use, "
            f"{self.nlamp} lamps ({time.time() - t0:.0f} s)")
        if self.nlamp > 32:
            raise SystemExit(f"the casino has {self.nlamp} lamps: the game lights 32 at most")
        return ob


def main(out_dir):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    paths = CA.write_all(AR.TEX)
    AR.write_swatch()
    log(f"textures: {len(paths)} in {AR.TEX}")
    AR.fresh()
    _fonts.clear()
    casino = Casino()
    casino.build()
    texts = [o for o in casino.coll.objects if o.name.startswith("sign_")]
    AR.apply_transforms(texts)
    AR.save_blend(os.path.join(out_dir, "casino_room.blend"))
    AR.export(os.path.join(out_dir, "casino_room.glb"), lights=True)
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = [a for a in argv if not a.startswith("--")]
    main(args[0] if args else os.path.join(HERE, "export"))
