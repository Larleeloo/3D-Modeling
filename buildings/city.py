"""
The city's buildings for Larson's Game - steam-age London in the game's
blend of steampunk and the medieval: brick terraces and stucco townhouses,
tenements and mansion flats, shops, a tavern, a bank, a clockmaker's, a
department store, a theatre, a grand hotel, a great clock tower, a domed
cathedral, a railway station and its iron-and-glass train shed, a gas
holder, an engine house, wharf warehouses, an airship's mooring tower, iron
bridges, a covered market, a bandstand, a palm house - and the street's
furniture: post boxes, speaking boxes, news stands, gas lamps, railings,
advertising columns, street clocks, a cab shelter, a steam carriage and a
locomotive.

Built as buildings.py builds its own (the same kit, the same parts coloured
and patterned in the game), registered beside them: run buildings.py as
always and these are made too.

    python buildings/buildings.py mesh /path/to/Larsons-Game/assets/buildings only=terrace_house,...
    python buildings/model_preview.py preview.png only=terrace_house,bank

They are filed under the editor's "City" (group "city"); their furniture
inside comes from the game (level/Interiors.java).
"""

import math

import numpy as np

import kit
from kit import Mesh, T, Rz, Rx, Ry, box, cbox
from buildings import (Building, Furniture, Fixture, register, house_block, fit_window, fit_door, chimney,
                       string_course, timber_frame, gear, pipe, striped_awning, half_cylinder_x)

CITY = "city"


# ------------------------------------------------------------------ the city's kit

def plinth(b, W, D, h=0.35, out=0.08, part="foundation"):
    b.add(part, box(-W / 2 - out, W / 2 + out, -D / 2 - out, D / 2 + out, -0.6, h))


def block(b, W, D, H, walls="walls", sides="side_walls", t=0.3, z0=0.0, y0=0.0, ceiling=True):
    """Four walls round a W x D plan (its middle at y0), z0 to H: the front and back of `walls`, the ends of
    `sides`, a slab over them so nothing shows through from above."""
    yf, yb = y0 - D / 2, y0 + D / 2
    b.add(walls, box(-W / 2, W / 2, yf, yf + t, z0, H, skip=("bottom",)))
    b.add(walls, box(-W / 2, W / 2, yb - t, yb, z0, H, skip=("bottom",)))
    b.add(sides, box(-W / 2, -W / 2 + t, yf + t, yb - t, z0, H, skip=("bottom", "front", "back")))
    b.add(sides, box(W / 2 - t, W / 2, yf + t, yb - t, z0, H, skip=("bottom", "front", "back")))
    if ceiling:
        b.add(walls, box(-W / 2 + t, W / 2 - t, yf + t, yb - t, H - 0.1, H, skip=("bottom",)))


def rim(b, part, W, D, z, h, out, y0=0.0):
    """A band right round a W x D block, z to z + h, standing `out` proud of it: a cornice, a string course."""
    b.add(part, box(-W / 2 - out, W / 2 + out, y0 - D / 2 - out, y0 + D / 2 + out, z, z + h))


def parapet(b, part, W, D, z, h=0.8, t=0.25, coping=None, y0=0.0):
    """A low wall round the edge of a flat roof, its coping on top."""
    yf, yb = y0 - D / 2, y0 + D / 2
    for m in (box(-W / 2, W / 2, yf, yf + t, z, z + h), box(-W / 2, W / 2, yb - t, yb, z, z + h),
              box(-W / 2, -W / 2 + t, yf + t, yb - t, z, z + h), box(W / 2 - t, W / 2, yf + t, yb - t, z, z + h)):
        b.add(part, m)
    if coping:
        for m in (box(-W / 2 - 0.06, W / 2 + 0.06, yf - 0.06, yf + t + 0.06, z + h, z + h + 0.12),
                  box(-W / 2 - 0.06, W / 2 + 0.06, yb - t - 0.06, yb + 0.06, z + h, z + h + 0.12),
                  box(-W / 2 - 0.06, -W / 2 + t + 0.06, yf + t + 0.06, yb - t - 0.06, z + h, z + h + 0.12),
                  box(W / 2 - t - 0.06, W / 2 + 0.06, yf + t + 0.06, yb - t - 0.06, z + h, z + h + 0.12)):
            b.add(coping, m)


def gable_roof(b, W, D, z, pitch, over=0.3, gable_over=0.25, part="roof", ends=None, y0=0.0, thick=0.16):
    """A pitched roof over a W x D block from z, its ridge along x; its gable ends' triangles of `ends`."""
    roof, zr = kit.gable_roof(W, D, z, pitch, over=over, gable_over=gable_over, thick=thick)
    b.add(part, roof.moved(T(0, y0, 0)))
    if ends:
        k = thick / math.cos(math.radians(pitch))
        prof = [(y0 - D / 2, z - 0.01), (y0 + D / 2, z - 0.01), (y0, zr - k / 2)]
        for x0, x1 in ((-W / 2, -W / 2 + 0.3), (W / 2 - 0.3, W / 2)):
            b.add(ends, kit.extrude(prof, (0, 1, 0), (0, 0, 1), (0, 0, 0), x0, x1))
    return zr


def gable_roof_y(b, W, D, z, pitch, over=0.3, gable_over=0.25, part="roof", ends=None, thick=0.16):
    """A pitched roof with its ridge front to back (along y): its gable faces the street."""
    roof, zr = kit.gable_roof(D, W, z, pitch, over=over, gable_over=gable_over, thick=thick)
    b.add(part, roof.moved(Rz(90)))
    if ends:
        k = thick / math.cos(math.radians(pitch))
        prof = [(-W / 2, z - 0.01), (W / 2, z - 0.01), (0, zr - k / 2)]
        for y0, y1 in ((-D / 2, -D / 2 + 0.3), (D / 2 - 0.3, D / 2)):
            b.add(ends, kit.extrude(prof, (1, 0, 0), (0, 0, 1), (0, 0, 0), -y1, -y0))
    return zr


def mansard(b, W, D, z0, h, inset, part="roof", top_part=None, y0=0.0):
    """A mansard: steep slopes from the W x D eaves at z0 in by `inset` to a flat top h up."""
    x0, x1, ya, yb = -W / 2, W / 2, y0 - D / 2, y0 + D / 2
    a = [(x0, ya, z0), (x1, ya, z0), (x1, yb, z0), (x0, yb, z0)]
    c = [(x0 + inset, ya + inset, z0 + h), (x1 - inset, ya + inset, z0 + h), (x1 - inset, yb - inset, z0 + h),
         (x0 + inset, yb - inset, z0 + h)]
    m = Mesh()
    for i in range(4):
        j = (i + 1) % 4
        m.poly([a[i], a[j], c[j], c[i]])
    b.add(part, m)
    t = Mesh().poly(c)
    b.add(top_part or part, t)
    return z0 + h


def dormer(b, x, y_face, z0, w=1.1, h=1.3, depth=1.4, roof="roof", walls="walls", glass="windows", trim="trim"):
    """A dormer standing out of a roof's front slope: its face at y_face, z0 up, a little gabled roof."""
    b.add(walls, box(x - w / 2, x + w / 2, y_face, y_face + depth, z0, z0 + h))
    pr = [(-w / 2 - 0.12, z0 + h), (w / 2 + 0.12, z0 + h), (0, z0 + h + w * 0.55)]
    b.add(roof, kit.extrude(pr, (1, 0, 0), (0, 0, 1), (x, y_face - 0.1, 0), -depth - 0.1, 0))
    g, f, _ = kit.window(w * 0.62, h * 0.62, z0 + h * 0.18, shutters=False, cross=True)
    b.add(glass, g.moved(T(x, y_face, 0)))
    b.add(trim, f.moved(T(x, y_face, 0)))


def dome(cx, cy, r, z0, h, seg=16, rings=6, onion=0.0):
    """A dome (or, onion > 0, an onion dome swelling out first) on a circle of radius r at z0, h tall."""
    m = Mesh()
    prev_r, prev_z = r, z0
    for i in range(1, rings + 1):
        t = i / rings
        if onion > 0:
            rr = r * (1 + onion * math.sin(t * math.pi)) * math.cos(t * math.pi / 2) ** 0.8
        else:
            rr = r * math.cos(t * math.pi / 2)
        zz = z0 + h * math.sin(t * math.pi / 2)
        if i == rings:
            m.add(kit.cone(cx, cy, prev_r, prev_z, z0 + h - prev_z, seg=seg, bottom=False))
        else:
            m.add(kit.cylinder(cx, cy, prev_r, rr, prev_z, zz, seg=seg, top=False, bottom=False))
        prev_r, prev_z = rr, zz
    return m


def column(b, part, x, y, z0, z1, r=0.3, seg=10, square=False):
    """A column: its base, its shaft, its capital."""
    if square:
        b.add(part, box(x - r, x + r, y - r, y + r, z0 + 0.25, z1 - 0.3))
    else:
        b.add(part, kit.cylinder(x, y, r, r * 0.9, z0 + 0.25, z1 - 0.3, seg=seg, top=False, bottom=False))
    b.add(part, box(x - r * 1.35, x + r * 1.35, y - r * 1.35, y + r * 1.35, z0, z0 + 0.25))
    b.add(part, box(x - r * 1.4, x + r * 1.4, y - r * 1.4, y + r * 1.4, z1 - 0.3, z1))


def pediment(b, part, x0, x1, y_face, depth, z, h):
    """A triangular pediment over a front, its face at y_face (facing -y), reaching `depth` back."""
    prof = [(x0, z), (x1, z), ((x0 + x1) / 2, z + h)]
    b.add(part, kit.extrude(prof, (1, 0, 0), (0, 0, 1), (0, y_face, 0), -depth, 0))


def wall_poly(pts, depth):
    """A flat shape in a wall's frame (x along, z up; counter-clockwise), standing `depth` proud of the face."""
    return kit.extrude(pts, (1, 0, 0), (0, 0, 1), (0, 0, 0), 0, depth)


def frame_ring(pts, f, depth):
    """A frame round the outline `pts` (a wall's frame, counter-clockwise), f wide, `depth` proud."""
    n = len(pts)
    P = [np.array(p, float) for p in pts]
    out = []
    for i in range(n):
        a, c, d = P[i - 1], P[i], P[(i + 1) % n]
        e1, e2 = c - a, d - c
        n1 = np.array([e1[1], -e1[0]]) / max(np.linalg.norm(e1), 1e-9)
        n2 = np.array([e2[1], -e2[0]]) / max(np.linalg.norm(e2), 1e-9)
        nm = n1 + n2
        nm = nm / max(np.linalg.norm(nm), 1e-9)
        k = f / max(0.35, float(nm @ n1))
        out.append(c + nm * k)
    m = Mesh()
    for i in range(n):
        j = (i + 1) % n
        q = [tuple(out[i]), tuple(out[j]), tuple(P[j]), tuple(P[i])]
        m.add(wall_poly(q, depth))
    return m


def arch_pts(w, sill, h, seg=8):
    """A round-headed opening's outline: w wide, from sill to its crown h up."""
    r = w / 2
    spring = sill + h - r
    pts = [(-r, sill), (r, sill)]
    pts += [(r * math.cos(math.pi * i / seg), spring + r * math.sin(math.pi * i / seg)) for i in range(seg + 1)]
    return pts


def pointed_pts(w, sill, h, seg=5):
    """A pointed (Gothic) opening's outline: w wide, from sill to its point h up."""
    rise = w * math.sin(math.pi / 3)
    spring = sill + h - rise
    pts = [(-w / 2, sill), (w / 2, sill)]
    pts += [(-w / 2 + w * math.cos(a), spring + w * math.sin(a)) for a in np.linspace(0, math.pi / 3, seg + 1)]
    pts += [(w / 2 + w * math.cos(a), spring + w * math.sin(a))
            for a in np.linspace(2 * math.pi / 3, math.pi, seg + 1)][1:]
    return pts


def opening(b, side, W, D, along, pts, glass="windows", frame="trim", f=0.09, sill_part=None, y0=0.0):
    """Glass of outline `pts` on a wall, framed; a sill under it of `sill_part`."""
    M = kit.on_wall(Mesh(), side, W, D, along)
    g = wall_poly(pts, 0.025)
    fr = frame_ring(pts, f, 0.07)
    b.add(glass, kit.on_wall(g, side, W, D, along).moved(T(0, y0, 0)))
    b.add(frame, kit.on_wall(fr, side, W, D, along).moved(T(0, y0, 0)))
    if sill_part:
        xs = [p[0] for p in pts]
        z = min(p[1] for p in pts)
        s = box(min(xs) - f - 0.08, max(xs) + f + 0.08, -0.16, 0, z - f - 0.12, z - f + 0.02)
        b.add(sill_part, kit.on_wall(s, side, W, D, along).moved(T(0, y0, 0)))
    return M


def sash(b, side, W, D, along, sill, w=0.9, h=1.6, glass="windows", frame="trim", dress=None, y0=0.0,
         arched=False, pointed=False):
    """A tall sash window (two over two), framed; a stone lintel and sill of `dress`."""
    if arched or pointed:
        pts = pointed_pts(w, sill, h) if pointed else arch_pts(w, sill, h)
        opening(b, side, W, D, along, pts, glass, frame, sill_part=dress, y0=y0)
        bar = Mesh()
        bar.add(box(-0.025, 0.025, -0.05, 0, sill, sill + h - 0.1))
        bar.add(box(-w / 2, w / 2, -0.05, 0, sill + h * 0.45, sill + h * 0.45 + 0.05))
        b.add(frame, kit.on_wall(bar, side, W, D, along).moved(T(0, y0, 0)))
        return
    g, fr, _ = kit.window(w, h, sill, shutters=False, cross=True)
    b.add(glass, kit.on_wall(g, side, W, D, along).moved(T(0, y0, 0)))
    b.add(frame, kit.on_wall(fr, side, W, D, along).moved(T(0, y0, 0)))
    if dress:
        d = Mesh()
        d.add(box(-w / 2 - 0.2, w / 2 + 0.2, -0.1, 0, sill + h + 0.08, sill + h + 0.34))       # the lintel
        d.add(box(-0.12, 0.12, -0.13, 0, sill + h + 0.08, sill + h + 0.4))                    # its keystone
        d.add(box(-w / 2 - 0.14, w / 2 + 0.14, -0.17, 0, sill - 0.2, sill - 0.08))            # the sill
        b.add(dress, kit.on_wall(d, side, W, D, along).moved(T(0, y0, 0)))


def storeys(b, side, W, D, xs, sills, w=0.9, h=1.6, dress=None, glass="windows", frame="trim", y0=0.0, **kw):
    """A window at each of xs on each storey (its sill at each of sills)."""
    for z in sills:
        for x in xs:
            sash(b, side, W, D, x, z, w, h, glass, frame, dress, y0=y0, **kw)


def bay(b, side, W, D, along, z0, z1, w=2.2, p=0.7, walls="walls", glass="windows", frame="trim", cap="roof",
        y0=0.0):
    """A canted bay window standing p out of a wall, w across its front, z0 to z1, its three faces glazed."""
    plan = [(-w / 2 - p, 0.0), (-w / 2, -p), (w / 2, -p), (w / 2 + p, 0.0), (w / 2 + p, 0.05), (-w / 2 - p, 0.05)]
    body = kit.extrude(plan[::-1], (1, 0, 0), (0, 1, 0), (0, 0, 0), z0, z1)
    m = Mesh().add(body)
    capm = kit.extrude([(x * 1.08, y * 1.12 - 0.02) for x, y in plan[::-1]], (1, 0, 0), (0, 1, 0), (0, 0, 0), z1,
                       z1 + 0.18)
    base = kit.extrude([(x * 1.06, y * 1.1 - 0.02) for x, y in plan[::-1]], (1, 0, 0), (0, 1, 0), (0, 0, 0),
                       z0 - 0.18, z0)
    gl, fr = Mesh(), Mesh()
    hh = (z1 - z0) - 0.7
    # the front face's glass, and each canted side's
    g, f, _ = kit.window(w - 0.5, hh, z0 + 0.4, shutters=False, cross=True)
    gl.add(g.moved(T(0, -p, 0)))
    fr.add(f.moved(T(0, -p, 0)))
    L = p * math.sqrt(2)
    for s in (-1, 1):
        g, f, _ = kit.window(L - 0.3, hh, z0 + 0.4, shutters=False, cross=False)
        M = T(s * (w / 2 + p / 2), -p / 2, 0) @ Rz(-45 * s)
        gl.add(g.moved(M))
        fr.add(f.moved(M))
    put = lambda mesh: kit.on_wall(mesh, side, W, D, along).moved(T(0, y0, 0))   # noqa: E731
    b.add(walls, put(m))
    b.add(cap, put(capm))
    b.add(cap, put(base))
    b.add(glass, put(gl))
    b.add(frame, put(fr))


def railing_mesh(L, h=1.0, gap=0.14, spikes=True):
    """Iron railings along x from 0 to L at y = 0: two rails, bars, spear heads."""
    m = Mesh()
    m.add(box(0, L, -0.025, 0.025, h - 0.06, h))
    m.add(box(0, L, -0.025, 0.025, 0.08, 0.13))
    n = max(1, int(round(L / gap)))
    for i in range(n + 1):
        x = i * L / n
        m.add(box(x - 0.017, x + 0.017, -0.017, 0.017, 0.0, h + (0.05 if spikes else 0)))
        if spikes:
            m.add(kit.pyramid(x - 0.03, x + 0.03, -0.03, 0.03, h + 0.05, 0.1, bottom=False))
    for x in (0, L):
        m.add(box(x - 0.05, x + 0.05, -0.05, 0.05, 0, h + 0.12))
    return m


def railing(b, part, x0, y0, x1, y1, z0=0.0, h=1.0, gap=0.14):
    L = math.hypot(x1 - x0, y1 - y0)
    if L < 1e-6:
        return
    a = math.degrees(math.atan2(y1 - y0, x1 - x0))
    b.add(part, railing_mesh(L, h, gap).moved(T(x0, y0, z0) @ Rz(a)))


def clock_face(b, side, W, D, zc, R=0.9, along=0.0, face="clock", hands="hands", ring="brass", hour=4):
    """A clock on a wall: its face, a ring round it, numerals and hands."""
    fm = Mesh().add(kit.cylinder(0, 0, R, R, 0, 0.06, seg=20).moved(T(0, 0, zc) @ Rx(90)))
    rm = Mesh().add(kit.cylinder(0, 0, R * 1.13, R * 1.13, 0, 0.04, seg=20).moved(T(0, 0.02, zc) @ Rx(90)))
    hm = Mesh()
    hm.add(box(-0.04, 0.04, -0.1, -0.06, zc - 0.05, zc + R * 0.8))
    hm.add(box(-0.04, R * 0.58, -0.1, -0.06, zc - 0.04, zc + 0.04).moved(T(0, 0, zc) @ Ry(-30 * (hour - 3))
                                                                         @ T(0, 0, -zc)))
    for k in range(12):
        hm.add(box(-0.03, 0.03, -0.09, -0.06, zc + R * 0.82, zc + R * 0.95).moved(T(0, 0, zc) @ Ry(30 * k)
                                                                                 @ T(0, 0, -zc)))
    b.add(ring, kit.on_wall(rm, side, W, D, along))
    b.add(face, kit.on_wall(fm, side, W, D, along))
    b.add(hands, kit.on_wall(hm, side, W, D, along))


def stack(b, x, y, z0, z1, w=1.2, d=0.6, pots=3, part="chimney", pot_part=None):
    """A chimney stack, w by d, its cap and a row of pots along it."""
    b.add(part, box(x - w / 2, x + w / 2, y - d / 2, y + d / 2, z0, z1))
    b.add(part, box(x - w / 2 - 0.08, x + w / 2 + 0.08, y - d / 2 - 0.08, y + d / 2 + 0.08, z1, z1 + 0.15))
    for i in range(pots):
        px = x - w / 2 + (i + 0.5) * w / pots
        b.add(pot_part or part, kit.cylinder(px, y, 0.11, 0.09, z1 + 0.15, z1 + 0.55, seg=8))


def hanging_sign(b, side, W, D, along, z, w=0.9, h=0.7, out=0.25, bracket="brass", board="sign", face="lettering"):
    """A sign hung from an iron bracket, at right angles to the wall."""
    m, s, f = Mesh(), Mesh(), Mesh()
    m.add(box(-0.03, 0.03, -out - w - 0.1, 0, z + 0.05, z + 0.11))
    m.add(box(-0.03, 0.03, -0.08, 0, z - h - 0.2, z + 0.11))
    m.add(box(-0.02, 0.02, -out - 0.05, -out + 0.0, z - 0.1, z + 0.05))
    m.add(box(-0.02, 0.02, -out - w + 0.05, -out - w + 0.1, z - 0.1, z + 0.05))
    s.add(box(-0.05, 0.05, -out - w, -out, z - 0.1 - h, z - 0.1))
    f.add(box(-0.07, 0.07, -out - w + 0.12, -out - 0.12, z - h + 0.02, z - 0.22))
    for part, mesh in ((bracket, m), (board, s), (face, f)):
        b.add(part, kit.on_wall(mesh, side, W, D, along))


def fascia(b, W, D, z, h=0.55, out=0.12, along=0.0, w=None, board="sign", face="lettering", y0=0.0):
    """A shop's fascia board over its front, and its name on it."""
    w = W if w is None else w
    b.add(board, box(along - w / 2, along + w / 2, y0 - D / 2 - out, y0 - D / 2, z, z + h))
    b.add(face, box(along - w * 0.36, along + w * 0.36, y0 - D / 2 - out - 0.03, y0 - D / 2 - out, z + 0.1,
                    z + h - 0.1))


def shopfront(b, W, D, along, w, z0=0.35, h=2.6, glass="windows", frame="shopfront", door_part="door", door_at=0.0,
              y0=0.0):
    """A shop's front: plate glass either side of its door, a stall riser under it, pilasters at its ends."""
    yf = y0 - D / 2
    x0, x1 = along - w / 2, along + w / 2
    b.add(frame, box(x0 - 0.2, x0 + 0.05, yf - 0.16, yf, 0, z0 + h + 0.2))
    b.add(frame, box(x1 - 0.05, x1 + 0.2, yf - 0.16, yf, 0, z0 + h + 0.2))
    dw = 1.1
    dx = along + door_at
    for a, c in ((x0 + 0.05, dx - dw / 2 - 0.08), (dx + dw / 2 + 0.08, x1 - 0.05)):
        if c - a < 0.3:
            continue
        b.add(frame, box(a, c, yf - 0.12, yf, z0 - 0.3, z0 + 0.45))                    # the stall riser
        b.add(glass, box(a, c, yf - 0.05, yf, z0 + 0.45, z0 + h - 0.3))
        b.add(frame, box(a, c, yf - 0.1, yf, z0 + h - 0.3, z0 + h))                     # the transom rail
        b.add(glass, box(a, c, yf - 0.04, yf, z0 + h, z0 + h + 0.12))
        n = max(1, int((c - a) / 1.0))
        for i in range(1, n):
            x = a + i * (c - a) / n
            b.add(frame, box(x - 0.03, x + 0.03, yf - 0.08, yf, z0 + 0.45, z0 + h))
    d, fr = kit.door(dw, z0 + h - 0.35)
    b.add(door_part, d.moved(T(dx, yf - 0.04, 0)))
    b.add(frame, fr.moved(T(dx, yf - 0.04, 0)))


def front_steps(b, x, y_face, w, n, rise=0.17, tread=0.32, part="foundation"):
    """n steps up to a door at x on a front at y_face (facing -y): the top step at the door's sill."""
    for i in range(n):
        top = rise * (n - i)
        y0 = y_face - (i + 1) * tread
        b.add(part, box(x - w / 2, x + w / 2, y0, y_face, -0.3, top))
        b.step(x - w / 2, x + w / 2, y0, y0 + tread, top)


def lamp_bracket(b, side, W, D, along, z, part="brass", glass="lamp"):
    """A gas lamp on a curly iron bracket, out from a wall."""
    m, g = Mesh(), Mesh()
    m.add(box(-0.03, 0.03, -0.6, 0, z, z + 0.06))
    m.add(box(-0.03, 0.03, -0.06, 0, z - 0.4, z + 0.06))
    m.add(box(-0.025, 0.025, -0.35, -0.3, z - 0.3, z))
    m.add(kit.pyramid(-0.16, 0.16, -0.76, -0.44, z - 0.08, 0.16, bottom=True))
    g.add(kit.cylinder(0, 0, 0.11, 0.15, z - 0.45, z - 0.08, seg=6).moved(T(0, -0.6, 0)))
    m.add(kit.cylinder(0, -0.6, 0.06, 0.06, z - 0.52, z - 0.45, seg=6))
    b.add(part, kit.on_wall(m, side, W, D, along))
    b.add(glass, kit.on_wall(g, side, W, D, along))


def downpipe(b, part, x, y, z0, z1, r=0.06):
    b.add(part, kit.cylinder(x, y, r, r, z0, z1, seg=6))
    b.add(part, box(x - r * 2, x + r * 2, y - r * 2, y + r * 2, z1 - 0.2, z1))


def gauge(b, part, glass_part, x, y, z, r=0.16, facing=0.0):
    """A pressure gauge on a pipe: a brass drum, its glass face."""
    M = T(x, y, z) @ Rz(facing)
    b.add(part, kit.cylinder(0, 0, r, r, 0, 0.08, seg=10).moved(M @ Rx(90)))
    b.add(glass_part, kit.cylinder(0, 0, r * 0.75, r * 0.75, 0.08, 0.09, seg=10).moved(M @ Rx(90)))


def lattice(b, part, pts, r=0.06):
    """Iron members from point to point (each (x, y, z)), as pipe() lays them, square in section."""
    for a, c in zip(pts, pts[1:]):
        pipe(b, part, [a, c], r=r, seg=4)


class CityBuilding(Building):
    group = CITY
    mesh_only = True


# ------------------------------------------------------------------ houses and flats

@register
class TerraceHouse(CityBuilding):
    key, label = "terrace_house", "Brick terrace house"

    def build(self):
        W, D, H = 6.0, 8.0, 9.6
        self.part("walls", "Front and back walls", "#8a4a36", "brick")
        self.part("side_walls", "Party walls", "#8a4a36", "brick")
        self.part("dressing", "Stucco and dressings", "#e6dcc6", "ashlar")
        self.part("roof", "Roof", "#4e5874", "slate")
        self.part("trim", "Window frames", "#efe8da", "smooth")
        self.part("door", "Door", "#22303a", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("railings", "Railings", "#2a2a30", "metal")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("chimney", "Chimneys", "#8a4a36", "brick")
        self.part("brass", "Steam pipes", "#c8a050", "metal")
        plinth(self, W, D)
        block(self, W, D, H)
        # the ground floor in stucco, lined like stone; a cornice and a parapet over the top floor
        self.add("dressing", box(-W / 2 - 0.05, W / 2 + 0.05, -D / 2 - 0.05, D / 2 + 0.05, 0.35, 3.3,
                                 skip=("bottom",)))
        rim(self, "dressing", W, D, 3.3, 0.22, 0.1)
        rim(self, "dressing", W, D, H - 0.1, 0.3, 0.22)
        parapet(self, "walls", W, D, H + 0.2, 0.7, coping="dressing")
        zr = gable_roof(self, W - 0.6, D - 0.6, H + 0.2, 32, over=0.0, gable_over=0.0)
        # the door up its steps, its fanlight; a bay window beside it
        self.add("door", box(-2.05, -0.95, -D / 2 - 0.08, -D / 2 - 0.02, 0.85, 3.0))
        self.add("windows", box(-2.0, -1.0, -D / 2 - 0.1, -D / 2 - 0.06, 2.62, 2.95))          # the fanlight
        self.add("dressing", box(-2.35, -0.65, -D / 2 - 0.2, -D / 2, 0.85, 3.1))
        self.add("door", box(-2.05, -0.95, -D / 2 - 0.24, -D / 2 - 0.2, 0.85, 2.55))
        self.add("dressing", box(-2.5, -0.5, -D / 2 - 0.45, -D / 2 - 0.2, 3.05, 3.2))       # the hood over it
        front_steps(self, -1.5, -D / 2 - 0.2, 1.5, 4, rise=0.2)
        bay(self, "front", W, D, 1.3, 0.75, 3.15, w=1.9, p=0.55, walls="dressing", cap="dressing")
        # the upper storeys' sashes, tall on the first floor
        storeys(self, "front", W, D, [-1.5, 1.4], [3.75], w=0.95, h=2.0, dress="dressing")
        storeys(self, "front", W, D, [-1.5, 1.4], [6.85], w=0.95, h=1.55, dress="dressing")
        storeys(self, "back", W, D, [-1.4, 1.5], [1.0, 3.9, 6.9], w=0.9, h=1.5, dress="dressing")
        # the area's railings in front, over the basement's light well
        railing(self, "railings", -W / 2, -D / 2 - 1.5, -2.3, -D / 2 - 1.5, 0.0)
        railing(self, "railings", -0.7, -D / 2 - 1.5, W / 2, -D / 2 - 1.5, 0.0)
        railing(self, "railings", W / 2, -D / 2 - 1.5, W / 2, -D / 2 - 0.05, 0.0)
        # the chimney stacks on the party walls, many pots
        stack(self, -W / 2 + 0.4, 0.6, H, zr + 1.0, w=0.8, d=2.2, pots=1)
        stack(self, W / 2 - 0.4, 0.6, H, zr + 1.0, w=0.8, d=2.2, pots=1)
        for y in (-0.2, 0.6, 1.4):
            self.add("chimney", kit.cylinder(-W / 2 + 0.4, y, 0.11, 0.09, zr + 1.15, zr + 1.6, seg=8))
            self.add("chimney", kit.cylinder(W / 2 - 0.4, y, 0.11, 0.09, zr + 1.15, zr + 1.6, seg=8))
        # a steam main down the front, a gauge on it
        pipe(self, "brass", [(W / 2 - 0.25, -D / 2 - 0.12, H + 0.6), (W / 2 - 0.25, -D / 2 - 0.12, 0.4),
                             (W / 2 - 0.25, -D / 2 - 0.6, 0.4), (W / 2 - 0.25, -D / 2 - 0.6, -0.2)], r=0.07)
        gauge(self, "brass", "windows", W / 2 - 0.25, -D / 2 - 0.2, 1.6)
        self.footprint = [["box", 0, 0, W, D], ["box", 0, -D / 2 - 0.85, W, 1.3]]
        self.door = [-1.5, -D / 2 - 1.9]


@register
class StuccoTownhouse(CityBuilding):
    key, label = "stucco_townhouse", "Stucco townhouse"

    def build(self):
        W, D, H = 7.0, 9.0, 13.0
        self.part("walls", "Front and back walls", "#ece4d2", "plaster")
        self.part("side_walls", "Side walls", "#ece4d2", "plaster")
        self.part("dressing", "Cornices and columns", "#f6f0e2", "ashlar")
        self.part("roof", "Roof", "#4e5874", "slate")
        self.part("trim", "Window frames", "#f4f0e8", "smooth")
        self.part("door", "Door", "#1e2a24", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("railings", "Balconies and railings", "#222228", "metal")
        self.part("foundation", "Foundation", "#8e8a82", "stone_blocks")
        self.part("chimney", "Chimneys", "#d8ccb4", "plaster")
        self.part("brass", "Brass", "#c8a050", "metal")
        plinth(self, W, D, h=0.9)
        block(self, W, D, H)
        rim(self, "dressing", W, D, 3.4, 0.25, 0.12)
        rim(self, "dressing", W, D, 10.2, 0.2, 0.1)
        rim(self, "dressing", W, D, H - 0.2, 0.4, 0.35)
        parapet(self, "walls", W, D, H + 0.2, 0.9, coping="dressing")
        mansard(self, W - 0.8, D - 0.8, H + 0.2, 2.4, 0.9)
        for x in (-1.8, 1.8):
            dormer(self, x, -(D - 0.8) / 2 + 0.4, H + 0.55, w=1.0, h=1.3, depth=1.3)
        # the porch: two columns, an entablature, a balcony over it
        for x in (-2.55, -0.45):
            column(self, "dressing", x, -D / 2 - 1.3, 0.9, 3.5, r=0.2)
        self.add("dressing", box(-2.9, -0.1, -D / 2 - 1.6, -D / 2, 3.5, 3.85))
        railing(self, "railings", -2.9, -D / 2 - 1.55, -0.1, -D / 2 - 1.55, 3.85, 0.85)
        self.add("door", box(-2.05, -0.95, -D / 2 - 0.06, -D / 2 - 0.02, 0.9, 3.0))
        self.add("windows", box(-1.95, -1.05, -D / 2 - 0.08, -D / 2 - 0.06, 2.62, 2.95))
        self.add("trim", box(-2.12, -0.88, -D / 2 - 0.05, -D / 2, 0.9, 3.1))
        self.add("brass", box(-1.25, -1.15, -D / 2 - 0.1, -D / 2 - 0.06, 1.85, 1.95))
        front_steps(self, -1.5, -D / 2 - 1.7, 2.4, 3, rise=0.3)
        self.add("foundation", box(-2.9, -0.1, -D / 2 - 1.7, -D / 2, -0.3, 0.9))
        self.step(-2.9, -0.1, -D / 2 - 1.7, -D / 2, 0.9)
        # the ground floor's two windows, the first floor's tall French windows on a balcony
        storeys(self, "front", W, D, [1.6], [1.4], w=1.0, h=1.7, dress="dressing")
        storeys(self, "front", W, D, [-1.5, 1.6], [4.1], w=1.05, h=2.5, dress="dressing")
        self.add("dressing", box(-W / 2 + 0.2, W / 2 - 0.2, -D / 2 - 0.85, -D / 2, 3.85, 4.0))
        railing(self, "railings", -W / 2 + 0.3, -D / 2 - 0.8, W / 2 - 0.3, -D / 2 - 0.8, 4.0, 0.9)
        storeys(self, "front", W, D, [-1.5, 1.6], [7.3], w=1.0, h=1.9, dress="dressing")
        storeys(self, "front", W, D, [-1.5, 1.6], [10.6], w=0.95, h=1.4, dress="dressing")
        storeys(self, "back", W, D, [-1.6, 1.5], [1.4, 4.4, 7.4, 10.6], w=0.95, h=1.6)
        railing(self, "railings", -W / 2, -D / 2 - 2.6, -2.95, -D / 2 - 2.6, 0)
        railing(self, "railings", -0.05, -D / 2 - 2.6, W / 2, -D / 2 - 2.6, 0)
        stack(self, -W / 2 + 0.45, 1.0, H, H + 3.6, w=0.9, d=2.4, pots=1)
        stack(self, W / 2 - 0.45, 1.0, H, H + 3.6, w=0.9, d=2.4, pots=1)
        for y in (0.1, 1.0, 1.9):
            for x in (-W / 2 + 0.45, W / 2 - 0.45):
                self.add("chimney", kit.cylinder(x, y, 0.11, 0.09, H + 3.75, H + 4.2, seg=8))
        self.footprint = [["box", 0, 0, W, D], ["box", -1.5, -D / 2 - 0.85, 3.0, 1.7]]
        self.door = [-1.5, -D / 2 - 2.6]


@register
class Tenement(CityBuilding):
    key, label = "tenement", "Brick tenement"

    def build(self):
        W, D, H = 12.0, 9.0, 16.0
        self.part("walls", "Front and back walls", "#9a5a3e", "brick")
        self.part("side_walls", "Side walls", "#9a5a3e", "brick")
        self.part("bands", "Stone bands", "#d8cdb4", "ashlar")
        self.part("roof", "Roof", "#5a5a62", "slate")
        self.part("trim", "Window frames", "#e8e0d0", "smooth")
        self.part("door", "Doors", "#3e2a1c", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("iron", "Fire escape", "#2e2e34", "metal")
        self.part("foundation", "Foundation", "#7a7670", "stone_blocks")
        self.part("chimney", "Chimneys", "#9a5a3e", "brick")
        self.part("pipes", "Pipes", "#b87333", "metal")
        self.part("tank", "Water tank", "#6e5a44", "riveted")
        plinth(self, W, D, h=0.45)
        block(self, W, D, H)
        for z in (3.2, 6.4, 9.6, 12.8):
            rim(self, "bands", W, D, z, 0.2, 0.06)
        rim(self, "bands", W, D, H - 0.1, 0.35, 0.25)
        parapet(self, "walls", W, D, H + 0.25, 0.8, coping="bands")
        self.add("roof", box(-W / 2 + 0.25, W / 2 - 0.25, -D / 2 + 0.25, D / 2 - 0.25, H + 0.2, H + 0.32))
        # two doors under arched heads; windows in rows on every floor
        for x in (-3.0, 3.0):
            fit_door(self, "front", W, D, x, w=1.1, h=2.3)
            opening(self, "front", W, D, x, arch_pts(1.3, 2.45, 0.75, seg=6), sill_part=None)
        xs = [-4.6, -1.5, 1.5, 4.6]
        storeys(self, "front", W, D, [-4.6, 0.0, 4.6], [1.0], w=0.9, h=1.5, dress="bands")
        storeys(self, "front", W, D, xs, [3.9, 7.1, 10.3, 13.5], w=0.9, h=1.55, dress="bands")
        storeys(self, "back", W, D, xs, [1.0, 3.9, 7.1, 10.3, 13.5], w=0.85, h=1.4)
        for side in ("right", "left"):
            storeys(self, side, W, D, [-1.5, 1.5], [3.9, 7.1, 10.3, 13.5], w=0.8, h=1.4)
        # the fire escape zig-zagging down the right end: landings, stairs, railings
        x0 = W / 2
        for i, z in enumerate((3.3, 6.5, 9.7, 12.9)):
            self.add("iron", box(x0, x0 + 1.2, -2.6, 2.6, z - 0.08, z))
            railing(self, "iron", x0 + 1.15, -2.6, x0 + 1.15, 2.6, z, 0.95, gap=0.3)
            railing(self, "iron", x0, -2.6, x0 + 1.15, -2.6, z, 0.95, gap=0.3)
            railing(self, "iron", x0 + 1.15, 2.6, x0, 2.6, z, 0.95, gap=0.3)
            ya, yb = (-2.2, 1.8) if i % 2 == 0 else (1.8, -2.2)
            zt = z - 3.2 if i > 0 else 0.6
            lattice(self, "iron", [(x0 + 0.6, ya, z), (x0 + 0.6, yb, zt)], r=0.08)
            for k in range(10):
                t = k / 9
                self.add("iron", box(x0 + 0.25, x0 + 0.95, ya + (yb - ya) * t - 0.12, ya + (yb - ya) * t + 0.12,
                                     z + (zt - z) * t - 0.04, z + (zt - z) * t))
        # the water tank on the roof, on its iron legs; the chimneys; a soil pipe and a gas main
        for x, y in ((2.2, 1.2), (4.2, 1.2), (2.2, 3.0), (4.2, 3.0)):
            self.add("iron", box(x - 0.08, x + 0.08, y - 0.08, y + 0.08, H + 0.3, H + 2.1))
        self.add("tank", box(1.9, 4.5, 0.9, 3.3, H + 2.1, H + 4.1))
        self.add("roof", kit.pyramid(1.8, 4.6, 0.8, 3.4, H + 4.1, 0.5))
        for x in (-4.0, -0.5):
            stack(self, x, 0.0, H, H + 2.6, w=1.5, d=0.7, pots=3)
        pipe(self, "pipes", [(-W / 2 + 0.3, -D / 2 - 0.12, H + 0.3), (-W / 2 + 0.3, -D / 2 - 0.12, 0.2)], r=0.08)
        pipe(self, "pipes", [(-W / 2 - 0.12, -1.0, 2.6), (-W / 2 - 0.12, 2.5, 2.6), (-W / 2 - 0.12, 2.5, 0.2)],
             r=0.1)
        self.footprint = [["box", 0, 0, W, D], ["box", W / 2 + 0.6, 0, 1.2, 5.2]]
        self.door = [-3.0, -D / 2 - 0.9]


@register
class CornerMansion(CityBuilding):
    key, label = "corner_mansion", "Mansion flats with a turret"

    def build(self):
        W, D, H = 12.0, 12.0, 15.0
        self.part("walls", "Front and back walls", "#a04a36", "brick")
        self.part("side_walls", "Side walls", "#a04a36", "brick")
        self.part("stone", "Stone bands", "#e0d2b4", "ashlar")
        self.part("roof", "Roof", "#4a5266", "slate")
        self.part("turret_roof", "Turret's cap", "#5e9a84", "standing_seam")
        self.part("trim", "Window frames", "#efe6d4", "smooth")
        self.part("door", "Door", "#3a2416", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("shopfront", "Shop fronts", "#2e4a3e", "glazed_tiles")
        self.part("sign", "Fascias", "#1e2e26", "boards")
        self.part("lettering", "Names", "#e0b040", "smooth")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("chimney", "Chimneys", "#a04a36", "brick")
        self.part("brass", "Brass", "#c8a050", "metal")
        plinth(self, W, D)
        block(self, W, D, H)
        for z in (3.6, 7.4, 11.2):
            rim(self, "stone", W, D, z, 0.25, 0.08)
        rim(self, "stone", W, D, H - 0.1, 0.4, 0.3)
        zr = mansard(self, W, D, H + 0.3, 2.8, 1.2)
        for x in (-2.0, 2.0):
            dormer(self, x, -D / 2 + 0.5, H + 0.7, w=1.1, h=1.4)
        # the turret on the front-left corner: round, a window on each floor, a copper candle-snuffer cap
        cx, cy, r = -W / 2 + 0.4, -D / 2 + 0.4, 2.1
        self.add("walls", kit.cylinder(cx, cy, r, r, 3.6, H + 1.5, seg=16))
        self.add("stone", kit.cylinder(cx, cy, r + 0.15, r + 0.1, 2.8, 3.8, seg=16))
        for z in (7.4, 11.2, H + 1.4):
            self.add("stone", kit.cylinder(cx, cy, r + 0.1, r + 0.1, z, z + 0.25, seg=16, phase=0))
        self.add("turret_roof", kit.cone(cx, cy, r + 0.35, H + 1.65, 5.2, seg=16))
        self.add("brass", kit.cylinder(cx, cy, 0.06, 0.06, H + 6.8, H + 7.9, seg=6))
        self.add("brass", kit.cylinder(cx, cy, 0.18, 0.18, H + 7.2, H + 7.4, seg=8))
        for z in (4.4, 8.2, 12.0):
            for deg in (-135, -90, -180):
                a = math.radians(deg)
                g, f, _ = kit.window(0.8, 1.7, z, shutters=False, cross=True)
                M = T(cx + (r + 0.01) * math.cos(a), cy + (r + 0.01) * math.sin(a), 0) @ Rz(deg + 90)
                self.add("windows", g.moved(M))
                self.add("trim", f.moved(M))
        # the shops along the ground floor of both streets, each a fascia, the flats' door between
        for along, w in ((1.2, 4.0), (-2.2, 3.0)):
            shopfront(self, W, D, along, w, door_at=0.9 if along > 0 else -0.6)
            fascia(self, W, D, 3.0, along=along, w=w + 0.3)
        self.add("shopfront", box(-W / 2 - 0.12, W / 2 + 0.12, -D / 2 - 0.12, D / 2 + 0.12, 0.35, 0.8))
        fit_door(self, "front", W, D, 4.6, w=1.1, h=2.4)
        for side, xs in (("front", [-2.0, 1.2, 4.2]), ("left", [-4.2, -1.2, 2.0]), ("back", [-4.0, -1.3, 1.4, 4.0]),
                         ("right", [-4.0, -1.3, 1.4, 4.0])):
            storeys(self, side, W, D, xs, [4.3, 8.1, 11.9], w=1.0, h=1.9, dress="stone")
        g, f, _ = kit.window(3.4, 2.3, 0.8, shutters=False, cross=True)          # a shop window round the corner
        self.add("windows", kit.on_wall(g, "left", W, D, 1.4))
        self.add("trim", kit.on_wall(f, "left", W, D, 1.4))
        bay(self, "front", W, D, -0.4, 4.1, 11.0, w=2.0, p=0.6, walls="walls", cap="stone")
        stack(self, 2.5, 2.0, zr, zr + 2.0, w=2.0, d=0.8, pots=4)
        stack(self, -3.0, 3.0, zr, zr + 2.0, w=1.6, d=0.8, pots=3)
        lamp_bracket(self, "front", W, D, 3.4, 3.3, glass="windows")
        self.footprint = [["box", 0, 0, W, D], ["circle", cx, cy, r + 0.1]]
        self.door = [4.6, -D / 2 - 0.9]


@register
class LodgingHouse(CityBuilding):
    key, label = "lodging_house", "Half-timbered lodging house"

    def build(self):
        W, D = 6.5, 8.0
        F = 3.0              # a storey
        J = 0.45             # each storey jutting out over the one under it
        self.part("walls", "Plaster", "#e2d6b8", "plaster")
        self.part("side_walls", "Side walls", "#d8cba8", "plaster")
        self.part("beams", "Beams", "#3a281a", "timber")
        self.part("roof", "Roof", "#5a4a3c", "shingles")
        self.part("stone", "Ground floor", "#8e887c", "stone_blocks")
        self.part("trim", "Trim", "#3a281a", "timber")
        self.part("door", "Door", "#5a2e1e", "boards")
        self.part("shutters", "Shutters", "#5a6e3a", "boards")
        self.part("windows", "Windows", "#c8b070", "panes", glow=True)
        self.part("foundation", "Foundation", "#6e6a64", "fieldstone")
        self.part("chimney", "Chimney", "#7a4434", "brick")
        self.part("pipes", "Steam pipes", "#b87333", "metal")
        self.part("sign", "Sign", "#5a3a22", "boards")
        self.part("lettering", "Sign's picture", "#d8a040", "smooth")
        plinth(self, W, D)
        self.add("stone", box(-W / 2, W / 2, -D / 2, D / 2, 0.35, F, skip=("bottom",)))
        top = 0.0
        for k in range(1, 4):
            j = J * k
            z0, z1 = F * k, F * (k + 1)
            Wk, Dk = W + 2 * j * 0.4, D + 2 * j
            self.add("walls", box(-Wk / 2, Wk / 2, -Dk / 2, -Dk / 2 + 0.3, z0, z1, skip=("bottom",)))
            self.add("walls", box(-Wk / 2, Wk / 2, Dk / 2 - 0.3, Dk / 2, z0, z1, skip=("bottom",)))
            self.add("side_walls", box(-Wk / 2, -Wk / 2 + 0.3, -Dk / 2 + 0.3, Dk / 2 - 0.3, z0, z1,
                                       skip=("bottom", "front", "back")))
            self.add("side_walls", box(Wk / 2 - 0.3, Wk / 2, -Dk / 2 + 0.3, Dk / 2 - 0.3, z0, z1,
                                       skip=("bottom", "front", "back")))
            # the jetty's beam, sticking out under each storey
            self.add("beams", box(-Wk / 2 - 0.1, Wk / 2 + 0.1, -Dk / 2 - 0.12, Dk / 2 + 0.12, z0 - 0.22, z0))
            timber_frame(self, Wk, Dk, z0, z1 - 0.1, [], side_list=("front", "back"))
            for x in (-1.4, 1.4):
                fit_window(self, "front", Wk, Dk, x, sill=z0 + 0.9, w=0.85, h=1.1)
                fit_window(self, "back", Wk, Dk, x, sill=z0 + 0.9, w=0.85, h=1.1)
            fit_window(self, "right", Wk, Dk, 0, sill=z0 + 0.9, w=0.8, h=1.1)
            fit_window(self, "left", Wk, Dk, 0, sill=z0 + 0.9, w=0.8, h=1.1)
            top = z1
            Wt, Dt = Wk, Dk
        self.add("walls", box(-Wt / 2 + 0.3, Wt / 2 - 0.3, -Dt / 2 + 0.3, Dt / 2 - 0.3, top - 0.1, top))
        # a steep gable to the street, its ridge front to back, a little window in it
        zr = gable_roof_y(self, Wt, Dt, top, 55, over=0.35, gable_over=0.45, ends="walls")
        fit_window(self, "front", Wt, Dt, 0, sill=top + 0.8, w=0.8, h=1.0, shutters=False)
        timber_frame(self, Wt, Dt, top, top + 0.05, [], side_list=("front",))
        fit_door(self, "front", W, D, -1.3, w=1.0, h=2.15)
        fit_window(self, "front", W, D, 1.4, sill=0.9, w=1.4, h=1.2)
        chimney(self, W / 2 - 0.2, 1.5, F * 2, zr - 0.6, s=0.8)
        # copper steam pipes climbing the side, puffing from a stack; a sign on a gear-wheel bracket
        pipe(self, "pipes", [(-Wt / 2 - 0.1, 2.0, top + 0.3), (-W / 2 - 0.15, 2.0, F - 0.2), (-W / 2 - 0.15, 2.0, 0.3)],
             r=0.09)
        hanging_sign(self, "front", W, D, 2.9, F - 0.1, w=0.8, h=0.65, bracket="pipes")
        self.add("pipes", gear(0.28, 9, -0.03, 0.03, hub=0.08), T(2.9, -D / 2 - 0.6, F + 0.25) @ Ry(90))
        self.footprint = [["box", 0, 0, W, D]]
        self.door = [-1.3, -D / 2 - 0.8]


# ------------------------------------------------------------------ shops and trades

@register
class CornerShop(CityBuilding):
    key, label = "corner_shop", "Corner shop"

    def build(self):
        W, D, H, C = 7.0, 7.0, 9.4, 1.6          # C: how much of the front-right corner is cut away
        self.part("walls", "Walls", "#9a5a3e", "brick")
        self.part("side_walls", "Side walls", "#9a5a3e", "brick")
        self.part("shopfront", "Shop front", "#6a2a26", "boards")
        self.part("sign", "Fascia", "#2a2a30", "boards")
        self.part("lettering", "Name", "#e0c060", "smooth")
        self.part("awning", "Awning", "#2e6a4a", "woven")
        self.part("awning2", "Awning stripes", "#e8dcc0", "woven")
        self.part("roof", "Roof", "#4e5874", "slate")
        self.part("dressing", "Dressings", "#e0d4b8", "ashlar")
        self.part("trim", "Window frames", "#efe8da", "smooth")
        self.part("door", "Door", "#3a2416", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("chimney", "Chimney", "#9a5a3e", "brick")
        self.part("brass", "Lamp and brass", "#c8a050", "metal")
        plan = [(-W / 2, -D / 2), (W / 2 - C, -D / 2), (W / 2, -D / 2 + C), (W / 2, D / 2), (-W / 2, D / 2)]
        self.add("foundation", kit.extrude([(x * 1.03, y * 1.03) for x, y in plan], (1, 0, 0), (0, 1, 0),
                                           (0, 0, 0), -0.6, 0.35))
        self.add("walls", kit.extrude(plan, (1, 0, 0), (0, 1, 0), (0, 0, 0), 0.35, H))
        for z, h, o in ((3.4, 0.22, 1.02), (H - 0.1, 0.35, 1.05)):
            self.add("dressing", kit.extrude([(x * o, y * o) for x, y in plan], (1, 0, 0), (0, 1, 0), (0, 0, 0),
                                             z, z + h))
        self.add("roof", kit.extrude([(x * 0.98, y * 0.98) for x, y in plan], (1, 0, 0), (0, 1, 0), (0, 0, 0),
                                     H + 0.25, H + 1.1))
        self.add("roof", kit.extrude([(x * 0.7, y * 0.7) for x, y in plan], (1, 0, 0), (0, 1, 0), (0, 0, 0),
                                     H + 1.1, H + 1.3))
        # the shop: glass along both streets, its door in the cut corner under the fascia
        shopfront(self, W, D, -1.0, 4.4, door_at=-1.4)
        for side, along, w in (("right", 0.9, 3.8),):
            g, f, _ = kit.window(w, 2.2, 0.8, shutters=False, cross=True)
            self.add("windows", kit.on_wall(g, side, W, D, along))
            self.add("shopfront", kit.on_wall(f, side, W, D, along))
            self.add("shopfront", kit.on_wall(box(-w / 2 - 0.2, w / 2 + 0.2, -0.12, 0, 0, 0.8), side, W, D, along))
        cx, cy = W / 2 - C / 2, -D / 2 + C / 2
        L = C * math.sqrt(2)
        M = T(cx, cy, 0) @ Rz(45)
        d, fr = kit.door(1.0, 2.4)
        self.add("door", d.moved(M))
        self.add("shopfront", fr.moved(M))
        self.add("sign", box(-L / 2, L / 2, -0.14, 0, 2.85, 3.35).moved(M))
        self.add("lettering", box(-L * 0.35, L * 0.35, -0.17, -0.14, 2.95, 3.25).moved(M))
        fascia(self, W, D, 2.85, along=-0.75, w=W - C - 0.2)
        self.add("sign", kit.on_wall(box(-(D - C) / 2 + 0.1, (D - C) / 2 - 0.1, -0.12, 0, 2.85, 3.35), "right", W,
                                     D, C / 2))
        self.add("lettering", kit.on_wall(box(-1.4, 1.4, -0.15, -0.12, 2.95, 3.25), "right", W, D, C / 2))
        striped_awning(self, -W / 2 + 0.3, W / 2 - C - 0.3, -D / 2 - 1.2, 2.55, -D / 2 - 0.05, 2.85, n=8)
        # the flats over it
        storeys(self, "front", W, D, [-2.2, 0.2], [4.0, 6.9], w=0.9, h=1.6, dress="dressing")
        storeys(self, "right", W, D, [-1.2, 1.8], [4.0, 6.9], w=0.9, h=1.6, dress="dressing")
        storeys(self, "back", W, D, [-1.5, 1.5], [1.0, 4.0, 6.9], w=0.85, h=1.5)
        storeys(self, "left", W, D, [0.0], [4.0, 6.9], w=0.85, h=1.5)
        stack(self, -W / 2 + 0.5, 1.2, H, H + 2.6, w=0.8, d=1.8, pots=1)
        lamp_bracket(self, "front", W, D, -3.1, 3.3, glass="windows")
        self.footprint = [["box", -C / 2, 0, W - C, D], ["box", W / 2 - C / 2, C / 2, C, D - C]]
        self.door = [cx + 0.75, cy - 0.75]


@register
class Tavern(CityBuilding):
    key, label = "tavern", "Tavern"

    def build(self):
        W, D, E = 9.0, 8.0, 8.6
        self.part("walls", "Front and back walls", "#e0d2b2", "plaster")
        self.part("side_walls", "Side walls", "#8a4a36", "brick")
        self.part("tiles", "Ground floor tiles", "#2e5a44", "glazed_tiles")
        self.part("beams", "Beams", "#3a281a", "timber")
        self.part("roof", "Roof", "#5a4a3c", "slate")
        self.part("trim", "Trim", "#3a281a", "timber")
        self.part("door", "Doors", "#4a2a18", "boards")
        self.part("windows", "Windows", "#e0b060", "panes", glow=True)
        self.part("sign", "Sign", "#3a2416", "boards")
        self.part("lettering", "Sign's picture", "#d8a040", "smooth")
        self.part("foundation", "Foundation", "#6e6a64", "stone_blocks")
        self.part("chimney", "Chimneys", "#7a4434", "brick")
        self.part("brass", "Brass and lamps", "#c8a050", "metal")
        zr = house_block(self, W, D, E, 48, over=0.4, gable_over=0.35, roof_thick=0.18)
        # the ground floor dressed in green tiles: big arched windows, double doors, a brass rail
        self.add("tiles", box(-W / 2 - 0.08, W / 2 + 0.08, -D / 2 - 0.08, D / 2 + 0.08, 0.35, 3.2,
                              skip=("bottom",)))
        rim(self, "trim", W, D, 3.2, 0.3, 0.16)
        for x in (-2.9, 2.9):
            opening(self, "front", W + 0.16, D + 0.16, x, arch_pts(2.1, 0.8, 2.15), sill_part="trim")
        opening(self, "front", W + 0.16, D + 0.16, 0, arch_pts(1.6, 2.45, 0.75), sill_part=None)
        for x in (-0.38, 0.38):
            d, fr = kit.door(0.74, 2.35)
            self.add("door", kit.on_wall(d, "front", W + 0.16, D + 0.16, x))
        self.add("trim", kit.on_wall(box(-0.85, 0.85, -0.1, 0, 2.35, 2.48), "front", W + 0.16, D + 0.16, 0))
        for side in ("right", "left"):
            opening(self, side, W + 0.16, D + 0.16, 0, arch_pts(1.6, 0.9, 1.9), sill_part="trim")
        # the timber-framed floors over it, two of them, windows of small panes
        timber_frame(self, W, D, 3.5, E - 0.12, [6.0], side_list=("front", "back"),
                     top_of=lambda s: min(E - 0.12, self.roof_under(D / 2 + 0.05) - 0.08))
        for x in (-3.0, -1.0, 1.0, 3.0):
            fit_window(self, "front", W, D, x, sill=4.2, w=0.8, h=1.2, shutters=False)
            fit_window(self, "back", W, D, x, sill=4.2, w=0.8, h=1.2, shutters=False)
        for x in (-2.0, 2.0):
            fit_window(self, "front", W, D, x, sill=6.7, w=0.8, h=1.0, shutters=False)
        for side in ("right", "left"):
            fit_window(self, side, W, D, 0, sill=4.2, w=0.8, h=1.2, shutters=False)
            fit_window(self, side, W, D, 0, sill=E + 0.6, w=0.7, h=1.0, shutters=False)
        for x in (-2.4, 2.4):
            dormer(self, x, -D / 2 - 0.2, E - 0.1, w=1.2, h=1.2, depth=1.8)
        # the sign on its bracket over the street, a lamp each side of the door, the chimneys
        hanging_sign(self, "front", W + 0.16, D + 0.16, -4.2, 4.4, w=1.0, h=0.85)
        for x in (-1.25, 1.25):
            lamp_bracket(self, "front", W + 0.16, D + 0.16, x, 2.9, glass="windows")
        chimney(self, -W / 2 + 0.7, 1.4, 4.0, zr + 1.0, s=0.9)
        chimney(self, W / 2 - 0.7, -1.2, 4.0, zr + 0.6, s=0.8)
        self.add("brass", box(-W / 2 - 0.12, W / 2 + 0.12, -D / 2 - 0.14, -D / 2 - 0.08, 0.95, 1.0))
        self.footprint = [["box", 0, 0, W + 0.16, D + 0.16]]
        self.door = [0.0, -D / 2 - 0.9]


@register
class Bank(CityBuilding):
    key, label = "bank", "Bank"

    def build(self):
        W, D, H = 14.0, 12.0, 11.0
        self.part("walls", "Front and back walls", "#e2d8c0", "ashlar")
        self.part("side_walls", "Side walls", "#d8ccb2", "ashlar")
        self.part("columns", "Columns", "#efe6d2", "smooth")
        self.part("dressing", "Cornice and pediment", "#e8dec8", "ashlar")
        self.part("roof", "Roof", "#5a6070", "slate")
        self.part("dome", "Dome", "#5e9a84", "standing_seam")
        self.part("clock", "Clock face", "#efe6cc", "smooth", glow=True)
        self.part("hands", "Clock's hands", "#2a2a30", "metal")
        self.part("door", "Bronze doors", "#7a5a2a", "metal")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("trim", "Window frames", "#3a3a40", "metal")
        self.part("foundation", "Steps and plinth", "#9a948a", "stone_blocks")
        self.part("brass", "Gilt", "#d8b050", "metal")
        plinth(self, W, D, h=1.2, out=0.15)
        block(self, W, D, H)
        rim(self, "dressing", W, D, H - 0.2, 0.6, 0.4)
        parapet(self, "walls", W, D, H + 0.4, 1.0, coping="dressing")
        self.add("roof", box(-W / 2 + 0.3, W / 2 - 0.3, -D / 2 + 0.3, D / 2 - 0.3, H + 0.3, H + 0.45))
        # the portico: four columns on a podium, an entablature, a pediment
        yf = -D / 2 - 2.6
        self.add("foundation", box(-5.0, 5.0, yf, -D / 2, -0.3, 1.2))
        self.step(-5.0, 5.0, yf, -D / 2, 1.2)
        for i in range(4):
            top = 1.2 - 0.3 * (i + 1)
            self.add("foundation", box(-5.0 - 0.0, 5.0, yf - 0.4 * (i + 1), yf - 0.4 * i, -0.3, top))
            self.step(-5.0, 5.0, yf - 0.4 * (i + 1), yf - 0.4 * i, top)
        for x in (-4.2, -1.4, 1.4, 4.2):
            column(self, "columns", x, yf + 0.6, 1.2, H - 0.3, r=0.45, seg=12)
        self.add("dressing", box(-5.0, 5.0, yf, -D / 2, H - 0.3, H + 0.5))
        pediment(self, "dressing", -5.2, 5.2, yf - 0.1, 2.0, H + 0.5, 2.4)
        self.add("roof", box(-5.0, 5.0, yf + 1.9, -D / 2 + 0.2, H + 0.5, H + 0.7))
        # the great bronze doors, tall windows behind iron grilles
        d, fr = kit.door(2.2, 4.4)
        self.add("door", kit.on_wall(d, "front", W, D, 0).moved(T(0, 0, 1.2)))
        self.add("dressing", kit.on_wall(fr, "front", W, D, 0).moved(T(0, 0, 1.2)))
        for x in (-2.8, 2.8):
            sash(self, "front", W, D, x, 2.4, w=1.2, h=3.4, frame="trim", dress="dressing", arched=True)
        for x in (-5.8, 5.8):
            sash(self, "front", W, D, x, 2.4, w=1.1, h=3.0, frame="trim", dress="dressing")
            sash(self, "front", W, D, x, 7.0, w=1.0, h=2.2, frame="trim", dress="dressing")
        for side in ("right", "left"):
            storeys(self, side, W, D, [-3.5, 0.0, 3.5], [2.4], w=1.1, h=3.0, frame="trim", dress="dressing",
                    arched=True)
            storeys(self, side, W, D, [-3.5, 0.0, 3.5], [7.0], w=1.0, h=2.2, frame="trim", dress="dressing")
        storeys(self, "back", W, D, [-4.5, -1.5, 1.5, 4.5], [2.4, 7.0], w=1.0, h=2.4, frame="trim")
        # the dome behind the parapet, a lantern on it, a gilt ball; a clock in the pediment
        self.add("walls", kit.cylinder(0, 1.5, 3.0, 3.0, H, H + 2.2, seg=20))
        self.add("dressing", kit.cylinder(0, 1.5, 3.2, 3.2, H + 2.2, H + 2.5, seg=20))
        self.add("dome", dome(0, 1.5, 3.0, H + 2.5, 3.0, seg=20, rings=6))
        self.add("columns", kit.cylinder(0, 1.5, 0.55, 0.55, H + 5.3, H + 6.3, seg=8))
        self.add("dome", kit.cone(0, 1.5, 0.7, H + 6.3, 0.7, seg=8))
        self.add("brass", kit.cylinder(0, 1.5, 0.2, 0.2, H + 7.0, H + 7.35, seg=8))
        fm = Mesh().add(kit.cylinder(0, 0, 0.75, 0.75, 0, 0.06, seg=20).moved(T(0, yf - 0.16, H + 1.5) @ Rx(90)))
        self.add("clock", fm)
        self.add("brass", Mesh().add(kit.cylinder(0, 0, 0.86, 0.86, 0, 0.04, seg=20).moved(
            T(0, yf - 0.12, H + 1.5) @ Rx(90))))
        self.add("hands", box(-0.04, 0.04, yf - 0.22, yf - 0.18, H + 1.45, H + 2.1))
        self.add("hands", box(-0.04, 0.45, yf - 0.22, yf - 0.18, H + 1.46, H + 1.54))
        self.footprint = [["box", 0, 0, W, D], ["box", -4.2, yf + 0.6, 1.0, 1.0], ["box", -1.4, yf + 0.6, 1.0, 1.0],
                          ["box", 1.4, yf + 0.6, 1.0, 1.0], ["box", 4.2, yf + 0.6, 1.0, 1.0]]
        self.door = [0.0, yf - 2.0]


@register
class Clockmaker(CityBuilding):
    key, label = "clockmaker", "Clockmaker's shop"
    anim_frames, anim_degrees, anim_speed = 8, 40.0, 12.0

    def build(self):
        W, D, H = 5.2, 7.0, 9.6
        self.part("walls", "Walls", "#7a4a3a", "brick")
        self.part("side_walls", "Side walls", "#7a4a3a", "brick")
        self.part("shopfront", "Shop front", "#1e3a4a", "boards")
        self.part("roof", "Roof", "#4e5874", "slate")
        self.part("trim", "Trim", "#efe6d4", "smooth")
        self.part("door", "Door", "#1e3a4a", "boards")
        self.part("windows", "Windows", "#c8b070", "panes", glow=True)
        self.part("clock", "Clock face", "#efe6cc", "smooth", glow=True)
        self.part("hands", "Hands", "#2a2a30", "metal")
        self.part("brass", "Brass", "#c8a050", "metal")
        self.part("gears", "Gears", "#b88a3a", "metal")
        self.part("sign", "Fascia", "#1e2e3a", "boards")
        self.part("lettering", "Name", "#e0c060", "smooth")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        plinth(self, W, D)
        block(self, W, D, H)
        rim(self, "trim", W, D, H - 0.15, 0.3, 0.2)
        zr = gable_roof_y(self, W, D, H + 0.1, 50, over=0.3, gable_over=0.35, ends="walls")
        shopfront(self, W, D, 0, W - 0.6, door_at=1.2, frame="shopfront")
        fascia(self, W, D, 3.0, w=W - 0.2)
        # a bow window of many panes on the first floor; windows over it and in the gable
        bay(self, "front", W, D, -0.3, 3.9, 6.2, w=2.0, p=0.6, walls="shopfront", cap="trim")
        storeys(self, "front", W, D, [-1.2, 1.2], [7.0], w=0.8, h=1.4)
        sash(self, "front", W, D, 0, H + 0.6, w=0.9, h=1.4, arched=True)
        storeys(self, "back", W, D, [-1.2, 1.2], [1.0, 4.0, 7.0], w=0.8, h=1.4)
        # the great clock out over the street on its bracket, its works turning on the wall beside it
        cy, cz = -D / 2 - 1.3, 5.2
        self.add("brass", box(1.85, 1.95, -D / 2 - 1.3, -D / 2, 6.3, 6.4))
        self.add("brass", box(1.85, 1.95, -D / 2 - 0.5, -D / 2, 4.2, 6.4))
        for s in (-1, 1):
            face = kit.cylinder(0, 0, 0.75, 0.75, 0.0, 0.05, seg=20).moved(T(1.9 + s * 0.12, cy, cz) @ Ry(90 * s))
            self.add("clock", face)
            self.add("hands", box(1.9 + s * 0.2 - 0.02, 1.9 + s * 0.2 + 0.02, cy - 0.03, cy + 0.03, cz, cz + 0.6))
            self.add("hands", box(1.9 + s * 0.2 - 0.02, 1.9 + s * 0.2 + 0.02, cy - 0.45, cy, cz - 0.03, cz + 0.03))
        self.add("brass", kit.cylinder(0, 0, 0.88, 0.88, -0.14, 0.14, seg=20).moved(T(1.9, cy, cz) @ Ry(90)))
        hub = np.array([-1.0, -D / 2 - 0.12, 7.4])
        self.add_anim("gears", gear(0.85, 14, -0.05, 0.05, hub=0.18), T(*hub) @ Rx(90))
        self.anim_pivot = (hub, "y")
        self.add("gears", gear(0.45, 9, -0.04, 0.04, hub=0.1), T(0.25, -D / 2 - 0.1, 8.15) @ Rx(90))
        self.add("gears", gear(0.32, 8, -0.04, 0.04, hub=0.08), T(-1.95, -D / 2 - 0.1, 6.2) @ Rx(90))
        pipe(self, "brass", [(W / 2 - 0.2, -D / 2 - 0.1, H), (W / 2 - 0.2, -D / 2 - 0.1, 0.4)], r=0.06)
        self.add("brass", kit.cylinder(0, 2.0, 0.2, 0.25, zr - 1.0, zr + 1.2, seg=8))
        self.add("brass", kit.cone(0, 2.0, 0.35, zr + 1.2, 0.4, seg=8))
        self.footprint = [["box", 0, 0, W, D]]
        self.door = [1.2, -D / 2 - 0.9]


@register
class Apothecary(CityBuilding):
    key, label = "apothecary", "Apothecary"

    def build(self):
        W, D, E = 5.6, 7.0, 6.6
        self.part("walls", "Front and back walls", "#d8ccb0", "plaster")
        self.part("side_walls", "Side walls", "#8a5a42", "brick")
        self.part("shopfront", "Shop front", "#2e5a3a", "boards")
        self.part("roof", "Roof", "#4e4a46", "slate")
        self.part("trim", "Trim", "#2e5a3a", "smooth")
        self.part("door", "Door", "#2e5a3a", "boards")
        self.part("windows", "Windows", "#7ac0a0", "panes", glow=True)
        self.part("sign", "Fascia", "#1e3a26", "boards")
        self.part("lettering", "Name", "#e0c060", "smooth")
        self.part("copper", "Copper still", "#b87333", "standing_seam")
        self.part("glass", "Bottles", "#5ab0d0", "smooth", glow=True)
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("chimney", "Chimney", "#8a5a42", "brick")
        zr = house_block(self, W, D, E, 50, over=0.35, gable_over=0.3)
        shopfront(self, W, D, 0, W - 0.5, door_at=-1.3, frame="shopfront")
        fascia(self, W, D, 3.0, w=W)
        # carboys of coloured water in the window, the mortar and pestle over the door
        for i, x in enumerate((-0.3, 0.5, 1.3, 2.0)):
            self.add("glass", kit.cylinder(x, -D / 2 + 0.25, 0.18, 0.12, 1.0, 1.5, seg=8))
            self.add("glass", kit.cylinder(x, -D / 2 + 0.25, 0.06, 0.06, 1.5, 1.75, seg=6))
        mm = Mesh()
        mm.add(kit.cylinder(0, 0, 0.32, 0.2, 0, 0.35, seg=10))
        mm.add(kit.cylinder(0, 0, 0.36, 0.36, 0.35, 0.42, seg=10))
        mm.add(kit.cylinder(0, 0, 0.06, 0.06, 0.2, 0.9, seg=6).moved(T(0.1, 0, 0) @ Ry(20)))
        self.add("copper", mm.moved(T(-1.3, -D / 2 - 0.35, 3.6)))
        self.add("trim", box(-1.65, -0.95, -D / 2 - 0.6, -D / 2, 3.52, 3.6))
        storeys(self, "front", W, D, [-1.4, 1.4], [3.9], w=0.85, h=1.5)
        storeys(self, "back", W, D, [-1.4, 1.4], [1.0, 3.9], w=0.85, h=1.4)
        sash(self, "front", W, D, 0, E + 0.4, w=0.7, h=1.0, arched=True)
        # the copper still on the side, its coil and pipe up to the roof
        x0 = W / 2 + 0.75
        self.add("copper", kit.cylinder(x0, 1.0, 0.6, 0.6, 0.0, 1.6, seg=12))
        self.add("copper", dome(x0, 1.0, 0.6, 1.6, 0.5, seg=12, rings=4))
        pipe(self, "copper", [(x0, 1.0, 2.05), (x0, 1.0, 2.6), (x0 - 0.5, 1.0, 3.2), (W / 2 + 0.15, 1.0, 3.2),
                              (W / 2 + 0.15, 1.0, E + 0.5)], r=0.08)
        for k in range(4):
            self.add("copper", kit.cylinder(x0, -0.4, 0.38, 0.38, 0.4 + k * 0.3, 0.48 + k * 0.3, seg=10))
        chimney(self, -W / 2 + 0.6, 1.2, 3.0, zr + 0.8, s=0.7)
        self.footprint = [["box", 0, 0, W, D], ["circle", x0, 1.0, 0.65], ["circle", x0, -0.4, 0.45]]
        self.door = [-1.3, -D / 2 - 0.9]


@register
class DepartmentStore(CityBuilding):
    key, label = "department_store", "Department store"

    def build(self):
        W, D, H = 22.0, 16.0, 15.0
        self.part("walls", "Front and back walls", "#e6d6b8", "ashlar")
        self.part("side_walls", "Side walls", "#a4583e", "brick")
        self.part("dressing", "Pilasters and cornices", "#f0e6d0", "ashlar")
        self.part("roof", "Roof", "#4e5874", "slate")
        self.part("dome", "Dome", "#5e9a84", "standing_seam")
        self.part("trim", "Window frames", "#3a4a3e", "smooth")
        self.part("door", "Doors", "#3a2a1a", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("awning", "Awnings", "#7a2a2a", "woven")
        self.part("awning2", "Awning stripes", "#e8dcc0", "woven")
        self.part("sign", "Name board", "#1e2e26", "boards")
        self.part("lettering", "Name", "#e0c060", "smooth")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("brass", "Gilt and flagpole", "#d8b050", "metal")
        plinth(self, W, D)
        block(self, W, D, H)
        for z in (4.2, 8.0, 11.6):
            rim(self, "dressing", W, D, z, 0.3, 0.12)
        rim(self, "dressing", W, D, H - 0.2, 0.6, 0.45)
        zm = mansard(self, W - 0.6, D - 0.6, H + 0.4, 3.0, 1.4)
        for x in (-7.5, -4.5, -1.5, 1.5, 4.5, 7.5):
            dormer(self, x, -(D - 0.6) / 2 + 0.55, H + 0.8, w=1.1, h=1.4)
        # great plate-glass windows all along the street, each under its awning, between stone pilasters
        bays = [-8.8, -5.3, 5.3, 8.8]
        for x in bays:
            g, f, _ = kit.window(2.9, 2.8, 0.7, shutters=False, cross=True)
            self.add("windows", kit.on_wall(g, "front", W, D, x))
            self.add("trim", kit.on_wall(f, "front", W, D, x))
            striped_awning(self, x - 1.6, x + 1.6, -D / 2 - 1.5, 3.4, -D / 2 - 0.05, 3.9, n=8)
        for x in (-10.8, -7.05, -3.55, 3.55, 7.05, 10.8):
            self.add("dressing", box(x - 0.3, x + 0.3, -D / 2 - 0.2, -D / 2, 0.35, H - 0.2))
        # the entrance in the middle: revolving doors under a glazed canopy, a name board over it
        for x in (-1.1, 1.1):
            d, fr = kit.door(1.6, 3.0)
            self.add("door", kit.on_wall(d, "front", W, D, x))
            self.add("trim", kit.on_wall(fr, "front", W, D, x))
        self.add("dressing", box(-3.0, 3.0, -D / 2 - 2.0, -D / 2, 3.4, 3.7))
        self.add("brass", box(-3.0, 3.0, -D / 2 - 2.05, -D / 2 - 1.95, 3.7, 3.85))
        for x in (-2.8, 2.8):
            self.add("brass", box(x - 0.05, x + 0.05, -D / 2 - 1.95, -D / 2 - 1.85, 0, 3.4))
        self.add("sign", box(-3.6, 3.6, -D / 2 - 0.25, -D / 2, 4.6, 5.6))
        self.add("lettering", box(-3.0, 3.0, -D / 2 - 0.28, -D / 2 - 0.25, 4.8, 5.4))
        xs = [-8.8, -6.4, -4.4, -2.0, 2.0, 4.4, 6.4, 8.8]
        storeys(self, "front", W, D, xs, [5.0, 8.7, 12.2], w=1.1, h=2.2, dress="dressing", frame="trim")
        storeys(self, "back", W, D, [-8.0, -4.0, 0.0, 4.0, 8.0], [1.2, 5.0, 8.7, 12.2], w=1.2, h=2.2,
                frame="trim")
        for side in ("right", "left"):
            storeys(self, side, W, D, [-5.0, -1.7, 1.7, 5.0], [1.2, 5.0, 8.7, 12.2], w=1.1, h=2.2, frame="trim")
        # the dome over the middle of the front, rising from the mansard's flat top; a flagpole on it
        cy, R = -D / 2 + 4.6, 2.6
        self.add("walls", kit.cylinder(0, cy, R, R, zm - 0.1, zm + 2.2, seg=20))
        for k in range(12):
            a = math.radians(-90 + (k - 5.5) * 30)
            g, f, _ = kit.window(0.6, 1.3, zm + 0.45, shutters=False, cross=False)
            M = T(R * math.cos(a), cy + R * math.sin(a), 0) @ Rz(math.degrees(a) + 90)
            self.add("windows", g.moved(M))
            self.add("trim", f.moved(M))
        self.add("dressing", kit.cylinder(0, cy, R + 0.2, R + 0.2, zm + 2.2, zm + 2.5, seg=20))
        self.add("dome", dome(0, cy, R, zm + 2.5, 3.2, seg=20, rings=6, onion=0.12))
        self.add("brass", kit.cylinder(0, cy, 0.06, 0.06, zm + 5.6, zm + 9.3, seg=6))
        self.add("awning", box(0.08, 1.4, cy - 0.05, cy + 0.05, zm + 8.2, zm + 9.1))
        self.footprint = [["box", 0, 0, W, D]]
        self.door = [0.0, -D / 2 - 1.2]


@register
class TeaRoom(CityBuilding):
    key, label = "tea_room", "Tea room"

    def build(self):
        W, D, H = 8.0, 7.0, 6.4
        self.part("walls", "Front and back walls", "#e8d6c0", "plaster")
        self.part("side_walls", "Side walls", "#e8d6c0", "plaster")
        self.part("roof", "Roof", "#5a6a7a", "slate")
        self.part("trim", "Trim", "#f4eee0", "smooth")
        self.part("door", "Door", "#6a3a4a", "boards")
        self.part("windows", "Windows", "#c8d8e0", "panes", glow=True)
        self.part("awning", "Awnings", "#c86a80", "woven")
        self.part("awning2", "Awning stripes", "#f4eee0", "woven")
        self.part("sign", "Fascia", "#6a3a4a", "boards")
        self.part("lettering", "Name", "#f0d070", "smooth")
        self.part("copper", "Copper urn and flue", "#b87333", "standing_seam")
        self.part("foundation", "Foundation", "#8e8a82", "stone_blocks")
        plinth(self, W, D)
        block(self, W, D, H)
        rim(self, "trim", W, D, 3.1, 0.2, 0.12)
        rim(self, "trim", W, D, H - 0.1, 0.3, 0.25)
        mansard(self, W, D, H + 0.2, 2.4, 1.0)
        for x in (-2.0, 2.0):
            dormer(self, x, -D / 2 + 0.4, H + 0.55, w=1.1, h=1.2)
        # two bow windows of small panes either side of the door, each under its striped awning
        for x in (-2.5, 2.5):
            bay(self, "front", W, D, x, 0.6, 2.7, w=1.9, p=0.55, walls="trim", cap="trim")
            striped_awning(self, x - 1.3, x + 1.3, -D / 2 - 1.3, 2.75, -D / 2 - 0.05, 3.05, n=6)
        fit_door(self, "front", W, D, 0, w=1.1, h=2.3)
        fascia(self, W, D, 3.35, w=3.0, h=0.5)
        storeys(self, "front", W, D, [-2.5, 0.0, 2.5], [3.9], w=0.9, h=1.6)
        storeys(self, "back", W, D, [-2.5, 2.5], [1.0, 3.9], w=0.9, h=1.5)
        for side in ("right", "left"):
            storeys(self, side, W, D, [0.0], [1.0, 3.9], w=0.9, h=1.5)
        # the great copper urn on the roof, its flue steaming
        self.add("copper", kit.cylinder(2.2, 1.5, 0.55, 0.65, H + 2.6, H + 3.6, seg=12))
        self.add("copper", dome(2.2, 1.5, 0.65, H + 3.6, 0.5, seg=12, rings=4))
        self.add("copper", kit.cylinder(2.2, 1.5, 0.12, 0.12, H + 4.0, H + 5.0, seg=8))
        self.add("copper", kit.cone(2.2, 1.5, 0.3, H + 5.0, 0.25, seg=8))
        self.footprint = [["box", 0, 0, W, D]]
        self.door = [0.0, -D / 2 - 0.9]


# ------------------------------------------------------------------ more of the kit

class At:
    """Any of the kit's helpers drawn somewhere else: into b's parts, everything moved by M."""

    def __init__(self, b, M):
        self.b, self.M = b, M

    def add(self, key, mesh, M=None):
        self.b.add(key, (mesh if M is None else mesh.moved(M)).moved(self.M))


def balustrade(b, part, x0, x1, y, z, h=0.9, t=0.3, gap=0.34):
    """A stone balustrade along x from x0 to x1 at y: its plinth, its rail, its balusters."""
    b.add(part, box(x0, x1, y - t / 2, y + t / 2, z, z + 0.16))
    b.add(part, box(x0 - 0.05, x1 + 0.05, y - t / 2 - 0.05, y + t / 2 + 0.05, z + h - 0.16, z + h))
    n = max(1, int((x1 - x0) / gap))
    for i in range(n):
        x = x0 + (i + 0.5) * (x1 - x0) / n
        b.add(part, kit.cylinder(x, y, 0.08, 0.06, z + 0.16, z + h - 0.16, seg=6))


def balustrade_round(b, part, W, D, z, h=0.9, y0=0.0):
    """A balustrade right round the edge of a W x D flat roof."""
    balustrade(b, part, -W / 2, W / 2, y0 - D / 2 + 0.15, z, h)
    balustrade(b, part, -W / 2, W / 2, y0 + D / 2 - 0.15, z, h)
    for x in (-W / 2 + 0.15, W / 2 - 0.15):
        balustrade(At(b, T(x, y0, 0) @ Rz(90)), part, -D / 2 + 0.3, D / 2 - 0.3, 0, z, h)


def pinnacle(b, part, x, y, z, s=0.5, h=2.0):
    """A Gothic pinnacle: a little square shaft and its spirelet."""
    b.add(part, box(x - s / 2, x + s / 2, y - s / 2, y + s / 2, z, z + h * 0.45))
    b.add(part, kit.pyramid(x - s / 2 - 0.06, x + s / 2 + 0.06, y - s / 2 - 0.06, y + s / 2 + 0.06, z + h * 0.45,
                            h * 0.55))


def spire(b, part, x, y, r, z, h, seg=8):
    """An octagonal spire."""
    b.add(part, kit.cone(x, y, r, z, h, seg=seg, phase=math.pi / seg))


def tower_clocks(b, cx, cy, w, zc, R, face="clock", hands="hands", ring="brass", hour=4):
    """A clock on each of the four faces of a w-wide square tower, its middle at (cx, cy)."""
    for side in ("front", "back", "left", "right"):
        clock_face(At(b, T(cx, cy, 0)), side, w, w, zc, R, face=face, hands=hands, ring=ring, hour=hour)


def ring_windows(b, cx, cy, r, sill, w, h, n, a0=0.0, a1=360.0, glass="windows", frame="trim", cross=False):
    """n windows round a round wall of radius r, from a0 to a1 degrees (0 faces +x, -90 the front)."""
    span = a1 - a0
    for k in range(n):
        a = a0 + span * (k + 0.5) / n if span < 359 else a0 + span * k / n
        ar = math.radians(a)
        g, f, _ = kit.window(w, h, sill, shutters=False, cross=cross)
        M = T(cx + r * math.cos(ar), cy + r * math.sin(ar), 0) @ Rz(a + 90)
        b.add(glass, g.moved(M))
        b.add(frame, f.moved(M))


def iron_truss(b, part, x0, x1, y, z0, z1, n=6, r=0.06):
    """A flat truss along x at y: its top and bottom chords, its zig-zag between."""
    lattice(b, part, [(x0, y, z0), (x1, y, z0)], r)
    lattice(b, part, [(x0, y, z1), (x1, y, z1)], r)
    pts = []
    for i in range(n + 1):
        x = x0 + (x1 - x0) * i / n
        pts.append((x, y, z0 if i % 2 == 0 else z1))
    lattice(b, part, pts, r * 0.8)


# ------------------------------------------------------------------ the grand buildings

@register
class Theatre(CityBuilding):
    key, label = "theatre", "Theatre"

    def build(self):
        W, D, H = 18.0, 24.0, 14.0
        yf = -D / 2
        self.part("walls", "Front", "#e4d4b4", "ashlar")
        self.part("side_walls", "Side walls", "#9a5a40", "brick")
        self.part("dressing", "Cornices and columns", "#f2e8d2", "ashlar")
        self.part("roof", "Roofs", "#4e5874", "slate")
        self.part("dome", "Domes", "#5e9a84", "standing_seam")
        self.part("iron", "Canopy's iron", "#2a3a34", "metal")
        self.part("canopy", "Canopy's glass", "#a8c8d0", "panes", glow=True)
        self.part("trim", "Window frames", "#3a4a3e", "smooth")
        self.part("door", "Doors", "#5a1e22", "boards")
        self.part("windows", "Windows", "#e0c080", "panes", glow=True)
        self.part("sign", "Playbills", "#efe2c0", "smooth")
        self.part("lights", "Name in lights", "#ffd870", "smooth", glow=True)
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("brass", "Gilt", "#d8b050", "metal")
        plinth(self, W, D, h=0.5)
        block(self, W, D, H, walls="walls", sides="side_walls")
        self.add("side_walls", box(-W / 2, W / 2, -D / 2 + 3.0, D / 2, 0.3, H - 0.05, skip=("bottom",)))
        rim(self, "dressing", W, D, 4.7, 0.35, 0.15)
        rim(self, "dressing", W, D, H - 0.2, 0.6, 0.45)
        parapet(self, "walls", W, D, H + 0.4, 0.9, coping="dressing")
        self.add("roof", box(-W / 2 + 0.3, W / 2 - 0.3, -D / 2 + 0.3, D / 2 - 0.3, H + 0.3, H + 0.45))
        # the fly tower over the stage at the back, under its own pitched roof
        FD, fy = 11.0, D / 2 - 6.0
        block(self, 14.0, FD, H + 7.0, walls="side_walls", sides="side_walls", z0=H, y0=fy)
        gable_roof(self, 14.0, FD, H + 7.0, 24, over=0.3, gable_over=0.2, ends="side_walls", y0=fy)
        storeys(At(self, T(0, fy, 0)), "front", 14.0, FD, [-4.0, 0.0, 4.0], [H + 3.0], w=0.8, h=1.6)
        # five arched doors along the front, a playbill either end
        for x in (-6.0, -3.0, 0.0, 3.0, 6.0):
            d, fr = kit.door(1.7, 2.9, frame=0.14, arched=True)
            self.add("door", kit.on_wall(d, "front", W, D, x).moved(T(0, 0, 0.5)))
            self.add("dressing", kit.on_wall(fr, "front", W, D, x).moved(T(0, 0, 0.5)))
            self.add("windows", box(x - 0.6, x + 0.6, yf - 0.06, yf - 0.04, 3.55, 4.15))
        for x in (-7.95, 7.95):
            self.add("trim", box(x - 0.65, x + 0.65, yf - 0.08, yf, 1.0, 3.5))
            self.add("sign", box(x - 0.55, x + 0.55, yf - 0.1, yf - 0.08, 1.1, 3.4))
        # the glass canopy over the doors on its tie rods, bulbs all along its edge
        cz, cd = 4.2, 3.2
        self.add("iron", box(-8.2, 8.2, yf - cd, yf - cd + 0.12, cz - 0.45, cz + 0.12))
        for x in (-8.2, 8.08):
            self.add("iron", box(x, x + 0.12, yf - cd, yf, cz - 0.45, cz + 0.12))
        self.add("canopy", box(-8.1, 8.1, yf - cd + 0.1, yf, cz, cz + 0.06))
        for x in (-7.5, -3.75, 0.0, 3.75, 7.5):
            lattice(self, "iron", [(x, yf - 0.05, cz + 2.0), (x, yf - cd + 0.1, cz + 0.1)], r=0.05)
            self.add("brass", box(x - 0.12, x + 0.12, yf - 0.12, yf, cz + 1.85, cz + 2.15))
        for i in range(33):
            x = -8.0 + i * 0.5
            self.add("lights", box(x - 0.06, x + 0.06, yf - cd - 0.03, yf - cd, cz - 0.3, cz - 0.18))
        # the first floor's loggia: columns between tall arched windows, an entablature over them
        for x in (-6.0, -2.0, 2.0, 6.0):
            sash(self, "front", W, D, x, 5.6, w=1.5, h=4.2, frame="trim", arched=True)
        for x in (-8.0, -4.0, 0.0, 4.0, 8.0):
            column(self, "dressing", x, yf - 0.45, 5.05, 11.4, r=0.34, seg=12)
        self.add("dressing", box(-8.6, 8.6, yf - 0.95, yf, 11.4, 12.1))
        balustrade(self, "dressing", -8.4, 8.4, yf - 0.6, 5.05, 0.8, t=0.25)
        self.add("dressing", box(-8.6, 8.6, yf - 0.95, yf, 4.85, 5.05))
        storeys(self, "front", W, D, [-6.0, -2.0, 2.0, 6.0], [12.35], w=1.0, h=0.95, frame="trim")
        # the name in lights over the cornice, a pediment over it; a blade sign out over the street
        pediment(self, "dressing", -4.6, 4.6, yf - 0.5, 1.2, H + 1.3, 2.4)
        self.add("walls", box(-4.4, 4.4, yf - 0.35, yf + 0.6, H + 0.4, H + 1.3))
        self.add("lights", box(-3.6, 3.6, yf - 0.4, yf - 0.35, H + 0.55, H + 1.15))
        self.add("brass", kit.cylinder(0, yf - 0.6, 0.18, 0.18, H + 3.7, H + 4.2, seg=8))
        self.add("sign", box(W / 2 - 1.3, W / 2 - 1.1, yf - 1.8, yf, 6.0, 12.2))
        self.add("lights", box(W / 2 - 1.35, W / 2 - 1.05, yf - 1.6, yf - 0.2, 6.3, 11.9))
        self.add("iron", box(W / 2 - 1.25, W / 2 - 1.15, yf - 1.8, yf, 12.2, 12.35))
        # a tower at either end of the front, each under an onion dome
        for s in (-1, 1):
            cx, cy = s * (W / 2 - 1.6), yf + 1.6
            self.add("walls", box(cx - 1.6, cx + 1.6, cy - 1.6, cy + 1.6, H + 0.4, H + 4.0))
            self.add("dressing", box(cx - 1.8, cx + 1.8, cy - 1.8, cy + 1.8, H + 4.0, H + 4.35))
            sash(At(self, T(cx, cy, 0)), "front", 3.2, 3.2, 0, H + 1.4, w=0.9, h=1.9, frame="trim", arched=True)
            sash(At(self, T(cx, cy, 0)), "left" if s < 0 else "right", 3.2, 3.2, 0, H + 1.4, w=0.9, h=1.9,
                 frame="trim", arched=True)
            self.add("dome", dome(cx, cy, 1.55, H + 4.35, 3.0, seg=16, rings=6, onion=0.18))
            self.add("brass", kit.cylinder(cx, cy, 0.07, 0.07, H + 7.3, H + 8.4, seg=6))
            self.add("brass", kit.cylinder(cx, cy, 0.16, 0.16, H + 8.4, H + 8.7, seg=8))
        # the sides: the stage door, windows down the long walls
        for side in ("left", "right"):
            storeys(self, side, W, D, [-8.5, -4.5, -0.5, 3.5, 7.5], [6.0, 9.8], w=0.9, h=1.8, frame="trim")
            fit_door(self, side, W, D, 8.5, w=1.2, h=2.3)
        self.footprint = [["box", 0, 0, W, D]]
        self.door = [0.0, yf - 1.5]


@register
class GrandHotel(CityBuilding):
    key, label = "grand_hotel", "Grand hotel"

    def build(self):
        W, D, H = 24.0, 14.0, 18.6
        yf = -D / 2
        self.part("walls", "Front and back walls", "#8e4a36", "brick")
        self.part("side_walls", "Side walls", "#8e4a36", "brick")
        self.part("bands", "Stone dressings", "#e0d2b6", "ashlar")
        self.part("roof", "Roof", "#4e5874", "slate")
        self.part("turret", "Turrets' roofs", "#5e9a84", "standing_seam")
        self.part("trim", "Window frames", "#efe8da", "smooth")
        self.part("door", "Doors", "#2a1e16", "boards")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("railings", "Balconies", "#26262c", "metal")
        self.part("canopy", "Canopy", "#7a1e22", "woven")
        self.part("sign", "Name board", "#1e2e26", "boards")
        self.part("lettering", "Name", "#e0c060", "smooth", glow=True)
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("chimney", "Chimneys", "#8e4a36", "brick")
        self.part("brass", "Brass", "#d0a850", "metal")
        plinth(self, W, D, h=0.4)
        block(self, W, D, 4.4, walls="bands", sides="bands", ceiling=False)
        block(self, W, D, H, z0=4.4)
        for z in (4.4, 7.8, 11.2, 14.6):
            rim(self, "bands", W, D, z, 0.24, 0.1)
        rim(self, "bands", W, D, H - 0.2, 0.55, 0.4)
        zm = mansard(self, W - 0.6, D - 0.6, H + 0.35, 3.2, 1.3)
        for x in (-8.0, -5.0, -2.0, 2.0, 5.0, 8.0):
            dormer(self, x, -(D - 0.6) / 2 + 0.5, H + 0.75, w=1.1, h=1.5)
        for x in (-6.0, 0.0, 6.0):
            dormer(At(self, Rz(180)), x, -(D - 0.6) / 2 + 0.5, H + 0.75, w=1.1, h=1.5)
        for x in (-10.0, -4.0, 4.0, 10.0):
            stack(self, x, 1.2, zm - 0.2, zm + 2.0, w=1.6, d=0.7, pots=4)
        # the front: tall arched windows to the street, four storeys of sashes over, balconies
        for x in (-8.6, -5.6, 5.6, 8.6):
            sash(self, "front", W, D, x, 1.0, w=1.6, h=2.9, dress="bands", arched=True)
        xs = [-8.6, -6.2, -3.6, -1.2, 1.2, 3.6, 6.2, 8.6]
        storeys(self, "front", W, D, xs, [5.0, 8.4, 11.8, 15.2], w=1.0, h=2.0, dress="bands")
        for x in (-7.4, -2.4, 2.4, 7.4):
            self.add("bands", box(x - 1.9, x + 1.9, yf - 0.8, yf, 4.4, 4.62))
            railing(self, "railings", x - 1.85, yf - 0.75, x + 1.85, yf - 0.75, 4.62, 0.9, gap=0.16)
            for z in (11.2,):
                self.add("bands", box(x - 1.9, x + 1.9, yf - 0.6, yf, z, z + 0.2))
                railing(self, "railings", x - 1.85, yf - 0.55, x + 1.85, yf - 0.55, z + 0.2, 0.85, gap=0.16)
        storeys(self, "back", W, D, xs, [1.2, 5.0, 8.4, 11.8, 15.2], w=1.0, h=1.9)
        for side in ("left", "right"):
            storeys(self, side, W, D, [-3.0, 0.0, 3.0], [1.2, 5.0, 8.4, 11.8, 15.2], w=1.0, h=1.9, dress="bands")
        # the entrance: revolving doors under a long red canopy on brass poles; the hotel's name over
        for x in (-1.2, 1.2):
            d, fr = kit.door(1.7, 3.1)
            self.add("door", kit.on_wall(d, "front", W, D, x).moved(T(0, 0, 0.4)))
            self.add("brass", kit.on_wall(fr, "front", W, D, x).moved(T(0, 0, 0.4)))
        self.add("bands", box(-3.0, 3.0, yf - 0.2, yf, 0.4, 4.2))
        self.add("windows", box(-2.6, 2.6, yf - 0.24, yf - 0.2, 3.65, 4.05))
        for x in (-1.2, 1.2):
            self.add("door", box(x - 0.85, x + 0.85, yf - 0.24, yf - 0.2, 0.4, 3.5))
        self.add("canopy", box(-2.6, 2.6, yf - 6.0, yf - 0.2, 3.7, 3.95))
        self.add("canopy", box(-2.65, 2.65, yf - 6.05, yf - 5.95, 3.35, 3.95))
        for x in (-2.5, 2.5):
            self.add("canopy", box(x - 0.05, x + 0.05, yf - 6.0, yf - 0.2, 3.35, 3.7))
            for y in (yf - 5.9, yf - 3.0):
                self.add("brass", kit.cylinder(x, y, 0.07, 0.07, 0.0, 3.7, seg=8))
        self.add("foundation", box(-3.0, 3.0, yf - 6.2, yf, -0.3, 0.12))
        self.add("sign", box(-4.5, 4.5, yf - 0.55, yf - 0.25, H + 0.35, H + 1.7))
        self.add("lettering", box(-4.0, 4.0, yf - 0.58, yf - 0.55, H + 0.55, H + 1.5))
        # a round turret on each front corner, corbelled out over the street, under a copper cone
        for s in (-1, 1):
            cx, cy, r = s * (W / 2 - 0.4), yf + 0.4, 1.9
            self.add("bands", kit.cylinder(cx, cy, 0.4, r, 2.8, 4.4, seg=16))
            self.add("walls", kit.cylinder(cx, cy, r, r, 4.4, H + 1.6, seg=16))
            for z in (7.8, 14.6):
                self.add("bands", kit.cylinder(cx, cy, r + 0.1, r + 0.1, z, z + 0.24, seg=16))
            self.add("bands", kit.cylinder(cx, cy, r + 0.2, r + 0.2, H + 1.3, H + 1.7, seg=16))
            c = -45 if s > 0 else -135
            for sill in (5.0, 8.4, 11.8, 15.2):
                ring_windows(self, cx, cy, r, sill, 0.8, 1.9, 3, c - 70, c + 70)
            self.add("turret", kit.cone(cx, cy, r + 0.3, H + 1.7, 5.2, seg=16))
            self.add("brass", kit.cylinder(cx, cy, 0.06, 0.06, H + 6.7, H + 7.8, seg=6))
            self.add("brass", kit.cylinder(cx, cy, 0.18, 0.12, H + 7.2, H + 7.4, seg=8))
        self.footprint = [["box", 0, 0, W, D], ["circle", -2.5, yf - 5.9, 0.2], ["circle", 2.5, yf - 5.9, 0.2],
                          ["circle", -2.5, yf - 3.0, 0.2], ["circle", 2.5, yf - 3.0, 0.2]]
        self.door = [0.0, yf - 1.2]


@register
class PostOffice(CityBuilding):
    key, label = "post_office", "Post office"

    def build(self):
        W, D, H = 13.0, 10.0, 9.4
        yf = -D / 2
        self.part("walls", "Front and back walls", "#a85a40", "brick")
        self.part("side_walls", "Side walls", "#a85a40", "brick")
        self.part("dressing", "Stone dressings", "#e2d6bc", "ashlar")
        self.part("roof", "Roof", "#4e5874", "slate")
        self.part("trim", "Window frames", "#efe8da", "smooth")
        self.part("door", "Doors", "#6a1a1a", "boards")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("sign", "Fascia", "#a82a22", "boards")
        self.part("lettering", "Name", "#f0d070", "smooth")
        self.part("clock", "Clock face", "#efe6cc", "smooth", glow=True)
        self.part("hands", "Clock's hands", "#2a2a30", "metal")
        self.part("tubes", "Pneumatic tubes", "#b87333", "metal")
        self.part("brass", "Brass", "#d0a850", "metal")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        plinth(self, W, D, h=0.6)
        block(self, W, D, 4.2, walls="dressing", sides="dressing", ceiling=False)
        block(self, W, D, H, z0=4.2)
        rim(self, "dressing", W, D, 4.2, 0.3, 0.12)
        rim(self, "dressing", W, D, H - 0.15, 0.4, 0.3)
        roof, zr = kit.hip_roof(W, D, H + 0.25, 32, over=0.35)
        self.add("roof", roof)
        # three arched doorways on the street, a long fascia over them
        for x in (-4.0, 0.0, 4.0):
            d, fr = kit.door(1.6, 2.6, frame=0.14, arched=True)
            self.add("door", kit.on_wall(d, "front", W, D, x).moved(T(0, 0, 0.6)))
            self.add("dressing", kit.on_wall(fr, "front", W, D, x).moved(T(0, 0, 0.6)))
        self.add("windows", box(-0.6, 0.6, yf - 0.07, yf - 0.05, 3.3, 3.85))
        front_steps(self, 0.0, yf, 9.6, 3, rise=0.2)
        fascia(self, W, D, 4.55, h=0.6, w=8.0)
        for x in (-6.0, -2.0, 2.0, 6.0):
            sash(self, "front", W, D, x, 5.4, w=1.0, h=2.1, dress="dressing")
        for side in ("left", "right"):
            storeys(self, side, W, D, [-2.5, 2.5], [1.6, 5.4], w=1.0, h=2.0, dress="dressing")
        storeys(self, "back", W, D, [-4.5, -1.5, 1.5, 4.5], [1.6, 5.4], w=1.0, h=2.0)
        # the clock in a gable over the middle of the front
        self.add("walls", kit.extrude([(-2.6, H + 0.2), (2.6, H + 0.2), (0.0, H + 2.9)], (1, 0, 0), (0, 0, 1),
                                      (0, yf + 0.2, 0), -2.2, 0))
        groof, _ = kit.gable_roof(2.5, 5.4, H + 0.2, 46, over=0.12, gable_over=0.05)
        self.add("roof", groof.moved(T(0, yf + 1.3, 0.02) @ Rz(90)))
        self.add("dressing", kit.extrude([(-2.9, H + 0.1), (2.9, H + 0.1), (0.0, H + 3.25)], (1, 0, 0), (0, 0, 1),
                                         (0, yf + 0.05, 0), -0.15, 0))
        self.add("walls", box(-2.6, 2.6, yf - 0.05, yf + 0.25, H - 0.2, H + 0.3))
        clock_face(At(self, T(0, 0.05, 0)), "front", W, D, H + 1.2, R=0.85)
        self.add("brass", kit.cylinder(0, yf - 0.15, 0.08, 0.08, H + 3.25, H + 4.2, seg=6))
        # the pneumatic tubes: up the right wall to a brass junction on the roof, out to the next street
        x0 = W / 2 + 0.25
        for k, y in enumerate((-2.6, -1.9, -1.2)):
            pipe(self, "tubes", [(x0, y, 0.6), (x0, y, H + 0.6 + k * 0.25), (W / 2 - 1.6, y, H + 0.6 + k * 0.25),
                                 (W / 2 - 1.6, y, zr - 1.4)], r=0.13)
            self.add("brass", box(x0 - 0.2, x0 + 0.2, y - 0.2, y + 0.2, 2.4, 2.6))
            self.add("brass", box(x0 - 0.2, x0 + 0.2, y - 0.2, y + 0.2, 6.0, 6.2))
        self.add("brass", kit.cylinder(W / 2 - 1.6, -1.9, 0.9, 0.9, zr - 1.6, zr - 0.6, seg=12))
        self.add("brass", dome(W / 2 - 1.6, -1.9, 0.9, zr - 0.6, 0.6, seg=12, rings=3))
        gauge(self, "brass", "clock", W / 2 - 1.6, -2.85, zr - 1.1, r=0.22)
        pipe(self, "tubes", [(W / 2 - 1.6, -1.0, zr - 1.1), (W / 2 - 1.6, 2.2, zr - 1.1),
                             (W / 2 - 1.6, 2.2, H + 0.2)], r=0.13)
        self.add("foundation", box(x0 - 0.35, x0 + 0.35, -3.0, -0.8, -0.3, 0.6))
        self.footprint = [["box", 0, 0, W + 0.8, D]]
        self.door = [0.0, yf - 1.3]


@register
class PrintingWorks(CityBuilding):
    key, label = "printing_works", "Printing works"
    anim_frames, anim_degrees, anim_speed = 8, 45.0, 40.0

    def build(self):
        W, D, H = 15.0, 12.0, 9.0
        yf = -D / 2
        self.part("walls", "Front and back walls", "#7e4232", "brick")
        self.part("side_walls", "Side walls", "#7e4232", "brick")
        self.part("bands", "Brick dressings", "#c88a5a", "brick")
        self.part("roof", "Roof", "#3e4458", "slate")
        self.part("lantern", "Roof lantern", "#a8c8d0", "panes", glow=True)
        self.part("trim", "Window frames", "#2e3a40", "smooth")
        self.part("door", "Loading doors", "#3a4a3a", "boards")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("chimney", "Boiler chimney", "#6e3a2c", "brick")
        self.part("iron", "Ironwork", "#2a2a30", "riveted")
        self.part("flywheel", "Flywheel", "#3a3a40", "metal")
        self.part("sign", "Name board", "#1e2e26", "boards")
        self.part("lettering", "Name", "#e8dcc0", "smooth")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("brass", "Brass", "#c8a050", "metal")
        plinth(self, W, D, h=0.3)
        block(self, W, D, H)
        for z in (4.4, H - 0.2):
            rim(self, "bands", W, D, z, 0.3, 0.08)
        zr = gable_roof(self, W, D, H + 0.1, 28, over=0.4, gable_over=0.3, ends="side_walls")
        # a glazed lantern along the ridge, to light the presses
        self.add("lantern", box(-5.5, 5.5, -0.9, 0.9, zr - 0.3, zr + 0.9))
        self.add("roof", kit.gable_roof(11.4, 2.2, zr + 0.9, 25, over=0.2, gable_over=0.2)[0])
        for x in np.linspace(-5.5, 5.5, 12):
            self.add("trim", box(x - 0.05, x + 0.05, -0.95, 0.95, zr - 0.3, zr + 0.9))
        # tall arched windows between brick piers, a loading door and its crane
        for x in (-5.5, -2.75, 2.75, 5.5):
            sash(self, "front", W, D, x, 1.2, w=1.6, h=2.6, frame="trim", dress="bands", arched=True)
            sash(self, "front", W, D, x, 5.2, w=1.6, h=2.6, frame="trim", dress="bands", arched=True)
        for x in (-7.0, -4.1, -1.4, 1.4, 4.1, 7.0):
            self.add("bands", box(x - 0.3, x + 0.3, yf - 0.15, yf, 0.3, H - 0.2))
        d, fr = kit.door(2.2, 2.9, arched=True)
        self.add("door", kit.on_wall(d, "front", W, D, 0).moved(T(0, 0, 0.3)))
        self.add("bands", kit.on_wall(fr, "front", W, D, 0).moved(T(0, 0, 0.3)))
        d, fr = kit.door(2.0, 2.4)
        self.add("door", kit.on_wall(d, "front", W, D, 0).moved(T(0, 0, 4.8)))
        self.add("bands", kit.on_wall(fr, "front", W, D, 0).moved(T(0, 0, 4.8)))
        self.add("iron", box(-0.12, 0.12, yf - 2.0, yf, H - 1.0, H - 0.7))
        self.add("iron", kit.cylinder(0, yf - 1.85, 0.2, 0.2, H - 1.25, H - 1.0, seg=8))
        self.add("brass", box(-0.015, 0.015, yf - 1.87, yf - 1.83, 5.4, H - 1.25))
        self.add("brass", box(-0.12, 0.12, yf - 1.95, yf - 1.75, 5.25, 5.4))
        self.add("sign", box(-6.0, 6.0, yf - 0.35, yf - 0.15, H - 0.1, H + 0.75))
        self.add("lettering", box(-5.4, 5.4, yf - 0.38, yf - 0.35, H + 0.05, H + 0.6))
        storeys(self, "back", W, D, [-5.5, -2.75, 2.75, 5.5], [1.2, 5.2], w=1.5, h=2.4, frame="trim", arched=True)
        storeys(self, "left", W, D, [-2.5, 2.5], [1.2, 5.2], w=1.5, h=2.4, frame="trim", arched=True)
        # the engine on the right: its boiler house, its tall chimney, its great flywheel turning
        bx = W / 2
        self.add("walls", box(bx, bx + 3.2, -1.0, D / 2, 0.0, 4.4))
        self.add("roof", kit.gable_roof(D / 2 + 1.0, 3.6, 4.4, 20, over=0.2, gable_over=0.2)[0].moved(
            T(bx + 1.6, (D / 2 - 1.0) / 2, 0) @ Rz(90)))
        self.add("chimney", kit.cylinder(bx + 1.6, D / 2 - 1.4, 0.9, 0.6, 0.0, H + 8.0, seg=12))
        self.add("chimney", kit.cylinder(bx + 1.6, D / 2 - 1.4, 0.78, 0.78, H + 8.0, H + 8.6, seg=12))
        for z in (H, H + 4.0):
            self.add("iron", kit.cylinder(bx + 1.6, D / 2 - 1.4, 0.82 - (z - H) * 0.03, 0.82 - (z - H) * 0.03, z,
                                          z + 0.2, seg=12))
        hub = np.array([bx + 0.45, -3.2, 2.4])
        wheel = Mesh()
        wheel.add(kit.cylinder(0, 0, 2.0, 2.0, -0.18, 0.18, seg=20, top=False, bottom=False))
        wheel.add(kit.cylinder(0, 0, 1.78, 1.78, -0.18, 0.18, seg=20, top=False, bottom=False))
        for i in range(6):
            wheel.add(box(-0.08, 1.9, -0.06, 0.06, -0.08, 0.08).moved(Rz(60 * i)))
        wheel.add(kit.cylinder(0, 0, 0.3, 0.3, -0.25, 0.25, seg=10))
        self.add_anim("flywheel", wheel, T(*hub) @ Ry(90))
        self.anim_pivot = (hub, "x")
        self.add("iron", box(bx, bx + 0.3, -3.5, -2.9, 0.0, 2.4))
        self.add("foundation", box(bx + 0.1, bx + 0.9, -3.8, -2.6, -0.3, 0.3))
        pipe(self, "brass", [(bx + 0.2, -1.0, 3.6), (bx + 0.2, -2.6, 3.6), (bx + 0.2, -2.6, 2.6)], r=0.1)
        gauge(self, "brass", "windows", bx + 0.8, -1.05, 3.0, r=0.2)
        self.footprint = [["box", 0, 0, W, D], ["box", bx + 1.6, D / 4 - 0.5, 3.2, D / 2 + 1.0],
                          ["box", bx + 0.5, -3.2, 1.0, 1.4]]
        self.door = [0.0, yf - 1.0]


@register
class GreatClockTower(CityBuilding):
    key, label = "great_clock_tower", "Great clock tower"
    interior = False

    def build(self):
        w, H = 8.0, 34.0
        self.part("walls", "Tower", "#c8b48a", "ashlar")
        self.part("dressing", "Buttresses and tracery", "#b09a74", "ashlar")
        self.part("roof", "Spire", "#3e4a5a", "slate")
        self.part("gilt", "Gilding", "#d8b050", "metal")
        self.part("clock", "Clock faces", "#f4ecd2", "smooth", glow=True)
        self.part("hands", "Hands", "#1e1e24", "metal")
        self.part("windows", "Belfry louvres", "#3a3a44", "boards")
        self.part("glass", "Windows", "#e8c890", "panes", glow=True)
        self.part("trim", "Window frames", "#8a7a5a", "smooth")
        self.part("door", "Door", "#3a2a1a", "boards")
        self.part("foundation", "Plinth", "#8e8a82", "stone_blocks")
        self.part("brass", "Bells and works", "#b88a3a", "metal")
        h = w / 2
        self.add("foundation", box(-h - 0.6, h + 0.6, -h - 0.6, h + 0.6, -0.6, 1.2))
        self.add("walls", box(-h, h, -h, h, 1.2, H))
        # the shaft's buttress lines at each corner, its string courses, tall lancets up each face
        for sx in (-1, 1):
            for sy in (-1, 1):
                self.add("dressing", box(sx * h - 0.35, sx * h + 0.35, sy * h - 0.35, sy * h + 0.35, 1.2, H + 0.3))
        for z in (8.0, 16.0, 24.0):
            self.add("dressing", box(-h - 0.15, h + 0.15, -h - 0.15, h + 0.15, z, z + 0.3))
        for side in ("front", "back", "left", "right"):
            for z in (9.0, 17.0):
                for x in (-1.6, 0.0, 1.6):
                    sash(self, side, w, w, x, z, w=0.7, h=5.0, glass="glass", frame="trim", pointed=True)
        d, fr = kit.door(1.8, 3.0, frame=0.2, arched=True)
        self.add("door", kit.on_wall(d, "front", w, w, 0).moved(T(0, 0, 1.2)))
        self.add("dressing", kit.on_wall(fr, "front", w, w, 0).moved(T(0, 0, 1.2)))
        front_steps(self, 0.0, -h - 0.6, 3.0, 4, rise=0.25, part="foundation")
        # the clock stage: it overhangs, a great clock on each face, gilded
        c0, c1 = H, H + 7.0
        self.add("walls", box(-h - 0.5, h + 0.5, -h - 0.5, h + 0.5, c0, c1))
        self.add("dressing", box(-h - 0.7, h + 0.7, -h - 0.7, h + 0.7, c0 - 0.4, c0))
        self.add("dressing", box(-h - 0.8, h + 0.8, -h - 0.8, h + 0.8, c1, c1 + 0.45))
        tower_clocks(self, 0, 0, w + 1.0, c0 + 3.4, 2.7, ring="gilt", hour=10)
        for sx in (-1, 1):
            for sy in (-1, 1):
                pinnacle(self, "dressing", sx * (h + 0.4), sy * (h + 0.4), c1 + 0.45, s=0.7, h=2.6)
        # the belfry: pointed louvred openings, the bells hung in them
        b0, b1 = c1 + 0.45, c1 + 6.0
        self.add("walls", box(-h + 0.2, h - 0.2, -h + 0.2, h - 0.2, b0, b1))
        for side in ("front", "back", "left", "right"):
            for x in (-1.2, 1.2):
                pts = pointed_pts(1.6, b0 + 0.8, 4.0)
                opening(At(self, T(0, 0, 0)), side, w - 0.4, w - 0.4, x, pts, glass="windows", frame="dressing",
                        f=0.14)
        self.add("brass", kit.cylinder(0, 0, 1.0, 0.5, b0 + 2.4, b0 + 3.8, seg=12))
        self.add("dressing", box(-h - 0.1, h + 0.1, -h - 0.1, h + 0.1, b1, b1 + 0.4))
        for sx in (-1, 1):
            for sy in (-1, 1):
                pinnacle(self, "dressing", sx * (h - 0.2), sy * (h - 0.2), b1 + 0.4, s=0.6, h=3.0)
        # the spire, its lucarnes, a gilt orb and vane
        spire(self, "roof", 0, 0, h - 0.4, b1 + 0.4, 14.0, seg=8)
        for side in ("front", "back", "left", "right"):
            lm = Mesh()
            lm.add(box(-0.5, 0.5, -0.1, 0.9, b1 + 1.8, b1 + 3.2))
            lm.add(kit.extrude([(-0.65, b1 + 3.2), (0.65, b1 + 3.2), (0.0, b1 + 4.3)], (1, 0, 0), (0, 0, 1),
                               (0, -0.15, 0), -1.2, 0))
            self.add("dressing", kit.on_wall(lm, side, w - 1.6, w - 1.6, 0))
            self.add("windows", kit.on_wall(box(-0.3, 0.3, -0.13, -0.1, b1 + 1.9, b1 + 3.0), side, w - 1.6,
                                            w - 1.6, 0))
        top = b1 + 14.4
        self.add("gilt", kit.cylinder(0, 0, 0.3, 0.3, top - 0.6, top, seg=8))
        self.add("gilt", dome(0, 0, 0.35, top, 0.35, seg=8, rings=3))
        self.add("gilt", kit.cylinder(0, 0, 0.05, 0.05, top + 0.3, top + 2.0, seg=6))
        self.add("gilt", box(-0.6, 0.6, -0.03, 0.03, top + 1.6, top + 1.7))
        self.footprint = [["box", 0, 0, w + 1.2, w + 1.2]]
        self.door = [0.0, -h - 2.0]


def rose(b, side, W, D, along, zc, r, glass="windows", frame="trim", spokes=8):
    """A round rose window: its glass, a frame round it, tracery spokes and a hub."""
    pts = [(r * math.cos(2 * math.pi * i / 20), zc + r * math.sin(2 * math.pi * i / 20)) for i in range(20)]
    opening(b, side, W, D, along, pts, glass, frame, f=0.16)
    m = Mesh()
    for k in range(spokes // 2):
        m.add(box(-0.05, 0.05, -0.08, 0, zc - r, zc + r).moved(T(0, 0, zc) @ Ry(180.0 * k / (spokes // 2))
                                                                @ T(0, 0, -zc)))
    m.add(kit.cylinder(0, 0, r * 0.28, r * 0.28, 0, 0.09, seg=12).moved(T(0, 0, zc) @ Rx(90)))
    b.add(frame, kit.on_wall(m, side, W, D, along))


def buttress(b, part, side, W, D, along, z1, w=0.5, p=0.7):
    """A buttress against a wall, w wide, p proud, up to z1, its top weathered back to the wall."""
    m = Mesh()
    m.add(box(-w / 2, w / 2, -p, 0, 0, z1 - p))
    m.add(kit.extrude([(-p, z1 - p), (0, z1 - p), (0, z1)], (0, 1, 0), (0, 0, 1), (0, 0, 0), -w / 2, w / 2))
    b.add(part, kit.on_wall(m, side, W, D, along))


def bars(b, part, side, W, D, along, sill, w, h, n=5):
    """Iron bars across a window."""
    m = Mesh()
    for i in range(n):
        x = -w / 2 + (i + 0.5) * w / n
        m.add(box(x - 0.025, x + 0.025, -0.12, -0.08, sill, sill + h))
    m.add(box(-w / 2, w / 2, -0.12, -0.08, sill + h * 0.5 - 0.03, sill + h * 0.5 + 0.03))
    b.add(part, kit.on_wall(m, side, W, D, along))


# ------------------------------------------------------------------ church and state

@register
class Cathedral(CityBuilding):
    key, label = "cathedral", "Domed cathedral"
    interior = False

    def build(self):
        self.part("walls", "Walls", "#ddd2bc", "ashlar")
        self.part("side_walls", "Side walls", "#d2c6ae", "ashlar")
        self.part("columns", "Columns", "#ece2cc", "smooth")
        self.part("dressing", "Cornices and pediments", "#c8bca2", "ashlar")
        self.part("roof", "Roofs", "#5a6270", "slate")
        self.part("dome", "Dome", "#6e7884", "standing_seam")
        self.part("gilt", "Gilding", "#d8b050", "metal")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("trim", "Window frames", "#8a8270", "smooth")
        self.part("door", "Doors", "#4a2e1a", "boards")
        self.part("foundation", "Steps and plinth", "#9a948a", "stone_blocks")
        H = 14.0
        nave = At(self, T(0, 2.5, 0))
        trans = At(self, T(0, 4.0, 0))
        nar = At(self, T(0, -15.5, 0))
        for at, w, d in ((nave, 16, 31), (trans, 30, 12), (nar, 26, 5)):
            at.add("foundation", box(-w / 2 - 0.2, w / 2 + 0.2, -d / 2 - 0.2, d / 2 + 0.2, -0.6, 1.0))
            block(at, w, d, H)
            rim(at, "dressing", w, d, 7.2, 0.3, 0.12)
            rim(at, "dressing", w, d, H - 0.3, 0.6, 0.4)
        gable_roof_y(nave, 16, 31, H + 0.3, 30, over=0.2, gable_over=0.1, ends="side_walls")
        gable_roof(trans, 30, 12, H + 0.3, 30, over=0.2, gable_over=0.1, ends="side_walls")
        nar.add("roof", box(-12.7, 12.7, -2.2, 2.2, H + 0.2, H + 0.35))
        balustrade(nar, "dressing", -13.0, 13.0, -2.35, H + 0.3, 1.0)
        # the apse at the east end, half-domed
        self.add("walls", kit.cylinder(0, 18.0, 6.0, 6.0, 1.0, H - 1.0, seg=24))
        self.add("foundation", kit.cylinder(0, 18.0, 6.2, 6.2, -0.6, 1.0, seg=24))
        self.add("dressing", kit.cylinder(0, 18.0, 6.3, 6.3, H - 1.0, H - 0.6, seg=24))
        self.add("roof", dome(0, 18.0, 6.1, H - 0.6, 3.6, seg=24, rings=5))
        ring_windows(self, 0, 18.0, 6.0, 3.0, 1.2, 4.6, 4, -30, 210)
        # the windows down the nave and in the transepts' ends
        for side, sgn in (("right", 1), ("left", -1)):
            for y in (-10.0, -6.0, 13.5):
                sash(self, side, 16, 31, sgn * (y - 2.5), 2.6, w=1.6, h=4.0, dress="dressing", arched=True)
                sash(self, side, 16, 31, sgn * (y - 2.5), 8.6, w=1.4, h=3.2, dress="dressing", arched=True)
            sash(trans, side, 30, 12, 0, 2.6, w=2.6, h=6.6, dress="dressing", arched=True)
            rose(trans, side, 30, 12, 0, 11.4, 1.3)
            for a in (-3.8, 3.8):
                sash(trans, side, 30, 12, a, 2.6, w=1.4, h=4.0, dress="dressing", arched=True)
        for side in ("front", "back"):
            for x in (-11.5, 11.5):
                sash(trans, side, 30, 12, x, 2.6, w=1.4, h=4.0, dress="dressing", arched=True)
                sash(trans, side, 30, 12, x, 8.6, w=1.3, h=3.0, dress="dressing", arched=True)
        # the west front: a portico of two storeys of columns, a pediment over; great doors
        yf = -18.0
        self.add("foundation", box(-6.4, 6.4, yf - 2.6, yf, -0.3, 1.0))
        self.step(-6.4, 6.4, yf - 2.6, yf, 1.0)
        front_steps(self, 0.0, yf - 2.6, 12.8, 4, rise=0.25)
        for x in (-5.0, -3.0, -1.0, 1.0, 3.0, 5.0):
            column(self, "columns", x, yf - 1.9, 1.0, 7.5, r=0.42, seg=12)
        self.add("dressing", box(-5.8, 5.8, yf - 2.5, yf, 7.5, 8.3))
        for x in (-3.0, -1.0, 1.0, 3.0):
            column(self, "columns", x, yf - 1.4, 8.3, 13.5, r=0.36, seg=12)
        self.add("dressing", box(-3.8, 3.8, yf - 1.9, yf, 13.5, 14.3))
        pediment(self, "dressing", -4.2, 4.2, yf - 2.0, 2.2, 14.3, 2.8)
        self.add("roof", box(-4.0, 4.0, yf - 1.8, yf + 0.3, 14.3, 14.45))
        self.add("gilt", kit.cylinder(0, yf - 1.6, 0.2, 0.2, 17.1, 17.5, seg=8))
        for x, w, h in ((0.0, 2.6, 4.4), (-3.4, 1.4, 3.0), (3.4, 1.4, 3.0)):
            d, fr = kit.door(w, h, frame=0.16, arched=True)
            nar.add("door", kit.on_wall(d, "front", 26, 5, x).moved(T(0, 0, 1.0)))
            nar.add("dressing", kit.on_wall(fr, "front", 26, 5, x).moved(T(0, 0, 1.0)))
        for x in (-8.6, 8.6):
            sash(nar, "front", 26, 5, x, 2.6, w=1.4, h=3.6, dress="dressing", arched=True)
            sash(nar, "front", 26, 5, x, 8.6, w=1.3, h=3.0, dress="dressing", arched=True)
        # the two west towers, each with a ring of columns and a cupola
        for s in (-1, 1):
            tx, ty = s * 10.4, -15.5
            self.add("walls", box(tx - 2.4, tx + 2.4, ty - 2.4, ty + 2.4, H, H + 7.0))
            self.add("dressing", box(tx - 2.6, tx + 2.6, ty - 2.6, ty + 2.6, H + 7.0, H + 7.5))
            for side in ("front", "back", "left", "right"):
                sash(At(self, T(tx, ty, 0)), side, 4.8, 4.8, 0, H + 1.6, w=1.2, h=3.4, dress="dressing",
                     arched=True)
            self.add("walls", kit.cylinder(tx, ty, 1.6, 1.6, H + 7.5, H + 11.5, seg=12))
            for k in range(8):
                a = 2 * math.pi * k / 8
                column(self, "columns", tx + 2.05 * math.cos(a), ty + 2.05 * math.sin(a), H + 7.5, H + 11.5,
                       r=0.2, seg=8)
            self.add("dressing", kit.cylinder(tx, ty, 2.45, 2.45, H + 11.5, H + 12.0, seg=16))
            self.add("dome", dome(tx, ty, 2.2, H + 12.0, 2.8, seg=16, rings=5, onion=0.1))
            self.add("gilt", kit.cylinder(tx, ty, 0.25, 0.1, H + 14.6, H + 15.6, seg=8))
            self.add("gilt", dome(tx, ty, 0.3, H + 15.6, 0.4, seg=8, rings=3))
        # the great dome over the crossing: its drum ringed with columns, its lantern, a gilt ball and cross
        cx, cy = 0.0, 4.0
        self.add("walls", kit.cylinder(cx, cy, 6.0, 6.0, H, 24.0, seg=28))
        self.add("dressing", kit.cylinder(cx, cy, 7.5, 7.5, 18.4, 19.0, seg=28))
        for k in range(20):
            a = 2 * math.pi * (k + 0.5) / 20
            column(self, "columns", cx + 6.9 * math.cos(a), cy + 6.9 * math.sin(a), 19.0, 23.6, r=0.3, seg=8)
        ring_windows(self, cx, cy, 6.0, 19.8, 0.9, 2.6, 10, 0, 360)
        self.add("dressing", kit.cylinder(cx, cy, 7.5, 7.5, 23.6, 24.3, seg=28))
        balustrade_ring = Mesh()
        for k in range(40):
            a = 2 * math.pi * k / 40
            balustrade_ring.add(kit.cylinder(cx + 7.25 * math.cos(a), cy + 7.25 * math.sin(a), 0.07, 0.07, 24.3,
                                             24.9, seg=5))
        self.add("dressing", balustrade_ring)
        self.add("dressing", kit.cylinder(cx, cy, 7.4, 7.4, 24.9, 25.1, seg=28, top=False, bottom=False))
        self.add("walls", kit.cylinder(cx, cy, 6.1, 6.1, 24.3, 26.2, seg=28))
        ring_windows(self, cx, cy, 6.1, 24.7, 0.8, 1.0, 14, 0, 360)
        self.add("dome", dome(cx, cy, 6.3, 26.2, 7.6, seg=28, rings=8))
        for k in range(16):
            a = 2 * math.pi * k / 16
            pts = [(cx + 6.35 * math.cos(t) * math.cos(a), cy + 6.35 * math.cos(t) * math.sin(a),
                    26.2 + 7.65 * math.sin(t)) for t in np.linspace(0.0, math.pi / 2 * 0.86, 6)]
            lattice(self, "dressing", pts, r=0.1)
        self.add("walls", kit.cylinder(cx, cy, 1.3, 1.3, 33.4, 36.6, seg=12))
        for k in range(8):
            a = 2 * math.pi * k / 8
            column(self, "columns", cx + 1.6 * math.cos(a), cy + 1.6 * math.sin(a), 33.4, 36.6, r=0.14, seg=6)
        self.add("dressing", kit.cylinder(cx, cy, 1.85, 1.85, 36.6, 37.0, seg=12))
        self.add("dome", dome(cx, cy, 1.6, 37.0, 1.4, seg=12, rings=4))
        self.add("gilt", kit.cylinder(cx, cy, 0.12, 0.12, 38.3, 39.0, seg=6))
        self.add("gilt", dome(cx, cy, 0.42, 38.9, 0.5, seg=10, rings=3))
        self.add("gilt", dome(cx, cy, 0.42, 38.9, -0.42, seg=10, rings=3))
        self.add("gilt", box(-0.07, 0.07, cy - 0.07, cy + 0.07, 39.3, 40.8))
        self.add("gilt", box(-0.45, 0.45, cy - 0.07, cy + 0.07, 40.1, 40.25))
        self.footprint = [["box", 0, 2.5, 16, 31], ["box", 0, 4.0, 30, 12], ["box", 0, -15.5, 26, 5],
                          ["circle", 0, 18.0, 6.2]]
        self.footprint += [["circle", x, yf - 1.9, 0.6] for x in (-5.0, -3.0, -1.0, 1.0, 3.0, 5.0)]
        self.door = [0.0, yf - 4.2]


@register
class Chapel(CityBuilding):
    key, label = "chapel", "Gothic chapel"
    interior = False

    def build(self):
        W, D, E = 8.0, 15.0, 6.5
        self.part("walls", "Walls", "#9a9488", "stone_blocks")
        self.part("side_walls", "Side walls", "#9a9488", "stone_blocks")
        self.part("dressing", "Dressed stone", "#c8bea8", "ashlar")
        self.part("roof", "Roof", "#3e4658", "slate")
        self.part("spire", "Spire", "#4a5466", "slate")
        self.part("windows", "Stained glass", "#a080d0", "panes", glow=True)
        self.part("trim", "Tracery", "#6a6458", "smooth")
        self.part("door", "Door", "#4a2a1a", "boards")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("gilt", "Cross", "#d8b050", "metal")
        plinth(self, W, D, h=0.4)
        block(self, W, D, E)
        zr = gable_roof_y(self, W, D, E + 0.1, 56, over=0.4, gable_over=0.3, ends="walls")
        # the west door under a pointed arch, a rose window over it
        d, fr = kit.door(1.7, 2.6, frame=0.18, arched=True)
        self.add("door", kit.on_wall(d, "front", W, D, 0).moved(T(0, 0, 0.4)))
        self.add("dressing", kit.on_wall(fr, "front", W, D, 0).moved(T(0, 0, 0.4)))
        front_steps(self, 0.0, -D / 2, 2.4, 2, rise=0.2)
        rose(self, "front", W, D, 0, E + 1.8, 1.4, glass="windows", frame="dressing")
        for side in ("left", "right"):
            for a in (-5.25, -1.75, 1.75, 5.25):
                sash(self, side, W, D, a, 1.6, w=1.1, h=3.8, frame="dressing", pointed=True)
            for a in (-7.0, -3.5, 0.0, 3.5, 7.0):
                buttress(self, "dressing", side, W, D, a, E - 0.2)
        for x in (-W / 2 + 0.3, W / 2 - 0.3):
            buttress(self, "dressing", "front", W, D, x, E + 0.5)
        sash(self, "back", W, D, 0, 1.8, w=2.2, h=5.0, frame="dressing", pointed=True)
        self.add("gilt", box(-0.07, 0.07, -D / 2 - 0.4, -D / 2 - 0.26, zr - 0.2, zr + 1.3))
        self.add("gilt", box(-0.45, 0.45, -D / 2 - 0.4, -D / 2 - 0.26, zr + 0.65, zr + 0.8))
        # the tower at the front corner and its spire, pinnacles round its foot
        tx, ty, tw = W / 2 + 1.5, -D / 2 + 1.5, 3.2
        at = At(self, T(tx, ty, 0))
        at.add("foundation", box(-tw / 2 - 0.1, tw / 2 + 0.1, -tw / 2 - 0.1, tw / 2 + 0.1, -0.6, 0.4))
        at.add("walls", box(-tw / 2, tw / 2, -tw / 2, tw / 2, 0.4, 13.0))
        for z in (5.0, 9.0):
            rim(at, "dressing", tw, tw, z, 0.25, 0.1)
        rim(at, "dressing", tw, tw, 13.0, 0.4, 0.2)
        for side in ("front", "back", "left", "right"):
            opening(at, side, tw, tw, 0, pointed_pts(1.1, 9.6, 2.8), glass="trim", frame="dressing", f=0.12)
            sash(at, side, tw, tw, 0, 5.8, w=0.5, h=2.0, frame="dressing", pointed=True)
        for sx in (-1, 1):
            for sy in (-1, 1):
                pinnacle(at, "dressing", sx * (tw / 2 - 0.2), sy * (tw / 2 - 0.2), 13.4, s=0.45, h=2.2)
        spire(at, "spire", 0, 0, tw / 2 - 0.25, 13.4, 9.5)
        at.add("gilt", box(-0.06, 0.06, -0.06, 0.06, 22.6, 24.0))
        at.add("gilt", box(-0.4, 0.4, -0.06, 0.06, 23.4, 23.52))
        self.footprint = [["box", 0, 0, W, D], ["box", tx, ty, tw + 0.2, tw + 0.2]]
        self.door = [0.0, -D / 2 - 1.2]


@register
class Guildhall(CityBuilding):
    key, label = "guildhall", "Guildhall"
    interior = False

    def build(self):
        W, D, E = 22.0, 12.0, 9.0
        yf = -D / 2
        self.part("walls", "Walls", "#a49a88", "stone_blocks")
        self.part("side_walls", "Side walls", "#a49a88", "stone_blocks")
        self.part("dressing", "Dressed stone", "#cabea4", "ashlar")
        self.part("roof", "Roof", "#5a4a44", "clay_tiles")
        self.part("battlements", "Battlements", "#b4aa96", "stone_blocks")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("trim", "Tracery", "#6a6458", "smooth")
        self.part("door", "Door", "#4a2a1a", "boards")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("banners", "Banners", "#8a2a2a", "woven")
        self.part("gilt", "Gilding", "#d8b050", "metal")
        self.part("clock", "Clock face", "#1e2a4a", "smooth")
        self.part("hands", "Clock's hands and numerals", "#e0c060", "metal")
        self.part("lantern", "Louvre", "#6a4a2e", "boards")
        plinth(self, W, D, h=0.5)
        block(self, W, D, E)
        zr = gable_roof(self, W, D, E + 0.1, 48, over=0.4, gable_over=0.3, ends="side_walls")
        for x in (-W / 2 + 0.3, W / 2 - 0.3):
            for sy in (-1, 1):
                pinnacle(self, "dressing", x, sy * (D / 2 - 0.3), E + 0.1, s=0.6, h=2.4)
        # the great hall's tall traceried windows between buttresses
        for side in ("front", "back"):
            for x in (-8.5, -5.5, 5.5, 8.5):
                sash(self, side, W, D, x, 2.0, w=1.5, h=5.4, frame="trim", dress=None, pointed=True)
            for x in (-10.0, -7.0, -4.0, 4.0, 7.0, 10.0):
                buttress(self, "dressing", side, W, D, x, E - 0.3, p=0.8)
        for side in ("left", "right"):
            sash(self, side, W, D, 0, 2.0, w=3.0, h=6.0, frame="trim", pointed=True)
            rose(self, side, W, D, 0, E + 2.6, 1.0)
        # the louvred lantern on the ridge, its little spire and vane
        self.add("lantern", box(-0.9, 0.9, -0.9, 0.9, zr - 0.5, zr + 1.6))
        self.add("roof", kit.cone(0, 0, 1.4, zr + 1.6, 2.6, seg=8, phase=math.pi / 8))
        self.add("gilt", box(-0.04, 0.04, -0.04, 0.04, zr + 4.2, zr + 5.0))
        self.add("gilt", box(-0.04, 0.6, -0.03, 0.03, zr + 4.75, zr + 5.0))
        # the porch tower in the middle of the front: battlemented, a clock, banners hung either side
        tw, td, TH = 6.0, 4.0, 19.0
        ty = yf - td / 2 + 1.0
        at = At(self, T(0, ty, 0))
        at.add("walls", box(-tw / 2, tw / 2, -td / 2, td / 2, 0.5, TH))
        at.add("foundation", box(-tw / 2 - 0.1, tw / 2 + 0.1, -td / 2 - 0.1, td / 2, -0.6, 0.5))
        for z in (6.0, 12.5):
            at.add("dressing", box(-tw / 2 - 0.1, tw / 2 + 0.1, -td / 2 - 0.1, td / 2, z, z + 0.3))
        at.add("dressing", box(-tw / 2 - 0.3, tw / 2 + 0.3, -td / 2 - 0.3, td / 2 + 0.3, TH, TH + 0.3))
        at.add("battlements", kit.straight_battlements(-tw / 2 - 0.3, tw / 2 + 0.3, -td / 2 - 0.3, TH + 0.3))
        at.add("battlements", kit.straight_battlements(-tw / 2 - 0.3, tw / 2 + 0.3, -td / 2 - 0.3, TH + 0.3)
               .moved(Rz(180)))
        for s in (-1, 1):
            at.add("battlements", kit.straight_battlements(-td / 2 - 0.3, td / 2 + 0.3, -tw / 2 - 0.3, TH + 0.3)
                   .moved(Rz(90 * -s)))
        for sx in (-1, 1):
            at.add("dressing", kit.cylinder(sx * tw / 2, -td / 2, 0.55, 0.55, 12.5, TH + 2.2, seg=8))
            at.add("roof", kit.cone(sx * tw / 2, -td / 2, 0.75, TH + 2.2, 2.0, seg=8))
        d, fr = kit.door(2.4, 3.2, frame=0.2, arched=True)
        at.add("door", kit.on_wall(d, "front", tw, td, 0).moved(T(0, 0, 0.5)))
        at.add("dressing", kit.on_wall(fr, "front", tw, td, 0).moved(T(0, 0, 0.5)))
        sash(at, "front", tw, td, 0, 7.0, w=1.6, h=4.4, frame="trim", pointed=True)
        clock_face(at, "front", tw, td, 15.7, R=1.5, face="clock", hands="hands", ring="gilt", hour=2)
        for side in ("left", "right"):
            sash(at, side, tw, td, 0, 13.2, w=0.6, h=1.8, frame="trim", pointed=True)
        for x in (-4.6, 4.6):
            self.add("gilt", box(x - 0.9, x + 0.9, yf - 0.5, yf - 0.4, 7.9, 8.0))
            self.add("banners", box(x - 0.8, x + 0.8, yf - 0.45, yf - 0.38, 3.2, 7.9))
            self.add("banners", kit.extrude([(x - 0.8, 3.2), (x + 0.8, 3.2), (x, 2.5)], (1, 0, 0), (0, 0, 1),
                                            (0, yf - 0.38, 0), 0, 0.07))
        front_steps(self, 0.0, ty - td / 2, 4.0, 3, rise=0.17)
        self.footprint = [["box", 0, 0, W, D], ["box", 0, ty, tw, td]]
        self.door = [0.0, ty - td / 2 - 1.5]


@register
class Museum(CityBuilding):
    key, label = "museum", "Museum of curiosities"
    interior = False

    def build(self):
        W, D, H = 28.0, 16.0, 12.0
        yf = -D / 2
        self.part("walls", "Walls", "#e6dcc4", "ashlar")
        self.part("side_walls", "Side walls", "#ddd2b8", "ashlar")
        self.part("columns", "Columns", "#f0e8d6", "smooth")
        self.part("dressing", "Cornice and pediment", "#d6cab0", "ashlar")
        self.part("roof", "Roof", "#5a6070", "slate")
        self.part("glass", "Glass dome", "#a8d0d8", "panes", glow=True)
        self.part("iron", "Dome's ironwork", "#2e3a3a", "riveted")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("trim", "Window frames", "#8a8270", "smooth")
        self.part("door", "Bronze doors", "#6a4a24", "metal")
        self.part("foundation", "Steps and plinth", "#9a948a", "stone_blocks")
        self.part("gilt", "Gilding", "#d8b050", "metal")
        self.part("banners", "Banners", "#2a4a7a", "woven")
        plinth(self, W, D, h=1.2, out=0.15)
        block(self, W, D, H)
        rim(self, "dressing", W, D, 5.6, 0.3, 0.12)
        rim(self, "dressing", W, D, H - 0.3, 0.7, 0.4)
        self.add("roof", box(-W / 2 + 0.3, W / 2 - 0.3, -D / 2 + 0.3, D / 2 - 0.3, H + 0.3, H + 0.45))
        balustrade_round(self, "dressing", W + 0.6, D + 0.6, H + 0.4, 1.0)
        # the wings' windows, two storeys
        xs = [-12.0, -9.5, -7.0, 7.0, 9.5, 12.0]
        storeys(self, "front", W, D, xs, [2.2], w=1.2, h=2.8, dress="dressing", frame="trim", arched=True)
        storeys(self, "front", W, D, xs, [7.0], w=1.1, h=2.6, dress="dressing", frame="trim")
        storeys(self, "back", W, D, [-10.0, -6.0, -2.0, 2.0, 6.0, 10.0], [2.2, 7.0], w=1.1, h=2.6, frame="trim")
        for side in ("left", "right"):
            storeys(self, side, W, D, [-4.5, 0.0, 4.5], [2.2, 7.0], w=1.1, h=2.6, dress="dressing",
                    frame="trim")
        # the portico: six columns on a podium, a pediment, banners hung between
        py = yf - 3.2
        self.add("foundation", box(-6.4, 6.4, py, yf, -0.3, 1.2))
        self.step(-6.4, 6.4, py, yf, 1.2)
        front_steps(self, 0.0, py, 12.8, 5, rise=0.24)
        for x in (-5.0, -3.0, -1.0, 1.0, 3.0, 5.0):
            column(self, "columns", x, py + 0.7, 1.2, H - 0.3, r=0.45, seg=12)
        self.add("dressing", box(-5.8, 5.8, py, yf, H - 0.3, H + 0.5))
        pediment(self, "dressing", -6.1, 6.1, py - 0.1, 3.4, H + 0.5, 2.8)
        self.add("roof", box(-5.8, 5.8, py + 3.2, yf + 0.3, H + 0.5, H + 0.7))
        for x in (-4.0, 4.0):
            self.add("banners", box(x - 0.6, x + 0.6, py + 0.66, py + 0.74, 4.0, H - 0.6))
            self.add("banners", kit.extrude([(x - 0.6, 4.0), (x + 0.6, 4.0), (x, 3.3)], (1, 0, 0), (0, 0, 1),
                                            (0, py + 0.66, 0), 0, 0.08))
        d, fr = kit.door(2.4, 4.4, frame=0.2)
        self.add("door", kit.on_wall(d, "front", W, D, 0).moved(T(0, 0, 1.2)))
        self.add("dressing", kit.on_wall(fr, "front", W, D, 0).moved(T(0, 0, 1.2)))
        for x in (-3.0, 3.0):
            sash(self, "front", W, D, x, 2.4, w=1.2, h=3.0, dress="dressing", frame="trim", arched=True)
            sash(self, "front", W, D, x, 7.0, w=1.1, h=2.6, dress="dressing", frame="trim")
        # the great iron-and-glass dome over the hall behind, its ribs, its lantern
        cx, cy, R = 0.0, 1.5, 5.4
        self.add("iron", kit.cylinder(cx, cy, R + 0.2, R + 0.2, H, H + 1.8, seg=24))
        ring_windows(self, cx, cy, R + 0.2, H + 0.4, 0.9, 1.0, 16, 0, 360, glass="glass", frame="iron")
        self.add("iron", kit.cylinder(cx, cy, R + 0.4, R + 0.4, H + 1.8, H + 2.1, seg=24))
        self.add("glass", dome(cx, cy, R, H + 2.1, 5.2, seg=24, rings=7))
        for k in range(16):
            a = 2 * math.pi * k / 16
            pts = [(cx + (R + 0.06) * math.cos(t) * math.cos(a), cy + (R + 0.06) * math.cos(t) * math.sin(a),
                    H + 2.1 + 5.25 * math.sin(t)) for t in np.linspace(0.0, math.pi / 2 * 0.9, 7)]
            lattice(self, "iron", pts, r=0.09)
        for z, rr in ((H + 3.9, R * 0.94), (H + 5.6, R * 0.78)):
            self.add("iron", kit.cylinder(cx, cy, rr + 0.08, rr + 0.08, z, z + 0.12, seg=24, top=False, bottom=False))
        self.add("iron", kit.cylinder(cx, cy, 0.9, 0.9, H + 7.1, H + 8.1, seg=12))
        self.add("glass", kit.cylinder(cx, cy, 0.92, 0.92, H + 7.3, H + 7.9, seg=12, top=False, bottom=False))
        self.add("iron", kit.cone(cx, cy, 1.15, H + 8.1, 0.9, seg=12))
        self.add("gilt", kit.cylinder(cx, cy, 0.06, 0.06, H + 9.0, H + 10.2, seg=6))
        self.add("gilt", dome(cx, cy, 0.25, H + 9.6, 0.25, seg=8, rings=3))
        self.add("gilt", dome(cx, cy, 0.25, H + 9.6, -0.25, seg=8, rings=3))
        self.footprint = [["box", 0, 0, W, D]] + [["circle", x, py + 0.7, 0.6]
                                                  for x in (-5.0, -3.0, -1.0, 1.0, 3.0, 5.0)]
        self.door = [0.0, py - 1.6]


@register
class Constabulary(CityBuilding):
    key, label = "constabulary", "Constabulary"

    def build(self):
        W, D, H = 10.0, 9.0, 8.6
        yf = -D / 2
        self.part("walls", "Front and back walls", "#7a3a2c", "brick")
        self.part("side_walls", "Side walls", "#7a3a2c", "brick")
        self.part("bands", "Stone dressings", "#d8ccb4", "ashlar")
        self.part("roof", "Roof", "#3e4458", "slate")
        self.part("trim", "Window frames", "#efe8da", "smooth")
        self.part("door", "Door", "#1e2a4a", "boards")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("lamp", "Blue lamp", "#6a9ae8", "smooth", glow=True)
        self.part("iron", "Bars and bracket", "#22222a", "metal")
        self.part("sign", "Name board", "#1e2e5a", "boards")
        self.part("lettering", "Name", "#eeeef4", "smooth")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("chimney", "Chimneys", "#7a3a2c", "brick")
        plinth(self, W, D, h=0.5)
        block(self, W, D, H)
        for z in (0.5, 3.8):
            rim(self, "bands", W, D, z, 0.28, 0.08)
        rim(self, "bands", W, D, H - 0.15, 0.4, 0.3)
        roof, zr = kit.hip_roof(W, D, H + 0.25, 35, over=0.35)
        self.add("roof", roof)
        # the gabled front over the door, the station's name in it, its blue lamp on a bracket
        self.add("walls", kit.extrude([(-2.2, H + 0.2), (2.2, H + 0.2), (0.0, H + 2.6)], (1, 0, 0), (0, 0, 1),
                                      (0, yf + 0.2, 0), -2.0, 0))
        groof, _ = kit.gable_roof(2.3, 4.6, H + 0.2, 47, over=0.12, gable_over=0.05)
        self.add("roof", groof.moved(T(0, yf + 1.2, 0.02) @ Rz(90)))
        self.add("sign", box(-1.8, 1.8, yf - 0.12, yf, H - 0.6, H + 0.15))
        self.add("lettering", box(-1.5, 1.5, yf - 0.15, yf - 0.12, H - 0.45, H))
        d, fr = kit.door(1.3, 2.4, frame=0.18, arched=True)
        self.add("door", kit.on_wall(d, "front", W, D, 0).moved(T(0, 0, 0.5)))
        self.add("bands", kit.on_wall(fr, "front", W, D, 0).moved(T(0, 0, 0.5)))
        front_steps(self, 0.0, yf, 2.4, 3, rise=0.17)
        lamp_bracket(self, "front", W, D, 0, 4.25, part="iron", glass="lamp")
        self.add("lamp", box(-0.26, 0.26, yf - 0.94, yf - 0.26, 3.72, 3.78))
        for x in (-3.3, -1.8, 1.8, 3.3):
            sash(self, "front", W, D, x, 1.2, w=0.85, h=1.8, dress="bands")
            bars(self, "iron", "front", W, D, x, 1.2, 0.85, 1.8)
        storeys(self, "front", W, D, [-3.3, -1.6, 1.6, 3.3], [4.6], w=0.85, h=1.8, dress="bands")
        sash(self, "front", W, D, 0, 4.6, w=0.85, h=2.0, dress="bands", arched=True)
        for side in ("left", "right", "back"):
            storeys(self, side, W, D, [-2.4, 0.0, 2.4], [1.2], w=0.6, h=1.0)
            for a in (-2.4, 0.0, 2.4):
                bars(self, "iron", side, W, D, a, 1.2, 0.6, 1.0, n=4)
            storeys(self, side, W, D, [-2.4, 0.0, 2.4], [4.6], w=0.85, h=1.8)
        for x in (-3.2, 3.2):
            stack(self, x, 1.4, H, zr + 0.6, w=1.2, d=0.6, pots=2)
        # a police box's speaking tube and gauge by the door
        pipe(self, "iron", [(1.3, yf - 0.1, 0.5), (1.3, yf - 0.1, 2.0), (1.0, yf - 0.1, 2.0)], r=0.04)
        self.add("lamp", kit.cylinder(1.0, yf - 0.1, 0.08, 0.12, 1.85, 2.15, seg=8))
        self.footprint = [["box", 0, 0, W, D]]
        self.door = [0.0, yf - 1.3]


@register
class FireStation(CityBuilding):
    key, label = "fire_station", "Fire station"

    def build(self):
        W, D, H = 13.0, 12.0, 8.4
        yf = -D / 2
        self.part("walls", "Front and back walls", "#9a3e2e", "brick")
        self.part("side_walls", "Side walls", "#9a3e2e", "brick")
        self.part("bands", "Stone dressings", "#e0d4ba", "ashlar")
        self.part("roof", "Roof", "#3e4458", "slate")
        self.part("trim", "Window frames", "#efe8da", "smooth")
        self.part("door", "Engine doors", "#a8282a", "boards")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("tower", "Tower's roof", "#5e9a84", "standing_seam")
        self.part("bell", "Bell", "#d0a040", "metal")
        self.part("sign", "Name board", "#1e1e24", "boards")
        self.part("lettering", "Name", "#e0c060", "smooth")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("iron", "Ironwork", "#22222a", "metal")
        plinth(self, W, D, h=0.2)
        block(self, W, D, H)
        rim(self, "bands", W, D, 4.3, 0.35, 0.1)
        rim(self, "bands", W, D, H - 0.15, 0.35, 0.25)
        zr = gable_roof(self, W, D, H + 0.15, 32, over=0.35, gable_over=0.3, ends="side_walls")
        # a shaped gable on the front with the station's name; three arched engine doors
        prof = [(-3.6, H), (3.6, H), (3.6, H + 1.0), (2.2, H + 1.4), (1.6, H + 2.6), (-1.6, H + 2.6), (-2.2, H + 1.4),
                (-3.6, H + 1.0)]
        self.add("walls", kit.extrude(prof, (1, 0, 0), (0, 0, 1), (0, yf, 0), -0.4, 0))
        self.add("bands", box(-1.7, 1.7, yf - 0.1, yf + 0.4, H + 2.6, H + 2.8))
        self.add("sign", box(-3.2, 3.2, yf - 0.12, yf, 4.75, 5.4))
        self.add("lettering", box(-2.8, 2.8, yf - 0.15, yf - 0.12, 4.85, 5.3))
        for x in (-4.2, 0.0, 4.2):
            d, fr = kit.door(3.0, 2.9, frame=0.22, arched=True)
            self.add("door", kit.on_wall(d, "front", W, D, x).moved(T(0, 0, 0.2)))
            self.add("bands", kit.on_wall(fr, "front", W, D, x).moved(T(0, 0, 0.2)))
            self.add("windows", box(x - 1.2, x + 1.2, yf - 0.07, yf - 0.05, 2.5, 3.0))
            for k in (-0.75, 0.0, 0.75):
                self.add("door", box(x + k - 0.03, x + k + 0.03, yf - 0.08, yf - 0.04, 0.2, 2.45))
        storeys(self, "front", W, D, [-4.2, -1.4, 1.4, 4.2], [5.7], w=0.9, h=1.8, dress="bands")
        sash(self, "front", W, D, 0, H + 0.4, w=0.8, h=1.3, arched=True)
        storeys(self, "back", W, D, [-4.2, -1.4, 1.4, 4.2], [1.2, 5.0], w=0.9, h=1.8)
        storeys(self, "left", W, D, [-3.0, 0.0, 3.0], [1.2, 5.0], w=0.9, h=1.8, dress="bands")
        # the bell out over the doors on its bracket
        self.add("iron", box(W / 2 - 0.9, W / 2 - 0.8, yf - 1.2, yf, 6.0, 6.1))
        self.add("iron", box(W / 2 - 0.9, W / 2 - 0.8, yf - 0.4, yf, 5.2, 6.1))
        self.add("bell", kit.cylinder(W / 2 - 0.85, yf - 1.0, 0.36, 0.18, 5.3, 5.9, seg=12))
        # the hose tower at the back corner: tall, louvred at the top, a copper cap
        tx, ty, tw = W / 2 + 1.6, D / 2 - 1.8, 3.2
        at = At(self, T(tx, ty, 0))
        at.add("walls", box(-tw / 2, tw / 2, -tw / 2, tw / 2, 0.0, 16.0))
        at.add("foundation", box(-tw / 2 - 0.1, tw / 2 + 0.1, -tw / 2 - 0.1, tw / 2 + 0.1, -0.6, 0.2))
        for z in (4.3, 8.4, 12.0):
            rim(at, "bands", tw, tw, z, 0.25, 0.08)
        for side in ("front", "back", "left", "right"):
            sash(at, side, tw, tw, 0, 13.0, w=1.4, h=2.4, glass="iron", frame="bands", arched=True)
            sash(at, side, tw, tw, 0, 9.4, w=0.6, h=1.6, frame="trim")
            sash(at, side, tw, tw, 0, 5.4, w=0.6, h=1.6, frame="trim")
        rim(at, "bands", tw, tw, 16.0, 0.35, 0.25)
        at.add("tower", kit.pyramid(-tw / 2 - 0.3, tw / 2 + 0.3, -tw / 2 - 0.3, tw / 2 + 0.3, 16.35, 2.6))
        at.add("iron", box(-0.04, 0.04, -0.04, 0.04, 18.9, 20.2))
        at.add("iron", box(-0.04, 0.5, -0.03, 0.03, 19.8, 20.1))
        d, fr = kit.door(1.0, 2.1)
        at.add("door", kit.on_wall(d, "front", tw, tw, 0))
        at.add("bands", kit.on_wall(fr, "front", tw, tw, 0))
        self.footprint = [["box", 0, 0, W, D], ["box", tx, ty, tw, tw]]
        self.door = [0.0, yf - 1.6]


def arch_band(x_r, z_s, rise, inset, t0=0.0, t1=math.pi, n=20):
    """The (x, z) profiles, segment by segment, of an arched band: outer x_r wide at the springing z_s, `rise`
    high, `inset` thick - each a convex quad, counter-clockwise."""
    ts = np.linspace(t0, t1, n + 1)
    out = []
    for a, c in zip(ts, ts[1:]):
        o0 = (x_r * math.cos(a), z_s + rise * math.sin(a))
        o1 = (x_r * math.cos(c), z_s + rise * math.sin(c))
        i0 = ((x_r - inset) * math.cos(a), z_s + (rise - inset) * math.sin(a))
        i1 = ((x_r - inset) * math.cos(c), z_s + (rise - inset) * math.sin(c))
        out.append((a, [o0, o1, i1, i0]))
    return out


def track(b, rails, sleepers, x, y0, y1, gauge=1.44, z=0.0):
    """A railway line along y at x: sleepers across, two rails on them."""
    n = int((y1 - y0) / 0.75)
    for i in range(n + 1):
        y = y0 + i * (y1 - y0) / n
        b.add(sleepers, box(x - 1.15, x + 1.15, y - 0.14, y + 0.14, z - 0.05, z + 0.1))
    for s in (-1, 1):
        b.add(rails, box(x + s * gauge / 2 - 0.05, x + s * gauge / 2 + 0.05, y0, y1, z + 0.1, z + 0.26))


def lamp_post(b, x, y, z=0.0, h=3.4, post="iron", glass="lamp", arms=1):
    """A gas lamp on an iron column: its fluted post, its lantern (or two on a cross-arm)."""
    b.add(post, kit.cylinder(x, y, 0.16, 0.16, z, z + 0.5, seg=8))
    b.add(post, kit.cylinder(x, y, 0.07, 0.05, z + 0.5, z + h, seg=8))
    spots = [(x, y)] if arms == 1 else [(x - 0.5, y), (x + 0.5, y)]
    if arms > 1:
        b.add(post, box(x - 0.55, x + 0.55, y - 0.03, y + 0.03, z + h - 0.05, z + h + 0.02))
    for px, py in spots:
        b.add(glass, kit.cylinder(px, py, 0.12, 0.17, z + h, z + h + 0.42, seg=6))
        b.add(post, kit.pyramid(px - 0.2, px + 0.2, py - 0.2, py + 0.2, z + h + 0.42, 0.22))
        b.add(post, kit.cylinder(px, py, 0.1, 0.1, z + h - 0.06, z + h, seg=6))


# ------------------------------------------------------------------ railway and works

@register
class StationHall(CityBuilding):
    key, label = "station_hall", "Railway station"

    def build(self):
        W, D, H = 32.0, 12.0, 11.0
        yf = -D / 2
        self.part("walls", "Front and back walls", "#9a4e38", "brick")
        self.part("side_walls", "Side walls", "#9a4e38", "brick")
        self.part("dressing", "Stone dressings", "#e0d4ba", "ashlar")
        self.part("roof", "Roofs", "#4e5874", "slate")
        self.part("tower", "Tower's roof", "#3e4a5a", "slate")
        self.part("clock", "Clock faces", "#f4ecd2", "smooth", glow=True)
        self.part("hands", "Hands", "#1e1e24", "metal")
        self.part("trim", "Window frames", "#efe8da", "smooth")
        self.part("door", "Doors", "#2e2a24", "boards")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("canopy", "Canopy's glass", "#a8c8d0", "panes", glow=True)
        self.part("iron", "Ironwork", "#2a3a34", "metal")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("gilt", "Gilding", "#d8b050", "metal")
        self.part("sign", "Name board", "#1e2e26", "boards")
        plinth(self, W, D, h=0.3)
        block(self, W, D, H)
        rim(self, "dressing", W, D, 4.6, 0.3, 0.1)
        rim(self, "dressing", W, D, H - 0.2, 0.5, 0.35)
        gable_roof(self, W, D, H + 0.15, 30, over=0.3, gable_over=0.0)
        # the arcade of arched doorways along the street, windows over
        for x in (-10.5, -7.5, -4.5, 4.5, 7.5, 10.5):
            d, fr = kit.door(2.0, 2.6, frame=0.18, arched=True)
            self.add("door", kit.on_wall(d, "front", W, D, x).moved(T(0, 0, 0.3)))
            self.add("dressing", kit.on_wall(fr, "front", W, D, x).moved(T(0, 0, 0.3)))
            sash(self, "front", W, D, x, 5.4, w=1.0, h=2.2, dress="dressing")
            sash(self, "front", W, D, x, 8.4, w=0.9, h=1.7, dress="dressing")
        storeys(self, "back", W, D, [-10.5, -7.5, -4.5, -1.5, 1.5, 4.5, 7.5, 10.5], [1.2, 5.4, 8.4], w=1.0, h=2.0)
        # a pavilion at each end under a mansard with iron cresting
        for s in (-1, 1):
            px = s * (W / 2 - 3.0)
            at = At(self, T(px, -0.5, 0))
            at.add("foundation", box(-3.3, 3.3, -6.8, 6.8, -0.6, 0.3))
            block(at, 6.4, 13.4, H + 2.5)
            rim(at, "dressing", 6.4, 13.4, 4.6, 0.3, 0.1)
            rim(at, "dressing", 6.4, 13.4, H + 2.3, 0.5, 0.35)
            top = mansard(at, 6.4, 13.4, H + 2.8, 2.8, 1.0)
            for k in range(int(4.4 / 0.4) + 1):
                at.add("iron", box(-2.2 + k * 0.4 - 0.03, -2.2 + k * 0.4 + 0.03, -0.03, 0.03, top, top + 0.6))
            at.add("iron", box(-2.25, 2.25, -0.04, 0.04, top + 0.5, top + 0.58))
            sash(at, "front", 6.4, 13.4, 0, 1.0, w=2.0, h=3.0, dress="dressing", arched=True)
            sash(at, "front", 6.4, 13.4, 0, 5.4, w=1.2, h=2.4, dress="dressing")
            sash(at, "front", 6.4, 13.4, 0, 9.2, w=1.1, h=2.2, dress="dressing", arched=True)
            dormer(at, 0, -6.7 + 0.45, H + 3.2, w=1.1, h=1.4)
            for side in ("left", "right"):
                storeys(at, side, 6.4, 13.4, [-4.0, 0.0, 4.0], [1.2, 5.4, 9.2], w=1.0, h=2.2, dress="dressing")
        # the clock tower over the entrance
        tw, ty = 5.2, yf + 1.0
        at = At(self, T(0, ty, 0))
        at.add("foundation", box(-tw / 2 - 0.1, tw / 2 + 0.1, -tw / 2 - 0.1, tw / 2 + 0.1, -0.6, 0.3))
        at.add("walls", box(-tw / 2, tw / 2, -tw / 2, tw / 2, 0.3, H + 12.0))
        for z in (4.6, H - 0.2, H + 5.5):
            rim(at, "dressing", tw, tw, z, 0.3, 0.12)
        rim(at, "dressing", tw, tw, H + 11.8, 0.6, 0.4)
        d, fr = kit.door(2.8, 3.4, frame=0.22, arched=True)
        at.add("door", kit.on_wall(d, "front", tw, tw, 0).moved(T(0, 0, 0.3)))
        at.add("dressing", kit.on_wall(fr, "front", tw, tw, 0).moved(T(0, 0, 0.3)))
        sash(at, "front", tw, tw, 0, 6.0, w=1.6, h=3.4, dress="dressing", arched=True)
        for side in ("front", "left", "right"):
            sash(at, side, tw, tw, 0, H + 1.0, w=1.0, h=3.0, dress="dressing", arched=True)
        tower_clocks(self, 0, ty, tw, H + 8.6, 1.7, ring="gilt", hour=8)
        at.add("tower", kit.pyramid(-tw / 2 - 0.4, tw / 2 + 0.4, -tw / 2 - 0.4, tw / 2 + 0.4, H + 12.4, 6.0))
        for sx in (-1, 1):
            for sy in (-1, 1):
                at.add("gilt", kit.cylinder(sx * (tw / 2 + 0.1), sy * (tw / 2 + 0.1), 0.18, 0.12, H + 12.4,
                                            H + 13.4, seg=8))
        at.add("gilt", kit.cylinder(0, 0, 0.06, 0.06, H + 18.0, H + 19.6, seg=6))
        at.add("gilt", box(-0.6, 0.6, -0.03, 0.03, H + 19.0, H + 19.1))
        at.add("sign", box(-2.2, 2.2, -tw / 2 - 0.15, -tw / 2, 4.9, 5.7))
        at.add("gilt", box(-1.8, 1.8, -tw / 2 - 0.18, -tw / 2 - 0.15, 5.05, 5.55))
        # glass canopies along the front on iron columns
        cz, cd = 4.1, 3.6
        for x0, x1 in ((-12.6, -2.8), (2.8, 12.6)):
            self.add("canopy", box(x0, x1, yf - cd, yf, cz, cz + 0.08))
            self.add("iron", box(x0, x1, yf - cd - 0.1, yf - cd + 0.1, cz - 0.4, cz + 0.12))
            for x in np.linspace(x0 + 0.3, x1 - 0.3, 4):
                self.add("iron", kit.cylinder(x, yf - cd + 0.2, 0.09, 0.09, 0.0, cz - 0.4, seg=8))
                self.add("iron", kit.cylinder(x, yf - cd + 0.2, 0.18, 0.18, 0.0, 0.3, seg=8))
                lattice(self, "iron", [(x, yf - cd + 0.2, cz - 0.4), (x, yf - 0.05, cz - 1.4)], r=0.04)
        self.footprint = [["box", 0, 0, W, D], ["box", -(W / 2 - 3.0), -0.5, 6.4, 13.4],
                          ["box", W / 2 - 3.0, -0.5, 6.4, 13.4], ["box", 0, ty, tw, tw]]
        for x0, x1 in ((-12.6, -2.8), (2.8, 12.6)):
            self.footprint += [["circle", round(float(x), 3), yf - cd + 0.2, 0.2]
                               for x in np.linspace(x0 + 0.3, x1 - 0.3, 4)]
        self.door = [0.0, ty - tw / 2 - 1.4]


@register
class TrainShed(CityBuilding):
    key, label = "train_shed", "Train shed"
    interior = False

    def build(self):
        S, L, ZS, RISE = 13.0, 40.0, 7.5, 10.0
        self.part("walls", "Side walls", "#8a4a36", "brick")
        self.part("dressing", "Stone bands", "#d8ccb4", "ashlar")
        self.part("ribs", "Iron ribs", "#3a4a5a", "riveted")
        self.part("glass", "Glazing", "#9ab8c8", "panes")
        self.part("roof", "Slated haunches", "#4e5874", "slate")
        self.part("screen", "End screens", "#2e3a44", "metal")
        self.part("platform", "Platforms", "#9a948a", "flagstones")
        self.part("rails", "Rails", "#6a6a72", "metal")
        self.part("sleepers", "Sleepers", "#4a3424", "boards")
        self.part("lamps", "Lamps", "#ffd890", "smooth", glow=True)
        self.part("iron", "Lamp posts and benches", "#22282a", "metal")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        # the side walls: brick arcades, their stone bands
        for s in (-1, 1):
            x0, x1 = (s * S, s * (S + 1.0)) if s > 0 else (s * (S + 1.0), s * S)
            self.add("foundation", box(x0 - 0.1, x1 + 0.1, -L / 2 - 0.1, L / 2 + 0.1, -0.6, 0.3))
            self.add("walls", box(x0, x1, -L / 2, L / 2, 0.3, ZS))
            self.add("dressing", box(x0 - 0.12, x1 + 0.12, -L / 2 - 0.12, L / 2 + 0.12, ZS - 0.4, ZS))
            side = "right" if s > 0 else "left"
            for k in range(8):
                a = -L / 2 + 2.5 + k * 5.0
                along = a if s > 0 else -a
                opening(self, side, 2 * S + 2.0, L, along, arch_pts(2.4, 1.2, 4.4), glass="screen",
                        frame="dressing", f=0.16)
        # the arched roof: slate haunches, glazing over the crown, a rib every four metres
        for t, prof in arch_band(S + 0.4, ZS, RISE, 0.12, n=22):
            part = "roof" if (t < 0.55 or t > math.pi - 0.62) else "glass"
            self.add(part, kit.extrude(prof, (1, 0, 0), (0, 0, 1), (0, 0, 0), -L / 2 - 0.4, L / 2 + 0.4))
        for k in range(11):
            y = -L / 2 + k * L / 10
            for t, prof in arch_band(S + 0.3, ZS, RISE - 0.1, 0.55, n=22):
                self.add("ribs", kit.extrude(prof, (1, 0, 0), (0, 0, 1), (0, y, 0), -0.14, 0.14))
            lattice(self, "ribs", [(-S, y, ZS), (S, y, ZS)], r=0.05)
            for s in (-1, 1):
                lattice(self, "ribs", [(s * S, y, ZS), (s * S * 0.55, y, ZS + RISE * 0.83)], r=0.04)
        # the end screens: glazed lunettes hung under the arch, iron mullions down them
        for y in (-L / 2 - 0.3, L / 2 + 0.3):
            pts = [(S * math.cos(t), ZS + (RISE - 0.15) * math.sin(t)) for t in np.linspace(0.62, math.pi - 0.62, 14)]
            z_cut = pts[0][1]
            self.add("glass", kit.extrude(pts, (1, 0, 0), (0, 0, 1), (0, y, 0), -0.04, 0.04))
            self.add("screen", box(-S * math.cos(0.62), S * math.cos(0.62), y - 0.1, y + 0.1, z_cut - 0.5, z_cut))
            for x in np.linspace(-S * math.cos(0.62) + 1.0, S * math.cos(0.62) - 1.0, 9):
                zt = ZS + (RISE - 0.15) * math.sqrt(max(0.0, 1 - (x / S) ** 2))
                self.add("screen", box(x - 0.06, x + 0.06, y - 0.08, y + 0.08, z_cut, zt))
        # two platforms between three lines, lamps and benches on them
        for px in (-4.8, 4.8):
            self.add("platform", box(px - 1.9, px + 1.9, -L / 2 + 1.0, L / 2 - 0.5, -0.3, 0.9))
            self.add("dressing", box(px - 1.95, px + 1.95, -L / 2 + 0.95, L / 2 - 0.45, 0.82, 0.9))
            self.step(px - 1.9, px + 1.9, -L / 2 + 1.0, L / 2 - 0.5, 0.9)
            for k in range(3):
                self.add("platform", box(px - 1.2, px + 1.2, -L / 2 + 0.2 + k * 0.27, -L / 2 + 0.47 + k * 0.27, -0.3,
                                         0.3 * (k + 1)))
                self.step(px - 1.2, px + 1.2, -L / 2 + 0.2 + k * 0.27, -L / 2 + 0.47 + k * 0.27, 0.3 * (k + 1))
            for y in (-12.0, -2.0, 8.0, 17.0):
                lamp_post(self, px, y, z=0.9, h=3.0, post="iron", glass="lamps")
            for y in (-7.0, 3.0, 12.5):
                self.add("iron", box(px - 0.3, px + 0.3, y - 1.0, y + 1.0, 1.3, 1.38))
                self.add("iron", box(px + 0.22, px + 0.3, y - 1.0, y + 1.0, 1.38, 1.9))
                for yy in (y - 0.9, y + 0.9):
                    self.add("iron", box(px - 0.3, px + 0.3, yy - 0.04, yy + 0.04, 0.9, 1.38))
        for x in (-9.9, 0.0, 9.9):
            track(self, "rails", "sleepers", x, -L / 2 - 6.0, L / 2 - 1.0)
        for x in (-9.9, 0.0, 9.9):
            self.add("screen", box(x - 1.0, x + 1.0, L / 2 - 1.2, L / 2 - 0.6, 0.0, 1.0))
            self.add("rails", box(x - 0.9, x + 0.9, L / 2 - 1.25, L / 2 - 1.2, 0.5, 0.8))
        self.footprint = [["box", S + 0.5, 0, 1.0, L], ["box", -S - 0.5, 0, 1.0, L]]
        self.footprint += [["box", x, L / 2 - 0.9, 2.0, 0.6] for x in (-9.9, 0.0, 9.9)]
        self.door = [0.0, -L / 2 - 2.0]


@register
class Gasometer(CityBuilding):
    key, label = "gasometer", "Gas holder"
    interior = False

    def build(self):
        R, HT = 9.0, 18.0
        self.part("frame", "Guide frame", "#4a5a6a", "riveted")
        self.part("girders", "Girders", "#8a3a2a", "riveted")
        self.part("drum", "Holder", "#6e7a66", "riveted")
        self.part("crown", "Crown", "#5e6a58", "standing_seam")
        self.part("foundation", "Brick tank", "#8a4a36", "brick")
        self.part("pipes", "Gas mains", "#3a3a40", "metal")
        self.part("brass", "Valves", "#c8a050", "metal")
        n = 12
        self.add("foundation", kit.cylinder(0, 0, R + 0.7, R + 0.7, -0.6, 1.0, seg=32))
        self.add("foundation", kit.cylinder(0, 0, R + 0.9, R + 0.9, 1.0, 1.2, seg=32))
        self.add("drum", kit.cylinder(0, 0, R - 0.3, R - 0.3, 1.0, 12.8, seg=32, top=False))
        for z in (4.0, 8.0, 12.6):
            self.add("crown", kit.cylinder(0, 0, R - 0.2, R - 0.2, z, z + 0.3, seg=32, top=False, bottom=False))
        self.add("crown", dome(0, 0, R - 0.3, 12.8, 1.4, seg=32, rings=4))
        cols = []
        for k in range(n):
            a = 2 * math.pi * k / n
            x, y = (R + 0.3) * math.cos(a), (R + 0.3) * math.sin(a)
            cols.append((x, y))
            self.add("frame", box(x - 0.3, x + 0.3, y - 0.3, y + 0.3, 1.2, HT).moved(T(x, y, 0) @ Rz(math.degrees(a))
                                                                                    @ T(-x, -y, 0)))
            self.add("frame", box(x - 0.45, x + 0.45, y - 0.45, y + 0.45, 1.0, 1.6))
            self.add("girders", kit.pyramid(x - 0.35, x + 0.35, y - 0.35, y + 0.35, HT, 0.6))
        for z in (6.0, 12.0, HT - 0.3):
            for k in range(n):
                (x0, y0), (x1, y1) = cols[k], cols[(k + 1) % n]
                lattice(self, "girders", [(x0, y0, z), (x1, y1, z)], r=0.16)
                lattice(self, "girders", [(x0, y0, z - 0.6), (x1, y1, z - 0.6)], r=0.08)
        for k in range(n):
            (x0, y0), (x1, y1) = cols[k], cols[(k + 1) % n]
            for za, zb in ((1.6, 6.0), (6.0, 12.0), (12.0, HT - 0.3)):
                lattice(self, "frame", [(x0, y0, za), (x1, y1, zb)], r=0.05)
                lattice(self, "frame", [(x1, y1, za), (x0, y0, zb)], r=0.05)
        pipe(self, "pipes", [(R + 0.8, 2.0, 0.6), (R + 3.5, 2.0, 0.6), (R + 3.5, 2.0, 0.0)], r=0.35)
        pipe(self, "pipes", [(R + 0.8, -2.0, 0.6), (R + 3.5, -2.0, 0.6), (R + 3.5, -2.0, 0.0)], r=0.35)
        for y in (2.0, -2.0):
            self.add("brass", kit.cylinder(R + 2.2, y, 0.5, 0.5, 0.25, 0.95, seg=10))
            self.add("brass", kit.cylinder(R + 2.2, y, 0.06, 0.06, 0.95, 1.6, seg=6))
            self.add("brass", box(R + 1.8, R + 2.6, y - 0.04, y + 0.04, 1.55, 1.65))
        self.footprint = [["circle", 0, 0, R + 0.9], ["box", R + 2.2, 0, 3.0, 5.0]]
        self.door = None


@register
class EngineHouse(CityBuilding):
    key, label = "engine_house", "Pumping engine house"
    anim_frames, anim_degrees, anim_speed = 8, 45.0, 30.0

    def build(self):
        W, D, H = 10.0, 12.0, 14.0
        yf = -D / 2
        self.part("walls", "Front and back walls", "#8a4a36", "brick")
        self.part("side_walls", "Side walls", "#8a4a36", "brick")
        self.part("bands", "Stone dressings", "#d8ccb4", "ashlar")
        self.part("roof", "Roof", "#3e4458", "slate")
        self.part("trim", "Window frames", "#2e3a40", "smooth")
        self.part("door", "Door", "#3a4a3a", "boards")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("chimney", "Chimney", "#7a3e2e", "brick")
        self.part("beam", "Beam and rods", "#2e3438", "riveted")
        self.part("flywheel", "Flywheel", "#3a3a40", "metal")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("brass", "Brass", "#c8a050", "metal")
        self.part("pipes", "Pipes", "#b87333", "metal")
        plinth(self, W, D, h=0.5)
        block(self, W, D, H)
        for z in (5.0, 9.6):
            rim(self, "bands", W, D, z, 0.25, 0.08)
        rim(self, "bands", W, D, H - 0.2, 0.4, 0.3)
        roof, zr = kit.hip_roof(W, D, H + 0.2, 34, over=0.35)
        self.add("roof", roof)
        # its tall arched windows, the great door it was built through
        for side in ("left", "right"):
            storeys(self, side, W, D, [-3.5, 0.0, 3.5], [1.6, 6.0, 10.4], w=1.4, h=3.0, frame="trim", dress="bands",
                    arched=True)
        for x in (-3.0, 3.0):
            sash(self, "front", W, D, x, 6.0, w=1.3, h=3.0, frame="trim", dress="bands", arched=True)
            sash(self, "front", W, D, x, 1.6, w=1.3, h=2.8, frame="trim", dress="bands", arched=True)
        d, fr = kit.door(2.4, 4.2, frame=0.2, arched=True)
        self.add("door", kit.on_wall(d, "front", W, D, 0).moved(T(0, 0, 0.5)))
        self.add("bands", kit.on_wall(fr, "front", W, D, 0).moved(T(0, 0, 0.5)))
        rose(self, "front", W, D, 0, 10.8, 1.1, glass="windows", frame="bands", spokes=6)
        storeys(self, "back", W, D, [-3.0, 0.0, 3.0], [6.0, 10.4], w=1.3, h=3.0, frame="trim", arched=True)
        # the great beam rocking out of the back wall over the well, its pump rods down into it
        by = D / 2
        self.add("beam", box(-0.35, 0.35, by - 1.0, by + 4.2, 11.0, 11.8))
        self.add("beam", box(-0.25, 0.25, by + 3.8, by + 4.2, 1.2, 11.0))
        self.add("bands", box(-1.8, 1.8, by, by + 0.6, 0.5, 10.6))
        self.add("foundation", kit.cylinder(0, by + 4.0, 1.4, 1.4, -0.3, 1.2, seg=14))
        self.add("brass", kit.cylinder(0, by + 4.0, 0.25, 0.25, 1.2, 1.6, seg=8))
        # the flywheel turning on the right, its chimney behind
        hub = np.array([W / 2 + 0.6, -1.5, 3.4])
        wheel = Mesh()
        wheel.add(kit.cylinder(0, 0, 2.8, 2.8, -0.22, 0.22, seg=24, top=False, bottom=False))
        wheel.add(kit.cylinder(0, 0, 2.5, 2.5, -0.22, 0.22, seg=24, top=False, bottom=False))
        for i in range(8):
            wheel.add(box(-0.1, 2.65, -0.07, 0.07, -0.1, 0.1).moved(Rz(45 * i)))
        wheel.add(kit.cylinder(0, 0, 0.4, 0.4, -0.3, 0.3, seg=10))
        self.add_anim("flywheel", wheel, T(*hub) @ Ry(90))
        self.anim_pivot = (hub, "x")
        self.add("beam", box(W / 2, W / 2 + 0.35, -1.9, -1.1, 0.0, 3.4))
        self.add("foundation", box(W / 2, W / 2 + 1.3, -4.6, 1.6, -0.3, 0.35))
        cx, cy = W / 2 + 2.6, D / 2 - 2.0
        self.add("chimney", box(cx - 1.1, cx + 1.1, cy - 1.1, cy + 1.1, 0.0, 3.0))
        self.add("chimney", kit.cylinder(cx, cy, 0.95, 0.6, 3.0, H + 14.0, seg=12))
        self.add("bands", kit.cylinder(cx, cy, 0.72, 0.72, H + 14.0, H + 14.6, seg=12))
        pipe(self, "pipes", [(W / 2 + 0.1, 2.0, 5.5), (cx, 2.0, 5.5), (cx, cy - 1.0, 5.5)], r=0.15)
        gauge(self, "brass", "windows", W / 2 + 0.12, 1.0, 5.5, r=0.22, facing=90)
        self.footprint = [["box", 0, 0, W, D], ["box", W / 2 + 0.65, -1.5, 1.3, 6.2], ["box", cx, cy, 2.2, 2.2],
                          ["circle", 0, by + 4.0, 1.4], ["box", 0, by + 0.3, 3.6, 0.6]]
        self.door = [0.0, yf - 1.2]


@register
class Warehouse(CityBuilding):
    key, label = "warehouse", "Wharf warehouse"

    def build(self):
        W, D, H = 14.0, 12.0, 18.0
        yf = -D / 2
        self.part("walls", "Front and back walls", "#6e3a2c", "brick")
        self.part("side_walls", "Side walls", "#6e3a2c", "brick")
        self.part("bands", "Brick dressings", "#a86a48", "brick")
        self.part("roof", "Roof", "#3e4458", "slate")
        self.part("trim", "Window frames", "#d8ccb0", "smooth")
        self.part("door", "Loading doors", "#3a4a3a", "boards")
        self.part("windows", "Windows", "#c8b070", "panes", glow=True)
        self.part("iron", "Ironwork", "#22282a", "metal")
        self.part("shutters", "Iron shutters", "#2e3a34", "riveted")
        self.part("sign", "Painted name", "#e6dcc4", "plaster")
        self.part("lettering", "Lettering", "#2a2a2a", "smooth")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("rope", "Chain and hook", "#4a4a50", "metal")
        plinth(self, W, D, h=0.9)
        block(self, W, D, H)
        for z in (3.6, 6.4, 9.2, 12.0, 14.8):
            rim(self, "bands", W, D, z, 0.15, 0.04)
        rim(self, "bands", W, D, H - 0.2, 0.4, 0.2)
        zr = gable_roof_y(self, W, D, H + 0.2, 34, over=0.4, gable_over=0.35, ends="walls")
        # the loading doors stacked up the middle, each with its sill; the hoist's housing over them
        for z in (0.9, 3.9, 6.7, 9.5, 12.3, 15.1):
            d, fr = kit.door(2.0, 2.2 if z > 1 else 2.6)
            self.add("door", kit.on_wall(d, "front", W, D, 0).moved(T(0, 0, z)))
            self.add("bands", kit.on_wall(fr, "front", W, D, 0).moved(T(0, 0, z)))
            if z > 1:
                self.add("iron", box(-1.2, 1.2, yf - 0.5, yf, z - 0.12, z))
                railing(self, "iron", -1.2, yf - 0.45, -1.2, yf, z, 0.9, gap=0.2)
                railing(self, "iron", 1.2, yf, 1.2, yf - 0.45, z, 0.9, gap=0.2)
        self.add("walls", box(-1.5, 1.5, yf - 1.6, yf, H - 0.4, H + 2.4))
        self.add("roof", kit.gable_roof(1.8, 3.4, H + 2.4, 40, over=0.15, gable_over=0.15)[0].moved(
            T(0, yf - 0.6, 0) @ Rz(90)))
        self.add("iron", box(-0.12, 0.12, yf - 3.0, yf - 1.6, H + 1.0, H + 1.3))
        self.add("rope", box(-0.025, 0.025, yf - 2.85, yf - 2.8, 9.0, H + 1.0))
        self.add("rope", box(-0.18, 0.18, yf - 2.95, yf - 2.7, 8.6, 9.0))
        # small windows each side, their iron shutters folded back
        xs = [-5.0, -2.6, 2.6, 5.0]
        for z in (1.6, 4.4, 7.2, 10.0, 12.8, 15.6):
            for x in xs:
                sash(self, "front", W, D, x, z, w=1.0, h=1.4, frame="trim")
                self.add("shutters", kit.on_wall(box(-1.15, -0.62, -0.1, -0.06, z, z + 1.4), "front", W, D, x))
        storeys(self, "back", W, D, [-5.0, -2.6, 0.0, 2.6, 5.0], [1.6, 4.4, 7.2, 10.0, 12.8, 15.6], w=1.0, h=1.4,
                frame="trim")
        for side in ("left", "right"):
            storeys(self, side, W, D, [-3.6, 0.0, 3.6], [4.4, 7.2, 10.0, 12.8, 15.6], w=1.0, h=1.4, frame="trim")
        # the merchant's name painted big along the top of the side wall
        for side in ("left", "right"):
            self.add("sign", kit.on_wall(box(-4.8, 4.8, -0.04, 0, 15.6, 17.6), side, W, D, 0))
            self.add("lettering", kit.on_wall(box(-4.2, 4.2, -0.06, -0.04, 15.8, 17.2), side, W, D, 0))
        self.footprint = [["box", 0, 0, W, D]]
        self.door = [0.0, yf - 1.2]


@register
class AirshipTower(CityBuilding):
    key, label = "airship_tower", "Airship mooring tower"
    interior = False

    def build(self):
        Z = 30.0
        self.part("lattice", "Steel lattice", "#3a3a44", "riveted")
        self.part("deck", "Platform", "#6a4a2e", "boards")
        self.part("lift", "Lift cage", "#c8a050", "metal")
        self.part("lamp", "Beacon", "#ff5040", "smooth", glow=True)
        self.part("envelope", "Airship's envelope", "#c8b89a", "woven")
        self.part("bands", "Envelope's bands", "#8a6a4a", "woven")
        self.part("fins", "Fins", "#8a2a2a", "woven")
        self.part("gondola", "Gondola", "#6a4a2e", "boards")
        self.part("windows", "Gondola's windows", "#e8c890", "panes", glow=True)
        self.part("brass", "Propellers and fittings", "#c8a050", "metal")
        self.part("foundation", "Footings", "#8e8a82", "stone_blocks")
        legs = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                legs.append(((sx * 4.5, sy * 4.5, 0.0), (sx * 1.3, sy * 1.3, Z)))
                self.add("foundation", box(sx * 4.5 - 0.8, sx * 4.5 + 0.8, sy * 4.5 - 0.8, sy * 4.5 + 0.8, -0.6, 0.6))
        for a, c in legs:
            lattice(self, "lattice", [a, c], r=0.22)
        lv = lambda i, t: tuple(np.array(legs[i][0]) + (np.array(legs[i][1]) - np.array(legs[i][0])) * t)  # noqa
        order = [0, 1, 3, 2]
        ts = np.linspace(0, 1, 7)
        for k in range(4):
            i, j = order[k], order[(k + 1) % 4]
            for t in ts[1:]:
                lattice(self, "lattice", [lv(i, t), lv(j, t)], r=0.1)
            for t0, t1 in zip(ts, ts[1:]):
                lattice(self, "lattice", [lv(i, t0), lv(j, t1)], r=0.05)
                lattice(self, "lattice", [lv(j, t0), lv(i, t1)], r=0.05)
        # the platform at the top, its railings; the mooring head; the beacon
        self.add("deck", box(-2.6, 2.6, -2.6, 2.6, Z, Z + 0.25))
        for (x0, y0), (x1, y1) in (((-2.6, -2.6), (2.6, -2.6)), ((2.6, -2.6), (2.6, 2.6)), ((2.6, 2.6), (-2.6, 2.6)),
                                   ((-2.6, 2.6), (-2.6, -2.6))):
            railing(self, "lattice", x0, y0, x1, y1, Z + 0.25, 1.0, gap=0.3)
        self.add("lattice", kit.cylinder(0, 0, 0.6, 0.45, Z + 0.25, Z + 3.4, seg=10))
        self.add("brass", kit.cylinder(0, 0, 0.75, 0.75, Z + 3.4, Z + 3.7, seg=12))
        self.add("brass", kit.cone(0, 0, 0.6, Z + 3.7, 0.8, seg=12))
        self.add("lamp", kit.cylinder(0, 0, 0.18, 0.18, Z + 4.5, Z + 4.9, seg=8))
        # the lift up the middle in its cage, at the half-way platform
        self.add("lattice", box(-0.9, 0.9, -0.9, 0.9, Z * 0.5 - 0.15, Z * 0.5))
        self.add("lift", box(-0.7, 0.7, -0.7, 0.7, Z * 0.5, Z * 0.5 + 2.2))
        for x in (-0.7, 0.7):
            lattice(self, "lattice", [(x, 0, 0.6), (x, 0, Z)], r=0.06)
        # the airship moored by its nose, lying off downwind: its envelope, bands, fins, gondola, propellers
        Lh, R, cy, cz = 19.0, 5.6, 0.0 + 1.6 + 19.0, Z + 2.6
        prof = []
        for t in np.linspace(-1, 1, 17):
            r = R * math.sqrt(max(0.0, 1 - t * t)) * (1.0 - 0.18 * max(0.0, t) ** 2)
            prof.append((t * Lh, max(r, 0.05)))
        env = Mesh()
        for (z0, r0), (z1, r1) in zip(prof, prof[1:]):
            env.add(kit.cylinder(0, 0, r0, r1, z0, z1, seg=20, top=False, bottom=False))
        M = T(0, cy, cz) @ Rx(-90)
        self.add("envelope", env.moved(M))
        for t in (-0.6, -0.2, 0.2, 0.6):
            r = R * math.sqrt(1 - t * t) * (1.0 - 0.18 * max(0.0, t) ** 2)
            self.add("bands", kit.cylinder(0, 0, r + 0.05, r + 0.05, t * Lh - 0.25, t * Lh + 0.25, seg=20,
                                           top=False, bottom=False).moved(M))
        for a in (0, 90, 180, 270):
            fin = kit.extrude([(0.0, 0.0), (5.5, 0.0), (5.5, 1.0), (1.0, 3.2)], (0, 1, 0), (0, 0, 1), (0, 0, 0),
                              -0.08, 0.08)
            self.add("fins", fin.moved(T(0, cy + Lh * 0.62, cz) @ Ry(a) @ T(0, 0, R * 0.55)))
        gy0, gy1, gz = cy - 4.0, cy + 3.0, cz - R - 1.6
        self.add("gondola", box(-1.1, 1.1, gy0, gy1, gz, gz + 1.5))
        self.add("gondola", box(-0.9, 0.9, gy0 - 0.8, gy0, gz + 0.2, gz + 1.3))
        for s in (-1, 1):
            for k in range(5):
                y = gy0 + 0.8 + k * 1.3
                self.add("windows", box(s * 1.1 - 0.02, s * 1.1 + 0.02, y - 0.4, y + 0.4, gz + 0.7, gz + 1.3))
            for y in (gy0 + 0.5, gy1 - 0.5):
                lattice(self, "lattice", [(s * 1.0, y, gz + 1.5), (s * 1.6, y, cz - R * 0.85)], r=0.05)
            px = s * 2.6
            lattice(self, "lattice", [(s * 1.1, gy1 - 0.6, gz + 0.8), (px, gy1 - 0.6, gz + 0.8)], r=0.08)
            self.add("brass", kit.cylinder(px, gy1 - 0.6, 0.25, 0.25, gz + 0.55, gz + 1.05, seg=8).moved(
                T(px, gy1 - 0.6, gz + 0.8) @ Rx(90) @ T(-px, -(gy1 - 0.6), -(gz + 0.8))))
            for k in range(3):
                blade = box(-0.12, 0.12, -0.04, 0.04, 0.0, 1.3).moved(T(px, gy1 - 0.0, gz + 0.8) @ Ry(120 * k))
                self.add("brass", blade)
        lattice(self, "lattice", [(0, 1.0, Z + 3.0), (0, cy - Lh + 0.4, cz)], r=0.08)
        self.footprint = [["circle", sx * 4.5, sy * 4.5, 0.85] for sx in (-1, 1) for sy in (-1, 1)]
        self.footprint += [["box", 0, 0, 1.6, 1.6]]
        self.door = None


@register
class Foundry(CityBuilding):
    key, label = "ironworks", "Ironworks foundry"

    def build(self):
        W, D, H = 18.0, 14.0, 7.0
        yf = -D / 2
        self.part("walls", "Front and back walls", "#7a3e2e", "brick")
        self.part("side_walls", "Side walls", "#7a3e2e", "brick")
        self.part("bands", "Brick dressings", "#a86a48", "brick")
        self.part("roof", "Roof", "#3e4458", "slate")
        self.part("glass", "North lights", "#e8a860", "panes", glow=True)
        self.part("trim", "Frames", "#2e3a40", "smooth")
        self.part("door", "Doors", "#3a3a3a", "riveted")
        self.part("fire", "Furnace glow", "#ff8a30", "smooth", glow="always")
        self.part("windows", "Windows", "#e8a860", "panes", glow=True)
        self.part("chimney", "Chimneys", "#6e3a2c", "brick")
        self.part("iron", "Ironwork", "#22282a", "metal")
        self.part("pipes", "Steam pipes", "#b87333", "metal")
        self.part("sign", "Name board", "#1e1e24", "boards")
        self.part("lettering", "Name", "#e0c060", "smooth")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        plinth(self, W, D, h=0.3)
        block(self, W, D, H)
        rim(self, "bands", W, D, H - 0.2, 0.35, 0.12)
        # the sawtooth roof: four teeth across, each a slated slope and a glazed north face
        n = 4
        tooth = D / n
        for k in range(n):
            y0 = -D / 2 + k * tooth
            y1 = y0 + tooth
            prof = [(-W / 2 - 0.2, 0), (W / 2 + 0.2, 0)]
            slope = [(y0, H), (y1, H + 3.2), (y1, H + 3.36), (y0, H + 0.16)]
            self.add("roof", kit.extrude([(y, z) for y, z in slope], (0, 1, 0), (0, 0, 1), (0, 0, 0), -W / 2 - 0.2,
                                         W / 2 + 0.2))
            self.add("glass", box(-W / 2, W / 2, y1 - 0.08, y1, H, H + 3.2))
            for x in np.linspace(-W / 2 + 1.0, W / 2 - 1.0, 9):
                self.add("trim", box(x - 0.05, x + 0.05, y1 - 0.12, y1 + 0.02, H, H + 3.2))
            self.add("side_walls", kit.extrude([(y0, H), (y1, H), (y1, H + 3.2)], (0, 1, 0), (0, 0, 1), (0, 0, 0),
                                               -W / 2, -W / 2 + 0.3))
            self.add("side_walls", kit.extrude([(y0, H), (y1, H), (y1, H + 3.2)], (0, 1, 0), (0, 0, 1), (0, 0, 0),
                                               W / 2 - 0.3, W / 2))
        # the furnace mouth glowing in its great arch, the doors either side, the works' name
        opening(self, "front", W, D, 0, arch_pts(3.6, 0.3, 4.6, seg=10), glass="fire", frame="bands", f=0.3)
        self.add("iron", kit.on_wall(box(-1.9, 1.9, -0.3, 0, 0.3, 0.6), "front", W, D, 0))
        for x in (-6.0, 6.0):
            d, fr = kit.door(2.6, 3.4)
            self.add("door", kit.on_wall(d, "front", W, D, x).moved(T(0, 0, 0.3)))
            self.add("bands", kit.on_wall(fr, "front", W, D, x).moved(T(0, 0, 0.3)))
        for x in (-3.4, 3.4, -8.2, 8.2):
            sash(self, "front", W, D, x, 1.4, w=0.9, h=2.6, frame="trim", arched=True)
        self.add("sign", box(-5.0, 5.0, yf - 0.2, yf, H - 1.4, H - 0.4))
        self.add("lettering", box(-4.5, 4.5, yf - 0.23, yf - 0.2, H - 1.25, H - 0.55))
        for side in ("left", "right"):
            storeys(self, side, W, D, [-4.5, -1.5, 1.5, 4.5], [1.4], w=1.0, h=3.0, frame="trim", arched=True)
        storeys(self, "back", W, D, [-6.0, -3.0, 0.0, 3.0, 6.0], [1.4], w=1.0, h=3.0, frame="trim", arched=True)
        # two tall chimneys, banded; the steam main along the front on brackets, a gauge on it
        for cx, cy, top in ((-6.5, 3.0, H + 15.0), (5.0, 4.5, H + 12.0)):
            self.add("chimney", box(cx - 1.0, cx + 1.0, cy - 1.0, cy + 1.0, H, H + 4.0))
            self.add("chimney", kit.cylinder(cx, cy, 0.85, 0.55, H + 4.0, top, seg=12))
            self.add("bands", kit.cylinder(cx, cy, 0.68, 0.68, top, top + 0.5, seg=12))
            for z in (H + 6.0, H + 10.0):
                self.add("iron", kit.cylinder(cx, cy, 0.85 - (z - H - 4.0) * 0.027, 0.85 - (z - H - 4.0) * 0.027, z,
                                              z + 0.18, seg=12, top=False, bottom=False))
        pipe(self, "pipes", [(-W / 2 + 0.6, yf - 0.4, H - 2.0), (W / 2 - 0.6, yf - 0.4, H - 2.0),
                             (W / 2 - 0.6, yf - 0.4, 0.3)], r=0.16)
        for x in (-7.0, -2.6, 2.6, 7.0):
            self.add("iron", box(x - 0.05, x + 0.05, yf - 0.5, yf, H - 2.25, H - 2.15))
        gauge(self, "pipes", "windows", 2.6, yf - 0.62, H - 1.55, r=0.22)
        self.footprint = [["box", 0, 0, W, D]]
        self.door = [-6.0, yf - 1.4]


@register
class WaterTower(CityBuilding):
    key, label = "water_tower", "Water tower"
    interior = False

    def build(self):
        w, Z = 5.0, 12.0
        self.part("walls", "Tower", "#8a4a36", "brick")
        self.part("bands", "Stone bands", "#d8ccb4", "ashlar")
        self.part("tank", "Tank", "#5a6a72", "riveted")
        self.part("roof", "Tank's roof", "#4e5874", "slate")
        self.part("iron", "Ladder and rails", "#22282a", "metal")
        self.part("door", "Door", "#3a4a3a", "boards")
        self.part("windows", "Windows", "#c8b070", "panes", glow=True)
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("brass", "Gauge and valves", "#c8a050", "metal")
        self.add("foundation", box(-w / 2 - 0.2, w / 2 + 0.2, -w / 2 - 0.2, w / 2 + 0.2, -0.6, 0.4))
        self.add("walls", box(-w / 2, w / 2, -w / 2, w / 2, 0.4, Z))
        for z in (4.0, 8.0):
            rim(self, "bands", w, w, z, 0.2, 0.08)
        self.add("bands", box(-w / 2 - 0.6, w / 2 + 0.6, -w / 2 - 0.6, w / 2 + 0.6, Z, Z + 0.4))
        for side in ("front", "back", "left", "right"):
            sash(self, side, w, w, 0, 5.0, w=0.7, h=2.0, frame="bands", arched=True)
            sash(self, side, w, w, 0, 9.0, w=0.7, h=1.8, frame="bands", arched=True)
        d, fr = kit.door(1.1, 2.3, arched=True)
        self.add("door", kit.on_wall(d, "front", w, w, 0).moved(T(0, 0, 0.4)))
        self.add("bands", kit.on_wall(fr, "front", w, w, 0).moved(T(0, 0, 0.4)))
        R = 3.6
        self.add("tank", kit.cylinder(0, 0, R, R, Z + 0.4, Z + 5.6, seg=24))
        for z in (Z + 1.6, Z + 3.0, Z + 4.4):
            self.add("iron", kit.cylinder(0, 0, R + 0.05, R + 0.05, z, z + 0.08, seg=24, top=False, bottom=False))
        self.add("roof", kit.cone(0, 0, R + 0.3, Z + 5.6, 2.2, seg=24))
        self.add("iron", kit.cylinder(0, 0, 0.08, 0.08, Z + 7.8, Z + 8.8, seg=6))
        self.add("iron", box(-0.6, 0.6, -0.03, 0.03, Z + 8.5, Z + 8.6))
        for x in (-0.25, 0.25):
            self.add("iron", box(x - 0.03, x + 0.03, -R - 0.25, -R - 0.19, Z + 0.4, Z + 5.8))
        for k in range(18):
            z = Z + 0.6 + k * 0.29
            self.add("iron", box(-0.25, 0.25, -R - 0.24, -R - 0.2, z, z + 0.04))
        for k in range(24):
            a = 2 * math.pi * k / 24
            self.add("iron", box(-0.02, 0.02, -0.02, 0.02, Z + 0.4, Z + 1.3).moved(
                T((R + 0.55) * math.cos(a), (R + 0.55) * math.sin(a), 0)))
        self.add("iron", kit.cylinder(0, 0, R + 0.57, R + 0.57, Z + 1.25, Z + 1.32, seg=24, top=False, bottom=False))
        gauge(self, "brass", "windows", 1.4, -R - 0.02, Z + 2.4, r=0.3)
        pipe(self, "brass", [(w / 2 + 0.2, 1.4, Z + 0.4), (w / 2 + 0.2, 1.4, 0.4)], r=0.14)
        self.add("brass", kit.cylinder(w / 2 + 0.2, 1.4, 0.3, 0.3, 2.0, 2.3, seg=8))
        self.footprint = [["box", 0, 0, w + 0.4, w + 0.4]]
        self.door = [0.0, -w / 2 - 1.0]


def deck_steps(b, x0, x1, y0, y1, top_at, n):
    """A walkable deck from y0 to y1, n steps along it, each step's top what top_at(y) says at its middle."""
    for i in range(n):
        a = y0 + (y1 - y0) * i / n
        c = y0 + (y1 - y0) * (i + 1) / n
        b.step(x0, x1, a, c, round(top_at((a + c) / 2), 3))


def deck_slab(b, part, x0, x1, y0, y1, top_at, n, thick=0.6):
    """The deck's slab itself, following top_at(y), n pieces along y."""
    ys = np.linspace(y0, y1, n + 1)
    for a, c in zip(ys, ys[1:]):
        za, zc = top_at(a), top_at(c)
        prof = [(a, za - thick), (c, zc - thick), (c, zc), (a, za)]
        b.add(part, kit.extrude(prof, (0, 1, 0), (0, 0, 1), (0, 0, 0), x0, x1))


# ------------------------------------------------------------------ bridges, the market, the park

@register
class IronBridge(CityBuilding):
    key, label = "iron_bridge", "Iron arch bridge"
    interior = False
    spans = True

    def build(self):
        L, Wd, RISE = 44.0, 10.0, 1.4
        self.part("road", "Roadway", "#5a5a5e", "cobble")
        self.part("pavement", "Pavements", "#9a948a", "flagstones")
        self.part("arches", "Iron arches", "#3a5a4a", "riveted")
        self.part("spandrels", "Spandrel rings", "#4a6a5a", "metal")
        self.part("piers", "Piers and abutments", "#8e8a82", "stone_blocks")
        self.part("dressing", "Cutwaters and copings", "#b4ae9e", "ashlar")
        self.part("railings", "Parapet", "#2a3a34", "metal")
        self.part("lamps", "Lamps", "#ffd890", "smooth", glow=True)
        self.part("gilt", "Gilding", "#d8b050", "metal")
        top = lambda y: 0.18 + RISE * math.cos(math.pi * y / L) ** 2  # noqa: E731   (0.18: stepped up onto from the bank)
        deck_slab(self, "road", -3.0, 3.0, -L / 2, L / 2, top, 22)
        for s in (-1, 1):
            xa, xb = sorted((s * 3.0, s * Wd / 2))
            deck_slab(self, "pavement", xa, xb, -L / 2, L / 2, lambda y: top(y) + 0.15, 22, thick=0.75)
        deck_steps(self, -Wd / 2 + 0.3, Wd / 2 - 0.3, -L / 2, L / 2, top, 44)
        # the abutments at either end, three spans between two piers in the river
        for y in (-L / 2, L / 2):
            self.add("piers", box(-Wd / 2 - 0.6, Wd / 2 + 0.6, y - 2.0, y + 2.0, -6.0, 0.25))
        piers = (-L / 6, L / 6)
        for y in piers:
            self.add("piers", box(-Wd / 2 - 0.3, Wd / 2 + 0.3, y - 1.2, y + 1.2, -6.0, top(y) - 0.9))
            for s in (-1, 1):
                self.add("dressing", kit.cylinder(s * (Wd / 2 + 0.3), y, 1.2, 1.2, -6.0, top(y) - 1.6, seg=12))
                self.add("dressing", kit.cone(s * (Wd / 2 + 0.3), y, 1.2, top(y) - 1.6, 1.0, seg=12))
        # the cast-iron arches under each span, rings in their spandrels
        spans = [(-L / 2 + 2.0, piers[0] - 1.2), (piers[0] + 1.2, piers[1] - 1.2), (piers[1] + 1.2, L / 2 - 2.0)]
        for x in (-4.2, -1.4, 1.4, 4.2):
            for ya, yb in spans:
                half = (yb - ya) / 2
                mid = (ya + yb) / 2
                zs = -2.2
                crown = top(mid) - 0.7
                for t, prof in arch_band(half, zs, crown - zs, 0.55, n=14):
                    pr = [(mid + p[0], p[1]) for p in prof]
                    self.add("arches", kit.extrude(pr, (0, 1, 0), (0, 0, 1), (x, 0, 0), -0.15, 0.15))
                for k in range(1, 5):
                    yy = mid - half + k * 2 * half / 5
                    arch_z = zs + (crown - zs) * math.sqrt(max(0.0, 1 - ((yy - mid) / half) ** 2))
                    gap = top(yy) - 0.7 - arch_z
                    if gap > 0.5:
                        rr = gap / 2 - 0.05
                        ring = kit.cylinder(0, 0, rr, rr, -0.08, 0.08, seg=12, top=False, bottom=False)
                        self.add("spandrels", ring.moved(T(x, yy, arch_z + gap / 2) @ Ry(90)))
        # the parapet railings, a lamp standard over each pier and abutment
        for s in (-1, 1):
            x = s * (Wd / 2 - 0.05)
            n = 22
            ys = np.linspace(-L / 2, L / 2, n + 1)
            for a, c in zip(ys, ys[1:]):
                za = top(a) + 0.15
                rm = railing_mesh(c - a, 1.1, 0.16, spikes=False)
                ang = math.degrees(math.atan2(top(c) - top(a), c - a))
                self.add("railings", rm.moved(T(x, a, za) @ Rz(90) @ Ry(-ang)))
            for y in (-L / 2 + 0.6, piers[0], piers[1], L / 2 - 0.6):
                lamp_post(self, x, y, z=top(y) + 0.15, h=3.6, post="railings", glass="lamps", arms=2)
                self.add("gilt", kit.cylinder(x, y, 0.06, 0.03, top(y) + 4.4, top(y) + 4.75, seg=6))
        self.footprint = [["box", s * (Wd / 2 - 0.05), 0, 0.3, L] for s in (-1, 1)]
        self.door = None


@register
class TowerBridge(CityBuilding):
    key, label = "tower_bridge", "Bascule bridge with towers"
    interior = False
    spans = True

    def build(self):
        L, Rw, TY = 72.0, 7.0, 13.0
        self.part("stone", "Towers", "#d6ccb6", "ashlar")
        self.part("dressing", "Dressings", "#a49a88", "ashlar")
        self.part("roof", "Spires", "#3e4a5a", "slate")
        self.part("road", "Roadway", "#5a5a5e", "cobble")
        self.part("pavement", "Pavements", "#9a948a", "flagstones")
        self.part("iron", "Ironwork", "#4a6a8a", "riveted")
        self.part("white", "Girders", "#e8e8ec", "riveted")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("trim", "Window frames", "#6a6458", "smooth")
        self.part("gilt", "Gilding", "#d8b050", "metal")
        self.part("lamps", "Lamps", "#ffd890", "smooth", glow=True)
        self.part("railings", "Railings", "#22282a", "metal")
        self.part("piers", "Piers", "#8e8a82", "stone_blocks")
        Z0 = 1.8
        top = lambda y: (0.18 + (Z0 - 0.18) * min(1.0, (L / 2 - abs(y)) / (L / 2 - TY - 5.0))  # noqa: E731
                         if abs(y) > TY + 5.0 else Z0)
        # the roadway, its pavements, walkable end to end
        deck_slab(self, "road", -Rw / 2, Rw / 2, -L / 2, L / 2, top, 36, thick=0.9)
        for s in (-1, 1):
            xa, xb = sorted((s * Rw / 2, s * (Rw / 2 + 1.6)))
            deck_slab(self, "pavement", xa, xb, -L / 2, L / 2, lambda y: top(y) + 0.15, 36, thick=1.05)
        deck_steps(self, -Rw / 2 - 1.5, Rw / 2 + 1.5, -L / 2, L / 2, top, 72)
        for y in (-L / 2, L / 2):
            self.add("piers", box(-Rw / 2 - 2.4, Rw / 2 + 2.4, y - 2.0, y + 2.0, -6.0, 0.25))
        # the two towers on their piers: four corner shafts with the road between, turrets, spires
        for ty in (-TY, TY):
            self.add("piers", box(-9.0, 9.0, ty - 6.0, ty + 6.0, -6.0, 0.5))
            for s in (-1, 1):
                self.add("piers", kit.cylinder(0, ty + s * 6.0, 9.0, 9.0, -6.0, 0.5, seg=16).moved(
                    T(0, ty + s * 6.0, 0) @ np.diag([1.0, 0.45, 1.0, 1.0]) @ T(0, -(ty + s * 6.0), 0)))
            for sx in (-1, 1):
                at = At(self, T(sx * (Rw / 2 + 1.6 + 1.9), ty, 0))
                at.add("stone", box(-1.9, 1.9, -4.6, 4.6, 0.5, 30.0))
                for z in (Z0 + 3.4, 14.0, 22.0):
                    rim(at, "dressing", 3.8, 9.2, z, 0.3, 0.1)
                for side in ("left", "right"):
                    for a in (-2.6, 0.0, 2.6):
                        sash(at, side, 3.8, 9.2, a, 8.0, w=0.8, h=3.6, frame="trim", pointed=True)
                        sash(at, side, 3.8, 9.2, a, 16.0, w=0.8, h=3.6, frame="trim", pointed=True)
                for side in ("front", "back"):
                    sash(at, side, 3.8, 9.2, 0, 8.0, w=0.8, h=3.6, frame="trim", pointed=True)
                    sash(at, side, 3.8, 9.2, 0, 16.0, w=0.8, h=3.6, frame="trim", pointed=True)
            # the arch over the road between the shafts, the tower's upper storeys over it
            at = At(self, T(0, ty, 0))
            span = Rw + 3.2
            for t, prof in arch_band(span / 2, Z0 + 4.6, 2.4, 0.9, n=12):
                at.add("dressing", kit.extrude(prof, (1, 0, 0), (0, 0, 1), (0, -4.6, 0), -0.0, -9.2))
            at.add("stone", box(-span / 2, span / 2, -4.6, 4.6, Z0 + 7.0, 30.0))
            for side in ("front", "back"):
                for x in (-2.4, 0.0, 2.4):
                    sash(at, side, span, 9.2, x, 12.0, w=1.0, h=4.0, frame="trim", pointed=True)
                    sash(at, side, span, 9.2, x, 20.0, w=1.0, h=4.0, frame="trim", pointed=True)
            TW = span + 7.6
            rim(at, "dressing", TW, 9.6, 30.0, 0.6, 0.15)
            at.add("roof", kit.pyramid(-TW / 2 + 1.0, TW / 2 - 1.0, -3.8, 3.8, 30.6, 7.0))
            for sx in (-1, 1):
                for sy in (-1, 1):
                    cx, cy = sx * (TW / 2 - 0.6), sy * 4.2
                    at.add("stone", kit.cylinder(cx, cy, 1.0, 1.0, Z0 + 3.0, 32.5, seg=8, phase=math.pi / 8))
                    at.add("dressing", kit.cylinder(cx, cy, 1.15, 1.15, 32.5, 33.0, seg=8, phase=math.pi / 8))
                    spire(at, "roof", cx, cy, 1.15, 33.0, 4.6)
                    at.add("gilt", kit.cylinder(cx, cy, 0.06, 0.06, 37.4, 38.4, seg=6))
            spire(at, "roof", 0, 0, 1.5, 37.5, 5.0)
            at.add("gilt", kit.cylinder(0, 0, 0.08, 0.08, 42.4, 43.8, seg=6))
            at.add("gilt", box(-0.5, 0.5, -0.03, 0.03, 43.3, 43.4))
            for sx in (-1, 1):
                for sy in (-1, 1):
                    pinnacle(at, "dressing", sx * (TW / 2 - 2.2), sy * 3.6, 30.6, s=0.5, h=2.4)
        # the high walkways between the towers: lattice girders, painted
        for s in (-1, 1):
            x = s * 2.8
            iron_truss(self, "white", -TY + 4.6, TY - 4.6, x, 26.0, 29.0, n=10, r=0.18)
        for y in np.linspace(-TY + 4.6, TY - 4.6, 7):
            lattice(self, "iron", [(-2.8, y, 26.0), (2.8, y, 26.0)], r=0.12)
            lattice(self, "iron", [(-2.8, y, 29.0), (2.8, y, 29.0)], r=0.12)
        self.add("iron", box(-2.8, 2.8, -TY + 4.6, TY - 4.6, 25.9, 26.1))
        # the bascules' iron sides on the middle span; the chains of the side spans down to the banks
        for s in (-1, 1):
            x = s * (Rw / 2 + 0.05)
            iron_truss(self, "iron", -TY + 4.6, TY - 4.6, x, Z0 - 0.9, Z0 + 1.2, n=8, r=0.1)
        for sy in (-1, 1):
            for sx in (-1, 1):
                x = sx * (Rw / 2 + 1.7)
                y0, y1 = sy * (TY + 4.6), sy * (L / 2 - 2.0)
                pts = []
                for t in np.linspace(0, 1, 11):
                    y = y0 + (y1 - y0) * t
                    z = 22.0 + (top(y1) + 1.4 - 22.0) * t - 8.0 * math.sin(math.pi * t) * 0.6
                    pts.append((x, y, z))
                lattice(self, "white", pts, r=0.22)
                for (px, py, pz) in pts[1:-1]:
                    lattice(self, "iron", [(px, py, pz), (px, py, top(py) + 0.2)], r=0.05)
                self.add("dressing", box(x - 0.5, x + 0.5, y1 - 0.5, y1 + 0.5, 0.25, top(y1) + 1.8))
        # railings and lamps along the pavements
        for s in (-1, 1):
            x = s * (Rw / 2 + 1.55)
            for ya, yb in ((-L / 2, -TY - 4.6), (TY + 4.6, L / 2), (-TY + 4.6, TY - 4.6)):
                ys = np.linspace(ya, yb, 9)
                for a, c in zip(ys, ys[1:]):
                    ang = math.degrees(math.atan2(top(c) - top(a), c - a))
                    self.add("railings", railing_mesh(c - a, 1.1, 0.16, spikes=False).moved(
                        T(x, a, top(a) + 0.15) @ Rz(90) @ Ry(-ang)))
            for y in (-L / 2 + 2.5, -TY - 7.0, TY + 7.0, L / 2 - 2.5, 0.0):
                lamp_post(self, x, y, z=top(y) + 0.15, h=3.4, post="railings", glass="lamps")
        self.footprint = []
        for ty in (-TY, TY):
            for sx in (-1, 1):
                self.footprint.append(["box", sx * (Rw / 2 + 1.6 + 1.9), ty, 3.8, 9.2])
        for s in (-1, 1):
            for ya, yb in ((-L / 2, -TY - 4.6), (TY + 4.6, L / 2), (-TY + 4.6, TY - 4.6)):
                self.footprint.append(["box", s * (Rw / 2 + 1.55), (ya + yb) / 2, 0.3, abs(yb - ya)])
        self.door = None


@register
class CoveredMarket(CityBuilding):
    key, label = "covered_market", "Covered market arcade"
    interior = False

    def build(self):
        W, D, H, ST = 16.0, 30.0, 7.0, 6.0
        self.part("walls", "Walls", "#e8dcc0", "ashlar")
        self.part("dressing", "Cornices", "#d0c2a2", "ashlar")
        self.part("shopfront", "Shop fronts", "#6a1e22", "boards")
        self.part("windows", "Shop windows", "#e8c890", "panes", glow=True)
        self.part("glass", "Glass roof", "#a8c8d0", "panes")
        self.part("iron", "Ironwork", "#3a4a3a", "metal")
        self.part("roof", "Roofs", "#4e5874", "slate")
        self.part("floor", "Floor", "#8a8a8e", "flagstones")
        self.part("sign", "Fascias", "#1e2e26", "boards")
        self.part("lettering", "Names", "#e0c060", "smooth")
        self.part("door", "Doors", "#3a2a1a", "boards")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("gilt", "Gilding", "#d8b050", "metal")
        self.part("lamps", "Lamps", "#ffd890", "smooth", glow=True)
        P = (W - ST) / 2          # each row of shops' depth
        self.add("floor", box(-ST / 2, ST / 2, -D / 2, D / 2, -0.3, 0.12))
        # the two rows of shops facing each other across the arcade
        for s in (-1, 1):
            x0, x1 = sorted((s * ST / 2, s * W / 2))
            at = At(self, T((x0 + x1) / 2, 0, 0))
            at.add("foundation", box(-P / 2 - 0.1, P / 2 + 0.1, -D / 2 - 0.1, D / 2 + 0.1, -0.6, 0.3))
            block(at, P, D, H, walls="walls", sides="walls")
            rim(at, "dressing", P, D, H - 0.2, 0.4, 0.25)
            rim(at, "dressing", P, D, 3.6, 0.25, 0.06)
            at.add("roof", kit.gable_roof(D, P, H + 0.2, 26, over=0.3, gable_over=0.2)[0].moved(Rz(90)))
            inner = "left" if s > 0 else "right"
            outer = "right" if s > 0 else "left"
            for k in range(6):
                a = -D / 2 + 2.5 + k * 5.0
                along = a if inner == "right" else -a
                shopfront(At(self, kit_wall_matrix(inner, P, D, along, (x0 + x1) / 2)), 4.4, 0.0, 0, 4.2, z0=0.3,
                          h=2.6, frame="shopfront", door_part="door", door_at=1.2)
                fascia(At(self, kit_wall_matrix(inner, P, D, along, (x0 + x1) / 2)), 4.4, 0.0, 3.05, h=0.5, w=4.2)
                sash(at, inner, P, D, along, 4.2, w=1.0, h=1.8, frame="iron")
                sash(at, outer, P, D, -along, 1.2, w=1.0, h=1.8, frame="iron")
                sash(at, outer, P, D, -along, 4.2, w=1.0, h=1.8, frame="iron")
        # the iron-and-glass roof over the arcade on its arched ribs, lamps hung from them
        for t, prof in arch_band(ST / 2 + 0.3, H + 0.1, 3.2, 0.1, n=12):
            self.add("glass", kit.extrude(prof, (1, 0, 0), (0, 0, 1), (0, 0, 0), -D / 2 - 0.3, D / 2 + 0.3))
        for k in range(9):
            y = -D / 2 + 0.3 + k * (D - 0.6) / 8
            for t, prof in arch_band(ST / 2 + 0.2, H + 0.1, 3.1, 0.35, n=12):
                self.add("iron", kit.extrude(prof, (1, 0, 0), (0, 0, 1), (0, y, 0), -0.1, 0.1))
            lattice(self, "iron", [(-ST / 2, y, H + 0.1), (ST / 2, y, H + 0.1)], r=0.04)
            if 0 < k < 8:
                self.add("iron", box(-0.02, 0.02, y - 0.02, y + 0.02, H - 1.6, H + 0.1))
                self.add("lamps", kit.cylinder(0, y, 0.18, 0.28, H - 2.1, H - 1.6, seg=8))
        # the grand arched entrance at each end, the market's name over it
        for sy in (-1, 1):
            yy = sy * D / 2
            at = At(self, T(0, yy, 0) @ (Rz(180) if sy > 0 else np.eye(4)))
            at.add("walls", box(-W / 2, -ST / 2 + 0.6, -0.4, 0.0, 0.3, H + 3.6))
            at.add("walls", box(ST / 2 - 0.6, W / 2, -0.4, 0.0, 0.3, H + 3.6))
            for t, prof in arch_band(ST / 2 - 0.6, H - 1.6, 2.0, 0.6, n=10):
                at.add("dressing", kit.extrude(prof, (1, 0, 0), (0, 0, 1), (0, 0, 0), 0.0, 0.5))
            for x0, x1 in ((-ST / 2 + 0.6, -1.2), (1.2, ST / 2 - 0.6)):
                at.add("walls", box(x0, x1, -0.4, 0.0, H + 0.7, H + 3.6))
            at.add("walls", box(-1.2, 1.2, -0.4, 0.0, H + 0.45, H + 3.6))
            at.add("dressing", box(-W / 2 - 0.15, W / 2 + 0.15, -0.6, 0.1, H + 3.6, H + 4.1))
            pediment(at, "dressing", -W / 2 - 0.1, W / 2 + 0.1, -0.55, 0.6, H + 4.1, 2.2)
            at.add("sign", box(-3.6, 3.6, -0.5, -0.4, H + 1.6, H + 2.8))
            at.add("lettering", box(-3.2, 3.2, -0.53, -0.5, H + 1.8, H + 2.6))
            at.add("gilt", kit.cylinder(0, -0.3, 0.2, 0.2, H + 6.3, H + 6.7, seg=8))
            for x in (-W / 2 + 0.9, W / 2 - 0.9):
                column(at, "dressing", x, -0.7, 0.3, H + 3.4, r=0.35, seg=10)
        self.footprint = [["box", s * (W / 2 - P / 2), 0, P, D] for s in (-1, 1)]
        self.door = [0.0, -D / 2 - 1.5]


def kit_wall_matrix(side, W, D, along, x_mid=0.0):
    """The matrix that puts a front (built facing -y at y = 0 ... its own frame) on a W x D block's side."""
    if side == "front":
        M = T(along, -D / 2, 0)
    elif side == "back":
        M = T(-along, D / 2, 0) @ Rz(180)
    elif side == "right":
        M = T(W / 2, along, 0) @ Rz(90)
    else:
        M = T(-W / 2, -along, 0) @ Rz(-90)
    return T(x_mid, 0, 0) @ M


@register
class Bandstand(CityBuilding):
    key, label = "bandstand", "Bandstand"
    interior = False

    def build(self):
        R, Zp = 4.2, 1.2
        self.part("base", "Base", "#8a4a36", "brick")
        self.part("deck", "Floor", "#8a6038", "floorboards")
        self.part("iron", "Columns and railings", "#2e4a3a", "metal")
        self.part("roof", "Roof", "#5e9a84", "standing_seam")
        self.part("fringe", "Fringe", "#e8dcc0", "smooth")
        self.part("gilt", "Gilding", "#d8b050", "metal")
        self.part("steps", "Steps", "#9a948a", "stone_blocks")
        self.add("base", kit.cylinder(0, 0, R, R, -0.4, Zp - 0.1, seg=8, phase=math.pi / 8))
        self.add("deck", kit.cylinder(0, 0, R + 0.12, R + 0.12, Zp - 0.1, Zp, seg=8, phase=math.pi / 8))
        s = R * math.cos(math.pi / 8) * 0.98
        self.step(-s, s, -s * 0.42, s * 0.42, Zp)
        self.step(-s * 0.42, s * 0.42, -s, s, Zp)
        self.step(-s * 0.75, s * 0.75, -s * 0.75, s * 0.75, Zp)
        for k in range(4):
            y0 = -s - 0.32 * (k + 1)
            self.add("steps", box(-1.0, 1.0, y0, -s + 0.1, -0.3, Zp - 0.3 * (k + 1)))
            self.step(-1.0, 1.0, y0, y0 + 0.32, Zp - 0.3 * (k + 1))
        corners = [(R * math.cos(math.pi / 8 + k * math.pi / 4), R * math.sin(math.pi / 8 + k * math.pi / 4))
                   for k in range(8)]
        for i, (x, y) in enumerate(corners):
            self.add("iron", kit.cylinder(x * 0.95, y * 0.95, 0.09, 0.07, Zp, Zp + 3.0, seg=8))
            self.add("gilt", kit.cylinder(x * 0.95, y * 0.95, 0.15, 0.15, Zp + 2.9, Zp + 3.1, seg=8))
            nx, ny = corners[(i + 1) % 8]
            if abs((x + nx) / 2) < 0.6 and (y + ny) / 2 < 0:
                continue                                           # the way in, up the steps
            railing(self, "iron", x * 0.95, y * 0.95, nx * 0.95, ny * 0.95, Zp, 0.9, gap=0.14)
            # a scalloped fringe of iron lace under the eaves
            for t in np.linspace(0.08, 0.92, 5):
                px, py = x + (nx - x) * t, y + (ny - y) * t
                self.add("fringe", kit.cone(px * 0.97, py * 0.97, 0.18, Zp + 3.0, -0.3, seg=6))
        self.add("fringe", kit.cylinder(0, 0, R * 1.0, R * 1.0, Zp + 3.0, Zp + 3.2, seg=8, phase=math.pi / 8,
                                        top=False, bottom=False))
        # the ogee roof swelling and sweeping up to a finial
        prof = [(R + 0.4, Zp + 3.2), (R * 0.85, Zp + 3.8), (R * 0.45, Zp + 4.6), (R * 0.25, Zp + 5.4),
                (R * 0.12, Zp + 6.0), (0.05, Zp + 6.4)]
        for (r0, z0), (r1, z1) in zip(prof, prof[1:]):
            self.add("roof", kit.cylinder(0, 0, r0, r1, z0, z1, seg=8, phase=math.pi / 8, top=False, bottom=False))
        self.add("roof", kit.cylinder(0, 0, R + 0.4, R + 0.4, Zp + 3.15, Zp + 3.2, seg=8, phase=math.pi / 8))
        self.add("gilt", kit.cylinder(0, 0, 0.05, 0.05, Zp + 6.3, Zp + 7.4, seg=6))
        self.add("gilt", dome(0, 0, 0.2, Zp + 6.9, 0.2, seg=8, rings=3))
        self.add("gilt", dome(0, 0, 0.2, Zp + 6.9, -0.2, seg=8, rings=3))
        self.footprint = [["circle", x * 0.95, y * 0.95, 0.12] for x, y in corners]
        self.door = None


@register
class PalmHouse(CityBuilding):
    key, label = "palm_house", "Palm house"
    interior = False

    def build(self):
        self.part("glass", "Glass", "#a8d8c8", "panes")
        self.part("ribs", "White ironwork", "#e8ece8", "metal")
        self.part("plinth", "Plinth", "#a49a88", "stone_blocks")
        self.part("palms", "Palms", "#3a7a3a", "smooth")
        self.part("trunks", "Trunks", "#7a5a3a", "timber")
        self.part("door", "Doors", "#e8ece8", "boards")
        self.part("gilt", "Gilding", "#d8b050", "metal")
        # a tall middle house and a lower wing either side, each a curved glass vault on a low wall
        houses = [(0.0, 12.0, 16.0, 5.0, 7.0), (-14.0, 16.0, 10.0, 3.0, 4.0), (14.0, 16.0, 10.0, 3.0, 4.0)]
        for cx, Wd, Dd, wall, rise in houses:
            at = At(self, T(cx, 0, 0))
            at.add("plinth", box(-Wd / 2 - 0.2, Wd / 2 + 0.2, -Dd / 2 - 0.2, Dd / 2 + 0.2, -0.6, 0.8))
            at.add("glass", box(-Wd / 2, Wd / 2, -Dd / 2, Dd / 2, 0.8, wall, skip=("bottom", "top")))
            for x in np.linspace(-Wd / 2, Wd / 2, int(Wd / 1.5) + 1):
                for y in (-Dd / 2 - 0.04, Dd / 2 + 0.04):
                    at.add("ribs", box(x - 0.06, x + 0.06, y - 0.05, y + 0.05, 0.8, wall))
            for y in np.linspace(-Dd / 2, Dd / 2, int(Dd / 1.5) + 1):
                for x in (-Wd / 2 - 0.04, Wd / 2 + 0.04):
                    at.add("ribs", box(x - 0.05, x + 0.05, y - 0.06, y + 0.06, 0.8, wall))
            for t, prof in arch_band(Dd / 2, wall, rise, 0.06, n=14):
                pr = [(p[0], p[1]) for p in prof]
                at.add("glass", kit.extrude(pr, (0, 1, 0), (0, 0, 1), (0, 0, 0), -Wd / 2, Wd / 2))
            for x in np.linspace(-Wd / 2, Wd / 2, int(Wd / 1.5) + 1):
                for t, prof in arch_band(Dd / 2 + 0.05, wall, rise + 0.05, 0.18, n=14):
                    at.add("ribs", kit.extrude(prof, (0, 1, 0), (0, 0, 1), (x, 0, 0), -0.06, 0.06))
            # the vault's ends: glass quarter-spheres made of slices
            for s in (-1, 1):
                for k in range(6):
                    t0, t1 = k / 6 * math.pi / 2, (k + 1) / 6 * math.pi / 2
                    r0, r1 = math.cos(t0), math.cos(t1)
                    z0, z1 = wall + rise * math.sin(t0), wall + rise * math.sin(t1)
                    m = kit.cylinder(0, 0, Dd / 2 * r0, Dd / 2 * r1, z0, z1, seg=14, top=False, bottom=False)
                    m = m.moved(np.diag([min(2.4, Wd * 0.2) / (Dd / 2), 1.0, 1.0, 1.0]))
                    keep = Mesh()
                    for f in m.f:
                        P = [m.v[i] for i in f]
                        if all(p[0] >= -1e-6 for p in P):
                            keep.poly([(s * p[0] + s * Wd / 2, p[1], p[2]) for p in P][::(1 if s > 0 else -1)])
                    at.add("glass", keep)
        # the lantern along the middle house's crown, a gilt finial at each end
        self.add("glass", box(-5.0, 5.0, -1.0, 1.0, 11.9, 13.0))
        self.add("ribs", kit.gable_roof(10.4, 2.4, 13.0, 30, over=0.1, gable_over=0.1)[0])
        for x in (-5.2, 5.2):
            self.add("gilt", kit.cylinder(x, 0, 0.12, 0.05, 13.0, 14.2, seg=8))
        # the palms inside, seen through the glass
        rng = np.random.default_rng(7)
        for cx, Wd, Dd, wall, rise in houses:
            for k in range(5 if cx == 0 else 3):
                px, py = cx + rng.uniform(-Wd / 2 + 1.5, Wd / 2 - 1.5), rng.uniform(-Dd / 2 + 1.5, Dd / 2 - 1.5)
                h = wall + rise - 1.5 - rng.uniform(0, 2.0)
                self.add("trunks", kit.cylinder(px, py, 0.22, 0.14, 0.8, h, seg=6))
                for a in range(7):
                    ang = a * 360 / 7 + rng.uniform(0, 30)
                    frond = kit.extrude([(0, 0), (2.2, -0.6), (2.4, -0.9), (0.2, 0.15)], (1, 0, 0), (0, 0, 1),
                                        (0, 0, 0), -0.35, 0.35)
                    self.add("palms", frond.moved(T(px, py, h) @ Rz(ang)))
        for side_y in (-8.0,):
            d, fr = kit.door(1.8, 2.6, arched=True)
            self.add("door", d.moved(T(0, side_y - 0.05, 0.8)))
            self.add("ribs", fr.moved(T(0, side_y - 0.05, 0.8)))
        self.footprint = [["box", 0, 0, 12.4, 16.4], ["box", -14.0, 0, 16.4, 10.4], ["box", 14.0, 0, 16.4, 10.4]]
        self.door = [0.0, -9.5]


@register
class Brewery(CityBuilding):
    key, label = "brewery", "Tower brewery"

    def build(self):
        W, D, H = 12.0, 10.0, 16.0
        yf = -D / 2
        self.part("walls", "Front and back walls", "#8a4a36", "brick")
        self.part("side_walls", "Side walls", "#8a4a36", "brick")
        self.part("bands", "Brick dressings", "#c88a5a", "brick")
        self.part("roof", "Roof", "#4e5874", "slate")
        self.part("cowl", "Kiln cowls", "#e8e4dc", "boards")
        self.part("trim", "Window frames", "#efe8da", "smooth")
        self.part("door", "Doors", "#3a5a2a", "boards")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("copper", "Copper vats", "#b87333", "standing_seam")
        self.part("barrels", "Barrels", "#8a6038", "boards")
        self.part("hoops", "Hoops and iron", "#3a3a40", "metal")
        self.part("sign", "Name board", "#3a1e12", "boards")
        self.part("lettering", "Name", "#e0c060", "smooth")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("chimney", "Chimney", "#7a3e2e", "brick")
        plinth(self, W, D, h=0.5)
        block(self, W, D, H)
        for z in (4.2, 8.2, 12.2):
            rim(self, "bands", W, D, z, 0.2, 0.06)
        rim(self, "bands", W, D, H - 0.2, 0.4, 0.25)
        zr = gable_roof(self, W, D, H + 0.2, 36, over=0.35, gable_over=0.3, ends="side_walls")
        # the malt kiln's two pyramid cowls, white boarded, a vane on each
        for x in (-3.0, 3.0):
            self.add("roof", kit.pyramid(x - 1.8, x + 1.8, -1.8, 1.8, zr - 1.4, 3.0))
            self.add("cowl", box(x - 0.6, x + 0.6, -0.6, 0.6, zr + 1.2, zr + 2.4))
            self.add("cowl", kit.pyramid(x - 0.9, x + 0.9, -0.9, 0.9, zr + 2.4, 1.0))
            self.add("hoops", box(x - 0.03, x + 0.03, -0.03, 0.03, zr + 3.4, zr + 4.2))
            self.add("hoops", box(x - 0.03, x + 0.45, -0.02, 0.02, zr + 3.9, zr + 4.15))
        # its windows, its great doors, a copper in the bow of glass on the side
        for z in (1.4, 5.0, 9.0, 13.0):
            storeys(self, "front", W, D, [-4.0, -1.5, 1.5, 4.0] if z > 2 else [-4.0, 4.0], [z], w=0.9,
                    h=2.0 if z < 13 else 1.6, frame="trim", arched=True)
        d, fr = kit.door(2.6, 3.0, arched=True)
        self.add("door", kit.on_wall(d, "front", W, D, 0).moved(T(0, 0, 0.5)))
        self.add("bands", kit.on_wall(fr, "front", W, D, 0).moved(T(0, 0, 0.5)))
        self.add("sign", box(-4.6, 4.6, yf - 0.15, yf, H - 1.4, H - 0.3))
        self.add("lettering", box(-4.1, 4.1, yf - 0.18, yf - 0.15, H - 1.25, H - 0.45))
        storeys(self, "back", W, D, [-4.0, -1.5, 1.5, 4.0], [1.4, 5.0, 9.0, 13.0], w=0.9, h=1.9, frame="trim")
        storeys(self, "left", W, D, [-2.5, 0.0, 2.5], [5.0, 9.0, 13.0], w=0.9, h=1.9, frame="trim", arched=True)
        # the coppers' house on the right: low, glazed, two great copper vats showing over its wall
        x0 = W / 2
        self.add("walls", box(x0, x0 + 5.0, -D / 2 + 0.5, D / 2 - 0.5, 0.0, 3.4))
        self.add("bands", box(x0, x0 + 5.2, -D / 2 + 0.3, D / 2 - 0.3, 3.4, 3.7))
        for y in (-2.0, 2.0):
            self.add("copper", kit.cylinder(x0 + 2.5, y, 1.6, 1.6, 3.7, 5.8, seg=16))
            self.add("copper", dome(x0 + 2.5, y, 1.6, 5.8, 1.1, seg=16, rings=4))
            pipe(self, "copper", [(x0 + 2.5, y, 6.9), (x0 + 2.5, y, 7.6), (x0 + 0.2, y, 7.6)], r=0.14)
        self.add("chimney", kit.cylinder(x0 + 4.2, D / 2 - 1.2, 0.6, 0.45, 0.0, H + 4.0, seg=10))
        self.add("bands", kit.cylinder(x0 + 4.2, D / 2 - 1.2, 0.55, 0.55, H + 4.0, H + 4.4, seg=10))
        # barrels stacked in the yard in front
        def barrel(x, y, z, lying=False):
            m = kit.cylinder(0, 0, 0.36, 0.42, -0.45, 0.0, seg=12, bottom=True, top=False)
            m.add(kit.cylinder(0, 0, 0.42, 0.36, 0.0, 0.45, seg=12, bottom=False, top=True))
            hp = Mesh()
            for zz in (-0.35, 0.3):
                hp.add(kit.cylinder(0, 0, 0.415, 0.415, zz, zz + 0.06, seg=12, top=False, bottom=False))
            M = T(x, y, z) @ (Rx(90) if lying else np.eye(4))
            self.add("barrels", m.moved(M))
            self.add("hoops", hp.moved(M))
        for k, x in enumerate((-5.0, -4.15, -3.3)):
            barrel(x, yf - 1.0, 0.42, lying=True)
        for x in (-4.6, -3.75):
            barrel(x, yf - 1.0, 1.15, lying=True)
        for x in (3.6, 4.5):
            barrel(x, yf - 0.9, 0.45)
        self.footprint = [["box", 0, 0, W, D], ["box", x0 + 2.5, 0, 5.0, D - 1.0], ["box", -4.15, yf - 1.0, 2.6, 1.0],
                          ["box", 4.05, yf - 0.9, 1.8, 0.9]]
        self.door = [0.0, yf - 1.6]


@register
class CityGate(CityBuilding):
    key, label = "city_gate", "City gatehouse"
    interior = False

    def build(self):
        GW, TW, TD, H = 7.0, 6.0, 9.0, 13.0
        self.part("walls", "Walls", "#a49a88", "stone_blocks")
        self.part("dressing", "Dressed stone", "#cabea4", "ashlar")
        self.part("battlements", "Battlements", "#b4aa96", "stone_blocks")
        self.part("roof", "Roofs", "#3e4658", "slate")
        self.part("portcullis", "Portcullis", "#2e2e34", "riveted")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("trim", "Window frames", "#6a6458", "smooth")
        self.part("door", "Doors", "#4a2a1a", "boards")
        self.part("banners", "Banners", "#8a2a2a", "woven")
        self.part("gilt", "Gilding", "#d8b050", "metal")
        self.part("clock", "Clock face", "#1e2a4a", "smooth")
        self.part("hands", "Clock's hands", "#e0c060", "metal")
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        # two towers either side of the way through, a gallery over the arch between them
        for s in (-1, 1):
            cx = s * (GW / 2 + TW / 2)
            at = At(self, T(cx, 0, 0))
            at.add("foundation", box(-TW / 2 - 0.2, TW / 2 + 0.2, -TD / 2 - 0.2, TD / 2 + 0.2, -0.6, 0.4))
            at.add("walls", box(-TW / 2, TW / 2, -TD / 2, TD / 2, 0.4, H + 4.0))
            rim(at, "dressing", TW, TD, H + 4.0, 0.3, 0.2)
            for sy in (-1, 1):
                at.add("battlements", kit.straight_battlements(-TW / 2 - 0.2, TW / 2 + 0.2, -TD / 2 - 0.2, H + 4.3)
                       .moved(Rz(0 if sy < 0 else 180)))
            for sx in (-1, 1):
                at.add("battlements", kit.straight_battlements(-TD / 2, TD / 2, -TW / 2 - 0.2, H + 4.3)
                       .moved(Rz(90 * sx)))
            for side in ("front", "back"):
                sash(at, side, TW, TD, 0, 5.0, w=0.7, h=1.8, frame="trim", pointed=True)
                sash(at, side, TW, TD, 0, 10.0, w=0.9, h=2.4, frame="trim", pointed=True)
            outer = "right" if s > 0 else "left"
            sash(at, outer, TW, TD, 0, 10.0, w=0.9, h=2.4, frame="trim", pointed=True)
            d, fr = kit.door(1.1, 2.2, arched=True)
            at.add("door", kit.on_wall(d, outer, TW, TD, 0).moved(T(0, 0, 0.4)))
            at.add("dressing", kit.on_wall(fr, outer, TW, TD, 0).moved(T(0, 0, 0.4)))
            # a corner turret on the outer front corner, under a slate cone
            tx, ty = s * (TW / 2), -TD / 2
            at.add("walls", kit.cylinder(tx, ty, 1.1, 1.1, 8.0, H + 6.5, seg=10))
            at.add("dressing", kit.cone(tx, ty, 1.1, 8.0, -1.6, seg=10, bottom=False))
            at.add("roof", kit.cone(tx, ty, 1.4, H + 6.5, 3.0, seg=10))
            at.add("gilt", kit.cylinder(tx, ty, 0.05, 0.05, H + 9.4, H + 10.2, seg=6))
            for side in ("front",):
                at.add("banners", box(-1.0, 1.0, -TD / 2 - 0.12, -TD / 2 - 0.05, 6.4, 9.2))
                at.add("banners", kit.extrude([(-1.0, 6.4), (1.0, 6.4), (0.0, 5.6)], (1, 0, 0), (0, 0, 1),
                                              (0, -TD / 2 - 0.05, 0), 0, 0.07))
                at.add("gilt", box(-1.1, 1.1, -TD / 2 - 0.2, -TD / 2, 9.2, 9.32))
        # the arch through, the gallery and its battlements over it, the portcullis drawn up
        gD = TD - 1.0
        for t, prof in arch_band(GW / 2, 5.0, 2.8, 1.2, n=12):
            self.add("dressing", kit.extrude(prof, (1, 0, 0), (0, 0, 1), (0, -gD / 2, 0), -gD, 0))
        self.add("walls", box(-GW / 2, GW / 2, -gD / 2, gD / 2, 7.8, H + 1.0))
        rim(self, "dressing", GW, gD, H + 1.0, 0.3, 0.15)
        for side in ("front", "back"):
            self.add("battlements", kit.straight_battlements(-GW / 2, GW / 2, -gD / 2 - 0.15, H + 1.3)
                     .moved(Rz(0 if side == "front" else 180)))
            for x in (-1.6, 1.6):
                sash(self, side, GW, gD, x, 9.0, w=0.8, h=2.0, frame="trim", pointed=True)
        clock_face(self, "front", GW, gD, H - 1.3, R=0.9, face="clock", hands="hands", ring="gilt", hour=11)
        self.add("dressing", box(-GW / 2 + 0.1, GW / 2 - 0.1, -gD / 2 - 0.1, gD / 2 + 0.1, 7.5, 7.8))
        pm = Mesh()
        for x in np.linspace(-GW / 2 + 0.4, GW / 2 - 0.4, 9):
            pm.add(box(x - 0.07, x + 0.07, -0.07, 0.07, 6.1, 7.8))
            pm.add(kit.pyramid(x - 0.07, x + 0.07, -0.07, 0.07, 6.1, -0.25, bottom=False))
        for z in (6.4, 7.0, 7.6):
            pm.add(box(-GW / 2 + 0.3, GW / 2 - 0.3, -0.06, 0.06, z, z + 0.1))
        self.add("portcullis", pm.moved(T(0, -gD / 2 + 0.6, 0)))
        self.add("foundation", box(-GW / 2, GW / 2, -TD / 2, TD / 2, -0.3, 0.05))
        self.footprint = [["box", s * (GW / 2 + TW / 2), 0, TW, TD] for s in (-1, 1)]
        self.footprint += [["circle", s * (GW / 2 + TW), -TD / 2, 1.1] for s in (-1, 1)]
        self.door = None


# ------------------------------------------------------------------ the street's furniture

class CityProp(CityBuilding):
    interior = False


def spoked_wheel(r, w, spokes=10, hub=0.12):
    """A wheel standing in the y-z plane (its axle along x): a tyre, spokes, a hub."""
    m = Mesh()
    m.add(kit.cylinder(0, 0, r, r, -w / 2, w / 2, seg=16, top=False, bottom=False))
    m.add(kit.cylinder(0, 0, r * 0.86, r * 0.86, -w / 2, w / 2, seg=16, top=False, bottom=False))
    for i in range(spokes):
        m.add(box(-0.025, r * 0.88, -0.025, 0.025, -w * 0.2, w * 0.2).moved(Rz(360.0 * i / spokes)))
    m.add(kit.cylinder(0, 0, hub, hub, -w / 2 - 0.04, w / 2 + 0.04, seg=8))
    return m.moved(Ry(90))


@register
class PillarBox(CityProp):
    key, label = "pillar_box", "Pillar post box"

    def build(self):
        self.part("paint", "Red paint", "#b8241e", "metal")
        self.part("black", "Base and slot", "#1e1e22", "metal")
        self.part("gilt", "Royal cipher", "#e0c060", "metal")
        self.add("black", kit.cylinder(0, 0, 0.34, 0.34, 0.0, 0.12, seg=16))
        self.add("paint", kit.cylinder(0, 0, 0.3, 0.3, 0.12, 1.32, seg=16))
        self.add("paint", kit.cylinder(0, 0, 0.36, 0.36, 1.32, 1.42, seg=16))
        self.add("paint", dome(0, 0, 0.34, 1.42, 0.2, seg=16, rings=3))
        self.add("black", box(-0.13, 0.13, -0.31, -0.27, 1.12, 1.16))
        self.add("gilt", box(-0.07, 0.07, -0.305, -0.29, 0.86, 0.98))
        self.add("paint", box(-0.17, 0.17, -0.32, -0.28, 0.35, 0.8))
        self.footprint = [["circle", 0, 0, 0.36]]


@register
class PhoneKiosk(CityProp):
    key, label = "phone_kiosk", "Telephone kiosk"

    def build(self):
        s, H = 0.46, 2.45
        self.part("paint", "Red paint", "#b8241e", "metal")
        self.part("glass", "Glazing", "#c8d8e0", "panes", glow=True)
        self.part("sign", "Crown sign", "#f0ead8", "smooth", glow=True)
        self.part("base", "Base", "#6e6a64", "stone_blocks")
        self.add("base", box(-s - 0.06, s + 0.06, -s - 0.06, s + 0.06, -0.2, 0.08))
        self.add("paint", box(-s, s, -s, s, 0.08, 0.42))
        for x in (-s, s - 0.1):
            for y in (-s, s - 0.1):
                self.add("paint", box(x, x + 0.1, y, y + 0.1, 0.42, H))
        for side in ("front", "back", "left", "right"):
            g = Mesh()
            g.add(box(-s + 0.1, s - 0.1, -0.02, 0.0, 0.42, H - 0.38))
            fr = Mesh()
            for k in range(1, 8):
                z = 0.42 + k * (H - 0.8) / 8
                fr.add(box(-s + 0.1, s - 0.1, -0.035, 0.0, z - 0.015, z + 0.015))
            for x in (-0.12, 0.12):
                fr.add(box(x - 0.015, x + 0.015, -0.035, 0.0, 0.42, H - 0.38))
            self.add("glass", kit.on_wall(g, side, 2 * s, 2 * s, 0))
            self.add("paint", kit.on_wall(fr, side, 2 * s, 2 * s, 0))
            self.add("sign", kit.on_wall(box(-s + 0.12, s - 0.12, -0.03, 0.0, H - 0.32, H - 0.12), side, 2 * s, 2 * s,
                                         0))
        self.add("paint", box(-s, s, -s, s, H - 0.38, H - 0.34))
        self.add("paint", box(-s - 0.03, s + 0.03, -s - 0.03, s + 0.03, H, H + 0.08))
        self.add("paint", kit.cylinder(0, 0, s * 1.2, s * 0.3, H + 0.08, H + 0.32, seg=4, phase=math.pi / 4))
        self.footprint = [["box", 0, 0, 2 * s + 0.1, 2 * s + 0.1]]


@register
class PoliceBox(CityProp):
    key, label = "police_box", "Police box"

    def build(self):
        s, H = 0.66, 2.6
        self.part("paint", "Blue paint", "#1e3a6a", "boards")
        self.part("glass", "Windows", "#e0e8f0", "panes", glow=True)
        self.part("sign", "Sign", "#101418", "smooth")
        self.part("letters", "Lettering", "#f0f0f4", "smooth", glow=True)
        self.part("lamp", "Lamp", "#f0f4ff", "smooth", glow="always")
        self.part("base", "Base", "#6e6a64", "stone_blocks")
        self.add("base", box(-s - 0.08, s + 0.08, -s - 0.08, s + 0.08, -0.2, 0.12))
        self.add("paint", box(-s, s, -s, s, 0.12, H))
        for side in ("front", "back", "left", "right"):
            m = Mesh()
            for x in (-s * 0.5, s * 0.5):
                for k in range(4):
                    z = 0.35 + k * 0.5
                    m.add(box(x - s * 0.38, x + s * 0.38, -0.04, 0.0, z, z + 0.42))
            self.add("paint", kit.on_wall(m, side, 2 * s, 2 * s, 0))
            self.add("glass", kit.on_wall(box(-s * 0.8, s * 0.8, -0.05, -0.04, 1.9, 2.25), side, 2 * s, 2 * s, 0))
            self.add("sign", kit.on_wall(box(-s, s, -0.08, 0.0, H - 0.08, H + 0.18), side, 2 * s, 2 * s, 0))
            self.add("letters", kit.on_wall(box(-s * 0.8, s * 0.8, -0.09, -0.08, H - 0.02, H + 0.12), side, 2 * s,
                                            2 * s, 0))
        self.add("paint", box(-s - 0.06, s + 0.06, -s - 0.06, s + 0.06, H + 0.18, H + 0.26))
        self.add("paint", kit.pyramid(-s, s, -s, s, H + 0.26, 0.22))
        self.add("lamp", kit.cylinder(0, 0, 0.09, 0.09, H + 0.4, H + 0.62, seg=8))
        self.add("paint", kit.cone(0, 0, 0.12, H + 0.62, 0.08, seg=8))
        self.footprint = [["box", 0, 0, 2 * s + 0.16, 2 * s + 0.16]]


@register
class Newsstand(CityProp):
    key, label = "newsstand", "News stand"

    def build(self):
        W, D, H = 1.9, 1.2, 2.2
        self.part("paint", "Green paint", "#2e5a3a", "boards")
        self.part("papers", "Newspapers", "#e8e4d6", "smooth")
        self.part("bills", "Headline bills", "#f0d070", "smooth")
        self.part("roof", "Roof", "#3e4458", "metal")
        self.part("sign", "Name", "#e0c060", "smooth")
        self.add("paint", box(-W / 2, W / 2, -D / 2, D / 2, 0.0, 1.0))
        self.add("paint", box(-W / 2, W / 2, D / 2 - 0.15, D / 2, 1.0, H))
        for x in (-W / 2, W / 2 - 0.08):
            self.add("paint", box(x, x + 0.08, -D / 2, D / 2, 1.0, H))
        self.add("roof", box(-W / 2 - 0.15, W / 2 + 0.15, -D / 2 - 0.5, D / 2 + 0.1, H, H + 0.08))
        self.add("paint", box(-W / 2 - 0.15, W / 2 + 0.15, -D / 2 - 0.52, -D / 2 - 0.45, H - 0.3, H))
        self.add("sign", box(-W / 2 + 0.2, W / 2 - 0.2, -D / 2 - 0.54, -D / 2 - 0.52, H - 0.25, H - 0.05))
        # papers in stacks on the counter and in racks up the back
        for k, x in enumerate(np.linspace(-W / 2 + 0.3, W / 2 - 0.3, 5)):
            self.add("papers", box(x - 0.16, x + 0.16, -D / 2 + 0.05, -D / 2 + 0.45, 1.0, 1.06 + 0.04 * (k % 3)))
        for z in (1.35, 1.7):
            for x in np.linspace(-W / 2 + 0.3, W / 2 - 0.3, 4):
                self.add("papers", box(x - 0.18, x + 0.18, D / 2 - 0.2, D / 2 - 0.15, z, z + 0.28))
        for x in (-W / 2 - 0.02, W / 2 + 0.02):
            self.add("bills", box(x - 0.01, x + 0.01, -0.35, 0.35, 0.2, 0.85))
        self.add("bills", box(-0.4, 0.4, -D / 2 - 0.02, -D / 2, 0.15, 0.85))
        self.footprint = [["box", 0, 0, W, D]]


@register
class AdvertisingColumn(CityProp):
    key, label = "advertising_column", "Advertising column"

    def build(self):
        R, H = 0.6, 3.0
        self.part("paint", "Column", "#2e4a3a", "metal")
        self.part("posters", "Posters", "#e8dcc0", "plaster")
        self.part("posters2", "Bright posters", "#c84a3a", "plaster")
        self.part("gilt", "Finial", "#d8b050", "metal")
        self.add("paint", kit.cylinder(0, 0, R + 0.1, R + 0.1, 0.0, 0.35, seg=16))
        self.add("posters", kit.cylinder(0, 0, R, R, 0.35, H, seg=16, top=False, bottom=False))
        for k in range(4):
            a = 90 * k + 20
            poster = kit.cylinder(0, 0, R + 0.015, R + 0.015, 0.7 + 0.25 * (k % 2), 2.3 + 0.2 * (k % 2), seg=16,
                                  top=False, bottom=False)
            keep = Mesh()
            for f in poster.f:
                P = [poster.v[i] for i in f]
                ang = math.degrees(math.atan2(sum(p[1] for p in P), sum(p[0] for p in P))) % 360
                if (ang - a) % 360 < 50:
                    keep.poly(P)
            self.add("posters2" if k % 2 else "posters", keep)
        self.add("paint", kit.cylinder(0, 0, R + 0.12, R + 0.12, H, H + 0.15, seg=16))
        self.add("paint", dome(0, 0, R + 0.05, H + 0.15, 0.55, seg=16, rings=4, onion=0.15))
        self.add("gilt", kit.cylinder(0, 0, 0.05, 0.05, H + 0.65, H + 0.95, seg=6))
        self.add("gilt", dome(0, 0, 0.1, H + 0.95, 0.1, seg=8, rings=2))
        self.footprint = [["circle", 0, 0, R + 0.1]]


@register
class StreetClock(CityProp):
    key, label = "street_clock", "Street clock"

    def build(self):
        self.part("iron", "Post", "#1e3a2e", "metal")
        self.part("clock", "Faces", "#f4ecd2", "smooth", glow=True)
        self.part("hands", "Hands", "#1e1e24", "metal")
        self.part("gilt", "Gilding", "#d8b050", "metal")
        self.add("iron", kit.cylinder(0, 0, 0.22, 0.22, 0.0, 0.5, seg=8))
        self.add("iron", kit.cylinder(0, 0, 0.12, 0.09, 0.5, 3.6, seg=8))
        for z in (0.5, 1.8):
            self.add("gilt", kit.cylinder(0, 0, 0.15, 0.15, z, z + 0.08, seg=8))
        self.add("iron", kit.cylinder(0, 0, 0.55, 0.55, -0.16, 0.16, seg=16).moved(T(0, 0, 4.1) @ Rx(90)))
        clock_face(At(self, T(0, -0.16, 0)), "front", 0.0, 0.0, 4.1, R=0.45, face="clock", hands="hands", ring="gilt",
                   hour=2)
        clock_face(At(self, T(0, 0.16, 0)), "back", 0.0, 0.0, 4.1, R=0.45, face="clock", hands="hands", ring="gilt",
                   hour=2)
        self.add("iron", dome(0, 0, 0.2, 4.65, 0.25, seg=8, rings=3))
        self.add("gilt", kit.cylinder(0, 0, 0.04, 0.04, 4.85, 5.2, seg=6))
        self.footprint = [["circle", 0, 0, 0.22]]


@register
class CabShelter(CityProp):
    key, label = "cab_shelter", "Cabmen's shelter"

    def build(self):
        W, D, H = 4.6, 2.2, 2.4
        self.part("walls", "Walls", "#2e5a3a", "clapboard")
        self.part("trim", "Trim", "#e8e0c8", "smooth")
        self.part("roof", "Roof", "#3e4458", "shingles")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("door", "Door", "#2e5a3a", "boards")
        self.part("base", "Base", "#6e6a64", "stone_blocks")
        self.part("chimney", "Stove pipe", "#2a2a2e", "metal")
        self.add("base", box(-W / 2 - 0.1, W / 2 + 0.1, -D / 2 - 0.1, D / 2 + 0.1, -0.2, 0.2))
        block(self, W, D, H, walls="walls", sides="walls", t=0.12, z0=0.2)
        zr = gable_roof(self, W, D, H, 34, over=0.3, gable_over=0.3, ends="walls", thick=0.1)
        for side in ("front", "back"):
            storeys(self, side, W, D, [-1.4, 0.0, 1.4], [1.1], w=0.8, h=0.9, frame="trim")
        d, fr = kit.door(0.8, 1.9)
        self.add("door", kit.on_wall(d, "right", W, D, 0).moved(T(0, 0, 0.2)))
        self.add("trim", kit.on_wall(fr, "right", W, D, 0).moved(T(0, 0, 0.2)))
        self.add("trim", box(-W / 2 - 0.02, W / 2 + 0.02, -D / 2 - 0.02, D / 2 + 0.02, 0.2, 0.32))
        self.add("chimney", kit.cylinder(-1.2, 0.3, 0.1, 0.1, zr - 0.6, zr + 0.6, seg=8))
        self.add("chimney", kit.cone(-1.2, 0.3, 0.2, zr + 0.6, 0.2, seg=8))
        self.add("roof", box(-0.6, 0.6, -0.15, 0.15, zr - 0.1, zr + 0.25))
        self.footprint = [["box", 0, 0, W, D]]
        self.door = [W / 2 + 0.8, 0.0]


@register
class SteamCarriage(CityProp):
    key, label = "steam_carriage", "Steam carriage"

    def build(self):
        self.part("body", "Body", "#5a1e22", "boards")
        self.part("chassis", "Chassis", "#1e1e22", "metal")
        self.part("wheels", "Wheels", "#2a2a2e", "metal")
        self.part("brass", "Brass", "#d0a850", "metal")
        self.part("seat", "Seats", "#3a2418", "woven")
        self.part("lamp", "Lamps", "#ffe0a0", "smooth", glow=True)
        self.part("boiler", "Boiler", "#3a3a40", "riveted")
        self.add("chassis", box(-0.75, 0.75, -1.9, 1.7, 0.45, 0.6))
        for y, r in ((-1.25, 0.42), (1.1, 0.55)):
            for x in (-0.85, 0.85):
                self.add("wheels", spoked_wheel(r, 0.1).moved(T(x, y, r)))
            self.add("chassis", box(-0.85, 0.85, y - 0.03, y + 0.03, r - 0.03, r + 0.03))
        # the coachwork: a bench up front, a covered seat behind, the boiler upright at the back
        self.add("body", box(-0.7, 0.7, -1.3, 0.4, 0.6, 1.1))
        self.add("seat", box(-0.65, 0.65, -0.9, -0.3, 1.1, 1.25))
        self.add("seat", box(-0.65, 0.65, -0.35, -0.2, 1.1, 1.7))
        self.add("body", box(-0.7, 0.7, -1.9, -1.3, 0.6, 0.95))
        self.add("body", box(-0.7, 0.7, 0.2, 1.0, 0.6, 1.25))
        self.add("seat", box(-0.62, 0.62, 0.25, 0.75, 1.25, 1.38))
        for x in (-0.65, 0.65):
            for y in (0.25, 0.95):
                self.add("brass", box(x - 0.025, x + 0.025, y - 0.025, y + 0.025, 1.25, 2.2))
        self.add("body", box(-0.75, 0.75, 0.15, 1.05, 2.2, 2.28))
        self.add("boiler", kit.cylinder(0, 1.45, 0.38, 0.38, 0.6, 1.9, seg=12))
        self.add("brass", kit.cylinder(0, 1.45, 0.4, 0.4, 1.0, 1.08, seg=12))
        self.add("brass", kit.cylinder(0, 1.45, 0.4, 0.4, 1.6, 1.68, seg=12))
        self.add("boiler", kit.cylinder(0, 1.45, 0.1, 0.13, 1.9, 2.7, seg=8))
        self.add("brass", kit.cylinder(0, 1.45, 0.16, 0.16, 2.7, 2.8, seg=8))
        gauge(self, "brass", "lamp", 0.0, 1.06, 1.45, r=0.1)
        self.add("chassis", kit.cylinder(0, 0, 0.03, 0.03, 0, 0.5, seg=6).moved(T(0, -1.0, 1.0) @ Rx(-30)))
        self.add("chassis", kit.cylinder(0, 0, 0.18, 0.18, -0.02, 0.02, seg=10).moved(T(0, -1.25, 1.42) @ Rx(-30)))
        for x in (-0.6, 0.6):
            self.add("lamp", box(x - 0.08, x + 0.08, -1.98, -1.88, 0.9, 1.06))
            self.add("brass", box(x - 0.1, x + 0.1, -1.9, -1.84, 0.88, 1.08))
        self.footprint = [["box", 0, -0.1, 1.7, 3.9]]


@register
class SteamLocomotive(CityProp):
    key, label = "steam_locomotive", "Steam locomotive"

    def build(self):
        self.part("boiler", "Boiler", "#2e4a3a", "riveted")
        self.part("black", "Smokebox and chassis", "#1e1e22", "metal")
        self.part("wheels", "Wheels", "#5a1e22", "metal")
        self.part("brass", "Brass", "#d0a850", "metal")
        self.part("cab", "Cab", "#2e4a3a", "boards")
        self.part("windows", "Cab windows", "#e8c890", "panes", glow=True)
        self.part("tender", "Tender", "#2e4a3a", "riveted")
        self.part("coal", "Coal", "#2a2a2e", "fieldstone")
        self.part("lamp", "Lamps", "#fff0c0", "smooth", glow=True)
        self.part("red", "Buffer beams", "#a8282a", "metal")
        G = 1.44
        # the engine: frames, driving wheels, the bogie, the boiler, the smokebox and chimney
        self.add("black", box(-0.9, 0.9, -4.6, 3.6, 0.7, 1.05))
        self.add("red", box(-1.3, 1.3, -4.75, -4.6, 0.75, 1.15))
        for x in (-0.85, 0.85):
            self.add("black", kit.cylinder(x, -4.95, 0.12, 0.12, 0.85, 1.0, seg=8).moved(
                T(x, -4.75, 0.92) @ Rx(90) @ T(-x, 4.75, -0.92)))
        for y in (-3.6, -2.6):
            for x in (-G / 2 - 0.05, G / 2 + 0.05):
                self.add("wheels", spoked_wheel(0.45, 0.12, spokes=8).moved(T(x, y, 0.45)))
        for y in (-0.7, 1.4):
            for x in (-G / 2 - 0.05, G / 2 + 0.05):
                self.add("wheels", spoked_wheel(0.95, 0.14, spokes=14).moved(T(x, y, 0.95)))
        for x in (-G / 2 - 0.16, G / 2 + 0.16):
            self.add("brass", box(x - 0.03, x + 0.03, -0.75, 1.45, 0.62, 0.72))
            self.add("black", kit.cylinder(0, 0, 0.3, 0.3, -1.5, -0.4, seg=10).moved(T(x * 1.05, -2.0, 0.95)
                                                                                    @ Rx(-90)))
        self.add("boiler", kit.cylinder(0, 0, 0.82, 0.82, -3.0, 2.6, seg=16).moved(T(0, 0, 2.05) @ Rx(-90)))
        for y in (-2.0, -0.4, 1.2):
            self.add("brass", kit.cylinder(0, 0, 0.84, 0.84, y, y + 0.08, seg=16, top=False, bottom=False).moved(
                T(0, 0, 2.05) @ Rx(-90)))
        self.add("black", kit.cylinder(0, 0, 0.86, 0.86, -4.2, -3.0, seg=16).moved(T(0, 0, 2.05) @ Rx(-90)))
        self.add("black", kit.cylinder(0, 0, 0.5, 0.5, -0.02, 0.02, seg=12).moved(T(0, -4.22, 2.05) @ Rx(-90)))
        self.add("black", kit.cylinder(0, -3.6, 0.24, 0.3, 2.8, 3.7, seg=10))
        self.add("black", kit.cylinder(0, -3.6, 0.34, 0.34, 3.7, 3.85, seg=10))
        self.add("brass", kit.cylinder(0, -0.6, 0.3, 0.26, 2.8, 3.3, seg=10))
        self.add("brass", dome(0, -0.6, 0.26, 3.3, 0.2, seg=10, rings=3))
        self.add("brass", kit.cylinder(0, 1.6, 0.12, 0.12, 2.8, 3.35, seg=8))
        self.add("lamp", box(-0.18, 0.18, -4.32, -4.22, 2.9, 3.15))
        for x in (-0.95, 0.95):
            self.add("lamp", box(x - 0.1, x + 0.1, -4.82, -4.75, 1.15, 1.35))
        # the cab
        self.add("cab", box(-1.1, 1.1, 2.6, 3.7, 1.05, 3.4))
        self.add("cab", box(-1.25, 1.25, 2.5, 3.9, 3.4, 3.5))
        for x in (-0.5, 0.5):
            self.add("windows", box(x - 0.25, x + 0.25, 2.58, 2.6, 2.5, 3.0))
        for x in (-1.1, 1.1):
            self.add("windows", box(x - 0.01, x + 0.01, 2.75, 3.25, 2.4, 3.0))
        # the tender, its coal and its wheels
        self.add("black", box(-0.95, 0.95, 4.0, 8.4, 0.6, 0.95))
        self.add("tender", box(-1.1, 1.1, 4.0, 8.4, 0.95, 2.5))
        self.add("coal", kit.pyramid(-1.0, 1.0, 4.1, 6.0, 2.5, 0.4))
        self.add("brass", box(-1.12, 1.12, 4.0, 8.4, 2.45, 2.52))
        for y in (4.8, 6.2, 7.6):
            for x in (-G / 2 - 0.05, G / 2 + 0.05):
                self.add("wheels", spoked_wheel(0.45, 0.12, spokes=8).moved(T(x, y, 0.45)))
        self.add("red", box(-1.3, 1.3, 8.4, 8.55, 0.75, 1.15))
        self.footprint = [["box", 0, 1.8, 2.3, 13.4]]


@register
class SteamOmnibus(CityProp):
    key, label = "steam_omnibus", "Steam omnibus"

    def build(self):
        self.part("body", "Body", "#a8282a", "boards")
        self.part("cream", "Cream panels", "#e8dcc0", "boards")
        self.part("windows", "Windows", "#e8c890", "panes", glow=True)
        self.part("chassis", "Chassis", "#1e1e22", "metal")
        self.part("wheels", "Wheels", "#2a2a2e", "metal")
        self.part("brass", "Brass", "#d0a850", "metal")
        self.part("seat", "Top deck seats", "#5a3a22", "boards")
        self.part("boiler", "Boiler", "#3a3a40", "riveted")
        self.part("bills", "Advertisements", "#f0d070", "plaster")
        self.add("chassis", box(-1.0, 1.0, -3.4, 3.2, 0.5, 0.75))
        for y, r in ((-2.4, 0.5), (2.2, 0.62)):
            for x in (-1.05, 1.05):
                self.add("wheels", spoked_wheel(r, 0.14).moved(T(x, y, r)))
        self.add("body", box(-1.05, 1.05, -2.2, 3.0, 0.75, 2.6))
        for s in (-1, 1):
            for k in range(5):
                y = -1.6 + k * 0.95
                self.add("windows", box(s * 1.05 - 0.02, s * 1.05 + 0.02, y - 0.38, y + 0.38, 1.5, 2.3))
            self.add("cream", box(s * 1.05 - 0.03, s * 1.05 + 0.03, -2.2, 3.0, 0.9, 1.35))
            self.add("bills", box(s * 1.08 - 0.02, s * 1.08 + 0.02, -1.8, 2.6, 2.75, 3.15))
        self.add("cream", box(-1.08, 1.08, -2.25, 3.05, 2.6, 2.72))
        railing(self, "brass", -1.05, -2.2, -1.05, 3.0, 2.72, 0.55, gap=0.3)
        railing(self, "brass", 1.05, 3.0, 1.05, -2.2, 2.72, 0.55, gap=0.3)
        for k in range(6):
            y = -1.6 + k * 0.8
            for x in (-0.5, 0.5):
                self.add("seat", box(x - 0.4, x + 0.4, y - 0.18, y + 0.18, 2.72, 3.1))
                self.add("seat", box(x - 0.4, x + 0.4, y + 0.14, y + 0.2, 3.1, 3.5))
        # the stair up the back, the boiler and driver up front
        for k in range(7):
            z = 0.75 + k * 0.28
            self.add("chassis", box(0.2, 1.0, 3.0 + (6 - k) * 0.08, 3.4 + (6 - k) * 0.08, z, z + 0.05))
        self.add("boiler", kit.cylinder(0, -2.75, 0.5, 0.5, 0.75, 2.2, seg=12))
        self.add("brass", kit.cylinder(0, -2.75, 0.52, 0.52, 1.4, 1.48, seg=12))
        self.add("boiler", kit.cylinder(0, -2.75, 0.12, 0.15, 2.2, 3.3, seg=8))
        self.add("brass", kit.cylinder(0, -2.75, 0.18, 0.18, 3.3, 3.4, seg=8))
        self.add("cream", box(-0.9, 0.9, -3.4, -3.25, 0.75, 1.2))
        for x in (-0.75, 0.75):
            self.add("windows", box(x - 0.1, x + 0.1, -3.45, -3.4, 0.95, 1.12))
        self.footprint = [["box", 0, 0, 2.2, 6.8]]


@register
class IronRailing(CityProp):
    key, label = "iron_railing", "Iron railings (4 m)"

    def build(self):
        self.part("iron", "Iron", "#22222a", "metal")
        self.part("wall", "Dwarf wall", "#8a4a36", "brick")
        self.part("coping", "Coping", "#c8bea8", "ashlar")
        self.add("wall", box(-2.0, 2.0, -0.15, 0.15, -0.2, 0.45))
        self.add("coping", box(-2.03, 2.03, -0.18, 0.18, 0.45, 0.52))
        self.add("iron", railing_mesh(4.0, 1.1, 0.13).moved(T(-2.0, 0, 0.52)))
        self.footprint = [["box", 0, 0, 4.0, 0.3]]


@register
class Bollard(CityProp):
    key, label = "bollard", "Cast iron bollard"

    def build(self):
        self.part("iron", "Iron", "#22222a", "metal")
        self.part("band", "Band", "#c8a050", "metal")
        self.add("iron", kit.cylinder(0, 0, 0.16, 0.12, 0.0, 0.8, seg=10))
        self.add("band", kit.cylinder(0, 0, 0.15, 0.15, 0.62, 0.68, seg=10))
        self.add("iron", dome(0, 0, 0.13, 0.8, 0.12, seg=10, rings=3))
        self.footprint = [["circle", 0, 0, 0.16]]


@register
class DrinkingFountain(CityProp):
    key, label = "drinking_fountain", "Drinking fountain"

    def build(self):
        self.part("granite", "Granite", "#8a8a8e", "ashlar")
        self.part("bronze", "Bronze", "#7a6a3a", "metal")
        self.part("water", "Water", "#5a9ac8", "smooth")
        self.add("granite", box(-0.7, 0.7, -0.7, 0.7, -0.2, 0.2))
        self.add("granite", box(-0.4, 0.4, -0.4, 0.4, 0.2, 1.7))
        self.add("granite", box(-0.5, 0.5, -0.5, 0.5, 1.7, 1.85))
        self.add("granite", kit.pyramid(-0.45, 0.45, -0.45, 0.45, 1.85, 0.5))
        for side in ("front", "back", "left", "right"):
            m = Mesh()
            m.add(box(-0.32, 0.32, -0.3, 0.0, 0.55, 0.7))
            self.add("granite", kit.on_wall(m, side, 0.8, 0.8, 0))
            self.add("water", kit.on_wall(box(-0.26, 0.26, -0.26, -0.04, 0.66, 0.71), side, 0.8, 0.8, 0))
            self.add("bronze", kit.on_wall(kit.cylinder(0, -0.06, 0.04, 0.04, 0.95, 1.05, seg=6), side, 0.8, 0.8, 0))
            self.add("bronze", kit.on_wall(box(-0.15, 0.15, -0.02, 0.0, 1.2, 1.5), side, 0.8, 0.8, 0))
        self.add("bronze", kit.cylinder(0, 0, 0.08, 0.04, 2.35, 2.6, seg=6))
        self.footprint = [["box", 0, 0, 1.4, 1.4]]


@register
class RailTrack(CityProp):
    key, label = "rail_track", "Railway track (12 m)"

    def build(self):
        self.part("ballast", "Ballast", "#6e6a62", "cobble")
        self.part("sleepers", "Sleepers", "#4a3626", "boards")
        self.part("rails", "Rails", "#8a8c92", "metal")
        self.add("ballast", box(-1.6, 1.6, -6.0, 6.0, -0.2, 0.0))
        self.add("ballast", box(-1.35, 1.35, -6.0, 6.0, 0.0, 0.06))
        track(self, "rails", "sleepers", 0.0, -6.0, 6.0, z=0.02)
        self.footprint = []


@register
class RiverWall(CityProp):
    key, label = "river_wall", "Embankment wall (5 m)"

    def build(self):
        """A length of granite river wall: from the river's bed to a parapet a metre over the bank.

        It stands on the lowest ground under it, so set on the edge of a river cut 2.9 m down (as Old
        London's Thames is) it reaches the bed and rises a metre over the street behind."""
        self.part("granite", "Granite", "#8e8a82", "ashlar")
        self.part("coping", "Coping", "#b4ae9e", "ashlar")
        self.part("bronze", "Lion heads", "#5a6a4a", "metal")
        self.part("weed", "Waterline", "#3e4a36", "smooth")
        L, TH, H = 4.0, 0.9, 2.95
        self.add("granite", box(-L / 2, L / 2, -TH / 2, TH / 2, 0.0, H))
        self.add("weed", box(-L / 2 - 0.01, L / 2 + 0.01, -TH / 2 - 0.02, -TH / 2 + 0.02, 0.0, 0.62))
        self.add("granite", box(-L / 2, L / 2, -TH / 2 - 0.08, -TH / 2, 0.0, 0.25))           # the footing
        self.add("coping", box(-L / 2 - 0.004, L / 2 + 0.004, -TH / 2 - 0.1, TH / 2 + 0.06, H, H + 0.17))
        self.add("coping", box(-L / 2, L / 2, -TH / 2 - 0.05, -TH / 2, 1.7, 1.78))               # a string course
        # a lion's head with a mooring ring in its jaws, in the middle of the length
        self.add("bronze", kit.cylinder(0, -TH / 2 - 0.06, 0.2, 0.2, 1.1, 1.5, seg=8))
        self.add("bronze", box(-0.22, 0.22, -TH / 2 - 0.1, -TH / 2, 1.16, 1.48))
        ring = Mesh()
        for k in range(10):
            a0, a1 = 2 * math.pi * k / 10, 2 * math.pi * (k + 1) / 10
            r = 0.17
            ring.add(box(-0.025, 0.025, -0.025, 0.025, -0.025, 0.025).moved(
                T(r * math.sin(a0), 0, -r * math.cos(a0))))
        self.add("bronze", ring.moved(T(0, -TH / 2 - 0.16, 1.0)))
        self.footprint = [["box", 0, 0, L, TH + 0.2]]


@register
class GasLamp(Fixture):
    key, label = "gas_lamp", "Gas street lamp"
    stands = True

    def build(self):
        self.part("iron", "Column", "#22282a", "metal")
        self.part("glass", "Lantern", "#ffd070", "panes", glow="always")
        lamp_post(self, 0, 0, 0.0, h=3.2, post="iron", glass="glass")
        self.add("iron", box(-0.45, 0.45, -0.02, 0.02, 2.75, 2.8))                     # the lamplighter's bar
        self.flame = (0.0, 0.0, 3.4)
        self.footprint = [["circle", 0, 0, 0.17]]


@register
class GasLampDouble(Fixture):
    key, label = "gas_lamp_double", "Double gas lamp"
    stands = True

    def build(self):
        self.part("iron", "Column", "#22282a", "metal")
        self.part("glass", "Lanterns", "#ffd070", "panes", glow="always")
        lamp_post(self, 0, 0, 0.0, h=3.6, post="iron", glass="glass", arms=2)
        self.add("iron", kit.cylinder(0, 0, 0.05, 0.03, 3.6, 4.3, seg=6))
        self.flame = (0.0, 0.0, 3.8)
        self.footprint = [["circle", 0, 0, 0.17]]
