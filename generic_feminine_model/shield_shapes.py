"""
The shapes of the shields of Larson's Game, as plain vertices and faces
(no Blender): what feminine_model_shields.py builds on the characters'
forearms, and what items/item_spin_sprites.py turns for the pickups.

Every shield is laid out in its own frame, in units of the round shield's
radius (feminine_model_wardrobe.SHIELD_RADIUS: 1.0 is 22 cm on her):

    u   up the shield - its top is +u, its point (if it has one) -u
    v   across it, along the forearm it is strapped to
    w   out of its face, away from the arm

the forearm crossing it at u = 0 (the round shield's centre). build(key)
gives [(verts, faces, material, flat)] - flat parts are drawn faceted (the
crystal), the rest smooth - with the material one of the shield's
MATERIALS keys.

  key              what it is
  buckler          a small domed steel fist shield with a brass rim and boss
  wicker_shield    a light round shield of coiled willow, a leather rim, a wooden boss
  targe            a round leather targe set with rings of brass studs and a short spike
  heater_shield    the knight's heater: a flat top, sides curving to a point; blue, a gold chevron
  kite_shield      a tall kite: a round top tapering to a long point; red, a white cross
  spiked_shield    a dark round shield bound in iron, a long spike from its boss
  tower_shield     a tall curved rectangle: crimson, brass edged, a brass boss and spine
  gear_shield      a brass cog with a copper gear, a steel hub and rivets on its face
  lantern_shield   a small steel plate with four spikes and a lantern of glowing glass
  crystal_aegis    a long hexagon of faceted crystal in a silver frame
  mirror_shield    a round mirror of polished silver, a gold rim and a gold sun on its boss
"""

import math

KEYS = ["buckler", "wicker_shield", "targe", "heater_shield", "kite_shield", "spiked_shield", "tower_shield",
        "gear_shield", "lantern_shield", "crystal_aegis", "mirror_shield"]

# each shield's materials, in the order the pixel art numbers them (the game's
# Tailor colours the first as the shield's "main", the second its "trim",
# the rest its "detail"): material name, (r, g, b), roughness, and options
# for feminine_model_wardrobe.material (metal=, pattern=, color2=, ...) - and
# emission (strength) for what glows
MATERIALS = {
    "buckler": [
        ("Buckler_Steel", (0.62, 0.64, 0.68), 0.26, dict(metal=1.0)),
        ("Buckler_Brass", (0.86, 0.62, 0.26), 0.28, dict(metal=1.0)),
    ],
    "wicker_shield": [
        ("Wicker_Weave", (0.55, 0.42, 0.22), 0.85, dict(pattern="weave", color2=(0.40, 0.29, 0.13), bump=0.4)),
        ("Wicker_Rim", (0.16, 0.085, 0.040), 0.5, dict(coat=0.1)),
        ("Wicker_Boss", (0.30, 0.16, 0.07), 0.6, dict(pattern="wood", color2=(0.22, 0.11, 0.05))),
    ],
    "targe": [
        ("Targe_Leather", (0.22, 0.11, 0.05), 0.5, dict(pattern="noise", color2=(0.16, 0.08, 0.035), bump=0.12)),
        ("Targe_Rim", (0.07, 0.035, 0.016), 0.55, {}),
        ("Targe_Stud", (0.86, 0.62, 0.26), 0.28, dict(metal=1.0)),
    ],
    "heater_shield": [
        ("Heater_Paint", (0.035, 0.09, 0.42), 0.5, dict(coat=0.2)),
        ("Heater_Rim", (0.62, 0.64, 0.68), 0.26, dict(metal=1.0)),
        ("Heater_Charge", (0.98, 0.72, 0.26), 0.4, dict(coat=0.2)),
        ("Heater_Wood", (0.30, 0.15, 0.06), 0.6, dict(pattern="wood", color2=(0.22, 0.11, 0.05))),
    ],
    "kite_shield": [
        ("Kite_Paint", (0.52, 0.035, 0.035), 0.5, dict(coat=0.2)),
        ("Kite_Rim", (0.26, 0.26, 0.27), 0.45, dict(metal=1.0)),
        ("Kite_Cross", (0.86, 0.83, 0.74), 0.5, dict(coat=0.2)),
        ("Kite_Wood", (0.30, 0.15, 0.06), 0.6, dict(pattern="wood", color2=(0.22, 0.11, 0.05))),
    ],
    "spiked_shield": [
        ("Spiked_Wood", (0.11, 0.065, 0.035), 0.6, dict(pattern="wood", color2=(0.07, 0.04, 0.02))),
        ("Spiked_Iron", (0.22, 0.22, 0.24), 0.45, dict(metal=1.0)),
    ],
    "tower_shield": [
        ("Tower_Paint", (0.30, 0.02, 0.05), 0.5, dict(coat=0.2)),
        ("Tower_Brass", (0.86, 0.62, 0.26), 0.28, dict(metal=1.0)),
        ("Tower_Wood", (0.30, 0.15, 0.06), 0.6, dict(pattern="wood", color2=(0.22, 0.11, 0.05))),
    ],
    "gear_shield": [
        ("GearShield_Brass", (0.85, 0.60, 0.25), 0.28, dict(metal=1.0)),
        ("GearShield_Copper", (0.72, 0.30, 0.15), 0.3, dict(metal=1.0)),
        ("GearShield_Steel", (0.55, 0.57, 0.62), 0.3, dict(metal=1.0)),
    ],
    "lantern_shield": [
        ("Lantern_Steel", (0.58, 0.60, 0.65), 0.28, dict(metal=1.0)),
        ("Lantern_Brass", (0.86, 0.62, 0.26), 0.28, dict(metal=1.0)),
        ("Lantern_Glass", (1.0, 0.78, 0.32), 0.15, dict(spec=0.9, emission=4.0)),
    ],
    "crystal_aegis": [
        ("Aegis_Crystal", (0.42, 0.84, 1.0), 0.08, dict(spec=0.9, coat=1.0, emission=0.6)),
        ("Aegis_Silver", (0.85, 0.86, 0.90), 0.2, dict(metal=1.0)),
    ],
    "mirror_shield": [
        ("Mirror_Silver", (0.92, 0.93, 0.95), 0.06, dict(metal=1.0)),
        ("Mirror_Gold", (1.0, 0.76, 0.33), 0.2, dict(metal=1.0)),
    ],
}


# ================================================================== primitives
def _close(outline):
    return outline[:-1] if outline[0] == outline[-1] else outline


def slab(outline, front, back, face, side, back_mat, rings=8):
    """A plate: `outline` [(u, v)] round the origin (star-shaped about it),
    its face at w = front(u, v) and its back at w = back(u, v), with a wall
    round its edge. Returns parts."""
    outline = _close(outline)
    n = len(outline)
    fv, ff = [(0.0, 0.0, front(0.0, 0.0))], []
    for k in range(1, rings + 1):
        t = k / rings
        for (u, v) in outline:
            fv.append((u * t, v * t, front(u * t, v * t)))
    for i in range(n):
        ff.append((0, 1 + i, 1 + (i + 1) % n))
    for k in range(rings - 1):
        a, b = 1 + k * n, 1 + (k + 1) * n
        for i in range(n):
            j = (i + 1) % n
            ff.append((a + i, b + i, b + j, a + j))
    bv, bf = [(0.0, 0.0, back(0.0, 0.0))], []
    for (u, v) in outline:
        bv.append((u, v, back(u, v)))
    for i in range(n):
        bf.append((0, 1 + (i + 1) % n, 1 + i))
    # the wall: the face's outer ring down to the back's
    wv, wf = [], []
    for (u, v) in outline:
        wv.append((u, v, front(u, v)))
    for (u, v) in outline:
        wv.append((u, v, back(u, v)))
    for i in range(n):
        j = (i + 1) % n
        wf.append((i, n + i, n + j, j))
    return [(fv, ff, face, False), (bv, bf, back_mat, False), (wv, wf, side, False)]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(a):
    n = math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-12 else (0.0, 0.0, 1.0)


def tube(path, r, mat, sides=8, closed=True):
    """A round tube of radius r along `path` [(u, v, w)] - a rim, a band."""
    m = len(path)
    verts, faces = [], []
    for i in range(m):
        p = path[i]
        a = path[(i - 1) % m] if closed or i > 0 else path[i]
        b = path[(i + 1) % m] if closed or i < m - 1 else path[i]
        t = _norm(_sub(b, a))
        up = (0.0, 0.0, 1.0)
        n1 = _cross(t, up)
        if math.sqrt(sum(c * c for c in n1)) < 1e-6:
            n1 = (1.0, 0.0, 0.0)
        n1 = _norm(n1)
        n2 = _norm(_cross(n1, t))
        for s in range(sides):
            ang = 2 * math.pi * s / sides
            c, sn = math.cos(ang), math.sin(ang)
            verts.append((p[0] + r * (c * n1[0] + sn * n2[0]), p[1] + r * (c * n1[1] + sn * n2[1]),
                          p[2] + r * (c * n1[2] + sn * n2[2])))
    segs = m if closed else m - 1
    for i in range(segs):
        j = (i + 1) % m
        for s in range(sides):
            s2 = (s + 1) % sides
            faces.append((i * sides + s, i * sides + s2, j * sides + s2, j * sides + s))
    if not closed:
        # (the ends closed with fans)
        c0 = len(verts)
        verts.append(path[0])
        c1 = len(verts)
        verts.append(path[-1])
        for s in range(sides):
            s2 = (s + 1) % sides
            faces.append((c0, s2, s))
            faces.append((c1, (m - 1) * sides + s, (m - 1) * sides + s2))
    return [(verts, faces, mat, False)]


def lathe(profile, at, mat, n=24, flat=False):
    """Turned round the w axis at `at` (u, v, w): profile [(radius, height)]
    from its base up, the last radius ~0 (a point or a top)."""
    cu, cv, cw = at
    verts, faces = [], []
    for (r, h) in profile:
        for i in range(n):
            a = 2 * math.pi * i / n
            verts.append((cu + r * math.cos(a), cv + r * math.sin(a), cw + h))
    for k in range(len(profile) - 1):
        for i in range(n):
            j = (i + 1) % n
            faces.append((k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i))
    # its base closed
    c = len(verts)
    verts.append((cu, cv, cw + profile[0][1]))
    for i in range(n):
        faces.append((c, (i + 1) % n, i))
    return [(verts, faces, mat, flat)]


def dome(at, r, h, mat, n=20, steps=6):
    prof = [(r * math.cos(t), h * math.sin(t)) for t in [math.pi / 2 * k / steps for k in range(steps + 1)]]
    prof[-1] = (0.0005, prof[-1][1])
    return lathe(prof, at, mat, n)


def cone(at, r, h, mat, n=16):
    return lathe([(r, 0.0), (r * 0.55, h * 0.45), (0.0005, h)], at, mat, n)


def box(c, size, mat):
    x, y, z = size[0] / 2, size[1] / 2, size[2] / 2
    v = [(c[0] + sx * x, c[1] + sy * y, c[2] + sz * z) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return [(v, f, mat, False)]


def flat_shape(outline, w_of, thick, mat):
    """A thin raised shape laid on a face (a painted charge, a cross): the
    outline [(u, v)] lifted to w_of(u, v), `thick` deep."""
    cu = sum(p[0] for p in outline) / len(outline)
    cv = sum(p[1] for p in outline) / len(outline)
    rel = [(u - cu, v - cv) for (u, v) in outline]
    parts = slab(rel, lambda u, v: w_of(u + cu, v + cv) + thick, lambda u, v: w_of(u + cu, v + cv) - thick * 0.2,
                 mat, mat, mat, rings=1)
    out = []
    for (vs, fs, m, fl) in parts:
        out.append(([(a + cu, b + cv, c) for (a, b, c) in vs], fs, m, fl))
    return out


def circle(r, n=48, centre=(0.0, 0.0)):
    return [(centre[0] + r * math.cos(2 * math.pi * i / n), centre[1] + r * math.sin(2 * math.pi * i / n))
            for i in range(n)]


def rounded_rect(u0, u1, v0, v1, rc, per=6):
    pts = []
    corners = [(u1 - rc, v1 - rc, 0.0), (u1 - rc, v0 + rc, -90.0), (u0 + rc, v0 + rc, 180.0),
               (u0 + rc, v1 - rc, 90.0)]
    for (cu, cv, a0) in corners:
        for k in range(per + 1):
            a = math.radians(a0 - 90.0 * k / per)
            pts.append((cu + rc * math.cos(a), cv + rc * math.sin(a)))
    return pts


def resample(pts, n):
    """`pts` (a closed outline) as n points evenly spaced along it."""
    pts = _close(pts)
    m = len(pts)
    seg = [math.dist(pts[i], pts[(i + 1) % m]) for i in range(m)]
    total = sum(seg)
    out = []
    i, acc = 0, 0.0
    for k in range(n):
        d = total * k / n
        while acc + seg[i] < d:
            acc += seg[i]
            i = (i + 1) % m
        t = (d - acc) / seg[i] if seg[i] > 0 else 0.0
        a, b = pts[i], pts[(i + 1) % m]
        out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


def ccw(pts):
    """The outline turning counter-clockwise in (u, v)."""
    area = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
               for i in range(len(pts)))
    return pts if area > 0 else pts[::-1]


def rim_path(outline, front, lift=0.0):
    return [(u, v, front(u, v) + lift) for (u, v) in outline]


# ================================================================== the shields
def _round(r, dome_h, face, rim, back, rim_r=0.06, n=64, rings=8):
    outline = circle(r, n)

    def front(u, v):
        return dome_h * max(0.0, 1 - (u * u + v * v) / (r * r)) + 0.03

    def bk(u, v):
        return -0.05

    parts = slab(outline, front, bk, face, rim, back, rings)
    parts += tube(rim_path(outline, front), rim_r, rim, 8)
    return parts, front


def buckler():
    r = 0.62
    parts, front = _round(r, 0.30, "Buckler_Steel", "Buckler_Brass", "Buckler_Steel", rim_r=0.055)
    parts += dome((0.0, 0.0, front(0, 0) - 0.03), 0.20, 0.16, "Buckler_Brass")
    parts += tube(rim_path(circle(0.30, 32), front, 0.0), 0.03, "Buckler_Brass", 6)
    return parts


def wicker_shield():
    r = 0.95
    parts, front = _round(r, 0.12, "Wicker_Weave", "Wicker_Rim", "Wicker_Weave", rim_r=0.08)
    # the coils of willow, standing out of the face
    for rr in (0.28, 0.48, 0.68):
        parts += tube(rim_path(circle(rr, 40), front, 0.0), 0.035, "Wicker_Weave", 6)
    parts += dome((0.0, 0.0, front(0, 0) - 0.02), 0.16, 0.12, "Wicker_Boss")
    return parts


def targe():
    r = 1.0
    parts, front = _round(r, 0.08, "Targe_Leather", "Targe_Rim", "Targe_Rim", rim_r=0.06)
    for rr, n in ((0.82, 16), (0.55, 12), (0.30, 8)):
        for i in range(n):
            a = 2 * math.pi * (i + 0.5 * (n % 2)) / n
            u, v = rr * math.cos(a), rr * math.sin(a)
            parts += dome((u, v, front(u, v) - 0.01), 0.045, 0.045, "Targe_Stud", n=10, steps=3)
    parts += dome((0.0, 0.0, front(0, 0) - 0.02), 0.17, 0.10, "Targe_Stud")
    parts += cone((0.0, 0.0, front(0, 0) + 0.07), 0.06, 0.28, "Targe_Stud")
    return parts


def _bowed(half_width, depth):
    """A face bowed across its width (v), as a heater, a kite or a tower is."""
    def front(u, v):
        return 0.04 + depth * max(0.0, 1 - (v / half_width) ** 2)

    def back(u, v):
        return front(u, v) - 0.09
    return front, back


def heater_shield():
    # a flat top a little rounded at its corners, the sides arcs meeting at the point
    top, bottom, hw = 0.85, -1.15, 0.80
    half = [(top, 0.0), (top, 0.45), (top - 0.02, 0.70), (top - 0.10, hw)]
    for k in range(1, 13):
        t = k / 12
        # an arc from the top corner down to the point
        a = math.radians(90 * t)
        u = (top - 0.10) - (top - 0.10 - bottom) * math.sin(a)
        v = hw * math.cos(a) ** 0.85
        half.append((u, v))
    half[-1] = (bottom, 0.0)
    outline = ccw(resample(half + [(u, -v) for (u, v) in reversed(half[1:-1])], 72))
    front, back = _bowed(hw, 0.20)
    parts = slab(outline, front, back, "Heater_Paint", "Heater_Rim", "Heater_Wood", rings=8)
    parts += tube(rim_path(outline, front), 0.05, "Heater_Rim", 8)
    # a gold chevron across it
    # (each arm a plate of its own: the V is not star-shaped about its middle)
    for s in (1, -1):
        arm = [(0.10, 0.0), (-0.36, s * hw * 0.80), (-0.62, s * hw * 0.64), (-0.20, 0.0)]
        parts += flat_shape(ccw(arm), front, 0.012, "Heater_Charge")
    return parts


def kite_shield():
    # a round top (a half circle) tapering in two long curves to the point
    rt, ctop, bottom = 0.75, 0.55, -1.85
    half = []
    for k in range(13):
        a = math.radians(90 * k / 12)
        half.append((ctop + rt * math.cos(a), rt * math.sin(a)))
    for k in range(1, 15):
        t = k / 14
        u = ctop - (ctop - bottom) * t
        v = rt * (1 - t) ** 1.25
        half.append((u, v))
    half[-1] = (bottom, 0.0)
    outline = ccw(resample(half + [(u, -v) for (u, v) in reversed(half[1:-1])], 80))
    front, back = _bowed(rt, 0.22)
    parts = slab(outline, front, back, "Kite_Paint", "Kite_Rim", "Kite_Wood", rings=8)
    parts += tube(rim_path(outline, front), 0.05, "Kite_Rim", 8)
    # a white cross, then an iron boss where its arms meet
    cw = 0.09
    parts += flat_shape(ccw([(1.15, cw), (1.15, -cw), (-1.45, -cw), (-1.45, cw)]), front, 0.012, "Kite_Cross")
    parts += flat_shape(ccw([(0.38, rt * 0.86), (0.38 - 2 * cw, rt * 0.86), (0.38 - 2 * cw, -rt * 0.86),
                             (0.38, -rt * 0.86)]), front, 0.012, "Kite_Cross")
    parts += dome((0.29, 0.0, front(0.29, 0) - 0.02), 0.17, 0.12, "Kite_Rim")
    return parts


def spiked_shield():
    r = 1.05
    parts, front = _round(r, 0.10, "Spiked_Wood", "Spiked_Iron", "Spiked_Wood", rim_r=0.07)
    # iron bands across, in a cross
    for (du, dv) in ((1, 0), (0, 1)):
        path = [(du * t, dv * t, 0.0) for t in [(-r * 0.95) + 2 * r * 0.95 * k / 20 for k in range(21)]]
        path = [(u, v, front(u, v) + 0.005) for (u, v, _w) in path]
        parts += tube(path, 0.035, "Spiked_Iron", 6, closed=False)
    parts += dome((0.0, 0.0, front(0, 0) - 0.02), 0.26, 0.16, "Spiked_Iron")
    parts += cone((0.0, 0.0, front(0, 0) + 0.12), 0.10, 0.62, "Spiked_Iron")
    return parts


def tower_shield():
    outline = ccw(resample(rounded_rect(-1.45, 1.25, -0.85, 0.85, 0.16), 80))
    front, back = _bowed(0.85, 0.34)
    parts = slab(outline, front, back, "Tower_Paint", "Tower_Brass", "Tower_Wood", rings=8)
    parts += tube(rim_path(outline, front), 0.055, "Tower_Brass", 8)
    # a brass spine down its middle, and the boss
    spine = [(u, 0.0, front(u, 0.0) + 0.01) for u in [1.15 - 2.5 * k / 20 for k in range(21)]]
    parts += tube(spine, 0.04, "Tower_Brass", 6, closed=False)
    parts += dome((0.0, 0.0, front(0, 0) - 0.02), 0.24, 0.13, "Tower_Brass")
    return parts


def gear_outline(r_in, r_out, teeth, per=4):
    pts = []
    for t in range(teeth):
        a0 = 2 * math.pi * t / teeth
        w = 2 * math.pi / teeth
        # a tooth: up, across the top, down, then the root
        for (f, rr) in ((0.0, r_in), (0.18, r_out), (0.50, r_out), (0.68, r_in)):
            a = a0 + w * f
            pts.append((rr * math.cos(a), rr * math.sin(a)))
    return resample(pts, teeth * per * 3)


def gear_shield():
    outline = ccw(gear_outline(0.95, 1.13, 14))

    def front(u, v):
        return 0.04 + 0.12 * max(0.0, 1 - (u * u + v * v) / 1.3)

    parts = slab(outline, front, lambda u, v: -0.05, "GearShield_Brass", "GearShield_Brass",
                 "GearShield_Brass", rings=8)
    inner = ccw(gear_outline(0.50, 0.60, 8))
    parts += flat_shape(inner, front, 0.03, "GearShield_Copper")
    parts += dome((0.0, 0.0, front(0, 0) + 0.01), 0.20, 0.12, "GearShield_Steel")
    for i in range(10):
        a = 2 * math.pi * (i + 0.5) / 10
        u, v = 0.80 * math.cos(a), 0.80 * math.sin(a)
        parts += dome((u, v, front(u, v) - 0.01), 0.05, 0.04, "GearShield_Steel", n=10, steps=3)
    return parts


def lantern_shield():
    r = 0.80
    parts, front = _round(r, 0.14, "Lantern_Steel", "Lantern_Brass", "Lantern_Steel", rim_r=0.055)
    base = front(0, 0) - 0.01
    # the lantern: a glass drum on the boss, a brass cap and four bars
    parts += lathe([(0.22, 0.0), (0.22, 0.04)], (0.0, 0.0, base), "Lantern_Brass", 20)
    parts += lathe([(0.17, 0.04), (0.18, 0.12), (0.18, 0.24), (0.17, 0.30), (0.0005, 0.30)], (0.0, 0.0, base),
                   "Lantern_Glass", 20)
    parts += lathe([(0.21, 0.29), (0.21, 0.33), (0.12, 0.37), (0.0005, 0.38)], (0.0, 0.0, base),
                   "Lantern_Brass", 20)
    for i in range(4):
        a = 2 * math.pi * (i + 0.5) / 4
        u, v = 0.19 * math.cos(a), 0.19 * math.sin(a)
        parts += tube([(u, v, base + 0.03), (u, v, base + 0.31)], 0.018, "Lantern_Brass", 5, closed=False)
    # four short spikes round it
    for i in range(4):
        a = 2 * math.pi * i / 4
        u, v = 0.55 * math.cos(a), 0.55 * math.sin(a)
        parts += cone((u, v, front(u, v) - 0.01), 0.06, 0.26, "Lantern_Steel", n=10)
    return parts


def crystal_aegis():
    # an elongated hexagon, faceted to a ridge: each face a crystal plate
    top, bottom, hw = 1.25, -1.55, 0.82
    hexa = [(top, 0.0), (top - 0.45, hw), (bottom + 0.75, hw), (bottom, 0.0), (bottom + 0.75, -hw),
            (top - 0.45, -hw)]
    outline = ccw(resample(hexa, 72))

    def front(u, v):
        # a ridge down its middle, falling away flat to either side
        return 0.06 + 0.30 * max(0.0, 1 - abs(v) / hw) * (1 - 0.35 * abs(u) / 1.5)

    parts = [(vs, fs, m, True) for (vs, fs, m, _fl) in
             slab(outline, front, lambda u, v: -0.04, "Aegis_Crystal", "Aegis_Silver", "Aegis_Silver", rings=3)]
    parts += tube(rim_path(outline, front), 0.05, "Aegis_Silver", 8)
    parts += tube([(u, 0.0, front(u, 0.0) + 0.01) for u in [top - 0.1 - (top - bottom - 0.2) * k / 16
                                                             for k in range(17)]], 0.028, "Aegis_Silver", 6,
                  closed=False)
    # a cut gem at its heart
    parts += [(vs, fs, m, True) for (vs, fs, m, _fl) in
              lathe([(0.17, 0.0), (0.12, 0.10), (0.0005, 0.16)], (0.1, 0.0, front(0.1, 0.0) - 0.02),
                    "Aegis_Crystal", 6)]
    return parts


def mirror_shield():
    r = 1.10
    parts, front = _round(r, 0.16, "Mirror_Silver", "Mirror_Gold", "Mirror_Gold", rim_r=0.075)
    base = front(0, 0) - 0.02
    parts += dome((0.0, 0.0, base), 0.22, 0.12, "Mirror_Gold")
    # the sun's rays round the boss: thin gold points laid on the face
    for i in range(12):
        a = 2 * math.pi * i / 12
        da = math.radians(7)
        r0, r1 = 0.24, 0.48 if i % 2 == 0 else 0.38
        ray = [(r0 * math.cos(a - da), r0 * math.sin(a - da)), (r1 * math.cos(a), r1 * math.sin(a)),
               (r0 * math.cos(a + da), r0 * math.sin(a + da))]
        parts += flat_shape(ccw(ray), front, 0.012, "Mirror_Gold")
    return parts


BUILD = {k: globals()[k] for k in KEYS}


def build(key):
    """The parts of shield `key`: [(verts, faces, material, flat)]."""
    return BUILD[key]()


def extent(key):
    """(u_min, u_max, v_min, v_max, w_min, w_max) of shield `key`."""
    pts = [p for (vs, _f, _m, _fl) in build(key) for p in vs]
    return (min(p[0] for p in pts), max(p[0] for p in pts), min(p[1] for p in pts), max(p[1] for p in pts),
            min(p[2] for p in pts), max(p[2] for p in pts))


if __name__ == "__main__":
    for k in KEYS:
        parts = build(k)
        nv = sum(len(p[0]) for p in parts)
        print(k, len(parts), "parts", nv, "verts", tuple(round(x, 2) for x in extent(k)))
