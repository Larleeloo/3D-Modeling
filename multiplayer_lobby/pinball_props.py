"""
What moves and lights up on the arcade's pinball tables (arcade_room.py's pinball is each cabinet and its
playfield), which Larsons-Multiplayer-Game draws where its host has them as a player plays (its
pinball/Pinball and mp/PinballProps): casino_props.py writes them into poker_props.glb with the casino's props.

Each is made in the playfield's own measure turned to the model's: x along the player's right (u), y straight
out of the playfield (h) and z toward the player, down the table (-w), its origin where the game puts it; the
game tips them up the playfield's slope. Measures: pinball_layout.py (the game's pinball/Playfield).

  * pinball_ball: the steel ball, its middle on the origin (BALL round);
  * pinball_flipper: a flipper lying on the origin, its pivot there and its tip FLIPPER_L along +x, as wide as the
    game's (FLIPPER_R0 round at the pivot, FLIPPER_R1 at the tip): its rubber's material's tint is "rubber" (each
    table's colour); the same either side of x, so the game turns it round for the right flipper;
  * pinball_plunger: the plunger, its tip on the origin (where the ball rests against it), its rod down +z out of
    the cabinet's front to the knob: the knob's tint is "knob";
  * pinball_bumper_cap: a pop bumper's cap, the bumper's middle on the origin (the room has its base, ring and
    body up to BUMPER_TOP): its tint is "cap" (the game flashes it as the bumper is hit);
  * pinball_target: a drop target standing on the origin, its face toward +x on x = 0 (where the ball meets it),
    as wide as one of the bank's: its tint is "target";
  * pinball_standup: a standup target on its post, the same way round, as wide as the game's;
  * pinball_insert: an insert in the playfield, a round lens lying on the origin (INSERT_R round, the art's well
    round it): its tint is "insert" (the game lights it in the table's colour, or leaves it dim);
  * pinball_arrow: the same, an arrow pointing up the table (-z).

    (imported by casino_props.py; no need to run it on its own)
"""

import math

from arcade_room import Builder, material
import pinball_layout as PL

# how high the bumpers' bodies the room makes reach (the cap sits on them)
BUMPER_TOP = 0.034
# a drop target's height (the game's mp/PinballProps.TARGET_H: it sinks this far when knocked down)
TARGET_H = 0.03


def outline(r0, r1, length, seg0=14, seg1=8):
    """The flipper's outline round its pivot: circles of r0 (the pivot, at x 0) and r1 (the tip, at x length) and
    the lines touching both, as (x, z) points going round."""
    a = math.acos((r0 - r1) / length)
    pts = []
    for k in range(seg1 + 1):
        t = -a + 2 * a * k / seg1                               # round the tip, from below to above
        pts.append((length + r1 * math.cos(t), r1 * math.sin(t)))
    for k in range(seg0 + 1):
        t = a + (2 * math.pi - 2 * a) * k / seg0                # round the pivot's back
        pts.append((r0 * math.cos(t), r0 * math.sin(t)))
    return pts


def grown(pts, d):
    """The outline pts (convex, going round) moved out by d (in: d < 0) along each point's own normal."""
    n = len(pts)
    out = []
    for i in range(n):
        (xa, za), (xb, zb), (xc, zc) = pts[i - 1], pts[i], pts[(i + 1) % n]
        tx, tz = xc - xa, zc - za
        ln = math.hypot(tx, tz) or 1.0
        nx, nz = tz / ln, -tx / ln
        out.append((xb + nx * d, zb + nz * d))
    return out


def slab(b, pts, y0, y1, side, top=None, bottom=None):
    """The outline pts ((x, z), convex) from y0 up to y1: its sides in side, its top and bottom (None: open)."""
    area = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
               for i in range(len(pts)))
    # (going round anticlockwise in (x, z): each side's normal, out, is (dz, -dx))
    ring = pts if area > 0 else pts[::-1]
    for i in range(len(ring)):
        (xa, za), (xb, zb) = ring[i], ring[(i + 1) % len(ring)]
        b.face([(xa, y0, za), (xb, y0, zb), (xb, y1, zb), (xa, y1, za)], side, None, (zb - za, 0, -(xb - xa)))
    if top is not None:
        b.face([(x, y1, z) for x, z in ring], top, None, (0, 1, 0))
    if bottom is not None:
        b.face([(x, y0, z) for x, z in ring], bottom, None, (0, -1, 0))


def pinball_ball(steel, coll):
    """The ball: steel, round the origin."""
    b = Builder()
    b.sphere((0, 0, 0), PL.BALL, steel, seg=20, rings=12)
    return b.finish("pinball_ball", coll, smooth_angle=80)


def pinball_flipper(body, rubber, cap, coll):
    """A flipper: its white plastic body round the rubber ring (the rubber where the ball meets it, out to the
    game's outline), a lip over the rubber, a cap on its pivot."""
    b = Builder()
    rim = outline(PL.FLIPPER_R0, PL.FLIPPER_R1, PL.FLIPPER_L)
    inner = grown(rim, -0.0025)
    lip = grown(rim, -0.0006)
    slab(b, inner, 0.001, 0.0185, body, None, body)
    slab(b, rim, 0.0045, 0.0165, rubber, rubber, rubber)       # (its top and bottom hidden but closing it)
    slab(b, lip, 0.0165, 0.021, body, body, body)
    b.cylinder((0, 0.021, 0), (0, 1, 0), 0.0055, 0.0012, cap, seg=14)
    return b.finish("pinball_flipper", coll, smooth_angle=50)


def pinball_plunger(steel, tip, knob, coll):
    """The plunger: its rubber tip on the origin, a spring behind it, the rod down +z through the front (from
    the tip at w PLUNGER_TIP to past the front's plate) and the knob out in front of the cabinet."""
    b = Builder()
    # how far down the playfield from the tip the cabinet's front is, at the rod's height
    front = PL.PLUNGER_TIP - (PL.CAB_FRONT + PL.BALL * PL.SIN) / PL.COS
    out = front + 0.004 + 0.006                                # (past the plate round its hole, a little gap)
    b.cylinder((0, 0, 0), (0, 0, 1), 0.0085, 0.010, tip, seg=16)
    b.cylinder((0, 0, 0.010), (0, 0, 1), 0.0095, 0.003, steel, seg=16)
    b.cylinder((0, 0, 0.013), (0, 0, 1), 0.0032, out - 0.013, steel, seg=10, caps=False)
    # the spring: a coil round the rod
    turns, z0, z1, rr, wire = 9, 0.016, 0.075, 0.0068, 0.0011
    n = turns * 10
    prev = None
    for k in range(n + 1):
        t = k / n
        a = 2 * math.pi * turns * t
        p = (math.cos(a) * rr, math.sin(a) * rr, z0 + (z1 - z0) * t)
        if prev is not None:
            dx, dy, dz = p[0] - prev[0], p[1] - prev[1], p[2] - prev[2]
            ln = math.sqrt(dx * dx + dy * dy + dz * dz)
            b.cylinder(prev, (dx, dy, dz), wire, ln, steel, seg=5, caps=False)
        prev = p
    b.cylinder((0, 0, z1), (0, 0, 1), 0.009, 0.002, steel, seg=16)
    # the knob: a collar, then the handle swelling to its round end
    b.cylinder((0, 0, out), (0, 0, 1), 0.0075, 0.006, steel, seg=16)
    b.cylinder((0, 0, out + 0.006), (0, 0, 1), 0.0095, 0.030, knob, seg=18, caps=False, r2=0.0125)
    b.sphere((0, 0, out + 0.036), 0.0125, knob, seg=18, rings=10, squash=1.0)
    return b.finish("pinball_plunger", coll, smooth_angle=55)


def pinball_bumper_cap(cap, rim, coll):
    """A pop bumper's cap on its body (from BUMPER_TOP up): a skirt out over the ring the ball meets, a dome, a
    white rim between them."""
    b = Builder()
    y = BUMPER_TOP
    b.cylinder((0, y, 0), (0, 1, 0), 0.034, 0.005, cap, seg=28)
    b.cylinder((0, y + 0.005, 0), (0, 1, 0), 0.0345, 0.0025, rim, seg=28, caps=False, r2=0.031)
    b.cylinder((0, y + 0.0075, 0), (0, 1, 0), 0.031, 0.006, cap, seg=28, caps=False, r2=0.026)
    b.sphere((0, y + 0.0135, 0), 0.026, cap, seg=28, rings=12, squash=0.32)
    return b.finish("pinball_bumper_cap", coll, smooth_angle=55)


def target_face(b, half, y0, y1, face, stripe, depth=0.004):
    """A target's plate: x from -depth to 0 (its face, toward +x), z +-half, y0 up to y1 with its top corners
    rounded; a white stripe across its face."""
    r = 0.004
    pts = [(-half, y0), (half, y0)]
    for k in range(5):
        a = math.pi / 2 * k / 4
        pts.append((half - r + r * math.cos(a), y1 - r + r * math.sin(a)))
    for k in range(5):
        a = math.pi / 2 + math.pi / 2 * k / 4
        pts.append((-half + r + r * math.cos(a), y1 - r + r * math.sin(a)))
    # (its outline in (z, y), going round anticlockwise: each edge's normal, out, is (dy, -dz))
    b.face([(0, yy, zz) for zz, yy in pts], face, None, (1, 0, 0))
    b.face([(-depth, yy, zz) for zz, yy in pts], face, None, (-1, 0, 0))
    for i in range(len(pts)):
        (za, ya), (zb, yb) = pts[i], pts[(i + 1) % len(pts)]
        b.face([(0, ya, za), (0, yb, zb), (-depth, yb, zb), (-depth, ya, za)], face, None, (0, -(zb - za), yb - ya))
    ym = (y0 + y1) / 2
    b.face([(0.0004, ym - 0.002, -half + 0.002), (0.0004, ym - 0.002, half - 0.002),
            (0.0004, ym + 0.002, half - 0.002), (0.0004, ym + 0.002, -half + 0.002)], stripe, None, (1, 0, 0))


def pinball_target(face, stripe, coll):
    """A drop target: its plate standing TARGET_H tall on the origin (the game sinks it through the playfield)."""
    b = Builder()
    half = (PL.TARGETS[0][1] - PL.TARGETS[0][0]) / 2 - 0.0008
    target_face(b, half, 0.0, TARGET_H, face, stripe)
    return b.finish("pinball_target", coll)


def pinball_standup(face, stripe, steel, coll):
    """A standup target: its plate on a wire post behind it, the post's foot on the playfield."""
    b = Builder()
    half = (PL.STANDUPS[0][1] - PL.STANDUPS[0][0]) / 2 - 0.0008
    target_face(b, half, 0.004, 0.031, face, stripe, depth=0.003)
    b.box((-0.009, 0.0, -0.0025), (-0.003, 0.024, 0.0025), steel)
    b.box((-0.012, 0.0, -0.008), (-0.006, 0.002, 0.008), steel)
    return b.finish("pinball_standup", coll)


def pinball_insert(lamp, coll):
    """An insert: a lens lying in the playfield, INSERT_R round, a hair over the art."""
    b = Builder()
    b.cylinder((0, 0, 0), (0, 1, 0), PL.INSERT_R, 0.0004, lamp, seg=24)
    return b.finish("pinball_insert", coll)


def pinball_arrow(lamp, coll):
    """An arrow insert pointing up the table (-z), inside INSERT_R."""
    b = Builder()
    pts = [(0.0, -0.0105), (0.0085, 0.0035), (0.0035, 0.0035), (0.0035, 0.0095), (-0.0035, 0.0095),
           (-0.0035, 0.0035), (-0.0085, 0.0035)]
    # (not convex: its head and its shaft each a face of their own)
    head, shaft = [pts[0], pts[1], pts[6]], [pts[2], pts[3], pts[4], pts[5]]
    for poly in (head, shaft):
        b.face([(x, 0.0004, z) for x, z in poly], lamp, None, (0, 1, 0))
        b.face([(x, 0.0, z) for x, z in poly], lamp, None, (0, -1, 0))
    return b.finish("pinball_arrow", coll)


def pinball_parts(coll):
    """Every part above into coll; their names."""
    steel = material("pinball_ball_steel", color=(0.82, 0.84, 0.88), rough=0.16, metal=0.65, emit=(0.6, 0.62, 0.68),
                     strength=0.22)
    rod = material("pinball_rod", color=(0.75, 0.76, 0.8), rough=0.22, metal=0.8, emit=(0.5, 0.5, 0.55),
                   strength=0.1)
    white = material("pinball_flipper_body", color=(0.93, 0.93, 0.95), rough=0.32, emit=(1, 1, 1), strength=0.06)
    rubber = material("pinball_flipper_rubber", color=(1.0, 1.0, 1.0), rough=0.6, emit=(1, 1, 1), strength=0.12)
    rubber["tint"] = "rubber"
    black = material("pinball_plunger_tip", color=(0.03, 0.03, 0.035), rough=0.6)
    knob = material("pinball_plunger_knob", color=(1.0, 1.0, 1.0), rough=0.2, emit=(1, 1, 1), strength=0.18)
    knob["tint"] = "knob"
    cap = material("pinball_bumper_cap", color=(1.0, 1.0, 1.0), rough=0.25, emit=(1, 1, 1), strength=1.0)
    cap["tint"] = "cap"
    rim = material("pinball_bumper_rim", color=(0.92, 0.92, 0.94), rough=0.3, emit=(1, 1, 1), strength=0.1)
    target = material("pinball_target", color=(1.0, 1.0, 1.0), rough=0.3, emit=(1, 1, 1), strength=0.35)
    target["tint"] = "target"
    stripe = material("pinball_target_stripe", color=(0.95, 0.95, 0.95), rough=0.35, emit=(1, 1, 1), strength=0.3)
    lamp = material("pinball_insert", color=(1.0, 1.0, 1.0), rough=0.2, emit=(1, 1, 1), strength=1.6)
    lamp["tint"] = "insert"
    made = [
        pinball_ball(steel, coll),
        pinball_flipper(white, rubber, rod, coll),
        pinball_plunger(rod, black, knob, coll),
        pinball_bumper_cap(cap, rim, coll),
        pinball_target(target, stripe, coll),
        pinball_standup(target, stripe, rod, coll),
        pinball_insert(lamp, coll),
        pinball_arrow(lamp, coll),
    ]
    return [o.name for o in made]
