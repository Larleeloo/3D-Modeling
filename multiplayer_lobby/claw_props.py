"""
The claw machine's moving parts and its prizes (arcade_room.py's claw is the machine itself), which
Larsons-Multiplayer-Game draws where its host has them as a player plays (its crane/Crane, mp/CraneView
and mp/CraneProps): casino_props.py writes them into poker_props.glb with the casino's props.

Each is made in the machine's own measure turned to the model's: x along the player's right (u), y up
and z toward the player, its origin where the game puts it.

  * crane_bridge: the bar across the top of the pit, along x from rail to rail (CLAW_RAIL_U either side),
    its middle on the origin (the game slides it along the rails over the claw);
  * crane_carriage: the trolley on the bridge, its foot on the origin (where the cable leaves it);
  * crane_cable: one metre of the cable, hanging from the origin down -y (the game scales it to reach
    the claw's hub);
  * crane_hub: the claw's hub, its foot on the origin, CLAW_HUB_H tall;
  * crane_prong: one of the claw's three fingers, its pivot on the origin, hanging down -y CLAW_FINGER
    long with its tip curling in toward -x (the game turns it out round z as the claw opens, then round
    y to its place round the hub);
  * crane_shadow: a soft dark spot lying on the origin (under the claw, where it would land);
  * crane_stick: the joystick's shaft and ball, its pivot on the origin, the ball's middle CLAW_STICK_L up
    (the game tips it the way the claw goes);
  * crane_button: the drop button standing on the origin, CLAW_BUTTON_H tall: its material's tint is
    "button" (the game lights it while there is a claw to drop);
  * plush_<kind>: each prize (the game's crane/Plush kinds: teddy, puppy, kitten, bunny, duck, snail,
    narwhal, stegosaurus, tiger, alien, golden_bear), sitting up facing +z with the middle of the ball it
    rolls as (PLUSH[kind], its radius) on the origin.

    (imported by casino_props.py; no need to run it on its own)
"""

import math

from mathutils import Matrix, Vector

from arcade_room import Builder, material

# the claw's measures (the game's crane/Crane: HUB_R, PIVOT_R, FINGER; mp/CraneProps: HUB_H; mp/CraneView:
# STICK_L, BALL_R, BUTTON_H) and how far either side of the pit's middle its rails run (arcade_room's CLAW_RAIL_U)
CLAW_HUB_R, CLAW_PIVOT_R, CLAW_FINGER, CLAW_HUB_H = 0.04, 0.03, 0.14, 0.1
CLAW_STICK_L, CLAW_BALL_R, CLAW_BUTTON_H, CLAW_BUTTON_R = 0.075, 0.022, 0.02, 0.032
CLAW_RAIL_U = 0.53

# each prize's radius: the ball the game rolls it as (crane/Plush.Kind's radius)
PLUSH = {
    "teddy": 0.089, "puppy": 0.086, "kitten": 0.084, "bunny": 0.084, "duck": 0.075, "snail": 0.072,
    "narwhal": 0.082, "stegosaurus": 0.089, "tiger": 0.098, "alien": 0.084, "golden_bear": 0.12,
}


# ------------------------------------------------------------------ shapes

def ellipsoid(b, c, radii, m, seg=14, rings=8, rot=None):
    """An ellipsoid round c (game), its half axes radii along x, y and z, turned by rot (a 3 x 3 Matrix)."""
    c = Vector(c)
    rx, ry, rz = radii
    rot = rot if rot is not None else Matrix.Identity(3)
    pts = []
    for j in range(rings + 1):
        th = math.pi * j / rings
        pts.append([c + rot @ Vector((math.sin(th) * math.cos(2 * math.pi * k / seg) * rx, math.cos(th) * ry,
                                      math.sin(th) * math.sin(2 * math.pi * k / seg) * rz)) for k in range(seg)])
    for j in range(rings):
        for k in range(seg):
            k2 = (k + 1) % seg
            if j == 0:
                f = [pts[0][k], pts[1][k2], pts[1][k]]
            elif j == rings - 1:
                f = [pts[j][k], pts[j][k2], pts[j + 1][k]]
            else:
                f = [pts[j][k], pts[j][k2], pts[j + 1][k2], pts[j + 1][k]]
            b.face(f, m, None, sum(f, Vector()) / len(f) - c)


def rot(yaw=0.0, pitch=0.0, roll=0.0):
    """Turned round z (roll: + tips the top toward -x), then round x (pitch: + tips the top toward +z, forward),
    then round y (yaw: + turns +x toward -z)."""
    return Matrix.Rotation(yaw, 3, 'Y') @ Matrix.Rotation(pitch, 3, 'X') @ Matrix.Rotation(roll, 3, 'Z')


def rod(b, a, z, r, m, seg=8, r2=None, caps=True):
    """A cylinder (or cone: r2) from a to z (game)."""
    a, z = Vector(a), Vector(z)
    b.cylinder(a, z - a, r, (z - a).length, m, seg=seg, caps=caps, r2=r2)


class Toy:
    """A plush made of soft round parts, laid out in a ball of radius 1 and made s (its radius) big."""

    def __init__(self, s):
        self.b = Builder()
        self.s = s

    def blob(self, c, radii, m, seg=14, rings=8, rot=None):
        if not isinstance(radii, (tuple, list)):
            radii = (radii, radii, radii)
        ellipsoid(self.b, [v * self.s for v in c], [v * self.s for v in radii], m, seg, rings, rot)

    def pair(self, c, radii, m, seg=12, rings=7, rot=None, mirror_rot=None):
        """The same part either side (x and -x): rot on the +x one, mirror_rot (or rot) on the other."""
        self.blob(c, radii, m, seg, rings, rot)
        self.blob((-c[0], c[1], c[2]), radii, m, seg, rings, mirror_rot if mirror_rot is not None else rot)

    def rod(self, a, z, r, m, seg=8, r2=None):
        rod(self.b, [v * self.s for v in a], [v * self.s for v in z], r * self.s, m, seg,
            None if r2 is None else r2 * self.s)

    def finish(self, name, coll):
        return self.b.finish(name, coll, smooth_angle=70)


# ------------------------------------------------------------------ the claw and its gantry

def crane_parts(coll):
    """The bridge, carriage, cable, hub, a finger, the claw's shadow, the joystick and the drop button."""
    chrome = material("crane_chrome", color=(0.8, 0.81, 0.85), rough=0.16, metal=1.0)
    dark = material("crane_dark", color=(0.06, 0.06, 0.08), rough=0.4, metal=0.5)
    paint = material("crane_red", color=(0.85, 0.06, 0.12), rough=0.28)
    yellow = material("crane_yellow", color=(1.0, 0.78, 0.08), rough=0.3)
    cable = material("crane_cable", color=(0.3, 0.3, 0.33), rough=0.35, metal=0.7)
    shadow = material("crane_shadow", color=(0.0, 0.0, 0.0), rough=1.0, alpha=0.2)
    ball = material("crane_ball", color=(0.9, 0.05, 0.1), rough=0.18)
    button = material("crane_button", color=(1.0, 1.0, 1.0), rough=0.22, emit=(1.0, 1.0, 1.0), strength=1.0)
    button["tint"] = "button"

    # the bridge: a square bar from rail to rail, a truck at each end under the rail
    b = Builder()
    b.box((-CLAW_RAIL_U, -0.012, -0.012), (CLAW_RAIL_U, 0.012, 0.012), chrome)
    for sx in (-1, 1):
        x = sx * CLAW_RAIL_U
        b.box((x - 0.022, -0.016, -0.026), (x + 0.022, 0.02, 0.026), dark)
    b.finish("crane_bridge", coll)

    # the carriage: a yellow box round the bridge, its motor on top, a collar where the cable comes out
    b = Builder()
    b.box((-0.042, 0.004, -0.036), (0.042, 0.05, 0.036), yellow)
    b.cylinder((0, 0.04, -0.028), (0, 0, 1), 0.014, 0.056, dark, seg=12)
    b.cylinder((0, 0.0, 0), (0, 1, 0), 0.012, 0.006, chrome, seg=12)
    b.finish("crane_carriage", coll, smooth_angle=40)

    # the cable: a metre of it, down from the origin
    b = Builder()
    b.cylinder((0, -1.0, 0), (0, 1, 0), 0.0028, 1.0, cable, seg=6, caps=False)
    b.finish("crane_cable", coll)

    # the hub: a chrome collar at its foot (the fingers hang from it), the red body, a ring, a domed top
    b = Builder()
    b.cylinder((0, 0, 0), (0, 1, 0), CLAW_PIVOT_R + 0.004, 0.018, chrome, seg=20)
    b.cylinder((0, 0.018, 0), (0, 1, 0), CLAW_HUB_R * 0.9, 0.05, paint, seg=20, r2=CLAW_HUB_R)
    b.cylinder((0, 0.048, 0), (0, 1, 0), CLAW_HUB_R + 0.003, 0.008, chrome, seg=20)
    b.sphere((0, 0.068, 0), CLAW_HUB_R, paint, seg=20, rings=10, squash=0.78)
    b.cylinder((0, 0.094, 0), (0, 1, 0), 0.008, 0.008, chrome, seg=10)
    b.finish("crane_hub", coll, smooth_angle=50)

    # a finger: a knuckle at the pivot, bowed a little out, its tip curled in (toward -x) with a rubber end
    b = Builder()
    f = CLAW_FINGER
    pts = [(0, 0, 0), (0.012, -0.52 * f, 0), (0.004, -0.86 * f, 0), (-0.016, -f, 0)]
    b.sphere(pts[0], 0.0075, chrome, seg=10, rings=6)
    for a, z in zip(pts, pts[1:]):
        rod(b, a, z, 0.005, chrome, seg=8, caps=False)
    for p in pts[1:-1]:
        b.sphere(p, 0.005, chrome, seg=8, rings=5)
    b.sphere(pts[-1], 0.0062, dark, seg=8, rings=5)
    # (a flat blade along it, seen from either side, so it reads as a finger and not a wire)
    blade = [(0.002, -0.10 * f, -0.006), (0.013, -0.52 * f, -0.006), (0.013, -0.52 * f, 0.006),
             (0.002, -0.10 * f, 0.006)]
    b.face(blade, chrome, None, (1, 0.02, 0))
    b.face([(x - 0.0004, y, z) for x, y, z in blade], chrome, None, (-1, -0.02, 0))
    b.finish("crane_prong", coll, smooth_angle=60)

    # the shadow: two discs, the inner darker where they overlap
    b = Builder()
    for r, y in ((0.058, 0.0), (0.034, 0.0006)):
        ring = [(r * math.cos(2 * math.pi * k / 24), y, r * math.sin(2 * math.pi * k / 24)) for k in range(24)]
        b.face(ring, shadow, None, (0, 1, 0))
    b.finish("crane_shadow", coll)

    # the joystick: a chrome shaft from the pivot, the red ball on top
    b = Builder()
    b.cylinder((0, 0, 0), (0, 1, 0), 0.0065, CLAW_STICK_L - CLAW_BALL_R * 0.6, chrome, seg=10)
    b.sphere((0, CLAW_STICK_L, 0), CLAW_BALL_R, ball, seg=18, rings=10)
    b.finish("crane_stick", coll, smooth_angle=60)

    # the drop button: a low dome
    b = Builder()
    b.cylinder((0, 0, 0), (0, 1, 0), CLAW_BUTTON_R, CLAW_BUTTON_H * 0.45, button, seg=24, caps=False)
    b.sphere((0, CLAW_BUTTON_H * 0.45, 0), CLAW_BUTTON_R, button, seg=24, rings=12,
             squash=0.55 * CLAW_BUTTON_H / CLAW_BUTTON_R)
    b.finish("crane_button", coll, smooth_angle=60)


# ------------------------------------------------------------------ the prizes

def plush_all(coll):
    """Every prize, plush_<kind>."""
    def fabric(name, color, rough=0.9, **kw):
        return material("plush_" + name, color=color, rough=rough, **kw)

    mats = {
        "brown": fabric("brown", (0.42, 0.24, 0.11)),
        "tan": fabric("tan", (0.86, 0.66, 0.42)),
        "cream": fabric("cream", (0.95, 0.85, 0.66)),
        "white": fabric("white", (0.96, 0.95, 0.94)),
        "pink": fabric("pink", (1.0, 0.55, 0.7)),
        "grey": fabric("grey", (0.6, 0.6, 0.66)),
        "red": fabric("red", (0.88, 0.08, 0.12)),
        "yellow": fabric("yellow", (1.0, 0.84, 0.16)),
        "orange": fabric("orange", (1.0, 0.48, 0.06)),
        "green": fabric("green", (0.36, 0.72, 0.3)),
        "lime": fabric("lime", (0.62, 0.88, 0.45)),
        "mint": fabric("mint", (0.75, 0.9, 0.5)),
        "violet": fabric("violet", (0.78, 0.32, 0.72)),
        "lilac": fabric("lilac", (1.0, 0.72, 0.9)),
        "blue": fabric("blue", (0.4, 0.58, 0.9)),
        "sky": fabric("sky", (0.88, 0.94, 1.0)),
        "black": fabric("black", (0.06, 0.05, 0.05)),
        "slate": fabric("slate", (0.36, 0.36, 0.42)),
        "bead": material("plush_bead", color=(0.015, 0.015, 0.02), rough=0.1),
        "nose": material("plush_nose", color=(0.1, 0.06, 0.06), rough=0.3),
        "horn": fabric("horn", (1.0, 0.86, 0.42), rough=0.6),
        "alien": fabric("alien", (0.42, 0.95, 0.32), rough=0.7, emit=(0.35, 1.0, 0.25), strength=0.35),
        "glow": material("plush_glow", color=(1.0, 0.92, 0.3), rough=0.3, emit=(1.0, 0.85, 0.2), strength=2.5),
        "gold": material("plush_gold", color=(1.0, 0.74, 0.26), rough=0.24, metal=0.85, emit=(1.0, 0.7, 0.25),
                         strength=0.18),
        "gem": material("plush_gem", color=(0.9, 0.05, 0.1), rough=0.1, emit=(1.0, 0.1, 0.15), strength=0.8),
        "gem_blue": material("plush_gem_blue", color=(0.1, 0.3, 1.0), rough=0.1, emit=(0.15, 0.35, 1.0),
                             strength=0.8),
    }
    made = []
    for kind, make in (("teddy", teddy), ("puppy", puppy), ("kitten", kitten), ("bunny", bunny), ("duck", duck),
                       ("snail", snail), ("narwhal", narwhal), ("stegosaurus", stegosaurus), ("tiger", tiger),
                       ("alien", alien), ("golden_bear", golden_bear)):
        t = Toy(PLUSH[kind])
        make(t, mats)
        made.append(t.finish("plush_" + kind, coll))
    return made


def bear(t, m, fur, light, nose):
    """A sitting bear: the teddy's shape (the golden bear's too)."""
    t.blob((0, -0.40, -0.02), (0.56, 0.60, 0.50), fur)                          # body
    t.blob((0, -0.45, 0.20), (0.36, 0.38, 0.32), light, 12, 7)                  # belly
    t.blob((0, 0.38, 0.06), (0.48, 0.44, 0.44), fur)                            # head
    t.pair((0.36, 0.76, 0.0), (0.18, 0.18, 0.10), fur, 12, 7)                   # ears
    t.pair((0.36, 0.75, 0.06), (0.11, 0.11, 0.05), light, 10, 6)
    t.blob((0, 0.27, 0.43), (0.21, 0.16, 0.15), light, 12, 7)                   # muzzle
    t.blob((0, 0.34, 0.57), (0.08, 0.06, 0.05), nose, 10, 6)
    t.pair((0.18, 0.47, 0.43), 0.065, m["bead"], 10, 6)                          # eyes
    t.pair((0.50, -0.30, 0.16), (0.17, 0.30, 0.17), fur, 12, 7, rot(0, -0.5, 0.45), rot(0, -0.5, -0.45))   # arms
    t.pair((0.30, -0.78, 0.34), (0.22, 0.20, 0.30), fur, 12, 7)                 # legs
    t.pair((0.30, -0.78, 0.63), (0.15, 0.15, 0.04), light, 12, 6)               # foot pads


def teddy(t, m):
    bear(t, m, m["brown"], m["tan"], m["nose"])
    t.blob((0, 0.0, 0.44), 0.075, m["red"], 10, 6)                              # a bow tie
    t.pair((0.14, 0.0, 0.41), (0.12, 0.085, 0.05), m["red"], 10, 6)


def golden_bear(t, m):
    """The machine's big prize: a bear all of gold, a crown on its head."""
    gold = m["gold"]
    bear(t, m, gold, gold, m["nose"])
    t.blob((0, 0.80, 0.06), (0.24, 0.08, 0.24), m["gem"], 12, 6)                # the crown's cap
    t.b.cylinder(Vector((0, 0.76 * t.s, 0.06 * t.s)), (0, 1, 0), 0.23 * t.s, 0.13 * t.s, gold, seg=16, caps=False)
    for k in range(6):
        a = 2 * math.pi * k / 6 + math.pi / 2
        x, z = 0.23 * math.cos(a), 0.06 + 0.23 * math.sin(a)
        t.rod((x, 0.88, z), (x * 1.1, 1.02, 0.06 + (z - 0.06) * 1.1), 0.05, gold, 8, r2=0.006)
    t.blob((0, 0.83, 0.30), 0.05, m["gem"], 10, 6)
    t.pair((0.17, 0.83, 0.22), 0.04, m["gem_blue"], 8, 5)


def puppy(t, m):
    cream, brown = m["cream"], m["brown"]
    t.blob((0, -0.42, -0.06), (0.52, 0.56, 0.52), cream)
    t.blob((0, 0.33, 0.08), (0.46, 0.42, 0.42), cream)
    t.blob((0, 0.20, 0.45), (0.24, 0.17, 0.18), m["white"], 12, 7)              # snout
    t.blob((0, 0.30, 0.62), (0.09, 0.07, 0.06), m["bead"], 10, 6)               # nose
    t.blob((0, 0.08, 0.50), (0.07, 0.04, 0.05), m["pink"], 8, 5)                # tongue
    t.blob((0.20, 0.44, 0.38), (0.15, 0.14, 0.07), brown, 10, 6)                # a patch round one eye
    t.pair((0.19, 0.43, 0.42), 0.065, m["bead"], 10, 6)
    t.pair((0.47, 0.22, 0.04), (0.14, 0.34, 0.22), brown, 12, 7, rot(0, 0, 0.3), rot(0, 0, -0.3))   # floppy ears
    t.blob((0, -0.03, 0.0), (0.42, 0.07, 0.42), m["red"], 14, 5)                # collar
    t.blob((0, -0.10, 0.42), 0.06, m["horn"], 8, 5)                              # its tag
    t.pair((0.24, -0.66, 0.34), (0.16, 0.28, 0.16), cream, 12, 7)               # front legs
    t.pair((0.24, -0.90, 0.42), (0.15, 0.08, 0.17), m["white"], 10, 6)          # paws
    t.pair((0.42, -0.70, 0.02), (0.22, 0.26, 0.32), cream, 12, 7)               # haunches
    t.blob((0, -0.40, -0.60), (0.08, 0.08, 0.18), brown, 10, 6, rot(0, 0.7, 0))   # tail, up behind
    t.blob((-0.2, -0.1, -0.42), (0.18, 0.16, 0.10), brown, 10, 6, rot(0.6, 0, 0))  # a spot on its back


def kitten(t, m):
    grey, white, pink = m["grey"], m["white"], m["pink"]
    t.blob((0, -0.44, -0.04), (0.50, 0.54, 0.48), grey)
    t.blob((0, 0.32, 0.06), (0.50, 0.42, 0.42), grey)
    for sx in (-1, 1):
        base = (sx * 0.27, 0.60, 0.02)
        tip = (sx * 0.42, 0.98, 0.0)
        t.rod(base, tip, 0.17, grey, 10, r2=0.02)                               # ears
        t.rod((sx * 0.27, 0.62, 0.08), (sx * 0.39, 0.90, 0.06), 0.10, pink, 8, r2=0.01)
    t.pair((0.10, 0.20, 0.42), 0.13, white, 10, 6)                              # muzzle
    t.blob((0, 0.12, 0.38), 0.10, white, 10, 6)
    t.blob((0, 0.28, 0.52), (0.065, 0.045, 0.04), pink, 8, 5)
    t.pair((0.20, 0.39, 0.40), (0.085, 0.095, 0.05), m["bead"], 10, 6)
    for x in (-0.12, 0.0, 0.12):                                                # tabby stripes up its brow
        t.blob((x, 0.68, 0.25), (0.035, 0.12, 0.04), m["slate"], 8, 5, rot(0, -1.08, 0))
    t.pair((0.22, -0.88, 0.38), (0.15, 0.10, 0.17), white, 10, 6)               # paws
    t.pair((0.44, -0.70, 0.04), (0.20, 0.24, 0.30), grey, 12, 7)
    for k in range(5):                                                          # the tail round its side
        a = k / 4
        t.blob((0.36 + 0.22 * math.sin(a * 2.2), -0.86 + 0.62 * a, -0.38 + 0.12 * a), 0.11, grey, 10, 6)


def bunny(t, m):
    white, pink = m["white"], m["pink"]
    t.blob((0, -0.48, -0.04), (0.50, 0.52, 0.48), white)
    t.blob((0, 0.20, 0.06), (0.42, 0.38, 0.40), white)
    t.pair((0.17, 0.72, -0.02), (0.12, 0.36, 0.08), white, 12, 7, rot(0, 0, -0.18), rot(0, 0, 0.18))   # ears
    t.pair((0.17, 0.70, 0.04), (0.065, 0.28, 0.04), pink, 10, 6, rot(0, 0, -0.18), rot(0, 0, 0.18))
    t.pair((0.11, 0.08, 0.37), 0.12, white, 10, 6)                              # cheeks
    t.blob((0, 0.17, 0.46), (0.055, 0.04, 0.03), pink, 8, 5)
    t.pair((0.17, 0.27, 0.38), 0.06, m["bead"], 10, 6)
    t.pair((0.25, -0.90, 0.30), (0.15, 0.10, 0.30), white, 12, 7)               # big feet
    t.pair((0.25, -0.92, 0.56), (0.08, 0.04, 0.06), pink, 8, 5)
    t.pair((0.20, -0.35, 0.38), (0.12, 0.18, 0.12), white, 10, 6)               # arms
    t.blob((0, -0.62, -0.55), 0.16, white, 10, 6)                               # tail


def duck(t, m):
    yellow, orange = m["yellow"], m["orange"]
    t.blob((0, -0.45, -0.05), (0.56, 0.52, 0.66), yellow)
    t.blob((0, 0.30, 0.15), (0.44, 0.42, 0.42), yellow)
    t.blob((0, 0.20, 0.60), (0.24, 0.08, 0.22), orange, 12, 6)                  # beak
    t.pair((0.20, 0.42, 0.50), 0.065, m["bead"], 10, 6)
    t.pair((0.30, 0.26, 0.46), (0.08, 0.05, 0.03), m["pink"], 8, 5)             # blush
    t.pair((0.56, -0.38, -0.08), (0.10, 0.30, 0.42), yellow, 12, 7, rot(0, 0.3, 0.15), rot(0, 0.3, -0.15))
    t.blob((0, -0.22, -0.72), (0.18, 0.18, 0.16), yellow, 10, 6, rot(0, 0.5, 0))   # tail
    t.pair((0.24, -0.96, 0.42), (0.18, 0.05, 0.22), orange, 10, 5)              # feet
    t.blob((0, 0.74, 0.12), (0.06, 0.12, 0.06), yellow, 8, 5, rot(0, -0.3, 0))  # a tuft


def snail(t, m):
    body, shell, ring = m["lime"], m["violet"], m["lilac"]
    t.blob((0, -0.78, 0.08), (0.36, 0.22, 0.88), body)                          # its foot
    t.blob((0, -0.30, 0.64), (0.30, 0.42, 0.28), body)                          # its head up front
    for sx in (-1, 1):
        t.rod((sx * 0.12, 0.02, 0.68), (sx * 0.22, 0.50, 0.74), 0.045, body, 8)
    t.pair((0.22, 0.56, 0.75), 0.12, m["white"], 10, 6)                         # eyes on stalks
    t.pair((0.22, 0.56, 0.85), 0.065, m["bead"], 8, 5)
    t.pair((0.12, -0.36, 0.86), (0.07, 0.05, 0.03), m["pink"], 8, 5)
    t.blob((0, -0.10, -0.16), (0.40, 0.66, 0.66), shell)                        # the shell, a spiral either side
    for k, (x, r, mat) in enumerate(((0.38, 0.50, ring), (0.41, 0.32, shell), (0.44, 0.15, ring))):
        t.pair((x, -0.10 - 0.04 * k, -0.16 + 0.04 * k), (0.05, r, r), mat, 14, 7)


def narwhal(t, m):
    blue, belly = m["blue"], m["sky"]
    t.blob((0, -0.30, -0.02), (0.58, 0.62, 0.78), blue)
    t.blob((0, -0.46, 0.20), (0.46, 0.44, 0.60), belly, 12, 7)
    t.rod((0, 0.10, 0.62), (0, 0.40, 1.06), 0.10, m["horn"], 10, r2=0.012)      # the horn
    for k in range(3):                                                          # its twist
        y, z = 0.16 + 0.08 * k, 0.71 + 0.12 * k
        t.blob((0, y, z), (0.085 - 0.02 * k, 0.02, 0.085 - 0.02 * k), m["cream"], 10, 4, rot(0, 0.95, 0))
    t.pair((0.34, -0.10, 0.62), 0.06, m["bead"], 10, 6)
    t.pair((0.40, -0.26, 0.56), (0.08, 0.06, 0.04), m["pink"], 8, 5)
    t.pair((0.58, -0.62, 0.18), (0.10, 0.06, 0.22), blue, 10, 6, rot(-0.4, 0, 0), rot(0.4, 0, 0))   # flippers
    t.blob((0, -0.10, -0.74), (0.18, 0.20, 0.18), blue, 10, 6)                  # the tail, curled up
    t.pair((0.22, 0.04, -0.84), (0.24, 0.05, 0.12), blue, 10, 6, rot(0.5, 0.3, 0), rot(-0.5, 0.3, 0))
    for x, z in ((0.25, -0.3), (-0.3, -0.1), (0.1, 0.1)):                       # spots
        t.blob((x, 0.28, z), (0.08, 0.03, 0.08), m["sky"], 8, 4)


def stegosaurus(t, m):
    green, belly, plate = m["green"], m["mint"], m["orange"]
    t.blob((0, -0.38, -0.10), (0.48, 0.46, 0.68), green)
    t.blob((0, -0.52, 0.06), (0.38, 0.32, 0.56), belly, 12, 7)
    t.blob((0, -0.12, 0.62), (0.30, 0.28, 0.32), green)                        # head
    t.pair((0.18, -0.02, 0.84), 0.055, m["bead"], 10, 6)
    t.pair((0.14, -0.20, 0.88), (0.06, 0.04, 0.03), m["pink"], 8, 5)
    for x, z in ((0.30, 0.30), (0.30, -0.40)):                                  # legs
        t.pair((x, -0.84, z), (0.15, 0.16, 0.15), green, 10, 6)
    for k, z in enumerate((0.30, 0.10, -0.12, -0.34, -0.54)):                   # the plates down its back
        top = -0.38 + 0.46 * math.sqrt(max(0.0, 1 - ((z + 0.10) / 0.68) ** 2))
        t.blob((0.07 * (1 if k % 2 else -1), top + 0.13, z), (0.05, 0.21, 0.16), plate, 10, 6)
    t.rod((0, -0.45, -0.70), (0, -0.37, -1.0), 0.19, green, 10, r2=0.05)        # tail
    for sx in (-1, 1):
        t.rod((sx * 0.05, -0.36, -0.94), (sx * 0.16, -0.22, -0.98), 0.035, plate, 6, r2=0.005)


def tiger(t, m):
    orange, white, black = m["orange"], m["white"], m["black"]
    t.blob((0, -0.42, -0.04), (0.54, 0.56, 0.50), orange)
    t.blob((0, -0.48, 0.20), (0.36, 0.38, 0.32), white, 12, 7)
    t.blob((0, 0.34, 0.08), (0.50, 0.44, 0.44), orange)
    t.pair((0.34, 0.74, 0.02), (0.16, 0.15, 0.08), orange, 10, 6)
    t.pair((0.34, 0.73, 0.08), (0.09, 0.09, 0.04), white, 8, 5)
    t.pair((0.11, 0.21, 0.44), 0.15, white, 10, 6)                              # muzzle
    t.blob((0, 0.12, 0.40), 0.11, white, 10, 6)
    t.blob((0, 0.30, 0.56), (0.08, 0.06, 0.05), m["pink"], 8, 5)
    t.pair((0.20, 0.45, 0.44), 0.065, m["bead"], 10, 6)
    # stripes: up its brow, across its cheeks and round its sides (each lying in the fur, half in it)
    for x in (-0.13, 0.0, 0.13):
        t.blob((x, 0.72, 0.28), (0.035, 0.11, 0.04), black, 8, 5, rot(0, -1.1, 0))
    for sx in (-1, 1):
        for y in (0.30, 0.42):
            t.blob((sx * 0.47, y, 0.12), (0.04, 0.03, 0.13), black, 8, 5, rot(sx * 0.35, 0, 0))
        for y in (-0.22, -0.42, -0.62):
            x = 0.54 * math.sqrt(max(0.0, 1 - ((y + 0.42) / 0.56) ** 2)) - 0.01
            t.blob((sx * x, y, -0.02), (0.04, 0.035, 0.18), black, 8, 5, rot(sx * 0.2, 0, 0))
    t.pair((0.24, -0.90, 0.38), (0.16, 0.10, 0.18), white, 10, 6)               # paws
    t.pair((0.44, -0.72, 0.04), (0.22, 0.26, 0.30), orange, 12, 7)
    for k in range(6):                                                          # tail, its tip black
        a = k / 5
        t.blob((0.36 + 0.20 * math.sin(a * 2.4), -0.86 + 0.66 * a, -0.40 + 0.10 * a), 0.10,
               black if k in (2, 5) else orange, 10, 6)


def alien(t, m):
    skin = m["alien"]
    t.blob((0, -0.58, 0.0), (0.36, 0.40, 0.34), skin)
    t.blob((0, 0.16, 0.04), (0.62, 0.52, 0.54), skin)                           # its big head
    t.pair((0.27, 0.17, 0.47), (0.19, 0.11, 0.07), m["bead"], 12, 6, rot(0.35, 0, 0.45), rot(-0.35, 0, -0.45))
    t.blob((0, -0.12, 0.53), (0.07, 0.022, 0.02), m["nose"], 8, 4)              # a little mouth
    for sx in (-1, 1):
        t.rod((sx * 0.18, 0.60, 0.0), (sx * 0.34, 0.90, 0.0), 0.035, skin, 6)
    t.pair((0.35, 0.94, 0.0), 0.10, m["glow"], 10, 6)                           # its antennae's lights
    t.pair((0.38, -0.50, 0.10), (0.10, 0.24, 0.10), skin, 10, 6, rot(0, 0, 0.45), rot(0, 0, -0.45))
    t.pair((0.18, -0.95, 0.14), (0.12, 0.07, 0.16), skin, 10, 5)
    t.blob((0, -0.55, 0.33), (0.10, 0.10, 0.03), m["glow"], 8, 5)               # a star on its tummy
