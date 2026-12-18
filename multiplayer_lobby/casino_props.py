"""
What Larsons-Multiplayer-Game deals on the casino's tables, in poker_props.glb: each of the 52
playing cards and their back, the six chips (1, 5, 25, 100, 500, 1K) and the dealer's button -
each an object of its own, which the game draws where it lies (the cards on the felt in the middle
and before each player, the bets and the pot in stacks of chips, the button before the dealer's
seat), as the host deals the hand.

  * card_<n>, n the game's number for it (casino/Cards: rank * 4 + suit, ranks 2 to ace, suits
    spades, hearts, diamonds, clubs), and card_back: a card lying face up, its middle on the
    origin, its top toward +z (the game turns it to be read from the seat it is dealt to);
  * chip_<k>, k 0 to 5 (casino_art.CHIPS): one chip standing on the origin (the game scales it
    up into a stack, as casino_room.py's stacks are made);
  * dealer_button: the button, standing on the origin.

And for the roulette tables, where the game turns the wheel and rolls the ball as the host spins:

  * roulette_rotor: the wheel's turning part round the origin (its numbered top at y 0: the table's
    bowl holds it 0.835 m up), the 0's pocket toward +x and the numbers going round clockwise seen
    from above (casino_art.roulette_wheel, as the game's casino/Spin has them): its rim, the numbers'
    ring, the pockets a little lower with gold frets between them, the cone rising to the gilt turret;
  * roulette_ball: the ivory ball, its middle on the origin;
  * roulette_dolly: the brass marker the dealer sets on the winning number, standing on the origin;
  * wheel_chip_<k>, k 0 to 7 (casino_art.WHEEL_CHIPS): one of roulette's chips, a colour for each
    stool, standing on the origin as chip_<k> does.

And for the slot machines, whose reels the game turns behind the openings in their bezels
(casino_room.py's slot_machine):

  * slot_symbol_<n>, n 0 to 17 (casino_art.SLOT_SYMBOLS: the game's casino/Reels symbols): one
    symbol's stretch of a reel, a 30 degree piece of a drum casino_art.SLOT_DRUM_R round its axis
    along x through the origin, facing +z (its middle at z = the radius), its top up; the game
    turns it round x to its place on the reel and sets the reel behind its machine's bezel;
  * slot_blur: the same, a reel turning too fast to see.

And for the arcade's air hockey table (arcade_room.py's air_hockey), where the game moves them as the host
plays the game (its hockey/Rink and mp/HockeyProps):

  * hockey_puck: the puck, lying on the origin (HOCKEY_PUCK_R round, as the game's Rink.PUCK_R);
  * hockey_mallet: a mallet standing on the origin (HOCKEY_MALLET_R round, as Rink.MALLET_R), its knob on top:
    its material's tint is "mallet" (the game colours it each end's own: red, blue);
  * hockey_segment: one segment of a digit on the table's score board, a pointed bar HOCKEY_SEGMENT long
    along x, its face toward +z, its middle on the origin: its material's tint is "led" (the game lights
    it in an end's colour, or leaves it dark).

And for the arcade's claw machine (arcade_room.py's claw), where the game moves them as the host plays it (its
crane/Crane and mp/CraneProps): its claw, gantry, joystick and drop button, crane_*, and its prizes, plush_<kind>
(claw_props.py says what each is and where its origin lies).

And for the arcade's pinball tables (arcade_room.py's pinball), where the game moves and lights them as the host
plays them (its pinball/Pinball and mp/PinballProps): the ball, the flippers, the plunger, the pop bumpers' caps,
the drop targets and standups, the inserts in the playfield, pinball_* (pinball_props.py says what each is and
where its origin lies; the score on the backbox is lit in hockey_segment).

Their pictures: casino_art.py's poker_cards.png (also the game's own assets/casino/poker_cards.png,
for the cards on the screen), casino_chips.png, roulette_wheel.png, roulette_chips.png and
slot_symbols.png (also the game's own assets/casino/slot_symbols.png, for its screen).

    /opt/bpy52/bin/python casino_props.py [out dir]      (default: export/)
"""

import math
import os
import sys
import time

import bpy  # (first: bmesh comes with it)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import arcade_room as AR  # noqa: E402
from arcade_room import Builder, material, collection  # noqa: E402
import casino_art as CA  # noqa: E402
import claw_props as CP  # noqa: E402
import pinball_props as PP  # noqa: E402

# a card's size: a little over a real one, so the table can be read from a chair
CARD_W, CARD_H = 0.063 * 1.35, 0.088 * 1.35
CHIP_R, CHIP_H = 0.021, 0.0042
BUTTON_R, BUTTON_H = 0.034, 0.009


def log(*a):
    print("[casino props]", *a, flush=True)


def cell_uv(col, row, inset=0.003):
    """The corners of the deck's cell (col, row) as UVs (Blender's: v up): (u0, v0, u1, v1)."""
    cols, rows = 13, 5
    u0, u1 = col / cols + inset, (col + 1) / cols - inset
    v1 = 1.0 - row / rows - inset
    v0 = 1.0 - (row + 1) / rows + inset
    return u0, v0, u1, v1


def card(name, mat, col, row, coll):
    b = Builder()
    u0, v0, u1, v1 = cell_uv(col, row)
    w, h = CARD_W / 2, CARD_H / 2
    # (game coordinates: lying flat, y up, its top toward +z)
    pts = [(-w, 0.0, h), (w, 0.0, h), (w, 0.0, -h), (-w, 0.0, -h)]
    # read from -z looking toward +z: its left at -x... the viewer faces +z, so their left is +x
    uvs = [(u1, v1), (u0, v1), (u0, v0), (u1, v0)]
    b.face(pts, mat, uvs, (0, 1, 0))
    return b.finish(name, coll)


def chip(name, mat, kind, coll):
    """One chip of kind (casino_art.CHIPS), as casino_room.chip_stack makes them: its edge's stripes,
    its top."""
    b = Builder()
    seg = 16
    u0 = kind * 0.125
    for k in range(seg):
        a, c = 2 * math.pi * k / seg, 2 * math.pi * (k + 1) / seg
        pts = [(CHIP_R * math.cos(a), 0.0, CHIP_R * math.sin(a)), (CHIP_R * math.cos(c), 0.0, CHIP_R * math.sin(c)),
               (CHIP_R * math.cos(c), CHIP_H, CHIP_R * math.sin(c)), (CHIP_R * math.cos(a), CHIP_H, CHIP_R * math.sin(a))]
        ua, uc = u0 + 0.125 * k / seg, u0 + 0.125 * (k + 1) / seg
        b.face(pts, mat, [(ua, 0.02), (uc, 0.02), (uc, 0.48), (ua, 0.48)],
               (math.cos((a + c) / 2), 0, math.sin((a + c) / 2)))
    top = [(CHIP_R * math.cos(2 * math.pi * k / seg), CHIP_H, CHIP_R * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
    uvs = [(u0 + 0.0625 + 0.06 * math.cos(2 * math.pi * k / seg), 0.75 - 0.24 * math.sin(2 * math.pi * k / seg))
           for k in range(seg)]
    b.face(top, mat, uvs, (0, 1, 0))
    return b.finish(name, coll)


def dealer_button(mat_top, mat_edge, coll):
    b = Builder()
    seg = 20
    u0, v0, u1, v1 = cell_uv(1, 4, inset=0.0)
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    ru, rv = (u1 - u0) * 0.45, (v1 - v0) * 0.45 * 128 / 180
    for k in range(seg):
        a, c = 2 * math.pi * k / seg, 2 * math.pi * (k + 1) / seg
        pts = [(BUTTON_R * math.cos(a), 0.0, BUTTON_R * math.sin(a)), (BUTTON_R * math.cos(c), 0.0, BUTTON_R * math.sin(c)),
               (BUTTON_R * math.cos(c), BUTTON_H, BUTTON_R * math.sin(c)),
               (BUTTON_R * math.cos(a), BUTTON_H, BUTTON_R * math.sin(a))]
        b.face(pts, mat_edge, None, (math.cos((a + c) / 2), 0, math.sin((a + c) / 2)))
    top = [(BUTTON_R * math.cos(2 * math.pi * k / seg), BUTTON_H, BUTTON_R * math.sin(2 * math.pi * k / seg))
           for k in range(seg)]
    # (read from -z: +x is the reader's left, so u runs the other way)
    uvs = [(cu - ru * math.cos(2 * math.pi * k / seg), cv - rv * math.sin(2 * math.pi * k / seg)) for k in range(seg)]
    b.face(top, mat_top, uvs, (0, 1, 0))
    return b.finish("dealer_button", coll)


# the roulette wheel's turning part (metres): its radius, the numbers' ring and the pockets inside it (as
# casino_art.roulette_wheel paints them: the pockets 0.64 to 0.8 of the radius, the numbers to 0.94), how
# high each stands over the part's origin (the game's casino/Spin.rest rests the ball on them)
ROTOR_R = 0.405
ROTOR_RIM, ROTOR_NUMBERS, ROTOR_POCKETS = 0.003, 0.002, -0.002
BALL_R = 0.011


def ring(b, mat, r0, y0, r1, y1, seg=76, facing="up"):
    """A ring of faces from radius r0 at height y0 to r1 at y1 round the origin, facing up, or (an upright
    one) in toward the middle or out from it; its picture laid on it from above (roulette_wheel.png across
    the turning part's whole diameter)."""
    for k in range(seg):
        a, c = 2 * math.pi * k / seg, 2 * math.pi * (k + 1) / seg
        pts = [(r0 * math.cos(a), y0, r0 * math.sin(a)), (r0 * math.cos(c), y0, r0 * math.sin(c)),
               (r1 * math.cos(c), y1, r1 * math.sin(c)), (r1 * math.cos(a), y1, r1 * math.sin(a))]
        uvs = [(0.5 + p[0] / (2 * ROTOR_R), 0.5 - p[2] / (2 * ROTOR_R)) for p in pts]
        am = (a + c) / 2
        n = {"up": (0, 1, 0), "in": (-math.cos(am), 0, -math.sin(am)), "out": (math.cos(am), 0, math.sin(am))}[facing]
        b.face(pts, mat, uvs, n)


def roulette_rotor(pic, gold, wood, coll):
    """The wheel's turning part: casino_art.roulette_wheel on its top, the pockets set down between gold frets,
    the cone up to a gilt turret with its four spokes."""
    b = Builder()
    R = ROTOR_R
    seg = 76                    # (two faces to a pocket)
    rim_in, num_in, pocket_in = R * 0.94, R * 0.8, R * 0.64
    ring(b, pic, rim_in, ROTOR_RIM, R, ROTOR_RIM, seg)
    ring(b, pic, num_in, ROTOR_NUMBERS, rim_in, ROTOR_NUMBERS, seg)
    ring(b, pic, rim_in, ROTOR_NUMBERS, rim_in, ROTOR_RIM, seg, "in")
    ring(b, pic, pocket_in, ROTOR_POCKETS, num_in, ROTOR_POCKETS, seg)
    ring(b, pic, num_in, ROTOR_POCKETS, num_in, ROTOR_NUMBERS, seg, "in")
    # the cone: from the pockets' inner wall up to the turret's foot
    ring(b, pic, pocket_in, ROTOR_POCKETS, pocket_in, 0.006, seg, "out")
    cone = [(pocket_in, 0.006), (R * 0.45, 0.014), (R * 0.3, 0.022), (0.07, 0.03)]
    for (ra, ya), (rb, yb) in zip(cone, cone[1:]):
        ring(b, pic, ra, ya, rb, yb, seg)
    # its edge, down into the bowl
    for k in range(seg):
        a, c = 2 * math.pi * k / seg, 2 * math.pi * (k + 1) / seg
        b.face([(R * math.cos(a), -0.03, R * math.sin(a)), (R * math.cos(c), -0.03, R * math.sin(c)),
                (R * math.cos(c), ROTOR_RIM, R * math.sin(c)), (R * math.cos(a), ROTOR_RIM, R * math.sin(a))],
               wood, None, (math.cos((a + c) / 2), 0, math.sin((a + c) / 2)))
    # the frets: gold between the pockets (as the picture's gold lines are)
    for i in range(38):
        a = (i - 0.5) * 2 * math.pi / 38
        ca, sa = math.cos(a), math.sin(a)
        tx, tz = -sa * 0.0016, ca * 0.0016
        r0, r1, y0, y1 = pocket_in, num_in, ROTOR_POCKETS, 0.007
        pts = [(r0 * ca, y0, r0 * sa), (r1 * ca, y0, r1 * sa), (r1 * ca, y1 - 0.003, r1 * sa), (r0 * ca, y1, r0 * sa)]
        for side in (1, -1):
            q = [(x + tx * side, y, z + tz * side) for x, y, z in pts]
            if side < 0:
                q.reverse()
            b.face(q, gold, None, (tx * side, 0, tz * side))
        top = [(r0 * ca - tx, y1, r0 * sa - tz), (r0 * ca + tx, y1, r0 * sa + tz),
               (r1 * ca + tx, y1 - 0.003, r1 * sa + tz), (r1 * ca - tx, y1 - 0.003, r1 * sa - tz)]
        b.face(top, gold, None, (0, 1, 0))
    # the turret and its spokes
    turret = [(0.07, 0.03), (0.055, 0.048), (0.025, 0.066), (0.014, 0.11), (0.03, 0.125), (0.0, 0.145)]
    for (ra, ya), (rb, yb) in zip(turret, turret[1:]):
        for k in range(20):
            a, c = 2 * math.pi * k / 20, 2 * math.pi * (k + 1) / 20
            pts = [(ra * math.cos(a), ya, ra * math.sin(a)), (ra * math.cos(c), ya, ra * math.sin(c)),
                   (rb * math.cos(c), yb, rb * math.sin(c))]
            if rb > 1e-6:
                pts.append((rb * math.cos(a), yb, rb * math.sin(a)))
            nr, ny = yb - ya, -(rb - ra)
            am = (a + c) / 2
            b.face(pts, gold, None, (nr * math.cos(am), ny, nr * math.sin(am)))
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        b.cylinder((0, 0.1, 0), (math.cos(a), 0, math.sin(a)), 0.006, 0.1, gold, seg=6)
        b.sphere((0.11 * math.cos(a), 0.1, 0.11 * math.sin(a)), 0.014, gold, seg=8, rings=4)
    return b.finish("roulette_rotor", coll, smooth_angle=40)


def roulette_ball(ivory, coll):
    b = Builder()
    b.sphere((0, 0, 0), BALL_R, ivory, seg=12, rings=8)
    return b.finish("roulette_ball", coll, smooth_angle=80)


def roulette_dolly(brass, coll):
    """The dolly: a brass pawn on a round foot, set on the winning number."""
    b = Builder()
    prof = [(0.017, 0.0), (0.017, 0.004), (0.012, 0.007), (0.006, 0.012), (0.0045, 0.026), (0.0075, 0.03),
            (0.0, 0.031)]
    for (ra, ya), (rb, yb) in zip(prof, prof[1:]):
        for k in range(16):
            a, c = 2 * math.pi * k / 16, 2 * math.pi * (k + 1) / 16
            pts = [(ra * math.cos(a), ya, ra * math.sin(a)), (ra * math.cos(c), ya, ra * math.sin(c)),
                   (rb * math.cos(c), yb, rb * math.sin(c))]
            if rb > 1e-6:
                pts.append((rb * math.cos(a), yb, rb * math.sin(a)))
            nr, ny = yb - ya, -(rb - ra)
            am = (a + c) / 2
            b.face(pts, brass, None, (nr * math.cos(am), ny, nr * math.sin(am)))
    b.sphere((0, 0.037, 0), 0.0085, brass, seg=12, rings=6)
    return b.finish("roulette_dolly", coll, smooth_angle=50)


def reel_tile(name, mat, cell, coll, seg=4):
    """One symbol's stretch of a reel (cell: its place in slot_symbols.png, counted along the rows): a piece of
    a drum round x through the origin, from casino_art.SLOT_STEP / 2 below the front to as far above, facing out,
    its picture upright when it faces +z."""
    b = Builder()
    r, hw = CA.SLOT_DRUM_R, CA.SLOT_TILE_W / 2
    col, row = cell % CA.SLOT_COLS, cell // CA.SLOT_COLS
    inset = 0.0015
    u0, u1 = col / CA.SLOT_COLS + inset, (col + 1) / CA.SLOT_COLS - inset
    v1 = 1.0 - row / CA.SLOT_ROWS - inset           # (Blender's v: up; the cell's top)
    v0 = 1.0 - (row + 1) / CA.SLOT_ROWS + inset
    half = math.radians(CA.SLOT_STEP) / 2
    for k in range(seg):
        a, c = -half + 2 * half * k / seg, -half + 2 * half * (k + 1) / seg
        va, vc = v0 + (v1 - v0) * k / seg, v0 + (v1 - v0) * (k + 1) / seg
        pts = [(-hw, r * math.sin(a), r * math.cos(a)), (hw, r * math.sin(a), r * math.cos(a)),
               (hw, r * math.sin(c), r * math.cos(c)), (-hw, r * math.sin(c), r * math.cos(c))]
        m = (a + c) / 2
        b.face(pts, mat, [(u0, va), (u1, va), (u1, vc), (u0, vc)], (0, math.sin(m), math.cos(m)))
    return b.finish(name, coll, smooth_angle=40)


# the air hockey table's (the game's hockey/Rink and mp/HockeyProps must agree)
HOCKEY_PUCK_R, HOCKEY_PUCK_H = 0.034, 0.012
HOCKEY_MALLET_R = 0.05
HOCKEY_SEGMENT = 0.1


def hockey_puck(face, edge, coll):
    """The puck: a disc lying on the origin, its edge darker, a ring on its top."""
    b = Builder()
    r, h, seg = HOCKEY_PUCK_R, HOCKEY_PUCK_H, 24
    b.cylinder((0, 0, 0), (0, 1, 0), r, h, edge, seg=seg, caps=False)
    ring = [(math.cos(2 * math.pi * k / seg), math.sin(2 * math.pi * k / seg)) for k in range(seg)]
    b.face([(r * c, h, r * sn) for c, sn in ring], face, None, (0, 1, 0))
    b.face([(r * c, 0.0, r * sn) for c, sn in ring], face, None, (0, -1, 0))
    # (a dot in the middle of its top)
    b.cylinder((0, h, 0), (0, 1, 0), r * 0.36, 0.0008, edge, seg=seg)
    return b.finish("hockey_puck", coll, smooth_angle=50)


def hockey_mallet(body, rim, coll):
    """A mallet: a broad foot, its edge bevelled to a white rim, a dome up to the handle, the knob on top."""
    b = Builder()
    r = HOCKEY_MALLET_R
    b.cylinder((0, 0, 0), (0, 1, 0), r, 0.012, body, seg=28)
    b.cylinder((0, 0.012, 0), (0, 1, 0), r, 0.005, rim, seg=28, caps=False, r2=r * 0.99)
    b.cylinder((0, 0.017, 0), (0, 1, 0), r * 0.99, 0.007, body, seg=28, caps=False, r2=r * 0.86)
    b.cylinder((0, 0.024, 0), (0, 1, 0), r * 0.86, 0.012, body, seg=28, caps=True, r2=r * 0.4)
    b.cylinder((0, 0.034, 0), (0, 1, 0), 0.016, 0.03, body, seg=16, caps=False, r2=0.015)
    b.sphere((0, 0.074, 0), 0.023, body, seg=18, rings=10, squash=0.82)
    return b.finish("hockey_mallet", coll, smooth_angle=55)


def hockey_segment(led, coll):
    """One segment of a digit: a bar pointed at both ends, HOCKEY_SEGMENT long along x, 0.016 tall, its face
    toward +z."""
    b = Builder()
    hl, hw, d = HOCKEY_SEGMENT / 2, 0.008, 0.002
    outline = [(-hl, 0), (-hl + hw, -hw), (hl - hw, -hw), (hl, 0), (hl - hw, hw), (-hl + hw, hw)]
    b.face([(x, y, d) for x, y in outline], led, None, (0, 0, 1))
    b.face([(x, y, -d) for x, y in outline], led, None, (0, 0, -1))
    for (xa, ya), (xb, yb) in zip(outline, outline[1:] + outline[:1]):
        b.face([(xa, ya, -d), (xb, yb, -d), (xb, yb, d), (xa, ya, d)], led, None, (yb - ya, -(xb - xa), 0))
    return b.finish("hockey_segment", coll)


def main(out_dir):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    for name, img in (("poker_cards.png", CA.deck()), ("casino_chips.png", CA.chips()),
                      ("roulette_wheel.png", CA.roulette_wheel()), ("roulette_chips.png", CA.roulette_chips()),
                      ("slot_symbols.png", CA.slot_symbols())):
        log("texture", CA.save(img, name, AR.TEX))
    AR.fresh()
    coll = collection("props")
    cards = material("poker_cards", tex="poker_cards.png", rough=0.42)
    chips = material("poker_chips", tex="casino_chips.png", rough=0.35)
    ivory = material("poker_button_edge", color=(0.86, 0.83, 0.76), rough=0.35)
    n = 0
    for suit in range(4):
        for rank in range(13):
            card(f"card_{rank * 4 + suit}", cards, rank, suit, coll)
            n += 1
    card("card_back", cards, 0, 4, coll)
    for k in range(len(CA.CHIPS)):
        chip(f"chip_{k}", chips, k, coll)
    dealer_button(cards, ivory, coll)
    # roulette's: the wheel's turning part, the ball, the dolly, each stool's chips
    pic = material("roulette_wheel", tex="roulette_wheel.png", rough=0.3)
    gold = material("roulette_gold", color=(0.83, 0.6, 0.22), rough=0.3, metal=0.5, emit=(0.95, 0.68, 0.28),
                    strength=0.12)
    wood = material("roulette_mahogany", color=(0.3, 0.1, 0.045), rough=0.38)
    ball = material("roulette_ivory", color=(0.95, 0.93, 0.88), rough=0.12)
    brass = material("roulette_brass", color=(0.78, 0.6, 0.3), rough=0.25, metal=0.6)
    wheel_chips = material("roulette_chips", tex="roulette_chips.png", rough=0.35)
    roulette_rotor(pic, gold, wood, coll)
    roulette_ball(ball, coll)
    roulette_dolly(brass, coll)
    for k in range(len(CA.WHEEL_CHIPS)):
        chip(f"wheel_chip_{k}", wheel_chips, k, coll)
    # the slot machines' reels: lit from within, as the reels behind a machine's glass are
    symbols = material("slot_symbols", tex="slot_symbols.png", rough=0.4, emit_tex=True, strength=0.55)
    for i in range(len(CA.SLOT_SYMBOLS)):
        reel_tile(f"slot_symbol_{i}", symbols, i, coll)
    reel_tile("slot_blur", symbols, len(CA.SLOT_SYMBOLS), coll)
    # the air hockey table's: the puck, a mallet (coloured by the game: its tint), a digit's segment (lit by it)
    puck = material("hockey_puck", color=(1.0, 0.76, 0.1), rough=0.3, emit=(1.0, 0.72, 0.08), strength=0.25)
    puck_edge = material("hockey_puck_edge", color=(0.62, 0.4, 0.04), rough=0.35)
    mallet = material("hockey_mallet", color=(0.9, 0.9, 0.9), rough=0.28, emit=(1.0, 1.0, 1.0), strength=0.12)
    mallet["tint"] = "mallet"
    rim = material("hockey_mallet_rim", color=(0.92, 0.92, 0.95), rough=0.35)
    led = material("hockey_led", color=(1.0, 1.0, 1.0), rough=0.4, emit=(1.0, 1.0, 1.0), strength=3.0)
    led["tint"] = "led"
    hockey_puck(puck, puck_edge, coll)
    hockey_mallet(mallet, rim, coll)
    hockey_segment(led, coll)
    # the claw machine's: its claw and gantry, joystick and button, and its prizes
    CP.crane_parts(coll)
    plush = CP.plush_all(coll)
    # the pinball tables': ball, flippers, plunger, bumper caps, targets, inserts
    pins = PP.pinball_parts(coll)
    log(f"{n} cards, their back, {len(CA.CHIPS)} chips and the button; roulette's wheel, ball, dolly and "
        f"{len(CA.WHEEL_CHIPS)} chips; {len(CA.SLOT_SYMBOLS)} reel symbols and a blur; the air hockey puck, mallet "
        f"and segment; the claw machine's claw, gantry and controls and {len(plush)} plush; {len(pins)} pinball "
        f"parts ({time.time() - t0:.0f} s)")
    AR.save_blend(os.path.join(out_dir, "poker_props.blend"))
    AR.export(os.path.join(out_dir, "poker_props.glb"), lights=False)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = [a for a in argv if not a.startswith("--")]
    main(args[0] if args else os.path.join(HERE, "export"))
