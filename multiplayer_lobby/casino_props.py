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

Their pictures: casino_art.py's poker_cards.png (also the game's own assets/casino/poker_cards.png,
for the cards on the screen) and casino_chips.png.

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


def main(out_dir):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    for name, img in (("poker_cards.png", CA.deck()), ("casino_chips.png", CA.chips())):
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
    log(f"{n} cards, their back, {len(CA.CHIPS)} chips and the button ({time.time() - t0:.0f} s)")
    AR.save_blend(os.path.join(out_dir, "poker_props.blend"))
    AR.export(os.path.join(out_dir, "poker_props.glb"), lights=False)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = [a for a in argv if not a.startswith("--")]
    main(args[0] if args else os.path.join(HERE, "export"))
