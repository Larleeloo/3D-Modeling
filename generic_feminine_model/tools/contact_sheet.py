"""
Contact sheets of the drawn pixel art: an outfit's layers stacked in the
game's draw order, frame by frame, straight from Larson's Game's sheets - to
check a state as the game will show it, or to make a picture for the docs.
Plain Python with Pillow (the bpy module's Python has it).

  python tools/contact_sheet.py OUT.png SIZE CELLS [SCALE] [PER_ROW]

  SIZE      128 or 64 (the _px128 / _px64 sheets)
  CELLS     state:view:frame,...  e.g. axe_jump:middle_se:0,axe_jump:middle_se:7
            (frames from 0; views as in the file names: side_s, middle_se, top_n ...)
  SCALE     pixels a sheet pixel (default 2), PER_ROW cells a row (default 8)

  GAME=<Larsons-Game>/assets/sprites (default: beside this repository)
  OUTFIT=<a wardrobe.json> (default: Larsons-Game's config/wardrobe.json)
  LEFT=1 draws the left-handed (_lh) sheets

A weapon stance's state is drawn with its weapon in place of the wardrobe's
carried items, and the free states (emotes, pick-ups) with empty hands, as
the game does (feminine_model_states.renders / STANCE_ITEMS).
"""

import json
import os
import sys
import importlib
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("MODEL_DIR", os.path.dirname(HERE))
PREFIX = os.environ.get("PREFIX", "feminine_model")
sys.path.insert(0, MODEL)
ST = importlib.import_module(f"{PREFIX}_states")
GAME_REPO = os.path.normpath(os.path.join(MODEL, "..", "..", "Larsons-Game"))
ROOT = os.environ.get("GAME", os.path.join(GAME_REPO, "assets", "sprites"))
OUTFIT = json.load(open(os.environ.get("OUTFIT", os.path.join(GAME_REPO, "config", "wardrobe.json"))))
LEFT = os.environ.get("LEFT") == "1"
# the game's draw order (Slot); the cape goes first while she faces the camera
ORDER = ["body", "underwear", "bra", "shoes", "pants", "chainmail_legs", "leg_plating", "shirt", "chainmail",
         "chestplate", "belt", "necklace", "gloves", "wristwear",
         "wristwear_left", "sheath", "ears", "earrings", "nose", "eyes", "eyebrows", "makeup", "mouth", "hair",
         "eyewear", "hat", "other", "carry_left", "carry_right"]


def frame(slot, item, n, state, view, f):
    path = os.path.join(ROOT, slot, f"{item}_px{n}{'_lh' if LEFT else ''}", f"{state}_{view}.png")
    if not os.path.exists(path):
        return None
    im = Image.open(path).convert("RGBA")
    cols = im.size[0] // n
    f = min(f, ST.frames(state) - 1)
    return im.crop(((f % cols) * n, (f // cols) * n, (f % cols) * n + n, (f // cols) * n + n))


def stack(n, state, view, f, outfit=OUTFIT):
    stance = ST.STATE[state]["stance"]
    out = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    order = list(ORDER)
    elev, direction = view.split("_")
    order.remove("other")
    order.insert(0 if elev != "top" and direction in ("s", "se", "sw") else order.index("hair"), "other")
    if LEFT:
        a, b = order.index("carry_left"), order.index("carry_right")
        order[a], order[b] = order[b], order[a]
    for slot in order:
        item = outfit.get(slot)
        if slot.startswith("carry"):
            item = None if stance == "free" else item if stance == "sword" else \
                (item if item and ST.renders(f"{slot}/{item}", state) else None) if stance == "blade" else \
                ST.STANCE_ITEMS[stance].get(slot)
        if not item:
            continue
        fr = frame(slot, item, n, state, view, f)
        if fr is not None:
            out.alpha_composite(fr)
    return out


def main():
    out, n, cells = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
    scale = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    per_row = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    rows = (len(cells) + per_row - 1) // per_row
    W = Image.new("RGBA", (per_row * n * scale, rows * (n * scale + 14)), (150, 160, 172, 255))
    d = ImageDraw.Draw(W)
    for i, c in enumerate(cells):
        state, view, f = c.split(":")
        im = stack(n, state, view, int(f)).resize((n * scale, n * scale), Image.NEAREST)
        x, y = (i % per_row) * n * scale, (i // per_row) * (n * scale + 14)
        W.alpha_composite(im, (x, y + 14))
        d.text((x + 3, y + 1), f"{state} {f}", fill=(30, 30, 40))
    W.convert("RGB").save(out)
    print("contact sheet", out, W.size)


if __name__ == "__main__":
    main()
