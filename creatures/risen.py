"""
The Risen - the horde of Larson's Game - as creatures of their own, not
people in the character's sheets: the dead got up again, gaunt and grey,
their burial clothes and their last clothes in rags, nothing in their hands
but their hands. Modelled and drawn as the Bortzal are (enemies.py,
creature_sprites.py): rigid parts on a small skeleton posed frame by frame,
24 views, pixel art in the game's 128 colours.

    risen_m1 .. risen_m3   men: a torn shirt and breeches, a shroud and its
                           wrappings, a soldier's coat with its buttons gone
    risen_f1 .. risen_f3   women: a torn dress, a shroud, an apron and a shawl
    risen_brute            a huge dead man in a scrap of plate, chains still
                           on his wrists, a cage of iron round his head
    risen_crawler_m, _f    legs dragged dead behind: on its belly, it pulls
                           itself along by its hands
    risen_bortzal_m, _f    a dead Bortzal, its club gone: it beats with its fists

Every one has the same six sheets the Bortzal have, so the game plays them
the same way: idle (swaying where it stands), walk (the shamble, arms out
before it, a foot dragging), run (a lurching lope, reaching), attack (both
arms up and clawing down: the blow lands at frame 4 of 7), hurt, fall.

The game tints the skin ("tint" in profile.json): grave green, ashen grey,
bruised blue - the Risen are not all of one colour.

    /opt/bpy52/bin/python creatures/risen.py passes CACHE [only=risen_m1] [threads=4]
    /opt/bpy52/bin/python creatures/risen.py draw CACHE \\
        /path/to/Larsons-Game/assets/sprites/objects [preview=creatures/previews]
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import creature_sprites as cs                                  # noqa: E402
from creature_sprites import Creature, Part, ellipsoid, tube, merge, rot  # noqa: E402
from critters import between, knee, apply, unit_tube          # noqa: E402
from animals import res_for, place, squash, ease, FRONT_LIT   # noqa: E402
from enemies import Bortzal, ring, LEATHER, IRON, HAIR        # noqa: E402

# grave-grey skin, a little green in it; the game tints it further
SKIN = ["#171618", "#41362f", "#64585a", "#9a9590", "#d8d4cf"]
BONE = ["#231c18", "#64585a", "#b8a28c", "#e0be8f", "#f6e0b5"]
GORE = ["#0b0b10", "#310303", "#601b17", "#7c3c24", "#a44f08"]
EYE = ["#011c10", "#2e3b1a", "#7e8850", "#b0b878", "#ffffff"]       # a pale, dead glow
MOUTH = ["#0b0b10", "#171618", "#231101", "#310303", "#601b17"]
CLOTH = {
    "m1": ["#231c18", "#4d2a14", "#98774a", "#b8a28c", "#e0be8f"],    # a linen shirt gone to rags
    "m2": ["#171618", "#41362f", "#9a9590", "#b8a28c", "#d8d4cf"],    # a shroud, once white
    "m3": ["#0b0b10", "#1a2438", "#2a3a58", "#4a5a78", "#7a8aa8"],    # a soldier's blue coat
    "f1": ["#310303", "#601b17", "#7c3c24", "#a44f08", "#d9740d"],    # a rust-red dress
    "f2": ["#171618", "#41362f", "#9a9590", "#b8a28c", "#d8d4cf"],    # a shroud
    "f3": ["#011c10", "#2e3b1a", "#4f5a2a", "#7e8850", "#b0b878"],    # a farm wife's green
    "brute": ["#120c08", "#2a1609", "#46260f", "#6a3c18", "#8f5a2a"],
    "crawler_m": ["#231101", "#4d2a14", "#6d4224", "#98774a", "#b8a28c"],
    "crawler_f": ["#171618", "#41362f", "#64585a", "#9a9590", "#d8d4cf"],
}
BREECH = {
    "m1": ["#120c08", "#3a2412", "#5a3a1c", "#7c5630", "#a07848"],
    "m3": ["#171618", "#231c18", "#41362f", "#64585a", "#918780"],
    "crawler_m": ["#120c08", "#3a2412", "#5a3a1c", "#7c5630", "#a07848"],
}
TINT = ["#171618", "#41362f", "#64585a", "#9a9590", "#d8d4cf"]


class Risen(Creature):
    """A dead man or woman, up again: gaunt, stooped, reaching."""
    light = FRONT_LIT
    fps = 10
    super = 3
    pivot = 0.95
    tint_mats = ("skin",)
    shiny = {"eye", "metal"}
    inner_lines = True

    def __init__(self, kind, female=False, big=1.0, crawls=False):
        self.kind = kind
        self.name = f"risen_{kind}"
        self.female = female
        self.big = big
        self.crawls = crawls
        self.res = res_for(2.9 * big)
        self.pivot = 0.95 * big if not crawls else 0.45
        self.states = {"idle": 6, "walk": 8, "run": 6, "attack": 7, "hurt": 3, "fall": 6}
        cloth = CLOTH.get(kind, CLOTH["m1"])
        self.ramps = {"skin": SKIN, "bone": BONE, "gore": GORE, "eye": EYE, "mouth": MOUTH, "cloth": cloth,
                      "breech": BREECH.get(kind, cloth), "leather": LEATHER, "metal": IRON, "hair": HAIR}
        s = big
        self.THIGH, self.SHIN = 0.44 * s, 0.42 * s
        self.UPPER, self.FORE = 0.31 * s, 0.3 * s
        self.HIP_Z = 0.9 * s
        self.chest_w = (0.15 if female else 0.18) * s
        self.hip_w = (0.15 if female else 0.13) * s

    # --- the model ---

    def build(self, sk):
        sk.add("root", None, (0, 0, 0))
        joints = ["pelvis", "torso", "head", "jaw"]
        for s in ("l", "r"):
            joints += [f"thigh_{s}", f"shin_{s}", f"foot_{s}", f"upper_{s}", f"fore_{s}", f"hand_{s}"]
        for j in joints:
            sk.add(j, None, (0, 0, 0))
        b = self.big
        cw, hw = self.chest_w, self.hip_w
        parts = [
            Part("hips", "skin", "pelvis", ellipsoid((0, 0, 0), (hw, 0.11 * b, 0.11 * b), 12, 8)),
            Part("belly", "skin", "torso", ellipsoid((0, 0.0, 0.12 * b), (cw * 0.8, 0.1 * b, 0.14 * b), 12, 8)),
            Part("chest", "skin", "torso", ellipsoid((0, -0.01, 0.36 * b), (cw, 0.12 * b, 0.17 * b), 14, 9)),
            Part("neck", "skin", "torso", tube([[0, 0.0, 0.5 * b], [0, -0.03, 0.6 * b]], 0.05 * b, seg=8)),
            Part("skull", "skin", "head", ellipsoid((0, 0.0, 0.1 * b), (0.1 * b, 0.115 * b, 0.12 * b), 12, 8)),
            Part("cheek_l", "skin", "head", ellipsoid((-0.055 * b, -0.07 * b, 0.05 * b), (0.035, 0.04, 0.04), 6, 5)),
            Part("cheek_r", "skin", "head", ellipsoid((0.055 * b, -0.07 * b, 0.05 * b), (0.035, 0.04, 0.04), 6, 5)),
            Part("brow", "skin", "head", ellipsoid((0, -0.085 * b, 0.13 * b), (0.085 * b, 0.04, 0.03), 10, 6)),
            Part("nose", "skin", "head", ellipsoid((0, -0.11 * b, 0.085 * b), (0.02, 0.03, 0.035), 6, 5)),
            # hollow eyes with the dead glow in them
            Part("socket_l", "mouth", "head", ellipsoid((-0.04 * b, -0.095 * b, 0.1 * b), (0.028, 0.012, 0.022), 8, 6)),
            Part("socket_r", "mouth", "head", ellipsoid((0.04 * b, -0.095 * b, 0.1 * b), (0.028, 0.012, 0.022), 8, 6)),
            Part("eye_l", "eye", "head", ellipsoid((-0.04 * b, -0.104 * b, 0.1 * b), (0.013, 0.008, 0.012), 6, 5)),
            Part("eye_r", "eye", "head", ellipsoid((0.04 * b, -0.104 * b, 0.1 * b), (0.013, 0.008, 0.012), 6, 5)),
            # the jaw hangs open: the mouth dark, the teeth showing
            Part("jaw", "skin", "jaw", ellipsoid((0, -0.06 * b, -0.03 * b), (0.075 * b, 0.07 * b, 0.045 * b), 10, 7)),
            Part("maw", "mouth", "head", ellipsoid((0, -0.1 * b, 0.02 * b), (0.045 * b, 0.02, 0.03 * b), 8, 5)),
            Part("teeth", "bone", "head", ellipsoid((0, -0.108 * b, 0.038 * b), (0.04 * b, 0.012, 0.01), 8, 4)),
        ]
        # the ribs and the spine, where the skin has gone thin
        for k, z in enumerate((0.28, 0.34, 0.4)):
            parts.append(Part(f"rib_{k}", "bone", "torso", tube(
                [[-cw * 0.85, -0.07 * b, z * b], [0, -0.125 * b, (z + 0.03) * b], [cw * 0.85, -0.07 * b, z * b]],
                0.012 * b, seg=5, cap=False)))
        parts.append(Part("spine", "bone", "torso", tube(
            [[0, 0.12 * b, 0.1 * b], [0, 0.135 * b, 0.3 * b], [0, 0.12 * b, 0.5 * b]], 0.02 * b, seg=6)))
        # a wound or two, dark
        parts.append(Part("wound", "gore", "torso", ellipsoid((cw * 0.4, -0.115 * b, 0.2 * b), (0.04, 0.012, 0.05),
                                                             8, 5)))
        parts.append(Part("bite", "gore", "torso", ellipsoid((-0.05 * b, -0.04, 0.55 * b), (0.03, 0.03, 0.025), 6, 5)))
        for s, side in ((-1, "l"), (1, "r")):
            parts.append(Part(f"ear_{side}", "skin", "head", ellipsoid((s * 0.1 * b, 0.0, 0.09 * b), (0.015, 0.03, 0.04),
                                                                      6, 5)))
            parts.append(Part(f"thigh_{side}", "skin", f"thigh_{side}", unit_tube(0.065 * b, 0.05 * b, 8)))
            parts.append(Part(f"shin_{side}", "skin", f"shin_{side}", unit_tube(0.048 * b, 0.035 * b, 8)))
            parts.append(Part(f"foot_{side}", "skin", f"foot_{side}", squash(unit_tube(0.04 * b, 0.045 * b, 8), kz=0.6)))
            parts.append(Part(f"upper_{side}", "skin", f"upper_{side}", unit_tube(0.045 * b, 0.038 * b, 8)))
            parts.append(Part(f"fore_{side}", "skin", f"fore_{side}", unit_tube(0.037 * b, 0.03 * b, 8)))
            # long, hooked fingers: a claw of a hand
            hand = merge(ellipsoid((0, 0.02, 0), (0.035 * b, 0.05 * b, 0.018 * b), 8, 6),
                         *[tube([[fx * b, 0.06 * b, 0], [fx * 1.2 * b, 0.11 * b, -0.012 * b],
                                 [fx * 1.25 * b, 0.135 * b, -0.04 * b]], [0.009 * b, 0.008 * b, 0.004 * b], seg=4)
                           for fx in (-0.024, -0.008, 0.008, 0.024)])
            parts.append(Part(f"hand_{side}", "skin", f"hand_{side}", hand))
            parts.append(Part(f"shoulder_{side}", "skin", "torso",
                              ellipsoid((s * (cw + 0.01), -0.01, 0.46 * b), (0.055 * b, 0.06 * b, 0.055 * b), 8, 6)))
        parts += self.clothes()
        return parts

    def clothes(self):
        k, b, cw, hw = self.kind, self.big, self.chest_w, self.hip_w
        out = []
        if k.startswith("brute"):
            # a scrap of plate: a breastplate dented in, one pauldron, chains on the wrists, an iron cage on the head
            out.append(Part("plate", "metal", "torso", ellipsoid((0, -0.03, 0.34 * b), (cw + 0.03, 0.13 * b, 0.15 * b),
                                                                 14, 8)))
            out.append(Part("pauldron", "metal", "torso", ellipsoid((-(cw + 0.03), -0.01, 0.48 * b),
                                                                    (0.09 * b, 0.09 * b, 0.065 * b), 10, 7)))
            out.append(Part("belt", "leather", "pelvis", ring(0.04 * b, hw + 0.015, 0.125 * b, r=0.025)))
            out.append(Part("kilt", "cloth", "pelvis", ellipsoid((0, 0, -0.1 * b), (hw + 0.03, 0.13 * b, 0.13 * b),
                                                                 12, 8)))
            for s in ("l", "r"):
                out.append(Part(f"shackle_{s}", "metal", f"fore_{s}", tube([[0, 0.75, 0], [0, 0.92, 0]],
                                                                          0.05 * b, seg=8)))
                out.append(Part(f"chain_{s}", "metal", f"fore_{s}", tube(
                    [[0, 0.85, 0], [0.02, 0.9, -0.12 * b], [0.0, 0.95, -0.26 * b]], 0.012 * b, seg=4)))
            out.append(Part("cage", "metal", "head", merge(
                ring(0.06 * b, 0.115 * b, 0.13 * b, r=0.012 * b),
                ring(0.17 * b, 0.105 * b, 0.12 * b, r=0.012 * b),
                tube([[0, -0.13 * b, 0.06 * b], [0, -0.12 * b, 0.2 * b], [0, 0.0, 0.25 * b], [0, 0.12 * b, 0.2 * b]],
                     0.012 * b, seg=4))))
            return out
        female = self.female
        if k in ("m2", "f2"):
            # a shroud: wound round, trailing in strips; wrappings on the arms
            out.append(Part("shroud", "cloth", "torso", ellipsoid((0, 0.0, 0.3 * b), (cw + 0.025, 0.135 * b, 0.25 * b),
                                                                  14, 9)))
            out.append(Part("shroud_low", "cloth", "pelvis", ellipsoid((0, 0, -0.12 * b), (hw + 0.04, 0.13 * b, 0.2 * b),
                                                                       12, 8)))
            for i, (x, y) in enumerate(((-0.08, -0.12), (0.06, -0.13), (0.1, 0.1), (-0.1, 0.11))):
                out.append(Part(f"strip_{i}", "cloth", "pelvis", tube(
                    [[x * b, y * b, -0.2 * b], [x * 1.2 * b, y * 1.1 * b, -0.4 * b], [x * b, y * b, -0.55 * b]],
                    [0.03 * b, 0.025 * b, 0.012 * b], seg=5)))
            for s in ("l", "r"):
                out.append(Part(f"wrap_{s}", "cloth", f"fore_{s}", tube([[0, 0.2, 0], [0, 0.6, 0]], 0.042 * b, seg=8)))
            out.append(Part("hood", "cloth", "head", ellipsoid((0, 0.03, 0.13 * b), (0.115 * b, 0.12 * b, 0.12 * b),
                                                              10, 7)))
            return out
        # a shirt or a dress, torn open across the ribs
        out.append(Part("shirt_back", "cloth", "torso", ellipsoid((0, 0.03, 0.34 * b), (cw + 0.015, 0.11 * b, 0.19 * b),
                                                                 14, 9)))
        out.append(Part("shirt_side_l", "cloth", "torso", ellipsoid((-cw * 0.75, -0.02, 0.3 * b),
                                                                   (0.06 * b, 0.12 * b, 0.2 * b), 8, 7)))
        out.append(Part("shirt_side_r", "cloth", "torso", ellipsoid((cw * 0.75, -0.02, 0.3 * b),
                                                                   (0.06 * b, 0.12 * b, 0.2 * b), 8, 7)))
        out.append(Part("shirt_low", "cloth", "torso", ellipsoid((0, 0.0, 0.1 * b), (cw * 0.85, 0.11 * b, 0.1 * b),
                                                                12, 7)))
        for s in ("l", "r"):
            out.append(Part(f"sleeve_{s}", "cloth", f"upper_{s}", tube([[0, 0.0, 0], [0, 0.75, 0]], 0.055 * b, seg=8)))
        if female or k.startswith("crawler_f"):
            if not self.crawls:
                # a skirt to the shins, its hem torn
                out.append(Part("skirt", "cloth", "pelvis", ellipsoid((0, 0, -0.22 * b), (hw + 0.07, 0.17 * b, 0.32 * b),
                                                                      14, 9)))
            else:
                # dragged behind her, the skirt is torn in two and clings to each leg
                out.append(Part("skirt_seat", "cloth", "pelvis", ellipsoid((0, 0, -0.02), (hw + 0.04, 0.13 * b, 0.13 * b),
                                                                           12, 7)))
                for s in ("l", "r"):
                    out.append(Part(f"skirt_{s}", "cloth", f"thigh_{s}", tube([[0, -0.05, 0], [0, 1.1, 0]],
                                                                              [0.09 * b, 0.075 * b], seg=8)))
            if k == "f3":
                out.append(Part("apron", "leather", "pelvis", ellipsoid((0, -0.15 * b, -0.18 * b),
                                                                       (hw * 0.8, 0.03, 0.26 * b), 10, 6)))
                out.append(Part("shawl", "leather", "torso", ellipsoid((0, 0.02, 0.47 * b), (cw + 0.05, 0.13 * b, 0.07 * b),
                                                                      12, 6)))
            out.append(Part("hair", "hair", "head", merge(
                ellipsoid((0, 0.03, 0.15 * b), (0.11 * b, 0.12 * b, 0.1 * b), 10, 6),
                tube([[-0.08 * b, 0.05, 0.1 * b], [-0.1 * b, 0.06, -0.08 * b], [-0.08 * b, 0.04, -0.2 * b]],
                     [0.03 * b, 0.025 * b, 0.01 * b], seg=5),
                tube([[0.08 * b, 0.05, 0.1 * b], [0.11 * b, 0.07, -0.06 * b], [0.09 * b, 0.05, -0.18 * b]],
                     [0.03 * b, 0.025 * b, 0.01 * b], seg=5),
                tube([[0, 0.1 * b, 0.12 * b], [0, 0.14 * b, -0.05 * b], [0, 0.12 * b, -0.22 * b]],
                     [0.04 * b, 0.03 * b, 0.01 * b], seg=5))))
        else:
            # breeches, torn at the knee; a few clumps of hair left
            for s in ("l", "r"):
                out.append(Part(f"breech_{s}", "breech", f"thigh_{s}", tube([[0, -0.05, 0], [0, 1.02, 0]],
                                                                            0.072 * b, seg=8)))
            out.append(Part("breech_seat", "breech", "pelvis", ellipsoid((0, 0, -0.02), (hw + 0.02, 0.12 * b, 0.12 * b),
                                                                         12, 8)))
            out.append(Part("hair", "hair", "head", merge(
                ellipsoid((-0.05 * b, 0.04, 0.18 * b), (0.05, 0.06, 0.035), 6, 5),
                ellipsoid((0.04 * b, 0.06, 0.16 * b), (0.05, 0.05, 0.04), 6, 5))))
            if k == "m3":
                # the soldier's coat: its skirts, its belt across
                out.append(Part("coat_tails", "cloth", "pelvis", ellipsoid((0, 0.06, -0.12 * b),
                                                                          (hw + 0.05, 0.1 * b, 0.2 * b), 12, 7)))
                out.append(Part("crossbelt", "leather", "torso", tube(
                    [[cw * 0.9, -0.11 * b, 0.48 * b], [0, -0.135 * b, 0.3 * b], [-cw * 0.85, -0.1 * b, 0.12 * b]],
                    0.02 * b, seg=5)))
        return out

    # --- the poses ---

    def frame(self, bob=0.0, lean=14.0, twist=0.0, head=(0.0, 0.0), jaw=12.0, feet=None, hand_l=None, hand_r=None,
              shift=0.0, tip=0.0, low=0.0):
        """Every joint placed: the pelvis `bob` higher (and `low` lower still: on its belly), the torso
        leant `lean` forward and turned `twist`, the feet at (forward, up) from their rest, the hands at
        points in its own space (x to its side, y back, z up); `tip` takes it over backwards."""
        out = {}
        b = self.big
        feet = feet or {}
        P = place((0, shift, self.HIP_Z + bob - low), 0, 0, twist * 0.3)
        T = P @ place((0, 0, 0.05 * b), lean, 0, twist)
        out["pelvis"], out["torso"] = P, T
        H = T @ place((0, -0.03 * b, 0.6 * b), head[0] - lean * 0.5, 0, head[1])
        out["head"] = H
        out["jaw"] = H @ place((0, 0, 0), -jaw, 0, 0)
        for s, side in ((-1, "l"), (1, "r")):
            hip = apply(P, (s * 0.085 * b, 0, -0.04 * b))
            fy, fz = feet.get(side, (0.0, 0.0))
            heel = np.array([s * 0.12 * b, fy + 0.06 * b + shift, fz + 0.035 * b])
            toe = np.array([s * 0.13 * b, fy - 0.12 * b + shift, fz + 0.03 * b])
            if self.crawls:
                # the legs dragged dead behind it, the toes down
                heel = np.array([s * 0.16 * b, fy + 0.95 * b + shift, fz + 0.09 * b])
                toe = np.array([s * 0.17 * b, fy + 1.08 * b + shift, fz + 0.02 * b])
            ank = heel + np.array([0, -0.02, 0.04 * b])
            bend = (s * 0.3, -1.0, 0.0) if not self.crawls else (s * 0.2, 0.0, -1.0)
            kn = knee(hip, ank, self.THIGH, self.SHIN, bend)
            out[f"thigh_{side}"] = between(hip, kn)
            out[f"shin_{side}"] = between(kn, ank)
            out[f"foot_{side}"] = between(heel, toe)
        rest = {"l": (-0.25 * b, -0.12 * b, 0.62 * b + bob), "r": (0.25 * b, -0.12 * b, 0.62 * b + bob)}
        hands = {"l": np.asarray(hand_l if hand_l is not None else rest["l"], float),
                 "r": np.asarray(hand_r if hand_r is not None else rest["r"], float)}
        for s, side in ((-1, "l"), (1, "r")):
            sh = apply(T, (s * (self.chest_w + 0.02), -0.01, 0.46 * b))
            h = hands[side] + np.array([0, shift, 0])
            d = h - sh
            reach = self.UPPER + self.FORE - 0.01
            if np.linalg.norm(d) > reach:
                h = sh + d / np.linalg.norm(d) * reach
            el = knee(sh, h, self.UPPER, self.FORE, (s * 0.8, 0.6, -0.5))
            out[f"upper_{side}"] = between(sh, el)
            fore_dir = (h - el) / max(np.linalg.norm(h - el), 1e-9)
            out[f"fore_{side}"] = between(el, h)
            out[f"hand_{side}"] = between(h, h + fore_dir * 0.001) @ np.diag([1.0, 1000.0, 1.0, 1.0])
        if tip:
            G = np.eye(4)
            G[:3, :3] = rot(-84 * tip, 0, 0)
            G[:3, 3] = (0, -0.85 * tip * b, 0.12 * tip * b)
            out = {k: G @ v for k, v in out.items()}
        return out

    def step(self, t, stride, lift, duty=0.6, drag=0.0):
        """Where each foot is at `t` of a stride; `drag`: the right foot scuffs along, hardly lifted."""
        feet = {}
        for side, ph in (("l", 0.0), ("r", 0.5)):
            u = (t - ph) % 1.0
            up = lift * (1 - drag if side == "r" else 1)
            if u < duty:
                feet[side] = (-stride / 2 + stride * (u / duty), 0.0)
            else:
                s = (u - duty) / (1 - duty)
                feet[side] = (stride / 2 - stride * ease(s), up * math.sin(math.pi * s))
        return feet

    def pose(self, state, f):
        if self.crawls:
            return self.crawl(state, f)
        b = self.big
        n = self.states[state]
        t = f / n
        w = 2 * math.pi * t
        if state == "idle":
            sway = math.sin(w)
            return self.frame(bob=0.01 * math.cos(2 * w), lean=16 + 3 * sway, twist=6 * sway,
                              head=(10 + 4 * math.sin(w + 1), 18 * sway), jaw=10 + 6 * (0.5 + 0.5 * math.sin(2 * w)),
                              hand_l=(-0.24 * b, -0.18 * b, 0.6 * b), hand_r=(0.26 * b, -0.1 * b, 0.56 * b - 0.02 * sway),
                              feet={"l": (-0.04, 0.0), "r": (0.06, 0.0)})
        if state in ("walk", "run"):
            run = state == "run"
            feet = self.step(t, (0.62 if run else 0.38) * b, (0.16 if run else 0.06) * b, 0.45 if run else 0.62,
                             drag=0.0 if run else 0.8)
            lurch = math.sin(w)
            bb = (0.035 if run else 0.022) * math.cos(2 * w) * b
            # the arms held out before it, reaching, out of step with each other
            reach = (-0.52 if run else -0.42) * b
            hl = (-0.16 * b, reach + 0.06 * lurch * b, (1.0 if run else 0.98) * b + 0.05 * math.sin(w + 0.7) * b)
            hr = (0.17 * b, reach - 0.06 * lurch * b, (0.95 if run else 0.94) * b + 0.05 * math.sin(w + 2.3) * b)
            return self.frame(bob=bb - (0.04 if run else 0.02) * b, lean=34 if run else 18,
                              twist=(10 if run else 12) * lurch, head=(8 if run else 14, (6 if run else 14) * lurch),
                              jaw=18 if run else 12, feet=feet, hand_l=hl, hand_r=hr)
        if state == "attack":
            # both arms up and over, clawing down and at her
            up = [0.2, 0.75, 1.0, 0.6, -0.2, -0.1, 0.1][f]
            fwd = [-0.3, -0.18, -0.1, -0.45, -0.62, -0.5, -0.35][f]
            lean = [18, 10, 6, 26, 40, 32, 22][f]
            hz = (0.6 + 0.85 * up) * b
            return self.frame(lean=lean, head=(-6 if f in (1, 2) else 10, 0), jaw=[14, 26, 34, 34, 22, 16, 12][f],
                              hand_l=(-0.2 * b, fwd * b, hz), hand_r=(0.2 * b, (fwd - 0.04) * b, hz - 0.04 * b),
                              bob=-0.04 * b if f in (4, 5) else 0.0, feet={"l": (-0.14, 0.0), "r": (0.12, 0.0)})
        if state == "hurt":
            k = [1.0, 0.7, 0.25][f]
            return self.frame(lean=16 - 28 * k, head=(-16 * k, 14 * k), bob=-0.03 * k, shift=0.08 * k, jaw=26 * k + 10,
                              hand_l=(-0.32 * b, -0.05 * b + 0.1 * k, 0.7 * b + 0.25 * k),
                              hand_r=(0.32 * b, -0.05 * b + 0.1 * k, 0.66 * b + 0.2 * k),
                              feet={"l": (0.06 * k, 0.0), "r": (-0.1 * k, 0.0)})
        k = [0.0, 0.2, 0.5, 0.8, 0.97, 1.0][f]
        return self.frame(lean=16 - 22 * k, head=(-22 * k, 0), tip=k, jaw=12 + 20 * k,
                          hand_l=(-0.28 * b - 0.25 * k, -0.12 * b + 0.1 * k, 0.6 * b + 0.45 * k),
                          hand_r=(0.28 * b + 0.25 * k, -0.12 * b + 0.1 * k, 0.6 * b + 0.42 * k),
                          feet={"l": (-0.06 * k, 0.0), "r": (0.05 * k, 0.0)})

    def crawl(self, state, f):
        """On its belly: the torso along the ground, the head up, the hands pulling it on."""
        b = self.big
        n = self.states[state]
        t = f / n
        w = 2 * math.pi * t
        low = self.HIP_Z - 0.16 * b
        if state in ("idle", "walk", "run"):
            run = state == "run"
            pace = 0.0 if state == "idle" else (0.34 if run else 0.24) * b
            sway = math.sin(w)
            # each hand reaches out, claws down, and pulls back past the shoulder - one, then the other
            hands = {}
            for side, ph, s in (("l", 0.0, -1), ("r", 0.5, 1)):
                u = (t + ph) % 1.0
                if state == "idle":
                    hands[side] = (s * 0.26 * b, -0.42 * b + 0.03 * math.sin(w + ph * 6), 0.06 * b)
                elif u < 0.5:
                    a = u / 0.5
                    hands[side] = (s * 0.24 * b, (-0.56 + 0.4 * a) * b * (1 + pace), 0.04 * b)
                else:
                    a = (u - 0.5) / 0.5
                    hands[side] = (s * 0.26 * b, (-0.16 - 0.4 * ease(a)) * b * (1 + pace),
                                   0.04 * b + 0.12 * b * math.sin(math.pi * a))
            return self.frame(low=low, bob=0.02 * b * math.cos(2 * w), lean=78 + 2 * sway, twist=8 * sway,
                              head=(-58 + 6 * sway, 10 * sway), jaw=16 + 8 * (0.5 + 0.5 * math.sin(2 * w)),
                              hand_l=hands["l"], hand_r=hands["r"],
                              feet={"l": (0.03 * sway, 0.0), "r": (-0.03 * sway, 0.0)})
        if state == "attack":
            # it rears up on its arms and snaps and claws at her ankles
            up = [0.0, 0.4, 0.8, 1.0, 0.6, 0.3, 0.1][f]
            return self.frame(low=low - 0.1 * b * up, lean=78 - 30 * up, head=(-58 + 30 * up, 0),
                              jaw=[16, 26, 36, 40, 30, 20, 16][f],
                              hand_l=(-0.2 * b, (-0.5 - 0.15 * up) * b, 0.04 * b + 0.3 * up * b),
                              hand_r=(0.2 * b, (-0.55 - 0.18 * up) * b, 0.06 * b + 0.25 * up * b))
        if state == "hurt":
            k = [1.0, 0.6, 0.2][f]
            return self.frame(low=low, lean=78 - 14 * k, head=(-58 - 14 * k, 12 * k), shift=0.08 * k, jaw=30 * k + 12,
                              hand_l=(-0.32 * b, -0.36 * b, 0.1 * b + 0.1 * k), hand_r=(0.32 * b, -0.34 * b, 0.1 * b))
        k = [0.0, 0.3, 0.6, 0.85, 1.0, 1.0][f]
        return self.frame(low=low + 0.08 * b * k, lean=78 + 10 * k, head=(-58 + 40 * k, 20 * k), jaw=16 + 24 * k,
                          hand_l=(-0.4 * b, -0.3 * b, 0.02 * b), hand_r=(0.42 * b, -0.28 * b, 0.02 * b))


class RisenBortzal(Bortzal):
    """A dead Bortzal: grey, its club gone, beating with its fists."""
    tint_mats = ("skin",)

    def __init__(self, sex):
        super().__init__(sex, 3 if sex == "m" else 1)
        self.name = f"risen_bortzal_{sex}"
        self.bow = False
        self.ramps = dict(self.ramps, skin=SKIN, eye=EYE)

    def build(self, sk):
        parts = super().build(sk)
        return [p for p in parts if p.name not in ("club", "studs")]

    def pose(self, state, f):
        if state == "attack":
            # both fists brought down from overhead
            up = [0.2, 0.8, 1.0, 0.55, -0.15, -0.1, 0.1][f]
            fwd = [-0.25, -0.1, -0.02, -0.4, -0.66, -0.52, -0.3][f]
            lean = [18, 8, 3, 24, 42, 34, 22][f]
            hz = 0.55 + 0.95 * up
            return self.frame(lean=lean, hand_l=(-0.2, fwd, hz), hand_r=(0.22, fwd - 0.03, hz - 0.03),
                              head=(-6 if f in (1, 2) else 4, 0), bob=-0.04 if f in (4, 5) else 0.0,
                              feet={"l": (-0.12, 0.0), "r": (0.1, 0.0)})
        return super().pose(state, f)


CREATURES = ([Risen(k) for k in ("m1", "m2", "m3")] + [Risen(k, female=True) for k in ("f1", "f2", "f3")]
             + [Risen("brute", big=1.28), Risen("crawler_m", crawls=True),
                Risen("crawler_f", female=True, crawls=True)]
             + [RisenBortzal("m"), RisenBortzal("f")])


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(cs.main(argv, CREATURES, __doc__))
