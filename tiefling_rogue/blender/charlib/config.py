"""Shared constants: palette, proportions, build quality settings and paths.

All dimensions are in metres. The character faces -Y (Blender "Front" view),
+Z is up and her left side is +X.
"""
import os
from dataclasses import dataclass

CHARACTER_NAME = "TieflingRogue"

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT_DIR = os.path.join(REPO_ROOT, "output")
DEFAULT_BLEND = os.path.join(OUTPUT_DIR, "tiefling_rogue.blend")
SCREENSHOT_DIR = os.path.join(OUTPUT_DIR, "screenshots")


def srgb(hex_str):
    """'#RRGGBB' -> linear RGBA tuple (Blender colour sockets are linear)."""
    h = hex_str.lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i:i + 2], 16) / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return (out[0], out[1], out[2], 1.0)


# Colour palette sampled from the reference sheet (left to right / top to bottom).
PALETTE_HEX = {
    "skin": "#D98B88",
    "hair": "#3E2A22",
    "leather_dark": "#3A2E27",
    "olive": "#5E5B3C",
    "leather_taupe": "#4F463E",
    "horn": "#B5585C",
    "skin_light": "#E2A48D",
    "grey": "#8C8680",
}
PALETTE = {k: srgb(v) for k, v in PALETTE_HEX.items()}

# Extra material colours not in the swatch strip but visible in the art.
EXTRA_HEX = {
    "leather_boot": "#4A372B",
    "leather_belt": "#5A3B28",
    "leather_pack": "#6A3E26",
    "lace": "#241A14",
    "brass": "#B08A4E",
    "steel": "#A9ADB2",
    "lips": "#B0555A",
    "iris": "#5C7438",
    "potion": "#A3121C",
    "paper": "#D8C49A",
    "cloth_red": "#8E1F1C",
    "blanket": "#4E5A66",
    "canvas": "#6B6450",
    "wood": "#5C3A21",
    "flame": "#FFB24A",
    "horn_cup": "#E8D9B5",
}
EXTRA = {k: srgb(v) for k, v in EXTRA_HEX.items()}

# ---------------------------------------------------------------------------
# Body landmarks (heights include the 2.5 cm boot sole the body stands on).
# ---------------------------------------------------------------------------
SOLE = 0.025            # foot bottom sits on top of the boot sole
BODY_HEIGHT = 1.68      # crown height above the foot bottom
Z_CROWN = SOLE + BODY_HEIGHT

# Extra leg length (m) applied after draping; the character is then rescaled
# so the crown stays at Z_CROWN. Raises the crotch to ~48% of body height,
# closer to the heroic proportions of the reference sheet. (TORSO_LIFT below
# lengthens the legs as well; the two together make the legs 7 cm longer.)
LEG_STRETCH = 0.036

# Torso raised relative to the head after draping (proportions.lift_torso):
# a shorter neck and correspondingly longer legs.
TORSO_LIFT = 0.034

# Hand edits made in Blender and captured with blender/capture_edits.py
# (files in blender/assets/), re-applied on every build in this order.
HAND_EDITS = ["face_edit_1"]

LANDMARKS = {  # modelling heights before LEG_STRETCH is applied
    "crown": Z_CROWN,
    "chin": 1.482,
    "eyes": 1.594,
    "shoulder": 1.395,
    "bust": 1.255,
    "underbust": 1.185,
    "waist": 1.075,
    "navel": 1.030,
    "hip": 0.880,
    "crotch": 0.800,
    "knee": 0.490,
    "ankle": 0.090,
}


@dataclass
class BuildSettings:
    quick: bool = False
    seed: int = 7
    voxel_body: float = 0.0032     # body union remesh resolution
    voxel_proxy: float = 0.008     # collision / garment shell resolution
    sim_scale: float = 1.0         # multiplies cloth frame counts
    hair_clumps: int = 600          # hair guides (each also a ribbon in the underlayer)
    hair_strands_per_guide: int = 36
    props: bool = True

    @classmethod
    def make(cls, quick=False, seed=7, props=True):
        if quick:
            return cls(quick=True, seed=seed, voxel_body=0.006, voxel_proxy=0.011,
                       sim_scale=0.5, hair_clumps=220, hair_strands_per_guide=10, props=props)
        return cls(seed=seed, props=props)
