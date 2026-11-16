"""
Step 14b - the pixel-art sprites: every item of the game sprites drawn as pixel
art, in 128 x 128 and 64 x 64 frames, from the data masculine_model_pixel_passes.py
rendered (step 14a) - right-handed, and mirrored for a left-handed character.

* Flat materials. Each item's surface colours are grouped into its few
  materials (k-means over the item's colours in every frame, separately for
  each of its colour channels - see below) and every pixel takes its
  material's colour, made more saturated: no texture noise, the same colours in
  every frame.
* Cel shading. Each material in three bands - light, mid, shadow - by how the
  (lightly smoothed) surface faces one light from the upper left of the
  picture. Shadows lean towards blue-violet and lights towards gold (hue
  shifting); glowing pixels get a fourth, brighter shade; lone pixels are
  merged into their neighbours.
* Line art, one pixel wide, on the item's own pixels: round its silhouette,
  wherever it passes in front of something farther away (a holdout, or another
  part of itself - an arm over the chest), and where something it is layered
  over stands in front of it or against it - unless that layer already has a
  line there. So layered sprites get one line at every edge, never two. Face
  parts are never outlined against the face. Lines are a dark shade of the
  colour they edge.
* Colours that change. Every material belongs to a colour channel of its item
  (the passes' AOV): "own" - what the item's slot colour picks (a shirt's
  cloth, a mouth's lips, the hair), "skin" - the skin tone, wherever skin
  shows (body, ears, nose, round the lips), or fixed (teeth, a boot's sole,
  brass). Each channel can take any of the fourteen hair colours (the model's
  thirteen and royal blue; jewellery gold or silver too): a material is moved
  to the colour, keeping how much lighter or darker, more or less saturated
  and which way off in hue it was from its channel's main material. Hair is
  drawn from where each pixel is along its strands (the passes' encoding), so
  every hair colour - roots, lengths, ends, dip-dyed ombres - comes out as the
  Blender hair colour does.
* One palette of 128 colours for everything - all items, every colour
  option, both sizes, both hands - by k-means (in OKLab) over every shade of
  every material in every colour: 100 for fills and 28 darks for the lines.
  The items' own colours are clustered first (36 fills, 16 lines) so the
  options cannot crowd them out; the other fills are shared out among the
  colour options, a few each, and an option's colours snap only to its own or
  to the items' own colours - never to another option's, so royal and
  electric blue stay two colours. Colours are brought inside sRGB by lowering
  their chroma, keeping lightness and hue, before any of this.

Sheets are palette PNGs whose palette entries are the item's colour LABELS
(one per material and band, one per material and line kind), coloured with
the item's own colours: index 0 is transparent, 1 the renders' near-invisible
empty-frame marker, 2.. the labels. Beside the sheets, variants.json gives
every label's colour in every option of every channel, so the game recolours
an item by swapping its sheets' palette - no sheet per colour.

Same sheets, names, frame counts and framing as the 512-pixel set (feet 87.5 %
down a side frame), each size in its own item folder beside the original with
a profile.json saying so: hat/straw_sun_hat_px128/, hat/straw_sun_hat_px64/;
the left-handed character's in hat/straw_sun_hat_px128_lh/ ... For those the
data is mirrored (the view from the other side, turned over, normals too, so
the light still comes from the upper left) and drawn from the item's
anatomical twin: the sword in a left-handed character's left hand is the
right-hand sword mirrored, the bangle on its left wrist the right one's.

Usage (Python with numpy and Pillow; Blender's own Python does too):
  python masculine_model_pixel_art.py CACHE_DIR SPRITES_DIR [items=hat,sword] \\
      [sizes=128,64] [hands=right,left] [states=idle,walk] [palette=pixel_palette.json]

The palette is built from every item in the cache and saved as
pixel_palette.json/.png/.gpl beside this script; with palette= an existing one
is used instead (so redrawing one item keeps the colours of the rest).

A cache of the cutscene close-ups (masculine_model_pixel_passes.py ... closeup)
says so in its framing.json: its sheets are drawn for its clips and its one
view, right-handed only (a cutscene draws the character on the right as the
mirror image), with the close framing in every profile.json - into the
game's assets/closeups/ rather than assets/sprites/. Close up an eye is drawn
as one, not as a dot of its iris colour: it keeps its white, its upper edge is
a dark line (the lashes), and its colours are aimed at the iris.
"""

import ast
import itertools
import json
import os
import sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

SLOTS = ["body", "underwear", "bra", "shoes", "pants", "chainmail_legs", "leg_plating", "shirt",
         "chainmail", "chestplate", "belt", "necklace", "gloves", "wristwear", "wristwear_left", "sheath", "ears", "earrings", "nose", "eyes", "eyebrows",
         "makeup", "mouth", "hair", "eyewear", "hat", "other", "carry_left", "carry_right"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import masculine_model_states as ST          # noqa: E402  (every state, plain Python)
STATES = {name: ST.frames(name) for name in ST.STATE}
ELEVATIONS = ("side", "middle", "top")
DIRECTIONS = ("s", "se", "e", "ne", "n", "nw", "w", "sw")
TOP_FROM = {"s": ("s", 0), "e": ("s", 1), "n": ("s", 2), "w": ("s", 3),
            "se": ("se", 0), "ne": ("se", 1), "nw": ("se", 2), "sw": ("se", 3)}
# the view of a mirrored character from a direction is the mirror image of the
# character from this one
MIRROR = {"s": "s", "se": "sw", "e": "w", "ne": "nw", "n": "n", "nw": "ne", "w": "e", "sw": "se"}
# a left-handed character wears in each slot the mirror image of what the
# right-handed one wears in this one
TWIN_SLOT = {"carry_left": "carry_right", "carry_right": "carry_left",
             "wristwear": "wristwear_left", "wristwear_left": "wristwear"}
TWIN_ITEM = {"sheath/sword_left_hip": "sheath/sword_right_hip",
             "sheath/sword_right_hip": "sheath/sword_left_hip"}
SUMMARY = 128
SUFFIX = {128: "_px128", 64: "_px64"}
HAND_SUFFIX = {"right": "", "left": "_lh"}

# How much of a pixel an item must cover to be drawn there. Small and thin
# things (a blade, a hoop, an eye, a chain) would vanish at half.
COVER = {"default": 0.5, "eyes": 0.3, "mouth": 0.3, "nose": 0.4, "earrings": 0.25,
         "wristwear": 0.3, "wristwear_left": 0.3, "carry_right": 0.3, "carry_left": 0.3,
         "gloves": 0.4, "necklace": 0.2, "eyebrows": 0.3, "makeup": 0.3, "belt": 0.4,
         "eyewear": 0.3}
# ... and at one size: at 64 the hat's brim seen edge-on is under half a pixel
COVER_AT = {64: {"hat": 0.25}}
# A depth step, in model units (1.70 m), that makes a line: the nearer pixel
# is in front of the other by more than this, beyond what the surface's own
# slope explains.
STEP = {128: 0.045, 64: 0.07}
TOP_STEP = 1.8                     # from above, everything is stacked in depth
NO_INNER_LINES = {"hair"}          # strands: every pixel is a depth step
# held and hanging things, and a chain: no lines where under 3 px across a diagonal
SLIM_SLOTS = {"carry_left", "carry_right", "sheath", "necklace"}
FACE_SLOTS = {"ears", "earrings", "nose", "eyes", "eyebrows", "makeup", "mouth"}
# features on the face itself, filling its cut-outs or painted on it: no lines
# at all (what is round them in their own render is the face, not empty space)
UNLINED = {"ears", "nose", "eyes", "mouth", "eyebrows", "makeup"}
# Drawing the cutscene close-ups (a face some 50 pixels tall, not 12): an eye
# keeps its white instead of being all iris, and its upper edge is drawn as a
# line - the lashes (set by main() from the cache's framing.json)
CLOSE = False
# how many materials an item's own colours are grouped into
MATERIALS = {"default": 3, "body": 2, "underwear": 2, "bra": 3, "shoes": 2, "pants": 2,
             "shirt": 2, "gloves": 2, "wristwear": 2, "wristwear_left": 2, "ears": 2,
             "earrings": 2, "necklace": 1, "belt": 1, "sheath": 1, "nose": 2, "eyes": 3,
             "eyebrows": 1, "makeup": 2, "mouth": 2, "hair": 1, "hat": 2, "other": 2,
             "carry_left": 2, "carry_right": 2}
# normals are averaged over this many summary pixels (at 128) before banding
SMOOTH = {"default": 1, "hair": 2, "carry_right": 2, "carry_left": 2}
# a material's lightness, scaled: hair kept well darker than skin, so a face
# framed by it still reads at 64 pixels
LIGHTNESS = {"hair": 0.78}
# and its saturation: the flannel's plaid averages out to a dusty red
CHROMA = {"shirt": 1.3}
# colours too, for textures that are only noise at this size (a plaid, denim,
# strands of hair, wool) - not for things with small parts (a hat's ribbon)
COLOUR_SMOOTH = {"shirt": 2, "pants": 1, "hair": 1, "other": 1}

LIGHT = np.array([-0.55, 0.62, 0.56])  # camera space: x right, y up, z to the viewer
LIGHT /= np.linalg.norm(LIGHT)
BANDS = (0.4, -0.05)                  # light above the first, shadow below the second

# ---- colour channels (codes of masculine_model_pixel_passes.py: channel * 4 + sub)
OWN, SKIN, FIXED = 0, 1, 2
CHANNEL_NAMES = {OWN: "own", SKIN: "skin", FIXED: None}
N_FILLS, N_LINES = 100, 28            # the palette: 128 colours
N_OWN_FILLS, N_OWN_LINES = 36, 16     # ... of which the items' own colours get these first
COVERED = 0.04                        # an option colour this close (OKLab) to those is covered
LABELS_PER_MAT = 6                    # shadow, mid, light, glow, inner line, outer line


def _hair_colours():
    """HAIR_COLORS of the feminine model's feminine_model_hair_styles.py (read
    from its source: that module needs Blender) - his hair is hers, in her colours."""
    src = open(os.path.join(HERE, "..", "generic_feminine_model", "feminine_model_hair_styles.py")).read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "HAIR_COLORS" for t in node.targets):
            return eval(compile(ast.Expression(node.value), "HAIR_COLORS", "eval"), {"dict": dict})
    raise KeyError("HAIR_COLORS")


def _snake(name):
    out = ""
    for i, ch in enumerate(name):
        if ch.isupper() and i:
            out += "_"
        out += ch.lower()
    return out


HAIR = {_snake(c["name"]): c for _k, c in sorted(_hair_colours().items())}
HAIR_KEYS = list(HAIR)                # brown, black, auburn, ..., royal_blue
METAL = {"gold": (1.0, 0.76, 0.33), "silver": (0.62, 0.63, 0.67)}


def hair_dye(c, t):
    """The Hair_Dye group: a strand's colour (linear RGB) at t along it."""
    at = c["at"]
    r1 = np.clip(t / max(at, 1e-6), 0, 1)[..., None]
    r2 = np.clip((t - at) / max(1 - at, 1e-6), 0, 1)[..., None]
    a = np.array(c["root"]) * (1 - r1) + np.array(c["mid"]) * r1
    return a * (1 - r2) + np.array(c["tip"]) * r2


def swatch_rgb(key):
    """The colour (linear RGB) a colour option stands for: a hair colour's
    lengths (the dyed end of an ombre), or a metal."""
    if key in METAL:
        return np.array(METAL[key])
    c = HAIR[key]
    if c["ombre"] > 0:
        return np.array(c["tip"])
    return np.array(c["mid"]) * 0.65 + np.array(c["tip"]) * 0.35


# the jewellery whose own colour is its metal (gold, or silver); the rest of
# the jewellery's own colour is its cloth or its gems, which take the dyes
GOLD_OR_SILVER = {"earrings/gold_hoops", "necklace/gold_pendant", "necklace/amulet"}


def channel_options(key, channel):
    """The colours a channel of an item can take."""
    slot = key.split("/")[0]
    if channel == "own" and key in GOLD_OR_SILVER:
        return ["gold", "silver"]
    if channel == "own" and slot in ("wristwear", "wristwear_left") and key.endswith("/gold_bangle"):
        return ["gold", "silver"] + HAIR_KEYS
    return list(HAIR_KEYS)


# ------------------------------------------------------------------ colour
def srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def lin_to_oklab(c):
    return np.cbrt(np.maximum(c, 0) @ _M1.T) @ _M2.T


def oklab_to_lin(lab):
    return (lab @ np.linalg.inv(_M2).T) ** 3 @ np.linalg.inv(_M1).T


def gamut_map(lab):
    """OKLab colours brought inside sRGB by lowering their chroma only, so
    they keep their lightness and hue (clipping each channel instead turns a
    vivid royal blue violet and a vivid red pink)."""
    lab = np.asarray(lab, np.float64)

    def inside(s):
        x = lab.copy()
        x[..., 1:] *= s[..., None]
        c = oklab_to_lin(x)
        return ((c >= -1e-4) & (c <= 1 + 1e-4)).all(-1)

    lo, hi = np.zeros(lab.shape[:-1]), np.ones(lab.shape[:-1])
    ok = inside(hi)
    for _ in range(16):
        mid = (lo + hi) / 2
        m = inside(mid)
        lo, hi = np.where(m, mid, lo), np.where(m, hi, mid)
    out = lab.copy()
    out[..., 1:] *= np.where(ok, 1.0, lo)[..., None]
    return out


def oklab_to_srgb8(lab):
    return (lin_to_srgb(oklab_to_lin(lab)) * 255 + 0.5).astype(np.uint8)


def srgb8_to_oklab(rgb):
    return lin_to_oklab(srgb_to_lin(np.asarray(rgb, np.float64) / 255))


def shift_hue(lab, target_deg, amount_deg):
    """Turn each colour's hue up to amount_deg towards target_deg."""
    a, b = lab[..., 1], lab[..., 2]
    h = np.arctan2(b, a)
    t = np.radians(target_deg)
    d = (t - h + np.pi) % (2 * np.pi) - np.pi
    h2 = h + np.clip(d, -np.radians(amount_deg), np.radians(amount_deg))
    c = np.hypot(a, b)
    return np.stack([lab[..., 0], c * np.cos(h2), c * np.sin(h2)], -1)


def base_colour(lab):
    """A material's colour as the pixel art paints it: its own lightness, a
    good deal more saturated - and dull colours pushed a little further along
    their own hue, so a grey-blue denim reads as blue (greys stay grey)."""
    c = np.hypot(lab[..., 1], lab[..., 2])
    c2 = 1.6 * c + np.where(c > 0.012, 0.035 * (1 - np.minimum(c / 0.07, 1)), 0.0)
    k = c2 / np.maximum(c, 1e-6)
    return np.stack([lab[..., 0], lab[..., 1] * k, lab[..., 2] * k], -1)


def slot_colour(base, slot):
    out = base.copy()
    out[..., 0] *= LIGHTNESS.get(slot, 1.0)
    out[..., 1:] *= CHROMA.get(slot, 1.0)
    return out


def surface_colour(r):
    """The colour a surface is: its diffuse colour, or its glossy colour where
    there is next to no diffuse (metal). Hair and cloth have a faint grey sheen
    in the glossy pass that must not wash out their colour."""
    lum = np.array([0.2126, 0.7152, 0.0722])
    d, g = r["col"] @ lum, r["gls"] @ lum
    metal = d < 0.25 * g
    return np.clip(np.where(metal[..., None], r["gls"], r["col"]), 0, 1)


def shade(base, band):
    """band 3 glow, 2 light, 1 mid, 0 shadow."""
    out = base.copy()
    lit = shift_hue(base, 75, 10)
    lit[..., 0] = base[..., 0] + 0.09
    lit[..., 1:] *= 1.05
    sh = shift_hue(base, 285, 14)
    sh[..., 0] = base[..., 0] - 0.14
    sh[..., 1:] *= 1.08
    glow = lit.copy()
    glow[..., 0] = np.minimum(base[..., 0] + 0.24, 0.97)
    glow[..., 1:] *= 1.15
    out = np.where((band == 2)[..., None], lit, out)
    out = np.where((band == 0)[..., None], sh, out)
    out = np.where((band == 3)[..., None], glow, out)
    return out


def line_colour(base, outer):
    """A dark shade of the colour a line edges: darkest round the silhouette."""
    ln = shift_hue(base, 285, 20)
    ln[..., 0] = np.where(outer, 0.2, np.maximum(0.2, base[..., 0] - 0.3))
    ln[..., 1:] *= np.where(outer, 0.55, 0.8)[..., None]
    return ln


def recolour(lab, ref, target):
    """Move colour `lab` (of a channel whose main material is `ref`) to the
    channel's new colour `target`: the main material becomes the target, the
    others keep how much lighter or darker, more or less saturated and which
    way off in hue they were from it."""
    L = target[0] + (lab[..., 0] - ref[0])
    c_ref, c_t = np.hypot(ref[1], ref[2]), np.hypot(target[1], target[2])
    c_m = np.hypot(lab[..., 1], lab[..., 2])
    h_ref, h_t = np.arctan2(ref[2], ref[1]), np.arctan2(target[2], target[1])
    h_m = np.arctan2(lab[..., 2], lab[..., 1])
    if c_ref > 0.02:
        ratio = np.clip(c_m / c_ref, 0.3, 1.6)
        dh = np.where(c_m > 0.02, (h_m - h_ref + np.pi) % (2 * np.pi) - np.pi, 0.0)
    else:
        ratio = np.clip(0.4 + c_m / 0.05, 0.4, 1.4)
        dh = 0.0
    C, h = c_t * ratio, h_t + dh
    return np.stack([np.clip(L, 0.12, 0.97), C * np.cos(h), C * np.sin(h)], -1)


# ------------------------------------------------------------------ data
ARRAYS = ("cl", "ch", "col", "gls", "emi", "nrm", "zl", "zh", "chn", "hair")


def load(cache, key, state, elev, direction, mirror=False, memo=None):
    """The summary of one sheet, uncropped, float32; top views turned from s/se.
    mirror: the mirrored character seen from `direction` - the summary from the
    mirrored direction, turned over. memo: a dict keeping what was loaded (the
    caller decides how long), never handed out to be changed."""
    if mirror:
        d = load(cache, key, state, elev, MIRROR[direction], memo=memo)
        out = {k: v[:, :, ::-1].copy() for k, v in d.items()}
        out["nrm"][..., 0] *= -1.0
        return out
    if memo is not None:
        mk = (key, state, elev, direction)
        if mk not in memo:
            memo[mk] = load(cache, key, state, elev, direction)
        return memo[mk]
    src_dir, quarter = TOP_FROM[direction] if elev == "top" else (direction, 0)
    z = np.load(os.path.join(cache, key, f"{state}_{elev}_{src_dir}.npz"))
    y0, x0, n = (int(v) for v in z["box"])
    F = z["cl"].shape[0]
    out = {}
    for name in ARRAYS:
        if name in z:
            a = z[name].astype(np.float32)
        elif name == "chn":
            a = np.where(z["cl"] > 0, 0, 255).astype(np.float32)        # (older caches: all own)
        else:
            a = np.zeros(z["col"].shape, np.float32)
        fill = 255.0 if name == "chn" else 0.0
        full = np.full((F, n, n) + a.shape[3:], fill, np.float32)
        full[:, y0:y0 + a.shape[1], x0:x0 + a.shape[2]] = a
        out[name] = np.rot90(full, quarter, axes=(1, 2)) if quarter else full
    if quarter:
        nrm = out["nrm"]
        for _ in range(quarter):          # a quarter turn anticlockwise: (x, y) -> (-y, x)
            nrm = np.stack([-nrm[..., 1], nrm[..., 0], nrm[..., 2]], -1)
        out["nrm"] = nrm
    return out


def reduce(d, n):
    """The summary at n x n: coverage fractions, the item's means, and each
    pixel's colour channel (the one covering most of it)."""
    k = SUMMARY // n
    full = 4 * k * k

    def blocks(a):
        if k == 1:
            return a                    # (a sum over blocks of one pixel: the same values)
        if k == 2:
            # (four strided adds: much faster than a sum over two reshaped axes)
            return a[:, 0::2, 0::2] + a[:, 1::2, 0::2] + a[:, 0::2, 1::2] + a[:, 1::2, 1::2]
        F = a.shape[0]
        return a.reshape(F, n, k, n, k, *a.shape[3:]).sum((2, 4))

    cl, ch = d["cl"], d["ch"]
    sl, sh = blocks(cl), blocks(ch)
    wl, wh = np.maximum(sl, 1e-6), np.maximum(sh, 1e-6)
    if k == 1:
        # each pixel's channel is its own
        chn = np.where(sl > 0, d["chn"].astype(int), 255)
    else:
        codes = np.unique(d["chn"][cl > 0]).astype(int) if (cl > 0).any() else np.array([0])
        per = np.stack([blocks(cl * (d["chn"] == c)) for c in codes], -1)
        chn = np.where(sl > 0, codes[per.argmax(-1)], 255)
    return dict(fl=sl / full, fh=sh / full, chn=chn,
                col=blocks(d["col"] * cl[..., None]) / wl[..., None],
                gls=blocks(d["gls"] * cl[..., None]) / wl[..., None],
                emi=blocks(d["emi"] * cl[..., None]) / wl[..., None],
                nrm=blocks(d["nrm"] * cl[..., None]) / wl[..., None],
                hair=blocks(d["hair"] * cl[..., None]) / wl[..., None],
                zl=blocks(d["zl"] * cl) / wl, zh=blocks(d["zh"] * ch) / wh)


# ------------------------------------------------------------------ materials
def box(a, w, radius):
    """Sum of a (F, h, w, ...) weighted by w over a (2r+1)^2 window, and of w."""
    h, wd = w.shape[1], w.shape[2]
    pad = ((0, 0), (radius, radius), (radius, radius))
    wa = np.pad(a * w[..., None], pad + ((0, 0),) * (a.ndim - 3))
    ww = np.pad(w, pad)
    sa, sw = np.zeros_like(a), np.zeros_like(w)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            sa += wa[:, dy:dy + h, dx:dx + wd]
            sw += ww[:, dy:dy + h, dx:dx + wd]
    return sa, sw


HAIR_R = (0.30, 0.62)          # buckets of the length from the root (the natural colours' measure)
HAIR_G = (0.34, 0.67)          # ... and of the fraction of the strand (the ombres')
HAIR_R_MID = (0.15, 0.46, 0.80)
HAIR_G_MID = (0.17, 0.50, 0.84)


class ItemColours:
    """An item's materials, labels and the labels' colours in every option.

    Materials: for hair, nine strand buckets (length from the root x fraction
    of the strand) and the underlayer, plus k-means materials of anything
    fixed on it (hair ties); for everything else, k-means materials per colour
    channel and sub-colour. A pixel is given its channel's nearest material."""

    SAMPLES = (("idle", "side", "se"), ("walk", "middle", "e"), ("attack", "side", "sw"),
               ("run", "top", "s"), ("jump", "side", "n"), ("sprint", "middle", "w"),
               ("idle", "side", "s"), ("walk", "side", "nw"))

    def __init__(self, cache, key):
        self.key = key
        self.slot = slot = key.split("/")[0]
        self.hair = slot == "hair"
        labs, cover, codes = [], [], []
        for state, elev, direction in self.samples(cache, key):
            src = TOP_FROM[direction][0] if elev == "top" else direction
            if not os.path.exists(os.path.join(cache, key, f"{state}_{elev}_{src}.npz")):
                continue
            r = reduce(load(cache, key, state, elev, direction), SUMMARY)
            some = r["fl"] > 0
            labs.append(lin_to_oklab(surface_colour(r)[some]))
            cover.append(r["fl"][some])
            codes.append(r["chn"][some])
        if not any(len(a) for a in labs):
            # a cache of other states and views (the cutscene close-ups), or samples
            # in which none of it shows (his pendant, under the reference flannel's
            # collar in all of them, though not in other states): every sheet it has
            labs, cover, codes = [], [], []
            for f in sorted(os.listdir(os.path.join(cache, key))):
                if not f.endswith(".npz") or f.endswith(".tmp.npz"):
                    continue
                state, elev, direction = f[:-4].rsplit("_", 2)
                r = reduce(load(cache, key, state, elev, direction), SUMMARY)
                some = r["fl"] > 0
                labs.append(lin_to_oklab(surface_colour(r)[some]))
                cover.append(r["fl"][some])
                codes.append(r["chn"][some])
        x, cover, code = np.concatenate(labs), np.concatenate(cover), np.concatenate(codes)
        if len(x) == 0:
            # nothing of it shows in any sheet (cut away whole by what is worn over
            # it, or never in the frame - his pendant under the reference flannel's
            # collar close up, his left wrist below the close-up frame): one plain
            # material, never seen, so its sheets are drawn as the empty frames they are
            print(f"[pixel-art] {key}: not in sight in any sheet; drawn empty", flush=True)
            x, cover, code = np.array([[0.6, 0.0, 0.0]]), np.ones(1), np.array([FIXED * 4])
        # pixels the item covers entirely - or, for a thing too small to cover any
        # (a hoop, a bangle), the best-covered it has
        for t in (0.99, 0.5, 0.25, 0.0):
            if (cover > t).sum() >= 50 or t == 0.0:
                sel = cover > t if (cover > t).any() else np.ones(len(cover), bool)
                break
        x_all, code_all = x, code
        x, code = x[sel], code[sel]
        self.mats, self.share, self.group, self.code = [], [], {}, []
        groups = sorted(set(code.tolist()))
        # a carried thing's material the best-covered pixels miss (the dagger's
        # grip, inside her fist in every sample) still gets its colours: from
        # the samples' other pixels, or else from any sheet of it (a carried
        # thing's cache is small), so that the game can recolour it by tier
        extra = {}
        if slot in ("carry_left", "carry_right"):
            for g in sorted(set(code_all.tolist()) - set(groups)):
                extra[g] = x_all[code_all == g]
            d = os.path.join(cache, key)
            seen = set(code_all.tolist())
            for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if not f.endswith(".npz") or f.endswith(".tmp.npz"):
                    continue
                state, elev, direction = f[:-4].rsplit("_", 2)
                r = reduce(load(cache, key, state, elev, direction), SUMMARY)
                some = r["fl"] > 0
                chn = r["chn"][some]
                new = set(chn.tolist()) - seen
                if new:
                    lab = lin_to_oklab(surface_colour(r)[some])
                    for g in new:
                        extra[g] = lab[chn == g]
                    seen |= new
            groups = sorted(set(groups) | set(extra))
        if self.hair:
            # 0..8 strand buckets, 9 the underlayer: coloured by the hair colour
            for i in range(10):
                self.mats.append(np.zeros(3))
                self.share.append(1.0 / 10)
                self.code.append(OWN * 4 + (1 if i == 9 else 0))
            self.group[OWN * 4] = list(range(9))
            self.group[OWN * 4 + 1] = [9]
            groups = [g for g in groups if g // 4 == FIXED]
        rng = np.random.default_rng(5)
        for g in groups:
            xs = extra[g] if g in extra else x[code == g]
            if len(xs) == 0:
                continue
            if len(xs) > 30000:
                xs = xs[rng.choice(len(xs), 30000, replace=False)]
            ch, sub = divmod(g, 4)
            if ch == OWN and sub == 0:
                k = MATERIALS.get(slot, MATERIALS["default"])
            elif ch == SKIN and sub == 0:
                k = 2
            elif ch == FIXED and sub == 0 and slot in ("hat", "carry_left", "carry_right", "other"):
                k = 2
            else:
                k = 1
            k = max(1, min(k, len(xs)))
            m = kmeans(xs, k, seed=13)
            if slot == "eyes" and ch == OWN and len(m) > 1 and not CLOSE:
                # a pixel-art eye is its iris: the white takes the iris colour
                chroma = np.hypot(m[:, 1], m[:, 2])
                m[np.argmax(m[:, 0])] = m[np.argmax(chroma)]
            sh = np.bincount(nearest(xs, m), minlength=len(m)) / max(1, len(x))
            self.group[g] = list(range(len(self.mats), len(self.mats) + len(m)))
            for j in range(len(m)):
                self.mats.append(m[j])
                self.share.append(float(sh[j]))
                self.code.append(g)
        self.mats = np.array(self.mats)
        self.share = np.array(self.share)
        self.code = np.array(self.code)
        # each channel's main material: what its colour options are aimed at
        self.ref = {}
        for ch in (OWN, SKIN):
            if self.group.get(ch * 4):
                self.ref[ch] = self.mats[self.main(ch)]
        self.channels = [c for c in (OWN, SKIN) if any(cd // 4 == c for cd in self.code)]
        self.n_labels = len(self.mats) * LABELS_PER_MAT

    def main(self, ch):
        """The material a channel's colour options are aimed at: its biggest -
        but close up an eye's colour is its iris's, however much of it the white is."""
        idx = self.group.get(ch * 4, [])
        if not idx:
            return 0
        if self.slot == "eyes" and ch == OWN and CLOSE:
            return max(idx, key=lambda i: np.hypot(self.mats[i][1], self.mats[i][2]))
        return max(idx, key=lambda i: self.share[i])

    def samples(self, cache, key):
        """The sheets the materials are found from: the first six states', or -
        for a weapon of a stance, which has only that stance's - their
        counterparts in it (idle, walk, run, sprint; its attack; its block)."""
        if os.path.exists(os.path.join(cache, key, "idle_side_se.npz")):
            return self.SAMPLES
        d = os.path.join(cache, key)
        names = os.listdir(d) if os.path.isdir(d) else []
        stance = next((s for s in ("axe", "bow", "crossbow", "staff", "wand", "mace", "dagger")
                       if any(n.startswith(s + "_") for n in names)), None)
        if stance is None:
            return self.SAMPLES
        strike = {"axe": "axe_attack", "bow": "bow_draw", "crossbow": "crossbow_fire"}.get(stance, f"{stance}_attack")
        swap = {"idle": f"{stance}_idle", "walk": f"{stance}_walk", "run": f"{stance}_run",
                "sprint": f"{stance}_sprint", "attack": strike, "jump": f"{stance}_block"}
        return tuple((swap[s], e, d_) for s, e, d_ in self.SAMPLES)

    # ---- which material each pixel is
    def material(self, r, n):
        """Material index (F, n, n) of every pixel (-1 where the item is not)."""
        F = r["fl"].shape[0]
        out = np.full(r["fl"].shape, -1, np.int16)
        chn = r["chn"]
        if self.hair:
            h = r["hair"]
            cr = COLOUR_SMOOTH.get("hair", 0) if n == SUMMARY else 0
            if cr:
                s, w = box(h, r["fl"], cr)
                h = s / np.maximum(w, 1e-6)[..., None]
            strand = h[..., 2] > 0.5
            bi = np.digitize(h[..., 0], HAIR_R)
            bj = np.digitize(h[..., 1], HAIR_G)
            hm = np.where(strand, bi * 3 + bj, 9)
            is_hair = (chn // 4) != FIXED
            out = np.where(is_hair & (r["fl"] > 0), hm, out).astype(np.int16)
        col = surface_colour(r)
        cr = COLOUR_SMOOTH.get(self.slot, 0) if n == SUMMARY else 0
        if cr:
            s, w = box(col, r["fl"], cr)
            col = s / np.maximum(w, 1e-6)[..., None]
        lab = lin_to_oklab(col)
        for g, idx in self.group.items():
            if self.hair and g // 4 != FIXED:
                continue
            m = (chn == g) & (r["fl"] > 0)
            if m.any():
                out[m] = np.array(idx)[nearest(lab[m], self.mats[idx])]
        # a pixel of a channel the samples never saw: the nearest material at all
        left = (out < 0) & (r["fl"] > 0)
        if left.any() and not self.hair:
            out[left] = nearest(lab[left], self.mats)
        elif left.any():
            out[left] = 9
        return out

    # ---- the labels' colours
    def material_colours(self, choice):
        """Stylised colour (OKLab) of every material for choice = {channel: option}."""
        out = []
        for i, (m, cd) in enumerate(zip(self.mats, self.code)):
            ch, sub = divmod(int(cd), 4)
            if self.hair and ch == OWN:
                c = HAIR[choice.get("own") or "brown"]
                if sub == 1:
                    raw = lin_to_oklab(np.array(c["base"]))
                else:
                    bi, bj = divmod(i, 3)
                    t = (1 - c["ombre"]) * HAIR_R_MID[bi] + c["ombre"] * HAIR_G_MID[bj]
                    raw = lin_to_oklab(hair_dye(c, np.array(t)))
            else:
                raw = m
                opt = choice.get(CHANNEL_NAMES.get(ch))
                if opt and ch in self.ref:
                    tgt = lin_to_oklab(swatch_rgb(opt))
                    if ch == SKIN:
                        tgt = tgt.copy()
                        tgt[0] = max(tgt[0], 0.30)
                    raw = recolour(m, self.ref[ch], tgt)
            out.append(raw)
        return slot_colour(base_colour(np.array(out)), self.slot)

    def label_colours(self, choice):
        """Colour (OKLab) of every label: per material shadow, mid, light,
        glow, inner line, outer line - as the screen can show it (the vivid
        options are pushed past sRGB: measured out there, the nearest palette
        colour to a red beyond red is a pink)."""
        base = self.material_colours(choice)
        out = []
        for b in base:
            out += [shade(b, np.array(0)), shade(b, np.array(1)), shade(b, np.array(2)),
                    shade(b, np.array(3)), line_colour(b, np.array(False)),
                    line_colour(b, np.array(True))]
        return srgb8_to_oklab(oklab_to_srgb8(gamut_map(np.array(out))))

    def label_channel(self, label):
        return CHANNEL_NAMES.get(int(self.code[label // LABELS_PER_MAT]) // 4)

    def options(self):
        """{channel name: [option, ...]} this item can take."""
        return {CHANNEL_NAMES[c]: channel_options(self.key, CHANNEL_NAMES[c]) for c in self.channels}

    def default_choice(self):
        return {"own": "brown"} if self.hair else {}

    def colour_samples(self):
        """(label colours, weight, band per label, option) for building the
        palette: the item's own colours (option None), then for every option
        of every channel that channel's labels in it."""
        share = np.repeat(np.sqrt(np.maximum(self.share, 1e-4)), LABELS_PER_MAT)
        band = np.arange(self.n_labels) % LABELS_PER_MAT
        yield self.label_colours(self.default_choice()), share, band, None
        for ch, opts in self.options().items():
            sel = np.array([self.label_channel(i) == ch for i in range(self.n_labels)])
            for o in opts:
                yield self.label_colours({ch: o})[sel], share[sel], band[sel], o

    # ---- the files
    def default_palette(self, pal):
        """The sheets' own palette: every label in the item's default colours
        (the hair's brown snapped as the brown option is, so picking brown
        changes nothing)."""
        choice = self.default_choice()
        mask = np.zeros(self.n_labels, bool)
        for ch in choice:
            mask |= np.array([self.label_channel(i) == ch for i in range(self.n_labels)])
        o = next(iter(choice.values()), None)
        return pal.snap_labels(self.label_colours(choice), o, mask)

    def variants(self, pal):
        """variants.json: every label's colour (palette-snapped) in every option."""
        chans = {}
        for ch, opts in self.options().items():
            labels = [i for i in range(self.n_labels) if self.label_channel(i) == ch]
            table, swatch = {}, {}
            mask = np.zeros(self.n_labels, bool)
            mask[labels] = True
            for o in opts:
                cols = pal.snap_labels(self.label_colours({ch: o}), o, mask)
                table[o] = ["#%02x%02x%02x" % tuple(cols[i]) for i in labels]
                main = self.main(OWN if ch == "own" else SKIN)
                swatch[o] = "#%02x%02x%02x" % tuple(cols[main * LABELS_PER_MAT + 1])
            chans[ch] = dict(labels=labels, options=table, swatch=swatch)
        return {"version": 1, "labels": self.n_labels,
                "default": self.default_choice(), "channels": chans}


def nearest(lab, pal):
    flat = lab.reshape(-1, 3)
    out = np.empty(len(flat), np.int16)
    for i in range(0, len(flat), 65536):
        d = ((flat[i:i + 65536, None, :] - pal[None]) ** 2).sum(-1)
        out[i:i + 65536] = d.argmin(1)
    return out.reshape(lab.shape[:-1])


# ------------------------------------------------------------------ drawing
def bands(r, slot, n):
    """0 shadow, 1 mid, 2 light, 3 glow, per pixel."""
    radius = max(1, SMOOTH.get(slot, SMOOTH["default"]) * n // SUMMARY) if n == SUMMARY else \
        max(0, SMOOTH.get(slot, SMOOTH["default"]) - 1)
    nrm = r["nrm"]
    if radius:
        s, w = box(nrm, r["fl"], radius)
        nrm = s / np.maximum(w, 1e-6)[..., None]
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    d = nrm @ LIGHT
    band = np.where(d > BANDS[0], 2, np.where(d > BANDS[1], 1, 0))
    return np.where(r["emi"].max(-1) > 0.02, 3, band)


def lines(r, vis, slot, n, elev, lower=None):
    """Where the line pixels go: 0 none, 1 inner, 2 outer (silhouette).
    lower: the line pixels of the layers this one is drawn over (the items that
    can stand in front of it), or None to leave its edges against them to them."""
    fl, fh, zl, zh = r["fl"], r["fh"], r["zl"], r["zh"]
    step = STEP[n] * (TOP_STEP if elev == "top" else 1)
    holdout = ~vis & (fh > 0) & (fh >= 1 - fl - fh)
    out = np.zeros(vis.shape, np.int8)
    inner_ok = slot not in NO_INNER_LINES

    padded = {}
    h, w = vis.shape[1], vis.shape[2]

    def at(a, sy, sx, fill):
        """a shifted so that [y, x] reads a[y + sy, x + sx]."""
        p = padded.get(id(a))
        if p is None:
            p = padded[id(a)] = np.pad(a, ((0, 0), (2, 2), (2, 2)), constant_values=fill)
        return p[:, 2 + sy:2 + sy + h, 2 + sx:2 + sx + w]

    def across(dy, dx):
        """The item is at least three pixels across along (dy, dx) here."""
        a, b = at(vis, dy, dx, False), at(vis, -dy, -dx, False)
        return (a & b) | (a & at(vis, 2 * dy, 2 * dx, False)) | (b & at(vis, -2 * dy, -2 * dx, False))
    # a part under three pixels wide (a strap, a finger) gets no inner lines,
    # and a held thing's slanted blade or haft none at all: lines would cut
    # it into dashes
    wide = across(0, 1) & across(1, 0)
    slim = np.zeros_like(vis)
    if slot in SLIM_SLOTS:
        slim = ~(across(1, 1) & across(1, -1))
        wide &= ~slim
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        q_vis = at(vis, dy, dx, False)
        # only where the item is at least three pixels across: a brim seen
        # edge-on or a blade stays its colour instead of turning into line
        thick = at(vis, -dy, -dx, False) & at(vis, -2 * dy, -2 * dx, False)
        q_hold = at(holdout, dy, dx, False)
        q_zl = at(zl, dy, dx, 0.0)
        q_zh = at(zh, dy, dx, 0.0)
        back_vis = at(vis, -dy, -dx, False)
        back_zl = at(zl, -dy, -dx, 0.0)
        # where the item's own surface would be at q, from its slope at p
        expect = np.where(back_vis, 2 * zl - back_zl, zl)
        outer = vis & ~q_vis & ~q_hold
        gap = q_zh - expect
        front_of_holdout = vis & q_hold & (gap > step * (2 if not inner_ok else 1))
        behind_self = vis & q_vis & (q_zl - expect > step) if inner_ok else np.zeros_like(vis)
        against = np.zeros_like(vis)
        if lower is not None:
            # the layer over there is in front, or touching: its edge is this
            # layer's to draw - unless that layer draws a line there already
            against = vis & q_hold & ~front_of_holdout & ~at(lower, dy, dx, False)
        out = np.maximum(out, np.where(outer & thick & ~slim, 2, 0))
        out = np.maximum(out, np.where((front_of_holdout | behind_self | against) & thick & wide & (out < 2), 1, 0))
    return out


def visible(r, slot, n=SUMMARY):
    return r["fl"] >= COVER_AT.get(n, {}).get(slot, COVER.get(slot, COVER["default"]))


# Each sheet is drawn in a window round what its item covers in any of its
# frames (WINDOW_MARGIN summary pixels more, for the lines and the smoothing),
# not over the whole frame: an earring's sheet is a few hundred pixels, not
# 128 x 128 times its frames. The same window of every layer it is drawn over.
WINDOWED = True
WINDOW_MARGIN = 8
# The game's sprites folder (render_items sets it): the lines of a layer this
# one is drawn over that has no passes in the cache are read from its sheets -
# what the game draws under it - so an item can be drawn without rendering
# again everything it is cut against.
SHEETS = None


class Sheet:
    """Every item's summary and own lines for one (state, elevation, direction)
    at one size - of the right-handed character, or mirrored for the
    left-handed one - worked out once and shared: an item's lines depend on the
    lines of the items it is drawn over."""

    def __init__(self, cache, holdouts, state, elev, direction, n, mirror=False, loaded=None):
        self.cache, self.holdouts = cache, holdouts
        self.state, self.elev, self.direction, self.n = state, elev, direction, n
        self.mirror = mirror
        self.memo = {}
        self.loaded = {} if loaded is None else loaded
        # the view the summaries are of: the mirrored character's are the mirror image of another's
        self.src = MIRROR[direction] if mirror else direction

    def cached(self, key):
        src = TOP_FROM[self.src][0] if self.elev == "top" else self.src
        return os.path.exists(os.path.join(self.cache, key, f"{self.state}_{self.elev}_{src}.npz"))

    def window(self, key):
        """The rows and columns (y0, y1, x0, x1) of the summary, unmirrored,
        round what `key` covers in any frame - or None (the whole frame)."""
        if not WINDOWED:
            return None
        mk = ("window", key, self.state, self.elev, self.src)
        if mk not in self.loaded:
            full = load(self.cache, key, self.state, self.elev, self.src, memo=self.loaded)
            ys, xs = np.nonzero((full["cl"] > 0).any(0))
            if not len(ys):
                win = (0, 8, 0, 8)
            else:
                m = WINDOW_MARGIN
                y0, y1 = max(0, ys.min() - m), min(SUMMARY, ys.max() + 1 + m)
                x0, x1 = max(0, xs.min() - m), min(SUMMARY, xs.max() + 1 + m)
                # whole blocks of every size drawn (64: 2 x 2)
                y0, x0 = y0 - y0 % 2, x0 - x0 % 2
                y1, x1 = min(SUMMARY, y1 + y1 % 2), min(SUMMARY, x1 + x1 % 2)
                win = (int(y0), int(y1), int(x0), int(x1))
            self.loaded[mk] = win
        return self.loaded[mk]

    def placed(self, win):
        """Where a window lies in this sheet at its size: (y0, y1, x0, x1)."""
        k = SUMMARY // self.n
        y0, y1, x0, x1 = win
        if self.mirror:
            x0, x1 = SUMMARY - x1, SUMMARY - x0
        return y0 // k, y1 // k, x0 // k, x1 // k

    def own(self, key, win=None):
        """(summary, visible, own lines) of one item in a window (None: the
        whole frame), or None if it is not cached."""
        mk = (key, win)
        if mk not in self.memo:
            if not self.cached(key):
                self.memo[mk] = None
            else:
                slot = key.split("/")[0]
                r = self.reduced(key, win)
                vis = visible(r, slot, self.n)
                self.memo[mk] = (r, vis, lines(r, vis, slot, self.n, self.elev))
        return self.memo[mk]

    def reduced(self, key, win=None):
        """reduce() of the item's summary in a window - the mirrored
        character's the mirror image of the other's (a block's sums do not care
        which way round), so with a shared memo each view is reduced once for
        both hands."""
        mk = ("reduced", key, self.state, self.elev, self.src, self.n, win)
        if mk not in self.loaded:
            full = load(self.cache, key, self.state, self.elev, self.src, memo=self.loaded)
            if win is not None:
                y0, y1, x0, x1 = win
                full = {k: v[:, y0:y1, x0:x1] for k, v in full.items()}
            self.loaded[mk] = reduce(full, self.n)
        r = self.loaded[mk]
        if not self.mirror:
            return r
        out = {k: v[:, :, ::-1] for k, v in r.items()}
        out["nrm"] = out["nrm"] * np.array([-1.0, 1.0, 1.0], np.float32)
        return out

    def sheet_lines(self, key, win):
        """Where `key`'s sheet as the game has it draws lines, in a window
        (bool, F x h x w), or None when there is no such sheet."""
        if SHEETS is None:
            return None
        mk = ("sheet_lines", key, self.state, self.elev, self.direction, self.n, self.mirror)
        if mk not in self.loaded:
            slot, item = key.split("/")
            path = os.path.join(SHEETS, slot, item + SUFFIX[self.n] + HAND_SUFFIX["left" if self.mirror else "right"],
                                f"{self.state}_{self.elev}_{self.direction}.png")
            got = None
            if os.path.exists(path):
                a = np.asarray(Image.open(path)).astype(np.int16) - 2      # the labels; -2 clear, -1 an empty frame
                F = STATES[self.state]
                cols = ST.sheet_columns(F)
                n = self.n
                got = np.zeros((F, n, n), bool)
                for i in range(F):
                    r, c = divmod(i, cols)
                    cell = a[r * n:(r + 1) * n, c * n:(c + 1) * n]
                    if cell.shape == (n, n):
                        got[i] = (cell >= 0) & (cell % LABELS_PER_MAT >= 4)
            self.loaded[mk] = got
        got = self.loaded[mk]
        if got is None:
            return None
        if win is None:
            return got
        y0, y1, x0, x1 = self.placed(win)
        return got[:, y0:y1, x0:x1]

    def draw(self, key, ic):
        """Label indices (F, n, n) of one item: -1 transparent, else 0.. (ItemColours ic)."""
        slot = key.split("/")[0]
        win = self.window(key)
        r, vis, own = self.own(key, win)
        if slot in UNLINED:
            ln = lash(vis) if CLOSE and slot == "eyes" else np.zeros_like(own)
        elif slot in FACE_SLOTS:
            ln = own
        else:
            lower = np.zeros_like(vis)
            for h in self.holdouts.get(key, []):
                b = self.own(h, win)
                if b is not None:
                    lower |= b[2] > 0
                elif not os.path.isdir(os.path.join(self.cache, h)):
                    sl = self.sheet_lines(h, win)
                    if sl is not None and sl.shape == lower.shape:
                        lower |= sl
            ln = lines(r, vis, slot, self.n, self.elev, lower)
        idx = draw(r, slot, self.n, ic, vis, ln)
        if win is None:
            return idx
        out = np.full((idx.shape[0], self.n, self.n), -1, np.int16)
        y0, y1, x0, x1 = self.placed(win)
        out[:, y0:y1, x0:x1] = idx
        return out


def lash(vis):
    """An eye's upper edge as a line, where the eye is two pixels tall or more."""
    above = np.pad(vis, ((0, 0), (1, 0), (0, 0)))[:, :-1]
    below = np.pad(vis, ((0, 0), (0, 1), (0, 0)))[:, 1:]
    return np.where(vis & ~above & below, 2, 0).astype(np.int8)


def draw(r, slot, n, ic, vis, ln):
    """Label indices (F, n, n) from an item's summary, visibility and lines."""
    mat = ic.material(r, n)
    band = bands(r, slot, n)
    idx = np.where(vis & (mat >= 0), mat * LABELS_PER_MAT + band, -1).astype(np.int16)
    idx = np.where(vis, despeckle(idx, vis & (ln == 0) & (idx >= 0)), -1).astype(np.int16)
    on_line = vis & (ln > 0) & (mat >= 0)
    idx[on_line] = (mat[on_line] * LABELS_PER_MAT + np.where(ln[on_line] == 2, 5, 4)).astype(np.int16)
    return idx


def despeckle(idx, mask):
    """A fill pixel unlike all four of its neighbours, which agree, takes their colour."""
    p = np.pad(idx, ((0, 0), (1, 1), (1, 1)), constant_values=-1)
    pm = np.pad(mask, ((0, 0), (1, 1), (1, 1)))
    h, w = idx.shape[1], idx.shape[2]
    nb = [p[:, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))]
    nm = [pm[:, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))]
    agree = nm[0] & nm[1] & nm[2] & nm[3] & (nb[0] == nb[1]) & (nb[1] == nb[2]) & (nb[2] == nb[3])
    lone = mask & agree & (idx != nb[0])
    return np.where(lone, nb[0], idx)


# ------------------------------------------------------------------ palette
def kmeans(x, k, iters=60, seed=7, w=None):
    """k-means (k-means++ seeding) of the rows of x, each weighted by w."""
    ok = np.isfinite(x).all(1)
    x = x[ok]
    w = np.ones(len(x)) if w is None else np.asarray(w, np.float64)[ok]
    rng = np.random.default_rng(seed)
    c = [x[rng.choice(len(x), p=w / w.sum())]]
    for _ in range(1, min(k, len(x))):
        d = np.min(((x[:, None, :] - np.array(c)[None]) ** 2).sum(-1), 1) * w
        c.append(x[rng.choice(len(x), p=d / d.sum())] if d.sum() > 0 else x[rng.integers(len(x))])
    c = np.array(c)
    for _ in range(iters):
        lab = np.concatenate([((x[i:i + 20000, None, :] - c[None]) ** 2).sum(-1).argmin(1)
                              for i in range(0, len(x), 20000)])
        for j in range(len(c)):
            m = lab == j
            if m.any():
                c[j] = (x[m] * w[m, None]).sum(0) / w[m].sum()
    if len(c) < k:                                   # fewer distinct colours than asked
        c = np.concatenate([c, np.repeat(c[:1], k - len(c), 0)])
    return c


class Palette:
    """The 128 colours: N_FILLS for fills, N_LINES for lines; families: the
    fills each colour option has of its own ({option: [index, ...]})."""

    def __init__(self, rgb, families=None):
        self.rgb = np.asarray(rgb, np.uint8)
        lab = srgb8_to_oklab(self.rgb)
        self.fills, self.lines = lab[:N_FILLS], lab[N_FILLS:]
        self.families = {o: np.asarray(ix, int) for o, ix in (families or {}).items()}

    def snap_labels(self, lab, option=None, mask=None):
        """sRGB8 palette colour of every label colour (labels are fills, then
        lines, per material). The fills of the labels in mask (all, if None)
        of an item in a colour option snap to that option's own fills or the
        items' own colours, never to another option's - so royal blue cannot
        land on electric blue's colours."""
        lab = np.asarray(lab)
        j = np.arange(len(lab)) % LABELS_PER_MAT
        out = np.zeros((len(lab), 3), np.uint8)
        f = j < 4
        out[f] = self.rgb[:N_FILLS][nearest(lab[f], self.fills)]
        fam = self.families.get(option)
        if fam is not None and len(fam):
            m = f & (np.ones(len(lab), bool) if mask is None else np.asarray(mask, bool))
            if m.any():
                # its own fills or the items' own colours - never another option's
                others = set()
                for o, ix in self.families.items():
                    if o != option:
                        others.update(int(i) for i in ix)
                ok = np.array([i for i in range(N_FILLS) if i not in others])
                out[m] = self.rgb[ok][nearest(lab[m], self.fills[ok])]
        out[~f] = self.rgb[N_FILLS:][nearest(lab[~f], self.lines)]
        return out


def build_palette(items):
    """128 colours for everything: every item's labels in every colour option,
    fills and lines apart, weighted by how much of the item a material covers
    (square-rooted - so the gold of an earring or a navy ribbon gets a colour
    beside acres of skin). In two rounds, so the many colour options can never
    crowd out an item's own colours: first N_OWN_FILLS / N_OWN_LINES for every
    item's own colours; then the fills left over go to the colour options,
    each option a few of its own (dark to light, by how much of it the first
    round does not already cover), so no two options can end up as one colour
    - royal and electric blue stay apart; the lines left over to all options
    together."""
    own_f, own_l, opt_l = ([], []), ([], []), ([], [])
    fam = {}
    for ic in items:
        for cols, w, j, o in ic.colour_samples():
            f = j < 4
            band_w = np.where(j == 1, 1.0, np.where(j == 3, 0.25, 0.8))
            ff = own_f if o is None else fam.setdefault(o, ([], []))
            ff[0].append(cols[f])
            ff[1].append((w * band_w)[f])
            ll = own_l if o is None else opt_l
            ll[0].append(cols[~f])
            ll[1].append(w[~f])

    def cat(p):
        return np.concatenate(p[0]), np.concatenate(p[1])

    def residual(x, w, c):
        d = np.sqrt(np.min(((x[:, None, :] - c[None]) ** 2).sum(-1), 1))
        return w * np.clip(d / COVERED, 0.0, 1.0) + 1e-9

    x, w = cat(own_f)
    fills = [kmeans(x, N_OWN_FILLS, seed=7, w=w, iters=40)]
    fam = {o: cat(p) for o, p in sorted(fam.items())}
    need = {o: residual(x_, w_, fills[0]) for o, (x_, w_) in fam.items()}
    total = sum(r.sum() for r in need.values())
    left = N_FILLS - N_OWN_FILLS
    k = {o: max(1, int(round(left * r.sum() / total))) for o, r in need.items()}
    while sum(k.values()) > left:
        k[max(k, key=k.get)] -= 1
    while sum(k.values()) < left:
        k[max(need, key=lambda o: need[o].sum() / k[o])] += 1
    families, at = {}, N_OWN_FILLS
    for o, (x_, _w) in fam.items():
        fills.append(kmeans(x_, k[o], seed=7, w=need[o], iters=40))
        families[o] = list(range(at, at + k[o]))
        at += k[o]
    x, w = cat(own_l)
    a = kmeans(x, N_OWN_LINES, seed=11, w=w, iters=40)
    xo, wo = cat(opt_l)
    b = kmeans(xo, N_LINES - N_OWN_LINES, seed=11, w=residual(xo, wo, a), iters=40)
    # snap to what an 8-bit PNG can hold, so matching is against the real colours
    return Palette(oklab_to_srgb8(np.concatenate(fills + [a, b])), families)


def save_palette(pal, base):
    rgb = pal.rgb
    with open(base + ".json", "w") as fh:
        json.dump({"fills": rgb[:N_FILLS].tolist(), "lines": rgb[N_FILLS:].tolist(),
                   "families": {o: [int(i) for i in ix] for o, ix in pal.families.items()}}, fh, indent=1)
    with open(base + ".gpl", "w") as fh:
        fh.write("GIMP Palette\nName: Larson's Game pixel art\nColumns: 16\n#\n")
        for i, (r, g, b) in enumerate(rgb):
            fh.write(f"{r:3d} {g:3d} {b:3d}\t{'fill' if i < N_FILLS else 'line'} {i}\n")
    sw = np.repeat(np.repeat(rgb.reshape(8, 16, 3), 24, 0), 24, 1)
    Image.fromarray(sw).save(base + ".png")


def load_palette(path):
    with open(path) as fh:
        j = json.load(fh)
    return Palette(j["fills"] + j["lines"], j.get("families"))


# ------------------------------------------------------------------ sheets
def sheet_image(idx, n, plte):
    """Palette PNG of a state's frames in a full grid; 0 transparent, 1 the
    marker, 2.. the item's labels (plte: their colours, sRGB8)."""
    F = idx.shape[0]
    cols = ST.sheet_columns(F)
    rows = -(-F // cols)
    canvas = np.zeros((rows * n, cols * n), np.uint8)
    for i in range(F):
        r, c = divmod(i, cols)
        cell = np.where(idx[i] >= 0, idx[i] + 2, 0).astype(np.uint8)
        if not (idx[i] >= 0).any():
            cell[0, 0] = 1           # a blank frame keeps its place in the sheet
        canvas[r * n:(r + 1) * n, c * n:(c + 1) * n] = cell
    im = Image.fromarray(canvas, "P")
    im.putpalette([0, 0, 0, 0, 0, 0] + np.asarray(plte, np.uint8).reshape(-1).tolist())
    im.info["transparency"] = bytes([0, 1] + [255] * len(plte))
    return im


def twin(key, keys):
    """The item a left-handed character's `key` is the mirror image of."""
    if key in TWIN_ITEM and TWIN_ITEM[key] in keys:
        return TWIN_ITEM[key]
    slot, item = key.split("/")
    if slot in TWIN_SLOT and f"{TWIN_SLOT[slot]}/{item}" in keys:
        return f"{TWIN_SLOT[slot]}/{item}"
    return key


def archive_root(out_root):
    """Where the game keeps the first version of the sheets of the re-authored
    states (Larson's Game's assets/animations_v1/<sprites folder>/)."""
    out_root = os.path.normpath(out_root)
    return os.path.join(os.path.dirname(out_root), "animations_v1", os.path.basename(out_root))


def existing_labels(folders):
    """(label colours sRGB8 (L, 3), variants.json text, the folder) of an item's
    sheets as they were drawn before - from the first of `folders` that has
    them - or None if none has."""
    for folder in folders:
        vj = os.path.join(folder, "variants.json")
        if not os.path.isdir(folder) or not os.path.exists(vj):
            continue
        with open(vj) as fh:
            text = fh.read()
        n = json.loads(text)["labels"]
        for f in sorted(os.listdir(folder)):
            if f.endswith(".png"):
                pal = Image.open(os.path.join(folder, f)).getpalette()
                rgb = np.array(pal[6:6 + 3 * n], np.uint8).reshape(-1, 3)
                if len(rgb) == n:
                    return rgb, text, folder
    return None


def old_material_channels(variants_text):
    """The channel (OWN, SKIN, FIXED) of each material of an item's variants.json."""
    v = json.loads(variants_text)
    of_label = {}
    for name, c in v["channels"].items():
        for lab in c["labels"]:
            of_label[lab] = name
    code = {n: c for c, n in CHANNEL_NAMES.items() if n}
    return np.array([code.get(of_label.get(m * LABELS_PER_MAT), FIXED)
                     for m in range(v["labels"] // LABELS_PER_MAT)])


def palette_labels(path, n_labels):
    """The label colours (sRGB8 (L, 3)) a sheet was drawn in, or None."""
    pal = Image.open(path).getpalette() or []
    rgb = np.array(pal[6:6 + 3 * n_labels], np.uint8).reshape(-1, 3)
    return rgb if len(rgb) == n_labels else None


def coverage(cache, holdouts, src, ic, folder, n_old, hand):
    """How much of the item each material covers - (old, new) pixel counts per
    material, or (None, None): measured alike on both sides, as drawn at the
    full size in the views the materials are found from (ItemColours.samples),
    the old in the sheets of `folder` (an archive folder at SUMMARY size, of
    the hand's), the new drawn now from `ic`."""
    n_new = len(ic.mats)
    old_c, new_c = np.zeros(n_old), np.zeros(n_new)
    for state, elev, d in ic.samples(cache, src):
        direction = d if hand == "right" else MIRROR[d]
        path = os.path.join(folder, f"{state}_{elev}_{direction}.png")
        if not os.path.exists(path):
            continue
        sheet = Sheet(cache, holdouts, state, elev, direction, SUMMARY, mirror=hand == "left")
        if sheet.own(src) is None:
            continue
        idx = sheet.draw(src, ic)
        new_c += np.bincount((idx[idx >= 0] // LABELS_PER_MAT).ravel(), minlength=n_new)[:n_new]
        o = np.asarray(Image.open(path)).astype(np.int64) - 2            # 0 clear, 1 an empty frame
        o = o[(o >= 0) & (o < n_old * LABELS_PER_MAT)] // LABELS_PER_MAT
        old_c += np.bincount(o.ravel(), minlength=n_old)[:n_old]
    if old_c.sum() == 0 or new_c.sum() == 0:
        return None, None
    return old_c, new_c


# matching: coverage overrules colour only where it changed grossly - a pose
# shows a small item's parts in other proportions, so differences up to
# SHARE_SLACK of the channel count for nothing, past it SHARE_WEIGHT an OKLab unit
SHARE_SLACK = 0.25
SHARE_WEIGHT = 0.5


def match_materials(old_rgb, new_rgb, old_ch=None, new_ch=None, old_share=None, new_share=None, same=0):
    """For each of the newly found materials, the old material it is drawn as
    (labels LABELS_PER_MAT a material), the worst colour distance of a match
    (OKLab) and how many new materials had to share an old one.

    A material is matched only within its channel (old_ch, new_ch: OWN, SKIN,
    FIXED a material), on its colours and - where both are given, measured
    alike (coverage()) - on how much of the item it covers within that channel
    (an eye's white is drawn in its iris's colour, and the new poses light the
    iris differently: its coverage is what stays the same). The first `same`
    materials are the same on both sides (hair's strand buckets). Each old
    material takes at most one new one while there are enough; a pose that
    shows more materials puts the extra ones into the old ones nearest them."""
    ko, kn = len(old_rgb) // LABELS_PER_MAT, len(new_rgb) // LABELS_PER_MAT
    o = srgb8_to_oklab(old_rgb).reshape(ko, LABELS_PER_MAT, 3)
    n = srgb8_to_oklab(new_rgb).reshape(kn, LABELS_PER_MAT, 3)
    colour = np.sqrt(((n[:, None] - o[None]) ** 2).sum(-1)).mean(-1)     # (new, old)
    old_ch = np.zeros(ko, int) if old_ch is None else np.asarray(old_ch)
    new_ch = np.zeros(kn, int) if new_ch is None else np.asarray(new_ch)
    cost = colour.copy()
    if old_share is not None and new_share is not None:
        def within(share, ch):
            share = np.asarray(share, float)
            tot = {c: share[ch == c].sum() for c in set(ch.tolist())}
            return np.array([share[i] / tot[c] if tot[c] > 0 else 0.0 for i, c in enumerate(ch.tolist())])
        gap = np.abs(within(new_share, new_ch)[:, None] - within(old_share, old_ch)[None])
        cost = cost + SHARE_WEIGHT * np.maximum(0.0, gap - SHARE_SLACK)
    perm = np.full(kn, -1)
    same = min(same, ko, kn)
    perm[:same] = np.arange(same)
    for c in sorted(set(new_ch.tolist())):
        ni = [i for i in range(same, kn) if new_ch[i] == c]
        oj = [j for j in range(same, ko) if old_ch[j] == c]
        if not ni:
            continue
        if not oj:
            # a channel the item did not have: the nearest colour of any
            for i in ni:
                perm[i] = int(np.argmin(colour[i]))
            continue
        k = min(len(ni), len(oj))
        best, best_cost = None, np.inf
        if len(ni) <= 7 and len(oj) <= 7:
            for news in itertools.combinations(ni, k):
                for olds in itertools.permutations(oj, k):
                    t = sum(cost[a, b] for a, b in zip(news, olds))
                    if t < best_cost:
                        best, best_cost = list(zip(news, olds)), t
        else:
            used, best = set(), []
            for flat in np.argsort(cost[np.ix_(ni, oj)], axis=None):
                a, b = divmod(int(flat), len(oj))
                if ni[a] not in dict(best) and oj[b] not in used and len(best) < k:
                    best.append((ni[a], oj[b]))
                    used.add(oj[b])
        for a, b in best:
            perm[a] = b
        for i in ni:
            if perm[i] < 0:             # more materials than before: the nearest old one
                perm[i] = oj[int(np.argmin(cost[i, oj]))]
    shared = kn - len(set(perm.tolist()))
    drawn = [i for i in range(kn) if new_share is None or new_share[i] > 0]
    worst = max((float(colour[i, perm[i]]) for i in drawn), default=0.0)
    return perm, worst, shared


def render_items(cache, out_root, keys, sizes, pal, holdouts, states=STATES, hands=("right", "left"),
                 all_keys=None, views=None, profile=None, plan=None, pin=None):
    """Write every sheet of every item in keys, at every size, for both hands
    (views: (elevation, direction) pairs, all 24 by default; profile: more
    profile.json fields, for framing other than the sprites'; plan: {key:
    [states]} where the items do not all draw the same ones; pin: the archive
    of the items' first sheets - an item that has sheets already, there or in
    out_root, is drawn in the labels and colours it has, so its other sheets
    and its first version's stay right with its variants.json)."""
    global SHEETS
    if profile is None:
        SHEETS = out_root
    views = views or [(e, d) for e in ELEVATIONS for d in DIRECTIONS]
    plan = plan or {k: list(states) for k in keys}
    states = [s for s in STATES if any(s in v for v in plan.values())] + \
        [s for s in dict.fromkeys(x for v in plan.values() for x in v) if s not in STATES]
    all_keys = all_keys or keys
    need = set(keys) | {twin(k, all_keys) for k in keys}
    colours = {k: ItemColours(cache, k) for k in sorted(need)}
    plte = {k: ic.default_palette(pal) for k, ic in colours.items()}
    folders = {}
    pinned = {}
    matched = {}
    for n in sizes:
        for hand in hands:
            for key in keys:
                src = key if hand == "right" else twin(key, all_keys)
                slot, item = key.split("/")
                folders[key, n, hand] = os.path.join(out_root, slot, item + SUFFIX[n] + HAND_SUFFIX[hand])
                os.makedirs(folders[key, n, hand], exist_ok=True)
                if pin is not None:
                    # an item drawn before keeps its labels: the new sheets are
                    # drawn with its existing palette and variants.json, the
                    # materials found now matched to the ones it had. The first
                    # version's archive is asked first: the game colours both
                    # versions with the item folder's variants.json, so it has to
                    # stay the one the archived sheets were drawn for
                    folder = folders[key, n, hand]
                    arch = os.path.join(pin, slot, os.path.basename(folder))
                    old = existing_labels([arch, folder])
                    if old is not None and old[2] == arch and os.path.isdir(folder):
                        # the folder's sheets not drawn now must be in the archive's
                        # labels; if they are not, the archive is out of date (the
                        # item was given new labels since): keep the folder's
                        here = next((f for f in sorted(os.listdir(folder)) if f.endswith(".png")
                                     and f[:-4].rsplit("_", 2)[0] not in plan[key]), None)
                        sheet = os.path.join(folder, here) if here else None
                        if sheet and os.path.exists(os.path.join(folder, "variants.json")) and \
                                not np.array_equal(palette_labels(sheet, len(old[0])), old[0]):
                            with open(os.path.join(folder, "variants.json")) as fh:
                                text = fh.read()
                            rgb = palette_labels(sheet, json.loads(text)["labels"])
                            if rgb is not None:
                                print(f"[pixel-art] {key}: its sheets are not in its archive's labels - "
                                      f"drawn in the folder's", flush=True)
                                old = (rgb, text, folder)
                    if old is not None:
                        ic = colours[src]
                        if (src, hand, old[0].tobytes()) not in matched:
                            # once for the item and hand, at full size: every size the same
                            full = os.path.join(os.path.dirname(old[2]),
                                                item + SUFFIX[SUMMARY] + HAND_SUFFIX[hand])
                            cov = coverage(cache, holdouts, src, ic, full if os.path.isdir(full) else old[2],
                                           len(old[0]) // LABELS_PER_MAT, hand)
                            matched[src, hand, old[0].tobytes()] = match_materials(
                                old[0], plte[src], old_material_channels(old[1]), ic.code // 4, cov[0], cov[1],
                                same=10 if ic.hair else 0)
                            perm, worst, shared = matched[src, hand, old[0].tobytes()]
                            if len(plte[src]) != len(old[0]) or shared:
                                print(f"[pixel-art] {key} ({hand}): {len(plte[src]) // LABELS_PER_MAT} materials "
                                      f"now, {len(old[0]) // LABELS_PER_MAT} before - drawn in the old ones"
                                      + (f", {shared} sharing" if shared else ""), flush=True)
                            if worst > 0.08:
                                print(f"[pixel-art] {key} ({hand}): a material matched to its old label only "
                                      f"{worst:.3f} apart (OKLab)", flush=True)
                        perm = matched[src, hand, old[0].tobytes()][0]
                        pinned[key, n, hand] = (perm, old[0])
                        vj = os.path.join(folder, "variants.json")
                        if not os.path.exists(vj) or open(vj).read() != old[1]:
                            with open(vj, "w") as fh:
                                fh.write(old[1])
                        if not os.path.exists(os.path.join(folder, "profile.json")):
                            with open(os.path.join(folder, "profile.json"), "w") as fh:
                                json.dump({"frameWidth": n, "frameHeight": n, "pixelArt": True,
                                           **(profile or {})}, fh)
                                fh.write("\n")
                        continue
                with open(os.path.join(folders[key, n, hand], "profile.json"), "w") as fh:
                    json.dump({"frameWidth": n, "frameHeight": n, "pixelArt": True, **(profile or {})}, fh)
                    fh.write("\n")
                with open(os.path.join(folders[key, n, hand], "variants.json"), "w") as fh:
                    json.dump(colours[src].variants(pal), fh, separators=(",", ":"))
                    fh.write("\n")
    for state in states:
        drawn = [k for k in keys if state in plan.get(k, ())]
        if not drawn:
            continue
        for elev, base in views:
            # the right-handed sheets from this view and the left-handed ones from
            # its mirror image are drawn from the same files: load them once
            loaded = {}
            for n in sizes:
                for hand in hands:
                    direction = base if hand == "right" else MIRROR[base]
                    if hand == "left" and (elev, direction) not in views:
                        continue
                    sheet = Sheet(cache, holdouts, state, elev, direction, n, mirror=hand == "left",
                                  loaded=loaded)
                    for key in drawn:
                        src = key if hand == "right" else twin(key, all_keys)
                        idx = sheet.draw(src, colours[src])
                        pin_ = pinned.get((key, n, hand))
                        if pin_ is not None:
                            perm, old_rgb = pin_
                            m = np.where(idx >= 0, idx // LABELS_PER_MAT, 0)
                            idx = np.where(idx >= 0, perm[m] * LABELS_PER_MAT + idx % LABELS_PER_MAT,
                                           -1).astype(np.int16)
                            im = sheet_image(idx, n, old_rgb)
                        else:
                            im = sheet_image(idx, n, plte[src])
                        im.save(os.path.join(folders[key, n, hand], f"{state}_{elev}_{direction}.png"),
                                optimize=True, transparency=im.info["transparency"])
        print(f"[pixel-art] {state}: {len(drawn)} items, sizes {sizes}, hands {hands}", flush=True)


def cached_items(cache):
    keys = []
    for slot in SLOTS:
        d = os.path.join(cache, slot)
        if os.path.isdir(d):
            keys += [f"{slot}/{i}" for i in sorted(os.listdir(d))]
    return keys


def has_state(cache, key, state):
    """Whether every view of one state of an item has its passes."""
    return all(os.path.exists(os.path.join(cache, key, f"{state}_{e}_{d}.npz"))
               for e in ("side", "middle") for d in DIRECTIONS) and \
        all(os.path.exists(os.path.join(cache, key, f"{state}_top_{d}.npz")) for d in ("s", "se"))


def drawable(cache, key, state, holdouts):
    """A state of an item can be drawn once it and what it is drawn over (whose
    lines decide its own) have their passes."""
    return has_state(cache, key, state) and all(
        has_state(cache, h, state) for h in holdouts.get(key, []) if os.path.isdir(os.path.join(cache, h)))


def complete(cache, key, framing=None):
    if framing:
        return all(os.path.exists(os.path.join(cache, key, f"{s}_{e}_{d}.npz"))
                   for s in framing["clips"] for e, d in framing["views"])
    return all(os.path.exists(os.path.join(cache, key, f"{s}_{e}_{d}.npz"))
               for s in STATES for e in ("side", "middle") for d in DIRECTIONS) and \
        all(os.path.exists(os.path.join(cache, key, f"{s}_top_{d}.npz")) for s in STATES for d in ("s", "se"))


def main():
    cache, out_root = (os.path.abspath(a) for a in sys.argv[1:3])
    opts = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
    keys = cached_items(cache)
    # a cache of the cutscene close-ups says how they were framed
    framing = None
    if os.path.exists(os.path.join(cache, "framing.json")):
        with open(os.path.join(cache, "framing.json")) as fh:
            framing = json.load(fh)
    global CLOSE
    CLOSE = framing is not None
    with open(os.path.join(cache, "holdouts.json")) as fh:
        holdouts = json.load(fh)
    want = opts["items"].split(",") if "items" in opts else None
    todo = [k for k in keys if want is None or k in want or k.split("/")[1] in want
            or k.split("/")[0] in want]
    plan = None
    if framing:
        ready = [k for k in keys if complete(cache, k, framing)]
        for key in todo:
            if key not in ready:
                print(f"[pixel-art] {key}: passes incomplete, skipped", flush=True)
        todo = [k for k in todo if k in ready]
    else:
        # the game sprites: each item the states it has passes for (with what it
        # is drawn over); an item with none of the asked-for states is skipped
        asked = opts["states"].split(",") if "states" in opts else list(STATES)
        ready = [k for k in keys if any(has_state(cache, k, s) for s in STATES)]
        plan = {k: [s for s in asked if drawable(cache, k, s, holdouts)] for k in todo}
        for key in todo:
            missing = [s for s in asked if s not in plan[key] and has_state(cache, key, s)]
            if missing:
                print(f"[pixel-art] {key}: {', '.join(missing)} wait for what it is drawn over", flush=True)
        todo = [k for k in todo if plan[k]]
    sizes = [int(s) for s in opts.get("sizes", "128,64").split(",")]
    hands = opts.get("hands", "right" if framing else "right,left").split(",")
    if "palette" in opts:
        pal = load_palette(opts["palette"])
    else:
        pal = build_palette([ItemColours(cache, k) for k in ready])
        save_palette(pal, os.path.join(HERE, "pixel_palette"))
    states = opts["states"].split(",") if "states" in opts else list(framing["clips"] if framing else STATES)
    views = [tuple(v) for v in framing["views"]] if framing else None
    profile = {"frameWorldSize": framing["frameWorldSize"], "pivotHeight": framing["pivotHeight"]} \
        if framing else None
    pin = archive_root(out_root) if ("pin" in sys.argv[3:] or "pin" in opts) and not framing else None
    render_items(cache, out_root, todo, sizes, pal, holdouts, states, hands, all_keys=ready,
                 views=views, profile=profile, plan=plan, pin=pin)


if __name__ == "__main__":
    main()
