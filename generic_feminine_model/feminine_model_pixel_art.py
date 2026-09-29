"""
Step 14b - the pixel-art sprites: every item of the game sprites (step 13)
drawn again as pixel art, in 128 x 128 and 64 x 64 frames, from the data
feminine_model_pixel_passes.py rendered (step 14a).

* Flat materials. Each item's surface colours are grouped into its few
  materials (k-means over the item's colours in every frame - a flannel is
  red, dark red and cream, a sword steel, gold and leather) and every pixel
  takes its material's colour, made more saturated: no texture noise, the
  same colours in every frame.
* Cel shading. Each material in three bands - light, mid, shadow - by how the
  (lightly smoothed) surface faces one light from the upper left of the
  picture. Shadows lean towards blue-violet and lights towards gold (hue
  shifting); glow is added on top; lone pixels are merged into their
  neighbours.
* Line art, one pixel wide, on the item's own pixels: round its silhouette,
  wherever it passes in front of something farther away (a holdout, or another
  part of itself - an arm over the chest), and where something it is layered
  over stands in front of it or against it - unless that layer already has a
  line there (an arm drawn over the shirt has its own outline; the face in
  front of the hair has none, so the hair draws it). So layered sprites get
  one line at every edge, never two. Face parts are never outlined against the
  face. Lines are a dark shade of the colour they edge.
* One palette of 64 colours for everything - all items, both sizes - made by
  k-means (in OKLab) over the shaded colours of every item; 48 for fills and 16
  darks for the lines. Sheets are palette PNGs: those 64 colours, transparent,
  and the renders' near-invisible empty-frame marker.

Same sheets, names, frame counts and framing as the 512-pixel set (feet 87.5 %
down a side frame), each size in its own item folder beside the original with
a profile.json saying so: hat/straw_sun_hat_px128/, hat/straw_sun_hat_px64/.

Usage (Python with numpy and Pillow; Blender's own Python does too):
  python feminine_model_pixel_art.py CACHE_DIR SPRITES_DIR [items=hat,sword] \\
      [sizes=128,64] [states=idle,walk] [palette=pixel_palette.json]

The palette is built from every item in the cache and saved as
pixel_palette.json/.png/.gpl beside this script; with palette= an existing one
is used instead (so redrawing one item keeps the colours of the rest).
"""

import json
import os
import sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

SLOTS = ["body", "underwear", "bra", "shoes", "pants", "shirt", "gloves", "wristwear", "ears",
         "earrings", "nose", "eyes", "mouth", "hair", "hat", "other", "carry_left", "carry_right"]
STATES = {"idle": 60, "walk": 28, "run": 20, "sprint": 16, "jump": 27, "attack": 18}
COLS = {60: 10, 28: 7, 20: 5, 16: 4, 27: 9, 18: 6}
ELEVATIONS = ("side", "middle", "top")
DIRECTIONS = ("s", "se", "e", "ne", "n", "nw", "w", "sw")
TOP_FROM = {"s": ("s", 0), "e": ("s", 1), "n": ("s", 2), "w": ("s", 3),
            "se": ("se", 0), "ne": ("se", 1), "nw": ("se", 2), "sw": ("se", 3)}
SUMMARY = 128
SUFFIX = {128: "_px128", 64: "_px64"}

# How much of a pixel an item must cover to be drawn there. Small and thin
# things (a blade, a hoop, an eye) would vanish at half.
COVER = {"default": 0.5, "eyes": 0.3, "mouth": 0.3, "nose": 0.4, "earrings": 0.25,
         "wristwear": 0.3, "carry_right": 0.3, "gloves": 0.4}
# ... and at one size: at 64 the hat's brim seen edge-on is under half a pixel
COVER_AT = {64: {"hat": 0.25}}
# A depth step, in model units (1.70 m), that makes a line: the nearer pixel
# is in front of the other by more than this, beyond what the surface's own
# slope explains.
STEP = {128: 0.045, 64: 0.07}
TOP_STEP = 1.8                     # from above, everything is stacked in depth
NO_INNER_LINES = {"hair"}          # strands: every pixel is a depth step
SLIM_SLOTS = {"carry_left", "carry_right"}   # held things: no lines where under 3 px across a diagonal
FACE_SLOTS = {"ears", "earrings", "nose", "eyes", "mouth"}
# features on the face itself, filling its cut-outs: no lines at all (what is
# round them in their own render is the cut, not empty space)
UNLINED = {"ears", "nose", "eyes", "mouth"}
# how many materials an item's colours are grouped into
MATERIALS = {"default": 3, "body": 3, "underwear": 2, "bra": 3, "shoes": 2, "pants": 2,
             "shirt": 2, "gloves": 2, "wristwear": 2, "ears": 2, "earrings": 2, "nose": 2,
             "eyes": 3, "mouth": 3, "hair": 1, "hat": 3, "other": 2, "carry_left": 3,
             "carry_right": 3}
# normals are averaged over this many summary pixels (at 128) before banding
SMOOTH = {"default": 1, "hair": 2, "carry_right": 2}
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
    """band 2 light, 1 mid, 0 shadow."""
    out = base.copy()
    light, dark = band == 2, band == 0
    lit = shift_hue(base, 75, 10)
    lit[..., 0] = base[..., 0] + 0.09
    lit[..., 1:] *= 1.05
    sh = shift_hue(base, 285, 14)
    sh[..., 0] = base[..., 0] - 0.14
    sh[..., 1:] *= 1.08
    out[light] = lit[light]
    out[dark] = sh[dark]
    return out


def line_colour(base, outer):
    """A dark shade of the colour a line edges: darkest round the silhouette."""
    ln = shift_hue(base, 285, 20)
    ln[..., 0] = np.where(outer, 0.2, np.maximum(0.2, base[..., 0] - 0.3))
    ln[..., 1:] *= np.where(outer, 0.55, 0.8)[..., None]
    return ln


# ------------------------------------------------------------------ data
def load(cache, key, state, elev, direction):
    """The summary of one sheet, uncropped, float32; top views turned from s/se."""
    src_dir, quarter = TOP_FROM[direction] if elev == "top" else (direction, 0)
    z = np.load(os.path.join(cache, key, f"{state}_{elev}_{src_dir}.npz"))
    y0, x0, n = (int(v) for v in z["box"])
    F = z["cl"].shape[0]
    out = {}
    for name in ("cl", "ch", "col", "gls", "emi", "nrm", "zl", "zh"):
        a = z[name].astype(np.float32)
        full = np.zeros((F, n, n) + a.shape[3:], np.float32)
        full[:, y0:y0 + a.shape[1], x0:x0 + a.shape[2]] = a
        out[name] = np.rot90(full, quarter, axes=(1, 2)) if quarter else full
    if quarter:
        nrm = out["nrm"]
        for _ in range(quarter):          # a quarter turn anticlockwise: (x, y) -> (-y, x)
            nrm = np.stack([-nrm[..., 1], nrm[..., 0], nrm[..., 2]], -1)
        out["nrm"] = nrm
    return out


def reduce(d, n):
    """The summary at n x n: coverage fractions and the item's means."""
    k = SUMMARY // n
    full = 4 * k * k

    def blocks(a):
        F = a.shape[0]
        return a.reshape(F, n, k, n, k, *a.shape[3:]).sum((2, 4))

    cl, ch = d["cl"], d["ch"]
    sl, sh = blocks(cl), blocks(ch)
    wl, wh = np.maximum(sl, 1e-6), np.maximum(sh, 1e-6)
    return dict(fl=sl / full, fh=sh / full,
                col=blocks(d["col"] * cl[..., None]) / wl[..., None],
                gls=blocks(d["gls"] * cl[..., None]) / wl[..., None],
                emi=blocks(d["emi"] * cl[..., None]) / wl[..., None],
                nrm=blocks(d["nrm"] * cl[..., None]) / wl[..., None],
                zl=blocks(d["zl"] * cl) / wl, zh=blocks(d["zh"] * ch) / wh)


# ------------------------------------------------------------------ drawing
def box(a, w, radius):
    """Sum of a (F, n, n, ...) weighted by w over a (2r+1)^2 window, and of w."""
    F, n = w.shape[0], w.shape[1]
    pad = ((0, 0), (radius, radius), (radius, radius))
    wa = np.pad(a * w[..., None], pad + ((0, 0),) * (a.ndim - 3))
    ww = np.pad(w, pad)
    sa, sw = np.zeros_like(a), np.zeros_like(w)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            sa += wa[:, dy:dy + n, dx:dx + n]
            sw += ww[:, dy:dy + n, dx:dx + n]
    return sa, sw


def fills(r, mats, slot, n):
    """Shaded colour (OKLab) of every pixel of every frame, and its material's base colour."""
    radius = max(1, SMOOTH.get(slot, SMOOTH["default"]) * n // SUMMARY) if n == SUMMARY else \
        max(0, SMOOTH.get(slot, SMOOTH["default"]) - 1)
    nrm = r["nrm"]
    if radius:
        s, w = box(nrm, r["fl"], radius)
        nrm = s / np.maximum(w, 1e-6)[..., None]
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    d = nrm @ LIGHT
    band = np.where(d > BANDS[0], 2, np.where(d > BANDS[1], 1, 0))
    col = surface_colour(r)
    cr = COLOUR_SMOOTH.get(slot, 0) if n == SUMMARY else 0
    if cr:
        s, w = box(col, r["fl"], cr)
        col = s / np.maximum(w, 1e-6)[..., None]
    base = slot_colour(base_colour(mats[nearest(lin_to_oklab(col), mats)]), slot)
    lab = shade(base, band)
    glow = r["emi"]
    g = glow.max(-1)
    if (g > 0.02).any():
        lit = lin_to_oklab(np.clip(oklab_to_lin(lab) + glow * 1.5, 0, 1))
        lab = np.where((g > 0.02)[..., None], lit, lab)
    return lab, base


def lines(r, vis, slot, n, elev, lower=None):
    """Where the line pixels go: 0 none, 1 inner, 2 outer (silhouette).
    lower: the line pixels of the layers this one is drawn over (the items that
    can stand in front of it), or None to leave its edges against them to them."""
    fl, fh, zl, zh = r["fl"], r["fh"], r["zl"], r["zh"]
    step = STEP[n] * (TOP_STEP if elev == "top" else 1)
    holdout = ~vis & (fh > 0) & (fh >= 1 - fl - fh)
    out = np.zeros(vis.shape, np.int8)
    inner_ok = slot not in NO_INNER_LINES

    def at(a, sy, sx, fill):
        """a shifted so that [y, x] reads a[y + sy, x + sx]."""
        p = np.pad(a, ((0, 0), (2, 2), (2, 2)), constant_values=fill)
        return p[:, 2 + sy:2 + sy + n, 2 + sx:2 + sx + n]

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


class Sheet:
    """Every item's summary and own lines for one (state, elevation, direction)
    at one size, worked out once and shared: an item's lines depend on the
    lines of the items it is drawn over."""

    def __init__(self, cache, holdouts, state, elev, direction, n):
        self.cache, self.holdouts = cache, holdouts
        self.state, self.elev, self.direction, self.n = state, elev, direction, n
        self.memo = {}

    def own(self, key):
        """(summary, visible, own lines) of one item, or None if it is not cached."""
        if key not in self.memo:
            src = TOP_FROM[self.direction][0] if self.elev == "top" else self.direction
            if not os.path.exists(os.path.join(self.cache, key, f"{self.state}_{self.elev}_{src}.npz")):
                self.memo[key] = None
            else:
                slot = key.split("/")[0]
                r = reduce(load(self.cache, key, self.state, self.elev, self.direction), self.n)
                vis = visible(r, slot, self.n)
                self.memo[key] = (r, vis, lines(r, vis, slot, self.n, self.elev))
        return self.memo[key]

    def draw(self, key, palette, mats):
        """Palette indices (F, n, n) of one item: -1 transparent, else 0..63."""
        slot = key.split("/")[0]
        r, vis, own = self.own(key)
        if slot in UNLINED:
            ln = np.zeros_like(own)
        elif slot in FACE_SLOTS:
            ln = own
        else:
            below = [self.own(h) for h in self.holdouts.get(key, [])]
            lower = np.zeros_like(vis)
            for b in below:
                if b is not None:
                    lower |= b[2] > 0
            ln = lines(r, vis, slot, self.n, self.elev, lower)
        return draw(r, slot, self.n, palette, mats, vis, ln)


def draw(r, slot, n, palette, mats, vis, ln):
    """Palette indices (F, n, n) from an item's summary, visibility and lines."""
    lab, base = fills(r, mats, slot, n)
    idx = np.full(vis.shape, -1, np.int16)
    idx[vis] = nearest(lab[vis], palette["fills"])
    idx = np.where(vis, despeckle(idx, vis & (ln == 0)), -1).astype(np.int16)
    on_line = vis & (ln > 0)
    idx[on_line] = nearest(line_colour(base[on_line], ln[on_line] == 2), palette["lines"]) \
        + len(palette["fills"])
    return idx


def despeckle(idx, mask):
    """A fill pixel unlike all four of its neighbours, which agree, takes their colour."""
    p = np.pad(idx, ((0, 0), (1, 1), (1, 1)), constant_values=-1)
    pm = np.pad(mask, ((0, 0), (1, 1), (1, 1)))
    n = idx.shape[1]
    nb = [p[:, 1 + dy:1 + dy + n, 1 + dx:1 + dx + n] for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))]
    nm = [pm[:, 1 + dy:1 + dy + n, 1 + dx:1 + dx + n] for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))]
    agree = nm[0] & nm[1] & nm[2] & nm[3] & (nb[0] == nb[1]) & (nb[1] == nb[2]) & (nb[2] == nb[3])
    lone = mask & agree & (idx != nb[0])
    return np.where(lone, nb[0], idx)


def item_materials(cache, key, samples=(("idle", "side", "se"), ("walk", "middle", "e"),
                                         ("attack", "side", "sw"), ("run", "top", "s"),
                                         ("jump", "side", "n"), ("sprint", "middle", "w"),
                                         ("idle", "side", "s"), ("walk", "side", "nw")),
                   with_share=False):
    """The item's few materials (OKLab), from its well-covered pixels in a spread
    of sheets; with_share, also the fraction of those pixels each covers."""
    slot = key.split("/")[0]
    labs, cover = [], []
    for state, elev, direction in samples:
        src = TOP_FROM[direction][0] if elev == "top" else direction
        if not os.path.exists(os.path.join(cache, key, f"{state}_{elev}_{src}.npz")):
            continue
        r = reduce(load(cache, key, state, elev, direction), SUMMARY)
        some = r["fl"] > 0
        labs.append(lin_to_oklab(surface_colour(r)[some]))
        cover.append(r["fl"][some])
    x, cover = np.concatenate(labs), np.concatenate(cover)
    # pixels the item covers entirely - or, for a thing too small to cover any
    # (a hoop, a bangle), the best-covered it has
    for t in (0.99, 0.5, 0.25, 0.0):
        if (cover > t).sum() >= 50 or t == 0.0:
            x = x[cover > t] if (cover > t).any() else x
            break
    if len(x) > 40000:
        x = x[np.random.default_rng(5).choice(len(x), 40000, replace=False)]
    k = min(MATERIALS.get(slot, MATERIALS["default"]), max(1, len(x)))
    mats = kmeans(x, k, seed=13)
    if slot == "eyes" and len(mats) > 1:
        # a pixel-art eye is its iris: the white takes the iris colour
        chroma = np.hypot(mats[:, 1], mats[:, 2])
        mats[np.argmax(mats[:, 0])] = mats[np.argmax(chroma)]
    if not with_share:
        return mats
    share = np.bincount(nearest(x, mats), minlength=len(mats)) / max(1, len(x))
    return mats, share


def nearest(lab, pal):
    flat = lab.reshape(-1, 3)
    out = np.empty(len(flat), np.int16)
    for i in range(0, len(flat), 65536):
        d = ((flat[i:i + 65536, None, :] - pal[None]) ** 2).sum(-1)
        out[i:i + 65536] = d.argmin(1)
    return out.reshape(lab.shape[:-1])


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
        lab = ((x[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        for j in range(len(c)):
            m = lab == j
            if m.any():
                c[j] = (x[m] * w[m, None]).sum(0) / w[m].sum()
    if len(c) < k:                                   # fewer distinct colours than asked
        c = np.concatenate([c, np.repeat(c[:1], k - len(c), 0)])
    return c


def build_palette(cache, keys):
    """64 colours for everything: 48 fills, 16 line darks. Every item puts in its
    materials in all three bands and the line shades that edge them, weighted by
    the square root of how much of the item each material covers - so the gold of
    an earring or the blue of a ribbon gets a colour even beside acres of skin."""
    fill_c, fill_w, line_c, line_w = [], [], [], []
    for key in keys:
        slot = key.split("/")[0]
        mats, share = item_materials(cache, key, with_share=True)
        base = slot_colour(base_colour(mats), slot)
        wt = np.sqrt(share)
        for band in (0, 1, 2):
            fill_c.append(shade(base, np.full(len(base), band)))
            fill_w.append(wt * (1.0 if band == 1 else 0.8))
        for outer in (False, True):
            line_c.append(line_colour(base, np.full(len(base), outer)))
            line_w.append(wt)
        glow = glow_colours(cache, key, mats, slot)
        if len(glow):
            fill_c.append(glow)
            fill_w.append(np.full(len(glow), 0.5 / len(glow)))
    fills_ = kmeans(np.concatenate(fill_c), 48, w=np.concatenate(fill_w))
    lines_ = kmeans(np.concatenate(line_c), 16, seed=11, w=np.concatenate(line_w))
    # snap to what an 8-bit PNG can hold, so matching is against the real colours
    return palette_from_rgb(oklab_to_srgb8(np.concatenate([fills_, lines_])))


def glow_colours(cache, key, mats, slot, n=8):
    """A few representative colours of an item's glowing pixels (none if it has none)."""
    sheets = [s for s in ("idle", "walk", "attack") if os.path.exists(os.path.join(cache, key, f"{s}_side_s.npz"))]
    if not sheets:
        return np.zeros((0, 3))
    r = reduce(load(cache, key, sheets[0], "side", "s"), SUMMARY)
    if r["emi"].max() <= 0.02:
        return np.zeros((0, 3))
    lab, _ = fills(r, mats, slot, SUMMARY)
    g = (r["emi"].max(-1) > 0.02) & (r["fl"] > 0.3)
    return kmeans(lab[g], min(n, int(g.sum())), seed=5) if g.any() else np.zeros((0, 3))


def palette_from_rgb(rgb):
    rgb = np.asarray(rgb, np.uint8)
    lab = srgb8_to_oklab(rgb)
    return dict(rgb=rgb, fills=lab[:48], lines=lab[48:])


def save_palette(pal, base):
    rgb = pal["rgb"]
    with open(base + ".json", "w") as fh:
        json.dump({"fills": rgb[:48].tolist(), "lines": rgb[48:].tolist()}, fh, indent=1)
    with open(base + ".gpl", "w") as fh:
        fh.write("GIMP Palette\nName: Larson's Game pixel art\nColumns: 8\n#\n")
        for i, (r, g, b) in enumerate(rgb):
            fh.write(f"{r:3d} {g:3d} {b:3d}\t{'fill' if i < 48 else 'line'} {i}\n")
    sw = np.repeat(np.repeat(rgb.reshape(8, 8, 3), 24, 0), 24, 1)
    Image.fromarray(sw).save(base + ".png")


def load_palette(path):
    with open(path) as fh:
        j = json.load(fh)
    return palette_from_rgb(j["fills"] + j["lines"])


# ------------------------------------------------------------------ sheets
def sheet_image(idx, n, pal):
    """Palette PNG of a state's frames in a full grid; 0 transparent, 1 the marker."""
    F = idx.shape[0]
    cols = COLS.get(F) or int(np.ceil(np.sqrt(F)))
    rows = -(-F // cols)
    canvas = np.zeros((rows * n, cols * n), np.uint8)
    for i in range(F):
        r, c = divmod(i, cols)
        cell = np.where(idx[i] >= 0, idx[i] + 2, 0).astype(np.uint8)
        if not (idx[i] >= 0).any():
            cell[0, 0] = 1           # a blank frame keeps its place in the sheet
        canvas[r * n:(r + 1) * n, c * n:(c + 1) * n] = cell
    im = Image.fromarray(canvas, "P")
    colours = [0, 0, 0, 0, 0, 0] + pal["rgb"].reshape(-1).tolist()
    im.putpalette(colours)
    im.info["transparency"] = bytes([0, 1] + [255] * len(pal["rgb"]))
    return im


def render_items(cache, out_root, keys, sizes, pal, holdouts, states=STATES):
    """Write every sheet of every item in keys, at every size, for states."""
    mats = {key: item_materials(cache, key) for key in keys}
    for n in sizes:
        folders = {}
        for key in keys:
            slot, item = key.split("/")
            folders[key] = os.path.join(out_root, slot, item + SUFFIX[n])
            os.makedirs(folders[key], exist_ok=True)
            with open(os.path.join(folders[key], "profile.json"), "w") as fh:
                json.dump({"frameWidth": n, "frameHeight": n, "pixelArt": True}, fh)
                fh.write("\n")
        for state in states:
            for elev in ELEVATIONS:
                for direction in DIRECTIONS:
                    sheet = Sheet(cache, holdouts, state, elev, direction, n)
                    for key in keys:
                        im = sheet_image(sheet.draw(key, pal, mats[key]), n, pal)
                        im.save(os.path.join(folders[key], f"{state}_{elev}_{direction}.png"),
                                optimize=True, transparency=im.info["transparency"])
            print(f"[pixel-art] {n}px {state}: {len(keys)} items", flush=True)


def cached_items(cache):
    keys = []
    for slot in SLOTS:
        d = os.path.join(cache, slot)
        if os.path.isdir(d):
            keys += [f"{slot}/{i}" for i in sorted(os.listdir(d))]
    return keys


def complete(cache, key):
    return all(os.path.exists(os.path.join(cache, key, f"{s}_{e}_{d}.npz"))
               for s in STATES for e in ("side", "middle") for d in DIRECTIONS) and \
        all(os.path.exists(os.path.join(cache, key, f"{s}_top_{d}.npz")) for s in STATES for d in ("s", "se"))


def main():
    cache, out_root = (os.path.abspath(a) for a in sys.argv[1:3])
    opts = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
    keys = cached_items(cache)
    want = opts["items"].split(",") if "items" in opts else None
    todo = [k for k in keys if want is None or k in want or k.split("/")[1] in want
            or k.split("/")[0] in want]
    sizes = [int(s) for s in opts.get("sizes", "128,64").split(",")]
    if "palette" in opts:
        pal = load_palette(opts["palette"])
    else:
        pal = build_palette(cache, [k for k in keys if complete(cache, k)] or keys)
        save_palette(pal, os.path.join(HERE, "pixel_palette"))
    with open(os.path.join(cache, "holdouts.json")) as fh:
        holdouts = json.load(fh)
    ready = [k for k in todo if complete(cache, k)]
    for key in todo:
        if key not in ready:
            print(f"[pixel-art] {key}: passes incomplete, skipped", flush=True)
    states = opts["states"].split(",") if "states" in opts else list(STATES)
    render_items(cache, out_root, ready, sizes, pal, holdouts, states)


if __name__ == "__main__":
    main()
