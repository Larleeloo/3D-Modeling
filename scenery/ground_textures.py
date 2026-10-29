"""
More ground for Larson's Game, beside the grass: four 512 x 512 pixel-art
tiles that repeat without a seam, drawn here with numpy in the game's
128-colour palette, the same size and scale as grass_ground.py's grass (a
tile 9.6 m across, a texel 1.875 cm - a pixel of the characters' sprites).

    python scenery/ground_textures.py /path/to/Larsons-Game/assets/scenery [preview=scenery/previews]

What it writes (Larson's Game assets/scenery/ground/, beside grass.png; see
the game's assets/scenery/README.md):

    dirt.png           a trodden earth path: brown earth in damper and
                       dustier patches, small cracks, pebbles, a few blades
                       of grass that survived
    forest_floor.png   the floor of a grove: dark soil under fallen leaves
                       (brown, ochre, a few orange and green), pine needles,
                       twigs and cushions of moss
    gravel.png         a bed of stones round rocks: grey, buff and slate
                       stones of every size packed together, dark gaps
                       between them, a weed or two
    meadow.png         a flowering meadow: the grass of grass.png (same seed,
                       same greens, so the two meet without a line) thick
                       with clover and white, yellow, lilac and pink flowers

The game blends them into the grass by area - a path is drawn with dirt, a
grove stands on forest floor, a rock bed on gravel - with ragged, pixel-hard
edges (world/GroundTexture in the game). Like the grass, everything is seen
from above and from any side as the camera orbits, so nothing leans one way:
the light is from the upper left, as the sprites' is, and every mark wraps
round the tile's edges.

Every pixel is one of the palette's colours (scenery_common.Palette).
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scenery_common as common                                     # noqa: E402
import grass_ground as gg                                           # noqa: E402

N = gg.N


def cols(pal, *hexes):
    return [pal.ramp([h])[0] for h in hexes]


def paint(canvas, x, y, colour):
    canvas[int(round(y)) % N, int(round(x)) % N] = colour


def blob(canvas, cx, cy, rx, ry, angle, colour, lit=None, shade=None):
    """A filled ellipse (wrapping), its upper-left rim `lit` and its
    lower-right rim `shade` when given."""
    r = int(math.ceil(max(rx, ry))) + 1
    ca, sa = math.cos(angle), math.sin(angle)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            u = (dx * ca + dy * sa) / max(rx, 0.5)
            v = (-dx * sa + dy * ca) / max(ry, 0.5)
            q = u * u + v * v
            if q > 1.0:
                continue
            c = colour
            if q > 0.45 and shade is not None and dx + dy > 0.6 * r:
                c = shade
            elif q > 0.35 and lit is not None and dx + dy < -0.5 * r:
                c = lit
            paint(canvas, cx + dx, cy + dy, c)


def patches(rng, scale=24, fine=8):
    """Smooth wrap-around noise in -1..1 (two scales mixed, a ragged edge)."""
    n = 0.65 * gg.periodic_noise(rng, N, scale) + 0.35 * gg.periodic_noise(rng, N, fine)
    return n + 0.18 * gg.periodic_noise(rng, N, 2.0)


# ================================================================== dirt

def dirt(rng, pal):
    damp, earth, dust, light, crack, deep = cols(pal, "#64412b", "#80562f", "#98774a", "#b98043", "#4e2507",
                                                 "#231c18")
    n = patches(rng, 20, 7)
    tone = np.where(n > 0.32, 0, np.where(n < -0.30, 2, 1))       # 0 damp, 1 earth, 2 dust
    base = np.array([damp, earth, dust])
    canvas = base[tone].astype(np.float64)
    # grain: little specks a step darker or lighter than where they lie
    marks = [(crack, earth), (damp, dust), (earth, light)]
    for _ in range(9000):
        x, y = rng.integers(N), rng.integers(N)
        dark, lit = marks[tone[y, x]]
        paint(canvas, x, y, dark)
        if rng.uniform() < 0.5:
            paint(canvas, x - 1, y - 1, lit)
            paint(canvas, x - 1, y, lit)
    canvas = gg.clean(canvas)
    # cracks: short jagged dark lines, a lit lip on their upper left
    for _ in range(40):
        x, y = rng.uniform(0, N, 2)
        a = rng.uniform(0, 2 * math.pi)
        for _ in range(rng.integers(5, 14)):
            paint(canvas, x, y, deep)
            paint(canvas, x - 1, y - 1, light if tone[int(y) % N, int(x) % N] == 2 else dust)
            a += rng.uniform(-0.7, 0.7)
            x, y = x + math.cos(a), y + math.sin(a)
    # pebbles
    hi, mid, dark, line = cols(pal, "#b8c0c5", "#918780", "#665d56", "#3e3631")
    for _ in range(160):
        x, y = rng.integers(N), rng.integers(N)
        blob(canvas, x, y, rng.uniform(0.8, 2.2), rng.uniform(0.7, 1.6), rng.uniform(0, math.pi), mid, hi, dark)
        paint(canvas, x + 1, y + 2, line)
    # a few blades of grass that survived the feet
    g1, g2 = cols(pal, "#355316", "#7ea644")
    for _ in range(60):
        x, y = rng.integers(N), rng.integers(N)
        for dx, dy in [(-1, -1), (0, 0), (1, -1)][:rng.integers(2, 4)]:
            paint(canvas, x + dx, y + dy, g1)
        paint(canvas, x - 1, y - 2, g2)
    return canvas


# ================================================================== forest floor

def forest_floor(rng, pal):
    soil, soil2, litter_dark = cols(pal, "#4e2507", "#64412b", "#231101")
    n = patches(rng, 20, 6)
    canvas = np.where((n > 0.1)[..., None], soil, soil2).astype(np.float64)
    # moss cushions in the hollows
    moss, moss_lit, moss_dark = cols(pal, "#355316", "#7ea644", "#213623")
    m = patches(rng, 16, 5)
    cushion = m > 0.30
    canvas[cushion] = moss
    canvas[~cushion & np.roll(cushion, 1, 0)] = moss_dark           # a dark lip under each cushion
    lit = cushion & ~np.roll(cushion, 2, 0) & ~np.roll(cushion, 2, 1)   # and its upper left lit
    canvas[lit] = moss_lit
    # leaves: brown and ochre mostly, some orange, a few still green
    kinds = [
        (cols(pal, "#80562f", "#98774a", "#4e2507"), 5),
        (cols(pal, "#92592a", "#b98043", "#4d1b02"), 4),
        (cols(pal, "#64412b", "#80562f", "#231101"), 4),
        (cols(pal, "#a44f08", "#d9740d", "#4d1b02"), 2),
        (cols(pal, "#b56a40", "#d6925a", "#4d1b02"), 2),
        (cols(pal, "#355316", "#7ea644", "#213623"), 1),
    ]
    weights = np.array([w for _, w in kinds], np.float64)
    weights /= weights.sum()
    for _ in range(9000):
        (c, l, d) = kinds[rng.choice(len(kinds), p=weights)][0]
        x, y = rng.uniform(0, N, 2)
        a = rng.uniform(0, math.pi)
        L, W = rng.uniform(1.8, 3.0), rng.uniform(0.9, 1.5)
        blob(canvas, x, y, L, W, a, c, l, d)
        if rng.uniform() < 0.5:                                    # its midrib
            paint(canvas, x + math.cos(a), y + math.sin(a), d)
            paint(canvas, x, y, d)
        if rng.uniform() < 0.5:                                    # its shadow on the soil
            paint(canvas, x + L * 0.5 + 1, y + 1.5, litter_dark)
    # pine needles: thin straight lines, in little crossed piles
    needle, needle_lit = cols(pal, "#9d5e34", "#b98043")
    for _ in range(1400):
        x, y = rng.uniform(0, N, 2)
        a = rng.uniform(0, math.pi)
        L = rng.integers(3, 6)
        c = needle_lit if rng.uniform() < 0.35 else needle
        for t in range(L):
            paint(canvas, x + t * math.cos(a), y + t * math.sin(a), c)
    # twigs: darker, longer, a lit pixel along their upper side
    twig, twig_lit = cols(pal, "#4d1b02", "#80562f")
    for _ in range(90):
        x, y = rng.uniform(0, N, 2)
        a = rng.uniform(0, math.pi)
        L = rng.integers(6, 13)
        for t in range(L):
            px, py = x + t * math.cos(a), y + t * math.sin(a)
            paint(canvas, px, py, twig)
            if t % 3 == 1:
                paint(canvas, px - 1, py - 1, twig_lit)
        if rng.uniform() < 0.6:                                    # a side twig
            b = a + rng.choice([-0.8, 0.8])
            sx, sy = x + L / 2 * math.cos(a), y + L / 2 * math.sin(a)
            for t in range(1, 4):
                paint(canvas, sx + t * math.cos(b), sy + t * math.sin(b), twig)
    return canvas


# ================================================================== gravel

def gravel(rng, pal):
    gap, gap2 = cols(pal, "#3e3631", "#41362f")
    canvas = np.zeros((N, N, 3)) + gap
    canvas[gg.periodic_noise(rng, N, 3) > 0.2] = gap2
    tones = [
        cols(pal, "#918780", "#b8a28c", "#665d56"),
        cols(pal, "#909094", "#c2c4cd", "#5d5d62"),
        cols(pal, "#b8a28c", "#e0be8f", "#918780"),
        cols(pal, "#5f6977", "#909094", "#324661"),
        cols(pal, "#665d56", "#918780", "#3e3631"),
    ]
    # bigger stones first, smaller ones filling the gaps between them
    for count, size in ((2600, (2.6, 4.2)), (6000, (1.6, 2.6)), (9000, (1.0, 1.6))):
        for _ in range(count):
            c, l, d = tones[rng.integers(len(tones))]
            r = rng.uniform(*size)
            blob(canvas, rng.uniform(0, N), rng.uniform(0, N), r, r * rng.uniform(0.6, 1.0),
                 rng.uniform(0, math.pi), c, l, d)
    # a weed or two between the stones
    g1, g2, g3 = cols(pal, "#017647", "#3ba440", "#7ea644")
    for _ in range(26):
        x, y = rng.integers(N), rng.integers(N)
        for dx, dy in [(-1, -1), (0, 0), (1, -1), (-2, -2), (2, -2), (0, -1)]:
            paint(canvas, x + dx, y + dy, g1)
        paint(canvas, x - 2, y - 3, g3)
        paint(canvas, x + 1, y - 2, g2)
    return canvas


# ================================================================== meadow

def meadow(rng, pal, seed):
    """The lawn of grass.png (its seed, so its greens and patches) with many
    more flowers and clover."""
    canvas = gg.clean(gg.grass(np.random.default_rng(seed), pal))
    shade = pal.ramp([gg.SHADOW])[0]
    flowers = [cols(pal, *f) for f in (("#ffffff", "#f9c36d"), ("#f1f1f8", "#fcdd9e"), ("#d1b2f5", "#fcdd9e"),
                                       ("#f9c36d", "#fcdd9e"), ("#ffbdc3", "#fcdd9e"), ("#fab33e", "#d18806"))]
    for k in range(2300):
        x, y = rng.integers(N), rng.integers(N)
        petal, centre = flowers[rng.integers(len(flowers))]
        if rng.uniform() < 0.35:                                   # a small round one
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                paint(canvas, x + dx, y + dy, petal)
            paint(canvas, x, y, centre)
            paint(canvas, x + 2, y + 1, shade)
            paint(canvas, x + 1, y + 2, shade)
        else:
            for dx, dy in ((0, -1), (-1, 0), (1, 0), (0, 1)):
                paint(canvas, x + dx, y + dy, petal)
            paint(canvas, x, y, centre)
            paint(canvas, x + 1, y + 1, shade)
            paint(canvas, x + 2, y, shade)
            paint(canvas, x, y + 2, shade)
    leaf, light, line = cols(pal, *gg.CLOVER)
    for _ in range(260):
        x, y = rng.integers(N), rng.integers(N)
        for ox, oy in ((0, -2), (-2, 1), (2, 1)):
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                paint(canvas, x + ox + dx, y + oy + dy, leaf)
            paint(canvas, x + ox, y + oy, light)
            paint(canvas, x + ox + 1, y + oy + 2, line)
    return canvas


# ================================================================== writing

TILES = {
    "dirt": lambda rng, pal: dirt(rng, pal),
    "forest_floor": lambda rng, pal: forest_floor(rng, pal),
    "gravel": lambda rng, pal: gravel(rng, pal),
    "meadow": lambda rng, pal: meadow(rng, pal, 7),
}
SEEDS = {"dirt": 11, "forest_floor": 13, "gravel": 17, "meadow": 19}


def make(name):
    pal = common.Palette()
    rgb = pal.snap(TILES[name](np.random.default_rng(SEEDS[name]), pal))
    pal.check(np.dstack([rgb, np.full((N, N), 255, np.uint8)]))
    return rgb


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    args = [a for a in argv if "=" not in a]
    folder = os.path.join(args[0], "ground")
    tiles = {}
    for name in TILES:
        rgb = make(name)
        gg.write(rgb, os.path.join(folder, f"{name}.png"))
        tiles[name] = rgb
        print(f"[ground] wrote {folder}/{name}.png: {len(np.unique(rgb.reshape(-1, 3), axis=0))} colours")
    if "preview" in opts:
        from PIL import Image
        os.makedirs(opts["preview"], exist_ok=True)
        crops = [np.array(Image.open(os.path.join(folder, "grass.png")).convert("RGB"))[:160, :160]] \
            if os.path.exists(os.path.join(folder, "grass.png")) else []
        crops += [t[:160, :160] for t in tiles.values()]
        strip = np.concatenate([np.pad(c, ((0, 0), (0, 4), (0, 0)), constant_values=255) for c in crops], axis=1)
        Image.fromarray(strip).resize((strip.shape[1] * 3, strip.shape[0] * 3), Image.NEAREST) \
            .save(os.path.join(opts["preview"], "ground_textures.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
