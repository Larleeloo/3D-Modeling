"""
More ground for Larson's Game, beside the grass: sixteen 512 x 512 pixel-art
tiles that repeat without a seam, drawn here with numpy in the game's
128-colour palette, the same size and scale as grass_ground.py's grass (a
tile 9.6 m across, a texel 1.875 cm - a pixel of the characters' sprites).

    python scenery/ground_textures.py /path/to/Larsons-Game/assets/scenery [preview=scenery/previews]
                                      [only=cobbles,flagstones]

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

and the biomes' (the game's world/Biome paints them):

    sand.png           the shore: pale sand, wind ripples, shells, pebbles
    mud.png            the marsh: dark wet mud, puddles, slime, bird tracks
    snow.png           the mountains' snow: drifts, blue hollows, sparkle
    stone.png          bare mountain rock: slabs, cracks, scree, lichen
    jungle_floor.png   black loam, big fallen leaves, roots, seedlings
    dry_grass.png      the savannah: golden straw blades, red earth showing
    ash.png            the waste: grey ash in drifts, a few cracks, cinders,
                       charred twigs, a bleached bone
    crystal.png        the crystal biome: violet stone whose grain shifts
                       through blue, mint and rose, crystal shards

and the roads and paths Creative Mode paints:

    cobbles.png        a cobbled road: rounded setts in rows, dark joints
    flagstones.png     big squarish slabs of sandstone and slate, mossy joints
    brick_path.png     red and brown bricks in a running bond, pale mortar
    packed_path.png    pale trodden earth and gravel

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


# ================================================================== the biomes' ground
#
# Eight more tiles, one (or two) for each of the game's biomes: the beach's
# and the dunes' sand, the marsh's mud, the mountains' snow and bare stone,
# the jungle's floor, the savannah's dry grass, the waste's ash and the
# crystal biome's iridescent ground.

def specks(canvas, rng, count, colour, lit=None, where=None):
    """Single dark pixels with a lit one on their upper left (grain)."""
    for _ in range(count):
        x, y = rng.integers(N), rng.integers(N)
        if where is not None and not where[y, x]:
            continue
        paint(canvas, x, y, colour)
        if lit is not None:
            paint(canvas, x - 1, y - 1, lit)


def sand(rng, pal):
    """Beach sand: pale and warm, the wind's ripples across it in soft
    lines, a damper patch here and there, shells and a few pebbles."""
    pale, base, damp, lit, ripple = cols(pal, "#feedc7", "#e0be8f", "#bea777", "#fff0db", "#b8a28c")
    n = patches(rng, 22, 8)
    canvas = np.where((n < -0.35)[..., None], damp, np.where((n > 0.35)[..., None], pale, base)).astype(np.float64)
    # ripples: wavy lines running across the tile (they wrap, so whole waves)
    yy, xx = np.mgrid[0:N, 0:N]
    wob = 6 * gg.periodic_noise(rng, N, 18)
    phase = (yy + wob + 3 * np.sin(2 * math.pi * xx / N * 3)) / 11.0
    broken = gg.periodic_noise(rng, N, 5) > -0.15
    line = (np.abs(phase - np.round(phase)) < 0.05) & broken & (n > -0.35)
    canvas[line] = ripple
    canvas[np.roll(line, -1, 0) & ~line & (n < 0.35)] = pale
    specks(canvas, rng, 7000, ripple, None)
    specks(canvas, rng, 3000, pale, None)
    # shells: little pink and white fans
    for _ in range(70):
        x, y = rng.integers(N), rng.integers(N)
        c, l, d = cols(pal, *[("#ffbdc3", "#fff0db", "#b56a40"), ("#fff0db", "#ffffff", "#b8a28c"),
                              ("#ff9c8a", "#ffd7b5", "#b56a40")][rng.integers(3)])
        blob(canvas, x, y, rng.uniform(1.2, 2.0), rng.uniform(1.0, 1.4), rng.uniform(0, math.pi), c, l, d)
        paint(canvas, x + 1, y + 2, ripple)
    hi, mid, dark, _ = cols(pal, *gg.PEBBLE)
    for _ in range(60):
        x, y = rng.integers(N), rng.integers(N)
        blob(canvas, x, y, rng.uniform(0.8, 1.6), rng.uniform(0.7, 1.2), rng.uniform(0, math.pi), mid, hi, dark)
    return canvas


def mud(rng, pal):
    """The marsh's wet mud: dark, puddles shining with the sky in the
    hollows, green slime round them, reed stubble and footprints of birds."""
    dark, wet, drier, lit = cols(pal, "#41362f", "#3e3631", "#64412b", "#80562f")
    n = patches(rng, 18, 6)
    canvas = np.where((n > 0.15)[..., None], drier, dark).astype(np.float64)
    specks(canvas, rng, 9000, wet, lit, where=n > 0.15)
    specks(canvas, rng, 6000, cols(pal, "#231c18")[0], None, where=n <= 0.15)
    # puddles: the sky in them, a dark rim, a slimy green edge
    pud = patches(rng, 14, 4) > 0.42
    edge = pud & ~(np.roll(pud, 1, 0) & np.roll(pud, -1, 0) & np.roll(pud, 1, 1) & np.roll(pud, -1, 1))
    sky, sky_lit, rim = cols(pal, "#5f6977", "#909094", "#231c18")
    canvas[pud] = sky
    shine = pud & (gg.periodic_noise(rng, N, 3) > 0.45)
    canvas[shine] = sky_lit
    canvas[edge] = rim
    slime = (np.roll(pud, 2, 0) | np.roll(pud, -2, 1) | np.roll(pud, 2, 1)) & ~pud & ~edge
    g1, g2 = cols(pal, "#213623", "#355316")
    canvas[slime & (gg.periodic_noise(rng, N, 2) > 0.0)] = g1
    canvas[slime & (gg.periodic_noise(rng, N, 2) > 0.5)] = g2
    # reed stubble: short pale stalks, broken off
    st, st_lit = cols(pal, "#98774a", "#bea777")
    for _ in range(260):
        x, y = rng.integers(N), rng.integers(N)
        if pud[y % N, x % N]:
            continue
        for t in range(rng.integers(2, 4)):
            paint(canvas, x + t, y - t, st)
        paint(canvas, x - 1, y, st_lit)
    # birds' footprints
    fp = cols(pal, "#231c18")[0]
    for _ in range(30):
        x, y = rng.integers(N), rng.integers(N)
        for k in range(4):
            px, py = x + k * 5, y + (k % 2) * 3
            for dx, dy in ((0, 0), (-1, -1), (1, -1), (0, -2)):
                paint(canvas, px + dx, py + dy, fp)
    return canvas


def snow(rng, pal):
    """Snow: white, blue-grey in its hollows, wind-carved drifts, sparkle,
    and a stone or a sprig of heather poking through."""
    white, shade, deep, glint = cols(pal, "#f1f1f8", "#c2c4cd", "#b8c0c5", "#ffffff")
    n = patches(rng, 24, 8)
    canvas = np.where((n < -0.25)[..., None], shade, white).astype(np.float64)
    canvas[n < -0.55] = deep
    # drift lines: the lee side of each drift a band of shade
    yy, xx = np.mgrid[0:N, 0:N]
    wob = 8 * gg.periodic_noise(rng, N, 30)
    phase = (xx + yy * 0.3 + wob) / 26.0
    lee = ((phase - np.floor(phase)) < 0.07) & (gg.periodic_noise(rng, N, 7) > 0.05)
    canvas[lee & (n > -0.25)] = shade
    specks(canvas, rng, 2500, glint, None, where=n > -0.25)
    specks(canvas, rng, 2500, shade, None, where=n > -0.1)
    stone = cols(pal, "#909094", "#c2c4cd", "#5d5d62")
    for _ in range(40):
        x, y = rng.integers(N), rng.integers(N)
        blob(canvas, x, y, rng.uniform(1.2, 2.6), rng.uniform(0.8, 1.6), rng.uniform(0, math.pi), *stone)
        paint(canvas, x + 1, y + 2, deep)
    h1, h2 = cols(pal, "#571a34", "#832852")
    for _ in range(18):
        x, y = rng.integers(N), rng.integers(N)
        for dx, dy in ((0, 0), (-1, -1), (1, -1), (0, -2), (-2, -2), (2, -1)):
            paint(canvas, x + dx, y + dy, h1 if (dx + dy) % 2 else h2)
    return canvas


def stone(rng, pal):
    """Bare mountain rock: grey slabs split by dark cracks, each slab lit on
    its upper left edge, scree in the gaps, lichen on a few."""
    mid, lit, dark, crack = cols(pal, "#909094", "#c2c4cd", "#5d5d62", "#171618")
    canvas = np.zeros((N, N, 3)) + mid
    # slabs: a Voronoi of jittered points, each slab its own tone
    k = 15
    pts = []
    for gy in range(k):
        for gx in range(k):
            pts.append(((gx + rng.uniform(0.15, 0.85)) * N / k, (gy + rng.uniform(0.15, 0.85)) * N / k))
    pts = np.array(pts)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    wob = 4 * gg.periodic_noise(rng, N, 6)
    best = np.full((N, N), np.inf)
    second = np.full((N, N), np.inf)
    owner = np.zeros((N, N), np.int64)
    owner2 = np.zeros((N, N), np.int64)
    for i, (px, py) in enumerate(pts):
        dx = (xx - px + N / 2) % N - N / 2
        dy = (yy - py + N / 2) % N - N / 2
        d = np.sqrt(dx * dx * 0.55 + dy * dy * 1.6) + wob        # stretched: the rock's bedding runs across
        closer = d < best
        between = ~closer & (d < second)
        second = np.where(closer, best, np.where(between, d, second))
        owner2 = np.where(closer, owner, np.where(between, i, owner2))
        owner = np.where(closer, i, owner)
        best = np.where(closer, d, best)
    # the rock's tone wanders smoothly over it, a little different slab to slab
    tones = cols(pal, "#5f6977", "#909094", "#918780", "#b8c0c5")
    shade_n = patches(rng, 26, 9) + 0.25 * (np.array([hash((i * 7) % 13) % 5 for i in range(len(pts))]) / 4.0
                                             - 0.5)[owner]
    canvas = np.array(tones)[np.digitize(shade_n, [-0.45, 0.1, 0.5])].astype(np.float64)
    # a crack only along some of the slabs' borders, so the rock reads as one
    # mass split here and there, not paving
    pair = (np.minimum(owner, owner2) * 7919 + np.maximum(owner, owner2) * 104729) % 1000 / 1000.0
    gap = ((second - best) < 1.4) & (pair < 0.55)
    canvas[gap] = crack
    canvas[np.roll(gap, 1, 0) & np.roll(gap, 1, 1) & ~gap] = lit
    canvas[np.roll(gap, -1, 0) & ~gap] = dark
    specks(canvas, rng, 3500, dark, None, where=~gap)
    specks(canvas, rng, 1500, lit, None, where=~gap)
    grain = gg.periodic_noise(rng, N, 3) > 0.55
    canvas[grain & ~gap] = dark
    # lichen
    l1, l2 = cols(pal, "#bea777", "#7ea644")
    lich = patches(rng, 8, 3) > 0.62
    canvas[lich & ~gap] = l1
    canvas[lich & ~gap & (gg.periodic_noise(rng, N, 2) > 0.3)] = l2
    return canvas


def jungle_floor(rng, pal):
    """The jungle's floor: black-brown loam, big glossy fallen leaves, roots
    snaking over it, seedlings and moss."""
    soil, soil2, deep = cols(pal, "#231101", "#4e2507", "#020100")
    n = patches(rng, 16, 5)
    canvas = np.where((n > 0.0)[..., None], soil2, soil).astype(np.float64)
    specks(canvas, rng, 7000, deep, None)
    moss, moss_lit = cols(pal, "#01412b", "#036747")
    canvas[patches(rng, 12, 4) > 0.45] = moss
    canvas[patches(rng, 12, 4) > 0.62] = moss_lit
    # roots: thick wandering lines, lit along their upper edge
    root, root_lit, root_dark = cols(pal, "#64412b", "#98774a", "#231101")
    for _ in range(14):
        x, y = rng.uniform(0, N, 2)
        a = rng.uniform(0, 2 * math.pi)
        w = rng.uniform(1.2, 2.4)
        for _ in range(rng.integers(40, 110)):
            blob(canvas, x, y, w, w, 0, root, None, None)
            paint(canvas, x - w * 0.7, y - w * 0.7, root_lit)
            paint(canvas, x + w * 0.7, y + w * 0.9, root_dark)
            a += rng.uniform(-0.25, 0.25)
            x, y = x + math.cos(a), y + math.sin(a)
            w = max(0.8, w * 0.995)
    # big leaves: dark glossy greens and a few yellowed, a pale midrib
    kinds = [cols(pal, "#017647", "#0d9e44", "#01412b"), cols(pal, "#036747", "#2f9c75", "#011c10"),
             cols(pal, "#355316", "#7ea644", "#151506"), cols(pal, "#9a5e00", "#d18806", "#4d1b02")]
    rib = cols(pal, "#8edb7a")[0]
    for _ in range(900):
        c, l, d = kinds[rng.choice(4, p=[0.35, 0.3, 0.2, 0.15])]
        x, y = rng.uniform(0, N, 2)
        a = rng.uniform(0, math.pi)
        L, W = rng.uniform(3.5, 6.5), rng.uniform(1.6, 2.6)
        blob(canvas, x, y, L, W, a, c, l, d)
        for t in np.linspace(-L * 0.8, L * 0.8, int(L * 1.6)):
            paint(canvas, x + t * math.cos(a), y + t * math.sin(a), rib if rng.uniform() < 0.5 else l)
    # seedlings
    g1, g2 = cols(pal, "#0d9e44", "#75f676")
    for _ in range(90):
        x, y = rng.integers(N), rng.integers(N)
        for dx, dy in ((0, 0), (-1, -1), (1, -1), (-2, -1), (2, -1)):
            paint(canvas, x + dx, y + dy, g1)
        paint(canvas, x - 2, y - 2, g2)
    return canvas


def dry_grass(rng, pal):
    """The savannah's grass, dried to gold: thick straw blades in golden,
    tawny and pale patches, darker stems between, bare red earth showing in
    a few worn spots, a green clump or two where there is water."""
    gold, tawny, olive, lit, pale, dark = cols(pal, "#b98043", "#ae783a", "#98774a", "#edb251", "#f9c36d",
                                               "#80562f")
    n = patches(rng, 22, 8)
    tone = np.where(n > 0.3, 0, np.where(n < -0.3, 2, 1))       # 0 gold, 1 tawny, 2 olive
    canvas = np.array([gold, tawny, olive])[tone].astype(np.float64)
    earth = patches(rng, 14, 5) > 0.62
    e1, e2 = cols(pal, "#b56a40", "#d6925a")
    canvas[earth] = e1
    canvas[earth & (gg.periodic_noise(rng, N, 2) > 0.3)] = e2
    # blades: short strokes leaning every way (it is seen from above), a lit
    # tip on most, so the patches read as a thick dry sward
    for _ in range(16000):
        cx, cy = rng.integers(N), rng.integers(N)
        if earth[cy, cx] and rng.uniform() < 0.85:
            continue
        a = rng.uniform(0, 2 * math.pi)
        L = rng.integers(3, 7)
        t = tone[cy, cx]
        body = (dark, dark, dark)[t] if rng.uniform() < 0.35 else (lit, gold, tawny)[t]
        tip = (pale, lit, gold)[t]
        for k in range(L):
            paint(canvas, cx + k * math.cos(a), cy + k * math.sin(a), body if k < L - 1 else tip)
    g1, g2 = cols(pal, "#355316", "#7ea644")
    for _ in range(30):
        x, y = rng.integers(N), rng.integers(N)
        for dx, dy in ((-1, -1), (0, 0), (1, -1), (0, -1), (-2, -2), (2, -2)):
            paint(canvas, x + dx, y + dy, g1)
        paint(canvas, x - 1, y - 2, g2)
    specks(canvas, rng, 2000, dark, None, where=earth)
    return canvas


def ash(rng, pal):
    """The waste: grey ash over cracked, scorched earth, the cracks black,
    cinders, charred twigs and a bleached bone or two."""
    ash_c, ash_dark, ash_lit, earth, pale = cols(pal, "#918780", "#665d56", "#b8c0c5", "#41362f", "#c2c4cd")
    n = patches(rng, 20, 6)
    canvas = np.where((n > 0.15)[..., None], ash_lit, np.where((n < -0.4)[..., None], earth, ash_c)).astype(
        np.float64)
    # drifts of finer, paler ash, combed by the wind
    drift = patches(rng, 9, 3) > 0.45
    canvas[drift] = pale
    specks(canvas, rng, 9000, ash_dark, ash_lit)
    # the cracked crust: a Voronoi of plates, black between them
    k = 12
    pts = np.array([((gx + rng.uniform(0.1, 0.9)) * N / k, (gy + rng.uniform(0.1, 0.9)) * N / k)
                    for gy in range(k) for gx in range(k)])
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    best = np.full((N, N), np.inf)
    second = np.full((N, N), np.inf)
    for px, py in pts:
        dx = (xx - px + N / 2) % N - N / 2
        dy = (yy - py + N / 2) % N - N / 2
        d = np.sqrt(dx * dx + dy * dy)
        closer = d < best
        second = np.where(closer, best, np.minimum(second, d))
        best = np.where(closer, d, best)
    crack_c, lip = cols(pal, "#171618", "#b8c0c5")
    gap = ((second - best) < 1.0) & (patches(rng, 10, 4) > 0.05) & ~drift
    canvas[gap] = crack_c
    edge = cols(pal, "#665d56")[0]
    canvas[(np.roll(gap, 1, 0) | np.roll(gap, -1, 1)) & ~gap & ~drift] = edge
    # cinders: a few still glowing
    c1, c2 = cols(pal, "#601b17", "#d9740d")
    for _ in range(120):
        x, y = rng.integers(N), rng.integers(N)
        paint(canvas, x, y, c1)
        if rng.uniform() < 0.25:
            paint(canvas, x, y, c2)
    # charred twigs
    tw = cols(pal, "#130e0f")[0]
    for _ in range(70):
        x, y = rng.uniform(0, N, 2)
        a = rng.uniform(0, math.pi)
        for t in range(rng.integers(4, 10)):
            paint(canvas, x + t * math.cos(a), y + t * math.sin(a), tw)
    # bones
    b, bl, bd = cols(pal, "#e0be8f", "#fff0db", "#a2846a")
    for _ in range(14):
        x, y = rng.uniform(0, N, 2)
        a = rng.uniform(0, math.pi)
        L = rng.integers(5, 9)
        for t in range(L):
            paint(canvas, x + t * math.cos(a), y + t * math.sin(a), b)
            paint(canvas, x + t * math.cos(a) - 1, y + t * math.sin(a) - 1, bl)
        for e in (0, L - 1):
            blob(canvas, x + e * math.cos(a), y + e * math.sin(a), 1.4, 1.4, 0, b, bl, bd)
    return canvas


def crystal(rng, pal):
    """The crystal biome's ground: pale violet stone, its grain shifting
    through blue, mint and rose like the inside of a shell, crystal shards
    growing out of it, each with a white glint."""
    base, lit, dark, line = cols(pal, "#948bd1", "#d1b2f5", "#636092", "#13112d")
    n = patches(rng, 24, 8)
    canvas = np.where((n < -0.3)[..., None], dark, np.where((n > 0.4)[..., None], lit, base)).astype(np.float64)
    # the sheen: thin bands along the contours of a slow field, cycling through
    # the hues like the inside of a shell
    field = gg.periodic_noise(rng, N, 36) + 0.35 * gg.periodic_noise(rng, N, 12)
    sheen = cols(pal, "#92b9ff", "#c3fec0", "#f4affd", "#8995f6", "#e6ffce", "#e9d3ef")
    level = field * 9.0
    frac = level - np.floor(level)
    band = (frac > 0.38) & (frac < 0.62) & (n > -0.3)
    which = np.floor(level).astype(np.int64) % len(sheen)
    canvas[band] = np.array(sheen)[which[band]]
    specks(canvas, rng, 7000, dark, lit)
    # veins: thin dark lines with a light lip
    for _ in range(30):
        x, y = rng.uniform(0, N, 2)
        a = rng.uniform(0, 2 * math.pi)
        for _ in range(rng.integers(10, 30)):
            paint(canvas, x, y, line)
            paint(canvas, x - 1, y - 1, lit)
            a += rng.uniform(-0.5, 0.5)
            x, y = x + math.cos(a), y + math.sin(a)
    # shards: little faceted crystals, each a light and a dark face and a glint
    kinds = [cols(pal, "#92b9ff", "#e6ffce", "#4b52f4"), cols(pal, "#f4affd", "#ffffff", "#b722e7"),
             cols(pal, "#c3fec0", "#ffffff", "#2f9c75"), cols(pal, "#8995f6", "#e9d3ef", "#3711a4")]
    glint = cols(pal, "#ffffff")[0]
    for _ in range(320):
        c, l, d = kinds[rng.integers(len(kinds))]
        x, y = rng.integers(N), rng.integers(N)
        s = rng.integers(2, 5)
        for t in range(s):
            for u in range(-t // 2, t // 2 + 1):
                paint(canvas, x + u, y - s + t, l if u < 0 else c)
        for u in range(-s // 2, s // 2 + 1):
            paint(canvas, x + u, y, d)
        paint(canvas, x - 1, y - s + 1, glint)
        paint(canvas, x + s // 2 + 1, y, line)
    return canvas


# ================================================================== roads and paths

def cells(rng, pts, stretch=(1.0, 1.0), wobble=0.0, manhattan=0.0):
    """A wrap-around Voronoi of `pts`: for each pixel its nearest point, the
    next nearest, and how far each is (stretched, wobbled; `manhattan` 0..1
    squares the cells off)."""
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    wob = wobble * gg.periodic_noise(rng, N, 6) if wobble else 0.0
    best = np.full((N, N), np.inf)
    second = np.full((N, N), np.inf)
    owner = np.zeros((N, N), np.int64)
    for i, (px, py) in enumerate(pts):
        dx = np.abs((xx - px + N / 2) % N - N / 2) * stretch[0]
        dy = np.abs((yy - py + N / 2) % N - N / 2) * stretch[1]
        d = (1 - manhattan) * np.sqrt(dx * dx + dy * dy) + manhattan * np.maximum(dx, dy) + wob
        closer = d < best
        second = np.where(closer, best, np.minimum(second, d))
        owner = np.where(closer, i, owner)
        best = np.where(closer, d, best)
    return owner, best, second


def rims(canvas, solid, lit, shade):
    """Each stone's upper-left rim lit and its lower-right shaded, where
    `solid` (a stone, not a gap) meets a gap."""
    gap = ~solid
    canvas[solid & np.roll(gap, 1, 0) | solid & np.roll(gap, 1, 1)] = lit
    canvas[solid & (np.roll(gap, -1, 0) | np.roll(gap, -1, 1))] = shade


def cobbles(rng, pal):
    """A cobbled road: rounded grey and buff setts in rows, each lit on its
    upper left and shaded on its lower right, set in dark gritty joints with
    a weed here and there."""
    rows, per = 46, 40                                    # 512 / 46 ≈ 11 px (20 cm) a row
    pts = []
    for r in range(rows):
        off = (r % 2) * 0.5
        for c in range(per):
            pts.append(((c + off + rng.uniform(-0.18, 0.18)) * N / per,
                        (r + 0.5 + rng.uniform(-0.15, 0.15)) * N / rows))
    owner, best, second = cells(rng, pts, stretch=(1.0, 1.1), wobble=0.9)
    joint, joint2 = cols(pal, "#3e3631", "#2b2522")
    tones = [cols(pal, "#909094", "#c2c4cd", "#5d5d62"), cols(pal, "#918780", "#b8a28c", "#665d56"),
             cols(pal, "#b8a28c", "#e0be8f", "#918780"), cols(pal, "#5f6977", "#909094", "#324661"),
             cols(pal, "#665d56", "#918780", "#3e3631")]
    pick = np.array([rng.choice(len(tones), p=[0.34, 0.26, 0.14, 0.14, 0.12]) for _ in pts])
    base = np.array([t[0] for t in tones])[pick][owner].astype(np.float64)
    # rounded: the joint wider at the cells' corners, where three meet
    solid = (second - best) > 1.6 + 0.9 * (best > 5.2)
    canvas = np.where(solid[..., None], base, joint).astype(np.float64)
    canvas[~solid & (gg.periodic_noise(rng, N, 2) > 0.35)] = joint2
    lit = np.array([t[1] for t in tones])[pick][owner]
    shade = np.array([t[2] for t in tones])[pick][owner]
    gap = ~solid
    up = solid & (np.roll(gap, 1, 0) | np.roll(gap, 1, 1))
    down = solid & (np.roll(gap, -1, 0) | np.roll(gap, -1, 1))
    canvas[up] = lit[up]
    canvas[down] = shade[down]
    specks(canvas, rng, 2500, joint, None, where=solid & ~up & ~down)
    # a few worn, polished ones and a weed or two in the joints
    g1, g2 = cols(pal, "#355316", "#7ea644")
    for _ in range(40):
        x, y = rng.integers(N), rng.integers(N)
        if solid[y, x]:
            continue
        paint(canvas, x, y, g1)
        paint(canvas, x - 1, y - 1, g2)
    return canvas


def flagstones(rng, pal):
    """Flagstone paving: big, flat, squarish slabs of sandstone and slate,
    each its own tone, in narrow joints of earth and moss, a crack or two."""
    k = 12                                                # ≈ 43 px (80 cm) a slab
    pts = [((gx + rng.uniform(0.25, 0.75)) * N / k, (gy + rng.uniform(0.25, 0.75)) * N / k)
           for gy in range(k) for gx in range(k)]
    owner, best, second = cells(rng, pts, wobble=1.5, manhattan=0.75)
    tones = [cols(pal, "#b8a28c", "#e0be8f", "#918780"), cols(pal, "#909094", "#c2c4cd", "#5d5d62"),
             cols(pal, "#918780", "#b8a28c", "#665d56"), cols(pal, "#bea777", "#e0be8f", "#918780")]
    pick = np.array([rng.integers(len(tones)) for _ in pts])
    base = np.array([t[0] for t in tones])[pick][owner].astype(np.float64)
    solid = (second - best) > 1.8
    earth, moss = cols(pal, "#4e2507", "#355316")
    canvas = np.where(solid[..., None], base, earth).astype(np.float64)
    canvas[~solid & (patches(rng, 10, 4) > 0.1)] = moss
    lit = np.array([t[1] for t in tones])[pick][owner]
    shade = np.array([t[2] for t in tones])[pick][owner]
    gap = ~solid
    up = solid & (np.roll(gap, 1, 0) | np.roll(gap, 1, 1))
    down = solid & (np.roll(gap, -1, 0) | np.roll(gap, -1, 1))
    canvas[up] = lit[up]
    canvas[down] = shade[down]
    # the stone's grain and wear
    grain = (gg.periodic_noise(rng, N, 3) > 0.5) & solid & ~up & ~down
    canvas[grain] = shade[grain]
    specks(canvas, rng, 3000, cols(pal, "#665d56")[0], None, where=solid)
    # cracks across a few slabs
    crack = cols(pal, "#3e3631")[0]
    for _ in range(30):
        x, y = rng.uniform(0, N, 2)
        a = rng.uniform(0, 2 * math.pi)
        for _ in range(rng.integers(6, 18)):
            if not solid[int(y) % N, int(x) % N]:
                break
            paint(canvas, x, y, crack)
            a += rng.uniform(-0.6, 0.6)
            x, y = x + math.cos(a), y + math.sin(a)
    return canvas


def brick_path(rng, pal):
    """A brick path: red and brown bricks in a running bond, half a brick
    over row to row, in pale mortar, each brick lit on its top edge."""
    bw, bh = 16, 8                                        # 30 x 15 cm
    yy, xx = np.mgrid[0:N, 0:N]
    row = yy // bh
    col = (xx + (row % 2) * (bw // 2)) // bw
    mortar = ((yy % bh) == 0) | (((xx + (row % 2) * (bw // 2)) % bw) == 0)
    tones = [cols(pal, "#9a4a36", "#b8664a", "#6e3328"), cols(pal, "#80562f", "#a8763e", "#5a3a22"),
             cols(pal, "#a8553c", "#c97a52", "#7a3a2a"), cols(pal, "#6e3328", "#9a4a36", "#4e2507")]
    nb = (N // bh) * (N // bw)
    pick = rng.integers(len(tones), size=nb)
    idx = (row % (N // bh)) * (N // bw) + col % (N // bw)
    canvas = np.array([t[0] for t in tones])[pick][idx].astype(np.float64)
    lit = np.array([t[1] for t in tones])[pick][idx]
    shade = np.array([t[2] for t in tones])[pick][idx]
    top = ((yy % bh) == 1) & ~mortar
    bottom = ((yy % bh) == bh - 1) & ~mortar
    canvas[top] = lit[top]
    canvas[bottom] = shade[bottom]
    m1, m2 = cols(pal, "#b8a28c", "#918780")
    canvas[mortar] = m1
    canvas[mortar & (gg.periodic_noise(rng, N, 2) > 0.2)] = m2
    specks(canvas, rng, 4000, cols(pal, "#4e2507")[0], None, where=~mortar & ~top)
    # moss and grit in some of the joints
    moss = cols(pal, "#355316")[0]
    canvas[mortar & (patches(rng, 12, 4) > 0.45)] = moss
    return canvas


def packed_path(rng, pal):
    """A packed earth and gravel path: pale, hard-trodden ground, fine grit
    and small stones pressed into it, a few darker damp patches."""
    damp, earth, pale, light = cols(pal, "#80562f", "#98774a", "#b8a28c", "#e0be8f")
    n = patches(rng, 22, 8)
    tone = np.where(n > 0.38, 0, np.where(n < -0.25, 2, 1))
    canvas = np.array([damp, earth, pale])[tone].astype(np.float64)
    marks = [(cols(pal, "#64412b")[0], earth), (damp, pale), (earth, light)]
    for _ in range(12000):
        x, y = rng.integers(N), rng.integers(N)
        dark, lit = marks[tone[y, x]]
        paint(canvas, x, y, dark)
        if rng.uniform() < 0.4:
            paint(canvas, x - 1, y - 1, lit)
    canvas = gg.clean(canvas)
    grit, glint = cols(pal, "#665d56", "#e0be8f")
    specks(canvas, rng, 7000, grit, glint)
    specks(canvas, rng, 3000, cols(pal, "#80562f")[0], None)
    tones = [cols(pal, "#909094", "#c2c4cd", "#5d5d62"), cols(pal, "#918780", "#b8a28c", "#665d56"),
             cols(pal, "#b8a28c", "#e0be8f", "#918780")]
    line = cols(pal, "#3e3631")[0]
    for _ in range(1500):
        x, y = rng.integers(N), rng.integers(N)
        mid, hi, dark = tones[rng.integers(len(tones))]
        blob(canvas, x, y, rng.uniform(0.9, 2.3), rng.uniform(0.8, 1.7), rng.uniform(0, math.pi), mid, hi, dark)
        paint(canvas, x + 1, y + 2, line)
    return canvas


# ================================================================== writing

TILES = {
    "dirt": lambda rng, pal: dirt(rng, pal),
    "forest_floor": lambda rng, pal: forest_floor(rng, pal),
    "gravel": lambda rng, pal: gravel(rng, pal),
    "meadow": lambda rng, pal: meadow(rng, pal, 7),
    "sand": sand,
    "mud": mud,
    "snow": snow,
    "stone": stone,
    "jungle_floor": jungle_floor,
    "dry_grass": dry_grass,
    "ash": ash,
    "crystal": crystal,
    "cobbles": cobbles,
    "flagstones": flagstones,
    "brick_path": brick_path,
    "packed_path": packed_path,
}
SEEDS = {"dirt": 11, "forest_floor": 13, "gravel": 17, "meadow": 19, "sand": 23, "mud": 29, "snow": 31,
         "stone": 37, "jungle_floor": 41, "dry_grass": 43, "ash": 47, "crystal": 53, "cobbles": 59,
         "flagstones": 61, "brick_path": 67, "packed_path": 71}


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
    only = opts.get("only", "").split(",") if opts.get("only") else list(TILES)
    for name in only:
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
