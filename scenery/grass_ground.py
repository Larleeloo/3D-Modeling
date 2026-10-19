"""
The ground of Larson's Game: a 512 x 512 pixel-art grass texture that repeats
without a seam, drawn here with numpy in the game's 128-colour palette.

    python scenery/grass_ground.py /path/to/Larsons-Game/assets/scenery [seed=7] [preview=scenery/previews]

What it writes (Larson's Game assets/scenery/, see its README):

    ground/grass.png        512 x 512, opaque palette PNG, tiles seamlessly
    ground/profile.json     {"tileWorldSize": 9.6}: one tile covers 9.6 m, so
                            a texel is 1.875 cm - the same size as a pixel of
                            the characters' 128-pixel sprites

The game lays it over the whole floor, seen from 45 degrees and from the side
as the camera orbits - so nothing in it leans one way: it is grass seen from
above, a lawn of little clumps, every blade pointing its own way.

How it is drawn (everything wraps round the edges, so the tile has no seam):

    patches   smooth wrap-around noise fields (white noise blurred in Fourier
              space, so they are periodic) split the lawn into three greens of
              about the same lightness: most of it yellow-green, with lusher,
              darker patches and drier, yellower ones up to a metre across,
              their edges ragged, so a big field is not flat
    clumps    some seven thousand little clumps seen from above - a V, a fan
              or a tick of one-pixel blades - each a step darker than the
              patch it sits in, about half of them with a lit blade on the
              side towards the light (upper left, like the sprites'), so the
              grass has texture without turning to static when the camera
              pulls back
    clean-up  lone grass pixels taken into their neighbours, so it is clusters
              of colour, never noise
    details   very sparse, so the repeat is not obvious over a field: little
              white, yellow and lilac flowers, clover, and a few pebbles with
              a speck of earth

Every pixel is one of the palette's colours (scenery_common.Palette).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scenery_common as common                                     # noqa: E402

N = 512                    # the tile, pixels
TILE_WORLD = 9.6           # metres it covers
CLUMPS = 7000

# the grass (palette colours). Most of the lawn is one yellow-green, with
# lusher, darker patches and drier, yellower ones close to it in lightness;
# each clump is drawn darker than the patch it sits in and its lit blade
# lighter, so the marks stay soft and the texture never turns to static
SHADOW = "#017647"         # clumps in the lush patches
BLADE = "#118952"          # clumps in the lawn
LUSH = "#0d9e44"           # the lush patches, and the clumps in the dry ones
GRASS = "#3ba440"          # most of the lawn, and the lit blades in the lush patches
DRY = "#7ea644"            # the dry patches, and the lit blades in the lawn
TIP = "#8edb7a"            # the lit blades in the dry patches
GAP = "#213623"            # the darkest specks, under the flowers and pebbles

FLOWERS = [("#ffffff", "#f9c36d"), ("#f1f1f8", "#fcdd9e"), ("#d1b2f5", "#fcdd9e"), ("#f9c36d", "#fcdd9e")]
CLOVER = ("#7ea644", "#8edb7a", "#017647")
PEBBLE = ("#b8c0c5", "#918780", "#665d56", "#3e3631")
EARTH = "#64412b"


def periodic_noise(rng, n, scale):
    """Smooth noise that wraps round both edges: white noise low-passed in
    Fourier space (a Gaussian `scale` pixels across), normalised to -1..1."""
    w = rng.normal(size=(n, n))
    f = np.fft.fftfreq(n)
    fx, fy = np.meshgrid(f, f)
    g = np.exp(-(fx ** 2 + fy ** 2) * (np.pi * scale) ** 2 / 2)
    out = np.real(np.fft.ifft2(np.fft.fft2(w) * g))
    out -= out.mean()
    return out / np.abs(out).max()


def paint(canvas, x, y, colour):
    """One pixel, wrapping round the edges."""
    canvas[int(y) % N, int(x) % N] = colour


def grass(rng, pal):
    c = {h: pal.ramp([h])[0] for h in (SHADOW, BLADE, LUSH, GRASS, DRY, TIP)}
    # the patches: lusher (+) or drier (-), with ragged edges
    shade = 0.6 * periodic_noise(rng, N, 26) + 0.4 * periodic_noise(rng, N, 9)
    shade = shade + 0.22 * periodic_noise(rng, N, 2.0)
    tone = np.where(shade > 0.25, 0, np.where(shade < -0.32, 2, 1))      # 0 lush, 1 lawn, 2 dry
    base = np.array([c[LUSH], c[GRASS], c[DRY]])
    canvas = base[tone].astype(np.float64)
    marks = [(c[SHADOW], c[GRASS]), (c[BLADE], c[DRY]), (c[LUSH], c[TIP])]    # per tone: clump, lit blade
    # little clumps seen from above: a V or a fan of short blades, the lit blade
    # on the side towards the light (upper left)
    shapes = [
        [(-1, -1), (0, 0), (1, -1)],                            # v
        [(-1, -1), (0, 0), (1, -1), (0, -1)],                   # v with a middle blade
        [(-2, -2), (-1, -1), (0, 0), (1, -1), (2, -2)],         # a wide v
        [(-1, -2), (-1, -1), (0, 0), (1, -1), (1, -2)],         # a narrow fan
        [(-1, 0), (0, 0), (1, -1), (2, -2)],                    # a long tick
    ]
    for _ in range(CLUMPS):
        cx, cy = rng.integers(N), rng.integers(N)
        sh = shapes[rng.integers(len(shapes))]
        flip = rng.integers(2)
        pts = [(-dx if flip else dx, dy) for dx, dy in sh]
        t = tone[cy, cx]
        dark, lit = marks[t]
        for dx, dy in pts:
            paint(canvas, cx + dx, cy + dy, dark)
        if rng.uniform() < 0.55:
            lx, ly = min(pts, key=lambda q: q[0] + q[1])
            paint(canvas, cx + lx - 1, cy + ly, lit)
            paint(canvas, cx + lx - 1, cy + ly - 1, lit)
    return canvas


def details(rng, pal, canvas):
    """The sparse things in the grass, kept apart from each other."""
    placed = []

    def free(x, y, r):
        for (px, py) in placed:
            dx = min(abs(x - px), N - abs(x - px))
            dy = min(abs(y - py), N - abs(y - py))
            if dx * dx + dy * dy < r * r:
                return False
        return True

    def spot(r):
        for _ in range(200):
            x, y = rng.integers(N), rng.integers(N)
            if free(x, y, r):
                placed.append((x, y))
                return x, y
        return None

    shade = pal.ramp([SHADOW])[0]
    # flowers: four petals round a centre, a shadow under them
    for k in range(22):
        p = spot(34)
        if p is None:
            continue
        x, y = p
        petal, centre = (pal.ramp([h])[0] for h in FLOWERS[k % len(FLOWERS)])
        if k % len(FLOWERS) == 3:                      # a buttercup: a small round blob
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                paint(canvas, x + dx, y + dy, petal)
            paint(canvas, x, y, centre)
            paint(canvas, x + 2, y + 1, shade)
            paint(canvas, x + 1, y + 2, shade)
            continue
        for dx, dy in ((0, -1), (-1, 0), (1, 0), (0, 1)):
            paint(canvas, x + dx, y + dy, petal)
        paint(canvas, x, y, centre)
        paint(canvas, x + 1, y + 1, shade)
        paint(canvas, x + 2, y, shade)
        paint(canvas, x, y + 2, shade)
    # clover: three round leaflets
    leaf, light, line = (pal.ramp([h])[0] for h in CLOVER)
    for _ in range(9):
        p = spot(30)
        if p is None:
            continue
        x, y = p
        for ox, oy in ((0, -2), (-2, 1), (2, 1)):
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                paint(canvas, x + ox + dx, y + oy + dy, leaf)
            paint(canvas, x + ox, y + oy, light)
            paint(canvas, x + ox + 1, y + oy + 2, line)
            paint(canvas, x + ox + 2, y + oy + 1, line)
    # pebbles, a speck of earth beside some
    hi, mid, dark, deep = (pal.ramp([h])[0] for h in PEBBLE)
    earth = pal.ramp([EARTH])[0]
    for k in range(8):
        p = spot(40)
        if p is None:
            continue
        x, y = p
        w, h = (3, 2) if k % 2 else (2, 2)
        for dx in range(w):
            for dy in range(h):
                paint(canvas, x + dx, y + dy, mid)
        paint(canvas, x, y, hi)
        paint(canvas, x + w - 1, y + h - 1, dark)
        for dx in range(w):
            paint(canvas, x + dx + 1, y + h, deep)
        if k % 3 == 0:
            paint(canvas, x - 2, y + 1, earth)
            paint(canvas, x - 1, y + 2, earth)
    return canvas


def clean(canvas):
    """Lone pixels (no neighbour of their colour) take their neighbours'
    commonest colour - on the torus, so the edges stay seamless."""
    out = canvas.copy()
    key = (canvas[..., 0].astype(np.int64) << 16) | (canvas[..., 1].astype(np.int64) << 8) \
        | canvas[..., 2].astype(np.int64)
    nbs = [np.roll(key, s, axis=a) for a, s in ((0, 1), (0, -1), (1, 1), (1, -1))]
    lone = np.all([nb != key for nb in nbs], axis=0)
    # flowers, clover and pebbles are small on purpose: only grass colours are cleaned
    ys, xs = np.nonzero(lone)
    for y, x in zip(ys, xs):
        vals = [int(nb[y, x]) for nb in nbs]
        best = max(set(vals), key=vals.count)
        if vals.count(best) >= 2:
            out[y, x] = ((best >> 16) & 255, (best >> 8) & 255, best & 255)
    return out


def make(seed=7):
    pal = common.Palette()
    rng = np.random.default_rng(seed)
    canvas = grass(rng, pal)
    canvas = clean(canvas)
    canvas = details(rng, pal, canvas)
    rgb = pal.snap(canvas)
    common.Palette.check(pal, np.dstack([rgb, np.full((N, N), 255, np.uint8)]))
    return rgb


def write(rgb, path):
    """An opaque palette PNG."""
    from PIL import Image
    cols, inv = np.unique(rgb.reshape(-1, 3), axis=0, return_inverse=True)
    im = Image.fromarray(inv.reshape(N, N).astype(np.uint8), mode="P")
    im.putpalette(cols.reshape(-1).tolist())
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    im.save(path, optimize=True)


def perspective(rgb, pitch_deg=45.0, width=640, height=400, eye_h=6.5, supersample=3):
    """The tiled texture as a floor seen from an orbit camera like the
    game's, with a 1.7 m pole for scale: for judging how it reads."""
    fov = np.radians(45.0)
    pitch = np.radians(pitch_deg)
    ss = supersample
    ys, xs = np.mgrid[0:height * ss, 0:width * ss] + 0.5
    nx = (xs / (width * ss)) * 2 - 1
    ny = 1 - (ys / (height * ss)) * 2
    th = np.tan(fov / 2)
    aspect = width / height
    fwd = np.array([0.0, -np.sin(pitch), np.cos(pitch)])
    up = np.array([0.0, np.cos(pitch), np.sin(pitch)])
    right = np.array([1.0, 0.0, 0.0])
    d = fwd + nx[..., None] * th * aspect * right + ny[..., None] * th * up
    eye = np.array([0.0, eye_h * np.sin(pitch) + 0.9, -eye_h * np.cos(pitch)])
    t = np.where(d[..., 1] < -1e-6, -eye[1] / np.minimum(d[..., 1], -1e-6), np.inf)
    px = eye[0] + d[..., 0] * t
    pz = eye[2] + d[..., 2] * t
    u = np.floor(px / TILE_WORLD * N).astype(np.int64) % N
    v = np.floor(pz / TILE_WORLD * N).astype(np.int64) % N
    col = rgb[v, u].astype(np.float64)
    sky = np.array([189, 201, 219], np.float64)
    fog = 1 - np.exp(-(np.where(np.isfinite(t), t, 1e9) / 70.0) ** 2)
    col = col * (1 - fog[..., None]) + sky * fog[..., None]
    # the pole: 1.7 m tall at the origin, drawn by projecting its corners
    img = col.reshape(height, ss, width, ss, 3).mean(axis=(1, 3))

    def project(P):
        q = P - eye
        z = q @ fwd
        return ((q @ right) / (z * th * aspect) + 1) / 2 * width, (1 - (q @ up) / (z * th)) / 2 * height
    x0, y0 = project(np.array([0.0, 0.0, 0.0]))
    x1, y1 = project(np.array([0.0, 1.7, 0.0]))
    xa, xb = int(x0) - 2, int(x0) + 2
    img[int(min(y0, y1)):int(max(y0, y1)), max(xa, 0):xb] = (200, 60, 50)
    return img.astype(np.uint8)


def previews(rgb, folder):
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    tiled = np.tile(rgb, (3, 3, 1))
    Image.fromarray(tiled).resize((768, 768), Image.BOX).save(os.path.join(folder, "grass_ground_tiled.png"),
                                                               optimize=True)
    crop = rgb[:128, :128]
    Image.fromarray(crop).resize((512, 512), Image.NEAREST).save(os.path.join(folder, "grass_ground_closeup.png"))
    Image.fromarray(perspective(rgb)).save(os.path.join(folder, "grass_ground_45.png"))


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    args = [a for a in argv if "=" not in a]
    rgb = make(int(opts.get("seed", 7)))
    folder = os.path.join(args[0], "ground")
    write(rgb, os.path.join(folder, "grass.png"))
    import json
    with open(os.path.join(folder, "profile.json"), "w") as fh:
        json.dump({"tileWorldSize": TILE_WORLD}, fh, indent=1)
        fh.write("\n")
    if "preview" in opts:
        previews(rgb, opts["preview"])
    print(f"[ground] wrote {folder}: {len(np.unique(rgb.reshape(-1, 3), axis=0))} colours")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
