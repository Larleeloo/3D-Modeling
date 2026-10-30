"""
Three rocks for Larson's Game: modelled here in Blender from numpy geometry
and drawn as 128-pixel pixel art, one still frame each, rendered from the side
like the trees and the grass (see scenery_common.py) - and stood up in the
game as one card facing the camera rather than a cross (see "facing" below).

    boulder      a big grey boulder, a crack or two,         1.3 m wide, 0.9 m tall
                 a little lichen and moss
    mossy_rock   a smaller rock with a cushion of moss       1.0 m wide, 0.7 m tall
                 over its top
    stones       four stones lying together                  1.4 m wide altogether
    standing_stone   a tall slab of blue-grey slate set     0.8 m wide, 1.5 m tall
                 upright, moss on its shoulders
    sandstone_rock   a flat-topped block of warm ochre      1.5 m wide, 0.85 m tall
                 sandstone, its layers running across it,
                 a broken-off piece beside it
    flat_rock    a low, wide slab of grey granite with      1.7 m wide, 0.42 m tall
                 moss over its top and a pebble at its foot

Two steps, like the chest's sprites, so the look can be changed without
rendering again:

    passes   (needs Blender)  build each rock and render which stone each
                              pixel shows, its depth, a texture value, its
                              shading normal and its ambient occlusion
    draw     (numpy, Pillow)  draw the sprites from the cache

    /opt/bpy52/bin/python scenery/rock_sprites.py passes CACHE_DIR
    /opt/bpy52/bin/python scenery/rock_sprites.py draw CACHE_DIR \\
        /path/to/Larsons-Game/assets/scenery [preview=scenery/previews]

The model. Each stone starts as a finely divided icosphere, made lumpy by a
few long, low waves over its surface and stretched to the stone's size; then
it is cut by a dozen planes from random directions (none from below), each
flattening the cap beyond it - so it has the broad flat faces of broken stone
that read as clean planes of colour at this size (and a block with a `top`
has its top sliced off flat, tilted a few degrees). It is sunk a fifth of its
height into the ground (the part below is flattened onto it), so its foot is
a flat line on the frame's bottom edge. Its shading normals are smooth over
the lumps but break at the edges of the faces (any two faces more than 30
degrees apart), and every vertex carries a smooth texture value (slow waves
through space, for the moss and lichen patches). A ground plane, edge-on to
the camera and so invisible, is in the scene only so the ambient occlusion
darkens each stone's foot and the gaps between the stones.

Rendering: SideCamera(world=2.4), 256 pixels (SUPER 2 over the 128-pixel
frame), reduced by the majority of each 2 x 2 block; ambient occlusion with
32 samples, 0.35 m.

Drawing, in the chest's and the characters' style:
    stone    four bands of the rock's colour (a warm grey unless it has its
             own `ramp`) from the light (normal . light, from the upper left
             like the sprites') and the ambient occlusion
    strata   on the sandstone: its layers, a darker line every few pixels
             across the stone, wavering a little (the frame is a side view, so
             a pixel's row is its height)
    pits     a scatter of tiny dark pits, each with a lit pixel on its upper
             left, so the stone has grain
    moss     on the faces turned up (the texture value raggedy-edging it):
             olive in the shade, yellow-green in the light, a dark lip of
             shadow under its edge; most on mossy_rock, a little on the
             boulder and the biggest stone
    lichen   a few small ochre crusts
    cracks   on the boulder: a jagged dark line down a face with a lit edge
             on its upper left
    lines    a 1-px dark outline round the silhouette and along the front of
             a stone that stands in front of another
Every opaque pixel is one of the game's 128 palette colours.

What it writes (Larson's Game assets/scenery/, see its README):

    boulder/sheet.png       one 128 x 128 frame
    boulder/profile.json    kind rock, frameWorldSize 2.4, radius: how far
                            round its middle the player cannot walk,
                            shadowRadius: its soft ground shadow, facing
                            "camera" (the game stands a rock up as one card
                            turned to the camera, as it does the characters:
                            a low, wide rock drawn as a cross of two cards is
                            an X seen from above)
    (and the same for mossy_rock and stones)
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scenery_common as sc  # noqa: E402

RES = 128                 # the frame
SUPER = 2                 # rendered at RES * SUPER and reduced
WORLD = 2.4               # metres across a frame (1.875 cm a pixel, the characters')
SINK = 0.2                # of a stone's height, below the ground
GROUND = 99               # the ground plane's part index (not drawn)

# ------------------------------------------------------------------ the rocks
#
# stones: (x, y, width, depth, height) in metres, y away from the camera;
# cuts: how many flat faces; lumps: how lumpy before the cuts; moss: how far
# up a face must turn to grow moss (lower: more moss; None: none)
ROCKS = {
    "boulder": dict(
        seed=5, cuts=13, lumps=0.07, moss=0.80, lichen=5, cracks=1, radius=0.6, shadow=0.95,
        stones=[(0.0, 0.0, 1.3, 1.05, 0.9)]),
    "mossy_rock": dict(
        seed=17, cuts=11, lumps=0.08, moss=0.30, lichen=2, cracks=0, radius=0.45, shadow=0.75,
        stones=[(0.0, 0.0, 1.0, 0.85, 0.7)]),
    "stones": dict(
        seed=29, cuts=9, lumps=0.09, moss=0.80, lichen=3, cracks=0, radius=0.6, shadow=0.9,
        stones=[(-0.36, 0.12, 0.66, 0.56, 0.46), (0.33, 0.06, 0.52, 0.46, 0.35),
                (0.02, -0.30, 0.38, 0.32, 0.22), (0.58, -0.22, 0.26, 0.24, 0.15)]),
    "standing_stone": dict(
        seed=41, cuts=10, lumps=0.05, moss=0.55, lichen=6, cracks=1, radius=0.4, shadow=0.7,
        ramp=["#324661", "#5f6977", "#909094", "#b8c0c5"], inner="#324661",
        stones=[(0.0, 0.0, 0.8, 0.52, 2.0)]),
    "sandstone_rock": dict(
        seed=53, cuts=8, lumps=0.05, moss=None, lichen=2, cracks=0, radius=0.6, shadow=0.95, top=0.8,
        ramp=["#884d2d", "#b98043", "#d6925a", "#e0be8f"], inner="#884d2d", strata=(0.15, "#92592a"),
        stones=[(-0.12, 0.0, 1.5, 1.1, 0.85), (0.66, -0.28, 0.5, 0.42, 0.36)]),
    "flat_rock": dict(
        seed=67, cuts=9, lumps=0.06, moss=0.45, lichen=4, cracks=0, radius=0.65, shadow=1.0, top=0.85,
        ramp=["#3e3631", "#5d5d62", "#909094", "#c2c4cd"], inner="#3e3631",
        stones=[(0.0, 0.0, 1.7, 1.3, 0.42), (-0.78, -0.42, 0.28, 0.24, 0.14)]),
}


def icosphere(level):
    """A unit icosphere: vertices (n, 3), triangles (m, 3) wound outwards."""
    t = (1 + 5 ** 0.5) / 2
    verts = [np.array(p, np.float64) / math.sqrt(1 + t * t) for p in
             [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
              (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
             (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
             (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(level):
        mids = {}

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in mids:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                mids[key] = len(verts) - 1
            return mids[key]
        new = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
    return np.array(verts), np.array(faces)


def waves(rng, p, count, wavelength, amp=1.0):
    """Smooth noise through space: a sum of plane waves in random directions."""
    out = np.zeros(len(p))
    for _ in range(count):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        lam = wavelength * rng.uniform(0.7, 1.4)
        out += np.sin(p @ d * 2 * math.pi / lam + rng.uniform(0, 2 * math.pi))
    return amp * out / math.sqrt(count)


def stone(rng, x, y, wx, wy, h, cuts, lumps, top=None):
    """One stone: vertices and triangles (welded), its foot sunk into the
    ground and flattened there - and with `top` (a fraction of its height),
    its top sliced off flat at that height, tilted a few degrees."""
    v, f = icosphere(4)
    v = v * (1 + waves(rng, v, 4, 2.2, lumps))[:, None]
    c = h / (2 * (1 - SINK))                         # the half-height before sinking
    v = v * np.array([wx / 2, wy / 2, c]) + np.array([x, y, c * (1 - 2 * SINK)])
    centre = np.array([x, y, c * (1 - 2 * SINK)])
    for _ in range(cuts):
        az = rng.uniform(0, 2 * math.pi)
        el = math.radians(rng.uniform(-8, 72))
        d = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
        q = (v - centre) @ d
        o = q.max() * rng.uniform(0.74, 0.90)
        over = q > o
        v[over] -= (q[over] - o)[:, None] * d
    if top is not None:
        tilt = math.radians(rng.uniform(-4, 4))
        d = np.array([math.sin(tilt), 0.0, math.cos(tilt)])
        q = (v - np.array([x, y, 0.0])) @ d
        o = top * v[:, 2].max()
        over = q > o
        v[over] -= (q[over] - o)[:, None] * d
    v[:, 2] = np.maximum(v[:, 2], 0.0)
    return v, f


def corner_normals(v, f, crease_deg=30.0):
    """Unwelded triangles and a shading normal for each corner: the faces
    round its vertex within `crease_deg` of its own face, area-weighted - so
    the normals are smooth over curves and break at the edges of the flat
    faces."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    area = np.linalg.norm(fn, axis=1)
    fn_u = fn / np.maximum(area, 1e-12)[:, None]
    cos_c = math.cos(math.radians(crease_deg))
    by_vertex = [[] for _ in range(len(v))]
    for i, tri in enumerate(f):
        for k in tri:
            by_vertex[k].append(i)
    out = np.zeros((len(f), 3, 3))
    for i, tri in enumerate(f):
        for j, k in enumerate(tri):
            ring = np.array(by_vertex[k])
            near = ring[fn_u[ring] @ fn_u[i] > cos_c]
            s = (fn[near]).sum(axis=0)
            out[i, j] = s / max(np.linalg.norm(s), 1e-12)
    verts = v[f].reshape(-1, 3)
    faces = np.arange(len(verts)).reshape(-1, 3)
    return verts, faces, out.reshape(-1, 3)


def build_rock(cfg):
    """All the rock's stones: unwelded vertices, triangles, per-face part
    (the stone's index), per-vertex tex and shading normal."""
    rng = np.random.default_rng(cfg["seed"])
    V, F, P, T, N = [], [], [], [], []
    off = 0
    for i, (x, y, wx, wy, h) in enumerate(cfg["stones"]):
        v, f = stone(rng, x, y, wx, wy, h, cfg["cuts"], cfg["lumps"], cfg.get("top") if i == 0 else None)
        tex = 0.5 + 0.5 * np.tanh(1.4 * waves(rng, v, 6, 0.32))
        verts, faces, nrm = corner_normals(v, f)
        V.append(verts)
        F.append(faces + off)
        P.append(np.full(len(faces), i + 1))
        T.append(tex[f].reshape(-1))
        N.append(nrm)
        off += len(verts)
    return np.concatenate(V), np.concatenate(F), np.concatenate(P), np.concatenate(T), np.concatenate(N)


# ================================================================== passes (Blender)

def passes(cache, names=None):
    import bpy
    os.makedirs(cache, exist_ok=True)
    tmp = os.path.join(cache, "_render.exr")
    for name, cfg in ROCKS.items():
        if names and name not in names:
            continue
        sc.clear_scene()
        scene = bpy.context.scene
        sc.SideCamera(scene, WORLD)
        sc.render_setup(scene, RES * SUPER)
        mats = sc.pass_materials(ao_distance=0.35)
        V, F, part, tex, nrm = build_rock(cfg)
        sc.mesh_object(name, V, F, part=part, tex=tex, snormal=nrm, smooth=True, recalc=False)
        g = 4.0
        sc.mesh_object("ground", [(-g, -g, 0), (g, -g, 0), (g, g, 0), (-g, g, 0)], [(0, 1, 2, 3)],
                       part=[GROUND], snormal=np.tile([0.0, 0.0, 1.0], 4), recalc=False)
        p = sc.render_passes(tmp, mats, ao=True, ao_samples=32)
        r = sc.reduce(p, SUPER)
        np.savez_compressed(os.path.join(cache, f"{name}.npz"), **r)
        print(f"[rocks] {name}: rendered", flush=True)


# ================================================================== draw (numpy, Pillow)

STONE = ["#3e3631", "#665d56", "#918780", "#b8a28c"]               # dark -> light, a warm grey
OUTLINE = "#171618"
INNER = "#3e3631"                                                  # where a stone stands in front of another
CRACK = "#231c18"
MOSS = ["#355316", "#7ea644"]
MOSS_LIP = "#213623"
LICHEN = ["#98774a", "#bea777", "#e0be8f"]


def interior(covered, margin):
    """Covered pixels at least `margin` pixels in from the silhouette."""
    m = covered.copy()
    for _ in range(margin):
        m = m & ~sc.silhouette(m)
    return m


def draw_rock(pal, r, cfg):
    rng = np.random.default_rng(cfg["seed"] + 1000)
    part = r["part"].astype(np.int64)
    covered = (part > 0) & (part != GROUND)
    part = np.where(covered, part, 0)
    depth = np.where(covered, r["depth"], np.inf)
    n = r["normal"]
    ao = r["ao"]
    tex = r["tex"]
    h, w = part.shape
    stone = pal.ramp(cfg.get("ramp", STONE))

    # stone: bands from the light and the occlusion
    d = n @ sc.LIGHT
    s = 0.85 * d + 0.9 * (ao - 1.0)
    band = np.digitize(s, [-0.30, 0.22, 0.50])
    rgb = stone[band]
    rgb = sc.remove_lone_pixels(rgb, covered)
    key = np.zeros(part.shape, np.int64)                  # each pixel's band, after the clean-up
    for i, col in enumerate(stone):
        key[np.all(rgb == col, axis=-1)] = i

    # strata: the sandstone's layers, a darker line across the stone every
    # `period` metres of height (a pixel's row is its height), wavering
    if cfg.get("strata"):
        period, colour = cfg["strata"]
        ys, xs = np.mgrid[0:h, 0:w]
        z = (h - 0.5 - ys) * WORLD / RES + 0.025 * np.sin(xs * 0.21 + 1.3) + 0.012 * np.sin(xs * 0.57)
        layer = (z / period) % 1.0
        line = covered & ~sc.silhouette(covered) & (layer < WORLD / RES / period * 1.05)
        rgb[line] = pal.ramp([colour])[0]
        key[line] = 0

    inner = interior(covered, 2)
    # pits: a dark pixel, on the darker bands its upper-left neighbour a step lighter
    ys, xs = np.nonzero(inner)
    for k in rng.choice(len(ys), size=len(ys) // 90, replace=False) if len(ys) else []:
        y, x = ys[k], xs[k]
        b = key[y, x]
        if b < 2 or b > 3:
            continue
        rgb[y, x] = stone[b - 1]
        if b == 2 and inner[y - 1, x - 1] and key[y - 1, x - 1] == 2:
            rgb[y - 1, x - 1] = stone[3]

    # moss on the faces turned up, the texture raggedy-edging it
    moss = np.zeros_like(covered)
    if cfg["moss"] is not None:
        up = n[..., 1] + 0.45 * (tex - 0.5)
        moss = covered & (up > cfg["moss"])
        # no lone moss pixels or one-pixel threads
        for _ in range(2):
            cnt = sum(nb.astype(int) for nb in sc.neighbours(moss, False))
            moss &= cnt >= 2
        mb = np.digitize(d, [0.35])
        # tufts in the moss: a scatter of shaded pixels in the lit part
        tuft = moss & (mb == 1) & (rng.uniform(size=moss.shape) < 0.12)
        mb = np.where(tuft, 0, mb)
        rgb[moss] = pal.ramp(MOSS)[mb[moss]]
        # a dark lip of shadow under the moss's lower edge
        above = sc.neighbours(moss, False)[0]                 # the pixel above is moss
        lip = covered & ~moss & above
        rgb[lip] = pal.ramp([MOSS_LIP])[0]

    # lichen: a few small ochre crusts on the stone
    lich = pal.ramp(LICHEN)
    free = inner & ~moss
    ys, xs = np.nonzero(free)
    for _ in range(cfg["lichen"]):
        if not len(ys):
            break
        k = rng.integers(len(ys))
        y0, x0 = ys[k], xs[k]
        cells = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (1, -1), (1, 2)]
        for dy, dx in cells[:rng.integers(3, len(cells) + 1)]:
            y, x = y0 + dy, x0 + dx
            if 0 <= y < h and 0 <= x < w and free[y, x]:
                rgb[y, x] = lich[0] if (dy == 1 or d[y, x] < 0.2) else (lich[2] if d[y, x] > 0.7 else lich[1])

    # cracks: a jagged line down a face, its upper-left lip lit
    crack, lit = pal.ramp([CRACK])[0], stone[3]
    face = interior(covered, 4) & ~moss
    ys, xs = np.nonzero(face)
    for _ in range(cfg["cracks"]):
        if not len(ys):
            break
        top = ys < np.percentile(ys, 45)
        k = rng.choice(np.nonzero(top)[0])
        y, x = ys[k], xs[k]
        length = rng.integers(14, 21)
        walks = [(y, x, rng.choice([-1, 1]), length)]
        while walks:
            y, x, drift, n_left = walks.pop()
            for step in range(n_left):
                if not face[y, x]:
                    break
                rgb[y, x] = crack
                if face[y, x - 1] and not np.all(rgb[y, x - 1] == crack):
                    rgb[y, x - 1] = lit
                if step == n_left // 3 and n_left == length:
                    walks.append((y + 1, x - drift, -drift, n_left // 2))   # a fork
                y += 1
                if rng.uniform() < 0.35:
                    x += drift
                if rng.uniform() < 0.2:
                    drift = -drift

    # lines: the silhouette, and the front edge of a stone standing before another
    front = sc.depth_edges(part, depth, 0.10) & ~sc.silhouette(covered)
    rgb[front] = pal.ramp([cfg.get("inner", INNER)])[0]
    rgb[sc.silhouette(covered)] = pal.ramp([OUTLINE])[0]
    return sc.to_rgba(rgb, covered)


def draw(cache, assets, preview=None):
    pal = sc.Palette()
    shots = {}
    for name, cfg in ROCKS.items():
        r = dict(np.load(os.path.join(cache, f"{name}.npz")))
        fr = draw_rock(pal, r, cfg)
        folder = os.path.join(assets, name)
        sc.write_sheet(fr[None], os.path.join(folder, "sheet.png"), pal)
        sc.write_profile(folder, kind="rock", frameWidth=RES, frameHeight=RES, frames=1, fps=1,
                         frameWorldSize=WORLD, radius=cfg["radius"], shadowRadius=cfg["shadow"],
                         facing="camera")
        cov = fr[..., 3] > 0
        cols = np.nonzero(cov.any(axis=0))[0]
        rows = np.nonzero(cov.any(axis=1))[0]
        print(f"[rocks] wrote {folder}: {cols[-1] - cols[0] + 1} x {rows[-1] - rows[0] + 1} px "
              f"({(cols[-1] - cols[0] + 1) * WORLD / RES:.2f} m wide)", flush=True)
        shots[name] = fr
    if preview:
        os.makedirs(preview, exist_ok=True)
        # side by side, the empty sky above them cropped off (the standing
        # stone is the tallest, at 1.5 m: 80 of the frame's 128 pixels)
        frames = [shots[nm][RES // 3:] for nm in ROCKS]
        sc.preview_strip(np.array(frames), os.path.join(preview, "rocks.png"), scale=2,
                         background=(59, 164, 64))


# ================================================================== command line

def main(argv):
    if not argv or argv[0] not in ("passes", "draw"):
        print(__doc__)
        return 2
    opts = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    args = [a for a in argv[1:] if "=" not in a]
    if argv[0] == "passes":
        names = opts.get("only")
        passes(args[0], names.split(",") if names else None)
    else:
        draw(args[0], args[1], opts.get("preview"))
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(argv))
