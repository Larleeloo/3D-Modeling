"""
Three grass tufts for Larson's Game, blowing in the breeze: modelled here in
Blender from numpy geometry and drawn as 32-pixel pixel art, the frames of
a looping animation, stood up in the game as a cross of two cards like a
Minecraft fern (see scenery_common.py).

    grass_tuft_a   a short, dense, wide tuft          about 12 px (0.23 m) tall
    grass_tuft_b   a tall, wispy one, a few long      about 23 px (0.43 m) tall
                   blades arching over
    grass_tuft_c   a medium tuft with three seed      about 19 px (0.36 m) tall
                   heads nodding on their stalks

Two steps, like the chest's sprites, so the look can be changed without
rendering again:

    passes   (needs Blender)  build each tuft and render every frame of its
                              wind loop: which part each pixel shows, how far
                              along its blade it is, its depth and its
                              shading normal, into a cache
    draw     (numpy, Pillow)  draw the sheets from the cache: greens from
                              dark at the base to light tips, cel-shaded from
                              the upper left, a dark green outline

    /opt/bpy52/bin/python scenery/grass_tuft_sprites.py passes CACHE_DIR
    /opt/bpy52/bin/python scenery/grass_tuft_sprites.py draw CACHE_DIR \\
        /path/to/Larsons-Game/assets/scenery [preview=scenery/previews]

The model. Every blade is a thin strip of a few segments, wide at its foot
and coming to a point, curving outwards as it rises (its lean from the
vertical grows along it); the blades fan out of a small base, their feet a
few centimetres apart, each turned so its flat faces the camera (twisted a
little). Every blade is one of three tones (its pass index: darker, middle,
yellower) and carries how far along it each vertex is (the "tex"
attribute, 0 at the foot, 1 at the tip). The shading normal is mostly the
tuft's own round one - the tuft lit as one soft volume - with a little of
each blade's lean, so blades leaning into the light are lighter. Tuft c's
seed heads are small spindles on the ends of thin stalks (their own pass
index).

The wind. Each vertex moves along x by the breeze at its blade's foot times
(height / tuft height) ^ 1.5 - nothing at the ground, the most at the tips -
and drops a little so the blade keeps its length. The breeze is a gust
running through the tuft from left to right (each blade's phase follows its
foot's x, plus a small offset of its own), a second harmonic and a quicker
flutter, all whole multiples of the loop's frequency: 24 frames at 12 fps,
two seconds, looping without a jump. The tallest tips move about 2-3 px.

Rendering: SideCamera(world=0.6), 128 pixels (SUPER 4 over the 32-pixel
frame), one sample, reduced by the majority of each 4 x 4 block with a low
cover (0.3) so a blade one pixel wide survives.

Drawing: the tone of each pixel from its height along its blade (dark at
the foot, as if in the tuft's own shade), its light (normal . light) and
its blade's tone, in four bands of greens from the palette; the seed heads
in straw; a 1-px dark green outline round the outside of the silhouette so
the tuft stands out on the grass; lone specks cleaned up. Every opaque
pixel is one of the game's 128 palette colours.

What it writes (Larson's Game assets/scenery/, see its README):

    grass_tuft_a/sheet.png       24 frames of 32 x 32, 6 x 4 grid
    grass_tuft_a/profile.json    kind tuft, 12 fps, frameWorldSize 0.6, radius 0, shadowRadius 0
    (and the same for grass_tuft_b, grass_tuft_c)
"""

import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scenery_common as sc  # noqa: E402

RES = 32                  # the frame
SUPER = 4                 # rendered at RES * SUPER and reduced
WORLD = 0.6               # metres across a frame (1.875 cm a pixel)
FRAMES = 24
FPS = 12
COVER = 0.3               # a pixel is covered when 30 % of its block is
PX = WORLD / RES          # metres a pixel

# pass indices
TONES = (1, 2, 3)         # blades: darker, middle, yellower
STALK = 4
SEED = 5

# ------------------------------------------------------------------ the tufts
#
# blades: groups of (count, length range m, lean at the foot deg, extra lean
# at the tip deg, width at the foot m); spread: how far the feet are from
# the middle; gust: the breeze's swing at the tallest tip (m), mean: its
# steady push.
TUFTS = {
    "grass_tuft_a": dict(
        seed=11, spread=0.06, height=0.24, gust=0.026, mean=0.006, flutter=0.006,
        blades=[(16, (0.15, 0.24), (2, 14), (8, 24), (0.016, 0.021)),
                (14, (0.16, 0.25), (18, 36), (14, 36), (0.015, 0.020))],
        stalks=[]),
    "grass_tuft_b": dict(
        seed=23, spread=0.035, height=0.44, gust=0.048, mean=0.010, flutter=0.008,
        blades=[(6, (0.46, 0.56), (4, 14), (50, 90), (0.013, 0.015)),
                (10, (0.16, 0.32), (4, 26), (10, 36), (0.014, 0.018))],
        stalks=[]),
    "grass_tuft_c": dict(
        seed=7, spread=0.045, height=0.36, gust=0.036, mean=0.008, flutter=0.007,
        blades=[(20, (0.15, 0.29), (4, 28), (10, 40), (0.014, 0.019))],
        stalks=[(0.33, -14), (0.37, 4), (0.30, 18)]),      # (length, lean deg in x)
}


def blade_curve(L, th0, th1, phi, n_seg, foot):
    """A blade's centre line: n_seg + 1 points from its foot, its lean from
    the vertical going from th0 to th1 (radians) along it, leaning towards
    azimuth phi."""
    s = np.linspace(0.0, 1.0, n_seg + 1)
    th = th0 + (th1 - th0) * s ** 1.6
    dh = np.array([math.cos(phi), math.sin(phi), 0.0])
    step = L / n_seg
    pts = [np.array(foot, np.float64)]
    for i in range(n_seg):
        t = 0.5 * (th[i] + th[i + 1])
        pts.append(pts[-1] + step * (math.sin(t) * dh + math.cos(t) * np.array([0, 0, 1.0])))
    return np.array(pts), s


def ribbon(pts, widths, twist):
    """A strip along the centre line `pts`, each row `widths` wide, its flat
    turned to face the camera (looking along +y), twisted by `twist` rad."""
    tang = np.gradient(pts, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    wv = np.stack([-tang[:, 2], np.zeros(len(pts)), tang[:, 0]], axis=1)
    wv /= np.maximum(np.linalg.norm(wv, axis=1, keepdims=True), 1e-9)
    # twist about the tangent (Rodrigues)
    c, s_ = math.cos(twist), math.sin(twist)
    wv = wv * c + np.cross(tang, wv) * s_ + tang * (tang * wv).sum(1, keepdims=True) * (1 - c)
    left = pts - wv * widths[:, None] / 2
    right = pts + wv * widths[:, None] / 2
    verts = np.empty((2 * len(pts), 3))
    verts[0::2] = left
    verts[1::2] = right
    faces = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(pts) - 1)]
    return verts, np.array(faces), tang


def spindle(c, axis, length, radius, n_around=6, n_along=5):
    """A small spindle (a seed head) from c along axis: quads only (its two
    ends are rings of coincident vertices)."""
    axis = axis / np.linalg.norm(axis)
    a = np.cross(axis, [0.0, 1.0, 0.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(axis, [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    verts, nrm = [], []
    for j in range(n_along + 1):
        v = j / n_along
        r = radius * math.sin(math.pi * v) ** 0.8
        for i in range(n_around):
            ang = 2 * math.pi * i / n_around
            d = math.cos(ang) * a + math.sin(ang) * b
            verts.append(c + axis * length * v + d * r)
            nrm.append(d * 0.9 + axis * (0.5 - v) * 0.6)
    faces = []
    for j in range(n_along):
        for i in range(n_around):
            i2 = (i + 1) % n_around
            faces.append((j * n_around + i, j * n_around + i2, (j + 1) * n_around + i2, (j + 1) * n_around + i))
    nrm = np.array(nrm)
    return np.array(verts), np.array(faces), nrm / np.linalg.norm(nrm, axis=1, keepdims=True)


def build_tuft(cfg):
    """The tuft at rest: vertices, quads, per-face part, per-vertex tex
    (how far along its blade), shading normal, and each vertex's wind phase
    (its blade's foot x and own offset)."""
    rng = np.random.default_rng(cfg["seed"])
    V, F, part, tex, nrm, phase = [], [], [], [], [], []
    H = cfg["height"]
    centre = np.array([0.0, 0.0, H * 0.3])
    scale = np.array([max(H * 0.9, 0.2), max(H * 0.9, 0.2) * 0.8, H * 0.75])

    def add(v, f, p, t, n, ph):
        off = sum(len(x) for x in V)
        V.append(v)
        F.append(f + off)
        part.append(p)
        tex.append(t)
        # the tuft's own round normal, a little of the blade's
        cn = (v - centre) / scale
        cn /= np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-9)
        m = cn * 0.72 + n * 0.45
        nrm.append(m / np.linalg.norm(m, axis=1, keepdims=True))
        phase.append(ph)

    k = 0
    for count, (l0, l1), (a0, a1), (e0, e1), (w0, w1) in cfg["blades"]:
        start = rng.uniform(0, 2 * math.pi)
        for i in range(count):
            # spread evenly round the tuft (stratified), feet out along x
            # more than y, each leaning outwards, away from the middle -
            # turned towards the sides, the way the camera sees the most
            ang = start + 2 * math.pi * (i + rng.uniform(0.15, 0.85)) / count
            r = cfg["spread"] * math.sqrt(rng.uniform(0.05, 1.0))
            foot = np.array([r * math.cos(ang), r * math.sin(ang) * 0.6, -0.01])
            a = ang + rng.normal(0, 0.25)
            phi = math.atan2(0.5 * math.sin(a), math.cos(a))
            L = rng.uniform(l0, l1)
            th0 = math.radians(rng.uniform(a0, a1))
            th1 = th0 + math.radians(rng.uniform(e0, e1))
            n_seg = 6 if L > 0.3 else 4
            pts, s = blade_curve(L, th0, th1, phi, n_seg, foot)
            widths = rng.uniform(w0, w1) * (1 - s) ** 0.7 + 0.002
            verts, faces, tang = ribbon(pts, widths, rng.normal(0, 0.35))
            out = np.array([math.cos(phi), math.sin(phi), 0.0])
            bn = np.repeat(out[None] * 0.8 + np.array([0, -0.6, 0.5]), len(verts), axis=0)
            bn /= np.linalg.norm(bn, axis=1, keepdims=True)
            tone = TONES[int(rng.integers(0, 3))]
            ph = np.repeat([[foot[0], rng.uniform(-0.45, 0.45), rng.uniform(0, 2 * math.pi)]], len(verts), 0)
            add(verts, faces, np.full(len(faces), tone), np.repeat(s, 2), bn, ph)
            k += 1
    for L, lean in cfg["stalks"]:
        foot = np.array([rng.uniform(-0.6, 0.6) * cfg["spread"], rng.uniform(-0.02, 0.02), -0.01])
        phi = 0.0 if lean >= 0 else math.pi
        th0 = math.radians(abs(lean) * 0.4)
        th1 = math.radians(abs(lean) * 1.6 + 6)
        pts, s = blade_curve(L, th0, th1, phi, 6, foot)
        widths = np.full(len(pts), 0.012)
        verts, faces, tang = ribbon(pts, widths, 0.0)
        bn = np.repeat(np.array([[0.0, -0.8, 0.6]]), len(verts), axis=0)
        ph = [foot[0], rng.uniform(-0.3, 0.3), rng.uniform(0, 2 * math.pi)]
        add(verts, faces, np.full(len(faces), STALK), np.repeat(s, 2), bn, np.repeat([ph], len(verts), 0))
        # the seed head: a spindle nodding off the stalk's top
        axis = tang[-1] * 0.6 + np.array([math.cos(phi), 0, 0]) * 0.5 + np.array([0, 0, 0.25])
        hv, hf, hn = spindle(pts[-1] - tang[-1] * 0.01, axis, 0.07, 0.016)
        add(hv, hf, np.full(len(hf), SEED), np.full(len(hv), 1.0), hn, np.repeat([ph], len(hv), 0))
    return (np.concatenate(V), np.concatenate(F), np.concatenate(part), np.concatenate(tex),
            np.concatenate(nrm), np.concatenate(phase))


def wind(verts, phase, cfg, f):
    """The tuft's vertices at frame f of the loop: pushed along x by the
    gust at their blade's foot, growing as (height / H) ^ 1.5."""
    t = 2 * math.pi * f / FRAMES
    x0, off, fl = phase[:, 0], phase[:, 1], phase[:, 2]
    k = 2 * math.pi / 0.5                     # the gust's wavelength: half a metre
    g = (0.68 * np.sin(t - k * x0 + off) + 0.32 * np.sin(2 * t - 2 * k * x0 + 1.3 * off + 0.7))
    w = cfg["mean"] + cfg["gust"] * g + cfg["flutter"] * np.sin(3 * t + fl)
    z = np.maximum(verts[:, 2], 0.0)
    b = (z / cfg["height"]) ** 1.5
    dx = w * b
    out = verts.copy()
    out[:, 0] += dx
    out[:, 2] -= dx ** 2 / (2 * np.maximum(z, 0.04))
    return out


# ================================================================== passes (Blender)

def passes(cache, names=None):
    import bpy
    os.makedirs(cache, exist_ok=True)
    tmp = os.path.join(cache, "_render.exr")
    for name, cfg in TUFTS.items():
        if names and name not in names:
            continue
        sc.clear_scene()
        scene = bpy.context.scene
        sc.SideCamera(scene, WORLD)
        sc.render_setup(scene, RES * SUPER)
        mats = sc.pass_materials()
        V, F, part, tex, nrm, phase = build_tuft(cfg)
        ob = sc.mesh_object(name, V, F, part=part, tex=tex, snormal=nrm, smooth=True, recalc=False)
        out = {k: [] for k in ("part", "depth", "tex", "normal")}
        for f in range(FRAMES):
            sc.set_positions(ob, wind(V, phase, cfg, f))
            p = sc.render_passes(tmp, mats, ao=False)
            r = sc.reduce(p, SUPER, cover=COVER)
            for k in out:
                out[k].append(r[k])
            print(f"[tufts] {name} frame {f + 1}/{FRAMES}", flush=True)
        np.savez_compressed(os.path.join(cache, f"{name}.npz"), **{k: np.array(v) for k, v in out.items()})


# ================================================================== draw (numpy, Pillow)

# dark -> light: the blades' greens - teal in the shade, lime in the light
GREENS = ["#01412b", "#017647", "#0d9e44", "#24c835", "#7ee728"]
TONE_SHIFT = {1: -0.07, 2: 0.0, 3: 0.07}                     # each blade a little darker or lighter
STALKS = ["#355316", "#7ea644"]
STRAW = ["#64412b", "#98774a", "#bea777", "#e0be8f"]          # seed heads
OUTLINE = "#213623"


def draw_frame(pal, r, f, outline=True):
    part = r["part"][f].astype(np.int64)
    s = r["tex"][f]
    n = r["normal"][f]
    covered = part > 0
    h, w = part.shape
    d = n @ sc.LIGHT
    rows = np.arange(h)[:, None].repeat(w, 1)
    height = (h - rows) / h                   # 0 at the ground
    # a blade's place along itself, its light and how high it stands
    v = 0.55 * s + 0.35 * np.clip(d + 0.1, 0, 1) + 0.25 * height
    for tone, dv in TONE_SHIFT.items():
        v = np.where(part == tone, v + dv, v)
    band = np.digitize(v, [0.26, 0.44, 0.64, 0.86])
    greens = pal.ramp(GREENS)
    rgb = greens[band]
    m = part == STALK
    rgb[m] = pal.ramp(STALKS)[(d[m] > 0.3).astype(int)]
    m = part == SEED
    sb = np.digitize(d, [0.0, 0.35, 0.7])
    rgb[m] = pal.ramp(STRAW)[sb[m]]
    rgb = sc.remove_lone_pixels(rgb, covered & (part <= 3))
    out_cov = covered.copy()
    if outline:
        ring = np.zeros_like(covered)
        for nb in sc.neighbours(covered, False):
            ring |= nb & ~covered
        rgb[ring] = pal.ramp([OUTLINE])[0]
        out_cov = covered | ring
    return sc.to_rgba(rgb, out_cov)


def draw(cache, assets, preview=None, outline=True):
    pal = sc.Palette()
    shots = {}
    for name in TUFTS:
        r = dict(np.load(os.path.join(cache, f"{name}.npz")))
        frames = np.array([draw_frame(pal, r, f, outline) for f in range(FRAMES)])
        folder = os.path.join(assets, name)
        sc.write_sheet(frames, os.path.join(folder, "sheet.png"), pal)
        sc.write_profile(folder, kind="tuft", frameWidth=RES, frameHeight=RES, frames=FRAMES, fps=FPS,
                         frameWorldSize=WORLD, radius=0.0, shadowRadius=0.0)
        shots[name] = frames
        print(f"[tufts] wrote {folder}", flush=True)
    if preview:
        os.makedirs(preview, exist_ok=True)
        previews(shots, preview)


def previews(shots, folder):
    """grass_tufts.gif (the three side by side, animated, 4x) and
    grass_tufts_frames.png (every other frame of each, on two greens)."""
    names = list(TUFTS)
    row = np.concatenate([shots[nm] for nm in names], axis=2)          # (F, 32, 96, 4)
    sc.write_gif(row, os.path.join(folder, "grass_tufts.gif"), FPS, scale=4, background=(59, 164, 64))
    strips = []
    from PIL import Image
    for bg in ((59, 164, 64), (53, 83, 22)):
        for nm in names:
            tiles = []
            for fr in shots[nm][::2]:
                base = np.zeros(fr.shape[:2] + (4,)) + (list(bg) + [255])
                tiles.append(sc.over(base, fr.astype(np.float64))[..., :3])
            strips.append(np.concatenate(tiles, axis=1))
    img = np.concatenate(strips, axis=0).astype(np.uint8)
    Image.fromarray(img).resize((img.shape[1] * 3, img.shape[0] * 3), Image.NEAREST) \
        .save(os.path.join(folder, "grass_tufts_frames.png"))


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
        draw(args[0], args[1], opts.get("preview"), opts.get("outline", "1") != "0")
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(argv))
