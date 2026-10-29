"""
The flying strike dummy for Larson's Game: the training dummy's straw-stuffed
burlap body and head - the target painted on its chest - with no stake, flying
on a pair of burlap wings stretched over willow spars, a tail of straw under
it. Modelled here in Blender and drawn as 128-pixel pixel art from the game's
24 views (8 directions x 3 heights), in the game's 128-colour palette, by the
ground dummy's machinery (items/attack_dummy/attack_dummy_sprites.py: its
passes, its cel shading and line art, its sheets).

    blender -b --factory-startup --python flying_dummy_sprites.py -- passes /tmp/flier_cache
    python flying_dummy_sprites.py draw /tmp/flier_cache \\
        /path/to/Larsons-Game/assets/sprites/objects/flying_dummy [preview=flier_views.png]

(`views=side_s,middle_se` limits either step to some views, `threads=N` the
renderer's threads.)

What it writes (Larsons-Game assets/sprites/README.md, "Objects"):

    flying_dummy/profile.json                         2.4 m frame, aimed 0.5 m up, 24 fps
    flying_dummy/dummy/fly_<elev>_<dir>.png           16 frames, loops: flapping, bobbing
    flying_dummy/dummy/swoop_<elev>_<dir>.png          8 frames, loops: diving, the wings
                                                      swept back, fluttering
    flying_dummy/dummy/hit_<side>_<elev>_<dir>.png    12 frames, once: knocked away from
                                                      the blow, the wings flung up, and
                                                      flapping again
    flying_dummy/dummy/fall_<side>_<elev>_<dir>.png   12 frames, once: tumbling over away
                                                      from the blow, the wings folding -
                                                      held as it drops (the game drops it)
    flying_dummy/dummy/down_<side>_<elev>_<dir>.png    1 frame: lying on the ground
    flying_dummy/dummy/rise_<side>_<elev>_<dir>.png   18 frames, once: righting itself and
                                                      beating back up into the air

The side is the side struck, in its own terms (its face and the painted
target are the front, its left wing its left). The game moves it: these play
in place, its lowest point (the straw tail's tip) on the frame's ground line
in flight, the body lying across it when down.
"""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "attack_dummy"))
import attack_dummy_sprites as AD          # noqa: E402

RES = AD.RES
FRAME_WORLD = 2.4
PIVOT_Z = 0.5             # the camera aims this far above its lowest point
FPS = 24
TIP = 0.20                # the height of the point it tips over about (lying, the body is about this high)
HINGE = 0.62              # the wings' hinges, this high on its back

ELEVATIONS = AD.ELEVATIONS
DIRECTIONS = AD.DIRECTIONS
SIDES = AD.SIDES
OPPOSITE = AD.OPPOSITE

# ------------------------------------------------------------------ animation
# A pose: the body tipped `tilt` degrees away from `side` (about the point
# TIP up, as the ground dummy's stake tips), pitched nose-down by `pitch`
# (a dive), its wings flapped `flap` degrees up about their hinges (down:
# negative) and swept back `sweep`. Kept to coarse steps so the cache holds a
# couple of hundred poses, not thousands.
FLY = 16
SWOOP = 8
HIT_TILT = [10, 20, 24, 20, 12, 4, -4, -6, -4, -2, 0, 0]
HIT_FLAP = [40, 50, 50, 44, 34, 20, 0, -20, -28, -10, 14, 30]
FALL_TILT = [8, 18, 30, 44, 58, 70, 80, 86, 90, 90, 90, 90]
FALL_FLAP = [40, 30, 14, 0, -14, -26, -36, -44, -50, -54, -56, -56]
DOWN_TILT, DOWN_FLAP = 90, -56
RISE_TILT = [90, 88, 82, 72, 58, 42, 28, 16, 6, 0, -4, -6, -4, -2, 0, 0, 0, 0]
RISE_FLAP = [-56, -40, -10, 30, 45, 10, -30, -38, 0, 36, 44, 10, -28, -34, 0, 30, 34, 20]


def q(v, step):
    return int(step * math.floor(v / step + 0.5))


def pose(side="front", tilt=0.0, flap=0.0, sweep=0.0, pitch=0.0):
    """The pose key (side, tilt, flap, sweep, pitch), quantised: tilts to 4
    degrees, flaps to 6, a negative tilt as a tilt the other way."""
    t = q(tilt, 4)
    if t < 0:
        side, t = OPPOSITE[side], -t
    if t == 0:
        side = "front"
    return (side, t, q(flap, 6), q(sweep, 15), q(pitch, 5))


def fly_flap(f, n=FLY):
    """Up fast and down hard: a wingbeat (degrees, + up)."""
    ph = 2 * math.pi * f / n
    return 8 + 34 * math.sin(ph) + 6 * math.sin(2 * ph)


def state_poses():
    out = {"fly": [pose(flap=fly_flap(f), pitch=8) for f in range(FLY)],
           "swoop": [pose(flap=-6 + 8 * math.sin(2 * math.pi * f / SWOOP), sweep=45, pitch=30)
                     for f in range(SWOOP)]}
    for side in SIDES:
        out[f"hit_{side}"] = [pose(side, t, fl, pitch=8) for t, fl in zip(HIT_TILT, HIT_FLAP)]
        out[f"fall_{side}"] = [pose(side, t, fl) for t, fl in zip(FALL_TILT, FALL_FLAP)]
        out[f"down_{side}"] = [pose(side, DOWN_TILT, DOWN_FLAP)]
        out[f"rise_{side}"] = [pose(side, t, fl, pitch=8 * (1 - t / 90)) for t, fl in zip(RISE_TILT, RISE_FLAP)]
    return out


def all_poses():
    keys = set()
    for frames in state_poses().values():
        keys.update(frames)
    return sorted(keys)


def pose_name(key):
    side, t, flap, sweep, pitch = key
    return f"{side}{t:02d}_f{flap:+03d}_s{sweep:02d}_p{pitch:02d}"


# ================================================================== passes (Blender)

def build_flier():
    """The flier: everything hangs off Body (tipped and pitched as a whole);
    each wing off its hinge, flapped about the body's front-to-back axis and
    swept about the upright one."""
    import bpy
    import bmesh

    AD.PARTS.clear()
    part = AD.part
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    col = bpy.context.scene.collection
    body = bpy.data.objects.new("Body", None)
    col.objects.link(body)
    hinges = {}
    for sx in (-1, 1):
        h = bpy.data.objects.new(f"Hinge_{sx}", None)
        col.objects.link(h)
        h.parent = body
        h.location = (sx * 0.16, 0.03, HINGE)
        hinges[sx] = h

    def add(name, verts, faces, idx, smooth=False, parent=None):
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = smooth
        ob = bpy.data.objects.new(name, me)
        col.objects.link(ob)
        ob.pass_index = idx
        ob.parent = parent or body          # (a wing's vertices are in its hinge's frame)
        return ob

    def frame_of(axis):
        nz = np.array(axis, float)
        nz /= np.linalg.norm(nz)
        ax = np.cross(nz, [0, 0, 1] if abs(nz[2]) < 0.9 else [1, 0, 0])
        ax /= np.linalg.norm(ax)
        return nz, ax, np.cross(nz, ax)

    def box(name, mat, x0, x1, y0, y1, z0, z1, parent=None):
        idx = part(name, mat)
        v = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
        f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return add(name, v, f, idx, parent=parent)

    def tube(name, mat, a, b, ra, rb=None, seg=12, smooth=True, cap=True, parent=None):
        idx = part(name, mat)
        rb = ra if rb is None else rb
        a, b = np.array(a, float), np.array(b, float)
        nz, ax, ay = frame_of(b - a)
        v = []
        for c, r in ((a, ra), (b, rb)):
            for j in range(seg):
                ph = 2 * math.pi * j / seg
                v.append(tuple(c + (ax * math.cos(ph) + ay * math.sin(ph)) * r))
        f = [(j, (j + 1) % seg, seg + (j + 1) % seg, seg + j) for j in range(seg)]
        if cap:
            f += [tuple(range(seg)), tuple(range(2 * seg - 1, seg - 1, -1))]
        return add(name, v, f, idx, smooth=smooth, parent=parent)

    def ellipsoid(name, mat, c, r, seg=16, squash=None):
        idx = part(name, mat)
        rings = seg // 2
        v = [(c[0], c[1], c[2] - r[2])]
        for i in range(1, rings):
            th = math.pi * i / rings - math.pi / 2
            s = squash((math.sin(th) + 1) / 2) if squash else 1.0
            for j in range(seg):
                ph = 2 * math.pi * j / seg
                v.append((c[0] + s * r[0] * math.cos(th) * math.cos(ph),
                          c[1] + s * r[1] * math.cos(th) * math.sin(ph),
                          c[2] + r[2] * math.sin(th)))
        v.append((c[0], c[1], c[2] + r[2]))
        f = [(0, 1 + (j + 1) % seg, 1 + j) for j in range(seg)]
        for i in range(rings - 2):
            a, b = 1 + i * seg, 1 + (i + 1) * seg
            f += [(a + j, a + (j + 1) % seg, b + (j + 1) % seg, b + j) for j in range(seg)]
        top = len(v) - 1
        a = 1 + (rings - 2) * seg
        f += [(a + j, a + (j + 1) % seg, top) for j in range(seg)]
        return add(name, v, f, idx, smooth=True)

    def disc(name, mat, c, normal, r, h, seg=18):
        idx = part(name, mat)
        nz, ax, ay = frame_of(normal)
        c = np.array(c, float)
        v = []
        for k in (0, 1):
            for j in range(seg):
                ph = 2 * math.pi * j / seg
                v.append(tuple(c + nz * h * k + (ax * math.cos(ph) + ay * math.sin(ph)) * r))
        f = [tuple(range(seg)), tuple(range(2 * seg - 1, seg - 1, -1))]
        f += [(j, (j + 1) % seg, seg + (j + 1) % seg, seg + j) for j in range(seg)]
        return add(name, v, f, idx)

    def ring(name, mat, c, R, r, ry=None, seg=24, tube_seg=6):
        idx = part(name, mat)
        ry = R if ry is None else ry
        v = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            for j in range(tube_seg):
                b = 2 * math.pi * j / tube_seg
                v.append((c[0] + (R + r * math.cos(b)) * math.cos(a),
                          c[1] + (ry + r * math.cos(b)) * math.sin(a), c[2] + r * math.sin(b)))
        f = []
        for i in range(seg):
            for j in range(tube_seg):
                a0, a1 = i * tube_seg, ((i + 1) % seg) * tube_seg
                f.append((a0 + j, a0 + (j + 1) % tube_seg, a1 + (j + 1) % tube_seg, a1 + j))
        return add(name, v, f, idx, smooth=True)

    rng = np.random.default_rng(11)

    def tuft(name, base, out, n, length, spread, r0=0.016):
        out = np.array(out, float)
        out /= np.linalg.norm(out)
        _, ax, ay = frame_of(out)
        for k in range(n):
            d = out + (ax * rng.uniform(-1, 1) + ay * rng.uniform(-1, 1)) * spread
            d /= np.linalg.norm(d)
            a = np.array(base, float) + (ax * rng.uniform(-1, 1) + ay * rng.uniform(-1, 1)) * 0.02
            tube(f"{name}{k}", "straw", a, a + d * length * rng.uniform(0.75, 1.15), r0, 0.0, seg=5,
                 smooth=False)

    # --- the body: the ground dummy's stuffed sack, smaller, a straw tail under it
    def sack(z01):
        return 0.82 + 0.26 * math.sin(math.pi * min(1.0, max(0.0, z01)))
    ellipsoid("torso", "burlap", (0.0, 0.0, 0.44), (0.21, 0.15, 0.27), seg=20, squash=sack)
    box("patch", "patch", 0.06, 0.15, -0.14, -0.10, 0.31, 0.39)
    ring("waist_rope", "rope", (0.0, 0.0, 0.28), 0.18, 0.015, ry=0.125)
    tuft("tail", (0.0, 0.02, 0.18), (0.0, 0.35, -1.0), 9, 0.17, 0.45)
    front = (0.0, -1.0, 0.12)
    disc("target_ring", "paint", (0.0, -0.152, 0.48), front, 0.105, 0.014)
    disc("target_cream", "cream", (0.0, -0.161, 0.48), front, 0.071, 0.008)
    disc("target_eye", "paint", (0.0, -0.167, 0.48), front, 0.034, 0.006)
    # --- the head, as the ground dummy's
    tube("neck", "burlap", (0.0, 0.0, 0.68), (0.0, 0.0, 0.78), 0.058, seg=12)
    ring("neck_rope", "rope", (0.0, 0.0, 0.735), 0.064, 0.016)
    ellipsoid("head", "burlap", (0.0, 0.0, 0.87), (0.13, 0.12, 0.135), seg=16)
    tuft("hair", (0.0, 0.02, 0.99), (0.0, 0.3, 1.0), 7, 0.08, 0.7, r0=0.014)
    for sx in (-1, 1):
        disc(f"eye_{sx}", "thread", (sx * 0.046, -0.113, 0.895), (sx * 0.25, -1.0, 0.1), 0.025, 0.012)
    box("mouth", "thread", -0.05, 0.05, -0.125, -0.104, 0.81, 0.83)
    # --- the harness: a rope over each shoulder to the wings' roots
    for sx in (-1, 1):
        tube(f"strap_{sx}", "rope", (sx * 0.05, -0.12, 0.40), (sx * 0.15, 0.02, 0.63), 0.014, seg=6)
        tube(f"strap_back_{sx}", "rope", (sx * 0.15, 0.02, 0.63), (sx * 0.06, 0.14, 0.38), 0.014, seg=6)

    # --- the wings: a willow spar out from the hinge, two ribs back from it, burlap
    # stretched between them (in each hinge's own frame)
    for sx in (-1, 1):
        h = hinges[sx]
        P = lambda x, y, z: (sx * x, y, z)       # noqa: E731 (out along the wing, in the hinge's frame)
        tip, r1, r2, root = P(0.80, 0.03, 0.10), P(0.66, 0.16, -0.20), P(0.38, 0.20, -0.30), P(0.02, 0.12, -0.26)
        tube(f"spar_{sx}", "wood", P(0.0, 0.0, 0.0), tip, 0.022, 0.014, seg=8, parent=h)
        tube(f"rib1_{sx}", "wood", P(0.30, 0.01, 0.04), r1, 0.014, 0.010, seg=6, parent=h)
        tube(f"rib2_{sx}", "wood", P(0.16, 0.01, 0.02), r2, 0.013, 0.010, seg=6, parent=h)
        idx = part(f"wing_{sx}", "patch")
        hub = P(0.0, 0.03, 0.0)
        rim = [tip, P(0.74, 0.12, -0.08), r1, P(0.52, 0.20, -0.29), r2, P(0.18, 0.18, -0.32), root]
        verts = [hub] + rim
        faces = [(0, i, i + 1) for i in range(1, len(rim))]
        add(f"wing_{sx}", verts, faces, idx, parent=h)
        tube(f"tip_rope_{sx}", "rope", tip, P(0.86, 0.03, 0.11), 0.018, seg=6, parent=h)
    return body, hinges


def set_pose(body, hinges, key):
    """Tip the body away from its side about the point TIP up, pitch it nose
    down, flap and sweep the wings."""
    from mathutils import Matrix, Vector
    side, t, flap, sweep, pitch = key
    M = Matrix.Identity(4)
    if t:
        d = Vector((SIDES[side][0], SIDES[side][1], 0.0))
        axis = Vector((0.0, 0.0, 1.0)).cross(d)
        M = (Matrix.Translation((0.0, 0.0, TIP)) @ Matrix.Rotation(math.radians(t), 4, axis)
             @ Matrix.Translation((0.0, 0.0, -TIP)))
    # nose down: the face (-Y) tipped toward the ground, about the middle of the body
    P = (Matrix.Translation((0.0, 0.0, 0.45)) @ Matrix.Rotation(math.radians(-pitch), 4, 'X')
         @ Matrix.Translation((0.0, 0.0, -0.45)))
    body.matrix_world = M @ P
    for sx, h in hinges.items():
        h.rotation_mode = 'XYZ'
        # flap: about the body's front-to-back axis (Y), up for +; sweep: back about Z
        h.rotation_euler = (0.0, math.radians(-sx * flap), math.radians(-sx * sweep))


def passes(cache, threads=0, views=None):
    import bpy
    os.makedirs(cache, exist_ok=True)
    sc = bpy.context.scene
    body, hinges = build_flier()
    AD.PIVOT_Z = PIVOT_Z
    AD.FRAME_WORLD = FRAME_WORLD
    rig = AD.Rig(sc)
    AD.render_setup(sc, threads)
    mat_ids, mat_normals = AD.materials()
    vl = bpy.context.view_layer
    tmp = os.path.join(cache, f"_render_{os.getpid()}.exr")
    poses = all_poses()
    print(f"[flier] {len(poses)} poses", flush=True)
    with open(os.path.join(cache, "parts.json"), "w") as f:
        json.dump(AD.PARTS, f, indent=1)
    for elev in ELEVATIONS:
        for direction in DIRECTIONS:
            rig.view(elev, direction)
            if views and f"{elev}_{direction}" not in views:
                continue
            for key in poses:
                out = os.path.join(cache, f"{elev}_{direction}_{pose_name(key)}.npz")
                if os.path.exists(out):
                    continue
                set_pose(body, hinges, key)
                vl.update()
                vl.material_override = mat_ids
                a = AD.render_to_array(tmp)
                vl.material_override = mat_normals
                b = AD.render_to_array(tmp)
                ids, depth, normal = AD.reduce(np.rint(a[:, :, 0]).astype(np.int32), a[:, :, 1],
                                               b[:, :, :3], a[:, :, 3])
                np.savez_compressed(out, ids=ids, depth=depth, normal=normal)
            print(f"[flier] {elev} {direction}", flush=True)


# ================================================================== draw (numpy, Pillow)

def draw(cache, out_dir, preview=None, views=None):
    with open(os.path.join(cache, "parts.json")) as f:
        parts = json.load(f)
    palette = AD.Palette()
    dm = AD.Dummy(parts, palette)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "profile.json"), "w") as f:
        json.dump({"frameWidth": RES, "frameHeight": RES, "frameWorldSize": FRAME_WORLD,
                   "pivotHeight": PIVOT_Z, "fps": FPS, "pixelArt": True}, f)
    states = state_poses()
    shots = {}
    allowed = palette.all()
    for elev in ELEVATIONS:
        for direction in DIRECTIONS:
            view = f"{elev}_{direction}"
            if views and view not in views:
                continue
            cache_data = {}

            def data_for(key, view=view, cache_data=cache_data):
                if key not in cache_data:
                    cache_data[key] = dict(np.load(os.path.join(cache, f"{view}_{pose_name(key)}.npz")))
                return cache_data[key]

            for state, keys in states.items():
                frames = AD.frames_for(dm, data_for, keys)
                used = {tuple(int(v) for v in c) for c in frames[frames[:, :, :, 3] > 0][:, :3]}
                assert used <= allowed, f"{state} {view}: colours outside the palette: {used - allowed}"
                AD.write_sheet(frames, os.path.join(out_dir, "dummy", f"{state}_{view}.png"))
                shots[(view, state)] = frames
            print(f"[flier] drew {view}", flush=True)
    if preview:
        contact_sheet(shots, preview)


def contact_sheet(shots, path, scale=2):
    """Every view in flight (two frames of the wingbeat), diving, struck and lying, over a sky blue."""
    from PIL import Image
    views = sorted({v for v, _ in shots}, key=lambda v: (list(ELEVATIONS).index(v.split("_")[0]),
                                                        list(DIRECTIONS).index(v.split("_")[1])))
    rows = []
    for state, f in (("fly", 4), ("fly", 12), ("swoop", 0), ("hit_front", 2), ("down_front", 0)):
        for elev in ELEVATIONS:
            row = [v for v in views if v.startswith(elev + "_")]
            if not row:
                continue
            tiles = []
            for v in row:
                img = shots[(v, state)][min(f, len(shots[(v, state)]) - 1)].astype(np.float64)
                a = img[:, :, 3:4] / 255
                tiles.append(img[:, :, :3] * a + np.array([168, 190, 214]) * (1 - a))
            rows.append(np.concatenate(tiles, axis=1))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=150) for r in rows]
    sheet = np.concatenate(rows, axis=0).astype(np.uint8)
    Image.fromarray(sheet).resize((sheet.shape[1] * scale, sheet.shape[0] * scale), Image.NEAREST).save(path)


def main(argv):
    if not argv or argv[0] not in ("passes", "draw"):
        print(__doc__)
        return 2
    opts = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    args = [a for a in argv[1:] if "=" not in a]
    views = opts.get("views")
    if argv[0] == "passes":
        passes(args[0], int(opts.get("threads", 0)), views.split(",") if views else None)
    else:
        draw(args[0], args[1], opts.get("preview"), views.split(",") if views else None)
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(argv))
