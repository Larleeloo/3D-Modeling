"""
The oak tree of Larson's Game: a broadleaf tree modelled here in Blender and
drawn as an animated 128-pixel cross sprite - the same picture stood up twice
in the world as two cards crossing at right angles, the way Minecraft draws
its flowers and ferns - swaying in the wind, its leaves fluttering.

Two steps, like the chest's (items/ornate_treasure_chest/ornate_chest_sprites.py),
so the look can be changed without rendering again:

    passes   (needs Blender)  build the tree and, for every frame of the
                              loop, move it in the wind and render which
                              part each pixel shows, its depth, a texture
                              value, its shading normal and its ambient
                              occlusion, into a cache (one .npz a frame)
    draw     (numpy, Pillow)  draw the sheet from the cache: cel-shaded
                              pixel art in the game's palette, line art,
                              the clean-up

    python scenery/oak_tree_sprites.py passes /tmp/oak_cache
    python scenery/oak_tree_sprites.py draw /tmp/oak_cache \\
        /path/to/Larsons-Game/assets/scenery [preview=scenery/previews]

(`python` with Blender's Python module installed - `pip install bpy` - for
the first step; numpy and Pillow are enough for the second.)

What it writes, the game's scenery contract (Larsons-Game assets/scenery):

    oak_tree/sheet.png      48 frames of 128 x 128, 12 fps, a loop of 4 s
    oak_tree/profile.json   kind "tree", 4.8 m a frame, radius 0.3 m,
                            shadow radius 1.6 m

The model (all procedural numpy geometry, seeded, so it is the same tree on
every run):

    the trunk    a slightly curved, tapering tube of ring cross-sections
                 with a root flare - the rings swell into five lobes at the
                 ground - and five surface roots running out from it into
                 the ground; it forks at about a third of the height into four
                 main limbs and a thinner leader, which fork again into
                 branches and twigs (curving upwards as they grow)
    the crown    a leaf clump at every branch tip and a few lower ones
                 hanging off the side limbs: each a few hundred small
                 diamond leaf cards scattered in a lumpy squashed sphere,
                 denser towards its surface, round a hidden core blob that
                 keeps it from being see-through. Leaves carry their
                 clump's round normal ("snormal", jittered a little per leaf
                 and blended with the whole crown's), a random "tex" per
                 leaf, and their clump's own "part" id - so every clump
                 shades as one lumpy mass, lit on its upper left
    the bark     its own part ids (the trunk, each root, each limb with its
                 branches) and a "tex" of grooves running along the wood,
                 wandering as they go

The tree stands 4.4 m tall and about 4 m across its crown, drawn at
3.75 cm a pixel (twice the character's 1.875 cm) - so it fits the 4.8 m
frame with room to sway.

The wind (one loop is 48 frames, and every motion makes a whole number of
cycles in it, so the loop has no seam): the whole tree bends with its base
fixed (displacement ~ (height / H)^2, a slow sway and a faster gust on it),
each limb, branch and clump adds its own smaller swaying with its own phase,
and every leaf flutters - turning about its midrib, its normal tipping to
and from the light, in a ripple that runs across the crown - so the light
and shadow pixels shimmer. The crown moves about 2-3 pixels.

Draw, in the characters' and the chest's style:

    shading      cel bands from the shading normal and the light (upper
                 left) combined with the ambient occlusion - the inner
                 canopy darker, the upper left of every clump lit, a few
                 highlight pixels where a leaf's tex is high; five colours a
                 material (outline, shadow, mid, light, highlight) from the
                 palette, the shadows hue-shifted towards teal, the lights
                 towards yellow-green; under the crown the trunk is in its
                 shade; the bark's grooves are darker streaks
    line art     one pixel, in the material's outline dark, round the whole
                 silhouette and where a clump or limb passes in front of
                 something well behind it, so the clumps read as separate
                 masses
    clean-up     specks and pinholes in the silhouette filled or removed,
                 lone pixels taken into their neighbours, every colour
                 checked against the palette
"""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scenery_common as common                                     # noqa: E402

NAME = "oak_tree"
RES = 128                 # the frame
SUPER = 2                 # rendered at RES * SUPER and reduced
WORLD = 4.8               # metres across (and up) a frame
FRAMES = 48
FPS = 12
RADIUS = 0.3
SHADOW_RADIUS = 1.6
AO_SAMPLES = 24
AO_DISTANCE = 0.6

SEED = 20261019
TOP = 4.4                 # the top of the crown, metres
CROWN_WIDTH = 4.0         # across the crown, metres
FORK_Z = 1.45             # where the limbs leave the trunk (a third of the height)

# five colours a material: outline, shadow, mid, light, highlight (all palette colours)
LEAF_RAMP = ["#011c10", "#01412b", "#017647", "#3ba440", "#8edb7a"]
BARK_RAMP = ["#231101", "#4e2507", "#64412b", "#80562f", "#98774a"]
LEAF_BANDS = [0.30, 0.46, 0.62, 0.80]   # where the leaves' light value steps up a colour


# ================================================================== geometry (numpy)

def unit(v):
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def catmull_rom(ctrl, n):
    """A smooth curve through control points (k, 3), n points along it."""
    ctrl = np.asarray(ctrl, np.float64)
    P = np.concatenate([2 * ctrl[:1] - ctrl[1:2], ctrl, 2 * ctrl[-1:] - ctrl[-2:-1]])
    seglen = np.linalg.norm(np.diff(ctrl, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seglen)])
    s = np.linspace(0, cum[-1], n)
    out = []
    for si in s:
        i = min(np.searchsorted(cum, si, side="right") - 1, len(ctrl) - 2)
        u = (si - cum[i]) / max(seglen[i], 1e-9)
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    return np.array(out)


def arclength(pts):
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0], np.cumsum(d)])


class Branch:
    """One piece of wood: a centre line, radii along it, the part it is
    drawn as, and where it hangs on its parent (for the wind)."""

    def __init__(self, pts, radii, part, parent=None, attach_u=0.0, seg=12, kind="limb",
                 grooves=6, rmod=None, pattern="grooves"):
        self.pts = np.asarray(pts, np.float64)
        self.radii = np.asarray(radii, np.float64)
        self.part = part
        self.parent = parent
        self.attach_u = attach_u
        self.seg = seg
        self.kind = kind
        self.grooves = grooves
        self.rmod = rmod
        self.pattern = pattern              # the bark's "tex": "grooves" along the wood, or "birch"
        self.s = arclength(self.pts)
        self.length = self.s[-1]

    def at(self, u):
        """The point and direction u (0..1) of the way along."""
        s = u * self.length
        i = min(np.searchsorted(self.s, s, side="right") - 1, len(self.pts) - 2)
        f = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
        p = self.pts[i] * (1 - f) + self.pts[i + 1] * f
        return p, unit(self.pts[i + 1] - self.pts[i])

    def radius_at(self, u):
        return float(np.interp(u * self.length, self.s, self.radii))


def grow(rng, p0, d0, length, up, wobble, nctrl=5, nring=14):
    """A branch's centre line: from p0 in direction d0, bending upwards
    (`up`) and wandering a little (`wobble`) as it goes."""
    pts = [np.asarray(p0, np.float64)]
    d = unit(d0)
    ds = length / (nctrl - 1)
    for _ in range(nctrl - 1):
        d = unit(d + np.array([0.0, 0.0, up * ds]) + rng.normal(0, wobble, 3) * ds)
        pts.append(pts[-1] + d * ds)
    return catmull_rom(np.array(pts), nring)


def tube(br, rng_phase):
    """A branch as a tube of ring cross-sections (parallel-transport frames):
    verts, quad faces, the bark "tex" per vertex (grooves running along the
    wood, wandering) and how far along the branch each vertex is (0..1)."""
    P, R, seg = br.pts, br.radii, br.seg
    n = len(P)
    T = unit(np.gradient(P, axis=0))
    ref = np.array([1.0, 0.0, 0.0]) if abs(T[0, 0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    N = unit(ref - (ref @ T[0]) * T[0])
    frames = []
    for i in range(n):
        N = unit(N - (N @ T[i]) * T[i])
        frames.append((N, np.cross(T[i], N)))
    th = np.linspace(0, 2 * math.pi, seg, endpoint=False)
    verts, tex, u = [], [], []
    p1, p2, p3 = rng_phase
    for i in range(n):
        Ni, Bi = frames[i]
        r = np.full(seg, R[i])
        if br.rmod is not None:
            r = r * br.rmod(th, P[i])
        ring = P[i] + r[:, None] * (np.cos(th)[:, None] * Ni + np.sin(th)[:, None] * Bi)
        verts.append(ring)
        s = br.s[i]
        if br.pattern == "birch":
            tex.append(birch_marks(th, s, P[i][2], p1, p2, p3))
        else:
            g = (th * br.grooves / (2 * math.pi) + 0.30 * math.sin(s * 2.3 + p1) + 0.12 * math.sin(s * 6.1 + p2)) % 1.0
            ridge = 0.5 + 0.5 * np.cos(2 * math.pi * g)
            crack = 0.85 + 0.15 * np.sin(s * 11.0 + th * 3 + p3)
            tex.append(np.clip(ridge * crack, 0, 1))
        u.append(np.full(seg, s / max(br.length, 1e-9)))
    verts = np.concatenate(verts)
    j = np.arange(seg)
    faces = []
    for i in range(n - 1):
        a, b = i * seg, (i + 1) * seg
        faces.append(np.stack([a + j, a + (j + 1) % seg, b + (j + 1) % seg, b + j], axis=1))
    return verts, np.concatenate(faces), np.concatenate(tex), np.concatenate(u)


def birch_marks(th, s, z, p1, p2, p3):
    """A birch's bark "tex" round one ring: 1 the white bark, 0 a mark - short
    dark dashes across the stem (the lenticels), a band of them every few
    centimetres, each round part of the stem only; and towards the foot the
    black, fissured bark that birches have there."""
    band = (s / 0.16 + 0.35 * math.sin(s * 1.7 + p1)) % 1.0
    k = math.floor(s / 0.16 + 0.35 * math.sin(s * 1.7 + p1))
    centre = (k * 2.39996 + p2) % (2 * math.pi)                # each band's dash faces its own way
    half = 0.9 + 0.6 * math.sin(k * 1.3 + p3)                  # and is its own length
    dash = (band < 0.3) & (np.cos(th - centre) > 1 - half)
    t = np.where(dash, 0.0, 1.0)
    foot = max(0.0, min(1.0, (0.75 - z) / 0.6))                # the black foot, ragged upwards
    fissure = 0.5 + 0.5 * np.sin(th * 5 + s * 9 + p1)
    return np.where(fissure < foot * 1.1, 0.0, t)


class Clump:
    def __init__(self, centre, radius, squash, branch, attach_u, part):
        self.c = np.asarray(centre, np.float64)
        self.r = radius
        self.sq = squash
        self.branch = branch
        self.attach_u = attach_u
        self.part = part


def cube_sphere(k):
    """Unit directions on a subdivided cube (quads only): verts, faces."""
    g = np.linspace(-1, 1, k + 1)
    verts, faces = [], []
    for axis in range(3):
        for sgn in (-1.0, 1.0):
            a, b = np.meshgrid(g, g, indexing="ij")
            p = np.zeros(a.shape + (3,))
            p[..., axis] = sgn
            p[..., (axis + 1) % 3] = a
            p[..., (axis + 2) % 3] = b
            base = sum(len(v) for v in verts)
            verts.append(p.reshape(-1, 3))
            idx = np.arange((k + 1) * (k + 1)).reshape(k + 1, k + 1) + base
            q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], axis=-1).reshape(-1, 4)
            faces.append(q if sgn > 0 else q[:, ::-1])
    v = unit(np.concatenate(verts))
    f = np.concatenate(faces)
    # weld the cube's seams
    key = np.round(v * 1e5).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    return v[first], inv[f]


class Tree:
    """The whole tree, at rest, and its wind rig."""

    # the leaves: cards a square metre of clump radius, their length (m) and
    # width over length; the hidden core's size in its clump; how much of the
    # whole crown's round normal is blended into each clump's
    LEAF_DENSITY = 980
    LEAF_SIZE = (0.11, 0.15)
    LEAF_ASPECT = (0.55, 0.75)
    CORE = 0.80
    OUTWARD = 0.28

    def __init__(self, seed=SEED, sx=1.0, sz=1.0, top=TOP):
        rng = np.random.default_rng(seed)
        self.top = top
        self.parts = [None]                     # part id -> dict(kind, name)
        self.branches = []
        self.clumps = []

        def new_part(kind, name):
            self.parts.append(dict(kind=kind, name=name))
            return len(self.parts) - 1

        def crown(p):
            """The crown's own scaling about the fork (fits the frame): applied
            once, to the finished skeleton."""
            p = np.asarray(p, np.float64).copy()
            k = np.clip((p[..., 2] - (FORK_Z - 0.4)) / 0.4, 0, 1)
            p[..., 0] *= 1 + (sx - 1) * k
            p[..., 1] *= 1 + (sx - 1) * k
            p[..., 2] = np.where(p[..., 2] > FORK_Z, FORK_Z + (p[..., 2] - FORK_Z) * sz, p[..., 2])
            return p

        # --- the trunk (and the leader above the fork), with its root flare
        tid = new_part("bark", "trunk")
        ctrl = np.array([[0.00, 0.00, -0.30], [0.01, 0.00, 0.35], [0.05, 0.02, 1.05],
                         [0.04, -0.02, 1.70], [-0.03, -0.02, 2.40], [-0.01, 0.02, 3.05],
                         [0.04, 0.01, 3.45]])
        tpts = catmull_rom(ctrl, 64)
        z = tpts[:, 2]
        rad = np.interp(z, [-0.3, 0.4, 1.1, FORK_Z + 0.05, 2.3, 3.5], [0.22, 0.20, 0.18, 0.16, 0.10, 0.035])
        rad = rad * (1 + 0.75 * np.exp(-np.maximum(z, 0) / 0.22))
        root_az = np.sort(rng.uniform(0, 2 * math.pi, 1)[0] + np.arange(5) * 2 * math.pi / 5
                          + rng.uniform(-0.35, 0.35, 5))

        def flare(th, p):
            lobes = sum(np.exp(-((np.angle(np.exp(1j * (th - a)))) / 0.42) ** 2) for a in root_az)
            k = np.exp(-max(p[2], 0.0) / 0.32)
            return 1 + k * (0.42 * lobes - 0.18)

        self.trunk = Branch(tpts, rad, tid, seg=28, kind="trunk", grooves=9, rmod=flare)
        self.branches.append(self.trunk)

        # --- surface roots, running out from the lobes and into the ground
        for k, a in enumerate(root_az):
            pid = new_part("bark", f"root{k}")
            d = np.array([math.cos(a), math.sin(a), 0.0])
            L = rng.uniform(0.45, 0.75)
            p0 = np.array([0.0, 0.0, 0.16]) + d * 0.12
            ctrl = [p0, p0 + d * L * 0.35 + [0, 0, -0.08], p0 + d * L * 0.7 + [0, 0, -0.16],
                    p0 + d * L + [0, 0, -0.30]]
            pts = catmull_rom(np.array(ctrl), 12)
            pts[:, :2] += rng.normal(0, 0.02, (12, 2)) * np.linspace(0, 1, 12)[:, None]
            r = np.linspace(rng.uniform(0.10, 0.13), 0.035, 12)
            self.branches.append(Branch(pts, r, pid, seg=10, kind="root", grooves=3))

        # --- four main limbs, then branches, then twigs; a clump at every tip
        def add_clump(br, u, radius, squash=0.74, push=0.15, drop=0.0):
            p, d = br.at(u)
            c = p + d * radius * push + np.array([0, 0, -drop])
            self.clumps.append(Clump(c, radius, squash, br, u, new_part("leaf", f"clump{len(self.clumps)}")))

        az0 = rng.uniform(0, 2 * math.pi)
        az0 = math.radians(12)
        limb_az = [az0 + k * math.pi / 2 + rng.uniform(-0.3, 0.3) for k in range(4)]
        limb_z = [1.35, 1.55, 1.42, 1.60]
        for k, (az, za) in enumerate(zip(limb_az, limb_z)):
            pid = new_part("bark", f"limb{k}")
            ua = float(np.interp(za, z, np.linspace(0, 1, len(z))))
            p0, _ = self.trunk.at(ua)
            side = abs(math.cos(az)) > 0.7
            inc = math.radians(rng.uniform(62, 70) if side else rng.uniform(42, 52))
            up = 0.35 if side else 0.5
            d0 = np.array([math.sin(inc) * math.cos(az), math.sin(inc) * math.sin(az), math.cos(inc)])
            L = rng.uniform(1.25, 1.5)
            pts = grow(rng, p0, d0, L, up=up, wobble=0.35, nring=16)
            r = np.linspace(0.105, 0.045, len(pts))
            limb = Branch(pts, r, pid, parent=self.trunk, attach_u=ua, seg=14, grooves=6)
            self.branches.append(limb)
            add_clump(limb, 1.0, rng.uniform(0.64, 0.72))
            # a clump over the limb's middle, filling the crown between its tip and the trunk
            add_clump(limb, rng.uniform(0.55, 0.7), rng.uniform(0.52, 0.6), push=0.0, drop=-0.32)
            for j, sgn in enumerate((-1, 1)):
                u = rng.uniform(0.45, 0.7)
                p, dl = limb.at(u)
                baz = math.atan2(dl[1], dl[0]) + sgn * math.radians(rng.uniform(38, 60))
                binc = math.radians(rng.uniform(40, 65))
                d = np.array([math.sin(binc) * math.cos(baz), math.sin(binc) * math.sin(baz), math.cos(binc)])
                bl = rng.uniform(0.6, 0.85)
                bpts = grow(rng, p, d, bl, up=0.7, wobble=0.4, nring=10)
                br = Branch(bpts, np.linspace(limb.radius_at(u) * 0.75, 0.025, len(bpts)), pid,
                            parent=limb, attach_u=u, seg=10, grooves=4)
                self.branches.append(br)
                add_clump(br, 1.0, rng.uniform(0.54, 0.62))
                # a twig
                tu = rng.uniform(0.45, 0.65)
                p, db = br.at(tu)
                taz = math.atan2(db[1], db[0]) - sgn * math.radians(rng.uniform(35, 55))
                tinc = math.radians(rng.uniform(30, 70))
                d = np.array([math.sin(tinc) * math.cos(taz), math.sin(tinc) * math.sin(taz), math.cos(tinc)])
                tpts2 = grow(rng, p, d, rng.uniform(0.35, 0.5), up=0.8, wobble=0.4, nring=8)
                tw = Branch(tpts2, np.linspace(br.radius_at(tu) * 0.8, 0.018, len(tpts2)), pid,
                            parent=br, attach_u=tu, seg=8, grooves=3)
                self.branches.append(tw)
                add_clump(tw, 1.0, rng.uniform(0.46, 0.54))
            if side:
                # a lower clump hanging off the outer side of a side limb
                add_clump(limb, rng.uniform(0.5, 0.6), rng.uniform(0.40, 0.46), push=0.0, drop=0.32)

        # the leader: two branches near its top and a clump on it
        for j, (u, sgn) in enumerate(((0.80, 1), (0.88, -1))):
            p, dl = self.trunk.at(u)
            baz = limb_az[0] + math.pi / 4 + j * math.pi + rng.uniform(-0.3, 0.3)
            binc = math.radians(rng.uniform(35, 50))
            d = np.array([math.sin(binc) * math.cos(baz), math.sin(binc) * math.sin(baz), math.cos(binc)])
            bpts = grow(rng, p, d, rng.uniform(0.5, 0.7), up=0.6, wobble=0.3, nring=10)
            br = Branch(bpts, np.linspace(self.trunk.radius_at(u) * 0.8, 0.022, len(bpts)), tid,
                        parent=self.trunk, attach_u=u, seg=10, grooves=4)
            self.branches.append(br)
            add_clump(br, 1.0, rng.uniform(0.56, 0.64))
        add_clump(self.trunk, 1.0, 0.7, push=0.2)
        add_clump(self.trunk, 0.72, 0.62, push=0.0)

        # the crown scaled to fit the frame, once, on the finished skeleton
        for br in self.branches:
            if br.kind != "root":
                br.pts = crown(br.pts)
                br.s = arclength(br.pts)
                br.length = br.s[-1]
        for cl in self.clumps:
            cl.c = crown(cl.c)

        self._build_meshes(rng)
        self._build_rig(rng)

    # ---------------------------------------------------------------- meshes
    def _build_meshes(self, rng):
        # bark
        V, F, P, X, U, BI = [], [], [], [], [], []
        base = 0
        for bi, br in enumerate(self.branches):
            v, f, t, u = tube(br, rng.uniform(0, 2 * math.pi, 3))
            V.append(v)
            F.append(f + base)
            P.append(np.full(len(f), br.part))
            X.append(t)
            U.append(u)
            BI.append(np.full(len(v), bi))
            base += len(v)
        self.bark = dict(verts=np.concatenate(V), faces=np.concatenate(F), part=np.concatenate(P),
                         tex=np.concatenate(X), snormal=None)
        self.bark_u = np.concatenate(U)
        self.bark_branch = np.concatenate(BI)

        # the crown's middle (for blending its round normal into the clumps')
        cc = np.array([c.c for c in self.clumps])
        rr = np.array([c.r for c in self.clumps])
        self.crown_centre = (cc * rr[:, None] ** 2).sum(0) / (rr ** 2).sum()
        self.crown_centre[2] -= 0.15

        lv, lf, lp, lt, ln, lclump = [], [], [], [], [], []
        self.leaf_centre, self.leaf_e1, self.leaf_e2, self.leaf_n, self.leaf_half = [], [], [], [], []
        self.leaf_sn0 = []
        cv, cf, cp, ct, cn, cclump = [], [], [], [], [], []
        lbase = cbase = 0
        sphv, sphf = cube_sphere(6)
        for ci, cl in enumerate(self.clumps):
            lobes = unit(rng.normal(size=(5, 3)))
            lobes[:, 2] = np.abs(lobes[:, 2]) * 0.6 + 0.2          # bulges up and out more than down
            lobes = unit(lobes)
            lw = rng.uniform(0.10, 0.22, 5)

            def radius(D):
                return cl.r * (0.9 + (lw * np.clip(D @ lobes.T, 0, None) ** 3).sum(-1))

            sq = np.array([1.0, 1.0, cl.sq])
            n = int(self.LEAF_DENSITY * cl.r ** 2 * getattr(cl, "fill", 1.0))
            D = unit(rng.normal(size=(n, 3)))
            rho = 1.0 - 0.32 * rng.uniform(0, 1, n) ** 2
            C = cl.c + (radius(D) * rho)[:, None] * D * sq
            grad = unit(D / sq)
            nl = unit(D + rng.normal(0, 0.75, (n, 3)))
            e1 = unit(np.cross(nl, rng.normal(size=(n, 3))))
            e2 = np.cross(nl, e1)
            L = rng.uniform(*self.LEAF_SIZE, n)[:, None] / 2
            W = L * rng.uniform(*self.LEAF_ASPECT, (n, 1))
            quad = np.stack([C + e1 * L, C + e2 * W, C - e1 * L, C - e2 * W], axis=1)
            outw = unit(C - self.crown_centre)
            sn = unit((1 - self.OUTWARD) * unit(grad + rng.normal(0, 0.16, (n, 3))) + self.OUTWARD * outw)
            lv.append(quad.reshape(-1, 3))
            lf.append(np.arange(n * 4).reshape(n, 4) + lbase)
            lp.append(np.full(n, cl.part))
            lt.append(np.repeat(rng.uniform(0, 1, n), 4))
            ln.append(np.repeat(sn, 4, axis=0))
            lclump.append(np.full(n * 4, ci))
            self.leaf_centre.append(C)
            self.leaf_e1.append(e1 * L)
            self.leaf_e2.append(e2 * W)
            self.leaf_n.append(nl * W)
            self.leaf_sn0.append(sn)
            lbase += n * 4
            # the core: keeps the clump from being see-through
            Dc = sphv
            Pc = cl.c + (radius(Dc) * self.CORE)[:, None] * Dc * sq
            snc = unit((1 - self.OUTWARD) * unit(Dc / sq) + self.OUTWARD * unit(Pc - self.crown_centre))
            cv.append(Pc)
            cf.append(sphf + cbase)
            cp.append(np.full(len(sphf), cl.part))
            ct.append(np.clip(0.35 + 0.1 * rng.normal(size=len(Dc)), 0, 1))
            cn.append(snc)
            cclump.append(np.full(len(Dc), ci))
            cbase += len(Dc)
        self.leaves = dict(verts=np.concatenate(lv), faces=np.concatenate(lf), part=np.concatenate(lp),
                           tex=np.concatenate(lt), snormal=np.concatenate(ln))
        self.leaf_clump = np.concatenate(lclump)
        for k in ("leaf_centre", "leaf_e1", "leaf_e2", "leaf_n", "leaf_sn0"):
            setattr(self, k, np.concatenate(getattr(self, k)))
        self.cores = dict(verts=np.concatenate(cv), faces=np.concatenate(cf), part=np.concatenate(cp),
                          tex=np.concatenate(ct), snormal=np.concatenate(cn))
        self.core_clump = np.concatenate(cclump)

    def extents(self):
        """Leaves' x range and top, metres."""
        v = self.leaves["verts"]
        return v[:, 0].min(), v[:, 0].max(), v[:, 2].max()

    # ---------------------------------------------------------------- wind rig
    def _build_rig(self, rng):
        """Every vertex's weights on the wind's columns: the whole tree's bend,
        each branch's own sway (weighted by how far along it is - and every
        branch hanging on it inherits its parent's at the attachment), each
        clump's. Displacement = W @ S(t)."""
        nb = len(self.branches)
        nc = len(self.clumps)
        self.ncol = 1 + nb + nc
        idx = {id(b): i for i, b in enumerate(self.branches)}

        def chain(bi, u):
            """{column: weight} for a point u along branch bi."""
            w = {}
            br = self.branches[bi]
            while br is not None and br.kind not in ("trunk", "root"):
                w[1 + idx[id(br)]] = w.get(1 + idx[id(br)], 0) + u ** 1.6
                u = br.attach_u
                br = br.parent
            return w

        def rows(nv, bis, us, zs, clumps=None):
            Wm = np.zeros((nv, self.ncol), np.float32)
            Wm[:, 0] = np.clip(zs / self.top, 0, None) ** 2
            for bi in np.unique(bis):
                sel = np.nonzero(bis == bi)[0]
                for u in np.unique(us[sel]):
                    s2 = sel[us[sel] == u]
                    for col, w in chain(int(bi), float(u)).items():
                        Wm[s2, col] = w
            if clumps is not None:
                Wm[np.arange(nv), 1 + nb + clumps] = 1.0
            return Wm

        bv = self.bark["verts"]
        self.W_bark = rows(len(bv), self.bark_branch, np.round(self.bark_u, 3), bv[:, 2])
        cl_b = np.array([idx[id(c.branch)] for c in self.clumps])
        cl_u = np.array([c.attach_u for c in self.clumps])
        lv = self.leaves["verts"]
        self.W_leaf = rows(len(lv), cl_b[self.leaf_clump], cl_u[self.leaf_clump], lv[:, 2], self.leaf_clump)
        cv = self.cores["verts"]
        self.W_core = rows(len(cv), cl_b[self.core_clump], cl_u[self.core_clump], cv[:, 2], self.core_clump)

        # the columns' motion: amplitude (m), cycles per loop, phase
        self.col_amp = np.zeros(self.ncol)
        self.col_k = np.zeros(self.ncol, np.int64)
        self.col_ph = rng.uniform(0, 2 * math.pi, self.ncol)
        self.col_amp[0] = 0.058
        self.col_k[0] = 1
        for i, br in enumerate(self.branches):
            if br.kind in ("trunk", "root"):
                continue
            depth = 0
            b = br
            while b.parent is not None and b.parent.kind != "trunk":
                depth += 1
                b = b.parent
            self.col_amp[1 + i] = [0.020, 0.014, 0.010][min(depth, 2)]
            self.col_k[1 + i] = [2, 3, 4][min(depth, 2)]
        for j in range(nc):
            self.col_amp[1 + nb + j] = 0.010
            self.col_k[1 + nb + j] = int(rng.choice([2, 3, 4]))

        n = len(self.leaf_centre)
        self.leaf_k = rng.choice([3, 4, 6], n)
        self.leaf_ph = rng.uniform(0, 2 * math.pi, n) * 0.6 + 2 * math.pi * self.leaf_centre[:, 0] / 1.6
        self.leaf_amp = rng.uniform(0.6, 1.0, n)

    def S(self, t):
        """The wind's columns at time t (0..1, one loop): (ncol, 3) metres."""
        a = 2 * math.pi * t
        S = np.zeros((self.ncol, 3))
        g = 0.85 * math.sin(a + self.col_ph[0]) + 0.30 * math.sin(2 * a + 1.1)
        S[0] = self.col_amp[0] * g * np.array([1.0, 0.3, 0.0])
        for c in range(1, self.ncol):
            ph = self.col_ph[c]
            k = self.col_k[c]
            s = math.sin(k * a + ph)
            S[c] = self.col_amp[c] * np.array([s, 0.4 * math.sin(k * a + ph + 1.3), 0.3 * math.sin(k * a + ph + 2.1)])
        return S

    def pose(self, t):
        """Vertex positions of bark, leaves, cores and the leaves' shading
        normals at time t (0..1)."""
        S = self.S(t)
        a = 2 * math.pi * t
        bark = self.bark["verts"] + self.W_bark @ S
        cores = self.cores["verts"] + self.W_core @ S
        # leaves: the clump's motion, then each leaf flutters about its midrib
        gust = 0.7 + 0.3 * np.sin(a - 2 * math.pi * self.leaf_centre[:, 0] / 3.2)
        ang = 0.5 * self.leaf_amp * gust * np.sin(self.leaf_k * a + self.leaf_ph)
        cen = self.leaf_centre + (self.W_leaf[::4] @ S)
        cen = cen + 0.010 * np.sin(self.leaf_k * a + self.leaf_ph + 0.8)[:, None] * np.array([1.0, 0.0, 0.5])
        side = np.cos(ang)[:, None] * self.leaf_e2 + np.sin(ang)[:, None] * self.leaf_n
        quad = np.stack([cen + self.leaf_e1, cen + side, cen - self.leaf_e1, cen - side], axis=1)
        tip = unit(self.leaf_e2)
        sn = unit(self.leaf_sn0 + 0.45 * np.sin(ang)[:, None] * tip)
        return bark, quad.reshape(-1, 3), cores, np.repeat(sn, 4, axis=0)


def fitted_tree(seed=SEED, top=TOP, width=CROWN_WIDTH):
    """The tree, its crown scaled so it stands `top` tall and `width` across."""
    sx = sz = 1.0
    for _ in range(4):
        tr = Tree(seed, sx, sz, top)
        x0, x1, t = tr.extents()
        sx *= 1 + ((width / (x1 - x0)) - 1) * 1.4
        sz *= 1 + (((top - FORK_Z) / (t - FORK_Z)) - 1) * 1.25
    return Tree(seed, sx, sz, top)


# ================================================================== passes (Blender)

def passes(cache, threads=2, frames=None):
    import bpy
    os.makedirs(cache, exist_ok=True)
    common.clear_scene()
    scene = bpy.context.scene
    tree = fitted_tree()
    x0, x1, top = tree.extents()
    print(f"[oak] {len(tree.clumps)} clumps, {len(tree.leaf_centre)} leaves, "
          f"{len(tree.bark['faces'])} bark faces; crown x {x0:.2f}..{x1:.2f} ({x1 - x0:.2f} m), top {top:.2f} m",
          flush=True)
    bark = common.mesh_object("Bark", tree.bark["verts"], tree.bark["faces"], part=tree.bark["part"],
                              tex=tree.bark["tex"], smooth=True, recalc=True)
    leaves = common.mesh_object("Leaves", tree.leaves["verts"], tree.leaves["faces"], part=tree.leaves["part"],
                                tex=tree.leaves["tex"], snormal=tree.leaves["snormal"], smooth=False,
                                recalc=False)
    cores = common.mesh_object("Cores", tree.cores["verts"], tree.cores["faces"], part=tree.cores["part"],
                               tex=tree.cores["tex"], snormal=tree.cores["snormal"], smooth=True, recalc=True)
    common.SideCamera(scene, WORLD)
    common.render_setup(scene, RES * SUPER, threads=threads)
    mats = common.pass_materials(ao_distance=AO_DISTANCE)
    tmp = os.path.join(cache, "_render.exr")
    with open(os.path.join(cache, "parts.json"), "w") as fh:
        json.dump(dict(parts=tree.parts[1:], frames=FRAMES, top=float(top), x0=float(x0), x1=float(x1)), fh,
                  indent=1)
    for f in range(FRAMES) if frames is None else frames:
        out = os.path.join(cache, f"frame_{f:02d}.npz")
        if os.path.exists(out):
            continue
        b, lv, c, sn = tree.pose(f / FRAMES)
        a = leaves.data.attributes["snormal"]
        a.data.foreach_set("vector", sn.astype(np.float32).ravel())
        common.set_positions(bark, b)
        common.set_positions(leaves, lv)
        common.set_positions(cores, c)
        p = common.render_passes(tmp, mats, ao=True, ao_samples=AO_SAMPLES)
        r = common.reduce(p, SUPER)
        np.savez_compressed(out, **r)
        print(f"[oak] frame {f}", flush=True)


# ================================================================== draw (numpy, Pillow)

def load(cache):
    with open(os.path.join(cache, "parts.json")) as fh:
        meta = json.load(fh)
    kinds = ["none"] + [p["kind"] for p in meta["parts"]]
    data = [dict(np.load(os.path.join(cache, f"frame_{f:02d}.npz"))) for f in range(meta["frames"])]
    return meta, kinds, data


def clean_cover(part):
    """Specks (a covered pixel with at most one covered neighbour) out,
    pinholes (an empty pixel with four covered neighbours) filled from
    their neighbours."""
    part = part.copy()
    for _ in range(2):
        cov = part > 0
        nb = common.neighbours(cov, False)
        cnt = sum(n.astype(int) for n in nb)
        part[cov & (cnt <= 1)] = 0
    cov = part > 0
    nbp = common.neighbours(part, 0)
    holes = ~cov & np.all([n > 0 for n in nbp], axis=0)
    for y, x in zip(*np.nonzero(holes)):
        vals = [int(n[y, x]) for n in nbp]
        part[y, x] = max(set(vals), key=vals.count)
    return part


def fill_from_neighbours(arr, part, filled):
    """Values for pixels newly covered by clean_cover: their neighbours' mean."""
    out = arr.copy()
    ys, xs = np.nonzero(filled)
    for y, x in zip(ys, xs):
        acc, n = 0, 0
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < arr.shape[0] and 0 <= xx < arr.shape[1] and np.isfinite(arr[yy, xx]).all() \
                    and part[yy, xx] > 0 and not filled[yy, xx]:
                acc = acc + arr[yy, xx]
                n += 1
        if n:
            out[y, x] = acc / n
    return out


def draw_frame(d, kinds, pal, ao_lo, ao_hi, leaf_ramp=LEAF_RAMP, bark_ramp=BARK_RAMP, leaf_bands=LEAF_BANDS,
               marks=None, fruit_ramp=None):
    """One frame of a tree from its passes. Another species passes its own
    ramps (five colours each), the leaves' band edges, and - for a birch -
    `marks`, the colour its bark's marks (tex 0) are drawn in. A bush with
    fruit (parts of kind "fruit": berries, flowers) passes their ramp: they
    are drawn bright over the leaves, three bands and a glint, never lined."""
    part0 = d["part"].astype(np.int64)
    part = clean_cover(part0)
    filled = (part > 0) & (part0 == 0)
    depth = d["depth"].copy()
    normal, tex, ao = d["normal"], d["tex"], d["ao"]
    if filled.any():
        depth = np.where(filled, np.nan, depth)
        depth = fill_from_neighbours(depth, part, filled)
        normal = fill_from_neighbours(normal, part, filled)
        tex = fill_from_neighbours(tex, part, filled)
        ao = fill_from_neighbours(ao, part, filled)
    depth = np.where(part > 0, depth, np.inf)
    kind = np.array(kinds)[part]
    leaf = kind == "leaf"
    bark = kind == "bark"
    fruit = kind == "fruit"
    cov = part > 0
    h, w = part.shape

    lr = pal.ramp(leaf_ramp)
    br = pal.ramp(bark_ramp)
    d_l = normal @ common.LIGHT
    a_n = np.clip((ao - ao_lo) / max(ao_hi - ao_lo, 1e-6), 0, 1)

    # --- leaves: light and occlusion together, a little leafy noise from tex
    v = 0.50 * (0.5 + 0.5 * d_l) + 0.50 * a_n + 0.20 * (tex - 0.5)
    lb = np.digitize(v, leaf_bands)                              # 0 deep .. 4 bright
    lb = np.where((lb == 4) & (tex < 0.55), 3, lb)
    rgb = np.zeros((h, w, 3))
    rgb[leaf] = lr[lb[leaf]]

    # --- bark: cylinder bands, grooves a band darker, the crown's shade on it
    shade = np.zeros((h, w))
    leafcol = leaf.copy()
    # the crown overhead (from the upper left): how many of the pixels above
    for dy in range(1, 22):
        src = np.zeros_like(leafcol)
        src[dy:, :] = leafcol[:-dy, :]
        sh = np.zeros_like(src)
        sh[:, 3:] = src[:, :-3]
        shade = np.maximum(shade, np.where(src | sh, 1.0 - dy / 26.0, 0))
    # a round trunk: lit down its left, in shadow down its right
    bb = np.where(d_l < -0.08, 1, np.where(d_l < 0.42, 2, 3))   # 1 shadow, 2 mid, 3 light
    bb = np.where((bb == 3) & (d_l > 0.70) & (tex > 0.75), 4, bb)
    bb = np.where((shade > 0.45) | (a_n < 0.25), np.maximum(bb - 1, 1), bb)
    if marks is None:
        groove = tex < 0.30
        bb = np.where(groove, np.maximum(bb - 1, 1), bb)
    rgb[bark] = br[bb[bark]]
    if marks is not None:
        rgb[bark & (tex < 0.5)] = pal.ramp([marks])[0]

    # --- fruit: round, lit from the upper left, a glint on the lit side
    if fruit.any():
        fr = pal.ramp(fruit_ramp or ["#3b0a12", "#8a1a2b", "#c8243a", "#ff5a5f", "#ffc2c2"])
        fb = np.where(d_l < -0.15, 1, np.where(d_l < 0.45, 2, np.where(d_l < 0.85, 3, 4)))
        rgb[fruit] = fr[fb[fruit]]

    # --- line art
    outline = np.where(leaf[:, :, None], lr[0], br[0])
    line = common.silhouette(cov)
    nbp = common.neighbours(part, 0)
    nbd = common.neighbours(depth, np.inf)
    with np.errstate(invalid="ignore"):
        for np_, nd in zip(nbp, nbd):
            step = np.where(leaf, 0.35, 0.25)
            line |= cov & (np_ > 0) & (np_ != part) & (nd - depth > step)
    line &= ~fruit
    rgb = np.where(line[:, :, None], outline, rgb)
    rgb = common.remove_lone_pixels(rgb, cov & ~line & ~fruit, passes=1)
    rgb = pal.snap(rgb)
    return common.to_rgba(rgb, cov)


def draw(cache, out_root, preview=None):
    pal = common.Palette()
    meta, kinds, data = load(cache)
    ao_all = np.concatenate([d["ao"][d["part"] > 0] for d in data])
    ao_lo, ao_hi = np.percentile(ao_all, 3), np.percentile(ao_all, 97)
    frames = np.stack([draw_frame(d, kinds, pal, ao_lo, ao_hi) for d in data])
    folder = os.path.join(out_root, NAME)
    os.makedirs(folder, exist_ok=True)
    common.write_sheet(frames, os.path.join(folder, "sheet.png"), pal)
    common.write_profile(folder, kind="tree", frameWidth=RES, frameHeight=RES, frames=FRAMES, fps=FPS,
                         frameWorldSize=WORLD, radius=RADIUS, shadowRadius=SHADOW_RADIUS)
    if preview:
        os.makedirs(preview, exist_ok=True)
        common.write_gif(frames, os.path.join(preview, f"{NAME}.gif"), FPS, scale=3)
        common.preview_strip(frames, os.path.join(preview, f"{NAME}_frames.png"), scale=3, every=6)
    report(frames)
    return frames


def report(frames):
    """The checks: margins in every frame, the loop's seam, the motion."""
    cov = frames[..., 3] == 255
    cols = cov.any(axis=1)
    rows = cov.any(axis=2)
    left = min(np.argmax(c) for c in cols)
    right = max(len(c) - 1 - np.argmax(c[::-1]) for c in cols)
    top = min(np.argmax(r) for r in rows)
    print(f"[oak] margins: left {left} px, right {RES - 1 - right} px, top {top} px")
    diffs = [int((frames[i] != frames[(i + 1) % len(frames)]).any(-1).sum()) for i in range(len(frames))]
    print(f"[oak] changed pixels frame to frame: median {int(np.median(diffs))}, max {max(diffs)}, "
          f"last->first {diffs[-1]}")


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    cmd = argv[0]
    kw = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    pos = [a for a in argv[1:] if "=" not in a]
    if cmd == "passes":
        frames = None
        if "frames" in kw:
            frames = [int(x) for x in kw["frames"].split(",")]
        passes(pos[0], threads=int(kw.get("threads", 2)), frames=frames)
    elif cmd == "draw":
        draw(pos[0], pos[1], kw.get("preview"))
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
