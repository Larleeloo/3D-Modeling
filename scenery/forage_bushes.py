"""
The foraging bushes of Larson's Game: seven shrubs, one or two to a biome,
each carrying something to pick - berries, a herb's flowers, a fruit, a
crystal bloom - modelled here in Blender with the trees' machinery (a few
stems fanning out of the ground, clumps of leaf cards round them, the oak's
wind rig: tree_species.py, oak_tree_sprites.py) and drawn as 64-pixel cross
sprites swaying in the breeze, twice: with their pickings and picked bare.

    berry_bush       a bramble of wild raspberries, red      plains, river      0.95 m
    bilberry_bush    a low bilberry, dark blue berries       mountains, marsh   0.55 m
    sage_bush        grey-green sage with purple spikes      plains, savannah   0.6 m
    sunfruit_bush    a broad-leaved jungle shrub, round      jungle             1.1 m
                     orange sunfruit
    thornberry_bush  an olive thorn scrub, yellow berries    savannah, waste    0.85 m
    crystal_bloom    a crystal shrub with glowing pink       crystal            0.9 m
                     blooms
    sea_buckthorn    a silvery coastal shrub thick with      ocean              1.0 m
                     orange berries

Each is built at twice its size (so the oak's leaf cards are the right size
for a shrub's leaves) and rendered with the trees' camera, 3.75 cm a pixel,
into a 64-pixel frame the game stands 1.2 m across - the tall plants'
1.875 cm a pixel. The pickings are small balls (the sage's and the
crystal's, spikes of them) on the outside of the leaf clumps, swaying with
their clump; drawn bright over the leaves and never outlined.

    /opt/bpy52/bin/python scenery/forage_bushes.py passes CACHE_DIR [only=berry_bush] [threads=4]
    /opt/bpy52/bin/python scenery/forage_bushes.py draw CACHE_DIR \\
        /path/to/Larsons-Game/assets/scenery [preview=scenery/previews]

What it writes, for each bush, two scenery sprites (Larsons-Game
assets/scenery/README.md): <name>/ (24 frames, 12 fps, kind "tuft", its
biomes, and "forage": what picking it gives, how many, how long it takes to
grow back, and the name of its picked look) and <name>_picked/ (the same
loop, bare; "variantOf" its bush, so the editor does not offer it alone).
"""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scenery_common as common                                     # noqa: E402
import oak_tree_sprites as oak                                      # noqa: E402
import tree_species as ts                                           # noqa: E402
from oak_tree_sprites import Branch, cube_sphere, grow, unit        # noqa: E402

RES = 64                  # the frame
SUPER = 2
BUILD = 2.0               # built this much larger than it stands in the game
WORLD = RES * 0.0375      # metres across the frame as built (2.4 m: the trees' pixel)
FRAMES = 24
FPS = 12
AO_SAMPLES = 24


class Bush(ts.Species):
    """A shrub: `stems` stems fanning out of the ground, clumps of leaves
    along each and one over the middle, and `fruit` pickings on the outside
    of the clumps."""
    LEAF_DENSITY = 1300
    LEAF_SIZE = (0.09, 0.13)
    LEAF_ASPECT = (0.5, 0.7)
    CORE = 0.78
    OUTWARD = 0.35

    def __init__(self, seed, top, width=1.0, stems=6, fruit=26, fruit_r=0.05, spikes=False, leaf=None,
                 clump=0.32):
        self.width, self.n_stems, self.n_fruit, self.fruit_r, self.spikes = width, stems, fruit, fruit_r, spikes
        self.clump_r = clump
        if leaf:
            self.LEAF_SIZE = leaf
        super().__init__(seed, top)
        self._place_fruit(np.random.default_rng(seed + 7))

    def grow_skeleton(self, rng):
        top = self.top
        turn = rng.uniform(0, 2 * math.pi)
        for j in range(self.n_stems):
            pid = self.new_part("bark", f"stem{j}")
            a = turn + j * 2 * math.pi / self.n_stems + rng.uniform(-0.3, 0.3)
            el = math.radians(rng.uniform(60, 82))
            d0 = np.array([math.cos(el) * math.cos(a) * self.width, math.cos(el) * math.sin(a) * self.width,
                           math.sin(el)])
            p0 = np.array([rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), -0.05])
            length = top * rng.uniform(0.75, 0.9)
            pts = grow(rng, p0, d0, length, up=0.15, wobble=0.18, nctrl=5, nring=10)
            br = Branch(pts, np.linspace(0.045, 0.014, len(pts)), pid, seg=6, kind="limb", grooves=2)
            self.branches.append(br)
            for u in (0.28, 0.52, 0.76, 0.98):
                self.add_clump(br, u, self.clump_r * rng.uniform(0.85, 1.15) * (0.8 + 0.3 * u), squash=0.85)
        # the heart: a low dome of leaves hiding where the stems meet the ground
        mid = Branch(np.array([[0, 0, -0.05], [0, 0, top * 0.22]]), np.array([0.05, 0.04]),
                     self.new_part("bark", "heart"), seg=6, kind="trunk", grooves=2)
        self.branches.append(mid)
        self.add_clump(mid, 1.0, self.clump_r * 1.7, squash=0.7)

    def _place_fruit(self, rng):
        """The pickings: in little bunches over the clumps' outsides, more on
        the upper half; each rides on its clump."""
        rs = np.array([c.r for c in self.clumps])
        w = rs ** 2 / (rs ** 2).sum()
        self.fruit_c, self.fruit_clump, self.fruit_size = [], [], []
        while len(self.fruit_c) < self.n_fruit:
            ci = int(rng.choice(len(self.clumps), p=w))
            cl = self.clumps[ci]
            D = unit(rng.normal(size=3) + np.array([0, 0, 0.45]))
            if D[2] < -0.25:
                continue
            sq = np.array([1.0, 1.0, cl.sq])
            base = cl.c + D * cl.r * sq * rng.uniform(1.04, 1.16)
            for k in range(int(rng.integers(1, 4))):
                off = rng.normal(0, self.fruit_r * 1.3, 3)
                self.fruit_c.append(base + off)
                self.fruit_clump.append(ci)
                self.fruit_size.append(self.fruit_r * rng.uniform(0.85, 1.15))
        self.fruit_c = np.array(self.fruit_c[:self.n_fruit])
        self.fruit_clump = np.array(self.fruit_clump[:self.n_fruit])
        self.fruit_size = np.array(self.fruit_size[:self.n_fruit])
        self.fruit_part = self.new_part("fruit", "pickings")
        sv, sf = cube_sphere(2)
        V, F = [], []
        for i, (c, r) in enumerate(zip(self.fruit_c, self.fruit_size)):
            stretch = np.array([1.0, 1.0, 2.2]) if self.spikes else np.ones(3)
            V.append(c + sv * r * stretch)
            F.append(sf + i * len(sv))
        self.fruit_sv = sv
        self.fruit = dict(verts=np.concatenate(V), faces=np.concatenate(F),
                          snormal=np.concatenate([unit(sv * ([1, 1, 0.6] if self.spikes else 1))] * len(V)))

    def pose_fruit(self, cores_now):
        """The fruit's vertices, moved as their clumps' cores moved."""
        rest = self.cores["verts"]
        disp = cores_now - rest
        n = len(self.clumps)
        mean = np.zeros((n, 3))
        for ci in range(n):
            mean[ci] = disp[self.core_clump == ci].mean(axis=0)
        per = np.repeat(mean[self.fruit_clump], len(self.fruit_sv), axis=0)
        return self.fruit["verts"] + per


BERRY_LEAF = oak.LEAF_RAMP
BILBERRY_LEAF = ["#011c10", "#01412b", "#036747", "#118952", "#55c77b"]
SAGE_LEAF = ["#213623", "#355316", "#5e7a4a", "#8aa878", "#c3e0b0"]
SUNFRUIT_LEAF = ["#01412b", "#017647", "#0d9e44", "#24c835", "#7ee728"]
THORN_LEAF = ["#151506", "#355316", "#6b7a2a", "#98a44f", "#c8d08a"]
SILVER_LEAF = ["#213623", "#3d5a48", "#6f8f80", "#9fbfb0", "#d8ece4"]

RED = ["#3b0a12", "#8a1a2b", "#c8243a", "#ff5a5f", "#ffc2c2"]
BLUE = ["#13112d", "#1a024e", "#3711a4", "#5d86fa", "#c2e4ff"]
PURPLE = ["#1a024e", "#5b2a86", "#9b59d0", "#d1b2f5", "#f1f1f8"]
ORANGE = ["#4d1b02", "#a44f08", "#fb992c", "#f9c36d", "#fff4d8"]
YELLOW = ["#4d1b02", "#a48a08", "#e6c01f", "#f9e36d", "#fff4d8"]
PINK = ["#3a0b3d", "#a1307a", "#ff6fc0", "#ffb3e6", "#ffffff"]
BUCKTHORN = ["#4d1b02", "#c0510a", "#ff8a1f", "#ffc06d", "#fff4d8"]

BANDS = [0.30, 0.46, 0.62, 0.80]

# name: how it is built (its real height, doubled), its colours, its biomes,
# and what it gives: the item, how many at a picking, how long (s) it takes
# to grow back
BUSHES = {
    "berry_bush": dict(build=lambda: Bush(20261111, 1.9, width=1.0, stems=7, fruit=60, fruit_r=0.055), leaf=BERRY_LEAF,
                       bark=oak.BARK_RAMP, fruit=RED, biomes=["plains", "river"],
                       forage=dict(item="wild_berries", count=[2, 4], regrow=240)),
    "bilberry_bush": dict(build=lambda: Bush(20261112, 1.1, width=1.4, stems=8, fruit=60, fruit_r=0.058,
                                             leaf=(0.07, 0.1), clump=0.26),
                          leaf=BILBERRY_LEAF, bark=oak.BARK_RAMP, fruit=BLUE, biomes=["mountains", "marsh"],
                          forage=dict(item="bilberries", count=[2, 4], regrow=240)),
    "sage_bush": dict(build=lambda: Bush(20261113, 1.2, width=1.2, stems=9, fruit=34, fruit_r=0.045,
                                         spikes=True, leaf=(0.1, 0.14), clump=0.24),
                      leaf=SAGE_LEAF, bark=oak.BARK_RAMP, fruit=PURPLE, biomes=["plains", "savannah"],
                      forage=dict(item="sage", count=[1, 3], regrow=300)),
    "sunfruit_bush": dict(build=lambda: Bush(20261114, 2.2, width=1.0, stems=6, fruit=16, fruit_r=0.12,
                                             leaf=(0.14, 0.2), clump=0.36),
                          leaf=SUNFRUIT_LEAF, bark=oak.BARK_RAMP, fruit=ORANGE, biomes=["jungle"],
                          forage=dict(item="sunfruit", count=[1, 2], regrow=360)),
    "thornberry_bush": dict(build=lambda: Bush(20261115, 1.7, width=1.2, stems=8, fruit=56, fruit_r=0.056,
                                               leaf=(0.06, 0.09), clump=0.28),
                            leaf=THORN_LEAF, bark=ts.DEAD_BARK, fruit=YELLOW, biomes=["savannah", "waste"],
                            forage=dict(item="thornberries", count=[2, 4], regrow=300)),
    "crystal_bloom": dict(build=lambda: Bush(20261116, 1.8, width=1.0, stems=6, fruit=22, fruit_r=0.075,
                                             spikes=True, leaf=(0.1, 0.15), clump=0.28),
                          leaf=ts.CRYSTAL_LEAF, bark=ts.CRYSTAL_BARK, fruit=PINK, biomes=["crystal"],
                          glow="#FF8AD8", forage=dict(item="crystal_bloom", count=[1, 2], regrow=420)),
    "sea_buckthorn": dict(build=lambda: Bush(20261117, 2.0, width=0.9, stems=7, fruit=70, fruit_r=0.052,
                                             leaf=(0.08, 0.12), clump=0.28),
                          leaf=SILVER_LEAF, bark=oak.BARK_RAMP, fruit=BUCKTHORN, biomes=["ocean"],
                          forage=dict(item="sea_buckthorn", count=[2, 4], regrow=300)),
}


# ================================================================== passes (Blender)

def passes(cache_root, names=None, threads=4):
    import bpy
    for name, spec in BUSHES.items():
        if names and name not in names:
            continue
        cache = os.path.join(cache_root, name)
        os.makedirs(cache, exist_ok=True)
        common.clear_scene()
        scene = bpy.context.scene
        bush = spec["build"]()
        x0, x1, top = bush.extents()
        print(f"[{name}] {len(bush.clumps)} clumps, {len(bush.leaf_centre)} leaves, {len(bush.fruit_c)} pickings; "
              f"x {x0:.2f}..{x1:.2f}, top {top:.2f} m as built", flush=True)
        bark = common.mesh_object("Bark", bush.bark["verts"], bush.bark["faces"], part=bush.bark["part"],
                                  tex=bush.bark["tex"], smooth=True, recalc=True)
        leaves = common.mesh_object("Leaves", bush.leaves["verts"], bush.leaves["faces"], part=bush.leaves["part"],
                                    tex=bush.leaves["tex"], snormal=bush.leaves["snormal"], smooth=False,
                                    recalc=False)
        cores = common.mesh_object("Cores", bush.cores["verts"], bush.cores["faces"], part=bush.cores["part"],
                                   tex=bush.cores["tex"], snormal=bush.cores["snormal"], smooth=True, recalc=True)
        fruit = common.mesh_object("Fruit", bush.fruit["verts"], bush.fruit["faces"],
                                   part=np.full(len(bush.fruit["faces"]), bush.fruit_part),
                                   snormal=bush.fruit["snormal"], smooth=True, recalc=True)
        common.SideCamera(scene, WORLD)
        common.render_setup(scene, RES * SUPER, threads=threads)
        mats = common.pass_materials(ao_distance=0.4)
        tmp = os.path.join(cache, "_render.exr")
        with open(os.path.join(cache, "parts.json"), "w") as fh:
            json.dump(dict(parts=bush.parts[1:], frames=FRAMES, top=float(top), x0=float(x0), x1=float(x1)), fh,
                      indent=1)
        for look in ("full", "picked"):
            fruit.hide_render = look == "picked"
            for f in range(FRAMES):
                out = os.path.join(cache, f"{look}_{f:02d}.npz")
                if os.path.exists(out):
                    continue
                b, lv, c, sn = bush.pose(f / FRAMES)
                leaves.data.attributes["snormal"].data.foreach_set("vector", sn.astype(np.float32).ravel())
                common.set_positions(bark, b)
                common.set_positions(leaves, lv)
                common.set_positions(cores, c)
                common.set_positions(fruit, bush.pose_fruit(c))
                p = common.render_passes(tmp, mats, ao=True, ao_samples=AO_SAMPLES)
                np.savez_compressed(out, **common.reduce(p, SUPER))
            print(f"[{name}] {look}: {FRAMES} frames", flush=True)


# ================================================================== draw (numpy, Pillow)

def draw(cache_root, out_root, preview=None, names=None):
    pal = common.Palette()
    shots = []
    for name, spec in BUSHES.items():
        if names and name not in names:
            continue
        cache = os.path.join(cache_root, name)
        with open(os.path.join(cache, "parts.json")) as fh:
            meta = json.load(fh)
        kinds = ["none"] + [p["kind"] for p in meta["parts"]]
        both = {}
        for look in ("full", "picked"):
            data = [dict(np.load(os.path.join(cache, f"{look}_{f:02d}.npz"))) for f in range(FRAMES)]
            if look == "full":
                ao_all = np.concatenate([d["ao"][d["part"] > 0] for d in data])
                ao_lo, ao_hi = np.percentile(ao_all, 3), np.percentile(ao_all, 97)
            both[look] = np.stack([oak.draw_frame(d, kinds, pal, ao_lo, ao_hi, leaf_ramp=spec["leaf"],
                                                  bark_ramp=spec["bark"], leaf_bands=BANDS,
                                                  fruit_ramp=spec["fruit"]) for d in data])
        world = WORLD / BUILD
        folder = os.path.join(out_root, name)
        common.write_sheet(both["full"], os.path.join(folder, "sheet.png"), pal)
        forage = dict(spec["forage"], picked=f"{name}_picked")
        common.write_profile(folder, kind="tuft", frameWidth=RES, frameHeight=RES, frames=FRAMES, fps=FPS,
                             frameWorldSize=world, radius=0, shadowRadius=round(0.28 * world, 3),
                             biomes=spec["biomes"], forage=forage,
                             **({"glow": spec["glow"]} if "glow" in spec else {}))
        pfolder = os.path.join(out_root, f"{name}_picked")
        common.write_sheet(both["picked"], os.path.join(pfolder, "sheet.png"), pal)
        common.write_profile(pfolder, kind="tuft", frameWidth=RES, frameHeight=RES, frames=FRAMES, fps=FPS,
                             frameWorldSize=world, radius=0, shadowRadius=round(0.28 * world, 3),
                             biomes=spec["biomes"], variantOf=name)
        shots += [both["full"][0], both["picked"][0]]
        print(f"[{name}] wrote {folder} and {pfolder}", flush=True)
        if preview:
            os.makedirs(preview, exist_ok=True)
            common.write_gif(both["full"], os.path.join(preview, f"{name}.gif"), FPS, scale=3)
    if preview and shots:
        common.preview_strip(shots, os.path.join(preview, "forage_bushes.png"), scale=3)


def main(argv):
    if len(argv) < 2 or argv[0] not in ("passes", "draw"):
        print(__doc__)
        return 2
    kw = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    pos = [a for a in argv[1:] if "=" not in a]
    names = kw["only"].split(",") if "only" in kw else None
    if argv[0] == "passes":
        passes(pos[0], names, threads=int(kw.get("threads", 4)))
    else:
        draw(pos[0], pos[1], kw.get("preview"), names)
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(main(argv))
