"""
More trees for Larson's Game, beside the oak: a pine, a birch and an autumn
tree, each modelled here in Blender from numpy geometry and drawn as an
animated cross sprite swaying in the wind, exactly as the oak is (see
oak_tree_sprites.py, whose model, wind rig and drawing they share).

    pine_tree     a tall Scots pine: a straight trunk, whorls of     5.7 m tall
                  near-level branches shortening towards the top,
                  each carrying flat pads of needles - a cone of
                  dark blue-green tiers, lit on their upper sides
    birch_tree    a silver birch: two slender white stems with       5.3 m tall
                  dark lenticel dashes and a black fissured foot,
                  ascending branches and an airy oval crown of
                  small yellow-green leaves hanging off their tips
    autumn_tree   a broadleaf in autumn colour: the oak's model      4.0 m tall
                  grown from another seed, smaller, its leaves
                  orange and gold

Two steps, like the oak's:

    passes   (needs Blender)  build each tree and render every frame of
                              its wind loop into a cache, one folder a tree
    draw     (numpy, Pillow)  draw the sheets from the cache

    /opt/bpy52/bin/python scenery/tree_species.py passes CACHE_DIR [only=pine_tree,birch_tree] [threads=4]
    /opt/bpy52/bin/python scenery/tree_species.py draw CACHE_DIR \\
        /path/to/Larsons-Game/assets/scenery [preview=scenery/previews]

What it writes (Larson's Game assets/scenery/, see its README): for each
tree a folder with sheet.png - 48 frames, 12 fps, a loop of 4 s - and
profile.json, kind "tree". The pine and the birch are taller than a square
frame holds, so their frames are 128 x 160 pixels (4.8 m across, 6 m up, at
the oak's 3.75 cm a pixel); the autumn tree's are the oak's 128 x 128.

The pine. The trunk tapers from 0.2 m to a point, with a small root flare and
four roots. From 1.15 m to just under the top, every 0.36 m, a whorl of five
or six branches (five towards the top) leaves it at evenly turned angles (each
whorl turned on from the last), drooping a little at the bottom and rising
towards the top, their length falling from 1.5 m to 0.2 m (so the outline is
a cone). Along each branch one to five pads: flattened clumps (squashed to
half their width) of needle cards round a hidden core, smallest towards the
trunk. A pad's
shading normal is mostly its own flattened round one, so its top is lit and
its underside dark - the tiers of a pine - with more of the whole cone's
outward normal blended in than the oak's clumps have.

The birch. A main stem curving gently and a thinner second one leaning away
from it, both with the birch bark "tex" (oak_tree_sprites.birch_marks): white,
with bands of short dark dashes round part of the stem and the black foot.
Branches leave the stems from 1.6 m up in a spiral, rising at 35 - 55
degrees, longest in the middle of the crown (an oval); a clump of small
leaves hangs off each tip and another off its middle, and one on each stem's
top. Drawn with the white bark ramp and its marks in a dark grey-brown.

The autumn tree. oak_tree_sprites.Tree from another seed, fitted to 4.0 m
tall and 3.6 m across; drawn with an orange-to-gold ramp.

The wind and the drawing are the oak's (oak_tree_sprites.Tree.pose and
draw_frame): every motion a whole number of cycles in the 48-frame loop, the
crown moving 2-3 pixels; cel bands from the light and the occlusion, a
one-pixel outline in each material's darkest colour round the silhouette and
where a clump passes in front of something well behind it. Every opaque pixel
is one of the game's 128 palette colours.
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
from oak_tree_sprites import Branch, catmull_rom, grow, unit        # noqa: E402

SUPER = 2
FRAMES = oak.FRAMES
FPS = oak.FPS
AO_SAMPLES = 24


# ================================================================== the models

class Species(oak.Tree):
    """A tree built by a species' own `grow_skeleton` (branches and clumps),
    then given the oak's leaves, cores and wind rig."""

    def __init__(self, seed, top):
        rng = np.random.default_rng(seed)
        self.top = top
        self.parts = [None]
        self.branches = []
        self.clumps = []
        self.grow_skeleton(rng)
        self._build_meshes(rng)
        self._build_rig(rng)

    def new_part(self, kind, name):
        self.parts.append(dict(kind=kind, name=name))
        return len(self.parts) - 1

    def add_clump(self, br, u, radius, squash, push=0.0, drop=0.0):
        p, d = br.at(u)
        c = p + d * radius * push + np.array([0, 0, -drop])
        cl = oak.Clump(c, radius, squash, br, u, self.new_part("leaf", f"clump{len(self.clumps)}"))
        self.clumps.append(cl)
        return cl

    def stem(self, rng, ctrl, radii_z, radii, part, rings, lobes, flare, pattern="grooves", grooves=7, seg=24):
        """A trunk: a curve through `ctrl`, its radius by height, a root flare
        of `lobes` lobes swelling it by `flare` at the ground."""
        pts = catmull_rom(np.array(ctrl, np.float64), rings)
        z = pts[:, 2]
        rad = np.interp(z, radii_z, radii)
        rad = rad * (1 + flare * np.exp(-np.maximum(z, 0) / 0.2))
        az = rng.uniform(0, 2 * math.pi) + np.arange(lobes) * 2 * math.pi / lobes + rng.uniform(-0.3, 0.3, lobes)

        def rmod(th, p):
            bumps = sum(np.exp(-((np.angle(np.exp(1j * (th - a)))) / 0.45) ** 2) for a in az)
            k = math.exp(-max(p[2], 0.0) / 0.28)
            return 1 + k * (0.35 * bumps - 0.12)

        br = Branch(pts, rad, part, seg=seg, kind="trunk", grooves=grooves, rmod=rmod, pattern=pattern)
        self.branches.append(br)
        return br, az

    def roots(self, rng, az, z0, length, r0, pattern="grooves"):
        for k, a in enumerate(az):
            pid = self.new_part("bark", f"root{k}")
            d = np.array([math.cos(a), math.sin(a), 0.0])
            L = rng.uniform(*length)
            p0 = np.array([0.0, 0.0, z0]) + d * 0.08
            ctrl = [p0, p0 + d * L * 0.4 + [0, 0, -0.07], p0 + d * L * 0.75 + [0, 0, -0.15], p0 + d * L + [0, 0, -0.28]]
            pts = catmull_rom(np.array(ctrl), 10)
            self.branches.append(Branch(pts, np.linspace(r0, 0.03, 10), pid, seg=8, kind="root", grooves=3,
                                        pattern=pattern))


class Pine(Species):
    LEAF_DENSITY = 1300
    LEAF_SIZE = (0.10, 0.15)
    LEAF_ASPECT = (0.16, 0.26)
    CORE = 0.78
    OUTWARD = 0.40

    def grow_skeleton(self, rng):
        top = self.top
        tid = self.new_part("bark", "trunk")
        trunk, az = self.stem(rng, [[0, 0, -0.3], [0.01, 0, 0.6], [0.04, 0.01, 1.8], [0.02, -0.01, 3.0],
                                    [-0.03, 0, 4.2], [0.0, 0.01, top - 0.15]],
                              [-0.3, 0.3, 1.2, 3.0, 4.6, top], [0.21, 0.19, 0.16, 0.11, 0.06, 0.012],
                              tid, rings=80, lobes=4, flare=0.45, grooves=8)
        self.roots(rng, az, 0.12, (0.3, 0.5), 0.09)
        z = trunk.pts[:, 2]
        z0, z1 = 1.15, top - 0.45
        n = int(round((z1 - z0) / 0.36)) + 1
        turn = rng.uniform(0, 2 * math.pi)
        for k in range(n):
            zk = z0 + (z1 - z0) * k / (n - 1) + rng.uniform(-0.04, 0.04)
            f = (top - zk) / (top - z0)                    # 1 at the lowest whorl, ~0 at the top
            L = 0.2 + 1.3 * f ** 0.85
            nb = 6 if f > 0.35 else 5
            pid = self.new_part("bark", f"whorl{k}")
            ua = float(np.interp(zk, z, np.linspace(0, 1, len(z))))
            p0, _ = trunk.at(ua)
            for j in range(nb):
                a = turn + j * 2 * math.pi / nb + rng.uniform(-0.3, 0.3)
                el = math.radians(-14 + 32 * (1 - f)) + rng.uniform(-0.08, 0.08)
                d0 = np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)])
                length = L * rng.uniform(0.85, 1.1)
                pts = grow(rng, p0, d0, length, up=0.16, wobble=0.15, nctrl=4, nring=8)
                br = Branch(pts, np.linspace(min(0.05, trunk.radius_at(ua) * 0.5), 0.012, len(pts)), pid,
                            parent=trunk, attach_u=ua, seg=6, grooves=2)
                self.branches.append(br)
                npad = 1 + int(length / 0.38)
                for i in range(npad):
                    u = 1.0 - i * 0.72 / max(npad - 1, 1) if npad > 1 else 1.0
                    r = (0.22 + 0.2 * f) * (1 - 0.3 * i / npad) * rng.uniform(0.9, 1.1)
                    self.add_clump(br, u, r, squash=0.5, push=0.3 if i == 0 else 0.0, drop=-0.03)
            turn += 2.39996 / 2
        # the leader's tip: a pointed pad on top and a round one under it
        self.add_clump(trunk, 1.0, 0.17, squash=1.7, push=0.2)
        self.add_clump(trunk, 0.955, 0.24, squash=0.8)


class Birch(Species):
    LEAF_DENSITY = 1500
    LEAF_SIZE = (0.07, 0.10)
    LEAF_ASPECT = (0.6, 0.8)
    CORE = 0.70
    OUTWARD = 0.30

    def grow_skeleton(self, rng):
        top = self.top
        mid = self.new_part("bark", "stem")
        main, az = self.stem(rng, [[0, 0, -0.3], [0.02, 0, 0.8], [0.09, 0.02, 2.0], [0.07, -0.02, 3.3],
                                   [0.13, 0, 4.4], [0.17, 0.02, top - 0.2]],
                             [-0.3, 0.4, 2.0, 3.5, 4.6, top], [0.15, 0.13, 0.105, 0.07, 0.04, 0.012],
                             mid, rings=150, lobes=3, flare=0.3, pattern="birch", seg=20)
        sid = self.new_part("bark", "stem2")
        second, _ = self.stem(rng, [[-0.05, -0.04, -0.3], [-0.16, -0.06, 0.6], [-0.42, -0.08, 1.9],
                                    [-0.62, -0.06, 3.1], [-0.74, -0.05, 3.95]],
                              [-0.3, 0.4, 2.0, 3.2, 3.95], [0.11, 0.095, 0.07, 0.04, 0.012],
                              sid, rings=120, lobes=2, flare=0.2, pattern="birch", seg=16)
        self.roots(rng, az, 0.1, (0.22, 0.38), 0.07, pattern="birch")
        turn = rng.uniform(0, 2 * math.pi)
        for st, z0, z1, scale in ((main, 1.6, top - 0.35, 1.0), (second, 2.0, 3.75, 0.8)):
            z = st.pts[:, 2]
            pid = self.new_part("bark", f"branches{len(self.parts)}")
            zk = z0
            while zk < z1:
                t = (zk - z0) / (z1 - z0)
                L = scale * (0.3 + 0.8 * math.sin(math.pi * min(0.92, 0.12 + t)) ** 0.8)
                ua = float(np.interp(zk, z, np.linspace(0, 1, len(z))))
                p0, _ = st.at(ua)
                for _ in range(1 if rng.uniform() < 0.5 else 2):
                    turn += 2.39996
                    a = turn
                    el = math.radians(rng.uniform(35, 55))
                    d0 = np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)])
                    length = L * rng.uniform(0.85, 1.1)
                    pts = grow(rng, p0, d0, length, up=0.1, wobble=0.3, nctrl=4, nring=8)
                    br = Branch(pts, np.linspace(min(0.035, st.radius_at(ua) * 0.5), 0.01, len(pts)), pid,
                                parent=st, attach_u=ua, seg=6, grooves=2, pattern="birch")
                    self.branches.append(br)
                    r = (0.2 + 0.2 * length) * rng.uniform(0.9, 1.1)
                    self.add_clump(br, 1.0, r, squash=0.72, push=0.1, drop=0.14)
                    if length > 0.5:
                        self.add_clump(br, rng.uniform(0.45, 0.6), r * 0.75, squash=0.72, drop=0.12)
                zk += rng.uniform(0.24, 0.34)
            self.add_clump(st, 1.0, 0.3 * scale, squash=1.0, push=0.2)


class Willow(Species):
    """A weeping willow: a short, thick, leaning trunk, limbs arching up and
    over from its crown under a low dome of leaves, and long thin strands of
    narrow leaves hanging straight down off them, longer towards each limb's
    tip - a curtain the light shows through."""
    LEAF_DENSITY = 1500
    LEAF_SIZE = (0.08, 0.12)
    LEAF_ASPECT = (0.2, 0.3)
    CORE = 0.7
    OUTWARD = 0.25

    def grow_skeleton(self, rng):
        tid = self.new_part("bark", "trunk")
        trunk, az = self.stem(rng, [[0, 0, -0.3], [0.03, 0, 0.8], [0.14, 0.02, 1.9], [0.18, 0.0, 2.9]],
                              [-0.3, 0.4, 1.8, 2.9], [0.27, 0.23, 0.19, 0.15], tid, rings=60, lobes=4, flare=0.5,
                              grooves=9)
        self.roots(rng, az, 0.12, (0.35, 0.6), 0.1)
        turn = rng.uniform(0, 2 * math.pi)
        nb = 8
        for j in range(nb):
            pid = self.new_part("bark", f"limb{j}")
            a = turn + j * 2 * math.pi / nb + rng.uniform(-0.2, 0.2)
            el = math.radians(rng.uniform(48, 66))
            d0 = np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)])
            ua = rng.uniform(0.82, 1.0)
            p0, _ = trunk.at(ua)
            length = rng.uniform(1.5, 1.85)
            pts = grow(rng, p0, d0, length, up=-0.75, wobble=0.08, nctrl=5, nring=12)
            br = Branch(pts, np.linspace(0.08, 0.018, len(pts)), pid, parent=trunk, attach_u=ua, seg=8, grooves=3)
            self.branches.append(br)
            # the dome over the limb's rise
            self.add_clump(br, 0.42, 0.34 * rng.uniform(0.9, 1.1), squash=0.6, drop=-0.06)
            # strands hanging off it: thin, long, their tops at the limb
            ns = 6
            for i in range(ns):
                u = min(1.0, 0.3 + 0.7 * i / (ns - 1) + rng.uniform(-0.04, 0.04))
                r = rng.uniform(0.085, 0.12)
                hang = rng.uniform(0.8, 1.2) * (0.8 + 0.9 * i / (ns - 1))
                sq = hang / (2 * r)
                cl = self.add_clump(br, u, r, squash=sq, drop=hang / 2 - 0.08)
                cl.fill = 1.6 * sq
        self.add_clump(trunk, 1.0, 0.55, squash=0.7, push=0.15)


class Palm(Species):
    """A coconut palm: a slender ringed trunk curving up out of the sand and
    a crown of long feathery fronds arching out and down, coconuts under
    them."""
    LEAF_DENSITY = 2400
    LEAF_SIZE = (0.10, 0.16)
    LEAF_ASPECT = (0.18, 0.26)
    CORE = 0.5
    OUTWARD = 0.2

    def grow_skeleton(self, rng):
        top = self.top
        tid = self.new_part("bark", "trunk")
        trunk, az = self.stem(rng, [[0, 0, -0.3], [0.04, 0, 1.0], [0.14, 0.02, 2.2], [0.3, 0, 3.4],
                                    [0.45, 0.0, top - 0.6]],
                              [-0.3, 0.5, 2.0, 3.5, top], [0.2, 0.15, 0.13, 0.12, 0.11], tid, rings=90, lobes=3,
                              flare=0.6, grooves=16)
        crown, _ = trunk.at(1.0)
        nf = 12
        turn = rng.uniform(0, 2 * math.pi)
        for j in range(nf):
            pid = self.new_part("bark", f"frond{j}")
            a = turn + j * 2 * math.pi / nf + rng.uniform(-0.2, 0.2)
            el = math.radians(rng.uniform(20, 60))
            d0 = np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)])
            length = rng.uniform(1.4, 1.8)
            pts = grow(rng, crown, d0, length, up=-1.0, wobble=0.04, nctrl=5, nring=14)
            br = Branch(pts, np.linspace(0.035, 0.008, len(pts)), pid, parent=trunk, attach_u=1.0, seg=5,
                        grooves=2)
            self.branches.append(br)
            for i in range(7):
                u = 0.16 + 0.84 * i / 6
                self.add_clump(br, u, 0.24 * (1 - 0.55 * i / 6), squash=0.32, drop=0.02)
        self.add_clump(trunk, 0.97, 0.22, squash=1.0)


class JungleTree(Species):
    """A jungle giant: a tall straight trunk on buttress roots, a few great
    limbs spreading at the top into a wide umbrella of dark leaves, lianas
    hanging from them."""
    LEAF_DENSITY = 1100
    LEAF_SIZE = (0.13, 0.19)
    LEAF_ASPECT = (0.5, 0.7)
    CORE = 0.8
    OUTWARD = 0.35

    def grow_skeleton(self, rng):
        top = self.top
        tid = self.new_part("bark", "trunk")
        h = top - 1.6
        trunk, az = self.stem(rng, [[0, 0, -0.3], [0.02, 0, 1.2], [0.0, 0.02, 2.6], [0.05, 0, h]],
                              [-0.3, 0.6, 2.5, h], [0.3, 0.24, 0.2, 0.16], tid, rings=90, lobes=5, flare=1.3,
                              grooves=10)
        self.roots(rng, az, 0.25, (0.5, 0.8), 0.13)
        turn = rng.uniform(0, 2 * math.pi)
        nb = 5
        for j in range(nb):
            pid = self.new_part("bark", f"limb{j}")
            a = turn + j * 2 * math.pi / nb + rng.uniform(-0.3, 0.3)
            el = math.radians(rng.uniform(25, 45))
            d0 = np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)])
            ua = rng.uniform(0.86, 1.0)
            p0, _ = trunk.at(ua)
            length = rng.uniform(1.3, 1.7)
            pts = grow(rng, p0, d0, length, up=0.1, wobble=0.15, nctrl=4, nring=10)
            br = Branch(pts, np.linspace(0.1, 0.03, len(pts)), pid, parent=trunk, attach_u=ua, seg=8, grooves=3)
            self.branches.append(br)
            self.add_clump(br, 1.0, rng.uniform(0.6, 0.75), squash=0.55, push=0.2)
            self.add_clump(br, 0.55, rng.uniform(0.45, 0.55), squash=0.6, drop=-0.15)
            # a liana: a thin hanging curtain under the limb
            if j % 2 == 0:
                self.add_clump(br, rng.uniform(0.6, 0.9), 0.12, squash=6.0, drop=0.9)
        self.add_clump(trunk, 1.0, 0.7, squash=0.6, push=0.3)


class Acacia(Species):
    """A savannah acacia: a short trunk forking into three leaning stems, a
    wide flat-topped crown of small leaves spread on top of them like a
    table."""
    LEAF_DENSITY = 1400
    LEAF_SIZE = (0.07, 0.10)
    LEAF_ASPECT = (0.5, 0.7)
    CORE = 0.7
    OUTWARD = 0.2

    def grow_skeleton(self, rng):
        top = self.top
        tid = self.new_part("bark", "trunk")
        trunk, az = self.stem(rng, [[0, 0, -0.3], [0.02, 0, 0.7], [0.0, 0.01, 1.4]],
                              [-0.3, 0.6, 1.4], [0.2, 0.17, 0.15], tid, rings=40, lobes=3, flare=0.4, grooves=8)
        self.roots(rng, az, 0.1, (0.25, 0.45), 0.08)
        turn = rng.uniform(0, 2 * math.pi)
        for j in range(3):
            pid = self.new_part("bark", f"stem{j}")
            a = turn + j * 2 * math.pi / 3 + rng.uniform(-0.3, 0.3)
            el = math.radians(rng.uniform(45, 60))
            d0 = np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)])
            p0, _ = trunk.at(1.0)
            length = (top - 1.75) / math.sin(el) * rng.uniform(0.95, 1.05)
            pts = grow(rng, p0, d0, length, up=0.05, wobble=0.18, nctrl=4, nring=10)
            br = Branch(pts, np.linspace(0.1, 0.035, len(pts)), pid, parent=trunk, attach_u=1.0, seg=8, grooves=3)
            self.branches.append(br)
            self.add_clump(br, 1.0, rng.uniform(0.7, 0.85), squash=0.3, drop=-0.1)
            # the crown spreads beyond the stem's tip, flat
            tip, d = br.at(1.0)
            for k in range(2):
                b = a + rng.uniform(-0.9, 0.9)
                q = tip + np.array([math.cos(b), math.sin(b), 0.0]) * rng.uniform(0.6, 0.9)
                twig = Branch(catmull_rom(np.array([tip, (tip + q) / 2 + [0, 0, 0.05], q]), 6),
                              np.linspace(0.03, 0.012, 6), pid, parent=br, attach_u=1.0, seg=5, grooves=2)
                self.branches.append(twig)
                self.add_clump(twig, 1.0, rng.uniform(0.5, 0.65), squash=0.28, drop=-0.06)


class DeadTree(Species):
    """A dead tree in the waste: a split, twisted grey trunk and bare crooked
    limbs, a last few withered leaves clinging to their tips."""
    LEAF_DENSITY = 900
    LEAF_SIZE = (0.06, 0.09)
    LEAF_ASPECT = (0.5, 0.7)
    CORE = 0.4
    OUTWARD = 0.2

    def grow_skeleton(self, rng):
        top = self.top
        tid = self.new_part("bark", "trunk")
        trunk, az = self.stem(rng, [[0, 0, -0.3], [0.05, 0, 0.8], [-0.08, 0.03, 1.7], [0.06, 0, 2.6],
                                    [0.0, 0.0, top - 0.5]],
                              [-0.3, 0.5, 1.7, 2.6, top - 0.5], [0.24, 0.2, 0.15, 0.1, 0.05], tid, rings=70,
                              lobes=4, flare=0.6, grooves=12)
        self.roots(rng, az, 0.12, (0.35, 0.6), 0.1)
        z = trunk.pts[:, 2]
        turn = rng.uniform(0, 2 * math.pi)
        for j, zk in enumerate(np.linspace(1.4, top - 0.6, 8)):
            pid = self.new_part("bark", f"limb{j}")
            turn += 2.39996
            ua = float(np.interp(zk, z, np.linspace(0, 1, len(z))))
            p0, _ = trunk.at(ua)
            el = math.radians(rng.uniform(20, 55))
            d0 = np.array([math.cos(el) * math.cos(turn), math.cos(el) * math.sin(turn), math.sin(el)])
            length = rng.uniform(1.1, 1.6) * (1.1 - 0.4 * j / 7)
            pts = grow(rng, p0, d0, length, up=0.25, wobble=0.9, nctrl=5, nring=10)
            br = Branch(pts, np.linspace(min(0.07, trunk.radius_at(ua) * 0.6), 0.012, len(pts)), pid,
                        parent=trunk, attach_u=ua, seg=7, grooves=3)
            self.branches.append(br)
            # a crooked twig off it
            p1, d1 = br.at(0.6)
            tw = grow(rng, p1, d1 + rng.normal(0, 0.8, 3), length * 0.45, up=0.3, wobble=1.0, nctrl=4, nring=6)
            self.branches.append(Branch(tw, np.linspace(0.025, 0.008, len(tw)), pid, parent=br, attach_u=0.6, seg=5,
                                        grooves=2))
            if j % 2 == 1:
                self.add_clump(br, 1.0, 0.11, squash=0.8)
        self.add_clump(trunk, 1.0, 0.1, squash=0.8)


# ================================================================== the species

PINE_LEAF = ["#001f21", "#01412b", "#036747", "#118952", "#55c77b"]
PINE_BARK = ["#231101", "#4d1b02", "#7c3c24", "#9d5e34", "#b56a40"]
BIRCH_LEAF = ["#213623", "#355316", "#7ea644", "#8edb7a", "#c3fec0"]
BIRCH_BARK = ["#41362f", "#909094", "#c2c4cd", "#f1f1f8", "#ffffff"]
BIRCH_MARKS = "#3e3631"
AUTUMN_LEAF = ["#4d1b02", "#a44f08", "#d9740d", "#fb992c", "#f9c36d"]
WILLOW_LEAF = ["#01412b", "#1a7961", "#2f9c75", "#55c77b", "#c3fec0"]
PALM_LEAF = ["#01412b", "#036747", "#0d9e44", "#7ea644", "#8edb7a"]
PALM_BARK = ["#41362f", "#64412b", "#98774a", "#bea777", "#e0be8f"]
JUNGLE_LEAF = ["#011c10", "#01412b", "#017647", "#0d9e44", "#55c77b"]
JUNGLE_BARK = ["#231c18", "#41362f", "#665d56", "#918780", "#b8a28c"]
ACACIA_LEAF = ["#151506", "#355316", "#7ea644", "#8edb7a", "#e6ffce"]
ACACIA_BARK = ["#231101", "#4d1b02", "#6d361a", "#884d2d", "#b56a40"]
DEAD_LEAF = ["#231101", "#4d1b02", "#7d5129", "#98774a", "#bea777"]
DEAD_BARK = ["#171618", "#41362f", "#665d56", "#918780", "#b8a28c"]
SNOW_PINE_LEAF = ["#001f21", "#01412b", "#1a7961", "#c2c4cd", "#f1f1f8"]
CRYSTAL_LEAF = ["#1a024e", "#3711a4", "#5d86fa", "#92b9ff", "#c3fec0"]
CRYSTAL_BARK = ["#13112d", "#636092", "#948bd1", "#d1b2f5", "#f1f1f8"]

SPECIES = {
    "pine_tree": dict(build=lambda: Pine(20261029, 5.5), size=(128, 160), world=4.8, ao=0.5,
                      leaf=PINE_LEAF, bark=PINE_BARK, bands=[0.30, 0.47, 0.63, 0.82], marks=None,
                      radius=0.25, shadow=1.3),
    "birch_tree": dict(build=lambda: Birch(20261030, 5.3), size=(128, 160), world=4.8, ao=0.5,
                       leaf=BIRCH_LEAF, bark=BIRCH_BARK, bands=[0.34, 0.50, 0.66, 0.85], marks=BIRCH_MARKS,
                       radius=0.2, shadow=1.2),
    "autumn_tree": dict(build=lambda: oak.fitted_tree(seed=20261031, top=4.0, width=3.6), size=(128, 128),
                        world=4.8, ao=0.6, leaf=AUTUMN_LEAF, bark=oak.BARK_RAMP,
                        bands=[0.30, 0.46, 0.62, 0.80], marks=None, radius=0.3, shadow=1.5),
    # ------------------------------------------------------------ the biomes'
    "willow_tree": dict(build=lambda: Willow(20261101, 4.2), size=(128, 128), world=4.8, ao=0.6,
                        leaf=WILLOW_LEAF, bark=oak.BARK_RAMP, bands=[0.30, 0.46, 0.62, 0.80], marks=None,
                        radius=0.3, shadow=1.6, biomes=["marsh", "river"]),
    "palm_tree": dict(build=lambda: Palm(20261102, 5.4), size=(128, 160), world=4.8, ao=0.5,
                      leaf=PALM_LEAF, bark=PALM_BARK, bands=[0.30, 0.46, 0.62, 0.80], marks=None,
                      radius=0.2, shadow=1.2, biomes=["ocean", "jungle"]),
    "jungle_tree": dict(build=lambda: JungleTree(20261103, 6.6), size=(128, 192), world=4.8, ao=0.6,
                        leaf=JUNGLE_LEAF, bark=JUNGLE_BARK, bands=[0.32, 0.48, 0.64, 0.82], marks=None,
                        radius=0.35, shadow=1.8, biomes=["jungle"]),
    "acacia_tree": dict(build=lambda: Acacia(20261104, 3.9), size=(160, 128), world=6.0, ao=0.5,
                        leaf=ACACIA_LEAF, bark=ACACIA_BARK, bands=[0.30, 0.46, 0.62, 0.80], marks=None,
                        radius=0.22, shadow=1.7, biomes=["savannah"]),
    "dead_tree": dict(build=lambda: DeadTree(20261105, 4.5), size=(128, 160), world=4.8, ao=0.4,
                      leaf=DEAD_LEAF, bark=DEAD_BARK, bands=[0.30, 0.46, 0.62, 0.80], marks=None,
                      radius=0.25, shadow=1.0, biomes=["waste"]),
    "snowy_pine": dict(build=lambda: Pine(20261106, 5.3), size=(128, 160), world=4.8, ao=0.5,
                       leaf=SNOW_PINE_LEAF, bark=PINE_BARK, bands=[0.30, 0.47, 0.63, 0.82], marks=None,
                       radius=0.25, shadow=1.3, biomes=["mountains"]),
    "crystal_tree": dict(build=lambda: Birch(20261107, 4.8), size=(128, 160), world=4.8, ao=0.5,
                         leaf=CRYSTAL_LEAF, bark=CRYSTAL_BARK, bands=[0.34, 0.50, 0.66, 0.85], marks="#3711a4",
                         radius=0.2, shadow=1.2, biomes=["crystal"], glow="#9CB8FF"),
    # ------------------------------------------------------------ as tall as the buildings
    "great_oak": dict(build=lambda: fitted_oak(grand(oak.Tree, 2.3), 20261109, 4.4, 4.0), size=(288, 288),
                      world=10.8, ao=1.2, leaf=oak.LEAF_RAMP, bark=oak.BARK_RAMP, bands=[0.30, 0.46, 0.62, 0.80],
                      marks=None, radius=0.65, shadow=3.6),
    "tall_pine": dict(build=lambda: grand(Pine, 2.3)(20261110, 5.5), size=(272, 368), world=10.2, ao=1.1,
                      leaf=PINE_LEAF, bark=PINE_BARK, bands=[0.30, 0.47, 0.63, 0.82], marks=None,
                      radius=0.5, shadow=3.0),
    "tall_birch": dict(build=lambda: grand(Birch, 2.0)(20261111, 5.3), size=(192, 304), world=7.2, ao=1.0,
                       leaf=BIRCH_LEAF, bark=BIRCH_BARK, bands=[0.34, 0.50, 0.66, 0.85], marks=BIRCH_MARKS,
                       radius=0.35, shadow=2.4),
}


# ================================================================== the tall trees

def grand(base, scale):
    """`base` (a tree's class) grown `scale` times as big - its wood, its
    clumps, its height - for a tree as tall as the buildings round it, drawn
    at the same 3.75 cm a pixel as every other tree (not the small one
    blown up). Its leaves are a little bigger and there are more of them
    (as many as `scale` times; each sqrt(scale) times as long), so its
    crown is as full as the small one's without a million leaves."""

    class Grand(base):
        LEAF_DENSITY = base.LEAF_DENSITY / scale
        LEAF_SIZE = tuple(x * scale ** 0.5 for x in base.LEAF_SIZE)

        def _build_meshes(self, rng):
            for br in self.branches:
                br.pts = br.pts * scale
                br.radii = br.radii * scale
                br.s = oak.arclength(br.pts)
                br.length = br.s[-1]
            for cl in self.clumps:
                cl.c = cl.c * scale
                cl.r = cl.r * scale
            self.top = self.top * scale
            super()._build_meshes(rng)

    Grand.__name__ = "Grand" + base.__name__
    return Grand


def fitted_oak(cls, seed, top, width):
    """An oak (oak_tree_sprites.fitted_tree) from `seed`, of class `cls`."""
    sx = sz = 1.0
    for _ in range(4):
        tr = oak.Tree(seed, sx, sz, top)
        x0, x1, t = tr.extents()
        sx *= 1 + ((width / (x1 - x0)) - 1) * 1.4
        sz *= 1 + (((top - oak.FORK_Z) / (t - oak.FORK_Z)) - 1) * 1.25
    return cls(seed, sx, sz, top)


# ================================================================== passes (Blender)

def passes(cache_root, names=None, threads=4, frames=None):
    import bpy
    for name, sp in SPECIES.items():
        if names and name not in names:
            continue
        cache = os.path.join(cache_root, name)
        os.makedirs(cache, exist_ok=True)
        common.clear_scene()
        scene = bpy.context.scene
        tree = sp["build"]()
        x0, x1, top = tree.extents()
        w, h = sp["size"]
        print(f"[{name}] {len(tree.clumps)} clumps, {len(tree.leaf_centre)} leaves, "
              f"{len(tree.bark['faces'])} bark faces; crown x {x0:.2f}..{x1:.2f}, top {top:.2f} m", flush=True)
        bark = common.mesh_object("Bark", tree.bark["verts"], tree.bark["faces"], part=tree.bark["part"],
                                  tex=tree.bark["tex"], smooth=True, recalc=True)
        leaves = common.mesh_object("Leaves", tree.leaves["verts"], tree.leaves["faces"],
                                    part=tree.leaves["part"], tex=tree.leaves["tex"],
                                    snormal=tree.leaves["snormal"], smooth=False, recalc=False)
        cores = common.mesh_object("Cores", tree.cores["verts"], tree.cores["faces"], part=tree.cores["part"],
                                   tex=tree.cores["tex"], snormal=tree.cores["snormal"], smooth=True, recalc=True)
        world_h = sp["world"] * h / w
        common.SideCamera(scene, sp["world"], world_h)
        common.render_setup(scene, w * SUPER, threads=threads, res_y=h * SUPER)
        mats = common.pass_materials(ao_distance=sp["ao"])
        tmp = os.path.join(cache, "_render.exr")
        with open(os.path.join(cache, "parts.json"), "w") as fh:
            json.dump(dict(parts=tree.parts[1:], frames=FRAMES, top=float(top), x0=float(x0), x1=float(x1)), fh,
                      indent=1)
        for f in range(FRAMES) if frames is None else frames:
            out = os.path.join(cache, f"frame_{f:02d}.npz")
            if os.path.exists(out):
                continue
            b, lv, c, sn = tree.pose(f / FRAMES)
            leaves.data.attributes["snormal"].data.foreach_set("vector", sn.astype(np.float32).ravel())
            common.set_positions(bark, b)
            common.set_positions(leaves, lv)
            common.set_positions(cores, c)
            p = common.render_passes(tmp, mats, ao=True, ao_samples=AO_SAMPLES)
            np.savez_compressed(out, **common.reduce(p, SUPER))
            print(f"[{name}] frame {f}", flush=True)


# ================================================================== draw (numpy, Pillow)

def draw(cache_root, out_root, preview=None, names=None):
    pal = common.Palette()
    for name, sp in SPECIES.items():
        if names and name not in names:
            continue
        meta, kinds, data = oak.load(os.path.join(cache_root, name))
        ao_all = np.concatenate([d["ao"][d["part"] > 0] for d in data])
        ao_lo, ao_hi = np.percentile(ao_all, 3), np.percentile(ao_all, 97)
        frames = np.stack([oak.draw_frame(d, kinds, pal, ao_lo, ao_hi, leaf_ramp=sp["leaf"], bark_ramp=sp["bark"],
                                          leaf_bands=sp["bands"], marks=sp["marks"]) for d in data])
        w, h = sp["size"]
        folder = os.path.join(out_root, name)
        common.write_sheet(frames, os.path.join(folder, "sheet.png"), pal)
        common.write_profile(folder, kind="tree", frameWidth=w, frameHeight=h, frames=FRAMES, fps=FPS,
                             frameWorldSize=sp["world"], radius=sp["radius"], shadowRadius=sp["shadow"],
                             **({"biomes": sp["biomes"]} if "biomes" in sp else {}),
                             **({"glow": sp["glow"]} if "glow" in sp else {}))
        if preview:
            os.makedirs(preview, exist_ok=True)
            common.write_gif(frames, os.path.join(preview, f"{name}.gif"), FPS, scale=2)
        cov = frames[..., 3] == 255
        cols, rows = cov.any(axis=1), cov.any(axis=2)
        left = min(np.argmax(c) for c in cols)
        right = max(len(c) - 1 - np.argmax(c[::-1]) for c in cols)
        top = min(np.argmax(r) for r in rows)
        print(f"[{name}] wrote {folder}: margins left {left} px, right {w - 1 - right} px, top {top} px", flush=True)
    if preview:
        trees_preview(out_root, preview)


def trees_preview(out_root, preview):
    """Every tree's first frame side by side on the ground, at the same scale
    (the oak's pixels are the same size as these), for the README."""
    from PIL import Image
    shots = []
    for name in ["oak_tree"] + list(SPECIES):
        sheet = os.path.join(out_root, name, "sheet.png")
        prof = os.path.join(out_root, name, "profile.json")
        if not os.path.exists(sheet):
            continue
        with open(prof) as fh:
            p = json.load(fh)
        im = np.array(Image.open(sheet).convert("RGBA"))[:p["frameHeight"], :p["frameWidth"]]
        shots.append(im)
    hmax = max(s.shape[0] for s in shots)
    row = [np.concatenate([np.zeros((hmax - s.shape[0],) + s.shape[1:], np.uint8), s]) for s in shots]
    common.preview_strip(row, os.path.join(preview, "trees.png"), scale=2)


def main(argv):
    if len(argv) < 2 or argv[0] not in ("passes", "draw"):
        print(__doc__)
        return 2
    kw = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    pos = [a for a in argv[1:] if "=" not in a]
    names = kw["only"].split(",") if "only" in kw else None
    if argv[0] == "passes":
        frames = [int(x) for x in kw["frames"].split(",")] if "frames" in kw else None
        passes(pos[0], names, threads=int(kw.get("threads", 4)), frames=frames)
    else:
        draw(pos[0], pos[1], kw.get("preview"), names)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
