"""
Where the makings of things are gathered in Larson's Game, and where ore is
smelted: an iron vein, a copper vein (green with calamine), a coal seam, a
crystal cluster, a sand bank, a clay bank, fallen logs with an axe in the
stump, a patch of flax in flower, a pine tapped for its resin - each with
its worked-out look beside it ({key}_spent: the ore picked off, the logs
gone, the flax cut, the bucket empty) that the game shows until it comes
back - and the smelting furnace the ore, the sand and the clay go into.

Built as buildings.py builds its own (the same kit, the same parts coloured
and patterned in the game), registered beside them: run buildings.py as
always and these are made too.

    python buildings/buildings.py mesh /path/to/Larsons-Game/assets/buildings only=iron_vein,iron_vein_spent,...

The game places them as a "Gathering spot" of the kind (level/StoryTypes)
and a "Furnace" (the smelter); the worked-out looks are hidden from the
editor's shelves.
"""

import math

import numpy as np

import kit
from kit import T, Rz, Rx, Ry, box, cbox
from buildings import Furniture, register, pipe


class Gathered(Furniture):
    """A place something is gathered: its own model, and the same worked out ({key}_spent)."""
    mesh_only = True
    shelf = "clutter"
    spent = False


def boulder(x, y, r, h, seed, squash=1.0, seg=7):
    """A faceted rock: rings of stone narrowing up, every corner pushed in or out a little, the top tilted.
    Its side faces are kept on the mesh (.faces: centre, outward normal, height 0 - 1) for ore to be set in."""
    rnd = np.random.RandomState(seed)
    rings = [(0.0, 0.92), (0.28, 1.0), (0.6, 0.84), (0.85, 0.55), (1.0, 0.18)]
    phase = rnd.uniform(0, 1)
    tilt = rnd.uniform(-0.12, 0.12, size=2)
    pts = []
    for z, k in rings:
        ring = []
        for i in range(seg):
            a = 2 * math.pi * i / seg + phase + rnd.uniform(-0.18, 0.18)
            rr = r * k * rnd.uniform(0.8, 1.14)
            zz = z * h * rnd.uniform(0.9, 1.08) if 0 < z < 1 else z * h
            ring.append((x + rr * math.cos(a) + tilt[0] * zz, y + rr * math.sin(a) * squash + tilt[1] * zz, zz))
        pts.append(ring)
    m = kit.Mesh()
    m.faces = []
    for lo, hi in zip(pts, pts[1:]):
        for i in range(seg):
            j = (i + 1) % seg
            for tri in ((lo[i], lo[j], hi[j]), (lo[i], hi[j], hi[i])):
                m.poly(list(tri))
                a, b, c = (np.array(v, float) for v in tri)
                n = np.cross(b - a, c - a)
                ln = np.linalg.norm(n)
                if ln > 1e-9:
                    centre = (a + b + c) / 3
                    m.faces.append((centre, n / ln, centre[2] / max(h, 1e-6)))
    m.poly(pts[-1])
    m.poly(list(reversed(pts[0])))
    return m


def nugget(r):
    """A lump of ore: a stone of ten faces, a little longer than it is wide."""
    m = kit.Mesh()
    m.add(kit.cone(0, 0, r, 0, r * 1.1, seg=5, bottom=False))
    m.add(kit.cone(0, 0, r, 0, -r * 0.8, seg=5, bottom=False))
    return m


def facing(n):
    """A turn that takes up (0, 0, 1) to the direction n."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    yaw = math.degrees(math.atan2(n[1], n[0]))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, n[2]))))
    return Rz(yaw) @ Ry(tilt)


def studs(b, part, rock, n, seed, size=(0.04, 0.07), band=(0.12, 0.85), sink=0.35, flat=False):
    """Lumps of ore set into a rock's faces (a boulder()'s), at heights within band - half sunk into it."""
    rnd = np.random.RandomState(seed)
    faces = [f for f in rock.faces if band[0] <= f[2] <= band[1] and f[1][2] > -0.3]
    if not faces:
        return
    for i in rnd.choice(len(faces), size=min(n, len(faces)), replace=False):
        centre, normal, _ = faces[i]
        s = rnd.uniform(*size)
        at = centre - normal * s * sink
        shape = cbox(0, 0, 0, s * 2.4, s * 1.6, s * 0.5) if flat else nugget(s)
        b.add(part, shape.moved(T(*at) @ facing(normal) @ Rz(rnd.uniform(0, 180))))


# ------------------------------------------------------------------ the veins and the seam

class Vein(Gathered):
    rock = "#6e6a66"
    ore, ore_label, ore_tex = "#9a5232", "Iron ore", "smooth"
    ore2 = None
    seed = 11

    def seam(self, big, small):
        """The ore in the rock."""
        studs(self, "ore", big, 18, self.seed + 9, size=(0.055, 0.09))
        studs(self, "ore", small, 5, self.seed + 10, size=(0.045, 0.065))
        if self.ore2:
            studs(self, "ore2", big, 8, self.seed + 12, size=(0.045, 0.07))

    def build(self):
        self.part("rock", "Rock", self.rock, "fieldstone")
        self.part("ore", self.ore_label, self.ore, self.ore_tex)
        if self.ore2:
            self.part("ore2", self.ore2[1], self.ore2[0], "smooth")
        big = boulder(0, 0, 0.66, 0.85, self.seed, squash=0.85)
        small = boulder(0.55, 0.25, 0.32, 0.45, self.seed + 1)
        self.add("rock", big)
        self.add("rock", small)
        self.add("rock", boulder(-0.5, 0.3, 0.26, 0.32, self.seed + 2))
        if self.spent:
            # worked out: the lumps picked off, chips and dust at its foot
            rnd = np.random.RandomState(self.seed + 5)
            for i in range(9):
                a, d = rnd.uniform(0, 2 * math.pi), rnd.uniform(0.6, 0.85)
                self.add("rock", cbox(0, 0, 0.02, 0.06, 0.05, 0.04).moved(
                    T(d * math.cos(a), d * math.sin(a), 0) @ Rz(rnd.uniform(0, 90))))
            studs(self, "ore", big, 2, self.seed + 9, size=(0.025, 0.035))
        else:
            self.seam(big, small)
        self.footprint = [["circle", 0, 0, 0.62], ["circle", 0.55, 0.25, 0.3]]


@register
class IronVein(Vein):
    key, label = "iron_vein", "Iron vein"


@register
class IronVeinSpent(IronVein):
    key, label, shelf, spent = "iron_vein_spent", "Iron vein (worked out)", "hidden", True


@register
class CopperVein(Vein):
    key, label = "copper_vein", "Copper vein"
    rock = "#74706a"
    ore, ore_label, ore_tex = "#c87533", "Copper ore", "metal"
    ore2 = ("#4a9a7a", "Calamine and verdigris")
    seed = 23


@register
class CopperVeinSpent(CopperVein):
    key, label, shelf, spent = "copper_vein_spent", "Copper vein (worked out)", "hidden", True


@register
class CoalSeam(Vein):
    key, label = "coal_seam", "Coal seam"
    rock = "#8a8478"
    ore, ore_label, ore_tex = "#262428", "Coal", "smooth"
    seed = 37

    def seam(self, big, small):
        # the seam: a black band of flat slabs round the rock, and lumps above and below it
        studs(self, "ore", big, 26, self.seed + 9, size=(0.05, 0.08), band=(0.35, 0.6), sink=0.1, flat=True)
        studs(self, "ore", big, 8, self.seed + 10, size=(0.035, 0.05))
        studs(self, "ore", small, 4, self.seed + 11, size=(0.03, 0.045))


@register
class CoalSeamSpent(CoalSeam):
    key, label, shelf, spent = "coal_seam_spent", "Coal seam (worked out)", "hidden", True


# ------------------------------------------------------------------ crystal

@register
class CrystalCluster(Gathered):
    key, label = "crystal_cluster", "Crystal cluster"

    def build(self):
        self.part("rock", "Rock", "#5e5866", "fieldstone")
        self.part("crystal", "Crystal", "#8ad8f0", "smooth", glow="always")
        self.part("crystal2", "Deeper crystal", "#b27ae8", "smooth", glow="always")
        self.add("rock", boulder(0, 0, 0.55, 0.38, 51, squash=0.9))
        rnd = np.random.RandomState(53)
        n = 9
        for i in range(n):
            a = i * 2 * math.pi / n + rnd.uniform(-0.25, 0.25)
            d = 0.0 if i == 0 else rnd.uniform(0.12, 0.38)
            x, y = d * math.cos(a), d * math.sin(a) * 0.9
            r = rnd.uniform(0.06, 0.11) * (1.5 if i == 0 else 1.0)
            h = rnd.uniform(0.35, 0.75) * (1.6 if i == 0 else 1.0)
            if self.spent:
                h = rnd.uniform(0.05, 0.1)                              # broken off: stubs
            lean = 0 if i == 0 else rnd.uniform(12, 38)
            to = T(x, y, 0.22) @ Rz(math.degrees(a) - 90) @ Rx(-lean)
            part = "crystal2" if i % 3 == 2 else "crystal"
            self.add(part, kit.cylinder(0, 0, r, r, 0, h, seg=6, top=self.spent).moved(to))
            if not self.spent:
                self.add(part, kit.cone(0, 0, r, h, r * 2.0, seg=6, bottom=False).moved(to))
        self.footprint = [["circle", 0, 0, 0.55]]


@register
class CrystalClusterSpent(CrystalCluster):
    key, label, shelf, spent = "crystal_cluster_spent", "Crystal cluster (worked out)", "hidden", True


# ------------------------------------------------------------------ sand and clay

class Bank(Gathered):
    """A low bank of something dug: a mound, a spade stood in it, a few stones; worked out, a hollow."""
    soil, soil_label, soil_tex = "#d8c08a", "Sand", "smooth"
    wet = "#b8a070"
    seed = 61

    def build(self):
        self.part("soil", self.soil_label, self.soil, self.soil_tex)
        self.part("wet", "Dug face", self.wet, "smooth")
        self.part("stones", "Stones", "#8a867e", "fieldstone")
        self.part("spade", "Spade", "#5a5a60", "metal")
        self.part("handle", "Handle", "#8a6038", "timber")
        h = 0.22 if self.spent else 0.48
        rnd = np.random.RandomState(self.seed)
        for k, (r0, r1, z0, z1) in enumerate(((1.0, 0.86, 0, 0.3), (0.86, 0.55, 0.3, 0.75), (0.55, 0.15, 0.75, 1.0))):
            self.add("soil", kit.cylinder(0, 0, r0 * 0.95, r1 * 0.95, z0 * h, z1 * h, seg=11, top=k == 2,
                                          bottom=k == 0, phase=0.2).moved(np.diag([1.25, 1, 1, 1])))
        if self.spent:
            # a hollow dug into it, darker
            self.add("wet", kit.cylinder(0.15, -0.2, 0.42, 0.3, h * 0.95, h * 1.0, seg=10).moved(
                np.diag([1.1, 1, 1, 1])))
        else:
            self.add("wet", kit.cylinder(0.45, -0.55, 0.32, 0.24, 0.0, h * 0.7, seg=8, top=True, bottom=False,
                                         phase=0.4).moved(np.diag([1, 0.45, 1, 1])))
            # the spade, stood in it
            M = T(-0.3, 0.1, h * 0.75) @ Rx(12) @ Rz(25)
            self.add("spade", box(-0.1, 0.1, -0.012, 0.012, -0.22, 0.04).moved(M))
            self.add("handle", kit.cylinder(0, 0, 0.022, 0.022, 0.04, 0.85, seg=6).moved(M))
            self.add("handle", box(-0.08, 0.08, -0.02, 0.02, 0.83, 0.87).moved(M))
        for i in range(5):
            a, d = rnd.uniform(0, 2 * math.pi), rnd.uniform(0.95, 1.15)
            self.add("stones", boulder(d * math.cos(a) * 1.2, d * math.sin(a), rnd.uniform(0.06, 0.12),
                                       rnd.uniform(0.05, 0.1), self.seed + i))
        self.footprint = [["box", 0, 0, 2.2, 1.8]] if not self.spent else []


@register
class SandBank(Bank):
    key, label = "sand_bank", "Sand bank"


@register
class SandBankSpent(SandBank):
    key, label, shelf, spent = "sand_bank_spent", "Sand bank (dug out)", "hidden", True


@register
class ClayBank(Bank):
    key, label = "clay_bank", "Clay bank"
    soil, soil_label = "#b06a44", "Clay"
    wet = "#7a4430"
    seed = 67


@register
class ClayBankSpent(ClayBank):
    key, label, shelf, spent = "clay_bank_spent", "Clay bank (dug out)", "hidden", True


# ------------------------------------------------------------------ timber

@register
class LogPile(Gathered):
    key, label = "log_pile", "Fallen logs"

    def build(self):
        self.part("bark", "Bark", "#5e4430", "logs")
        self.part("ends", "Cut ends", "#d0a868", "smooth")
        self.part("axe", "Axe head", "#6a6a72", "metal")
        self.part("handle", "Axe handle", "#8a6038", "timber")
        self.part("chips", "Chips", "#c8a070", "smooth")
        # the stump the logs were cut from
        self.add("bark", kit.cylinder(0.9, 0.2, 0.3, 0.26, 0, 0.42, seg=10))
        self.add("ends", kit.cylinder(0.9, 0.2, 0.26, 0.26, 0.42, 0.425, seg=10))
        if not self.spent:
            for i, (y, z, L) in enumerate(((-0.25, 0.17, 1.9), (0.12, 0.17, 1.7), (-0.06, 0.48, 1.6))):
                M = T(-0.25, y, z) @ Ry(90)
                self.add("bark", kit.cylinder(0, 0, 0.17, 0.17, -L / 2, L / 2, seg=9, top=False, bottom=False).moved(M))
                for e in (-L / 2, L / 2):
                    self.add("ends", kit.cylinder(0, 0, 0.16, 0.16, e - 0.004, e + 0.004, seg=9).moved(M))
            # the axe, bitten into the stump
            M = T(0.9, 0.2, 0.42) @ Rz(30) @ Ry(-35)
            self.add("axe", box(-0.13, 0.02, -0.012, 0.012, -0.06, 0.06).moved(M))
            self.add("handle", kit.cylinder(0, 0, 0.02, 0.02, 0, 0.62, seg=6).moved(M @ T(0.0, 0, 0) @ Ry(90)))
        rnd = np.random.RandomState(71)
        for i in range(12 if self.spent else 7):
            a, d = rnd.uniform(0, 2 * math.pi), rnd.uniform(0.2, 0.6)
            self.add("chips", cbox(0, 0, 0.01, 0.07, 0.03, 0.015).moved(
                T(0.9 + d * math.cos(a), 0.2 + d * math.sin(a), 0) @ Rz(rnd.uniform(0, 180))))
        self.footprint = [["circle", 0.9, 0.2, 0.3]] + ([["box", -0.25, -0.05, 1.9, 0.75]] if not self.spent else [])


@register
class LogPileSpent(LogPile):
    key, label, shelf, spent = "log_pile_spent", "Fallen logs (cut and carried off)", "hidden", True


# ------------------------------------------------------------------ flax

@register
class FlaxPatch(Gathered):
    key, label = "flax_patch", "Flax in flower"

    def build(self):
        self.part("stalks", "Stalks", "#8aa84a", "smooth")
        self.part("flowers", "Flowers", "#6a8ae8", "smooth")
        self.part("earth", "Earth", "#6a4a32", "smooth")
        self.add("earth", kit.cylinder(0, 0, 0.95, 0.9, 0, 0.04, seg=12).moved(np.diag([1.2, 1, 1, 1])))
        rnd = np.random.RandomState(83)
        for i in range(70):
            a, d = rnd.uniform(0, 2 * math.pi), math.sqrt(rnd.uniform(0, 1)) * 0.85
            x, y = d * math.cos(a) * 1.2, d * math.sin(a)
            h = rnd.uniform(0.08, 0.14) if self.spent else rnd.uniform(0.55, 0.85)
            lean = rnd.uniform(0, 12)
            M = T(x, y, 0.03) @ Rz(rnd.uniform(0, 360)) @ Rx(lean)
            self.add("stalks", box(-0.008, 0.008, -0.008, 0.008, 0, h).moved(M))
            if not self.spent and i % 2 == 0:
                self.add("flowers", kit.cylinder(0, 0, 0.035, 0.045, h, h + 0.02, seg=5).moved(M))
        self.footprint = []


@register
class FlaxPatchSpent(FlaxPatch):
    key, label, shelf, spent = "flax_patch_spent", "Flax (cut)", "hidden", True


# ------------------------------------------------------------------ resin

@register
class ResinPine(Gathered):
    key, label = "resin_pine", "Pine tapped for resin"

    def build(self):
        self.part("bark", "Bark", "#5a4232", "logs")
        self.part("blaze", "Cut bark", "#d8b070", "smooth")
        self.part("resin", "Resin", "#d08a2a", "smooth")
        self.part("tin", "Spout and pail", "#9a9aa2", "metal")
        # a pine's trunk, its top lopped off, the bark cut away in a blaze where it bleeds
        self.add("bark", kit.cylinder(0, 0, 0.32, 0.22, 0, 2.2, seg=10))
        self.add("bark", kit.cylinder(0, 0, 0.42, 0.32, 0, 0.18, seg=10))
        self.add("blaze", box(-0.16, 0.16, -0.31, -0.24, 0.45, 1.25))
        for z in (0.55, 0.75, 0.95, 1.15):                                  # the herringbone cuts
            for s in (-1, 1):
                self.add("resin", box(-0.13, 0.0, -0.315, -0.3, -0.012, 0.012).moved(T(0, 0, z) @ Ry(s * 25)))
        self.add("tin", box(-0.05, 0.05, -0.42, -0.3, 0.42, 0.44))           # the spout
        self.add("tin", kit.cylinder(0, -0.5, 0.1, 0.12, 0.12, 0.34, seg=10, top=False))
        self.add("tin", kit.cylinder(0, -0.3, 0.035, 0.035, 0.0, 0.42, seg=6))  # the pail's peg
        if not self.spent:
            self.add("resin", kit.cylinder(0, -0.5, 0.11, 0.11, 0.25, 0.3, seg=10, bottom=False))
            self.add("resin", box(-0.015, 0.015, -0.32, -0.3, 0.44, 0.9))   # a run down the blaze
        self.footprint = [["circle", 0, 0, 0.36]]


@register
class ResinPineSpent(ResinPine):
    key, label, shelf, spent = "resin_pine_spent", "Pine tapped for resin (pail empty)", "hidden", True


# ------------------------------------------------------------------ the smelter

@register
class Smelter(Furniture):
    """A smelting furnace: a squat tower of fieldstone and brick, a glowing mouth with a crucible in it,
    a chimney, a leather bellows and a pile of coal beside it."""
    key, label = "smelter", "Smelting furnace"
    mesh_only = True

    def build(self):
        self.part("stone", "Stone", "#7e7a74", "fieldstone")
        self.part("brick", "Firebrick", "#9a4a32", "brick")
        self.part("iron", "Iron", "#3a3a40", "metal")
        self.part("fire", "Fire", "#f08a30", "smooth", glow="always")
        self.part("bellows", "Bellows", "#7a4e2e", "woven")
        self.part("wood", "Wood", "#6a4a2a", "boards")
        self.part("coal", "Coal", "#262428", "smooth")
        # the body: wide at the foot, narrowing to the chimney
        self.add("stone", kit.cylinder(0, 0, 0.78, 0.7, 0.0, 0.9, seg=10))
        self.add("stone", kit.cylinder(0, 0, 0.7, 0.5, 0.9, 1.6, seg=10))
        self.add("brick", kit.cylinder(0, 0, 0.32, 0.28, 1.6, 2.6, seg=8))
        self.add("brick", kit.cylinder(0, 0, 0.36, 0.36, 2.6, 2.7, seg=8))
        self.add("iron", kit.cylinder(0, 0, 0.72, 0.72, 0.88, 0.94, seg=10, top=False, bottom=False))
        # the mouth: an arch of firebrick, the fire inside, an iron door hinged open beside it
        self.add("brick", box(-0.34, 0.34, -0.82, -0.62, 0.12, 0.7))
        self.add("fire", box(-0.22, 0.22, -0.83, -0.8, 0.2, 0.58))
        self.add("iron", box(0.36, 0.42, -0.98, -0.7, 0.18, 0.62))
        self.add("iron", kit.cylinder(0, -0.6, 0.13, 0.15, 0.2, 0.42, seg=8).moved(T(0, -0.12, 0)))   # the crucible
        # the bellows on its stand, its pipe into the side
        self.add("wood", box(0.75, 1.25, -0.25, 0.25, 0.0, 0.35))
        self.add("bellows", box(0.8, 1.22, -0.2, 0.2, 0.35, 0.52))
        self.add("wood", box(0.78, 1.25, -0.22, 0.22, 0.52, 0.56))
        pipe(self, "iron", [(0.8, 0, 0.45), (0.7, 0, 0.45), (0.62, 0, 0.5)], r=0.04)
        # coal heaped by the door
        rnd = np.random.RandomState(97)
        for i in range(10):
            a, d = rnd.uniform(-0.6, 0.6), rnd.uniform(0.0, 0.25)
            x, y = -0.75 + d * math.cos(a), -0.75 + d * math.sin(a)
            self.add("coal", cbox(0, 0, 0.04 + 0.03 * (i % 3), 0.09, 0.08, 0.07).moved(T(x, y, 0) @ Rz(rnd.uniform(0, 45))))
        self.footprint = [["circle", 0, 0, 0.78], ["box", 1.0, 0, 0.5, 0.5]]
