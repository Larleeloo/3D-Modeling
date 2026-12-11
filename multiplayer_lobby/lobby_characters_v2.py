"""
The multiplayer lobby's two people, made from Larson's v2 models
(feminine_model_v2/ and masculine_model_v2/), exported as one glTF binary
each for the game (Larsons-Multiplayer-Game's assets/models/lobby_<body>.glb).

What goes in, for each body:

  * the v2 body, its rig (Mixamo bones and the face's) and its 25 lobby
    animations, as Larson made them. The body is cut into cells so that the
    game can leave out the skin that clothes cover: body_head (the head and
    neck, which a player looking through their own eyes does not see) and
    body, each in cells (body~3, body_head~2 ...) where a garment starts to
    cover it;
  * the face's shapes as the v2 models carry them, morph targets the game
    blends in: eye shapes (EyeShape_*), mouths (Mouth_*), eyebrows
    (Brow_*), noses (Nose_*), chins (Jaw_*) and ears (Ear_*), five of each
    beside the model's own;
  * the eyes in every colour the wardrobe offers (eyes_<colour>): the v2
    eyeballs with an iris painted the way the v2 models paint theirs (their
    own six colours among them); the lashes, teeth and tongue, drawn with
    the head (body_head~lashes ...); the eyebrows (brows, in their own
    colour);
  * the five facial hair styles (facialhair_stubble, _shortbeard,
    _longbeard, _mustache, _goatee), in their own colour;
  * the v2 hair (hair_longpart on the feminine body, hair_shortpart on the
    masculine, with its hairline wisps hair_<style>~wisps) and the v2
    underwear (feminine: undertop_bralette and underwear_fittedbriefs;
    masculine: underwear_boxerbriefs);
  * the earlier wardrobe - every hairstyle, hat, pair of glasses, piece of
    jewellery, top, undershirt, bottoms, underwear, socks and shoes that
    lobby_characters.py made for the generic models - moved onto the v2
    skeleton as it is (Retarget): each piece goes where its bones went,
    stretched as the bones are longer or shorter and as the v2 body is
    thicker or thinner round them, and what lay on the skin keeps to the v2
    skin (as far off it, pushed out where the v2 body is fuller, its folds
    eased out); hats, glasses, earrings, watches and shoes move whole. Not
    made again for the v2 body, so it does not quite fit it yet (it is to be
    remade for the v2 models later).

Every material that takes one of the player's colours says which (its
custom property "tint"), and each cosmetic has its own: hair, brows,
facialhair, hat, glasses, earrings, necklace, wrist, shirt, undertop,
pants, underwear, socks, shoes (and the skin; the glowing clothes'
<slot>_glow and the light-up soles' lights_l / lights_r as before). The
textures those materials use are made neutral (their mean divided out) so
that the colour picked is the colour seen.

In:  <body>_model_v2/<body>_model_v2.glb (Larson's export) and
     multiplayer_lobby/export/v1/lobby_<body>.glb (lobby_characters.py's
     characters, for their wardrobe).
Out: multiplayer_lobby/export/lobby_<body>.glb, and beside it a .blend of it
     (when run with Blender as a Python module).

Run (Python 3 with numpy, Pillow and Blender as a module - mathutils' BVH
trees find what the clothes cover):
    python lobby_characters_v2.py [feminine|masculine|both] [out_dir] [--no-blend]
"""

import io
import json
import os
import struct
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import glb_finish as GF  # noqa: E402

EXPORT = os.path.join(HERE, "export")
V1 = os.path.join(EXPORT, "v1")


def v2_file(body):
    return os.path.join(REPO, f"{body}_model_v2", f"{body}_model_v2.glb")


def v2_textures(body):
    return os.path.join(REPO, f"{body}_model_v2", "textures")


def log(*a):
    print("[lobby v2]", *a, flush=True)


# ================================================================== what the game calls things
# the v2 models' own pieces, by the names the game's wardrobe gives them
HAIR = {"feminine": "longpart", "masculine": "shortpart"}
UNDERWEAR = {"feminine": {"Base_Bralette": "undertop_bralette", "Base_Briefs": "underwear_fittedbriefs"},
             "masculine": {"Base_Boxers": "underwear_boxerbriefs"}}
FACIAL_HAIR = {"FacialHair_01_Stubble": "stubble", "FacialHair_02_ShortBeard": "shortbeard",
               "FacialHair_03_LongBeard": "longbeard", "FacialHair_04_Mustache": "mustache",
               "FacialHair_05_Goatee": "goatee"}
ALWAYS = {"Eyelashes": "body_head~lashes", "Teeth_Upper": "body_head~teeth", "Teeth_Lower": "body_head~teeth2",
          "Tongue": "body_head~tongue"}

# the earlier wardrobe: what is moved over (the earlier body and face are not)
KEEP_SLOTS = ("hair", "hat", "glasses", "earrings", "necklace", "wrist", "shirt", "undertop", "pants",
              "underwear", "socks", "shoes")
# the garments that hide the skin under them (the rest - hair, hats, glasses, jewellery - hide nothing)
COVERING = ("shirt", "undertop", "pants", "underwear", "socks", "shoes")
SHEER = ("shirt_mesh", "pants_mesh")

# texture levels (linear means) the tinted textures are brought to, as the earlier wardrobe has them
HAIR_LEVEL = 0.374          # the earlier hair texture's
BROW_LEVEL = GF.BROW_LEVEL  # 0.55
CLOTH_LEVEL = 0.733         # the jersey's (the earlier underwear)
SKIN_LEVEL = GF.SKIN_LEVEL  # 0.68, the game's Avatar.SKIN_LEVEL
AO_STRENGTH = 0.55          # how much of the baked ambient occlusion goes into the skin's colour
IRIS_SIZE = 256

# The eye colours (the game's Cosmetics.EYE_COLOURS, in this order): key, and the iris painted as the
# v2 models paint theirs (v2 lib/uv_and_sculpt.py): inner, middle, outer, limbal ring, lower glow
# (sRGB, 0..1), and the pupil. The v2 models' own six are the first two, honeyblonde, emerald,
# sapphire and silver.
EYE_COLOURS = [
    ("hazel", (0.42, 0.26, 0.11), (0.25, 0.16, 0.085), (0.125, 0.090, 0.058), (0.045, 0.032, 0.024),
     (0.14, 0.10, 0.04), "round"),
    ("brown", (0.22, 0.12, 0.065), (0.125, 0.072, 0.044), (0.068, 0.042, 0.030), (0.028, 0.020, 0.018),
     (0.08, 0.045, 0.025), "round"),
    ("black", (0.10, 0.085, 0.075), (0.060, 0.052, 0.048), (0.036, 0.032, 0.030), (0.014, 0.013, 0.012),
     (0.035, 0.028, 0.022), "round"),
    ("auburn", (0.55, 0.25, 0.10), (0.36, 0.14, 0.06), (0.18, 0.07, 0.035), (0.06, 0.025, 0.015),
     (0.18, 0.07, 0.03), "round"),
    ("copper", (0.72, 0.42, 0.16), (0.54, 0.27, 0.09), (0.29, 0.12, 0.05), (0.09, 0.04, 0.02),
     (0.26, 0.12, 0.04), "round"),
    ("honeyblonde", (0.62, 0.42, 0.12), (0.44, 0.27, 0.075), (0.24, 0.14, 0.045), (0.078, 0.046, 0.024),
     (0.22, 0.14, 0.04), "round"),
    ("emerald", (0.44, 0.38, 0.14), (0.14, 0.38, 0.22), (0.070, 0.21, 0.13), (0.028, 0.082, 0.055),
     (0.09, 0.18, 0.08), "round"),
    ("mint", (0.66, 0.88, 0.74), (0.40, 0.74, 0.60), (0.19, 0.46, 0.37), (0.06, 0.15, 0.12),
     (0.20, 0.30, 0.25), "round"),
    ("greenombre", (0.78, 0.72, 0.20), (0.22, 0.56, 0.26), (0.05, 0.26, 0.26), (0.02, 0.08, 0.08),
     (0.16, 0.20, 0.05), "round"),
    ("sapphire", (0.32, 0.54, 0.72), (0.14, 0.34, 0.58), (0.075, 0.18, 0.36), (0.032, 0.068, 0.145),
     (0.08, 0.16, 0.24), "round"),
    ("iceblue", (0.80, 0.91, 0.98), (0.56, 0.76, 0.92), (0.30, 0.48, 0.68), (0.10, 0.16, 0.25),
     (0.20, 0.28, 0.35), "round"),
    ("royalblue", (0.32, 0.46, 0.96), (0.12, 0.25, 0.80), (0.05, 0.10, 0.45), (0.02, 0.03, 0.15),
     (0.10, 0.15, 0.35), "round"),
    ("electricblue", (0.40, 0.96, 1.00), (0.10, 0.66, 1.00), (0.05, 0.30, 0.75), (0.02, 0.10, 0.30),
     (0.20, 0.50, 0.60), "round"),
    ("violetombre", (0.86, 0.56, 0.96), (0.56, 0.26, 0.86), (0.20, 0.08, 0.45), (0.07, 0.03, 0.15),
     (0.25, 0.12, 0.35), "round"),
    ("pink", (0.98, 0.70, 0.83), (0.90, 0.43, 0.66), (0.55, 0.18, 0.38), (0.18, 0.05, 0.12),
     (0.30, 0.15, 0.22), "round"),
    ("cherryred", (0.95, 0.32, 0.26), (0.76, 0.08, 0.10), (0.40, 0.02, 0.05), (0.12, 0.01, 0.02),
     (0.30, 0.05, 0.05), "round"),
    ("amberslit", (0.98, 0.76, 0.22), (0.88, 0.52, 0.08), (0.55, 0.28, 0.04), (0.18, 0.08, 0.02),
     (0.32, 0.20, 0.05), "slit"),
    ("silver", (0.50, 0.54, 0.58), (0.31, 0.36, 0.42), (0.18, 0.22, 0.27), (0.068, 0.082, 0.105),
     (0.13, 0.15, 0.18), "round"),
    ("platinum", (0.90, 0.92, 0.95), (0.76, 0.79, 0.84), (0.56, 0.59, 0.65), (0.20, 0.22, 0.26),
     (0.25, 0.26, 0.28), "round"),
]

# the bones each canonical frame is made on: a bone, and the bone whose head gives its direction
CHAIN = {"Hips": "Spine", "Spine": "Spine1", "Spine1": "Spine2", "Spine2": "Neck", "Neck": "Head",
         "Head": "HeadTop_End"}
for _s in ("Left", "Right"):
    CHAIN.update({f"{_s}Shoulder": f"{_s}Arm", f"{_s}Arm": f"{_s}ForeArm", f"{_s}ForeArm": f"{_s}Hand",
                  f"{_s}Hand": f"{_s}HandMiddle1", f"{_s}UpLeg": f"{_s}Leg", f"{_s}Leg": f"{_s}Foot",
                  f"{_s}Foot": f"{_s}ToeBase", f"{_s}ToeBase": f"{_s}Toe_End"})
    for _f in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        for _k in (1, 2, 3):
            CHAIN[f"{_s}Hand{_f}{_k}"] = f"{_s}Hand{_f}{_k + 1}"


def short(name):
    return name.split(":")[-1]


def item(part):
    """A part's item: its name up to a ~ or an @ (the game's Cosmetics.item)."""
    i, j = part.find("~"), part.find("@")
    k = i if j < 0 else j if i < 0 else min(i, j)
    return part if k < 0 else part[:k]


def slot_of(part):
    it = item(part)
    if it in ("body", "body_head"):
        return it
    return it.split("_")[0]


# ================================================================== matrices
def quat_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def local_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    m[:3, :3] = quat_mat(n.get("rotation", [0, 0, 0, 1])) @ np.diag(n.get("scale", [1, 1, 1]))
    m[:3, 3] = n.get("translation", [0, 0, 0])
    return m


def world_matrices(js):
    nodes = js["nodes"]
    out = [None] * len(nodes)

    def walk(i, parent):
        out[i] = parent @ local_matrix(nodes[i])
        for c in nodes[i].get("children", []):
            walk(c, out[i])

    for r in js["scenes"][js.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    return [m if m is not None else np.eye(4) for m in out]


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ================================================================== reading
class Prim:
    """One primitive, in the rig's rest pose and world space (metres, y up)."""

    def __init__(self, pos, nrm, uv, joints, weights, idx, material, targets=None, names=None):
        self.pos, self.nrm, self.uv = pos, nrm, uv
        self.joints, self.weights, self.idx = joints, weights, idx
        self.material = material
        self.targets = targets or []        # [(dpos, dnrm)]
        self.names = names or []            # the targets' names

    def subset(self, tris):
        """The triangles tris (a boolean mask or indices) with only the vertices they use; targets that move
        none of those vertices are left out."""
        idx = self.idx[tris]
        used, inv = np.unique(idx.reshape(-1), return_inverse=True)
        p = Prim(self.pos[used], self.nrm[used], None if self.uv is None else self.uv[used],
                 self.joints[used], self.weights[used], inv.reshape(-1, 3), self.material)
        for (dp, dn), nm in zip(self.targets, self.names):
            if np.abs(dp[used]).max(initial=0) > 1e-7 or (dn is not None and np.abs(dn[used]).max(initial=0) > 1e-6):
                p.targets.append((dp[used], None if dn is None else dn[used]))
                p.names.append(nm)
        return p

    @staticmethod
    def join(prims):
        """Several primitives as one (their targets, matched by name, side by side)."""
        off, idx = 0, []
        for p in prims:
            idx.append(p.idx + off)
            off += len(p.pos)
        out = Prim(np.concatenate([p.pos for p in prims]), np.concatenate([p.nrm for p in prims]),
                   np.concatenate([p.uv for p in prims]), np.concatenate([p.joints for p in prims]),
                   np.concatenate([p.weights for p in prims]), np.concatenate(idx), prims[0].material)
        names = []
        for p in prims:
            for n in p.names:
                if n not in names:
                    names.append(n)
        for n in names:
            dps, dns = [], []
            for p in prims:
                if n in p.names:
                    dp, dn = p.targets[p.names.index(n)]
                    dps.append(dp)
                    dns.append(dn if dn is not None else np.zeros_like(dp))
                else:
                    dps.append(np.zeros_like(p.pos))
                    dns.append(np.zeros_like(p.pos))
            out.targets.append((np.concatenate(dps), np.concatenate(dns)))
            out.names.append(n)
        return out


class Model:
    """A skinned glTF character as read: its rig at rest and its parts (each node's primitives)."""

    def __init__(self, path):
        self.path = path
        self.g = GF.Glb(path)
        js = self.g.js
        self.W = world_matrices(js)
        skin = js["skins"][0]
        self.joint_nodes = list(skin["joints"])
        self.names = [js["nodes"][j]["name"] for j in self.joint_nodes]
        self.index = {n: i for i, n in enumerate(self.names)}
        ibm = self.g.accessor(skin["inverseBindMatrices"]).astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)
        self.K = np.stack([self.W[j] @ ibm[k] for k, j in enumerate(self.joint_nodes)])   # skinning at rest
        self.at = {n: self.W[j][:3, 3].copy() for n, j in zip(self.names, self.joint_nodes)}
        parent_node = {}
        for i, n in enumerate(js["nodes"]):
            for c in n.get("children", []):
                parent_node[c] = i
        joint_set = set(self.joint_nodes)
        self.parent = {}
        for n, j in zip(self.names, self.joint_nodes):
            p = parent_node.get(j)
            self.parent[n] = js["nodes"][p]["name"] if p in joint_set else None
        # the body's own axes at rest (the earlier rig lies on its back: its up is not the world's)
        feet = (self.bone("LeftToeBase") + self.bone("RightToeBase")) / 2
        self.up = unit(self.bone("HeadTop_End") - feet)
        lr = self.bone("LeftArm") - self.bone("RightArm")
        self.left = unit(lr - self.up * lr.dot(self.up))
        self.fwd = unit(np.cross(self.left, self.up))
        self.parts = []                      # (node name, Prim, node extras)
        for i, n in enumerate(js["nodes"]):
            if "mesh" not in n:
                continue
            mesh = js["meshes"][n["mesh"]]
            names = mesh.get("extras", {}).get("targetNames", [])
            for p in mesh["primitives"]:
                self.parts.append((n.get("name") or mesh.get("name", ""), self.read(p, names), n.get("extras", {})))

    def bone(self, s):
        n = s if s in self.at else "mixamorig:" + s
        return self.at[n].copy()

    def has(self, s):
        return s in self.at or "mixamorig:" + s in self.at

    def read(self, p, names):
        g, a = self.g, p["attributes"]
        pos = g.accessor(a["POSITION"]).astype(np.float64)
        nrm = g.accessor(a["NORMAL"]).astype(np.float64) if "NORMAL" in a else np.tile([0.0, 1.0, 0.0], (len(pos), 1))
        uv = g.accessor(a["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in a else np.zeros((len(pos), 2))
        joints = g.accessor(a["JOINTS_0"]).astype(np.int64)
        weights = g.accessor(a["WEIGHTS_0"]).astype(np.float64)
        weights /= np.maximum(weights.sum(1, keepdims=True), 1e-12)
        idx = g.accessor(p["indices"]).astype(np.int64).reshape(-1, 3)
        # to world space at rest (both models are at rest where they were bound, but do it right anyway)
        M = np.einsum("vk,vkij->vij", weights, self.K[joints])
        wpos = np.einsum("vij,vj->vi", M[:, :3, :3], pos) + M[:, :3, 3]
        wnrm = unit(np.einsum("vij,vj->vi", M[:, :3, :3], nrm))
        targets = []
        for t in p.get("targets", []):
            dp = np.einsum("vij,vj->vi", M[:, :3, :3], g.accessor(t["POSITION"]).astype(np.float64))
            dn = np.einsum("vij,vj->vi", M[:, :3, :3], g.accessor(t["NORMAL"]).astype(np.float64)) \
                if "NORMAL" in t else None
            targets.append((dp, dn))
        tnames = list(names[:len(targets)]) + [f"target_{k}" for k in range(len(names), len(targets))]
        return Prim(wpos, wnrm, uv, joints, weights, idx, p.get("material"), targets, tnames)

    def fit_bone(self, name):
        """The bone of CHAIN a joint moves with: itself, or the nearest above it."""
        n = name
        while n is not None:
            if short(n) in CHAIN and self.has(short(n)):
                return short(n)
            n = self.parent.get(n)
        return "Hips"


# ================================================================== the earlier wardrobe onto the v2 rig
# the bones down the middle: their frames are the body's own axes (the earlier rig's head bone leans
# forward and the v2 rig's stands straight, but neither head does)
CENTRAL = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head")
# the parts of the body a garment's point may lie against: the trunk and head, each arm, each leg
REGION = {b: "trunk" for b in CENTRAL + ("LeftShoulder", "RightShoulder")}
for _b, _c in CHAIN.items():
    if _b not in REGION:
        _s = "l" if _b.startswith("Left") else "r"
        REGION[_b] = ("leg_" if any(k in _b for k in ("UpLeg", "Leg", "Foot", "Toe")) else "arm_") + _s
NEAR, FAR = 0.03, 0.08      # a point this close to the skin keeps to it; this far, it moves with the bones


class Surface:
    """A body's skin for finding the point of it nearest to another, region by region (so that a sleeve
    finds the arm under it, never the side of the chest)."""

    def __init__(self, model, prims):
        from mathutils.bvhtree import BVHTree
        self.P = np.concatenate([p.pos for p in prims])
        self.N = unit(np.concatenate([p.nrm for p in prims]))
        off, idx, regions = 0, [], []
        fit = [model.fit_bone(n) for n in model.names]
        for p in prims:
            idx.append(p.idx + off)
            off += len(p.pos)
            best = p.joints[np.arange(len(p.pos)), p.weights.argmax(1)]
            regions.append(np.array([REGION.get(fit[j], "trunk") for j in best]))
        self.I = np.concatenate(idx)
        vreg = np.concatenate(regions)
        treg = vreg[self.I[:, 0]]
        self.trees, self.tris = {}, {}
        verts = [tuple(v) for v in self.P]
        for r in set(REGION.values()):
            sel = np.nonzero(treg == r)[0]
            if len(sel):
                self.tris[r] = sel
                self.trees[r] = BVHTree.FromPolygons(verts, [tuple(t) for t in self.I[sel]], all_triangles=True)

    def nearest(self, pts, regions):
        """For each point, the nearest point of the skin in its region: where it is, its triangle and its
        barycentric coordinates there, and the skin's (smooth) normal there."""
        from mathutils import Vector
        loc = np.zeros_like(pts)
        tri = np.zeros(len(pts), dtype=np.int64)
        for k, (p, r) in enumerate(zip(pts, regions)):
            r = r if r in self.trees else "trunk"
            hit = self.trees[r].find_nearest(Vector(p))
            loc[k] = hit[0]
            tri[k] = self.tris[r][hit[2]]
        a, b, c = (self.P[self.I[tri, i]] for i in range(3))
        v0, v1, v2 = b - a, c - a, loc - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-18)
        v = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
        w = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
        u = np.clip(1 - v - w, 0, 1)
        bary = np.stack([u, v, w], 1)
        bary /= np.maximum(bary.sum(1, keepdims=True), 1e-12)
        return loc, tri, bary, unit(self.at(self.N, tri, bary))

    def at(self, arr, tri, bary):
        """arr (a value at each of the skin's vertices) at points given by triangle and barycentrics."""
        return sum(bary[:, i, None] * arr[self.I[tri, i]] for i in range(3))


def turn(a, b):
    """The rotations (3x3 each) that take unit vectors a to unit vectors b the shortest way."""
    v = np.cross(a, b)
    c = (a * b).sum(1)
    k = 1.0 / np.maximum(1.0 + c, 1e-6)
    vx = np.zeros((len(a), 3, 3))
    vx[:, 0, 1], vx[:, 0, 2], vx[:, 1, 0] = -v[:, 2], v[:, 1], v[:, 2]
    vx[:, 1, 2], vx[:, 2, 0], vx[:, 2, 1] = -v[:, 0], -v[:, 1], v[:, 0]
    R = np.eye(3)[None] + vx + np.einsum("vij,vjk->vik", vx, vx) * k[:, None, None]
    R[c < -0.999] = np.eye(3)
    return R


class Retarget:
    """The earlier wardrobe onto the v2 body. First the bones: for each bone of CHAIN, where the earlier
    rig's space round it goes in the v2 rig's - its frame (the bone's direction and the body's front; the
    body's own axes for the bones down the middle) to the v2 bone's, stretched along the bone as the v2
    bone is longer and across it as the v2 body is thicker round it (the vertices of the two bodies that
    each bone moves most, compared). Then the skin: a point of a garment near the earlier body keeps to
    the v2 body - it goes where the earlier skin under it goes, as far off the v2 skin, turned as the skin
    turns; a point further off (a hat's brim, a ponytail) goes with the bones, shifted as the skin it is
    nearest is."""

    MIN_VERTS = 40

    def __init__(self, old, old_body, new, new_body):
        self.old, self.new = old, new
        self.M = {}             # bone -> 4x4 (old world -> new world)
        self.L = {}             # bone -> 3x3 (for normals: the inverse transpose of the linear part)
        stats_o = self.body_stats(old, old_body)
        stats_n = self.body_stats(new, new_body)
        self.report = []
        for b, c in CHAIN.items():
            if not (old.has(b) and old.has(c) and new.has(b) and new.has(c)):
                continue
            so, sn = stats_o.get(b), stats_n.get(b)
            if b in CENTRAL:
                Co, Cn = self.frame(old.up, old.fwd), self.frame(new.up, new.fwd)
            else:
                do, dn = old.bone(c) - old.bone(b), new.bone(c) - new.bone(b)
                yo, yn = unit(do), unit(dn)
                along = max(abs(yo.dot(old.fwd)), abs(yn.dot(new.fwd)))
                ref_o, ref_n = (old.fwd, new.fwd) if along < 0.75 else (old.up, new.up)
                Co, Cn = self.frame(yo, ref_o), self.frame(yn, ref_n)
            k = np.ones(3)
            if b not in CENTRAL:
                k[1] = np.clip(np.linalg.norm(new.bone(c) - new.bone(b))
                               / max(np.linalg.norm(old.bone(c) - old.bone(b)), 1e-9), 0.6, 1.6)
            co, cn = np.zeros(3), np.zeros(3)
            if so is not None and sn is not None:
                lo = (so - old.bone(b)) @ Co
                ln = (sn - new.bone(b)) @ Cn
                axes = (0, 1, 2) if b in CENTRAL else (0, 2)
                for a in axes:
                    if b == "Head":
                        # the head by its extent: the earlier face has many more vertices than the v2
                        # face, so their middles would put the earlier head 4 cm back, and its hair
                        (o0, o1), (n0, n1) = np.percentile(lo[:, a], [1, 99]), np.percentile(ln[:, a], [1, 99])
                        co[a], cn[a] = (o0 + o1) / 2, (n0 + n1) / 2
                        k[a] = np.clip((n1 - n0) / max(o1 - o0, 1e-6), 0.7, 1.4)
                        continue
                    co[a], cn[a] = lo[:, a].mean(), ln[:, a].mean()
                    k[a] = np.clip(ln[:, a].std() / max(lo[:, a].std(), 1e-6), 0.7, 1.4)
            S = np.diag(k)
            M = np.eye(4)
            A = Cn @ S @ Co.T
            M[:3, :3] = A
            # p' = hn + Cn (S (Co^T (p - ho) - co) + cn)
            M[:3, 3] = new.bone(b) + Cn @ (cn - S @ co) - A @ old.bone(b)
            self.M[b] = M
            self.L[b] = Cn @ np.diag(1 / k) @ Co.T
            self.report.append(f"{b}: x{k[0]:.2f} / along x{k[1]:.2f} / x{k[2]:.2f}")
        self.skin_old = Surface(old, old_body)
        self.skin_new = Surface(new, new_body)
        # where each vertex of the earlier body goes on the v2 body (by its bones, then onto the v2 skin
        # nearest that), and the v2 skin's normal there; smoothed along the earlier body, so that the skin
        # moves as a whole, without the jumps of the nearest points
        body = Prim.join(old_body) if len(old_body) > 1 else old_body[0]
        M = self.blend(body)
        guess = np.einsum("vij,vj->vi", M[:, :3, :3], body.pos) + M[:, :3, 3]
        t, _, _, n_new = self.skin_new.nearest(guess, self.regions(body))
        # (what is smoothed is only how far the bones' guess is off the v2 skin: smoothing the whole move
        # would shrink the body as smoothing a mesh does)
        smooth = guess + smooth_field(old_body, t - guess, passes=SKIN_SMOOTHING)
        # (then onto the v2 skin nearest that: the smoothing leaves the skin of the head, where the bones'
        # guess is furthest off, up to a centimetre over the v2 skin, and the hair with it)
        t, _, _, n_new = self.skin_new.nearest(smooth, self.regions(body))
        self.skin_shift = t - body.pos
        self.skin_normal = unit(smooth_field(old_body, n_new, passes=SKIN_SMOOTHING))

    def blend(self, p):
        """The bones' maps (4x4) blended at each of prim p's vertices, by its weights."""
        fit = [self.old.fit_bone(n) for n in self.old.names]
        eye = np.eye(4)
        Ms = np.stack([self.M.get(fit[j], self.M.get("Hips", eye)) for j in range(len(self.old.names))])
        return np.einsum("vk,vkij->vij", p.weights, Ms[p.joints])

    def regions(self, p):
        """The part of the body (REGION) each of prim p's vertices goes with."""
        fit = [self.old.fit_bone(n) for n in self.old.names]
        best = p.joints[np.arange(len(p.pos)), p.weights.argmax(1)]
        return [REGION.get(fit[j], "trunk") for j in best]

    @staticmethod
    def frame(y, ref):
        z = unit(ref - y * ref.dot(y))
        x = np.cross(y, z)
        return np.stack([x, y, z], axis=1)

    @staticmethod
    def body_stats(model, prims):
        """The body's vertices, by the bone of CHAIN that moves each most."""
        fit = [model.fit_bone(n) for n in model.names]
        out = {}
        for p in prims:
            best = p.joints[np.arange(len(p.pos)), p.weights.argmax(1)]
            for v, j in enumerate(best):
                out.setdefault(fit[j], []).append(p.pos[v])
        return {b: np.array(v) for b, v in out.items() if len(v) >= Retarget.MIN_VERTS}

    def joint_map(self):
        """The earlier rig's joints, as v2 joint indices (a bone the v2 rig lacks: the nearest above it)."""
        out = np.zeros(len(self.old.names), dtype=np.int64)
        for k, n in enumerate(self.old.names):
            m = n
            while m is not None and m not in self.new.index:
                m = self.old.parent.get(m)
            out[k] = self.new.index[m] if m is not None else self.new.index["mixamorig:Hips"]
        return out

    def raw(self, p):
        """Where each point of prim p of the earlier model goes on the v2 body, one by one, and its normal:
        a point near the skin keeps to it (where the skin under it goes, as far off it, turned as the skin
        turns); a point further off goes with the bones, shifted as the skin under it is. Also how far off
        the earlier skin it was, and where the bones alone would take it."""
        fit = [self.old.fit_bone(n) for n in self.old.names]
        M = self.blend(p)
        Ls = np.stack([self.L.get(fit[j], np.eye(3)) for j in range(len(self.old.names))])
        L = np.einsum("vk,vkij->vij", p.weights, Ls[p.joints])
        q, tri, bary, n_old = self.skin_old.nearest(p.pos, self.regions(p))
        q_new = q + self.skin_old.at(self.skin_shift, tri, bary)
        n_new = unit(self.skin_old.at(self.skin_normal, tri, bary))
        R = turn(n_old, n_new)
        on_skin = q_new + np.einsum("vij,vj->vi", R, p.pos - q)
        n_skin = unit(np.einsum("vij,vj->vi", R, p.nrm))
        off = q_new + np.einsum("vij,vj->vi", M[:, :3, :3], p.pos - q)
        n_bones = unit(np.einsum("vij,vj->vi", L, p.nrm))
        w = smoothstep(NEAR, FAR, np.linalg.norm(p.pos - q, axis=1))[:, None]
        gap = ((p.pos - q) * n_old).sum(1)
        bones = np.einsum("vij,vj->vi", M[:, :3, :3], p.pos) + M[:, :3, 3]
        return (1 - w) * on_skin + w * off, unit((1 - w) * n_skin + w * n_bones), gap, bones

    def rig(self, p):
        """Prim p's joints as the v2 rig's, and its weights."""
        jm = self.joint_map()
        joints = jm[p.joints]
        weights = p.weights.copy()
        # the same v2 joint twice among a vertex's four: one, with both weights
        for a in range(4):
            for b in range(a + 1, 4):
                same = (joints[:, a] == joints[:, b]) & (weights[:, b] > 0)
                weights[same, a] += weights[same, b]
                weights[same, b] = 0
        order = np.argsort(-weights, axis=1)
        joints = np.take_along_axis(joints, order, 1)
        weights = np.take_along_axis(weights, order, 1)
        joints[weights <= 0] = 0
        return joints, weights

    def move(self, slot, prims):
        """The parts of one item of the earlier wardrobe (its cells and variants: they move together), on
        the v2 body. Something stiff (a hat, glasses, earrings, a watch, shoes) moves whole, each side of
        it on its own: turned, shifted and scaled as its points go, on the whole. Anything else follows
        the v2 body's skin, smoothly (each point as its neighbours go, so that the folds of the earlier
        body do not come along)."""
        raw = [self.raw(p) for p in prims]
        P = np.concatenate([p.pos for p in prims])
        N = np.concatenate([p.nrm for p in prims])
        T = np.concatenate([r[0] for r in raw])
        TN = np.concatenate([r[1] for r in raw])
        if slot in RIGID:
            pos, nrm = P.copy(), N.copy()
            # (the side a point is on: its bone's, a foot's or a hand's; else, an earring's, which side of the
            # middle it is)
            side = np.zeros(len(P))
            if slot in ("shoes", "earrings", "wrist"):
                names = [self.old.names[p.joints[v, p.weights[v].argmax()]] for p in prims for v in range(len(p.pos))]
                side = np.array([1 if "Left" in n else -1 if "Right" in n else 0 for n in names])
                side = np.where(side == 0, np.where(P[:, 0] > 0, 1, -1), side)
            for sd in np.unique(side):
                k = side == sd
                sc, R, t = similarity(P[k], T[k])
                pos[k] = sc * P[k] @ R.T + t
                nrm[k] = N[k] @ R.T
        else:
            # (what is smoothed is only how far each point is from where the bones alone take it: the
            # jumps of the nearest skin points go, a collar's points stay together, and nothing shrinks)
            B = np.concatenate([r[3] for r in raw])
            pos = B + smooth_field(prims, T - B, passes=SMOOTHING)
            nrm = TN
            # nothing goes under the v2 skin that was off the earlier skin, or held to it (a hem): at least
            # as far off it as it was, between MIN_GAP and GAP; what was deep under it stays under. The v2
            # skin's bumps push the cloth out smoothly (a dimple's worth of it at once, LIFT_ROUNDS times,
            # then each point the rest of the way), else the cloth would crease round them.
            gap_old = np.concatenate([r[2] for r in raw])
            regions = sum((self.regions(p) for p in prims), [])
            floor = np.where(gap_old > -HEM, np.clip(gap_old, MIN_GAP, GAP), gap_old)
            for last in [False] * LIFT_ROUNDS + [True]:
                loc, _, _, n_new = self.skin_new.nearest(pos, regions)
                lift = np.maximum(floor - ((pos - loc) * n_new).sum(1), 0)[:, None] * n_new
                pos += lift if last else smooth_field(prims, lift, passes=LIFT_SMOOTHING)
            self.lifted = getattr(self, "lifted", 0) + int((np.abs(lift).sum(1) > 0).sum())

            def settle(pos, which):
                k = np.nonzero(which)[0]
                loc, _, _, n_new = self.skin_new.nearest(pos[k], [regions[i] for i in k])
                pos = pos.copy()
                pos[k] += np.maximum(floor[k] - ((pos[k] - loc) * n_new).sum(1), 0)[:, None] * n_new
                return pos

            pos, left = untangle(prims, pos, nrm, settle)
            self.folds = getattr(self, "folds", 0) + left
            # each point's normal turned as the surface round it turned (the skin's turn misleads where the
            # cloth was squeezed: a breast's tip shaded as if it faced the floor)
            nrm = np.einsum("vij,vj->vi", turn(surface_normals(prims, P), surface_normals(prims, pos)), N)
        out, at = [], 0
        for p in prims:
            n = len(p.pos)
            joints, weights = self.rig(p)
            out.append(Prim(pos[at:at + n], unit(nrm[at:at + n]), p.uv, joints, weights, p.idx, p.material))
            at += n
        return out


RIGID = ("hat", "glasses", "earrings", "wrist", "shoes")
SMOOTHING = 8           # passes of the smoothing of where the soft things' points go (off the bones' way)
SKIN_SMOOTHING = 10     # passes of the smoothing of where the earlier skin goes
GAP = 0.003             # how far off the v2 skin a garment's point that was off the earlier skin stays, at least
MIN_GAP = 0.0015        # ... and one held to the earlier skin (a hem): it shows over the v2 skin, not under it
HEM = 0.01              # a point this far under the earlier skin, or less, was held to it
LIFT_ROUNDS = 4         # smooth pushes out of the v2 skin before the last, exact one
LIFT_SMOOTHING = 4      # passes of each push's smoothing
UNTANGLE_ROUNDS = 12    # at most, easing out the folds of cloth that turned over on its way


def similarity(src, dst, lo=0.85, hi=1.15):
    """The scale, rotation and shift that take points src nearest to dst (Umeyama), the scale kept in
    [lo, hi]."""
    ms, md = src.mean(0), dst.mean(0)
    X, Y = src - ms, dst - md
    U, S, Vt = np.linalg.svd(Y.T @ X / len(src))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    sc = float(np.clip(np.trace(np.diag(S) @ D) / max((X ** 2).sum() / len(src), 1e-12), lo, hi))
    return sc, R, md - sc * R @ ms


def welded(prims):
    """The points of prims (one after another), the same point in several parts (a cell's edge) or twice
    in one (a seam of its texture) taken as one: each point's index among those, how many there are,
    which of them are neighbours (a sparse matrix) and how many neighbours each has."""
    import scipy.sparse as sp
    P = np.concatenate([p.pos for p in prims])
    _, inv = np.unique(np.round(P / 1e-5).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = int(inv.max()) + 1
    rows, cols, off = [], [], 0
    for p in prims:
        t = inv[p.idx + off]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            rows += [t[:, a], t[:, b]]
            cols += [t[:, b], t[:, a]]
        off += len(p.pos)
    A = sp.coo_matrix((np.ones(sum(len(r) for r in rows)), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    return inv, n, A, deg


def smooth_field(prims, d, passes=SMOOTHING):
    """d (a vector at each point of prims, one after another) smoothed along their surface: the same
    point in several parts (a cell's edge) counts once."""
    inv, n, A, deg = welded(prims)
    D = np.zeros((n, 3))
    cnt = np.zeros(n)
    np.add.at(D, inv, d)
    np.add.at(cnt, inv, 1)
    D /= cnt[:, None]
    for _ in range(passes):
        D = 0.5 * D + 0.5 * (A @ D) / deg
    return D[inv]


def surface_normals(prims, pos):
    """The normal of the surface of prims (one after another) at each of their points, were they at pos:
    its triangles' round each point (the same point in several parts as one), by their areas."""
    inv, n, _, _ = welded(prims)
    offs = np.cumsum([0] + [len(p.pos) for p in prims])[:-1]
    I = np.concatenate([p.idx + o for p, o in zip(prims, offs)])
    a, b, c = pos[I[:, 0]], pos[I[:, 1]], pos[I[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros((n, 3))
    for k in range(3):
        np.add.at(N, inv[I[:, k]], fn)
    return unit(N[inv])


def untangle(prims, pos, nrm, settle, rounds=None):
    """Eases out the folds of cloth that turned over on its way to the v2 body (triangles facing in that
    faced out before: where the shapes of the two bodies differ most, a breast's tip, an armpit): their
    points and the points round them go halfway to their neighbours' middle, then settle(pos, which)
    (back out of the skin), up to rounds times. Returns the points, and how many triangles still face in."""
    rounds = UNTANGLE_ROUNDS if rounds is None else rounds
    inv, n, A, deg = welded(prims)
    offs = np.cumsum([0] + [len(p.pos) for p in prims])[:-1]
    I = np.concatenate([p.idx + o for p, o in zip(prims, offs)])
    P0, N0 = np.concatenate([p.pos for p in prims]), np.concatenate([p.nrm for p in prims])

    def facing_in(X, N):
        a, b, c = X[I[:, 0]], X[I[:, 1]], X[I[:, 2]]
        return (np.cross(b - a, c - a) * N[I].sum(1)).sum(1) < 0

    was = facing_in(P0, N0)
    cnt = np.zeros(n)
    np.add.at(cnt, inv, 1)
    for _ in range(rounds):
        bad = facing_in(pos, nrm) & ~was
        if not bad.any():
            break
        sel = np.zeros(n)
        sel[inv[I[bad]].ravel()] = 1
        sel = (sel + A @ sel) > 0           # and the points round them
        W = np.zeros((n, 3))
        np.add.at(W, inv, pos)
        W /= cnt[:, None]
        W[sel] = 0.5 * W[sel] + 0.5 * ((A @ W) / deg)[sel]
        which = sel[inv]
        pos = np.where(which[:, None], W[inv], pos)
        pos = settle(pos, which)
    return pos, int((facing_in(pos, nrm) & ~was).sum())


# ================================================================== what the clothes cover
D_IN, D_OUT, D_OUT_SHOES = 0.03, 0.065, 0.10


def tri_frames(p):
    a, b, c = p.pos[p.idx[:, 0]], p.pos[p.idx[:, 1]], p.pos[p.idx[:, 2]]
    centre = (a + b + c) / 3
    n = unit(p.nrm[p.idx[:, 0]] + p.nrm[p.idx[:, 1]] + p.nrm[p.idx[:, 2]])
    return a, b, c, centre, n


def adjacency(idx):
    """Each triangle's neighbours across its edges."""
    edges = {}
    for t, (a, b, c) in enumerate(idx):
        for e in ((a, b), (b, c), (c, a)):
            edges.setdefault((min(e), max(e)), []).append(t)
    nb = [[] for _ in range(len(idx))]
    for ts in edges.values():
        for t in ts:
            nb[t].extend(u for u in ts if u != t)
    return nb


def coverage(body, garments, log=print):
    """Which of the body's triangles each garment hides: those it lies over - a ray along the skin's
    normal, from a little inside it (D_IN: a garment the body pokes through still hides it) to a little
    off it (D_OUT), meets the garment at the triangle's middle and near each of its corners; a
    triangle on the left of the body is tested against the left of the garment, and the right likewise
    (so a sock never hides the other ankle). garments: {item: [Prim]}. Returns {item: bool array}."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    a, b, c, centre, n = tri_frames(body)
    samples = [centre] + [centre + 0.65 * (v - centre) for v in (a, b, c)]
    nb = adjacency(body.idx)
    out = {}
    for name, prims in garments.items():
        P = np.concatenate([p.pos for p in prims])
        off, I = 0, []
        for p in prims:
            I.append(p.idx + off)
            off += len(p.pos)
        I = np.concatenate(I)
        tc = P[I].mean(1)
        trees = {}
        for side, keep in (("l", tc[:, 0] > -0.01), ("r", tc[:, 0] < 0.01), ("all", np.ones(len(I), bool))):
            sub = I[keep]
            if len(sub):
                trees[side] = BVHTree.FromPolygons([tuple(v) for v in P], [tuple(t) for t in sub], all_triangles=True)
        lo, hi = P.min(0) - 0.12, P.max(0) + 0.12
        near = np.all((centre > lo) & (centre < hi), axis=1)
        d_out = D_OUT_SHOES if name.startswith("shoes_") else D_OUT
        hit = np.zeros(len(body.idx), dtype=bool)
        for t in np.nonzero(near)[0]:
            x = centre[t, 0]
            tree = trees.get("l" if x > 0.03 else "r" if x < -0.03 else "all")
            if tree is None:
                continue
            nt = Vector(n[t])
            ok = True
            for s in samples:
                o = Vector(s[t] - n[t] * D_IN)
                if tree.ray_cast(o, nt, D_IN + d_out)[0] is None:
                    ok = False
                    break
            hit[t] = ok
        # no lone triangles either way: one covered among uncovered neighbours is not, a hole is filled
        nbc = np.array([sum(hit[u] for u in nb[t]) for t in range(len(hit))])
        cnt = np.array([len(nb[t]) for t in range(len(hit))])
        hit = np.where(hit & (nbc <= 1), False, hit)
        hit = np.where(~hit & (nbc >= cnt) & (cnt >= 3), True, hit)
        out[name] = hit
        log(f"  {name} covers {int(hit.sum())} of the body's {len(hit)} triangles")
    return out


# ================================================================== the eyes' irises
def iris(inner, mid, outer, limbal, glow, pupil="round", size=IRIS_SIZE):
    """An eye texture as the v2 models paint theirs (uv_and_sculpt._render_single_iris_texture), in the
    colours given; a slit pupil for the amber slit."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = (xx / size) - 0.5
    dy = (0.5 - (yy / size))
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    fibers = (0.48 * np.sin(ang * 42.0 + 1.6 * np.sin(ang * 7.0))
              + 0.32 * np.sin(ang * 92.0 - 2.2 * np.cos(ang * 13.0) + r * 34.0)
              + 0.20 * np.cos(ang * 156.0 + r * 58.0))
    fibers = 0.5 + 0.5 * fibers
    sclera = np.array([0.955, 0.944, 0.932], dtype=np.float32)
    edge_pink = smoothstep(0.41, 0.495, r)
    img = sclera * (1.0 - edge_pink[:, :, None] * 0.14) + np.array([0.90, 0.72, 0.70]) * (edge_pink[:, :, None] * 0.14)
    img = img * (1.0 - smoothstep(0.08, 0.36, dy) * 0.18)[:, :, None]
    t_iris = np.clip((r - 0.125) / (0.362 - 0.125), 0.0, 1.0)
    inner, mid, outer, limbal = (np.array(c, dtype=np.float32) for c in (inner, mid, outer, limbal))
    c_ir = (inner * (1.0 - smoothstep(0.05, 0.42, t_iris))[:, :, None]
            + mid * (smoothstep(0.05, 0.42, t_iris) * (1.0 - smoothstep(0.46, 0.85, t_iris)))[:, :, None]
            + outer * smoothstep(0.46, 0.85, t_iris)[:, :, None])
    fiber_env = 1.0 - 0.80 * smoothstep(0.28, 0.355, r)
    c_ir *= (1.0 + (0.48 * fibers - 0.24)[:, :, None] * fiber_env[:, :, None])
    lower_glow = smoothstep(0.00, -0.22, dy) * (1.0 - smoothstep(0.28, 0.350, r)) * smoothstep(0.12, 0.18, r)
    c_ir += np.array(glow, dtype=np.float32) * lower_glow[:, :, None]
    c_ir *= (1.0 - smoothstep(0.03, 0.25, dy)[:, :, None] * 0.36)
    limbal_w = smoothstep(0.312, 0.348, r) * (1.0 - smoothstep(0.362, 0.372, r))
    c_ir = c_ir * (1.0 - limbal_w[:, :, None] * 0.85) + limbal * (limbal_w[:, :, None] * 0.85)
    iris_mask = 1.0 - smoothstep(0.360, 0.370, r)
    img = img * (1.0 - iris_mask[:, :, None]) + c_ir * iris_mask[:, :, None]
    if pupil == "slit":
        pr = np.hypot(dx / 0.30, dy)        # a tall narrow pupil
        pupil_mask = 1.0 - smoothstep(0.118, 0.132, pr)
    else:
        pupil_mask = 1.0 - smoothstep(0.118, 0.132, r)
    img = img * (1.0 - pupil_mask[:, :, None]) + np.array([0.014, 0.013, 0.017]) * pupil_mask[:, :, None]
    return Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB")


# ================================================================== textures made neutral
def neutral(pil, level, alpha_cut=0.2):
    """pil with its mean colour (where it is not see-through) divided out, brought to level (linear)."""
    c, a = GF.to_linear(pil)
    w = a > alpha_cut
    mean = c[w].mean(0) if w.any() else c.reshape(-1, 3).mean(0)
    out = np.clip(c / np.maximum(mean, 1e-4) * level, 0, 1)
    return GF.from_linear(out, a if pil.mode in ("RGBA", "LA") else None), mean


def skin_texture(body, pil):
    """The v2 skin, its baked ambient occlusion multiplied in (the game has no occlusion map), made
    neutral at SKIN_LEVEL; and the tint that gives back its own colour."""
    c, _ = GF.to_linear(pil)
    ao_path = os.path.join(v2_textures(body), "body_ao.png")
    if os.path.isfile(ao_path):
        ao = np.asarray(Image.open(ao_path).convert("L").resize(pil.size, Image.LANCZOS), dtype=np.float64) / 255.0
        c = c * (1.0 - AO_STRENGTH * (1.0 - ao))[:, :, None]
    lum = c @ [0.2126, 0.7152, 0.0722]
    keep = lum > np.percentile(lum, 5)
    mean = c[keep].mean(0)
    natural = GF.linear_to_srgb(mean / SKIN_LEVEL)
    out = GF.from_linear(np.clip(c / mean * SKIN_LEVEL, 0, 1))
    return out, "".join(f"{int(round(x * 255)):02x}" for x in natural)


# ================================================================== writing
FLOAT, UBYTE, USHORT, UINT = 5126, 5121, 5123, 5125
DTYPE = {FLOAT: np.float32, UBYTE: np.uint8, USHORT: np.uint16, UINT: np.uint32}


class Out:
    """A GLB written from scratch: only what it is given."""

    def __init__(self):
        self.js = {"asset": {"version": "2.0", "generator": "lobby_characters_v2.py"}, "scene": 0,
                   "scenes": [{"nodes": []}], "nodes": [], "meshes": [], "materials": [], "textures": [],
                   "images": [], "samplers": [{"magFilter": 9729, "minFilter": 9987}], "accessors": [],
                   "bufferViews": [], "skins": [], "animations": []}
        self.blob = bytearray()

    def view(self, data, target=None):
        while len(self.blob) % 4:
            self.blob.append(0)
        bv = {"buffer": 0, "byteOffset": len(self.blob), "byteLength": len(data)}
        if target:
            bv["target"] = target
        self.blob += data
        self.js["bufferViews"].append(bv)
        return len(self.js["bufferViews"]) - 1

    def acc(self, arr, kind, ctype=FLOAT, minmax=False, target=None):
        arr = np.ascontiguousarray(arr, dtype=DTYPE[ctype])
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        a = {"bufferView": self.view(arr.tobytes(), target), "componentType": ctype, "count": int(arr.shape[0]),
             "type": kind}
        if minmax and len(arr):
            a["min"] = [float(x) for x in arr.min(0)]
            a["max"] = [float(x) for x in arr.max(0)]
        self.js["accessors"].append(a)
        return len(self.js["accessors"]) - 1

    def image(self, data, mime, name):
        self.js["images"].append({"name": name, "mimeType": mime, "bufferView": self.view(data)})
        return len(self.js["images"]) - 1

    def texture(self, image):
        self.js["textures"].append({"sampler": 0, "source": image})
        return len(self.js["textures"]) - 1

    def material(self, m):
        self.js["materials"].append(m)
        return len(self.js["materials"]) - 1

    def mesh(self, name, p):
        a = {"POSITION": self.acc(p.pos, "VEC3", minmax=True, target=34962),
             "NORMAL": self.acc(unit(p.nrm), "VEC3", target=34962),
             "TEXCOORD_0": self.acc(p.uv, "VEC2", target=34962),
             "JOINTS_0": self.acc(p.joints, "VEC4", UBYTE, target=34962),
             "WEIGHTS_0": self.acc(p.weights, "VEC4", target=34962)}
        prim = {"attributes": a, "indices": self.acc(p.idx.reshape(-1), "SCALAR",
                                                     USHORT if len(p.pos) < 65536 else UINT, target=34963),
                "mode": 4}
        if p.material is not None:
            prim["material"] = p.material
        mesh = {"name": name, "primitives": [prim]}
        if p.targets:
            prim["targets"] = [{"POSITION": self.acc(dp, "VEC3", minmax=True),
                                "NORMAL": self.acc(dn if dn is not None else np.zeros_like(dp), "VEC3")}
                               for dp, dn in p.targets]
            mesh["weights"] = [0.0] * len(p.targets)
            mesh["extras"] = {"targetNames": list(p.names)}
        self.js["meshes"].append(mesh)
        return len(self.js["meshes"]) - 1

    def save(self, path):
        js = self.js
        for k in ("textures", "images", "animations", "skins"):
            if not js[k]:
                del js[k]
        while len(self.blob) % 4:
            self.blob.append(0)
        js["buffers"] = [{"byteLength": len(self.blob)}]
        text = json.dumps(js, separators=(",", ":")).encode("utf-8")
        while len(text) % 4:
            text += b" "
        out = bytearray()
        out += struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(self.blob))
        out += struct.pack("<II", len(text), 0x4E4F534A) + text
        out += struct.pack("<II", len(self.blob), 0x004E4942) + self.blob
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(out)
        return len(out)


class Materials:
    """Materials (and their images) copied into an Out, each once: from a model, or made here."""

    def __init__(self, out):
        self.out = out
        self.done = {}          # (source, material index, tint) -> new index
        self.images = {}        # (source, image index, how) -> new image index

    def image(self, src, i, how=None):
        """Image i of model src, as it is or remade (how: a function of the PIL image, and the key it goes
        by), as a texture of out."""
        key = (src.path, i, how[0] if how else None)
        if key not in self.images:
            img = src.g.js["images"][i]
            if how is None and img.get("mimeType") == "image/jpeg":
                data, mime = bytes(src.g.view(img["bufferView"])), "image/jpeg"     # as it is
            else:
                pil = src.g.image(i)
                if how is not None:
                    pil = how[1](pil)
                data, mime = GF.encode(pil, alpha_used=pil.mode in ("RGBA", "LA", "P"))
            self.images[key] = self.out.texture(self.out.image(data, mime, img.get("name", f"image_{i}")))
        return self.images[key]

    def copy(self, src, mi, tint=None, rename=None, how=None, extra=None):
        """Material mi of src: what the game's shader reads of it (base colour and its texture, emission,
        roughness and metal as numbers, alpha), its tint (or tint), its own extras kept."""
        key = (src.path, mi, tint, rename)
        if key in self.done:
            return self.done[key]
        m = src.g.js["materials"][mi]
        pbr = m.get("pbrMetallicRoughness", {})
        out = {"name": rename or m.get("name", f"material_{mi}"), "pbrMetallicRoughness": {}}
        op = out["pbrMetallicRoughness"]
        if "baseColorFactor" in pbr:
            op["baseColorFactor"] = pbr["baseColorFactor"]
        ref = pbr.get("baseColorTexture")
        if ref is not None:
            op["baseColorTexture"] = {"index": self.image(src, src.g.texture_image(ref["index"]), how)}
        op["metallicFactor"] = pbr.get("metallicFactor", 0.0 if "metallicRoughnessTexture" in pbr else 1.0)
        op["roughnessFactor"] = pbr.get("roughnessFactor", 0.6 if "metallicRoughnessTexture" in pbr else 1.0)
        for k in ("emissiveFactor", "alphaMode", "alphaCutoff", "doubleSided"):
            if k in m:
                out[k] = m[k]
        if "emissiveTexture" in m:
            out["emissiveTexture"] = {"index": self.image(src, src.g.texture_image(m["emissiveTexture"]["index"]))}
        ext = m.get("extensions", {})
        if "KHR_materials_emissive_strength" in ext:
            out["extensions"] = {"KHR_materials_emissive_strength": ext["KHR_materials_emissive_strength"]}
        extras = dict(m.get("extras", {}))
        if tint:
            extras["tint"] = tint
        if extra:
            extras.update(extra)
        if extras:
            out["extras"] = extras
        self.done[key] = self.out.material(out)
        return self.done[key]


def tint_for(slot, tint):
    """The colour a material of a piece in slot takes: the slot's own (the earlier wardrobe shared one
    among the jewellery, and among the undershirts and the underwear), the skin, a glow's, the soles'."""
    if tint is None or tint == "skin" or tint.endswith("_glow") or tint.startswith("lights"):
        return tint
    return slot


# ================================================================== the build
def build(body, out_dir=EXPORT, blend=True):
    t0 = time.time()
    new = Model(v2_file(body))
    old = Model(os.path.join(V1, f"lobby_{body}.glb"))
    log(f"{body}: read {os.path.basename(new.path)} ({len(new.parts)} parts, {len(new.names)} bones) and the "
        f"earlier {os.path.basename(old.path)} ({len(old.parts)} parts) in {time.time() - t0:.0f} s")
    vparts = {name: p for name, p, _ in new.parts}
    body_prim = vparts["Body"]

    # ---------------------------------------------------------------- the earlier wardrobe, moved
    old_body = [p for name, p, _ in old.parts if item(name) in ("body", "body_head")]
    rt = Retarget(old, old_body, new, [body_prim])
    for line in rt.report:
        if any(line.startswith(b + ":") for b in ("Hips", "Spine2", "Head", "LeftArm", "LeftUpLeg", "LeftFoot")):
            log("  " + line)
    by_item = {}
    for name, p, extras in old.parts:
        if slot_of(name) in KEEP_SLOTS:
            by_item.setdefault(item(name), []).append((name, p, extras))
    kept = []                                   # (name, Prim, extras)
    for it, parts in by_item.items():
        moved = rt.move(slot_of(it), [p for _, p, _ in parts])
        kept += [(name, q, extras) for (name, _, extras), q in zip(parts, moved)]
    log(f"{body}: {len(kept)} parts of the earlier wardrobe moved onto the v2 rig ({getattr(rt, 'lifted', 0)} "
        f"points pushed out of the skin, {getattr(rt, 'folds', 0)} triangles still folded over)")

    # ---------------------------------------------------------------- the v2 pieces
    v2_items = {}                               # name -> Prim (the v2 model's own, renamed for the game)
    hair = "hair_" + HAIR[body]
    v2_items[hair] = vparts["Hair"]
    v2_items[hair + "~wisps"] = vparts["Hair_Wisps"]
    for src, dst in UNDERWEAR[body].items():
        v2_items[dst] = vparts[src]
    for src, key in FACIAL_HAIR.items():
        v2_items["facialhair_" + key] = vparts[src]
    for src, dst in ALWAYS.items():
        v2_items[dst] = vparts[src]
    v2_items["brows"] = vparts["Eyebrows"]
    eyes = Prim.join([vparts["Eye_L"], vparts["Eye_R"]])

    # ---------------------------------------------------------------- what covers the skin
    garments = {}
    for name, p, _ in kept:
        it = item(name)
        if slot_of(name) in COVERING and it not in SHEER:
            garments.setdefault(it, []).append(p)
    for name, p in v2_items.items():
        if slot_of(name) in ("underwear", "undertop"):
            garments.setdefault(item(name), []).append(p)
    log(f"{body}: what each garment covers")
    covers = coverage(body_prim, garments, log=lambda *a: None)
    # the head and neck (left out for a player looking through these eyes) and the rest
    fit = [new.fit_bone(n) for n in new.names]
    head_bones = {"Head", "Neck"}
    tw = np.zeros(len(body_prim.idx))
    for corner in range(3):
        v = body_prim.idx[:, corner]
        for k in range(4):
            j = body_prim.joints[v, k]
            tw += body_prim.weights[v, k] * np.array([fit[x] in head_bones for x in j])
    is_head = tw > 1.5
    order = sorted(garments)
    sig = {}
    for t in range(len(body_prim.idx)):
        key = (bool(is_head[t]), tuple(g for g in order if covers[g][t]))
        sig.setdefault(key, []).append(t)
    cells, cell_of_item = [], {}
    counts = {"body": 0, "body_head": 0}
    for (head, by), tris in sorted(sig.items(), key=lambda kv: (kv[0][0], len(kv[0][1]), -len(kv[1]))):
        base = "body_head" if head else "body"
        counts[base] += 1
        name = base if counts[base] == 1 else f"{base}~{counts[base] - 1}"
        cells.append((name, body_prim.subset(np.array(tris))))
        for g in by:
            cell_of_item.setdefault(g, []).append(name)
    log(f"{body}: the body in {counts['body']} cells, the head in {counts['body_head']}")

    # ---------------------------------------------------------------- write it
    out = Out()
    js = out.js
    vjs = new.g.js
    # the rig: the v2 model's nodes but its meshes
    mesh_nodes = {i for i, n in enumerate(vjs["nodes"]) if "mesh" in n}
    keep_nodes = [i for i in range(len(vjs["nodes"])) if i not in mesh_nodes]
    remap = {old_i: k for k, old_i in enumerate(keep_nodes)}
    for i in keep_nodes:
        n = {k: v for k, v in vjs["nodes"][i].items() if k not in ("children", "mesh", "skin")}
        kids = [remap[c] for c in vjs["nodes"][i].get("children", []) if c in remap]
        if kids:
            n["children"] = kids
        js["nodes"].append(n)
    root = remap[vjs["scenes"][vjs.get("scene", 0)]["nodes"][0]]
    js["scenes"][0]["nodes"] = [root]
    vskin = vjs["skins"][0]
    ibm = new.g.accessor(vskin["inverseBindMatrices"]).astype(np.float32)
    js["skins"].append({"name": vskin.get("name", "Armature"), "joints": [remap[j] for j in vskin["joints"]],
                        "inverseBindMatrices": out.acc(ibm, "MAT4")})
    if "skeleton" in vskin and vskin["skeleton"] in remap:
        js["skins"][0]["skeleton"] = remap[vskin["skeleton"]]
    clips = 0
    for an in vjs.get("animations", []):
        if an["name"].startswith("Pose_"):
            continue
        samplers, cache = [], {}
        for s in an["samplers"]:
            def copy(a, minmax=False):
                if a not in cache:
                    acc = vjs["accessors"][a]
                    cache[a] = out.acc(new.g.accessor(a).astype(np.float32), acc["type"], minmax=minmax)
                return cache[a]
            samplers.append({"input": copy(s["input"], True), "output": copy(s["output"]),
                             "interpolation": s.get("interpolation", "LINEAR")})
        channels = [{"sampler": c["sampler"], "target": {"node": remap[c["target"]["node"]],
                                                         "path": c["target"]["path"]}}
                    for c in an["channels"] if c["target"].get("node") in remap]
        js["animations"].append({"name": an["name"], "samplers": samplers, "channels": channels})
        clips += 1
    log(f"{body}: {clips} animations")

    mats = Materials(out)
    natural = [None]

    def v2_material(mi, tint=None, rename=None, how=None, rough=None):
        k = mats.copy(new, mi, tint=tint, rename=rename, how=how)
        if rough is not None:
            js["materials"][k]["pbrMetallicRoughness"]["roughnessFactor"] = rough
        return k

    vmat = {m["name"]: i for i, m in enumerate(vjs["materials"])}

    def skin_how(pil):
        img, nat = skin_texture(body, pil)
        natural[0] = nat
        return img

    skin = v2_material(vmat["Skin_PBR"], tint="skin", how=("skin", skin_how), rough=0.55)
    hair_tex = ("hair", lambda pil: neutral(pil, HAIR_LEVEL)[0])
    hair_mat = v2_material(vmat["Hair_PBR"], tint="hair", how=hair_tex, rough=0.55)
    beard_mat = v2_material(vmat["Hair_PBR"], tint="facialhair", rename="FacialHair_PBR", how=hair_tex, rough=0.6)
    wisps_mat = v2_material(vmat["Hair_Wisps_PBR"], tint="hair", how=("hair", lambda pil: neutral(pil, HAIR_LEVEL)[0]))
    stubble_mat = v2_material(vmat["FacialHair_Stubble_PBR"], tint="facialhair",
                              how=("hair", lambda pil: neutral(pil, HAIR_LEVEL)[0]))
    brow_mat = v2_material(vmat["Eyebrows_PBR"], tint="brows", how=("brows", lambda pil: neutral(pil, BROW_LEVEL)[0]))
    cloth = ("cloth", lambda pil: neutral(pil, CLOTH_LEVEL)[0])
    under_mat = {"underwear": v2_material(vmat["Wardrobe_Base_PBR"], tint="underwear", how=cloth, rough=0.9),
                 "undertop": v2_material(vmat["Wardrobe_Base_PBR"], tint="undertop", rename="Wardrobe_Base_Top",
                                         how=cloth, rough=0.9)}
    for name, prim in v2_items.items():
        src = vjs["materials"][prim.material]["name"] if prim.material is not None else ""
        if name.startswith("hair_"):
            prim.material = wisps_mat if name.endswith("~wisps") else hair_mat
        elif name.startswith("facialhair_"):
            prim.material = stubble_mat if src.startswith("FacialHair_Stubble") else beard_mat
        elif name == "brows":
            prim.material = brow_mat
        elif slot_of(name) in under_mat:
            prim.material = under_mat[slot_of(name)]
        else:
            prim.material = v2_material(prim.material)       # the lashes, teeth, tongue: as they are
    for _, prim in cells:
        prim.material = skin
    # the eyes, a part in each colour
    eye_base = vjs["materials"][vmat["Eye_PBR"]]
    eye_parts = []
    for key, c_in, c_mid, c_out, c_lim, c_glow, pupil in EYE_COLOURS:
        data, mime = GF.encode(iris(c_in, c_mid, c_out, c_lim, c_glow, pupil), alpha_used=False)
        tex = out.texture(out.image(data, mime, f"iris_{key}"))
        k = out.material({"name": f"Eye_{key}", "doubleSided": eye_base.get("doubleSided", True),
                          "pbrMetallicRoughness": {"baseColorTexture": {"index": tex}, "metallicFactor": 0.0,
                                                   "roughnessFactor": 0.25}})
        p = Prim(eyes.pos, eyes.nrm, eyes.uv, eyes.joints, eyes.weights, eyes.idx, k, eyes.targets, eyes.names)
        eye_parts.append((f"eyes_{key}", p))
    # the earlier wardrobe's materials, each piece's in its own slot's colour
    for name, prim, _ in kept:
        m = old.g.js["materials"][prim.material]
        t = m.get("extras", {}).get("tint")
        prim.material = mats.copy(old, prim.material, tint=tint_for(slot_of(name), t),
                                  rename=None if tint_for(slot_of(name), t) == t else f"{m['name']}_{slot_of(name)}")

    # nodes for the parts
    arm_children = js["nodes"][root].setdefault("children", [])

    def add(name, prim, extras=None):
        n = {"name": name, "mesh": out.mesh(name, prim), "skin": 0}
        if extras:
            n["extras"] = extras
        js["nodes"].append(n)
        arm_children.append(len(js["nodes"]) - 1)

    for name, prim in cells:
        add(name, prim)
    for name, prim in eye_parts:
        add(name, prim)
    first = {}
    for name, prim in list(v2_items.items()) + [(n, p) for n, p, _ in kept]:
        first.setdefault(item(name), name)
    for name, prim in v2_items.items():
        extras = None
        if first[item(name)] == name and item(name) in cell_of_item:
            extras = {"covers": ",".join(cell_of_item[item(name)])}
        add(name, prim, extras)
    for name, prim, extras in kept:
        ex = dict(extras)
        cov = [c for c in ex.get("covers", "").split(",") if c and item(c) not in ("body", "body_head")]
        if first[item(name)] == name:
            cov += cell_of_item.get(item(name), [])
        if cov:
            ex["covers"] = ",".join(cov)
        else:
            ex.pop("covers", None)
        add(name, prim, ex or None)
    js["asset"]["extras"] = {"skin_natural": natural[0], "made_from": os.path.basename(new.path)}
    path = os.path.join(out_dir, f"lobby_{body}.glb")
    size = out.save(path)
    tris = sum(len(p.idx) for _, p in cells) + sum(len(p.idx) for _, p in eye_parts) \
        + sum(len(p.idx) for p in v2_items.values()) + sum(len(p.idx) for _, p, _ in kept)
    log(f"{body}: {path} ({size / 1e6:.1f} MB, {len(js['meshes'])} parts, {tris} triangles) "
        f"in {time.time() - t0:.0f} s")
    if blend:
        save_blend(path)
    return path


def save_blend(glb):
    """The character as exported, as a .blend beside it (to open in Blender)."""
    try:
        import bpy
    except ImportError:
        log("  (no Blender module: no .blend)")
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    for a in bpy.data.actions:
        a.use_fake_user = True
    path = os.path.splitext(glb)[0] + ".blend"
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
    backup = path + "1"
    if os.path.isfile(backup):
        os.remove(backup)
    log(f"  saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    which = [a for a in argv if a in ("feminine", "masculine", "both")]
    blend = "--no-blend" not in argv
    rest = [a for a in argv if a not in ("feminine", "masculine", "both", "--no-blend")]
    out_dir = rest[0] if rest else EXPORT
    bodies = ("feminine", "masculine") if not which or which[0] == "both" else (which[0],)
    if any(a in ("--blend",) for a in argv):
        blend = True
    try:
        import bpy  # noqa: F401  (Blender as a module brings mathutils, for the BVH trees)
    except ImportError:
        pass
    for b in bodies:
        build(b, out_dir, blend)


if __name__ == "__main__":
    main()
