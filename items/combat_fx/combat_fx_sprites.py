"""
The combat effects of Larson's Game, drawn as pixel art in the game's
128-colour palette (generic_feminine_model/pixel_palette.json), 128-pixel
frames (and 64-pixel ones for the dice):

    d20         the damage die that rolls over the player's head on every
                swing: an icosahedron with its numbers, tumbling, then landing
                on each of its twenty faces
    d4 d6 d8    the other dice a weapon forged in Creative Mode can roll: a
    d10 d12     tetrahedron, a cube, an octahedron, a pentagonal
    dpct        trapezohedron (numbered 1 - 9 and 0 for ten), a dodecahedron,
                and the percentile die (00, 10 ... 90) that is rolled with a
                d10 for a d%: each, like the d20, tumbling and landing on
                every face
    arrow       the bow's arrow and the crossbow's bolt, seen side on
    magic_bolt  the wand's and the staff's spell, a pulsing orb with a tail
    magic_burst where a spell lands
    hit_spark   where a blow or an arrow lands

They are simple solids, so they are drawn straight from their geometry here
with numpy - no Blender pass needed:

    python combat_fx_sprites.py /path/to/Larsons-Game/assets/sprites/combat [preview=fx.png]

What it writes:

    combat/d20_px128/roll.png               12 frames, loops: tumbling
    combat/d20_px128/land_01.png ... _20    8 frames, once: from the tumble's
                                            first frame onto that face, its
                                            number upright toward the viewer
    combat/d20_px64/...                     the same, 64 pixels
    combat/d4_px128/ d6_ d8_ d10_ d12_      the same for each die: land_NN its
        (and _px64)                         face's value (the d10's land_10
                                            shows its 0)
    combat/dpct_px128/, dpct_px64/          the percentile die: land_00,
                                            land_10 ... land_90
    combat/arrow/fly.png, combat/bolt/fly.png       1 frame, the head to the right
    combat/magic_bolt/fly.png               8 frames, loops: the head to the right
    combat/magic_burst/burst.png            8 frames, once
    combat/hit_spark/burst.png              6 frames, once
    combat/<each>/profile.json              frame size, world size, fps

The die and the spell are drawn in fixed palette slots so the game colours
them by swapping their palettes (the die by the weapon's rarity, its rim by
the weapon's border; the spell blue or yellow):

    dice        0 clear, 1 rim (outline), 2 shadow, 3 mid, 4 light,
                5 highlight, 6 the numbers (every die alike)
    magic_*     0 clear, 1 dark edge, 2 outer glow (half clear), 3 glow,
                4 bright, 5 the white-hot core

Each is written in its default colours: a white (common) die, a blue spell.
"""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PALETTE = os.path.join(HERE, "..", "..", "generic_feminine_model", "pixel_palette.json")

L = np.array([-0.55, 0.62, 0.56])
L = L / np.linalg.norm(L)                 # the light: upper left, towards the viewer (as everywhere)

PHI = (1 + 5 ** 0.5) / 2

# --- the default colours, every one in the palette

# the common (white) die: rim, shadow, mid, light, highlight, numbers
DIE = ["#5d5d62", "#b8c0c5", "#f1f1f8", "#ffffff", "#ffffff", "#231c18"]
# the blue spell: dark edge, outer glow, glow, bright, core
SPELL = ["#140b7d", "#302ae5", "#5d86fa", "#92b9ff", "#ffffff"]
SPELL_ALPHA = [255, 120, 230, 255, 255]

ARROW = {
    "shaft": ["#4e2507", "#7c3c24", "#9d5e34", "#b98043"],
    "steel": ["#3e3631", "#5f6977", "#b8c0c5", "#f1f1f8"],
    "feather": ["#601b17", "#ca1525", "#fa3c28", "#ff9c8a"],
    "vane": ["#231c18", "#3e3631", "#665d56", "#918780"],
    "line": "#231101",
}
SPARK = ["#9a5e00", "#fab33e", "#fcdd9e", "#ffffff"]


def hexrgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


def check_palette(colours):
    """Every colour used must be one of the palette's 128."""
    with open(PALETTE) as f:
        d = json.load(f)
    pal = {tuple(c) for c in d["fills"] + d["lines"]}
    bad = [c for c in colours if tuple(int(v) for v in hexrgb(c)) not in pal]
    assert not bad, f"colours outside the palette: {bad}"


# ================================================================== the die

def icosahedron():
    v = []
    for a in (-1, 1):
        for b in (-1, 1):
            v += [(0, a, b * PHI), (a, b * PHI, 0), (b * PHI, 0, a)]
    v = np.array(v, float)
    v /= np.linalg.norm(v[0])
    faces = []
    n = len(v)
    edge = min(np.linalg.norm(v[i] - v[j]) for i in range(n) for j in range(i + 1, n))
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                if all(abs(np.linalg.norm(v[p] - v[q]) - edge) < 1e-6 for p, q in ((i, j), (j, k), (i, k))):
                    tri = [i, j, k]
                    nrm = np.cross(v[j] - v[i], v[k] - v[i])
                    if nrm @ (v[i] + v[j] + v[k]) < 0:
                        tri = [i, k, j]
                    faces.append(tri)
    return v, faces


class D20:
    """The die: its faces, their normals, and which number each carries -
    opposite faces adding up to 21, as on a real one - and the way each
    number reads upright (towards one of its face's corners)."""

    def __init__(self):
        self.v, self.faces = icosahedron()
        tri = self.v[np.array(self.faces)]
        self.centre = tri.mean(axis=1)
        self.normal = self.centre / np.linalg.norm(self.centre, axis=1, keepdims=True)
        # each face's "up": towards its first corner
        up = tri[:, 0] - self.centre
        self.up = up / np.linalg.norm(up, axis=1, keepdims=True)
        self.number = np.zeros(20, int)
        rng = np.random.default_rng(20)
        order = list(rng.permutation(20))
        n = 1
        for f in order:
            if self.number[f]:
                continue
            opp = int(np.argmin(self.normal @ self.normal[f]))
            self.number[f], self.number[opp] = n, 21 - n
            n += 1
        # the plane of every face: n . p = d
        self.d = (self.normal * self.centre).sum(1)

    def face_of(self, number):
        return int(np.nonzero(self.number == number)[0][0])

    def text(self, f):
        """What face `f` reads."""
        return str(int(self.number[f]))

    def resting(self, number):
        """The rotation that turns face `number` to the viewer (+z), its
        number upright (+y)."""
        f = self.face_of(number)
        z, y = self.normal[f], self.up[f]
        x = np.cross(y, z)
        return np.stack([x, y, z])          # rows: where x, y, z go from


class Solid:
    """Any other die: a convex solid whose faces all stand as far from its
    middle, given by their normals - its corners where three faces meet, its
    numbers on its faces (each face's own text, opposite faces' values adding
    up as on a real die) - with the same face, centre, up and resting pose
    the d20 has, so it is drawn and turned the same way."""

    def __init__(self, normals, texts, size=1.0, up="corner", tilt=(0.0, 0.0)):
        n = np.array(normals, float)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        verts = []
        for i in range(len(n)):
            for j in range(i + 1, len(n)):
                for k in range(j + 1, len(n)):
                    A = n[[i, j, k]]
                    if abs(np.linalg.det(A)) < 1e-9:
                        continue
                    p = np.linalg.solve(A, np.ones(3))
                    if (n @ p <= 1 + 1e-7).all() and not any(np.linalg.norm(p - q) < 1e-6 for q in verts):
                        verts.append(p)
        v = np.array(verts)
        k = size / np.max(np.linalg.norm(v, axis=1))     # its furthest corner `size` from the middle
        self.v = v * k
        self.normal = n
        self.d = np.full(len(n), k)
        self.centre = np.zeros((len(n), 3))
        self.up = np.zeros((len(n), 3))
        for f in range(len(n)):
            on = self.v[np.abs(self.v @ n[f] - k) < 1e-6]
            c = on.mean(axis=0)
            # its corners in turn round it
            a = on[0] - c
            b = np.cross(n[f], a)
            ang = np.arctan2((on - c) @ b, (on - c) @ a)
            on = on[np.argsort(ang)]
            if up == "edge":                      # a square: its number square to an edge
                u = (on[0] + on[1]) / 2 - c
            elif up == "far":                     # a kite: towards its far point
                u = on[int(np.argmax(np.linalg.norm(on - c, axis=1)))] - c
            else:
                u = on[0] - c
            self.centre[f] = c
            self.up[f] = u / np.linalg.norm(u)
        self.texts = list(texts)
        self.value = np.zeros(len(n), int)
        # come to rest leaning back and turned a little, so it shows as a solid
        # and not as one flat face (a d20 has faces enough round the one on top)
        self.tilt = rotation((1, 0, 0), -tilt[0]) @ rotation((0, 1, 0), tilt[1])

    def text(self, f):
        return self.texts[int(self.value[f]) - 1]

    def face_of(self, value):
        return int(np.nonzero(self.value == value)[0][0])

    def resting(self, value):
        f = self.face_of(value)
        z, y = self.normal[f], self.up[f]
        x = np.cross(y, z)
        return self.tilt @ np.stack([x, y, z])

    def number(self, seed, paired=True):
        """Give its faces their values 1 .. n, opposite faces' adding up to n + 1."""
        n = len(self.normal)
        order = list(np.random.default_rng(seed).permutation(n))
        k = 1
        for f in order:
            if self.value[f]:
                continue
            self.value[f] = k
            if paired:
                opp = int(np.argmin(self.normal @ self.normal[f]))
                self.value[opp] = n + 1 - k
            k += 1
        return self


def d10_normals():
    """A pentagonal trapezohedron's: five kites round each pole, the lower
    five turned a tenth of a turn from the upper."""
    phi = 0.66                       # how steep the kites are: a little taller than wide
    out = []
    for k in range(5):
        t = 2 * math.pi * k / 5
        out.append((math.cos(phi) * math.cos(t), math.sin(phi), math.cos(phi) * math.sin(t)))
        t += math.pi / 5
        out.append((math.cos(phi) * math.cos(t), -math.sin(phi), math.cos(phi) * math.sin(t)))
    return out


def make_die(kind):
    """The die called `kind` (d4, d6, d8, d10, dpct, d12, d20)."""
    if kind == "d20":
        return D20()
    if kind == "d4":
        return Solid([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)], "1234", 1.0, tilt=(0.55, 0.45)).number(4, paired=False)
    if kind == "d6":
        return Solid([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
                     [str(i) for i in range(1, 7)], 1.02, up="edge", tilt=(0.5, 0.55)).number(6)
    if kind == "d8":
        return Solid([(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)],
                     [str(i) for i in range(1, 9)], 1.0, tilt=(0.3, 0.3)).number(8)
    if kind == "d10":
        return Solid(d10_normals(), [str(i % 10) for i in range(1, 11)], 1.0, up="far", tilt=(0.2, 0.25)).number(10)
    if kind == "dpct":
        return Solid(d10_normals(), [f"{(i % 10) * 10:02d}" for i in range(1, 11)], 1.0, up="far", tilt=(0.2, 0.25)).number(10)
    if kind == "d12":
        nrm = []
        for a in (-1, 1):
            for b in (-1, 1):
                nrm += [(0, a, b * PHI), (a, b * PHI, 0), (b * PHI, 0, a)]
        return Solid(nrm, [str(i) for i in range(1, 13)], 1.0, tilt=(0.15, 0.2)).number(12)
    raise ValueError(kind)


DICE_KINDS = ["d4", "d6", "d8", "d10", "dpct", "d12", "d20"]


def die_values(kind):
    """The values a die's land sheets are named for: its faces', and the
    percentile die's tens (00, 10 ... 90)."""
    if kind == "d20":
        return list(range(1, 21))
    n = {"d4": 4, "d6": 6, "d8": 8, "d10": 10, "dpct": 10, "d12": 12}[kind]
    return list(range(1, n + 1))


def sheet_name(kind, value):
    if kind == "dpct":
        return f"land_{(value % 10) * 10:02d}"
    return f"land_{value:02d}"


# the digits, 5 x 7, for the numbers
DIGITS = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
}


def label(number):
    """The number (or a face's text: "0", "00", "70") as a bitmap (rows,
    cols): two digits a column apart, and 6 and 9 underlined so they cannot
    be told apart upside down."""
    s = str(number)
    cols = []
    for k, ch in enumerate(s):
        if k:
            cols.append(np.zeros((7, 1), bool))
        cols.append(np.array([[c == "1" for c in row] for row in DIGITS[ch]]))
    bm = np.concatenate(cols, axis=1)
    if s in ("6", "9"):
        bm = np.concatenate([bm, np.zeros((1, bm.shape[1]), bool), np.ones((1, bm.shape[1]), bool)], axis=0)
    return bm


def draw_die(die, R, res, radius_px, cell):
    """One frame of the die turned by R (3x3: die space to view space, x
    right, y up, z towards the viewer), `radius_px` pixels from its middle to
    a corner: palette slots (res, res), 0 clear."""
    yy, xx = np.mgrid[0:res, 0:res]
    px = (xx + 0.5 - res / 2) / radius_px
    py = (res / 2 - (yy + 0.5)) / radius_px
    n = die.normal @ R.T                  # the normals in view space
    d = die.d
    big = 1e9
    # the convex solid along each pixel's line of sight: in front, the nearest of
    # the planes facing the viewer; behind, the farthest of those facing away
    zf = np.full(px.shape, big)
    zb = np.full(px.shape, -big)
    face = np.full(px.shape, -1)
    faces = len(n)
    for f in range(faces):
        nx, ny, nz = n[f]
        if abs(nz) < 1e-9:
            continue
        z = (d[f] - nx * px - ny * py) / nz
        if nz > 0:
            nearer = z < zf
            face = np.where(nearer, f, face)
            zf = np.where(nearer, z, zf)
        else:
            zb = np.maximum(zb, z)
    inside = (zf >= zb) & (zf < big / 2)
    out = np.zeros(px.shape, np.uint8)
    # shade each face flat by how it faces the light
    lam = n @ L
    band = np.where(lam < 0.0, 2, np.where(lam < 0.45, 3, np.where(lam < 0.85, 4, 5)))
    out = np.where(inside, band[np.maximum(face, 0)], 0).astype(np.uint8)
    # the numbers, on each face's own plane: the number's grid laid on the face
    # (`cell` units a cell), upright towards its corner
    up = die.up @ R.T
    for f in range(faces):
        if n[f][2] <= 0.05:
            continue
        sel = inside & (face == f)
        if not sel.any():
            continue
        c = die.centre[f] @ R.T
        u_ax = np.cross(up[f], n[f])        # the number's right, on the face
        p = np.stack([px[sel] - c[0], py[sel] - c[1], zf[sel] - c[2]], axis=-1)
        u = p @ u_ax / cell
        v = p @ up[f] / cell
        bm = label(die.text(f))
        h, w = bm.shape
        col = np.floor(u + w / 2).astype(int)
        row = np.floor(h / 2 - v - 0.6).astype(int)
        ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
        on = np.zeros(len(col), bool)
        on[ok] = bm[row[ok], col[ok]]
        vals = out[sel]
        vals[on] = 6
        out[sel] = vals
    # the rim: one pixel round the silhouette, and the edges between faces of the same shade
    pad = np.pad(inside, 1)
    padf = np.pad(face, 1, constant_values=-1)
    padb = np.pad(out, 1)
    rim = np.zeros(px.shape, bool)
    edge = np.zeros(px.shape, bool)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nb = pad[1 + dy:1 + dy + res, 1 + dx:1 + dx + res]
        nf = padf[1 + dy:1 + dy + res, 1 + dx:1 + dx + res]
        nbb = padb[1 + dy:1 + dy + res, 1 + dx:1 + dx + res]
        rim |= inside & ~nb
        if dy == -1 or dx == -1:
            edge |= inside & nb & (nf != face) & (nf >= 0) & (nbb == out) & (out < 6)
    out = np.where(edge, 2, out)
    out = np.where(rim, 1, out)
    return out


def rotation(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def from_quat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def slerp(a, b, t):
    if a @ b < 0:
        b = -b
    dot = min(1.0, a @ b)
    th = math.acos(dot)
    if th < 1e-6:
        return a
    return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)


ROLL_FRAMES = 12
LAND_FRAMES = 8
ROLL_AXIS = (0.62, 0.35, 0.7)
START = rotation((0.3, -0.8, 0.5), 0.9)


def roll_rotation(f):
    """The tumble: a full turn every ROLL_FRAMES frames about a tilted axis."""
    return rotation(ROLL_AXIS, 2 * math.pi * f / ROLL_FRAMES) @ START


def land_rotations(die, number):
    """From where the tumble's first frame is, on through about half a turn
    more, slowing, onto the face: a little past it and back."""
    start = to_quat(roll_rotation(0))
    # the turn carries on: aim at the resting pose as seen by a die still spinning
    end = to_quat(die.resting(number))
    out = []
    ease = [0.18, 0.38, 0.58, 0.76, 0.9, 1.04, 0.99, 1.0]
    for t in ease:
        q = slerp(start, end, min(t, 1.0))
        R = from_quat(q)
        if t > 1.0:
            R = rotation((1.0, 0.3, 0.0), (t - 1.0) * 1.2) @ R
        out.append(R)
    return out


def die_sheets(out_dir, px, kind="d20"):
    die = make_die(kind)
    res = px
    radius = res * 0.44
    # the number's cells: 2 pixels at 128, 1 at 64 (on a face square to the viewer)
    cell = (2.0 if px == 128 else 1.0) / radius
    folder = os.path.join(out_dir, f"{kind}_px{px}")
    roll = [draw_die(die, roll_rotation(f), res, radius, cell) for f in range(ROLL_FRAMES)]
    write_indexed(roll, res, os.path.join(folder, "roll.png"), DIE)
    lands = {}
    for k in die_values(kind):
        fr = [draw_die(die, R, res, radius, cell) for R in land_rotations(die, k)]
        write_indexed(fr, res, os.path.join(folder, sheet_name(kind, k) + ".png"), DIE)
        lands[k] = fr
    profile(folder, res, 0.42 if px == 128 else 0.42, 24)
    return roll, lands


# ================================================================== the arrow and the bolt

def arrow_frame(res, length_px, shaft_px, head_len, head_h, fletch_len, fletch_h, feather):
    """A side-on arrow, its head to the right, centred: RGBA (res, res, 4)."""
    img = np.zeros((res, res, 4))
    cy = res // 2
    x0 = (res - length_px) // 2
    x1 = x0 + length_px

    def put(x, y, colour):
        if 0 <= x < res and 0 <= y < res:
            img[y, x, :3] = hexrgb(colour)
            img[y, x, 3] = 255

    sh = ARROW["shaft"]
    for x in range(x0, x1 - head_len + 1):
        for k in range(shaft_px):
            y = cy - shaft_px // 2 + k
            put(x, y, sh[2] if k == 0 else sh[1])
    # the head: a barbed point, light on top
    st = ARROW["steel"]
    hx0 = x1 - head_len
    for i in range(head_len):
        half = max(0, round((head_h / 2) * (1 - i / head_len)))
        for dy in range(-half, half + 1):
            c = st[3] if dy < 0 and i < head_len - 1 else st[2] if dy <= 0 else st[1]
            put(hx0 + i, cy + dy, c)
    # the fletching: vanes above and below the shaft at its tail
    fe = ARROW[feather]
    for i in range(fletch_len):
        h = max(1, round(fletch_h * (0.35 + 0.65 * (i / fletch_len) ** 0.6)))
        if i > fletch_len - 3:
            h = max(1, h - (i - (fletch_len - 3)) * 2)
        for k in range(1, h + 1):
            put(x0 + 1 + i, cy - shaft_px // 2 - k, fe[2] if k < h else fe[3])
            put(x0 + 1 + i, cy + (shaft_px - 1) - shaft_px // 2 + k, fe[1] if k < h else fe[2])
    # the nock
    put(x0, cy - 1, sh[0])
    put(x0, cy + 1, sh[0])
    return outline(img, hexrgb(ARROW["line"]))


def outline(img, colour):
    """A one-pixel dark line round everything drawn."""
    a = img[:, :, 3] > 0
    pad = np.pad(a, 1)
    h, w = a.shape
    edge = np.zeros_like(a)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        edge |= ~a & pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    img[edge, :3] = colour
    img[edge, 3] = 255
    return img


# ================================================================== the spell, its burst, the spark

def spell_frame(res, t):
    """The orb, pulsing, and its tail streaming off to the left (it flies
    right): palette slots (res, res)."""
    yy, xx = np.mgrid[0:res, 0:res] + 0.5
    cx, cy = res * 0.66, res / 2
    pulse = 1 + 0.12 * math.sin(2 * math.pi * t)
    r = res * 0.13 * pulse
    dx, dy = xx - cx, yy - cy
    dist = np.hypot(dx, dy)
    # the tail: a cone behind the orb, wavering, and sparks shed along it
    behind = np.clip(-dx / (res * 0.55), 0, 1)
    wave = 0.18 * res * 0.13 * np.sin(2 * math.pi * (behind * 2.2 - 2 * t))
    tail_w = r * (1 - behind) ** 1.1 * 0.95
    tail = (dx < 0) & (np.abs(dy - wave) < tail_w) & (behind < 1)
    out = np.zeros((res, res), np.uint8)
    out = np.where(tail & (np.abs(dy - wave) < tail_w * 0.45) & (behind < 0.55), 4, out)
    out = np.where(tail & (out == 0), 3, out)
    out = np.where((dist < r * 1.55) & (out == 0), 2, out)          # the halo, half clear
    out = np.where(dist < r * 1.05, 3, out)
    out = np.where(dist < r * 0.78, 4, out)
    out = np.where(dist < r * 0.42, 5, out)
    # sparks: a few motes peeling off the tail
    rng = np.random.default_rng(7)
    for k in range(6):
        ph = (t + k / 6) % 1
        sx = cx - r - ph * res * 0.5
        sy = cy + (rng.uniform(-1, 1) * r * 0.9) * (0.4 + ph)
        if ph < 0.85:
            ix, iy = int(sx), int(sy)
            for ddx, ddy in ((0, 0), (1, 0), (0, 1), (1, 1)) if res >= 96 and ph < 0.4 else ((0, 0),):
                if 0 <= ix + ddx < res and 0 <= iy + ddy < res:
                    out[iy + ddy, ix + ddx] = 5 if ph < 0.3 else 4
    # a dark edge round the bright parts (not round the halo)
    solid = out >= 3
    pad = np.pad(solid, 1)
    edge = np.zeros_like(solid)
    for ddy, ddx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        edge |= ~solid & pad[1 + ddy:1 + ddy + res, 1 + ddx:1 + ddx + res]
    out = np.where(edge & (out == 0), 1, out)
    return out.astype(np.uint8)


def burst_frame(res, f, frames, palette_slots=True):
    """A spell landing: a flash, a ring flying out and fading, sparks:
    palette slots (res, res)."""
    t = f / (frames - 1)
    yy, xx = np.mgrid[0:res, 0:res] + 0.5
    c = res / 2
    dist = np.hypot(xx - c, yy - c)
    ang = np.arctan2(yy - c, xx - c)
    out = np.zeros((res, res), np.uint8)
    R = res * (0.08 + 0.36 * t ** 0.7)
    width = res * (0.06 * (1 - t) + 0.015)
    ring = np.abs(dist - R) < width
    out = np.where(ring, 3 if t < 0.6 else 2, out)
    out = np.where(np.abs(dist - R) < width * 0.4, 4 if t < 0.5 else 3, out)
    if t < 0.45:
        core = dist < res * 0.16 * (1 - t / 0.45)
        out = np.where(core, 5, out)
        out = np.where((dist < res * 0.22 * (1 - t / 0.45)) & (out == 0), 4, out)
    # rays
    for k in range(8):
        a = 2 * math.pi * k / 8 + 0.2
        da = np.abs((ang - a + math.pi) % (2 * math.pi) - math.pi)
        r0, r1 = R * 0.9, R * 1.25 + res * 0.04
        ray = (da < 0.05 + 0.04 * (1 - t)) & (dist > r0) & (dist < r1)
        out = np.where(ray & (out < 4), 4 if t < 0.5 else 3, out)
    solid = out >= 3
    pad = np.pad(solid, 1)
    edge = np.zeros_like(solid)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        edge |= ~solid & pad[1 + dy:1 + dy + res, 1 + dx:1 + dx + res]
    out = np.where(edge & (out == 0), 1, out)
    return out.astype(np.uint8)


def spark_frame(res, f, frames):
    """A blow landing: a four-pointed star flashing out and gone, RGBA."""
    t = f / (frames - 1)
    img = np.zeros((res, res, 4))
    c = res // 2
    size = [10, 18, 24, 20, 12, 6][f] * res // 128
    thick = [3, 4, 3, 2, 2, 1][f]
    cols = [hexrgb(x) for x in SPARK]
    for k in range(-size, size + 1):
        fall = abs(k) / max(1, size)
        w = max(0, round(thick * (1 - fall)))
        for j in range(-w, w + 1):
            ci = 3 if fall < 0.35 and abs(j) <= w // 2 else 2 if fall < 0.7 else 1
            for x, y in ((c + k, c + j), (c + j, c + k)):
                img[y, x, :3] = cols[ci]
                img[y, x, 3] = 255
    # the diagonals, shorter
    for k in range(-size // 2, size // 2 + 1):
        if t < 0.8:
            ci = 2 if abs(k) < size // 4 else 1
            for x, y in ((c + k, c + k), (c + k, c - k)):
                img[y, x, :3] = cols[ci]
                img[y, x, 3] = 255
    return outline(img, hexrgb(SPARK[0])) if f < 3 else img


# ================================================================== writing

def grid(n, res):
    best = None
    for cols in range(1, n + 1):
        rows = math.ceil(n / cols)
        score = (cols * rows - n, abs(cols * res - rows * res * 1.4))
        if best is None or score < best[0]:
            best = (score, cols)
    return best[1]


def write_indexed(frames, res, path, colours, alpha=None):
    """Palette-slot frames to a palette PNG whose palette is exactly the
    slots, in order (0 clear), so the game can swap them by slot."""
    from PIL import Image
    n = len(frames)
    cols = grid(n, res)
    rows = math.ceil(n / cols)
    sheet = np.zeros((rows * res, cols * res), np.uint8)
    for i, fr in enumerate(frames):
        fr = fr.copy()
        if fr.max() == 0:
            fr[res - 1, res // 2] = 1
        r, c = divmod(i, cols)
        sheet[r * res:(r + 1) * res, c * res:(c + 1) * res] = fr
    pal = [(0, 0, 0)] + [tuple(int(v) for v in hexrgb(c)) for c in colours]
    alphas = [0] + (list(alpha) if alpha else [255] * len(colours))
    im = Image.fromarray(sheet, mode="P")
    im.putpalette([v for c in pal for v in c] + [0] * (768 - 3 * len(pal)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.save(path, transparency=bytes(alphas + [0] * (256 - len(alphas))))


def write_rgba(frames, res, path):
    """RGBA frames to a palette PNG (they use only palette colours)."""
    from PIL import Image
    n = len(frames)
    cols = grid(n, res)
    rows = math.ceil(n / cols)
    sheet = np.zeros((rows * res, cols * res, 4), np.uint8)
    for i, fr in enumerate(frames):
        fr = np.clip(np.round(fr), 0, 255).astype(np.uint8)
        if fr[:, :, 3].max() == 0:
            fr[res - 1, res // 2] = (0, 0, 0, 1)
        r, c = divmod(i, cols)
        sheet[r * res:(r + 1) * res, c * res:(c + 1) * res] = fr
    flat = sheet.reshape(-1, 4)
    flat[flat[:, 3] == 0] = 0
    colours, inverse = np.unique(flat, axis=0, return_inverse=True)
    clear = [i for i in range(len(colours)) if colours[i, 3] == 0][:1]
    order = clear + [i for i in range(len(colours)) if i not in clear]
    remap = np.zeros(len(colours), np.int64)
    for new, old in enumerate(order):
        remap[old] = new
    idx = remap[inverse.reshape(-1)].astype(np.uint8).reshape(sheet.shape[:2])
    pal = colours[order]
    im = Image.fromarray(idx, mode="P")
    im.putpalette(pal[:, :3].reshape(-1).tolist())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.save(path, transparency=bytes(pal[:, 3].tolist()))


def profile(folder, res, world, fps):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "profile.json"), "w") as f:
        json.dump({"frameWidth": res, "frameHeight": res, "frameWorldSize": world, "pivotHeight": 0.0,
                   "fps": fps, "pixelArt": True}, f)


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    out_dir = [a for a in argv if "=" not in a][0]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    check_palette(DIE + SPELL + SPARK + [ARROW["line"]] + [c for k, v in ARROW.items() if k != "line" for c in v])
    shots = {}
    for kind in DICE_KINDS:
        for px in (128, 64):
            roll, lands = die_sheets(out_dir, px, kind)
            shots[f"{kind}_{px}"] = (roll, lands)
    res = 128
    arrow = arrow_frame(res, 100, 2, 9, 7, 18, 4, "feather")
    write_rgba([arrow], res, os.path.join(out_dir, "arrow", "fly.png"))
    profile(os.path.join(out_dir, "arrow"), res, 1.0, 24)
    bolt = arrow_frame(res, 56, 3, 9, 7, 13, 3, "vane")
    write_rgba([bolt], res, os.path.join(out_dir, "bolt", "fly.png"))
    profile(os.path.join(out_dir, "bolt"), res, 1.0, 24)
    spell = [spell_frame(res, f / 8) for f in range(8)]
    write_indexed(spell, res, os.path.join(out_dir, "magic_bolt", "fly.png"), SPELL, SPELL_ALPHA)
    profile(os.path.join(out_dir, "magic_bolt"), res, 0.9, 16)
    burst = [burst_frame(res, f, 8) for f in range(8)]
    write_indexed(burst, res, os.path.join(out_dir, "magic_burst", "burst.png"), SPELL, SPELL_ALPHA)
    profile(os.path.join(out_dir, "magic_burst"), res, 1.2, 24)
    spark = [spark_frame(res, f, 6) for f in range(6)]
    write_rgba(spark, res, os.path.join(out_dir, "hit_spark", "burst.png"))
    profile(os.path.join(out_dir, "hit_spark"), res, 0.8, 24)
    print(f"[fx] wrote {out_dir}")
    if "preview" in opts:
        preview(opts["preview"], shots, arrow, bolt, spell, burst, spark)
    return 0


def colourise(slots, colours, alpha=None):
    pal = np.array([[0, 0, 0]] + [hexrgb(c) for c in colours])
    a = np.array([0] + (list(alpha) if alpha else [255] * len(colours)))
    return np.dstack([pal[slots], a[slots]])


def preview(path, shots, arrow, bolt, spell, burst, spark, scale=2):
    from PIL import Image
    bg = np.array([150, 156, 168], float)

    def flat(img):
        a = img[:, :, 3:4] / 255
        return img[:, :, :3] * a + bg * (1 - a)

    roll, lands = shots["d20_128"]
    row1 = [flat(colourise(f, DIE)) for f in roll[:8]]
    row2 = [flat(colourise(lands[k][-1], DIE)) for k in range(1, 9)]
    row3 = [flat(colourise(lands[k][-1], DIE)) for k in range(9, 17)]
    row4 = [flat(colourise(lands[k][-1], DIE)) for k in range(17, 21)] + [flat(colourise(f, DIE)) for f in lands[20][:4]]
    others = []
    for kind in DICE_KINDS[:-1]:
        roll_k, lands_k = shots[f"{kind}_128"]
        r = [flat(colourise(roll_k[0], DIE))] + [flat(colourise(lands_k[k][-1], DIE)) for k in sorted(lands_k)][:7]
        r += [np.broadcast_to(bg, r[0].shape)] * (8 - len(r))
        others.append(r)
    row5 = [flat(arrow), flat(bolt)] + [flat(colourise(f, SPELL, SPELL_ALPHA)) for f in spell[:3]] + \
           [flat(colourise(burst[2], SPELL, SPELL_ALPHA)), flat(spark[1]), flat(spark[3])]
    rows = [np.concatenate(r, axis=1) for r in [row1, row2, row3, row4] + others + [row5]]
    sheet = np.concatenate(rows, axis=0).astype(np.uint8)
    Image.fromarray(sheet).resize((sheet.shape[1] * scale // 2, sheet.shape[0] * scale // 2), Image.NEAREST).save(path)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
