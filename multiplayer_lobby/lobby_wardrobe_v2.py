"""
The v2 clothes of the multiplayer lobby's characters: Larson's five shirts,
five pairs of pants and five pairs of shoes (feminine_model_v2/ and
masculine_model_v2/, the Cloth_* meshes), and the five prizes of the
arcade's prize counter made again from them (lobby_prizes_v2.py).
lobby_characters_v2.py puts them on the characters it builds; this file is
what it knows about them.

The clothes (CLOTHES) are the v2 meshes as Larson made them, under the names
the game's wardrobe gives them (shirt_crewtee, pants_chinos, shoes_loafers
...). Each was made to be seen on the bare body; here they are made to be
worn over one another, any with any (dressed): pockets that were sunk in
the cloth are laid on it (seat), a shirt's shoulders kept under its collar,
its hem let out over the waist of any pants and moving with them, the pants'
hems let out over boots and socks (fit), and an undershirt worn with no
shirt goes into the pants (tuck). What a piece hides of what is worn under
it is told apart in cells, which the game leaves out (layers).

Three things of the rest of the wardrobe are made to go with them: the
socks, on the v2 feet, to fit in the v2 shoes; the necklaces, hung over each
shirt and undershirt or under its collar; and long hair, let out over the
shirts' backs and into the hoodie's hood.

Textures. The clothes' textures are the same for both bodies, so they are
files of their own beside the characters (wardrobe/<item>_color.jpg,
_normal.jpg and _rough.jpg), which both characters' GLBs name: the game
keeps one copy of each. They are the v2 textures as Larson made them, with
one thing more. A player may have a piece in its own colours or in a colour
they pick, and the colour they pick goes on the piece's main fabric only
(the denim, not its orange stitching; the canvas, not the rubber toe). How
much of the main fabric's dye each texel has is painted as an amount: the
colour texture is

    what isn't dyed + amount * the fabric's natural colour

so that the game, adding amount * (picked colour - natural colour), takes
the fabric's own dye out and puts the picked one in (dye_amount, below). In
its natural colour a piece is exactly Larson's texture, at any distance. The
amount rides in the roughness texture's red channel, which glTF leaves free
(roughness is its green, metalness its blue).

A material says all that in its custom properties: tint (whose colour of the
player's look it takes), tint_natural (the colour the fabric was made in)
and tint_amount (what a full red channel comes to).
"""

import os
import sys

import numpy as np
from PIL import Image, ImageFile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import glb_finish as GF  # noqa: E402
import lobby_prizes_v2 as PRIZES  # noqa: E402
from lobby_mesh import (Prim, along, blend, bvh, cut, pieces, slot_of, smoothstep, split, surface_normals,  # noqa: E402
                        unit, welded)

FOLDER = "wardrobe"             # the textures' folder, beside the characters' GLBs
SIZE = 1024
CLOTH_LEVEL = 0.733             # a dyed fabric's mean brightness, as the rest of the wardrobe's (linear)
MOST_DYE = 1.8                  # the most of its dye a texel can have (a pale thread on dark leather)
LUMA = np.array([0.2126, 0.7152, 0.0722])
ImageFile.MAXBLOCK = max(ImageFile.MAXBLOCK, 1 << 23)    # (an optimised JPEG of a fine weave needs the room)

# the v2 clothes: the mesh in the v2 models, what the game calls it, and its textures' files
CLOTHES = [
    ("Cloth_Shirt_01_CrewTee", "shirt_crewtee", "shirt_01_crew_tee"),
    ("Cloth_Shirt_02_ButtonDown", "shirt_buttondown", "shirt_02_button_down"),
    ("Cloth_Shirt_03_Hoodie", "shirt_hoodie", "shirt_03_hoodie"),
    ("Cloth_Shirt_04_Flannel", "shirt_flannel", "shirt_04_flannel"),
    ("Cloth_Shirt_05_Henley", "shirt_henley", "shirt_05_henley"),
    ("Cloth_Pants_01_ClassicJeans", "pants_classicjeans", "pants_01_classic_jeans"),
    ("Cloth_Pants_02_TailoredChinos", "pants_chinos", "pants_02_tailored_chinos"),
    ("Cloth_Pants_03_CargoPants", "pants_cargo", "pants_03_cargo_pants"),
    ("Cloth_Pants_04_AthleticJoggers", "pants_athleticjoggers", "pants_04_athletic_joggers"),
    ("Cloth_Pants_05_CorduroyPants", "pants_corduroy", "pants_05_corduroy_pants"),
    ("Cloth_Shoes_01_AthleticSneakers", "shoes_athletic", "shoes_01_athletic_sneakers"),
    ("Cloth_Shoes_02_LeatherLoafers", "shoes_loafers", "shoes_02_leather_loafers"),
    ("Cloth_Shoes_03_LaceUpBoots", "shoes_laceup", "shoes_03_lace_up_boots"),
    ("Cloth_Shoes_04_CanvasHighTops", "shoes_canvas", "shoes_04_canvas_high_tops"),
    ("Cloth_Shoes_05_BuckleSandals", "shoes_sandals", "shoes_05_buckle_sandals"),
]


def log(*a):
    print("[wardrobe v2]", *a, flush=True)


# ================================================================== where things are on the v2 textures
# (the atlases of the v2 models' lib/shirt_textures.py, pants_textures.py and footwear_textures.py; u to the
# right, v up, 0..1)
def grid(size=SIZE):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    return xx / size, 1.0 - yy / size


def box(u, v, u0, u1, v0, v1):
    return (u >= u0) & (u < u1) & (v >= v0) & (v < v1)


def yarns(c, *colours):
    """Each texel of c (sRGB) as so much of each of colours (linear), by least squares: an array for each."""
    A = np.stack([np.asarray(x, float) for x in colours], 1)
    w = GF.srgb_to_linear(c).reshape(-1, 3) @ np.linalg.pinv(A).T
    return [w[:, k].reshape(c.shape[:2]) for k in range(len(colours))]


def brighter(c, cloth, stitch):
    """The same by brightness alone, for a thread of much the cloth's own hue."""
    lum = c @ LUMA
    lo, hi = float(np.dot(cloth, LUMA)), float(np.dot(stitch, LUMA))
    return np.clip((lum - lo * 1.25) / (hi - lo * 1.25), 0, 1)


def tartan_red(u, v):
    """How much of each texel of the flannel is its crimson yarn (its plaid as shirt_textures.py weaves it)."""
    pu, pv = (u * 14.0) % 1.0, (v * 14.0) % 1.0

    def band(p, a, b, c, d):
        return smoothstep(a, b, p) * (1.0 - smoothstep(c, d, p))

    def red(p):
        w = np.ones_like(p)
        for edge in ((0.16, 0.20, 0.46, 0.50), (0.68, 0.70, 0.76, 0.78), (0.315, 0.325, 0.340, 0.350),
                     (0.86, 0.87, 0.885, 0.895)):
            w = w * (1.0 - band(p, *edge))
        return w

    return 0.5 * red(pu) + 0.5 * red(pv)        # (warp and weft; the twill's own ripple left in the colour)


def main_fabric(item, c):
    """How much of each texel of item's texture c (sRGB, 0..1) is its main fabric, the part a colour picked
    in the wardrobe dyes: 1 the fabric, 0 what keeps its own colour (stitching of another colour, buttons
    and buckles, cords and laces, soles, linings, stripes); and the part of it whose mean is the fabric's
    colour."""
    u, v = grid(c.shape[0])
    whole = np.ones(c.shape[:2])
    if item.startswith("shirt_"):
        hardware = box(u, v, 0.80, 1.01, 0.79, 1.01)            # buttons; the hoodie's cord and grommets
        shell = v < 0.52
        if item == "shirt_flannel":
            f = tartan_red(u, v)
            return np.where(hardware, 0, f), shell & (f > 0.99)
        if item == "shirt_crewtee":
            return whole, shell
        return np.where(hardware, 0, whole), shell
    if item.startswith("pants_"):
        hardware = box(u, v, 0.802, 1.01, 0.802, 1.01)
        leg, pelvis = v < 0.59, (v >= 0.60) & (v < 0.80)
        shell = leg | ((v >= 0.60) & (v < 0.735))
        f = whole
        if item == "pants_classicjeans":
            # (its orange stitching stays, and the red line of the selvedge on its turned cuffs; of the denim,
            # faded or the pale side of it, indigo_amount below says how much is indigo)
            _, _, orange = yarns(c, GF.srgb_to_linear(np.array([0.118, 0.192, 0.325])), (1, 1, 1),
                                 GF.srgb_to_linear(np.array([0.82, 0.58, 0.22])))
            f = 1.0 - np.clip(orange * 1.6 - 0.05, 0, 1)
            f = np.where(box(u, v, 0, 0.49, 0.884, 0.900) & (c[:, :, 0] > c[:, :, 2]), 0, f)
        elif item == "pants_athleticjoggers":
            # (the navy stripe with its cream piping down each side, and the navy pockets, stay)
            d_leg = np.minimum(np.abs(u - 0.24), np.abs(u - 0.76))
            d_hip = np.minimum(np.abs(u - 0.25), np.abs(u - 0.75))
            f = np.where(leg, smoothstep(0.0195, 0.0245, d_leg), f)
            f = np.where(pelvis & (v < 0.7455), smoothstep(0.0215, 0.0265, d_hip), f)
            f = np.where(box(u, v, 0.655, 0.80, 0.805, 1.01), 0, f)
        return np.where(hardware, 0, np.clip(f, 0, 1)), shell & (f > 0.99)
    upper = (u <= 0.525) & (v <= 0.49)
    first, second = box(u, v, 0, 0.17, 0.49, 0.775), box(u, v, 0.17, 0.345, 0.49, 0.775)
    tongue, lining = box(u, v, 0.345, 0.50, 0.49, 0.775), box(u, v, 0.50, 0.64, 0.49, 0.775)
    laces = box(u, v, 0.64, 0.85, 0.49, 0.775)
    if item == "shoes_athletic":
        # (the pearl mesh and the grey mudguard; the navy and the coral, the foam and the laces stay)
        tag = tongue & (v > 0.688) & (u > 0.383) & (u < 0.467)
        return np.where((upper & (v <= 0.424)) | (tongue & ~tag), 1.0, 0.0), upper & (v > 0.13) & (v < 0.41)
    if item == "shoes_loafers":
        return np.where(upper | first | second | tongue | laces, 1.0, 0.0), upper
    if item == "shoes_laceup":
        f = 1.0 - brighter(c, (0.26, 0.155, 0.095), (0.72, 0.51, 0.21)) * 1.2
        return np.clip(np.where(upper | first | second | tongue | lining, f, 0.0), 0, 1), upper & (f > 0.99)
    if item == "shoes_canvas":
        # (its cream stitches and the rubber cap over the toe, both far brighter than the charcoal canvas)
        f = 1.0 - brighter(c, (0.14, 0.144, 0.15), (0.90, 0.88, 0.83)) * 1.15
        return np.clip(np.where(upper | second | tongue, f, 0.0), 0, 1), upper & (f > 0.99)
    if item == "shoes_sandals":
        tails = box(u, v, 0.655, 1.01, 0.78, 1.01)
        f = 1.0 - brighter(c, (0.55, 0.32, 0.16), (0.86, 0.78, 0.64)) * 1.2
        return np.clip(np.where(upper | first | second | tongue | tails, f, 0.0), 0, 1), first & (f > 0.99)
    raise ValueError(item)


# ================================================================== colour that can be changed
def dye_amount(item, c, fabric, of_mean):
    """How much of its main fabric's dye each texel of a colour texture (c, sRGB) has, and the fabric's natural
    colour as the wardrobe names colours ("rrggbb"). The amount is such that the fabric on average (where
    of_mean is) has CLOTH_LEVEL of it, as the wardrobe's other cloth has of its colour, less in its shadows
    and more where it is lighter; and only as much as is fabric (fabric, 0..1) in a texel that is part
    thread."""
    lin = GF.srgb_to_linear(c)
    mean = np.maximum(lin[of_mean].mean(0), 1e-4)
    level = max(CLOTH_LEVEL, float(mean.max()))                 # (a colour can't be brighter than white)
    hexes = "".join(f"{int(round(x * 255)):02x}" for x in GF.linear_to_srgb(np.clip(mean / level, 0, 1)))
    natural = GF.srgb_to_linear(np.array([int(hexes[k:k + 2], 16) for k in (0, 2, 4)]) / 255.0)
    if item == "pants_classicjeans":
        # white yarn, so much of it dyed indigo: a faded knee has as much indigo as the denim round it, and more
        # white
        shade = yarns(c, natural, (1, 1, 1))[0]
    else:
        shade = (lin / natural).max(2)                          # (all of the colour: nothing of it left behind)
    amount = np.where(fabric >= 0.995, shade, fabric * np.minimum(shade, level))
    return np.clip(amount, 0, MOST_DYE), hexes


def save_set(folder, name, colour, normal, rough, amount=None, quality=90):
    """A piece's three textures, as JPEGs with every texel's colour kept (the amount of dye is in one channel
    of three): the colour, the normal map, and the roughness with the amount of dye in its red. The paths, as
    a GLB beside the folder names them, and what a full red channel comes to."""
    os.makedirs(folder, exist_ok=True)
    most = 1.0 if amount is None else max(1.0, float(np.percentile(amount, 99.95)))
    red = np.zeros_like(rough) if amount is None else np.clip(amount / most, 0, 1)
    out = {"amount": round(most, 4)}
    for kind, a, q in (("color", colour, quality), ("normal", normal, quality - 6),
                       ("rough", np.stack([red, rough, np.zeros_like(rough)], 2), quality)):
        pil = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")
        path = os.path.join(folder, f"{name}_{kind}.jpg")
        pil.save(path, "JPEG", quality=q, subsampling=0, optimize=True)
        out[kind] = f"{FOLDER}/{os.path.basename(path)}"
    return out


def read(path, mode="RGB"):
    return np.asarray(Image.open(path).convert(mode), dtype=np.float64) / 255.0


def soften(rough):
    """The roughness without the weave's own ripple (the normal map has the weave): the mean of each texel's
    neighbours that are about as rough, so that a metal button stays one."""
    acc, w = np.zeros_like(rough), np.zeros_like(rough)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            r = np.roll(np.roll(rough, dy, 0), dx, 1)
            k = np.abs(r - rough) < 0.16
            acc += np.where(k, r, 0)
            w += k
    return acc / np.maximum(w, 1)


def clothes_textures(out_dir, textures=None):
    """The fifteen pieces' textures and those of the prizes that have their own, written to out_dir/wardrobe:
    {item: {color, normal, rough: the files as a GLB names them; natural: the main fabric's colour; amount}}.
    textures: the folder of the v2 models' own (the same for both)."""
    src = textures or os.path.join(REPO, "feminine_model_v2", "textures")
    folder = os.path.join(out_dir, FOLDER)
    made = {}
    for item, prefix, paint in [(item, prefix, None) for _, item, prefix in CLOTHES] + \
            [(item, prefix, paint) for item, (prefix, paint) in PRIZES.PAINT.items()]:
        c = read(os.path.join(src, f"{prefix}_albedo.png"))
        n = read(os.path.join(src, f"{prefix}_normal.png"))
        r = read(os.path.join(src, f"{prefix}_roughness.png"), "L")
        if paint is None:
            fabric = main_fabric(item, c)
        else:
            c, n, r, *fabric = paint(c, n, r)
        amount, natural = dye_amount(item, c, *fabric)
        made[item] = dict(save_set(folder, item, c, n, soften(r), amount), natural=natural)
        kb = sum(os.path.getsize(os.path.join(out_dir, made[item][k])) for k in ("color", "normal", "rough")) / 1e3
        log(f"{item}: natural colour #{natural}, amount up to {made[item]['amount']:.2f}, {kb:.0f} kB of textures")
    return made


def material(out, name, v2, made, tint=None):
    """The material of a piece in out (lobby_characters_v2.py's Out), as the v2 model's own (v2, its glTF
    material) with the textures made for it (made, of clothes_textures): they stay files of their own."""
    def texture(kind):
        path = made[kind]
        if path not in out.files:
            out.js["images"].append({"name": os.path.splitext(os.path.basename(path))[0], "uri": path})
            out.files[path] = out.texture(len(out.js["images"]) - 1)
        return out.files[path]

    return out.material({
        "name": "Cloth_" + name, "doubleSided": v2.get("doubleSided", True),
        "pbrMetallicRoughness": {"baseColorTexture": {"index": texture("color")}, "metallicFactor": 0.0,
                                 "metallicRoughnessTexture": {"index": texture("rough")}},
        "normalTexture": {"index": texture("normal"), "scale": round(v2.get("normalTexture", {}).get("scale", 1.0), 3)},
        "extras": {"tint": tint or slot_of(name), "tint_natural": made["natural"], "tint_amount": made["amount"]}})


# ================================================================== how the clothes lie over one another
# what each slot's pieces are worn under: where one of these lies well over them they are not drawn
UNDER = {"underwear": ("undertop",), "undertop": ("pants",), "socks": ("shoes", "pants"), "shoes": ("pants",),
         "pants": ("shirt",)}
# what is under these is seen through them: their slot, and how far it can be outside the v2 piece (a vest goes
# straight across a chest; farther than that from the crotch is the other leg)
SHEER = {"shirt_mesh": ("undertop", 0.03), "pants_mesh": ("underwear", 0.018)}
# how far inside an opening (a hem, a collar, a cuff) what is under a piece is still drawn, so that nobody sees
# an edge of it by looking in, or as the piece moves
SKIN_MARGIN = {"shirt": 0.028, "pants": 0.028, "shoes": 0.014}
MARGIN = {"shirt": 0.018, "pants": 0.012, "shoes": 0.012, "undertop": 0.0}
HOLE = 0.02                             # a hole in what a shirt or pants lie over is none, up to so many square metres
LEAST_SKIN, LEAST_CLOTH = 70, 150       # cells of fewer triangles go with others (each is something to draw)
WAIST_GAP, WAIST_FADE = 0.0035, 0.09    # a shirt's hem over the pants; and how far up it is let out for it
CUFF_GAP, CUFF_FADE = 0.0025, 0.06      # a pant leg's hem over a boot or a sock
TUCK_GAP, TUCK_FADE = 0.0015, 0.04      # a vest over the skin, in the pants' waist; and how far up it goes in
NET_GAP = 0.004                         # a net over what is seen through it


class Skin:
    """The body under the clothes: which way is out from it, and where its middle is."""

    def __init__(self, body):
        from scipy.spatial import cKDTree
        self.body = body
        self.tree = cKDTree(body.pos)
        self.edges = np.unique(np.sort(np.concatenate([body.idx[:, [0, 1]], body.idx[:, [1, 2]], body.idx[:, [2, 0]]]),
                                       axis=1), axis=0)

    def out(self, pts):
        """The way out from the skin at each of pts: its normal round the points of it nearest there."""
        d, i = self.tree.query(pts, k=6)
        return unit((self.body.nrm[i] / (d + 0.002)[:, :, None]).sum(1))

    def middle(self, y, side=0):
        """The middle (x, z) of the trunk (side 0) or of a leg (1 the left, -1 the right) at the height y."""
        a, b = self.body.pos[self.edges[:, 0]], self.body.pos[self.edges[:, 1]]
        cut = (a[:, 1] > y) != (b[:, 1] > y)
        a, b = a[cut], b[cut]
        q = a + (b - a) * ((y - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]
        q = q[np.abs(q[:, 0]) < 0.25 if side == 0 else q[:, 0] * side > 0][:, [0, 2]]
        return (q.min(0) + q.max(0)) / 2


PATCH_EDGE, SMALL = 0.02, 0.015         # a pocket's longest edge once it is seated; a button is smaller than this


def upright(q, outer):
    """A pocket (a Prim; outer: its triangles that face out) with its texture the right way round. In the v2
    models' pockets that are another's mirror image (flip_front in their pants_mesh.py) each square of the
    pocket has its part of the texture turned over its diagonal, so that the stitching is in pieces: those are
    turned back. (Told by their squares, which have no point in common with the same texture place.)"""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    t = q.idx[outer]
    A = sp.coo_matrix((np.ones(2 * len(t)), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])),
                      shape=(len(q.pos), len(q.pos)))
    of = connected_components(A, directed=False)[1]
    squares = [np.unique(t[of[t[:, 0]] == k]) for k in np.unique(of[t[:, 0]])]
    if len(squares) < 2 or any(len(s) != 4 for s in squares):
        return q
    uv = q.uv.copy()
    for s in squares:
        lo, hi = q.uv[s].min(0), q.uv[s].max(0)
        a = (q.uv[s] - lo) / np.maximum(hi - lo, 1e-9)
        uv[s] = lo + (1.0 - a[:, ::-1]) * (hi - lo)             # (glTF's v goes down)
    return q.copy(uv=uv)


def seat(it, p, log=log):
    """A garment with what is sewn on it lying on it. The v2 models' pockets are of few triangles, flat between
    points that are on the cloth: on a curve (a seat, a chest) their middles are in it, and all there is to see
    of them is a stitch here and there. Each piece that is sunk like that is made of smaller ones, laid along
    the cloth at the height it was made to have, and moves as the cloth under it does; and a button on it is
    lifted onto it."""
    of, n = pieces(p)
    base = p.subset(of == 0)
    tree = bvh([base])

    def onto(pts):
        """The nearest of the cloth to each of pts: its triangle's points, the share of each, the way out."""
        from mathutils import Vector
        hits = [tree.find_nearest(Vector(q)) for q in pts]
        at, f = np.array([h[0] for h in hits]), np.array([h[2] for h in hits])
        c = base.idx[f]
        a, b, d = (base.pos[c[:, k]] for k in range(3))
        N = np.cross(b - a, d - a)
        area = (N * N).sum(1)
        u = (np.cross(d - b, at - b) * N).sum(1) / area
        v = (np.cross(a - d, at - d) * N).sum(1) / area
        return at, c, np.clip(np.stack([u, v, 1 - u - v], 1), 0, 1), np.array([h[1] for h in hits])

    out, seated = [base], []
    for k in range(1, n):
        q = p.subset(of == k)
        faces = q.pos[q.idx]
        mid = faces.mean(1)
        fn = unit(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]))
        at, _, _, way = onto(mid)
        outer = (fn * way).sum(1) > 0.5
        sunk = outer & (((mid - at) * way).sum(1) < 0.0005)
        flat = np.linalg.norm(fn[outer].mean(0)) > 0.6 if outer.any() else False       # (not a cuff, all round)
        if np.ptp(q.pos, axis=0).max() >= SMALL and flat:
            q = upright(q, outer)
        if np.ptp(q.pos, axis=0).max() < SMALL or not flat or sunk.sum() < 0.12 * outer.sum():
            out.append(q)
            continue
        at, _, _, way = onto(q.pos)
        high = ((q.pos - at) * way).sum(1)
        # (the heights ride along through the splitting in the texture places' stead)
        fine = split(q.copy(uv=np.c_[q.uv, high]), PATCH_EDGE)
        at, c, share, _ = onto(fine.pos)
        _, way, _, joints, weights = blend(base, c, share)
        new = fine.copy(uv=fine.uv[:, :2], joints=joints, weights=weights).moved(at + way * fine.uv[:, 2:])
        out.append(new)
        seated.append(new)
    if seated:
        on = bvh(seated)
        for i, q in enumerate(out):
            if np.ptp(q.pos, axis=0).max() >= SMALL:
                continue
            c = q.pos.mean(0)
            _, corners, share, _ = onto(c[None])
            _, way, _, joints, weights = blend(base, corners, share)
            top = along(on, c - way[0] * 0.01, way[0], 0.02)
            if top:
                lift = top[-1] - 0.01 - 0.0004 - ((q.pos - c) @ way[0]).min()
                if lift > 0:
                    out[i] = q.copy(pos=q.pos + way[0] * lift, joints=np.repeat(joints, len(q.pos), 0),
                                    weights=np.repeat(weights, len(q.pos), 0))
        log(f"{it}: {len(seated)} pockets laid along the cloth")
    return Prim.join(out)


COLLAR = (0.02, 0.025, 0.48, 0.11)      # where the v2 shirts have the leaves of their collars on their texture
COLLAR_GAP = 0.0015                     # those over the shoulders


def under_collar(p, skin):
    """A shirt with the cloth of its shoulders under the leaves of its collar (if it has one): the v2 models' comes
    through them in places, which shows where the two are of different colours."""
    from scipy.spatial import cKDTree
    leaves = PRIZES.within(p, COLLAR)
    if not leaves.any():
        return p
    shoulders = p.subset(~leaves)
    tree, need = bvh([shoulders]), np.zeros(len(shoulders.pos))
    a = split(p.subset(leaves), 0.006)
    tests = np.concatenate([a.pos, a.pos[a.idx].mean(1)])
    for q, way in zip(tests, skin.out(tests)):
        at, _, t, far = tree.ray_cast(tuple(q - way * COLLAR_GAP), tuple(way), 0.012 + COLLAR_GAP)
        if at is not None:
            need[shoulders.idx[t]] = np.maximum(need[shoulders.idx[t]], far)
    # (evened out along the cloth round there)
    near, by = cKDTree(shoulders.pos).query_ball_point(shoulders.pos, 0.03), need
    for _ in range(2):
        by = np.maximum(need, [by[i].mean() for i in near])
    pos = p.pos.copy()
    pos[np.unique(p.idx[~leaves])] -= skin.out(shoulders.pos) * by[:, None]     # (subset keeps the points' order)
    return p.moved(pos)


def let_out(p, others, middle, lo, hi, gap, fade, turns=72, step=0.005):
    """p (a Prim) moved out so that it clears what it is worn over (others, Prims) by gap from the height lo up
    to hi, and less and less over fade above that: straight out from the middle (a function: the (x, z) at a
    height), all its layers alike, by what the innermost of them needs. What is needed is evened out round the
    body, so that a shirt hangs over the belt loops, not into the gaps between them. Returns it, and the most it
    was moved."""
    from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
    its, their = bvh([p]), bvh(others)
    heights = np.arange(lo, hi + step, step)
    mid = np.array([middle(y) for y in heights])
    need = np.full((len(heights), turns), np.nan)
    for i, y in enumerate(heights):
        for k in range(turns):
            a = 2 * np.pi * k / turns
            d = (np.sin(a), 0.0, np.cos(a))
            mine = along(its, (mid[i, 0], y, mid[i, 1]), d, 0.4)
            theirs = along(their, (mid[i, 0], y, mid[i, 1]), d, 0.4)
            if mine:
                need[i, k] = max(theirs[-1] - mine[0] + gap, 0.0) if theirs else 0.0
    for k in range(turns):                  # (below its hem: as at the hem)
        col = need[:, k]
        ok = ~np.isnan(col)
        need[:, k] = np.interp(heights, heights[ok], col[ok]) if ok.any() else 0.0
    need = maximum_filter(need, (5, 9), mode=("nearest", "wrap"))
    need = gaussian_filter(need, (2.0, 2.2), mode=("nearest", "wrap"))
    P = p.pos
    y = np.clip(P[:, 1], lo, hi)
    mx, mz = np.interp(y, heights, mid[:, 0]), np.interp(y, heights, mid[:, 1])
    ang = np.arctan2(P[:, 0] - mx, P[:, 2] - mz)
    by = map_coordinates(need, [(y - lo) / step, (ang / (2 * np.pi) * turns) % turns], order=1,
                         mode="grid-wrap")
    by = by * (1.0 - smoothstep(hi, hi + fade, P[:, 1]))
    return p.moved(P + np.stack([np.sin(ang) * by, np.zeros(len(P)), np.cos(ang) * by], 1)), float(by.max())


def outward(over, under, skin, gap, near, turns=3, reach=0.03):
    """How to let out over (Prims, one after another) so that all of it lies over what it is worn on (under,
    Prims), gap clear of that: the way out from the skin at each of its points, and how far each has to go (metres):
    by what the deepest of it round there needs (within near), evened out along it, so that it keeps its shape."""
    from scipy.spatial import cKDTree
    P = np.concatenate([p.pos for p in over])
    starts = np.cumsum([0] + [len(p.pos) for p in over])
    T = np.concatenate([p.idx + a for p, a in zip(over, starts)])
    # (a long triangle's middle can be in where its corners are not)
    tests = np.concatenate([P, P[T].mean(1)] + [(P[T[:, a]] + P[T[:, b]]) / 2 for a, b in ((0, 1), (1, 2), (2, 0))])
    mine = np.concatenate([np.repeat(np.arange(len(P))[:, None], 3, 1), np.tile(T, (4, 1))])
    out = skin.out(tests)
    need = np.zeros(len(P))
    tree = bvh(under)
    top = max(p.pos[:, 1].max() for p in under) + gap
    for i in np.nonzero(tests[:, 1] < top)[0]:
        outer = along(tree, tests[i], out[i], reach)
        inner = [] if outer else along(tree, tests[i], -out[i], gap)
        n = outer[-1] + gap if outer else gap - inner[0] if inner else 0.0
        need[mine[i]] = np.maximum(need[mine[i]], n)
    kd = cKDTree(P)
    by = np.array([need[q].max() for q in kd.query_ball_point(P, near / 2)])
    for _ in range(turns):
        by = np.maximum(need, [by[q].mean() for q in kd.query_ball_point(P, near)])
    return out[:len(P)], by


def move_with(over, under, much=1.0):
    """over moved by the bones as the points of under (Prims) nearest to its own are, as much of it as much says
    (0..1, for each of its points or for all), the rest as before: a shirt's hem goes with the pants under it,
    however its wearer sits."""
    from scipy.spatial import cKDTree
    k = np.broadcast_to(np.asarray(much, float), len(over.pos))
    U = Prim.join([p.copy(targets=[], names=[]) for p in under])
    n = int(max(U.joints.max(), over.joints.max())) + 1

    def table(p):
        w = np.zeros((len(p.pos), n))
        for j in range(4):
            np.add.at(w, (np.arange(len(p.pos)), p.joints[:, j]), p.weights[:, j])
        return w

    d, i = cKDTree(U.pos).query(over.pos, k=12)
    near = (table(U)[i] / (d + 0.003)[:, :, None]).sum(1)
    near /= near.sum(1, keepdims=True)
    w = k[:, None] * near + (1 - k[:, None]) * table(over)
    joints = np.argsort(-w, axis=1)[:, :4]
    weights = np.take_along_axis(w, joints, 1)
    return over.copy(joints=joints, weights=weights / weights.sum(1, keepdims=True))


def covered(prim, over, skin, depth=0.012, reach=0.06):
    """Which of prim's triangles over (Prims) lies over: straight out from the skin, from a little under the
    triangle's middle and under each of its corners, there is some of over within reach (of the same side of
    the body: a shoe does not cover the other foot's sock)."""
    from mathutils import Vector
    c = np.concatenate([p.pos[p.idx] for p in over]).mean(1)
    trees = {1: bvh(over, c[:, 0] > -0.01), -1: bvh(over, c[:, 0] < 0.01)}
    P = prim.pos[prim.idx]
    mid = P.mean(1)
    out = skin.out(mid)
    lo, hi = c.min(0) - 0.08, c.max(0) + 0.08
    hit = np.zeros(len(P), bool)
    for t in np.nonzero(((mid > lo) & (mid < hi)).all(1))[0]:
        tree = trees[1 if mid[t, 0] > 0 else -1]
        if tree is None:
            continue
        d = Vector(out[t])
        hit[t] = all(tree.ray_cast(Vector(s - out[t] * depth), d, depth + reach)[0] is not None
                     for s in (mid[t], *(mid[t] + 0.7 * (P[t] - mid[t]))))
    return hit


def filled(prim, hit, most=HOLE):
    """hit, some of prim's triangles that something lies over, with the holes in it filled: the triangles it
    leaves out in the middle of those it has, up to most square metres of them together. (Between the legs and
    under the arms, straight out from the skin is not always out through the cloth.)"""
    left = np.nonzero(~hit)[0]
    if not len(left) or not hit.any():
        return hit
    a, b, c = (prim.pos[prim.idx[left, k]] for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    of, n = pieces(prim.copy(idx=prim.idx[left]))
    out = hit.copy()
    out[left[np.bincount(of, area, n)[of] < most]] = True
    return out


def well_inside(prim, hit, margin):
    """Of the triangles of prim that something lies over (hit), those margin or more from any it does not (by their
    middles), and none that touches one of those: a large one may reach out of an opening."""
    from scipy.spatial import cKDTree
    if margin <= 0 or hit.all() or not hit.any():
        return hit
    c = prim.pos[prim.idx].mean(1)
    d, _ = cKDTree(c[~hit]).query(c)
    of = welded([prim])[0][prim.idx]
    return hit & (d > margin) & ~np.isin(of, of[~hit]).any(1)


def cells(hidden, least, may_show, apart=None):
    """The triangles of a piece (or of the body) by what hides them: hidden is {what hides: a mask}, and the
    game leaves out a cell when something that hides it is worn. A cell of fewer than least triangles goes
    with the largest one that some of the same things hide (and no other): its triangles are drawn then under
    the rest of them, so only those (may_show, a function) which nothing would come through are left out.
    apart: a value for each triangle that keeps cells apart. Returns [(value, what hides it, triangles)]."""
    names = sorted(hidden)
    n = len(next(iter(hidden.values()))) if hidden else len(apart)
    by = {}
    for t in range(n):
        key = (0 if apart is None else apart[t], frozenset(g for g in names if hidden[g][t]))
        by.setdefault(key, []).append(t)
    done = set()
    while True:
        small = [k for k in by if len(by[k]) < least and k not in done]
        if not small:
            break
        k = min(small, key=lambda k: (len(by[k]), sorted(k[1])))
        to = [q for q in by if q != k and q[0] == k[0] and q[1] < k[1] and all(may_show(g) for g in k[1] - q[1])]
        if to:
            by[max(to, key=lambda q: (len(q[1]), len(by[q]), sorted(q[1])))] += by.pop(k)
        else:
            done.add(k)
    return [(a, sorted(g), np.array(sorted(t))) for (a, g), t in
            sorted(by.items(), key=lambda kv: (kv[0][0], len(kv[0][1]), -len(kv[1]), sorted(kv[0][1])))]


def layers(worn, skin, log=log):
    """What hides what among the pieces themselves. worn: {item: [Prims, one for each of its materials]}.
    Returns the parts to draw, [(name, Prim)] - an item's own name for the part of it that nothing hides,
    then its cells - and {item: the names of the cells it hides}."""
    parts, hides, drawn = [], {}, {}
    for it, prims in worn.items():
        overs = [o for o in worn if slot_of(o) in UNDER.get(slot_of(it), ()) and o not in SHEER]
        whole = Prim.join([p.copy(targets=[], names=[]) for p in prims])
        hidden = {o: well_inside(whole, covered(whole, worn[o], skin), MARGIN[slot_of(o)]) for o in overs}
        hidden = {o: h for o, h in hidden.items() if h.any()}
        of = np.concatenate([np.full(len(p.idx), k) for k, p in enumerate(prims)])
        starts = np.cumsum([0] + [len(p.idx) for p in prims])
        cut = cells(hidden, LEAST_CLOTH, lambda g: True, of)
        for n, (k, by, tris) in enumerate(sorted(cut, key=lambda c: (len(c[1]), c[0]))):
            name = it if n == 0 else f"{it}~{n}"
            parts.append((name, prims[k].subset(tris - starts[k])))
            for o in by:
                hides.setdefault(o, []).append(name)
        drawn[it] = len(cut)
    log("in cells: " + ", ".join(f"{i} {n}" for i, n in drawn.items() if n > 1))
    return parts, hides


def off_the_feet(p, model):
    """A pair of pants moved by the shins where the feet moved it: its hems hang from those, and stay where they
    are as an ankle bends, like the top of a boot."""
    bones = [model.fit_bone(name) for name in model.names]
    to = np.arange(len(bones))
    for side in ("Left", "Right"):
        for k, bone in enumerate(bones):
            if bone in (side + "Foot", side + "ToeBase"):
                to[k] = bones.index(side + "Leg")
    return p.copy(joints=to[p.joints])


def fit(clothes, socks, model, skin, log=log):
    """The clothes ({item: Prim}, each made to be seen on the bare body) made to be worn together: each shirt's
    hem let out over the waists of all the pants, and moving with them; each pair of pants' hems let out over
    the boots, the high-tops and the socks (socks, Prims)."""
    clothes = {it: off_the_feet(p, model) if slot_of(it) == "pants" else p for it, p in clothes.items()}
    pants = [p for it, p in clothes.items() if slot_of(it) == "pants"]
    shoes = [p for it, p in clothes.items() if slot_of(it) == "shoes"]
    top = max(p.pos[:, 1].max() for p in pants)
    out = dict(clothes)
    said = []
    for it, p in clothes.items():
        if slot_of(it) == "pants":
            left = p.pos[p.idx].mean(1)[:, 0] > 0
            low = p.pos[:, 1].min()
            pos, most = p.pos.copy(), 0.0
            for side, mine in ((1, left), (-1, ~left)):
                theirs = [q.subset(q.pos[q.idx].mean(1)[:, 0] * side > 0) for q in shoes + socks]
                hi = max(q.pos[:, 1].max() for q in theirs[:len(shoes)])
                leg = p.subset(mine)
                new, by = let_out(leg, theirs, lambda y: skin.middle(y, side), low - 0.005, hi, CUFF_GAP, CUFF_FADE)
                pos[np.unique(p.idx[mine])] = new.pos       # (subset keeps the points' order)
                most = max(most, by)
            out[it] = p.moved(pos)
            said.append(f"{it} hems {most * 1000:.0f} mm")
    for it, p in clothes.items():
        if slot_of(it) == "shirt":
            low = p.pos[:, 1].min()
            new, most = let_out(p, pants, skin.middle, low - 0.005, top, WAIST_GAP, WAIST_FADE)
            out[it] = move_with(new, pants, 1.0 - smoothstep(top - 0.01, top + 0.06, new.pos[:, 1]))
            said.append(f"{it} hem {most * 1000:.0f} mm")
    log("let out to be worn over one another: " + ", ".join(said))
    return out


def dressed(clothes, under, model, skin, log=log):
    """The clothes ({item: Prim}, as the v2 models have them) and the prizes made from them, as they are worn over
    under ({item: [Prims]}: undershirts, underwear and socks): pockets seated, nets outside what is seen through
    them, hems let out over what is under those. {item: [(what it is made of, Prim)]}: "cloth", its own textures,
    or a material of the earlier wardrobe."""
    prizes = PRIZES.meshes(clothes, model, lambda it, p: seat(it, p, log))
    whole = {it: p if slot_of(it) == "shoes" else seat(it, p, log) for it, p in clothes.items()}
    whole.update((it, Prim.join([p for _, p in parts])) for it, parts in prizes.items())
    whole.update((it, under_collar(p, skin)) for it, p in whole.items() if slot_of(it) == "shirt")
    for it, (slot, reach) in SHEER.items():
        p = whole[it]
        way, by = outward([p], [q for u, qs in under.items() if slot_of(u) == slot for q in qs], skin, NET_GAP, 0.03,
                          reach=reach)
        whole[it] = move_with(p.moved(p.pos + way * by[:, None]), [skin.body])      # (as the skin and those do)
        log(f"{it} let out by up to {by.max() * 1000:.0f} mm over what is under it")
    whole = fit(whole, [p for u, prims in under.items() if slot_of(u) == "socks" for p in prims], model, skin, log)
    made = {it: [("cloth", p)] for it, p in whole.items() if it not in prizes}
    for it, parts in prizes.items():
        # (fitting moves points and turns no triangle: they are as they were joined)
        ends = np.cumsum([0] + [len(p.idx) for _, p in parts])
        made[it] = [(of, whole[it].subset(slice(a, b))) for (of, _), a, b in zip(parts, ends, ends[1:])]
    return made


def tuck(tops, pants, skin):
    """Each of tops (Prims: a vest, worn with no shirt) that reaches into the pants held close to the skin there,
    to go into every one of them."""
    top = max(p.pos[:, 1].max() for p in pants)
    body = bvh([skin.body])
    done = []
    for p in tops:
        pos = p.pos.copy()
        for i in np.nonzero(pos[:, 1] < top + TUCK_FADE)[0]:
            at, n, _, _ = body.find_nearest(tuple(pos[i]))
            n = np.array(n)
            off = float((pos[i] - np.array(at)) @ n) - TUCK_GAP
            pos[i] -= n * off * (1.0 - smoothstep(top, top + TUCK_FADE, pos[i, 1]))
        done.append(p.moved(pos))
    return done


HAIR_GAP = 0.005                        # long hair over a shirt's back
HOODED = ("shirt_hoodie",)              # long hair goes into the hood of these


def lay_over(hair, shirts, skin, nape):
    """Long hair (its Prims, as made for the bare back) let out so that it lies over shirts (Prims), not in
    them, and stays there: behind, below the nape (its height), it moves with the back and no more with the head.
    Returns it, and the most it was let out."""
    P = np.concatenate([p.pos for p in hair])
    out, by = outward(hair, shirts, skin, HAIR_GAP, 0.03)
    new = P + out * by[:, None]
    behind = (1.0 - smoothstep(nape - 0.06, nape + 0.04, P[:, 1])) * (1.0 - smoothstep(-0.04, 0.0, P[:, 2]))
    starts = np.cumsum([0] + [len(p.pos) for p in hair])
    return [move_with(p.moved(new[a:b]), shirts, behind[a:b]) for p, a, b in zip(hair, starts, starts[1:])], \
        float(by.max())


def into_hood(hair, nape):
    """Long hair (its Prims) as it is worn with a hood down behind: it goes into the hood, and what would be
    under it there, below the nape (its height), is left out."""
    c = [p.pos[p.idx].mean(1) for p in hair]
    return [p.subset(~((q[:, 1] < nape + 0.01) & (q[:, 2] < 0))) for p, q in zip(hair, c)]


# ================================================================== socks
# how far up the leg each reaches, of the way from the ankle to the knee, and how high its striped band is (metres),
# as the earlier wardrobe's
SOCKS = {"socks_ankle": (0.10, 0.020), "socks_crew": (0.50, 0.045), "socks_knee": (0.90, 0.050)}
SOCK_THICK = 0.0018                     # over the skin
SOCK_TILE, SOCK_TURNS = 0.06, 5         # the knit's tile (metres along the leg), and how many go round it


def sock_top(model, it):
    """The height a sock reaches up to."""
    ankle, knee = model.bone("LeftFoot")[1], model.bone("LeftLeg")[1]
    return ankle + SOCKS[it][0] * (knee - ankle)


def in_sock(model, it, body):
    """The triangles of the body that a sock hides: all of it that is wholly in there (it is made of the skin
    itself, so nothing comes through), but for a little under its top."""
    return (body.pos[body.idx][:, :, 1] < sock_top(model, it) - 0.01).all(1)


def toe_cap(foot, front, fade=0.012):
    """A foot (a Prim, one side's) with its toes in one sock: what is stretched over all of it in front of the
    height front along the foot (z), in place of the toes, and the foot behind brought out to that over fade."""
    from mathutils.bvhtree import BVHTree
    from scipy.spatial import ConvexHull
    at = np.nonzero(foot.pos[:, 2] > front - fade)[0]
    hull = ConvexHull(foot.pos[at])
    keep = hull.equations[:, 2] > -0.9                      # (not where it is cut off behind)
    tri, facing = at[hull.simplices[keep]], hull.equations[keep, :3]
    a, b, c = (foot.pos[tri[:, k]] for k in range(3))
    turned = (np.cross(b - a, c - a) * facing).sum(1) < 0
    tri[turned] = tri[turned][:, ::-1]
    cap = foot.copy(idx=tri).subset(slice(None))
    cap.nrm = surface_normals([cap], cap.pos)
    tree = BVHTree.FromPolygons([tuple(v) for v in foot.pos], [tuple(t) for t in tri], all_triangles=True)
    pos, nrm = foot.pos.copy(), foot.nrm.copy()
    much = smoothstep(front - fade, front, pos[:, 2])
    for i in np.nonzero(much > 0)[0]:
        on, _, k, _ = tree.find_nearest(tuple(pos[i]))
        pos[i] += much[i] * (np.array(on) - pos[i])
        nrm[i] = unit((1 - much[i]) * nrm[i] + much[i] * facing[k])
    behind = foot.copy(pos=pos, nrm=nrm).subset(~(much[foot.idx] == 1).all(1))
    return Prim.join([behind, cap])


def around(p, leg, ankle):
    """p (a part of a sock) with the knit's texture round it: up the leg, and along the foot (their middles: leg,
    a function of the height; the ankle's height), each triangle's corners the same way round."""
    c = p.pos[p.idx].reshape(-1, 3)
    side = np.where(p.pos[p.idx].mean(1)[:, 0] > 0, 1, -1).repeat(3)
    mid = np.zeros((len(c), 2))
    for s in (1, -1):
        heights = np.linspace(ankle, c[:, 1].max() + 0.001, 12)
        m = np.array([leg(y, s) for y in heights])
        for k in (0, 1):
            mid[side == s, k] = np.interp(c[side == s, 1], heights, m[:, k])
    foot = 1.0 - smoothstep(ankle - 0.03, ankle + 0.02, c[:, 1])
    round_leg = np.arctan2(c[:, 0] - mid[:, 0], c[:, 2] - mid[:, 1])
    round_foot = np.arctan2(c[:, 0] - mid[:, 0], c[:, 1] - 0.4 * ankle)
    uv = []
    for angle, way in ((round_leg, c[:, 1]), (round_foot, ankle - c[:, 2])):
        a = angle.reshape(-1, 3)
        a = a[:, :1] + (a - a[:, :1] + np.pi) % (2 * np.pi) - np.pi
        uv.append(np.c_[a.reshape(-1) / (2 * np.pi) * SOCK_TURNS, way / SOCK_TILE])
    uv = uv[0] * (1 - foot)[:, None] + uv[1] * foot[:, None]
    i = p.idx.reshape(-1)
    return Prim(p.pos[i], p.nrm[i], uv, p.joints[i], p.weights[i], np.arange(len(i)).reshape(-1, 3), p.material).weld()


def socks(model, skin, knit, stripes):
    """The socks (their earlier materials: knit and stripes), made on the v2 feet and legs: the skin itself a
    little way out, the toes in one, cut off level at the top with the band of stripes under it. {item: [Prims]}"""
    ankle, knee = model.bone("LeftFoot")[1], model.bone("LeftLeg")[1]
    legs, _ = cut(skin.body.copy(targets=[], names=[]), skin.body.pos[:, 1] - knee)
    left = legs.pos[legs.idx].mean(1)[:, 0] > 0
    whole = Prim.join([toe_cap(legs.subset(of), model.bone(toe)[2])
                       for of, toe in ((left, "LeftToeBase"), (~left, "RightToeBase"))])
    whole.pos = whole.pos + whole.nrm * SOCK_THICK
    made = {}
    for it, (_, band) in SOCKS.items():
        top = sock_top(model, it)
        low, _ = cut(whole, whole.pos[:, 1] - top)
        low, high = cut(low, low.pos[:, 1] - top + band)
        low, high = around(low, skin.middle, ankle), around(high, skin.middle, ankle)
        high.uv[:, 1] = (top - high.pos[:, 1]) / band
        made[it] = [low.copy(material=knit), high.copy(material=stripes)]
    return made


# ================================================================== necklaces
# how far below the shoulder joints each hangs in front, metres (as lobby_characters.py's make_jewelry has it)
NECKLACES = {"chain": 0.021, "pendant": 0.066, "badge": 0.071}
COLLARED = ("shirt_buttondown", "shirt_hoodie", "shirt_flannel", "shirt_sheriff")   # worn under these at the back
CHAIN_THICK = 0.0019                    # its radius
CHAIN_GAP = 0.0012                      # between what it lies on and a chain, or what hangs from it


def tube(path, thick, sides=5):
    """A closed tube of radius thick along path (points)."""
    n = len(path)
    t = unit(np.roll(path, -1, 0) - np.roll(path, 1, 0))
    a = path - path.mean(0)
    a = unit(a - t * (a * t).sum(1, keepdims=True))
    b = np.cross(t, a)
    ang = 2 * np.pi * np.arange(sides) / sides
    ring = np.cos(ang)[None, :, None] * a[:, None] + np.sin(ang)[None, :, None] * b[:, None]
    i, j = np.meshgrid(np.arange(n), np.arange(sides), indexing="ij")
    i1, j1 = (i + 1) % n, (j + 1) % sides
    q = np.stack([i * sides + j, i1 * sides + j, i1 * sides + j1, i * sides + j1], -1).reshape(-1, 4)
    idx = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    pos, nrm = (path[:, None] + ring * thick).reshape(-1, 3), ring.reshape(-1, 3)
    # (facing out: the triangles as the normals)
    fn = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])
    if (fn * nrm[idx[:, 0]]).sum() < 0:
        idx = idx[:, ::-1]
    m = len(pos)
    return Prim(pos, nrm, np.zeros((m, 2)), np.zeros((m, 4), np.int64), np.tile([1.0, 0, 0, 0], (m, 1)), idx, None)


def collar(shirt, neck):
    """Which triangles of a shirt are its collar or its hood: those of the pieces it is cut in that lie round the
    neck (its joint at the height neck) and reach no further."""
    of, n = pieces(shirt, at_seams=True)
    round_it = []
    for k in range(n):
        P = shirt.pos[shirt.idx[of == k]].reshape(-1, 3)
        round_it.append(P[:, 1].min() > neck - 0.14 and np.abs(P[:, 0]).max() < 0.15 and np.ptp(P[:, 2]) > 0.1)
    return np.array(round_it)[of]


def hung(over, low, model, skin, collared=False, front=49, behind=23):
    """Where a chain lies that hangs in front down to the height low, a closed path: round the back of the neck
    and over the shoulders beside it, then down over the chest, on the skin or on what is worn over it (over, a
    Prim or None) - but under the collar or the hood of a shirt that has one (collared)."""
    neck = model.bone("Neck")[1]
    z = float(skin.middle(neck)[1])
    body = bvh([skin.body])
    cloth, leaf = None if over is None else bvh([over]), None
    if collared:
        of = collar(over, neck)
        cloth, leaf = bvh([over.subset(~of)]), bvh([over.subset(of)])

    def first(origin, way, trees):
        at = [along(t, origin, way, 0.6)[:1] for t in trees if t is not None]
        at = [a[0] for a in at if a]
        return min(at) if at else None

    def beside(way):
        """How wide the neck is that way, where the shoulders begin."""
        for y in np.arange(neck - 0.02, neck + 0.05, 0.003):
            r = along(body, (0, y, z), way, 0.2)
            if r and r[0] < 0.078:
                return r[0]
        return 0.07

    wide, back = beside((1, 0, 0)) + 0.004, beside((0, 0, -1)) + 0.002
    behind_on = [body]
    if over is not None and not collared:
        # (outside the band of its neck, or on its straps)
        rim = over.pos[(np.abs(over.pos[:, 2] - z) < 0.03) & (np.abs(over.pos[:, 0]) < 0.12)]
        if len(rim) and rim[:, 1].max() > neck - 0.05:
            wide = max(wide, abs(rim[rim[:, 1].argmax()][0]) + 0.017)
        rim = over.pos[(np.abs(over.pos[:, 0]) < 0.02) & (over.pos[:, 2] < z)]
        if len(rim) and rim[:, 1].max() > neck - 0.02:
            back = max(back, z - rim[rim[:, 1].argmax()][2] + 0.012)
        behind_on = [body, cloth]
    lift, high, far = CHAIN_THICK + CHAIN_GAP, neck + 0.045, z + 0.4
    behind_it = []
    for a in np.linspace(0, np.pi, behind + 2):                 # behind: down onto it, along an oval round the neck
        x, w = np.cos(a) * wide, z - np.sin(a) * back
        d = first((x, high, w), (0, -1, 0), behind_on)
        behind_it.append((x, high - (0.03 if d is None else d) + lift, w))
    left, right = behind_it[0], behind_it[-1]
    before, most = [], []                                       # in front: back onto it, along a hanging curve
    for x in np.linspace(-wide, wide, front + 2)[1:-1]:
        side = right if x < 0 else left
        y = low + (side[1] - low) * (x / wide) ** 2
        on, under = first((x, y, far), (0, 0, -1), [body, cloth]), first((x, y, far), (0, 0, -1), [leaf])
        on = 0.4 if on is None else on
        before.append((x, y, far - on + lift))
        most.append(np.inf if under is None or under > on else far - under - lift)      # (what of it lies outside)
    path, most = np.array(behind_it + before), np.array(most)
    n = len(behind_it)
    least = path.copy()
    for _ in range(4):                                          # evened out, but never into what it lies on
        path = (np.roll(path, 1, 0) + 2 * path + np.roll(path, -1, 0)) / 4
        path[n:, 2] = np.minimum(np.maximum(path[n:, 2], least[n:, 2]), most)
        path[:n, 1] = np.maximum(path[:n, 1], least[:n, 1])
    return path


def hang(prims, hung_at, up, out, low, on):
    """prims (what hangs from a chain, whole: with the chain's lowest point at hung_at, up and out from the chest as
    given) hung by their ring from low, a chain's lowest point on the v2 body, flat on what is under them there (on,
    Prims: the skin and the cloth), none of them in that."""
    trees = [bvh([p]) for p in on]

    def under(at, way):
        hits = [t.ray_cast(tuple(at - 0.12 * way), tuple(way), 0.24) for t in trees]
        hits = [h for h in hits if h[0] is not None]
        return min(hits, key=lambda h: h[3]) if hits else None

    # their own axes: across, up, and out from what they lie on (their thinnest way)
    Q = np.concatenate([p.pos for p in prims])
    mid = Q.mean(0)
    flat = np.linalg.svd(Q - mid, full_matrices=False)[2][2]
    flat = flat if flat.dot(out) > 0 else -flat
    lift = unit(up - flat * up.dot(flat))
    A = np.stack([np.cross(lift, flat), lift, flat], 1)
    Q = (Q - mid) @ A
    ring = Q[:, 1].argmax()
    want = low[1] + (mid - hung_at) @ lift + Q[ring, 1]         # how high the ring's top is
    half = np.abs(Q[:, :2]).max(0) * 0.6
    y = want - Q[ring, 1]
    for _ in range(3):
        c = np.array([0.0, y, low[2]])
        hits = [under(c + (a * half[0], b * half[1], 0), np.array([0, 0, -1.0]))
                for a, b in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]
        n = sum(np.array(h[1]) * np.sign(h[1][2]) for h in hits if h)
        n = unit(np.array([0.0, n[1], n[2]]))
        B = np.stack([[1.0, 0, 0], np.cross(n, [1.0, 0, 0]), n], 1)
        c = np.array(hits[0][0])
        at = Q @ B.T + c
        deep = [(np.array(h[0]) - a) @ n for h, a in ((under(a, -n), a) for a in at) if h]
        c = c + n * (max(deep) + CHAIN_GAP)
        y += want - (Q[ring] @ B.T + c)[1]
    # (they move whole, as what is under their middle does)
    one = move_with(Prim(c[None], n[None], np.zeros((1, 2)), np.zeros((1, 4), np.int64), np.array([[1.0, 0, 0, 0]]),
                         np.zeros((0, 3), np.int64), None), on[-1:])
    return [p.copy(pos=(p.pos - mid) @ A @ B.T + c, nrm=p.nrm @ A @ B.T, joints=np.repeat(one.joints, len(p.pos), 0),
                   weights=np.repeat(one.weights, len(p.pos), 0)) for p in prims]


def necklaces(old, overs, model, skin):
    """The necklaces, hung on the skin and over each of overs ({item: Prim}, shirts and undershirts): {name:
    [(material's index in the earlier model, Prim)]}, necklace_chain, necklace_chain@shirt_hoodie and so on. The
    chains are made here; what hangs from one (the pendant's stone in its setting, the sheriff's star) is the
    earlier wardrobe's (old, its model). One that lies over something as it does on the skin (a chain above a
    bandeau) has none of its own for it."""
    made = {}
    body = skin.body.copy(targets=[], names=[])
    for style, drop in NECKLACES.items():
        prims = [p for name, p, _ in old.parts if name == "necklace_" + style]
        of, _ = pieces(prims[0])
        chain = prims[0].subset(of == 0).pos
        hangs = ([prims[0].subset(of != 0)] if of.any() else []) + prims[1:]
        for it, over in [(None, None)] + list(overs.items()):
            path = hung(over, model.bone("LeftArm")[1] - drop, model, skin, it in COLLARED)
            on = [body] if over is None else [body, over]
            # (a shirt covers all that is under a chain; an undershirt does not)
            by = [over] if it is not None and slot_of(it) == "shirt" else on
            parts = {prims[0].material: [move_with(tube(path, CHAIN_THICK), by)]}
            if hangs:
                for p in hang(hangs, chain[(chain @ old.up).argmin()], old.up, old.fwd,
                              path[path[:, 1].argmin()], on):
                    parts.setdefault(p.material, []).append(p)
            parts = [(mi, Prim.join(ps)) for mi, ps in parts.items()]
            bare = made.get("necklace_" + style)
            if bare is None or max(np.abs(a.pos - b.pos).max() for (_, a), (_, b) in zip(bare, parts)) > 0.0005:
                made["necklace_" + style + ("" if it is None else "@" + it)] = parts
    return made


if __name__ == "__main__":
    clothes_textures(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "export"))
