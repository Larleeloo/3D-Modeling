"""
Detailed eyes for the feminine jump model, in swappable variants.

The Tripo face paints its eyes onto a shallow dish in the face: iris, pupil and
white are all texture on a skin-coloured surface. This replaces that with real
eyeballs a game character can use:

  1. LIDS      the lid opening of each painted eye (measured off the texture)
               gets new eyelid skin ("Eyelids", body material, head weight):
               a clean ring mesh laid onto the eyeball at the margin and onto
               the face at its edge, textured with the face texture projected
               from the front, so the painted liner stays. The old surface
               there (painted dish, flattened lash pieces) is pushed back out
               of sight - nothing is deleted, so the body keeps its vertex
               order, UVs and weights. A separate lid mesh can take blink
               shape keys later. The skin shader's wet coat for the painted
               eyes is switched off (it only made the lash pieces sparkle).
  2. EYEBALLS  one UV-mapped eyeball per side with a cornea bulge, skinned to a
               new eye bone (eye.L / eye.R under mixamorig:Head), so the eyes
               follow the head and can be aimed by rotating the bone.
  3. VARIANTS  eye sets, each a collection under "Eyes":
                   Eyes_A_Hazel      warm hazel, round pupil (the default)
                   Eyes_B_IceBlue    pale blue-grey, dark limbal ring, small pupil
                   Eyes_C_AmberSlit  glowing amber, vertical slit pupil
                   Eyes_D_Brown .. Eyes_Q_RoyalBlue   an iris in each hair
                                     colour, for close-ups (the pixel-art
                                     sprites colour the whole eye instead)
               They share the eye bones and geometry and differ in their iris
               texture (generated here, written to eye_textures/ and packed).
               Only one is active: tick its checkbox in the Outliner (and
               untick the others), or run the "eye_variants.py" text in the
               file: set_eye_variant("B").

Usage (edits the file in place unless another output path is given):
  blender -b feminine_model_jump_shirt_clothsim.blend --factory-startup \\
      --python feminine_model_eyes.py -- feminine_model_jump_shirt_clothsim.blend [variant=A]

On a file that already has the eyes (eye.L / eye.R exist) it only builds
the variant sets that are missing - add a variant to VARIANTS and rerun
(variants=D,E rebuilds those, variants=all every set). Once set A exists the
other sets are copies of its eyeballs with their own iris. (The next step,
feminine_model_face_rebuild.py, folds the lids into a rebuilt face, removes the
Eyelids object and re-seats the eyes; rerunning this script after it still only
rebuilds the variant sets, on the eye bones it left.)
Spaces: the rig's bone REST space (Z up, +X the character's left, -Y forward).
"""

import bpy
import math
import os
import sys
import numpy as np
from mathutils import Vector



sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feminine_model_jump_build as B            # noqa: E402
import feminine_model_face_hair_pants as FH      # noqa: E402  (space and mesh helpers)

log = B.log
smoothstep = FH.smoothstep
HERE = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(HERE, "eye_textures")

# The painted eyes, measured off a front view of the face texture (rest units):
# the lid corners, the highest point of the upper lid margin (the lower edge of
# the painted liner), the lowest point of the lower one, and the iris centre.
# The face mesh sits ~0.3 off centre, so the two eyes are not mirror images.
EYES = {
    "L": dict(inner=(0.95, 42.40), outer=(3.35, 42.85), upper=(2.05, 43.16),
              lower=(2.35, 41.97), iris=(2.08, 42.60)),
    "R": dict(inner=(-1.68, 42.35), outer=(-3.92, 42.75), upper=(-2.70, 43.05),
              lower=(-2.60, 41.90), iris=(-2.70, 42.55)),
}
LID_FULLNESS = 0.85        # < 1: lids rounder than a sine arch towards the corners
EYE_R_SCALE = 0.95         # eyeball radius over half the opening's width
FACE_CLEAR = 0.04          # the face round the opening stays this far in front of the ball
CORNEA_BULGE = 0.055       # the cornea stands this far (x radius) over the eyeball
CORNEA_DEG = 30.0          # ...over this angle from the gaze axis
LID_GAP = 0.012            # the lid margin sits this far in front of the eye
BEHIND = 0.10              # the old surface ends at least this far behind eye / lid
LID_SEGS = 96              # lid mesh: segments round the opening
LID_RINGS = (-0.02, 0.0, 0.05, 0.12, 0.22, 0.35, 0.5, 0.68, 0.86, 1.0, 1.2)
#   rings as a fraction of the reach past the opening; the first is the lip
#   tucked under the margin, the last overlaps the face it joins
LID_REACH = (0.72, 0.55, 0.72, 0.42)   # past the opening: up, down, temple, nose
LID_BLEND = 0.55           # the lid turns from the eye's curve to the face's over this
LID_OVER = 0.02            # the outer lid lies this far in front of the face it overlaps
LID_TUCK = 0.006           # ...and its rim this far under it
LID_LIP_IN, LID_LIP_BACK = 0.035, 0.07   # the lip: into the opening, back into the socket
LID_KEEP_PROUD = 0.10      # old skin above the eye standing this far over the lid is kept (the brows)
ROUGH_FLOOR = 0.3          # skin roughness floor once the painted eyes are gone
UV_AGREE = 0.004           # texture lookups this close (UV units) are the same piece of the atlas
EYE_SEGS, EYE_RINGS_FRONT, EYE_RINGS_BACK = 48, 18, 16
UV_HI_DEG, UV_HI_R = 32.0, 0.36   # the front 32 deg get the inner 72% of the texture
TEX_SIZE = 1024

VARIANTS = {
    "A": dict(name="Hazel", iris_deg=25.0, pupil=("round", 0.34),
              limbus=(0.030, 0.020, 0.010), outer=(0.085, 0.055, 0.022), mid=(0.28, 0.17, 0.055),
              inner=(0.33, 0.30, 0.085), fibre=(0.55, 0.40, 0.16), fibre_amt=0.45, crypts=0.35,
              sclera=(0.64, 0.59, 0.55), emission=0.0),
    "B": dict(name="IceBlue", iris_deg=24.0, pupil=("round", 0.27),
              limbus=(0.020, 0.035, 0.065), outer=(0.10, 0.20, 0.33), mid=(0.33, 0.48, 0.64),
              inner=(0.50, 0.58, 0.62), fibre=(0.80, 0.88, 0.95), fibre_amt=0.60, crypts=0.20,
              sclera=(0.64, 0.62, 0.62), emission=0.0),
    "C": dict(name="AmberSlit", iris_deg=27.0, pupil=("slit", 0.13, 0.86),
              limbus=(0.07, 0.015, 0.002), outer=(0.30, 0.055, 0.006), mid=(0.72, 0.26, 0.018),
              inner=(0.95, 0.58, 0.07), fibre=(1.0, 0.78, 0.25), fibre_amt=0.50, crypts=0.15,
              sclera=(0.66, 0.60, 0.52), emission=0.35),
}


def hair_colour_irises():
    """An iris for each of the hair colours (feminine_model_hair_styles.py's
    HAIR_COLORS, royal blue included), for close-ups: its roots in the dark
    outer ring, its lengths and ends towards the pupil and in the fibres."""
    import feminine_model_hair_styles as HS
    out = {}
    for i, (_k, c) in enumerate(sorted(HS.HAIR_COLORS.items())):
        root, mid, tip = (np.array(c[p]) for p in ("root", "mid", "tip"))
        key = chr(ord("D") + i)
        out[key] = dict(name=c["name"], iris_deg=25.0, pupil=("round", 0.31),
                        limbus=tuple(root * 0.45), outer=tuple(0.5 * root + 0.5 * mid),
                        mid=tuple(mid), inner=tuple(np.clip(0.55 * mid + 0.55 * tip, 0, 1)),
                        fibre=tuple(np.clip(tip * 1.15 + 0.04, 0, 1)), fibre_amt=0.5, crypts=0.3,
                        sclera=(0.64, 0.60, 0.56), emission=0.0)
    return out


VARIANTS.update(hair_colour_irises())


# ================================================================ lid shapes
def lid_curve(sh, which, n=80):
    """Upper or lower lid margin, inner corner -> outer corner, as (x, z)."""
    I, O = np.array(sh["inner"], float), np.array(sh["outer"], float)
    L = np.linalg.norm(O - I)
    e = (O - I) / L
    nrm = np.array([-e[1], e[0]])
    if nrm[1] < 0:
        nrm = -nrm
    pk = np.array(sh[which], float) - I
    tp = float(np.clip(pk @ e / L, 0.15, 0.85))
    g = math.log(0.5) / math.log(tp)                 # sin(pi t^g) peaks at t = tp
    t = np.linspace(0.0, 1.0, n)
    bump = np.sin(np.pi * t ** g) ** LID_FULLNESS
    return I[None] + (t * L)[:, None] * e[None] + (float(pk @ nrm) * bump)[:, None] * nrm[None]


def opening(sh):
    """Closed polygon of the lid opening (x, z)."""
    U, Lo = lid_curve(sh, "upper"), lid_curve(sh, "lower")
    return np.concatenate([U, Lo[::-1][1:-1]])


# ================================================================ the eyeball
def cornea(theta):
    """Radial bulge of the cornea over the eyeball, as a fraction of its radius."""
    tc = math.radians(CORNEA_DEG)
    return CORNEA_BULGE * np.where(theta < tc, np.cos(0.5 * np.pi * np.clip(theta / tc, 0, 1)) ** 2, 0.0)


def front_depth(c, R, x, z):
    """y of the eye's front surface (with the cornea) seen along +y, NaN off it."""
    r2 = (x - c[0]) ** 2 + (z - c[2]) ** 2
    ok = r2 < R * R
    s = np.sqrt(np.clip(R * R - r2, 0, None))
    th = np.arcsin(np.clip(np.sqrt(r2) / R, 0, 1))
    y = c[1] - s * (1.0 + cornea(th)) - 0.0
    return np.where(ok, y, np.nan)


def uv_radius(theta):
    hi = math.radians(UV_HI_DEG)
    return np.where(theta <= hi, UV_HI_R * theta / hi,
                    UV_HI_R + (0.5 - UV_HI_R) * (theta - hi) / (math.pi - hi))


def uv_theta(r):
    hi = math.radians(UV_HI_DEG)
    return np.where(r <= UV_HI_R, r / UV_HI_R * hi,
                    hi + (r - UV_HI_R) / (0.5 - UV_HI_R) * (math.pi - hi))


def eyeball_mesh(c, R):
    """Vertices (rest space), faces and per-vertex UVs of an eyeball looking
    along -Y. The UVs are a polar map about the gaze axis (no seam): the iris
    is the middle of the texture."""
    th = np.concatenate([np.linspace(0, math.radians(UV_HI_DEG), EYE_RINGS_FRONT + 1)[1:],
                         np.linspace(math.radians(UV_HI_DEG), math.pi, EYE_RINGS_BACK + 1)[1:-1]])
    ph = np.linspace(0, 2 * np.pi, EYE_SEGS, endpoint=False)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    rad = R * (1.0 + cornea(TH))
    # gaze axis -Y; phi = 0 towards +X, 90 deg towards +Z (up)
    dx, dz, dy = np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), -np.cos(TH)
    V = [np.array([c[0], c[1] - R * (1 + CORNEA_BULGE), c[2]])]
    V += list(np.stack([c[0] + rad * dx, c[1] + rad * dy, c[2] + rad * dz], -1).reshape(-1, 3))
    V.append(np.array([c[0], c[1] + R, c[2]]))
    V = np.array(V)
    ru = uv_radius(TH)
    UV = [(0.5, 0.5)] + list(np.stack([0.5 + ru * np.cos(PH), 0.5 + ru * np.sin(PH)], -1).reshape(-1, 2))
    UV.append((0.5 + 0.5, 0.5))           # the back pole is never seen
    UV = np.array(UV)
    nr, ns = len(th), EYE_SEGS
    idx = lambda i, j: 1 + i * ns + (j % ns)
    F = [(0, idx(0, j), idx(0, j + 1)) for j in range(ns)]
    for i in range(nr - 1):
        for j in range(ns):
            F.append((idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)))
    back = len(V) - 1
    F += [(idx(nr - 1, j), back, idx(nr - 1, j + 1)) for j in range(ns)]
    return V, F, UV


# ================================================================ textures
def _srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def _mix(a, b, t):
    t = np.clip(t, 0.0, 1.0)[..., None]
    return a * (1 - t) + b * t


def iris_texture(v, seed):
    """RGBA (linear RGB, A = iris mask) for one variant, laid out for uv_radius()."""
    rs = np.random.default_rng(seed)
    n = TEX_SIZE
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n
    ux, uy = xx - 0.5, yy - 0.5
    r = np.hypot(ux, uy)
    phi = np.arctan2(uy, ux)
    theta = uv_theta(np.minimum(r, 0.5))
    ti = math.radians(v["iris_deg"])
    rho = theta / ti                                   # 0 centre .. 1 limbus
    C = lambda k: np.array(v[k], float)

    # --- sclera: warm white, faint vessels, a little pink and shadow outward
    scl = np.broadcast_to(C("sclera"), (n, n, 3)).copy()
    vessel = np.zeros((n, n))
    for _ in range(26):
        a0 = rs.uniform(-np.pi, np.pi)
        wig = rs.uniform(1.5, 4.0)
        amp = rs.uniform(0.02, 0.07)
        w = rs.uniform(0.003, 0.007)
        path = a0 + amp * np.sin(wig * (theta - ti) + rs.uniform(0, 6.3))
        dang = np.angle(np.exp(1j * (phi - path)))
        fade = np.clip((theta - ti * 1.25) / (np.pi * 0.35), 0, 1)
        vessel = np.maximum(vessel, np.exp(-(dang * np.sin(np.clip(theta, 0.05, None)) / w) ** 2) * fade)
    scl = _mix(scl, np.array([0.55, 0.12, 0.10]), 0.55 * vessel)
    scl = _mix(scl, np.array([0.80, 0.55, 0.52]), 0.35 * np.clip((theta - 0.9) / 0.9, 0, 1))
    scl = scl * (1.0 - 0.35 * np.clip((theta - 1.1) / 1.2, 0, 1))[..., None]
    # the lids shade the ball: most under the upper lid, some at the corners
    # (baked in, as game eyes usually are; the gaze barely changes it)
    up = np.clip(np.sin(phi), 0, 1) * np.clip((theta - 0.25) / 0.6, 0, 1)
    side = np.abs(np.cos(phi)) * np.clip((theta - 0.45) / 0.6, 0, 1)
    scl = scl * (1.0 - 0.30 * up - 0.15 * side)[..., None]

    # --- iris: radial colour, fibres, collarette, crypts, pupil ruff
    base = _mix(C("inner"), C("mid"), (rho - 0.25) / 0.35)
    base = _mix(base, C("outer"), (rho - 0.62) / 0.30)
    fib = np.zeros((n, n))
    for k in rs.integers(40, 260, size=36):
        fib += rs.uniform(0.3, 1.0) * np.sin(k * phi + rs.uniform(0, 6.3) + rs.uniform(-4, 4) * rho)
    fib = fib / np.abs(fib).max()
    fibm = np.clip(fib, 0, 1) ** 1.5 * np.clip(1.2 - rho, 0, 1)
    iris = _mix(base, C("fibre"), v["fibre_amt"] * fibm)
    iris = iris * (1.0 - 0.25 * np.clip(-fib, 0, 1)[..., None])
    coll_r = 0.52 + 0.035 * np.sin(9 * phi + 1.3) + 0.02 * np.sin(23 * phi)
    iris = _mix(iris, C("fibre"), 0.35 * np.exp(-((rho - coll_r) / 0.045) ** 2))
    for _ in range(int(40 * v["crypts"])):
        ca, cr = rs.uniform(-np.pi, np.pi), rs.uniform(0.45, 0.85)
        d = np.hypot((np.angle(np.exp(1j * (phi - ca)))) * cr * 2.5, (rho - cr) * 1.2)
        iris = iris * (1.0 - 0.45 * np.exp(-(d / rs.uniform(0.03, 0.06)) ** 2))[..., None]
    iris = _mix(iris, C("limbus"), np.clip((rho - 0.80) / 0.20, 0, 1) ** 1.6)
    # pupil and its dark ruff
    kind = v["pupil"][0]
    if kind == "round":
        pr = v["pupil"][1]
        pd = rho / pr
    else:
        pw, ph = v["pupil"][1], v["pupil"][2]
        px, pz = rho * np.cos(phi), rho * np.sin(phi)
        pd = np.sqrt((px / pw) ** 2 + (pz / ph) ** 2)
    iris = _mix(iris, iris * 0.35, np.exp(-((pd - 1.05) / 0.12) ** 2))
    iris = _mix(iris, np.array([0.004, 0.003, 0.003]), np.clip((1.02 - pd) / 0.06, 0, 1))

    # iris into sclera over a soft limbus
    m = 1.0 - np.clip((rho - 0.97) / 0.07, 0, 1)
    rgb = _mix(scl, iris, m)
    return np.dstack([rgb, m * np.clip((pd - 1.0) / 0.05, 0, 1)])


def write_texture(rgba, path):
    img = bpy.data.images.new(os.path.splitext(os.path.basename(path))[0], TEX_SIZE, TEX_SIZE, alpha=True)
    px = np.dstack([_srgb(rgba[..., :3]), rgba[..., 3:]]).astype(np.float32)
    img.pixels.foreach_set(px.ravel())
    img.filepath_raw = path
    img.file_format = 'PNG'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save()
    img.pack()
    return img


def eye_material(key, v, img):
    name = f"Eye_{key}_{v['name']}"
    old = bpy.data.materials.get(name)
    if old is not None:
        bpy.data.materials.remove(old)
    mat = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial"); out.location = (900, 0)
    bsdf = N.new("ShaderNodeBsdfPrincipled"); bsdf.location = (560, 0)
    uvn = N.new("ShaderNodeUVMap"); uvn.location = (-640, 0); uvn.uv_map = "EyeUV"
    tex = N.new("ShaderNodeTexImage"); tex.location = (-420, 0); tex.image = img
    tex.interpolation = 'Cubic'
    img.alpha_mode = 'CHANNEL_PACKED'
    bw = N.new("ShaderNodeRGBToBW"); bw.location = (-120, -300)
    bump = N.new("ShaderNodeBump"); bump.location = (120, -300)
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.0004
    glow = N.new("ShaderNodeMath"); glow.location = (120, -80); glow.operation = 'MULTIPLY'
    glow.inputs[1].default_value = v["emission"]
    L.new(uvn.outputs["UV"], tex.inputs["Vector"])
    L.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    L.new(tex.outputs["Color"], bw.inputs["Color"])
    L.new(bw.outputs["Val"], bump.inputs["Height"])
    L.new(bump.outputs["Normal"], bsdf.inputs["Normal"])      # the coat stays smooth: a cornea
    L.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
    L.new(tex.outputs["Alpha"], glow.inputs[0])
    L.new(glow.outputs["Value"], bsdf.inputs["Emission Strength"])
    for k, val in (("Roughness", 0.32), ("Coat Weight", 1.0), ("Coat Roughness", 0.03),
                   ("Coat IOR", 1.376), ("Specular IOR Level", 0.5), ("Subsurface Weight", 0.08),
                   ("Subsurface Scale", 0.002)):
        if k in bsdf.inputs:
            bsdf.inputs[k].default_value = val
    L.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mat.diffuse_color = tuple(list(v["mid"]) + [1.0])
    return mat


# ================================================================ lids and sockets
def matte_painted_eyes(skin):
    """The skin shader made the painted eyes wet: a coat (and very low
    roughness) wherever the roughness map is below 0.18 - which is the painted
    eyes and, as it turned out, the lash pieces round them. With real eyeballs
    the painted ones are hidden, and the glossy lash pieces only sparkle, so
    the coat goes and the roughness gets a floor."""
    nt = skin.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    for l in list(bsdf.inputs["Coat Weight"].links):
        nt.links.remove(l)
    bsdf.inputs["Coat Weight"].default_value = 0.0
    rough = bsdf.inputs["Roughness"]
    if rough.links and rough.links[0].from_node.name != "Roughness_Floor":
        src = rough.links[0].from_socket
        mx = nt.nodes.new("ShaderNodeMath")
        mx.name = mx.label = "Roughness_Floor"
        mx.operation = 'MAXIMUM'
        mx.inputs[1].default_value = ROUGH_FLOOR
        mx.location = (bsdf.location.x - 220, bsdf.location.y - 320)
        nt.links.new(src, mx.inputs[0])
        nt.links.new(mx.outputs["Value"], rough)
    log(f"skin: painted-eye coat removed, roughness floor {ROUGH_FLOOR}")


def _polar(poly, c, psi):
    """Radius of a star-shaped polygon about c at angles psi."""
    a = np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0])
    r = np.hypot(poly[:, 0] - c[0], poly[:, 1] - c[1])
    o = np.argsort(a)
    a, r = a[o], r[o]
    a = np.concatenate([a - 2 * np.pi, a, a + 2 * np.pi])
    r = np.tile(r, 3)
    return np.interp(psi, a, r)


def lid_reach(sh, psi):
    """How far the rebuilt lid reaches past the opening, by direction: far enough
    to cover the flattened lash rings, short of the brow and the nose."""
    temple = 0.0 if sh["outer"][0] > sh["inner"][0] else np.pi       # +x or -x is outward
    up, down, out_, in_ = LID_REACH
    cu = np.cos(psi - np.pi / 2)            # 1 straight up
    co = np.cos(psi - temple)               # 1 towards the temple
    horiz = np.where(co > 0, out_, in_)
    vert = np.where(cu > 0, up, down)
    w = np.abs(cu) ** 1.5 / (np.abs(cu) ** 1.5 + np.abs(co) ** 1.5 + 1e-9)
    return horiz * (1 - w) + vert * w


def _front_hits(bvh, tris, pts):
    """Front-most face and depth at each (x, z)."""
    fi = np.full(len(pts), -1, np.int64)
    y = np.full(len(pts), np.nan)
    for k, (x, z) in enumerate(pts):
        hit = bvh.ray_cast(Vector((x, -30.0, z)), Vector((0, 1, 0)), 60.0)
        if hit[0] is not None:
            fi[k], y[k] = hit[2], hit[0].y
    return fi, y


def _bary(P, tris, f, xz):
    """Barycentrics of (x, z) points in the front projection of triangles f
    (extrapolated outside them); None where a triangle is edge-on."""
    a2 = P[tris[f]][:, :, [0, 2]]
    e1, e2 = a2[:, 1] - a2[:, 0], a2[:, 2] - a2[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    d = xz - a2[:, 0]
    ok = np.abs(det) > 1e-9
    detc = np.where(ok, det, 1.0)
    b1 = (d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]) / detc
    b2 = (e1[:, 0] * d[:, 1] - e1[:, 1] * d[:, 0]) / detc
    return np.stack([1 - b1 - b2, b1, b2], 1), ok


def build_eyelids(arm, mesh, eyes_fit):
    """New lid skin round each opening, laid onto the eyeball at the margin and
    onto the face at its outer edge (overlapping it a little, a hair in front),
    textured with the face's own texture projected from the front. The old
    surface it replaces is pushed back out of sight."""
    import bmesh
    me = mesh.data
    A = FH.rest_space(mesh, arm)
    co, tris, _ed = FH.mesh_arrays(me)
    P = FH.to_rest(A, co)
    bvh = FH._bvh(P, tris)
    # UVs of every loop triangle of the body, for the projection
    uvl = me.uv_layers["UVMap"].data
    tri_loops = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("loops", tri_loops)
    uv_all = np.empty(len(uvl) * 2, np.float32)
    uvl.foreach_get("uv", uv_all)
    TUV = uv_all.reshape(-1, 2)[tri_loops].reshape(-1, 3, 2)
    cn = np.array([tuple(c_.vector) for c_ in me.corner_normals])
    TN = cn[tri_loops].reshape(-1, 3, 3)                 # face shading normals (local)
    TN = TN @ np.array(A.to_3x3()).T                     # -> rest space

    V, F, FU, NB = [], [], [], []
    Pn = P.copy()
    for side, sh in EYES.items():
        c, R = eyes_fit[side]
        poly = opening(sh)
        cap = poly.mean(0)
        psi = np.linspace(-np.pi, np.pi, LID_SEGS, endpoint=False)
        r_open = _polar(poly, cap, psi)
        reach = lid_reach(sh, psi)
        u = np.stack([np.cos(psi), np.sin(psi)], 1)
        s_rings = np.array(LID_RINGS)
        # (x, z) of every ring point; ring 0 is the lip tucked under the margin
        XZ = cap[None, None] + u[None] * (r_open[None] + s_rings[:, None] * reach[None])[..., None]
        XZ[0] = cap[None] + u * (r_open - LID_LIP_IN)[:, None]
        flat = XZ.reshape(-1, 2)
        fi, y_old = _front_hits(bvh, tris, flat)
        y_old = y_old.reshape(XZ.shape[:2])
        y_eye = front_depth(c, R, flat[:, 0], flat[:, 1]).reshape(XZ.shape[:2])
        # depth: onto the eye at the margin, onto the face outwards, never into the eye
        w_face = smoothstep(0.0, LID_BLEND, s_rings)[:, None]
        # a hair in front of the face it overlaps, the rim tucked just under it
        # (an edge left standing, however thin, shows as a line)
        over = LID_OVER + (LID_TUCK + LID_OVER) * -smoothstep(0.95, s_rings[-1], s_rings)
        y_face = y_old - over[:, None]
        y_marg = np.where(np.isnan(y_eye), y_face, y_eye - LID_GAP)
        Y = y_marg * (1 - w_face) + y_face * w_face
        inner = (s_rings < LID_BLEND)[:, None] & ~np.isnan(y_eye)
        Y = np.where(inner, np.minimum(Y, y_eye - LID_GAP * (1 + 3 * np.clip(s_rings[:, None], 0, 1))), Y)
        Y[0] = np.where(np.isnan(y_eye[0]), Y[1] + LID_LIP_BACK, y_eye[0] + LID_LIP_BACK)
        Y = np.where(np.isnan(Y), np.nanmean(Y), Y)
        pts = np.stack([XZ[..., 0], Y, XZ[..., 1]], -1)
        base = len(V)
        V.extend(pts.reshape(-1, 3))
        nr, ns = pts.shape[:2]
        idx = lambda i, j: base + i * ns + (j % ns)
        for i in range(nr - 1):
            for j in range(ns):
                quad = (idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j))
                for tri in ((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])):
                    F.append(tri)

        # push the old surface out of sight: behind the eye in the opening,
        # behind the new lid around it - except what stands proud of the lid
        # (the brows)
        near = (P[:, 1] < c[1]) & (np.hypot(P[:, 0] - cap[0], P[:, 2] - cap[1]) < (r_open + reach).max() + 0.1)
        ids = np.nonzero(near)[0]
        a = np.arctan2(P[ids, 2] - cap[1], P[ids, 0] - cap[0])
        rv = np.hypot(P[ids, 0] - cap[0], P[ids, 2] - cap[1])
        ro = _polar(poly, cap, a)
        rl = ro + lid_reach(sh, a) * LID_RINGS[-2]       # the lid's own edge, not the overlap
        ye = front_depth(c, R, P[ids, 0], P[ids, 2])
        # the lid surface under each vertex (linear in s between the rings)
        s_v = np.clip((rv - ro) / lid_reach(sh, a), 0, None)
        jj = np.round((a + np.pi) / (2 * np.pi) * LID_SEGS).astype(int) % LID_SEGS
        y_lid = np.array([np.interp(sv, s_rings[1:], Y[1:, j]) for sv, j in zip(s_v, jj)])
        n_open = n_lid = 0
        for k, i in enumerate(ids):
            if rv[k] <= ro[k]:
                if not np.isnan(ye[k]) and P[i, 1] < ye[k] + BEHIND:
                    Pn[i, 1] = ye[k] + BEHIND
                    n_open += 1
            elif rv[k] < rl[k] and (P[i, 2] < cap[1] + 0.3 or P[i, 1] > y_lid[k] - LID_KEEP_PROUD) \
                    and P[i, 1] < y_lid[k] + BEHIND * 0.5:
                # only skin that would show in front of (or through) the new lid
                target = y_lid[k] + BEHIND
                if not np.isnan(ye[k]):
                    target = max(target, min(ye[k] + BEHIND, y_lid[k] + 4 * BEHIND))
                if P[i, 1] < target:
                    Pn[i, 1] = target
                    n_lid += 1
        log(f"lids {side}: {nr} rings x {ns}; {n_open} old verts pushed behind the eye, "
            f"{n_lid} behind the new lid")

        # texture: each lid vertex takes the face's texture under it (seen from
        # the front); a triangle whose corners land in different parts of the
        # texture atlas instead extrapolates the face under its centre
        fv = fi.reshape(-1)
        bc, okb = _bary(P, tris, np.maximum(fv, 0), flat)
        uv_v = np.einsum('nk,nkd->nd', np.clip(bc, 0, 1), TUV[np.maximum(fv, 0)])
        nv = np.einsum('nk,nkd->nd', np.clip(bc, 0, 1), TN[np.maximum(fv, 0)])
        nv /= np.linalg.norm(nv, axis=1, keepdims=True) + 1e-12
        tri_new = np.array(F[len(FU):]) - base
        xz_t = flat[tri_new]
        uv_t = uv_v[tri_new]
        cen = xz_t.mean(1)
        fc, _yc = _front_hits(bvh, tris, cen)
        # the corners' own UVs are used when they agree with the texture of the
        # face under the centre carried out to them (i.e. one piece of the atlas)
        cont = np.zeros(len(tri_new), bool)
        for k in range(len(tri_new)):
            if fc[k] < 0 or (fv[tri_new[k]] < 0).any():
                continue
            b3, okk = _bary(P, tris, np.full(3, fc[k]), xz_t[k])
            if okk.all():
                cont[k] = np.abs(b3 @ TUV[fc[k]] - uv_t[k]).max() < UV_AGREE
        n_fb = 0
        for k in range(len(tri_new)):
            if cont[k]:
                FU.append(uv_t[k])
                continue
            n_fb += 1
            f_ = int(fc[k])
            if f_ < 0:
                FU.append(np.repeat(uv_t[k].mean(0)[None], 3, 0))
                continue
            b3, okk = _bary(P, tris, np.full(3, f_), xz_t[k])
            FU.append((b3 @ TUV[f_]) if okk.all() else np.repeat(TUV[f_].mean(0)[None], 3, 0))
        # the lid's outer rings take the face's own shading normals
        w_n = smoothstep(LID_BLEND * 0.8, 1.0, s_rings)[:, None].repeat(ns, 1).reshape(-1)
        NB.append((nv, w_n))
        log(f"lids {side}: texture per vertex, {n_fb} of {len(tri_new)} triangles extrapolated across atlas seams")

    # ---- write the pushed body back (normals of the untouched skin unchanged)
    cv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", cv)
    old = np.array([tuple(cn.vector) for cn in me.corner_normals])
    me.vertices.foreach_set("co", FH.from_rest(A, Pn).ravel())
    me.update()
    me.normals_split_custom_set([tuple(v) for v in old])
    me.update()

    # ---- the lid object: body material, the head's weight, the body's space
    V = np.array(V)
    old_ob = bpy.data.objects.get("Eyelids")
    if old_ob is not None:
        bpy.data.objects.remove(old_ob, do_unlink=True)
    lm = bpy.data.meshes.new("Eyelids")
    lm.from_pydata(FH.from_rest(A, V).tolist(), [], F)
    lm.update()
    uvn = lm.uv_layers.new(name="UVMap")
    uvn.data.foreach_set("uv", np.concatenate(FU).astype(np.float32).ravel())
    bm = bmesh.new()
    bm.from_mesh(lm)
    bm.normal_update()
    # outward: the lids face the same way as the face (-y in rest space)
    Ar = np.array(A.to_3x3())
    flip = [f for f in bm.faces if (Ar @ np.array(tuple(f.normal)))[1] > 0]
    bmesh.ops.reverse_faces(bm, faces=flip)
    bm.to_mesh(lm)
    bm.free()
    lm.polygons.foreach_set("use_smooth", [True] * len(lm.polygons))
    lm.update()
    # normals: the lid's own shape inside, the face's shading at its outer edge
    vn = np.empty(len(lm.vertices) * 3)
    lm.vertices.foreach_get("normal", vn)
    vn = vn.reshape(-1, 3)
    nf = np.concatenate([n_ for n_, _w in NB])
    wf = np.concatenate([w_ for _n, w_ in NB])[:, None]
    nf_local = FH.from_rest_dir(A, nf)
    mix = vn * (1 - wf) + nf_local * wf
    mix /= np.linalg.norm(mix, axis=1, keepdims=True) + 1e-12
    lcv = np.empty(len(lm.loops), np.int32)
    lm.loops.foreach_get("vertex_index", lcv)
    lm.normals_split_custom_set([tuple(v) for v in mix[lcv]])
    for m in me.materials:
        lm.materials.append(m)
    lob = bpy.data.objects.new("Eyelids", lm)
    mesh.users_collection[0].objects.link(lob)
    vg = lob.vertex_groups.new(name="mixamorig:Head")
    vg.add(list(range(len(V))), 1.0, 'REPLACE')
    md = lob.modifiers.new("Armature", 'ARMATURE')
    md.object = arm
    md.use_deform_preserve_volume = True
    lob.parent = arm
    lob.matrix_parent_inverse = arm.matrix_world.inverted() @ mesh.matrix_world.copy()
    lob.matrix_world = mesh.matrix_world.copy()
    log(f"eyelids: {len(V)} verts, {len(F)} triangles, textured from the face")
    return lob


def fit_eyeballs(arm, mesh):
    """Eyeball radius and centre per eye: the iris centre on the gaze axis, the
    lid margin as close to the ball as it will go, and the ball far enough back
    that it never pushes through the face around the opening."""
    A = FH.rest_space(mesh, arm)
    co, tris, _ed = FH.mesh_arrays(mesh.data)
    P = FH.to_rest(A, co)
    bvh = FH._bvh(P, tris)
    fit = {}
    for side, sh in EYES.items():
        U, Lo = lid_curve(sh, "upper"), lid_curve(sh, "lower")
        M = np.concatenate([U, Lo[1:-1]])
        _f, ys = _front_hits(bvh, tris, M)
        poly = opening(sh)
        cap = poly.mean(0)
        psi = np.linspace(-np.pi, np.pi, 72, endpoint=False)
        ro, reach = _polar(poly, cap, psi), lid_reach(sh, psi)
        ring = np.concatenate([cap[None] + np.stack([np.cos(psi), np.sin(psi)], 1) * (ro + t * reach)[:, None]
                               for t in (0.6, 0.8, 1.0)])   # where the new lid meets the face
        _f, yr = _front_hits(bvh, tris, ring)
        cx, cz = sh["iris"]
        ok = ~np.isnan(ys)
        okr = ~np.isnan(yr)
        # size: from the opening (a stylised eye: about half its width, so the
        # iris spans the opening as painted); depth: the lid margin onto the ball
        R = EYE_R_SCALE * 0.5 * float(np.linalg.norm(np.subtract(sh["outer"], sh["inner"])))
        rr = (M[:, 0] - cx) ** 2 + (M[:, 1] - cz) ** 2
        inm = ok & (rr < R * R * 0.98)
        cy = float(np.mean(ys[inm] + np.sqrt(R * R - rr[inm])))
        # ...but never so far forward that the ball shows through the face
        # where the new lid joins it
        rq = (ring[:, 0] - cx) ** 2 + (ring[:, 1] - cz) ** 2
        inr = okr & (rq < R * R)
        pushed = 0.0
        if inr.any():
            th = np.arcsin(np.sqrt(rq[inr]) / R)
            need = float((yr[inr] + FACE_CLEAR + np.sqrt(R * R - rq[inr]) * (1 + cornea(th))).max())
            pushed = max(0.0, need - cy)
            cy = max(cy, need)
        res = np.sqrt(rr[inm] + (ys[inm] - cy) ** 2) - R
        err = float(np.sqrt(np.mean(res ** 2)))
        log(f"eye {side}: pushed back {pushed:.2f} to clear the face round the lids")
        fit[side] = (np.array([cx, cy, cz]), float(R))
        log(f"eye {side}: eyeball radius {R:.2f} at ({cx:.2f}, {cy:.2f}, {cz:.2f}); the lid margin "
            f"sits {err:.2f} rms off it before the lids are rebuilt")
    return fit


# ================================================================ bones, objects
def add_eye_bones(arm, fit):
    bpy.context.view_layer.objects.active = arm
    for o in bpy.context.view_layer.objects:
        o.select_set(o == arm)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.data.edit_bones
    for side, (c, R) in fit.items():
        name = f"eye.{side}"
        b = eb.get(name) or eb.new(name)
        b.head = Vector(tuple(c))
        b.tail = Vector(tuple(c + np.array([0.0, -2.0 * R, 0.0])))
        b.roll = 0.0
        b.parent = eb["mixamorig:Head"]
        b.use_connect = False
        b.use_deform = True
    bpy.ops.object.mode_set(mode='OBJECT')
    log("eye bones: " + ", ".join(f"eye.{s}" for s in fit))


def build_variants(arm, mesh, fit, active, only=None):
    """Build the eye sets (those in `only`, or all): each a pair of eyeballs
    with its own iris. Once variant A exists the others are copies of its
    eyeballs - whatever later steps did to them (re-seating, weights) - with
    their own material."""
    sc = bpy.context.scene
    A = FH.rest_space(mesh, arm)
    root = bpy.data.collections.get("Eyes") or bpy.data.collections.new("Eyes")
    if root.name not in sc.collection.children:
        sc.collection.children.link(root)
    geo = {side: eyeball_mesh(c, R) for side, (c, R) in fit.items()}
    template = {side: bpy.data.objects.get(f"Eye_{VARIANTS['A']['name']}.{side}") for side in fit}
    for key, v in VARIANTS.items():
        if only is not None and key not in only:
            continue
        cname = f"Eyes_{key}_{v['name']}"
        col = bpy.data.collections.get(cname) or bpy.data.collections.new(cname)
        if col.name not in root.children:
            root.children.link(col)
        for o in list(col.objects):
            me_ = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            if me_.users == 0:
                bpy.data.meshes.remove(me_)
        img_name = f"eye_{key}_{v['name']}"
        if img_name in bpy.data.images:
            bpy.data.images.remove(bpy.data.images[img_name])
        img = write_texture(iris_texture(v, seed=11 + ord(key)), os.path.join(TEX_DIR, f"eye_{key}_{v['name']}.png"))
        mat = eye_material(key, v, img)
        for side, (V, F, UV) in geo.items():
            nm = f"Eye_{v['name']}.{side}"
            t = template[side] if key != "A" else None
            if t is not None:
                ob = t.copy()
                ob.data = t.data.copy()
                ob.name = ob.data.name = nm
                ob.data.materials.clear()
                ob.data.materials.append(mat)
                col.objects.link(ob)
                continue
            m = bpy.data.meshes.new(nm)
            m.from_pydata(FH.from_rest(A, V).tolist(), [], F)
            m.update()
            uvl = m.uv_layers.new(name="EyeUV")
            cv = np.empty(len(m.loops), np.int32)
            m.loops.foreach_get("vertex_index", cv)
            uvl.data.foreach_set("uv", UV[cv].astype(np.float32).ravel())
            m.polygons.foreach_set("use_smooth", [True] * len(m.polygons))
            m.materials.append(mat)
            ob = bpy.data.objects.new(nm, m)
            col.objects.link(ob)
            vg = ob.vertex_groups.new(name=f"eye.{side}")
            vg.add(list(range(len(V))), 1.0, 'REPLACE')
            md = ob.modifiers.new("Armature", 'ARMATURE')
            md.object = arm
            ob.parent = arm
            ob.matrix_parent_inverse = arm.matrix_world.inverted() @ mesh.matrix_world.copy()
            ob.matrix_world = mesh.matrix_world.copy()
        log(f"variant {key}: {cname} ({v['pupil'][0]} pupil, iris {v['iris_deg']:.0f} deg)")
    set_eye_variant(active)


def set_eye_variant(key):
    """Show one eye set, hide the others (Outliner checkbox + viewport/render)."""
    root = bpy.data.collections["Eyes"]
    for vl in bpy.context.scene.view_layers:
        lroot = next(l for l in vl.layer_collection.children if l.collection == root)
        for lc in lroot.children:
            on = lc.collection.name.startswith(f"Eyes_{key}_")
            lc.exclude = not on
            lc.collection.hide_render = False
            lc.collection.hide_viewport = False


SWITCH_TEXT = '''"""Show one of the eye variants: run this script, or call set_eye_variant("A" .. "Q").
A = Hazel (round pupil), B = IceBlue (small round pupil), C = AmberSlit (slit pupil, glowing);
D .. Q = the hair colours: D Brown, E Black, F Auburn, G Copper, H HoneyBlonde, I Platinum,
J CherryRed, K Pink, L ElectricBlue, M VioletOmbre, N Emerald, O Mint, P GreenOmbre, Q RoyalBlue."""
import bpy


def set_eye_variant(key):
    root = bpy.data.collections["Eyes"]
    for vl in bpy.context.scene.view_layers:
        lroot = next(l for l in vl.layer_collection.children if l.collection == root)
        for lc in lroot.children:
            on = lc.collection.name.startswith(f"Eyes_{key}_")
            lc.exclude = not on
            lc.collection.hide_render = False
            lc.collection.hide_viewport = False


set_eye_variant("A")
'''


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out_path = bpy.data.filepath
    opts = {}
    for a in argv:
        if "=" in a:
            k, v = a.split("=", 1)
            opts[k] = v
        else:
            out_path = os.path.abspath(a)
    active = opts.get("variant", "A").upper()
    arm = bpy.data.objects[B.ARM_NAME]
    mesh = bpy.data.objects[B.MESH_NAME]
    sc = bpy.context.scene
    frame0 = sc.frame_current
    if "eye.L" in arm.data.bones:
        # already done: the eyeballs sit on the eye bones (head = centre,
        # length = 2 x radius); only the variant sets are rebuilt
        fit = {s_: (np.array(tuple(arm.data.bones[f"eye.{s_}"].head_local)),
                    arm.data.bones[f"eye.{s_}"].length / 2.0) for s_ in EYES}
        log("eyes already in place: rebuilding the variant sets only")
    else:
        fit = fit_eyeballs(arm, mesh)
        build_eyelids(arm, mesh, fit)
        matte_painted_eyes(mesh.data.materials[0])
        add_eye_bones(arm, fit)
    if "variants" in opts:
        only = None if opts["variants"] == "all" else set(opts["variants"].upper().split(","))
    elif "eye.L" in arm.data.bones and bpy.data.objects.get(f"Eye_{VARIANTS['A']['name']}.L"):
        # by default a rerun adds only the sets that are not there yet
        only = {k for k, v in VARIANTS.items() if f"Eyes_{k}_{v['name']}" not in bpy.data.collections}
    else:
        only = None
    log("building eye sets: " + ("all" if only is None else ",".join(sorted(only)) or "none"))
    build_variants(arm, mesh, fit, active, only)
    txt = bpy.data.texts.get("eye_variants.py") or bpy.data.texts.new("eye_variants.py")
    txt.from_string(SWITCH_TEXT.replace('set_eye_variant("A")\n', f'set_eye_variant("{active}")\n'))
    sc.frame_set(frame0)
    bpy.ops.wm.save_as_mainfile(filepath=out_path, compress=True)
    log("saved", out_path)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
