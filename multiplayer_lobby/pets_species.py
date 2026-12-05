"""
The pets themselves: each breed's or colour's shape (the numbers pets_quadruped.py and the other
builders take) and its coat (a colour for every point of its surface). The order of each list is the
game's (Unlockables.PUPPIES, KITTENS, ...): the n-th is variant n.

A coat is a function coat(P, N, R, body) -> sRGB colours (n, 3): P the points (metres, Z up, the nose
towards -Y, +X the animal's left), N their normals, R how much each region of the body (chest, head,
muzzle, ear, leg_f, paw, tail ...) each point is, body the Body (its extras: head_c, nose, mouth).
"""

import math
import os

import numpy as np

import lobby_pets as LP
import pets_quadruped as Q
from lobby_pets import Cone, fbm, smoothstep, srgb, unit, value_noise, worley

# ====================================================================== painting helpers


def reg(R, *names):
    """How much the points are any of these regions (0..1)."""
    out = 0.0
    for n in names:
        out = out + R.get(n, 0.0)
    return np.clip(out, 0, 1) if not np.isscalar(out) else np.zeros(1)


def fill(P, hexcol):
    return np.tile(srgb(hexcol), (len(P), 1))


def lay(col, hexcol, w):
    """Lays colour hexcol over col by weight w (0..1)."""
    c = srgb(hexcol) if isinstance(hexcol, str) else np.asarray(hexcol, float)
    w = np.clip(np.asarray(w, float), 0, 1)
    if np.ndim(w) == 0:
        w = np.full(len(col), float(w))
    return col * (1 - w[:, None]) + c * w[:, None]


def darken(col, hexcol, w):
    """Lays colour hexcol over col by weight w, but never lighter than the coat already is."""
    c = srgb(hexcol) if isinstance(hexcol, str) else np.asarray(hexcol, float)
    w = np.clip(np.asarray(w, float), 0, 1)
    if np.ndim(w) == 0:
        w = np.full(len(col), float(w))
    return col * (1 - w[:, None]) + np.minimum(col, c[None, :]) * w[:, None]


def fur(P, N, col, amount=0.07, scale=1.0, seed=0, legs=None):
    """A fur's grain: fine streaks along the body (down the legs), and a soft unevenness."""
    k = 1.0 / scale
    along = value_noise(P * np.array([520, 90, 520]) * k, 1.0, seed)          # streaks running nose to tail
    down = value_noise(P * np.array([520, 520, 90]) * k, 1.0, seed + 5)       # streaks running down
    w = np.clip(np.abs(N[:, 1]) * 0.0 + (legs if legs is not None else 0.0), 0, 1)
    grain = along * (1 - w) + down * w
    soft = fbm(P, 28 * k, 3, seed + 11)
    return col * (1 + amount * grain[:, None] + amount * 0.9 * soft[:, None])


def facing_down(N, lo=-0.1, hi=-0.75):
    return smoothstep(lo, hi, N[:, 2])


def underside(P, N, body, lo=-0.1, hi=-0.75):
    """facing_down, but not in the eyes' sockets (whose upper rims face down as well)."""
    return facing_down(N, lo, hi) * (1 - eye_rims(P, body, body.extras["sk"] * 0.18))


def near(P, c, r0, r1):
    """1 within r0 of point c, fading to 0 at r1."""
    d = np.linalg.norm(P - np.asarray(c), axis=1)
    return 1 - smoothstep(r0, r1, d)


def eye_rims(P, body, width):
    """The dark rims round the eyes (1 at the eye's edge, fading over `width`)."""
    out = np.zeros(len(P))
    for (c, r, g, u, bone, _shape) in body.eyes:
        d = np.linalg.norm(P - c, axis=1) - r * 1.05
        out = np.maximum(out, 1 - smoothstep(0, width, d))
    return out


def mouth_line(R, sharp=0.32):
    """The line where the muzzle meets the chin (the lips), 0..1."""
    m, c = R.get("pads", 0), R.get("chin", 0)
    if np.isscalar(m) or np.isscalar(c):
        return 0.0
    t = np.minimum(m, c) / np.maximum(m + c, 1e-6)
    # (only where the two are most of the point: elsewhere both are tiny, and their ratio is noise)
    return smoothstep(sharp, 0.48, t) * smoothstep(0.25, 0.6, m + c)


def side(P):
    return np.sign(P[:, 0])


# ====================================================================== the puppies

PUPPY = dict(
    H=0.25, L=0.15, depth=0.135, width=0.068, hip_h=0.24, paw=0.028, leg_r=0.02, rump=0.066,
    neck_angle=32, neck=0.05, neck_r=0.046, skull=0.071, skull_w=1.0, skull_l=1.0, skull_h=0.92,
    muzzle=0.032, muzzle_r=0.03, muzzle_h=0.78, muzzle_taper=0.9, muzzle_z=0.34, snout_drop=0.12, cheek=0.9,
    eye=0.0135, eye_spread=20, eye_x=0.4, eye_z=0.08, eye_sink=0.3, eye_up=0.06,
    ears=dict(kind="flop", len=0.058, width=0.025, thin=0.26, x=0.76, y=0.14, z=0.46, out=0.1, tip=0.8),
    tail=dict(kind="plain", bones=5, len=0.105, r=0.022, tip=0.01, up=30, curl=20, fluff=1.2),
    thigh_r=0.036, shin_r=0.85, nose=0.012,
    frames=(18, 11, 9), rough=0.86,
)


def pup(**over):
    q = {k: (dict(v) if isinstance(v, dict) else v) for k, v in PUPPY.items()}
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(q.get(k), dict):
            q[k].update(v)
        else:
            q[k] = v
    return q


def legs_of(R):
    return reg(R, "leg_f", "leg_h", "paw")


def nose_paint(P, R, body, col, hexcol):
    """The nose: its colour sharp at its edge, two nostrils, a shine on top."""
    w = smoothstep(0.35, 0.6, reg(R, "nose"))
    col = lay(col, hexcol, w)
    c, r = body.extras["nose"], body.extras["nose_r"]
    for s in (1, -1):
        d = (P - (c + np.array([s * r * 0.5, -r * 0.62, -r * 0.05]))) / np.array([r * 0.32, r * 0.5, r * 0.2])
        col = lay(col, "050404", (1 - smoothstep(0.7, 1.0, np.linalg.norm(d, axis=1))) * w)
    return col


def dog_face(P, N, R, body, col, nose="1c1514", lips="2b201c", rims="2a1d18", rim_w=0.0035):
    col = nose_paint(P, R, body, col, nose)
    col = lay(col, lips, mouth_line(R) * 0.85)
    col = lay(col, rims, eye_rims(P, body, rim_w) * 0.9)
    return col


def coat_golden(P, N, R, body):
    col = fill(P, "c98a3e")
    legs = legs_of(R)
    # lighter feathering underneath, on the chest, the backs of the legs and under the tail
    col = lay(col, "ecc88d", facing_down(N) * 0.75)
    col = lay(col, "e8c084", reg(R, "brisket") * 0.55)
    col = lay(col, "e3b778", reg(R, "muzzle", "chin") * 0.45)
    col = lay(col, "f0d29c", reg(R, "paw") * 0.4)
    # a little darker along the back and on the ears
    col = lay(col, "b97a36", smoothstep(0.3, 0.9, N[:, 2]) * reg(R, "back", "rump", "neck", "chest") * 0.35)
    col = lay(col, "b06d2c", reg(R, "ear") * 0.3)
    col = fur(P, N, col, 0.07, legs=legs)
    return dog_face(P, N, R, body, col)


def coat_black_lab(P, N, R, body):
    col = fill(P, "1d1a19")
    col = lay(col, "2a2523", facing_down(N) * 0.4)
    col = fur(P, N, col, 0.12, legs=legs_of(R))
    # a sheen along the back (a black coat catches the light)
    col = lay(col, "3a3431", smoothstep(0.55, 0.95, N[:, 2]) * 0.35)
    return dog_face(P, N, R, body, col, nose="0f0c0c", lips="0d0b0b", rims="0d0b0b")


def coat_dalmatian(P, N, R, body):
    col = fill(P, "f2efe8")
    col = fur(P, N, col, 0.04, legs=legs_of(R))
    d1, d2, ident = worley(P, 40, seed=7, jitter=0.95)
    size = 0.22 + 0.14 * ((ident % 7) / 6.0)
    spot = 1 - smoothstep(size - 0.03, size + 0.03, d1)
    spot = spot * (1 - reg(R, "nose") * 0) * (1 - reg(R, "muzzle", "chin") * 0.6)
    col = lay(col, "151313", spot)
    col = lay(col, "1b1817", reg(R, "ear") * (0.55 + 0.45 * smoothstep(0.0, 0.3, value_noise(P, 40, 3))))
    return dog_face(P, N, R, body, col, nose="141111", rims="141111")


def coat_corgi(P, N, R, body):
    col = fill(P, "cf7f33")
    hc = body.extras["head_c"]
    # white: the chest, the belly, the legs' lower halves, the muzzle and a blaze up the face
    white = facing_down(N, 0.1, -0.5)
    white = np.maximum(white, reg(R, "brisket") * smoothstep(-0.2, 0.4, -N[:, 1]))
    white = np.maximum(white, reg(R, "leg_f", "leg_h", "paw") * (1 - smoothstep(0.08, 0.13, P[:, 2])))
    white = np.maximum(white, reg(R, "muzzle", "chin", "cheek") * 0.95)
    blaze = (1 - smoothstep(0.006, 0.014, np.abs(P[:, 0]))) * reg(R, "head") * smoothstep(-0.2, 0.5, -N[:, 1])
    white = np.maximum(white, blaze)
    white = np.maximum(white, reg(R, "neck") * smoothstep(-0.1, -0.6, N[:, 2]))
    wn = value_noise(P, 60, 9) * 0.12
    col = lay(col, "f3ece2", smoothstep(0.35, 0.65, white + wn))
    col = lay(col, "b6652a", reg(R, "ear") * 0.35)
    col = lay(col, "f0c5b6", reg(R, "ear_in") * 0.0)
    col = fur(P, N, col, 0.06, legs=legs_of(R))
    return dog_face(P, N, R, body, col)


def coat_beagle(P, N, R, body):
    tan, white, black = "c4823f", "f1ece3", "1e1a18"
    col = fill(P, tan)
    # the saddle: black over the back from the shoulders to the tail's root
    hc = body.extras["head_c"]
    back = reg(R, "back", "rump", "belly", "chest", "spine") * smoothstep(-0.05, 0.45, N[:, 2])
    back = back * smoothstep(-0.075, -0.045, P[:, 1]) * (1 - smoothstep(0.1, 0.125, P[:, 1]))
    back = back * (1 - reg(R, "neck", "head", "leg_f", "leg_h"))
    col = lay(col, black, smoothstep(0.3, 0.6, back + value_noise(P, 45, 4) * 0.15))
    w = facing_down(N, 0.05, -0.5)
    w = np.maximum(w, reg(R, "brisket") * smoothstep(-0.2, 0.3, -N[:, 1]))
    w = np.maximum(w, reg(R, "paw", "leg_f", "leg_h") * (1 - smoothstep(0.06, 0.1, P[:, 2])))
    w = np.maximum(w, reg(R, "muzzle", "chin") * 0.9)
    blaze = (1 - smoothstep(0.005, 0.012, np.abs(P[:, 0]))) * reg(R, "head") * smoothstep(-0.2, 0.6, -N[:, 1])
    w = np.maximum(w, blaze)
    w = np.maximum(w, reg(R, "tail_tip"))
    col = lay(col, white, smoothstep(0.35, 0.65, w + value_noise(P, 55, 2) * 0.2))
    col = lay(col, "9e5f28", reg(R, "ear") * 0.4)
    col = fur(P, N, col, 0.05, legs=legs_of(R))
    return dog_face(P, N, R, body, col)


def coat_husky(P, N, R, body):
    grey, white, dark = "6f7378", "f2f1ee", "2e3034"
    col = fill(P, grey)
    hc = body.extras["head_c"]
    top = smoothstep(-0.2, 0.5, N[:, 2])
    col = lay(col, dark, top * reg(R, "back", "rump", "neck", "head", "spine", "chest", "tail") * 0.55)
    w = facing_down(N, 0.25, -0.4)
    w = np.maximum(w, reg(R, "brisket", "leg_f", "leg_h", "paw") * 0.9 * smoothstep(0.3, -0.3, N[:, 2] * 0 + 0))
    w = np.maximum(w, reg(R, "leg_f", "leg_h", "paw") * 0.95)
    # the mask: a white face with a dark cap and the dark line down the forehead
    face = reg(R, "muzzle", "chin", "cheek")
    cap = reg(R, "head") * smoothstep(-0.1, 0.4, N[:, 2]) * (1 - smoothstep(0.008, 0.02, np.abs(P[:, 0]))
                                                          * smoothstep(-0.3, 0.3, -N[:, 1]) * 0)
    mask = np.maximum(face, reg(R, "head") * smoothstep(0.2, -0.2, N[:, 2]))
    # the spectacles round the eyes are white, the cap above them dark
    above = smoothstep(hc[2] + 0.02, hc[2] + 0.035, P[:, 2]) * reg(R, "head")
    line = (1 - smoothstep(0.004, 0.009, np.abs(P[:, 0]))) * reg(R, "head") * smoothstep(hc[2] - 0.01, hc[2] + 0.01,
                                                                                         P[:, 2])
    w = np.maximum(w, mask * (1 - above) * (1 - line))
    w = np.maximum(w, reg(R, "ear_in"))
    w = np.maximum(w, reg(R, "tail_tip") * 0.9)
    col = lay(col, white, smoothstep(0.3, 0.6, w + value_noise(P, 50, 6) * 0.15))
    col = lay(col, dark, reg(R, "ear") * (1 - reg(R, "ear_in")) * 0.6)
    col = fur(P, N, col, 0.07, legs=legs_of(R))
    return dog_face(P, N, R, body, col, nose="1a1717", rims="1a1717")


def coat_pug(P, N, R, body):
    col = fill(P, "c99a62")
    col = lay(col, "d9b080", facing_down(N) * 0.5)
    # the black mask and ears
    mask = reg(R, "muzzle", "chin", "nose") + reg(R, "cheek") * 0.6
    col = lay(col, "221c19", smoothstep(0.3, 0.7, mask))
    col = lay(col, "221c19", reg(R, "ear") * 0.95)
    # a darker line along the spine (the trace)
    col = lay(col, "a3814f", (1 - smoothstep(0.006, 0.018, np.abs(P[:, 0]))) * reg(R, "back", "spine", "rump") * 0.5)
    col = fur(P, N, col, 0.04, legs=legs_of(R))
    return dog_face(P, N, R, body, col, nose="120f0e", lips="120f0e", rims="120f0e")


def coat_shepherd(P, N, R, body):
    tan, black = "b77a3a", "1b1816"
    col = fill(P, tan)
    hc = body.extras["head_c"]
    saddle = reg(R, "back", "rump", "spine", "chest", "belly", "neck") * smoothstep(-0.25, 0.35, N[:, 2])
    saddle = saddle * (1 - reg(R, "leg_f", "leg_h", "head"))
    col = lay(col, black, smoothstep(0.3, 0.6, saddle + value_noise(P, 35, 8) * 0.2))
    col = lay(col, black, reg(R, "muzzle", "chin", "nose") * 0.92)
    col = lay(col, black, reg(R, "head") * smoothstep(-0.05, 0.5, N[:, 2]) * 0.6)
    col = lay(col, "2a221d", reg(R, "ear") * 0.85)
    col = lay(col, black, reg(R, "tail") * smoothstep(-0.2, 0.5, N[:, 2]) * 0.7 + reg(R, "tail_tip") * 0.9)
    col = lay(col, "d6a067", facing_down(N, 0.0, -0.6) * 0.5)
    col = fur(P, N, col, 0.07, legs=legs_of(R))
    return dog_face(P, N, R, body, col, nose="0f0d0c", rims="0f0d0c")


def coat_dachshund(P, N, R, body):
    col = fill(P, "a8562a")
    col = lay(col, "7d3d1c", smoothstep(0.3, 0.9, N[:, 2]) * 0.35)
    col = lay(col, "c06b38", facing_down(N) * 0.4)
    col = lay(col, "7a3a1a", reg(R, "ear") * 0.5)
    col = fur(P, N, col, 0.03, legs=legs_of(R))
    # a smooth coat: a little gloss is in the material; the nose black
    return dog_face(P, N, R, body, col, nose="1a1312")


def coat_shiba(P, N, R, body):
    red, cream = "d6843c", "f4e8d6"
    col = fill(P, red)
    hc = body.extras["head_c"]
    # urajiro: cream on the cheeks, the throat, the chest, the belly, the legs' insides, under the tail
    w = facing_down(N, 0.15, -0.45)
    w = np.maximum(w, reg(R, "cheek", "chin") * 0.95)
    w = np.maximum(w, reg(R, "muzzle") * smoothstep(0.4, -0.2, N[:, 2]))
    w = np.maximum(w, reg(R, "brisket", "neck") * smoothstep(0.0, -0.6, N[:, 2] - 0.5 * N[:, 1]))
    w = np.maximum(w, reg(R, "leg_f", "leg_h", "paw") * smoothstep(0.2, 0.7, -np.abs(N[:, 0]) * 0 + 1 - np.abs(
        N[:, 0])) * 0.8)
    w = np.maximum(w, reg(R, "paw") * 0.9)
    # dots over the eyes
    for (c, r, g, u, bone, _shape) in body.eyes:
        w = np.maximum(w, near(P, c + np.array([0, 0.004, r * 1.9]), 0.002, 0.006) * reg(R, "head", "brow"))
    w = np.maximum(w, reg(R, "ear_in") * 0.9)
    col = lay(col, cream, smoothstep(0.35, 0.65, w + value_noise(P, 60, 12) * 0.15))
    col = lay(col, "b8682c", smoothstep(0.5, 0.95, N[:, 2]) * reg(R, "back", "rump", "spine") * 0.35)
    col = fur(P, N, col, 0.06, legs=legs_of(R))
    return dog_face(P, N, R, body, col)


PUPPY_BREEDS = [
    ("Golden Retriever", pup(), coat_golden, {}),
    ("Black Labrador", pup(ears=dict(len=0.052, width=0.023), tail=dict(r=0.024, tip=0.01, fluff=1.0, curl=-10),
                           rough=0.6), coat_black_lab, {}),
    ("Dalmatian", pup(H=0.27, L=0.16, depth=0.13, width=0.062, hip_h=0.262, leg_r=0.019, paw=0.026, skull=0.068,
                      muzzle=0.036, muzzle_r=0.028, ears=dict(len=0.05, width=0.024),
                      tail=dict(len=0.13, r=0.016, tip=0.006, fluff=1.0, curl=-5), rough=0.7), coat_dalmatian, {}),
    ("Corgi", pup(H=0.19, L=0.2, depth=0.12, width=0.07, hip_h=0.186, paw=0.026, leg_r=0.02, skull=0.068,
                  muzzle=0.03, muzzle_r=0.027, muzzle_taper=0.8,
                  ears=dict(kind="erect", len=0.068, width=0.04, thin=0.22, x=0.55, y=0.12, z=0.62, out=26, fwd=8,
                            tip=0.28),
                  tail=dict(len=0.05, r=0.022, tip=0.016, up=20, curl=0, fluff=1.15)), coat_corgi, {}),
    ("Beagle", pup(H=0.24, skull=0.07, muzzle=0.036, muzzle_r=0.03,
                   ears=dict(kind="long", len=0.075, width=0.028, thin=0.24, x=0.76, z=0.4, out=0.12, tip=0.95),
                   tail=dict(len=0.11, r=0.016, tip=0.008, up=70, curl=-15, fluff=1.0)), coat_beagle, {}),
    ("Husky", pup(H=0.26, skull=0.069, muzzle=0.034, muzzle_r=0.028, muzzle_taper=0.82, ruff=1.0,
                  ears=dict(kind="erect", len=0.05, width=0.03, thin=0.26, x=0.5, y=0.05, z=0.7, out=14, fwd=4,
                            tip=0.12),
                  tail=dict(len=0.12, r=0.022, tip=0.013, up=60, curl=70, fluff=1.3)), coat_husky,
     {"iris": (0.35, 0.62, 0.92), "sclera": (0.25, 0.22, 0.2)}),
    ("Pug", pup(H=0.21, L=0.15, depth=0.13, width=0.074, hip_h=0.205, belly=1.08, leg_r=0.019, skull=0.072,
                skull_w=1.06, muzzle=0.012, muzzle_r=0.032, muzzle_taper=0.95, snout_drop=0.05, cheek=1.0, brow=1,
                eye=0.017, eye_spread=28, eye_x=0.46, eye_sink=0.18,
                ears=dict(kind="button", len=0.032, width=0.02, thin=0.3, x=0.68, z=0.62),
                tail=dict(len=0.07, r=0.016, tip=0.009, up=80, curl=320, bones=5, fluff=1.0)), coat_pug, {}),
    ("German Shepherd", pup(H=0.27, L=0.17, skull=0.068, muzzle=0.04, muzzle_r=0.028, muzzle_taper=0.8,
                            ears=dict(kind="erect", len=0.07, width=0.034, thin=0.22, x=0.52, y=0.08, z=0.66,
                                      out=16, fwd=6, tip=0.14),
                            tail=dict(len=0.13, r=0.02, tip=0.01, up=10, curl=-30, fluff=1.2)),
     coat_shepherd, {}),
    ("Dachshund", pup(H=0.15, L=0.22, depth=0.1, width=0.06, hip_h=0.148, paw=0.025, leg_r=0.019, skull=0.064,
                      muzzle=0.042, muzzle_r=0.026, muzzle_taper=0.8, neck=0.05, neck_angle=45,
                      ears=dict(len=0.06, width=0.026, x=0.74, z=0.4, tip=0.9),
                      tail=dict(len=0.11, r=0.015, tip=0.006, up=25, curl=-10, fluff=1.0), rough=0.62),
     coat_dachshund, {}),
    ("Shiba Inu", pup(H=0.24, skull=0.068, muzzle=0.03, muzzle_r=0.027, muzzle_taper=0.75, ruff=0.85,
                      ears=dict(kind="erect", len=0.042, width=0.028, thin=0.28, x=0.52, y=0.05, z=0.66, out=12,
                                fwd=10, tip=0.15),
                      tail=dict(len=0.1, r=0.021, tip=0.013, up=80, curl=250, fluff=1.25)), coat_shiba, {}),
]


def puppies(out, only=None, quick=False):
    for i, (breed, q, coat, eye) in enumerate(PUPPY_BREEDS):
        if only is not None and i not in only:
            continue
        name = f"pet_puppy_{i}"
        LP.log(f"{name}: {breed}")
        Q.make(name, q, coat, os.path.join(out, name + ".glb"), quick=quick, eye=eye,
               extras={"pet": "puppy", "variant": i, "breed": breed})


# ====================================================================== the kittens

KITTEN = dict(
    H=0.16, L=0.115, depth=0.082, width=0.047, hip_h=0.162, paw=0.0172, leg_r=0.0116, rump=0.044,
    neck_angle=30, neck=0.03, neck_r=0.027, skull=0.05, skull_w=1.06, skull_l=0.95, skull_h=0.92,
    muzzle=0.009, muzzle_r=0.019, muzzle_h=0.72, muzzle_taper=0.95, muzzle_z=0.4, snout_drop=0.02, pads=0.66,
    cheek=1.0, nose=0.0058, nose_up=0.6, belly=1.0,
    eye=0.0122, eye_spread=16, eye_x=0.42, eye_z=0.06, eye_sink=0.22, eye_up=0.04,
    ears=dict(kind="erect", len=0.046, width=0.024, thin=0.2, x=0.56, y=0.1, z=0.6, out=22, fwd=2, tip=0.1),
    tail=dict(kind="plain", bones=7, len=0.16, r=0.0105, tip=0.0068, up=52, curl=48, fluff=1.0),
    thigh_r=0.022, shin_r=0.8, frames=(20, 12, 10), sweeps=(0.5, 0.7, 0.95), rough=0.85,
)


def kit(**over):
    q = {k: (dict(v) if isinstance(v, dict) else v) for k, v in KITTEN.items()}
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(q.get(k), dict):
            q[k].update(v)
        else:
            q[k] = v
    return q


def cat_eye(iris, pupil="wide", pupil_r=0.34):
    return {"iris": iris, "pupil": pupil, "iris_r": 0.94, "pupil_r": pupil_r, "sclera": (0.85, 0.82, 0.7)}


def inner_ear(P, N, R, body):
    """The inside of an upright ear (its front), 0..1."""
    w = np.zeros(len(P))
    for (base, tip, front) in body.extras.get("ears", []):
        d = tip - base
        t = np.clip((P - base) @ d / (d @ d), 0, 1)
        across = np.linalg.norm((P - base) - np.outer(t, d), axis=1)
        face = smoothstep(0.1, 0.5, N @ front)
        w = np.maximum(w, face * (1 - smoothstep(0.55, 0.95, t)) * smoothstep(0.28, 0.42, t))
    return w * reg(R, "ear")


def ear_t(P, body):
    """How far up the nearest upright ear each point is (0 at its base, 1 at its tip; < 0 below it)."""
    best = np.full(len(P), 1e9)
    out = np.full(len(P), -1.0)
    for (base, tip, front) in body.extras.get("ears", []):
        d = tip - base
        t = (P - base) @ d / (d @ d)
        tc = np.clip(t, 0, 1)
        dist = np.linalg.norm((P - base) - np.outer(tc, d), axis=1)
        closer = dist < best
        best = np.where(closer, dist, best)
        out = np.where(closer, t, out)
    return out


def philtrum(P, R, body, width=0.16):
    """The short line from the nose down to the mouth (a cat's), 0..1."""
    c, r = body.extras["nose"], body.extras["nose_r"]
    below = smoothstep(0.2, 0.8, (c[2] - P[:, 2]) / r) * (1 - smoothstep(2.2, 3.4, (c[2] - P[:, 2]) / r))
    across = 1 - smoothstep(width * 0.5, width, np.abs(P[:, 0]) / r)
    front = smoothstep(0.0, 0.4, reg(R, "pads", "chin", "muzzle"))
    return below * across * front * (P[:, 1] < c[1] + r * 1.5)


def along_tail(P, body):
    """How far along the tail each point is (metres from its root), and how near the tail (0..1)."""
    pts = body.extras["tail"]
    best = np.full(len(P), 1e9)
    dist = np.zeros(len(P))
    acc = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        L = np.linalg.norm(ab)
        t = np.clip((P - a) @ ab / (L * L), 0, 1)
        d = np.linalg.norm(P - a - np.outer(t, ab), axis=1)
        closer = d < best
        best = np.where(closer, d, best)
        dist = np.where(closer, acc + t * L, dist)
        acc += L
    return dist, acc


def tabby(P, N, R, body, f=95.0, width=0.26, seed=0):
    """A mackerel tabby's stripes, 0..1: round the body (bending back as they go down), rings on the legs and
    the tail, the M on the forehead and the lines back from the eyes; a dark line down the spine."""
    H, sk = body.extras["H"], body.extras["sk"]
    hc = body.extras["head_c"]
    wob = 0.34 * fbm(P, 20, 3, seed + 3)
    broken = smoothstep(-0.35, 0.05, fbm(P, 34, 2, seed + 9))        # stripes breaking into pieces
    def band(phase, w=width):
        v = 0.5 + 0.5 * np.cos(2 * np.pi * phase)
        return smoothstep(1 - w - 0.12, 1 - w + 0.06, v)
    torso = reg(R, "chest", "brisket", "belly", "rump", "back", "neck", "ruff", "shoulder")
    ring = band(P[:, 1] * f + (H - P[:, 2]) * f * 0.45 + wob) * smoothstep(-0.55, 0.1, N[:, 2])
    spine = (1 - smoothstep(0.004, 0.009, np.abs(P[:, 0]))) * smoothstep(0.55, 0.85, N[:, 2])
    out = torso * np.maximum(ring * broken, spine)
    legs = reg(R, "leg_f", "leg_h")
    out = np.maximum(out, legs * band(P[:, 2] * f * 0.9 + wob) * smoothstep(0.05, 0.35, np.abs(N[:, 0]) + 0.2))
    td, tl = along_tail(P, body)
    tails = reg(R, "tail", "tail_tip")
    out = np.maximum(out, tails * band(td * f * 0.75 + wob * 0.5, width + 0.08))
    head = reg(R, "head", "brow")
    up = smoothstep(hc[2] - 0.1 * sk, hc[2] + 0.35 * sk, P[:, 2]) * smoothstep(-0.2, 0.4, N[:, 2] - N[:, 1] * 0.6)
    m = np.zeros(len(P))
    for xi in (-0.36, 0.0, 0.36):
        m = np.maximum(m, 1 - smoothstep(0.045 * sk, 0.1 * sk, np.abs(P[:, 0] - xi * sk * (1 + 0.25 * (P[:, 1] - hc[1]) / sk))))
    out = np.maximum(out, head * up * m)
    cheek = reg(R, "cheek", "head") * smoothstep(0.3, 0.8, np.abs(N[:, 0]))
    out = np.maximum(out, cheek * band((P[:, 2] - hc[2]) * f * 1.6 + 0.3 + wob * 0.3, 0.3) * 0.85)
    return np.clip(out, 0, 1)


def cat_face(P, N, R, body, col, nose="e89a9a", rims="2a1f1a", ear_in="e6a7a0", rim_w=0.0022, mouth="4a3530"):
    col = lay(col, ear_in, inner_ear(P, N, R, body) * 0.85)
    col = darken(col, mouth, np.maximum(mouth_line(R, 0.3) * 0.7, philtrum(P, R, body) * 0.6))
    col = nose_paint(P, R, body, col, nose)
    col = darken(col, rims, eye_rims(P, body, rim_w) * 0.9)
    return col


def light_chin(P, N, R, body, col, hexcol, amount=0.9):
    w = reg(R, "chin") + reg(R, "pads") * smoothstep(0.3, -0.5, N[:, 2])
    return lay(col, hexcol, np.clip(w, 0, 1) * amount)


def coat_orange_tabby(P, N, R, body):
    col = fill(P, "e58a35")
    col = lay(col, "f3c48a", underside(P, N, body, 0.1, -0.6) * 0.8)
    col = lay(col, "b5561a", tabby(P, N, R, body, 100, 0.27) * 0.85)
    col = light_chin(P, N, R, body, col, "f8e2c2")
    col = lay(col, "f4d2a4", reg(R, "brisket") * smoothstep(-0.2, -0.7, N[:, 1] + N[:, 2] * 0.5) * 0.6)
    col = fur(P, N, col, 0.06, scale=0.6, legs=legs_of(R))
    return cat_face(P, N, R, body, col, nose="e8908a")


def points(P, N, R, body):
    """A pointed cat's points (the face, ears, paws and tail darker), 0..1."""
    hc, sk = body.extras["head_c"], body.extras["sk"]
    face = reg(R, "pads", "chin", "nose", "muzzle")
    face = face + near(P, hc + np.array([0, -sk * 0.95, -sk * 0.2]), sk * 0.5, sk * 1.0) * reg(R, "head", "cheek", "brow")
    zrel = (P[:, 2] - hc[2]) / sk
    ears = reg(R, "ear") * np.maximum(smoothstep(0.75, 0.95, zrel) * (1 - smoothstep(0.75, 0.95, N[:, 2])),
                                      smoothstep(0.5, 0.7, ear_t(P, body)))
    legs = reg(R, "leg_f", "leg_h", "paw") * (1 - smoothstep(0.03, 0.09, P[:, 2]))
    td, tl = along_tail(P, body)
    tail = reg(R, "tail", "tail_tip") * smoothstep(0.0, 0.5, td / max(tl, 1e-6))
    return np.clip(np.maximum.reduce([face, ears, legs, tail]), 0, 1)


def coat_siamese(P, N, R, body):
    col = fill(P, "efe3cf")
    col = lay(col, "d9c3a3", smoothstep(0.4, 0.95, N[:, 2]) * 0.4)
    pt = points(P, N, R, body)
    col = lay(col, "3e2a22", smoothstep(0.15, 0.75, pt + 0.1 * value_noise(P, 60, 5)))
    col = fur(P, N, col, 0.04, scale=0.6, legs=legs_of(R))
    return cat_face(P, N, R, body, col, nose="3a2824", ear_in="4a3029")


def coat_black_cat(P, N, R, body):
    col = fill(P, "17151a")
    col = fur(P, N, col, 0.12, scale=0.6, legs=legs_of(R))
    col = lay(col, "2e2b33", smoothstep(0.55, 0.95, N[:, 2]) * 0.35)
    return cat_face(P, N, R, body, col, nose="1d1a1d", ear_in="3a2b30", rims="070607")


def coat_calico(P, N, R, body):
    col = fill(P, "f4efe6")
    under = np.maximum(underside(P, N, body, 0.25, -0.35), reg(R, "brisket", "chin", "pads", "paw"))
    under = np.maximum(under, reg(R, "leg_f", "leg_h") * (1 - smoothstep(0.05, 0.09, P[:, 2])))
    orange = smoothstep(0.0, 0.1, fbm(P, 8, 3, 21)) * (1 - under)
    black = smoothstep(0.02, 0.12, fbm(P, 9, 3, 47)) * (1 - under) * (1 - orange)
    col = lay(col, "e08a3a", orange)
    col = lay(col, "1f1a1a", black)
    col = fur(P, N, col, 0.05, scale=0.6, legs=legs_of(R))
    return cat_face(P, N, R, body, col, nose="e79b97")


def coat_tuxedo(P, N, R, body):
    col = fill(P, "17161a")
    w = underside(P, N, body, 0.2, -0.35)
    w = np.maximum(w, reg(R, "brisket") * smoothstep(-0.1, -0.6, N[:, 1]))
    w = np.maximum(w, reg(R, "neck") * smoothstep(-0.1, -0.7, N[:, 2] + 0.3 * N[:, 1]))
    w = np.maximum(w, reg(R, "pads", "chin") * smoothstep(0.6, 0.1, N[:, 2]))
    w = np.maximum(w, reg(R, "paw", "leg_f", "leg_h") * (1 - smoothstep(0.025, 0.04, P[:, 2])))
    col = lay(col, "f3f1ec", smoothstep(0.35, 0.65, w + value_noise(P, 70, 13) * 0.1))
    col = fur(P, N, col, 0.1, scale=0.6, legs=legs_of(R))
    return cat_face(P, N, R, body, col, nose="2a2224", ear_in="3d2c31")


def coat_russian_blue(P, N, R, body):
    col = fill(P, "7f8b98")
    col = lay(col, "a5b0bc", smoothstep(0.2, 0.9, value_noise(P * np.array([1, 1, 1]), 300, 8)) * 0.35)
    col = lay(col, "6c7783", smoothstep(0.4, 0.95, N[:, 2]) * 0.3)
    col = fur(P, N, col, 0.05, scale=0.5, legs=legs_of(R))
    return cat_face(P, N, R, body, col, nose="5d6570", ear_in="8f8a92")


def coat_bengal(P, N, R, body):
    col = fill(P, "d6984a")
    col = lay(col, "f0d7aa", underside(P, N, body, 0.15, -0.5) * 0.85)
    d1, d2, ident = worley(P * np.array([1.0, 0.72, 1.0]), 80, seed=11, jitter=0.9)
    r = 0.27 + 0.12 * ((ident % 5) / 4.0)
    solid = (ident % 3) == 0
    ring = 1 - smoothstep(0.06, 0.12, np.abs(d1 - r))
    ring = ring * (0.25 + 0.75 * smoothstep(-0.15, 0.2, fbm(P, 160, 2, 17)))
    inside = 1 - smoothstep(r - 0.06, r, d1)
    ring = np.where(solid, inside, ring)
    inside = np.where(solid, 0.0, inside)
    body_w = reg(R, "chest", "belly", "rump", "back", "neck", "shoulder", "leg_f", "leg_h") * smoothstep(-0.6, 0.0, N[:, 2])
    col = lay(col, "b36a2a", inside * body_w * 0.7)
    col = lay(col, "2c1a0f", np.clip(ring, 0, 1) * body_w * 0.95)
    col = lay(col, "2c1a0f", tabby(P, N, R, body, 95, 0.3) * reg(R, "head", "tail", "tail_tip", "cheek") * 0.9)
    col = light_chin(P, N, R, body, col, "f5e6c8")
    col = fur(P, N, col, 0.04, scale=0.6, legs=legs_of(R))
    return cat_face(P, N, R, body, col, nose="b0705a")


def coat_sphynx(P, N, R, body):
    col = fill(P, "e7b9a5")
    col = lay(col, "d79a88", smoothstep(0.1, 0.35, fbm(P, 14, 3, 31)) * 0.5)
    hc, sk = body.extras["head_c"], body.extras["sk"]
    # wrinkles: on the forehead, the neck and over the shoulders
    wr = 0.5 + 0.5 * np.sin(2 * np.pi * (P[:, 2] * 260 + 0.6 * fbm(P, 40, 2, 3)))
    where = reg(R, "head") * smoothstep(hc[2], hc[2] + sk * 0.5, P[:, 2]) * smoothstep(-0.3, 0.3, -N[:, 1] + N[:, 2])
    where = np.maximum(where, reg(R, "neck", "shoulder") * 0.8)
    col = lay(col, "b97d6c", smoothstep(0.82, 0.97, wr) * where * 0.7)
    col = lay(col, "f1c9b8", smoothstep(0.4, 0.9, N[:, 2]) * 0.2)
    col = fur(P, N, col, 0.03, scale=0.4, legs=legs_of(R))
    return cat_face(P, N, R, body, col, nose="d48d82", ear_in="f0b3a8", rims="7d5048")


def coat_scottish_fold(P, N, R, body):
    col = fill(P, "b8bcc2")
    col = lay(col, "e6e7ea", underside(P, N, body, 0.15, -0.55) * 0.75)
    col = lay(col, "4b5058", tabby(P, N, R, body, 95, 0.27, seed=4) * 0.85)
    col = light_chin(P, N, R, body, col, "f1f1f3")
    col = fur(P, N, col, 0.06, scale=0.5, legs=legs_of(R))
    return cat_face(P, N, R, body, col, nose="c78c8a")


def coat_maine_coon(P, N, R, body):
    col = fill(P, "8c6640")
    col = lay(col, "d0b087", underside(P, N, body, 0.1, -0.55) * 0.8)
    col = lay(col, "c7a274", reg(R, "ruff") * smoothstep(-0.1, -0.6, N[:, 1] + 0.4 * N[:, 2]) * 0.7)
    col = lay(col, "362214", tabby(P, N, R, body, 80, 0.3, seed=7) * 0.85)
    col = light_chin(P, N, R, body, col, "efe2cc")
    col = lay(col, "2a1a10", reg(R, "tuft"))
    col = fur(P, N, col, 0.1, scale=0.8, legs=legs_of(R))
    return cat_face(P, N, R, body, col, nose="b66f62")


KITTEN_BREEDS = [
    ("Orange Tabby", kit(), coat_orange_tabby, cat_eye((0.83, 0.62, 0.2))),
    ("Siamese", kit(width=0.039, skull_l=1.02, skull_w=1.0, muzzle=0.013, muzzle_r=0.017, leg_r=0.0098,
                    ears=dict(len=0.052, width=0.026, out=26)), coat_siamese, cat_eye((0.3, 0.55, 0.92))),
    ("Black Cat", kit(rough=0.62), coat_black_cat, cat_eye((0.86, 0.75, 0.16))),
    ("Calico", kit(), coat_calico, cat_eye((0.5, 0.66, 0.24))),
    ("Tuxedo", kit(), coat_tuxedo, cat_eye((0.62, 0.72, 0.22))),
    ("Russian Blue", kit(ears=dict(len=0.05, width=0.026)), coat_russian_blue, cat_eye((0.36, 0.7, 0.36))),
    ("Bengal", kit(width=0.045, leg_r=0.011, rough=0.7), coat_bengal, cat_eye((0.62, 0.66, 0.2))),
    ("Sphynx", kit(width=0.038, skull_l=1.0, belly=1.05, leg_r=0.0095,
                   ears=dict(len=0.06, width=0.031, out=30, thin=0.18), tail=dict(r=0.007, tip=0.004),
                   rough=0.55), coat_sphynx, cat_eye((0.45, 0.68, 0.5), pupil_r=0.28)),
    ("Scottish Fold", kit(skull_w=1.12, skull_h=0.95, cheek=1.1, eye=0.0132,
                          ears=dict(kind="fold", len=0.03, width=0.02, thin=0.26, x=0.5, z=0.66)),
     coat_scottish_fold, cat_eye((0.8, 0.5, 0.18), pupil_r=0.4)),
    ("Maine Coon", kit(H=0.19, L=0.13, depth=0.09, width=0.05, hip_h=0.19, paw=0.018, leg_r=0.012, skull=0.054,
                       ruff=1.35, muzzle=0.012, muzzle_r=0.021,
                       ears=dict(len=0.05, width=0.026, tuft=0.4),
                       tail=dict(len=0.18, r=0.016, tip=0.011, fluff=1.5)), coat_maine_coon,
     cat_eye((0.78, 0.66, 0.22))),
]


def kittens(out, only=None, quick=False):
    for i, (breed, q, coat, eye) in enumerate(KITTEN_BREEDS):
        if only is not None and i not in only:
            continue
        name = f"pet_kitten_{i}"
        LP.log(f"{name}: {breed}")
        Q.make(name, q, coat, os.path.join(out, name + ".glb"), quick=quick, eye=eye,
               extras={"pet": "kitten", "variant": i, "breed": breed})


# ====================================================================== the lizards

LIZARD = dict(
    body_len=0.14, width=0.032, thick=0.02, belly_h=0.012, neck=0.03,
    head_len=0.068, head_w=0.025, head_h=0.018, snout=0.55, eye=0.0105,
    leg_r=0.0064, arm_len=0.028, fore_len=0.03, thigh_len=0.032, shin_len=0.032, toe_r=0.0022, toe_len=0.018,
    tail=dict(len=0.24, r=0.017, tip=0.0025, bones=9),
    frames=(18, 10, 6), sweeps=(1.0, 1.5, 2.0), rough=0.5, tongue=(0.79, 0.17, 0.21),
)


def scales(P, N, col, freq=420.0, amount=0.2, seed=0, belly=None):
    """Small scales: each a touch lighter or darker, the lines between them darker; bigger and squarer
    under the belly."""
    d1, d2, ident = worley(P, freq, seed=seed, jitter=0.8)
    line = 1 - smoothstep(0.04, 0.16, d2 - d1)
    tone = ((ident % 7) / 6.0 - 0.5) * 0.12
    col = col * (1 + tone[:, None]) * (1 - amount * line[:, None])
    if belly is not None:
        b1, b2, _ = worley(P * np.array([1.0, 0.55, 1.0]), freq * 0.55, seed=seed + 3, jitter=0.35)
        bl = 1 - smoothstep(0.03, 0.12, b2 - b1)
        col = col * (1 - amount * 0.6 * (bl * belly)[:, None])
    return col


def lizard_face(P, N, R, body, col, lips, nostril="1a1410"):
    """The mouth's line along the sides of the head, the nostrils."""
    mz = body.extras["mouth_z"]
    hc = body.extras["head_c"]
    along = reg(R, "snout", "head", "jaw") * smoothstep(hc[1] + body.extras["sk"] * 0.6, hc[1] - body.extras["sk"] * 0.4,
                                                        P[:, 1])
    line = (1 - smoothstep(0.0006, 0.0014, np.abs(P[:, 2] - mz))) * along * smoothstep(0.1, 0.5, np.abs(N[:, 0]) + 0.3
                                                                                        - N[:, 1] * 0.5)
    col = darken(col, lips, line * 0.85)
    for c in body.extras["nostrils"]:
        col = darken(col, nostril, near(P, c, 0.0007, 0.0013) * 0.9)
    return col


def lizard_belly(P, N, R, body, lo=0.1, hi=-0.5):
    return underside(P, N, body, lo, hi)


def coat_emerald(P, N, R, body):
    col = fill(P, "3bab3c")
    col = lay(col, "5cc84a", reg(R, "head", "snout", "brow") * 0.6)
    col = lay(col, "c8e27a", lizard_belly(P, N, R, body) * 0.9)
    # darker chevrons down the back, light dots along the flanks
    back = smoothstep(0.35, 0.8, N[:, 2]) * reg(R, "body", "neck", "tail")
    chev = 0.5 + 0.5 * np.cos(2 * np.pi * (P[:, 1] * 38 + np.abs(P[:, 0]) * 30))
    col = lay(col, "1f6e2c", smoothstep(0.72, 0.9, chev) * back * 0.75)
    d1, d2, ident = worley(P, 150, seed=5, jitter=0.9)
    dots = (1 - smoothstep(0.1, 0.16, d1)) * ((ident % 3) == 0) * smoothstep(0.1, 0.6, np.abs(N[:, 0]))
    col = lay(col, "e6f5a8", dots * reg(R, "body", "neck") * 0.9)
    col = lay(col, "2d8a34", reg(R, "toe") * 0.4)
    col = scales(P, N, col, 430, 0.22, belly=lizard_belly(P, N, R, body))
    return lizard_face(P, N, R, body, col, "1d4a1e")


def coat_sapphire(P, N, R, body):
    col = fill(P, "2c5fcf")
    col = lay(col, "3f7fe6", reg(R, "head", "snout", "brow") * 0.6)
    col = lay(col, "a7cdf4", lizard_belly(P, N, R, body) * 0.85)
    # turquoise speckles, dark rings round the tail
    d1, d2, ident = worley(P, 210, seed=9, jitter=0.95)
    spk = (1 - smoothstep(0.12, 0.2, d1)) * ((ident % 2) == 0) * (1 - lizard_belly(P, N, R, body))
    col = lay(col, "52d6dc", spk * 0.85)
    td, tl = along_tail(P, body)
    rings = smoothstep(0.55, 0.75, 0.5 + 0.5 * np.cos(2 * np.pi * td * 28)) * reg(R, "tail") * smoothstep(0.02, 0.06, td)
    col = lay(col, "152a66", rings * 0.85)
    col = lay(col, "1d3f97", smoothstep(0.5, 0.9, N[:, 2]) * reg(R, "body", "neck") * 0.35)
    col = scales(P, N, col, 430, 0.24, seed=2, belly=lizard_belly(P, N, R, body))
    return lizard_face(P, N, R, body, col, "13234f")


def coat_ember(P, N, R, body):
    col = fill(P, "e5641e")
    col = lay(col, "f08a2c", reg(R, "head", "snout", "brow") * 0.5)
    col = lay(col, "f7cf74", lizard_belly(P, N, R, body) * 0.9)
    # dark spots, irregular (a leopard gecko's), bands on the tail
    d1, d2, ident = worley(P * np.array([1.0, 0.8, 1.0]), 120, seed=13, jitter=0.95)
    size = 0.2 + 0.1 * ((ident % 4) / 3.0) + 0.06 * fbm(P, 300, 2, 4)
    spot = (1 - smoothstep(size - 0.04, size + 0.03, d1)) * (1 - lizard_belly(P, N, R, body))
    col = lay(col, "35190c", spot * 0.92)
    td, tl = along_tail(P, body)
    bands = smoothstep(0.6, 0.8, 0.5 + 0.5 * np.cos(2 * np.pi * td * 20)) * reg(R, "tail") * smoothstep(0.03, 0.07, td)
    col = lay(col, "3a1a0c", bands * 0.85 * (1 - lizard_belly(P, N, R, body) * 0.6))
    col = scales(P, N, col, 400, 0.18, seed=6, belly=lizard_belly(P, N, R, body))
    return lizard_face(P, N, R, body, col, "4a200e")


def lizard_eye(iris, pupil="round", pupil_r=0.36):
    return {"iris": iris, "pupil": pupil, "iris_r": 0.9, "pupil_r": pupil_r, "sclera": (0.35, 0.28, 0.14)}


LIZARD_COLOURS = [
    ("Emerald", dict(LIZARD), coat_emerald, lizard_eye((0.86, 0.58, 0.12))),
    ("Sapphire", dict(LIZARD, crest=7), coat_sapphire, lizard_eye((0.9, 0.72, 0.2))),
    ("Ember", dict(LIZARD, head_w=0.027, snout=0.62), coat_ember, lizard_eye((0.8, 0.46, 0.2), "slit", 0.24)),
]


def lizards(out, only=None, quick=False):
    import pets_reptile as RP
    for i, (colour, q, coat, eye) in enumerate(LIZARD_COLOURS):
        if only is not None and i not in only:
            continue
        name = f"pet_lizard_{i}"
        LP.log(f"{name}: {colour}")
        RP.make_lizard(name, q, coat, os.path.join(out, name + ".glb"), quick=quick, eye=eye,
                       extras={"pet": "lizard", "variant": i, "breed": colour})


# ====================================================================== the snails

SNAIL = dict(
    foot_len=0.2, foot_w=0.03, foot_h=0.032, head_r=0.02, eye=0.0062,
    stalk=dict(len=0.055, r=0.0034, feeler=0.016, out=0.32, fwd=0.38),
    shell=dict(centre=(0, 0.03, 0.084), R=0.046, turns=3.2, grow=2.3, end=-78, apex=0.55, tilt=0.15, fat=1.22),
    rough=0.4,
)


def shell_param(P, sp):
    """Where on the shell's coil each point is: the angle along the coil (radians, growing to the
    opening), the angle round the tube (0: outward, + towards the apex's side), and how far along (0..1)."""
    from scipy.spatial import cKDTree
    pts, th = sp["pts"], sp["th"]
    m = 8
    t = np.linspace(0, len(pts) - 1, (len(pts) - 1) * m + 1)
    i0 = np.minimum(np.floor(t).astype(int), len(pts) - 2)
    f = (t - i0)[:, None]
    dense = pts[i0] * (1 - f) + pts[i0 + 1] * f
    dth = th[i0] * (1 - f[:, 0]) + th[i0 + 1] * f[:, 0]
    _, j = cKDTree(dense).query(P)
    c, ax = sp["c"], sp["ax"]
    on = dense[j]
    rad = on - c - np.outer((on - c) @ ax, ax)
    rad /= np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-9)
    v = P - on
    psi = np.arctan2(np.einsum("ij,j->i", v, ax), np.einsum("ij,ij->i", v, rad))
    theta = dth[j]
    along = (theta - th[0]) / (th[-1] - th[0])
    return theta, psi, along


def snail_mouth(P, body):
    """How much a point is inside the shell's opening (the hollow and the body showing in it): 1 deep in it,
    0 on the lip and the shell. (By shape: the coat's regions cannot see a hollow.)"""
    sp = body.extras["spiral"]
    r1 = sp["r"][-1]
    v = P - sp["end"]
    t = v @ sp["tdir"]
    rad = np.linalg.norm(v - np.outer(t, sp["tdir"]), axis=1)
    return smoothstep(0.92, 0.8, rad / r1) * smoothstep(-0.3, -0.12, t / r1)


def snail_body(P, N, R, body, base, sole, dark):
    """The soft body: rounded tubercles (each a little lighter in its middle), the sole and fringe lighter,
    the stalks darker towards their tips, the mantle in the shell's opening darker."""
    col = fill(P, base)
    soft = 1 - reg(R, "shell", "lip")
    col = lay(col, sole, (np.maximum(underside(P, N, body, 0.2, -0.4), reg(R, "skirt") * smoothstep(0.2, -0.3, N[:, 2]))
                          * 0.8) * soft)
    d1, d2, ident = worley(P * np.array([1.0, 0.55, 1.0]), 210, seed=3, jitter=0.8)
    dome = smoothstep(0.0, 0.42, d2 - d1)
    bumps = soft * (1 - reg(R, "bulb"))
    col = col * (1 - bumps * (0.13 * (1 - dome) - 0.04 * ((ident % 5) / 4.0 - 0.5)))[:, None]
    col = lay(col, dark, reg(R, "stalk", "feeler") * 0.25 + reg(R, "bulb") * 0.6 + snail_mouth(P, body) * 0.12)
    col = lay(col, dark, smoothstep(0.5, 0.9, N[:, 2]) * reg(R, "head", "body") * 0.2)
    return col


def snail_shell(P, N, R, body, col, paint):
    """Lays the shell's colours (paint(theta, psi, along) -> colours) over the shell's points, the opening's
    lip pale, fine growth lines across the coil."""
    w = reg(R, "shell", "lip") * (1 - snail_mouth(P, body))
    on = w > 0.02
    if not on.any():
        return col
    theta, psi, along = shell_param(P[on], body.extras["spiral"])
    sc = paint(P[on], theta, psi, along)
    growth = 1 - smoothstep(0.0, 0.25, np.abs(np.sin(theta * 22 + 0.4 * np.sin(psi * 3))))
    sc = sc * (1 - 0.12 * growth[:, None])
    sc = sc * (0.9 + 0.1 * smoothstep(0.0, 0.25, along))[:, None]
    col = col.copy()
    col[on] = col[on] * (1 - w[on, None]) + sc * w[on, None]
    lip = smoothstep(0.5, 0.9, reg(R, "lip")) * w
    col = lay(col, "efe3cf", lip * 0.6)
    return col


def band(psi, at, width):
    return 1 - smoothstep(width * 0.6, width, np.abs(((psi - at + np.pi) % (2 * np.pi)) - np.pi))


def paint_garden(P, theta, psi, along):
    c = fill(P, "b9874c")
    c = lay(c, "d9b07a", smoothstep(-1.2, 0.6, psi) * 0.4)
    flecks = smoothstep(0.1, 0.35, fbm(P, 220, 2, 17))
    for at in (0.35, -0.25, 1.05):
        c = lay(c, "4e2c14", band(psi, at, 0.2) * (1 - flecks * 0.7) * 0.9)
    c = lay(c, "efd6a4", (1 - smoothstep(0.06, 0.12, np.abs(np.sin(theta * 5 + psi)))) * flecks * 0.5)
    return c


def paint_candy(P, theta, psi, along):
    c = fill(P, "f7a3c8")
    stripes = 0.5 + 0.5 * np.cos(psi * 4 + theta * 0.6)
    c = lay(c, "fff2f7", smoothstep(0.55, 0.7, stripes))
    c = lay(c, "e0408a", 1 - smoothstep(0.12, 0.24, stripes))
    return c


def paint_ocean(P, theta, psi, along):
    c = lay(fill(P, "4fcfd2"), "1d58a6", smoothstep(0.15, 0.95, along))
    wave = np.sin(psi * 3 + np.sin(theta * 3) * 0.8)
    c = lay(c, "f2fbff", (1 - smoothstep(0.1, 0.26, np.abs(wave))) * 0.9)
    c = lay(c, "0e3a78", band(psi, -0.9, 0.25) * 0.6)
    return c


def paint_sunshine(P, theta, psi, along):
    c = fill(P, "f7c52c")
    c = lay(c, "fbe27a", smoothstep(-0.8, 0.8, psi) * 0.5)
    c = lay(c, "e8701c", band(psi, 0.15, 0.42) * 0.9)
    c = lay(c, "7a3a12", band(psi, -0.45, 0.1) * 0.8)
    return c


def paint_lilac(P, theta, psi, along):
    c = lay(fill(P, "b896e0"), "e4d3f7", smoothstep(0.6, 0.0, along) * 0.5)
    for at in (0.55, -0.2):
        c = lay(c, "e9dcf8", band(psi, at, 0.28) * 0.85)
    c = lay(c, "6d45a8", band(psi, 0.18, 0.08) * 0.8)
    c = lay(c, "6d45a8", band(psi, -0.62, 0.08) * 0.7)
    return c


def snail_coat(base, sole, dark, paint):
    def coat(P, N, R, body):
        col = snail_body(P, N, R, body, base, sole, dark)
        return snail_shell(P, N, R, body, col, paint)
    return coat


SNAIL_COLOURS = [
    ("Garden", dict(SNAIL), snail_coat("7d7062", "b9ad9c", "3a3129", paint_garden)),
    ("Candy Pink", dict(SNAIL), snail_coat("d8b2c2", "f1dde5", "8a5a6e", paint_candy)),
    ("Ocean Blue", dict(SNAIL), snail_coat("90a6b9", "cbd9e4", "3f5367", paint_ocean)),
    ("Sunshine", dict(SNAIL), snail_coat("d9c38e", "f2e6c0", "7d6a3e", paint_sunshine)),
    ("Lilac", dict(SNAIL), snail_coat("aa9cba", "dcd4e6", "5d4f70", paint_lilac)),
]


def snails(out, only=None, quick=False):
    import pets_snail as SN
    for i, (colour, q, coat) in enumerate(SNAIL_COLOURS):
        if only is not None and i not in only:
            continue
        name = f"pet_snail_{i}"
        LP.log(f"{name}: {colour}")
        SN.make_snail(name, q, coat, os.path.join(out, name + ".glb"), quick=quick,
                      extras={"pet": "snail", "variant": i, "breed": colour})


# ====================================================================== the tiger

# a grown Bengal tiger, full size (metres): long and low, a broad head with ruffs at the cheeks, small round
# ears, thick legs and big paws, the long tail hanging low and turning up at its end
TIGER = dict(
    H=0.95, L=0.98, depth=0.48, width=0.19, hip_h=0.93, paw=0.08, leg_r=0.074, rump=0.2, arm_len=1.2,
    neck_angle=76, neck=0.22, neck_r=0.13, skull=0.16, skull_w=1.12, skull_l=1.15, skull_h=0.8,
    muzzle=0.15, muzzle_r=0.095, muzzle_h=0.85, muzzle_taper=0.9, muzzle_z=0.38, snout_drop=0.14, pads=0.72,
    cheek=1.5, nose=0.03, nose_up=0.55, belly=0.86,
    eye=0.021, eye_spread=14, eye_x=0.4, eye_y=1.02, eye_z=0.12, eye_sink=0.32, eye_up=0.05, brow=1,
    ears=dict(kind="erect", len=0.075, width=0.055, thin=0.36, x=0.66, y=0.22, z=0.58, out=34, fwd=-4, tip=0.55),
    tail=dict(kind="plain", bones=9, len=0.95, r=0.05, tip=0.034, up=-72, curl=80, tip_bones=2),
    thigh_r=0.16, shin_r=0.78, frames=(34, 22, 16), sweeps=(1.3, 1.2, 1.6), rough=0.85,
)


def stripe(phase, w):
    """Stripes (1 on a stripe) at whole numbers of phase, w wide (of the gap between)."""
    v = 0.5 + 0.5 * np.cos(2 * np.pi * phase)
    return smoothstep(1 - w - 0.08, 1 - w + 0.04, v)


def hash01(k, seed=0):
    """A number 0..1 for each whole number k (the same every time)."""
    return np.abs(np.modf(np.sin(k * 12.9898 + seed * 78.233) * 43758.5453)[0])


def brush(phase, along, seed, width=0.32, ends=(-0.15, 0.55), forks=0.3, aa=0.035):
    """Stripes like brush strokes, 0..1: one at each whole number of phase, `along` running down each (1 where
    it starts); each its own width, ending in a point at its own place (ends: along's range), some forked into
    two near their ends."""
    k = np.floor(phase + 0.5)
    d = np.abs(phase - k)                                    # across: 0 on its middle, 0.5 between two
    h1, h2, h3 = hash01(k, seed), hash01(k, seed + 1), hash01(k, seed + 2)
    end = ends[0] + (ends[1] - ends[0]) * h1
    t = np.clip((along - end) / 0.55, 0, 1) ** 0.6            # 0 at its end, 1 well up it
    w = width * (0.55 + 0.75 * h2) * t
    out = 1 - smoothstep(w * 0.5 - aa, w * 0.5 + aa, d)
    fork = (h3 < forks) * (1 - smoothstep(end + 0.12, end + 0.4, along))
    gap = 1 - smoothstep(w * 0.16 - aa * 0.5, w * 0.16 + aa * 0.5, d)
    return np.clip(out * (1 - gap * fork), 0, 1)


def tiger_stripes(P, N, R, body, f=12.5, seed=0):
    """A tiger's stripes, 0..1: down the flanks from the spine like brush strokes (each its own width and
    length, some forked), round the hind legs' outsides, a few on the forelegs, rings on the tail, the marks
    of the face."""
    H, depth, sk = body.extras["H"], body.extras["depth"], body.extras["sk"]
    hc = body.extras["head_c"]
    along = np.clip((P[:, 2] - (H - depth)) / depth, -0.5, 1.5)         # 0 under the chest, 1 on the back
    wob = 0.6 * fbm(P, 3.0, 3, seed) + 0.12 * fbm(P, 11.0, 2, seed + 1)
    torso = reg(R, "chest", "brisket", "belly", "rump", "back", "neck", "shoulder")
    # (the two sides' stripes meet at the spine a little out of step)
    phase = P[:, 1] * f + (H - P[:, 2]) * f * 0.1 + wob + 0.22 * np.tanh(P[:, 0] / 0.03)
    out = torso * brush(phase, along, seed + 3, 0.36, ends=(-0.05, 0.6), forks=0.4)
    # the hind legs: bands round the outside of the thigh, curving
    sidex = np.sign(P[:, 0])
    outer = smoothstep(-0.1, 0.4, N[:, 0] * sidex)
    hind = reg(R, "leg_h") * smoothstep(0.15, 0.35, P[:, 2] / H)
    hp = P[:, 2] * f * 1.1 + (P[:, 1] - body.extras["yH"]) * f * 0.7 + wob
    out = np.maximum(out, hind * brush(hp, outer * 1.6 - 0.3, seed + 7, 0.36, ends=(-0.3, 0.6)))
    # the forelegs: a few thin ones high up on the outside, more on the inside
    fore = reg(R, "leg_f") * smoothstep(0.22, 0.42, P[:, 2] / H)
    out = np.maximum(out, fore * brush(P[:, 2] * f * 1.4 + wob * 0.5, (1 - outer) * 1.4 - 0.2, seed + 11, 0.26,
                                       ends=(-0.2, 0.7), forks=0))
    # the tail: rings, wider towards its end, its end black
    td, tl = along_tail(P, body)
    tails = reg(R, "tail", "tail_tip")
    u = td / tl
    out = np.maximum(out, tails * np.maximum(stripe(td * f * 0.55 + wob * 0.2, 0.22 + 0.2 * u), smoothstep(0.86, 0.9, u)))
    # the face: bars curving over the forehead (parted in the middle), lines back across the cheeks
    head = reg(R, "head", "brow")
    x, y, z = np.abs(P[:, 0]), P[:, 1] - hc[1], P[:, 2] - hc[2]
    top = head * smoothstep(0.38 * sk, 0.52 * sk, z) * smoothstep(-0.3, 0.2, N[:, 2] - N[:, 1] * 0.8)
    bars = brush(z / sk * 4.6 - (x / sk) * 1.4 + wob * 0.1, 1.3 - x / sk * 1.5, seed + 13, 0.36,
                 ends=(-0.2, 0.45), forks=0)
    out = np.maximum(out, top * bars * smoothstep(0.03 * sk, 0.08 * sk, x))
    out = np.maximum(out, top * (1 - smoothstep(0.025 * sk, 0.05 * sk, x)) * smoothstep(0.35 * sk, 0.5 * sk, z))
    sides = reg(R, "cheek", "head") * smoothstep(0.3, 0.6, np.abs(N[:, 0])) * (z < 0.3 * sk)
    cheeks = brush(z / sk * 3.2 - y / sk * 1.4 + 0.3 + wob * 0.08, (y / sk + 0.5) * 1.4, seed + 17, 0.46,
                   ends=(-0.1, 0.4), forks=0.5)
    out = np.maximum(out, sides * cheeks)
    return np.clip(out, 0, 1)


def coat_tiger(P, N, R, body):
    hc, sk = body.extras["head_c"], body.extras["sk"]
    col = fill(P, "d66a1f")
    col = lay(col, "b85416", smoothstep(0.3, 0.9, N[:, 2]) * 0.45)                  # deeper along the back
    col = lay(col, "e5913f", smoothstep(0.2, -0.3, N[:, 2]) * 0.4)                  # paler low on the sides
    white = "f3ede2"
    belly = underside(P, N, body, 0.05, -0.55) * (1 - 0.6 * legs_of(R))
    inner = legs_of(R) * smoothstep(-0.3, -0.75, N[:, 0] * np.sign(P[:, 0]))       # the legs' insides
    col = lay(col, white, np.maximum(belly, inner * 0.8) * 0.92)
    # the face's white: the muzzle, the chin, the cheeks' ruffs below the eyes, spots over the eyes
    x, y, z = np.abs(P[:, 0]), P[:, 1] - hc[1], P[:, 2] - hc[2]
    face_w = reg(R, "pads") * smoothstep(0.55, 0.2, N[:, 2]) + reg(R, "chin") + reg(R, "muzzle") * smoothstep(0.0, -0.5, N[:, 2])
    face_w = face_w + reg(R, "cheek") * smoothstep(0.05 * sk, -0.25 * sk, z)
    for c in [e[0] for e in body.eyes]:
        face_w = face_w + near(P, c + np.array([0, sk * 0.05, sk * 0.27]), sk * 0.11, sk * 0.2) * reg(R, "head", "brow")
    col = lay(col, white, np.clip(face_w, 0, 1) * 0.95)
    col = lay(col, "ece3d2", reg(R, "paw") * smoothstep(0.1, -0.6, N[:, 2]) * 0.5)
    st = tiger_stripes(P, N, R, body)
    col = darken(col, "15100c", st * (0.95 - 0.35 * belly))
    # the ears: black backs with a white spot, white fur inside
    back = np.zeros(len(P))
    spot = np.zeros(len(P))
    for (base, tip, front) in body.extras.get("ears", []):
        behind = smoothstep(0.0, -0.4, N @ front)
        back = np.maximum(back, behind)
        mid = base + (tip - base) * 0.45
        spot = np.maximum(spot, behind * near(P, mid, sk * 0.09, sk * 0.16))
    ear = reg(R, "ear")
    col = lay(col, "1b1410", ear * back * 0.95)
    col = lay(col, white, ear * spot)
    col = lay(col, "efe6d8", inner_ear(P, N, R, body) * 0.9)
    # whiskers' roots: rows of dark dots on the white pads
    d1, d2, ident = worley(P * np.array([1.0, 1.0, 1.6]), 150.0, seed=21, jitter=0.5)
    dots = (1 - smoothstep(0.1, 0.2, d1)) * reg(R, "pads") * smoothstep(-0.3, 0.2, P[:, 2] - body.extras["nose"][2] + 0.02)
    col = darken(col, "2a1f19", dots * 0.7)
    col = fur(P, N, col, 0.06, scale=4.0, legs=legs_of(R))
    return cat_face(P, N, R, body, col, nose="b56d64", rims="120d0a", ear_in="efe6d8", rim_w=sk * 0.06, mouth="191210")


def tigers(out, only=None, quick=False):
    for i, breed in enumerate(["Bengal Tiger"]):
        if only is not None and i not in only:
            continue
        name = f"pet_tiger_{i}"
        LP.log(f"{name}: {breed}")
        Q.make(name, dict(TIGER), coat_tiger, os.path.join(out, name + ".glb"), quick=quick, size=2048, faces=12000,
               step=0.0055, eye={"iris": (0.86, 0.6, 0.14), "pupil": "round", "iris_r": 0.9, "pupil_r": 0.36,
                                 "sclera": (0.75, 0.68, 0.55)},
               extras={"pet": "tiger", "variant": i, "breed": breed})


# ====================================================================== the narwhals

NARWHAL = dict(
    len=0.34, girth=0.074, z=0.11, tail_up=0.1,
    fluke=dict(span=0.09, chord=0.056, thick=0.0062, sweep=28),
    flipper=dict(len=0.045, chord=0.026, thick=0.0055),
    tusk=dict(len=0.17, r=0.0062, tip=0.0019, up=0.1),
    eye=0.0115, hover=0.85, size=0.5, speeds=(1.2, 3.0, 6.0), rough=0.45,
)


def tusk_spiral(P, body, turns=7.0):
    """Where on the tusk's spiral each point is: the groove (0..1, winding to the left as a narwhal's does)
    and how far along the tusk (0 at the lip, 1 at the tip)."""
    tb, tt = body.extras["tusk"]
    a = tt - tb
    La = np.linalg.norm(a)
    a = a / La
    t = (P - tb) @ a / La
    e1 = unit(np.cross(a, [0, 0, 1]))
    e2 = np.cross(a, e1)
    v = P - tb
    ang = np.arctan2(v @ e2, v @ e1)
    return stripe(t * turns - ang / (2 * np.pi), 0.3), np.clip(t, 0, 1)


def narwhal_coat(base, back, belly, spot, ivory, groove, seed=0, spots=1.0):
    def coat(P, N, R, body):
        Rg = body.extras["R"]
        col = fill(P, base)
        col = lay(col, back, smoothstep(0.1, 0.8, N[:, 2]) * 0.6)
        col = lay(col, belly, smoothstep(-0.05, -0.6, N[:, 2]) * 0.9)
        # mottled spots: crowded on the back, fewer down the sides, none underneath
        d1, d2, ident = worley(P * np.array([1.0, 0.8, 1.0]), 95, seed=seed, jitter=0.9)
        r = 0.16 + 0.22 * ((ident % 7) / 6.0)
        sp = 1 - smoothstep(r - 0.07, r + 0.02, d1)
        where = smoothstep(-0.3, 0.55, N[:, 2]) * (1 - reg(R, "tusk")) * (1 - 0.6 * reg(R, "head"))
        col = lay(col, spot, sp * where * 0.8 * spots)
        col = lay(col, spot, reg(R, "fluke", "flipper") * smoothstep(-0.2, 0.6, N[:, 2]) * 0.3)
        # the smile: a little curved line low on the front of the head; the blowhole on top
        m = body.extras["mouth"]
        x = P[:, 0] / Rg
        curve = m[2] + Rg * 0.22 * x * x
        front = reg(R, "head") * smoothstep(0.0, -0.4, N[:, 1] - 0.3) * (1 - smoothstep(0.38, 0.48, np.abs(x)))
        line = (1 - smoothstep(0.001, 0.002, np.abs(P[:, 2] - curve))) * front
        col = darken(col, "2a1d26", line * 0.75)
        hole = body.extras["blowhole"]
        hd = np.hypot(P[:, 0] / 1.6, P[:, 1] - hole[1])
        col = darken(col, "2a1d26", (1 - smoothstep(0.003, 0.0048, hd)) * smoothstep(0.6, 0.85, N[:, 2]) * 0.6)
        # the tusk: ivory, its groove winding round, whiter to the tip
        g, t = tusk_spiral(P, body)
        tc = lay(lay(fill(P, ivory), groove, g * 0.65), "ffffff", smoothstep(0.6, 1.0, t) * 0.3)
        tw = smoothstep(0.4, 0.7, reg(R, "tusk"))
        col = col * (1 - tw[:, None]) + tc * tw[:, None]
        return col
    return coat


NARWHAL_COLOURS = [
    ("Arctic", narwhal_coat("cfd6de", "8e99a6", "f4f7fa", "4b5562", "efe6d0", "b4a385", seed=1)),
    ("Bubblegum", narwhal_coat("f6a9c9", "e57aab", "ffe6f1", "c95b8e", "fff3f8", "e6a2c2", seed=2, spots=0.7)),
    ("Lagoon", narwhal_coat("5cc8c2", "2e9c9f", "d9f6f2", "1f7480", "f3fbf8", "a3d6cd", seed=3, spots=0.8)),
]


def narwhals(out, only=None, quick=False):
    import pets_narwhal as NW
    for i, (colour, coat) in enumerate(NARWHAL_COLOURS):
        if only is not None and i not in only:
            continue
        name = f"pet_narwhal_{i}"
        LP.log(f"{name}: {colour}")
        NW.make_narwhal(name, dict(NARWHAL), coat, os.path.join(out, name + ".glb"), quick=quick,
                        extras={"pet": "narwhal", "variant": i, "breed": colour})


# ====================================================================== the stegosaurs

# a tiny stegosaurus (metres): short forelegs, long hind legs and high hips, a small head held low, a thick
# tail held out; its plates and spikes are added by stego_parts
STEGO = dict(
    H=0.13, L=0.15, depth=0.072, width=0.052, hip_h=0.195, paw=0.019, leg_r=0.0145, rump=0.056,
    neck_angle=96, neck=0.05, neck_r=0.03, skull=0.034, skull_w=0.9, skull_l=1.1, skull_h=0.82,
    muzzle=0.03, muzzle_r=0.019, muzzle_h=0.72, muzzle_taper=0.75, muzzle_z=0.3, snout_drop=0.25, pads=0.45,
    cheek=0.7, nose=0.0045, nose_up=0.5, belly=1.05,
    eye=0.0085, eye_spread=55, eye_x=0.55, eye_y=0.75, eye_z=0.18, eye_sink=0.25, eye_up=0.15,
    ears=dict(kind="none", len=0.01, width=0.01),
    tail=dict(kind="plain", bones=6, len=0.22, r=0.034, tip=0.008, up=6, curl=-4, tip_bones=2),
    thigh_r=0.036, shin_r=0.85, frames=(20, 12, 8), sweeps=(0.8, 1.1, 1.6), rough=0.6,
    arm_len=1.0, fore_len=1.0,
    plates=dict(n=11, h=0.088, thin=0.17, lean=14), sit_tail=(4, -1), lie_tail=(-6, -2),
    spikes=dict(len=0.045, r=0.0065, at=(0.78, 0.9)),
)


def stego_parts(B, rig, q):
    """The plates (two staggered rows along the back, biggest over the hips, from the neck to halfway
    down the tail) and the tail's four spikes."""
    from pets_narwhal import skin_along
    pl = q["plates"]
    tail = [np.array(p) for p in B.extras["tail"]]
    yF, yH = B.extras["yF"], B.extras["yH"]
    # the middle line to cast up from: the neck's root, along the body, out along the tail
    neck0 = np.array(B.bones["neck"].head)
    path = [neck0 + np.array([0, 0.0, -0.01]), np.array(B.bones["chest"].head), np.array(B.bones["spine"].head),
            np.array(B.bones["root"].head)] + tail[1:]
    path = [p * np.array([0, 1, 1]) for p in path]
    seg = np.array([np.linalg.norm(b - a) for a, b in zip(path[:-1], path[1:])])
    cum = np.concatenate([[0], np.cumsum(seg)])
    body_len = cum[3]                        # (neck root to hips)
    def along(u):                            # u: 0 at the neck's root, 1 at the hips, on past them down the tail
        d = np.clip(u * body_len, 0, cum[-1] - 1e-6)
        i = int(np.searchsorted(cum, d, side="right") - 1)
        f = (d - cum[i]) / seg[i]
        return path[i] * (1 - f) + path[i + 1] * f, unit(path[i + 1] - path[i])
    spine = [n for n in ("neck", "chest", "spine", "root") if n in B.bones] + rig["tail"]
    def nearest_bone(p):
        best, bn = 1e9, "root"
        for n in spine:
            b = B.bones[n]
            ab = b.tail - b.head
            t = np.clip((p - b.head) @ ab / (ab @ ab), 0, 1)
            d = np.linalg.norm(p - b.head - t * ab)
            if d < best:
                best, bn = d, n
        return bn
    n = pl["n"]
    tops = []
    for i in range(n):
        u = 1.55 * i / (n - 1)                # from the neck's root to halfway down the tail
        mid, fwd = along(u)
        side = 1 if i % 2 == 0 else -1
        top = skin_along(B, mid, np.array([0, 0, 1.0]))
        k = math.sin(math.pi * min(1.0, u / 2.0))              # biggest over the hips (u = 1)
        h = pl["h"] * (0.3 + 0.7 * k)
        lean = math.radians(pl["lean"]) * side
        up = unit([math.sin(lean), -0.08, math.cos(lean)])
        base = top + np.array([side * h * 0.1, 0, -h * 0.16])
        mid_p = base + up * h * 0.45
        tip = base + up * h
        bl = h * 0.3
        bone = nearest_bone(top)
        # (a kite: narrow where it grows out of the back, widest under its middle, pointed)
        B.add(Cone(base, mid_p, bl * 0.55, bl * 1.0, bone, "plate", k=h * 0.05, flat=[1, 0, 0], thin=pl["thin"]))
        B.add(Cone(mid_p, tip, bl * 1.0, bl * 0.08, bone, "plate", k=h * 0.04, flat=[1, 0, 0], thin=pl["thin"]))
        tops.append(tip)
    # the spikes: two pairs near the tail's end, out, back and up
    sp = q["spikes"]
    for j, u in enumerate(sp["at"]):
        mid, fwd = along(1.0 + u * (cum[-1] - body_len) / body_len)
        bone = nearest_bone(mid)
        for side in (1, -1):
            d = unit([side * 0.85, 0.45 + 0.25 * j, 0.35])
            surf = skin_along(B, mid, d)
            L_ = sp["len"] * (1.0 - 0.15 * j)
            B.add(Cone(surf - d * sp["r"] * 1.2, surf + d * L_, sp["r"], 0.0012, bone, "spike", k=sp["r"] * 0.6))
            tops.append(surf + d * L_)
    B.extras["size"] = float(max(B.extras["size"], max(t[2] for t in tops)))


def stego_coat(base, belly, plate, tip, stripe_col, spike="efe5cf", seed=0):
    def coat(P, N, R, body):
        H = body.extras["H"]
        col = fill(P, base)
        col = lay(col, belly, underside(P, N, body, 0.15, -0.5) * 0.85)
        # broad soft stripes over the back, across
        back = smoothstep(0.1, 0.7, N[:, 2]) * reg(R, "chest", "belly", "rump", "back", "tail", "neck", "shoulder")
        band = 0.5 + 0.5 * np.cos(2 * np.pi * (P[:, 1] * 22 + 0.5 * fbm(P, 6, 2, seed)))
        col = lay(col, stripe_col, smoothstep(0.55, 0.8, band) * back * 0.55)
        # the plates: the skin's colour at their roots, bright towards their edges and tips
        pw = reg(R, "plate")
        hz = np.clip((P[:, 2] - H * 0.9) / (body.extras["size"] - H * 0.9), 0, 1)
        pc = lay(fill(P, plate), tip, smoothstep(0.45, 0.95, hz))
        col = col * (1 - pw[:, None]) + pc * pw[:, None]
        col = lay(col, spike, reg(R, "spike") * 0.9)
        col = scales(P, N, col, 180, 0.12, seed=seed)
        col = darken(col, "1c1714", mouth_line(R) * 0.7)
        col = darken(col, "1c1714", eye_rims(P, body, body.extras["sk"] * 0.1) * 0.6)
        return col
    return coat


STEGO_COLOURS = [
    ("Fern", stego_coat("6f9f48", "d6e3a0", "e0a63a", "e04a2a", "4d7a30", seed=1),
     lizard_eye((0.86, 0.6, 0.14))),
    ("Violet", stego_coat("8a6bb8", "dccdf0", "e57fb3", "ffd2ea", "64489a", seed=2),
     lizard_eye((0.95, 0.78, 0.25))),
    ("Sunset", stego_coat("e08a3c", "f6d8a8", "ffcc4a", "d8302a", "b45d26", seed=3),
     lizard_eye((0.35, 0.62, 0.3))),
]


def stegosaurs(out, only=None, quick=False):
    for i, (colour, coat, eye) in enumerate(STEGO_COLOURS):
        if only is not None and i not in only:
            continue
        name = f"pet_stegosaurus_{i}"
        LP.log(f"{name}: {colour}")
        Q.make(name, dict(STEGO), coat, os.path.join(out, name + ".glb"), quick=quick, eye=eye, step=0.0011,
               extend=stego_parts, extras={"pet": "stegosaurus", "variant": i, "breed": colour})


# ====================================================================== the space aliens

def aliens(out, only=None, quick=False):
    """The twenty patterns (pets_alien_coats.PATTERNS) on the one shape (pets_alien.py), made once."""
    import pets_alien
    import pets_alien_coats
    pets_alien.make_aliens(out, pets_alien_coats.PATTERNS, only=only, quick=quick)


KINDS = {
    "puppy": puppies,
    "kitten": kittens,
    "lizard": lizards,
    "snail": snails,
    "tiger": tigers,
    "narwhal": narwhals,
    "stegosaurus": stegosaurs,
    "alien": aliens,
}
