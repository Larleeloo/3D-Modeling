"""
The pets themselves: each breed's or colour's shape (the numbers pets_quadruped.py and the other
builders take) and its coat (a colour for every point of its surface). The order of each list is the
game's (Unlockables.PUPPIES, KITTENS, ...): the n-th is variant n.

A coat is a function coat(P, N, R, body) -> sRGB colours (n, 3): P the points (metres, Z up, the nose
towards -Y, +X the animal's left), N their normals, R how much each region of the body (chest, head,
muzzle, ear, leg_f, paw, tail ...) each point is, body the Body (its extras: head_c, nose, mouth).
"""

import os

import numpy as np

import lobby_pets as LP
import pets_quadruped as Q
from lobby_pets import fbm, smoothstep, srgb, value_noise, worley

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


def near(P, c, r0, r1):
    """1 within r0 of point c, fading to 0 at r1."""
    d = np.linalg.norm(P - np.asarray(c), axis=1)
    return 1 - smoothstep(r0, r1, d)


def eye_rims(P, body, width):
    """The dark rims round the eyes (1 at the eye's edge, fading over `width`)."""
    out = np.zeros(len(P))
    for (c, r, g, u, bone) in body.eyes:
        d = np.linalg.norm(P - c, axis=1) - r * 1.05
        out = np.maximum(out, 1 - smoothstep(0, width, d))
    return out


def mouth_line(R, sharp=0.32):
    """The line where the muzzle meets the chin (the lips), 0..1."""
    m, c = R.get("pads", 0), R.get("chin", 0)
    if np.isscalar(m) or np.isscalar(c):
        return 0.0
    t = np.minimum(m, c) / np.maximum(m + c, 1e-6)
    return smoothstep(sharp, 0.48, t)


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
    for (c, r, g, u, bone) in body.eyes:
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


KINDS = {
    "puppy": puppies,
}
