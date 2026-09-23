"""Head and neck base shape, built from anatomical masses.

Instead of one lofted egg, the head is assembled like a sculptor's block-in:
cranium, forehead, a lofted face mask (cheek planes), the muzzle
(upper jaw / teeth arch), a U-shaped mandible with ramus and chin, the floor
under the jaw, a slender forward-leaning neck and the sternocleidomastoid
cords. The pieces overlap and are fused by the body's voxel union, then
filleted, so the jaw line, cheekbones and throat stay readable.

Proportions follow the reference sheet: heart-shaped face (wide, high
cheekbones, narrow jaw, small forward chin), deep-set eyes under a soft brow,
a long slender neck.

All values are metres; the character faces -Y and her left is +X.
"""
import numpy as np

from . import loft as L

# Cranium centre (roughly between the ears, slightly above eye level)
CRANIUM_C = (0.0, 0.014, 1.621)
CRANIUM_R = (0.0700, 0.095, 0.087)

# Left-side landmarks (mirrored for the right side)
JAW_ANGLE = (0.0465, 0.016, 1.517)     # gonion, below the ear lobe
RAMUS_TOP = (0.055, 0.024, 1.560)      # jaw joint in front of the ear
MASTOID = (0.050, 0.036, 1.556)        # behind the ear lobe
STERNAL = (0.013, -0.036, 1.436)       # SCM insertion beside the sternal notch


def _sym(parts):
    return parts + [(L.mirror_x(v), L.flip_faces(f)) for v, f in parts]


def mandible():
    """U-shaped jaw: ramus -> angle -> body -> chin -> mirrored."""
    left = [RAMUS_TOP, JAW_ANGLE, (0.038, -0.020, 1.506), (0.019, -0.048, 1.493), (0.0, -0.059, 1.491)]
    right = [(-p[0], p[1], p[2]) for p in reversed(left[:-1])]
    pts, _ = L.smooth_path(left + right, 64)
    t = np.linspace(0, 1, len(pts))
    # radius: ramus .. defined angle .. crisp body .. chin (centre) .. mirrored
    r = L.pchip([0, 0.12, 0.3, 0.42, 0.5, 0.58, 0.7, 0.88, 1.0],
                [0.0095, 0.0122, 0.0092, 0.0110, 0.0120, 0.0110, 0.0092, 0.0122, 0.0095], t)
    return L.tube(pts, r, ring_n=16, lateral_hint=(0, 0, 1))


# Face mask: one smooth lofted surface for the cheek planes, from the jaw up
# to the brow, sized to the reference (half widths / front depth at x = 0).
#            z      hw     front  back   exp   cy(forward shift)
FACE_MASK = [(1.500, 0.041, 0.050, 0.030, 2.0, 0.020),
             (1.512, 0.052, 0.055, 0.036, 2.0, 0.022),
             (1.525, 0.060, 0.058, 0.040, 2.0, 0.024),
             (1.540, 0.065, 0.060, 0.042, 2.1, 0.025),
             (1.557, 0.068, 0.061, 0.044, 2.2, 0.025),
             (1.577, 0.0725, 0.060, 0.046, 2.3, 0.024),
             (1.594, 0.0715, 0.058, 0.048, 2.4, 0.022),
             (1.612, 0.068, 0.056, 0.048, 2.3, 0.020),
             (1.628, 0.060, 0.050, 0.045, 2.2, 0.016)]


def face_mask():
    z0, z1 = FACE_MASK[0][0], FACE_MASK[-1][0]
    st = [dict(s=(z - z0) / (z1 - z0), hw=hw, f=f, b=b, e=e, cy=cy) for z, hw, f, b, e, cy in FACE_MASK]
    v, f, _ = L.loft_stations([(0, 0.0, z0), (0, 0.0, z1)], st, n_rings=40, ring_n=56)
    return v, f


def neck():
    st = [dict(s=0.0, hw=0.047, f=0.045, b=0.053),
          dict(s=0.45, hw=0.042, f=0.041, b=0.048),
          dict(s=1.0, hw=0.040, f=0.039, b=0.045)]
    v, f, _ = L.loft_stations([(0, 0.028, 1.392), (0, 0.016, 1.468), (0, 0.006, 1.548)], st,
                              n_rings=18, ring_n=40)
    return v, f


def sternocleidomastoid():
    pts, _ = L.smooth_path([MASTOID, (0.041, 0.004, 1.492), (0.026, -0.024, 1.458), STERNAL], 24)
    r = L.pchip([0, 0.4, 1.0], [0.0095, 0.0075, 0.0065], np.linspace(0, 1, len(pts)))
    return L.tube(pts, r, ring_n=12)


def skull_parts():
    parts = [
        L.ellipsoid(CRANIUM_C, CRANIUM_R, n_u=48, n_v=32),
        L.ellipsoid((0.0, -0.034, 1.633), (0.060, 0.055, 0.050), n_u=40, n_v=24),   # forehead
        face_mask(),
        L.ellipsoid((0.0, -0.050, 1.525), (0.033, 0.033, 0.031), n_u=32, n_v=20),   # muzzle
        # squarer chin: two mental tubercles instead of one ball
        L.ellipsoid((0.0075, -0.058, 1.494), (0.0110, 0.0140, 0.0120), n_u=24, n_v=16),
        L.ellipsoid((-0.0075, -0.058, 1.494), (0.0110, 0.0140, 0.0120), n_u=24, n_v=16),
        L.ellipsoid((0.0, -0.014, 1.508), (0.030, 0.044, 0.014), n_u=32, n_v=16),   # floor under the jaw
        mandible(),
        neck(),
    ]
    left = [sternocleidomastoid()]
    return parts + _sym(left)
