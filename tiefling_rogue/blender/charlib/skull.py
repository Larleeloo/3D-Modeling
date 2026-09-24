"""Head and neck base shape, built from anatomical masses.

Instead of one lofted egg, the head is assembled like a sculptor's block-in:
cranium, forehead, a lofted face mask (cheek planes), the muzzle
(upper jaw / teeth arch), a U-shaped mandible with ramus and chin, the floor
under the jaw, a slender forward-leaning neck and the sternocleidomastoid
cords. The pieces overlap and are fused by the body's voxel union, then
filleted, so the jaw line, cheekbones and throat stay readable.

Proportions follow the reference sheet: heart-shaped face (wide, high
cheekbones, a lower face that tapers to a small, forward-pointing chin),
a jaw line that rises steeply from the chin to just under the ear lobe,
deep-set eyes under a soft brow, a long slender neck.

All values are metres; the character faces -Y and her left is +X.
"""
import numpy as np

from . import loft as L

# Cranium centre (roughly between the ears, slightly above eye level)
CRANIUM_C = (0.0, 0.014, 1.621)
CRANIUM_R = (0.0700, 0.095, 0.087)

# Left-side landmarks (mirrored for the right side)
CHIN = (0.0, -0.066, 1.502)            # menton / chin centre of the jaw tube
JAW_ANGLE = (0.0455, 0.014, 1.540)     # gonion, just under the ear lobe
RAMUS_TOP = (0.053, 0.026, 1.578)      # jaw joint in front of the ear
MASTOID = (0.050, 0.038, 1.562)        # behind the ear lobe
STERNAL = (0.013, -0.018, 1.436)       # SCM insertion beside the sternal notch


def _sym(parts):
    return parts + [(L.mirror_x(v), L.flip_faces(f)) for v, f in parts]


def mandible():
    """V-shaped jaw: ramus -> angle -> body (rising steeply) -> chin -> mirrored."""
    left = [RAMUS_TOP, JAW_ANGLE, (0.036, -0.021, 1.521), (0.018, -0.051, 1.507), CHIN]
    right = [(-p[0], p[1], p[2]) for p in reversed(left[:-1])]
    pts, _ = L.smooth_path(left + right, 64)
    t = np.linspace(0, 1, len(pts))
    # radius: ramus .. defined angle .. crisp body .. chin (centre) .. mirrored
    r = L.pchip([0, 0.12, 0.3, 0.42, 0.5, 0.58, 0.7, 0.88, 1.0],
                [0.0082, 0.0098, 0.0078, 0.0090, 0.0102, 0.0090, 0.0078, 0.0098, 0.0082], t)
    return L.tube(pts, r, ring_n=16, lateral_hint=(0, 0, 1))


# Face mask: one smooth lofted surface for the cheek planes, from the chin up
# to the brow, sized to the reference (half widths / front depth at x = 0).
# Below the cheekbones every section stays inside the jaw line, so the lower
# face tapers to the chin (heart shape) and the jaw edge stays readable.
#            z      hw     front  back   exp   cy(forward shift)
FACE_MASK = [(1.508, 0.022, 0.024, 0.018, 2.0, 0.052),
             (1.520, 0.036, 0.044, 0.024, 2.0, 0.039),
             (1.533, 0.048, 0.054, 0.034, 2.0, 0.031),
             (1.548, 0.061, 0.059, 0.041, 2.0, 0.027),
             (1.565, 0.0685, 0.061, 0.045, 2.1, 0.025),
             (1.582, 0.0720, 0.060, 0.047, 2.2, 0.024),
             (1.598, 0.0710, 0.058, 0.048, 2.3, 0.022),
             (1.613, 0.0675, 0.056, 0.048, 2.3, 0.020),
             (1.628, 0.060, 0.050, 0.045, 2.2, 0.016)]


def face_mask():
    z0, z1 = FACE_MASK[0][0], FACE_MASK[-1][0]
    st = [dict(s=(z - z0) / (z1 - z0), hw=hw, f=f, b=b, e=e, cy=cy) for z, hw, f, b, e, cy in FACE_MASK]
    v, f, _ = L.loft_stations([(0, 0.0, z0), (0, 0.0, z1)], st, n_rings=40, ring_n=56)
    return v, f


def neck():
    st = [dict(s=0.0, hw=0.048, f=0.047, b=0.054),
          dict(s=0.45, hw=0.040, f=0.041, b=0.046),
          dict(s=1.0, hw=0.037, f=0.037, b=0.044)]
    v, f, _ = L.loft_stations([(0, 0.029, 1.392), (0, 0.016, 1.468), (0, 0.006, 1.548)], st,
                              n_rings=18, ring_n=40)
    return v, f


def sternocleidomastoid():
    pts, _ = L.smooth_path([MASTOID, (0.041, 0.006, 1.492), (0.026, -0.017, 1.458), STERNAL], 24)
    r = L.pchip([0, 0.4, 1.0], [0.0078, 0.0062, 0.0048], np.linspace(0, 1, len(pts)))
    return L.tube(pts, r, ring_n=12)


def skull_parts():
    parts = [
        L.ellipsoid(CRANIUM_C, CRANIUM_R, n_u=48, n_v=32),
        L.ellipsoid((0.0, -0.034, 1.633), (0.060, 0.055, 0.050), n_u=40, n_v=24),   # forehead
        face_mask(),
        L.ellipsoid((0.0, -0.055, 1.539), (0.029, 0.033, 0.029), n_u=32, n_v=20),   # muzzle
        # small, forward chin: two mental tubercles
        L.ellipsoid((0.0058, -0.067, 1.5075), (0.0090, 0.0125, 0.0100), n_u=24, n_v=16),
        L.ellipsoid((-0.0058, -0.067, 1.5075), (0.0090, 0.0125, 0.0100), n_u=24, n_v=16),
        # floor under the jaw, tilted up towards the back along the jaw line
        L.ellipsoid((0.0, -0.020, 1.518), (0.028, 0.047, 0.010), rot=L.rot_xyz(24, 0, 0), n_u=32, n_v=16),
        mandible(),
        neck(),
    ]
    left = [sternocleidomastoid()]
    return parts + _sym(left)
