"""Scale reference: a neutral 1.83 m male mannequin."""
import numpy as np

from . import loft as L
from .util import join_arrays, new_mesh_object, taubin_smooth, voxel_remesh

MANNEQUIN_HEIGHT = 1.83
MANNEQUIN_X = -0.85


def build_mannequin(mat, col):
    h = MANNEQUIN_HEIGHT
    x0 = MANNEQUIN_X
    parts = []
    # torso
    st = [dict(s=0.0, hw=0.10, f=0.07, b=0.08), dict(s=0.25, hw=0.17, f=0.10, b=0.11),
          dict(s=0.55, hw=0.16, f=0.11, b=0.11), dict(s=0.85, hw=0.21, f=0.11, b=0.12),
          dict(s=1.0, hw=0.09, f=0.06, b=0.07)]
    v, f, _ = L.loft_stations([(x0, 0, 0.86), (x0, 0, 1.52)], st, n_rings=30, ring_n=32)
    parts.append((v, f))
    # neck + head
    parts.append(L.tube(np.array([[x0, 0, 1.50], [x0, 0, 1.62]]), 0.058, ring_n=16))
    parts.append(L.ellipsoid((x0, -0.01, 1.715), (0.078, 0.10, 0.118)))
    for sx in (1, -1):
        # legs
        leg = np.array([[x0 + sx * 0.10, 0, 0.95], [x0 + sx * 0.11, -0.01, 0.50], [x0 + sx * 0.12, 0.02, 0.07]])
        pts, _ = L.smooth_path(leg, 30)
        parts.append(L.tube(pts, np.linspace(0.095, 0.045, 30), ring_n=20))
        parts.append(L.ellipsoid((x0 + sx * 0.12, -0.05, 0.04), (0.05, 0.13, 0.045)))
        # arms
        arm = np.array([[x0 + sx * 0.19, 0, 1.45], [x0 + sx * 0.29, 0, 1.15], [x0 + sx * 0.35, -0.03, 0.88]])
        pts, _ = L.smooth_path(arm, 24)
        parts.append(L.tube(pts, np.linspace(0.058, 0.035, 24), ring_n=16))
        parts.append(L.ellipsoid((x0 + sx * 0.37, -0.03, 0.80), (0.03, 0.05, 0.09)))
    v, f = join_arrays(parts)
    obj = new_mesh_object("ScaleMannequin_183cm", v, f, col, material=mat)
    voxel_remesh(obj, 0.012)
    taubin_smooth(obj.data, iterations=6)
    obj["height_m"] = h
    return obj
