"""Ridged horns and the long tapered tail."""
import numpy as np

from . import loft as L
from .util import new_mesh_object

HORN_CONTROL = [  # left horn: from the top-front corner of the forehead, up, out and back
    (0.040, -0.018, 1.650),
    (0.050, -0.040, 1.676),
    (0.062, -0.040, 1.715),
    (0.076, -0.020, 1.752),
    (0.092, 0.018, 1.780),
    (0.108, 0.066, 1.795),
    (0.122, 0.118, 1.796),
    (0.132, 0.160, 1.785),
]

TAIL_CONTROL = [  # root inside the lower back -> curled tip beside the left calf
    (0.000, 0.070, 0.968),
    (0.004, 0.118, 0.952),
    (0.030, 0.158, 0.870),
    (0.078, 0.172, 0.745),
    (0.140, 0.150, 0.600),
    (0.192, 0.106, 0.478),
    (0.236, 0.058, 0.388),
    (0.272, 0.030, 0.352),
    (0.302, 0.020, 0.372),
    (0.316, 0.022, 0.418),
    (0.306, 0.030, 0.462),
    (0.286, 0.040, 0.482),
]


def _add_uv(obj, n_rings, ring_n, name):
    """UV: u around, v along the length (0 root -> 1 tip). Caps get v of their ring."""
    me = obj.data
    uv = me.uv_layers.new(name=name)
    n_body = n_rings * ring_n
    data = []
    for poly in me.polygons:
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index
            if vi < n_body:
                r, k = divmod(vi, ring_n)
                data.append((k / ring_n, r / (n_rings - 1)))
            else:
                data.append((0.5, 0.0 if vi == n_body else 1.0))
    uv.data.foreach_set("uv", np.array(data, dtype=np.float32).ravel())


def build_horns(mat, col):
    objs = []
    n_rings, ring_n = 90, 28
    pts, length = L.smooth_path(HORN_CONTROL, n_rings)
    _, X, Y = L.path_frames(pts, (1, 0, 0), (0, -1, 0))
    t = np.linspace(0, 1, n_rings)
    r = L.pchip([0, 0.12, 0.35, 0.6, 0.85, 1.0], [0.0270, 0.0250, 0.0190, 0.0125, 0.0062, 0.0008], t)
    # growth rings: shallow grooves that fade towards the tip
    grooves = 1.0 - 0.075 * np.abs(np.sin(np.pi * t * 15.0)) ** 0.35 * (1 - L.pchip([0, 0.7, 1], [0, 0.4, 1], t))
    grooves[t < 0.1] = 1.0
    r = r * grooves
    sec = {"hw": r * 1.06, "f": r * 0.95, "b": r, "e": np.full(n_rings, 2.0),
           "cx": np.zeros(n_rings), "cy": np.zeros(n_rings)}
    v, f = L.loft(pts, X, Y, sec, ring_n=ring_n)
    for side in ("L", "R"):
        vv, ff = (v, f) if side == "L" else (L.mirror_x(v), L.flip_faces(f))
        obj = new_mesh_object(f"Horn.{side}", vv, ff, col, material=mat)
        _add_uv(obj, n_rings, ring_n, "HornUV")
        mod = obj.modifiers.new("Subsurf", "SUBSURF")
        mod.levels = 1
        mod.render_levels = 2
        objs.append(obj)
    return objs


def build_tail(mat, col):
    n_rings, ring_n = 120, 20
    pts, length = L.smooth_path(TAIL_CONTROL, n_rings)
    _, X, Y = L.path_frames(pts, (1, 0, 0), (0, -1, 0))
    t = np.linspace(0, 1, n_rings)
    r = L.pchip([0, 0.06, 0.2, 0.5, 0.8, 0.95, 1.0], [0.024, 0.021, 0.0165, 0.0120, 0.0082, 0.0045, 0.0008], t)
    sec = {"hw": r, "f": r, "b": r, "e": np.full(n_rings, 2.0), "cx": np.zeros(n_rings), "cy": np.zeros(n_rings)}
    v, f = L.loft(pts, X, Y, sec, ring_n=ring_n)
    obj = new_mesh_object("Tail", v, f, col, material=mat)
    _add_uv(obj, n_rings, ring_n, "TailUV")
    mod = obj.modifiers.new("Subsurf", "SUBSURF")
    mod.levels = 1
    mod.render_levels = 2
    return obj
