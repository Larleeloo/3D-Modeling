"""Global proportion tweaks applied to the finished character.

`stretch_legs` lengthens the legs by `d` metres with a smooth vertical warp
(no creases), then scales the whole character uniformly so the crown height is
unchanged. Because it runs after draping, clothing, hair and the un-simulated
cloth patterns are warped identically and stay fitted.
"""
import numpy as np
from mathutils import Matrix

from .util import get_co, log, set_co, smoothstep

LEG_Z0, LEG_Z1 = 0.05, 0.82   # warp band: ankles .. crotch


def warp_points(p, d, height):
    p = np.array(p, dtype=np.float64)
    p[:, 2] = p[:, 2] + d * smoothstep(LEG_Z0, LEG_Z1, p[:, 2])
    return p * (height / (height + d))


def stretch_legs(objects, d, height):
    if abs(d) < 1e-6:
        return
    log(f"proportions: legs +{d * 100:.1f} cm (height kept at {height:.3f} m)")
    for o in objects:
        if o.type == "CURVES":  # strand hair
            cv = o.data
            pos = np.empty(len(cv.points) * 3, dtype=np.float32)
            cv.position_data.foreach_get("vector", pos)
            pos = warp_points(pos.reshape(-1, 3), d, height).astype(np.float32)
            cv.position_data.foreach_set("vector", pos.ravel())
            cv.update_tag()
            continue
        if o.type != "MESH":
            continue
        mw = np.array(o.matrix_world)
        if np.allclose(mw, np.eye(4)):
            set_co(o.data, warp_points(get_co(o.data), d, height))
            continue
        # objects with a transform (eyes): move the origin, scale via the object so
        # object-space shading (the iris) is unaffected
        old = o.matrix_world.translation.copy()
        new_loc = warp_points(np.array(old)[None, :], d, height)[0]
        s = height / (height + d)
        o.matrix_world = (Matrix.Translation(new_loc) @ Matrix.Scale(s, 4)
                          @ Matrix.Translation(-old) @ o.matrix_world)
