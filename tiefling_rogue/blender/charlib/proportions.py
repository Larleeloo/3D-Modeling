"""Global proportion tweaks applied to the finished character.

`lift_torso` raises everything from the crotch to the shoulders by `lift`
metres relative to the head: the legs get longer by `lift`, and the lift fades
out over the neck (NECK_Z0 .. NECK_Z1), so the neck gets shorter by the same
amount while the head stays where it is.

`stretch_legs` then lengthens the legs by `d` metres with a smooth vertical
warp (no creases), and scales the whole character uniformly so the crown
height is unchanged.

Both run after draping, so clothing, hair and the un-simulated cloth patterns
are warped identically and stay fitted. `unwarp_points` inverts both (used
when hand edits are captured, see edits.py).
"""
import numpy as np
from mathutils import Matrix, Vector

from .util import get_co, log, set_co, smoothstep

LEG_Z0, LEG_Z1 = 0.05, 0.82   # leg warp band: ankles .. crotch
NECK_Z0, NECK_Z1 = 1.40, 1.50   # the torso lift fades out over the neck (below the chin)


def lift_weight(z):
    return smoothstep(LEG_Z0, LEG_Z1, z) * (1.0 - smoothstep(NECK_Z0, NECK_Z1, z))


def lift_points(p, lift):
    p = np.array(p, dtype=np.float64)
    p[:, 2] = p[:, 2] + lift * lift_weight(p[:, 2])
    return p


def warp_points(p, d, height):
    p = np.array(p, dtype=np.float64)
    p[:, 2] = p[:, 2] + d * smoothstep(LEG_Z0, LEG_Z1, p[:, 2])
    return p * (height / (height + d))


def unwarp_points(p, d, height, lift=0.0):
    """Inverse of warp_points(lift_points(p, lift), d, height)."""
    p = np.array(p, dtype=np.float64) * ((height + d) / height)
    zt = p[:, 2].copy()
    z = zt.copy()
    for _ in range(40):
        z = zt - d * smoothstep(LEG_Z0, LEG_Z1, z)
    zt = z.copy()
    for _ in range(40):
        z = zt - lift * lift_weight(z)
    p[:, 2] = z
    return p


def _warp_objects(objects, fn, scale=1.0):
    """Apply a point warp to meshes, hair curves and transformed objects."""
    for o in objects:
        if o.type == "CURVES":  # strand hair
            cv = o.data
            pos = np.empty(len(cv.points) * 3, dtype=np.float32)
            cv.position_data.foreach_get("vector", pos)
            pos = fn(pos.reshape(-1, 3)).astype(np.float32)
            cv.position_data.foreach_set("vector", pos.ravel())
            cv.update_tag()
            continue
        if o.type != "MESH":
            continue
        mw = np.array(o.matrix_world)
        if np.allclose(mw, np.eye(4)):
            set_co(o.data, fn(get_co(o.data)))
            continue
        # objects with a transform (eyes, moved ears): move the object by where
        # its geometry goes (not its origin, which may be far from it) and scale
        # via the object, so object-space shading (the iris) is unaffected
        co = get_co(o.data)
        ref = mw[:3, :3] @ ((co.min(0) + co.max(0)) / 2) + mw[:3, 3] if len(co) else mw[:3, 3]
        new_ref = fn(ref[None, :])[0]
        o.matrix_world = (Matrix.Translation(Vector(new_ref)) @ Matrix.Scale(scale, 4)
                          @ Matrix.Translation(Vector(-ref)) @ o.matrix_world)


def lift_torso(objects, lift):
    if abs(lift) < 1e-6:
        return
    log(f"proportions: torso +{lift * 100:.1f} cm (head kept, neck shorter, legs longer)")
    _warp_objects(objects, lambda p: lift_points(p, lift))


def stretch_legs(objects, d, height):
    if abs(d) < 1e-6:
        return
    log(f"proportions: legs +{d * 100:.1f} cm (height kept at {height:.3f} m)")
    _warp_objects(objects, lambda p: warp_points(p, d, height), scale=height / (height + d))
