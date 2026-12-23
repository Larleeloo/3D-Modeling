"""Takes the recorded movements the monsters use out of the whole archive, as motion/cmu.npz (which is all that moves.py reads).

  pick.py <cmu_2020.h5> <humanoid_CMU_V2020.xml>        needs h5py and mujoco

The movements are from the motion capture database of Carnegie Mellon University, which may be copied, changed and passed on by anybody:
the data used in this project was obtained from mocap.cs.cmu.edu; the database was created with funding from NSF EIA-0196217. The .h5
is DeepMind's fit of them to one body (dm_control, Apache 2.0): https://storage.googleapis.com/dm_control/cmu_2020_dfe3e9e0.h5

For every clip: how each of its bones is turned from the model's own zero pose ("rest": metres, y up, looking along +z, left at +x, arms
out), as two columns of the 3 x 3 turn, and where its hips are, 33 1/3 times a second; and which second of the clip it begins with.
"""
import os
import sys

import h5py
import mujoco
import numpy as np

STEP = 0.03
SCALE = 1.2                                                                     # the archive's body is that much larger than the model's file
#        clip        seconds from, to
CLIPS = {"105_05": (4.0, 7.6), "132_35": (0.0, 9.6), "091_24": (12.0, 15.8),    # stiff with its arms out; hunched; bent and limping
         "016_36": (0.0, 2.0), "078_32": (0.0, 1.6),                            # an easy run; a run bent low
         "139_13": (9.4, 10.9), "139_12": (2.3, 3.7),                           # faster ones
         "091_15": (19.0, 22.0), "105_50": (1.4, 3.6), "086_11": (29.6, 32.0),  # one arm over and down; both arms down; a throw
         "143_09": (2.0, 4.6)}                                                  # a jump backwards


def matrices(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def main(archive, model, path=None, clips=None):
    clips = clips or CLIPS
    with open(model) as f:
        m = mujoco.MjModel.from_xml_string(f.read())
    d = mujoco.MjData(m)
    d.qpos[:] = 0
    mujoco.mj_forward(m, d)
    names = [m.body(i).name for i in range(1, m.nbody)]
    P0, R0 = SCALE * (d.xpos[1:] - d.xpos[1 + names.index("root")]), matrices(d.xquat[1:].copy())
    assert P0[names.index("head"), 1] > 0.5 and P0[names.index("lhand"), 0] > 0.5   # the model has y up and its left at +x, as we have it
    C = np.array([[0, 1.0, 0], [0, 0, 1], [1, 0, 0]])                           # the recordings have z up
    out = {"names": np.array(names), "rest": P0}
    with h5py.File(archive, "r") as f:
        for k, (a, b) in clips.items():
            w = f["CMU_" + k]["walkers/walker_0"]
            get = lambda n: np.array(w[n]).T[int(a / STEP):int(b / STEP)]
            joints, root, hips = get("joints"), matrices(get("quaternion")), get("position")
            S = np.zeros((len(joints), len(names), 3, 3))
            for i, q in enumerate(joints):
                d.qpos[:] = q
                mujoco.mj_forward(m, d)
                S[i] = C @ root[i] @ matrices(d.xquat[1:].copy()) @ np.swapaxes(R0, 1, 2)
            out[k] = S.astype(np.float32)[..., :2]
            out[k + " hips"] = (hips @ C.T).astype(np.float32)
            out[k + " from"] = int(a / STEP) * STEP
            print(k, len(joints), "frames")
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmu.npz")
    np.savez_compressed(path, **out)
    print(path, os.path.getsize(path) // 1024, "KB")


if __name__ == "__main__":
    main(*sys.argv[1:])
