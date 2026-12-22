"""The target picture of a monster up close: a mummy reaching for you in the tomb.

  monster.py [out.jpg] [width] [samples]
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit
import monsters
import tomb


def main():
    a = sys.argv[1:]
    out = a[0] if a else os.path.join(kit.HERE, "pictures", "monster.jpg")
    width, samples = int(a[1]) if len(a) > 1 else 1920, int(a[2]) if len(a) > 2 else 160
    eye = (-0.40, 4.02, 1.33)
    lamps = tomb.stage(os.path.dirname(os.path.abspath(out)), eye[:2])
    beam = tomb.moon(26000.0)
    kit.sky((0.05, 0.075, 0.12), 0.30)
    m = monsters.Mummy()
    monsters.reach(m)
    m.make(monsters.materials(), at=(-0.20, 5.45, 0.0), heading=-0.06)
    # torchlight from the left, the moon behind, a breath of the player's own gun from below
    kit.lamp((-1.55, 3.75, 2.15), (1.0, 0.52, 0.22), 68, 0.07)
    kit.lamp((0.75, 6.75, 2.75), tomb.MOON, 60, 0.10)
    kit.lamp((-1.25, 6.5, 2.2), (1.0, 0.45, 0.14), 30, 0.10)
    kit.lamp((0.25, 4.1, 0.95), (0.20, 0.75, 0.85), 2.2, 0.05)
    cam = kit.camera(eye, (-0.20, 5.45, 1.475), 62)
    cam.data.dof.use_dof = True                                          # only this picture is a portrait: the far end goes soft
    cam.data.dof.focus_distance, cam.data.dof.aperture_fstop = 1.12, 7.0
    light, depth = kit.render(out, width, width * 9 // 16, samples)
    np.savez(os.path.splitext(out)[0] + ".npz", light=light.astype(np.float16), depth=depth)
    foggy = kit.mist(light, depth, cam, 0.006, 0.045, 0.6, (0.012, 0.022, 0.034), lamps, [beam], 0.018)
    kit.finish(foggy, out, 1.2, saturation=1.02)


if __name__ == "__main__":
    main()
