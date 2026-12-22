"""The target picture of a gun in hand: what the player sees in the tomb, first clean, then with the screen's own figures over it.

  gun_in_hand.py [out.jpg] [width] [samples]     also writes <out>_screen.jpg, the same with health, ammo, gun and items drawn on

As in the game, the gun and the arms are drawn on their own, through a narrower lens than the room, and laid over it; they stand in
the same light.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bodies
import guns
import kit
import monsters
import tomb

RGB = (92, 214, 236)
FLOOR = (118, 236, 84)                                            # the gun lying ahead
EYE, TO = (-0.55, 1.35, 1.65), (0.10, 9.0, 1.72)


def in_hand(eye, to, sway=(0.0, 0.0)):
    """The shotgun and both arms before the camera; gives back what was made."""
    before = set(kit.bpy.data.objects)
    f = kit.unit(np.asarray(to, float) - eye)
    left = kit.unit(np.cross((0, 0, 1), f))
    up = np.cross(f, left)
    # the gun's own axes in the world: forward leans in toward the middle of the screen
    fwd = kit.unit(f + 0.105 * left + 0.022 * up)
    side = kit.unit(np.cross(up, fwd) + 0.06 * up)
    R = np.stack([fwd, side, np.cross(fwd, side)], 1)
    at = np.asarray(eye, float) + f * 0.335 - left * 0.150 - up * 0.158
    p = guns.shotgun()
    gun = p.make("gun", guns.materials(RGB))
    tree = bodies.solid(p)
    b = bodies.Body("masculine", ("Body", "Cloth_Shirt_04_Flannel"))
    grip = kit.unit([0.38, 0, 0.92])
    bodies.hold(b, "Right", tree, (-0.092, 0, -0.030), grip, (-0.25, -1, 0.0), (-0.42, -0.16, -0.30), tilt=0.35, gap=0.030, trigger=(0.45, 0.9, 0.5))
    for part in b.parts:
        b.make(part, "right " + part, keep=lambda V: V[:, 0] < -0.22, subdivide=1)
    bodies.hold(b, "Left", tree, (0.335, 0, 0.012), (1, 0, 0), (0.1, 0.35, -1), (-0.10, 0.24, -0.26), tilt=-0.35, gap=0.036)
    for part in b.parts:
        b.make(part, "left " + part, keep=lambda V: V[:, 0] > 0.22, subdivide=1)
    new = [o for o in kit.bpy.data.objects if o not in before]
    M = kit.Matrix(np.block([[R, at[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]).tolist())
    for o in new:
        o.matrix_world = M @ o.matrix_world
    c = guns.linear(RGB)                                             # the light its own tubes throw on hands and sleeves
    for y in (0.050, -0.050):
        kit.lamp(tuple(R @ np.array([0.085, y, 0.052]) + at), c, 0.10, 0.02)
    return new


def loot(at, rgb, turn=0.6):
    """A gun someone left: it floats, turns, and lights the stones under it in its own colour."""
    p = guns.shotgun(7)
    ob = p.make("loot", guns.materials(rgb, "loot"), at, (0.16, -0.22, turn))
    c = guns.linear(rgb)
    kit.lamp((at[0], at[1] - 0.1, at[2] - 0.12), c, 15, 0.12)
    # a thin beam and a ring on the floor, to be found by
    return ob, (tuple(at), c, 15.0)


def spot(at, size):
    """Where a place of the room is on the picture, in 1080ths of its height."""
    f = kit.unit(np.asarray(TO, float) - EYE)
    left = kit.unit(np.cross((0, 0, 1), f))
    up, d = np.cross(f, left), np.asarray(at, float) - EYE
    k = 540 / (math.tan(math.radians(40)) * size[1] / size[0])
    return 540 * size[0] / size[1] - (d @ left) / (d @ f) * k, 540 - (d @ up) / (d @ f) * k


def main():
    a = sys.argv[1:]
    out = a[0] if a else os.path.join(kit.HERE, "pictures", "gun_in_hand.jpg")
    width, samples = int(a[1]) if len(a) > 1 else 1920, int(a[2]) if len(a) > 2 else 160
    size = (width, width * 9 // 16)
    lamps = tomb.stage(os.path.dirname(os.path.abspath(out)), EYE[:2])
    beam = tomb.moon()
    tomb.way_out(tomb.BAY * tomb.BAYS, os.environ.get("LOOTER_BEYOND"))
    kit.sky((0.05, 0.075, 0.12), 0.35)
    m = monsters.Mummy()
    monsters.shamble(m, 0.9)
    m.make(monsters.materials(), at=(-0.75, 6.35, 0.0), heading=-0.03, name="mummy")
    _, glow = loot((1.55, 5.25, 0.86), FLOOR)
    lamps.append(glow)
    kit.lamp((-1.4, 4.9, 2.3), tomb.FIRE, 22, 0.10)
    cam = kit.camera(EYE, TO, 80)
    room, depth = kit.render(out, *size, samples)
    foggy = kit.mist(room, depth, cam, 0.006, 0.045, 0.6, (0.012, 0.022, 0.034), lamps, [beam], 0.018)
    # now the gun: the room stays to light it and be mirrored in it, but is not drawn
    for o in kit.bpy.data.objects:
        if o.type == "MESH":
            o.visible_camera = False
    in_hand(EYE, TO)
    kit.lamp((-1.15, 1.15, 2.35), (1.0, 0.60, 0.30), 11, 0.10)
    kit.lamp((0.35, 2.3, 2.5), tomb.MOON, 26, 0.12)
    kit.camera(EYE, TO, 58)
    kit.bpy.context.scene.render.film_transparent = True
    hand, alpha = kit.render(out.replace(".jpg", "_hand.jpg"), *size, samples, layer=True)
    np.savez(os.path.splitext(out)[0] + ".npz", room=foggy.astype(np.float16), hand=hand.astype(np.float16), alpha=alpha.astype(np.float16))
    whole = foggy * (1 - alpha[..., None]) + hand
    img = kit.finish(whole, out, 1.45, saturation=1.03)
    import screen
    screen.whole(img, RGB, FLOOR, spot((1.55, 5.25, 0.86), size)).save(out.replace(".jpg", "_screen.jpg"), quality=93)


if __name__ == "__main__":
    main()
