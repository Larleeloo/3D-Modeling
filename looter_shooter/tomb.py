"""The target picture of a tomb: what a room of the looter-shooter should look like once the new graphics are in.

  tomb.py [out.jpg] [width] [samples]     (needs surfaces.py's pictures; LOOTER_TEXTURES says where they are)

A vaulted crypt six bays long: burial niches down both sides, moonlight through a hole in the vault onto a sarcophagus,
candles and braziers, wet flagstones, a gun hovering where something fell, a mummy on its way, and the way out at the far end.
Everything in it is something the game's own engine can draw after phase 2: baked soft light, a few lamps with shadows,
fog lit by the lamps, bloom. ``crypt()`` builds the room alone, for the picture of the gun in hand.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graves as g
import guns
import kit
import monsters
from kit import Piece

NAVE, AISLE, BAY, BAYS, TOP = 2.75, 5.35, 4.0, 6, 2.62       # half the middle aisle, half the room, bays, height of the capitals
HOLE = (1.45, 9.45, 1.5)
FIRE, CANDLE, MOON = (1.0, 0.42, 0.12), (1.0, 0.50, 0.18), (0.42, 0.62, 1.0)
GUN = (176, 92, 255)


def materials():
    s = kit.surface
    return {
        "stone": s("stone", "stone", low=0.7, moss=0.25, grime=0.6),
        "carved": s("carved stone", "granite", low=0.35, grime=0.75, wear=0.6, vary=0.10, dust=0.3, tint=(1.05, 1.0, 0.93)),
        "vault": s("vault", "blocks", uv=True, vary=0.0, wear=0, grime=0.45, tint=(0.80, 0.80, 0.82), scale=1.0),
        "floor": s("floor", "flags", vary=0.0, wear=0, grime=0.7, wet=0.62, tint=(0.80, 0.80, 0.82), bump=1.0),
        "rubble": s("rubble", "stone", vary=0.3, dust=0.55, grime=0.7),
        "iron": s("iron", "iron", vary=0.1, wear=0.3, grime=0.3),
        "wood": s("wood", "wood", uv=True, vary=0.3, grime=0.7, wear=0.5, dust=0.25),
        "bone": s("bone", "bone", vary=0.18, grime=0.8, wear=0, scale=2.0),
        "linen": s("linen", "linen", vary=0.15, grime=0.8, wear=0, tint=(0.86, 0.80, 0.70), scale=1.6),
        "bark": s("root", "bark", uv=True, vary=0.2, grime=0.6, wear=0, tint=(0.8, 0.75, 0.7)),
        "soil": s("soil", "soil", vary=0.0, wear=0, grime=0.5),
        "clay": s("clay", "granite", vary=0.25, wear=0.3, grime=0.7, dust=0.4, tint=(1.35, 0.85, 0.58)),
        "wax": kit.plain("wax", (0.72, 0.60, 0.42), 0.42, sub=0.0, glow=0.10, glow_colour=(1.0, 0.45, 0.15)),
        "coal": kit.glow("coal", (1.0, 0.22, 0.03), 5.0),
    }


def crypt(m, out="/tmp", seed=11, eye=(-0.55, -1.85)):
    """The room: returns the lamps in it (place, colour, watts) for the fog. eye: where flames turn to face."""
    lamps, flames, fires = [], [], []
    st, L = Piece(seed), BAY * BAYS
    # columns, the arches between them, the ribbed vault
    ys = [i * BAY for i in range(BAYS + 1)]
    for y in ys:
        for s in (-1, 1):
            if 0 <= y < L:
                g.column(st, (s * NAVE, y, 0), TOP, 0.27)
    for s in (-1, 1):
        for a, b in zip(ys[:-1], ys[1:]):
            g.across(st, (s * NAVE, a), (s * NAVE, b), TOP, 1.9, 0, 9)
        for y in ys[:-1]:
            g.across(st, (s * NAVE, y), (s * AISLE, y), TOP, 1.35, 0, 7)
            g.shaft(st, (s * (AISLE - 0.06), y, 0), TOP, 0.14)
    for y in ys[:-1]:
        g.across(st, (-NAVE, y), (NAVE, y), TOP, 2.95, 0, 13)
    v = Piece(seed + 1)
    for a, b in zip(ys[:-1], ys[1:]):
        inside = a <= HOLE[1] < b
        g.bay(v, -NAVE, NAVE, a, b, TOP, 2.95, 0, 1, 9 if not inside else 22, HOLE if inside else None)
        for s in (-1, 1):
            x0, x1 = sorted((s * NAVE, s * AISLE))
            g.bay(v, x0, x1, a, b, TOP, 1.45, 0, 1, 6)
            g.spandrel(v, (s * NAVE, a), (s * NAVE, b), TOP, 1.9, 2.95)
    v.make("vault", [m["vault"], m["stone"]])
    st.make("columns", [m["stone"]])
    # the side walls with the dead in them
    w, dead, bn, wd, clay = Piece(seed + 2), Piece(seed + 3), Piece(seed + 4), Piece(seed + 5), Piece(seed + 6)
    places = []
    for s in (-1, 1):
        for i in range(BAYS):
            places += g.niches(w, s * AISLE, i * BAY, (i + 1) * BAY, -s, TOP + 1.6)
    rng = np.random.default_rng(seed + 9)
    for k, (x, y, z, top) in enumerate(places):
        s = 1 if x > 0 else -1
        x -= 0.12 * s
        kind = rng.choice(["linen", "skulls", "coffin", "urns", "bones"], p=[0.34, 0.26, 0.16, 0.12, 0.12])
        if abs(y - 2) < 1.4 and s > 0:
            kind = "skulls" if z < 1 else "linen"
        if kind == "linen":
            g.shrouded(dead, (x, y, z), (rng.normal(0, 0.04), 0, math.pi / 2 * (1 if rng.random() < 0.5 else -1) + rng.normal(0, 0.04)), rng.uniform(0.94, 1.02), seed=int(k % 3))
        elif kind == "skulls":
            for row in range(3 if z < 1 else 2):
                n = 8 - row
                for j in range(n):
                    if rng.random() < 0.10 + 0.12 * row:
                        continue
                    g.skull(bn, (x - s * (0.22 - 0.03 * row) + rng.normal(0, 0.015), y + (j - (n - 1) / 2) * 0.185 + rng.normal(0, 0.012), z + 0.085 + 0.155 * row),
                            (rng.normal(0, 0.12), rng.normal(0, 0.12), -s * math.pi / 2 + rng.normal(0, 0.28)), rng.uniform(0.92, 1.05), faces=700, jaw=False, fine=0.55)
        elif kind == "coffin":
            g.coffin(wd, (x + 0.05 * s, y, z), (0, 0, rng.normal(0, 0.05) + (math.pi if rng.random() < 0.5 else 0)), 0.93, broken=rng.random() < 0.4)
        elif kind == "urns":
            for j in range(4):
                g.urn(clay, (x - s * rng.uniform(0, 0.25), y - 0.66 + j * 0.44 + rng.normal(0, 0.04), z), rng.uniform(0.8, 1.15))
        else:
            g.bones(bn, (x - s * 0.1, y, z), 0.7, 16)
            g.skull(bn, (x - s * 0.15, y + rng.uniform(-0.5, 0.5), z + 0.09), (0.15, 0.2, -s * math.pi / 2 + rng.normal(0, 0.5)))
        if rng.random() < 0.34 or abs(y - 6) < 2 and rng.random() < 0.5:
            c = []
            g.candles(clay, (x - s * 0.42, y + rng.choice([-0.75, 0.75]), z + 0.02), 3, 0.06, 1, c, (0.04, 0.12))
            flames += c
            if y < 18:
                lamps.append((tuple(np.mean([q[0] for q in c], 0) + [-s * 0.10, 0, 0.12]), CANDLE, 5.0))
    # the end wall and the way out
    arch = kit.half_arch(2.4, 2.28, 20)
    gap = [(z0, 1.24 + 0.12 - np.interp(z0 - 2.1, arch[:, 1], arch[:, 0]) if z0 > 2.1 else 1.3) for z0 in np.arange(0, 4.3, 0.4214)]
    kit.wall(w, AISLE * 2, 5.9, (-AISLE, L, 0), None, 0.42, 0.4, [(AISLE - h, AISLE + h, z0 - 0.01, z0 + 0.42) for z0, h in gap])
    g.doorway(w, L, 2.4, 2.1)
    kit.wall(w, AISLE * 2, 5.9, (AISLE, -4.2, 0), (0, 0, math.pi), 0.42, 0.4)
    w.make("walls", [m["stone"]])
    # the sarcophagus on its steps, under the hole
    sa = Piece(seed + 7)
    top = g.steps(sa, (0.95, 10.1, 0), (3.6, 2.4), 3, 0.34, 0.15)
    g.sarcophagus(sa, (0.95, 10.1, top), math.pi / 2, lid=(0.30, 0.16, 0.20))
    sa.make("sarcophagus", [m["carved"]])
    g.shrouded(dead, (0.95, 10.1, top + 0.42), (0, 0, 0), 1.0, seed=1)
    # fallen vault, roots, bones
    r = Piece(seed + 8)
    g.rubble(r, (2.0, 7.75, 0), 1.2, 60, (0.05, 0.50), heap=0.28)
    g.rubble(r, (-1.0, 11.9, 0), 0.9, 26, (0.05, 0.36), heap=0.2)
    g.rubble(r, (1.2, 9.2, top - 0.02), 0.8, 10, (0.04, 0.12), heap=0.0)
    g.rubble(r, (-4.3, 6.4, 0), 0.9, 22, (0.04, 0.3), heap=0.12)
    g.rubble(r, (4.4, 14.6, 0), 1.0, 24, (0.04, 0.34), heap=0.15)
    for i in range(70):
        g.rubble(r, (rng.uniform(-5, 5), rng.uniform(-1, 20), 0), 0.25, 2, (0.02, 0.09), heap=0)
    r.make("rubble", [m["rubble"]])
    ro = Piece(seed + 10)
    for a in np.linspace(0, 2 * np.pi, 12)[:-1]:
        c = np.array([HOLE[0] + math.cos(a) * HOLE[2] * 1.0, HOLE[1] + math.sin(a) * HOLE[2] * 1.0, TOP + 2.75 - 0.35 * abs(math.cos(a))])
        g.root(ro, c, (-math.cos(a) * 0.5, -math.sin(a) * 0.5, -1.0), rng.uniform(0.7, 2.3), rng.uniform(0.018, 0.045), 0, 1.0, 0.55, 2)
    for y0, s in ((5.0, -1), (9.0, 1), (13.4, -1)):
        g.root(ro, (s * (AISLE - 0.03), y0, TOP + 1.2), (0, 0.3, -1), 3.6, 0.045, 0, 0.9, 0.75, 3, lambda q, s=s: np.array([s * (AISLE - 0.02), q[1], max(q[2], 0.02)]))
    ro.make("roots", [m["bark"]])
    # what lies about: coffins, urns, skulls
    g.coffin(wd, (4.35, 5.9, 0.0), (0, 0, 0.25), 1.0, broken=True)
    g.coffin(wd, (-4.72, 9.9, 0.86), (1.28, 0, math.pi / 2 + 0.05), 1.0, lid=False)
    g.coffin(wd, (-3.9, 12.0, 0.0), (0, 0, -0.5), 1.0)
    for x, y, s in ((-3.35, 2.6, 1.25), (-3.75, 2.95, 1.0), (3.5, 8.4, 1.3), (3.9, 8.75, 0.95), (-3.3, 14.7, 1.2)):
        g.urn(clay, (x, y, 0), s)
    g.urn(clay, (-3.25, 3.35, 0.17), 1.1, turn=(1.5, 0.2, 0.7))
    g.bones(bn, (-1.7, 5.9, 0), 0.8, 12)
    g.skull(bn, (-1.55, 5.55, 0.088), (0.1, 0.12, 0.5))
    g.skull(bn, (0.35, 8.72, top - 0.212), (0.0, 0.1, 0.4))
    g.bones(bn, (3.3, 4.2, 0), 0.7, 12)
    g.skull(bn, (3.1, 3.9, 0.088), (0.05, -0.2, -0.7))
    # light: candles at the columns and on the steps, two braziers, a hoop of candles
    wax = Piece(seed + 12)
    spots = [((-NAVE + 0.45, 2.75, 0.0), 9, 0.21, 13), ((NAVE - 0.62, 4.35, 0.0), 8, 0.2, 13), ((-0.35, 8.82, top - 0.15), 7, 0.17, 26), ((2.3, 8.82, top - 0.15), 6, 0.15, 24),
             ((-NAVE + 0.1, 12.75, 0.0), 8, 0.2, 13), ((NAVE - 0.1, 16.8, 0.0), 8, 0.2, 14), ((-4.7, 3.7, 0.0), 6, 0.16, 9)]
    for c, n, sp, watts in spots:
        f = []
        g.candles(wax, c, n, sp, 0, f)
        flames += f
        q = np.mean([a for a, _ in f], 0)
        lamps.append(((q[0], q[1], q[2] + 0.16), CANDLE, float(watts)))
    ir = Piece(seed + 13)
    for c in ((-1.75, L - 1.5, 0), (1.75, L - 1.5, 0)):
        f = []
        g.brazier(ir, c, 0, 1, f)
        fires += f
        lamps.append(((c[0], c[1], 1.42), FIRE, 95.0))
    for x, y in ((-1, 4.0), (1, 4.0), (-1, 12.0), (1, 12.0), (1, 20.0)):
        f = []
        g.torch(ir, (x * (AISLE - 0.22), y, 1.86), (-x, 0), 0, 3, f)
        fires += f
        lamps.append((tuple(f[0][0] + [-x * 0.05, 0, 0.16]), FIRE, 26.0))
    hung = []
    g.ring_of_candles(ir, (-0.15, 15.2, 3.45), TOP + 2.9, 0.72, 10, 0, 2, hung)
    flames += hung
    lamps.append(((-0.15, 15.2, 3.62), CANDLE, 42.0))
    ir.make("iron", [m["iron"], m["coal"], m["wax"], m["wood"]])
    wax.make("candles", [m["wax"]])
    dead.make("dead", [m["linen"]])
    bn.make("bones", [m["bone"]])
    wd.make("coffins", [m["wood"], m["iron"]])
    clay.make("urns", [m["clay"], m["wax"]])
    f = Piece(1)
    f.add([(-6, -5, 0), (6, -5, 0), (6, L + 6, 0), (-6, L + 6, 0)], [(0, 1, 2, 3)], 0, seed=0.0)
    f.make("floor", [m["floor"]])
    # flames, webs
    pics = [kit.flame_picture(os.path.join(out, f"flame{i}.png"), i * 5) for i in range(3)]
    webs = [kit.web_picture(os.path.join(out, f"web{i}.png"), i + 2) for i in range(2)]
    face = lambda c: (0, 0, math.atan2(eye[0] - c[0], c[1] - eye[1]))
    for i, (c, h) in enumerate(flames):
        kit.card("flame", pics[i % 3], (h * 0.42, h * 1.25), c - np.array([0, 0, h * 0.05]), face(c), 14.0)
    for i, (c, h) in enumerate(fires):
        for j in range(5):
            k = h / 0.72
            kit.card("fire", pics[(i + j) % 3], (0.34 * k, h * (0.75 + 0.25 * (j % 3))), c + np.array([(j - 2) * 0.09, 0.03 * (j % 2), -0.02]) * k, face(c), 9.0)
    for x, y, z, t, s in ((-NAVE + 0.35, 4.0, TOP + 0.42, 0.0, 0.95), (NAVE - 0.35, 0.4, TOP + 0.5, math.pi, 1.2), (-AISLE + 0.05, 3.9, TOP + 1.0, 0.3, 1.1), (NAVE - 0.35, 8.0, TOP + 0.42, math.pi, 0.9)):
        kit.card("web", webs[i % 2], (s, s), (x + (s / 2 if t < 1 else -s / 2), y, z - s), (0, 0, t))
        i += 1
    for at, c, watts in lamps:
        kit.lamp(at, c, watts, 0.05 if watts < 50 else 0.13)
    kit.remember("flames", [([float(v) for v in c], float(h), kind) for kind, some in (("candle", flames), ("fire", fires)) for c, h in some])
    return lamps


def stage(work, eye=(-0.55, -1.85)):
    """The crypt with nobody in it, built once a folder and opened again after that: gives back its lamps."""
    import json
    f = os.path.join(work, "crypt_%s.blend" % "_".join(f"{v:.2f}" for v in eye))
    if os.path.exists(f):
        kit.bpy.ops.wm.open_mainfile(filepath=f)
        return [(tuple(a), tuple(c), w) for a, c, w in json.loads(kit.bpy.context.scene["lamps"])]
    kit.fresh()
    lamps = crypt(materials(), work, eye=eye)
    kit.bpy.context.scene["lamps"] = json.dumps([([float(v) for v in a], list(c), float(w)) for a, c, w in lamps])
    kit.bpy.ops.wm.save_as_mainfile(filepath=f)
    return lamps


def moon(watts=42000.0):
    """Moonlight down through the hole: a lamp far above, and the shaft it makes in the fog."""
    a, b = np.array([HOLE[0] + 2.1, HOLE[1] - 3.0, 17.5]), np.array([0.62, 10.55, 0.4])
    kit.lamp(tuple(a), MOON, watts, 0.35, "SPOT", to=tuple(b), cone=math.radians(26))
    d = (b - a) / np.linalg.norm(b - a)
    top = a + d * ((a[2] - (TOP + 2.75)) / -d[2])
    return (tuple(top), tuple(b + d * 0.6), 1.05, 1.55, MOON, 14.0)


def way_out(L, picture=None):
    """What shows through the far door: the next room, a graveyard under the moon."""
    if picture and os.path.exists(picture):
        me = kit.bpy.data.meshes.new("beyond")
        w, h, y = 8.4, 8.4 * 9 / 16, L + 3.2
        me.from_pydata([(-w / 2, y, -0.55), (w / 2, y, -0.55), (w / 2, y, h - 0.55), (-w / 2, y, h - 0.55)], [], [(0, 1, 2, 3)])
        me.uv_layers.new().data.foreach_set("uv", [0, 0, 1, 0, 1, 1, 0, 1])
        ob = kit.bpy.data.objects.new("beyond", me)
        kit.bpy.context.scene.collection.objects.link(ob)
        mat = kit.bpy.data.materials.new("beyond")
        mat.use_nodes = True
        t = mat.node_tree
        t.nodes.clear()
        n = kit.Nodes(t)
        img = n("ShaderNodeTexImage")
        img.image = kit.image(picture)
        t.links.new(n("ShaderNodeEmission", _Color=img.outputs[0], _Strength=1.6).outputs[0], n("ShaderNodeOutputMaterial").inputs[0])
        me.materials.append(mat)
    kit.lamp((0, L + 1.6, 2.4), (0.35, 0.75, 1.0), 240, 1.6, "AREA", to=(0, L - 6, 0.6))


def main():
    out, width, samples = kit.asked("tomb")
    lamps = stage(os.path.dirname(out))
    beam = moon()
    way_out(BAY * BAYS, os.environ.get("LOOTER_BEYOND"))
    kit.sky((0.05, 0.075, 0.12), 0.35)
    _, glow = guns.loot((0.57, 2.26, 1.05), GUN, math.pi - 0.35)
    lamps.append(glow)
    m = monsters.Mummy()
    monsters.shamble(m, 0.9)
    m.make(monsters.materials(), at=(-1.70, 8.20, 0.0), heading=0.12)
    kit.log("triangles", sum(kit.triangles(o) for o in kit.bpy.data.objects if o.type == "MESH"))
    cam = kit.camera((-0.55, -1.85, 1.65), (0.42, 9.0, 1.98), 80)
    light, depth = kit.render(out, width, width * 9 // 16, samples)
    np.savez(os.path.splitext(out)[0] + ".npz", light=light.astype(np.float16), depth=depth)
    develop(light, depth, cam, lamps, beam, out)


def develop(light, depth, cam, lamps, beam, out):
    foggy = kit.mist(light, depth, cam, 0.006, 0.045, 0.6, (0.012, 0.022, 0.034), lamps, [beam], 0.018)
    kit.finish(foggy, out, 1.55, saturation=1.04)


if __name__ == "__main__":
    main()
