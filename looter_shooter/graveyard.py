"""The target picture of a graveyard: what an outdoor room of the looter-shooter should look like.

  graveyard.py [out.jpg] [width] [samples]

A muddy path between leaning gravestones, lanterns, an open grave, iron railings, a lit chapel under the moon, the dead coming
out of the ground fog, and beyond the wall the hills with the next rooms on them.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graves as g
import kit
import monsters
from kit import Piece, noise, pointed, rot, unit

MOON, FIRE = (0.46, 0.64, 1.0), (1.0, 0.46, 0.14)
TOWARD_MOON = unit([0.42, 1.0, 0.40])
GRAVE = (-2.75, 6.6, 0.62, 1.15)                                   # the open grave: middle, half width, half length
CHAPEL = (-4.2, 47.0)
LOOK = (-0.75, 20.0, 3.3)


def path_x(y):
    s = np.clip((np.asarray(y, float) - 18) / 24, 0, 1)
    s = s * s * (3 - 2 * s)
    return (1.15 * np.sin(0.17 * np.asarray(y, float) + 0.55) - 0.35) * (1 - s) + CHAPEL[0] * s


def ground(x, y):
    """Height of the ground, and how much of it is path."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    P = np.stack([x.ravel(), y.ravel(), 0 * x.ravel()], 1)
    n = lambda f, o, s: noise(P, f, o, s).reshape(x.shape)
    d = np.abs(x - path_x(y))
    path = 1 - np.clip((d - 0.75 - 0.25 * n(0.9, 2, 5)) / 0.9, 0, 1)
    path = path * path * (3 - 2 * path) * np.clip((CHAPEL[1] + 1 - y) / 3, 0, 1)
    h = 0.30 * n(0.07, 2, 1) + 0.09 * n(0.45, 3, 2) + 0.025 * n(2.2, 3, 3) + np.clip(d - 2, 0, 8) * 0.03
    h = h * (1 - 0.65 * path) - 0.20 * path
    h -= path * (0.055 * np.exp(-((d - 0.55) / 0.15) ** 2) - 0.03 * np.exp(-(d / 0.25) ** 2) - 0.030 * n(5.0, 3, 4))
    gx, gy, w, l = GRAVE
    into = np.minimum(np.clip((w - np.abs(x - gx)) / 0.07, 0, 1), np.clip((l - np.abs(y - gy)) / 0.07, 0, 1))
    heap = np.exp(-(((x - gx + 1.35) / 0.62) ** 2 + ((y - gy) / 1.05) ** 2) ** 1.4)
    h += heap * (0.62 + 0.10 * n(3.0, 3, 9)) - into * 1.45
    return h, np.maximum(path, np.maximum(heap, into))


def height(x, y):
    return float(ground(np.array([x]), np.array([y]))[0][0])


def land(m, across=420, ys=None, name="land"):
    """The ground, fine underfoot and coarser far off. ys: where its rows are."""
    u = np.linspace(-1, 1, across)
    xs = np.sign(u) * (9 * np.abs(u) + 62 * np.abs(u) ** 4)
    v = np.linspace(0, 1, 560)
    ys = -5 + 32 * v + 72 * v ** 3.4 if ys is None else ys
    X, Y = np.meshgrid(xs, ys)
    H, path = ground(X, Y)
    V = np.stack([X, Y, H], -1).reshape(-1, 3)
    n, k = len(ys), len(xs)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(k - 1), indexing="ij")
    a = (i * k + j).ravel()
    F = np.stack([a, a + 1, a + k + 1, a + k], 1)
    me = kit.bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], F.tolist())
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    me.attributes.new("path", "FLOAT", "POINT").data.foreach_set("value", path.ravel().astype(np.float32))
    me.materials.append(m)
    ob = kit.bpy.data.objects.new(name, me)
    kit.bpy.context.scene.collection.objects.link(ob)
    return ob


def ground_material():
    """Mud on the path, dead turf beside it, one running into the other by their own bumps."""
    mat = kit.bpy.data.materials.new("ground")
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    n = kit.Nodes(t)
    at = n("ShaderNodeTexCoord").outputs["Object"]

    def tex(key, kind, ext="jpg", data=True, scale=1.0):
        metres = float(open(os.path.join(kit.TEXTURES, key + ".txt")).read().split()[0])
        q = n("ShaderNodeTexImage", _0=n("ShaderNodeVectorMath", operation="SCALE", _0=at, _Scale=scale / metres))
        q.image = kit.image(os.path.join(kit.TEXTURES, f"{key}_{kind}.{ext}"), data)
        return q.outputs[0]
    where = n("ShaderNodeAttribute", attribute_name="path").outputs["Fac"]
    mh, sh = tex("mud", "height", "png"), tex("soil", "height", "png")
    k = n.range(n.math("ADD", where, n.math("MULTIPLY", n.math("SUBTRACT", sh, mh), -0.55)), 0.32, 0.62)
    cloud = n("ShaderNodeTexNoise", _Vector=at, _Scale=0.8, _Detail=5.0, _Roughness=0.6).outputs[0]
    turf = n.mix(n.range(cloud, 0.35, 0.65), n.mix(1.0, tex("soil", "albedo", data=False), (0.60, 0.66, 0.42), "MULTIPLY"), n.mix(1.0, tex("soil", "albedo", data=False), (0.95, 0.88, 0.62), "MULTIPLY"))
    mud = n.mix(1.0, tex("mud", "albedo", data=False), (0.72, 0.70, 0.68), "MULTIPLY")
    wet = n.math("MULTIPLY", n.range(cloud, 0.30, 0.62), k)
    col = n.mix(k, turf, n.mix(wet, mud, n.mix(1.0, mud, (0.5, 0.5, 0.5), "MULTIPLY")))
    r = n.mix(k, tex("soil", "rough"), n.mix(wet, tex("mud", "rough"), n.mix(1.0, tex("mud", "rough"), (0.36, 0.36, 0.36), "MULTIPLY")))
    b = n("ShaderNodeBump", _Strength=1.0, _Distance=0.075, _Height=n.mix(k, sh, mh))
    fine = n("ShaderNodeTexNoise", _Vector=at, _Scale=38.0, _Detail=4.0, _Roughness=0.65).outputs[0]
    b = n("ShaderNodeBump", _Strength=0.7, _Distance=0.012, _Height=fine, _Normal=b)
    s = n("ShaderNodeBsdfPrincipled", _Base_Color=col, _Roughness=r, _Normal=b)
    t.links.new(s.outputs[0], n("ShaderNodeOutputMaterial").inputs[0])
    return mat


def water():
    mat = kit.plain("water", (0.010, 0.012, 0.012), 0.035)
    t = mat.node_tree
    n = kit.Nodes(t)
    ripple = n("ShaderNodeTexNoise", _Vector=n("ShaderNodeTexCoord").outputs["Object"], _Scale=9.0, _Detail=2.0).outputs[0]
    t.links.new(n("ShaderNodeBump", _Strength=0.25, _Distance=0.004, _Height=ripple).outputs[0], t.nodes["Principled BSDF"].inputs["Normal"])
    return mat


def panes(path, seed=0, w=256, h=768, round_=False):
    """Stained glass lit from behind: leaded pieces in amber, red and blue."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    n = 110
    P = rng.random((n, 2)) * [w, h]
    y, x = np.mgrid[0:h, 0:w]
    q = np.stack([x.ravel(), y.ravel()], 1)
    d, i = cKDTree(P).query(q, 2)
    lead = np.clip((d[:, 1] - d[:, 0] - 2.5) / 2.5, 0, 1)
    pal = np.array([[1.0, 0.62, 0.20], [1.0, 0.74, 0.36], [0.95, 0.40, 0.12], [0.85, 0.16, 0.08], [0.30, 0.45, 0.85], [1.0, 0.82, 0.50]])
    c = pal[rng.choice(6, n, p=[0.30, 0.24, 0.16, 0.10, 0.08, 0.12])] * rng.uniform(0.6, 1.0, (n, 1))
    img = (c[i[:, 0]] * lead[:, None]).reshape(h, w, 3)
    img *= (0.75 + 0.25 * np.sin(x / w * 3.1))[..., None]
    return kit.save_picture(path, img)


def lit_glass(name, picture, strength=5.0):
    mat = kit.bpy.data.materials.new(name)
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    n = kit.Nodes(t)
    img = n("ShaderNodeTexImage", _0=n("ShaderNodeUVMap", uv_map="uv").outputs[0])
    img.image = kit.image(picture)
    t.links.new(n("ShaderNodeEmission", _Color=img.outputs[0], _Strength=strength).outputs[0], n("ShaderNodeOutputMaterial").inputs[0])
    return mat


STONE, SLATE, GLASS, WOOD, IRON, DARK = range(6)


def window(p, x, y, z, w, h, face=-1, side=False):
    """A lancet: glowing glass in a moulded frame, on a wall at y (or at x, when side) that looks to -y or -x, or the other way (``face`` 1)."""
    q = pointed(w, w * 0.95, 9)
    out = [(-w / 2, 0)] + [(a - w / 2, h - w * 0.95 + b) for a, b in q] + [(w / 2, 0)]
    turn = (0, 0, math.pi if face > 0 else 0) if not side else (0, 0, math.pi / 2 * face)
    R = rot(*turn)
    V = np.array([(a, -0.02, b) for a, b in out])
    uv = [((a + w / 2) / w, b / h) for a, b in out]
    p.add(V, [tuple(range(len(out)))], GLASS, (x, y, z), R, UV=[uv], N=np.tile([0, -1.0, 0], (len(V), 1)))
    path = np.array([(a, -0.06, b) for a, b in out + [out[0]]])
    sec = [(-0.09, 0.10), (-0.09, 0.0), (-0.04, -0.06), (0.04, -0.06), (0.09, 0.0), (0.09, 0.10)]
    VV, FF = kit.sweep(sec, path[:-1] @ R.T + [x, y, z], up=np.array([0, 1.0, 0]) @ R.T)
    p.add(VV, FF, STONE, N=kit._facet(VV, FF))
    p.block((w + 0.34, 0.30, 0.12), np.array([0, -0.06, -0.06]) @ R.T + [x, y, z], 0.02, R, STONE)
    for a in ((0.0,) if w > 0.6 else ()):                                                        # a bar down the middle, a ring at its head
        p.block((0.06, 0.07, h - w * 0.5), np.array([a, -0.05, (h - w * 0.5) / 2]) @ R.T + [x, y, z], 0.01, R, STONE)
    return p


def spire(p, at, r, h, n=8, mat=SLATE, turn=math.pi / 8):
    V, F = kit.lathe([(r, 0), (r * 0.94, h * 0.05), (r * 0.5, h * 0.5), (0.02, h)], n, turn)
    return p.add(V, F, mat, at, flat=True)


def chapel(p, at, z0=-0.4):
    x0, y0 = at
    W, E, R_, L = 4.7, 6.8, 13.4, 19.0                                                          # half width, eaves, ridge, length
    front = [(-W, 0), (W, 0), (W, E), (0.0, R_ + 0.5), (-W, E)]
    p.slab(front, 0.8, 0.04, (x0, y0 + 0.4, z0), mat=STONE)
    for s in (-1, 1):
        p.block((0.7, L, E), (x0 + s * (W - 0.35), y0 + L / 2 + 0.4, z0 + E / 2), 0.03, mat=STONE)
        # the roof, a slab each side
        a = math.atan2(R_ - E, W + 0.35)
        ln = math.hypot(R_ - E, W + 0.35)
        c = np.array([x0 + s * (W + 0.35) / 2, y0 + L / 2 + 0.7, z0 + (E + R_) / 2 + 0.05])
        p.block((ln, L, 0.16), c, 0.03, (0, s * a, 0), SLATE, 0)
        for k in range(6):                                                                      # buttresses and side windows
            y = y0 + 1.2 + k * 3.3
            p.block((1.1, 0.75, 4.6), (x0 + s * (W + 0.45), y, z0 + 2.3), 0.05, mat=STONE)
            p.block((0.7, 0.70, 1.4), (x0 + s * (W + 0.25), y, z0 + 5.2), 0.05, (0, 0, 0), STONE)
            if k < 5:
                window(p, x0 + s * W, y + 1.65, z0 + 1.7, 0.95, 3.6, s, True)
    # the front: doorway, rose window, two lancets, a stringcourse, pinnacles
    q = Piece(3)
    g.doorway(q, y0 + 0.02, 2.3, 2.2, x0, 4)
    p.V += [v + [0, 0, z0 + 0.35] for v in q.V]
    p.N += q.N
    p.rim += q.rim
    p.F += [tuple(i + p.count for i in f) for f in q.F]
    p.count += q.count
    p.seed += q.seed
    p.edge += q.edge
    p.mat += [STONE] * len(q.F)
    p.UV += q.UV
    arch = [(-1.15, 0)] + [(a - 1.15, 2.2 + b) for a, b in pointed(2.3, 2.18, 10)] + [(1.15, 0)]
    p.slab(arch, 0.10, 0.01, (x0, y0 + 0.02, z0 + 0.35), mat=WOOD)
    V = np.array([(x0 - 0.10, y0 - 0.035, z0 + 0.36), (x0 + 0.13, y0 - 0.035, z0 + 0.36), (x0 + 0.13, y0 - 0.035, z0 + 3.9), (x0 - 0.10, y0 - 0.035, z0 + 3.9)])
    p.add(V, [(0, 1, 2, 3)], GLASS, UV=[[(0.4, 0.2), (0.5, 0.2), (0.5, 0.6), (0.4, 0.6)]])           # the door stands ajar
    for k in range(3):
        p.block((3.2 + 0.5 * k, 0.45 * (3 - k) + 0.3, 0.13), (x0, y0 - 0.5 - 0.22 * k, z0 + 0.29 - 0.13 * k), 0.02, mat=STONE)
    r = 1.45
    c = np.array([x0, y0 - 0.02, z0 + 8.3])
    a = np.linspace(0, 2 * np.pi, 33)[:-1]
    p.add(np.stack([c[0] + np.cos(a) * r, 0 * a + c[1], c[2] + np.sin(a) * r], 1), [tuple(range(32))], GLASS, UV=[[(0.5 + 0.5 * math.cos(t), 0.5 + 0.17 * math.sin(t)) for t in a]], N=np.tile([0, -1.0, 0], (32, 1)))
    ring = lambda R, cx=0.0, cz=0.0, s=1.0, n=33: p.rib([(b * s, d * s) for b, d in ((-0.10, 0.10), (-0.10, 0.0), (-0.04, -0.07), (0.04, -0.07), (0.10, 0.0), (0.10, 0.10))],
                                                         [(c[0] + cx + math.cos(t) * R, c[1] - 0.05, c[2] + cz + math.sin(t) * R) for t in np.linspace(0, 2 * np.pi, n)], STONE, up=(0, 1, 0))
    ring(r + 0.12, s=1.7)
    ring(0.34, s=0.6, n=17)
    for k in range(8):
        t = k * math.pi / 4
        ring(0.30, math.cos(t + math.pi / 8) * 1.02, math.sin(t + math.pi / 8) * 1.02, 0.5, 13)
        p.block((r - 0.34, 0.10, 0.07), c + [math.cos(t) * (r + 0.34) / 2, -0.05, math.sin(t) * (r + 0.34) / 2], 0.01, (0, -t, 0), STONE)
    for s in (-1, 1):
        window(p, x0 + s * 2.95, y0, z0 + 1.9, 0.8, 3.2)
        p.block((0.9, 1.1, 7.6), (x0 + s * W, y0 + 0.1, z0 + 3.8), 0.05, mat=STONE)
        p.block((1.05, 1.25, 0.25), (x0 + s * W, y0 + 0.1, z0 + 7.7), 0.05, mat=STONE)
        spire(p, (x0 + s * W, y0 + 0.1, z0 + 7.8), 0.55, 2.4, 4, STONE, math.pi / 4)
    p.block((2 * W + 0.3, 0.22, 0.22), (x0, y0 - 0.04, z0 + 6.2), 0.04, mat=STONE)
    # the back: a great window of three lancets with a small round one over them
    yb = y0 + L + 0.5
    p.slab(front, 0.6, 0.04, (x0, yb - 0.3, z0), mat=STONE)
    for k, h in ((-1, 5.6), (0, 7.2), (1, 5.6)):
        window(p, x0 + k * 1.72, yb, z0 + 2.2, 1.24, h, 1)
    p.block((5.6, 0.36, 0.22), (x0, yb + 0.06, z0 + 1.95), 0.04, mat=STONE)
    c = np.array([x0, yb + 0.02, z0 + 10.9])
    p.add(np.stack([c[0] - np.cos(a) * 0.52, 0 * a + c[1], c[2] + np.sin(a) * 0.52], 1), [tuple(range(32))], GLASS, UV=[[(0.5 + 0.3 * math.cos(t), 0.5 + 0.1 * math.sin(t)) for t in a]], N=np.tile([0, 1.0, 0], (32, 1)))
    p.rib([(b * 1.2, d * 1.2) for b, d in ((-0.10, 0.10), (-0.10, 0.0), (-0.04, -0.07), (0.04, -0.07), (0.10, 0.0), (0.10, 0.10))], [(c[0] + math.cos(t) * 0.6, c[1] + 0.05, c[2] + math.sin(t) * 0.6) for t in np.linspace(0, 2 * np.pi, 25)], STONE, up=(0, -1, 0))
    for s in (-1, 1):
        p.block((0.9, 1.1, 7.6), (x0 + s * W, yb - 0.1, z0 + 3.8), 0.05, mat=STONE)
        p.block((1.05, 1.25, 0.25), (x0 + s * W, yb - 0.1, z0 + 7.7), 0.05, mat=STONE)
        spire(p, (x0 + s * W, yb - 0.1, z0 + 7.8), 0.55, 2.4, 4, STONE, math.pi / 4)
    q = Piece(5)
    g.cross(q, (0, 0, 0), 1.5, ring=True)
    for v, n in zip(q.V, q.N):
        p.V.append(v + [x0, y0 + 0.4, z0 + R_ + 0.35])
        p.N.append(n)
    p.rim += q.rim
    p.F += [tuple(i + p.count for i in f) for f in q.F]
    p.count += q.count
    p.seed += q.seed
    p.edge += q.edge
    p.mat += [STONE] * len(q.F)
    p.UV += q.UV
    # the tower on the left, its bell openings, its spire
    tx, ty, tw, th = x0 - W - 2.35, y0 + 2.2, 2.45, 16.5
    p.block((2 * tw, 2 * tw, th), (tx, ty, z0 + th / 2), 0.06, mat=STONE)
    for z in (5.4, 10.6, 15.9):
        p.block((2 * tw + 0.35, 2 * tw + 0.35, 0.28), (tx, ty, z0 + z), 0.05, mat=STONE)
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.block((0.85, 0.85, th - 3.5), (tx + sx * (tw + 0.05), ty + sy * (tw + 0.05), z0 + (th - 3.5) / 2), 0.05, mat=STONE)
            p.block((0.60, 0.60, 1.3), (tx + sx * tw, ty + sy * tw, z0 + th + 0.55), 0.04, mat=STONE)
            spire(p, (tx + sx * tw, ty + sy * tw, z0 + th + 1.15), 0.44, 1.9, 4, STONE, math.pi / 4)
    window(p, tx, ty - tw, z0 + 6.3, 0.75, 2.8)
    for s in (-1, 1):                                                                            # bell openings: dark
        q = pointed(1.1, 1.05, 8)
        o = [(-0.55, 0)] + [(a - 0.55, 2.4 + b) for a, b in q] + [(0.55, 0)]
        p.slab(o, 0.06, 0.005, (tx + s * 1.05, ty - tw - 0.01, z0 + 11.4), mat=DARK)
        p.rib([(-0.09, 0.10), (-0.09, 0.0), (0.0, -0.06), (0.09, 0.0), (0.09, 0.10)], [(tx + s * 1.05 + a, ty - tw - 0.05, z0 + 11.4 + b) for a, b in o], STONE, up=(0, 1, 0))
        for k in range(5):
            p.block((1.05, 0.10, 0.05), (tx + s * 1.05, ty - tw - 0.03, z0 + 11.8 + k * 0.45), 0.01, (0.5, 0, 0), WOOD)
    spire(p, (tx, ty, z0 + th), tw * 1.02, 11.5)
    p.block((0.07, 0.07, 1.6), (tx, ty, z0 + th + 12.1), 0.01, mat=IRON)
    p.block((0.8, 0.07, 0.07), (tx, ty, z0 + th + 12.4), 0.01, mat=IRON)
    return p


def mausoleum(p, at, turn=0.0):
    """A small house for the dead: steps, two columns, a gable, a barred door with light behind it."""
    R = rot(0, 0, turn)
    at = np.asarray(at, float)
    put = lambda s, c, b=0.03, mat=STONE, t=(0, 0, 0): p.block(s, np.asarray(c, float) @ R.T + at, b, R @ rot(*t), mat)
    for k in range(3):
        put((4.3 - 0.5 * k, 5.0 - 0.5 * k, 0.2), (0, 0, 0.1 + 0.2 * k))
    put((3.0, 3.0, 2.6), (0, 0.45, 1.9))
    for s in (-1, 1):
        q = Piece(3)
        g.column(q, (0, 0, 0), 2.55, 0.17)
        for v, n in zip(q.V, q.N):
            p.V.append((v + [s * 1.18, -1.55, 0.6]) @ R.T + at)
            p.N.append(n @ R.T)
        p.rim += q.rim
        p.F += [tuple(i + p.count for i in f) for f in q.F]
        p.count += q.count
        p.seed += q.seed
        p.edge += q.edge
        p.mat += [STONE] * len(q.F)
        p.UV += q.UV
    put((3.5, 4.1, 0.34), (0, -0.05, 3.32))
    o = [(-1.85, 0), (1.85, 0), (1.85, 0.12), (0, 1.25), (-1.85, 0.12)]
    V, F, N, E = kit.slab(o, 4.3, 0.04)
    p.add(V, F, STONE, np.array([0, -0.05, 3.49]) @ R.T + at, R, N=N, edge=E)
    put((1.1, 0.08, 2.0), (0, -1.06, 1.6), 0.01, DARK)
    p.add(np.array([(-0.5, -1.11, 0.65), (0.5, -1.11, 0.65), (0.5, -1.11, 2.5), (-0.5, -1.11, 2.5)]), [(0, 1, 2, 3)], GLASS, at, R, UV=[[(0.1, 0.1), (0.9, 0.1), (0.9, 0.5), (0.1, 0.5)]])
    for k in range(8):
        put((0.022, 0.022, 1.95), (-0.49 + 0.14 * k, -1.15, 1.6), 0.004, IRON)
    for z in (0.75, 1.6, 2.45):
        put((1.1, 0.03, 0.05), (0, -1.15, z), 0.005, IRON)
    return p


def lantern(p, at, flames, height=2.2, reach=(0.42, 0.0), iron=0, glass=1):
    """A lantern on an iron crook."""
    at, d = np.asarray(at, float), np.array([*reach, 0.0])
    top = at + [0, 0, height]
    p.tube([at - [0, 0, 0.3], at + [0, 0, height * 0.5], top - [0, 0, 0.25], top + d * 0.10 + [0, 0, 0.02], top + d * 0.45 + [0, 0, 0.12], top + d * 0.85 + [0, 0, 0.04], top + d * 1.0 + [0, 0, -0.10]], [0.022, 0.020, 0.018, 0.016, 0.014, 0.012, 0.009], 8, iron)
    p.turned([(0.09, 0), (0.09, 0.04), (0.05, 0.08), (0.03, 0.14)], at - [0, 0, 0.02], 10, iron)
    c = top + d + [0, 0, -0.44]
    g.chain(p, c + [0, 0, 0.36], c + [0, 0, 0.27], 0.03, 0.004, iron)
    return lamp_house(p, c, flames, iron, glass)


def lamp_house(p, c, flames, iron=0, glass=1):
    """The lamp itself: foot, four bars, a glass, a roof, a candle in it. Returns where its light is."""
    c = np.asarray(c, float)
    p.turned([(0.075, -0.02), (0.085, 0.0), (0.075, 0.014), (0.0, 0.014)], c, 8, iron)
    p.turned([(0.10, 0.185), (0.095, 0.20), (0.05, 0.235), (0.022, 0.255), (0.022, 0.275), (0.0, 0.28)], c, 8, iron)
    for k in range(4):
        a = k * math.pi / 2 + math.pi / 4
        p.tube([c + [math.cos(a) * 0.072, math.sin(a) * 0.072, 0.0], c + [math.cos(a) * 0.088, math.sin(a) * 0.088, 0.19]], 0.0045, 5, iron)
    p.turned([(0.062, 0.014), (0.078, 0.186)], c, 12, glass)
    p.turned([(0.018, 0.012), (0.018, 0.055), (0.0, 0.056)], c, 8, 2)
    flames.append((c + [0, 0, 0.05], 0.085))
    return c + [0, 0, 0.10]


def crow(p, at, heading=0.0, mat=0, size=1.0):
    def shape(P):
        d = kit.d_ball(P, (0, 0, 0.10), (0.052, 0.105, 0.058))
        d = kit.join(d, kit.d_ball(P, (0, -0.105, 0.158), (0.034, 0.040, 0.034)), 0.035)
        d = kit.join(d, kit.d_limb(P, (0, -0.135, 0.158), (0, -0.195, 0.145), 0.014, 0.003), 0.008)
        d = kit.join(d, kit.d_limb(P, (0, 0.08, 0.09), (0, 0.22, 0.055), 0.028, 0.018), 0.03)
        for s in (-1, 1):
            d = kit.join(d, kit.d_ball(P, (s * 0.042, 0.03, 0.105), (0.018, 0.115, 0.042)), 0.012)
            d = kit.join(d, kit.d_limb(P, (s * 0.018, 0.0, 0.06), (s * 0.02, -0.005, 0.0), 0.006, 0.005), 0.01)
        return d
    V, F = g.kept(("crow",), lambda: kit.carve(shape, (-0.09, -0.21, -0.01), (0.09, 0.26, 0.21), 0.008, 420))
    return p.add(V, F, mat, at, (0, 0, heading), size)


def hills(m, way=(-1.25, 1.25), n=(260, 60), name="hills"):
    """The land beyond the wall: ridges, and on them what the next rooms are. way: from where to where round the yard, 0 is ahead."""
    a, r = np.meshgrid(np.linspace(*way, n[0]), np.linspace(0, 1, n[1]) ** 1.8, indexing="ij")
    R = 95 + 1100 * r
    X, Y = np.sin(a) * R, np.cos(a) * R
    P = np.stack([X.ravel(), Y.ravel(), 0 * X.ravel()], 1)
    H = (noise(P, 0.0075, 4, 21) * 0.5 + 0.5).clip(0, 2).reshape(X.shape) * np.interp(R, [95, 160, 420, 1200], [0, 9, 52, 150]) + np.abs(noise(P, 0.03, 3, 8)).reshape(X.shape) * np.interp(R, [95, 300, 1200], [0, 5, 20])
    V = np.stack([X, Y, H - 0.5], -1).reshape(-1, 3)
    n, k = X.shape
    F = [(i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j) for i in range(n - 1) for j in range(k - 1)]
    p = Piece(1)
    p.add(V, F, 0, seed=0.5)
    p.make(name, [m])
    at = lambda x, y: float(np.interp(0, [0], [V[np.argmin((V[:, 0] - x) ** 2 + (V[:, 1] - y) ** 2), 2]]))
    return at


def outline(kind, w, h, rng):
    """The outline (across, up) of one building far off, ``w`` wide and ``h`` high: what is seen of it is only this."""
    if kind == "gable":                                                                          # a hall, end on, with a cross on it
        e = h * 0.58
        return [(-w, 0), (w, 0), (w, e), (w * 1.06, e), (w * 0.06, h), (w * 0.06, h * 1.06), (w * 0.16, h * 1.06), (w * 0.16, h * 1.085), (w * 0.05, h * 1.085), (w * 0.05, h * 1.14),
                (-w * 0.05, h * 1.14), (-w * 0.05, h * 1.085), (-w * 0.16, h * 1.085), (-w * 0.16, h * 1.06), (-w * 0.06, h * 1.06), (-w * 0.06, h), (-w * 1.06, e), (-w, e)]
    if kind == "hall":                                                                           # the same from its side: buttresses with pinnacles, a long roof
        return [(-w, 0), (w, 0), (w, h * 0.52), (w * 0.94, h), (-w * 0.94, h), (-w, h * 0.52)]
    if kind == "keep":                                                                           # battlements on a ledge
        n, t, a = 5, h * 0.045, w * 1.14
        out = [(-w, 0), (w, 0), (w, h * 0.90), (a, h * 0.93), (a, h)]
        step = 2 * a / (2 * n - 1)
        for i in range(2 * n - 1):
            x1 = a - step * i
            up = h + (t if i % 2 == 0 else 0)
            out += [(x1, up), (x1 - step, up)]
        return out + [(-a, h), (-a, h * 0.93), (-w, h * 0.90)]
    if kind == "spire":                                                                          # a tower, its four pinnacles, a needle with a cross
        a, b = h * 0.55, h * 0.64
        k = w * 0.055
        half = [(w, 0), (w, a), (w * 1.12, a * 1.01), (w * 1.12, a * 1.04), (w * 1.02, a * 1.05), (w * 0.94, b * 1.03), (w * 0.86, a * 1.05), (w * 0.66, a * 1.07), (k, h * 0.985), (k, h), (w * 0.17, h), (w * 0.17, h * 1.012), (k, h * 1.012), (k, h * 1.05)]
        return half + [(-x, y) for x, y in half[::-1]]
    if kind == "ruin":                                                                           # a tower that has come down on one side
        out, y = [(-w, 0), (w, 0)], h * rng.uniform(0.45, 0.62)
        xs = np.linspace(w, -w, 9)
        for i, x in enumerate(xs):
            out.append((x + rng.uniform(-0.05, 0.05) * w, y))
            y += h * rng.uniform(-0.02, 0.13)
            out.append((x - rng.uniform(0.0, 0.10) * w, min(y, h)))
        return out
    if kind == "arches":                                                                         # one wall of a fallen church, its windows open to the sky
        n = 3
        out, step = [(-w, 0)], 2 * w / n
        for i in range(n):
            x0 = -w + step * i
            o = step * 0.62
            out += [(x0 + (step - o) / 2, 0)] + [(x0 + (step - o) / 2 + a, h * 0.42 + b) for a, b in pointed(o, o * 0.95, 7)] + [(x0 + (step + o) / 2, 0)]
        out += [(w, 0)]
        for i, x in enumerate(np.linspace(w, -w, 11)):
            out.append((x, h * (0.98 if i % 3 else 0.86) * (1.0 - 0.30 * max(0.0, x / w) * rng.uniform(0.7, 1.2))))
        return out
    raise ValueError(kind)


def distant(p, x, y, z, k, kinds, rng, glass=1):
    """A group of buildings on a hill far off, side by side, with a few windows lit."""
    for kind, off, w, h, back in kinds:
        q = (x + off * k, y + back * k, z - 3 * k)
        p.slab(outline(kind, w * k, h * k, rng), 3.0 * k, 0.05, q, (0, 0, 0), 0)
        if kind == "hall":
            for i in range(6):
                xx = (-1 + 0.4 * i) * w * k
                p.slab([(-0.35 * k, 0), (0.35 * k, 0), (0.35 * k, h * k * 0.60), (0.0, h * k * 0.78), (-0.35 * k, h * k * 0.60)], 0.8 * k, 0.03, (q[0] + xx, q[1] - 1.9 * k, q[2]), None, 0)
        for i in range({"gable": 1, "hall": 3, "keep": 2, "spire": 2, "ruin": 0, "arches": 0}[kind]):
            if rng.random() < 0.75:
                ww, hh = 0.42 * k, 1.5 * k
                xx = {"gable": 0.0, "hall": (-0.6 + 0.6 * i) * w, "keep": rng.uniform(-0.5, 0.5) * w, "spire": 0.0}[kind] * k
                zz = {"gable": 0.30, "hall": 0.22, "keep": rng.uniform(0.35, 0.75), "spire": 0.24 + 0.22 * i}[kind] * h * k
                V = [(a * ww / 2, 0, b) for a, b in ((-1, 0), (1, 0), (1, hh * 0.7), (0, hh), (-1, hh * 0.7))]
                p.add(V, [(0, 1, 2, 3, 4)], glass, (q[0] + xx, q[1] - 1.56 * k, q[2] + zz), N=np.tile([0, -1.0, 0], (5, 1)))
    return p


def scatter(rng, n, tries=4000):
    """Places for graves: rough rows either side of the path, clear of the path and of the open grave."""
    out = []
    for row in range(34):
        y = 2.6 + row * 1.42
        for col in range(-13, 14):
            x = col * 1.55 + (0.5 if row % 2 else 0) + rng.normal(0, 0.16)
            yy = y + rng.normal(0, 0.18)
            d = abs(x - path_x(yy))
            if d < 1.95 or rng.random() < 0.28 or abs(x - GRAVE[0]) < 2.3 and abs(yy - GRAVE[1]) < 2.2 or yy > CHAPEL[1] - 5 and abs(x - CHAPEL[0]) < 10:
                continue
            if yy < 6.4 and -3.6 < x < -0.5 or yy < 6.6 and 0.4 < x < 3.6:                       # a clear view of the open grave and of what climbs out
                continue
            if abs(yy - 27.0) < 0.9 or abs(x - 9.3) < 3.2 and abs(yy - 18.5) < 4.0:
                continue
            out.append((x, yy))
    return out


def materials():
    s = kit.surface
    return {"stone": s("gravestone", "granite", moss=0.55, low=0.5, grime=0.7, wear=0.5, vary=0.25, tint=(0.95, 0.97, 0.98)), "iron": s("iron", "iron", vary=0.1, wear=0.3, grime=0.3),
            "blocks": s("chapel stone", "blocks", vary=0.10, wear=0.3, grime=0.5, moss=0.25, low=0.4, tint=(0.80, 0.82, 0.86)), "slate": s("slate", "slate", vary=0.05, wear=0.0, grime=0.3, tint=(0.75, 0.80, 0.9)),
            "wood": s("wood", "wood", uv=True, vary=0.25, grime=0.7, wear=0.5), "bark": s("bark", "bark", uv=True, vary=0.1, grime=0.6, wear=0, tint=(0.62, 0.62, 0.66), bump=1.5), "bone": s("bone", "bone", vary=0.15, grime=0.8, wear=0, scale=2.0),
            "ground": ground_material(), "water": water(), "dark": kit.plain("dark", (0.003, 0.003, 0.004), 0.9), "glass": kit.glass("lamp glass"), "wax": kit.plain("wax", (0.7, 0.55, 0.38), 0.45, glow=0.5, glow_colour=(1.0, 0.45, 0.15)),
            "red": kit.plain("red glass", (0.35, 0.01, 0.008), 0.15, glow=2.4, glow_colour=(1.0, 0.10, 0.03)), "grass": kit.plain("dead grass", (0.105, 0.092, 0.045), 0.85), "crow": kit.plain("crow", (0.006, 0.006, 0.009), 0.35),
            "earth": s("earth", "soil", vary=0.35, wear=0, grime=0.5, tint=(0.62, 0.55, 0.47), scale=1.6), "hill": kit.plain("hill", (0.012, 0.016, 0.020), 1.0), "pebble": s("pebble", "rock", vary=0.3, wear=0, grime=0.6)}


def yard(work, seed=17):
    m = materials()
    rng = np.random.default_rng(seed)
    h = height
    land(m["ground"])
    w = Piece(2)                                                                                 # puddles: flat water, the ground dips under it
    for y, r in ((3.4, 1.0), (5.6, 1.3), (8.6, 1.5), (12.2, 1.4), (16.0, 1.8), (20.5, 1.8), (30.0, 2.2)):
        x = float(path_x(y))
        a = np.linspace(0, 2 * np.pi, 25)[:-1]
        X, Y = x + np.cos(a) * 1.5, y + np.sin(a) * r * 1.4
        g_ = ground(*np.meshgrid(np.linspace(x - 0.9, x + 0.9, 30), np.linspace(y - r, y + r, 40)))[0]
        w.add(np.stack([X, Y, 0 * X + np.percentile(g_, 27)], 1), [tuple(range(24))], 0, seed=0)
    w.make("water", [m["water"]])
    st, ir, gr, votive, bo, wd, peb, pit = Piece(3), Piece(4), Piece(5), Piece(6), Piece(7), Piece(8), Piece(9), Piece(15)
    lamps, flames, tufts = [], [], []
    spots = scatter(rng, 200)
    for k, (x, y) in enumerate(spots):
        z = h(x, y)
        t = (rng.normal(0, 0.075), rng.normal(0, 0.06), rng.normal(0, 0.10))
        q = rng.random()
        size = (rng.uniform(0.50, 0.72), rng.uniform(0.12, 0.17), rng.uniform(0.72, 1.18))
        far = y > 24
        if q < 0.17:
            g.cross(st, (x, y, z), rng.uniform(1.15, 1.75), t, 0, ring=rng.random() < 0.7 and not far)
        elif q < 0.22:
            V, F = kit.lathe([(0.34, 0), (0.34, 0.25), (0.26, 0.27), (0.24, 0.5), (0.13, 1.9), (0.0, 2.15)], 4, math.pi / 4)
            st.add(V, F, 0, (x, y, z - 0.05), t, flat=True)
        elif q < 0.27 and not far:
            g.sarcophagus(st, (x, y, z - 0.05), t[2] + 0.1, (0.85, 1.9, 0.62), (0.05, 0.0, rng.normal(0, 0.05)))
        else:
            g.headstone(st, (x, y, z), rng.choice(["round", "pointed", "shoulder", "broken"], p=[0.38, 0.24, 0.28, 0.10]), size, t)
        if y < 20:
            for _ in range(5):
                a = rng.uniform(0, 6.28)
                tufts.append((x + math.cos(a) * 0.4, y + math.sin(a) * 0.22, z))
        if rng.random() < 0.13 and 3 < y < 30:                                                   # a red grave light
            c = np.array([x + rng.uniform(-0.2, 0.2), y - 0.32, h(x, y - 0.32)])
            votive.turned([(0.038, 0), (0.048, 0.02), (0.048, 0.10), (0.040, 0.125), (0.034, 0.125), (0.0, 0.10)], c, 10, 0)
            if y < 22:
                lamps.append((tuple(c + [0, -0.05, 0.17]), (1.0, 0.16, 0.05), 1.6))
    # lanterns by the path
    for x, y, d, watts in ((path_x(7.4) + 1.75, 7.4, -1, 58), (path_x(12.5) - 1.8, 12.5, 1, 34), (path_x(20.5) + 1.7, 20.5, -1, 36), (path_x(33) - 1.8, 33.0, 1, 40)):
        c = lantern(ir, (x, y, h(x, y)), flames, 2.15, (0.42 * d, -0.05), 0, 1)
        lamps.append((tuple(c), FIRE, float(watts)))
    # railings across the yard with a gate in them
    gx = float(path_x(27))
    for s in (-1, 1):
        x0 = gx + s * 1.9
        g.railing(ir, (x0, 27, h(x0, 27)), (x0 + s * 9, 27, h(x0 + s * 9, 27)), 1.45, 0, 0.17, 0.05)
        g.railing(ir, (x0 + s * 9, 27, h(x0 + s * 9, 27)), (x0 + s * 22, 27.4, h(x0 + s * 22, 27.4)), 1.45, 0, 0.17, 0.05)
        z = h(x0, 27)
        for zz, a, b in ((0.15, 0.86, 0.3), (1.25, 0.70, 2.0), (2.32, 0.88, 0.16), (2.44, 0.72, 0.10)):
            st.block((a, a, b), (gx + s * 1.62, 27, z + zz), 0.03)
        g.urn(st, (gx + s * 1.62, 27, z + 2.48), 1.35)
        p0 = np.array([gx + s * 1.25, 27, z])
        way = np.array([-s * 0.25, 1.0, 0]) if s < 0 else np.array([-s * 0.55, 0.85, 0])
        g.railing(ir, p0, p0 + unit(way) * 1.3, 1.75, 0, 0.13, 0.0, 0.0)
    # the open grave, its heap, a coffin half out, a spade
    X, Y, a, b = GRAVE
    for s_ in (-1, 1):
        for k in range(7):
            yy = Y - b + (k + 0.5) * 2 * b / 7
            pit.block((0.12, 2 * b / 7 + 0.03, 1.5), (X + s_ * (a - 0.035), yy, h(X + s_ * (a + 0.10), yy) - 0.775), 0.03, (0, 0, rng.normal(0, 0.05)))
        for k in range(4):
            xx = X - a + (k + 0.5) * 2 * a / 4
            pit.block((2 * a / 4 + 0.03, 0.12, 1.5), (xx, Y + s_ * (b - 0.035), h(xx, Y + s_ * (b + 0.10)) - 0.775), 0.03, (0, 0, rng.normal(0, 0.05)))
    for k in range(9):                                                                           # roots out of the far side
        xx = X + rng.uniform(-a, a) * 0.85
        q = np.array([xx, Y + b - 0.09, h(xx, Y + b + 0.1) - rng.uniform(0.10, 0.45)])
        pit.tube([q, q + [rng.normal(0, 0.03), -0.06, 0.01], q + [rng.normal(0, 0.05), -0.13, -0.08], q + [rng.normal(0, 0.06), -0.14, -0.20]], [0.012, 0.009, 0.006, 0.002], 6)
    g.coffin(wd, (X + 0.06, Y + 0.10, -0.62), (0.50, 0.10, 0.05), 1.0, True, 0, 1, broken=True)
    g.bones(bo, (X + 0.05, Y + 0.30, -0.18), 0.10, 4)
    spot = np.array([X + a + 0.42, Y - 0.75])                                                    # the digger's lantern, set down beside it
    c = lamp_house(ir, (*spot, h(*spot) + 0.045), flames)
    ir.tube([c + [math.cos(t) * 0.085, 0, 0.17 + math.sin(t) * 0.11] for t in np.linspace(0, math.pi, 9)], 0.004, 5, 0)
    lamps.append((tuple(c), FIRE, 30.0))
    top = np.array([X - 1.05, Y - 0.75, h(X - 1.05, Y - 0.75)])
    wd.tube([top + [0.0, 0, -0.1], top + [0.07, -0.05, 0.55], top + [0.14, -0.10, 1.1]], 0.017, 8, 0)
    wd.tube([top + [0.07, -0.16, 1.1], top + [0.21, -0.04, 1.1]], 0.015, 7, 0)
    wd.slab([(-0.11, 0.0), (0.11, 0.0), (0.10, -0.22), (0.0, -0.30), (-0.10, -0.22)], 0.010, 0.003, top + [-0.01, 0, 0.12], (0.05, 0.12, 0.7), 1)
    for k in range(26):
        q = rng.uniform(-1, 1, 2)
        x, y = X - 1.35 + q[0] * 0.75, Y + q[1] * 1.3
        V, F = kit.rock(rng.uniform(0.05, 0.16) * np.array([1.2, 1, 0.8]), 60 + k % 9, 2)
        peb.add(V, F, 0, (x, y, h(x, y) + 0.02), (0, 0, rng.uniform(0, 6)))
    g.skull(bo, (X - 0.98, Y + 0.55, h(X - 0.98, Y + 0.55) + 0.075), (0.25, 0.15, 0.6))
    g.bones(bo, (X - 0.9, Y - 1.35, h(X - 0.9, Y - 1.35)), 0.35, 7)
    for k in range(360):                                                                         # stones in the mud
        y = rng.uniform(1.0, 24) ** 1.0
        x = path_x(y) + rng.normal(0, 0.95)
        V, F = kit.rock(rng.uniform(0.02, 0.085) * np.array([1.3, 1, 0.7]), 200 + k % 12, 2)
        peb.add(V, F, 0, (x, y, h(x, y) + 0.004), (0, 0, rng.uniform(0, 6)))
    for k in range(5200):                                                                        # dead grass
        y = 0.6 + 26 * rng.random() ** 1.5
        x = path_x(y) + rng.choice([-1, 1]) * (1.05 + rng.exponential(2.0))
        if abs(x - X) < a + 0.1 and abs(y - Y) < b + 0.1 or abs(x - X + 1.35) < 0.6 and abs(y - Y) < 1.0:
            continue
        if abs(x - X) < 1.25 and Y - 2.7 < y < Y + 1.3 and rng.random() < 0.85:
            continue
        tufts.append((x, y, h(x, y)))
    g.grass(gr, tufts, (0.08, 0.30), 0, 6)
    # trees, chapel, mausoleum, crows
    tr = Piece(10)
    for x, y, hh, t, sd, lean in ((5.4, 9.8, 8.2, 0.30, 4, (-0.16, 0.0)), (-8.6, 14.5, 9.0, 0.34, 9, (0.14, 0.0)), (12.5, 30, 10.5, 0.38, 6, (-0.1, 0)), (-15.0, 33, 10, 0.36, 12, (0.1, 0)), (6.5, 41, 9, 0.32, 15, (0.05, 0))):
        g.tree(tr, (x, y, h(x, y)), hh, t, sd, 0, lean)
    tr.make("trees", [m["bark"]])
    ch = Piece(11)
    chapel(ch, CHAPEL)
    pic = panes(os.path.join(work, "panes.png"))
    ch.make("chapel", [m["blocks"], m["slate"], lit_glass("chapel glass", pic, 3.4), m["wood"], m["iron"], m["dark"]])
    ma = Piece(12)
    mausoleum(ma, (9.3, 18.5, h(9.3, 18.5) - 0.15), -0.42)
    ma.make("mausoleum", [m["stone"], m["slate"], lit_glass("cold glass", pic, 0.8), m["wood"], m["iron"], m["dark"]])
    cr = Piece(13)
    crow(cr, (gx + 1.62, 27.0, h(gx + 1.9, 27) + 3.1), 2.2, 0, 1.2)
    crow(cr, (GRAVE[0] - 0.92, GRAVE[1] - 0.85, h(X - 1.05, Y - 0.75) + 1.115), 0.6)
    cr.make("crows", [m["crow"]])
    at = hills(m["hill"])
    far = Piece(14)                                                                              # what stands on the hills: the next rooms
    lone = np.random.default_rng(5)
    for x, y, k, kinds in ((60, 170, 1.0, (("arches", -9, 8, 13, 0), ("spire", 3.5, 2.6, 34, 1), ("gable", 10.5, 4.6, 15, 0), ("ruin", 18.5, 2.8, 17, 1))),
                           (112, 260, 1.7, (("keep", -9, 3.2, 21, 0), ("hall", 2, 8.5, 13, 1), ("spire", 13.5, 2.4, 33, 0))),
                           (-70, 215, 1.3, (("ruin", -11, 3.0, 19, 1), ("gable", -3.5, 4.8, 17, 0), ("spire", 4.5, 2.7, 37, 1), ("arches", 13, 7.5, 13, 0))),
                           (-150, 330, 2.2, (("keep", -12, 3.4, 20, 0), ("keep", 0, 4.6, 13, 1), ("spire", 9, 2.5, 34, 0), ("arches", 19, 7, 12, 1))),
                           (30, 420, 2.6, (("gable", -9, 4.5, 14, 0), ("spire", -1.5, 2.5, 36, 1), ("hall", 9.5, 8.0, 12, 0), ("ruin", 20, 2.6, 18, 1)))):
        distant(far, x, y, at(x, y), k, kinds, lone)
    far.make("far", [m["hill"], kit.glow("far window", (1.0, 0.56, 0.20), 2.6)])
    for p, n, ms in ((st, "graves", ["stone"]), (ir, "iron", ["iron", "glass", "wax"]), (gr, "grass", ["grass"]), (votive, "grave lights", ["red"]), (bo, "bones", ["bone"]), (wd, "wood", ["wood", "iron"]), (peb, "stones", ["pebble"]), (pit, "pit", ["earth"])):
        p.make(n, [m[q] for q in ms])
    pics = [kit.flame_picture(os.path.join(work, f"flame{i}.png"), i * 5) for i in range(3)]
    for i, (c, hh) in enumerate(flames):
        kit.card("flame", pics[i % 3], (hh * 0.5, hh * 1.3), c, (0, 0, 0), 22.0)
    for c, col, watts in lamps:
        kit.lamp(c, col, watts, 0.04)
    x, y = CHAPEL
    for c, watts in (((x, y - 1.6, 8.0), 130), ((x + 3, y - 1.4, 3.0), 60), ((x - 3, y - 1.4, 3.0), 60), ((x, y - 1.2, 1.7), 50)):    # what the windows throw out
        kit.lamp(c, (1.0, 0.55, 0.22), watts, 0.6)
        lamps.append((c, (1.0, 0.55, 0.22), watts * 1.3))
    return lamps, h


def view(h):
    return kit.camera((float(path_x(-1.2)) + 0.15, -1.2, h(float(path_x(-1.2)), -1.2) + 1.65), LOOK, 80)


def main():
    out, width, samples = kit.asked("graveyard")
    kit.fresh()
    if sys.argv[2:] == ["finish"]:                                                                    # only the fog and the exposure again
        with np.load(os.path.splitext(out)[0] + ".npz") as f:
            lamps = [(tuple(r[:3]), tuple(r[3:6]), r[6]) for r in f["lamps"]]
            return develop(f["light"].astype(np.float32), f["depth"], view(height), lamps, out)
    lamps, h = yard(os.path.dirname(out))
    kit.log("yard")
    cam = view(h)
    kit.sky_round(kit.night(TOWARD_MOON, 1.45, seen=np.array(LOOK) - np.array(cam.location)), 0.85)
    kit.lamp((0, 0, 0), MOON, 2.1, math.radians(1.2), "SUN", to=tuple(-unit([0.94, -0.30, 0.66])))
    lamps += monsters.risen(h, path_x)
    kit.log("triangles", sum(kit.triangles(o) for o in kit.bpy.data.objects if o.type == "MESH"))
    light, depth = kit.render(out, width, width * 9 // 16, samples)
    np.savez(os.path.splitext(out)[0] + ".npz", light=light.astype(np.float16), depth=depth, lamps=np.array([[*at, *c, w] for at, c, w in lamps]))
    develop(light, depth, cam, lamps, out)


def develop(light, depth, cam, lamps, out):
    foggy = kit.mist(light, depth, cam, 0.0050, 0.046, 0.75, (0.026, 0.050, 0.082), lamps, (), 0.017, drift=0.80, steps=80, far=700.0, ceiling=26.0, power=2.4, wide=2.2)
    kit.finish(foggy, out, 1.6, saturation=1.03)


if __name__ == "__main__":
    main()
