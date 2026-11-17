"""
The skin a garment covers, cut out of the body where it is held out.

A garment's sprite is rendered with the body as a holdout (feminine_model_sprites.py
HOLDOUT), so wherever the skin comes out through the fabric in a pose - a
thigh lifted in a run, the chest bouncing, a hip in a wide stance - the
garment gets a hole and the body's own layer shows through it. Skinned cloth
cannot follow the body exactly, so instead the skin that the garment covers
at rest is not held out while that garment renders: a Mask modifier on the
body ("Cover_<object>", off in the file) removes it, and
feminine_model_sprites.setup_visibility switches on the masks of the item it
renders. Hands, the head and whatever shows at rest (the neck in the collar,
the thighs in a coat's open front, the legs under a hem) are never cut, and
neither is a band round them along the skin (COVER_MARGIN, wider on the arms,
so an arm sliding out of its sleeve still stands in front of the coat
behind it).

Which skin is covered, at rest (the first frames of idle), from the sprite
camera's views (8 directions from the side and at 45 degrees, and from
above): a face that some view sees with no garment in front of it (over about
a pixel, not through a sliver at a neckline) is not covered, one that is only
ever seen behind the garment is, and one not seen at all is covered when the
garment is round it (three of four level rays from it reach the garment).

Usage (after the garments are built; can be rerun, items= redoes only those):
  generic_feminine_model/tools/run_in_blender.sh generic_feminine_model.blend feminine_model_cover LOG \
      [out.blend] [items=shirt/robe,pants/pleated_skirt]
"""

import heapq
import importlib
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# the garments that are cut out of the body (sprite items)
COVER_ITEMS = ["shirt/robe", "shirt/frock_coat", "pants/pleated_skirt",
               "chainmail/chainmail_shirt", "chainmail/scale_mail"]
# metres along the skin from anything that shows: wide on the arms (an arm
# comes out of its sleeve in front of the coat's body), narrow elsewhere (a
# thigh lifted out from under a hem shows the skirt's inside, not a hole)
COVER_MARGIN = 0.012
COVER_MARGIN_ARMS = 0.030
ARMS = ("Arm", "Shoulder", "Neck")
RAY_STEP = 0.006              # metres between the rays of a view
HANDS = ("Hand", "Index", "Middle", "Ring", "Pinky", "Thumb")


def log(*a):
    print("[cover]", *a, flush=True)


def evaluated(obs):
    """World positions and faces of the objects as they are now (deformed)."""
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    Ps, Fs, off = [], [], 0
    for ob in obs:
        eo = ob.evaluated_get(dg)
        me = eo.to_mesh()
        M = np.array(ob.matrix_world)
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        Ps.append(co)
        Fs += [tuple(i + off for i in p.vertices) for p in me.polygons]
        off += len(co)
        eo.to_mesh_clear()
    return np.concatenate(Ps), Fs


def views(S):
    for e in ("side", "middle", "top"):
        for d in (["s"] if e == "top" else list(S.DIRECTIONS)):
            ea = math.radians(S.ELEVATIONS[e])
            a = -math.radians(S.DIRECTIONS[d])
            yield np.array((Matrix.Rotation(a, 4, 'Z') @ Matrix.Rotation(-ea, 4, 'X')).to_3x3())


def look(R, BP, bb, bg, step, erode=2):
    """Orthographic rays along the view R over the body: the body faces seen
    in front of the garment (or with none behind them) and those seen behind
    it. A face counts as seen in front only where the skin shows over about a
    sprite pixel (erode rays round it show it too), not through a sliver
    between the fabric and the skin that no pixel would show."""
    right, fwd, up = R[:, 0], R[:, 1], R[:, 2]
    u, v = BP @ right, BP @ up
    back = float((BP @ fwd).min()) - 1.0
    f = Vector(fwd)
    xs = np.arange(u.min() - step, u.max() + step, step)
    ys = np.arange(v.min() - step, v.max() + step, step)
    face = np.full((len(xs), len(ys)), -1, int)
    shows = np.zeros((len(xs), len(ys)), bool)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            o = Vector(right * x + up * y + fwd * back)
            hb = bb.ray_cast(o, f, 10.0)
            if hb[0] is None:
                continue
            hg = bg.ray_cast(o, f, 10.0)
            face[i, j] = hb[2]
            shows[i, j] = hg[0] is None or hb[3] < hg[3]
    e = shows.copy()
    for di in range(-erode, erode + 1):
        for dj in range(-erode, erode + 1):
            sh = np.zeros_like(shows)
            sh[max(di, 0):len(xs) + min(di, 0), max(dj, 0):len(ys) + min(dj, 0)] = \
                shows[max(-di, 0):len(xs) + min(-di, 0), max(-dj, 0):len(ys) + min(-dj, 0)]
            e &= sh
    front = set(face[e].tolist())
    behind = set(face[(face >= 0) & ~shows].tolist())
    return front, behind


def dominant_bones(body):
    names = {g.index: g.name for g in body.vertex_groups}
    dom = []
    for v in body.data.vertices:
        best, bw = "", 0.0
        for g in v.groups:
            if g.weight > bw and names.get(g.group, "").startswith("mixamorig"):
                best, bw = names[g.group], g.weight
        dom.append(best)
    return dom


def geodesic(P, F, sources):
    """Distance along the mesh's edges from the source vertices."""
    nb = [[] for _ in range(len(P))]
    for f in F:
        for a, b in zip(f, f[1:] + f[:1]):
            d = float(np.linalg.norm(P[a] - P[b]))
            nb[a].append((b, d))
            nb[b].append((a, d))
    dist = np.full(len(P), np.inf)
    heap = [(0.0, int(i)) for i in sources]
    for _, i in heap:
        dist[i] = 0.0
    heapq.heapify(heap)
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i]:
            continue
        for j, w in nb[i]:
            if d + w < dist[j]:
                dist[j] = d + w
                heapq.heappush(heap, (d + w, j))
    return dist


def cover(S, body, key, dom):
    """The body's vertices to cut while `key` renders."""
    sc = bpy.context.scene
    mpu = S.H                                   # metres per model unit
    obs = [bpy.data.objects[n] for n in S.ITEMS[key]["objects"] if n in bpy.data.objects]
    if not obs:
        return None
    S.set_state("idle")
    act = bpy.data.actions["Sprite_Idle"]
    f0 = int(act.frame_range[0])
    behind, front = set(), set()
    for fr in (f0, f0 + 10, f0 + 20):
        sc.frame_set(fr)
        BP, BF = evaluated([body])
        GP, GF = evaluated(obs)
        bb, bg = BVHTree.FromPolygons(BP.tolist(), BF), BVHTree.FromPolygons(GP.tolist(), GF)
        for R in views(S):
            fr_, be_ = look(R, BP, bb, bg, RAY_STEP / mpu)
            front |= fr_
            behind |= be_
    sc.frame_set(f0)
    BP, BF = evaluated([body])
    GP, GF = evaluated(obs)
    bg = BVHTree.FromPolygons(GP.tolist(), GF)
    hand = np.array([any(h in d for h in HANDS) for d in dom])
    covered = np.zeros(len(BF), bool)
    reach = 0.30 / mpu
    for fi, f in enumerate(BF):
        if fi in front or hand[list(f)].any():
            continue
        if fi in behind:
            covered[fi] = True
            continue
        c = Vector(BP[list(f)].mean(axis=0))
        hits = sum(bg.ray_cast(c, Vector(d), reach)[0] is not None
                   for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)))
        covered[fi] = hits >= 3
    # a vertex is cut when every face round it is covered and it is the
    # margin along the skin from any that is not
    vcov = np.ones(len(BP), bool)
    for fi, f in enumerate(BF):
        if not covered[fi]:
            vcov[list(f)] = False
    dist = geodesic(BP, BF, np.nonzero(~vcov)[0])
    margin = np.array([COVER_MARGIN_ARMS if any(a in d for a in ARMS) else COVER_MARGIN for d in dom])
    cut = dist >= margin / mpu
    log(f"{key}: faces seen behind {len(behind)}, in front {len(front)}, covered {int(covered.sum())}; "
        f"vertices covered {int(vcov.sum())}, cut {int(cut.sum())} of {len(BP)}")
    return obs, np.nonzero(cut)[0]


def apply(body, name, verts):
    """Vertex group and (switched off) Mask modifier Cover_<name> on the body."""
    gname = f"Cover_{name}"
    g = body.vertex_groups.get(gname)
    if g is not None:
        body.vertex_groups.remove(g)
    g = body.vertex_groups.new(name=gname)
    g.add([int(i) for i in verts], 1.0, 'REPLACE')
    m = body.modifiers.get(gname)
    if m is None:
        m = body.modifiers.new(gname, 'MASK')
    m.mode = 'VERTEX_GROUP'
    m.vertex_group = gname
    m.invert_vertex_group = True
    m.threshold = 0.5
    m.show_render = m.show_viewport = False
    # after the armature and the smoothing
    if body.modifiers[-1] != m:
        with bpy.context.temp_override(object=body, active_object=body):
            bpy.ops.object.modifier_move_to_index(modifier=m.name, index=len(body.modifiers) - 1)


def main(prefix="feminine_model"):
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    only, out = None, None
    for a in argv:
        if a.startswith("items="):
            only = [s for s in a.split("=", 1)[1].split(",") if s]
        elif a.endswith(".blend"):
            out = a
    S = importlib.import_module(f"{prefix}_sprites")
    body = bpy.data.objects[S.BODY]
    dom = dominant_bones(body)
    for key in COVER_ITEMS:
        if only and key not in only:
            continue
        r = cover(S, body, key, dom)
        if r is None:
            log(f"{key}: no objects, skipped")
            continue
        obs, verts = r
        for ob in obs:
            apply(body, ob.name, verts)
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
