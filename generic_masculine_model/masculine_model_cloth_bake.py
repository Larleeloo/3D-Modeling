"""
Per-action cloth simulation for the garments that hang loose - the shirt, the
pants and the cape - for every sprite state (masculine_model_sprite_actions.py).

A garment keeps its skinning: the Armature modifier (and the pants' guard
shrinkwrap) still carries it, and Blender's cloth solver runs on top with the
skinned shape as its goal. How firmly each vertex follows that goal is its pin
weight: 1 where a garment is held by the body (the pants' waistband, the
shirt's yoke and shoulders, the cape's collar), falling off to where it hangs
free (the shirt's hem and cuffs, the pant legs, the whole cape below its
collar), so the loose parts lag, swing and settle while the body moves.

  * loops (idle, walk, run, sprint) are simulated for several cycles from the
    first frame, and the sprite cycle is a crossfade of the last two: it runs
    from cycle 3 into cycle 4, so its last frame leads straight into its first
    and the cycle loops without a jolt;
  * one-shots (jump, attack) start from a second of their first pose held still,
    so the cloth has settled before they begin.

The pants are simulated first, then carried by their cache as a collider for
the shirt; the shirt then collides with the body and the pants, the cape with
the body and the shirt. Gravity is scaled to the model's size (1 unit = 1.70 m).

Results go to cloth_cache/<object>_<state>.pc2 (one frame per sprite frame),
and each garment gets a Mesh Cache modifier ("Cloth_Cache") in place of the
solver, pointing at the idle's cache; masculine_model_sprites.py points it at the
state it renders.

Usage (after masculine_model_sprite_actions.py and feminine_model_wardrobe.py):
  blender -b generic_masculine_model.blend --factory-startup \
      --python masculine_model_cloth_bake.py -- [out.blend] [garments=Cape] [states=walk] [resume]

(resume: skip a garment's state whose cache is already there whole.)
"""

import bpy
import math
import os
import struct
import sys
import time
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_sprite_actions as SA     # noqa: E402

CACHE_DIR = "cloth_cache"
ARM_NAME = SA.ARM_NAME
BODY = SA.MESH_NAME
FPS = SA.FPS
PREROLL = 30                 # one-shots: frames of their first pose, held
LOOP_CYCLES = 4              # loops: cycles simulated; the sprite blends the last two
GRAVITY = -9.81 / SA.METRES_PER_UNIT

# garment: which colliders it sees and how it is made
GARMENTS = {
    "Pants_ClothSim": dict(colliders=[BODY], mass=0.25, tension=25.0, bending=3.0,
                           shear=8.0, air=1.5, pin_stiffness=1.4, quality=8, dist=0.0022,
                           max_dev=0.030, guard=True),
    "Shirt_ClothSim": dict(colliders=[BODY, "Pants_ClothSim"], mass=0.18, tension=18.0,
                           bending=1.2, shear=6.0, air=1.2, pin_stiffness=1.2, quality=8,
                           dist=0.0020, max_dev=0.035, guard=True),
    "LacedShirt": dict(colliders=[BODY, "Pants_ClothSim"], mass=0.18, tension=16.0,
                       bending=1.0, shear=6.0, air=1.2, pin_stiffness=1.2, quality=8,
                       dist=0.0020, max_dev=0.035, guard=True),
    "LacedDress": dict(colliders=[BODY], mass=0.2, tension=16.0, bending=3.5,
                       shear=6.0, air=2.8, pin_stiffness=1.2, quality=10, dist=0.0035,
                       max_dev=0.16, guard=True),
    "Cape": dict(colliders=[BODY, "Shirt_ClothSim"], mass=0.3, tension=15.0, bending=6.0,
                 shear=5.0, air=1.0, pin_stiffness=3.0, quality=8, dist=0.0045,
                 max_dev=0.20, guard=False, wind=True, friction=0.3),
}
CAPE_PIN = (0.15, 0.50)      # the cape's pin weight at the hem .. just below the collar
ORDER = ["Pants_ClothSim", "Shirt_ClothSim", "LacedShirt", "LacedDress", "Cape"]
# in the states played on the horse (masculine_model_states.MOUNTED) the garments that
# hang - not the pants, held between him and the saddle - fall over it too
MOUNT = "Horse_Mount"
ON_MOUNT = ("Shirt_ClothSim", "LacedShirt", "LacedDress", "Cape")
# the sprites run in place, so nothing moves the air past the cape: a wind from
# ahead does, as strong as the state is fast (and a breeze when standing), with
# a little turbulence so it flutters; any other state (the conversation clips)
# stands, in the idle's breeze
CAPE_WIND = {"idle": 0.3, "walk": 0.8, "run": 1.5, "sprint": 2.0, "jump": 1.0, "attack": 0.6,
             # the dodges burst past a sprint; the same wind for both, so the
             # roll's first frames (the dash's) are the dash's to the cloth too
             "dash": 2.4, "roll": 2.4,
             # on the horse: its walk, and its gallop
             "ride": 0.8, "ride_run": 2.6}
CAPE_WIND_NOISE = 0.3


def cape_wind(state):
    """The wind for a state: its own above, else as strong as the state is
    fast (the crouched walks, the stances' locomotion), a gust for the spins
    and the strikes, and otherwise (the emotes, the conversation clips) the
    idle's breeze."""
    if state in CAPE_WIND:
        return CAPE_WIND[state]
    st = SA.ST.STATE.get(state)
    if st is None:
        return CAPE_WIND["idle"]
    if st["speed"] > 0:
        return 0.3 + 0.25 * st["speed"]
    if state.endswith("_jump"):
        return CAPE_WIND["jump"]
    if "spin" in state:
        return 1.4
    if "attack" in state or "bash" in state:
        return 0.6
    return CAPE_WIND["idle"]
# the jeans' knees: at a sprint's high knee the kneecap folds its own skin
# inside out, which the Cloth_Guard (a shrinkwrap, going by the skin's
# normals) cannot see - so the cached cloth is pushed out past the knee along
# the leg bones' radial direction, this far clear of the skin
KNEE_GUARD = dict(margin=0.0045, reach=0.09, girth=0.06, fold=0.012,
                  bones=[("mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot"),
                         ("mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot")])
# the dress: every ring of its skirt is kept round the legs (the solver alone
# lets a striding thigh through the fabric): each skirt vertex this far
# beyond the furthest leg skin, in its skinned place's direction from the hips' axis,
# among the skin within `band` of its height; the push spread over `spread`
# rings of neighbours so the skirt tents over a knee instead of kinking
SKIRT_GUARD = dict(group="Dress_Skirt", margin=0.009, band=0.025, spread=4, falloff=0.65)
PIN_GROUP = "Cloth_Pin"


def log(*a):
    print("[cloth]", *a, flush=True)


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


# ================================================================== pin maps
def standing(ob):
    """Rest-pose vertex positions as 'standing' coordinates (world units, soles
    at 0, -Y forward, +X the character's left) - the frame the pins are drawn in."""
    arm = bpy.data.objects[ARM_NAME]
    body = bpy.data.objects[BODY]
    A = arm.matrix_world.inverted() @ body.matrix_world
    sole = min((A @ v.co).z for v in body.data.vertices)
    M = arm.matrix_world.inverted() @ ob.matrix_world
    P = np.array([tuple(M @ v.co) for v in ob.data.vertices])
    return np.column_stack([P[:, 0] * 0.01, P[:, 1] * 0.01, (P[:, 2] - sole) * 0.01])


def pin_weights(name, ob):
    S = standing(ob)
    x, y, z = S[:, 0], S[:, 1], S[:, 2]
    if name == "Pants_ClothSim":
        # held at the waist and seat; the legs follow firmly enough that a
        # running knee never gets ahead of the denim, the hems swing a little
        w = np.where(z > 0.53, 1.0, 0.0)
        leg = 0.62 + 0.38 * np.clip((z - 0.44) / 0.09, 0, 1)
        w = np.maximum(w, leg)
        w = np.where(z < 0.16, 0.50 + 0.12 * (z / 0.16), w)
        return w
    if name == "LacedDress":
        # the bodice and sleeves like a shirt's, the skirt free below the hips
        ax = np.abs(x)
        # (the skirt is pulled towards its shape, which follows the thighs
        # part way, firmly enough to go with the legs and to settle instead of
        # swinging on; the skirt guard keeps the legs inside it)
        body = np.array([1.0 if zz > 0.64 else max(0.85 * smooth((zz - 0.56) / 0.08),
                                                   0.12 + 0.18 * smooth((zz - 0.2) / 0.36)) for zz in z])
        sleeve = 1.0 - 0.55 * np.array([smooth((a - 0.10) / 0.17) for a in ax])
        return np.where((ax > 0.095) & (z > 0.62), sleeve, body)
    if name in ("Shirt_ClothSim", "LacedShirt"):
        ax = np.abs(x)
        body = 1.0 - 0.62 * np.array([smooth((0.73 - zz) / 0.14) for zz in z])     # yoke -> hem
        sleeve = 1.0 - 0.58 * np.array([smooth((a - 0.10) / 0.17) for a in ax])  # shoulder -> cuff
        return np.where(ax > 0.095, sleeve, body)
    if name == "Cape":
        # the collar is held; below it the cape follows its swinging bone
        # (masculine_model_sprite_actions.py), less firmly towards the hem, so
        # the solver adds the lag, the flutter and the folds. (Much looser and
        # it falls against the back, and each bounce of the stride ratchets it
        # up the shirt into a crumpled bundle.)
        top = z.max()
        bottom = z.min()
        return np.array([1.0 if zz > top - 0.018 else
                         CAPE_PIN[0] + (CAPE_PIN[1] - CAPE_PIN[0]) * (zz - bottom) / (top - 0.018 - bottom)
                         for zz in z])
    raise KeyError(name)


def set_pin_group(ob, w):
    g = ob.vertex_groups.get(PIN_GROUP)
    if g is not None:
        ob.vertex_groups.remove(g)
    g = ob.vertex_groups.new(name=PIN_GROUP)
    for i, wi in enumerate(w):
        if wi > 0.0:
            g.add([i], float(min(wi, 1.0)), 'REPLACE')
    return g


# ================================================================== scene setup
def solver_index(ob):
    """Where the solver (and later the cache) goes: after the skinning and the
    pants' guard, before subdivision and thickness."""
    idx = 0
    for i, m in enumerate(ob.modifiers):
        if m.type in {'ARMATURE', 'SHRINKWRAP'}:
            idx = i + 1
    return idx


def strip_cloth(ob):
    for m in list(ob.modifiers):
        if m.type in {'CLOTH', 'MESH_CACHE', 'COLLISION'} or m.name == "Cloth_Guard":
            ob.modifiers.remove(m)


def add_collision(ob, thickness, friction=0.8):
    m = ob.modifiers.new("Collision", 'COLLISION')
    ob.collision.thickness_outer = thickness
    ob.collision.thickness_inner = thickness * 0.5
    ob.collision.cloth_friction = friction
    ob.collision.damping = 0.1
    return m


def add_cloth(ob, cfg, frame_end):
    m = ob.modifiers.new("Cloth", 'CLOTH')
    ob.modifiers.move(len(ob.modifiers) - 1, solver_index(ob))
    cs = m.settings
    cs.quality = cfg["quality"]
    cs.mass = cfg["mass"]
    cs.tension_stiffness = cfg["tension"]
    cs.compression_stiffness = cfg["tension"]
    cs.shear_stiffness = cfg["shear"]
    cs.bending_stiffness = cfg["bending"]
    cs.air_damping = cfg["air"]
    cs.vertex_group_mass = PIN_GROUP
    cs.pin_stiffness = cfg["pin_stiffness"]
    cs.use_internal_springs = False
    cs.use_pressure = False
    cc = m.collision_settings
    cc.use_collision = True
    cc.collision_quality = 3
    cc.distance_min = cfg["dist"]
    cc.use_self_collision = False
    m.point_cache.frame_start = 1
    m.point_cache.frame_end = frame_end
    return m


def show_heavy(ob, on):
    """Subdivision and thickness off while simulating: the cache is taken at
    the solver's output, on the base mesh."""
    for m in ob.modifiers:
        if m.type in {'SUBSURF', 'SOLIDIFY'}:
            m.show_viewport = on


def set_cache(ob, path):
    m = ob.modifiers.get("Cloth_Cache")
    if m is None:
        m = ob.modifiers.new("Cloth_Cache", 'MESH_CACHE')
        ob.modifiers.move(len(ob.modifiers) - 1, solver_index(ob))
    m.cache_format = 'PC2'
    m.filepath = path
    # (masculine_model_transfer.py leaves her caches' modifiers off until his are baked)
    m.show_viewport = m.show_render = True
    m.deform_mode = 'OVERWRITE'
    m.time_mode = 'FRAME'
    m.play_mode = 'SCENE'
    m.frame_start = 1.0
    m.frame_scale = 1.0
    m.forward_axis = 'POS_Y'
    m.up_axis = 'POS_Z'
    m.flip_axis = (False, False, False)
    cfg = GARMENTS.get(ob.name, {})
    if cfg.get("guard") and ob.modifiers.get("Cloth_Guard") is None:
        # after the cache - and after any subdivision, so the finer surface
        # is pushed out too: nothing of the garment inside the skin
        g = ob.modifiers.new("Cloth_Guard", 'SHRINKWRAP')
        g.target = bpy.data.objects[BODY]
        g.wrap_method = 'NEAREST_SURFACEPOINT'
        g.wrap_mode = 'OUTSIDE'
        g.offset = 0.003 / ob.matrix_world.to_scale()[0]
        mods = list(ob.modifiers)
        after = mods.index(m)
        for i, mm in enumerate(mods):
            if mm.type == 'SUBSURF' and i > after:
                after = i
        ob.modifiers.move(len(ob.modifiers) - 1, after + 1)
    return m


# ================================================================== timeline
def play(arm, state):
    """Put `state` on a temporary NLA track: loops repeated LOOP_CYCLES times
    from frame 1, one-shots after PREROLL frames of their first pose."""
    ad = arm.animation_data
    ad.action = None
    for t in ad.nla_tracks:
        t.mute = True
    tr = ad.nla_tracks.new()
    tr.name = "_cloth_bake"
    info = SA.STATE[state]
    act = bpy.data.actions[f"Sprite_{state.capitalize()}"]
    N = info["frames"]
    if info["loops"]:
        st = tr.strips.new("bake", 1, act)
        st.action_frame_start, st.action_frame_end = 1, N + 1
        st.repeat = LOOP_CYCLES
        first, total = 1, N * LOOP_CYCLES
    else:
        st = tr.strips.new("bake", PREROLL + 1, act)
        st.action_frame_start, st.action_frame_end = 1, N
        st.extrapolation = 'HOLD'
        first, total = PREROLL + 1, PREROLL + N
    return tr, first, total, N


def unplay(arm, tr):
    arm.animation_data.nla_tracks.remove(tr)


def add_wind(state):
    """A wind field blowing from ahead of the character (from -Y to +Y)."""
    # (a new empty has no force field: the operator makes one)
    bpy.ops.object.effector_add(type='WIND', location=(0.0, -1.0, 0.8),
                                rotation=(math.radians(-90.0), 0.0, 0.0))   # local +Z -> world +Y
    ob = bpy.context.object
    ob.name = "_cape_wind"
    wind = cape_wind(state)
    ob.field.strength = wind
    ob.field.noise = CAPE_WIND_NOISE * wind
    ob.field.seed = 7
    ob.field.flow = 0.0
    ob.field.shape = 'PLANE'
    return ob


def knee_guard(ob, frames, first, cfg):
    """Push the cached cloth out past the knees (KNEE_GUARD): for every frame,
    each vertex near a knee is moved out from the leg's bones until it is
    `margin` beyond the outermost skin along that line."""
    sc = bpy.context.scene
    arm = bpy.data.objects[ARM_NAME]
    body = bpy.data.objects[BODY]
    Mi = np.array(ob.matrix_world.inverted())
    M = np.array(ob.matrix_world)
    moved = 0
    for fi in range(len(frames)):
        sc.frame_set(fi + 1)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = body.evaluated_get(dg)
        me = ev.to_mesh()
        Mb = body.matrix_world
        co = [Mb @ v.co for v in me.vertices]
        me.calc_loop_triangles()
        tris = [tuple(t.vertices) for t in me.loop_triangles]
        ev.to_mesh_clear()
        bvh = BVHTree.FromPolygons(co, tris, all_triangles=True)
        W = frames[fi] @ M[:3, :3].T + M[:3, 3]
        for up, knee, foot in cfg["bones"]:
            pb = arm.pose.bones
            A = arm.matrix_world @ pb[up].head
            K = arm.matrix_world @ pb[knee].head
            F = arm.matrix_world @ pb[foot].head
            near = np.nonzero(np.linalg.norm(W - np.array(K), axis=1) < cfg["reach"])[0]
            for i in near:
                p = Vector(W[i])
                best = None
                for h, t in ((A, K), (K, F)):
                    seg = t - h
                    k = max(0.0, min(1.0, (p - h).dot(seg) / max(seg.length_squared, 1e-12)))
                    c = h + seg * k
                    if best is None or (p - c).length < (p - best).length:
                        best = c
                d = p - best
                r = d.length
                if r < 1e-6:
                    continue
                d /= r
                # out along the line to the leg's own skin: through any folds
                # of it (hits close behind each other), but never on to the
                # other leg (a gap) or past a knee's girth
                o, far = best, None
                for _ in range(12):
                    hit = bvh.ray_cast(o, d, cfg["girth"])
                    if hit[0] is None:
                        break
                    if far is not None and (hit[0] - far).length > cfg["fold"]:
                        break
                    if (hit[0] - best).length > cfg["girth"]:
                        break
                    far = hit[0]
                    o = hit[0] + d * 1e-5
                if far is None:
                    continue
                need = (far - best).length + cfg["margin"]
                if r < need:
                    W[i] = tuple(best + d * need)
                    moved += 1
        frames[fi] = W @ Mi[:3, :3].T + Mi[:3, 3]
    return moved


def skirt_guard(ob, frames, goal, cfg):
    """Keep the legs inside a skirt (SKIRT_GUARD): for every frame, each skirt
    vertex (vertex group cfg["group"]) is moved out from the hips' vertical
    axis until it is `margin` beyond the furthest point of leg skin within
    `band` of its height in its direction - the legs' extent there - so a ring
    of the skirt always goes round both legs. The direction is the vertex's
    skinned place's (`goal`) from the axis, not the cloth's own: a fold the
    solver let in between the legs would point anywhere, and flip from frame
    to frame. The push is spread to the neighbours (each step `falloff` of
    it), so the skirt tents over a knee, and eased over a frame either side so
    it does not snap. Returns how many vertex-frames moved."""
    g = ob.vertex_groups.get(cfg["group"])
    if g is None:
        return 0
    sc = bpy.context.scene
    arm = bpy.data.objects[ARM_NAME]
    body = bpy.data.objects[BODY]
    skirt = np.array([v.index for v in ob.data.vertices
                      if any(e.group == g.index and e.weight > 0.5 for e in v.groups)])
    pos = {int(i): k for k, i in enumerate(skirt)}
    nb = [[] for _ in skirt]
    for e in ob.data.edges:
        a, b = e.vertices
        if a in pos and b in pos:
            nb[pos[a]].append(pos[b])
            nb[pos[b]].append(pos[a])
    names = {vg.index: vg.name for vg in body.vertex_groups}

    def leg(n):
        return any(k in n for k in ("UpLeg", "LeftLeg", "RightLeg", "Foot", "ToeBase"))

    legs = np.array([v.index for v in body.data.vertices
                     if sum(e.weight for e in v.groups if leg(names.get(e.group, ""))) > 0.5][::3])
    M = np.array(ob.matrix_world)
    Mi = np.array(ob.matrix_world.inverted())
    Mb = np.array(body.matrix_world)
    T = len(frames)
    co = np.empty(len(body.data.vertices) * 3)
    needs, dirs = np.zeros((T, len(skirt))), np.zeros((T, len(skirt), 2))
    for fi in range(T):
        sc.frame_set(fi + 1)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = body.evaluated_get(dg)
        me = ev.to_mesh()
        if len(me.vertices) * 3 != len(co):
            co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        P = co.reshape(-1, 3)[legs] @ Mb[:3, :3].T + Mb[:3, 3]
        c = np.array(arm.matrix_world @ arm.pose.bones["mixamorig:Hips"].head)[:2]
        V = (frames[fi] @ M[:3, :3].T + M[:3, 3])[skirt]
        d = (goal[fi] @ M[:3, :3].T + M[:3, 3])[skirt, :2] - c
        u = d / np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]
        near = np.abs(V[:, None, 2] - P[None, :, 2]) < cfg["band"]
        reach = np.where(near, np.einsum("pj,vj->vp", P[:, :2] - c, u), -np.inf)
        need = np.maximum(reach.max(1) + cfg["margin"] - np.einsum("vj,vj->v", V[:, :2] - c, u), 0.0)
        for _ in range(cfg["spread"]):
            spread = np.array([max((need[j] for j in nb[k]), default=0.0) for k in range(len(skirt))])
            need = np.maximum(need, cfg["falloff"] * spread)
        needs[fi], dirs[fi] = need, u
    # a frame either side: the most of the three, then their mean
    pad = np.concatenate([needs[:1], needs, needs[-1:]])
    peak = np.maximum(np.maximum(pad[:-2], pad[1:-1]), pad[2:])
    pad = np.concatenate([peak[:1], peak, peak[-1:]])
    needs = (pad[:-2] + pad[1:-1] + pad[2:]) / 3.0
    for fi in range(T):
        W = frames[fi] @ M[:3, :3].T + M[:3, 3]
        W[skirt, :2] += dirs[fi] * needs[fi][:, None]
        frames[fi] = W @ Mi[:3, :3].T + Mi[:3, 3]
    return int((needs > 0).sum())


# ================================================================== PC2
def baked(path, state):
    """Whether a state's cache is there whole: its header's frame count, and
    as many bytes as that many frames take (resume: a run cut short redoes
    only what it had not finished)."""
    if not os.path.exists(path):
        return False
    with open(path, "rb") as fh:
        head = fh.read(32)
    if len(head) < 32 or head[:12] != b"POINTCACHE2\0":
        return False
    nverts, _start, _rate, n = struct.unpack("<iffi", head[16:32])
    return n == SA.STATE[state]["frames"] and os.path.getsize(path) == 32 + n * nverts * 12


def write_pc2(path, frames):
    frames = np.asarray(frames, dtype=np.float32)
    n, v = frames.shape[0], frames.shape[1]
    with open(path, "wb") as f:
        f.write(b"POINTCACHE2\0")
        f.write(struct.pack("<iiffi", 1, v, 1.0, 1.0, n))
        f.write(frames.tobytes())


def read_pc2(path):
    with open(path, "rb") as f:
        head = f.read(12 + 20)
        _ver, v, _start, _rate, n = struct.unpack("<iiffi", head[12:])
        data = np.frombuffer(f.read(), dtype=np.float32)
    return data.reshape(n, v, 3)


# ================================================================== bake
def evaluated_coords(ob, dg):
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    return co.reshape(-1, 3)


def bake(name, state, cache_dir, blend_dir):
    sc = bpy.context.scene
    arm = bpy.data.objects[ARM_NAME]
    ob = bpy.data.objects[name]
    cfg = GARMENTS[name]
    tr, first, total, N = play(arm, state)
    strip_cloth(ob)
    set_pin_group(ob, pin_weights(name, ob))
    colliders = []
    for cn in cfg["colliders"]:
        co = bpy.data.objects[cn]
        if cn != BODY:
            # a garment already baked for this state collides through its cache
            set_cache(co, "//" + os.path.join(CACHE_DIR, f"{cn}_{state}.pc2").replace(os.sep, "/"))
        colliders.append((co, add_collision(co, 0.0025 if cn == BODY else 0.0015, cfg.get("friction", 0.8))))
    mount = bpy.data.objects.get(MOUNT) if state in SA.ST.MOUNTED and name in ON_MOUNT else None
    if mount is not None:
        mount.hide_viewport = False
        colliders.append((mount, add_collision(mount, 0.0025, cfg.get("friction", 0.8))))
    cl = add_cloth(ob, cfg, total)
    wind = add_wind(state) if cfg.get("wind") else None
    show_heavy(ob, False)
    sc.frame_start, sc.frame_end = 1, total
    frames = []
    t0 = time.time()
    for f in range(1, total + 1):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        frames.append(evaluated_coords(ob, dg))
    dt = time.time() - t0
    frames = np.array(frames)
    # the skinned shape the solver was pulled towards, frame by frame
    ob.modifiers.remove(cl)
    if wind is not None:
        bpy.data.objects.remove(wind, do_unlink=True)
    for co, m in colliders:
        co.modifiers.remove(m)
    if mount is not None:
        mount.hide_viewport = True
    goal = []
    for f in range(1, total + 1):
        sc.frame_set(f)
        goal.append(evaluated_coords(ob, bpy.context.evaluated_depsgraph_get()))
    goal = np.array(goal)
    # a vertex may swing away from its skinned place, but not fly off: clamp
    # how far it strays (world units -> object units)
    dmax = cfg["max_dev"] / ob.matrix_world.to_scale()[0]
    dev = frames - goal
    mag = np.linalg.norm(dev, axis=2, keepdims=True)
    over = mag > dmax
    frames = np.where(over, goal + dev * (dmax / np.maximum(mag, 1e-9)), frames)
    clamped = int(over.any(axis=0).sum())
    guarded = knee_guard(ob, frames, first, KNEE_GUARD) if name == "Pants_ClothSim" else 0
    skirted = skirt_guard(ob, frames, goal, SKIRT_GUARD) if name == "LacedDress" else 0
    info = SA.STATE[state]
    if info["loops"]:
        c3 = frames[(LOOP_CYCLES - 2) * N:(LOOP_CYCLES - 1) * N]
        c4 = frames[(LOOP_CYCLES - 1) * N:LOOP_CYCLES * N]
        w = (np.arange(N) / (N - 1))[:, None, None]
        out = w * c3 + (1 - w) * c4
        seam = float(np.abs(c3[-1] - c4[0]).max())
        drift = float(np.abs(c3 - c4).max())
        cm = 0.01 * SA.METRES_PER_UNIT * 100          # object units are armature units
        note = f"cycle 3 vs 4 differ by up to {drift * cm:.2f} cm, seam step {seam * cm * 10:.1f} mm"
    else:
        out = frames[first - 1:first - 1 + N]
        note = "from rest"
    path = os.path.join(cache_dir, f"{name}_{state}.pc2")
    write_pc2(path, out)
    note += f", {clamped} vertices reined in" if clamped else ""
    note += f", {guarded} vertex-frames pushed out past the knees" if guarded else ""
    note += f", {skirted} vertex-frames of skirt pushed round the legs" if skirted else ""
    # clean up: the solver is gone, the cache takes its place
    show_heavy(ob, True)
    set_cache(ob, "//" + os.path.join(CACHE_DIR, f"{name}_{state}.pc2").replace(os.sep, "/"))
    unplay(arm, tr)
    log(f"{name} {state}: {total} frames simulated in {dt:.0f} s -> {N} sprite frames ({note})")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = None
    garments, states = ORDER, [s[0] for s in SA.STATES]
    for a in argv:
        if a.startswith("garments="):
            garments = [g for g in a.split("=", 1)[1].split(",") if g]
        elif a.startswith("states="):
            states = [g for g in a.split("=", 1)[1].split(",") if g]
        elif a.endswith(".blend"):
            out = os.path.abspath(a)
    if out:
        # the caches are addressed relative to the file they are saved beside
        bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    blend_dir = os.path.dirname(bpy.data.filepath)
    cache_dir = os.path.join(blend_dir, CACHE_DIR)
    os.makedirs(cache_dir, exist_ok=True)
    sc = bpy.context.scene
    sc.gravity = (0.0, 0.0, GRAVITY)
    sc.render.fps = FPS
    keep_range = (sc.frame_start, sc.frame_end)
    # only what the cloth touches needs evaluating
    needed = {ARM_NAME, BODY} | set(GARMENTS)
    hidden = []
    for ob in bpy.data.objects:
        if ob.name not in needed and not ob.hide_viewport:
            ob.hide_viewport = True
            hidden.append(ob)
    for g in bpy.data.objects:
        if g.name in GARMENTS:
            g.hide_viewport = False
    resume = "resume" in argv
    for name in ORDER:
        if name not in garments:
            continue
        for state in states:
            if resume and baked(os.path.join(cache_dir, f"{name}_{state}.pc2"), state):
                log(f"{name} {state}: already baked")
                continue
            bake(name, state, cache_dir, blend_dir)
    for name in GARMENTS:
        ob = bpy.data.objects.get(name)
        if ob is not None and ob.modifiers.get("Cloth_Cache"):
            set_cache(ob, "//" + f"{CACHE_DIR}/{name}_idle.pc2")
    for ob in hidden:
        ob.hide_viewport = False
    sc.frame_start, sc.frame_end = keep_range
    arm = bpy.data.objects[ARM_NAME]
    for t in arm.animation_data.nla_tracks:
        t.mute = t.name != SA.NLA_TRACK
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
        log("saved", out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
