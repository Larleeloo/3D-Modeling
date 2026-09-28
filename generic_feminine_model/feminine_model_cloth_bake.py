"""
Per-action cloth simulation for the garments that hang loose - the shirt, the
pants and the cape - for every sprite state (feminine_model_sprite_actions.py).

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
solver, pointing at the idle's cache; feminine_model_sprites.py points it at the
state it renders.

Usage (after feminine_model_sprite_actions.py and feminine_model_wardrobe.py):
  blender -b generic_feminine_model.blend --factory-startup \
      --python feminine_model_cloth_bake.py -- [out.blend] [garments=Cape] [states=walk]
"""

import bpy
import math
import os
import struct
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feminine_model_sprite_actions as SA     # noqa: E402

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
    "Cape": dict(colliders=[BODY], mass=0.3, tension=15.0, bending=1.0,
                 shear=5.0, air=1.0, pin_stiffness=1.0, quality=8, dist=0.0030,
                 max_dev=0.12, guard=False),
}
ORDER = ["Pants_ClothSim", "Shirt_ClothSim", "Cape"]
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
    if name == "Shirt_ClothSim":
        ax = np.abs(x)
        body = 1.0 - 0.62 * np.array([smooth((0.73 - zz) / 0.14) for zz in z])     # yoke -> hem
        sleeve = 1.0 - 0.58 * np.array([smooth((a - 0.10) / 0.17) for a in ax])  # shoulder -> cuff
        return np.where(ax > 0.095, sleeve, body)
    if name == "Cape":
        # the collar is held; across the shoulder blades the cape rests on the
        # back (held softly, which keeps its width); below that it hangs free,
        # with the faintest pull back to its hanging shape
        top = z.max()
        return np.array([1.0 if zz > top - 0.018 else
                         0.03 + 0.97 * smooth((zz - (top - 0.10)) / 0.082) ** 1.5 for zz in z])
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


def add_collision(ob, thickness):
    m = ob.modifiers.new("Collision", 'COLLISION')
    ob.collision.thickness_outer = thickness
    ob.collision.thickness_inner = thickness * 0.5
    ob.collision.cloth_friction = 0.8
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


# ================================================================== PC2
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
        colliders.append((co, add_collision(co, 0.0025 if cn == BODY else 0.0015)))
    cl = add_cloth(ob, cfg, total)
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
    for co, m in colliders:
        co.modifiers.remove(m)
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
    for name in ORDER:
        if name not in garments:
            continue
        for state in states:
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
