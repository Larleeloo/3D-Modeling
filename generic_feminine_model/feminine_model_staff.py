"""
The magic crystal staff (../items/magic crystal staff 3d model/) for Larson's
Game: fitted to the feminine model's right fist and given its own stance -
13 game-sprite states, the battle axe's set (feminine_model_states.STAFF):

  carrying it   staff_idle (48, loops), staff_walk (28: used as a walking
                stick, planted as the left heel strikes), staff_run (20),
                staff_sprint (16), staff_crouch_idle (48), staff_crouch_walk
                (32), staff_jump (27, the first six's jump frame for frame)
  fighting      staff_attack (24): the crystal thrust out at the enemy in
                both hands - the cast;
                staff_heavy_attack (32): heaved up over the right shoulder in
                both hands and slammed down crystal-first into the ground;
                staff_spin_attack (30): a full turn on the ball of the left
                foot, the staff held across at its middle and swept round flat;
                staff_crouch_attack (24): from the crouch, the staff swept low
                across at the shins;
                staff_parry (18): thrown up level over the head, the hands
                wide, to take a blow from above;
                staff_block (30, loops): braced behind it, held across the body

What the references say (quarterstaff and staff-fighting manuals - George
Silver, Joseph Swetnam, Donald McBane - and the walking staff):
  * a long staff is carried in the leading hand at the balance of the arm,
    upright beside the body, the butt near the ground: a walker's staff;
    running, it is carried at the trail, slanted forward along the forearm;
  * to fight, both hands go on it a shoulder's width apart, the back hand
    lower; blows come from the shoulder and go round the body, and the long
    end leads; a thrust slides the staff forward through the front hand;
  * a guard holds it across the body, a high guard (the "hanging" or "high
    ward") level over the head against a blow from above.

The staff is 1.50 m long, the shaft a twisted dark wood with a purple crystal
in an iron claw at the top; the carrying fist holds it 1.00 m up from the
butt (STAFF_GRIP of feminine_model_armed.py), just below the claw, so it stands
on the ground beside her at rest with the crystal by her head. It rides a
bone of its own, staff_shaft (feminine_model_armed.STAFF_BONE: head at the
butt, along the shaft to the crystal, Z the way the crystal's broad side
faces), like the axe's and the crossbow's, keyed by every staff state: the
actions place the staff and put the hands on it (feminine_model_armed.Poser.staff).
Its material is Staff_Tex - a fixed colour, never recoloured.

How it is built: the machinery of feminine_model_armed.py (the second version
of the weapon moves) - monotone keys, swings as arcs round the shoulders,
natural arms with free grips on a round shaft, the foot model and leg IK,
springs, face poses and the cape's swing.

Usage (on the working file, after feminine_model_armed.py and
feminine_model_blade.py; can be rerun - the staff is fitted once, the states
are authored again; states= authors only those):
  blender -b generic_feminine_model.blend --factory-startup \\
      --python feminine_model_staff.py -- [out.blend] [states=staff_idle,staff_attack]
then the cloth (feminine_model_cloth_bake.py ... states=staff_idle,...) and
the pixel art (tools/restart.sh states=staff), as for the other weapons.
"""

import bpy
import math
import os
import sys
import numpy as np
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feminine_model_sprite_actions as SA     # noqa: E402
import feminine_model_moves as MV              # noqa: E402
import feminine_model_states as ST             # noqa: E402
import feminine_model_armed as AR              # noqa: E402
import feminine_model_weapons as WP            # noqa: E402

D = math.radians
two = 2 * math.pi
m = AR.m
foot, step, stance, gait = AR.foot, AR.step, AR.stance, AR.gait
State, Track, held = AR.State, AR.Track, AR.held
smooth = SA.smooth

SRC = "magic crystal staff 3d model/magic+crystal+staff+3d+model.obj"
COLLECTION = "CarryRight_E_CrystalStaff"
LENGTH = 1.50               # metres, butt to the crystal's tip
GRIP = 1.00                 # the carrying fist this far up from the butt, metres
assert abs(AR.STAFF_LENGTH - m(LENGTH)) < 1e-9 and abs(AR.STAFF_GRIP - m(GRIP)) < 1e-9


def log(*a):
    print("[staff]", *a, flush=True)


# ================================================================== the staff
def staff_rest_frame(ctx):
    """The staff as the right fist carries it at rest: butt, shaft, the
    crystal's broad side (the fist's knuckle line made square to the shaft)."""
    return AR.weapon_rest_frame(ctx, GRIP, LENGTH)


def build_staff(ctx):
    """The staff in the armature's rest space, on its own bone (once)."""
    arm = ctx.arm
    if AR.STAFF_OBJECT in bpy.data.objects and AR.STAFF_BONE in arm.data.bones:
        AR.check_weapon_bone(arm, AR.STAFF_BONE, AR.STAFF_OBJECT)
        return False
    WP.SRC["staff"] = SRC
    ob = WP.load("staff")
    P = WP.points(ob)
    # the uploaded staff stands along +Z (the crystal at the top), the crystal's
    # broad side facing +-X
    z0, z1 = P[:, 2].min(), P[:, 2].max()
    shaft = P[(P[:, 2] > z0 + 0.3 * (z1 - z0)) & (P[:, 2] < z0 + 0.6 * (z1 - z0))]
    cx, cy = float(np.median(shaft[:, 0])), float(np.median(shaft[:, 1]))
    s = LENGTH * WP.U_PER_M / (z1 - z0)
    src = WP.frame(Vector((cx, cy, z0)), Vector((0, 0, 1)), Vector((1, 0, 0)))
    butt, axis, face, L = staff_rest_frame(ctx)
    dst = WP.frame(butt, axis, face)
    WP.place(ob, dst @ Matrix.Scale(s, 4) @ src.inverted())
    WP.rename_material(ob, "Staff_Tex")
    coll = WP.collection(COLLECTION)

    class _Fr:
        pass
    fr = _Fr()
    fr.arm = arm
    WP.adopt(fr, ob, coll, AR.STAFF_OBJECT, {AR.AXE_HAND: None})
    ob.hide_render = False
    AR.ensure_weapon_bone(ctx, AR.STAFF_BONE, AR.STAFF_OBJECT, staff_rest_frame)
    log(f"crystal staff: {len(ob.data.vertices)} vertices, {LENGTH} m, on {AR.STAFF_BONE}, "
        f"the right fist {GRIP} m up the shaft")
    return True


# ================================================================== carrying it
# Positions: in the level chest frame (chest_level: +X her left, -Y ahead, +Z
# up, units) or on the ground (level). At rest the staff stands beside her
# right foot, a little ahead, the shaft leaning a few degrees forward and out,
# the fist at the height of the lower ribs; the left arm hangs free.
REST = dict(w_frame="chest_level", w_grip=(-0.185, -0.085, -0.10), w_axis=(-0.10, -0.12, 0.988),
            w_face=(-1.0, 0.0, 0.0), grip=AR.STAFF_GRIP, hand2=0.0)
# walking: the same, swung forward and back a little with the steps, the butt
# just off the ground
WALK = dict(REST, w_grip=(-0.18, -0.09, -0.09), w_axis=(-0.08, -0.22, 0.972))
# running: at the trail - held at its balance, the crystal ahead and up, the
# butt behind and low, along the right side
TRAIL = dict(w_frame="chest_level", w_grip=(-0.13, -0.03, -0.16), w_axis=(-0.03, -0.86, 0.51),
             w_face=(-1.0, 0.0, 0.0), grip=m(0.80), hand2=0.0)
# crouched: leaning on it - the butt on the ground ahead of the right foot,
# the shaft slanted back to the fist, the crystal above her head
CROUCH_PORT = dict(w_frame="chest_level", w_grip=(-0.15, -0.12, -0.09), w_axis=(-0.08, -0.30, 0.95),
                   w_face=(-1.0, 0.0, 0.0), grip=m(0.82), hand2=0.0, slide=m(-0.35))
def mage_stance(ctx, crouch=False):
    """Standing easy - the left foot a little ahead, the right back and turned
    out, the knees soft -, or crouched: the hips 15 cm down, the back leant
    over the knees. The blows start and end in it."""
    if crouch:
        S = stance(ctx, 0.075, -0.10, 6.0, -0.085, 0.10, -28.0)
        return dict(S, hips=(0.0, 0.035, 0.150, -10.0, 0.0, 16.0), spine=(12.0, -2.0, 0.0),
                    neck=(-6.0, 0.0, 0.0), head=(-12.0, 0.0, 0.0), look=1.0)
    S = stance(ctx, 0.065, -0.08, 5.0, -0.075, 0.08, -30.0)
    return dict(S, hips=(0.0, 0.01, 0.025, -10.0, 0.0, 3.0), spine=(3.0, -5.0, 0.0),
                neck=(-1.0, 0.0, 0.0), head=(-2.0, 0.0, 0.0), look=1.0,
                arm_l=(2.5, 14.0, SA.IDLE_ADDUCT, 0.0, 0.0), fist_l=0.35)



def into_guard(N, *mid, hold_from=4, release=4):
    """hand2 keys: the left hand comes onto the shaft in the first frames and
    lets go of it in the last (mid: more (frame, weight) keys)."""
    return [(0, 0.0), (hold_from, 1.0)] + list(mid) + [(N - 1 - release, 1.0), (N - 1, 0.0)]


def author_staff_idle(ctx, name="staff_idle", crouch=False):
    """At ease, leaning on the staff a little; breathing; the crystal turned
    in the fingers now and then. Crouched: low, both hands on it."""
    N = ST.frames(name)
    base = dict(mage_stance(ctx, crouch), **(CROUCH_PORT if crouch else REST))

    def extra(P, f):
        AR.breathing(P, f, N, sway=0.8)
    st = State(ctx, name, base, {}, extra)
    frames, slides, axes = st.build()
    return frames, AR.extras_for(name, N, slides), axes


def staff_carry(port, bob, swing=0.0, lag=0.10):
    """A staff carried at a gait: it rides the steps a little late, and - in
    the walk - swings forward and back with the right arm (swing, units)."""
    def carry(phi):
        P = dict(port)
        g = P["w_grip"]
        sw = swing * math.sin(two * (phi - lag) + math.pi)
        P["w_grip"] = (g[0], g[1] + sw + 0.25 * bob * math.sin(two * 2 * (phi - lag)),
                       g[2] + AR.bounce(phi, bob, lag))
        if swing:
            a = Vector(P["w_axis"])
            a = Vector((a.x, a.y + 3.0 * sw, a.z)).normalized()
            P["w_axis"] = tuple(a)
        return P
    return carry


def walking_stick(name, plant=0.5, stance=0.6, ahead=0.32, lift=0.06):
    """The walk's staff used as a walking stick: planted on the ground ahead
    as the left heel strikes (cycle phase `plant`; 0 is the right heel's
    strike), the butt staying put on the ground - in place, the ground runs
    back under her at the walk's speed - while she walks past it for `stance`
    of the cycle; then lifted and swung forward to be planted again. The fist
    rides beside the hip and follows the staff a little forward and back.
    Positions in the level ground frame (units, -Y ahead)."""
    N = ST.frames(name)
    v = ST.STATE[name]["speed"] / SA.METRES_PER_UNIT        # units a second
    D = v * N / ST.FPS * stance                             # how far the ground runs while it is planted
    y0, y1 = -ahead, -ahead + D

    def carry(phi):
        u = (phi - plant) % 1.0
        if u < stance:
            t = u / stance
            by, bz = y0 + (y1 - y0) * t, 0.0
        else:
            t = smooth((u - stance) / (1.0 - stance))
            by, bz = y1 + (y0 - y1) * t, lift * math.sin(math.pi * t)
        B = Vector((-0.21, by, bz + 0.004))
        F = Vector((-0.15, 0.0 + 0.25 * (by + ahead - D / 2), 0.65 + 0.4 * bz))
        A = F - B
        return dict(w_frame="level", w_grip=tuple(F), w_axis=tuple(A.normalized()), w_face=(-1.0, 0.0, 0.0),
                    grip=A.length, hand2=0.0)
    return carry


STAFF_GAITS = {
    "walk": gait(SA.GAITS["walk"], width=0.040, arm=10.0, yaw=5.0, counter=0.5, lean=3.0),
    "run": gait(SA.GAITS["run"], width=0.026, arm=14.0, yaw=6.0, counter=0.5, lean=11.0),
    "sprint": gait(SA.GAITS["sprint"], width=0.020, arm=18.0, yaw=7.0, counter=0.5, lean=16.0),
}


def author_staff_gait(ctx, name, g, carry):
    frames, slides, axes = AR.armed_gait(ctx, name, g, carry)
    return frames, AR.extras_for(name, ST.frames(name), slides), axes


def author_staff_crouch_walk(ctx):
    g = gait(MV.CROUCH_GAITS["crouch_walk"], width=0.06, arm=4.0, counter=0.5)
    return author_staff_gait(ctx, "staff_crouch_walk", g, staff_carry(CROUCH_PORT, 0.005))


def author_staff_jump(ctx):
    """The first six's jump with the staff in the right hand, upright beside
    her, lifted with her as she leaves the ground and set down with the landing."""
    def hold(f):
        P = dict(WALK)
        g = P["w_grip"]
        dz = AR.jump_rise(f)
        P["w_grip"] = (g[0], g[1] + 0.3 * dz, g[2] + 0.6 * dz)
        return P
    return AR.stance_jump(ctx, "staff_jump", hold)


# ================================================================== fighting
def staff_swing_state(ctx, name, base, keys, sw_keys, extra=None):
    """A blow: body keys plus the swing (sw_*: the carrying fist on the arc),
    blended in from the guard and out again by sw_w."""
    port = {k: base[k] for k in ("w_grip", "w_axis", "w_face")}

    def ex(P, f):
        if extra:
            extra(P, f)
        w = P.get("sw_w", 0.0)
        if w > 0.0:
            Q = dict(P)
            AR.apply_swing(Q)
            AR.mix_weapon(P, port, Q, smooth(w))
            P["w_frame"] = "chest_level"
        for k in [k for k in P if k.startswith("sw_")]:
            del P[k]
    keys = dict(keys)
    keys.update(sw_keys)
    st = State(ctx, name, base, keys, ex)
    frames, slides, axes = st.build()
    return frames, AR.extras_for(name, ST.frames(name), slides), axes


def author_staff_attack(ctx):
    """The cast, a thrust as with a spear: the staff is brought down level,
    the crystal forward, the right fist drawn back to the hip and the left
    hand forward on the shaft, the weight on the back foot; then the left
    foot steps in, the hips drive round and the right hand drives the shaft
    forward through the left - the crystal shot out at the enemy's chest - and
    held there a beat as the spell is let go; then back to rest."""
    name = "staff_attack"
    N = ST.frames(name)
    S0 = mage_stance(ctx)
    base = dict(S0, **REST)
    L0 = (0.065, -0.08, 5.0)
    L1 = (0.075, -0.17, 2.0)
    R0 = (-0.075, 0.08, -30.0)
    R = REST
    back = dict(w_grip=(-0.10, 0.02, -0.11), w_axis=(0.10, -0.975, 0.20), w_face=(-0.9, 0.0, -0.4))
    out = dict(w_grip=(-0.05, -0.12, -0.05), w_axis=(0.05, -0.995, 0.08), w_face=(-0.9, 0.0, -0.4))
    keys = {
        "hips": [(0, S0["hips"]), (6, (-0.01, 0.025, 0.02, -24.0, 0.5, -2.0)),
                 (10, (0.008, -0.03, 0.05, -4.0, -1.0, 7.0)), (12, (0.012, -0.045, 0.06, 2.0, -1.0, 9.0)),
                 (17, (0.012, -0.045, 0.06, 2.0, -1.0, 9.0)), (23, S0["hips"])],
        "spine": [(0, S0["spine"]), (6, (-4.0, -14.0, 0.0)), (10, (8.0, 4.0, 0.0)), (12, (10.0, 6.0, 0.0)),
                  (17, (10.0, 6.0, 0.0)), (23, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (7, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 7, 11)[1:] + [(18, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 18, 22)[1:] + [(23, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (9, foot(ctx, "r", *R0)),
                   (12, foot(ctx, "r", -0.075, 0.08, -22.0, pitch=-16.0)),
                   (17, foot(ctx, "r", -0.075, 0.08, -22.0, pitch=-14.0)), (21, foot(ctx, "r", *R0))],
        "w_grip": [(0, R["w_grip"]), (6, back["w_grip"]), (8, back["w_grip"]), (12, out["w_grip"]),
                   (17, out["w_grip"]), (23, R["w_grip"])],
        "w_axis": [(0, R["w_axis"]), (6, back["w_axis"]), (8, back["w_axis"]), (12, out["w_axis"]),
                   (17, out["w_axis"]), (23, R["w_axis"])],
        "w_face": [(0, R["w_face"]), (6, back["w_face"]), (17, out["w_face"]), (23, R["w_face"])],
        "grip": [(0, R["grip"]), (6, m(0.55)), (17, m(0.55)), (23, R["grip"])],
        "slide": [(0, m(0.10)), (6, m(0.40)), (8, m(0.40)), (12, m(0.18)), (17, m(0.18)), (23, m(0.10))],
        "hand2": into_guard(N, hold_from=5, release=3),
    }
    st = State(ctx, name, base, keys)
    frames, slides, axes = st.build()
    return frames, AR.extras_for(name, N, slides), axes


# the two-handed blows: the right fist up the shaft (grip, from the butt), the
# left a shoulder's width below it (slide); on the arc the right fist is
# sw_carry from the hands' midpoint
BLOW = dict(grip=m(0.80), slide=m(-0.40))
BLOW_CARRY = 0.0


def author_staff_heavy_attack(ctx):
    """The slam: both hands on the shaft, the staff heaved up and back over
    the right shoulder, the crystal hanging behind, the body rising and
    arching onto the back foot; a step in and everything comes down - knees
    bend, the body folds at the hips and the crystal is driven down into the
    ground in front; a beat with it there, and back to rest."""
    name = "staff_heavy_attack"
    N = ST.frames(name)
    S0 = mage_stance(ctx)
    base = dict(S0, **REST)
    L0 = (0.065, -0.08, 5.0)
    L1 = (0.07, -0.17, 0.0)
    R0 = (-0.075, 0.08, -30.0)
    keys = {
        "hips": [(0, S0["hips"]), (6, (-0.01, 0.02, 0.01, -14.0, 1.0, -2.0)),
                 (11, (-0.012, 0.03, -0.004, -10.0, 1.0, -6.0)), (13, (-0.012, 0.03, -0.004, -10.0, 1.0, -6.0)),
                 (15, (0.0, -0.02, 0.04, -5.0, 0.0, 4.0)), (17, (0.005, -0.05, 0.10, -1.0, 0.0, 16.0)),
                 (18, (0.006, -0.055, 0.11, 0.0, 0.0, 18.0)),
                 (24, (0.006, -0.055, 0.105, 0.0, 0.0, 17.0)), (27, (0.0, -0.035, 0.08, -4.0, 0.0, 11.0)),
                 (31, S0["hips"])],
        "spine": [(0, S0["spine"]), (6, (-6.0, -6.0, 0.0)), (11, (-12.0, -4.0, 0.0)), (13, (-12.0, -4.0, 0.0)),
                  (15, (2.0, -2.0, 0.0)), (17, (20.0, 0.0, 0.0)), (18, (24.0, 0.0, 0.0)), (24, (23.0, 0.0, 0.0)),
                  (27, (14.0, -2.0, 0.0)), (31, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (11, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 11, 16, height=0.035)[1:] + [(25, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 25, 30)[1:] + [(31, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (9, foot(ctx, "r", -0.075, 0.08, -30.0, pitch=-8.0)),
                   (13, foot(ctx, "r", -0.075, 0.08, -30.0, pitch=-8.0)),
                   (18, foot(ctx, "r", -0.075, 0.08, -22.0, pitch=-24.0)),
                   (24, foot(ctx, "r", -0.075, 0.08, -22.0, pitch=-22.0)), (29, foot(ctx, "r", *R0))],
        "grip": [(0, REST["grip"]), (5, BLOW["grip"]), (27, BLOW["grip"]), (31, REST["grip"])],
        "slide": BLOW["slide"],
        "hand2": into_guard(N),
    }
    sw = {
        "sw_w": [(0, 0.0), (5, 1.0), (27, 1.0), (31, 0.0)],
        "sw_theta": [(0, 60.0), (5, 45.0), (8, 25.0), (11, 15.0), (13, 15.0), (15, 60.0), (16, 95.0),
                     (17, 118.0), (18, 124.0), (24, 126.0), (27, 112.0), (31, 90.0)],
        "sw_cock": [(0, 40.0), (5, 125.0), (8, 140.0), (11, 150.0), (13, 150.0), (15, 100.0), (16, 45.0),
                    (17, 8.0), (18, 4.0), (24, 0.0), (27, 10.0), (31, 20.0)],
        "sw_r": [(0, m(0.26)), (8, m(0.29)), (13, m(0.29)), (16, m(0.31)), (18, m(0.31)), (24, m(0.30)),
                 (31, m(0.26))],
        "sw_tilt": [(0, 20.0), (8, 10.0), (24, 10.0), (31, 20.0)],
        "sw_carry": BLOW_CARRY,
    }
    return staff_swing_state(ctx, name, base, keys, sw)


def author_staff_spin_attack(ctx):
    """The spin: both hands on the middle of the staff, wound up to the right,
    the weight onto the left foot and a full turn on its ball, the right foot
    carried round off the ground, the staff swept round flat at waist height,
    the body leaning back against its pull; the turn ends with the staff
    sweeping on across to the left, the right foot down, and back to rest."""
    name = "staff_spin_attack"
    N = ST.frames(name)
    S0 = mage_stance(ctx)
    base = dict(S0, **REST)
    base["feet_world"] = True
    base["look"] = 0.0
    L0 = (0.065, -0.08, 5.0)
    R0 = (-0.075, 0.08, -30.0)
    spin_k = [(0, 0.0), (6, -50.0), (8, -35.0), (11, 30.0), (14, 120.0), (17, 215.0), (20, 305.0), (22, 352.0),
              (23, 360.0), (29, 360.0)]
    keys = {
        "spin": spin_k,
        "hips": [(0, S0["hips"]), (6, (-0.02, 0.012, 0.035, -12.0, 2.0, 3.0)),
                 (9, (0.04, -0.05, 0.05, -12.0, -3.0, -2.0)), (21, (0.045, -0.055, 0.05, -12.0, -3.0, -3.0)),
                 (25, (0.01, 0.0, 0.045, -12.0, 0.0, 2.0)), (29, S0["hips"])],
        "spine": [(0, S0["spine"]), (6, (2.0, -24.0, 0.0)), (9, (-4.0, 6.0, 0.0)), (20, (-6.0, 10.0, 0.0)),
                  (24, (6.0, 28.0, 0.0)), (29, S0["spine"])],
        "head": [(0, (-2.0, 0.0, 0.0)), (6, (-2.0, 18.0, 0.0)), (10, (-4.0, 22.0, 0.0)), (20, (-4.0, 22.0, 0.0)),
                 (25, (-2.0, -10.0, 0.0)), (29, (-2.0, 0.0, 0.0))],
        "grip": [(0, REST["grip"]), (5, m(0.96)), (25, m(0.96)), (29, REST["grip"])],
        "slide": m(-0.36),
        "hand2": into_guard(N),
    }
    T = Track(N, False, spin=spin_k)
    sw = {
        "sw_w": [(0, 0.0), (5, 1.0), (25, 1.0), (29, 0.0)],
        "sw_theta": [(0, 60.0), (6, 15.0), (9, 55.0), (20, 70.0), (23, 120.0), (25, 165.0), (29, 120.0)],
        "sw_cock": [(0, 10.0), (6, 40.0), (9, 10.0), (20, 5.0), (23, 0.0), (25, -10.0), (29, 0.0)],
        "sw_r": [(0, m(0.26)), (6, m(0.25)), (9, m(0.26)), (20, m(0.26)), (23, m(0.23)), (25, m(0.22)),
                 (29, m(0.26))],
        "sw_cone": [(0, 35.0), (6, 30.0), (9, 26.0), (22, 26.0), (25, 30.0), (29, 35.0)],
    }

    def extra(P, f):
        AR.spin_feet(ctx, P, f, T("spin", f), L0, R0, 23)
    return staff_swing_state(ctx, name, base, keys, sw, extra)


def author_staff_crouch_attack(ctx):
    """From the crouch, a low sweep at the shins: the staff drawn back low on
    the right, the body coiled; the hips unwind, the left foot steps out and
    the crystal end sweeps flat across in front and on round past the left
    side, the whole body turning after it; then gathered back into the crouch."""
    name = "staff_crouch_attack"
    S0 = mage_stance(ctx, crouch=True)
    base = dict(S0, **CROUCH_PORT)
    L0 = (0.075, -0.10, 6.0)
    L1 = (0.12, -0.14, 30.0)
    R0 = (-0.085, 0.10, -28.0)
    keys = {
        "hips": [(0, S0["hips"]), (5, (-0.015, 0.04, 0.16, -36.0, 1.5, 14.0)), (9, (0.01, 0.0, 0.17, 5.0, -1.0, 18.0)),
                 (12, (0.03, -0.02, 0.175, 28.0, -2.5, 20.0)), (16, (0.035, -0.02, 0.175, 40.0, -3.0, 20.0)),
                 (18, (0.033, -0.02, 0.172, 38.0, -3.0, 19.0)), (23, S0["hips"])],
        "spine": [(0, S0["spine"]), (5, (10.0, -24.0, 0.0)), (9, (16.0, 4.0, 0.0)), (12, (18.0, 22.0, -3.0)),
                  (16, (20.0, 32.0, -4.0)), (18, (19.0, 30.0, -4.0)), (23, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (5, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 5, 9, height=0.025)[1:] + [(18, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 18, 22, height=0.02)[1:] + [(23, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (8, foot(ctx, "r", *R0)),
                   (12, foot(ctx, "r", -0.085, 0.10, -10.0, pitch=-26.0)),
                   (18, foot(ctx, "r", -0.085, 0.10, -6.0, pitch=-28.0)), (22, foot(ctx, "r", *R0))],
        "look": [(0, 1.0), (9, 0.85), (16, 0.55), (23, 1.0)],
        "grip": [(0, CROUCH_PORT["grip"]), (5, BLOW["grip"]), (19, BLOW["grip"]), (23, CROUCH_PORT["grip"])],
        "slide": BLOW["slide"],
        "hand2": into_guard(ST.frames(name), hold_from=4, release=3),
    }
    sw = {
        "sw_w": [(0, 0.0), (3, 1.0), (19, 1.0), (23, 0.0)],
        "sw_theta": [(0, 100.0), (5, 15.0), (8, 65.0), (10, 105.0), (13, 160.0), (16, 200.0), (18, 206.0),
                     (23, 140.0)],
        "sw_cock": [(0, 0.0), (5, 30.0), (8, 20.0), (10, 0.0), (13, -10.0), (16, -14.0), (18, -14.0), (23, 0.0)],
        "sw_r": [(0, m(0.26)), (5, m(0.27)), (10, m(0.30)), (16, m(0.29)), (23, m(0.26))],
        "sw_cone": [(0, 40.0), (5, 40.0), (10, 52.0), (16, 48.0), (23, 40.0)],
        "sw_carry": BLOW_CARRY,
    }
    return staff_swing_state(ctx, name, base, keys, sw)


# the high guard: level over the head, across, the crystal out to the right,
# the hands wide
HIGH = dict(w_frame="chest_level", w_grip=(-0.11, -0.11, 0.25), w_axis=(-1.0, -0.05, 0.04),
            w_face=(0.0, -0.4, 1.0), grip=m(0.95), slide=m(-0.55))


def author_staff_parry(ctx):
    """The staff thrown up level above the head, the hands wide on it, to take
    a blow coming down; the knees give with it and the right foot goes back
    half a step; a shove up and forward, and down to rest."""
    name = "staff_parry"
    N = ST.frames(name)
    S0 = mage_stance(ctx)
    base = dict(S0, **REST)
    R0 = (-0.075, 0.08, -30.0)
    R1 = (-0.08, 0.125, -32.0)
    hi = HIGH
    hit = dict(hi, w_grip=(-0.11, -0.10, 0.225))
    shove = dict(hi, w_grip=(-0.11, -0.14, 0.26))
    g0 = REST
    keys = {
        "hips": [(0, S0["hips"]), (3, (0.0, 0.02, 0.03, -10.0, 0.0, 1.0)), (5, (0.0, 0.03, 0.06, -10.0, 0.0, 3.0)),
                 (9, (0.0, 0.0, 0.04, -12.0, 0.0, 6.0)), (17, S0["hips"])],
        "spine": [(0, S0["spine"]), (3, (-4.0, -4.0, 0.0)), (5, (2.0, -4.0, 0.0)), (9, (6.0, -6.0, 0.0)),
                  (17, S0["spine"])],
        "head": [(0, (-2.0, 0.0, 0.0)), (3, (-12.0, 0.0, 0.0)), (9, (-8.0, 0.0, 0.0)), (17, (-2.0, 0.0, 0.0))],
        "foot_r": [(0, foot(ctx, "r", *R0))] + step(ctx, "r", R0, R1, 1, 5, height=0.02)[1:]
                  + [(11, foot(ctx, "r", *R1))] + step(ctx, "r", R1, R0, 11, 16, height=0.02)[1:]
                  + [(17, foot(ctx, "r", *R0))],
        "w_grip": [(0, g0["w_grip"]), (3, hi["w_grip"]), (5, hit["w_grip"]), (6, hit["w_grip"]),
                   (9, shove["w_grip"]), (11, hi["w_grip"]), (17, g0["w_grip"])],
        "w_axis": [(0, g0["w_axis"]), (2, (-0.7, -0.3, 0.65)), (3, hi["w_axis"]), (11, hi["w_axis"]),
                   (14, (-0.6, -0.3, 0.75)), (17, g0["w_axis"])],
        "w_face": [(0, g0["w_face"]), (3, hi["w_face"]), (11, hi["w_face"]), (17, g0["w_face"])],
        "grip": [(0, g0["grip"]), (3, hi["grip"]), (11, hi["grip"]), (17, g0["grip"])],
        "slide": hi["slide"],
        "hand2": [(0, 0.0), (3, 1.0), (12, 1.0), (16, 0.0)],
    }
    st = State(ctx, name, base, keys)
    frames, slides, axes = st.build()
    return frames, AR.extras_for(name, N, slides), axes


def author_staff_block(ctx):
    """Braced behind the staff: held out across the body, nearly upright, the
    butt low on the left and the crystal high on the right, the hands wide, a
    wide low stance with the left foot forward; breathing, the weight settling."""
    name = "staff_block"
    N = ST.frames(name)
    S = stance(ctx, 0.075, -0.10, 6.0, -0.09, 0.09, -35.0)
    base = dict(S, hips=(0.0, 0.015, 0.06, -14.0, 0.0, 7.0), spine=(6.0, -4.0, 0.0), neck=(-2.0, 0.0, 0.0),
                head=(-6.0, 0.0, 0.0), look=1.0, w_frame="chest_level", w_grip=(-0.08, -0.17, 0.01),
                w_axis=(-0.75, -0.12, 0.65), w_face=(0.0, -1.0, 0.0), grip=m(0.95), slide=m(-0.50),
                hand2=1.0)

    def extra(P, f):
        AR.breathing(P, f, N, amp=1.2, sway=0.6)
    st = State(ctx, name, base, {}, extra)
    frames, slides, axes = st.build()
    return frames, AR.extras_for(name, N, slides), axes


AUTHORS = {
    "staff_idle": author_staff_idle,
    "staff_crouch_idle": lambda ctx: author_staff_idle(ctx, "staff_crouch_idle", crouch=True),
    "staff_walk": lambda ctx: author_staff_gait(ctx, "staff_walk", STAFF_GAITS["walk"], walking_stick("staff_walk")),
    "staff_run": lambda ctx: author_staff_gait(ctx, "staff_run", STAFF_GAITS["run"], staff_carry(TRAIL, 0.010)),
    "staff_sprint": lambda ctx: author_staff_gait(ctx, "staff_sprint", STAFF_GAITS["sprint"],
                                                  staff_carry(TRAIL, 0.012)),
    "staff_crouch_walk": author_staff_crouch_walk,
    "staff_jump": author_staff_jump,
    "staff_attack": author_staff_attack,
    "staff_heavy_attack": author_staff_heavy_attack,
    "staff_spin_attack": author_staff_spin_attack,
    "staff_crouch_attack": author_staff_crouch_attack,
    "staff_parry": author_staff_parry,
    "staff_block": author_staff_block,
}

AR.FACE.update({
    "staff_attack": MV.face_strike(0.5, 0.7), "staff_heavy_attack": MV.face_strike(0.55, 0.8),
    "staff_spin_attack": MV.face_strike(0.5, 0.6), "staff_crouch_attack": MV.face_strike(0.5),
    "staff_parry": MV.face_guard, "staff_block": MV.face_guard, "staff_jump": MV.face_jump,
})


# ================================================================== main
def run(states=None, out=None):
    arm = bpy.data.objects[SA.ARM_NAME]
    mesh = bpy.data.objects[SA.MESH_NAME]
    ctx, hidden = AR.setup(arm, mesh)
    build_staff(ctx)
    specs = SA.spring_specs(arm)
    acts = {}
    for name in ST.STAFF:
        if states and name not in states:
            continue
        frames, extras, axes = AUTHORS[name](ctx)
        acts[name] = AR.write(ctx, name, frames, extras, axes, specs)
    SA.build_timeline(arm, bpy.context.scene, acts)
    for ob in hidden:
        ob.hide_viewport = False
    bpy.context.scene.frame_set(1)
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)
    return acts


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    states, out = None, None
    for a in argv:
        if a.startswith("states="):
            states = [s for s in a.split("=", 1)[1].split(",") if s]
        elif a.endswith(".blend"):
            out = a
    run(states, out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
