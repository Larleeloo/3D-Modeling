"""
The wand, the mace and the dagger for Larson's Game: three one-handed weapons
modelled here (there are no source files for them), fitted to the masculine
model's right fist - skinned to it, like the sword - each with a stance of its
own of 13 game-sprite states, the battle axe's and the crystal staff's set
(masculine_model_states.WAND, MACE, DAGGER):

  the wand    30 cm (a foot) of carved wood: a dark handle with three carved
              rings and a knob, a lighter shaft tapering to a pale tip. Its
              blows are casts - it is pointed and flicked, never swung into
              anything: the cast (wand_attack: drawn back by the ear and
              flicked out at the enemy, held as the spell flies), the great
              cast (wand_heavy_attack: drawn round over the head and thrust out
              with both hands), a casting turn (wand_spin_attack), a flick from
              the crouch (wand_crouch_attack), a ward swept up before the face
              (wand_parry) and a ward held (wand_block)
  the mace    63 cm: a big flanged iron head (six flanges and a point, 20 cm
              across), an ash haft, a leather-wrapped grip and an iron knob.
              Its blows: an overhand smash (mace_attack), a two-handed smash
              into the ground (mace_heavy_attack), a spin with it flung out
              flat (mace_spin_attack), a low sweep at the knees
              (mace_crouch_attack), a parry with the haft over the head
              (mace_parry) and the haft held across in both hands (mace_block)
  the dagger  40 cm: a double-edged steel blade, an iron guard and pommel, a
              leather-wrapped grip, held point up out of the fist. A knife
              fighter's moves, in a lower stance with the left hand up as a
              guard: a quick thrust (dagger_attack), a slash and a lunging
              thrust (dagger_heavy_attack), a spinning slash
              (dagger_spin_attack), a rising stab from the crouch
              (dagger_crouch_attack), a parry and a guard (dagger_parry,
              dagger_block)

Each carries on the move as such a thing is carried: the wand pointed ahead
and down like a pen, the mace hanging forward in the hand at a walk and over
the shoulder at a run, the dagger point down by the thigh.

Materials, each its own colour group in the pixel art (fixed colours; Larson's
Game recolours them by tier - masculine_model_pixel_passes.CHANNEL):
  Wand_Wood, Wand_Grip, Wand_Tip; Mace_Head, Mace_Haft, Mace_Grip;
  Dagger_Blade, Dagger_Hilt, Dagger_Grip.

How it is built: the machinery of masculine_model_armed.py (the second version
of the weapon moves) - monotone keys, swings as arcs round the shoulder,
natural arms (the fist takes a round grip from whichever side bends the wrist
least), the foot model and leg IK, springs, face poses and the cape's swing -
whose Poser has the one-handed weapons (Poser.one_hand: the right fist on the
grip, the left hand on the haft for the mace's two-handed blows).

Usage (on the working file, after masculine_model_staff.py; can be rerun - the
weapons are built again, the states authored again; states= authors only
those, weapons= builds only those):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_one_handed.py -- [out.blend] [states=wand_idle,mace_attack]
then the cloth (masculine_model_cloth_bake.py ... states=wand_idle,...) and
the pixel art (tools/restart.sh states=wand,mace,dagger), as for the other
weapons, and the pickup icons (masculine_model_sprites.py ... icon
icons=wand,mace,dagger).
"""

import bpy
import bmesh
import math
import os
import sys
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_sprite_actions as SA     # noqa: E402
import masculine_model_moves as MV              # noqa: E402
import masculine_model_states as ST             # noqa: E402
import masculine_model_armed as AR              # noqa: E402
import masculine_model_weapons as WP            # noqa: E402
import feminine_model_wardrobe as W             # noqa: E402  (her wardrobe's materials; on the path from ST)

D = math.radians
two = 2 * math.pi
m = AR.m
foot, step, stance = AR.foot, AR.step, AR.stance
State, Track, gait = AR.State, AR.Track, AR.gait
smooth = SA.smooth
rot = SA.rot

# what is built: object, collection, material names
WEAPONS = {
    "wand": dict(object="Wand", collection="CarryRight_F_Wand"),
    "mace": dict(object="Mace", collection="CarryRight_G_Mace"),
    "dagger": dict(object="Dagger", collection="CarryRight_H_Dagger"),
}
assert set(WEAPONS) == set(AR.ONE_HANDED)


def log(*a):
    print("[one-handed]", *a, flush=True)


def unit(*v):
    return tuple(Vector(v).normalized())


def edge(axis, toward):
    """A face (the way an edge, or the knuckles, point) square to `axis`, as
    near `toward` as that allows."""
    a = Vector(axis).normalized()
    t = Vector(toward)
    f = t - a * t.dot(a)
    if f.length < 1e-6:
        f = Vector((-1.0, 0.0, 0.0)) - a * (-a.x)
    return tuple(f.normalized())


# ================================================================== the models
class Mesh:
    """Vertices and faces, each face with a material index; metres, the
    weapon's own frame: the butt at the origin, its axis +Z (towards the
    head or the point), +X the way its edge (the fist's knuckles) faces."""

    def __init__(self):
        self.v, self.f, self.m = [], [], []

    def verts(self, pts):
        i0 = len(self.v)
        self.v.extend(tuple(p) for p in pts)
        return list(range(i0, i0 + len(pts)))

    def face(self, idx, mat):
        self.f.append(tuple(idx))
        self.m.append(mat)

    def lathe(self, prof, n=16, wobble=None):
        """A surface of revolution about +Z through prof = [(z, r, mat)]: the band
        from each ring to the next in that ring's material; both ends closed.
        wobble(z, angle) -> a factor on the radius (a hand-carved shaft)."""
        rings = []
        for z, r, _ in prof:
            pts = []
            for i in range(n):
                a = two * i / n
                rr = max(r, 1e-5) * (wobble(z, a) if wobble else 1.0)
                pts.append((rr * math.cos(a), rr * math.sin(a), z))
            rings.append(self.verts(pts))
        for k in range(len(prof) - 1):
            a, b = rings[k], rings[k + 1]
            for i in range(n):
                j = (i + 1) % n
                self.face((a[i], a[j], b[j], b[i]), prof[k][2])
        c0 = self.verts([(0.0, 0.0, prof[0][0])])[0]
        c1 = self.verts([(0.0, 0.0, prof[-1][0])])[0]
        for i in range(n):
            j = (i + 1) % n
            self.face((c0, rings[0][j], rings[0][i]), prof[0][2])
            self.face((c1, rings[-1][i], rings[-1][j]), prof[-2][2])

    def sections(self, secs, mat, tip=None):
        """A solid through closed cross-sections (lists of points, all of the
        same length), with an optional point `tip` after the last."""
        rings = [self.verts(s) for s in secs]
        n = len(secs[0])
        for a, b in zip(rings, rings[1:]):
            for i in range(n):
                j = (i + 1) % n
                self.face((a[i], a[j], b[j], b[i]), mat)
        self.face(list(reversed(rings[0])), mat)
        if tip is None:
            self.face(rings[-1], mat)
        else:
            t = self.verts([tip])[0]
            for i in range(n):
                self.face((rings[-1][i], rings[-1][(i + 1) % n], t), mat)

    def plate(self, outline, normal, thick, mat):
        """A flat plate `thick` thick round a closed outline (points in its middle plane)."""
        nrm = Vector(normal).normalized() * (thick * 0.5)
        a = self.verts([Vector(p) - nrm for p in outline])
        b = self.verts([Vector(p) + nrm for p in outline])
        n = len(outline)
        self.face(list(reversed(a)), mat)
        self.face(b, mat)
        for i in range(n):
            j = (i + 1) % n
            self.face((a[i], a[j], b[j], b[i]), mat)

    def tube(self, path, radii, mat, n=10, up=(0.0, 1.0, 0.0)):
        """A tube along a path of points, its radius per point; ends closed."""
        P = [Vector(p) for p in path]
        secs = []
        for k, p in enumerate(P):
            t = (P[min(k + 1, len(P) - 1)] - P[max(k - 1, 0)]).normalized()
            u = Vector(up) - t * t.dot(Vector(up))
            u = u.normalized() if u.length > 1e-6 else t.orthogonal().normalized()
            w = t.cross(u)
            r = radii[k]
            secs.append([p + (u * math.cos(two * i / n) + w * math.sin(two * i / n)) * r for i in range(n)])
        self.sections(secs, mat)


def wand_mesh():
    """30 cm of carved wood: a knob, a dark handle with three carved rings and
    a collar, the shaft tapering from it - turned a little unevenly, as a
    hand-carved one is - to a rounded pale tip. Thicker than a real wand
    (3 cm at the handle), so it reads at 128 pixels."""
    M = Mesh()
    GRIP, WOOD, TIP = 0, 1, 2
    prof = [(0.0, 0.004, GRIP), (0.004, 0.012, GRIP), (0.010, 0.0165, GRIP), (0.018, 0.0165, GRIP),
            (0.024, 0.0135, GRIP)]
    z = 0.024
    for zc in (0.045, 0.075, 0.105):          # the carved rings
        prof += [(zc - 0.008, 0.0140, GRIP), (zc - 0.004, 0.0160, GRIP), (zc + 0.004, 0.0160, GRIP),
                 (zc + 0.008, 0.0140, GRIP)]
    prof += [(0.122, 0.0140, GRIP), (0.126, 0.0165, GRIP), (0.134, 0.0165, GRIP), (0.138, 0.0120, WOOD)]
    # the shaft: tapering, with two knots
    for k in range(1, 15):
        zz = 0.138 + (0.282 - 0.138) * k / 14
        r = 0.0120 + (0.0068 - 0.0120) * (k / 14) ** 0.85
        for zk in (0.175, 0.235):
            r += 0.0018 * math.exp(-((zz - zk) / 0.008) ** 2)
        prof.append((zz, r, WOOD if zz < 0.278 else TIP))
    prof += [(0.288, 0.0066, TIP), (0.294, 0.0056, TIP), (0.298, 0.0035, TIP), (0.300, 0.0005, TIP)]

    def wobble(zz, a):
        if zz < 0.138:
            return 1.0
        return 1.0 + 0.06 * math.sin(3 * a + 40.0 * zz) + 0.03 * math.sin(5 * a - 70.0 * zz)
    M.lathe(prof, n=14, wobble=wobble)
    return M, ["Wand_Grip", "Wand_Wood", "Wand_Tip"]


def mace_mesh():
    """63 cm: an iron knob, a leather-wrapped grip, an iron ring, the ash haft,
    an iron socket and the head - six flanges round a core, each a pointed
    blade of iron, and a point on top. The head 20 cm across and 21 cm from
    the socket to the point, bigger than a real one's (11 cm across) so that
    it reads as a mace's at 128 pixels; it grows down the haft no further than
    the left hand's highest grip (mace_block's, 36 cm up), the grip and the
    length as they were, so the moves are unchanged."""
    M = Mesh()
    HEAD, HAFT, GRIP = 0, 1, 2
    prof = [(0.0, 0.006, HEAD), (0.006, 0.019, HEAD), (0.016, 0.023, HEAD), (0.026, 0.019, HEAD),
            (0.032, 0.0150, GRIP)]
    # the grip's wrap: ridges
    for k in range(9):
        zz = 0.036 + k * 0.015
        prof += [(zz, 0.0165, GRIP), (zz + 0.0075, 0.0155, GRIP)]
    prof += [(0.172, 0.0160, HEAD), (0.176, 0.0205, HEAD), (0.188, 0.0205, HEAD), (0.192, 0.0145, HAFT),
             (0.330, 0.0140, HAFT), (0.416, 0.0150, HAFT), (0.420, 0.0215, HEAD), (0.440, 0.0340, HEAD),
             (0.452, 0.0360, HEAD), (0.574, 0.0360, HEAD), (0.588, 0.0320, HEAD), (0.606, 0.0180, HEAD),
             (0.630, 0.0020, HEAD)]
    M.lathe(prof, n=16)
    # the flanges: pointed lozenges standing out from the core
    zb = 0.432
    outline_rz = [(0.030, 0.000), (0.055, 0.008), (0.086, 0.039), (0.098, 0.076), (0.093, 0.118),
                  (0.076, 0.147), (0.052, 0.162), (0.030, 0.168)]
    for k in range(6):
        a = two * k / 6 + two / 12
        rad = Vector((math.cos(a), math.sin(a), 0.0))
        tan = Vector((-math.sin(a), math.cos(a), 0.0))
        pts = [rad * r + Vector((0.0, 0.0, zb + z)) for r, z in outline_rz]
        M.plate(pts, tan, 0.016, HEAD)
    return M, ["Mace_Head", "Mace_Haft", "Mace_Grip"]


def dagger_mesh():
    """40 cm: an iron pommel, a leather-wrapped grip, an iron cross-guard with
    its ends turned towards the blade, and a double-edged steel blade of
    diamond section, 4.4 cm wide at the guard, its edges along +-X."""
    M = Mesh()
    BLADE, HILT, GRIP = 0, 1, 2
    prof = [(0.0, 0.004, HILT), (0.005, 0.015, HILT), (0.014, 0.0195, HILT), (0.024, 0.0170, HILT),
            (0.030, 0.0115, GRIP)]
    for k in range(6):
        zz = 0.034 + k * 0.0135
        bulge = 0.0125 + 0.0015 * math.sin(math.pi * k / 5)
        prof += [(zz, bulge, GRIP), (zz + 0.0068, bulge - 0.0010, GRIP)]
    prof += [(0.116, 0.0120, GRIP), (0.118, 0.0125, HILT), (0.140, 0.0120, HILT), (0.142, 0.0060, HILT)]
    M.lathe(prof, n=12)
    # the guard: a bar across the edges, its ends curved up towards the blade
    path, radii = [], []
    for k in range(17):
        s = -1.0 + 2.0 * k / 16
        x = 0.058 * s
        path.append((x, 0.0, 0.128 + 0.012 * abs(s) ** 3))
        radii.append(0.0075 + 0.0035 * abs(s) ** 4)
    M.tube(path, radii, HILT, n=10)
    # the blade: diamond sections, a ridge down the middle of each face
    secs = []
    z0, z1 = 0.136, 0.400
    for k in range(13):
        t = k / 12
        zz = z0 + (z1 - z0) * t * 0.97
        w = 0.022 * (1.0 - t ** 1.6) + 0.0012
        th = 0.0050 * (1.0 - 0.6 * t) + 0.0008
        secs.append([(w, 0.0, zz), (0.0, th, zz), (-w, 0.0, zz), (0.0, -th, zz)])
    M.sections(secs, BLADE, tip=(0.0, 0.0, z1))
    return M, ["Dagger_Blade", "Dagger_Hilt", "Dagger_Grip"]


MESHES = {"wand": wand_mesh, "mace": mace_mesh, "dagger": dagger_mesh}


def materials():
    """The weapons' materials (feminine_model_wardrobe.material): fixed colours."""
    mat = W.material
    return {
        "Wand_Wood": mat("Wand_Wood", (0.30, 0.165, 0.075), 0.55, bump=0.12, pattern="wood",
                         color2=(0.21, 0.11, 0.045)),
        "Wand_Grip": mat("Wand_Grip", (0.11, 0.055, 0.025), 0.45, bump=0.10, pattern="wood",
                         color2=(0.075, 0.037, 0.017)),
        "Wand_Tip": mat("Wand_Tip", (0.66, 0.53, 0.34), 0.5),
        "Mace_Head": mat("Mace_Head", (0.40, 0.40, 0.42), 0.34, metal=1.0, bump=0.05, pattern="noise",
                         color2=(0.28, 0.28, 0.30)),
        "Mace_Haft": mat("Mace_Haft", (0.40, 0.25, 0.12), 0.6, bump=0.12, pattern="wood",
                         color2=(0.30, 0.18, 0.08)),
        "Mace_Grip": mat("Mace_Grip", (0.085, 0.042, 0.020), 0.55, bump=0.3, pattern="weave",
                         color2=(0.060, 0.030, 0.015)),
        "Dagger_Blade": mat("Dagger_Blade", (0.86, 0.87, 0.90), 0.16, metal=1.0),
        "Dagger_Hilt": mat("Dagger_Hilt", (0.36, 0.36, 0.38), 0.32, metal=1.0),
        "Dagger_Grip": mat("Dagger_Grip", (0.10, 0.05, 0.025), 0.55, bump=0.3, pattern="weave",
                           color2=(0.07, 0.035, 0.02)),
    }


def build_weapon(ctx, key, mats):
    """The weapon `key` in the right fist, in the armature's rest space,
    skinned 100 % to the fist (rebuilt if it is there)."""
    spec = WEAPONS[key]
    length, grip = AR.ONE_HANDED[key]
    M, names = MESHES[key]()
    me = bpy.data.meshes.new(spec["object"])
    me.from_pydata(M.v, [], M.f)
    me.update()
    for n in names:
        me.materials.append(mats[n])
    for p, mi in zip(me.polygons, M.m):
        p.material_index = mi
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(spec["object"], me)
    bpy.context.scene.collection.objects.link(ob)
    # into the fist's frame: the butt `grip` below the grip centre, the axis
    # along the fist's grip axis, the edge towards the knuckles
    butt, axis, face, L = AR.weapon_rest_frame(ctx, grip, length)
    src = WP.frame(Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0)), Vector((1.0, 0.0, 0.0)))
    dst = WP.frame(butt, axis, face)
    WP.place(ob, dst @ Matrix.Scale(WP.U_PER_M, 4) @ src.inverted())
    coll = WP.collection(spec["collection"])

    class _Fr:
        pass
    fr = _Fr()
    fr.arm = ctx.arm
    WP.adopt(fr, ob, coll, spec["object"], {AR.AXE_HAND: None})
    # sharp where it is meant to be: the blade's edges, the flanges, the rings
    for p in me.polygons:
        p.use_smooth = key == "wand" or p.material_index == (2 if key == "mace" else 1 if key == "dagger" else 0)
    ob.hide_render = False
    log(f"{key}: {len(me.vertices)} vertices, {length} m, the right fist {grip} m up from the butt")
    return ob


# ================================================================== stances
REST_ARM_L = (2.5, 14.0, SA.IDLE_ADDUCT, 0.0, 0.0)


def light_stance(ctx, crouch=False):
    """The one-handed fighter's stance - the sword's: the left foot a little
    ahead, the right back and turned out, the knees soft, the left arm easy at
    the side (crouched: the hips 15 cm down, the back leant over the knees)."""
    if crouch:
        S = stance(ctx, 0.075, -0.09, 8.0, -0.085, 0.085, -28.0)
        return dict(S, hips=(0.0, 0.035, 0.150, -8.0, 0.0, 14.0), spine=(12.0, -2.0, 0.0),
                    neck=(-6.0, 0.0, 0.0), head=(-12.0, 0.0, 0.0), look=1.0,
                    arm_l=(-14.0, 40.0, 74.0, 0.0, 0.0), fist_l=0.45)
    S = stance(ctx, 0.062, -0.06, 8.0, -0.07, 0.05, -24.0)
    return dict(S, hips=(0.0, 0.006, 0.012, -9.0, 0.0, 2.0), spine=(2.0, -3.0, 0.0),
                neck=(-1.0, 0.0, 0.0), head=(-1.5, 0.0, 0.0), look=1.0, arm_l=REST_ARM_L, fist_l=0.35)


def knife_stance(ctx, crouch=False):
    """The knife fighter's: lower and wider, the weight on the balls of the
    feet, the left hand up and forward, open - the guard that keeps a blade
    off; crouched, lower still."""
    if crouch:
        S = stance(ctx, 0.08, -0.10, 10.0, -0.09, 0.09, -30.0)
        return dict(S, hips=(0.0, 0.035, 0.160, -10.0, 0.0, 16.0), spine=(14.0, -3.0, 0.0),
                    neck=(-7.0, 0.0, 0.0), head=(-13.0, 0.0, 0.0), look=1.0,
                    arm_l=(-30.0, 62.0, 70.0, 0.0, 4.0), fist_l=0.15)
    S = stance(ctx, 0.075, -0.09, 10.0, -0.085, 0.08, -30.0)
    return dict(S, hips=(0.0, 0.012, 0.045, -12.0, 0.0, 7.0), spine=(5.0, -4.0, 0.0),
                neck=(-2.0, 0.0, 0.0), head=(-4.0, 0.0, 0.0), look=1.0,
                arm_l=(-38.0, 78.0, 66.0, 0.0, 5.0), fist_l=0.15)


def hold(port, **kw):
    P = dict(port)
    P.update(kw)
    return P


# ================================================================== shared moves
def one_hand_idle(ctx, name, base, sway=0.8, circle=(6.0, 5.0)):
    """At ease, the weapon in hand: breathing, the weight drifting, the tip
    making a slow small circle as the wrist turns, a glance round."""
    N = ST.frames(name)

    def extra(P, f):
        AR.breathing(P, f, N, sway=sway)
        t = two * f / N
        a = Vector(P["w_axis"])
        a = rot('Z', circle[0] * math.sin(2 * t)) @ (rot('X', circle[1] * math.cos(2 * t)) @ a)
        P["w_axis"] = tuple(a.normalized())
        hd = P["head"]
        P["head"] = (hd[0], hd[1] + 5.0 * math.sin(t + 2.3) ** 3, hd[2])
    st = State(ctx, name, base, {}, extra)
    frames, slides, axes = st.build()
    return frames, AR.extras_for(name, N, slides), axes


def swing_state(ctx, name, base, keys, sw_keys, extra=None, pivot=AR.R_SHOULDER):
    """A blow: body keys plus the swing (sw_*: the fist on an arc round the
    right shoulder), blended in from the guard and out again by sw_w."""
    port = {k: base[k] for k in ("w_grip", "w_axis", "w_face")}

    def ex(P, f):
        if extra:
            extra(P, f)
        w = P.get("sw_w", 0.0)
        if w > 0.0:
            Q = dict(P)
            Q.setdefault("sw_pivot", pivot)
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


def keyed_state(ctx, name, base, keys, extra=None):
    st = State(ctx, name, base, keys, extra)
    frames, slides, axes = st.build()
    return frames, AR.extras_for(name, ST.frames(name), slides), axes


def gait_state(ctx, name, g, carry):
    frames, slides, axes = AR.armed_gait(ctx, name, g, carry)
    return frames, AR.extras_for(name, ST.frames(name), slides), axes


def swinging_carry(rest, amp, lift=0.012, bob=0.004, tilt=0.20, run=None):
    """A weapon carried in the hand on the move: the fist swinging with the
    right arm (amp units forward and back, a little up as it comes forward),
    the weapon tilting with the swing (tilt), riding the steps a little late;
    run = (grip, axis): the arm bent and pumping instead."""
    def carry(phi):
        a = math.cos(two * (phi - 0.06))           # + the right arm back
        P = dict(rest)
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1] + amp * a, g[2] + lift * max(0.0, -a) + AR.bounce(phi, bob))
        ax = Vector(P["w_axis"])
        P["w_axis"] = tuple(Vector((ax.x, ax.y + tilt * a, ax.z)).normalized())
        return P
    return carry


def shoulder_carry(port, bob=0.008, lag=0.10):
    """Carried still - over the shoulder, at the port, or before the body:
    riding the steps a little late."""
    def carry(phi):
        P = dict(port)
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1] + 0.25 * bob * math.sin(two * 2 * (phi - lag)), g[2] + AR.bounce(phi, bob, lag))
        return P
    return carry


def jump_with(ctx, name, port, up=0.6, fwd=0.3, raise_to=None):
    """The first six's jump with the weapon in the right hand: lifted with her
    as she leaves the ground (raise_to: the grip it is brought up to in the
    air), set down with the landing."""
    T = Track(ST.frames(name), False, air=[(0, 0.0), (5, 0.0), (9, 1.0), (19, 1.0), (23, 0.0), (26, 0.0)])

    def hold_(f):
        P = dict(port)
        g = Vector(P["w_grip"])
        dz = AR.jump_rise(f)
        g = g + Vector((0.0, fwd * dz, up * dz))
        if raise_to is not None:
            w = smooth(T("air", f))
            g = g.lerp(Vector(raise_to["w_grip"]), w)
            a = Vector(P["w_axis"]).lerp(Vector(raise_to["w_axis"]), w).normalized()
            P["w_axis"] = tuple(a)
            P["w_face"] = edge(a, Vector(P["w_face"]).lerp(Vector(raise_to["w_face"]), w))
        P["w_grip"] = tuple(g)
        return P
    return AR.stance_jump(ctx, name, hold_)


def spin_with(ctx, name, base, out, keys_extra=None, finish=None, cone=None):
    """A full turn on the ball of the left foot, the weapon held `out` at arm's
    length (chest frame - it turns with her), wound up to the right first; the
    turn ends with `finish` (the weapon's channels at the end of the turn)."""
    N = ST.frames(name)
    base = dict(base)
    base["feet_world"] = True
    base["look"] = 0.0
    L0 = (base["_L0"])
    R0 = (base["_R0"])
    del base["_L0"], base["_R0"]
    spin_k = [(0, 0.0), (6, -50.0), (8, -35.0), (11, 30.0), (14, 120.0), (17, 215.0), (20, 305.0), (22, 352.0),
              (23, 360.0), (N - 1, 360.0)]
    S0h = base["hips"]
    wind = dict(w_grip=(-0.16, 0.05, -0.08), w_axis=unit(-0.55, 0.55, -0.62), w_face=(0.0, 0.0, -1.0))
    fin = finish or dict(w_grip=(0.005, -0.165, -0.044), w_axis=unit(0.75, -0.55, -0.35), w_face=(0.0, 0.0, -1.0))
    g0 = {k: base[k] for k in ("w_grip", "w_axis", "w_face")}
    keys = {
        "spin": spin_k,
        "hips": [(0, S0h), (6, (-0.02, 0.012, 0.035, -12.0, 2.0, 3.0)),
                 (9, (0.04, -0.05, 0.05, -12.0, -3.0, -2.0)), (21, (0.045, -0.055, 0.05, -12.0, -3.0, -3.0)),
                 (25, (0.01, 0.0, 0.045, -12.0, 0.0, 2.0)), (N - 1, S0h)],
        "spine": [(0, base["spine"]), (6, (2.0, -24.0, 0.0)), (9, (-4.0, 6.0, 0.0)), (20, (-6.0, 10.0, 0.0)),
                  (24, (6.0, 28.0, 0.0)), (N - 1, base["spine"])],
        "head": [(0, base["head"]), (6, (-2.0, 18.0, 0.0)), (10, (-4.0, 22.0, 0.0)), (20, (-4.0, 22.0, 0.0)),
                 (25, (-2.0, -10.0, 0.0)), (N - 1, base["head"])],
        "w_grip": [(0, g0["w_grip"]), (6, wind["w_grip"]), (9, out["w_grip"]), (21, out["w_grip"]),
                   (24, fin["w_grip"]), (26, fin["w_grip"]), (N - 1, g0["w_grip"])],
        "w_axis": [(0, g0["w_axis"]), (6, wind["w_axis"]), (9, out["w_axis"]), (21, out["w_axis"]),
                   (24, fin["w_axis"]), (26, fin["w_axis"]), (N - 1, g0["w_axis"])],
        "w_face": [(0, g0["w_face"]), (6, wind["w_face"]), (9, out["w_face"]), (21, out["w_face"]),
                   (24, fin["w_face"]), (N - 1, g0["w_face"])],
        # the free arm out for balance, drawn in as the turn ends
        "arm_l": [(0, base["arm_l"]), (6, (-20.0, 30.0, 60.0, 0.0, 0.0)), (10, (10.0, 15.0, 30.0, 4.0, 0.0)),
                  (21, (10.0, 15.0, 30.0, 4.0, 0.0)), (25, (-10.0, 35.0, 62.0, 0.0, 0.0)),
                  (N - 1, base["arm_l"])],
    }
    if keys_extra:
        keys.update(keys_extra)
    T = Track(N, False, spin=spin_k)

    def extra(P, f):
        AR.spin_feet(ctx, P, f, T("spin", f), L0, R0, 23)
    return keyed_state(ctx, name, base, keys, extra)


# ================================================================== the wand
# Held as a pen is, the fist easy: at rest before the right hip, pointed ahead
# and up at the enemy's chest; on the move pointed ahead and down.
W_READY = dict(w_frame="chest_level", w_grip=(-0.11, -0.119, -0.119), w_axis=unit(0.06, -0.72, 0.69),
               w_face=(-1.0, 0.0, 0.0))
W_WALK = dict(w_frame="chest_level", w_grip=(-0.106, -0.055, -0.154), w_axis=unit(0.04, -0.88, -0.47),
              w_face=(-1.0, 0.0, 0.0))
W_RUN = dict(w_frame="chest_level", w_grip=(-0.11, -0.07, -0.11), w_axis=unit(0.06, -0.80, 0.60),
             w_face=(-1.0, 0.0, 0.0))
W_CROUCH = dict(w_frame="chest_level", w_grip=(-0.099, -0.154, -0.085), w_axis=unit(0.08, -0.90, 0.42),
                w_face=(-1.0, 0.0, 0.0))
WAND_GAITS = {
    "walk": gait(SA.GAITS["walk"], width=0.045, arm=15.0, counter=0.9),
    "run": gait(SA.GAITS["run"], width=0.028, arm=30.0, counter=1.0, lean=9.0),
    "sprint": gait(SA.GAITS["sprint"], width=0.020, arm=44.0, counter=1.1, lean=15.0),
}


def author_wand_idle(ctx):
    return one_hand_idle(ctx, "wand_idle", dict(light_stance(ctx), **W_READY), circle=(8.0, 6.0))


def author_wand_crouch_idle(ctx):
    return one_hand_idle(ctx, "wand_crouch_idle", dict(light_stance(ctx, crouch=True), **W_CROUCH),
                         circle=(5.0, 4.0))


def author_wand_crouch_walk(ctx):
    g = gait(MV.CROUCH_GAITS["crouch_walk"], width=0.06, arm=6.0, counter=0.6)
    return gait_state(ctx, "wand_crouch_walk", g, shoulder_carry(W_CROUCH, 0.005))


def author_wand_attack(ctx):
    """The cast, a throw's mechanics: the wand drawn back and up beside the
    right ear, the tip back over the shoulder, the hips turned away and the
    left arm out at the enemy; the left foot steps in, the hips drive round and
    the arm whips through - the wand comes into line with it as the arm
    straightens, pointed at the enemy's chest - a little kick as the spell
    leaves it (frame 10), held there while it flies, then back to the ready."""
    name = "wand_attack"
    S0 = light_stance(ctx)
    base = dict(S0, **W_READY)
    L0, L1, R0 = (0.062, -0.06, 8.0), (0.068, -0.13, 6.0), (-0.07, 0.05, -24.0)
    back = (-0.135, 0.03, 0.05)
    keys = {
        "hips": [(0, S0["hips"]), (5, (-0.008, 0.018, 0.02, -26.0, 1.0, 0.0)), (8, (0.0, -0.015, 0.04, -4.0, 0.0, 5.0)),
                 (10, (0.010, -0.032, 0.05, 10.0, -1.0, 7.0)), (16, (0.010, -0.032, 0.05, 10.0, -1.0, 7.0)),
                 (23, S0["hips"])],
        "spine": [(0, S0["spine"]), (5, (-4.0, -24.0, 0.0)), (8, (4.0, -4.0, 0.0)), (10, (8.0, 12.0, -1.0)),
                  (16, (8.0, 12.0, -1.0)), (23, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (4, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 4, 9, height=0.025)[1:] + [(17, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 17, 22, height=0.02)[1:] + [(23, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (7, foot(ctx, "r", *R0)),
                   (10, foot(ctx, "r", -0.07, 0.05, -12.0, pitch=-14.0)),
                   (16, foot(ctx, "r", -0.07, 0.05, -12.0, pitch=-12.0)), (21, foot(ctx, "r", *R0))],
        "w_grip": [(0, W_READY["w_grip"]), (5, back), (7, back), (8, (-0.12, -0.06, 0.06)),
                   (10, (-0.073, -0.197, 0.025)), (11, (-0.073, -0.197, 0.032)), (16, (-0.073, -0.196, 0.021)),
                   (23, W_READY["w_grip"])],
        "w_axis": [(0, W_READY["w_axis"]), (5, unit(0.05, 0.62, 0.78)), (7, unit(0.05, 0.70, 0.71)),
                   (8, unit(0.04, -0.15, 0.99)), (10, unit(0.04, -0.98, -0.18)), (11, unit(0.04, -0.97, -0.10)),
                   (16, unit(0.04, -0.98, -0.16)), (23, W_READY["w_axis"])],
        "arm_l": [(0, REST_ARM_L), (5, (-40.0, 25.0, 62.0, 0.0, 6.0)), (8, (-30.0, 30.0, 66.0, 0.0, 4.0)),
                  (11, (16.0, 24.0, 72.0, 0.0, 0.0)), (16, (14.0, 22.0, 72.0, 0.0, 0.0)), (23, REST_ARM_L)],
        "fist_l": [(0, 0.35), (5, 0.1), (11, 0.6), (23, 0.35)],
    }
    return keyed_state(ctx, name, base, keys)


def author_wand_heavy_attack(ctx):
    """The great cast: the wand raised before her and drawn round in a circle
    over her head, the body rising and arching back onto the right foot as it
    goes round behind; then a long step in with the left foot, the body
    driving forward, and both arms thrust out at the enemy - the wand pointed
    over the open left hand - held there as the spell pours out (frames
    16-24), and back to the ready."""
    name = "wand_heavy_attack"
    N = ST.frames(name)
    S0 = light_stance(ctx)
    base = dict(S0, **W_READY)
    L0, L1, R0 = (0.062, -0.06, 8.0), (0.07, -0.17, 4.0), (-0.07, 0.05, -24.0)
    out = (-0.063, -0.195, 0.012)
    keys = {
        "hips": [(0, S0["hips"]), (5, (0.0, 0.005, 0.0, -10.0, 0.0, 0.0)), (10, (-0.008, 0.025, -0.005, -16.0, 1.0, -6.0)),
                 (13, (-0.01, 0.03, -0.004, -18.0, 1.0, -7.0)), (16, (0.008, -0.045, 0.06, 4.0, -1.0, 9.0)),
                 (24, (0.008, -0.045, 0.06, 4.0, -1.0, 9.0)), (N - 1, S0["hips"])],
        "spine": [(0, S0["spine"]), (5, (-4.0, -4.0, 0.0)), (10, (-12.0, -12.0, 0.0)), (13, (-14.0, -14.0, 0.0)),
                  (16, (12.0, 6.0, 0.0)), (24, (12.0, 6.0, 0.0)), (N - 1, S0["spine"])],
        "head": [(0, S0["head"]), (8, (-14.0, 0.0, 0.0)), (13, (-8.0, 0.0, 0.0)), (16, (4.0, 0.0, 0.0)),
                 (N - 1, S0["head"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (12, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 12, 16, height=0.035)[1:] + [(25, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 25, 30)[1:] + [(N - 1, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (14, foot(ctx, "r", *R0)),
                   (17, foot(ctx, "r", -0.07, 0.05, -14.0, pitch=-20.0)),
                   (24, foot(ctx, "r", -0.07, 0.05, -14.0, pitch=-18.0)), (29, foot(ctx, "r", *R0))],
        # round over the head: up before the face, over, behind the right of the head
        "w_grip": [(0, W_READY["w_grip"]), (4, (-0.08, -0.17, 0.06)), (7, (-0.044, -0.084, 0.219)),
                   (10, (-0.096, 0.001, 0.24)), (13, (-0.14, 0.04, 0.17)), (15, (-0.11, -0.12, 0.10)),
                   (16, out), (24, (out[0], out[1] + 0.01, out[2] + 0.01)), (N - 1, W_READY["w_grip"])],
        "w_axis": [(0, W_READY["w_axis"]), (4, unit(0.1, -0.5, 0.86)), (7, unit(0.3, -0.2, 0.93)),
                   (10, unit(-0.1, 0.5, 0.86)), (13, unit(0.0, 0.85, 0.52)), (15, unit(0.0, -0.3, 0.95)),
                   (16, unit(0.03, -0.96, -0.26)), (24, unit(0.03, -0.96, -0.24)), (N - 1, W_READY["w_axis"])],
        "arm_l": [(0, REST_ARM_L), (7, (-25.0, 40.0, 50.0, 4.0, 0.0)), (13, (-10.0, 50.0, 45.0, 4.0, 0.0)),
                  (16, (-78.0, 8.0, 74.0, 0.0, 8.0)), (24, (-76.0, 10.0, 74.0, 0.0, 8.0)), (N - 1, REST_ARM_L)],
        "fist_l": [(0, 0.35), (13, 0.5), (16, 0.0), (24, 0.0), (N - 1, 0.35)],
    }
    return keyed_state(ctx, name, base, keys)


def author_wand_spin_attack(ctx):
    """A casting turn: wound up to the right, a full turn on the ball of the
    left foot with the wand held out at arm's length, its tip drawing a ring
    round her at chest height; it ends pointed at the enemy."""
    S0 = light_stance(ctx)
    base = dict(S0, **W_READY, _L0=(0.062, -0.06, 8.0), _R0=(-0.07, 0.05, -24.0))
    out = dict(w_grip=(-0.243, -0.094, 0.005), w_axis=unit(-0.75, -0.62, 0.20), w_face=(0.0, 0.0, 1.0))
    fin = dict(w_grip=(-0.073, -0.197, 0.025), w_axis=unit(0.04, -0.98, -0.15), w_face=(-1.0, 0.0, 0.0))
    return spin_with(ctx, "wand_spin_attack", base, out, finish=fin)


def author_wand_crouch_attack(ctx):
    """From the crouch, a flick: the wand drawn back low by the right hip, the
    left foot steps out and it is snapped forward from the hip, pointed low
    and level at the enemy, held, and gathered back."""
    name = "wand_crouch_attack"
    S0 = light_stance(ctx, crouch=True)
    base = dict(S0, **W_CROUCH)
    L0, L1, R0 = (0.075, -0.09, 8.0), (0.10, -0.15, 14.0), (-0.085, 0.085, -28.0)
    keys = {
        "hips": [(0, S0["hips"]), (5, (-0.01, 0.04, 0.155, -22.0, 1.0, 14.0)), (9, (0.01, -0.01, 0.16, 6.0, -1.0, 18.0)),
                 (16, (0.01, -0.01, 0.16, 6.0, -1.0, 18.0)), (23, S0["hips"])],
        "spine": [(0, S0["spine"]), (5, (10.0, -20.0, 0.0)), (9, (14.0, 10.0, 0.0)), (16, (14.0, 10.0, 0.0)),
                  (23, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (4, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 4, 8, height=0.02)[1:] + [(17, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 17, 22, height=0.02)[1:] + [(23, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (23, foot(ctx, "r", *R0))],
        "w_grip": [(0, W_CROUCH["w_grip"]), (5, (-0.15, 0.03, -0.12)), (7, (-0.15, 0.02, -0.12)),
                   (9, (-0.076, -0.186, -0.028)), (10, (-0.076, -0.186, -0.027)), (16, (-0.076, -0.186, -0.028)),
                   (23, W_CROUCH["w_grip"])],
        "w_axis": [(0, W_CROUCH["w_axis"]), (5, unit(-0.2, 0.8, -0.56)), (7, unit(-0.2, 0.6, -0.77)),
                   (9, unit(0.04, -0.99, 0.10)), (10, unit(0.04, -0.98, 0.18)), (16, unit(0.04, -0.99, 0.10)),
                   (23, W_CROUCH["w_axis"])],
        "arm_l": [(0, S0["arm_l"]), (5, (-36.0, 30.0, 66.0, 0.0, 4.0)), (9, (10.0, 35.0, 74.0, 0.0, 0.0)),
                  (16, (10.0, 35.0, 74.0, 0.0, 0.0)), (23, S0["arm_l"])],
    }
    return keyed_state(ctx, name, base, keys)


def author_wand_parry(ctx):
    """A ward thrown up: the wand swept up from the right hip across before
    the face, upright, as a blow (or a spell) comes in; half a step back with
    the right foot, a shove out, and back to the ready."""
    name = "wand_parry"
    S0 = light_stance(ctx)
    base = dict(S0, **W_READY)
    R0, R1 = (-0.07, 0.05, -24.0), (-0.075, 0.10, -26.0)
    up = (-0.033, -0.19, 0.076)
    keys = {
        "hips": [(0, S0["hips"]), (3, (0.0, 0.02, 0.03, -12.0, 0.0, 1.0)), (6, (0.0, 0.03, 0.05, -14.0, 0.0, 3.0)),
                 (9, (0.0, 0.0, 0.03, -10.0, 0.0, 5.0)), (17, S0["hips"])],
        "spine": [(0, S0["spine"]), (3, (-4.0, -8.0, 0.0)), (6, (0.0, -10.0, 0.0)), (9, (4.0, -4.0, 0.0)),
                  (17, S0["spine"])],
        "head": [(0, S0["head"]), (3, (-6.0, 0.0, 0.0)), (9, (-4.0, 0.0, 0.0)), (17, S0["head"])],
        "foot_r": [(0, foot(ctx, "r", *R0))] + step(ctx, "r", R0, R1, 1, 5, height=0.02)[1:]
                  + [(11, foot(ctx, "r", *R1))] + step(ctx, "r", R1, R0, 11, 16, height=0.02)[1:]
                  + [(17, foot(ctx, "r", *R0))],
        "w_grip": [(0, W_READY["w_grip"]), (3, up), (5, (up[0], up[1] + 0.01, up[2] - 0.01)),
                   (8, (up[0] + 0.01, up[1] - 0.03, up[2] + 0.01)), (11, up), (17, W_READY["w_grip"])],
        "w_axis": [(0, W_READY["w_axis"]), (2, unit(0.35, -0.6, 0.72)), (3, unit(0.40, -0.25, 0.88)),
                   (11, unit(0.40, -0.25, 0.88)), (17, W_READY["w_axis"])],
        "arm_l": [(0, REST_ARM_L), (3, (-10.0, 40.0, 68.0, 0.0, 0.0)), (11, (-10.0, 40.0, 68.0, 0.0, 0.0)),
                  (17, REST_ARM_L)],
    }
    return keyed_state(ctx, name, base, keys)


def author_wand_block(ctx):
    """A ward held: braced, the wand upright before the chest and the left
    hand raised open beside it, palm out; breathing, the wand trembling a
    little as the ward holds."""
    name = "wand_block"
    N = ST.frames(name)
    S = stance(ctx, 0.075, -0.10, 6.0, -0.09, 0.09, -30.0)
    base = dict(S, hips=(0.0, 0.015, 0.05, -12.0, 0.0, 6.0), spine=(5.0, -4.0, 0.0), neck=(-2.0, 0.0, 0.0),
                head=(-5.0, 0.0, 0.0), look=1.0, w_frame="chest_level", w_grip=(-0.085, -0.185, -0.035),
                w_axis=unit(0.05, -0.25, 0.97), w_face=(-1.0, 0.0, 0.0),
                arm_l=(-62.0, 70.0, 58.0, 0.0, 6.0), fist_l=0.0)

    def extra(P, f):
        AR.breathing(P, f, N, amp=1.1, sway=0.6)
        a = Vector(P["w_axis"])
        P["w_axis"] = tuple((rot('Y', 1.5 * math.sin(two * 5 * f / N)) @ a).normalized())
    return keyed_state(ctx, name, base, {}, extra)


def author_wand_jump(ctx):
    return jump_with(ctx, "wand_jump", W_READY, raise_to=dict(w_grip=(-0.12, -0.10, 0.02),
                                                              w_axis=unit(0.05, -0.55, 0.83),
                                                              w_face=(-1.0, 0.0, 0.0)))


# ================================================================== the mace
# At the ready the mace is held up before the right hip, the head at the
# height of the chest, ahead of the right shoulder; walking it hangs forward
# in the hand, swinging with the arm; running it rides over the right shoulder.
M_READY = dict(w_frame="chest_level", w_grip=(-0.117, -0.102, -0.129), w_axis=unit(-0.55, -0.45, 0.70),
               w_face=(-1.0, 0.0, 0.0))
M_WALK = dict(w_frame="chest_level", w_grip=(-0.11, -0.047, -0.156), w_axis=unit(0.02, -0.82, -0.57),
              w_face=(-1.0, 0.0, 0.0))
M_SHOULDER = dict(w_frame="chest_level", w_grip=(-0.105, -0.085, -0.03), w_axis=unit(-0.02, 0.72, 0.69),
                  w_face=(-1.0, 0.0, 0.0))
M_CROUCH = dict(w_frame="chest_level", w_grip=(-0.12, -0.12, -0.10), w_axis=unit(-0.65, -0.40, 0.65),
                w_face=(-1.0, 0.0, 0.0))
MACE_GAITS = {
    "walk": gait(SA.GAITS["walk"], width=0.045, arm=14.0, counter=0.9, lean=3.5),
    "run": gait(SA.GAITS["run"], width=0.028, arm=30.0, counter=1.0, lean=9.0),
    "sprint": gait(SA.GAITS["sprint"], width=0.020, arm=42.0, counter=1.1, lean=15.0),
}


def author_mace_idle(ctx):
    """At ease, the mace up in the hand; now and then its weight is hefted."""
    name = "mace_idle"
    N = ST.frames(name)
    base = dict(light_stance(ctx), **M_READY)

    def extra(P, f):
        AR.breathing(P, f, N, sway=0.8)
        t = two * f / N
        heft = max(0.0, math.sin(t + 1.0)) ** 4
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1], g[2] + 0.012 * heft)
        a = Vector(P["w_axis"])
        P["w_axis"] = tuple((rot('X', -10.0 * heft + 3.0 * math.sin(2 * t)) @ a).normalized())
        hd = P["head"]
        P["head"] = (hd[0], hd[1] + 5.0 * math.sin(t + 2.3) ** 3, hd[2])
    return keyed_state(ctx, name, base, {}, extra)


def author_mace_crouch_idle(ctx):
    return one_hand_idle(ctx, "mace_crouch_idle", dict(light_stance(ctx, crouch=True), **M_CROUCH),
                         circle=(3.0, 3.0))


def author_mace_crouch_walk(ctx):
    g = gait(MV.CROUCH_GAITS["crouch_walk"], width=0.06, arm=6.0, counter=0.6)
    return gait_state(ctx, "mace_crouch_walk", g, shoulder_carry(M_CROUCH, 0.005))


def author_mace_attack(ctx):
    """An overhand smash: the mace raised over the right shoulder, the head
    hanging back behind it, the hips turned away; the left foot steps in, the
    hips drive and the arm brings it down diagonally across the front, the
    head arriving last; it carries on past the left hip and comes back up to
    the ready."""
    name = "mace_attack"
    S0 = light_stance(ctx)
    base = dict(S0, **M_READY)
    L0, L1, R0 = (0.062, -0.06, 8.0), (0.068, -0.13, 6.0), (-0.07, 0.05, -24.0)
    keys = {
        "hips": [(0, S0["hips"]), (5, (-0.008, 0.015, 0.02, -26.0, 1.0, 0.0)), (8, (0.0, -0.015, 0.04, -4.0, 0.0, 5.0)),
                 (10, (0.008, -0.03, 0.05, 10.0, -1.0, 8.0)), (13, (0.012, -0.035, 0.06, 18.0, -1.5, 10.0)),
                 (23, S0["hips"])],
        "spine": [(0, S0["spine"]), (5, (-4.0, -22.0, 0.0)), (8, (4.0, -2.0, 0.0)), (10, (10.0, 12.0, -1.0)),
                  (13, (14.0, 20.0, -2.0)), (23, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (4, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 4, 9, height=0.025)[1:] + [(15, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 15, 21, height=0.02)[1:] + [(23, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (7, foot(ctx, "r", *R0)),
                   (11, foot(ctx, "r", -0.07, 0.05, -12.0, pitch=-14.0)),
                   (15, foot(ctx, "r", -0.07, 0.05, -12.0, pitch=-12.0)), (20, foot(ctx, "r", *R0))],
        "arm_l": [(0, REST_ARM_L), (5, (-30.0, 30.0, 62.0, 0.0, 4.0)), (10, (14.0, 24.0, 70.0, 0.0, 0.0)),
                  (15, (20.0, 20.0, 72.0, 0.0, 0.0)), (23, REST_ARM_L)],
    }
    sw = {
        "sw_w": [(0, 0.0), (3, 1.0), (16, 1.0), (22, 0.0)],
        "sw_theta": [(0, 100.0), (4, 25.0), (6, 18.0), (8, 50.0), (10, 95.0), (12, 135.0), (14, 150.0),
                     (16, 150.0), (22, 110.0)],
        "sw_cock": [(0, 0.0), (4, 115.0), (6, 125.0), (8, 85.0), (10, 10.0), (12, -12.0), (14, -18.0),
                    (16, -15.0), (22, 0.0)],
        "sw_r": [(0, m(0.30)), (4, m(0.17)), (6, m(0.16)), (8, m(0.26)), (10, m(0.34)), (12, m(0.33)),
                 (16, m(0.30)), (22, m(0.30))],
        "sw_tilt": 35.0,
    }
    return swing_state(ctx, name, base, keys, sw)


def author_mace_heavy_attack(ctx):
    """The two-handed smash: the left hand comes onto the haft above the
    right, the mace heaved up over the head, the head hanging down the back,
    the body rising and arching back; a step in and everything comes down -
    the knees bend, the body folds at the hips and the head is driven into the
    ground before her; a beat there, the left hand lets go, back to the ready."""
    name = "mace_heavy_attack"
    N = ST.frames(name)
    S0 = light_stance(ctx)
    base = dict(S0, **M_READY)
    L0, L1, R0 = (0.062, -0.06, 8.0), (0.07, -0.17, 0.0), (-0.07, 0.05, -24.0)
    keys = {
        "hips": [(0, S0["hips"]), (6, (-0.01, 0.02, 0.01, -12.0, 1.0, -2.0)),
                 (11, (-0.012, 0.03, -0.004, -10.0, 1.0, -6.0)), (13, (-0.012, 0.03, -0.004, -10.0, 1.0, -6.0)),
                 (15, (0.0, -0.02, 0.04, -5.0, 0.0, 4.0)), (17, (0.005, -0.05, 0.11, -1.0, 0.0, 18.0)),
                 (18, (0.006, -0.06, 0.13, 0.0, 0.0, 22.0)),
                 (24, (0.006, -0.06, 0.125, 0.0, 0.0, 21.0)), (27, (0.0, -0.04, 0.09, -4.0, 0.0, 13.0)),
                 (N - 1, S0["hips"])],
        "spine": [(0, S0["spine"]), (6, (-6.0, -4.0, 0.0)), (11, (-14.0, -2.0, 0.0)), (13, (-14.0, -2.0, 0.0)),
                  (15, (2.0, -2.0, 0.0)), (17, (22.0, 0.0, 0.0)), (18, (30.0, 0.0, 0.0)), (24, (29.0, 0.0, 0.0)),
                  (27, (14.0, -2.0, 0.0)), (N - 1, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (11, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 11, 16, height=0.035)[1:] + [(25, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 25, 30)[1:] + [(N - 1, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (9, foot(ctx, "r", -0.07, 0.05, -24.0, pitch=-8.0)),
                   (13, foot(ctx, "r", -0.07, 0.05, -24.0, pitch=-8.0)),
                   (18, foot(ctx, "r", -0.07, 0.05, -18.0, pitch=-24.0)),
                   (24, foot(ctx, "r", -0.07, 0.05, -18.0, pitch=-22.0)), (29, foot(ctx, "r", *R0))],
        "hand2": [(0, 0.0), (5, 1.0), (26, 1.0), (30, 0.0)],
        "slide": m(0.095),
        "round": True,
    }
    sw = {
        "sw_w": [(0, 0.0), (5, 1.0), (27, 1.0), (N - 1, 0.0)],
        "sw_theta": [(0, 60.0), (5, 40.0), (8, 15.0), (11, 5.0), (13, 5.0), (15, 50.0), (16, 92.0),
                     (17, 126.0), (18, 140.0), (24, 142.0), (27, 120.0), (N - 1, 95.0)],
        "sw_cock": [(0, 40.0), (5, 110.0), (8, 140.0), (11, 155.0), (13, 155.0), (15, 105.0), (16, 45.0),
                    (17, 0.0), (18, -14.0), (24, -16.0), (27, 6.0), (N - 1, 30.0)],
        "sw_r": [(0, m(0.24)), (8, m(0.27)), (13, m(0.27)), (16, m(0.30)), (18, m(0.31)), (24, m(0.30)),
                 (N - 1, m(0.25))],
        "sw_tilt": [(0, 12.0), (8, 6.0), (24, 6.0), (N - 1, 12.0)],
        "sw_pivot": (0.0, 0.008, 0.037),
    }
    return swing_state(ctx, name, base, keys, sw)


def author_mace_spin_attack(ctx):
    """A full turn with the mace flung out flat at arm's length at chest
    height, the head leading; it ends in a blow across to the left."""
    S0 = light_stance(ctx)
    base = dict(S0, **M_READY, _L0=(0.062, -0.06, 8.0), _R0=(-0.07, 0.05, -24.0))
    out = dict(w_grip=(-0.243, -0.086, -0.013), w_axis=unit(-0.85, -0.45, 0.10), w_face=(0.0, -1.0, 0.0))
    fin = dict(w_grip=(0.023, -0.152, -0.053), w_axis=unit(0.85, -0.35, -0.25), w_face=(0.0, -1.0, 0.0))
    return spin_with(ctx, "mace_spin_attack", base, out, finish=fin)


def author_mace_crouch_attack(ctx):
    """From the crouch, a low sweep at the knees: drawn back low on the right,
    the hips unwind, the left foot steps out and the head sweeps flat across
    in front and on round past the left side, the body turning after it."""
    name = "mace_crouch_attack"
    S0 = light_stance(ctx, crouch=True)
    base = dict(S0, **M_CROUCH)
    L0, L1, R0 = (0.075, -0.09, 8.0), (0.12, -0.14, 30.0), (-0.085, 0.085, -28.0)
    keys = {
        "hips": [(0, S0["hips"]), (5, (-0.015, 0.04, 0.16, -34.0, 1.5, 14.0)), (9, (0.01, 0.0, 0.17, 5.0, -1.0, 18.0)),
                 (12, (0.03, -0.02, 0.175, 26.0, -2.5, 20.0)), (16, (0.035, -0.02, 0.175, 36.0, -3.0, 20.0)),
                 (18, (0.033, -0.02, 0.172, 34.0, -3.0, 19.0)), (23, S0["hips"])],
        "spine": [(0, S0["spine"]), (5, (10.0, -22.0, 0.0)), (9, (16.0, 4.0, 0.0)), (12, (18.0, 20.0, -3.0)),
                  (16, (20.0, 30.0, -4.0)), (18, (19.0, 28.0, -4.0)), (23, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (5, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 5, 9, height=0.025)[1:] + [(18, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 18, 22, height=0.02)[1:] + [(23, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (8, foot(ctx, "r", *R0)),
                   (12, foot(ctx, "r", -0.085, 0.085, -10.0, pitch=-26.0)),
                   (18, foot(ctx, "r", -0.085, 0.085, -6.0, pitch=-28.0)), (22, foot(ctx, "r", *R0))],
        "look": [(0, 1.0), (9, 0.85), (16, 0.55), (23, 1.0)],
        "arm_l": [(0, S0["arm_l"]), (5, (-30.0, 40.0, 60.0, 0.0, 4.0)), (12, (20.0, 30.0, 50.0, 0.0, 0.0)),
                  (18, (20.0, 30.0, 50.0, 0.0, 0.0)), (23, S0["arm_l"])],
    }
    sw = {
        "sw_w": [(0, 0.0), (3, 1.0), (19, 1.0), (23, 0.0)],
        "sw_theta": [(0, 90.0), (5, 0.0), (8, 50.0), (10, 95.0), (13, 150.0), (16, 190.0), (18, 196.0),
                     (23, 140.0)],
        "sw_cock": [(0, 0.0), (5, 50.0), (8, 35.0), (10, 0.0), (13, -12.0), (16, -16.0), (18, -16.0), (23, 0.0)],
        "sw_r": [(0, m(0.26)), (5, m(0.24)), (10, m(0.32)), (16, m(0.30)), (23, m(0.26))],
        "sw_cone": [(0, 35.0), (5, 35.0), (10, 48.0), (16, 44.0), (23, 35.0)],
    }
    return swing_state(ctx, name, base, keys, sw)


def author_mace_parry(ctx):
    """The haft thrown up over the head, slanted, the head out to the right,
    to take a blow from above; the knees give with it and the right foot goes
    back half a step; a shove up, and down to the ready."""
    name = "mace_parry"
    S0 = light_stance(ctx)
    base = dict(S0, **M_READY)
    R0, R1 = (-0.07, 0.05, -24.0), (-0.075, 0.10, -26.0)
    hi = dict(w_grip=(0.015, -0.131, 0.162), w_axis=unit(-0.93, -0.10, 0.35), w_face=(0.0, -0.3, 1.0))
    keys = {
        "hips": [(0, S0["hips"]), (3, (0.0, 0.02, 0.03, -10.0, 0.0, 1.0)), (5, (0.0, 0.03, 0.06, -10.0, 0.0, 3.0)),
                 (9, (0.0, 0.0, 0.04, -12.0, 0.0, 6.0)), (17, S0["hips"])],
        "spine": [(0, S0["spine"]), (3, (-4.0, -4.0, 0.0)), (5, (2.0, -4.0, 0.0)), (9, (6.0, -6.0, 0.0)),
                  (17, S0["spine"])],
        "head": [(0, S0["head"]), (3, (-12.0, 0.0, 0.0)), (9, (-8.0, 0.0, 0.0)), (17, S0["head"])],
        "foot_r": [(0, foot(ctx, "r", *R0))] + step(ctx, "r", R0, R1, 1, 5, height=0.02)[1:]
                  + [(11, foot(ctx, "r", *R1))] + step(ctx, "r", R1, R0, 11, 16, height=0.02)[1:]
                  + [(17, foot(ctx, "r", *R0))],
        "w_grip": [(0, M_READY["w_grip"]), (3, hi["w_grip"]), (5, (0.02, -0.13, 0.15)), (6, (0.02, -0.13, 0.15)),
                   (9, (0.006, -0.133, 0.166)), (11, hi["w_grip"]), (17, M_READY["w_grip"])],
        "w_axis": [(0, M_READY["w_axis"]), (2, unit(-0.6, -0.4, 0.69)), (3, hi["w_axis"]), (11, hi["w_axis"]),
                   (14, unit(-0.5, -0.5, 0.7)), (17, M_READY["w_axis"])],
        "w_face": [(0, M_READY["w_face"]), (3, hi["w_face"]), (11, hi["w_face"]), (17, M_READY["w_face"])],
        "arm_l": [(0, REST_ARM_L), (3, (-20.0, 50.0, 64.0, 0.0, 4.0)), (11, (-20.0, 50.0, 64.0, 0.0, 4.0)),
                  (17, REST_ARM_L)],
    }
    return keyed_state(ctx, name, base, keys)


def author_mace_block(ctx):
    """Braced behind the haft, held across before the body in both hands - the
    left high on the haft below the head - the head up on the left; a wide
    low stance, breathing, the weight settling."""
    name = "mace_block"
    N = ST.frames(name)
    S = stance(ctx, 0.075, -0.10, 6.0, -0.09, 0.09, -35.0)
    base = dict(S, hips=(0.0, 0.015, 0.06, -14.0, 0.0, 7.0), spine=(6.0, -4.0, 0.0), neck=(-2.0, 0.0, 0.0),
                head=(-6.0, 0.0, 0.0), look=1.0, w_frame="chest_level", w_grip=(-0.10, -0.15, -0.09),
                w_axis=unit(0.85, -0.10, 0.52), w_face=(0.0, -1.0, 0.0), hand2=1.0, slide=m(0.26),
                round=True)

    def extra(P, f):
        AR.breathing(P, f, N, amp=1.2, sway=0.6)
    return keyed_state(ctx, name, base, {}, extra)


def author_mace_jump(ctx):
    return jump_with(ctx, "mace_jump", M_READY, raise_to=dict(w_grip=(-0.13, -0.09, -0.03),
                                                              w_axis=unit(-0.65, -0.40, 0.65),
                                                              w_face=(-1.0, 0.0, 0.0)))


# ================================================================== the dagger
# Held point up out of the fist (a hammer grip), the edges fore and aft. At
# the guard it is held low and forward before the right hip, the point at the
# enemy's throat, the left hand up and forward, open; on the move the point
# is down along the thigh.
D_READY = dict(w_frame="chest_level", w_grip=(-0.098, -0.14, -0.101), w_axis=unit(0.12, -0.70, 0.70),
               w_face=edge((0.12, -0.70, 0.70), (0.0, -0.7, -0.7)), edge=1.5)
D_WALK = dict(w_frame="chest_level", w_grip=(-0.109, -0.038, -0.159), w_axis=unit(0.05, -0.55, -0.83),
              w_face=edge((0.05, -0.55, -0.83), (0.0, -0.83, 0.55)), edge=1.5)
D_RUN = dict(w_frame="chest_level", w_grip=(-0.11, -0.06, -0.12), w_axis=unit(0.08, -0.82, -0.56),
             w_face=edge((0.08, -0.82, -0.56), (0.0, -0.56, 0.82)), edge=1.5)
D_CROUCH = dict(w_frame="chest_level", w_grip=(-0.099, -0.166, -0.067), w_axis=unit(0.10, -0.82, 0.56),
                w_face=edge((0.10, -0.82, 0.56), (0.0, -0.56, -0.82)), edge=1.5)
DAGGER_GAITS = {
    "walk": gait(SA.GAITS["walk"], width=0.045, arm=16.0, counter=0.9),
    "run": gait(SA.GAITS["run"], width=0.028, arm=32.0, counter=1.0, lean=9.0),
    "sprint": gait(SA.GAITS["sprint"], width=0.020, arm=46.0, counter=1.1, lean=15.0),
}


def author_dagger_idle(ctx):
    """On guard, light on the feet: the weight shifting, the point weaving a
    little before her, the left hand up."""
    name = "dagger_idle"
    N = ST.frames(name)
    base = dict(knife_stance(ctx), **D_READY)

    def extra(P, f):
        AR.breathing(P, f, N, sway=1.2)
        t = two * f / N
        g = P["w_grip"]
        P["w_grip"] = (g[0] + 0.006 * math.sin(2 * t), g[1] + 0.008 * math.sin(t + 0.4), g[2] + 0.006 * math.cos(2 * t))
        a = Vector(P["w_axis"])
        P["w_axis"] = tuple((rot('Z', 7.0 * math.sin(2 * t + 0.5)) @ a).normalized())
        al = P["arm_l"]
        P["arm_l"] = (al[0] + 3.0 * math.sin(t + 1.5), al[1] + 4.0 * math.sin(t), al[2], al[3], al[4])
        hd = P["head"]
        P["head"] = (hd[0], hd[1] + 4.0 * math.sin(t + 2.3) ** 3, hd[2])
    return keyed_state(ctx, name, base, {}, extra)


def author_dagger_crouch_idle(ctx):
    return one_hand_idle(ctx, "dagger_crouch_idle", dict(knife_stance(ctx, crouch=True), **D_CROUCH),
                         circle=(4.0, 3.0))


def author_dagger_crouch_walk(ctx):
    g = gait(MV.CROUCH_GAITS["crouch_walk"], width=0.064, arm=5.0, counter=0.6)

    def carry(phi):
        P = shoulder_carry(D_CROUCH, 0.005)(phi)
        P["arm_l"] = (-26.0, 60.0, 70.0, 0.0, 4.0)
        P["fist_l"] = 0.15
        return P
    return gait_state(ctx, "dagger_crouch_walk", g, carry)


def author_dagger_attack(ctx):
    """A quick thrust, the right hand driven straight out like a punch: the
    hips and shoulders turn into it, the left foot slides in and the left hand
    draws back to the chest as the point goes out at the enemy's chest; a
    beat, and it is snatched back to the guard."""
    name = "dagger_attack"
    S0 = knife_stance(ctx)
    base = dict(S0, **D_READY)
    L0, L1, R0 = (0.075, -0.09, 10.0), (0.08, -0.15, 8.0), (-0.085, 0.08, -30.0)
    out = (-0.063, -0.192, -0.007)
    ax_out = unit(0.02, -0.97, 0.22)
    keys = {
        "hips": [(0, S0["hips"]), (3, (-0.004, 0.012, 0.05, -18.0, 0.5, 6.0)), (7, (0.008, -0.035, 0.06, 12.0, -1.0, 10.0)),
                 (12, (0.008, -0.035, 0.06, 12.0, -1.0, 10.0)), (19, S0["hips"]), (23, S0["hips"])],
        "spine": [(0, S0["spine"]), (3, (3.0, -14.0, 0.0)), (7, (8.0, 16.0, -1.0)), (12, (8.0, 16.0, -1.0)),
                  (19, S0["spine"]), (23, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (3, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 3, 7, height=0.015)[1:] + [(13, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 13, 18, height=0.015)[1:] + [(23, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (5, foot(ctx, "r", *R0)),
                   (8, foot(ctx, "r", -0.085, 0.08, -16.0, pitch=-14.0)),
                   (12, foot(ctx, "r", -0.085, 0.08, -16.0, pitch=-12.0)), (17, foot(ctx, "r", *R0))],
        "w_grip": [(0, D_READY["w_grip"]), (3, (-0.12, -0.07, -0.10)), (7, out), (12, (out[0], out[1] + 0.01, out[2])),
                   (17, D_READY["w_grip"]), (23, D_READY["w_grip"])],
        "w_axis": [(0, D_READY["w_axis"]), (3, unit(0.12, -0.80, 0.58)), (7, ax_out), (12, ax_out),
                   (17, D_READY["w_axis"]), (23, D_READY["w_axis"])],
        "w_face": [(0, D_READY["w_face"]), (7, edge(ax_out, (0.0, 0.0, -1.0))), (12, edge(ax_out, (0.0, 0.0, -1.0))),
                   (17, D_READY["w_face"])],
        "arm_l": [(0, S0["arm_l"]), (3, (-42.0, 80.0, 64.0, 0.0, 6.0)), (7, (-12.0, 115.0, 60.0, 0.0, 2.0)),
                  (12, (-12.0, 115.0, 60.0, 0.0, 2.0)), (18, S0["arm_l"])],
    }
    return keyed_state(ctx, name, base, keys)


def author_dagger_heavy_attack(ctx):
    """A slash and a lunge: the dagger cut across from high right to low left
    with a turn of the hips, the arm carried on round; then a long step in with
    the left foot, the body thrown after it, and the point driven out at the
    enemy's belly at full stretch (frame 19); recovered back to the guard."""
    name = "dagger_heavy_attack"
    N = ST.frames(name)
    S0 = knife_stance(ctx)
    base = dict(S0, **D_READY)
    L0, L1, R0 = (0.075, -0.09, 10.0), (0.085, -0.22, 6.0), (-0.085, 0.08, -30.0)
    hi = (-0.17, -0.05, 0.06)
    lo = (0.014, -0.149, -0.066)
    lunge = (-0.057, -0.184, -0.034)
    ax_l = unit(0.02, -0.98, 0.18)
    keys = {
        "hips": [(0, S0["hips"]), (4, (-0.006, 0.012, 0.045, -22.0, 1.0, 6.0)), (8, (0.006, -0.02, 0.05, 16.0, -1.0, 9.0)),
                 (12, (0.0, 0.0, 0.05, 2.0, 0.0, 7.0)), (15, (0.005, -0.03, 0.075, -6.0, 0.0, 12.0)),
                 (19, (0.010, -0.075, 0.10, 8.0, -1.0, 16.0)), (24, (0.010, -0.075, 0.10, 8.0, -1.0, 16.0)),
                 (N - 1, S0["hips"])],
        "spine": [(0, S0["spine"]), (4, (2.0, -22.0, 0.0)), (8, (10.0, 20.0, -2.0)), (12, (6.0, 0.0, 0.0)),
                  (15, (8.0, -8.0, 0.0)), (19, (16.0, 10.0, 0.0)), (24, (16.0, 10.0, 0.0)), (N - 1, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (14, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 14, 19, height=0.03)[1:] + [(25, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 25, 30, height=0.02)[1:] + [(N - 1, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (16, foot(ctx, "r", *R0)),
                   (19, foot(ctx, "r", -0.085, 0.08, -18.0, pitch=-18.0)),
                   (24, foot(ctx, "r", -0.085, 0.08, -18.0, pitch=-16.0)), (29, foot(ctx, "r", *R0))],
        "w_grip": [(0, D_READY["w_grip"]), (4, hi), (8, lo), (10, (0.025, -0.133, -0.079)),
                   (13, (-0.10, -0.06, -0.10)), (15, (-0.11, -0.04, -0.10)), (19, lunge),
                   (24, (lunge[0], lunge[1] + 0.01, lunge[2])), (N - 1, D_READY["w_grip"])],
        "w_axis": [(0, D_READY["w_axis"]), (4, unit(0.30, 0.25, 0.92)), (6, unit(0.70, -0.55, 0.45)),
                   (8, unit(0.85, -0.25, -0.46)), (10, unit(0.80, -0.10, -0.59)), (13, unit(0.10, -0.80, 0.30)),
                   (15, unit(0.06, -0.85, 0.40)), (19, ax_l), (24, ax_l), (N - 1, D_READY["w_axis"])],
        "w_face": [(0, D_READY["w_face"]), (4, edge((0.30, 0.25, 0.92), (-1.0, -0.6, 0.0))),
                   (8, edge((0.85, -0.25, -0.46), (0.3, -0.5, 0.8))), (13, edge((0.10, -0.80, 0.30), (0, 0, -1))),
                   (19, edge(ax_l, (0, 0, -1))), (24, edge(ax_l, (0, 0, -1))), (N - 1, D_READY["w_face"])],
        "arm_l": [(0, S0["arm_l"]), (4, (-50.0, 70.0, 60.0, 0.0, 6.0)), (8, (-20.0, 100.0, 64.0, 0.0, 4.0)),
                  (14, (-40.0, 80.0, 64.0, 0.0, 6.0)), (19, (30.0, 30.0, 70.0, 0.0, 0.0)),
                  (24, (30.0, 30.0, 70.0, 0.0, 0.0)), (N - 1, S0["arm_l"])],
    }
    return keyed_state(ctx, name, base, keys)


def author_dagger_spin_attack(ctx):
    """A spinning slash: a full turn on the ball of the left foot with the
    dagger out at arm's length, its edge leading; it finishes in a backhand
    cut across before her."""
    S0 = knife_stance(ctx)
    base = dict(S0, **D_READY, _L0=(0.075, -0.09, 10.0), _R0=(-0.085, 0.08, -30.0))
    base["arm_l"] = REST_ARM_L
    out = dict(w_grip=(-0.245, -0.087, -0.004), w_axis=unit(-0.85, -0.50, 0.15), w_face=(0.0, -1.0, 0.0))
    fin = dict(w_grip=(0.01, -0.165, -0.04), w_axis=unit(0.88, -0.40, -0.25), w_face=(0.0, -1.0, 0.0))
    frames = spin_with(ctx, "dagger_spin_attack", base, out, finish=fin)
    return frames


def author_dagger_crouch_attack(ctx):
    """From the crouch, a rising stab: the dagger drawn back low by the right
    hip, the left foot steps out, the legs drive and the point is thrust
    forward and up from below at the enemy's belly; held, and back down."""
    name = "dagger_crouch_attack"
    S0 = knife_stance(ctx, crouch=True)
    base = dict(S0, **D_CROUCH)
    L0, L1, R0 = (0.08, -0.10, 10.0), (0.09, -0.17, 8.0), (-0.09, 0.09, -30.0)
    out = (-0.063, -0.192, -0.008)
    ax = unit(0.02, -0.85, 0.53)
    keys = {
        "hips": [(0, S0["hips"]), (4, (-0.01, 0.04, 0.165, -20.0, 1.0, 16.0)), (8, (0.008, -0.04, 0.12, 10.0, -1.0, 14.0)),
                 (14, (0.008, -0.04, 0.12, 10.0, -1.0, 14.0)), (23, S0["hips"])],
        "spine": [(0, S0["spine"]), (4, (14.0, -18.0, 0.0)), (8, (8.0, 14.0, 0.0)), (14, (8.0, 14.0, 0.0)),
                  (23, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (3, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 3, 7, height=0.02)[1:] + [(15, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 15, 21, height=0.02)[1:] + [(23, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (6, foot(ctx, "r", *R0)),
                   (9, foot(ctx, "r", -0.09, 0.09, -18.0, pitch=-16.0)),
                   (14, foot(ctx, "r", -0.09, 0.09, -18.0, pitch=-14.0)), (19, foot(ctx, "r", *R0))],
        "w_grip": [(0, D_CROUCH["w_grip"]), (4, (-0.13, 0.0, -0.11)), (8, out), (14, (out[0], out[1] + 0.01, out[2])),
                   (23, D_CROUCH["w_grip"])],
        "w_axis": [(0, D_CROUCH["w_axis"]), (4, unit(0.10, -0.55, 0.83)), (8, ax), (14, ax), (23, D_CROUCH["w_axis"])],
        "w_face": [(0, D_CROUCH["w_face"]), (8, edge(ax, (0, -0.5, -0.85))), (14, edge(ax, (0, -0.5, -0.85))),
                   (23, D_CROUCH["w_face"])],
        "arm_l": [(0, S0["arm_l"]), (4, (-40.0, 60.0, 66.0, 0.0, 4.0)), (8, (-8.0, 110.0, 60.0, 0.0, 2.0)),
                  (14, (-8.0, 110.0, 60.0, 0.0, 2.0)), (23, S0["arm_l"])],
    }
    return keyed_state(ctx, name, base, keys)


def author_dagger_parry(ctx):
    """A blow knocked aside: the dagger swept out across before the face from
    left to right, the forearm upright, the blade catching it near the guard;
    a half step back with the right foot, and back to the guard."""
    name = "dagger_parry"
    S0 = knife_stance(ctx)
    base = dict(S0, **D_READY)
    R0, R1 = (-0.085, 0.08, -30.0), (-0.09, 0.13, -32.0)
    ax = unit(0.15, -0.30, 0.94)
    keys = {
        "hips": [(0, S0["hips"]), (3, (0.0, 0.02, 0.06, -16.0, 0.0, 6.0)), (6, (0.0, 0.03, 0.07, -20.0, 0.0, 7.0)),
                 (9, (0.0, 0.01, 0.06, -12.0, 0.0, 7.0)), (17, S0["hips"])],
        "spine": [(0, S0["spine"]), (3, (2.0, 2.0, 0.0)), (6, (2.0, -12.0, 0.0)), (17, S0["spine"])],
        "foot_r": [(0, foot(ctx, "r", *R0))] + step(ctx, "r", R0, R1, 1, 5, height=0.02)[1:]
                  + [(11, foot(ctx, "r", *R1))] + step(ctx, "r", R1, R0, 11, 16, height=0.02)[1:]
                  + [(17, foot(ctx, "r", *R0))],
        "w_grip": [(0, D_READY["w_grip"]), (2, (0.01, -0.17, 0.0)), (4, (-0.05, -0.196, 0.02)),
                   (7, (-0.13, -0.17, 0.0)), (11, (-0.13, -0.17, -0.02)), (17, D_READY["w_grip"])],
        "w_axis": [(0, D_READY["w_axis"]), (2, unit(-0.1, -0.35, 0.93)), (4, ax), (7, unit(-0.3, -0.30, 0.90)),
                   (11, unit(-0.2, -0.40, 0.89)), (17, D_READY["w_axis"])],
        "w_face": [(0, D_READY["w_face"]), (4, edge(ax, (-1.0, 0.0, 0.0))), (11, edge(ax, (-1.0, 0.0, 0.0))),
                   (17, D_READY["w_face"])],
        "arm_l": [(0, S0["arm_l"]), (3, (-20.0, 100.0, 62.0, 0.0, 4.0)), (11, (-20.0, 100.0, 62.0, 0.0, 4.0)),
                  (17, S0["arm_l"])],
    }
    return keyed_state(ctx, name, base, keys)


def author_dagger_block(ctx):
    """Covered up: the left forearm across before the face, the dagger held up
    beside it out to the right, point up, the chin down; braced, breathing."""
    name = "dagger_block"
    N = ST.frames(name)
    S = stance(ctx, 0.075, -0.10, 8.0, -0.09, 0.09, -32.0)
    ax = unit(-0.22, -0.30, 0.93)
    base = dict(S, hips=(0.0, 0.015, 0.06, -14.0, 0.0, 8.0), spine=(7.0, -4.0, 0.0), neck=(-3.0, 0.0, 0.0),
                head=(-9.0, 0.0, 0.0), look=1.0, w_frame="chest_level", w_grip=(-0.115, -0.165, -0.02),
                w_axis=ax, w_face=edge(ax, (0.0, -1.0, 0.0)), edge=1.5,
                arm_l=(-48.0, 125.0, 52.0, 0.0, 8.0), fist_l=0.7)

    def extra(P, f):
        AR.breathing(P, f, N, amp=1.2, sway=0.7)
    return keyed_state(ctx, name, base, {}, extra)


def author_dagger_jump(ctx):
    def jump(ctx_):
        return jump_with(ctx_, "dagger_jump", D_READY)
    return jump(ctx)


# ================================================================== the table
AUTHORS = {
    "wand_idle": author_wand_idle,
    "wand_walk": lambda ctx: gait_state(ctx, "wand_walk", WAND_GAITS["walk"], swinging_carry(W_WALK, 0.045)),
    "wand_run": lambda ctx: gait_state(ctx, "wand_run", WAND_GAITS["run"],
                                       swinging_carry(W_RUN, 0.06, lift=0.04, bob=0.006, tilt=0.35)),
    "wand_sprint": lambda ctx: gait_state(ctx, "wand_sprint", WAND_GAITS["sprint"],
                                          swinging_carry(W_RUN, 0.075, lift=0.05, bob=0.008, tilt=0.40)),
    "wand_crouch_idle": author_wand_crouch_idle,
    "wand_crouch_walk": author_wand_crouch_walk,
    "wand_jump": author_wand_jump,
    "wand_attack": author_wand_attack,
    "wand_heavy_attack": author_wand_heavy_attack,
    "wand_spin_attack": author_wand_spin_attack,
    "wand_crouch_attack": author_wand_crouch_attack,
    "wand_parry": author_wand_parry,
    "wand_block": author_wand_block,
    "mace_idle": author_mace_idle,
    "mace_walk": lambda ctx: gait_state(ctx, "mace_walk", MACE_GAITS["walk"],
                                        swinging_carry(M_WALK, 0.045, tilt=0.15)),
    "mace_run": lambda ctx: gait_state(ctx, "mace_run", MACE_GAITS["run"], shoulder_carry(M_SHOULDER, 0.010)),
    "mace_sprint": lambda ctx: gait_state(ctx, "mace_sprint", MACE_GAITS["sprint"], shoulder_carry(M_SHOULDER, 0.012)),
    "mace_crouch_idle": author_mace_crouch_idle,
    "mace_crouch_walk": author_mace_crouch_walk,
    "mace_jump": author_mace_jump,
    "mace_attack": author_mace_attack,
    "mace_heavy_attack": author_mace_heavy_attack,
    "mace_spin_attack": author_mace_spin_attack,
    "mace_crouch_attack": author_mace_crouch_attack,
    "mace_parry": author_mace_parry,
    "mace_block": author_mace_block,
    "dagger_idle": author_dagger_idle,
    "dagger_walk": lambda ctx: gait_state(ctx, "dagger_walk", DAGGER_GAITS["walk"],
                                          swinging_carry(D_WALK, 0.045, tilt=0.15)),
    "dagger_run": lambda ctx: gait_state(ctx, "dagger_run", DAGGER_GAITS["run"],
                                         swinging_carry(D_RUN, 0.06, lift=0.04, bob=0.006, tilt=0.30)),
    "dagger_sprint": lambda ctx: gait_state(ctx, "dagger_sprint", DAGGER_GAITS["sprint"],
                                            swinging_carry(D_RUN, 0.075, lift=0.05, bob=0.008, tilt=0.35)),
    "dagger_crouch_idle": author_dagger_crouch_idle,
    "dagger_crouch_walk": author_dagger_crouch_walk,
    "dagger_jump": author_dagger_jump,
    "dagger_attack": author_dagger_attack,
    "dagger_heavy_attack": author_dagger_heavy_attack,
    "dagger_spin_attack": author_dagger_spin_attack,
    "dagger_crouch_attack": author_dagger_crouch_attack,
    "dagger_parry": author_dagger_parry,
    "dagger_block": author_dagger_block,
}
assert set(AUTHORS) == set(ST.WAND + ST.MACE + ST.DAGGER)

AR.FACE.update({
    "wand_attack": MV.face_strike(0.42, 0.4), "wand_heavy_attack": MV.face_strike(0.55, 0.7),
    "wand_spin_attack": MV.face_strike(0.5, 0.5), "wand_crouch_attack": MV.face_strike(0.4, 0.4),
    "wand_parry": MV.face_guard, "wand_block": MV.face_guard, "wand_jump": MV.face_jump,
    "mace_attack": MV.face_strike(0.45, 0.6), "mace_heavy_attack": MV.face_strike(0.55, 0.8),
    "mace_spin_attack": MV.face_strike(0.5, 0.6), "mace_crouch_attack": MV.face_strike(0.5),
    "mace_parry": MV.face_guard, "mace_block": MV.face_guard, "mace_jump": MV.face_jump,
    "dagger_attack": MV.face_strike(0.3, 0.4), "dagger_heavy_attack": MV.face_strike(0.6, 0.6),
    "dagger_spin_attack": MV.face_strike(0.5, 0.5), "dagger_crouch_attack": MV.face_strike(0.35, 0.5),
    "dagger_parry": MV.face_guard, "dagger_block": MV.face_guard, "dagger_jump": MV.face_jump,
})


# ================================================================== main
def build(ctx, weapons=None):
    mats = materials()
    for key in WEAPONS:
        if weapons is None or key in weapons:
            build_weapon(ctx, key, mats)


def run(states=None, out=None, weapons=None):
    arm = bpy.data.objects[SA.ARM_NAME]
    mesh = bpy.data.objects[SA.MESH_NAME]
    ctx, hidden = AR.setup(arm, mesh)
    # by name: a weapon built again is a new object, the old one removed
    hidden = [ob.name for ob in hidden]
    if weapons != []:
        build(ctx, weapons)
    specs = SA.spring_specs(arm)
    acts = {}
    for name in ST.WAND + ST.MACE + ST.DAGGER:
        if states is not None and name not in states:
            continue
        frames, extras, axes = AUTHORS[name](ctx)
        acts[name] = AR.write(ctx, name, frames, extras, axes, specs)
    SA.build_timeline(arm, bpy.context.scene, acts)
    for name in hidden:
        if name in bpy.data.objects:
            bpy.data.objects[name].hide_viewport = False
    bpy.context.scene.frame_set(1)
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)
    return acts


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    states, out, weapons = None, None, None
    for a in argv:
        if a.startswith("states="):
            v = [s for s in a.split("=", 1)[1].split(",") if s]
            states = [s for g in v for s in (ST.STANCE_STATES[g] if g in ST.STANCE_STATES else [g])]
        elif a.startswith("weapons="):
            weapons = [s for s in a.split("=", 1)[1].split(",") if s]
        elif a.endswith(".blend"):
            out = a
    run(states, out, weapons)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
