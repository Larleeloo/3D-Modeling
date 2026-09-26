"""
Face rig for the feminine model: bones for expressions and speech, their skin
weights on every face object (the body and all the variant parts), a small
library of expression poses and two animations - a smile and talking.

Bones (all under mixamorig:Head; the lower lip and the tongue under "jaw"):

  jaw                      rotate about local X: + opens the mouth
  lip_up, lip_up.L/.R      the upper lip (centre, sides)
  lip_lo, lip_lo.L/.R      the lower lip (children of jaw)
  lip_corner.L/.R          the mouth corners (smile, frown, wide, pucker)
  cheek.L/.R               the cheeks (raised in a smile)
  nostril.L/.R             the nostrils (flare, sneer)
  brow_in / brow_mid / brow_out .L/.R   the eyebrows
  lid_up.L/.R, lid_lo.L/.R the eyelids: they pivot on the eye's centre, rotate
                           about local X (- closes the upper lid, + the lower);
                           Pose_Blink (-58 / +10 degrees) shuts the whole lid
                           line, into both corners
  tongue                   (child of jaw)
  eye.L/.R                 aim the eyes (made by feminine_model_eyes.py)

Face bones other than the lids and the jaw work by moving (location); their
local axes: X = the character's right, Y = forward, Z = up. The weights are
worked out from where each vertex sits on the face (in the face frame of
feminine_model_face_rebuild), so a mouth, nose, eyebrow or makeup variant moves
exactly like the skin round it; each face bone takes its share out of the head's
(or, for the lower lip, the jaw's) weight.

Poses: actions "Pose_<name>" (one frame each, marked as assets for the Pose
Library): Neutral, Smile, SmileOpen, Blink, Surprise, Sad, Angry, and the
mouth shapes (visemes) AA, EE, IH, OH, OO, MBP, FV, L.
Animations: "Face_Smile" (90 frames) and "Face_Talk" (150 frames), in their
own NLA tracks on the armature over the body's jump; Face_Smile plays, unmute
Face_Talk (and mute Face_Smile) to see the talking.

Usage (edits the file in place; can be run again - it redoes all of this):
  blender -b generic_feminine_model.blend --factory-startup \\
      --python feminine_model_face_rig.py -- generic_feminine_model.blend
"""

import bpy
import math
import os
import sys
import time
import numpy as np
from mathutils import Vector, Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feminine_model_jump_build as B            # noqa: E402
import feminine_model_face_hair_pants as FH      # noqa: E402
import feminine_model_face_rebuild as F          # noqa: E402
import feminine_model_face_variants as V         # noqa: E402

log = B.log
smoothstep = FH.smoothstep
HEAD = "mixamorig:Head"
MZ = F.MOUTH_Z
W_A = V.MOUTHS["A"]["W"]

# bone: (parent, (u, z) on the face or "eye" for the eye's centre, or a point)
BONES = {
    "lip_up": ("head", (0.0, 38.98)), "lip_up.L": ("head", (0.85, 38.92)),
    "lip_lo": ("jaw", (0.0, 38.1)), "lip_lo.L": ("jaw", (0.85, 38.2)),
    "lip_corner.L": ("head", (W_A, MZ)),
    "cheek.L": ("head", (3.3, 40.5)),
    "nostril.L": ("head", (0.62, 40.0)),
    "brow_in.L": ("head", (1.15, 43.85)), "brow_mid.L": ("head", (2.65, 44.3)),
    "brow_out.L": ("head", (4.1, 44.0)),
    "lid_up.L": ("head", "eye"), "lid_lo.L": ("head", "eye"),
    "tongue": ("jaw", None),
}
JAW_POOL = ("lip_lo", "lip_lo.L", "lip_lo.R", "tongue")
BLINK_UP, BLINK_LO = 58.0, 10.0          # Pose_Blink's lid turns (degrees)


def mirrored_bones():
    out = {}
    for name, (par, where) in BONES.items():
        out[name] = (par, where)
        if name.endswith(".L"):
            w = where if not isinstance(where, tuple) else (-where[0], where[1])
            out[name[:-2] + ".R"] = (par, w)
    return out


ALL_BONES = mirrored_bones()


# ================================================================ bones
def surface_point(caster, u, z):
    th = u / F.R0
    d = Vector((math.sin(th), -math.cos(th), 0.0))
    o = Vector((F.FACE_X0, F.AXIS_Y, z))
    hit = caster.ray_cast(o + d * 30.0, -d, 30.0)
    return np.array(hit[0]) if hit[0] is not None else np.array(F.uz_to_xyz(u, z, 6.0))


def make_caster(arm):
    Ps, Ts, off = [], [], 0
    for name in (B.MESH_NAME, "Nose_Straight", "Mouth_Full"):
        ob = bpy.data.objects[name]
        A = FH.rest_space(bpy.data.objects[B.MESH_NAME], arm)
        co, tri, _e = FH.mesh_arrays(ob.data)
        Ps.append(FH.to_rest(A, co))
        Ts.append(tri + off)
        off += len(co)
    return FH._bvh(np.concatenate(Ps), np.concatenate(Ts))


def add_face_bones(arm):
    caster = make_caster(arm)
    bpy.context.view_layer.objects.active = arm
    for o in bpy.context.view_layer.objects:
        o.select_set(o == arm)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.data.edit_bones
    for name, (par, where) in ALL_BONES.items():
        b = eb.get(name) or eb.new(name)
        if where == "eye":
            side = name[-1]
            e = eb[f"eye.{side}"]
            head = Vector(e.head)
            length = 1.0
        elif where is None:                              # the tongue: in the mouth
            head = Vector(F.uz_to_xyz(0.0, MZ - 0.25, float(np.linalg.norm(surface_point(caster, 0.0, MZ)[[0, 1]]
                                                                              - np.array([F.FACE_X0, F.AXIS_Y]))) - 1.1))
            length = 0.6
        else:
            head = Vector(surface_point(caster, *where))
            length = 0.5
        b.head = head
        b.tail = head + Vector((0.0, -length, 0.0))
        b.roll = 0.0
        b.parent = eb[HEAD] if par == "head" else eb["jaw"]
        b.use_connect = False
        b.use_deform = True
    bpy.ops.object.mode_set(mode='OBJECT')
    log(f"face bones: {len(ALL_BONES)} (+ jaw, eye.L/.R)")


# ================================================================ weights
def face_fields(u, z, ze, y, dep, W_eff, eyes):
    """Each face bone's share (0..1) of a vertex's head (or jaw) weight."""
    au = np.abs(u)
    left = smoothstep(-0.2, 0.2, u)
    right = 1.0 - left
    out = {}
    # eyelids: round each opening, the upper and lower lid; across the eye each
    # column gets the share of the turn that closes it (lid_profile), so the
    # lids meet right into the corners, and past the corners the lid line's
    # band closes like a zip (t) and fades out
    d_eye = np.full(len(u), np.inf)
    for side, (poly, prof) in eyes.items():
        pts = np.stack([u, z], 1)
        d = F.dist_to_poly(poly, pts)
        d = np.where(F.inside(poly, pts), -d, d)
        d_eye = np.minimum(d_eye, d)
        us, z_up, z_lo, g = prof
        past = np.maximum(np.maximum(us[0] - u, u - us[-1]), 0.0)
        gv = lid_share(us, g, u, d) * (1 - smoothstep(0.0, 0.35, past))
        zc = 0.5 * (np.interp(u, us, z_up) + np.interp(u, us, z_lo))
        hh = np.maximum(0.5 * (np.interp(u, us, z_up) - np.interp(u, us, z_lo)), 0.02 + 0.6 * past)
        t = np.clip((z - zc + hh) / (2 * hh), 0.0, 1.0)
        near = (y < 0.5)                                    # the face, not the back of the head
        out[f"lid_up.{side}"] = (1 - smoothstep(0.12, 0.7, d)) * gv * t * near
        out[f"lid_lo.{side}"] = (1 - smoothstep(0.08, 0.5, d)) * gv * (1 - t) * near
    # eyebrows: three bones along each brow sharing the brow's region
    zb = 43.9 + 0.35 * np.exp(-((au - 2.6) / 1.6) ** 2)
    env = (smoothstep(0.25, 0.9, au) * (1 - smoothstep(5.2, 6.3, au)) * np.exp(-((z - zb) / 0.85) ** 2)
           * smoothstep(0.3, 0.95, d_eye) * (y < 0.5))
    pb = [np.exp(-((au - c) / 0.75) ** 2) for c in (1.15, 2.65, 4.1)]
    sb = pb[0] + pb[1] + pb[2] + 1e-9
    for nm, p in zip(("brow_in", "brow_mid", "brow_out"), pb):
        out[f"{nm}.L"] = env * p / sb * left
        out[f"{nm}.R"] = env * p / sb * right
    # cheeks, nostrils
    ch = np.exp(-(((au - 3.3) / 0.95) ** 2 + ((z - 40.5) / 0.75) ** 2)) * smoothstep(0.15, 0.7, d_eye) * (y < 0.5)
    out["cheek.L"], out["cheek.R"] = ch * left, ch * right
    ns = np.exp(-(((au - 0.62) / 0.32) ** 2 + ((z - 40.0) / 0.3) ** 2)) * (y < 0.5)
    out["nostril.L"], out["nostril.R"] = ns * left, ns * right
    # lips: across the mouth's own width; the inner lip (not the deep pocket)
    un = u / W_eff
    aun = np.abs(un)
    deep = 1 - smoothstep(0.05, 0.3, dep)
    upper = smoothstep(-0.03, 0.03, ze - MZ)
    inner = 1 - smoothstep(0.8, 1.25, aun)
    pc, pl, pr = np.exp(-(un / 0.5) ** 2), np.exp(-((un - 0.62) / 0.4) ** 2), np.exp(-((un + 0.62) / 0.4) ** 2)
    sp = pc + pl + pr + 1e-9
    e_up = upper * np.exp(-((ze - MZ) / 0.75) ** 2) * inner * deep
    e_lo = (1 - upper) * np.exp(-((ze - MZ) / 0.9) ** 2) * inner * deep
    out["lip_up"], out["lip_up.L"], out["lip_up.R"] = e_up * pc / sp, e_up * pl / sp, e_up * pr / sp
    out["lip_lo"], out["lip_lo.L"], out["lip_lo.R"] = e_lo * pc / sp, e_lo * pl / sp, e_lo * pr / sp
    sig = np.where(aun < 1, 0.32, 0.6)
    fc = np.exp(-((aun - 1) / sig) ** 2 - ((ze - MZ) / 0.5) ** 2) * deep * (y < 0.5)
    out["lip_corner.L"], out["lip_corner.R"] = fc * (un > 0), fc * (un <= 0)
    return out


def poly_span(poly, x):
    """Lowest and highest z of a (u, z) outline at u = x."""
    a, b = poly, np.roll(poly, -1, 0)
    k = np.nonzero((np.minimum(a[:, 0], b[:, 0]) <= x) & (x <= np.maximum(a[:, 0], b[:, 0]))
                   & (a[:, 0] != b[:, 0]))[0]
    if len(k) == 0:
        j = int(np.argmin(np.abs(poly[:, 0] - x)))
        return poly[j, 1], poly[j, 1]
    zz = a[k, 1] + (x - a[k, 0]) / (b[k, 0] - a[k, 0]) * (b[k, 1] - a[k, 1])
    return zz.min(), zz.max()


def lid_profile(arm, body, poly, side):
    """The lid line of one eye across its width: (us, z_up, z_lo, g), where g
    is the share of Pose_Blink's turn that brings the upper and lower rim
    together in that column (the most closed column gets 1). The lids pivot on
    the eye's centre about X, so a column near a corner, closer to the pivot,
    needs nearly as much turn as the middle, not less."""
    A = FH.rest_space(body, arm)
    co, tri, _e = FH.mesh_arrays(body.data)
    P = FH.to_rest(A, co)
    u, z, _r = F.xyz_to_uzr(P)
    d = F.dist_to_poly(poly, np.stack([u, z], 1))
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    rim = np.unique(ue[cnt == 1])                      # the opening's rim: edges of one face
    rim = rim[(d[rim] < 0.12) & (P[rim, 1] < 0.5)]
    c = np.array(arm.data.bones[f"eye.{side}"].head_local)
    ur, zr = u[rim], z[rim]
    mid = np.array([0.5 * sum(poly_span(poly, x)) for x in ur])
    phi = np.arctan2(P[rim, 2] - c[2], -(P[rim, 1] - c[1]))     # up from straight ahead
    rho = np.hypot(P[rim, 2] - c[2], P[rim, 1] - c[1])
    corners = np.isin(np.arange(len(rim)), (np.argmin(ur), np.argmax(ur)))   # on both lids
    us = np.linspace(ur.min(), ur.max(), 241)
    ch = {}
    for key, m in (("up", (zr >= mid) | corners), ("lo", (zr < mid) | corners)):
        o = np.argsort(ur[m])
        ch[key] = [np.interp(us, ur[m][o], a[m][o]) for a in (zr, phi, rho)]
    gs = np.linspace(0.0, 1.0, 201)[None, :]
    z_up = ch["up"][2][:, None] * np.sin(ch["up"][1][:, None] - math.radians(BLINK_UP) * gs)
    z_lo = ch["lo"][2][:, None] * np.sin(ch["lo"][1][:, None] + math.radians(BLINK_LO) * gs)
    over = np.minimum(0.03, 0.15 * (ch["up"][0] - ch["lo"][0]))[:, None]
    shut = z_up <= z_lo - over                         # met, the upper lid a little over
    closest = np.argmin(z_up - z_lo, 1)                # where they cannot quite meet
    g = gs[0, np.where(shut.any(1), np.argmax(shut, 1), closest)]
    g = np.clip(g / g.max(), 0.0, 1.0)
    return us, ch["up"][0], ch["lo"][0], g


LID_SIG = (0.04, 0.1, 0.2, 0.35, 0.55)


def lid_share(us, g, u, d):
    """A lid profile's share at (u, distance d from the opening): exact on the
    rim, blurred along u further out, so the lid skin shears smoothly into
    the corners instead of creasing."""
    du = us[1] - us[0]
    cols = []
    for sig in LID_SIG:
        pad = int(np.ceil(3 * sig / du)) + 1
        x = np.concatenate([us[0] - du * np.arange(pad, 0, -1), us, us[-1] + du * np.arange(1, pad + 1)])
        k = np.exp(-0.5 * (np.arange(-pad, pad + 1) * du / sig) ** 2)
        gb = np.convolve(np.concatenate([np.zeros(pad), g, np.zeros(pad)]), k / k.sum(), 'same')
        cols.append(np.interp(u, x, gb))
    cols = np.stack(cols, 1)
    lev = np.interp(0.04 + 0.5 * np.clip(d, 0.0, None), LID_SIG, np.arange(len(LID_SIG)))
    i0 = np.floor(lev).astype(int)
    i1 = np.minimum(i0 + 1, len(LID_SIG) - 1)
    f = lev - i0
    rows = np.arange(len(u))
    return cols[rows, i0] * (1 - f) + cols[rows, i1] * f


def eye_setup(arm, body):
    """Each eye's opening outline and lid profile (the right one mirrors the
    left, so the lids stay symmetric)."""
    bd = V.Body(arm, body)
    L_uz, R_uz, _O = F.eye_openings_uz(V.face_r_of(bd))
    us, z_up, z_lo, g = lid_profile(arm, body, L_uz, "L")
    return {"L": (L_uz, (us, z_up, z_lo, g)),
            "R": (R_uz, (-us[::-1], z_up[::-1], z_lo[::-1], g[::-1]))}


def rig_objects():
    obs = [bpy.data.objects[B.MESH_NAME]]
    for ob in bpy.data.objects:
        if ob.type == 'MESH' and ob.get("face_rig") in ("skin", "tongue"):
            obs.append(ob)
    return obs


def point_attr(me, name, n):
    if name in me.attributes:
        a = np.empty(n, np.float32)
        me.attributes[name].data.foreach_get("value", a)
        return a.astype(float)
    return None


def weight_object(ob, arm, eyes, nose_ref):
    me = ob.data
    n = len(me.vertices)
    # every face part was made in the body's own space (and parts in switched-off
    # collections have no up-to-date world matrix)
    A = FH.rest_space(bpy.data.objects[B.MESH_NAME], arm)
    co, _t, _e = FH.mesh_arrays(me)
    P = FH.to_rest(A, co)
    if ob.name.startswith("Nose_") and nose_ref is not None and len(nose_ref) == n:
        P = nose_ref                       # every nose moves like the first
    u, z, _r = F.xyz_to_uzr(P)
    ze = point_attr(me, "z_eff", n)
    ze = z if ze is None else ze
    dep = point_attr(me, "mouth_depth", n)
    dep = np.zeros(n) if dep is None else dep
    W_eff = np.full(n, W_A)
    if "mouth_variant" in ob:
        Wv = V.MOUTHS[ob["mouth_variant"]]["W"]
        e = (u / V.R9_U) ** 2 + ((z - MZ) / V.R9_Z) ** 2
        W_eff = W_A + (Wv - W_A) * np.clip(1 - e, 0, 1)
    names = [g.name for g in ob.vertex_groups]
    W = np.zeros((n, len(names)))
    for v in me.vertices:
        for g in v.groups:
            W[v.index, g.group] = g.weight
    col = {nm: k for k, nm in enumerate(names)}

    def get(nm):
        return W[:, col[nm]] if nm in col else np.zeros(n)
    if ob.get("face_rig") == "tongue":
        total = sum(get(nm) for nm in names)
        new = {nm: np.zeros(n) for nm in names}
        new["tongue"] = total
    else:
        # the head region's weight, whatever it was split into before
        pool = get(HEAD) + get("jaw") + sum(get(nm) for nm in ALL_BONES)
        J = F.jaw_amount(u, ze, P[:, 1])
        head0, jaw0 = pool * (1 - J), pool * J
        f = face_fields(u, z, ze, P[:, 1], dep, W_eff, eyes)
        fc = np.clip(f["lip_corner.L"] + f["lip_corner.R"], 0, 1)
        new = {nm: W[:, k].copy() for nm, k in col.items()}
        for nm in ("lip_corner.L", "lip_corner.R"):
            new[nm] = (head0 + jaw0) * f[nm]
        head1, jaw1 = head0 * (1 - fc), jaw0 * (1 - fc)
        hb = [nm for nm in f if nm not in JAW_POOL and not nm.startswith("lip_corner")]
        jb = [nm for nm in f if nm in JAW_POOL]
        sh = sum(f[nm] for nm in hb)
        kh = np.where(sh > 1, 1 / np.maximum(sh, 1e-9), 1.0)
        sj = sum(f[nm] for nm in jb)
        kj = np.where(sj > 1, 1 / np.maximum(sj, 1e-9), 1.0)
        for nm in hb:
            new[nm] = head1 * f[nm] * kh
        for nm in jb:
            new[nm] = jaw1 * f[nm] * kj
        new[HEAD] = head1 * (1 - sh * kh)
        new["jaw"] = jaw1 * (1 - sj * kj)
    for nm, w in new.items():
        vg = ob.vertex_groups.get(nm)
        nz = np.nonzero(w > 1e-4)[0]
        if vg is None:
            if len(nz) == 0:
                continue
            vg = ob.vertex_groups.new(name=nm)
        zero = np.nonzero(w <= 1e-4)[0]
        if len(zero):
            vg.remove([int(i) for i in zero])
        for i in nz:
            vg.add([int(i)], float(w[i]), 'REPLACE')
    moved = sum(int((new[nm] > 1e-3).sum()) for nm in ALL_BONES if nm in new)
    return moved


# ================================================================ poses
# rest-space moves (dx, dy, dz) for the location bones (.L given; .R mirrored),
# degrees for jaw / lids / tongue (about local X)
EXPR = {
    "Neutral": {},
    "Smile": {"lip_corner.L": (0.20, 0.12, 0.30), "cheek.L": (0.04, -0.05, 0.17), "lid_lo.L": 7.0,
              "lip_up": (0, 0, 0.03), "lip_up.L": (0.06, 0.02, 0.07), "lip_lo.L": (0.05, 0.02, 0.02),
              "brow_mid.L": (0, 0, 0.04), "brow_out.L": (0, 0, 0.03), "nostril.L": (0.03, 0, 0.03)},
    "SmileOpen": {"lip_corner.L": (0.24, 0.12, 0.34), "cheek.L": (0.05, -0.06, 0.22), "lid_lo.L": 9.0,
                  "jaw": 7.0, "lip_up": (0, -0.02, 0.08), "lip_up.L": (0.07, 0.0, 0.11),
                  "lip_lo": (0, -0.02, -0.03), "lip_lo.L": (0.05, 0.0, -0.01),
                  "brow_mid.L": (0, 0, 0.06), "nostril.L": (0.04, 0, 0.05)},
    "Blink": {"lid_up.L": -BLINK_UP, "lid_lo.L": BLINK_LO, "brow_in.L": (0, 0, -0.04), "cheek.L": (0, 0, 0.03)},
    "Surprise": {"brow_in.L": (0, 0, 0.42), "brow_mid.L": (0, 0, 0.5), "brow_out.L": (0, 0, 0.34),
                 "lid_up.L": 8.0, "lid_lo.L": -3.0, "jaw": 11.0, "lip_corner.L": (-0.12, -0.05, 0.0),
                 "lip_up": (0, -0.04, 0.05), "lip_lo": (0, -0.04, -0.02)},
    "Sad": {"brow_in.L": (-0.04, 0, 0.24), "brow_mid.L": (0, 0, 0.06), "brow_out.L": (0, 0, -0.10),
            "lid_up.L": -8.0, "lip_corner.L": (0.02, 0.04, -0.22), "lip_lo": (0, -0.06, 0.06),
            "lip_lo.L": (0, -0.03, 0.03), "cheek.L": (0, 0, -0.04)},
    "Angry": {"brow_in.L": (-0.2, 0.05, -0.36), "brow_mid.L": (-0.05, 0.02, -0.18), "brow_out.L": (0, 0, 0.08),
              "lid_up.L": -14.0, "lid_lo.L": 5.0, "nostril.L": (0.06, 0, 0.08), "lip_up": (0, 0, 0.06),
              "lip_up.L": (0.02, 0, 0.1), "lip_corner.L": (0.04, 0.05, -0.12), "cheek.L": (0, 0, 0.06)},
    # mouth shapes for speech
    "AA": {"jaw": 13.0, "lip_up": (0, 0, 0.05), "lip_up.L": (0, 0, 0.04), "lip_corner.L": (-0.02, 0, -0.03)},
    "EE": {"jaw": 5.0, "lip_corner.L": (0.17, 0.08, 0.06), "lip_up": (0, 0, 0.05), "lip_up.L": (0.05, 0, 0.05),
           "lip_lo.L": (0.04, 0, -0.01)},
    "IH": {"jaw": 7.0, "lip_corner.L": (0.09, 0.04, 0.02), "lip_up": (0, 0, 0.04)},
    "OH": {"jaw": 10.0, "lip_corner.L": (-0.4, -0.2, 0.0), "lip_up": (0, -0.2, 0.04),
           "lip_lo": (0, -0.2, -0.02), "lip_up.L": (-0.14, -0.14, 0.02), "lip_lo.L": (-0.14, -0.14, 0)},
    "OO": {"jaw": 4.0, "lip_corner.L": (-0.62, -0.3, 0.0), "lip_up": (0, -0.34, -0.02),
           "lip_lo": (0, -0.34, 0.04), "lip_up.L": (-0.22, -0.26, 0), "lip_lo.L": (-0.22, -0.26, 0.02)},
    "MBP": {"jaw": 0.0, "lip_up": (0, -0.03, -0.035), "lip_lo": (0, -0.03, 0.035),
            "lip_up.L": (0, -0.02, -0.03), "lip_lo.L": (0, -0.02, 0.03), "lip_corner.L": (-0.03, 0, 0)},
    "FV": {"jaw": 4.0, "lip_lo": (0, 0.14, 0.13), "lip_lo.L": (0, 0.1, 0.1), "lip_up": (0, -0.02, 0.04)},
    "L": {"jaw": 8.0, "tongue": 22.0, "lip_up": (0, 0, 0.03)},
}
ROT_BONES = ("jaw", "tongue", "lid_up.L", "lid_up.R", "lid_lo.L", "lid_lo.R")


def expand(expr):
    """.L entries mirrored to .R (x flipped)."""
    out = {}
    for nm, val in expr.items():
        out[nm] = val
        if nm.endswith(".L"):
            out[nm[:-2] + ".R"] = val if not isinstance(val, tuple) else (-val[0], val[1], val[2])
    return out


def blend(parts):
    """Weighted sum of expressions: [(name or dict, weight)]."""
    tot = {}
    for e, w in parts:
        ex = expand(EXPR[e] if isinstance(e, str) else e)
        for nm, val in ex.items():
            if isinstance(val, tuple):
                p = tot.get(nm, (0.0, 0.0, 0.0))
                tot[nm] = tuple(a + w * b for a, b in zip(p, val))
            else:
                tot[nm] = tot.get(nm, 0.0) + w * val
    return tot


def apply_pose(arm, pose):
    """Set the face bones to a pose (all others of them to rest)."""
    for nm in list(ALL_BONES) + ["jaw"]:
        pb = arm.pose.bones[nm]
        pb.rotation_mode = 'XYZ'
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        val = pose.get(nm)
        if val is None:
            continue
        if nm in ROT_BONES:
            pb.rotation_euler = (math.radians(val), 0.0, 0.0)
        else:
            R = arm.data.bones[nm].matrix_local.to_3x3()
            pb.location = R.inverted() @ Vector(val)


def key_pose(arm, frame):
    for nm in list(ALL_BONES) + ["jaw"]:
        pb = arm.pose.bones[nm]
        if nm in ROT_BONES:
            pb.keyframe_insert("rotation_euler", frame=frame, group=nm)
        else:
            pb.keyframe_insert("location", frame=frame, group=nm)


def new_action(arm, name):
    if name in bpy.data.actions:
        bpy.data.actions.remove(bpy.data.actions[name])
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    arm.animation_data.action = act
    return act


def build_pose_library(arm):
    keep = arm.animation_data.action
    for name in EXPR:
        act = new_action(arm, f"Pose_{name}")
        apply_pose(arm, blend([(name, 1.0)]))
        key_pose(arm, 1)
        try:
            act.asset_mark()
        except Exception:                       # (no asset system in this build)
            pass
    arm.animation_data.action = keep
    log(f"poses: {', '.join(EXPR)}")


def animate(arm, name, keys, length):
    """keys: [(frame, [(expression, weight), ...])] -> an action, Bezier eased."""
    act = new_action(arm, name)
    for frame, parts in keys:
        apply_pose(arm, blend(parts))
        key_pose(arm, frame)
    act.frame_range = (1, length)
    return act


def smile_keys():
    return [
        (1, [("Neutral", 1)]),
        (10, [("Smile", 0.15)]),
        (22, [("Smile", 1.0)]),
        (40, [("Smile", 1.0)]),
        (44, [("Smile", 1.0), ("Blink", 1.0)]),
        (48, [("Smile", 1.0)]),
        (58, [("SmileOpen", 1.0)]),
        (76, [("SmileOpen", 1.0), ("Surprise", 0.08)]),
        (90, [("Smile", 1.0)]),
    ]


def talk_keys():
    """'Hi there! I'm ready - shall we go?' as mouth shapes, with blinks and brows."""
    seq = [(1, "MBP", 0.0), (5, "AA", 0.6), (8, "EE", 0.9), (11, "IH", 0.4), (14, "EE", 0.7),
           (18, "AA", 0.5), (21, "MBP", 1.0), (26, "AA", 0.9), (30, "EE", 0.6), (33, "IH", 0.5),
           (37, "AA", 0.8), (40, "IH", 0.6), (44, "EE", 0.8), (48, "MBP", 0.0), (56, "MBP", 0.0),
           (60, "EE", 0.7), (64, "AA", 1.0), (68, "L", 0.9), (71, "OO", 0.6), (75, "FV", 0.4),
           (79, "EE", 0.8), (84, "OH", 1.0), (89, "OO", 0.9), (94, "MBP", 0.0), (100, "IH", 0.5),
           (104, "OO", 0.8), (108, "OH", 1.0), (113, "OO", 0.7), (118, "MBP", 0.0), (130, "MBP", 0.0),
           (150, "MBP", 0.0)]
    brows = {1: 0.0, 6: 0.25, 16: 0.0, 60: 0.2, 70: 0.0, 104: 0.3, 116: 0.0}
    blinks = (47, 122)
    keys = []
    frames = sorted(set([f for f, _e, _w in seq] + list(brows) + [b + d for b in blinks for d in (-2, 0, 3)]))
    def brow_at(f):
        ks = sorted(brows)
        return float(np.interp(f, ks, [brows[k] for k in ks]))
    def viseme_at(f):
        fs = [s[0] for s in seq]
        i = int(np.searchsorted(fs, f, side="right") - 1)
        return seq[max(i, 0)]
    for f in frames:
        _f, vis, w = viseme_at(f)
        parts = [("Smile", 0.25), (vis, w)]
        b = brow_at(f)
        if b > 0:
            parts.append(({"brow_in.L": (0, 0, 0.30), "brow_mid.L": (0, 0, 0.34), "brow_out.L": (0, 0, 0.2)}, b))
        if any(f == bl for bl in blinks):
            parts.append(("Blink", 1.0))
        keys.append((f, parts))
    return keys


def setup_nla(arm, acts):
    ad = arm.animation_data
    for tr in list(ad.nla_tracks):
        if tr.name.startswith("Face_"):
            ad.nla_tracks.remove(tr)
    for i, act in enumerate(acts):
        tr = ad.nla_tracks.new()
        tr.name = act.name
        st = tr.strips.new(act.name, 1, act)
        st.blend_type = 'REPLACE'
        st.extrapolation = 'HOLD'
        tr.mute = i > 0
    log("animations: " + ", ".join(f"{a.name} ({int(a.frame_range[1])} frames)" for a in acts)
        + f" on NLA tracks ({acts[0].name} playing)")


def main():
    t0 = time.time()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out_path = os.path.abspath(argv[0]) if argv else bpy.data.filepath
    arm = bpy.data.objects[B.ARM_NAME]
    body = bpy.data.objects[B.MESH_NAME]
    if "Mouths" not in bpy.data.collections:
        raise RuntimeError("run feminine_model_face_variants.py first")
    sc = bpy.context.scene
    frame0 = sc.frame_current
    jump = arm.animation_data.action
    add_face_bones(arm)
    eyes = eye_setup(arm, body)
    nose_ref = None
    if "Nose_Straight" in bpy.data.objects:
        nob = bpy.data.objects["Nose_Straight"]
        co, _t, _e = FH.mesh_arrays(nob.data)
        nose_ref = FH.to_rest(FH.rest_space(body, arm), co)
    for ob in rig_objects():
        k = weight_object(ob, arm, eyes, nose_ref)
        log(f"weights: {ob.name}: {k} vertex weights on face bones")
    build_pose_library(arm)
    smile = animate(arm, "Face_Smile", smile_keys(), 90)
    talk = animate(arm, "Face_Talk", talk_keys(), 150)
    arm.animation_data.action = jump
    apply_pose(arm, {})
    setup_nla(arm, [smile, talk])
    sc.frame_end = max(sc.frame_end, 150)
    sc.frame_set(frame0)
    bpy.ops.wm.save_as_mainfile(filepath=out_path)
    log(f"saved {out_path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
    print("=== DONE ===")
