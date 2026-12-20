"""Mixamo-compatible skeleton (mixamorig:*), full repo-compatible face rig,
secondary breast/hair bones, clean 4-bone-max GPU skin weights, and built-in
expression & deformation test poses.
"""

import math
import bpy
import numpy as np
from mathutils import Vector, Euler
from mathutils.bvhtree import BVHTree

from . import proportions as P
from .math_utils import smoothstep, gauss

H = P.HEAD


# =====================================================================
# 1. BUILD ARMATURE (MIXAMO + FULL FACE RIG + SECONDARY BONES)
# =====================================================================
def build_armature(name="Armature"):
    """Create Mixamo-compatible + Face Rig + Secondary motion Armature in upright T-pose."""
    arm_data = bpy.data.armatures.new(name)
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def add_bone(bname, head, tail, parent=None, connect=False, roll=0.0):
        b = eb.new(bname)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if (b.tail - b.head).length < 1e-4:
            b.tail = b.head + Vector((0.0, 0.0, 0.02))
        b.roll = roll
        if parent is not None:
            b.parent = eb[parent] if isinstance(parent, str) else parent
            b.use_connect = connect
        return b

    J = P.BONE_JOINTS

    # --- Spine & Head ---
    add_bone("mixamorig:Hips",   J["Hips"],   J["Spine"],  None)
    add_bone("mixamorig:Spine",  J["Spine"],  J["Spine1"], "mixamorig:Hips", connect=True)
    add_bone("mixamorig:Spine1", J["Spine1"], J["Spine2"], "mixamorig:Spine", connect=True)
    add_bone("mixamorig:Spine2", J["Spine2"], J["Neck"],   "mixamorig:Spine1", connect=True)
    add_bone("mixamorig:Neck",   J["Neck"],   J["Head"],   "mixamorig:Spine2", connect=True)
    add_bone("mixamorig:Head",   J["Head"],   (0.0, 0.002, 1.630), "mixamorig:Neck", connect=True)
    add_bone("mixamorig:HeadTop_End", (0.0, 0.002, 1.630), J["HeadTop_End"], "mixamorig:Head", connect=True)

    # --- Left & Right Arms + Full 5-Finger Mixamo Hands ---
    for side, pref in ((+1.0, "Left"), (-1.0, "Right")):
        def sx(pt):
            return (side * pt[0], pt[1], pt[2])

        sh = sx(J["LeftShoulder"])
        ar = sx(J["LeftArm"])
        fa = sx(J["LeftForeArm"])
        ha = sx(J["LeftHand"])
        ht = (side * 0.620, 0.006, 1.350)

        add_bone(f"mixamorig:{pref}Shoulder", sh, ar, "mixamorig:Spine2", connect=False)
        add_bone(f"mixamorig:{pref}Arm",      ar, fa, f"mixamorig:{pref}Shoulder", connect=True)
        add_bone(f"mixamorig:{pref}ForeArm",  fa, ha, f"mixamorig:{pref}Arm", connect=True)
        add_bone(f"mixamorig:{pref}Hand",     ha, ht, f"mixamorig:{pref}ForeArm", connect=True)

        # Thumb (4 Mixamo bones: Thumb1..4 along sculpted thumb axis)
        th_pts = [
            (side * 0.562, -0.022, 1.348),
            (side * 0.586, -0.046, 1.340),
            (side * 0.606, -0.068, 1.333),
            (side * 0.622, -0.084, 1.326),
            (side * 0.632, -0.094, 1.322),
        ]
        par = f"mixamorig:{pref}Hand"
        for k in range(4):
            bn = f"mixamorig:{pref}HandThumb{k + 1}"
            add_bone(bn, th_pts[k], th_pts[k + 1], par, connect=(k > 0))
            par = bn

        # 4 Fingers (Index, Middle, Ring, Pinky — 4 Mixamo bones each!)
        f_defs = [
            ("Index",  -0.029, 0.621, 0.068, -0.005, 0.009),
            ("Middle", -0.007, 0.624, 0.075, -0.001, 0.011),
            ("Ring",   +0.014, 0.620, 0.069, +0.003, 0.012),
            ("Pinky",  +0.032, 0.614, 0.055, +0.007, 0.011),
        ]
        for fname, y0, x0, flen, splay, drop in f_defs:
            fracs = [0.0, 0.44, 0.74, 0.96, 1.08]
            fpts = [
                (side * (x0 + flen * fr), 0.006 + y0 + splay * fr, 1.351 - drop * (fr ** 1.6))
                for fr in fracs
            ]
            par = f"mixamorig:{pref}Hand"
            for k in range(4):
                bn = f"mixamorig:{pref}Hand{fname}{k + 1}"
                add_bone(bn, fpts[k], fpts[k + 1], par, connect=(k > 0))
                par = bn

    # --- Left & Right Legs + Feet ---
    for side, pref in ((+1.0, "Left"), (-1.0, "Right")):
        def sx(pt):
            return (side * pt[0], pt[1], pt[2])

        ul = sx(J["LeftUpLeg"])
        lg = sx(J["LeftLeg"])
        ft = sx(J["LeftFoot"])
        tb = sx(J["LeftToeBase"])
        te = sx(J["LeftToe_End"])
        t_tip = (side * J["LeftToe_End"][0], J["LeftToe_End"][1] - 0.018, 0.010)

        add_bone(f"mixamorig:{pref}UpLeg",   ul, lg, "mixamorig:Hips", connect=False)
        add_bone(f"mixamorig:{pref}Leg",     lg, ft, f"mixamorig:{pref}UpLeg", connect=True)
        add_bone(f"mixamorig:{pref}Foot",    ft, tb, f"mixamorig:{pref}Leg", connect=True)
        add_bone(f"mixamorig:{pref}ToeBase", tb, te, f"mixamorig:{pref}Foot", connect=True)
        add_bone(f"mixamorig:{pref}Toe_End", te, t_tip, f"mixamorig:{pref}ToeBase", connect=True)

    # --- Secondary Soft-Tissue & Hair Bones ---
    for side, sfx in ((+1.0, ".L"), (-1.0, ".R")):
        add_bone(f"jig_breast{sfx}",
                 (side * P.BREAST_X, -0.082, P.BREAST_Z),
                 (side * P.BREAST_X, -0.148, P.BREAST_Z - 0.008),
                 "mixamorig:Spine2")

    # 4 Hair sway chains (front-left, front-right, back-left, back-right) under mixamorig:Head
    hair_chains = [
        ("hair_FL", (+0.082, -0.024, 1.560), (+0.092, -0.055, 1.430), (+0.082, -0.105, 1.300)),
        ("hair_FR", (-0.082, -0.024, 1.560), (-0.092, -0.055, 1.430), (-0.082, -0.105, 1.300)),
        ("hair_BL", (+0.055, +0.115, 1.560), (+0.068, +0.132, 1.390), (+0.050, +0.128, 1.210)),
        ("hair_BR", (-0.055, +0.115, 1.560), (-0.068, +0.132, 1.390), (-0.050, +0.128, 1.210)),
    ]
    for hname, p0, p1, p2 in hair_chains:
        add_bone(f"{hname}_1", p0, p1, "mixamorig:Head")
        add_bone(f"{hname}_2", p1, p2, f"{hname}_1", connect=True)

    # --- Repo-Compatible Full Face Rig (all under mixamorig:Head / jaw) ---
    mz, my = H["mouth_z"], H["mouth_y"]
    add_bone("jaw", (0.0, -0.006, mz + 0.018), (0.0, H["chin_y"], H["chin_z"]), "mixamorig:Head")
    add_bone("tongue", (0.0, my + 0.030, mz - 0.004), (0.0, my + 0.010, mz - 0.004), "jaw")

    def add_face_bone(bname, pos, parent="mixamorig:Head", length=0.018):
        p = Vector(pos)
        return add_bone(bname, p, p + Vector((0.0, -length, 0.0)), parent, connect=False)

    add_face_bone("lip_up", (0.0, my - 0.005, mz + 0.005), "mixamorig:Head")
    add_face_bone("lip_lo", (0.0, my - 0.004, mz - 0.006), "jaw")

    bz = H["brow_z"]
    for side, sfx in ((+1.0, ".L"), (-1.0, ".R")):
        ec = Vector((side * H["eye_x"], H["eye_y"], H["eye_z"]))
        add_face_bone(f"eye{sfx}", ec, "mixamorig:Head", length=0.022)
        add_face_bone(f"lid_up{sfx}", ec, "mixamorig:Head", length=0.020)
        add_face_bone(f"lid_lo{sfx}", ec, "mixamorig:Head", length=0.020)

        add_face_bone(f"lip_up{sfx}", (side * 0.010, my - 0.003, mz + 0.004), "mixamorig:Head")
        add_face_bone(f"lip_lo{sfx}", (side * 0.010, my - 0.003, mz - 0.005), "jaw")
        add_face_bone(f"lip_corner{sfx}", (side * H["mouth_hw"], my + 0.011, mz + 0.001), "mixamorig:Head")
        add_face_bone(f"cheek{sfx}", (side * 0.043, -0.066, H["eye_z"] - 0.024), "mixamorig:Head")
        add_face_bone(f"nostril{sfx}", (side * 0.010, -0.085, H["nose_base_z"] + 0.004), "mixamorig:Head")

        add_face_bone(f"brow_in{sfx}",  (side * 0.015, -0.080, bz - 0.001), "mixamorig:Head")
        add_face_bone(f"brow_mid{sfx}", (side * 0.031, -0.076, bz + 0.003), "mixamorig:Head")
        add_face_bone(f"brow_out{sfx}", (side * 0.046, -0.066, bz - 0.001), "mixamorig:Head")

    bpy.ops.object.mode_set(mode="OBJECT")
    arm_obj.show_in_front = True
    print(f"[rig] Built Mixamo + Face Rig Armature: {len(arm_data.bones)} bones")
    return arm_obj


# =====================================================================
# 2. CLEAN ANALYTICAL + DIFFUSED SKIN WEIGHTS (MAX 4 BONES / VERTEX!)
# =====================================================================
def _bind_object(obj, arm_obj):
    obj.parent = arm_obj
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    mod.use_vertex_groups = True


def _assign_weights_dict(obj, vert_weights, max_bones=4):
    """Write normalized vertex-group weights (clamped to top max_bones per vertex for game engines!)."""
    obj.vertex_groups.clear()
    vg_cache = {}

    def get_vg(bname):
        vg = vg_cache.get(bname)
        if vg is None:
            vg = obj.vertex_groups.new(name=bname)
            vg_cache[bname] = vg
        return vg

    for v_idx, wdict in enumerate(vert_weights):
        items = [(bn, float(w)) for bn, w in wdict.items() if w > 1e-4]
        if not items:
            items = [("mixamorig:Hips", 1.0)]
        # Keep top max_bones for strict GPU skinning compatibility!
        items.sort(key=lambda kv: -kv[1])
        items = items[:max_bones]
        s = sum(w for _, w in items)
        for bn, w in items:
            get_vg(bn).add([v_idx], w / s, "REPLACE")


def _weight_body_mesh(body_obj, arm_obj):
    """Compute silky-smooth, zero-cross-bleed anatomical weights for the seamless Body+Head mesh."""
    me = body_obj.data
    n = len(me.vertices)
    all_w = [None] * n

    # Precompute finger bone segments for exact finger assignment
    eb = arm_obj.data.bones
    finger_segs = {}
    for pref in ("Left", "Right"):
        segs = []
        for fn in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            for k in range(1, 4):  # bones 1, 2, 3 deform; bone 4 is tip leaf
                bn = f"mixamorig:{pref}Hand{fn}{k}"
                b = eb[bn]
                segs.append((bn, b.head_local.copy(), b.tail_local.copy()))
        finger_segs[pref] = segs

    mz = H["mouth_z"]
    my = H["mouth_y"]
    mw = H["mouth_hw"]

    for idx, v in enumerate(me.vertices):
        co = v.co
        x, y, z = co.x, co.y, co.z
        ax = abs(x)
        side = 1.0 if x >= 0.0 else -1.0
        pref = "Left" if x >= 0.0 else "Right"
        sfx = ".L" if x >= 0.0 else ".R"
        w = {}

        # ---------------------------------------------------------
        # REGION A: HEAD & FACE (z > 1.440 and ax < 0.13)
        # ---------------------------------------------------------
        if z > 1.445 and ax < 0.13:
            w_neck = 1.0 - smoothstep(1.445, 1.488, z)
            w_head = 1.0 - w_neck

            # Jaw weight: chin + lower lip + lower jaw + lower oral cavity floor!
            # Exact geometric match to head_mesh.py slit_z so upper lip gets 0% jaw, lower lip 100% jaw!
            t_lip = min(1.0, ax / max(mw, 1e-4))
            slit_z = mz - 0.0004 * gauss(t_lip, 0.0, 0.24) + 0.0012 * (t_lip ** 2.1)
            if y < -0.012 and z < slit_z + 0.00004 and ax < 0.056:
                # Razor-sharp split strictly between upper (+0.00008) & lower (-0.00008) lip slit rings!
                jaw_z = smoothstep(slit_z + 0.00002, slit_z - 0.00006, z)
                jaw_x = 1.0 - smoothstep(0.032, 0.056, ax)
                jaw_y = smoothstep(-0.005, -0.038, y)
                jaw_bot = smoothstep(1.466, 1.482, z)  # blend cleanly into neck below chin!
                w_jaw = 0.92 * jaw_z * jaw_x * jaw_y * jaw_bot * w_head
            else:
                w_jaw = 0.0

            w_head_rem = max(0.0, w_head - w_jaw)

            # Face expression bones (carved cleanly out of w_head_rem or w_jaw!)
            if y < -0.042 and z > 1.485:
                # 1. Eyelids (rotate cleanly over eyeball, strictly below eyebrows so Blink never tugs brows!)
                ex = side * H["eye_x"]
                ez = H["eye_z"]
                d_eye = math.hypot((x - ex) / 0.019, (z - ez) / 0.0105)
                if d_eye < 1.15 and y < -0.054:
                    # Split cleanly across almond horizontal midline
                    t_e = (side * (x - ex) + 0.015) / 0.030
                    mid_ez = ez + H["eye_tilt"] * (max(0.0, min(1.0, t_e)) - 0.35)
                    lid_env = (1.0 - smoothstep(0.68, 1.15, d_eye)) * smoothstep(-0.054, -0.064, y)
                    if z >= mid_ez:
                        lu = 0.97 * lid_env * smoothstep(mid_ez - 0.0005, mid_ez + 0.0010, z)
                        w[f"lid_up{sfx}"] = lu * w_head_rem
                        w_head_rem *= (1.0 - lu)
                    else:
                        ll = 0.82 * lid_env * smoothstep(mid_ez + 0.0005, mid_ez - 0.0010, z)
                        w[f"lid_lo{sfx}"] = ll * w_head_rem
                        w_head_rem *= (1.0 - ll)

                # 2. Eyebrows (brow_in, brow_mid, brow_out — strictly above upper eyelid crease!)
                bz_w = H["brow_z"]
                if (bz_w - 0.010) < z < (bz_w + 0.020) and ax < 0.060 and y < -0.050:
                    bz = gauss(z, bz_w, 0.0082) * smoothstep(bz_w - 0.010, bz_w - 0.004, z)
                    b_in = 0.65 * bz * gauss(ax, 0.015, 0.010)
                    b_mid = 0.65 * bz * gauss(ax, 0.031, 0.011)
                    b_out = 0.65 * bz * gauss(ax, 0.046, 0.011)
                    bsum = min(0.85, b_in + b_mid + b_out)
                    if bsum > 0.02:
                        sc = bsum / (b_in + b_mid + b_out)
                        w[f"brow_in{sfx}"] = b_in * sc * w_head_rem
                        w[f"brow_mid{sfx}"] = b_mid * sc * w_head_rem
                        w[f"brow_out{sfx}"] = b_out * sc * w_head_rem
                        w_head_rem *= (1.0 - bsum)

                # 3. Mouth corners (smile / frown / wide / pucker!)
                d_cor = math.hypot((ax - mw) / 0.014, (z - (mz + 0.001)) / 0.012)
                if d_cor < 1.0:
                    wc = 0.72 * ((1.0 - d_cor * d_cor) ** 1.5)
                    # Blend corner across both head and jaw pools cleanly
                    w[f"lip_corner{sfx}"] = wc * (w_head_rem + w_jaw)
                    w_head_rem *= (1.0 - wc)
                    w_jaw *= (1.0 - wc)

                # 4. Upper & Lower Lip expressiveness
                if z >= slit_z and abs(z - (mz + 0.005)) < 0.012 and ax < mw * 1.05:
                    wu = 0.55 * gauss(z, mz + 0.005, 0.006) * (1.0 - smoothstep(mw * 0.6, mw * 1.05, ax))
                    if ax < 0.008:
                        w["lip_up"] = wu * w_head_rem
                    else:
                        w[f"lip_up{sfx}"] = wu * w_head_rem
                    w_head_rem *= (1.0 - wu)
                elif z < slit_z and abs(z - (mz - 0.006)) < 0.012 and ax < mw * 1.05 and w_jaw > 0.05:
                    wl = 0.55 * gauss(z, mz - 0.006, 0.006) * (1.0 - smoothstep(mw * 0.6, mw * 1.05, ax))
                    if ax < 0.008:
                        w["lip_lo"] = wl * w_jaw
                    else:
                        w[f"lip_lo{sfx}"] = wl * w_jaw
                    w_jaw *= (1.0 - wl)

                # 5. Cheeks (lift cleanly on smile!)
                d_chk = math.hypot((ax - 0.044) / 0.022, (z - (H["eye_z"] - 0.024)) / 0.020)
                if d_chk < 1.0:
                    wch = 0.58 * ((1.0 - d_chk * d_chk) ** 1.6)
                    w[f"cheek{sfx}"] = wch * w_head_rem
                    w_head_rem *= (1.0 - wch)

                # 6. Nostrils
                d_nos = math.hypot((ax - 0.011) / 0.009, (z - (H["nose_base_z"] + 0.004)) / 0.009)
                if d_nos < 1.0:
                    wn = 0.55 * ((1.0 - d_nos * d_nos) ** 1.6)
                    w[f"nostril{sfx}"] = wn * w_head_rem
                    w_head_rem *= (1.0 - wn)

            w["mixamorig:Neck"] = w_neck
            w["mixamorig:Head"] = w_head_rem
            if w_jaw > 1e-4:
                w["jaw"] = w_jaw

        # ---------------------------------------------------------
        # REGION B: ARMS & 5-FINGER HANDS (ax > 0.132 and z > 1.24)
        # ---------------------------------------------------------
        elif ax > 0.132 and z > 1.24:
            if ax > 0.598 or (ax > 0.548 and y < -0.024):
                # Hand / Fingers: assign cleanly to nearest finger bone segment (or Hand palm!)
                best_d = 1e9
                best_bn = f"mixamorig:{pref}Hand"
                # Check distance to each finger bone segment
                scores = []
                for bn, h_pt, t_pt in finger_segs[pref]:
                    ab = t_pt - h_pt
                    t_proj = max(0.0, min(1.0, (co - h_pt).dot(ab) / max(ab.length_squared, 1e-8)))
                    closest = h_pt + ab * t_proj
                    d = (co - closest).length
                    scores.append((d, bn))
                scores.sort(key=lambda s: s[0])
                d0, bn0 = scores[0]
                if d0 < 0.024:
                    # Sharp softmax among top 2 bones of the SAME finger (zero bleed across neighboring fingers!)
                    f_prefix = bn0[:-1]  # e.g. mixamorig:LeftHandIndex
                    same_f = [(d, bn) for d, bn in scores if bn.startswith(f_prefix)][:2]
                    # Blend gently back to Hand at MCP knuckle root!
                    w_palm = 1.0 - smoothstep(0.600, 0.628, ax) if "Thumb" not in bn0 else (1.0 - smoothstep(-0.022, -0.042, y))
                    if len(same_f) == 2 and same_f[1][0] < 0.032:
                        s0 = math.exp(-same_f[0][0] / 0.008)
                        s1 = math.exp(-same_f[1][0] / 0.008)
                        w[same_f[0][1]] = (1.0 - w_palm) * s0 / (s0 + s1)
                        w[same_f[1][1]] = (1.0 - w_palm) * s1 / (s0 + s1)
                    else:
                        w[bn0] = 1.0 - w_palm
                    if w_palm > 1e-4:
                        w[f"mixamorig:{pref}Hand"] = w_palm
                else:
                    w[f"mixamorig:{pref}Hand"] = 1.0
            else:
                # Shoulder -> Upper Arm -> Forearm -> Wrist (smooth anatomical transitions!)
                t_arm = smoothstep(0.128, 0.178, ax)
                t_elb = smoothstep(0.328, 0.376, ax)
                t_wri = smoothstep(0.524, 0.556, ax)
                w_sh = 1.0 - t_arm
                w_ua = t_arm * (1.0 - t_elb)
                w_fa = t_elb * (1.0 - t_wri)
                w_ha = t_wri
                w[f"mixamorig:{pref}Shoulder"] = w_sh
                w[f"mixamorig:{pref}Arm"] = w_ua
                w[f"mixamorig:{pref}ForeArm"] = w_fa
                w[f"mixamorig:{pref}Hand"] = w_ha

        # ---------------------------------------------------------
        # REGION C & D UNIFIED: TORSO, PELVIS, HIPS, LEGS & FEET
        # (C1-smooth hip/groin/thigh transition — ZERO step cliff at pelvis/thigh boundary!)
        # ---------------------------------------------------------
        else:
            # Smooth vertical spine chain (Hips -> Spine -> Spine1 -> Spine2 -> Neck)
            s_hips   = 1.0 - smoothstep(0.955, 1.055, z)
            s_spine  = smoothstep(0.955, 1.055, z) * (1.0 - smoothstep(1.060, 1.155, z))
            s_spine1 = smoothstep(1.060, 1.155, z) * (1.0 - smoothstep(1.170, 1.265, z))
            s_spine2 = smoothstep(1.170, 1.265, z) * (1.0 - smoothstep(1.380, 1.430, z))
            s_neck   = smoothstep(1.380, 1.430, z)

            # Smooth anatomical hip-crease contour (higher on outer hip, lower at inner groin, symmetric at midline!)
            z_groin = 0.798
            z_mid = 0.822 + 0.058 * smoothstep(0.015, 0.145, ax) + 0.014 * smoothstep(0.02, -0.09, y)
            t_leg_z = 1.0 - smoothstep(z_mid - 0.056, z_mid + 0.068, z)
            center_hip = (1.0 - smoothstep(0.006, 0.040, ax)) * smoothstep(z_groin - 0.036, z_groin + 0.014, z)
            w_leg = t_leg_z * (1.0 - 0.78 * center_hip)

            if w_leg > 1e-4:
                t_knee = 1.0 - smoothstep(0.455, 0.515, z)
                t_ank = 1.0 - smoothstep(0.068, 0.118, z)
                t_toe = smoothstep(-0.072, -0.105, y) * t_ank
                w_upleg = w_leg * (1.0 - t_knee)
                # Mirror-symmetric L/R blend strictly on the perineal midline above thighs (z >= z_groin - 0.010)
                if ax < 0.022 and z >= z_groin - 0.010 and t_knee < 1e-4:
                    f_opp = 0.5 * (1.0 - smoothstep(0.000, 0.022, ax))
                    opp = "Right" if pref == "Left" else "Left"
                    w[f"mixamorig:{pref}UpLeg"] = w_upleg * (1.0 - f_opp)
                    if f_opp > 1e-4:
                        w[f"mixamorig:{opp}UpLeg"] = w_upleg * f_opp
                else:
                    w[f"mixamorig:{pref}UpLeg"] = w_upleg
                if t_knee > 1e-4:
                    w[f"mixamorig:{pref}Leg"] = w_leg * t_knee * (1.0 - t_ank)
                if t_ank > 1e-4:
                    w[f"mixamorig:{pref}Foot"] = w_leg * t_knee * t_ank * (1.0 - t_toe)
                if t_toe > 1e-4:
                    w[f"mixamorig:{pref}ToeBase"] = w_leg * t_knee * t_ank * t_toe

            s_scale = 1.0 - w_leg
            if s_scale > 1e-4:
                # Smooth clavicle/shoulder blend on outer upper chest/back (z=1.30..1.42, ax > 0.06)
                sh_blend = smoothstep(0.065, 0.135, ax) * smoothstep(1.290, 1.345, z) * (1.0 - smoothstep(1.405, 1.435, z))
                if sh_blend > 0.01:
                    w[f"mixamorig:{pref}Shoulder"] = sh_blend * 0.72 * s_scale
                    s_scale *= (1.0 - sh_blend * 0.72)

                # Subtle breast secondary bone influence on forward breast mounds (cleanly split from Spine2!)
                if y < -0.072 and 1.175 < z < 1.342 and 0.012 < ax < 0.144:
                    d_br = math.hypot((ax - P.BREAST_X) / 0.068, (z - P.BREAST_Z) / 0.068)
                    if d_br < 1.0:
                        wb = 0.52 * ((1.0 - d_br * d_br) ** 1.4) * smoothstep(-0.072, -0.115, y)
                        w[f"jig_breast{sfx}"] = wb * s_spine2 * s_scale
                        s_spine2 *= (1.0 - wb)

                w["mixamorig:Hips"] = s_hips * s_scale
                w["mixamorig:Spine"] = s_spine * s_scale
                w["mixamorig:Spine1"] = s_spine1 * s_scale
                w["mixamorig:Spine2"] = s_spine2 * s_scale
                w["mixamorig:Neck"] = s_neck * s_scale

        all_w[idx] = w

    _assign_weights_dict(body_obj, all_w, max_bones=4)
    _bind_object(body_obj, arm_obj)


def _barycentric_on_tri(p, a, b, c):
    """Exact clamped barycentric weights (w0, w1, w2) of point p projected onto triangle (a, b, c)."""
    v0 = b - a
    v1 = c - a
    v2 = p - a
    d00 = v0.dot(v0)
    d01 = v0.dot(v1)
    d11 = v1.dot(v1)
    d20 = v2.dot(v0)
    d21 = v2.dot(v1)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-12:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    u = max(0.0, u)
    v = max(0.0, v)
    w = max(0.0, w)
    s = u + v + w
    if s < 1e-10:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (u / s, v / s, w / s)


def _transfer_weights_from_body(target_obj, body_obj, arm_obj, exclude_prefixes=(), region=None):
    """Transfer exact triangle-barycentric skin weights from Body onto Wardrobe/Lashes/Brows.

    Supports region isolation so clothing stays 100% skin-locked during extreme animations:
      - region='torso': excludes T-pose arm triangles (|x| >= 0.132, z > 1.24) so tops/straps never grab arm weights.
      - region='lower_body': isolates left vs right leg/hip triangles (respecting optional 'cloth_side' vertex
        attribute) and mirrors midline vertices symmetrically so briefs/shorts/pants never cross-bleed or tear!
      - Respects optional 'hem_pair' int attribute so rolled inner hem lips inherit exact outer-hem weights.
    """
    bme = body_obj.data
    bme.calc_loop_triangles()
    b_verts = [v.co.copy() for v in bme.vertices]
    b_tris = [tuple(t.vertices) for t in bme.loop_triangles]

    if region == "torso":
        torso_tris = [
            tri for tri in b_tris
            if not (max(abs(b_verts[i].x) for i in tri) >= 0.132 and min(b_verts[i].z for i in tri) > 1.235)
        ]
        bvh_all = BVHTree.FromPolygons(b_verts, torso_tris, all_triangles=True)
        tris_all = torso_tris
    else:
        bvh_all = BVHTree.FromPolygons(b_verts, b_tris, all_triangles=True)
        tris_all = b_tris

    bvh_left = bvh_right = None
    tris_l, tris_r = [], []
    if region == "lower_body":
        for tri in b_tris:
            if min(b_verts[i].z for i in tri) > 1.15:
                continue
            cx = (b_verts[tri[0]].x + b_verts[tri[1]].x + b_verts[tri[2]].x) / 3.0
            if cx >= -0.001:
                tris_l.append(tri)
            if cx <= +0.001:
                tris_r.append(tri)
        bvh_left = BVHTree.FromPolygons(b_verts, tris_l, all_triangles=True)
        bvh_right = BVHTree.FromPolygons(b_verts, tris_r, all_triangles=True)

    vg_names = [vg.name for vg in body_obj.vertex_groups]
    body_w = [
        {vg_names[g.group]: g.weight for g in v.groups if g.weight > 1e-4}
        for v in bme.vertices
    ]

    tme = target_obj.data
    tme.calc_loop_triangles()
    n_v = len(tme.vertices)
    out_attr = tme.attributes.get("cloth_outer")
    if out_attr is not None:
        out_vals = [1.0] * n_v
        out_attr.data.foreach_get("value", out_vals)
        outer_v = {i for i, val in enumerate(out_vals) if val > 0.5}
    else:
        outer_v = set(range(n_v))

    # Pure outer-shell vertex normals (uncontaminated by folded inner hem lips)
    t_nors = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
    for t in tme.loop_triangles:
        a, b, c = t.vertices
        if a in outer_v and b in outer_v and c in outer_v:
            fn = (tme.vertices[b].co - tme.vertices[a].co).cross(tme.vertices[c].co - tme.vertices[a].co)
            t_nors[a] += fn
            t_nors[b] += fn
            t_nors[c] += fn
    for i in range(n_v):
        if t_nors[i].length > 1e-8:
            t_nors[i].normalize()
        else:
            t_nors[i] = tme.vertices[i].normal.copy().normalized()

    def _sample_bvh(bvh_u, tris_u, pt, nor=None):
        loc = None
        tri_idx = None
        if nor is not None and nor.length > 0.5:
            rloc, rnor, rti, _ = bvh_u.ray_cast(pt + nor * 0.004, -nor, 0.032)
            if rloc is not None and rnor.dot(nor) > 0.15:
                loc, tri_idx = rloc, rti
        if tri_idx is None:
            loc, _, tri_idx, _ = bvh_u.find_nearest(pt)
        if tri_idx is None:
            return None
        i0, i1, i2 = tris_u[tri_idx]
        w0, w1, w2 = _barycentric_on_tri(loc, b_verts[i0], b_verts[i1], b_verts[i2])
        comb = {}
        for vi, fac in ((i0, w0), (i1, w1), (i2, w2)):
            if fac <= 1e-6:
                continue
            for bn, wv in body_w[vi].items():
                if exclude_prefixes and any(bn.startswith(p) for p in exclude_prefixes):
                    comb["mixamorig:Head"] = comb.get("mixamorig:Head", 0.0) + wv * fac
                else:
                    comb[bn] = comb.get(bn, 0.0) + wv * fac
        return comb

    side_attr = tme.attributes.get("cloth_side")
    side_vals = [0.0] * n_v
    if side_attr is not None:
        side_attr.data.foreach_get("value", side_vals)

    hem_attr = tme.attributes.get("hem_pair")
    hem_pairs = [-1] * n_v
    if hem_attr is not None:
        hem_attr.data.foreach_get("value", hem_pairs)

    out_w = []
    for idx, v in enumerate(tme.vertices):
        nor_i = t_nors[idx] if region in ("torso", "lower_body") else None
        if region == "lower_body":
            sv = side_vals[idx]
            if sv > 0.5:
                comb = _sample_bvh(bvh_left, tris_l, v.co, nor_i)
            elif sv < -0.5:
                comb = _sample_bvh(bvh_right, tris_r, v.co, nor_i)
            elif abs(v.co.x) <= 0.0025:
                # Mirror-symmetric sampling right on the sagittal midline
                cl = _sample_bvh(bvh_left, tris_l, v.co, nor_i) or {}
                cr = _sample_bvh(bvh_right, tris_r, v.co, nor_i) or {}
                comb = {}
                for bn in set(cl.keys()) | set(cr.keys()):
                    comb[bn] = 0.5 * cl.get(bn, 0.0) + 0.5 * cr.get(bn, 0.0)
            elif v.co.x > 0.0:
                comb = _sample_bvh(bvh_left, tris_l, v.co, nor_i)
            else:
                comb = _sample_bvh(bvh_right, tris_r, v.co, nor_i)
        else:
            comb = _sample_bvh(bvh_all, tris_all, v.co, nor_i)

        out_w.append(comb if comb else {"mixamorig:Spine2": 1.0})

    # Lock rolled inner hem lip vertices to their exact paired outer hem vertex weights!
    for idx, pair_idx in enumerate(hem_pairs):
        if 0 <= pair_idx < n_v:
            out_w[idx] = dict(out_w[pair_idx])

    _assign_weights_dict(target_obj, out_w, max_bones=4)
    _bind_object(target_obj, arm_obj)


def _weight_hair(hair_obj, arm_obj):
    """Weight Hair to Head on scalp/bangs, hair sway chains on mid-tips, and Spine2 on shoulder-draping tips."""
    me = hair_obj.data
    all_w = []
    for v in me.vertices:
        x, y, z = v.co.x, v.co.y, v.co.z
        # Above z=1.52 stays 100% locked to Head (never detaches from scalp/bangs!)
        t_flow = smoothstep(1.52, 1.38, z)
        t_tip = smoothstep(1.38, 1.24, z)
        if t_flow < 0.01:
            all_w.append({"mixamorig:Head": 1.0})
        else:
            is_front = y < 0.020
            side_tag = "L" if x >= 0.0 else "R"
            chain = f"hair_{'F' if is_front else 'B'}{side_tag}"
            w_h = 1.0 - t_flow * 0.72
            w_1 = t_flow * 0.72 * (1.0 - t_tip * 0.65)
            w_2 = t_flow * 0.72 * (t_tip * 0.65)
            # Blend Spine2 onto BOTH front chest-draping locks and lower back cascade so hair glides
            # naturally with shoulders/chest during Idle & Walk poses without clipping!
            w_sp = (0.55 * smoothstep(1.45, 1.30, z)) if is_front else (0.42 * smoothstep(1.44, 1.24, z))
            all_w.append({
                "mixamorig:Head": w_h * (1.0 - w_sp),
                f"{chain}_1": w_1 * (1.0 - w_sp),
                f"{chain}_2": w_2 * (1.0 - w_sp),
                "mixamorig:Spine2": w_sp,
            })
    _assign_weights_dict(hair_obj, all_w, max_bones=4)
    _bind_object(hair_obj, arm_obj)


def _weight_rigid_part(obj, bone_name, arm_obj):
    all_w = [{bone_name: 1.0} for _ in range(len(obj.data.vertices))]
    _assign_weights_dict(obj, all_w, max_bones=1)
    _bind_object(obj, arm_obj)


def _skin_facial_hair_meshes(fh_objs, body_obj, arm_obj):
    """Skin all 5 toggleable Facial Hair meshes with mouth-slit-isolated upper/lower/hanging weights (<=4 bones/vert)."""
    bme = body_obj.data
    bme.calc_loop_triangles()
    b_verts = [v.co.copy() for v in bme.vertices]
    b_tris_all = [tuple(t.vertices) for t in bme.loop_triangles]

    z_min = H["neck_join_z"] - 0.04
    mz = H["mouth_z"]
    mw = H["mouth_hw"]
    cz = H["chin_z"]

    tris_up, tris_lo = [], []
    for tri in b_tris_all:
        p0, p1, p2 = b_verts[tri[0]], b_verts[tri[1]], b_verts[tri[2]]
        if max(p0.z, p1.z, p2.z) < z_min:
            continue
        cx = (p0.x + p1.x + p2.x) / 3.0
        cz_t = (p0.z + p1.z + p2.z) / 3.0
        if abs(cx) > mw + 0.008:
            tris_up.append(tri)
            tris_lo.append(tri)
        else:
            if cz_t >= mz + 0.0004:
                tris_up.append(tri)
            if cz_t <= mz - 0.0004:
                tris_lo.append(tri)

    bvh_up = BVHTree.FromPolygons(b_verts, tris_up, all_triangles=True)
    bvh_lo = BVHTree.FromPolygons(b_verts, tris_lo, all_triangles=True)

    vg_names = [vg.name for vg in body_obj.vertex_groups]
    body_w = [
        {vg_names[g.group]: g.weight for g in v.groups if g.weight > 1e-4}
        for v in bme.vertices
    ]

    for fh_obj in fh_objs:
        me = fh_obj.data
        reg_attr = me.attributes.get("fh_region")
        if reg_attr is not None:
            reg_vals = [0.0] * len(me.vertices)
            reg_attr.data.foreach_get("value", reg_vals)
        else:
            reg_vals = [1.0 if v.co.z >= mz else -1.0 for v in me.vertices]

        out_w = []
        for idx, v in enumerate(me.vertices):
            reg = reg_vals[idx]
            if reg <= -1.5:
                t_hang = smoothstep(cz - 0.010, cz - 0.110, v.co.z)
                w_jaw = 0.78 - 0.28 * t_hang
                w_head = 0.22 + 0.18 * t_hang
                w_neck = 0.10 * t_hang
                d_w = {"jaw": w_jaw, "mixamorig:Head": w_head}
                if w_neck > 1e-4:
                    d_w["mixamorig:Neck"] = w_neck
                out_w.append(d_w)
                continue

            if reg > 0.0:
                bvh_use, tris_use = bvh_up, tris_up
                excl = ("jaw", "lip_lo", "lid_", "brow_")
                fallback_bn = "mixamorig:Head"
            else:
                bvh_use, tris_use = bvh_lo, tris_lo
                excl = ("lip_up", "lid_", "brow_")
                fallback_bn = "jaw"

            loc, nor, tri_idx, _ = bvh_use.find_nearest(v.co)
            if tri_idx is not None:
                i0, i1, i2 = tris_use[tri_idx]
                d0 = 1.0 / ((v.co - b_verts[i0]).length + 1e-5)
                d1 = 1.0 / ((v.co - b_verts[i1]).length + 1e-5)
                d2 = 1.0 / ((v.co - b_verts[i2]).length + 1e-5)
                ds = d0 + d1 + d2
                comb = {}
                for vi, fac in ((i0, d0 / ds), (i1, d1 / ds), (i2, d2 / ds)):
                    for bn, wv in body_w[vi].items():
                        if any(bn == p or bn.startswith(p) for p in excl):
                            comb[fallback_bn] = comb.get(fallback_bn, 0.0) + wv * fac
                        elif reg < 0.0 and bn.startswith("lip_corner"):
                            # Keep 40% lip_corner for horizontal Smile pull, route 60% to jaw to prevent open-mouth corner tenting
                            comb[bn] = comb.get(bn, 0.0) + wv * fac * 0.40
                            comb["jaw"] = comb.get("jaw", 0.0) + wv * fac * 0.60
                        else:
                            comb[bn] = comb.get(bn, 0.0) + wv * fac
                out_w.append(comb)
            else:
                out_w.append({fallback_bn: 1.0})

        # 2 passes of intra-region Laplacian weight smoothing (never crosses upper +1 / lower -1 mouth split!)
        adj = [[] for _ in range(len(me.vertices))]
        for e in me.edges:
            a, b = e.vertices[0], e.vertices[1]
            if (reg_vals[a] > 0.0) == (reg_vals[b] > 0.0) and abs(reg_vals[a] - reg_vals[b]) < 0.5:
                adj[a].append(b)
                adj[b].append(a)
        for _ in range(2):
            nxt_w = []
            for idx, cur in enumerate(out_w):
                nbrs = adj[idx]
                if not nbrs:
                    nxt_w.append(dict(cur))
                    continue
                blended = {bn: wv * 0.55 for bn, wv in cur.items()}
                nf = 0.45 / float(len(nbrs))
                for nb in nbrs:
                    for bn, wv in out_w[nb].items():
                        blended[bn] = blended.get(bn, 0.0) + wv * nf
                nxt_w.append(blended)
            out_w = nxt_w

        _assign_weights_dict(fh_obj, out_w, max_bones=4)
        _bind_object(fh_obj, arm_obj)


def _skin_shirt_meshes(shirt_objs, body_obj, arm_obj):
    """Skin all 5 detailed toggleable shirts with region-isolated barycentric Body weights,
    neck-safe collar/hood weighting, shell-locked 3D details, and rigid hardware groups (<=4 bones/vert).
    """
    if not shirt_objs:
        return
    bme = body_obj.data
    bme.calc_loop_triangles()
    b_verts = [v.co.copy() for v in bme.vertices]
    b_tris = [tuple(t.vertices) for t in bme.loop_triangles]

    vg_names = [vg.name for vg in body_obj.vertex_groups]
    body_w = [
        {vg_names[g.group]: g.weight for g in v.groups if g.weight > 1e-4}
        for v in bme.vertices
    ]

    torso_tris, arm_l_tris, arm_r_tris, join_l_tris, join_r_tris, collar_tris = [], [], [], [], [], []
    for tri in b_tris:
        zs = [b_verts[i].z for i in tri]
        xs = [b_verts[i].x for i in tri]
        max_z, min_z = max(zs), min(zs)
        max_ax = max(abs(x) for x in xs)
        min_x, max_x = min(xs), max(xs)
        is_torso = (max_z < 1.448 and min_z > 0.80 and not (max_ax >= 0.140 and min_z > 1.245))
        is_arm_l = (min_z > 1.22 and max_z < 1.44 and max_x > 0.115)
        is_arm_r = (min_z > 1.22 and max_z < 1.44 and min_x < -0.115)
        if is_torso:
            torso_tris.append(tri)
        if is_arm_l:
            arm_l_tris.append(tri)
        if is_arm_r:
            arm_r_tris.append(tri)
        if is_torso or is_arm_l:
            join_l_tris.append(tri)
        if is_torso or is_arm_r:
            join_r_tris.append(tri)
        if max_z < 1.448 and min_z > 1.24 and max_ax < 0.145:
            collar_tris.append(tri)

    bvh_torso = BVHTree.FromPolygons(b_verts, torso_tris, all_triangles=True)
    bvh_arm_l = BVHTree.FromPolygons(b_verts, arm_l_tris, all_triangles=True)
    bvh_arm_r = BVHTree.FromPolygons(b_verts, arm_r_tris, all_triangles=True)
    bvh_join_l = BVHTree.FromPolygons(b_verts, join_l_tris, all_triangles=True)
    bvh_join_r = BVHTree.FromPolygons(b_verts, join_r_tris, all_triangles=True)
    bvh_collar = BVHTree.FromPolygons(b_verts, collar_tris, all_triangles=True)

    def _sample_body(bvh_u, tris_u, pt, nor=None, max_ray=0.045):
        loc, tri_idx = None, None
        if nor is not None and nor.length > 0.5:
            rloc, rnor, rti, _ = bvh_u.ray_cast(pt + nor * 0.005, -nor, max_ray)
            if rloc is not None and rnor.dot(nor) > 0.10:
                loc, tri_idx = rloc, rti
        if tri_idx is None:
            loc, _, tri_idx, _ = bvh_u.find_nearest(pt)
        if tri_idx is None:
            return {"mixamorig:Spine2": 1.0}
        i0, i1, i2 = tris_u[tri_idx]
        w0, w1, w2 = _barycentric_on_tri(loc, b_verts[i0], b_verts[i1], b_verts[i2])
        comb = {}
        for vi, fac in ((i0, w0), (i1, w1), (i2, w2)):
            if fac <= 1e-6:
                continue
            for bn, wv in body_w[vi].items():
                comb[bn] = comb.get(bn, 0.0) + wv * fac
        return comb or {"mixamorig:Spine2": 1.0}

    def _sample_shell(bvh_s, tris_s, s_verts, s_weights, pt):
        loc, _, tri_idx, _ = bvh_s.find_nearest(pt)
        if tri_idx is None:
            return {"mixamorig:Spine2": 1.0}
        i0, i1, i2 = tris_s[tri_idx]
        w0, w1, w2 = _barycentric_on_tri(loc, s_verts[i0], s_verts[i1], s_verts[i2])
        comb = {}
        for vi, fac in ((i0, w0), (i1, w1), (i2, w2)):
            if fac <= 1e-6:
                continue
            for bn, wv in s_weights[vi].items():
                comb[bn] = comb.get(bn, 0.0) + wv * fac
        return comb or {"mixamorig:Spine2": 1.0}

    for s_obj in shirt_objs:
        tme = s_obj.data
        tme.calc_loop_triangles()
        n_v = len(tme.vertices)
        s_verts = [v.co.copy() for v in tme.vertices]

        out_vals = [1.0] * n_v
        if tme.attributes.get("cloth_outer") is not None:
            tme.attributes["cloth_outer"].data.foreach_get("value", out_vals)
        outer_v = {i for i, val in enumerate(out_vals) if val > 0.5}

        side_vals = [0.0] * n_v
        if tme.attributes.get("cloth_side") is not None:
            tme.attributes["cloth_side"].data.foreach_get("value", side_vals)

        hem_pairs = [-1] * n_v
        if tme.attributes.get("hem_pair") is not None:
            tme.attributes["hem_pair"].data.foreach_get("value", hem_pairs)

        rg_vals = [0] * n_v
        if tme.attributes.get("rigid_group") is not None:
            tme.attributes["rigid_group"].data.foreach_get("value", rg_vals)

        # Pure outer-shell vertex normals & outer-shell triangle subsets
        outer_tris, outer_tris_l, outer_tris_r = [], [], []
        t_nors = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
        for t in tme.loop_triangles:
            a, b, c = t.vertices
            if a in outer_v and b in outer_v and c in outer_v:
                outer_tris.append((a, b, c))
                if side_vals[a] > 0.25 and side_vals[b] > 0.25 and side_vals[c] > 0.25:
                    outer_tris_l.append((a, b, c))
                elif side_vals[a] < -0.25 and side_vals[b] < -0.25 and side_vals[c] < -0.25:
                    outer_tris_r.append((a, b, c))
                fn = (s_verts[b] - s_verts[a]).cross(s_verts[c] - s_verts[a])
                t_nors[a] += fn
                t_nors[b] += fn
                t_nors[c] += fn
        for i in range(n_v):
            if t_nors[i].length > 1e-8:
                t_nors[i].normalize()
            else:
                t_nors[i] = tme.vertices[i].normal.copy().normalized()

        out_w = [None] * n_v

        # PASS 1: Outer shell vertices -> region-isolated Body barycentric transfer
        for i in outer_v:
            sv = side_vals[i]
            pt = s_verts[i]
            ni = t_nors[i]
            if sv > 0.75:
                out_w[i] = _sample_body(bvh_arm_l, arm_l_tris, pt, ni)
            elif sv < -0.75:
                out_w[i] = _sample_body(bvh_arm_r, arm_r_tris, pt, ni)
            elif sv > 0.25:
                out_w[i] = _sample_body(bvh_join_l, join_l_tris, pt, ni)
            elif sv < -0.25:
                out_w[i] = _sample_body(bvh_join_r, join_r_tris, pt, ni)
            else:
                out_w[i] = _sample_body(bvh_torso, torso_tris, pt, ni)

        # Build outer-shell BVHs for exact detail/cuff/hardware locking
        sbvh_all = BVHTree.FromPolygons(s_verts, outer_tris, all_triangles=True)
        sbvh_l = BVHTree.FromPolygons(s_verts, outer_tris_l, all_triangles=True) if outer_tris_l else sbvh_all
        sbvh_r = BVHTree.FromPolygons(s_verts, outer_tris_r, all_triangles=True) if outer_tris_r else sbvh_all
        s_tris_l = outer_tris_l if outer_tris_l else outer_tris
        s_tris_r = outer_tris_r if outer_tris_r else outer_tris

        # PASS 2 & 3: Collars, resting hoods, barrel/rolled cuffs & surface-attached 3D details
        for i in range(n_v):
            if i in outer_v or rg_vals[i] > 0 or hem_pairs[i] >= 0:
                continue
            sv = side_vals[i]
            pt = s_verts[i]
            if abs(sv - 2.0) < 0.20:
                # Shirt collars: move solidly with Spine2 + gentle Neck follow (ZERO Head/Jaw stretch!)
                raw = _sample_body(bvh_collar, collar_tris, pt, None)
                cleaned = {}
                for bn, wv in raw.items():
                    if bn == "mixamorig:Head" or bn == "jaw" or bn.startswith(("lip_", "lid_", "brow_")):
                        cleaned["mixamorig:Neck"] = cleaned.get("mixamorig:Neck", 0.0) + wv
                    else:
                        cleaned[bn] = cleaned.get(bn, 0.0) + wv
                neck_cap = 0.28 * smoothstep(1.375, 1.445, pt.z)
                wn = cleaned.get("mixamorig:Neck", 0.0)
                if wn > neck_cap:
                    cleaned["mixamorig:Spine2"] = cleaned.get("mixamorig:Spine2", 0.0) + (wn - neck_cap)
                    cleaned["mixamorig:Neck"] = neck_cap
                out_w[i] = cleaned
            elif abs(sv - 2.5) < 0.20:
                # Resting fleece hood: drapes solidly on Spine2 + gentle Neck/Shoulder follow
                t_nk = smoothstep(1.375, 1.425, pt.z) * smoothstep(0.115, 0.045, pt.y)
                w_nk = 0.20 * t_nk
                w_sh = 0.18 * smoothstep(0.068, 0.140, abs(pt.x)) * (1.0 - w_nk)
                w_sp2 = max(0.0, 1.0 - w_nk - w_sh)
                d_w = {"mixamorig:Spine2": w_sp2}
                if w_nk > 1e-4:
                    d_w["mixamorig:Neck"] = w_nk
                if w_sh > 1e-4:
                    sh_bn = "mixamorig:LeftShoulder" if pt.x >= 0.0 else "mixamorig:RightShoulder"
                    d_w[sh_bn] = w_sh
                out_w[i] = d_w
            elif 0.75 < sv < 1.5:
                out_w[i] = _sample_shell(sbvh_l, s_tris_l, s_verts, out_w, pt)
            elif -1.5 < sv < -0.75:
                out_w[i] = _sample_shell(sbvh_r, s_tris_r, s_verts, out_w, pt)
            else:
                out_w[i] = _sample_shell(sbvh_all, outer_tris, s_verts, out_w, pt)

        # PASS 4: Rigid hardware groups (3D buttons, grommets, metal aglets) -> 100% rigid single-point weight!
        by_rg = {}
        for i, gid in enumerate(rg_vals):
            if gid > 0:
                by_rg.setdefault(gid, []).append(i)
        for gid, idxs in by_rg.items():
            ctr = sum((s_verts[i] for i in idxs), Vector((0, 0, 0))) / float(len(idxs))
            if ctr.x > 0.165 and outer_tris_l:
                gw = _sample_shell(sbvh_l, s_tris_l, s_verts, out_w, ctr)
            elif ctr.x < -0.165 and outer_tris_r:
                gw = _sample_shell(sbvh_r, s_tris_r, s_verts, out_w, ctr)
            else:
                gw = _sample_shell(sbvh_all, outer_tris, s_verts, out_w, ctr)
            for i in idxs:
                out_w[i] = dict(gw)

        # PASS 5: Paired rolled inner hem lips -> exact outer rim copy
        for i, pair_idx in enumerate(hem_pairs):
            if 0 <= pair_idx < n_v and out_w[pair_idx] is not None:
                out_w[i] = dict(out_w[pair_idx])
        for i in range(n_v):
            if out_w[i] is None:
                out_w[i] = {"mixamorig:Spine2": 1.0}

        _assign_weights_dict(s_obj, out_w, max_bones=4)
        _bind_object(s_obj, arm_obj)


def _skin_pants_meshes(pants_objs, body_obj, arm_obj):
    """Skin all 5 detailed toggleable pants with side-isolated barycentric Body weights (zero
    opposite-leg cross-bleed!), shell-locked 3D details (pockets, belt loops, flaps, cuffs,
    drawstrings), and 100% rigid hardware groups (buttons, snaps, rivets, grommets, aglets).
    """
    if not pants_objs:
        return
    bme = body_obj.data
    bme.calc_loop_triangles()
    b_verts = [v.co.copy() for v in bme.vertices]
    b_tris = [tuple(t.vertices) for t in bme.loop_triangles]

    vg_names = [vg.name for vg in body_obj.vertex_groups]
    body_w = [
        {vg_names[g.group]: g.weight for g in v.groups if g.weight > 1e-4}
        for v in bme.vertices
    ]

    z_max_lo = 1.15
    z_groin = 0.798
    tris_all, tris_l, tris_r = [], [], []
    for tri in b_tris:
        if min(b_verts[i].z for i in tri) > z_max_lo:
            continue
        tris_all.append(tri)
        cx = (b_verts[tri[0]].x + b_verts[tri[1]].x + b_verts[tri[2]].x) / 3.0
        if cx >= -0.001:
            tris_l.append(tri)
        if cx <= +0.001:
            tris_r.append(tri)

    bvh_all = BVHTree.FromPolygons(b_verts, tris_all, all_triangles=True)
    bvh_l = BVHTree.FromPolygons(b_verts, tris_l, all_triangles=True)
    bvh_r = BVHTree.FromPolygons(b_verts, tris_r, all_triangles=True)

    def _sample_body(bvh_u, tris_u, pt, nor=None, max_ray=0.072, strip_opp=None):
        loc, tri_idx = None, None
        if nor is not None and nor.length > 0.5:
            rloc, rnor, rti, _ = bvh_u.ray_cast(pt + nor * 0.006, -nor, max_ray)
            if rloc is not None and rnor.dot(nor) > 0.10:
                loc, tri_idx = rloc, rti
        if tri_idx is None:
            loc, _, tri_idx, _ = bvh_u.find_nearest(pt)
        if tri_idx is None:
            return {"mixamorig:Hips": 1.0}
        i0, i1, i2 = tris_u[tri_idx]
        w0, w1, w2 = _barycentric_on_tri(loc, b_verts[i0], b_verts[i1], b_verts[i2])
        comb = {}
        for vi, fac in ((i0, w0), (i1, w1), (i2, w2)):
            if fac <= 1e-6:
                continue
            for bn, wv in body_w[vi].items():
                if strip_opp is not None and strip_opp in bn:
                    # Reroute tiny midline opposite-leg bleed onto same-side bone for strict leg isolation
                    keep_side = "Left" if strip_opp == "Right" else "Right"
                    bn_fix = bn.replace(strip_opp, keep_side)
                    comb[bn_fix] = comb.get(bn_fix, 0.0) + wv * fac
                else:
                    comb[bn] = comb.get(bn, 0.0) + wv * fac
        return comb or {"mixamorig:Hips": 1.0}

    def _sample_shell(bvh_s, tris_s, s_verts, s_weights, pt):
        loc, _, tri_idx, _ = bvh_s.find_nearest(pt)
        if tri_idx is None:
            return {"mixamorig:Hips": 1.0}
        i0, i1, i2 = tris_s[tri_idx]
        w0, w1, w2 = _barycentric_on_tri(loc, s_verts[i0], s_verts[i1], s_verts[i2])
        comb = {}
        for vi, fac in ((i0, w0), (i1, w1), (i2, w2)):
            if fac <= 1e-6:
                continue
            for bn, wv in s_weights[vi].items():
                comb[bn] = comb.get(bn, 0.0) + wv * fac
        return comb or {"mixamorig:Hips": 1.0}

    for p_obj in pants_objs:
        tme = p_obj.data
        tme.calc_loop_triangles()
        n_v = len(tme.vertices)
        s_verts = [v.co.copy() for v in tme.vertices]

        out_vals = [1.0] * n_v
        if tme.attributes.get("cloth_outer") is not None:
            tme.attributes["cloth_outer"].data.foreach_get("value", out_vals)
        outer_v = {i for i, val in enumerate(out_vals) if val > 0.5}

        side_vals = [0.0] * n_v
        if tme.attributes.get("cloth_side") is not None:
            tme.attributes["cloth_side"].data.foreach_get("value", side_vals)

        hem_pairs = [-1] * n_v
        if tme.attributes.get("hem_pair") is not None:
            tme.attributes["hem_pair"].data.foreach_get("value", hem_pairs)

        rg_vals = [0] * n_v
        if tme.attributes.get("rigid_group") is not None:
            tme.attributes["rigid_group"].data.foreach_get("value", rg_vals)

        outer_tris, outer_tris_l, outer_tris_r = [], [], []
        outer_tris_pl, outer_tris_pr = [], []
        t_nors = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
        for t in tme.loop_triangles:
            a, b, c = t.vertices
            if a in outer_v and b in outer_v and c in outer_v:
                outer_tris.append((a, b, c))
                sa, sb, sc = side_vals[a], side_vals[b], side_vals[c]
                cx = (s_verts[a].x + s_verts[b].x + s_verts[c].x) / 3.0
                if min(sa, sb, sc) >= -0.05 and max(sa, sb, sc) > 0.5:
                    outer_tris_l.append((a, b, c))
                if max(sa, sb, sc) <= +0.05 and min(sa, sb, sc) < -0.5:
                    outer_tris_r.append((a, b, c))
                if cx >= -0.001:
                    outer_tris_pl.append((a, b, c))
                if cx <= +0.001:
                    outer_tris_pr.append((a, b, c))
                fn = (s_verts[b] - s_verts[a]).cross(s_verts[c] - s_verts[a])
                t_nors[a] += fn
                t_nors[b] += fn
                t_nors[c] += fn
        for i in range(n_v):
            if t_nors[i].length > 1e-8:
                t_nors[i].normalize()
            else:
                t_nors[i] = tme.vertices[i].normal.copy().normalized()

        out_w = [None] * n_v

        # PASS 1: Outer shell vertices -> side-isolated barycentric Body transfer
        for i in outer_v:
            sv = side_vals[i]
            pt = s_verts[i]
            ni = t_nors[i]
            if sv > 0.5:
                out_w[i] = _sample_body(bvh_l, tris_l, pt, ni, strip_opp="Right" if pt.z < z_groin + 0.006 else None)
            elif sv < -0.5:
                out_w[i] = _sample_body(bvh_r, tris_r, pt, ni, strip_opp="Left" if pt.z < z_groin + 0.006 else None)
            elif abs(pt.x) <= 0.0025:
                cl = _sample_body(bvh_l, tris_l, pt, ni)
                cr = _sample_body(bvh_r, tris_r, pt, ni)
                comb = {}
                for bn in set(cl.keys()) | set(cr.keys()):
                    comb[bn] = 0.5 * cl.get(bn, 0.0) + 0.5 * cr.get(bn, 0.0)
                out_w[i] = comb
            elif pt.x > 0.0:
                out_w[i] = _sample_body(bvh_l, tris_l, pt, ni)
            else:
                out_w[i] = _sample_body(bvh_r, tris_r, pt, ni)

        # Build outer-shell BVHs for exact 3D detail, cuff & hardware locking
        sbvh_all = BVHTree.FromPolygons(s_verts, outer_tris, all_triangles=True)
        sbvh_l = BVHTree.FromPolygons(s_verts, outer_tris_l, all_triangles=True) if outer_tris_l else sbvh_all
        sbvh_r = BVHTree.FromPolygons(s_verts, outer_tris_r, all_triangles=True) if outer_tris_r else sbvh_all
        sbvh_pl = BVHTree.FromPolygons(s_verts, outer_tris_pl, all_triangles=True) if outer_tris_pl else sbvh_all
        sbvh_pr = BVHTree.FromPolygons(s_verts, outer_tris_pr, all_triangles=True) if outer_tris_pr else sbvh_all
        tl_u = outer_tris_l if outer_tris_l else outer_tris
        tr_u = outer_tris_r if outer_tris_r else outer_tris
        tpl_u = outer_tris_pl if outer_tris_pl else outer_tris
        tpr_u = outer_tris_pr if outer_tris_pr else outer_tris

        # PASS 2: Surface-attached 3D details (belt loops, fly, pockets, cargo bellows/flaps, cuffs, drawstrings)
        for i in range(n_v):
            if i in outer_v or rg_vals[i] > 0 or hem_pairs[i] >= 0:
                continue
            sv = side_vals[i]
            pt = s_verts[i]
            if sv > 3.05:
                out_w[i] = _sample_shell(sbvh_l, tl_u, s_verts, out_w, pt)
            elif sv < -3.05:
                out_w[i] = _sample_shell(sbvh_r, tr_u, s_verts, out_w, pt)
            elif pt.x > 0.018:
                out_w[i] = _sample_shell(sbvh_pl, tpl_u, s_verts, out_w, pt)
            elif pt.x < -0.018:
                out_w[i] = _sample_shell(sbvh_pr, tpr_u, s_verts, out_w, pt)
            else:
                out_w[i] = _sample_shell(sbvh_all, outer_tris, s_verts, out_w, pt)

        # PASS 3: Rigid hardware groups (buttons, snaps, rivets, grommets, aglets) -> 100% rigid!
        by_rg = {}
        for i, gid in enumerate(rg_vals):
            if gid > 0:
                by_rg.setdefault(gid, []).append(i)
        for gid, idxs in by_rg.items():
            ctr = sum((s_verts[i] for i in idxs), Vector((0, 0, 0))) / float(len(idxs))
            sv0 = side_vals[idxs[0]]
            if sv0 > 3.05:
                gw = _sample_shell(sbvh_l, tl_u, s_verts, out_w, ctr)
            elif sv0 < -3.05:
                gw = _sample_shell(sbvh_r, tr_u, s_verts, out_w, ctr)
            elif ctr.x > 0.018:
                gw = _sample_shell(sbvh_pl, tpl_u, s_verts, out_w, ctr)
            elif ctr.x < -0.018:
                gw = _sample_shell(sbvh_pr, tpr_u, s_verts, out_w, ctr)
            else:
                gw = _sample_shell(sbvh_all, outer_tris, s_verts, out_w, ctr)
            for i in idxs:
                out_w[i] = dict(gw)

        # PASS 4: Paired rolled inner hems -> exact outer rim copy
        for i, pair_idx in enumerate(hem_pairs):
            if 0 <= pair_idx < n_v and out_w[pair_idx] is not None:
                out_w[i] = dict(out_w[pair_idx])
        for i in range(n_v):
            if out_w[i] is None:
                out_w[i] = {"mixamorig:Hips": 1.0}

        _assign_weights_dict(p_obj, out_w, max_bones=4)
        _bind_object(p_obj, arm_obj)


def _skin_footwear_meshes(footwear_objs, body_obj, arm_obj):
    """Skin all 5 detailed toggleable footwear pairs with side-isolated Body-locked (Leg, Foot, ToeBase)
    weights, shell-locked 3D details (laces, bows, tongues, overlays, lugs), rigid hardware groups
    (eyelets, pin buckles, rivets, aglets, badges), and paired rolled inner collar linings (<=3 bones/vert).
    """
    if not footwear_objs:
        return

    def _body_foot_weights(pt, side_sign):
        """Exact match to _weight_body_mesh's feminine ankle & ToeBase blend curves (zero opposite-foot bleed!)."""
        pref = "Left" if side_sign >= 0.0 else "Right"
        t_ank = 1.0 - smoothstep(0.068, 0.118, pt.z)
        t_toe = smoothstep(-0.072, -0.105, pt.y) * t_ank
        w = {}
        w_leg = 1.0 - t_ank
        w_ft = t_ank * (1.0 - t_toe)
        w_tb = t_ank * t_toe
        if w_leg > 1e-4:
            w[f"mixamorig:{pref}Leg"] = w_leg
        if w_ft > 1e-4:
            w[f"mixamorig:{pref}Foot"] = w_ft
        if w_tb > 1e-4:
            w[f"mixamorig:{pref}ToeBase"] = w_tb
        return w or {f"mixamorig:{pref}Foot": 1.0}

    def _sample_shell(bvh_s, tris_s, s_verts, s_weights, pt, side_sign):
        loc, _, tri_idx, _ = bvh_s.find_nearest(pt)
        if tri_idx is None:
            return _body_foot_weights(pt, side_sign)
        i0, i1, i2 = tris_s[tri_idx]
        w0, w1, w2 = _barycentric_on_tri(loc, s_verts[i0], s_verts[i1], s_verts[i2])
        comb = {}
        for vi, fac in ((i0, w0), (i1, w1), (i2, w2)):
            if fac <= 1e-6:
                continue
            for bn, wv in s_weights[vi].items():
                comb[bn] = comb.get(bn, 0.0) + wv * fac
        return comb or _body_foot_weights(pt, side_sign)

    for fw_obj in footwear_objs:
        tme = fw_obj.data
        tme.calc_loop_triangles()
        n_v = len(tme.vertices)
        s_verts = [v.co.copy() for v in tme.vertices]

        out_vals = [1.0] * n_v
        if tme.attributes.get("cloth_outer") is not None:
            tme.attributes["cloth_outer"].data.foreach_get("value", out_vals)
        outer_v = {i for i, val in enumerate(out_vals) if val > 0.5}

        side_vals = [1.0 if s_verts[i].x >= 0.0 else -1.0 for i in range(n_v)]
        if tme.attributes.get("cloth_side") is not None:
            tme.attributes["cloth_side"].data.foreach_get("value", side_vals)

        hem_pairs = [-1] * n_v
        if tme.attributes.get("hem_pair") is not None:
            tme.attributes["hem_pair"].data.foreach_get("value", hem_pairs)

        rg_vals = [0] * n_v
        if tme.attributes.get("rigid_group") is not None:
            tme.attributes["rigid_group"].data.foreach_get("value", rg_vals)

        outer_tris_l, outer_tris_r = [], []
        for t in tme.loop_triangles:
            a, b, c = t.vertices
            if a in outer_v and b in outer_v and c in outer_v:
                if side_vals[a] >= 0.0 and side_vals[b] >= 0.0 and side_vals[c] >= 0.0:
                    outer_tris_l.append((a, b, c))
                elif side_vals[a] < 0.0 and side_vals[b] < 0.0 and side_vals[c] < 0.0:
                    outer_tris_r.append((a, b, c))

        out_w = [None] * n_v

        # PASS 1: Outer footwear shell (sole, midsole, upper, shaft, sandal footbed & straps)
        for i in outer_v:
            out_w[i] = _body_foot_weights(s_verts[i], side_vals[i])

        sbvh_l = BVHTree.FromPolygons(s_verts, outer_tris_l, all_triangles=True) if outer_tris_l else None
        sbvh_r = BVHTree.FromPolygons(s_verts, outer_tris_r, all_triangles=True) if outer_tris_r else None

        # PASS 2: Surface-attached 3D details (tongues, eyestays, laces, bows, overlays, pull-tabs, lugs)
        for i in range(n_v):
            if i in outer_v or rg_vals[i] > 0 or hem_pairs[i] >= 0:
                continue
            sv = side_vals[i]
            if sv >= 0.0 and sbvh_l is not None:
                out_w[i] = _sample_shell(sbvh_l, outer_tris_l, s_verts, out_w, s_verts[i], +1.0)
            elif sv < 0.0 and sbvh_r is not None:
                out_w[i] = _sample_shell(sbvh_r, outer_tris_r, s_verts, out_w, s_verts[i], -1.0)
            else:
                out_w[i] = _body_foot_weights(s_verts[i], sv)

        # PASS 3: Rigid metallic hardware groups (eyelets, pin buckles, rivets, aglets, badges) -> 100% rigid!
        by_rg = {}
        for i, gid in enumerate(rg_vals):
            if gid > 0:
                by_rg.setdefault(gid, []).append(i)
        for gid, idxs in by_rg.items():
            ctr = sum((s_verts[i] for i in idxs), Vector((0, 0, 0))) / float(len(idxs))
            sv0 = side_vals[idxs[0]]
            if sv0 >= 0.0 and sbvh_l is not None:
                gw = _sample_shell(sbvh_l, outer_tris_l, s_verts, out_w, ctr, +1.0)
            elif sv0 < 0.0 and sbvh_r is not None:
                gw = _sample_shell(sbvh_r, outer_tris_r, s_verts, out_w, ctr, -1.0)
            else:
                gw = _body_foot_weights(ctr, sv0)
            for i in idxs:
                out_w[i] = dict(gw)

        # PASS 4: Paired rolled inner collar linings -> exact outer rim copy
        for i, pair_idx in enumerate(hem_pairs):
            if 0 <= pair_idx < n_v and out_w[pair_idx] is not None:
                out_w[i] = dict(out_w[pair_idx])
        for i in range(n_v):
            if out_w[i] is None:
                out_w[i] = _body_foot_weights(s_verts[i], side_vals[i])

        _assign_weights_dict(fw_obj, out_w, max_bones=4)
        _bind_object(fw_obj, arm_obj)


def skin_all_character_parts(arm_obj, body_obj, feat, hair_obj, ward,
                             hair_wisps_obj=None, facial_hair=None, shirts=None, pants=None, footwear=None):
    """Skin Body, Face Features, Hair, Hair_Wisps, Facial Hair, Base Wardrobe, 5 Shirts, 5 Pants & 5 Footwear."""
    _weight_body_mesh(body_obj, arm_obj)
    _weight_rigid_part(feat["eye_l"], "eye.L", arm_obj)
    _weight_rigid_part(feat["eye_r"], "eye.R", arm_obj)
    _weight_rigid_part(feat["teeth_upper"], "mixamorig:Head", arm_obj)
    _weight_rigid_part(feat["teeth_lower"], "jaw", arm_obj)
    _weight_rigid_part(feat["tongue"], "tongue", arm_obj)
    # Eyelashes and Eyebrows inherit exact lid & brow weights from Body without cross-bleed!
    _transfer_weights_from_body(feat["lashes"], body_obj, arm_obj, exclude_prefixes=("brow_",))
    _transfer_weights_from_body(feat["brows"], body_obj, arm_obj, exclude_prefixes=("lid_",))
    # Hair & Hair_Wisps get Head + smooth flowing hair-chain + Spine2 shoulder-drape weights
    _weight_hair(hair_obj, arm_obj)
    if hair_wisps_obj is not None:
        _weight_rigid_part(hair_wisps_obj, "mixamorig:Head", arm_obj)
    if facial_hair is not None:
        _skin_facial_hair_meshes(facial_hair["meshes"], body_obj, arm_obj)
    # Toggleable Base Wardrobe inherits exact region-isolated barycentric body skin weights -> 100% locked deformation!
    _transfer_weights_from_body(ward["bralette"], body_obj, arm_obj, region="torso")
    _transfer_weights_from_body(ward["briefs"], body_obj, arm_obj, region="lower_body")
    # 5 Detailed Toggleable Shirts, 5 Detailed Toggleable Pants & 5 Detailed Toggleable Footwear
    if shirts is not None:
        _skin_shirt_meshes(shirts["meshes"], body_obj, arm_obj)
    if pants is not None:
        _skin_pants_meshes(pants["meshes"], body_obj, arm_obj)
    if footwear is not None:
        _skin_footwear_meshes(footwear["meshes"], body_obj, arm_obj)
    n_parts = (
        11
        + (1 if hair_wisps_obj is not None else 0)
        + (len(facial_hair["meshes"]) if facial_hair is not None else 0)
        + (len(shirts["meshes"]) if shirts is not None else 0)
        + (len(pants["meshes"]) if pants is not None else 0)
        + (len(footwear["meshes"]) if footwear is not None else 0)
    )
    print(f"[rig] Skinned all {n_parts} character meshes (strict <= 4 bones/vert normalized)!")


# =====================================================================
# 3. BUILT-IN EXPRESSIVE POSE LIBRARY & DEFORMATION TEST POSES
# =====================================================================
def reset_pose(arm_obj):
    for pb in arm_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


def apply_pose(arm_obj, pose_name):
    """Apply a named facial expression or full-body pose directly to the Armature's pose bones.

    Uses exact bone rest-matrix conversion (rot_w / loc_w) in character space:
      +X = Character's Left, -Y = Forward, +Z = Up.
      +wx pitches forward(-Y) DOWN(-Z) and swings hanging limbs(-Z) BACK(+Y).
      +wy lowers LeftArm(+X) DOWN(-Z); -wy lowers RightArm(-X) DOWN(-Z).
      -wz swings LeftArm(+X) FORWARD(-Y); +wz swings RightArm(-X) FORWARD(-Y).
    """
    reset_pose(arm_obj)
    pb = arm_obj.pose.bones

    def rot_w(bn, wx=0.0, wy=0.0, wz=0.0):
        if bn in pb:
            b = pb[bn]
            m_rest = b.bone.matrix_local.to_3x3()
            r_w = Euler((math.radians(wx), math.radians(wy), math.radians(wz)), "YXZ").to_matrix()
            r_loc = m_rest.transposed() @ r_w @ m_rest
            b.rotation_mode = "QUATERNION"
            b.rotation_quaternion = r_loc.to_quaternion()

    def loc_w(bn, dx=0.0, dy=0.0, dz=0.0):
        if bn in pb:
            b = pb[bn]
            m_rest = b.bone.matrix_local.to_3x3()
            b.location = m_rest.transposed() @ Vector((dx, dy, dz))

    if pose_name == "Pose_Neutral":
        pass

    elif pose_name == "Pose_Smile":
        rot_w("jaw",          wx=+4.2)
        loc_w("lip_corner.L", dx=+0.0048, dy=+0.0036, dz=+0.0046)
        loc_w("lip_corner.R", dx=-0.0048, dy=+0.0036, dz=+0.0046)
        loc_w("lip_up",       dx=0.0,     dy=-0.0008, dz=+0.0014)
        loc_w("lip_up.L",     dx=+0.0008, dy=-0.0006, dz=+0.0014)
        loc_w("lip_up.R",     dx=-0.0008, dy=-0.0006, dz=+0.0014)
        loc_w("cheek.L",      dx=+0.0014, dy=-0.0018, dz=+0.0038)
        loc_w("cheek.R",      dx=-0.0014, dy=-0.0018, dz=+0.0038)
        rot_w("lid_lo.L",     wx=-9.0)
        rot_w("lid_lo.R",     wx=-9.0)
        loc_w("brow_mid.L",   dz=+0.0016)
        loc_w("brow_mid.R",   dz=+0.0016)

    elif pose_name == "Pose_Surprise":
        rot_w("jaw",          wx=+14.5)
        loc_w("lip_corner.L", dx=-0.0032, dy=-0.0018, dz=-0.0008)
        loc_w("lip_corner.R", dx=+0.0032, dy=-0.0018, dz=-0.0008)
        loc_w("lip_up",       dy=-0.0016, dz=+0.0018)
        loc_w("lip_lo",       dy=-0.0014, dz=-0.0012)
        loc_w("brow_in.L",    dz=+0.0048)
        loc_w("brow_in.R",    dz=+0.0048)
        loc_w("brow_mid.L",   dz=+0.0060)
        loc_w("brow_mid.R",   dz=+0.0060)
        loc_w("brow_out.L",   dz=+0.0034)
        loc_w("brow_out.R",   dz=+0.0034)
        rot_w("lid_up.L",     wx=-10.0)
        rot_w("lid_up.R",     wx=-10.0)

    elif pose_name == "Pose_Angry":
        loc_w("brow_in.L",    dx=-0.0030, dz=-0.0044)
        loc_w("brow_in.R",    dx=+0.0030, dz=-0.0044)
        loc_w("brow_mid.L",   dz=-0.0022)
        loc_w("brow_mid.R",   dz=-0.0022)
        loc_w("brow_out.L",   dz=+0.0016)
        loc_w("brow_out.R",   dz=+0.0016)
        rot_w("lid_up.L",     wx=+15.0)
        rot_w("lid_up.R",     wx=+15.0)
        rot_w("lid_lo.L",     wx=-11.0)
        rot_w("lid_lo.R",     wx=-11.0)
        loc_w("nostril.L",    dx=+0.0014, dz=+0.0018)
        loc_w("nostril.R",    dx=-0.0014, dz=+0.0018)
        loc_w("lip_corner.L", dz=-0.0024)
        loc_w("lip_corner.R", dz=-0.0024)
        loc_w("lip_up",       dz=+0.0014)

    elif pose_name == "Pose_Blink":
        rot_w("lid_up.L",     wx=+46.0)
        rot_w("lid_up.R",     wx=+46.0)
        loc_w("lid_up.L",     dy=-0.0030)
        loc_w("lid_up.R",     dy=-0.0030)
        rot_w("lid_lo.L",     wx=-12.0)
        rot_w("lid_lo.R",     wx=-12.0)
        loc_w("lip_corner.L", dx=+0.0028, dy=+0.0018, dz=+0.0028)
        loc_w("lip_corner.R", dx=-0.0028, dy=+0.0018, dz=+0.0028)

    elif pose_name == "Pose_Idle_Natural":
        # Graceful relaxed contrapposto standing pose (proves shoulder, hip, knee & wardrobe deformation!)
        rot_w("mixamorig:Hips",          wx=0.0,  wy=-3.0, wz=+4.0)
        rot_w("mixamorig:Spine",         wx=-2.0, wy=+2.0, wz=-2.0)
        rot_w("mixamorig:Spine1",        wx=-2.0, wy=+1.5, wz=-2.0)
        rot_w("mixamorig:Head",          wx=+3.0, wy=-3.5, wz=+6.0)
        # Relaxed arms resting naturally down from T-pose (+wy lowers LeftArm, -wy lowers RightArm!)
        rot_w("mixamorig:LeftShoulder",  wy=+6.0)
        rot_w("mixamorig:RightShoulder", wy=-6.0)
        rot_w("mixamorig:LeftArm",       wy=+70.0, wx=+4.0)
        rot_w("mixamorig:RightArm",      wy=-70.0, wx=-4.0)
        rot_w("mixamorig:LeftForeArm",   wz=-14.0, wy=+4.0)
        rot_w("mixamorig:RightForeArm",  wz=+16.0, wy=-4.0)
        # Subtle relaxed leg stance (-wx swings leg forward, +wx bends knee back!)
        rot_w("mixamorig:LeftUpLeg",     wx=-6.0, wy=-3.0)
        rot_w("mixamorig:LeftLeg",       wx=+10.0)
        rot_w("mixamorig:LeftFoot",      wx=-4.0)
        rot_w("mixamorig:RightUpLeg",    wx=+3.0, wy=+3.5)
        rot_w("mixamorig:RightLeg",      wx=+4.0)
        rot_w("mixamorig:RightFoot",     wx=-7.0)
        # Soft confident expression
        loc_w("lip_corner.L", dx=+0.0032, dy=+0.0022, dz=+0.0032)
        loc_w("lip_corner.R", dx=-0.0032, dy=+0.0022, dz=+0.0032)
        loc_w("cheek.L",      dz=+0.0022)
        loc_w("cheek.R",      dz=+0.0022)

    elif pose_name == "Pose_Walk_Stride":
        # Mid-stride walk pose testing full range of motion!
        rot_w("mixamorig:Hips",          wx=+3.0, wy=+3.5, wz=-7.0)
        rot_w("mixamorig:Spine1",        wx=-2.0, wy=-2.5, wz=+8.0)
        rot_w("mixamorig:Head",          wx=-2.0, wz=-3.0)
        rot_w("mixamorig:LeftShoulder",  wy=+5.0)
        rot_w("mixamorig:RightShoulder", wy=-5.0)
        # Left leg forward (-wx), Right arm forward (-wx), Left arm back (+wx) — natural counter-swing!
        rot_w("mixamorig:LeftArm",       wy=+68.0, wx=+22.0)
        rot_w("mixamorig:LeftForeArm",   wz=-22.0)
        rot_w("mixamorig:RightArm",      wy=-68.0, wx=-26.0)
        rot_w("mixamorig:RightForeArm",  wz=+32.0)
        rot_w("mixamorig:LeftUpLeg",     wx=-24.0)
        rot_w("mixamorig:LeftLeg",       wx=+14.0)
        rot_w("mixamorig:LeftFoot",      wx=+8.0)
        rot_w("mixamorig:RightUpLeg",    wx=+20.0)
        rot_w("mixamorig:RightLeg",      wx=+34.0)
        rot_w("mixamorig:RightFoot",     wx=-12.0)

    bpy.context.view_layer.update()


def create_pose_actions(arm_obj):
    """Store all expression and body test poses as named Actions in the .blend file (reset to T-pose at end)."""
    pose_names = [
        "Pose_Neutral", "Pose_Smile", "Pose_Surprise",
        "Pose_Angry", "Pose_Blink", "Pose_Idle_Natural", "Pose_Walk_Stride",
    ]
    bpy.context.scene.render.fps = 30
    bpy.context.scene.render.fps_base = 1.0
    arm_obj.animation_data_create()
    for pname in pose_names:
        act = bpy.data.actions.new(pname)
        act.use_fake_user = True
        arm_obj.animation_data.action = act
        apply_pose(arm_obj, pname)
        for pb in arm_obj.pose.bones:
            pb.keyframe_insert(data_path="location", frame=1)
            pb.keyframe_insert(data_path="rotation_quaternion", frame=1)
    # Leave Armature cleanly in Rest T-Pose!
    arm_obj.animation_data.action = None
    reset_pose(arm_obj)
    print(f"[rig] Saved {len(pose_names)} pose actions in .blend!")
