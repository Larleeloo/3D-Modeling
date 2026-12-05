"""
The four-legged pets' bodies and clips (the puppies, the kittens, the tiger), from a few dozen numbers
each (pets_species.py): where the withers, hips and paws are, how deep the chest is, the head's and
muzzle's sizes, the ears' and tail's kinds. lobby_pets.py turns the solids into the mesh.

The skeleton (Z up, the nose towards -Y, x across: +x is the animal's left):

    root (the pelvis) - spine - chest - neck - head - ear_l/r (- ear2_l/r), eye_l/r
                                     \\ scap_l/r - arm_l/r - fore_l/r - hand_l/r
         \\ thigh_l/r - shin_l/r - foot_l/r - toe_l/r
         \\ tail1 .. tailN

Clips (30 frames a second, in place: the game moves the pet):

    idle     standing: breathing, the tail going, looking about, an ear flicking, a blink (loops)
    walk     a walk (each paw in turn), its own pace at walk_speed (loops)
    run      a trot (diagonal pairs) at run_speed (loops)
    sprint   a gallop (the spine flexing) at sprint_speed (loops)
    sit      sitting, the tail sweeping (loops)
    lie      lying down, front paws out (loops)
    happy    being petted: the head up into the hand, eyes closed, the tail wagging hard (loops)
    eat      a treat taken from a hand at the floor: head down, chewing (loops)
    jump     a hop (once)
"""

import math

import numpy as np

import lobby_pets as LP
from lobby_pets import Cone, Ellipsoid, Pose, rot_xyz, smoothstep, unit

TAU = 2 * math.pi


def sq(x):
    return x * x


# ====================================================================== the body

def build(name, q):
    """The body and its rig (a dict of what the clips move) for shape q (pets_species.py)."""
    B = LP.Body(name)
    H, L = q["H"], q["L"]
    yF, yH = -L / 2, L / 2
    depth = q["depth"]
    wid = q["width"]
    zc = H - depth * 0.52                       # the chest's middle
    zcb = H - depth * 1.02                      # its underside
    hipz = q.get("hip_h", H * 1.0)              # the rump's top
    ph = q["paw"] * 0.75                        # a paw's height off the floor at the wrist
    xs = q.get("leg_x", wid * 0.72)             # the legs, out from the middle
    xh = q.get("leg_xh", wid * 0.74)

    # ---------------------------------------------------------------- the spine
    root_h = np.array([0, yH + 0.0 * L, hipz - depth * 0.33])
    spine_h = np.array([0, 0.05 * L, (hipz + H) / 2 - depth * 0.3])
    chest_h = np.array([0, yF + 0.22 * L, H - depth * 0.3])
    withers = np.array([0, yF - 0.02 * L, H - depth * 0.22])
    B.bone("root", root_h, spine_h, zone=0.35 * L)
    B.bone("spine", spine_h, chest_h, "root", zone=0.35 * L)
    B.bone("chest", chest_h, withers, "spine", zone=0.25 * L)

    # ---------------------------------------------------------------- neck and head
    na = math.radians(q.get("neck_angle", 38))          # from upright, leaning forward
    nl = q["neck"]
    neck_t = withers + np.array([0, -math.sin(na), math.cos(na)]) * nl
    sk = q["skull"]
    head_c = neck_t + np.array([0, -sk * 0.55, sk * 0.42])          # the cranium's middle
    snout_dir = unit([0, -1, -q.get("snout_drop", 0.18)])
    B.bone("neck", withers, neck_t, "chest", zone=nl * 0.45)
    B.bone("head", neck_t, head_c + snout_dir * sk * 1.2, "neck", zone=sk * 0.5)
    B.extras["head_c"] = head_c

    # torso: chest, ribs and belly, rump - blended
    B.add(Ellipsoid([0, yF + 0.12 * L, zc + depth * 0.04], [wid * 1.0, L * 0.42 + depth * 0.1, depth * 0.55],
                    "chest", "chest", k=0.0))
    B.add(Ellipsoid([0, yF + 0.05 * L, zc - depth * 0.05], [wid * 0.86, depth * 0.38, depth * 0.48],
                    "chest", "brisket", k=depth * 0.3))
    B.add(Ellipsoid([0, 0.05 * L, zc + depth * 0.02 - q.get("belly_drop", 0.0)],
                    [wid * q.get("belly", 1.02), L * 0.45, depth * 0.5 * q.get("belly", 1.0)],
                    "spine", "belly", k=depth * 0.4))
    rr = q.get("rump", wid * 1.0)
    B.add(Ellipsoid([0, yH - 0.02 * L, hipz - rr * 1.0], [rr, rr * 1.15, rr * 1.0], "root", "rump", k=depth * 0.4))
    # the back's line, so the top is not lumpy
    B.add(Cone([0, yH, hipz - rr * 0.9], [0, yF + 0.05 * L, H - depth * 0.42], rr * 0.8, depth * 0.42,
               "spine", "back", k=depth * 0.3))
    # the neck: from the withers to under the skull
    nr = q["neck_r"]
    B.add(Cone(withers + np.array([0, 0.02 * L, -depth * 0.15]), neck_t + np.array([0, 0, -sk * 0.15]),
               nr * 1.25, nr, "neck", "neck", k=nr * 0.7))
    if q.get("ruff"):                    # a ruff of fur round the neck (the fluffy ones)
        B.add(Ellipsoid(withers + np.array([0, -nl * 0.3, -depth * 0.02]),
                        [nr * 1.35 * q["ruff"], nr * 1.0 * q["ruff"], nr * 1.4 * q["ruff"]],
                        "neck", "ruff", k=nr * 0.6))

    # the head: cranium, cheeks, muzzle (the upper lips either side under it), nose, chin; eye sockets carved
    sw, sl, shh = q.get("skull_w", 1.0), q.get("skull_l", 1.0), q.get("skull_h", 0.95)
    B.add(Ellipsoid(head_c, [sk * sw, sk * sl, sk * shh], "head", "head", k=nr * 0.5))
    ml, mr = q["muzzle"], q["muzzle_r"]          # how far the muzzle stands out of the face; its half-width
    mh = q.get("muzzle_h", 0.8)                  # its height, of its width
    taper = q.get("muzzle_taper", 0.9)
    face_y = head_c[1] - sk * sl * 0.86          # the face's front, at the eyes
    mz = head_c[2] - sk * q.get("muzzle_z", 0.34)
    drop = q.get("snout_drop", 0.15)
    m_back = np.array([0, face_y + sk * 0.5, mz + sk * 0.08])
    m_tip = np.array([0, face_y - ml + mr * taper, mz - ml * drop])
    B.add(Cone(m_back, m_tip, mr * 1.05, mr * taper, "head", "muzzle", k=sk * 0.3, flat=[0, 0, 1], thin=mh))
    front = m_tip[1] - mr * taper                # the muzzle's front
    pad = q.get("pads", 0.6)
    for s in (1, -1):
        B.add(Ellipsoid([s * mr * 0.5, front + mr * pad * 0.95, m_tip[2] - mr * mh * 0.42],
                        [mr * pad, mr * pad * 1.15, mr * pad * 0.85], "head", "pads", k=mr * 0.3))
    B.add(Ellipsoid([0, front + mr * 0.75, m_tip[2] - mr * mh * 0.9], [mr * 0.55, mr * 0.7, mr * 0.36],
                    "head", "chin", k=mr * 0.3))
    cheek = q.get("cheek", 0.8)
    for s in (1, -1):
        B.add(Ellipsoid(head_c + np.array([s * sk * 0.55, -sk * 0.5, -sk * 0.36]),
                        [sk * 0.42 * cheek, sk * 0.5 * cheek, sk * 0.4 * cheek], "head", "cheek", k=sk * 0.3))
    nr_ = q.get("nose", mr * 0.45)
    nose_c = np.array([0, front + nr_ * 0.45, m_tip[2] + mr * mh * q.get("nose_up", 0.45)])
    B.add(Ellipsoid(nose_c, [nr_ * 1.2, nr_ * 0.8, nr_ * 0.75], "head", "nose", k=nr_ * 0.3))
    B.extras["nose"] = nose_c
    B.extras["nose_r"] = nr_
    B.extras["mouth"] = np.array([0, front + mr * 0.4, m_tip[2] - mr * mh * 0.75])
    # eyes: on the front of the face, a little apart
    er = q["eye"]
    spread = math.radians(q.get("eye_spread", 24))
    eye_up = q.get("eye_up", 0.12)
    for s, side in ((1, "l"), (-1, "r")):
        gaze = unit([s * math.sin(spread), -math.cos(spread), eye_up])
        c = head_c + np.array([s * sk * q.get("eye_x", 0.45), -sk * q.get("eye_y", 0.8), sk * q.get("eye_z", 0.05)])
        c = c - gaze * er * q.get("eye_sink", 0.35)
        B.add(Ellipsoid(c + gaze * er * 0.2, [er * 1.08] * 3, "head", "socket", k=er * 0.45, sub=True))
        B.bone("eye_" + side, c, c + gaze * er * 1.5, "head", zone=0)
        B.eye(c, er, gaze, (0, 0, 1), bone="eye_" + side)
        if q.get("brow", 0):
            B.add(Ellipsoid(c + np.array([s * er * 0.1, er * 0.4, er * 1.25]), [er * 0.9, er * 0.6, er * 0.45],
                            "head", "brow", k=er * 0.5))

    # ---------------------------------------------------------------- ears
    ears(B, q, head_c, sk)

    # ---------------------------------------------------------------- legs
    rig = {"legs": [], "H": H, "L": L, "ph": ph, "paw": q["paw"], "depth": depth}
    lr, pr = q["leg_r"], q["paw"]
    up, lo = q.get("arm_len", 1.0), q.get("fore_len", 1.0)
    for s, side in ((1, "l"), (-1, "r")):
        # front: shoulder blade, upper arm, forearm, paw
        sh = np.array([s * xs, yF + 0.04 * L, H - depth * 0.5])
        elbow_z = max(zcb + depth * 0.05, ph + (sh[2] - ph) * 0.55)
        elbow = np.array([s * xs * 1.02, yF + 0.11 * L + depth * 0.08, elbow_z])
        wrist = np.array([s * xs * 0.95, yF + 0.0 * L, ph + pr * 0.35])
        toe = wrist + np.array([0, -pr * 1.5, -pr * 0.35])
        scap_top = np.array([s * xs * 0.55, yF + 0.16 * L, H - depth * 0.08])
        B.bone("scap_" + side, scap_top, sh, "chest", zone=depth * 0.3)
        B.bone("arm_" + side, sh, elbow, "scap_" + side, zone=lr * 1.4)
        B.bone("fore_" + side, elbow, wrist, "arm_" + side, zone=lr * 1.3)
        B.bone("hand_" + side, wrist, toe, "fore_" + side, zone=pr * 0.6)
        B.add(Cone(scap_top + np.array([0, 0, -depth * 0.05]), sh, lr * 1.25, lr * 1.35 * up, "scap_" + side,
                   "shoulder", k=lr * 0.8))
        B.add(Cone(sh, elbow, lr * 1.25 * up, lr * 1.0, "arm_" + side, "leg_f", k=lr * 0.6))
        B.add(Cone(elbow, wrist, lr * 0.95, lr * 0.86 * lo, "fore_" + side, "leg_f", k=lr * 0.5))
        B.add(Ellipsoid(np.array([wrist[0], wrist[1] - pr * 0.5, pr * 0.6]), [pr * 0.9, pr * 1.15, pr * 0.6],
                        "hand_" + side, "paw", k=lr * 0.9))
        rig["legs"].append(dict(front=True, side=s, chain=["arm_" + side, "fore_" + side, "hand_" + side],
                                home=wrist.copy(), toe=toe - wrist, bend=np.array([0, 1.0, 0.0])))
        # hind: thigh, shin, the long foot (hock to paw), paw
        hip = np.array([s * xh, yH + 0.02 * L, hipz - rr * 1.15])
        hz = hip[2]
        knee = np.array([s * xh * 1.08, yH - 0.18 * hz, hz * 0.58])
        hock = np.array([s * xh, yH + 0.22 * hz, hz * 0.27 + ph * 0.3])
        ankle = np.array([s * xh * 0.98, yH + 0.1 * hz, ph + pr * 0.3])
        htoe = ankle + np.array([0, -pr * 1.5, -pr * 0.3])
        B.bone("thigh_" + side, hip, knee, "root", zone=lr * 1.6)
        B.bone("shin_" + side, knee, hock, "thigh_" + side, zone=lr * 1.2)
        B.bone("foot_" + side, hock, ankle, "shin_" + side, zone=lr * 0.8)
        B.bone("toe_" + side, ankle, htoe, "foot_" + side, zone=pr * 0.6)
        tr = q.get("thigh_r", lr * 1.6)
        B.add(Cone(hip + np.array([0, 0.25 * tr, 0.35 * tr]), knee, tr, lr * 1.0, "thigh_" + side, "leg_h",
                   k=lr * 0.9))
        shr = q.get("shin_r", 0.75)
        B.add(Cone(knee, hock, lr * 1.05, lr * shr, "shin_" + side, "leg_h", k=lr * 0.5))
        B.add(Cone(hock, ankle, lr * shr, lr * 0.8, "foot_" + side, "leg_h", k=lr * 0.4))
        B.add(Ellipsoid(np.array([ankle[0], ankle[1] - pr * 0.5, pr * 0.58]), [pr * 0.86, pr * 1.12, pr * 0.58],
                        "toe_" + side, "paw", k=lr * 0.85))
        rig["legs"].append(dict(front=False, side=s, chain=["thigh_" + side, "shin_" + side, "foot_" + side,
                                                            "toe_" + side],
                                home=ankle.copy(), meta=ankle - hock, toe=htoe - ankle,
                                bend=np.array([0, -1.0, 0.0])))

    # ---------------------------------------------------------------- tail
    tail(B, q, rig, yH, hipz, rr)
    rig["spine"] = ["root", "spine", "chest"]
    rig["neck"], rig["head"] = "neck", "head"
    rig["ears"] = [n for n in B.bones if n.startswith("ear")]
    rig["eyes"] = ["eye_l", "eye_r"]
    rig["shoulder_h"] = H - depth * 0.5
    for k in ("sit_tail", "lie_tail"):             # how the tail rests (its root's turn, each next one's)
        if k in q:
            rig[k] = q[k]
    B.extras["size"] = float(max(H, head_c[2] + sk))
    B.extras.update(H=H, L=L, yF=yF, yH=yH, depth=depth, sk=sk, paw_h=ph)
    return B, rig


def ears(B, q, head_c, sk):
    e = q["ears"]
    kind = e["kind"]
    if kind == "none":                            # (a dinosaur's)
        return
    el, ew, th = e["len"], e["width"], e.get("thin", 0.3)
    for s, side in ((1, "l"), (-1, "r")):
        base = head_c + np.array([s * sk * e.get("x", 0.62), sk * e.get("y", 0.05), sk * e.get("z", 0.62)])
        if kind == "erect":                       # up and a little out: a cat's, a husky's, a corgi's
            out = math.radians(e.get("out", 18))
            fwd = math.radians(e.get("fwd", 6))
            d = unit([s * math.sin(out), -math.sin(fwd), math.cos(out)])
            tip = base + d * el
            flat = unit(np.cross(d, [1, 0, 0]) if abs(d[0]) < 0.9 else np.cross(d, [0, 1, 0]))
            B.bone("ear_" + side, base - d * el * 0.1, tip, "head", zone=el * 0.25)
            B.add(Cone(base, tip, ew, ew * e.get("tip", 0.12), "ear_" + side, "ear", k=ew * 0.6,
                       flat=flat, thin=th))
            front = -flat if flat[1] > 0 else flat         # across the ear, towards the face's front
            if e.get("inner", True):
                # the hollow: carved from the front, centred on the ear's front face (so it opens cleanly, never
                # leaving a skin thinner than the grid over it), its round bottom well above where the ear
                # leaves the skull (lower, it digs a pit under the skull's edge, and a pit and the lip over it
                # land on the same texels of the UV map)
                t0, t1, tp = 0.5, 0.88, e.get("tip", 0.12)
                face0, face1 = ew * (1 - t0 * (1 - tp)) * th, ew * (1 - t1 * (1 - tp)) * th
                B.add(Cone(base + d * el * t0 + front * face0, base + d * el * t1 + front * face1,
                           ew * 0.4, ew * 0.08, "ear_" + side, "ear_in", k=ew * 0.12, flat=flat, thin=th * 0.8,
                           sub=True))
            if e.get("tuft"):
                # a lynx's tuft at the tip (a Maine Coon's)
                B.add(Cone(tip - d * el * 0.08, tip + d * el * e["tuft"], ew * 0.13, ew * 0.02, "ear_" + side,
                           "tuft", k=ew * 0.08))
            B.extras.setdefault("ears", []).append((base, tip, front))
        elif kind in ("flop", "long"):            # hanging at the sides: a retriever's, a beagle's
            d = unit([s * e.get("out", 0.35), e.get("back", 0.05), -1])
            mid = base + unit([s * 0.8, 0.0, 0.25]) * ew * 0.6
            tip = mid + d * el
            B.bone("ear_" + side, base, mid + d * el * 0.45, "head", zone=el * 0.2)
            B.bone("ear2_" + side, mid + d * el * 0.45, tip, "ear_" + side, zone=el * 0.2)
            B.add(Cone(base, mid, ew * 0.75, ew * 0.9, "ear_" + side, "ear", k=ew * 0.5,
                       flat=[1, 0, 0], thin=th * 1.4))
            B.add(Cone(mid, mid + d * el * 0.5, ew * 0.95, ew * 1.05, "ear_" + side, "ear", k=ew * 0.4,
                       flat=[s, 0, 0.3 * 0], thin=th))
            B.add(Cone(mid + d * el * 0.5, tip, ew * 1.05, ew * e.get("tip", 0.8), "ear2_" + side, "ear",
                       k=ew * 0.4, flat=[1, 0, 0], thin=th))
        elif kind == "button":                    # folded over: a pug's, a Scottish fold's
            d = unit([s * 0.9, -0.2, 0.25])
            tip = base + d * el
            B.bone("ear_" + side, base, tip, "head", zone=el * 0.3)
            B.add(Cone(base, tip, ew, ew * 0.7, "ear_" + side, "ear", k=ew * 0.5, flat=unit([s * 0.3, -0.2, 1]),
                       thin=th))
        elif kind == "fold":                      # up, then folded forward and down
            d = unit([s * 0.25, 0.0, 1])
            mid = base + d * el * 0.45
            tip = mid + unit([s * 0.15, -1, -0.35]) * el * 0.55
            B.bone("ear_" + side, base, mid, "head", zone=el * 0.2)
            B.add(Cone(base, mid, ew, ew * 0.85, "ear_" + side, "ear", k=ew * 0.6, flat=[0, 1, 0], thin=th * 1.3))
            B.add(Cone(mid, tip, ew * 0.85, ew * 0.25, "ear_" + side, "ear", k=ew * 0.3, flat=[0, 0.3, 1],
                       thin=th))


def tail(B, q, rig, yH, hipz, rr):
    t = q["tail"]
    kind = t["kind"]
    n = t.get("bones", 5)
    tl, r0, r1 = t["len"], t["r"], t.get("tip", t["r"] * 0.4)
    base = np.array([0, yH + rr * 0.95, hipz - rr * 0.35])
    up = math.radians(t.get("up", 30))         # how far up from straight back it leaves the body
    curl = math.radians(t.get("curl", 0))      # how much it turns on along its length (in all)
    pts = [base]
    ang = up
    d = None
    for i in range(n):
        d = np.array([0, math.cos(ang), math.sin(ang)])
        pts.append(pts[-1] + d * tl / n)
        ang += curl / n
    names = []
    parent = "root"
    for i in range(n):
        nm = f"tail{i + 1}"
        B.bone(nm, pts[i], pts[i + 1], parent, zone=tl / n * 0.45)
        names.append(nm)
        parent = nm
        ra = r0 + (r1 - r0) * (i / n) ** t.get("taper_pow", 1.0)
        rb = r0 + (r1 - r0) * ((i + 1) / n) ** t.get("taper_pow", 1.0)
        fl = t.get("fluff", 1.0)
        if fl != 1.0:
            # bushier in the middle
            k = math.sin(math.pi * (i + 0.5) / n)
            ra *= 1 + (fl - 1) * k
            rb *= 1 + (fl - 1) * math.sin(math.pi * (i + 1) / n)
        region = "tail_tip" if i >= n - t.get("tip_bones", 1) else "tail"
        B.add(Cone(pts[i], pts[i + 1], ra, rb, nm, region, k=min(ra, rb) * 0.6 if i else r0 * 1.2))
    rig["tail"] = names
    rig["tail_curl"] = curl
    B.extras["tail"] = [np.array(p) for p in pts]


# ====================================================================== the clips

def stance(P, rig, legs_at=None):
    """Every paw planted at home (or where legs_at says): the legs set by IK."""
    for i, leg in enumerate(rig["legs"]):
        at = leg["home"] if legs_at is None else legs_at[i]
        place_leg(P, leg, at)


def place_leg(P, leg, wrist, paw_pitch=0.0, meta_pitch=0.0):
    """Puts a leg's paw (its wrist or ankle) at `wrist`, the paw pitched by paw_pitch degrees (+: toes
    down/curled back), the hind foot's long bone by meta_pitch."""
    toe = rot_xyz(paw_pitch) @ leg["toe"]
    if leg["front"]:
        LP.ik_leg(P, leg["chain"], wrist, leg["bend"], foot_dirs=[toe])
    else:
        meta = rot_xyz(meta_pitch) @ leg["meta"]
        hock = wrist - meta
        LP.ik_leg(P, leg["chain"], hock, leg["bend"], foot_dirs=[meta, toe])


def wag(P, rig, ph, amp, rate=1.0, up=0.0, lag=0.12):
    """The tail: side to side (amp degrees at the base, more along it), raised by `up` degrees."""
    for i, nm in enumerate(rig["tail"]):
        s = math.sin(TAU * (ph * rate - i * lag))
        P.turn(nm, rx=-up / len(rig["tail"]) * (1 if i < 2 else 0.4), rz=amp * s * (0.6 + 0.25 * i))


def blink(P, rig, ph, at=(0.42,), width=0.045, closed=None):
    """The eyes shut for a moment at each phase in `at` (or held shut to `closed`, 0..1)."""
    k = 1.0
    for a in at:
        d = abs(((ph - a + 0.5) % 1) - 0.5)
        k = min(k, smoothstep(0, width, d))
    if closed is not None:
        k = min(k, 1 - closed)
    for e in rig["eyes"]:
        P.scale[e] = (1.0, 1.0, 1.0) if k > 0.999 else (1.0, 0.12 + 0.88 * k, 1.0)


def look(P, rig, yaw=0.0, pitch=0.0, tilt=0.0):
    """The head turned: shared between the neck and the head."""
    P.turn(rig["neck"], rx=pitch * 0.4, rz=yaw * 0.45)
    P.turn(rig["head"], rx=pitch * 0.6, ry=tilt, rz=yaw * 0.55)


def ears_move(P, rig, flick=0.0, back=0.0, bounce=0.0):
    for nm in rig["ears"]:
        s = 1 if nm.endswith("_l") else -1
        if nm.startswith("ear2"):
            P.turn(nm, rx=bounce * 1.4)
        else:
            P.turn(nm, rx=back * 0.6 + bounce, ry=-s * back * 0.4, rz=s * flick)


def breathe(P, rig, ph, amp=1.0):
    b = math.sin(TAU * ph)
    P.turn("chest", rx=-0.8 * amp * b)
    P.turn("spine", rx=0.5 * amp * b)


# each gait: the share of a cycle a paw is down, when in the cycle each paw (front?, side) sets down, how
# high a paw lifts (of the shoulder's height)
GAITS = {
    "walk": (0.64, {(False, 1): 0.0, (True, 1): 0.25, (False, -1): 0.5, (True, -1): 0.75}, 0.16),
    "trot": (0.42, {(True, 1): 0.0, (False, -1): 0.0, (True, -1): 0.5, (False, 1): 0.5}, 0.24),
    "gallop": (0.32, {(False, 1): 0.0, (False, -1): 0.1, (True, -1): 0.42, (True, 1): 0.53}, 0.3),
}


def natural_speed(rig, kind, frames, sweep):
    """The speed (m/s) a gait of `frames` frames covers when a paw sweeps `sweep` legs' lengths while down."""
    duty = GAITS[kind][0]
    return sweep * rig["shoulder_h"] / (duty * frames / LP.FPS)


def gait(body, rig, kind, frames, speed):
    """A locomotion cycle: `frames` frames at `speed` m/s (in place: the floor goes back under the paws)."""
    T = frames / LP.FPS
    H, L = rig["H"], rig["L"]
    duty, offs, lift = GAITS[kind]
    S = speed * T * duty                            # how far a paw goes back under the body while it is down
    poses = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        if kind == "walk":
            P.shift = np.array([0, 0, -0.008 * H * (1 + math.cos(2 * TAU * ph))])
            P.turn("root", ry=2.5 * math.sin(TAU * ph), rz=2.0 * math.sin(TAU * ph))
            P.turn("chest", ry=-2.0 * math.sin(TAU * ph + 1.6), rz=-2.5 * math.sin(TAU * ph))
            look(P, rig, yaw=3 * math.sin(TAU * ph + 0.5), pitch=2.5 * math.cos(2 * TAU * ph))
            wag(P, rig, ph, 14, rate=1, up=10)
            ears_move(P, rig, bounce=3 * math.sin(2 * TAU * ph - 1.0))
        elif kind == "trot":
            P.shift = np.array([0, 0, 0.025 * H * math.cos(2 * TAU * ph)])
            P.turn("root", ry=3 * math.sin(TAU * ph))
            P.turn("chest", ry=-3 * math.sin(TAU * ph))
            look(P, rig, pitch=-4 + 3 * math.cos(2 * TAU * ph + 0.8))
            wag(P, rig, ph, 18, rate=1, up=16)
            ears_move(P, rig, back=6, bounce=7 * math.sin(2 * TAU * ph - 1.2))
        else:
            # the spine gathers (hind paws come under) and stretches (front paws reach)
            fl = math.sin(TAU * (ph - 0.05))
            P.shift = np.array([0, 0, 0.06 * H * math.sin(TAU * (ph - 0.3)) + 0.02 * H])
            P.turn("root", rx=-7 * math.sin(TAU * (ph + 0.05)))
            P.turn("spine", rx=9 * fl)
            P.turn("chest", rx=-7 * fl)
            look(P, rig, pitch=-6 + 8 * math.sin(TAU * (ph + 0.35)))
            wag(P, rig, ph, 8, rate=1, up=-6 + 14 * math.sin(TAU * ph))
            ears_move(P, rig, back=18, bounce=10 * math.sin(TAU * ph - 1.0))
        breathe(P, rig, ph * (2 if kind == "walk" else 4), 0.6)
        blink(P, rig, ph, at=(0.7,) if kind == "walk" else ())
        for leg in rig["legs"]:
            o = offs[(leg["front"], leg["side"])]
            phi = (ph - o) % 1.0
            home = leg["home"]
            if phi < duty:                          # on the floor, going back
                s = phi / duty
                y = home[1] - S / 2 + S * s
                z = home[2]
                pitch = 0
                mp = -10 * (s - 0.5) * (2 if kind != "walk" else 1)
            else:                                   # up, swinging forward
                s = (phi - duty) / (1 - duty)
                e = 0.5 - 0.5 * math.cos(math.pi * s)
                y = home[1] + S / 2 - S * e
                z = home[2] + lift * rig["shoulder_h"] * math.sin(math.pi * s) ** 0.8
                pitch = 55 * math.sin(math.pi * min(1, s * 1.3)) * (1 if leg["front"] else 0.7)
                mp = 12 * math.sin(math.pi * s)
            at = np.array([home[0], y, z])
            place_leg(P, leg, at, paw_pitch=pitch, meta_pitch=mp if not leg["front"] else 0)
        poses.append(P)
    return poses


def idle(body, rig, frames=150):
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        breathe(P, rig, ph * 5, 1.0)
        # looks about: left, back to the middle, right, a tilt
        yaw = 22 * smoothstep(0.1, 0.2, ph) * (1 - smoothstep(0.32, 0.42, ph)) \
            - 18 * smoothstep(0.55, 0.65, ph) * (1 - smoothstep(0.8, 0.9, ph))
        tilt = 10 * math.sin(math.pi * smoothstep(0.42, 0.55, ph))
        look(P, rig, yaw=yaw, pitch=-3 + 2 * math.sin(TAU * ph * 2), tilt=tilt)
        wag(P, rig, ph * 3, 10, up=8)
        flick = 14 * math.exp(-sq((ph - 0.3) * 40)) + 10 * math.exp(-sq((ph - 0.74) * 40))
        ears_move(P, rig, flick=flick)
        blink(P, rig, ph, at=(0.15, 0.62))
        P.shift = np.array([0, 0, 0.004 * rig["H"] * math.sin(TAU * ph * 5)])
        stance(P, rig)
        out.append(P)
    return out


def sit_pose(body, rig, P, amount=1.0):
    """Down on the haunches (amount 0..1: standing .. sitting); the legs set to it."""
    H = rig["H"]
    a = amount
    pitch = -rig.get("sit_pitch", 32) * a
    drop = rig.get("sit_drop", 0.33) * H * a
    P.shift = P.shift + np.array([0, rig["L"] * 0.06 * a, -drop])
    P.turn("root", rx=pitch)
    P.turn("chest", rx=-pitch * 0.25)
    P.turn("neck", rx=-pitch * 0.35)
    P.turn("head", rx=-pitch * 0.4)
    legs = []
    for leg in rig["legs"]:
        h = leg["home"].copy()
        if leg["front"]:
            h = h + np.array([0, rig["L"] * 0.25 * a, 0])
            place_leg(P, leg, h)
        else:
            # the hind paws forward under the hips, the hocks flat on the floor
            h = h + np.array([leg["side"] * rig["paw"] * 0.6 * a, -rig["L"] * 0.32 * a, 0])
            place_leg(P, leg, h, meta_pitch=-62 * a, paw_pitch=0)
        legs.append(h)
    return P


def sit(body, rig, frames=120):
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        breathe(P, rig, ph * 4, 1.0)
        look(P, rig, yaw=12 * math.sin(TAU * ph), tilt=8 * math.sin(TAU * ph * 2) * smoothstep(0.4, 0.6, ph))
        sit_pose(body, rig, P)
        t0, t1 = rig.get("sit_tail", (30, 8))
        for i, nm in enumerate(rig["tail"]):
            P.turn(nm, rx=(t0 if i == 0 else t1), rz=18 * math.sin(TAU * ph * 2 - i * 0.4))
        blink(P, rig, ph, at=(0.3, 0.8))
        ears_move(P, rig, flick=10 * math.exp(-sq((ph - 0.55) * 35)))
        out.append(P)
    return out


def lie(body, rig, frames=150):
    out = []
    H = rig["H"]
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        breathe(P, rig, ph * 3, 1.4)
        P.shift = np.array([0, 0, -(rig["shoulder_h"] - rig["depth"] * 0.55) + 0.002 * math.sin(TAU * ph * 3)])
        look(P, rig, yaw=8 * math.sin(TAU * ph), pitch=4)
        for leg in rig["legs"]:
            h = leg["home"].copy()
            if leg["front"]:
                # forearms flat on the floor, paws out in front
                h = h + np.array([0, -rig["L"] * 0.45, -0.0])
                h[2] = rig["ph"]
                place_leg(P, leg, h, paw_pitch=-5)
            else:
                h = h + np.array([leg["side"] * rig["paw"] * 1.6, -rig["L"] * 0.45, 0])
                h[2] = rig["ph"]
                place_leg(P, leg, h, meta_pitch=-80, paw_pitch=0)
        t0, t1 = rig.get("lie_tail", (25, 4))
        for i, nm in enumerate(rig["tail"]):
            P.turn(nm, rx=(t0 if i == 0 else t1), rz=(20 + 6 * math.sin(TAU * ph)) * (1 if i else 0.5))
        blink(P, rig, ph, at=(0.2, 0.7), width=0.07)
        ears_move(P, rig, flick=12 * math.exp(-sq((ph - 0.45) * 35)))
        out.append(P)
    return out


def happy(body, rig, frames=78):
    """Being petted (as long as the petting: emote_pet's 2.6 s)."""
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        k = smoothstep(0.0, 0.12, ph) * (1 - smoothstep(0.88, 1.0, ph))
        P.shift = np.array([0, 0, -0.03 * rig["H"] * k + 0.006 * rig["H"] * math.sin(TAU * ph * 8)])
        P.turn("root", ry=4 * k * math.sin(TAU * ph * 4), rz=6 * k * math.sin(TAU * ph * 4))
        P.turn("chest", ry=-3 * k * math.sin(TAU * ph * 4 + 1))
        look(P, rig, pitch=-22 * k, tilt=14 * k * math.sin(TAU * ph * 1.5), yaw=6 * math.sin(TAU * ph * 2))
        wag(P, rig, ph * 10, 30, up=22 * k + 6)
        ears_move(P, rig, back=26 * k)
        blink(P, rig, ph, at=(), closed=0.75 * k)
        stance(P, rig)
        out.append(P)
    return out


def eat(body, rig, frames=72):
    """A treat taken from a hand held low (as long as emote_feed's 2.4 s)."""
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        k = smoothstep(0.0, 0.2, ph) * (1 - smoothstep(0.85, 1.0, ph))
        chew = math.sin(TAU * ph * 9) * smoothstep(0.3, 0.4, ph)
        look(P, rig, pitch=34 * k + 4 * chew * k)
        P.turn("chest", rx=8 * k)
        wag(P, rig, ph * 6, 22, up=12)
        ears_move(P, rig, bounce=4 * chew)
        blink(P, rig, ph, at=(0.6,))
        stance(P, rig)
        out.append(P)
    return out


def jump(body, rig, frames=27):
    out = []
    H = rig["H"]
    for f in range(frames + 1):
        t = f / frames
        P = Pose(body)
        crouch = math.exp(-sq((t - 0.12) / 0.09)) + 0.6 * math.exp(-sq((t - 0.9) / 0.07))
        air = max(0.0, math.sin(math.pi * min(1, max(0, (t - 0.2) / 0.62))))
        P.shift = np.array([0, 0, -0.12 * H * crouch + 0.5 * H * air])
        P.turn("root", rx=-10 * air + 6 * crouch)
        P.turn("chest", rx=6 * air)
        look(P, rig, pitch=-10 * air)
        wag(P, rig, t, 6, up=20 * air)
        ears_move(P, rig, back=10 * air, bounce=-12 * air)
        legs = []
        for leg in rig["legs"]:
            h = leg["home"].copy()
            if air > 0:
                # tucked up under the body in the air
                h = h + np.array([0, (-1 if leg["front"] else 1) * rig["L"] * 0.08 * air, 0])
                h[2] = leg["home"][2] + P.shift[2] + 0.18 * H * air
            place_leg(P, leg, h, paw_pitch=40 * air)
        out.append(P)
    return out


# ====================================================================== making one

def make(name, q, coat, path, size=1024, faces=9000, quick=False, eye=None, extras=None, step=None, extend=None):
    """One four-legged pet, built, painted, rigged, animated and exported to `path` (extend(body, rig, q): adds
    parts of its own before the mesh is made - a stegosaurus's plates)."""
    LP.fresh_scene()
    body, rig = build(name, q)
    if extend is not None:
        extend(body, rig, q)
    H = q["H"]
    step = step or H / 115
    ob, F, lo = LP.make_body_mesh(body, step, faces, pad=H * 0.12)
    LP.unwrap(ob)
    img = LP.paint(body, ob, F, lo, step, 512 if quick else size, lambda P, N, R, v: coat(P, N, R, body), 0,
                   tau=H * 0.012, ao_reach=H * 0.18)
    tex = LP.to_image(name + "_coat", img)
    ob.data.materials.append(LP.material(name + "_coat", tex, rough=q.get("rough", 0.85)))
    arm = LP.build_armature(body, name)
    co = np.array([v.co[:] for v in ob.data.vertices])
    LP.skin(ob, arm, LP.weights(body, co, tau=H * 0.02))
    eye = eye or {}
    eimg, eglow = LP.eye_texture(128, eye.get("iris", (0.25, 0.14, 0.06)), eye.get("pupil", "round"),
                                 iris_r=eye.get("iris_r", 0.8), pupil_r=eye.get("pupil_r", 0.45),
                                 sclera=eye.get("sclera", (0.12, 0.08, 0.06)))
    LP.add_eyes(body, arm, LP.to_image(name + "_eye", eimg))
    # the gaits' cadences (frames a cycle) and how far a paw sweeps (legs' lengths) set their speeds
    walk_f, run_f, sprint_f = q.get("frames", (18, 11, 9))
    sw = q.get("sweeps", (0.55, 0.75, 0.95))
    ws = natural_speed(rig, "walk", walk_f, sw[0])
    rs = natural_speed(rig, "trot", run_f, sw[1])
    ss = natural_speed(rig, "gallop", sprint_f, sw[2])
    LP.log(f"{name}: walk {ws:.2f} m/s, trot {rs:.2f} m/s, gallop {ss:.2f} m/s")
    clips = {"idle": idle(body, rig, 60 if quick else 150)}
    clips["walk"] = gait(body, rig, "walk", walk_f, ws)
    if not quick:
        clips["run"] = gait(body, rig, "trot", run_f, rs)
        clips["sprint"] = gait(body, rig, "gallop", sprint_f, ss)
        clips["sit"] = sit(body, rig)
        clips["lie"] = lie(body, rig)
        clips["happy"] = happy(body, rig)
        clips["eat"] = eat(body, rig)
        clips["jump"] = jump(body, rig)
    for n, poses in clips.items():
        LP.write_action(arm, body, n, poses)
    arm.animation_data.action = bpy_action("idle")
    ex = {"walk_speed": round(ws, 3), "run_speed": round(rs, 3), "sprint_speed": round(ss, 3),
          "size": round(body.extras["size"], 3)}
    ex.update(extras or {})
    LP.export(path, arm, ex)
    LP.save_blend(path[:-4] + ".blend")
    return body


def bpy_action(name):
    import bpy
    return bpy.data.actions.get(name)
