"""
The lizard: a low body slung between sprawling legs, a wedge of a head with big eyes on its sides, a long
tail along the floor, and a forked tongue that flicks out. Its shape comes from a few numbers
(pets_species.py, LIZARD); lobby_pets.py turns the solids into the mesh.

The skeleton (Z up, the nose towards -Y, +x the animal's left):

    root (hips .. middle) - spine (.. shoulders) - chest (.. neck) - neck - head - eye_l/r, tongue
                                                  \\ arm_l/r - fore_l/r - hand_l/r
         \\ thigh_l/r - shin_l/r - foot_l/r
         \\ tail1 .. tail9

Clips (30 frames a second, in place):

    idle     breathing, looking about, a push-up or two (the front legs straightening), the tongue
             flicking, the tail's tip curling (loops)
    walk     a slow walk: diagonal pairs of feet, the spine swinging from side to side (loops)
    run      a scurry (loops)
    sprint   flat out: the body up off the floor, the tail lifted (loops)
    sit      basking: the chest up on straight front legs, the head high (loops)
    lie      flat on the floor, legs back, eyes half shut (loops)
    jump     a hop (once)
"""

import math

import numpy as np

import lobby_pets as LP
import pets_quadruped as Q
from lobby_pets import Cone, Ellipsoid, Pose, rot_xyz, smoothstep, unit

TAU = 2 * math.pi


def sq(x):
    return x * x


# ====================================================================== the body

def build_lizard(name, q):
    B = LP.Body(name)
    Lb, W, T = q["body_len"], q["width"], q["thick"]
    zb = q["belly_h"] + T                         # the trunk's middle line, standing
    yF, yH = -Lb / 2, Lb / 2

    # ---------------------------------------------------------------- spine, neck, head
    root_h = np.array([0, yH, zb])
    mid = np.array([0, 0.0, zb + T * 0.12])
    sh = np.array([0, yF, zb + T * 0.1])
    nl = q["neck"]
    neck_b = sh + np.array([0, -nl * 0.45, T * 0.15])
    hl, hw, hh = q["head_len"], q["head_w"], q["head_h"]
    head_b = neck_b + np.array([0, -nl * 0.55, T * 0.2])
    head_c = head_b + np.array([0, -hl * 0.32, hh * 0.15])
    tip = head_b + np.array([0, -hl, -hh * 0.15])
    B.bone("root", root_h, mid, zone=Lb * 0.3)
    B.bone("spine", mid, sh, "root", zone=Lb * 0.3)
    B.bone("chest", sh, neck_b, "spine", zone=nl * 0.4)
    B.bone("neck", neck_b, head_b, "chest", zone=nl * 0.4)
    B.bone("head", head_b, tip, "neck", zone=hl * 0.25)
    B.extras["head_c"] = head_c

    # the trunk: hips, belly, shoulders - wide and a little flat, the back rounded
    B.add(Ellipsoid([0, Lb * 0.2, zb], [W * 0.95, Lb * 0.42, T * 0.95], "root", "body"))
    B.add(Ellipsoid([0, -Lb * 0.15, zb + T * 0.05], [W, Lb * 0.45, T], "spine", "body", k=T * 0.8))
    B.add(Ellipsoid([0, yF + Lb * 0.02, zb + T * 0.05], [W * 0.85, Lb * 0.18, T * 0.92], "chest", "body",
                    k=T * 0.6))
    # the neck (as thick as the head, nearly)
    B.add(Cone(sh + np.array([0, Lb * 0.05, 0]), head_b + np.array([0, hl * 0.1, -hh * 0.1]), W * 0.78,
               hw * 0.9, "neck", "neck", k=T * 0.6))
    # the head: a wedge - cranium, a rounded snout, the jaw under it, brows over the eyes
    B.add(Ellipsoid(head_c, [hw, hl * 0.45, hh], "head", "head", k=hw * 0.4))
    snout_b = head_c + np.array([0, -hl * 0.2, -hh * 0.1])
    snout_t = tip + np.array([0, hl * 0.12, hh * 0.05])
    B.add(Cone(snout_b, snout_t, hw * 0.85, hw * q.get("snout", 0.55), "head", "snout", k=hw * 0.4,
               flat=[0, 0, 1], thin=0.62))
    B.add(Ellipsoid(head_c + np.array([0, -hl * 0.1, -hh * 0.55]), [hw * 0.85, hl * 0.42, hh * 0.5], "head", "jaw",
                    k=hw * 0.35))
    mouth_y0 = snout_t[1] - hw * q.get("snout", 0.55) * 0.9
    B.extras["mouth"] = np.array([0, mouth_y0, snout_t[2] - hh * 0.25])
    B.extras["mouth_z"] = float(snout_t[2] - hh * 0.22)
    B.extras["nostrils"] = [np.array([s * hw * 0.22, snout_t[1] - hw * 0.3, snout_t[2] + hh * 0.12]) for s in (1, -1)]
    er = q["eye"]
    for s, side in ((1, "l"), (-1, "r")):
        gaze = unit([s * 0.76, -0.6, 0.24])
        c = head_c + np.array([s * hw * 0.62, -hl * 0.08, hh * 0.42])
        c = c - gaze * er * 0.3
        B.add(Ellipsoid(c + gaze * er * 0.15, [er * 1.1] * 3, "head", "socket", k=er * 0.4, sub=True))
        # the bony brow over it and the lids' ring round it
        B.add(Ellipsoid(c + np.array([s * er * 0.05, er * 0.25, er * 0.92]), [er * 0.8, er * 0.95, er * 0.36], "head",
                        "brow", k=er * 0.5))
        B.bone("eye_" + side, c, c + gaze * er * 1.5, "head", zone=0)
        B.eye(c, er, gaze, (0, 0, 1), bone="eye_" + side)
    # the tongue: a bone in the mouth (its mesh is apart: add_tongue)
    t0 = np.array([0, head_c[1] + hl * 0.05, B.extras["mouth_z"]])
    B.bone("tongue", t0, t0 + np.array([0, -hl * 0.4, 0]), "head", zone=0)
    if q.get("crest"):
        # a low crest of scales down the back of the neck
        for i in range(q["crest"]):
            t = i / max(1, q["crest"] - 1)
            p = head_b + (sh + np.array([0, Lb * 0.25, 0]) - head_b) * t + np.array([0, 0, T * 0.9 + hh * 0.35 * (1 - t)])
            B.add(Cone(p - np.array([0, 0, T * 0.4]), p + np.array([0, hl * 0.04, T * 0.42 * (1 - 0.5 * t)]),
                       T * 0.22, T * 0.03, "chest" if t < 0.5 else "spine", "crest", k=T * 0.2, flat=[1, 0, 0],
                       thin=0.45))

    # ---------------------------------------------------------------- legs (sprawling)
    rig = {"legs": [], "H": zb + T, "L": Lb, "ph": q["toe_r"], "paw": q["toe_r"] * 3, "depth": T * 2}
    lr = q["leg_r"]
    la, lf = q["arm_len"], q["fore_len"]
    th, sn = q["thigh_len"], q["shin_len"]
    toe_r, toe_l = q["toe_r"], q["toe_len"]
    floor = toe_r * 1.2                           # a wrist's or ankle's height over the floor
    for s, side in ((1, "l"), (-1, "r")):
        # front: out sideways from the shoulder, the forearm down to the floor
        shoulder = np.array([s * W * 0.72, yF + Lb * 0.04, zb - T * 0.25])
        elbow = shoulder + np.array([s * la * 0.95, Lb * 0.02, -la * 0.1])
        wrist = np.array([elbow[0] + s * lf * 0.12, elbow[1] - lf * 0.15, floor])
        hand_tip = wrist + unit([s * 0.45, -1, 0]) * toe_l * 0.55
        B.bone("arm_" + side, shoulder, elbow, "chest", zone=lr * 1.2)
        B.bone("fore_" + side, elbow, wrist, "arm_" + side, zone=lr * 1.2)
        B.bone("hand_" + side, wrist, hand_tip, "fore_" + side, zone=toe_r * 2)
        B.add(Ellipsoid(shoulder + np.array([-s * W * 0.1, 0, T * 0.1]), [lr * 1.7, lr * 2.0, lr * 1.6], "arm_" + side,
                        "body", k=T * 0.5))
        B.add(Cone(shoulder, elbow, lr * 1.3, lr * 1.05, "arm_" + side, "leg", k=lr * 0.8))
        B.add(Cone(elbow, wrist, lr * 1.05, lr * 0.8, "fore_" + side, "leg", k=lr * 0.6))
        toes(B, wrist, s, "hand_" + side, toe_r, toe_l, front=True)
        rig["legs"].append(dict(front=True, side=s, chain=["arm_" + side, "fore_" + side, "hand_" + side],
                                home=wrist.copy(), toe=hand_tip - wrist, bend=np.array([s * 1.0, 0.5, 1.4])))
        # hind: the thigh out and a little forward, the shin down; long toes
        hip = np.array([s * W * 0.68, yH - Lb * 0.06, zb - T * 0.2])
        knee = hip + np.array([s * th * 0.95, -th * 0.22, -th * 0.05])
        ankle = np.array([knee[0] + s * sn * 0.15, knee[1] + sn * 0.25, floor])
        foot_tip = ankle + unit([s * 0.6, -1, 0]) * toe_l * 0.6
        B.bone("thigh_" + side, hip, knee, "root", zone=lr * 1.3)
        B.bone("shin_" + side, knee, ankle, "thigh_" + side, zone=lr * 1.2)
        B.bone("foot_" + side, ankle, foot_tip, "shin_" + side, zone=toe_r * 2)
        B.add(Ellipsoid(hip + np.array([-s * W * 0.08, Lb * 0.02, T * 0.1]), [lr * 2.0, lr * 2.4, lr * 1.8],
                        "thigh_" + side, "body", k=T * 0.5))
        B.add(Cone(hip, knee, lr * 1.5, lr * 1.15, "thigh_" + side, "leg", k=lr * 0.9))
        B.add(Cone(knee, ankle, lr * 1.1, lr * 0.82, "shin_" + side, "leg", k=lr * 0.6))
        toes(B, ankle, s, "foot_" + side, toe_r, toe_l * 1.2, front=False)
        rig["legs"].append(dict(front=False, side=s, chain=["thigh_" + side, "shin_" + side, "foot_" + side],
                                home=ankle.copy(), toe=foot_tip - ankle, bend=np.array([s * 1.0, -0.5, 1.4])))

    # ---------------------------------------------------------------- tail: down to the floor, then along it
    tq = q["tail"]
    n = tq.get("bones", 9)
    tl, r0, r1 = tq["len"], tq["r"], tq["tip"]
    base = np.array([0, yH + Lb * 0.12, zb - T * 0.1])
    pts = [base]
    for i in range(1, n + 1):
        t = i / n
        r = r0 + (r1 - r0) * t ** 0.8
        y = base[1] + tl * t
        z = max(r + 0.0005, base[2] - (base[2] - r) * smoothstep(0.0, 0.42, t))
        pts.append(np.array([0, y, z]))
    names, parent = [], "root"
    for i in range(n):
        nm = f"tail{i + 1}"
        B.bone(nm, pts[i], pts[i + 1], parent, zone=tl / n * 0.45)
        names.append(nm)
        parent = nm
        ra = r0 + (r1 - r0) * (i / n) ** 0.8
        rb = r0 + (r1 - r0) * ((i + 1) / n) ** 0.8
        B.add(Cone(pts[i], pts[i + 1], ra, rb, nm, "tail", k=min(ra, rb) * 0.6 if i else T * 0.6,
                   flat=[0, 0, 1], thin=0.85))
    B.extras["tail"] = [np.array(p) for p in pts]
    rig["tail"] = names
    rig["spine"] = ["root", "spine", "chest"]
    rig["neck"], rig["head"] = "neck", "head"
    rig["ears"] = []
    rig["eyes"] = ["eye_l", "eye_r"]
    rig["shoulder_h"] = zb - floor                 # (the legs' reach: sets the gaits' speeds)
    B.extras["size"] = float(zb + T * 2.2)
    B.extras.update(H=zb + T, L=Lb, yF=yF, yH=yH, depth=T * 2, sk=hw, zb=zb, T=T, W=W, floor=floor)
    return B, rig


def toes(B, at, s, bone, r, length, front):
    """Five toes fanned out from a wrist or ankle, along the floor, a pad at each tip."""
    angles = (-28, -8, 10, 30, 62) if front else (-22, -4, 14, 34, 70)
    lens = (0.6, 0.85, 1.0, 0.9, 0.55) if front else (0.55, 0.8, 0.95, 1.0, 0.6)
    B.add(Ellipsoid(at + np.array([s * r * 0.5, -r * 1.2, -r * 0.2]), [r * 2.6, r * 2.8, r * 1.2], bone, "leg",
                    k=r * 1.2))
    for a, f in zip(angles, lens):
        d = unit([s * math.sin(math.radians(a)), -math.cos(math.radians(a)), 0])
        b = at + np.array([s * r * 0.5, -r * 1.2, -r * 0.35]) + d * r * 1.6
        e = b + d * length * f
        e[2] = r * 0.75
        B.add(Cone(b, e, r * 1.0, r * 0.72, bone, "toe", k=r * 0.6))
        B.add(Ellipsoid(e + d * r * 0.3, [r * 1.05, r * 1.05, r * 0.75], bone, "toe", k=r * 0.4))


def add_tongue(body, arm, colour, length, width):
    """The forked tongue as its own object on the "tongue" bone, modelled stuck out (the clips shrink it
    into the mouth when it is not flicking)."""
    import bpy
    b = body.bones["tongue"]
    o = b.head.copy()
    d = unit(b.tail - b.head)
    side = unit(np.cross(d, [0, 0, 1]))
    up = np.cross(side, d)
    verts, faces = [], []

    def tube(path, radii, segs=6):
        base = len(verts)
        for p, r in zip(path, radii):
            for j in range(segs):
                a = TAU * j / segs
                verts.append(p + (side * math.cos(a) * 1.0 + up * math.sin(a) * 0.45) * r)
        for i in range(len(path) - 1):
            for j in range(segs):
                a0, a1 = base + i * segs + j, base + i * segs + (j + 1) % segs
                faces.append((a0, a1, a1 + segs, a0 + segs))
        # caps
        faces.append(tuple(base + j for j in range(segs))[::-1])
        last = base + (len(path) - 1) * segs
        faces.append(tuple(last + j for j in range(segs)))

    stem = [o + d * length * t for t in (0.0, 0.3, 0.55, 0.72)]
    tube(stem, [width, width, width * 0.95, width * 0.85])
    fork = stem[-1]
    for s in (1, -1):
        path = [fork - d * width * 0.5, fork + d * length * 0.14 + side * s * width * 0.6,
                fork + d * length * 0.28 + side * s * width * 1.4]
        tube(path, [width * 0.6, width * 0.45, width * 0.12], segs=5)
    ob = LP.new_mesh_object("tongue", verts, faces)
    LP.smooth_shade(ob)
    mat = LP.material("pet_tongue", None, rough=0.35, colour=colour)
    ob.data.materials.append(mat)
    g = ob.vertex_groups.new(name="tongue")
    g.add(list(range(len(verts))), 1.0, "REPLACE")
    ob.parent = arm
    m = ob.modifiers.new("armature", "ARMATURE")
    m.object = arm
    return ob


# ====================================================================== the clips

def tongue(P, out):
    """The tongue out by `out` (0: in the mouth .. 1: all the way)."""
    k = max(0.02, float(out))
    P.scale["tongue"] = (k, k, k)


def flick(t, at, dur=0.1):
    """1 while a flick at `at` (0..1 of the clip) is out, easing in and out."""
    d = abs(((t - at + 0.5) % 1) - 0.5)
    return 1 - smoothstep(dur * 0.35, dur, d)


def undulate(P, rig, ph, amp, neck_keep=0.8):
    """The trunk bent from side to side (a standing wave: the hips one way, the shoulders the other), the
    head kept on its line. ph: the gait's phase (0 at the left front foot setting down)."""
    a = amp * math.cos(TAU * ph)
    P.turn("root", rz=a)
    P.turn("spine", rz=-2 * a)
    P.turn("neck", rz=a * neck_keep * 0.6)
    P.turn("head", rz=a * neck_keep * 0.4)
    return a


def tail_wave(P, rig, ph, amp, lag=0.11, lift=0.0, curl=0.0):
    """The tail: a wave running down it from the hips (amp degrees a bone), lifted `lift` degrees at the
    root, its last third curled `curl` degrees."""
    n = len(rig["tail"])
    for i, nm in enumerate(rig["tail"]):
        s = math.sin(TAU * (ph - i * lag))
        rx = lift if i == 0 else (-lift * 0.3 if i < 3 else 0)
        rz = amp * s * (0.5 + 0.12 * i)
        if i >= n * 2 // 3:
            rz += curl / max(1, n - n * 2 // 3)
        P.turn(nm, rx=rx, rz=rz)


def place(P, leg, at, toe_pitch=0.0):
    toe = rot_xyz(toe_pitch) @ leg["toe"]
    LP.ik_leg(P, leg["chain"], at, leg["bend"], foot_dirs=[toe])


def stand(P, rig, raise_=0.0):
    for leg in rig["legs"]:
        place(P, leg, leg["home"])


GAITS = {
    # duty (share of the cycle a foot is down), lift (of the legs' reach), undulation (degrees), lift of body
    "walk": (0.66, 0.32, 12.0, 0.0),
    "trot": (0.5, 0.42, 15.0, 0.12),
    "gallop": (0.4, 0.5, 17.0, 0.32),
}
# the left front and right hind set down together, then the other pair
PAIRS = {(True, 1): 0.0, (False, -1): 0.0, (True, -1): 0.5, (False, 1): 0.5}


def natural_speed(rig, kind, frames, sweep):
    duty = GAITS[kind][0]
    return sweep * rig["shoulder_h"] / (duty * frames / LP.FPS)


def gait(body, rig, kind, frames, speed):
    T = frames / LP.FPS
    duty, lift, und, up = GAITS[kind]
    S = speed * T * duty
    reach = rig["shoulder_h"]
    poses = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        P.shift = np.array([0, 0, up * reach + 0.04 * reach * math.cos(2 * TAU * ph)])
        undulate(P, rig, ph, und)
        P.turn("root", rx=-3 * up)
        tail_wave(P, rig, ph, und * 0.9, lift=up * 40)
        Q.look(P, rig, pitch=-2 - 6 * up)
        Q.blink(P, rig, ph, at=(0.6,) if kind == "walk" else ())
        tongue(P, 0)
        for leg in rig["legs"]:
            o = PAIRS[(leg["front"], leg["side"])]
            phi = (ph - o) % 1.0
            home = leg["home"]
            if phi < duty:
                s = phi / duty
                y = home[1] - S / 2 + S * s
                z = home[2]
                tp = 0
            else:
                s = (phi - duty) / (1 - duty)
                e = 0.5 - 0.5 * math.cos(math.pi * s)
                y = home[1] + S / 2 - S * e
                z = home[2] + lift * reach * math.sin(math.pi * s) ** 0.8
                tp = 25 * math.sin(math.pi * s)
            place(P, leg, np.array([home[0], y, z]), toe_pitch=tp)
        poses.append(P)
    return poses


def idle(body, rig, frames=180):
    out = []
    reach = rig["shoulder_h"]
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        # breathing: the flanks
        b = math.sin(TAU * ph * 6)
        P.turn("spine", rx=-0.6 * b)
        # two push-ups (the front legs straighten, the chest rises) and a nod
        push = math.exp(-sq((ph - 0.22) / 0.035)) + 0.8 * math.exp(-sq((ph - 0.31) / 0.035))
        P.shift = np.array([0, 0, 0.002 * b])
        P.turn("spine", rx=-14 * push)
        P.turn("neck", rx=8 * push)
        yaw = 24 * smoothstep(0.45, 0.52, ph) * (1 - smoothstep(0.62, 0.7, ph)) \
            - 20 * smoothstep(0.76, 0.82, ph) * (1 - smoothstep(0.9, 0.97, ph))
        Q.look(P, rig, yaw=yaw, pitch=-4 * push + 2 * math.sin(TAU * ph * 2), tilt=6 * math.sin(TAU * ph))
        tail_wave(P, rig, ph * 2, 2.5, curl=14 * math.sin(TAU * ph))
        Q.blink(P, rig, ph, at=(0.12, 0.58))
        tongue(P, max(flick(ph, 0.4, 0.05), flick(ph, 0.86, 0.05)))
        for leg in rig["legs"]:
            at = leg["home"].copy()
            if leg["front"]:
                place(P, leg, at)
            else:
                place(P, leg, at)
        out.append(P)
    return out


def bask(body, rig, frames=150):
    """Sitting, a lizard's way: the chest up on straight front legs, the head high, basking."""
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        b = math.sin(TAU * ph * 4)
        P.shift = np.array([0, 0, -rig["shoulder_h"] * 0.55])
        P.turn("root", rx=0)
        P.turn("spine", rx=-22 + 0.6 * b)
        P.turn("chest", rx=6)
        Q.look(P, rig, yaw=14 * math.sin(TAU * ph), pitch=-10, tilt=5 * math.sin(TAU * ph * 2))
        tail_wave(P, rig, ph, 3, curl=30 + 10 * math.sin(TAU * ph))
        Q.blink(P, rig, ph, at=(0.3, 0.75), width=0.06)
        tongue(P, flick(ph, 0.55, 0.05))
        for leg in rig["legs"]:
            at = leg["home"].copy()
            if not leg["front"]:
                at = at + np.array([leg["side"] * rig["paw"] * 0.6, rig["L"] * 0.06, 0])
            place(P, leg, at)
        out.append(P)
    return out


def flat(body, rig, frames=150):
    """Lying flat on the floor, the legs back along the body, the eyes half shut."""
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        b = math.sin(TAU * ph * 3)
        P.shift = np.array([0, 0, -rig["shoulder_h"] * 0.82 + 0.0006 * b])
        P.turn("spine", rx=-0.8 * b)
        Q.look(P, rig, yaw=6 * math.sin(TAU * ph), pitch=5)
        tail_wave(P, rig, ph, 1.5, curl=-20)
        Q.blink(P, rig, ph, at=(), closed=0.55 + 0.45 * smoothstep(0.3, 0.4, ph) * (1 - smoothstep(0.7, 0.8, ph)))
        tongue(P, 0)
        for leg in rig["legs"]:
            at = leg["home"].copy()
            at = at + np.array([leg["side"] * rig["paw"] * 0.4, rig["L"] * (0.12 if leg["front"] else 0.18), 0])
            place(P, leg, at)
        out.append(P)
    return out


def jump(body, rig, frames=21):
    out = []
    reach = rig["shoulder_h"]
    for f in range(frames + 1):
        t = f / frames
        P = Pose(body)
        crouch = math.exp(-sq((t - 0.12) / 0.09)) + 0.6 * math.exp(-sq((t - 0.9) / 0.07))
        air = max(0.0, math.sin(math.pi * min(1, max(0, (t - 0.2) / 0.62))))
        P.shift = np.array([0, 0, -0.3 * reach * crouch + 2.4 * reach * air])
        P.turn("spine", rx=-8 * air)
        tail_wave(P, rig, t, 3, lift=20 * air)
        Q.look(P, rig, pitch=-8 * air)
        tongue(P, 0)
        for leg in rig["legs"]:
            h = leg["home"].copy()
            if air > 0:
                h[2] = leg["home"][2] + P.shift[2] + 0.3 * reach * air
                h = h + np.array([0, (-1 if leg["front"] else 1) * rig["L"] * 0.06 * air, 0])
            place(P, leg, h, toe_pitch=30 * air)
        out.append(P)
    return out


# ====================================================================== making one

def make_lizard(name, q, coat, path, size=1024, faces=9000, quick=False, eye=None, extras=None):
    LP.fresh_scene()
    body, rig = build_lizard(name, q)
    step = q.get("step", 0.0011)
    ob, F, lo = LP.make_body_mesh(body, step, faces, pad=0.012)
    LP.unwrap(ob)
    img = LP.paint(body, ob, F, lo, step, 512 if quick else size, lambda P, N, R, v: coat(P, N, R, body), 0,
                   tau=0.0015, ao_reach=0.02)
    tex = LP.to_image(name + "_skin", img)
    ob.data.materials.append(LP.material(name + "_skin", tex, rough=q.get("rough", 0.55)))
    arm = LP.build_armature(body, name)
    co = np.array([v.co[:] for v in ob.data.vertices])
    LP.skin(ob, arm, LP.weights(body, co, tau=0.0025))
    eye = eye or {}
    eimg, _ = LP.eye_texture(128, eye.get("iris", (0.85, 0.6, 0.15)), eye.get("pupil", "round"),
                             iris_r=eye.get("iris_r", 0.86), pupil_r=eye.get("pupil_r", 0.36),
                             sclera=eye.get("sclera", (0.3, 0.25, 0.12)))
    LP.add_eyes(body, arm, LP.to_image(name + "_eye", eimg))
    add_tongue(body, arm, q.get("tongue", (0.86, 0.36, 0.42)), q["head_len"] * 0.95, q["head_w"] * 0.16)
    walk_f, run_f, sprint_f = q.get("frames", (20, 12, 8))
    sw = q.get("sweeps", (0.9, 1.1, 1.3))
    ws = natural_speed(rig, "walk", walk_f, sw[0])
    rs = natural_speed(rig, "trot", run_f, sw[1])
    ss = natural_speed(rig, "gallop", sprint_f, sw[2])
    LP.log(f"{name}: walk {ws:.2f} m/s, scurry {rs:.2f} m/s, sprint {ss:.2f} m/s")
    clips = {"idle": idle(body, rig, 90 if quick else 180)}
    clips["walk"] = gait(body, rig, "walk", walk_f, ws)
    if not quick:
        clips["run"] = gait(body, rig, "trot", run_f, rs)
        clips["sprint"] = gait(body, rig, "gallop", sprint_f, ss)
        clips["sit"] = bask(body, rig)
        clips["lie"] = flat(body, rig)
        clips["jump"] = jump(body, rig)
    for n, poses in clips.items():
        LP.write_action(arm, body, n, poses)
    import bpy
    arm.animation_data.action = bpy.data.actions.get("idle")
    ex = {"walk_speed": round(ws, 3), "run_speed": round(rs, 3), "sprint_speed": round(ss, 3),
          "size": round(body.extras["size"], 3)}
    ex.update(extras or {})
    LP.export(path, arm, ex)
    LP.save_blend(path[:-4] + ".blend")
    return body
