"""
The snail: a soft body gliding on its foot, a coiled shell on its back, eyes on two long stalks and two
short feelers under them. Its shape comes from a few numbers (pets_species.py, SNAIL); lobby_pets.py
turns the solids into the mesh.

The skeleton (Z up, the head towards -Y, +x the animal's left):

    root (under the shell) - neck - head - stalk_l1/r1 - stalk_l2/r2 - eye_l/r
                                         \\ feeler_l/r
          \\ tail1 - tail2
          \\ shell

Clips (30 frames a second, in place):

    idle     the stalks swaying, now and then one pulled in and out again, the head looking about (loops)
    walk     a glide: the body stretching and gathering, the head bobbing, the shell rocking (loops)
    run      a quicker glide (loops)
    sprint   hurrying: stretched out long and low, the stalks swept back, the shell bouncing (loops)
    sit      resting: the head down, the stalks short (loops)
    lie      withdrawn into the shell (loops)
    jump     a hop (once)
"""

import math

import numpy as np

import lobby_pets as LP
from lobby_pets import Cone, Ellipsoid, Pose, smoothstep, unit

TAU = 2 * math.pi


def sq(x):
    return x * x


def spiral(q):
    """The shell's coil: its middle line (points), the tube's radius along it, the angle each is at, and the
    frame (centre, e1 forward, e2 up, axis to the animal's left)."""
    s = q["shell"]
    c = np.array(s["centre"], float)
    e1, ax = np.array([0, -1.0, 0]), unit([1, 0, s.get("tilt", 0.15)])
    e2 = unit(np.cross(e1, ax))                  # up (the coil turns from forward to up)
    e1 = unit(np.cross(ax, e2))
    R1, turns, grow = s["R"], s["turns"], s["grow"]          # the last whorl's middle, how many, growth a turn
    b = math.log(grow) / TAU
    k = math.tanh(math.pi * b) * s.get("fat", 1.0)            # the tube's radius, of its distance from the axis
    th1 = math.radians(s.get("end", -78))
    n = int(turns * 36)
    ths = th1 - TAU * turns + (TAU * turns) * np.arange(n + 1) / n
    R = R1 * np.exp(b * (ths - th1))
    shift = s.get("apex", 0.25) * R1 * (1 - R / R1)            # the inner whorls towards the left (the apex)
    pts = c + np.outer(R * np.cos(ths), e1) + np.outer(R * np.sin(ths), e2) + np.outer(shift, ax)
    return dict(c=c, e1=e1, e2=e2, ax=ax, th=ths, R=R, r=R * k, pts=pts)


def build_snail(name, q):
    B = LP.Body(name)
    Lf, Wf, Hf = q["foot_len"], q["foot_w"], q["foot_h"]
    y0, y1 = -Lf * 0.42, Lf * 0.58                  # the head's end of the foot, the tail's
    # ---------------------------------------------------------------- bones
    root_a, root_b = np.array([0, Lf * 0.12, Hf * 0.45]), np.array([0, -Lf * 0.1, Hf * 0.5])
    B.bone("root", root_a, root_b, zone=Lf * 0.12)
    t1 = np.array([0, Lf * 0.34, Hf * 0.35])
    t2 = np.array([0, y1, Hf * 0.12])
    B.bone("tail1", root_a, t1, "root", zone=Lf * 0.1)
    B.bone("tail2", t1, t2, "tail1", zone=Lf * 0.08)
    hr = q["head_r"]
    neck_t = np.array([0, y0 + hr * 1.1, Hf * 0.75 + hr * 0.2])
    head_c = np.array([0, y0 + hr * 0.15, Hf * 0.62 + hr * 0.75])
    B.bone("neck", root_b, neck_t, "root", zone=Lf * 0.1)
    B.bone("head", neck_t, head_c + np.array([0, -hr * 0.9, hr * 0.1]), "neck", zone=hr * 0.5)
    B.extras["head_c"] = head_c

    # ---------------------------------------------------------------- the soft body
    # the sole and its fringe, in three parts along the body (so the front can rise off the back)
    B.add(Ellipsoid([0, Lf * 0.18, Hf * 0.22], [Wf, Lf * 0.36, Hf * 0.3], "root", "skirt"))
    B.add(Ellipsoid([0, Lf * 0.38, Hf * 0.17], [Wf * 0.82, Lf * 0.22, Hf * 0.24], "tail1", "skirt", k=Hf * 0.3))
    B.add(Cone([0, Lf * 0.42, Hf * 0.25], [0, y1, Hf * 0.1], Wf * 0.6, Wf * 0.1, "tail2", "skirt", k=Hf * 0.3,
               flat=[0, 0, 1], thin=0.45))
    B.add(Ellipsoid([0, -Lf * 0.16, Hf * 0.22], [Wf * 0.95, Lf * 0.24, Hf * 0.3], "neck", "skirt", k=Hf * 0.35))
    # the body's back, rising to the head
    B.add(Ellipsoid([0, Lf * 0.1, Hf * 0.55], [Wf * 0.82, Lf * 0.3, Hf * 0.5], "root", "body", k=Hf * 0.4))
    B.add(Cone([0, -Lf * 0.02, Hf * 0.55], neck_t, Wf * 0.78, hr * 0.92, "neck", "body", k=Hf * 0.4))
    B.add(Ellipsoid(head_c, [hr, hr * 1.05, hr * 0.92], "head", "head", k=hr * 0.45))
    # the mouth's lips, under the front of the head
    B.add(Ellipsoid(head_c + np.array([0, -hr * 0.55, -hr * 0.62]), [hr * 0.55, hr * 0.42, hr * 0.32], "head", "lips",
                    k=hr * 0.3))
    B.extras["mouth"] = head_c + np.array([0, -hr * 0.95, -hr * 0.62])

    # ---------------------------------------------------------------- stalks, eyes, feelers
    st = q["stalk"]
    sl, sr, er = st["len"], st["r"], q["eye"]
    for s, side in ((1, "l"), (-1, "r")):
        base = head_c + np.array([s * hr * 0.42, -hr * 0.35, hr * 0.62])
        d = unit([s * st.get("out", 0.32), -st.get("fwd", 0.38), 1])
        mid = base + d * sl * 0.5
        d2 = unit(d + np.array([s * 0.05, -0.12, 0]))
        tip = mid + d2 * sl * 0.5
        B.bone(f"stalk_{side}1", base, mid, "head", zone=sl * 0.15)
        B.bone(f"stalk_{side}2", mid, tip, f"stalk_{side}1", zone=sl * 0.15)
        B.add(Cone(base - d * sr, mid, sr * 1.35, sr * 1.05, f"stalk_{side}1", "stalk", k=sr * 1.2))
        B.add(Cone(mid, tip, sr * 1.05, sr * 0.95, f"stalk_{side}2", "stalk", k=sr * 0.5))
        B.add(Ellipsoid(tip, [er * 0.92] * 3, f"stalk_{side}2", "bulb", k=sr * 0.6))
        gaze = unit([s * 0.3, -1, 0.3])
        c = tip + gaze * er * 0.32
        B.bone("eye_" + side, c, c + gaze * er * 1.5, f"stalk_{side}2", zone=0)
        B.eye(c, er, gaze, (0, 0, 1), bone="eye_" + side)
        fb = head_c + np.array([s * hr * 0.55, -hr * 0.62, -hr * 0.18])
        fd = unit([s * 0.55, -1, -0.35])
        ft = fb + fd * st["feeler"]
        B.bone("feeler_" + side, fb, ft, "head", zone=0)
        B.add(Cone(fb - fd * sr, ft, sr * 1.1, sr * 0.7, "feeler_" + side, "feeler", k=sr * 0.8))

    # ---------------------------------------------------------------- the shell
    sp = spiral(q)
    B.bone("shell", sp["c"], sp["c"] + np.array([0, 0, q["shell"]["R"]]), "root", zone=0)
    pts, rr = sp["pts"], sp["r"]
    n = len(pts) - 1
    for i in range(n):
        B.add(Cone(pts[i], pts[i + 1], rr[i], rr[i + 1], "shell", "shell",
                   k=0.0015 if i == 0 else min(rr[i] * 0.12, 0.004)))
    # the lip: a rim round the opening, the opening hollowed and the body (the mantle) showing in it
    end, r1 = pts[-1], rr[-1]
    tdir = unit(pts[-1] - pts[-2])
    B.add(Cone(end - tdir * r1 * 0.2, end + tdir * r1 * 0.15, r1 * 1.07, r1 * 1.04, "shell", "lip", k=r1 * 0.1))
    B.add(Cone(end - tdir * r1 * 0.12, end + tdir * r1 * 0.4, r1 * 0.84, r1 * 0.86, "shell", "lip", k=r1 * 0.12,
               sub=True))
    side = unit(sp["ax"] - tdir * (sp["ax"] @ tdir))
    up = unit(np.cross(tdir, side))
    if up[2] < 0:
        up = -up
    B.add(Ellipsoid(end - up * r1 * 0.25 - tdir * r1 * 0.05, [r1 * 0.8, r1 * 0.3, r1 * 0.95], "root", "mantle",
                    k=r1 * 0.25,
                    rot=np.stack([side, tdir, up], axis=1)))
    sp["end"], sp["tdir"] = end, tdir
    B.extras["spiral"] = sp

    rig = {"stalks": [f"stalk_{s}{i}" for s in "lr" for i in (1, 2)], "eyes": ["eye_l", "eye_r"],
           "neck": "neck", "head": "head", "tail": ["tail1", "tail2"], "Lf": Lf, "Hf": Hf}
    top = max(float(pts[:, 2].max() + rr.max()), float(head_c[2] + hr + sl))
    B.extras["size"] = top
    B.extras.update(H=top, L=Lf, sk=hr, Hf=Hf)
    return B, rig


# ====================================================================== the clips

def blink(P, rig, ph, at=(), width=0.05, closed=None):
    k = 1.0
    for a in at:
        d = abs(((ph - a + 0.5) % 1) - 0.5)
        k = min(k, smoothstep(0, width, d))
    if closed is not None:
        k = min(k, 1 - closed)
    for e in rig["eyes"]:
        P.scale[e] = (1.0, 1.0, 1.0) if k > 0.999 else (1.0, 0.15 + 0.85 * k, 1.0)


def stalks(P, ph, sway=6.0, back=0.0, short=(1.0, 1.0), rate=1.0):
    """The eye stalks: swaying (each its own way), swept back `back` degrees, each this long (of its length)."""
    for i, side in enumerate("lr"):
        s = 1 if side == "l" else -1
        a = sway * math.sin(TAU * (ph * rate) + i * 1.7)
        b = sway * 0.7 * math.sin(TAU * (ph * rate * 1.3) + i * 2.9 + 0.6)
        P.turn(f"stalk_{side}1", rx=back * 0.6 + a, rz=s * b * 0.6)
        P.turn(f"stalk_{side}2", rx=back * 0.4 + a * 0.8, rz=s * b * 0.4)
        k = max(0.05, short[i])
        if k < 0.999:
            # (the whole stalk and its eye drawn in towards the head)
            P.scale[f"stalk_{side}1"] = (k, k, k)


def feelers(P, ph, amp=8.0):
    for i, side in enumerate("lr"):
        s = 1 if side == "l" else -1
        P.turn("feeler_" + side, rx=amp * math.sin(TAU * ph * 2 + i), rz=s * amp * 0.6 * math.sin(TAU * ph * 3 + i))


def glide(body, rig, frames, stretch, bob, rock, head_down=0.0, back=0.0, bounce=0.0, rate=1.0):
    """A glide's cycle: the body stretching and gathering (stretch: of the neck's length), the head bobbing
    (degrees), the shell rocking (degrees), bouncing (metres); the stalks swept back."""
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        w = math.sin(TAU * ph)
        P.shift = np.array([0, 0, bounce * max(0.0, math.sin(TAU * ph)) ** 2])
        st = 1.0 + stretch * (0.5 + 0.5 * w)
        P.scale["neck"] = (1.0, st, 1.0)
        P.scale["head"] = (1.0, 1.0 / st, 1.0)          # (the head and eyes keep their shape)
        P.turn("neck", rx=head_down + bob * math.sin(TAU * ph + 0.8))
        P.turn("head", rx=-head_down * 0.5 + bob * 0.5 * math.sin(TAU * ph + 1.4), rz=3 * math.sin(TAU * ph * 0.5))
        P.turn("tail1", rx=-rock * 0.3 * w)
        P.turn("tail2", rz=4 * math.sin(TAU * ph + 2.0))
        P.turn("shell", rx=rock * math.sin(TAU * ph + 0.4), ry=rock * 0.6 * math.sin(TAU * ph * 0.5 + 1.0))
        stalks(P, ph, sway=5 + bob * 0.5, back=back, rate=rate)
        feelers(P, ph, 6)
        blink(P, rig, ph)
        out.append(P)
    return out


def idle(body, rig, frames=180):
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        b = math.sin(TAU * ph * 3)
        yaw = 18 * smoothstep(0.08, 0.18, ph) * (1 - smoothstep(0.3, 0.4, ph)) \
            - 15 * smoothstep(0.62, 0.7, ph) * (1 - smoothstep(0.84, 0.92, ph))
        P.turn("neck", rz=yaw * 0.6, rx=2 * b)
        P.turn("head", rz=yaw * 0.4, ry=6 * math.sin(TAU * ph))
        # one stalk pulled in and out again; later the other
        pull_l = math.exp(-sq((ph - 0.46) / 0.05))
        pull_r = math.exp(-sq((ph - 0.8) / 0.04))
        stalks(P, ph, sway=7, short=(1 - 0.8 * pull_l, 1 - 0.75 * pull_r), rate=2)
        feelers(P, ph * 2, 10)
        P.turn("shell", rx=1.2 * b)
        blink(P, rig, ph, at=(0.2, 0.68))
        out.append(P)
    return out


def rest(body, rig, frames=150):
    """Resting: the head down near the floor, the stalks short and slow."""
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        b = math.sin(TAU * ph * 2)
        P.turn("neck", rx=14 + 2 * b)
        P.turn("head", rx=6)
        stalks(P, ph, sway=4, short=(0.65, 0.62), back=-10)
        feelers(P, ph, 4)
        blink(P, rig, ph, at=(), closed=0.35 + 0.3 * smoothstep(0.4, 0.5, ph) * (1 - smoothstep(0.7, 0.8, ph)))
        out.append(P)
    return out


def withdrawn(body, rig, frames=120):
    """Pulled into its shell: the head and the stalks in, the tail drawn up under it."""
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        k = 0.3 + 0.015 * math.sin(TAU * ph)
        P.scale["neck"] = (k, k, k)
        P.scale["tail1"] = (0.8, 0.55, 0.8)
        P.shift = np.array([0, 0, -rig["Hf"] * 0.25])
        P.turn("shell", rx=-4)
        stalks(P, ph, sway=0, short=(0.1, 0.1))
        blink(P, rig, ph, at=(), closed=1.0)
        out.append(P)
    return out


def hop(body, rig, frames=21):
    out = []
    for f in range(frames + 1):
        t = f / frames
        P = Pose(body)
        air = max(0.0, math.sin(math.pi * min(1, max(0, (t - 0.15) / 0.7))))
        squash = math.exp(-sq((t - 0.08) / 0.07)) + math.exp(-sq((t - 0.92) / 0.07))
        P.shift = np.array([0, 0, 0.05 * air])
        st = 1.0 - 0.15 * squash + 0.12 * air
        P.scale["neck"] = (1.0, st, 1.0)
        P.scale["head"] = (1.0, 1.0 / st, 1.0)
        P.turn("shell", rx=-8 * air)
        stalks(P, t, sway=0, back=-25 * air + 15 * squash)
        out.append(P)
    return out


# ====================================================================== making one

def make_snail(name, q, coat, path, size=1024, faces=9000, quick=False, eye=None, extras=None):
    LP.fresh_scene()
    body, rig = build_snail(name, q)
    step = q.get("step", 0.0011)
    ob, F, lo = LP.make_body_mesh(body, step, faces, pad=0.012)
    LP.unwrap(ob)
    img = LP.paint(body, ob, F, lo, step, 512 if quick else size, lambda P, N, R, v: coat(P, N, R, body), 0,
                   tau=0.0015, ao_reach=0.025)
    tex = LP.to_image(name + "_skin", img)
    ob.data.materials.append(LP.material(name + "_skin", tex, rough=q.get("rough", 0.42)))
    arm = LP.build_armature(body, name)
    co = np.array([v.co[:] for v in ob.data.vertices])
    LP.skin(ob, arm, LP.weights(body, co, tau=0.002))
    eye = eye or {}
    eimg, _ = LP.eye_texture(128, eye.get("iris", (0.08, 0.06, 0.05)), eye.get("pupil", "round"),
                             iris_r=eye.get("iris_r", 0.66), pupil_r=eye.get("pupil_r", 0.5),
                             sclera=eye.get("sclera", (0.95, 0.95, 0.92)))
    LP.add_eyes(body, arm, LP.to_image(name + "_eye", eimg))
    ws, rs, ss = q.get("speeds", (0.25, 0.9, 2.4))
    clips = {"idle": idle(body, rig, 90 if quick else 180),
             "walk": glide(body, rig, 40, 0.06, 3, 1.5)}
    if not quick:
        clips["run"] = glide(body, rig, 20, 0.1, 5, 3, head_down=4, back=-8, rate=2)
        clips["sprint"] = glide(body, rig, 10, 0.16, 6, 5, head_down=10, back=-38, bounce=0.006, rate=3)
        clips["sit"] = rest(body, rig)
        clips["lie"] = withdrawn(body, rig)
        clips["jump"] = hop(body, rig)
    for n, poses in clips.items():
        LP.write_action(arm, body, n, poses)
    import bpy
    arm.animation_data.action = bpy.data.actions.get("idle")
    ex = {"walk_speed": ws, "run_speed": rs, "sprint_speed": ss, "size": round(body.extras["size"], 3)}
    ex.update(extras or {})
    LP.export(path, arm, ex)
    LP.save_blend(path[:-4] + ".blend")
    return body
