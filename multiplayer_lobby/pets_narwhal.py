"""
The tiny narwhal: a round little whale swimming through the air beside its owner - a spiral tusk out of
its upper lip, two small flippers, its flukes beating up and down. Its shape comes from a few numbers
(pets_species.py, NARWHAL); lobby_pets.py turns the solids into the mesh. The game floats it `hover`
metres over the floor (the armature's extras).

The skeleton (Z up, the head towards -Y, +x the animal's left):

    root (the body's middle) - head - tusk, eye_l/r
          \\ flipper_l/r
          \\ tail1 - tail2 - tail3 - flukes

Clips (30 frames a second, in place: the game moves it):

    idle     hanging in the air: slow beats of the flukes, the flippers sculling, looking about (loops)
    walk     swimming along: a wave down the body to the flukes (loops)
    run      swimming faster (loops)
    sprint   racing: big quick beats, the body arching into each (loops)
    sit      drifting: barely a beat, rolling a little side to side (loops)
    lie      asleep in the air: eyes shut, nose a little up, slow breaths (loops)
    jump     a leap: up and a roll all the way round (once)
"""

import math

import numpy as np

import lobby_pets as LP
from lobby_pets import Cone, Ellipsoid, Pose, rot_xyz, smoothstep, unit

TAU = 2 * math.pi


def sq(x):
    return x * x


# ====================================================================== the body

def skin_along(B, p0, d, reach=0.3):
    """Where a ray from p0 (inside) along d leaves the body made of its solids so far (blended as the mesh
    will be)."""
    def field(x):
        f = np.ones(1)
        for s in B.solids:
            dist = s.dist(x)
            f = LP.smax(f, -dist, s.k) if s.sub else LP.smin(f, dist, s.k)
        return float(f[0])
    lo, hi = 0.0, reach
    for _ in range(40):
        mid = (lo + hi) / 2
        if field((np.asarray(p0) + np.asarray(d) * mid)[None, :]) < 0:
            lo = mid
        else:
            hi = mid
    return np.asarray(p0) + np.asarray(d) * lo


def build_narwhal(name, q):
    B = LP.Body(name)
    L, R, z0 = q["len"], q["girth"], q["z"]
    y0 = -L * 0.45                                   # the nose's end
    def at(t):                                       # a point on the body's middle line, t: 0 nose .. 1 tail
        return np.array([0, y0 + L * t, z0 + q.get("tail_up", 0.08) * R * smoothstep(0.6, 1.0, t)])

    # ---------------------------------------------------------------- bones
    B.bone("root", at(0.46), at(0.3), zone=L * 0.12)
    B.bone("head", at(0.3), at(0.02), "root", zone=L * 0.1)
    B.bone("tail1", at(0.46), at(0.64), "root", zone=L * 0.08)
    B.bone("tail2", at(0.64), at(0.8), "tail1", zone=L * 0.06)
    B.bone("tail3", at(0.8), at(0.94), "tail2", zone=L * 0.05)
    B.bone("flukes", at(0.94), at(1.12), "tail3", zone=L * 0.04)

    # ---------------------------------------------------------------- the body: a round teardrop
    ts = [0.05, 0.16, 0.3, 0.46, 0.62, 0.76, 0.87, 0.96]
    rs = [0.62, 0.9, 1.0, 0.96, 0.74, 0.47, 0.27, 0.16]
    bones = ["head", "head", "root", "tail1", "tail2", "tail3", "flukes"]          # each stretch's
    for i in range(len(ts) - 1):
        a, b = at(ts[i]), at(ts[i + 1])
        flat = dict(flat=[1, 0, 0], thin=0.72) if ts[i] >= 0.76 else {}      # the tail's stock, narrow across
        region = "head" if ts[i + 1] <= 0.3 else "body"
        B.add(Cone(a, b, R * rs[i], R * rs[i + 1], bones[i], region, k=R * 0.25, **flat))
    # the melon: the round forehead
    hc = at(0.13) + np.array([0, 0, R * 0.06])
    B.add(Ellipsoid(hc, [R * 0.82, R * 0.8, R * 0.8], "head", "head", k=R * 0.3))
    B.extras["head_c"] = hc
    # the belly a little fuller
    B.add(Ellipsoid(at(0.38) + np.array([0, 0, -R * 0.2]), [R * 0.85, L * 0.2, R * 0.75], "root", "body", k=R * 0.35))

    # ---------------------------------------------------------------- flukes: two lobes, flat, swept back
    fl = q["fluke"]
    base = at(0.98)
    for s in (1, -1):
        sweep = math.radians(fl.get("sweep", 32))
        d = np.array([s * math.cos(sweep), math.sin(sweep), 0.0])
        c = base + d * fl["span"] * 0.5
        rot = rot_xyz(0, 0, s * math.degrees(sweep))
        B.add(Ellipsoid(c, [fl["span"] * 0.55, fl["chord"] * 0.5, fl["thick"]], "flukes", "fluke", k=R * 0.12,
                        rot=rot))
    # ---------------------------------------------------------------- flippers: small round paddles
    fp = q["flipper"]
    for s, side in ((1, "l"), (-1, "r")):
        root_p = at(0.26) + np.array([s * R * 0.72, 0, -R * 0.5])
        d = unit([s * 0.75, 0.45, -0.5])
        tip = root_p + d * fp["len"]
        B.bone("flipper_" + side, root_p, tip, "root", zone=fp["len"] * 0.3)
        c = root_p + d * fp["len"] * 0.55
        # (flat across its own up: its broad face looking up and out)
        up = unit(np.cross(d, [0, 1, 0]))
        fwd = unit(np.cross(up, d))
        rot = np.stack([d, fwd, up], axis=1)
        B.add(Ellipsoid(c, [fp["len"] * 0.55, fp["chord"] * 0.5, fp["thick"]], "flipper_" + side, "flipper",
                        k=R * 0.15, rot=rot))

    # ---------------------------------------------------------------- the tusk: out of the upper lip, left
    tk = q["tusk"]
    tb = at(0.04) + np.array([R * 0.16, -R * 0.1, -R * 0.08])
    td = unit([0.04, -1, tk.get("up", 0.1)])
    tt = tb + td * tk["len"]
    B.bone("tusk", tb, tt, "head", zone=0)
    B.add(Cone(tb - td * tk["r"] * 0.5, tt, tk["r"], tk.get("tip", 0.0018), "tusk", "tusk", k=tk["r"] * 0.6))
    B.extras["tusk"] = (tb, tt)

    # ---------------------------------------------------------------- eyes, low on the head; the mouth
    er = q["eye"]
    for s, side in ((1, "l"), (-1, "r")):
        gaze = unit([s * 0.86, -0.42, 0.12])
        # (a bead on the skin, most of it out, no socket: shut, it squashes to a line - the bone's z is up)
        c = skin_along(B, at(0.17) + np.array([0, 0, -R * 0.1]), gaze) - gaze * er * 0.3
        B.bone("eye_" + side, c, c + gaze * er * 1.5, "head", zone=0)
        B.eye(c, er, gaze, (0, 0, 1), bone="eye_" + side)
    B.extras["mouth"] = at(0.06) + np.array([0, 0, -R * 0.3])
    B.extras["blowhole"] = at(0.24)

    rig = {"tail": ["tail1", "tail2", "tail3", "flukes"], "flippers": ["flipper_l", "flipper_r"],
           "eyes": ["eye_l", "eye_r"], "L": L, "R": R}
    B.extras["size"] = q.get("size", 0.5)
    B.extras.update(L=L, R=R, z0=z0, y0=y0, sk=R)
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
        P.scale[e] = (1.0, 1.0, 1.0) if k > 0.999 else (1.0, 1.0, 0.1 + 0.9 * k)


def beat(P, rig, ph, amp, lag=0.12, up=0.0):
    """The flukes' beat: a wave down the tail (amp degrees at the flukes, less nearer the body), the body
    pitching a little against it."""
    for i, nm in enumerate(rig["tail"]):
        k = (0.35, 0.55, 0.8, 1.0)[i]
        P.turn(nm, rx=up * (1 if i == 0 else 0) + amp * k * math.sin(TAU * (ph - i * lag)))
    P.turn("root", rx=-amp * 0.12 * math.sin(TAU * (ph + 0.1)))
    P.turn("head", rx=amp * 0.1 * math.sin(TAU * (ph + 0.25)))


def scull(P, rig, ph, amp, back=0.0, rate=1.0):
    """The flippers paddling (each a little out of step), held back by `back` degrees."""
    for i, nm in enumerate(rig["flippers"]):
        s = 1 if nm.endswith("_l") else -1
        a = amp * math.sin(TAU * (ph * rate) + i * 0.6)
        P.turn(nm, rx=back + a * 0.6, rz=s * (a * 0.4 - back * 0.3), ry=s * a * 0.5)


def swim(body, rig, frames, amp, bob, rate=1, back=0.0, arch=0.0):
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        beat(P, rig, ph * rate, amp)
        P.shift = np.array([0, 0, bob * math.sin(TAU * (ph * rate - 0.2))])
        P.turn("root", rx=arch * math.sin(TAU * ph * rate), rz=2.5 * math.sin(TAU * ph))
        P.turn("head", rz=-2.0 * math.sin(TAU * ph))
        scull(P, rig, ph, 10, back=back, rate=rate)
        blink(P, rig, ph, at=(0.6,) if frames > 30 else ())
        out.append(P)
    return out


def idle(body, rig, frames=180):
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        beat(P, rig, ph * 3, 9)
        yaw = 16 * smoothstep(0.1, 0.2, ph) * (1 - smoothstep(0.34, 0.44, ph)) \
            - 14 * smoothstep(0.58, 0.68, ph) * (1 - smoothstep(0.82, 0.92, ph))
        P.turn("head", rz=yaw * 0.7, rx=3 * math.sin(TAU * ph * 2))
        P.turn("root", rz=yaw * 0.3, ry=4 * math.sin(TAU * ph))
        scull(P, rig, ph, 14, rate=4)
        P.shift = np.array([0, 0, 0.008 * math.sin(TAU * ph * 3 - 0.5)])
        blink(P, rig, ph, at=(0.27, 0.74))
        out.append(P)
    return out


def drift(body, rig, frames=150):
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        beat(P, rig, ph * 2, 5)
        P.turn("root", ry=9 * math.sin(TAU * ph), rx=-3)
        P.turn("head", rz=6 * math.sin(TAU * ph * 2 + 0.4))
        scull(P, rig, ph, 8, rate=3)
        P.shift = np.array([0, 0, 0.006 * math.sin(TAU * ph * 2)])
        blink(P, rig, ph, at=(0.4, 0.9), width=0.07)
        out.append(P)
    return out


def asleep(body, rig, frames=150):
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        breath = math.sin(TAU * ph * 2)
        P.turn("root", rx=-7 + 1.5 * breath, ry=14)
        P.turn("head", rx=-3)
        for i, nm in enumerate(rig["tail"]):
            P.turn(nm, rx=-4 - 2 * i + 2 * math.sin(TAU * (ph * 2 - i * 0.1)))
        scull(P, rig, ph, 4, back=20, rate=2)
        P.shift = np.array([0, 0, -0.02 + 0.006 * breath])
        blink(P, rig, ph, closed=1.0)
        out.append(P)
    return out


def leap(body, rig, frames=33):
    """Up, a roll all the way round, and down again."""
    out = []
    for f in range(frames + 1):
        t = f / frames
        P = Pose(body)
        air = math.sin(math.pi * t)
        roll = 360 * smoothstep(0.15, 0.85, t)
        P.shift = np.array([0, 0, 0.14 * air])
        P.turn("root", ry=roll, rx=-14 * math.sin(TAU * t))
        beat(P, rig, t * 2, 18)
        scull(P, rig, t, 6, back=30 * air)
        out.append(P)
    return out


# ====================================================================== making one

def make_narwhal(name, q, coat, path, size=1024, faces=9000, quick=False, eye=None, extras=None):
    LP.fresh_scene()
    body, rig = build_narwhal(name, q)
    step = q.get("step", 0.001)
    ob, F, lo = LP.make_body_mesh(body, step, faces, pad=0.01)
    LP.unwrap(ob)
    img = LP.paint(body, ob, F, lo, step, 512 if quick else size, lambda P, N, R, v: coat(P, N, R, body), 0,
                   tau=0.0018, ao_reach=q.get("ao_reach", 0.025))
    tex = LP.to_image(name + "_skin", img)
    ob.data.materials.append(LP.material(name + "_skin", tex, rough=q.get("rough", 0.35)))
    arm = LP.build_armature(body, name)
    co = np.array([v.co[:] for v in ob.data.vertices])
    LP.skin(ob, arm, LP.weights(body, co, tau=0.002))
    eye = eye or {}
    eimg, _ = LP.eye_texture(128, eye.get("iris", (0.1, 0.08, 0.08)), eye.get("pupil", "round"),
                             iris_r=eye.get("iris_r", 0.86), pupil_r=eye.get("pupil_r", 0.5),
                             sclera=eye.get("sclera", (0.2, 0.18, 0.2)))
    LP.add_eyes(body, arm, LP.to_image(name + "_eye", eimg))
    ws, rs, ss = q.get("speeds", (1.2, 3.0, 6.0))
    clips = {"idle": idle(body, rig, 90 if quick else 180),
             "walk": swim(body, rig, 36, 10, 0.006, back=10)}
    if not quick:
        clips["run"] = swim(body, rig, 20, 13, 0.01, back=24, arch=2)
        clips["sprint"] = swim(body, rig, 12, 17, 0.014, back=40, arch=4)
        clips["sit"] = drift(body, rig)
        clips["lie"] = asleep(body, rig)
        clips["jump"] = leap(body, rig)
    for n, poses in clips.items():
        LP.write_action(arm, body, n, poses)
    import bpy
    arm.animation_data.action = bpy.data.actions.get("idle")
    ex = {"walk_speed": ws, "run_speed": rs, "sprint_speed": ss, "size": round(body.extras["size"], 3),
          "hover": q.get("hover", 0.85)}
    ex.update(extras or {})
    LP.export(path, arm, ex)
    LP.save_blend(path[:-4] + ".blend")
    return body
