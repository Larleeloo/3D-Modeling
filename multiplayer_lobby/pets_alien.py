"""
The space alien: a little big-headed alien that follows its owner round the lobby - a bulb of a head
with two great almond eyes and two antennae with round tips, a round tummy, thin arms with three long
fingers, short legs on two-toed feet. All twenty share the one shape (made once); each pattern is a
coat of its own (pets_alien_coats.py), some of them glowing in the dark.

The skeleton (Z up, the face towards -Y, +x the alien's left):

    root (the pelvis) - spine - chest - neck - head - ant1_l/r - ant2_l/r, eye_l/r
                                     \\ arm_l/r - fore_l/r - hand_l/r
         \\ thigh_l/r - shin_l/r - foot_l/r

Clips (30 frames a second, in place: the game moves it):

    idle     standing: breathing, looking about, the antennae swaying, blinks, a little wave (loops)
    walk     quick little steps, the arms swinging (loops)
    run      running, the arms pumping (loops)
    sprint   racing: leaning far forward, the arms streaming out behind (loops)
    sit      sitting on the floor, its legs out in front, swinging its feet (loops)
    lie      asleep on its back, its hands on its tummy (loops)
    jump     a hop with both arms up (once)
"""

import math

import numpy as np

import lobby_pets as LP
from lobby_pets import Cone, Ellipsoid, Pose, rot_between, rot_xyz, smoothstep, unit
from pets_narwhal import skin_along

TAU = 2 * math.pi

# the shape (metres): about 0.6 tall to the top of its head, 0.7 to the tips of its antennae
ALIEN = dict(
    hip=0.2, hip_x=0.04, ankle_z=0.036, ankle_x=0.045,
    thigh_r=0.025, knee_r=0.0185, ankle_r=0.015,
    foot=dict(len=0.066, w=0.024, h=0.019, toe=0.0118),
    pelvis=dict(c=(0, 0.006, 0.212), r=(0.058, 0.048, 0.044)),
    belly=dict(c=(0, -0.006, 0.256), r=(0.066, 0.06, 0.064)),
    chest=dict(c=(0, 0.003, 0.318), r=(0.054, 0.044, 0.046)),
    shoulder=dict(x=0.056, z=0.336), arm=(0.068, 0.062), arm_r=(0.0155, 0.0118, 0.0102), a_pose=32,
    hand=dict(palm=(0.0075, 0.0145, 0.016), finger=0.025, finger_r=0.0051, tip=0.0062, spread=22),
    neck=dict(z=(0.33, 0.41), r=(0.023, 0.0205)),
    head=dict(c=(0, 0.006, 0.49), r=(0.118, 0.106, 0.104), face=(0, -0.004, 0.468), face_r=0.088,
              chin=(0, -0.04, 0.404), chin_r=0.03),
    eye=dict(r=0.041, shape=(1.0, 0.56, 0.4), x=0.02, z=0.474, out=27, tilt=17, sink=0.45,
             socket=(1.07, 1.12, 0.9)),
    antenna=dict(base=(0.42, 0.12), len=(0.055, 0.048), r=(0.0062, 0.005, 0.0042), bulb=0.0155),
    size=0.6, step=0.0016, faces=12000,
)

# each gait: the share of a cycle a foot is down, how high a foot lifts, how far it goes back while down
# (metres), the lean forward (degrees), frames a cycle
GAITS = {
    "walk": dict(duty=0.58, lift=0.032, sweep=0.13, lean=3, frames=12),
    "run": dict(duty=0.36, lift=0.06, sweep=0.16, lean=10, frames=10),
    "sprint": dict(duty=0.28, lift=0.075, sweep=0.17, lean=22, frames=8),
}


def gait_speed(kind):
    g = GAITS[kind]
    return g["sweep"] / (g["duty"] * g["frames"] / LP.FPS)


def mir(v, s):
    """A direction given for the left side, for side s (+1 left, -1 right)."""
    return unit([s * v[0], v[1], v[2]])


# ====================================================================== the body

def build_alien(name, q):
    B = LP.Body(name)
    hz, yb = q["hip"], 0.006

    # ---------------------------------------------------------------- the spine and the trunk
    B.bone("root", [0, yb, hz], [0, yb, hz + 0.045], zone=0.02)
    B.bone("spine", [0, yb, hz + 0.045], [0, 0.002, 0.3], "root", zone=0.025)
    B.bone("chest", [0, 0.002, 0.3], [0, 0.002, 0.342], "spine", zone=0.02)
    B.bone("neck", [0, 0.004, 0.342], [0, 0.0, 0.405], "chest", zone=0.016)
    B.bone("head", [0, 0.0, 0.405], [0, 0.0, 0.6], "neck", zone=0.018)
    pe, be, ch = q["pelvis"], q["belly"], q["chest"]
    B.add(Ellipsoid(pe["c"], pe["r"], "root", "body"))
    B.add(Ellipsoid(be["c"], be["r"], "spine", "body", k=0.03))
    B.add(Ellipsoid(ch["c"], ch["r"], "chest", "body", k=0.03))
    nz, nr = q["neck"]["z"], q["neck"]["r"]
    B.add(Cone([0, 0.004, nz[0]], [0, 0.0, nz[1]], nr[0], nr[1], "neck", "body", k=0.014))

    # ---------------------------------------------------------------- the head: a bulb, narrowing to the chin
    hd = q["head"]
    hc = np.array(hd["c"], float)
    B.add(Ellipsoid(hc, hd["r"], "head", "head", k=0.02))
    B.add(Cone(hd["face"], hd["chin"], hd["face_r"], hd["chin_r"], "head", "head", k=0.035))
    B.extras["head_c"] = hc

    # ---------------------------------------------------------------- legs and two-toed feet
    rig = {"legs": [], "arms": [], "eyes": ["eye_l", "eye_r"], "ants": []}
    for s, sd in ((1, "l"), (-1, "r")):
        hip = np.array([s * q["hip_x"], yb, hz])
        ankle = np.array([s * q["ankle_x"], yb - 0.002, q["ankle_z"]])
        knee = (hip + ankle) / 2 + np.array([s * 0.002, -0.009, 0])
        ft = q["foot"]
        toe = np.array([s * (q["ankle_x"] + 0.002), -0.062, 0.012])
        B.bone("thigh_" + sd, hip, knee, "root", zone=0.022)
        B.bone("shin_" + sd, knee, ankle, "thigh_" + sd, zone=0.018)
        B.bone("foot_" + sd, ankle, toe, "shin_" + sd, zone=0.012)
        B.add(Cone(hip + np.array([0, 0, 0.012]), knee, q["thigh_r"], q["knee_r"], "thigh_" + sd, "leg", k=0.014))
        B.add(Cone(knee, ankle, q["knee_r"], q["ankle_r"], "shin_" + sd, "leg", k=0.006))
        fc = np.array([s * (q["ankle_x"] + 0.001), -0.016, ft["h"]])
        B.add(Ellipsoid(fc, [ft["w"], ft["len"] * 0.62, ft["h"]], "foot_" + sd, "foot", k=0.012))
        for t in (1, -1):
            c = fc + np.array([t * ft["w"] * 0.42, -ft["len"] * 0.55, -ft["h"] * 0.25])
            B.add(Ellipsoid(c, [ft["toe"], ft["toe"] * 1.3, ft["toe"] * 0.95], "foot_" + sd, "foot", k=0.005))
        rig["legs"].append(dict(side=s, chain=["thigh_" + sd, "shin_" + sd, "foot_" + sd], home=ankle,
                                hip=hip, toe=unit(toe - ankle)))

    # ---------------------------------------------------------------- arms and three-fingered hands
    a = math.radians(q["a_pose"])
    for s, sd in ((1, "l"), (-1, "r")):
        sh = np.array([s * q["shoulder"]["x"], 0.004, q["shoulder"]["z"]])
        d1 = unit([s * math.sin(a), 0.0, -math.cos(a)])
        elbow = sh + d1 * q["arm"][0]
        d2 = unit([s * math.sin(a) * 0.95, -0.12, -math.cos(a)])
        wrist = elbow + d2 * q["arm"][1]
        hq = q["hand"]
        B.bone("arm_" + sd, sh, elbow, "chest", zone=0.016)
        B.bone("fore_" + sd, elbow, wrist, "arm_" + sd, zone=0.014)
        B.bone("hand_" + sd, wrist, wrist + d2 * (hq["palm"][2] * 1.6 + hq["finger"]), "fore_" + sd, zone=0.008)
        r0, r1, r2 = q["arm_r"]
        B.add(Cone(sh, elbow, r0, r1, "arm_" + sd, "arm", k=0.009))
        B.add(Cone(elbow, wrist, r1, r2, "fore_" + sd, "arm", k=0.004))
        # the hand's own axes: along the forearm, forward across it, and the palm's normal
        f = np.array([0, -1.0, 0])
        f = unit(f - d2 * (d2 @ f))
        n = np.cross(d2, f)
        pc = wrist + d2 * hq["palm"][2] * 0.85
        B.add(Ellipsoid(pc, hq["palm"], "hand_" + sd, "hand", k=0.006, rot=np.stack([n, f, d2], axis=1)))
        for i, phi in enumerate((hq["spread"], 0.0, -hq["spread"])):
            fd = unit(d2 * math.cos(math.radians(phi)) + f * math.sin(math.radians(phi)))
            fb = pc + d2 * hq["palm"][2] * 0.55 + f * hq["palm"][1] * 0.55 * math.sin(math.radians(phi)) * 2.2
            ln = hq["finger"] * (0.92 if i != 1 else 1.0)
            B.add(Cone(fb, fb + fd * ln, hq["finger_r"], hq["finger_r"] * 0.88, "hand_" + sd, "hand", k=0.004))
            B.add(Ellipsoid(fb + fd * ln, [hq["tip"]] * 3, "hand_" + sd, "hand", k=0.003))
        rig["arms"].append(dict(side=s, chain=["arm_" + sd, "fore_" + sd, "hand_" + sd], shoulder=sh,
                                hand=unit(d2)))

    # ---------------------------------------------------------------- eyes: great almonds, tilted up at the ends
    e = q["eye"]
    sockets = []
    for s, sd in ((1, "l"), (-1, "r")):
        out = math.radians(e["out"])
        gaze = unit([s * math.sin(out), -math.cos(out), 0.04])
        skin = skin_along(B, np.array([s * e["x"], -0.02, e["z"]]), gaze, reach=0.2)
        c = skin - gaze * e["r"] * e["shape"][2] * e["sink"]
        up0 = unit(np.array([0, 0, 1.0]) - gaze * gaze[2])
        x0 = unit(np.cross(up0, gaze))
        tilt = math.radians(s * e["tilt"])
        up = unit(up0 * math.cos(tilt) - x0 * math.sin(tilt))
        B.bone("eye_" + sd, c, c + gaze * 0.02, "head", zone=0)
        B.eye(c, e["r"], gaze, up, bone="eye_" + sd, shape=e["shape"])
        # (set into a shallow socket of its own shape, the skin coming round its edge)
        across = unit(np.cross(up, gaze))
        sk = np.array(e["shape"]) * np.array(e["socket"]) * e["r"]
        sockets.append(Ellipsoid(c, sk, "head", "head", k=0.004, sub=True,
                                 rot=np.stack([across, up, gaze], axis=1)))
    B.add(*sockets)

    # ---------------------------------------------------------------- antennae with round tips
    an = q["antenna"]
    for s, sd in ((1, "l"), (-1, "r")):
        db = unit([s * an["base"][0], an["base"][1], 1])
        base = skin_along(B, hc, db, reach=0.2) - db * 0.004
        mid = base + unit([s * 0.28, 0.05, 1]) * an["len"][0]
        tip = mid + unit([s * 0.6, -0.12, 1]) * an["len"][1]
        B.bone("ant1_" + sd, base, mid, "head", zone=0.01)
        B.bone("ant2_" + sd, mid, tip, "ant1_" + sd, zone=0.01)
        r0, r1, r2 = an["r"]
        B.add(Cone(base - db * 0.006, mid, r0 * 1.25, r1, "ant1_" + sd, "stalk", k=0.008))
        B.add(Cone(mid, tip, r1, r2, "ant2_" + sd, "stalk", k=0.003))
        B.add(Ellipsoid(tip + unit(tip - mid) * an["bulb"] * 0.7, [an["bulb"]] * 3, "ant2_" + sd, "bulb", k=0.004))
        rig["ants"].append(("ant1_" + sd, "ant2_" + sd, s))
        B.extras["bulb_" + sd] = tip + unit(tip - mid) * an["bulb"] * 0.7

    # ---------------------------------------------------------------- where the face's features are painted
    B.extras["mouth"] = skin_along(B, np.array([0, -0.02, 0.418]), unit([0, -1, -0.08]), reach=0.2)
    B.extras["nose"] = skin_along(B, np.array([0, -0.02, 0.44]), unit([0, -1, 0.02]), reach=0.2)
    B.extras["size"] = q["size"]
    return B, rig


# ====================================================================== posing helpers

class Ground:
    """The skin's lowest point in a pose (the mesh's vertices carried by their bones): to set a pose down
    on the floor."""

    def __init__(self, body, co, W):
        self.body, self.co, self.W = body, co, W
        limbs = [n for n in body.bones if n.split("_")[0] in ("thigh", "shin", "foot", "arm", "fore", "hand")]
        self.trunk = sum(W[n] for n in body.bones if n not in limbs) > 0.5

    def posed(self, P):
        D = P.deltas()
        out = np.zeros_like(self.co)
        for b, w in self.W.items():
            if w.any():
                L, t = D[b]
                out += w[:, None] * (self.co @ L.T + t)
        return out

    def lowest(self, P, trunk=False):
        v = self.posed(P)
        return float(v[self.trunk, 2].min() if trunk else v[:, 2].min())


def aim(P, name, want):
    """Turns a bone so it points along `want` (armature space), its parents as they are posed."""
    D = P.deltas()
    b = P.body.bones[name]
    Lp = D[b.parent][0] if b.parent else np.eye(3)
    P.R[name] = rot_between(unit(b.tail - b.head), Lp.T @ unit(want))


def where(P, bone, point):
    """Where a rest point on `bone` is in the pose."""
    L, t = P.deltas()[bone]
    return L @ np.asarray(point, float) + t


def foot(P, leg, ankle, pitch=0.0, bend=(0, -1, 0.0), toe=None):
    """A foot's ankle at `ankle`, the foot pitched by `pitch` degrees (+: toes down) or pointing along `toe`."""
    d = rot_xyz(pitch) @ leg["toe"] if toe is None else unit(toe)
    LP.ik_leg(P, leg["chain"], ankle, bend, foot_dirs=[d])


def arm_dirs(P, arm, upper, fore, hand=None):
    """An arm by the directions of its bones (given for the left side; mirrored for the right)."""
    s = arm["side"]
    aim(P, arm["chain"][0], mir(upper, s))
    aim(P, arm["chain"][1], mir(fore, s))
    if hand is not None:
        aim(P, arm["chain"][2], mir(hand, s))


def hang(P, rig, swing=(0.0, 0.0), bend=18.0):
    """Arms hanging at its sides (clear of its tummy), swung back by swing degrees (left, right)."""
    for arm, sw in zip(rig["arms"], swing):
        a = math.radians(sw)
        b = math.radians(sw - bend - 12 * max(0.0, -sw) / 20)
        arm_dirs(P, arm, (0.32, math.sin(a), -math.cos(a)), (0.24, math.sin(b), -math.cos(b)))


def look(P, yaw=0.0, pitch=0.0, tilt=0.0):
    """The head turned (degrees: yaw to its left, pitch down, tilt to its left), shared with the neck."""
    P.turn("neck", rx=pitch * 0.35, rz=yaw * 0.35)
    P.turn("head", rx=pitch * 0.65, ry=-tilt, rz=yaw * 0.65)


def antennae(P, rig, back=0.0, sway=(0.0, 0.0), spread=0.0, flutter=0.0):
    """The antennae leaning back (degrees), swaying forward/back (each part), spread apart; flutter: the tips
    to the sides."""
    for a1, a2, s in rig["ants"]:
        P.turn(a1, rx=-back * 0.5 + sway[0], ry=-s * spread)
        P.turn(a2, rx=-back * 0.5 + sway[1], ry=-s * flutter)


def blink(P, rig, ph, at=(), width=0.045, closed=None):
    k = 1.0
    for a in at:
        d = abs(((ph - a + 0.5) % 1) - 0.5)
        k = min(k, smoothstep(0, width, d))
    if closed is not None:
        k = min(k, 1 - closed)
    for e in rig["eyes"]:
        P.scale[e] = (1.0, 1.0, 1.0) if k > 0.999 else (1.0, 1.0, 0.08 + 0.92 * k)


def breathe(P, ph, amp=1.0):
    b = math.sin(TAU * ph)
    P.turn("chest", rx=-1.2 * amp * b)
    P.turn("spine", rx=0.6 * amp * b)


def lean(P, deg):
    P.turn("root", rx=deg * 0.4)
    P.turn("spine", rx=deg * 0.35)
    P.turn("chest", rx=deg * 0.25)


# ====================================================================== the clips

def locomotion(body, rig, kind):
    """A walk, a run or a sprint (GAITS): in place, the floor going back under the feet at gait_speed(kind)."""
    g = GAITS[kind]
    duty, lift, S, frames = g["duty"], g["lift"], g["sweep"], g["frames"]
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        mid = ph - duty / 2                          # (0: the left foot right under the hip)
        if kind == "walk":
            z = -0.014 + 0.006 * math.cos(2 * TAU * mid)
            P.shift = np.array([0.006 * math.cos(TAU * mid), 0, z])
            P.turn("root", ry=-3 * math.cos(TAU * mid), rz=-6 * math.cos(TAU * ph))
            P.turn("chest", rz=7 * math.cos(TAU * ph))
            lean(P, g["lean"])
            look(P, yaw=-4 * math.cos(TAU * ph), pitch=-g["lean"] * 0.6 + 2 * math.cos(2 * TAU * mid))
            hang(P, rig, (24 * math.cos(TAU * ph), -24 * math.cos(TAU * ph)))
            antennae(P, rig, back=3, sway=(5 * math.cos(2 * TAU * mid - 1.0), 8 * math.cos(2 * TAU * mid - 1.9)))
        elif kind == "run":
            z = -0.022 - 0.01 * math.cos(2 * TAU * mid)
            P.shift = np.array([0.003 * math.cos(TAU * mid), 0, z])
            P.turn("root", rz=-8 * math.cos(TAU * ph))
            P.turn("chest", rz=10 * math.cos(TAU * ph))
            lean(P, g["lean"])
            look(P, yaw=-5 * math.cos(TAU * ph), pitch=-g["lean"] * 0.7 + 3 * math.cos(2 * TAU * mid + 0.6))
            for arm in rig["arms"]:
                th = math.radians(48 * math.cos(TAU * ph) * arm["side"])
                arm_dirs(P, arm, (0.32, math.sin(th), -math.cos(th)),
                         (0.14, math.sin(th - math.radians(88)), -math.cos(th - math.radians(88))))
            antennae(P, rig, back=12, sway=(7 * math.cos(2 * TAU * mid - 1.0), 12 * math.cos(2 * TAU * mid - 1.9)))
        else:
            z = -0.03 - 0.012 * math.cos(2 * TAU * mid)
            P.shift = np.array([0, 0, z])
            P.turn("root", rz=-6 * math.cos(TAU * ph))
            P.turn("chest", rz=5 * math.cos(TAU * ph))
            lean(P, g["lean"])
            look(P, pitch=-g["lean"] * 0.85 + 3 * math.cos(2 * TAU * mid + 0.6))
            for arm in rig["arms"]:
                w = math.radians(72 + 5 * math.sin(2 * TAU * ph + arm["side"]))
                arm_dirs(P, arm, (0.42, math.sin(w), -math.cos(w)), (0.36, math.sin(w + 0.18), -math.cos(w + 0.18)))
            antennae(P, rig, back=58, sway=(4 * math.cos(2 * TAU * mid - 1.0), 9 * math.cos(2 * TAU * mid - 1.9)),
                     flutter=7 * math.sin(4 * TAU * ph))
        breathe(P, ph * (1 if kind == "walk" else 2), 0.6)
        blink(P, rig, ph, at=(0.7,) if kind == "walk" else ())
        for leg in rig["legs"]:
            phi = (ph - (0.0 if leg["side"] > 0 else 0.5)) % 1.0
            home = leg["home"]
            if phi < duty:                          # down, going back under it
                u = phi / duty
                y = home[1] - S / 2 + S * u
                heel = smoothstep(0.62, 1.0, u)     # the heel coming up before the foot leaves the floor
                zz = home[2] + 0.024 * heel
                pitch = 32 * heel - 8 * (1 - smoothstep(0.0, 0.18, u))
            else:                                   # up, swinging forward
                u = (phi - duty) / (1 - duty)
                e = 0.5 - 0.5 * math.cos(math.pi * u)
                y = home[1] + S / 2 - S * e
                up = math.sin(math.pi * min(1.0, u * 1.15)) ** (0.8 if kind == "walk" else 0.6)
                zz = home[2] + 0.024 * (1 - smoothstep(0.0, 0.4, u)) + lift * up
                pitch = 32 * (1 - smoothstep(0.0, 0.55, u)) - 12 * smoothstep(0.55, 1.0, u)
            foot(P, leg, np.array([home[0] * 0.92, y, zz]), pitch)
        out.append(P)
    return out


def idle(body, rig, frames=180):
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        P.shift = np.array([0.004 * math.sin(TAU * ph), 0, -0.006 - 0.002 * math.sin(TAU * ph * 3)])
        P.turn("root", ry=-2 * math.sin(TAU * ph))
        breathe(P, ph * 3, 1.0)
        yaw = 24 * smoothstep(0.06, 0.13, ph) * (1 - smoothstep(0.24, 0.31, ph)) \
            - 18 * smoothstep(0.66, 0.72, ph) * (1 - smoothstep(0.8, 0.86, ph))
        tilt = 13 * smoothstep(0.58, 0.63, ph) * (1 - smoothstep(0.8, 0.86, ph))
        look(P, yaw=yaw, pitch=-4 + 2 * math.sin(TAU * ph * 2), tilt=tilt)
        # a little wave with its right hand
        k = smoothstep(0.36, 0.41, ph) * (1 - smoothstep(0.53, 0.58, ph))
        hang(P, rig, (3 * math.sin(TAU * ph), -3 * math.sin(TAU * ph)))
        if k > 0:
            arm = rig["arms"][1]
            wv = math.sin(TAU * (ph - 0.41) * 14) * smoothstep(0.38, 0.42, ph) * (1 - smoothstep(0.5, 0.54, ph))
            up = LP.mix(np.array([0.32, 0.0, -0.95]), np.array([0.95, -0.22, 0.22]), k)
            fo = LP.mix(np.array([0.24, -0.3, -0.92]), np.array([0.45 + 0.42 * wv, -0.25, 0.85]), k)
            arm_dirs(P, arm, up, fo, LP.mix(fo, np.array([0.5 + 0.75 * wv, -0.25, 0.85]), k))
            look(P, yaw=-6 * k, tilt=-5 * k)
        wob = math.sin(TAU * (ph - 0.4) * 9) * k
        antennae(P, rig, sway=(3 * math.sin(TAU * ph * 2) + 6 * wob, 5 * math.sin(TAU * ph * 2 - 0.9) + 10 * wob),
                 spread=2 * math.sin(TAU * ph * 3), flutter=3 * math.sin(TAU * ph * 4 + 0.5))
        blink(P, rig, ph, at=(0.2, 0.62, 0.9))
        for leg in rig["legs"]:
            foot(P, leg, leg["home"])
        out.append(P)
    return out


def sit(body, rig, ground, frames=150):
    """Sitting on the floor, legs out in front, hands on its knees, swinging its feet in turn."""
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        P.turn("root", rx=-14)
        P.turn("spine", rx=5)
        P.turn("chest", rx=5)
        breathe(P, ph * 2, 1.0)
        look(P, yaw=18 * math.sin(TAU * ph), pitch=-2 + 4 * math.sin(TAU * ph * 2 + 0.5),
             tilt=8 * smoothstep(0.4, 0.5, ph) * (1 - smoothstep(0.62, 0.72, ph)))
        P.shift = np.zeros(3)
        P.shift = np.array([0, 0.03, -ground.lowest(P, trunk=True) + 0.002])
        for leg in rig["legs"]:
            s = leg["side"]
            kick = max(0.0, math.sin(TAU * ph * 3 + (0 if s > 0 else math.pi))) ** 2
            hip = where(P, "root", leg["hip"])
            ankle = np.array([s * 0.055, hip[1] - 0.145 + 0.01 * kick, 0.028 + 0.035 * kick])
            foot(P, leg, ankle, bend=(0, -0.3, 1), toe=(s * 0.25, -0.5 + 0.3 * kick, 1))
        for arm, leg in zip(rig["arms"], rig["legs"]):
            knee = where(P, leg["chain"][1], P.body.bones[leg["chain"][1]].head)
            s = arm["side"]
            LP.ik_leg(P, arm["chain"], knee + np.array([s * 0.012, 0.03, 0.028]), (s * 1, 0.3, -0.2),
                      foot_dirs=[(s * 0.1, -1, -0.5)])
        antennae(P, rig, sway=(4 * math.sin(TAU * ph * 2), 6 * math.sin(TAU * ph * 2 - 0.8)),
                 flutter=4 * math.sin(TAU * ph * 3))
        blink(P, rig, ph, at=(0.3, 0.76))
        out.append(P)
    return out


def lie(body, rig, ground, frames=150):
    """Asleep on its back, hands on its tummy, breathing slowly."""
    out = []
    for f in range(frames + 1):
        ph = f / frames
        P = Pose(body)
        b = math.sin(TAU * ph * 2)
        P.turn("root", rx=-88)
        P.turn("spine", rx=1.5 * b)
        P.turn("chest", rx=-1.0 * b)
        # (the head is far deeper than the body: the neck bends it forward, so both lie on the floor)
        P.turn("neck", rx=14, rz=6)
        P.turn("head", rx=10, ry=-16, rz=8)
        P.shift = np.zeros(3)
        P.shift = np.array([0, -0.1, -ground.lowest(P, trunk=True) + 0.001])
        for leg in rig["legs"]:
            s = leg["side"]
            hip = where(P, "root", leg["hip"])
            ankle = np.array([s * 0.07, hip[1] - 0.152, 0.024])
            foot(P, leg, ankle, bend=(0, 0, 1), toe=(s * 0.55, -0.25, 1))
        belly = where(P, "spine", np.array(ALIEN["belly"]["c"], float))
        for arm in rig["arms"]:
            s = arm["side"]
            LP.ik_leg(P, arm["chain"], belly + np.array([s * 0.035, 0.012, 0.058 + 0.002 * b]), (s * 1, 0, -0.6),
                      foot_dirs=[(-s * 1, -0.35, 0.2)])
        antennae(P, rig, back=-10, sway=(2 * b, 3 * math.sin(TAU * ph * 2 - 0.7)))
        blink(P, rig, ph, closed=1.0)
        out.append(P)
    return out


def jump(body, rig, frames=30):
    """A hop: down, up with both arms in the air, and down again."""
    out = []
    for f in range(frames + 1):
        t = f / frames
        P = Pose(body)
        crouch = math.exp(-((t - 0.13) / 0.08) ** 2) + 0.7 * math.exp(-((t - 0.88) / 0.07) ** 2)
        air = math.sin(math.pi * min(1.0, max(0.0, (t - 0.22) / 0.58)))
        P.shift = np.array([0, 0, -0.045 * crouch + 0.17 * air])
        lean(P, 14 * crouch - 4 * air)
        look(P, pitch=-8 * crouch - 6 * air)
        hang(P, rig, (35 * crouch, 35 * crouch))
        if air > 0:
            for arm in rig["arms"]:
                up = LP.mix(np.array([0.32, 0.2, -0.93]), np.array([0.78, -0.1, 0.6]), air)
                fo = LP.mix(np.array([0.24, -0.1, -0.95]), np.array([0.58, -0.15, 0.8]), air)
                arm_dirs(P, arm, up, fo)
        land = math.exp(-((t - 0.86) / 0.05) ** 2)
        antennae(P, rig, back=-14 * crouch + 18 * air, sway=(10 * land * math.sin(TAU * t * 6), 16 * land * math.sin(TAU * t * 6 - 1)))
        for leg in rig["legs"]:
            h = leg["home"].copy()
            if air > 0:
                h = h + np.array([0, 0.012 * air, P.shift[2] + 0.06 * air])
            foot(P, leg, h, pitch=30 * air)
        blink(P, rig, t, at=(0.5,), width=0.08)
        out.append(P)
    return out


# ====================================================================== the coats: painting each in turn

class Texels:
    """Where each texel of the body's UV map is on it, the coat's regions there and how open it is
    (ambient occlusion): worked out once, painted twenty times."""

    def __init__(self, body, ob, F, lo, step, size, tau, ao_reach):
        for angle in (None, 28, 22, 16):
            if angle is not None:
                LP.unwrap(ob, angle=angle)
            pos, nor, mask, over = LP.rasterize(ob, size)
            if over <= size * size // 100000:
                break
            LP.log(f"{body.name}: {over:,} texels where the UV map overlaps itself" + ("" if angle == 16 else ": again"))
        self.size, self.mask = size, mask
        self.P, self.N = pos[mask].astype(float), nor[mask].astype(float)
        self.R = LP.regions(body, self.P, tau)
        self.ao = LP.occlusion(LP.euclidean(F, step), lo, step, self.P, self.N, ao_reach)

    def image(self, name, col):
        img = np.zeros((self.size, self.size, 3))
        img[self.mask] = np.clip(col, 0, 1)
        return LP.to_image(name, LP.dilate(img, self.mask))


def make_aliens(out, patterns, only=None, quick=False, q=None):
    """Every pattern (a list of pets_alien_coats.Pattern) as pet_alien_<n>.glb (and .blend) in `out`."""
    import bpy
    import os
    q = dict(q or ALIEN)
    LP.fresh_scene()
    body, rig = build_alien("pet_alien", q)
    step = q["step"]
    ob, F, lo = LP.make_body_mesh(body, step, q["faces"], pad=0.012)
    LP.unwrap(ob)
    tx = Texels(body, ob, F, lo, step, 512 if quick else 1024, tau=0.003, ao_reach=0.03)
    arm = LP.build_armature(body, "pet_alien")
    co = np.array([v.co[:] for v in ob.data.vertices])
    W = LP.weights(body, co, tau=0.0035)
    LP.skin(ob, arm, W)
    ground = Ground(body, co, W)
    clips = {"idle": idle(body, rig, 90 if quick else 180), "walk": locomotion(body, rig, "walk")}
    if not quick:
        clips["run"] = locomotion(body, rig, "run")
        clips["sprint"] = locomotion(body, rig, "sprint")
        clips["sit"] = sit(body, rig, ground)
        clips["lie"] = lie(body, rig, ground)
        clips["jump"] = jump(body, rig)
    for n, poses in clips.items():
        LP.write_action(arm, body, n, poses)
    arm.animation_data.action = bpy.data.actions.get("idle")
    ws, rs, ss = gait_speed("walk"), gait_speed("run"), gait_speed("sprint")
    LP.log(f"pet_alien: walk {ws:.2f} m/s, run {rs:.2f} m/s, sprint {ss:.2f} m/s")
    eyes = None
    for i, pat in enumerate(patterns):
        if only is not None and i not in only:
            continue
        name = f"pet_alien_{i}"
        LP.log(f"{name}: {pat.name}")
        col, glow = pat.paint(tx.P, tx.N, tx.R, body)
        col = col * (pat.ao_floor + (1 - pat.ao_floor) * tx.ao)[:, None]
        skin_img = tx.image(name + "_skin", col)
        glow_img = tx.image(name + "_glow", glow)
        ob.data.materials.clear()
        ob.data.materials.append(LP.material(name + "_skin", skin_img, rough=pat.rough, metal=pat.metal,
                                             emit_image=glow_img, emit=pat.glow))
        if eyes is not None:
            bpy.data.objects.remove(eyes)
        # (great dark eyes: a ring of colour round a wide pupil, glowing for some)
        ec, eg = LP.eye_texture(128, pat.iris, "round", iris_r=0.92, pupil_r=0.66, sclera=(0.02, 0.02, 0.04),
                                rim=(0.01, 0.01, 0.02), glow=pat.eye_glow)
        eyes = LP.add_eyes(body, arm, LP.to_image(name + "_eye", ec),
                           LP.to_image(name + "_eye_glow", eg) if eg is not None else None)
        ex = {"walk_speed": round(ws, 3), "run_speed": round(rs, 3), "sprint_speed": round(ss, 3),
              "size": q["size"], "pet": "alien", "variant": i, "breed": pat.name}
        path = os.path.join(out, name + ".glb")
        LP.export(path, arm, ex)
        LP.save_blend(path[:-4] + ".blend")
    return body
