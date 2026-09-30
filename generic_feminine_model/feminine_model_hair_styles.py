"""
Hair styles for the feminine model - six in all, each in its own collection
under "Hairstyles" (tick one in the Outliner, or run the "face_variants.py"
text: set_face_variant("hair", "C")):

  Hair_A_LongWaves   the Tiefling Rogue's long, soft waves (the hair the model
                     already had: feminine_model_face_hair_pants.py)
  Hair_B_Bob         jaw-length blunt bob with a full fringe, ends turned under
  Hair_C_Ponytail    everything combed back into a high ponytail, a hair tie,
                     the tail swinging down between the shoulder blades
  Hair_D_Pixie       short cropped pixie: tapered nape and sides, a long
                     textured fringe swept across the forehead
  Hair_E_Braids      centre parting, two plaits from behind the ears laid
                     forward over the shoulders, tied at the ends
  Hair_F_Curls       big, round, shoulder-length ringlet curls

Every style is built the way the long waves were: strand curves (a Curves
object) whose points are a hidden, skinned mesh of edge chains ("HairRig_*",
read by a Geometry Nodes modifier - keep it), a darker underlayer
("HairBase_*"; not under the short pixie), a scalp cap ("HairCap_*") and any
hair ties ("HairTie_*"). All of it is skinned to
mixamorig:Head and, where the hair hangs free, to the four spring-baked hair
chains (hair_FL/FR/BL/BR_1..3), so it moves with the jump like the long hair.

Every style comes in thirteen colours, one collection each under
Hairstyles > HairColors (tick one, or set_face_variant("hair_color", "07")):

  natural   HairColor_01_Brown (the long hair's own), 02_Black, 03_Auburn,
            04_Copper, 05_HoneyBlonde
  dyed      HairColor_06_Platinum, 07_CherryRed, 08_Pink, 09_ElectricBlue,
            10_VioletOmbre (dark roots, violet ends)
  green     HairColor_11_Emerald, 12_Mint, 13_GreenOmbre (dark roots, green ends)

The colour collections hold nothing: their checkboxes drive the "Hair_Dye"
shader group (as the makeup collections drive the lipstick), which every
strand material (Hair_Strands for the long waves, Hair_Strands_<Style>) and
the underlayer and cap material (Hair_Base) read: a strand's root, middle and
end colour and the underlayer's.

How a style is made (all in the rig's bone REST space, Z up, +X the
character's left, -Y forward, ~100 units tall). The head is measured first: a
skull centre, the hairline (where the long hair's roots are) and an envelope
(the head and ears seen from the skull centre, smoothed).
  1. paths, laid by rules per style:
       draped    combed straight down the head, hanging from its widest part
                 (the bob, the curls' ringlets)
       combed    along a flow field over the head (the pixie), or forward
                 along great circles over the top (the bob's fringe)
       gathered  along great circles over the scalp to a tie (ponytail,
                 braids), then down a hanging tail, or a plait whose centre line
                 is settled like a rope over the shoulder;
     every point is kept outside the head, ears, body and shirt (the body with
     the arms lowered for the fit, as for the long hair);
  2. strands: thousands, interpolated between neighbouring guides, gathered
     into textured pieces, coiled into ringlets or laid in a plait's three
     lobes, cut to the style's lines;
  3. an underlayer (ribbons or tubes), a scalp cap, hair ties, skin weights.

Usage (edits the file in place unless another output path is given; styles
already in the file are rebuilt):
  blender -b generic_feminine_model.blend --factory-startup \\
      --python feminine_model_hair_styles.py -- generic_feminine_model.blend \\
      [styles=B,C,D,E,F] [show=A] [color=01]
(show / color: the style and the colour left ticked in the Outliner. The colours
are the HAIR_COLORS table: edit it and rerun, e.g. with styles=B, to change them.)

Runs on the file made by feminine_model_face_variants.py (+ face_rig.py).
"""

import bpy
import os
import sys
import time
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feminine_model_jump_build as B            # noqa: E402
import feminine_model_face_hair_pants as FH      # noqa: E402

log = B.log
smoothstep = FH.smoothstep
HERE = os.path.dirname(os.path.abspath(__file__))

GROUP = "Hairstyles"
STYLES = {
    "A": "LongWaves",
    "B": "Bob",
    "C": "Ponytail",
    "D": "Pixie",
    "E": "Braids",
    "F": "Curls",
    "G": "CrewCut",
    "H": "SidePart",
    "I": "Undercut",
    "J": "BeanieLong",
    "K": "BeanieShort",
}
# the long waves as feminine_model_face_hair_pants.py left them -> their names here
OLD_NAMES = {"Hair": "Hair_LongWaves", "HairBase": "HairBase_LongWaves",
             "Hair_Cap": "HairCap_LongWaves", "Hair_Strands_Rig": "HairRig_LongWaves"}

STRAND_R = 0.024          # full strand radius, rest units (the long hair's are ~0.02-0.027)
HAIR_CLEAR = 0.18         # nothing closer than this to the skin, ears or shirt
CAP_OFFSET = 0.16         # scalp cap: lifted this far off the scalp (thinning to the hairline)
BONE_SIGMA = 5.0          # falloff of a hair chain's pull with distance (as for the long hair)
MAX_INF = 3               # bones per hair vertex
PLAIT_PITCH = 3.8         # length of one full cycle of a plait (three stitches a side)

COLOR_GROUP = "HairColors"            # the colour options: a collection inside Hairstyles
DYE_GROUP = "Hair_Dye"                # the shader node group they drive
# The hair colours (linear RGB): a strand's root, middle and end colour
# and the darker underlayer / scalp cap. `at`: where the middle colour sits;
# `ombre` 0 measures that as length from the root (hair_shade, 1 = the long
# hair's median length: short cuts stay near the root colour, long lengths
# lighten, like the long hair), 1 as a fraction of each strand's own length
# (dip-dyed ends on any cut). The long waves always go by their strands' own
# length (their colour ramp did); 01 is their colour. The light
# colours are pushed warm: the scene's AgX view and blue sky light mute
# yellows towards olive and pale colours towards grey.
HAIR_COLORS = {
    "01": dict(name="Brown", kind="natural", root=(0.030, 0.014, 0.009), mid=(0.075, 0.034, 0.020),
               tip=(0.240, 0.105, 0.052), base=(0.055, 0.026, 0.016), at=0.35, ombre=0.0),
    "02": dict(name="Black", kind="natural", root=(0.008, 0.0065, 0.006), mid=(0.014, 0.011, 0.010),
               tip=(0.030, 0.024, 0.020), base=(0.008, 0.0065, 0.006), at=0.35, ombre=0.0),
    "03": dict(name="Auburn", kind="natural", root=(0.085, 0.022, 0.010), mid=(0.200, 0.050, 0.018),
               tip=(0.360, 0.110, 0.040), base=(0.080, 0.022, 0.010), at=0.20, ombre=0.0),
    "04": dict(name="Copper", kind="natural", root=(0.360, 0.080, 0.018), mid=(0.620, 0.170, 0.035),
               tip=(0.780, 0.300, 0.090), base=(0.280, 0.065, 0.016), at=0.20, ombre=0.0),
    "05": dict(name="HoneyBlonde", kind="natural", root=(0.450, 0.200, 0.050), mid=(0.850, 0.440, 0.100),
               tip=(0.950, 0.660, 0.260), base=(0.380, 0.170, 0.045), at=0.20, ombre=0.0),
    "06": dict(name="Platinum", kind="dyed", root=(0.550, 0.460, 0.330), mid=(0.920, 0.820, 0.620),
               tip=(0.950, 0.900, 0.780), base=(0.500, 0.430, 0.320), at=0.08, ombre=0.0),
    "07": dict(name="CherryRed", kind="dyed", root=(0.200, 0.006, 0.015), mid=(0.550, 0.015, 0.035),
               tip=(0.660, 0.040, 0.060), base=(0.180, 0.006, 0.014), at=0.08, ombre=0.0),
    "08": dict(name="Pink", kind="dyed", root=(0.620, 0.070, 0.150), mid=(1.000, 0.170, 0.330),
               tip=(1.000, 0.320, 0.450), base=(0.520, 0.070, 0.140), at=0.08, ombre=0.0),
    "09": dict(name="ElectricBlue", kind="dyed", root=(0.005, 0.025, 0.150), mid=(0.020, 0.110, 0.520),
               tip=(0.060, 0.280, 0.780), base=(0.008, 0.030, 0.140), at=0.08, ombre=0.0),
    "10": dict(name="VioletOmbre", kind="dyed", root=(0.020, 0.011, 0.010), mid=(0.060, 0.022, 0.050),
               tip=(0.420, 0.100, 0.660), base=(0.030, 0.015, 0.018), at=0.40, ombre=1.0),
    "11": dict(name="Emerald", kind="dyed", root=(0.004, 0.070, 0.025), mid=(0.015, 0.300, 0.090),
               tip=(0.050, 0.480, 0.160), base=(0.004, 0.060, 0.022), at=0.08, ombre=0.0),
    "12": dict(name="Mint", kind="dyed", root=(0.160, 0.480, 0.200), mid=(0.450, 0.920, 0.480),
               tip=(0.620, 0.960, 0.620), base=(0.120, 0.340, 0.150), at=0.08, ombre=0.0),
    "13": dict(name="GreenOmbre", kind="dyed", root=(0.020, 0.011, 0.010), mid=(0.030, 0.045, 0.020),
               tip=(0.160, 0.700, 0.080), base=(0.030, 0.015, 0.018), at=0.40, ombre=1.0),
    "14": dict(name="RoyalBlue", kind="dyed", root=(0.010, 0.016, 0.150), mid=(0.030, 0.058, 0.450),
               tip=(0.070, 0.120, 0.640), base=(0.012, 0.018, 0.140), at=0.08, ombre=0.0),
}


# ================================================================ small helpers
def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def tangential(v, n):
    """v with its component along the unit normal(s) n removed."""
    return v - n * np.sum(v * n, axis=-1, keepdims=True)


def arc(P):
    """Arc length from the root of every point of strands P (n, k, 3)."""
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    return np.concatenate([np.zeros((len(P), 1)), np.cumsum(seg, axis=1)], axis=1)


def resample(P, k, u0=None, u1=None):
    """Strands P (n, m, 3) resampled to k points evenly by arc length, from
    fraction u0 to u1 of their length (per strand, default the whole)."""
    n, m, _ = P.shape
    s = arc(P)
    L = s[:, -1]
    u0 = np.zeros(n) if u0 is None else np.broadcast_to(u0, (n,))
    u1 = np.ones(n) if u1 is None else np.broadcast_to(u1, (n,))
    t = (u0[:, None] + (u1 - u0)[:, None] * np.linspace(0.0, 1.0, k)[None]) * L[:, None]
    big = float(L.max()) * 2.0 + 10.0
    off = np.arange(n)[:, None] * big
    idx = np.searchsorted((s + off).ravel(), (t + off).ravel(), side="right") - 1
    loc = np.clip(idx.reshape(n, k) - np.arange(n)[:, None] * m, 0, m - 2)
    rows = np.arange(n)[:, None]
    s0, s1 = s[rows, loc], s[rows, loc + 1]
    a = np.clip((t - s0) / np.maximum(s1 - s0, 1e-12), 0.0, 1.0)[..., None]
    return P[rows, loc] * (1.0 - a) + P[rows, loc + 1] * a


def cut_at(P, stop, k):
    """Truncate each strand at its first point where `stop` (n, m bool) is
    true (the crossing interpolated half way) and resample to k points."""
    n, m, _ = P.shape
    st = stop.copy()
    st[:, 0] = False
    first = np.where(st.any(1), st.argmax(1), m - 1)
    s = arc(P)
    L = s[:, -1]
    rows = np.arange(n)
    at = np.where(st.any(1), 0.5 * (s[rows, np.maximum(first - 1, 0)] + s[rows, first]), L)
    return resample(P, k, None, np.clip(at / np.maximum(L, 1e-9), 0.05, 1.0))


def smooth_rows(P, iters=2):
    """Average each point with its neighbours along the strand (ends held)."""
    P = P.copy()
    for _ in range(iters):
        Q = P.copy()
        Q[:, 1:-1] = 0.25 * P[:, :-2] + 0.5 * P[:, 1:-1] + 0.25 * P[:, 2:]
        P = Q
    return P


def fps(P, k, rs):
    """Farthest point sampling: k well spread points of P (indices)."""
    k = min(k, len(P))
    out = [int(rs.integers(len(P)))]
    d = np.linalg.norm(P - P[out[0]], axis=1)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        out.append(j)
        d = np.minimum(d, np.linalg.norm(P - P[j], axis=1))
    return np.array(out)


def knn(Q, P, k):
    """Indices and distances of the k nearest P for every Q (brute force, chunked)."""
    k = min(k, len(P))
    I = np.empty((len(Q), k), np.int64)
    D = np.empty((len(Q), k))
    for i0 in range(0, len(Q), 4000):
        d = np.linalg.norm(Q[i0:i0 + 4000, None, :] - P[None], axis=2)
        j = np.argpartition(d, k - 1, axis=1)[:, :k]
        dj = np.take_along_axis(d, j, 1)
        o = np.argsort(dj, 1)
        I[i0:i0 + 4000] = np.take_along_axis(j, o, 1)
        D[i0:i0 + 4000] = np.take_along_axis(dj, o, 1)
    return I, D


def frames_along(P, up):
    """Per point tangent T, and two normals: N (towards `up`, (n, k, 3) or
    (n, 1, 3), kept perpendicular to T) and S = T x N."""
    T = np.gradient(P, axis=1)
    T = unit(T)
    N = unit(tangential(np.broadcast_to(up, P.shape), T))
    S = np.cross(T, N)
    return T, N, S


def rotate(v, axis, ang):
    """Rodrigues: rotate vectors v about unit axes by angles (broadcast)."""
    axis = unit(axis)
    c, s = np.cos(ang)[..., None], np.sin(ang)[..., None]
    return v * c + np.cross(axis, v) * s + axis * np.sum(axis * v, -1, keepdims=True) * (1 - c)


# ============================================================== the head model
class Head:
    """What the hair grows on and has to stay out of, in the rig's rest space.

    arrays: coll_P/coll_T  collision surface: the body with the arms lowered
                           for the fit (as for the long hair), the ears, the shirt
            body_P/body_T  the body at rest (roots are sampled on its scalp)
            roots          the long hair's roots: they give the hairline
            eyes           the two eye centres (the face's mid-line)
            bone_*         the hair chain bones
    """

    def __init__(self, arrays):
        self.a = arrays
        self.coll_P, self.coll_T = arrays["coll_P"], arrays["coll_T"]
        self.bvh = FH._bvh(self.coll_P, self.coll_T)
        self.body_P, self.body_T = arrays["body_P"], arrays["body_T"]
        eyes = arrays["eyes"]
        self.x0 = float(eyes[:, 0].mean())
        ez = float(eyes[:, 2].mean())
        # skull centre: mid-line, half way between forehead and the back of the
        # head a little above the eyes, at about the height of the ear tops
        self.body_bvh = body_bvh = FH._bvh(self.body_P, self.body_T)
        inside = np.array([self.x0, float(eyes[:, 1].mean()) + 4.0, ez + 2.0])
        self.front_y = inside[1] - FH._ray_len(body_bvh, inside, (0, -1, 0), 40.0)
        back_y = inside[1] + FH._ray_len(body_bvh, inside, (0, 1, 0), 40.0)
        self.C = np.array([self.x0, 0.5 * (self.front_y + back_y), ez + 1.0])
        self.eye_z = ez
        # the hairline: the long hair's roots, lowest elevation per azimuth
        az, el, _r = self.polar(arrays["roots"])
        bins = np.linspace(-180.0, 180.0, 73)
        ctr = 0.5 * (bins[:-1] + bins[1:])
        hl = np.array([np.percentile(el[(az >= a0) & (az < a1)], 1.5)
                       if ((az >= a0) & (az < a1)).sum() > 20 else np.nan
                       for a0, a1 in zip(bins[:-1], bins[1:])])
        ok = ~np.isnan(hl)
        hl = np.interp(ctr, ctr[ok], hl[ok], period=360.0)
        for _ in range(3):                                                # a smooth line
            hl = (np.roll(hl, 1) + 2.0 * hl + np.roll(hl, -1)) / 4.0
        self.hl_az, self.hl_el = ctr, hl
        # the ears (for combing round them)
        self.ears = arrays["ears"]             # (2, 3) centres, left then right
        # an envelope over the head and ears: distance from the centre along a
        # direction, on a 2-degree grid (for hair drawn over the scalp)
        self.g_az = np.linspace(-180.0, 180.0, 181)
        self.g_el = np.linspace(-80.0, 88.0, 85)
        AZ, EL = np.meshgrid(self.g_az, self.g_el)
        D = self.direction(AZ.ravel(), EL.ravel())
        R = np.array([FH._ray_len(self.bvh, self.C, d, 30.0) for d in D]).reshape(AZ.shape)
        R = FH._fill_periodic(R)
        # a smooth envelope: the largest radius nearby, then blurred
        Rm = R.copy()
        Rp = np.concatenate([R[:1], R, R[-1:]])                # no wrap over the poles
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                Rm = np.maximum(Rm, np.roll(Rp, di, 1)[1 + dj:len(Rp) - 1 + dj])
        for _ in range(3):
            Rm = (np.roll(Rm, 1, 1) + np.roll(Rm, -1, 1) + 2 * Rm) / 4.0
            Rm[1:-1] = (Rm[:-2] + Rm[2:] + 2 * Rm[1:-1]) / 4.0
        self.R_env = Rm
        # scalp triangles of the rest body (for sampling roots)
        cen = self.body_P[self.body_T].mean(1)
        az_t, el_t, r_t = self.polar(cen)
        self.scalp_T = self.body_T[(el_t > self.hairline(az_t) - 6.0) & (r_t < 9.0)
                                   & (cen[:, 2] > self.C[2] - 9.0)]

    # ---- spherical coordinates about the skull centre (degrees)
    def polar(self, P):
        v = np.asarray(P, np.float64) - self.C
        r = np.linalg.norm(v, axis=-1)
        v = v / np.maximum(r[..., None], 1e-12)
        return (np.degrees(np.arctan2(v[..., 0], -v[..., 1])),
                np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1))), r)

    @staticmethod
    def direction(az, el):
        a, e = np.radians(az), np.radians(el)
        return np.stack([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)], -1)

    def hairline(self, az):
        return np.interp(az, self.hl_az, self.hl_el, period=360.0)

    def envelope(self, az, el):
        """Envelope radius at (az, el), bilinear on the grid."""
        fi = (np.asarray(az) + 180.0) / 2.0
        fj = (np.clip(el, -80.0, 88.0) + 80.0) / 2.0
        return FH._bilinear(self.R_env, fj, fi)

    # ---- roots
    def sample_scalp(self, n, rs, margin=0.0, keep=None, soft=5.0):
        """n random roots on the scalp, above the hairline by `margin` degrees
        (thinning out over the `soft` degrees above it, for a soft hairline),
        with their surface normals. keep(az, el, P) -> bool can narrow it."""
        P, T = self.body_P, self.scalp_T
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        cr = np.cross(b - a, c - a)
        area = 0.5 * np.linalg.norm(cr, axis=1)
        nrm = unit(cr)
        # outward: away from the skull centre
        nrm *= np.sign(np.sum(nrm * (a - self.C), 1))[:, None]
        out_P, out_N = [], []
        need = n
        while need > 0:
            m = need * 3 + 100
            ti = rs.choice(len(T), m, p=area / area.sum())
            u, v = rs.random(m), rs.random(m)
            flip = u + v > 1.0
            u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
            Q = a[ti] + (b[ti] - a[ti]) * u[:, None] + (c[ti] - a[ti]) * v[:, None]
            az, el, _r = self.polar(Q)
            ok = rs.random(m) < smoothstep(margin, margin + max(soft, 1e-3), el - self.hairline(az)) ** 0.7
            if keep is not None:
                ok &= keep(az, el, Q)
            Q, N = Q[ok][:need], nrm[ti][ok][:need]
            out_P.append(Q)
            out_N.append(N)
            need -= len(Q)
        return np.concatenate(out_P), np.concatenate(out_N)

    def scalp_cap(self, margin=0.5, offset=CAP_OFFSET, fade=6.0, d_az=3.0, rows=26, part=0.0):
        """A shell over the scalp that covers the skin between the roots: a grid
        from the hairline (+margin degrees) to the crown, on the body, lifted by
        `offset`, thinning to lie on the skin over `fade` degrees at the edge.
        part > 0 leaves a centre parting that wide (each side of the mid-line)."""
        az = np.arange(-180.0, 180.0, d_az)
        hl = self.hairline(az) + margin
        k = np.linspace(0.0, 1.0, rows)[:, None]
        EL = hl[None] + (86.0 - hl[None]) * (1.0 - (1.0 - k) ** 1.4)
        AZ = np.repeat(az[None], rows, 0)
        D = self.direction(AZ.ravel(), EL.ravel())
        V, Nn = [], []
        for d in D:
            hit = self.body_bvh.ray_cast(Vector(self.C), Vector(d), 30.0)
            if hit[0] is None:
                V.append(self.C + d * 6.0)
                Nn.append(d)
            else:
                V.append(np.array(hit[0]))
                nn = np.array(hit[1])
                Nn.append(nn if nn @ d > 0 else -nn)
        V, Nn = np.array(V), np.array(Nn)
        Nn = unit(Nn * 0.5 + D * 0.5)
        lift = offset * (0.12 + 0.88 * smoothstep(0.0, fade, EL.ravel() - hl[None].repeat(rows, 0).ravel()))
        V = V + Nn * lift[:, None]
        na = len(az)
        F = []
        for j in range(rows - 1):
            for i in range(na):
                a, b = j * na + i, j * na + (i + 1) % na
                F.append((a, b, b + na, a + na))
        top = len(V)
        hit = self.body_bvh.ray_cast(Vector(self.C), Vector((0.0, 0.0, 1.0)), 30.0)
        pole = (np.array(hit[0]) if hit[0] is not None else self.C + [0, 0, 6.0]) + np.array([0, 0, offset])
        V = np.concatenate([V, pole[None]])
        for i in range(na):
            F.append(((rows - 1) * na + i, (rows - 1) * na + (i + 1) % na, top))
        if part > 0.0:
            # a centre parting: no shell over a strip along the mid-line
            dx = np.abs(V[:, 0] - self.x0)
            F = [f for f in F if np.mean(dx[list(f)]) > part]
        return V, F

    # ---- collisions
    def nearest(self, P, far=4.0):
        """Signed distance (normal side positive), nearest point and normal."""
        n = len(P)
        sd = np.full(n, np.inf)
        loc = P.copy()
        nrm = np.zeros((n, 3))
        fn = self.bvh.find_nearest
        for i in range(n):
            l_, n_, _f, _d = fn(Vector(P[i]), far)
            if l_ is None:
                continue
            loc[i] = l_
            nrm[i] = n_
        hit = np.any(nrm != 0.0, axis=1)
        sd[hit] = np.sum((P[hit] - loc[hit]) * nrm[hit], 1)
        return sd, loc, nrm

    def push_out(self, P, clear):
        """Every point at least `clear` off the surface (along its normal)."""
        shp = P.shape
        Pf = P.reshape(-1, 3)
        cl = np.broadcast_to(np.asarray(clear, np.float64), shp[:-1]).ravel()
        sd, loc, nrm = self.nearest(Pf, far=max(1.5, float(cl.max()) * 2.0))
        bad = sd < cl
        out = Pf.copy()
        out[bad] = loc[bad] + nrm[bad] * cl[bad][:, None]
        return out.reshape(shp), int(bad.sum())

    def settle(self, S, clear, hold=2, rounds=6, label=""):
        """Push strands S (n, k, 3) clear of the surface; the push is smoothed
        along each strand (so nothing kinks) and the first `hold` points (in
        the scalp) stay put."""
        clear = np.broadcast_to(np.asarray(clear, np.float64), S.shape[:2])
        first = None
        for r in range(rounds + 1):
            Q, bad = self.push_out(S, clear)
            D = Q - S
            D[:, :hold] = 0.0
            if first is None:
                first = bad
            if bad == 0:
                break
            if r < rounds:
                Ds = D.copy()
                for _ in range(3):
                    Ds[:, 1:-1] = 0.25 * Ds[:, :-2] + 0.5 * Ds[:, 1:-1] + 0.25 * Ds[:, 2:]
                S = S + np.where(np.linalg.norm(Ds, axis=2, keepdims=True) > np.linalg.norm(D, axis=2, keepdims=True),
                                 Ds, D) * 1.1
            else:
                S = S + D
        log(f"hair{label}: {first} points pushed clear, {bad} after {r} smoothed rounds "
            f"(last push {np.linalg.norm(D, axis=-1).max():.2f})")
        return S

    def face_half(self, z):
        """Half-width of the face column the hair is kept out of (below the fringe)."""
        return np.interp(z, [self.eye_z - 7.0, self.eye_z - 4.0, self.eye_z - 1.0, self.eye_z + 3.5],
                         [3.0, 3.8, 4.5, 4.6])

    def clear_face(self, S, fade_top=None, margin=0.0):
        """Keep strands S (n, k, 3) out of the column in front of the face (eyes,
        nose, mouth): points there slide sideways out of it; the slide is
        smoothed along the strand so it bends instead of stepping."""
        fade_top = self.eye_z + 2.2 if fade_top is None else fade_top
        x = S[..., 0] - self.x0
        hw = self.face_half(S[..., 2]) + margin
        inside = (np.abs(x) < hw) & (S[..., 1] < self.front_y + 4.2) & (S[..., 2] < fade_top)
        D = np.where(inside, np.sign(x + 1e-9) * hw - x, 0.0)
        for _ in range(6):
            Ds = D.copy()
            Ds[:, 1:-1] = 0.25 * D[:, :-2] + 0.5 * D[:, 1:-1] + 0.25 * D[:, 2:]
            D = np.where(np.abs(Ds) > np.abs(D), Ds, D)
        out = S.copy()
        out[..., 0] += D
        return out

    def envelope_paths(self, d0, d1, h, m):
        """Paths over the envelope along great circles from directions d0 to d1
        (unit vectors from the skull centre, per guide), at heights h (n, m)."""
        u = np.linspace(0.0, 1.0, m)[None, :, None]
        om = np.arccos(np.clip(np.sum(d0 * d1, -1), -1.0, 1.0))[:, None, None]
        so = np.maximum(np.sin(om), 1e-6)
        D = np.where(om > 1e-4, (np.sin((1 - u) * om) * d0[:, None] + np.sin(u * om) * d1[:, None]) / so,
                     d0[:, None] * (1 - u) + d1[:, None] * u)
        D = unit(D)
        az, el, _r = self.polar(self.C + D)
        return self.C + D * (self.envelope(az, el) + h)[..., None]

    def drape(self, R, h, m, az_drift=None, n_el=200, root_blend=1.5):
        """Hair combed straight down the head from roots R: it follows the
        envelope (at heights h per guide) down its meridian and, below the
        widest part of the head, hangs straight down (the path never comes
        back in towards the head). az_drift (n, n_el) degrees, optional, lets
        it sweep sideways on the way. Returns (n, n_el, 3), not yet cut."""
        az0, el0, _r = self.polar(R)
        n = len(R)
        u = np.linspace(0.0, 1.0, n_el)[None]
        el = el0[:, None] + (-89.0 - el0[:, None]) * u
        az = np.repeat(az0[:, None], n_el, 1) + (0.0 if az_drift is None else az_drift)
        r = self.envelope(az, el) + np.broadcast_to(h, (n,))[:, None]
        er = np.radians(el)
        rho = np.maximum.accumulate(r * np.cos(er), axis=1)
        z = np.minimum.accumulate(self.C[2] + r * np.sin(er), axis=1)
        a = np.radians(az)
        P = np.stack([self.C[0] + rho * np.sin(a), self.C[1] - rho * np.cos(a), z], -1)
        # start at the root itself (the envelope may sit off the real scalp)
        s = arc(P)
        P += (R - P[:, 0])[:, None, :] * (1.0 - smoothstep(0.0, root_blend, s))[..., None]
        return P

    def meridian_down(self, D):
        """Unit tangent pointing straight down the head at directions D."""
        return unit(tangential(np.array([0.0, 0.0, -1.0]), D) + 1e-9)

    def comb(self, R, flow, L, h, m):
        """Hair combed along a flow field over the envelope: from roots R, each
        step follows flow(D) (a tangent per direction D from the skull centre),
        for lengths L, at heights h(t) (t = 0..1 along the strand, per strand:
        (n, m)). Returns (n, m, 3)."""
        n = len(R)
        D = unit(R - self.C)
        ds = np.broadcast_to(L, (n,)) / (m - 1)
        out = [D]
        for i in range(m - 1):
            az, el, _ = self.polar(self.C + D)
            r = self.envelope(az, el)
            D = unit(D + flow(D) * (ds / np.maximum(r, 1.0))[:, None])
            out.append(D)
        D = np.stack(out, 1)
        az, el, _ = self.polar(self.C + D)
        P = self.C + D * (self.envelope(az, el) + h)[..., None]
        s = arc(P)
        P += (R - P[:, 0])[:, None, :] * (1.0 - smoothstep(0.0, 0.8, s))[..., None]
        return P

    def el_at_height(self, az, z, h=0.0):
        """Elevation at which the envelope (+h) reaches height z."""
        el = np.degrees(np.arcsin(np.clip((z - self.C[2]) / 6.0, -1, 1)))
        for _ in range(4):
            r = self.envelope(az, el) + h
            el = np.degrees(np.arcsin(np.clip((z - self.C[2]) / r, -1, 1)))
        return el


# ============================================================ strands from guides
def interpolate(G, g_roots, g_label, c_roots, c_label, k=4, keep_offset=0.35):
    """Child strands from guides G (n, m, 3): each child follows the
    inverse-distance blend of the k nearest guides with its own label (never
    across a parting or a section), plus its root's offset from that blend,
    fading out along the strand to `keep_offset` of it."""
    m = G.shape[1]
    C = np.empty((len(c_roots), m, 3))
    for lab in np.unique(c_label):
        gi = np.nonzero(g_label == lab)[0]
        ci = np.nonzero(c_label == lab)[0]
        if not len(ci):
            continue
        I, D = knn(c_roots[ci], g_roots[gi], k)
        w = 1.0 / np.maximum(D, 0.05) ** 2
        w /= w.sum(1, keepdims=True)
        path = np.einsum('ck,ckmj->cmj', w, G[gi][I])
        off = c_roots[ci] - path[:, 0]
        fade = keep_offset + (1.0 - keep_offset) * (1.0 - smoothstep(0.0, 0.5, np.linspace(0, 1, m)))
        C[ci] = path + off[:, None, :] * fade[None, :, None]
    return C


def clump(S, centre, amount):
    """Pull strands S towards `centre` paths (same shape) by amount (m,) or (n, m)."""
    a = np.asarray(amount)
    a = a[None, :, None] if a.ndim == 1 else a[..., None]
    return S + (centre - S) * a


def wobble(S, rs, amp, waves=(1.0, 3.0), up=None):
    """Small, slow, per-strand wiggle across the strand (grows from the root)."""
    n, m, _ = S.shape
    t = np.linspace(0.0, 1.0, m)[None, :]
    T, N, Sd = frames_along(S, np.array([0.0, 0.0, 1.0]) if up is None else up)
    f1 = rs.uniform(*waves, (n, 1))
    f2 = rs.uniform(*waves, (n, 1))
    a1 = amp * rs.uniform(0.3, 1.0, (n, 1)) * np.sin(2 * np.pi * f1 * t + rs.uniform(0, 6.3, (n, 1)))
    a2 = amp * rs.uniform(0.3, 1.0, (n, 1)) * np.sin(2 * np.pi * f2 * t + rs.uniform(0, 6.3, (n, 1)))
    ramp = smoothstep(0.0, 0.3, t)
    return S + (Sd * (a1 * ramp)[..., None] + N * (a2 * ramp)[..., None])


def taper(m, profile=((0.0, 0.3), (0.05, 0.8), (0.14, 1.0), (0.6, 0.85), (1.0, 0.3))):
    x, y = zip(*profile)
    return np.interp(np.linspace(0, 1, m), x, y)


# ================================================================ a style's parts
class Hair:
    """What a style generator hands back (all rest space).

    groups   list of (strands (n, k, 3), radius (n, k), free (n, k)): `free` is
             0 where the hair goes with the head, 1 where the hair chains carry it
    ribbons  list of (verts, faces, free per vertex) for the underlayer
    extras   list of dict(name, verts, faces, material, free): hair ties etc.
    """

    def __init__(self, name):
        self.name = name
        self.groups = []
        self.ribbons = []
        self.extras = []
        self.cap = {}                 # arguments for Head.scalp_cap
        self.smooth_curves = False    # Catmull-Rom strands (few points, tight curves)

    def add(self, S, radius, free):
        n, k, _ = S.shape
        self.groups.append((S, np.broadcast_to(radius, (n, k)).copy(), np.broadcast_to(free, (n, k)).copy()))

    @property
    def n_strands(self):
        return sum(len(g[0]) for g in self.groups)

    @property
    def n_points(self):
        return sum(g[0].shape[0] * g[0].shape[1] for g in self.groups)


def ribbons_from(G, head, width, sink=0.45, free=None):
    """Flat three-wide strips along guides G (n, m, 3), lowered towards the
    head by `sink` of their height, lying across the flow (in the surface's
    tangent plane). Returns (verts, faces, free per vertex)."""
    n, m, _ = G.shape
    sd, loc, nrm = head.nearest(G.reshape(-1, 3), far=30.0)
    sd = np.where(np.isfinite(sd), sd, 0.0).reshape(n, m)
    nrm = nrm.reshape(n, m, 3)
    nrm[np.linalg.norm(nrm, axis=2) < 0.5] = (0.0, 0.0, 1.0)
    # smooth the normals along the strand (they come off faceted surfaces)
    for _ in range(4):
        nrm[:, 1:-1] = unit(nrm[:, :-2] + 2 * nrm[:, 1:-1] + nrm[:, 2:])
    Gs = G - nrm * np.minimum(np.maximum(sd - HAIR_CLEAR * 0.6, 0.0) * sink, 0.3)[..., None]
    T = unit(np.gradient(Gs, axis=1))
    X = unit(np.cross(T, nrm))
    t = np.linspace(0.0, 1.0, m)
    w = np.broadcast_to(width, (n,))[:, None] * np.interp(t, [0, 0.08, 0.2, 0.75, 1.0], [0.15, 0.6, 1.0, 0.8, 0.2])[None]
    arch = (w * 0.18)[..., None] * nrm
    V = np.stack([Gs - X * w[..., None], Gs + arch, Gs + X * w[..., None]], 2)       # n, m, 3, 3
    base = (np.arange(n) * m * 3)[:, None] + np.arange(m - 1)[None] * 3
    f = []
    for a0 in (0, 1):
        f.append(np.stack([base + a0, base + a0 + 1, base + a0 + 4, base + a0 + 3], -1))
    F = np.concatenate([x.reshape(-1, 4) for x in f])
    fr = np.zeros((n, m)) if free is None else np.broadcast_to(free, (n, m))
    return V.reshape(-1, 3), F, np.repeat(fr[..., None], 3, 2).ravel()


def tube(path, radius, ring=8, cap=True):
    """A closed tube along a path (m, 3) with radius per point (m,)."""
    m = len(path)
    T = unit(np.gradient(path, axis=0))
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0][2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N = np.empty_like(path)
    N[0] = unit(tangential(ref, T[0]))
    for i in range(1, m):                       # parallel transport
        nn = tangential(N[i - 1], T[i])
        N[i] = unit(nn) if np.linalg.norm(nn) > 1e-6 else N[i - 1]
    Sd = np.cross(T, N)
    ang = np.linspace(0, 2 * np.pi, ring, endpoint=False)
    r = np.broadcast_to(radius, (m,))
    V = path[:, None] + r[:, None, None] * (np.cos(ang)[None, :, None] * N[:, None] + np.sin(ang)[None, :, None] * Sd[:, None])
    V = V.reshape(-1, 3)
    F = []
    for i in range(m - 1):
        for j in range(ring):
            a, b = i * ring + j, i * ring + (j + 1) % ring
            F.append((a, b, b + ring, a + ring))
    if cap:
        V = np.concatenate([V, path[:1], path[-1:]])
        c0, c1 = len(V) - 2, len(V) - 1
        for j in range(ring):
            F.append((c0, (j + 1) % ring, j))
            F.append((c1, (m - 1) * ring + j, (m - 1) * ring + (j + 1) % ring))
    return V, F


def torus(centre, axis, R, r, n_major=20, n_minor=8):
    """A ring (hair tie) round `axis` through `centre`."""
    axis = unit(axis)
    u = unit(np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0]))
    v = np.cross(axis, u)
    V, F = [], []
    for i in range(n_major):
        a = 2 * np.pi * i / n_major
        c = centre + R * (np.cos(a) * u + np.sin(a) * v)
        rad = np.cos(a) * u + np.sin(a) * v
        for j in range(n_minor):
            b = 2 * np.pi * j / n_minor
            V.append(c + r * (np.cos(b) * rad + np.sin(b) * axis))
    for i in range(n_major):
        for j in range(n_minor):
            a = i * n_minor + j
            b = i * n_minor + (j + 1) % n_minor
            c = ((i + 1) % n_major) * n_minor + (j + 1) % n_minor
            d = ((i + 1) % n_major) * n_minor + j
            F.append((a, b, c, d))
    return np.array(V), F


# ============================================================= shared: gathers
def ring_frame(axis):
    """Two unit vectors across `axis`: u towards the rest-space up, v = axis x u."""
    axis = unit(axis)
    up = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    u = unit(tangential(up, axis))
    return u, np.cross(axis, u)


def gather_paths(head, R, d_gather, centre, axis, r_ring, h, m):
    """Hair drawn tight over the scalp from roots R to a tie at `centre`
    (around `axis`, radius r_ring): along great circles over the envelope at
    heights h, then into the ring, each strand at the ring angle it
    arrives from (so none cross). Returns paths (n, m, 3) and ring angles."""
    d0 = unit(R - head.C)
    u, v = ring_frame(axis)
    w = tangential(d0 - d_gather, axis)
    theta = np.arctan2(w @ v, w @ u)
    ring = centre + r_ring * (np.cos(theta)[:, None] * u + np.sin(theta)[:, None] * v)
    # over the scalp to just short of the gather point (the ring's side)
    ang = np.arccos(np.clip(d0 @ d_gather, -1, 1))
    stop_ang = np.minimum(np.radians(9.0), ang * 0.5)
    k = np.cross(d0, d_gather)
    k = unit(np.where(np.linalg.norm(k, axis=1, keepdims=True) < 1e-6, [0, 0, 1.0], k))
    d1 = rotate(d0, k, ang - stop_ang)
    n1 = m - 4
    hh = np.broadcast_to(h, (len(R),))
    uu = np.linspace(0.0, 1.0, n1)[None]
    H = 0.03 + (hh[:, None] - 0.03) * smoothstep(0.0, 0.25, uu)
    P = head.envelope_paths(d0, d1, H, n1)
    P += (R - P[:, 0])[:, None, :] * (1.0 - smoothstep(0.0, 0.2, uu))[..., None]
    # then up into the tie
    last = P[:, -1]
    tail = [last + (ring - last) * f for f in (0.35, 0.65, 0.88, 1.0)]
    Q = np.concatenate([P, np.stack(tail, 1)], 1)
    Q = smooth_rows(Q, 2)
    Q[:, -1] = ring
    return Q, theta


def back_profile(head, x, z):
    """The back surface (largest y) of head, neck, body and shirt at x, for heights z."""
    far = head.C[1] + 40.0
    out = []
    for zz in np.asarray(z, np.float64).ravel():
        hit = head.bvh.ray_cast(Vector((x, far, zz)), Vector((0.0, -1.0, 0.0)), 80.0)
        out.append(hit[0][1] if hit[0] is not None else np.nan)
    out = np.array(out)
    ok = ~np.isnan(out)
    return np.interp(np.asarray(z, np.float64).ravel(), np.asarray(z).ravel()[ok], out[ok])


def hanging_line(head, start, d_start, length, radius_fn, x_side=0.0, lean=0.08, r_arc=1.6, n=240):
    """Centre line of a tail of hair leaving `start` along d_start: it arcs
    over to hang straight down, resting against the back of the head and the
    body (radius_fn(s) off it) and leaning in a little (`lean` per unit of
    drop) where nothing holds it out."""
    down = np.array([0.0, 0.0, -1.0])
    d0 = unit(d_start)
    phi = np.arccos(np.clip(d0 @ down, -1, 1))
    k = np.cross(d0, down)
    k = unit(k) if np.linalg.norm(k) > 1e-6 else np.array([1.0, 0.0, 0.0])
    na = 30
    angs = np.linspace(0, phi, na)
    # the arc: the direction turns from d0 to straight down over r_arc * phi
    dirs = rotate(np.repeat(d0[None], na, 0), np.repeat(k[None], na, 0), angs)
    ds = r_arc * phi / (na - 1)
    arc_pts = start + np.concatenate([[np.zeros(3)], np.cumsum(dirs[:-1] * ds, 0)])
    s0 = r_arc * phi
    z0 = arc_pts[-1, 2]
    y = arc_pts[-1, 1]
    x = arc_pts[-1, 0]
    drop = max(length - s0, 1.0)
    zs = np.linspace(z0, z0 - drop * 1.05, n)
    yb = back_profile(head, x, zs)
    ys = []
    for zz, ybk in zip(zs, yb):
        s_here = s0 + (z0 - zz)
        y = max(ybk + radius_fn(np.array(s_here)) + 0.25, y - lean * (zs[0] - zs[1]))
        ys.append(y)
    hang = np.stack([np.full(n, x) + x_side * smoothstep(z0, z0 - drop, zs), np.array(ys), zs], 1)
    P = np.concatenate([arc_pts, hang[1:]])
    P = smooth_rows(P[None], 6)[0]
    return resample(P[None], 200, None, np.array([min(1.0, length / arc(P[None])[0, -1])]))[0]


def tail_strands(Ctr, theta, r_ring, radius_fn, m, rs, twist=0.6, wave=(0.35, 6.0), clumps=36):
    """A tail of hair (the ponytail) along the centre line Ctr from a tie:
    strands spread from the ring over the cross section
    (radius_fn(s) at arc length s), clumped in soft waves.
    theta: each strand's angle on the ring. Returns strands (n, m, 3), the
    centre line resampled to m and each strand's length fraction."""
    n = len(theta)
    Ctr = resample(Ctr[None], m)[0]
    s = arc(Ctr[None])[0]
    T = unit(np.gradient(Ctr, axis=0))
    # frames transported along the centre line, starting from the ring's
    u0, v0 = ring_frame(T[0])
    U = np.empty_like(Ctr)
    U[0] = u0
    for i in range(1, m):
        nn = tangential(U[i - 1], T[i])
        U[i] = unit(nn)
    V = np.cross(T, U)
    # each strand: a place in the cross section, from the ring outwards
    rho = np.sqrt(rs.random(n)) * 0.92 + 0.08
    spread = smoothstep(0.0, 2.2, s)[None]                     # (1, m)
    Rsec = radius_fn(s)[None]
    rr = r_ring * (1 - spread) + (Rsec * rho[:, None]) * spread
    tw = theta[:, None] + twist * s[None] / max(s[-1], 1e-6)
    off = rr[..., None] * (np.cos(tw)[..., None] * U[None] + np.sin(tw)[..., None] * V[None])
    S = Ctr[None] + off
    # clumps in soft waves
    cid = rs.integers(0, clumps, n)
    ph = rs.uniform(0, 2 * np.pi, clumps)
    wl = wave[1] * rs.uniform(0.8, 1.25, clumps)
    amp = wave[0] * rs.uniform(0.6, 1.3, clumps)
    ramp = smoothstep(2.0, 7.0, s)[None]
    wv = (amp[cid][:, None] * np.sin(2 * np.pi * s[None] / wl[cid][:, None] + ph[cid][:, None]) * ramp)
    cang = rs.uniform(0, 2 * np.pi, clumps)[cid]
    wdir = np.cos(cang)[:, None, None] * U[None] + np.sin(cang)[:, None, None] * V[None]
    S = S + wdir * wv[..., None]
    frac = rs.uniform(0.72, 1.0, n)
    return S, Ctr, frac


# ===================================================================== B. bob
def style_bob(head, rs):
    """Jaw-length blunt bob with a full fringe.

    The fringe: a section at the front of the head combed forward over the
    envelope and cut straight across just above the brows (curving up a
    little towards the temples). The rest flows away from a whorl on the crown
    and falls under gravity from the widest part of the head, cut blunt a
    little above the jaw line (a touch longer at the front), ends turned under."""
    H = Hair("Bob")
    C = head.C
    z_cut_back, z_cut_front = head.eye_z - 4.0, head.eye_z - 4.9
    z_fringe = head.eye_z + 2.6
    M = 26

    cap_c = head.direction(0.0, 58.0)
    cap_r = np.cos(np.radians(44.0))

    def fringe_zone(P):
        # the fringe section: a cap over the front of the head, from the
        # front hairline back over the top (narrowing to the temples)
        return unit(P - C) @ cap_c > cap_r

    y_lo, y_hi = C[1] - 5.0, C[1] + 1.5

    def fringe_paths(P, jitter=0.0):
        # combed forward over the top and down over the forehead to the cut
        # line; hair from further back lies on top
        rank = np.clip((P[:, 1] - y_lo) / (y_hi - y_lo) + jitter, 0.0, 1.0)
        x1 = np.clip((P[:, 0] - head.x0) * 1.35, -4.7, 4.7)
        az1 = np.degrees(np.arcsin(x1 / 5.4))
        h_top = 0.22 + 0.55 * rank
        el1 = head.el_at_height(az1, z_fringe + 0.04 * x1 ** 2, h_top * 0.7)
        u = np.linspace(0.0, 1.0, M)[None]
        h = 0.04 + (h_top[:, None] - 0.04) * smoothstep(0.0, 0.3, u) * (1.0 - 0.3 * smoothstep(0.8, 1.0, u))
        return head.envelope_paths(unit(P - C), head.direction(az1, el1), h, M)

    # ---- guides: the fringe, then the rest
    cand, _ = head.sample_scalp(9000, rs, margin=0.5)
    R = cand[fps(cand, 440, rs)]
    is_fr = fringe_zone(R)
    Gf = fringe_paths(R[is_fr])
    Rr = R[~is_fr]
    # the rest is combed straight down the head and hangs from its widest
    # part; hair from higher up lies on top
    _az, el_r, _ = head.polar(Rr)
    rank = np.argsort(np.argsort(el_r)) / max(len(el_r) - 1, 1)
    h_r = 0.2 + 0.55 * rank ** 1.2 + rs.uniform(0, 0.05, len(Rr))
    Gr = head.drape(Rr, h_r, M)

    def line(P):
        gx = P[..., 0] - head.x0
        gaz = np.degrees(np.arctan2(gx, -(P[..., 1] - C[1])))
        return np.interp(np.abs(gaz), [0, 60, 120, 180],
                         [z_cut_front, z_cut_front + 0.1, z_cut_back - 0.2, z_cut_back])

    Gr = cut_at(Gr, Gr[..., 2] < line(Gr), M)
    G = np.empty((len(R), M, 3))
    G[is_fr], G[~is_fr] = Gf, Gr
    log(f"bob: {len(G)} guides ({is_fr.sum()} in the fringe)")

    # ---- strands
    cR, _ = head.sample_scalp(14000, rs, margin=0.0)
    c_fr = fringe_zone(cR)
    S = np.empty((len(cR), M, 3))
    # the fringe strands are laid like their guides (straight from the root)
    S[c_fr] = fringe_paths(cR[c_fr], rs.uniform(-0.06, 0.06, c_fr.sum()))
    rest = ~c_fr
    S[rest] = interpolate(Gr, Rr, np.zeros(len(Rr), int), cR[rest], np.zeros(rest.sum(), int),
                          k=4, keep_offset=0.5)
    S = wobble(S, rs, 0.05, (0.6, 1.6))
    # blunt ends: every strand cut again on the same lines (a hair's jitter)
    jit = rs.normal(0.0, 0.06, (rest.sum(), 1))
    S[rest] = cut_at(S[rest], S[rest][..., 2] < line(S[rest]) + jit, M)
    # the ends turn under (towards the neck)
    s = arc(S)
    L = s[:, -1:]
    k_end = smoothstep(L - 2.4, L, s) ** 1.6 * rest[:, None]
    inward = np.zeros_like(S)
    inward[..., :2] = np.array([head.x0, C[1] + 0.8]) - S[..., :2]
    inward = unit(inward)
    S = S + inward * (0.75 * k_end)[..., None] + np.array([0, 0, 0.25]) * k_end[..., None]
    S[rest] = head.clear_face(S[rest], fade_top=z_fringe, margin=0.3)
    S = head.settle(S, HAIR_CLEAR * smoothstep(0.0, 1.2, s), label=" bob")
    rad = STRAND_R * taper(M, ((0, 0.3), (0.05, 0.8), (0.14, 1.0), (0.85, 0.95), (1.0, 0.55)))
    # the hanging lengths below the ears sway a little with the chains
    free = 0.45 * smoothstep(head.eye_z - 1.0, head.eye_z - 5.0, S[..., 2]) * smoothstep(1.0, 4.0, s)
    H.add(S, rad[None], free)
    # underlayer along the guides
    gfree = 0.45 * smoothstep(head.eye_z - 1.0, head.eye_z - 5.0, G[..., 2]) * smoothstep(1.0, 4.0, arc(G))
    H.ribbons.append(ribbons_from(G, head, np.where(is_fr, 0.5, 0.6), free=gfree))
    return H


# ================================================================ C. ponytail
def style_ponytail(head, rs):
    """Everything combed back tight into a high ponytail: the scalp hair runs
    along great circles over the head to a tie high on the back of the crown;
    the tail flares out of the tie, arcs back and falls between the shoulder
    blades in soft waves."""
    H = Hair("Ponytail")
    C = head.C
    d_g = head.direction(180.0, 36.0)
    az_g, el_g = 180.0, 36.0
    r_env = float(head.envelope(np.array(az_g), np.array(el_g)))
    r_ring = 0.55
    centre = C + d_g * (r_env + 0.55)
    axis = unit(d_g + np.array([0.0, 0.0, 0.35]))       # out of the tie: back and up
    n = 10000
    Rt, Nt = head.sample_scalp(n, rs, margin=0.0)
    ang = np.arccos(np.clip(unit(Rt - C) @ d_g, -1, 1))
    h = 0.08 + 0.28 * (ang / ang.max()) + rs.uniform(0, 0.03, n)   # hair from further away on top
    Ms, Mt = 16, 30
    Sc, theta = gather_paths(head, Rt, d_g, centre, axis, r_ring, h, Ms)
    rfn = lambda s: np.interp(s, [0, 1.5, 4, 12, 20, 24], [0.6, 1.25, 1.6, 1.5, 1.0, 0.55])
    Ctr0 = hanging_line(head, centre, axis, 24.0, rfn, lean=0.06)
    St, Ctr, frac = tail_strands(Ctr0, theta, r_ring, rfn, Mt, rs, twist=0.7)
    # strand = scalp part + its share of the tail, cut at its own length
    S = np.concatenate([Sc, St[:, 1:]], 1)
    s = arc(S)
    L = s[:, -1]
    ls = s[:, Ms - 1]
    u1 = (ls + (L - ls) * frac) / L
    M = 38
    S = resample(S, M, None, u1)
    S = wobble(S, rs, 0.04, (1.0, 3.0))
    s = arc(S)
    s_tie = arc(Sc)[:, -1]
    S = head.settle(S, HAIR_CLEAR * smoothstep(0.0, 0.8, s), label=" ponytail")
    beyond = s - s_tie[:, None]
    t = s / s[:, -1:]
    rad = STRAND_R * np.clip(np.minimum(0.3 + 0.7 * smoothstep(0.0, 1.0, s), 1.0 - 0.7 * smoothstep(0.75, 1.0, t)), 0.25, 1.0)
    free = smoothstep(0.5, 4.0, beyond)
    H.add(S, rad, free)
    # underlayer: ribbons over the scalp along a few hundred of the paths, and
    # a tube down the middle of the tail
    gi = fps(Rt, 380, rs)
    H.ribbons.append(ribbons_from(Sc[gi, :-4], head, 0.55, sink=0.5))
    sc_tail = arc(Ctr[None])[0]
    tv, tf = tube(Ctr[1:-3], np.interp(sc_tail[1:-3], [0, 1.5, 4, 12, 20, 24], [0.45, 0.8, 1.0, 0.9, 0.5, 0.3]))
    H.ribbons.append((tv, tf, np.concatenate([np.repeat(smoothstep(0.5, 4.0, sc_tail[1:-3]), 8), [0.0, 1.0]])))
    # the hair tie
    tv, tf = torus(centre + axis * 0.1, axis, r_ring + 0.12, 0.17)
    H.extras.append(dict(name="HairTie_Ponytail", verts=tv, faces=tf, material=tie_material, free=np.zeros(len(tv))))
    log(f"ponytail: {n} strands, tail {sc_tail[-1]:.1f} units from a tie at {np.round(centre, 1)}")
    return H


def tie_material():
    mat = bpy.data.materials.get("Hair_Tie")
    if mat is None:
        mat = bpy.data.materials.new("Hair_Tie")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (0.35, 0.03, 0.04, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.55
        mat.diffuse_color = (0.35, 0.03, 0.04, 1.0)
    return mat


# ==================================================================== D. pixie
def style_pixie(head, rs):
    """A short pixie cut: tapered nape and sides lying close (combed down and
    back round the ears), a little lift on the crown, and the longer top swept
    forward and across the forehead to the right, in textured pieces."""
    H = Hair("Pixie")
    C = head.C
    target = head.direction(-62.0, 24.0)          # the fringe sweeps towards the right temple
    ear_dirs = unit(head.ears - C)

    def region(D):
        az, el, _ = head.polar(C + D)
        top = smoothstep(30.0, 62.0, el) * smoothstep(-0.3, 0.6, np.cos(np.radians(az)) + 0.25)
        return az, el, top

    def flow(D):
        az, el, top = region(D)
        down = head.meridian_down(D)
        back = unit(tangential(head.direction(180.0, 0.0) - D, D) + 1e-9)
        sides = unit(down + 0.45 * back)
        sweep = unit(tangential(target - D, D) + 1e-9)
        f = sides * (1.0 - top)[:, None] + sweep * top[:, None]
        # round the ears: behind and down
        for e in ear_dirs:
            near = smoothstep(0.93, 0.985, D @ e)
            f = f + back * (1.2 * near)[:, None]
        return unit(f)

    def lengths(R):
        D = unit(R - C)
        az, el, top = region(D)
        above = el - head.hairline(az)
        L = np.interp(el, [-45, -20, 0, 25, 50, 80], [1.0, 1.4, 1.7, 2.3, 3.2, 3.6])
        L = L * (1.0 - top) + np.interp(np.abs(az), [0, 40, 70], [5.6, 5.0, 3.6]) * top
        # soft, short edges: nape and sideburns
        L *= 0.55 + 0.45 * smoothstep(0.0, 10.0, above)
        return L

    def heights(R, t, lift):
        D = unit(R - C)
        _az, el, top = region(D)
        base = 0.08 + 0.10 * smoothstep(-20.0, 20.0, el) + 0.35 * top
        tt = t[None] if t.ndim == 1 else t
        return 0.03 + (base[:, None] - 0.03) * smoothstep(0.0, 0.35, tt) + (lift * top)[:, None] * smoothstep(0.5, 1.0, tt)

    M = 14
    t = np.linspace(0, 1, M)
    cand, _ = head.sample_scalp(8000, rs, margin=0.0)
    gi = fps(cand, 520, rs)
    Rg = cand[gi]
    Lg = lengths(Rg) * rs.uniform(0.9, 1.1, len(Rg))
    G = head.comb(Rg, flow, Lg, heights(Rg, t, rs.uniform(0.2, 0.6, len(Rg))), M)
    n = 16000
    Rc, _ = head.sample_scalp(n, rs, margin=0.0)
    Lc = lengths(Rc) * rs.uniform(0.8, 1.1, n)
    S = head.comb(Rc, flow, Lc, heights(Rc, t, rs.uniform(0.1, 0.4, n)), M)
    # textured pieces: every strand gathers towards its nearest guide at the tip
    I, _D = knn(Rc, Rg, 1)
    Gi = G[I[:, 0]]
    Gi = resample(Gi, M, None, np.clip(Lc / np.maximum(Lg[I[:, 0]], 1e-6), 0.2, 1.0))
    tip = smoothstep(0.35, 1.0, t)[None] * rs.uniform(0.45, 0.8, (n, 1))
    S = clump(S, Gi + (S[:, :1] - Gi[:, :1]) * 0.0, tip)
    S = wobble(S, rs, 0.04, (0.8, 2.0))
    # keep the fringe off the eyes
    fr_z = head.eye_z + 2.4
    x = S[..., 0] - head.x0
    in_front = (S[..., 1] < head.front_y + 2.0) & (np.abs(x) < 4.8)
    S = cut_at(S, in_front & (S[..., 2] < fr_z + 0.04 * x ** 2), M)
    s = arc(S)
    S = head.settle(S, HAIR_CLEAR * 0.7 * smoothstep(0.0, 0.8, s), label=" pixie")
    tt = s / np.maximum(s[:, -1:], 1e-6)
    rad = STRAND_R * np.clip(np.minimum(0.3 + 0.7 * smoothstep(0.0, 0.6, s), 1.0 - 0.8 * smoothstep(0.55, 1.0, tt)), 0.15, 1.0)
    H.add(S, rad, 0.0)
    H.cap = dict(margin=0.3, offset=0.12)          # (no ribbons: the hair is too short to hide them)
    log(f"pixie: {n} strands, lengths {Lc.min():.1f}..{Lc.max():.1f}")
    return H


# ======================================================= G, H, I. short cuts
def short_cut(head, rs, name, lengths, flow, heights, n=16000, M=10, guides=480, keep=None,
              clump_amt=(0.35, 0.65), cap=None):
    """A short style combed over the head: roots all over the scalp (keep()
    can leave a parting bare), strands laid along flow() for lengths(R), at
    heights(R, t, lift), gathered a little into textured pieces at the tips."""
    H = Hair(name)
    t = np.linspace(0, 1, M)
    cand, _ = head.sample_scalp(8000, rs, margin=0.0, keep=keep)
    Rg = cand[fps(cand, guides, rs)]
    Lg = lengths(Rg) * rs.uniform(0.9, 1.1, len(Rg))
    G = head.comb(Rg, flow, Lg, heights(Rg, t, rs.uniform(0.2, 0.6, len(Rg))), M)
    Rc, _ = head.sample_scalp(n, rs, margin=0.0, keep=keep)
    Lc = lengths(Rc) * rs.uniform(0.85, 1.1, n)
    S = head.comb(Rc, flow, Lc, heights(Rc, t, rs.uniform(0.1, 0.4, n)), M)
    I, _D = knn(Rc, Rg, 1)
    Gi = resample(G[I[:, 0]], M, None, np.clip(Lc / np.maximum(Lg[I[:, 0]], 1e-6), 0.2, 1.0))
    tip = smoothstep(0.35, 1.0, t)[None] * rs.uniform(clump_amt[0], clump_amt[1], (n, 1))
    S = clump(S, Gi, tip)
    S = wobble(S, rs, 0.03, (0.8, 2.0))
    s = arc(S)
    S = head.settle(S, HAIR_CLEAR * 0.7 * smoothstep(0.0, 0.8, s), label=" " + name.lower())
    tt = s / np.maximum(s[:, -1:], 1e-6)
    rad = STRAND_R * np.clip(np.minimum(0.3 + 0.7 * smoothstep(0.0, 0.5, s), 1.0 - 0.8 * smoothstep(0.55, 1.0, tt)),
                             0.15, 1.0)
    H.add(S, rad, 0.0)
    H.cap = cap or dict(margin=0.3, offset=0.10)
    log(f"{name}: {n} strands, lengths {Lc.min():.1f}..{Lc.max():.1f}")
    return H


def _combing(head):
    C = head.C
    ear_dirs = unit(head.ears - C)
    back = lambda D: unit(tangential(head.direction(180.0, 0.0) - D, D) + 1e-9)

    def round_ears(D, f):
        for e in ear_dirs:
            near = smoothstep(0.93, 0.985, D @ e)
            f = f + back(D) * (1.2 * near)[:, None]
        return f
    return C, back, round_ears


def style_crew(head, rs):
    """A crew cut: back and sides clipped short and tapered at the nape and
    over the ears, the top a little longer and pushed forward and up."""
    C, back, round_ears = _combing(head)

    def top_of(D):
        az, el, _ = head.polar(C + D)
        return az, el, smoothstep(26.0, 52.0, el) * smoothstep(-0.5, 0.4, np.cos(np.radians(az)) + 0.35)

    def flow(D):
        az, el, top = top_of(D)
        sides = unit(head.meridian_down(D) + 0.6 * back(D))
        fwd = unit(tangential(head.direction(0.0, 25.0) - D, D) + 1e-9)
        return unit(round_ears(D, sides * (1 - top)[:, None] + fwd * top[:, None]))

    def lengths(R):
        az, el, top = top_of(unit(R - C))
        L = 0.75 * (1 - top) + 2.1 * top
        return L * (0.55 + 0.45 * smoothstep(0.0, 8.0, el - head.hairline(az)))

    def heights(R, t, lift):
        _az, _el, top = top_of(unit(R - C))
        base = 0.05 + 0.10 * top
        return 0.03 + (base[:, None] - 0.03) * smoothstep(0.0, 0.4, t[None]) + \
            (0.35 * lift * top)[:, None] * smoothstep(0.3, 1.0, t[None])

    return short_cut(head, rs, "CrewCut", lengths, flow, heights)


PART_AZ = 34.0            # the side parting, degrees round from the front (the character's left)


def style_side_part(head, rs):
    """A classic short back and sides with a side parting: the top left long
    enough to comb over from the parting to the right, a little forward."""
    C, back, round_ears = _combing(head)

    def top_of(D):
        az, el, _ = head.polar(C + D)
        return az, el, smoothstep(24.0, 44.0, el) * smoothstep(-0.6, 0.3, np.cos(np.radians(az)) + 0.3)

    def flow(D):
        az, el, top = top_of(D)
        sides = unit(head.meridian_down(D) + 0.45 * back(D))
        # away from the parting: a little down on its near side, across the
        # top and down to the right on the far side, sweeping forward
        away = np.where(az > PART_AZ, 1.0, -1.0)
        across = unit(tangential(head.direction(az + away * 80.0, el - 25.0) - D, D) + 1e-9)
        fwd = unit(tangential(head.direction(0.0, 15.0) - D, D) + 1e-9)
        comb = unit(across + 0.35 * fwd * (away < 0)[:, None])
        return unit(round_ears(D, sides * (1 - top)[:, None] + comb * top[:, None]))

    def lengths(R):
        az, el, top = top_of(unit(R - C))
        L = 1.0 * (1 - top) + 3.6 * top
        return L * (0.55 + 0.45 * smoothstep(0.0, 8.0, el - head.hairline(az)))

    def heights(R, t, lift):
        _az, _el, top = top_of(unit(R - C))
        base = 0.06 + 0.22 * top
        return 0.03 + (base[:, None] - 0.03) * smoothstep(0.0, 0.3, t[None]) + \
            (0.25 * lift * top)[:, None] * smoothstep(0.2, 0.7, t[None])

    def keep(az, el, P):
        return ~((np.abs(az - PART_AZ) < 2.2) & (el > 30.0))

    return short_cut(head, rs, "SidePart", lengths, flow, heights, keep=keep, M=12)


def style_undercut(head, rs):
    """An undercut with a quiff: back and sides clipped very short, the top
    long, lifted at the front and swept up and back."""
    C, back, round_ears = _combing(head)

    def top_of(D):
        az, el, _ = head.polar(C + D)
        # a sharp line: the undercut
        return az, el, smoothstep(34.0, 40.0, el) * smoothstep(-0.25, 0.05, np.cos(np.radians(az)) + 0.1)

    def flow(D):
        az, el, top = top_of(D)
        sides = unit(head.meridian_down(D) + 0.5 * back(D))
        up_back = unit(tangential(head.direction(180.0, 45.0) - D, D) + 1e-9)
        return unit(round_ears(D, sides * (1 - top)[:, None] + up_back * top[:, None]))

    def lengths(R):
        az, el, top = top_of(unit(R - C))
        L = 0.4 * (1 - top) + 5.2 * top * (0.7 + 0.3 * np.clip(np.cos(np.radians(az)), 0, 1))
        return L * (0.6 + 0.4 * smoothstep(0.0, 6.0, el - head.hairline(az)))

    def heights(R, t, lift):
        az, el, top = top_of(unit(R - C))
        front = np.clip(np.cos(np.radians(az)), 0, 1) * smoothstep(80.0, 50.0, el)
        base = 0.04 + 0.2 * top
        quiff = (0.6 + 1.1 * front) * top * (0.7 + 0.6 * lift)
        return 0.03 + (base[:, None] - 0.03) * smoothstep(0.0, 0.3, t[None]) + \
            quiff[:, None] * np.sin(np.pi * np.clip(t[None], 0, 1)) ** 0.8

    return short_cut(head, rs, "Undercut", lengths, flow, heights, M=12, clump_amt=(0.45, 0.8))


# ======================================================= J, K. under a beanie
BEANIE = "Beanie"
BEANIE_CLEAR = 0.30       # hair kept this far inside the beanie's inner surface
BEANIE_SWEEP = 68.0       # the long hair's front turns out to this azimuth (0 = the face)
BEANIE_TURN = 26.0        # ... over this much elevation below its root


def under_beanie(H, head):
    """Press everything of a style that would come out through the beanie
    (feminine_model_wardrobe.py's) back in under it: along the line from the
    skull centre, no point beyond the beanie's inner surface less
    BEANIE_CLEAR. Below the beanie's rim nothing moves."""
    from mathutils.bvhtree import BVHTree
    ob = bpy.data.objects.get(BEANIE)
    if ob is None:
        raise RuntimeError("no Beanie: run feminine_model_wardrobe.py items=beanie first")
    me = ob.data
    V = [tuple(v.co) for v in me.vertices]                  # armature rest space = the hair's
    me.calc_loop_triangles()
    bvh = BVHTree.FromPolygons(V, [tuple(t.vertices) for t in me.loop_triangles], all_triangles=True)
    C = Vector(head.C)

    def press(P):
        shp = P.shape
        Q = P.reshape(-1, 3).copy()
        n = 0
        for i in range(len(Q)):
            d = Vector(Q[i]) - C
            r = d.length
            if r < 1e-6:
                continue
            d /= r
            hit = bvh.ray_cast(C, d, 30.0)
            if hit[0] is None:
                continue
            rb = (hit[0] - C).length - BEANIE_CLEAR
            if r > rb:
                Q[i] = tuple(C + d * rb)
                n += 1
        return Q.reshape(shp), n

    tot = 0
    groups = []
    for S, rad, free in H.groups:
        S2, n = press(S)
        tot += n
        groups.append((S2, rad, free))
    H.groups = groups
    rib = []
    for V_, F_, fr_ in H.ribbons:
        V2, n = press(np.asarray(V_))
        tot += n
        rib.append((V2, F_, fr_))
    H.ribbons = rib
    log(f"{H.name}: {tot} points pressed in under the beanie")
    return H


def style_beanie_long(head, rs):
    """Long straight hair worn under a beanie: parted in the middle, the front
    swept out to the temples, then combed straight down, hanging past the
    shoulders, pressed flat where the beanie covers it so it comes out from
    under the knitted cuff and frames the face instead of falling over it."""
    H = Hair("BeanieLong")
    C = head.C
    M = 34
    n_el = 200
    cand, _ = head.sample_scalp(9000, rs, margin=0.4)
    R = cand[fps(cand, 420, rs)]
    az_r, el_r, _ = head.polar(R)
    rank = np.argsort(np.argsort(el_r)) / max(len(el_r) - 1, 1)
    # the parting: hair rooted in front of the temples turns out to them
    # (BEANIE_SWEEP degrees of azimuth off the face) over its first
    # BEANIE_TURN degrees of elevation, before it hangs
    side = np.where(az_r >= 0.0, 1.0, -1.0)
    to = side * np.maximum(np.abs(az_r), BEANIE_SWEEP + rs.uniform(0.0, 8.0, len(R)))
    el_path = el_r[:, None] + (-89.0 - el_r[:, None]) * np.linspace(0.0, 1.0, n_el)[None]
    turn = smoothstep(0.0, BEANIE_TURN, el_r[:, None] - el_path)
    G = head.drape(R, 0.2 + 0.55 * rank ** 1.2 + rs.uniform(0, 0.05, len(R)), M,
                   az_drift=(to - az_r)[:, None] * turn, n_el=n_el)
    G = head.clear_face(G, fade_top=head.eye_z + 3.0, margin=0.6)
    z_cut = head.eye_z - 21.0

    def line(P):
        gaz = np.degrees(np.arctan2(P[..., 0] - head.x0, -(P[..., 1] - C[1])))
        return z_cut + np.interp(np.abs(gaz), [0, 70, 180], [2.5, 0.8, 0.0])

    G = cut_at(G, G[..., 2] < line(G), M)
    cR, _ = head.sample_scalp(15000, rs, margin=0.0)
    c_side = (head.polar(cR)[0] >= 0.0).astype(int)
    S = interpolate(G, R, (side > 0).astype(int), cR, c_side, k=4, keep_offset=0.5)
    S = wobble(S, rs, 0.06, (0.5, 1.4))
    S = cut_at(S, S[..., 2] < line(S) + rs.normal(0.0, 0.25, (len(S), 1)), M)
    S = head.clear_face(S, fade_top=head.eye_z + 3.0, margin=0.4)
    s = arc(S)
    S = head.settle(S, HAIR_CLEAR * smoothstep(0.0, 1.2, s), label=" beanie long")
    rad = STRAND_R * taper(M)
    free = 0.55 * smoothstep(head.eye_z - 1.0, head.eye_z - 7.0, S[..., 2]) * smoothstep(1.0, 5.0, s)
    H.add(S, rad[None], free)
    gfree = 0.55 * smoothstep(head.eye_z - 1.0, head.eye_z - 7.0, G[..., 2]) * smoothstep(1.0, 5.0, arc(G))
    H.ribbons.append(ribbons_from(G, head, 0.6, free=gfree))
    H.cap = dict(margin=0.3, offset=0.12)
    log(f"beanie long: {len(S)} strands down to z {z_cut:.1f}")
    return under_beanie(H, head)


def style_beanie_short(head, rs):
    """The crew cut under a beanie: what shows is the nape, the sideburns and
    a little over the ears, below the knitted cuff."""
    H = style_crew(head, rs)
    H.name = "BeanieShort"
    return under_beanie(H, head)


# ================================================================= E. braids
def rope(head, P0, clear, n=90, iters=60, gravity=0.05, fixed=2, stiff=3):
    """Settle a rope (a plait's centre line) from its first guess P0: gravity,
    kept `clear` (per point) off the body, stiff enough to lie over the
    shirt's folds rather than into them, its length kept."""
    P = resample(np.asarray(P0)[None], n)[0]
    seg = arc(P[None])[0, -1] / (n - 1)
    clear = np.broadcast_to(clear, (n,))

    def smooth(X, k):
        for _ in range(k):
            Y = X.copy()
            Y[fixed:-1] = 0.25 * X[fixed - 1:-2] + 0.5 * X[fixed:-1] + 0.25 * X[fixed + 1:]
            X = Y
        return X

    for _ in range(iters):
        P[fixed:, 2] -= gravity
        Q, _b = head.push_out(P, clear)
        D = Q - P
        # the push spreads along the rope (a stiff rope rides over a fold)
        Ds = D.copy()
        for _k in range(6):
            Ds[1:-1] = 0.25 * Ds[:-2] + 0.5 * Ds[1:-1] + 0.25 * Ds[2:]
            Ds = np.where(np.linalg.norm(Ds, axis=1, keepdims=True) > np.linalg.norm(D, axis=1, keepdims=True), Ds, D)
        Ds[:fixed] = 0.0
        P = smooth(P + Ds, stiff)
        for i in range(fixed, n):
            d = P[i] - P[i - 1]
            P[i] = P[i - 1] + d / max(np.linalg.norm(d), 1e-9) * seg
    P, _b = head.push_out(P, clear)
    return smooth(P, 2)


def plait(head, Ctr, width_fn, lobe, rho, alpha, pitch):
    """Strands of a three-strand plait along the centre line Ctr (m, 3).
    Strand i sits in lobe[i] at (rho, alpha) of the lobe's cross section. The
    plait lies flat on the body: across it (V) the lobes swing side to side,
    through it (U, away from the body) they pass over and under at twice the
    rate. Returns strands (n, m, 3), U and V."""
    s = arc(Ctr[None])[0]
    T = unit(np.gradient(Ctr, axis=0))
    _sd, _loc, nrm = head.nearest(Ctr, far=30.0)
    nrm[np.linalg.norm(nrm, axis=1) < 0.5] = (0.0, -1.0, 0.0)
    for _ in range(6):
        nrm[1:-1] = unit(nrm[:-2] + 2 * nrm[1:-1] + nrm[2:])
    U = unit(tangential(nrm, T))
    V = np.cross(T, U)
    w = width_fn(s)
    ph = 2 * np.pi * s / pitch
    k = 2 * np.pi * lobe[:, None] / 3.0
    lat = 0.38 * w[None] * np.sin(ph[None] + k)
    dep = 0.22 * w[None] * np.sin(2 * (ph[None] + k))
    # a lobe is a flat band of hair (wide across the plait, thin through it)
    rl = w[None] * rho[:, None]
    off = (lat + 0.34 * rl * np.cos(alpha)[:, None])[..., None] * V[None] \
        + (dep + 0.13 * rl * np.sin(alpha)[:, None])[..., None] * U[None]
    return Ctr[None] + off, U, V


def style_braids(head, rs):
    """A centre parting and two plaits: each side drawn over the scalp to a
    point low behind the ear, plaited from there and laid forward over the
    shoulder, tied off above the bust with a short loose end."""
    H = Hair("Braids")
    C = head.C
    n_side = 2600
    Ms, Mb, Mt = 12, 50, 8
    left_rope = None
    d_l = head.direction(132.0, -24.0)
    centre_l = C + d_l * (float(head.envelope(np.array(132.0), np.array(-24.0))) + 0.45)
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        # the gather points mirror each other (the head is not quite symmetric)
        centre = centre_l.copy()
        centre[0] = head.x0 + sgn * (centre_l[0] - head.x0)
        d_g = unit(centre - C)
        axis = unit(np.array([sgn * 0.45, -0.35, -1.0]))
        R, _N = head.sample_scalp(n_side, rs, margin=0.0,
                                  keep=lambda az, el, P: (P[:, 0] - head.x0) * sgn > 0.08)
        ang = np.arccos(np.clip(unit(R - C) @ d_g, -1, 1))
        h = 0.07 + 0.22 * (ang / ang.max()) + rs.uniform(0, 0.03, len(R))
        r_ring = 0.5
        Sc, theta = gather_paths(head, R, d_g, centre, axis, r_ring, h, Ms)
        # the plait's centre line: over the shoulder, down the front
        x0 = head.x0
        guess = np.array([centre, centre + axis * 1.5,
                          [x0 + sgn * 6.4, 2.0, 34.8], [x0 + sgn * 7.0, -2.5, 32.0],
                          [x0 + sgn * 7.2, -6.8, 27.0], [x0 + sgn * 7.3, -7.8, 20.0], [x0 + sgn * 7.3, -7.8, 15.0]])
        wfn = lambda s_: np.interp(s_, [0, 2.0, 12, 22], [1.1, 2.0, 1.75, 1.2])
        L_b = 22.0
        if sgn > 0:
            Rp = rope(head, resample(guess[None], 60)[0], 0.75, n=120)
            left_rope = Rp
        else:
            # the right plait mirrors the left one (the body is not quite
            # symmetric, so it is settled again, briefly)
            Rp = left_rope.copy()
            Rp[:, 0] = 2.0 * head.x0 - Rp[:, 0]
            Rp = rope(head, Rp, 0.75, n=120, iters=12, gravity=0.02)
        Rp = resample(Rp[None], 120, None, np.array([min(1.0, L_b / arc(Rp[None])[0, -1])]))[0]
        Ctr = resample(Rp[None], Mb)[0]
        n = len(R)
        lobe = (np.floor(((theta + np.pi) / (2 * np.pi)) * 3.0).astype(int) % 3)
        rho = np.sqrt(rs.random(n))
        alpha = rs.uniform(0, 2 * np.pi, n)
        Sb, U, V = plait(head, Ctr, wfn, lobe, rho, alpha, PLAIT_PITCH)
        # out of the gather: from the ring into the plait over the first unit
        sb = arc(Ctr[None])[0]
        ring = Sc[:, -1]
        blend = smoothstep(0.0, 1.4, sb)[None, :, None]
        Sb = ring[:, None] * (1 - blend) + Sb * blend
        # loose end below the tie
        end, t_end = Ctr[-1], unit(Ctr[-1] - Ctr[-3])
        tie_r = 0.34 * wfn(np.array(L_b))
        tl = np.linspace(0, 1, Mt)[1:]
        spread = np.interp(tl, [0, 0.35, 1.0], [0.35, 0.8, 1.0])
        ub, vb = ring_frame(t_end)
        ta = rs.uniform(0, 2 * np.pi, n)
        tr = np.sqrt(rs.random(n)) * 0.85
        L_t = 3.8 * rs.uniform(0.55, 1.0, n)
        St = end[None, None] + t_end[None, None] * (L_t[:, None, None] * tl[None, :, None]) \
            + (tr[:, None] * spread[None])[..., None] * (np.cos(ta)[:, None, None] * ub + np.sin(ta)[:, None, None] * vb)
        # ... pinched into the tie at the plait's end
        Sb[:, -1] = end + (Sb[:, -1] - end) * 0.35
        S = np.concatenate([Sc, Sb[:, 1:], St], 1)
        s = arc(S)
        S = head.settle(S, HAIR_CLEAR * smoothstep(0.0, 0.8, s), label=f" braid {side}")
        s_tie = arc(Sc)[:, -1:]
        beyond = s - s_tie
        tt = s / s[:, -1:]
        rad = STRAND_R * np.clip(np.minimum(0.3 + 0.7 * smoothstep(0.0, 1.0, s), 1.0 - 0.7 * smoothstep(0.93, 1.0, tt)), 0.25, 1.0)
        free = 0.8 * smoothstep(0.5, 6.0, beyond)
        H.add(S, rad, free)
        # underlayer: ribbons over the scalp, a tube per lobe
        gi = fps(R, 170, rs)
        H.ribbons.append(ribbons_from(Sc[gi, :-4], head, 0.55, sink=0.5))
        for kk in range(3):
            lob, _u, _v = plait(head, Ctr, wfn, np.array([kk]), np.zeros(1), np.zeros(1), PLAIT_PITCH)
            lob = lob[0]
            lob[0] = centre
            lob = resample(smooth_rows(lob[None], 1), 90)[0]
            tv, tf = tube(lob[1:-1], 0.17 * wfn(arc(lob[None])[0][1:-1]), ring=8)
            fr = 0.8 * smoothstep(0.5, 6.0, arc(lob[None])[0][1:-1])
            H.ribbons.append((tv, tf, np.concatenate([np.repeat(fr, 8), [fr[0], fr[-1]]])))
        tv, tf = torus(end + t_end * 0.15, t_end, tie_r + 0.1, 0.16)
        H.extras.append(dict(name=f"HairTie_Braid.{side}", verts=tv, faces=tf, material=tie_material,
                             free=np.full(len(tv), 0.8)))
        # a band where the plait starts, over the gathered hair
        t0 = unit(Ctr[2] - Ctr[0])
        tv, tf = torus(Ctr[0] + t0 * 0.35, t0, r_ring + 0.2, 0.15)
        H.extras.append(dict(name=f"HairTie_BraidTop.{side}", verts=tv, faces=tf, material=tie_material,
                             free=np.zeros(len(tv))))
        log(f"braid {side}: {n} strands, plait {arc(Ctr[None])[0, -1]:.1f} units, ends at z {end[2]:.1f}")
    H.cap = dict(margin=0.3, part=0.13)
    H.smooth_curves = True
    return H


# ==================================================================== F. curls
def transport_frames(P):
    """Tangent and two normals along each strand of P (n, m, 3), parallel
    transported from the root (no sudden flips)."""
    T = unit(np.gradient(P, axis=1))
    n, m, _ = P.shape
    N = np.empty_like(P)
    ref = np.where(np.abs(T[:, :1, 2:3]) < 0.9, [[[0.0, 0.0, 1.0]]], [[[1.0, 0.0, 0.0]]])
    N[:, 0] = unit(tangential(ref[:, 0], T[:, 0]))
    for i in range(1, m):
        N[:, i] = unit(tangential(N[:, i - 1], T[:, i]))
    return T, N, np.cross(T, N)


def style_curls(head, rs):
    """Big, round, shoulder-length curls: a side parting, the hair lifted off
    the scalp and falling in spiral ringlets (bundles of strands coiled round
    a draped centre line), swept back from the face at the front."""
    H = Hair("Curls")
    C = head.C
    part_x = head.x0 + 1.4                       # side parting, on her left
    n_ring, per = 210, 30
    cand, _ = head.sample_scalp(8000, rs, margin=0.5)
    gi = fps(cand, n_ring, rs)
    R = cand[gi]
    az0, el0, _ = head.polar(R)
    side = np.where(R[:, 0] > part_x, 1.0, -1.0)
    # volume: hair from higher on the head stands further out
    rank = np.argsort(np.argsort(el0)) / (len(el0) - 1)
    h = 0.9 + 1.4 * rank ** 1.2 + rs.uniform(-0.15, 0.15, len(R))
    L = rs.uniform(12.0, 15.0, len(R)) * np.interp(np.abs(az0), [0, 60, 180], [0.85, 0.95, 1.05])
    M = 54
    n_el = 200
    # the front is swept to the sides along the hairline first, then falls
    # like the rest (framing the face instead of covering it)
    front = np.abs(az0) < 80.0
    d0 = unit(R - C)
    side_az = side * np.maximum(np.abs(az0) + 10.0, 84.0)
    d1 = head.direction(side_az, np.minimum(el0, head.hairline(side_az) + 12.0))
    n1 = 24
    uu = np.linspace(0.0, 1.0, n1)[None]
    h1 = 0.05 + (h[:, None] - 0.05) * smoothstep(0.0, 0.3, uu)
    P1 = head.envelope_paths(d0, np.where(front[:, None], d1, d0), h1, n1)
    P1 += (R - P1[:, 0])[:, None, :] * (1.0 - smoothstep(0.0, 0.25, uu))[..., None]
    P2 = head.drape(P1[:, -1], h, n_el, n_el=n_el, root_blend=0.01)
    # (non-front ringlets lift over the first units instead)
    P2b = head.drape(R, h, n_el, n_el=n_el, root_blend=2.2)
    Ctr = np.where(front[:, None, None], np.concatenate([P1, P2[:, 1:]], 1)[:, :n_el], P2b)
    Ctr = resample(Ctr, M, None, np.clip(L / arc(Ctr)[:, -1], 0.05, 1.0))
    # rounder: the lengths spread outwards as they fall
    z_top = head.eye_z + 2.0
    radial = np.zeros_like(Ctr)
    radial[..., :2] = Ctr[..., :2] - np.array([head.x0, C[1] + 0.5])
    radial = unit(radial)
    Ctr = Ctr + radial * (0.16 * np.maximum(z_top - Ctr[..., 2], 0.0))[..., None]
    Ctr = head.clear_face(Ctr, margin=0.9)
    Ctr = smooth_rows(Ctr, 2)
    # ringlets: coils round the centre lines, tightening a little to the tips
    T, N, Bn = transport_frames(Ctr)
    s = arc(Ctr)
    pitch = rs.uniform(1.5, 2.1, (len(R), 1)) * (1.0 - 0.15 * s / s[:, -1:])
    rc = rs.uniform(0.5, 0.75, (len(R), 1)) * smoothstep(0.2, 1.8, s) * (1.0 - 0.25 * smoothstep(0.6, 1.0, s / s[:, -1:]))
    ph0 = rs.uniform(0, 2 * np.pi, (len(R), 1))
    hand = np.where(rs.random((len(R), 1)) < 0.5, 1.0, -1.0)
    phase = ph0 + hand * 2 * np.pi * np.cumsum(np.concatenate([np.zeros((len(R), 1)), np.diff(s, axis=1) / pitch[:, :1]], 1), 1)
    Coil = Ctr + (rc * np.cos(phase))[..., None] * N + (rc * np.sin(phase))[..., None] * Bn
    # strands: a bundle round each coil, each at its own place in it
    idx = np.repeat(np.arange(len(R)), per)
    n = len(idx)
    rb = np.sqrt(rs.random(n)) * 0.22
    ab = rs.uniform(0, 2 * np.pi, n)
    # each ringlet's strands grow from a patch of scalp round its root
    pool, _ = head.sample_scalp(n * 3, rs, margin=0.0)
    I, _D = knn(R, pool, per)
    roots = pool[I.ravel()]
    Tk, Nk, Bk = transport_frames(Coil)
    off = (rb * np.cos(ab))[:, None, None] * Nk[idx] + (rb * np.sin(ab))[:, None, None] * Bk[idx]
    S = Coil[idx] + off
    # from the spread roots into the bundle over the first units
    S += (roots - S[:, 0])[:, None, :] * (1.0 - smoothstep(0.0, 2.5, s[idx]))[..., None]
    frac = rs.uniform(0.85, 1.0, n)
    S = resample(S, M, None, frac)
    S = wobble(S, rs, 0.03, (2.0, 5.0))
    ss = arc(S)
    S = head.settle(S, HAIR_CLEAR * smoothstep(0.0, 0.8, ss), label=" curls")
    tt = ss / ss[:, -1:]
    rad = STRAND_R * 1.15 * np.clip(np.minimum(0.3 + 0.7 * smoothstep(0.0, 1.0, ss), 1.0 - 0.6 * smoothstep(0.85, 1.0, tt)), 0.25, 1.0)
    free = 0.5 * smoothstep(head.eye_z - 1.0, head.eye_z - 7.0, S[..., 2]) * smoothstep(2.0, 6.0, ss)
    H.add(S, rad, free)
    gfree = 0.5 * smoothstep(head.eye_z - 1.0, head.eye_z - 7.0, Ctr[..., 2]) * smoothstep(2.0, 6.0, s)
    H.ribbons.append(ribbons_from(Ctr, head, 1.1, sink=0.35, free=gfree))
    H.cap = dict(margin=0.3)
    H.smooth_curves = True
    log(f"curls: {len(R)} ringlets of {per} strands, {L.min():.0f}..{L.max():.0f} units long")
    return H


# ================================================================ scene -> head
def _rest_co(ob, arm):
    co, tris, _ed = FH.mesh_arrays(ob.data)
    return FH.to_rest(FH.rest_space(ob, arm), co), tris


def long_hair_rig():
    return bpy.data.objects.get("HairRig_LongWaves") or bpy.data.objects.get("Hair_Strands_Rig")


def head_arrays(arm, body):
    """Everything the Head needs, from the scene (see Head)."""
    import feminine_model_shirt_clothsim as S
    FP, tris = _rest_co(body, arm)
    FPd, rot = FH._arms_down(arm, body, FP, FH.HAIR_FIT_ARMS)
    coll_P, coll_T = [FPd], [tris]
    ears = bpy.data.objects.get("Ears_Round")
    if ears is not None:
        EP, ET = _rest_co(ears, arm)
        coll_P.append(EP)
        coll_T.append(ET + sum(len(p) for p in coll_P[:-1]))
    shirt = bpy.data.objects.get("Shirt_ClothSim")
    if shirt is not None:
        Ps, stri = _rest_co(shirt, arm)
        gn = [g.name for g in shirt.vertex_groups]
        Ws = np.zeros((len(Ps), len(gn)))
        for v in shirt.data.vertices:
            for g in v.groups:
                Ws[v.index, g.group] = g.weight
        for side, (c, n_, th) in rot.items():
            root = arm.data.bones[f"mixamorig:{side}Arm"]
            chain = {root.name} | {b.name for b in root.children_recursive}
            a = (Ws * np.array([nm in chain for nm in gn], float)).sum(1) / np.maximum(Ws.sum(1), 1e-9)
            Ps = S.rotate_about(Ps, c, n_, S.dqs_angle(a, th))
        # the cloth's faces are not all wound the same way (the collar folds
        # over): turn each to face the way the body under it faces
        bb = FH._bvh(FPd, tris)
        cen = Ps[stri].mean(1)
        fn = np.cross(Ps[stri[:, 1]] - Ps[stri[:, 0]], Ps[stri[:, 2]] - Ps[stri[:, 0]])
        flip = np.array([np.dot(f, tuple(bb.find_nearest(Vector(c_))[1])) < 0.0 for c_, f in zip(cen, fn)])
        stri = stri.copy()
        stri[flip] = stri[flip][:, ::-1]
        coll_P.append(Ps)
        coll_T.append(stri + sum(len(p) for p in coll_P[:-1]))
    Bn = arm.data.bones
    eyes = np.array([tuple(Bn["eye.L"].head_local), tuple(Bn["eye.R"].head_local)])
    x0 = float(eyes[:, 0].mean())
    if ears is not None:
        ear_c = np.array([EP[EP[:, 0] > x0].mean(0), EP[EP[:, 0] < x0].mean(0)])
    else:
        ear_c = np.array([[x0 + 4.6, 3.0, eyes[0, 2] - 1.0], [x0 - 4.6, 3.0, eyes[0, 2] - 1.0]])
    rig = long_hair_rig()
    rc, _rt, red = FH.mesh_arrays(rig.data)
    RP = FH.to_rest(FH.rest_space(rig, arm), rc)
    isdst = np.zeros(len(RP), bool)
    isdst[red[:, 1]] = True
    chain = [b.name for b in Bn if b.name.startswith("hair_")]
    return dict(coll_P=np.concatenate(coll_P), coll_T=np.concatenate(coll_T),
                body_P=FP, body_T=tris, roots=RP[~isdst], eyes=eyes, ears=ear_c,
                chain_names=np.array(chain),
                chain_a=np.array([tuple(Bn[n].head_local) for n in chain]),
                chain_b=np.array([tuple(Bn[n].tail_local) for n in chain]))


# ================================================================ into Blender
def chain_weights(head, P, free):
    """Bone weights for points P (n, 3): the head, handing over to the hair
    chains (nearest segments, as for the long hair) where `free` > 0."""
    a = head.a
    seg_a, seg_b = a["chain_a"], a["chain_b"]
    ab = seg_b - seg_a
    Wc = np.zeros((len(P), len(seg_a)))
    for i0 in range(0, len(P), 20000):
        Q = P[i0:i0 + 20000]
        t = (np.einsum('nk,bk->nb', Q, ab) - np.sum(seg_a * ab, 1)[None, :]) / np.sum(ab * ab, 1)[None, :]
        t = np.clip(t, 0.0, 1.0)
        d = np.linalg.norm(Q[:, None, :] - (seg_a[None] + t[..., None] * ab[None]), axis=2)
        Wc[i0:i0 + 20000] = np.exp(-(d / BONE_SIGMA) ** 2) + 1e-6 * (d == d.min(1, keepdims=True))
    Wc /= Wc.sum(1, keepdims=True)
    return np.concatenate([(1.0 - free)[:, None], Wc * free[:, None]], axis=1)


def prune(W):
    if W.shape[1] > MAX_INF:
        cut = np.partition(W, -MAX_INF, axis=1)[:, -MAX_INF][:, None]
        W = np.where(W >= cut, W, 0.0)
    W[W < 0.02] = 0.0
    W[W.sum(1) <= 0, 0] = 1.0
    return W / W.sum(1, keepdims=True)


def bind(ob, W, groups, arm, body):
    """Vertex groups from weights W (n, groups), an Armature modifier, parented
    to the rig in the body's space (like the long hair)."""
    for gi, gname in enumerate(groups):
        idx = np.nonzero(W[:, gi] > 0)[0]
        if not len(idx):
            continue
        vg = ob.vertex_groups.new(name=gname)
        q = np.round(W[idx, gi], 3)
        for val in np.unique(q):
            vg.add(idx[q == val].tolist(), float(val), 'REPLACE')
    md = ob.modifiers.new("Armature", 'ARMATURE')
    md.object = arm
    md.use_deform_preserve_volume = True
    ob.parent = arm
    ob.matrix_parent_inverse = arm.matrix_world.inverted() @ body.matrix_world.copy()
    ob.matrix_world = body.matrix_world.copy()


def mesh_object(name, coll, V, F=(), E=()):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(V).tolist(), [tuple(e) for e in E], [tuple(f) for f in F])
    if len(F):
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob


def _dye_node(nt, loc):
    """The Hair_Dye group node of a material (made if missing)."""
    dye = next((n for n in nt.nodes if n.type == 'GROUP' and n.node_tree
                and n.node_tree.name == DYE_GROUP), None)
    if dye is None:
        dye = nt.nodes.new("ShaderNodeGroup")
        dye.node_tree = bpy.data.node_groups[DYE_GROUP]
        dye.location = loc
    return dye


def dye_strands(mat, shade):
    """Colour a strand material from the Hair_Dye group (the colour ticked in
    HairColors): the long hair's colour ramp is replaced by the group, which is
    told where a point is along its strand by `shade`: "hair_shade" (the length
    from the root, a mesh attribute of the new styles) or "intercept" (the
    strand's own fraction: the long waves, whose ramp ran along it, so 01 Brown
    is their old colour exactly)."""
    nt = mat.node_tree
    info = next(n for n in nt.nodes if n.type == 'HAIR_INFO')
    ramp = next((n for n in nt.nodes if n.type == 'VALTORGB'), None)
    dye = _dye_node(nt, ramp.location if ramp is not None else (info.location.x + 250, info.location.y))
    if ramp is not None:
        for lk in list(ramp.outputs["Color"].links):
            nt.links.new(dye.outputs["Color"], lk.to_socket)
        nt.nodes.remove(ramp)
    nt.links.new(info.outputs["Intercept"], dye.inputs["Intercept"])
    at = next((n for n in nt.nodes if n.type == 'ATTRIBUTE' and n.attribute_name == "hair_shade"), None)
    if shade == "intercept":
        if at is not None:
            nt.nodes.remove(at)
        nt.links.new(info.outputs["Intercept"], dye.inputs["Shade"])
    else:
        if at is None:
            at = nt.nodes.new("ShaderNodeAttribute")
            at.attribute_type = 'GEOMETRY'
            at.attribute_name = "hair_shade"
            at.location = (info.location.x, info.location.y + 180)
        nt.links.new(at.outputs["Fac"], dye.inputs["Shade"])
    return mat


def strand_material(name):
    """A new style's strand material: a copy of the long hair's, dyed along
    the length from the root (hair_shade)."""
    mat = bpy.data.materials.get(f"Hair_Strands_{name}")
    if mat is not None:
        bpy.data.materials.remove(mat)
    mat = bpy.data.materials["Hair_Strands"].copy()
    mat.name = f"Hair_Strands_{name}"
    return dye_strands(mat, "hair_shade")


def base_material():
    """The underlayer and scalp cap material of every style: the long hair's
    Hair_Base, its colour the Hair_Dye group's."""
    mat = bpy.data.materials["Hair_Base"]
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    dye = _dye_node(nt, (bsdf.location.x - 300, bsdf.location.y + 200))
    nt.links.new(dye.outputs["Base"], bsdf.inputs["Base Color"])
    return mat


def dye_long_waves():
    """The long waves on the hair colours too: their own materials dyed in
    place (strands along the intercept, as their ramp was), and anything still
    on the new styles' old underlayer material (Hair_Base_Dyed, from an earlier
    run of this script) moved to Hair_Base."""
    dye_strands(bpy.data.materials["Hair_Strands"], "intercept")
    base = base_material()
    old = bpy.data.materials.get("Hair_Base_Dyed")
    if old is not None:
        for me in bpy.data.meshes:
            for i, m in enumerate(me.materials):
                if m == old:
                    me.materials[i] = base
        bpy.data.materials.remove(old)


def style_collection(key):
    name = f"Hair_{key}_{STYLES[key]}"
    root = bpy.data.collections.get(GROUP)
    if root is None:
        root = bpy.data.collections.new(GROUP)
        bpy.context.scene.collection.children.link(root)
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        root.children.link(col)
    return col


def clear_collection(col):
    for ob in list(col.objects):
        data = ob.data
        mods = [m.node_group for m in getattr(ob, "modifiers", []) if m.type == 'NODES' and m.node_group]
        bpy.data.objects.remove(ob, do_unlink=True)
        if data is not None and data.users == 0:
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Curves):
                bpy.data.hair_curves.remove(data)
        for ng in mods:
            if ng.users == 0:
                bpy.data.node_groups.remove(ng)


def build_style(key, H, head, arm, body, L_ref):
    name = STYLES[key]
    col = style_collection(key)
    clear_collection(col)
    A = FH.rest_space(body, arm)
    groups = ["mixamorig:Head"] + [str(n) for n in head.a["chain_names"]]

    # ---- strands: skinned edge chains, turned into curves by Geometry Nodes
    Ps, Es, Rs, Fs, Ss = [], [], [], [], []
    off = 0
    for S, rad, free in H.groups:
        n, k, _ = S.shape
        idx = off + np.arange(n * k).reshape(n, k)
        Es.append(np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1))
        Ps.append(S.reshape(-1, 3))
        Rs.append(rad.ravel())
        # the hand-over to the chains never jumps along a strand
        Fs.append(smooth_rows(free[..., None], 3)[..., 0].ravel())
        Ss.append((arc(S) / L_ref).ravel())
        off += n * k
    P = np.concatenate(Ps)
    W = prune(chain_weights(head, P, np.clip(np.concatenate(Fs), 0.0, 1.0)))
    rig = mesh_object(f"HairRig_{name}", col, FH.from_rest(A, P), E=np.concatenate(Es))
    me = rig.data
    me.attributes.new("hair_radius", 'FLOAT', 'POINT').data.foreach_set(
        "value", np.concatenate(Rs).astype(np.float32))
    me.attributes.new("hair_shade", 'FLOAT', 'POINT').data.foreach_set(
        "value", np.clip(np.concatenate(Ss), 0.0, 1.0).astype(np.float32))
    bind(rig, W, groups, arm, body)
    rig.hide_render = True
    rig.hide_viewport = True               # still evaluated: the curves read it
    mat = strand_material(name)
    hc = bpy.data.hair_curves.new(f"Hair_{name}")
    hc.materials.append(mat)
    hob = bpy.data.objects.new(f"Hair_{name}", hc)
    col.objects.link(hob)
    hob.parent = arm
    hob.matrix_parent_inverse = arm.matrix_world.inverted() @ body.matrix_world.copy()
    hob.matrix_world = body.matrix_world.copy()
    gmod = hob.modifiers.new("Strands", 'NODES')
    ng = FH._strand_nodes(mat, rig)
    ng.name = f"Hair_Strand_Curves_{name}"
    if H.smooth_curves:
        # plaits and curls turn tighter than their points: draw them smooth
        m2c = next(nd for nd in ng.nodes if nd.bl_idname == "GeometryNodeMeshToCurve")
        setr = next(nd for nd in ng.nodes if nd.bl_idname == "GeometryNodeSetCurveRadius")
        sst = ng.nodes.new("GeometryNodeCurveSplineType")
        sst.spline_type = 'CATMULL_ROM'
        res = ng.nodes.new("GeometryNodeSetSplineResolution")
        res.inputs["Resolution"].default_value = 3        # (12 by default: far too heavy)
        ng.links.new(m2c.outputs["Curve"], sst.inputs["Curve"])
        ng.links.new(sst.outputs["Curve"], res.inputs["Geometry"])
        ng.links.new(res.outputs["Geometry"], setr.inputs["Curve"])
        sst.location = (m2c.location.x + 110, m2c.location.y - 160)
        res.location = (m2c.location.x + 110, m2c.location.y - 320)
    gmod.node_group = ng

    # ---- underlayer
    mat_base = base_material()
    if H.ribbons:
        V = np.concatenate([r[0] for r in H.ribbons])
        offs = np.cumsum([0] + [len(r[0]) for r in H.ribbons])
        F = [tuple(int(i) + int(o) for i in f) for r, o in zip(H.ribbons, offs) for f in r[1]]
        fr = np.concatenate([r[2] for r in H.ribbons])
        rb = mesh_object(f"HairBase_{name}", col, FH.from_rest(A, V), F=F)
        rb.data.materials.append(mat_base)
        bind(rb, prune(chain_weights(head, V, np.clip(fr, 0, 1))), groups, arm, body)

    # ---- scalp cap: a shell over the scalp, thinning out at the hairline
    cv, cf = head.scalp_cap(**H.cap)
    cap = mesh_object(f"HairCap_{name}", col, FH.from_rest(A, cv), F=cf)
    cap.data.materials.append(mat_base)
    bind(cap, np.ones((len(cv), 1)), ["mixamorig:Head"], arm, body)

    # ---- extras (hair ties ...)
    for ex in H.extras:
        ob = mesh_object(f"{ex['name']}", col, FH.from_rest(A, ex["verts"]), F=ex["faces"])
        ob.data.materials.append(ex["material"]())
        bind(ob, prune(chain_weights(head, ex["verts"], np.clip(ex["free"], 0, 1))), groups, arm, body)
    log(f"{col.name}: {H.n_strands} strands ({H.n_points} points), "
        f"{sum(len(r[0]) for r in H.ribbons)} ribbon verts, {len(H.extras)} extras")
    return col


def long_hair_length():
    """Median strand length of the long hair (where its colour ramp ends)."""
    rig = long_hair_rig()
    co, _t, ed = FH.mesh_arrays(rig.data)
    seg = np.linalg.norm(co[ed[:, 1]] - co[ed[:, 0]], axis=1)
    isdst = np.zeros(len(co), bool)
    isdst[ed[:, 1]] = True
    starts = np.nonzero(~isdst)[0]
    # (the rig mesh is in the body's space, which has the rest space's units)
    per = np.add.reduceat(seg, np.searchsorted(ed[:, 0], starts))
    return float(np.median(per))


def adopt_long_hair():
    """Move the long waves (loose in the scene) into Hair_A_LongWaves."""
    col = style_collection("A")
    for old, new in OLD_NAMES.items():
        ob = bpy.data.objects.get(old) or bpy.data.objects.get(new)
        if ob is None:
            continue
        for c in list(ob.users_collection):
            if c != col:
                c.objects.unlink(ob)
        if ob.name not in col.objects:
            col.objects.link(ob)
        ob.name = new
        if ob.data.users == 1:
            ob.data.name = new
    hob = bpy.data.objects.get("Hair_LongWaves")
    if hob is not None:
        for m in hob.modifiers:
            if m.type == 'NODES' and m.node_group and not m.node_group.name.endswith("_LongWaves"):
                m.node_group.name = "Hair_Strand_Curves_LongWaves"
    return col


# ================================================================ hair colours
def color_name(key):
    return f"HairColor_{key}_{HAIR_COLORS[key]['name']}"


def color_collections():
    """HairColors inside Hairstyles, one collection per colour: tick one. They
    hold nothing; their checkboxes drive the Hair_Dye group."""
    root = bpy.data.collections[GROUP]
    cg = bpy.data.collections.get(COLOR_GROUP)
    if cg is None:
        cg = bpy.data.collections.new(COLOR_GROUP)
        root.children.link(cg)
    want = [color_name(key) for key in HAIR_COLORS]
    if [c.name for c in cg.children] != want:
        # (re)made in the table's order; colours no longer in it go
        for c in list(cg.children):
            cg.children.unlink(c)
            if c.name not in want and c.users == 0:
                bpy.data.collections.remove(c)
        for nm in want:
            cg.children.link(bpy.data.collections.get(nm) or bpy.data.collections.new(nm))
    return cg


def _mix(nt, dtype, loc):
    """A Mix node: (node, factor, A, B, result) for 'FLOAT' or 'RGBA'."""
    m = nt.nodes.new("ShaderNodeMix")
    m.data_type = dtype
    m.clamp_factor = True
    m.location = loc
    kind = 'RGBA' if dtype == 'RGBA' else 'VALUE'
    a = next(x for x in m.inputs if x.name == "A" and x.type == kind)
    b = next(x for x in m.inputs if x.name == "B" and x.type == kind)
    r = next(x for x in m.outputs if x.name == "Result" and x.type == kind)
    return m, m.inputs["Factor"], a, b, r


def dye_group():
    """The Hair_Dye shader group: strand colour along a strand (root -> middle
    -> end) and the underlayer colour, of the colour ticked in HairColors
    (drivers on the colour collections' checkboxes, as for the lipstick).
    Rebuilt in place, so the materials that use it keep it."""
    g = bpy.data.node_groups.get(DYE_GROUP)
    if g is None:
        g = bpy.data.node_groups.new(DYE_GROUP, 'ShaderNodeTree')
    g.animation_data_clear()
    g.nodes.clear()
    have = {(it.in_out, it.name) for it in g.interface.items_tree if it.item_type == 'SOCKET'}
    for io, nm, typ in (("INPUT", "Shade", "NodeSocketFloat"), ("INPUT", "Intercept", "NodeSocketFloat"),
                        ("OUTPUT", "Color", "NodeSocketColor"), ("OUTPUT", "Base", "NodeSocketColor")):
        if (io, nm) not in have:
            g.interface.new_socket(nm, in_out=io, socket_type=typ)
    N, L = g.nodes, g.links
    gi = N.new("NodeGroupInput")
    gi.location = (-900, 0)
    go = N.new("NodeGroupOutput")
    go.location = (700, 0)
    rgb = {}
    for i, part in enumerate(("root", "mid", "tip", "base")):
        nd = N.new("ShaderNodeRGB")
        nd.name = nd.label = f"Dye_{part}"
        nd.location = (-650, 300 - i * 200)
        rgb[part] = nd
    val = {}
    for i, part in enumerate(("at", "ombre")):
        nd = N.new("ShaderNodeValue")
        nd.name = nd.label = f"Dye_{part}"
        nd.location = (-650, -520 - i * 120)
        val[part] = nd
    # where along the strand: length from the root, or the strand's own fraction
    _m, f, a, b, t = _mix(g, 'FLOAT', (-400, -300))
    L.new(val["ombre"].outputs[0], f)
    L.new(gi.outputs["Shade"], a)
    L.new(gi.outputs["Intercept"], b)
    r1 = N.new("ShaderNodeMapRange")
    r1.location = (-200, -200)
    L.new(t, r1.inputs["Value"])
    L.new(val["at"].outputs[0], r1.inputs["From Max"])
    r2 = N.new("ShaderNodeMapRange")
    r2.location = (-200, -450)
    L.new(t, r2.inputs["Value"])
    L.new(val["at"].outputs[0], r2.inputs["From Min"])
    _m, f1, a1, b1, c1 = _mix(g, 'RGBA', (100, 200))
    L.new(r1.outputs["Result"], f1)
    L.new(rgb["root"].outputs[0], a1)
    L.new(rgb["mid"].outputs[0], b1)
    _m, f2, a2, b2, c2 = _mix(g, 'RGBA', (350, 100))
    L.new(r2.outputs["Result"], f2)
    L.new(c1, a2)
    L.new(rgb["tip"].outputs[0], b2)
    L.new(c2, go.inputs["Color"])
    L.new(rgb["base"].outputs[0], go.inputs["Base"])
    # drivers: each value is the sum over the colours of (its value if ticked)
    sc = bpy.context.scene
    vl = bpy.context.view_layer.name

    def drive(sock, idx, vals):
        fc = sock.driver_add("default_value", idx) if idx is not None else sock.driver_add("default_value")
        d = fc.driver
        d.type = 'SCRIPTED'
        for key in HAIR_COLORS:
            var = d.variables.new()
            var.name = f"c{key}"
            var.type = 'SINGLE_PROP'
            var.targets[0].id_type = 'SCENE'
            var.targets[0].id = sc
            var.targets[0].data_path = (f'view_layers["{vl}"].layer_collection.children["{GROUP}"]'
                                        f'.children["{COLOR_GROUP}"].children["{color_name(key)}"].exclude')
        d.expression = " + ".join(f"{v:.4f}*(1-c{k})" for k, v in vals.items() if v != 0.0) or "0"

    for part, nd in rgb.items():
        for ch in range(3):
            drive(nd.outputs[0], ch, {k: c[part][ch] for k, c in HAIR_COLORS.items()})
    for part, nd in val.items():
        drive(nd.outputs[0], None, {k: c[part] for k, c in HAIR_COLORS.items()})
    return g


# ============================================================ switching styles
SWITCH_TEXT = '''"""Pick the face and the hair: run this script, or call set_face_variant(kind, key).

  eyes        A Hazel      B IceBlue   C AmberSlit
  mouth       A Full       B Wide      C Heart
  nose        A Straight   B Button    C Aquiline
  ears        A Round      B Pointed   C Elven
  brows       A Arched     B Soft      C Thin
  makeup      A Noir       B Rose      C Plum
  hair        A LongWaves  B Bob       C Ponytail   D Pixie   E Braids   F Curls
  hair_color  (every style)
              natural:  01 Brown      02 Black      03 Auburn      04 Copper
                        05 HoneyBlonde
              dyed:     06 Platinum   07 CherryRed  08 Pink        09 ElectricBlue
                        10 VioletOmbre (dark roots, violet ends)
              green:    11 Emerald    12 Mint       13 GreenOmbre (dark roots, green ends)

Ticking a variant's collection in the Outliner (and unticking the others in
its group) does the same: the lipstick follows the makeup collection, the hair
colour the HairColors collection (inside Hairstyles).
"""
import bpy

KINDS = {"eyes": "Eyes", "mouth": "Mouths", "nose": "Noses", "ears": "Ears",
         "brows": "Eyebrows", "makeup": "Makeup", "hair": "Hairstyles", "hair_color": "HairColors"}


def find(lc, coll):
    if lc.collection == coll:
        return lc
    for ch in lc.children:
        hit = find(ch, coll)
        if hit is not None:
            return hit
    return None


def set_face_variant(kind, key):
    root = bpy.data.collections[KINDS[kind]]
    for vl in bpy.context.scene.view_layers:
        for lc in find(vl.layer_collection, root).children:
            parts = lc.collection.name.split("_")
            if len(parts) < 3:
                continue                          # (HairColors, inside Hairstyles)
            lc.exclude = parts[1] != key
            lc.collection.hide_render = False
            lc.collection.hide_viewport = False


LOOK = dict(eyes="A", mouth="A", nose="A", ears="A", brows="A", makeup="A", hair="A", hair_color="01")
for kind_, key_ in LOOK.items():
    set_face_variant(kind_, key_)
'''


def _layer_coll(lc, coll):
    """The layer collection of `coll` under lc (any depth)."""
    if lc.collection == coll:
        return lc
    for ch in lc.children:
        hit = _layer_coll(ch, coll)
        if hit is not None:
            return hit
    return None


def _tick(group, prefix, key):
    """Tick the one collection of `group` named <prefix>_<key>_..., untick the others."""
    root = bpy.data.collections[group]
    for vl in bpy.context.scene.view_layers:
        lroot = _layer_coll(vl.layer_collection, root)
        for lc in lroot.children:
            parts = lc.collection.name.split("_")
            if parts[0] != prefix or len(parts) < 3:
                continue
            lc.exclude = parts[1] != key
            lc.collection.hide_render = False
            lc.collection.hide_viewport = False


def set_style(key):
    """Show one hair style (the Outliner checkbox of its collection)."""
    _tick(GROUP, "Hair", key)


def set_color(key):
    """Colour the hair (the Outliner checkbox of a HairColors collection)."""
    _tick(COLOR_GROUP, "HairColor", key)


STYLE_FUNCS = {"B": style_bob, "C": style_ponytail, "D": style_pixie, "E": style_braids, "F": style_curls,
               "G": style_crew, "H": style_side_part, "I": style_undercut, "J": style_beanie_long,
               "K": style_beanie_short}


def main():
    t0 = time.time()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    paths = [a for a in argv if "=" not in a]
    out_path = os.path.abspath(paths[0]) if paths else bpy.data.filepath
    keys = [k.strip() for k in opts.get("styles", ",".join(STYLE_FUNCS)).split(",") if k.strip()]
    arm = bpy.data.objects[B.ARM_NAME]
    body = bpy.data.objects[B.MESH_NAME]
    if long_hair_rig() is None:
        raise RuntimeError("no long hair (Hair_Strands_Rig): run feminine_model_face_hair_pants.py first")
    sc = bpy.context.scene
    frame0 = sc.frame_current
    adopt_long_hair()
    for key in ["A"] + keys:                  # (the style collections first, in order)
        style_collection(key)
    color_collections()
    dye_group()
    dye_long_waves()
    head = Head(head_arrays(arm, body))
    L_ref = long_hair_length()
    log(f"hair: skull centre {np.round(head.C, 2)}, long hair strands {L_ref:.1f} units")
    for key in keys:
        t1 = time.time()
        H = STYLE_FUNCS[key](head, np.random.default_rng(1000 + ord(key)))
        build_style(key, H, head, arm, body, L_ref)
        log(f"{STYLES[key]}: {time.time() - t1:.0f} s")
    set_style(opts.get("show", "A"))
    set_color(opts.get("color", "01"))
    txt = bpy.data.texts.get("face_variants.py") or bpy.data.texts.new("face_variants.py")
    txt.from_string(SWITCH_TEXT)
    sc.frame_set(frame0)
    bpy.ops.wm.save_as_mainfile(filepath=out_path, compress=True)
    log(f"saved {out_path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
    print("=== DONE ===")
