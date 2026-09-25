"""
A clean, symmetrical face for the feminine jump model, with a mouth that opens.

The Tripo face is a lopsided triangle soup: the eyes sit ~0.3 units off centre
and at different heights, the brows are raised strips of different shapes, and
the nose, cheeks and mouth are lumpy. This replaces the front of the face
(hairline to just above the chin) with new, clean geometry stitched into the
body mesh:

  * SURFACE   the old face, its two halves averaged about the face's midline
              (x = FACE_X0), the eye / brow / mouth-slit areas bridged with a
              smooth membrane and the whole smoothed (lightly round the nose,
              mouth and eyes, strongly over the cheeks and forehead) - no bumps,
              no edges - with soft nostril dimples.
  * TOPOLOGY  mirror-symmetric: edge loops round each eye (the eyelids, laid
              onto the eyeballs) and round the mouth, an even triangle grid
              between them (made on the character's left half and mirrored).
              Round it, a seam band joins it to the body where the old face
              (and the old mouth bag and eye sockets behind it) was cut out:
              faired in 3D (thin-plate) so it meets both sides smoothly, and
              the old skin round it (chin, jaw, temples) smoothed along its
              normals. One mesh, one skin weight set.
  * MOUTH     the lips meet along a real slit (the upper and lower lip edges
              are separate vertices), roll inwards into a mouth pocket
              ("Mouth_Inside" material), and the lower lip, chin and jaw are
              weighted to a new "jaw" bone under mixamorig:Head - rotate it
              about its local X axis (positive = open) to open the mouth.
  * EYES      the eye openings, eyeballs and eye bones are the character's
              left eye and its mirror image; the eye variants are rebuilt on
              the new eyeballs, and the old "Eyelids" object is removed (the
              lids are part of the face now).
  * TEXTURE   the face gets its own textures ("Face_Skin" material, images in
              face_textures/, packed): the old face texture seen from the
              front with the character's left half mirrored onto the right, so
              brows, liner, nose and lips match; the lips repainted as clean
              lipstick on the new lip shape (the old mouth had teeth painted
              on it).

Usage (edits the file in place unless another output path is given):
  blender -b feminine_model_jump_shirt_clothsim.blend --factory-startup \\
      --python feminine_model_face_rebuild.py -- feminine_model_jump_shirt_clothsim.blend

Runs once, on the file made by feminine_model_eyes.py (it needs that step's
Eyelids object and eye bones). Spaces: the rig's bone REST space (Z up, +X the
character's left, -Y forward); the face is worked out in a cylindrical frame
round a vertical axis behind it: u = arc length round the axis, z, r = distance
from the axis.
"""

import bpy
import bmesh
import math
import os
import sys
import time
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feminine_model_jump_build as B            # noqa: E402
import feminine_model_face_hair_pants as FH      # noqa: E402
import feminine_model_eyes as E                  # noqa: E402

log = B.log
smoothstep = FH.smoothstep
HERE = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(HERE, "face_textures")

# ---- the face frame: a vertical axis behind the face; u = arc length round it
FACE_X0 = -0.28            # the face's midline (between the painted eyes / nose)
AXIS_Y = 2.5
R0 = 6.0
# the patch outline, (u, z) for the character's left half (mirrored for the right)
OUTLINE = [(0.0, 46.45), (2.4, 46.40), (3.8, 46.20), (4.8, 45.80), (5.5, 45.0), (5.9, 44.0),
           (6.1, 43.0), (6.1, 42.0), (6.0, 41.2), (5.8, 40.6), (5.5, 40.1), (5.1, 39.55),
           (4.6, 39.1), (4.0, 38.7), (3.4, 38.35), (2.8, 38.0), (2.2, 37.65), (1.5, 37.3),
           (0.8, 37.08), (0.0, 37.02)]
#   (the chin and the jaw's edge stay the old skin: where the skin turns under
#   the jaw the rays run along it and give no depth)
TEX_U = (-6.4, 6.4)        # the face texture covers this (u, z) window
TEX_Z = (36.3, 46.7)
TEX_N = 1024
GEO_H = 0.05               # the surface is worked out on a grid this fine
SMOOTH = 0.30              # Gaussian smoothing of the face surface (units) round the
SMOOTH_BROAD = 0.70        # nose, mouth and eyes; of the broad parts (cheeks, forehead)
BORDER = 0.70              # the new face blends back to the old one over this band
CUT_SKIN = 1.2             # old skin this far behind the face is cut away with it
GRID_H = 0.15              # the new face mesh's triangle grid
SEAM_INSET = 0.30          # the symmetric grid ends this far inside the outline
SEAM_SMOOTH = 0.40         # ...where it has blended into the old face, smoothed this much
FAIR_IN = 0.50             # the seam band and this much of the grid's edge are faired
SURROUND = 1.6             # the old skin this far round the seam is smoothed (Taubin,
SURROUND_ITERS = 40        # along the normals only)

# mouth: the lip line (slit), its corners, the lips (measured off the texture)
MOUTH_Z = 38.62
MOUTH_W = 1.63
MOUTH_SEGS = 64            # a multiple of 4: vertices on the midline top and bottom
MOUTH_RINGS = ((0.0, 0.0), (0.03, 0.05), (0.07, 0.12), (0.12, 0.21), (0.18, 0.31),
               (0.26, 0.43), (0.36, 0.56), (0.48, 0.70), (0.62, 0.83), (0.76, 0.95))
#   (extra half-width, half-height) of each edge loop round the slit, outwards
MOUTH_CREASE = (-0.07, -0.035, -0.012)   # the lip line sits in a slight groove
MOUTH_POCKET = ((0.06, 0.04, 0.03), (0.18, 0.12, 0.06), (0.45, 0.30, 0.12), (0.85, 0.44, 0.20),
                (1.35, 0.50, 0.30), (1.85, 0.42, 0.42), (2.15, 0.22, 0.55))
#   (depth, half-height, narrowing) of each loop of the mouth pocket, inwards
SLIT_BAND = 0.26           # the old open slit is bridged over this half-height
LIP_UP, LIP_LO = 0.47, 0.76        # lip heights over / under the slit at the centre
LIP_BULGE = (0.10, 0.13)           # the lips stand this far out of the face

# eyes (from feminine_model_eyes.EYES[EYE_SRC], mirrored), lids
EYE_SRC = "L"
EYE_REACH = (0.72, 0.55, 0.72, 0.42)     # lids reach past the opening: up, down, temple, nose
EYE_RINGS = (-0.06, 0.0, 0.05, 0.12, 0.22, 0.35, 0.5, 0.68, 0.86, 1.0)
EYE_SEGS = 72
LID_GAP, LID_BLEND, LID_LIP_BACK = 0.012, 0.55, 0.07
FACE_CLEAR = 0.04
EYE_HOLE = 0.8             # the old eyes / lash rings are bridged this far round the openings
BROW_ZONE = (0.6, 5.0, 43.3, 45.4)   # |u| range, z range of the brows (bridged)
NOSTRIL = (0.52, 39.96, 0.15, 0.10)  # |u|, z, size, depth of the nostril dimples

# jaw: the hinge (in front of the ears) and the chin
JAW_HINGE = (FACE_X0, 1.0, 40.2)
JAW_TIP = (FACE_X0, -3.2, 36.4)
JAW_SIDE = (3.5, 7.5)      # |u|: the jaw's pull fades towards the ears
JAW_NECK = (-1.0, 1.0)     # y: ...and towards the throat


# ================================================================ frame
def uz_to_xyz(u, z, r):
    th = np.asarray(u, float) / R0
    r = np.asarray(r, float)
    return np.stack([FACE_X0 + r * np.sin(th), AXIS_Y - r * np.cos(th), np.asarray(z, float) + 0 * th], -1)


def xyz_to_uzr(P):
    dx, dy = P[..., 0] - FACE_X0, P[..., 1] - AXIS_Y
    return np.arctan2(dx, -dy) * R0, P[..., 2], np.hypot(dx, dy)


def outline_poly():
    half = np.array(OUTLINE)
    return np.concatenate([half, half[::-1][1:-1] * [-1, 1]])


def inside(poly, pts):
    """Even-odd point in polygon, (n, 2) points."""
    out = np.zeros(len(pts), bool)
    a, b = poly, np.roll(poly, -1, axis=0)
    ax, az, bx, bz = a[:, 0][None], a[:, 1][None], b[:, 0][None], b[:, 1][None]
    dz = np.where(bz - az == 0, 1e-12, bz - az)
    for i in range(0, len(pts), 20000):
        x, z = pts[i:i + 20000, 0][:, None], pts[i:i + 20000, 1][:, None]
        cross = ((az > z) != (bz > z)) & (x < (bx - ax) * (z - az) / dz + ax)
        out[i:i + 20000] = cross.sum(1) % 2 == 1
    return out


def dist_to_poly(poly, pts, closed=True):
    a = poly if closed else poly[:-1]
    b = np.roll(poly, -1, axis=0) if closed else poly[1:]
    ab = b - a
    den = np.maximum(np.sum(ab * ab, 1), 1e-18)[None]
    out = np.full(len(pts), np.inf)
    for i in range(0, len(pts), 8000):
        p = pts[i:i + 8000]
        t = np.clip((np.einsum('nk,sk->ns', p, ab) - np.sum(a * ab, 1)[None]) / den, 0, 1)
        q = a[None] + t[..., None] * ab[None]
        out[i:i + 8000] = np.sqrt(np.min(np.sum((p[:, None] - q) ** 2, 2), 1))
    return out


def signed_area(poly):
    x, z = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z))


def resample(chain, n):
    """n + 1 evenly spaced points along an open polyline (ends kept)."""
    seg = np.linalg.norm(np.diff(chain, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], n + 1)
    return np.stack([np.interp(t, s, chain[:, 0]), np.interp(t, s, chain[:, 1])], 1)


# ================================================================ sampling
class OldFace:
    """The old face as seen along the radial rays: depth, texture coordinates."""

    def __init__(self, arm, objs):
        P, T, TUV = [], [], []
        off = 0
        for ob in objs:
            me = ob.data
            A = FH.rest_space(ob, arm)
            co, tris, _ = FH.mesh_arrays(me)
            tl = np.empty(len(me.loop_triangles) * 3, np.int32)
            me.loop_triangles.foreach_get("loops", tl)
            uv = np.empty(len(me.uv_layers["UVMap"].data) * 2, np.float32)
            me.uv_layers["UVMap"].data.foreach_get("uv", uv)
            P.append(FH.to_rest(A, co))
            T.append(tris + off)
            TUV.append(uv.reshape(-1, 2)[tl].reshape(-1, 3, 2))
            off += len(co)
        self.P, self.T, self.TUV = np.concatenate(P), np.concatenate(T), np.concatenate(TUV)
        self.bvh = BVHTree.FromPolygons([tuple(p) for p in self.P], [tuple(t) for t in self.T],
                                        all_triangles=True)

    def cast(self, U, Z):
        """Rays from the axis outwards at every (u, z) of the grid (Z rows, U cols):
        radius of the outermost surface, its texture coordinates, hit mask."""
        n = len(U) * len(Z)
        fi = np.full(n, -1, np.int64)
        loc = np.zeros((n, 3))
        k = 0
        sn, cs = np.sin(np.asarray(U) / R0), np.cos(np.asarray(U) / R0)
        dirs = [Vector((s_, -c_, 0.0)) for s_, c_ in zip(sn, cs)]
        cast = self.bvh.ray_cast
        for z in Z:
            o = Vector((FACE_X0, AXIS_Y, float(z)))
            for d in dirs:
                hit = cast(o + d * 30.0, -d, 30.0)
                if hit[0] is not None:
                    fi[k] = hit[2]
                    loc[k] = hit[0]
                k += 1
        _u, _z, r = xyz_to_uzr(loc)
        r = np.where(fi >= 0, r, np.nan).reshape(len(Z), len(U))
        f = np.maximum(fi, 0)
        a, b, c = self.P[self.T[f, 0]], self.P[self.T[f, 1]], self.P[self.T[f, 2]]
        v0, v1, v2 = b - a, c - a, loc - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-14, 1e-14, d00 * d11 - d01 * d01)
        bv = (d11 * d20 - d01 * d21) / den
        bw = (d00 * d21 - d01 * d20) / den
        W = np.stack([1 - bv - bw, bv, bw], 1)
        uv = np.einsum('nk,nkd->nd', W, self.TUV[f]).reshape(len(Z), len(U), 2)
        return r, uv, (fi >= 0).reshape(len(Z), len(U))


def _img_array(name):
    img = bpy.data.images[name]
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)


def _sample(img, uv):
    h, w = img.shape[:2]
    x = np.clip(uv[..., 0] * w - 0.5, 0, w - 1.001)
    y = np.clip(uv[..., 1] * h - 0.5, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    tx, ty = (x - x0)[..., None], (y - y0)[..., None]
    return (img[y0, x0] * (1 - tx) * (1 - ty) + img[y0, x0 + 1] * tx * (1 - ty)
            + img[y0 + 1, x0] * (1 - tx) * ty + img[y0 + 1, x0 + 1] * tx * ty)


# ================================================================ the surface
def _gauss(G, sigma_cells):
    k = int(3 * sigma_cells) + 1
    x = np.arange(-k, k + 1)
    w = np.exp(-0.5 * (x / sigma_cells) ** 2)
    w /= w.sum()
    P = np.pad(G, k, mode="edge")
    P = sum(w[i] * P[:, i:i + G.shape[1]] for i in range(len(w)))
    P = sum(w[i] * P[i:i + G.shape[0], :] for i in range(len(w)))
    return P


def _membrane(G, hole, iters=6000):
    """Laplace fill of the hole cells (Jacobi, from a row-wise first guess)."""
    out = G.copy()
    for j in range(G.shape[0]):
        row = out[j]
        ok = ~hole[j] & ~np.isnan(row)
        if ok.sum() >= 2 and hole[j].any():
            row[hole[j]] = np.interp(np.nonzero(hole[j])[0], np.nonzero(ok)[0], row[ok])
    for _ in range(iters):
        nb = 0.25 * (np.roll(out, 1, 0) + np.roll(out, -1, 0) + np.roll(out, 1, 1) + np.roll(out, -1, 1))
        out = np.where(hole, nb, out)
    return out


class Surface:
    """r(u, z) of the old face and of the clean one (symmetric, bridged, smoothed)."""

    def __init__(self, old):
        h = GEO_H
        nu = int(round((TEX_U[1] - TEX_U[0]) / h)) + 1
        self.U = np.linspace(TEX_U[0], TEX_U[1], nu)        # symmetric about 0
        self.Z = np.arange(TEX_Z[0], TEX_Z[1] + 1e-6, h)
        r, _uv, _ok = old.cast(self.U, self.Z)
        self.raw = r
        self.r_old = np.where(np.isnan(r), np.nanmean(r), r)
        self.r_old_s = _gauss(self.r_old, SEAM_SMOOTH / GEO_H)
        self.sm = None

    def _grid(self, G, u, z):
        return FH._bilinear(G, (np.asarray(z, float) - self.Z[0]) / GEO_H,
                            (np.asarray(u, float) - self.U[0]) / GEO_H)

    def old(self, u, z):
        return self._grid(self.r_old, u, z)

    def smooth(self, u, z):
        return self._grid(self.sm, u, z)

    def build(self, eye_polys):
        r = self.raw
        UU, ZZ = np.meshgrid(self.U, self.Z)
        pts = np.stack([UU.ravel(), ZZ.ravel()], 1)
        hole = np.zeros(r.shape, bool)
        for poly in eye_polys:                   # eyes and their lash rings (old and new)
            hole |= ((dist_to_poly(poly, pts) < EYE_HOLE) | inside(poly, pts)).reshape(r.shape)
        u0, u1, z0, z1 = BROW_ZONE
        hole |= (np.abs(UU) > u0) & (np.abs(UU) < u1) & (ZZ > z0) & (ZZ < z1)
        hole |= (np.abs(UU) < MOUTH_W + 0.25) & (np.abs(ZZ - MOUTH_Z) < SLIT_BAND)
        hole = hole | hole[:, ::-1]
        # the two halves averaged (both sides of the old face count)
        r_sym = 0.5 * (r + r[:, ::-1])
        r_sym = np.where(np.isnan(r_sym), np.nanmean(r_sym), r_sym)
        mem = _membrane(r_sym, hole)
        feat = (np.abs(UU) < 1.5) & (ZZ > 39.3) & (ZZ < 43.8)                  # nose
        feat |= (np.abs(UU) < MOUTH_W + 1.1) & (ZZ > 37.2) & (ZZ < 39.9)       # mouth
        for poly in eye_polys[:2]:                                              # eyes
            feat |= (dist_to_poly(poly, pts) < 1.0).reshape(r.shape) | inside(poly, pts).reshape(r.shape)
        wf = _gauss(feat.astype(float), 0.5 / GEO_H)
        wf = np.maximum(wf, wf[:, ::-1])
        self.sm = _gauss(mem, SMOOTH / GEO_H) * wf + _gauss(mem, SMOOTH_BROAD / GEO_H) * (1 - wf)
        nu_, nz_, ns_, nd_ = NOSTRIL
        for sgn in (-1, 1):
            self.sm -= nd_ * np.exp(-((UU - sgn * nu_) ** 2 + (ZZ - nz_) ** 2) / (2 * ns_ ** 2))
        log(f"face surface: {r.shape[1]} x {r.shape[0]} samples, {int(hole.sum())} bridged "
            f"(eyes, brows, mouth slit), smoothed over {SMOOTH} (features) to {SMOOTH_BROAD} units")

    def blended(self, u, z, d_edge):
        """The clean face, turning into the (lightly smoothed) old one over BORDER
        towards the edge of the symmetric grid."""
        w = smoothstep(0.0, BORDER, d_edge)
        return self.smooth(u, z) * w + self._grid(self.r_old_s, u, z) * (1.0 - w)


def x_to_u(x, z, r_of):
    """Frontal x -> u on a surface r(u, z) (a few fixed-point steps)."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    u = R0 * np.arcsin(np.clip((x - FACE_X0) / 6.0, -1, 1))
    for _ in range(6):
        u = R0 * np.arcsin(np.clip((x - FACE_X0) / r_of(u, z), -1, 1))
    return u


def eye_openings_uz(r_of):
    """The source eye's opening in (u, z) (u > 0) and its mirror image; plus the
    old other eye (its lash ring must be bridged too)."""
    src = E.opening(E.EYES[EYE_SRC])
    u = x_to_u(src[:, 0], src[:, 1], r_of)
    if u.mean() < 0:
        u = -u
    L = np.stack([u, src[:, 1]], 1)
    other = "R" if EYE_SRC == "L" else "L"
    oth = E.opening(E.EYES[other])
    O = np.stack([x_to_u(oth[:, 0], oth[:, 1], r_of), oth[:, 1]], 1)
    return L, L * [-1, 1], O


# ================================================================ eyes
def lid_reach(psi):
    """How far the lids reach past the opening, by direction (u > 0 eye)."""
    up, down, out_, in_ = EYE_REACH
    cu, co = np.cos(psi - np.pi / 2), np.cos(psi)       # 1 straight up / towards the temple
    horiz = np.where(co > 0, out_, in_)
    vert = np.where(cu > 0, up, down)
    w = np.abs(cu) ** 1.5 / (np.abs(cu) ** 1.5 + np.abs(co) ** 1.5 + 1e-9)
    return horiz * (1 - w) + vert * w


def ball_r(u, z, c, R):
    """Radius (face frame) where the ray at (u, z) meets the eyeball's front (with
    the cornea); where it misses the ball, its closest approach."""
    th = np.asarray(u, float) / R0
    d = np.stack([np.sin(th), -np.cos(th), 0 * th], -1)
    o = np.stack([FACE_X0 + 0 * th, AXIS_Y + 0 * th, np.asarray(z, float) + 0 * th], -1)
    oc = o - c
    b = (oc * d).sum(-1)
    disc = b * b - ((oc * oc).sum(-1) - R * R)
    t = np.where(disc >= 0, -b + np.sqrt(np.clip(disc, 0, None)), -b)
    p = o + t[..., None] * d
    gaze = np.arccos(np.clip((c[1] - p[..., 1]) / R, -1, 1))
    return t + np.where(disc >= 0, R * E.cornea(gaze), 0.0)


def fit_eyes(S, L_uz):
    """Eyeball radius and centres: the source eye's iris centre on the gaze axis,
    its lid margin on the ball, the face round the lids clear of it; the other
    eye its mirror image."""
    sh = E.EYES[EYE_SRC]
    R = E.EYE_R_SCALE * 0.5 * float(np.linalg.norm(np.subtract(sh["outer"], sh["inner"])))
    cx, cz = sh["iris"]
    M = np.concatenate([E.lid_curve(sh, "upper"), E.lid_curve(sh, "lower")[1:-1]])
    uM = np.abs(x_to_u(M[:, 0], M[:, 1], S.smooth))
    PM = uz_to_xyz(uM, M[:, 1], S.smooth(uM, M[:, 1]))
    rr = (PM[:, 0] - cx) ** 2 + (PM[:, 2] - cz) ** 2
    inm = rr < R * R * 0.98
    cy = float(np.mean(PM[inm, 1] + np.sqrt(R * R - rr[inm])))
    cap = L_uz.mean(0)
    psi = np.linspace(-np.pi, np.pi, EYE_SEGS, endpoint=False)
    ro, reach = E._polar(L_uz, cap, psi), lid_reach(psi)
    ring = np.concatenate([cap[None] + np.stack([np.cos(psi), np.sin(psi)], 1) * (ro + t * reach)[:, None]
                           for t in (0.6, 0.8, 1.0)])
    Pr = uz_to_xyz(ring[:, 0], ring[:, 1], S.smooth(ring[:, 0], ring[:, 1]))
    rq = (Pr[:, 0] - cx) ** 2 + (Pr[:, 2] - cz) ** 2
    inr = rq < R * R
    pushed = 0.0
    if inr.any():
        th = np.arcsin(np.sqrt(rq[inr]) / R)
        need = float((Pr[inr, 1] + FACE_CLEAR + np.sqrt(R * R - rq[inr]) * (1 + E.cornea(th))).max())
        pushed = max(0.0, need - cy)
        cy = max(cy, need)
    cL = np.array([cx, cy, cz])
    cR = np.array([2 * FACE_X0 - cx, cy, cz])
    log(f"eyeballs: radius {R:.2f}, centres ({cL[0]:.2f}, {cy:.2f}, {cz:.2f}) and "
        f"({cR[0]:.2f}, {cy:.2f}, {cz:.2f}) - mirror images about x = {FACE_X0}; pushed back {pushed:.2f}")
    return {EYE_SRC: (cL, R), ("R" if EYE_SRC == "L" else "L"): (cR, R)}, cL, R


def eye_rings(S, L_uz, c, R):
    """(u, z) and r of the lid rings round the source eye; ring 0 is the lid's
    inner lip, tucked behind the eyeball; the last ring is the face."""
    cap = L_uz.mean(0)
    psi = np.linspace(-np.pi, np.pi, EYE_SEGS, endpoint=False)
    r_open, reach = E._polar(L_uz, cap, psi), lid_reach(psi)
    s = np.array(EYE_RINGS)[:, None]
    UZ = cap[None, None] + np.stack([np.cos(psi), np.sin(psi)], 1)[None] * (r_open + s * reach)[..., None]
    r_eye = ball_r(UZ[..., 0], UZ[..., 1], c, R)
    r_face = S.smooth(UZ[..., 0], UZ[..., 1])
    w = smoothstep(0.0, LID_BLEND, s)
    r = (r_eye + LID_GAP) * (1 - w) + r_face * w
    r = np.where(s < LID_BLEND, np.maximum(r, r_eye + LID_GAP * (1 + 3 * np.clip(s, 0, 1))), r)
    r = np.where(s < 0, r_eye - LID_LIP_BACK, r)
    return UZ, r


# ================================================================ mouth
def lip_heights(u):
    t = np.clip(1.0 - (np.asarray(u, float) / MOUTH_W) ** 2, 0.0, None)
    bow = 0.04 * np.exp(-(np.asarray(u, float) / 0.16) ** 2)        # the cupid's bow
    return LIP_UP * t ** 0.8 - bow * t, LIP_LO * t ** 0.9


def lip_bulge(u, z):
    up, lo = lip_heights(u)
    dz = np.asarray(z, float) - MOUTH_Z
    t = np.where(dz >= 0, dz / np.maximum(up, 1e-6), -dz / np.maximum(lo, 1e-6))
    amp = np.where(dz >= 0, LIP_BULGE[0], LIP_BULGE[1]) * np.clip(1 - (np.asarray(u, float) / MOUTH_W) ** 2, 0, 1)
    return amp * np.where(t < 1, np.sin(np.pi * np.clip(t, 0, 1)) ** 2, 0.0)


def mouth_rings(S):
    """Edge loops round the slit (outwards) and of the mouth pocket (inwards):
    (u, z), r per loop; phi = 0 at the character's left corner, counter-clockwise."""
    phi = 2 * np.pi * np.arange(MOUTH_SEGS) / MOUTH_SEGS
    cs, sn = np.cos(phi), np.sin(phi)
    q = MOUTH_SEGS // 4
    cs[[q, 3 * q]] = 0.0
    sn[[0, 2 * q]] = 0.0
    rings = []
    for k, (a, b) in enumerate(MOUTH_RINGS):
        u, z = (MOUTH_W + a) * cs, MOUTH_Z + b * sn
        crease = MOUTH_CREASE[k] if k < len(MOUTH_CREASE) else 0.0
        rings.append((np.stack([u, z], 1), S.smooth(u, z) + lip_bulge(u, z) + crease))
    pocket = []
    for d, hh, nn in MOUTH_POCKET:
        u, z = (MOUTH_W - nn) * cs, MOUTH_Z + hh * sn
        pocket.append((np.stack([u, z], 1), S.smooth(u, MOUTH_Z) + MOUTH_CREASE[0] - d))
    d_end = MOUTH_POCKET[-1][0] + 0.12
    cap = (np.array([0.0, MOUTH_Z]), float(S.smooth(0.0, MOUTH_Z)) + MOUTH_CREASE[0] - d_end)
    return phi, rings, pocket, cap


# ================================================================ the jaw
def jaw_amount(u, z, y):
    """How much of a point's head weight goes to the jaw: all of it below the lip
    line, none above; softer past the mouth corners, fading to the ears and the
    throat."""
    au = np.abs(u)
    delta = 0.05 + 0.55 * smoothstep(MOUTH_W - 0.2, MOUTH_W + 1.5, au)
    J = smoothstep(-delta, delta, MOUTH_Z - np.asarray(z, float))
    J = J * (1.0 - smoothstep(JAW_SIDE[0], JAW_SIDE[1], au))
    J = J * (1.0 - smoothstep(JAW_NECK[0], JAW_NECK[1], y))
    return J * smoothstep(34.5, 35.5, z)


def add_jaw_bone(arm):
    bpy.context.view_layer.objects.active = arm
    for o in bpy.context.view_layer.objects:
        o.select_set(o == arm)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.data.edit_bones
    b = eb.get("jaw") or eb.new("jaw")
    b.head, b.tail = Vector(JAW_HINGE), Vector(JAW_TIP)
    d = (b.tail - b.head).normalized()
    b.align_roll(Vector((1.0, 0.0, 0.0)).cross(d))     # local X = +X: rotating +X opens
    b.parent = eb["mixamorig:Head"]
    b.use_connect = False
    b.use_deform = True
    bpy.ops.object.mode_set(mode='OBJECT')
    log("jaw bone: 'jaw' under mixamorig:Head (rotate +X to open the mouth)")


# ================================================================ triangulation
def cdt(points, edges):
    """Constrained Delaunay triangulation of 2D points (indices into points)."""
    vs = [Vector((float(p[0]), float(p[1]))) for p in points]
    out_v, _e, out_f, orig_v, _oe, _of = delaunay_2d_cdt(vs, edges, [], 0, 1e-7)
    if len(out_v) != len(points):
        raise RuntimeError(f"triangulation added or merged vertices ({len(points)} -> {len(out_v)})")
    m = np.array([ov[0] for ov in orig_v])
    T = np.array([[m[i] for i in f] for f in out_f])
    P3 = np.asarray(points, float)[T]
    area = (P3[:, 1, 0] - P3[:, 0, 0]) * (P3[:, 2, 1] - P3[:, 0, 1]) - (P3[:, 1, 1] - P3[:, 0, 1]) * (P3[:, 2, 0] - P3[:, 0, 0])
    return T[np.abs(area) > 1e-9]            # (none across three collinear points)


def keep_regions(T, uz, cons, inside_fn):
    """The triangles of a triangulation in the wanted regions: regions are
    flooded across every edge but the constraint edges, and a region is kept
    when (area-weighted) its triangles lie inside - so no hair-thin triangle
    along a constraint is judged by a centre that sits on the wrong side."""
    cset = {(min(a, b), max(a, b)) for a, b in cons}
    lab = np.arange(len(T))

    def find(i):
        while lab[i] != i:
            lab[i] = lab[lab[i]]
            i = lab[i]
        return i
    emap = {}
    for k, t in enumerate(T):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            e = (min(a, b), max(a, b))
            if e in cset:
                continue
            if e in emap:
                ra, rb = find(k), find(emap[e])
                if ra != rb:
                    lab[ra] = rb
            else:
                emap[e] = k
    roots = np.array([find(k) for k in range(len(T))])
    P3 = uz[T]
    area = 0.5 * np.abs((P3[:, 1, 0] - P3[:, 0, 0]) * (P3[:, 2, 1] - P3[:, 0, 1])
                        - (P3[:, 1, 1] - P3[:, 0, 1]) * (P3[:, 2, 0] - P3[:, 0, 0]))
    vote = inside_fn(P3.mean(1)).astype(float)
    keep = np.zeros(len(T), bool)
    for rt in np.unique(roots):
        m = roots == rt
        keep[m] = (vote[m] * area[m]).sum() > 0.5 * area[m].sum()
    return T[keep]


def ccw(tris, uz):
    a, b, c = uz[tris[:, 0]], uz[tris[:, 1]], uz[tris[:, 2]]
    ar = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    out = tris.copy()
    out[ar < 0] = out[ar < 0][:, ::-1]
    return out


def _smooth_half(chain, window):
    """Moving-average smoothing of a half outline (midline to midline), mirrored
    across the midline at its ends so they stay on it."""
    k = window // 2
    ext = np.concatenate([chain[1:k + 1][::-1] * [-1, 1], chain, chain[-k - 1:-1][::-1] * [-1, 1]])
    w = np.ones(window) / window
    out = np.stack([np.convolve(ext[:, 0], w, "same"), np.convolve(ext[:, 1], w, "same")], 1)[k:-k]
    out[0, 0] = out[-1, 0] = 0.0
    return out


def seam_chain(h):
    """The inner edge of the seam band, the character's left half: the outline
    rounded off and moved SEAM_INSET inwards, top of the midline to bottom,
    spaced about h."""
    dense = _smooth_half(resample(np.array(OUTLINE, float), 800), 61)
    t = np.gradient(dense, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n_in = np.stack([-t[:, 1], t[:, 0]], 1)            # top -> down the u > 0 side: inward is -u ...
    if n_in[len(n_in) // 2, 0] > 0:                     # ... so it points to -u at the side
        n_in = -n_in
    off = _smooth_half(dense + SEAM_INSET * n_in, 31)
    seg = np.linalg.norm(np.diff(off, axis=0), axis=1).sum()
    ch = resample(off, max(4, int(round(seg / h))))
    ch[0, 0] = ch[-1, 0] = 0.0
    return ch


class Builder:
    """The new face's vertices ((u, z), r, mirror partner) and faces."""

    def __init__(self):
        self.uz, self.r, self.mir, self.kind, self.zj, self.depth = [], [], [], [], [], []

    def add(self, uz, r, kind, zj=None, depth=None):
        uz = np.atleast_2d(uz)
        i0 = sum(len(a) for a in self.uz)
        self.uz.append(np.asarray(uz, float))
        self.r.append(np.broadcast_to(np.asarray(r, float), (len(uz),)).copy())
        self.mir.append(np.full(len(uz), -1))
        self.kind.append(np.full(len(uz), kind, object))
        self.zj.append(uz[:, 1].copy() if zj is None else np.broadcast_to(zj, (len(uz),)).copy())
        self.depth.append(np.zeros(len(uz)) if depth is None else np.broadcast_to(depth, (len(uz),)).copy())
        return np.arange(i0, i0 + len(uz))

    def finish(self):
        self.uz, self.r = np.concatenate(self.uz), np.concatenate(self.r)
        self.mir, self.kind = np.concatenate(self.mir), np.concatenate(self.kind)
        self.zj, self.depth = np.concatenate(self.zj), np.concatenate(self.depth)


def ring_quads(seq, flip=False):
    """Quads between consecutive closed loops (index arrays of equal length)."""
    Q = []
    for a, b in zip(seq[:-1], seq[1:]):
        n = len(a)
        for j in range(n):
            q = (a[j], a[(j + 1) % n], b[(j + 1) % n], b[j])
            Q.append(q[::-1] if flip else q)
    return Q


# ================================================================ the rebuild
def old_face_cut(me, A, S):
    """Faces of the old face to remove: any corner inside the outline on the
    skin, and whatever that leaves cut off from the body inside the outline (the
    old mouth bag and eye sockets). Returns the face mask and the seam loop."""
    co, _tr, _ed = FH.mesh_arrays(me)
    P = FH.to_rest(A, co)
    u, z, r = xyz_to_uzr(P)
    front = (np.abs(u) < 0.5 * np.pi * R0) & inside(outline_poly(), np.stack([u, z], 1))
    vin = front & (r > S.old(u, z) - CUT_SKIN)
    ls = np.empty(len(me.polygons), np.int32)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    cv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", cv)
    fdel = np.logical_or.reduceat(vin[cv], ls)
    # pieces cut loose inside the outline (not the skin under the chin, which
    # hangs on the neck)
    keep_e = np.concatenate([np.stack([cv[ls[f] + k], cv[ls[f] + (k + 1) % lt[f]]], 1)
                             for k in range(int(lt.max())) for f in [np.nonzero(~fdel & (lt > k))[0]]])
    used = np.zeros(len(P), bool)
    used[cv[np.repeat(~fdel, lt)]] = True
    lab = FH._components(used, keep_e.astype(np.int64), len(P))
    labs, counts = np.unique(lab[used], return_counts=True)
    main = labs[np.argmax(counts)]
    loose = used & (lab != main)
    for L_ in np.unique(lab[loose]):
        part = lab == L_
        if front[part].mean() > 0.8:
            fdel |= np.logical_or.reduceat(part[cv], ls)
    # boundary edges of what is kept that were inner edges before; where the cut
    # pinches (a vertex on it twice) the faces round that vertex go too
    fv = [cv[ls[f]:ls[f] + lt[f]] for f in range(len(ls))]
    cnt_all = {}
    vf = {}
    for f, vs in enumerate(fv):
        for k in range(len(vs)):
            e = (min(vs[k], vs[(k + 1) % len(vs)]), max(vs[k], vs[(k + 1) % len(vs)]))
            cnt_all[e] = cnt_all.get(e, 0) + 1
            vf.setdefault(int(vs[k]), []).append(f)
    for _it in range(20):
        cnt_keep = {}
        for f in np.nonzero(~fdel)[0]:
            vs = fv[f]
            for k in range(len(vs)):
                e = (min(vs[k], vs[(k + 1) % len(vs)]), max(vs[k], vs[(k + 1) % len(vs)]))
                cnt_keep[e] = cnt_keep.get(e, 0) + 1
        bed = [e for e, c in cnt_keep.items() if c == 1 and cnt_all[e] == 2]
        nbr = {}
        for a, b in bed:
            nbr.setdefault(a, []).append(b)
            nbr.setdefault(b, []).append(a)
        bad = [v for v, nb in nbr.items() if len(nb) != 2]
        if not bad:
            break
        for v in bad:
            fdel[vf[int(v)]] = True
    else:
        raise RuntimeError("the cut through the old face is not a clean loop")
    loops, seen = [], set()
    for s0 in nbr:
        if s0 in seen:
            continue
        loop, prev, cur = [s0], s0, nbr[s0][0]
        seen.add(s0)
        while cur != s0:
            loop.append(cur)
            seen.add(cur)
            a, b = nbr[cur]
            prev, cur = cur, (b if a == prev else a)
        loops.append(np.array(loop))
    loops.sort(key=len, reverse=True)
    seam = loops[0]
    uzs = np.stack([u[seam], z[seam]], 1)
    if signed_area(uzs) > 0:                     # clockwise, like the seam chain
        seam = seam[::-1]
    log(f"old face: {int(fdel.sum())} faces removed; seam loop of {len(seam)} vertices"
        + (f" (+{len(loops) - 1} small holes: {[len(l) for l in loops[1:]]})" if len(loops) > 1 else ""))
    for l in loops[1:]:
        log("  small hole at (u, z, r - face):", np.round(np.stack([u[l], z[l], r[l] - S.old(u[l], z[l])], 1), 2).tolist())
    return fdel, seam, loops[1:], P


def build_face(S, L_uz, cL, R, seam_uz):
    """All new vertices and faces, in (u, z, r); the seam loop's vertices are
    referenced as negative ids -1 - k (k = position in the seam loop)."""
    Bd = Builder()
    tris, quads, pocket_faces = [], [], []
    h = GRID_H

    # ---- eyes: rings round the source eye, mirrored
    UZ, rr = eye_rings(S, L_uz, cL, R)
    EL = [Bd.add(UZ[i], rr[i], "lid") for i in range(len(UZ))]
    ER = [Bd.add(UZ[i] * [-1, 1], rr[i], "lid") for i in range(len(UZ))]
    # outer ring first, then inwards
    quads += ring_quads(EL[::-1])
    quads += ring_quads(ER[::-1], flip=True)

    # ---- mouth
    phi, rings, pocket, (cap_uz, cap_r) = mouth_rings(S)
    ns = MOUTH_SEGS
    zj0 = MOUTH_Z + 0.06 * np.sin(phi)          # the slit's upper / lower edges, for the jaw
    M = [Bd.add(uz, r, "lip", zj=(zj0 if k == 0 else None)) for k, (uz, r) in enumerate(rings)]
    dmax = MOUTH_POCKET[-1][0] + 0.12
    PK = [Bd.add(uz, r, "mouth", depth=MOUTH_POCKET[p][0] / dmax) for p, (uz, r) in enumerate(pocket)]
    cap_i = Bd.add(cap_uz, cap_r, "mouth", depth=1.0)[0]
    quads += ring_quads(M[::-1])
    pocket_faces += ring_quads([M[0]] + PK)
    last = PK[-1]
    pocket_faces += [(last[j], last[(j + 1) % ns], cap_i) for j in range(ns)]

    # ---- the seam chain (symmetric) and the midline
    ch = seam_chain(h)
    IBL = Bd.add(ch, 0.0, "grid")
    IBR = Bd.add(ch[1:-1] * [-1, 1], 0.0, "grid")
    q = ns // 4
    mouth_top = rings[-1][0][q, 1]
    mouth_bot = rings[-1][0][3 * q, 1]
    n_t = max(1, int(round((ch[0, 1] - mouth_top) / h)))
    n_b = max(1, int(round((mouth_bot - ch[-1, 1]) / h)))
    mid_t = np.stack([np.zeros(n_t - 1), np.linspace(ch[0, 1], mouth_top, n_t + 1)[1:-1]], 1)
    mid_b = np.stack([np.zeros(n_b - 1), np.linspace(mouth_bot, ch[-1, 1], n_b + 1)[1:-1]], 1)
    MT = Bd.add(mid_t, 0.0, "grid") if len(mid_t) else np.array([], int)
    MB = Bd.add(mid_b, 0.0, "grid") if len(mid_b) else np.array([], int)

    # the left half's outline: seam chain down, midline up round the mouth
    mouth_half = np.concatenate([M[-1][3 * q:], M[-1][:q + 1]])        # bottom -> corner -> top
    dom_ids = np.concatenate([IBL, MB[::-1], mouth_half, MT[::-1]])
    uz_now = np.concatenate(Bd.uz)
    dom = uz_now[dom_ids]
    eye_out = uz_now[EL[-1]]
    # grid points of the left half
    zs = MOUTH_Z + h * np.arange(int(np.floor((TEX_Z[0] - MOUTH_Z) / h)), int(np.ceil((TEX_Z[1] - MOUTH_Z) / h)) + 1)
    us = h * np.arange(1, int(TEX_U[1] / h) + 1)
    GU, GZ = np.meshgrid(us, zs)
    G = np.stack([GU.ravel(), GZ.ravel()], 1)
    keep = inside(dom, G) & ~inside(eye_out, G)
    G = G[keep]
    keep = (dist_to_poly(dom, G) > 0.7 * h) & (dist_to_poly(eye_out, G) > 0.7 * h)
    G = G[keep]
    GL = Bd.add(G, 0.0, "grid")
    GR = Bd.add(G * [-1, 1], 0.0, "grid")
    uz_now = np.concatenate(Bd.uz)

    # ---- triangulate the left half
    ids = np.concatenate([dom_ids, EL[-1], GL])
    loc = {g: k for k, g in enumerate(ids)}
    edges = [(loc[dom_ids[k]], loc[dom_ids[(k + 1) % len(dom_ids)]]) for k in range(len(dom_ids))]
    edges += [(loc[EL[-1][k]], loc[EL[-1][(k + 1) % EYE_SEGS]]) for k in range(EYE_SEGS)]
    T = ids[cdt(uz_now[ids], edges)]
    T = keep_regions(T, uz_now, [(ids[a], ids[b]) for a, b in edges],
                     lambda c: inside(dom, c) & ~inside(eye_out, c))
    TL = ccw(T, uz_now)
    log(f"face grid: {len(GL)} points a side, {len(TL)} triangles a side (spacing {h})")

    # the seam band: points between the symmetric part and the body's cut
    inner_uz = np.concatenate([ch, (ch[1:-1] * [-1, 1])[::-1]])
    zs2 = MOUTH_Z + h * np.arange(-40, 80)
    us2 = h * np.arange(-int(TEX_U[1] / h) - 8, int(TEX_U[1] / h) + 9)
    GU, GZ = np.meshgrid(us2, zs2)
    Gb = np.stack([GU.ravel(), GZ.ravel()], 1)
    Gb = Gb[inside(seam_uz, Gb) & ~inside(inner_uz, Gb)]
    Gb = Gb[(dist_to_poly(seam_uz, Gb) > 0.55 * h) & (dist_to_poly(inner_uz, Gb) > 0.55 * h)]
    BAND = Bd.add(Gb, 0.0, "band")

    Bd.finish()
    # mirror partners
    n = len(Bd.uz)
    mir = np.arange(n)
    for a, b in zip(EL, ER):
        mir[a], mir[b] = b, a
    for k in range(len(M)):
        mir[M[k]] = M[k][(ns // 2 - np.arange(ns)) % ns]
    for k in range(len(PK)):
        mir[PK[k]] = PK[k][(ns // 2 - np.arange(ns)) % ns]
    mir[IBL[1:-1]], mir[IBR] = IBR, IBL[1:-1]
    mir[GL], mir[GR] = GR, GL
    Bd.mir = mir
    TR = mir[TL][:, ::-1]
    tris += list(map(tuple, TL)) + list(map(tuple, TR))

    # ---- the seam band: symmetric inner edge <-> the body's cut
    inner = np.concatenate([IBL, IBR[::-1]])
    ns_ = len(seam_uz)
    uz_all = np.concatenate([Bd.uz, seam_uz])
    seam_ids = n + np.arange(ns_)
    ids = np.concatenate([inner, BAND, seam_ids])
    loc = {g: k for k, g in enumerate(ids)}
    edges = [(loc[inner[k]], loc[inner[(k + 1) % len(inner)]]) for k in range(len(inner))]
    edges += [(loc[seam_ids[k]], loc[seam_ids[(k + 1) % ns_]]) for k in range(ns_)]
    T = ids[cdt(uz_all[ids], edges)]
    T = keep_regions(T, uz_all, [(ids[a], ids[b]) for a, b in edges],
                     lambda c: inside(seam_uz, c) & ~inside(inner_uz, c))
    Zt = ccw(T, uz_all)
    el = max(np.linalg.norm(uz_all[Zt[:, k]] - uz_all[Zt[:, (k + 1) % 3]], axis=1).max() for k in range(3))
    Zt = np.where(Zt >= n, -1 - (Zt - n), Zt)
    tris += list(map(tuple, Zt))
    log(f"seam band: {len(Zt)} triangles, {len(BAND)} points between {len(inner)} new and {ns_} old "
        f"vertices (longest edge {el:.2f})")
    return Bd, tris, quads, pocket_faces, inner_uz


def fair_seam(V, tris, free, P, seam, fdel, me):
    """Minimise the squared umbrella Laplacian (a thin-plate fairing) over the
    free new vertices, the rest of the new face and the old skin round the cut
    held fixed: the seam band joins both smoothly."""
    n_new, ns = len(V), len(seam)
    T = np.array(tris)
    T = np.where(T < 0, n_new - 1 - T, T)                  # seam k -> n_new + k
    # the old kept faces round the cut: the seam vertices' old neighbours
    ls = np.empty(len(me.polygons), np.int32)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    cv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", cv)
    on_seam = np.zeros(len(P), bool)
    on_seam[seam] = True
    old_ids = {int(v): n_new + k for k, v in enumerate(seam)}
    extra = []
    E = [T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]
    for f in np.nonzero(~fdel)[0]:
        vs = cv[ls[f]:ls[f] + lt[f]]
        if not on_seam[vs].any():
            continue
        for v in vs:
            if int(v) not in old_ids:
                old_ids[int(v)] = n_new + ns + len(extra)
                extra.append(int(v))
        idx = np.array([old_ids[int(v)] for v in vs])
        E.append(np.stack([idx, np.roll(idx, -1)], 1))
    X = np.concatenate([V, P[seam], P[extra]]) if extra else np.concatenate([V, P[seam]])
    N = len(X)
    E = np.concatenate(E)
    E = np.unique(np.sort(E, 1), axis=0)
    E = np.concatenate([E, E[:, ::-1]])
    fr = np.zeros(N, bool)
    fr[:n_new] = free
    complete = np.zeros(N, bool)
    complete[:n_new + ns] = True                          # neighbourhoods fully known
    near = np.zeros(N, bool)
    near[E[fr[E[:, 1]], 0]] = True
    rows = np.nonzero((fr | near) & complete)[0]
    cols = np.unique(np.concatenate([rows, E[np.isin(E[:, 0], rows), 1]]))
    ci = -np.ones(N, np.int64)
    ci[cols] = np.arange(len(cols))
    ri = -np.ones(N, np.int64)
    ri[rows] = np.arange(len(rows))
    deg = np.bincount(E[:, 0], minlength=N).astype(float)
    Lm = np.zeros((len(rows), len(cols)))
    Lm[np.arange(len(rows)), ci[rows]] = -1.0
    er = E[np.isin(E[:, 0], rows)]
    np.add.at(Lm, (ri[er[:, 0]], ci[er[:, 1]]), 1.0 / deg[er[:, 0]])
    fc = fr[cols]
    LF, LK = Lm[:, fc], Lm[:, ~fc]
    rhs = -LK @ X[cols[~fc]]
    X[cols[fc]] = np.linalg.solve(LF.T @ LF + 1e-9 * np.eye(LF.shape[1]), LF.T @ rhs)
    return X[:n_new]


def smooth_surroundings(me, A, flag, seam_uz):
    """Taubin smoothing, along the normals only (nothing slides), of the old skin
    round the new face - the chin, the jaw, the temples: Tripo lumps - and of the
    seam band. flag: 0 old, 1 new, 2 seam, 3 seam band."""
    co, _t, ed = FH.mesh_arrays(me)
    X = FH.to_rest(A, co)
    u, z, _r = xyz_to_uzr(X)
    cand = (flag == 0) & (z > 35.2) & (np.abs(u) < 7.6) & (X[:, 1] < 1.5)
    d = np.full(len(X), np.inf)
    d[cand] = dist_to_poly(seam_uz, np.stack([u[cand], z[cand]], 1))
    free = (flag == 2) | (flag == 3) | (cand & (d < SURROUND))
    vn = np.empty(len(X) * 3)
    me.vertex_normals.foreach_get("vector", vn)
    nrm = vn.reshape(-1, 3) @ np.array(A.to_3x3()).T
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    E = np.concatenate([ed, ed[:, ::-1]])
    deg = np.maximum(np.bincount(E[:, 0], minlength=len(X)), 1).astype(float)
    fi = np.nonzero(free)[0]
    for _ in range(SURROUND_ITERS):
        for lam in (0.6, -0.63):
            acc = np.zeros_like(X)
            np.add.at(acc, E[:, 0], X[E[:, 1]])
            L = acc / deg[:, None] - X
            X[fi] += lam * (L[fi] * nrm[fi]).sum(1)[:, None] * nrm[fi]
    me.vertices.foreach_set("co", FH.from_rest(A, X).ravel())
    me.update()
    log(f"smoothed round the face: {int(free.sum())} vertices of old skin and seam band")
    return free


def weights_at(bvh, tris, Wb, pts):
    W = np.zeros((len(pts), Wb.shape[2]))
    for i, p in enumerate(pts):
        loc, _n, ti, _d = bvh.find_nearest(Vector(p))
        if loc is None:
            continue
        a, b, c = tris[ti]
        v0, v1, v2 = b - a, c - a, np.array(tuple(loc)) - a
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-12:
            W[i] = Wb[ti][0]
            continue
        vb = (d11 * (v2 @ v0) - d01 * (v2 @ v1)) / den
        wb = (d00 * (v2 @ v1) - d01 * (v2 @ v0)) / den
        bw = np.clip(np.array([1.0 - vb - wb, vb, wb]), 0.0, 1.0)
        W[i] = (bw / max(bw.sum(), 1e-9)) @ Wb[ti]
    return W


def rebuild(arm, mesh, S, L_uz, cL, R):
    me = mesh.data
    A = FH.rest_space(mesh, arm)
    fdel, seam, small, P = old_face_cut(me, A, S)
    if small:
        raise RuntimeError("the cut through the old face left extra holes")
    su, sz, _sr = xyz_to_uzr(P[seam])
    seam_uz = np.stack([su, sz], 1)
    Bd, tris, quads, pocket_faces, inner_uz = build_face(S, L_uz, cL, R, seam_uz)
    # the grid: the clean face, blended into the old one towards its edge
    grid = np.array([k == "grid" for k in Bd.kind])
    band = np.array([k == "band" for k in Bd.kind])
    Bd.r[grid] = S.blended(Bd.uz[grid, 0], Bd.uz[grid, 1], dist_to_poly(inner_uz, Bd.uz[grid]))
    Bd.r[band] = S.old(Bd.uz[band, 0], Bd.uz[band, 1])
    V = uz_to_xyz(Bd.uz[:, 0], Bd.uz[:, 1], Bd.r)
    n_new = len(V)
    # the seam band (and the grid's edge): faired in 3D between the clean face and
    # the body's cut (the rays run along the skin where it turns under the jaw)
    free = band | (grid & (dist_to_poly(inner_uz, Bd.uz) < FAIR_IN))
    V = fair_seam(V, tris, free, P, seam, fdel, me)
    band = free                                  # (smoothed once more at the end)
    log(f"seam band faired: {int(free.sum())} vertices")

    # ---- skin weights: the old body's at the nearest old surface point, then
    # the head's share below the lip line handed to the jaw
    gnames = [g.name for g in mesh.vertex_groups]
    Wb = np.zeros((len(me.vertices), len(gnames) + 1))
    for v in me.vertices:
        for g in v.groups:
            Wb[v.index, g.group] = g.weight
    _co, tr, _e = FH.mesh_arrays(me)
    bvh = FH._bvh(P, tr)
    Wn = weights_at(bvh, P[tr], Wb[tr], V)
    if "jaw" not in mesh.vertex_groups:
        mesh.vertex_groups.new(name="jaw")
    gj = mesh.vertex_groups["jaw"].index
    gh = mesh.vertex_groups["mixamorig:Head"].index
    if Wn.shape[1] <= gj:
        Wn = np.pad(Wn, ((0, 0), (0, gj + 1 - Wn.shape[1])))
    Jn = jaw_amount(Bd.uz[:, 0], Bd.zj, V[:, 1])
    Wn[:, gj] = Wn[:, gh] * Jn
    Wn[:, gh] *= 1.0 - Jn

    # ---- rebuild the mesh
    cn = np.array([tuple(c_.vector) for c_ in me.corner_normals], np.float32)
    at = me.attributes.new("_cn_old", 'FLOAT_VECTOR', 'CORNER')
    at.data.foreach_set("vector", cn.ravel())
    bm = bmesh.new()
    bm.from_mesh(me)
    # (layers first: adding one invalidates the element references)
    dl = bm.verts.layers.deform.verify()
    fl_new = bm.verts.layers.int.new("_new")
    fl_depth = bm.verts.layers.float.new("mouth_depth")
    uvl = bm.loops.layers.uv["UVMap"]
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    seam_bv = [bm.verts[int(i)] for i in seam]
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if fdel[f.index]], context='FACES')
    Vloc = FH.from_rest(A, V)
    bv = []
    for i in range(n_new):
        v = bm.verts.new(tuple(Vloc[i]))
        for g in np.nonzero(Wn[i] > 1e-4)[0]:
            v[dl][int(g)] = float(Wn[i, g])
        v[fl_new] = 3 if band[i] else 1
        v[fl_depth] = float(Bd.depth[i])
        bv.append(v)
    for v in seam_bv:
        v[fl_new] = 2
    bm.verts.index_update()

    def vert(i):
        return bv[i] if i >= 0 else seam_bv[-1 - i]

    mats = list(me.materials)
    mi_face = len(mats)
    mi_mouth = mi_face + 1
    uz_of = {}
    for i in range(n_new):
        uz_of[bv[i]] = Bd.uz[i]
    for k, v in enumerate(seam_bv):
        uz_of[v] = seam_uz[k]
    n_bad = 0
    for group, mi in ((tris, mi_face), (quads, mi_face), (pocket_faces, mi_mouth)):
        for f in group:
            try:
                bf = bm.faces.new([vert(int(i)) for i in f])
            except ValueError:
                n_bad += 1
                continue
            bf.material_index = mi
            bf.smooth = True
            for lp in bf.loops:
                u_, z_ = uz_of[lp.vert]
                lp[uvl].uv = ((u_ - TEX_U[0]) / (TEX_U[1] - TEX_U[0]), (z_ - TEX_Z[0]) / (TEX_Z[1] - TEX_Z[0]))
    if n_bad:
        raise RuntimeError(f"{n_bad} new faces could not be made")
    bm.to_mesh(me)
    bm.free()
    me.update()

    # ---- normals: the old custom ones on the old skin, the new face's own
    # (smooth) on the new faces and along the seam
    nl = len(me.loops)
    cn_old = np.empty(nl * 3, np.float32)
    me.attributes["_cn_old"].data.foreach_get("vector", cn_old)
    cn_old = cn_old.reshape(-1, 3)
    me.attributes.remove(me.attributes["_cn_old"])
    newv = np.empty(len(me.vertices), np.int32)
    me.attributes["_new"].data.foreach_get("value", newv)
    me.attributes.remove(me.attributes["_new"])
    lv = np.empty(nl, np.int32)
    me.loops.foreach_get("vertex_index", lv)
    smoothed = smooth_surroundings(me, A, newv, seam_uz)
    vn = np.empty(len(me.vertices) * 3)
    me.vertex_normals.foreach_get("vector", vn)
    vn = vn.reshape(-1, 3)
    use_new = (newv[lv] > 0) | smoothed[lv] | (np.linalg.norm(cn_old, axis=1) < 1e-6)
    me.normals_split_custom_set(np.where(use_new[:, None], vn[lv], cn_old).tolist())
    me.update()

    # ---- the old skin round the jaw (under the chin, the jaw line) follows it too
    co2, _t, _e = FH.mesh_arrays(me)
    P2 = FH.to_rest(A, co2)
    u2, z2, _r2 = xyz_to_uzr(P2)
    J = np.where(np.isin(newv, (1, 3)), 0.0, jaw_amount(u2, z2, P2[:, 1]))
    vg_h, vg_j = mesh.vertex_groups["mixamorig:Head"], mesh.vertex_groups["jaw"]
    n_old = 0
    for i in np.nonzero(J > 1e-3)[0]:
        wh = next((g.weight for g in me.vertices[i].groups if g.group == gh), 0.0)
        if wh > 0:
            vg_j.add([int(i)], wh * float(J[i]), 'REPLACE')
            vg_h.add([int(i)], wh * (1.0 - float(J[i])), 'REPLACE')
            n_old += 1
    log(f"face mesh: {n_new} new vertices, {len(tris)} triangles + {len(quads)} quads of skin, "
        f"{len(pocket_faces)} faces of mouth; body now {len(me.vertices)} vertices")
    log(f"jaw weights: {int((Jn > 0.5).sum())} new and {n_old} old vertices share the head's weight with the jaw")
    return seam_uz


# ================================================================ textures, materials
def lip_mask(UU, ZZ):
    """Coverage of the new lips (antialiased) and the height fraction across them
    (0 at the slit, 1 at the lip border)."""
    up, lo = lip_heights(UU)
    dz = ZZ - MOUTH_Z
    inside_d = np.where(dz >= 0, up - dz, lo + dz)
    alpha = smoothstep(-0.012, 0.012, inside_d) * (np.abs(UU) < MOUTH_W)
    t = np.clip(np.where(dz >= 0, dz / np.maximum(up, 1e-6), -dz / np.maximum(lo, 1e-6)), 0, 1)
    return alpha, t, dz


def repaint_lips(maps, Ut, Zt):
    iu = np.nonzero(np.abs(Ut) < 2.4)[0]
    iz = np.nonzero((Zt > 37.3) & (Zt < 39.7))[0]
    box = np.ix_(iz, iu)
    C = maps["color"][box]
    lum = C[..., :3].mean(-1)
    skin = float(np.median(lum[lum > np.percentile(lum, 40)]))
    dark = lum < 0.62 * skin
    old = FH._dilate(FH._fill_holes(dark), 4)
    lip_col = np.median(C[dark][:, :3], 0)
    lip_rough = float(np.median(maps["rough"][box][dark][:, 0]))
    # the old lips (and the teeth painted between them) filled in with skin
    for key in maps:
        M = maps[key][box]
        for ch in range(M.shape[-1]):
            M[..., ch] = _membrane(M[..., ch], old, iters=2500)
        maps[key][box] = M
    UU, ZZ = np.meshgrid(Ut[iu], Zt[iz])
    alpha, t, dz = lip_mask(UU, ZZ)
    shade = 0.72 + 0.42 * np.sin(np.pi * t) ** 1.2                  # fuller mid-lip
    shade *= 1.0 - 0.45 * np.exp(-(dz / 0.02) ** 2)                 # the lip line
    shade *= 1.0 + 0.05 * np.sin(2 * np.pi * UU / 0.085) * np.sin(np.pi * t)   # lip lines
    col = lip_col[None, None] * shade[..., None]
    a = alpha[..., None]
    M = maps["color"][box]
    M[..., :3] = M[..., :3] * (1 - a) + col * a
    maps["color"][box] = M
    R_ = maps["rough"][box]
    R_[..., :3] = R_[..., :3] * (1 - a) + lip_rough * a
    maps["rough"][box] = R_
    log(f"lips repainted: colour {tuple(np.round(lip_col, 3))}, roughness {lip_rough:.2f} "
        f"({int(old.sum())} texels of old mouth filled)")


def repaint_nostrils(maps, Ut, Zt):
    """The painted nostrils (a few dark specks) become soft shadows over the
    nostril dimples."""
    iu = np.nonzero(np.abs(Ut) < 1.4)[0]
    iz = np.nonzero((Zt > 39.55) & (Zt < 40.45))[0]
    box = np.ix_(iz, iu)
    lum = maps["color"][box][..., :3].mean(-1)
    dark = FH._dilate(lum < 0.8 * float(np.median(lum)), 3)
    for key in maps:
        M = maps[key][box]
        for ch in range(M.shape[-1]):
            M[..., ch] = _membrane(M[..., ch], dark, iters=800)
        maps[key][box] = M
    UU, ZZ = np.meshgrid(Ut[iu], Zt[iz])
    nu_, nz_ = NOSTRIL[0], NOSTRIL[1] + 0.01
    mult = np.ones(UU.shape)
    for sgn in (-1, 1):
        a = math.radians(10.0) * sgn
        du, dz = UU - sgn * nu_, ZZ - nz_
        x_, z_ = du * math.cos(a) + dz * math.sin(a), -du * math.sin(a) + dz * math.cos(a)
        e = (x_ / 0.2) ** 2 + (z_ / 0.075) ** 2
        mult *= 1.0 - 0.5 * np.exp(-e ** 1.5)
    M = maps["color"][box]
    M[..., :3] *= mult[..., None]
    maps["color"][box] = M
    log(f"nostrils repainted ({int(dark.sum())} texels of old specks filled)")


def save_image(name, arr, colorspace):
    n = arr.shape[0]
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    img = bpy.data.images.new(name, arr.shape[1], n, alpha=False)
    img.colorspace_settings.name = colorspace
    px = np.concatenate([np.clip(arr[..., :3], 0, 1), np.ones(arr.shape[:2] + (1,))], -1).astype(np.float32)
    img.pixels.foreach_set(px.ravel())
    path = os.path.join(TEX_DIR, name)
    os.makedirs(TEX_DIR, exist_ok=True)
    img.filepath_raw = path
    img.file_format = 'PNG'
    img.save()
    img.pack()
    return img


def face_textures(old, seam_uz):
    """The old face's textures seen along the rays, the source half mirrored,
    blended back to the real thing at the seam, lips repainted."""
    n = TEX_N
    Ut = TEX_U[0] + (np.arange(n) + 0.5) * (TEX_U[1] - TEX_U[0]) / n
    Zt = TEX_Z[0] + (np.arange(n) + 0.5) * (TEX_Z[1] - TEX_Z[0]) / n
    _r, uv, ok = old.cast(Ut, Zt)
    UU, ZZ = np.meshgrid(Ut, Zt)
    pts = np.stack([UU.ravel(), ZZ.ravel()], 1)
    ins = inside(seam_uz, pts)
    d = np.zeros(len(pts))
    d[ins] = dist_to_poly(seam_uz, pts[ins])
    wm = smoothstep(0.0, BORDER, d).reshape(n, n)[..., None]
    other = (Ut < 0) if EYE_SRC == "L" else (Ut > 0)
    src = np.arange(n)[::-1]
    maps, spaces = {}, {}
    for key, name in (("color", "skin_basecolor.png"), ("rough", "skin_roughness.png"), ("bump", "skin_bump.png")):
        spaces[key] = bpy.data.images[name].colorspace_settings.name
        img = _img_array(name)
        T = _sample(img, uv).astype(np.float64)
        del img
        T = np.where(ok[..., None], T, np.nanmean(T[ok], 0))
        Tm = T.copy()
        Tm[:, other] = T[:, src][:, other]
        maps[key] = T * (1 - wm) + Tm * wm
    repaint_lips(maps, Ut, Zt)
    repaint_nostrils(maps, Ut, Zt)
    imgs = {}
    for key, name in (("color", "skin_basecolor.png"), ("rough", "skin_roughness.png"), ("bump", "skin_bump.png")):
        imgs[name] = save_image(f"face_{key}.png", maps[key], spaces[key])
    log(f"face textures: {n} x {n}, the character's {'left' if EYE_SRC == 'L' else 'right'} half mirrored, "
        f"saved to {TEX_DIR} and packed")
    return imgs


def face_material(body_mat, imgs):
    if "Face_Skin" in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials["Face_Skin"])
    m = body_mat.copy()
    m.name = "Face_Skin"
    for nd in m.node_tree.nodes:
        if nd.type == 'TEX_IMAGE' and nd.image is not None and nd.image.name in imgs:
            nd.image = imgs[nd.image.name]
            nd.extension = 'EXTEND'
    return m


def mouth_material():
    if "Mouth_Inside" in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials["Mouth_Inside"])
    m = bpy.data.materials.new("Mouth_Inside")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_type = 'GEOMETRY'
    at.attribute_name = "mouth_depth"
    at.location = (-600, 200)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-350, 200)
    el = ramp.color_ramp.elements
    el[0].position, el[0].color = 0.0, (0.16, 0.035, 0.035, 1)      # inner lip
    el[1].position, el[1].color = 1.0, (0.008, 0.002, 0.002, 1)     # the back of the mouth
    e2 = el.new(0.12)
    e2.color = (0.26, 0.05, 0.05, 1)
    e3 = el.new(0.45)
    e3.color = (0.06, 0.012, 0.012, 1)
    nt.links.new(at.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.3
    bsdf.inputs["Subsurface Weight"].default_value = 0.15
    return m


def active_eye_variant():
    root = bpy.data.collections.get("Eyes")
    vl = bpy.context.view_layer
    lroot = next((l for l in vl.layer_collection.children if l.collection == root), None)
    if lroot is not None:
        for lc in lroot.children:
            if not lc.exclude:
                return lc.collection.name.split("_")[1]
    return "A"


def main():
    t0 = time.time()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out_path = os.path.abspath(argv[0]) if argv else bpy.data.filepath
    arm = bpy.data.objects[B.ARM_NAME]
    mesh = bpy.data.objects[B.MESH_NAME]
    lids = bpy.data.objects.get("Eyelids")
    if lids is None or "eye.L" not in arm.data.bones:
        raise RuntimeError("run feminine_model_eyes.py first (this needs its Eyelids and eye bones)")
    if "jaw" in arm.data.bones:
        raise RuntimeError("the face has been rebuilt already (the rig has a jaw bone)")
    sc = bpy.context.scene
    frame0 = sc.frame_current
    active = active_eye_variant()
    body_mat = mesh.data.materials[0]
    old = OldFace(arm, [mesh, lids])
    S = Surface(old)
    L_uz, R_uz, O_uz = eye_openings_uz(S.old)
    S.build([L_uz, R_uz, O_uz])
    fit, cL, R = fit_eyes(S, L_uz)
    seam_uz = rebuild(arm, mesh, S, L_uz, cL, R)
    imgs = face_textures(old, seam_uz)
    mesh.data.materials.append(face_material(body_mat, imgs))
    mesh.data.materials.append(mouth_material())
    # the old lids are part of the face now
    lm = lids.data
    bpy.data.objects.remove(lids, do_unlink=True)
    if lm.users == 0:
        bpy.data.meshes.remove(lm)
    add_jaw_bone(arm)
    E.add_eye_bones(arm, fit)
    E.build_variants(arm, mesh, fit, active)
    sc.frame_set(frame0)
    bpy.ops.wm.save_as_mainfile(filepath=out_path)
    log(f"saved {out_path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
    print("=== DONE ===")
