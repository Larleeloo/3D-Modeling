"""
Three edits to the jump + cloth-sim-shirt file:

  1. EYES   flatten the rings of Tripo lash geometry around both eyes onto the
            face, so only the eyes themselves (the recessed eye surface with the
            painted iris) stay in relief. The brows are left alone.
  2. HAIR   replace the ribbon hair with the Tiefling Rogue's hair (strands,
            ribbon underlayer and scalp cap from tiefling_rogue/output/tiefling_rogue.blend),
            warped onto this head and skinned to the head and the spring-baked
            hair chains, so it moves with the jump like the old hair did.
            The Tiefling Rogue project is no longer in the repository: restore
            tiefling_rogue/ from the git history (commit b4fa1da) to rerun this
            stage, or pass tiefling=<path>.
  3. PANTS  cloth-simulated trousers: a sewn-pattern mesh (waistband, seat,
            crotch seam, two legs) draped with Blender's cloth solver against
            the body, then skinned to the hips and legs like Shirt_ClothSim.

Usage (edits the file in place unless another output path is given):
  blender -b feminine_model_jump_shirt_clothsim.blend --factory-startup \\
      --python feminine_model_face_hair_pants.py -- feminine_model_jump_shirt_clothsim.blend \\
      [tiefling=../tiefling_rogue/output/tiefling_rogue.blend] [stages=eyes,hair,pants]

Spaces: everything is worked out in the rig's bone REST space (Z up, +X the
character's left, -Y forward, ~100 units tall), as in feminine_model_jump_build.py.
"""

import bpy
import math
import os
import sys
import time
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feminine_model_jump_build as B      # noqa: E402  (shared helpers and names)

log = B.log
HERE = os.path.dirname(os.path.abspath(__file__))


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def rest_space(mesh, arm):
    """Matrix taking the mesh's local coordinates to the rig's rest space."""
    return arm.matrix_world.inverted() @ mesh.matrix_world


def mesh_arrays(me):
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    me.calc_loop_triangles()
    tris = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tris)
    ed = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", ed)
    return co.reshape(-1, 3), tris.reshape(-1, 3), ed.reshape(-1, 2).astype(np.int64)


def to_rest(A, co):
    M = np.array(A)
    return co @ M[:3, :3].T + M[:3, 3]


def from_rest(A, co):
    M = np.array(A.inverted())
    return co @ M[:3, :3].T + M[:3, 3]


# ===================================================================== 1. eyes
# The Tripo face has each eye as a shallow dish with the iris painted in it,
# ringed by "lashes": shelves and spikes of geometry standing up to ~1 unit
# (1 cm) off the skin, folded over each other (non-manifold edges, open
# edges). Flattening them means pressing everything that stands proud of the
# face back down onto a smooth face surface. The surface is the skin itself
# outside the eye, bridged across the eye with a membrane (a harmonic fill),
# found in cylindrical coordinates about a vertical axis behind the face, so
# the outer corners flatten along the face's own curve.
EYE_AXIS_Y = 2.5          # the vertical axis the face is measured from (rest y)
EYE_R0 = 6.0              # arc-length scale for the angle (keeps the grid ~square)
EYE_CELL = 0.12           # reference-surface grid cell, rest units
EYE_RAISED = 0.12         # "stands proud of the face": more than this off the surface
EYE_MARGIN = 0.30         # the flattened zone reaches this far past the lash rings
EYE_KEEP = 0.02           # what is left of a lash's height (a hair's breadth, so
#   the flattened layers keep their stacking order and never z-fight)
BROW_ABOVE = 0.95         # a raised patch centred this far above the eye is a brow


def _cyl(P):
    dx, dy = P[:, 0], P[:, 1] - EYE_AXIS_Y
    th = np.arctan2(dx, -dy)
    return th * EYE_R0, P[:, 2], np.hypot(dx, dy), th


# Blender's own Python has numpy but not scipy, so the few things scipy would
# do (connected parts, a Laplace solve, grid sampling, nearest points) are here.
def _components(mask, ed, n):
    """Connected parts of the vertices in `mask` (label = lowest index in the part)."""
    lab = np.arange(n)
    m = mask[ed[:, 0]] & mask[ed[:, 1]]
    a, b = ed[m, 0], ed[m, 1]
    while True:
        lo = np.minimum(lab[a], lab[b])
        new = lab.copy()
        np.minimum.at(new, a, lo)
        np.minimum.at(new, b, lo)
        new = new[new]                       # pointer jumping
        if np.array_equal(new, lab):
            return lab
        lab = new


def _bilinear(G, fj, fi):
    """Sample grid G at fractional (row, column), clamped at the edges."""
    ny, nx = G.shape
    fj = np.clip(fj, 0.0, ny - 1.0)
    fi = np.clip(fi, 0.0, nx - 1.0)
    j0 = np.floor(fj).astype(np.int64)
    i0 = np.floor(fi).astype(np.int64)
    j1 = np.minimum(j0 + 1, ny - 1)
    i1 = np.minimum(i0 + 1, nx - 1)
    tj, ti = fj - j0, fi - i0
    return (G[j0, i0] * (1 - tj) * (1 - ti) + G[j1, i0] * tj * (1 - ti)
            + G[j0, i1] * (1 - tj) * ti + G[j1, i1] * tj * ti)


def _dilate(mask, it=1):
    for _ in range(it):
        m = mask.copy()
        m[1:] |= mask[:-1]
        m[:-1] |= mask[1:]
        m[:, 1:] |= mask[:, :-1]
        m[:, :-1] |= mask[:, 1:]
        mask = m
    return mask


def _fill_holes(mask):
    """Cells not reachable from the border without crossing `mask` join it."""
    out = np.zeros_like(mask)
    out[0], out[-1], out[:, 0], out[:, -1] = ~mask[0], ~mask[-1], ~mask[:, 0], ~mask[:, -1]
    while True:
        grown = _dilate(out) & ~mask
        if np.array_equal(grown, out):
            return ~out
        out = grown


def _kdtree(P):
    from mathutils.kdtree import KDTree
    kd = KDTree(len(P))
    for i, p in enumerate(P):
        kd.insert(tuple(p), i)
    kd.balance()
    return kd


def _nearest(P, Q):
    """Distance to, and index of, the nearest point of P for every point of Q."""
    kd = _kdtree(P)
    dist = np.empty(len(Q))
    idx = np.empty(len(Q), np.int64)
    for i, q in enumerate(Q):
        _c, j, d = kd.find(tuple(q))
        idx[i], dist[i] = j, d
    return dist, idx


def _harmonic_fill(R, hole):
    """Laplace fill of the `hole` cells of grid R from the cells around them."""
    ny, nx = R.shape
    idx = -np.ones(R.shape, np.int64)
    idx[hole] = np.arange(int(hole.sum()))
    rows, cols, vals = [], [], []
    b = np.zeros(int(hole.sum()))
    for j, i in zip(*np.nonzero(hole)):
        k = idx[j, i]
        diag = 0
        for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            jj, ii = j + dj, i + di
            if not (0 <= jj < ny and 0 <= ii < nx) or np.isnan(R[jj, ii]):
                continue
            diag += 1
            if hole[jj, ii]:
                rows.append(k); cols.append(idx[jj, ii]); vals.append(-1.0)
            else:
                b[k] += R[jj, ii]
        rows.append(k); cols.append(k); vals.append(float(diag))
    L = np.zeros((len(b), len(b)))
    np.add.at(L, (np.array(rows), np.array(cols)), np.array(vals))
    out = R.copy()
    out[hole] = np.linalg.solve(L, b)
    return out


def _ellipse(x, z, c, r):
    return ((x - c[0]) / r[0]) ** 2 + ((z - c[1]) / r[1]) ** 2


def fix_eye_rings(arm, mesh):
    me = mesh.data
    A = rest_space(mesh, arm)
    co, tris, ed = mesh_arrays(me)
    P = to_rest(A, co)
    n = len(P)
    x, y, z = P.T
    u, _z, r, th = _cyl(P)

    # ---- where the eyes are: the lash rings are where the mesh stops being a
    #      clean surface (edges with other than two faces)
    E = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(E, axis=0, return_counts=True)
    mid = P[ue[cnt != 2]].mean(1)
    head_top = float(z.max())

    # ---- the outer skin, ray-cast on a (u, z) grid
    bvh = BVHTree.FromPolygons([tuple(p) for p in P], [tuple(t) for t in tris], all_triangles=True)
    z_lo, z_hi = head_top - 12.5, head_top - 2.0
    U = np.arange(-8.4, 8.4 + 1e-6, EYE_CELL)
    Z = np.arange(z_lo, z_hi + 1e-6, EYE_CELL)
    R = np.full((len(Z), len(U)), np.nan)
    FI = np.full(R.shape, -1, np.int64)          # which triangle each ray hit
    for j, zz in enumerate(Z):
        for i, uu in enumerate(U):
            t = uu / EYE_R0
            d = Vector((math.sin(t), -math.cos(t), 0.0))
            o = Vector((0.0, EYE_AXIS_Y, zz))
            hit = bvh.ray_cast(o + d * 30.0, -d, 30.0)
            if hit[0] is not None:
                R[j, i] = (hit[0] - o).length
                FI[j, i] = hit[2]
    UU, ZZ = np.meshgrid(U, Z)
    XX = np.sin(UU / EYE_R0) * np.nan_to_num(R, nan=0.0)

    def sample(G, uu, zz):
        return _bilinear(G, (zz - Z[0]) / EYE_CELL, (uu - U[0]) / EYE_CELL)

    # a first reference with generous holes, only to find what stands proud
    eyes0 = []
    for s in (1.0, -1.0):
        m = ((mid[:, 0] * s > 0.6) & (mid[:, 0] * s < 5.0) & (mid[:, 1] < -1.0)
             & (mid[:, 2] > head_top - 9.0) & (mid[:, 2] < head_top - 5.5))
        p = mid[m]
        log(f"eye search {'L' if s > 0 else 'R'}: {int(m.sum())} tangled edges, x {p[:, 0].min():.2f}..{p[:, 0].max():.2f}, "
            f"z {p[:, 2].min():.2f}..{p[:, 2].max():.2f}")
        eyes0.append(((p[:, 0].min() + p[:, 0].max()) / 2, (p[:, 2].min() + p[:, 2].max()) / 2,
                      (p[:, 0].max() - p[:, 0].min()) / 2 + 0.6, (p[:, 2].max() - p[:, 2].min()) / 2 + 0.6))
    hole0 = np.zeros(R.shape, bool)
    for cx, cz, rx, rz in eyes0:
        hole0 |= _ellipse(XX, ZZ, (cx, cz), (rx, rz)) < 1.0
    hole0 &= ~np.isnan(R)
    h0 = r - sample(_harmonic_fill(R, hole0), u, z)

    # ---- raised patches: lash rings (flatten) and brows (keep)
    near = np.zeros(n, bool)
    for cx, cz, rx, rz in eyes0:
        near |= _ellipse(x, z, (cx, cz), (rx * 1.6, rz * 1.8)) < 1.0
    raised = near & (h0 > EYE_RAISED) & (y < 1.0)
    lab = _components(raised, ed, n)
    lash = np.zeros(n, bool)
    brow = np.zeros(n, bool)
    eyes = []
    for cx, cz, rx, rz in eyes0:
        side = np.sign(cx)
        comps = [c for c in np.unique(lab[raised & (np.sign(x) == side)])]
        ring, brows = [], []
        for c in comps:
            idx = np.nonzero((lab == c) & raised)[0]
            if z[idx].mean() > cz + BROW_ABOVE:
                brows.append(idx)
            elif np.min(_ellipse(x[idx], z[idx], (cx, cz), (rx, rz))) < 1.0:
                ring.append(idx)            # anything else raised nearby is not the eye's
        ring = np.concatenate(ring) if ring else np.zeros(0, np.int64)
        lash[ring] = True
        for b_ in brows:
            brow[b_] = True
        # the zone: the lash rings plus a margin
        xs, zs = x[ring], z[ring]
        eyes.append(((xs.min() + xs.max()) / 2, (zs.min() + zs.max()) / 2,
                     (xs.max() - xs.min()) / 2 + EYE_MARGIN, (zs.max() - zs.min()) / 2 + EYE_MARGIN))
        log(f"eye {'L' if side > 0 else 'R'}: zone centre ({eyes[-1][0]:.2f}, {eyes[-1][1]:.2f}) "
            f"radii ({eyes[-1][2]:.2f}, {eyes[-1][3]:.2f}); lash ring {len(ring)} verts standing up to "
            f"{h0[ring].max():.2f} units, {sum(len(b_) for b_ in brows)} brow verts kept")

    # ---- the final reference: the skin itself wherever it is the outer
    #      surface, bridged (harmonic membrane) only under the lash rings and
    #      across the eye openings they enclose - so the skin around the rings
    #      stays exactly where it is and the rings lie down onto it
    zone_v = np.zeros(n, bool)
    for cx, cz, rx, rz in eyes:
        zone_v |= _ellipse(x, z, (cx, cz), (rx, rz)) < 1.0
    lash_v = lash | (zone_v & (h0 > EYE_RAISED) & ~brow)
    lash_f = lash_v[tris].any(1)
    foot = (FI >= 0) & lash_f[np.maximum(FI, 0)]
    foot = _fill_holes(_dilate(foot, 2))
    hole = _dilate(foot, 1) & ~np.isnan(R)
    Rref = _harmonic_fill(R, hole)
    href = sample(Rref, u, z)
    h = r - href
    log(f"eyes: reference bridged over {int(hole.sum())} of {int((~np.isnan(R)).sum())} grid cells")

    # ---- flatten: everything standing proud on and next to the rings, never the brows
    cells = np.stack(np.nonzero(hole), 1).astype(np.float64)
    allc = np.stack(np.meshgrid(np.arange(R.shape[0]), np.arange(R.shape[1]), indexing="ij"), -1).reshape(-1, 2)
    dist = _nearest(np.c_[cells, np.zeros(len(cells))], np.c_[allc, np.zeros(len(allc))])[0]
    dist = dist.reshape(R.shape) * EYE_CELL
    w = 1.0 - smoothstep(0.10, 0.45, sample(dist, u, z))
    w[lash_v] = 1.0
    w[brow] = 0.0
    w[y > 1.0] = 0.0                          # nothing behind the face
    move = (w > 0) & (h > 0)
    k = 1.0 - w * (1.0 - EYE_KEEP)
    r_new = np.where(move, href + h * k, r)
    Pn = P.copy()
    Pn[move, 0] = np.sin(th[move]) * r_new[move]
    Pn[move, 1] = EYE_AXIS_Y - np.cos(th[move]) * r_new[move]
    log(f"eyes: flattened {int(move.sum())} verts (max lift removed {np.max((P - Pn)[move] ** 2, initial=0) ** 0.5:.2f} "
        f"units); {int((lash & move).sum())} of {int(lash.sum())} lash-ring verts")

    # the reference surface's own normal, for shading the flattened skin
    dRu = np.gradient(Rref, EYE_CELL, axis=1)
    dRz = np.gradient(Rref, EYE_CELL, axis=0)
    un, zn, rn, thn = _cyl(Pn)
    Ru, Rz = sample(dRu, un, zn), sample(dRz, un, zn)
    er = np.stack([np.sin(thn), -np.cos(thn), np.zeros(n)], 1)
    et = np.stack([np.cos(thn), np.sin(thn), np.zeros(n)], 1)
    ez = np.array([0.0, 0.0, 1.0])
    Tu = Ru[:, None] * er + (rn / EYE_R0)[:, None] * et
    Tz = Rz[:, None] * er + ez[None, :]
    Nref = np.cross(Tz, Tu)
    Nref *= np.sign(np.sum(Nref * er, 1))[:, None]
    Nref /= np.linalg.norm(Nref, axis=1, keepdims=True) + 1e-12

    # ---- write back; keep every other corner normal exactly as it was
    old_n = {}
    cv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", cv)
    cn = np.array([tuple(c.vector) for c in me.corner_normals])
    for poly in me.polygons:
        for li in range(poly.loop_start, poly.loop_start + poly.loop_total):
            old_n[(poly.index, int(cv[li]))] = cn[li]
    me.vertices.foreach_set("co", from_rest(A, Pn).ravel())
    me.update()

    # a flattened fin can end up facing into the head; turn those round so the
    # renderer does not shade their back (Cycles and EEVEE flip N on back faces)
    import bmesh
    on_layer = move | ((w > 0) & (np.abs(h) < 0.15))
    bm = bmesh.new()
    bm.from_mesh(me)
    flip = []
    for f in bm.faces:
        vi = [v.index for v in f.verts]
        if not all(on_layer[i] for i in vi) or not any(move[i] for i in vi):
            continue
        a, b_, c_ = Pn[vi[0]], Pn[vi[1]], Pn[vi[2]]
        if np.dot(np.cross(b_ - a, c_ - a), Nref[vi].mean(0)) < 0:
            flip.append(f)
    if flip:
        bmesh.ops.reverse_faces(bm, faces=flip, flip_multires=False)
    bm.to_mesh(me)
    bm.free()
    me.update()
    log(f"eyes: turned {len(flip)} flattened faces to face out of the head")

    # corner normals: flattened verts take the face surface's normal (blended
    # out over the zone's edge), every other corner keeps its old normal
    Nl = from_rest_dir(A, Nref)
    wn = np.where(move, w, 0.0)
    me.loops.foreach_get("vertex_index", cv)
    out = np.empty((len(me.loops), 3))
    for poly in me.polygons:
        for li in range(poly.loop_start, poly.loop_start + poly.loop_total):
            vi = int(cv[li])
            o = old_n[(poly.index, vi)]
            nn = o * (1.0 - wn[vi]) + Nl[vi] * wn[vi]
            out[li] = nn / (np.linalg.norm(nn) + 1e-12)
    me.normals_split_custom_set([tuple(v) for v in out])
    me.update()
    return dict(eyes=eyes, moved=int(move.sum()), flipped=len(flip))


def from_rest_dir(A, N):
    M = np.array(A.to_3x3().inverted())
    out = N @ M.T
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)


# ===================================================================== 2. hair
# The Tiefling Rogue's hair (blender/charlib/hair.py) is ~600 guide paths as
# mesh ribbons (HairBase) and ~23k strands grown around them (a Curves object).
# It is carried over as it is and fitted to this body with a warp:
#   * around the head, a spherical map about the skull centre: a point keeps its
#     direction, and its height over the scalp (the Tiefling's) is rescaled onto
#     this scalp - so the roots land exactly on this head;
#   * below the jaw, a cylindrical map about the torso: matched heights (crotch,
#     waist, shoulders, chin) and the height over the skin rescaled the same way,
#     so the lengths lie on this back and shoulders and end at the same place
#     (the lower back);
#   * the two blend over the jaw and neck, then a smooth push keeps every strand
#     outside the skin and the shirt.
# The fit is made against this body with the arms lowered to hang like the
# Tiefling's (and as they do when the jump starts); hair is not weighted to the
# arms, so that shape is also its rest shape.
# The ribbons are skinned like the old hair: the head near the roots, the four
# spring-baked hair chains (hair_FL/FR/BL/BR_1..3) further down. A Curves object
# cannot take an Armature modifier, so the strands are stored as a mesh of edge
# chains (skinned the same way) that a Geometry Nodes modifier turns back into
# hair curves for rendering.
TIEF_HEAD_CENTER = (0.0, 0.012, 1.618)    # hair.py HEAD_CENTER, Tiefling metres
HAIR_S_OFF = 60.0         # Tiefling metres -> rest units for a height over the skin
HAIR_FIT_ARMS = 75.0      # degrees the arms are lowered from the T-pose for the fit
HAIR_CLEAR = 0.22         # nothing closer than this to the skin or the shirt
HAIR_RIBBON_SLIM = 0.65   # ribbon cross-section, so they stay inside the strand clumps
HAIR_THICKER = 1.4        # strand radius over the Tiefling's (scaled): this head is
#   relatively bigger than hers, so the same strands have more scalp to cover
HAIR_HEAD_BAND = 0.045    # Tiefling metres below the chin over which head -> body map
HAIR_W_HEAD = (3.0, 11.0) # arc length from the root: head only .. chains only
HAIR_BONE_SIGMA = 5.0     # falloff of a hair chain's pull with distance (rest units)
HAIR_MAX_INF = 3          # bones per hair vertex
CAP_REACH = 1.1           # scalp cap: body faces within this of a root
CAP_OFFSET = 0.20         # ...lifted this far off the scalp (thinning to the edge)


def _bvh(P, tris):
    return BVHTree.FromPolygons([tuple(p) for p in P], [tuple(t) for t in tris], all_triangles=True)


def _ray_len(bvh, o, d, far):
    hit = bvh.ray_cast(Vector(o), Vector(d), far)
    return (hit[0] - Vector(o)).length if hit[0] is not None else np.nan


def _fill_periodic(a):
    """Fill NaNs along the last axis (periodic), row by row."""
    out = a.copy()
    n = a.shape[-1]
    for row in out.reshape(-1, n):
        ok = ~np.isnan(row)
        if ok.sum() == 0:
            continue
        idx = np.arange(n)
        xp = np.concatenate([idx[ok] - n, idx[ok], idx[ok] + n])
        fp = np.tile(row[ok], 3)
        row[~ok] = np.interp(idx[~ok], xp, fp)
    return out


def _landmarks(bvh, P, name):
    """Crotch, waist, shoulder top, chin and crown heights plus the head box,
    measured the same way on both bodies (arms down)."""
    zmin, zmax = float(P[:, 2].min()), float(P[:, 2].max())
    H = zmax - zmin
    yc = float(np.median(P[(P[:, 2] > zmin + 0.40 * H) & (P[:, 2] < zmin + 0.55 * H), 1]))
    crotch = next(z for z in np.linspace(zmin + 0.3 * H, zmin + 0.65 * H, 700)
                  if not np.isnan(_ray_len(bvh, (0, yc - H, z), (0, 1, 0), 2 * H)))
    zs = np.linspace(zmin + 0.5 * H, zmax - 0.002 * H, 500)
    front = np.array([yc - H + _ray_len(bvh, (0, yc - H, z), (0, 1, 0), 2 * H) for z in zs])
    back = np.array([yc + H - _ray_len(bvh, (0, yc + H, z), (0, -1, 0), 2 * H) for z in zs])
    # chin: the front jumps forward from the neck to the jaw
    upper = zs > zmin + 0.80 * H
    jump = np.nanargmin(np.where(upper[1:], np.diff(front), np.inf))
    chin = float(zs[jump + 1])
    # head box above the chin
    hz = zs > chin
    head_front, head_back = float(np.nanmin(front[hz])), float(np.nanmax(back[hz]))
    # shoulders: the highest skin beside the neck, between the neck and shoulder joint
    nk = (zs > chin - 0.08 * H) & (zs < chin)
    neck_y = float(np.nanmean((front[nk] + back[nk]) / 2))
    side = []
    for z in zs:
        side.append(_ray_len(bvh, (0, neck_y, z), (1, 0, 0), H))
    side = np.array(side)
    neck_hw = float(np.nanmin(side[(zs > chin - 0.05 * H) & (zs < chin)]))
    # shoulder top: going down from the chin, where the side first reaches 2.2x the neck
    below = np.nonzero((zs < chin) & (side > 2.2 * neck_hw))[0]
    shoulder = float(zs[below.max()]) if len(below) else chin - 0.06 * H
    wz = (zs > crotch + 0.12 * H) & (zs < shoulder - 0.12 * H)
    waist = float(zs[wz][np.nanargmin(side[wz])])
    head_hw = float(np.nanmax(side[hz]))
    L = dict(crotch=crotch, waist=waist, shoulder=shoulder, chin=chin, top=zmax,
             head_front=head_front, head_back=head_back, head_hw=head_hw, neck_y=neck_y)
    log(f"hair: {name} landmarks " + ", ".join(f"{k} {v:.3f}" for k, v in L.items()))
    return L


class _HeadMap:
    """Scalp radius about a centre, tabulated over (azimuth, elevation)."""
    AZ = np.radians(np.arange(-180.0, 180.0, 3.0))
    EL = np.radians(np.arange(-40.0, 90.01, 3.0))

    def __init__(self, bvh, c, reach):
        self.c = np.asarray(c, np.float64)
        R = np.full((len(self.EL), len(self.AZ)), np.nan)
        for j, el in enumerate(self.EL):
            for i, az in enumerate(self.AZ):
                d = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
                ln = _ray_len(bvh, self.c + d * reach, -d, reach)
                R[j, i] = reach - ln if not np.isnan(ln) else np.nan
        self.R = _fill_periodic(R)

    def polar(self, P):
        v = P - self.c
        rho = np.linalg.norm(v, axis=1)
        d = v / np.maximum(rho, 1e-12)[:, None]
        return d, rho, np.arctan2(d[:, 0], -d[:, 1]), np.arcsin(np.clip(d[:, 2], -1, 1))

    def radius(self, az, el):
        fi = (az - self.AZ[0]) / (self.AZ[1] - self.AZ[0])
        fj = (np.clip(el, self.EL[0], self.EL[-1]) - self.EL[0]) / (self.EL[1] - self.EL[0])
        Rw = np.concatenate([self.R, self.R[:, :1]], axis=1)        # wrap in azimuth
        return _bilinear(Rw, fj, fi)


class _BodyMap:
    """Torso radius about a vertical axis, tabulated over (height, angle)."""
    PHI = np.radians(np.arange(-180.0, 180.0, 5.0))

    def __init__(self, bvh, zs, axis_y, reach):
        self.zs = np.asarray(zs, np.float64)
        self.axis_y = np.asarray(axis_y, np.float64)
        R = np.full((len(zs), len(self.PHI)), np.nan)
        for j, z in enumerate(zs):
            o = np.array([0.0, axis_y[j], z])
            for i, ph in enumerate(self.PHI):
                d = np.array([math.sin(ph), -math.cos(ph), 0.0])
                R[j, i] = _ray_len(bvh, o, d, reach)
            row = R[j]
            med = np.nanmedian(row)
            row[row > 2.2 * med] = np.nan        # through a gap into an arm: not the torso
        self.R = _fill_periodic(R)

    def at(self, z, ph):
        fj = np.interp(z, self.zs, np.arange(len(self.zs)))
        fi = (ph - self.PHI[0]) / (self.PHI[1] - self.PHI[0])
        Rw = np.concatenate([self.R, self.R[:, :1]], axis=1)
        return _bilinear(Rw, fj, fi), np.interp(z, self.zs, self.axis_y)


def _arms_down(arm, mesh, P, theta_deg):
    """The body with each arm swung down about its shoulder joint, by weight."""
    import feminine_model_shirt_clothsim as S
    Bn = arm.data.bones
    th = math.radians(theta_deg)
    gnames = [g.name for g in mesh.vertex_groups]
    W = np.zeros((len(P), len(gnames)))
    for v in mesh.data.vertices:
        for g in v.groups:
            W[v.index, g.group] = g.weight
    deform = {b.name for b in Bn if b.use_deform}
    tot = np.maximum((W * np.array([n in deform for n in gnames], float)).sum(1), 1e-9)
    out = P.copy()
    rot = {}
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        root = Bn[f"mixamorig:{side}Arm"]
        chain = {root.name} | {b.name for b in root.children_recursive}
        a = (W * np.array([n in chain for n in gnames], float)).sum(1) / tot
        c = np.array(tuple(root.head_local))
        n_ = np.array([0.0, sgn, 0.0])
        out = S.rotate_about(out, c, n_, S.dqs_angle(a, th))
        rot[side] = (c, n_, th)
    return out, rot


def _smooth_along(D, starts, counts, iters=4):
    """Average a per-point field along each polyline (ends held)."""
    D = D.copy()
    idx = np.arange(len(D))
    first = np.zeros(len(D), bool)
    last = np.zeros(len(D), bool)
    first[starts] = True
    last[starts + counts - 1] = True
    prv = np.where(first, idx, idx - 1)
    nxt = np.where(last, idx, idx + 1)
    for _ in range(iters):
        D = 0.25 * D[prv] + 0.5 * D + 0.25 * D[nxt]
    return D


def _push_clear(P, bvh, clear, smooth, mask, rounds=10, label=""):
    """Push points out to `clear` off a surface; the push is smoothed over the
    hair (callback) so neighbours move together and nothing kinks. `mask`
    (0..1 per point) holds the roots, which are meant to sit in the scalp."""
    first = None
    for r in range(rounds + 1):
        D = np.zeros_like(P)
        for i in np.nonzero(mask > 0)[0]:
            loc, nrm, _fi, _d = bvh.find_nearest(Vector(P[i]), clear * 4.0)
            if loc is None:
                continue
            sd = (Vector(P[i]) - loc).dot(nrm)
            if sd < clear:
                D[i] = np.array(tuple(nrm)) * (clear - sd)
        D *= mask[:, None]
        bad = int((np.abs(D).sum(1) > 1e-4).sum())
        if first is None:
            first = bad
        if not bad:
            break
        # smoothed while it converges; the last round finishes the stragglers
        P = P + (smooth(D) * 1.6 + D * 0.15 if r < rounds else D)
    log(f"hair: push clear{label}: {first} points too close at first, {bad} left for a direct push "
        f"after {r} smoothed rounds")
    return P


def _append_tiefling(path):
    names = ("Hair", "HairBase", "Body")
    before = {k: set(getattr(bpy.data, k)) for k in ("objects", "meshes", "materials", "images",
                                                      "hair_curves", "node_groups", "textures")}
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        missing = [n for n in names if n not in src.objects]
        if missing:
            raise RuntimeError(f"{path} has no {missing}")
        dst.objects = list(names)
    objs = dict(zip(names, dst.objects))
    new = {k: [x for x in getattr(bpy.data, k) if x not in before[k]] for k in before}
    return objs, new


def _world_co(ob):
    me = ob.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    M = np.array(ob.matrix_world)
    return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def transfer_tiefling_hair(arm, mesh, tiefling_path):
    sc = bpy.context.scene
    A = rest_space(mesh, arm)
    Ainv = A.inverted()

    # ---- the Tiefling: body, strands and ribbons (appended, taken apart below)
    objs, new = _append_tiefling(tiefling_path)
    t_body = objs["Body"]
    TP = _world_co(t_body)
    t_body.data.calc_loop_triangles()
    TT = np.empty(len(t_body.data.loop_triangles) * 3, np.int32)
    t_body.data.loop_triangles.foreach_get("vertices", TT)
    TT = TT.reshape(-1, 3)
    cv = objs["Hair"].data
    n_pts = len(cv.points)
    SP = np.empty(n_pts * 3, np.float32)
    cv.position_data.foreach_get("vector", SP)
    SP = SP.reshape(-1, 3).astype(np.float64)
    M = np.array(objs["Hair"].matrix_world)
    SP = SP @ M[:3, :3].T + M[:3, 3]
    SR = np.empty(n_pts, np.float32)
    cv.attributes["radius"].data.foreach_get("value", SR)
    offs = np.empty(len(cv.curves) + 1, np.int32)
    cv.curve_offset_data.foreach_get("value", offs)
    starts, counts = offs[:-1].astype(np.int64), np.diff(offs).astype(np.int64)
    rb = objs["HairBase"]
    RP = _world_co(rb)
    # the ribbons (6-sided lofts: rings of 6 + two cap centres, one block per
    # guide) are slimmed to sit inside their strand clumps; the locks that
    # hang free in front of the shoulders are seen from all sides here
    _rc, _rt, _re = mesh_arrays(rb.data)
    lab = _components(np.ones(len(RP), bool), _re, len(RP))
    sizes = np.unique(lab, return_counts=True)[1]
    if len(set(sizes.tolist())) == 1 and (sizes[0] - 2) % 6 == 0 and np.all(np.diff(lab) >= 0):
        blk = sizes[0]
        R3 = RP.reshape(-1, blk, 3)
        rings = R3[:, :blk - 2].reshape(len(R3), -1, 6, 3)
        cen_ = rings.mean(2, keepdims=True)
        R3[:, :blk - 2] = (cen_ + (rings - cen_) * HAIR_RIBBON_SLIM).reshape(len(R3), blk - 2, 3)
        RP = R3.reshape(-1, 3)
        log(f"hair: {len(R3)} ribbons slimmed to {HAIR_RIBBON_SLIM:.0%} of their width")
    log(f"hair: Tiefling hair has {len(starts)} strands ({n_pts} points), "
        f"{len(RP)} ribbon verts in {len(rb.data.polygons)} faces")

    # ---- this body, arms lowered, and the shirt posed to match
    co, tris, _ed = mesh_arrays(mesh.data)
    FP = to_rest(A, co)
    FPd, rot = _arms_down(arm, mesh, FP, HAIR_FIT_ARMS)
    fbvh = _bvh(FPd, tris)
    tbvh = _bvh(TP, TT)
    Lt = _landmarks(tbvh, TP, "Tiefling")
    Lf = _landmarks(fbvh, FPd, "this body")

    # ---- head map
    ct = np.array(TIEF_HEAD_CENTER)
    fy = (ct[1] - Lt["head_front"]) / (Lt["head_back"] - Lt["head_front"])
    fz = (ct[2] - Lt["chin"]) / (Lt["top"] - Lt["chin"])
    cf = np.array([0.0, Lf["head_front"] + fy * (Lf["head_back"] - Lf["head_front"]),
                   Lf["chin"] + fz * (Lf["top"] - Lf["chin"])])
    log(f"hair: skull centre {np.round(ct, 3)} -> {np.round(cf, 2)}")
    def head_bvh(P, T, L, c):
        span = L["top"] - L["chin"]
        cen = P[T].mean(1)
        keep = (cen[:, 2] > L["chin"] - 0.12 * span) & (np.hypot(cen[:, 0], cen[:, 1] - c[1]) < 0.75 * span)
        return _bvh(P, T[keep])
    Ht = _HeadMap(head_bvh(TP, TT, Lt, ct), ct, 0.35)
    Hf = _HeadMap(head_bvh(FPd, tris, Lf, cf), cf, 0.35 * (Lf["top"] - Lf["chin"]) / (Lt["top"] - Lt["chin"]))

    # ---- body map: matched heights crotch .. waist .. shoulders .. chin
    kt = [Lt["crotch"] - 0.25, Lt["crotch"], Lt["waist"], Lt["shoulder"], Lt["chin"], Lt["top"]]
    kf = [Lf["crotch"] - 0.25 * (Lf["shoulder"] - Lf["crotch"]) / (Lt["shoulder"] - Lt["crotch"]),
          Lf["crotch"], Lf["waist"], Lf["shoulder"], Lf["chin"], Lf["top"]]
    zt_tab = np.linspace(Lt["crotch"] - 0.1, Lt["chin"], 70)
    zf_tab = np.interp(zt_tab, kt, kf)

    def axis_y(bvh, zs, H):
        out = []
        for z in zs:
            f_ = _ray_len(bvh, (0, -H, z), (0, 1, 0), 2 * H)
            b_ = _ray_len(bvh, (0, H, z), (0, -1, 0), 2 * H)
            out.append(0.5 * ((-H + f_) + (H - b_)) if not (np.isnan(f_) or np.isnan(b_)) else np.nan)
        out = np.array(out)
        ok = ~np.isnan(out)
        return np.interp(np.arange(len(out)), np.nonzero(ok)[0], out[ok])
    Hgt_t = Lt["top"] - float(TP[:, 2].min())
    Hgt_f = Lf["top"] - float(FPd[:, 2].min())
    Bt = _BodyMap(tbvh, zt_tab, axis_y(tbvh, zt_tab, Hgt_t), Hgt_t)
    Bf = _BodyMap(fbvh, zf_tab, axis_y(fbvh, zf_tab, Hgt_f), Hgt_f)

    def warp(P):
        # head
        _d, rho, az, el = Ht.polar(P)
        rt, rf = Ht.radius(az, el), Hf.radius(az, el)
        rho_h = np.where(rho <= rt, rho * rf / np.maximum(rt, 1e-9), rf + (rho - rt) * HAIR_S_OFF)
        Ph = cf + _d * rho_h[:, None]
        # body
        zt = P[:, 2]
        rt_b, yat = Bt.at(zt, np.zeros(len(P)))            # axis only
        ph = np.arctan2(P[:, 0], -(P[:, 1] - yat))
        rho_b = np.hypot(P[:, 0], P[:, 1] - yat)
        rt_b, _ = Bt.at(zt, ph)
        zf = np.interp(zt, kt, kf)
        rf_b, yaf = Bf.at(zf, ph)
        rho_bn = np.where(rho_b <= rt_b, rho_b * rf_b / np.maximum(rt_b, 1e-9),
                          rf_b + (rho_b - rt_b) * HAIR_S_OFF)
        Pb = np.stack([np.sin(ph) * rho_bn, yaf - np.cos(ph) * rho_bn, zf], 1)
        # blend: the head map above the chin (and for anything near the skull),
        # the body map from HAIR_HEAD_BAND below it
        w = smoothstep(Lt["chin"] - HAIR_HEAD_BAND, Lt["chin"] + 0.01, zt)
        w = np.maximum(w, smoothstep(np.radians(-25.0), np.radians(-5.0), el)
                       * (1.0 - smoothstep(0.03, 0.06, rho - rt)))
        return Ph * w[:, None] + Pb * (1.0 - w)[:, None]

    t0 = time.time()
    SPw = warp(SP)
    RPw = warp(RP)
    log(f"hair: warped {len(SP) + len(RP)} points ({time.time() - t0:.0f}s), strands now span "
        f"z {SPw[:, 2].min():.1f}..{SPw[:, 2].max():.1f}")

    # ---- keep it all outside the skin and the shirt (posed like the fit)
    import feminine_model_shirt_clothsim as S
    coll_P, coll_T = [FPd], [tris]
    shirt = bpy.data.objects.get("Shirt_ClothSim")
    if shirt is not None:
        As = rest_space(shirt, arm)
        sco, stri, _se = mesh_arrays(shirt.data)
        Ps = to_rest(As, sco)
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
        coll_P.append(Ps)
        coll_T.append(stri + len(FPd))
    cbvh = _bvh(np.concatenate(coll_P), np.concatenate(coll_T))
    # arc length from the root along each strand (the roots stay in the scalp)
    def arc(P):
        sg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        sg = np.concatenate([[0.0], sg])
        sg[starts] = 0.0
        c_ = np.cumsum(sg)
        return c_ - np.repeat(c_[starts], counts)
    s_arc = arc(SPw)
    _dd, nn = _nearest(SPw, RPw)
    SPw = _push_clear(SPw, cbvh, HAIR_CLEAR, lambda D: _smooth_along(D, starts, counts, 6),
                      smoothstep(0.6, 2.5, s_arc), label=" (strands)")
    rb_co, rb_tri, rb_ed = mesh_arrays(rb.data)
    e0, e1 = rb_ed[:, 0], rb_ed[:, 1]

    def smooth_rb(D):
        for _ in range(4):
            D = 0.5 * D + 0.5 * B._neighbour_sum(D, e0, e1, len(D))
        return D
    RPw = _push_clear(RPw, cbvh, HAIR_CLEAR * 0.6, smooth_rb, smoothstep(0.6, 2.5, s_arc[nn]),
                      label=" (ribbons)")

    # ---- skin weights: head at the roots, then the hair chains by proximity
    Bn = arm.data.bones
    chain_bones = [b.name for b in Bn if b.name.startswith("hair_")]
    seg_a = np.array([tuple(Bn[n].head_local) for n in chain_bones])
    seg_b = np.array([tuple(Bn[n].tail_local) for n in chain_bones])

    def seg_dist(P):
        ab = seg_b - seg_a
        t = np.clip(np.einsum('nk,bk->nb', P, ab) - np.sum(seg_a * ab, 1)[None, :], 0, None) \
            / np.sum(ab * ab, 1)[None, :]
        t = np.clip(t, 0.0, 1.0)
        Q = seg_a[None] + t[..., None] * ab[None]
        return np.linalg.norm(P[:, None, :] - Q, axis=2)

    s_arc = arc(SPw)
    w_head = 1.0 - smoothstep(HAIR_W_HEAD[0], HAIR_W_HEAD[1], s_arc)
    Wc = np.zeros((len(SPw), len(chain_bones)))
    for i0 in range(0, len(SPw), 20000):
        dd = seg_dist(SPw[i0:i0 + 20000])
        Wc[i0:i0 + 20000] = np.exp(-(dd / HAIR_BONE_SIGMA) ** 2) + 1e-6 * (dd == dd.min(1, keepdims=True))
    Wc /= Wc.sum(1, keepdims=True)
    for _ in range(3):                     # no sudden switch between chains along a strand
        Wc = _smooth_along(Wc, starts, counts, 3)
    names = ["mixamorig:Head"] + chain_bones
    Ws = np.concatenate([w_head[:, None], Wc * (1.0 - w_head)[:, None]], axis=1)

    def prune(W):
        if W.shape[1] > HAIR_MAX_INF:
            cut = np.partition(W, -HAIR_MAX_INF, axis=1)[:, -HAIR_MAX_INF][:, None]
            W = np.where(W >= cut, W, 0.0)
        W[W < 0.02] = 0.0
        W[W.sum(1) <= 0, 0] = 1.0
        return W / W.sum(1, keepdims=True)
    Ws = prune(Ws)
    # ribbons: the weights of the nearest strand point
    Wr = Ws[nn]
    log(f"hair: skinned to {len(names)} bones, root-to-chain hand-over at "
        f"{HAIR_W_HEAD[0]:.0f}..{HAIR_W_HEAD[1]:.0f} units along a strand")

    # ---- out with the old hair
    old_mats = set()
    for nm in ("Hair", "Hair_Cap"):
        o = bpy.data.objects.get(nm)
        if o is not None and o not in objs.values():
            me_ = o.data
            old_mats |= {m for m in me_.materials if m}
            bpy.data.objects.remove(o, do_unlink=True)
            if me_.users == 0:
                bpy.data.meshes.remove(me_)
    for m in old_mats:
        if m.users == 0:
            bpy.data.materials.remove(m)

    def bind(ob, W, groups):
        for gi, gname in enumerate(groups):
            idx = np.nonzero(W[:, gi] > 0)[0]
            if not len(idx):
                continue
            vg = ob.vertex_groups.new(name=gname)
            wv = W[idx, gi]
            # vertex_groups.add takes one weight per call: batch equal weights
            q = np.round(wv, 3)
            for val in np.unique(q):
                vg.add(idx[q == val].tolist(), float(val), 'REPLACE')
        md = ob.modifiers.new("Armature", 'ARMATURE')
        md.object = arm
        md.use_deform_preserve_volume = True
        ob.parent = arm
        ob.matrix_parent_inverse = arm.matrix_world.inverted() @ mesh.matrix_world.copy()
        ob.matrix_world = mesh.matrix_world.copy()

    hair_coll = mesh.users_collection[0]
    mat_strands = objs["Hair"].data.materials[0]
    mat_base = rb.data.materials[0]
    # the underlayer's bump noise is in object space: rescale it from metres
    for nd in mat_base.node_tree.nodes:
        if nd.type == 'TEX_NOISE':
            nd.inputs["Scale"].default_value /= HAIR_S_OFF
        if nd.type == 'BUMP':
            nd.inputs["Distance"].default_value *= HAIR_S_OFF * np.array(mesh.matrix_world.to_scale())[0]
        if nd.type == 'BSDF_PRINCIPLED':
            # the underlayer is the shadowed depth of the hair, not a surface:
            # matte, so it does not read as glossy locks between the strands
            nd.inputs["Roughness"].default_value = 0.85
            nd.inputs["Specular IOR Level"].default_value = 0.12

    # ribbons
    rme = bpy.data.meshes.new("HairBase")
    rme.from_pydata(from_rest(A, RPw).tolist(), [], [tuple(p.vertices) for p in rb.data.polygons])
    rme.polygons.foreach_set("use_smooth", [True] * len(rme.polygons))
    rme.materials.append(mat_base)
    rob = bpy.data.objects.new("HairBase", rme)
    hair_coll.objects.link(rob)
    bind(rob, Wr, names)

    # strands: edge chains + radius, turned into curves by Geometry Nodes
    ed_a = np.concatenate([np.arange(s0, s0 + c0 - 1) for s0, c0 in zip(starts, counts)])
    sme = bpy.data.meshes.new("Hair")
    sme.from_pydata(from_rest(A, SPw).tolist(), np.stack([ed_a, ed_a + 1], 1).tolist(), [])
    rad = sme.attributes.new("hair_radius", 'FLOAT', 'POINT')
    rad.data.foreach_set("value", (SR * HAIR_S_OFF * HAIR_THICKER).astype(np.float32))
    sob = bpy.data.objects.new("Hair_Strands_Rig", sme)
    hair_coll.objects.link(sob)
    bind(sob, Ws, names)
    sob.hide_render = True
    sob.hide_viewport = True           # still evaluated: the curves below read it
    # the hair itself: a Curves object whose strands are the skinned chains
    hc = bpy.data.hair_curves.new("Hair")
    hc.materials.append(mat_strands)
    hob = bpy.data.objects.new("Hair", hc)
    hair_coll.objects.link(hob)
    hob.parent = arm
    hob.matrix_parent_inverse = arm.matrix_world.inverted() @ mesh.matrix_world.copy()
    hob.matrix_world = mesh.matrix_world.copy()
    gmod = hob.modifiers.new("Strands", 'NODES')
    gmod.node_group = _strand_nodes(mat_strands, sob)

    # scalp cap: this body's own scalp under the roots, lifted a little
    roots = SPw[starts]
    _dr, _ = _nearest(roots, FP)
    keep = _dr < CAP_REACH
    cap_f = [t for t in tris if keep[t].all()]
    if cap_f:
        vids = np.unique(np.array(cap_f))
        remap = -np.ones(len(FP), np.int64)
        remap[vids] = np.arange(len(vids))
        mesh.data.update()
        nrm = np.empty(len(mesh.data.vertices) * 3)
        mesh.data.vertices.foreach_get("normal", nrm)
        nrm = from_rest_dir(A.inverted(), nrm.reshape(-1, 3))       # local -> rest
        edge_fade = 1.0 - smoothstep(0.35 * CAP_REACH, CAP_REACH, _dr[vids])
        cap_co = FP[vids] + nrm[vids] * (CAP_OFFSET * (0.25 + 0.75 * edge_fade))[:, None]
        cme = bpy.data.meshes.new("Hair_Cap")
        cme.from_pydata(from_rest(A, cap_co).tolist(), [], remap[np.array(cap_f)].tolist())
        cme.polygons.foreach_set("use_smooth", [True] * len(cme.polygons))
        cme.materials.append(mat_base)
        cob = bpy.data.objects.new("Hair_Cap", cme)
        hair_coll.objects.link(cob)
        bind(cob, np.ones((len(vids), 1)), ["mixamorig:Head"])
        log(f"hair: scalp cap of {len(cap_f)} faces")

    # ---- drop what was only borrowed from the Tiefling file
    for o in objs.values():
        bpy.data.objects.remove(o, do_unlink=True)
    for k in ("meshes", "hair_curves", "materials", "images", "node_groups", "textures"):
        coll_ = getattr(bpy.data, k)
        for idb in new[k]:
            if idb in (mat_strands, mat_base):
                continue
            try:
                if idb.users == 0:
                    coll_.remove(idb)
            except ReferenceError:
                pass
    for ob_, nm in ((sob, "Hair_Strands_Rig"), (rob, "HairBase"), (hob, "Hair")):
        ob_.name = ob_.data.name = nm
    if bpy.data.objects.get("Hair_Cap"):
        bpy.data.objects["Hair_Cap"].data.name = "Hair_Cap"
    log(f"hair: {len(starts)} strands, {len(RPw)} ribbon verts on this head")
    return hob, rob


def _strand_nodes(mat, rig_ob):
    """Curves from the skinned edge chains of `rig_ob` (in this object's space)."""
    ng = bpy.data.node_groups.new("Hair_Strand_Curves", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = ng.nodes
    gi = N.new("NodeGroupInput")
    go = N.new("NodeGroupOutput")
    info = N.new("GeometryNodeObjectInfo")
    info.transform_space = 'RELATIVE'
    info.inputs["Object"].default_value = rig_ob
    m2c = N.new("GeometryNodeMeshToCurve")
    rad = N.new("GeometryNodeInputNamedAttribute")
    rad.data_type = 'FLOAT'
    rad.inputs["Name"].default_value = "hair_radius"
    setr = N.new("GeometryNodeSetCurveRadius")
    setm = N.new("GeometryNodeSetMaterial")
    setm.inputs["Material"].default_value = mat
    L = ng.links
    L.new(info.outputs["Geometry"], m2c.inputs["Mesh"])
    L.new(m2c.outputs["Curve"], setr.inputs["Curve"])
    L.new(rad.outputs["Attribute"], setr.inputs["Radius"])
    L.new(setr.outputs["Curve"], setm.inputs["Geometry"])
    L.new(setm.outputs["Geometry"], go.inputs[0])
    for i, nd in enumerate((info, m2c, setr, setm, go)):
        nd.location = (i * 220, 0)
    gi.location = (-220, 0)
    rad.location = (220, -200)
    return ng


# ==================================================================== 3. pants
# Trousers made the way the shirt's cloth-sim version was: a garment mesh placed
# loosely round the body, draped by Blender's cloth solver (gravity, collision
# with the body, the waistband pinned), then skinned from the body's weights.
# There is no garment model to start from, so the pattern is built here as a
# sewn garment would be: a waistband and seat (one tube round the hips), a
# crotch seam from front to back, and two leg tubes that share it - one quad
# grid, one piece, with a UV layout (around x along) for the fabric.
# Mid/low rise so the waistband sits under the untucked shirt, which hugs the
# hips closely; straight legs, full length to the ankle.
PANTS_NAME = "Pants_ClothSim"
PANTS_COLS = 32            # columns round each leg (even, divisible by 4)
PANTS_ROW = 0.9            # row spacing, rest units
PANTS_WAIST_Z = 11.2       # waistband height (front); the back rises PANTS_BACK_RISE more
PANTS_BACK_RISE = 1.2
PANTS_HEM_Z = -43.6        # hem, at the ankle bone
PANTS_CROTCH_DROP = 2.0    # the crotch seam hangs this far below the body's crotch
PANTS_EASE_WAIST = 0.16    # standoff at the waistband
PANTS_EASE_SEAT = 0.55     # ...over the seat and hips
PANTS_EASE_THIGH = 0.85    # ...round the thigh
PANTS_EASE_KNEE = 1.15     # ...at the knee; below it the leg hangs straight
PANTS_HEM_TAPER = 0.94     # hem width over the knee's
PANTS_SIM_FRAMES = 70
PANTS_MASS = 0.03          # per vertex (a mid-weight twill)
PANTS_TENSION = 30.0
PANTS_BENDING = 6.0
PANTS_UNDER_SHIRT = 0.08   # under the shirt the trousers stay this far inside it
PANTS_GUARD_R = (5.0, 3.5) # knee / crotch guard: full strength within, fading over
PANTS_GUARD_OFFSET = 0.30


def _ring_radius(bvh, c, z, n_ang, reach, inside_out):
    """Distance from the vertical line through c to the skin, per angle."""
    out = np.full(n_ang, np.nan)
    for j in range(n_ang):
        ph = 2 * math.pi * j / n_ang
        d = np.array([math.sin(ph), -math.cos(ph), 0.0])
        o = np.array([c[0], c[1], z])
        if inside_out:
            out[j] = _ray_len(bvh, o, d, reach)
        else:
            ln = _ray_len(bvh, o + d * reach, -d, reach)
            out[j] = reach - ln if not np.isnan(ln) else np.nan
    return out


def _pants_pattern(P, tris, dom, knee_b, ankle_b):
    """Vertices, quads, UVs and pin weights of the trouser pattern (rest space)."""
    bvh = _bvh(P, tris)
    NC = PANTS_COLS
    half = NC // 2
    # ---- body measurements
    zmin = float(P[:, 2].min())
    H = float(P[:, 2].max()) - zmin
    yc0 = float(np.median(P[(P[:, 2] > zmin + 0.40 * H) & (P[:, 2] < zmin + 0.55 * H), 1]))
    crotch = next(z for z in np.linspace(zmin + 0.3 * H, zmin + 0.65 * H, 700)
                  if not np.isnan(_ray_len(bvh, (0, yc0 - H, z), (0, 1, 0), 2 * H)))
    z_c = crotch - PANTS_CROTCH_DROP
    legset = {"mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot",
              "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot",
              "jig_glute.L", "jig_glute.R"}
    onleg = np.array([d in legset for d in dom])

    # leg centre and half-extents per height (left leg; the right is its mirror)
    zl = np.arange(PANTS_HEM_Z - 1.0, crotch + 0.01, 1.0)
    cen = np.zeros((len(zl), 2))
    ext = np.zeros((len(zl), 2))
    for i, z in enumerate(zl):
        for win in (0.9, 1.4, 2.2, 3.5, 5.0):       # the legs are low-poly: widen till it sees them
            m = onleg & (np.abs(P[:, 2] - z) < win) & (P[:, 0] > 0.3)
            if m.sum() >= 8:
                break
        q = P[m]
        lo, hi = np.percentile(q[:, :2], 2, axis=0), np.percentile(q[:, :2], 98, axis=0)
        cen[i], ext[i] = (lo + hi) / 2, (hi - lo) / 2
    for k in range(2):                       # smooth over height
        for _ in range(6):
            cen[1:-1, k] = 0.25 * cen[:-2, k] + 0.5 * cen[1:-1, k] + 0.25 * cen[2:, k]
            ext[1:-1, k] = 0.25 * ext[:-2, k] + 0.5 * ext[1:-1, k] + 0.25 * ext[2:, k]
    knee_i = int(np.argmin(np.abs(zl - knee_b[2])))
    ease = np.interp(zl, [zl[0], zl[knee_i], crotch - 8.0, crotch],
                     [PANTS_EASE_KNEE, PANTS_EASE_KNEE, PANTS_EASE_THIGH, PANTS_EASE_SEAT])
    rad = ext + ease[:, None]
    # below the knee the leg hangs straight: as wide as the knee (tapering a
    # little to the hem) or the calf if that is wider, but never the foot; and
    # it hangs along the shin, halfway to plumb
    kx, ky = rad[knee_i]
    kc = cen[knee_i].copy()
    for i in range(knee_i):
        t = (zl[i] - zl[0]) / max(zl[knee_i] - zl[0], 1e-6)
        f = PANTS_HEM_TAPER + (1.0 - PANTS_HEM_TAPER) * t
        calf = rad[i] if zl[i] > ankle_b[2] + 2.0 else np.zeros(2)
        rad[i] = np.maximum(calf, [kx * f, ky * f])
        a = (knee_b[2] - zl[i]) / max(knee_b[2] - ankle_b[2], 1e-6)
        shin = np.array(knee_b[:2]) + (np.array(ankle_b[:2]) - np.array(knee_b[:2])) * a
        cen[i] = kc + (shin - np.array(knee_b[:2])) * 0.5
    # the inner thigh: keep the two tubes apart
    rad[:, 0] = np.minimum(rad[:, 0], cen[:, 0] - 0.25)
    log(f"pants: body crotch z {crotch:.1f}, seam z {z_c:.1f}; thigh {2 * rad[-1, 0]:.1f} x {2 * rad[-1, 1]:.1f}, "
        f"knee {2 * kx:.1f} x {2 * ky:.1f}, hem {2 * rad[0, 0]:.1f} x {2 * rad[0, 1]:.1f} units")

    def leg_ring(z, side):
        cx = np.interp(z, zl, cen[:, 0]); cy = np.interp(z, zl, cen[:, 1])
        rx = np.interp(z, zl, rad[:, 0]); ry = np.interp(z, zl, rad[:, 1])
        ph = 2 * np.pi * np.arange(NC) / NC
        return np.stack([side * (cx + rx * np.sin(ph)), cy - ry * np.cos(ph), np.full(NC, z)], 1)

    # the hip ring: the outermost skin round the hips (outside in), plus ease
    z_ring_lo = crotch + 1.5
    def hip_ring(z):
        zz = max(z, z_ring_lo)
        f_ = _ray_len(bvh, (0, yc0 - H, zz), (0, 1, 0), 2 * H)
        b_ = _ray_len(bvh, (0, yc0 + H, zz), (0, -1, 0), 2 * H)
        yc = 0.5 * ((yc0 - H + f_) + (yc0 + H - b_))
        r = _ring_radius(bvh, (0.0, yc), zz, NC, 40.0, inside_out=False)
        r = _fill_periodic(r[None])[0]
        e = np.interp(z, [z_ring_lo, PANTS_WAIST_Z - 2.5, PANTS_WAIST_Z],
                      [PANTS_EASE_SEAT, PANTS_EASE_SEAT, PANTS_EASE_WAIST])
        ph = 2 * np.pi * np.arange(NC) / NC
        rr = r + e
        return np.stack([rr * np.sin(ph), yc - rr * np.cos(ph), np.full(NC, z)], 1)

    # ---- rows
    n_leg = int(math.ceil((z_c - PANTS_HEM_Z) / PANTS_ROW))
    z_leg = np.linspace(PANTS_HEM_Z, z_c, n_leg + 1)          # last = crotch row
    n_pel = int(math.ceil((PANTS_WAIST_Z - z_c) / PANTS_ROW))
    z_pel = np.linspace(z_c, PANTS_WAIST_Z, n_pel + 1)[1:]     # above the crotch row
    crotch_ring = hip_ring(z_c)
    FCp, BCp = crotch_ring[0], crotch_ring[half]
    seam = []
    for m in range(1, half):
        t = m / half
        q = BCp + (FCp - BCp) * t
        q[0] = 0.0
        q[2] = z_c - 0.35 * math.sin(math.pi * t)
        seam.append(q)
    seam = np.array(seam)

    V, uv, pin = [], [], []
    def add(p, u, v, w=0.0):
        V.append(np.asarray(p, np.float64)); uv.append((u, v)); pin.append(w)
        return len(V) - 1
    # crotch row: pelvis ring (NC) + seam (half-1), shared by both legs
    ring_id = [add(crotch_ring[k], k / NC, 0.0) for k in range(NC)]
    seam_id = [add(seam[m - 1], 0.5, 0.0) for m in range(1, half)]

    def leg_top_ids(side):
        ids = []
        for j in range(NC):
            if j <= half:
                k = j if side > 0 else (NC - j) % NC
                ids.append(ring_id[k])
            else:
                ids.append(seam_id[j - half - 1])
        return ids
    Q = []
    blend_h = 6.0
    for side in (1.0, -1.0):
        top = leg_top_ids(side)
        top_pos = np.array([V[i] for i in top])
        rows = [top]
        for r in range(len(z_leg) - 2, -1, -1):           # downwards
            z = z_leg[r]
            ring = leg_ring(z, side)
            b = float(smoothstep(z_c - blend_h, z_c, z))
            shape = top_pos.copy()
            shape[:, 2] = z
            pos = ring * (1 - b) + shape * b
            u0 = 0.0 if side > 0 else 0.5
            rows.append([add(pos[j], u0 + 0.5 * j / NC, (z - z_c) / 100.0) for j in range(NC)])
        for a_, b_ in zip(rows[:-1], rows[1:]):             # a_ above b_
            for j in range(NC):
                j2 = (j + 1) % NC
                quad = [b_[j], b_[j2], a_[j2], a_[j]]
                Q.append(quad if side > 0 else quad[::-1])
    # pelvis rows up to the waistband
    prev = ring_id
    for i, z in enumerate(z_pel):
        ring = hip_ring(z)
        rise = PANTS_BACK_RISE * 0.5 * (1 - np.cos(2 * np.pi * np.arange(NC) / NC))  # 0 front, 1 back
        ring[:, 2] = z + rise * (z - z_c) / max(PANTS_WAIST_Z - z_c, 1e-6)
        w = 1.0 if i == len(z_pel) - 1 else (0.55 if i == len(z_pel) - 2 else 0.0)
        cur = [add(ring[k], k / NC, (z - z_c) / 100.0, w) for k in range(NC)]
        for k in range(NC):
            k2 = (k + 1) % NC
            Q.append([prev[k], prev[k2], cur[k2], cur[k]])
        prev = cur
    V = np.array(V)
    log(f"pants: pattern {len(V)} verts, {len(Q)} quads ({len(z_leg)} leg rows, {len(z_pel)} seat rows)")
    return V, Q, np.array(uv), np.array(pin), crotch


def _pants_material():
    mat = bpy.data.materials.get("Pants_Denim")
    if mat is not None:
        return mat
    mat = bpy.data.materials.new("Pants_Denim")
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    out = N.new("ShaderNodeOutputMaterial"); out.location = (900, 0)
    bsdf = N.new("ShaderNodeBsdfPrincipled"); bsdf.location = (600, 0)
    uvn = N.new("ShaderNodeUVMap"); uvn.location = (-700, 0); uvn.uv_map = "UVMap"
    # twill: fine diagonal ribs across the cloth (UV: u around, v along)
    wave = N.new("ShaderNodeTexWave"); wave.location = (-400, -250)
    wave.bands_direction = 'DIAGONAL'
    wave.inputs["Scale"].default_value = 900.0
    wave.inputs["Distortion"].default_value = 1.5
    wave.inputs["Detail"].default_value = 1.0
    noise = N.new("ShaderNodeTexNoise"); noise.location = (-400, 150)
    noise.inputs["Scale"].default_value = 60.0
    noise.inputs["Detail"].default_value = 8.0
    ramp = N.new("ShaderNodeValToRGB"); ramp.location = (-150, 150)
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (0.030, 0.045, 0.075, 1.0)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (0.060, 0.085, 0.130, 1.0)
    mix = N.new("ShaderNodeMix"); mix.location = (200, 150)
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs["Factor"].default_value = 0.35
    bump = N.new("ShaderNodeBump"); bump.location = (200, -250)
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.0004
    L.new(uvn.outputs["UV"], wave.inputs["Vector"])
    L.new(uvn.outputs["UV"], noise.inputs["Vector"])
    L.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    L.new(ramp.outputs["Color"], mix.inputs["A"])
    L.new(wave.outputs["Color"], mix.inputs["B"])
    L.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    L.new(wave.outputs["Fac"], bump.inputs["Height"])
    L.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.82
    for k, v in (("Specular IOR Level", 0.25), ("Sheen Weight", 0.3), ("Sheen Roughness", 0.5)):
        if k in bsdf.inputs:
            bsdf.inputs[k].default_value = v
    L.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mat.diffuse_color = (0.05, 0.07, 0.11, 1.0)
    mat.use_backface_culling = False
    return mat


def build_pants(arm, mesh):
    import feminine_model_shirt_clothsim as S
    sc = bpy.context.scene
    A = rest_space(mesh, arm)
    co, tris, _ed = mesh_arrays(mesh.data)
    P = to_rest(A, co)
    gnames = [g.name for g in mesh.vertex_groups]
    Wb = np.zeros((len(P), len(gnames)))
    for v in mesh.data.vertices:
        for g in v.groups:
            Wb[v.index, g.group] = g.weight
    dom = np.array([gnames[int(np.argmax(Wb[i]))] if Wb[i].any() else "" for i in range(len(P))])

    Bn = arm.data.bones
    V, Q, UV, PIN, crotch = _pants_pattern(P, tris, dom, tuple(Bn["mixamorig:LeftLeg"].head_local),
                                           tuple(Bn["mixamorig:LeftFoot"].head_local))
    old = bpy.data.objects.get(PANTS_NAME)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    pme = bpy.data.meshes.new(PANTS_NAME)
    pme.from_pydata(from_rest(A, V).tolist(), [], Q)
    pme.update()
    uvl = pme.uv_layers.new(name="UVMap")
    cv_ = np.empty(len(pme.loops), np.int32)
    pme.loops.foreach_get("vertex_index", cv_)
    uvl.data.foreach_set("uv", UV[cv_].astype(np.float32).ravel())
    gob = bpy.data.objects.new(PANTS_NAME, pme)
    mesh.users_collection[0].objects.link(gob)
    gob.matrix_world = mesh.matrix_world.copy()
    pin_g = gob.vertex_groups.new(name="Pants_Pin")
    for val in np.unique(PIN[PIN > 0]):
        pin_g.add(np.nonzero(PIN == val)[0].tolist(), float(val), 'REPLACE')

    # ---- start clear of the skin (rest shape = the pattern)
    bvh = _bvh(P, tris)
    gv = [Vector(p) for p in V]
    gob.shape_key_add(name="Rest", from_mix=False)
    gv = S.lift_clear(gv, gob, bvh, 0.12, label=" (pants start)")
    start = gob.shape_key_add(name="Start", from_mix=False)
    start.data.foreach_set("co", from_rest(A, np.array([tuple(v) for v in gv])).ravel())
    start.value = 1.0
    pme.update()

    # ---- drape: rest pose, the rig's own "down", body as the collider
    ad = arm.animation_data
    saved_action = ad.action if ad else None
    saved_slot = getattr(ad, "action_slot", None) if ad else None
    if ad:
        ad.action = None
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    coll = mesh.modifiers.new("Drape_Collision", 'COLLISION')
    mesh.collision.thickness_outer = 0.001
    mesh.collision.thickness_inner = 0.002
    mesh.collision.cloth_friction = 5.0
    cloth = gob.modifiers.new("Drape", 'CLOTH')
    cs = cloth.settings
    cs.quality = 10
    cs.mass = PANTS_MASS
    cs.air_damping = 2.0
    cs.tension_stiffness = cs.compression_stiffness = PANTS_TENSION
    cs.shear_stiffness = 15.0
    cs.bending_stiffness = PANTS_BENDING
    cs.vertex_group_mass = "Pants_Pin"
    cs.rest_shape_key = pme.shape_keys.key_blocks["Rest"]
    cc = cloth.collision_settings
    cc.use_collision = True
    cc.distance_min = 0.0015
    cc.collision_quality = 4
    cc.impulse_clamp = 0.02
    cc.use_self_collision = True
    cc.self_distance_min = 0.001
    cc.self_impulse_clamp = 0.02
    cloth.point_cache.frame_start = 1
    cloth.point_cache.frame_end = PANTS_SIM_FRAMES
    saved_gravity = sc.gravity.copy()
    sc.gravity = (arm.matrix_world.to_3x3().normalized() @ Vector((0, 0, -1))) * 9.81
    saved_range = (sc.frame_start, sc.frame_end)
    sc.frame_start, sc.frame_end = 1, PANTS_SIM_FRAMES
    t0 = time.time()

    def cloth_now():
        dg_ = bpy.context.evaluated_depsgraph_get()
        ev_ = gob.evaluated_get(dg_)
        m_ = ev_.to_mesh()
        o_ = to_rest(A, np.array([tuple(v.co) for v in m_.vertices]))
        ev_.to_mesh_clear()
        return o_

    first = prev = None
    for f in range(1, PANTS_SIM_FRAMES + 1):
        sc.frame_set(f)
        if f == 1 or f % 10 == 0 or f == PANTS_SIM_FRAMES:
            cur = cloth_now()
            if first is None:
                first = cur
            if prev is not None:
                mv = np.linalg.norm(cur - prev, axis=1)
                log(f"pants drape f{f}: last step moved {np.median(mv):.3f} median / {mv.max():.2f} max "
                    f"({time.time() - t0:.0f}s)")
            prev = cur
    draped = prev
    gob.modifiers.remove(cloth)
    gob.shape_key_clear()
    mesh.modifiers.remove(coll)
    sc.gravity = saved_gravity
    sc.frame_start, sc.frame_end = saved_range

    # ---- nothing left inside the skin at rest (the crotch, where both legs meet)
    draped = np.array([tuple(v) for v in B.push_outside([Vector(p) for p in draped], bvh, 0.12,
                                                         " (pants, rest)")])

    # ---- under the untucked shirt, stay inside it
    shirt = bpy.data.objects.get("Shirt_ClothSim")
    if shirt is not None:
        Ps = to_rest(rest_space(shirt, arm), mesh_arrays(shirt.data)[0])
        z_lo = float(Ps[:, 2].min())
        body_off = np.zeros(len(Ps))
        for i, p in enumerate(Ps):
            loc, nrm, _i, _d = bvh.find_nearest(Vector(p))
            body_off[i] = (Vector(p) - loc).dot(nrm)
        kd = _kdtree(Ps)
        n_fix = 0
        D = np.zeros_like(draped)
        for i, p in enumerate(draped):
            if p[2] < z_lo - 0.3:
                continue
            near = kd.find_n(tuple(p), 4)
            if min(d_ for _c, _k, d_ in near) > 2.5:
                continue
            limit = max(float(min(body_off[k_] for _c, k_, _d in near)) - PANTS_UNDER_SHIRT, 0.06)
            loc, nrm, _i, _d = bvh.find_nearest(Vector(p))
            off = (Vector(p) - loc).dot(nrm)
            if off > limit:
                D[i] = -np.array(tuple(nrm)) * (off - limit)
                n_fix += 1
        pe = np.empty(len(pme.edges) * 2, np.int32)
        pme.edges.foreach_get("vertices", pe)
        pe = pe.reshape(-1, 2).astype(np.int64)
        moved = np.abs(D).sum(1) > 0
        for _ in range(3):                  # spread the tuck so it does not crease
            Dn = B._neighbour_sum(D, pe[:, 0], pe[:, 1], len(D))
            D = np.where(moved[:, None], D, 0.5 * Dn)
        draped = draped + D
        log(f"pants: {n_fix} verts tucked in under the shirt")

    # ---- skin from the body: hips and legs only; the hem rides the shin
    Pn = draped
    W, dist = S.barycentric_weights(bvh, tris, P, Wb, Pn)
    ok = np.array([n in ("mixamorig:Hips", "mixamorig:Spine", "mixamorig:LeftUpLeg", "mixamorig:RightUpLeg",
                         "mixamorig:LeftLeg", "mixamorig:RightLeg", "jig_glute.L", "jig_glute.R", "jig_belly")
                   for n in gnames])
    for side in ("Left", "Right"):
        lg, ft, toe = (gnames.index(f"mixamorig:{side}{b}") for b in ("Leg", "Foot", "ToeBase"))
        W[:, lg] += W[:, ft] + W[:, toe]
        W[:, ft] = W[:, toe] = 0.0
    W *= ok[None, :]
    pe = np.empty(len(pme.edges) * 2, np.int32)
    pme.edges.foreach_get("vertices", pe)
    pe = pe.reshape(-1, 2).astype(np.int64)
    for _ in range(200):
        empty = W.sum(1) <= 1e-6
        if not empty.any():
            break
        W = np.where(empty[:, None], B._neighbour_sum(W, pe[:, 0], pe[:, 1], len(W)), W)
    for _ in range(4):
        W = W + 0.5 * (B._neighbour_sum(W, pe[:, 0], pe[:, 1], len(W)) - W)
    cut = np.partition(W, -4, axis=1)[:, -4][:, None]
    W = np.where(W >= cut, W, 0.0)
    W[W < 0.01] = 0.0
    W[W.sum(1) <= 0, gnames.index("mixamorig:Hips")] = 1.0
    W /= W.sum(1, keepdims=True)

    pme.vertices.foreach_set("co", from_rest(A, Pn).ravel())
    pme.update()
    for gi in np.nonzero(W.any(0))[0]:
        vg = gob.vertex_groups.new(name=gnames[int(gi)])
        idx = np.nonzero(W[:, gi])[0]
        for i in idx:
            vg.add([int(i)], float(W[i, gi]), 'REPLACE')
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    if ad:
        ad.action = saved_action
        if saved_slot is not None and hasattr(ad, "action_slot"):
            ad.action_slot = saved_slot
    md = gob.modifiers.new("Armature", 'ARMATURE')
    md.object = arm
    md.use_deform_preserve_volume = True
    # knee and crotch guard, as the shirt's armpit guard: when the knees fold
    # (the crouch, the landing) the skin behind them bulges further than any
    # skinned offset follows. A shrinkwrap AFTER the armature, OUTSIDE mode,
    # moves only what ended up inside the deformed body, along the cloth's
    # own normal so a fold crumples instead of tearing.
    kn = [np.array(tuple(Bn[f"mixamorig:{s_}Leg"].head_local)) for s_ in ("Left", "Right")]
    cr = np.array([0.0, float(np.median(Pn[:, 1])), crotch])
    d_g = np.minimum.reduce([np.linalg.norm(Pn - c_, axis=1) for c_ in kn + [cr]])
    wg = 1.0 - smoothstep(PANTS_GUARD_R[0], PANTS_GUARD_R[0] + PANTS_GUARD_R[1], d_g)
    guard = gob.vertex_groups.new(name="pants_guard")
    for val in np.unique(np.round(wg[wg > 0.01], 2)):
        guard.add(np.nonzero(np.round(wg, 2) == val)[0].tolist(), float(val), 'REPLACE')
    sw = gob.modifiers.new("Pants_Guard", 'SHRINKWRAP')
    sw.target = mesh
    sw.vertex_group = guard.name
    sw.wrap_method = 'PROJECT'
    sw.use_negative_direction = True
    sw.use_positive_direction = True
    sw.cull_face = 'OFF'
    sw.project_limit = 4.0
    sw.wrap_mode = 'OUTSIDE'
    sw.offset = PANTS_GUARD_OFFSET
    sub = gob.modifiers.new("Subdivision", 'SUBSURF')
    sub.levels = 1
    sub.render_levels = 2
    sol = gob.modifiers.new("Solidify", 'SOLIDIFY')
    sol.thickness = 0.12
    sol.offset = 0.0
    sol.use_even_offset = True
    gob.parent = arm
    gob.matrix_parent_inverse = arm.matrix_world.inverted() @ mesh.matrix_world.copy()
    gob.matrix_world = mesh.matrix_world.copy()
    pme.materials.append(_pants_material())
    pme.polygons.foreach_set("use_smooth", [True] * len(pme.polygons))
    pme.update()
    log(f"pants: skinned to {int(W.any(0).sum())} bones; drape {time.time() - t0:.0f}s")
    return gob


# ===================================================================== main
def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out_path = bpy.data.filepath
    opts = {}
    for a in argv:
        if "=" in a:
            k, v = a.split("=", 1)
            opts[k] = v
        else:
            out_path = os.path.abspath(a)
    stages = opts.get("stages", "eyes,hair,pants").split(",")
    tiefling = opts.get("tiefling", os.path.join(HERE, "..", "tiefling_rogue", "output", "tiefling_rogue.blend"))
    if "hair" in stages and not os.path.isfile(tiefling):
        raise SystemExit(f"hair stage: no Tiefling Rogue file at {os.path.abspath(tiefling)} - restore "
                         "tiefling_rogue/ from the git history (commit b4fa1da) or pass tiefling=<path>")

    sc = bpy.context.scene
    arm = bpy.data.objects[B.ARM_NAME]
    mesh = bpy.data.objects[B.MESH_NAME]
    frame0 = sc.frame_current
    clock = {}
    if "eyes" in stages:
        t0 = time.time()
        fix_eye_rings(arm, mesh)
        clock["eyes"] = time.time() - t0
    if "hair" in stages:
        t0 = time.time()
        transfer_tiefling_hair(arm, mesh, os.path.abspath(tiefling))
        clock["hair"] = time.time() - t0
    if "pants" in stages:
        t0 = time.time()
        build_pants(arm, mesh)
        clock["pants"] = time.time() - t0
    sc.frame_set(frame0)
    log("timing: " + ", ".join(f"{k} {v:.0f}s" for k, v in clock.items()))
    bpy.ops.wm.save_as_mainfile(filepath=out_path)
    log("saved", out_path)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
