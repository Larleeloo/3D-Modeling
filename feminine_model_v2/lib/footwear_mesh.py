"""5 Detailed, Game-Ready, Zero-Clipping Toggleable Footwear Items for Feminine Model v2.

Shared 5-footwear wardrobe catalog built anatomically from scratch for Feminine Model v2's
~1.70 m slender foot & ankle proportions (24.5 cm foot length, 4.0 deg toe-out, ankle at z=0.084,
ball/ToeBase at y=-0.092; exact style parity with `masculine_model_v2/lib/footwear_mesh.py`).

Built on sculpted pure-quad anatomical shoe lasts verified directly against the isolated left/right
`Body` foot BVHTrees (100% pure quads, 0 triangles, 0 ngons, 0 non-manifold edges, 1 draw call per
pair, aligned to `Body`'s ankle and `ToeBase` bend lines for clean 56 deg ankle & 48 deg toe flexion):

  1. Cloth_Shoes_01_AthleticSneakers : Low-top athletic running sneakers (contoured flared EVA midsole,
                                       dark rubber tread outsole, molded TPU heel stabilizer clip, side
                                       speed-saddle overlays, padded collar & tongue, 3D eyestays, 5 pairs
                                       crossed flat laces + tied 3D bow + aglets & woven heel pull-tab)
  2. Cloth_Shoes_02_LeatherLoafers   : Sleek almond-toe burnished oxblood penny loafers (stacked dress
                                       heel block, arched waist shank, projecting stitched storm welt,
                                       raised 3D moccasin apron U-ridge, sculpted penny-keeper saddle
                                       strap with 3D slot, notched tongue, backstay & rolled tan lining)
  3. Cloth_Shoes_03_LaceUpBoots      : Rugged mid-ankle work/combat boots (chunky commando outsole with
                                       sculpted 3D perimeter tread lugs & stacked block heel, amber-stitched
                                       storm welt, 3D cap-toe & heel counter overlays, padded roll-top ankle
                                       collar, rear pull-loop, gusseted tongue, 6 pairs rigid brass eyelets,
                                       crossed braided round boot laces & tied 3D bow)
  4. Cloth_Shoes_04_CanvasHighTops   : Classic charcoal-black canvas high-top sneakers (vulcanized cream
                                       rubber foxing tape with double pinstripes, knurled front toe bumper,
                                       rear rubber license-plate heel badge, molded rubber shell toe cap,
                                       high-top canvas shaft, 3D circular medial ankle patch medallion,
                                       heel tape, 6 pairs rigid silver eyelets, flat white laces & 3D bow)
  5. Cloth_Shoes_05_BuckleSandals    : Contoured double-buckle cork & leather sandals (anatomical deep-
                                       cupped cork footbed with raised perimeter lip & taupe suede insole,
                                       ribbed chocolate rubber outsole, thick beveled forefoot & instep
                                       leather straps, secure Achilles heel-sling strap with brass anchor
                                       rivets, 4 rigid 3D antique-brass rectangular pin buckles & keepers)

Vertex Attributes Stored on Every Pair of Footwear (for exact zero-clipping rigging & conformance):
  - `cloth_outer` (FLOAT): 1.0 = main outer footwear shell (sole/upper/shaft/footbed/straps);
                           0.0 = rolled inner collar linings & surface-attached 3D details/hardware
  - `cloth_side`  (FLOAT): +1.0 = left shoe outer shell; -1.0 = right shoe outer shell;
                           +3.1 = left shoe 3D details/hardware; -3.1 = right shoe 3D details/hardware
  - `hem_pair`    (INT)  : paired outer collar rim vertex index for rolled inner linings (-1 otherwise)
  - `rigid_group` (INT)  : >0 unique group ID for rigid metallic hardware (eyelets, buckles, rivets,
                           aglets, heel license plates) for 100% rigid single-point shell skinning!
"""

import math
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import proportions as P
from .math_utils import smoothstep, gauss, safe_face, bridge_rings, taubin_smooth_bm, mesh_stats

FOOTWEAR_SPECS = [
    ("Cloth_Shoes_01_AthleticSneakers", "Athletic Running Sneakers"),
    ("Cloth_Shoes_02_LeatherLoafers",   "Classic Penny Loafers"),
    ("Cloth_Shoes_03_LaceUpBoots",      "Rugged Lace-Up Boots"),
    ("Cloth_Shoes_04_CanvasHighTops",   "Classic Canvas High-Tops"),
    ("Cloth_Shoes_05_BuckleSandals",    "Double-Buckle Sandals"),
]
FOOTWEAR_NAMES = [s[0] for s in FOOTWEAR_SPECS]

# Feminine foot anatomical landmarks (matching body_mesh.py & proportions.py exactly!)
FEM_CX_FOOT = 0.069
FEM_CY_PIVOT = 0.030
FEM_TOE_OUT = math.radians(4.0)
FEM_Z_ANKLE = 0.084
FEM_Y_BALL = -0.092


# =====================================================================
# COORDINATE, BVH & PURE-QUAD TOPOLOGY HELPERS
# =====================================================================
def _foot_pt(lx, ly, z, side=1.0):
    """Map foot-local (lx: -medial/+lateral, ly: -toe/+heel, z: height) to world space."""
    dy = ly - FEM_CY_PIVOT
    ct, st = math.cos(FEM_TOE_OUT), math.sin(FEM_TOE_OUT)
    rx = lx * ct - dy * st
    ry = lx * st + dy * ct + FEM_CY_PIVOT
    return Vector((side * (FEM_CX_FOOT + rx), ry, z))


def _foot_dir(dlx, dly, dz, side=1.0):
    """Map a foot-local direction vector to world space (normalized)."""
    ct, st = math.cos(FEM_TOE_OUT), math.sin(FEM_TOE_OUT)
    rx = dlx * ct - dly * st
    ry = dlx * st + dly * ct
    v = Vector((side * rx, ry, dz))
    return v.normalized() if v.length > 1e-8 else Vector((0.0, 0.0, 1.0))


def _build_foot_bvhs(body_obj):
    """Build isolated left-foot and right-foot BVHTrees from Body (z <= 0.24)."""
    me = body_obj.data
    me.calc_loop_triangles()
    verts = [v.co.copy() for v in me.vertices]
    l_tris, r_tris = [], []
    for t in me.loop_triangles:
        tri = tuple(t.vertices)
        if min(verts[i].z for i in tri) > 0.24:
            continue
        cx = (verts[tri[0]].x + verts[tri[1]].x + verts[tri[2]].x) / 3.0
        if cx >= 0.0:
            l_tris.append(tri)
        if cx <= 0.0:
            r_tris.append(tri)
    return dict(
        left=BVHTree.FromPolygons(verts, l_tris, all_triangles=True),
        right=BVHTree.FromPolygons(verts, r_tris, all_triangles=True),
    )


def _set_quad_uvs(face, uv_layer, uvs):
    for loop, uv in zip(face.loops, uvs):
        loop[uv_layer].uv = uv


def _qface(bm, uv_layer, verts, uvs, flip=False):
    """Create a pure quad face with consistent winding and UV mapping."""
    if flip:
        verts = (verts[0], verts[3], verts[2], verts[1])
        uvs = (uvs[0], uvs[3], uvs[2], uvs[1])
    f = safe_face(bm, verts)
    if f is not None and len(f.loops) == 4:
        _set_quad_uvs(f, uv_layer, uvs)
    return f


def _bridge_uv_rings(bm, uv_layer, r_a, r_b, u0, u1, v_a, v_b, seam_k=12, flip=False):
    """Bridge two 24-vertex closed rings with clean seam-free monotonic UV coordinates."""
    n = len(r_a)
    faces = []
    for step in range(n):
        k0 = (seam_k + step) % n
        k1 = (seam_k + step + 1) % n
        ua = u0 + (u1 - u0) * (step / float(n))
        ub = u0 + (u1 - u0) * ((step + 1) / float(n))
        f = _qface(
            bm, uv_layer,
            (r_a[k0], r_a[k1], r_b[k1], r_b[k0]),
            ((ua, v_a), (ub, v_a), (ub, v_b), (ua, v_b)),
            flip=flip,
        )
        if f is not None:
            faces.append(f)
    return faces


def _fill_24gon_sole(bm, uv_layer, perim_ring, z_fn, uv_box, flip=False,
                     tag_outer=None, vert_side=None, side_val=1.0, inset_frac=0.22):
    """Fill a 24-vertex shoe perimeter ring with 44 pure transverse quads (0 tris, 0 ngons!).

    Perimeter indexing:
      k=0      : toe tip center
      k=1..11  : lateral edge (toe -> heel)
      k=12     : heel back center
      k=13..23 : medial edge (heel -> toe)

    Creates 1 concentric inset 24-ring + 9 centerline spine verts so every internal transverse
    edge runs straight left-to-right across the sole aligned with the ToeBase bend line!
    """
    u0, v0, u1, v1 = uv_box
    n = 24
    # Compute smooth planar bounds for clean sole UV mapping
    xs = [v.co.x for v in perim_ring]
    ys = [v.co.y for v in perim_ring]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    def _uv_of(co):
        tx = (co.x - xmin) / max(xmax - xmin, 1e-5)
        ty = (co.y - ymin) / max(ymax - ymin, 1e-5)
        return (u0 + (u1 - u0) * tx, v0 + (v1 - v0) * (1.0 - ty))

    # Build 24-vert inset bevel ring pulled cleanly toward each station's transverse midpoint
    in_ring = []
    for k in range(n):
        if k == 0:
            mid = perim_ring[1].co.lerp(perim_ring[23].co, 0.5)
            p = perim_ring[0].co.lerp(mid, 0.65)
        elif k == 12:
            mid = perim_ring[11].co.lerp(perim_ring[13].co, 0.5)
            p = perim_ring[12].co.lerp(mid, 0.65)
        else:
            opp = n - k
            mid = perim_ring[k].co.lerp(perim_ring[opp].co, 0.5)
            p = perim_ring[k].co.lerp(mid, inset_frac)
        p.z = z_fn(p, k, is_center=False)
        v = bm.verts.new(p)
        if tag_outer is not None:
            tag_outer.add(v)
        if vert_side is not None:
            vert_side[v] = side_val
        in_ring.append(v)

    faces = []
    # 24 bevel quads connecting perim_ring -> in_ring
    for k in range(n):
        kn = (k + 1) % n
        va, vb, vc, vd = perim_ring[k], perim_ring[kn], in_ring[kn], in_ring[k]
        f = _qface(
            bm, uv_layer,
            (va, vb, vc, vd),
            (_uv_of(va.co), _uv_of(vb.co), _uv_of(vc.co), _uv_of(vd.co)),
            flip=flip,
        )
        if f is not None:
            faces.append(f)

    # 9 centerline spine vertices connecting stations k=2..10 (paired with 22..14)
    spine = {}
    for s in range(1, 10):  # s=1..9 corresponds to lateral i=s+1 (2..10), medial m=24-i (22..14)
        i = s + 1
        m = 24 - i
        p = in_ring[i].co.lerp(in_ring[m].co, 0.5)
        p.z = z_fn(p, i, is_center=True)
        v = bm.verts.new(p)
        if tag_outer is not None:
            tag_outer.add(v)
        if vert_side is not None:
            vert_side[v] = side_val
        spine[s] = v

    # Toe pair (2 pure quads)
    for quad in (
        (in_ring[0], in_ring[1], in_ring[2], spine[1]),
        (in_ring[0], spine[1], in_ring[22], in_ring[23]),
    ):
        f = _qface(bm, uv_layer, quad, tuple(_uv_of(v.co) for v in quad), flip=flip)
        if f is not None:
            faces.append(f)

    # Mid transverse pairs (8 x 2 = 16 pure quads)
    for s in range(1, 9):
        i = s + 1
        m = 24 - i
        for quad in (
            (spine[s], in_ring[i], in_ring[i + 1], spine[s + 1]),
            (spine[s], spine[s + 1], in_ring[m - 1], in_ring[m]),
        ):
            f = _qface(bm, uv_layer, quad, tuple(_uv_of(v.co) for v in quad), flip=flip)
            if f is not None:
                faces.append(f)

    # Heel pair (2 pure quads)
    for quad in (
        (spine[9], in_ring[10], in_ring[11], in_ring[12]),
        (spine[9], in_ring[12], in_ring[13], in_ring[14]),
    ):
        f = _qface(bm, uv_layer, quad, tuple(_uv_of(v.co) for v in quad), flip=flip)
        if f is not None:
            faces.append(f)

    return faces


def _build_shell_bvh(bm, outer_set, vert_side, side_sign):
    """Build a BVHTree of one shoe's outer shell faces for accurate 3D detail snapping."""
    bm.verts.ensure_lookup_table()
    v_list = list(bm.verts)
    v_idx = {v: i for i, v in enumerate(v_list)}
    coords = [v.co.copy() for v in v_list]
    tris = []
    for f in bm.faces:
        if all(v in outer_set and vert_side.get(v, 0.0) * side_sign > 0.2 for v in f.verts):
            vs = [v_idx[v] for v in f.verts]
            tris.append((vs[0], vs[1], vs[2]))
            if len(vs) == 4:
                tris.append((vs[0], vs[2], vs[3]))
    return BVHTree.FromPolygons(coords, tris, all_triangles=True)


def _snap_to_bvh(bvh, origin, out_dir, offset=0.0018, cast_dist=0.065):
    """Snap a point onto a shoe shell BVH along -out_dir and offset cleanly outward."""
    d = out_dir.normalized()
    loc, nor, _, _ = bvh.ray_cast(origin + d * cast_dist, -d, cast_dist * 2.2)
    if loc is not None:
        if nor.dot(d) < 0.0:
            nor = -nor
        nn = nor.normalized()
        return loc + nn * offset, nn
    loc, nor, _, _ = bvh.find_nearest(origin)
    if loc is not None:
        nn = nor.normalized()
        if nn.dot(d) < 0.0:
            nn = -nn
        return loc + nn * offset, nn
    return origin + d * offset, d


def _orient_faces_outward(bm, faces, ref_center_fn):
    """Ensure a connected shell's normals point strictly outward."""
    if not faces:
        return
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    bm.normal_update()
    score = 0.0
    for f in faces:
        c = f.calc_center_median()
        ref = ref_center_fn(c)
        rad = c - ref
        if rad.length > 1e-4:
            score += f.normal.dot(rad.normalized()) * f.calc_area()
    if score < 0.0:
        for f in faces:
            f.normal_flip()
        bm.normal_update()


# =====================================================================
# PURE-QUAD 3D DETAIL BUILDERS (STRAPS, LACES, BOWS, EYELETS, BUCKLES, OVERLAYS)
# =====================================================================
def _add_3d_ribbon(bm, uv_layer, pts, norms, widths, thick, uv_box,
                   vert_side, side_val, rigid_groups=None, group_id=0, closed_ends=True):
    """Create a watertight 100% pure-quad 3D ribbon/strap/lace along centerline `pts`."""
    u0, v0, u1, v1 = uv_box
    n = len(pts)
    if n < 2:
        return []
    rings = []
    for i in range(n):
        p = pts[i]
        nr = norms[i].normalized()
        if i == 0:
            tng = (pts[1] - pts[0])
        elif i == n - 1:
            tng = (pts[-1] - pts[-2])
        else:
            tng = (pts[i + 1] - pts[i - 1])
        tng = tng - nr * tng.dot(nr)
        if tng.length < 1e-6:
            tng = Vector((0.0, 1.0, 0.0))
        tng.normalize()
        lat = nr.cross(tng)
        if lat.length < 1e-6:
            lat = Vector((1.0, 0.0, 0.0))
        lat.normalize()
        hw = (widths[i] if isinstance(widths, (list, tuple)) else widths) * 0.5
        ht = (thick[i] if isinstance(thick, (list, tuple)) else thick) * 0.5
        # 4-vert rectangular cross-section: 0=top-L, 1=top-R, 2=bot-R, 3=bot-L
        r4 = [
            bm.verts.new(p + lat * hw + nr * ht),
            bm.verts.new(p - lat * hw + nr * ht),
            bm.verts.new(p - lat * hw - nr * ht),
            bm.verts.new(p + lat * hw - nr * ht),
        ]
        for v in r4:
            vert_side[v] = side_val
            if rigid_groups is not None and group_id > 0:
                rigid_groups[v] = group_id
        rings.append(r4)

    faces = []
    # Cross-section V bands: top face [v0..v1], sides narrow border, bottom [v0..v1]
    v_bands = [v0, v1, v1, v0, v0]
    for i in range(n - 1):
        ua = u0 + (u1 - u0) * (i / float(n - 1))
        ub = u0 + (u1 - u0) * ((i + 1) / float(n - 1))
        ra, rb = rings[i], rings[i + 1]
        for e in range(4):
            en = (e + 1) % 4
            va_uv = v_bands[e]
            vb_uv = v_bands[e + 1]
            f = _qface(bm, uv_layer, (ra[e], ra[en], rb[en], rb[e]),
                       ((ua, va_uv), (ua, vb_uv), (ub, vb_uv), (ub, va_uv)))
            if f is not None:
                faces.append(f)

    if closed_ends:
        f0 = _qface(bm, uv_layer, (rings[0][3], rings[0][2], rings[0][1], rings[0][0]),
                    ((u0, v0), (u0, v1), (u0 + 0.01, v1), (u0 + 0.01, v0)))
        f1 = _qface(bm, uv_layer, (rings[-1][0], rings[-1][1], rings[-1][2], rings[-1][3]),
                    ((u1 - 0.01, v0), (u1 - 0.01, v1), (u1, v1), (u1, v0)))
        if f0 is not None:
            faces.append(f0)
        if f1 is not None:
            faces.append(f1)

    bmesh.ops.recalc_face_normals(bm, faces=faces)
    return faces


def _add_surface_overlay_3d(bm, uv_layer, sbvh, pt_fn, dir_fn, nu, nv, lift, thick, uv_box,
                            vert_side, side_val, flip_front=False, edge_taper=True):
    """Build a crisp 3D beveled pure-quad overlay patch snapped cleanly onto the shoe outer shell."""
    u0, v0, u1, v1 = uv_box
    top_grid = []
    bot_grid = []
    for iv in range(nv + 1):
        tv = iv / float(nv)
        t_row, b_row = [], []
        for iu in range(nu + 1):
            tu = iu / float(nu)
            p_raw = pt_fn(tu, tv)
            d_raw = dir_fn(tu, tv)
            p_base, n_base = _snap_to_bvh(sbvh, p_raw, d_raw, offset=lift)
            is_edge = (iu == 0 or iu == nu or iv == 0 or iv == nv)
            t_loc = thick * (0.78 if (edge_taper and is_edge) else 1.0)
            vt = bm.verts.new(p_base + n_base * t_loc)
            vb = bm.verts.new(p_base - n_base * 0.0004)
            vert_side[vt] = side_val
            vert_side[vb] = side_val
            t_row.append(vt)
            b_row.append(vb)
        top_grid.append(t_row)
        bot_grid.append(b_row)

    faces = []
    # Top visible surface
    for iv in range(nv):
        va = v0 + (v1 - v0) * (iv / float(nv))
        vb = v0 + (v1 - v0) * ((iv + 1) / float(nv))
        for iu in range(nu):
            ua = u0 + (u1 - u0) * (iu / float(nu))
            ub = u0 + (u1 - u0) * ((iu + 1) / float(nu))
            f = _qface(
                bm, uv_layer,
                (top_grid[iv][iu], top_grid[iv][iu + 1], top_grid[iv + 1][iu + 1], top_grid[iv + 1][iu]),
                ((ua, va), (ub, va), (ub, vb), (ua, vb)),
                flip=flip_front,
            )
            if f is not None:
                faces.append(f)

    # Perimeter beveled side walls (connects top boundary cleanly down to shell surface!)
    def _wall(a0, a1, b1, b0, uv_a, uv_b):
        f = _qface(bm, uv_layer, (a0, a1, b1, b0), (uv_a, uv_b, uv_b, uv_a), flip=flip_front)
        if f is not None:
            faces.append(f)

    for iu in range(nu):
        ua = u0 + (u1 - u0) * (iu / float(nu))
        ub = u0 + (u1 - u0) * ((iu + 1) / float(nu))
        _wall(bot_grid[0][iu], bot_grid[0][iu + 1], top_grid[0][iu + 1], top_grid[0][iu], (ua, v0), (ub, v0))
        _wall(top_grid[nv][iu], top_grid[nv][iu + 1], bot_grid[nv][iu + 1], bot_grid[nv][iu], (ua, v1), (ub, v1))
    for iv in range(nv):
        va = v0 + (v1 - v0) * (iv / float(nv))
        vb = v0 + (v1 - v0) * ((iv + 1) / float(nv))
        _wall(top_grid[iv][0], top_grid[iv + 1][0], bot_grid[iv + 1][0], bot_grid[iv][0], (u0, va), (u0, vb))
        _wall(bot_grid[iv][nu], bot_grid[iv + 1][nu], top_grid[iv + 1][nu], top_grid[iv][nu], (u1, va), (u1, vb))

    bmesh.ops.recalc_face_normals(bm, faces=faces)
    return top_grid


def _add_3d_eyelet(bm, uv_layer, center, normal, radius=0.0030, thick=0.0014, sides=6,
                   uv_box=(0.87, 0.53, 0.98, 0.73), vert_side=None, side_val=3.1,
                   rigid_groups=None, group_id=1):
    """Create a rigid 3D pure-quad metallic grommet/eyelet/rivet button (sides=6 -> 8 pure quads!)."""
    u0, v0, u1, v1 = uv_box
    uc, vc = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    ru, rv = 0.45 * (u1 - u0), 0.45 * (v1 - v0)
    n = normal.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(n.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    t1 = n.cross(ref).normalized()
    t2 = n.cross(t1).normalized()

    bot_r, top_r = [], []
    for k in range(sides):
        ang = 2.0 * math.pi * k / float(sides)
        d = t1 * math.cos(ang) + t2 * math.sin(ang)
        vb = bm.verts.new(center + d * radius - n * 0.0004)
        vt = bm.verts.new(center + d * (radius * 0.84) + n * thick)
        for v in (vb, vt):
            if vert_side is not None:
                vert_side[v] = side_val
            if rigid_groups is not None and group_id > 0:
                rigid_groups[v] = group_id
        bot_r.append(vb)
        top_r.append(vt)

    faces = []
    uv_ring = [
        (uc + ru * math.cos(2.0 * math.pi * k / sides), vc + rv * math.sin(2.0 * math.pi * k / sides))
        for k in range(sides)
    ]
    for k in range(sides):
        kn = (k + 1) % sides
        f = _qface(bm, uv_layer, (bot_r[k], bot_r[kn], top_r[kn], top_r[k]),
                   (uv_ring[k], uv_ring[kn], uv_ring[kn], uv_ring[k]))
        if f is not None:
            faces.append(f)

    # Pure-quad 6-gon cap (2 quads: (0,1,2,3) and (0,3,4,5)!)
    if sides == 6:
        for idxs in ((0, 1, 2, 3), (0, 3, 4, 5)):
            f = _qface(bm, uv_layer, tuple(top_r[i] for i in idxs), tuple(uv_ring[i] for i in idxs))
            if f is not None:
                faces.append(f)
    elif sides == 8:
        for idxs in ((0, 1, 6, 7), (1, 2, 5, 6), (2, 3, 4, 5)):
            f = _qface(bm, uv_layer, tuple(top_r[i] for i in idxs), tuple(uv_ring[i] for i in idxs))
            if f is not None:
                faces.append(f)
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    return faces


def _add_3d_box(bm, uv_layer, center, ax_x, ax_y, ax_z, hx, hy, hz, uv_box,
                vert_side=None, side_val=3.1, rigid_groups=None, group_id=0):
    """Create a clean 6-quad 3D oriented box (used for commando lugs, buckle bars, heel license plate)."""
    u0, v0, u1, v1 = uv_box
    x = ax_x.normalized() * hx
    y = ax_y.normalized() * hy
    z = ax_z.normalized() * hz
    # 8 corners: bottom (-z) 0..3, top (+z) 4..7
    pts = [
        center - x - y - z, center + x - y - z, center + x + y - z, center - x + y - z,
        center - x - y + z, center + x - y + z, center + x + y + z, center - x + y + z,
    ]
    vs = [bm.verts.new(p) for p in pts]
    for v in vs:
        if vert_side is not None:
            vert_side[v] = side_val
        if rigid_groups is not None and group_id > 0:
            rigid_groups[v] = group_id

    q_uv = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
    quad_defs = [
        (0, 3, 2, 1),  # bottom (-z)
        (4, 5, 6, 7),  # top (+z)
        (0, 1, 5, 4),  # front (-y)
        (2, 3, 7, 6),  # back (+y)
        (1, 2, 6, 5),  # right (+x)
        (3, 0, 4, 7),  # left (-x)
    ]
    faces = []
    for a, b, c, d in quad_defs:
        f = _qface(bm, uv_layer, (vs[a], vs[b], vs[c], vs[d]), q_uv)
        if f is not None:
            faces.append(f)
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    return faces


def _add_3d_pin_buckle(bm, uv_layer, center, normal, along_strap, across_strap,
                       length=0.017, width=0.022, bar_r=0.0018, uv_box=(0.87, 0.53, 0.98, 0.73),
                       vert_side=None, side_val=3.1, rigid_groups=None, group_id=1):
    """Create a rigid 3D antique-brass rectangular pin buckle (4 frame bars + central prong pin = 30 quads)."""
    n = normal.normalized()
    a = along_strap.normalized()
    c = across_strap.normalized()
    hl = length * 0.5
    hw = width * 0.5
    # Two longitudinal side rails
    for sgn in (-1.0, +1.0):
        _add_3d_box(bm, uv_layer, center + c * (sgn * hw), a, c, n, hl + bar_r, bar_r, bar_r * 0.9,
                    uv_box, vert_side, side_val, rigid_groups, group_id)
    # Two transverse end bars
    for sgn in (-1.0, +1.0):
        _add_3d_box(bm, uv_layer, center + a * (sgn * hl), a, c, n, bar_r, hw, bar_r * 0.9,
                    uv_box, vert_side, side_val, rigid_groups, group_id)
    # Central metallic prong pin resting cleanly over front bar!
    _add_3d_box(bm, uv_layer, center + n * (bar_r * 0.65), a, c, n, hl * 0.95, bar_r * 0.65, bar_r * 0.65,
                uv_box, vert_side, side_val, rigid_groups, group_id)


def _add_crossed_laces_and_bow(bm, uv_layer, sbvh, side, stations, lace_w=0.0055, lace_t=0.0020,
                               uv_lace=(0.67, 0.53, 0.82, 0.73), uv_aglet=(0.87, 0.53, 0.98, 0.73),
                               vert_side=None, side_val=3.1, rigid_groups=None, next_gid=1,
                               with_eyelets=True, eyelet_r=0.0028, eyelet_t=0.0014):
    """Add crisp 3D crossed shoelaces, optional rigid 3D metal eyelets, and a sculpted 3D tied bow!

    `stations` is a list of `(ly, z_approx, half_w)` from bottom eyelet row (near toe) to top eyelet row.
    """
    n_rows = len(stations)
    l_anchors, r_anchors, l_nors, r_nors = [], [], [], []
    for ly, z_est, hw in stations:
        # Snap left (medial, -hw) and right (lateral, +hw) eyelet points cleanly onto the shoe upper!
        pm, nm = _snap_to_bvh(sbvh, _foot_pt(-hw, ly, z_est, side), _foot_dir(-0.35, -0.55, 0.75, side), offset=0.0032)
        pl, nl = _snap_to_bvh(sbvh, _foot_pt(+hw, ly, z_est, side), _foot_dir(+0.35, -0.55, 0.75, side), offset=0.0032)
        l_anchors.append(pm); l_nors.append(nm)
        r_anchors.append(pl); r_nors.append(nl)

        if with_eyelets:
            _add_3d_eyelet(bm, uv_layer, pm, nm, radius=eyelet_r, thick=eyelet_t, sides=6,
                           uv_box=uv_aglet, vert_side=vert_side, side_val=side_val,
                           rigid_groups=rigid_groups, group_id=next_gid)
            next_gid += 1
            _add_3d_eyelet(bm, uv_layer, pl, nl, radius=eyelet_r, thick=eyelet_t, sides=6,
                           uv_box=uv_aglet, vert_side=vert_side, side_val=side_val,
                           rigid_groups=rigid_groups, group_id=next_gid)
            next_gid += 1

    def _lace_span(p0, n0, p1, n1, arch_lift=0.0028):
        pm_raw = p0.lerp(p1, 0.5)
        nm_raw = n0.lerp(n1, 0.5).normalized()
        ps, ns = _snap_to_bvh(sbvh, pm_raw, nm_raw, offset=0.0046 + arch_lift)
        pts = [p0 + n0 * 0.0016, ps, p1 + n1 * 0.0016]
        nrs = [n0, ns, n1]
        _add_3d_ribbon(bm, uv_layer, pts, nrs, lace_w, lace_t, uv_lace, vert_side, side_val)

    # Bottom horizontal bar lace across first eyelet pair
    _lace_span(l_anchors[0], l_nors[0], r_anchors[0], r_nors[0], arch_lift=0.0018)
    # Crisscrossing X-laces up to top eyelet pair (alternating over/under lift for realism!)
    for r in range(n_rows - 1):
        _lace_span(l_anchors[r], l_nors[r], r_anchors[r + 1], r_nors[r + 1], arch_lift=0.0022)
        _lace_span(r_anchors[r], r_nors[r], l_anchors[r + 1], l_nors[r + 1], arch_lift=0.0038)

    # Sculpted 3D tied bow knot + twin arched bow loops + twin hanging lace ends with rigid aglets!
    top_ly, top_z, _ = stations[-1]
    knot_p, knot_n = _snap_to_bvh(
        sbvh,
        _foot_pt(0.0, top_ly + 0.002, top_z + 0.004, side),
        _foot_dir(0.0, -0.68, 0.73, side),
        offset=0.0058,
    )
    f_lat = _foot_dir(1.0, 0.0, 0.0, side)
    f_up = knot_n.cross(f_lat)
    if f_up.z < 0.0:
        f_up = -f_up
    f_up.normalize()
    f_lat = f_up.cross(knot_n).normalized()

    # Center bow knot (clean compact 3D block!)
    _add_3d_box(bm, uv_layer, knot_p, f_lat, f_up, knot_n, 0.0045, 0.0038, 0.0032, uv_lace, vert_side, side_val)

    # Left & Right sculpted 3D bow loops
    for sgn in (-1.0, +1.0):
        loop_pts, loop_nrs = [], []
        for s in range(5):
            ang = math.pi * (s / 4.0)
            dl = sgn * (0.004 + 0.022 * math.sin(ang))
            du = 0.004 * math.sin(ang) + 0.007 * math.sin(2.0 * ang) * 0.5
            dn = 0.001 + 0.007 * math.sin(ang)
            loop_pts.append(knot_p + f_lat * dl + f_up * du + knot_n * dn)
            loop_nrs.append((knot_n * 0.8 + f_up * 0.4 + f_lat * (sgn * 0.2)).normalized())
        _add_3d_ribbon(bm, uv_layer, loop_pts, loop_nrs, lace_w * 0.92, lace_t * 0.90, uv_lace, vert_side, side_val)

        # Hanging lace tail curving cleanly down the side of the instep + rigid metallic aglet!
        tail_pts, tail_nrs = [], []
        for s in range(3):
            t = s / 2.0
            dl = sgn * (0.005 + 0.017 * t)
            du = -0.003 - 0.020 * (t ** 1.25)
            dn = 0.002 + 0.004 * math.sin(t * math.pi)
            p_t = knot_p + f_lat * dl + f_up * du + knot_n * dn
            p_s, n_s = _snap_to_bvh(sbvh, p_t, (knot_n + f_lat * (sgn * 0.35)).normalized(), offset=0.0048)
            tail_pts.append(p_s); tail_nrs.append(n_s)
        _add_3d_ribbon(bm, uv_layer, tail_pts, tail_nrs, lace_w * 0.82, lace_t * 0.85, uv_lace, vert_side, side_val)
        # Rigid metallic aglet tip at end of lace tail
        ag_dir = (tail_pts[-1] - tail_pts[-2]).normalized()
        ag_lat = tail_nrs[-1].cross(ag_dir).normalized()
        _add_3d_box(bm, uv_layer, tail_pts[-1] + ag_dir * 0.0030, ag_dir, ag_lat, tail_nrs[-1],
                    0.0038, 0.0015, 0.0013, uv_aglet, vert_side, side_val, rigid_groups, next_gid)
        next_gid += 1

    return next_gid


# =====================================================================
# CORE PURE-QUAD CLOSED SHOE SHELL ENGINE (ANATOMICAL FEMININE LAST!)
# =====================================================================
def _eval_feminine_last_perimeter(k, ly_toe=-0.165, ly_heel=+0.102,
                                  width_scale=1.00, toe_point=0.0, heel_w_scale=1.00):
    """Evaluate smooth anatomical feminine shoe-last plan contour (lx, ly) for k in 0..23.

    Asymmetrically contoured around the anatomical medial big toe (bare big toe reaches
    lx=-0.035 at ly=-0.14, lx=-0.031 at ly=-0.15) with a graceful lateral pinky sweep.
    """
    t_len = (-0.165 - ly_toe)  # extra toe length (e.g., +0.005 for sleek almond loafer)
    h_ext = (ly_heel - 0.102)  # extra heel projection (e.g., +0.006 for running sneaker)
    stations = [
        (ly_toe,              0.000, 0.000),  # 0:  toe tip center
        (ly_toe + 0.012,      0.037 * (1.0 - 0.12 * toe_point), 0.023 * (1.0 - 0.22 * toe_point)),  # 1:  asym big-toe curve
        (-0.134 - 0.35*t_len, 0.045 * (1.0 - 0.07 * toe_point), 0.039 * (1.0 - 0.09 * toe_point)),  # 2:  front toe box
        (-0.112,              0.048, 0.047),  # 3:  mid toe box
        (-0.092,              0.049, 0.050),  # 4:  EXACT ball / ToeBase bend line!
        (-0.072,              0.045, 0.049),  # 5:  posterior ball
        (-0.048,              0.039, 0.045),  # 6:  anterior arch waist
        (-0.020,              0.036, 0.043),  # 7:  medial arch waist
        (+0.010,              0.037, 0.042),  # 8:  front ankle / heel waist
        (+0.038,              0.038, 0.041),  # 9:  malleolus / heel seat
        (+0.068 + 0.35*h_ext, 0.037 * heel_w_scale, 0.039 * heel_w_scale),  # 10: mid heel cup
        (ly_heel - 0.011,     0.026 * heel_w_scale, 0.027 * heel_w_scale),  # 11: rear heel curve
        (ly_heel,             0.000, 0.000),  # 12: heel back center
    ]
    if k == 0:
        return (-0.010 * (1.0 - 0.35 * toe_point), ly_toe)
    if k == 12:
        return (0.0, ly_heel)
    if k < 12:
        ly, _, wo = stations[k]
        return (+wo * width_scale, ly)
    else:
        s = 24 - k
        ly, wi, _ = stations[s]
        return (-wi * width_scale, ly)


def _build_closed_shoe_pair(
    bm, uv_layer, bvhs,
    sole_bot_fn,
    sole_mid_fn,
    welt_z_fn,
    sole_flare_fn,
    welt_ledge=0.0022,
    ly_toe=-0.164,
    ly_heel=+0.102,
    width_scale=1.00,
    heel_w_scale=1.00,
    toe_point=0.0,
    vamp_height_scale=1.00,
    collar_z_fn=None,
    throat_ly=-0.016,
    shaft_rings=(),
    collar_roll_thick=0.0032,
    collar_inner_drop=0.018,
    min_foot_clear=0.0052,
):
    """Build a complete left+right pair of 100% pure-quad watertight closed shoes.

    Returns dict with outer_set, vert_side, hem_pair_bm, top_rings, welt_rings, sole_rings.
    """
    outer_set = set()
    vert_side = {}
    hem_pair_bm = {}
    top_rings = {}
    welt_rings = {}
    sole_rings = {}
    n = 24

    if collar_z_fn is None:
        collar_z_fn = lambda ang: 0.068 + 0.010 * math.cos(ang) ** 2

    # Base 24-point plan perimeter
    perim_xy = [
        _eval_feminine_last_perimeter(k, ly_toe=ly_toe, ly_heel=ly_heel,
                                      width_scale=width_scale, toe_point=toe_point,
                                      heel_w_scale=heel_w_scale)
        for k in range(n)
    ]

    # Precompute smooth ankle-collar target oval around ankle center (lx=0, ly=+0.032)
    has_shaft = len(shaft_rings) > 0

    def _collar_pt_local(k):
        # k=0 front throat, k=6 lateral malleolus, k=12 Achilles heel, k=18 medial malleolus
        ang = 2.0 * math.pi * k / float(n)
        sa, ca = math.sin(ang), math.cos(ang)
        z_c = collar_z_fn(ang)
        # Ankle cross-section radii around (lx=0, ly=0.032) with generous sleek clearance
        rx = (0.038 if has_shaft else 0.037) if sa >= 0.0 else (0.037 if has_shaft else 0.036)
        ry_f = 0.046 if has_shaft else (0.032 - throat_ly)
        ry_b = 0.046 if has_shaft else 0.044
        lx = sa * rx
        ly = 0.032 - ca * (ry_f if ca >= 0.0 else ry_b)
        return lx, ly, z_c

    # Upper height rings from featherline (t=0) up to collar rim (t=1):
    # 6 smooth stations ensure clean articulation across toe box, toe-flex y_ball, and vamp!
    upper_ts = [0.16, 0.34, 0.52, 0.70, 0.86, 1.00]

    for side in (+1.0, -1.0):
        flip = (side < 0.0)
        bvh_f = bvhs["left"] if side > 0.0 else bvhs["right"]
        shell_faces = []
        shoe_outer_verts = []

        def _mk_v(co, is_outer=True):
            v = bm.verts.new(co)
            vert_side[v] = side
            if is_outer:
                outer_set.add(v)
                shoe_outer_verts.append(v)
            return v

        # --- 1. Outsole & Midsole / Foxing / Welt Stack (4 rings: bot -> mid -> welt_out -> featherline) ---
        r_bot, r_mid, r_welt, r_feath = [], [], [], []
        for k in range(n):
            lx, ly = perim_xy[k]
            fl = sole_flare_fn(lx, ly, k)
            zb = sole_bot_fn(lx, ly, k)
            zm = sole_mid_fn(lx, ly, k)
            zw = welt_z_fn(lx, ly, k)

            # Radial direction in foot plane for clean midsole flare & featherline inset
            rad = Vector((lx, ly - 0.020))
            rn = rad.normalized() if rad.length > 1e-5 else Vector((0.0, -1.0))

            r_bot.append(_mk_v(_foot_pt(lx + rn.x * fl * 0.85, ly + rn.y * fl * 0.85, zb, side)))
            r_mid.append(_mk_v(_foot_pt(lx + rn.x * fl, ly + rn.y * fl, zm, side)))
            r_welt.append(_mk_v(_foot_pt(lx + rn.x * (fl * 0.45 + welt_ledge), ly + rn.y * (fl * 0.45 + welt_ledge), zw, side)))
            r_feath.append(_mk_v(_foot_pt(lx, ly, zw + 0.0014, side)))

        # Watertight pure-quad sole bottom fill (Island 2B-left: u:0.54..0.75, v:0.25..0.47)
        def _sole_z(co, k_ref, is_center=False):
            # Evaluate sole bottom height cleanly at interior sole points
            lx_p, ly_p = perim_xy[k_ref]
            return sole_bot_fn(0.0 if is_center else lx_p * 0.78, ly_p, k_ref)

        sole_faces = _fill_24gon_sole(
            bm, uv_layer, r_bot, _sole_z,
            uv_box=(0.545, 0.255, 0.745, 0.465),
            flip=not flip,  # outward normal points -Z!
            tag_outer=outer_set, vert_side=vert_side, side_val=side,
        )
        shell_faces.extend(sole_faces)

        # Bridge Midsole/Foxing/Welt sidewall into Island 2A (u:0.54..0.99, v:0.01..0.22)
        shell_faces.extend(_bridge_uv_rings(bm, uv_layer, r_bot,   r_mid,   0.54, 0.99, 0.015, 0.095, seam_k=12, flip=flip))
        shell_faces.extend(_bridge_uv_rings(bm, uv_layer, r_mid,   r_welt,  0.54, 0.99, 0.095, 0.185, seam_k=12, flip=flip))
        shell_faces.extend(_bridge_uv_rings(bm, uv_layer, r_welt,  r_feath, 0.54, 0.99, 0.185, 0.220, seam_k=12, flip=flip))

        sole_rings[side] = r_bot
        welt_rings[side] = r_welt

        # --- 2. Sculpted Shoe Upper (Featherline -> Toe Dome -> Vamp -> Quarters -> Ankle Collar!) ---
        upper_rings = [r_feath]
        n_total_up = len(upper_ts) + len(shaft_rings)

        for idx_u, t in enumerate(upper_ts):
            ring = []
            for k in range(n):
                lx0, ly0 = perim_xy[k]
                zw0 = welt_z_fn(lx0, ly0, k) + 0.0014
                lx1, ly1, zc1 = _collar_pt_local(k)

                ang = 2.0 * math.pi * k / float(n)
                front_w = max(0.0, math.cos(ang)) ** 1.35   # 1.0 at toe/vamp, 0.0 at sides/heel
                heel_w = max(0.0, -math.cos(ang)) ** 1.40   # 1.0 at heel back

                # Shaped XY progression: vertical toe-wall rise first (t<0.18), then smooth dome & vamp sweep!
                e_xy_front = smoothstep(0.11, 1.00, t) ** 1.08
                e_xy_side = smoothstep(0.05, 1.00, t) ** (0.95 if has_shaft else 1.15)
                e_xy = e_xy_front * front_w + e_xy_side * (1.0 - front_w)

                lx = lx0 * (1.0 - e_xy) + lx1 * e_xy
                ly = ly0 * (1.0 - e_xy) + ly1 * e_xy

                # Subtle sculpted heel counter convexity & forefoot toe-box shoulder fullness!
                heel_bulge = (0.0020 if has_shaft else 0.0045) * math.sin(t * math.pi) * heel_w
                ly += heel_bulge
                if k not in (0, 12):
                    lat_full = 0.0032 * math.sin(t * math.pi) * (1.0 - 0.5 * heel_w) * (1.0 - 0.35 * toe_point)
                    lx += (lat_full if lx >= 0.0 else -lat_full)

                # Sculpted dorsal shoe-last height curve over toes -> ball -> high instep -> collar!
                t_foot = max(0.0, min(1.0, (ly - ly_toe) / max(0.032 - ly_toe, 1e-4)))
                z_dorsal_env = (
                    0.026 + 0.012 * smoothstep(0.0, 0.16, t_foot)
                    + 0.044 * (t_foot ** 1.35)
                ) * vamp_height_scale
                z_lin = zw0 + (zc1 - zw0) * (t ** 0.88)
                dome_blend = front_w * math.sin(t * math.pi) * 0.65
                z_val = z_lin * (1.0 - dome_blend) + max(z_lin, z_dorsal_env) * dome_blend
                if idx_u == 0:
                    z_val = max(z_val, zw0 + 0.0115 * vamp_height_scale)

                ring.append(_mk_v(_foot_pt(lx, ly, z_val, side)))
            upper_rings.append(ring)

        # --- 3. Optional High-Top / Boot Ankle Shaft Rings (smoothly hugging lower shin!) ---
        for sh_idx, (sh_z, sh_rad_off, sh_back_dip) in enumerate(shaft_rings):
            ring = []
            cx_l, cy_l, rx_in, rx_out, ry_f, ry_b, exp_l = P.sample_leg(max(0.084, min(0.22, sh_z)))
            for k in range(n):
                ang = 2.0 * math.pi * k / float(n)
                sa, ca = math.sin(ang), math.cos(ang)
                rx = (rx_out if sa >= 0.0 else rx_in) + sh_rad_off
                ry = (ry_f if ca >= 0.0 else ry_b) + sh_rad_off
                z_cur = sh_z - sh_back_dip * max(0.0, -ca) ** 1.6
                p_w = Vector((side * (cx_l + sa * rx), cy_l - ca * ry, z_cur))
                ring.append(_mk_v(p_w))
            upper_rings.append(ring)

        # Bridge all upper rings cleanly into Island 1 (u:0.01..0.51, v:0.01..0.47)
        for r_i in range(len(upper_rings) - 1):
            va = 0.012 + 0.456 * (r_i / float(n_total_up))
            vb = 0.012 + 0.456 * ((r_i + 1) / float(n_total_up))
            shell_faces.extend(
                _bridge_uv_rings(bm, uv_layer, upper_rings[r_i], upper_rings[r_i + 1],
                                 0.012, 0.508, va, vb, seam_k=12, flip=flip)
            )

        # --- 4. Smooth Foot-BVH Clearance Guard on Perimeter & Upper Shell (Zero Toe-Glove Lumpiness, Zero Clipping!) ---
        # First ensure featherline & sole perimeter stay strictly outside any medial big-toe/lateral foot skin in XY!
        for k in range(n):
            vf = r_feath[k]
            loc, nor, _, _ = bvh_f.find_nearest(vf.co)
            if loc is not None:
                nn = nor.normalized()
                signed = (vf.co - loc).dot(nn)
                if signed < min_foot_clear:
                    push_xy = Vector((nn.x, nn.y, 0.0))
                    if push_xy.length > 0.15:
                        push_xy.normalize()
                        d_xy = push_xy * ((min_foot_clear - signed) + 0.0014)
                        for ring_r in (r_feath, r_welt, r_mid, r_bot):
                            ring_r[k].co += d_xy

        # Protect outsole/midsole rings (r_bot, r_mid, r_welt) so soles stay razor-crisp!
        sole_protected = set(r_bot) | set(r_mid) | set(r_welt) | set(r_feath)
        upper_moveable = [v for r in upper_rings[1:] for v in r]
        for _ in range(4):
            for v in upper_moveable:
                loc, nor, _, _ = bvh_f.find_nearest(v.co)
                if loc is not None:
                    nn = nor.normalized()
                    signed = (v.co - loc).dot(nn)
                    # Extra clearance right over the toe-flex & ankle-front creases!
                    req_c = min_foot_clear + (0.0014 if (-0.115 < v.co.y < -0.060 and v.co.z > 0.015) else 0.0)
                    if signed < req_c:
                        v.co = loc + nn * req_c
            # Face-center clearance check on upper faces
            push = {}
            for f in shell_faces:
                if any(v in sole_protected for v in f.verts):
                    continue
                fc = f.calc_center_median()
                loc, nor, _, _ = bvh_f.find_nearest(fc)
                if loc is not None:
                    nn = nor.normalized()
                    signed = (fc - loc).dot(nn)
                    if signed < min_foot_clear - 0.0008:
                        need = (min_foot_clear - 0.0008 - signed) * 1.15
                        for v in f.verts:
                            if v not in sole_protected:
                                prev = push.get(v)
                                push[v] = (nn * need) if prev is None else (prev + nn * need * 0.5)
            for v, dv in push.items():
                v.co += dv

        # Gentle volume-preserving smoothing on middle upper rings ONLY (keeps welt & collar razor crisp!)
        mid_smooth_verts = set()
        for r in upper_rings[2:-1]:
            mid_smooth_verts.update(r)
        if mid_smooth_verts:
            taubin_smooth_bm(bm, iterations=2, lam=0.22, mu=-0.23,
                             mask_fn=lambda v: 1.0 if v in mid_smooth_verts else 0.0)
            # Final clearance safety pass after smoothing
            for v in upper_moveable:
                loc, nor, _, _ = bvh_f.find_nearest(v.co)
                if loc is not None:
                    nn = nor.normalized()
                    if (v.co - loc).dot(nn) < min_foot_clear:
                        v.co = loc + nn * min_foot_clear

        # Orient outer shell strictly outward!
        _orient_faces_outward(
            bm, shell_faces,
            lambda c: _foot_pt(0.0, max(ly_toe + 0.02, min(ly_heel - 0.02, c.y)), max(0.012, min(c.z, 0.085)), side),
        )

        # --- 5. Shading-Separated Rolled Inner Collar Lining (Zero Dark Rim Bleeding, Zero Hollow Void!) ---
        top_r = upper_rings[-1]
        top_rings[side] = top_r
        # Compute collar center for clean inward thickness roll
        c_top = sum((v.co for v in top_r), Vector((0.0, 0.0, 0.0))) / float(n)
        dup_rim, lip_in, deep_in = [], [], []
        for v_out in top_r:
            in_dir = Vector((c_top.x - v_out.co.x, c_top.y - v_out.co.y, 0.0))
            in_dir = in_dir.normalized() if in_dir.length > 1e-5 else Vector((0.0, 0.0, 0.0))

            v_dup = _mk_v(v_out.co.copy(), is_outer=False)
            p_lip = v_out.co + in_dir * collar_roll_thick + Vector((0.0, 0.0, 0.0010))
            p_deep = v_out.co + in_dir * (collar_roll_thick * 1.15) - Vector((0.0, 0.0, collar_inner_drop))
            # Keep inner lining gently clear of bare ankle skin so inner face never clips outside either!
            for p_cand in (p_lip, p_deep):
                loc, nor, _, _ = bvh_f.find_nearest(p_cand)
                if loc is not None:
                    nn = nor.normalized()
                    if (p_cand - loc).dot(nn) < 0.0020:
                        p_cand[:] = loc + nn * 0.0020

            v_lip = _mk_v(p_lip, is_outer=False)
            v_deep = _mk_v(p_deep, is_outer=False)
            hem_pair_bm[v_dup] = v_out
            hem_pair_bm[v_lip] = v_out
            hem_pair_bm[v_deep] = v_out
            dup_rim.append(v_dup)
            lip_in.append(v_lip)
            deep_in.append(v_deep)

        lin_faces = []
        lin_faces.extend(_bridge_uv_rings(bm, uv_layer, dup_rim, lip_in,  0.515, 0.625, 0.515, 0.610, seam_k=12, flip=flip))
        lin_faces.extend(_bridge_uv_rings(bm, uv_layer, lip_in,  deep_in, 0.515, 0.625, 0.610, 0.745, seam_k=12, flip=flip))
        # Orient inner lining faces inward-facing cleanly (lip top faces +Z, inner wall faces ankle center)
        bmesh.ops.recalc_face_normals(bm, faces=lin_faces)

    return dict(
        outer_set=outer_set,
        vert_side=vert_side,
        hem_pair_bm=hem_pair_bm,
        top_rings=top_rings,
        welt_rings=welt_rings,
        sole_rings=sole_rings,
    )


def _finalize_footwear_object(bm, name, outer_set, vert_side, hem_pair_bm, rigid_groups):
    """Convert bmesh to Blender Object, attach skinning metadata attributes, and verify pure-quad topology."""
    bm.verts.ensure_lookup_table()
    v_to_idx = {v: i for i, v in enumerate(bm.verts)}

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()

    for p in me.polygons:
        p.use_smooth = True

    n_v = len(me.vertices)
    a_out = me.attributes.new("cloth_outer", "FLOAT", "POINT")
    a_out.data.foreach_set("value", [1.0 if v_to_idx_inv else 0.0 for v_to_idx_inv in _outer_flags(n_v, v_to_idx, outer_set)])

    side_vals = [0.0] * n_v
    for v, sv in vert_side.items():
        idx = v_to_idx.get(v)
        if idx is not None:
            side_vals[idx] = float(sv)
    a_side = me.attributes.new("cloth_side", "FLOAT", "POINT")
    a_side.data.foreach_set("value", side_vals)

    hem_vals = [-1] * n_v
    for v_in, v_out in hem_pair_bm.items():
        i_in = v_to_idx.get(v_in)
        i_out = v_to_idx.get(v_out)
        if i_in is not None and i_out is not None:
            hem_vals[i_in] = int(i_out)
    a_hem = me.attributes.new("hem_pair", "INT", "POINT")
    a_hem.data.foreach_set("value", hem_vals)

    rg_vals = [0] * n_v
    for v, gid in rigid_groups.items():
        idx = v_to_idx.get(v)
        if idx is not None:
            rg_vals[idx] = int(gid)
    a_rg = me.attributes.new("rigid_group", "INT", "POINT")
    a_rg.data.foreach_set("value", rg_vals)

    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)

    st = mesh_stats(obj)
    assert st["tri_faces"] == 0, f"{name} has {st['tri_faces']} triangle faces!"
    assert st["ngons"] == 0, f"{name} has {st['ngons']} ngons!"
    assert st["non_manifold"] == 0, f"{name} has {st['non_manifold']} non-manifold edges!"
    print(f"[footwear] Built {name:32s}: {st['tris']:4d} tris ({st['verts']:4d} verts, 100% pure quads)", flush=True)
    return obj


def _outer_flags(n_v, v_to_idx, outer_set):
    flags = [False] * n_v
    for v in outer_set:
        idx = v_to_idx.get(v)
        if idx is not None:
            flags[idx] = True
    return flags


# =====================================================================
# 1. ATHLETIC RUNNING SNEAKERS (`Cloth_Shoes_01_AthleticSneakers`)
# =====================================================================
def build_athletic_sneakers(body_obj, bvhs):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Sculpted flared running sneaker midsole: thick cushioned heel crash-pad -> streamlined forefoot toe spring!
    def sole_bot(lx, ly, k):
        toe_spring = 0.0055 * smoothstep(-0.118, -0.165, ly)
        heel_bevel = 0.0040 * smoothstep(+0.082, +0.108, ly)
        arch_lift = 0.0022 * gauss(ly, -0.025, 0.032)
        return -0.0125 + toe_spring + heel_bevel + arch_lift

    def sole_mid(lx, ly, k):
        return sole_bot(lx, ly, k) + 0.0045

    def welt_z(lx, ly, k):
        # Classic chunky running midsole heel stack tapering sleekly toward toe!
        heel_stack = 0.0125 * smoothstep(-0.060, +0.095, ly)
        toe_cap_rise = 0.0040 * smoothstep(-0.125, -0.165, ly)
        return 0.0065 + heel_stack + toe_cap_rise

    def sole_flare(lx, ly, k):
        # Dynamic athletic flared heel & ball stabilizer midsole!
        return 0.0038 + 0.0048 * smoothstep(-0.020, +0.105, ly) + 0.0018 * gauss(ly, -0.092, 0.030)

    def collar_z(ang):
        # Low-top athletic ankle collar: dips gracefully below malleoli (z=0.062), rises at Achilles (0.080) & throat (0.075)!
        ca = math.cos(ang)
        if ca >= 0.0:
            return 0.062 + 0.014 * (ca ** 1.6)
        return 0.062 + 0.019 * ((-ca) ** 1.5)

    sh = _build_closed_shoe_pair(
        bm, uv_layer, bvhs,
        sole_bot_fn=sole_bot, sole_mid_fn=sole_mid, welt_z_fn=welt_z, sole_flare_fn=sole_flare,
        welt_ledge=0.0016, ly_toe=-0.164, ly_heel=+0.108, width_scale=1.02, heel_w_scale=1.04,
        toe_point=0.10, vamp_height_scale=1.02, collar_z_fn=collar_z, throat_ly=-0.022,
        collar_roll_thick=0.0045, collar_inner_drop=0.018, min_foot_clear=0.0054,
    )
    outer_set, vert_side, hem_pair_bm = sh["outer_set"], sh["vert_side"], sh["hem_pair_bm"]
    rigid_groups, next_gid = {}, 1

    for side in (+1.0, -1.0):
        sv_det = 3.1 * side
        sbvh = _build_shell_bvh(bm, outer_set, vert_side, side)
        flip_s = (side < 0.0)

        # 1. Molded Coral-Orange 3D Heel Counter Stabilizer Clip wrapping back of heel (clean lift, zero poke!)
        _add_surface_overlay_3d(
            bm, uv_layer, sbvh,
            lambda tu, tv, s=side: _foot_pt(0.044 * math.sin((tu - 0.5) * 2.10), 0.064 + 0.045 * math.cos((tu - 0.5) * 2.10), 0.020 + 0.030 * tv, s),
            lambda tu, tv, s=side: _foot_dir(math.sin((tu - 0.5) * 2.10), math.cos((tu - 0.5) * 2.10), 0.10, s),
            nu=6, nv=2, lift=0.0014, thick=0.0024, uv_box=(0.185, 0.52, 0.325, 0.74),
            vert_side=vert_side, side_val=sv_det, flip_front=flip_s,
        )

        # 2. Dynamic Swept Cobalt-Navy Athletic Side Wing Overlays (tapered sporty diagonal swoosh contour!)
        for lat_sgn in (+1.0, -1.0):
            _add_surface_overlay_3d(
                bm, uv_layer, sbvh,
                lambda tu, tv, s=side, ls=lat_sgn: _foot_pt(
                    ls * 0.048,
                    -0.072 + 0.092 * tu + 0.018 * tv,
                    0.020 + 0.014 * (tu ** 1.2) + (0.014 + 0.016 * (1.0 - tu * 0.45)) * tv,
                    s,
                ),
                lambda tu, tv, s=side, ls=lat_sgn: _foot_dir(ls * 0.90, -0.10, 0.42, s),
                nu=4, nv=2, lift=0.0013, thick=0.0020, uv_box=(0.015, 0.52, 0.155, 0.74),
                vert_side=vert_side, side_val=sv_det, flip_front=(flip_s != (lat_sgn < 0)),
            )

        # 3. Sculpted Padded 3D Athletic Tongue rising cleanly up the instep!
        _add_surface_overlay_3d(
            bm, uv_layer, sbvh,
            lambda tu, tv, s=side: _foot_pt((tu - 0.5) * (0.034 + 0.008 * tv), -0.072 + 0.056 * tv, 0.036 + 0.046 * tv, s),
            lambda tu, tv, s=side: _foot_dir((tu - 0.5) * 0.30, -0.62, 0.76, s),
            nu=3, nv=4, lift=0.0014, thick=0.0034, uv_box=(0.365, 0.52, 0.485, 0.74),
            vert_side=vert_side, side_val=sv_det, flip_front=flip_s,
        )

        # 4. Crisp 3D Eyestay Facing Strips flanking the tongue (medial & lateral!)
        for lat_sgn in (+1.0, -1.0):
            _add_surface_overlay_3d(
                bm, uv_layer, sbvh,
                lambda tu, tv, s=side, ls=lat_sgn: _foot_pt(ls * (0.015 + 0.011 * tu + 0.004 * tv), -0.078 + 0.056 * tv, 0.034 + 0.038 * tv, s),
                lambda tu, tv, s=side, ls=lat_sgn: _foot_dir(ls * 0.48, -0.52, 0.70, s),
                nu=1, nv=4, lift=0.0014, thick=0.0020, uv_box=(0.015, 0.52, 0.155, 0.74),
                vert_side=vert_side, side_val=sv_det, flip_front=(flip_s != (lat_sgn < 0)),
            )

        # 5. Woven Navy/Coral Rear Heel Pull-Tab Loop!
        tab_pts, tab_nrs = [], []
        for s_i in range(4):
            t = s_i / 3.0
            ang_t = math.pi * t
            p_base, n_base = _snap_to_bvh(sbvh, _foot_pt(0.0, 0.095, 0.068 + 0.016 * math.sin(ang_t), side),
                                          _foot_dir(0.0, 1.0, 0.15, side), offset=0.0020 + 0.0065 * math.sin(ang_t))
            tab_pts.append(p_base); tab_nrs.append(n_base)
        _add_3d_ribbon(bm, uv_layer, tab_pts, tab_nrs, 0.010, 0.0024, (0.04, 0.80, 0.30, 0.97), vert_side, sv_det)

        # 6. 5 Pairs of Crisscrossed Flat White Athletic Laces + Tied 3D Bow + Aglets!
        lace_rows = [
            (-0.074, 0.042, 0.018),
            (-0.060, 0.049, 0.019),
            (-0.046, 0.056, 0.020),
            (-0.033, 0.064, 0.021),
            (-0.021, 0.072, 0.022),
        ]
        next_gid = _add_crossed_laces_and_bow(
            bm, uv_layer, sbvh, side, lace_rows, lace_w=0.0052, lace_t=0.0018,
            vert_side=vert_side, side_val=sv_det, rigid_groups=rigid_groups, next_gid=next_gid,
            with_eyelets=False,
        )

    return _finalize_footwear_object(bm, "Cloth_Shoes_01_AthleticSneakers", outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# 2. CLASSIC PENNY LOAFERS (`Cloth_Shoes_02_LeatherLoafers`)
# =====================================================================
def build_leather_loafers(body_obj, bvhs):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Sleek Goodyear-welted dress leather sole with distinct stacked low heel block & lifted arch waist!
    def sole_bot(lx, ly, k):
        heel_block = -0.0050 * smoothstep(+0.022, +0.042, ly)
        arch_waist = +0.0038 * gauss(ly, -0.012, 0.024)
        toe_spring = +0.0028 * smoothstep(-0.125, -0.170, ly)
        return -0.0075 + heel_block + arch_waist + toe_spring

    def sole_mid(lx, ly, k):
        return sole_bot(lx, ly, k) + 0.0035

    def welt_z(lx, ly, k):
        return 0.0045 + 0.0030 * smoothstep(+0.020, +0.065, ly)

    def sole_flare(lx, ly, k):
        # Slim tailored waist, crisp Goodyear storm welt edge around forefoot & heel!
        waist_tuck = -0.0018 * gauss(ly, -0.012, 0.026)
        return 0.0015 + waist_tuck

    def collar_z(ang):
        # Classic low-cut dress loafer collar: gracefully scooped sides (z=0.056), crisp heel (0.072) & vamp tongue (0.068)!
        ca = math.cos(ang)
        if ca >= 0.0:
            return 0.054 + 0.014 * (ca ** 1.4)
        return 0.054 + 0.019 * ((-ca) ** 1.4)

    sh = _build_closed_shoe_pair(
        bm, uv_layer, bvhs,
        sole_bot_fn=sole_bot, sole_mid_fn=sole_mid, welt_z_fn=welt_z, sole_flare_fn=sole_flare,
        welt_ledge=0.0028, ly_toe=-0.168, ly_heel=+0.102, width_scale=0.98, heel_w_scale=0.95,
        toe_point=0.45, vamp_height_scale=0.96, collar_z_fn=collar_z, throat_ly=-0.028,
        collar_roll_thick=0.0024, collar_inner_drop=0.016, min_foot_clear=0.0050,
    )
    outer_set, vert_side, hem_pair_bm = sh["outer_set"], sh["vert_side"], sh["hem_pair_bm"]
    rigid_groups = {}

    for side in (+1.0, -1.0):
        sv_det = 3.1 * side
        sbvh = _build_shell_bvh(bm, outer_set, vert_side, side)
        flip_s = (side < 0.0)

        # 1. Raised 3D Hand-Stitched Moccasin U-Apron Ridge running cleanly around forefoot vamp!
        apron_pts, apron_nrs = [], []
        for s_i in range(13):
            t = -1.0 + 2.0 * s_i / 12.0  # -1 medial -> 0 front toe crest -> +1 lateral
            ang_a = t * math.pi * 0.56
            lx_a = 0.032 * math.sin(ang_a)
            ly_a = -0.058 - 0.080 * math.cos(ang_a)
            z_a = 0.036 - 0.012 * math.cos(ang_a)
            p_s, n_s = _snap_to_bvh(sbvh, _foot_pt(lx_a, ly_a, z_a, side),
                                    _foot_dir(0.45 * math.sin(ang_a), -0.45 * math.cos(ang_a), 0.78, side),
                                    offset=0.0018)
            apron_pts.append(p_s); apron_nrs.append(n_s)
        _add_3d_ribbon(bm, uv_layer, apron_pts, apron_nrs, 0.0046, 0.0024, (0.185, 0.58, 0.325, 0.68), vert_side, sv_det)

        # 2. Iconic Sculpted 3D Penny-Keeper Saddle Strap wrapping cleanly across the arched instep!
        _add_surface_overlay_3d(
            bm, uv_layer, sbvh,
            lambda tu, tv, s=side: _foot_pt(0.044 * math.sin((tu - 0.5) * 2.50), -0.068 + 0.026 * tv, 0.018 + 0.042 * math.cos((tu - 0.5) * 2.50), s),
            lambda tu, tv, s=side: _foot_dir(math.sin((tu - 0.5) * 2.50) * 0.78, -0.25, max(0.25, math.cos((tu - 0.5) * 2.50)), s),
            nu=8, nv=2, lift=0.0016, thick=0.0024, uv_box=(0.015, 0.52, 0.155, 0.74),
            vert_side=vert_side, side_val=sv_det, flip_front=flip_s,
        )

        # 3. Sculpted Notched Vamp Tongue rising neatly behind the penny strap!
        _add_surface_overlay_3d(
            bm, uv_layer, sbvh,
            lambda tu, tv, s=side: _foot_pt((tu - 0.5) * 0.036, -0.046 + 0.024 * tv, 0.052 + 0.018 * tv, s),
            lambda tu, tv, s=side: _foot_dir((tu - 0.5) * 0.25, -0.58, 0.78, s),
            nu=3, nv=2, lift=0.0014, thick=0.0020, uv_box=(0.365, 0.52, 0.485, 0.74),
            vert_side=vert_side, side_val=sv_det, flip_front=flip_s,
        )

        # 4. Tailored Vertical Leather Heel Backstay Strip!
        _add_surface_overlay_3d(
            bm, uv_layer, sbvh,
            lambda tu, tv, s=side: _foot_pt((tu - 0.5) * 0.020, 0.098, 0.014 + 0.052 * tv, s),
            lambda tu, tv, s=side: _foot_dir((tu - 0.5) * 0.20, 0.96, 0.05, s),
            nu=2, nv=3, lift=0.0012, thick=0.0018, uv_box=(0.185, 0.52, 0.325, 0.74),
            vert_side=vert_side, side_val=sv_det, flip_front=flip_s,
        )

    return _finalize_footwear_object(bm, "Cloth_Shoes_02_LeatherLoafers", outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# 3. RUGGED LACE-UP WORK / COMBAT BOOTS (`Cloth_Shoes_03_LaceUpBoots`)
# =====================================================================
def build_lace_up_boots(body_obj, bvhs):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Heavy Goodyear-welted commando lug sole + distinct stacked work-boot heel block!
    def sole_bot(lx, ly, k):
        heel_block = -0.0040 * smoothstep(+0.020, +0.042, ly)
        arch_cut = +0.0048 * gauss(ly, -0.005, 0.022)
        toe_spring = +0.0028 * smoothstep(-0.125, -0.168, ly)
        return -0.0092 + heel_block + arch_cut + toe_spring

    def sole_mid(lx, ly, k):
        return sole_bot(lx, ly, k) + 0.0070

    def welt_z(lx, ly, k):
        return 0.0072 + 0.0028 * smoothstep(+0.025, +0.075, ly)

    def sole_flare(lx, ly, k):
        return 0.0038 + 0.0014 * smoothstep(+0.025, +0.085, ly)

    def collar_z(ang):
        # Base ankle-height transition ring before rising into the 3-ring mid-ankle boot shaft!
        return 0.082

    # 3 tailored mid-ankle shaft rings rising cleanly above the malleoli & tucking neatly under jeans/cargo cuffs!
    shaft_rings = [
        (0.096, 0.0068, 0.000),
        (0.110, 0.0064, 0.002),
        (0.124, 0.0062, 0.005),  # padded roll-top boot collar rim!
    ]

    sh = _build_closed_shoe_pair(
        bm, uv_layer, bvhs,
        sole_bot_fn=sole_bot, sole_mid_fn=sole_mid, welt_z_fn=welt_z, sole_flare_fn=sole_flare,
        welt_ledge=0.0038, ly_toe=-0.166, ly_heel=+0.106, width_scale=1.04, heel_w_scale=1.04,
        toe_point=0.05, vamp_height_scale=1.08, collar_z_fn=collar_z, throat_ly=-0.020,
        shaft_rings=shaft_rings, collar_roll_thick=0.0040, collar_inner_drop=0.018, min_foot_clear=0.0056,
    )
    outer_set, vert_side, hem_pair_bm = sh["outer_set"], sh["vert_side"], sh["hem_pair_bm"]
    rigid_groups, next_gid = {}, 1

    for side in (+1.0, -1.0):
        sv_det = 3.1 * side
        sbvh = _build_shell_bvh(bm, outer_set, vert_side, side)
        flip_s = (side < 0.0)

        # 1. Sculpted 3D Perimeter Commando Tread Lugs sitting flush with the chunky black rubber outsole!
        s_ring = sh["sole_rings"][side]
        for k in (2, 5, 10, 12, 14, 19, 22):
            p_k = s_ring[k].co
            p_prev = s_ring[(k - 1) % 24].co
            p_next = s_ring[(k + 1) % 24].co
            tng = (p_next - p_prev)
            tng.z = 0.0
            tng = tng.normalized() if tng.length > 1e-5 else Vector((0.0, 1.0, 0.0))
            out_n = Vector((tng.y, -tng.x, 0.0)) * (1.0 if side > 0 else -1.0)
            if (p_k - _foot_pt(0.0, 0.0, p_k.z, side)).dot(out_n) < 0:
                out_n = -out_n
            out_n.normalize()
            _add_3d_box(
                bm, uv_layer, p_k + out_n * 0.0004 + Vector((0.0, 0.0, 0.0032)),
                tng, out_n, Vector((0.0, 0.0, 1.0)),
                hx=0.0062, hy=0.0028, hz=0.0030,
                uv_box=(0.70, 0.80, 0.96, 0.96), vert_side=vert_side, side_val=sv_det,
            )

        # 2. Gusseted Leather Boot Tongue & Lace-Up Eyestay Facing Strips!
        # (Cap-toe burnish + double amber cap-toe stitching & heel counter seams live seamlessly on the shell UV!)
        _add_surface_overlay_3d(
            bm, uv_layer, sbvh,
            lambda tu, tv, s=side: _foot_pt((tu - 0.5) * 0.034, -0.074 + 0.058 * tv, 0.040 + 0.074 * tv, s),
            lambda tu, tv, s=side: _foot_dir((tu - 0.5) * 0.25, -0.82, 0.48 * (1.0 - tv) + 0.12, s),
            nu=2, nv=3, lift=0.0012, thick=0.0022, uv_box=(0.365, 0.52, 0.485, 0.74),
            vert_side=vert_side, side_val=sv_det, flip_front=flip_s,
        )
        for lat_sgn in (+1.0, -1.0):
            _add_surface_overlay_3d(
                bm, uv_layer, sbvh,
                lambda tu, tv, s=side, ls=lat_sgn: _foot_pt(ls * (0.015 + 0.012 * tu), -0.072 + 0.056 * tv, 0.038 + 0.068 * tv, s),
                lambda tu, tv, s=side, ls=lat_sgn: _foot_dir(ls * 0.45, -0.80, 0.36 * (1.0 - tv) + 0.10, s),
                nu=1, nv=3, lift=0.0014, thick=0.0018, uv_box=(0.365, 0.52, 0.485, 0.74),
                vert_side=vert_side, side_val=sv_det, flip_front=(flip_s != (lat_sgn < 0)),
            )

        # 3. Woven Amber-Striped Rear Boot Pull-Loop!
        tab_pts, tab_nrs = [], []
        for s_i in range(4):
            t = s_i / 3.0
            p_b, n_b = _snap_to_bvh(sbvh, _foot_pt(0.0, 0.078, 0.112 + 0.018 * math.sin(math.pi * t), side),
                                    _foot_dir(0.0, 1.0, 0.15, side), offset=0.0018 + 0.0055 * math.sin(math.pi * t))
            tab_pts.append(p_b); tab_nrs.append(n_b)
        _add_3d_ribbon(bm, uv_layer, tab_pts, tab_nrs, 0.010, 0.0022, (0.04, 0.80, 0.30, 0.97), vert_side, sv_det)

        # 4. 5 Pairs Rigid Antique-Brass Eyelets + Gold/Brown Braided Round Laces + Tied Bow (clears all pants hems!)
        boot_lace_rows = [
            (-0.072, 0.043, 0.019),
            (-0.059, 0.052, 0.020),
            (-0.046, 0.062, 0.021),
            (-0.034, 0.074, 0.021),
            (-0.024, 0.088, 0.020),
        ]
        next_gid = _add_crossed_laces_and_bow(
            bm, uv_layer, sbvh, side, boot_lace_rows, lace_w=0.0042, lace_t=0.0032,
            vert_side=vert_side, side_val=sv_det, rigid_groups=rigid_groups, next_gid=next_gid,
            with_eyelets=True, eyelet_r=0.0030, eyelet_t=0.0016,
        )

    return _finalize_footwear_object(bm, "Cloth_Shoes_03_LaceUpBoots", outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# 4. CLASSIC CANVAS HIGH-TOPS (`Cloth_Shoes_04_CanvasHighTops`)
# =====================================================================
def build_canvas_hightops(body_obj, bvhs):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Classic flat vulcanized rubber cupsole with tall perimeter foxing tape!
    def sole_bot(lx, ly, k):
        toe_spring = 0.0026 * smoothstep(-0.125, -0.166, ly)
        return -0.0105 + toe_spring

    def sole_mid(lx, ly, k):
        return sole_bot(lx, ly, k) + 0.0085

    def welt_z(lx, ly, k):
        return 0.0105 + 0.0025 * smoothstep(-0.120, -0.166, ly)

    def sole_flare(lx, ly, k):
        # Flat crisp vulcanized rubber foxing sidewall
        return 0.0024

    def collar_z(ang):
        return 0.076

    # 3 crisp high-top canvas shaft rings rising cleanly above the malleoli & tucking neatly under jeans/pants cuffs!
    shaft_rings = [
        (0.091, 0.0064, 0.000),
        (0.104, 0.0060, 0.002),
        (0.118, 0.0058, 0.004),
    ]

    sh = _build_closed_shoe_pair(
        bm, uv_layer, bvhs,
        sole_bot_fn=sole_bot, sole_mid_fn=sole_mid, welt_z_fn=welt_z, sole_flare_fn=sole_flare,
        welt_ledge=0.0020, ly_toe=-0.165, ly_heel=+0.104, width_scale=1.01, heel_w_scale=1.00,
        toe_point=0.12, vamp_height_scale=1.00, collar_z_fn=collar_z, throat_ly=-0.022,
        shaft_rings=shaft_rings, collar_roll_thick=0.0024, collar_inner_drop=0.016, min_foot_clear=0.0054,
    )
    outer_set, vert_side, hem_pair_bm = sh["outer_set"], sh["vert_side"], sh["hem_pair_bm"]
    rigid_groups, next_gid = {}, 1

    for side in (+1.0, -1.0):
        sv_det = 3.1 * side
        sbvh = _build_shell_bvh(bm, outer_set, vert_side, side)
        flip_s = (side < 0.0)

        # (Iconic glossy-satin cream rubber shell toe cap renders seamlessly on the smooth curved toe dome!)
        # 1. Iconic Rear Rubber Heel License-Plate Badge (rigid_group locked!)
        lic_p, lic_n = _snap_to_bvh(sbvh, _foot_pt(0.0, 0.108, 0.002, side), _foot_dir(0.0, 1.0, 0.0, side), offset=0.0014)
        _add_3d_box(
            bm, uv_layer, lic_p,
            _foot_dir(1.0, 0.0, 0.0, side), Vector((0.0, 0.0, 1.0)), lic_n,
            hx=0.013, hy=0.0070, hz=0.0016,
            uv_box=(0.68, 0.80, 0.98, 0.96), vert_side=vert_side, side_val=sv_det,
            rigid_groups=rigid_groups, group_id=next_gid,
        )
        next_gid += 1

        # 2. Vertical Rear Heel Canvas Binding Tape!
        _add_surface_overlay_3d(
            bm, uv_layer, sbvh,
            lambda tu, tv, s=side: _foot_pt((tu - 0.5) * 0.018, 0.095, 0.016 + 0.096 * tv, s),
            lambda tu, tv, s=side: _foot_dir((tu - 0.5) * 0.20, 0.98, 0.02, s),
            nu=1, nv=3, lift=0.0011, thick=0.0013, uv_box=(0.185, 0.52, 0.325, 0.74),
            vert_side=vert_side, side_val=sv_det, flip_front=flip_s,
        )

        # 3. Iconic Circular 3D Medial Ankle Patch Medallion (on inner ankle side, lx < 0)!
        med_p, med_n = _snap_to_bvh(sbvh, _foot_pt(-0.042, 0.026, 0.095, side), _foot_dir(-1.0, 0.0, 0.0, side), offset=0.0011)
        _add_3d_eyelet(
            bm, uv_layer, med_p, med_n, radius=0.0145, thick=0.0011, sides=8,
            uv_box=(0.03, 0.80, 0.30, 0.98), vert_side=vert_side, side_val=sv_det,
            rigid_groups=rigid_groups, group_id=next_gid,
        )
        next_gid += 1

        # 4. Canvas High-Top Tongue & Reinforced Stitched Eyestay Strips!
        _add_surface_overlay_3d(
            bm, uv_layer, sbvh,
            lambda tu, tv, s=side: _foot_pt((tu - 0.5) * 0.034, -0.078 + 0.060 * tv, 0.036 + 0.074 * tv, s),
            lambda tu, tv, s=side: _foot_dir((tu - 0.5) * 0.22, -0.82, 0.48 * (1.0 - tv) + 0.14, s),
            nu=2, nv=4, lift=0.0012, thick=0.0018, uv_box=(0.365, 0.52, 0.485, 0.74),
            vert_side=vert_side, side_val=sv_det, flip_front=flip_s,
        )
        for lat_sgn in (+1.0, -1.0):
            _add_surface_overlay_3d(
                bm, uv_layer, sbvh,
                lambda tu, tv, s=side, ls=lat_sgn: _foot_pt(ls * (0.014 + 0.011 * tu), -0.076 + 0.058 * tv, 0.034 + 0.068 * tv, s),
                lambda tu, tv, s=side, ls=lat_sgn: _foot_dir(ls * 0.42, -0.82, 0.36 * (1.0 - tv) + 0.10, s),
                nu=1, nv=4, lift=0.0013, thick=0.0014, uv_box=(0.365, 0.52, 0.485, 0.74),
                vert_side=vert_side, side_val=sv_det, flip_front=(flip_s != (lat_sgn < 0)),
            )

        # 5. 5 Pairs Brushed Silver Metal Eyelets + Flat Cream-White Crossed Laces + 3D Bow (clears all pants cuffs!)
        ht_lace_rows = [
            (-0.078, 0.040, 0.018),
            (-0.064, 0.049, 0.019),
            (-0.050, 0.059, 0.020),
            (-0.037, 0.071, 0.020),
            (-0.026, 0.086, 0.019),
        ]
        next_gid = _add_crossed_laces_and_bow(
            bm, uv_layer, sbvh, side, ht_lace_rows, lace_w=0.0050, lace_t=0.0015,
            vert_side=vert_side, side_val=sv_det, rigid_groups=rigid_groups, next_gid=next_gid,
            with_eyelets=True, eyelet_r=0.0028, eyelet_t=0.0013,
        )

    return _finalize_footwear_object(bm, "Cloth_Shoes_04_CanvasHighTops", outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# 5. DOUBLE-BUCKLE CORK SANDALS (`Cloth_Shoes_05_BuckleSandals`)
# =====================================================================
def build_buckle_sandals(body_obj, bvhs):
    """Build contoured deep-cupped cork & suede sandals with twin buckled leather straps + Achilles heel sling."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    outer_set = set()
    vert_side = {}
    hem_pair_bm = {}
    rigid_groups = {}
    next_gid = 1
    n = 24

    # Anatomical sandal footbed perimeter cradling the bare feminine 5-toe foot!
    perim_xy = [
        _eval_feminine_last_perimeter(k, ly_toe=-0.160, ly_heel=+0.102,
                                      width_scale=1.01, toe_point=0.05, heel_w_scale=0.98)
        for k in range(n)
    ]

    for side in (+1.0, -1.0):
        flip = (side < 0.0)
        sv_det = 3.1 * side
        bvh_f = bvhs["left"] if side > 0.0 else bvhs["right"]
        footbed_faces = []

        def _mk_fb(co):
            v = bm.verts.new(co)
            outer_set.add(v)
            vert_side[v] = side
            return v

        # --- 1. Watertight Contoured Deep-Cupped Cork Footbed + Ribbed Rubber Outsole! ---
        # 5 perimeter rings: bottom tread -> tread/cork seam -> cork top outer -> raised rim lip -> suede insole edge
        r_bot, r_trd, r_crk, r_lip, r_ins = [], [], [], [], []
        for k in range(n):
            lx, ly = perim_xy[k]
            toe_spr = 0.0028 * smoothstep(-0.118, -0.160, ly)
            # Deep heel cup lip rises cleanly to +0.011 around the heel & cradles sides at +0.006!
            heel_cup = 0.0055 * smoothstep(+0.030, +0.095, ly)
            arch_cup = 0.0032 * gauss(ly, -0.015, 0.032) * (1.0 if lx < 0.0 else 0.35)
            z_bot = -0.0110 + toe_spr
            z_trd = -0.0060 + toe_spr
            z_crk = +0.0055 + toe_spr + heel_cup + arch_cup
            z_ins = -0.0016 + toe_spr + 0.0030 * gauss(ly, -0.015, 0.030) * (1.0 if lx < 0.0 else 0.0)

            rad = Vector((lx, ly - 0.020))
            rn = rad.normalized() if rad.length > 1e-5 else Vector((0.0, -1.0))

            r_bot.append(_mk_fb(_foot_pt(lx + rn.x * 0.0018, ly + rn.y * 0.0018, z_bot, side)))
            r_trd.append(_mk_fb(_foot_pt(lx + rn.x * 0.0022, ly + rn.y * 0.0022, z_trd, side)))
            r_crk.append(_mk_fb(_foot_pt(lx + rn.x * 0.0024, ly + rn.y * 0.0024, z_crk, side)))
            r_lip.append(_mk_fb(_foot_pt(lx - rn.x * 0.0018, ly - rn.y * 0.0018, z_crk + 0.0006, side)))
            r_ins.append(_mk_fb(_foot_pt(lx - rn.x * 0.0046, ly - rn.y * 0.0046, z_ins, side)))

        # Bottom rubber tread fill (Island 2B-left)
        footbed_faces.extend(_fill_24gon_sole(
            bm, uv_layer, r_bot,
            lambda co, kr, is_center=False: -0.0110 + 0.0028 * smoothstep(-0.118, -0.160, perim_xy[kr][1]),
            uv_box=(0.545, 0.255, 0.745, 0.465),
            flip=not flip, tag_outer=outer_set, vert_side=vert_side, side_val=side,
        ))
        # Cork & rubber sidewall (Island 2A)
        footbed_faces.extend(_bridge_uv_rings(bm, uv_layer, r_bot, r_trd, 0.54, 0.99, 0.015, 0.072, seam_k=12, flip=flip))
        footbed_faces.extend(_bridge_uv_rings(bm, uv_layer, r_trd, r_crk, 0.54, 0.99, 0.072, 0.205, seam_k=12, flip=flip))
        footbed_faces.extend(_bridge_uv_rings(bm, uv_layer, r_crk, r_lip, 0.54, 0.99, 0.205, 0.220, seam_k=12, flip=flip))
        # Inner beveled suede cradle wall + contoured suede footbed top fill (Island 2B-right!)
        footbed_faces.extend(_bridge_uv_rings(bm, uv_layer, r_lip, r_ins, 0.77, 0.99, 0.255, 0.300, seam_k=12, flip=flip))
        footbed_faces.extend(_fill_24gon_sole(
            bm, uv_layer, r_ins,
            lambda co, kr, is_center=False: (
                -0.0018 + 0.0026 * smoothstep(-0.118, -0.160, perim_xy[kr][1])
                + 0.0028 * gauss(perim_xy[kr][1], -0.015, 0.032) * (0.45 if is_center else (0.90 if perim_xy[kr][0] < 0 else 0.10))
            ),
            uv_box=(0.775, 0.255, 0.985, 0.465),
            flip=flip, tag_outer=outer_set, vert_side=vert_side, side_val=side,
        ))

        _orient_faces_outward(
            bm, footbed_faces,
            lambda c: _foot_pt(0.0, max(-0.14, min(0.08, c.y)), -0.005, side),
        )

        # --- 2. Twin Sculpted Beveled Veg-Tan Leather Straps + Rigid 3D Antique-Brass Pin Buckles! ---
        # Strap 1 (Forefoot behind toes: ly=-0.068) & Strap 2 (High Instep: ly=-0.018)
        strap_defs = [
            (-0.070, 0.021, 0.044, 0.046, 0.034),  # Forefoot strap (clears all 5 sculpted toes!)
            (-0.020, 0.023, 0.039, 0.043, 0.056),  # Instep arch strap
        ]
        for s_ly, s_w, w_in_s, w_out_s, z_top_est in strap_defs:
            # Sample 11 points arching cleanly over the real bare foot BVH from medial footbed wall to lateral wall!
            pts_s, nrs_s = [], []
            for i in range(11):
                t = i / 10.0  # 0 medial footbed anchor -> 0.5 top of foot -> 1.0 lateral footbed anchor
                ang = (t - 0.5) * math.pi * 1.04
                lx = math.sin(ang) * (w_out_s if ang >= 0.0 else w_in_s)
                z_est = 0.002 + (z_top_est - 0.002) * max(0.0, math.cos(ang)) ** 0.78
                if i == 0 or i == 10:
                    # Anchor ends solidly inside the cork footbed rim!
                    p_a = _foot_pt(lx * 0.99, s_ly, 0.0015, side)
                    n_a = _foot_dir(1.0 if i == 10 else -1.0, 0.0, 0.20, side)
                    pts_s.append(p_a); nrs_s.append(n_a)
                else:
                    out_d = _foot_dir(math.sin(ang) * 0.85, -0.18 * math.cos(ang), max(0.20, math.cos(ang)), side)
                    p_hit, n_hit = _snap_to_bvh(bvh_f, _foot_pt(lx, s_ly, z_est, side), out_d, offset=0.0058, cast_dist=0.055)
                    pts_s.append(p_hit); nrs_s.append(n_hit)

            # Tag strap verts as outer shell (`outer_set`) so both zero-clipping conformer AND verify_glb check them!
            strap_faces = _add_3d_ribbon(bm, uv_layer, pts_s, nrs_s, s_w, 0.0032, (0.015, 0.515, 0.155, 0.745), vert_side, side)
            for f in strap_faces:
                for v in f.verts:
                    outer_set.add(v)
                    vert_side[v] = side

            # Rigid 3D Antique-Brass Pin Buckle mounted on the lateral slope (index 7 of strap)!
            b_idx = 7
            b_ctr = pts_s[b_idx] + nrs_s[b_idx] * 0.0024
            b_along = (pts_s[b_idx + 1] - pts_s[b_idx - 1]).normalized()
            b_norm = nrs_s[b_idx].normalized()
            b_across = b_norm.cross(b_along).normalized()
            _add_3d_pin_buckle(
                bm, uv_layer, b_ctr, b_norm, b_along, b_across,
                length=0.015, width=s_w + 0.003, bar_r=0.0017,
                uv_box=(0.87, 0.53, 0.98, 0.73), vert_side=vert_side, side_val=sv_det,
                rigid_groups=rigid_groups, group_id=next_gid,
            )
            next_gid += 1

            # Sculpted Leather Strap-Tail with Punched Holes & Leather Keeper just past buckle (index 8..9)!
            k_ctr = pts_s[8] + nrs_s[8] * 0.0020
            k_along = (pts_s[9] - pts_s[7]).normalized()
            k_across = nrs_s[8].cross(k_along).normalized()
            _add_3d_box(bm, uv_layer, k_ctr, k_along, k_across, nrs_s[8],
                        0.0035, s_w * 0.54, 0.0022, (0.185, 0.52, 0.325, 0.74), vert_side, sv_det)
            # Tapered strap tail tip with punched holes (Island 7C!)
            t_pts = [pts_s[7] + nrs_s[7] * 0.0024, pts_s[8] + nrs_s[8] * 0.0028, pts_s[9] + nrs_s[9] * 0.0026]
            t_nrs = [nrs_s[7], nrs_s[8], nrs_s[9]]
            _add_3d_ribbon(bm, uv_layer, t_pts, t_nrs, [s_w * 0.86, s_w * 0.82, s_w * 0.62], 0.0022,
                           (0.68, 0.80, 0.96, 0.96), vert_side, sv_det)

        # --- 3. Contoured Achilles Heel-Sling Backstrap + Twin Antique-Brass Anchor Rivets! ---
        # Anchors cleanly to lateral & medial heel-cup walls and wraps securely behind Achilles tendon!
        sling_pts, sling_nrs = [], []
        for i in range(11):
            t = i / 10.0  # 0 medial heel base -> 0.5 Achilles back -> 1.0 lateral heel base
            ang = (t - 0.5) * math.pi * 1.12
            lx = math.sin(ang) * 0.039
            ly = 0.044 + 0.046 * math.cos(ang)
            z_s = 0.012 + 0.044 * (math.cos(ang) ** 0.75)
            if i == 0 or i == 10:
                p_a = _foot_pt(0.038 * (1.0 if i == 10 else -1.0), 0.046, 0.008, side)
                n_a = _foot_dir(1.0 if i == 10 else -1.0, 0.0, 0.15, side)
                sling_pts.append(p_a); sling_nrs.append(n_a)
            else:
                out_d = _foot_dir(math.sin(ang) * 0.85, math.cos(ang) * 0.92, 0.18, side)
                p_hit, n_hit = _snap_to_bvh(bvh_f, _foot_pt(lx, ly, z_s, side), out_d, offset=0.0060, cast_dist=0.055)
                sling_pts.append(p_hit); sling_nrs.append(n_hit)

        sling_faces = _add_3d_ribbon(bm, uv_layer, sling_pts, sling_nrs, 0.015, 0.0028, (0.185, 0.52, 0.325, 0.74), vert_side, side)
        for f in sling_faces:
            for v in f.verts:
                outer_set.add(v)
                vert_side[v] = side

        # Twin rigid antique-brass anchor rivets where heel sling joins footbed!
        for r_idx in (1, 9):
            _add_3d_eyelet(
                bm, uv_layer, sling_pts[r_idx] + sling_nrs[r_idx] * 0.0014, sling_nrs[r_idx],
                radius=0.0032, thick=0.0016, sides=6, uv_box=(0.87, 0.53, 0.98, 0.73),
                vert_side=vert_side, side_val=sv_det, rigid_groups=rigid_groups, group_id=next_gid,
            )
            next_gid += 1

    return _finalize_footwear_object(bm, "Cloth_Shoes_05_BuckleSandals", outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# MASTER BUILDER & RUNTIME VISIBILITY HELPER
# =====================================================================
def set_active_footwear(footwear, active_name=None):
    """Toggle exactly one footwear style visible (or None for default bare feet)."""
    if footwear is None:
        return
    for name, obj in footwear["by_name"].items():
        show = (name == active_name)
        obj.hide_viewport = not show
        obj.hide_render = not show


def build_all_footwear(body_obj):
    """Build all 5 detailed feminine footwear pairs in the `Wardrobe_Footwear` collection."""
    col = bpy.data.collections.get("Wardrobe_Footwear")
    if col is None:
        col = bpy.data.collections.new("Wardrobe_Footwear")
        bpy.context.scene.collection.children.link(col)

    bvhs = _build_foot_bvhs(body_obj)
    builders = [
        build_athletic_sneakers,
        build_leather_loafers,
        build_lace_up_boots,
        build_canvas_hightops,
        build_buckle_sandals,
    ]
    meshes = []
    by_name = {}
    for fn in builders:
        obj = fn(body_obj, bvhs)
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
        meshes.append(obj)
        by_name[obj.name] = obj

    footwear = dict(collection=col, meshes=meshes, by_name=by_name)
    set_active_footwear(footwear, None)  # hidden by default in .blend (bare feet default), exported in .glb!
    return footwear
