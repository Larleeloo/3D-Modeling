"""5 Detailed, Game-Ready, Zero-Clipping Toggleable Pants for Feminine Model v2.

Shared 5-pants wardrobe catalog tailored anatomically to Feminine Model v2's ~1.70 m hourglass
proportions (exact style parity with `masculine_model_v2/lib/pants_mesh.py`). Built directly
against the sculpted `Body` mesh surface via per-region BVHTree projection with 100% pure-quad,
manifold, Body-ring-aligned topology (36-col hourglass trunk, 6-span seamless perineal gusset,
22-col per-leg isolated tubes with 5-loop knee articulation) and sculpted 3D details:

  1. Cloth_Pants_01_ClassicJeans    : Fitted straight-slim 5-pocket indigo denim jeans (stepped
                                      waistband, 5 belt loops, J-fly placket + brass shank button,
                                      scoop front pockets + coin pocket + 4 copper rivets, twin
                                      pointed back patch pockets & turned-up selvedge ankle cuffs)
  2. Cloth_Pants_02_TailoredChinos  : Crisp high-waisted tapered sandstone khaki dress chinos
                                      (extended buttoned waist tab + smoked-horn button, 5 slim
                                      belt loops, fly shield, diagonal side slash pocket welts,
                                      pressed vertical leg crease & twin buttoned rear welt pockets)
  3. Cloth_Pants_03_CargoPants      : Relaxed tactical charcoal ripstop utility cargo pants (5 wide
                                      belt loops, fly + gunmetal snap, slash front pockets, twin 3D
                                      outer-thigh bellows cargo pockets + flaps + 4 gunmetal snaps,
                                      articulated knee dart room & twin snapped rear flap pockets)
  4. Cloth_Pants_04_AthleticJoggers : Sporty heather-grey fleece athletic joggers (thick 2x2 ribbed
                                      elastic waistband, twin chrome grommets + braided 3D cream
                                      drawstrings with metal aglets, navy-trimmed side pockets,
                                      rear patch pocket, outer side stripes & bloused ribbed cuffs)
  5. Cloth_Pants_05_CorduroyPants   : Vintage warm cognac 8-wale relaxed wide-leg corduroy pants
                                      (structured high waistband + dark walnut-horn button, 5 belt
                                      loops, angled vintage side-slash pockets + brass corner rivets,
                                      twin rear patch pockets & architectural wide straight legs)

Vertex Attributes Stored on Every Pair of Pants (for exact zero-clipping rigging & conformance):
  - `cloth_outer` (FLOAT): 1.0 = main outer pants shell; 0.0 = rolled inner hems & 3D details
  - `cloth_side`  (FLOAT): 0.0 = pelvis/waist trunk & midline gusset;
                           +1.0 = left leg outer shell (+ left gusset border);
                           -1.0 = right leg outer shell (+ right gusset border);
                           +3.0 = pelvis/waist-attached 3D details (belt loops, fly, hip/rear pockets, cords);
                           +3.1 = left-leg-attached 3D details (left cargo pocket/flap, left cuff);
                           -3.1 = right-leg-attached 3D details (right cargo pocket/flap, right cuff)
  - `hem_pair`    (INT)  : paired outer rim vertex index for rolled inner hems (-1 otherwise)
  - `rigid_group` (INT)  : >0 unique group ID for rigid hardware (buttons, snaps, rivets, grommets, aglets)
                           so every vertex of a rigid piece shares identical single-point shell weights!
"""

import math
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import proportions as P
from .math_utils import smoothstep, gauss, safe_face, bridge_rings, taubin_smooth_bm, mesh_stats

PANTS_SPECS = [
    ("Cloth_Pants_01_ClassicJeans",    "Classic 5-Pocket Jeans"),
    ("Cloth_Pants_02_TailoredChinos",  "Tailored Dress Chinos"),
    ("Cloth_Pants_03_CargoPants",      "Utility Cargo Pants"),
    ("Cloth_Pants_04_AthleticJoggers", "Athletic Fleece Joggers"),
    ("Cloth_Pants_05_CorduroyPants",   "Wide-Leg Corduroy Pants"),
]
PANTS_NAMES = [s[0] for s in PANTS_SPECS]


# =====================================================================
# SHARED BVH, RAY-SNAP, UV & 3D DETAIL HELPERS
# =====================================================================
def _build_pants_bvhs(body_obj):
    """Build region-isolated BVHTrees for feminine Body lower torso/pelvis and left/right legs."""
    me = body_obj.data
    me.calc_loop_triangles()
    verts = [v.co.copy() for v in me.vertices]
    all_tris = [tuple(t.vertices) for t in me.loop_triangles]

    pelv_tris, leg_l_tris, leg_r_tris, lower_tris = [], [], [], []
    for tri in all_tris:
        zs = [verts[i].z for i in tri]
        xs = [verts[i].x for i in tri]
        max_z, min_z = max(zs), min(zs)
        if min_z > 1.15:
            continue
        lower_tris.append(tri)
        if max_z >= 0.775 and min_z <= 1.14:
            pelv_tris.append(tri)
        if max_z <= 0.94:
            if max(xs) > 0.0001:
                leg_l_tris.append(tri)
            if min(xs) < -0.0001:
                leg_r_tris.append(tri)

    return dict(
        verts=verts,
        pelv=BVHTree.FromPolygons(verts, pelv_tris, all_triangles=True),
        leg_l=BVHTree.FromPolygons(verts, leg_l_tris, all_triangles=True),
        leg_r=BVHTree.FromPolygons(verts, leg_r_tris, all_triangles=True),
        lower=BVHTree.FromPolygons(verts, lower_tris, all_triangles=True),
    )


def _snap_ray(bvh, origin, direction, offset=0.0075, max_dist=0.34, normal_mix=0.40):
    """Cast ray from outside inward toward origin onto BVH and offset cleanly outward."""
    d = direction.normalized()
    start_out = origin + d * max_dist
    loc, nor, _, _ = bvh.ray_cast(start_out, -d, max_dist * 1.45)
    if loc is not None:
        if nor.dot(d) < 0.0:
            nor = -nor
        out_n = (nor.normalized() * normal_mix + d * (1.0 - normal_mix)).normalized()
        return loc + out_n * offset
    loc, nor, _, _ = bvh.find_nearest(origin + d * 0.09)
    if loc is not None:
        nn = nor.normalized()
        if nn.dot(d) < 0.0:
            nn = -nn
        out_n = (nn * normal_mix + d * (1.0 - normal_mix)).normalized()
        return loc + out_n * offset
    return origin + d * (0.09 + offset)


def _orient_shell_outward(bm, shell_faces):
    """Ensure outer shell faces point strictly outward from pelvis/leg axes."""
    if not shell_faces:
        return
    bmesh.ops.recalc_face_normals(bm, faces=shell_faces)
    bm.normal_update()
    score = 0.0
    for f in shell_faces:
        c = f.calc_center_median()
        if c.z >= 0.810:
            rad = Vector((c.x, c.y - 0.010, 0.0))
        else:
            cx, cy = P.sample_leg(max(0.084, min(0.865, c.z)))[:2]
            sx = 1.0 if c.x >= 0.0 else -1.0
            rad = Vector((c.x - sx * cx, c.y - cy, 0.0))
        if rad.length > 0.015:
            score += f.normal.dot(rad.normalized()) * f.calc_area()
    if score < 0.0:
        for f in shell_faces:
            f.normal_flip()
        bm.normal_update()


def _ensure_shell_clearance(bm, bvhs, vert_side, outer_set,
                            min_vert_pelv=0.0058, min_face_pelv=0.0042,
                            min_vert_leg=0.0056, min_face_leg=0.0040, passes=4):
    """Push outer shell vertices & face centers strictly outside Body using side-isolated BVHs."""
    def _bvh_for(sv):
        if sv > 0.5:
            return bvhs["leg_l"], min_vert_leg, min_face_leg
        if sv < -0.5:
            return bvhs["leg_r"], min_vert_leg, min_face_leg
        return bvhs["pelv"], min_vert_pelv, min_face_pelv

    for _ in range(passes):
        for v in outer_set:
            bvh, mv, _ = _bvh_for(vert_side.get(v, 0.0))
            loc, nor, _, _ = bvh.find_nearest(v.co)
            if loc is not None:
                nn = nor.normalized()
                if (v.co - loc).dot(nn) < mv:
                    v.co = loc + nn * mv

        push_map = {}
        for f in bm.faces:
            if not all(v in outer_set for v in f.verts):
                continue
            sv_avg = sum(vert_side.get(v, 0.0) for v in f.verts) / float(len(f.verts))
            bvh, _, mf = _bvh_for(sv_avg)
            c = f.calc_center_median()
            loc, nor, _, _ = bvh.find_nearest(c)
            if loc is not None:
                nn = nor.normalized()
                signed = (c - loc).dot(nn)
                if signed < mf:
                    delta = nn * (mf - signed + 0.0012)
                    for v in f.verts:
                        if v not in push_map or delta.length > push_map[v].length:
                            push_map[v] = delta
        for v, d in push_map.items():
            v.co += d


def _shell_bvhs_from_bm(bm, outer_set, vert_side):
    """Build full & side-isolated BVHTrees from current outer-shell faces (for snapping 3D details)."""
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    verts = [v.co.copy() for v in bm.verts]
    tris_all, tris_l, tris_r = [], [], []
    for f in bm.faces:
        if not all(v in outer_set for v in f.verts):
            continue
        vs = [v.index for v in f.verts]
        svs = [vert_side.get(v, 0.0) for v in f.verts]
        f_tris = [(vs[0], vs[1], vs[2]), (vs[0], vs[2], vs[3])] if len(vs) == 4 else [(vs[0], vs[1], vs[2])]
        tris_all.extend(f_tris)
        if min(svs) >= -0.05 and max(svs) > 0.5:
            tris_l.extend(f_tris)
        if max(svs) <= +0.05 and min(svs) < -0.5:
            tris_r.extend(f_tris)
    return dict(
        all=BVHTree.FromPolygons(verts, tris_all, all_triangles=True),
        leg_l=BVHTree.FromPolygons(verts, tris_l, all_triangles=True) if tris_l else BVHTree.FromPolygons(verts, tris_all, all_triangles=True),
        leg_r=BVHTree.FromPolygons(verts, tris_r, all_triangles=True) if tris_r else BVHTree.FromPolygons(verts, tris_all, all_triangles=True),
    )


def _snap_to_shell(shell_bvh, pt, out_dir, offset=0.0022, max_dist=0.14):
    """Snap a 3D detail point onto the outer pant shell and lift along smoothed outward normal."""
    d = out_dir.normalized()
    loc, nor, _, _ = shell_bvh.ray_cast(pt + d * max_dist, -d, max_dist + 0.28)
    if loc is not None:
        if nor.dot(d) < 0.0:
            nor = -nor
        nn = (nor.normalized() * 0.65 + d * 0.35).normalized()
        return loc + nn * offset, nn
    loc, nor, _, _ = shell_bvh.find_nearest(pt)
    if loc is not None:
        nn = nor.normalized()
        if nn.dot(d) < 0.0:
            nn = -nn
        nn = (nn * 0.65 + d * 0.35).normalized()
        return loc + nn * offset, nn
    return pt + d * offset, d


def _set_quad_uv(f, uv_layer, u0, v0, u1, v1):
    if f is None or len(f.loops) != 4:
        return
    for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
        lp[uv_layer].uv = uv


def _add_3d_button(bm, uv_layer, center, normal, radius=0.0062, thickness=0.0024,
                   sides=8, vert_side=None, side_val=3.0, rigid_groups=None, group_id=1,
                   uv_box=(0.812, 0.822, 0.892, 0.978)):
    """Build a crisp 100% pure-quad beveled 6- or 8-sided 3D button/snap with flat specular face cap."""
    nn = normal.normalized()
    up_ref = Vector((0.0, 0.0, 1.0)) if abs(nn.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    tx = up_ref.cross(nn).normalized()
    ty = nn.cross(tx).normalized()

    base_r, rim_r, top_r, cap_r = [], [], [], []
    for k in range(sides):
        ang = 2.0 * math.pi * k / float(sides)
        rad_v = tx * math.cos(ang) + ty * math.sin(ang)
        p_t = center + rad_v * (radius * 0.78) + nn * thickness
        v_b = bm.verts.new(center + rad_v * (radius * 0.94) - nn * 0.0005)
        v_m = bm.verts.new(center + rad_v * radius + nn * (thickness * 0.58))
        v_t = bm.verts.new(p_t)
        v_c = bm.verts.new(p_t)
        for vv in (v_b, v_m, v_t, v_c):
            if vert_side is not None:
                vert_side[vv] = side_val
            if rigid_groups is not None:
                rigid_groups[vv] = group_id
        base_r.append(v_b)
        rim_r.append(v_m)
        top_r.append(v_t)
        cap_r.append(v_c)

    u0, v0, u1, v1 = uv_box
    um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    ur, vr = 0.44 * (u1 - u0), 0.44 * (v1 - v0)

    for k in range(sides):
        kn = (k + 1) % sides
        _set_quad_uv(safe_face(bm, (base_r[k], base_r[kn], rim_r[kn], rim_r[k])), uv_layer, u0, v0, u0 + 0.012, vm)
        _set_quad_uv(safe_face(bm, (rim_r[k], rim_r[kn], top_r[kn], top_r[k])), uv_layer, u0, vm, u0 + 0.012, v1)

    cap_uvs = [
        (um + ur * math.cos(2.0 * math.pi * k / float(sides)), vm + vr * math.sin(2.0 * math.pi * k / float(sides)))
        for k in range(sides)
    ]
    quads = ((0, 1, 2, 7), (2, 3, 6, 7), (3, 4, 5, 6)) if sides == 8 else ((0, 1, 2, 5), (2, 3, 4, 5))
    for q_idx in quads:
        f = safe_face(bm, tuple(cap_r[i] for i in q_idx))
        if f is not None:
            for lp, idx in zip(f.loops, q_idx):
                lp[uv_layer].uv = cap_uvs[idx]


def _add_3d_rivet(bm, uv_layer, center, normal, radius=0.0029, thickness=0.0016,
                  vert_side=None, side_val=3.0, rigid_groups=None, group_id=1,
                  uv_box=(0.910, 0.822, 0.990, 0.978)):
    """Compact 8-quad (16-tri) hexagonal copper/brass jeans rivet."""
    nn = normal.normalized()
    up_ref = Vector((0.0, 0.0, 1.0)) if abs(nn.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    tx = up_ref.cross(nn).normalized()
    ty = nn.cross(tx).normalized()
    base_r, top_r, cap_r = [], [], []
    for k in range(6):
        ang = 2.0 * math.pi * k / 6.0
        rv = tx * math.cos(ang) + ty * math.sin(ang)
        p_t = center + rv * (radius * 0.82) + nn * thickness
        vb = bm.verts.new(center + rv * radius - nn * 0.0004)
        vt = bm.verts.new(p_t)
        vc = bm.verts.new(p_t)
        for vv in (vb, vt, vc):
            if vert_side is not None:
                vert_side[vv] = side_val
            if rigid_groups is not None:
                rigid_groups[vv] = group_id
        base_r.append(vb); top_r.append(vt); cap_r.append(vc)
    u0, v0, u1, v1 = uv_box
    um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    ur, vr = 0.44 * (u1 - u0), 0.44 * (v1 - v0)
    for k in range(6):
        kn = (k + 1) % 6
        _set_quad_uv(safe_face(bm, (base_r[k], base_r[kn], top_r[kn], top_r[k])), uv_layer, u0, v0, u0 + 0.012, v1)
    cap_uvs = [(um + ur * math.cos(2.0 * math.pi * k / 6.0), vm + vr * math.sin(2.0 * math.pi * k / 6.0)) for k in range(6)]
    for q_idx in ((0, 1, 2, 5), (2, 3, 4, 5)):
        f = safe_face(bm, tuple(cap_r[i] for i in q_idx))
        if f is not None:
            for lp, idx in zip(f.loops, q_idx):
                lp[uv_layer].uv = cap_uvs[idx]


def _add_surface_patch_3d(bm, uv_layer, shell_bvh, pt_fn, out_dir_fn,
                          nu, nv, lift=0.0024, uv_box=(0.665, 0.822, 0.790, 0.978),
                          vert_side=None, side_val=3.0, flip_front=False,
                          bellows_fn=None):
    """Build a sculpted 3D surface-conforming fabric patch (pocket, placket, flap, bellows cargo)
    with crisp shading-separated perimeter side walls (100% pure quads, zero pillowy shading!).
    """
    pts_out = []
    pts_base = []
    for iv in range(nv):
        tv = iv / float(nv - 1)
        po_row, pb_row = [], []
        for iu in range(nu):
            tu = iu / float(nu - 1)
            raw_p = pt_fn(tu, tv)
            od = out_dir_fn(tu, tv)
            extra = bellows_fn(tu, tv) if bellows_fn is not None else 0.0
            p_out, nn = _snap_to_shell(shell_bvh, raw_p, od, offset=lift + extra)
            p_base = p_out - nn * (lift + extra + 0.0007)
            po_row.append(p_out)
            pb_row.append(p_base)
        pts_out.append(po_row)
        pts_base.append(pb_row)

    if nv >= 4:
        sm_out = [[p.copy() for p in row] for row in pts_out]
        for iv in range(1, nv - 1):
            for iu in range(nu):
                avg = (pts_out[iv - 1][iu] + pts_out[iv + 1][iu]) * 0.5
                sm_out[iv][iu] = pts_out[iv][iu].lerp(avg, 0.22)
        pts_out = sm_out

    outer_grid = []
    for iv in range(nv):
        o_row = []
        for iu in range(nu):
            vo = bm.verts.new(pts_out[iv][iu])
            if vert_side is not None:
                vert_side[vo] = side_val
            o_row.append(vo)
        outer_grid.append(o_row)

    u0, v0, u1, v1 = uv_box
    for iv in range(nv - 1):
        fa = v0 + (v1 - v0) * (iv / float(nv - 1))
        fb = v0 + (v1 - v0) * ((iv + 1) / float(nv - 1))
        for iu in range(nu - 1):
            ua = u0 + (u1 - u0) * (iu / float(nu - 1))
            ub = u0 + (u1 - u0) * ((iu + 1) / float(nu - 1))
            verts = (outer_grid[iv][iu], outer_grid[iv][iu + 1],
                     outer_grid[iv + 1][iu + 1], outer_grid[iv + 1][iu])
            if flip_front:
                verts = (verts[0], verts[3], verts[2], verts[1])
            _set_quad_uv(safe_face(bm, verts), uv_layer, ua, fa, ub, fb)

    def _nv(pos):
        vv = bm.verts.new(pos)
        if vert_side is not None:
            vert_side[vv] = side_val
        return vv

    # Shading-separated crisp 90-deg perimeter side walls
    wb_o = [_nv(pts_out[0][iu]) for iu in range(nu)]
    wb_b = [_nv(pts_base[0][iu]) for iu in range(nu)]
    for iu in range(nu - 1):
        ua, ub = u0 + (u1 - u0) * (iu / float(nu - 1)), u0 + (u1 - u0) * ((iu + 1) / float(nu - 1))
        verts = (wb_b[iu], wb_b[iu + 1], wb_o[iu + 1], wb_o[iu])
        if flip_front:
            verts = tuple(reversed(verts))
        _set_quad_uv(safe_face(bm, verts), uv_layer, ua, v0, ub, v0 + 0.01)

    wt_o = [_nv(pts_out[-1][iu]) for iu in range(nu)]
    wt_b = [_nv(pts_base[-1][iu]) for iu in range(nu)]
    for iu in range(nu - 1):
        ua, ub = u0 + (u1 - u0) * (iu / float(nu - 1)), u0 + (u1 - u0) * ((iu + 1) / float(nu - 1))
        verts = (wt_o[iu], wt_o[iu + 1], wt_b[iu + 1], wt_b[iu])
        if flip_front:
            verts = tuple(reversed(verts))
        _set_quad_uv(safe_face(bm, verts), uv_layer, ua, v1 - 0.01, ub, v1)

    wl_o = [_nv(pts_out[iv][0]) for iv in range(nv)]
    wl_b = [_nv(pts_base[iv][0]) for iv in range(nv)]
    for iv in range(nv - 1):
        fa, fb = v0 + (v1 - v0) * (iv / float(nv - 1)), v0 + (v1 - v0) * ((iv + 1) / float(nv - 1))
        verts = (wl_b[iv + 1], wl_b[iv], wl_o[iv], wl_o[iv + 1])
        if flip_front:
            verts = tuple(reversed(verts))
        _set_quad_uv(safe_face(bm, verts), uv_layer, u0, fa, u0 + 0.01, fb)

    wr_o = [_nv(pts_out[iv][-1]) for iv in range(nv)]
    wr_b = [_nv(pts_base[iv][-1]) for iv in range(nv)]
    for iv in range(nv - 1):
        fa, fb = v0 + (v1 - v0) * (iv / float(nv - 1)), v0 + (v1 - v0) * ((iv + 1) / float(nv - 1))
        verts = (wr_o[iv + 1], wr_o[iv], wr_b[iv], wr_b[iv + 1])
        if flip_front:
            verts = tuple(reversed(verts))
        _set_quad_uv(safe_face(bm, verts), uv_layer, u1 - 0.01, fa, u1, fb)

    return outer_grid


def _sample_patch_point(outer_grid, tu=0.5, tv=0.5, flip_normal=False):
    """Interpolate exact 3D position and outward normal directly on the outer face of a 3D patch grid."""
    nv = len(outer_grid)
    nu = len(outer_grid[0])
    fu = max(0.0, min(1.0, tu)) * (nu - 1)
    fv = max(0.0, min(1.0, tv)) * (nv - 1)
    iu0 = min(nu - 2, int(fu))
    iv0 = min(nv - 2, int(fv))
    su, sv = fu - iu0, fv - iv0
    p00 = outer_grid[iv0][iu0].co
    p10 = outer_grid[iv0][iu0 + 1].co
    p01 = outer_grid[iv0 + 1][iu0].co
    p11 = outer_grid[iv0 + 1][iu0 + 1].co
    pos = p00.lerp(p10, su).lerp(p01.lerp(p11, su), sv)
    du = (p10 - p00).lerp(p11 - p01, sv)
    dv = (p01 - p00).lerp(p11 - p10, su)
    nor = du.cross(dv)
    if nor.length < 1e-8:
        nor = Vector((0.0, -1.0, 0.0))
    else:
        nor.normalize()
    if flip_normal:
        nor = -nor
    return pos, nor


def _add_belt_loops(bm, uv_layer, shell_bvh, z_wb_bot, z_wb_top, vert_side,
                    angles_deg=(30.0, -30.0, 118.0, -118.0, 180.0),
                    loop_w=0.010, lift=0.0032, uv_box=(0.04, 0.91, 0.44, 0.985)):
    """Add 5 crisp sculpted 3D belt loops arching neatly across the waistband (~90 tris total)."""
    for ang_d in angles_deg:
        th = math.radians(ang_d)
        rad = Vector((math.sin(th), -math.cos(th), 0.0)).normalized()
        tan = Vector((math.cos(th), math.sin(th), 0.0)).normalized()

        # Sample waistband surface along 4 vertical stations (tucked cleanly into top/bottom seams!)
        pts_o, pts_b = [], []
        for iv, (tf, arch) in enumerate(((0.0, 0.0005), (0.28, lift), (0.72, lift), (1.0, 0.0005))):
            z_cur = z_wb_bot - 0.002 + (z_wb_top - z_wb_bot + 0.004) * tf
            row_o, row_b = [], []
            for s_u in (-0.5, +0.5):
                p_ref = Vector((0.0, 0.010, z_cur)) + rad * 0.14 + tan * (s_u * loop_w)
                po, nn = _snap_to_shell(shell_bvh, p_ref, rad, offset=arch)
                pb = po - nn * (arch + 0.0008)
                row_o.append(po); row_b.append(pb)
            pts_o.append(row_o); pts_b.append(row_b)

        def _nv(p):
            vv = bm.verts.new(p)
            vert_side[vv] = 3.0
            return vv

        u0, v0, u1, v1 = uv_box
        g_o = [[_nv(p) for p in row] for row in pts_o]
        for iv in range(3):
            fa = v0 + (v1 - v0) * (iv / 3.0)
            fb = v0 + (v1 - v0) * ((iv + 1) / 3.0)
            _set_quad_uv(safe_face(bm, (g_o[iv][0], g_o[iv][1], g_o[iv + 1][1], g_o[iv + 1][0])),
                         uv_layer, u0, fa, u1, fb)
        # Left & right shading-separated side walls of the belt loop
        wl_o = [_nv(pts_o[iv][0]) for iv in range(4)]
        wl_b = [_nv(pts_b[iv][0]) for iv in range(4)]
        wr_o = [_nv(pts_o[iv][1]) for iv in range(4)]
        wr_b = [_nv(pts_b[iv][1]) for iv in range(4)]
        for iv in range(3):
            fa = v0 + (v1 - v0) * (iv / 3.0)
            fb = v0 + (v1 - v0) * ((iv + 1) / 3.0)
            _set_quad_uv(safe_face(bm, (wl_b[iv + 1], wl_b[iv], wl_o[iv], wl_o[iv + 1])), uv_layer, u0, fa, u0 + 0.02, fb)
            _set_quad_uv(safe_face(bm, (wr_o[iv + 1], wr_o[iv], wr_b[iv], wr_b[iv + 1])), uv_layer, u1 - 0.02, fa, u1, fb)


def _add_waist_drawstrings(bm, uv_layer, shell_bvh, z_wb_mid, vert_side, rigid_groups, next_gid):
    """Build twin brushed-chrome grommets + sculpted 3D braided cream drawstring cords + metal aglets."""
    for sgn in (+1.0, -1.0):
        # 1. Brushed chrome grommet on front waistband
        g_ref = Vector((sgn * 0.017, -0.10, z_wb_mid))
        p_g, n_g = _snap_to_shell(shell_bvh, g_ref, Vector((sgn * 0.14, -1.0, 0.0)), offset=0.0018)
        _add_3d_button(
            bm, uv_layer, p_g, n_g, radius=0.0040, thickness=0.0014, sides=6,
            vert_side=vert_side, side_val=3.0, rigid_groups=rigid_groups, group_id=next_gid,
            uv_box=(0.910, 0.822, 0.990, 0.978),
        )
        next_gid += 1

        # 2. Flowing braided 3D drawstring cord draping cleanly over front rise (6 segments x 4-sided pure quad tube)
        n_c = 7
        cord_rings = []
        r_cord = 0.0022
        pts_c = []
        for ci in range(n_c):
            t = ci / float(n_c - 1)
            x_c = sgn * (0.017 + 0.011 * t + 0.005 * math.sin(math.pi * t))
            z_c = z_wb_mid - 0.003 - 0.102 * t
            p_s, n_s = _snap_to_shell(shell_bvh, Vector((x_c, -0.11, z_c)), Vector((sgn * 0.12, -1.0, 0.0)), offset=0.0036 + 0.0014 * t)
            pts_c.append((p_s, n_s))

        for ci, (pc, nc) in enumerate(pts_c):
            tang = (pts_c[min(n_c - 1, ci + 1)][0] - pts_c[max(0, ci - 1)][0]).normalized()
            side_v = tang.cross(nc).normalized()
            norm_v = side_v.cross(tang).normalized()
            ring = []
            for k in range(4):
                ang = math.pi * 0.25 + 0.5 * math.pi * k
                vv = bm.verts.new(pc + (side_v * math.cos(ang) + norm_v * math.sin(ang)) * r_cord)
                vert_side[vv] = 3.0
                ring.append(vv)
            cord_rings.append(ring)

        for ci in range(n_c - 1):
            va = 0.815 + 0.16 * (ci / float(n_c - 1))
            vb = 0.815 + 0.16 * ((ci + 1) / float(n_c - 1))
            for k in range(4):
                kn = (k + 1) % 4
                ua = 0.810 + 0.082 * (k / 4.0)
                ub = 0.810 + 0.082 * ((k + 1) / 4.0)
                _set_quad_uv(safe_face(bm, (cord_rings[ci][k], cord_rings[ci][kn], cord_rings[ci + 1][kn], cord_rings[ci + 1][k])),
                             uv_layer, ua, va, ub, vb)

        # 3. Brushed chrome 3D aglet tip at end of cord (rigid_group!)
        p_end, n_end = pts_c[-1]
        tang_e = (pts_c[-1][0] - pts_c[-2][0]).normalized()
        side_e = tang_e.cross(n_end).normalized()
        norm_e = side_e.cross(tang_e).normalized()
        ag_rings = []
        for dz, rad_a in ((0.0, 0.0025), (0.013, 0.0023)):
            ring = []
            for k in range(4):
                ang = math.pi * 0.25 + 0.5 * math.pi * k
                vv = bm.verts.new(p_end + tang_e * dz + (side_e * math.cos(ang) + norm_e * math.sin(ang)) * rad_a)
                vert_side[vv] = 3.0
                rigid_groups[vv] = next_gid
                ring.append(vv)
            ag_rings.append(ring)
        for k in range(4):
            kn = (k + 1) % 4
            _set_quad_uv(safe_face(bm, (ag_rings[0][k], ag_rings[0][kn], ag_rings[1][kn], ag_rings[1][k])),
                         uv_layer, 0.915, 0.83, 0.985, 0.96)
        _set_quad_uv(safe_face(bm, (ag_rings[1][0], ag_rings[1][1], ag_rings[1][2], ag_rings[1][3])),
                     uv_layer, 0.92, 0.85, 0.98, 0.95)
        next_gid += 1
    return next_gid


def _add_turned_ankle_cuff(bm, uv_layer, leg_rings_pair, leg_angles, hem_inner_set, hem_pair_bm,
                           vert_side, outer_set, cuff_h=0.044, cuff_out=0.0040,
                           uv_box=(0.02, 0.815, 0.46, 0.896)):
    """Add crisp shading-separated 3D turned-up selvedge denim ankle cuffs around both leg hems (pure quads!)."""
    u0, v0, u1, v1 = uv_box
    for side, bot_ring in ((+1.0, leg_rings_pair[0]), (-1.0, leg_rings_pair[1])):
        sv_det = +3.1 if side > 0 else -3.1
        n_c = len(bot_ring)
        cx_a, cy_a = P.sample_leg(max(0.084, bot_ring[0].co.z))[:2]
        r_bot_in, r_bot_out, r_bot_o2, r_top_o2, r_top_out, r_top_in = [], [], [], [], [], []
        for k, v in enumerate(bot_ring):
            rad = Vector((v.co.x - side * cx_a, v.co.y - cy_a, 0.0))
            rad = rad.normalized() if rad.length > 1e-5 else Vector((side * math.sin(leg_angles[k]), -math.cos(leg_angles[k]), 0.0))
            p_bi = v.co - rad * 0.0004 - Vector((0.0, 0.0, 0.0010))
            p_bo = v.co + rad * cuff_out - Vector((0.0, 0.0, 0.0012))
            p_to = v.co + rad * (cuff_out + 0.0008) + Vector((0.0, 0.0, cuff_h))
            p_ti = v.co - rad * 0.0005 + Vector((0.0, 0.0, cuff_h - 0.0022))
            for lst, pos in (
                (r_bot_in, p_bi), (r_bot_out, p_bo),
                (r_bot_o2, p_bo), (r_top_o2, p_to),
                (r_top_out, p_to), (r_top_in, p_ti),
            ):
                vv = bm.verts.new(pos)
                vert_side[vv] = sv_det
                lst.append(vv)

        for k in range(n_c):
            kn = (k + 1) % n_c
            ua = u0 + (u1 - u0) * (k / float(n_c))
            ub = u0 + (u1 - u0) * ((k + 1) / float(n_c))
            if side > 0:
                _set_quad_uv(safe_face(bm, (r_bot_in[k], r_bot_in[kn], r_bot_out[kn], r_bot_out[k])), uv_layer, ua, v0, ub, v0 + 0.01)
                _set_quad_uv(safe_face(bm, (r_bot_o2[k], r_bot_o2[kn], r_top_o2[kn], r_top_o2[k])), uv_layer, ua, v0, ub, v1)
                _set_quad_uv(safe_face(bm, (r_top_out[k], r_top_out[kn], r_top_in[kn], r_top_in[k])), uv_layer, ua, v1 - 0.01, ub, v1)
            else:
                _set_quad_uv(safe_face(bm, (r_bot_out[k], r_bot_out[kn], r_bot_in[kn], r_bot_in[k])), uv_layer, ua, v0, ub, v0 + 0.01)
                _set_quad_uv(safe_face(bm, (r_bot_o2[kn], r_bot_o2[k], r_top_o2[k], r_top_o2[kn])), uv_layer, ub, v0, ua, v1)
                _set_quad_uv(safe_face(bm, (r_top_in[k], r_top_in[kn], r_top_out[kn], r_top_out[k])), uv_layer, ua, v1 - 0.01, ub, v1)


# =====================================================================
# SHARED PURE-QUAD BIFURCATED PANTS SHELL BUILDER (FEMININE HOURGLASS)
# =====================================================================
def _build_pants_shell(
    bm,
    uv_layer,
    bvhs,
    z_waist_fn,
    waistband_h,
    trunk_off_fn,
    leg_zs,
    leg_off_fn,
    crotch_drop=0.002,
    cleft_bridge=0.78,
    front_ease=0.003,
    waistband_step=0.0020,
    waistband_uv_rib=False,
    cuff_rib_last_n=0,
    crease_front_ridge=0.0,
    knee_dart_boost=0.0,
):
    """Build 100% pure-quad bifurcated feminine pants shell:
    36-col hourglass pelvis/waist trunk + 6-span seamless crotch gusset + 22-col/leg isolated tubes
    with 5-loop knee articulation and shading-separated rolled inner waistband & ankle hems.
    """
    n_seg = 36
    # 10 trunk rings: denser lower hip-crease loops (r=0..3) eliminate bowstringing in deep crouch/ballet!
    pelv_fracs = [0.00, 0.10, 0.22, 0.36, 0.52, 0.70, 0.86, 1.00]
    n_pelv = len(pelv_fracs)

    def bot_z(theta):
        ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
        # Smooth anatomical inguinal & subgluteal arch matching feminine Body pelvis!
        side_lift = 0.028 * (math.sin(ang_f) ** 1.35)
        return (0.806 - crotch_drop * 0.45) + side_lift

    outer_set = set()
    vert_side = {}
    hem_inner_set = set()
    hem_pair_bm = {}
    shell_faces = []

    rings = []
    # 1. Pelvis rings (r = 0..7) + 2 Stepped Waistband rings (r = 8, 9)
    for r in range(n_pelv + 2):
        ring = []
        for k in range(n_seg):
            theta = 2.0 * math.pi * k / float(n_seg)
            z_top = z_waist_fn(theta)
            z_wb_bot = z_top - waistband_h
            z_bot = bot_z(theta)
            if r < n_pelv:
                f_p = pelv_fracs[r]
                z = z_bot + (z_wb_bot - z_bot) * f_p
                off = trunk_off_fn(theta, z, f_p)
            elif r == n_pelv:
                z = z_wb_bot + waistband_h * 0.48
                off = trunk_off_fn(theta, z, 1.0) + waistband_step
            else:
                z = z_top
                off = trunk_off_fn(theta, z, 1.0) + waistband_step * 0.85

            dir_v = Vector((math.sin(theta), -math.cos(theta), 0.0))
            p = _snap_ray(bvhs["pelv"], Vector((0.0, 0.010, z)), dir_v, offset=off, normal_mix=0.38)

            # Subtle tailored front-rise + hip-flexion/trochanter ease (prevents deep crouch/ballet bowstringing!)
            ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
            if r <= 3:
                if ang_f < 0.55:
                    p.y -= front_ease * gauss(ang_f, 0.0, 0.30) * (1.0 - r * 0.25)
                flex_ease = (
                    0.0028 * gauss(abs(ang_f - 0.65), 0.0, 0.28) * (1.0 - r * 0.26)
                    + 0.0024 * gauss(abs(ang_f - 1.55), 0.0, 0.32) * (1.0 - r * 0.22)
                )
                p += dir_v * flex_ease

            vv = bm.verts.new(p)
            outer_set.add(vv)
            vert_side[vv] = 0.0
            ring.append(vv)
        rings.append(ring)

    # 2. Bridge rear gluteal cleft smoothly across rings[0..5] BEFORE gusset/legs!
    # Anchored between bilateral glute peaks k=15 and k=21 (100% mirror-symmetric around k=18!)
    for r in range(6):
        y_ref = 0.5 * (rings[r][15].co.y + rings[r][21].co.y)
        x_l = rings[r][15].co.x
        x_r = rings[r][21].co.x
        if r == 0:
            for k_b, frac_x, dy in ((16, 0.67, -0.008), (17, 0.34, -0.013), (18, 0.00, -0.016), (19, -0.34, -0.013), (20, -0.67, -0.008)):
                y_tgt = y_ref + dy
                if rings[r][k_b].co.y < y_tgt:
                    rings[r][k_b].co.y = rings[r][k_b].co.y * (1.0 - cleft_bridge) + y_tgt * cleft_bridge
                x_tgt = frac_x * x_l if frac_x >= 0.0 else (-frac_x) * x_r
                rings[r][k_b].co.x = rings[r][k_b].co.x * 0.35 + x_tgt * 0.65
            rings[r][18].co.x = 0.0
        else:
            y_bridge = max(rings[r][16].co.y, rings[r][20].co.y, y_ref - 0.006) + 0.0015
            for k_b, w_b in ((17, 0.68), (18, 1.00), (19, 0.68)):
                if rings[r][k_b].co.y < y_bridge:
                    rings[r][k_b].co.y = rings[r][k_b].co.y * (1.0 - w_b * cleft_bridge) + y_bridge * (w_b * cleft_bridge)
        # Smooth front midline dimple on r=0..1
        if r <= 1:
            y_fref = 0.5 * (rings[r][35].co.y + rings[r][1].co.y)
            if rings[r][0].co.y > y_fref + 0.001:
                rings[r][0].co.y = y_fref + 0.001

    # 3. Trunk quad faces + UVs (v in [0.60..0.74] pelvis, [0.74..0.79] waistband)
    trunk_vs = [0.60 + 0.14 * f for f in pelv_fracs] + [0.766, 0.792]
    for r in range(len(rings) - 1):
        va, vb = trunk_vs[r], trunk_vs[r + 1]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            u0, u1 = k / float(n_seg), (k + 1) / float(n_seg)
            f = safe_face(bm, (rings[r][k], rings[r][kn], rings[r + 1][kn], rings[r + 1][k]))
            if f:
                shell_faces.append(f)
                if waistband_uv_rib and r >= n_pelv - 1:
                    _set_quad_uv(f, uv_layer, u0 * 0.46 + 0.01, 0.82 + 0.08 * (r - (n_pelv - 1)), u1 * 0.46 + 0.01, 0.82 + 0.08 * (r - (n_pelv - 1) + 1))
                else:
                    _set_quad_uv(f, uv_layer, u0, va, u1, vb)

    # 4. Seamless 6-Span Perineal Crotch Gusset (3 cols x 5 interior rows = 12 pure quads!)
    r0 = rings[0]
    front_3 = [r0[35], r0[0], r0[1]]    # Right -> Center -> Left
    back_3  = [r0[19], r0[18], r0[17]]  # Right -> Center -> Left

    gus_steps = (0.16, 0.33, 0.50, 0.67, 0.84)
    gus_rows = []
    for step in gus_steps:
        dip = math.sin(math.pi * step) ** 1.15
        g_row = []
        for idx, u_side in enumerate((-1.0, 0.0, +1.0)):
            p_lin = front_3[idx].co.lerp(back_3[idx].co, step)
            hw_g = 0.0135 * (1.0 - 0.14 * dip)
            x_t = u_side * hw_g
            y_t = p_lin.y
            z_t = (0.798 - crotch_drop) - 0.014 * dip + 0.0022 * (u_side * u_side)
            p_cand = Vector((x_t, y_t, z_t))
            loc_p, nor_p, _, _ = bvhs["pelv"].find_nearest(p_cand)
            if loc_p is not None:
                nn = nor_p.normalized()
                if (p_cand - loc_p).dot(nn) < 0.0072:
                    p_cand = loc_p + nn * 0.0072
            p_cand.z = max(0.774 - crotch_drop, min(p_cand.z, 0.806))
            if idx == 1:
                p_cand.x = 0.0
            else:
                p_cand.x = math.copysign(max(0.010, abs(p_cand.x)), u_side)
            vv = bm.verts.new(p_cand)
            outer_set.add(vv)
            vert_side[vv] = u_side  # -1.0 right border, 0.0 midline, +1.0 left border!
            g_row.append(vv)
        gus_rows.append(g_row)

    all_gus = [front_3] + gus_rows + [back_3]
    n_g = len(all_gus) - 1
    for g in range(n_g):
        for i in range(2):
            f = safe_face(bm, (all_gus[g][i], all_gus[g + 1][i], all_gus[g + 1][i + 1], all_gus[g][i + 1]))
            if f:
                shell_faces.append(f)
                _set_quad_uv(f, uv_layer,
                             0.46 + 0.04 * i, 0.602 + 0.025 * g / n_g,
                             0.50 + 0.04 * i, 0.602 + 0.025 * (g + 1) / n_g)

    # 5. Isolated Left & Right Leg Tubes (22 verts/leg, Body-tracked centers, inseam UV seam!)
    left_root = [r0[k] for k in range(1, 18)] + [gus_rows[4][2], gus_rows[3][2], gus_rows[2][2], gus_rows[1][2], gus_rows[0][2]]
    right_root = [r0[36 - k] for k in range(1, 18)] + [gus_rows[4][0], gus_rows[3][0], gus_rows[2][0], gus_rows[1][0], gus_rows[0][0]]
    n_leg = len(left_root)
    assert n_leg == 22 and len(right_root) == 22

    # Monotonic target circumferential angles aligned so k=2 is front (0 deg), k=8 is outer (+90 deg),
    # k=14 is back (+180 deg), k=19 is inseam (+270 deg) -> ZERO twist & dead-vertical seams/stripes!
    # Map k -> u_inseam in [0..1] starting at inseam (k=19):
    #   k=19 -> 0.00 (inseam), k=2 -> 0.25 (front), k=8 -> 0.50 (outer seam), k=14 -> 0.75 (back), k=19 -> 1.00!
    k_order_from_inseam = [(19 + m) % n_leg for m in range(n_leg)]
    # Target angles in radians: ang=0 is front (-Y), +pi/2 outer (+X on left), +pi back (+Y), +3pi/2 inseam (-X on left)
    # Build smooth monotonic target angle per k starting from k=19 (inseam = -pi/2 -> +3pi/2):
    ang_targets = [0.0] * n_leg
    # Piece-wise smooth anchors: (step_from_19, angle_rad_from_inseam_0_to_2pi)
    # m=0 (k=19): 0 (inseam); m=5 (k=2): pi/2 (front); m=11 (k=8): pi (outer); m=17 (k=14): 3pi/2 (back); m=22: 2pi
    anchors_m = [(0, 0.0), (5, 0.5 * math.pi), (11, math.pi), (17, 1.5 * math.pi), (22, 2.0 * math.pi)]
    u_leg_local = [0.0] * n_leg
    for m in range(n_leg):
        k = k_order_from_inseam[m]
        for a_i in range(len(anchors_m) - 1):
            m0, a0 = anchors_m[a_i]
            m1, a1 = anchors_m[a_i + 1]
            if m0 <= m <= m1:
                t_a = (m - m0) / float(m1 - m0)
                ang_from_in = a0 + (a1 - a0) * t_a
                ang_targets[k] = ang_from_in - 0.5 * math.pi  # 0=front, pi/2=outer, pi=back, -pi/2=inseam
                u_leg_local[k] = ang_from_in / (2.0 * math.pi)
                break

    leg_rings_by_side = {}
    n_lz = len(leg_zs)
    for side, root_ring, bvh_leg in ((+1.0, left_root, bvhs["leg_l"]), (-1.0, right_root, bvhs["leg_r"])):
        cx0, cy0 = P.sample_leg(0.805)[:2]
        # Compute unwrapped root angles continuous with ang_targets[k]
        root_angs = []
        for k, v in enumerate(root_ring):
            ra = math.atan2(side * (v.co.x - side * cx0), -(v.co.y - cy0))
            # Unwrap nearest to ang_targets[k]
            while ra - ang_targets[k] > math.pi:
                ra -= 2.0 * math.pi
            while ra - ang_targets[k] < -math.pi:
                ra += 2.0 * math.pi
            root_angs.append(ra)

        prev_l = root_ring
        rings_this = [root_ring]
        u_base = 0.00 if side > 0 else 0.52

        for step_i, z_t in enumerate(leg_zs):
            t_leg = (step_i + 1) / float(n_lz)  # 0 near hip -> 1 at ankle hem
            t_unif = smoothstep(0.0, 0.34, t_leg)
            cx_z, cy_z = P.sample_leg(max(0.084, min(0.865, z_t)))[:2]
            cx_w = side * cx_z
            ring_l = []

            for k in range(n_leg):
                ang = root_angs[k] * (1.0 - t_unif) + ang_targets[k] * t_unif
                ray_d = Vector((side * math.sin(ang), -math.cos(ang), 0.0)).normalized()

                # Sleek inner-thigh clearance right near upper inseam so L/R inner cloth stays clean & non-bulky
                ang_in = abs(((ang + 0.5 * math.pi + math.pi) % (2.0 * math.pi)) - math.pi)  # 0 at exact inseam
                in_tight = gauss(ang_in, 0.0, 0.58) * (1.0 - smoothstep(0.08, 0.38, t_leg))

                off = leg_off_fn(z_t, ang, t_leg, in_tight)
                # Subtle front trouser pressed crease ridge
                ang_fr = abs(((ang + math.pi) % (2.0 * math.pi)) - math.pi)
                if crease_front_ridge > 0.0 and 0.08 < t_leg < 0.96:
                    off += crease_front_ridge * gauss(ang_fr, 0.0, 0.18)
                # Articulated front knee patella room
                if knee_dart_boost > 0.0:
                    off += knee_dart_boost * gauss(z_t, 0.488, 0.045) * gauss(ang_fr, 0.0, 0.65)

                p = _snap_ray(bvh_leg, Vector((cx_w, cy_z, z_t)), ray_d, offset=off, max_dist=0.26, normal_mix=0.35)
                if step_i == 0:
                    p_mix = root_ring[k].co.lerp(p, 0.58)
                    p = Vector((p_mix.x, p_mix.y, z_t))
                # Gentle posterior popliteal knee bridge (prevents diving into back-of-knee hollow during 125-deg squat!)
                ang_bk = abs(((ang - math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
                if ang_bk < 0.55 and abs(z_t - 0.484) < 0.045:
                    p.y += 0.0045 * gauss(z_t, 0.484, 0.025) * gauss(ang_bk, 0.0, 0.32)

                vv = bm.verts.new(p)
                outer_set.add(vv)
                vert_side[vv] = side
                ring_l.append(vv)

            # Map leg UVs with seam cleanly on inseam (k=19): v descends from 0.58 (thigh root) -> 0.00 (ankle)!
            va = 0.58 * (1.0 - step_i / float(n_lz))
            vb = 0.58 * (1.0 - (step_i + 1) / float(n_lz))
            is_rib_cuff = (cuff_rib_last_n > 0 and step_i >= n_lz - cuff_rib_last_n)

            for k in range(n_leg):
                kn = (k + 1) % n_leg
                ul0 = u_leg_local[k]
                ul1 = u_leg_local[kn]
                if ul1 < ul0:
                    ul1 = 1.0  # clean wrap right at k=18 -> k=19 (inseam!)
                if is_rib_cuff:
                    u0 = 0.02 + 0.44 * ul0
                    u1 = 0.02 + 0.44 * ul1
                    v_a = 0.82 + 0.15 * ((step_i - (n_lz - cuff_rib_last_n)) / float(cuff_rib_last_n))
                    v_b = 0.82 + 0.15 * ((step_i - (n_lz - cuff_rib_last_n) + 1) / float(cuff_rib_last_n))
                else:
                    u0 = u_base + 0.48 * ul0
                    u1 = u_base + 0.48 * ul1
                    v_a, v_b = va, vb

                if side > 0:
                    f = safe_face(bm, (ring_l[k], ring_l[kn], prev_l[kn], prev_l[k]))
                    uvs = ((u0, v_b), (u1, v_b), (u1, v_a), (u0, v_a))
                else:
                    f = safe_face(bm, (prev_l[k], prev_l[kn], ring_l[kn], ring_l[k]))
                    uvs = ((u0, v_a), (u1, v_a), (u1, v_b), (u0, v_b))
                if f:
                    shell_faces.append(f)
                    for lp, uv in zip(f.loops, uvs):
                        lp[uv_layer].uv = uv

            prev_l = ring_l
            rings_this.append(ring_l)

        leg_rings_by_side[side] = rings_this

    # 6. Smooth Fairing + Strict Side-Isolated Clearance Pass on outer shell!
    taubin_smooth_bm(
        bm, iterations=4, lam=0.28, mu=-0.29,
        mask_fn=lambda v: 0.0 if (v in rings[-1] or v in rings[-2] or v in leg_rings_by_side[+1.0][-1] or v in leg_rings_by_side[-1.0][-1]) else 0.65,
        pin_boundary=True,
    )
    _orient_shell_outward(bm, shell_faces)
    _ensure_shell_clearance(bm, bvhs, vert_side, outer_set,
                            min_vert_pelv=0.0062, min_face_pelv=0.0046,
                            min_vert_leg=0.0060, min_face_leg=0.0044, passes=4)
    _orient_shell_outward(bm, shell_faces)

    # 7. Shading-Separated Rolled Inner Ankle & Top Waistband Hem Lips!
    # Duplicating the rim ring breaks 90-deg normal averaging so outer cuffs/waistbands stay 100% crisp
    # (ZERO dark bottom band!), while hem_pair_bm locks both rings identically in rigging & conformance!
    for side in (+1.0, -1.0):
        bot_r = leg_rings_by_side[side][-1]
        cx_a, cy_a = P.sample_leg(max(0.084, bot_r[0].co.z))[:2]
        rim_in, in_cuff = [], []
        for k, v in enumerate(bot_r):
            in_d = Vector((side * cx_a - v.co.x, cy_a - v.co.y, 0.0))
            in_d = in_d.normalized() if in_d.length > 1e-5 else Vector((-side * math.sin(ang_targets[k]), math.cos(ang_targets[k]), 0.0))
            vr = bm.verts.new(v.co.copy())
            vi = bm.verts.new(v.co + in_d * 0.0032 + Vector((0.0, 0.0, +0.0024)))
            for hv in (vr, vi):
                hem_inner_set.add(hv)
                hem_pair_bm[hv] = v
                vert_side[hv] = side
            rim_in.append(vr)
            in_cuff.append(vi)
        for k in range(n_leg):
            kn = (k + 1) % n_leg
            f = safe_face(bm, (in_cuff[k], in_cuff[kn], rim_in[kn], rim_in[k])) if side > 0 else safe_face(bm, (rim_in[k], rim_in[kn], in_cuff[kn], in_cuff[k]))
            _set_quad_uv(f, uv_layer, 0.05, 0.82, 0.43, 0.86)

    top_r = rings[-1]
    rim_top, in_top = [], []
    for k, v in enumerate(top_r):
        th = 2.0 * math.pi * k / float(n_seg)
        in_d = Vector((-math.sin(th), math.cos(th), 0.0))
        vr = bm.verts.new(v.co.copy())
        vi = bm.verts.new(v.co + in_d * 0.0030 + Vector((0.0, 0.0, -0.0022)))
        for hv in (vr, vi):
            hem_inner_set.add(hv)
            hem_pair_bm[hv] = v
            vert_side[hv] = 0.0
        rim_top.append(vr)
        in_top.append(vi)
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        _set_quad_uv(safe_face(bm, (rim_top[k], rim_top[kn], in_top[kn], in_top[k])), uv_layer, 0.05, 0.92, 0.43, 0.96)

    return dict(
        rings=rings,
        leg_rings_l=leg_rings_by_side[+1.0],
        leg_rings_r=leg_rings_by_side[-1.0],
        ang_targets=ang_targets,
        outer_set=outer_set,
        vert_side=vert_side,
        hem_inner_set=hem_inner_set,
        hem_pair_bm=hem_pair_bm,
        shell_faces=shell_faces,
    )


def _finalize_pants_mesh(bm, name, outer_set, vert_side, hem_pair_bm, rigid_groups):
    """Convert bmesh to smooth-shaded Blender Mesh with cloth_outer, cloth_side, hem_pair & rigid_group."""
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    n_v = len(bm.verts)
    outer_flags = [1.0 if v in outer_set else 0.0 for v in bm.verts]
    side_flags = [float(vert_side.get(v, 0.0)) for v in bm.verts]
    hem_pairs = [hem_pair_bm[v].index if v in hem_pair_bm else -1 for v in bm.verts]
    rg_vals = [int(rigid_groups.get(v, 0)) for v in bm.verts]

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()

    a_out = me.attributes.new(name="cloth_outer", type="FLOAT", domain="POINT")
    a_out.data.foreach_set("value", outer_flags)
    a_side = me.attributes.new(name="cloth_side", type="FLOAT", domain="POINT")
    a_side.data.foreach_set("value", side_flags)
    a_hem = me.attributes.new(name="hem_pair", type="INT", domain="POINT")
    a_hem.data.foreach_set("value", hem_pairs)
    a_rg = me.attributes.new(name="rigid_group", type="INT", domain="POINT")
    a_rg.data.foreach_set("value", rg_vals)

    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    st = mesh_stats(obj)
    print(f"[pants_mesh] {name}: {st}", flush=True)
    assert st["tri_faces"] == 0 and st["ngons"] == 0, f"{name} is not 100% pure quads: {st}"
    assert st["non_manifold"] == 0, f"{name} has non-manifold edges: {st}"
    return obj


# Standard 16 body-ring-aligned feminine leg stations (dense 5-loop knee @ z=0.488!)
FEM_LEG_ZS = [
    0.784, 0.752, 0.714, 0.668, 0.616,
    0.562, 0.522, 0.488, 0.456, 0.418,  # 5 crisp knee deformation loops
    0.368, 0.312, 0.252, 0.194, 0.144, 0.100,
]


# =====================================================================
# PANTS 1: CLASSIC 5-POCKET DENIM JEANS (CUFFED STRAIGHT-SLIM)
# =====================================================================
def build_pants_01_classic_jeans(body_obj, bvhs, name="Cloth_Pants_01_ClassicJeans"):
    """Tailored hourglass 5-pocket indigo selvedge jeans with turned cuffs, rivets & shank button (~2,850 tris)."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def z_waist(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        return 1.032 - 0.008 * gauss(ang_f, 0.0, 0.65) + 0.006 * gauss(ang_f, math.pi, 0.65)

    def trunk_off(th, z, f_p):
        # Snug contoured denim waist & hips with natural weave thickness
        return 0.0072 + 0.0014 * (1.0 - f_p)

    def leg_off(z, ang, t_leg, in_tight):
        # Straight-slim leg: hugs upper thigh & hip cleanly, slight straight drape over lower shin/ankle!
        straight_ankle = 0.0065 * smoothstep(0.45, 1.0, t_leg)
        return 0.0074 - 0.0012 * in_tight + straight_ankle

    sh = _build_pants_shell(
        bm, uv_layer, bvhs,
        z_waist_fn=z_waist, waistband_h=0.036,
        trunk_off_fn=trunk_off, leg_zs=FEM_LEG_ZS, leg_off_fn=leg_off,
        crotch_drop=0.002, cleft_bridge=0.72, front_ease=0.002, waistband_step=0.0022,
    )
    outer_set = sh["outer_set"]
    vert_side = sh["vert_side"]
    hem_inner_set = sh["hem_inner_set"]
    hem_pair_bm = sh["hem_pair_bm"]
    rigid_groups = {}
    next_gid = 1

    sbvhs = _shell_bvhs_from_bm(bm, outer_set, vert_side)
    sbvh = sbvhs["all"]

    # 1. 5 Sculpted Denim Belt Loops
    _add_belt_loops(bm, uv_layer, sbvh, z_wb_bot=0.996, z_wb_top=1.033, vert_side=vert_side, loop_w=0.010, lift=0.0032)

    # 2. 3D J-Stitched Front Zip Fly Placket + Antique Brass Shank Button
    def fly_pt(tu, tv):
        x = -0.002 + (tu - 0.5) * 0.025
        z = 0.875 + (0.996 - 0.875) * tv
        return Vector((x, -0.105, z))

    _add_surface_patch_3d(
        bm, uv_layer, sbvh, fly_pt, lambda tu, tv: Vector((0.0, -1.0, 0.0)),
        nu=2, nv=5, lift=0.0022, uv_box=(0.670, 0.825, 0.725, 0.975),
        vert_side=vert_side, side_val=3.0,
    )
    p_btn, n_btn = _snap_to_shell(sbvh, Vector((0.0, -0.105, 1.010)), Vector((0.0, -1.0, 0.0)), offset=0.0020)
    _add_3d_button(bm, uv_layer, p_btn, n_btn, radius=0.0068, thickness=0.0026, sides=8,
                   vert_side=vert_side, side_val=3.0, rigid_groups=rigid_groups, group_id=next_gid,
                   uv_box=(0.812, 0.822, 0.892, 0.978))
    next_gid += 1

    # 3. Front Scoop Pocket Opening Welts + Right-Hip 3D Coin Pocket + 4 Copper Rivets!
    for sgn in (+1.0, -1.0):
        def scoop_pt(tu, tv, s=sgn):
            # True jeans scoop: starts HIGH near front waistband (tu=0) and curves DOWN to outer hip seam (tu=1)
            ang = s * (0.34 + 0.72 * tu)
            z_curve = 0.992 - 0.052 * (tu ** 1.40) - 0.013 * (1.0 - tv)
            return Vector((0.16 * math.sin(ang), -0.12 * math.cos(ang), z_curve))

        def scoop_dir(tu, tv, s=sgn):
            ang = s * (0.34 + 0.72 * tu)
            return Vector((math.sin(ang), -math.cos(ang), 0.0))

        _add_surface_patch_3d(
            bm, uv_layer, sbvh, scoop_pt, scoop_dir,
            nu=4, nv=2, lift=0.0020, uv_box=(0.670, 0.935, 0.785, 0.975),
            vert_side=vert_side, side_val=3.0, flip_front=(sgn < 0),
        )
        # 2 Antique Copper Rivets anchoring inner-high & outer-low corners of each front pocket!
        for r_ang, r_z in ((0.34, 0.988), (1.05, 0.938)):
            ang_r = sgn * r_ang
            od = Vector((math.sin(ang_r), -math.cos(ang_r), 0.0))
            pr, nr = _snap_to_shell(sbvh, Vector((0.16 * math.sin(ang_r), -0.12 * math.cos(ang_r), r_z)), od, offset=0.0026)
            _add_3d_rivet(bm, uv_layer, pr, nr, radius=0.0029, thickness=0.0016,
                          vert_side=vert_side, side_val=3.0, rigid_groups=rigid_groups, group_id=next_gid)
            next_gid += 1

    # Right-hip 3D Coin/Watch Pocket (classic 5th pocket nested neatly inside right scoop on wearer's right = -X!)
    def coin_pt(tu, tv):
        ang = -(0.50 + 0.30 * tu)
        z = 0.946 + (0.980 - 0.946) * tv
        return Vector((0.16 * math.sin(ang), -0.12 * math.cos(ang), z))

    _add_surface_patch_3d(
        bm, uv_layer, sbvh, coin_pt, lambda tu, tv: Vector((math.sin(-(0.50 + 0.30 * tu)), -math.cos(-(0.50 + 0.30 * tu)), 0.0)),
        nu=3, nv=3, lift=0.0026, uv_box=(0.672, 0.828, 0.782, 0.972),
        vert_side=vert_side, side_val=3.0, flip_front=True,
    )

    # 4. Twin Iconic 3D Pointed-Pentagon Back Denim Patch Pockets!
    for sgn in (+1.0, -1.0):
        def bpkt_pt(tu, tv, s=sgn):
            # Angled cleanly across each glute cheek (u: inner->outer, v: pointed base->top rim)
            ang = math.pi - s * (0.14 + 0.56 * tu)
            u_c = abs(tu - 0.5) * 2.0  # 0 at center point, 1 at outer corners
            z_bot = 0.848 + 0.016 * (u_c ** 1.25)
            z_top = 0.960 + 0.006 * tu
            z = z_bot + (z_top - z_bot) * tv
            return Vector((0.17 * math.sin(ang), -0.15 * math.cos(ang), z))

        def bpkt_dir(tu, tv, s=sgn):
            ang = math.pi - s * (0.14 + 0.56 * tu)
            return Vector((math.sin(ang), -math.cos(ang), 0.0))

        _add_surface_patch_3d(
            bm, uv_layer, sbvh, bpkt_pt, bpkt_dir,
            nu=4, nv=4, lift=0.0026, uv_box=(0.510, 0.822, 0.635, 0.976),
            vert_side=vert_side, side_val=3.0, flip_front=(sgn > 0),
        )

    # 5. Crisp Turned-Up Selvedge Denim Ankle Cuffs!
    _add_turned_ankle_cuff(
        bm, uv_layer, (sh["leg_rings_l"][-1], sh["leg_rings_r"][-1]), sh["ang_targets"],
        hem_inner_set, hem_pair_bm, vert_side, outer_set, cuff_h=0.044, cuff_out=0.0038,
    )

    return _finalize_pants_mesh(bm, name, outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# PANTS 2: TAILORED DRESS CHINOS (HIGH-WAISTED TAPERED KHAKI TROUSERS)
# =====================================================================
def build_pants_02_tailored_chinos(body_obj, bvhs, name="Cloth_Pants_02_TailoredChinos"):
    """Crisp high-waisted sandstone khaki dress chinos with pressed creases & buttoned rear welts (~2,550 tris)."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def z_waist(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        return 1.046 - 0.004 * gauss(ang_f, 0.0, 0.70) + 0.004 * gauss(ang_f, math.pi, 0.70)

    def trunk_off(th, z, f_p):
        # Smooth tailored hip drape with subtle front upper-thigh pleat ease!
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        pleat = 0.0032 * gauss(abs(ang_f - 0.34), 0.0, 0.14) * smoothstep(0.84, 0.96, z) * (1.0 - smoothstep(0.99, 1.03, z))
        return 0.0076 + 0.0022 * (1.0 - f_p) + pleat

    def leg_off(z, ang, t_leg, in_tight):
        # Tailored classic straight-taper: crisp clean trouser line down past calf to ankle!
        thigh_ease = 0.0042 * (1.0 - smoothstep(0.15, 0.65, t_leg))
        ankle_ease = 0.0110 * smoothstep(0.45, 1.0, t_leg)
        return 0.0080 - 0.0012 * in_tight + thigh_ease + ankle_ease

    sh = _build_pants_shell(
        bm, uv_layer, bvhs,
        z_waist_fn=z_waist, waistband_h=0.038,
        trunk_off_fn=trunk_off, leg_zs=FEM_LEG_ZS, leg_off_fn=leg_off,
        crotch_drop=0.004, cleft_bridge=0.84, front_ease=0.0035, waistband_step=0.0020,
        crease_front_ridge=0.0030,
    )
    outer_set, vert_side, hem_pair_bm = sh["outer_set"], sh["vert_side"], sh["hem_pair_bm"]
    rigid_groups, next_gid = {}, 1

    sbvh = _shell_bvhs_from_bm(bm, outer_set, vert_side)["all"]

    # 1. 5 Slim Tailored Belt Loops
    _add_belt_loops(bm, uv_layer, sbvh, z_wb_bot=1.008, z_wb_top=1.046, vert_side=vert_side, loop_w=0.0085, lift=0.0028)

    # 2. Clean Vertical Fly Shield + Extended Tailored Waistband Tab + Smoked-Horn Button
    def fly_pt(tu, tv):
        x = -0.002 + (tu - 0.5) * 0.023
        z = 0.882 + (1.008 - 0.882) * tv
        return Vector((x, -0.105, z))

    _add_surface_patch_3d(
        bm, uv_layer, sbvh, fly_pt, lambda tu, tv: Vector((0.0, -1.0, 0.0)),
        nu=2, nv=4, lift=0.0018, uv_box=(0.672, 0.825, 0.725, 0.975),
        vert_side=vert_side, side_val=3.0,
    )

    def tab_pt(tu, tv):
        x = -0.012 + 0.044 * tu
        z = 1.012 + (1.041 - 1.012) * tv
        return Vector((x, -0.105, z))

    tab_grid = _add_surface_patch_3d(
        bm, uv_layer, sbvh, tab_pt, lambda tu, tv: Vector((0.0, -1.0, 0.0)),
        nu=3, nv=2, lift=0.0022, uv_box=(0.672, 0.84, 0.785, 0.96),
        vert_side=vert_side, side_val=3.0,
    )
    pt_b, nt_b = _sample_patch_point(tab_grid, 0.72, 0.50)
    _add_3d_button(bm, uv_layer, pt_b + nt_b * 0.0004, nt_b, radius=0.0062, thickness=0.0022, sides=8,
                   vert_side=vert_side, side_val=3.0, rigid_groups=rigid_groups, group_id=next_gid,
                   uv_box=(0.812, 0.822, 0.892, 0.978))
    next_gid += 1

    # 3. Diagonal Side-Seam Slash Pocket Welts (Left & Right Hips)
    for sgn in (+1.0, -1.0):
        def slash_pt(tu, tv, s=sgn):
            # Runs diagonally down and back from upper front-side toward outer hip seam
            ang = s * (0.98 + 0.38 * (1.0 - tv) + 0.08 * tu)
            z = 0.888 + (1.004 - 0.888) * tv
            return Vector((0.17 * math.sin(ang), -0.13 * math.cos(ang), z))

        def slash_dir(tu, tv, s=sgn):
            ang = s * (0.98 + 0.38 * (1.0 - tv) + 0.08 * tu)
            return Vector((math.sin(ang), -math.cos(ang), 0.0))

        _add_surface_patch_3d(
            bm, uv_layer, sbvh, slash_pt, slash_dir,
            nu=2, nv=4, lift=0.0018, uv_box=(0.672, 0.825, 0.785, 0.975),
            vert_side=vert_side, side_val=3.0, flip_front=(sgn < 0),
        )

    # 4. Twin Rear Horizontal Jetted Welt Pockets + Smoked-Horn Trouser Buttons!
    for sgn in (+1.0, -1.0):
        def welt_pt(tu, tv, s=sgn):
            ang = math.pi - s * (0.16 + 0.50 * tu)
            z = 0.946 + 0.018 * tv
            return Vector((0.17 * math.sin(ang), -0.15 * math.cos(ang), z))

        def welt_dir(tu, tv, s=sgn):
            ang = math.pi - s * (0.16 + 0.50 * tu)
            return Vector((math.sin(ang), -math.cos(ang), 0.0))

        w_grid = _add_surface_patch_3d(
            bm, uv_layer, sbvh, welt_pt, welt_dir,
            nu=4, nv=2, lift=0.0020, uv_box=(0.510, 0.860, 0.635, 0.940),
            vert_side=vert_side, side_val=3.0, flip_front=(sgn > 0),
        )
        pw, nw = _sample_patch_point(w_grid, 0.50, 0.50, flip_normal=(sgn > 0))
        _add_3d_button(bm, uv_layer, pw + nw * 0.0005, nw, radius=0.0048, thickness=0.0020, sides=6,
                       vert_side=vert_side, side_val=3.0, rigid_groups=rigid_groups, group_id=next_gid,
                       uv_box=(0.910, 0.822, 0.990, 0.978))
        next_gid += 1

    return _finalize_pants_mesh(bm, name, outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# PANTS 3: UTILITY CARGO PANTS (RELAXED CHARCOAL RIPSTOP + 3D BELLOWS POCKETS)
# =====================================================================
def build_pants_03_cargo_pants(body_obj, bvhs, name="Cloth_Pants_03_CargoPants"):
    """Relaxed rugged ripstop utility cargo pants with 3D bellows thigh pockets, flaps & gunmetal snaps (~2,710 tris)."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def z_waist(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        return 1.028 - 0.008 * gauss(ang_f, 0.0, 0.65) + 0.006 * gauss(ang_f, math.pi, 0.65)

    def trunk_off(th, z, f_p):
        return 0.0086 + 0.0028 * (1.0 - f_p)

    def leg_off(z, ang, t_leg, in_tight):
        # Relaxed utility straight-cut silhouette with roomy thigh/calf and clean ankle clearance!
        ang_in = abs(((ang + 0.5 * math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
        in_calf_guard = 0.0024 * gauss(ang_in, 0.0, 0.62) * smoothstep(0.45, 0.85, t_leg)
        relaxed = 0.0148 + 0.0028 * math.sin(math.pi * t_leg)
        ankle_taper = -0.0018 * smoothstep(0.75, 1.0, t_leg)
        return relaxed - 0.0046 * in_tight - in_calf_guard + ankle_taper

    sh = _build_pants_shell(
        bm, uv_layer, bvhs,
        z_waist_fn=z_waist, waistband_h=0.038,
        trunk_off_fn=trunk_off, leg_zs=FEM_LEG_ZS, leg_off_fn=leg_off,
        crotch_drop=0.006, cleft_bridge=0.86, front_ease=0.0040, waistband_step=0.0024,
        knee_dart_boost=0.0046,
    )
    outer_set, vert_side, hem_pair_bm = sh["outer_set"], sh["vert_side"], sh["hem_pair_bm"]
    rigid_groups, next_gid = {}, 1

    sbvhs = _shell_bvhs_from_bm(bm, outer_set, vert_side)
    sbvh = sbvhs["all"]

    # 1. 5 Wide Heavy-Duty Utility Belt Loops
    _add_belt_loops(bm, uv_layer, sbvh, z_wb_bot=0.990, z_wb_top=1.029, vert_side=vert_side, loop_w=0.013, lift=0.0035)

    # 2. Front Utility Fly Placket + Brushed Gunmetal Snap
    def fly_pt(tu, tv):
        x = -0.002 + (tu - 0.5) * 0.026
        z = 0.870 + (0.990 - 0.870) * tv
        return Vector((x, -0.108, z))

    _add_surface_patch_3d(
        bm, uv_layer, sbvh, fly_pt, lambda tu, tv: Vector((0.0, -1.0, 0.0)),
        nu=2, nv=4, lift=0.0022, uv_box=(0.672, 0.825, 0.725, 0.975),
        vert_side=vert_side, side_val=3.0,
    )
    p_sn, n_sn = _snap_to_shell(sbvh, Vector((0.0, -0.108, 1.005)), Vector((0.0, -1.0, 0.0)), offset=0.0020)
    _add_3d_button(bm, uv_layer, p_sn, n_sn, radius=0.0066, thickness=0.0024, sides=8,
                   vert_side=vert_side, side_val=3.0, rigid_groups=rigid_groups, group_id=next_gid,
                   uv_box=(0.812, 0.822, 0.892, 0.978))
    next_gid += 1

    # 3. Twin Large 3D Outer-Thigh Bellows Cargo Pockets + Overlapping Sculpted Flaps + 4 Gunmetal Snaps!
    # Rotated slightly forward (0.42*pi) so 3D bellows pockets & snaps read crisply in both Front 3/4 and Back 3/4!
    for side in (+1.0, -1.0):
        sv_leg = +3.1 if side > 0 else -3.1
        bvh_leg_s = sbvhs["leg_l"] if side > 0 else sbvhs["leg_r"]

        def cargo_pt(tu, tv, s=side):
            ang = 0.42 * math.pi + (tu - 0.5) * 1.06
            z = 0.602 + (0.728 - 0.602) * tv
            cx_z, cy_z = P.sample_leg(z)[:2]
            return Vector((s * (cx_z + 0.11 * math.sin(ang)), cy_z - 0.11 * math.cos(ang), z))

        def cargo_dir(tu, tv, s=side):
            ang = 0.42 * math.pi + (tu - 0.5) * 1.06
            return Vector((s * math.sin(ang), -math.cos(ang), 0.0))

        def cargo_bellows(tu, tv):
            # Boxy 3D bellows cargo expansion (+9.5 mm proud!) with crisp center box-pleat groove!
            edge_env = smoothstep(0.0, 0.15, tu) * smoothstep(1.0, 0.85, tu) * smoothstep(0.0, 0.15, tv)
            pleat_dip = -0.0020 * gauss(tu, 0.5, 0.09)
            return 0.0090 * (0.45 + 0.55 * edge_env) + pleat_dip

        _add_surface_patch_3d(
            bm, uv_layer, bvh_leg_s, cargo_pt, cargo_dir,
            nu=4, nv=4, lift=0.0022, uv_box=(0.668, 0.822, 0.788, 0.974),
            vert_side=vert_side, side_val=sv_leg, flip_front=(side < 0),
            bellows_fn=cargo_bellows,
        )

        # Overlapping Sculpted 3D Cargo Pocket Flap (sits proud over top edge of cargo pocket!)
        def flap_pt(tu, tv, s=side):
            ang = 0.42 * math.pi + (tu - 0.5) * 1.10
            z_b = 0.692 + 0.007 * abs(tu - 0.5)  # subtle utility mitered flap edge
            z = z_b + (0.742 - z_b) * tv
            cx_z, cy_z = P.sample_leg(z)[:2]
            return Vector((s * (cx_z + 0.11 * math.sin(ang)), cy_z - 0.11 * math.cos(ang), z))

        flap_grid = _add_surface_patch_3d(
            bm, uv_layer, bvh_leg_s, flap_pt, cargo_dir,
            nu=3, nv=2, lift=0.0118, uv_box=(0.668, 0.880, 0.788, 0.974),
            vert_side=vert_side, side_val=sv_leg, flip_front=(side < 0),
            bellows_fn=lambda tu, tv: -0.0045 * (tv ** 1.4),  # tucks cleanly into thigh at top seam!
        )
        # Twin Brushed Gunmetal Utility Snaps on each Cargo Flap!
        for tu_s in (0.24, 0.76):
            ps, ns = _sample_patch_point(flap_grid, tu_s, 0.30, flip_normal=(side < 0))
            _add_3d_button(bm, uv_layer, ps + ns * 0.0005, ns, radius=0.0052, thickness=0.0020, sides=6,
                           vert_side=vert_side, side_val=sv_leg, rigid_groups=rigid_groups, group_id=next_gid,
                           uv_box=(0.910, 0.822, 0.990, 0.978))
            next_gid += 1

    # 4. Twin Rear 3D Utility Flap Pockets + Gunmetal Snaps!
    for sgn in (+1.0, -1.0):
        def rflap_pt(tu, tv, s=sgn):
            ang = math.pi - s * (0.14 + 0.54 * tu)
            z = 0.922 + 0.036 * tv
            return Vector((0.17 * math.sin(ang), -0.15 * math.cos(ang), z))

        def rflap_dir(tu, tv, s=sgn):
            ang = math.pi - s * (0.14 + 0.54 * tu)
            return Vector((math.sin(ang), -math.cos(ang), 0.0))

        rf_grid = _add_surface_patch_3d(
            bm, uv_layer, sbvh, rflap_pt, rflap_dir,
            nu=3, nv=2, lift=0.0032, uv_box=(0.510, 0.840, 0.635, 0.960),
            vert_side=vert_side, side_val=3.0, flip_front=(sgn > 0),
        )
        pr, nr = _sample_patch_point(rf_grid, 0.50, 0.35, flip_normal=(sgn > 0))
        _add_3d_button(bm, uv_layer, pr + nr * 0.0005, nr, radius=0.0050, thickness=0.0020, sides=6,
                       vert_side=vert_side, side_val=3.0, rigid_groups=rigid_groups, group_id=next_gid,
                       uv_box=(0.910, 0.822, 0.990, 0.978))
        next_gid += 1

    return _finalize_pants_mesh(bm, name, outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# PANTS 4: ATHLETIC FLEECE JOGGERS (RIBBED WAIST/CUFFS + DRAWSTRINGS + STRIPE)
# =====================================================================
def build_pants_04_athletic_joggers(body_obj, bvhs, name="Cloth_Pants_04_AthleticJoggers"):
    """Sporty heather-grey fleece joggers with 2x2 ribbed waist & cuffs, side stripe & 3D drawstrings (~2,480 tris)."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Adjust bottom 3 stations for unmistakable bloused jogger gather -> snug 5.0 cm ribbed ankle cuff!
    jog_zs = [
        0.784, 0.752, 0.714, 0.668, 0.616,
        0.562, 0.522, 0.488, 0.456, 0.418,
        0.368, 0.312, 0.252, 0.198, 0.154, 0.106,
    ]

    def z_waist(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        return 1.040 - 0.006 * gauss(ang_f, 0.0, 0.65) + 0.004 * gauss(ang_f, math.pi, 0.65)

    def trunk_off(th, z, f_p):
        # Plush relaxed French-terry fleece through hips, gathering snugly into ribbed elastic waistband!
        return 0.0084 + 0.0042 * (1.0 - smoothstep(0.65, 1.0, f_p))

    def leg_off(z, ang, t_leg, in_tight):
        # Signature jogger profile: plush relaxed thigh -> tapered calf -> visible blouse @ z=0.20 -> snug ribbed cuff!
        if z <= 0.158:
            return 0.0066  # snug 2x2 ribbed ankle cuff hugging ankle cleanly!
        blouse = 0.0110 * gauss(z, 0.200, 0.036)
        thigh_plush = 0.0092 * (1.0 - smoothstep(0.25, 0.78, t_leg))
        return 0.0086 - 0.0034 * in_tight + thigh_plush + blouse

    sh = _build_pants_shell(
        bm, uv_layer, bvhs,
        z_waist_fn=z_waist, waistband_h=0.044,
        trunk_off_fn=trunk_off, leg_zs=jog_zs, leg_off_fn=leg_off,
        crotch_drop=0.005, cleft_bridge=0.88, front_ease=0.0045, waistband_step=0.0028,
        waistband_uv_rib=True, cuff_rib_last_n=1,
    )
    outer_set, vert_side, hem_pair_bm = sh["outer_set"], sh["vert_side"], sh["hem_pair_bm"]
    rigid_groups, next_gid = {}, 1

    sbvh = _shell_bvhs_from_bm(bm, outer_set, vert_side)["all"]

    # 1. Twin Metallic Chrome Grommets + Sculpted 3D Braided Cream Drawstrings + Metal Aglets!
    next_gid = _add_waist_drawstrings(bm, uv_layer, sbvh, z_wb_mid=1.015,
                                      vert_side=vert_side, rigid_groups=rigid_groups, next_gid=next_gid)

    # 2. Contrast Navy-Trimmed Diagonal Side-Entry Hand Pocket Welts (Left & Right Hips!)
    for sgn in (+1.0, -1.0):
        def jpkt_pt(tu, tv, s=sgn):
            ang = s * (0.76 + 0.42 * (1.0 - tv) + 0.09 * tu)
            z = 0.878 + (0.992 - 0.878) * tv
            return Vector((0.17 * math.sin(ang), -0.13 * math.cos(ang), z))

        def jpkt_dir(tu, tv, s=sgn):
            ang = s * (0.76 + 0.42 * (1.0 - tv) + 0.09 * tu)
            return Vector((math.sin(ang), -math.cos(ang), 0.0))

        _add_surface_patch_3d(
            bm, uv_layer, sbvh, jpkt_pt, jpkt_dir,
            nu=2, nv=4, lift=0.0022, uv_box=(0.672, 0.828, 0.785, 0.972),
            vert_side=vert_side, side_val=3.0, flip_front=(sgn < 0),
        )

    # 3. Single Clean Right-Rear Athletic Patch Pocket (wearer's right = -X!)
    def rpkt_pt(tu, tv):
        ang = math.pi + (0.16 + 0.50 * tu)
        z = 0.876 + (0.968 - 0.876) * tv
        return Vector((0.17 * math.sin(ang), -0.15 * math.cos(ang), z))

    _add_surface_patch_3d(
        bm, uv_layer, sbvh, rpkt_pt,
        lambda tu, tv: Vector((math.sin(math.pi + (0.16 + 0.50 * tu)), -math.cos(math.pi + (0.16 + 0.50 * tu)), 0.0)),
        nu=3, nv=3, lift=0.0024, uv_box=(0.510, 0.822, 0.635, 0.976),
        vert_side=vert_side, side_val=3.0, flip_front=False,
    )

    return _finalize_pants_mesh(bm, name, outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# PANTS 5: WIDE-LEG CORDUROY PANTS (VINTAGE WARM COGNAC 8-WALE CORDUROY)
# =====================================================================
def build_pants_05_corduroy_pants(body_obj, bvhs, name="Cloth_Pants_05_CorduroyPants"):
    """Vintage high-rise wide-leg cognac 8-wale corduroy trousers with angled slash pockets, brass rivets & horn button (~2,500 tris)."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def z_waist(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        return 1.048 - 0.005 * gauss(ang_f, 0.0, 0.70) + 0.005 * gauss(ang_f, math.pi, 0.70)

    def trunk_off(th, z, f_p):
        # Structured fitted vintage high waist + soft tailored front trouser pleat flowing into wide straight legs!
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        pleat = 0.0036 * gauss(abs(ang_f - 0.36), 0.0, 0.16) * smoothstep(0.84, 0.96, z) * (1.0 - smoothstep(0.99, 1.03, z))
        return 0.0078 + 0.0038 * (1.0 - f_p) + pleat

    def leg_off(z, ang, t_leg, in_tight):
        # Unmistakable architectural wide-leg straight drape from thigh past calf to breezy wide ankle hem,
        # with medial calf-pinch guard so left & right hems maintain crisp daylight clearance!
        ang_in = abs(((ang + 0.5 * math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
        in_mod = gauss(ang_in, 0.0, 0.65)
        calf_pinch = gauss(z, 0.335, 0.075)
        in_cap_drop = (0.014 + 0.010 * calf_pinch) * in_mod
        wide_flare = max(0.0, 0.032 * smoothstep(0.08, 0.94, t_leg) - in_cap_drop * smoothstep(0.15, 0.90, t_leg))
        return 0.0094 - 0.0026 * in_tight + wide_flare

    sh = _build_pants_shell(
        bm, uv_layer, bvhs,
        z_waist_fn=z_waist, waistband_h=0.040,
        trunk_off_fn=trunk_off, leg_zs=FEM_LEG_ZS, leg_off_fn=leg_off,
        crotch_drop=0.005, cleft_bridge=0.86, front_ease=0.0035, waistband_step=0.0024,
    )
    outer_set, vert_side, hem_pair_bm = sh["outer_set"], sh["vert_side"], sh["hem_pair_bm"]
    rigid_groups, next_gid = {}, 1

    sbvh = _shell_bvhs_from_bm(bm, outer_set, vert_side)["all"]

    # 1. 5 Wide Vintage Corduroy Belt Loops
    _add_belt_loops(bm, uv_layer, sbvh, z_wb_bot=1.008, z_wb_top=1.048, vert_side=vert_side, loop_w=0.011, lift=0.0034)

    # 2. Front Fly Placket + Carved Dark Walnut-Horn Waistband Button
    def fly_pt(tu, tv):
        x = -0.002 + (tu - 0.5) * 0.025
        z = 0.880 + (1.008 - 0.880) * tv
        return Vector((x, -0.106, z))

    _add_surface_patch_3d(
        bm, uv_layer, sbvh, fly_pt, lambda tu, tv: Vector((0.0, -1.0, 0.0)),
        nu=2, nv=4, lift=0.0022, uv_box=(0.672, 0.825, 0.725, 0.975),
        vert_side=vert_side, side_val=3.0,
    )
    p_btn, n_btn = _snap_to_shell(sbvh, Vector((0.0, -0.106, 1.024)), Vector((0.0, -1.0, 0.0)), offset=0.0020)
    _add_3d_button(bm, uv_layer, p_btn, n_btn, radius=0.0070, thickness=0.0026, sides=8,
                   vert_side=vert_side, side_val=3.0, rigid_groups=rigid_groups, group_id=next_gid,
                   uv_box=(0.812, 0.822, 0.892, 0.978))
    next_gid += 1

    # 3. Sleek Angled Vintage Side-Slash Pocket Welts + Antique Brass Corner Rivets!
    for sgn in (+1.0, -1.0):
        def slash_pt(tu, tv, s=sgn):
            ang = s * (0.86 + 0.40 * (1.0 - tv) + 0.09 * tu)
            z = 0.886 + (1.004 - 0.886) * tv
            return Vector((0.17 * math.sin(ang), -0.13 * math.cos(ang), z))

        def slash_dir(tu, tv, s=sgn):
            ang = s * (0.86 + 0.40 * (1.0 - tv) + 0.09 * tu)
            return Vector((math.sin(ang), -math.cos(ang), 0.0))

        sg = _add_surface_patch_3d(
            bm, uv_layer, sbvh, slash_pt, slash_dir,
            nu=2, nv=4, lift=0.0022, uv_box=(0.672, 0.825, 0.785, 0.975),
            vert_side=vert_side, side_val=3.0, flip_front=(sgn < 0),
        )
        # Antique brass reinforcement rivet at top opening corner of each vintage slash pocket!
        pr, nr = _sample_patch_point(sg, 0.50, 0.94, flip_normal=(sgn < 0))
        _add_3d_rivet(bm, uv_layer, pr + nr * 0.0004, nr, radius=0.0029, thickness=0.0016,
                      vert_side=vert_side, side_val=3.0, rigid_groups=rigid_groups, group_id=next_gid)
        next_gid += 1

    # 4. Twin Deep Rear Squared Corduroy Patch Pockets!
    for sgn in (+1.0, -1.0):
        def rcp_pt(tu, tv, s=sgn):
            ang = math.pi - s * (0.14 + 0.56 * tu)
            z = 0.868 + (0.972 - 0.868) * tv
            return Vector((0.17 * math.sin(ang), -0.15 * math.cos(ang), z))

        def rcp_dir(tu, tv, s=sgn):
            ang = math.pi - s * (0.14 + 0.56 * tu)
            return Vector((math.sin(ang), -math.cos(ang), 0.0))

        _add_surface_patch_3d(
            bm, uv_layer, sbvh, rcp_pt, rcp_dir,
            nu=3, nv=3, lift=0.0028, uv_box=(0.510, 0.822, 0.635, 0.976),
            vert_side=vert_side, side_val=3.0, flip_front=(sgn > 0),
        )

    return _finalize_pants_mesh(bm, name, outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# MASTER BUILDER & RUNTIME TOGGLE API
# =====================================================================
def build_all_pants(body_obj):
    """Build all 5 detailed toggleable pants for feminine_model_v2 in a `Wardrobe_Pants` collection."""
    col = bpy.data.collections.get("Wardrobe_Pants")
    if col is None:
        col = bpy.data.collections.new("Wardrobe_Pants")
        bpy.context.scene.collection.children.link(col)

    bvhs = _build_pants_bvhs(body_obj)
    builders = [
        ("Cloth_Pants_01_ClassicJeans",    build_pants_01_classic_jeans),
        ("Cloth_Pants_02_TailoredChinos",  build_pants_02_tailored_chinos),
        ("Cloth_Pants_03_CargoPants",      build_pants_03_cargo_pants),
        ("Cloth_Pants_04_AthleticJoggers", build_pants_04_athletic_joggers),
        ("Cloth_Pants_05_CorduroyPants",   build_pants_05_corduroy_pants),
    ]
    meshes = []
    by_name = {}
    for pname, fn in builders:
        obj = fn(body_obj, bvhs, name=pname)
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
        meshes.append(obj)
        by_name[pname] = obj

    return dict(collection=col, meshes=meshes, by_name=by_name)


def set_active_pants(pants, active_name=None):
    """Show only `active_name` from `pants` (or hide all when `active_name is None`)."""
    if pants is None:
        return
    for nm, obj in pants["by_name"].items():
        vis = (active_name is not None and nm == active_name)
        obj.hide_viewport = not vis
        obj.hide_render = not vis
