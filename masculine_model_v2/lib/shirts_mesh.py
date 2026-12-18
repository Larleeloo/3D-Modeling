"""5 Detailed, Game-Ready, Zero-Clipping Toggleable Shirts for Masculine Model v2.

Shared 5-shirt wardrobe catalog tailored anatomically to Masculine Model v2 (~1.80 m broad
athletic V-taper shoulders, sculpted pectorals & muscular arms; exact parity with
`feminine_model_v2/lib/shirts_mesh.py`). Built directly against the sculpted `Body` mesh
surface via per-region BVHTree projection with 100% pure-quad, manifold, Body-ring-aligned
topology (including exact shoulder/axilla and 3-loop elbow alignment) and rich 3D details:

  1. Cloth_Shirt_01_CrewTee     : Athletic short-sleeve crew-neck pocket tee (3D ribbed collar,
                                  chest patch pocket with mitered base, rolled cuffs & drop hem)
  2. Cloth_Shirt_02_ButtonDown  : Classic long-sleeve Oxford button-down (3D stand + folded pointed
                                  collar, front button placket + 7 3D buttons, chest pocket,
                                  articulated barrel wrist cuffs + cuff buttons, curved shirttail)
  3. Cloth_Shirt_03_Hoodie      : Heavyweight pullover fleece hoodie (sculpted 3D resting hood,
                                  grommets & twin 3D drawstring cords with metal aglets,
                                  front kangaroo muff pocket, thick ribbed waist hem & cuffs)
  4. Cloth_Shirt_04_Flannel     : Rolled-sleeve plaid flannel workshirt (3D camp/point collar,
                                  front button placket + 7 3D buttons, twin buttoned chest flap
                                  pockets, 3/4 rolled forearm cuffs + cuff buttons, curved hem)
  5. Cloth_Shirt_05_Henley      : Athletic sleeveless ribbed Henley shirt (deep armhole clearance
                                  with bound piping trim, 4-button 3D Henley front placket,
                                  sculpted buttons, broad shoulder straps & ribbed bottom hem)

Vertex Attributes Stored on Every Shirt (for exact zero-clipping rigging & multi-pose conformance):
  - `cloth_outer` (FLOAT): 1.0 = main outer garment shell; 0.0 = rolled inner hem lips & 3D details
  - `cloth_side`  (FLOAT): 0.0 = torso shell; +1.0 = left sleeve; -1.0 = right sleeve;
                           +0.5 / -0.5 = left/right armhole seam transition;
                           +2.0 = collar stand/leaf (strictly below Head);
                           +2.5 = resting hood (Spine2/Neck/Shoulder drape);
                           +3.0 = surface-attached 3D detail (pockets, plackets, cuffs, drawstrings)
  - `hem_pair`    (INT)  : paired outer rim vertex index for rolled inner hems (-1 otherwise)
  - `rigid_group` (INT)  : >0 unique group ID for rigid hardware (3D buttons, grommets, aglets)
"""

import math
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import proportions as P
from .math_utils import smoothstep, gauss, superellipse_pt, safe_face, bridge_rings, taubin_smooth_bm, mesh_stats

SHIRT_SPECS = [
    ("Cloth_Shirt_01_CrewTee",    "Crew-Neck Pocket Tee"),
    ("Cloth_Shirt_02_ButtonDown", "Oxford Button-Down"),
    ("Cloth_Shirt_03_Hoodie",     "Pullover Fleece Hoodie"),
    ("Cloth_Shirt_04_Flannel",    "Rolled-Sleeve Flannel"),
    ("Cloth_Shirt_05_Henley",     "Ribbed Sleeveless Henley"),
]
SHIRT_NAMES = [s[0] for s in SHIRT_SPECS]


# =====================================================================
# SHARED BVH, RAY-SNAP, UV & 3D DETAIL HELPERS (MASCULINE ANATOMY)
# =====================================================================
def _build_shirt_bvhs(body_obj):
    """Build region-isolated BVHTrees for masculine Body torso, shoulder-join, and left/right arms."""
    me = body_obj.data
    me.calc_loop_triangles()
    verts = [v.co.copy() for v in me.vertices]
    all_tris = [tuple(t.vertices) for t in me.loop_triangles]

    torso_tris = []
    join_tris = []
    arm_l_tris = []
    arm_r_tris = []

    for tri in all_tris:
        zs = [verts[i].z for i in tri]
        xs = [verts[i].x for i in tri]
        max_z, min_z = max(zs), min(zs)
        max_ax = max(abs(x) for x in xs)
        min_x, max_x = min(xs), max(xs)

        if max_z < 1.534 and min_z > 0.88:
            if not (max_ax >= 0.202 and min_z > 1.335):
                torso_tris.append(tri)
            if not (max_ax >= 0.230 and min_z > 1.335):
                join_tris.append(tri)
        if min_z > 1.28 and max_z < 1.50:
            if max_x > 0.160:
                arm_l_tris.append(tri)
            if min_x < -0.160:
                arm_r_tris.append(tri)

    return dict(
        verts=verts,
        torso=BVHTree.FromPolygons(verts, torso_tris, all_triangles=True),
        join=BVHTree.FromPolygons(verts, join_tris, all_triangles=True),
        arm_l=BVHTree.FromPolygons(verts, arm_l_tris, all_triangles=True),
        arm_r=BVHTree.FromPolygons(verts, arm_r_tris, all_triangles=True),
        full=BVHTree.FromPolygons(verts, all_tris, all_triangles=True),
    )


def _snap_ray(bvh, origin, direction, offset=0.0085, max_dist=0.40):
    """Cast ray from outside inward toward origin onto BVH and offset cleanly outward without furrow folding."""
    d = direction.normalized()
    start_out = origin + d * max_dist
    loc, nor, _, _ = bvh.ray_cast(start_out, -d, max_dist * 1.45)
    if loc is not None:
        if nor.dot(d) < 0.0:
            nor = -nor
        out_n = (nor.normalized() * 0.35 + d * 0.65).normalized()
        return loc + out_n * offset
    loc, nor, _, _ = bvh.find_nearest(origin + d * 0.12)
    if loc is not None:
        nn = nor.normalized()
        if nn.dot(d) < 0.0:
            nn = -nn
        out_n = (nn * 0.35 + d * 0.65).normalized()
        return loc + out_n * offset
    return origin + d * (0.12 + offset)


def _orient_shell_outward(bm, shell_faces):
    """Ensure outer shell faces point strictly outward from masculine torso/arm axes."""
    if not shell_faces:
        return
    bmesh.ops.recalc_face_normals(bm, faces=shell_faces)
    bm.normal_update()
    score = 0.0
    for f in shell_faces:
        c = f.calc_center_median()
        if abs(c.x) < 0.21:
            rad = Vector((c.x, c.y - 0.012, 0.0))
        else:
            rad = Vector((0.0, c.y - 0.016, c.z - 1.406))
        if rad.length > 0.02:
            score += f.normal.dot(rad.normalized()) * f.calc_area()
    if score < 0.0:
        for f in shell_faces:
            f.normal_flip()
        bm.normal_update()


def _ensure_shell_clearance(bm, bvhs, vert_side, outer_set,
                            min_vert_torso=0.0074, min_face_torso=0.0052,
                            min_vert_arm=0.0074, min_face_arm=0.0052, passes=4):
    """Push outer shell vertices & face centers strictly outside Body using region-isolated BVHs."""
    def _bvh_for_side(sv):
        if sv > 0.75:
            return bvhs["arm_l"], min_vert_arm, min_face_arm
        if sv < -0.75:
            return bvhs["arm_r"], min_vert_arm, min_face_arm
        if abs(sv) > 0.25:
            return bvhs["join"], min_vert_torso, min_face_torso
        return bvhs["torso"], min_vert_torso, min_face_torso

    for _ in range(passes):
        for v in outer_set:
            sv = vert_side.get(v, 0.0)
            bvh, mv, _ = _bvh_for_side(sv)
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
            bvh, _, mf = _bvh_for_side(sv_avg)
            c = f.calc_center_median()
            loc, nor, _, _ = bvh.find_nearest(c)
            if loc is not None:
                nn = nor.normalized()
                signed = (c - loc).dot(nn)
                if signed < mf:
                    delta = nn * (mf - signed + 0.0014)
                    for v in f.verts:
                        if v not in push_map or delta.length > push_map[v].length:
                            push_map[v] = delta
        for v, d in push_map.items():
            v.co += d


def _shell_bvh_from_bm(bm, outer_set):
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    verts = [v.co.copy() for v in bm.verts]
    tris = []
    for f in bm.faces:
        if all(v in outer_set for v in f.verts):
            vs = [v.index for v in f.verts]
            if len(vs) == 4:
                tris.append((vs[0], vs[1], vs[2]))
                tris.append((vs[0], vs[2], vs[3]))
            elif len(vs) == 3:
                tris.append((vs[0], vs[1], vs[2]))
    return BVHTree.FromPolygons(verts, tris, all_triangles=True)


def _snap_to_shell(shell_bvh, pt, out_dir, offset=0.0024, max_dist=0.14):
    d = out_dir.normalized()
    loc, nor, _, _ = shell_bvh.ray_cast(pt + d * max_dist, -d, max_dist + 0.34)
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
    uvs = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
    for lp, uv in zip(f.loops, uvs):
        lp[uv_layer].uv = uv


def _add_rolled_hem_ring(bm, uv_layer, rim_ring, inward_fn, dz_shift,
                         hem_inner_set, hem_pair_bm, vert_side, side_val,
                         uv_v0=0.82, uv_v1=0.86, reverse_winding=False):
    n = len(rim_ring)
    inner = []
    for k, v in enumerate(rim_ring):
        in_dir = inward_fn(k, v)
        vi = bm.verts.new(v.co + in_dir + Vector((0.0, 0.0, dz_shift)))
        inner.append(vi)
        hem_inner_set.add(vi)
        hem_pair_bm[vi] = v
        vert_side[vi] = side_val
    for k in range(n):
        kn = (k + 1) % n
        u0, u1 = k / float(n), (k + 1) / float(n)
        if not reverse_winding:
            f = safe_face(bm, (rim_ring[k], rim_ring[kn], inner[kn], inner[k]))
        else:
            f = safe_face(bm, (inner[k], inner[kn], rim_ring[kn], rim_ring[k]))
        _set_quad_uv(f, uv_layer, u0 * 0.48, uv_v0, u1 * 0.48, uv_v1)
    return inner


def _add_3d_button(bm, uv_layer, center, normal, radius=0.0052, thickness=0.0024,
                   vert_side=None, rigid_groups=None, group_id=1,
                   uv_box=(0.84, 0.84, 0.96, 0.96)):
    """Build a crisp 100% pure-quad beveled octagonal 3D button with sharp face-cap shading."""
    nn = normal.normalized()
    up_ref = Vector((0.0, 0.0, 1.0)) if abs(nn.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    tx = up_ref.cross(nn).normalized()
    ty = nn.cross(tx).normalized()

    base_r, rim_r, top_r, cap_r = [], [], [], []
    for k in range(8):
        ang = 2.0 * math.pi * k / 8.0
        rad_v = tx * math.cos(ang) + ty * math.sin(ang)
        p_t = center + rad_v * (radius * 0.78) + nn * thickness
        v_b = bm.verts.new(center + rad_v * (radius * 0.94) - nn * 0.0005)
        v_m = bm.verts.new(center + rad_v * radius + nn * (thickness * 0.60))
        v_t = bm.verts.new(p_t)
        v_c = bm.verts.new(p_t)
        for vv in (v_b, v_m, v_t, v_c):
            if vert_side is not None:
                vert_side[vv] = 3.0
            if rigid_groups is not None:
                rigid_groups[vv] = group_id
        base_r.append(v_b); rim_r.append(v_m); top_r.append(v_t); cap_r.append(v_c)

    u0, v0, u1, v1 = uv_box
    um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    ur, vr = 0.44 * (u1 - u0), 0.44 * (v1 - v0)
    for k in range(8):
        kn = (k + 1) % 8
        _set_quad_uv(safe_face(bm, (base_r[k], base_r[kn], rim_r[kn], rim_r[k])), uv_layer, u0, v0, u0 + 0.015, vm)
        _set_quad_uv(safe_face(bm, (rim_r[k], rim_r[kn], top_r[kn], top_r[k])), uv_layer, u0, vm, u0 + 0.015, v1)

    cap_uvs = [
        (um + ur * math.cos(2.0 * math.pi * k / 8.0), vm + vr * math.sin(2.0 * math.pi * k / 8.0))
        for k in range(8)
    ]
    for q_idx in ((0, 1, 2, 7), (2, 3, 6, 7), (3, 4, 5, 6)):
        f = safe_face(bm, tuple(cap_r[i] for i in q_idx))
        if f is not None:
            for lp, idx in zip(f.loops, q_idx):
                lp[uv_layer].uv = cap_uvs[idx]


def _add_surface_patch_3d(bm, uv_layer, shell_bvh, pt_fn, out_dir_fn,
                          nu, nv, lift=0.0028, uv_box=(0.54, 0.82, 0.78, 0.98),
                          vert_side=None, side_val=3.0, flip_front=False):
    """Build a sculpted 3D surface-conforming fabric patch with crisp shading-separated walls (100% pure quads)."""
    pts_out, pts_base = [], []
    for iv in range(nv):
        tv = iv / float(nv - 1)
        po_row, pb_row = [], []
        for iu in range(nu):
            tu = iu / float(nu - 1)
            raw_p = pt_fn(tu, tv)
            od = out_dir_fn(tu, tv)
            p_out, nn = _snap_to_shell(shell_bvh, raw_p, od, offset=lift)
            p_base = p_out - nn * (lift + 0.0006)
            po_row.append(p_out)
            pb_row.append(p_base)
        pts_out.append(po_row)
        pts_base.append(pb_row)

    if nv >= 4:
        sm_out = [[p.copy() for p in row] for row in pts_out]
        for iv in range(1, nv - 1):
            for iu in range(nu):
                avg = (pts_out[iv - 1][iu] + pts_out[iv + 1][iu]) * 0.5
                sm_out[iv][iu] = pts_out[iv][iu].lerp(avg, 0.25)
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

    def _new_v(pos):
        vv = bm.verts.new(pos)
        if vert_side is not None:
            vert_side[vv] = side_val
        return vv

    wb_o = [_new_v(pts_out[0][iu]) for iu in range(nu)]
    wb_b = [_new_v(pts_base[0][iu]) for iu in range(nu)]
    wt_o = [_new_v(pts_out[-1][iu]) for iu in range(nu)]
    wt_b = [_new_v(pts_base[-1][iu]) for iu in range(nu)]
    for iu in range(nu - 1):
        ua, ub = u0 + (u1 - u0) * (iu / float(nu - 1)), u0 + (u1 - u0) * ((iu + 1) / float(nu - 1))
        vb = (wb_b[iu], wb_b[iu + 1], wb_o[iu + 1], wb_o[iu])
        vt = (wt_o[iu], wt_o[iu + 1], wt_b[iu + 1], wt_b[iu])
        if flip_front:
            vb, vt = tuple(reversed(vb)), tuple(reversed(vt))
        _set_quad_uv(safe_face(bm, vb), uv_layer, ua, v0, ub, v0 + 0.01)
        _set_quad_uv(safe_face(bm, vt), uv_layer, ua, v1 - 0.01, ub, v1)

    wl_o = [_new_v(pts_out[iv][0]) for iv in range(nv)]
    wl_b = [_new_v(pts_base[iv][0]) for iv in range(nv)]
    wr_o = [_new_v(pts_out[iv][-1]) for iv in range(nv)]
    wr_b = [_new_v(pts_base[iv][-1]) for iv in range(nv)]
    for iv in range(nv - 1):
        fa, fb = v0 + (v1 - v0) * (iv / float(nv - 1)), v0 + (v1 - v0) * ((iv + 1) / float(nv - 1))
        vl = (wl_b[iv + 1], wl_b[iv], wl_o[iv], wl_o[iv + 1])
        vr = (wr_o[iv + 1], wr_o[iv], wr_b[iv], wr_b[iv + 1])
        if flip_front:
            vl, vr = tuple(reversed(vl)), tuple(reversed(vr))
        _set_quad_uv(safe_face(bm, vl), uv_layer, u0, fa, u0 + 0.01, fb)
        _set_quad_uv(safe_face(bm, vr), uv_layer, u1 - 0.01, fa, u1, fb)

    return outer_grid


def _sample_patch_point(outer_grid, tu=0.5, tv=0.5, flip_normal=False):
    """Interpolate exact 3D position and outward normal directly on the front face of a 3D patch grid."""
    nv = len(outer_grid)
    nu = len(outer_grid[0])
    fu = max(0.0, min(1.0, tu)) * (nu - 1)
    fv = max(0.0, min(1.0, tv)) * (nv - 1)
    iu0 = min(nu - 2, int(fu))
    iv0 = min(nv - 2, int(fv))
    su = fu - iu0
    sv = fv - iv0
    p00 = outer_grid[iv0][iu0].co
    p10 = outer_grid[iv0][iu0 + 1].co
    p01 = outer_grid[iv0 + 1][iu0].co
    p11 = outer_grid[iv0 + 1][iu0 + 1].co
    p0 = p00.lerp(p10, su)
    p1 = p01.lerp(p11, su)
    pos = p0.lerp(p1, sv)
    iu_l = max(0, iu0 - 1) if su < 0.05 else iu0
    iu_r = min(nu - 1, iu0 + 1)
    du = (outer_grid[iv0][iu_r].co - outer_grid[iv0][iu_l].co).lerp(
        outer_grid[iv0 + 1][iu_r].co - outer_grid[iv0 + 1][iu_l].co, sv
    )
    dv = (p01 - p00).lerp(p11 - p10, su)
    nor = du.cross(dv)
    if nor.length < 1e-8:
        nor = Vector((0.0, -1.0, 0.0))
    else:
        nor.normalize()
    if nor.y > 0.0 and not flip_normal:
        nor = -nor
    return pos, nor


def _add_turned_collar(bm, uv_layer, neck_ring, bvhs, vert_side, shell_bvh=None,
                       stand_h=0.019, leaf_drop=0.040, front_open_cols=2,
                       point_drop_extra=0.024, stand_out=0.0032, leaf_out=0.0085,
                       uv_stand=(0.02, 0.81, 0.48, 0.88), uv_leaf=(0.02, 0.89, 0.48, 0.99)):
    """Build a sleek, tailored 3D two-piece shirt collar hugging cleanly against the masculine upper chest/traps."""
    n_seg = len(neck_ring)
    cols = list(range(front_open_cols, n_seg - front_open_cols + 1))
    nc = len(cols)

    r_base = [neck_ring[k] for k in cols]
    r_mid, r_top = [], []
    r_fold_a, r_fold_b, r_tip, r_tip_u, r_under = [], [], [], [], []

    for idx, k in enumerate(cols):
        t_end = min(idx, nc - 1 - idx) / max(1.0, (nc - 1) * 0.5)
        theta = 2.0 * math.pi * k / float(n_seg)
        rad = Vector((math.sin(theta), -math.cos(theta), 0.0)).normalized()
        sgn_x = +1.0 if math.sin(theta) >= 0.0 else -1.0

        p0 = neck_ring[k].co
        h_s = stand_h * (0.45 + 0.55 * smoothstep(0.0, 0.45, t_end))
        p_m = p0 + Vector((0.0, 0.0, h_s * 0.50)) + rad * (stand_out * 0.45)
        p_t = p0 + Vector((0.0, 0.0, h_s)) + rad * stand_out

        loc, nor, _, _ = bvhs["torso"].find_nearest(p_t)
        if loc is not None:
            nn = nor.normalized()
            if (p_t - loc).dot(nn) < 0.0050:
                p_t = loc + nn * 0.0050

        point_boost = smoothstep(0.36, 0.0, t_end)
        p_f = p_t + rad * 0.0038 + Vector((0.0, 0.0, 0.0012))

        drop = leaf_drop + point_drop_extra * (point_boost ** 1.2)
        spread_x = sgn_x * (0.010 * point_boost)
        p_tip_raw = Vector((p0.x + spread_x, p0.y, p0.z + h_s - drop)) + rad * leaf_out
        if shell_bvh is not None:
            dir_c = (rad * 0.82 + Vector((0.0, 0.0, 0.57))).normalized()
            p_tip, n_tip = _snap_to_shell(shell_bvh, p_tip_raw, dir_c, offset=0.0038, max_dist=0.11)
        else:
            p_tip = p_tip_raw
            loc_c, nor_c, _, _ = bvhs["torso"].find_nearest(p_tip)
            if loc_c is not None:
                nn_c = nor_c.normalized()
                if (p_tip - loc_c).dot(nn_c) < 0.012:
                    p_tip = loc_c + nn_c * 0.012
            n_tip = rad
        p_und = p_tip - n_tip * 0.0032 + Vector((0.0, 0.0, 0.0018))

        vm = bm.verts.new(p_m); vt = bm.verts.new(p_t)
        vfa = bm.verts.new(p_f); vfb = bm.verts.new(p_f)
        vp = bm.verts.new(p_tip); vpu = bm.verts.new(p_tip); vu = bm.verts.new(p_und)
        for vv in (vm, vt, vfa, vfb, vp, vpu, vu):
            vert_side[vv] = 2.0
        r_mid.append(vm); r_top.append(vt)
        r_fold_a.append(vfa); r_fold_b.append(vfb)
        r_tip.append(vp); r_tip_u.append(vpu); r_under.append(vu)

    su0, sv0, su1, sv1 = uv_stand
    lu0, lv0, lu1, lv1 = uv_leaf
    for i in range(nc - 1):
        ta, tb = i / float(nc - 1), (i + 1) / float(nc - 1)
        usa, usb = su0 + (su1 - su0) * ta, su0 + (su1 - su0) * tb
        ula, ulb = lu0 + (lu1 - lu0) * ta, lu0 + (lu1 - lu0) * tb
        _set_quad_uv(safe_face(bm, (r_base[i], r_base[i + 1], r_mid[i + 1], r_mid[i])), uv_layer, usa, sv0, usb, 0.5 * (sv0 + sv1))
        _set_quad_uv(safe_face(bm, (r_mid[i], r_mid[i + 1], r_top[i + 1], r_top[i])), uv_layer, usa, 0.5 * (sv0 + sv1), usb, sv1)
        _set_quad_uv(safe_face(bm, (r_top[i], r_top[i + 1], r_fold_a[i + 1], r_fold_a[i])), uv_layer, ula, lv1 - 0.015, ulb, lv1)
        _set_quad_uv(safe_face(bm, (r_fold_b[i], r_fold_b[i + 1], r_tip[i + 1], r_tip[i])), uv_layer, ula, lv0, ulb, lv1 - 0.015)
        _set_quad_uv(safe_face(bm, (r_tip_u[i], r_tip_u[i + 1], r_under[i + 1], r_under[i])), uv_layer, ula, lv0, ulb, lv0 + 0.01)

    for end_i, flip in ((0, False), (nc - 1, True)):
        ve0 = bm.verts.new(r_top[end_i].co)
        ve1 = bm.verts.new(r_fold_a[end_i].co)
        ve2 = bm.verts.new(r_tip[end_i].co)
        ve3 = bm.verts.new(r_under[end_i].co)
        for vv in (ve0, ve1, ve2, ve3):
            vert_side[vv] = 2.0
        q1 = (ve0, ve1, ve2, ve3) if not flip else (ve3, ve2, ve1, ve0)
        _set_quad_uv(safe_face(bm, q1), uv_layer, lu0, lv0, lu0 + 0.02, lv1)


def _add_sleeve_cuff_band(bm, uv_layer, ring_a, ring_b, side, flare=0.0042,
                          vert_side=None, uv_box=(0.54, 0.82, 0.78, 0.96),
                          add_button=False, rigid_groups=None, next_gid=1):
    """Build a crisp raised 3D barrel or rolled cuff with sharp cuff-rim shading."""
    n = len(ring_a)
    ca = sum((v.co for v in ring_a), Vector((0, 0, 0))) / float(n)
    cb = sum((v.co for v in ring_b), Vector((0, 0, 0))) / float(n)
    sval = 1.0 if side > 0 else -1.0

    oa, ob, wa, wb, ba, bb = [], [], [], [], [], []
    for k in range(n):
        da = Vector((0.0, ring_a[k].co.y - ca.y, ring_a[k].co.z - ca.z))
        db = Vector((0.0, ring_b[k].co.y - cb.y, ring_b[k].co.z - cb.z))
        da = da.normalized() if da.length > 1e-5 else Vector((0.0, 0.0, 1.0))
        db = db.normalized() if db.length > 1e-5 else Vector((0.0, 0.0, 1.0))
        poa = ring_a[k].co + da * flare
        pob = ring_b[k].co + db * (flare * 1.05)
        v_oa = bm.verts.new(poa); v_ob = bm.verts.new(pob)
        v_wa = bm.verts.new(poa); v_wb = bm.verts.new(pob)
        v_ba = bm.verts.new(ring_a[k].co - da * 0.0005)
        v_bb = bm.verts.new(ring_b[k].co - db * 0.0005)
        for vv in (v_oa, v_ob, v_wa, v_wb, v_ba, v_bb):
            if vert_side is not None:
                vert_side[vv] = sval
        oa.append(v_oa); ob.append(v_ob)
        wa.append(v_wa); wb.append(v_wb)
        ba.append(v_ba); bb.append(v_bb)

    c_mid_all = ca.lerp(cb, 0.50)
    u0, v0, u1, v1 = uv_box
    for k in range(n):
        kn = (k + 1) % n
        ua = u0 + (u1 - u0) * (k / float(n))
        ub = u0 + (u1 - u0) * ((k + 1) / float(n))
        if side > 0:
            f_out = safe_face(bm, (ob[k], ob[kn], oa[kn], oa[k]))
            f_top = safe_face(bm, (wa[k], wa[kn], ba[kn], ba[k]))
            f_bot = safe_face(bm, (bb[k], bb[kn], wb[kn], wb[k]))
        else:
            f_out = safe_face(bm, (oa[k], oa[kn], ob[kn], ob[k]))
            f_top = safe_face(bm, (ba[k], ba[kn], wa[kn], wa[k]))
            f_bot = safe_face(bm, (wb[k], wb[kn], bb[kn], bb[k]))
        for ff, exp_dir in (
            (f_out, None),
            (f_top, Vector((-sval, 0.0, 0.0))),
            (f_bot, Vector((+sval, 0.0, 0.0))),
        ):
            if ff is not None:
                ff.normal_update()
                if exp_dir is None:
                    fc = ff.calc_center_median()
                    exp_dir = Vector((0.0, fc.y - c_mid_all.y, fc.z - c_mid_all.z))
                if exp_dir.length > 1e-6 and ff.normal.dot(exp_dir) < 0.0:
                    ff.normal_flip()
        _set_quad_uv(f_out, uv_layer, ua, v0, ub, v1)
        _set_quad_uv(f_top, uv_layer, ua, v0, ub, v0 + 0.01)
        _set_quad_uv(f_bot, uv_layer, ua, v1 - 0.01, ub, v1)

    if add_button:
        k_btn = 6
        p_btn = oa[k_btn].co.lerp(ob[k_btn].co, 0.50)
        c_mid = ca.lerp(cb, 0.50)
        n_btn = Vector((0.0, p_btn.y - c_mid.y, p_btn.z - c_mid.z)).normalized()
        _add_3d_button(bm, uv_layer, p_btn + n_btn * 0.0004, n_btn, radius=0.0044, thickness=0.0020,
                       vert_side=vert_side, rigid_groups=rigid_groups, group_id=next_gid)
        next_gid += 1
    return oa, ob, next_gid


def _finalize_shirt_mesh(bm, name, outer_set, vert_side, hem_pair_bm, rigid_groups):
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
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
    print(f"[shirts] {name}: {mesh_stats(obj)}", flush=True)
    return obj


# =====================================================================
# CORE SEAMLESS 40-COL TORSO + 16-VERT SLEEVES SHELL BUILDER (MASCULINE)
# =====================================================================
def _build_sleeved_shirt_shell(
    bm, uv_layer, bvhs,
    z_hem_fn, z_neck_fn,
    sleeve_xs,
    torso_off_fn,
    sleeve_off_fn,
    chest_bridge=0.010,
    waist_drape=0.40,
    armpit_drop=0.010,
):
    """Build a 100% seamless, pure-quad, Body-ring-aligned 40-col torso + 16-vert sleeved shell
    tailored to Masculine Model v2's broad athletic V-taper shoulders, pecs & muscular arms.
    """
    N_TORSO = 40
    lower_fracs = [0.00, 0.08, 0.17, 0.27, 0.37, 0.47, 0.57, 0.66, 0.75, 0.83, 0.90, 0.96, 1.00]
    r_ax_bot = len(lower_fracs) - 1  # 12
    r_ax_mid = r_ax_bot + 1          # 13
    r_ax_top = r_ax_bot + 2          # 14
    r_trap   = r_ax_bot + 3          # 15
    r_neck   = r_ax_bot + 4          # 16
    n_rows   = r_neck + 1            # 17

    vert_side = {}
    outer_set = set()
    shell_faces = []

    rings = []
    col_zs = []
    for k in range(N_TORSO):
        theta = 2.0 * math.pi * k / float(N_TORSO)
        zh = z_hem_fn(theta)
        zn = z_neck_fn(theta)

        sh_w = smoothstep(0.35, 0.95, abs(math.sin(theta)))
        z_bot_sh = 1.370 - armpit_drop
        z_mid_sh = 1.410
        z_top_sh = 1.454
        z_trp_sh = 1.476

        z_bot_fb = min(z_bot_sh, zn - 0.060)
        z_bot_k = z_bot_fb * (1.0 - sh_w) + z_bot_sh * sh_w

        zs = [zh + (z_bot_k - zh) * f for f in lower_fracs]
        z_mid_fb = z_bot_k + (zn - z_bot_k) * 0.30
        z_top_fb = z_bot_k + (zn - z_bot_k) * 0.60
        z_trp_fb = z_bot_k + (zn - z_bot_k) * 0.82

        z_mid_k = max(zs[-1] + 0.008, min(z_mid_fb * (1.0 - sh_w) + z_mid_sh * sh_w, zn - 0.026))
        z_top_k = max(z_mid_k + 0.008, min(z_top_fb * (1.0 - sh_w) + z_top_sh * sh_w, zn - 0.017))
        z_trp_k = max(z_top_k + 0.006, min(z_trp_fb * (1.0 - sh_w) + z_trp_sh * sh_w, zn - 0.008))
        zs.extend([z_mid_k, z_top_k, z_trp_k, zn])
        col_zs.append(zs)

    for r in range(n_rows):
        ring = []
        for k in range(N_TORSO):
            theta = 2.0 * math.pi * k / float(N_TORSO)
            ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
            ang_b = abs(((theta - math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
            z = col_zs[k][r]
            ax_crease_ease = (
                0.0105 * gauss(z, 1.358, 0.036) * gauss(ang_f, 2.04, 0.36)
                + 0.0058 * gauss(z, 1.376, 0.036) * gauss(ang_f, 1.06, 0.36)
                + 0.0030 * gauss(z, 1.445, 0.028) * gauss(ang_f, 1.15, 0.34)
            )
            off = torso_off_fn(theta, z, r, n_rows) + ax_crease_ease

            is_armhole_col = (7 <= k <= 13) or (27 <= k <= 33)
            w_up = smoothstep(1.420, 1.468, z)
            if w_up > 1e-4:
                hw, f_r, b_r, cy_p, exp_p = P.sample_torso(min(z, 1.524))
                tx, ty_loc = superellipse_pt(theta, hw, f_r, b_r, exp_p)
                aim_up = Vector((tx, ty_loc + cy_p, z))
                w_nk = smoothstep(1.448, 1.492, z) if r == r_neck else 0.0
                org_up = Vector((0.0, cy_p, 1.392 * (1.0 - w_nk) + z * w_nk))
                dir_up = (aim_up - org_up).normalized()
                org_lo = Vector((0.0, 0.012, z))
                dir_lo = Vector((math.sin(theta), -math.cos(theta), 0.0))
                origin = org_lo.lerp(org_up, w_up)
                ray_d = dir_lo.lerp(dir_up, w_up).normalized()
                off_use = off * (1.0 - w_nk) + min(off, 0.0108) * w_nk
                bvh_u = bvhs["join"] if (is_armhole_col and r <= r_ax_top) else bvhs["torso"]
                p = _snap_ray(bvh_u, origin, ray_d, offset=off_use, max_dist=0.38)
            else:
                ray_d = Vector((math.sin(theta), -math.cos(theta), 0.0))
                bvh_u = bvhs["join"] if (is_armhole_col and r >= r_ax_bot) else bvhs["torso"]
                p = _snap_ray(bvh_u, Vector((0.0, 0.012, z)), ray_d, offset=off, max_dist=0.40)

            # Natural athletic fabric bridge across sternum cleft between sculpted pectorals
            if chest_bridge > 0.0 and ang_f < 0.42 and 1.265 < z < 1.410:
                w_br = gauss(ang_f, 0.0, 0.20) * smoothstep(1.265, 1.315, z) * (1.0 - smoothstep(1.365, 1.412, z))
                p.y -= chest_bridge * w_br

            # Natural fabric drape across the concave subclavicular / deltopectoral hollow (prevents overhead ballet pinch!)
            if r < r_neck and ang_f < 1.65 and 1.380 < z < 1.510 and abs(p.x) > 0.075:
                w_cl = gauss(z, 1.448, 0.038) * gauss(abs(p.x), 0.158, 0.048)
                p.y -= 0.0120 * w_cl
                p.x += (1.0 if p.x >= 0.0 else -1.0) * 0.0040 * w_cl

            # Smooth bridge across muscular spinal furrow on back
            if ang_b < 0.34 and z > 1.00:
                p.y += 0.010 * gauss(ang_b, 0.0, 0.16)

            v = bm.verts.new(p)
            ring.append(v)
            outer_set.add(v)
            vert_side[v] = 0.0
        rings.append(ring)

    # Smooth natural drape from lower pectoral edge down toward waist/hem (no vacuum abs tuck!)
    if waist_drape > 0.0:
        for k in range(N_TORSO):
            theta = 2.0 * math.pi * k / float(N_TORSO)
            ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
            if ang_f > 0.95:
                continue
            pec_r = min(range(6, r_ax_bot), key=lambda rr: rings[rr][k].co.y)
            y_pec, z_pec = rings[pec_r][k].co.y, rings[pec_r][k].co.z
            y_hem, z_hem = rings[0][k].co.y, rings[0][k].co.z
            if z_pec > z_hem + 0.05:
                for rr in range(1, pec_r):
                    t_z = (rings[rr][k].co.z - z_hem) / (z_pec - z_hem)
                    y_chord = y_hem * (1.0 - t_z) + y_pec * t_z
                    if rings[rr][k].co.y > y_chord:
                        env = math.sin(math.pi * max(0.0, min(1.0, t_z))) * (1.0 - smoothstep(0.45, 0.95, ang_f))
                        rings[rr][k].co.y = rings[rr][k].co.y * (1.0 - waist_drape * env) + y_chord * (waist_drape * env)

    left_arm_cols = {7, 8, 9, 10, 11, 12}
    right_arm_cols = {27, 28, 29, 30, 31, 32}
    arm_rows = {r_ax_bot, r_ax_mid}

    for r in range(n_rows - 1):
        va = 0.02 + 0.48 * (r / float(n_rows - 1))
        vb = 0.02 + 0.48 * ((r + 1) / float(n_rows - 1))
        for k in range(N_TORSO):
            if r in arm_rows and (k in left_arm_cols or k in right_arm_cols):
                continue
            kn = (k + 1) % N_TORSO
            f = safe_face(bm, (rings[r][k], rings[r][kn], rings[r + 1][kn], rings[r + 1][k]))
            if f is not None:
                shell_faces.append(f)
                _set_quad_uv(f, uv_layer, k / float(N_TORSO), va, (k + 1) / float(N_TORSO), vb)

    left_sh_ring = [
        rings[r_ax_top][7], rings[r_ax_top][8], rings[r_ax_top][9], rings[r_ax_top][10],
        rings[r_ax_top][11], rings[r_ax_top][12], rings[r_ax_top][13],
        rings[r_ax_mid][13],
        rings[r_ax_bot][13], rings[r_ax_bot][12], rings[r_ax_bot][11], rings[r_ax_bot][10],
        rings[r_ax_bot][9], rings[r_ax_bot][8], rings[r_ax_bot][7],
        rings[r_ax_mid][7],
    ]
    right_sh_ring = [
        rings[r_ax_top][33], rings[r_ax_top][32], rings[r_ax_top][31], rings[r_ax_top][30],
        rings[r_ax_top][29], rings[r_ax_top][28], rings[r_ax_top][27],
        rings[r_ax_mid][27],
        rings[r_ax_bot][27], rings[r_ax_bot][28], rings[r_ax_bot][29], rings[r_ax_bot][30],
        rings[r_ax_bot][31], rings[r_ax_bot][32], rings[r_ax_bot][33],
        rings[r_ax_mid][33],
    ]
    for v in left_sh_ring:
        vert_side[v] = +0.5
    for v in right_sh_ring:
        vert_side[v] = -0.5

    sleeve_rings = {+1.0: [left_sh_ring], -1.0: [right_sh_ring]}

    for side, sh_ring, bvh_arm in (
        (+1.0, left_sh_ring, bvhs["arm_l"]),
        (-1.0, right_sh_ring, bvhs["arm_r"]),
    ):
        cy0, cz0 = P.sample_arm(sleeve_xs[0])[0], P.sample_arm(sleeve_xs[0])[1]
        sh_phis = []
        for k, v in enumerate(sh_ring):
            phi_unif = (k + 0.5) * (2.0 * math.pi / 16.0)
            ph = math.atan2(v.co.z - cz0, -(v.co.y - cy0))
            while ph - phi_unif > math.pi:
                ph -= 2.0 * math.pi
            while ph - phi_unif < -math.pi:
                ph += 2.0 * math.pi
            sh_phis.append(ph)

        prev_a = sh_ring
        n_sl = len(sleeve_xs)
        u_base = 0.02 if side > 0 else 0.52
        for s_i, x_arm in enumerate(sleeve_xs):
            t_sl = s_i / max(1.0, float(n_sl - 1))
            cy_a, cz_a, *_ = P.sample_arm(x_arm)
            relax = smoothstep(0.0, 2.5, float(s_i + 0.8))
            ring_a = []
            for k in range(16):
                phi_unif = (k + 0.5) * (2.0 * math.pi / 16.0)
                phi = sh_phis[k] * (1.0 - relax) + phi_unif * relax
                ray_d = Vector((0.0, -math.cos(phi), math.sin(phi))).normalized()
                off_s = sleeve_off_fn(x_arm, phi, t_sl)
                p = _snap_ray(bvh_arm, Vector((side * x_arm, cy_a, cz_a)), ray_d, offset=off_s, max_dist=0.22)
                p.x = side * x_arm
                if s_i == 0:
                    pm = sh_ring[k].co.lerp(p, 0.56)
                    p = Vector((side * x_arm, pm.y + 0.0045 * max(0.0, ray_d.y), pm.z))
                v_a = bm.verts.new(p)
                ring_a.append(v_a)
                outer_set.add(v_a)
                vert_side[v_a] = side

            va = 0.54 + 0.24 * (s_i / float(n_sl))
            vb = 0.54 + 0.24 * ((s_i + 1) / float(n_sl))
            for k in range(16):
                kn = (k + 1) % 16
                u0 = u_base + 0.46 * (k / 16.0)
                u1 = u_base + 0.46 * ((k + 1) / 16.0)
                if side > 0:
                    f = safe_face(bm, (prev_a[k], prev_a[kn], ring_a[kn], ring_a[k]))
                else:
                    f = safe_face(bm, (ring_a[k], ring_a[kn], prev_a[kn], prev_a[k]))
                if f is not None:
                    shell_faces.append(f)
                    _set_quad_uv(f, uv_layer, u0, va, u1, vb)
            sleeve_rings[side].append(ring_a)
            prev_a = ring_a

    # Smoothly fair neckline ring (rings[-1]) so front-to-side collarbone transition has zero bulge/kink
    nk_ring = rings[-1]
    for _ in range(4):
        new_nk = []
        for k in range(N_TORSO):
            if k == 0 or k == N_TORSO // 2:
                new_nk.append(nk_ring[k].co.copy())
                continue
            p_avg = (nk_ring[(k - 1) % N_TORSO].co + nk_ring[(k + 1) % N_TORSO].co) * 0.5
            p_bl = nk_ring[k].co.lerp(p_avg, 0.45)
            loc_n, nor_n, _, _ = bvhs["torso"].find_nearest(p_bl)
            if loc_n is not None:
                nn_n = nor_n.normalized()
                if (p_bl - loc_n).dot(nn_n) < 0.0095:
                    p_bl = loc_n + nn_n * 0.0095
            new_nk.append(p_bl)
        for k in range(N_TORSO):
            nk_ring[k].co = new_nk[k]

    def _smooth_w(v):
        if v not in outer_set:
            return 0.0
        if v in rings[0] or v in rings[-1]:
            return 0.0
        if v in sleeve_rings[+1.0][-1] or v in sleeve_rings[-1.0][-1]:
            return 0.0
        return 0.55

    taubin_smooth_bm(bm, iterations=4, lam=0.32, mu=-0.34, mask_fn=_smooth_w, pin_boundary=True)
    _orient_shell_outward(bm, shell_faces)
    _ensure_shell_clearance(bm, bvhs, vert_side, outer_set,
                            min_vert_torso=0.0080, min_face_torso=0.0056,
                            min_vert_arm=0.0080, min_face_arm=0.0056, passes=4)
    _orient_shell_outward(bm, shell_faces)

    return dict(
        rings=rings, sleeve_rings=sleeve_rings, outer_set=outer_set,
        vert_side=vert_side, shell_faces=shell_faces,
        r_ax_bot=r_ax_bot, r_ax_top=r_ax_top,
    )


# =====================================================================
# SHIRT 1: ATHLETIC POCKET CREW-NECK T-SHIRT (SHORT SLEEVE)
# =====================================================================
def build_shirt_01_crew_tee(body_obj, bvhs, name="Cloth_Shirt_01_CrewTee"):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def z_hem(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        return 1.006 - 0.008 * gauss(ang_f, math.pi, 0.70) + 0.008 * gauss(ang_f, math.pi * 0.5, 0.45)

    def z_neck(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        return 1.442 + 0.056 * smoothstep(0.0, 1.15, ang_f) - 0.004 * smoothstep(2.4, math.pi, ang_f)

    def torso_off(th, z, r, nr):
        waist_ease = 0.0036 * gauss(z, 1.170, 0.075)
        hem_boxer_clear = 0.0022 * smoothstep(1.065, 1.005, z)
        sh_ease = 0.0032 * smoothstep(1.415, 1.465, z) * smoothstep(0.25, 0.85, abs(math.sin(th)))
        return 0.0102 + waist_ease + hem_boxer_clear + sh_ease

    def sleeve_off(x, phi, t_sl):
        sh_cap = 0.0032 * smoothstep(0.270, 0.210, x) * max(0.0, math.sin(phi))
        bot_drape = 0.0045 * max(0.0, -math.sin(phi)) * (0.4 + 0.6 * t_sl)
        return 0.0098 + 0.0032 * t_sl + bot_drape + sh_cap

    sleeve_xs = [0.210, 0.236, 0.264, 0.294, 0.324]
    sh = _build_sleeved_shirt_shell(
        bm, uv_layer, bvhs, z_hem, z_neck, sleeve_xs, torso_off, sleeve_off,
        chest_bridge=0.011, waist_drape=0.38, armpit_drop=0.012,
    )
    rings = sh["rings"]
    outer_set = sh["outer_set"]
    vert_side = sh["vert_side"]
    hem_inner_set, hem_pair_bm, rigid_groups = set(), {}, {}

    # 1. 3D Ribbed Crew-Neck Collar Band
    n_seg = len(rings[-1])
    c_out1, c_top, c_in = [], [], []
    for k, v in enumerate(rings[-1]):
        th = 2.0 * math.pi * k / float(n_seg)
        rad = Vector((math.sin(th), -math.cos(th), 0.0)).normalized()
        v1 = bm.verts.new(v.co + rad * 0.0032 + Vector((0.0, 0.0, 0.0090)))
        v2 = bm.verts.new(v.co + rad * 0.0020 + Vector((0.0, 0.0, 0.0175)))
        vi = bm.verts.new(v.co - rad * 0.0024 + Vector((0.0, 0.0, 0.0045)))
        for vv in (v1, v2, vi):
            vert_side[vv] = 2.0
        hem_inner_set.add(vi)
        hem_pair_bm[vi] = v
        c_out1.append(v1); c_top.append(v2); c_in.append(vi)

    for k in range(n_seg):
        kn = (k + 1) % n_seg
        u0, u1 = 0.02 + 0.46 * (k / float(n_seg)), 0.02 + 0.46 * ((k + 1) / float(n_seg))
        _set_quad_uv(safe_face(bm, (rings[-1][k], rings[-1][kn], c_out1[kn], c_out1[k])), uv_layer, u0, 0.81, u1, 0.88)
        _set_quad_uv(safe_face(bm, (c_out1[k], c_out1[kn], c_top[kn], c_top[k])), uv_layer, u0, 0.88, u1, 0.94)
        _set_quad_uv(safe_face(bm, (c_top[k], c_top[kn], c_in[kn], c_in[k])), uv_layer, u0, 0.94, u1, 0.98)

    # 2. Rolled bottom hem & rolled short-sleeve cuffs
    _add_rolled_hem_ring(
        bm, uv_layer, rings[0],
        lambda k, v: Vector((-math.sin(2.0 * math.pi * k / n_seg), math.cos(2.0 * math.pi * k / n_seg), 0.0)) * 0.0034,
        dz_shift=+0.0050, hem_inner_set=hem_inner_set, hem_pair_bm=hem_pair_bm,
        vert_side=vert_side, side_val=0.0, reverse_winding=True,
    )
    for side in (+1.0, -1.0):
        cuff_r = sh["sleeve_rings"][side][-1]
        c_ctr = sum((v.co for v in cuff_r), Vector((0, 0, 0))) / 16.0
        _add_rolled_hem_ring(
            bm, uv_layer, cuff_r,
            lambda k, v, cc=c_ctr, s=side: (Vector((0.0, cc.y - v.co.y, cc.z - v.co.z)).normalized() * 0.0030
                                            + Vector((-s * 0.006, 0.0, 0.0))),
            dz_shift=0.0, hem_inner_set=hem_inner_set, hem_pair_bm=hem_pair_bm,
            vert_side=vert_side, side_val=side, reverse_winding=(side < 0),
        )

    # 3. Crisp 3D Left-Chest Mitered Patch Pocket (centered over left pec x=+0.088, z=1.326)
    shell_bvh = _shell_bvh_from_bm(bm, outer_set)

    def pocket_pt(tu, tv):
        u_c = (tu - 0.5) * 2.0
        x = 0.088 + u_c * 0.034
        z_bot = 1.288 + 0.008 * (abs(u_c) ** 1.6)
        z = z_bot + (1.362 - z_bot) * tv
        return Vector((x, -0.155, z))

    _add_surface_patch_3d(
        bm, uv_layer, shell_bvh, pocket_pt,
        lambda tu, tv: Vector((0.28 + 0.14 * (tu - 0.5), -0.95, 0.04)).normalized(),
        nu=5, nv=5, lift=0.0026, uv_box=(0.54, 0.82, 0.78, 0.98),
        vert_side=vert_side, side_val=3.0,
    )

    return _finalize_shirt_mesh(bm, name, outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# SHIRT 2: CLASSIC OXFORD BUTTON-DOWN SHIRT (LONG SLEEVE)
# =====================================================================
def build_shirt_02_button_down(body_obj, bvhs, name="Cloth_Shirt_02_ButtonDown"):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def z_hem(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        side_lift = 0.028 * (math.sin(ang_f) ** 2.0)
        return 0.992 + side_lift - 0.008 * gauss(ang_f, math.pi, 0.55)

    def z_neck(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        front_v = -0.028 * gauss(ang_f, 0.0, 0.28)
        return 1.444 + front_v + 0.056 * smoothstep(0.0, 1.15, ang_f) - 0.004 * smoothstep(2.4, math.pi, ang_f)

    def torso_off(th, z, r, nr):
        waist_ease = 0.0054 * gauss(z, 1.170, 0.080)
        hem_clear = 0.0024 * smoothstep(1.065, 1.000, z)
        sh_ease = 0.0032 * smoothstep(1.415, 1.465, z) * smoothstep(0.25, 0.85, abs(math.sin(th)))
        return 0.0102 + waist_ease + hem_clear + sh_ease

    def sleeve_off(x, phi, t_sl):
        sh_cap = 0.0032 * smoothstep(0.270, 0.210, x) * max(0.0, math.sin(phi))
        elb_ease = 0.0068 * gauss(x, 0.418, 0.052)
        bot_drape = 0.0038 * max(0.0, -math.sin(phi)) * (1.0 - 0.60 * smoothstep(0.70, 1.0, t_sl))
        return 0.0096 + elb_ease + bot_drape + sh_cap

    # Full-length articulated sleeve reaching wrist (x = 0.616 m) with 5 smooth elbow twist-transition loops!
    sleeve_xs = [0.210, 0.242, 0.280, 0.322, 0.364, 0.402, 0.410, 0.418, 0.427, 0.436, 0.474, 0.514, 0.554, 0.590, 0.616]
    sh = _build_sleeved_shirt_shell(
        bm, uv_layer, bvhs, z_hem, z_neck, sleeve_xs, torso_off, sleeve_off,
        chest_bridge=0.014, waist_drape=0.50, armpit_drop=0.011,
    )
    rings = sh["rings"]
    outer_set = sh["outer_set"]
    vert_side = sh["vert_side"]
    hem_inner_set, hem_pair_bm, rigid_groups = set(), {}, {}
    next_gid = 1

    shell_bvh = _shell_bvh_from_bm(bm, outer_set)

    # 1. Sleek Structured 3D Two-Piece Stand + Pressed Pointed Collar + Front Open-V Inner Lip
    _add_turned_collar(
        bm, uv_layer, rings[-1], bvhs, vert_side, shell_bvh=shell_bvh,
        stand_h=0.019, leaf_drop=0.040, front_open_cols=2,
        point_drop_extra=0.024, stand_out=0.0032, leaf_out=0.0085,
    )
    front_v = [rings[-1][38], rings[-1][39], rings[-1][0], rings[-1][1], rings[-1][2]]
    front_v_in = []
    for v in front_v:
        vi = bm.verts.new(v.co + Vector((0.0, +0.0036, -0.0026)))
        vert_side[vi] = 2.0
        hem_inner_set.add(vi)
        hem_pair_bm[vi] = v
        front_v_in.append(vi)
    for i in range(len(front_v) - 1):
        _set_quad_uv(safe_face(bm, (front_v[i], front_v[i + 1], front_v_in[i + 1], front_v_in[i])),
                     uv_layer, 0.05, 0.82, 0.15, 0.86)

    # 2. Rolled bottom hem & crisp 3D barrel wrist cuffs + cuff buttons
    n_seg = len(rings[0])
    _add_rolled_hem_ring(
        bm, uv_layer, rings[0],
        lambda k, v: Vector((-math.sin(2.0 * math.pi * k / n_seg), math.cos(2.0 * math.pi * k / n_seg), 0.0)) * 0.0036,
        dz_shift=+0.0050, hem_inner_set=hem_inner_set, hem_pair_bm=hem_pair_bm,
        vert_side=vert_side, side_val=0.0, reverse_winding=True,
    )
    for side in (+1.0, -1.0):
        cuff_r = sh["sleeve_rings"][side][-1]
        c_ctr = sum((v.co for v in cuff_r), Vector((0, 0, 0))) / 16.0
        _add_rolled_hem_ring(
            bm, uv_layer, cuff_r,
            lambda k, v, cc=c_ctr, s=side: (Vector((0.0, cc.y - v.co.y, cc.z - v.co.z)).normalized() * 0.0032
                                            + Vector((-s * 0.0065, 0.0, 0.0))),
            dz_shift=0.0, hem_inner_set=hem_inner_set, hem_pair_bm=hem_pair_bm,
            vert_side=vert_side, side_val=side, reverse_winding=(side < 0),
        )
        _, _, next_gid = _add_sleeve_cuff_band(
            bm, uv_layer, sh["sleeve_rings"][side][-3], sh["sleeve_rings"][side][-1],
            side=side, flare=0.0036, vert_side=vert_side,
            uv_box=(0.54, 0.82, 0.78, 0.96),
            add_button=True, rigid_groups=rigid_groups, next_gid=next_gid,
        )

    # 3. Crisp Raised 3D Front Center Placket + 7 Rimmed 4-Hole Buttons
    z_pl_bot = rings[0][0].co.z + 0.005
    z_pl_top = rings[-1][0].co.z - 0.003

    def placket_pt(tu, tv):
        x = (tu - 0.5) * 0.028
        z = z_pl_bot + (z_pl_top - z_pl_bot) * tv
        return Vector((x, -0.165, z))

    pl_grid = _add_surface_patch_3d(
        bm, uv_layer, shell_bvh, placket_pt, lambda tu, tv: Vector((0.0, -1.0, 0.0)),
        nu=3, nv=14, lift=0.0026, uv_box=(0.54, 0.82, 0.64, 0.98),
        vert_side=vert_side, side_val=3.0,
    )
    for b_i in range(7):
        tb = 0.09 + 0.83 * (b_i / 6.0)
        pb, nb = _sample_patch_point(pl_grid, 0.5, tb)
        _add_3d_button(bm, uv_layer, pb + nb * 0.0004, nb, radius=0.0050, thickness=0.0024,
                       vert_side=vert_side, rigid_groups=rigid_groups, group_id=next_gid)
        next_gid += 1

    # 4. Crisp Left-Chest Pointed Oxford Patch Pocket
    def pocket_pt(tu, tv):
        u_c = (tu - 0.5) * 2.0
        x = 0.088 + u_c * 0.032
        z_bot = 1.288 + 0.009 * (abs(u_c) ** 1.5)
        z = z_bot + (1.360 - z_bot) * tv
        return Vector((x, -0.160, z))

    _add_surface_patch_3d(
        bm, uv_layer, shell_bvh, pocket_pt,
        lambda tu, tv: Vector((0.28 + 0.14 * (tu - 0.5), -0.95, 0.04)).normalized(),
        nu=5, nv=5, lift=0.0026, uv_box=(0.65, 0.82, 0.79, 0.98),
        vert_side=vert_side, side_val=3.0,
    )

    return _finalize_shirt_mesh(bm, name, outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# SHIRT 3: HEAVYWEIGHT PULLOVER FLEECE HOODIE (LONG SLEEVE + 3D HOOD)
# =====================================================================
def build_shirt_03_hoodie(body_obj, bvhs, name="Cloth_Shirt_03_Hoodie"):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def z_hem(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        return 1.006 - 0.006 * gauss(ang_f, math.pi, 0.70)

    def z_neck(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        return 1.446 + 0.054 * smoothstep(0.0, 1.15, ang_f) - 0.004 * smoothstep(2.4, math.pi, ang_f)

    def torso_off(th, z, r, nr):
        rib_cinch = -0.0038 * smoothstep(2.5, 0.0, float(r))
        sh_ease = 0.0030 * smoothstep(1.415, 1.465, z) * smoothstep(0.25, 0.85, abs(math.sin(th)))
        plush = 0.0155 + 0.0055 * gauss(z, 1.20, 0.10) + rib_cinch + sh_ease
        return plush

    def sleeve_off(x, phi, t_sl):
        sh_cap = 0.0030 * smoothstep(0.270, 0.210, x) * max(0.0, math.sin(phi))
        cuff_taper = -0.0045 * smoothstep(0.80, 1.00, t_sl)
        elb_full = 0.0042 * gauss(x, 0.418, 0.052)
        bot_drape = 0.0056 * max(0.0, -math.sin(phi)) * (1.0 - 0.65 * smoothstep(0.75, 1.0, t_sl))
        return 0.0138 + elb_full + bot_drape + cuff_taper + sh_cap

    sleeve_xs = [0.210, 0.242, 0.280, 0.322, 0.364, 0.402, 0.410, 0.418, 0.427, 0.436, 0.474, 0.514, 0.554, 0.588, 0.614]
    sh = _build_sleeved_shirt_shell(
        bm, uv_layer, bvhs, z_hem, z_neck, sleeve_xs, torso_off, sleeve_off,
        chest_bridge=0.018, waist_drape=0.72, armpit_drop=0.015,
    )
    rings = sh["rings"]
    outer_set = sh["outer_set"]
    vert_side = sh["vert_side"]
    hem_inner_set, hem_pair_bm, rigid_groups = set(), {}, {}
    next_gid = 1

    # Re-map bottom 2 torso rings & wrist cuff rings to 2x2 vertical rib UV strip
    n_seg = len(rings[0])
    rib_v_set = set(rings[0]) | set(rings[1]) | set(rings[2])
    for side in (+1.0, -1.0):
        rib_v_set.update(sh["sleeve_rings"][side][-1])
        rib_v_set.update(sh["sleeve_rings"][side][-2])
        rib_v_set.update(sh["sleeve_rings"][side][-3])
    for f in sh["shell_faces"]:
        if all(v in rib_v_set for v in f.verts):
            for lp in f.loops:
                uv = lp[uv_layer].uv
                lp[uv_layer].uv = (0.02 + (uv.x % 1.0) * 0.46, 0.81 + ((uv.y * 4.0) % 1.0) * 0.16)

    # 1. Rolled bottom hem & wrist cuff lips
    _add_rolled_hem_ring(
        bm, uv_layer, rings[0],
        lambda k, v: Vector((-math.sin(2.0 * math.pi * k / n_seg), math.cos(2.0 * math.pi * k / n_seg), 0.0)) * 0.0044,
        dz_shift=+0.0060, hem_inner_set=hem_inner_set, hem_pair_bm=hem_pair_bm,
        vert_side=vert_side, side_val=0.0, reverse_winding=True,
    )
    for side in (+1.0, -1.0):
        cuff_r = sh["sleeve_rings"][side][-1]
        c_ctr = sum((v.co for v in cuff_r), Vector((0, 0, 0))) / 16.0
        _add_rolled_hem_ring(
            bm, uv_layer, cuff_r,
            lambda k, v, cc=c_ctr, s=side: (Vector((0.0, cc.y - v.co.y, cc.z - v.co.z)).normalized() * 0.0038
                                            + Vector((-s * 0.0065, 0.0, 0.0))),
            dz_shift=0.0, hem_inner_set=hem_inner_set, hem_pair_bm=hem_pair_bm,
            vert_side=vert_side, side_val=side, reverse_winding=(side < 0),
        )

    # 2. Sculpted Plush 3D Resting Double-Layer Fleece Hood draped behind muscular traps/nape!
    h_cols = list(range(2, n_seg - 1))
    nh = len(h_cols)
    hood_stations = [
        (0.005, +0.017, 1.06, 0.45),
        (0.030, +0.032, 1.18, 0.72),
        (0.074, +0.024, 1.28, 0.88),
        (0.110, -0.026, 1.22, 0.94),
        (0.100, -0.082, 1.04, 0.96),
        (0.062, -0.120, 0.80, 0.98),
        (0.026, -0.108, 0.66, 1.00),
    ]
    hood_rows = [[rings[-1][k] for k in h_cols]]
    for st_i, (dy_b, dz_b, x_sc, env_p) in enumerate(hood_stations):
        h_row = []
        for idx, k in enumerate(h_cols):
            t_back = math.sin(math.pi * idx / float(nh - 1)) ** 0.75
            p0 = rings[-1][k].co
            th = 2.0 * math.pi * k / float(n_seg)
            rad = Vector((math.sin(th), -math.cos(th), 0.0)).normalized()
            w_drape = (0.14 + 0.86 * (t_back ** 1.15)) if st_i >= 1 else (0.45 + 0.55 * t_back)
            px = p0.x * (1.0 + (x_sc - 1.0) * t_back)
            py = p0.y + dy_b * w_drape + rad.y * (0.007 * (1.0 - t_back))
            pz = p0.z + dz_b * (0.35 + 0.65 * t_back if dz_b > 0 else t_back ** 1.1)
            p_cand = Vector((px, py, pz))
            loc_t, nor_t, _, _ = bvhs["torso"].find_nearest(p_cand)
            if loc_t is not None:
                nn_t = nor_t.normalized()
                min_c = 0.018 if st_i < 6 else 0.012
                if (p_cand - loc_t).dot(nn_t) < min_c:
                    p_cand = loc_t + nn_t * min_c
            if p_cand.z > 1.498 and p_cand.y < -0.035:
                p_cand.z = 1.498
            vh = bm.verts.new(p_cand)
            vert_side[vh] = 2.5
            h_row.append(vh)
        hood_rows.append(h_row)

    for r_i in range(len(hood_rows) - 1):
        va = 0.02 + 0.48 * (r_i / float(len(hood_rows) - 1))
        vb = 0.02 + 0.48 * ((r_i + 1) / float(len(hood_rows) - 1))
        for i in range(nh - 1):
            f = safe_face(bm, (hood_rows[r_i][i], hood_rows[r_i][i + 1],
                               hood_rows[r_i + 1][i + 1], hood_rows[r_i + 1][i]))
            _set_quad_uv(f, uv_layer, i / float(nh - 1), va, (i + 1) / float(nh - 1), vb)

    front_nk = [rings[-1][38], rings[-1][39], rings[-1][0], rings[-1][1], rings[-1][2]]
    front_up, front_in = [], []
    for v in front_nk:
        vu = bm.verts.new(v.co + Vector((0.0, -0.0035, +0.0125)))
        vi = bm.verts.new(v.co + Vector((0.0, +0.0045, +0.0035)))
        vert_side[vu] = 2.0; vert_side[vi] = 2.0
        hem_inner_set.add(vi); hem_pair_bm[vi] = v
        front_up.append(vu); front_in.append(vi)
    for i in range(len(front_nk) - 1):
        _set_quad_uv(safe_face(bm, (front_nk[i], front_nk[i + 1], front_up[i + 1], front_up[i])),
                     uv_layer, 0.05, 0.82, 0.15, 0.92)
        _set_quad_uv(safe_face(bm, (front_up[i], front_up[i + 1], front_in[i + 1], front_in[i])),
                     uv_layer, 0.05, 0.92, 0.15, 0.96)

    # 3. Wide Crisp 3D Front Kangaroo Muff Pocket
    shell_bvh = _shell_bvh_from_bm(bm, outer_set)

    def kang_pt(tu, tv):
        u_c = (tu - 0.5) * 2.0
        hw = 0.126 - 0.040 * (tv ** 1.15)
        x = u_c * hw
        z = 1.052 + 0.130 * tv
        return Vector((x, -0.165, z))

    _add_surface_patch_3d(
        bm, uv_layer, shell_bvh, kang_pt,
        lambda tu, tv: Vector((0.48 * ((tu - 0.5) * 2.0), -0.88, 0.0)).normalized(),
        nu=7, nv=5, lift=0.0048, uv_box=(0.54, 0.82, 0.78, 0.98),
        vert_side=vert_side, side_val=3.0,
    )

    # 4. Twin Cream Braided 3D Drawstring Cords + Silver Metallic Grommets & Aglets
    for sgn in (+1.0, -1.0):
        p_grom, n_grom = _snap_to_shell(shell_bvh, Vector((sgn * 0.028, -0.130, 1.434)),
                                        Vector((sgn * 0.18, -0.98, 0.10)), offset=0.0024)
        _add_3d_button(bm, uv_layer, p_grom, n_grom, radius=0.0048, thickness=0.0020,
                       vert_side=vert_side, rigid_groups=rigid_groups, group_id=next_gid,
                       uv_box=(0.91, 0.82, 0.98, 0.97))
        next_gid += 1

        n_cord = 11
        cord_rings = []
        for ci in range(n_cord):
            tc = ci / float(n_cord - 1)
            xc = sgn * (0.028 + 0.013 * math.sin(tc * math.pi * 0.85) + 0.004 * tc)
            zc = 1.432 - 0.142 * tc
            pc, nc = _snap_to_shell(shell_bvh, Vector((xc, -0.165, zc)),
                                    Vector((sgn * 0.18, -0.98, 0.04)), offset=0.0050)
            tang = Vector((sgn * 0.08, -0.08, -1.0)).normalized()
            tx = tang.cross(nc).normalized()
            rad_c = 0.0032 if ci < n_cord - 2 else 0.0035
            is_aglet = (ci >= n_cord - 2)
            ring_c = []
            for m in range(6):
                ang = 2.0 * math.pi * m / 6.0
                vc = bm.verts.new(pc + (tx * math.cos(ang) + nc * math.sin(ang)) * rad_c)
                vert_side[vc] = 3.0
                if is_aglet:
                    rigid_groups[vc] = next_gid
                ring_c.append(vc)
            cord_rings.append(ring_c)
        for ci in range(n_cord - 1):
            is_ag = (ci >= n_cord - 2)
            ubox = (0.91, 0.82, 0.98, 0.97) if is_ag else (0.81, 0.81, 0.89, 0.98)
            for m in range(6):
                mn = (m + 1) % 6
                _set_quad_uv(safe_face(bm, (cord_rings[ci][m], cord_rings[ci][mn],
                                            cord_rings[ci + 1][mn], cord_rings[ci + 1][m])), uv_layer, *ubox)
        tip = cord_rings[-1]
        _set_quad_uv(safe_face(bm, (tip[0], tip[1], tip[2], tip[3])), uv_layer, 0.91, 0.82, 0.98, 0.97)
        _set_quad_uv(safe_face(bm, (tip[3], tip[4], tip[5], tip[0])), uv_layer, 0.91, 0.82, 0.98, 0.97)
        next_gid += 1

    return _finalize_shirt_mesh(bm, name, outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# SHIRT 4: ROLLED-SLEEVE PLAID FLANNEL WORKSHIRT (3/4 ROLLED CUFFS)
# =====================================================================
def build_shirt_04_flannel(body_obj, bvhs, name="Cloth_Shirt_04_Flannel"):
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def z_hem(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        side_lift = 0.024 * (math.sin(ang_f) ** 2.0)
        return 0.996 + side_lift - 0.008 * gauss(ang_f, math.pi, 0.55)

    def z_neck(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        front_v = -0.032 * gauss(ang_f, 0.0, 0.30)
        return 1.444 + front_v + 0.056 * smoothstep(0.0, 1.15, ang_f) - 0.004 * smoothstep(2.4, math.pi, ang_f)

    def torso_off(th, z, r, nr):
        waist_ease = 0.0064 * gauss(z, 1.170, 0.085)
        hem_clear = 0.0024 * smoothstep(1.065, 1.000, z)
        sh_ease = 0.0032 * smoothstep(1.415, 1.465, z) * smoothstep(0.25, 0.85, abs(math.sin(th)))
        return 0.0112 + waist_ease + hem_clear + sh_ease

    def sleeve_off(x, phi, t_sl):
        sh_cap = 0.0032 * smoothstep(0.270, 0.210, x) * max(0.0, math.sin(phi))
        elb_ease = 0.0070 * gauss(x, 0.418, 0.052)
        bot_drape = 0.0048 * max(0.0, -math.sin(phi)) * (0.45 + 0.55 * t_sl)
        return 0.0106 + elb_ease + bot_drape + sh_cap

    sleeve_xs = [0.210, 0.242, 0.280, 0.322, 0.364, 0.402, 0.410, 0.418, 0.427, 0.436, 0.474, 0.510]
    sh = _build_sleeved_shirt_shell(
        bm, uv_layer, bvhs, z_hem, z_neck, sleeve_xs, torso_off, sleeve_off,
        chest_bridge=0.016, waist_drape=0.56, armpit_drop=0.012,
    )
    rings = sh["rings"]
    outer_set = sh["outer_set"]
    vert_side = sh["vert_side"]
    hem_inner_set, hem_pair_bm, rigid_groups = set(), {}, {}
    next_gid = 1

    shell_bvh = _shell_bvh_from_bm(bm, outer_set)

    # 1. Sleek Camp/Point Workshirt Collar + Open-V Rolled Inner Lip
    _add_turned_collar(
        bm, uv_layer, rings[-1], bvhs, vert_side, shell_bvh=shell_bvh,
        stand_h=0.020, leaf_drop=0.044, front_open_cols=2,
        point_drop_extra=0.026, stand_out=0.0034, leaf_out=0.0095,
    )
    front_v = [rings[-1][38], rings[-1][39], rings[-1][0], rings[-1][1], rings[-1][2]]
    front_v_in = []
    for v in front_v:
        vi = bm.verts.new(v.co + Vector((0.0, +0.0038, -0.0026)))
        vert_side[vi] = 2.0
        hem_inner_set.add(vi)
        hem_pair_bm[vi] = v
        front_v_in.append(vi)
    for i in range(len(front_v) - 1):
        _set_quad_uv(safe_face(bm, (front_v[i], front_v[i + 1], front_v_in[i + 1], front_v_in[i])),
                     uv_layer, 0.05, 0.82, 0.15, 0.86)

    # 2. Rolled bottom hem & thick 3D folded rolled-up forearm cuffs + cuff buttons
    n_seg = len(rings[0])
    _add_rolled_hem_ring(
        bm, uv_layer, rings[0],
        lambda k, v: Vector((-math.sin(2.0 * math.pi * k / n_seg), math.cos(2.0 * math.pi * k / n_seg), 0.0)) * 0.0038,
        dz_shift=+0.0052, hem_inner_set=hem_inner_set, hem_pair_bm=hem_pair_bm,
        vert_side=vert_side, side_val=0.0, reverse_winding=True,
    )
    for side in (+1.0, -1.0):
        cuff_r = sh["sleeve_rings"][side][-1]
        c_ctr = sum((v.co for v in cuff_r), Vector((0, 0, 0))) / 16.0
        _add_rolled_hem_ring(
            bm, uv_layer, cuff_r,
            lambda k, v, cc=c_ctr, s=side: (Vector((0.0, cc.y - v.co.y, cc.z - v.co.z)).normalized() * 0.0036
                                            + Vector((-s * 0.0065, 0.0, 0.0))),
            dz_shift=0.0, hem_inner_set=hem_inner_set, hem_pair_bm=hem_pair_bm,
            vert_side=vert_side, side_val=side, reverse_winding=(side < 0),
        )
        _, _, next_gid = _add_sleeve_cuff_band(
            bm, uv_layer, sh["sleeve_rings"][side][-2], sh["sleeve_rings"][side][-1],
            side=side, flare=0.0056, vert_side=vert_side,
            uv_box=(0.54, 0.82, 0.78, 0.96),
            add_button=True, rigid_groups=rigid_groups, next_gid=next_gid,
        )

    # 3. Crisp Raised 3D Front Center Placket + 7 Horn Buttons
    z_pl_bot = rings[0][0].co.z + 0.005
    z_pl_top = rings[-1][0].co.z - 0.003

    def placket_pt(tu, tv):
        x = (tu - 0.5) * 0.029
        z = z_pl_bot + (z_pl_top - z_pl_bot) * tv
        return Vector((x, -0.168, z))

    pl_grid = _add_surface_patch_3d(
        bm, uv_layer, shell_bvh, placket_pt, lambda tu, tv: Vector((0.0, -1.0, 0.0)),
        nu=3, nv=14, lift=0.0028, uv_box=(0.54, 0.82, 0.64, 0.98),
        vert_side=vert_side, side_val=3.0,
    )
    for b_i in range(7):
        tb = 0.09 + 0.83 * (b_i / 6.0)
        pb, nb = _sample_patch_point(pl_grid, 0.5, tb)
        _add_3d_button(bm, uv_layer, pb + nb * 0.0004, nb, radius=0.0050, thickness=0.0024,
                       vert_side=vert_side, rigid_groups=rigid_groups, group_id=next_gid)
        next_gid += 1

    # 4. Twin Symmetrical Crisp Chest Flap Pockets with 3D Pointed Flaps & Horn Buttons!
    for sgn in (+1.0, -1.0):
        def fpkt_pt(tu, tv, s=sgn):
            u_c = (tu - 0.5) * 2.0
            x = s * 0.088 + u_c * 0.033
            z_b = 1.288 + 0.007 * (abs(u_c) ** 1.5)
            z = z_b + (1.356 - z_b) * tv
            return Vector((x, -0.168, z))

        def fpkt_dir(tu, tv, s=sgn):
            u_c = (tu - 0.5) * 2.0
            return Vector((s * 0.28 + 0.12 * u_c, -0.95, 0.04)).normalized()

        _add_surface_patch_3d(
            bm, uv_layer, shell_bvh, fpkt_pt, fpkt_dir,
            nu=5, nv=4, lift=0.0028, uv_box=(0.65, 0.82, 0.79, 0.98),
            vert_side=vert_side, side_val=3.0,
        )

        def flap_pt(tu, tv, s=sgn):
            u_c = (tu - 0.5) * 2.0
            x = s * 0.088 + u_c * 0.034
            z_b = 1.334 + 0.010 * (abs(u_c) ** 1.3)
            z = z_b + (1.362 - z_b) * tv
            return Vector((x, -0.168, z))

        fl_grid = _add_surface_patch_3d(
            bm, uv_layer, shell_bvh, flap_pt, fpkt_dir,
            nu=5, nv=3, lift=0.0048, uv_box=(0.54, 0.82, 0.65, 0.92),
            vert_side=vert_side, side_val=3.0,
        )
        pfb, nfb = _sample_patch_point(fl_grid, 0.5, 0.38)
        _add_3d_button(bm, uv_layer, pfb + nfb * 0.0004, nfb, radius=0.0044, thickness=0.0021,
                       vert_side=vert_side, rigid_groups=rigid_groups, group_id=next_gid)
        next_gid += 1

    return _finalize_shirt_mesh(bm, name, outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# SHIRT 5: RIBBED SLEEVELESS HENLEY SHIRT (4-BUTTON PLACKET + BOUND ARMHOLES)
# =====================================================================
def build_shirt_05_henley(body_obj, bvhs, name="Cloth_Shirt_05_Henley"):
    """Athletic sleeveless ribbed Henley shirt tailored to masculine shoulders & pecs with
    deep armhole clearance, broad anatomical shoulder straps, 4-button 3D Henley placket & ribbed hem."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # Exclude ONLY T-pose arms (z > 1.335, min|x| >= 0.206) while keeping 100% of shoulders, scapula & masculine hips!
    bme = body_obj.data
    bme.calc_loop_triangles()
    b_verts = [v.co.copy() for v in bme.vertices]
    torso_tris = [
        tuple(t.vertices) for t in bme.loop_triangles
        if max(b_verts[i].z for i in t.vertices) < 1.500
        and min(b_verts[i].z for i in t.vertices) > 0.88
        and not (min(abs(b_verts[i].x) for i in t.vertices) >= 0.206 and min(b_verts[i].z for i in t.vertices) > 1.335)
    ]
    strap_tris = [
        tuple(t.vertices) for t in bme.loop_triangles
        if max(b_verts[i].z for i in t.vertices) < 1.500
        and min(b_verts[i].z for i in t.vertices) > 1.26
        and not (min(abs(b_verts[i].x) for i in t.vertices) >= 0.195 and min(b_verts[i].z for i in t.vertices) > 1.335)
    ]
    bvh_t = BVHTree.FromPolygons(b_verts, torso_tris, all_triangles=True)
    bvh_s = BVHTree.FromPolygons(b_verts, strap_tris, all_triangles=True)

    n_seg = 48
    n_rows = 16
    vert_side = {}
    outer_set = set()
    shell_faces = []
    hem_inner_set, hem_pair_bm, rigid_groups = set(), {}, {}
    next_gid = 1

    def z_hem(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        return 1.014 - 0.007 * gauss(ang_f, 0.0, 0.70) - 0.005 * gauss(ang_f, math.pi, 0.70)

    def top_z(th):
        ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
        front_scoop = -0.036 * gauss(ang_f, 0.0, 0.30)
        axilla_dip = -0.112 * gauss(ang_f, math.pi * 0.52, 0.38)
        back_scoop = -0.022 * gauss(ang_f, math.pi, 0.44)
        return 1.424 + front_scoop + axilla_dip + back_scoop

    fracs = [0.00, 0.07, 0.14, 0.22, 0.30, 0.38, 0.47, 0.55, 0.63, 0.71, 0.78, 0.85, 0.90, 0.94, 0.97, 1.00]
    rings = []
    for r in range(n_rows):
        fv = fracs[r]
        ring = []
        for k in range(n_seg):
            th = 2.0 * math.pi * k / float(n_seg)
            ang_f = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
            ang_b = abs(((th - math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
            z = z_hem(th) + (top_z(th) - z_hem(th)) * fv
            ax_hug = gauss(ang_f, math.pi * 0.52, 0.36) * smoothstep(0.55, 1.0, fv)
            hem_clear = 0.0020 * smoothstep(1.065, 1.010, z)
            off = 0.0086 - 0.0012 * ax_hug + hem_clear
            p = _snap_ray(bvh_t, Vector((0.0, 0.012, z)), Vector((math.sin(th), -math.cos(th), 0.0)), offset=off, max_dist=0.30)
            if ang_f < 0.42 and 1.265 < z < 1.400:
                p.y -= 0.011 * gauss(ang_f, 0.0, 0.20) * smoothstep(1.265, 1.315, z) * (1.0 - smoothstep(1.365, 1.402, z))
            if ang_b < 0.34 and z > 1.02:
                p.y += 0.009 * gauss(ang_b, 0.0, 0.16)
            v = bm.verts.new(p)
            ring.append(v)
            outer_set.add(v)
            vert_side[v] = 0.0
        rings.append(ring)

    for r in range(n_rows - 1):
        va = 0.02 + 0.48 * fracs[r]
        vb = 0.02 + 0.48 * fracs[r + 1]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            f = safe_face(bm, (rings[r][k], rings[r][kn], rings[r + 1][kn], rings[r + 1][k]))
            if f is not None:
                shell_faces.append(f)
                _set_quad_uv(f, uv_layer, k / float(n_seg), va, (k + 1) / float(n_seg), vb)

    # Broad anatomical shoulder straps centered on shoulders (cols 4..7 -> 21..18, zero neck/armhole wings!)
    strap_skip = set()
    for side, f_cols, b_cols in (
        (+1.0, (4, 5, 6, 7), (21, 20, 19, 18)),
        (-1.0, (44, 43, 42, 41), (27, 28, 29, 30)),
    ):
        for j in range(3):
            strap_skip.add(tuple(sorted((f_cols[j], f_cols[j + 1]))))
            strap_skip.add(tuple(sorted((b_cols[j], b_cols[j + 1]))))
        v_front = [rings[-1][c] for c in f_cols]
        v_back = [rings[-1][c] for c in b_cols]
        n_st = 14
        raw = [[v.co.copy() for v in v_front]]
        for i in range(1, n_st - 1):
            t = i / float(n_st - 1)
            ang = math.radians(24.0 + 138.0 * t)
            rd = Vector((0.0, -math.cos(ang), math.sin(ang))).normalized()
            row_pts = []
            for j in range(4):
                p_lin = v_front[j].co.lerp(v_back[j].co, t)
                x_bow = side * (-0.006 * math.sin(math.pi * t))
                p_hit = _snap_ray(bvh_s, Vector((p_lin.x + x_bow, 0.014, 1.385)), rd, offset=0.0082, max_dist=0.15)
                if (p_hit - p_lin).length > 0.105:
                    loc_fb, nor_fb, _, _ = bvh_s.find_nearest(p_lin + Vector((0.0, 0.0, 0.052 * math.sin(math.pi * t))))
                    if loc_fb is not None:
                        p_hit = loc_fb + nor_fb.normalized() * 0.0082
                row_pts.append(p_hit)
            raw.append(row_pts)
        raw.append([v.co.copy() for v in v_back])

        for _ in range(3):
            for i in range(1, n_st - 1):
                for j in range(4):
                    avg = (raw[i - 1][j] + raw[i + 1][j]) * 0.5
                    raw[i][j] = raw[i][j].lerp(avg, 0.35)
                    loc, nor, _, _ = bvh_s.find_nearest(raw[i][j])
                    if loc is not None:
                        nn = nor.normalized()
                        if (raw[i][j] - loc).dot(nn) < 0.0080:
                            raw[i][j] = loc + nn * 0.0080

        s_rows = [v_front]
        for i in range(1, n_st - 1):
            s_v = []
            for p in raw[i]:
                vv = bm.verts.new(p)
                outer_set.add(vv)
                vert_side[vv] = 0.0
                s_v.append(vv)
            s_rows.append(s_v)
        s_rows.append(v_back)

        for i in range(n_st - 1):
            ra, rb = s_rows[i], s_rows[i + 1]
            va = 0.54 + 0.24 * (i / float(n_st - 1))
            vb = 0.54 + 0.24 * ((i + 1) / float(n_st - 1))
            for j in range(3):
                q = (ra[j], ra[j + 1], rb[j + 1], rb[j]) if side > 0 else (ra[j + 1], ra[j], rb[j], rb[j + 1])
                f = safe_face(bm, q)
                if f is not None:
                    shell_faces.append(f)
                    _set_quad_uv(f, uv_layer, 0.05 + 0.12 * j, va, 0.05 + 0.12 * (j + 1), vb)

    _add_rolled_hem_ring(
        bm, uv_layer, rings[0],
        lambda k, v: Vector((-math.sin(2.0 * math.pi * k / n_seg), math.cos(2.0 * math.pi * k / n_seg), 0.0)) * 0.0034,
        dz_shift=+0.0045, hem_inner_set=hem_inner_set, hem_pair_bm=hem_pair_bm,
        vert_side=vert_side, side_val=0.0, reverse_winding=True,
    )
    in_top = {}
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        if tuple(sorted((k, kn))) in strap_skip:
            continue
        for idx in (k, kn):
            if idx not in in_top:
                th = 2.0 * math.pi * idx / float(n_seg)
                in_d = Vector((-math.sin(th), math.cos(th), 0.0))
                vi = bm.verts.new(rings[-1][idx].co + in_d * 0.0032 + Vector((0.0, 0.0, -0.0028)))
                in_top[idx] = vi
                hem_inner_set.add(vi)
                hem_pair_bm[vi] = rings[-1][idx]
                vert_side[vi] = 0.0
        _set_quad_uv(safe_face(bm, (rings[-1][k], rings[-1][kn], in_top[kn], in_top[k])),
                     uv_layer, 0.05, 0.82, 0.45, 0.88)

    taubin_smooth_bm(bm, iterations=3, lam=0.30, mu=-0.32,
                     mask_fn=lambda v: 0.0 if v in hem_inner_set or v in rings[0] else 0.60, pin_boundary=True)
    _orient_shell_outward(bm, shell_faces)
    _ensure_shell_clearance(bm, {"torso": bvh_t, "join": bvh_t, "arm_l": bvh_t, "arm_r": bvh_t},
                            vert_side, outer_set, min_vert_torso=0.0074, min_face_torso=0.0052, passes=4)
    _orient_shell_outward(bm, shell_faces)

    # Crisp Straight 3D 4-Button Henley Front Box Placket + 4 Rimmed Tortoiseshell Buttons
    shell_bvh = _shell_bvh_from_bm(bm, outer_set)
    z_pl_top = rings[-1][0].co.z - 0.003
    z_pl_bot = z_pl_top - 0.145

    def henley_pt(tu, tv):
        x = (tu - 0.5) * 0.028
        z = z_pl_bot + (z_pl_top - z_pl_bot) * tv
        return Vector((x, -0.165, z))

    pl_grid = _add_surface_patch_3d(
        bm, uv_layer, shell_bvh, henley_pt, lambda tu, tv: Vector((0.0, -1.0, 0.0)),
        nu=3, nv=8, lift=0.0026, uv_box=(0.54, 0.82, 0.72, 0.98),
        vert_side=vert_side, side_val=3.0,
    )
    for bi in range(4):
        tb = 0.15 + 0.72 * (bi / 3.0)
        pb, nb = _sample_patch_point(pl_grid, 0.5, tb)
        _add_3d_button(bm, uv_layer, pb + nb * 0.0004, nb, radius=0.0050, thickness=0.0024,
                       vert_side=vert_side, rigid_groups=rigid_groups, group_id=next_gid)
        next_gid += 1

    return _finalize_shirt_mesh(bm, name, outer_set, vert_side, hem_pair_bm, rigid_groups)


# =====================================================================
# MASTER BUILDER & RUNTIME TOGGLE API
# =====================================================================
def build_all_shirts(body_obj):
    """Build all 5 detailed toggleable shirts for masculine_model_v2 in a `Wardrobe_Shirts` collection."""
    col = bpy.data.collections.get("Wardrobe_Shirts")
    if col is None:
        col = bpy.data.collections.new("Wardrobe_Shirts")
        bpy.context.scene.collection.children.link(col)

    bvhs = _build_shirt_bvhs(body_obj)
    builders = [
        ("Cloth_Shirt_01_CrewTee",    build_shirt_01_crew_tee),
        ("Cloth_Shirt_02_ButtonDown", build_shirt_02_button_down),
        ("Cloth_Shirt_03_Hoodie",     build_shirt_03_hoodie),
        ("Cloth_Shirt_04_Flannel",    build_shirt_04_flannel),
        ("Cloth_Shirt_05_Henley",     build_shirt_05_henley),
    ]
    meshes = []
    by_name = {}
    for sname, fn in builders:
        obj = fn(body_obj, bvhs, name=sname)
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
        meshes.append(obj)
        by_name[sname] = obj

    return dict(collection=col, meshes=meshes, by_name=by_name)


def set_active_shirt(shirts, active_name=None):
    """Show only `active_name` from `shirts` (or hide all when `active_name is None`)."""
    if shirts is None:
        return
    for nm, obj in shirts["by_name"].items():
        vis = (active_name is not None and nm == active_name)
        obj.hide_viewport = not vis
        obj.hide_render = not vis
