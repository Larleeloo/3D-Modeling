"""5 In-Game Toggleable Stylized Facial Hair Variants (v2.1 refined, landmark-adaptive for v2 characters).

Builds 5 distinct, 100% pure-quad, BVH-snapped, mouth-slit-safe facial hair meshes tailored
directly to `proportions.HEAD` and the actual sculpted `Body` mesh:
  1. FacialHair_01_Stubble     (~468 tris) : Feathered RGBA designer stubble sheet hugging cheeks/jaw/chin/lip
  2. FacialHair_02_ShortBeard  (~860 tris) : Groomed boxed/tapered sculpted short full beard + connected mustache
  3. FacialHair_03_LongBeard  (~1160 tris) : Seamless heroic sculpted flowing long beard + full swept mustache
  4. FacialHair_04_Mustache    (~288 tris) : Classic sculpted natural chevron/swept mustache
  5. FacialHair_05_Goatee      (~550 tris) : Clean rounded circled goatee (mustache + soul patch + chin beard)

Every vertex carries a `"fh_region"` float mesh attribute:
  +1.0 -> Upper lip / Mustache zone (weighted strictly above mouth slit; zero lip-bridge on open jaw!)
  -1.0 -> Lower lip / Chin / Jaw / Cheek beard zone (follows `jaw`, `lip_lo`, cheeks smoothly!)
  -2.0 -> Hanging lower Long Beard drape below chin (follows `jaw` + smooth `Head`/`Neck` chest-safe blend!)
"""

import math
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import proportions as P
from .math_utils import smoothstep, gauss, pchip, safe_face, taubin_smooth_bm, mesh_stats

H = P.HEAD

FACIAL_HAIR_SPECS = [
    ("FacialHair_01_Stubble",    "Stubble"),
    ("FacialHair_02_ShortBeard", "Short Beard"),
    ("FacialHair_03_LongBeard",  "Long Beard"),
    ("FacialHair_04_Mustache",   "Mustache"),
    ("FacialHair_05_Goatee",     "Goatee"),
]
FACIAL_HAIR_NAMES = [s[0] for s in FACIAL_HAIR_SPECS]


def _build_face_neck_bvh(body_obj, include_chest=False):
    """Build BVHTree for face, jaw, neck (and upper chest if include_chest=True)."""
    z_min = (H["neck_join_z"] - 0.22) if include_chest else (H["neck_join_z"] - 0.04)
    me = body_obj.data
    me.calc_loop_triangles()
    verts = [v.co.copy() for v in me.vertices]
    tris = []
    for t in me.loop_triangles:
        vs = [verts[i] for i in t.vertices]
        if max(v.z for v in vs) < z_min:
            continue
        # Exclude ear pinnae protruding past cheek plane so sideburn/beard edges stay smooth
        if max(abs(v.x) for v in vs) > H["head_hw"] + 0.005 and min(v.z for v in vs) < H["ear_z_mid"] + 0.032:
            continue
        tris.append(tuple(t.vertices))
    return BVHTree.FromPolygons(verts, tris, all_triangles=True)


def _snap_ray(bvh, origin, direction, offset=0.0012, max_dist=0.26):
    """Cast ray from outside inward toward `origin` onto actual sculpted Body surface."""
    d = direction.normalized()
    start_out = origin + d * max_dist
    loc, nor, _, _ = bvh.ray_cast(start_out, -d, max_dist * 1.45)
    if loc is not None:
        if nor.dot(d) < 0.0:
            nor = -nor
        nn = nor.normalized()
        return loc + nn * offset, loc, nn
    loc, nor, _, _ = bvh.find_nearest(origin + d * 0.09)
    if loc is not None:
        if nor.dot(d) < 0.0:
            nor = -nor
        nn = nor.normalized()
        return loc + nn * offset, loc, nn
    return origin + d * (0.09 + offset), origin + d * 0.09, d


def _snap_jaw_point(bvh, th, z_target, y_pull=0.0, offset=0.0012):
    """Snap a point at azimuth `th` (0=front, +/-pi/2=sides) and height `z_target` onto face/jaw/submental BVH."""
    core_z = H["mouth_z"] + 0.014
    core = Vector((0.0, 0.006, core_z))
    r_h = H["head_hw"] * (0.98 - 0.30 * max(0.0, y_pull))
    aim_pt = Vector((
        math.sin(th) * r_h,
        -math.cos(th) * (0.088 * (1.0 - 0.42 * y_pull)) + 0.006,
        z_target,
    ))
    ray_dir = (aim_pt - core)
    if ray_dir.length < 1e-5:
        ray_dir = Vector((0.0, -1.0, 0.0))
    return _snap_ray(bvh, core, ray_dir, offset=offset)


def _finalize_fh_mesh(bm, name, region_tags):
    """Convert bmesh to smooth-shaded Blender object with `fh_region` vertex attribute."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    reg_vals = [float(region_tags.get(v, -1.0)) for v in bm.verts]

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))

    attr = me.attributes.new(name="fh_region", type="FLOAT", domain="POINT")
    attr.data.foreach_set("value", reg_vals)
    me.update()

    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    print(f"[facial_hair] {name}: {mesh_stats(obj)}")
    return obj


def _slit_z(ax):
    """Exact mouth slit height Z at horizontal distance `ax` from midline."""
    mw = H["mouth_hw"]
    t = min(1.0, ax / max(mw, 1e-4))
    return H["mouth_z"] - 0.0003 * gauss(t, 0.0, 0.24) + 0.0006 * (t ** 2.0)


def _lower_lip_bottom_z(ax):
    """Bottom vermilion border of the lower lip so beards/goatees frame lips cleanly without covering them."""
    mw = H["mouth_hw"]
    t = min(1.0, ax / max(mw, 1e-4))
    lo_h = pchip([0.0, 0.25, 0.55, 0.82, 1.0], [0.0074, 0.0072, 0.0056, 0.0025, 0.0004], t)
    return _slit_z(ax) - lo_h


def _upper_lip_top_z(ax):
    """Upper vermilion border of upper lip so mustaches sit cleanly above the mouth opening."""
    mw = H["mouth_hw"]
    t = min(1.0, ax / max(mw, 1e-4))
    up_h = pchip([0.0, 0.22, 0.50, 0.78, 1.0], [0.0050, 0.0058, 0.0046, 0.0021, 0.0003], t)
    return _slit_z(ax) + up_h


def _enforce_bvh_clear(bm, bvh, verts, min_clear=0.0010, exclude=None):
    """Ensure no visible outer facial-hair vertex ever dips below min_clear outside Body skin."""
    excl = exclude or set()
    for v in verts:
        if v in excl:
            continue
        loc, nor, _, _ = bvh.find_nearest(v.co)
        if loc is not None:
            nn = nor.normalized()
            signed = (v.co - loc).dot(nn)
            if signed < min_clear:
                v.co = loc + nn * min_clear


def _beard_cheek_top_z(th, ax_approx):
    """Smooth C1 barber-trimmed cheek-line + lower-lip border connecting cleanly into hair sideburn.

    Stays strictly below the recessed mouth-corner cavity (zero lip-corner dimple pinch or open-mouth spike)
    while rising cleanly just outside the corner to overlap smoothly under the mustache wings.
    """
    mw = H["mouth_hw"]
    mz = H["mouth_z"]
    ez = H["ear_z_mid"]
    ath = abs(th)

    # Lower-lip border smoothly dips below vermilion & stays ~2.4 mm below mouth-corner crease
    t_lip = min(1.0, ax_approx / max(mw * 1.05, 1e-4))
    soul_rise = 0.0026 * gauss(ax_approx, 0.0, 0.0056)
    z_lip = _lower_lip_bottom_z(min(ax_approx, mw * 0.94)) - 0.0012 + soul_rise
    z_lip = min(z_lip, mz - 0.0022)

    # Natural concave cheek sweep starting just outside mouth corner -> hair sideburn base (ez + 0.018)
    th_corner = math.asin(min(0.95, (mw * 1.08) / max(H["head_hw"] * 0.96, 1e-4)))
    t_chk = smoothstep(th_corner, math.radians(74.0), ath)
    z_corner = mz - 0.0024
    z_sideburn = ez + 0.018
    z_cheek = z_corner * (1.0 - t_chk) + z_sideburn * t_chk - 0.0085 * (math.sin(math.pi * t_chk) ** 1.15)

    # Smooth C1 blend across mouth corner (mw * 0.88 -> mw * 1.24)
    w_chk = smoothstep(mw * 0.88, mw * 1.24, ax_approx)
    return z_lip * (1.0 - w_chk) + z_cheek * w_chk


def _add_sculpted_mustache_shell(bm, uv_layer, bvh, region_tags,
                                 width_mult=1.34, loft_center=0.0056, loft_corner=0.0024,
                                 corner_drop=0.0042, top_margin=0.0020, bottom_overhang=0.0018,
                                 n_u=22, n_v=5):
    """Build a closed, smooth, sculpted pure-quad mustache hugging the upper lip (tagged region +1.0)."""
    mw = H["mouth_hw"]
    half_span = mw * width_mult
    z_nose = H["nose_base_z"] - top_margin
    core_y = 0.004

    grid = []
    outer_verts = set()
    inner_verts = set()

    for r in range(n_v):
        fv = r / float(n_v - 1)  # 0 = top (under nose), 1 = bottom (upper lip rim)
        row = []
        for k in range(n_u):
            u = -1.0 + 2.0 * k / float(n_u - 1)  # -1 right -> +1 left
            au = abs(u)
            x = u * half_span

            corner_curve = smoothstep(0.38, 1.0, au) ** 1.30
            z_top = (
                z_nose
                - 0.0016 * gauss(au, 0.0, 0.16)
                - (0.0072 + corner_drop * 0.78) * corner_curve
            )
            ax = abs(x)
            if ax <= mw * 1.02:
                z_bot_lip = _upper_lip_top_z(ax) - bottom_overhang * (1.0 - 0.5 * (ax / max(mw, 1e-4)))
            else:
                z_bot_lip = _slit_z(mw) + 0.0004 - corner_drop * smoothstep(mw * 0.92, half_span, ax)
            z_bot = max(z_bot_lip, _slit_z(min(ax, mw)) + 0.0014 * smoothstep(mw * 1.04, mw * 0.60, ax))
            if z_top < z_bot + 0.0026:
                z_top = z_bot + 0.0026

            z = z_top * (1.0 - fv) + z_bot * fv

            th = math.atan2(x, 0.088)
            ray_d = Vector((math.sin(th), -math.cos(th), 0.0)).normalized()
            _, p_s, n_s = _snap_ray(bvh, Vector((0.0, core_y, z)), ray_d, offset=0.0)

            env_v = math.sin(math.pi * fv) ** 0.72
            env_u = (1.0 - au * au) ** 0.55
            phil_groove = 1.0 - 0.22 * gauss(au, 0.0, 0.12)
            comb_tex = 0.00045 * math.sin(u * 18.0) * env_v * env_u

            loft = (loft_corner + (loft_center - loft_corner) * env_u) * env_v * phil_groove + comb_tex
            over_out = 0.0010 * smoothstep(0.45, 0.92, fv) * (1.0 - 0.6 * corner_curve)
            off = 0.0010 + max(0.0, loft + over_out)
            if r == 0 or r == n_v - 1 or k == 0 or k == n_u - 1:
                off = 0.00095 + 0.0008 * env_u * (1.0 if r == n_v - 1 else 0.0)

            p = p_s + n_s * off
            p.z -= 0.0008 * smoothstep(0.50, 1.0, fv) * env_u
            v = bm.verts.new(p)
            region_tags[v] = +1.0
            row.append(v)
            outer_verts.add(v)
        grid.append(row)

    for r in range(n_v - 1):
        v0 = 0.20 + 0.60 * (r / float(n_v - 1))
        v1 = 0.20 + 0.60 * ((r + 1) / float(n_v - 1))
        for k in range(n_u - 1):
            u0 = (k / float(n_u - 1)) * 1.15
            u1 = ((k + 1) / float(n_u - 1)) * 1.15
            f = safe_face(bm, (grid[r][k], grid[r][k + 1], grid[r + 1][k + 1], grid[r + 1][k]))
            if f:
                for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uv

    perim = (
        [grid[0][k] for k in range(n_u)]
        + [grid[r][n_u - 1] for r in range(1, n_v)]
        + [grid[n_v - 1][k] for k in range(n_u - 2, -1, -1)]
        + [grid[r][0] for r in range(n_v - 2, 0, -1)]
    )
    in_perim = []
    for v in perim:
        loc, nor, _, _ = bvh.find_nearest(v.co)
        p_in = (loc + nor.normalized() * 0.00015) if loc is not None else v.co
        vi = bm.verts.new(p_in)
        region_tags[vi] = +1.0
        in_perim.append(vi)
        inner_verts.add(vi)

    np_len = len(perim)
    for i in range(np_len):
        inext = (i + 1) % np_len
        f = safe_face(bm, (perim[i], in_perim[i], in_perim[inext], perim[inext]))
        if f:
            for lp in f.loops:
                lp[uv_layer].uv = (0.5, 0.85)

    taubin_smooth_bm(
        bm, iterations=2, lam=0.24, mu=-0.25,
        mask_fn=lambda v: 0.0 if v in inner_verts else (0.55 if v in outer_verts else 0.0),
        pin_boundary=True,
    )
    _enforce_bvh_clear(bm, bvh, outer_verts, min_clear=0.00095)


# =====================================================================
# 1. FACIALHAIR_01_STUBBLE (Feathered RGBA Designer Stubble Sheet)
# =====================================================================
def build_stubble(body_obj, name="FacialHair_01_Stubble"):
    """Build sleek, skin-hugging feathered RGBA stubble sheet split cleanly at mouth slit (~468 tris)."""
    bvh = _build_face_neck_bvh(body_obj, include_chest=False)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    region_tags = {}

    mw = H["mouth_hw"]
    cz = H["chin_z"]
    z_nose = H["nose_base_z"] - 0.0010

    # --- Part A: Upper-Lip Mustache Stubble Strip (region +1.0) ---
    nu_m, nv_m = 16, 4
    half_m = mw * 1.54
    m_grid = []
    for r in range(nv_m):
        fv = r / float(nv_m - 1)
        row = []
        for k in range(nu_m):
            u = -1.0 + 2.0 * k / float(nu_m - 1)
            au = abs(u)
            x = u * half_m
            ax = abs(x)
            z_top = z_nose - 0.0075 * (smoothstep(0.45, 1.0, au) ** 1.3)
            if ax <= mw * 1.02:
                z_bot = _upper_lip_top_z(ax) - 0.0004
            else:
                z_bot = _slit_z(mw) - 0.0046 * smoothstep(mw * 0.92, half_m, ax)
            z = z_top * (1.0 - fv) + z_bot * fv
            th = math.atan2(x, 0.088)
            ray_d = Vector((math.sin(th), -math.cos(th), 0.0)).normalized()
            p, _, _ = _snap_ray(bvh, Vector((0.0, 0.004, z)), ray_d, offset=0.00118)
            v = bm.verts.new(p)
            region_tags[v] = +1.0
            row.append(v)
        m_grid.append(row)

    for r in range(nv_m - 1):
        v0, v1 = r / float(nv_m - 1), (r + 1) / float(nv_m - 1)
        for k in range(nu_m - 1):
            u0, u1 = k / float(nu_m - 1), (k + 1) / float(nu_m - 1)
            f = safe_face(bm, (m_grid[r][k], m_grid[r][k + 1], m_grid[r + 1][k + 1], m_grid[r + 1][k]))
            if f:
                for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uv

    # --- Part B: Lower Cheek, Jaw, Chin & Submental Stubble Sheet (region -1.0) ---
    nu_b, nv_b = 28, 8
    b_grid = []
    for r in range(nv_b):
        fv = r / float(nv_b - 1)
        row = []
        # Wrap slightly further back along jaw corner (79 deg) while staying neatly in front of ear at top (74 deg)
        max_th = math.radians(74.0 + 5.5 * smoothstep(0.15, 0.80, fv))
        for k in range(nu_b):
            u = -1.0 + 2.0 * k / float(nu_b - 1)
            au = abs(u)
            th = u * max_th
            ax_approx = abs(math.sin(th)) * H["head_hw"] * 0.96

            z_top = _beard_cheek_top_z(th, ax_approx)
            z_bot = (cz - 0.016) * (1.0 - 0.25 * au) + (H["jaw_angle_z"] - 0.024) * (0.25 * au)
            z = z_top * (1.0 - fv) + z_bot * fv
            y_pull = smoothstep(0.55, 1.0, fv) * (0.85 - 0.30 * au)

            p, _, _ = _snap_jaw_point(bvh, th, z, y_pull=y_pull, offset=0.00095)
            v = bm.verts.new(p)
            region_tags[v] = -1.0
            row.append(v)
        b_grid.append(row)

    for r in range(nv_b - 1):
        v0, v1 = r / float(nv_b - 1), (r + 1) / float(nv_b - 1)
        for k in range(nu_b - 1):
            u0, u1 = k / float(nu_b - 1), (k + 1) / float(nu_b - 1)
            f = safe_face(bm, (b_grid[r][k], b_grid[r][k + 1], b_grid[r + 1][k + 1], b_grid[r + 1][k]))
            if f:
                for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uv

    taubin_smooth_bm(bm, iterations=2, lam=0.24, mu=-0.25, pin_boundary=False)
    _enforce_bvh_clear(bm, bvh, list(bm.verts), min_clear=0.00088)
    return _finalize_fh_mesh(bm, name, region_tags)


# =====================================================================
# 2. FACIALHAIR_02_SHORTBEARD (Groomed Sculpted Short Full Beard + Mustache)
# =====================================================================
def build_short_beard(body_obj, name="FacialHair_02_ShortBeard"):
    """Build sleek, groomed boxed/tapered sculpted short full beard + connected mustache (~860 tris)."""
    bvh = _build_face_neck_bvh(body_obj, include_chest=False)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    region_tags = {}

    sc = H["head_hw"] / 0.0790
    cz = H["chin_z"]

    # --- Part A: Seamlessly Connected Sculpted Mustache (region +1.0) ---
    _add_sculpted_mustache_shell(
        bm, uv_layer, bvh, region_tags,
        width_mult=1.52, loft_center=0.0054 * sc, loft_corner=0.0032 * sc,
        corner_drop=0.0056 * sc, top_margin=0.0020, bottom_overhang=0.0016,
        n_u=18, n_v=5,
    )

    # --- Part B: Sculpted Full Short Beard Connecting Cleanly to Sideburns & Jaw Corner (region -1.0) ---
    nu, nv = 28, 9
    grid = []
    outer_verts = set()
    inner_verts = set()

    for r in range(nv):
        fv = r / float(nv - 1)
        row = []
        # Sideburn base sits at 73 deg in front of ear; sweeps smoothly back to 79.5 deg around gonial jaw corner!
        max_th = math.radians(73.0 + 6.5 * smoothstep(0.12, 0.72, fv) - 2.0 * smoothstep(0.80, 1.0, fv))
        for k in range(nu):
            u = -1.0 + 2.0 * k / float(nu - 1)
            au = abs(u)
            th = u * max_th
            ax_approx = abs(math.sin(th)) * H["head_hw"] * 0.96

            z_top = _beard_cheek_top_z(th, ax_approx)
            z_bot = (cz - 0.0155) * (1.0 - 0.24 * au) + (H["jaw_angle_z"] - 0.023) * (0.24 * au)
            z = z_top * (1.0 - fv) + z_bot * fv
            y_pull = smoothstep(0.58, 1.0, fv) * (0.85 - 0.28 * au)

            _, p_s, n_s = _snap_jaw_point(bvh, th, z, y_pull=y_pull, offset=0.0)

            env_v = math.sin(math.pi * (0.04 + 0.92 * fv)) ** 0.72
            side_taper = 1.0 - 0.44 * smoothstep(0.56, 1.0, au)
            chin_boost = 0.0036 * sc * gauss(au, 0.0, 0.34) * gauss(fv, 0.56, 0.26)
            jaw_def = 0.0022 * sc * gauss(au, 0.58, 0.22) * gauss(fv, 0.55, 0.25)
            grooves = (0.00075 * math.sin(th * 26.0) + 0.00040 * math.cos(th * 44.0 + fv * 3.0)) * env_v * (1.0 - 0.6 * au)

            base_t = (0.0056 * sc * side_taper + chin_boost + jaw_def) * env_v + grooves
            if r == 0 or r == nv - 1 or k == 0 or k == nu - 1:
                off = 0.0018 if r == 0 else 0.00135
            else:
                off = max(0.0015, 0.0015 + base_t)

            grow_dir = Vector((math.sin(th) * 0.65, -math.cos(th) * 0.78, -0.32 * smoothstep(0.25, 0.78, fv))).normalized()
            out_d = (n_s * 0.62 + grow_dir * 0.38).normalized()
            p = p_s + out_d * off
            p.z -= 0.0068 * sc * gauss(au, 0.0, 0.36) * gauss(fv, 0.68, 0.20)

            v = bm.verts.new(p)
            region_tags[v] = -1.0
            row.append(v)
            outer_verts.add(v)
        grid.append(row)

    for r in range(nv - 1):
        v0 = 0.08 + 0.84 * (r / float(nv - 1))
        v1 = 0.08 + 0.84 * ((r + 1) / float(nv - 1))
        for k in range(nu - 1):
            u0 = (k / float(nu - 1)) * 2.4
            u1 = ((k + 1) / float(nu - 1)) * 2.4
            f = safe_face(bm, (grid[r][k], grid[r][k + 1], grid[r + 1][k + 1], grid[r + 1][k]))
            if f:
                for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uv

    perim = (
        [grid[0][k] for k in range(nu)]
        + [grid[r][nu - 1] for r in range(1, nv)]
        + [grid[nv - 1][k] for k in range(nu - 2, -1, -1)]
        + [grid[r][0] for r in range(nv - 2, 0, -1)]
    )
    in_perim = []
    for v in perim:
        loc, nor, _, _ = bvh.find_nearest(v.co)
        p_in = (loc + nor.normalized() * 0.00015) if loc is not None else v.co
        vi = bm.verts.new(p_in)
        region_tags[vi] = -1.0
        in_perim.append(vi)
        inner_verts.add(vi)

    np_len = len(perim)
    for i in range(np_len):
        inext = (i + 1) % np_len
        f = safe_face(bm, (perim[i], in_perim[i], in_perim[inext], perim[inext]))
        if f:
            for lp in f.loops:
                lp[uv_layer].uv = (0.5, 0.94)

    taubin_smooth_bm(
        bm, iterations=3, lam=0.26, mu=-0.27,
        mask_fn=lambda v: 0.0 if v in inner_verts else (0.65 if v in outer_verts else 0.0),
        pin_boundary=True,
    )
    _enforce_bvh_clear(bm, bvh, outer_verts, min_clear=0.00155)
    return _finalize_fh_mesh(bm, name, region_tags)


# =====================================================================
# 3. FACIALHAIR_03_LONGBEARD (Continuous Seamless Sculpted Flowing Long Beard)
# =====================================================================
def build_long_beard(body_obj, name="FacialHair_03_LongBeard"):
    """Build unified, seamless, heroic sculpted flowing long beard + full mustache (~1,422 tris, ZERO shelf!)."""
    bvh_face = _build_face_neck_bvh(body_obj, include_chest=False)
    bvh_full = _build_face_neck_bvh(body_obj, include_chest=True)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    region_tags = {}

    sc = H["head_hw"] / 0.0790
    cz = H["chin_z"]
    beard_len = 0.114 * sc  # ~11.4 cm lush sculpted cascade below chin!

    # --- Part A: Full Swept Connected Mustache (region +1.0) ---
    _add_sculpted_mustache_shell(
        bm, uv_layer, bvh_face, region_tags,
        width_mult=1.56, loft_center=0.0066 * sc, loft_corner=0.0038 * sc,
        corner_drop=0.0064 * sc, top_margin=0.0018, bottom_overhang=0.0020,
        n_u=18, n_v=5,
    )

    # --- Part B: Seamless Continuous 28-Col Sculpted Long Beard (Cheeks -> Jaw -> Flowing Cascade!) ---
    # Every hanging row interpolates C1-smoothly directly from row 4 (chin/jawline) -> ZERO stair-step shelf
    # and ZERO hollow chin gap or rear notch in Side Profile!
    nu = 28
    front_grid = []
    back_grid = []
    outer_verts = set()
    inner_verts = set()

    # Upper 5 rows (r = 0..4): cheek/sideburn -> lower mandibular jaw & chin apex
    upper_fracs = [0.00, 0.24, 0.50, 0.76, 1.00]
    for r, fv in enumerate(upper_fracs):
        row = []
        max_th = math.radians(73.5 + 6.0 * smoothstep(0.10, 0.85, fv))
        for k in range(nu):
            u = -1.0 + 2.0 * k / float(nu - 1)
            au = abs(u)
            th = u * max_th
            ax_approx = abs(math.sin(th)) * H["head_hw"] * 0.96

            z_top = _beard_cheek_top_z(th, ax_approx)
            # Smooth continuous diagonal jaw-to-chin transition at r=4 (no abrupt drop!)
            z_jaw_row = (cz - 0.004) * (1.0 - 0.36 * (au ** 1.5)) + (H["jaw_angle_z"] - 0.016) * (0.36 * (au ** 1.5))
            z = z_top * (1.0 - fv) + z_jaw_row * fv
            _, p_s, n_s = _snap_jaw_point(bvh_face, th, z, y_pull=0.0, offset=0.0)

            t_thick = smoothstep(0.0, 0.92, fv)
            side_w = 1.0 - 0.30 * smoothstep(0.55, 1.0, au)
            chin_full = 0.0040 * sc * gauss(au, 0.0, 0.45) * t_thick
            grooves = (
                0.0010 * math.sin(u * 19.0)
                + 0.0005 * math.cos(u * 35.0)
            ) * t_thick * (1.0 - 0.45 * au)

            if r == 0:
                off = 0.0018
            elif k == 0 or k == nu - 1:
                off = 0.0014 + 0.0032 * t_thick
            else:
                off = 0.0017 + (0.0086 * sc * side_w + chin_full) * t_thick + grooves

            grow_dir = Vector((math.sin(th) * 0.68, -math.cos(th) * 0.82, -0.26 * t_thick)).normalized()
            out_d = (n_s * 0.48 + grow_dir * 0.52).normalized()
            p = p_s + out_d * off
            v = bm.verts.new(p)
            region_tags[v] = -1.0
            row.append(v)
            outer_verts.add(v)
        front_grid.append(row)

    # Exact row-4 anchor positions for C1-continuous front & side-profile flow!
    r4_pts = [v.co.copy() for v in front_grid[4]]
    y0_front = 0.5 * (r4_pts[nu // 2 - 1].y + r4_pts[nu // 2].y)
    y0_side = 0.5 * (r4_pts[0].y + r4_pts[-1].y)

    # Submental throat anchor row right behind row 4 so back wall seals seamlessly to underside of jaw!
    sub_neck_row = []
    sub_neck_pts = []
    for k in range(nu):
        u = -1.0 + 2.0 * k / float(nu - 1)
        au = abs(u)
        if k == 0 or k == nu - 1:
            sub_neck_row.append(front_grid[4][k])
            sub_neck_pts.append(r4_pts[k].copy())
        else:
            th = u * math.radians(78.0)
            z_sn = (cz - 0.015) * (1.0 - 0.25 * au) + (H["jaw_angle_z"] - 0.022) * (0.25 * au)
            p_sn, _, _ = _snap_jaw_point(bvh_face, th, z_sn, y_pull=0.72, offset=0.0005)
            vsn = bm.verts.new(p_sn)
            region_tags[vsn] = -1.0
            sub_neck_row.append(vsn)
            sub_neck_pts.append(p_sn.copy())
            inner_verts.add(vsn)

    # 8 Smooth Hanging Cascade Rows (r = 5..12): monotonic C1 front & rear side-profile silhouette!
    hang_ts = [0.12, 0.26, 0.42, 0.58, 0.74, 0.87, 0.96, 1.00]
    y_tip_front = y0_front + 0.0095 * sc
    y_tip_side = y_tip_front + 0.0125 * sc
    y_tip_back = y_tip_front + 0.0165 * sc

    for h_i, ht in enumerate(hang_ts):
        s_taper = ht ** 1.32
        x_scale = 1.0 - 0.75 * s_taper  # full jaw width -> sleek rounded-V tip (0.25x)

        # Smooth monotonic front centerline: continues straight from y0_front gently toward chest (ZERO bulge!)
        y_fc = y0_front + (y_tip_front - y0_front) * (ht ** 1.45)
        # Smooth monotonic side-edge line: sweeps in one clean diagonal from jaw corner y0_side -> y_tip_side!
        s_side = smoothstep(0.0, 1.0, ht ** 0.90)
        y_sc = y0_side * (1.0 - s_side) + y_tip_side * s_side
        z_tip_c = cz - 0.004 - beard_len * ht

        row_f = []
        row_b = []
        for k in range(nu):
            u = -1.0 + 2.0 * k / float(nu - 1)
            au = abs(u)
            p4 = r4_pts[k]
            p_sn = sub_neck_pts[k]

            # 1. X: taper smoothly from exact row-4 X coordinate
            x_f = p4.x * x_scale

            # 2. Z: smoothly blend jaw slant into graceful rounded-V cascade
            z_cascade = z_tip_c + 0.017 * sc * (au ** 1.65) * (1.0 - 0.55 * ht)
            z_blend = smoothstep(0.0, 0.55, ht)
            z_f = (p4.z - beard_len * ht * 0.92) * (1.0 - z_blend) + z_cascade * z_blend

            # 3. Y: smooth convex cross-section from y_fc (center) -> y_sc (side edge), blended C1 from p4.y!
            arch_d = max(0.010 * sc, y_sc - y_fc)
            y_arch = y_fc + (au ** 1.68) * arch_d
            # At ht=0, y_arch ALREADY matches y0_front at u=0 and y0_side at u=+-1; gentle blend smooths intermediates
            y_blend = smoothstep(0.0, 0.38, ht)
            wave = (
                0.0016 * math.sin(u * 15.0 + 0.25 * math.sin(ht * 3.0))
                + 0.0009 * math.cos(u * 27.0 - ht * 1.6)
            ) * math.sin(math.pi * (0.10 + 0.82 * ht)) * (1.0 - 0.55 * au * au)
            y_f = p4.y * (1.0 - y_blend) + y_arch * y_blend - wave

            # Strict clearance in front of throat & upper chest / sternum!
            p_f = Vector((x_f, y_f, z_f))
            loc_c, nor_c, _, _ = bvh_full.find_nearest(p_f)
            if loc_c is not None:
                nn_c = nor_c.normalized()
                if (p_f - loc_c).dot(nn_c) < 0.0055:
                    pushed = loc_c + nn_c * 0.0055
                    p_f.y = min(p_f.y, pushed.y)

            vf = bm.verts.new(p_f)
            region_tags[vf] = -2.0
            row_f.append(vf)
            outer_verts.add(vf)

            # 4. Solid seamless back wall staying cleanly inside/aligned with side profile & clear of neck/chest!
            if 0 < k < nu - 1:
                # Smooth target back-wall Y: connects side edges y_sc -> softly rounded rear mass (NEVER pokes past y_sc!)
                y_b_tip = y_sc + 0.0040 * sc * (1.0 - au * au) * smoothstep(0.35, 1.0, ht)
                y_b = p_sn.y * (1.0 - s_side) + y_b_tip * s_side
                # Ensure clean minimum thickness & never protrude behind outer side silhouette y_sc at upper/mid heights
                y_b = max(p_f.y + 0.010 * sc * (1.0 - 0.35 * au * au), y_b)
                y_b = min(y_b, max(y_sc, y_tip_back))
                p_b = Vector((p_f.x * 0.94, y_b, p_f.z + 0.002))
                loc_b, nor_b, _, _ = bvh_full.find_nearest(p_b)
                if loc_b is not None:
                    nn_b = nor_b.normalized()
                    if (p_b - loc_b).dot(nn_b) < 0.0038:
                        pushed_b = loc_b + nn_b * 0.0038
                        p_b.y = min(p_b.y, pushed_b.y)
                        p_b.y = max(p_b.y, p_f.y + 0.007 * sc)
                vb = bm.verts.new(p_b)
                region_tags[vb] = -2.0
                row_b.append(vb)
            else:
                row_b.append(vf)

        front_grid.append(row_f)
        back_grid.append(row_b)

    # Stitch continuous front beard grid (rows 0..12) in 100% pure quads
    n_tot = len(front_grid)
    for r in range(n_tot - 1):
        v0 = 0.04 + 0.92 * (r / float(n_tot - 1))
        v1 = 0.04 + 0.92 * ((r + 1) / float(n_tot - 1))
        for k in range(nu - 1):
            u0 = (k / float(nu - 1)) * 2.6
            u1 = ((k + 1) / float(nu - 1)) * 2.6
            f = safe_face(bm, (front_grid[r][k], front_grid[r][k + 1], front_grid[r + 1][k + 1], front_grid[r + 1][k]))
            if f:
                for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uv

    # Stitch solid back wall behind hanging beard (sub_neck_row -> back_grid)
    all_back = [sub_neck_row] + back_grid
    for r in range(len(all_back) - 1):
        v0 = 0.25 + 0.70 * (r / float(len(all_back) - 1))
        v1 = 0.25 + 0.70 * ((r + 1) / float(len(all_back) - 1))
        for k in range(nu - 1):
            u0 = (k / float(nu - 1)) * 2.4
            u1 = ((k + 1) / float(nu - 1)) * 2.4
            f = safe_face(bm, (all_back[r][k + 1], all_back[r][k], all_back[r + 1][k], all_back[r + 1][k + 1]))
            if f:
                for lp, uv in zip(f.loops, ((u1, v0), (u0, v0), (u0, v1), (u1, v1))):
                    lp[uv_layer].uv = uv

    # Close bottom rounded tip cleanly in 100% pure quads (2*nu - 2 = 54-vert even oval ring!)
    rf_bot = front_grid[-1]
    rb_bot = back_grid[-1]
    bot_loop = list(rf_bot) + [rb_bot[k] for k in range(nu - 2, 0, -1)]
    M = len(bot_loop)
    half_m = M // 2
    cap_quads = [(bot_loop[0], bot_loop[1], bot_loop[2], bot_loop[M - 1])]
    for j in range(2, half_m - 1):
        cap_quads.append((bot_loop[j], bot_loop[j + 1], bot_loop[M - j], bot_loop[M + 1 - j]))
    cap_quads.append((bot_loop[half_m - 1], bot_loop[half_m], bot_loop[half_m + 1], bot_loop[half_m + 2]))
    for q in cap_quads:
        f = safe_face(bm, q)
        if f:
            for lp in f.loops:
                lp[uv_layer].uv = (0.5, 0.96)

    # Flush return lip along upper cheek & sideburn perimeter
    up_perim = (
        [front_grid[r][0] for r in range(4, 0, -1)]
        + [front_grid[0][k] for k in range(nu)]
        + [front_grid[r][nu - 1] for r in range(1, 5)]
    )
    in_up = []
    for v in up_perim:
        loc, nor, _, _ = bvh_face.find_nearest(v.co)
        p_in = (loc + nor.normalized() * 0.00015) if loc is not None else v.co
        vi = bm.verts.new(p_in)
        region_tags[vi] = -1.0
        in_up.append(vi)
        inner_verts.add(vi)
    for i in range(len(up_perim) - 1):
        f = safe_face(bm, (up_perim[i], in_up[i], in_up[i + 1], up_perim[i + 1]))
        if f:
            for lp in f.loops:
                lp[uv_layer].uv = (0.5, 0.12)

    taubin_smooth_bm(
        bm, iterations=4, lam=0.30, mu=-0.30,
        mask_fn=lambda v: 0.0 if v in inner_verts else (0.78 if v in outer_verts else 0.45),
        pin_boundary=True,
    )
    up_outer = [v for r in range(5) for v in front_grid[r]]
    _enforce_bvh_clear(bm, bvh_face, up_outer, min_clear=0.0016)
    return _finalize_fh_mesh(bm, name, region_tags)


# =====================================================================
# 4. FACIALHAIR_04_MUSTACHE (Classic Sculpted Natural Chevron/Swept Mustache)
# =====================================================================
def build_mustache(body_obj, name="FacialHair_04_Mustache"):
    """Build standalone classic sculpted natural chevron/swept mustache (~288 tris)."""
    bvh = _build_face_neck_bvh(body_obj, include_chest=False)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    region_tags = {}

    sc = H["head_hw"] / 0.0790
    _add_sculpted_mustache_shell(
        bm, uv_layer, bvh, region_tags,
        width_mult=1.34, loft_center=0.0060 * sc, loft_corner=0.0024 * sc,
        corner_drop=0.0044 * sc, top_margin=0.0018, bottom_overhang=0.0018,
        n_u=22, n_v=6,
    )
    return _finalize_fh_mesh(bm, name, region_tags)


# =====================================================================
# 5. FACIALHAIR_05_GOATEE (Clean Rounded Sculpted Circled Goatee + Soul Patch)
# =====================================================================
def build_goatee(body_obj, name="FacialHair_05_Goatee"):
    """Build stylish, clean sculpted circled goatee (mustache + soul patch + chin beard, ~550 tris)."""
    bvh = _build_face_neck_bvh(body_obj, include_chest=False)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    region_tags = {}

    sc = H["head_hw"] / 0.0790
    mw = H["mouth_hw"]
    cz = H["chin_z"]

    # --- Part A: Sleek Connected Goatee Mustache (region +1.0) ---
    _add_sculpted_mustache_shell(
        bm, uv_layer, bvh, region_tags,
        width_mult=1.32, loft_center=0.0050 * sc, loft_corner=0.0028 * sc,
        corner_drop=0.0062 * sc, top_margin=0.0021, bottom_overhang=0.0015,
        n_u=18, n_v=5,
    )

    # --- Part B: Smoothly Rounded Chin Beard + Soul Patch + Soft Corner Connectors (region -1.0) ---
    nu, nv = 20, 8
    grid = []
    outer_verts = set()
    inner_verts = set()

    for r in range(nv):
        fv = r / float(nv - 1)
        row = []
        # Taper smoothly narrower near mouth corners (27 deg) -> fuller rounded chin (31 deg) -> tucked bottom (24 deg)!
        max_th = math.radians(27.5 + 3.5 * math.sin(math.pi * fv) - 3.5 * (fv ** 2.2))
        for k in range(nu):
            u = -1.0 + 2.0 * k / float(nu - 1)
            au = abs(u)
            th = u * max_th
            ax_approx = abs(math.sin(th)) * H["head_hw"] * 0.96

            # Smoothly rounded top edge: gentle soul patch peak + soft curved connector rising smoothly to mustache tip!
            soul_peak = 0.0034 * gauss(au, 0.0, 0.19)
            corner_tab = 0.0058 * gauss(au, 0.86, 0.16)
            z_top = _lower_lip_bottom_z(min(ax_approx, mw)) - 0.0006 + soul_peak + corner_tab

            z_bot = (cz - 0.0165) + 0.0105 * (au ** 1.75)
            z = z_top * (1.0 - fv) + z_bot * fv
            y_pull = smoothstep(0.58, 1.0, fv) * (0.85 - 0.35 * au)

            _, p_s, n_s = _snap_jaw_point(bvh, th, z, y_pull=y_pull, offset=0.0)

            env_v = math.sin(math.pi * (0.04 + 0.92 * fv)) ** 0.72
            env_u = (1.0 - au * au) ** 0.55
            chin_full = (0.0068 * sc * env_u + 0.0024 * sc * gauss(au, 0.0, 0.38)) * env_v
            grooves = 0.00065 * math.sin(u * 14.0) * env_v * env_u

            if r == 0 or r == nv - 1 or k == 0 or k == nu - 1:
                off = 0.0012
            else:
                off = max(0.0013, 0.0013 + chin_full + grooves)

            grow_dir = Vector((math.sin(th) * 0.55, -math.cos(th) * 0.85, -0.35 * smoothstep(0.25, 0.78, fv))).normalized()
            out_d = (n_s * 0.60 + grow_dir * 0.40).normalized()
            p = p_s + out_d * off
            p.z -= 0.0080 * sc * gauss(au, 0.0, 0.46) * gauss(fv, 0.66, 0.22)

            v = bm.verts.new(p)
            region_tags[v] = -1.0
            row.append(v)
            outer_verts.add(v)
        grid.append(row)

    for r in range(nv - 1):
        v0 = 0.08 + 0.84 * (r / float(nv - 1))
        v1 = 0.08 + 0.84 * ((r + 1) / float(nv - 1))
        for k in range(nu - 1):
            u0 = (k / float(nu - 1)) * 1.6
            u1 = ((k + 1) / float(nu - 1)) * 1.6
            f = safe_face(bm, (grid[r][k], grid[r][k + 1], grid[r + 1][k + 1], grid[r + 1][k]))
            if f:
                for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uv

    perim = (
        [grid[0][k] for k in range(nu)]
        + [grid[r][nu - 1] for r in range(1, nv)]
        + [grid[nv - 1][k] for k in range(nu - 2, -1, -1)]
        + [grid[r][0] for r in range(nv - 2, 0, -1)]
    )
    in_perim = []
    for v in perim:
        loc, nor, _, _ = bvh.find_nearest(v.co)
        p_in = (loc + nor.normalized() * 0.00015) if loc is not None else v.co
        vi = bm.verts.new(p_in)
        region_tags[vi] = -1.0
        in_perim.append(vi)
        inner_verts.add(vi)

    np_len = len(perim)
    for i in range(np_len):
        inext = (i + 1) % np_len
        f = safe_face(bm, (perim[i], in_perim[i], in_perim[inext], perim[inext]))
        if f:
            for lp in f.loops:
                lp[uv_layer].uv = (0.5, 0.92)

    taubin_smooth_bm(
        bm, iterations=3, lam=0.26, mu=-0.27,
        mask_fn=lambda v: 0.0 if v in inner_verts else (0.65 if v in outer_verts else 0.0),
        pin_boundary=True,
    )
    _enforce_bvh_clear(bm, bvh, outer_verts, min_clear=0.0012)
    return _finalize_fh_mesh(bm, name, region_tags)


# =====================================================================
# MASTER BUILDER FOR ALL 5 TOGGLEABLE FACIAL HAIR VARIANTS
# =====================================================================
def build_all_facial_hair(body_obj):
    """Build all 5 toggleable facial hair meshes in a clean `Facial_Hair` collection (hidden by default)."""
    col = bpy.data.collections.get("Facial_Hair")
    if col is None:
        col = bpy.data.collections.new("Facial_Hair")
        bpy.context.scene.collection.children.link(col)

    builders = [
        ("FacialHair_01_Stubble",    build_stubble),
        ("FacialHair_02_ShortBeard", build_short_beard),
        ("FacialHair_03_LongBeard",  build_long_beard),
        ("FacialHair_04_Mustache",   build_mustache),
        ("FacialHair_05_Goatee",     build_goatee),
    ]
    by_name = {}
    meshes = []
    for name, fn in builders:
        obj = fn(body_obj, name=name)
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
        # Hidden by default so base character remains clean-shaven until toggled on!
        obj.hide_viewport = True
        obj.hide_render = True
        by_name[name] = obj
        meshes.append(obj)

    return dict(collection=col, meshes=meshes, by_name=by_name)
