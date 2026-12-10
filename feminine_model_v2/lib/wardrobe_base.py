"""Toggleable base athletic/underwear layer (Base_Bralette & Base_Briefs).

Built directly against the Body mesh surface via BVHTree projection with generous
garment standoff (+4.5..5.8 mm), face-midpoint poke-through prevention, clean
rolled hems/bands, and clean UVs so both items sit in a toggleable Wardrobe_Base
collection with ZERO clipping and low game-ready poly count (~1,250 tris total).
"""

import math
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import proportions as P
from .math_utils import smoothstep, gauss, safe_face, bridge_rings, mesh_stats


def _body_bvh(body_obj, max_z=None):
    """Build BVHTree of Body mesh (optionally filtering faces below max_z, e.g. excluding head/ears)."""
    me = body_obj.data
    me.calc_loop_triangles()
    verts = [v.co.copy() for v in me.vertices]
    if max_z is None:
        tris = [tuple(t.vertices) for t in me.loop_triangles]
    else:
        tris = [
            tuple(t.vertices) for t in me.loop_triangles
            if max(verts[i].z for i in t.vertices) < max_z
        ]
    return BVHTree.FromPolygons(verts, tris, all_triangles=True)


def _snap_to_body(bvh, origin, direction, offset=0.0048, max_dist=0.35):
    """Cast ray from outside inward onto body surface and offset cleanly along outward normal."""
    dir_n = direction.normalized()
    start_out = origin + dir_n * max_dist
    loc, nor, idx, dist = bvh.ray_cast(start_out, -dir_n, max_dist * 1.4)
    if loc is not None:
        if nor.dot(dir_n) < 0.0:
            nor = -nor
        return loc + nor.normalized() * offset
    loc, nor, idx, dist = bvh.find_nearest(origin + dir_n * 0.10)
    if loc is not None:
        return loc + nor.normalized() * offset
    return origin + dir_n * 0.10


def _ensure_zero_poke(bm, bvh, min_vert_clear=0.0040, min_face_clear=0.0022, passes=3):
    """Iterative vertex + face-midpoint clearance pass guaranteeing zero skin poke-through!"""
    for _ in range(passes):
        # 1. Vertex clearance
        for v in bm.verts:
            loc, nor, _, _ = bvh.find_nearest(v.co)
            if loc is not None:
                signed = (v.co - loc).dot(nor)
                if signed < min_vert_clear:
                    v.co = loc + nor.normalized() * min_vert_clear
        # 2. Face midpoint clearance (prevents curved breast/glute convex surface from poking through chord!)
        push_map = {}
        for f in bm.faces:
            c = f.calc_center_median()
            loc, nor, _, _ = bvh.find_nearest(c)
            if loc is not None:
                signed = (c - loc).dot(nor)
                if signed < min_face_clear:
                    delta = nor.normalized() * (min_face_clear - signed + 0.0012)
                    for v in f.verts:
                        if v not in push_map or delta.length > push_map[v].length:
                            push_map[v] = delta
        for v, d in push_map.items():
            v.co += d


def build_bralette(body_obj, name="Base_Bralette"):
    """Build a sleek fitted scoop-neck athletic bralette with ribbed band & shoulder straps (~750 tris)."""
    # Exclude head/neck above z=1.425 so shoulder strap rays can NEVER hit the head or ears!
    bvh = _body_bvh(body_obj, max_z=1.425)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    n_seg = 36
    n_rows = 9

    def top_edge_z(theta):
        ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
        front_scoop = 1.270 + 0.048 * smoothstep(0.0, 0.56, ang_f)
        axilla_dip = -0.028 * gauss(ang_f, math.pi * 0.5, 0.34)
        back_scoop = -0.030 * smoothstep(1.65, math.pi, ang_f)
        return front_scoop + axilla_dip + back_scoop

    rings = []
    fracs = [0.0, 0.14, 0.24, 0.38, 0.54, 0.70, 0.84, 0.94, 1.0]
    for r in range(n_rows):
        f_v = fracs[r]
        off = 0.0055 if r <= 2 else 0.0048
        ring = []
        for k in range(n_seg):
            theta = 2.0 * math.pi * k / n_seg
            z = 1.182 + (top_edge_z(theta) - 1.182) * f_v
            dir_v = Vector((math.sin(theta), -math.cos(theta), 0.0))
            p = _snap_to_body(bvh, Vector((0.0, 0.014, z)), dir_v, offset=off)
            # Natural smooth cleavage fabric bridge
            ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
            if ang_f < 0.36 and r >= 3:
                w_bridge = gauss(ang_f, 0.0, 0.20) * smoothstep(0.18, 0.65, f_v)
                p.y -= 0.010 * w_bridge
            ring.append(bm.verts.new(p))
        rings.append(ring)

    for r in range(n_rows - 1):
        va, vb = r / float(n_rows - 1), (r + 1) / float(n_rows - 1)
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            f = safe_face(bm, (rings[r][k], rings[r][kn], rings[r + 1][kn], rings[r + 1][k]))
            if f:
                u0, u1 = k / float(n_seg), (k + 1) / float(n_seg)
                for lp, uv in zip(f.loops, ((u0, va), (u1, va), (u1, vb), (u0, vb))):
                    lp[uv_layer].uv = uv

    # Tailored rolled inner lip along bottom & top hems
    for edge_ring, is_top in ((rings[0], False), (rings[-1], True)):
        in_ring = []
        for k, v in enumerate(edge_ring):
            theta = 2.0 * math.pi * k / n_seg
            in_dir = Vector((-math.sin(theta), math.cos(theta), 0.0))
            p_in = v.co + in_dir * 0.0032 + Vector((0.0, 0.0, -0.0018 if is_top else +0.0018))
            in_ring.append(bm.verts.new(p_in))
        if is_top:
            bridge_rings(bm, edge_ring, in_ring, closed=True)
        else:
            bridge_rings(bm, in_ring, edge_ring, closed=True)

    # Sleek Shoulder Straps arching tightly over the shoulder top (strictly capped below Z=1.415!)
    for side in (+1.0, -1.0):
        n_st = 11
        strap_w = 0.011
        strap_rows = []
        for i in range(n_st):
            t = i / float(n_st - 1)
            x_c = side * (0.068 + 0.018 * math.sin(math.pi * t) - 0.004 * t)
            ang = math.radians(-8.0 + 196.0 * t)  # front -> top of shoulder -> upper back
            origin = Vector((x_c, 0.014, 1.325))
            ray_d = Vector((0.0, -math.cos(ang), math.sin(ang))).normalized()
            p_mid = _snap_to_body(bvh, origin, ray_d, offset=0.0046, max_dist=0.14)
            p_l = _snap_to_body(bvh, Vector((x_c - strap_w, 0.014, 1.325)), ray_d, offset=0.0038, max_dist=0.14)
            p_r = _snap_to_body(bvh, Vector((x_c + strap_w, 0.014, 1.325)), ray_d, offset=0.0038, max_dist=0.14)
            if i == 0:
                z_cap = 1.310
                p_mid.z = min(p_mid.z, z_cap); p_l.z = p_r.z = p_mid.z
            elif i == n_st - 1:
                z_cap = 1.292
                p_mid.z = min(p_mid.z, z_cap); p_l.z = p_r.z = p_mid.z
            p_in = p_mid - ray_d * 0.0022
            strap_rows.append((bm.verts.new(p_l), bm.verts.new(p_mid), bm.verts.new(p_r), bm.verts.new(p_in)))

        for i in range(n_st - 1):
            ra, rb = strap_rows[i], strap_rows[i + 1]
            va, vb = i / float(n_st - 1), (i + 1) / float(n_st - 1)
            for k in range(4):
                kn = (k + 1) % 4
                f = safe_face(bm, (ra[k], ra[kn], rb[kn], rb[k]))
                if f:
                    for lp, uv in zip(f.loops, ((k / 4.0, va), ((k + 1) / 4.0, va), ((k + 1) / 4.0, vb), (k / 4.0, vb))):
                        lp[uv_layer].uv = uv

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _ensure_zero_poke(bm, bvh, min_vert_clear=0.0040, min_face_clear=0.0026, passes=3)

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    print(f"[wardrobe_base] {name}: {mesh_stats(obj)}")
    return obj


def build_briefs(body_obj, name="Base_Briefs"):
    """Build sleek fitted athletic high-cut briefs with waistband & gusset (~540 tris, zero clipping)."""
    bvh = _body_bvh(body_obj, max_z=1.12)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    n_seg = 36
    n_rows = 8

    def top_z(theta):
        ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
        return 0.992 - 0.010 * gauss(ang_f, 0.0, 0.55) + 0.006 * gauss(ang_f, math.pi * 0.5, 0.45)

    def bot_z(theta):
        ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
        hip_cut = 0.104 * (math.sin(ang_f) ** 1.45)
        back_cov = 0.010 * smoothstep(1.8, math.pi, ang_f)
        return 0.818 + hip_cut + back_cov * (1.0 - smoothstep(2.6, math.pi, ang_f))

    rings = []
    fracs = [0.0, 0.16, 0.34, 0.52, 0.70, 0.84, 0.93, 1.0]
    for r in range(n_rows):
        f_v = fracs[r]
        off = 0.0056 if r >= 6 else 0.0048
        ring = []
        for k in range(n_seg):
            theta = 2.0 * math.pi * k / n_seg
            z = bot_z(theta) + (top_z(theta) - bot_z(theta)) * f_v
            dir_v = Vector((math.sin(theta), -math.cos(theta), 0.0))
            p = _snap_to_body(bvh, Vector((0.0, 0.012, z)), dir_v, offset=off)
            # Softly bridge across deepest gluteal cleft
            ang_b = abs(((theta - math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
            if ang_b < 0.35 and r <= 5:
                p.y += 0.012 * gauss(ang_b, 0.0, 0.18) * (1.0 - 0.4 * f_v)
            ring.append(bm.verts.new(p))
        rings.append(ring)

    for r in range(n_rows - 1):
        va, vb = r / float(n_rows - 1), (r + 1) / float(n_rows - 1)
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            f = safe_face(bm, (rings[r][k], rings[r][kn], rings[r + 1][kn], rings[r + 1][k]))
            if f:
                u0, u1 = k / float(n_seg), (k + 1) / float(n_seg)
                for lp, uv in zip(f.loops, ((u0, va), (u1, va), (u1, vb), (u0, vb))):
                    lp[uv_layer].uv = uv

    # Close crotch gusset cleanly underneath
    r0 = rings[0]
    front_5 = [r0[34], r0[35], r0[0], r0[1], r0[2]]
    back_5 = [r0[20], r0[19], r0[18], r0[17], r0[16]]
    gus_rows = []
    for step in (0.33, 0.67):
        g_row = []
        for idx in range(5):
            p_lerp = front_5[idx].co.lerp(back_5[idx].co, step)
            p_lerp.x *= 0.62
            p_lerp.z = min(p_lerp.z, 0.802)
            loc, nor, _, _ = bvh.find_nearest(p_lerp)
            if loc is not None:
                p_lerp = loc + Vector((0.0, 0.0, -0.0062))
                p_lerp.x = front_5[idx].co.lerp(back_5[idx].co, step).x * 0.68
            g_row.append(bm.verts.new(p_lerp))
        gus_rows.append(g_row)

    all_gus = [front_5, gus_rows[0], gus_rows[1], back_5]
    for g in range(3):
        for i in range(4):
            f = safe_face(bm, (all_gus[g][i], all_gus[g][i + 1], all_gus[g + 1][i + 1], all_gus[g + 1][i]))
            if f:
                for lp, uv in zip(f.loops, ((i / 4.0, g / 3.0), ((i + 1) / 4.0, g / 3.0),
                                            ((i + 1) / 4.0, (g + 1) / 3.0), (i / 4.0, (g + 1) / 3.0))):
                    lp[uv_layer].uv = uv

    # Tucked top waistband lip
    top_r = rings[-1]
    in_top = []
    for k, v in enumerate(top_r):
        theta = 2.0 * math.pi * k / n_seg
        in_dir = Vector((-math.sin(theta), math.cos(theta), 0.0))
        in_top.append(bm.verts.new(v.co + in_dir * 0.0032 + Vector((0.0, 0.0, -0.0020))))
    bridge_rings(bm, top_r, in_top, closed=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _ensure_zero_poke(bm, bvh, min_vert_clear=0.0056, min_face_clear=0.0038, passes=4)

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    print(f"[wardrobe_base] {name}: {mesh_stats(obj)}")
    return obj


def build_base_wardrobe(body_obj):
    """Build toggleable base athletic bralette + briefs in a Wardrobe_Base collection."""
    col = bpy.data.collections.get("Wardrobe_Base")
    if col is None:
        col = bpy.data.collections.new("Wardrobe_Base")
        bpy.context.scene.collection.children.link(col)

    bralette = build_bralette(body_obj)
    briefs = build_briefs(body_obj)

    for o in (bralette, briefs):
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)

    return dict(collection=col, bralette=bralette, briefs=briefs)
