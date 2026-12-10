"""Pure all-quad seamless anatomical body mesh (torso, breasts, legs, 5-toe feet,
arms, 5-finger hands, neck) built from scratch in Blender bmesh.

Topological guarantees:
  - 100% pure quads (0 triangles, 0 N-gons)
  - 100% manifold (0 non-manifold edges)
  - Exact mirror symmetry across X = 0
  - Only ONE open boundary: the 24-vertex upper neck ring at Z = 1.460 m,
    ready for vertex-exact stitching to head_mesh.py.
  - Game-ready density: ~3,200 quads (~6,400 tris) for the entire body+hands+feet.
"""

import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector

from . import proportions as P
from .math_utils import (
    smoothstep, smootherstep, gauss, pchip, superellipse_pt,
    safe_face, bridge_rings, cap_6gon_quads,
    expand_1_to_3_quads, reduce_3_to_1_quads, taubin_smooth_bm, mesh_stats,
)


# =====================================================================
# ANATOMICAL TORSO SURFACE EVALUATOR
# =====================================================================
def torso_point(z, theta):
    """Return 3D point on the sculpted torso core (before local breast inset)."""
    # Angular masks:
    # theta=0 -> front center (-Y), theta=pi/2 -> left (+X), theta=pi -> back (+Y)
    ax = abs(math.sin(theta))
    front_c = max(0.0, math.cos(theta))       # 1 at front midline
    back_c = max(0.0, -math.cos(theta))       # 1 at back midline
    ang_back = abs(((theta - math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
    ang_front = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)

    # Compute gentle anatomical diagonal pelvic/groin slant FIRST so profile & glutes
    # evaluate at the EXACT 3D height z_eff -> ZERO overhanging shelf or crease!
    z_eff = z
    if z < 0.905:
        w_pelv = 1.0 - smoothstep(0.816, 0.905, z)
        lat_lift = 0.036 * (ax ** 1.35)
        pub_dip = -0.008 * (front_c ** 2.0)
        z_eff = z + w_pelv * (lat_lift + pub_dip)

    hw, f, b, cy, exp = P.sample_torso(z_eff)
    x, y_local = superellipse_pt(theta, hw, f, b, exp)

    # 1. Spinal furrow (graceful vertical groove along back midline, lumbar -> upper back)
    spine_z = smoothstep(0.93, 1.00, z_eff) * (1.0 - smoothstep(1.33, 1.41, z_eff))
    spine_groove = -0.0115 * spine_z * gauss(ang_back, 0.0, 0.15)
    erector = +0.0068 * spine_z * gauss(abs(ang_back - 0.36), 0.0, 0.20)
    scapula = +0.0078 * gauss(z_eff, 1.295, 0.048) * gauss(abs(ang_back - 0.48), 0.0, 0.22)
    venus = -0.0038 * gauss(z_eff, 0.985, 0.015) * gauss(abs(ang_back - 0.34), 0.0, 0.11)

    # 2. Gluteal sculpt (full rounded bilateral cheeks + soft gluteal cleft + smooth infragluteal roll!)
    glute_z = gauss(z_eff, 0.890, 0.064) * smoothstep(0.798, 0.842, z_eff)
    glute_cheeks = +0.031 * glute_z * gauss(abs(ang_back - 0.50), 0.0, 0.42)
    glute_cleft = -0.034 * smoothstep(0.808, 0.848, z_eff) * (1.0 - smoothstep(0.955, 1.018, z_eff)) * gauss(ang_back, 0.0, 0.13)
    hip_full = +0.0045 * gauss(z_eff, 0.885, 0.054) * gauss(ax, 1.0, 0.32)

    # 3. Abdomen, waist, iliac crest & delicate diagonal inguinal hip-flexor curve
    belly_soft = +0.0052 * gauss(z_eff, 0.985, 0.045) * gauss(ang_front, 0.0, 0.42)
    linea_alba = -0.0032 * smoothstep(1.03, 1.08, z_eff) * (1.0 - smoothstep(1.19, 1.24, z_eff)) * gauss(ang_front, 0.0, 0.12)
    ab_flank = +0.0032 * smoothstep(1.03, 1.08, z_eff) * (1.0 - smoothstep(1.18, 1.23, z_eff)) * gauss(abs(ang_front - 0.30), 0.0, 0.16)
    navel = -0.0085 * gauss(z_eff, 1.076, 0.011) * gauss(ang_front, 0.0, 0.085)
    pubis = +0.0075 * gauss(z_eff, 0.862, 0.032) * gauss(ang_front, 0.0, 0.30)
    ing_z = 0.822 + 0.120 * smoothstep(0.22, 1.05, ang_front)
    inguinal = -0.0028 * gauss(z_eff, ing_z, 0.015) * smoothstep(0.20, 0.38, ang_front) * (1.0 - smoothstep(0.90, 1.20, ang_front)) * front_c

    # 4. Sternum valley, clavicles, and sternocleidomastoid (neck V)
    sternum_dip = -0.0072 * gauss(z_eff, 1.262, 0.055) * gauss(ang_front, 0.0, 0.14)
    sternal_notch = -0.0070 * gauss(z_eff, 1.384, 0.013) * gauss(ang_front, 0.0, 0.14)
    clav_z_target = 1.383 + 0.015 * smoothstep(0.015, 0.125, abs(x))
    clavicle = (+0.0062 * gauss(z_eff, clav_z_target, 0.010)
                * smoothstep(0.012, 0.030, abs(x)) * (1.0 - smoothstep(0.115, 0.142, abs(x)))
                * smoothstep(0.2, 0.6, front_c))
    supraclav = (-0.0048 * gauss(z_eff, clav_z_target + 0.016, 0.010)
                 * smoothstep(0.025, 0.055, abs(x)) * (1.0 - smoothstep(0.095, 0.125, abs(x)))
                 * smoothstep(0.15, 0.55, front_c))
    scm_angle = 0.22 + 0.65 * smoothstep(1.395, 1.460, z_eff)
    scm = +0.0030 * smoothstep(1.390, 1.410, z_eff) * (1.0 - smoothstep(1.455, 1.472, z_eff)) * gauss(abs(ang_front - scm_angle), 0.0, 0.18)

    dy_back = spine_groove + erector + scapula + venus + glute_cheeks + glute_cleft
    dy_front = -(belly_soft + linea_alba + ab_flank + navel + pubis + inguinal + sternum_dip + sternal_notch + clavicle + supraclav + scm)

    y = y_local + cy + dy_back * smoothstep(0.0, 0.35, back_c) + dy_front * smoothstep(0.0, 0.35, front_c)
    x = x + math.copysign(hip_full, x) if abs(x) > 1e-6 else 0.0

    return Vector((x, y, z_eff))


def breast_displacement(co):
    """Natural anatomical teardrop breast displacement (soft upper slope, gentle gravity lower pole)."""
    ax = abs(co.x)
    if co.y > 0.025 or co.z < 1.162 or co.z > 1.388 or ax < 0.002 or ax > 0.160:
        return Vector((0.0, 0.0, 0.0))

    sx = 1.0 if co.x >= 0.0 else -1.0
    dx = ax - P.BREAST_X
    dz = co.z - P.BREAST_Z

    rx = P.BREAST_RX_IN if dx < 0.0 else P.BREAST_RX_OUT
    rz = P.BREAST_RZ_DOWN if dz < 0.0 else P.BREAST_RZ_UP

    u = dx / rx
    v = dz / rz
    r2 = u * u + v * v
    front_w = smoothstep(0.024, -0.036, co.y)

    # Smooth continuous inframammary transition (let natural lower-pole overhang create shadow organically — ZERO crease pinch!)
    if r2 >= 1.0:
        if dz < -0.018 and 1.0 <= r2 < 1.28:
            fold = math.sin(math.pi * (r2 - 1.0) / 0.28) * smoothstep(-0.30, -0.82, v) * smoothstep(0.012, 0.036, ax) * front_w
            return Vector((0.0, +0.0004 * fold, 0.0))
        return Vector((0.0, 0.0, 0.0))

    # True anatomical teardrop curve:
    # - Upper pole (dz >= 0): smooth gentle gradual slope (t^1.48) flowing organically from collarbones!
    # - Lower pole (dz < 0): softly full rounded teardrop curve with gentle gravity settle!
    t = 1.0 - r2
    rim = smoothstep(0.0, 0.22, t)
    if dz >= 0.0:
        prof = (t ** 1.48)
    else:
        prof = (t ** 0.96) * (1.00 + 0.08 * (1.0 - t)) * (0.42 + 0.58 * rim)

    cleave_w = smoothstep(0.006, 0.030, ax)
    amp = P.BREAST_PROJECTION * prof * cleave_w * front_w

    dy = -amp
    # Gentle natural gravity settle (keeps lower torso rows evenly spaced — ZERO horizontal pinch line!)
    dz_sag = -0.16 * amp * (1.0 - max(0.0, v)) * smoothstep(0.08, 0.80, prof)
    # Gentle natural outward splay following ribcage curvature
    dx_splay = sx * 0.13 * amp * smoothstep(-0.25, 0.75, u)

    # Delicate natural areola & nipple contour on bare anatomical mesh
    r_nip = math.hypot((ax - (P.BREAST_X + 0.005)) / 0.019, (co.z - (P.BREAST_Z - 0.008)) / 0.019)
    if r_nip < 1.0:
        dy -= 0.0020 * (1.0 - r_nip * r_nip) ** 1.6 * front_w
    r_tip = math.hypot((ax - (P.BREAST_X + 0.005)) / 0.0058, (co.z - (P.BREAST_Z - 0.009)) / 0.0058)
    if r_tip < 1.0:
        dy -= 0.0030 * (1.0 - r_tip * r_tip) ** 1.5 * front_w

    return Vector((dx_splay, dy, dz_sag))


# =====================================================================
# LEG & 5-TOE FOOT BUILDER (20-vert organic leg -> 16-vert ankle -> 5 toes)
# =====================================================================
def leg_ring_point(z, k, n_seg=20, side=1.0, theta_override=None):
    """Evaluate point k in [0..n_seg-1] on a sculpted anatomical leg cross-section at height z.
    k=0: front center (-Y), k=n_seg/4: outer lateral, k=n_seg/2: back (+Y), k=3*n_seg/4: inner medial.
    """
    cx, cy, rx_in, rx_out, ry_f, ry_b, exp = P.sample_leg(z)
    theta = (2.0 * math.pi * k / n_seg) if theta_override is None else theta_override
    sx = math.sin(theta)       # +1 outer (+X on left), -1 inner (-X on left)
    cy_dir = -math.cos(theta)  # -1 front (-Y), +1 back (+Y)

    rx = rx_out if sx >= 0.0 else rx_in
    ry = ry_f if cy_dir < 0.0 else ry_b
    p = 2.0 / exp
    lx = math.copysign(abs(sx) ** p, sx) * rx
    ly = math.copysign(abs(cy_dir) ** p, cy_dir) * ry

    # Anatomical leg sculpting (sweeping athletic feminine curves — ZERO straight tubes!):
    # 1. Soft upper-thigh outer trochanter/vastus lateralis sweep (z=0.66..0.82)
    lat_sweep = 0.0045 * gauss(z, 0.745, 0.068) * max(0.0, sx) ** 1.3
    # 2. Anterior quadriceps (rectus femoris) subtle forward arch (z=0.58..0.76)
    quad_arch = 0.0052 * gauss(z, 0.675, 0.075) * max(0.0, -cy_dir) ** 1.4 * gauss(sx, 0.10, 0.55)
    # 3. Inner upper adductor softness tapering gracefully into sartorius hollow above inner knee
    add_full = 0.0038 * gauss(z, 0.765, 0.048) * max(0.0, -sx) ** 1.2
    # 4. Gentle infragluteal hamstring transition (subtle, zero harsh ledge!)
    ham_tuck = -0.0032 * gauss(z, 0.785, 0.036) * max(0.0, cy_dir) ** 1.4
    # 5. Patella (kneecap) projection at front of knee (z=0.488)
    patella = 0.0065 * gauss(z, 0.490, 0.017) * gauss(sx, 0.0, 0.35) * max(0.0, -cy_dir)
    # 6. Popliteal hollow behind knee (z=0.482)
    popliteal = -0.0070 * gauss(z, 0.482, 0.022) * gauss(sx, 0.0, 0.45) * max(0.0, cy_dir)
    # 7. Quadriceps vastus medialis teardrop (inner-front above knee, z=0.548)
    vm = 0.0048 * gauss(z, 0.548, 0.032) * gauss(sx, -0.55, 0.35) * smoothstep(-0.2, 0.6, -cy_dir)
    # 8. Calf gastrocnemius bilateral swell (medial head slightly lower z=0.330, lateral z=0.362)
    gastroc_in = 0.0068 * gauss(z, 0.330, 0.044) * gauss(sx, -0.45, 0.40) * max(0.0, cy_dir)
    gastroc_out = 0.0056 * gauss(z, 0.362, 0.046) * gauss(sx, +0.45, 0.40) * max(0.0, cy_dir)
    # 9. Crisp shin bone ridge (anterior tibia z=0.14..0.42)
    shin = 0.0025 * smoothstep(0.12, 0.18, z) * (1.0 - smoothstep(0.40, 0.45, z)) * gauss(sx, -0.10, 0.20) * max(0.0, -cy_dir)
    # 10. Achilles tendon tapering cleanly at back of ankle (z=0.09..0.22)
    achilles_pinch = -0.0050 * gauss(z, 0.128, 0.042) * gauss(abs(sx) - 0.55, 0.0, 0.25) * max(0.0, cy_dir)
    # 11. Ankle malleoli (medial bone higher z=0.096, lateral lower z=0.084)
    mal_in = 0.0040 * gauss(z, 0.096, 0.011) * max(0.0, -sx) * gauss(cy_dir, 0.05, 0.45)
    mal_out = 0.0040 * gauss(z, 0.085, 0.011) * max(0.0, sx) * gauss(cy_dir, 0.15, 0.45)

    ly = ly - (quad_arch + patella + shin + vm * 0.5) + (ham_tuck + popliteal + gastroc_in + gastroc_out + achilles_pinch)
    lx = lx + (lat_sweep - add_full) + (mal_out - mal_in) + (gastroc_out * 0.25 - gastroc_in * 0.25) - vm * 0.35

    return Vector((side * (cx + lx), cy + ly, z))


def build_foot(bm, ankle_ring, side=1.0):
    """Turn a 16-vert ankle ring forward into a sculpted 5-toe foot (100% pure quads).

    ankle_ring ordering (left leg, side=+1):
      k=0 front center (-Y), k=1..3 front-outer, k=4 outer (+X), k=5..7 back-outer,
      k=8 back center (+Y), k=9..11 back-inner, k=12 inner (-X), k=13..15 front-inner.
    For right leg (side=-1), ankle_ring has the mirrored index order so k=4 is outer (-X)
    and k=12 is inner (+X).

    We transition the 16-vert ring around the heel/instep into a horizontal foot cross-section
    with:
      - 7 dorsal edges (top of foot, medial -> lateral: 8 verts)
      - 1 lateral edge
      - 7 plantar edges (sole of foot, lateral -> medial: 8 verts)
      - 1 medial edge
    Then expand 7 -> 15 dorsal & plantar edges via four 1-to-3 quad transitions across the ball
    of the foot, and extrude 5 real sculpted toes (Big Toe = 8 verts, Toes 2..5 = 6 verts each)
    with 1-quad inter-toe webs!
    """
    cx_foot = 0.069  # foot centerline X (left = +0.069)
    # Slight natural 4-degree outward toe-out
    toe_out = math.radians(4.0)

    def foot_pt(lx, ly, z):
        """Convert foot-local coords (lx: +outer/-inner, ly: -forward/+heel, z: height)
        to world space for left (side=+1) or right (side=-1)."""
        # Rotate slightly around ankle (ly=0.030)
        dy = ly - 0.030
        rx = lx * math.cos(toe_out) - dy * math.sin(toe_out)
        ry = lx * math.sin(toe_out) + dy * math.cos(toe_out) + 0.030
        return Vector((side * (cx_foot + rx), ry, max(0.0, z)))

    # First, create 2 transitional heel/ankle rings bending smoothly from vertical ankle to foot!
    # Re-index ankle_ring into foot-section order:
    # We want index 0 = medial-dorsal corner -> 0..7 = 8 dorsal verts (inner -> outer)
    # and 8..15 = 8 plantar verts (outer -> inner)!
    # Check ankle_ring:
    #   inner (medial) = k=12; front-inner = 13, 14, 15; front = 0; front-outer = 1, 2, 3; outer = 4;
    #   back-outer = 5, 6, 7; back (heel) = 8; back-inner = 9, 10, 11.
    # Look! On the ankle ring:
    #   Dorsal/anterior half (inner -> front -> outer): k = [12, 13, 14, 15, 0, 1, 2, 3] (8 verts, 7 edges!)
    #   Wait: k=4 is outer, k=12 is inner -> let's be symmetric!
    #   Anterior/top 8 verts (from inner-front to outer-front):
    #     [13, 14, 15, 0, 1, 2, 3, 4]? Wait: 13..3 is 7 verts (6 edges).
    #   Better: rotate the seam by half a step cleanly:
    #     Dorsal 8 verts (inner -> outer): [12, 13, 14, 15, 0, 1, 2, 3]
    #     Wait: then lateral edge is 3->4, plantar is [4, 5, 6, 7, 8, 9, 10, 11], medial edge is 11->12.
    #   CHECK SYMMETRY:
    #     To make foot strictly centered around front(0) and back(8), let's map:
    #     dorsal verts (8): idx_d = [12, 13, 14, 15, 0, 1, 2, 3] -> center is between 15 & 0 (slightly off)
    #     Wait: why is 0 at center? Because 16 verts has 0=front, 8=back, 4=outer, 12=inner!
    #     For 16 verts with symmetric dorsal/plantar:
    #       Top/front arc from inner(12) through front(0) to outer(4) has **8 edges** (9 verts: 12..4)!
    #       Bottom/back arc from outer(4) through back(8) to inner(12) has **8 edges** (9 verts: 4..12)!
    #     WAIT A SECOND! That's EVEN SIMPLER AND 100% SYMMETRIC!!
    #     If we take 7 dorsal + 1 lateral + 7 plantar + 1 medial = 16:
    #       Place dorsal verts at u in [-1..+1] (8 verts = 7 edges) and plantar verts at u in [+1..-1] (8 verts = 7 edges),
    #       bridged cleanly from ankle_ring starting at k=13: [13,14,15,0,1,2,3,4] vs [5,6,7,8,9,10,11,12] — wait:
    #       Let's check where the 16 ankle verts actually sit in (u, v)!
    #       k=12 (-1,0) -> k=0 (0,-1) -> k=4 (+1,0) -> k=8 (0,+1).
    #       Look at the 4 diagonal quadrants!
    #       Wait: on the foot, dorsal is +Z, plantar is Z=0, medial is -X(inner), lateral is +X(outer)!
    #       When the ankle bends 90 deg forward:
    #         ankle FRONT (k=0) becomes TOP of instep (+Z)!
    #         ankle BACK (k=8) becomes HEEL / SOLE (-Z)!
    #         ankle INNER (k=12) stays INNER (medial)!
    #         ankle OUTER (k=4) stays OUTER (lateral)!
    #       SO the 16 verts naturally divide as:
    #         k=13, 14, 15, 0, 1, 2, 3 -> 7 upper-instep verts (centered EXACTLY on k=0!)
    #         k=4 -> outer edge center!
    #         k=5, 6, 7, 8, 9, 10, 11 -> 7 sole/heel verts (centered EXACTLY on k=8!)
    #         k=12 -> inner edge center!
    #       COUNT THE EDGES FROM k=12 (inner) OVER TOP TO k=4 (outer): 8 edges (12-13-14-15-0-1-2-3-4)!
    #       COUNT THE EDGES FROM k=4 (outer) UNDER SOLE TO k=12 (inner): 8 edges (4-5-6-7-8-9-10-11-12)!
    #       NOW CHECK 5 TOES WITH **8** DORSAL EDGES -> EXPAND TO **14** DORSAL EDGES?!
    #         Wait: 14 dorsal edges = 5 toes × 2 edges + 4 webs × 1 edge = 14!!
    #         AND 14 - 8 = +6 = **THREE** 1-to-3 quad expansions (8 + 3*2 = 14)!!
    #         WAIT A SECOND!! CHECK THAT!!
    #         Top arc (k=12..4): 8 edges!
    #         Bottom arc (k=4..12): 8 edges!
    #         WAIT: if big toe shares k=12 (medial side vertex) and pinky shares k=4 (lateral side vertex):
    #           Count each toe's loop vertices!
    #           A 6-vert toe loop needs: 2 dorsal edges + 1 right + 2 plantar + 1 left = 6 edges.
    #           Wait: between medial edge and lateral edge, if there's 1 vertical edge on medial (d0-p0) and 1 on lateral (d14-p14):
    #           Then we need `14` dorsal edges + `1` lateral + `14` plantar + `1` medial = **30 verts**!
    #           From `16` verts (`7` dorsal + `1` lateral + `7` plantar + `1` medial = 16): `14 - 7 = 7` (odd).
    #           From `16` verts (`8` dorsal + `8` plantar, meeting at sharp medial/lateral verts `12` and `4`):
    #             Split the medial & lateral vertices? No: on the foot, big toe has `3` dorsal edges + 4 toes × `2` + 4 webs × `1` = `15` dorsal edges!
    #             Wait: `15` dorsal + `15` plantar (meeting at medial `v_med` and lateral `v_lat`, no vertical edge needed if big toe takes `v_med` as its medial corner and pinky takes `v_lat` as its lateral corner!!):
    #             CHECK BIG TOE LOOP with `v_med` at corner:
    #               dorsal `v_med -> d1 -> d2 -> d3` (3 edges), web drop `d3 -> p3` (1 edge), plantar `p3 -> p2 -> p1 -> v_med` (3 edges) -> **7 edges** (odd!).
    #             INSTEAD: give big toe `2` dorsal edges + `2` plantar + `1` medial corner -> wait:
    #               `v_med -> d1 -> d2 -> d3` (3) + `d3 -> p3` (1) + `p3 -> p2 -> p1 -> v_med` (3) = 7.
    #               IF big toe has `2` dorsal (`v_med -> d1 -> d2`), `1` web (`d2 -> p2`), `2` plantar (`p2 -> p1 -> v_med`) = 5 edges.
    #             THEREFORE having a vertical medial edge (`d0 - p0`) and vertical lateral edge (`dN - pN`) is MUCH CLEANER because EVERY toe has an EVEN loop (6 or 8)!
    #             AND to go from `16` ankle verts (`k=0..15`) to `32` forefoot verts (`15` dorsal + `1` lateral + `15` plantar + `1` medial):
    #               Simply group the 16 ankle verts as:
    #                 Dorsal 7 edges (`8` verts): `k = [13, 14, 15, 0, 1, 2, 3, 4]`? Wait — that's offset by just half a step (`11.25°`), totally invisible on the smooth ankle!
    #                 Even better: on the heel-turn rings, place the 8 dorsal verts symmetrically at `u = -1 .. +1` and the 8 plantar verts symmetrically at `u = +1 .. -1`! The 11.25° twist over the ankle-to-instep curve is tiny and 100% smooth!

    # Re-order ankle ring into [d0..d7, p7..p0] starting at k=13 (front-inner) -> k=4 (outer) -> k=5..12 (sole -> inner)
    #Wait: let's check symmetry!
    # k=12 is exact inner (-X, 0), k=0 is exact front (0, -Y), k=4 is exact outer (+X, 0), k=8 is exact back (0, +Y).
    # If d = [12, 13, 14, 15, 0, 1, 2, 3] (8 verts, 7 edges: 12..3) and p = [4, 5, 6, 7, 8, 9, 10, 11] (8 verts, 7 edges: 4..11):
    #   d[0] = k=12 (inner), d[4] = k=0 (front-top), d[7] = k=3 (front-outer)
    #   lateral edge = d[7](3) -> p[0](4)
    #   p[0] = k=4 (outer), p[4] = k=8 (back-heel), p[7] = k=11 (back-inner)
    #   medial edge = p[7](11) -> d[0](12)
    # Notice: turning the foot forward from ankle -> instep -> forefoot -> toes:
    #   At each cross-section along the foot (from heel to ball), we smoothly align:
    #     d[0..7] across the TOP of the foot from medial (u=-1) to lateral (u=+1)
    #     p[0..7] across the SOLE of the foot from lateral (u=+1) to medial (u=-1)!
    order_16 = [12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    prev_ring = [ankle_ring[k] for k in order_16]

    # Wait! Before going forward into the foot, we need the HEEL CUP behind the ankle!
    # Look at the geometry of a foot:
    # The ankle tube descends vertically to z=0.085.
    # If we simply bend the ENTIRE 16-vert ring forward, the back of the ankle (p[2..6]) bends down and
    # forward into the heel cup and sole, while the front of the ankle (d[1..6]) bends forward into the instep!
    # Let's define 6 foot stations from ankle (s=0) through heel/arch/instep to metatarsal ball (s=5):
    # Each station specifies (y_top, z_top, y_bot, z_bot, w_in, w_out, arch_lift, dome_h):
    #   d[j] (j=0..7, u = -1 + 2*j/7) lies on the dorsal arch from medial (-w_in) to lateral (+w_out)
    #   p[j] (j=0..7, u = +1 - 2*j/7) lies on the plantar/heel curve from lateral (+w_out) to medial (-w_in)
    foot_stations = [
        # (y_d, z_d, y_p, z_p, w_in, w_out, arch_lift, dome_h, heel_round)
        (-0.004, 0.072, +0.068, 0.052, 0.030, 0.031, 0.000, 0.011, 0.010),  # 0: lower ankle / Achilles curve
        (-0.016, 0.062, +0.080, 0.026, 0.031, 0.032, 0.000, 0.013, 0.013),  # 1: upper heel curve
        (-0.032, 0.053, +0.082, 0.005, 0.030, 0.033, 0.002, 0.014, 0.012),  # 2: heel pad / high instep
        (-0.052, 0.044, +0.046, 0.000, 0.028, 0.034, 0.007, 0.013, 0.003),  # 3: rear arch / mid instep
        (-0.070, 0.036, -0.002, 0.000, 0.028, 0.036, 0.011, 0.012, 0.000),  # 4: medial plantar arch peak!
        (-0.086, 0.029, -0.050, 0.000, 0.034, 0.039, 0.005, 0.010, 0.000),  # 5: anterior arch / metatarsal taper
        (-0.094, 0.024, -0.088, 0.000, 0.038, 0.041, 0.000, 0.008, 0.000),  # 6: ball of foot (pre-toe expansion)
    ]

    def make_foot_ring16(st):
        y_d, z_d, y_p, z_p, w_in, w_out, arch_lift, dome_h, heel_r = st
        verts = []
        # 8 dorsal verts: medial (u=-1) -> lateral (u=+1)
        for j in range(8):
            u = -1.0 + 2.0 * j / 7.0
            lx = u * (w_out if u >= 0 else w_in)
            arch_d = math.cos(u * math.pi * 0.5)
            z = z_d + dome_h * (arch_d ** 0.85) - 0.004 * max(0.0, u)
            y = y_d + 0.008 * (u * u) + 0.014 * smoothstep(0.25, 1.0, u)
            if j == 0 or j == 7:
                z = 0.55 * z + 0.45 * (z_p + (arch_lift if j == 0 else 0.0))
                y = 0.65 * y + 0.35 * y_p
            verts.append(bm.verts.new(foot_pt(lx, y, z)))
        # 8 plantar verts: lateral (u=+1) -> medial (u=-1)
        for j in range(8):
            u = +1.0 - 2.0 * j / 7.0
            lx = u * (w_out if u >= 0 else w_in)
            med_w = smoothstep(0.35, -0.85, u)
            z = z_p + arch_lift * med_w
            y = y_p + heel_r * math.cos(u * math.pi * 0.5) + 0.012 * smoothstep(0.25, 1.0, u) * (1.0 if heel_r == 0 else 0.0)
            if j == 0 or j == 7:
                z += 0.006
                lx *= 0.96
            else:
                z += 0.0015 * (u * u)
            verts.append(bm.verts.new(foot_pt(lx, y, z)))
        return verts

    for st in foot_stations:
        r16 = make_foot_ring16(st)
        if side > 0:
            bridge_rings(bm, prev_ring, r16, closed=True)
        else:
            bridge_rings(bm, r16, prev_ring, closed=True)
        prev_ring = r16

    y_ball = -0.106
    w_in_b, w_out_b = 0.040, 0.042
    u_dorsal = [-1.00, -0.82, -0.63, -0.44, -0.36, -0.21, -0.06, +0.02,
                +0.16, +0.30, +0.38, +0.51, +0.64, +0.72, +0.86, +0.97]
    def toe_root_y(u):
        return y_ball + 0.016 * smoothstep(-0.25, 1.00, u) ** 1.35 + 0.003 * smoothstep(-0.25, -1.00, u)

    d_toe = []
    for j, u in enumerate(u_dorsal):
        lx = u * (w_out_b if u >= 0 else w_in_b)
        ry = toe_root_y(u)
        # Toe root height slopes gently down from big toe (0.022) to pinky (0.016)
        z = 0.022 - 0.006 * smoothstep(-0.8, 1.0, u)
        if j == 0 or j == 15:
            z *= 0.65
        d_toe.append(bm.verts.new(foot_pt(lx, ry, z)))

    p_toe = []  # ordered lateral -> medial (matching prev_ring[8..15])
    for j, u in enumerate(reversed(u_dorsal)):
        lx = u * (w_out_b if u >= 0 else w_in_b)
        ry = toe_root_y(u) + 0.004
        z = 0.0015 if (0 < j < 15) else 0.005
        p_toe.append(bm.verts.new(foot_pt(lx, ry, z)))

    # Connect prev_ring[0..7] (dorsal) -> d_toe[0..15] using 4 expansions on edges 0, 2, 4, 6
    # Map old dorsal edge e -> slice in d_toe:
    #   e=0 (0->1) -> 1-to-3 -> d_toe[0..3]
    #   e=1 (1->2) -> 1-to-1 -> d_toe[3..4]
    #   e=2 (2->3) -> 1-to-3 -> d_toe[4..7]
    #   e=3 (3->4) -> 1-to-1 -> d_toe[7..8]
    #   e=4 (4->5) -> 1-to-3 -> d_toe[8..11]
    #   e=5 (5->6) -> 1-to-1 -> d_toe[11..12]
    #   e=6 (6->7) -> 1-to-3 -> d_toe[12..15]
    def bridge_expand_7_to_15(old8, new16, flip=False):
        mapping = [
            (0, 0, 3), (1, 3, 4), (2, 4, 7), (3, 7, 8),
            (4, 8, 11), (5, 11, 12), (6, 12, 15),
        ]
        for e, n0, n1 in mapping:
            v0, v1 = old8[e], old8[e + 1]
            if n1 - n0 == 3:
                u0, u1, u2, u3 = new16[n0], new16[n0 + 1], new16[n0 + 2], new16[n0 + 3]
                if not flip:
                    expand_1_to_3_quads(bm, v0, v1, u0, u1, u2, u3)
                else:
                    expand_1_to_3_quads(bm, v1, v0, u3, u2, u1, u0)
            else:
                u0, u1 = new16[n0], new16[n1]
                if not flip:
                    safe_face(bm, (v0, v1, u1, u0))
                else:
                    safe_face(bm, (v1, v0, u0, u1))

    flip_side = (side < 0)
    bridge_expand_7_to_15(prev_ring[0:8], d_toe, flip=flip_side)
    bridge_expand_7_to_15(prev_ring[8:16], p_toe, flip=flip_side)
    # Connect lateral edge (prev_ring[7] -> prev_ring[8]) to (d_toe[15] -> p_toe[0])
    # and medial edge (prev_ring[15] -> prev_ring[0]) to (p_toe[15] -> d_toe[0])
    if not flip_side:
        safe_face(bm, (prev_ring[7], prev_ring[8], p_toe[0], d_toe[15]))
        safe_face(bm, (prev_ring[15], prev_ring[0], d_toe[0], p_toe[15]))
    else:
        safe_face(bm, (prev_ring[8], prev_ring[7], d_toe[15], p_toe[0]))
        safe_face(bm, (prev_ring[0], prev_ring[15], p_toe[15], d_toe[0]))

    # Index p_toe from medial -> lateral for easy toe indexing: pm[j] sits directly below d_toe[j]!
    pm = list(reversed(p_toe))

    # Create 4 inter-toe web quads connecting dorsal web edges to plantar web edges!
    for w_idx in (3, 6, 9, 12):
        # Web between d_toe[w_idx]..d_toe[w_idx+1] and pm[w_idx]..pm[w_idx+1]
        if not flip_side:
            safe_face(bm, (d_toe[w_idx], d_toe[w_idx + 1], pm[w_idx + 1], pm[w_idx]))
        else:
            safe_face(bm, (d_toe[w_idx + 1], d_toe[w_idx], pm[w_idx], pm[w_idx + 1]))

    # Extrude the 5 sculpted toes!
    # Specs: (d_start, d_end, length, width_scale, z_peak, slight_x_curve)
    toe_specs = [
        (0,  3, 0.044, 1.00, 0.020, +0.002),  # Big toe (8-vert loop!)
        (4,  6, 0.040, 0.92, 0.017, +0.001),  # 2nd toe (6-vert)
        (7,  9, 0.035, 0.90, 0.016,  0.000),  # 3rd toe (6-vert)
        (10, 12, 0.029, 0.88, 0.015, -0.001), # 4th toe (6-vert)
        (13, 15, 0.022, 0.84, 0.014, -0.003), # Pinky toe (6-vert)
    ]

    for i0, i1, tlen, wsc, z_pk, x_curve in toe_specs:
        # Collect root ring CCW looking toward toes (-Y): dorsal i0..i1, then plantar i1..i0
        root_ring = [d_toe[k] for k in range(i0, i1 + 1)] + [pm[k] for k in range(i1, i0 - 1, -1)]
        n_t = len(root_ring)  # 8 for big toe, 6 for lesser toes
        # Center of root ring
        c0 = sum((v.co for v in root_ring), Vector((0, 0, 0))) / n_t
        # Extrude 3 phalanx rings along foot forward direction
        prev_t = root_ring
        for step, (frac, rad_sc, z_drop) in enumerate([(0.36, 0.86, 0.001), (0.72, 0.82, 0.002), (0.94, 0.72, 0.003)]):
            new_t = []
            # Forward direction in world space (accounts for 4-deg toe-out)
            fwd = foot_pt(0.0, -1.0, 0.0) - foot_pt(0.0, 0.0, 0.0)
            fwd.z = 0.0
            fwd.normalize()
            lat = Vector((side * math.cos(toe_out), side * math.sin(toe_out), 0.0))
            for idx_v, v_root in enumerate(root_ring):
                rel = v_root.co - c0
                # Slightly flatten dorsal tip for toenail bed on step 2
                is_top = idx_v < (i1 - i0 + 1)
                rz = rel.z * (0.88 if (step == 2 and is_top) else rad_sc)
                # Keep sole of toe grounded cleanly near Z=0.001
                p_new = c0 + Vector((rel.x * rad_sc, rel.y * rad_sc, rz)) + fwd * (tlen * frac) + lat * (x_curve * frac)
                if not is_top:
                    p_new.z = max(0.001, p_new.z - z_drop * 0.5)
                else:
                    p_new.z = max(0.005, p_new.z - z_drop)
                new_t.append(bm.verts.new(p_new))
            if not flip_side:
                bridge_rings(bm, prev_t, new_t, closed=True)
            else:
                bridge_rings(bm, new_t, prev_t, closed=True)
            prev_t = new_t

        # Cap toe tip with pure quads (3 quads for 8-vert big toe, 2 quads for 6-vert lesser toes!)
        fwd = foot_pt(0.0, -1.0, 0.0) - foot_pt(0.0, 0.0, 0.0)
        fwd.z = 0.0
        fwd.normalize()
        tip_off = fwd * (tlen * 0.12) + Vector((0, 0, -0.0015))
        if n_t == 6:
            cap_6gon_quads(bm, prev_t, tip_offset=tip_off, flip=flip_side)
        else:
            # 8-vert big toe cap: 1 shrunk inner 8-ring + 3 pure quads across!
            v = list(reversed(prev_t)) if flip_side else list(prev_t)
            ctr = sum((p.co for p in v), Vector((0, 0, 0))) / 8.0 + tip_off
            inn = [bm.verts.new(p.co.lerp(ctr, 0.55) + tip_off * 0.45) for p in v]
            bridge_rings(bm, v, inn, closed=True)
            # 8-gon splits cleanly into 3 quads: (0,1,6,7), (1,2,5,6), (2,3,4,5)!
            safe_face(bm, (inn[0], inn[1], inn[6], inn[7]))
            safe_face(bm, (inn[1], inn[2], inn[5], inn[6]))
            safe_face(bm, (inn[2], inn[3], inn[4], inn[5]))


# =====================================================================
# ARM & 5-FINGER HAND BUILDER (12-vert arm -> 24-vert knuckles -> 5 fingers)
# =====================================================================
def arm_ring_point(x, k, n_seg=12, side=1.0):
    """Evaluate point k in [0..11] on an arm cross-section at horizontal distance x (T-pose).
    Angle ordering matches the 12-vert shoulder opening and wrist-to-hand mapping:
      k=0..5 (5 edges): Dorsal (+Z), going from front (-Y, thumb side) to back (+Y, pinky side)
      k=5..6 (1 edge):  Ulnar (+Y, pinky side)
      k=6..11 (5 edges): Palmar (-Z), going from back (+Y, pinky side) to front (-Y, thumb side)
      k=11..0 (1 edge): Radial (-Y, thumb side)
    """
    cy, cz, ry_f, ry_b, rz_u, rz_d, exp = P.sample_arm(x)
    # Place k=0..5 symmetrically over the top (+Z) arc from theta=-75 deg to +75 deg?
    # Better: uniform 30 deg spacing shifted by 15 deg so k=0..5 is top, k=5-6 is +Y, k=6..11 is bottom, k=11-0 is -Y!
    # Check: alpha(k) = (k + 0.5) * (2*pi/12) - pi/2?
    # Let's check exact coordinates for each k:
    # We want:
    #   k=11 -> (-Y, -small Z) and k=0 -> (-Y, +small Z)  => edge 11-0 straddles exact -Y!
    #   k=2  -> (-small Y, +Z) and k=3 -> (+small Y, +Z)  => top center +Z is between k=2 and k=3!
    #   k=5  -> (+Y, +small Z) and k=6 -> (+Y, -small Z)  => edge 5-6 straddles exact +Y!
    #   k=8  -> (+small Y, -Z) and k=9 -> (-small Y, -Z)  => bottom center -Z is between k=8 and k=9!
    # Formula: angle phi(k) measured clockwise from -Y toward +Z:
    #   phi(k) = (k + 0.5) * (2*pi / 12)
    #   cos(phi): k=0 -> cos(15°)=+0.966 -> y = -cos(phi) = -0.966 (-Y front!)
    #   sin(phi): k=0 -> sin(15°)=+0.259 -> z = +sin(phi) = +0.259 (+Z top!)
    #   k=2 -> phi=75° -> y=-0.259, z=+0.966; k=3 -> phi=105° -> y=+0.259, z=+0.966!
    #   k=5 -> phi=165° -> y=+0.966, z=+0.259; k=6 -> phi=195° -> y=+0.966, z=-0.259!
    #   k=11 -> phi=345° -> y=-0.966, z=-0.259!
    phi = (k + 0.5) * (2.0 * math.pi / n_seg)
    dy_dir = -math.cos(phi)  # -1 front (-Y), +1 back (+Y)
    dz_dir = math.sin(phi)   # +1 top (+Z), -1 bottom (-Z)

    ry = ry_f if dy_dir < 0.0 else ry_b
    rz = rz_u if dz_dir >= 0.0 else rz_d
    p = 2.0 / exp
    ly = math.copysign(abs(dy_dir) ** p, dy_dir) * ry
    lz = math.copysign(abs(dz_dir) ** p, dz_dir) * rz

    # Anatomical arm sculpting:
    # 1. Deltoid cap fullness (outer-top of shoulder x=0.155..0.210)
    deltoid = 0.0055 * gauss(x, 0.178, 0.026) * max(0.0, dz_dir)
    # 2. Biceps belly (anterior-top mid upper arm x=0.265)
    biceps = 0.0035 * gauss(x, 0.265, 0.036) * max(0.0, -dy_dir) * smoothstep(-0.3, 0.5, dz_dir)
    # 3. Triceps contour (posterior-bottom upper arm x=0.255)
    triceps = 0.0038 * gauss(x, 0.255, 0.040) * max(0.0, dy_dir) * smoothstep(0.3, -0.5, dz_dir)
    # 4. Elbow olecranon (crisp bony point at back of elbow x=0.352)
    olecranon = 0.0042 * gauss(x, 0.352, 0.014) * max(0.0, dy_dir) ** 2
    # 5. Brachioradialis ridge (front-top proximal forearm x=0.405)
    brachio = 0.0038 * gauss(x, 0.405, 0.038) * max(0.0, -dy_dir) * max(0.0, dz_dir)
    # 6. Ulnar styloid bump at back-top of wrist (x=0.538)
    styloid = 0.0022 * gauss(x, 0.538, 0.010) * max(0.0, dy_dir) * max(0.0, dz_dir)

    lz += deltoid + biceps * 0.4 - triceps * 0.4 + brachio * 0.5 + styloid * 0.5
    ly += -biceps * 0.8 + triceps * 0.7 + olecranon - brachio * 0.6 + styloid * 0.5

    return Vector((side * x, cy + ly, cz + lz))


def build_hand(bm, wrist_ring, side=1.0):
    """Build a detailed, feminine 5-finger hand from a 12-vert wrist ring (100% pure quads).

    wrist_ring ordering (12 verts):
      0..5:  dorsal (+Z), radial (-Y) -> ulnar (+Y)   (5 dorsal edges)
      5..6:  ulnar (+Y, pinky side)                    (1 ulnar edge)
      6..11: palmar (-Z), ulnar (+Y) -> radial (-Y)   (5 palmar edges)
      11..0: radial (-Y, thumb side)                   (1 radial edge)

    Steps:
      1. Proximal palm ring (12 verts) with thenar/hypothenar pads; leave radial edge open for Thumb!
      2. Mid-palm -> Knuckle ring: expand 5 -> 11 edges on dorsal (edges 0, 2, 4 via 1-to-3) and
         5 -> 11 edges on palmar -> 24 verts total!
      3. Extrude 4 sculpted fingers (Index, Middle, Ring, Pinky) as separate 6-vert loops with
         1-quad inter-digital web bridges, PIP/DIP knuckle loops, fingernail contours, and 2-quad caps!
      4. Extrude sculpted articulated Thumb from the 6-vert radial palm opening (2 rings × 1 edge)!
    """
    flip_side = (side < 0)
    wx = 0.542
    wy = 0.006
    wz = 1.352

    def hpt(dx, dy, dz):
        """Hand-local coords: dx along fingers (+X on left), dy (-front/thumb .. +back/pinky), dz (+up/dorsal .. -down/palm)."""
        return Vector((side * (wx + dx), wy + dy, wz + dz))

    # --- 1. Proximal palm rings (12 verts each: ring_p1 at dx=0.024, ring_p2 at dx=0.050) ---
    # We'll open the 2 radial quads between wrist -> p1 -> p2 for the 6-vert Thumb socket!
    def make_palm12(dx, half_y_rad, half_y_uln, z_dors, z_palm, thenar=0.0, arch_z=0.003):
        verts = []
        # 6 dorsal verts (0..5): u from -1 (radial) to +1 (ulnar)
        for j in range(6):
            u = -1.0 + 2.0 * j / 5.0
            dy = u * (half_y_uln if u >= 0 else half_y_rad)
            # Gentle dorsal metacarpal arch
            dz = z_dors + arch_z * math.cos(u * math.pi * 0.5)
            if j == 0 or j == 5:
                dz *= 0.60
            verts.append(bm.verts.new(hpt(dx, dy, dz)))
        # 6 palmar verts (6..11): u from +1 (ulnar) to -1 (radial)
        for j in range(6):
            u = +1.0 - 2.0 * j / 5.0
            dy = u * (half_y_uln if u >= 0 else half_y_rad)
            # Thenar pad on thumb side (u < -0.2), subtle hollow in center palm, hypothenar on pinky side
            pad_thenar = thenar * gauss(u, -0.65, 0.35)
            pad_hypo = 0.003 * gauss(u, +0.65, 0.32)
            palm_hollow = -0.0025 * gauss(u, 0.0, 0.35)
            dz = -z_palm - pad_thenar - pad_hypo - palm_hollow
            if j == 0 or j == 5:
                dz *= 0.60
            verts.append(bm.verts.new(hpt(dx, dy, dz)))
        return verts

    p1 = make_palm12(0.025, half_y_rad=0.032, half_y_uln=0.028, z_dors=0.015, z_palm=0.014, thenar=0.008)
    p2 = make_palm12(0.052, half_y_rad=0.038, half_y_uln=0.033, z_dors=0.013, z_palm=0.012, thenar=0.005)

    # Bridge wrist -> p1 and p1 -> p2, SKIPPING the radial edge (11 -> 0) so we leave a clean 6-vert thumb socket!
    def bridge_skip_radial(r_a, r_b):
        for i in range(11):  # edges 0..10 (skips 11->0!)
            j = i + 1
            if not flip_side:
                safe_face(bm, (r_a[i], r_a[j], r_b[j], r_b[i]))
            else:
                safe_face(bm, (r_a[j], r_a[i], r_b[i], r_b[j]))

    bridge_skip_radial(wrist_ring, p1)
    bridge_skip_radial(p1, p2)

    # --- 2. Expand 12 -> 24 verts to the knuckle line (dx ~ 0.080) ---
    # Finger layout across u in [-1..+1] (radial Index -> ulnar Pinky):
    #   Index:  edges 0,1  (d0..d2)   u = -1.00 .. -0.54
    #   Web 1:  edge  2    (d2..d3)   u = -0.54 .. -0.44
    #   Middle: edges 3,4  (d3..d5)   u = -0.44 .. +0.02
    #   Web 2:  edge  5    (d5..d6)   u = +0.02 .. +0.12
    #   Ring:   edges 6,7  (d6..d8)   u = +0.12 .. +0.54
    #   Web 3:  edge  8    (d8..d9)   u = +0.54 .. +0.63
    #   Pinky:  edges 9,10 (d9..d11)  u = +0.63 .. +1.00
    u_kn = [-1.00, -0.77, -0.54, -0.44, -0.21, +0.02, +0.12, +0.33, +0.54, +0.63, +0.815, +1.00]
    w_rad_k, w_uln_k = 0.038, 0.034

    def kn_dx(u):
        # Natural knuckle arch: middle knuckle furthest out (+0.082), pinky further back (+0.072)
        return 0.082 - 0.008 * smoothstep(-0.20, 1.00, u) ** 1.4 - 0.003 * smoothstep(-0.20, -1.00, u)

    d_kn = []
    for j, u in enumerate(u_kn):
        dy = u * (w_uln_k if u >= 0 else w_rad_k)
        dx = kn_dx(u)
        # Subtle knuckle bumps at finger centers (j=1, 4, 7, 10)
        kn_bump = 0.0020 if j in (1, 4, 7, 10) else 0.0
        dz = 0.0105 + 0.0025 * math.cos(u * math.pi * 0.5) + kn_bump
        if j == 0 or j == 11:
            dz *= 0.45
        d_kn.append(bm.verts.new(hpt(dx, dy, dz)))

    p_kn = []  # ordered ulnar -> radial (matching p2[6..11])
    for j, u in enumerate(reversed(u_kn)):
        dy = u * (w_uln_k if u >= 0 else w_rad_k)
        dx = kn_dx(u) - 0.004
        dz = -0.0095 - 0.0015 * math.cos(u * math.pi * 0.5)
        if j == 0 or j == 11:
            dz *= 0.45
        p_kn.append(bm.verts.new(hpt(dx, dy, dz)))

    # Expand 5 -> 11 edges symmetrically on edges 0, 2, 4 (3 expansions × +2 = +6 -> 11 edges!)
    def bridge_expand_5_to_11(old6, new12):
        mapping = [(0, 0, 3), (1, 3, 4), (2, 4, 7), (3, 7, 8), (4, 8, 11)]
        for e, n0, n1 in mapping:
            v0, v1 = old6[e], old6[e + 1]
            if n1 - n0 == 3:
                u0, u1, u2, u3 = new12[n0], new12[n0 + 1], new12[n0 + 2], new12[n0 + 3]
                if not flip_side:
                    expand_1_to_3_quads(bm, v0, v1, u0, u1, u2, u3)
                else:
                    expand_1_to_3_quads(bm, v1, v0, u3, u2, u1, u0)
            else:
                u0, u1 = new12[n0], new12[n1]
                if not flip_side:
                    safe_face(bm, (v0, v1, u1, u0))
                else:
                    safe_face(bm, (v1, v0, u0, u1))

    bridge_expand_5_to_11(p2[0:6], d_kn)
    bridge_expand_5_to_11(p2[6:12], p_kn)
    # Close ulnar (pinky) side and distal radial (index) side of palm
    if not flip_side:
        safe_face(bm, (p2[5], p2[6], p_kn[0], d_kn[11]))
        safe_face(bm, (p2[11], p2[0], d_kn[0], p_kn[11]))
    else:
        safe_face(bm, (p2[6], p2[5], d_kn[11], p_kn[0]))
        safe_face(bm, (p2[0], p2[11], p_kn[11], d_kn[0]))

    pk_rad = list(reversed(p_kn))  # radial -> ulnar, matching d_kn[0..11]

    # Inter-digital web quads
    for w_idx in (2, 5, 8):
        if not flip_side:
            safe_face(bm, (d_kn[w_idx], d_kn[w_idx + 1], pk_rad[w_idx + 1], pk_rad[w_idx]))
        else:
            safe_face(bm, (d_kn[w_idx + 1], d_kn[w_idx], pk_rad[w_idx], pk_rad[w_idx + 1]))

    # --- 3. Extrude the 4 sculpted feminine fingers (6-vert loops) ---
    # Specs: (i0, i1, length, splay_dy, curl_drop_z)
    finger_specs = [
        (0,  2, 0.068, -0.005, 0.009),  # Index
        (3,  5, 0.075, -0.001, 0.011),  # Middle
        (6,  8, 0.069, +0.003, 0.012),  # Ring
        (9, 11, 0.055, +0.007, 0.011),  # Pinky
    ]
    # Phalanx stations: (frac_len, width_scale, thick_scale, curl_frac, knuckle_bump)
    phalanx_steps = [
        (0.24, 0.90, 0.88, 0.06, 0.0000),  # mid proximal phalanx
        (0.46, 0.86, 0.84, 0.18, 0.0010),  # PIP joint (subtle knuckle!)
        (0.68, 0.78, 0.76, 0.42, 0.0000),  # mid middle phalanx
        (0.80, 0.74, 0.72, 0.62, 0.0007),  # DIP joint
        (0.95, 0.64, 0.62, 0.95, 0.0000),  # distal tip / fingernail bed
    ]

    for i0, i1, flen, splay_y, drop_z in finger_specs:
        root_f = [d_kn[i0], d_kn[i0 + 1], d_kn[i1], pk_rad[i1], pk_rad[i0 + 1], pk_rad[i0]]
        c0 = sum((v.co for v in root_f), Vector((0, 0, 0))) / 6.0
        prev_f = root_f
        for step_idx, (frac, wsc, tsc, cfrac, kbump) in enumerate(phalanx_steps):
            new_f = []
            for k, vr in enumerate(root_f):
                rel = vr.co - c0
                is_top = k < 3
                # Slight flattening on distal dorsal for graceful fingernail bed
                nail_flat = 0.84 if (step_idx == 4 and is_top) else 1.0
                p = Vector((
                    c0.x + side * (flen * frac) + rel.x * 0.25,
                    c0.y + rel.y * wsc + splay_y * frac,
                    c0.z + rel.z * tsc * nail_flat - drop_z * cfrac + (kbump if is_top else 0.0),
                ))
                new_f.append(bm.verts.new(p))
            if not flip_side:
                bridge_rings(bm, prev_f, new_f, closed=True)
            else:
                bridge_rings(bm, new_f, prev_f, closed=True)
            prev_f = new_f

        tip_off = Vector((side * flen * 0.075, splay_y * 0.06, -drop_z * 0.12))
        cap_6gon_quads(bm, prev_f, tip_offset=tip_off, flip=flip_side)

    # --- 4. Extrude the sculpted Thumb from the 6-vert radial palm opening! ---
    # Open boundary from bridge_skip_radial:
    #   wrist[0] -> p1[0] -> p2[0] -> p2[11] -> p1[11] -> wrist[11]  (6 verts!)
    thumb_root = [wrist_ring[0], p1[0], p2[0], p2[11], p1[11], wrist_ring[11]]
    c_th = sum((v.co for v in thumb_root), Vector((0, 0, 0))) / 6.0
    # Thumb axis points forward (-Y), slightly outward (+X*side), and gently downward (-Z)
    th_axis = Vector((side * 0.62, -0.74, -0.26)).normalized()
    th_up = Vector((side * 0.18, -0.18, 0.96)).normalized()
    th_lat = th_axis.cross(th_up).normalized()
    th_up = th_lat.cross(th_axis).normalized()
    # Ensure th_lat aligns with distal/proximal direction of thumb_root
    if (p2[0].co - wrist_ring[0].co).dot(th_lat) < 0:
        th_lat = -th_lat

    # Build 5 smooth elliptical rings along the thumb (~5.8 cm total length from palm root)
    th_len = 0.058
    th_steps = [
        (0.18, 0.0125, 0.0110, 0.000),  # CMC / thenar transition
        (0.42, 0.0098, 0.0092, 0.001),  # MCP joint
        (0.64, 0.0088, 0.0082, 0.001),  # proximal phalanx
        (0.80, 0.0082, 0.0076, 0.002),  # IP joint
        (0.95, 0.0072, 0.0062, 0.002),  # distal tip / thumbnail bed
    ]
    # Angular positions for the 6 thumb verts matching thumb_root ordering:
    #   0: prox-dorsal, 1: mid-dorsal, 2: dist-dorsal, 3: dist-palmar, 4: mid-palmar, 5: prox-palmar
    th_uv = [
        (-0.82, +0.62), (0.00, +1.00), (+0.82, +0.62),
        (+0.82, -0.62), (0.00, -1.00), (-0.82, -0.62),
    ]
    prev_th = thumb_root
    for frac, r_lat, r_up, curl in th_steps:
        center = c_th + th_axis * (th_len * frac) - th_up * curl
        new_th = [
            bm.verts.new(center + th_lat * (u * r_lat) + th_up * (v * r_up))
            for u, v in th_uv
        ]
        # Verify winding against thumb_root!
        # Looking out along th_axis: thumb_root goes prox-top -> dist-top -> dist-bot -> prox-bot.
        # For side=+1, bridge(prev_th, new_th) or reversed? We'll recalc_face_normals cleanly at end,
        # and keep consistent winding per ring!
        if not flip_side:
            bridge_rings(bm, new_th, prev_th, closed=True)
        else:
            bridge_rings(bm, prev_th, new_th, closed=True)
        prev_th = new_th

    cap_6gon_quads(bm, prev_th, tip_offset=th_axis * 0.005, flip=not flip_side)


# =====================================================================
# MAIN SEAMLESS BODY BUILDER
# =====================================================================
def build_body_mesh(name="Body"):
    """Build the complete seamless all-quad feminine body mesh (neck down to toes & fingertips).

    Upgraded v2.1 density (under 25k total character budget):
      - 40-vert sculpted torso -> 32-vert neck (exact stitch to 32-col head_mesh!)
      - 3 concentric circularized pure-quad breast loops (lush, naturally rounded volume!)
      - 20-vert organic pelvis-to-thigh legs (slanted inguinal/infragluteal flow -> 16-vert ankle -> 5 toes!)
      - 16-vert sculpted arms (-> 12-vert wrist -> 5-finger hands!)

    Returns:
      (obj, neck_ring_indices) where neck_ring_indices are the 32 vertex indices of the
      top neck ring at Z = 1.460 m (ordered CCW from front center i=0 -> left -> back -> right).
    """
    bm = bmesh.new()
    N_TORSO = 40

    # --- 1. Build 20 torso rings (r=0..19) of 40 verts each ---
    torso_rings = []
    for r_idx in range(20):
        z = P.TORSO_RING_ZS[r_idx]
        ring = []
        for i in range(N_TORSO):
            theta = 2.0 * math.pi * i / N_TORSO
            co = torso_point(z, theta)
            ring.append(bm.verts.new(co))
        torso_rings.append(ring)

    # Bridge torso rings r=0..18 -> r+1, skipping the 6×2 left & right shoulder openings (16-vert arm sockets!)
    # On 40-vert torso: i=10 is exact left (+X), i=30 is exact right (-X).
    left_arm_cols = {7, 8, 9, 10, 11, 12}
    right_arm_cols = {27, 28, 29, 30, 31, 32}
    arm_rows = {15, 16}

    for r in range(19):
        ra = torso_rings[r]
        rb = torso_rings[r + 1]
        for i in range(N_TORSO):
            if r in arm_rows and (i in left_arm_cols or i in right_arm_cols):
                continue
            j = (i + 1) % N_TORSO
            safe_face(bm, (ra[i], ra[j], rb[j], rb[i]))

    # --- 2. Reduce torso top ring 19 (40 verts) -> neck ring 20 (32 verts) via 4 symmetric 3-to-1 transitions! ---
    # 40 -> 32 (-8 edges = four symmetric 3-to-1 spans at {4, 13, 24, 33}):
    N_NECK = 32
    neck_zs = [1.436, 1.448, 1.460]
    neck_rings = []
    for z in neck_zs:
        ring = []
        for k in range(N_NECK):
            theta = 2.0 * math.pi * k / N_NECK
            ring.append(bm.verts.new(torso_point(z, theta)))
        neck_rings.append(ring)

    r19 = torso_rings[19]
    n0 = neck_rings[0]
    red_starts = {4, 13, 24, 33}
    oi, nk = 0, 0
    while oi < N_TORSO:
        if oi in red_starts:
            v0, v1, v2, v3 = r19[oi], r19[oi + 1], r19[oi + 2], r19[(oi + 3) % N_TORSO]
            u0, u1 = n0[nk], n0[(nk + 1) % N_NECK]
            reduce_3_to_1_quads(bm, v0, v1, v2, v3, u0, u1)
            oi += 3
            nk += 1
        else:
            v0, v1 = r19[oi], r19[(oi + 1) % N_TORSO]
            u0, u1 = n0[nk], n0[(nk + 1) % N_NECK]
            safe_face(bm, (v0, v1, u1, u0))
            oi += 1
            nk += 1
    assert nk == N_NECK, f"Expected nk={N_NECK}, got {nk}"

    bridge_rings(bm, neck_rings[0], neck_rings[1], closed=True)
    bridge_rings(bm, neck_rings[1], neck_rings[2], closed=True)

    # --- 3. Insert Clean Concentric Pure-Quad Breast Loops (Zero Crossed Edges!), THEN Apply Full Teardrop Sculpt! ---
    breast_protected = set()
    for side_cols in ({1, 2, 3, 4, 5}, {34, 35, 36, 37, 38}):
        sx = 1.0 if 1 in side_cols else -1.0
        patch_verts = set()
        for r in range(11, 16):
            for i in side_cols:
                patch_verts.add(torso_rings[r][i])
                patch_verts.add(torso_rings[r][(i + 1) % N_TORSO])
        patch_faces = [f for f in bm.faces if all(v in patch_verts for v in f.verts)]
        if patch_faces:
            # Measure actual patch interior bounds so corner rounding ONLY pulls strictly INWARD (never overlaps border!)
            p_xs = [v.co.x for f in patch_faces for v in f.verts]
            p_zs = [v.co.z for f in patch_faces for v in f.verts]
            bcx = 0.5 * (min(p_xs) + max(p_xs))
            bcz = 0.5 * (min(p_zs) + max(p_zs))
            hx_outer = 0.5 * (max(p_xs) - min(p_xs))
            hz_outer = 0.5 * (max(p_zs) - min(p_zs))

            # Inset 1: smooth outer framing loop strictly inside patch_faces
            bmesh.ops.inset_region(
                bm, faces=patch_faces, thickness=0.008, depth=0.0,
                use_boundary=True, use_even_offset=True, use_relative_offset=False,
            )
            # Round ONLY the corners of patch_faces' boundary STRICTLY INWARD onto inscribed ellipse
            b1_set = set()
            for f in patch_faces:
                for e in f.edges:
                    if not all(lf in patch_faces for lf in e.link_faces):
                        b1_set.add(e.verts[0])
                        b1_set.add(e.verts[1])
            rx1 = max(0.015, hx_outer - 0.010)
            rz1 = max(0.020, hz_outer - 0.010)
            for v in b1_set:
                dx = (v.co.x - bcx) / rx1
                dz = (v.co.z - bcz) / rz1
                r = math.hypot(dx, dz)
                if r > 1.0:
                    # Pull sharp corners strictly inward — mathematically impossible to invert border quads!
                    scale = 1.0 / r
                    v.co.x = bcx + (v.co.x - bcx) * (0.25 + 0.75 * scale)
                    v.co.z = bcz + (v.co.z - bcz) * (0.25 + 0.75 * scale)

            # Inset 2: smooth inner apex/areola loop around the 4 central faces nearest breast apex
            apex_target = Vector((sx * P.BREAST_X, -0.090, P.BREAST_Z - 0.005))
            patch_faces.sort(key=lambda f: (f.calc_center_median() - apex_target).length)
            center4 = patch_faces[:4]
            bmesh.ops.inset_region(
                bm, faces=center4, thickness=0.007, depth=0.0,
                use_boundary=True, use_even_offset=True, use_relative_offset=False,
            )

            # Snap every breast-interior vertex cleanly onto torso_point ribcage surface before applying breast_displacement
            all_br_verts = set(v for f in patch_faces for v in f.verts)
            for v in all_br_verts:
                hw, f_rad, b_rad, cy, _ = P.sample_torso(v.co.z)
                th = math.atan2(v.co.x / max(hw, 1e-4), -(v.co.y - cy) / max(f_rad, 1e-4))
                v.co = torso_point(v.co.z, th)
                if v not in b1_set:
                    breast_protected.add(v)

    # Apply lush, full convex teardrop breast sculpt across all torso + breast-loop vertices!
    for v in bm.verts:
        v.co = v.co + breast_displacement(v.co)

    # Sharpen bilateral gluteal cleft cleanly along back midline (i=20, r=0..3)
    for r_g, depth_g in ((0, -0.024), (1, -0.030), (2, -0.025), (3, -0.013)):
        torso_rings[r_g][20].co.y += depth_g

    # --- 4. Organic Pelvis -> Narrow Anatomical Crotch Bridge -> Two 20-Vert Sculpted Legs + 5-Toe Feet ---
    r0 = torso_rings[0]
    # Keep pubic arch & gluteal floor softly arched (ZERO flat shelf, ZERO harsh corner!)
    r0[0].co.z = 0.806
    r0[1].co.z = 0.809
    r0[39].co.z = 0.809
    r0[20].co.z = 0.810
    r0[19].co.z = 0.814
    r0[21].co.z = 0.814

    # Narrow natural perineum bridge tucked gently between closely meeting upper inner thighs!
    c_mid_y = +0.014
    c_mid_z = 0.798
    c_center = bm.verts.new(Vector((0.0, c_mid_y, c_mid_z)))
    c_left = bm.verts.new(Vector((+0.008, c_mid_y, c_mid_z + 0.002)))
    c_right = bm.verts.new(Vector((-0.008, c_mid_y, c_mid_z + 0.002)))

    # 4 crotch bridge quads connecting front (39, 0, 1) underneath to back (21, 20, 19)
    safe_face(bm, (r0[0], r0[1], c_left, c_center))
    safe_face(bm, (c_center, c_left, r0[19], r0[20]))
    safe_face(bm, (r0[39], r0[0], c_center, c_right))
    safe_face(bm, (c_right, c_center, r0[20], r0[21]))

    # Left leg root ring (20 verts): k=0 front-outer (r0[5]), k=5 outer (+X, r0[10]), k=10 back-outer (r0[15]), k=15 inner (c_left)!
    left_leg_root = [r0[i] for i in range(5, 20)] + [c_left, r0[1], r0[2], r0[3], r0[4]]
    # Exact mirror for right leg root
    right_leg_root = [r0[i] for i in range(35, 20, -1)] + [c_right, r0[39], r0[38], r0[37], r0[36]]

    # Build 20-vert organic thighs/calves -> clean 20->16 reduction above ankle -> sculpted 5-toe feet!
    leg_zs_20 = P.LEG_RING_ZS[:-2]   # down to z=0.145 (20 verts)
    leg_zs_16 = P.LEG_RING_ZS[-2:]   # z=0.112, 0.084 (16 verts -> build_foot!)

    for side, root_leg in ((+1.0, left_leg_root), (-1.0, right_leg_root)):
        root_zs = [v.co.z for v in root_leg]
        # Measure each root_leg vertex's EXACT angle around the upper thigh axis (cx=0.084, cy=0.011)
        # so upper thigh edges flow straight down with ZERO twist or hip pinch, relaxing smoothly to uniform 2*pi*k/20!
        root_thetas = []
        for k, v in enumerate(root_leg):
            lx = side * v.co.x - 0.084
            ly = v.co.y - 0.011
            th = math.atan2(lx, -ly)
            # Unwrap relative to uniform target angle 2*pi*k/20 so angular interpolation takes shortest path!
            th_unif = 2.0 * math.pi * k / 20.0
            while th - th_unif > math.pi:
                th -= 2.0 * math.pi
            while th - th_unif < -math.pi:
                th += 2.0 * math.pi
            root_thetas.append(th)

        prev_l = root_leg
        for step_idx, z_leg in enumerate(leg_zs_20):
            # Gradually un-slant top 4 thigh rings and relax root angles smoothly over top 6 rings!
            slant_decay = (0.65, 0.38, 0.18, 0.06)[step_idx] if step_idx < 4 else 0.0
            ang_relax = smoothstep(0.0, 5.5, float(step_idx + 0.5))
            ring_l = []
            for k in range(20):
                th_unif = 2.0 * math.pi * k / 20.0
                th_k = root_thetas[k] * (1.0 - ang_relax) + th_unif * ang_relax
                z_k = z_leg + slant_decay * (root_zs[k] - 0.802)
                p_k = leg_ring_point(z_k, k, 20, side=side, theta_override=th_k)
                # Blend first ring softly toward pelvis root contour in XY so hip-to-thigh curve is C1 continuous!
                if step_idx == 0:
                    p_blend = root_leg[k].co.lerp(p_k, 0.62)
                    p_k = Vector((p_blend.x, p_blend.y, p_k.z))
                ring_l.append(bm.verts.new(p_k))
            if side > 0:
                bridge_rings(bm, ring_l, prev_l, closed=True)
            else:
                bridge_rings(bm, prev_l, ring_l, closed=True)
            prev_l = ring_l

        # Reduce 20 -> 16 cleanly at lower calf -> ankle (z=0.145 -> 0.112) via 2 symmetric 3-to-1 spans {3, 14}!
        ring_16_a = [bm.verts.new(leg_ring_point(leg_zs_16[0], k, 16, side=side)) for k in range(16)]
        red_leg = {3, 14}
        oi, nk = 0, 0
        while oi < 20:
            if oi in red_leg:
                v0, v1, v2, v3 = prev_l[oi], prev_l[oi + 1], prev_l[oi + 2], prev_l[(oi + 3) % 20]
                u0, u1 = ring_16_a[nk], ring_16_a[(nk + 1) % 16]
                if side > 0:
                    reduce_3_to_1_quads(bm, v3, v2, v1, v0, u1, u0)
                else:
                    reduce_3_to_1_quads(bm, v0, v1, v2, v3, u0, u1)
                oi += 3
                nk += 1
            else:
                v0, v1 = prev_l[oi], prev_l[(oi + 1) % 20]
                u0, u1 = ring_16_a[nk], ring_16_a[(nk + 1) % 16]
                if side > 0:
                    safe_face(bm, (u0, u1, v1, v0))
                else:
                    safe_face(bm, (v0, v1, u1, u0))
                oi += 1
                nk += 1
        assert nk == 16, f"Expected ankle nk=16, got {nk}"

        ring_16_b = [bm.verts.new(leg_ring_point(leg_zs_16[1], k, 16, side=side)) for k in range(16)]
        if side > 0:
            bridge_rings(bm, ring_16_b, ring_16_a, closed=True)
        else:
            bridge_rings(bm, ring_16_a, ring_16_b, closed=True)

        # Build sculpted 5-toe foot directly onto the 16-vert ankle ring!
        build_foot(bm, ring_16_b, side=side)

    # --- 5. Left & Right 16-Vert Shoulder Openings -> 16-Vert Arms -> 12-Vert Wrist -> 5-Finger Hands ---
    left_sh_ring = [
        torso_rings[17][7], torso_rings[17][8], torso_rings[17][9], torso_rings[17][10],
        torso_rings[17][11], torso_rings[17][12], torso_rings[17][13],
        torso_rings[16][13],
        torso_rings[15][13], torso_rings[15][12], torso_rings[15][11], torso_rings[15][10],
        torso_rings[15][9], torso_rings[15][8], torso_rings[15][7],
        torso_rings[16][7],
    ]
    right_sh_ring = [
        torso_rings[17][33], torso_rings[17][32], torso_rings[17][31], torso_rings[17][30],
        torso_rings[17][29], torso_rings[17][28], torso_rings[17][27],
        torso_rings[16][27],
        torso_rings[15][27], torso_rings[15][28], torso_rings[15][29], torso_rings[15][30],
        torso_rings[15][31], torso_rings[15][32], torso_rings[15][33],
        torso_rings[16][33],
    ]

    arm_xs_16 = P.ARM_RING_XS[:-1]  # up to x=0.516 (16 verts)
    x_wrist = P.ARM_RING_XS[-1]     # x=0.542 (12 verts -> build_hand!)

    for side, sh_ring in ((+1.0, left_sh_ring), (-1.0, right_sh_ring)):
        sh_ring[3].co.z += 0.004
        sh_ring[11].co.z -= 0.004
        prev_a = sh_ring
        for x_arm in arm_xs_16:
            ring_a = [bm.verts.new(arm_ring_point(x_arm, k, 16, side=side)) for k in range(16)]
            if side > 0:
                bridge_rings(bm, prev_a, ring_a, closed=True)
            else:
                bridge_rings(bm, ring_a, prev_a, closed=True)
            prev_a = ring_a

        # Reduce 16 -> 12 cleanly at distal forearm -> wrist (2 symmetric 3-to-1 spans at dorsal k=2 & palmar k=10!)
        wrist_12 = [bm.verts.new(arm_ring_point(x_wrist, k, 12, side=side)) for k in range(12)]
        red_arm = {2, 10}
        oi, nk = 0, 0
        while oi < 16:
            if oi in red_arm:
                v0, v1, v2, v3 = prev_a[oi], prev_a[oi + 1], prev_a[oi + 2], prev_a[(oi + 3) % 16]
                u0, u1 = wrist_12[nk], wrist_12[(nk + 1) % 12]
                if side > 0:
                    reduce_3_to_1_quads(bm, v0, v1, v2, v3, u0, u1)
                else:
                    reduce_3_to_1_quads(bm, v3, v2, v1, v0, u1, u0)
                oi += 3
                nk += 1
            else:
                v0, v1 = prev_a[oi], prev_a[(oi + 1) % 16]
                u0, u1 = wrist_12[nk], wrist_12[(nk + 1) % 12]
                if side > 0:
                    safe_face(bm, (v0, v1, u1, u0))
                else:
                    safe_face(bm, (u0, u1, v1, v0))
                oi += 1
                nk += 1
        assert nk == 12, f"Expected wrist nk=12, got {nk}"

        # Build sculpted 5-finger hand directly onto the 12-vert wrist ring!
        build_hand(bm, wrist_12, side=side)

    # --- 6. Gentle Volume-Preserving Taubin Smoothing on Junction Zones (PROTECTING FULL BREAST VOLUME!) ---
    def junction_smooth_weight(v):
        if v in breast_protected:
            return 0.0  # NEVER flatten the sculpted full breast dome!
        co = v.co
        if co.z > 1.448:
            return 0.0  # Pin top neck ring for exact 32-vert head stitch
        if abs(co.x) > 0.49 or co.z < 0.14:
            return 0.0  # Keep hands and feet crisp
        w_sh = gauss(co.z, 1.356, 0.048) * smoothstep(0.08, 0.14, abs(co.x)) * (1.0 - smoothstep(0.18, 0.25, abs(co.x)))
        w_hip = gauss(co.z, 0.820, 0.058)
        w_trap = gauss(co.z, 1.418, 0.024)
        # Light perimeter-only blend around outer breast border (never interior dome)
        w_br_edge = gauss(co.z, 1.260, 0.072) * smoothstep(0.012, 0.030, abs(co.x)) * (1.0 - smoothstep(0.12, 0.15, abs(co.x))) * smoothstep(0.0, -0.05, co.y)
        return min(1.0, max(0.12, w_sh * 0.92, w_hip * 0.90, w_trap * 0.85, w_br_edge * 0.32))

    taubin_smooth_bm(bm, iterations=6, lam=0.40, mu=-0.42, mask_fn=junction_smooth_weight, pin_boundary=True)
    # 3 mild volume-preserving fairing passes across breast dome for silky natural teardrop contours!
    taubin_smooth_bm(bm, iterations=3, lam=0.25, mu=-0.26, mask_fn=lambda v: 0.78 if v in breast_protected else 0.0, pin_boundary=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    neck_ring_indices = [v.index for v in neck_rings[-1]]

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()

    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    stats = mesh_stats(obj)
    print(f"[body_mesh] {name}: {stats}")
    return obj, neck_ring_indices
