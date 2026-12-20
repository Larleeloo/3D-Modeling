"""Procedural 1024x1024 PBR fabric texture generator & Blender material wiring for the 5 unified v2 pants.

Each pair of pants uses a single unified 1024x1024 PBR texture set (Albedo, Tangent Normal, Roughness)
following a shared clean UV atlas layout (1 draw call per pants mesh in game engines!):
  - u:[0.00..0.48], v:[0.00..0.58] : Left Leg outer shell (u=0.00/0.48 inseam, 0.12 front, 0.24 outer seam, 0.36 back)
  - u:[0.52..1.00], v:[0.00..0.58] : Right Leg outer shell (u=0.52/1.00 inseam, 0.64 front, 0.76 outer seam, 0.88 back)
  - u:[0.00..1.00], v:[0.60..0.79] : Pelvis / Hip Trunk & Waistband (v: 0.60 crotch -> 0.74 waistband seam -> 0.79 top)
  - u:[0.00..0.48], v:[0.81..0.99] : Cuffs / Ribbed Trim / Belt Loops / Turned Cuff Underside
  - u:[0.50..0.64], v:[0.81..0.99] : Rear Pockets (with arcuate/welt topstitching & top fold AO)
  - u:[0.66..0.79], v:[0.81..0.99] : Front Pockets, Cargo Bellows/Flaps & Fly Placket
  - u:[0.81..0.90], v:[0.81..0.99] : Primary Hardware (shank button / horn button / gunmetal snap / braided cord)
  - u:[0.90..0.99], v:[0.81..0.99] : Secondary Hardware (copper rivets / metal grommets & aglets)

Generates 5 distinct high-craft fabric materials:
  1. Cloth_Pants_01_ClassicJeans    : Deep indigo 3x1 selvedge twill denim, ochre stitching, chambray turned cuffs, brass/copper hardware
  2. Cloth_Pants_02_TailoredChinos  : Warm sandstone khaki cavalry cotton twill, crisp pressed leg creases, smoked-horn buttons
  3. Cloth_Pants_03_CargoPants      : Tactical charcoal-slate ripstop grid weave, utility bar-tack stitching, matte gunmetal snaps
  4. Cloth_Pants_04_AthleticJoggers : Heathered athletic grey French-terry fleece, dark navy side stripe, 2x2 rib cuffs, cream cord & chrome
  5. Cloth_Pants_05_CorduroyPants   : Warm vintage cognac-rust 8-wale wide corduroy, plush vertical ridges, dark walnut-horn button
"""

import os
import bpy
import numpy as np
from PIL import Image


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _height_to_normal(h, strength=3.0):
    """Convert 2D float heightmap (row=v_top->bot, col=u) to OpenGL/glTF tangent-space RGB normal map."""
    dh_du = np.gradient(h, axis=1) * strength
    dh_dv = np.gradient(h, axis=0) * strength
    nx = -dh_du
    ny = dh_dv
    nz = np.ones_like(nx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    return np.stack([nx / nlen * 0.5 + 0.5, ny / nlen * 0.5 + 0.5, nz / nlen * 0.5 + 0.5], axis=-1)


def _stitch_line_mask(coord, pos, width=0.0020, dash_coord=None, dash_freq=105.0):
    """Dashed topstitching line mask in UV space."""
    line = np.exp(-0.5 * ((coord - pos) / width) ** 2)
    if dash_coord is not None:
        dash = _smoothstep(-0.15, 0.25, np.sin(dash_coord * 2.0 * np.pi * dash_freq))
        return line * dash
    return line


def _uv_grid(size=1024):
    """Return (u, v) in Blender UV convention: u=0..1 left->right, v=0..1 bottom->top."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = 1.0 - (yy / float(size))
    return u, v


def _save_pbr_set(tex_dir, prefix, alb, nrm, rgh):
    os.makedirs(tex_dir, exist_ok=True)
    p_alb = os.path.join(tex_dir, f"{prefix}_albedo.png")
    p_nrm = os.path.join(tex_dir, f"{prefix}_normal.png")
    p_rgh = os.path.join(tex_dir, f"{prefix}_roughness.png")
    Image.fromarray((np.clip(alb, 0.0, 1.0) * 255.0).astype(np.uint8), "RGB").save(p_alb)
    Image.fromarray((np.clip(nrm, 0.0, 1.0) * 255.0).astype(np.uint8), "RGB").save(p_nrm)
    Image.fromarray((np.clip(rgh, 0.0, 1.0) * 255.0).astype(np.uint8), "L").save(p_rgh)
    print(f"[tex] Saved pants PBR set {prefix}_* in {tex_dir}", flush=True)
    return dict(albedo=p_alb, normal=p_nrm, roughness=p_rgh)


def _paint_round_hardware(alb, h, rgh, u, v, u_c, v_c, u_rad, v_rad, mask,
                          rgb, rough=0.25, style="four_hole"):
    """Paint a circular rimmed button, metallic snap, shank button, or rivet into a hardware UV sub-island."""
    du = (u - u_c) / u_rad
    dv = (v - v_c) / v_rad
    rr = np.sqrt(du * du + dv * dv)
    rim_ring = np.exp(-0.5 * ((rr - 0.78) / 0.14) ** 2)
    bowl = 1.0 - 0.14 * np.exp(-0.5 * (rr / 0.55) ** 2)
    shade = np.clip(bowl + 0.12 * rim_ring - 0.18 * _smoothstep(0.88, 1.15, rr), 0.62, 1.15)
    h_hw = 0.68 * rim_ring - 0.28 * np.exp(-0.5 * (rr / 0.50) ** 2)

    if style == "four_hole":
        holes = np.zeros_like(rr)
        for hx, hy in ((-0.21, -0.21), (0.21, -0.21), (-0.21, 0.21), (0.21, 0.21)):
            holes += np.exp(-0.5 * (((du - hx) ** 2 + (dv - hy) ** 2) / (0.088 ** 2)))
        holes = np.clip(holes, 0.0, 1.0)
        shade *= (1.0 - 0.58 * holes)
        h_hw -= 1.25 * holes
    elif style == "shank":
        # Embossed concentric jeans tack button with central stud dimple
        inner_ring = np.exp(-0.5 * ((rr - 0.44) / 0.09) ** 2)
        center_stud = np.exp(-0.5 * (rr / 0.18) ** 2)
        shade = np.clip(shade + 0.14 * inner_ring + 0.12 * center_stud - 0.22 * np.exp(-0.5 * ((rr - 0.26) / 0.07) ** 2), 0.55, 1.22)
        h_hw += 0.55 * inner_ring + 0.45 * center_stud
    elif style == "snap":
        # Smooth matte-metal utility snap with recessed inner bevel ring
        inner_ring = np.exp(-0.5 * ((rr - 0.52) / 0.10) ** 2)
        dome = np.exp(-0.5 * (rr / 0.48) ** 2)
        shade = np.clip(0.84 + 0.18 * dome + 0.10 * rim_ring - 0.18 * inner_ring, 0.58, 1.16)
        h_hw = 0.55 * dome + 0.45 * rim_ring - 0.30 * inner_ring
    elif style == "rivet":
        # Copper jeans rivet with small raised central nipple
        nip = np.exp(-0.5 * (rr / 0.24) ** 2)
        groove = np.exp(-0.5 * ((rr - 0.40) / 0.10) ** 2)
        shade = np.clip(0.88 + 0.20 * nip + 0.10 * rim_ring - 0.24 * groove, 0.58, 1.22)
        h_hw = 0.70 * nip + 0.45 * rim_ring - 0.35 * groove

    for c in range(3):
        alb[:, :, c] = np.where(mask, np.clip(rgb[c] * shade, 0.0, 1.0), alb[:, :, c])
    h = np.where(mask, h_hw, h)
    rgh = np.where(mask, rough, rgh)
    return alb, h, rgh


# =====================================================================
# 1. CLASSIC 5-POCKET DENIM JEANS (DEEP INDIGO 3x1 SELVEDGE TWILL)
# =====================================================================
def generate_pants_01_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)
    rng = np.random.default_rng(1101)
    n_lo = rng.normal(0.0, 1.0, (size // 4, size // 4)).astype(np.float32)
    n_lo = np.repeat(np.repeat(n_lo, 4, axis=0), 4, axis=1)
    n_hi = rng.normal(0.0, 1.0, (size // 2, size // 2)).astype(np.float32)
    n_hi = np.repeat(np.repeat(n_hi, 2, axis=0), 2, axis=1)

    # Authentic 3x1 right-hand diagonal denim twill + organic ring-spun vertical warp slub!
    twill = np.sin((u * 1.15 + v) * 2.0 * np.pi * 235.0)
    warp_slub = np.sin(u * 2.0 * np.pi * 165.0 + 0.9 * np.sin(v * 2.0 * np.pi * 19.0))
    weft_fleck = np.sin(v * 2.0 * np.pi * 255.0)
    h = 0.62 * twill + 0.28 * warp_slub + 0.18 * weft_fleck + 0.14 * np.clip(n_hi, -2.0, 2.0)

    # Rich deep classic indigo base with subtle natural thigh/knee worn fade (zero cartoony blotches!)
    slub_v = 0.016 * warp_slub + 0.012 * np.clip(n_lo, -2.0, 2.0) + 0.010 * np.clip(weft_fleck, 0.0, 1.0)
    # Soft natural indigo fade along front thigh & knee (u=0.12 left front, u=0.64 right front)
    leg_m = (v < 0.59)
    d_front_l = np.abs(u - 0.12)
    d_front_r = np.abs(u - 0.64)
    front_leg = np.where(u < 0.50, np.exp(-0.5 * (d_front_l / 0.075) ** 2), np.exp(-0.5 * (d_front_r / 0.075) ** 2))
    knee_thigh_fade = leg_m * front_leg * (
        0.55 * np.exp(-0.5 * ((v - 0.38) / 0.11) ** 2)
        + 0.42 * np.exp(-0.5 * ((v - 0.27) / 0.065) ** 2)
    )
    # Subtle rear-seat soft fade on pelvis back (u near 0.50, v in 0.62..0.72)
    seat_fade = ((v >= 0.60) & (v < 0.74)) * np.exp(-0.5 * ((u - 0.50) / 0.16) ** 2) * np.exp(-0.5 * ((v - 0.66) / 0.045) ** 2) * 0.35
    fade = np.clip(knee_thigh_fade + seat_fade, 0.0, 0.75)

    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[:, :, 0] = 0.118 + slub_v * 0.85 + 0.075 * fade
    alb[:, :, 1] = 0.192 + slub_v * 0.95 + 0.095 * fade
    alb[:, :, 2] = 0.325 + slub_v * 1.10 + 0.105 * fade

    # Pale indigo-chambray weft underside on cuff turn-up zone (u < 0.48, v in 0.81..0.90)!
    cuff_under = (u < 0.48) & (v >= 0.805) & (v < 0.902)
    cuff_weft = 0.5 + 0.5 * np.sin((u - v) * 2.0 * np.pi * 220.0)
    for c, base_c in enumerate((0.40, 0.47, 0.58)):
        alb[:, :, c] = np.where(cuff_under, base_c + 0.035 * (cuff_weft - 0.5) + 0.012 * warp_slub, alb[:, :, c])
    # Crisp selvedge red/white edge pinstripe right along top edge of turned cuff!
    selvedge_m = cuff_under & (np.abs(v - 0.892) < 0.005)
    alb[:, :, 0] = np.where(selvedge_m, 0.72, alb[:, :, 0])
    alb[:, :, 1] = np.where(selvedge_m, 0.24, alb[:, :, 1])
    alb[:, :, 2] = np.where(selvedge_m, 0.22, alb[:, :, 2])

    # Warm golden-ochre iconic denim contrast topstitching (bold outer seam u=0.24/0.76, subtle flat-felled inseam!)
    c_stitch = np.array([0.82, 0.58, 0.22], dtype=np.float32)
    st_outseam = (
        (_stitch_line_mask(u, 0.237, 0.0017, v, 130.0) + _stitch_line_mask(u, 0.243, 0.0017, v, 130.0)
         + _stitch_line_mask(u, 0.757, 0.0017, v, 130.0) + _stitch_line_mask(u, 0.763, 0.0017, v, 130.0))
        * leg_m
    )
    st_inseam = (
        (_stitch_line_mask(u, 0.006, 0.0012, v, 140.0) + _stitch_line_mask(u, 0.474, 0.0012, v, 140.0)
         + _stitch_line_mask(u, 0.526, 0.0012, v, 140.0) + _stitch_line_mask(u, 0.994, 0.0012, v, 140.0))
        * leg_m * 0.42
    )
    # Waistband double topstitching + classic angled denim rear yoke seam!
    pelv_m = (v >= 0.60) & (v < 0.80)
    st_waist = (
        _stitch_line_mask(v, 0.742, 0.0017, u, 165.0)
        + _stitch_line_mask(v, 0.782, 0.0017, u, 165.0)
    ) * pelv_m
    yoke_v = 0.726 - 0.022 * np.exp(-0.5 * ((u - 0.50) / 0.13) ** 2)
    st_yoke = (
        (_stitch_line_mask(v, yoke_v, 0.0017, u, 155.0) + _stitch_line_mask(v, yoke_v - 0.005, 0.0017, u, 155.0))
        * pelv_m * _smoothstep(0.24, 0.30, u) * (1.0 - _smoothstep(0.70, 0.76, u))
    )
    # Rear patch pocket (u in 0.50..0.64, v in 0.81..0.99): perimeter double stitch + classic double-arc arcuate!
    rpkt_m = (u >= 0.50) & (u < 0.645) & (v >= 0.81)
    st_rpkt = (
        _stitch_line_mask(u, 0.518, 0.0016, v, 135.0) + _stitch_line_mask(u, 0.628, 0.0016, v, 135.0)
        + _stitch_line_mask(v, 0.964, 0.0016, u, 135.0) + _stitch_line_mask(v, 0.955, 0.0016, u, 135.0)
        + _stitch_line_mask(v, 0.830, 0.0016, u, 135.0)
    ) * rpkt_m
    # Iconic double-gullwing arcuate stitch across middle of rear jeans pocket!
    tu_rp = np.clip((u - 0.515) / 0.115, 0.0, 1.0)
    arc_v = 0.888 + 0.026 * np.sin(np.abs(tu_rp - 0.5) * 2.0 * np.pi * 0.82)
    st_arc = (_stitch_line_mask(v, arc_v, 0.0016, u, 145.0) + _stitch_line_mask(v, arc_v + 0.006, 0.0016, u, 145.0)) * rpkt_m * _smoothstep(0.04, 0.10, tu_rp) * (1.0 - _smoothstep(0.90, 0.96, tu_rp))

    # Front pockets, coin pocket & J-fly placket (u in 0.66..0.79, v in 0.81..0.99)
    fpkt_m = (u >= 0.66) & (u < 0.795) & (v >= 0.81)
    st_fpkt = (
        _stitch_line_mask(u, 0.676, 0.0016, v, 135.0) + _stitch_line_mask(u, 0.778, 0.0016, v, 135.0)
        + _stitch_line_mask(v, 0.964, 0.0016, u, 135.0) + _stitch_line_mask(v, 0.832, 0.0016, u, 135.0)
    ) * fpkt_m
    # Belt loops vertical double stitch (u < 0.48, v >= 0.905)
    bl_m = (u < 0.48) & (v >= 0.905)
    st_bl = (_stitch_line_mask(u, 0.06, 0.0018, v, 130.0) + _stitch_line_mask(u, 0.42, 0.0018, v, 130.0)) * bl_m

    st_tot = np.clip(st_outseam + st_inseam + st_waist + st_yoke + st_rpkt + st_arc + st_fpkt + st_bl, 0.0, 1.0)
    alb = alb * (1.0 - 0.70 * st_tot[:, :, None]) + c_stitch[None, None, :] * (0.82 * st_tot[:, :, None])
    h += 1.15 * st_tot

    # Subtle seam/fold crevice darkening along waistband seam & pocket top edge
    crease_ao = (
        np.exp(-0.5 * ((v - 0.738) / 0.005) ** 2) * pelv_m * 0.22
        + np.exp(-0.5 * ((v - 0.972) / 0.005) ** 2) * (rpkt_m | fpkt_m) * 0.22
    )
    alb *= (1.0 - crease_ao[:, :, None])

    rgh = np.clip(0.84 - 0.05 * twill - 0.06 * st_tot + 0.03 * fade, 0.72, 0.92)

    # Hardware: Antique brass tack shank button (u:0.81..0.90) + hammered copper rivets (u:0.90..0.99)!
    hw_btn = (u >= 0.805) & (u < 0.90) & (v >= 0.805)
    hw_riv = (u >= 0.90) & (v >= 0.805)
    alb, h, rgh = _paint_round_hardware(alb, h, rgh, u, v, 0.852, 0.90, 0.042, 0.075, hw_btn,
                                        rgb=(0.68, 0.54, 0.28), rough=0.30, style="shank")
    alb, h, rgh = _paint_round_hardware(alb, h, rgh, u, v, 0.950, 0.90, 0.042, 0.075, hw_riv,
                                        rgb=(0.74, 0.42, 0.24), rough=0.28, style="rivet")

    nrm = _height_to_normal(h, strength=3.1)
    return _save_pbr_set(tex_dir, "pants_01_classic_jeans", alb, nrm, rgh)


# =====================================================================
# 2. TAILORED DRESS CHINOS (WARM SANDSTONE KHAKI CAVALRY TWILL)
# =====================================================================
def generate_pants_02_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)

    # Fine steep-angle cavalry cotton twill (crisp tailored dress-chino finish!)
    twill = np.sin((u * 1.45 + v) * 2.0 * np.pi * 260.0)
    cross = np.sin((u - v * 0.5) * 2.0 * np.pi * 210.0)
    h = 0.52 * twill + 0.22 * cross

    # Warm sandstone / desert-khaki base (refined smart-casual complement to Oxford Blue & Flannel!)
    grain = 0.012 * twill + 0.008 * cross
    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[:, :, 0] = 0.675 + grain * 0.95
    alb[:, :, 1] = 0.595 + grain * 0.90
    alb[:, :, 2] = 0.475 + grain * 0.80

    # Crisp pressed vertical trouser crease along front (u=0.12 left, 0.64 right) and back (u=0.36 left, 0.88 right) of legs!
    leg_m = (v < 0.59)
    d_fr = np.where(u < 0.50, np.abs(u - 0.12), np.abs(u - 0.64))
    d_bk = np.where(u < 0.50, np.abs(u - 0.36), np.abs(u - 0.88))
    crease_env = leg_m * _smoothstep(0.02, 0.08, v) * (1.0 - _smoothstep(0.49, 0.57, v))
    crease_hi = crease_env * (np.exp(-0.5 * (d_fr / 0.008) ** 2) + 0.75 * np.exp(-0.5 * (d_bk / 0.008) ** 2))
    h += 1.05 * crease_hi
    alb *= (1.0 + 0.035 * crease_hi[:, :, None])

    # Crisp tonal dark-tan topstitching on waistband, pockets, belt loops & outer seams (u=0.24 / 0.76)
    pelv_m = (v >= 0.60) & (v < 0.80)
    rpkt_m = (u >= 0.50) & (u < 0.645) & (v >= 0.81)
    fpkt_m = (u >= 0.66) & (u < 0.795) & (v >= 0.81)
    st_all = (
        (_stitch_line_mask(v, 0.742, 0.0015, u, 175.0) + _stitch_line_mask(v, 0.783, 0.0015, u, 175.0)) * pelv_m
        + (_stitch_line_mask(v, 0.915, 0.0016, u, 145.0) + _stitch_line_mask(v, 0.885, 0.0016, u, 145.0)) * rpkt_m
        + (_stitch_line_mask(u, 0.676, 0.0016, v, 145.0) + _stitch_line_mask(u, 0.778, 0.0016, v, 145.0)) * fpkt_m
        + (_stitch_line_mask(u, 0.240, 0.0015, v, 145.0) + _stitch_line_mask(u, 0.760, 0.0015, v, 145.0)) * leg_m
    )
    st_tot = np.clip(st_all, 0.0, 1.0)
    alb *= (1.0 - 0.18 * st_tot[:, :, None])
    h += 0.75 * st_tot

    # Crisp dark jetted rear-pocket slit shadow in middle of rear welt UV island!
    welt_slit = rpkt_m * np.exp(-0.5 * ((v - 0.900) / 0.0065) ** 2) * _smoothstep(0.515, 0.525, u) * (1.0 - _smoothstep(0.620, 0.630, u))
    alb *= (1.0 - 0.45 * welt_slit[:, :, None])
    h -= 1.10 * welt_slit

    rgh = np.clip(0.73 - 0.04 * twill - 0.03 * crease_hi, 0.64, 0.82)

    # Polished dark smoked-horn 4-hole trouser buttons (waistband + rear welt buttons!)
    hw_l = (u >= 0.805) & (u < 0.90) & (v >= 0.805)
    hw_r = (u >= 0.90) & (v >= 0.805)
    alb, h, rgh = _paint_round_hardware(alb, h, rgh, u, v, 0.852, 0.90, 0.042, 0.075, hw_l,
                                        rgb=(0.24, 0.17, 0.12), rough=0.22, style="four_hole")
    alb, h, rgh = _paint_round_hardware(alb, h, rgh, u, v, 0.950, 0.90, 0.042, 0.075, hw_r,
                                        rgb=(0.24, 0.17, 0.12), rough=0.22, style="four_hole")

    nrm = _height_to_normal(h, strength=2.6)
    return _save_pbr_set(tex_dir, "pants_02_tailored_chinos", alb, nrm, rgh)


# =====================================================================
# 3. UTILITY CARGO PANTS (TACTICAL CHARCOAL-GRAPHITE RIPSTOP GRID)
# =====================================================================
def generate_pants_03_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)
    rng = np.random.default_rng(3303)
    grain = rng.normal(0.0, 1.0, (size // 2, size // 2)).astype(np.float32)
    grain = np.repeat(np.repeat(grain, 2, axis=0), 2, axis=1)

    # Authentic reinforced cotton ripstop micro-grid (crisp orthogonal reinforcement threads every ~5mm!)
    plain = 0.5 * np.sin(u * 2.0 * np.pi * 240.0) + 0.5 * np.sin(v * 2.0 * np.pi * 240.0)
    rip_u = _smoothstep(0.84, 0.96, np.cos(u * 2.0 * np.pi * 78.0))
    rip_v = _smoothstep(0.84, 0.96, np.cos(v * 2.0 * np.pi * 78.0))
    rip_grid = np.clip(rip_u + rip_v, 0.0, 1.0)
    h = 0.30 * plain + 0.95 * rip_grid + 0.14 * np.clip(grain, -2.0, 2.0)

    # Rugged dark tactical charcoal-slate / warm graphite base (versatile & distinct from olive Hoodie!)
    g_var = 0.012 * rip_grid + 0.009 * np.clip(grain, -2.0, 2.0)
    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[:, :, 0] = 0.175 + g_var * 0.95
    alb[:, :, 1] = 0.184 + g_var * 0.98
    alb[:, :, 2] = 0.192 + g_var * 1.00

    # Double-needle utility topstitching on cargo pockets, flaps, waist, knee darts & outer seams!
    leg_m = (v < 0.59)
    pelv_m = (v >= 0.60) & (v < 0.80)
    rpkt_m = (u >= 0.50) & (u < 0.645) & (v >= 0.81)
    fpkt_m = (u >= 0.66) & (u < 0.795) & (v >= 0.81)
    trim_m = (u < 0.48) & (v >= 0.81)

    # Articulated knee reinforcement seam stitching across knee zone on legs (v ~ 0.25 & 0.32)!
    st_knee = (
        (_stitch_line_mask(v, 0.245, 0.0018, u, 160.0) + _stitch_line_mask(v, 0.315, 0.0018, u, 160.0))
        * leg_m
    )
    st_leg = (
        _stitch_line_mask(u, 0.237, 0.0018, v, 140.0) + _stitch_line_mask(u, 0.243, 0.0018, v, 140.0)
        + _stitch_line_mask(u, 0.757, 0.0018, v, 140.0) + _stitch_line_mask(u, 0.763, 0.0018, v, 140.0)
    ) * leg_m
    st_waist = (_stitch_line_mask(v, 0.742, 0.0017, u, 160.0) + _stitch_line_mask(v, 0.782, 0.0017, u, 160.0)) * pelv_m
    st_pockets = (
        (_stitch_line_mask(u, 0.518, 0.0017, v, 130.0) + _stitch_line_mask(u, 0.628, 0.0017, v, 130.0)
         + _stitch_line_mask(v, 0.830, 0.0017, u, 130.0) + _stitch_line_mask(v, 0.960, 0.0017, u, 130.0)) * rpkt_m
        + (_stitch_line_mask(u, 0.676, 0.0017, v, 130.0) + _stitch_line_mask(u, 0.778, 0.0017, v, 130.0)
           + _stitch_line_mask(v, 0.830, 0.0017, u, 130.0) + _stitch_line_mask(v, 0.960, 0.0017, u, 130.0)) * fpkt_m
    )
    # Cargo pocket vertical center box-pleat crease shadow in fpkt_m!
    pleat_ao = fpkt_m * np.exp(-0.5 * ((u - 0.727) / 0.009) ** 2) * 0.24
    # Subtle darker tone on reinforced trim/knee-dart band
    alb *= (1.0 - 0.06 * trim_m[:, :, None] - pleat_ao[:, :, None])

    st_tot = np.clip(st_knee + st_leg + st_waist + st_pockets, 0.0, 1.0)
    c_st = np.array([0.42, 0.44, 0.45], dtype=np.float32)
    alb = alb * (1.0 - 0.35 * st_tot[:, :, None]) + c_st[None, None, :] * (0.35 * st_tot[:, :, None])
    h += 1.05 * st_tot

    rgh = np.clip(0.84 - 0.05 * rip_grid - 0.04 * st_tot, 0.74, 0.92)

    # Brushed gunmetal-pewter utility snaps (waistband + cargo flap snaps + rear pocket snaps)!
    hw_l = (u >= 0.805) & (u < 0.90) & (v >= 0.805)
    hw_r = (u >= 0.90) & (v >= 0.805)
    alb, h, rgh = _paint_round_hardware(alb, h, rgh, u, v, 0.852, 0.90, 0.042, 0.075, hw_l,
                                        rgb=(0.56, 0.58, 0.61), rough=0.26, style="snap")
    alb, h, rgh = _paint_round_hardware(alb, h, rgh, u, v, 0.950, 0.90, 0.042, 0.075, hw_r,
                                        rgb=(0.56, 0.58, 0.61), rough=0.26, style="snap")

    nrm = _height_to_normal(h, strength=3.0)
    return _save_pbr_set(tex_dir, "pants_03_cargo_pants", alb, nrm, rgh)


# =====================================================================
# 4. ATHLETIC FLEECE JOGGERS (HEATHER GREY TERRY + NAVY SIDE STRIPE + 2x2 RIB)
# =====================================================================
def generate_pants_04_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)
    rng = np.random.default_rng(4404)
    n_lo = rng.normal(0.0, 1.0, (size // 4, size // 4)).astype(np.float32)
    n_lo = np.repeat(np.repeat(n_lo, 4, axis=0), 4, axis=1)
    n_hi = rng.normal(0.0, 1.0, (size // 2, size // 2)).astype(np.float32)
    n_hi = np.repeat(np.repeat(n_hi, 2, axis=0), 2, axis=1)

    # Cozy athletic heathered French-terry fleece marl!
    marl = 0.55 * n_lo + 0.45 * n_hi
    knit = np.sin(u * 2.0 * np.pi * 170.0 + 0.7 * n_lo) * np.cos(v * 2.0 * np.pi * 180.0)
    h = 0.50 * knit + 0.45 * np.clip(marl, -2.0, 2.0) * 0.42

    # Clean classic athletic heather light-mid grey (instantly readable, crisp contrast with dark stripe & Hoodie!)
    m_c = np.clip(marl, -2.0, 2.0) * 0.024
    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[:, :, 0] = 0.445 + m_c * 0.95
    alb[:, :, 1] = 0.458 + m_c * 0.98
    alb[:, :, 2] = 0.482 + m_c * 1.02

    # Iconic sporty vertical outer-leg twin-piped dark-navy athletic stripe!
    # Left outer seam is u=0.24; Right outer seam is u=0.76; trunk outer hips are u=0.25 and u=0.75!
    leg_m = (v < 0.59)
    pelv_m = (v >= 0.60) & (v < 0.745)
    d_str_leg = np.where(u < 0.50, np.abs(u - 0.24), np.abs(u - 0.76))
    d_str_pelv = np.minimum(np.abs(u - 0.25), np.abs(u - 0.75))
    band_leg = leg_m * (1.0 - _smoothstep(0.020, 0.024, d_str_leg))
    pipe_leg = leg_m * (
        np.exp(-0.5 * ((d_str_leg - 0.015) / 0.0022) ** 2)
    )
    band_pelv = pelv_m * (1.0 - _smoothstep(0.022, 0.026, d_str_pelv))
    pipe_pelv = pelv_m * np.exp(-0.5 * ((d_str_pelv - 0.017) / 0.0024) ** 2)

    band_tot = np.clip(band_leg + band_pelv, 0.0, 1.0)
    pipe_tot = np.clip(pipe_leg + pipe_pelv, 0.0, 1.0)
    c_navy = np.array([0.12, 0.16, 0.24], dtype=np.float32)
    c_cream = np.array([0.90, 0.89, 0.85], dtype=np.float32)
    alb = alb * (1.0 - band_tot[:, :, None]) + c_navy[None, None, :] * band_tot[:, :, None]
    alb = alb * (1.0 - 0.92 * pipe_tot[:, :, None]) + c_cream[None, None, :] * (0.92 * pipe_tot[:, :, None])
    h += 0.35 * band_tot + 0.45 * pipe_tot

    # Thick 2x2 ribbed athletic knit on elastic waistband & cuffed ankles (u < 0.48, v >= 0.81 AND trunk waistband v >= 0.74)!
    rib_m = ((u < 0.48) & (v >= 0.805)) | (v >= 0.742) & (v < 0.80)
    rib1 = np.sin(u * 2.0 * np.pi * 135.0)
    rib2 = np.sin(u * 2.0 * np.pi * 270.0)
    h = np.where(rib_m, 2.05 * rib1 + 0.50 * rib2, h)
    for c in range(3):
        alb[:, :, c] = np.where(rib_m, alb[:, :, c] * (0.82 + 0.09 * rib1), alb[:, :, c])

    # Athletic side pocket welts & rear patch pocket trim (dark charcoal contrast edge + stitch!)
    rpkt_m = (u >= 0.50) & (u < 0.645) & (v >= 0.81)
    fpkt_m = (u >= 0.66) & (u < 0.795) & (v >= 0.81)
    # Dark navy pocket welt trim on front hand pockets!
    for c in range(3):
        alb[:, :, c] = np.where(fpkt_m, c_navy[c] * 1.15 + m_c * 0.4, alb[:, :, c])
    st_p = (
        (_stitch_line_mask(u, 0.518, 0.0017, v, 130.0) + _stitch_line_mask(u, 0.628, 0.0017, v, 130.0)
         + _stitch_line_mask(v, 0.830, 0.0017, u, 130.0) + _stitch_line_mask(v, 0.960, 0.0017, u, 130.0)) * rpkt_m
        + (_stitch_line_mask(u, 0.680, 0.0018, v, 135.0) + _stitch_line_mask(u, 0.775, 0.0018, v, 135.0)) * fpkt_m
    )
    alb *= (1.0 - 0.16 * np.clip(st_p, 0.0, 1.0)[:, :, None])
    h += 0.85 * np.clip(st_p, 0.0, 1.0)

    rgh = np.clip(0.87 - 0.04 * np.where(rib_m, rib1, knit), 0.76, 0.94)

    # Braided warm cream drawstring cord (u:0.805..0.90) + metallic chrome grommets & aglets (u:0.90..1.00)!
    cord_m = (u >= 0.805) & (u < 0.90) & (v >= 0.805)
    braid = 0.5 + 0.5 * np.sin((u + v) * 2.0 * np.pi * 165.0) * np.sin((u - v) * 2.0 * np.pi * 165.0)
    for c, cc in enumerate((0.91, 0.89, 0.83)):
        alb[:, :, c] = np.where(cord_m, cc * (0.90 + 0.10 * braid), alb[:, :, c])
    h = np.where(cord_m, 1.15 * (braid - 0.5), h)
    rgh = np.where(cord_m, 0.78, rgh)

    met_m = (u >= 0.90) & (v >= 0.805)
    du_m = (u - 0.95) / 0.042
    dv_m = (v - 0.90) / 0.080
    rr_m = np.sqrt(du_m * du_m + dv_m * dv_m)
    grom = 0.86 + 0.14 * np.cos(np.clip(rr_m, 0.0, 1.2) * np.pi)
    for c, mc in enumerate((0.78, 0.81, 0.85)):
        alb[:, :, c] = np.where(met_m, mc * grom, alb[:, :, c])
    h = np.where(met_m, 0.42 * np.cos(np.clip(rr_m, 0.0, 1.2) * np.pi), h)
    rgh = np.where(met_m, 0.20, rgh)

    nrm = _height_to_normal(h, strength=2.9)
    return _save_pbr_set(tex_dir, "pants_04_athletic_joggers", alb, nrm, rgh)


# =====================================================================
# 5. RELAXED WIDE-LEG CORDUROY PANTS (WARM COGNAC-RUST 8-WALE CORDUROY)
# =====================================================================
def generate_pants_05_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)
    rng = np.random.default_rng(5505)
    pile_n = rng.normal(0.0, 1.0, (size // 2, size // 2)).astype(np.float32)
    pile_n = np.repeat(np.repeat(pile_n, 2, axis=0), 2, axis=1)

    # Classic plush 8-wale wide-rib corduroy! Deep vertical corduroy wales with velvet pile nap!
    # Exact integer periodicity across 0.48 leg width (125 cycles/unit -> 60 wales/leg!) for seamless inseam!
    wale_freq = np.where(v < 0.59, 125.0, 150.0)
    wale_phase = np.sin(u * 2.0 * np.pi * wale_freq)
    wale_crest = np.clip(wale_phase, -1.0, 1.0)
    # Rounded velvety ridge profile + crisp dark valley between wales
    ridge = np.power(0.5 + 0.5 * wale_crest, 0.72)
    pile = np.sin(v * 2.0 * np.pi * 260.0 + 0.5 * wale_phase)
    h = 1.95 * ridge + 0.25 * pile + 0.12 * np.clip(pile_n, -2.0, 2.0)

    # Rich warm vintage cognac / rust-caramel corduroy with velvety valley AO & soft crest sheen!
    wale_ao = 0.78 + 0.26 * ridge
    nap_v = 0.014 * np.clip(pile_n, -2.0, 2.0)
    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[:, :, 0] = (0.465 + nap_v) * wale_ao
    alb[:, :, 1] = (0.245 + nap_v * 0.75) * wale_ao
    alb[:, :, 2] = (0.135 + nap_v * 0.55) * wale_ao

    # Crisp tonal workwear topstitching along waistband, deep front patch pockets, rear pockets & hems
    leg_m = (v < 0.59)
    pelv_m = (v >= 0.60) & (v < 0.80)
    rpkt_m = (u >= 0.50) & (u < 0.645) & (v >= 0.81)
    fpkt_m = (u >= 0.66) & (u < 0.795) & (v >= 0.81)

    st_all = (
        (_stitch_line_mask(v, 0.742, 0.0017, u, 150.0) + _stitch_line_mask(v, 0.782, 0.0017, u, 150.0)) * pelv_m
        + (_stitch_line_mask(u, 0.518, 0.0017, v, 130.0) + _stitch_line_mask(u, 0.628, 0.0017, v, 130.0)
           + _stitch_line_mask(v, 0.830, 0.0017, u, 130.0) + _stitch_line_mask(v, 0.960, 0.0017, u, 130.0)) * rpkt_m
        + (_stitch_line_mask(u, 0.676, 0.0017, v, 130.0) + _stitch_line_mask(u, 0.778, 0.0017, v, 130.0)
           + _stitch_line_mask(v, 0.830, 0.0017, u, 130.0) + _stitch_line_mask(v, 0.960, 0.0017, u, 130.0)) * fpkt_m
        + (_stitch_line_mask(v, 0.036, 0.0017, u, 155.0) + _stitch_line_mask(v, 0.044, 0.0017, u, 155.0)) * leg_m
        + (_stitch_line_mask(u, 0.240, 0.0017, v, 135.0) + _stitch_line_mask(u, 0.760, 0.0017, v, 135.0)) * leg_m
    )
    st_tot = np.clip(st_all, 0.0, 1.0)
    c_st = np.array([0.60, 0.34, 0.18], dtype=np.float32)
    alb = alb * (1.0 - 0.36 * st_tot[:, :, None]) + c_st[None, None, :] * (0.36 * st_tot[:, :, None])
    h += 0.85 * st_tot

    rgh = np.clip(0.86 - 0.10 * ridge, 0.70, 0.92)

    # Dark carved walnut-horn buttons & warm antique brass rivets!
    hw_l = (u >= 0.805) & (u < 0.90) & (v >= 0.805)
    hw_r = (u >= 0.90) & (v >= 0.805)
    alb, h, rgh = _paint_round_hardware(alb, h, rgh, u, v, 0.852, 0.90, 0.042, 0.075, hw_l,
                                        rgb=(0.22, 0.12, 0.07), rough=0.26, style="four_hole")
    alb, h, rgh = _paint_round_hardware(alb, h, rgh, u, v, 0.950, 0.90, 0.042, 0.075, hw_r,
                                        rgb=(0.66, 0.50, 0.25), rough=0.28, style="rivet")

    nrm = _height_to_normal(h, strength=3.3)
    return _save_pbr_set(tex_dir, "pants_05_corduroy_pants", alb, nrm, rgh)


# =====================================================================
# GENERATE ALL 5 PANTS PBR SETS & WIRE BLENDER MATERIALS
# =====================================================================
PANTS_MAT_SPECS = [
    ("Cloth_Pants_01_ClassicJeans",   "Pants_01_ClassicJeans_PBR",   generate_pants_01_textures, 0.26, 0.22),
    ("Cloth_Pants_02_TailoredChinos", "Pants_02_TailoredChinos_PBR", generate_pants_02_textures, 0.20, 0.18),
    ("Cloth_Pants_03_CargoPants",     "Pants_03_CargoPants_PBR",     generate_pants_03_textures, 0.25, 0.20),
    ("Cloth_Pants_04_AthleticJoggers","Pants_04_AthleticJoggers_PBR",generate_pants_04_textures, 0.26, 0.34),
    ("Cloth_Pants_05_CorduroyPants",  "Pants_05_CorduroyPants_PBR",  generate_pants_05_textures, 0.30, 0.42),
]


def _load_img(path, colorspace="sRGB"):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def setup_pants_pbr_materials(pants, tex_dir, size=1024):
    """Generate all 5 pants 1K PBR texture sets and assign Principled BSDF materials."""
    if pants is None:
        return {}
    out_tex = {}
    for mesh_name, mat_name, gen_fn, nrm_str, sheen_w in PANTS_MAT_SPECS:
        obj = pants["by_name"].get(mesh_name)
        if obj is None:
            continue
        tex = gen_fn(tex_dir, size=size)
        out_tex[mesh_name] = tex

        mat = bpy.data.materials.new(mat_name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes["Principled BSDF"]

        n_a = nt.nodes.new("ShaderNodeTexImage"); n_a.image = _load_img(tex["albedo"], "sRGB")
        n_r = nt.nodes.new("ShaderNodeTexImage"); n_r.image = _load_img(tex["roughness"], "Non-Color")
        n_n = nt.nodes.new("ShaderNodeTexImage"); n_n.image = _load_img(tex["normal"], "Non-Color")
        n_nm = nt.nodes.new("ShaderNodeNormalMap"); n_nm.inputs["Strength"].default_value = nrm_str

        nt.links.new(n_a.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(n_r.outputs["Color"], bsdf.inputs["Roughness"])
        nt.links.new(n_n.outputs["Color"], n_nm.inputs["Color"])
        nt.links.new(n_nm.outputs["Normal"], bsdf.inputs["Normal"])

        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = sheen_w
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.24

        obj.data.materials.clear()
        obj.data.materials.append(mat)

    print(f"[pbr] Wired all {len(out_tex)} detailed pants PBR materials!", flush=True)
    return out_tex
