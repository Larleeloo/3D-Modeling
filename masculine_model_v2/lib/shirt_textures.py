"""Procedural 1024x1024 PBR fabric texture generator & Blender material wiring for the 5 unified v2 shirts.

Each shirt uses a single unified 1024x1024 PBR texture set (Albedo, Tangent Normal, Roughness)
following a shared clean UV atlas layout (1 draw call per shirt in game engines!):
  - u:[0.00..1.00], v:[0.00..0.52] : Main Torso shell
  - u:[0.00..1.00], v:[0.54..0.78] : Left & Right Sleeves (or sleeveless shoulder straps)
  - u:[0.00..0.50], v:[0.80..0.99] : Collar / Ribbed Knit Hem & Cuff Bands
  - u:[0.52..0.80], v:[0.80..0.99] : Plackets, Pockets, Flaps & Cuffs (with topstitching!)
  - u:[0.82..0.99], v:[0.80..0.99] : Hardware (3D buttons, metal grommets & aglets)

Generates crisp fabric micro-weaves (combed cotton jersey, Oxford basketweave, brushed fleece
+ 2x2 rib, crimson/navy tartan plaid diagonal twill flannel, warm oatmeal 2x2 ribbed Henley)
with authentic normal maps, stitch accents, and tuned roughness/sheen for Cycles & glTF 2.0.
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


def _stitch_line_mask(coord, pos, width=0.0022, dash_coord=None, dash_freq=95.0):
    """Dashed topstitching line mask in UV space."""
    line = np.exp(-0.5 * ((coord - pos) / width) ** 2)
    if dash_coord is not None:
        dash = _smoothstep(-0.15, 0.25, np.sin(dash_coord * 2.0 * np.pi * dash_freq))
        return line * dash
    return line


def _save_pbr_set(tex_dir, prefix, alb, nrm, rgh):
    os.makedirs(tex_dir, exist_ok=True)
    p_alb = os.path.join(tex_dir, f"{prefix}_albedo.png")
    p_nrm = os.path.join(tex_dir, f"{prefix}_normal.png")
    p_rgh = os.path.join(tex_dir, f"{prefix}_roughness.png")
    Image.fromarray((np.clip(alb, 0.0, 1.0) * 255.0).astype(np.uint8), "RGB").save(p_alb)
    Image.fromarray((np.clip(nrm, 0.0, 1.0) * 255.0).astype(np.uint8), "RGB").save(p_nrm)
    Image.fromarray((np.clip(rgh, 0.0, 1.0) * 255.0).astype(np.uint8), "L").save(p_rgh)
    print(f"[tex] Saved shirt PBR set {prefix}_* in {tex_dir}", flush=True)
    return dict(albedo=p_alb, normal=p_nrm, roughness=p_rgh)


def _uv_grid(size=1024):
    """Return (u, v) in Blender UV convention: u=0..1 left->right, v=0..1 bottom->top."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = 1.0 - (yy / float(size))
    return u, v


def _apply_region_hardware(alb, h, rgh, u, v, btn_rgb, btn_rough=0.26, four_hole=True):
    """Paint the hardware UV island (u >= 0.80, v >= 0.79) for crisp rimmed 3D buttons, grommets & aglets."""
    hw_m = (u >= 0.80) & (v >= 0.79)
    du = (u - 0.90) / 0.065
    dv = (v - 0.895) / 0.065
    rr = np.sqrt(du * du + dv * dv)
    # Recessed bowl + raised outer rim bevel for realistic button silhouette!
    rim_ring = np.exp(-0.5 * ((rr - 0.78) / 0.14) ** 2)
    bowl = 1.0 - 0.14 * np.exp(-0.5 * (rr / 0.55) ** 2)
    rim_shade = np.clip(bowl + 0.10 * rim_ring - 0.16 * _smoothstep(0.88, 1.15, rr), 0.65, 1.12)
    h_btn = 0.65 * rim_ring - 0.30 * np.exp(-0.5 * (rr / 0.50) ** 2)
    if four_hole:
        holes = np.zeros_like(rr)
        for hx, hy in ((-0.20, -0.20), (0.20, -0.20), (-0.20, 0.20), (0.20, 0.20)):
            holes += np.exp(-0.5 * (((du - hx) ** 2 + (dv - hy) ** 2) / (0.085 ** 2)))
        holes = np.clip(holes, 0.0, 1.0)
        rim_shade *= (1.0 - 0.58 * holes)
        h_btn -= 1.2 * holes
    for c in range(3):
        alb[:, :, c] = np.where(hw_m, np.clip(btn_rgb[c] * rim_shade, 0.0, 1.0), alb[:, :, c])
    h = np.where(hw_m, h_btn, h)
    rgh = np.where(hw_m, btn_rough, rgh)
    return alb, h, rgh


# =====================================================================
# 1. CREW-NECK POCKET TEE (HEATHERED SLATE-TEAL COMBED COTTON JERSEY)
# =====================================================================
def generate_shirt_01_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)
    rng = np.random.default_rng(101)
    noise = rng.normal(0.0, 1.0, (size // 2, size // 2)).astype(np.float32)
    noise = np.repeat(np.repeat(noise, 2, axis=0), 2, axis=1)

    # Fine combed jersey knit micro-wales + subtle organic heather slub
    wale = np.sin(u * 2.0 * np.pi * 240.0)
    course = np.sin(v * 2.0 * np.pi * 260.0 + 0.4 * wale)
    slub = np.sin(u * 2.0 * np.pi * 34.0 + np.cos(v * 2.0 * np.pi * 29.0) * 1.6)
    h = 0.45 * wale + 0.35 * course + 0.20 * slub

    # Heathered deep slate-teal palette (flattering, stylish on both feminine & masculine!)
    heather = 0.022 * slub + 0.014 * np.clip(noise, -2.0, 2.0) * 0.35
    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[:, :, 0] = 0.155 + heather * 0.85
    alb[:, :, 1] = 0.335 + heather * 0.95
    alb[:, :, 2] = 0.380 + heather * 1.05

    # Ribbed crew collar band (u < 0.50, v >= 0.79)
    rib_m = (u < 0.51) & (v >= 0.79)
    rib = np.sin(u * 2.0 * np.pi * 150.0)
    h = np.where(rib_m, 1.65 * rib + 0.25 * course, h)
    for c in range(3):
        alb[:, :, c] = np.where(rib_m, alb[:, :, c] * (0.90 + 0.06 * rib), alb[:, :, c])

    # Chest patch pocket (u in 0.52..0.80, v >= 0.79): crisp top hem fold & double perimeter topstitching!
    pkt_m = (u >= 0.52) & (u < 0.80) & (v >= 0.79)
    st_top = _stitch_line_mask(v, 0.945, 0.0018, u, 130.0) + _stitch_line_mask(v, 0.935, 0.0018, u, 130.0)
    st_edge = (
        _stitch_line_mask(u, 0.555, 0.0018, v, 130.0)
        + _stitch_line_mask(u, 0.765, 0.0018, v, 130.0)
        + _stitch_line_mask(v, 0.835, 0.0018, u, 130.0)
    )
    st_all = np.clip((st_top + st_edge) * pkt_m, 0.0, 1.0)
    # Subtle hem twin-needle stitching along torso bottom hem & sleeve cuff hem!
    st_hem = (
        (_stitch_line_mask(v, 0.036, 0.0018, u, 160.0) + _stitch_line_mask(v, 0.044, 0.0018, u, 160.0)) * (v < 0.10)
        + (_stitch_line_mask(v, 0.758, 0.0018, u, 160.0) + _stitch_line_mask(v, 0.766, 0.0018, u, 160.0)) * ((v > 0.72) & (v < 0.79))
    )
    st_tot = np.clip(st_all + st_hem, 0.0, 1.0)
    alb = alb * (1.0 - 0.16 * st_tot[:, :, None]) + np.array([0.46, 0.62, 0.66], dtype=np.float32) * (0.28 * st_tot[:, :, None])
    h += 0.95 * st_tot
    # Subtle darkening along pocket top fold crease
    fold_ao = np.exp(-0.5 * ((v - 0.955) / 0.006) ** 2) * pkt_m
    alb *= (1.0 - 0.18 * fold_ao[:, :, None])

    rgh = np.clip(0.79 - 0.04 * wale - 0.05 * st_tot, 0.68, 0.88)
    alb, h, rgh = _apply_region_hardware(alb, h, rgh, u, v, (0.28, 0.44, 0.48), btn_rough=0.45)
    nrm = _height_to_normal(h, strength=2.6)
    return _save_pbr_set(tex_dir, "shirt_01_crew_tee", alb, nrm, rgh)


# =====================================================================
# 2. OXFORD BUTTON-DOWN SHIRT (CRISP CHAMBRAY SKY-BLUE OXFORD WEAVE)
# =====================================================================
def generate_shirt_02_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)

    # Classic crisp Oxford basketweave (paired warp & weft yarns + delicate tonal micro-pinstripe!)
    warp = np.sin(u * 2.0 * np.pi * 220.0)
    weft = np.sin(v * 2.0 * np.pi * 220.0)
    basket = np.sin(u * 2.0 * np.pi * 110.0) * np.sin(v * 2.0 * np.pi * 110.0)
    pinstripe = _smoothstep(0.65, 0.95, np.cos(u * 2.0 * np.pi * 56.0))
    h = 0.38 * warp + 0.38 * weft + 0.42 * basket

    # Crisp sky/chambray Oxford blue with crisp white weft highlight & subtle pinstripe
    alb = np.zeros((size, size, 3), dtype=np.float32)
    weft_hi = 0.022 * np.clip(weft, 0.0, 1.0) + 0.016 * pinstripe
    alb[:, :, 0] = 0.640 + weft_hi
    alb[:, :, 1] = 0.760 + weft_hi * 0.95
    alb[:, :, 2] = 0.870 + weft_hi * 0.80

    # Collar / Placket / Cuffs / Pocket subtle topstitching & crisp seam shading
    det_m = (u >= 0.52) & (u < 0.80) & (v >= 0.79)
    col_m = (u < 0.51) & (v >= 0.79)
    st_det = (
        _stitch_line_mask(u, 0.550, 0.0016, v, 140.0)
        + _stitch_line_mask(u, 0.630, 0.0016, v, 140.0)
        + _stitch_line_mask(u, 0.662, 0.0016, v, 140.0)
        + _stitch_line_mask(u, 0.778, 0.0016, v, 140.0)
        + _stitch_line_mask(v, 0.955, 0.0016, u, 140.0)
        + _stitch_line_mask(v, 0.835, 0.0016, u, 140.0)
    ) * det_m
    st_col = _stitch_line_mask(v, 0.905, 0.0016, u, 150.0) * col_m
    st_tot = np.clip(st_det + st_col, 0.0, 1.0)

    # Subtle crisp seam line along shoulder back yoke (v ~ 0.43)
    yoke_m = _stitch_line_mask(v, 0.435, 0.0016, u, 160.0) * (v < 0.52)
    st_tot = np.clip(st_tot + yoke_m, 0.0, 1.0)

    alb *= (1.0 - 0.14 * st_tot[:, :, None])
    h += 0.85 * st_tot
    rgh = np.clip(0.68 - 0.04 * basket - 0.04 * st_tot, 0.58, 0.78)
    # Classic smoked-horn / charcoal-pearl rimmed buttons on hardware UV island (pops crisply on sky blue!)
    alb, h, rgh = _apply_region_hardware(alb, h, rgh, u, v, (0.36, 0.34, 0.34), btn_rough=0.20, four_hole=True)
    nrm = _height_to_normal(h, strength=2.8)
    return _save_pbr_set(tex_dir, "shirt_02_button_down", alb, nrm, rgh)


# =====================================================================
# 3. PULLOVER FLEECE HOODIE (HEATHERED FOREST-CHARCOAL BRUSHED FLEECE)
# =====================================================================
def generate_shirt_03_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)
    rng = np.random.default_rng(303)
    n_lo = rng.normal(0.0, 1.0, (size // 4, size // 4)).astype(np.float32)
    n_lo = np.repeat(np.repeat(n_lo, 4, axis=0), 4, axis=1)
    n_hi = rng.normal(0.0, 1.0, (size // 2, size // 2)).astype(np.float32)
    n_hi = np.repeat(np.repeat(n_hi, 2, axis=0), 2, axis=1)

    # Heavyweight brushed French-terry fleece texture (plush soft grain + fine heather marl!)
    marl = 0.55 * n_lo + 0.45 * n_hi
    fleece_wave = np.sin(u * 2.0 * np.pi * 140.0 + 0.8 * n_lo) * np.cos(v * 2.0 * np.pi * 150.0)
    h = 0.55 * fleece_wave + 0.45 * np.clip(marl, -2.0, 2.0) * 0.45

    # Rich stylish forest-olive / charcoal-heather fleece
    m_col = np.clip(marl, -2.0, 2.0) * 0.016
    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[:, :, 0] = 0.205 + m_col * 0.90
    alb[:, :, 1] = 0.258 + m_col * 1.00
    alb[:, :, 2] = 0.222 + m_col * 0.92

    # Thick athletic 2x2 ribbed waist hem & wrist cuff band (u < 0.51, v >= 0.79)
    rib_m = (u < 0.51) & (v >= 0.79)
    rib = np.sin(u * 2.0 * np.pi * 125.0)
    rib2 = np.sin(u * 2.0 * np.pi * 250.0)
    h = np.where(rib_m, 2.10 * rib + 0.55 * rib2, h)
    for c in range(3):
        alb[:, :, c] = np.where(rib_m, alb[:, :, c] * (0.86 + 0.10 * rib), alb[:, :, c])

    # Kangaroo muff pocket (u in 0.52..0.80, v >= 0.79): twin-needle seam stitching + subtle edge AO
    pkt_m = (u >= 0.52) & (u < 0.80) & (v >= 0.79)
    st_pkt = (
        _stitch_line_mask(v, 0.968, 0.0018, u, 120.0)
        + _stitch_line_mask(v, 0.958, 0.0018, u, 120.0)
        + _stitch_line_mask(u, 0.550, 0.0018, v, 120.0)
        + _stitch_line_mask(u, 0.770, 0.0018, v, 120.0)
        + _stitch_line_mask(v, 0.832, 0.0018, u, 120.0)
    ) * pkt_m
    alb *= (1.0 - 0.16 * np.clip(st_pkt, 0.0, 1.0)[:, :, None])
    h += 0.95 * np.clip(st_pkt, 0.0, 1.0)

    rgh = np.clip(0.86 - 0.04 * np.where(rib_m, rib, fleece_wave), 0.76, 0.94)

    # Split hardware island: braided warm cream cotton drawstring cord (u in 0.80..0.90) + metallic silver grommets/aglets (u >= 0.90)!
    cord_m = (u >= 0.80) & (u < 0.90) & (v >= 0.79)
    braid = 0.5 + 0.5 * np.sin((u + v) * 2.0 * np.pi * 160.0) * np.sin((u - v) * 2.0 * np.pi * 160.0)
    cord_rgb = (0.88, 0.86, 0.80)
    for c in range(3):
        alb[:, :, c] = np.where(cord_m, cord_rgb[c] * (0.90 + 0.10 * braid), alb[:, :, c])
    h = np.where(cord_m, 1.10 * (braid - 0.5), h)
    rgh = np.where(cord_m, 0.78, rgh)

    met_m = (u >= 0.90) & (v >= 0.79)
    du_m = (u - 0.95) / 0.045
    dv_m = (v - 0.895) / 0.085
    rr_m = np.sqrt(du_m * du_m + dv_m * dv_m)
    # Brushed gunmetal-chrome eyelet ring with dark center bore for crisp grommets & bright aglets
    grom_ring = 0.86 + 0.14 * np.cos(np.clip(rr_m, 0.0, 1.2) * np.pi)
    for c, mc in enumerate((0.76, 0.79, 0.82)):
        alb[:, :, c] = np.where(met_m, mc * grom_ring, alb[:, :, c])
    h = np.where(met_m, 0.40 * np.cos(np.clip(rr_m, 0.0, 1.2) * np.pi), h)
    rgh = np.where(met_m, 0.22, rgh)

    nrm = _height_to_normal(h, strength=2.9)
    return _save_pbr_set(tex_dir, "shirt_03_hoodie", alb, nrm, rgh)


# =====================================================================
# 4. ROLLED-SLEEVE PLAID FLANNEL (CRIMSON & NAVY TARTAN BRUSHED TWILL)
# =====================================================================
def generate_shirt_04_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)

    # Authentic tartan plaid pattern tiled cleanly across torso, sleeves, collar, pockets & cuffs!
    # Scale plaid cleanly so squares look crisp & proportional on character torso (~4.5cm repeat)
    pu = (u * 14.0) % 1.0
    pv = (v * 14.0) % 1.0

    # Deep crimson base (#7A1B20), dark charcoal-navy broad bands (#162030), forest accent, fine cream overcheck!
    navy_u = _smoothstep(0.16, 0.20, pu) * (1.0 - _smoothstep(0.46, 0.50, pu))
    navy_v = _smoothstep(0.16, 0.20, pv) * (1.0 - _smoothstep(0.46, 0.50, pv))
    thin_dark_u = _smoothstep(0.68, 0.70, pu) * (1.0 - _smoothstep(0.76, 0.78, pu))
    thin_dark_v = _smoothstep(0.68, 0.70, pv) * (1.0 - _smoothstep(0.76, 0.78, pv))
    cream_u = _smoothstep(0.315, 0.325, pu) * (1.0 - _smoothstep(0.340, 0.350, pu))
    cream_v = _smoothstep(0.315, 0.325, pv) * (1.0 - _smoothstep(0.340, 0.350, pv))
    gold_u = _smoothstep(0.86, 0.87, pu) * (1.0 - _smoothstep(0.885, 0.895, pu))
    gold_v = _smoothstep(0.86, 0.87, pv) * (1.0 - _smoothstep(0.885, 0.895, pv))

    # Diagonal 45-deg flannel twill weave (true tartan yarn crossing: warp vs weft blends 50/50!)
    twill = np.sin((u + v) * 2.0 * np.pi * 240.0)
    yarn = 0.5 + 0.5 * np.clip(twill, -1.0, 1.0)

    c_red = np.array([0.52, 0.105, 0.125], dtype=np.float32)
    c_navy = np.array([0.095, 0.135, 0.215], dtype=np.float32)
    c_char = np.array([0.070, 0.082, 0.115], dtype=np.float32)
    c_cream = np.array([0.84, 0.79, 0.70], dtype=np.float32)
    c_gold = np.array([0.74, 0.54, 0.22], dtype=np.float32)

    # Warp color (vertical stripes along pu) and Weft color (horizontal stripes along pv)
    warp_c = c_red[None, None, :] * np.ones((size, size, 1), dtype=np.float32)
    warp_c = warp_c * (1.0 - navy_u[:, :, None]) + c_navy * navy_u[:, :, None]
    warp_c = warp_c * (1.0 - thin_dark_u[:, :, None]) + c_char * thin_dark_u[:, :, None]
    warp_c = warp_c * (1.0 - cream_u[:, :, None]) + c_cream * cream_u[:, :, None]
    warp_c = warp_c * (1.0 - gold_u[:, :, None]) + c_gold * gold_u[:, :, None]

    weft_c = c_red[None, None, :] * np.ones((size, size, 1), dtype=np.float32)
    weft_c = weft_c * (1.0 - navy_v[:, :, None]) + c_navy * navy_v[:, :, None]
    weft_c = weft_c * (1.0 - thin_dark_v[:, :, None]) + c_char * thin_dark_v[:, :, None]
    weft_c = weft_c * (1.0 - cream_v[:, :, None]) + c_cream * cream_v[:, :, None]
    weft_c = weft_c * (1.0 - gold_v[:, :, None]) + c_gold * gold_v[:, :, None]

    alb = warp_c * (0.42 + 0.16 * yarn[:, :, None]) + weft_c * (0.58 - 0.16 * yarn[:, :, None])

    # Soft brushed twill flannel micro-height
    nap = np.sin(u * 2.0 * np.pi * 170.0 - v * 2.0 * np.pi * 140.0)
    h = 0.65 * twill + 0.35 * nap

    # Crisp edge topstitching on pockets, flaps, placket & rolled cuffs (u in 0.52..0.80, v >= 0.79)
    det_m = (u >= 0.52) & (u < 0.80) & (v >= 0.79)
    st_det = (
        _stitch_line_mask(u, 0.550, 0.0017, v, 130.0)
        + _stitch_line_mask(u, 0.635, 0.0017, v, 130.0)
        + _stitch_line_mask(u, 0.662, 0.0017, v, 130.0)
        + _stitch_line_mask(u, 0.778, 0.0017, v, 130.0)
        + _stitch_line_mask(v, 0.835, 0.0017, u, 130.0)
        + _stitch_line_mask(v, 0.962, 0.0017, u, 130.0)
    ) * det_m
    st_tot = np.clip(st_det, 0.0, 1.0)
    alb = alb * (1.0 - 0.25 * st_tot[:, :, None]) + c_cream * (0.22 * st_tot[:, :, None])
    h += 0.95 * st_tot

    rgh = np.clip(0.84 - 0.04 * twill, 0.75, 0.92)
    # Dark polished walnut/horn workshirt buttons on hardware UV island!
    alb, h, rgh = _apply_region_hardware(alb, h, rgh, u, v, (0.20, 0.13, 0.09), btn_rough=0.32)
    nrm = _height_to_normal(h, strength=2.8)
    return _save_pbr_set(tex_dir, "shirt_04_flannel", alb, nrm, rgh)


# =====================================================================
# 5. RIBBED SLEEVELESS HENLEY (WARM OATMEAL 2x2 VERTICAL RIB KNIT)
# =====================================================================
def generate_shirt_05_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)
    rng = np.random.default_rng(505)
    nep = rng.normal(0.0, 1.0, (size // 2, size // 2)).astype(np.float32)
    nep = np.repeat(np.repeat(nep, 2, axis=0), 2, axis=1)

    # Cozy fine 2x2 vertical ribbed cotton knit (distinct tactile vertical channels + knit loops!)
    rib_main = np.sin(u * 2.0 * np.pi * 110.0)
    rib_sub = np.sin(u * 2.0 * np.pi * 220.0)
    knit_v = np.sin(v * 2.0 * np.pi * 240.0 + 0.6 * rib_main)
    h = 1.15 * rib_main + 0.35 * rib_sub + 0.30 * knit_v

    # Warm natural oatmeal-cream cotton knit with subtle organic cotton flecks & rib valley AO
    rib_ao = 0.935 + 0.065 * rib_main
    fleck = np.clip(nep, -2.0, 2.0) * 0.012
    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[:, :, 0] = (0.835 + fleck) * rib_ao
    alb[:, :, 1] = (0.785 + fleck * 0.95) * rib_ao
    alb[:, :, 2] = (0.705 + fleck * 0.85) * rib_ao

    # Crisp flat-woven Henley placket & bound neckline/armhole piping contrast
    det_m = (u >= 0.52) & (u < 0.80) & (v >= 0.79)
    trim_m = (u < 0.51) & (v >= 0.79)
    h = np.where(det_m, 0.35 * knit_v, h)
    for c in range(3):
        alb[:, :, c] = np.where(det_m, alb[:, :, c] * 0.94, alb[:, :, c])
        alb[:, :, c] = np.where(trim_m, alb[:, :, c] * 0.95, alb[:, :, c])

    st_pl = (
        _stitch_line_mask(u, 0.555, 0.0018, v, 130.0)
        + _stitch_line_mask(u, 0.705, 0.0018, v, 130.0)
        + _stitch_line_mask(v, 0.835, 0.0018, u, 130.0)
    ) * det_m
    alb *= (1.0 - 0.22 * np.clip(st_pl, 0.0, 1.0)[:, :, None])
    h += 0.90 * np.clip(st_pl, 0.0, 1.0)

    rgh = np.clip(0.82 - 0.05 * rib_main, 0.72, 0.90)
    # Warm rich amber-brown tortoiseshell Henley buttons!
    alb, h, rgh = _apply_region_hardware(alb, h, rgh, u, v, (0.34, 0.19, 0.09), btn_rough=0.26)
    nrm = _height_to_normal(h, strength=3.0)
    return _save_pbr_set(tex_dir, "shirt_05_henley", alb, nrm, rgh)


# =====================================================================
# GENERATE ALL 5 SHIRT PBR SETS & WIRE BLENDER MATERIALS
# =====================================================================
SHIRT_MAT_SPECS = [
    ("Cloth_Shirt_01_CrewTee",    "Shirt_01_CrewTee_PBR",    generate_shirt_01_textures, 0.20, 0.26),
    ("Cloth_Shirt_02_ButtonDown", "Shirt_02_ButtonDown_PBR", generate_shirt_02_textures, 0.22, 0.16),
    ("Cloth_Shirt_03_Hoodie",     "Shirt_03_Hoodie_PBR",     generate_shirt_03_textures, 0.24, 0.34),
    ("Cloth_Shirt_04_Flannel",    "Shirt_04_Flannel_PBR",    generate_shirt_04_textures, 0.24, 0.30),
    ("Cloth_Shirt_05_Henley",     "Shirt_05_Henley_PBR",     generate_shirt_05_textures, 0.26, 0.28),
]


def _load_img(path, colorspace="sRGB"):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def setup_shirt_pbr_materials(shirts, tex_dir, size=1024):
    """Generate all 5 shirt 1K PBR texture sets and assign Principled BSDF materials."""
    if shirts is None:
        return {}
    out_tex = {}
    for mesh_name, mat_name, gen_fn, nrm_str, sheen_w in SHIRT_MAT_SPECS:
        obj = shirts["by_name"].get(mesh_name)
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

    print(f"[pbr] Wired all {len(out_tex)} detailed shirt PBR materials!", flush=True)
    return out_tex
