"""Procedural 1024x1024 PBR material texture generator & Blender shader wiring for the 5 unified v2 footwear styles.

Each pair of footwear uses a single unified 1024x1024 PBR texture set (Albedo, Tangent Normal, Roughness)
following a shared clean UV atlas layout (1 draw call per footwear mesh in game engines!):
  - u:[0.01..0.51], v:[0.01..0.47] : Main Upper Shell / Ankle Shaft (u wraps perimeter heel->lat->toe->med->heel; v rises welt->collar)
  - u:[0.54..0.99], v:[0.01..0.22] : Midsole Sidewall / Foxing Tape / Stacked Heel / Storm Welt / Cork Rim
  - u:[0.54..0.75], v:[0.25..0.47] : Outsole Bottom Tread Pattern (rubber herringbone / commando lugs / dress sole)
  - u:[0.77..0.99], v:[0.25..0.47] : Footbed / Suede Insole (contoured taupe suede sandal insole or cushioned sockliner)
  - u:[0.01..0.16], v:[0.51..0.75] : Primary 3D Overlays / Toe Cap / Leather Straps / Penny Saddle
  - u:[0.18..0.33], v:[0.51..0.75] : Secondary 3D Overlays / Heel Counter / Accent Stripes / Strap Keepers
  - u:[0.36..0.49], v:[0.51..0.75] : Tongue & Eyestay Facing Panels
  - u:[0.51..0.63], v:[0.51..0.75] : Inner Collar Lining & Padded Ankle Bolster
  - u:[0.66..0.83], v:[0.51..0.75] : 3D Laces, Tied Bow & Heel Pull-Tabs
  - u:[0.86..0.99], v:[0.51..0.75] : Rigid Metallic Hardware (Eyelets, Speed-Hooks, Pin Buckles, Rivets, Aglets)
  - u:[0.01..0.32], v:[0.79..0.99] : Special Patch / Ankle Medallion / Tongue Crest
  - u:[0.35..0.65], v:[0.79..0.99] : Knurled Rubber Toe Bumper / Heel License-Plate Badge
  - u:[0.68..0.99], v:[0.79..0.99] : Commando Lug Teeth / Sandal Strap Tail Holes & Detail Trim

Generates 5 distinct high-craft footwear material suites:
  1. Cloth_Shoes_01_AthleticSneakers : Pearl-white/slate engineered mesh, cobalt-navy & coral accents, white EVA midsole, dark rubber tread
  2. Cloth_Shoes_02_LeatherLoafers   : Burnished oxblood-mahogany full-grain calfskin, espresso stacked heel & welt, warm tan leather lining
  3. Cloth_Shoes_03_LaceUpBoots      : Distressed dark walnut oil-tanned pebbled leather, amber welt stitch, antique brass hardware, black lug sole
  4. Cloth_Shoes_04_CanvasHighTops   : Deep charcoal-black 12oz duck canvas, cream stitching, vintage white rubber toe/foxing, brushed silver eyelets
  5. Cloth_Shoes_05_BuckleSandals    : Warm saddle-tan oiled veg-tan leather straps, natural granulated cork rim, taupe suede footbed, brass buckles
"""

import os
import bpy
import numpy as np
from PIL import Image


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _uv_grid(size=1024):
    """Return (u, v) in Blender UV convention: u=0..1 left->right, v=0..1 bottom->top."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = 1.0 - (yy / float(size))
    return u, v


def _height_to_normal(h, strength=3.0):
    """Convert 2D float heightmap (row=v_top->bot, col=u) to OpenGL/glTF tangent-space RGB normal map."""
    dh_du = np.gradient(h, axis=1) * strength
    dh_dv = np.gradient(h, axis=0) * strength
    nx = -dh_du
    ny = dh_dv
    nz = np.ones_like(nx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    return np.stack([nx / nlen * 0.5 + 0.5, ny / nlen * 0.5 + 0.5, nz / nlen * 0.5 + 0.5], axis=-1)


def _stitch_line_mask(coord, pos, width=0.0020, dash_coord=None, dash_freq=110.0):
    """Dashed topstitching line mask in UV space."""
    line = np.exp(-0.5 * ((coord - pos) / width) ** 2)
    if dash_coord is not None:
        dash = _smoothstep(-0.15, 0.25, np.sin(dash_coord * 2.0 * np.pi * dash_freq))
        return line * dash
    return line


def _tile_noise(rng, size, block):
    """Fast repeatable block-interpolated smooth noise in [-1, 1] without scipy."""
    g = rng.normal(0.0, 1.0, (size // block, size // block)).astype(np.float32)
    # Bilinear upsample via Pillow for smooth organic leather/cork grain!
    im = Image.fromarray(((np.clip(g, -2.5, 2.5) / 5.0 + 0.5) * 255.0).astype(np.uint8), "L")
    up = np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    return (up - 0.5) * 2.0


def _save_pbr_set(tex_dir, prefix, alb, nrm, rgh):
    os.makedirs(tex_dir, exist_ok=True)
    p_alb = os.path.join(tex_dir, f"{prefix}_albedo.png")
    p_nrm = os.path.join(tex_dir, f"{prefix}_normal.png")
    p_rgh = os.path.join(tex_dir, f"{prefix}_roughness.png")
    Image.fromarray((np.clip(alb, 0.0, 1.0) * 255.0).astype(np.uint8), "RGB").save(p_alb)
    Image.fromarray((np.clip(nrm, 0.0, 1.0) * 255.0).astype(np.uint8), "RGB").save(p_nrm)
    Image.fromarray((np.clip(rgh, 0.0, 1.0) * 255.0).astype(np.uint8), "L").save(p_rgh)
    print(f"[tex] Saved footwear PBR set {prefix}_* in {tex_dir}", flush=True)
    return dict(albedo=p_alb, normal=p_nrm, roughness=p_rgh)


def _fill_box(arr, u, v, u0, v0, u1, v1, val):
    m = (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1)
    if arr.ndim == 3:
        for c in range(3):
            arr[:, :, c] = np.where(m, val[c], arr[:, :, c])
    else:
        arr = np.where(m, val, arr)
    return arr, m


def _paint_metallic_island(alb, h, rgh, u, v, rgb, rough=0.24, brushed_freq=180.0):
    """Paint brushed metallic hardware island at u:[0.85..1.00], v:[0.49..0.77]."""
    m = (u >= 0.85) & (v >= 0.49) & (v <= 0.77)
    brush = np.sin(u * 2.0 * np.pi * brushed_freq + 0.4 * np.sin(v * 2.0 * np.pi * 40.0))
    # Subtle bevel sheen across island center
    du = (u - 0.925) / 0.075
    dv = (v - 0.630) / 0.140
    spec_grad = 1.0 + 0.14 * np.cos(du * np.pi * 0.8) * np.cos(dv * np.pi * 0.7) + 0.05 * brush
    for c in range(3):
        alb[:, :, c] = np.where(m, np.clip(rgb[c] * spec_grad, 0.0, 1.0), alb[:, :, c])
    h = np.where(m, 0.35 * brush, h)
    rgh = np.where(m, np.clip(rough + 0.04 * brush, 0.15, 0.45), rgh)
    return alb, h, rgh


# =====================================================================
# 1. ATHLETIC RUNNING SNEAKERS (PEARL-WHITE MESH + COBALT-NAVY + CORAL)
# =====================================================================
def generate_shoes_01_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)
    rng = np.random.default_rng(2101)
    n_med = _tile_noise(rng, size, 8)
    n_fine = _tile_noise(rng, size, 2)

    # Engineered athletic honeycomb knit mesh across main upper
    hx = np.sin(u * 2.0 * np.pi * 150.0)
    hy = np.sin(v * 2.0 * np.pi * 175.0)
    hx2 = np.sin((u + 0.0033) * 2.0 * np.pi * 150.0)
    hy2 = np.sin((v + 0.0029) * 2.0 * np.pi * 175.0)
    mesh_pores = np.clip(np.maximum(hx * hy, hx2 * hy2), 0.0, 1.0)
    mesh_h = 0.65 * (1.0 - mesh_pores) + 0.15 * n_fine

    # Pearl-white / cool mist-grey engineered knit upper with subtle slate heel fade
    alb = np.zeros((size, size, 3), dtype=np.float32)
    heel_grad = np.exp(-0.5 * ((u - 0.01) / 0.09) ** 2) + np.exp(-0.5 * ((u - 0.51) / 0.09) ** 2)
    toe_vent = np.exp(-0.5 * ((u - 0.26) / 0.10) ** 2) * _smoothstep(0.05, 0.25, v) * (1.0 - _smoothstep(0.32, 0.44, v))
    base_shade = 1.0 - 0.08 * mesh_pores - 0.06 * np.clip(heel_grad, 0.0, 1.0) + 0.02 * n_med
    alb[:, :, 0] = np.clip(0.86 * base_shade - 0.03 * toe_vent, 0.0, 1.0)
    alb[:, :, 1] = np.clip(0.88 * base_shade - 0.02 * toe_vent, 0.0, 1.0)
    alb[:, :, 2] = np.clip(0.91 * base_shade - 0.01 * toe_vent, 0.0, 1.0)
    h = mesh_h.copy()
    rgh = np.full((size, size), 0.78, dtype=np.float32) + 0.06 * mesh_pores

    # Crisp collar seam & subtle mudguard welded overlay line along lower upper
    m_up = (u <= 0.525) & (v <= 0.49)
    mud_m = m_up & (v < 0.115)
    for c, col_c in enumerate((0.74, 0.77, 0.82)):
        alb[:, :, c] = np.where(mud_m, col_c + 0.015 * n_fine, alb[:, :, c])
    rgh = np.where(mud_m, 0.56, rgh)
    h = np.where(mud_m, 0.22 * n_fine + 0.45 * _smoothstep(0.102, 0.115, v), h)
    # Subtle navy collar piping near top edge of upper
    pip_m = m_up & (v > 0.425)
    for c, col_c in enumerate((0.12, 0.20, 0.38)):
        alb[:, :, c] = np.where(pip_m, col_c + 0.015 * mesh_pores, alb[:, :, c])
    rgh = np.where(pip_m, 0.74, rgh)

    # Island 2A: Sculpted EVA Midsole Sidewall (u:0.53..1.00, v:0.00..0.24)
    # Bottom strip v<0.068: dark charcoal rubber outsole; v>=0.068: matte-white sculpted EVA foam with dynamic rib grooves + coral heel accent!
    m_ms = (u >= 0.53) & (v <= 0.24)
    m_out_edge = m_ms & (v < 0.068)
    m_eva = m_ms & (v >= 0.068)
    eva_rib = np.sin(u * 2.0 * np.pi * 65.0) * np.exp(-0.5 * ((v - 0.13) / 0.035) ** 2)
    eva_groove = np.exp(-0.5 * ((v - 0.155) / 0.009) ** 2)
    eva_speck = (rng.random((size, size)) > 0.988).astype(np.float32) * 0.22
    for c, col_c in enumerate((0.94, 0.95, 0.96)):
        alb[:, :, c] = np.where(m_eva, np.clip(col_c - 0.05 * eva_groove - 0.025 * eva_rib - eva_speck, 0.0, 1.0), alb[:, :, c])
    # Dynamic coral-orange heel cushion wedge insert along midsole heel (u near 0.54..0.64 and 0.88..0.99)
    coral_heel = m_eva & ((u < 0.64) | (u > 0.88)) & (v >= 0.095) & (v <= 0.155)
    for c, col_c in enumerate((0.90, 0.34, 0.22)):
        alb[:, :, c] = np.where(coral_heel, col_c + 0.02 * n_fine, alb[:, :, c])
    # Charcoal traction outsole edge
    for c, col_c in enumerate((0.15, 0.17, 0.20)):
        alb[:, :, c] = np.where(m_out_edge, col_c + 0.02 * n_fine, alb[:, :, c])
    h = np.where(m_eva, -0.55 * eva_groove + 0.25 * eva_rib + 0.10 * n_fine, h)
    h = np.where(m_out_edge, 0.45 * np.sin(u * 2.0 * np.pi * 95.0) + 0.15 * n_fine, h)
    rgh = np.where(m_eva, 0.62, rgh)
    rgh = np.where(m_out_edge, 0.84, rgh)

    # Island 2B: Outsole Bottom Tread (u:0.53..0.76, v:0.24..0.49) & Sockliner (u:0.76..1.00, v:0.24..0.49)
    m_tr = (u >= 0.53) & (u <= 0.76) & (v >= 0.24) & (v <= 0.49)
    chev = np.sin((v * 85.0 + np.abs((u - 0.645) * 45.0)) * 2.0 * np.pi)
    tread_col = 0.14 + 0.04 * _smoothstep(-0.2, 0.2, chev)
    # Coral rubber forefoot flex pods in tread
    pod = m_tr & (np.abs(u - 0.645) < 0.065) & (v > 0.33) & (v < 0.42) & (chev > 0.1)
    for c in range(3):
        alb[:, :, c] = np.where(m_tr, tread_col, alb[:, :, c])
    for c, col_c in enumerate((0.88, 0.34, 0.22)):
        alb[:, :, c] = np.where(pod, col_c, alb[:, :, c])
    h = np.where(m_tr, 0.90 * _smoothstep(-0.25, 0.25, chev), h)
    rgh = np.where(m_tr, 0.86, rgh)

    m_in = (u > 0.76) & (v >= 0.24) & (v <= 0.49)
    for c, col_c in enumerate((0.14, 0.22, 0.40)):
        alb[:, :, c] = np.where(m_in, col_c + 0.02 * mesh_pores, alb[:, :, c])
    rgh = np.where(m_in, 0.82, rgh)

    # Island 3A: Primary Overlay (u:0.00..0.17, v:0.49..0.77) -> Deep Cobalt-Navy TPU Saddle & Speed Overlay
    m_ov1 = (u <= 0.17) & (v >= 0.49) & (v <= 0.77)
    st_ov = _stitch_line_mask(u, 0.022, 0.0018, v, 90.0) + _stitch_line_mask(u, 0.148, 0.0018, v, 90.0)
    for c, col_c in enumerate((0.11, 0.21, 0.44)):
        alb[:, :, c] = np.where(m_ov1, np.clip(col_c + 0.025 * n_med + 0.35 * st_ov, 0.0, 1.0), alb[:, :, c])
    h = np.where(m_ov1, 0.18 * n_fine + 0.50 * st_ov, h)
    rgh = np.where(m_ov1, 0.42, rgh)

    # Island 3B: Secondary Overlay (u:0.17..0.34, v:0.49..0.77) -> Vibrant Coral-Orange Heel Stabilizer & Speed Stripe!
    m_ov2 = (u > 0.17) & (u <= 0.34) & (v >= 0.49) & (v <= 0.77)
    rib_h = np.sin(v * 2.0 * np.pi * 120.0) * 0.25
    for c, col_c in enumerate((0.91, 0.33, 0.20)):
        alb[:, :, c] = np.where(m_ov2, np.clip(col_c + 0.02 * n_med, 0.0, 1.0), alb[:, :, c])
    h = np.where(m_ov2, rib_h + 0.15 * n_fine, h)
    rgh = np.where(m_ov2, 0.38, rgh)

    # Island 4A: Tongue & Eyestays (u:0.35..0.50, v:0.49..0.77) -> Cool Slate-White Knit + Navy Top Tag
    m_tg = (u >= 0.35) & (u <= 0.50) & (v >= 0.49) & (v <= 0.77)
    for c, col_c in enumerate((0.80, 0.83, 0.87)):
        alb[:, :, c] = np.where(m_tg, np.clip(col_c - 0.07 * mesh_pores, 0.0, 1.0), alb[:, :, c])
    tag_m = m_tg & (v > 0.69) & (u > 0.385) & (u < 0.465)
    for c, col_c in enumerate((0.11, 0.21, 0.44)):
        alb[:, :, c] = np.where(tag_m, col_c, alb[:, :, c])
    tag_bar = tag_m & (np.abs(v - 0.72) < 0.008) & (u > 0.40) & (u < 0.45)
    for c, col_c in enumerate((0.92, 0.35, 0.22)):
        alb[:, :, c] = np.where(tag_bar, col_c, alb[:, :, c])
    h = np.where(m_tg, mesh_h * 0.85, h)
    rgh = np.where(m_tg, 0.76, rgh)

    # Island 4B: Inner Collar Lining (u:0.50..0.64, v:0.49..0.77) -> Plush Dark Navy Athletic Collar Mesh
    m_lin = (u > 0.50) & (u <= 0.64) & (v >= 0.49) & (v <= 0.77)
    for c, col_c in enumerate((0.10, 0.16, 0.30)):
        alb[:, :, c] = np.where(m_lin, col_c * (0.90 + 0.10 * (1.0 - mesh_pores)), alb[:, :, c])
    h = np.where(m_lin, mesh_h * 0.75, h)
    rgh = np.where(m_lin, 0.84, rgh)

    # Island 5: Crisp White Flat Woven Athletic Laces + Pull-Tab (u:0.65..0.85, v:0.49..0.77)
    m_lc = (u > 0.64) & (u < 0.85) & (v >= 0.49) & (v <= 0.77)
    lace_w = np.sin((u + v) * 2.0 * np.pi * 240.0) * np.sin((u - v) * 2.0 * np.pi * 240.0)
    for c, col_c in enumerate((0.95, 0.96, 0.97)):
        alb[:, :, c] = np.where(m_lc, np.clip(col_c + 0.03 * lace_w, 0.0, 1.0), alb[:, :, c])
    h = np.where(m_lc, 0.45 * lace_w, h)
    rgh = np.where(m_lc, 0.78, rgh)

    # Island 6: Brushed Satin Silver/Gunmetal Aglets & Hardware
    alb, h, rgh = _paint_metallic_island(alb, h, rgh, u, v, (0.76, 0.79, 0.84), rough=0.25)

    # Island 7: Accent Zone (u:0.00..1.00, v:0.78..1.00) -> Navy/Coral woven pull-tab & toe bumper guard
    m_acc = (v >= 0.78)
    for c, col_c in enumerate((0.15, 0.18, 0.22)):
        alb[:, :, c] = np.where(m_acc, col_c + 0.02 * n_fine, alb[:, :, c])
    pull_m = m_acc & (u < 0.34)
    stripe_p = pull_m & (np.abs(u - 0.17) < 0.04)
    for c, col_c in enumerate((0.12, 0.21, 0.44)):
        alb[:, :, c] = np.where(pull_m, col_c, alb[:, :, c])
    for c, col_c in enumerate((0.91, 0.34, 0.21)):
        alb[:, :, c] = np.where(stripe_p, col_c, alb[:, :, c])
    h = np.where(m_acc, 0.25 * n_fine, h)
    rgh = np.where(m_acc, 0.72, rgh)

    nrm = _height_to_normal(h, strength=2.8)
    return _save_pbr_set(tex_dir, "shoes_01_athletic_sneakers", alb, nrm, rgh)


# =====================================================================
# 2. CLASSIC PENNY LOAFERS (BURNISHED OXBLOOD-MAHOGANY CALFSKIN LEATHER)
# =====================================================================
def generate_shoes_02_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)
    rng = np.random.default_rng(2102)
    n_lo = _tile_noise(rng, size, 16)
    n_med = _tile_noise(rng, size, 6)
    n_fine = _tile_noise(rng, size, 2)

    # Fine full-grain Italian calfskin leather micro-grain + warm hand-burnished patina
    leather_h = 0.28 * n_fine + 0.16 * n_med + 0.08 * n_lo
    # Rich burnished oxblood-mahogany (deepest at toe tip u~0.26 & heel u~0.01/0.51, warm chestnut sheen across vamp!)
    toe_burn = np.exp(-0.5 * ((u - 0.26) / 0.065) ** 2) * (1.0 - _smoothstep(0.10, 0.30, v))
    heel_burn = (np.exp(-0.5 * ((u - 0.01) / 0.055) ** 2) + np.exp(-0.5 * ((u - 0.51) / 0.055) ** 2)) * (1.0 - _smoothstep(0.18, 0.36, v))
    burn = np.clip(toe_burn * 0.70 + heel_burn * 0.55, 0.0, 0.75)
    patina = 1.0 - 0.28 * burn + 0.06 * n_lo + 0.025 * n_med

    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[:, :, 0] = np.clip(0.320 * patina, 0.0, 1.0)
    alb[:, :, 1] = np.clip(0.105 * patina, 0.0, 1.0)
    alb[:, :, 2] = np.clip(0.082 * patina, 0.0, 1.0)
    h = leather_h.copy()
    # Smooth polished satin calfskin roughness (glossier on burnished toe cap!)
    rgh = np.clip(0.36 - 0.08 * burn + 0.04 * n_med, 0.24, 0.48).astype(np.float32)

    # Crisp tonal hand-stitching along loafer collar rim (v~0.44) & lower welt crease (v~0.03)
    m_up = (u <= 0.525) & (v <= 0.49)
    st_col = _stitch_line_mask(v, 0.442, 0.0018, u, 130.0) * m_up
    for c, col_c in enumerate((0.46, 0.20, 0.14)):
        alb[:, :, c] = np.where(st_col > 0.1, alb[:, :, c] * (1.0 - 0.75 * st_col) + col_c * (0.75 * st_col), alb[:, :, c])
    h = h + 0.42 * st_col

    # Island 2A: Stacked Leather Heel & Goodyear Storm Welt Sidewall (u:0.53..1.00, v:0.00..0.24)
    m_ms = (u >= 0.53) & (v <= 0.24)
    # Authentic horizontal stacked leather heel layers!
    stack_bands = 0.5 + 0.5 * np.sin(v * 2.0 * np.pi * 125.0)
    m_rubber_tap = m_ms & (v < 0.048)
    m_welt_top = m_ms & (v >= 0.185)
    for c, col_c in enumerate((0.15, 0.075, 0.055)):
        alb[:, :, c] = np.where(m_ms, np.clip(col_c * (0.78 + 0.34 * stack_bands) + 0.015 * n_fine, 0.0, 1.0), alb[:, :, c])
    for c, col_c in enumerate((0.08, 0.07, 0.07)):
        alb[:, :, c] = np.where(m_rubber_tap, col_c + 0.01 * n_fine, alb[:, :, c])
    # Warm chestnut stitched Goodyear storm welt along top rim
    st_welt = _stitch_line_mask(v, 0.205, 0.0022, u, 135.0) * m_welt_top
    for c, col_c in enumerate((0.58, 0.36, 0.20)):
        alb[:, :, c] = np.where(st_welt > 0.1, alb[:, :, c] * (1.0 - 0.85 * st_welt) + col_c * (0.85 * st_welt), alb[:, :, c])
    h = np.where(m_ms, 0.28 * stack_bands + 0.55 * st_welt, h)
    rgh = np.where(m_ms, 0.42, rgh)
    rgh = np.where(m_rubber_tap, 0.72, rgh)

    # Island 2B: Dress Leather Outsole Bottom & Tan Insole
    m_tr = (u >= 0.53) & (u <= 0.76) & (v >= 0.24) & (v <= 0.49)
    for c, col_c in enumerate((0.18, 0.10, 0.07)):
        alb[:, :, c] = np.where(m_tr, col_c + 0.02 * n_med, alb[:, :, c])
    h = np.where(m_tr, 0.15 * n_med, h)
    rgh = np.where(m_tr, 0.54, rgh)

    m_in = (u > 0.76) & (v >= 0.24) & (v <= 0.49)
    for c, col_c in enumerate((0.68, 0.48, 0.30)):
        alb[:, :, c] = np.where(m_in, col_c + 0.02 * n_med, alb[:, :, c])
    rgh = np.where(m_in, 0.48, rgh)

    # Island 3A: Penny-Keeper Saddle Strap & Raised Hand-Stitched Apron Ridge (u:0.00..0.17, v:0.49..0.77)
    m_ov1 = (u <= 0.17) & (v >= 0.49) & (v <= 0.77)
    st_edge = (_stitch_line_mask(v, 0.525, 0.0020, u, 120.0) + _stitch_line_mask(v, 0.735, 0.0020, u, 120.0)) * m_ov1
    for c, col_c in enumerate((0.35, 0.115, 0.088)):
        alb[:, :, c] = np.where(m_ov1, np.clip(col_c * (0.95 + 0.08 * n_lo) + 0.22 * st_edge, 0.0, 1.0), alb[:, :, c])
    # Dark beveled interior of penny slot (centered at u=0.085, v=0.63)
    du_s = (u - 0.085) / 0.024
    dv_s = (v - 0.630) / 0.045
    diamond = np.abs(du_s) + np.abs(dv_s)
    slot_in = m_ov1 & (diamond < 0.75)
    slot_rim = m_ov1 & (np.abs(diamond - 0.85) < 0.16)
    for c, col_c in enumerate((0.12, 0.04, 0.03)):
        alb[:, :, c] = np.where(slot_in, col_c, alb[:, :, c])
    h = np.where(m_ov1, leather_h + 0.55 * st_edge - 0.85 * slot_in + 0.35 * slot_rim, h)
    rgh = np.where(m_ov1, 0.34, rgh)

    # Island 3B: Moccasin Hand-Stitched Apron Rim & Heel Backstay (u:0.17..0.34, v:0.49..0.77)
    m_ov2 = (u > 0.17) & (u <= 0.34) & (v >= 0.49) & (v <= 0.77)
    moc_st = _stitch_line_mask(v, 0.630, 0.0032, u, 85.0) * m_ov2
    for c, col_c in enumerate((0.30, 0.095, 0.075)):
        alb[:, :, c] = np.where(m_ov2, np.clip(col_c + 0.02 * n_med + 0.28 * moc_st, 0.0, 1.0), alb[:, :, c])
    h = np.where(m_ov2, leather_h + 0.75 * moc_st, h)
    rgh = np.where(m_ov2, 0.35, rgh)

    # Island 4A: Notched Loafer Tongue (u:0.35..0.50, v:0.49..0.77)
    m_tg = (u >= 0.35) & (u <= 0.50) & (v >= 0.49) & (v <= 0.77)
    for c, col_c in enumerate((0.33, 0.108, 0.084)):
        alb[:, :, c] = np.where(m_tg, np.clip(col_c * (0.96 + 0.06 * n_lo), 0.0, 1.0), alb[:, :, c])
    h = np.where(m_tg, leather_h, h)
    rgh = np.where(m_tg, 0.35, rgh)

    # Island 4B: Warm Tan Calfskin Interior Lining (u:0.50..0.64, v:0.49..0.77)
    m_lin = (u > 0.50) & (u <= 0.64) & (v >= 0.49) & (v <= 0.77)
    for c, col_c in enumerate((0.66, 0.46, 0.28)):
        alb[:, :, c] = np.where(m_lin, col_c + 0.02 * n_med, alb[:, :, c])
    h = np.where(m_lin, 0.18 * n_fine, h)
    rgh = np.where(m_lin, 0.48, rgh)

    # Island 5 & 6: Burnished Penny / Brass Keeper Accent
    m_lc = (u > 0.64) & (u < 0.85) & (v >= 0.49) & (v <= 0.77)
    for c, col_c in enumerate((0.30, 0.10, 0.08)):
        alb[:, :, c] = np.where(m_lc, col_c, alb[:, :, c])
    alb, h, rgh = _paint_metallic_island(alb, h, rgh, u, v, (0.76, 0.56, 0.28), rough=0.26)

    # Island 7: Welt / Heel Cap Detail
    m_acc = (v >= 0.78)
    for c, col_c in enumerate((0.18, 0.08, 0.06)):
        alb[:, :, c] = np.where(m_acc, col_c + 0.015 * n_fine, alb[:, :, c])
    rgh = np.where(m_acc, 0.44, rgh)

    nrm = _height_to_normal(h, strength=2.6)
    return _save_pbr_set(tex_dir, "shoes_02_leather_loafers", alb, nrm, rgh)


# =====================================================================
# 3. RUGGED LACE-UP WORK / COMBAT BOOTS (DISTRESSED WALNUT PEBBLED LEATHER)
# =====================================================================
def generate_shoes_03_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)
    rng = np.random.default_rng(2103)
    n_lo = _tile_noise(rng, size, 16)
    n_med = _tile_noise(rng, size, 4)
    n_fine = _tile_noise(rng, size, 2)

    # Authentic oil-tanned pebbled full-grain work-boot leather + natural ankle flex pull-up lighten
    pebble = np.sin(u * 2.0 * np.pi * 210.0 + 1.8 * n_med) * np.sin(v * 2.0 * np.pi * 210.0 + 1.8 * n_lo)
    leather_h = 0.42 * pebble + 0.35 * n_fine + 0.22 * n_med
    # Subtle warm oil-tanned pull-up distress across vamp & ankle flex
    pull_up = 0.5 + 0.5 * n_lo
    m_up = (u <= 0.525) & (v <= 0.49)

    # Authentic rounded cap-toe burnished zone centered on toe (u=0.26, v<0.185) & heel counter (u near 0.01/0.51, v<0.21)!
    du_toe = (u - 0.260) / 0.115
    cap_curve = 0.185 - 0.055 * (du_toe * du_toe)
    in_cap = m_up & (np.abs(u - 0.260) < 0.135) & (v < cap_curve)
    cap_st1 = _stitch_line_mask(v, cap_curve, 0.0020, u, 130.0) * m_up * (np.abs(u - 0.260) < 0.132)
    cap_st2 = _stitch_line_mask(v, cap_curve - 0.011, 0.0018, u, 130.0) * m_up * (np.abs(u - 0.260) < 0.128)

    du_h = np.minimum(np.abs(u - 0.012), np.abs(u - 0.508)) / 0.105
    hc_curve = 0.215 - 0.055 * (du_h * du_h)
    in_hc = m_up & (du_h < 1.15) & (v < hc_curve)
    hc_st = _stitch_line_mask(v, hc_curve, 0.0020, u, 125.0) * m_up * (du_h < 1.12)

    # Quarter curve & padded roll-top collar stitching!
    q_st1 = _stitch_line_mask(v, 0.265, 0.0017, u, 120.0) * m_up * (np.abs(u - 0.260) > 0.075)
    col_st = _stitch_line_mask(v, 0.435, 0.0019, u, 120.0) * m_up
    all_st = np.clip(cap_st1 + cap_st2 + hc_st + q_st1 + col_st, 0.0, 1.0)
    dark_zone = (in_cap | in_hc).astype(np.float32)

    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[:, :, 0] = np.clip((0.250 + 0.055 * pull_up + 0.02 * n_med) * (1.0 - 0.16 * dark_zone), 0.0, 1.0)
    alb[:, :, 1] = np.clip((0.145 + 0.038 * pull_up + 0.015 * n_med) * (1.0 - 0.18 * dark_zone), 0.0, 1.0)
    alb[:, :, 2] = np.clip((0.090 + 0.022 * pull_up + 0.010 * n_med) * (1.0 - 0.18 * dark_zone), 0.0, 1.0)
    # Dark Espresso padded top collar band on upper top (v > 0.435)
    m_pad_col = m_up & (v > 0.436)
    for c, col_c in enumerate((0.155, 0.092, 0.060)):
        alb[:, :, c] = np.where(m_pad_col, col_c + 0.015 * n_med, alb[:, :, c])
    for c, sc in enumerate((0.78, 0.56, 0.22)):
        alb[:, :, c] = alb[:, :, c] * (1.0 - 0.88 * all_st) + sc * (0.88 * all_st)
    h = leather_h + 0.65 * all_st + 0.22 * dark_zone
    rgh = np.clip(0.56 + 0.08 * n_lo - 0.05 * pebble - 0.08 * dark_zone, 0.40, 0.72).astype(np.float32)

    # Island 2A: Chunky Matte Black Commando Midsole + Iconic Amber-Stitched Storm Welt (u:0.53..1.00, v:0.00..0.24)
    m_ms = (u >= 0.53) & (v <= 0.24)
    m_welt = m_ms & (v >= 0.172)
    m_mid = m_ms & (v >= 0.125) & (v < 0.172)
    m_lug = m_ms & (v < 0.125)
    # Matte vulcanized black rubber outsole with vertical perimeter lug notches
    lug_wave = _smoothstep(-0.15, 0.15, np.sin(u * 2.0 * np.pi * 62.0))
    for c, col_c in enumerate((0.095, 0.095, 0.100)):
        alb[:, :, c] = np.where(m_lug, col_c * (0.82 + 0.22 * lug_wave) + 0.015 * n_fine, alb[:, :, c])
    # Warm mahogany stacked leather midsole strip right above rubber lugs
    for c, col_c in enumerate((0.26, 0.14, 0.08)):
        alb[:, :, c] = np.where(m_mid, col_c + 0.02 * n_med, alb[:, :, c])
    # Dark espresso Goodyear storm welt with bold amber-gold perimeter stitching!
    for c, col_c in enumerate((0.12, 0.08, 0.06)):
        alb[:, :, c] = np.where(m_welt, col_c + 0.015 * n_fine, alb[:, :, c])
    w_st = _stitch_line_mask(v, 0.198, 0.0028, u, 95.0) * m_welt
    for c, sc in enumerate((0.86, 0.62, 0.20)):
        alb[:, :, c] = np.where(w_st > 0.1, alb[:, :, c] * (1.0 - 0.92 * w_st) + sc * (0.92 * w_st), alb[:, :, c])
    h = np.where(m_lug, 0.85 * lug_wave + 0.15 * n_fine, h)
    h = np.where(m_mid, 0.22 * n_med, h)
    h = np.where(m_welt, 0.18 * n_fine + 0.72 * w_st, h)
    rgh = np.where(m_lug, 0.84, rgh)
    rgh = np.where(m_mid, 0.52, rgh)
    rgh = np.where(m_welt, 0.62, rgh)

    # Island 2B: Deep Commando Tread Bottom & Leather Insole
    m_tr = (u >= 0.53) & (u <= 0.76) & (v >= 0.24) & (v <= 0.49)
    cx_t = _smoothstep(-0.1, 0.1, np.sin(u * 2.0 * np.pi * 44.0)) * _smoothstep(-0.1, 0.1, np.sin(v * 2.0 * np.pi * 44.0))
    for c in range(3):
        alb[:, :, c] = np.where(m_tr, 0.085 + 0.035 * cx_t, alb[:, :, c])
    h = np.where(m_tr, 1.15 * cx_t, h)
    rgh = np.where(m_tr, 0.88, rgh)

    m_in = (u > 0.76) & (v >= 0.24) & (v <= 0.49)
    for c, col_c in enumerate((0.46, 0.30, 0.18)):
        alb[:, :, c] = np.where(m_in, col_c + 0.02 * n_med, alb[:, :, c])
    rgh = np.where(m_in, 0.60, rgh)

    # Island 3A: Reinforced Cap-Toe Overlay (slightly darker burnished oil-tan + double cap-toe stitch!)
    m_ov1 = (u <= 0.17) & (v >= 0.49) & (v <= 0.77)
    ct_st = (_stitch_line_mask(v, 0.728, 0.0020, u, 110.0) + _stitch_line_mask(v, 0.710, 0.0020, u, 110.0)) * m_ov1
    for c, col_c in enumerate((0.205, 0.115, 0.070)):
        alb[:, :, c] = np.where(m_ov1, np.clip(col_c * (0.94 + 0.12 * pull_up), 0.0, 1.0), alb[:, :, c])
    for c, sc in enumerate((0.78, 0.56, 0.22)):
        alb[:, :, c] = np.where(ct_st > 0.1, alb[:, :, c] * (1.0 - 0.85 * ct_st) + sc * (0.85 * ct_st), alb[:, :, c])
    h = np.where(m_ov1, leather_h + 0.60 * ct_st, h)
    rgh = np.where(m_ov1, 0.48, rgh)

    # Island 3B: Reinforced Heel Counter Overlay (u:0.17..0.34, v:0.49..0.77)
    m_ov2 = (u > 0.17) & (u <= 0.34) & (v >= 0.49) & (v <= 0.77)
    hc_st = _stitch_line_mask(v, 0.730, 0.0020, u, 110.0) * m_ov2
    for c, col_c in enumerate((0.220, 0.124, 0.075)):
        alb[:, :, c] = np.where(m_ov2, col_c * (0.95 + 0.10 * pull_up), alb[:, :, c])
    for c, sc in enumerate((0.78, 0.56, 0.22)):
        alb[:, :, c] = np.where(hc_st > 0.1, alb[:, :, c] * (1.0 - 0.85 * hc_st) + sc * (0.85 * hc_st), alb[:, :, c])
    h = np.where(m_ov2, leather_h + 0.55 * hc_st, h)
    rgh = np.where(m_ov2, 0.52, rgh)

    # Island 4A: Gusseted Boot Tongue & Eyestay Facings (u:0.35..0.50, v:0.49..0.77)
    m_tg = (u >= 0.35) & (u <= 0.50) & (v >= 0.49) & (v <= 0.77)
    for c, col_c in enumerate((0.215, 0.122, 0.074)):
        alb[:, :, c] = np.where(m_tg, col_c + 0.02 * n_med, alb[:, :, c])
    h = np.where(m_tg, leather_h * 0.90, h)
    rgh = np.where(m_tg, 0.58, rgh)

    # Island 4B: Padded Dark Espresso Collar Roll & Boot Lining (u:0.50..0.64, v:0.49..0.77)
    m_lin = (u > 0.50) & (u <= 0.64) & (v >= 0.49) & (v <= 0.77)
    for c, col_c in enumerate((0.155, 0.092, 0.060)):
        alb[:, :, c] = np.where(m_lin, col_c + 0.018 * n_med, alb[:, :, c])
    h = np.where(m_lin, 0.30 * pebble + 0.20 * n_fine, h)
    rgh = np.where(m_lin, 0.60, rgh)

    # Island 5: Iconic Gold-and-Brown Braided Round Work-Boot Laces & Pull-Loop (u:0.65..0.85, v:0.49..0.77)
    m_lc = (u > 0.64) & (u < 0.85) & (v >= 0.49) & (v <= 0.77)
    braid = np.sin((u * 1.4 + v) * 2.0 * np.pi * 130.0)
    is_gold = _smoothstep(-0.15, 0.15, braid)
    for c, (c0, c1) in enumerate(((0.22, 0.72), (0.12, 0.50), (0.06, 0.14))):
        alb[:, :, c] = np.where(m_lc, c0 * (1.0 - is_gold) + c1 * is_gold, alb[:, :, c])
    h = np.where(m_lc, 0.55 * braid, h)
    rgh = np.where(m_lc, 0.76, rgh)

    # Island 6: Brushed Antique Brass Eyelets & Speed-Hooks!
    alb, h, rgh = _paint_metallic_island(alb, h, rgh, u, v, (0.76, 0.58, 0.26), rough=0.26)

    # Island 7: Rugged Black Commando Perimeter Lugs & Heel Pull-Loop (u:0.00..1.00, v:0.78..1.00)
    m_acc = (v >= 0.78)
    for c, col_c in enumerate((0.095, 0.095, 0.100)):
        alb[:, :, c] = np.where(m_acc, col_c + 0.015 * n_fine, alb[:, :, c])
    # Woven amber-striped boot pull-loop at u<0.32
    m_pl = m_acc & (u < 0.32)
    for c, col_c in enumerate((0.12, 0.08, 0.06)):
        alb[:, :, c] = np.where(m_pl, col_c, alb[:, :, c])
    pl_str = m_pl & (np.abs(u - 0.16) < 0.045)
    for c, col_c in enumerate((0.78, 0.56, 0.20)):
        alb[:, :, c] = np.where(pl_str, col_c, alb[:, :, c])
    h = np.where(m_acc, 0.30 * n_fine, h)
    rgh = np.where(m_acc, 0.85, rgh)

    nrm = _height_to_normal(h, strength=3.2)
    return _save_pbr_set(tex_dir, "shoes_03_lace_up_boots", alb, nrm, rgh)


# =====================================================================
# 4. CLASSIC CANVAS HIGH-TOPS (CHARCOAL-BLACK 12OZ DUCK CANVAS + WHITE RUBBER)
# =====================================================================
def generate_shoes_04_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)
    rng = np.random.default_rng(2104)
    n_lo = _tile_noise(rng, size, 16)
    n_fine = _tile_noise(rng, size, 2)

    # Heavy 12oz plain-weave cotton duck canvas (crisp orthogonal basketweave!)
    warp = np.sin(u * 2.0 * np.pi * 225.0)
    weft = np.sin(v * 2.0 * np.pi * 225.0)
    canvas_h = 0.55 * (warp + weft) * 0.5 + 0.22 * n_fine + 0.10 * n_lo

    # Deep vintage charcoal-black canvas with crisp cream contrast double topstitching!
    alb = np.zeros((size, size, 3), dtype=np.float32)
    base_c = 0.135 + 0.018 * n_lo + 0.012 * warp
    alb[:, :, 0] = np.clip(base_c, 0.0, 1.0)
    alb[:, :, 1] = np.clip(base_c + 0.004, 0.0, 1.0)
    alb[:, :, 2] = np.clip(base_c + 0.010, 0.0, 1.0)
    h = canvas_h.copy()
    rgh = np.full((size, size), 0.82, dtype=np.float32) + 0.04 * n_fine

    # Iconic crisp cream-white canvas contrast stitching + authentic compact molded cream rubber shell toe cap!
    m_up = (u <= 0.525) & (v <= 0.49)
    du_toe = (u - 0.260) / 0.072
    toe_cap_edge = 0.165 - 0.115 * (du_toe * du_toe)
    in_shell_toe = m_up & (np.abs(u - 0.260) < 0.088) & (v < toe_cap_edge)
    toe_seam_ao = np.exp(-0.5 * ((v - toe_cap_edge) / 0.0050) ** 2) * m_up * (np.abs(u - 0.260) < 0.092)

    st_top = _stitch_line_mask(v, 0.452, 0.0018, u, 135.0) * m_up
    st_mid = (_stitch_line_mask(v, 0.175, 0.0016, u, 135.0) + _stitch_line_mask(v, 0.190, 0.0016, u, 135.0)) * m_up * (~in_shell_toe)
    st_all = np.clip(st_top + st_mid, 0.0, 1.0)
    for c, sc in enumerate((0.92, 0.90, 0.85)):
        alb[:, :, c] = alb[:, :, c] * (1.0 - 0.88 * st_all) + sc * (0.88 * st_all)
    # Apply glossy-satin cream rubber shell toe cap seamlessly over front toe dome!
    for c, col_c in enumerate((0.93, 0.91, 0.86)):
        alb[:, :, c] = np.where(in_shell_toe, col_c + 0.008 * n_fine, alb[:, :, c])
        alb[:, :, c] = np.clip(alb[:, :, c] * (1.0 - 0.28 * toe_seam_ao), 0.0, 1.0)
    h = np.where(in_shell_toe, 0.08 * n_fine + 0.55, h + 0.45 * st_all)
    rgh = np.where(in_shell_toe, 0.36, rgh)

    # Island 2A: Classic Vintage White Vulcanized Rubber Foxing Tape with Double Pinstripe! (u:0.53..1.00, v:0.00..0.24)
    m_ms = (u >= 0.53) & (v <= 0.24)
    for c, col_c in enumerate((0.93, 0.91, 0.86)):
        alb[:, :, c] = np.where(m_ms, col_c + 0.012 * n_fine, alb[:, :, c])
    # Bold upper charcoal-black foxing pinstripe (v~0.195) + crisp crimson lower pinstripe (v~0.095)!
    stripe_blk = m_ms & (np.abs(v - 0.192) < 0.010)
    stripe_red = m_ms & (np.abs(v - 0.088) < 0.007)
    sole_bot_r = m_ms & (v < 0.032)
    for c, col_c in enumerate((0.12, 0.13, 0.15)):
        alb[:, :, c] = np.where(stripe_blk, col_c, alb[:, :, c])
    for c, col_c in enumerate((0.76, 0.16, 0.18)):
        alb[:, :, c] = np.where(stripe_red, col_c, alb[:, :, c])
    for c, col_c in enumerate((0.46, 0.28, 0.18)):
        alb[:, :, c] = np.where(sole_bot_r, col_c, alb[:, :, c])
    h = np.where(m_ms, 0.10 * n_fine + 0.25 * _smoothstep(0.18, 0.21, v), h)
    rgh = np.where(m_ms, 0.46, rgh)

    # Island 2B: Gum-Brown Diamond Rubber Outsole Bottom & Cream Canvas Sockliner
    m_tr = (u >= 0.53) & (u <= 0.76) & (v >= 0.24) & (v <= 0.49)
    dia = np.sin((u + v) * 2.0 * np.pi * 65.0) * np.sin((u - v) * 2.0 * np.pi * 65.0)
    for c, col_c in enumerate((0.44, 0.26, 0.16)):
        alb[:, :, c] = np.where(m_tr, col_c * (0.88 + 0.22 * _smoothstep(-0.1, 0.1, dia)), alb[:, :, c])
    h = np.where(m_tr, 0.70 * dia, h)
    rgh = np.where(m_tr, 0.80, rgh)

    m_in = (u > 0.76) & (v >= 0.24) & (v <= 0.49)
    for c, col_c in enumerate((0.88, 0.85, 0.79)):
        alb[:, :, c] = np.where(m_in, col_c + 0.015 * warp, alb[:, :, c])
    rgh = np.where(m_in, 0.80, rgh)

    # Island 3A: Iconic Glossy-Satin Molded Cream Rubber Shell Toe Cap! (u:0.00..0.17, v:0.49..0.77)
    m_ov1 = (u <= 0.17) & (v >= 0.49) & (v <= 0.77)
    for c, col_c in enumerate((0.93, 0.91, 0.86)):
        alb[:, :, c] = np.where(m_ov1, col_c + 0.008 * n_fine, alb[:, :, c])
    h = np.where(m_ov1, 0.08 * n_fine, h)
    rgh = np.where(m_ov1, 0.36, rgh)

    # Island 3B: Heel Spine Canvas Tape Strip with Contrast Stitching (u:0.17..0.34, v:0.49..0.77)
    m_ov2 = (u > 0.17) & (u <= 0.34) & (v >= 0.49) & (v <= 0.77)
    sp_st = (_stitch_line_mask(u, 0.195, 0.0020, v, 120.0) + _stitch_line_mask(u, 0.315, 0.0020, v, 120.0)) * m_ov2
    for c, col_c in enumerate((0.15, 0.155, 0.165)):
        alb[:, :, c] = np.where(m_ov2, col_c + 0.012 * weft, alb[:, :, c])
    for c, sc in enumerate((0.92, 0.90, 0.85)):
        alb[:, :, c] = np.where(sp_st > 0.1, alb[:, :, c] * (1.0 - 0.85 * sp_st) + sc * (0.85 * sp_st), alb[:, :, c])
    h = np.where(m_ov2, canvas_h + 0.45 * sp_st, h)
    rgh = np.where(m_ov2, 0.82, rgh)

    # Island 4A: Charcoal Canvas Tongue & Stitched Eyestays (u:0.35..0.50, v:0.49..0.77)
    m_tg = (u >= 0.35) & (u <= 0.50) & (v >= 0.49) & (v <= 0.77)
    eye_st = (_stitch_line_mask(u, 0.368, 0.0018, v, 125.0) + _stitch_line_mask(u, 0.482, 0.0018, v, 125.0)) * m_tg
    for c, col_c in enumerate((0.14, 0.145, 0.155)):
        alb[:, :, c] = np.where(m_tg, col_c + 0.014 * warp, alb[:, :, c])
    for c, sc in enumerate((0.92, 0.90, 0.85)):
        alb[:, :, c] = np.where(eye_st > 0.1, alb[:, :, c] * (1.0 - 0.85 * eye_st) + sc * (0.85 * eye_st), alb[:, :, c])
    h = np.where(m_tg, canvas_h + 0.42 * eye_st, h)
    rgh = np.where(m_tg, 0.82, rgh)

    # Island 4B: Natural Unbleached Cream Canvas Interior Lining! (u:0.50..0.64, v:0.49..0.77)
    m_lin = (u > 0.50) & (u <= 0.64) & (v >= 0.49) & (v <= 0.77)
    for c, col_c in enumerate((0.88, 0.85, 0.78)):
        alb[:, :, c] = np.where(m_lin, col_c + 0.015 * weft, alb[:, :, c])
    h = np.where(m_lin, canvas_h * 0.8, h)
    rgh = np.where(m_lin, 0.84, rgh)

    # Island 5: Crisp Cream-White Flat Cotton High-Top Laces (u:0.65..0.85, v:0.49..0.77)
    m_lc = (u > 0.64) & (u < 0.85) & (v >= 0.49) & (v <= 0.77)
    lace_w = np.sin((u + v) * 2.0 * np.pi * 230.0) * np.sin((u - v) * 2.0 * np.pi * 230.0)
    for c, col_c in enumerate((0.95, 0.94, 0.90)):
        alb[:, :, c] = np.where(m_lc, np.clip(col_c + 0.025 * lace_w, 0.0, 1.0), alb[:, :, c])
    h = np.where(m_lc, 0.40 * lace_w, h)
    rgh = np.where(m_lc, 0.80, rgh)

    # Island 6: Bright Brushed Chrome/Silver Metal Eyelets!
    alb, h, rgh = _paint_metallic_island(alb, h, rgh, u, v, (0.84, 0.86, 0.90), rough=0.22)

    # Island 7A: Iconic Circular Medial Ankle Patch Medallion! (u:0.01..0.32, v:0.79..0.99)
    m_med = (u <= 0.33) & (v >= 0.78)
    du_m = (u - 0.165) / 0.125
    dv_m = (v - 0.890) / 0.088
    rr_m = np.sqrt(du_m * du_m + dv_m * dv_m)
    ang_m = np.arctan2(dv_m, du_m)
    # 5-point star inside crisp cream circle with navy outer ring!
    star_r = 0.28 + 0.22 * np.cos(5.0 * (ang_m - np.pi * 0.5))
    is_ring = m_med & (np.abs(rr_m - 0.78) < 0.08)
    is_star = m_med & (rr_m < star_r)
    for c, col_c in enumerate((0.93, 0.91, 0.86)):
        alb[:, :, c] = np.where(m_med, col_c, alb[:, :, c])
    for c, col_c in enumerate((0.14, 0.22, 0.42)):
        alb[:, :, c] = np.where(is_ring | is_star, col_c, alb[:, :, c])
    h = np.where(m_med, 0.25 * (is_ring.astype(np.float32) + is_star.astype(np.float32)), h)
    rgh = np.where(m_med, 0.55, rgh)

    # Island 7B: Diamond-Knurled Rubber Front Toe Bumper (u:0.34..0.66, v:0.78..1.00)
    m_bmp = (u > 0.33) & (u <= 0.66) & (v >= 0.78)
    knurl = np.sin((u + v) * 2.0 * np.pi * 115.0) * np.sin((u - v) * 2.0 * np.pi * 115.0)
    for c, col_c in enumerate((0.92, 0.90, 0.85)):
        alb[:, :, c] = np.where(m_bmp, col_c * (0.94 + 0.06 * knurl), alb[:, :, c])
    h = np.where(m_bmp, 0.85 * knurl, h)
    rgh = np.where(m_bmp, 0.54, rgh)

    # Island 7C: Iconic Rear Heel Rubber License-Plate Badge (u:0.67..1.00, v:0.78..1.00)
    m_lic = (u > 0.66) & (v >= 0.78)
    for c, col_c in enumerate((0.12, 0.13, 0.15)):
        alb[:, :, c] = np.where(m_lic, col_c, alb[:, :, c])
    lic_bar = m_lic & (u > 0.72) & (u < 0.94) & ((np.abs(v - 0.92) < 0.018) | (np.abs(v - 0.85) < 0.015))
    for c, col_c in enumerate((0.92, 0.90, 0.85)):
        alb[:, :, c] = np.where(lic_bar, col_c, alb[:, :, c])
    h = np.where(m_lic, 0.35 * lic_bar.astype(np.float32), h)
    rgh = np.where(m_lic, 0.52, rgh)

    nrm = _height_to_normal(h, strength=3.0)
    return _save_pbr_set(tex_dir, "shoes_04_canvas_high_tops", alb, nrm, rgh)


# =====================================================================
# 5. DOUBLE-BUCKLE CORK SANDALS (SADDLE-TAN VEG-TAN LEATHER + CORK + SUEDE)
# =====================================================================
def generate_shoes_05_textures(tex_dir, size=1024):
    u, v = _uv_grid(size)
    rng = np.random.default_rng(2105)
    n_lo = _tile_noise(rng, size, 16)
    n_med = _tile_noise(rng, size, 6)
    n_cork = _tile_noise(rng, size, 4)
    n_fine = _tile_noise(rng, size, 2)

    # Warm saddle-tan oiled vegetable-tanned full-grain leather base (used for Island 1 & straps)
    leather_h = 0.32 * n_fine + 0.22 * n_med + 0.10 * n_lo
    alb = np.zeros((size, size, 3), dtype=np.float32)
    alb[:, :, 0] = np.clip(0.55 + 0.055 * n_lo + 0.025 * n_med, 0.0, 1.0)
    alb[:, :, 1] = np.clip(0.32 + 0.038 * n_lo + 0.018 * n_med, 0.0, 1.0)
    alb[:, :, 2] = np.clip(0.16 + 0.022 * n_lo + 0.012 * n_med, 0.0, 1.0)
    h = leather_h.copy()
    rgh = np.clip(0.50 + 0.06 * n_med, 0.38, 0.64).astype(np.float32)

    # Island 2A: Natural Granulated Cork Footbed Rim + Dark Chocolate Ribbed EVA Tread (u:0.53..1.00, v:0.00..0.24)
    m_ms = (u >= 0.53) & (v <= 0.24)
    m_tread_side = m_ms & (v < 0.075)
    m_cork_wall = m_ms & (v >= 0.075)
    # Multi-tone natural granulated cork chips!
    cork_flakes = np.clip(0.5 + 0.5 * n_cork + 0.35 * n_fine, 0.0, 1.0)
    cork_dark = (n_cork < -0.35).astype(np.float32)
    alb[:, :, 0] = np.where(m_cork_wall, np.clip(0.60 + 0.14 * cork_flakes - 0.18 * cork_dark, 0.0, 1.0), alb[:, :, 0])
    alb[:, :, 1] = np.where(m_cork_wall, np.clip(0.42 + 0.11 * cork_flakes - 0.15 * cork_dark, 0.0, 1.0), alb[:, :, 1])
    alb[:, :, 2] = np.where(m_cork_wall, np.clip(0.24 + 0.07 * cork_flakes - 0.10 * cork_dark, 0.0, 1.0), alb[:, :, 2])
    # Dark chocolate-brown ribbed rubber outsole edge
    rib_s = _smoothstep(-0.15, 0.15, np.sin(u * 2.0 * np.pi * 88.0))
    for c, col_c in enumerate((0.15, 0.11, 0.085)):
        alb[:, :, c] = np.where(m_tread_side, col_c * (0.85 + 0.22 * rib_s), alb[:, :, c])
    h = np.where(m_cork_wall, 0.65 * n_cork + 0.35 * n_fine, h)
    h = np.where(m_tread_side, 0.70 * rib_s + 0.15 * n_fine, h)
    rgh = np.where(m_cork_wall, 0.84, rgh)
    rgh = np.where(m_tread_side, 0.86, rgh)

    # Island 2B-left: Dark Chocolate Traction Outsole Bottom (u:0.53..0.76, v:0.24..0.49)
    m_tr = (u >= 0.53) & (u <= 0.76) & (v >= 0.24) & (v <= 0.49)
    wave_t = _smoothstep(-0.1, 0.1, np.sin((v * 52.0 + 0.08 * np.sin(u * 2.0 * np.pi * 24.0)) * 2.0 * np.pi))
    for c, col_c in enumerate((0.14, 0.10, 0.08)):
        alb[:, :, c] = np.where(m_tr, col_c * (0.84 + 0.25 * wave_t), alb[:, :, c])
    h = np.where(m_tr, 0.85 * wave_t, h)
    rgh = np.where(m_tr, 0.86, rgh)

    # Island 2B-right: Plush Taupe Suede Anatomical Contoured Footbed Insole! (u:0.76..1.00, v:0.24..0.49)
    m_in = (u > 0.76) & (v >= 0.24) & (v <= 0.49)
    du_f = (u - 0.880) / 0.095
    dv_f = (v - 0.365) / 0.105
    # Subtle natural contoured footprint shading in suede (darker heel & forefoot cradle!)
    heel_cup = np.exp(-0.5 * ((du_f / 0.55) ** 2 + ((dv_f + 0.55) / 0.35) ** 2))
    ball_pad = np.exp(-0.5 * ((du_f / 0.68) ** 2 + ((dv_f - 0.35) / 0.42) ** 2))
    suede_sh = 1.0 - 0.12 * np.clip(heel_cup + ball_pad, 0.0, 1.0) + 0.04 * n_fine
    for c, col_c in enumerate((0.68, 0.57, 0.44)):
        alb[:, :, c] = np.where(m_in, np.clip(col_c * suede_sh, 0.0, 1.0), alb[:, :, c])
    h = np.where(m_in, 0.32 * n_fine + 0.15 * n_med, h)
    rgh = np.where(m_in, 0.90, rgh)

    # Island 3A: Sculpted Beveled Saddle-Tan Leather Straps with Dark Burnished Edges & Cream Saddle Stitching!
    m_ov1 = (u <= 0.17) & (v >= 0.49) & (v <= 0.77)
    edge_dark = np.clip(np.exp(-0.5 * ((v - 0.51) / 0.012) ** 2) + np.exp(-0.5 * ((v - 0.75) / 0.012) ** 2), 0.0, 1.0)
    st_s = (_stitch_line_mask(v, 0.532, 0.0020, u, 110.0) + _stitch_line_mask(v, 0.728, 0.0020, u, 110.0)) * m_ov1
    for c, col_c in enumerate((0.56, 0.32, 0.155)):
        base_s = col_c * (1.0 - 0.35 * edge_dark + 0.07 * n_lo)
        alb[:, :, c] = np.where(m_ov1, np.clip(base_s * (1.0 - 0.80 * st_s) + (0.86 if c == 0 else (0.78 if c == 1 else 0.64)) * (0.80 * st_s), 0.0, 1.0), alb[:, :, c])
    h = np.where(m_ov1, leather_h + 0.55 * st_s - 0.35 * edge_dark, h)
    rgh = np.where(m_ov1, 0.48, rgh)

    # Island 3B: Leather Strap Keepers & Heel Backstrap (slightly deeper chestnut accent!)
    m_ov2 = (u > 0.17) & (u <= 0.34) & (v >= 0.49) & (v <= 0.77)
    for c, col_c in enumerate((0.48, 0.27, 0.13)):
        alb[:, :, c] = np.where(m_ov2, np.clip(col_c * (0.96 + 0.08 * n_lo), 0.0, 1.0), alb[:, :, c])
    h = np.where(m_ov2, leather_h, h)
    rgh = np.where(m_ov2, 0.50, rgh)

    # Island 4B: Soft Warm Felt/Suede Strap Underside Lining (u:0.50..0.64, v:0.49..0.77)
    m_lin = (u > 0.50) & (u <= 0.64) & (v >= 0.49) & (v <= 0.77)
    for c, col_c in enumerate((0.58, 0.45, 0.33)):
        alb[:, :, c] = np.where(m_lin, col_c + 0.025 * n_fine, alb[:, :, c])
    h = np.where(m_lin, 0.35 * n_fine, h)
    rgh = np.where(m_lin, 0.88, rgh)

    # Island 6: Brushed Antique-Brass Pin Buckles & Heel Anchor Rivets!
    alb, h, rgh = _paint_metallic_island(alb, h, rgh, u, v, (0.78, 0.60, 0.28), rough=0.25)

    # Island 7C: Punched Adjustment Holes on Leather Strap Tails! (u:0.66..1.00, v:0.78..1.00)
    m_tail = (u >= 0.66) & (v >= 0.78)
    holes = np.zeros_like(u)
    for hu in (0.74, 0.80, 0.86, 0.92):
        holes += np.exp(-0.5 * (((u - hu) / 0.011) ** 2 + ((v - 0.89) / 0.014) ** 2))
    holes = np.clip(holes, 0.0, 1.0)
    for c, col_c in enumerate((0.54, 0.31, 0.15)):
        alb[:, :, c] = np.where(m_tail, np.clip(col_c * (1.0 - 0.72 * holes), 0.0, 1.0), alb[:, :, c])
    h = np.where(m_tail, leather_h - 1.10 * holes, h)
    rgh = np.where(m_tail, 0.50, rgh)

    nrm = _height_to_normal(h, strength=3.0)
    return _save_pbr_set(tex_dir, "shoes_05_buckle_sandals", alb, nrm, rgh)


# =====================================================================
# GENERATE ALL 5 FOOTWEAR PBR SETS & WIRE BLENDER MATERIALS
# =====================================================================
FOOTWEAR_MAT_SPECS = [
    ("Cloth_Shoes_01_AthleticSneakers", "Shoes_01_AthleticSneakers_PBR", generate_shoes_01_textures, 0.28, 0.18, 0.32),
    ("Cloth_Shoes_02_LeatherLoafers",   "Shoes_02_LeatherLoafers_PBR",   generate_shoes_02_textures, 0.24, 0.08, 0.44),
    ("Cloth_Shoes_03_LaceUpBoots",      "Shoes_03_LaceUpBoots_PBR",      generate_shoes_03_textures, 0.32, 0.10, 0.36),
    ("Cloth_Shoes_04_CanvasHighTops",   "Shoes_04_CanvasHighTops_PBR",   generate_shoes_04_textures, 0.28, 0.22, 0.30),
    ("Cloth_Shoes_05_BuckleSandals",    "Shoes_05_BuckleSandals_PBR",    generate_shoes_05_textures, 0.30, 0.16, 0.32),
]


def _load_img(path, colorspace="sRGB"):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def setup_footwear_pbr_materials(footwear, tex_dir, size=1024):
    """Generate all 5 footwear 1K PBR texture sets and assign Principled BSDF materials."""
    if footwear is None:
        return {}
    out_tex = {}
    for mesh_name, mat_name, gen_fn, nrm_str, sheen_w, spec_lvl in FOOTWEAR_MAT_SPECS:
        obj = footwear["by_name"].get(mesh_name)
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
            bsdf.inputs["Specular IOR Level"].default_value = spec_lvl

        obj.data.materials.clear()
        obj.data.materials.append(mat)

    print(f"[pbr] Wired all {len(out_tex)} detailed footwear PBR materials!", flush=True)
    return out_tex
