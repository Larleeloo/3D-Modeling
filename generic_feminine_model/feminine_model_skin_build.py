"""
Generate a realistic skin texture set for the feminine base model.

The stock map is essentially white with the face features painted on. This
rasterises object-space position / normal / ambient occlusion into UV space,
builds a skin tone from 3D noise (seam-free, unlike noise in UV space) plus
anatomical region masks, then multiplies the original map back over the top so
the painted eyes, brows and lips survive.

Outputs: <out>_basecolor.png, <out>_roughness.png, <out>_bump.png
"""

import bpy
import sys
import time
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ARM_NAME = "Armature.001"
MESH_NAME = "tripo_node_bae24199"
AUX = 2048          # position / normal / AO maps
FINAL = 4096        # output maps

argv = sys.argv[sys.argv.index("--") + 1:]
OUT = argv[0]


def log(*a):
    print("[skin]", *a, flush=True)


# ----------------------------------------------------------------- geometry
arm = bpy.data.objects[ARM_NAME]
mesh = bpy.data.objects[MESH_NAME]
me = mesh.data
me.calc_loop_triangles()

A = arm.matrix_world.inverted() @ mesh.matrix_world      # -> bone rest space
nA = A.to_3x3().inverted().transposed()

nv = len(me.vertices)
vco = np.empty((nv, 3), np.float64)
me.vertices.foreach_get("co", vco.ravel())
vco = np.array([A @ Vector(c) for c in vco])
vno = np.array([(nA @ v.normal).normalized() for v in me.vertices])

log("uv layers:", [(l.name, l.active, l.active_render) for l in me.uv_layers])
uvl = me.uv_layers.active.data
nt = len(me.loop_triangles)
tri_v = np.empty((nt, 3), np.int32)
tri_uv = np.empty((nt, 3, 2), np.float64)
for i, t in enumerate(me.loop_triangles):
    tri_v[i] = t.vertices
    for j, li in enumerate(t.loops):
        tri_uv[i, j] = uvl[li].uv
log(f"{nv} verts, {nt} triangles, bounds {vco.min(0).round(1)} .. {vco.max(0).round(1)}")

# ----------------------------------------------------------- vertex-space AO
t0 = time.time()
bvh = BVHTree.FromPolygons([tuple(c) for c in vco],
                           [tuple(t) for t in tri_v], all_triangles=True)
rng = np.random.default_rng(7)
NR = 48
dirs = rng.normal(size=(NR, 3))
dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
scale = float(np.abs(vco).max())

# the ray origin has to clear the neighbouring triangles or every vertex
# self-occludes; median edge length is the right yardstick, not a fixed epsilon
edges = np.linalg.norm(vco[tri_v[:, 0]] - vco[tri_v[:, 1]], axis=1)
eps = float(np.median(edges)) * 0.75
log(f"median edge {np.median(edges):.2f}, ray origin offset {eps:.2f}")

ao = np.ones(nv, np.float32)
for i in range(nv):
    n = Vector(vno[i])
    o = Vector(vco[i]) + n * eps
    hit = 0
    for d in dirs:
        dv = Vector(d)
        if dv.dot(n) < 0:
            dv = -dv
        dv = (dv + n * 0.35).normalized()
        if bvh.ray_cast(o, dv, scale * 0.30)[0] is not None:
            hit += 1
    ao[i] = 1.0 - hit / NR

# smooth out the sampling noise across the surface
adj = [[] for _ in range(nv)]
for t in tri_v:
    for a_, b_ in ((0, 1), (1, 2), (2, 0)):
        adj[t[a_]].append(t[b_])
        adj[t[b_]].append(t[a_])
for _ in range(3):
    ao = np.array([0.45 * ao[i] + 0.55 * (np.mean(ao[adj[i]]) if adj[i] else ao[i])
                   for i in range(nv)], np.float32)
ao = np.clip((ao - 0.15) / 0.85, 0.0, 1.0)
log(f"AO baked in {time.time()-t0:.1f}s, range {ao.min():.2f}..{ao.max():.2f}, mean {ao.mean():.2f}")

# ------------------------------------------------------------- rasterise UV
def rasterise(res, channels, vert_attr):
    """Scan-convert the UV triangles, interpolating per-vertex attributes."""
    buf = np.zeros((res, res, channels), np.float32)
    cov = np.zeros((res, res), bool)
    uvp = tri_uv * res
    for i in range(nt):
        p = uvp[i]
        x0 = max(int(np.floor(p[:, 0].min())) - 1, 0)
        x1 = min(int(np.ceil(p[:, 0].max())) + 1, res)
        y0 = max(int(np.floor(p[:, 1].min())) - 1, 0)
        y1 = min(int(np.ceil(p[:, 1].max())) + 1, res)
        if x1 <= x0 or y1 <= y0:
            continue
        xs = np.arange(x0, x1) + 0.5
        ys = np.arange(y0, y1) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        ax, ay = p[0]
        bx, by = p[1]
        cx, cy = p[2]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
        w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
        w2 = 1.0 - w0 - w1
        m = (w0 >= -0.002) & (w1 >= -0.002) & (w2 >= -0.002)
        if not m.any():
            continue
        va = vert_attr[tri_v[i]]
        val = (w0[m][:, None] * va[0] + w1[m][:, None] * va[1] + w2[m][:, None] * va[2])
        yy = gy[m].astype(np.int32)
        xx = gx[m].astype(np.int32)
        buf[yy, xx] = val
        cov[yy, xx] = True
    return buf, cov


t0 = time.time()
attr = np.concatenate([vco, vno, ao[:, None]], axis=1).astype(np.float32)
aux, cov = rasterise(AUX, 7, attr)
log(f"rasterised {AUX}^2 in {time.time()-t0:.1f}s, coverage {cov.mean()*100:.1f}%")

# flood the gutters so filtering never pulls in empty texels
def dilate(buf, cov, rounds=8):
    buf = buf.copy()
    cov = cov.copy()
    for _ in range(rounds):
        miss = ~cov
        if not miss.any():
            break
        acc = np.zeros_like(buf)
        cnt = np.zeros(cov.shape, np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            s = np.roll(np.roll(buf, dy, 0), dx, 1)
            c = np.roll(np.roll(cov, dy, 0), dx, 1).astype(np.float32)
            acc += s * c[..., None]
            cnt += c
        fill = miss & (cnt > 0)
        buf[fill] = acc[fill] / cnt[fill][:, None]
        cov |= fill
    return buf, cov


aux, cov_d = dilate(aux, cov)
P = aux[..., 0:3]
N = aux[..., 3:6]
AO = aux[..., 6]
nn = np.linalg.norm(N, axis=2, keepdims=True)
N = N / np.maximum(nn, 1e-6)

# ------------------------------------------------------------------- noise
def _hash(ix, iy, iz, seed):
    n = (ix * np.int64(374761393) + iy * np.int64(668265263)
         + iz * np.int64(1274126177) + np.int64(seed) * np.int64(144665))
    n = (n ^ (n >> np.int64(13))) * np.int64(1274126177)
    n = n ^ (n >> np.int64(16))
    return (n & np.int64(0xFFFFFF)).astype(np.float32) / float(0xFFFFFF)


def vnoise(P, freq, seed):
    q = P * freq
    i0 = np.floor(q).astype(np.int64)
    f = (q - i0).astype(np.float32)
    f = f * f * (3.0 - 2.0 * f)
    ix, iy, iz = i0[..., 0], i0[..., 1], i0[..., 2]
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    c = {}
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                c[(dx, dy, dz)] = _hash(ix + dx, iy + dy, iz + dz, seed)
    x00 = c[(0, 0, 0)] + (c[(1, 0, 0)] - c[(0, 0, 0)]) * fx
    x10 = c[(0, 1, 0)] + (c[(1, 1, 0)] - c[(0, 1, 0)]) * fx
    x01 = c[(0, 0, 1)] + (c[(1, 0, 1)] - c[(0, 0, 1)]) * fx
    x11 = c[(0, 1, 1)] + (c[(1, 1, 1)] - c[(0, 1, 1)]) * fx
    y0 = x00 + (x10 - x00) * fy
    y1 = x01 + (x11 - x01) * fy
    return y0 + (y1 - y0) * fz


def fbm(P, freq, octaves, seed, gain=0.5):
    out = np.zeros(P.shape[:2], np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        out += amp * vnoise(P, freq * (2.0 ** o), seed + o * 17)
        tot += amp
        amp *= gain
    return out / tot


# ------------------------------------------------------------ region masks
x, y, z = P[..., 0], P[..., 1], P[..., 2]


def _smooth01(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ball(px, py, pz, r):
    d = np.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2)
    return np.clip(1.0 - d / r, 0.0, 1.0) ** 1.5


# rest space: +X left, -Y front, +Z up; feet z=-50, hips z=13.5, head top z=50
knees = np.maximum(ball(4.1, 1.0, -16.5, 7.0), ball(-4.1, 1.0, -16.5, 7.0))
elbows = np.maximum(ball(18.0, 3.3, 30.0, 6.0), ball(-18.0, 3.3, 30.0, 6.0))
feet = np.clip((-38.0 - z) / 12.0, 0.0, 1.0)
hands = np.maximum(ball(28.0, -1.0, 30.0, 8.0), ball(-28.0, -1.0, 30.0, 8.0))
cheeks = np.maximum(ball(4.2, -5.0, 42.0, 5.0), ball(-4.2, -5.0, 42.0, 5.0))
nose = ball(0.0, -7.5, 41.0, 3.2)
# warm blush across the chest / shoulders, cooler on the flanks
chest = ball(0.0, -6.0, 26.0, 14.0)
ears = np.maximum(ball(7.4, 1.0, 43.0, 4.0), ball(-7.4, 1.0, 43.0, 4.0))

redness = np.clip(0.95 * knees + 0.85 * elbows + 0.55 * feet + 0.6 * hands
                  + 0.5 * cheeks + 0.45 * nose + 0.25 * chest + 0.7 * ears, 0.0, 1.35)

# up-facing skin catches more sun, undersides stay paler
updown = np.clip(N[..., 2] * 0.5 + 0.5, 0.0, 1.0)

log("building skin colour")
mottle = fbm(P, 0.055, 4, 11)                 # broad subdermal tone shifts
fine = fbm(P, 0.55, 3, 53)                    # small blotches
micro = fbm(P, 2.6, 2, 91)                    # pore-scale break-up

# measured light-skin diffuse albedo sits near 0.45-0.60 in red, well below the
# 0.74 flat grey this model shipped with - at that level it just reads as white
BASE = np.array([0.500, 0.358, 0.298], np.float32)   # linear, light-medium
DEEP = np.array([0.335, 0.208, 0.170], np.float32)   # shadowed / dense dermis
RED = np.array([0.545, 0.242, 0.198], np.float32)    # blood-rich areas
PALE = np.array([0.575, 0.438, 0.375], np.float32)

col = np.broadcast_to(BASE, P.shape).copy()
t = np.clip((mottle - 0.42) * 1.9, -1.0, 1.0)
col = col + (DEEP - BASE) * np.clip(-t, 0, 1)[..., None] * 0.55
col = col + (PALE - BASE) * np.clip(t, 0, 1)[..., None] * 0.55
col = col * (1.0 + (fine - 0.5)[..., None] * 0.10)
col = col + (RED - col) * np.clip(redness, 0, 1)[..., None] * 0.52
col = col * (0.955 + updown[..., None] * 0.09)
aoc = np.clip(AO, 0.0, 1.0) ** 0.75
col = col * (0.62 + 0.38 * aoc)[..., None]
col = col * (1.0 + (micro - 0.5)[..., None] * 0.045)
col = np.clip(col, 0.0, 1.0)

# -------------------------------------------------------- roughness + bump
rough = 0.50 + (fine - 0.5) * 0.10 + (micro - 0.5) * 0.06
rough = rough + 0.11 * np.clip(knees + elbows + feet, 0, 1)      # dry, matte
rough = rough - 0.13 * np.clip(nose + 0.7 * cheeks, 0, 1)        # oily T-zone
rough = np.clip(rough, 0.24, 0.72).astype(np.float32)

# only mid-scale detail goes in the baked bump: the UV islands are tiny and
# fragmented, so pore-scale content here just aliases. Pores come from an
# object-space noise node in the shader instead.
bump = (fine - 0.5) * 0.45 + (mottle - 0.5) * 0.2 + 0.5
bump = np.clip(bump, 0.0, 1.0).astype(np.float32)

# ------------------------------------------------- upsample + composite face
def upsample(a, res):
    if a.ndim == 2:
        a = a[..., None]
        squeeze = True
    else:
        squeeze = False
    s = a.shape[0]
    idx = (np.arange(res) + 0.5) * s / res - 0.5
    i0 = np.clip(np.floor(idx).astype(np.int32), 0, s - 1)
    i1 = np.clip(i0 + 1, 0, s - 1)
    w = (idx - i0).astype(np.float32)[:, None]
    r = a[i0] * (1 - w[..., None]) + a[i1] * w[..., None]
    w2 = (idx - i0).astype(np.float32)[None, :, None]
    r = r[:, i0] * (1 - w2) + r[:, i1] * w2
    return r[..., 0] if squeeze else r


# anything the UV islands never touch gets a flat fill, so no dilation garbage
# can bleed in through texture filtering
mean_col = col[cov].mean(0) if cov.any() else col.reshape(-1, 3).mean(0)
col[~cov_d] = mean_col
rough[~cov_d] = 0.5
bump[~cov_d] = 0.5
lipmask_s = ball(0.0, -6.6, 38.6, 3.0)

col = upsample(col, FINAL)
rough = upsample(rough, FINAL)
bump = upsample(bump, FINAL)
lipmask = upsample(lipmask_s, FINAL)

src = bpy.data.images["feminine_tripo_basecolor.PNG"]
sp = np.empty(src.size[0] * src.size[1] * 4, np.float32)
src.pixels.foreach_get(sp)
sp = sp.reshape(src.size[1], src.size[0], 4)[..., :3]
if src.size[0] != FINAL:
    sp = upsample(sp, FINAL)

# the source is one flat grey with the face painted darker on top, so divide out
# the body tone: the body normalises to 1.0 and only the features stay below it
tone = np.percentile(sp.reshape(-1, 3), 90, axis=0).astype(np.float32)
log(f"source body tone (linear): {tone.round(4)}")
feat = np.clip(sp / np.maximum(tone, 1e-6), 0.0, 1.0)
flum = feat @ np.array([0.2126, 0.7152, 0.0722], np.float32)
featmask = np.clip((0.97 - flum) / 0.5, 0.0, 1.0)
log(f"painted-feature coverage: {(featmask > 0.15).mean()*100:.2f}% of the map")

col = col * feat
# give the lips blood rather than leaving them grey
LIP = np.array([0.42, 0.135, 0.125], np.float32)
lt = np.clip(lipmask * featmask * 1.5, 0.0, 1.0)[..., None]
col = col * (1 - lt) + LIP * (1 - (1 - flum[..., None]) * 0.45) * lt
col = np.clip(col, 0.0, 1.0)

# painted features should not look oily
rough = rough * (1 - featmask) + 0.60 * featmask

# --------------------------------------------------------------------- eyes
# The stock map paints the eyes flat and greyscale. Locate them in 3D from the
# dark face texels, then split sclera / iris / pupil by the source's own
# luminance so each can be coloured and shaded like an eye rather than skin.
Pf = upsample(P, FINAL)
xf, yf, zf = Pf[..., 0], Pf[..., 1], Pf[..., 2]
# only texels the UV islands actually cover - the dilated gutter carries
# meaningless positions and would drag the eye centroid anywhere
covf = upsample(cov.astype(np.float32), FINAL) > 0.75
face_dark = (covf & (yf < -2.5) & (zf > 38.0) & (zf < 49.0)
             & (np.abs(xf) < 8.5) & (featmask > 0.30))
if face_dark.any():
    zs = zf[face_dark]
    log("dark face texels by z: " + " ".join(
        f"{lo:.0f}-{lo+2:.0f}:{int(((zs>=lo)&(zs<lo+2)).sum())}" for lo in range(38, 49, 2)))

# eyes only: in front of the brow ridge, above the mouth, below the brows, and
# on the front surface of the face rather than anywhere inside the skull
EYE_Z = (42.0, 44.6)
_band = face_dark & (zf >= EYE_Z[0]) & (zf <= EYE_Z[1]) & (np.abs(xf) < 7.0)
if _band.any():
    yb = yf[_band]
    log(f"eye-band y: min {yb.min():.1f} p25 {np.percentile(yb,25):.1f} "
        f"med {np.median(yb):.1f} max {yb.max():.1f}  ({int(_band.sum())} texels)")
    head = (zf > 36) & (zf < 50)
    log(f"head surface y range: {yf[head].min():.1f} .. {yf[head].max():.1f}")
# keep only the front-most part of that band - the eye surface, not the temple
_ycut = float(np.percentile(yf[_band], 45)) if _band.any() else -3.0
eye_sel = _band & (yf <= _ycut)
eye = np.zeros(col.shape[:2], np.float32)
for sgn in (1, -1):
    m = eye_sel & (xf * sgn > 0.6)
    if m.sum() < 50:
        log(f"!! eye {'L' if sgn > 0 else 'R'}: only {int(m.sum())} texels, skipped")
        continue
    cx, cy, cz = float(xf[m].mean()), float(yf[m].mean()), float(zf[m].mean())
    spread = float(np.sqrt(((xf[m] - cx) ** 2 + (yf[m] - cy) ** 2
                            + (zf[m] - cz) ** 2).mean()))
    r = min(max(spread * 1.9, 1.1), 2.4)
    log(f"eye {'L' if sgn > 0 else 'R'}: centre ({cx:.1f}, {cy:.1f}, {cz:.1f}) "
        f"spread {spread:.2f} -> radius {r:.2f}, {int(m.sum())} texels")
    d = np.sqrt((xf - cx) ** 2 + (yf - cy) ** 2 + (zf - cz) ** 2)
    eye = np.maximum(eye, np.clip(1.0 - d / r, 0.0, 1.0))
eye_core = _smooth01((eye - 0.12) / 0.25)

SCLERA = np.array([0.560, 0.545, 0.525], np.float32)   # never pure white
IRIS = np.array([0.185, 0.120, 0.058], np.float32)     # warm brown
PUPIL = np.array([0.012, 0.010, 0.010], np.float32)

is_pupil = _smooth01((0.32 - flum) / 0.22)
is_iris = _smooth01((flum - 0.22) / 0.26) * _smooth01((0.82 - flum) / 0.26)
is_sclera = _smooth01((flum - 0.72) / 0.22)
tot = np.maximum(is_pupil + is_iris + is_sclera, 1e-5)
eyecol = ((PUPIL * is_pupil[..., None] + IRIS * is_iris[..., None]
           + SCLERA * is_sclera[..., None]) / tot[..., None])
# Only re-tint where the source already painted an eye feature, and blend
# rather than replace - a hard swap shows every UV island edge.
k = (eye_core * np.clip(featmask * 1.4, 0.0, 1.0) * 0.75)[..., None]
col = col * (1 - k) + np.clip(eyecol, 0, 1) * k
# wet, and never subsurface-soft. No cornea bump: height detail on a face this
# low-poly with islands this small just aliases into shards.
rough = rough * (1 - eye_core) + 0.07 * eye_core
log(f"eyes: {(eye_core > 0.5).sum()} core texels "
    f"({(eye_core > 0.5).mean()*100:.2f}% of the map)")


def save(arr, path, srgb):
    """Image.pixels is always scene-linear; Blender applies the image's own
    colorspace when it writes the file. So hand it linear data and let it encode
    - doing the sRGB curve here as well double-encodes, which is what washed the
    first version of this map out to pale grey. Data maps go out as Non-Color
    so they round-trip byte for byte."""
    a = arr
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    a = np.clip(a, 0, 1)
    # both the rasteriser and Image.pixels index row 0 as v=0 (bottom), so the
    # array goes out as-is - flipping here would put the whole map upside down
    img = bpy.data.images.new(path.rsplit("\\", 1)[-1], width=FINAL, height=FINAL, alpha=False)
    img.colorspace_settings.name = 'sRGB' if srgb else 'Non-Color'
    flat = np.concatenate([a, np.ones((FINAL, FINAL, 1), np.float32)], axis=2)
    img.pixels.foreach_set(flat.ravel().astype(np.float32))
    img.filepath_raw = path
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)
    log(f"wrote {path} ({'sRGB' if srgb else 'Non-Color'}, mean {a.reshape(-1,3).mean(0).round(3)})")


save(col, OUT + "_basecolor.png", True)
save(rough, OUT + "_roughness.png", False)
save(bump, OUT + "_bump.png", False)
print("=== DONE ===")
