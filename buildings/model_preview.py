"""
Quick looks at the buildings' 3D models without Blender: each model's faces
drawn back to front in its parts' own colours, lit from the upper left, with
a dark line round every face - near enough to the game's look to check a
model's shape and proportions while building it.

    python buildings/model_preview.py OUT.png [only=terrace_house,bank] [cols=6] [size=360] [az=-35] [el=28]

writes a contact sheet of the buildings asked for (all of them by default).
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _rgb(hexcolour):
    h = hexcolour.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def render(b, size=360, az=-35.0, el=28.0, background=(86, 112, 70), supersample=2):
    """One building drawn to a size x size image (PIL), the whole of it in frame: a depth buffer, each face
    in its part's colour lit from the upper left, a dark line wherever one face meets another."""
    from PIL import Image
    a, e = math.radians(az), math.radians(el)
    # the camera looks at the building's front (-y) from az degrees round, el degrees up
    fwd = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), -math.sin(e)])
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    light = np.array([-0.45, -0.55, 0.7])
    light /= np.linalg.norm(light)
    tris, cols = [], []
    for key, m in b.all_meshes().items():
        part = b.parts[key]
        col = _rgb(part.colour)
        V = np.array(m.v)
        if len(V) == 0:
            continue
        for f in m.f:
            P = V[list(f)]
            n = np.zeros(3)
            for i in range(len(P)):
                n += np.cross(P[i], P[(i + 1) % len(P)])
            ln = np.linalg.norm(n)
            if ln < 1e-12:
                continue
            n /= ln
            lit = 0.5 + 0.5 * max(0.0, n @ light) if not part.glow else 1.05
            c = np.clip(col * lit, 0, 255)
            for i in range(1, len(P) - 1):
                tris.append((P[0], P[i], P[i + 1]))
                cols.append(c)
    S = size * supersample
    if not tris:
        return Image.new("RGB", (size, size), background)
    T3 = np.array(tris)                                   # (n, 3, 3)
    sx, sy, sz = T3 @ right, T3 @ up, T3 @ fwd
    lo_x, hi_x, lo_y, hi_y = sx.min(), sx.max(), sy.min(), sy.max()
    scale = (S - 16 * supersample) / max(hi_x - lo_x, hi_y - lo_y, 1e-6)
    px = S / 2 + (sx - (lo_x + hi_x) / 2) * scale
    py = S / 2 - (sy - (lo_y + hi_y) / 2) * scale
    zbuf = np.full((S, S), np.inf)
    ids = np.full((S, S), -1, np.int64)
    for t in range(len(T3)):
        x0, x1, x2 = px[t]
        y0, y1, y2 = py[t]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-9:
            continue
        bx0, bx1 = max(0, int(min(x0, x1, x2))), min(S - 1, int(max(x0, x1, x2)) + 1)
        by0, by1 = max(0, int(min(y0, y1, y2))), min(S - 1, int(max(y0, y1, y2)) + 1)
        if bx1 < bx0 or by1 < by0:
            continue
        gy, gx = np.mgrid[by0:by1 + 1, bx0:bx1 + 1] + 0.5
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / den
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        z = w0 * sz[t, 0] + w1 * sz[t, 1] + w2 * sz[t, 2]
        sub = zbuf[by0:by1 + 1, bx0:bx1 + 1]
        win = inside & (z < sub)
        sub[win] = z[win]
        ids[by0:by1 + 1, bx0:bx1 + 1][win] = t
    cols = np.array(cols)
    img = np.empty((S, S, 3))
    img[:] = background
    has = ids >= 0
    img[has] = cols[ids[has]]
    # a line where the face changes and the depth jumps, or the colour does
    edge = np.zeros((S, S), bool)
    for dy, dx in ((0, 1), (1, 0)):
        a_ = ids[:S - dy, :S - dx]
        b_ = ids[dy:, dx:]
        za, zb = zbuf[:S - dy, :S - dx], zbuf[dy:, dx:]
        diff = (a_ != b_) & ((np.abs(np.nan_to_num(za - zb, posinf=99, neginf=99)) > 0.06)
                             | (np.abs(cols[np.maximum(a_, 0)] - cols[np.maximum(b_, 0)]).sum(-1) > 40))
        edge[:S - dy, :S - dx] |= diff
    img[edge & has] *= 0.4
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    return out.resize((size, size), Image.LANCZOS) if supersample > 1 else out


def main(argv):
    if not argv:
        print(__doc__)
        return
    import buildings
    try:
        import city  # noqa: F401  (the city's buildings, registered beside the others)
        import gathering  # noqa: F401
    except ImportError:
        pass
    from PIL import Image, ImageDraw
    out = argv[0]
    opts = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    keys = opts["only"].split(",") if opts.get("only") else list(buildings.BUILDINGS)
    cols = int(opts.get("cols", 6))
    size = int(opts.get("size", 360))
    az, el = float(opts.get("az", -35)), float(opts.get("el", 28))
    rows = (len(keys) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, rows * (size + 18)), (30, 30, 34))
    d = ImageDraw.Draw(sheet)
    for i, k in enumerate(keys):
        b = buildings.BUILDINGS[k]()
        im = render(b, size, az, el)
        x, y = (i % cols) * size, (i // cols) * (size + 18)
        sheet.paste(im, (x, y))
        tris = sum(len(m.f) for m in b.all_meshes().values())
        d.text((x + 4, y + size + 3), f"{k} ({len(b.parts)} parts, {tris} faces)", fill=(230, 230, 230))
    sheet.save(out)
    print(f"{len(keys)} -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
