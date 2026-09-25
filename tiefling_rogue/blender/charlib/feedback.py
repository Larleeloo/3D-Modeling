"""Camera framing, image compositing and a tiny bitmap font for contact sheets."""
import math

import bpy
import numpy as np
from mathutils import Vector

from .util import look_rotation

# ---------------------------------------------------------------------------
# 5x7 bitmap font (enough for labels)
# ---------------------------------------------------------------------------
_FONT = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "J": ["00111", "00010", "00010", "00010", "00010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "10001", "11001", "10101", "10011", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "10101", "01010"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["00110", "01000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    " ": ["00000"] * 7,
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ",": ["00000", "00000", "00000", "00000", "01100", "00100", "01000"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    "#": ["01010", "01010", "11111", "01010", "11111", "01010", "01010"],
    "%": ["11001", "11010", "00010", "00100", "01000", "01011", "10011"],
    "&": ["01100", "10010", "10100", "01000", "10101", "10010", "01101"],
}


def draw_text(img, text, x, y, scale=3, color=(0.15, 0.15, 0.15)):
    """Draw text into a top-down RGBA float image at pixel (x, y) = top-left."""
    h, w = img.shape[:2]
    cx = x
    for ch in text.upper():
        glyph = _FONT.get(ch, _FONT[" "])
        for r, row in enumerate(glyph):
            for c, bit in enumerate(row):
                if bit == "1":
                    y0, x0 = y + r * scale, cx + c * scale
                    if 0 <= y0 < h - scale and 0 <= x0 < w - scale:
                        img[y0:y0 + scale, x0:x0 + scale, :3] = color
        cx += 6 * scale
    return cx


def text_width(text, scale=3):
    return len(text) * 6 * scale


# ---------------------------------------------------------------------------
# Image IO (top-down float RGBA arrays)
# ---------------------------------------------------------------------------
def load_image(path):
    im = bpy.data.images.load(path, check_existing=False)
    w, h = im.size
    arr = np.empty(w * h * 4, dtype=np.float32)
    im.pixels.foreach_get(arr)
    bpy.data.images.remove(im)
    return arr.reshape(h, w, 4)[::-1].copy()


def save_image(arr, path):
    h, w = arr.shape[:2]
    im = bpy.data.images.new("_sheet", w, h, alpha=False)
    im.pixels.foreach_set(np.ascontiguousarray(arr[::-1], dtype=np.float32).ravel())
    im.filepath_raw = path
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)


def resize(arr, new_h):
    """Nearest/box resize to a new height keeping aspect."""
    h, w = arr.shape[:2]
    new_w = max(1, int(round(w * new_h / h)))
    ys = (np.arange(new_h) * h / new_h).astype(int)
    xs = (np.arange(new_w) * w / new_w).astype(int)
    # simple 2x2 supersample to reduce aliasing when shrinking
    ys2 = np.minimum(ys + max(1, h // new_h // 2), h - 1)
    xs2 = np.minimum(xs + max(1, w // new_w // 2), w - 1)
    return (arr[ys][:, xs] + arr[ys2][:, xs] + arr[ys][:, xs2] + arr[ys2][:, xs2]) / 4.0


def row(images, labels, height, gap=12, label_scale=3, bg=(0.96, 0.955, 0.94)):
    """Lay images out in a row, each resized to `height`, with centred labels below."""
    tiles = [resize(im, height) for im in images]
    label_h = 7 * label_scale + 14
    width = sum(t.shape[1] for t in tiles) + gap * (len(tiles) + 1)
    out = np.ones((height + label_h + gap, width, 4), dtype=np.float32)
    out[..., :3] = bg
    x = gap
    for t, lab in zip(tiles, labels):
        out[gap:gap + height, x:x + t.shape[1]] = t
        tw = text_width(lab, label_scale)
        draw_text(out, lab, x + max(0, (t.shape[1] - tw) // 2), gap + height + 6, label_scale)
        x += t.shape[1] + gap
    return out


def stack(rows_, title=None, bg=(0.96, 0.955, 0.94), gap=10, title_scale=5):
    width = max(r.shape[1] for r in rows_)
    blocks = []
    if title:
        th = 7 * title_scale + 24
        t = np.ones((th, width, 4), dtype=np.float32)
        t[..., :3] = bg
        draw_text(t, title, 16, 12, title_scale, color=(0.08, 0.08, 0.08))
        blocks.append(t)
    for r in rows_:
        pad = np.ones((r.shape[0], width, 4), dtype=np.float32)
        pad[..., :3] = bg
        x = (width - r.shape[1]) // 2
        pad[:, x:x + r.shape[1]] = r
        blocks.append(pad)
        sep = np.ones((gap, width, 4), dtype=np.float32)
        sep[..., :3] = bg
        blocks.append(sep)
    return np.concatenate(blocks, axis=0)


def swatch_strip(colors_srgb, labels, size=90, label_scale=2, bg=(0.96, 0.955, 0.94)):
    n = len(colors_srgb)
    lab_h = 7 * label_scale + 10
    out = np.ones((n * (size + lab_h), size * 2 + 20, 4), dtype=np.float32)
    out[..., :3] = bg
    for i, (c, lab) in enumerate(zip(colors_srgb, labels)):
        y = i * (size + lab_h)
        out[y:y + size - 8, 10:10 + size * 2, :3] = c[:3]
        draw_text(out, lab, 10, y + size - 4, label_scale)
    return out


def hex_to_srgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------
def view_dir(azimuth, elevation=0.0):
    """Unit vector from target to camera. azimuth 0 = front (-Y), 90 = her left (+X)."""
    a, e = math.radians(azimuth), math.radians(elevation)
    return Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))


def world_bbox(objs, dg=None):
    dg = dg or bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in objs:
        if o.type != "MESH":
            continue
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        mw = o.matrix_world
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        if len(co):
            m = np.array(mw)
            co = co @ m[:3, :3].T + m[:3, 3]
            pts.append(co)
        ev.to_mesh_clear()
    if not pts:
        return None
    return np.concatenate(pts)


def fit_camera(cam, pts, azimuth, elevation, aspect, margin=1.12, ortho=True, lens=70.0):
    """Place the camera so that the point cloud fills the frame."""
    d = view_dir(azimuth, elevation)
    center = Vector(((pts.min(0) + pts.max(0)) / 2).tolist())
    rot = look_rotation(-d)
    right = Vector(rot.col[0])
    up = Vector(rot.col[1])
    rel = pts - np.array(center)
    xs = rel @ np.array(right)
    ys = rel @ np.array(up)
    zs = rel @ np.array(d)
    half_w = max(abs(xs.min()), abs(xs.max())) * margin
    half_h = max(abs(ys.min()), abs(ys.max())) * margin
    cam.rotation_euler = rot.to_euler()
    data = cam.data
    data.sensor_fit = "AUTO"
    if ortho:
        data.type = "ORTHO"
        need = max(half_w * 2, half_h * 2 * aspect)  # ortho_scale spans the larger image side
        data.ortho_scale = need if aspect >= 1 else max(half_h * 2, half_w * 2 / aspect)
        cam.location = center + d * 20.0
        data.clip_start, data.clip_end = 0.1, 100.0
    else:
        data.type = "PERSP"
        data.lens = lens
        fov = 2 * math.atan(18.0 / lens)  # sensor 36 mm spans the larger side
        if aspect >= 1:
            tan_w, tan_h = math.tan(fov / 2), math.tan(fov / 2) / aspect
        else:
            tan_h, tan_w = math.tan(fov / 2), math.tan(fov / 2) * aspect
        dist = max(half_w / tan_w, half_h / tan_h) + max(zs.max(), 0.0)
        cam.location = center + d * dist
        data.clip_start, data.clip_end = 0.01, 100.0
    return center
