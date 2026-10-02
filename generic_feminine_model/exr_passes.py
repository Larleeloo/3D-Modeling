"""Read the passes out of an uncompressed OpenEXR - just enough of the format for
what Blender writes as a multilayer image with the codec set to None
(scanline images, single- or multi-part, half or float channels, one scanline
per chunk), in plain numpy, because Blender's Python has no EXR reader.

    passes = read_exr("frame.exr")      # {"Depth.Z": array (h, w), ...}

Channel names lose Blender's view-layer prefix ("ViewLayer.Depth.Z" -> "Depth.Z").
"""

import struct
import numpy as np

_TYPES = {0: np.uint32, 1: np.float16, 2: np.float32}
_MULTIPART = 0x1000


def _string(buf, i):
    j = buf.index(b"\0", i)
    return buf[i:j].decode("latin-1"), j + 1


def _header(buf, i):
    """One header: its attributes as {name: raw bytes}, and where it ends."""
    attrs = {}
    while buf[i] != 0:
        name, i = _string(buf, i)
        _, i = _string(buf, i)
        size = struct.unpack_from("<i", buf, i)[0]
        i += 4
        attrs[name] = buf[i:i + size]
        i += size
    return attrs, i + 1


def _channels(raw):
    out, j = [], 0
    while raw[j] != 0:
        name, j = _string(raw, j)
        out.append((name, _TYPES[struct.unpack_from("<i", raw, j)[0]]))
        j += 16                                     # type, pLinear + reserved, x/y sampling
    return out


def _contiguous(buf, offsets, chans, w, h, y0, multipart):
    """The planes at once, when the scanlines lie one after another in order
    (as Blender writes them): every chunk a record of one numpy dtype. None
    otherwise."""
    n = len(offsets)
    if n != h or n == 0:
        return None
    fields = ([("part", "<i4")] if multipart else []) + [("y", "<i4"), ("size", "<i4")]
    fields += [(name, np.dtype(t).newbyteorder("<"), (w,)) for name, t in chans]
    dt = np.dtype(fields)
    start = offsets[0]
    if start + n * dt.itemsize > len(buf):
        return None
    if any(b - a != dt.itemsize for a, b in zip(offsets, offsets[1:])):
        return None
    rec = np.frombuffer(buf, dt, n, start)
    if not np.array_equal(rec["y"] - y0, np.arange(n)):
        return None
    return {name: rec[name].astype(np.float32) for name, _ in chans}


def read_exr(path):
    buf = open(path, "rb").read()
    magic, version = struct.unpack_from("<II", buf, 0)
    if magic != 20000630:
        raise ValueError(f"{path}: not an OpenEXR file")
    multipart = bool(version & _MULTIPART)
    i, parts = 8, []
    while True:
        attrs, i = _header(buf, i)
        parts.append(attrs)
        if not multipart or buf[i] == 0:
            break
    if multipart:
        i += 1                                      # the empty header that ends the list
    out = {}
    tables = []
    for attrs in parts:
        if attrs["compression"][0] != 0:
            raise ValueError(f"{path}: compressed EXR (set the codec to None)")
        x0, y0, x1, y1 = struct.unpack("<4i", attrs["dataWindow"])
        h = y1 - y0 + 1
        n = struct.unpack("<i", attrs["chunkCount"])[0] if "chunkCount" in attrs else h
        tables.append(struct.unpack_from(f"<{n}Q", buf, i))
        i += 8 * n
    for p, (attrs, offsets) in enumerate(zip(parts, tables)):
        x0, y0, x1, y1 = struct.unpack("<4i", attrs["dataWindow"])
        w, h = x1 - x0 + 1, y1 - y0 + 1
        chans = _channels(attrs["channels"])
        planes = _contiguous(buf, offsets, chans, w, h, y0, multipart)
        if planes is not None:
            for name, plane in planes.items():
                out[name.split(".", 1)[1] if name.count(".") >= 2 else name] = plane
            continue
        planes = {name: np.empty((h, w), np.float32) for name, _ in chans}
        for off in offsets:
            if multipart:
                off += 4                            # the part number
            y, size = struct.unpack_from("<ii", buf, off)
            o = off + 8
            for name, t in chans:
                planes[name][y - y0] = np.frombuffer(buf, t, w, o)
                o += np.dtype(t).itemsize * w
        for name, plane in planes.items():
            out[name.split(".", 1)[1] if name.count(".") >= 2 else name] = plane
    return out
