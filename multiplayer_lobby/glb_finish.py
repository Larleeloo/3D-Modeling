"""
Finishes a GLB that Blender exported for Larson's Multiplayer Game.

Blender's exporter writes what the game cannot use or would draw wrongly, so
this pass, run on the file after every export, puts it right:

* the lips, which the generic models draw with a node group (a lip mask in a
  second UV set over the face texture), are baked into a copy of the face
  texture, and the second UV set is dropped;
* the skin textures are made neutral (their mean divided out), so the
  player's skin tone, which the game multiplies in, gives that exact tone;
  the brows likewise take the hair colour;
* maps the game does not read (normal, metallic-roughness, the eyes' glow)
  and the extensions that went with them are left out;
* opaque images become JPEG (quality 88), images with real alpha stay PNG,
  and nothing is larger than 2048;
* the buffer is rebuilt with only what is still used.

    python glb_finish.py in.glb [out.glb]

The skin's "natural" tint (the tone that gives back the original texture) is
written to the asset's extras as {"skin_natural": "rrggbb"}.
"""

import io
import json
import struct
import sys

import numpy as np
from PIL import Image

JPEG_QUALITY = 88
MAX_SIZE = 2048
# the mean the skin textures are brought to (linear): headroom for the
# lighter freckles and highlights, which are kept
SKIN_LEVEL = 0.68
BROW_LEVEL = 0.55
# the generic models' lipstick group, with no lipstick: the lip colour (linear)
# and the strength of the mask's shading channel
NATURAL_LIP = np.array([0.123, 0.045, 0.031])
LIP_SHADE = 1.5

COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
TEXTURE_KEYS = ("baseColorTexture", "metallicRoughnessTexture", "normalTexture", "occlusionTexture",
                "emissiveTexture")


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


class Glb:
    def __init__(self, path):
        data = open(path, "rb").read()
        magic, version, length = struct.unpack_from("<III", data, 0)
        if magic != 0x46546C67:
            raise ValueError(f"{path}: not a GLB")
        jlen, jtype = struct.unpack_from("<II", data, 12)
        self.js = json.loads(data[20:20 + jlen])
        self.bin = b""
        at = 20 + jlen
        if at < len(data):
            blen, btype = struct.unpack_from("<II", data, at)
            self.bin = data[at + 8:at + 8 + blen]
        self.new_views = {}       # bufferView index -> replacement bytes
        self.pixels = {}          # image index -> PIL image, encoded when saved

    # ---------------------------------------------------------------- reading
    def view(self, i):
        if i in self.new_views:
            return self.new_views[i]
        bv = self.js["bufferViews"][i]
        o = bv.get("byteOffset", 0)
        return self.bin[o:o + bv["byteLength"]]

    def accessor(self, i):
        a = self.js["accessors"][i]
        dt = np.dtype(COMPONENT[a["componentType"]])
        n, w = a["count"], WIDTH[a["type"]]
        if "bufferView" not in a:
            arr = np.zeros((n, w), dt)
        else:
            bv = self.js["bufferViews"][a["bufferView"]]
            raw = self.view(a["bufferView"])
            off = a.get("byteOffset", 0)
            stride = bv.get("byteStride", dt.itemsize * w)
            if stride == dt.itemsize * w:
                arr = np.frombuffer(raw, dt, n * w, off).reshape(n, w)
            else:
                arr = np.stack([np.frombuffer(raw, dt, w, off + k * stride) for k in range(n)])
        sparse = a.get("sparse")
        if sparse:
            # only some elements stored (Blender writes morph targets so): those, over the rest (or zeros)
            arr = arr.copy()
            si, sv, cnt = sparse["indices"], sparse["values"], sparse["count"]
            at = np.frombuffer(self.view(si["bufferView"]), COMPONENT[si["componentType"]], cnt,
                               si.get("byteOffset", 0)).astype(np.int64)
            arr[at] = np.frombuffer(self.view(sv["bufferView"]), dt, cnt * w, sv.get("byteOffset", 0)).reshape(cnt, w)
        if a.get("normalized"):
            arr = arr.astype(np.float64) / np.iinfo(dt).max
        return arr

    def image(self, i):
        if i in self.pixels:
            return self.pixels[i]
        img = self.js["images"][i]
        pil = Image.open(io.BytesIO(self.view(img["bufferView"])))
        pil.load()
        return pil

    def texture_image(self, tex_index):
        return self.js["textures"][tex_index]["source"]

    def material(self, prefix):
        for i, m in enumerate(self.js.get("materials", [])):
            if m.get("name", "").startswith(prefix):
                return i, m
        return None, None

    # ---------------------------------------------------------------- writing
    def set_image(self, i, pil):
        """Replace image i's pixels (encoded when saved: JPEG unless it needs alpha)."""
        self.pixels[i] = pil

    def add_image(self, pil, name):
        """A new image and a texture showing it (the first sampler, if any); its texture index."""
        self.js.setdefault("bufferViews", []).append({"buffer": 0, "byteOffset": 0, "byteLength": 0})
        self.js.setdefault("images", []).append({"name": name, "mimeType": "image/png",
                                                 "bufferView": len(self.js["bufferViews"]) - 1})
        self.pixels[len(self.js["images"]) - 1] = pil
        tex = {"source": len(self.js["images"]) - 1}
        if self.js.get("samplers"):
            tex["sampler"] = 0
        self.js.setdefault("textures", []).append(tex)
        return len(self.js["textures"]) - 1

    def save(self, path):
        """Only what is used, renumbered, in a fresh buffer."""
        js = self.js
        mats = js.get("materials", [])
        used_tex = set()
        for m in mats:
            for t in texture_refs(m):
                used_tex.add(t["index"])
        used_img = {js["textures"][t]["source"] for t in used_tex}
        see_through = set()                      # images whose alpha a material uses
        for m in mats:
            ref = m.get("pbrMetallicRoughness", {}).get("baseColorTexture")
            if ref is not None and m.get("alphaMode", "OPAQUE") != "OPAQUE":
                see_through.add(js["textures"][ref["index"]]["source"])
        for i in used_img:                       # every image used, encoded afresh
            img = js["images"][i]
            data, mime = encode(self.image(i), i in see_through)
            self.new_views[img["bufferView"]] = data
            img["mimeType"] = mime
        used_acc = set()
        for mesh in js.get("meshes", []):
            for p in mesh["primitives"]:
                used_acc.update(p["attributes"].values())
                if "indices" in p:
                    used_acc.add(p["indices"])
                for tg in p.get("targets", []):
                    used_acc.update(tg.values())
        for s in js.get("skins", []):
            if "inverseBindMatrices" in s:
                used_acc.add(s["inverseBindMatrices"])
        for an in js.get("animations", []):
            for sm in an["samplers"]:
                used_acc.add(sm["input"])
                used_acc.add(sm["output"])
        used_bv = {js["accessors"][a]["bufferView"] for a in used_acc if "bufferView" in js["accessors"][a]}
        used_bv |= {js["images"][i]["bufferView"] for i in used_img}

        # the buffer, view by view, each 4-aligned
        bv_map, views, blob = {}, [], bytearray()
        for old in sorted(used_bv):
            bv = dict(js["bufferViews"][old])
            data = self.view(old)
            while len(blob) % 4:
                blob.append(0)
            bv["byteOffset"] = len(blob)
            bv["byteLength"] = len(data)
            bv["buffer"] = 0
            blob += data
            bv_map[old] = len(views)
            views.append(bv)
        while len(blob) % 4:
            blob.append(0)

        acc_map, accs = {}, []
        for old in sorted(used_acc):
            a = dict(js["accessors"][old])
            if "bufferView" in a:
                a["bufferView"] = bv_map[a["bufferView"]]
            acc_map[old] = len(accs)
            accs.append(a)
        img_map, imgs = {}, []
        for old in sorted(used_img):
            im = dict(js["images"][old])
            im["bufferView"] = bv_map[im["bufferView"]]
            img_map[old] = len(imgs)
            imgs.append(im)
        tex_map, texs = {}, []
        for old in sorted(used_tex):
            t = dict(js["textures"][old])
            t["source"] = img_map[t["source"]]
            tex_map[old] = len(texs)
            texs.append(t)

        for m in mats:
            for t in texture_refs(m):
                t["index"] = tex_map[t["index"]]
        for mesh in js.get("meshes", []):
            for p in mesh["primitives"]:
                p["attributes"] = {k: acc_map[v] for k, v in p["attributes"].items()}
                if "indices" in p:
                    p["indices"] = acc_map[p["indices"]]
                p["targets"] = [{k: acc_map[v] for k, v in tg.items()} for tg in p.get("targets", [])]
                if not p["targets"]:
                    del p["targets"]
        for s in js.get("skins", []):
            if "inverseBindMatrices" in s:
                s["inverseBindMatrices"] = acc_map[s["inverseBindMatrices"]]
        for an in js.get("animations", []):
            for sm in an["samplers"]:
                sm["input"] = acc_map[sm["input"]]
                sm["output"] = acc_map[sm["output"]]
        js["accessors"], js["bufferViews"], js["images"], js["textures"] = accs, views, imgs, texs
        for k in ("images", "textures"):
            if not js[k]:
                del js[k]
        js["buffers"] = [{"byteLength": len(blob)}]
        used_ext = set()
        walk_extensions(js, used_ext)
        if used_ext:
            js["extensionsUsed"] = sorted(used_ext)
        else:
            js.pop("extensionsUsed", None)
        if "extensionsRequired" in js:
            js["extensionsRequired"] = [e for e in js["extensionsRequired"] if e in used_ext]
            if not js["extensionsRequired"]:
                del js["extensionsRequired"]

        text = json.dumps(js, separators=(",", ":")).encode("utf-8")
        while len(text) % 4:
            text += b" "
        out = bytearray()
        out += struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(blob))
        out += struct.pack("<II", len(text), 0x4E4F534A) + text
        out += struct.pack("<II", len(blob), 0x004E4942) + blob
        with open(path, "wb") as f:
            f.write(out)
        return len(out)


def texture_refs(node):
    """Every {"index": texture} under a material (its extensions too)."""
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k.endswith("Texture") and isinstance(v, dict) and "index" in v:
                out.append(v)
            else:
                out.extend(texture_refs(v))
    elif isinstance(node, list):
        for v in node:
            out.extend(texture_refs(v))
    return out


def walk_extensions(node, found):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "extensions" and isinstance(v, dict):
                found.update(v.keys())
            walk_extensions(v, found)
    elif isinstance(node, list):
        for v in node:
            walk_extensions(v, found)


def encode(pil, alpha_used=True):
    """JPEG, unless the image's alpha is used and not all opaque (PNG); no side over MAX_SIZE."""
    if max(pil.size) > MAX_SIZE:
        s = MAX_SIZE / max(pil.size)
        pil = pil.resize((max(1, round(pil.size[0] * s)), max(1, round(pil.size[1] * s))), Image.LANCZOS)
    keep_alpha = alpha_used and pil.mode in ("RGBA", "LA", "P") \
        and np.asarray(pil.convert("RGBA"))[..., 3].min() < 250
    buf = io.BytesIO()
    if keep_alpha:
        pil.convert("RGBA").save(buf, "PNG", optimize=True)
        return buf.getvalue(), "image/png"
    pil.convert("RGB").save(buf, "JPEG", quality=JPEG_QUALITY, optimize=True)
    return buf.getvalue(), "image/jpeg"


def to_linear(pil):
    a = np.asarray(pil.convert("RGBA"), dtype=np.float64) / 255.0
    return srgb_to_linear(a[..., :3]), a[..., 3]


def from_linear(rgb, alpha=None):
    s = np.round(linear_to_srgb(rgb) * 255.0).astype(np.uint8)
    if alpha is None:
        return Image.fromarray(s, "RGB")
    a = np.round(np.clip(alpha, 0, 1) * 255.0).astype(np.uint8)
    return Image.fromarray(np.dstack([s, a]), "RGBA")


# ==================================================================== the passes
def bake_lips(g, log=print):
    """Each mouth's lip mask (second UV set) painted into its own copy of the
    face texture at the mouth's first UV set, as the lipstick group drew it
    (every variant of the mouth has its own material, Mouth_Skin_<variant>)."""
    done = False
    for mi, m in enumerate(g.js.get("materials", [])):
        if m.get("name", "").startswith("Mouth_Skin"):
            done = bake_mouth(g, mi, m, log) or done
    return done


def bake_mouth(g, mi, mouth, log=print):
    fi, face = g.material("Face_Skin")
    if mouth is None or face is None or "baseColorTexture" not in face.get("pbrMetallicRoughness", {}):
        return False
    pbr = mouth.get("pbrMetallicRoughness", {})
    mask_ref = pbr.get("baseColorTexture")
    if mask_ref is None or mask_ref.get("texCoord", 0) != 1:
        return False
    mask = np.asarray(g.image(g.texture_image(mask_ref["index"])).convert("RGB"), dtype=np.float64) / 255.0
    face_tex = face["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    face_rgb, _ = to_linear(g.image(g.texture_image(face_tex)))
    H, W = face_rgb.shape[:2]
    mh, mw = mask.shape[:2]
    out = face_rgb.copy()
    painted = 0
    for mesh in g.js["meshes"]:
        for p in mesh["primitives"]:
            if p.get("material") != mi or "TEXCOORD_1" not in p["attributes"]:
                continue
            uv0 = g.accessor(p["attributes"]["TEXCOORD_0"]).astype(np.float64) * [W, H]
            uv1 = g.accessor(p["attributes"]["TEXCOORD_1"]).astype(np.float64)
            idx = g.accessor(p["indices"]).reshape(-1, 3)
            for tri in idx:
                a, b, c = uv0[tri]
                x0, y0 = np.floor(np.minimum(np.minimum(a, b), c) - 2).astype(int)
                x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c) + 2).astype(int)
                x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
                if x1 < x0 or y1 < y0:
                    continue
                ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
                P = np.stack([xs + 0.5, ys + 0.5], -1).reshape(-1, 2)
                v0, v1 = b - a, c - a
                den = v0[0] * v1[1] - v1[0] * v0[1]
                if abs(den) < 1e-9:
                    continue
                d = P - a
                l1 = (d[:, 0] * v1[1] - v1[0] * d[:, 1]) / den
                l2 = (v0[0] * d[:, 1] - d[:, 0] * v0[1]) / den
                bary = np.stack([1 - l1 - l2, l1, l2], -1)
                cl = np.clip(bary, 0, None)
                cl /= cl.sum(1, keepdims=True)
                near = cl @ np.stack([a, b, c])
                ok = np.linalg.norm(near - P, axis=1) <= 1.5      # inside, or a texel's bleed outside
                if not ok.any():
                    continue
                luv = cl[ok] @ uv1[tri]
                mx = np.clip(luv[:, 0] * mw - 0.5, 0, mw - 1)
                my = np.clip(luv[:, 1] * mh - 0.5, 0, mh - 1)
                sample = bilinear(mask, mx, my)
                lip = sample[:, 0:1]
                shade = sample[:, 1:2] * LIP_SHADE
                px, py = xs.reshape(-1)[ok], ys.reshape(-1)[ok]
                skin = face_rgb[py, px]
                out[py, px] = skin * (1 - lip) + NATURAL_LIP * shade * lip
                painted += int(ok.sum())
    if not painted:
        return False
    suffix = mouth["name"][len("Mouth_Skin"):].lower()
    tex = g.add_image(from_linear(out), "face_lips" + suffix)
    pbr["baseColorTexture"] = {"index": tex}
    pbr.pop("metallicRoughnessTexture", None)
    log(f"  {mouth['name']}: lips baked into a copy of the face texture ({painted} texels)")
    return True


def bilinear(img, x, y):
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, img.shape[1] - 1), np.minimum(y0 + 1, img.shape[0] - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
            + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)


def drop_second_uvs(g):
    for mesh in g.js["meshes"]:
        for p in mesh["primitives"]:
            for k in [k for k in p["attributes"] if k.startswith("TEXCOORD_") and k != "TEXCOORD_0"]:
                del p["attributes"][k]
    for m in g.js.get("materials", []):
        for t in texture_refs(m):
            t.pop("texCoord", None)


def plain_materials(g):
    """What the game's shader reads: base colour, emission, roughness and metal
    as numbers, alpha. The rest goes; the eyes stop glowing."""
    keep_ext = {"KHR_materials_emissive_strength"}
    for m in g.js.get("materials", []):
        pbr = m.setdefault("pbrMetallicRoughness", {})
        if "metallicRoughnessTexture" in pbr:
            del pbr["metallicRoughnessTexture"]
            pbr.setdefault("roughnessFactor", 0.6)
            pbr["metallicFactor"] = pbr.get("metallicFactor", 0.0)
        for k in ("normalTexture", "occlusionTexture"):
            m.pop(k, None)
        if m.get("name", "").startswith("Eye_"):
            m.pop("emissiveTexture", None)
            m.pop("emissiveFactor", None)
            pbr["roughnessFactor"] = 0.25
        ext = m.get("extensions", {})
        for k in list(ext):
            if k not in keep_ext:
                del ext[k]
        if not ext:
            m.pop("extensions", None)


def neutral_skin(g, body_prefix="tripo_mat", log=print):
    """The skin textures divided by the body texture's mean colour (to
    SKIN_LEVEL); the ears' flat colour likewise. The tone that gives back
    the original look goes in the asset extras."""
    bi, body = g.material(body_prefix)
    if body is None:
        return None
    base = body["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    rgb, _ = to_linear(g.image(g.texture_image(base)))
    lum = rgb @ [0.2126, 0.7152, 0.0722]
    keep = lum > np.percentile(lum, 5)            # not the black gutters between UV islands
    mean = rgb[keep].mean(0)
    scale = SKIN_LEVEL / mean
    done = set()
    for m in g.js["materials"]:
        name = m.get("name", "")
        if not name.startswith((body_prefix, "Face_Skin", "Mouth_Skin", "Ear_Skin")):
            continue
        m.setdefault("extras", {})["tint"] = "skin"
        pbr = m.setdefault("pbrMetallicRoughness", {})
        pbr["roughnessFactor"] = 0.55
        ref = pbr.get("baseColorTexture")
        if ref is None:
            f = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1]), dtype=np.float64)
            f[:3] = np.clip(f[:3] * scale, 0, 1)
            pbr["baseColorFactor"] = [round(float(x), 4) for x in f]
            continue
        img = g.texture_image(ref["index"])
        if img in done:
            continue
        done.add(img)
        c, a = to_linear(g.image(img))
        over = float((c * scale > 1).any(-1).mean())
        g.set_image(img, from_linear(c * scale, None))
        log(f"  {g.js['images'][img].get('name')}: neutral ({over:.2%} of texels clipped)")
    natural = linear_to_srgb(mean / SKIN_LEVEL)
    hexc = "".join(f"{int(round(x * 255)):02x}" for x in natural)
    g.js.setdefault("asset", {}).setdefault("extras", {})["skin_natural"] = hexc
    log(f"  skin mean (linear) {np.round(mean, 3)}, natural tint #{hexc}")
    return hexc


def neutral_brows(g, log=print):
    for m in g.js["materials"]:
        if not m.get("name", "").startswith("Brows_"):
            continue
        m.setdefault("extras", {})["tint"] = "hair"
        ref = m.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if ref is None:
            continue
        img = g.texture_image(ref["index"])
        c, a = to_linear(g.image(img))
        w = a > 0.2
        mean = c[w].mean(0) if w.any() else np.array([0.1, 0.1, 0.1])
        g.set_image(img, from_linear(np.clip(c / mean * BROW_LEVEL, 0, 1), a))
        log(f"  {m['name']}: brows neutral, the hair colour tints them")


def finish(src, dst=None, log=print):
    g = Glb(src)
    bake_lips(g, log)
    drop_second_uvs(g)
    plain_materials(g)
    neutral_skin(g, log=log)
    neutral_brows(g, log)
    before = len(g.bin)
    size = g.save(dst or src)
    images = sum(len(g.view(i["bufferView"])) for i in g.js.get("images", []))
    log(f"  {dst or src}: {before / 1e6:.1f} MB -> {size / 1e6:.1f} MB ({images / 1e6:.1f} MB of images)")
    return g


if __name__ == "__main__":
    finish(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
