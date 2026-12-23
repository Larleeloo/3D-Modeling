"""Writes a character as a .glb by hand: bones, skinned parts, their pictures, its movements, and nothing the game does not read.

Everything goes in as the game has it: metres, y up, the character looking along +z with its left at +x. Bones keep the arcade's names and
the arcade's own axes (each one's y runs along it), so that whatever poses the arcade's characters poses these too.
"""
import json
import math
import os
import struct

import numpy as np

FLOAT, USHORT, UINT, UBYTE = 5126, 5123, 5125, 5121


def y_up(P):
    """From the workshop's axes (z up, looking along -y) to the game's."""
    P = np.asarray(P, float)
    return np.stack([P[..., 0], P[..., 2], -P[..., 1]], -1)


TURN = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])                  # the same, as a matrix


def matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat(M):
    """x, y, z, w of turns (..., 3, 3)."""
    M = np.asarray(M, float)
    m = lambda i, j: M[..., i, j]
    q = np.stack([np.sqrt(np.maximum(0, 1 + m(0, 0) - m(1, 1) - m(2, 2))), np.sqrt(np.maximum(0, 1 - m(0, 0) + m(1, 1) - m(2, 2))),
                  np.sqrt(np.maximum(0, 1 - m(0, 0) - m(1, 1) + m(2, 2))), np.sqrt(np.maximum(0, 1 + m(0, 0) + m(1, 1) + m(2, 2)))], -1) / 2
    k = np.argmax(q, -1)[..., None]
    big = np.take_along_axis(q, k, -1)
    A = np.stack([np.stack([4 * big[..., 0] ** 2, m(0, 1) + m(1, 0), m(0, 2) + m(2, 0), m(2, 1) - m(1, 2)], -1), np.stack([m(0, 1) + m(1, 0), 4 * big[..., 0] ** 2, m(1, 2) + m(2, 1), m(0, 2) - m(2, 0)], -1),
                  np.stack([m(0, 2) + m(2, 0), m(1, 2) + m(2, 1), 4 * big[..., 0] ** 2, m(1, 0) - m(0, 1)], -1), np.stack([m(2, 1) - m(1, 2), m(0, 2) - m(2, 0), m(1, 0) - m(0, 1), 4 * big[..., 0] ** 2], -1)], -2)
    out = np.take_along_axis(A, k[..., None], -2)[..., 0, :] / (4 * big)
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


class Rig:
    """Bones standing at rest: ``names``, ``up`` (each one's parent, or -1), ``at`` (n, 3), ``turn`` (n, 3, 3: each one's own axes)."""

    def __init__(self, names, up, at, turn):
        self.names, self.up, self.at, self.turn = list(names), list(up), np.asarray(at, float), np.asarray(turn, float)
        self.index = {n: i for i, n in enumerate(self.names)}

    @staticmethod
    def of(path, keep):
        """The bones of a .glb for which ``keep(name)`` says so. Also returns, for each of its joints by name, the kept bone it goes with."""
        with open(path, "rb") as f:
            b = f.read()
        n = struct.unpack("<I", b[12:16])[0]
        g = json.loads(b[20:20 + n])
        N, J = g["nodes"], g["skins"][0]["joints"]
        up = {c: i for i, x in enumerate(N) for c in x.get("children", [])}

        def world(i):
            x = N[i]
            M = np.eye(4)
            M[:3, :3] = matrix(x.get("rotation", [0, 0, 0, 1])) * np.array(x.get("scale", [1, 1, 1]))
            M[:3, 3] = x.get("translation", [0, 0, 0])
            return M if i not in up else world(up[i]) @ M
        kept = [j for j in J if keep(N[j]["name"])]
        at = {j: i for i, j in enumerate(kept)}
        goes = {}
        for j in J:
            k = j
            while k is not None and k not in at:
                k = up.get(k)
            goes[N[j]["name"]] = at.get(k, 0)
        W = [world(j) for j in kept]
        R = [w[:3, :3] / np.linalg.norm(w[:3, :3], axis=0) for w in W]
        ups = []
        for j in kept:
            k = up.get(j)
            while k is not None and k not in at:
                k = up.get(k)
            ups.append(at[k] if k is not None else -1)
        return Rig([N[j]["name"] for j in kept], ups, [w[:3, 3] for w in W], R), goes

    def add(self, name, up, at, along, side=(1.0, 0, 0)):
        """One more bone, hanging from bone ``up``, its y along ``along``."""
        y = np.asarray(along, float) / np.linalg.norm(along)
        z = np.cross(side, y)
        z /= np.linalg.norm(z)
        self.index[name] = len(self.names)
        self.names.append(name)
        self.up.append(self.index[up] if isinstance(up, str) else up)
        self.at = np.vstack([self.at, at])
        self.turn = np.concatenate([self.turn, np.stack([np.cross(y, z), y, z], 1)[None]])
        return self.index[name]

    def local(self, D=None, at=None):
        """Every bone's turn and shift against its parent. D: (frames, n, 3, 3), how far each is turned from rest, in the character's
        axes, or None (at rest)."""
        W = self.turn if D is None else np.asarray(D) @ self.turn
        R, T = np.array(W), np.zeros((len(self.names), 3))
        for i, p in enumerate(self.up):
            if p >= 0:
                R[..., i, :, :] = np.swapaxes(W[..., p, :, :], -1, -2) @ W[..., i, :, :]
                T[i] = self.turn[p].T @ (self.at[i] - self.at[p])
            else:
                T[i] = self.at[i]
        return R, T


def facing(V, N, F):
    """``N``, the way each corner faces, with its triangle's own where it has none: two triangles back to back cancel each other out, and
    light on what faces nowhere is no number at all: one such pixel is enough for the game's picture to turn black from there."""
    V, N = np.asarray(V, float), np.array(N, float)
    none = np.linalg.norm(N, axis=1) < 0.5
    if none.any():
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        size = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.where(size > 1e-14, n / np.maximum(size, 1e-14), [[0, 1.0, 0]])
        for i in range(3):
            k = none[F[:, i]]
            N[F[k, i]] = n[k]
    return N


class File:
    """What goes into a .glb, piece by piece."""

    def __init__(self, rig):
        self.rig = rig
        self.g = {"asset": {"version": "2.0", "generator": "looter_shooter/glb.py"}, "scene": 0, "scenes": [{"nodes": []}], "nodes": [], "meshes": [], "accessors": [], "bufferViews": [],
                  "materials": [], "images": [], "textures": [], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}], "animations": [], "skins": []}
        self.b = bytearray()
        R, T = rig.local()
        Q = quat(R)
        for i, n in enumerate(rig.names):
            self.g["nodes"].append({"name": n, "translation": [round(float(v), 6) for v in T[i]], "rotation": [round(float(v), 7) for v in Q[i]]})
        for i, p in enumerate(rig.up):
            if p < 0:
                self.g["scenes"][0]["nodes"].append(i)
            else:
                self.g["nodes"][p].setdefault("children", []).append(i)
        inv = np.tile(np.eye(4), (len(rig.names), 1, 1))
        inv[:, :3, :3] = np.swapaxes(rig.turn, 1, 2)
        inv[:, :3, 3] = -np.einsum("nij,nj->ni", inv[:, :3, :3], rig.at)
        self.g["skins"].append({"joints": list(range(len(rig.names))), "inverseBindMatrices": self.numbers(np.swapaxes(inv, 1, 2).reshape(-1, 16).astype(np.float32), "MAT4")})

    def view(self, data):
        while len(self.b) % 4:
            self.b.append(0)
        self.g["bufferViews"].append({"buffer": 0, "byteOffset": len(self.b), "byteLength": len(data)})
        self.b += data
        return len(self.g["bufferViews"]) - 1

    def numbers(self, A, kind, normalized=False, bounds=False):
        A = np.asarray(A)
        c = {np.dtype(np.float32): FLOAT, np.dtype(np.uint16): USHORT, np.dtype(np.uint32): UINT, np.dtype(np.uint8): UBYTE}[A.dtype]
        a = {"bufferView": self.view(A.tobytes()), "componentType": c, "count": len(A), "type": kind}
        if normalized:
            a["normalized"] = True
        if bounds:
            a["min"], a["max"] = [float(v) for v in A.min(0)], [float(v) for v in A.max(0)]
        self.g["accessors"].append(a)
        return len(self.g["accessors"]) - 1

    def picture(self, path):
        """An image file (.jpg or .png), as a texture; asked for twice it goes in once."""
        for i, m in enumerate(self.g["images"]):
            if m["name"] == os.path.basename(path):
                return i
        with open(path, "rb") as f:
            v = self.view(f.read())
        self.g["images"].append({"name": os.path.basename(path), "bufferView": v, "mimeType": "image/png" if path.endswith(".png") else "image/jpeg"})
        self.g["textures"].append({"source": len(self.g["images"]) - 1, "sampler": 0})
        return len(self.g["textures"]) - 1

    def material(self, name, colour=None, normal=None, rough=None, glow=None, tint=(1, 1, 1), roughness=1.0, metal=0.0, shine=(0, 0, 0), strength=1.0, cutoff=None, deep=1.0):
        """colour, normal, rough, glow: picture files, or None."""
        m = {"name": name, "pbrMetallicRoughness": {"baseColorFactor": [*(float(v) for v in tint), 1.0], "roughnessFactor": roughness, "metallicFactor": metal}, "emissiveFactor": [float(v) for v in shine]}
        if colour:
            m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": self.picture(colour)}
        if rough:
            m["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": self.picture(rough)}
        if normal:
            m["normalTexture"] = {"index": self.picture(normal), "scale": deep}
        if glow:
            m["emissiveTexture"] = {"index": self.picture(glow)}
        if strength != 1.0:
            m["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": strength}}
        if cutoff is not None:
            m["alphaMode"], m["alphaCutoff"], m["doubleSided"] = "MASK", cutoff, True
        self.g["materials"].append(m)
        return len(self.g["materials"]) - 1

    def part(self, name, V, N, uv, F, W, material, marks=None):
        """A skinned mesh, one corner a row. W: (corners, bones) weights; uv with v up; marks: a colour each (0..1), or None."""
        W = np.asarray(W, float)
        k = np.argsort(-W, 1)[:, :4]
        w = np.take_along_axis(W, k, 1)
        w = np.where(w < 0.004, 0, w)
        w /= w.sum(1, keepdims=True)
        k = np.where(w > 0, k, 0)
        F = np.asarray(F)
        N = facing(V, N, F)
        at = {"POSITION": self.numbers(np.asarray(V, np.float32), "VEC3", bounds=True), "NORMAL": self.numbers(np.asarray(N, np.float32), "VEC3"),
              "TEXCOORD_0": self.numbers(np.stack([uv[:, 0], 1 - uv[:, 1]], 1).astype(np.float32), "VEC2"),
              "JOINTS_0": self.numbers(k.astype(np.uint8), "VEC4"), "WEIGHTS_0": self.numbers(w.astype(np.float32), "VEC4")}
        if marks is not None:
            at["COLOR_0"] = self.numbers(np.clip(np.asarray(marks) * 255 + 0.5, 0, 255).astype(np.uint8), "VEC4", True)
        self.g["meshes"].append({"name": name, "primitives": [{"attributes": at, "indices": self.numbers(F.reshape(-1).astype(np.uint16 if len(V) < 65536 else np.uint32), "SCALAR"), "material": material}]})
        self.g["nodes"].append({"name": name, "mesh": len(self.g["meshes"]) - 1, "skin": 0})
        self.g["scenes"][0]["nodes"].append(len(self.g["nodes"]) - 1)

    def movement(self, name, D, hips, rate=30.0, only=None):
        """D: (frames, bones, 3, 3), each bone's turn from rest in the character's axes; hips: (frames, 3), how far they have moved from rest."""
        R, T = self.rig.local(D)
        n = len(D)
        time = self.numbers((np.arange(n) / rate).astype(np.float32)[:, None], "SCALAR", bounds=True)
        rest = quat(self.rig.local()[0])
        a = {"name": name, "channels": [], "samplers": []}

        def key(node, path, values, kind):
            a["samplers"].append({"input": time, "output": self.numbers(values.astype(np.float32), kind), "interpolation": "LINEAR"})
            a["channels"].append({"sampler": len(a["samplers"]) - 1, "target": {"node": node, "path": path}})
        for i, bone in enumerate(self.rig.names):
            if only is not None and bone not in only:
                continue
            q = quat(R[:, i])
            for f in range(1, n):                                                                    # the short way from key to key
                if q[f] @ q[f - 1] < 0:
                    q[f] *= -1
            if np.abs(np.abs(q @ rest[i]) - 1).max() > 1e-7:
                key(i, "rotation", q, "VEC4")
            if self.rig.up[i] < 0:
                key(i, "translation", T[i] + np.asarray(hips), "VEC3")
        self.g["animations"].append(a)

    def write(self, path):
        g = {k: v for k, v in self.g.items() if v != []}
        if any("extensions" in m for m in g.get("materials", [])):
            g["extensionsUsed"] = ["KHR_materials_emissive_strength"]
        g["buffers"] = [{"byteLength": len(self.b)}]
        t = json.dumps(g, separators=(",", ":")).encode()
        t += b" " * (-len(t) % 4)
        b = bytes(self.b) + b"\0" * (-len(self.b) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(t) + len(b)) + struct.pack("<II", len(t), 0x4E4F534A) + t + struct.pack("<II", len(b), 0x004E4942) + b)
        return os.path.getsize(path)
