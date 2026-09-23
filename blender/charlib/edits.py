"""Hand edits made in Blender, re-applied on every build.

Workflow: build the character, edit the .blend by hand in Blender (sculpt the
face, move the ears ...), then capture the edits with

    blender -b --factory-startup --python tools/capture_edits.py -- \
        --base output/tiefling_rogue.blend --edited my_edit.blend --name face_edit_2

(or `python tools/blender_runner.py capture --edited my_edit.blend`). The capture
compares the edited file with the unedited build and stores the differences
in `blender/assets/<name>.npz`:

* mesh edits: for every mesh whose vertices moved (same topology), the moved
  vertices' original positions and their displacement, plus a band of
  unmoved neighbours (zero displacement) that anchors the falloff;
* object edits: location offsets of objects that were moved as a whole
  (ears, eyeballs).

Everything is stored in modelling space, i.e. before the leg stretch in
proportions.py, so the edits are applied during the build before anything
that depends on them (eyelashes, brows, hair, clothing) is made. The mesh
edits are transferred as a smooth displacement field (nearest neighbours of
the stored positions), so they still apply when other parts of the body change
and the voxel remesh gives the body a different topology. Where the rebuilt
surface no longer matches the surface that was edited, the edit fades out.

The edits to apply are listed in config.HAND_EDITS (applied in order).
"""
import json
import os

import numpy as np
from mathutils import Vector, kdtree

from .util import get_co, log, set_co, smoothstep

ASSET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
MIRROR_PAIRS = (("Ear.L", "Ear.R"), ("Eye.L", "Eye.R"))


# ---------------------------------------------------------------------------
# Leg-stretch warp (proportions.py) and its inverse
# ---------------------------------------------------------------------------
def unwarp_points(p, d, height):
    """Inverse of proportions.warp_points (fixed-point iteration on z)."""
    from .proportions import LEG_Z0, LEG_Z1
    p = np.array(p, dtype=np.float64) * ((height + d) / height)
    z = p[:, 2].copy()
    for _ in range(30):
        z = p[:, 2] - d * smoothstep(LEG_Z0, LEG_Z1, z)
    p[:, 2] = z
    return p


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------
def _snapshot(filepath):
    import bpy
    bpy.ops.wm.open_mainfile(filepath=filepath)
    snap = {}
    for o in bpy.data.objects:
        mw = np.array(o.matrix_world)
        item = {"type": o.type, "loc": mw[:3, 3].copy(), "ref": mw[:3, 3].copy()}
        if o.type == "MESH":
            item["co"] = get_co(o.data)
            item["faces"] = len(o.data.polygons)
            if len(item["co"]):
                # a point on the object itself, to map its move through the warp
                c = item["co"].mean(0)
                item["ref"] = mw[:3, :3] @ c + mw[:3, 3]
        snap[o.name] = item
    return snap, bpy.app.version_string


def capture(base_path, edited_path, out_path, stretch, height, band=0.010, min_move=2e-5,
            symmetric=True):
    """Compare two .blend files and write the edit asset. Returns a summary dict."""
    base, _ = _snapshot(base_path)
    edited, version = _snapshot(edited_path)
    arrays, meshes, objects, notes = {}, [], {}, []
    for name in sorted(set(base) & set(edited)):
        b, e = base[name], edited[name]
        moved = e["loc"] - b["loc"]
        if np.linalg.norm(moved) > 1e-6:
            pb = unwarp_points(b["ref"][None, :], stretch, height)[0]
            pe = unwarp_points((b["ref"] + moved)[None, :], stretch, height)[0]
            objects[name] = (pe - pb).tolist()
        if b["type"] != "MESH" or e["type"] != "MESH":
            continue
        if len(b["co"]) != len(e["co"]) or b["faces"] != e["faces"]:
            notes.append(f"{name}: topology changed, mesh edit skipped")
            continue
        # object-space coordinates; the meshes we edit have identity transforms
        # apart from the eyes, whose meshes are not edited
        pb = unwarp_points(b["co"], stretch, height)
        pe = unwarp_points(e["co"], stretch, height)
        delta = pe - pb
        mag = np.linalg.norm(delta, axis=1)
        sel = mag > min_move
        if not np.any(sel):
            continue
        # unmoved neighbours within `band` of the edit anchor the falloff
        kd = kdtree.KDTree(int(sel.sum()))
        for i, p in enumerate(pb[sel]):
            kd.insert(Vector(p), i)
        kd.balance()
        lo, hi = pb[sel].min(0) - band, pb[sel].max(0) + band
        cand = np.nonzero(~sel & np.all((pb > lo) & (pb < hi), axis=1))[0]
        near = np.array([i for i in cand if kd.find(Vector(pb[i]))[2] < band], dtype=np.int64)
        keep = np.concatenate([np.nonzero(sel)[0], near])
        d = delta[keep]
        d[int(sel.sum()):] = 0.0
        key = f"mesh{len(meshes)}"
        arrays[key + "_co"] = pb[keep].astype(np.float32)
        arrays[key + "_delta"] = d.astype(np.float32)
        meshes.append({"object": name, "key": key, "moved": int(sel.sum()),
                       "max_mm": round(float(mag.max()) * 1000, 2)})
    if symmetric:
        for left, right in MIRROR_PAIRS:
            if left in objects and right in objects:
                a, b = np.array(objects[left]), np.array(objects[right]) * [-1, 1, 1]
                avg = (a + b) / 2
                objects[left], objects[right] = avg.tolist(), (avg * [-1, 1, 1]).tolist()
    meta = {"base": os.path.basename(base_path), "edited": os.path.basename(edited_path),
            "edited_with": version, "leg_stretch": stretch, "height": height,
            "meshes": meshes, "objects": objects, "symmetric": symmetric, "notes": notes}
    arrays["meta"] = np.array(json.dumps(meta))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    return meta


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
class HandEdits:
    """All configured edit assets, merged."""

    def __init__(self, names):
        self.fields = {}      # object name -> list of (positions, deltas)
        self.offsets = {}     # object name -> summed location offset
        self.names = []
        for name in names:
            path = name if os.path.isabs(name) else os.path.join(ASSET_DIR, name)
            if not path.endswith(".npz"):
                path += ".npz"
            if not os.path.exists(path):
                log(f"edits: {path} not found, skipped")
                continue
            data = np.load(path)
            meta = json.loads(str(data["meta"]))
            for m in meta["meshes"]:
                self.fields.setdefault(m["object"], []).append(
                    (data[m["key"] + "_co"].astype(np.float64), data[m["key"] + "_delta"].astype(np.float64)))
            for obj, off in meta["objects"].items():
                self.offsets[obj] = self.offsets.get(obj, np.zeros(3)) + np.array(off)
            self.names.append(os.path.basename(path))

    def offset(self, name):
        return self.offsets.get(name, np.zeros(3))

    def apply_mesh(self, obj, name=None, k=6, tolerance=0.0015, cutoff=0.004):
        """Add the stored displacement field(s) for `name` to obj's vertices.

        Each vertex takes the inverse-distance weighted displacement of its k
        nearest stored positions; the edit fades out where the nearest stored
        position is further than `tolerance` .. `cutoff` away (the rebuilt
        surface differs from the edited one there)."""
        name = name or obj.name
        if name not in self.fields:
            return 0
        co = get_co(obj.data)
        total = 0
        for pos, delta in self.fields[name]:
            kd = kdtree.KDTree(len(pos))
            for i, p in enumerate(pos):
                kd.insert(Vector(p), i)
            kd.balance()
            lo, hi = pos.min(0) - cutoff, pos.max(0) + cutoff
            idx = np.nonzero(np.all((co > lo) & (co < hi), axis=1))[0]
            out = co.copy()
            for i in idx:
                hits = kd.find_n(Vector(co[i]), k)
                d = np.array([h[2] for h in hits])
                if d[0] > cutoff:
                    continue
                w = 1.0 / (d + 2e-4) ** 2
                disp = (w[:, None] * delta[[h[1] for h in hits]]).sum(0) / w.sum()
                out[i] = co[i] + disp * smoothstep(cutoff, tolerance, d[0])
                total += 1
            co = out
        set_co(obj.data, co)
        return total

    def apply_object(self, obj, name=None):
        off = self.offset(name or obj.name)
        if np.any(off):
            obj.location = Vector(np.array(obj.location) + off)
