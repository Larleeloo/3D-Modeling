"""
Wardrobe items for the feminine model - one for every slot of Larson's Game's
sprite stack that the model did not already have:

  slot          collection                     what it is
  body          Body_Caps                      caps for the nose, mouth and eye cuts, so the
                                               base body is whole when those slots are empty
  underwear     Underwear_A_Briefs             cotton briefs
  shoes         Shoes_A_AnkleBoots             leather ankle boots
  gloves        Gloves_A_Leather               black leather gloves
  wristwear     Wristwear_A_GoldBangle         a gold bangle on the right wrist
  earrings      Earrings_A_GoldHoops           gold hoops in both lobes
  hat           Hat_A_SunHat                   a wide-brimmed straw sun hat with a navy ribbon
  other         Other_A_Cape                   a wool cape (cloth-simulated per action)
  carry_left    CarryLeft_A_RoundShield        a round wooden shield strapped to the left forearm
  carry_right   CarryRight_A_Sword             a short arming sword in the right fist

The slots the model already had keep their items: the bralette (bra), the
cloth-simulated shirt and pants, the ears, noses, eyes, mouths and hair styles.

How they are made:
  * the fitted pieces (briefs, boots, gloves) are cut out of the body's own
    surface, their edges relaxed onto clean curves and re-projected, then
    pushed off the skin and given thickness - so they carry the body's exact
    skin weights and never pull away from it in any pose;
  * the rigid pieces are modelled in the frame of the bone that carries them
    (the sword along the right fist's grip axis, the shield on the back of the
    left forearm, the hat's crown fitted round the long waves) and weighted 100 %;
  * the cape is a panel hung from the shoulders, pinned along its collar; it
    only moves by cloth simulation (feminine_model_cloth_bake.py).

Everything lives under the collection "Wardrobe", one collection per item, all
skinned to Armature.001 with an Armature modifier, like the rest of the model.

Usage (on the working file, after feminine_model_sprite_actions.py; can be rerun):
  blender -b generic_feminine_model.blend --factory-startup \
      --python feminine_model_wardrobe.py -- [out.blend] [items=sword,shield]
"""

import bpy
import bmesh
import math
import os
import sys
import numpy as np
from mathutils import Vector, Matrix, Quaternion
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feminine_model_sprite_actions as SA     # noqa: E402  (rig frames, grips)

ARM_NAME = SA.ARM_NAME
MESH_NAME = SA.MESH_NAME
ROOT = "Wardrobe"
MM = 0.1 / SA.METRES_PER_UNIT      # one real millimetre in armature units (100 per world unit)
D = math.radians

ITEMS = ["caps", "briefs", "boots", "gloves", "bangle", "hoops", "sunhat", "cape", "shield", "sword"]
COLLECTION = {
    "caps": "Body_Caps",
    "briefs": "Underwear_A_Briefs",
    "boots": "Shoes_A_AnkleBoots",
    "gloves": "Gloves_A_Leather",
    "bangle": "Wristwear_A_GoldBangle",
    "hoops": "Earrings_A_GoldHoops",
    "sunhat": "Hat_A_SunHat",
    "cape": "Other_A_Cape",
    "shield": "CarryLeft_A_RoundShield",
    "sword": "CarryRight_A_Sword",
}


def log(*a):
    print("[wardrobe]", *a, flush=True)


# ================================================================== frames
class Frames:
    """Armature rest space (100 units per world unit, +Z up the body, -Y
    forward, +X the character's left) and the 'standing' measure used to cut
    garments: world units, soles at 0."""

    def __init__(self):
        self.arm = bpy.data.objects[ARM_NAME]
        self.body = bpy.data.objects[MESH_NAME]
        self.A = self.arm.matrix_world.inverted() @ self.body.matrix_world
        me = self.body.data
        self.pts = np.array([tuple(self.A @ v.co) for v in me.vertices])
        self.sole = float(self.pts[:, 2].min())
        self.groups = [g.name for g in self.body.vertex_groups]
        deform = {b.name for b in self.arm.data.bones if b.use_deform}
        self.wcols = [i for i, g in enumerate(self.groups) if g in deform]
        self.wnames = [self.groups[i] for i in self.wcols]
        col = {gi: k for k, gi in enumerate(self.wcols)}
        self.W = np.zeros((len(me.vertices), len(self.wcols)))
        for v in me.vertices:
            for g in v.groups:
                k = col.get(g.group)
                if k is not None:
                    self.W[v.index, k] = g.weight
        self.dom = [self.wnames[int(np.argmax(self.W[i]))] if self.W[i].max() > 0 else ""
                    for i in range(len(me.vertices))]
        tris = [tuple(t.vertices) for t in me.loop_triangles]
        self.tris = np.array(tris)
        self.bvh = BVHTree.FromPolygons(self.pts.tolist(), tris, all_triangles=True)

    def std(self, p):
        return Vector((p[0] * 0.01, p[1] * 0.01, (p[2] - self.sole) * 0.01))

    def arm_pt(self, s):
        return Vector((s[0] * 100.0, s[1] * 100.0, s[2] * 100.0 + self.sole))

    def weights_at(self, P):
        """Body weights at the nearest body point of each P (armature space)."""
        out = np.zeros((len(P), len(self.wcols)))
        for i, p in enumerate(P):
            loc, _n, ti, _d = self.bvh.find_nearest(Vector(p))
            if loc is None:
                continue
            tri = self.tris[ti]
            a, b, c = self.pts[tri[0]], self.pts[tri[1]], self.pts[tri[2]]
            v0, v1, v2 = b - a, c - a, np.array(tuple(loc)) - a
            d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
            den = d00 * d11 - d01 * d01
            if abs(den) < 1e-12:
                out[i] = self.W[tri[0]]
                continue
            vb = (d11 * (v2 @ v0) - d01 * (v2 @ v1)) / den
            wb = (d00 * (v2 @ v1) - d01 * (v2 @ v0)) / den
            bw = np.clip(np.array([1.0 - vb - wb, vb, wb]), 0.0, 1.0)
            out[i] = (bw / max(bw.sum(), 1e-9)) @ self.W[tri]
        return out


# ================================================================== objects
def collection_for(key):
    root = bpy.data.collections.get(ROOT)
    if root is None:
        root = bpy.data.collections.new(ROOT)
        bpy.context.scene.collection.children.link(root)
    name = COLLECTION[key]
    old = bpy.data.collections.get(name)
    if old is not None:
        for ob in list(old.objects):
            me = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if me is not None and me.users == 0 and isinstance(me, bpy.types.Mesh):
                bpy.data.meshes.remove(me)
        bpy.data.collections.remove(old)
    c = bpy.data.collections.new(name)
    root.children.link(c)
    return c


def new_object(fr, name, me, coll, groups=None, W=None, names=None, preserve_volume=True):
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    ob.parent = fr.arm
    ob.matrix_world = fr.arm.matrix_world.copy()        # mesh coordinates = armature rest space
    if W is not None:
        set_weights(ob, W, names)
    elif groups:
        for gname, w in groups.items():
            g = ob.vertex_groups.new(name=gname)
            g.add(list(range(len(me.vertices))), w, 'REPLACE')
    mod = ob.modifiers.new("Armature", 'ARMATURE')
    mod.object = fr.arm
    mod.use_deform_preserve_volume = preserve_volume
    return ob


def set_weights(ob, W, names, max_infl=4):
    groups = {}
    for i in range(W.shape[0]):
        row = W[i]
        idx = np.argsort(row)[::-1][:max_infl]
        tot = row[idx].sum()
        if tot <= 1e-9:
            continue
        for k in idx:
            w = row[k] / tot
            if w < 0.002:
                continue
            g = groups.get(k)
            if g is None:
                g = groups[k] = ob.vertex_groups.new(name=names[k])
            g.add([i], float(w), 'REPLACE')


def mesh_from(name, verts, faces):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.update()
    return me


def shade_smooth(me, auto_deg=None):
    for p in me.polygons:
        p.use_smooth = True


# ================================================================== materials
def _principled(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bs.outputs[0], out.inputs[0])
    return nt, bs


def material(name, color, rough, metal=0.0, sheen=0.0, bump=None, spec=0.5, coat=0.0,
             color2=None, pattern=None):
    """A procedural PBR material. `pattern` picks a texture that mixes color
    and color2: 'noise', 'wood', 'weave', 'sole' (by height)."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    nt, bs = _principled(mat)
    N, L = nt.nodes, nt.links
    bs.inputs["Base Color"].default_value = (*color, 1.0)
    mat.diffuse_color = (*color, 1.0)
    mat.metallic = metal
    mat.roughness = rough
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    if "Sheen Weight" in bs.inputs:
        bs.inputs["Sheen Weight"].default_value = sheen
    if "Coat Weight" in bs.inputs:
        bs.inputs["Coat Weight"].default_value = coat
    if "Specular IOR Level" in bs.inputs:
        bs.inputs["Specular IOR Level"].default_value = spec
    tc = N.new("ShaderNodeTexCoord")
    tc.location = (-900, 0)
    fac = None
    if pattern == "noise":
        nz = N.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 60.0
        nz.inputs["Detail"].default_value = 6.0
        L.new(tc.outputs["Object"], nz.inputs["Vector"])
        fac = nz.outputs["Fac"]
    elif pattern == "wood":
        mp = N.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1.0, 8.0, 1.0)
        L.new(tc.outputs["Object"], mp.inputs["Vector"])
        wv = N.new("ShaderNodeTexWave")
        wv.wave_type = 'BANDS'
        wv.inputs["Scale"].default_value = 0.35
        wv.inputs["Distortion"].default_value = 6.0
        wv.inputs["Detail"].default_value = 3.0
        L.new(mp.outputs[0], wv.inputs["Vector"])
        fac = wv.outputs["Fac"]
    elif pattern == "weave":
        a = N.new("ShaderNodeTexWave")
        a.wave_type = 'BANDS'
        a.bands_direction = 'X'
        a.inputs["Scale"].default_value = 90.0
        b = N.new("ShaderNodeTexWave")
        b.wave_type = 'BANDS'
        b.bands_direction = 'Y'
        b.inputs["Scale"].default_value = 90.0
        L.new(tc.outputs["Object"], a.inputs["Vector"])
        L.new(tc.outputs["Object"], b.inputs["Vector"])
        m = N.new("ShaderNodeMath")
        m.operation = 'MULTIPLY'
        L.new(a.outputs["Fac"], m.inputs[0])
        L.new(b.outputs["Fac"], m.inputs[1])
        fac = m.outputs[0]
    if fac is not None and color2 is not None:
        mix = N.new("ShaderNodeMix")
        mix.data_type = 'RGBA'

        def sock(coll, name):
            return next(x for x in coll if x.name == name and x.type == 'RGBA')

        sock(mix.inputs, "A").default_value = (*color, 1.0)
        sock(mix.inputs, "B").default_value = (*color2, 1.0)
        L.new(fac, next(x for x in mix.inputs if x.name == "Factor" and x.type == 'VALUE'))
        L.new(sock(mix.outputs, "Result"), bs.inputs["Base Color"])
    if fac is not None and bump:
        bp = N.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        bp.inputs["Distance"].default_value = 0.02
        L.new(fac, bp.inputs["Height"])
        L.new(bp.outputs["Normal"], bs.inputs["Normal"])
    return mat


def item_materials():
    return dict(
        briefs=material("Briefs_Cotton", (0.62, 0.50, 0.78), 0.82, sheen=0.4, bump=0.08,
                        pattern="weave", color2=(0.55, 0.44, 0.70)),
        boots=material("Boots_Leather", (0.055, 0.027, 0.014), 0.40, bump=0.12, coat=0.2,
                       pattern="noise", color2=(0.035, 0.017, 0.009)),
        boot_sole=material("Boots_Sole", (0.035, 0.03, 0.028), 0.75),
        gloves=material("Gloves_Leather", (0.025, 0.022, 0.022), 0.38, bump=0.10, coat=0.2,
                        pattern="noise", color2=(0.045, 0.04, 0.04)),
        gold=material("Jewellery_Gold", (1.0, 0.76, 0.33), 0.18, metal=1.0),
        straw=material("Hat_Straw", (0.86, 0.72, 0.44), 0.7, bump=0.35, pattern="weave",
                       color2=(0.72, 0.57, 0.31)),
        ribbon=material("Hat_Ribbon", (0.03, 0.05, 0.16), 0.45, sheen=0.5),
        cape=material("Cape_Wool", (0.36, 0.035, 0.045), 0.85, sheen=0.6, bump=0.06,
                      pattern="weave", color2=(0.30, 0.025, 0.035)),
        cape_trim=material("Cape_Trim", (0.85, 0.66, 0.25), 0.3, metal=1.0),
        wood=material("Shield_Wood", (0.36, 0.20, 0.09), 0.6, bump=0.15, pattern="wood",
                      color2=(0.24, 0.12, 0.05)),
        iron=material("Shield_Iron", (0.32, 0.32, 0.33), 0.38, metal=1.0, bump=0.05,
                      pattern="noise", color2=(0.22, 0.22, 0.23)),
        steel=material("Sword_Steel", (0.86, 0.87, 0.9), 0.16, metal=1.0),
        brass=material("Sword_Brass", (0.85, 0.62, 0.27), 0.28, metal=1.0),
        grip=material("Sword_Grip", (0.10, 0.05, 0.025), 0.55, bump=0.3, pattern="weave",
                      color2=(0.07, 0.035, 0.02)),
        cap_dark=material("Body_Socket", (0.012, 0.008, 0.008), 0.6),
    )


# ================================================================== shells
def boundary_loops(bm):
    edges = [e for e in bm.edges if e.is_boundary]
    seen = set()
    loops = []
    for e0 in edges:
        if e0 in seen:
            continue
        loop = []
        v = e0.verts[0]
        e = e0
        while e not in seen:
            seen.add(e)
            loop.append(v)
            v = e.other_vert(v)
            nxt = [x for x in v.link_edges if x.is_boundary and x not in seen]
            if not nxt:
                break
            e = nxt[0]
        loops.append(loop)
    return loops


def outward(fr, p):
    """Out of the skin at p, and the bone carrying p: away from that bone's
    axis (the Tripo mesh's own normals are not reliably oriented)."""
    w = fr.weights_at([tuple(p)])[0]
    name = fr.wnames[int(np.argmax(w))]
    b = fr.arm.data.bones[name]
    h, t = b.head_local, b.tail_local
    seg = t - h
    k = max(0.0, min(1.0, (p - h).dot(seg) / max(seg.length_squared, 1e-9)))
    r = p - (h + seg * k)
    return (r.normalized() if r.length > 1e-6 else Vector((0, 0, 1))), name


def envelope(fr, bm, off, rounds=12, iters=6, extra=None):
    """Smooth a shell into an envelope (no toes, no creases) that stays at
    least `off` outside the skin (`extra` maps a bone-name fragment to a
    bigger clearance); the cut edge stays where it was."""
    rim = [v for v in bm.verts if v.is_boundary]
    rim_co = [v.co.copy() for v in rim]
    inner = [v for v in bm.verts if not v.is_boundary]
    # many gentle steps, each followed by the push-out, so no vertex ever gets
    # far enough into the foot to come out of the wrong side of it
    for _ in range(rounds * iters):
        bmesh.ops.smooth_vert(bm, verts=inner, factor=0.5,
                              use_axis_x=True, use_axis_y=True, use_axis_z=True)
        for v in inner:
            loc, nrm, _i, d = fr.bvh.find_nearest(v.co)
            if loc is None:
                continue
            out, bone = outward(fr, loc)
            need = off
            for frag, o in (extra or {}).items():
                if frag in bone:
                    need = o
            if nrm.dot(out) < 0:
                nrm = -nrm
            h = (v.co - loc).dot(nrm)                # signed height over the skin
            if h < need:
                v.co = v.co + nrm * (need - h)
    for v, c in zip(rim, rim_co):
        v.co = c


def smooth_envelope(fr, bm, off, steps, extra=None, poke=None, clear=None):
    """Smooth a shell into an envelope (toes fused into a toe box, hollows
    bridged) that stays `off` clear of the skin (`extra`: bone-name fragment ->
    a bigger clearance), keeping its rim where it was. The shell's faces are
    first wound consistently outwards, so its own normals say which side is
    out. `poke` picks body vertices that must end up inside, `clear` under it."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    inner = [v for v in bm.verts if not v.is_boundary]
    for _ in range(steps):
        bmesh.ops.smooth_vert(bm, verts=inner, factor=0.5,
                              use_axis_x=True, use_axis_y=True, use_axis_z=True)
        bm.normal_update()
        for v in inner:
            loc, nrm, _i, d = fr.bvh.find_nearest(v.co)
            if loc is None:
                continue
            need = off
            if extra:
                w = fr.weights_at([tuple(loc)])[0]
                bone = fr.wnames[int(np.argmax(w))]
                for frag, o in extra.items():
                    if frag in bone:
                        need = o
            h = (v.co - loc).dot(v.normal)
            if h < need:
                v.co = v.co + v.normal * (need - h)
    if poke is not None:
        body = [Vector(fr.pts[i]) for i in range(len(fr.pts)) if poke(fr.dom[i])]
        for rnd in range(6):
            bm.normal_update()
            bm.faces.ensure_lookup_table()
            tree = BVHTree.FromBMesh(bm)
            push = {}
            for p in body:
                loc, nrm, fi, d = tree.find_nearest(p)
                if loc is None or d > 20 * MM:
                    continue
                h = (loc - p).dot(bm.faces[fi].normal)   # the shell's height over p
                if h < clear:
                    for v in bm.faces[fi].verts:
                        if not v.is_boundary:
                            push[v] = max(push.get(v, 0.0), min(clear - h, 6 * MM))
            if not push:
                break
            for v, amt in push.items():
                v.co = v.co + v.normal * amt
            log(f"poke-out round {rnd}: {len(push)} shell vertices eased out")


def cut_shell(fr, name, keep, offset_mm, relax=6, subdiv=0):
    """Faces of the body whose centre (standing coords) passes keep(s, dom),
    as a new bmesh in armature space: cut edges relaxed along the surface and
    re-projected, pushed off the skin by offset_mm."""
    me = fr.body.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.transform(fr.A)
    # the body's own skin weights must not ride along: their group indices
    # mean nothing on the new object (set_weights gives it its own)
    for dl in list(bm.verts.layers.deform.values()):
        bm.verts.layers.deform.remove(dl)
    bm.faces.ensure_lookup_table()
    dom = fr.dom
    gone = []
    for f in bm.faces:
        c = fr.std(f.calc_center_median())
        d = [dom[v.index] for v in f.verts]
        if not keep(c, d):
            gone.append(f)
    bmesh.ops.delete(bm, geom=gone, context='FACES')
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context='VERTS')
    # drop slivers: faces hanging on by one edge make ragged cut lines
    for _ in range(3):
        thin = [f for f in bm.faces if sum(1 for e in f.edges if e.is_boundary) >= 2]
        if not thin:
            break
        bmesh.ops.delete(bm, geom=thin, context='FACES')
        loose = [v for v in bm.verts if not v.link_faces]
        bmesh.ops.delete(bm, geom=loose, context='VERTS')
    if subdiv:
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=subdiv, use_grid_fill=True)
    # relax the cut edges along themselves, then pull everything back onto the skin
    for _ in range(relax):
        for loop in boundary_loops(bm):
            n = len(loop)
            if n < 4:
                continue
            new = [(loop[i - 1].co + loop[i].co * 2 + loop[(i + 1) % n].co) / 4 for i in range(n)]
            for v, p in zip(loop, new):
                v.co = p
        for v in bm.verts:
            loc, nrm, _i, _d = fr.bvh.find_nearest(v.co)
            if loc is not None:
                v.co = loc
    bm.normal_update()
    off = offset_mm * MM
    # Push off the skin along the surface normal - but the Tripo mesh's normals
    # are not consistently oriented, so each one is flipped to point away from
    # the axis of the bone that carries that bit of skin.
    bones = fr.arm.data.bones
    moved = []
    for v in bm.verts:
        loc, nrm, _i, _d = fr.bvh.find_nearest(v.co)
        w = fr.weights_at([tuple(v.co)])[0]
        b = bones[fr.wnames[int(np.argmax(w))]]
        h, t = b.head_local, b.tail_local
        seg = t - h
        k = max(0.0, min(1.0, (v.co - h).dot(seg) / max(seg.length_squared, 1e-9)))
        radial = v.co - (h + seg * k)
        radial = radial.normalized() if radial.length > 1e-6 else nrm
        n = v.normal if v.normal.length > 0.5 else nrm
        if n.dot(radial) < 0:
            n = -n
        if abs(n.normalized().dot(radial)) < 0.25:
            n = (n.normalized() + radial).normalized()
        moved.append((v, (loc if loc is not None else v.co) + n.normalized() * off))
    for v, p in moved:
        v.co = p
    # anything that ended up far from the skin was a stray projection: put it back
    stray = 0
    for v in bm.verts:
        loc, nrm, _i, d = fr.bvh.find_nearest(v.co)
        if loc is not None and d > 3.0 * off + 0.05:
            nb = [e.other_vert(v).co for e in v.link_edges]
            v.co = sum(nb, Vector()) / len(nb) if nb else loc
            stray += 1
    log(f"{name}: {len(bm.verts)} verts, {len(bm.faces)} faces cut from the body"
        + (f" ({stray} strays pulled back)" if stray else ""))
    return bm


def shell_object(fr, coll, name, bm, mats, thickness_mm, mat_of=None, same_side=False):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    if mat_of is not None:
        for p in me.polygons:
            p.material_index = mat_of(p)
    shade_smooth(me)
    P = np.array([tuple(v.co) for v in me.vertices])
    W = fr.weights_at(P)
    if same_side:
        # a boot or a glove belongs to one limb: never let a vertex borrow the
        # other side's bones (the feet stand close together at rest)
        left = np.array([n.startswith("mixamorig:Left") for n in fr.wnames])
        right = np.array([n.startswith("mixamorig:Right") for n in fr.wnames])
        for i in range(len(P)):
            mask = right if P[i, 0] > 0 else left
            if W[i, ~mask].sum() > 0:
                W[i, mask] = 0.0
                if W[i].sum() <= 1e-6:
                    # fall back to the dominant bone of this side's twin name
                    pass
    ob = new_object(fr, name, me, coll, W=W, names=fr.wnames)
    sol = ob.modifiers.new("Thickness", 'SOLIDIFY')
    sol.thickness = thickness_mm * MM
    sol.offset = 1.0
    sol.use_rim = True
    # no "even thickness": it blows up on the slivers a cut body mesh has
    sol.use_even_offset = False
    sol.use_quality_normals = True
    sol.material_offset_rim = 0
    return ob


# ------------------------------------------------------------------ landmarks
def landmarks(fr):
    P = fr.pts
    S = np.column_stack([P[:, 0] * 0.01, P[:, 1] * 0.01, (P[:, 2] - fr.sole) * 0.01])
    B = fr.arm.data.bones

    def bone_std(n, tail=False):
        b = B[n]
        return fr.std(b.tail_local if tail else b.head_local)

    pelvis = np.array([d in ("mixamorig:Hips", "mixamorig:Spine") for d in fr.dom])
    mid = S[(np.abs(S[:, 0]) < 0.008) & (S[:, 2] > 0.35) & (S[:, 2] < 0.7)]
    lm = {}
    # the crotch: the lowest midline point that belongs to the pelvis (the
    # inner knees nearly touch the midline in the rest pose, so skip the legs)
    crotch = S[(np.abs(S[:, 0]) < 0.012) & pelvis & (S[:, 2] > 0.3)]
    lm["crotch"] = float(crotch[:, 2].min())
    lm["hip_joint"] = float(bone_std("mixamorig:LeftUpLeg").z)
    lm["ankle"] = float(bone_std("mixamorig:LeftFoot").z)
    lm["wrist_x"] = abs(float(bone_std("mixamorig:LeftHand").x))
    lm["wrist_r_x"] = abs(float(bone_std("mixamorig:RightHand").x))
    front = mid[mid[:, 1] < 0]
    back = mid[mid[:, 1] > 0]
    lm["front_y"] = float(np.median(front[:, 1])) if len(front) else -0.2
    lm["back_y"] = float(np.median(back[:, 1])) if len(back) else -0.07
    log("landmarks (standing, world units): " + ", ".join(f"{k} {v:.4f}" for k, v in lm.items()))
    return lm


# ================================================================== items
def build_caps(fr, coll, mats):
    """Fill the nose, mouth and eye cuts of the body mesh."""
    bm = bmesh.new()
    bm.from_mesh(fr.body.data)
    bm.transform(fr.A)
    uvl = bm.loops.layers.uv.active
    loops = boundary_loops(bm)
    verts, faces, kinds, loopW, uvs = [], [], [], [], []
    for loop in loops:
        if len(loop) < 20:
            continue                    # the odd open edge at the feet
        cen = sum((v.co for v in loop), Vector()) / len(loop)
        s = fr.std(cen)
        kind = "eye" if abs(s.x) > 0.012 else "skin"
        # the inward direction: towards the head's centre
        head = fr.arm.data.bones["mixamorig:Head"]
        axis_c = head.head_local + (head.tail_local - head.head_local) * 0.35
        inward = (axis_c - cen).normalized()
        depth = (4.0 if kind == "eye" else 0.8) * MM
        base = len(verts)
        for v in loop:
            verts.append(v.co.copy())
            loopW.append(fr.W[v.index])
            uvs.append(v.link_loops[0][uvl].uv.copy() if uvl is not None and v.link_loops
                       else Vector((0.5, 0.5)))
        verts.append(cen + inward * depth)
        loopW.append(np.mean([fr.W[v.index] for v in loop], axis=0))
        uvs.append(sum(uvs[base:base + len(loop)], Vector((0.0, 0.0))) / len(loop))
        n = len(loop)
        for i in range(n):
            faces.append((base + i, base + (i + 1) % n, base + n))
            kinds.append(kind)
    bm.free()
    me = mesh_from("Body_Caps", verts, faces)
    uv = me.uv_layers.new(name=fr.body.data.uv_layers.active.name if fr.body.data.uv_layers else "UVMap")
    for poly in me.polygons:
        for li in poly.loop_indices:
            uv.data[li].uv = uvs[me.loops[li].vertex_index]
    me.materials.append(bpy.data.materials["Face_Skin"])
    me.materials.append(mats["cap_dark"])
    for p, k in zip(me.polygons, kinds):
        p.material_index = 0 if k == "skin" else 1
    # face the fans outwards
    bmx = bmesh.new()
    bmx.from_mesh(me)
    bmesh.ops.recalc_face_normals(bmx, faces=bmx.faces[:])
    bmx.to_mesh(me)
    bmx.free()
    shade_smooth(me)
    # borrow the face UVs so the skin texture carries over the cap
    ob = new_object(fr, "Body_Caps", me, coll, W=np.array(loopW), names=fr.wnames)
    log(f"caps: {sum(1 for k in kinds if k == 'skin')} skin and "
        f"{sum(1 for k in kinds if k == 'eye')} socket triangles over {len(loops)} cuts")
    return ob


def build_briefs(fr, coll, mats, lm):
    c = lm["crotch"]

    def keep(s, dom):
        if any(d.startswith(("mixamorig:LeftLeg", "mixamorig:RightLeg", "mixamorig:LeftFoot",
                             "mixamorig:RightFoot", "mixamorig:LeftArm", "mixamorig:RightArm")) for d in dom):
            return False
        ax = abs(s.x)
        if ax > 0.2:
            return False
        back = s.y > 0.0
        top = c + (0.082 if back else 0.070) - 0.010 * min(ax / 0.1, 1.0)
        if s.z > top:
            return False
        # leg opening: from the inner thigh at the crotch up to the hip
        lift = 0.62 if not back else 0.34
        leg = c - 0.004 + max(0.0, ax - 0.012) * lift
        if back:
            leg -= 0.012 * min(max(s.y / 0.05, 0.0), 1.0)
        return s.z >= leg

    bm = cut_shell(fr, "Briefs", keep, offset_mm=1.6, relax=8)
    return shell_object(fr, coll, "Briefs", bm, [mats["briefs"]], 1.2)


def build_boots(fr, coll, mats, lm):
    top = lm["ankle"] + 0.058

    def keep(s, dom):
        return s.z < top and any(d.startswith(("mixamorig:Left", "mixamorig:Right")) and
                                 ("Foot" in d or "Toe" in d or "Leg" in d) for d in dom)

    bm = cut_shell(fr, "AnkleBoots", keep, offset_mm=3.0, relax=6, subdiv=1)
    # a boot, not a foot: smooth away the toes and the ankle's hollows, with a
    # roomier toe box, and no part of the foot left outside the leather
    smooth_envelope(fr, bm, 3.5 * MM, steps=60, extra={"Toe": 9.5 * MM})
    sole_z = 0.0045

    def mat_of(p):
        return 1 if fr.std(p.center).z < sole_z else 0

    return shell_object(fr, coll, "AnkleBoots", bm, [mats["boots"], mats["boot_sole"]], 2.4,
                        mat_of=mat_of, same_side=True)


def build_gloves(fr, coll, mats, lm):
    def keep(s, dom):
        side_x = lm["wrist_x"] if s.x > 0 else lm["wrist_r_x"]
        if abs(s.x) < side_x - 0.030:
            return False
        return all(("Hand" in d or "ForeArm" in d) for d in dom)

    bm = cut_shell(fr, "Gloves", keep, offset_mm=1.2, relax=6)
    return shell_object(fr, coll, "Gloves", bm, [mats["gloves"]], 1.0, same_side=True)


def torus(R, r, nu=48, nv=12):
    verts, faces = [], []
    for i in range(nu):
        a = 2 * math.pi * i / nu
        ca, sa = math.cos(a), math.sin(a)
        for j in range(nv):
            b = 2 * math.pi * j / nv
            rr = R + r * math.cos(b)
            verts.append(Vector((rr * ca, rr * sa, r * math.sin(b))))
    for i in range(nu):
        for j in range(nv):
            a = i * nv + j
            b = ((i + 1) % nu) * nv + j
            c = ((i + 1) % nu) * nv + (j + 1) % nv
            d = i * nv + (j + 1) % nv
            faces.append((a, b, c, d))
    return verts, faces


def frame_matrix(origin, x, y, z):
    M = Matrix((x.normalized(), y.normalized(), z.normalized())).transposed().to_4x4()
    M.translation = origin
    return M


def build_bangle(fr, coll, mats, lm):
    """A bangle round the right forearm just above the wrist, wide enough to sit
    over a glove's cuff."""
    B = fr.arm.data.bones
    fa = B["mixamorig:RightForeArm"]
    hd = B["mixamorig:RightHand"]
    axis = (hd.head_local - fa.head_local).normalized()
    centre = hd.head_local - axis * (0.036 * 100 / 1.0) * 0.5
    # the arm's radius there, from the body
    pts = fr.pts
    rel = pts - np.array(tuple(centre))
    along = rel @ np.array(tuple(axis))
    ring = rel[np.abs(along) < 0.6]
    perp = ring - np.outer(ring @ np.array(tuple(axis)), np.array(tuple(axis)))
    rad = np.linalg.norm(perp, axis=1)
    near = rad[rad < 4.0]
    arm_r = float(np.percentile(near, 90)) if len(near) else 2.0
    R = arm_r + (1.2 + 1.0 + 2.0) * MM + 1.4 * MM
    r = 1.4 * MM * 1.2
    v, f = torus(R, r, 56, 12)
    t = Vector((1, 0, 0)) if abs(axis.x) < 0.9 else Vector((0, 1, 0))
    x = axis.cross(t).normalized()
    y = axis.cross(x)
    M = frame_matrix(centre, x, y, axis)
    verts = [M @ p for p in v]
    # a flattened band: squash the tube along the arm
    verts = [centre + (p - centre) - axis * ((p - centre).dot(axis) * -0.8) for p in verts]
    me = mesh_from("GoldBangle", verts, f)
    me.materials.append(mats["gold"])
    shade_smooth(me)
    ob = new_object(fr, "GoldBangle", me, coll, groups={"mixamorig:RightForeArm": 1.0})
    log(f"bangle: arm radius {arm_r / 100:.4f}, ring radius {R / 100:.4f} units")
    return ob


def build_hoops(fr, coll, mats, lm):
    ears = bpy.data.objects.get("Ears_Round")
    A = fr.arm.matrix_world.inverted() @ ears.matrix_world
    pts = [A @ v.co for v in ears.data.vertices]
    head = fr.arm.data.bones["mixamorig:Head"]
    obs = []
    verts_all, faces_all = [], []
    for sgn in (1, -1):
        side = [p for p in pts if p.x * sgn > 0]
        lobe = min(side, key=lambda p: p.z)
        # pierce a little up and in from the very bottom of the lobe
        pierce = lobe + Vector((-sgn * 0.25, -0.1, 0.45)) * (MM * 10)
        R = 7.0 * MM * 1.7
        r = 0.9 * MM * 1.4
        v, f = torus(R, r, 40, 10)
        # hoop in the plane of the side of the head, hanging from the piercing
        M = frame_matrix(pierce - Vector((0, 0, R)), Vector((0, 1, 0)), Vector((0, 0, 1)),
                         Vector((1, 0, 0)))
        base = len(verts_all)
        verts_all += [M @ p for p in v]
        faces_all += [tuple(i + base for i in fc) for fc in f]
        log(f"hoop {'L' if sgn > 0 else 'R'}: lobe {tuple(round(c / 100, 4) for c in lobe)}")
    me = mesh_from("GoldHoops", verts_all, faces_all)
    me.materials.append(mats["gold"])
    shade_smooth(me)
    return new_object(fr, "GoldHoops", me, coll, groups={"mixamorig:Head": 1.0})


def hair_points(fr):
    pts = []
    for name in ("HairBase_LongWaves", "HairCap_LongWaves", "HairRig_LongWaves"):
        ob = bpy.data.objects.get(name)
        if ob is None:
            continue
        A = fr.arm.matrix_world.inverted() @ ob.matrix_world
        co = np.empty(len(ob.data.vertices) * 3)
        ob.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        M = np.array(A)
        pts.append(co @ M[:3, :3].T + M[:3, 3])
    return np.vstack(pts) if pts else None


def build_sunhat(fr, coll, mats, lm):
    """A wide-brimmed straw sun hat worn over the long waves: the crown is a
    dome fitted round the hair (every hair point above the brim stays inside
    it), the brim droops a little, a navy ribbon circles the crown."""
    U = 100.0
    P = hair_points(fr)
    top = float(P[:, 2].max())
    z_brim = top - 0.070 * U                     # a hand's width above the brows
    cap = P[P[:, 2] > z_brim - 0.6]
    cx = float((cap[:, 0].max() + cap[:, 0].min()) / 2)
    cy = float((cap[:, 1].max() + cap[:, 1].min()) / 2)
    J, K = 64, 12
    clear = 0.30                                 # ~5 mm (real) over the hair
    th = np.arctan2(cap[:, 1] - cy, cap[:, 0] - cx)
    rr = np.hypot(cap[:, 0] - cx, cap[:, 1] - cy)
    zs = [z_brim + (top - z_brim) * (k / K) for k in range(K + 1)]
    R = np.zeros((K + 1, J))
    for k, z in enumerate(zs):
        slab = np.abs(cap[:, 2] - z) < max((top - z_brim) / K, 0.4) * 1.2
        for j in range(J):
            a = -math.pi + 2 * math.pi * j / J
            d = np.abs((th - a + math.pi) % (2 * math.pi) - math.pi)
            sel = slab & (d < 2 * math.pi / J * 1.5)
            R[k, j] = rr[sel].max() + clear if sel.any() else 0.0
    # fill empty bins from their ring, smooth round and up, never widen upwards
    for k in range(K + 1):
        if (R[k] > 0).any():
            R[k][R[k] == 0] = R[k][R[k] > 0].mean()
    for _ in range(4):
        R = np.maximum(R, 0.25 * np.roll(R, 1, 1) + 0.5 * R + 0.25 * np.roll(R, -1, 1))
    for k in range(K - 1, -1, -1):
        R[k] = np.maximum(R[k], R[k + 1])
    base = R[0].copy()
    verts, faces = [], []

    def ring(radii, z, grow=0.0, lift=0.0):
        out = []
        for j in range(J):
            a = -math.pi + 2 * math.pi * j / J
            out.append(Vector((cx + (radii[j] + grow) * math.cos(a),
                               cy + (radii[j] + grow) * math.sin(a), z + lift)))
        return out

    # brim: from its drooping edge in to the crown's base, then up the crown
    brim_w = 0.058 * U                           # ~10 cm real
    rings = [ring(base, z_brim, brim_w, -0.010 * U),
             ring(base, z_brim, brim_w * 0.6, -0.0045 * U),
             ring(base, z_brim, brim_w * 0.25, -0.001 * U),
             ring(base, z_brim)]
    for k in range(1, K + 1):
        # round the crown off towards its top
        t = k / K
        shrink = 1.0 - 0.28 * t ** 3
        rings.append(ring(R[k] * shrink, zs[k] + 0.35 * t))
    for rg in rings:
        verts += rg
    NR = len(rings)
    for k in range(NR - 1):
        for j in range(J):
            jj = (j + 1) % J
            faces.append((k * J + j, k * J + jj, (k + 1) * J + jj, (k + 1) * J + j))
    c = len(verts)
    verts.append(Vector((cx, cy, zs[-1] + 0.55)))
    last = (NR - 1) * J
    for j in range(J):
        faces.append((last + j, last + (j + 1) % J, c))
    me = mesh_from("SunHat", verts, faces)
    me.materials.append(mats["straw"])
    me.materials.append(mats["ribbon"])
    ribbon_top = zs[0] + 0.022 * U
    for poly in me.polygons:
        k = poly.vertices[0] // J
        if 3 <= k and poly.center.z < ribbon_top and len(poly.vertices) == 4:
            poly.material_index = 1
    bmx = bmesh.new()
    bmx.from_mesh(me)
    bmesh.ops.recalc_face_normals(bmx, faces=bmx.faces[:])
    bmx.to_mesh(me)
    bmx.free()
    shade_smooth(me)
    ob = new_object(fr, "SunHat", me, coll, groups={"mixamorig:Head": 1.0})
    sol = ob.modifiers.new("Thickness", 'SOLIDIFY')
    sol.thickness = 1.4 * MM
    sol.offset = 1.0
    sol.use_even_offset = False
    log(f"sun hat: crown base {2 * base.max() / U:.3f} units across, brim "
        f"{2 * (base.max() + brim_w) / U:.3f}, from {(z_brim - fr.sole) / U:.3f} to "
        f"{(zs[-1] - fr.sole) / U:.3f} (hair top {(top - fr.sole) / U:.3f})")
    return ob


# ------------------------------------------------------------------ carried
def posed_grip(fr):
    """Where the fists close and which way things leave them, in each hand
    bone's REST frame (armature space): the grip centre, the blade axis and the
    knuckle direction, from the carry pose of the actions."""
    sk = SA.Skel(fr.arm)
    ref = SA.Reference(sk, fr.body)
    sk._ref_pose = ref.pose
    hands = SA.hand_setup(sk)
    basis = dict(ref.basis)
    for key, _, _ in SA.SIDES:
        SA.apply_ops(sk, basis, SA.finger_ops(hands, key, SA.FIST[key]))
    pose = sk.fk(basis)
    out = {}
    for key, side, _ in SA.SIDES:
        hn = f"mixamorig:{side}Hand"
        mcp = [pose[f"mixamorig:{side}Hand{f}1"].translation for f in SA.FINGERS]
        dip = [pose[f"mixamorig:{side}Hand{f}3"].translation for f in SA.FINGERS]
        pip = [pose[f"mixamorig:{side}Hand{f}2"].translation for f in SA.FINGERS]
        c_posed = (sum(mcp, Vector()) + sum(dip, Vector()) + sum(pip, Vector()) * 0.5) / (
            len(mcp) + len(dip) + 0.5 * len(pip))
        gap = (sum(mcp, Vector()) / 4 - sum(dip, Vector()) / 4).length
        to_rest = sk.rest[hn] @ pose[hn].inverted()
        c_rest = to_rest @ c_posed
        out[key] = dict(centre=c_rest, blade=hands[key]["blade"], hdir=hands[key]["hdir"],
                        palm=hands[key]["palm"], radius=0.42 * gap)
        log(f"{side} grip: centre {tuple(round(v, 2) for v in c_rest)} radius "
            f"{0.42 * gap / 100:.4f} units")
    return out, sk, ref, hands


def lathe(profile, n=32):
    """Revolve [(radius, z)] about Z."""
    verts, faces = [], []
    for r, z in profile:
        for i in range(n):
            a = 2 * math.pi * i / n
            verts.append(Vector((r * math.cos(a), r * math.sin(a), z)))
    for k in range(len(profile) - 1):
        for i in range(n):
            j = (i + 1) % n
            faces.append((k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i))
    return verts, faces


def build_sword(fr, coll, mats, grips):
    """A short arming sword, 0.39 units (66 cm) long. Modelled along +Z with
    the edges along X, then set in the right fist: the grip's centre on the
    fist's, the blade along the fist's blade axis, the edges fore and aft."""
    g = grips["r"]
    U = 100.0                                   # armature units per world unit
    grip_r = max(min(g["radius"], 0.0085 * U), 0.0055 * U)
    parts = []
    # blade: diamond section, tapering to a point
    L_blade, w0, t0 = 0.300 * U, 0.021 * U, 0.0042 * U
    zb = 0.036 * U + 0.008 * U                  # fist centre -> guard -> blade root
    nseg = 14
    bv, bf = [], []
    for k in range(nseg + 1):
        u = k / nseg
        z = zb + L_blade * u
        w = w0 * (1.0 - 0.72 * u) if u < 0.88 else w0 * 0.28 * (1.0 - (u - 0.88) / 0.12)
        th = t0 * (1.0 - 0.55 * u)
        bv += [Vector((w, 0, z)), Vector((0, th, z)), Vector((-w, 0, z)), Vector((0, -th, z))]
    for k in range(nseg):
        for i in range(4):
            j = (i + 1) % 4
            bf.append((k * 4 + i, k * 4 + j, (k + 1) * 4 + j, (k + 1) * 4 + i))
    bf.append((0, 3, 2, 1))
    parts.append((bv, bf, "steel"))
    # guard: a flat bar
    gv, gf = box(Vector((0, 0, 0.036 * U + 0.004 * U)), Vector((0.052 * U, 0.009 * U, 0.008 * U)))
    parts.append((gv, gf, "brass"))
    # grip: a lathe, slightly waisted
    prof = [(grip_r * 0.9, -0.035 * U), (grip_r * 1.05, -0.02 * U), (grip_r, 0.0),
            (grip_r * 1.05, 0.02 * U), (grip_r * 0.9, 0.036 * U)]
    lv, lf = lathe(prof, 20)
    parts.append((lv, lf, "grip"))
    # pommel: a squashed sphere below the grip
    pv, pf = lathe([(0.0001, -0.052 * U), (0.010 * U, -0.049 * U), (0.013 * U, -0.043 * U),
                    (0.010 * U, -0.037 * U), (0.0001, -0.035 * U)], 20)
    parts.append((pv, pf, "brass"))

    blade = g["blade"].normalized()
    edge = g["hdir"] - blade * g["hdir"].dot(blade)
    edge.normalize()
    M = frame_matrix(g["centre"], edge, blade.cross(edge), blade)
    return assemble(fr, coll, "Sword", parts, mats, M, {"mixamorig:RightHand": 1.0})


def box(c, size):
    x, y, z = size.x / 2, size.y / 2, size.z / 2
    v = [c + Vector((sx * x, sy * y, sz * z)) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return v, f


def assemble(fr, coll, name, parts, mats, M, groups):
    verts, faces, mi = [], [], []
    names = []
    for v, f, m in parts:
        if m not in names:
            names.append(m)
        base = len(verts)
        verts += [M @ p for p in v]
        faces += [tuple(i + base for i in fc) for fc in f]
        mi += [names.index(m)] * len(f)
    me = mesh_from(name, verts, faces)
    for m in names:
        me.materials.append(mats[m])
    for p, k in zip(me.polygons, mi):
        p.material_index = k
    bmx = bmesh.new()
    bmx.from_mesh(me)
    bmesh.ops.recalc_face_normals(bmx, faces=bmx.faces[:])
    bmx.to_mesh(me)
    bmx.free()
    shade_smooth(me)
    ob = new_object(fr, name, me, coll, groups=groups, preserve_volume=False)
    bev = ob.modifiers.new("Bevel", 'BEVEL')
    bev.width = 0.0012 * 100
    bev.segments = 2
    bev.limit_method = 'ANGLE'
    ob.modifiers.move(len(ob.modifiers) - 1, 0)
    return ob


def build_shield(fr, coll, mats, grips, sk, ref, hands):
    """A round shield, 0.26 units (44 cm) across, on the back of the left
    forearm in the carry pose, its face turned out from the body."""
    U = 100.0
    B = fr.arm.data.bones
    fa, hd = B["mixamorig:LeftForeArm"], B["mixamorig:LeftHand"]
    # carry pose (the idle's) for the forearm and palm, back into the rest frame
    basis = dict(ref.basis)
    SA.apply_ops(sk, basis, SA.arm_ops(sk, hands, "l", 2.5, 13.0, 77.0, SA.FIST["l"]))
    pose = sk.fk(basis)
    fn = "mixamorig:LeftForeArm"
    to_rest = sk.rest[fn] @ pose[fn].inverted()
    e = pose[fn].translation
    w = pose["mixamorig:LeftHand"].translation
    Rh = pose["mixamorig:LeftHand"].to_3x3().normalized() @ sk.rest["mixamorig:LeftHand"].to_3x3().normalized().inverted()
    palm = (Rh @ hands["l"]["palm"]).normalized()
    f = (w - e).normalized()
    out = -(palm - f * palm.dot(f)).normalized()       # the back of the forearm
    R_disc = 0.13 * U
    centre_p = e + (w - e) * 0.55 + out * (0.030 * U + 0.006 * U)
    up = f                                               # the shield's own "up" along the forearm
    side = out.cross(up)
    Mp = frame_matrix(centre_p, side, up, out)            # disc in XY, face along +Z
    M = to_rest @ Mp
    parts = []
    # a gently domed disc: rings of the face and a flat back
    rings = 10
    n = 64
    v, fcs = [], []
    for k in range(rings + 1):
        r = R_disc * k / rings
        z = 0.012 * U * (1 - (k / rings) ** 2)
        for i in range(n):
            a = 2 * math.pi * i / n
            v.append(Vector((r * math.cos(a), r * math.sin(a), z)))
    for k in range(rings):
        for i in range(n):
            j = (i + 1) % n
            fcs.append((k * n + i, (k + 1) * n + i, (k + 1) * n + j, k * n + j))
    back0 = len(v)
    for i in range(n):
        a = 2 * math.pi * i / n
        v.append(Vector((R_disc * math.cos(a), R_disc * math.sin(a), -0.006 * U)))
    v.append(Vector((0, 0, -0.006 * U)))
    cb = len(v) - 1
    for i in range(n):
        j = (i + 1) % n
        fcs.append((rings * n + i, back0 + i, back0 + j, rings * n + j))
        fcs.append((back0 + j, back0 + i, cb))
    parts.append((v, fcs, "wood"))
    # iron rim
    tv, tf = torus(R_disc, 0.006 * U, 64, 10)
    parts.append(([p + Vector((0, 0, 0.001 * U)) for p in tv], tf, "iron"))
    # boss
    bv, bf = lathe([(0.0001, 0.034 * U), (0.018 * U, 0.030 * U), (0.030 * U, 0.020 * U),
                    (0.036 * U, 0.012 * U), (0.040 * U, 0.009 * U)], 32)
    parts.append((bv, bf, "iron"))
    # two iron bands across the planks
    for yy in (-0.07 * U, 0.07 * U):
        hv, hf = box(Vector((0, yy, 0.012 * U * (1 - (abs(yy) / R_disc) ** 2) + 0.001 * U)),
                     Vector((2 * math.sqrt(R_disc ** 2 - yy ** 2) * 0.98, 0.016 * U, 0.003 * U)))
        parts.append((hv, hf, "iron"))
    return assemble(fr, coll, "RoundShield", parts, mats, M, {"mixamorig:LeftForeArm": 1.0})


# ------------------------------------------------------------------ cape
CAPE_ROWS, CAPE_COLS = 22, 26


def build_cape(fr, coll, mats, lm):
    """A short wool cape - a mantle - hung from the shoulders down to the
    hips: a panel behind the upper back, its collar pinned to the chest and
    neck bones; the rest is left to the cloth solver. It stops above the seat
    so the legs never kick it."""
    U = 100.0
    B = fr.arm.data.bones
    neck = B["mixamorig:Neck"].head_local
    sh_l = B["mixamorig:LeftArm"].head_local
    sh_r = B["mixamorig:RightArm"].head_local
    # the back surface of the body along a horizontal slice, sampled by ray
    # casts from behind; the collar follows the shoulders' top
    rows, cols = CAPE_ROWS, CAPE_COLS
    top_z = neck.z - 1.0
    bottom_z = fr.sole + (lm["crotch"] + 0.005) * U
    half_top = abs(sh_l.x - sh_r.x) / 2 + 1.0
    verts = []
    pin = []
    for r in range(rows):
        u = r / (rows - 1)
        z = top_z + (bottom_z - top_z) * u
        # the cape flares out below the shoulders
        half = half_top * (0.55 + 0.45 * min(u / 0.16, 1.0)) + u * 4.5
        for c in range(cols):
            t = c / (cols - 1) * 2 - 1              # -1 right .. +1 left
            x = t * half
            # wrap round the back: distance behind the body grows at the sides
            hit, _n, _i, _d = fr.bvh.ray_cast(Vector((x * 0.9, 40.0, z)), Vector((0, -1, 0)))
            back_y = hit.y if hit is not None else neck.y + 8.0
            y = back_y + 2.4 + 2.5 * u + max(0.0, 0.08 - u) * 20
            if r == 0:
                y = min(y, neck.y + 5.5)
            verts.append(Vector((x, y, z)))
            pin.append(max(0.0, 1.0 - u / 0.07))
    faces = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            a = r * cols + c
            faces.append((a, a + 1, a + cols + 1, a + cols))
    me = mesh_from("Cape", verts, faces)
    me.materials.append(mats["cape"])
    me.materials.append(mats["cape_trim"])
    bmx = bmesh.new()
    bmx.from_mesh(me)
    bmesh.ops.recalc_face_normals(bmx, faces=bmx.faces[:])
    bmx.to_mesh(me)
    bmx.free()
    shade_smooth(me)
    # weights: the collar rides the upper chest and the neck, the panel hangs off
    # them too (the cloth solver takes over below the pin rows)
    W = np.zeros((len(verts), len(fr.wnames)))
    ic = {n: i for i, n in enumerate(fr.wnames)}
    for i in range(len(verts)):
        r = i // cols
        u = r / (rows - 1)
        W[i, ic["mixamorig:Spine2"]] = 0.75 if u < 0.02 else 1.0
        if u < 0.02:
            W[i, ic["mixamorig:Neck"]] = 0.25
    ob = new_object(fr, "Cape", me, coll, W=W, names=fr.wnames, preserve_volume=False)
    g = ob.vertex_groups.new(name="Cape_Pin")
    for i, w in enumerate(pin):
        if w > 0:
            g.add([i], w, 'REPLACE')
    sol = ob.modifiers.new("Thickness", 'SOLIDIFY')
    sol.thickness = 2.5 * MM
    sol.offset = 0.0
    sol.use_rim = True
    sol.material_offset_rim = 1
    ob["cloth_pin_group"] = "Cape_Pin"
    log(f"cape: {rows} x {cols} panel from {(top_z - fr.sole) / U:.3f} down to "
        f"{(bottom_z - fr.sole) / U:.3f}")
    return ob


# ================================================================== main
def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    only = None
    out = None
    for a in argv:
        if a.startswith("items="):
            only = [s for s in a.split("=", 1)[1].split(",") if s]
        elif a.endswith(".blend"):
            out = a
    fr = Frames()
    lm = landmarks(fr)
    mats = item_materials()
    grips = sk = ref = hands = None
    for key in ITEMS:
        if only and key not in only:
            continue
        coll = collection_for(key)
        if key == "caps":
            build_caps(fr, coll, mats)
        elif key == "briefs":
            build_briefs(fr, coll, mats, lm)
        elif key == "boots":
            build_boots(fr, coll, mats, lm)
        elif key == "gloves":
            build_gloves(fr, coll, mats, lm)
        elif key == "bangle":
            build_bangle(fr, coll, mats, lm)
        elif key == "hoops":
            build_hoops(fr, coll, mats, lm)
        elif key == "sunhat":
            build_sunhat(fr, coll, mats, lm)
        elif key == "cape":
            build_cape(fr, coll, mats, lm)
        elif key in ("sword", "shield"):
            if grips is None:
                grips, sk, ref, hands = posed_grip(fr)
                hands = SA.solve_hand_frames(sk, ref, hands)
            if key == "sword":
                build_sword(fr, coll, mats, grips)
            else:
                build_shield(fr, coll, mats, grips, sk, ref, hands)
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
