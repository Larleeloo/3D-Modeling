"""
The multiplayer arcade's room and its arcade cabinet, made in Blender from
code, for Larson's Multiplayer Game. Run it with a Python that has Blender's
bpy module, as the characters are made:

    python arcade_room.py [out_dir] [--new-art]                       # (the bpy module)
    blender --background --python arcade_room.py -- [out_dir] [--new-art]

It writes, to out_dir (export/ by default):

    arcade_cabinet.glb    one arcade cabinet; the game stands one wherever the room marks a cabinet
    arcade_room.glb       the room, decorated, with what the game needs marked in it
    arcade_cabinet.blend, arcade_room.blend    the same, to open and change by hand

and the textures it uses to textures/ (made by arcade_art.py), among them

    textures/cabinet_template.png    the cabinet's art laid flat, each part named and ruled
                                     in 10 cm squares: paint over it (or over the art), save
                                     it as textures/arcade_cabinet_art.png and run this again
                                     (a run keeps the art that is there; --new-art draws the
                                     default art over it)

The game's coordinates are used throughout: metres, y up, the room's front
(its entrance) toward +z, a yaw of 0 facing +z. (glTF is y-up too: Blender's
z-up scene is turned to it as it is exported.)

What the game reads from the room (empties, read by the game's mp/RoomLayout):

    COL_<name>      a solid box players cannot walk through: the empty's cube as scaled
    SPAWN_<n>       where a player appears; custom property "yaw" (degrees)
    CABINET_<n>     where an arcade cabinet stands; "yaw": the way its screen faces,
                    "id": the USE_ marker that is its controls
    USE_<id>        something to walk up to and use: "kind" (cabinet, machine,
                    wardrobe), "label", "radius" (metres) and "facing" (degrees,
                    the way a player faces to use it)

and its point lights (custom property "range": how far, in metres, each reaches).
"""

import math
import os
import sys
import time

import bpy  # (first: bmesh comes with it)
import bmesh
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import arcade_art as ART  # noqa: E402

TEX = os.path.join(HERE, "textures")


def log(*a):
    print("[arcade]", *a, flush=True)


def G(x, y, z):
    """A point in the game's coordinates (y up, +z the room's front) as Blender's (z up)."""
    return Vector((x, -z, y))


def yaw_dir(yaw_deg):
    """The way a yaw faces, in the game's (x, z)."""
    a = math.radians(yaw_deg)
    return math.sin(a), math.cos(a)


# ------------------------------------------------------------------ materials

_images = {}


def image(name):
    if name not in _images:
        img = bpy.data.images.load(os.path.join(TEX, name), check_existing=True)
        img.pack()
        _images[name] = img
    return _images[name]


def material(name, color=(0.8, 0.8, 0.8), rough=0.6, metal=0.0, tex=None, emit=None, strength=0.0,
             emit_tex=False, alpha=None, double=False):
    """A Principled material as the glTF exporter writes it: a colour or a
    texture, how rough and metallic, what light it gives (a colour, or its
    texture when emit_tex) and how strongly, see-through (alpha) or not."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*color, 1.0)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    node = None
    if tex:
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = image(tex)
        nt.links.new(node.outputs["Color"], p.inputs["Base Color"])
    if emit is not None or emit_tex:
        p.inputs["Emission Color"].default_value = (*(emit or (1, 1, 1)), 1.0)
        p.inputs["Emission Strength"].default_value = strength
        if emit_tex and node is not None:
            nt.links.new(node.outputs["Color"], p.inputs["Emission Color"])
    if alpha is not None:
        p.inputs["Alpha"].default_value = alpha
        if hasattr(m, "surface_render_method"):
            m.surface_render_method = 'BLENDED'
        if hasattr(m, "blend_method"):
            m.blend_method = 'BLEND'
    m.use_backface_culling = not double
    return m


# ------------------------------------------------------------------ geometry

class Builder:
    """Faces added in the game's coordinates, each with its material and its
    UVs; made into one mesh object at the end."""

    def __init__(self):
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new("UVMap")
        self.mats = []

    def mat(self, m):
        if m not in self.mats:
            self.mats.append(m)
        return self.mats.index(m)

    def face(self, pts, m, uvs=None, normal=None):
        """A face through pts (game coordinates); turned to face normal (game) if given."""
        pts = [Vector(p) for p in pts]
        if normal is not None:
            n = (pts[1] - pts[0]).cross(pts[2] - pts[0])
            if n.dot(Vector(normal)) < 0:
                pts = pts[::-1]
                if uvs is not None:
                    uvs = uvs[::-1]
        vs = [self.bm.verts.new(G(*p)) for p in pts]
        f = self.bm.faces.new(vs)
        f.material_index = self.mat(m)
        if uvs is not None:
            for loop, uv in zip(f.loops, uvs):
                loop[self.uv].uv = uv
        return f

    def box(self, lo, hi, m, tile=None, swatch=None, faces="all", uv_rect=None, uv_face="+z"):
        """An axis-aligned box from lo to hi (game). tile: its textures in
        metres (a projection from each side), swatch: every face one colour
        of the swatch texture, uv_rect: its uv_face (+z, -x ...) over that
        part of the texture (u0, v0, u1, v1), upright as seen from outside."""
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        sides = {
            "+y": ([(x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)], (0, 1, 0)),
            "-y": ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0)),
            "+x": ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0)),
            "-x": ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (-1, 0, 0)),
            "+z": ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1)),
            "-z": ([(x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)], (0, 0, -1)),
        }
        for key, (pts, n) in sides.items():
            if faces != "all" and key not in faces:
                continue
            self.face(pts, m, self._uvs(pts, n, tile, swatch, uv_rect if key == uv_face else None), n)

    def _uvs(self, pts, n, tile, swatch, rect):
        if swatch is not None:
            return [swatch_uv(swatch)] * len(pts)
        if rect is not None:
            u0, v0, u1, v1 = rect
            # across: the right of someone facing the face; up: up (or, on a top or a bottom, -z)
            if abs(n[1]) > 0.5:
                right, upv = (1, 0, 0), (0, 0, -1 if n[1] > 0 else 1)
            else:
                right, upv = (n[2], 0, -n[0]), (0, 1, 0)
            us = [sum(p[k] * right[k] for k in range(3)) for p in pts]
            vs = [sum(p[k] * upv[k] for k in range(3)) for p in pts]
            return [(u0 + (u1 - u0) * (a - min(us)) / max(1e-9, max(us) - min(us)),
                     v0 + (v1 - v0) * (c - min(vs)) / max(1e-9, max(vs) - min(vs))) for a, c in zip(us, vs)]
        if tile is None:
            return None
        ax = max(range(3), key=lambda i: abs(n[i]))
        if ax == 1:
            return [(p[0] / tile, -p[2] / tile) for p in pts]
        if ax == 0:
            return [((-p[2] if n[0] > 0 else p[2]) / tile, p[1] / tile) for p in pts]
        return [((p[0] if n[2] > 0 else -p[0]) / tile, p[1] / tile) for p in pts]

    def cylinder(self, c, axis, r, length, m, seg=20, caps=True, swatch=None, r2=None):
        """A cylinder (or a cone, r2) from c along axis (game), length long."""
        c, a = Vector(c), Vector(axis).normalized()
        ref = Vector((1, 0, 0)) if abs(a.x) < 0.9 else Vector((0, 0, 1))
        u = a.cross(ref).normalized()
        v = a.cross(u)
        r2 = r if r2 is None else r2
        ring0 = [c + (u * math.cos(2 * math.pi * k / seg) + v * math.sin(2 * math.pi * k / seg)) * r
                 for k in range(seg)]
        ring1 = [c + a * length + (u * math.cos(2 * math.pi * k / seg) + v * math.sin(2 * math.pi * k / seg)) * r2
                 for k in range(seg)]
        for k in range(seg):
            k2 = (k + 1) % seg
            out = ((ring0[k] + ring0[k2]) / 2 - c)
            out = out - a * out.dot(a)
            uv = None if swatch is None else [swatch_uv(swatch)] * 4
            if uv is None:
                uv = [(k / seg, 0), (k / seg + 1 / seg, 0), (k / seg + 1 / seg, 1), (k / seg, 1)]
            self.face([ring0[k], ring0[k2], ring1[k2], ring1[k]], m, uv, out)
        if caps:
            uv = None if swatch is None else [swatch_uv(swatch)] * seg
            self.face(ring1, m, uv, a)
            self.face(ring0, m, uv, -a)

    def sphere(self, c, r, m, seg=16, rings=8, swatch=None, squash=1.0):
        c = Vector(c)
        pts = []
        for j in range(rings + 1):
            th = math.pi * j / rings
            pts.append([c + Vector((math.sin(th) * math.cos(2 * math.pi * k / seg) * r,
                                    math.cos(th) * r * squash,
                                    math.sin(th) * math.sin(2 * math.pi * k / seg) * r)) for k in range(seg)])
        uv = [swatch_uv(swatch)] * 4 if swatch is not None else None
        for j in range(rings):
            for k in range(seg):
                k2 = (k + 1) % seg
                quad = [pts[j][k], pts[j][k2], pts[j + 1][k2], pts[j + 1][k]]
                mid = sum(quad, Vector()) / 4 - c
                if j == 0:
                    self.face([pts[0][k], pts[1][k2], pts[1][k]], m, uv[:3] if uv else None, mid)
                elif j == rings - 1:
                    self.face([pts[j][k], pts[j][k2], pts[j + 1][k]], m, uv[:3] if uv else None, mid)
                else:
                    self.face(quad, m, uv, mid)

    def finish(self, name, coll, smooth_angle=None):
        bmesh.ops.remove_doubles(self.bm, verts=self.bm.verts, dist=1e-5)
        me = bpy.data.meshes.new(name)
        self.bm.to_mesh(me)
        self.bm.free()
        for m in self.mats:
            me.materials.append(m)
        if smooth_angle is not None:
            for p in me.polygons:
                p.use_smooth = True
            if hasattr(me, "set_sharp_from_angle"):
                me.set_sharp_from_angle(angle=math.radians(smooth_angle))
        ob = bpy.data.objects.new(name, me)
        coll.objects.link(ob)
        return ob


SWATCH = [(220, 30, 40), (30, 90, 230), (250, 205, 30), (40, 200, 90), (240, 240, 240), (20, 20, 24),
          (255, 80, 170), (255, 130, 30), (150, 80, 255), (0, 210, 240), (140, 90, 50), (200, 200, 210)]
SW = {n: i for i, n in enumerate(["red", "blue", "yellow", "green", "white", "black", "pink", "orange",
                                  "violet", "cyan", "brown", "grey"])}


def swatch_uv(name):
    i = SW[name] if isinstance(name, str) else name
    return ((i + 0.5) / len(SWATCH), 0.5)


def write_swatch():
    import numpy as np
    from PIL import Image
    a = np.zeros((32, 32 * len(SWATCH), 3), np.uint8)
    for i, c in enumerate(SWATCH):
        a[:, i * 32:(i + 1) * 32] = c
    Image.fromarray(a).save(os.path.join(TEX, "arcade_swatch.png"))


def collection(name):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


def empty(name, coll, at, kind='PLAIN_AXES', size=0.3, scale=None, props=None):
    e = bpy.data.objects.new(name, None)
    e.empty_display_type = kind
    e.empty_display_size = size
    e.location = at
    if scale is not None:
        e.scale = scale
    for k, v in (props or {}).items():
        e[k] = v
    coll.objects.link(e)
    return e


def text_mesh(name, text, size, m, coll, at, yaw_deg, depth=0.02, align='CENTER'):
    """Lettering standing upright at at (game), facing yaw_deg (game), size high."""
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body = text
    cu.size = size
    cu.align_x = align
    cu.align_y = 'CENTER'
    cu.extrude = depth / 2
    cu.resolution_u = 3
    tmp = bpy.data.objects.new(name + "_curve", cu)
    coll.objects.link(tmp)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg))
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    ob.location = G(*at)
    ob.rotation_euler = (math.pi / 2, 0, math.radians(yaw_deg))
    coll.objects.link(ob)
    return ob


def apply_transforms(obs):
    bpy.context.view_layer.update()     # (an object placed since the last update has no world matrix yet)
    for ob in obs:
        if ob.type != 'MESH':
            continue
        mw = ob.matrix_world.copy()
        ob.data.transform(mw)
        ob.matrix_world = ob.matrix_world.Identity(4)


# ------------------------------------------------------------------ the cabinet

# Its side, as seen from its left: (z, y) in metres, z toward the front, from
# the back of its foot round by its front to the back of its top.
CAB_W, CAB_DEPTH, CAB_H = 0.66, 0.82, 1.86
SIDE_T = 0.018
KICK_Z = 0.30
PROFILE = [(-0.41, 0.0), (KICK_Z, 0.0), (KICK_Z, 0.86), (0.41, 0.90), (0.41, 0.98), (0.12, 1.05),
           (-0.02, 1.56), (0.16, 1.60), (0.18, 1.86), (-0.41, 1.86)]


def region_uv(name, s, t):
    """(s, t) across and up a part of the cabinet's art (CABINET in arcade_art) as a UV."""
    x, y, w, h = ART.CABINET[name]
    n = ART.CABINET_SIZE
    return ((x + s * w) / n, 1 - (y + (1 - t) * h) / n)


def make_cabinet(coll):
    """The cabinet: its side panels (the side art, edged in a lit T-moulding),
    the kick panel and coin door, the control panel with a stick and
    buttons, the screen in its bezel, the lit marquee, a black back."""
    art = material("cabinet_art", tex="arcade_cabinet_art.png", rough=0.45)
    marquee = material("cabinet_marquee", tex="arcade_cabinet_art.png", rough=0.3, emit_tex=True, strength=2.2)
    screen = material("cabinet_screen", color=(0.02, 0.02, 0.02), tex="arcade_cabinet_screen.png", rough=0.15,
                      emit_tex=True, strength=1.6)
    body = material("cabinet_body", color=(0.018, 0.016, 0.024), rough=0.5)
    trim = material("cabinet_trim", color=(0.0, 0.55, 0.75), rough=0.35, emit=(0.0, 0.62, 0.85), strength=1.2)
    metal = material("cabinet_metal", color=(0.55, 0.56, 0.6), rough=0.32, metal=0.9)
    coin = material("cabinet_coin", color=(0.9, 0.2, 0.05), emit=(1.0, 0.28, 0.05), strength=5.0)
    plastic = material("cabinet_plastic", tex="arcade_swatch.png", rough=0.3)
    b = Builder()
    zmin, zmax = -CAB_DEPTH / 2, max(p[0] for p in PROFILE)
    half = CAB_W / 2

    def side_uv(z, y):
        return region_uv("SIDE", (z - zmin) / (zmax - zmin), y / CAB_H)

    # the two side panels: the profile, SIDE_T thick
    for sgn in (-1, 1):
        xo, xi = sgn * half, sgn * (half - SIDE_T)
        outer = [(xo, y, z) for z, y in PROFILE]
        inner = [(xi, y, z) for z, y in PROFILE]
        b.face(outer, art, [side_uv(z, y) for z, y in PROFILE], (sgn, 0, 0))
        b.face(inner, body, None, (-sgn, 0, 0))
        n = len(PROFILE)
        for k in range(n):
            k2 = (k + 1) % n
            (za, ya), (zb, yb) = PROFILE[k], PROFILE[k2]
            # (the profile runs anticlockwise in (z, y): out is to the right of each edge)
            out = (0, -(zb - za), (yb - ya))
            b.face([(xo, ya, za), (xo, yb, zb), (xi, yb, zb), (xi, ya, za)], trim, [swatch_uv("cyan")] * 4, out)
    xa, xb = -half + SIDE_T, half - SIDE_T

    def strip(p, q, m, uv_fn, normal):
        (za, ya), (zb, yb) = p, q
        pts = [(xa, ya, za), (xb, ya, za), (xb, yb, zb), (xa, yb, zb)]
        uvs = [uv_fn(0, 0), uv_fn(1, 0), uv_fn(1, 1), uv_fn(0, 1)] if uv_fn else None
        b.face(pts, m, uvs, normal)

    def outward(p, q):
        (za, ya), (zb, yb) = p, q
        return (0, -(zb - za), (yb - ya))         # the front's faces: out is forward and up of the line

    P = PROFILE
    # the kick panel
    strip(P[1], P[2], art, lambda s, t: region_uv("KICK PANEL", s, t), (0, 0, 1))
    # the control panel: under, lip and deck, one strip of the art from bottom to top
    lens = [math.dist(P[2], P[3]), math.dist(P[3], P[4]), math.dist(P[4], P[5])]
    total = sum(lens)
    t0 = 0.0
    for (a, c), ln in zip(((P[2], P[3]), (P[3], P[4]), (P[4], P[5])), lens):
        t1 = t0 + ln / total
        strip(a, c, art, (lambda ta, tb: (lambda s, t: region_uv("CONTROL PANEL", s, ta + (tb - ta) * t)))(t0, t1),
              outward(a, c))
        t0 = t1
    # the bezel, and the screen just in front of it
    strip(P[5], P[6], art, lambda s, t: region_uv("BEZEL", s, t), outward(P[5], P[6]))
    (za, ya), (zb, yb) = P[5], P[6]
    dz, dy = zb - za, yb - ya
    ln = math.hypot(dz, dy)
    nz, ny = dy / ln, -dz / ln
    nz, ny = (nz, ny) if nz > 0 else (-nz, -ny)
    off = 0.004
    sx, s0, s1 = 0.255, 0.11, 0.89
    corners = []
    for s, t in ((0, s0), (1, s0), (1, s1), (0, s1)):
        x = -sx + 2 * sx * s
        corners.append((x, ya + dy * t + ny * off, za + dz * t + nz * off))
    b.face(corners, screen, [(0, 0), (1, 0), (1, 1), (0, 1)], (0, ny, nz))
    # under the marquee, the marquee, the top and the back
    strip(P[6], P[7], body, None, (0, -1, 0.2))
    strip(P[7], P[8], marquee, lambda s, t: region_uv("MARQUEE", s, t), (0, 0.05, 1))
    strip(P[8], P[9], body, None, (0, 1, 0))
    strip(P[9], P[0], body, None, (0, 0, -1))

    # the coin door: a steel plate with two lit slots
    b.box((-0.13, 0.40, KICK_Z), (0.13, 0.74, KICK_Z + 0.016), metal)
    for x in (-0.06, 0.06):
        b.box((x - 0.016, 0.62, KICK_Z + 0.016), (x + 0.016, 0.69, KICK_Z + 0.02), coin)
        b.box((x - 0.003, 0.635, KICK_Z + 0.02), (x + 0.003, 0.675, KICK_Z + 0.022), body)
    b.box((-0.03, 0.46, KICK_Z + 0.016), (0.03, 0.48, KICK_Z + 0.024), metal)

    # the control panel's deck: where along it, and which way is up from it
    (za, ya), (zb, yb) = P[4], P[5]
    ddz, ddy = zb - za, yb - ya
    dl = math.hypot(ddz, ddy)
    up = Vector((0, -ddz / dl, ddy / dl))
    up = up if up.y > 0 else -up

    def deck(x, t):
        return Vector((x, ya + ddy * t, za + ddz * t))

    # the stick: a plate, a shaft and a red ball
    base = deck(-0.13, 0.45)
    b.cylinder(base, up, 0.035, 0.006, plastic, seg=20, swatch="black")
    b.cylinder(base + up * 0.006, up, 0.006, 0.06, metal, seg=10, caps=False)
    b.sphere(base + up * 0.075, 0.019, plastic, seg=14, rings=8, swatch="red")
    # six buttons in two rows, and the two start buttons behind
    for i, (x, t, col) in enumerate(((0.02, 0.56, "red"), (0.085, 0.52, "yellow"), (0.15, 0.48, "blue"),
                                     (0.03, 0.34, "green"), (0.095, 0.30, "pink"), (0.16, 0.26, "orange"))):
        c = deck(x, t)
        b.cylinder(c, up, 0.017, 0.006, plastic, seg=18, swatch="black")
        b.cylinder(c + up * 0.006, up, 0.0135, 0.011, plastic, seg=18, swatch=col)
    for x, col in ((-0.03, "white"), (0.04, "white")):
        c = deck(x, 0.86)
        b.cylinder(c, up, 0.010, 0.008, plastic, seg=14, swatch=col)
    ob = b.finish("arcade_cabinet", coll)
    return ob


# ------------------------------------------------------------------ the room

X0, X1, Z0, Z1, H = -15.0, 15.0, -10.0, 10.0, 4.2
WAINSCOT = 1.1


class Room:
    def __init__(self):
        self.coll = collection("room")
        self.marks = collection("markers")
        self.lights = collection("lights")
        self.b = Builder()          # everything that does not move, in one mesh
        self.ncol = 0
        self.nuse = 0
        self.ncab = 0
        self.m = {
            "carpet": material("carpet", tex="arcade_carpet.png", rough=0.9),
            "wall": material("wall", tex="arcade_wall.png", rough=0.8),
            "wainscot": material("wainscot", tex="arcade_wainscot.png", rough=0.55),
            "ceiling": material("ceiling", tex="arcade_ceiling.png", rough=0.9),
            "black": material("black", color=(0.015, 0.014, 0.02), rough=0.45),
            "panel_light": material("panel_light", color=(0.9, 0.95, 1.0), emit=(0.85, 0.9, 1.0), strength=6.0),
            "chrome": material("chrome", color=(0.75, 0.76, 0.8), rough=0.18, metal=1.0),
            "glass": material("glass", color=(0.55, 0.7, 0.85), rough=0.05, alpha=0.22, double=True),
            "plastic": material("plastic", tex="arcade_swatch.png", rough=0.35),
            "stage": material("stage_tiles", color=(0.05, 0.05, 0.05), tex="arcade_stage.png", rough=0.2,
                              emit_tex=True, strength=1.4),
            "violet": material("violet_paint", color=(0.12, 0.05, 0.22), rough=0.5),
            "counter": material("counter", color=(0.08, 0.03, 0.14), rough=0.35),
            "wood": material("table_top", color=(0.05, 0.05, 0.07), rough=0.25, metal=0.2),
            "cushion": material("cushion", color=(0.42, 0.06, 0.32), rough=0.75),
            "rug": material("rug", color=(0.10, 0.04, 0.20), rough=0.95),
            "night": material("night_outside", color=(0.0, 0.0, 0.0), emit=(0.05, 0.07, 0.22), strength=1.0),
            "mirror": material("mirror", color=(0.85, 0.88, 0.95), rough=0.04, metal=1.0),
            "vending": material("vending_front", color=(0.05, 0.05, 0.05), tex="arcade_vending.png", rough=0.2,
                                emit_tex=True, strength=1.5),
            "tokens": material("token_front", color=(0.05, 0.05, 0.05), tex="arcade_tokens.png", rough=0.2,
                               emit_tex=True, strength=1.5),
            "playfield": material("playfield", color=(0.05, 0.02, 0.1), emit=(0.35, 0.1, 0.6), strength=0.8),
            "hockey": material("hockey_top", color=(0.75, 0.85, 0.95), rough=0.15),
        }
        self.neon = {}

    def neon_mat(self, name, rgb, strength=6.0):
        key = (name, strength)
        if key not in self.neon:
            c = tuple(v / 255 for v in rgb)
            self.neon[key] = material("neon_" + name, color=c, emit=c, strength=strength)
        return self.neon[key]

    # --- what the game reads

    def col(self, name, lo, hi):
        """A solid box (game coordinates)."""
        self.ncol += 1
        c = [(lo[i] + hi[i]) / 2 for i in range(3)]
        h = [(hi[i] - lo[i]) / 2 for i in range(3)]
        empty(f"COL_{name}", self.marks, G(*c), 'CUBE', 1.0, (h[0], h[2], h[1]))

    def spawn(self, n, x, z, yaw):
        empty(f"SPAWN_{n:02d}", self.marks, G(x, 0, z), 'SINGLE_ARROW', 0.5, props={"yaw": float(yaw)})

    def use(self, ident, kind, label, x, z, radius, facing, y=0.0):
        self.nuse += 1
        empty(f"USE_{ident}", self.marks, G(x, y, z), 'SPHERE', 0.25,
              props={"kind": kind, "label": label, "radius": float(radius), "facing": float(facing)})

    def light(self, name, x, y, z, rgb, watts, rng):
        ld = bpy.data.lights.new(name, 'POINT')
        ld.energy = watts
        ld.color = rgb
        ld.shadow_soft_size = 0.3
        ob = bpy.data.objects.new(name, ld)
        ob.location = G(x, y, z)
        ob["range"] = float(rng)
        self.lights.objects.link(ob)

    def cabinet(self, x, z, yaw):
        """An arcade cabinet stands here (the game draws arcade_cabinet.glb), its screen facing yaw."""
        self.ncab += 1
        ident = f"cabinet_{self.ncab:02d}"
        empty(f"CABINET_{self.ncab:02d}", self.marks, G(x, 0, z), 'SINGLE_ARROW', 0.6,
              props={"yaw": float(yaw), "id": ident})
        fx, fz = yaw_dir(yaw)
        self.use(ident, "cabinet", f"Arcade cabinet {self.ncab}", x + fx * 0.85, z + fz * 0.85, 0.95, yaw + 180)

    # --- decorating

    def shell(self):
        b, m = self.b, self.m
        # the floor: carpet, 2.4 m to a repeat
        b.face([(X0, 0, Z0), (X0, 0, Z1), (X1, 0, Z1), (X1, 0, Z0)], m["carpet"],
               [(X0 / 2.4, -Z0 / 2.4), (X0 / 2.4, -Z1 / 2.4), (X1 / 2.4, -Z1 / 2.4), (X1 / 2.4, -Z0 / 2.4)],
               (0, 1, 0))
        # the ceiling
        b.face([(X0, H, Z0), (X1, H, Z0), (X1, H, Z1), (X0, H, Z1)], m["ceiling"],
               [(X0 / 1.2, Z0 / 1.2), (X1 / 1.2, Z0 / 1.2), (X1 / 1.2, Z1 / 1.2), (X0 / 1.2, Z1 / 1.2)], (0, -1, 0))
        # the four walls: panelling below, paint above, faced into the room
        walls = [((X0, Z0), (X1, Z0), (0, 0, 1)), ((X1, Z1), (X0, Z1), (0, 0, -1)),
                 ((X0, Z1), (X0, Z0), (1, 0, 0)), ((X1, Z0), (X1, Z1), (-1, 0, 0))]
        for (ax, az), (bx, bz), n in walls:
            length = math.hypot(bx - ax, bz - az)
            for y0, y1, mat, tile in ((0, WAINSCOT, m["wainscot"], 1.0), (WAINSCOT, H, m["wall"], 2.0)):
                b.face([(ax, y0, az), (bx, y0, bz), (bx, y1, bz), (ax, y1, az)], mat,
                       [(0, y0 / tile), (length / tile, y0 / tile), (length / tile, y1 / tile), (0, y1 / tile)], n)
            # lit strips: pink along the panelling's top, cyan under the ceiling
            for y, name, col in ((WAINSCOT, "pink", ART.PINK), (H - 0.22, "cyan", ART.CYAN)):
                if n[2] != 0:
                    z_lo, z_hi = (az, az + 0.03) if n[2] > 0 else (az - 0.03, az)
                    lo, hi = (X0, y - 0.02, z_lo), (X1, y + 0.02, z_hi)
                else:
                    x_lo, x_hi = (ax, ax + 0.03) if n[0] > 0 else (ax - 0.03, ax)
                    lo, hi = (x_lo, y - 0.02, Z0), (x_hi, y + 0.02, Z1)
                b.box(lo, hi, self.neon_mat(name, col, 4.0))
        # walls the players cannot leave by
        t = 0.4
        self.col("wall_back", (X0 - t, 0, Z0 - t), (X1 + t, H, Z0))
        self.col("wall_front", (X0 - t, 0, Z1), (X1 + t, H, Z1 + t))
        self.col("wall_left", (X0 - t, 0, Z0), (X0, H, Z1))
        self.col("wall_right", (X1, 0, Z0), (X1 + t, H, Z1))
        # ceiling lights: panels of light in a grid, a lamp under each
        for x in (-11.0, -4.5, 2.0, 8.5):
            for z in (-6.5, 0.0, 6.5):
                b.box((x - 0.6, H - 0.05, z - 0.3), (x + 0.6, H, z + 0.3), m["panel_light"], faces=("-y",))
                b.box((x - 0.64, H - 0.06, z - 0.34), (x + 0.64, H - 0.05, z + 0.34), m["chrome"],
                      faces=("-y", "+x", "-x", "+z", "-z"))
                self.light(f"ceiling_{x:+.0f}_{z:+.0f}", x, H - 0.35, z, (0.85, 0.9, 1.0), 120, 9.0)

    def entrance(self):
        """Glass doors in the front wall onto the night, an OPEN sign over them and a mat."""
        b, m = self.b, self.m
        z = Z1 - 0.02
        b.box((-1.7, 0, z - 0.06), (1.7, 2.6, z), m["chrome"], faces=("-z",))
        b.box((-1.6, 0.0, z - 0.07), (1.6, 2.5, z - 0.065), m["night"], faces=("-z",))
        for x0 in (-1.55, 0.02):
            b.box((x0, 0.02, z - 0.12), (x0 + 1.53, 2.46, z - 0.1), m["glass"])
            b.box((x0 + (1.3 if x0 < 0 else 0.15), 0.9, z - 0.18), (x0 + (1.38 if x0 < 0 else 0.23), 1.5, z - 0.12),
                  m["chrome"])
        text_mesh("sign_open", "OPEN", 0.42, self.neon_mat("red", (255, 50, 60), 7.0), self.coll,
                  (0, 2.95, Z1 - 0.06), 180)
        b.box((-1.4, 0.0, Z1 - 1.6), (1.4, 0.012, Z1 - 0.1), m["rug"])
        self.light("entrance", 0, 2.9, Z1 - 1.0, (1.0, 0.85, 0.7), 50, 6.0)

    def signs(self):
        c = self.coll
        text_mesh("sign_larsons", "LARSON'S", 0.42, self.neon_mat("cyan", ART.CYAN, 7.0), c, (-6.4, 3.55, Z0 + 0.06), 0)
        text_mesh("sign_arcade", "ARCADE", 0.85, self.neon_mat("pink", ART.PINK, 7.0), c, (-6.4, 2.75, Z0 + 0.06), 0)
        self.b.box((-9.6, 2.2, Z0), (-3.2, 3.9, Z0 + 0.03), self.m["black"], faces=("+z",))
        self.light("sign_arcade", -6.4, 3.0, Z0 + 0.8, (1.0, 0.3, 0.7), 50, 6.0)
        text_mesh("sign_high_score", "HIGH SCORE", 0.36, self.neon_mat("cyan", ART.CYAN, 7.0), c,
                  (X0 + 0.06, 2.9, -4.5), 90)
        text_mesh("sign_game_on", "GAME ON", 0.4, self.neon_mat("orange", ART.ORANGE, 7.0), c,
                  (X1 - 0.06, 2.9, -3.2), -90)
        self.light("sign_game_on", X1 - 0.8, 2.6, -3.2, (1.0, 0.55, 0.2), 35, 5.0)

    def cabinets(self):
        """The arcade's rows of cabinets: along the back wall, along the left
        wall, and an island of two rows back to back."""
        zb = Z0 + 0.12 + CAB_DEPTH / 2
        xs = [-10.0 + 0.9 * i for i in range(9)]
        for x in xs:
            self.cabinet(x, zb, 0)
        self.col("cabinets_back", (xs[0] - CAB_W / 2, 0, Z0), (xs[-1] + CAB_W / 2, CAB_H, zb + CAB_DEPTH / 2))
        xl = X0 + 0.12 + CAB_DEPTH / 2
        zs = [-7.6 + 0.9 * i for i in range(8)]
        for z in zs:
            self.cabinet(xl, z, 90)
        self.col("cabinets_left", (X0, 0, zs[0] - CAB_W / 2), (xl + CAB_DEPTH / 2, CAB_H, zs[-1] + CAB_W / 2))
        xi = [-9.2 + 0.9 * i for i in range(6)]
        zc = -3.0
        for x in xi:
            self.cabinet(x, zc - CAB_DEPTH / 2 - 0.01, 180)
            self.cabinet(x, zc + CAB_DEPTH / 2 + 0.01, 0)
        self.col("cabinets_island", (xi[0] - CAB_W / 2, 0, zc - CAB_DEPTH - 0.01),
                 (xi[-1] + CAB_W / 2, CAB_H, zc + CAB_DEPTH + 0.01))
        # over the island, a sign hung from the ceiling on two wires
        b = self.b
        cx = (xi[0] + xi[-1]) / 2
        b.box((cx - 1.6, 3.05, zc - 0.06), (cx + 1.6, 3.65, zc + 0.06), self.m["black"])
        for x in (cx - 1.4, cx + 1.4):
            b.cylinder((x, 3.65, zc), (0, 1, 0), 0.006, H - 3.65, self.m["chrome"], seg=6, caps=False)
        text_mesh("sign_player_1", "PLAYER 1", 0.36, self.neon_mat("yellow", ART.YELLOW, 7.0), self.coll,
                  (cx, 3.35, zc + 0.07), 0)
        text_mesh("sign_player_2", "PLAYER 2", 0.36, self.neon_mat("green", ART.GREEN, 7.0), self.coll,
                  (cx, 3.35, zc - 0.07), 180)
        self.light("island_front", cx, 2.9, zc + 1.2, (1.0, 0.9, 0.3), 30, 4.5)
        self.light("island_back", cx, 2.9, zc - 1.2, (0.3, 1.0, 0.6), 30, 4.5)

    def prizes(self):
        """The prize counter in the back right corner: a glass case on a
        violet base, shelves of prizes on the wall behind, the PRIZES sign."""
        b, m = self.b, self.m
        zc0, zc1 = -7.55, -6.85
        b.box((4.6, 0, zc0), (X1, 0.55, zc1), m["counter"])
        b.box((4.6, 0.55, zc0), (X1, 1.0, zc1), m["glass"])
        b.box((4.6, 1.0, zc0 - 0.02), (X1, 1.04, zc1 + 0.02), m["chrome"])
        b.box((4.6, 0, Z0), (5.3, 1.04, zc0), m["counter"])
        for x in (4.62, X1 - 0.02):
            b.box((x - 0.02, 0.55, zc0), (x + 0.02, 1.0, zc1), m["chrome"])
        b.box((4.6, 0.535, zc1 + 0.004), (X1, 0.555, zc1 + 0.03), self.neon_mat("yellow", ART.YELLOW, 4.0))
        self.col("prize_counter", (4.6, 0, zc0), (X1, 1.04, zc1))
        self.col("prize_counter_side", (4.6, 0, Z0), (5.3, 1.04, zc0))
        # prizes in the case
        cols = ["pink", "cyan", "yellow", "green", "violet", "orange", "red", "blue"]
        k = 0
        for x in [5.6 + 0.55 * i for i in range(17)]:
            if x > X1 - 0.4:
                break
            c = cols[k % len(cols)]
            k += 1
            if k % 3 == 0:
                b.box((x - 0.08, 0.56, -7.28), (x + 0.08, 0.72, -7.12), m["plastic"], swatch=c)
            else:
                b.sphere((x, 0.66, -7.2), 0.09, m["plastic"], seg=12, rings=6, swatch=c, squash=1.15)
        # shelves on the back wall, and prizes on them
        for y in (0.9, 1.55, 2.2):
            b.box((5.6, y - 0.03, Z0), (14.6, y, Z0 + 0.42), m["chrome"])
            x = 5.8
            while x < 14.4:
                c = cols[k % len(cols)]
                k += 1
                kind = k % 4
                if kind == 0:
                    b.sphere((x, y + 0.17, Z0 + 0.22), 0.16, m["plastic"], seg=12, rings=6, swatch=c, squash=1.1)
                    b.sphere((x - 0.1, y + 0.33, Z0 + 0.22), 0.05, m["plastic"], seg=8, rings=4, swatch=c)
                    b.sphere((x + 0.1, y + 0.33, Z0 + 0.22), 0.05, m["plastic"], seg=8, rings=4, swatch=c)
                    x += 0.42
                elif kind == 1:
                    b.box((x - 0.14, y, Z0 + 0.08), (x + 0.14, y + 0.4, Z0 + 0.36), m["plastic"], swatch=c)
                    x += 0.36
                elif kind == 2:
                    b.cylinder((x, y, Z0 + 0.22), (0, 1, 0), 0.1, 0.3, m["plastic"], seg=12, swatch=c)
                    x += 0.3
                else:
                    b.sphere((x, y + 0.12, Z0 + 0.22), 0.12, m["plastic"], seg=12, rings=6, swatch=c)
                    x += 0.32
        text_mesh("sign_prizes", "PRIZES", 0.55, self.neon_mat("yellow", ART.YELLOW, 7.0), self.coll,
                  (10.0, 3.1, Z0 + 0.06), 0)
        self.light("prizes", 10.0, 2.7, -8.2, (1.0, 0.85, 0.55), 70, 7.0)
        self.use("prizes", "machine", "Prize counter", 9.5, -6.2, 1.2, 180)
        # the token machine beside the counter
        x, z = 3.85, Z0 + 0.3
        b.box((x - 0.35, 0, Z0 + 0.05), (x + 0.35, 1.7, z + 0.25), m["black"])
        b.box((x - 0.3, 0.75, z + 0.25), (x + 0.3, 1.62, z + 0.26), m["tokens"], faces=("+z",), uv_rect=(0, 0, 1, 1))
        self.col("token_machine", (x - 0.35, 0, Z0), (x + 0.35, 1.7, z + 0.26))
        self.use("tokens", "machine", "Token machine", x, z + 0.95, 0.9, 180)

    def pinball(self):
        """Three pinball tables along the right wall, facing into the room."""
        b, m = self.b, self.m
        for i, z in enumerate((-4.3, -3.2, -2.1)):
            xf, xb = X1 - 1.6, X1 - 0.12        # front (where one stands) and back
            w = 0.36
            for zz in (z - w + 0.04, z + w - 0.04):
                for xx in (xf + 0.08, xb - 0.08):
                    b.box((xx - 0.03, 0, zz - 0.03), (xx + 0.03, 0.7, zz + 0.03), m["chrome"])
            # the cabinet, its glass sloping up toward the back
            b.box((xf, 0.7, z - w), (xb, 0.95, z + w), m["black"])
            b.face([(xf + 0.03, 0.951, z - w + 0.03), (xf + 0.03, 0.951, z + w - 0.03),
                    (xb - 0.03, 0.951, z + w - 0.03), (xb - 0.03, 0.951, z - w + 0.03)], m["playfield"], None,
                   (0, 1, 0))
            b.box((xf + 0.02, 0.97, z - w + 0.02), (xb - 0.02, 0.975, z + w - 0.02), m["glass"])
            # the backbox, lit
            b.box((xb - 0.18, 0.95, z - w), (xb, 1.85, z + w), m["black"])
            b.box((xb - 0.185, 1.25, z - w + 0.04), (xb - 0.18, 1.8, z + w - 0.04),
                  self.neon_mat(["pink", "cyan", "yellow"][i], [ART.PINK, ART.CYAN, ART.YELLOW][i], 3.0))
            self.use(f"pinball_{i + 1}", "machine", "Pinball", xf - 0.55, z, 0.8, 90)
        self.col("pinball", (X1 - 1.6, 0, -4.3 - 0.36), (X1, 1.85, -2.1 + 0.36))

    def air_hockey(self):
        b, m = self.b, self.m
        cx, cz, lx, lz = 6.3, -0.4, 1.1, 0.62
        for xx in (cx - lx + 0.15, cx + lx - 0.15):
            b.box((xx - 0.12, 0, cz - lz + 0.1), (xx + 0.12, 0.62, cz + lz - 0.1), m["black"])
        b.box((cx - lx, 0.62, cz - lz), (cx + lx, 0.78, cz + lz), m["black"])
        b.face([(cx - lx + 0.06, 0.781, cz - lz + 0.06), (cx - lx + 0.06, 0.781, cz + lz - 0.06),
                (cx + lx - 0.06, 0.781, cz + lz - 0.06), (cx + lx - 0.06, 0.781, cz - lz + 0.06)], m["hockey"], None,
               (0, 1, 0))
        neon = self.neon_mat("cyan", ART.CYAN, 4.0)
        b.box((cx - 0.01, 0.782, cz - lz + 0.06), (cx + 0.01, 0.784, cz + lz - 0.06), self.neon_mat("pink", ART.PINK, 4.0))
        for zz in (cz - lz, cz + lz - 0.04):
            b.box((cx - lx, 0.78, zz), (cx + lx, 0.84, zz + 0.04), neon)
        for xx in (cx - lx, cx + lx - 0.04):
            b.box((xx, 0.78, cz - lz), (xx + 0.04, 0.84, cz + lz), neon)
        b.cylinder((cx - 0.6, 0.782, cz + 0.1), (0, 1, 0), 0.05, 0.03, m["plastic"], seg=14, swatch="red")
        b.cylinder((cx + 0.7, 0.782, cz - 0.15), (0, 1, 0), 0.05, 0.03, m["plastic"], seg=14, swatch="blue")
        b.cylinder((cx + 0.1, 0.782, cz), (0, 1, 0), 0.03, 0.006, m["plastic"], seg=12, swatch="black")
        self.col("air_hockey", (cx - lx, 0, cz - lz), (cx + lx, 0.84, cz + lz))
        self.use("air_hockey", "machine", "Air hockey", cx - lx - 0.5, cz, 0.9, 90)

    def stage(self):
        """A lit dance floor, a step up, speakers either side and lights over it."""
        b, m = self.b, self.m
        x0, x1, z0, z1, h = 8.0, 12.8, 3.4, 8.2, 0.25
        b.box((x0, 0, z0), (x1, h - 0.01, z1), m["black"], faces=("+x", "-x", "+z", "-z"))
        b.face([(x0, h, z0), (x0, h, z1), (x1, h, z1), (x1, h, z0)], m["stage"],
               [(0, 1), (0, 0), (1, 0), (1, 1)], (0, 1, 0))
        neon = self.neon_mat("violet", ART.VIOLET, 5.0)
        b.box((x0 - 0.02, h - 0.04, z0 - 0.02), (x1 + 0.02, h, z0), neon)
        b.box((x0 - 0.02, h - 0.04, z1), (x1 + 0.02, h, z1 + 0.02), neon)
        b.box((x0 - 0.02, h - 0.04, z0), (x0, h, z1), neon)
        self.col("stage", (x0, 0, z0), (x1, h, z1))
        for z in (z0 + 0.3, z1 - 0.3):
            b.box((13.4, 0, z - 0.3), (14.0, 1.5, z + 0.3), m["black"])
            for y, r in ((0.45, 0.2), (1.1, 0.11)):
                b.cylinder((13.39, y, z), (-1, 0, 0), r, 0.01, m["chrome"], seg=18)
            self.col(f"speaker_{z:+.0f}", (13.4, 0, z - 0.3), (14.0, 1.5, z + 0.3))
        text_mesh("sign_dance", "DANCE", 0.6, self.neon_mat("pink", ART.PINK, 7.0), self.coll, (X1 - 0.06, 2.9, 5.8),
                  -90)
        self.light("stage_pink", 9.2, 3.2, 4.6, (1.0, 0.2, 0.7), 55, 5.5)
        self.light("stage_cyan", 11.6, 3.2, 7.0, (0.1, 0.8, 1.0), 55, 5.5)
        self.light("stage_yellow", 10.4, 3.2, 5.8, (1.0, 0.85, 0.2), 35, 5.0)

    def snacks(self):
        """Two vending machines on the left wall, tables and stools before them."""
        b, m = self.b, self.m
        for z in (2.55, 3.75):
            b.box((X0, 0, z - 0.55), (X0 + 0.85, 1.9, z + 0.55), m["black"])
            b.box((X0 + 0.85, 0.12, z - 0.5), (X0 + 0.86, 1.85, z + 0.5), m["vending"], faces=("+x",),
                  uv_rect=(0, 0, 1, 1), uv_face="+x")
        self.col("vending", (X0, 0, 2.0), (X0 + 0.86, 1.9, 4.3))
        self.use("vending", "machine", "Snack machine", X0 + 1.6, 3.15, 1.0, -90)
        text_mesh("sign_snacks", "SNACKS", 0.4, self.neon_mat("green", ART.GREEN, 7.0), self.coll,
                  (X0 + 0.06, 2.75, 3.15), 90)
        self.light("snacks", X0 + 1.0, 2.6, 3.15, (0.4, 1.0, 0.6), 30, 4.5)
        tables = [(-11.6, 2.3), (-11.6, 5.1), (-9.3, 3.7)]
        for i, (x, z) in enumerate(tables):
            b.cylinder((x, 0, z), (0, 1, 0), 0.22, 0.02, m["chrome"], seg=20)
            b.cylinder((x, 0.02, z), (0, 1, 0), 0.03, 0.7, m["chrome"], seg=10, caps=False)
            b.cylinder((x, 0.72, z), (0, 1, 0), 0.42, 0.04, m["wood"], seg=28)
            b.cylinder((x, 0.755, z), (0, 1, 0), 0.425, 0.01, self.neon_mat("cyan", ART.CYAN, 3.0), seg=28)
            self.col(f"table_{i + 1}", (x - 0.42, 0, z - 0.42), (x + 0.42, 0.76, z + 0.42))
            for k in range(3):
                a = 2 * math.pi * k / 3 + i
                sx, sz = x + 0.72 * math.cos(a), z + 0.72 * math.sin(a)
                b.cylinder((sx, 0.0, sz), (0, 1, 0), 0.03, 0.6, m["chrome"], seg=8, caps=False)
                b.cylinder((sx, 0.6, sz), (0, 1, 0), 0.19, 0.08, m["cushion"], seg=18)

    def lounge(self):
        """A sofa against the front wall, a low table and a rug, right of the doors."""
        b, m = self.b, self.m
        x0, x1 = 3.6, 6.8
        zb = Z1 - 0.1
        b.box((x0, 0, zb - 0.9), (x1, 0.42, zb), m["cushion"])
        b.box((x0, 0.42, zb - 0.22), (x1, 0.95, zb), m["cushion"])
        for xx in (x0, x1 - 0.2):
            b.box((xx, 0.42, zb - 0.9), (xx + 0.2, 0.68, zb), m["cushion"])
        b.box((x0 + 0.1, 0.0, zb - 2.9), (x1 - 0.1, 0.012, zb - 0.95), m["rug"])
        b.box((4.5, 0.012, 8.0), (5.9, 0.42, 8.6), m["wood"])
        self.col("sofa", (x0, 0, zb - 0.9), (x1, 0.95, Z1))
        self.col("low_table", (4.5, 0, 8.0), (5.9, 0.42, 8.6))

    def claw(self):
        """A claw machine by the doors: lit plush in a glass box, the claw over it."""
        b, m = self.b, self.m
        cx, cz, s = -4.2, 8.85, 0.5
        b.box((cx - s, 0, cz - s), (cx + s, 0.9, cz + s), m["counter"])
        b.box((cx - s + 0.1, 0.25, cz - s - 0.005), (cx + s - 0.1, 0.75, cz - s), self.neon_mat("pink", ART.PINK, 2.0),
              faces=("-z",))
        b.box((cx - s, 0.9, cz - s), (cx + s, 1.9, cz + s), m["glass"])
        b.box((cx - s, 1.9, cz - s), (cx + s, 2.15, cz + s), m["counter"])
        b.box((cx - s + 0.05, 1.95, cz - s - 0.005), (cx + s - 0.05, 2.1, cz - s), self.neon_mat("yellow", ART.YELLOW, 4.0),
              faces=("-z",))
        cols = ["pink", "cyan", "yellow", "green", "violet", "orange"]
        k = 0
        for i in range(4):
            for j in range(4):
                x, z = cx - 0.33 + 0.22 * i, cz - 0.33 + 0.22 * j
                b.sphere((x, 0.98 + 0.04 * ((i + j) % 2), z), 0.1, m["plastic"], seg=10, rings=6,
                         swatch=cols[k % len(cols)])
                k += 1
        b.cylinder((cx + 0.1, 1.9, cz), (0, -1, 0), 0.008, 0.45, m["chrome"], seg=6, caps=False)
        b.cylinder((cx + 0.1, 1.45, cz), (0, -1, 0), 0.04, 0.06, m["chrome"], seg=12)
        for k in range(3):
            a = 2 * math.pi * k / 3
            b.cylinder((cx + 0.1, 1.39, cz), (math.cos(a) * 0.5, -1, math.sin(a) * 0.5), 0.006, 0.12, m["chrome"],
                       seg=6, caps=False)
        self.col("claw_machine", (cx - s, 0, cz - s), (cx + s, 2.15, cz + s))
        self.use("claw", "machine", "Claw machine", cx, cz - s - 0.6, 0.9, 0)
        self.light("claw", cx, 1.75, cz, (1.0, 0.95, 0.9), 6, 1.6)

    def mirror(self):
        """A tall mirror on the front wall, lit round its edge: where a player changes their look."""
        b, m = self.b, self.m
        cx, z = -7.5, Z1 - 0.02
        b.box((cx - 0.55, 0.15, z - 0.04), (cx + 0.55, 2.35, z), m["black"])
        b.box((cx - 0.5, 0.2, z - 0.045), (cx + 0.5, 2.3, z - 0.04), m["mirror"], faces=("-z",))
        neon = self.neon_mat("cyan", ART.CYAN, 5.0)
        b.box((cx - 0.56, 0.14, z - 0.06), (cx + 0.56, 0.17, z - 0.04), neon)
        b.box((cx - 0.56, 2.33, z - 0.06), (cx + 0.56, 2.36, z - 0.04), neon)
        b.box((cx - 0.56, 0.14, z - 0.06), (cx - 0.53, 2.36, z - 0.04), neon)
        b.box((cx + 0.53, 0.14, z - 0.06), (cx + 0.56, 2.36, z - 0.04), neon)
        text_mesh("sign_style", "STYLE", 0.36, self.neon_mat("pink", ART.PINK, 7.0), self.coll, (cx, 2.75, Z1 - 0.06),
                  180)
        self.use("mirror", "wardrobe", "Mirror", cx, Z1 - 0.9, 1.0, 0)
        self.light("mirror", cx, 2.5, Z1 - 0.7, (0.6, 0.9, 1.0), 25, 4.0)

    def pillars(self):
        b, m = self.b, self.m
        for i, (x, z) in enumerate(((1.4, -3.0), (1.4, 3.6))):
            b.box((x - 0.3, 0, z - 0.3), (x + 0.3, H, z + 0.3), m["violet"], faces=("+x", "-x", "+z", "-z"))
            for y, col, name in ((1.1, ART.PINK, "pink"), (3.2, ART.CYAN, "cyan")):
                b.box((x - 0.32, y - 0.03, z - 0.32), (x + 0.32, y + 0.03, z + 0.32), self.neon_mat(name, col, 5.0),
                      faces=("+x", "-x", "+z", "-z"))
            self.col(f"pillar_{i + 1}", (x - 0.3, 0, z - 0.3), (x + 0.3, H, z + 0.3))

    def posters(self):
        """Posters in frames on the walls, for games the arcade does not have yet."""
        b, m = self.b, self.m
        spots = [("drive", X0, 2.5, -6.0, 90), ("robots", X0, 2.5, -1.6, 90), ("space", X0, 2.5, 6.8, 90),
                 ("space", -11.5, 2.4, Z1, 180), ("drive", -1.0, 2.4, Z0, 0), ("robots", X1, 2.4, 0.4, -90),
                 ("drive", X1, 2.4, -6.0, -90)]
        mats = {}
        for i, (kind, x, y, z, yaw) in enumerate(spots):
            if kind not in mats:
                mats[kind] = material(f"poster_{kind}", tex=f"arcade_poster_{kind}.png", rough=0.4)
            fx, fz = yaw_dir(yaw)
            rx, rz = fz, -fx            # the poster's right, seen from the room
            w, hh = 0.42, 0.62
            o = 0.03
            c = Vector((x + fx * o, y, z + fz * o))
            r = Vector((rx, 0, rz))
            corners = [c - r * w + Vector((0, -hh, 0)), c + r * w + Vector((0, -hh, 0)),
                       c + r * w + Vector((0, hh, 0)), c - r * w + Vector((0, hh, 0))]
            b.face(corners, mats[kind], [(0, 0), (1, 0), (1, 1), (0, 1)], (fx, 0, fz))
            wall_pt = Vector((x, y, z))
            fr = [wall_pt - r * (w + 0.04) - Vector((0, hh + 0.04, 0)),
                  wall_pt + r * (w + 0.04) + Vector((0, hh + 0.04, 0)) + Vector((fx, 0, fz)) * 0.025]
            lo = [min(fr[0][k], fr[1][k]) for k in range(3)]
            hi = [max(fr[0][k], fr[1][k]) for k in range(3)]
            b.box(lo, hi, m["black"])

    def bins(self):
        b, m = self.b, self.m
        for i, (x, z) in enumerate(((-8.3, 6.2), (2.6, 8.9), (3.3, -6.4))):
            b.cylinder((x, 0, z), (0, 1, 0), 0.24, 0.8, m["black"], seg=16)
            b.cylinder((x, 0.8, z), (0, 1, 0), 0.25, 0.03, m["chrome"], seg=16)
            self.col(f"bin_{i + 1}", (x - 0.25, 0, z - 0.25), (x + 0.25, 0.83, z + 0.25))

    def spawns(self):
        n = 0
        for z in (5.6, 6.6, 7.6, 8.5):
            for x in (-1.5, -0.5, 0.5, 1.5):
                n += 1
                self.spawn(n, x, z, 180)

    def build(self):
        self.shell()
        self.entrance()
        self.signs()
        self.cabinets()
        self.prizes()
        self.pinball()
        self.air_hockey()
        self.stage()
        self.snacks()
        self.lounge()
        self.claw()
        self.mirror()
        self.pillars()
        self.posters()
        self.bins()
        self.spawns()
        ob = self.b.finish("arcade_room", self.coll)
        log(f"room: {len(ob.data.polygons)} faces, {self.ncol} solid boxes, {self.ncab} cabinets, "
            f"{self.nuse} things to use, {len(self.lights.objects)} lights")
        return ob


# ------------------------------------------------------------------ out

def fresh():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _images.clear()


def export(path, lights):
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', export_yup=True, export_apply=True,
                              export_extras=True, export_lights=lights,
                              export_import_convert_lighting_mode='RAW', export_image_format='AUTO',
                              export_cameras=False, export_animations=False, export_skins=False,
                              export_morph=False, export_vertex_color='NONE')
    log(f"wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def save_blend(path):
    """Saves the scene, its images found from the .blend's folder (so it opens anywhere)."""
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_mainfile(filepath=path, compress=True)
    backup = path + "1"
    if os.path.isfile(backup):
        os.remove(backup)


def main(out_dir, new_art=False):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    paths = ART.write_all(TEX, new_art=new_art)
    write_swatch()
    log(f"textures: {len(paths) + 1} in {TEX}")

    fresh()
    coll = collection("cabinet")
    cab = make_cabinet(coll)
    log(f"cabinet: {len(cab.data.polygons)} faces")
    save_blend(os.path.join(out_dir, "arcade_cabinet.blend"))
    export(os.path.join(out_dir, "arcade_cabinet.glb"), lights=False)

    fresh()
    room = Room()
    room.build()
    texts = [o for o in room.coll.objects if o.name.startswith("sign_")]
    apply_transforms(texts)
    save_blend(os.path.join(out_dir, "arcade_room.blend"))
    export(os.path.join(out_dir, "arcade_room.glb"), lights=True)
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = [a for a in argv if not a.startswith("--")]
    main(args[0] if args else os.path.join(HERE, "export"), new_art="--new-art" in argv)
