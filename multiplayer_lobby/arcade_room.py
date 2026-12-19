"""
The multiplayer arcade's room and its arcade cabinet, made in Blender from
code, for Larson's Multiplayer Game. Run it with a Python that has Blender's
bpy module, as the characters are made:

    python arcade_room.py [out_dir] [--new-art]                       # (the bpy module)
    blender --background --python arcade_room.py -- [out_dir] [--new-art]
    python arcade_room.py [out_dir] --theme=office,medieval,beach     # only those rooms (seconds)

It writes, to out_dir (export/ by default):

    arcade_cabinet.glb    one arcade cabinet; the game stands one wherever the room marks a cabinet
    arcade_room.glb       the room, decorated, with what the game needs marked in it; its floor,
                          walls, ceiling, doors and posters are the object arcade_shell (and the
                          OPEN sign shell_sign_open), what a room unlocked at the prize counter
                          takes the place of
    arcade_theme_<name>.glb   those rooms (office, medieval, beach): see THEMES below
    arcade_cabinet.blend, arcade_room.blend    the same, to open and change by hand

and the textures it uses to textures/ (made by arcade_art.py, and the rooms' by
arcade_theme_art.py), among them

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
                    wardrobe, jukebox, hockey, crane, pinball), "label", "radius" (metres) and "facing"
                    (degrees, the way a player faces to use it); the air hockey table's (kind hockey) is in
                    the middle of its playing surface, at its height, the claw machine's (kind crane)
                    in the middle of its pit's floor, at its height, a pinball table's (kind pinball) on
                    its playfield between the flippers' feet, at its height (and its playfield's
                    measures, for the game's tests: "slope", "length", "left", "outer", "flipper_u",
                    "flipper_w", "saucer_u", "saucer_w")
    SEAT_<id>_<n>   where a player stands to use it: the air hockey table's two ends (0 at -x,
                    1 at +x), the claw machine's controls (0), a pinball table's front (0), "usable",
                    "index" and "yaw" (the way the player faces: down the table, at the claw machine's
                    glass, up the pinball table)
    PORTAL_<to>     a doorway into another room (to: casino, built by casino_room.py): the
                    middle of its sill, "yaw" (the way its front faces: the game draws the
                    other room through it from in front only, and walking through from in
                    front takes one there), "width" and "height" of its opening

and its point lights (custom properties: "range", how far in metres each reaches;
"shell": 1 on the shell's own lamps, which a room unlocked turns off for its own; and
"flicker": 1 on a flame's, which the game makes waver).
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
import pinball_art as PART  # noqa: E402
import pinball_layout as PL  # noqa: E402
import arcade_theme_art as THART  # noqa: E402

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
             emit_tex=False, alpha=None, double=False, base_tex=True):
    """A Principled material as the glTF exporter writes it: a colour or a
    texture, how rough and metallic, what light it gives (a colour, or its
    texture when emit_tex - in the colour emit, if one is given) and how strongly, see-through (alpha: a number,
    blended; 'MASK', cut out where the texture's alpha is under a half) or
    not. base_tex False: the texture only gives light (a sky, a view through
    a window), the colour stays color."""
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
        if base_tex:
            nt.links.new(node.outputs["Color"], p.inputs["Base Color"])
    if emit is not None or emit_tex:
        p.inputs["Emission Color"].default_value = (*(emit or (1, 1, 1)), 1.0)
        p.inputs["Emission Strength"].default_value = strength
        if emit_tex and node is not None:
            if emit is not None:
                # the texture's light in that colour (the exporter writes the colour as the emissive factor)
                mix = nt.nodes.new("ShaderNodeMix")
                mix.data_type = 'RGBA'
                mix.blend_type = 'MULTIPLY'
                mix.inputs["Factor"].default_value = 1.0
                nt.links.new(node.outputs["Color"], mix.inputs["A"])
                mix.inputs["B"].default_value = (*emit, 1.0)
                nt.links.new(mix.outputs["Result"], p.inputs["Emission Color"])
            else:
                nt.links.new(node.outputs["Color"], p.inputs["Emission Color"])
    if alpha == 'MASK':
        if node is not None:
            rnd = nt.nodes.new("ShaderNodeMath")
            rnd.operation = 'ROUND'
            nt.links.new(node.outputs["Alpha"], rnd.inputs[0])
            nt.links.new(rnd.outputs[0], p.inputs["Alpha"])
        alpha = None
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


def text_mesh(name, text, size, m, coll, at, yaw_deg, depth=0.02, align='CENTER', font=None):
    """Lettering standing upright at at (game), facing yaw_deg (game), size high (in Blender's own font, or
    font: a file in fonts/)."""
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body = text
    if font:
        cu.font = bpy.data.fonts.load(os.path.join(HERE, "fonts", font), check_existing=True)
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
# the casino's doorway (Room.casino_door): the middle of its sill (x, z), its opening (width, height) and the
# depth of its jambs in front of the portal (casino_room.py builds the casino's entrance to match)
CASINO_DOOR = (0.2, -6.6)
CASINO_DOOR_W, CASINO_DOOR_H, CASINO_DOOR_HALF = 1.7, 2.7, 0.18
# the room's two pillars (x, z), 0.6 m square, floor to ceiling
PILLARS = ((1.4, -3.0), (1.4, 3.6))
WAINSCOT = 1.1
# the air hockey table (Larsons-Multiplayer-Game's hockey/Rink and mp/HockeyProps must agree): its middle (x, z),
# the height of its playing surface, the surface's half length (along x) and half width inside the rails, each goal's
# half width (a slot in the end rail), the rails' thickness and height over the surface, how far out from the middle
# each end's player stands
HOCKEY_X, HOCKEY_Z, HOCKEY_TOP = 6.3, -0.4, 0.80
HOCKEY_L, HOCKEY_W, HOCKEY_GOAL, HOCKEY_RAIL, HOCKEY_RAIL_H = 1.04, 0.56, 0.15, 0.06, 0.06
HOCKEY_STAND = 1.42
# its score board, hung over it: its middle's height, each of its four faces' distance from the middle, each
# digit's middle that far either side of a face's middle, and a digit's window (width, height)
HOCKEY_BOARD_Y, HOCKEY_BOARD_FACE, HOCKEY_DIGIT_X, HOCKEY_WINDOW = 2.55, 0.33, 0.15, (0.15, 0.26)
# the claw machine (Larsons-Multiplayer-Game's crane/Crane, crane/Machine, mp/CraneView and mp/CraneProps must agree;
# claw_props.py makes what moves in it), measured in its own way: u to the right of its player, w into it, y up from
# its pit's floor. Its pit's floor's middle (x, z) and height (it faces -z, its player facing +z, so u is -x and w
# is +z); half the pit's width and depth inside the glass; the prize chute's opening in the pit's front left corner
# (the player's left) and the clear fence round it (height, thickness); the glass's height; the cabinet's half
# width and depth and its top; the desk (w from and to, its foot and its top); where its player stands (w); where
# the joystick and the drop button stand on the desk (u, w); the rails the claw's bridge runs on (u either side,
# their middle's height); the prize door's floor, where a plush won lies in it (w) and its opening's top
CLAW_X, CLAW_Z, CLAW_FLOOR = -4.2, 9.3, 0.92
CLAW_PIT_U, CLAW_PIT_W, CLAW_CHUTE, CLAW_FENCE_H, CLAW_FENCE_T = 0.55, 0.45, 0.25, 0.15, 0.012
CLAW_GLASS, CLAW_HALF_U, CLAW_HALF_W, CLAW_TOP = 1.0, 0.60, 0.50, 1.33
CLAW_DESK_W0, CLAW_DESK_W1, CLAW_DESK_Y0, CLAW_DESK_Y = -0.82, -0.45, -0.13, 0.03
CLAW_STAND = -0.95
CLAW_STICK, CLAW_BUTTON = (-0.24, -0.70), (0.22, -0.70)
CLAW_RAIL_U, CLAW_RAIL_Y = 0.53, 0.985
CLAW_DOOR_FLOOR, CLAW_DOOR_W, CLAW_DOOR_TOP = -0.70, -0.36, -0.44


def lamp(name, coll, x, y, z, rgb, watts, rng, flicker=False):
    """A point light at (x, y, z) (game), its colour, its power (Blender's watts) and how far it
    reaches (metres, the custom property "range" the game reads); flicker: a flame's (the game makes
    it waver)."""
    ld = bpy.data.lights.new(name, 'POINT')
    ld.energy = watts
    ld.color = rgb
    ld.shadow_soft_size = 0.3
    ob = bpy.data.objects.new(name, ld)
    ob.location = G(x, y, z)
    ob["range"] = float(rng)
    if flicker:
        ob["flicker"] = 1
    coll.objects.link(ob)
    return ob


class Room:
    def __init__(self):
        self.coll = collection("room")
        self.marks = collection("markers")
        self.lights = collection("lights")
        self.b = Builder()          # everything that does not move, in one mesh
        self.sb = Builder()         # but the room's shell (floor, walls, ceiling, their lights, the
        #                             doors, the posters): its own mesh, arcade_shell, which a room
        #                             a player has unlocked takes the place of (arcade_theme_*.glb)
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
            "hockey": material("hockey_top", tex="arcade_hockey.png", rough=0.45, emit_tex=True, strength=0.35),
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

    def use(self, ident, kind, label, x, z, radius, facing, y=0.0, more=None):
        self.nuse += 1
        props = {"kind": kind, "label": label, "radius": float(radius), "facing": float(facing)}
        props.update(more or {})
        empty(f"USE_{ident}", self.marks, G(x, y, z), 'SPHERE', 0.25, props=props)

    def light(self, name, x, y, z, rgb, watts, rng, shell=False):
        """A lamp; shell: one of the shell's, which an unlocked room's own lamps take the place of."""
        ob = lamp(name, self.lights, x, y, z, rgb, watts, rng)
        if shell:
            ob["shell"] = 1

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
        b, m = self.sb, self.m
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
                self.light(f"ceiling_{x:+.0f}_{z:+.0f}", x, H - 0.35, z, (0.85, 0.9, 1.0), 120, 9.0, shell=True)

    def entrance(self):
        """Glass doors in the front wall onto the night, an OPEN sign over them and a mat."""
        b, m = self.sb, self.m
        z = Z1 - 0.02
        b.box((-1.7, 0, z - 0.06), (1.7, 2.6, z), m["chrome"], faces=("-z",))
        b.box((-1.6, 0.0, z - 0.07), (1.6, 2.5, z - 0.065), m["night"], faces=("-z",))
        for x0 in (-1.55, 0.02):
            b.box((x0, 0.02, z - 0.12), (x0 + 1.53, 2.46, z - 0.1), m["glass"])
            b.box((x0 + (1.3 if x0 < 0 else 0.15), 0.9, z - 0.18), (x0 + (1.38 if x0 < 0 else 0.23), 1.5, z - 0.12),
                  m["chrome"])
        text_mesh("shell_sign_open", "OPEN", 0.42, self.neon_mat("red", (255, 50, 60), 7.0), self.coll,
                  (0, 2.95, Z1 - 0.06), 180)
        b.box((-1.4, 0.0, Z1 - 1.6), (1.4, 0.012, Z1 - 0.1), m["rug"])
        self.light("entrance", 0, 2.9, Z1 - 1.0, (1.0, 0.85, 0.7), 50, 6.0, shell=True)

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
        """The three pinball tables along the right wall, facing into the room, played on (Larsons-Multiplayer-Game's
        pinball/Pinball; every measure is pinball_layout's, as the game's pinball/Playfield has it). Each is a
        cabinet on four legs, its playfield inside under the glass, sloping up away from its player, the backbox at
        its back: the backglass lit over the score panel (the game lights the score's digits in its windows:
        mp/PinballProps), a neon line along its top in the table's colour. On the playfield: its art (pinball_art.py:
        each table its own look, painted round the inserts the game lights), the walls round it and the arch over
        its top, the shooter lane's wall and its gate, the top lanes' guides, the pop bumpers' bodies (the game
        draws their caps, lit as they are hit), the housings of the drop targets and the standups (the game draws
        the targets), the saucer, the slingshots, the in- and outlanes' guides, the apron over the drain; the
        flipper buttons in the cabinet's sides. What moves - the balls, the flippers, the plungers - is the game's
        (pinball_props.py).

        Marks: USE_pinball_<n> (kind pinball, the table's name) on the playfield between the flippers' feet, at its
        height, with the playfield's measures (the game's tests hold them to its own); SEAT_pinball_<n>_0 where
        its player stands, in front of the cabinet facing up the table."""
        for i, mz in enumerate(PL.MARK_Z):
            self.pinball_table(i, mz)
        # (the three cabinets solid together: the gaps between them are too narrow to stand in anyway)
        self.col("pinball", (PL.MARK_X - 0.10, 0, PL.MARK_Z[0] + PL.CAB_LEFT - 0.02),
                 (X1, 1.9, PL.MARK_Z[-1] + PL.CAB_RIGHT + 0.02))

    def pinball_table(self, n, mz):
        """Pinball table n (0, 1, 2: pinball_layout.THEMES), its mark's z mz."""
        b = self.b
        title, main, second = PL.THEMES[n]
        mx, my = PL.MARK_X, PL.MARK_Y
        cs, sn = PL.COS, PL.SIN
        tan = sn / cs
        H_AX, W_AX, U_AX = (-sn, cs, 0.0), (cs, sn, 0.0), (0.0, 0.0, 1.0)

        def F(u, w, h=0.0):
            """The playfield's point (u, w), h out of it, in the room."""
            return (mx + PL.along(w, h), my + PL.rise(w, h), mz + u)

        def R(u, a, y):
            """The room's point u across the table, a along the floor from the mark, at height y."""
            return (mx + a, y, mz + u)

        def way(nu, nw, nh):
            return tuple(nu * U_AX[k] + nw * W_AX[k] + nh * H_AX[k] for k in range(3))

        def prism(poly, h0, h1, side, top=None, bottom=None):
            """The polygon poly ((u, w) points, either way round) stood up out of the playfield from h0 to h1: its
            sides in side, its top in top and its foot in bottom (None: open)."""
            area = sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                       for i in range(len(poly)))
            pts = poly if area > 0 else poly[::-1]
            for i in range(len(pts)):
                (ua, wa), (ub, wb) = pts[i], pts[(i + 1) % len(pts)]
                b.face([F(ua, wa, h0), F(ub, wb, h0), F(ub, wb, h1), F(ua, wa, h1)], side, None,
                       way(wb - wa, -(ub - ua), 0))
            if top is not None:
                b.face([F(u, w, h1) for u, w in pts], top, None, H_AX)
            if bottom is not None:
                b.face([F(u, w, h0) for u, w in pts], bottom, None, tuple(-v for v in H_AX))

        def bar(ua, wa, ub, wb, half, h0, h1, mat, top=None):
            """A wall from (ua, wa) to (ub, wb), half as thick either side, from h0 to h1."""
            du, dw = ub - ua, wb - wa
            ln = math.hypot(du, dw)
            pu, pw = -dw / ln * half, du / ln * half
            prism([(ua + pu, wa + pw), (ub + pu, wb + pw), (ub - pu, wb - pw), (ua - pu, wa - pw)], h0, h1, mat,
                  top if top is not None else mat)

        def post(u, w, r, h0, h1, mat, seg=12):
            b.cylinder(F(u, w, h0), H_AX, r, h1 - h0, mat, seg=seg)

        def art(name, s, t):
            """The point (s across, t up: 0..1) of the cabinet art's region name, as a UV."""
            x, y, w, h = PART.PINBALL_CAB[name]
            k_w, k_h = PART.CAB_SIZE
            return ((x + s * w) / k_w, 1 - (y + (1 - t) * h) / k_h)

        # its materials (the shared ones made once)
        if not hasattr(self, "pinball_m"):
            self.pinball_m = {
                "white": material("pinball_plastic", color=(0.86, 0.86, 0.9), rough=0.3),
                "rubber": material("pinball_rubber", color=(0.02, 0.02, 0.025), rough=0.6),
                "steel": material("pinball_steel", color=(0.72, 0.74, 0.78), rough=0.22, metal=1.0),
                "inside": material("pinball_inside", color=(0.02, 0.015, 0.03), rough=0.7),
                "glass": material("pinball_glass", color=(0.05, 0.06, 0.08), rough=0.04, alpha=0.1, double=True),
                "foot": material("pinball_foot", color=(0.03, 0.03, 0.03), rough=0.6),
            }
        pm = self.pinball_m
        c_main = tuple(v / 255 for v in main)
        field = material(f"pinball_field_{n + 1}", tex=f"arcade_pinball_{n + 1}.jpg", rough=0.3, emit_tex=True,
                         strength=0.5)
        cab = material(f"pinball_cabinet_{n + 1}", tex=f"arcade_pinball_{n + 1}_cab.jpg", rough=0.4, emit_tex=True,
                       strength=0.12)
        lit = material(f"pinball_backglass_{n + 1}", tex=f"arcade_pinball_{n + 1}_cab.jpg", rough=0.3, emit_tex=True,
                       strength=1.3)
        panel = material(f"pinball_panel_{n + 1}", tex=f"arcade_pinball_{n + 1}_cab.jpg", rough=0.3, emit_tex=True,
                         strength=0.7)
        wall = material(f"pinball_wall_{n + 1}", color=tuple(v * 0.32 for v in c_main), rough=0.35)
        # (the ledges either side of the playfield and round its arch: dark, a hint of the table's colour)
        wall_top = material(f"pinball_wall_top_{n + 1}", color=tuple(0.045 + v * 0.07 for v in c_main), rough=0.32,
                            emit=c_main, strength=0.025)
        plastic = material(f"pinball_plastic_{n + 1}", color=c_main, rough=0.2, alpha=0.78, emit=c_main, strength=0.6)
        button = material(f"pinball_button_{n + 1}", color=c_main, rough=0.25, emit=c_main, strength=0.8)
        neon = self.neon_mat(f"pinball_{n + 1}", main, 4.0)
        chrome, black = self.m["chrome"], self.m["black"]

        # ---- the cabinet: its sides (the art outside), front (the coin door), back and foot; rails, lockdown bar
        A0, A1, AH = PL.CAB_FRONT, PL.CAB_BACK, PL.HEAD_ALONG
        DEPTH, T = 0.30, 0.018

        def top(a):
            return my + a * tan + PL.SIDE_TOP / cs

        def foot(a):
            return my + a * tan - DEPTH / cs

        uL, uR = PL.CAB_LEFT, PL.CAB_RIGHT
        uLi, uRi = uL + T, uR - T
        y_head = top(AH)
        y_lo, y_hi = foot(A0), y_head
        prof = [(A0, foot(A0)), (A1, foot(A1)), (A1, y_head), (AH, y_head), (A0, top(A0))]
        for u_out, u_in, k in ((uL, uLi, -1), (uR, uRi, 1)):
            # (read from outside: on the left side the front is to the right of someone looking at it)
            uvs = [art("SIDE", (A1 - a) / (A1 - A0) if k < 0 else (a - A0) / (A1 - A0), (y - y_lo) / (y_hi - y_lo))
                   for a, y in prof]
            b.face([R(u_out, a, y) for a, y in prof], cab, uvs, (0, 0, k))
            b.face([R(u_in, a, y) for a, y in prof], pm["inside"], None, (0, 0, -k))
            for (a0, y0), (a1, y1) in ((prof[3], prof[4]), (prof[2], prof[3])):
                b.face([R(u_out, a0, y0), R(u_in, a0, y0), R(u_in, a1, y1), R(u_out, a1, y1)], black, None, (0, 1, 0))
            # the rail along its top, to the backbox
            r0, r1 = (u_out - 0.003, u_in + 0.005) if k < 0 else (u_in - 0.005, u_out + 0.003)
            for (ra, rb) in ((r0, r1),):
                pts = [R(ra, A0, top(A0)), R(rb, A0, top(A0)), R(rb, AH, top(AH)), R(ra, AH, top(AH))]
                up = [R(ra, A0, top(A0) + 0.012), R(rb, A0, top(A0) + 0.012), R(rb, AH, top(AH) + 0.012),
                      R(ra, AH, top(AH) + 0.012)]
                b.face(up, chrome, None, (-sn, cs, 0))
                b.face([pts[0], pts[3], up[3], up[0]], chrome, None, (0, 0, -1))
                b.face([pts[1], pts[2], up[2], up[1]], chrome, None, (0, 0, 1))
                b.face([pts[0], pts[1], up[1], up[0]], chrome, None, (-1, 0, 0))
        # the front: the coin door's art; the back; the foot
        b.face([R(uL, A0, foot(A0)), R(uR, A0, foot(A0)), R(uR, A0, top(A0)), R(uL, A0, top(A0))], cab,
               [art("FRONT", 0, 0), art("FRONT", 1, 0), art("FRONT", 1, 1), art("FRONT", 0, 1)], (-1, 0, 0))
        b.face([R(uL, A1, foot(A1)), R(uR, A1, foot(A1)), R(uR, A1, y_head), R(uL, A1, y_head)], black, None, (1, 0, 0))
        b.face([R(uL, A0, foot(A0)), R(uR, A0, foot(A0)), R(uR, A1, foot(A1)), R(uL, A1, foot(A1))], black, None,
               (0, -1, 0))
        # the lockdown bar over the front
        b.box((mx + A0 - 0.006, top(A0) - 0.006, mz + uL - 0.002),
              (mx + A0 + 0.062, top(A0 + 0.062) + 0.016, mz + uR + 0.002), chrome)
        # the plunger's way out of the front, and the flipper buttons in the sides
        pa, py = PL.along(A0 / cs, PL.BALL), my + PL.rise(A0 / cs, PL.BALL)
        b.cylinder(R(PL.SHOOTER_U, A0 - 0.004, py), (1, 0, 0), 0.024, 0.004, chrome, seg=20)
        for u_out, k in ((uL, -1), (uR, 1)):
            c = F(u_out, PL.BUTTON_W, PL.BUTTON_H)
            b.cylinder(c, (0, 0, k), 0.019, 0.003, chrome, seg=20)
            b.cylinder(c, (0, 0, k), 0.0135, PL.BUTTON_OUT, button, seg=18)
        # the legs, each with its plate under the cabinet and its foot
        for a in (A0 + 0.07, A1 - 0.08):
            for u in (uL + 0.035, uR - 0.035):
                y1 = foot(a)
                b.box((mx + a - 0.021, 0.02, mz + u - 0.021), (mx + a + 0.021, y1, mz + u + 0.021), chrome)
                b.box((mx + a - 0.034, y1 - 0.075, mz + u - 0.034), (mx + a + 0.034, y1, mz + u + 0.034), chrome)
                b.cylinder((mx + a, 0.0, mz + u), (0, 1, 0), 0.02, 0.02, pm["foot"], seg=12)

        # ---- the playfield: its art, and in front of it the floor under the apron and the shooter lane's foot
        b.face([F(PL.LEFT, PL.FOOT), F(PL.OUTER, PL.FOOT), F(PL.OUTER, PL.LENGTH), F(PL.LEFT, PL.LENGTH)], field,
               [(0, 0), (1, 0), (1, 1), (0, 1)], H_AX)
        wf = A0 / cs
        b.face([F(uLi, wf), F(uRi, wf), F(uRi, PL.FOOT), F(uLi, PL.FOOT)], pm["inside"], None, H_AX)
        SH = 0.035
        # the walls either side, up to the arch
        prism([(uLi, wf), (PL.LEFT, wf), (PL.LEFT, PL.ARCH_W), (uLi, PL.ARCH_W)], 0, SH, wall, wall_top)
        prism([(PL.OUTER, wf), (uRi, wf), (uRi, PL.ARCH_W), (PL.OUTER, PL.ARCH_W)], 0, SH, wall, wall_top)
        # the arch: its face round the top, filled out to the cabinet's corners
        cu, cw, ar = PL.ARCH_U, PL.ARCH_W, PL.ARCH_R
        wt = PL.LENGTH + 0.04

        def out_to(th):
            du, dw = math.cos(th), math.sin(th)
            ts = []
            if du < -1e-9:
                ts.append((uLi - cu) / du)
            if du > 1e-9:
                ts.append((uRi - cu) / du)
            if dw > 1e-9:
                ts.append((wt - cw) / dw)
            t = min(t for t in ts if t > 0)
            return cu + du * t, cw + dw * t

        angles = sorted(set([math.pi * k / 40 for k in range(41)]
                            + [math.atan2(wt - cw, uRi - cu), math.atan2(wt - cw, uLi - cu)]))
        for a0, a1 in zip(angles, angles[1:]):
            p0 = (cu + ar * math.cos(a0), cw + ar * math.sin(a0))
            p1 = (cu + ar * math.cos(a1), cw + ar * math.sin(a1))
            q0, q1 = out_to(a0), out_to(a1)
            b.face([F(*p0, SH), F(*p1, SH), F(*q1, SH), F(*q0, SH)], wall_top, None, H_AX)
            mid = (a0 + a1) / 2
            b.face([F(*p0, 0), F(*p1, 0), F(*p1, SH), F(*p0, SH)], wall, None, way(-math.cos(mid), -math.sin(mid), 0))
        # the shooter lane's wall, its post, the gate over its top
        bar(PL.LANE_WALL_U, wf, PL.LANE_WALL_U, PL.LANE_TOP, PL.LANE_WALL_R, 0, SH, wall, wall_top)
        post(PL.LANE_WALL_U, PL.LANE_TOP, 0.0045, 0, SH + 0.006, pm["steel"])
        gu0, gw0, gu1, gw1 = PL.GATE
        bar(gu0, gw0, gu1, gw1, 0.0012, 0.017, 0.020, pm["steel"])
        # each outlane's wall jutting in; the drop targets' housing (the bank's face, a deflector either side); the
        # standups'
        for k in (1, -1):
            prism([(k * PL.LEFT, PL.JUT_W0), (k * PL.JUT_U, PL.JUT_W1), (k * PL.LEFT, PL.JUT_FOOT)], 0, SH, wall, wall_top)
        (la, lwa), (ta, twa), (tb, twb), (lb, lwb) = PL.TARGET_WALLS
        prism([(la, lwa), (ta, twa), (la, twa)], 0, SH, wall, wall_top)
        prism([(lb, lwb), (tb, twb), (lb, twb)], 0, SH, wall, wall_top)
        prism([(PL.LEFT, twb), (PL.BANK_U, twb), (PL.BANK_U, twa), (PL.LEFT, twa)], 0, SH, pm["inside"], wall_top)
        (ra, rwa), (sa, swa), (sb, swb), (rb, rwb) = PL.STANDUP_WALLS
        prism([(ra, rwa), (sa, swa), (ra, swa)], 0, SH, wall, wall_top)
        prism([(rb, rwb), (sb, swb), (rb, swb)], 0, SH, wall, wall_top)
        prism([(PL.STANDUP_U + 0.004, swb), (PL.RIGHT, swb), (PL.RIGHT, swa), (PL.STANDUP_U + 0.004, swa)], 0, SH,
              pm["inside"], wall_top)
        # the top lanes' guides, and the guides between the in- and outlanes: plastic, a post at each end
        guides = [(u, PL.LANE_W0, PL.LANE_W1) for u in PL.LANE_GUIDES]
        guides += [(k * PL.GUIDE_U, PL.GUIDE_W0, PL.GUIDE_W1) for k in (1, -1)]
        for u, w0, w1 in guides:
            bar(u, w0, u, w1, PL.GUIDE_R, 0, 0.022, pm["white"])
            for w in (w0, w1):
                post(u, w, PL.GUIDE_R + 0.0012, 0.004, 0.016, pm["rubber"])
                post(u, w, 0.0028, 0, 0.03, pm["steel"], seg=10)
        # the inlanes' wire guides
        iu0, iw0, iu1, iw1 = PL.INLANE
        for k in (1, -1):
            bar(k * iu0, iw0, k * iu1, iw1, 0.002, 0, 0.02, pm["steel"])
        # the slingshots: white bodies, rubber round them, a post at each corner, a plastic over each
        for k in (1, -1):
            tri = [(k * u, w) for u, w in PL.SLING]
            prism(tri, 0, 0.02, pm["white"], pm["white"])
            for i in range(3):
                (ua, wa), (ub, wb) = tri[i], tri[(i + 1) % 3]
                bar(ua, wa, ub, wb, 0.003, 0.004, 0.016, pm["rubber"])
            for u, w in tri:
                post(u, w, PL.SLING_POST, 0.004, 0.016, pm["rubber"])
                post(u, w, 0.0032, 0, 0.034, pm["steel"], seg=10)
            gu, gw = sum(p[0] for p in tri) / 3, sum(p[1] for p in tri) / 3
            grown = []
            for u, w in tri:
                d = math.hypot(u - gu, w - gw)
                grown.append((u + (u - gu) / d * 0.012, w + (w - gw) / d * 0.012))
            prism(grown, 0.032, 0.035, plastic, plastic)
        # the pop bumpers' bodies: a dark base, the ring the ball meets, the body (the game draws the cap)
        for bu, bw in PL.BUMPERS:
            post(bu, bw, PL.BUMPER_R + 0.006, 0, 0.0015, pm["inside"], seg=24)
            post(bu, bw, PL.BUMPER_R, 0.008, 0.013, pm["steel"], seg=24)
            post(bu, bw, 0.024, 0, 0.034, pm["white"], seg=20)
        # the saucer
        post(PL.SAUCER_U, PL.SAUCER_W, 0.0195, 0, 0.0015, pm["steel"], seg=20)
        post(PL.SAUCER_U, PL.SAUCER_W, 0.0150, 0.0015, 0.0019, pm["inside"], seg=20)
        # the apron over the drain: its top the game's cards, its lip over the ball's way down
        ua1 = PL.LANE_WALL_U + PL.LANE_WALL_R
        prism([(uLi, wf), (ua1, wf), (ua1, 0.035), (uLi, 0.035)], 0.030, 0.042, black, None, pm["inside"])
        b.face([F(uLi, wf, 0.0421), F(ua1, wf, 0.0421), F(ua1, 0.035, 0.0421), F(uLi, 0.035, 0.0421)], cab,
               [art("APRON", 0, 0), art("APRON", 1, 0), art("APRON", 1, 1), art("APRON", 0, 1)], H_AX)
        # the glass, under the rails from the lockdown bar to the backbox
        g0, g1 = (A0 + 0.062 + PL.GLASS_H * sn) / cs, (AH + PL.GLASS_H * sn) / cs
        b.face([F(uLi, g0, PL.GLASS_H), F(uRi, g0, PL.GLASS_H), F(uRi, g1, PL.GLASS_H), F(uLi, g1, PL.GLASS_H)],
               pm["glass"], None, H_AX)

        # ---- the backbox: dark, its face the score panel and the backglass over it, chrome round the glass, neon
        y_top = 1.86
        b.box((mx + AH, y_head, mz + uL), (mx + A1, y_top, mz + uR), black, faces=("+x", "+y", "-y", "+z", "-z"))
        x_face = mx + AH
        b.face([(x_face, y_head, mz + uL), (x_face, y_head, mz + uR), (x_face, y_top, mz + uR),
                (x_face, y_top, mz + uL)], black, None, (-1, 0, 0))
        fu0, fu1 = uL + PART.FACE_IN, uR - PART.FACE_IN
        for name, y0, y1, mat in (("SCORE", PART.SCORE_Y0, PART.SCORE_Y1, panel),
                                  ("BACKGLASS", PART.SCORE_Y1, PART.GLASS_Y1, lit)):
            xf = x_face - 0.0015
            b.face([(xf, my + y0, mz + fu0), (xf, my + y0, mz + fu1), (xf, my + y1, mz + fu1), (xf, my + y1, mz + fu0)],
                   mat, [art(name, 0, 0), art(name, 1, 0), art(name, 1, 1), art(name, 0, 1)], (-1, 0, 0))
        for u0, u1, y0, y1 in ((fu0 - 0.012, fu0, PART.SCORE_Y0, PART.GLASS_Y1),
                               (fu1, fu1 + 0.012, PART.SCORE_Y0, PART.GLASS_Y1),
                               (fu0, fu1, PART.SCORE_Y1 - 0.004, PART.SCORE_Y1 + 0.004),
                               (fu0 - 0.012, fu1 + 0.012, PART.GLASS_Y1, PART.GLASS_Y1 + 0.012)):
            b.box((x_face - 0.006, my + y0, mz + u0), (x_face, my + y1, mz + u1), chrome,
                  faces=("-x", "+y", "-y", "+z", "-z"))
        b.box((x_face - 0.012, y_top - 0.028, mz + uL), (x_face, y_top - 0.012, mz + uR), neon,
              faces=("-x", "+y", "-y", "+z", "-z"))
        for u0, u1 in ((uL, uL + 0.008), (uR - 0.008, uR)):
            b.box((x_face - 0.012, y_head + 0.01, mz + u0), (x_face, y_top - 0.028, mz + u1), neon,
                  faces=("-x", "+z", "-z"))

        # ---- what the game reads: the table to use, where its player stands
        more = {"slope": PL.SLOPE, "length": PL.LENGTH, "left": PL.LEFT, "outer": PL.OUTER,
                "flipper_u": PL.FLIPPER_U, "flipper_w": PL.FLIPPER_W, "saucer_u": PL.SAUCER_U,
                "saucer_w": PL.SAUCER_W}
        self.use(f"pinball_{n + 1}", "pinball", title, mx, mz, 1.0, 90, y=my, more=more)
        empty(f"SEAT_pinball_{n + 1}_0", self.marks, G(mx + PL.STAND, 0.0, mz), 'SINGLE_ARROW', 0.3,
              props={"usable": f"pinball_{n + 1}", "index": 0, "yaw": 90.0})

    def air_hockey(self):
        """The air hockey table, played on (Larsons-Multiplayer-Game's hockey/Rink): its playing surface, the
        rink's 2 L x 2 W inside the rails (textures/arcade_hockey.png: its air holes, the centre line and circle,
        each end's crease); the rails round it in neon, each end's in its player's colour (red at -x, end 0; blue
        at +x, end 1), each goal a slot in its end's rail with a dark chute under it that the puck drops into; a
        pedestal under each end; and over it, hung from the ceiling, the score board - four faces, each with two
        digits' dark windows (the game lights their segments in each end's colour: mp/HockeyProps), AIR HOCKEY
        along its top. The puck and the mallets are the game's (poker_props.glb's hockey_puck, hockey_mallet).
        Marks: USE_air_hockey (kind hockey) in the surface's middle at its height; SEAT_air_hockey_0 and _1 where
        each end's player stands, facing down the table."""
        b, m = self.b, self.m
        cx, cz, top = HOCKEY_X, HOCKEY_Z, HOCKEY_TOP
        L, W, g, t, rh = HOCKEY_L, HOCKEY_W, HOCKEY_GOAL, HOCKEY_RAIL, HOCKEY_RAIL_H
        lx, lz = L + t, W + t                     # the table's outside, half its length and width
        body = top - 0.12                         # the cabinet under the surface: from here up
        red = self.neon_mat("hockey_red", (255, 50, 70), 3.5)
        blue = self.neon_mat("hockey_blue", (40, 130, 255), 3.5)
        cyan = self.neon_mat("cyan", ART.CYAN, 3.0)
        # a pedestal under each end, a lit strip round the cabinet's foot
        for xx in (cx - lx + 0.24, cx + lx - 0.24):
            b.box((xx - 0.15, 0, cz - lz + 0.14), (xx + 0.15, body, cz + lz - 0.14), m["black"])
            b.box((xx - 0.17, 0, cz - lz + 0.12), (xx + 0.17, 0.05, cz + lz - 0.12), m["chrome"])
        b.box((cx - lx, body, cz - lz), (cx + lx, top - 0.004, cz + lz), m["black"])
        for zz in (cz - lz - 0.006, cz + lz):
            b.box((cx - lx, body + 0.02, zz), (cx + lx, body + 0.035, zz + 0.006), cyan)
        # the playing surface
        b.face([(cx - L, top, cz - W), (cx - L, top, cz + W), (cx + L, top, cz + W), (cx + L, top, cz - W)],
               m["hockey"], [(0, 1), (0, 0), (1, 0), (1, 1)], (0, 1, 0))
        # the side rails, and each end's either side of its goal; the goal's chute, its floor a puck's drop down
        for zz in (cz - lz, cz + W):
            b.box((cx - lx, top - 0.004, zz), (cx + lx, top + rh, zz + t), cyan)
        for xx, mat in ((cx - lx, red), (cx + L, blue)):
            b.box((xx, top - 0.004, cz - W), (xx + t, top + rh, cz - g), mat)
            b.box((xx, top - 0.004, cz + g), (xx + t, top + rh, cz + W), mat)
            b.box((xx, body, cz - g), (xx + t, top - 0.0455, cz + g), m["black"])
            # (the chute's back, low behind the puck: it is seen lying there over it)
            out = xx if xx < cx else xx + t - 0.006
            b.box((out, top - 0.0455, cz - g), (out + 0.006, top - 0.012, cz + g), m["black"])
        # the score board, hung over the table: a black box, chrome along its edges, its windows; rods up to the
        # ceiling; AIR HOCKEY along two of its faces' tops
        by, bf = HOCKEY_BOARD_Y, HOCKEY_BOARD_FACE
        ww, wh = HOCKEY_WINDOW
        y0, y1 = by - wh / 2 - 0.07, by + wh / 2 + 0.11
        b.box((cx - bf, y0, cz - bf), (cx + bf, y1, cz + bf), m["black"])
        for yy in (y0, y1 - 0.012):
            b.box((cx - bf - 0.008, yy, cz - bf - 0.008), (cx + bf + 0.008, yy + 0.012, cz + bf + 0.008), m["chrome"])
        glass = material("hockey_board_glass", color=(0.02, 0.02, 0.03), rough=0.15)
        for nx, nz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rx, rz = nz, -nx                          # (the right of someone in front of the face)
            fx, fz = cx + nx * (bf + 0.001), cz + nz * (bf + 0.001)
            for side in (-1, 1):
                mx, mz = fx + rx * side * HOCKEY_DIGIT_X, fz + rz * side * HOCKEY_DIGIT_X
                pts = [(mx - rx * ww / 2, by - wh / 2, mz - rz * ww / 2), (mx + rx * ww / 2, by - wh / 2, mz + rz * ww / 2),
                       (mx + rx * ww / 2, by + wh / 2, mz + rz * ww / 2), (mx - rx * ww / 2, by + wh / 2, mz - rz * ww / 2)]
                b.face(pts, glass, None, (nx, 0, nz))
            # a dash between the two scores, in the neon of the rails
            b.face([(fx - rx * 0.025, by - 0.006, fz - rz * 0.025), (fx + rx * 0.025, by - 0.006, fz + rz * 0.025),
                    (fx + rx * 0.025, by + 0.006, fz + rz * 0.025), (fx - rx * 0.025, by + 0.006, fz - rz * 0.025)],
                   cyan, None, (nx, 0, nz))
        for dz in (-0.18, 0.18):
            b.cylinder((cx, y1, cz + dz), (0, 1, 0), 0.012, H - y1, m["chrome"], seg=8)
        sign = self.neon_mat("cyan", ART.CYAN, 6.0)
        for yaw, (nx, nz) in ((90, (1, 0)), (270, (-1, 0))):
            text_mesh(f"sign_air_hockey_{yaw}", "AIR HOCKEY", 0.06, sign, self.coll,
                      (cx + nx * (bf + 0.004), y1 - 0.06, cz + nz * (bf + 0.004)), yaw, depth=0.004)
        # its lamp hangs from the arcade's own ceiling, so a room unlocked takes it down with the ceiling's
        # (the medieval hall's 21 lamps and the rest kept would be one more than the renderer's 32)
        self.light("air_hockey", cx, 3.2, cz, (0.92, 0.96, 1.0), 40, 4.0, shell=True)
        # what the game reads
        self.col("air_hockey", (cx - lx, 0, cz - lz), (cx + lx, top + rh, cz + lz))
        self.use("air_hockey", "hockey", "Air hockey", cx, cz, 1.85, 90, y=top)
        for i, (sx, yaw) in enumerate(((-1, 90.0), (1, 270.0))):
            empty(f"SEAT_air_hockey_{i}", self.marks, G(cx + sx * HOCKEY_STAND, 0.0, cz), 'SINGLE_ARROW', 0.3,
                  props={"usable": "air_hockey", "index": i, "yaw": yaw})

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

    def jukebox(self):
        """The jukebox, against the right wall between the stage's speakers, under the DANCE sign:
        a cabinet in red lacquer and chrome, its arched crown lit, neon tubes up its sides, a record
        behind glass and the grille the music comes out of. Players walk up to it (from the dance
        floor) and pay a token a song."""
        b, m = self.b, self.m
        xf, xb, zc, w = 14.3, X1 - 0.05, 5.8, 0.5     # its front, its back (at the wall), its middle, half its width
        z0, z1 = zc - w, zc + w
        top = 1.35                                      # where the arch springs from (its crown is w higher)
        red = material("jukebox_red", color=(0.42, 0.03, 0.05), rough=0.28, metal=0.15)
        glow = material("jukebox_glow", color=(0.45, 0.16, 0.04), emit=(1.0, 0.38, 0.08), strength=0.6)
        pink, yellow = self.neon_mat("pink", ART.PINK, 4.0), self.neon_mat("yellow", ART.YELLOW, 4.0)
        cyan, orange = self.neon_mat("cyan", ART.CYAN, 3.0), self.neon_mat("orange", (255, 110, 20), 3.0)

        # the plinth, and the cabinet below the window (its front is the grille and the buttons)
        b.box((xf + 0.03, 0, z0 + 0.03), (xb, 0.1, z1 - 0.03), m["chrome"])
        b.box((xf, 0.1, z0), (xb, 0.98, z1), red)
        # the grille: black cloth behind chrome bars, framed in chrome, a pink tube under it
        gz0, gz1, gy0, gy1 = z0 + 0.12, z1 - 0.12, 0.2, 0.78
        b.box((xf - 0.006, gy0, gz0), (xf, gy1, gz1), m["black"], faces=("-x",))
        for i in range(11):
            z = gz0 + 0.03 + (gz1 - gz0 - 0.06) * i / 10
            b.box((xf - 0.03, gy0, z - 0.011), (xf - 0.006, gy1, z + 0.011), m["chrome"])
        for y in (gy0 - 0.025, gy1):
            b.box((xf - 0.035, y, gz0 - 0.025), (xf, y + 0.025, gz1 + 0.025), m["chrome"])
        for z in (gz0 - 0.025, gz1):
            b.box((xf - 0.035, gy0, z), (xf, gy1, z + 0.025), m["chrome"])
        b.box((xf - 0.03, 0.135, gz0), (xf - 0.005, 0.155, gz1), pink)
        # the selector: a chrome shelf with a row of buttons
        b.box((xf - 0.07, 0.84, z0 + 0.1), (xf, 0.95, z1 - 0.1), m["chrome"])
        cols = ["white", "red", "yellow", "white", "cyan", "pink", "white", "orange", "green", "white"]
        for i, c in enumerate(cols):
            z = z0 + 0.17 + (2 * w - 0.34) * i / (len(cols) - 1)
            b.box((xf - 0.085, 0.87, z - 0.022), (xf - 0.07, 0.92, z + 0.022), m["plastic"], swatch=c)

        # the window: a recess, a record standing in it on its turntable, its arm, the rack either side (no
        # glass: lit from in front, a pane only clouded it)
        wy0, wy1, back = 0.98, top, xf + 0.3
        b.box((xf, wy0, z0), (xb, wy0 + 0.02, z1), red)                     # its floor
        b.box((back, wy0, z0), (xb, wy1, z1), m["black"])                   # its back
        for zz in ((z0, z0 + 0.06), (z1 - 0.06, z1)):
            b.box((xf, wy0, zz[0]), (back, wy1, zz[1]), red)                # its sides
        b.box((xf + 0.02, wy0 + 0.02, zc - 0.17), (back, wy0 + 0.05, zc + 0.17), m["chrome"])
        b.cylinder((back - 0.012, 1.17, zc), (-1, 0, 0), 0.15, 0.01, m["black"], seg=28)
        b.cylinder((back - 0.024, 1.17, zc), (-1, 0, 0), 0.05, 0.004, m["plastic"], seg=18, swatch="red")
        b.cylinder((back - 0.028, 1.17, zc), (-1, 0, 0), 0.008, 0.03, m["chrome"], seg=8)
        b.cylinder((back - 0.03, 1.31, zc + 0.19), (0, -0.55, -0.45), 0.008, 0.2, m["chrome"], seg=8)
        for side in (-1, 1):
            for k in range(7):
                z = zc + side * (0.24 + 0.022 * k)
                b.cylinder((back - 0.17, 1.12, z), (0, 0, 1), 0.11, 0.006, m["black"], seg=22, caps=True)

        # the crown: an arch over it all, lit from within, rimmed in chrome, two neon arcs on its face
        seg = 28

        def arc(r, k):
            a = math.pi * k / seg
            return top + r * math.sin(a), zc + r * math.cos(a)

        for k in range(seg):
            (ya, za), (yb, zb) = arc(w, k), arc(w, k + 1)
            n = (0, (ya + yb) / 2 - top, (za + zb) / 2 - zc)
            b.face([(xf, ya, za), (xb, ya, za), (xb, yb, zb), (xf, yb, zb)], red, None, n)
        b.face([(xf - 0.002, *arc(w - 0.03, k)) for k in range(seg + 1)], glow, None, (-1, 0, 0))

        def band(r0, r1, x, mat):
            for k in range(seg):
                pts = [(x, *arc(r0, k)), (x, *arc(r1, k)), (x, *arc(r1, k + 1)), (x, *arc(r0, k + 1))]
                b.face(pts, mat, None, (-1, 0, 0))

        band(w - 0.03, w + 0.005, xf - 0.012, m["chrome"])
        band(w - 0.09, w - 0.06, xf - 0.016, pink)
        band(0.2, 0.23, xf - 0.016, yellow)
        b.box((xf - 0.016, top, z0 - 0.005), (xf, top + 0.025, z1 + 0.005), m["chrome"])
        # the neon tubes up its front corners, in three colours, with chrome caps
        for z in (z0 + 0.05, z1 - 0.05):
            for (y0, y1), mat in zip(((0.12, 0.5), (0.5, 0.9), (0.9, top)), (orange, yellow, cyan)):
                b.cylinder((xf - 0.02, y0, z), (0, 1, 0), 0.045, y1 - y0, mat, seg=14, caps=False)
            for y in (0.1, 0.48, 0.88, top - 0.02):
                b.cylinder((xf - 0.02, y, z), (0, 1, 0), 0.055, 0.04, m["chrome"], seg=14)
        text_mesh("sign_jukebox", "JUKEBOX", 0.075, m["black"], self.coll, (xf - 0.012, top + 0.32, zc), -90,
                  depth=0.008)

        self.col("jukebox", (xf - 0.08, 0, z0 - 0.01), (X1, top + w, z1 + 0.01))
        self.use("jukebox", "jukebox", "Jukebox", xf - 0.75, zc, 1.1, 90)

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
        """The skill crane by the doors, against the front wall: a candy-pink cabinet, its pit of plush behind glass on
        three sides and its lit back, a gantry for the claw over it (the game draws the claw, the plush, the joystick
        and the drop button: claw_props.py), the prize chute in the pit's front left corner, fenced, down to a door
        in the cabinet's front; the desk out front with the joystick's boot and the button's bezel on it, the lit
        marquee over the glass (the game lights the seconds left in its window), the coin panel.

        Marks: USE_claw (kind crane) at the middle of the pit's floor, at its height; SEAT_claw_0 where its player
        stands, facing it."""
        b, m = self.b, self.m
        X, Z, F = CLAW_X, CLAW_Z, CLAW_FLOOR
        U, W = CLAW_HALF_U, CLAW_HALF_W
        pu, pw, cu, cw = CLAW_PIT_U, CLAW_PIT_W, -CLAW_PIT_U + CLAW_CHUTE, -CLAW_PIT_W + CLAW_CHUTE
        dw0, dw1, dy0, dy = CLAW_DESK_W0, CLAW_DESK_W1, CLAW_DESK_Y0, CLAW_DESK_Y
        base = -F                                         # the room's floor, in the machine's measure

        def P(u, y, w):
            """The machine's (u, y, w) in the game's coordinates."""
            return (X - u, F + y, Z + w)

        def N(u, y, w):
            return (-u, y, w)

        flip = {"+u": "-x", "-u": "+x", "+w": "+z", "-w": "-z", "+y": "+y", "-y": "-y"}

        def box(u0, u1, y0, y1, w0, w1, mat, faces="all", into=b):
            into.box(P(u1, y0, w0), P(u0, y1, w1), mat,
                     faces=faces if faces == "all" else tuple(flip[f] for f in faces))

        def quad(corners, mat, n, region=None, st=(0, 0, 1, 1)):
            """A quad through corners (the machine's: bottom left, bottom right, top right, top left as seen from
            in front), facing n, with st (s0, t0, s1, t1: 0 to 1 across and up) of its art's region on it."""
            uvs = None
            if region is not None:
                x, y, w, h = ART.CLAW[region]
                k = ART.CLAW_SIZE
                s0, t0, s1, t1 = st
                uv = [((x + s * w) / k, 1 - (y + (1 - t) * h) / k) for s, t in ((s0, t0), (s1, t0), (s1, t1), (s0, t1))]
                uvs = uv
            b.face([P(*c) for c in corners], mat, uvs, N(*n))

        def front(u0, u1, y0, y1, w, mat, region=None, span=None, facing=-1):
            """A rectangle across the machine at w, facing toward its player (facing -1) or away (+1); span: the
            whole face's (u0, u1, y0, y1), which its region's art is spread over."""
            su0, su1, sy0, sy1 = span or (u0, u1, y0, y1)
            s = lambda u: (u - su0) / (su1 - su0) if facing < 0 else (su1 - u) / (su1 - su0)
            t = lambda y: (y - sy0) / (sy1 - sy0)
            if facing < 0:
                quad([(u0, y0, w), (u1, y0, w), (u1, y1, w), (u0, y1, w)], mat, (0, 0, -1), region,
                     (s(u0), t(y0), s(u1), t(y1)))
            else:
                quad([(u1, y0, w), (u0, y0, w), (u0, y1, w), (u1, y1, w)], mat, (0, 0, 1), region,
                     (s(u1), t(y0), s(u0), t(y1)))

        def side(u, w0, w1, y0, y1, mat, region=None):
            """A rectangle along the machine at u, facing out (+u: its player's right)."""
            if u > 0:
                quad([(u, y0, w0), (u, y0, w1), (u, y1, w1), (u, y1, w0)], mat, (1, 0, 0), region)
            else:
                quad([(u, y0, w1), (u, y0, w0), (u, y1, w0), (u, y1, w1)], mat, (-1, 0, 0), region)

        paint = material("claw_paint", color=(0.83, 0.03, 0.30), rough=0.28)
        deep = material("claw_violet", color=(0.16, 0.013, 0.40), rough=0.32)
        dark = material("claw_inside", color=(0.02, 0.012, 0.03), rough=0.7)
        floor = material("claw_floor", color=(0.09, 0.03, 0.16), rough=0.5)
        art = material("claw_art", tex="arcade_claw.png", rough=0.3)
        desk = material("claw_desk", tex="arcade_claw.png", rough=0.22, emit_tex=True, strength=0.35)
        marquee = material("claw_marquee", tex="arcade_claw.png", rough=0.3, emit_tex=True, strength=2.0)
        back = material("claw_backdrop", tex="arcade_claw.png", rough=0.5, emit_tex=True, strength=0.55)
        coin = material("claw_coin", tex="arcade_claw.png", rough=0.3, emit_tex=True, strength=1.0)
        lit = material("claw_light", color=(1.0, 0.97, 0.92), emit=(1.0, 0.96, 0.9), strength=3.0)
        acrylic = material("claw_acrylic", color=(0.85, 0.95, 1.0), rough=0.05, alpha=0.3, double=True)
        rubber = material("claw_rubber", color=(0.03, 0.03, 0.035), rough=0.6)
        # (its own glass, clearer than the room's: the lamp inside lights it, and the plush must show through it)
        glass = material("claw_glass", color=(0.06, 0.08, 0.1), rough=0.05, alpha=0.12, double=True)
        chrome = m["chrome"]
        cyan, pink, yellow = (self.neon_mat("cyan", ART.CYAN, 5.0), self.neon_mat("pink", ART.PINK, 5.0),
                              self.neon_mat("yellow", ART.YELLOW, 4.0))

        # the base: its front (the art, the prize door's opening left out), its sides, the back all the way up
        dl, dr, db, dt = -pu, cu, CLAW_DOOR_FLOOR, CLAW_DOOR_TOP
        span = (-U, U, base, dy0)
        for u0, u1, y0, y1 in ((-U, dl, base, dy0), (dr, U, base, dy0), (dl, dr, base, db), (dl, dr, dt, dy0)):
            front(u0, u1, y0, y1, -W, art, "SIDE", span)
        for u in (-U, U):
            side(u, -W, W, base, 0.0, art, "SIDE")
        front(-U, U, base, CLAW_TOP, W, deep, facing=1)
        box(-U - 0.002, U + 0.002, base, base + 0.06, -W - 0.002, W + 0.002, rubber, faces=("-w", "+u", "-u", "+w"))
        # the prize door: the opening framed in chrome, a clear flap, the tray and the chute down to it, dark inside
        for u0, u1, y0, y1 in ((dl - 0.02, dl, db - 0.02, dt + 0.02), (dr, dr + 0.02, db - 0.02, dt + 0.02),
                               (dl, dr, dt, dt + 0.02), (dl, dr, db - 0.02, db)):
            box(u0, u1, y0, y1, -W - 0.006, -W, chrome, faces=("-w", "+u", "-u", "+y", "-y"))
        front(dl, dr, db, dt, -W + 0.004, glass)
        quad([(dl, db, -W), (dr, db, -W), (dr, db, cw), (dl, db, cw)], dark, (0, 1, 0))           # the tray's floor
        quad([(dl, dt, cw - CLAW_CHUTE), (dr, dt, cw - CLAW_CHUTE), (dr, dt, -W), (dl, dt, -W)], dark, (0, -1, 0))
        front(dl, dr, dt, 0.0, -pw, dark, facing=1)                                                # the shaft
        front(dl, dr, db, 0.0, cw, dark)
        for u, n in ((dl, 1), (dr, -1)):
            quad([(u, db, -W), (u, db, cw), (u, 0.0, cw), (u, 0.0, -W)], dark, (n, 0, 0))
        text_mesh("sign_claw_prize", "PRIZE", 0.05, yellow, self.coll, P((dl + dr) / 2, dt + 0.07, -W - 0.004), 180,
                  depth=0.004)
        # the coin panel
        box(0.18, 0.43, -0.62, -0.42, -W - 0.012, -W, dark, faces=("+u", "-u", "+y", "-y"))
        front(0.18, 0.43, -0.62, -0.42, -W - 0.012, coin, "COIN")

        # the desk: its art on top, a neon line along its front edge; the joystick's boot, the button's bezel
        box(-U, U, dy0, dy, dw0, dw1, paint, faces=("-w", "+u", "-u", "+w"))
        box(-U, U, dy0, dy0 + 0.001, dw0, -W, dark, faces=("-y",))
        quad([(-U, dy, dw0), (U, dy, dw0), (U, dy, dw1), (-U, dy, dw1)], desk, (0, 1, 0), "DESK")
        box(-U, U, dy - 0.03, dy - 0.012, dw0 - 0.004, dw0, pink, faces=("-w", "+y", "-y"))
        su, sw = CLAW_STICK
        b.cylinder(P(su, dy, sw), (0, 1, 0), 0.034, 0.003, chrome, seg=24)
        b.cylinder(P(su, dy + 0.003, sw), (0, 1, 0), 0.026, 0.014, rubber, seg=16, r2=0.009)
        bu, bw = CLAW_BUTTON
        b.cylinder(P(bu, dy, bw), (0, 1, 0), 0.041, 0.006, chrome, seg=24, r2=0.037)

        # the pit: its floor (the chute's opening left out), the fence round the chute, the lit back
        quad([(cu, 0.0, -pw), (pu, 0.0, -pw), (pu, 0.0, pw), (cu, 0.0, pw)], floor, (0, 1, 0))
        quad([(-pu, 0.0, cw), (cu, 0.0, cw), (cu, 0.0, pw), (-pu, 0.0, pw)], floor, (0, 1, 0))
        ft = CLAW_FENCE_T
        box(cu, cu + ft, 0.0, CLAW_FENCE_H, -pw, cw + ft, acrylic)
        box(-pu, cu, 0.0, CLAW_FENCE_H, cw, cw + ft, acrylic)
        box(cu - 0.001, cu + ft + 0.001, CLAW_FENCE_H, CLAW_FENCE_H + 0.008, -pw, cw + ft + 0.001, yellow)
        box(-pu, cu, CLAW_FENCE_H, CLAW_FENCE_H + 0.008, cw - 0.001, cw + ft + 0.001, yellow)
        front(-pu, pu, 0.0, CLAW_GLASS, pw, back, "BACKDROP")
        # the glass: in front (down to the desk) and either side, in chrome posts; rails at the sides' feet
        front(-pu, pu, dy, CLAW_GLASS, -pw - 0.002, glass)
        for u in (-pu - 0.002, pu + 0.002):
            side(u, -pw, pw, 0.03, CLAW_GLASS, glass)
        for su_ in (-1, 1):
            u0, u1 = (pu, U) if su_ > 0 else (-U, -pu)
            for w0, w1 in ((-W, -pw), (pw, W)):
                box(u0, u1, 0.0, CLAW_GLASS, w0, w1, chrome)
            box(u0, u1, 0.0, 0.03, -pw, pw, chrome, faces=("+y", "+u", "-u"))
            # a cyan line up each front post
            ul = su_ * (pu + 0.012)
            box(ul - 0.008, ul + 0.008, dy, CLAW_GLASS, -W - 0.004, -W, cyan, faces=("-w", "+u", "-u"))
        # the gantry's rails, and the light over the pit
        for su_ in (-1, 1):
            ru = su_ * CLAW_RAIL_U
            box(ru - 0.012, ru + 0.012, CLAW_RAIL_Y - 0.01, CLAW_RAIL_Y + 0.01, -pw, pw, chrome)
        quad([(-pu, CLAW_GLASS, pw), (pu, CLAW_GLASS, pw), (pu, CLAW_GLASS, -pw), (-pu, CLAW_GLASS, -pw)], lit,
             (0, -1, 0))

        # the top: the lit marquee in front, chrome along its edges, painted sides and top
        front(-U, U, CLAW_GLASS, CLAW_TOP, -W, marquee, "MARQUEE")
        for u in (-U, U):
            side(u, -W, W, CLAW_GLASS, CLAW_TOP, paint)
        box(-U, U, CLAW_TOP, CLAW_TOP + 0.001, -W, W, deep, faces=("+y",))
        for y0 in (CLAW_GLASS - 0.012, CLAW_TOP - 0.012):
            box(-U - 0.004, U + 0.004, y0, y0 + 0.024, -W - 0.006, W + 0.004, chrome, faces=("-w", "+u", "-u"))
        # its lamp, over the plush
        self.light("claw", *P(0.0, 0.9, 0.0), (1.0, 0.95, 0.9), 8, 1.8)
        # what the game reads: the cabinet and its desk are solid; the crane to use; where its player stands
        self.col("claw_machine", (X - U, 0, Z + dw0 + 0.18), (X + U, F + CLAW_TOP, Z + W))
        self.use("claw", "crane", "Skill crane", X, Z, 1.7, 0, y=F)
        empty("SEAT_claw_0", self.marks, G(X, 0.0, Z + CLAW_STAND), 'SINGLE_ARROW', 0.3,
              props={"usable": "claw", "index": 0, "yaw": 0.0})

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
        for i, (x, z) in enumerate(PILLARS):
            b.box((x - 0.3, 0, z - 0.3), (x + 0.3, H, z + 0.3), m["violet"], faces=("+x", "-x", "+z", "-z"))
            for y, col, name in ((1.1, ART.PINK, "pink"), (3.2, ART.CYAN, "cyan")):
                b.box((x - 0.32, y - 0.03, z - 0.32), (x + 0.32, y + 0.03, z + 0.32), self.neon_mat(name, col, 5.0),
                      faces=("+x", "-x", "+z", "-z"))
            self.col(f"pillar_{i + 1}", (x - 0.3, 0, z - 0.3), (x + 0.3, H, z + 0.3))

    def posters(self):
        """Posters in frames on the walls, for games the arcade does not have yet."""
        b, m = self.sb, self.m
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

    def casino_door(self):
        """The way into the casino (casino_room.py builds it): a free-standing doorway beside the prize
        counter, its opening facing into the room. The opening is a portal (PORTAL_casino): from in front
        the game draws the casino through it, and walking through takes a player there; from the side or
        from behind it is only a door frame standing in the arcade. Its opening and the half of its jambs
        in front of the portal match the casino's own entrance, so the two make one doorway. Mahogany, gilt
        and marble like the casino; a marquee over it. No lamp of its own: the castle room already uses
        every lamp the game's renderer has (RoomThemeTest)."""
        b = self.b
        cx, cz = CASINO_DOOR
        hw, top, half = CASINO_DOOR_W / 2, CASINO_DOOR_H, CASINO_DOOR_HALF
        wood = material("casino_door_mahogany", tex="casino_wood.jpg", rough=0.38)
        gold = material("casino_door_gold", color=(0.83, 0.6, 0.22), rough=0.32, metal=0.45,
                        emit=(0.95, 0.68, 0.28), strength=0.12)
        marble = material("casino_door_marble", tex="casino_marble.jpg", rough=0.22)
        lacquer = material("casino_door_lacquer", color=(0.018, 0.016, 0.02), rough=0.18)
        brass = material("casino_door_brass", color=(0.72, 0.52, 0.22), rough=0.3, metal=0.55)
        bulb = material("casino_door_bulb", color=(1.0, 0.88, 0.62), emit=(1.0, 0.82, 0.5), strength=7.0)
        sign = material("casino_door_sign", color=(1.0, 0.82, 0.45), emit=(1.0, 0.78, 0.38), strength=3.5)
        pw = 0.46                       # each post's width
        z0, z1 = cz - half, cz + half   # its back and front
        xl, xr = cx - hw - pw, cx + hw + pw
        head = top + 0.32
        # the posts and the head over the opening
        for xa, xb in ((xl, cx - hw), (cx + hw, xr)):
            b.box((xa, 0.0, z0), (xb, top, z1), wood, tile=0.8, faces=("+x", "-x", "+z", "-z"))
        b.box((xl, top, z0), (xr, head, z1), wood, tile=0.8, faces=("+x", "-x", "+z", "-z", "-y"))
        b.box((cx - hw, 0.0, z0), (cx + hw, 0.006, z1), brass, faces=("+y",))

        def proud(x0, y0, x1, y1, d, mat, back, tile=0.8, faces=None):
            """A box d metres proud of the front (or the back) face."""
            za, zb = (z0 - d, z0) if back else (z1, z1 + d)
            b.box((x0, y0, za), (x1, y1, zb), mat, tile=tile,
                  faces=faces or ("+x", "-x", "+y", "-z" if back else "+z"))

        for back in (False, True):
            # the architrave round the opening, with a gilt bead along its inner edge
            for xa, xb in ((cx - hw - 0.16, cx - hw), (cx + hw, cx + hw + 0.16)):
                proud(xa, 0.0, xb, top + 0.16, 0.06, wood, back)
            proud(cx - hw - 0.16, top, cx + hw + 0.16, top + 0.16, 0.06, wood, back)
            for x in (cx - hw, cx + hw):
                proud(x - 0.015, 0.0, x + 0.015, top + 0.015, 0.075, gold, back)
            proud(cx - hw - 0.015, top - 0.015, cx + hw + 0.015, top + 0.015, 0.075, gold, back)
            # the cornice over it all
            proud(xl - 0.04, head - 0.08, xr + 0.04, head, 0.2, gold, back)
        # in front, a marble pilaster on a gilt base either side, under a gilt capital
        for x in (cx - hw - 0.31, cx + hw + 0.31):
            proud(x - 0.17, 0.0, x + 0.17, 0.3, 0.16, gold, False)
            proud(x - 0.14, 0.3, x + 0.14, top + 0.02, 0.12, marble, False, tile=1.2)
            for k in range(3):
                xx = x - 0.07 + 0.07 * k
                proud(xx - 0.01, 0.45, xx + 0.01, top - 0.12, 0.13, wood, False)
            proud(x - 0.17, top + 0.02, x + 0.17, head - 0.08, 0.16, gold, False)
        # the marquee: a lacquered board, gilt round its edge, CASINO lit on both faces and a row of bulbs
        # along its front
        mx0, mx1, my0, my1 = cx - 1.15, cx + 1.15, head, head + 0.52
        b.box((mx0, my0, cz - 0.1), (mx1, my1, cz + 0.1), lacquer)
        for zz, sgn in ((cz + 0.1, 1), (cz - 0.1, -1)):
            for ya, yb in ((my0, my0 + 0.04), (my1 - 0.04, my1)):
                b.box((mx0, ya, min(zz, zz + sgn * 0.02)), (mx1, yb, max(zz, zz + sgn * 0.02)), gold)
            for xa, xb in ((mx0, mx0 + 0.04), (mx1 - 0.04, mx1)):
                b.box((xa, my0, min(zz, zz + sgn * 0.02)), (xb, my1, max(zz, zz + sgn * 0.02)), gold)
            text_mesh(f"sign_casino_door_{'front' if sgn > 0 else 'back'}", "CASINO", 0.3, sign, self.coll,
                      (cx, (my0 + my1) / 2, zz + sgn * 0.012), 0 if sgn > 0 else 180, depth=0.025,
                      font="LiberationSerif-Bold.ttf")
        for k in range(15):
            x = mx0 + 0.1 + (mx1 - mx0 - 0.2) * k / 14
            b.sphere((x, my1 + 0.045, cz + 0.06), 0.032, bulb, seg=8, rings=4)
            b.sphere((x, my0 + 0.075, cz + 0.135), 0.022, bulb, seg=8, rings=4)
        for x in (mx0, mx1):
            b.sphere((x, my1 + 0.07, cz), 0.07, gold, seg=10, rings=6)
        # where it is solid, and the portal
        self.col("casino_door_left", (xl - 0.04, 0, z0 - 0.08), (cx - hw, my1 + 0.1, z1 + 0.2))
        self.col("casino_door_right", (cx + hw, 0, z0 - 0.08), (xr + 0.04, my1 + 0.1, z1 + 0.2))
        self.col("casino_door_head", (cx - hw, top, z0 - 0.08), (cx + hw, my1 + 0.1, z1 + 0.2))
        empty("PORTAL_casino", self.marks, G(cx, 0.0, cz), 'PLAIN_AXES', 0.6,
              props={"to": "casino", "yaw": 0.0, "width": CASINO_DOOR_W, "height": CASINO_DOOR_H})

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
        self.jukebox()
        self.snacks()
        self.lounge()
        self.claw()
        self.mirror()
        self.pillars()
        self.posters()
        self.bins()
        self.casino_door()
        self.spawns()
        ob = self.b.finish("arcade_room", self.coll)
        shell = self.sb.finish("arcade_shell", self.coll)
        log(f"room: {len(ob.data.polygons)} faces and its shell {len(shell.data.polygons)}, {self.ncol} solid "
            f"boxes, {self.ncab} cabinets, {self.nuse} things to use, {len(self.lights.objects)} lights")
        return ob


# ------------------------------------------------------------------ the rooms players unlock

# The rooms a player can unlock at the prize counter (Larsons-Multiplayer-Game's tokens/Unlockables:
# room_office, room_medieval, room_beach). Each is drawn for that player alone, in place of the
# arcade's shell (arcade_shell: its floor, walls, ceiling, their lamps, the doors and the posters):
# everything else - the cabinets, the counter, the signs, where it is solid - stays as it is, so a
# room is all on the walls, the floor and overhead, and nothing new stands where a player walks.
# Each is written to arcade_theme_<name>.glb: one mesh, its lamps ("range", "flicker" for a flame)
# and an empty THEME whose custom properties set the light round it (the game's renderer options):
# sky and ground (the light from above and below, 0..1 each of r, g, b), fog and fog_density, clear
# (the colour behind everything) and, outdoors, sun (the way toward it) and sun_color.

THEMES = ("office", "medieval", "beach")

# a wall: where a point a metres along it (from X0 or Z0) and y up lies, d metres in from it (game);
# the way into the room; its length; the way along it
WALLS = {
    "back": (lambda a, y, d: (X0 + a, y, Z0 + d), (0, 0, 1), X1 - X0, (1, 0, 0)),
    "front": (lambda a, y, d: (X0 + a, y, Z1 - d), (0, 0, -1), X1 - X0, (1, 0, 0)),
    "left": (lambda a, y, d: (X0 + d, y, Z0 + a), (1, 0, 0), Z1 - Z0, (0, 0, 1)),
    "right": (lambda a, y, d: (X1 - d, y, Z0 + a), (-1, 0, 0), Z1 - Z0, (0, 0, 1)),
}


def wall_at(wall, x, z):
    """How far along wall (game x or z) a point is."""
    return (x - X0) if wall in ("back", "front") else (z - Z0)


def wall_face(b, m, wall, a0, a1, y0, y1, tile, d=0.0, uvs=None):
    P, n, _L, _A = WALLS[wall]
    pts = [P(a0, y0, d), P(a1, y0, d), P(a1, y1, d), P(a0, y1, d)]
    if uvs is None:
        uvs = [(a0 / tile, y0 / tile), (a1 / tile, y0 / tile), (a1 / tile, y1 / tile), (a0 / tile, y1 / tile)]
    b.face(pts, m, uvs, n)


def wall_with_holes(b, m, wall, holes, tile, y0=0.0, y1=H):
    """A wall's face, into the room, with rectangular holes (a0, a1, y0, y1) cut in it."""
    _P, _n, L, _A = WALLS[wall]
    A = sorted({0.0, L} | {h[k] for h in holes for k in (0, 1)})
    Y = sorted({y0, y1} | {h[k] for h in holes for k in (2, 3) if y0 < h[k] < y1})
    for i in range(len(A) - 1):
        for j in range(len(Y) - 1):
            ca, cy = (A[i] + A[i + 1]) / 2, (Y[j] + Y[j + 1]) / 2
            if any(h[0] < ca < h[1] and h[2] < cy < h[3] for h in holes):
                continue
            wall_face(b, m, wall, A[i], A[i + 1], Y[j], Y[j + 1], tile)


def reveal(b, m, wall, hole, depth, tile):
    """The four sides of a hole in a wall, depth deep (out of the room)."""
    P, n, _L, along = WALLS[wall]
    a0, a1, y0, y1 = hole
    sides = [((a0, y0), (a1, y0), (0, 1, 0)), ((a1, y1), (a0, y1), (0, -1, 0)),
             ((a0, y1), (a0, y0), along), ((a1, y0), (a1, y1), tuple(-k for k in along))]
    for (pa, py), (qa, qy), facing in sides:
        pts = [P(pa, py, 0), P(qa, qy, 0), P(qa, qy, -depth), P(pa, py, -depth)]
        span = math.hypot(qa - pa, qy - py)
        b.face(pts, m, [(0, 0), (span / tile, 0), (span / tile, depth / tile), (0, depth / tile)], facing)


def clip(poly, keep):
    """Sutherland-Hodgman: the part of a convex polygon (points, each (position, uv)) where keep(p) >= 0."""
    out = []
    for i in range(len(poly)):
        (p, pu), (q, qu) = poly[i], poly[(i + 1) % len(poly)]
        fp, fq = keep(p), keep(q)
        if fp >= 0:
            out.append((p, pu))
        if (fp >= 0) != (fq >= 0):
            t = fp / (fp - fq)
            out.append((p.lerp(q, t), (pu[0] + (qu[0] - pu[0]) * t, pu[1] + (qu[1] - pu[1]) * t)))
    return out


def sunlit(b, pane, d, mats, tiles, lift=0.004):
    """Where the sun through a window's pane (its four corners, game) falls along d: on the floor,
    and on whichever wall it reaches first - a piece of each in mats[floor | wall], its texture as
    that surface's own (tiles) and giving light."""
    d = Vector(d).normalized()
    corners = [Vector(p) for p in pane]
    planes = [("floor", Vector((0, 1, 0)), lift),
              ("left", Vector((1, 0, 0)), X0 + lift), ("right", Vector((-1, 0, 0)), -X1 + lift),
              ("back", Vector((0, 0, 1)), Z0 + lift), ("front", Vector((0, 0, -1)), -Z1 + lift)]
    for name, n, c in planes:
        den = d.dot(n)
        if den >= -1e-6:
            continue                                    # (the sun runs away from it)
        poly = []
        for p in corners:
            t = (c - p.dot(n)) / den
            q = p + d * t
            if name == "floor":
                uv = (q.x / tiles["floor"], -q.z / tiles["floor"])
            elif name in ("left", "right"):
                uv = ((q.z - Z0) / tiles["wall"], q.y / tiles["wall"])
            else:
                uv = ((q.x - X0) / tiles["wall"], q.y / tiles["wall"])
            poly.append((q, uv))
        # only what lies on that face of the room (a ray leaves a box by the face it meets first)
        e = 1e-4
        for keep in (lambda q: q.x - X0 + e, lambda q: X1 - q.x + e, lambda q: q.z - Z0 + e,
                     lambda q: Z1 - q.z + e, lambda q: q.y + e, lambda q: H - q.y + e):
            poly = clip(poly, keep)
            if len(poly) < 3:
                break
        if len(poly) >= 3:
            b.face([tuple(q) for q, _uv in poly], mats["floor" if name == "floor" else "wall"],
                   [uv for _q, uv in poly], tuple(n))


def beam_of_light(b, pane, d, m):
    """The sunbeam from a pane down to the floor: its four sides, faint (dust in the air)."""
    d = Vector(d).normalized()
    ends = [Vector(p) + d * (p[1] / -d.y) for p in pane]
    for i in range(4):
        j = (i + 1) % 4
        b.face([pane[i], pane[j], tuple(ends[j]), tuple(ends[i])], m, None)


def panes_of(wall, hole, cols, rows, frame, d=0.0):
    """A window's panes (the corners of each, game) inside its frame."""
    P, _n, _L, _A = WALLS[wall]
    a0, a1, y0, y1 = hole
    out = []
    for i in range(cols):
        for j in range(rows):
            pa0 = a0 + frame + (a1 - a0 - frame) * i / cols
            pa1 = a0 + (a1 - a0 - frame) * (i + 1) / cols
            py0 = y0 + frame + (y1 - y0 - frame) * j / rows
            py1 = y0 + (y1 - y0 - frame) * (j + 1) / rows
            out.append([P(pa0, py0, d), P(pa1, py0, d), P(pa1, py1, d), P(pa0, py1, d)])
    return out


def wall_box(b, m, wall, a0, a1, y0, y1, d0, d1, tile=None, swatch=None):
    """A box against a wall: a0..a1 along it, y0..y1 up, d0..d1 in from it (negative: out)."""
    P, _n, _L, _A = WALLS[wall]
    p, q = P(a0, y0, d0), P(a1, y1, d1)
    b.box(tuple(min(p[k], q[k]) for k in range(3)), tuple(max(p[k], q[k]) for k in range(3)), m, tile=tile,
          swatch=swatch)


def window(t, m, wall, hole, view_u, depth=0.16, cols=2, rows=2, frame=0.05, sill=True):
    """A window in a wall (the hole cut by the wall's maker): its reveal, a sill, a frame with its
    bars, and the view beyond (view_u: which part of the view, across)."""
    b = t.b
    P, n, _L, _A = WALLS[wall]
    a0, a1, y0, y1 = hole
    reveal(b, m["reveal"], wall, hole, depth, 1.0)
    pts = [P(a0, y0, -depth), P(a1, y0, -depth), P(a1, y1, -depth), P(a0, y1, -depth)]
    u0, u1 = view_u
    b.face(pts, m["view"], [(u0, 0.04), (u1, 0.04), (u1, 0.96), (u0, 0.96)], n)
    fd = -depth + 0.06
    for (pa0, pa1, py0, py1) in ((a0, a1, y0, y0 + frame), (a0, a1, y1 - frame, y1), (a0, a0 + frame, y0, y1),
                                 (a1 - frame, a1, y0, y1)):
        wall_box(b, m["frame"], wall, pa0, pa1, py0, py1, fd - 0.04, fd)
    for i in range(1, cols):
        c = a0 + (a1 - a0) * i / cols
        wall_box(b, m["frame"], wall, c - frame / 2, c + frame / 2, y0, y1, fd - 0.04, fd)
    for j in range(1, rows):
        c = y0 + (y1 - y0) * j / rows
        wall_box(b, m["frame"], wall, a0, a1, c - frame / 2, c + frame / 2, fd - 0.04, fd)
    if sill:
        wall_box(b, m["sill"], wall, a0 - 0.06, a1 + 0.06, y0 - 0.035, y0, -0.02, 0.06)


def clad_pillars(b, m, half, tile, foot=None, head=None):
    """The room's pillars dressed for a room: each in a sleeve a little wider than it (half: its
    half width, over the neon bands at 0.32), with a foot (material, half width, height) and a head
    (material, half width, from, to) if given. Solid as before, a few centimetres wider: nothing new
    where a player walks."""
    sides = ("+x", "-x", "+z", "-z")
    for x, z in PILLARS:
        b.box((x - half, 0.0, z - half), (x + half, H, z + half), m, tile=tile, faces=sides)
        if foot is not None:
            fm, fh, fy = foot
            b.box((x - fh, 0.0, z - fh), (x + fh, fy, z + fh), fm, tile=tile, faces=sides + ("+y",))
        if head is not None:
            hm, hh, y0, y1 = head
            b.box((x - hh, y0, z - hh), (x + hh, y1, z + hh), hm, tile=tile, faces=sides + ("-y", "+y"))


class Theme:
    """One of the rooms a player can unlock, as it is made: its mesh (one Builder), its lamps, the
    THEME empty with the light round it."""

    def __init__(self, name):
        self.name = name
        self.coll = collection("theme")
        self.lights = collection("theme_lights")
        self.b = Builder()

    def lamp(self, name, x, y, z, rgb, watts, rng, flicker=False):
        lamp(f"{self.name}_{name}", self.lights, x, y, z, rgb, watts, rng, flicker)

    def env(self, **props):
        empty("THEME", self.coll, G(0, 0, 0), 'PLAIN_AXES', 0.5,
              props={k: (list(map(float, v)) if isinstance(v, (tuple, list)) else float(v)) for k, v in props.items()})

    def finish(self):
        ob = self.b.finish(f"theme_{self.name}", self.coll)
        log(f"theme {self.name}: {len(ob.data.polygons)} faces, {len(self.lights.objects)} lamps")
        return ob


# the sun, as the office's windows let it in: from the front right, 27 degrees up (the way it shines)
OFFICE_SUN = (-0.80, -0.45, -0.40)


def theme_office():
    """Your arcade as an office: carpet tiles, ceiling tiles and their lights, plain walls, windows
    onto a city by day - the sun through those on its sunny side laid across the floor and up the
    left wall, in shafts through the air - blinds drawn on the others, a whiteboard and a clock,
    plants in pots, glass doors."""
    t = Theme("office")
    b = t.b
    sun_floor, sun_wall, sunlight = 6.0, 2.2, (1.0, 0.82, 0.55)
    m = {
        "carpet": material("office_carpet", tex="office_carpet.jpg", rough=0.95),
        "carpet_sun": material("office_carpet_sun", tex="office_carpet.jpg", rough=0.95, emit_tex=True,
                               emit=sunlight, strength=sun_floor),
        "wall": material("office_wall", tex="office_wall.jpg", rough=0.9),
        "wall_sun": material("office_wall_sun", tex="office_wall.jpg", rough=0.9, emit_tex=True, emit=sunlight,
                             strength=sun_wall),
        "reveal": material("office_reveal", tex="office_wall.jpg", rough=0.9),
        "ceiling": material("office_ceiling", tex="office_ceiling.jpg", rough=0.9),
        "troffer": material("office_troffer", color=(0.95, 0.97, 1.0), emit=(0.92, 0.95, 1.0), strength=4.0),
        "frame": material("office_frame", color=(0.22, 0.23, 0.25), rough=0.35, metal=0.7),
        "sill": material("office_sill", color=(0.9, 0.9, 0.88), rough=0.45),
        "view": material("office_view", color=(0.0, 0.0, 0.0), tex="office_view.jpg", emit_tex=True, strength=1.1,
                         rough=1.0, base_tex=False),
        "blind": material("office_blind", color=(0.84, 0.82, 0.76), rough=0.6),
        "skirting": material("office_skirting", color=(0.2, 0.2, 0.22), rough=0.6),
        "board": material("office_whiteboard", tex="office_whiteboard.jpg", rough=0.25),
        "clock": material("office_clock", tex="office_clock.jpg", rough=0.4),
        "glass": material("office_glass", color=(0.7, 0.8, 0.85), rough=0.05, alpha=0.2, double=True),
        "beam": material("office_sunbeam", color=(0.0, 0.0, 0.0), emit=(1.0, 0.88, 0.66), strength=1.0, alpha=0.045,
                         double=True),
        "pot": material("office_pot", color=(0.12, 0.12, 0.13), rough=0.5),
        "soil": material("office_soil", color=(0.08, 0.05, 0.03), rough=1.0),
        "leaf": material("office_leaf", color=(0.10, 0.36, 0.12), rough=0.6, double=True),
    }
    # the floor and the ceiling
    b.face([(X0, 0, Z0), (X0, 0, Z1), (X1, 0, Z1), (X1, 0, Z0)], m["carpet"],
           [(X0 / 2, -Z0 / 2), (X0 / 2, -Z1 / 2), (X1 / 2, -Z1 / 2), (X1 / 2, -Z0 / 2)], (0, 1, 0))
    b.face([(X0, H, Z0), (X1, H, Z0), (X1, H, Z1), (X0, H, Z1)], m["ceiling"],
           [(X0 / 1.2, Z0 / 1.2), (X1 / 1.2, Z0 / 1.2), (X1 / 1.2, Z1 / 1.2), (X0 / 1.2, Z1 / 1.2)], (0, -1, 0))
    for x in (-11.0, -4.5, 2.0, 8.5):
        for z in (-6.5, 0.0, 6.5):
            b.box((x - 0.6, H - 0.02, z - 0.3), (x + 0.6, H, z + 0.3), m["troffer"], faces=("-y",))
            b.box((x - 0.63, H - 0.025, z - 0.33), (x + 0.63, H - 0.005, z + 0.33), m["frame"],
                  faces=("-y", "+x", "-x", "+z", "-z"))
            t.lamp(f"panel_{x:+.0f}_{z:+.0f}", x, H - 0.3, z, (0.92, 0.95, 1.0), 80, 9.0)
    # the pillars, plastered and painted like the walls
    clad_pillars(b, m["wall"], 0.34, 2.0, foot=(m["skirting"], 0.355, 0.09))
    # the windows: (wall, a0, a1) - sun through them or blinds drawn
    sill, head = 1.0, 2.75
    sunny = [("front", 0.7, 2.5), ("front", 3.3, 5.1), ("right", 8.8, 10.6), ("right", 11.0, 12.8)]
    blinds = [("front", 17.6, 19.4), ("front", 20.2, 22.0), ("front", 24.4, 26.2), ("front", 27.2, 29.0)]
    shut = [("back", 0.8, 2.8), ("left", 9.3, 11.1)]
    holes = {w: [] for w in WALLS}
    for wall, a0, a1 in sunny + blinds + shut:
        holes[wall].append((a0, a1, sill, head))
    # the doors' way through the front wall
    holes["front"].append((15.0 - 1.7, 15.0 + 1.7, 0.0, 2.6))
    for wall in WALLS:
        wall_with_holes(b, m["wall"], wall, holes[wall], 2.0)
        _P, _n, L, _A = WALLS[wall]
        # the skirting, but where the doors are
        for a0, a1 in ((0.0, 13.3), (16.7, L)) if wall == "front" else ((0.0, L),):
            wall_box(b, m["skirting"], wall, a0, a1, 0.0, 0.09, 0.0, 0.015)
    for wall, a0, a1 in sunny + blinds + shut:
        L = WALLS[wall][2]
        window(t, m, wall, (a0, a1, sill, head), (0.1 + 0.8 * a0 / L, 0.1 + 0.8 * a0 / L + 0.22))
    for wall, a0, a1 in blinds:
        for k in range(17):
            y = sill + 0.05 + k * (head - sill - 0.1) / 16
            wall_box(b, m["blind"], wall, a0 + 0.04, a1 - 0.04, y - 0.018, y + 0.018, 0.012, 0.02)
        wall_box(b, m["blind"], wall, a0 - 0.03, a1 + 0.03, head - 0.06, head + 0.04, 0.0, 0.06)
    for wall, a0, a1 in sunny:
        for pane in panes_of(wall, (a0, a1, sill, head), 2, 2, 0.05):
            sunlit(b, pane, OFFICE_SUN, {"floor": m["carpet_sun"], "wall": m["wall_sun"]},
                   {"floor": 2.0, "wall": 2.0})
            beam_of_light(b, pane, OFFICE_SUN, m["beam"])
        P = WALLS[wall][0]
        x, y, z = P((a0 + a1) / 2, 1.9, 1.4)
        t.lamp(f"window_{wall}_{a0:.0f}", x, y, z, (1.0, 0.9, 0.76), 55, 6.5)
    # the doors: glass in steel, the city's daylight beyond
    z = Z1 - 0.02
    b.box((-1.72, 0, z - 0.05), (1.72, 2.62, z + 0.1), m["frame"], faces=("-z",))
    b.face([(-1.62, 0.0, Z1 + 0.25), (1.62, 0.0, Z1 + 0.25), (1.62, 2.55, Z1 + 0.25), (-1.62, 2.55, Z1 + 0.25)],
           m["view"], [(0.42, 0.0), (0.58, 0.0), (0.58, 0.92), (0.42, 0.92)], (0, 0, -1))
    reveal(b, m["reveal"], "front", (13.3, 16.7, 0.0, 2.6), 0.25, 1.0)
    for x0 in (-1.6, 0.02):
        b.box((x0, 0.02, z - 0.1), (x0 + 1.58, 2.5, z - 0.08), m["glass"])
        for (lo, hi) in (((x0, 0.0, z - 0.12), (x0 + 1.58, 0.1, z - 0.06)),
                         ((x0, 2.48, z - 0.12), (x0 + 1.58, 2.56, z - 0.06)),
                         ((x0, 0.0, z - 0.12), (x0 + 0.06, 2.56, z - 0.06)),
                         ((x0 + 1.52, 0.0, z - 0.12), (x0 + 1.58, 2.56, z - 0.06))):
            b.box(lo, hi, m["frame"])
        hx = x0 + (1.42 if x0 < 0 else 0.16)
        b.box((hx - 0.015, 0.8, z - 0.2), (hx + 0.015, 1.6, z - 0.16), m["frame"])
    t.lamp("doors", 0.0, 2.6, Z1 - 1.2, (1.0, 0.95, 0.88), 40, 6.0)
    # the whiteboard on the back wall, a clock over it
    a = wall_at("back", 0.0, 0.0)
    wall_box(b, m["frame"], "back", a - 1.25, a + 1.25, 0.88, 2.12, 0.0, 0.025)
    P = WALLS["back"][0]
    b.face([P(a - 1.2, 0.93, 0.027), P(a + 1.2, 0.93, 0.027), P(a + 1.2, 2.07, 0.027), P(a - 1.2, 2.07, 0.027)],
           m["board"], [(0, 0), (1, 0), (1, 1), (0, 1)], (0, 0, 1))
    wall_box(b, m["frame"], "back", a - 1.0, a + 1.0, 0.86, 0.9, 0.025, 0.09)
    cx, cy, r = 0.0, 3.0, 0.21
    ring = [(cx + r * math.cos(2 * math.pi * k / 32), cy + r * math.sin(2 * math.pi * k / 32)) for k in range(32)]
    b.face([(x, y, Z0 + 0.045) for x, y in ring], m["clock"],
           [(0.5 + 0.5 * math.cos(2 * math.pi * k / 32), 0.5 + 0.5 * math.sin(2 * math.pi * k / 32)) for k in range(32)],
           (0, 0, 1))
    b.cylinder((cx, cy, Z0), (0, 0, 1), r + 0.02, 0.044, m["frame"], seg=32)
    # plants in the two front corners and one at the back left
    for i, (x, z) in enumerate(((-14.45, 9.45), (14.45, 9.45), (-14.45, -9.45))):
        b.cylinder((x, 0, z), (0, 1, 0), 0.2, 0.42, m["pot"], seg=20, r2=0.24)
        b.cylinder((x, 0.4, z), (0, 1, 0), 0.215, 0.005, m["soil"], seg=20)
        rr = rng_leaves(i)
        for k in range(16):
            ang = 2 * math.pi * k / 16 + rr[k] * 0.4
            lean = 0.25 + 0.35 * rr[(k + 5) % 16]
            length = 0.75 + 0.55 * rr[(k + 9) % 16]
            base = Vector((x, 0.42, z))
            tip = base + Vector((math.cos(ang) * lean, 1.0, math.sin(ang) * lean)).normalized() * length
            side = Vector((-math.sin(ang), 0, math.cos(ang))) * 0.045
            mid = base.lerp(tip, 0.45)
            b.face([tuple(base), tuple(mid - side), tuple(tip), tuple(mid + side)], m["leaf"], None)
    t.env(sky=(0.36, 0.37, 0.4), ground=(0.2, 0.19, 0.18), fog=(0.62, 0.66, 0.72), fog_density=0.006,
          clear=(0.62, 0.72, 0.86))
    return t.finish()


def rng_leaves(seed):
    import random
    r = random.Random(seed * 7919 + 13)
    return [r.random() for _ in range(16)]


def theme_medieval():
    """Your arcade inside a castle: walls of dressed stone on a plinth, a flagged floor, an oak
    ceiling on great beams, banners on poles, torches burning in iron brackets, two candle wheels
    hung from the beams, stained glass, a studded door in an arch and a long red rug to it."""
    t = Theme("medieval")
    b = t.b
    m = {
        "floor": material("castle_floor", tex="castle_floor.jpg", rough=0.8),
        "stone": material("castle_stone", tex="castle_stone.jpg", rough=0.85),
        "plinth": material("castle_plinth", color=(0.62, 0.6, 0.56), tex="castle_stone.jpg", rough=0.85),
        "wood": material("castle_wood", tex="castle_wood.jpg", rough=0.7),
        "iron": material("castle_iron", color=(0.06, 0.06, 0.065), rough=0.45, metal=0.8),
        "flame": material("castle_flame", color=(0.0, 0.0, 0.0), tex="castle_flame.png", emit_tex=True, strength=3.0,
                          alpha='MASK', double=True, rough=1.0, base_tex=False),
        "glass": material("castle_glass", color=(0.0, 0.0, 0.0), tex="castle_glass.png", emit_tex=True, strength=0.9,
                          alpha='MASK', rough=0.2, base_tex=False),
        "rug": material("castle_rug", tex="castle_rug.jpg", rough=0.95),
        "candle": material("castle_candle", color=(0.92, 0.88, 0.76), rough=0.7),
    }
    banners = [material(f"castle_banner_{k}", tex=f"castle_banner_{k}.png", alpha='MASK', rough=0.9, double=True)
               for k in range(3)]
    # the floor; the walls on their plinth; the ceiling's boards
    b.face([(X0, 0, Z0), (X0, 0, Z1), (X1, 0, Z1), (X1, 0, Z0)], m["floor"],
           [(X0 / 3, -Z0 / 3), (X0 / 3, -Z1 / 3), (X1 / 3, -Z1 / 3), (X1 / 3, -Z0 / 3)], (0, 1, 0))
    for wall in WALLS:
        wall_with_holes(b, m["stone"], wall, [], 2.0)
        L = WALLS[wall][2]
        spans = ((0.0, 13.25), (16.75, L)) if wall == "front" else ((0.0, L),)
        for a0, a1 in spans:
            wall_box(b, m["plinth"], wall, a0, a1, 0.0, 0.42, 0.0, 0.06, tile=1.0)
    b.face([(X0, H, Z0), (X1, H, Z0), (X1, H, Z1), (X0, H, Z1)], m["wood"],
           [(Z0 / 1.0, X0 / 1.0), (Z0, X1), (Z1, X1), (Z1, X0)], (0, -1, 0))
    for x in (-12.0, -7.5, -3.0, 1.4, 6.0, 10.5):
        b.box((x - 0.18, H - 0.42, Z0), (x + 0.18, H, Z1), m["wood"], tile=1.0, faces=("-y", "+x", "-x"))
        for z, sgn in ((Z0, 1), (Z1, -1)):
            zz = (z, z + 0.45) if sgn > 0 else (z - 0.45, z)
            b.box((x - 0.22, H - 0.75, zz[0]), (x + 0.22, H - 0.42, zz[1]), m["plinth"], tile=1.0)
    for z in (-6.0, 0.0, 6.0):
        b.box((X0, H - 0.3, z - 0.12), (X1, H, z + 0.12), m["wood"], tile=1.0, faces=("-y", "+z", "-z"))
    # the pillars in dressed stone, on a plinth, a capital under the beam they hold
    clad_pillars(b, m["stone"], 0.36, 2.0, foot=(m["plinth"], 0.39, 0.38),
                 head=(m["plinth"], 0.42, H - 0.72, H - 0.42))

    # banners on poles, torches either side: (wall, a, torches' spread)
    hangs = [("back", 2.6, 1.7), ("back", 15.4, 1.8), ("left", 2.0, 1.4), ("left", 9.4, 1.3), ("left", 17.0, 1.6),
             ("right", 10.8, 1.4), ("front", 3.0, 1.6)]
    P = None
    for i, (wall, a, spread) in enumerate(hangs):
        P, n, _L, along = WALLS[wall]
        w2 = 0.5
        b.face([P(a - w2, 2.05, 0.05), P(a + w2, 2.05, 0.05), P(a + w2, 4.0, 0.05), P(a - w2, 4.0, 0.05)],
               banners[i % 3], [(0, 0), (1, 0), (1, 1), (0, 1)], n)
        p0, p1 = Vector(P(a - w2 - 0.12, 4.02, 0.08)), Vector(P(a + w2 + 0.12, 4.02, 0.08))
        b.cylinder(tuple(p0), tuple(p1 - p0), 0.025, (p1 - p0).length, m["wood"], seg=8)
        for e in (p0, p1):
            b.sphere(tuple(e), 0.04, m["iron"], seg=8, rings=4)
            wall_box(b, m["iron"], wall, wall_at(wall, *(e.x, e.z)) - 0.015, wall_at(wall, *(e.x, e.z)) + 0.015,
                     4.0, 4.06, 0.0, 0.09)
        for sgn in (-1, 1):
            torch(t, m, wall, a + sgn * spread, f"{wall}_{i}_{sgn:+d}")
    # torches either side of the doors, and along the walls where nothing else hangs
    for wall, a in (("front", 15.0 - 2.4), ("front", 15.0 + 2.4), ("front", 20.4), ("front", 25.2),
                    ("right", 18.6)):
        torch(t, m, wall, a, f"{wall}_{a:.0f}")
    # stained glass high in the front wall
    for a in (11.0, 18.9, 23.2, 27.6):
        P, n, _L, _A = WALLS["front"]
        b.face([P(a - 0.45, 1.55, 0.012), P(a + 0.45, 1.55, 0.012), P(a + 0.45, 3.8, 0.012), P(a - 0.45, 3.8, 0.012)],
               m["glass"], [(0, 0), (1, 0), (1, 1), (0, 1)], n)
        wall_box(b, m["plinth"], "front", a - 0.56, a + 0.56, 1.42, 1.55, 0.0, 0.1, tile=1.0)
    # the door: two leaves of oak in a stone arch, iron straps and rings
    z = Z1
    b.box((-1.6, 0.0, z - 0.1), (1.6, 2.9, z - 0.02), m["wood"], tile=1.0)
    b.box((-0.015, 0.0, z - 0.11), (0.015, 2.9, z - 0.02), m["iron"])
    for y in (0.4, 1.4, 2.4):
        b.box((-1.55, y, z - 0.12), (1.55, y + 0.07, z - 0.09), m["iron"])
    for x in (-0.25, 0.25):
        b.cylinder((x, 1.25, z - 0.12), (0, 0, -1), 0.03, 0.03, m["iron"], seg=10)
        torus(b, (x, 1.12, z - 0.14), 0.11, 0.012, m["iron"])
    for k in range(13):
        a0, a1 = math.pi * k / 13, math.pi * (k + 1) / 13
        r0, r1 = 1.72, 2.12
        cx, cy = 0.0, 2.9
        pts = [(cx + r0 * math.cos(a0), cy + r0 * math.sin(a0) * 0.45), (cx + r1 * math.cos(a0), cy + r1 * math.sin(a0) * 0.45),
               (cx + r1 * math.cos(a1), cy + r1 * math.sin(a1) * 0.45), (cx + r0 * math.cos(a1), cy + r0 * math.sin(a1) * 0.45)]
        for zz, facing in ((z - 0.14, (0, 0, -1)),):
            b.face([(px, py, zz) for px, py in pts], m["plinth"],
                   [(px / 1.0, py / 1.0) for px, py in pts], facing)
        b.face([(px, py, z - 0.14) for px, py in pts[1:3]] + [(px, py, z) for px, py in pts[2:0:-1]], m["plinth"],
               None, (math.cos((a0 + a1) / 2), math.sin((a0 + a1) / 2), 0))
    for x in (-1.92, 1.92):
        b.box((x - 0.2, 0.0, z - 0.14), (x + 0.2, 2.9, z), m["plinth"], tile=1.0)
    # the rug from the door
    b.face([(-1.0, 0.006, Z1 - 0.15), (1.0, 0.006, Z1 - 0.15), (1.0, 0.006, Z1 - 7.0), (-1.0, 0.006, Z1 - 7.0)],
           m["rug"], [(0, 0), (1, 0), (1, 6.85 / 4.0), (0, 6.85 / 4.0)], (0, 1, 0))
    # two wheels of candles hung from the beams
    for i, (x, z) in enumerate(((-3.0, 4.2), (6.0, -4.6))):
        y = 3.62
        torus(b, (x, y, z), 0.62, 0.025, m["iron"], seg=28, flat=True)
        for k in range(3):
            a = 2 * math.pi * k / 3
            p = Vector((x + 0.6 * math.cos(a), y, z + 0.6 * math.sin(a)))
            top = Vector((x, H - 0.42, z))
            b.cylinder(tuple(p), tuple(top - p), 0.006, (top - p).length, m["iron"], seg=5, caps=False)
        for k in range(8):
            a = 2 * math.pi * (k + 0.5) / 8
            cx, cz = x + 0.62 * math.cos(a), z + 0.62 * math.sin(a)
            b.cylinder((cx, y, cz), (0, 1, 0), 0.025, 0.14, m["candle"], seg=8)
            flame(b, m["flame"], (cx, y + 0.14, cz), 0.03, 0.09, a)
        t.lamp(f"candles_{i}", x, y + 0.1, z, (1.0, 0.72, 0.42), 70, 8.0, flicker=True)
    t.env(sky=(0.1, 0.08, 0.07), ground=(0.06, 0.045, 0.035), fog=(0.05, 0.035, 0.025), fog_density=0.015,
          clear=(0.02, 0.015, 0.01))
    return t.finish()


def torus(b, c, R, r, m, seg=16, sides=6, flat=False):
    """A ring of iron: round axis z (a door's ring), or y (flat: a candle wheel)."""
    c = Vector(c)
    pts = []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        if flat:
            ctr, out, up = Vector((math.cos(a), 0, math.sin(a))) * R, Vector((math.cos(a), 0, math.sin(a))), Vector((0, 1, 0))
        else:
            ctr, out, up = Vector((math.cos(a), math.sin(a), 0)) * R, Vector((math.cos(a), math.sin(a), 0)), Vector((0, 0, 1))
        pts.append([c + ctr + (out * math.cos(2 * math.pi * j / sides) + up * math.sin(2 * math.pi * j / sides)) * r
                    for j in range(sides)])
    for i in range(seg):
        for j in range(sides):
            i2, j2 = (i + 1) % seg, (j + 1) % sides
            quad = [pts[i][j], pts[i2][j], pts[i2][j2], pts[i][j2]]
            mid = sum(quad, Vector()) / 4
            ring_c = c + (Vector((math.cos(2 * math.pi * (i + 0.5) / seg), 0, math.sin(2 * math.pi * (i + 0.5) / seg)))
                          if flat else Vector((math.cos(2 * math.pi * (i + 0.5) / seg),
                                               math.sin(2 * math.pi * (i + 0.5) / seg), 0))) * R
            b.face([tuple(p) for p in quad], m, None, tuple(mid - ring_c))


def flame(b, m, base, w, h, turn=0.0):
    """A flame: two quads crossed, standing on base."""
    x, y, z = base
    for a in (turn, turn + math.pi / 2):
        dx, dz = math.cos(a) * w, math.sin(a) * w
        b.face([(x - dx, y, z - dz), (x + dx, y, z + dz), (x + dx, y + h, z + dz), (x - dx, y + h, z - dz)], m,
               [(0, 0), (1, 0), (1, 1), (0, 1)], None)


def torch(t, m, wall, a, name):
    """A torch in an iron bracket on a wall, a about along it, and its wavering light."""
    b = t.b
    P, n, _L, _A = WALLS[wall]
    y = 2.25
    wall_box(b, m["iron"], wall, a - 0.05, a + 0.05, y - 0.16, y + 0.06, 0.0, 0.03)
    base = Vector(P(a, y - 0.06, 0.03))
    tip = Vector(P(a, y + 0.32, 0.24))
    b.cylinder(tuple(base), tuple(tip - base), 0.028, (tip - base).length, m["wood"], seg=8, r2=0.04)
    cup = tip - (tip - base).normalized() * 0.04
    b.cylinder(tuple(cup), tuple(tip - base), 0.05, 0.08, m["iron"], seg=10, caps=False, r2=0.06)
    top = tip + (tip - base).normalized() * 0.03
    flame(b, m["flame"], tuple(top), 0.075, 0.26, 0.3)
    lp = top + Vector((0, 0.18, 0)) + Vector(n) * 0.1
    t.lamp(f"torch_{name}", lp.x, lp.y, lp.z, (1.0, 0.6, 0.28), 42, 6.5, flicker=True)


# the beach's sun: the way toward it, as the sky's texture draws it (arcade_theme_art's SUN_ angles)
def beach_sun():
    az = THART.SUN_AZIMUTH * 2 * math.pi
    el = THART.SUN_ELEVATION * math.pi / 2
    return (math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az))


def theme_beach():
    """Your arcade at the beach: under the sky, on the sand, the sea all round. A railing where the
    walls were, a pergola on posts over it (the room's pillars hold its beams, and the signs hung
    from it), a beach hut's painted boards behind what stood against a wall (the back wall, the
    signs, the pinball, the stage, the mirror's cabana), palms and umbrellas on the sand outside, a
    boardwalk from the way in down to the water, islands and a sail far out."""
    t = Theme("beach")
    b = t.b
    m = {
        "sand": material("beach_sand", tex="beach_sand.jpg", rough=0.95),
        "wet": material("beach_wet_sand", color=(0.62, 0.56, 0.46), tex="beach_sand.jpg", rough=0.5),
        "sea": material("beach_sea", tex="beach_sea.jpg", rough=0.12, emit_tex=True, strength=0.35),
        "sky": material("beach_sky", color=(0.0, 0.0, 0.0), tex="beach_sky.jpg", emit_tex=True, strength=1.0,
                        rough=1.0, base_tex=False),
        "wood": material("beach_wood", tex="beach_wood.jpg", rough=0.85),
        "panel": material("beach_panel", tex="beach_panel.jpg", rough=0.75),
        "sign": material("beach_sign", tex="beach_sign.jpg", rough=0.6),
        "stripes": material("beach_stripes", tex="beach_stripes.jpg", rough=0.7, double=True),
        "frond": material("beach_frond", tex="beach_frond.png", alpha='MASK', rough=0.7, double=True),
        "trunk": material("beach_trunk", color=(0.42, 0.33, 0.22), tex="beach_wood.jpg", rough=0.9),
        "coconut": material("beach_coconut", color=(0.28, 0.18, 0.08), rough=0.7),
        "white": material("beach_white", color=(0.92, 0.92, 0.9), rough=0.5),
        "red": material("beach_red", color=(0.82, 0.12, 0.16), rough=0.6, double=True),
        "teal": material("beach_teal", color=(0.1, 0.62, 0.62), rough=0.6, double=True),
        "coral": material("beach_coral", color=(0.96, 0.45, 0.36), rough=0.6, double=True),
        "island": material("beach_island", color=(0.16, 0.34, 0.14), rough=0.9),
        "hull": material("beach_hull", color=(0.9, 0.9, 0.88), rough=0.4),
    }
    # the sand inside, the beach round it falling to the water, the sea out to the sky
    b.face([(X0, 0, Z0), (X0, 0, Z1), (X1, 0, Z1), (X1, 0, Z0)], m["sand"],
           [(X0 / 4, -Z0 / 4), (X0 / 4, -Z1 / 4), (X1 / 4, -Z1 / 4), (X1 / 4, -Z0 / 4)], (0, 1, 0))
    K = 64
    rings = [(1.0, 0.0), (1.25, -0.04), (1.5, -0.12), (1.66, -0.2), (1.78, -0.32)]

    def edge(k, s, y):
        # a point round the room's rectangle, pushed out to an ellipse as s grows
        a = 2 * math.pi * k / K
        cx, cz = math.cos(a), math.sin(a)
        rx = X1 / max(abs(cx), 1e-6) if abs(cx) * (Z1 - 0) > abs(cz) * X1 else Z1 / max(abs(cz), 1e-6)
        rect = Vector((cx, 0, cz)) * rx
        ell = Vector((cx * (X1 + 13.0), 0, cz * (Z1 + 13.0)))
        f = (s - 1.0) / 0.78
        p = rect.lerp(ell, min(1.0, max(0.0, f)))
        return (p.x, y, p.z)
    for k in range(K):
        for j in range(len(rings) - 1):
            (s0, y0), (s1, y1) = rings[j], rings[j + 1]
            pts = [edge(k, s0, y0), edge(k + 1, s0, y0), edge(k + 1, s1, y1), edge(k, s1, y1)]
            b.face(pts, m["wet"] if j >= 2 else m["sand"], [(p[0] / 4, -p[2] / 4) for p in pts], (0, 1, 0))
    sea_y, R = -0.2, 66.0
    for k in range(K):
        a0, a1 = 2 * math.pi * k / K, 2 * math.pi * (k + 1) / K
        pts = [edge(k, 1.62, sea_y), (R * math.cos(a0), sea_y, R * math.sin(a0)),
               (R * math.cos(a1), sea_y, R * math.sin(a1)), edge(k + 1, 1.62, sea_y)]
        b.face(pts, m["sea"], [(p[0] / 8, -p[2] / 8) for p in pts], (0, 1, 0))
    # the sky: a dome round it all, facing in
    seg, rows = 48, 12
    for i in range(seg):
        for j in range(rows):
            u0, u1 = i / seg, (i + 1) / seg
            v0, v1 = j / rows, (j + 1) / rows

            def at(u, v):
                az, el = 2 * math.pi * u, v * math.pi / 2
                return (R * math.cos(el) * math.sin(az), sea_y - 0.5 + R * math.sin(el), R * math.cos(el) * math.cos(az))
            pts = [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)]
            mid = Vector(at((u0 + u1) / 2, (v0 + v1) / 2))
            b.face(pts, m["sky"], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], tuple(-mid))
    # far out: two islands and a sail
    for (x, z, rx, ry) in ((-38.0, 46.0, 9.0, 2.2), (44.0, 30.0, 6.0, 1.6)):
        b.sphere((x, sea_y - 0.2, z), rx, m["island"], seg=16, rings=6, squash=ry / rx)
    sx, sz = 18.0, 40.0
    b.box((sx - 1.6, sea_y, sz - 0.4), (sx + 1.6, sea_y + 0.45, sz + 0.4), m["hull"])
    b.face([(sx - 1.2, sea_y + 0.45, sz), (sx + 1.3, sea_y + 0.45, sz), (sx - 0.9, sea_y + 4.2, sz)], m["white"], None,
           (0, 0, -1))
    b.face([(sx - 1.2, sea_y + 0.45, sz), (sx + 1.3, sea_y + 0.45, sz), (sx - 0.9, sea_y + 4.2, sz)], m["white"], None,
           (0, 0, 1))

    # the back wall: a beach hut's, painted boards
    wall_with_holes(b, m["panel"], "back", [], 1.0)
    wall_box(b, m["wood"], "back", 0.0, X1 - X0, H - 0.16, H, 0.0, 0.1, tile=1.0)
    # boards behind what was against the other walls: (wall, a0, a1, top)
    huts = [("left", 10.0 - 6.2, 10.0 - 2.8, 3.55), ("left", 10.0 + 1.8, 10.0 + 4.5, 3.4),
            ("right", 10.0 - 4.9, 10.0 - 1.5, 3.45), ("right", 10.0 + 3.0, 10.0 + 8.6, 3.6),
            ("right", 0.0, 3.4, 3.4), ("front", 15.0 - 9.0, 15.0 - 6.0, 3.3)]
    for wall, a0, a1, top in huts:
        lo_y = 2.25 if (wall, a0) == ("left", 10.0 - 6.2) else 0.0
        wall_box(b, m["panel"], wall, a0, a1, lo_y, top, -0.1, 0.0, tile=1.0)
        wall_box(b, m["wood"], wall, a0 - 0.05, a1 + 0.05, top, top + 0.1, -0.14, 0.04, tile=1.0)
        for a in (a0, a1):
            wall_box(b, m["wood"], wall, a - 0.07, a + 0.07, 0.0, top + 0.1, -0.16, 0.0, tile=1.0)
    # the cabana round the mirror: a striped awning over it
    P = WALLS["front"][0]
    a0, a1 = 15.0 - 9.0, 15.0 - 6.0
    b.face([P(a0, 3.3, 0.0), P(a1, 3.3, 0.0), P(a1, 2.95, 0.7), P(a0, 2.95, 0.7)], m["stripes"],
           [(0, 0), (1, 0), (1, 1), (0, 1)], None)
    # a railing round the rest, posts and rails of weathered wood
    for wall in WALLS:
        if wall == "back":
            continue
        L = WALLS[wall][2]
        gaps = [(13.2, 16.8)] if wall == "front" else []
        a = 0.0
        while a <= L + 1e-6:
            if not any(g0 - 0.01 < a < g1 + 0.01 for g0, g1 in gaps):
                wall_box(b, m["wood"], wall, a - 0.06, a + 0.06, 0.0, 1.08, -0.12, 0.0, tile=1.0)
            a += 2.5
        spans = [(0.0, 13.2), (16.8, L)] if wall == "front" else [(0.0, L)]
        for s0, s1 in spans:
            wall_box(b, m["wood"], wall, s0, s1, 1.02, 1.08, -0.14, 0.02, tile=1.0)
            wall_box(b, m["wood"], wall, s0, s1, 0.5, 0.56, -0.1, -0.02, tile=1.0)
    # the pergola: posts at the corners and along the sides, beams round the top and across (the
    # room's two pillars, cased in wood, hold up the cross beams, the island's sign hangs from one;
    # the posts along the sides stand where they hide none of the signs on the walls)
    top = H
    for x in (X0, -7.5 - 3.4, -1.9, 1.9, 7.5, X1):
        for z in (Z0, Z1):
            if x in (-1.9, 1.9) and z == Z0:
                continue
            b.box((x - 0.1, 0.0, z - 0.1), (x + 0.1, top, z + 0.1), m["wood"], tile=1.0)
    for x, zs in ((X0, (-2.8, 1.8)), (X1, (-1.5, 3.6))):
        for z in zs:
            b.box((x - 0.1, 0.0, z - 0.1), (x + 0.1, top, z + 0.1), m["wood"], tile=1.0)
    clad_pillars(b, m["wood"], 0.34, 1.0)
    for z in (-3.0, 3.6):
        b.box((X0, top - 0.24, z - 0.09), (X1, top, z + 0.09), m["wood"], tile=1.0)
    for z in (Z0, Z1):
        b.box((X0, top - 0.24, z - 0.09), (X1, top, z + 0.09), m["wood"], tile=1.0)
    for x in (X0, X1):
        b.box((x - 0.09, top - 0.24, Z0), (x + 0.09, top, Z1), m["wood"], tile=1.0)
    for x in (-9.0, -3.0, 4.0, 10.0):
        b.box((x - 0.06, top - 0.16, Z0), (x + 0.06, top - 0.02, Z1), m["wood"], tile=1.0)
    # shade sails, high
    b.face([(3.0, top - 0.05, Z1), (12.5, top - 0.05, Z1), (8.0, top - 0.2, 3.6)], m["coral"], None, None)
    b.face([(-14.0, top - 0.05, 3.6), (-6.0, top - 0.05, 3.6), (-10.0, top - 0.2, Z1)], m["teal"], None, None)
    # the way in: two posts and the sign across them; a boardwalk down to the water
    for x in (-2.05, 2.05):
        b.box((x - 0.11, 0.0, Z1 - 0.11), (x + 0.11, 3.75, Z1 + 0.11), m["wood"], tile=1.0)
    b.box((-2.3, 2.95, Z1 - 0.05), (2.3, 3.62, Z1 + 0.05), m["wood"], tile=1.0)
    b.face([(-2.25, 2.98, Z1 - 0.055), (2.25, 2.98, Z1 - 0.055), (2.25, 3.59, Z1 - 0.055), (-2.25, 3.59, Z1 - 0.055)],
           m["sign"], [(1, 0), (0, 0), (0, 1), (1, 1)], (0, 0, -1))
    b.face([(-2.25, 2.98, Z1 + 0.055), (2.25, 2.98, Z1 + 0.055), (2.25, 3.59, Z1 + 0.055), (-2.25, 3.59, Z1 + 0.055)],
           m["sign"], [(0, 0), (1, 0), (1, 1), (0, 1)], (0, 0, 1))
    b.box((-1.1, -0.3, Z1), (1.1, 0.04, Z1 + 13.5), m["wood"], tile=1.0)
    for z in range(int(Z1) + 2, int(Z1) + 14, 3):
        for x in (-1.0, 1.0):
            b.box((x - 0.08, -0.6, z - 0.08), (x + 0.08, 0.05, z + 0.08), m["wood"], tile=1.0)
    # palms on the sand
    palms = [(-19.0, 7.0, 0.3), (-18.6, -2.0, 1.4), (-20.5, -9.0, 2.0), (19.0, 7.5, 3.1), (18.6, -1.0, 4.4),
             (20.2, -8.5, 5.2), (-9.0, 14.6, 0.9), (5.5, 15.2, 2.6), (13.0, 13.6, 3.7), (-15.0, 13.2, 5.9)]
    for i, (x, z, turn) in enumerate(palms):
        palm(b, m, (x, ground_y(x, z), z), 5.6 + (i % 3) * 0.9, turn, i)
    # umbrellas and loungers
    for i, (x, z) in enumerate(((-6.0, 13.0), (4.5, 13.4), (9.8, 12.6), (-12.0, 12.2))):
        y = ground_y(x, z)
        b.cylinder((x, y, z), (0, 1, 0), 0.025, 2.2, m["white"], seg=8)
        for k in range(12):
            a0, a1 = 2 * math.pi * k / 12, 2 * math.pi * (k + 1) / 12
            rim = 1.15
            pts = [(x, y + 2.35, z), (x + rim * math.cos(a0), y + 1.95, z + rim * math.sin(a0)),
                   (x + rim * math.cos(a1), y + 1.95, z + rim * math.sin(a1))]
            b.face(pts, m["red"] if k % 2 == 0 else m["white"], None, (0, 1, 0))
        lx, lz = x + 0.9, z + 0.4
        b.box((lx - 0.3, y + 0.25, lz - 0.9), (lx + 0.3, y + 0.33, lz + 0.9), m["stripes"])
        b.box((lx - 0.3, y + 0.33, lz - 0.95), (lx + 0.3, y + 0.75, lz - 0.85), m["stripes"])
        for dx in (-0.25, 0.25):
            for dz in (-0.8, 0.8):
                b.box((lx + dx - 0.02, y, lz + dz - 0.02), (lx + dx + 0.02, y + 0.25, lz + dz + 0.02), m["white"])
    # light where the sun does not reach under the pergola's beams: the arcade's own, warm
    for x, z in ((-8.0, -5.0), (-8.0, 5.0), (6.0, -5.0), (6.0, 5.0)):
        t.lamp(f"fill_{x:+.0f}_{z:+.0f}", x, 3.5, z, (1.0, 0.94, 0.84), 45, 9.0)
    sun = beach_sun()
    t.env(sky=(0.42, 0.5, 0.62), ground=(0.4, 0.35, 0.27), fog=(0.78, 0.86, 0.94), fog_density=0.0035,
          clear=(0.62, 0.78, 0.95), sun=sun, sun_color=(2.5, 2.35, 2.1))
    return t.finish()


def ground_y(x, z):
    """How high the beach's sand is outside the room (it falls toward the water)."""
    over = max(0.0, max(abs(x) - X1, 0.0) / 13.0, max(abs(z) - Z1, 0.0) / 13.0)
    return -0.02 - 0.28 * min(1.0, over) ** 1.5


def palm(b, m, foot, height, turn, seed):
    """A palm: a ringed trunk leaning and curving up, a crown of drooping fronds, coconuts."""
    import random
    r = random.Random(seed * 31 + 7)
    lean = Vector((math.cos(turn), 0, math.sin(turn)))
    pts = []
    for k in range(9):
        s = k / 8
        pts.append(Vector(foot) + lean * (0.9 * s * s * height * 0.35) + Vector((0, s * height, 0)))
    for k in range(8):
        p, q = pts[k], pts[k + 1]
        b.cylinder(tuple(p), tuple(q - p), 0.2 - 0.09 * k / 8, (q - p).length + 0.02, m["trunk"], seg=10,
                   r2=0.2 - 0.09 * (k + 1) / 8, caps=False)
    top = pts[-1]
    for k in range(3):
        a = 2 * math.pi * k / 3 + turn
        b.sphere(tuple(top + Vector((math.cos(a) * 0.15, -0.18, math.sin(a) * 0.15))), 0.1, m["coconut"], seg=8,
                 rings=5)
    for k in range(10):
        a = 2 * math.pi * k / 10 + r.random() * 0.3
        out = Vector((math.cos(a), 0, math.sin(a)))
        side = Vector((-math.sin(a), 0, math.cos(a)))
        length = 2.6 + r.random() * 0.8
        rise = 0.35 + r.random() * 0.4
        n = 6
        spine = []
        for j in range(n + 1):
            s = j / n
            spine.append(top + out * (length * s) + Vector((0, rise * math.sin(math.pi * s * 0.8) - 1.4 * s * s, 0)))
        for j in range(n):
            w0 = 0.5 * (1 - 0.6 * j / n)
            w1 = 0.5 * (1 - 0.6 * (j + 1) / n)
            p0, p1 = spine[j], spine[j + 1]
            b.face([tuple(p0 - side * w0), tuple(p0 + side * w0), tuple(p1 + side * w1), tuple(p1 - side * w1)],
                   m["frond"], [(0.5 - 0.5 * w0 / 0.5, j / n), (0.5 + 0.5 * w0 / 0.5, j / n),
                                (0.5 + 0.5 * w1 / 0.5, (j + 1) / n), (0.5 - 0.5 * w1 / 0.5, (j + 1) / n)], None)


def build_theme(name, out_dir):
    fresh()
    {"office": theme_office, "medieval": theme_medieval, "beach": theme_beach}[name]()
    export(os.path.join(out_dir, f"arcade_theme_{name}.glb"), lights=True)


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


def main(out_dir, new_art=False, only=None):
    """Everything (only None), or only the rooms players unlock named in only (office, medieval, beach)."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    if only:
        THART.write_all(TEX)
        for name in only:
            build_theme(name, out_dir)
        log(f"done in {time.time() - t0:.0f} s")
        return
    paths = ART.write_all(TEX, new_art=new_art)
    paths.update(THART.write_all(TEX))
    paths.update(PART.write_all(TEX))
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
    texts = [o for o in room.coll.objects if o.name.startswith(("sign_", "shell_sign_"))]
    apply_transforms(texts)
    save_blend(os.path.join(out_dir, "arcade_room.blend"))
    export(os.path.join(out_dir, "arcade_room.glb"), lights=True)
    for name in THEMES:
        build_theme(name, out_dir)
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args = [a for a in argv if not a.startswith("--")]
    themes = [a.split("=", 1)[1] for a in argv if a.startswith("--theme=")]
    main(args[0] if args else os.path.join(HERE, "export"), new_art="--new-art" in argv,
         only=[n for t in themes for n in t.split(",")] or None)
