"""
The buildings of Larson's Game - cottages, a two-storey house, a log cabin,
a windmill and a watermill, and the castle's pieces (wall, gatehouse, keep,
round and square towers, a turret, a spire) - modelled here in code from the
building kit (kit.py) and rendered in Blender from the game's 24 views (8
directions x 3 camera heights), at the scenery's pixel (3.75 cm).

A building is not drawn in colours here. Each of its parts - its walls, its
side walls, its roof, the trim, the door, the shutters, the windows, the
foundation, the chimney, ... - is left for the game to colour and pattern:
every pixel of a view keeps WHICH PART it shows, how it is SHADED (light,
mid, shadow, or a line), WHERE ON THE PART it is (its texture coordinates, so
the game lays brick, plaster, thatch or any of buildings/textures.py's
patterns over it) and HOW DEEP it is (so the game sorts it pixel by pixel
against the player walking round it). Any part takes any colour and any
pattern, as walls do in the Sims, without rendering again.

    /opt/bpy52/bin/python buildings/buildings.py passes CACHE [only=cottage,keep] [views=middle_s] [threads=4]
    python buildings/buildings.py draw CACHE /path/to/Larsons-Game/assets/buildings [preview=buildings/previews]
    python buildings/buildings.py mesh /path/to/Larsons-Game/assets/buildings      # the 3D models (no Blender)

Each building is written to assets/buildings/<key>/:

    profile.json            its parts (name, default colour, default pattern), its views' sizes and
                            where its ground point is in them, its footprint (what is solid), its door,
                            whether it has an inside, its turning part (a mill's sails, its wheel)
    <elev>_<dir>.png        a view: RGBA, R = part * 16 + shade (1 outline, 2 inner line,
                            3 shadow, 4 mid, 5 light), G and B = the texel it shows (u, v), A = its
                            depth (1 - 255 over profile "depth"; 0: nothing there)
    <elev>_<dir>_anim.png   the turning part's frames side by side, the same way

The building faces -y (its front, its door, towards the "s" view's camera),
+z up, its ground on z = 0, its middle at x = y = 0.
"""

import json
import math
import os
import sys
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit                                                    # noqa: E402
from kit import Mesh, T, Rz, Rx, Ry, box, cbox                # noqa: E402

PIXEL = 4.8 / 128              # metres a pixel: the scenery's (a tree's 4.8 m frame is 128 pixels)
TEXEL = PIXEL                  # a pattern's texel: a pixel, seen square on
SCALE = 1.25                   # every building made this much bigger than it is modelled: a door well over her
                               # head (she stands about 1.95 m in her sprites), as buildings are in games
SUPER = 2                      # rendered at twice the size and reduced
ELEVATIONS = {"side": 0.0, "middle": 45.0, "top": 90.0}
DIRECTIONS = {"s": 0, "se": 45, "e": 90, "ne": 135, "n": 180, "nw": -135, "w": -90, "sw": -45}
# the light, in the camera's space (x right, y up, z into the picture): from the upper left and in front
LIGHT = np.array([-0.52, 0.62, -0.58])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
UV_OFFSET = 4096.0             # added to the texture coordinates as they are rendered, to keep them positive

SHADE_OUTLINE, SHADE_INNER, SHADE_SHADOW, SHADE_MID, SHADE_LIGHT = 1, 2, 3, 4, 5


class Part:
    def __init__(self, label, colour, texture, glow=False, cyl=None):
        self.label = label
        self.colour = colour
        self.texture = texture
        self.glow = glow              # lit from inside at night (windows)
        self.cyl = cyl                # (cx, cy, r): its pattern wraps round an upright axis


class Building:
    key = "?"
    label = "?"
    interior = True
    anim_frames = 0                   # the turning part's frames (0: none)
    anim_degrees = 90.0               # how far it turns over them (then it looks as it began)
    anim_speed = 30.0                 # degrees a second it turns, in the game
    pixel = PIXEL                     # metres a pixel of its views (and a texel of its patterns)
    scale = SCALE                     # how much bigger than modelled it is made
    jump = 0.35                       # a step in depth this big (metres) is drawn as a line
    group = "building"                # where the editor files it: "building", "town", "furniture" (inside), "fixture"
    mesh_only = False                 # only ever drawn as its 3D model (no views rendered)
    sprite_only = False               # only ever drawn from its views
    shelf = None                      # furniture: where the editor files it (kitchen, decor, plants, farm, clutter)
    flame = None                      # a light's fitting: where its flame is (its own metres, made bigger)
    stands = False                    # a light's fitting that stands on the ground (not hung or set on something)

    def __init__(self):
        self.parts = OrderedDict()
        self.meshes = OrderedDict()
        self.anim = OrderedDict()     # the turning parts' meshes, at rest
        self.anim_pivot = None        # (point, axis) it turns about
        self.footprint = []           # ["box", cx, cy, w, d] / ["circle", cx, cy, r]
        self.steps = []               # ["box", cx, cy, w, d, top]: what she walks up onto - a porch, a step, stairs
        self.door = None              # [x, y]: where she stands to go in
        self.build()
        self.rescale(self.scale)

    def rescale(self, s):
        """Make it all `s` times bigger, about its middle on the ground (its patterns' texels stay pixels)."""
        S = np.diag([s, s, s, 1.0])
        self.meshes = OrderedDict((k, m.moved(S)) for k, m in self.meshes.items())
        self.anim = OrderedDict((k, m.moved(S)) for k, m in self.anim.items())
        if self.anim_pivot is not None:
            self.anim_pivot = (tuple(float(c) * s for c in self.anim_pivot[0]), self.anim_pivot[1])
        self.footprint = [[f[0]] + [round(float(v) * s, 3) for v in f[1:]] for f in self.footprint]
        self.steps = [[f[0]] + [round(float(v) * s, 3) for v in f[1:]] for f in self.steps]
        if self.door is not None:
            self.door = [round(float(v) * s, 3) for v in self.door]
        if self.flame is not None:
            self.flame = [round(float(v) * s, 3) for v in self.flame]
        for p in self.parts.values():
            if p.cyl is not None:
                p.cyl = tuple(float(c) * s for c in p.cyl)

    def part(self, key, label, colour, texture, **kw):
        self.parts[key] = Part(label, colour, texture, **kw)
        self.meshes.setdefault(key, Mesh())

    def add(self, key, mesh, M=None):
        self.meshes[key].add(mesh, M)

    def add_anim(self, key, mesh, M=None):
        self.anim.setdefault(key, Mesh()).add(mesh, M)

    def build(self):
        raise NotImplementedError

    def anim_matrix(self, frame):
        """The turning parts' transform at `frame`."""
        p, axis = self.anim_pivot
        a = self.anim_degrees * frame / self.anim_frames
        R = {"x": Rx, "y": Ry, "z": Rz}[axis](a)
        return T(*p) @ R @ T(*(-np.asarray(p)))

    def all_meshes(self, frame=None):
        out = OrderedDict((k, m) for k, m in self.meshes.items() if not m.empty())
        for k, m in self.anim.items():
            out[k] = m if frame is None else m.moved(self.anim_matrix(frame))
        return out

    def part_index(self, key):
        return list(self.parts).index(key) + 1

    def step(self, x0, x1, y0, y1, top):
        """Something she walks up onto: the box x0..x1, y0..y1 (its own metres), its top `top` up."""
        self.steps.append(["box", (x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0), abs(y1 - y0), top])

    def step_on_wall(self, side, W, D, along, x0, x1, y0, y1, top):
        """A step built in a wall's frame (x along it, y out of it negative) on the side of a W x D block."""
        M = kit.on_wall(Mesh().poly([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)]), side, W, D, along)
        a = np.array(M.v)
        lo, hi = a.min(axis=0), a.max(axis=0)
        self.step(lo[0], hi[0], lo[1], hi[1], top)


# ------------------------------------------------------------------ shared pieces

def house_block(b, W, D, eave, pitch, wall_t=0.3, over=0.4, gable_over=0.35, roof_thick=0.16,
                walls="walls", sides="side_walls", plinth=0.35):
    """Four walls with gables on the left and right, a roof over them and a plinth under.

    The side walls' gables reach up into the roof's slab, half way through it - never up to its top,
    where they would show through it (their faces and the roof's in the same place). b.roof_under(y)
    then says how high the roof's underside is over y (metres from the ridge's line, either way) and
    b.roof_top(y) its top, for what stands under the eaves."""
    b.add("foundation", box(-W / 2 - 0.08, W / 2 + 0.08, -D / 2 - 0.08, D / 2 + 0.08, -0.6, plinth))
    roof, zr = kit.gable_roof(W, D, eave, pitch, over=over, gable_over=gable_over, thick=roof_thick)
    b.add("roof", roof)
    t = math.tan(math.radians(pitch))
    k = roof_thick / math.cos(math.radians(pitch))
    b.roof_top = lambda y: eave - (abs(y) - D / 2) * t
    b.roof_under = lambda y: eave - k - (abs(y) - D / 2) * t
    b.add(walls, box(-W / 2 + wall_t, W / 2 - wall_t, -D / 2, -D / 2 + wall_t, 0, eave, skip=("bottom",)))
    b.add(walls, box(-W / 2 + wall_t, W / 2 - wall_t, D / 2 - wall_t, D / 2, 0, eave, skip=("bottom",)))
    b.add(sides, kit.gable_wall(W / 2, D, eave - k / 2, zr - k / 2, wall_t, +1))
    b.add(sides, kit.gable_wall(W / 2, D, eave - k / 2, zr - k / 2, wall_t, -1))
    # the ceiling under the roof, so nothing shows through from above
    b.add(walls, box(-W / 2 + wall_t, W / 2 - wall_t, -D / 2 + wall_t, D / 2 - wall_t, eave - 0.1, eave,
                     skip=("bottom",)))
    return zr


def corner_boards(b, W, D, z0, z1, part="trim", w=0.16, out=0.04):
    """A post on each corner, standing `out` proud of both walls - up into the roof's slab, not through it."""
    if hasattr(b, "roof_under"):
        z1 = min(z1, (b.roof_under(D / 2 + out) + b.roof_top(D / 2 + out)) / 2)
    for sx in (-1, 1):
        for sy in (-1, 1):
            xa, xb = sorted((sx * (W / 2 + out), sx * (W / 2 + out - w)))
            ya, yb = sorted((sy * (D / 2 + out), sy * (D / 2 + out - w)))
            b.add(part, box(xa, xb, ya, yb, z0, z1))


def fit_window(b, side, W, D, along, sill=0.95, w=0.8, h=1.0, shutters=True, cross=True):
    glass, frame, sh = kit.window(w, h, sill, shutters=shutters, cross=cross)
    b.add("windows", kit.on_wall(glass, side, W, D, along))
    b.add("trim", kit.on_wall(frame, side, W, D, along))
    if shutters:
        b.add("shutters", kit.on_wall(sh, side, W, D, along))


def fit_door(b, side, W, D, along, w=1.0, h=2.05, arched=False, step=True, z=0.0):
    d, fr = kit.door(w, h, arched=arched)
    M = T(0, 0, z)
    b.add("door", kit.on_wall(d.moved(M), side, W, D, along))
    b.add("trim", kit.on_wall(fr.moved(M), side, W, D, along))
    if step:
        s = box(-w / 2 - 0.25, w / 2 + 0.25, -0.55, 0.0, -0.3, z + 0.16)
        b.add("foundation", kit.on_wall(s, side, W, D, along))
        b.step_on_wall(side, W, D, along, -w / 2 - 0.25, w / 2 + 0.25, -0.55, 0.0, z + 0.16)


def fit_slit(b, side, W, D, along, z0=2.0, h=1.0, part_dark="slits", part_dress="trim"):
    dark, dress = kit.slit(h=h, z0=z0)
    b.add(part_dark, kit.on_wall(dark, side, W, D, along))
    b.add(part_dress, kit.on_wall(dress, side, W, D, along))


def on_circle(mesh, cx, cy, r, deg):
    """A fitting built in a wall's frame put on a round wall of radius r, facing out at `deg` (0: +x)."""
    a = math.radians(deg)
    return mesh.moved(T(cx + r * math.cos(a), cy + r * math.sin(a), 0) @ Rz(deg + 90))


def portal_door(b, place, out, w=1.0, h=2.0, arched=True, part="trim"):
    """A door in a round tower's plinth: a stone surround standing `out` proud of the wall's face (as far as
    the plinth at its foot, and a little more) with the door and its frame on its front, a step before it -
    so the door comes down to the ground, square to the wall, never half hidden behind the plinth. `place`
    puts a fitting built in a wall's frame (x along, the face at y = 0 facing -y) on the wall."""
    P = out + 0.04
    surround = box(-w / 2 - 0.32, w / 2 + 0.32, -P, 0.5, -0.3, h + (w / 2 if arched else 0) + 0.32)
    b.add(part, place(surround))
    d, fr = kit.door(w, h, arched=arched)
    b.add("door", place(d.moved(T(0, -P, 0))))
    b.add("trim", place(fr.moved(T(0, -P, 0))))
    step = box(-w / 2 - 0.25, w / 2 + 0.25, -P - 0.5, -P, -0.3, 0.16)
    b.add("foundation", place(step))
    a = np.array(place(Mesh().poly([(-w / 2 - 0.25, -P - 0.5, 0), (w / 2 + 0.25, -P - 0.5, 0),
                                    (w / 2 + 0.25, -P + 0.2, 0), (-w / 2 - 0.25, -P + 0.2, 0)])).v)
    lo, hi = a.min(axis=0), a.max(axis=0)
    b.step(lo[0], hi[0], lo[1], hi[1], 0.16)
    return P


def chimney(b, x, y, z0, z1, s=0.7, part="chimney"):
    b.add(part, box(x - s / 2, x + s / 2, y - s / 2, y + s / 2, z0, z1))
    b.add(part, box(x - s / 2 - 0.08, x + s / 2 + 0.08, y - s / 2 - 0.08, y + s / 2 + 0.08, z1, z1 + 0.16))


def battlements_round(b, W, D, z, part="battlements", depth=0.45, parapet=0.55, merlon=0.7):
    """Merlons on all four edges of a W x D top."""
    for side, L in (("front", W), ("back", W), ("right", D), ("left", D)):
        m = kit.straight_battlements(-L / 2, L / 2, 0.0, z, depth=depth, parapet=parapet, merlon=merlon)
        b.add(part, kit.on_wall(m, side, W, D))
    # the walkway behind them
    b.add(part, box(-W / 2 + depth, W / 2 - depth, -D / 2 + depth, D / 2 - depth, z - 0.05, z + 0.02,
                    skip=("bottom",)))


def string_course(b, W, D, z, h=0.22, out=0.07, part="trim"):
    b.add(part, box(-W / 2 - out, W / 2 + out, -D / 2 - out, D / 2 + out, z, z + h))


# ------------------------------------------------------------------ the buildings

BUILDINGS = OrderedDict()


def register(cls):
    BUILDINGS[cls.key] = cls
    return cls


@register
class Cottage(Building):
    key, label = "cottage", "Cottage"

    def build(self):
        W, D, E = 7.0, 5.4, 3.0
        self.part("walls", "Front and back walls", "#d8c8a0", "plaster")
        self.part("side_walls", "Side walls", "#d8c8a0", "plaster")
        self.part("roof", "Roof", "#c8a048", "thatch")
        self.part("trim", "Trim", "#5a3a22", "timber")
        self.part("door", "Door", "#7a4a2a", "boards")
        self.part("shutters", "Shutters", "#4e6e3a", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("foundation", "Foundation", "#8a867e", "fieldstone")
        self.part("chimney", "Chimney", "#8a8276", "fieldstone")
        zr = house_block(self, W, D, E, 50, over=0.45, gable_over=0.35, roof_thick=0.3)
        corner_boards(self, W, D, 0.35, E)
        fit_door(self, "front", W, D, -1.3)
        fit_window(self, "front", W, D, 1.3)
        fit_window(self, "back", W, D, -1.6)
        fit_window(self, "back", W, D, 1.6)
        fit_window(self, "right", W, D, 0)
        fit_window(self, "left", W, D, 0)
        chimney(self, W / 2 - 0.75, 0.7, 2.0, zr + 0.9)
        self.footprint = [["box", 0, 0, W, D]]
        self.door = [-1.3, -D / 2 - 0.8]


@register
class House(Building):
    key, label = "house", "Town house"

    def build(self):
        W, D, E = 8.0, 6.0, 5.4
        self.part("walls", "Front and back walls", "#e4dac4", "plaster")
        self.part("side_walls", "Side walls", "#e4dac4", "plaster")
        self.part("beams", "Beams", "#4a3020", "timber")
        self.part("roof", "Roof", "#a84a30", "clay_tiles")
        self.part("trim", "Trim", "#4a3020", "timber")
        self.part("door", "Door", "#6a3c22", "boards")
        self.part("shutters", "Shutters", "#3c5c8a", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("foundation", "Foundation", "#8e8a82", "stone_blocks")
        self.part("chimney", "Chimney", "#9a4a36", "brick")
        zr = house_block(self, W, D, E, 42, over=0.45, gable_over=0.4, roof_thick=0.16)
        # the timber frame on every face: sills, the floor's beam, the top plate, posts and braces
        for side, L in (("front", W), ("back", W), ("right", D), ("left", D)):
            fr = Mesh()
            # the top plate: under the eaves on the front and back (the roof comes down over them there)
            top = E - 0.12 if side in ("right", "left") else min(E - 0.12, self.roof_under(D / 2 + 0.05) - 0.08)
            for z in (0.45, 2.75, top):
                fr.add(kit.beam((-L / 2, z), (L / 2, z)))
            n = 5 if L > 7 else 4
            xs = [-L / 2 + 0.08 + i * (L - 0.16) / (n - 1) for i in range(n)]
            for x in xs:
                fr.add(kit.beam((x, 0.45), (x, top)))
            # braces in the end panels of each storey
            fr.add(kit.beam((xs[0], 0.45), (xs[1], 2.75), size=0.12))
            fr.add(kit.beam((xs[-1], 0.45), (xs[-2], 2.75), size=0.12))
            fr.add(kit.beam((xs[0], 2.75), (xs[1], top), size=0.12))
            fr.add(kit.beam((xs[-1], 2.75), (xs[-2], top), size=0.12))
            self.add("beams", kit.on_wall(fr, side, W, D))
        # the gables' king posts
        for side in ("right", "left"):
            g = Mesh()
            g.add(kit.beam((0, E), (0, zr - 0.3)))
            g.add(kit.beam((-D / 4, E), (0, zr - 0.6), size=0.12))
            g.add(kit.beam((D / 4, E), (0, zr - 0.6), size=0.12))
            self.add("beams", kit.on_wall(g, side, W, D))
        fit_door(self, "front", W, D, 0.0, h=2.1)
        for x in (-2.4, 2.4):
            fit_window(self, "front", W, D, x)
            fit_window(self, "back", W, D, x)
        for x in (-2.4, 0.0, 2.4):
            fit_window(self, "front", W, D, x, sill=3.3)
            fit_window(self, "back", W, D, x, sill=3.3)
        for side in ("right", "left"):
            fit_window(self, side, W, D, 0.0)
            fit_window(self, side, W, D, 0.0, sill=3.3)
        chimney(self, -W / 2 + 0.8, 0.9, 4.0, zr + 1.0, s=0.75)
        self.footprint = [["box", 0, 0, W, D]]
        self.door = [0.0, -D / 2 - 0.8]


@register
class Cabin(Building):
    key, label = "cabin", "Log cabin"

    def build(self):
        W, D, E = 6.0, 4.8, 2.5
        self.part("walls", "Front and back walls", "#8a5a34", "logs")
        self.part("side_walls", "Side walls", "#8a5a34", "logs")
        self.part("roof", "Roof", "#6a5444", "shingles")
        self.part("porch", "Porch", "#7a5a3a", "floorboards")
        self.part("trim", "Trim", "#4e3420", "timber")
        self.part("door", "Door", "#5e3a22", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("foundation", "Foundation", "#7e7a74", "fieldstone")
        self.part("chimney", "Chimney", "#867c70", "fieldstone")
        zr = house_block(self, W, D, E, 32, over=0.5, gable_over=0.45, roof_thick=0.16, plinth=0.25)
        # the logs' ends crossing at the corners: the front and back walls' logs and the side walls' by turns
        for k in range(8):
            z = 0.25 + k * 0.3
            # (a log end the roof's slab would not cover, out past the eaves, is left off: none shows through it)
            if z + 0.26 > self.roof_under(D / 2 + (0.14 if k % 2 == 0 else 0.32)) + 0.02:
                continue
            for sx in (-1, 1):
                for sy in (-1, 1):
                    x, y = sx * W / 2, sy * D / 2
                    if k % 2 == 0:
                        xa, xb = sorted((x - sx * 0.15, x + sx * 0.32))
                        self.add("walls", box(xa, xb, y - 0.14, y + 0.14, z, z + 0.26))
                    else:
                        ya, yb = sorted((y - sy * 0.15, y + sy * 0.32))
                        self.add("side_walls", box(x - 0.14, x + 0.14, ya, yb, z, z + 0.26))
        # the porch: a deck she walks up onto, posts she goes round, a roof of its own
        self.add("porch", box(-W / 2 + 0.2, W / 2 - 0.2, -D / 2 - 1.9, -D / 2, -0.3, 0.32))
        self.step(-W / 2 + 0.2, W / 2 - 0.2, -D / 2 - 1.9, -D / 2, 0.3)       # (a little under its boards: a step up)
        posts = []
        for x in (-W / 2 + 0.4, 0.0, W / 2 - 0.4):
            self.add("trim", box(x - 0.1, x + 0.1, -D / 2 - 1.8, -D / 2 - 1.6, 0.32, 2.2))
            posts.append(["box", x, -D / 2 - 1.7, 0.2, 0.2])
        self.add("trim", box(-W / 2 + 0.2, W / 2 - 0.2, -D / 2 - 1.85, -D / 2 - 1.55, 2.05, 2.25))
        pr = kit.extrude([(-D / 2 - 2.15, 2.12), (-D / 2, 2.55), (-D / 2, 2.68), (-D / 2 - 2.15, 2.25)],
                         (0, 1, 0), (0, 0, 1), (0, 0, 0), -W / 2 + 0.05, W / 2 - 0.05)
        self.add("roof", pr)
        fit_door(self, "front", W, D, -0.9, step=False)
        fit_window(self, "front", W, D, 1.4, shutters=False)
        fit_window(self, "back", W, D, 0.0, shutters=False)
        fit_window(self, "left", W, D, 0.0, shutters=False)
        # a stone chimney up the right gable, outside
        x0 = W / 2 + 0.32
        self.add("chimney", box(x0, x0 + 0.9, -0.6, 0.6, -0.3, 1.6))
        self.add("chimney", kit.extrude([(-0.6, 1.6), (0.6, 1.6), (0.35, 2.1), (-0.35, 2.1)], (0, 1, 0), (0, 0, 1),
                                        (0, 0, 0), x0, x0 + 0.9))
        self.add("chimney", box(x0 + 0.1, x0 + 0.8, -0.35, 0.35, 2.1, zr + 0.7))
        self.footprint = [["box", 0, 0, W, D], ["box", W / 2 + 0.77, 0, 0.9, 1.2]] + posts
        self.door = [-0.9, -D / 2 - 1.2]


@register
class Windmill(Building):
    key, label = "windmill", "Windmill"
    anim_frames, anim_degrees, anim_speed = 8, 90.0, 40.0

    def build(self):
        H, r0, r1 = 8.6, 2.6, 1.95
        seg, ph = 8, math.pi / 8
        ap = math.cos(math.pi / seg)
        self.part("walls", "Tower", "#e2d8c0", "plaster", cyl=(0, 0, 2.3))
        self.part("roof", "Cap", "#5a4a40", "shingles", cyl=(0, 0, 2.0))
        self.part("trim", "Trim", "#4e3420", "timber")
        self.part("door", "Door", "#6a3c22", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("foundation", "Foundation", "#8a867e", "fieldstone")
        self.part("sail_frame", "Sail frames", "#6a4a2e", "timber")
        self.part("sails", "Sails", "#e8e0cc", "woven")
        self.add("foundation", kit.cylinder(0, 0, r0 + 0.2, r0 + 0.12, -0.6, 0.45, seg, phase=ph))
        self.add("walls", kit.cylinder(0, 0, r0, r1, 0.0, H, seg, bottom=False, phase=ph))
        self.add("trim", kit.cylinder(0, 0, r1 + 0.12, r1 + 0.12, H - 0.25, H, seg, phase=ph))
        self.add("roof", kit.cone(0, 0, r1 + 0.32, H, 2.1, seg * 2))
        self.add("trim", kit.cylinder(0, 0, 0.1, 0.1, H + 2.0, H + 2.6, 6))
        # door and windows on the front face, leaning back with the taper
        tilt = math.degrees(math.atan((r0 - r1) * ap / H))

        def front(m, z):
            y = -(r0 + (r1 - r0) * z / H) * ap
            return m.moved(T(0, y, z) @ Rx(-tilt) @ T(0, 0, -z))

        d, fr = kit.door(1.0, 2.1, arched=True)
        self.add("door", front(d, 1.0))
        self.add("trim", front(fr, 1.0))
        for z in (3.6, 6.2):
            g, f, _ = kit.window(0.6, 0.8, z, shutters=False)
            self.add("windows", front(g, z + 0.4))
            self.add("trim", front(f, z + 0.4))
        for deg in (90, 180, 0):
            g, f, _ = kit.window(0.6, 0.8, 4.9, shutters=False)
            a = math.radians(deg)
            rr = (r0 + (r1 - r0) * 5.3 / H) * ap
            M = T(rr * math.cos(a), rr * math.sin(a), 0) @ Rz(deg + 90)
            self.add("windows", g.moved(M))
            self.add("trim", f.moved(M))
        # the windshaft out of the cap, and the four sails on it
        hub = np.array([0.0, -2.45, H + 0.75])
        self.add("trim", kit.cylinder(0, 0, 0.2, 0.2, 0, 1.4, 8).moved(T(*hub) @ Rx(-90) @ T(0, 0, -0.3)))
        for k in range(4):
            arm = Mesh()
            arm.add(box(-0.09, 0.09, -0.09, 0.09, 0.25, 5.2))                 # the stock, up from the hub
            cloth = box(0.12, 1.25, -0.03, 0.03, 1.1, 5.0)
            bars = Mesh()
            for z in np.arange(1.1, 5.01, 0.48):
                bars.add(box(0.09, 1.3, -0.07, -0.03, z - 0.04, z + 0.04))
            bars.add(box(1.22, 1.3, -0.07, -0.03, 1.1, 5.0))
            M = T(*hub) @ T(0, -0.25, 0) @ Ry(90 * k + 12)
            self.add_anim("sail_frame", arm, M)
            self.add_anim("sail_frame", bars, M)
            self.add_anim("sails", cloth, M)
        self.add_anim("sail_frame", kit.cylinder(0, 0, 0.32, 0.32, 0, 0.35, 8).moved(T(*hub) @ T(0, -0.1, 0) @ Rx(90)))
        self.anim_pivot = (hub, "y")
        self.footprint = [["circle", 0, 0, r0 + 0.1]]
        self.door = [0.0, -r0 - 0.9]


@register
class Watermill(Building):
    key, label = "watermill", "Watermill"
    anim_frames, anim_degrees, anim_speed = 8, 30.0, 24.0

    def build(self):
        W, D, E = 7.0, 5.6, 4.4
        self.part("walls", "Front and back walls", "#e0d4bc", "plaster")
        self.part("side_walls", "Side walls", "#e0d4bc", "plaster")
        self.part("lower_walls", "Stone base", "#8e8880", "fieldstone")
        self.part("roof", "Roof", "#5e4c40", "shingles")
        self.part("trim", "Trim", "#4e3420", "timber")
        self.part("door", "Door", "#6a3c22", "boards")
        self.part("shutters", "Shutters", "#7a3a2a", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("wheel", "Water wheel", "#6e4c30", "timber")
        zr = house_block(self, W, D, E, 40, over=0.45, gable_over=0.4)
        self.add("lower_walls", box(-W / 2 - 0.05, W / 2 + 0.05, -D / 2 - 0.05, D / 2 + 0.05, -0.3, 2.0))
        corner_boards(self, W, D, 2.0, E)
        # the door and the lower window stand on the stone base's face, 5 cm proud of the walls above it
        fit_door(self, "front", W, D + 0.1, -1.6)
        fit_window(self, "front", W, D + 0.1, 1.4, sill=1.0)
        fit_window(self, "front", W, D, -1.6, sill=2.75, h=0.9)
        fit_window(self, "front", W, D, 1.4, sill=2.75, h=0.9)
        fit_window(self, "back", W, D, 0.0, sill=2.75, h=0.9)
        fit_window(self, "left", W, D, 0.0, sill=2.75, h=0.9)
        # the axle out of the right wall, and the wheel on it
        c = np.array([W / 2 + 1.05, 0.0, 1.55])
        self.add("trim", kit.cylinder(0, 0, 0.16, 0.16, 0, 1.6, 8).moved(T(W / 2 - 0.1, 0, c[2]) @ Ry(90)))
        R, half = 2.15, 0.42
        wheel = Mesh()
        n = 24
        for side in (-half, half):
            for i in range(n):
                a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
                for rr0, rr1 in ((R - 0.16, R),):
                    p = [(rr0 * math.cos(a0), rr0 * math.sin(a0)), (rr0 * math.cos(a1), rr0 * math.sin(a1)),
                         (rr1 * math.cos(a1), rr1 * math.sin(a1)), (rr1 * math.cos(a0), rr1 * math.sin(a0))]
                    wheel.add(kit.extrude(p[::-1], (0, 1, 0), (0, 0, 1), (0, 0, 0), side - 0.05, side + 0.05))
            for i in range(12):
                a = 360.0 * i / 12
                wheel.add(box(side - 0.05, side + 0.05, -0.06, 0.06, 0.25, R - 0.1).moved(Rx(a)))
        for i in range(12):
            a = 360.0 * i / 12 + 15
            wheel.add(box(-half - 0.05, half + 0.05, -0.03, 0.03, R - 0.62, R + 0.12).moved(Rx(a)))
        wheel.add(kit.cylinder(0, 0, 0.32, 0.32, -half - 0.08, half + 0.08, 10).moved(Ry(90)))
        self.add_anim("wheel", wheel, T(*c))
        self.anim_pivot = (c, "x")
        self.footprint = [["box", 0, 0, W, D], ["box", c[0], 0, 1.0, 2 * R]]
        self.door = [-1.6, -D / 2 - 0.8]


class CastlePiece(Building):
    def stone_parts(self, walls_label="Walls"):
        self.part("walls", walls_label, "#9c978c", "stone_blocks")
        self.part("battlements", "Battlements", "#a8a398", "stone_blocks")
        self.part("trim", "Stone trim", "#bcb5a6", "smooth")
        self.part("foundation", "Plinth", "#86827a", "fieldstone")
        self.part("slits", "Arrow slits", "#1e1e26", "smooth")


@register
class CastleWall(CastlePiece):
    key, label = "castle_wall", "Castle wall"
    interior = False

    def build(self):
        L, D, H = 6.0, 1.8, 5.6
        self.stone_parts()
        self.add("foundation", box(-L / 2, L / 2, -D / 2 - 0.15, D / 2 + 0.15, -0.6, 0.7))
        self.add("walls", box(-L / 2, L / 2, -D / 2, D / 2, 0.0, H, skip=("bottom",)))
        b = kit.straight_battlements(-L / 2, L / 2, -D / 2, H, depth=0.45, parapet=0.6, merlon=0.75)
        self.add("battlements", b)
        self.add("battlements", box(-L / 2, L / 2, D / 2 - 0.3, D / 2, H, H + 0.7, skip=("bottom",)))
        self.add("trim", box(-L / 2, L / 2, -D / 2 - 0.06, -D / 2, H - 0.3, H - 0.08))
        for x in (-1.5, 1.5):
            fit_slit(self, "front", L, D, x, z0=2.6, h=1.2)
        self.footprint = [["box", 0, 0, L, D + 0.3]]


@register
class Gatehouse(CastlePiece):
    key, label = "gatehouse", "Gatehouse"

    def build(self):
        W, D, H = 6.0, 4.6, 7.6
        gw, spring = 3.0, 2.5
        self.stone_parts()
        self.part("portcullis", "Portcullis", "#3a3a42", "metal")
        self.part("door", "Door", "#5e3a22", "boards")
        self.add("foundation", box(-W / 2 - 0.15, -gw / 2, -D / 2 - 0.15, D / 2 + 0.15, -0.6, 0.6))
        self.add("foundation", box(gw / 2, W / 2 + 0.15, -D / 2 - 0.15, D / 2 + 0.15, -0.6, 0.6))
        self.add("walls", kit.arch_wall(W, D, H, gw, spring))
        battlements_round(self, W, D, H)
        string_course(self, W, D, H - 0.32)
        # the arch's dressing, and the portcullis half raised in it
        r = gw / 2
        n = 12
        for i in range(n):
            a0, a1 = math.pi * i / n, math.pi * (i + 1) / n
            q = [(-r * math.cos(a0), spring + r * math.sin(a0)), (-r * math.cos(a1), spring + r * math.sin(a1)),
                 (-(r + 0.3) * math.cos(a1), spring + (r + 0.3) * math.sin(a1)),
                 (-(r + 0.3) * math.cos(a0), spring + (r + 0.3) * math.sin(a0))]
            self.add("trim", kit.extrude(q, (1, 0, 0), (0, 0, 1), (0, 0, 0), D / 2, D / 2 + 0.06))
        bottom = spring + 0.35
        for x in np.arange(-r + 0.2, r - 0.1, 0.32):
            top = spring + math.sqrt(max(0.0, r * r - x * x)) - 0.02
            if top > bottom:
                self.add("portcullis", box(x - 0.04, x + 0.04, -D / 2 + 0.55, -D / 2 + 0.65, bottom - 0.2, top))
        for z in np.arange(bottom, spring + r, 0.36):
            half = math.sqrt(max(0.0, r * r - (z - spring) ** 2)) if z > spring else r
            self.add("portcullis", box(-half + 0.02, half - 0.02, -D / 2 + 0.53, -D / 2 + 0.67, z - 0.04, z + 0.04))
        for x in (-1.85, 1.85):
            fit_slit(self, "front", W, D, x, z0=4.4, h=1.2)
            fit_slit(self, "back", W, D, x, z0=4.4, h=1.2)
        for side in ("right", "left"):
            fit_slit(self, side, W, D, 0.0, z0=4.4, h=1.2)
        # a small door in the inner face of the gateway's right pier
        d, fr = kit.door(0.9, 1.9, arched=True)
        M = T(r, 0.6, 0) @ Rz(-90)
        self.add("door", d.moved(M))
        self.add("trim", fr.moved(M))
        self.footprint = [["box", -(W / 2 + r) / 2, 0, W / 2 - r, D], ["box", (W / 2 + r) / 2, 0, W / 2 - r, D]]
        self.door = [r - 0.7, 0.6]


@register
class RoundTower(CastlePiece):
    key, label = "round_tower", "Round tower"

    def build(self):
        R, H, seg = 2.4, 9.2, 20
        self.stone_parts("Walls")
        self.parts["walls"].cyl = (0, 0, R)
        self.parts["battlements"].cyl = (0, 0, R + 0.25)
        self.part("door", "Door", "#5e3a22", "boards")
        self.add("foundation", kit.cylinder(0, 0, R + 0.32, R + 0.06, -0.6, 1.0, seg))
        self.add("walls", kit.cylinder(0, 0, R, R, 0, H, seg, bottom=False))
        self.add("trim", kit.cylinder(0, 0, R, R + 0.28, H - 0.5, H, seg))
        self.add("battlements", kit.ring_battlements(0, 0, R + 0.28, H, depth=0.45, n=10))
        for deg, z in ((-90 + 50, 3.0), (-90 - 50, 3.0), (0, 5.6), (180, 5.6), (90, 3.6), (-90, 6.2)):
            dark, dress = kit.slit(h=1.1, z0=z)
            self.add("slits", on_circle(dark, 0, 0, R, deg))
            self.add("trim", on_circle(dress, 0, 0, R, deg))
        P = portal_door(self, lambda m: on_circle(m, 0, 0, R, -90), 0.32, 1.0, 2.0)
        self.footprint = [["circle", 0, 0, R + 0.1], ["box", 0, -R - P / 2 + 0.2, 1.64, P + 0.4]]
        self.door = [0.0, -R - P - 0.8]


@register
class SquareTower(CastlePiece):
    key, label = "square_tower", "Square tower"

    def build(self):
        W, H = 4.6, 10.0
        self.stone_parts()
        self.part("roof", "Roof", "#4a5068", "slate")
        self.part("door", "Door", "#5e3a22", "boards")
        self.add("foundation", box(-W / 2 - 0.2, W / 2 + 0.2, -W / 2 - 0.2, W / 2 + 0.2, -0.6, 0.8))
        self.add("walls", box(-W / 2, W / 2, -W / 2, W / 2, 0, H, skip=("bottom",)))
        string_course(self, W, W, 4.6)
        string_course(self, W, W, H - 0.3)
        battlements_round(self, W + 0.14, W + 0.14, H)
        self.add("roof", kit.pyramid(-W / 2 + 0.5, W / 2 - 0.5, -W / 2 + 0.5, W / 2 - 0.5, H, 3.2))
        for side in ("front", "back", "right", "left"):
            fit_slit(self, side, W, W, 0.0, z0=6.4, h=1.3)
            if side != "front":
                fit_slit(self, side, W, W, 0.0, z0=2.4, h=1.2)
        fit_door(self, "front", W, W, 0.0, arched=True, h=1.9)
        self.footprint = [["box", 0, 0, W, W]]
        self.door = [0.0, -W / 2 - 0.8]


@register
class Turret(CastlePiece):
    key, label = "turret", "Turret"

    def build(self):
        R, H, seg = 1.45, 7.6, 16
        self.stone_parts()
        self.parts["walls"].cyl = (0, 0, R)
        del self.parts["battlements"]
        del self.meshes["battlements"]
        self.part("roof", "Roof", "#4a5068", "slate", cyl=(0, 0, R + 0.4))
        self.part("door", "Door", "#5e3a22", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.add("foundation", kit.cylinder(0, 0, R + 0.28, R + 0.06, -0.6, 0.9, seg))
        self.add("walls", kit.cylinder(0, 0, R, R, 0, H, seg, bottom=False))
        self.add("trim", kit.cylinder(0, 0, R, R + 0.3, H - 0.6, H, seg))
        self.add("roof", kit.cone(0, 0, R + 0.5, H, 3.8, seg))
        self.add("trim", kit.cylinder(0, 0, 0.06, 0.06, H + 3.6, H + 4.4, 6))
        for deg, z in ((-90, 4.4), (0, 2.8), (180, 2.8), (90, 5.2)):
            dark, dress = kit.slit(h=1.0, z0=z)
            self.add("slits", on_circle(dark, 0, 0, R, deg))
            self.add("trim", on_circle(dress, 0, 0, R, deg))
        g, f, _ = kit.window(0.5, 0.75, H - 1.7, shutters=False, cross=False)
        for deg in (-90 + 60, -90 - 60):
            self.add("windows", on_circle(g, 0, 0, R, deg))
            self.add("trim", on_circle(f, 0, 0, R, deg))
        P = portal_door(self, lambda m: on_circle(m, 0, 0, R, -90), 0.28, 0.9, 1.9)
        self.footprint = [["circle", 0, 0, R + 0.1], ["box", 0, -R - P / 2 + 0.2, 1.54, P + 0.4]]
        self.door = [0.0, -R - P - 0.8]


@register
class Spire(CastlePiece):
    key, label = "spire", "Spire"

    def build(self):
        R, H, seg, ph = 1.8, 6.4, 8, math.pi / 8
        ap = math.cos(math.pi / seg)
        self.stone_parts()
        self.parts["walls"].cyl = (0, 0, R)
        del self.parts["battlements"]
        del self.meshes["battlements"]
        del self.parts["slits"]
        del self.meshes["slits"]
        self.part("roof", "Spire", "#4a5068", "slate", cyl=(0, 0, R))
        self.part("door", "Door", "#5e3a22", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("finial", "Finial", "#c8a040", "smooth")
        self.add("foundation", kit.cylinder(0, 0, R + 0.25, R + 0.08, -0.6, 0.8, seg, phase=ph))
        self.add("walls", kit.cylinder(0, 0, R, R, 0, H, seg, bottom=False, phase=ph))
        self.add("trim", kit.cylinder(0, 0, R + 0.12, R + 0.12, H - 0.3, H, seg, phase=ph))
        self.add("trim", kit.cylinder(0, 0, R + 0.08, R + 0.08, 3.0, 3.2, seg, phase=ph))
        self.add("roof", kit.cone(0, 0, R + 0.32, H, 8.8, seg, phase=ph))
        self.add("finial", kit.cylinder(0, 0, 0.05, 0.05, H + 8.5, H + 9.4, 6))
        self.add("finial", kit.cone(0, 0, 0.16, H + 9.15, 0.5, 6))
        self.add("finial", kit.cylinder(0, 0, 0.16, 0.0, H + 9.0, H + 9.15, 6))
        for k in range(seg):
            deg = -90 + 45 * k
            g, f, _ = kit.window(0.55, 1.3, 3.7, shutters=False, cross=False)
            if k % 2 == 0:
                M = T(R * ap * math.cos(math.radians(deg)), R * ap * math.sin(math.radians(deg)), 0) @ Rz(deg + 90)
                self.add("windows", g.moved(M))
                self.add("trim", f.moved(M))
        M = T(0, -R * ap, 0)
        P = portal_door(self, lambda m: m.moved(M), 0.25 + R * (1 - ap), 0.9, 2.0)
        self.footprint = [["circle", 0, 0, R + 0.1], ["box", 0, -R * ap - P / 2 + 0.2, 1.54, P + 0.4]]
        self.door = [0.0, -R * ap - P - 0.8]


@register
class Keep(CastlePiece):
    key, label = "keep", "Keep"

    def build(self):
        W, H = 10.0, 13.0
        self.stone_parts()
        self.part("roof", "Turret roofs", "#4a5068", "slate")
        self.part("door", "Door", "#5e3a22", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.add("foundation", box(-W / 2 - 0.25, W / 2 + 0.25, -W / 2 - 0.25, W / 2 + 0.25, -0.6, 1.0))
        self.add("walls", box(-W / 2, W / 2, -W / 2, W / 2, 0, H, skip=("bottom",)))
        string_course(self, W, W, 4.4)
        string_course(self, W, W, 8.8)
        string_course(self, W, W, H - 0.32)
        battlements_round(self, W + 0.14, W + 0.14, H)
        # a turret on each corner, corbelled out, roofed
        for sx in (-1, 1):
            for sy in (-1, 1):
                cx, cy = sx * W / 2, sy * W / 2
                self.add("trim", kit.cylinder(cx, cy, 0.15, 1.05, 9.6, 10.8, 12))
                self.add("walls", kit.cylinder(cx, cy, 1.05, 1.05, 10.8, H + 1.2, 12, bottom=False))
                self.add("roof", kit.cone(cx, cy, 1.35, H + 1.2, 2.6, 12))
                g, f, _ = kit.window(0.35, 0.6, 11.8, shutters=False, cross=False)
                deg = math.degrees(math.atan2(sy, sx))
                self.add("windows", on_circle(g, cx, cy, 1.05, deg))
                self.add("trim", on_circle(f, cx, cy, 1.05, deg))
        for side in ("front", "back", "right", "left"):
            for x in (-2.4, 2.4):
                g, f, _ = kit.window(0.7, 1.4, 5.6, shutters=False)
                self.add("windows", kit.on_wall(g, side, W, W, x))
                self.add("trim", kit.on_wall(f, side, W, W, x))
                g, f, _ = kit.window(0.7, 1.3, 10.0, shutters=False)
                self.add("windows", kit.on_wall(g, side, W, W, x))
                self.add("trim", kit.on_wall(f, side, W, W, x))
            if side != "front":
                fit_slit(self, side, W, W, 0.0, z0=1.8, h=1.3)
        fit_door(self, "front", W, W, 0.0, w=1.4, h=2.6, arched=True)
        for k in range(3):
            self.add("foundation", box(-1.5, 1.5, -W / 2 - 1.4 + k * 0.42, -W / 2, -0.3, 0.17 * (k + 1)))
            self.step(-1.5, 1.5, -W / 2 - 1.4 + k * 0.42, -W / 2, 0.17 * (k + 1))
        self.footprint = [["box", 0, 0, W, W]]
        self.door = [0.0, -W / 2 - 1.9]


# ------------------------------------------------------------------ the furniture (the buildings' insides)

class Furniture(Building):
    """A piece of furniture: drawn at the character's finer pixel, about life size, filed under Inside."""
    interior = False
    pixel = PIXEL / 2
    scale = 1.1
    jump = 0.08
    group = "furniture"


def legs(xs, ys, z1, size=0.07, z0=0.0):
    m = Mesh()
    for x in xs:
        for y in ys:
            m.add(cbox(x, y, (z0 + z1) / 2, size, size, z1 - z0))
    return m


@register
class Bed(Furniture):
    key, label = "bed", "Bed"

    def build(self):
        self.part("frame", "Frame", "#7a5030", "boards")
        self.part("blanket", "Blanket", "#a83a3a", "woven")
        self.part("sheet", "Sheet and pillow", "#e8e0d0", "smooth")
        W, L = 1.05, 2.05
        self.add("frame", legs((-W / 2 + 0.04, W / 2 - 0.04), (-L / 2 + 0.04,), 0.6))
        self.add("frame", legs((-W / 2 + 0.04, W / 2 - 0.04), (L / 2 - 0.04,), 1.05))
        self.add("frame", box(-W / 2, W / 2, -L / 2, L / 2, 0.22, 0.32))                 # the rails
        self.add("frame", box(-W / 2 + 0.04, W / 2 - 0.04, L / 2 - 0.07, L / 2 - 0.01, 0.32, 0.98))  # headboard
        self.add("frame", box(-W / 2 + 0.04, W / 2 - 0.04, -L / 2 + 0.01, -L / 2 + 0.07, 0.32, 0.56))  # foot
        self.add("sheet", box(-W / 2 + 0.05, W / 2 - 0.05, -L / 2 + 0.08, L / 2 - 0.08, 0.32, 0.5))
        self.add("sheet", box(-W / 2 + 0.12, W / 2 - 0.12, L / 2 - 0.48, L / 2 - 0.12, 0.5, 0.62))   # pillow
        self.add("blanket", box(-W / 2 + 0.02, W / 2 - 0.02, -L / 2 + 0.08, L / 2 - 0.62, 0.36, 0.55))
        self.add("blanket", box(-W / 2 + 0.02, W / 2 - 0.02, L / 2 - 0.68, L / 2 - 0.58, 0.36, 0.58))  # turned down
        self.footprint = [["box", 0, 0, W + 0.05, L + 0.05]]


@register
class Table(Furniture):
    key, label = "table", "Table"

    def build(self):
        self.part("top", "Top", "#8a5a34", "boards")
        self.part("legs", "Legs", "#6a4026", "timber")
        W, D, H = 1.6, 0.9, 0.76
        self.add("top", box(-W / 2, W / 2, -D / 2, D / 2, H - 0.06, H))
        self.add("legs", legs((-W / 2 + 0.1, W / 2 - 0.1), (-D / 2 + 0.1, D / 2 - 0.1), H - 0.06, 0.08))
        self.add("legs", box(-W / 2 + 0.12, W / 2 - 0.12, -0.03, 0.03, 0.14, 0.2))          # the stretcher
        self.footprint = [["box", 0, 0, W, D]]


@register
class Chair(Furniture):
    key, label = "chair", "Chair"

    def build(self):
        self.part("wood", "Wood", "#7a4c2c", "timber")
        self.part("seat", "Seat", "#9a6a3a", "boards")
        S, H = 0.46, 0.46
        self.add("wood", legs((-S / 2 + 0.035, S / 2 - 0.035), (-S / 2 + 0.035,), H - 0.04, 0.05))
        self.add("wood", legs((-S / 2 + 0.035, S / 2 - 0.035), (S / 2 - 0.035,), 1.0, 0.05))
        self.add("seat", box(-S / 2, S / 2, -S / 2, S / 2, H - 0.05, H))
        for z in (0.62, 0.78, 0.94):
            self.add("wood", box(-S / 2 + 0.03, S / 2 - 0.03, S / 2 - 0.05, S / 2 - 0.02, z - 0.04, z + 0.02))
        self.footprint = [["box", 0, 0, S, S]]


@register
class Bench(Furniture):
    key, label = "bench", "Bench"

    def build(self):
        self.part("wood", "Wood", "#8a5a34", "boards")
        W, D, H = 1.5, 0.36, 0.46
        self.add("wood", box(-W / 2, W / 2, -D / 2, D / 2, H - 0.06, H))
        for x in (-W / 2 + 0.16, W / 2 - 0.16):
            self.add("wood", box(x - 0.04, x + 0.04, -D / 2 + 0.03, D / 2 - 0.03, 0, H - 0.06))
        self.add("wood", box(-W / 2 + 0.2, W / 2 - 0.2, -0.03, 0.03, 0.12, 0.18))
        self.footprint = [["box", 0, 0, W, D]]


@register
class Stool(Furniture):
    key, label = "stool", "Stool"

    def build(self):
        self.part("wood", "Wood", "#8a5a34", "boards")
        self.add("wood", kit.cylinder(0, 0, 0.19, 0.19, 0.46, 0.52, seg=12))
        for k in range(3):
            a = math.radians(90 + 120 * k)
            x, y = 0.12 * math.cos(a), 0.12 * math.sin(a)
            self.add("wood", cbox(x, y, 0.23, 0.05, 0.05, 0.46))
        self.footprint = [["circle", 0, 0, 0.2]]


@register
class Bookshelf(Furniture):
    key, label = "bookshelf", "Bookshelf"

    def build(self):
        self.part("wood", "Wood", "#6a4026", "boards")
        self.part("books", "Books", "#8a3a3a", "smooth")
        self.part("books2", "More books", "#3a5a7a", "smooth")
        W, D, H, t = 1.0, 0.36, 2.0, 0.04
        self.add("wood", box(-W / 2, -W / 2 + t, -D / 2, D / 2, 0, H))
        self.add("wood", box(W / 2 - t, W / 2, -D / 2, D / 2, 0, H))
        self.add("wood", box(-W / 2, W / 2, D / 2 - t, D / 2, 0, H))                       # the back
        shelves = [0.06, 0.5, 0.95, 1.4, H - t]
        for z in shelves:
            self.add("wood", box(-W / 2 + t, W / 2 - t, -D / 2, D / 2 - t, z - t, z))
        rnd = np.random.RandomState(7)
        for i, z in enumerate(shelves[:-1]):
            x = -W / 2 + t + 0.02
            while x < W / 2 - t - 0.06:
                w = rnd.uniform(0.04, 0.08)
                h = rnd.uniform(0.26, 0.38)
                if rnd.rand() < 0.12:           # a gap
                    x += w * 1.5
                    continue
                part = "books" if rnd.rand() < 0.55 else "books2"
                self.add(part, box(x, min(x + w, W / 2 - t - 0.01), -D / 2 + 0.05, D / 2 - t - 0.02, z, z + h))
                x += w + 0.004
        self.footprint = [["box", 0, 0, W, D]]


@register
class Cupboard(Furniture):
    key, label = "cupboard", "Cupboard"

    def build(self):
        self.part("wood", "Wood", "#7a4c2c", "boards")
        self.part("fronts", "Doors and drawers", "#8a5a34", "timber")
        self.part("knobs", "Knobs", "#c8a050", "metal")
        W, D, H = 1.2, 0.5, 1.0
        self.add("wood", box(-W / 2, W / 2, -D / 2 + 0.02, D / 2, 0.08, H))
        self.add("wood", box(-W / 2 - 0.03, W / 2 + 0.03, -D / 2 - 0.01, D / 2 + 0.02, H, H + 0.04))  # the top
        self.add("wood", legs((-W / 2 + 0.05, W / 2 - 0.05), (-D / 2 + 0.07, D / 2 - 0.05), 0.08, 0.06))
        # two drawers over two doors
        for x0, x1 in ((-W / 2 + 0.04, -0.01), (0.01, W / 2 - 0.04)):
            self.add("fronts", box(x0, x1, -D / 2, -D / 2 + 0.02, H - 0.22, H - 0.04))
            self.add("fronts", box(x0, x1, -D / 2, -D / 2 + 0.02, 0.12, H - 0.26))
            xm = (x0 + x1) / 2
            self.add("knobs", cbox(xm, -D / 2 - 0.015, H - 0.13, 0.04, 0.03, 0.04))
            self.add("knobs", cbox(x1 - 0.06 if x0 < 0 else x0 + 0.06, -D / 2 - 0.015, 0.5, 0.03, 0.03, 0.06))
        self.footprint = [["box", 0, 0, W, D]]


@register
class Wardrobe(Furniture):
    key, label = "wardrobe", "Wardrobe"

    def build(self):
        self.part("wood", "Wood", "#6a4026", "boards")
        self.part("fronts", "Doors", "#7a4c2c", "timber")
        self.part("knobs", "Knobs", "#c8a050", "metal")
        W, D, H = 1.1, 0.6, 2.0
        self.add("wood", box(-W / 2, W / 2, -D / 2 + 0.02, D / 2, 0.08, H))
        self.add("wood", box(-W / 2 - 0.04, W / 2 + 0.04, -D / 2 - 0.02, D / 2 + 0.03, H, H + 0.08))
        self.add("wood", box(-W / 2, W / 2, -D / 2 - 0.01, D / 2, 0.0, 0.1))
        for x0, x1 in ((-W / 2 + 0.04, -0.01), (0.01, W / 2 - 0.04)):
            self.add("fronts", box(x0, x1, -D / 2, -D / 2 + 0.02, 0.14, H - 0.06))
            self.add("fronts", box(x0 + 0.06, x1 - 0.06, -D / 2 - 0.01, -D / 2, 0.24, 0.9))   # the panels
            self.add("fronts", box(x0 + 0.06, x1 - 0.06, -D / 2 - 0.01, -D / 2, 1.04, H - 0.18))
            self.add("knobs", cbox(-0.05 if x0 < 0 else 0.05, -D / 2 - 0.02, 1.0, 0.03, 0.03, 0.08))
        self.footprint = [["box", 0, 0, W, D]]


@register
class Barrel(Furniture):
    key, label = "barrel", "Barrel"
    mesh_only = True                # (a 3D model: she still opens, fills and breaks it)

    def build(self):
        self.part("staves", "Staves", "#8a5a30", "boards", cyl=(0, 0, 0.32))
        self.part("hoops", "Hoops", "#5a5a60", "metal", cyl=(0, 0, 0.34))
        r0, r1, H = 0.27, 0.32, 0.86
        self.add("staves", kit.cylinder(0, 0, r0, r1, 0, H / 2, seg=14, top=False))
        self.add("staves", kit.cylinder(0, 0, r1, r0, H / 2, H, seg=14, bottom=False))
        for z, r in ((0.1, 0.285), (0.3, 0.315), (H - 0.3, 0.315), (H - 0.1, 0.285)):
            self.add("hoops", kit.cylinder(0, 0, r + 0.012, r + 0.012, z - 0.025, z + 0.025, seg=14))
        self.footprint = [["circle", 0, 0, 0.32]]


@register
class Crate(Furniture):
    key, label = "crate", "Crate"
    mesh_only = True                # (a 3D model: she still opens, fills and breaks it)

    def build(self):
        self.part("wood", "Wood", "#a07040", "boards")
        self.part("frame", "Frame", "#7a5030", "timber")
        S = 0.64
        self.add("wood", box(-S / 2 + 0.02, S / 2 - 0.02, -S / 2 + 0.02, S / 2 - 0.02, 0, S - 0.02))
        e = 0.06
        for (x0, x1, y0, y1) in ((-S / 2, -S / 2 + e, -S / 2, S / 2), (S / 2 - e, S / 2, -S / 2, S / 2)):
            for z0, z1 in ((0, e), (S - e, S)):
                self.add("frame", box(x0, x1, y0, y1, z0, z1))
        for (y0, y1) in ((-S / 2, -S / 2 + e), (S / 2 - e, S / 2)):
            for z0, z1 in ((0, e), (S - e, S)):
                self.add("frame", box(-S / 2 + e, S / 2 - e, y0, y1, z0, z1))
        for x in (-S / 2 + e / 2, S / 2 - e / 2):
            for y in (-S / 2 + e / 2, S / 2 - e / 2):
                self.add("frame", cbox(x, y, S / 2, e, e, S - 2 * e))
        self.footprint = [["box", 0, 0, S, S]]


@register
class Fireplace(Furniture):
    key, label = "fireplace", "Fireplace"

    def build(self):
        self.part("stone", "Stone", "#8a8276", "fieldstone")
        self.part("mantel", "Mantel", "#6a4026", "timber")
        self.part("logs", "Logs", "#5a3a22", "logs")
        self.part("fire", "Fire", "#f0a030", "smooth", glow="always")
        W, D, H = 1.7, 0.7, 1.15
        ow, oh = 0.9, 0.75
        # the hearth's sides and its lintel, round the opening; its back; the chimney breast over it
        self.add("stone", box(-W / 2, -ow / 2, -D / 2, D / 2, 0, H))
        self.add("stone", box(ow / 2, W / 2, -D / 2, D / 2, 0, H))
        self.add("stone", box(-ow / 2, ow / 2, -D / 2, D / 2, oh, H))
        self.add("stone", box(-ow / 2, ow / 2, D / 2 - 0.15, D / 2, 0, oh))
        self.add("stone", box(-W / 2 - 0.05, W / 2 + 0.05, -D / 2 - 0.2, D / 2, 0, 0.08))      # the hearthstone
        self.add("stone", box(-W / 2 + 0.2, W / 2 - 0.2, -D / 2 + 0.15, D / 2, H + 0.08, 2.7))
        self.add("mantel", box(-W / 2 - 0.08, W / 2 + 0.08, -D / 2 - 0.1, D / 2, H, H + 0.08))
        for a in (-20, 20):
            self.add("logs", kit.cylinder(0, 0, 0.06, 0.06, -0.3, 0.3, seg=8).moved(
                T(0, 0.02, 0.14) @ Rz(a) @ Ry(90)))
        for x, h, r in ((-0.14, 0.42, 0.1), (0.0, 0.55, 0.13), (0.15, 0.38, 0.09)):
            self.add("fire", kit.cone(x, 0.0, r, 0.16, h, seg=8))
        self.footprint = [["box", 0, 0, W, D]]


@register
class Counter(Furniture):
    key, label = "counter", "Counter"

    def build(self):
        self.part("body", "Body", "#7a4c2c", "boards")
        self.part("top", "Top", "#a07040", "timber")
        W, D, H = 2.0, 0.6, 1.0
        self.add("body", box(-W / 2, W / 2, -D / 2, D / 2, 0, H - 0.05))
        self.add("top", box(-W / 2 - 0.04, W / 2 + 0.04, -D / 2 - 0.05, D / 2 + 0.02, H - 0.05, H))
        for x in (-W / 3, 0, W / 3):
            self.add("top", box(x - 0.02, x + 0.02, -D / 2 - 0.01, -D / 2, 0.05, H - 0.08))
        self.footprint = [["box", 0, 0, W, D]]


# ------------------------------------------------------------------ the town: stalls, houses, steampunk works

def sloped_slab(b, part, x0, x1, y_front, z_front, y_back, z_back, thick=0.06):
    """A flat slab sloping from (y_front, z_front) to (y_back, z_back), x0..x1 along it: an awning, a canopy."""
    b.add(part, kit.extrude([(y_front, z_front - thick), (y_back, z_back - thick), (y_back, z_back),
                             (y_front, z_front)], (0, 1, 0), (0, 0, 1), (0, 0, 0), x0, x1))


def striped_awning(b, x0, x1, y_front, z_front, y_back, z_back, n=8, parts=("awning", "awning2"), valance=0.16):
    """An awning of n stripes along x, each stripe's part by turns, a scalloped edge hanging off its front."""
    w = (x1 - x0) / n
    for i in range(n):
        part = parts[i % 2]
        a, c = x0 + i * w, x0 + (i + 1) * w
        sloped_slab(b, part, a, c, y_front, z_front, y_back, z_back)
        b.add(part, box(a, c, y_front - 0.02, y_front + 0.01, z_front - valance - 0.04, z_front - 0.04))
        b.add(part, kit.pyramid(a, c, y_front - 0.02, y_front + 0.01, z_front - valance - 0.04, -0.1))


def stall(b, W, D, striped):
    """A market stall: a counter across its front, a post at each corner, a canopy over, goods set out."""
    b.part("counter", "Counter", "#7a4c2c", "boards")
    b.part("top", "Counter top", "#a07040", "timber")
    b.part("posts", "Posts", "#5a3a22", "timber")
    if striped:
        b.part("awning", "Awning", "#b03a2e", "woven")
        b.part("awning2", "Awning stripes", "#e8dcc0", "woven")
        b.part("sign", "Sign", "#8a5a34", "boards")
        b.part("lettering", "Sign's picture", "#e0b040", "smooth")
    else:
        b.part("awning", "Canopy", "#d8c8a0", "woven")
    b.part("goods", "Goods", "#c8a048", "woven")
    b.part("goods2", "More goods", "#a83a3a", "smooth")
    b.part("crates", "Crates", "#a07040", "boards")
    H, fy = 0.95, -D / 2
    b.add("counter", box(-W / 2 + 0.05, W / 2 - 0.05, fy, fy + 0.5, 0, H - 0.05))
    b.add("top", box(-W / 2, W / 2, fy - 0.08, fy + 0.55, H - 0.05, H))
    # a side board each end, the back open (the stall-holder's side), a shelf behind
    for x in (-W / 2 + 0.05, W / 2 - 0.1):
        b.add("counter", box(x, x + 0.05, fy + 0.5, D / 2 - 0.05, 0, 0.6))
    b.add("counter", box(-W / 2 + 0.1, W / 2 - 0.1, D / 2 - 0.45, D / 2 - 0.05, 0.55, 0.6))
    for x in (-W / 2 + 0.12, W / 2 - 0.12):
        b.add("counter", box(x - 0.04, x + 0.04, D / 2 - 0.45, D / 2 - 0.05, 0, 0.55))
    zf, zb = 2.45, 2.15
    for x in (-W / 2 + 0.04, W / 2 - 0.04):
        b.add("posts", cbox(x, fy + 0.04, zf / 2, 0.09, 0.09, zf))
        b.add("posts", cbox(x, D / 2 - 0.04, zb / 2, 0.09, 0.09, zb))
        b.add("posts", box(x - 0.04, x + 0.04, fy, D / 2, zb - 0.12, zb - 0.04))           # the side rails
    b.add("posts", box(-W / 2, W / 2, fy, fy + 0.08, zf - 0.12, zf - 0.04))
    b.add("posts", box(-W / 2, W / 2, D / 2 - 0.08, D / 2, zb - 0.12, zb - 0.04))
    if striped:
        striped_awning(b, -W / 2 - 0.15, W / 2 + 0.15, fy - 0.45, zf - 0.1, D / 2 + 0.2, zb + 0.05, n=8)
        # the sign: a board hung off the front left post on a bracket
        b.add("posts", box(-W / 2 - 0.5, -W / 2 + 0.04, fy - 0.02, fy + 0.04, 1.95, 2.01))
        b.add("sign", box(-W / 2 - 0.46, -W / 2 - 0.02, fy - 0.03, fy + 0.03, 1.5, 1.9))
        b.add("lettering", cbox(-W / 2 - 0.24, fy - 0.04, 1.7, 0.2, 0.01, 0.2))
    else:
        sloped_slab(b, "awning", -W / 2 - 0.15, W / 2 + 0.15, fy - 0.4, zf - 0.08, D / 2 + 0.2, zb + 0.06)
        # its edge, hanging off the front
        b.add("awning", box(-W / 2 - 0.15, W / 2 + 0.15, fy - 0.42, fy - 0.39, zf - 0.32, zf - 0.08))
    # goods: sacks and baskets on the counter, a crate or two on the shelf and the ground behind
    for x, r, h in ((-W / 2 + 0.35, 0.14, 0.28), (-W / 2 + 0.68, 0.12, 0.22)):
        b.add("goods", kit.cylinder(x, fy + 0.25, r, r * 0.8, H, H + h, seg=10))
    for k, x in enumerate((0.05, 0.3, 0.55)):
        b.add("goods2", kit.cylinder(x, fy + 0.22, 0.09, 0.09, H, H + 0.09, seg=8))
        b.add("goods2", kit.cone(x, fy + 0.22, 0.09, H + 0.09, 0.06, seg=8))
    b.add("crates", box(W / 2 - 0.62, W / 2 - 0.2, fy + 0.08, fy + 0.45, H, H + 0.3))
    b.add("crates", box(-0.4, 0.05, D / 2 - 0.42, D / 2 - 0.08, 0.6, 0.95))
    b.add("crates", box(0.25, 0.75, D / 2 - 0.5, D / 2 - 0.05, 0.0, 0.45))
    b.footprint = [["box", 0, 0, W, D]]


@register
class MarketStall(Building):
    key, label = "market_stall", "Market stall"
    interior = False
    group = "town"
    mesh_only = True

    def build(self):
        stall(self, 2.6, 1.5, striped=False)


@register
class MarketStallAwning(Building):
    key, label = "market_stall_awning", "Market stall (striped awning)"
    interior = False
    group = "town"
    mesh_only = True

    def build(self):
        stall(self, 2.8, 1.6, striped=True)


def timber_frame(b, W, D, z0, z1, floors, part="beams", side_list=("front", "back", "right", "left"), top_of=None):
    """Sills, floor beams, posts and braces on each of `side_list`'s faces of a W x D block, z0 to z1."""
    for side in side_list:
        L = W if side in ("front", "back") else D
        top = z1 if top_of is None else top_of(side)
        fr = Mesh()
        for z in [z0] + list(floors) + [top]:
            fr.add(kit.beam((-L / 2, z), (L / 2, z)))
        n = 4 if L > 5 else 3
        xs = [-L / 2 + 0.08 + i * (L - 0.16) / (n - 1) for i in range(n)]
        for x in xs:
            fr.add(kit.beam((x, z0), (x, top)))
        levels = [z0] + list(floors) + [top]
        for za, zb in zip(levels, levels[1:]):
            fr.add(kit.beam((xs[0], za), (xs[1], zb), size=0.12))
            fr.add(kit.beam((xs[-1], za), (xs[-2], zb), size=0.12))
        b.add(part, kit.on_wall(fr, side, W, D))


@register
class RowHouse(Building):
    key, label = "row_house", "Narrow town house"
    group = "town"
    mesh_only = True

    def build(self):
        W, D, E = 5.0, 6.0, 7.6
        self.part("walls", "Front and back walls", "#e8dcc0", "plaster")
        self.part("side_walls", "Side walls", "#e8dcc0", "plaster")
        self.part("stone", "Ground floor", "#9a948a", "stone_blocks")
        self.part("beams", "Beams", "#3e2a1c", "timber")
        self.part("roof", "Roof", "#4e5874", "slate")
        self.part("trim", "Trim", "#3e2a1c", "timber")
        self.part("door", "Door", "#5a2e22", "boards")
        self.part("shutters", "Shutters", "#7a2a2a", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("foundation", "Foundation", "#7e7a74", "stone_blocks")
        self.part("chimney", "Chimney", "#8a4434", "brick")
        zr = house_block(self, W, D, E, 56, over=0.35, gable_over=0.3, roof_thick=0.16)
        # the ground floor in stone, a little proud of the plaster over it; a jetty's beam above
        self.add("stone", box(-W / 2 - 0.06, W / 2 + 0.06, -D / 2 - 0.06, D / 2 + 0.06, 0.3, 2.7, skip=("bottom",)))
        self.add("beams", box(-W / 2 - 0.12, W / 2 + 0.12, -D / 2 - 0.12, D / 2 + 0.12, 2.7, 2.88))
        timber_frame(self, W, D, 2.88, E - 0.12, [5.2],
                     top_of=lambda s: E - 0.12 if s in ("right", "left")
                     else min(E - 0.12, self.roof_under(D / 2 + 0.05) - 0.08))
        # the ground floor's door and windows on the stone's face, 6 cm proud of the plaster over it
        fit_door(self, "front", W + 0.12, D + 0.12, -1.2, h=2.1)
        fit_window(self, "front", W + 0.12, D + 0.12, 1.2, sill=0.9)
        for x in (-1.3, 1.3):
            fit_window(self, "front", W, D, x, sill=3.5, w=0.7)
            fit_window(self, "front", W, D, x, sill=5.8, w=0.7, h=0.9)
            fit_window(self, "back", W, D, x, sill=3.5, w=0.7)
        fit_window(self, "back", W + 0.12, D + 0.12, 0, sill=0.9)
        # a little dormer-like window in each gable
        for side in ("right", "left"):
            fit_window(self, side, W, D, 0.0, sill=8.2, w=0.6, h=0.8, shutters=False)
        chimney(self, W / 2 - 0.6, 1.2, 6.0, zr + 0.9, s=0.6)
        self.footprint = [["box", 0, 0, W + 0.12, D + 0.12]]
        self.door = [-1.2, -D / 2 - 0.8]


@register
class ShopHouse(Building):
    key, label = "shop_house", "Shop house"
    group = "town"
    mesh_only = True

    def build(self):
        W, D, E = 7.0, 6.0, 5.6
        self.part("walls", "Front and back walls", "#d8c8a8", "plaster")
        self.part("side_walls", "Side walls", "#d8c8a8", "plaster")
        self.part("beams", "Beams", "#4a3020", "timber")
        self.part("roof", "Roof", "#a84a30", "clay_tiles")
        self.part("trim", "Trim", "#2e4a3a", "timber")
        self.part("door", "Door", "#2e4a3a", "boards")
        self.part("shutters", "Shutters", "#2e4a3a", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("awning", "Awning", "#2e6a4a", "woven")
        self.part("awning2", "Awning stripes", "#e8dcc0", "woven")
        self.part("sign", "Sign", "#6a4026", "boards")
        self.part("lettering", "Sign's picture", "#e0b040", "smooth")
        self.part("foundation", "Foundation", "#8e8a82", "stone_blocks")
        self.part("chimney", "Chimney", "#9a4a36", "brick")
        zr = house_block(self, W, D, E, 45, over=0.45, gable_over=0.4, roof_thick=0.16)
        timber_frame(self, W, D, 0.45, E - 0.12, [2.9], side_list=("right", "left", "back"))
        # the shop front: a wide window of small panes either side of the door, under a striped awning
        for x in (-2.0, 2.0):
            glass, frame, _ = kit.window(2.0, 1.5, 0.75, shutters=False, cross=True)
            self.add("windows", kit.on_wall(glass, "front", W, D, x))
            self.add("trim", kit.on_wall(frame, "front", W, D, x))
            for k in (-0.5, 0.5):                                                   # more glazing bars
                self.add("trim", kit.on_wall(box(k - 0.02, k + 0.02, -0.045, 0, 0.75, 2.25), "front", W, D, x))
        fit_door(self, "front", W, D, 0.0, h=2.15)
        self.add("trim", box(-W / 2, W / 2, -D / 2 - 0.1, -D / 2, 2.55, 2.75))             # the fascia
        self.add("sign", box(-1.3, 1.3, -D / 2 - 0.16, -D / 2 - 0.1, 2.8, 3.25))
        self.add("lettering", box(-1.1, 1.1, -D / 2 - 0.18, -D / 2 - 0.16, 2.9, 3.15))
        striped_awning(self, -W / 2 + 0.2, W / 2 - 0.2, -D / 2 - 1.3, 2.5, -D / 2 - 0.05, 2.75, n=10)
        for x in (-2.0, 0.0, 2.0):
            fit_window(self, "front", W, D, x, sill=3.6, w=0.75)
            fit_window(self, "back", W, D, x, sill=3.6, w=0.75)
        fit_window(self, "back", W, D, -1.8)
        for side in ("right", "left"):
            fit_window(self, side, W, D, 0.0, sill=3.6)
        chimney(self, -W / 2 + 0.8, 1.0, 4.0, zr + 0.9, s=0.7)
        self.footprint = [["box", 0, 0, W, D]]
        self.door = [0.0, -D / 2 - 0.9]


def gear(r, teeth, z0, z1, hub=0.2, tooth=0.14):
    """A cog in the x-y plane, z0 to z1 thick: a rim of teeth round a disc, a hub through it."""
    m = Mesh()
    m.add(kit.cylinder(0, 0, r, r, z0, z1, seg=max(12, teeth)))
    for i in range(teeth):
        a = 360.0 * i / teeth
        m.add(box(r - 0.02, r + tooth, -tooth * 0.55, tooth * 0.55, z0, z1).moved(Rz(a)))
    m.add(kit.cylinder(0, 0, hub, hub, z0 - 0.04, z1 + 0.04, seg=8))
    return m


def pipe(b, part, pts, r=0.07, seg=8):
    """A pipe through the points `pts` (each (x, y, z)), with a collar at each bend."""
    for a, c in zip(pts, pts[1:]):
        a, c = np.asarray(a, float), np.asarray(c, float)
        d = c - a
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            continue
        m = kit.cylinder(0, 0, r, r, 0, L, seg=seg, top=False, bottom=False)
        z = d / L
        # turn +z onto d
        ref = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
        x = np.cross(ref, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, a
        b.add(part, m.moved(M))
    for p in pts:
        b.add(part, kit.cylinder(p[0], p[1], r * 1.35, r * 1.35, p[2] - r * 1.35, p[2] + r * 1.35, seg=seg))


@register
class Workshop(Building):
    key, label = "workshop", "Steam workshop"
    group = "town"
    mesh_only = True
    anim_frames, anim_degrees, anim_speed = 8, 45.0, 18.0

    def build(self):
        W, D, E = 8.0, 6.0, 4.4
        self.part("walls", "Front and back walls", "#9a4a36", "brick")
        self.part("side_walls", "Side walls", "#9a4a36", "brick")
        self.part("roof", "Roof", "#3e4458", "slate")
        self.part("trim", "Trim", "#3a3a40", "metal")
        self.part("door", "Doors", "#4a3a2a", "boards")
        self.part("windows", "Windows", "#c8b070", "panes", glow=True)
        self.part("pipes", "Pipes", "#b87333", "metal")
        self.part("gears", "Gears", "#8a7a52", "metal")
        self.part("stack", "Smokestack", "#5a3a30", "brick")
        self.part("foundation", "Foundation", "#6e6a64", "stone_blocks")
        zr = house_block(self, W, D, E, 28, over=0.35, gable_over=0.3, roof_thick=0.16)
        string_course(self, W, D, E - 0.35, h=0.18, out=0.06)
        # wide double doors, round-headed windows of many panes, iron lintels
        for x in (-0.55, 0.55):
            d, fr = kit.door(1.1, 2.6)
            self.add("door", kit.on_wall(d, "front", W, D, x))
        self.add("trim", kit.on_wall(box(-1.25, 1.25, -0.1, 0, 2.6, 2.8), "front", W, D))
        self.add("trim", kit.on_wall(box(-1.25, -1.1, -0.1, 0, 0, 2.6), "front", W, D))
        self.add("trim", kit.on_wall(box(1.1, 1.25, -0.1, 0, 0, 2.6), "front", W, D))
        for x in (-2.9, 2.9):
            fit_window(self, "front", W, D, x, sill=1.0, w=1.1, h=1.6, shutters=False)
        for x in (-2.4, 0.0, 2.4):
            fit_window(self, "back", W, D, x, sill=1.0, w=1.1, h=1.6, shutters=False)
        fit_window(self, "left", W, D, 0.0, sill=1.0, w=1.2, h=1.6, shutters=False)
        # the great gear in the left gable, turning; a smaller one meshing with it, still
        hub = np.array([-W / 2 - 0.12, 0.0, E + 0.3])
        g = gear(0.7, 12, -0.06, 0.06, hub=0.16)
        self.add_anim("gears", g, T(*hub) @ Ry(90))
        self.anim_pivot = (hub, "x")
        self.add("gears", gear(0.38, 8, -0.05, 0.05, hub=0.1), T(-W / 2 - 0.12, 1.06, E - 0.2) @ Ry(90))
        # pipes from the wall to the smokestack on the right, a stack of brick banded in iron
        sx, sy = W / 2 + 0.8, 1.2
        self.add("stack", kit.cylinder(sx, sy, 0.55, 0.45, 0, 9.5, seg=12))
        for z in (2.5, 5.0, 7.5, 9.3):
            self.add("trim", kit.cylinder(sx, sy, 0.5 + 0.06 * (1 - z / 9.5), 0.5 + 0.06 * (1 - z / 9.5),
                                          z, z + 0.18, seg=12))
        self.add("stack", kit.cylinder(sx, sy, 0.6, 0.6, 9.5, 9.9, seg=12))
        pipe(self, "pipes", [(W / 2, -1.6, 2.2), (W / 2 + 0.35, -1.6, 2.2), (W / 2 + 0.35, -1.6, 3.6),
                             (W / 2 + 0.35, 0.65, 3.6)], r=0.09)
        pipe(self, "pipes", [(W / 2, -0.6, 1.2), (W / 2 + 0.3, -0.6, 1.2), (W / 2 + 0.3, 0.7, 1.2)], r=0.07)
        pipe(self, "pipes", [(-W / 2 + 0.6, -D / 2, 3.6), (-W / 2 + 0.6, -D / 2 - 0.3, 3.6),
                             (-W / 2 + 0.6, -D / 2 - 0.3, 0.4)], r=0.08)
        self.footprint = [["box", 0, 0, W, D], ["circle", sx, sy, 0.6]]
        self.door = [0.0, -D / 2 - 0.9]


@register
class ClockTower(Building):
    key, label = "clocktower", "Clock tower"
    group = "town"
    mesh_only = True

    def build(self):
        S, H = 3.4, 13.0
        self.part("walls", "Walls", "#a8a090", "stone_blocks")
        self.part("trim", "Trim", "#7a746a", "stone_blocks")
        self.part("roof", "Roof", "#3e4a5e", "slate")
        self.part("door", "Door", "#5a3a22", "boards")
        self.part("windows", "Windows", "#8aa8c0", "panes", glow=True)
        self.part("clock", "Clock faces", "#efe6cc", "smooth", glow=True)
        self.part("hands", "Hands and numerals", "#2a2a30", "metal")
        self.part("brass", "Brass", "#c8a050", "metal")
        self.part("foundation", "Foundation", "#7e7a74", "fieldstone")
        self.add("foundation", box(-S / 2 - 0.2, S / 2 + 0.2, -S / 2 - 0.2, S / 2 + 0.2, -0.6, 0.6))
        self.add("walls", box(-S / 2, S / 2, -S / 2, S / 2, 0.6, H, skip=("bottom",)))
        for z in (4.4, 8.6):
            string_course(self, S, S, z, h=0.24, out=0.08)
        self.add("trim", box(-S / 2 - 0.25, S / 2 + 0.25, -S / 2 - 0.25, S / 2 + 0.25, H, H + 0.35))
        # the clock stage: a little wider, the four faces on it
        self.add("walls", box(-S / 2 - 0.15, S / 2 + 0.15, -S / 2 - 0.15, S / 2 + 0.15, H + 0.35, H + 2.6))
        self.add("trim", box(-S / 2 - 0.3, S / 2 + 0.3, -S / 2 - 0.3, S / 2 + 0.3, H + 2.6, H + 2.85))
        zc = H + 1.48
        for side in ("front", "back", "right", "left"):
            face = Mesh()
            face.add(kit.cylinder(0, 0, 0.95, 0.95, 0, 0.06, seg=20).moved(T(0, 0, zc) @ Rx(90)))
            ring_m = Mesh()
            ring_m.add(kit.cylinder(0, 0, 1.08, 1.08, 0, 0.04, seg=20).moved(T(0, 0.02, zc) @ Rx(90)))
            hands = Mesh()
            hands.add(box(-0.04, 0.04, -0.1, -0.06, zc - 0.05, zc + 0.75))                     # twelve o'clock
            hands.add(box(-0.04, 0.55, -0.1, -0.06, zc - 0.04, zc + 0.04).moved(
                T(0, 0, zc) @ Ry(-30) @ T(0, 0, -zc)))                                         # about four
            for k in range(12):
                hands.add(box(-0.03, 0.03, -0.09, -0.06, zc + 0.78, zc + 0.9).moved(T(0, 0, zc) @ Ry(30 * k)
                                                                                     @ T(0, 0, -zc)))
            self.add("brass", kit.on_wall(ring_m, side, S + 0.3, S + 0.3))
            self.add("clock", kit.on_wall(face, side, S + 0.3, S + 0.3))
            self.add("hands", kit.on_wall(hands, side, S + 0.3, S + 0.3))
        # the roof: a steep pyramid, a brass finial
        self.add("roof", kit.pyramid(-S / 2 - 0.35, S / 2 + 0.35, -S / 2 - 0.35, S / 2 + 0.35, H + 2.85, 3.6))
        self.add("brass", kit.cylinder(0, 0, 0.06, 0.06, H + 6.3, H + 7.2, seg=6))
        self.add("brass", kit.cylinder(0, 0, 0.16, 0.16, H + 6.6, H + 6.8, seg=8))
        fit_door(self, "front", S, S, 0.0, h=2.2, arched=True)
        for z in (5.2, 9.4):
            for side in ("front", "back", "right", "left"):
                g, fr, _ = kit.window(0.5, 1.2, z, shutters=False, cross=False)
                self.add("windows", kit.on_wall(g, side, S, S))
                self.add("trim", kit.on_wall(fr, side, S, S))
        self.footprint = [["box", 0, 0, S + 0.4, S + 0.4]]
        self.door = [0.0, -S / 2 - 0.9]


@register
class Foundry(Building):
    key, label = "foundry", "Foundry"
    group = "town"
    mesh_only = True

    def build(self):
        W, D, E = 10.0, 7.0, 5.2
        self.part("walls", "Front and back walls", "#7a3a2e", "brick")
        self.part("side_walls", "Side walls", "#7a3a2e", "brick")
        self.part("roof", "Roof", "#4a4a52", "metal")
        self.part("trim", "Trim", "#3a3a40", "metal")
        self.part("door", "Doors", "#3e2e22", "boards")
        self.part("windows", "Furnace glow", "#f09038", "panes", glow="always")
        self.part("stacks", "Chimneys", "#5a3a30", "brick")
        self.part("pipes", "Pipes", "#b87333", "metal")
        self.part("foundation", "Foundation", "#6e6a64", "stone_blocks")
        zr = house_block(self, W, D, E, 26, over=0.4, gable_over=0.35, roof_thick=0.14)
        string_course(self, W, D, 3.0, h=0.2, out=0.06)
        # a great arched doorway, tall arched windows glowing with the furnaces inside
        d, fr = kit.door(2.4, 3.0, arched=True)
        self.add("door", kit.on_wall(d, "front", W, D, 0.0))
        self.add("trim", kit.on_wall(fr, "front", W, D, 0.0))
        for x in (-3.4, -1.9, 1.9, 3.4):
            g, f, _ = kit.window(0.8, 2.2, 1.2, shutters=False, cross=True)
            self.add("windows", kit.on_wall(g, "front", W, D, x))
            self.add("trim", kit.on_wall(f, "front", W, D, x))
        for x in (-3.0, -1.0, 1.0, 3.0):
            g, f, _ = kit.window(0.8, 2.2, 1.2, shutters=False, cross=True)
            self.add("windows", kit.on_wall(g, "back", W, D, x))
            self.add("trim", kit.on_wall(f, "back", W, D, x))
        # a roof lantern along the ridge, its sides glowing
        self.add("trim", box(-3.0, 3.0, -0.6, 0.6, zr - 0.2, zr + 0.6))
        self.add("windows", box(-2.9, 2.9, -0.62, 0.62, zr + 0.05, zr + 0.45))
        self.add("roof", kit.gable_roof(6.4, 1.4, zr + 0.6, 30, over=0.15, gable_over=0.1, thick=0.1)[0])
        # two tall chimneys at the back, banded in iron
        for x in (-3.2, 3.2):
            self.add("stacks", box(x - 0.6, x + 0.6, D / 2 - 0.2, D / 2 + 1.0, 0, 11.5))
            self.add("stacks", box(x - 0.72, x + 0.72, D / 2 - 0.32, D / 2 + 1.12, 11.5, 11.8))
            for z in (4.0, 8.0):
                self.add("trim", box(x - 0.66, x + 0.66, D / 2 - 0.26, D / 2 + 1.06, z, z + 0.16))
        pipe(self, "pipes", [(W / 2, -2.0, 3.6), (W / 2 + 0.4, -2.0, 3.6), (W / 2 + 0.4, -2.0, 0.3)], r=0.12)
        pipe(self, "pipes", [(W / 2, 1.5, 4.2), (W / 2 + 0.4, 1.5, 4.2), (W / 2 + 0.4, 2.8, 4.2),
                             (W / 2 + 0.4, 2.8, 0.3)], r=0.1)
        self.footprint = [["box", 0, 0, W, D], ["box", -3.2, D / 2 + 0.4, 1.2, 1.2],
                          ["box", 3.2, D / 2 + 0.4, 1.2, 1.2]]
        self.door = [0.0, -D / 2 - 1.0]


# ------------------------------------------------------------------ a shop's counter, decor, lab gear, pots

@register
class ShopCounter(Furniture):
    key, label = "shop_counter", "Shop counter"
    mesh_only = True

    def build(self):
        self.part("body", "Counter", "#6a4026", "boards")
        self.part("top", "Top", "#a07040", "timber")
        self.part("shelves", "Shelves", "#5a3a22", "boards")
        self.part("jars", "Jars and bottles", "#8ab8a8", "smooth")
        self.part("jars2", "More jars", "#c87a3a", "smooth")
        self.part("brass", "Scales", "#c8a050", "metal")
        W, D, H = 2.2, 0.6, 1.0
        y0 = -0.5
        self.add("body", box(-W / 2, W / 2, y0 - D / 2, y0 + D / 2, 0, H - 0.05))
        self.add("top", box(-W / 2 - 0.05, W / 2 + 0.05, y0 - D / 2 - 0.05, y0 + D / 2 + 0.02, H - 0.05, H))
        for x in (-W / 3, 0, W / 3):
            self.add("top", box(x - 0.02, x + 0.02, y0 - D / 2 - 0.01, y0 - D / 2, 0.05, H - 0.08))
        # a pair of scales on the counter
        self.add("brass", kit.cylinder(0.6, y0, 0.08, 0.06, H, H + 0.04, seg=8))
        self.add("brass", box(0.585, 0.615, y0 - 0.015, y0 + 0.015, H + 0.04, H + 0.36))
        self.add("brass", box(0.38, 0.82, y0 - 0.012, y0 + 0.012, H + 0.34, H + 0.37))
        for x in (0.4, 0.8):
            self.add("brass", kit.cylinder(x, y0, 0.08, 0.1, H + 0.14, H + 0.17, seg=8))
        # the shelves behind, against the wall, jars and bottles along them
        SW, SD, SH, yb = 2.2, 0.36, 2.0, 0.55
        self.add("shelves", box(-SW / 2, -SW / 2 + 0.04, yb - SD / 2, yb + SD / 2, 0, SH))
        self.add("shelves", box(SW / 2 - 0.04, SW / 2, yb - SD / 2, yb + SD / 2, 0, SH))
        self.add("shelves", box(-SW / 2, SW / 2, yb + SD / 2 - 0.03, yb + SD / 2, 0, SH))
        rnd = np.random.RandomState(11)
        for z in (0.05, 0.6, 1.1, 1.6, SH - 0.04):
            self.add("shelves", box(-SW / 2 + 0.04, SW / 2 - 0.04, yb - SD / 2, yb + SD / 2 - 0.03, z - 0.04, z))
            if z > SH - 0.1:
                continue
            x = -SW / 2 + 0.14
            while x < SW / 2 - 0.14:
                r = rnd.uniform(0.05, 0.08)
                h = rnd.uniform(0.14, 0.3)
                part = "jars" if rnd.rand() < 0.55 else "jars2"
                self.add(part, kit.cylinder(x, yb, r, r, z, z + h, seg=8))
                if rnd.rand() < 0.5:
                    self.add(part, kit.cylinder(x, yb, r * 0.45, r * 0.45, z + h, z + h + 0.07, seg=6))
                x += 2 * r + rnd.uniform(0.03, 0.09)
        self.footprint = [["box", 0, y0, W, D], ["box", 0, yb, SW, SD]]


@register
class Rug(Furniture):
    key, label = "rug", "Rug"
    mesh_only = True

    def build(self):
        self.part("rug", "Rug", "#8a2a2a", "woven")
        self.part("border", "Border", "#d8b050", "woven")
        W, D = 2.2, 1.5
        self.add("rug", box(-W / 2 + 0.14, W / 2 - 0.14, -D / 2 + 0.14, D / 2 - 0.14, 0, 0.012))
        self.add("border", box(-W / 2, W / 2, -D / 2, -D / 2 + 0.14, 0, 0.012))
        self.add("border", box(-W / 2, W / 2, D / 2 - 0.14, D / 2, 0, 0.012))
        self.add("border", box(-W / 2, -W / 2 + 0.14, -D / 2 + 0.14, D / 2 - 0.14, 0, 0.012))
        self.add("border", box(W / 2 - 0.14, W / 2, -D / 2 + 0.14, D / 2 - 0.14, 0, 0.012))
        self.add("border", box(-0.3, 0.3, -0.2, 0.2, 0.012, 0.016))                    # a medallion in the middle
        # fringes at the ends
        for x in (-W / 2 - 0.06, W / 2):
            for k in range(9):
                y = -D / 2 + 0.12 + k * (D - 0.24) / 8
                self.add("border", box(x, x + 0.06, y - 0.015, y + 0.015, 0, 0.008))


@register
class Painting(Furniture):
    key, label = "painting", "Painting (on a wall)"
    mesh_only = True

    def build(self):
        self.part("frame", "Frame", "#c8a050", "metal")
        self.part("canvas", "Canvas", "#4e7a5a", "smooth")
        self.part("canvas2", "Its sky", "#9ab8d0", "smooth")
        W, H, z0 = 0.9, 0.7, 1.4
        self.add("frame", box(-W / 2, W / 2, -0.05, 0.0, z0, z0 + H))
        self.add("canvas", box(-W / 2 + 0.07, W / 2 - 0.07, -0.06, -0.05, z0 + 0.07, z0 + H * 0.5))
        self.add("canvas2", box(-W / 2 + 0.07, W / 2 - 0.07, -0.06, -0.05, z0 + H * 0.5, z0 + H - 0.07))
        self.add("canvas", kit.pyramid(-0.25, 0.15, -0.065, -0.06, z0 + H * 0.5, 0.18))   # a hill against the sky


@register
class GrandfatherClock(Furniture):
    key, label = "grandfather_clock", "Tall clock"
    mesh_only = True

    def build(self):
        self.part("case", "Case", "#5a3220", "timber")
        self.part("face", "Face", "#efe6cc", "smooth")
        self.part("brass", "Brass", "#c8a050", "metal")
        W, D, H = 0.52, 0.36, 2.1
        self.add("case", box(-W / 2, W / 2, -D / 2, D / 2, 0, 0.32))
        self.add("case", box(-W / 2 + 0.06, W / 2 - 0.06, -D / 2 + 0.04, D / 2, 0.32, 1.45))
        self.add("case", box(-W / 2, W / 2, -D / 2, D / 2, 1.45, H - 0.08))
        self.add("case", kit.pyramid(-W / 2 - 0.02, W / 2 + 0.02, -D / 2 - 0.02, D / 2 + 0.02, H - 0.08, 0.16))
        self.add("face", kit.cylinder(0, 0, 0.18, 0.18, 0, 0.02, seg=16).moved(T(0, -D / 2, 1.75) @ Rx(90)))
        self.add("brass", box(-0.012, 0.012, -D / 2 - 0.03, -D / 2 - 0.02, 1.75, 1.9))
        self.add("brass", box(-0.012, 0.1, -D / 2 - 0.03, -D / 2 - 0.02, 1.74, 1.765))
        # the pendulum behind its glass
        self.add("brass", box(-0.01, 0.01, -D / 2 + 0.02, -D / 2 + 0.03, 0.75, 1.4))
        self.add("brass", kit.cylinder(0, 0, 0.07, 0.07, 0, 0.02, seg=10).moved(T(0, -D / 2 + 0.02, 0.72) @ Rx(90)))
        self.footprint = [["box", 0, 0, W, D]]


@register
class Banner(Furniture):
    key, label = "banner", "Banner (on a wall)"
    mesh_only = True

    def build(self):
        self.part("pole", "Pole", "#5a3a22", "timber")
        self.part("cloth", "Cloth", "#8a2a2a", "woven")
        self.part("emblem", "Emblem", "#e0b040", "smooth")
        W, top, bot = 0.8, 2.7, 1.1
        self.add("pole", kit.cylinder(0, 0, 0.025, 0.025, -W / 2 - 0.12, W / 2 + 0.12, seg=6).moved(
            T(0, -0.06, top) @ Ry(90)))
        for x in (-W / 2 - 0.12, W / 2 + 0.12):
            self.add("pole", kit.cylinder(x, -0.06, 0.045, 0.045, top - 0.045, top + 0.045, seg=8))
        self.add("pole", box(-0.02, 0.02, -0.06, 0.0, top, top + 0.1))                     # its hook on the wall
        # the cloth, ending in a point
        self.add("cloth", box(-W / 2, W / 2, -0.05, -0.04, bot + 0.3, top - 0.03))
        self.add("cloth", kit.extrude([(-W / 2, bot + 0.3), (W / 2, bot + 0.3), (0.0, bot)],
                                      (1, 0, 0), (0, 0, 1), (0, 0, 0), 0.04, 0.05))
        self.add("emblem", box(-0.18, 0.18, -0.055, -0.05, 1.85, 2.25))
        self.add("emblem", kit.pyramid(-0.18, 0.18, -0.056, -0.05, 2.25, 0.14).moved(T(0, 0, 0)))


@register
class PottedPlant(Furniture):
    key, label = "potted_plant", "Potted plant"
    mesh_only = True

    def build(self):
        self.part("pot", "Pot", "#a85a3a", "smooth")
        self.part("soil", "Soil", "#4a3020", "smooth")
        self.part("leaves", "Leaves", "#4e8a3a", "smooth")
        self.part("leaves2", "Lighter leaves", "#7ab04a", "smooth")
        self.add("pot", kit.cylinder(0, 0, 0.15, 0.2, 0, 0.36, seg=12, top=False))
        self.add("pot", kit.cylinder(0, 0, 0.22, 0.22, 0.32, 0.4, seg=12, top=False))
        self.add("soil", kit.cylinder(0, 0, 0.19, 0.19, 0.34, 0.35, seg=12, bottom=False))
        rnd = np.random.RandomState(3)
        for k in range(9):
            a = 360.0 * k / 9 + rnd.uniform(-15, 15)
            tilt = rnd.uniform(25, 55)
            L = rnd.uniform(0.45, 0.75)
            part = "leaves" if k % 2 == 0 else "leaves2"
            leaf = kit.extrude([(0.0, 0.0), (0.06, L * 0.4), (0.0, L), (-0.06, L * 0.4)], (1, 0, 0), (0, 0, 1),
                               (0, 0, 0), -0.005, 0.005)
            self.add(part, leaf.moved(T(0, 0, 0.35) @ Rz(a) @ Rx(-tilt)))
        self.footprint = [["circle", 0, 0, 0.22]]


@register
class AlchemyTable(Furniture):
    key, label = "alchemy_table", "Alchemy table"
    mesh_only = True

    def build(self):
        self.part("wood", "Table", "#5a3a22", "boards")
        self.part("glass", "Glass", "#a8d0d8", "smooth")
        self.part("potion", "Potions", "#58d068", "smooth", glow="always")
        self.part("potion2", "More potions", "#c050d0", "smooth", glow="always")
        self.part("brass", "Brass", "#c8a050", "metal")
        self.part("flame", "Burner's flame", "#60a0ff", "smooth", glow="always")
        W, D, H = 1.7, 0.8, 0.86
        self.add("wood", box(-W / 2, W / 2, -D / 2, D / 2, H - 0.06, H))
        self.add("wood", legs((-W / 2 + 0.08, W / 2 - 0.08), (-D / 2 + 0.08, D / 2 - 0.08), H - 0.06, 0.08))
        self.add("wood", box(-W / 2 + 0.1, W / 2 - 0.1, -D / 2 + 0.1, D / 2 - 0.1, 0.18, 0.22))  # a shelf under
        # flasks: round-bellied, conical, tall; a retort over a burner
        self.add("glass", kit.cylinder(-0.6, -0.1, 0.1, 0.1, H, H + 0.14, seg=10))
        self.add("potion", kit.cylinder(-0.6, -0.1, 0.095, 0.095, H, H + 0.09, seg=10))
        self.add("glass", kit.cylinder(-0.6, -0.1, 0.03, 0.03, H + 0.14, H + 0.3, seg=6))
        self.add("glass", kit.cone(-0.32, 0.12, 0.11, H, 0.24, seg=10))
        self.add("potion2", kit.cone(-0.32, 0.12, 0.1, H, 0.12, seg=10, tip=(-0.32, 0.12, H + 0.1)))
        self.add("glass", kit.cylinder(-0.32, 0.12, 0.025, 0.025, H + 0.2, H + 0.32, seg=6))
        for x, y, h in ((0.05, 0.22, 0.26), (0.16, 0.25, 0.2)):
            self.add("glass", kit.cylinder(x, y, 0.04, 0.04, H, H + h, seg=8))
            self.add("potion", kit.cylinder(x, y, 0.036, 0.036, H, H + h * 0.6, seg=8))
        self.add("brass", kit.cylinder(0.45, -0.05, 0.08, 0.08, H, H + 0.12, seg=8))       # the burner
        self.add("flame", kit.cone(0.45, -0.05, 0.035, H + 0.12, 0.08, seg=6))
        for k in range(3):                                                                  # its stand
            a = math.radians(90 + 120 * k)
            self.add("brass", box(-0.008, 0.008, -0.008, 0.008, 0, 0.32).moved(
                T(0.45 + 0.1 * math.cos(a), -0.05 + 0.1 * math.sin(a), H)))
        self.add("brass", kit.cylinder(0.45, -0.05, 0.12, 0.12, H + 0.3, H + 0.32, seg=10))
        self.add("glass", kit.cylinder(0.45, -0.05, 0.11, 0.13, H + 0.32, H + 0.46, seg=10))
        self.add("potion2", kit.cylinder(0.45, -0.05, 0.12, 0.125, H + 0.32, H + 0.4, seg=10))
        self.add("glass", kit.cylinder(0, 0, 0.022, 0.022, 0, 0.42, seg=6).moved(
            T(0.45, -0.05, H + 0.44) @ Ry(55)))                                            # the retort's neck
        self.footprint = [["box", 0, 0, W, D]]


@register
class Boiler(Furniture):
    key, label = "boiler", "Steam boiler"
    mesh_only = True

    def build(self):
        self.part("copper", "Boiler", "#b87333", "metal")
        self.part("iron", "Iron", "#44444c", "metal")
        self.part("gauge", "Gauge", "#efe6cc", "smooth")
        self.part("fire", "Firebox", "#f08030", "smooth", glow="always")
        r, H = 0.5, 1.7
        self.add("iron", box(-0.62, 0.62, -0.62, 0.62, 0, 0.5))                           # the firebox
        self.add("fire", box(-0.25, 0.25, -0.63, -0.62, 0.1, 0.38))
        self.add("iron", box(-0.3, 0.3, -0.66, -0.63, 0.08, 0.4))
        self.add("fire", box(-0.22, 0.22, -0.67, -0.66, 0.12, 0.36))
        self.add("copper", kit.cylinder(0, 0, r, r, 0.5, H, seg=16))
        self.add("copper", kit.cone(0, 0, r, H, 0.32, seg=16))
        for z in (0.62, 1.0, 1.38, H - 0.04):
            self.add("iron", kit.cylinder(0, 0, r + 0.025, r + 0.025, z, z + 0.05, seg=16))
        self.add("gauge", kit.cylinder(0, 0, 0.11, 0.11, 0, 0.03, seg=12).moved(T(0, -r - 0.02, 1.2) @ Rx(90)))
        self.add("iron", kit.cylinder(0, 0, 0.13, 0.13, 0, 0.02, seg=12).moved(T(0, -r + 0.01, 1.2) @ Rx(90)))
        self.add("iron", box(-0.008, 0.008, -r - 0.06, -r - 0.05, 1.2, 1.29))
        self.add("copper", kit.cylinder(0, 0, 0.06, 0.06, H + 0.25, H + 0.7, seg=8))        # the steam pipe
        pipe(self, "copper", [(0, 0, H + 0.7), (0, 0.6, H + 0.7), (0, 0.6, 0.2)], r=0.05)
        self.add("iron", kit.cylinder(0.25, -0.3, 0.035, 0.035, H - 0.1, H + 0.15, seg=6))    # a valve
        self.add("iron", kit.cylinder(0.25, -0.3, 0.08, 0.08, H + 0.15, H + 0.18, seg=8))
        self.footprint = [["box", 0, 0, 1.24, 1.24]]


@register
class TeslaCoil(Furniture):
    key, label = "tesla_coil", "Lightning coil"
    mesh_only = True

    def build(self):
        self.part("base", "Base", "#3a3a40", "metal")
        self.part("coil", "Coil", "#b87333", "metal")
        self.part("core", "Core", "#d8d0c0", "smooth")
        self.part("ring", "Top ring", "#a8a8b0", "metal")
        self.part("spark", "Sparks", "#a0d0ff", "smooth", glow="always")
        self.add("base", box(-0.4, 0.4, -0.4, 0.4, 0, 0.3))
        self.add("base", box(-0.3, 0.3, -0.3, 0.3, 0.3, 0.4))
        self.add("core", kit.cylinder(0, 0, 0.12, 0.12, 0.4, 1.9, seg=10))
        for k in range(14):
            z = 0.5 + k * 0.095
            self.add("coil", kit.cylinder(0, 0, 0.15, 0.15, z, z + 0.05, seg=10))
        self.add("ring", ring(0.32, 1.95, w=0.14, h=0.14, seg=14))
        self.add("ring", kit.cylinder(0, 0, 0.26, 0.26, 1.95, 2.06, seg=12))
        for a in (20, 140, 260):
            self.add("spark", box(0.0, 0.32, -0.012, 0.012, -0.012, 0.012).moved(
                T(0, 0, 2.02) @ Rz(a) @ T(0.42, 0, 0) @ Ry(-25)))
        self.footprint = [["box", 0, 0, 0.8, 0.8]]


@register
class Distiller(Furniture):
    key, label = "distiller", "Copper still"
    mesh_only = True

    def build(self):
        self.part("copper", "Copper", "#b87333", "metal")
        self.part("bricks", "Hearth", "#8a4434", "brick")
        self.part("wood", "Barrel", "#7a5030", "boards")
        self.part("fire", "Fire", "#f08030", "smooth", glow="always")
        self.add("bricks", box(-0.45, 0.45, -0.45, 0.45, 0, 0.45))
        self.add("fire", box(-0.18, 0.18, -0.46, -0.45, 0.06, 0.3))
        self.add("copper", kit.cylinder(0, 0, 0.36, 0.4, 0.45, 0.95, seg=14))
        self.add("copper", kit.cylinder(0, 0, 0.4, 0.22, 0.95, 1.15, seg=14))
        self.add("copper", kit.cylinder(0, 0, 0.22, 0.12, 1.15, 1.3, seg=12))
        self.add("copper", kit.cylinder(0, 0, 0.12, 0.05, 1.3, 1.45, seg=10))
        pipe(self, "copper", [(0, 0, 1.45), (0.25, 0, 1.6), (0.75, 0, 1.25), (0.85, 0, 0.9)], r=0.035)
        self.add("wood", kit.cylinder(0.85, 0, 0.24, 0.26, 0, 0.8, seg=12))                 # the condenser's tub
        self.add("copper", kit.cylinder(0.85, 0, 0.27, 0.27, 0.15, 0.2, seg=12))
        self.add("copper", kit.cylinder(0.85, 0, 0.27, 0.27, 0.6, 0.65, seg=12))
        pipe(self, "copper", [(1.1, 0, 0.3), (1.25, 0, 0.3), (1.25, 0, 0.18)], r=0.025)
        self.footprint = [["box", 0, 0, 0.9, 0.9], ["circle", 0.85, 0, 0.27]]


@register
class Cauldron(Furniture):
    key, label = "cauldron", "Cauldron"
    mesh_only = True

    def build(self):
        self.part("iron", "Iron", "#3a3a40", "metal")
        self.part("brew", "Brew", "#6ad040", "smooth", glow="always")
        self.part("logs", "Logs", "#5a3a22", "logs")
        self.part("fire", "Fire", "#f0a030", "smooth", glow="always")
        # a round-bellied pot on three legs over a fire
        for z0, z1, r0, r1 in ((0.25, 0.35, 0.18, 0.34), (0.35, 0.55, 0.34, 0.42), (0.55, 0.75, 0.42, 0.4),
                               (0.75, 0.82, 0.4, 0.36)):
            self.add("iron", kit.cylinder(0, 0, r0, r1, z0, z1, seg=16, top=False, bottom=z0 == 0.25))
        self.add("iron", kit.cylinder(0, 0, 0.4, 0.4, 0.82, 0.86, seg=16, top=False, bottom=False))
        self.add("brew", kit.cylinder(0, 0, 0.35, 0.35, 0.74, 0.76, seg=16, bottom=False))
        for k in range(3):
            a = math.radians(90 + 120 * k)
            self.add("iron", cbox(0.3 * math.cos(a), 0.3 * math.sin(a), 0.16, 0.05, 0.05, 0.32))
        for a in (-25, 35):
            self.add("logs", kit.cylinder(0, 0, 0.05, 0.05, -0.25, 0.25, seg=8).moved(T(0, 0, 0.05) @ Rz(a) @ Ry(90)))
        for x, h in ((-0.06, 0.22), (0.07, 0.18)):
            self.add("fire", kit.cone(x, 0.0, 0.08, 0.08, h, seg=6))
        self.footprint = [["circle", 0, 0, 0.42]]


@register
class Pot(Furniture):
    key, label = "pot", "Pot"
    mesh_only = True                # (a 3D model: she still opens, fills and breaks it)

    def build(self):
        self.part("clay", "Clay", "#b0643c", "smooth", cyl=(0, 0, 0.2))
        self.part("band", "Painted band", "#5a2e1e", "smooth", cyl=(0, 0, 0.21))
        prof = [(0.0, 0.13), (0.06, 0.17), (0.16, 0.2), (0.28, 0.19), (0.36, 0.14), (0.42, 0.11), (0.46, 0.125),
                (0.48, 0.125)]
        for (z0, r0), (z1, r1) in zip(prof, prof[1:]):
            self.add("clay", kit.cylinder(0, 0, r0, r1, z0, z1, seg=14, top=False, bottom=z0 == 0.0))
        self.add("band", kit.cylinder(0, 0, 0.202, 0.2, 0.2, 0.26, seg=14, top=False, bottom=False))
        self.add("band", kit.cylinder(0, 0, 0.1, 0.1, 0.38, 0.47, seg=14, bottom=False))    # inside the mouth, dark
        self.footprint = [["circle", 0, 0, 0.2]]


@register
class LargePot(Furniture):
    key, label = "large_pot", "Large pot"
    mesh_only = True                # (a 3D model: she still opens, fills and breaks it)

    def build(self):
        self.part("clay", "Clay", "#c07848", "smooth", cyl=(0, 0, 0.28))
        self.part("band", "Painted bands", "#3a2a24", "smooth", cyl=(0, 0, 0.29))
        prof = [(0.0, 0.12), (0.08, 0.2), (0.25, 0.28), (0.45, 0.28), (0.6, 0.22), (0.7, 0.13), (0.8, 0.11),
                (0.86, 0.14), (0.88, 0.14)]
        for (z0, r0), (z1, r1) in zip(prof, prof[1:]):
            self.add("clay", kit.cylinder(0, 0, r0, r1, z0, z1, seg=16, top=False, bottom=z0 == 0.0))
        for z0, z1 in ((0.3, 0.34), (0.42, 0.45)):
            self.add("band", kit.cylinder(0, 0, 0.283, 0.283, z0, z1, seg=16, top=False, bottom=False))
        self.add("band", kit.cylinder(0, 0, 0.12, 0.12, 0.8, 0.87, seg=14, bottom=False))   # its mouth, dark
        # two handles, each a loop from the neck out and down to the shoulder
        for sx in (-1, 1):
            xa, xb = sorted((sx * 0.1, sx * 0.27))
            self.add("clay", box(xa, xb, -0.025, 0.025, 0.74, 0.78))
            xa, xb = sorted((sx * 0.23, sx * 0.27))
            self.add("clay", box(xa, xb, -0.025, 0.025, 0.56, 0.78))
        self.footprint = [["circle", 0, 0, 0.28]]


# ------------------------------------------------------------------ passes (Blender)

# ------------------------------------------------------------------ the lights' fittings (3D models only)

class Fixture(Furniture):
    """A light's fitting - a candle, a candlestick, a chandelier, a wall sconce, a lantern: only ever a 3D
    model, never in her way (no footprint, but those standing on the floor), its flame where the light is."""
    group = "fixture"
    mesh_only = True

    def wax_and_flame(self, metal="#b08a3a"):
        self.part("metal", "Metal", metal, "metal")
        self.part("wax", "Candle", "#efe6cc", "smooth")
        self.part("flame", "Flame", "#ffc850", "smooth", glow="always")

    def candle(self, x, y, z, h=0.12, r=0.022, cup=0.045):
        """A drip cup at z, a candle h tall in it, and its flame; returns the flame's middle."""
        self.add("metal", kit.cylinder(x, y, cup, cup, z, z + 0.018, seg=10))
        self.add("wax", kit.cylinder(x, y, r, r, z + 0.018, z + 0.018 + h, seg=8))
        top = z + 0.018 + h
        self.add("flame", kit.cone(x, y, 0.014, top + 0.006, 0.05, seg=6))
        return (x, y, top + 0.03)


def ring(r, z, w=0.03, h=0.03, seg=12, phase=0.0):
    """A hoop of boxes, radius r round the upright axis, at height z."""
    m = Mesh()
    for i in range(seg):
        a = 360.0 * i / seg + phase
        L = 2 * math.pi * r / seg + 0.01
        m.add(box(-L / 2, L / 2, -w / 2, w / 2, z, z + h).moved(Rz(a) @ T(r, 0, 0) @ Rz(90)))
    return m


@register
class CandleLight(Fixture):
    key, label = "candle", "Candle"

    def build(self):
        self.wax_and_flame()
        self.add("metal", kit.cylinder(0, 0, 0.065, 0.06, 0, 0.012, seg=12))
        self.flame = self.candle(0, 0, 0.012, h=0.1, r=0.026, cup=0.032)


@register
class Candlestick(Fixture):
    key, label = "candlestick", "Candlestick"

    def build(self):
        self.wax_and_flame()
        self.add("metal", kit.cylinder(0, 0, 0.075, 0.06, 0, 0.022, seg=12))
        self.add("metal", kit.cylinder(0, 0, 0.016, 0.014, 0.022, 0.17, seg=8))
        self.add("metal", kit.cylinder(0, 0, 0.026, 0.026, 0.085, 0.105, seg=8))       # its knop
        self.flame = self.candle(0, 0, 0.17)


@register
class Candelabra(Fixture):
    key, label = "candelabra", "Candelabra"

    def build(self):
        self.wax_and_flame()
        self.add("metal", kit.cylinder(0, 0, 0.085, 0.07, 0, 0.022, seg=12))
        self.add("metal", kit.cylinder(0, 0, 0.017, 0.015, 0.022, 0.3, seg=8))
        self.add("metal", box(-0.16, 0.16, -0.012, 0.012, 0.25, 0.272))                 # its arms
        for x in (-0.15, 0.15):
            self.add("metal", box(x - 0.012, x + 0.012, -0.012, 0.012, 0.25, 0.3))
            self.candle(x, 0, 0.3, h=0.11)
        self.flame = self.candle(0, 0, 0.3, h=0.14)


@register
class StandingCandelabra(Fixture):
    key, label = "standing_candelabra", "Standing candelabra"
    stands = True

    def build(self):
        self.wax_and_flame(metal="#5a5a60")
        for a in (90, 210, 330):                                                      # three feet
            self.add("metal", box(0, 0.24, -0.02, 0.02, 0, 0.04).moved(Rz(a)))
        self.add("metal", kit.cylinder(0, 0, 0.03, 0.022, 0.04, 1.36, seg=8))
        self.add("metal", kit.cylinder(0, 0, 0.12, 0.12, 1.36, 1.38, seg=12))            # its drip pan
        for a in (90, 210, 330):
            c = math.radians(a)
            self.candle(0.075 * math.cos(c), 0.075 * math.sin(c), 1.38, h=0.12, cup=0.03)
        self.flame = self.candle(0, 0, 1.38, h=0.16, cup=0.03)
        self.footprint = [["circle", 0, 0, 0.22]]


@register
class Chandelier(Fixture):
    key, label = "chandelier", "Chandelier"

    def build(self):
        self.wax_and_flame(metal="#4a4440")
        R = 0.38
        self.add("metal", ring(R, 0.0, w=0.035, h=0.035, seg=16))
        for a in range(0, 360, 60):                                                    # its spokes
            self.add("metal", box(0, R, -0.012, 0.012, 0.005, 0.03).moved(Rz(a)))
        self.add("metal", kit.cylinder(0, 0, 0.05, 0.03, -0.06, 0.08, seg=8))           # the boss
        for i in range(8):                                                             # the chain up to the beam
            z = 0.08 + i * 0.12
            self.add("metal", box(-0.012, 0.012, -0.035, 0.035, z, z + 0.1).moved(Rz(90 * (i % 2))))
        for a in range(0, 360, 60):
            c = math.radians(a + 30)
            f = self.candle(R * math.cos(c), R * math.sin(c), 0.035, h=0.1, cup=0.035)
        self.flame = [0.0, 0.0, f[2]]


@register
class WallSconce(Fixture):
    key, label = "wall_sconce", "Wall sconce"

    def build(self):
        self.wax_and_flame()
        self.add("metal", box(-0.06, 0.06, 0.0, 0.025, 0.0, 0.26))                       # on the wall behind
        self.add("metal", box(-0.012, 0.012, -0.15, 0.0, 0.07, 0.095))                  # its arm
        self.flame = self.candle(0, -0.15, 0.095, h=0.11)


@register
class Lantern(Fixture):
    key, label = "lantern", "Lantern"

    def build(self):
        self.part("metal", "Metal", "#3e3a38", "metal")
        self.part("glass", "Glass", "#ffd070", "panes", glow="always")
        s, h = 0.11, 0.22
        self.add("glass", box(-s + 0.01, s - 0.01, -s + 0.01, s - 0.01, 0.03, h))
        for x in (-s, s - 0.02):                                                       # its corner posts
            for y in (-s, s - 0.02):
                self.add("metal", box(x, x + 0.02, y, y + 0.02, 0.03, h))
        self.add("metal", box(-s, s, -s, s, 0.0, 0.03))
        self.add("metal", box(-s - 0.01, s + 0.01, -s - 0.01, s + 0.01, h, h + 0.02))
        self.add("metal", kit.pyramid(-s, s, -s, s, h + 0.02, 0.09))
        self.add("metal", box(-0.012, 0.012, -0.03, 0.03, h + 0.1, h + 0.14))           # its ring
        self.flame = (0.0, 0.0, 0.12)


@register
class LanternPost(Fixture):
    key, label = "lantern_post", "Lantern post"
    stands = True

    def build(self):
        self.part("post", "Post", "#5a3a22", "timber")
        self.part("metal", "Metal", "#3e3a38", "metal")
        self.part("glass", "Glass", "#ffd070", "panes", glow="always")
        self.add("post", box(-0.06, 0.06, -0.06, 0.06, 0, 2.2))
        self.add("post", box(-0.05, 0.05, -0.5, 0.06, 2.08, 2.18))                       # the arm out over the path
        s, h, top = 0.1, 0.2, 1.8
        y = -0.42
        self.add("glass", box(-s + 0.01, s - 0.01, y - s + 0.01, y + s - 0.01, top, top + h))
        for x in (-s, s - 0.02):
            for yy in (y - s, y + s - 0.02):
                self.add("metal", box(x, x + 0.02, yy, yy + 0.02, top, top + h))
        self.add("metal", box(-s, s, y - s, y + s, top - 0.03, top))
        self.add("metal", kit.pyramid(-s - 0.01, s + 0.01, y - s - 0.01, y + s + 0.01, top + h, 0.08))
        self.add("metal", box(-0.01, 0.01, y - 0.01, y + 0.01, top + h + 0.08, 2.08))   # what it hangs from
        self.flame = (0.0, y, top + 0.1)
        self.footprint = [["box", 0, 0, 0.14, 0.14]]


# ------------------------------------------------------------------ 3D models (the game draws these)

MESH_MAGIC = b"LGM1"


def write_mesh(b, out_root):
    """Write b's model to out_root/<key>/mesh.bin, for the game to draw in 3D: each part's polygons
    (its own metres, made bigger, front -y, +z up), each corner with where on its pattern it is
    (metres, as its views have it); the turning part apart, and what it turns about.

        "LGM1", int32 groups; each: uint8 part, uint8 turns, int32 polygons; each: uint8 corners,
        corners x (x, y, z, u, v) float32; then uint8 turns (1: float32 x 3 its pivot, uint8 its axis)
    """
    import struct
    out_dir = os.path.join(out_root, b.key)
    os.makedirs(out_dir, exist_ok=True)
    keys = list(b.parts)
    groups = [(k, m, 0) for k, m in b.meshes.items() if not m.empty()]
    groups += [(k, m, 1) for k, m in b.anim.items() if not m.empty()]
    buf = bytearray(MESH_MAGIC)
    buf += struct.pack("<i", len(groups))
    for key, m, turns in groups:
        part = b.parts[key]
        buf += struct.pack("<BBi", keys.index(key), turns, len(m.f))
        for f in m.f:
            uv = face_uvs(part, m.v, f)
            buf += struct.pack("<B", len(f))
            for i, (u, v) in zip(f, uv):
                p = m.v[i]
                buf += struct.pack("<5f", float(p[0]), float(p[1]), float(p[2]), float(u), float(v))
    if b.anim_pivot is not None:
        (px, py, pz), axis = b.anim_pivot
        buf += struct.pack("<B3fB", 1, float(px), float(py), float(pz), ord(axis))
    else:
        buf += struct.pack("<B", 0)
    with open(os.path.join(out_dir, "mesh.bin"), "wb") as fh:
        fh.write(bytes(buf))
    if b.mesh_only:
        # no views: its profile from here (draw() writes the others')
        lo, hi = None, None
        for m in b.all_meshes().values():
            a, c = m.bounds()
            lo = a if lo is None else np.minimum(lo, a)
            hi = c if hi is None else np.maximum(hi, c)
        profile = {
            "key": b.key, "label": b.label, "group": b.group, "pixel": b.pixel, "texel": b.pixel,
            "height": round(float(hi[2]), 3), "model": True,
            "parts": [{"key": k, "label": p.label, "colour": p.colour, "texture": p.texture, "glow": p.glow}
                      for k, p in b.parts.items()],
            "footprint": b.footprint, "steps": b.steps, "door": b.door, "interior": b.interior,
            "anim": None if not b.anim_frames else {"frames": b.anim_frames, "degrees": b.anim_degrees,
                                                    "speed": b.anim_speed},
        }
        if b.flame is not None:
            profile["flame"] = b.flame
            profile["stands"] = b.stands
        if b.shelf:
            profile["shelf"] = b.shelf
        if getattr(b, "spans", False):
            profile["spans"] = True          # a bridge: set on the ground at its two ends
        with open(os.path.join(out_dir, "profile.json"), "w") as fh:
            json.dump(profile, fh, indent=1)
    else:
        # drawn from its views too: what of it is solid, what she walks up onto and its door, as the model has
        # them, into the profile its views wrote
        path = os.path.join(out_dir, "profile.json")
        if os.path.exists(path):
            with open(path) as fh:
                profile = json.load(fh, object_pairs_hook=OrderedDict)
            profile["footprint"] = b.footprint
            profile["steps"] = b.steps
            profile["door"] = b.door
            with open(path, "w") as fh:
                json.dump(profile, fh, indent=1)
    return len(groups)


def view_basis(elev, direction):
    """The camera's right, up and forward (world, unit) for a view, as the character's sprite camera."""
    e = math.radians(ELEVATIONS[elev])
    a = -math.radians(DIRECTIONS[direction])
    M = Rz(math.degrees(a)) @ Rx(-math.degrees(e)) @ Rx(90)
    right, up, back = M[:3, 0], M[:3, 1], M[:3, 2]
    return right, up, -back


def framing(b):
    """Each elevation's frame: its half width and its top and bottom (metres, in the picture) round
    the ground point, for every direction and every frame of the turning part; and the depth's reach."""
    pts = [np.array(m.v) for m in b.all_meshes().values()]
    if b.anim:
        for f in range(b.anim_frames):
            pts += [np.array(m.v) for m in b.all_meshes(f).values()]
    P = np.vstack(pts)
    out = {}
    for elev in ELEVATIONS:
        hx, y0, y1 = 0.0, 1e9, -1e9
        for d in DIRECTIONS:
            right, up, fwd = view_basis(elev, d)
            x = P @ right
            y = P @ up
            hx = max(hx, np.abs(x).max())
            y0, y1 = min(y0, y.min()), max(y1, y.max())
        pad = 3 * b.pixel
        w = 2 * int(math.ceil((hx + pad) / b.pixel))
        top, bottom = y1 + pad, y0 - pad
        h = int(math.ceil((top - bottom) / b.pixel))
        h += h % 2
        out[elev] = {"width": w, "height": h, "top": top}
    reach = float(np.linalg.norm(P, axis=1).max()) + 0.1
    return out, reach


def _matrix(M):
    from mathutils import Matrix
    return Matrix([list(r) for r in M])


def _materials():
    import bpy

    def emit(name, build):
        m = bpy.data.materials.new(name)
        m.use_nodes = True  # noqa (still needed in 5.x)
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        nt.links.new(build(nt), em.inputs["Color"])
        return m

    def ids(nt):
        info = nt.nodes.new("ShaderNodeObjectInfo")
        cam = nt.nodes.new("ShaderNodeCameraData")
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(info.outputs["Object Index"], comb.inputs[0])
        nt.links.new(cam.outputs["View Z Depth"], comb.inputs[1])
        return comb.outputs[0]

    def normals(nt):
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        vt = nt.nodes.new("ShaderNodeVectorTransform")
        vt.vector_type = 'NORMAL'
        vt.convert_from = 'WORLD'
        vt.convert_to = 'CAMERA'
        nt.links.new(geo.outputs["Normal"], vt.inputs[0])
        return vt.outputs[0]

    def uvs(nt):
        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = "UVMap"
        return uv.outputs[0]

    lit = bpy.data.materials.new("BuildingLit")
    lit.use_nodes = True
    nt = lit.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    df = nt.nodes.new("ShaderNodeBsdfDiffuse")
    df.inputs["Color"].default_value = (1, 1, 1, 1)
    nt.links.new(df.outputs[0], out.inputs["Surface"])
    return emit("BuildingIds", ids), emit("BuildingNormals", normals), emit("BuildingUVs", uvs), lit


def face_uvs(part, verts, face):
    """Each corner's texture coordinates (metres): along the face and up it; round the axis for a round part."""
    P = np.array([verts[i] for i in face])
    n = np.cross(P[1] - P[0], P[2] - P[0])
    if len(P) > 3:
        n = np.zeros(3)
        for i in range(len(P)):
            n += np.cross(P[i], P[(i + 1) % len(P)])
    ln = np.linalg.norm(n)
    n = n / ln if ln > 1e-12 else np.array([0, 0, 1.0])
    if abs(n[2]) > 0.97:
        return [(p[0], p[1]) for p in P]
    t = np.array([-n[1], n[0], 0.0])
    t /= np.linalg.norm(t)
    s = np.cross(n, t)
    if s[2] < 0:
        s, t = -s, -t
    if part.cyl is not None:
        cx, cy, r = part.cyl
        c = P.mean(axis=0)
        a0 = math.atan2(c[1] - cy, c[0] - cx) + math.pi / 2     # the seam at the back
        out = []
        for p in P:
            a = math.atan2(p[1] - cy, p[0] - cx) + math.pi / 2
            while a - a0 > math.pi:
                a -= 2 * math.pi
            while a - a0 < -math.pi:
                a += 2 * math.pi
            out.append((a * r, float(p @ s)))
        return out
    return [(float(p @ t), float(p @ s)) for p in P]


def passes(b, cache, threads=0, views=None):
    import bpy
    import bmesh  # noqa: F401
    from mathutils import Matrix
    sys.path.insert(0, os.path.join(HERE, "..", "items", "attack_dummy"))
    import attack_dummy_sprites as AD

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    keys = list(b.parts)
    frame, reach = framing(b)
    out_dir = os.path.join(cache, b.key)
    os.makedirs(out_dir, exist_ok=True)

    def make_objects(meshes):
        objs = []
        for key, m in meshes.items():
            me = bpy.data.meshes.new(key)
            me.from_pydata([tuple(map(float, v)) for v in m.v], [], [tuple(f) for f in m.f])
            me.update()
            uvl = me.uv_layers.new(name="UVMap")
            part = b.parts[key]
            for poly in me.polygons:
                poly.use_smooth = False
                uv = face_uvs(part, m.v, m.f[poly.index])
                for k, li in enumerate(poly.loop_indices):
                    uvl.data[li].uv = (uv[k][0] + UV_OFFSET, uv[k][1] + UV_OFFSET)
            ob = bpy.data.objects.new(key, me)
            ob.pass_index = keys.index(key) + 1
            sc.collection.objects.link(ob)
            objs.append(ob)
        return objs

    body = make_objects(OrderedDict((k, m) for k, m in b.meshes.items() if not m.empty()))
    anim = make_objects(b.anim) if b.anim else []

    cd = bpy.data.cameras.new("Cam")
    cd.type = 'ORTHO'
    cd.clip_start = 0.01
    cd.clip_end = 400.0
    cam = bpy.data.objects.new("Cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    sun_d = bpy.data.lights.new("Sun", 'SUN')
    sun_d.energy = math.pi
    sun_d.angle = 0.0
    sun = bpy.data.objects.new("Sun", sun_d)
    sc.collection.objects.link(sun)
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
    sc.world = world

    AD.render_setup(sc, threads)
    mat_ids, mat_normals, mat_uvs, mat_lit = _materials()
    vl = bpy.context.view_layer
    tmp = os.path.join(out_dir, f"_render_{os.getpid()}.exr")
    dist = reach + 5.0

    stamp = {"version": 3, "frame": frame, "parts": keys, "verts": int(sum(len(m.v) for m in b.all_meshes().values())),
             "anim": b.anim_frames}
    meta_path = os.path.join(out_dir, "stamp.json")
    if os.path.exists(meta_path):
        with open(meta_path) as fh:
            if json.load(fh) != json.loads(json.dumps(stamp)):
                for f in os.listdir(out_dir):
                    if f.endswith(".npz"):
                        os.remove(os.path.join(out_dir, f))
    with open(meta_path, "w") as fh:
        json.dump(stamp, fh)

    def render_all(objs_on, out):
        for ob in body + anim:
            ob.hide_render = ob not in objs_on
        vl.material_override = mat_ids
        a = AD.render_to_array(tmp)
        vl.material_override = mat_normals
        n = AD.render_to_array(tmp)
        vl.material_override = mat_uvs
        u = AD.render_to_array(tmp)
        vl.material_override = mat_lit
        sun.hide_render = False
        l = AD.render_to_array(tmp)
        sun.hide_render = True
        ids, depth, normal, uv, lit = reduce(np.rint(a[:, :, 0]).astype(np.int64), a[:, :, 1], n[:, :, :3],
                                             u[:, :, :2] - UV_OFFSET, l[:, :, 0], a[:, :, 3])
        np.savez_compressed(out, ids=ids, depth=(depth - dist).astype(np.float32), normal=normal, uv=uv, lit=lit)

    sun.hide_render = True
    for elev in ELEVATIONS:
        fr = frame[elev]
        sc.render.resolution_x = fr["width"] * SUPER
        sc.render.resolution_y = fr["height"] * SUPER
        cd.ortho_scale = max(fr["width"], fr["height"]) * b.pixel
        for direction in DIRECTIONS:
            view = f"{elev}_{direction}"
            if views and view not in views:
                continue
            right, up, fwd = view_basis(elev, direction)
            ymid = fr["top"] - fr["height"] * b.pixel / 2
            target = up * ymid
            e = math.radians(ELEVATIONS[elev])
            a = -math.radians(DIRECTIONS[direction])
            R = Rz(math.degrees(a)) @ Rx(-math.degrees(e)) @ Rx(90)
            M = T(*(target - fwd * dist)) @ R
            cam.matrix_world = _matrix(M)
            # the light, from the camera's upper left and in front of it
            Lw = right * LIGHT[0] + up * LIGHT[1] + fwd * LIGHT[2]
            Lw = Lw / np.linalg.norm(Lw)
            z = Lw
            xx = np.cross([0, 0, 1.0], z)
            if np.linalg.norm(xx) < 1e-6:
                xx = np.array([1.0, 0, 0])
            xx /= np.linalg.norm(xx)
            yy = np.cross(z, xx)
            S = np.eye(4)
            S[:3, 0], S[:3, 1], S[:3, 2] = xx, yy, z
            sun.matrix_world = _matrix(S)
            out = os.path.join(out_dir, f"{view}.npz")
            if not os.path.exists(out):
                render_all(body, out)
            for f in range(b.anim_frames):
                out = os.path.join(out_dir, f"{view}_anim{f:02d}.npz")
                if os.path.exists(out):
                    continue
                for (key, m), ob in zip(b.anim.items(), anim):
                    ob.matrix_world = _matrix(b.anim_matrix(f))
                render_all(anim, out)
            print(f"[{b.key}] {view}", flush=True)


def reduce(ids, depth, normal, uv, lit, alpha):
    """SUPER x SUPER blocks to one pixel: the part most of the block shows (the nearer on a tie), the
    nearest such sample's depth, texture place and light, the mean of their normals."""
    h, w = ids.shape
    n = SUPER * SUPER

    def blk(a):
        return a.reshape(h // SUPER, SUPER, w // SUPER, SUPER, *a.shape[2:]).swapaxes(1, 2) \
            .reshape(h // SUPER, w // SUPER, n, *a.shape[2:])

    I, Dp, N, U, L, A = blk(ids), blk(depth), blk(normal), blk(uv), blk(lit), blk(alpha)
    cov = A > 0.5
    I = np.where(cov, I, 0)
    out_id = np.zeros((h // SUPER, w // SUPER), np.int64)
    out_d = np.full(out_id.shape, np.inf)
    count = np.zeros(out_id.shape, np.int64)
    for k in range(n):
        cand = I[:, :, k]
        votes = (I == cand[:, :, None]).sum(axis=2)
        dk = np.where(cov[:, :, k], Dp[:, :, k], np.inf)
        better = (cand > 0) & ((votes > count) | ((votes == count) & (dk < out_d)))
        out_id = np.where(better, cand, out_id)
        count = np.where(better, votes, count)
        out_d = np.where(better, dk, out_d)
    keep = (cov.sum(axis=2) * 2 >= n) & (out_id > 0)
    best_d = np.full(out_id.shape, np.inf)
    out_uv = np.zeros(out_id.shape + (2,))
    out_l = np.zeros(out_id.shape)
    out_n = np.zeros(out_id.shape + (3,))
    for k in range(n):
        same = (I[:, :, k] == out_id) & keep
        out_n += np.where(same[:, :, None], N[:, :, k], 0)
        nearer = same & (Dp[:, :, k] < best_d)
        best_d = np.where(nearer, Dp[:, :, k], best_d)
        out_uv = np.where(nearer[:, :, None], U[:, :, k], out_uv)
        out_l = np.where(nearer, L[:, :, k], out_l)
    ln = np.linalg.norm(out_n, axis=2, keepdims=True)
    out_n = np.where(ln > 1e-6, out_n / np.maximum(ln, 1e-6), 0)
    return (np.where(keep, out_id, 0).astype(np.uint8), np.where(keep, best_d, np.inf).astype(np.float32),
            out_n.astype(np.float32), out_uv.astype(np.float32), out_l.astype(np.float32))


# ------------------------------------------------------------------ draw (numpy, Pillow)

LIT_LIGHT, LIT_MID = 0.6, 0.2


def shade_view(ids, depth, normal, lit, jump_at=0.35):
    """Each pixel's shade: its band of light, or a line - round the outside, and where one surface
    stands in front of another, meets another part, or turns a corner."""
    on = ids > 0
    shade = np.where(lit > LIT_LIGHT, SHADE_LIGHT, np.where(lit > LIT_MID, SHADE_MID, SHADE_SHADOW))
    shade = np.where(on, shade, 0).astype(np.uint8)
    H, W = ids.shape
    pad_on = np.pad(on, 1)
    outline = on & ~(pad_on[:-2, 1:-1] & pad_on[2:, 1:-1] & pad_on[1:-1, :-2] & pad_on[1:-1, 2:])
    inner = np.zeros_like(on)
    D = np.where(on, depth, np.inf)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        q_ids = np.roll(ids, (-dy, -dx), axis=(0, 1))
        q_d = np.roll(D, (-dy, -dx), axis=(0, 1))
        q_n = np.roll(normal, (-dy, -dx), axis=(0, 1))
        q_l = np.roll(lit, (-dy, -dx), axis=(0, 1))
        q_on = q_ids > 0
        both = on & q_on
        nearer = D < q_d - 0.02
        jump = both & (q_d - D > jump_at)
        other_part = both & (q_ids != ids) & nearer
        crease = both & (q_ids == ids) & ((normal * q_n).sum(axis=2) < 0.6) & (lit < q_l - 0.05)
        inner |= jump | other_part | crease
    shade = np.where(inner & on, SHADE_INNER, shade)
    shade = np.where(outline, SHADE_OUTLINE, shade)
    return shade


def encode(ids, depth, normal, uv, lit, reach, texel=TEXEL, jump_at=0.35):
    shade = shade_view(ids, depth, normal, lit, jump_at)
    on = ids > 0
    u = np.floor(uv[:, :, 0] / texel).astype(np.int64) % 256
    v = np.floor(-uv[:, :, 1] / texel).astype(np.int64) % 256
    d = np.clip(np.rint((np.where(on, depth, 0) + reach) / (2 * reach) * 254), 0, 254).astype(np.int64) + 1
    rgba = np.zeros(ids.shape + (4,), np.uint8)
    rgba[:, :, 0] = np.where(on, (ids.astype(np.int64) << 4) | shade, 0)
    rgba[:, :, 1] = np.where(on, u, 0)
    rgba[:, :, 2] = np.where(on, v, 0)
    rgba[:, :, 3] = np.where(on, d, 0)
    return rgba


def draw(b, cache, out_root, preview=None, views=None):
    from PIL import Image
    frame, reach = framing(b)
    src = os.path.join(cache, b.key)
    out_dir = os.path.join(out_root, b.key)
    os.makedirs(out_dir, exist_ok=True)
    shots = {}
    for elev in ELEVATIONS:
        for direction in DIRECTIONS:
            view = f"{elev}_{direction}"
            if views and view not in views:
                continue
            p = os.path.join(src, f"{view}.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p)
            img = encode(z["ids"], z["depth"], z["normal"], z["uv"], z["lit"], reach, b.pixel, b.jump)
            Image.fromarray(img, "RGBA").save(os.path.join(out_dir, f"{view}.png"), optimize=True)
            shots[view] = img
            if b.anim_frames:
                frames = []
                for f in range(b.anim_frames):
                    z = np.load(os.path.join(src, f"{view}_anim{f:02d}.npz"))
                    frames.append(encode(z["ids"], z["depth"], z["normal"], z["uv"], z["lit"], reach, b.pixel,
                                         b.jump))
                strip = np.concatenate(frames, axis=1)
                Image.fromarray(strip, "RGBA").save(os.path.join(out_dir, f"{view}_anim.png"), optimize=True)
                shots[view + "_anim"] = frames[0]
    profile = {
        "key": b.key, "label": b.label, "group": b.group, "pixel": b.pixel, "texel": b.pixel,
        "elevations": {e: {"width": f["width"], "height": f["height"],
                           "anchorX": f["width"] / 2, "anchorY": f["top"] / b.pixel,
                           "angle": ELEVATIONS[e]} for e, f in frame.items()},
        "depth": {"min": -reach, "step": 2 * reach / 254},
        "parts": [{"key": k, "label": p.label, "colour": p.colour, "texture": p.texture, "glow": p.glow}
                  for k, p in b.parts.items()],
        "footprint": b.footprint, "steps": b.steps, "door": b.door, "interior": b.interior,
        "anim": None if not b.anim_frames else {"frames": b.anim_frames, "degrees": b.anim_degrees,
                                                "speed": b.anim_speed},
    }
    with open(os.path.join(out_dir, "profile.json"), "w") as fh:
        json.dump(profile, fh, indent=1)
    if preview:
        os.makedirs(preview, exist_ok=True)
        contact_sheet(b, shots, os.path.join(preview, f"{b.key}.png"))
    return shots


# --- the game's look, for the previews (the game's own code: Larsons-Game building/BuildingLook)

def _palette():
    path = os.path.join(HERE, "..", "generic_feminine_model", "pixel_palette.json")
    with open(path) as fh:
        p = json.load(fh)
    def rgb(c):
        return tuple(int(c[k:k + 2], 16) for k in (1, 3, 5)) if isinstance(c, str) else tuple(c[:3])
    fills = [rgb(c) for c in p["fills"]]
    lines = [rgb(c) for c in p["lines"]]
    return fills, lines


def _lin(c):
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(rgb):
    r, g, b = _lin(np.asarray(rgb, float))
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = np.cbrt(l), np.cbrt(m), np.cbrt(s)
    return np.array([0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
                     1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
                     0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s])


RAMP_L = [-0.36, -0.22, -0.11, 0.0, 0.08, 0.15]       # line, deep, shadow, mid, light, highlight
RAMP_B = [-0.015, -0.012, -0.006, 0.0, 0.006, 0.01]  # shadows a touch bluer, lights a touch warmer
RAMP_GAP = 0.025                                      # each step at least this much darker or lighter


def ramp(hexcolour, fills, lines):
    """Six palette colours for a part of colour `hexcolour`, dark to light: the line, deep shadow,
    shadow, its own colour, light and highlight - each the palette's nearest to a step of lightness
    from it, every step darker (or lighter) than the one before it, so no two are the same."""
    base = oklab(tuple(int(hexcolour[k:k + 2], 16) for k in (1, 3, 5)))
    F = np.array([oklab(c) for c in fills])
    Ls = np.array([oklab(c) for c in lines])

    def nearest(lab, src, ok):
        d = (src[:, 0] - lab[0]) ** 2 + 2.0 * ((src[:, 1] - lab[1]) ** 2 + (src[:, 2] - lab[2]) ** 2)
        d = np.where(ok, d, np.inf)
        return None if not np.isfinite(d).any() else int(np.argmin(d))

    def target(i):
        lab = base + np.array([RAMP_L[i], 0, RAMP_B[i]])
        lab[0] = min(0.97, max(0.1, lab[0]))
        return lab

    out = [None] * 6
    labs = [None] * 6
    m = nearest(target(3), F, np.ones(len(F), bool))
    out[3], labs[3] = fills[m], F[m]
    for i in (2, 1):
        k = nearest(target(i), F, F[:, 0] < labs[i + 1][0] - RAMP_GAP)
        out[i], labs[i] = (fills[k], F[k]) if k is not None else (out[i + 1], labs[i + 1])
    k = nearest(target(0), Ls, Ls[:, 0] < labs[1][0] - RAMP_GAP)
    if k is None:
        k = nearest(target(0), Ls, np.ones(len(Ls), bool))
    out[0], labs[0] = lines[k], Ls[k]
    for i in (4, 5):
        k = nearest(target(i), F, F[:, 0] > labs[i - 1][0] + RAMP_GAP)
        out[i], labs[i] = (fills[k], F[k]) if k is not None else (out[i - 1], labs[i - 1])
    return out


def colour_view(b, img, textures):
    fills, lines = _palette()
    ramps = [ramp(p.colour, fills, lines) for p in b.parts.values()]
    texs = [textures[p.texture] for p in b.parts.values()]
    H, W = img.shape[:2]
    out = np.zeros((H, W, 4), np.uint8)
    part = img[:, :, 0] >> 4
    shade = img[:, :, 0] & 15
    for k in range(len(ramps)):
        sel = part == k + 1
        if not sel.any():
            continue
        tone = texs[k][img[:, :, 2][sel] % 64, img[:, :, 1][sel] % 64]
        s = shade[sel]
        base = np.select([s == SHADE_SHADOW, s == SHADE_MID, s == SHADE_LIGHT], [2, 3, 4], 0)
        idx = np.clip(base + np.array([-2, -1, 0, 1])[tone], 1, 5)
        idx = np.where(s == SHADE_OUTLINE, 0, np.where(s == SHADE_INNER, 1, idx))
        cols = np.array(ramps[k], np.uint8)[idx]
        out[sel, :3] = cols
        out[sel, 3] = 255
    return out


def load_textures():
    import importlib
    tx = importlib.import_module("textures")
    return tx.build()


def contact_sheet(b, shots, path, scale=2, background=(92, 120, 64)):
    from PIL import Image
    textures = load_textures()
    rows = []
    for elev in ELEVATIONS:
        row = [shots.get(f"{elev}_{d}") for d in DIRECTIONS]
        row = [r for r in row if r is not None]
        if row:
            rows.append(row)
    if not rows:
        return
    cw = max(r.shape[1] for row in rows for r in row)
    rh = [max(r.shape[0] for r in row) for row in rows]
    cols = max(len(row) for row in rows)
    img = Image.new("RGB", (cols * cw * scale, sum(rh) * scale), background)
    y = 0
    for row, h in zip(rows, rh):
        for i, s in enumerate(row):
            c = Image.fromarray(colour_view(b, s, textures), "RGBA")
            c = c.resize((c.width * scale, c.height * scale), Image.NEAREST)
            img.paste(c, (i * cw * scale + (cw - s.shape[1]) * scale // 2, y * scale + (h - s.shape[0]) * scale), c)
        y += h
    img.save(path)


# ------------------------------------------------------------------ more of everything (3D models only)
#
# Larson's list of 11/8/26: a separate water wheel, a storage chest, hay, plants in pots, a kitchen and a
# bathroom, more furniture, things for the walls, clutter, the farm and the town square. Each only ever a
# 3D model; `shelf` files it in the editor (Furniture, Kitchen and bath, Decor, Plants, Farm, Clutter).


def water_wheel(R=2.15, half=0.42, n=24, paddles=12):
    """A mill's undershot wheel about the x axis through the origin: two rims, spokes, paddles, a hub."""
    wheel = Mesh()
    for side in (-half, half):
        for i in range(n):
            a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
            r0, r1 = R - 0.16, R
            p = [(r0 * math.cos(a0), r0 * math.sin(a0)), (r0 * math.cos(a1), r0 * math.sin(a1)),
                 (r1 * math.cos(a1), r1 * math.sin(a1)), (r1 * math.cos(a0), r1 * math.sin(a0))]
            wheel.add(kit.extrude(p[::-1], (0, 1, 0), (0, 0, 1), (0, 0, 0), side - 0.05, side + 0.05))
        for i in range(paddles):
            wheel.add(box(side - 0.05, side + 0.05, -0.06, 0.06, 0.25, R - 0.1).moved(Rx(360.0 * i / paddles)))
    for i in range(paddles):
        a = 360.0 * i / paddles + 15
        wheel.add(box(-half - 0.05, half + 0.05, -0.03, 0.03, R - 0.62, R + 0.12).moved(Rx(a)))
    wheel.add(kit.cylinder(0, 0, 0.32, 0.32, -half - 0.08, half + 0.08, 10).moved(Ry(90)))
    return wheel


def half_cylinder_x(r, x0, x1, zc, seg=8, yc=0.0):
    """The top half of a cylinder lying along x (radius r, its axis at height zc): its curve and its ends."""
    m = Mesh()
    pts = [(yc + r * math.cos(math.pi * i / seg), zc + r * math.sin(math.pi * i / seg)) for i in range(seg + 1)]
    for (ya, za), (yb, zb) in zip(pts, pts[1:]):
        m.poly([(x0, yb, zb), (x1, yb, zb), (x1, ya, za), (x0, ya, za)])
    m.poly([(x1, y, z) for y, z in reversed(pts)])
    m.poly([(x0, y, z) for y, z in pts])
    return m


def hoop(r, zc, w=0.015, seg=8, x=0.0, y=0.0):
    """A handle: half a ring of little boxes, radius r, standing in the x-z plane over (x, y) at height zc."""
    m = Mesh()
    for i in range(seg):
        a0, a1 = math.pi * i / seg, math.pi * (i + 1) / seg
        p0 = (r * math.cos(a0), zc + r * math.sin(a0))
        p1 = (r * math.cos(a1), zc + r * math.sin(a1))
        m.add(cbox(x + (p0[0] + p1[0]) / 2, y, (p0[1] + p1[1]) / 2, abs(p1[0] - p0[0]) + w, w,
                   abs(p1[1] - p0[1]) + w))
    return m


def leaf(L, w=0.06, t=0.005):
    """A flat leaf L long, pointing up its own z from the origin."""
    return kit.extrude([(0.0, 0.0), (w, L * 0.4), (0.0, L), (-w, L * 0.4)], (1, 0, 0), (0, 0, 1), (0, 0, 0), -t, t)


def tuft(b, parts, z, n, L=(0.3, 0.5), tilt=(20, 55), w=0.06, seed=3, x=0.0, y=0.0, droop=False):
    """`n` leaves round (x, y) at height z, every other one of each of `parts`."""
    rnd = np.random.RandomState(seed)
    for k in range(n):
        a = 360.0 * k / n + rnd.uniform(-15, 15)
        t = rnd.uniform(*tilt)
        ln = rnd.uniform(*L)
        M = T(x, y, z) @ Rz(a) @ Rx(-t if not droop else -(180 - t))
        b.add(parts[k % len(parts)], leaf(ln, w).moved(M))


def flowers(b, part, centre, z, n, spread, seed=5, r=0.03):
    """Little blooms (a squat cone each) scattered round (x, y) at about height z."""
    rnd = np.random.RandomState(seed)
    for _ in range(n):
        a, d = rnd.uniform(0, 2 * math.pi), rnd.uniform(0, spread)
        b.add(part, kit.cone(centre[0] + d * math.cos(a), centre[1] + d * math.sin(a), r,
                             z + rnd.uniform(-0.04, 0.06), r * 0.9, seg=5))


def pot_shape(b, part, prof, seg=12, rim=None):
    """A pot turned from `prof`, [(z, r), ...] bottom up; `rim`: (part, z0, z1, r) a band round its lip."""
    for (z0, r0), (z1, r1) in zip(prof, prof[1:]):
        b.add(part, kit.cylinder(0, 0, r0, r1, z0, z1, seg=seg, top=False, bottom=z0 == prof[0][0]))
    if rim is not None:
        p, z0, z1, r = rim
        b.add(p, kit.cylinder(0, 0, r, r, z0, z1, seg=seg, top=False, bottom=False))


@register
class Waterwheel(Building):
    key, label = "waterwheel", "Water wheel"
    interior = False
    mesh_only = True
    anim_frames, anim_degrees, anim_speed = 8, 30.0, 24.0

    def build(self):
        self.part("wheel", "Wheel", "#6e4c30", "timber")
        self.part("frame", "Frame", "#5a3a22", "timber")
        self.part("stone", "Piers", "#8e8880", "fieldstone")
        R = 2.15
        c = np.array([0.0, 0.0, R + 0.25])
        # two stone piers with the axle's bearings on them
        for x in (-0.95, 0.95):
            self.add("stone", box(x - 0.25, x + 0.25, -0.5, 0.5, -0.3, c[2] - 0.12))
            self.add("frame", box(x - 0.3, x + 0.3, -0.18, 0.18, c[2] - 0.12, c[2] + 0.08))
        self.add("frame", kit.cylinder(0, 0, 0.12, 0.12, -1.25, 1.25, 8).moved(T(*c) @ Ry(90)))
        self.add_anim("wheel", water_wheel(R), T(*c))
        self.anim_pivot = (c, "x")
        self.footprint = [["box", 0, 0, 2.4, 2 * R]]


@register
class StorageChest(Furniture):
    key, label = "storage_chest", "Chest (keeps things)"
    mesh_only = True

    def build(self):
        self.part("wood", "Wood", "#8a5a30", "boards")
        self.part("bands", "Iron bands", "#4a4a50", "metal")
        self.part("lock", "Lock", "#c8a050", "metal")
        W, D, H = 0.9, 0.55, 0.5
        self.add("wood", box(-W / 2, W / 2, -D / 2, D / 2, 0.0, H))
        self.add("wood", half_cylinder_x(D / 2, -W / 2, W / 2, H))                         # its rounded lid
        for x in (-W / 2 + 0.12, W / 2 - 0.12):
            self.add("bands", box(x - 0.035, x + 0.035, -D / 2 - 0.012, D / 2 + 0.012, 0.0, H))
            self.add("bands", half_cylinder_x(D / 2 + 0.012, x - 0.035, x + 0.035, H))
        self.add("lock", box(-0.06, 0.06, -D / 2 - 0.03, -D / 2, H - 0.12, H + 0.04))
        self.footprint = [["box", 0, 0, W, D]]


# ---------------------------------------------------------------- household furniture

@register
class SideTable(Furniture):
    key, label = "side_table", "Side table"
    mesh_only = True

    def build(self):
        self.part("top", "Top", "#8a5a34", "boards")
        self.part("legs", "Legs", "#6a4026", "timber")
        self.add("top", kit.cylinder(0, 0, 0.3, 0.3, 0.6, 0.64, seg=16))
        self.add("legs", kit.cylinder(0, 0, 0.04, 0.035, 0.08, 0.6, seg=8))
        for a in (90, 210, 330):
            self.add("legs", box(0, 0.24, -0.025, 0.025, 0.0, 0.08).moved(Rz(a)))
        self.footprint = [["circle", 0, 0, 0.3]]


@register
class Nightstand(Furniture):
    key, label = "nightstand", "Nightstand"
    mesh_only = True

    def build(self):
        self.part("wood", "Wood", "#7a4c2c", "boards")
        self.part("fronts", "Drawers", "#8a5a34", "timber")
        self.part("knobs", "Knobs", "#c8a050", "metal")
        W, D, H = 0.5, 0.42, 0.62
        self.add("wood", box(-W / 2, W / 2, -D / 2 + 0.02, D / 2, 0.1, H))
        self.add("wood", box(-W / 2 - 0.02, W / 2 + 0.02, -D / 2, D / 2 + 0.01, H, H + 0.03))
        self.add("wood", legs((-W / 2 + 0.04, W / 2 - 0.04), (-D / 2 + 0.06, D / 2 - 0.04), 0.1, 0.05))
        for z0, z1 in ((0.14, 0.36), (0.39, H - 0.04)):
            self.add("fronts", box(-W / 2 + 0.03, W / 2 - 0.03, -D / 2, -D / 2 + 0.02, z0, z1))
            self.add("knobs", cbox(0, -D / 2 - 0.015, (z0 + z1) / 2, 0.04, 0.03, 0.04))
        self.footprint = [["box", 0, 0, W, D]]


@register
class Armchair(Furniture):
    key, label = "armchair", "Armchair"
    mesh_only = True

    def build(self):
        self.part("frame", "Frame", "#6a4026", "timber")
        self.part("cloth", "Upholstery", "#7a3a4a", "woven")
        W, D = 0.86, 0.82
        self.add("frame", legs((-W / 2 + 0.06, W / 2 - 0.06), (-D / 2 + 0.06, D / 2 - 0.06), 0.14, 0.07))
        self.add("cloth", box(-W / 2, W / 2, -D / 2, D / 2, 0.14, 0.42))                     # the base
        self.add("cloth", box(-W / 2 + 0.14, W / 2 - 0.14, -D / 2 + 0.02, D / 2 - 0.16, 0.42, 0.5))   # cushion
        self.add("cloth", box(-W / 2, W / 2, D / 2 - 0.18, D / 2, 0.42, 1.05))               # the back
        for x0, x1 in ((-W / 2, -W / 2 + 0.14), (W / 2 - 0.14, W / 2)):                     # the arms
            self.add("cloth", box(x0, x1, -D / 2, D / 2 - 0.18, 0.42, 0.66))
            self.add("frame", box(x0 - 0.01, x1 + 0.01, -D / 2 - 0.01, D / 2 - 0.18, 0.66, 0.69))
        self.footprint = [["box", 0, 0, W, D]]


@register
class Settee(Furniture):
    key, label = "settee", "Settee"
    mesh_only = True

    def build(self):
        self.part("frame", "Frame", "#5a3220", "timber")
        self.part("cloth", "Upholstery", "#3a5a4a", "woven")
        self.part("cushions", "Cushions", "#c8b088", "woven")
        W, D = 1.8, 0.82
        self.add("frame", legs((-W / 2 + 0.07, W / 2 - 0.07), (-D / 2 + 0.06, D / 2 - 0.06), 0.14, 0.07))
        self.add("cloth", box(-W / 2, W / 2, -D / 2, D / 2, 0.14, 0.42))
        self.add("cloth", box(-W / 2, W / 2, D / 2 - 0.18, D / 2, 0.42, 0.95))
        for x0, x1 in ((-W / 2, -W / 2 + 0.14), (W / 2 - 0.14, W / 2)):
            self.add("cloth", box(x0, x1, -D / 2, D / 2 - 0.18, 0.42, 0.64))
        for x0, x1 in ((-W / 2 + 0.15, -0.01), (0.01, W / 2 - 0.15)):
            self.add("cushions", box(x0, x1, -D / 2 + 0.02, D / 2 - 0.19, 0.42, 0.5))
            self.add("cushions", box(x0 + 0.08, x1 - 0.08, D / 2 - 0.3, D / 2 - 0.18, 0.5, 0.82))
        self.footprint = [["box", 0, 0, W, D]]


@register
class RockingChair(Furniture):
    key, label = "rocking_chair", "Rocking chair"
    mesh_only = True

    def build(self):
        self.part("wood", "Wood", "#7a4c2c", "timber")
        self.part("seat", "Seat", "#9a6a3a", "boards")
        S = 0.5
        for x in (-S / 2 + 0.03, S / 2 - 0.03):                         # the rockers, a curve of boxes
            for i in range(8):
                y0, y1 = -0.5 + i * 0.125, -0.5 + (i + 1) * 0.125
                z = 0.03 + 0.12 * ((y0 + y1) / 2) ** 2 * 4
                self.add("wood", box(x - 0.025, x + 0.025, y0, y1, z - 0.03, z + 0.03))
            self.add("wood", cbox(x, -S / 2 + 0.05, 0.25, 0.045, 0.045, 0.42))
            self.add("wood", cbox(x, S / 2 - 0.05, 0.6, 0.045, 0.045, 1.12))
        self.add("seat", box(-S / 2, S / 2, -S / 2, S / 2, 0.42, 0.47))
        for x in (-0.15, -0.05, 0.05, 0.15):                            # the spindles of its back
            self.add("wood", cbox(x, S / 2 - 0.05, 0.8, 0.025, 0.025, 0.66))
        self.add("wood", box(-S / 2 + 0.02, S / 2 - 0.02, S / 2 - 0.08, S / 2 - 0.02, 1.1, 1.16))
        self.footprint = [["box", 0, 0, S, 0.9]]


@register
class Footstool(Furniture):
    key, label = "footstool", "Footstool"
    mesh_only = True

    def build(self):
        self.part("wood", "Wood", "#6a4026", "timber")
        self.part("cloth", "Cushion", "#8a3a3a", "woven")
        W, D = 0.5, 0.36
        self.add("wood", legs((-W / 2 + 0.04, W / 2 - 0.04), (-D / 2 + 0.04, D / 2 - 0.04), 0.2, 0.045))
        self.add("cloth", box(-W / 2, W / 2, -D / 2, D / 2, 0.2, 0.33))
        self.footprint = [["box", 0, 0, W, D]]


@register
class Dresser(Furniture):
    key, label = "dresser", "Chest of drawers"
    mesh_only = True

    def build(self):
        self.part("wood", "Wood", "#6a4026", "boards")
        self.part("fronts", "Drawers", "#7a4c2c", "timber")
        self.part("knobs", "Knobs", "#c8a050", "metal")
        W, D, H = 1.1, 0.5, 1.1
        self.add("wood", box(-W / 2, W / 2, -D / 2 + 0.02, D / 2, 0.08, H))
        self.add("wood", box(-W / 2 - 0.03, W / 2 + 0.03, -D / 2 - 0.01, D / 2 + 0.02, H, H + 0.04))
        self.add("wood", legs((-W / 2 + 0.05, W / 2 - 0.05), (-D / 2 + 0.07, D / 2 - 0.05), 0.08, 0.07))
        rows = [(0.12, 0.36), (0.39, 0.62), (0.65, 0.86), (0.89, H - 0.04)]
        for i, (z0, z1) in enumerate(rows):
            halves = ((-W / 2 + 0.03, -0.01), (0.01, W / 2 - 0.03)) if i == 3 else ((-W / 2 + 0.03, W / 2 - 0.03),)
            for x0, x1 in halves:
                self.add("fronts", box(x0, x1, -D / 2, -D / 2 + 0.02, z0, z1))
                for x in ((x0 + x1) / 2,) if i == 3 else (x0 + 0.2, x1 - 0.2):
                    self.add("knobs", cbox(x, -D / 2 - 0.015, (z0 + z1) / 2, 0.05, 0.03, 0.03))
        self.footprint = [["box", 0, 0, W, D]]


@register
class Desk(Furniture):
    key, label = "desk", "Writing desk"
    mesh_only = True

    def build(self):
        self.part("wood", "Wood", "#7a4c2c", "boards")
        self.part("fronts", "Drawers", "#8a5a34", "timber")
        self.part("paper", "Paper", "#efe6cc", "smooth")
        self.part("ink", "Ink and quill", "#2a2a40", "smooth")
        W, D, H = 1.3, 0.65, 0.76
        self.add("wood", box(-W / 2, W / 2, -D / 2, D / 2, H - 0.05, H))
        self.add("wood", box(W / 2 - 0.45, W / 2 - 0.02, -D / 2 + 0.02, D / 2 - 0.02, 0.0, H - 0.05))   # drawers
        self.add("wood", legs((-W / 2 + 0.05,), (-D / 2 + 0.05, D / 2 - 0.05), H - 0.05, 0.06))
        for z0, z1 in ((0.05, 0.3), (0.33, 0.5), (0.53, H - 0.08)):
            self.add("fronts", box(W / 2 - 0.43, W / 2 - 0.04, -D / 2, -D / 2 + 0.02, z0, z1))
        self.add("paper", box(-0.3, 0.05, -0.2, 0.1, H, H + 0.006).moved(Rz(8)))
        self.add("ink", kit.cylinder(0.25, 0.12, 0.035, 0.03, H, H + 0.07, seg=8))
        self.add("ink", box(-0.008, 0.008, -0.005, 0.005, 0.0, 0.22).moved(T(0.25, 0.12, H + 0.06) @ Ry(18)))
        self.footprint = [["box", 0, 0, W, D]]


@register
class TallShelves(Furniture):
    key, label = "tall_shelves", "Tall shelves"
    mesh_only = True

    def build(self):
        self.part("wood", "Wood", "#7a5030", "boards")
        self.part("jars", "Jars", "#6e8a9a", "smooth")
        self.part("crates", "Boxes", "#a07040", "boards")
        W, D, H, t = 1.2, 0.4, 1.9, 0.04
        for x in (-W / 2, W / 2 - t):
            self.add("wood", box(x, x + t, -D / 2, D / 2, 0, H))
        shelves = [0.1, 0.55, 1.0, 1.45, H - t]
        for z in shelves:
            self.add("wood", box(-W / 2 + t, W / 2 - t, -D / 2, D / 2, z - t, z))
        rnd = np.random.RandomState(11)
        for z in shelves[:-1]:
            x = -W / 2 + 0.1
            while x < W / 2 - 0.2:
                if rnd.rand() < 0.45:
                    r = rnd.uniform(0.05, 0.08)
                    self.add("jars", kit.cylinder(x + r, 0, r, r, z, z + rnd.uniform(0.14, 0.26), seg=8))
                    x += 2 * r + 0.04
                else:
                    w = rnd.uniform(0.2, 0.3)
                    self.add("crates", box(x, x + w, -D / 2 + 0.04, D / 2 - 0.04, z, z + rnd.uniform(0.16, 0.3)))
                    x += w + 0.04
        self.footprint = [["box", 0, 0, W, D]]


@register
class WallShelf(Furniture):
    key, label = "wall_shelf", "Shelf (on a wall)"
    mesh_only = True

    def build(self):
        self.part("wood", "Wood", "#7a5030", "boards")
        self.part("jars", "Jars", "#b0643c", "smooth")
        self.part("books", "Books", "#3a5a7a", "smooth")
        W, z = 1.0, 1.5
        self.add("wood", box(-W / 2, W / 2, -0.24, 0.0, z, z + 0.04))
        for x in (-W / 2 + 0.1, W / 2 - 0.1):
            self.add("wood", box(x - 0.02, x + 0.02, -0.2, 0.0, z - 0.18, z))                 # its brackets
        for i, x in enumerate((-0.38, -0.28, -0.16)):
            self.add("jars", kit.cylinder(x, -0.12, 0.045, 0.04, z + 0.04, z + 0.18 + 0.03 * i, seg=8))
        x = 0.05
        for w, h in ((0.05, 0.24), (0.06, 0.26), (0.04, 0.22), (0.07, 0.25), (0.05, 0.2)):
            self.add("books", box(x, x + w, -0.2, -0.03, z + 0.04, z + 0.04 + h))
            x += w + 0.005


@register
class CoatRack(Furniture):
    key, label = "coat_rack", "Coat rack"
    mesh_only = True

    def build(self):
        self.part("wood", "Wood", "#6a4026", "timber")
        self.part("cloak", "Cloak", "#4a5a7a", "woven")
        self.add("wood", kit.cylinder(0, 0, 0.03, 0.025, 0.0, 1.8, seg=8))
        for a in (0, 120, 240):
            self.add("wood", box(0, 0.28, -0.02, 0.02, 0.0, 0.04).moved(Rz(a + 30)))
            self.add("wood", box(0, 0.16, -0.012, 0.012, 0.0, 0.03).moved(T(0, 0, 1.62) @ Rz(a) @ Ry(-25)))
        # a cloak hung on one peg
        self.add("cloak", kit.cylinder(0.12, 0, 0.06, 0.2, 0.75, 1.62, seg=8))
        self.footprint = [["circle", 0, 0, 0.25]]


# ---------------------------------------------------------------- the kitchen and the bathroom

class Kitchen(Furniture):
    mesh_only = True
    shelf = "kitchen"


@register
class Stove(Kitchen):
    key, label = "stove", "Iron stove"

    def build(self):
        self.part("iron", "Iron", "#3a3a40", "metal")
        self.part("brass", "Brass", "#c8a050", "metal")
        self.part("fire", "Fire", "#ff8a30", "smooth", glow="always")
        W, D, H = 1.0, 0.6, 0.85
        self.add("iron", box(-W / 2, W / 2, -D / 2, D / 2, 0.12, H))
        self.add("iron", legs((-W / 2 + 0.06, W / 2 - 0.06), (-D / 2 + 0.06, D / 2 - 0.06), 0.12, 0.06))
        self.add("iron", box(-W / 2 - 0.02, W / 2 + 0.02, -D / 2 - 0.02, D / 2 + 0.02, H, H + 0.04))
        for x in (-0.22, 0.22):                                          # the hob's rings
            self.add("brass", kit.cylinder(x, -0.05, 0.13, 0.13, H + 0.04, H + 0.055, seg=12))
        self.add("fire", box(-0.32, -0.02, -D / 2 - 0.01, -D / 2, 0.25, 0.5))            # the firebox's glow
        self.add("brass", box(0.06, 0.4, -D / 2 - 0.02, -D / 2, 0.22, 0.6))               # the oven door
        self.add("brass", box(-W / 2, W / 2, -D / 2 - 0.05, -D / 2 - 0.03, H - 0.1, H - 0.07))   # a rail
        self.add("iron", kit.cylinder(0.3, D / 2 - 0.12, 0.08, 0.08, H + 0.04, 2.4, seg=8))      # its pipe
        self.footprint = [["box", 0, 0, W, D]]


@register
class BreadOven(Kitchen):
    key, label = "bread_oven", "Bread oven"

    def build(self):
        self.part("brick", "Brick", "#9a4a36", "brick")
        self.part("stone", "Hearth", "#8e8a82", "stone_blocks")
        self.part("fire", "Fire", "#ff8a30", "smooth", glow="always")
        W, D = 1.4, 1.3
        self.add("stone", box(-W / 2, W / 2, -D / 2, D / 2, 0.0, 0.8))
        dome = Mesh()
        for i in range(6):                                               # a dome, ring on ring
            z0, z1 = 0.8 + i * 0.1, 0.8 + (i + 1) * 0.1
            r0 = 0.6 * math.cos(math.asin(min(1, i / 6)))
            r1 = 0.6 * math.cos(math.asin(min(1, (i + 1) / 6))) + 0.02
            dome.add(kit.cylinder(0, 0.05, r0, r1, z0, z1, seg=14, top=i == 5, bottom=False))
        self.add("brick", dome)
        self.add("brick", box(-0.3, 0.3, -D / 2, -D / 2 + 0.15, 0.8, 1.15))              # the mouth's arch
        self.add("fire", box(-0.18, 0.18, -D / 2 - 0.01, -D / 2, 0.85, 1.05))
        self.add("brick", kit.cylinder(0, 0.3, 0.12, 0.12, 1.3, 1.75, seg=8))              # its flue
        self.footprint = [["box", 0, 0, W, D]]


@register
class KitchenSink(Kitchen):
    key, label = "kitchen_sink", "Sink and pump"

    def build(self):
        self.part("wood", "Cupboard", "#7a5030", "boards")
        self.part("stone", "Basin", "#b8b0a0", "stone_blocks")
        self.part("iron", "Pump", "#3a4a3a", "metal")
        self.part("water", "Water", "#5a8ab0", "smooth")
        W, D, H = 1.1, 0.6, 0.85
        self.add("wood", box(-W / 2, W / 2, -D / 2 + 0.02, D / 2, 0.0, H - 0.18))
        self.add("stone", box(-W / 2 - 0.02, W / 2 + 0.02, -D / 2, D / 2, H - 0.18, H))
        self.add("water", box(-W / 2 + 0.12, W / 2 - 0.12, -D / 2 + 0.1, D / 2 - 0.1, H - 0.06, H - 0.05))
        self.add("iron", kit.cylinder(0.3, D / 2 - 0.1, 0.06, 0.06, H, H + 0.55, seg=8))           # the pump
        self.add("iron", box(0.27, 0.33, D / 2 - 0.35, D / 2 - 0.1, H + 0.36, H + 0.42))           # its spout
        self.add("iron", box(0.28, 0.32, D / 2 - 0.1, D / 2 + 0.25, H + 0.5, H + 0.54).moved(
            T(0.3, D / 2 - 0.1, H + 0.52) @ Rx(-25) @ T(-0.3, -(D / 2 - 0.1), -(H + 0.52))))   # its handle
        self.footprint = [["box", 0, 0, W, D]]


@register
class PrepTable(Kitchen):
    key, label = "prep_table", "Butcher's block"

    def build(self):
        self.part("wood", "Block", "#a07040", "boards")
        self.part("legs", "Legs", "#6a4026", "timber")
        self.part("steel", "Knives", "#b8c0c5", "metal")
        self.part("food", "Food", "#c8503a", "smooth")
        W, D, H = 1.2, 0.7, 0.86
        self.add("wood", box(-W / 2, W / 2, -D / 2, D / 2, H - 0.14, H))
        self.add("legs", legs((-W / 2 + 0.08, W / 2 - 0.08), (-D / 2 + 0.08, D / 2 - 0.08), H - 0.14, 0.09))
        self.add("legs", box(-W / 2 + 0.08, W / 2 - 0.08, -D / 2 + 0.08, D / 2 - 0.08, 0.12, 0.16))   # a shelf
        for x in (-0.4, -0.3, -0.2):
            self.add("steel", box(x, x + 0.04, D / 2 - 0.02, D / 2, H - 0.3, H - 0.05))
        self.add("food", kit.cylinder(0.2, 0, 0.12, 0.1, H, H + 0.08, seg=8))           # a joint of meat
        self.add("food", kit.cylinder(-0.05, -0.12, 0.06, 0.06, H, H + 0.06, seg=8))
        self.footprint = [["box", 0, 0, W, D]]


@register
class PotRack(Kitchen):
    key, label = "pot_rack", "Pots and pans (on a wall)"

    def build(self):
        self.part("wood", "Rail", "#6a4026", "timber")
        self.part("copper", "Pots", "#b8703a", "metal")
        self.part("iron", "Pans", "#3a3a40", "metal")
        z = 1.75
        self.add("wood", box(-0.6, 0.6, -0.06, 0.0, z, z + 0.08))
        for i, x in enumerate((-0.45, -0.15, 0.15, 0.45)):
            self.add("wood", box(x - 0.01, x + 0.01, -0.06, -0.04, z - 0.12, z))
            if i % 2 == 0:
                self.add("copper", kit.cylinder(x, -0.16, 0.12, 0.11, z - 0.42, z - 0.16, seg=10))
            else:
                self.add("iron", kit.cylinder(0, 0, 0.13, 0.13, -0.02, 0.02, seg=10).moved(
                    T(x, -0.07, z - 0.3) @ Rx(90)))
                self.add("iron", box(x - 0.015, x + 0.015, -0.08, -0.06, z - 0.17, z - 0.12))


@register
class PantryShelf(Kitchen):
    key, label = "pantry_shelf", "Pantry shelves"

    def build(self):
        self.part("wood", "Wood", "#7a5030", "boards")
        self.part("jars", "Jars", "#c8a060", "smooth")
        self.part("sacks", "Sacks", "#c8b088", "woven")
        self.part("food", "Food", "#a83a2a", "smooth")
        W, D, H, t = 1.3, 0.45, 1.8, 0.04
        for x in (-W / 2, W / 2 - t):
            self.add("wood", box(x, x + t, -D / 2, D / 2, 0, H))
        for z in (0.35, 0.8, 1.25, H - t):
            self.add("wood", box(-W / 2 + t, W / 2 - t, -D / 2, D / 2, z - t, z))
        for x in (-0.38, 0.0, 0.38):                                     # sacks of flour on the floor
            self.add("sacks", kit.cylinder(x, 0, 0.16, 0.12, 0.0, 0.3, seg=8))
        rnd = np.random.RandomState(13)
        for z in (0.35, 0.8, 1.25):
            for k in range(6):
                x = -W / 2 + 0.12 + k * 0.2
                if rnd.rand() < 0.7:
                    self.add("jars", kit.cylinder(x, 0, 0.06, 0.06, z, z + rnd.uniform(0.15, 0.25), seg=8))
                else:
                    self.add("food", kit.cylinder(x, 0, 0.07, 0.05, z, z + 0.1, seg=8))
        self.footprint = [["box", 0, 0, W, D]]


@register
class DishRack(Kitchen):
    key, label = "dish_rack", "Plate rack (on a wall)"

    def build(self):
        self.part("wood", "Wood", "#7a5030", "timber")
        self.part("plates", "Plates", "#e8e0d0", "smooth")
        self.part("cups", "Cups", "#5a7aa0", "smooth")
        z = 1.3
        self.add("wood", box(-0.5, 0.5, -0.18, 0.0, z, z + 0.03))
        self.add("wood", box(-0.5, 0.5, -0.18, 0.0, z + 0.4, z + 0.43))
        for x in (-0.5, 0.47):
            self.add("wood", box(x, x + 0.03, -0.18, 0.0, z, z + 0.43))
        for x in np.linspace(-0.4, 0.4, 7):
            self.add("plates", kit.cylinder(0, 0, 0.13, 0.13, -0.01, 0.01, seg=12).moved(
                T(x, -0.1, z + 0.17) @ Ry(90) @ Rx(0)).moved(T(0, 0, 0)))
        for x in (-0.35, -0.15, 0.05, 0.25):
            self.add("cups", kit.cylinder(x, -0.09, 0.04, 0.035, z + 0.43, z + 0.52, seg=8))


@register
class Bathtub(Kitchen):
    key, label = "bathtub", "Bathtub"

    def build(self):
        self.part("tub", "Tub", "#e8e0d0", "smooth")
        self.part("feet", "Feet", "#c8a050", "metal")
        self.part("water", "Water", "#7aaad0", "smooth")
        W, D = 1.6, 0.75
        prof = [(0.12, 0.85), (0.2, 0.95), (0.55, 1.0), (0.6, 1.02)]
        for (z0, s0), (z1, s1) in zip(prof, prof[1:]):
            m = kit.cylinder(0, 0, 0.5 * s0, 0.5 * s1, z0, z1, seg=16, top=False, bottom=z0 == 0.12)
            self.add("tub", m.moved(np.diag([W, D, 1, 1])))
        self.add("water", kit.cylinder(0, 0, 0.47, 0.47, 0.44, 0.45, seg=16).moved(np.diag([W, D, 1, 1])))
        for x in (-W / 2 + 0.2, W / 2 - 0.2):
            for y in (-D / 2 + 0.12, D / 2 - 0.12):
                self.add("feet", kit.cylinder(x, y, 0.04, 0.06, 0.0, 0.14, seg=6))
        self.footprint = [["box", 0, 0, W, D]]


@register
class Washstand(Kitchen):
    key, label = "washstand", "Washstand"

    def build(self):
        self.part("wood", "Wood", "#7a4c2c", "boards")
        self.part("china", "Basin and jug", "#e8e0d0", "smooth")
        self.part("towel", "Towel", "#c8d0e0", "woven")
        W, D, H = 0.8, 0.45, 0.8
        self.add("wood", box(-W / 2, W / 2, -D / 2, D / 2, H - 0.04, H))
        self.add("wood", legs((-W / 2 + 0.04, W / 2 - 0.04), (-D / 2 + 0.04, D / 2 - 0.04), H - 0.04, 0.05))
        self.add("wood", box(-W / 2 + 0.04, W / 2 - 0.04, -D / 2 + 0.04, D / 2 - 0.04, 0.15, 0.18))
        self.add("wood", box(-W / 2, W / 2, D / 2 - 0.03, D / 2, H, H + 0.25))                # a splashback
        self.add("china", kit.cylinder(-0.1, 0, 0.12, 0.2, H, H + 0.1, seg=12, top=False))
        self.add("china", kit.cylinder(0.25, 0.02, 0.07, 0.05, H, H + 0.24, seg=10))
        self.add("towel", box(-W / 2 - 0.03, -W / 2, -0.15, 0.15, H - 0.35, H - 0.02))
        self.footprint = [["box", 0, 0, W, D]]


@register
class Privy(Kitchen):
    key, label = "privy", "Privy seat"

    def build(self):
        self.part("wood", "Wood", "#8a5a34", "boards")
        self.part("lid", "Lid", "#6a4026", "boards")
        W, D, H = 0.7, 0.6, 0.45
        self.add("wood", box(-W / 2, W / 2, -D / 2, D / 2, 0, H))
        self.add("lid", kit.cylinder(0, -0.04, 0.17, 0.17, H, H + 0.03, seg=12))
        self.add("wood", box(-W / 2, W / 2, D / 2 - 0.12, D / 2, H, 1.0))                     # a cistern box
        self.footprint = [["box", 0, 0, W, D]]


@register
class TowelRack(Kitchen):
    key, label = "towel_rack", "Towel rail"

    def build(self):
        self.part("wood", "Wood", "#7a4c2c", "timber")
        self.part("towel", "Towels", "#c84a4a", "woven")
        W = 0.7
        for x in (-W / 2, W / 2):
            self.add("wood", box(x - 0.025, x + 0.025, -0.15, 0.15, 0.0, 0.03))
            self.add("wood", cbox(x, 0, 0.45, 0.04, 0.04, 0.9))
        for z in (0.55, 0.85):
            self.add("wood", kit.cylinder(0, 0, 0.018, 0.018, -W / 2, W / 2, seg=6).moved(T(0, 0, z) @ Ry(90)))
        self.add("towel", box(-0.25, 0.25, -0.02, 0.02, 0.4, 0.86))
        self.footprint = [["box", 0, 0, W, 0.3]]


@register
class Mirror(Kitchen):
    key, label = "mirror", "Mirror (on a wall)"

    def build(self):
        self.part("frame", "Frame", "#c8a050", "metal")
        self.part("glass", "Glass", "#c8dce8", "smooth", glow=False)
        z = 1.25
        self.add("frame", kit.cylinder(0, 0, 0.3, 0.3, 0, 0.04, seg=16).moved(T(0, 0, z + 0.4) @ Rx(90)
                                                                            @ np.diag([1, 1.4, 1, 1])))
        self.add("glass", kit.cylinder(0, 0, 0.25, 0.25, 0, 0.01, seg=16).moved(T(0, -0.045, z + 0.4) @ Rx(90)
                                                                              @ np.diag([1, 1.4, 1, 1])))


# ---------------------------------------------------------------- on the walls, and to show things off

class Decor(Furniture):
    mesh_only = True
    shelf = "decor"


def mounted_head(b, z, snout, horns):
    """A plaque on the wall and a beast's head out of it: `snout` (length, width, height), `horns` a list of
    (side) pieces made by the caller."""
    b.add("plaque", kit.cylinder(0, 0, 0.22, 0.22, 0, 0.04, seg=10).moved(T(0, 0, z) @ Rx(90)
                                                                          @ np.diag([1, 1.3, 1, 1])))
    L, w, h = snout
    b.add("fur", cbox(0, -0.2, z, w * 1.5, 0.3, h * 1.6))                                 # neck and head
    b.add("fur", cbox(0, -0.35 - L / 2, z - 0.04, w, L, h))                              # its snout
    b.add("dark", cbox(0, -0.36 - L, z - 0.04, w * 0.7, 0.03, h * 0.6))                   # its nose
    for sx in (-1, 1):
        b.add("dark", cbox(sx * w * 0.55, -0.3, z + h * 0.35, 0.03, 0.03, 0.03))         # its eyes


@register
class DeerHead(Decor):
    key, label = "deer_head", "Mounted deer head"

    def build(self):
        self.part("plaque", "Plaque", "#6a4026", "boards")
        self.part("fur", "Fur", "#9a6a3a", "smooth")
        self.part("dark", "Eyes and nose", "#2a2420", "smooth")
        self.part("antlers", "Antlers", "#e0d0b0", "smooth")
        z = 2.0
        mounted_head(self, z, (0.22, 0.14, 0.14), [])
        for sx in (-1, 1):
            self.add("fur", leaf(0.14, 0.05).moved(T(sx * 0.12, -0.25, z + 0.1) @ Ry(sx * 70)))       # its ears
            base = T(sx * 0.07, -0.25, z + 0.16)
            self.add("antlers", box(-0.015, 0.015, -0.015, 0.015, 0, 0.32).moved(base @ Ry(sx * 30)))
            for k, (zz, a) in enumerate(((0.12, 60), (0.22, 50), (0.3, 35))):
                self.add("antlers", box(-0.012, 0.012, -0.012, 0.012, 0, 0.14).moved(
                    base @ Ry(sx * 30) @ T(0, 0, zz) @ Ry(sx * a) @ Rx(-20 if k == 0 else 0)))


@register
class BoarHead(Decor):
    key, label = "boar_head", "Mounted boar head"

    def build(self):
        self.part("plaque", "Plaque", "#6a4026", "boards")
        self.part("fur", "Bristles", "#4a3a30", "smooth")
        self.part("dark", "Eyes and snout", "#2a2420", "smooth")
        self.part("tusks", "Tusks", "#efe6cc", "smooth")
        z = 1.9
        mounted_head(self, z, (0.24, 0.2, 0.18), [])
        for sx in (-1, 1):
            self.add("tusks", cone_at(sx * 0.08, -0.52, z - 0.08, 0.025, 0.12, (0, 0, 1)))
            self.add("fur", leaf(0.12, 0.05).moved(T(sx * 0.13, -0.22, z + 0.14) @ Ry(sx * 40)))


@register
class BearHead(Decor):
    key, label = "bear_head", "Mounted bear head"

    def build(self):
        self.part("plaque", "Plaque", "#6a4026", "boards")
        self.part("fur", "Fur", "#5a3a26", "smooth")
        self.part("dark", "Eyes and nose", "#1a1614", "smooth")
        self.part("teeth", "Teeth", "#efe6cc", "smooth")
        z = 1.9
        mounted_head(self, z, (0.2, 0.2, 0.16), [])
        self.add("fur", cbox(0, -0.25, z + 0.04, 0.4, 0.28, 0.36))
        for sx in (-1, 1):
            self.add("fur", kit.cylinder(0, 0, 0.06, 0.06, 0, 0.04, seg=8).moved(T(sx * 0.17, -0.22, z + 0.24)
                                                                                 @ Rx(90)))
            self.add("teeth", cone_at(sx * 0.05, -0.53, z - 0.1, 0.012, 0.05, (0, 0, -1)))


def cone_at(x, y, z, r, h, up, seg=6):
    """A little cone at (x, y, z), pointing along `up` ((0, 0, 1) up, (0, 0, -1) down)."""
    m = kit.cone(0, 0, r, 0, h, seg=seg)
    if up[2] < 0:
        m = m.moved(Rx(180))
    return m.moved(T(x, y, z))


@register
class CrossedSwords(Decor):
    key, label = "crossed_swords", "Shield and swords (on a wall)"

    def build(self):
        self.part("shield", "Shield", "#8a2a2a", "boards")
        self.part("rim", "Rim and boss", "#b0a080", "metal")
        self.part("steel", "Blades", "#c8d0d8", "metal")
        self.part("grips", "Hilts", "#5a3a22", "timber")
        z = 1.8
        for a in (40, -40):
            M = T(0, -0.08, z) @ Ry(a)
            self.add("steel", box(-0.03, 0.03, -0.01, 0.01, -0.55, 0.45).moved(M))
            self.add("grips", box(-0.11, 0.11, -0.02, 0.02, 0.45, 0.48).moved(M))
            self.add("grips", box(-0.02, 0.02, -0.02, 0.02, 0.48, 0.66).moved(M))
        self.add("shield", kit.cylinder(0, 0, 0.32, 0.32, 0, 0.04, seg=16).moved(T(0, -0.04, z) @ Rx(90)))
        self.add("rim", kit.cylinder(0, 0, 0.34, 0.34, 0, 0.03, seg=16).moved(T(0, -0.02, z) @ Rx(90)))
        self.add("rim", kit.cylinder(0, 0, 0.08, 0.06, 0, 0.05, seg=10).moved(T(0, -0.08, z) @ Rx(90)))


@register
class WeaponRack(Decor):
    key, label = "weapon_rack", "Weapon rack"
    shelf = "decor"

    def build(self):
        self.part("wood", "Wood", "#6a4026", "timber")
        self.part("pegs", "Pegs", "#4a4a50", "metal")
        W, D = 1.3, 0.4
        for x in (-W / 2, W / 2 - 0.06):
            self.add("wood", box(x, x + 0.06, -D / 2, D / 2, 0.0, 0.06))
            self.add("wood", box(x, x + 0.06, -0.03, 0.03, 0.0, 1.5))
        self.add("wood", box(-W / 2, W / 2, -0.04, 0.04, 1.42, 1.5))
        self.add("wood", box(-W / 2, W / 2, -D / 2 + 0.05, -D / 2 + 0.11, 0.06, 0.16))     # the rest at its foot
        for x in np.linspace(-0.45, 0.45, 4):
            self.add("pegs", box(x - 0.015, x + 0.015, -0.16, 0.0, 1.28, 1.31))
        self.footprint = [["box", 0, 0, W, D]]


@register
class ArmorStand(Decor):
    key, label = "armor_stand", "Armour stand"

    def build(self):
        self.part("wood", "Wood", "#6a4026", "timber")
        self.part("steel", "Armour", "#9aa0a8", "metal")
        self.part("cloth", "Cloth", "#7a2a2a", "woven")
        self.add("wood", box(-0.3, 0.3, -0.3, 0.3, 0.0, 0.06))
        self.add("wood", cbox(0, 0, 0.75, 0.06, 0.06, 1.4))
        self.add("wood", box(-0.32, 0.32, -0.03, 0.03, 1.36, 1.42))                        # its shoulders
        self.add("steel", kit.cylinder(0, 0, 0.2, 0.24, 0.85, 1.38, seg=10))               # a breastplate
        self.add("steel", kit.cylinder(0, 0, 0.12, 0.12, 1.45, 1.7, seg=10))               # a helm
        self.add("steel", kit.cone(0, 0, 0.12, 1.7, 0.12, seg=10))
        for sx in (-1, 1):
            self.add("steel", kit.cylinder(sx * 0.3, 0, 0.09, 0.08, 1.22, 1.42, seg=8))     # its pauldrons
        self.add("cloth", kit.cylinder(0, 0, 0.25, 0.3, 0.6, 0.86, seg=10, top=False))       # a skirt of mail
        self.footprint = [["circle", 0, 0, 0.32]]


@register
class Vase(Decor):
    key, label = "vase", "Vase of flowers"

    def build(self):
        self.part("china", "Vase", "#3a6a9a", "smooth")
        self.part("stems", "Stems", "#3a6a2a", "smooth")
        self.part("flowers", "Flowers", "#e85a7a", "smooth")
        pot_shape(self, "china", [(0, 0.07), (0.08, 0.11), (0.2, 0.09), (0.3, 0.05), (0.34, 0.065)])
        tuft(self, ("stems",), 0.32, 7, L=(0.16, 0.26), tilt=(5, 30), w=0.012, seed=8)
        flowers(self, "flowers", (0, 0), 0.52, 9, 0.12, seed=9, r=0.04)
        self.footprint = [["circle", 0, 0, 0.11]]


@register
class Statue(Building):
    key, label = "statue", "Statue"
    group = "town"
    mesh_only = True
    interior = False

    def build(self):
        self.part("plinth", "Plinth", "#8e8a82", "stone_blocks")
        self.part("stone", "Figure", "#c8c0b0", "smooth")
        self.part("bronze", "Sword", "#7a6a3a", "metal")
        self.add("plinth", box(-0.7, 0.7, -0.7, 0.7, 0.0, 0.25))
        self.add("plinth", box(-0.55, 0.55, -0.55, 0.55, 0.25, 1.35))
        self.add("plinth", box(-0.62, 0.62, -0.62, 0.62, 1.35, 1.45))
        z = 1.45
        for sx in (-1, 1):                                               # legs, a robe, a body, arms, a head
            self.add("stone", cbox(sx * 0.11, 0, z + 0.4, 0.15, 0.17, 0.8))
        self.add("stone", kit.cylinder(0, 0, 0.3, 0.22, z + 0.2, z + 0.95, seg=10))
        self.add("stone", box(-0.24, 0.24, -0.13, 0.13, z + 0.95, z + 1.5))
        self.add("stone", kit.cylinder(0, 0, 0.13, 0.12, z + 1.55, z + 1.8, seg=10))
        self.add("stone", kit.cylinder(0, 0, 0.06, 0.06, z + 1.5, z + 1.56, seg=8))
        self.add("stone", cbox(-0.3, 0, z + 1.2, 0.12, 0.12, 0.55))
        self.add("stone", cbox(0.3, -0.08, z + 1.35, 0.12, 0.12, 0.4))
        self.add("bronze", box(0.28, 0.32, -0.12, -0.08, z + 1.4, z + 2.3))                  # a sword raised
        self.add("bronze", box(0.2, 0.4, -0.12, -0.08, z + 1.45, z + 1.5))
        self.footprint = [["box", 0, 0, 1.4, 1.4]]


# ---------------------------------------------------------------- plants in pots

class Plant(Furniture):
    mesh_only = True
    shelf = "plants"


@register
class SmallPlant(Plant):
    key, label = "small_plant", "Small potted plant"

    def build(self):
        self.part("pot", "Pot", "#b0643c", "smooth")
        self.part("soil", "Soil", "#4a3020", "smooth")
        self.part("leaves", "Leaves", "#5a9a4a", "smooth")
        pot_shape(self, "pot", [(0, 0.07), (0.14, 0.1), (0.16, 0.11)])
        self.add("soil", kit.cylinder(0, 0, 0.09, 0.09, 0.13, 0.14, seg=10))
        tuft(self, ("leaves",), 0.14, 8, L=(0.1, 0.18), tilt=(30, 70), w=0.04, seed=21)
        self.footprint = [["circle", 0, 0, 0.11]]


@register
class FlowerPot(Plant):
    key, label = "flower_pot", "Pot of flowers"

    def build(self):
        self.part("pot", "Glazed pot", "#2e6a8a", "smooth")
        self.part("leaves", "Leaves", "#4e8a3a", "smooth")
        self.part("flowers", "Flowers", "#e8c040", "smooth")
        pot_shape(self, "pot", [(0, 0.1), (0.05, 0.14), (0.22, 0.16), (0.26, 0.15), (0.28, 0.17)])
        tuft(self, ("leaves",), 0.26, 10, L=(0.14, 0.24), tilt=(30, 65), w=0.05, seed=22)
        flowers(self, "flowers", (0, 0), 0.4, 12, 0.13, seed=23, r=0.035)
        self.footprint = [["circle", 0, 0, 0.17]]


@register
class Cactus(Plant):
    key, label = "cactus_pot", "Cactus in a pot"

    def build(self):
        self.part("pot", "Pot", "#c07848", "smooth")
        self.part("cactus", "Cactus", "#5a8a4a", "smooth")
        self.part("flower", "Flower", "#e85a7a", "smooth")
        pot_shape(self, "pot", [(0, 0.08), (0.14, 0.1), (0.16, 0.11)])
        self.add("cactus", kit.cylinder(0, 0, 0.06, 0.055, 0.14, 0.48, seg=8))
        self.add("cactus", kit.cone(0, 0, 0.055, 0.48, 0.05, seg=8))
        self.add("cactus", kit.cylinder(0.06, 0, 0.03, 0.03, 0.26, 0.3, seg=6).moved(T(0, 0, 0)))
        self.add("cactus", kit.cylinder(0.1, 0, 0.03, 0.028, 0.28, 0.4, seg=6))
        self.add("flower", kit.cone(0, 0, 0.03, 0.52, 0.03, seg=5))
        self.footprint = [["circle", 0, 0, 0.11]]


@register
class FernUrn(Plant):
    key, label = "fern_urn", "Fern in an urn"

    def build(self):
        self.part("urn", "Urn", "#b8b0a0", "stone_blocks")
        self.part("leaves", "Fronds", "#3a7a3a", "smooth")
        self.part("leaves2", "Young fronds", "#6aa04a", "smooth")
        pot_shape(self, "urn", [(0, 0.16), (0.08, 0.12), (0.3, 0.1), (0.45, 0.2), (0.62, 0.26), (0.66, 0.28)],
                  seg=14)
        tuft(self, ("leaves", "leaves2"), 0.62, 14, L=(0.4, 0.65), tilt=(40, 80), w=0.07, seed=24)
        self.footprint = [["circle", 0, 0, 0.28]]


@register
class PottedTree(Plant):
    key, label = "potted_tree", "Little tree in a tub"

    def build(self):
        self.part("tub", "Tub", "#7a5030", "boards")
        self.part("hoops", "Hoops", "#4a4a50", "metal")
        self.part("trunk", "Trunk", "#5a3a22", "timber")
        self.part("leaves", "Leaves", "#3e7a3a", "smooth")
        self.part("leaves2", "Lighter leaves", "#6aa04a", "smooth")
        self.add("tub", kit.cylinder(0, 0, 0.26, 0.3, 0, 0.5, seg=12))
        for z in (0.08, 0.42):
            self.add("hoops", kit.cylinder(0, 0, 0.29, 0.3, z, z + 0.04, seg=12, top=False, bottom=False))
        self.add("trunk", kit.cylinder(0, 0, 0.05, 0.035, 0.5, 1.3, seg=6))
        for k, (r, z) in enumerate(((0.38, 1.35), (0.3, 1.6), (0.2, 1.8))):
            self.add("leaves" if k % 2 == 0 else "leaves2", kit.cylinder(0, 0, r, r * 0.6, z - 0.15, z + 0.1,
                                                                         seg=10, phase=0.3 * k))
        self.footprint = [["circle", 0, 0, 0.3]]


@register
class HangingPlanter(Plant):
    key, label = "hanging_planter", "Hanging planter (on a wall)"

    def build(self):
        self.part("iron", "Bracket", "#3a3a40", "metal")
        self.part("basket", "Basket", "#a07040", "woven")
        self.part("leaves", "Trailing leaves", "#4e8a3a", "smooth")
        self.part("flowers", "Flowers", "#c870c8", "smooth")
        z = 2.1
        self.add("iron", box(-0.02, 0.02, -0.5, 0.0, z, z + 0.03))
        self.add("iron", box(-0.015, 0.015, -0.03, 0.0, z - 0.3, z))
        for a in (0, 120, 240):                                          # its chains
            c = math.radians(a)
            self.add("iron", box(-0.006, 0.006, -0.006, 0.006, 0, 0.3).moved(
                T(0.14 * math.cos(c), -0.45 + 0.14 * math.sin(c), z - 0.3)))
        self.add("basket", kit.cylinder(0, -0.45, 0.1, 0.18, z - 0.48, z - 0.3, seg=10))
        tuft(self, ("leaves",), z - 0.32, 12, L=(0.25, 0.5), tilt=(20, 60), w=0.04, seed=25, x=0, y=-0.45,
             droop=True)
        flowers(self, "flowers", (0, -0.45), z - 0.3, 8, 0.15, seed=26, r=0.03)


@register
class WindowBox(Plant):
    key, label = "window_box", "Window box (on a wall)"

    def build(self):
        self.part("box", "Box", "#6a8a4a", "boards")
        self.part("leaves", "Leaves", "#4e8a3a", "smooth")
        self.part("flowers", "Flowers", "#e84a4a", "smooth")
        self.part("flowers2", "More flowers", "#f0e0a0", "smooth")
        z = 0.95
        self.add("box", box(-0.5, 0.5, -0.24, 0.0, z, z + 0.18))
        for x in (-0.3, 0.0, 0.3):
            tuft(self, ("leaves",), z + 0.16, 6, L=(0.1, 0.2), tilt=(30, 70), w=0.04, seed=int(30 + x * 10),
                 x=x, y=-0.12)
        flowers(self, "flowers", (-0.2, -0.12), z + 0.26, 7, 0.18, seed=31)
        flowers(self, "flowers2", (0.2, -0.12), z + 0.26, 7, 0.18, seed=32)


# ---------------------------------------------------------------- the farm, the stable, the pens

class Farm(Building):
    mesh_only = True
    interior = False
    group = "furniture"              # filed by its shelf; stands on the ground, as furniture does
    shelf = "farm"
    pixel = PIXEL / 2
    scale = 1.1
    jump = 0.08


@register
class HayBale(Farm):
    key, label = "hay_bale", "Hay bale"

    def build(self):
        self.part("hay", "Hay", "#d8b860", "thatch")
        self.part("twine", "Twine", "#8a6a3a", "woven")
        W, D, H = 1.0, 0.5, 0.45
        self.add("hay", box(-W / 2, W / 2, -D / 2, D / 2, 0, H))
        for x in (-0.25, 0.25):
            self.add("twine", box(x - 0.02, x + 0.02, -D / 2 - 0.01, D / 2 + 0.01, -0.005, H + 0.01))
        self.footprint = [["box", 0, 0, W, D]]


@register
class RoundBale(Farm):
    key, label = "round_bale", "Round hay bale"

    def build(self):
        self.part("hay", "Hay", "#d0b058", "thatch")
        self.part("ends", "Ends", "#e0c878", "thatch")
        R, W = 0.65, 1.1
        self.add("hay", kit.cylinder(0, 0, R, R, -W / 2, W / 2, seg=16, top=False, bottom=False).moved(
            T(0, 0, R) @ Ry(90)))
        for x in (-W / 2, W / 2):
            self.add("ends", kit.cylinder(0, 0, R, R, -0.005, 0.005, seg=16).moved(T(x, 0, R) @ Ry(90)))
        self.footprint = [["box", 0, 0, W, 2 * R]]


@register
class Haystack(Farm):
    key, label = "haystack", "Haystack"

    def build(self):
        self.part("hay", "Hay", "#c8a850", "thatch")
        self.part("pole", "Pole", "#6a4026", "timber")
        self.add("hay", kit.cylinder(0, 0, 1.3, 1.25, 0, 1.0, seg=14, top=False))
        self.add("hay", kit.cone(0, 0, 1.25, 1.0, 1.4, seg=14, bottom=False))
        self.add("pole", kit.cylinder(0, 0, 0.04, 0.04, 2.3, 2.7, seg=6))
        self.footprint = [["circle", 0, 0, 1.3]]


@register
class Trough(Farm):
    key, label = "trough", "Water trough"

    def build(self):
        self.part("wood", "Wood", "#7a5030", "boards")
        self.part("water", "Water", "#5a8ab0", "smooth")
        W, D, H = 1.8, 0.55, 0.55
        self.add("wood", box(-W / 2, W / 2, -D / 2, D / 2, 0.15, 0.2))
        for x0, x1, y0, y1 in ((-W / 2, W / 2, -D / 2, -D / 2 + 0.05), (-W / 2, W / 2, D / 2 - 0.05, D / 2),
                               (-W / 2, -W / 2 + 0.05, -D / 2, D / 2), (W / 2 - 0.05, W / 2, -D / 2, D / 2)):
            self.add("wood", box(x0, x1, y0, y1, 0.15, H))
        self.add("wood", legs((-W / 2 + 0.15, W / 2 - 0.15), (-D / 2 + 0.06, D / 2 - 0.06), 0.15, 0.08))
        self.add("water", box(-W / 2 + 0.05, W / 2 - 0.05, -D / 2 + 0.05, D / 2 - 0.05, H - 0.08, H - 0.07))
        self.footprint = [["box", 0, 0, W, D]]


@register
class AnimalPen(Farm):
    key, label = "animal_pen", "Animal pen"

    def build(self):
        self.part("posts", "Posts", "#5a3a22", "timber")
        self.part("rails", "Rails", "#8a6038", "boards")
        S = 6.0
        h = S / 2
        n = 6
        for i in range(n + 1):
            t = -h + i * S / n
            for (x, y) in ((t, -h), (t, h), (-h, t), (h, t)):
                self.add("posts", cbox(x, y, 0.55, 0.12, 0.12, 1.1))
        for z in (0.45, 0.85):
            # the rails round all four sides, the front left open for a gate
            self.add("rails", box(-h, h, h - 0.03, h + 0.03, z, z + 0.08))
            self.add("rails", box(-h - 0.03, -h + 0.03, -h, h, z, z + 0.08))
            self.add("rails", box(h - 0.03, h + 0.03, -h, h, z, z + 0.08))
            self.add("rails", box(-h, -0.8, -h - 0.03, -h + 0.03, z, z + 0.08))
            self.add("rails", box(0.8, h, -h - 0.03, -h + 0.03, z, z + 0.08))
        # its gate, swung open
        for z in (0.45, 0.85):
            self.add("rails", box(-0.8, -0.74, -h - 1.5, -h, z, z + 0.08))
        self.footprint = [["box", 0, h, S, 0.12], ["box", -h, 0, 0.12, S], ["box", h, 0, 0.12, S],
                          ["box", -1.9, -h, 2.2, 0.12], ["box", 1.9, -h, 2.2, 0.12]]


def crop_rows(b, W, D, rows, plant):
    """The tilled soil W x D and `rows` rows of plant(x, y) along x."""
    b.add("soil", box(-W / 2, W / 2, -D / 2, D / 2, 0.0, 0.05))
    for i in range(rows):
        y = -D / 2 + (i + 0.5) * D / rows
        b.add("furrow", box(-W / 2 + 0.1, W / 2 - 0.1, y - 0.12, y + 0.12, 0.05, 0.12))
        n = int((W - 0.4) / 0.45)
        for k in range(n):
            plant(-W / 2 + 0.3 + k * (W - 0.6) / max(1, n - 1), y, i * 31 + k)


@register
class WheatField(Farm):
    key, label = "wheat_field", "Wheat field"

    def build(self):
        self.part("soil", "Soil", "#6a4a30", "smooth")
        self.part("furrow", "Rows", "#7a5a3a", "smooth")
        self.part("stalks", "Stalks", "#c8a850", "thatch")
        self.part("ears", "Ears", "#e0c070", "thatch")

        def wheat(x, y, s):
            r = np.random.RandomState(s)
            h = r.uniform(0.85, 1.05)
            self.add("stalks", box(x - 0.13, x + 0.13, y - 0.1, y + 0.1, 0.12, h))
            self.add("ears", box(x - 0.15, x + 0.15, y - 0.12, y + 0.12, h, h + 0.15))
        crop_rows(self, 6.0, 4.0, 6, wheat)


@register
class CabbagePatch(Farm):
    key, label = "cabbage_patch", "Cabbage patch"

    def build(self):
        self.part("soil", "Soil", "#5a3a26", "smooth")
        self.part("furrow", "Rows", "#6a4a30", "smooth")
        self.part("leaves", "Outer leaves", "#4e8a4a", "smooth")
        self.part("hearts", "Hearts", "#9ac870", "smooth")

        def cabbage(x, y, s):
            tuft(self, ("leaves",), 0.12, 6, L=(0.14, 0.2), tilt=(55, 80), w=0.08, seed=s, x=x, y=y)
            self.add("hearts", kit.cylinder(x, y, 0.11, 0.08, 0.12, 0.26, seg=8))
        crop_rows(self, 4.0, 3.0, 4, cabbage)


@register
class PumpkinPatch(Farm):
    key, label = "pumpkin_patch", "Pumpkin patch"

    def build(self):
        self.part("soil", "Soil", "#5a3a26", "smooth")
        self.part("furrow", "Rows", "#6a4a30", "smooth")
        self.part("vines", "Vines and leaves", "#3e7a3a", "smooth")
        self.part("pumpkins", "Pumpkins", "#e07a2a", "smooth")

        def pumpkin(x, y, s):
            r = np.random.RandomState(s)
            if r.rand() < 0.45:
                rr = r.uniform(0.16, 0.24)
                m = kit.cylinder(0, 0, rr * 0.8, rr, 0.12, 0.12 + rr * 0.8, seg=10, top=False)
                m.add(kit.cylinder(0, 0, rr, rr * 0.7, 0.12 + rr * 0.8, 0.12 + rr * 1.3, seg=10))
                self.add("pumpkins", m.moved(T(x, y, 0)))
            tuft(self, ("vines",), 0.12, 4, L=(0.2, 0.3), tilt=(70, 85), w=0.1, seed=s, x=x, y=y)
        crop_rows(self, 5.0, 3.0, 3, pumpkin)


@register
class Scarecrow(Farm):
    key, label = "scarecrow", "Scarecrow"

    def build(self):
        self.part("pole", "Pole", "#5a3a22", "timber")
        self.part("cloth", "Coat", "#6a5a8a", "woven")
        self.part("sack", "Head", "#d8c090", "woven")
        self.part("hat", "Hat", "#4a3a2a", "woven")
        self.part("straw", "Straw", "#e0c060", "thatch")
        self.add("pole", cbox(0, 0, 1.0, 0.08, 0.08, 2.0))
        self.add("pole", box(-0.7, 0.7, -0.03, 0.03, 1.45, 1.51))
        self.add("cloth", kit.cylinder(0, 0, 0.22, 0.17, 0.85, 1.55, seg=8))
        self.add("cloth", box(-0.6, 0.6, -0.09, 0.09, 1.38, 1.56))
        self.add("sack", kit.cylinder(0, 0, 0.13, 0.12, 1.58, 1.85, seg=8))
        self.add("hat", kit.cylinder(0, 0, 0.26, 0.26, 1.84, 1.87, seg=10))
        self.add("hat", kit.cone(0, 0, 0.14, 1.87, 0.3, seg=8))
        for x in (-0.62, 0.62):
            self.add("straw", kit.cone(0, 0, 0.06, 0, 0.12, seg=5).moved(T(x, 0, 1.47) @ Ry(90 if x > 0 else -90)))
        self.add("straw", kit.cone(0, 0, 0.18, 0.0, 0.15, seg=6).moved(T(0, 0, 0.87) @ Rx(180)))   # out of its coat
        self.footprint = [["circle", 0, 0, 0.12]]


@register
class ChickenCoop(Farm):
    key, label = "chicken_coop", "Chicken coop"

    def build(self):
        self.part("wood", "Boards", "#9a6a40", "boards")
        self.part("roof", "Roof", "#6a4a34", "shingles")
        self.part("posts", "Legs and ramp", "#5a3a22", "timber")
        W, D = 1.6, 1.2
        self.add("posts", legs((-W / 2 + 0.06, W / 2 - 0.06), (-D / 2 + 0.06, D / 2 - 0.06), 0.5, 0.08))
        self.add("wood", box(-W / 2, W / 2, -D / 2, D / 2, 0.5, 1.4))
        roof, zr = kit.gable_roof(W, D, 1.4, 35, over=0.12, gable_over=0.1, thick=0.06)
        self.add("roof", roof)
        self.add("wood", kit.extrude([(-D / 2, 1.4), (D / 2, 1.4), (0.0, zr - 0.04)], (0, 1, 0), (0, 0, 1),
                                     (0, 0, 0), -W / 2, W / 2))                                # its gables
        self.add("posts", box(-0.2, 0.2, -D / 2 - 0.02, -D / 2, 0.55, 0.85))                  # its hatch
        self.add("posts", box(-0.18, 0.18, -D / 2 - 0.85, -D / 2, 0.0, 0.04).moved(
            T(0, -D / 2, 0.55) @ Rx(33) @ T(0, D / 2, 0)))                                     # the ramp
        self.footprint = [["box", 0, 0, W, D]]


@register
class Beehive(Farm):
    key, label = "beehive", "Beehive"

    def build(self):
        self.part("straw", "Skep", "#c8a050", "thatch")
        self.part("stand", "Stand", "#6a4026", "timber")
        self.add("stand", legs((-0.25, 0.25), (-0.25, 0.25), 0.55, 0.06))
        self.add("stand", box(-0.32, 0.32, -0.32, 0.32, 0.55, 0.6))
        for i in range(5):
            r0, r1 = 0.28 - i * 0.045, 0.28 - (i + 1) * 0.045
            self.add("straw", kit.cylinder(0, 0, r0 + 0.01, max(r1, 0.03), 0.6 + i * 0.09, 0.6 + (i + 1) * 0.09,
                                           seg=12, top=i == 4, bottom=i == 0))
        self.add("stand", box(-0.05, 0.05, -0.27, -0.24, 0.6, 0.65))                         # its door
        self.footprint = [["box", 0, 0, 0.64, 0.64]]


@register
class HandCart(Farm):
    key, label = "hand_cart", "Hand cart"

    def build(self):
        self.part("wood", "Bed", "#9a6a40", "boards")
        self.part("wheels", "Wheels", "#5a3a22", "timber")
        self.part("load", "Load", "#c8b088", "woven")
        W, L = 1.0, 1.6
        self.add("wood", box(-W / 2, W / 2, -L / 2, L / 2, 0.45, 0.5))
        for x0, x1, y0, y1 in ((-W / 2, W / 2, -L / 2, -L / 2 + 0.04), (-W / 2, W / 2, L / 2 - 0.04, L / 2),
                               (-W / 2, -W / 2 + 0.04, -L / 2, L / 2), (W / 2 - 0.04, W / 2, -L / 2, L / 2)):
            self.add("wood", box(x0, x1, y0, y1, 0.5, 0.75))
        for x in (-W / 2 - 0.06, W / 2 + 0.06):
            self.add("wheels", kit.cylinder(0, 0, 0.4, 0.4, -0.03, 0.03, seg=14).moved(T(x, 0.2, 0.4) @ Ry(90)))
        for x in (-0.3, 0.3):                                            # its handles
            self.add("wood", box(x - 0.025, x + 0.025, -L / 2 - 0.7, -L / 2, 0.47, 0.52))
        self.add("wood", cbox(0, -L / 2 + 0.2, 0.22, 0.05, 0.05, 0.45))
        for x, y in ((-0.2, -0.3), (0.2, -0.2), (0.0, 0.3)):
            self.add("load", kit.cylinder(x, y, 0.18, 0.13, 0.5, 0.85, seg=8))
        self.footprint = [["box", 0, 0, W + 0.2, L]]


@register
class Stable(Building):
    key, label = "stable", "Stable"
    interior = False
    mesh_only = True

    def build(self):
        W, D, E = 9.0, 4.0, 2.8
        self.part("walls", "Back and side walls", "#8a6038", "boards")
        self.part("posts", "Posts and stalls", "#5a3a22", "timber")
        self.part("roof", "Roof", "#7a5a3a", "shingles")
        self.part("hay", "Hay", "#d8b860", "thatch")
        self.part("foundation", "Floor", "#8e8a82", "cobble")
        self.add("foundation", box(-W / 2, W / 2, -D / 2, D / 2, -0.2, 0.08))
        self.add("walls", box(-W / 2, W / 2, D / 2 - 0.12, D / 2, 0.08, E))
        for x in (-W / 2, W / 2 - 0.12):
            self.add("walls", box(x, x + 0.12, -D / 2, D / 2, 0.08, E))
        # a lean-to roof sloping to the front, on posts
        for x in np.linspace(-W / 2 + 0.1, W / 2 - 0.1, 4):
            self.add("posts", cbox(x, -D / 2 + 0.1, (E - 0.3) / 2 + 0.08, 0.16, 0.16, E - 0.3))
        self.add("posts", box(-W / 2, W / 2, -D / 2, -D / 2 + 0.2, E - 0.35, E - 0.2))
        roof = kit.extrude([(-D / 2 - 0.5, E - 0.3), (D / 2 + 0.2, E + 0.7), (D / 2 + 0.2, E + 0.86),
                            (-D / 2 - 0.5, E - 0.14)], (0, 1, 0), (0, 0, 1), (0, 0, 0), -W / 2 - 0.3, W / 2 + 0.3)
        self.add("roof", roof.moved(Rz(0)))
        # three stalls: their low walls, a half door each, hay in their racks
        for k, x in enumerate((-W / 6, W / 6)):
            self.add("posts", box(x - 0.06, x + 0.06, -D / 2 + 0.3, D / 2 - 0.12, 0.08, 1.4))
        for x in (-W / 3, 0.0, W / 3):
            self.add("posts", box(x - 0.7, x + 0.7, -D / 2 + 0.25, -D / 2 + 0.33, 0.08, 1.2).moved(T(0, 0, 0)))
            self.add("hay", box(x - 0.5, x + 0.5, D / 2 - 0.5, D / 2 - 0.12, 1.1, 1.5))
            self.add("hay", box(x - 0.8, x + 0.8, -0.5, 1.2, 0.08, 0.18))
        self.footprint = [["box", 0, D / 2 - 0.06, W, 0.12], ["box", -W / 2 + 0.06, 0, 0.12, D],
                          ["box", W / 2 - 0.06, 0, 0.12, D]]


@register
class Outhouse(Building):
    key, label = "outhouse", "Outhouse"
    interior = False
    mesh_only = True

    def build(self):
        W, D, H = 1.3, 1.3, 2.3
        self.part("walls", "Walls", "#8a6038", "boards")
        self.part("roof", "Roof", "#5a4434", "shingles")
        self.part("door", "Door", "#7a5030", "boards")
        self.part("moon", "Moon", "#2a2420", "smooth")
        self.add("walls", box(-W / 2, W / 2, -D / 2, D / 2, 0.0, H))
        self.add("roof", kit.extrude([(-D / 2 - 0.15, H - 0.05), (D / 2 + 0.15, H + 0.3), (D / 2 + 0.15, H + 0.38),
                                      (-D / 2 - 0.15, H + 0.03)], (0, 1, 0), (0, 0, 1), (0, 0, 0),
                                     -W / 2 - 0.12, W / 2 + 0.12))
        self.add("door", box(-0.38, 0.38, -D / 2 - 0.03, -D / 2, 0.05, 2.0))
        self.add("moon", kit.cylinder(0, 0, 0.08, 0.08, 0, 0.01, seg=10).moved(T(0, -D / 2 - 0.035, 1.75) @ Rx(90)))
        self.add("door", kit.cylinder(0, 0, 0.07, 0.07, 0, 0.012, seg=10).moved(T(0.04, -D / 2 - 0.04, 1.77)
                                                                               @ Rx(90)))
        self.footprint = [["box", 0, 0, W, D]]
        self.door = [0.0, -D / 2 - 0.6]


# ---------------------------------------------------------------- the town square

@register
class WishingWell(Building):
    key, label = "wishing_well", "Wishing well"
    group = "town"
    interior = False
    mesh_only = True

    def build(self):
        self.part("stone", "Stone", "#8e8a82", "fieldstone")
        self.part("wood", "Frame", "#6a4026", "timber")
        self.part("roof", "Roof", "#7a4a34", "shingles")
        self.part("water", "Water", "#3a6a9a", "smooth")
        self.part("bucket", "Bucket and rope", "#8a6038", "boards")
        R = 0.85
        self.add("stone", kit.cylinder(0, 0, R, R, 0, 0.8, seg=16, top=False))
        self.add("stone", kit.cylinder(0, 0, R - 0.18, R - 0.18, 0, 0.8, seg=16, top=False, bottom=False))
        self.add("stone", kit.cylinder(0, 0, R + 0.04, R + 0.04, 0.8, 0.9, seg=16, top=False, bottom=False))
        self.add("stone", ring(R - 0.09, 0.8, w=0.24, h=0.1, seg=16))
        self.add("water", kit.cylinder(0, 0, R - 0.18, R - 0.18, 0.3, 0.31, seg=16))
        for x in (-R + 0.05, R - 0.05):
            self.add("wood", cbox(x, 0, 1.25, 0.12, 0.12, 1.7))
        self.add("wood", kit.cylinder(0, 0, 0.07, 0.07, -R, R, seg=8).moved(T(0, 0, 1.6) @ Ry(90)))
        self.add("wood", box(R - 0.05, R + 0.25, -0.025, 0.025, 1.58, 1.62))                 # its crank
        self.add("roof", kit.extrude([(-0.85, 2.0), (0.0, 2.55), (0.85, 2.0), (0.85, 2.07), (0.0, 2.62),
                                      (-0.85, 2.07)], (0, 1, 0), (0, 0, 1), (0, 0, 0), -R - 0.2, R + 0.2))
        self.add("bucket", box(-0.01, 0.01, -0.01, 0.01, 1.05, 1.6))
        self.add("bucket", kit.cylinder(0, 0, 0.13, 0.15, 0.82, 1.05, seg=10))
        self.footprint = [["circle", 0, 0, R + 0.05]]


@register
class Fountain(Building):
    key, label = "fountain", "Fountain"
    group = "town"
    interior = False
    mesh_only = True

    def build(self):
        self.part("stone", "Stone", "#b8b0a0", "stone_blocks")
        self.part("water", "Water", "#5a9ac8", "smooth")
        self.part("bronze", "Spout", "#7a6a3a", "metal")
        R = 2.0
        self.add("stone", kit.cylinder(0, 0, R, R, 0, 0.6, seg=20, top=False))
        self.add("stone", ring(R - 0.12, 0.6, w=0.26, h=0.1, seg=20))
        self.add("water", kit.cylinder(0, 0, R - 0.24, R - 0.24, 0.4, 0.41, seg=20))
        self.add("stone", kit.cylinder(0, 0, 0.25, 0.2, 0.4, 1.6, seg=10))
        self.add("stone", kit.cylinder(0, 0, 0.3, 0.9, 1.6, 1.8, seg=14))                     # the upper bowl
        self.add("water", kit.cylinder(0, 0, 0.8, 0.8, 1.79, 1.8, seg=14))
        self.add("bronze", kit.cylinder(0, 0, 0.08, 0.05, 1.8, 2.35, seg=8))
        self.add("bronze", kit.cone(0, 0, 0.12, 2.35, 0.15, seg=8))
        self.add("water", kit.cylinder(0, 0, 0.92, 1.1, 0.42, 1.78, seg=14, top=False, bottom=False))   # falling
        self.footprint = [["circle", 0, 0, R]]


@register
class NoticeBoard(Building):
    key, label = "notice_board", "Notice board"
    group = "town"
    interior = False
    mesh_only = True

    def build(self):
        self.part("wood", "Wood", "#6a4026", "timber")
        self.part("board", "Board", "#a07040", "boards")
        self.part("paper", "Notices", "#efe6cc", "smooth")
        self.part("roof", "Roof", "#5a4434", "shingles")
        for x in (-0.8, 0.8):
            self.add("wood", cbox(x, 0, 1.1, 0.12, 0.12, 2.2))
        self.add("board", box(-0.75, 0.75, -0.04, 0.04, 0.9, 1.9))
        for x, z, w, h in ((-0.5, 1.5, 0.3, 0.35), (-0.1, 1.55, 0.35, 0.25), (0.35, 1.45, 0.28, 0.38),
                           (-0.35, 1.05, 0.4, 0.3), (0.2, 1.0, 0.3, 0.3)):
            self.add("paper", box(x - w / 2, x + w / 2, -0.06, -0.04, z - h / 2, z + h / 2))
        self.add("roof", kit.extrude([(-0.35, 2.15), (0.0, 2.45), (0.35, 2.15), (0.35, 2.22), (0.0, 2.52),
                                      (-0.35, 2.22)], (0, 1, 0), (0, 0, 1), (0, 0, 0), -1.0, 1.0))
        self.footprint = [["box", 0, 0, 1.8, 0.2]]


@register
class Stocks(Building):
    key, label = "stocks", "Stocks"
    group = "town"
    interior = False
    mesh_only = True

    def build(self):
        self.part("wood", "Wood", "#7a5030", "timber")
        self.part("iron", "Iron", "#3a3a40", "metal")
        for x in (-0.75, 0.75):
            self.add("wood", cbox(x, 0, 0.6, 0.14, 0.14, 1.2))
        self.add("wood", box(-0.85, 0.85, -0.06, 0.06, 0.55, 0.95))
        for x in (-0.4, 0.0, 0.4):
            self.add("iron", kit.cylinder(0, 0, 0.07, 0.07, -0.07, 0.07, seg=8).moved(T(x, 0, 0.75) @ Rx(90)))
        self.add("iron", box(0.7, 0.8, -0.08, 0.08, 0.7, 0.8))
        self.add("wood", box(-0.8, 0.8, 0.3, 0.6, 0.0, 0.4))                                # the bench behind
        self.footprint = [["box", 0, 0.15, 1.7, 0.7]]


@register
class MarketCross(Building):
    key, label = "market_cross", "Market cross"
    group = "town"
    interior = False
    mesh_only = True

    def build(self):
        self.part("stone", "Stone", "#a8a090", "stone_blocks")
        self.part("steps", "Steps", "#8e8a82", "flagstones")
        for i, s in enumerate((2.4, 1.9, 1.4)):
            self.add("steps", box(-s / 2, s / 2, -s / 2, s / 2, i * 0.2, (i + 1) * 0.2))
        self.add("stone", box(-0.3, 0.3, -0.3, 0.3, 0.6, 1.0))
        self.add("stone", kit.cylinder(0, 0, 0.16, 0.13, 1.0, 3.4, seg=8))
        self.add("stone", box(-0.08, 0.08, -0.08, 0.08, 3.4, 4.0))
        self.add("stone", box(-0.32, 0.32, -0.08, 0.08, 3.6, 3.75))
        self.footprint = [["box", 0, 0, 2.4, 2.4]]
        self.steps = [["box", 0, 0, 2.4, 2.4, 0.2], ["box", 0, 0, 1.9, 1.9, 0.4]]


@register
class Planter(Building):
    key, label = "planter", "Flower bed (stone)"
    group = "town"
    interior = False
    mesh_only = True

    def build(self):
        self.part("stone", "Stone", "#a8a090", "stone_blocks")
        self.part("soil", "Soil", "#4a3020", "smooth")
        self.part("leaves", "Leaves", "#4e8a3a", "smooth")
        self.part("flowers", "Flowers", "#e85a7a", "smooth")
        self.part("flowers2", "More flowers", "#f0d040", "smooth")
        W, D = 2.0, 1.0
        self.add("stone", box(-W / 2, W / 2, -D / 2, D / 2, 0, 0.45))
        self.add("soil", box(-W / 2 + 0.1, W / 2 - 0.1, -D / 2 + 0.1, D / 2 - 0.1, 0.45, 0.46))
        for x in (-0.6, -0.2, 0.2, 0.6):
            tuft(self, ("leaves",), 0.45, 6, L=(0.15, 0.3), tilt=(15, 50), w=0.04, seed=int(40 + x * 10), x=x)
        flowers(self, "flowers", (-0.4, 0), 0.65, 12, 0.35, seed=41)
        flowers(self, "flowers2", (0.4, 0), 0.65, 12, 0.35, seed=42)
        self.footprint = [["box", 0, 0, W, D]]


# ---------------------------------------------------------------- clutter

class Clutter(Furniture):
    mesh_only = True
    shelf = "clutter"


@register
class BookStack(Clutter):
    key, label = "book_stack", "Pile of books"

    def build(self):
        self.part("books", "Books", "#8a3a3a", "smooth")
        self.part("books2", "More books", "#3a5a7a", "smooth")
        self.part("pages", "Pages", "#efe6cc", "smooth")
        z = 0.0
        for i, (w, d, h, a) in enumerate(((0.3, 0.22, 0.05, 0), (0.26, 0.2, 0.06, 12), (0.28, 0.21, 0.045, -8),
                                          (0.22, 0.17, 0.05, 20))):
            M = Rz(a)
            self.add("books" if i % 2 == 0 else "books2", box(-w / 2, w / 2, -d / 2, d / 2, z, z + h).moved(M))
            self.add("pages", box(-w / 2 + 0.01, w / 2 - 0.02, -d / 2 - 0.002, -d / 2, z + 0.008, z + h - 0.008)
                     .moved(M))
            z += h


@register
class Tableware(Clutter):
    key, label = "tableware", "Plates and cups"

    def build(self):
        self.part("china", "Plates", "#e8e0d0", "smooth")
        self.part("cups", "Cups and jug", "#5a7aa0", "smooth")
        self.part("food", "Bread", "#c8904a", "smooth")
        for x, y in ((-0.2, 0.0), (0.2, 0.05)):
            self.add("china", kit.cylinder(x, y, 0.12, 0.13, 0, 0.015, seg=12))
        self.add("cups", kit.cylinder(0.0, 0.18, 0.04, 0.035, 0, 0.09, seg=8))
        self.add("cups", kit.cylinder(0.05, -0.16, 0.07, 0.05, 0, 0.2, seg=8))
        self.add("food", kit.cylinder(-0.2, 0.0, 0.07, 0.05, 0.015, 0.07, seg=8).moved(np.diag([1.4, 1, 1, 1])))


@register
class Bottles(Clutter):
    key, label = "bottles", "Bottles"

    def build(self):
        self.part("glass", "Bottles", "#3a7a5a", "smooth")
        self.part("glass2", "Other bottles", "#7a3a3a", "smooth")
        self.part("corks", "Corks", "#c8a070", "smooth")
        for i, (x, y, h) in enumerate(((-0.1, 0, 0.26), (0.0, 0.06, 0.3), (0.1, -0.02, 0.22), (0.04, -0.1, 0.24))):
            part = "glass" if i % 2 == 0 else "glass2"
            self.add(part, kit.cylinder(x, y, 0.04, 0.04, 0, h * 0.65, seg=8))
            self.add(part, kit.cylinder(x, y, 0.04, 0.015, h * 0.65, h * 0.85, seg=8))
            self.add("corks", kit.cylinder(x, y, 0.016, 0.016, h * 0.85, h, seg=6))


@register
class GrainSacks(Clutter):
    key, label = "grain_sacks", "Sacks of grain"

    def build(self):
        self.part("sacks", "Sacks", "#c8b088", "woven")
        self.part("ties", "Ties", "#8a6a3a", "woven")
        for x, y in ((-0.25, 0.0), (0.25, 0.05)):                       # two standing, one lying on them
            self.add("sacks", kit.cylinder(x, y, 0.22, 0.18, 0, 0.45, seg=10))
            self.add("ties", kit.cylinder(x, y, 0.1, 0.08, 0.45, 0.55, seg=8))
        self.add("sacks", kit.cylinder(0, 0, 0.2, 0.2, -0.3, 0.3, seg=10).moved(T(0.0, 0.02, 0.62) @ Ry(90)))
        self.footprint = [["box", 0, 0, 1.0, 0.5]]


@register
class AppleBasket(Clutter):
    key, label = "apple_basket", "Basket of apples"

    def build(self):
        self.part("basket", "Basket", "#a07040", "woven")
        self.part("apples", "Apples", "#c83a2a", "smooth")
        self.add("basket", kit.cylinder(0, 0, 0.17, 0.22, 0, 0.22, seg=12, top=False))
        rnd = np.random.RandomState(51)
        for _ in range(9):
            a, d = rnd.uniform(0, 2 * math.pi), rnd.uniform(0, 0.13)
            x, y = d * math.cos(a), d * math.sin(a)
            self.add("apples", kit.cylinder(x, y, 0.05, 0.05, 0.17, 0.26 + rnd.uniform(0, 0.04), seg=7))
        self.add("basket", hoop(0.21, 0.22, w=0.02))                    # its handle
        self.footprint = [["circle", 0, 0, 0.22]]


@register
class Firewood(Clutter):
    key, label = "firewood", "Pile of firewood"

    def build(self):
        self.part("logs", "Logs", "#7a5030", "logs")
        self.part("ends", "Cut ends", "#d0a868", "smooth")
        for row, n in enumerate((5, 4, 3)):
            for i in range(n):
                x = (i - (n - 1) / 2) * 0.17
                z = 0.08 + row * 0.15
                self.add("logs", kit.cylinder(0, 0, 0.08, 0.08, -0.4, 0.4, seg=7).moved(T(x, 0, z) @ Rx(90)))
                for y in (-0.405, 0.405):
                    self.add("ends", kit.cylinder(0, 0, 0.07, 0.07, -0.003, 0.003, seg=7).moved(
                        T(x, y, z) @ Rx(90)))
        self.footprint = [["box", 0, 0, 0.9, 0.82]]


@register
class Bucket(Clutter):
    key, label = "bucket", "Bucket"

    def build(self):
        self.part("wood", "Staves", "#8a6038", "boards")
        self.part("hoops", "Hoops and handle", "#4a4a50", "metal")
        self.part("water", "Water", "#5a8ab0", "smooth")
        self.add("wood", kit.cylinder(0, 0, 0.13, 0.16, 0, 0.3, seg=12, top=False))
        for z in (0.04, 0.24):
            self.add("hoops", kit.cylinder(0, 0, 0.145 + z * 0.1, 0.15 + z * 0.1, z, z + 0.025, seg=12, top=False,
                                           bottom=False))
        self.add("water", kit.cylinder(0, 0, 0.15, 0.15, 0.25, 0.26, seg=12))
        self.add("hoops", hoop(0.16, 0.3, w=0.012))                      # its handle
        self.footprint = [["circle", 0, 0, 0.16]]


@register
class Broom(Clutter):
    key, label = "broom", "Broom (against a wall)"

    def build(self):
        self.part("handle", "Handle", "#8a6038", "timber")
        self.part("bristles", "Bristles", "#c8a050", "thatch")
        M = T(0, -0.15, 0) @ Rx(-12)
        self.add("handle", kit.cylinder(0, 0, 0.02, 0.02, 0.35, 1.4, seg=6).moved(M))
        self.add("bristles", kit.cylinder(0, 0, 0.12, 0.05, 0.0, 0.38, seg=8).moved(M @ np.diag([1, 0.5, 1, 1])))


@register
class ToolRack(Clutter):
    key, label = "farm_tools", "Farm tools (against a wall)"

    def build(self):
        self.part("wood", "Handles", "#8a6038", "timber")
        self.part("iron", "Iron", "#5a5a60", "metal")
        for i, x in enumerate((-0.4, 0.0, 0.4)):
            M = T(x, -0.15, 0) @ Rx(-10)
            self.add("wood", kit.cylinder(0, 0, 0.022, 0.022, 0.3, 1.6, seg=6).moved(M))
            if i == 0:                                                   # a pitchfork
                for dx in (-0.08, 0.0, 0.08):
                    self.add("iron", box(dx - 0.008, dx + 0.008, -0.008, 0.008, 0.0, 0.3).moved(M))
                self.add("iron", box(-0.09, 0.09, -0.01, 0.01, 0.28, 0.32).moved(M))
            elif i == 1:                                                 # a spade
                self.add("iron", box(-0.11, 0.11, -0.01, 0.01, 0.0, 0.3).moved(M))
            else:                                                        # a rake, upside down
                self.add("iron", box(-0.2, 0.2, -0.015, 0.015, 1.6, 1.64).moved(M))
                for dx in np.linspace(-0.18, 0.18, 7):
                    self.add("iron", box(dx - 0.006, dx + 0.006, -0.06, 0.0, 1.6, 1.62).moved(M))


@register
class SmallKeg(Clutter):
    key, label = "small_keg", "Keg on a stand"

    def build(self):
        self.part("staves", "Staves", "#8a5a30", "boards", cyl=(0, 0, 0.2))
        self.part("hoops", "Hoops", "#5a5a60", "metal")
        self.part("stand", "Stand and tap", "#5a3a22", "timber")
        self.add("stand", box(-0.25, 0.25, -0.2, 0.2, 0.0, 0.1))
        self.add("staves", kit.cylinder(0, 0, 0.17, 0.2, -0.22, 0.0, seg=12, top=False).moved(T(0, 0, 0.32) @ Rx(90)))
        self.add("staves", kit.cylinder(0, 0, 0.2, 0.17, 0.0, 0.22, seg=12, bottom=False).moved(
            T(0, 0, 0.32) @ Rx(90)))
        for y in (-0.15, 0.15):
            self.add("hoops", kit.cylinder(0, 0, 0.2, 0.2, -0.015, 0.015, seg=12).moved(T(0, y, 0.32) @ Rx(90)))
        self.add("stand", box(-0.015, 0.015, -0.3, -0.22, 0.28, 0.31))
        self.footprint = [["box", 0, 0, 0.5, 0.44]]



@register
class GemPile(Clutter):
    key, label = "gem_pile", "Pile of gems"

    def build(self):
        self.part("rock", "Rock", "#6a6470", "fieldstone")
        self.part("gems", "Gems", "#7ad0e8", "smooth")
        self.part("gems2", "Other gems", "#c070d8", "smooth")
        rnd = np.random.RandomState(77)
        self.add("rock", kit.cylinder(0, 0, 0.28, 0.2, 0, 0.1, seg=7, phase=0.3))
        for i in range(7):                                   # six-sided shards, pointed, leaning out of the rock
            a, d = i * 2 * math.pi / 7 + rnd.uniform(-0.3, 0.3), 0.0 if i == 0 else rnd.uniform(0.08, 0.17)
            x, y = d * math.cos(a), d * math.sin(a)
            r, h = rnd.uniform(0.035, 0.06), rnd.uniform(0.14, 0.3) * (1.4 if i == 0 else 1.0)
            lean = 0 if i == 0 else rnd.uniform(15, 35)
            shard = kit.cylinder(0, 0, r, r, 0, h, seg=6, top=False)
            tip = kit.cone(0, 0, r, h, r * 2.2, seg=6, bottom=False)
            to = T(x, y, 0.06) @ Rz(math.degrees(a) - 90) @ Rx(-lean)
            part = "gems2" if i % 3 == 2 else "gems"
            self.add(part, shard.moved(to))
            self.add(part, tip.moved(to))
        self.footprint = [["circle", 0, 0, 0.28]]


@register
class BerryBowl(Clutter):
    key, label = "berry_bowl", "Bowl of berries"

    def build(self):
        self.part("bowl", "Bowl", "#8a5a30", "boards")
        self.part("berries", "Berries", "#5a2a6a", "smooth")
        self.part("berries2", "Red berries", "#b02a3a", "smooth")
        self.add("bowl", kit.cylinder(0, 0, 0.07, 0.13, 0, 0.08, seg=12, top=False))
        rnd = np.random.RandomState(13)
        for i in range(14):
            a, d = rnd.uniform(0, 2 * math.pi), rnd.uniform(0, 0.09)
            x, y = d * math.cos(a), d * math.sin(a)
            part = "berries2" if i % 3 == 0 else "berries"
            self.add(part, kit.cylinder(x, y, 0.022, 0.022, 0.06, 0.1 + rnd.uniform(0, 0.02), seg=6))


@register
class MeatBoard(Clutter):
    key, label = "meat_board", "Meat on a board"

    def build(self):
        self.part("board", "Board", "#a07448", "boards")
        self.part("meat", "Meat", "#a83a32", "smooth")
        self.part("fat", "Fat and bone", "#ece0c8", "smooth")
        self.add("board", box(-0.25, 0.25, -0.16, 0.16, 0, 0.03))
        joint = T(-0.02, 0, 0.09) @ Ry(90)                   # a haunch lying on its side, the bone out of its end
        self.add("meat", kit.cylinder(0, 0, 0.065, 0.09, -0.13, 0.08, seg=10).moved(joint))
        self.add("fat", kit.cylinder(0, 0, 0.092, 0.092, 0.08, 0.1, seg=10).moved(joint))
        self.add("fat", kit.cylinder(0, 0, 0.022, 0.022, 0.1, 0.2, seg=6).moved(joint))
        self.add("meat", box(0.1, 0.22, -0.1, 0.02, 0.03, 0.05))          # and a slice cut from it
        self.footprint = [["box", 0, 0, 0.5, 0.32]]


# ------------------------------------------------------------------ the story's and the horde's props

@register
class Signpost(Building):
    key, label = "signpost", "Signpost"
    group = "town"
    interior = False
    mesh_only = True

    def build(self):
        self.part("post", "Post", "#6a4026", "timber")
        self.part("arms", "Arms", "#a07040", "boards")
        self.part("cap", "Cap", "#b87333", "metal")
        self.part("stones", "Stones", "#8a8a90", "fieldstone")
        self.add("post", cbox(0, 0, 1.25, 0.14, 0.14, 2.5))
        self.add("cap", kit.pyramid(-0.11, 0.11, -0.11, 0.11, 2.5, 0.16))
        # two arms pointing different ways, each cut to a point
        for z, a, L in ((2.1, 12, 0.95), (1.72, 168, 0.8)):
            arm = kit.extrude([(0.0, -0.13), (L - 0.16, -0.13), (L, 0.0), (L - 0.16, 0.13), (0.0, 0.13)],
                              (1, 0, 0), (0, 0, 1), (0, 0, 0), -0.03, 0.03)
            self.add("arms", arm.moved(T(0, -0.1, z) @ Rz(a)))
        for k in range(5):
            a = math.radians(72 * k + 10)
            self.add("stones", cbox(0.2 * math.cos(a), 0.2 * math.sin(a), 0.07, 0.17, 0.15, 0.14))
        self.footprint = [["circle", 0, 0, 0.22]]


@register
class Workbench(Furniture):
    key, label = "workbench", "Workbench"
    mesh_only = True
    shelf = "clutter"

    def build(self):
        self.part("top", "Top", "#a07040", "boards")
        self.part("frame", "Frame", "#6a4026", "timber")
        self.part("iron", "Iron", "#4a4a52", "metal")
        self.part("brass", "Brass", "#b87333", "metal")
        self.part("tools", "Tool handles", "#7a5030", "boards")
        W, D, H = 1.7, 0.75, 0.92
        self.add("top", box(-W / 2, W / 2, -D / 2, D / 2, H - 0.08, H))
        self.add("frame", legs((-W / 2 + 0.08, W / 2 - 0.08), (-D / 2 + 0.08, D / 2 - 0.08), H - 0.08, size=0.1))
        self.add("frame", box(-W / 2 + 0.08, W / 2 - 0.08, -D / 2 + 0.05, D / 2 - 0.05, 0.2, 0.25))
        # a back board with tools hung on it
        self.add("frame", box(-W / 2, W / 2, D / 2 - 0.05, D / 2, H, H + 0.7))
        for x, h in ((-0.6, 0.42), (-0.4, 0.32), (-0.2, 0.46)):
            self.add("tools", cbox(x, D / 2 - 0.07, H + 0.18 + h / 2, 0.04, 0.03, h))
            self.add("iron", cbox(x, D / 2 - 0.07, H + 0.2 + h, 0.14, 0.04, 0.08))
        # a vice at one end, an anvil at the other, a gear and a mallet lying about
        self.add("iron", box(W / 2 - 0.3, W / 2 - 0.06, -D / 2 - 0.04, -D / 2 + 0.2, H, H + 0.16))
        self.add("iron", box(W / 2 - 0.24, W / 2 - 0.12, -D / 2 - 0.16, -D / 2 - 0.04, H + 0.06, H + 0.1))
        self.add("iron", box(0.05, 0.5, -0.12, 0.12, H, H + 0.07))
        self.add("iron", box(0.12, 0.43, -0.07, 0.07, H + 0.07, H + 0.16))
        self.add("iron", box(0.0, 0.6, -0.1, 0.1, H + 0.16, H + 0.25))
        self.add("brass", gear(0.13, 8, H, H + 0.04).moved(T(-0.45, -0.12, 0)))
        self.add("tools", box(-0.85, -0.55, -0.3, -0.25, H, H + 0.05))
        self.add("frame", cbox(-0.52, -0.275, H + 0.06, 0.12, 0.16, 0.12))
        self.footprint = [["box", 0, 0, W, D]]


@register
class SummonStation(Furniture):
    key, label = "summon_station", "Summoning station"
    mesh_only = True
    shelf = "clutter"

    def build(self):
        self.part("stone", "Stone", "#6a6a74", "stone_blocks")
        self.part("brass", "Brass", "#b87333", "metal")
        self.part("button", "Button", "#d8283c", "smooth", glow="always")
        self.part("runes", "Runes", "#b060ff", "smooth", glow="always")
        self.part("pipes", "Pipes", "#4a4a52", "metal")
        # a stepped stone plinth, a brass drum on it, a great red button on top
        self.add("stone", kit.cylinder(0, 0, 0.55, 0.5, 0, 0.16, seg=8))
        self.add("stone", kit.cylinder(0, 0, 0.4, 0.36, 0.16, 0.5, seg=8))
        self.add("brass", kit.cylinder(0, 0, 0.3, 0.3, 0.5, 0.92, seg=12))
        for z in (0.52, 0.86):
            self.add("pipes", kit.cylinder(0, 0, 0.32, 0.32, z, z + 0.05, seg=12))
        self.add("brass", kit.cylinder(0, 0, 0.34, 0.26, 0.92, 1.0, seg=12))
        self.add("button", kit.cylinder(0, 0, 0.16, 0.13, 1.0, 1.1, seg=12))
        # runes round the plinth, and a pipe up its back to a little valve
        for k in range(8):
            a = 45 * k + 22.5
            self.add("runes", box(0.365, 0.385, -0.05, 0.05, 0.24, 0.42).moved(Rz(a)))
        pipe(self, "pipes", [(0.0, 0.42, 0.0), (0.0, 0.42, 0.7), (0.0, 0.3, 0.8)], r=0.04)
        self.add("brass", kit.cylinder(0, 0.42, 0.07, 0.07, 0.68, 0.74, seg=8))
        self.footprint = [["circle", 0, 0, 0.5]]


@register
class LockedDoor(Building):
    key, label = "locked_door", "Locked door"
    group = "town"
    interior = False
    mesh_only = True

    def build(self):
        self.part("stone", "Frame", "#7a7a84", "stone_blocks")
        self.part("door", "Door", "#6a4026", "boards")
        self.part("iron", "Ironwork", "#3a3a40", "metal")
        self.part("lock", "Lock", "#d6aa5c", "metal")
        W, H, Dp = 1.5, 2.3, 0.4
        # two stone jambs and a lintel, a heavy boarded door between, strap hinges and a great lock
        for x in (-W / 2 - 0.2, W / 2 + 0.2):
            self.add("stone", cbox(x, 0, (H + 0.3) / 2, 0.4, Dp, H + 0.3))
        self.add("stone", box(-W / 2 - 0.4, W / 2 + 0.4, -Dp / 2, Dp / 2, H, H + 0.35))
        self.add("stone", kit.extrude([(-W / 2 - 0.4, H + 0.35), (0.0, H + 0.7), (W / 2 + 0.4, H + 0.35)],
                                      (1, 0, 0), (0, 0, 1), (0, 0, 0), -Dp / 2, Dp / 2).moved(Rz(0)))
        self.add("door", box(-W / 2, W / 2, -0.07, 0.07, 0.03, H))
        for z in (0.45, 1.15, 1.85):
            for y in (-0.09, 0.07):
                self.add("iron", box(-W / 2, W / 2 - 0.25, y, y + 0.02, z - 0.05, z + 0.05))
        for y in (-0.12, 0.08):
            self.add("lock", box(W / 2 - 0.34, W / 2 - 0.08, y, y + 0.04, 1.0, 1.3))
            self.add("iron", box(W / 2 - 0.23, W / 2 - 0.19, y - 0.005, y + 0.045, 1.08, 1.2))
        self.footprint = [["box", 0, 0, W + 0.8, Dp]]


@register
class IronGate(Building):
    key, label = "iron_gate", "Iron gate"
    group = "town"
    interior = False
    mesh_only = True

    def build(self):
        self.part("stone", "Pillars", "#7a7a84", "stone_blocks")
        self.part("iron", "Bars", "#3a3a40", "metal")
        self.part("lock", "Lock", "#d6aa5c", "metal")
        self.part("caps", "Caps", "#8a8a90", "stone_blocks")
        W, H = 2.4, 2.2
        for x in (-W / 2 - 0.25, W / 2 + 0.25):
            self.add("stone", cbox(x, 0, (H + 0.2) / 2, 0.5, 0.5, H + 0.2))
            self.add("caps", kit.pyramid(x - 0.32, x + 0.32, -0.32, 0.32, H + 0.2, 0.3))
        n = 11
        for k in range(n):
            x = -W / 2 + W * (k + 0.5) / n
            top = H - 0.25 + 0.3 * math.sin(math.pi * (k + 0.5) / n)
            self.add("iron", cbox(x, 0, top / 2 + 0.05, 0.05, 0.05, top))
            self.add("iron", kit.cone(x, 0, 0.05, top + 0.05, 0.16, seg=4))
        for z in (0.3, 1.2, H - 0.45):
            self.add("iron", box(-W / 2, W / 2, -0.035, 0.035, z, z + 0.07))
        for y in (-0.09, 0.05):
            self.add("lock", box(-0.16, 0.16, y, y + 0.04, 1.0, 1.36))
        self.footprint = [["box", 0, 0, W + 1.0, 0.5]]


@register
class MysteryBox(Furniture):
    key, label = "mystery_box", "Mystery box"
    mesh_only = True
    shelf = "clutter"

    def build(self):
        self.part("wood", "Wood", "#4a2f5a", "boards")
        self.part("brass", "Brass", "#d6aa5c", "metal")
        self.part("glow", "Light", "#ffe08a", "smooth", glow="always")
        self.part("marks", "Marks", "#7fe8ff", "smooth", glow="always")
        W, D, H = 1.3, 0.7, 0.55
        self.add("wood", box(-W / 2, W / 2, -D / 2, D / 2, 0.08, H))
        # the lid thrown half open, light pouring out of the gap
        lid = box(-W / 2, W / 2, -D, 0, 0, 0.16)
        self.add("wood", lid.moved(T(0, D / 2, H) @ Rx(38)))
        self.add("glow", box(-W / 2 + 0.06, W / 2 - 0.06, -D / 2 + 0.06, D / 2 - 0.06, H - 0.02, H + 0.02))
        for x in (-W / 2, -0.02, W / 2 - 0.06):
            self.add("brass", box(x, x + 0.06, -D / 2 - 0.015, D / 2 + 0.015, 0.08, H + 0.01))
        self.add("brass", box(-W / 2 - 0.02, W / 2 + 0.02, -D / 2 - 0.02, D / 2 + 0.02, 0, 0.08))
        self.add("brass", gear(0.16, 8, 0, 0.04).moved(T(0, -D / 2 - 0.02, 0.32) @ Rx(90)))
        # a question mark either side of the gear
        for sx in (-0.38, 0.38):
            y = -D / 2 - 0.02
            for (x0, x1, z0, z1) in ((-0.07, 0.07, 0.42, 0.46), (0.04, 0.08, 0.34, 0.44), (-0.02, 0.07, 0.3, 0.34),
                                     (-0.02, 0.02, 0.24, 0.3), (-0.02, 0.02, 0.15, 0.19)):
                self.add("marks", box(sx + x0, sx + x1, y - 0.01, y, z0, z1))
        self.footprint = [["box", 0, 0, W, D]]


@register
class WallBuy(Furniture):
    key, label = "wall_buy", "Weapon board"
    mesh_only = True
    shelf = "clutter"

    def build(self):
        self.part("board", "Board", "#6a4026", "boards")
        self.part("frame", "Frame", "#3a3a40", "metal")
        self.part("chalk", "Chalk outline", "#f0f0e8", "smooth", glow="always")
        self.part("pegs", "Pegs", "#d6aa5c", "metal")
        W, H, z0 = 1.5, 1.1, 0.75
        for x in (-W / 2 + 0.08, W / 2 - 0.08):
            self.add("board", cbox(x, 0.03, (z0 + H) / 2, 0.1, 0.08, z0 + H))
        self.add("board", box(-W / 2, W / 2, -0.03, 0.03, z0, z0 + H))
        for (x0, x1, a, b) in ((-W / 2, W / 2, z0, z0 + 0.05), (-W / 2, W / 2, z0 + H - 0.05, z0 + H)):
            self.add("frame", box(x0, x1, -0.045, 0.045, a, b))
        for x in (-W / 2, W / 2 - 0.05):
            self.add("frame", box(x, x + 0.05, -0.045, 0.045, z0, z0 + H))
        # the chalk outline of a weapon, as on a wall where one may be had
        cz = z0 + H / 2
        for (x0, x1, a, b) in ((-0.5, 0.42, cz - 0.03, cz + 0.03), (0.42, 0.56, cz - 0.015, cz + 0.015),
                               (-0.36, -0.32, cz - 0.16, cz + 0.16), (-0.6, -0.5, cz - 0.045, cz + 0.045)):
            self.add("chalk", box(x0, x1, -0.045, -0.03, a, b).moved(T(0, 0, 0) @ Ry(-18)))
        for x in (-0.3, 0.3):
            self.add("pegs", cbox(x, -0.07, cz - 0.2, 0.04, 0.08, 0.04))
        self.footprint = [["box", 0, 0, W, 0.2]]


# the boards of a barricade, in the order they go up: low and high, then across, then a second layer behind
# (z: how high its middle is; a: its tilt, degrees; y: how far out; along: its slide sideways)
BARRICADE_BOARDS = [(0.30, 3, -0.08, 0.0), (0.95, 5, -0.08, 0.0), (0.62, -6, -0.09, 0.0), (1.25, -3, -0.09, 0.0),
                    (0.78, 28, -0.11, 0.0), (0.45, -24, -0.12, 0.0), (1.42, 2, -0.08, 0.0), (0.12, -2, -0.09, 0.0),
                    (1.08, -30, -0.13, 0.0), (0.55, 33, -0.14, 0.05), (1.32, 22, -0.13, -0.04), (0.85, -14, -0.15, 0.0)]
BARRICADE_W, BARRICADE_H = 2.0, 1.5


def barricade(b, boards):
    """A barricade's frame - two posts and a lintel across a gap - and the first {@code boards} of its boards."""
    b.part("boards", "Boards", "#8a5a30", "boards")
    b.part("posts", "Posts", "#5a3a22", "timber")
    b.part("nails", "Nails", "#4a4a52", "metal")
    W, H = BARRICADE_W, BARRICADE_H
    for x in (-W / 2 + 0.07, W / 2 - 0.07):
        b.add("posts", cbox(x, 0, (H + 0.25) / 2, 0.14, 0.14, H + 0.25))
    b.add("posts", box(-W / 2, W / 2, -0.07, 0.07, H + 0.16, H + 0.3))
    for (z, a, y, along) in BARRICADE_BOARDS[:boards]:
        # a board nailed across anyhow, a hand's width wide, its ends past the posts
        b.add("boards", box(-W / 2 - 0.05, W / 2 + 0.05, -0.02, 0.02, -0.09, 0.09).moved(T(along, y, z) @ Ry(a)))
        for x in (-W / 2 + 0.07, W / 2 - 0.07):
            b.add("nails", cbox(x + along, y - 0.03, z + x * math.tan(math.radians(-a)), 0.03, 0.02, 0.03))
    if boards:
        b.footprint = [["box", 0, 0, W, 0.3]]
    else:
        # the frame alone: only its posts are in the way, the gap between them is open
        b.footprint = [["box", -W / 2 + 0.07, 0, 0.16, 0.18], ["box", W / 2 - 0.07, 0, 0.16, 0.18]]


@register
class Barricade(Furniture):
    """Six boards across a gap: what the editor shows (the game builds it board by board, barricade_0 .. _12)."""
    key, label = "barricade", "Barricade"
    mesh_only = True
    shelf = "clutter"

    def build(self):
        barricade(self, 6)


def _barricade_stage(n):
    class Stage(Furniture):
        key, label = f"barricade_{n}", f"Barricade, {n} board" + ("" if n == 1 else "s")
        mesh_only = True
        shelf = "hidden"

        def build(self):
            barricade(self, n)
    Stage.__name__ = f"Barricade{n}"
    return register(Stage)


for _n in range(len(BARRICADE_BOARDS) + 1):
    _barricade_stage(_n)


@register
class Ladder(Furniture):
    """A wooden ladder: two rails and their rungs, pegged through. What a ladder placed in a level is drawn as -
    the game stretches it to the height it climbs (up a rock face, a ledge, a wall)."""
    key, label = "ladder", "Ladder"
    mesh_only = True
    shelf = "hidden"

    def build(self):
        self.part("rails", "Rails", "#7a5030", "timber")
        self.part("rungs", "Rungs", "#9a6a3a", "boards")
        self.part("pegs", "Pegs", "#5a3a22", "timber")
        W, H, n = 0.56, 3.0, 10
        for x in (-W / 2, W / 2):
            self.add("rails", cbox(x, 0, H / 2, 0.075, 0.06, H))
            self.add("rails", cbox(x, 0, H + 0.035, 0.06, 0.05, 0.07))              # the rail's rounded top
        for i in range(n):
            z = 0.26 + i * (H - 0.5) / (n - 1)
            self.add("rungs", cbox(0, 0, z, W, 0.05, 0.05))
            for x in (-W / 2, W / 2):
                self.add("pegs", cbox(x, -0.032, z, 0.03, 0.012, 0.03))               # pegged through the rail
        self.footprint = []                                                         # (climbed, not walked into)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return
    step = argv[0]
    opts = dict(a.split("=", 1) for a in argv[2:] if "=" in a)
    only = opts.get("only", "").split(",") if opts.get("only") else list(BUILDINGS)
    views = opts.get("views", "").split(",") if opts.get("views") else None
    for key in only:
        b = BUILDINGS[key]()
        if step == "passes" and not b.mesh_only:
            passes(b, argv[1], int(opts.get("threads", 0)), views)
        elif step == "draw" and not b.mesh_only:
            draw(b, argv[1], argv[2], opts.get("preview"), views)
            print(f"[{b.key}] drawn", flush=True)
        elif step == "mesh" and not b.sprite_only:
            # python buildings/buildings.py mesh /path/to/Larsons-Game/assets/buildings [only=...]
            n = write_mesh(b, argv[1])
            print(f"[{b.key}] model: {n} parts", flush=True)


if __name__ == "__main__":
    # run as the module "buildings", so the city's buildings (city.py) register where main() reads them
    import buildings as _buildings
    import city  # noqa: F401
    import gathering  # noqa: F401
    _buildings.main(sys.argv[1:])
