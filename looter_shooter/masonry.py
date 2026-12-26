"""What the rooms are put together from: how the pieces fit, and what all kinds of them have in common.

A room's plan is a grid. Its lines are SPAN apart, and every line is a band 2 * BAND wide: walls and arches stand on the bands,
columns where two of them cross, and between the bands lie the cells, CLEAR wide, each with a floor and a vault of its own. So any
wall fits beside any other, under any vault. A piece is made round its own foot, z up:

  in a cell       (floors, vaults, what stands in the middle) round the middle of the cell
  on a line       (walls, arches, doors) round the middle of that side of the cell, at the line; a wall looks toward -y, its face at y = -BAND,
                  and one that has two faces is two walls back to back
  at a crossing   (columns) round the crossing

A low vault stands on capitals TOP high and rises LOW over one cell; a wide one rises HIGH over two cells by one, or by two. Walls come in
layers: the lower one goes up behind the edge of a low vault, and one more behind that of a wide one.

``Family`` collects the pieces of one kind and writes them: what they look like (.shapes and .json, one mesh for each piece and
surface), and the plain shapes the game's rules know of them (.ground).
"""
import json
import math
import os
import struct

import numpy as np

import kit
from hull import Hull, y_up
from kit import Piece

SPAN, BAND = 4.2, 0.30
CLEAR, HALF, EDGE = SPAN - 2 * BAND, SPAN / 2, SPAN / 2 - BAND            # how wide a cell is between the bands; half a cell; from its middle to a band
TOP, LOW, HIGH = 2.8, 2.0, 4.2                                            # the capitals; how much higher a low vault goes, and a wide one
COURSE = 0.42
LAYER, MORE = 12 * COURSE, 5 * COURSE                                     # how high the lower layer of a wall is (5.04 m), and the one on top of it (2.10 m)
FIRE, CANDLE, MOON = (1.0, 0.51, 0.21), (1.0, 0.59, 0.29), (0.46, 0.66, 1.0)
FIRES = 2.4                                                               # (so many times more than in the target pictures every lamp shines: to_game.py says why)


def materials():
    """What the pieces of all kinds are made of. The same words mean the same thing in every file: the game has each surface once."""
    from graveyard import ground_material, water
    s = kit.surface
    gray = lambda t, by=1.0: tuple(round(a * (1 + by * b), 4) for a, b in zip(t, (-0.10, -0.02, 0.10)))
    return {
        "stone": s("stone", "stone", low=0.7, moss=0.25, grime=0.6, tint=gray((1, 1, 1))),
        "carved": s("carved stone", "granite", low=0.35, grime=0.75, wear=0.6, vary=0.10, dust=0.3, tint=gray((1.05, 1.0, 0.93), 0.6)),
        "vault": s("vault", "blocks", uv=True, vary=0.0, wear=0, grime=0.45, tint=gray((0.80, 0.80, 0.82), 0.6)),
        "floor": s("floor", "flags", vary=0.0, wear=0, grime=0.7, wet=0.62, tint=gray((0.80, 0.80, 0.82))),
        "flag": s("flagstone", "stone", low=0.0, grime=0.7, wear=0.5, wet=0.62, vary=0.16, tint=gray((0.80, 0.80, 0.82))),
        "rubble": s("rubble", "stone", vary=0.3, dust=0.55, grime=0.7, tint=gray((1, 1, 1))),
        "iron": s("iron", "iron", vary=0.1, wear=0.3, grime=0.3),
        "wood": s("wood", "wood", uv=True, vary=0.3, grime=0.7, wear=0.5, dust=0.25),
        "bone": s("bone", "bone", vary=0.18, grime=0.8, wear=0, scale=2.0),
        "linen": s("linen", "linen", vary=0.15, grime=0.8, wear=0, tint=(0.86, 0.80, 0.70), scale=1.6),
        "leather": s("book", "leather", vary=0.35, wear=0.4, grime=0.7, dust=0.45, tint=(0.9, 0.75, 0.62), scale=2.0),
        "bark": s("root", "bark", uv=True, vary=0.2, grime=0.6, wear=0, tint=(0.8, 0.75, 0.7)),
        "soil": s("soil", "soil", vary=0.0, wear=0, grime=0.5),
        "mud": s("mud", "mud", vary=0.0, wear=0, grime=0.3),
        "rock": s("rock", "rock", vary=0.0, wear=0, grime=0.6, low=0.4, tint=(0.92, 0.88, 0.84)),
        "clay": s("clay", "granite", vary=0.25, wear=0.3, grime=0.7, dust=0.4, tint=(1.35, 0.85, 0.58)),
        "wax": kit.plain("wax", (0.72, 0.60, 0.42), 0.42, sub=0.0, glow=0.10, glow_colour=(1.0, 0.45, 0.15)),
        "coal": kit.glow("coal", (1.0, 0.22, 0.03), 5.0),
        "glass": kit.glass("lamp glass"),
        "water": water(),
        "dark": kit.plain("dark", (0.012, 0.010, 0.008), 1.0),
        "night": kit.glow("night", (0.16, 0.26, 0.44), 0.26),                                                 # what is seen of the sky through a small window
        # in catacombs
        "hewn": s("hewn rock", "hewn", vary=0.0, wear=0, grime=0.55, low=0.40, moss=0.10, tint=(0.96, 0.98, 1.02)),
        "cut": s("trodden floor", "trodden", vary=0.0, wear=0, grime=0.7, wet=0.35, tint=(0.98, 0.98, 0.98)),
        "ossuary": s("stacked bones", "ossuary", uv=True, vary=0.0, wear=0, grime=0.5, tint=(0.88, 0.84, 0.76)),
        # in chapels
        "chalk": s("pale stone", "stone", low=0.5, moss=0.10, grime=0.60, wear=0.45, vary=0.12, tint=(1.18, 1.17, 1.14)),
        "plaster": s("plaster", "plaster", vary=0.0, wear=0, grime=0.60, low=0.35, tint=(0.94, 0.95, 0.97)),
        "marble": s("marble floor", "tiles", vary=0.0, wear=0, grime=0.60, wet=0.30, tint=(0.90, 0.90, 0.92)),
        "oak": s("dark oak", "walnut", uv=True, vary=0.16, grime=0.75, wear=0.55, dust=0.30, tint=(0.72, 0.72, 0.74)),
        "gilt": s("gilt", "brass", vary=0.1, grime=0.5, wear=0.4),
        "cloth": s("altar cloth", "linen", vary=0.05, grime=0.6, wear=0, tint=(0.62, 0.60, 0.58), scale=1.6),
        "glazing": kit.glow("moonlit glass", (0.30, 0.45, 0.75), 0.6),                                       # (the game draws it with panes in it: to_game.py)
        # in flooded tombs
        "brick": s("old brick", "brick", vary=0.0, wear=0, grime=0.70, low=0.9, moss=0.30, tint=(0.80, 0.90, 0.92)),
        "bricks": s("brick vault", "brick", uv=True, vary=0.0, wear=0, grime=0.55, tint=(0.78, 0.86, 0.88)),
        "band": s("course of stone", "stone", low=0.85, moss=0.35, grime=0.75, wear=0.45, vary=0.16, tint=(1.02, 1.00, 0.94)),
        "wetfloor": s("wet floor", "flags", vary=0.0, wear=0, grime=0.7, wet=0.95, tint=(0.70, 0.76, 0.76)),
        # out of doors
        "grave": s("gravestone", "granite", moss=0.55, low=0.5, grime=0.7, wear=0.5, vary=0.25, tint=(0.95, 0.97, 0.98)),
        "yard": s("yard stone", "granite", moss=0.75, low=0.6, grime=0.8, wear=0.45, vary=0.22, tint=(0.86, 0.88, 0.86)),
        "chapel": s("chapel stone", "blocks", vary=0.10, wear=0.3, grime=0.5, moss=0.25, low=0.4, tint=(0.80, 0.82, 0.86)),
        "slate": s("slate", "slate", vary=0.05, wear=0.0, grime=0.3, tint=(0.75, 0.80, 0.9)),
        "paving": s("paving", "stone", vary=0.20, wear=0.45, moss=0.55, low=0.0, grime=0.7, wet=0.35, tint=(0.74, 0.77, 0.80)),
        "pebble": s("pebble", "rock", vary=0.3, wear=0, grime=0.6),
        "ruin": s("ruin stone", "stone", moss=0.62, low=0.6, grime=0.75, wear=0.5, vary=0.24, tint=(0.88, 0.90, 0.87)),
        "temple": s("temple stone", "granite", moss=0.40, low=0.65, grime=0.85, wear=0.6, vary=0.14, tint=(1.22, 1.18, 1.08)),
        "ivy": kit.plain("ivy", (0.018, 0.036, 0.015), 0.62),
        "strands": kit.plain("strands", (0.026, 0.034, 0.023), 0.90),
        "reed": kit.plain("reed", (0.080, 0.074, 0.040), 0.72),
        "lily": kit.plain("lily", (0.022, 0.046, 0.019), 0.34),
        "swamp": s("swamp wood", "wood", moss=0.55, low=0.7, grime=0.9, wear=0.35, vary=0.22, tint=(0.66, 0.68, 0.64)),
        "earth": s("earth", "soil", vary=0.35, wear=0, grime=0.5, tint=(0.62, 0.55, 0.47), scale=1.6),
        "tree": s("bark", "bark", uv=True, vary=0.1, grime=0.6, wear=0, tint=(0.62, 0.62, 0.66), bump=1.5),
        "needles": kit.plain("needles", (0.020, 0.034, 0.020), 0.80),
        "ground": ground_material(),
        "window": kit.glow("chapel glass", (1.0, 0.62, 0.20), 3.4),                                           # (the game draws these two with panes in them: to_game.py)
        "cold": kit.glow("cold glass", (1.0, 0.62, 0.20), 0.9),
        "red": kit.plain("red glass", (0.35, 0.01, 0.008), 0.15, glow=2.4, glow_colour=(1.0, 0.10, 0.03)),
        "canvas": s("canvas", "linen", vary=0.13, grime=0.7, wear=0, low=0.35, tint=(0.56, 0.545, 0.51), scale=0.42),
        "sacking": s("sacking", "linen", vary=0.20, grime=0.8, wear=0, tint=(0.62, 0.55, 0.42), scale=0.62),
        "straw": s("straw", "straw", uv=True, vary=0.18, wear=0, grime=0.5, tint=(0.80, 0.78, 0.72)),
        "hill": kit.plain("hill", (0.012, 0.016, 0.020), 1.0),
        "lit": kit.glow("far window", (1.0, 0.56, 0.20), 2.6),
    }


class Made:
    """One piece: a model for each few materials, the plain shape of it, its lamps and flames, and what will stand beside it."""

    def __init__(self, family, name, seed):
        self.m, self.name, self.seed, self.pieces, self.hull = family.m, name, seed, {}, Hull()
        self.rng = np.random.default_rng(seed)
        self.lamps, self.flames, self.around, self.spots = [], [], None, {}

    def __getitem__(self, key):
        """The model everything of these materials goes into; key: "stone", or several: "iron coal wax wood"."""
        if key not in self.pieces:
            self.pieces[key] = Piece(self.seed * 100 + len(self.pieces))
        return self.pieces[key]

    # ---- light

    def candles(self, some, watts, up=0.16, kind="candle"):
        """One lamp for the flames of one bunch of candles ([(place, height)]); kind: "lantern" for one behind glass."""
        if some:
            self.flames += [(c, h, "candle") for c, h in some]
            self.lamps.append((np.mean([c for c, _ in some], 0) + [0, 0, up], CANDLE, watts * 0.89 * FIRES, kind, {}))

    def fire(self, some, watts, off=(0, 0, 0.4)):
        for c, h in some:
            self.flames.append((c, h, "fire"))
            self.lamps.append((np.asarray(c, float) + off, FIRE, watts * 0.88 * FIRES, "fire", {}))

    def moon(self, place, toward, watts, size=0.5):
        """Moonlight that comes in there: no flame, and only what is ahead of it is lit."""
        self.lamps.append((np.asarray(place, float), MOON, watts * FIRES, "glow", {"size": size, "to": y_up(kit.unit(toward))}))

    # ---- what is round it

    def beside(self, *boxes, floor=True):
        """What will stand round it, for the dark in its corners: boxes, each two corners (x, y, z); and the floor, unless told otherwise."""
        self.around = (self.around or ([((-12, -12, -0.5), (12, 12, 0.0))] if floor else [])) + [(tuple(a), tuple(b)) for a, b in boxes]
        return self

    def spot(self, what, x, y, z, toward=(0, -1), *more):
        """A place on it that means something to whoever plans the room: where it is, and which way it looks."""
        p = y_up(np.array([x, y, z], float))
        self.spots.setdefault(what, []).append([*p, math.atan2(toward[0], -toward[1]), *more])

    def triangles(self):
        return sum(p.triangles() for p in self.pieces.values())


WALL = lambda y0=-BAND, y1=BAND, x0=-HALF, x1=HALF, z=5.0: ((x0, y0, 0.0), (x1, y1, z))


class Recut:
    """A piece that is made of other stuff than whoever makes it asks for: {"stone": "chalk"} and all its stones are pale. So one style can have what was written for another."""

    def __init__(self, made, names):
        self.made, self.names = made, names

    def __getitem__(self, key):
        return self.made[" ".join(self.names.get(k, k) for k in key.split())]

    def __getattr__(self, name):
        return getattr(self.made, name)


class Family:
    def __init__(self, name, m):
        self.name, self.m, self.made = name, m, {}

    def piece(self, name, seed=None):
        """A new piece, to be filled."""
        assert name not in self.made, name
        p = self.made[name] = Made(self, name, len(self.made) + 11 if seed is None else seed)
        return p

    def write(self, folder, to_game):
        """<family>.shapes, .json and .ground in ``folder``; to_game: the program that is asked to, which knows how."""
        meshes, says = [], {}
        for name, made in self.made.items():
            for key, p in made.pieces.items():
                if not p.count:
                    continue
                ob = p.make(f"{name} {key}", [self.m[k] for k in key.split()])
                kit.bpy.context.view_layer.update()
                for mat, arrays in to_game.corners(ob).items():
                    if to_game.SURFACES[mat].get("texture") in to_game.PICTURES:
                        arrays[3][:, 0] = 0                                 # (a window's picture sits where it is, in every one)
                    meshes.append((name, mat, *arrays))
                kit.bpy.data.objects.remove(ob)
            j = says[name] = {}
            if made.lamps:
                j["lamps"] = [to_game.lamp(a, c, round(w, 2), k, **more) for a, c, w, k, more in made.lamps]
            if made.flames:
                j["flames"] = [{"at": y_up(np.array(a, float)), "height": h, "kind": k} for a, h, k in made.flames]
            if made.around is not None:
                # (in the game's axes: y up, and what was in front is at the back)
                j["beside"] = [[a[0], a[2], -b[1], b[0], b[2], -a[1]] for a, b in made.around]
        to_game.write_shapes(os.path.join(folder, self.name + ".shapes"), meshes)
        to_game.write_json(folder, self.name, {"name": self.name, "pieces": says}, {m[1] for m in meshes})
        self.ground(os.path.join(folder, self.name + ".ground"))
        for name, made in self.made.items():
            kit.log(f"  {name:<26} {made.triangles():>7} triangles, in the rules {made.hull.triangles():>4}", f"{len(made.lamps)} lamps" if made.lamps else "")

    def ground(self, path):
        """The plain shapes of all of them in one file: "LGK1", how long the head is, the head ({"pieces": {name: {"parts": [{"name", "kind", "corners",
        "triangles"}], "spots": {...}}}}; its lamps are among the spots: x, y, z, 0, watts), then part after part its corners (three floats each, y up) and triangles (three whole numbers)."""
        head, body = {}, []
        for name, made in self.made.items():
            parts = []
            for (part, kind), (v, f) in made.hull.parts.items():
                V, F = y_up(np.concatenate(v)).astype("<f4"), np.asarray(f, "<i4")
                parts.append({"name": part, "kind": kind, "corners": len(V), "triangles": len(F)})
                body += [V.tobytes(), F.tobytes()]
            spots = {**made.spots, **({"lamps": [[*y_up(np.array(a, float)), 0.0, w] for a, _, w, _, _ in made.lamps]} if made.lamps else {})}
            head[name] = {"parts": parts, "spots": {k: [[round(float(x), 5) for x in r] for r in rows] for k, rows in spots.items()}}
        h = json.dumps({"pieces": head}, separators=(",", ":")).encode()
        with open(path, "wb") as out:
            out.write(struct.pack("<4sI", b"LGK1", len(h)) + h + b"".join(body))
        kit.log(path, f"{os.path.getsize(path) / 1e3:.0f} KB,", len(head), "pieces")
