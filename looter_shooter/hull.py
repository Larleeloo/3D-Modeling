"""The plain shapes of a room that the looter-shooter's rules know of: what one stands on, runs into and shoots at.

A room as it is drawn has a million triangles, and most of them are in nobody's way. So each room is built twice at once: its
models, and beside them a few thousand triangles of walls, blocks and slopes, here. The host and every player's computer read
the same file and work out the same steps on it.

``<room>.ground`` is "LGR1", how long the head is (four bytes, low one first), the head (json: the parts, each with its name, its
kind and how many corners and triangles it has; and the places in the room: "gates", "starts", "graves", "chests", "lamps") and
then, part after part, its corners (three floats each, y up) and its triangles (three whole numbers of four bytes each).
"""
import json
import math
import struct

import numpy as np

KINDS = ("STONE", "WOOD", "METAL", "EARTH", "MUD")


def spin(p, turn):
    """A point (or many), turned by ``turn`` degrees about the z axis, against the clock seen from above."""
    a = math.radians(turn)
    c, s = round(math.cos(a), 12), round(math.sin(a), 12)
    p = np.asarray(p, float)
    out = p.copy()
    out[..., 0], out[..., 1] = c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]
    return out


def y_up(P):
    P = np.asarray(P, float)
    return np.stack([P[..., 0], P[..., 2], -P[..., 1]], -1)


class Hull:
    """Collects them, in the workshop's own axes (z up). What is added while ``turn`` is set is turned with it."""

    def __init__(self):
        self.parts = {}
        self.turn = 0.0
        self.places = {"gates": [], "starts": [], "graves": [], "chests": [], "signs": []}

    def mesh(self, part, kind, V, F):
        """Any triangles or flat pieces, seen from where they go round against the clock."""
        assert kind in KINDS, kind
        v, f = self.parts.setdefault((part, kind), ([], []))
        at = sum(len(a) for a in v)
        v.append(spin(V, self.turn))
        f += [(at + g[0], at + g[i], at + g[i + 1]) for g in F for i in range(1, len(g) - 1)]

    def prism(self, part, kind, outline, z0, z1, under=False):
        """An upright block over an outline (x, y; against the clock); its top may slope: z1 is one height, or one a corner."""
        P = np.asarray(outline, float)
        if sum(P[i - 1, 0] * P[i, 1] - P[i, 0] * P[i - 1, 1] for i in range(len(P))) < 0:
            P = P[::-1]
            z1 = z1 if np.ndim(z1) == 0 else z1[::-1]
        n, top = len(P), np.broadcast_to(np.asarray(z1, float), (len(P),))
        V = np.concatenate([np.column_stack([P, np.broadcast_to(np.asarray(z0, float), (n,))]), np.column_stack([P, top])])
        F = [tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        self.mesh(part, kind, V, F + ([tuple(range(n))[::-1]] if under else []))

    def box(self, part, kind, middle, size, turn=0.0, under=False):
        """A block that stands on (x, y, z), so wide, deep and high; turn: radians."""
        x, y, z = middle
        w, d, h = np.asarray(size, float) / [2, 2, 1]
        c, s = math.cos(turn), math.sin(turn)
        self.prism(part, kind, [(x + c * a - s * b, y + s * a + c * b) for a, b in ((-w, -d), (w, -d), (w, d), (-w, d))], z, z + h, under)

    def post(self, part, kind, middle, radius, height, n=8):
        x, y, z = middle
        a = (np.arange(n) + 0.5) * 2 * math.pi / n
        r = radius / math.cos(math.pi / n) * 0.985
        self.prism(part, kind, np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1), z, z + height)

    def heap(self, part, kind, middle, radius, height, n=9, seed=1, z=0.0):
        """Rubble one walks up: a low cone with an uneven foot and a flat top."""
        rng = np.random.default_rng(seed)
        a = np.arange(n) * 2 * math.pi / n
        r = radius * rng.uniform(0.85, 1.1, n)
        x, y = middle
        V = [(x + math.cos(t) * q, y + math.sin(t) * q, z - 0.05) for t, q in zip(a, r)] + [(x + math.cos(t) * q * 0.35, y + math.sin(t) * q * 0.35, z + height * rng.uniform(0.8, 1.0)) for t, q in zip(a, r)]
        self.mesh(part, kind, V, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n, 2 * n))])

    # ---- places

    def gate(self, x, y, z, toward):
        """The middle of a door's foot; toward: the way one looks who comes in (x, y)."""
        p, d = spin((x, y, z), self.turn), spin((*toward, 0.0), self.turn)
        self.places["gates"].append([*y_up(p), _yaw(d)])

    def spot(self, what, x, y, z, toward, *more):
        """A place that looks ``toward`` (x, y), of one of the kinds the head lists."""
        p, d = spin((x, y, z), self.turn), spin((*toward, 0.0), self.turn)
        self.places[what].append([*y_up(p), _yaw(d), *more])

    # ---- the file

    def triangles(self):
        return sum(len(f) for _, f in self.parts.values())

    def write(self, path):
        head, body = {"parts": []}, []
        for (name, kind), (v, f) in self.parts.items():
            V, F = y_up(np.concatenate(v)).astype("<f4"), np.asarray(f, "<i4")
            head["parts"].append({"name": name, "kind": kind, "corners": len(V), "triangles": len(F)})
            body += [V.tobytes(), F.tobytes()]
        for k, rows in self.places.items():
            head[k] = [[round(float(x), 5) for x in r] for r in rows]
        h = json.dumps(head, separators=(",", ":")).encode()
        with open(path, "wb") as out:
            out.write(struct.pack("<4sI", b"LGR1", len(h)) + h + b"".join(body))


def _yaw(d):
    """The way (x, y) as the game counts it: radians from its +z axis (our -y) toward +x."""
    return math.atan2(d[0], -d[1])
