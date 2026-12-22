"""
The five clothes of the arcade's prize counter, made again from Larson's v2
pieces (lobby_wardrobe_v2.py has those, and fits these over one another
with them; lobby_characters_v2.py builds the characters):

  * shirt_mesh, the glowing mesh shirt: the crew tee with the button-down's
    long sleeves, and pants_mesh, the glowing mesh pants: the joggers. Both
    are an open net with solid ribbing at their edges, and glow;
  * shirt_sheriff: the button-down with the flannel's two flap pockets, in
    tan with a brown western yoke (three points behind, one over each pocket
    in front), brown cuffs and flaps, cream piping and pearl snaps;
  * shoes_lightup: the running shoes in black, the foam of their soles
    lights, the left shoe's and the right's apart (the game flashes them);
  * shoes_clown: the canvas high-tops in red with yellow soles, their toes
    grown into two big shiny bulbs.

Each is a list of parts, [(what it is made of, Prim)]: "cloth" is its own
textures (paint, below, from the v2 ones), anything else names a material
of the earlier wardrobe, whose net, ribbing and lights these keep.
"""

import numpy as np

import glb_finish as GF
from lobby_mesh import Prim, bvh, cut, pieces, smoothstep, split, surface_normals, unit

PRIZES = ("shirt_mesh", "shirt_sheriff", "pants_mesh", "shoes_lightup", "shoes_clown")

NET, RIB = 0.11, 0.06                   # the net's tile (eight holes across) and the ribbing's, metres
NET_HEM = 0.014                         # how far up from the highest of its hem the ribbing of a net shirt goes


# ================================================================== the meshes
def islands(p):
    """The pieces p is cut in on its texture: each triangle's, how many there are, and where on the texture each
    is (u0, v0, u1, v1; v down)."""
    of, n = pieces(p, at_seams=True)
    at = np.array([np.r_[p.uv[p.idx[of == k]].min((0, 1)), p.uv[p.idx[of == k]].max((0, 1))] for k in range(n)])
    return of, n, at


def within(p, *boxes):
    """The triangles of p on any of boxes of its texture (u0, v0, u1, v1; v down)."""
    lo, hi = p.uv[p.idx].min(1), p.uv[p.idx].max(1)
    e = 1e-4
    return np.any([(lo[:, 0] >= a - e) & (lo[:, 1] >= b - e) & (hi[:, 0] <= c + e) & (hi[:, 1] <= d + e)
                   for a, b, c, d in boxes], axis=0)


def tiled(p, tile):
    """p for a pattern that repeats every tile metres: each piece it is cut in keeps its place on the texture, but
    drawn out to as many whole tiles as it is wide and long."""
    of, n, at = islands(p)
    uv = p.uv.copy()
    P, U = p.pos[p.idx], p.uv[p.idx]
    e1, e2, d1, d2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    ok = np.abs(det) > 1e-9
    size = np.abs(det)
    det = np.where(ok, det, 1.0)[:, None]
    along_u = np.linalg.norm((e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det, axis=1)       # metres to a unit of u, of v
    along_v = np.linalg.norm((e2 * d1[:, :1] - e1 * d2[:, :1]) / det, axis=1)
    for k in range(n):
        t = (of == k) & ok
        if t.any():
            wide = np.array([np.average(along_u[t], weights=size[t]), np.average(along_v[t], weights=size[t])])
            span = np.maximum(at[k, 2:] - at[k, :2], 1e-6)
            i = np.unique(p.idx[of == k])
            uv[i] = (p.uv[i] - at[k, :2]) / span * np.maximum(np.round(span * wide / tile), 1)
    return p.copy(uv=uv)


def round_arm(p, tile):
    """The same for a sleeve (arms out, along x), round it and along it."""
    c = p.pos[p.idx].reshape(-1, 3)
    far = np.abs(p.pos[:, 0])
    at = np.linspace(far.min(), far.max(), 10)
    mid, girth = [], []
    for a in at:
        ring = p.pos[np.argsort(np.abs(far - a))[:24], 1:]
        mid.append((ring.min(0) + ring.max(0)) / 2)
        girth.append(np.pi * np.ptp(ring, axis=0).mean())
    mid = np.array(mid)
    x = np.abs(c[:, 0])
    angle = np.arctan2(c[:, 1] - np.interp(x, at, mid[:, 0]), c[:, 2] - np.interp(x, at, mid[:, 1])).reshape(-1, 3)
    angle = angle[:, :1] + (angle - angle[:, :1] + np.pi) % (2 * np.pi) - np.pi     # (its corners the same way round)
    i = p.idx.reshape(-1)
    uv = np.c_[angle.reshape(-1) / (2 * np.pi) * max(round(np.mean(girth) / tile), 1), x / tile]
    return Prim(p.pos[i], p.nrm[i], uv, p.joints[i], p.weights[i], np.arange(len(i)).reshape(-1, 3), p.material).weld()


# where the v2 shirts have their sleeves, their cuffs and the flaps of their pockets on their texture
LEFT_SLEEVE, RIGHT_SLEEVE = (0.02, 0.22, 0.48, 0.46), (0.52, 0.22, 0.98, 0.46)
CUFF, FLAP = (0.54, 0.04, 0.78, 0.18), (0.54, 0.08, 0.65, 0.18)


def mesh_shirt(tee, buttondown):
    """The tee's body, open but for its neck and its hem, and the button-down's sleeves with their cuffs."""
    body, high = tee.subset(within(tee, (0, 0.5, 1, 0.98))), tee.pos[tee.idx][:, :, 1].min(1)
    neck = tee.subset(within(tee, (0.02, 0.02, 0.48, 0.19)) & (high > tee.pos[:, 1].max() - 0.1))
    hem = tee.subset(within(tee, (0, 0.14, 0.48, 0.18)) & (high < tee.pos[:, 1].min() + 0.05))
    band, net = cut(body, body.pos[:, 1] - hem.pos[:, 1].max() - NET_HEM)
    out = buttondown.pos[buttondown.idx].mean(1)[:, 0]
    sleeves = [buttondown.subset(within(buttondown, RIGHT_SLEEVE, LEFT_SLEEVE) & (out * side > 0)) for side in (1, -1)]
    cuffs = [buttondown.subset(within(buttondown, CUFF) & (out * side > 0.3)) for side in (1, -1)]
    return [("Lobby_Mesh_Top", Prim.join([tiled(net, NET)] + [round_arm(s, NET) for s in sleeves])),
            ("Lobby_Mesh_Band_Top", Prim.join([tiled(neck, RIB), tiled(Prim.join([band, hem]), RIB)] +
                                              [round_arm(c, RIB) for c in cuffs]))]


def mesh_pants(joggers):
    """The joggers' legs and seat, open, with their waistband and cuffs: without the pockets and the cord."""
    net = joggers.subset(within(joggers, (0, 0.26, 1, 0.4), (0, 0.42, 1, 0.964)))
    band = joggers.subset(within(joggers, (0.01, 0.02, 0.47, 0.18)))
    return [("Lobby_Mesh_Bottom", tiled(net, NET)), ("Lobby_Mesh_Band_Bottom", tiled(band, RIB))]


# the sheriff's shirt has its cuffs and its flaps where the right sleeve was (which takes the left one's place): they
# are of another colour than the placket and the pockets, whose place they would share. How far they are moved
CUFF_BY, FLAP_BY = (0.0, 0.20), (0.28, 0.20)


def moved_on_texture(p, tris, by):
    """p with its triangles tris moved by so much on the texture."""
    a, b = p.subset(tris), p.subset(~tris)
    return Prim.join([a.copy(uv=a.uv + np.array(by)), b])


def on_the_chest(shirt, of, k):
    """Whether piece k of a shirt (of: each triangle's) is of a pocket: beside the placket, not at the wrists."""
    x = np.abs(shirt.pos[shirt.idx[of == k]][:, :, 0])
    return x.min() > 0.02 and x.max() < 0.13


def sheriff_shirt(buttondown, flannel):
    """The button-down without its pocket, with the flannel's two, their flaps and their buttons."""
    of, n = pieces(buttondown)
    shirt = buttondown.subset(~np.isin(of, [k for k in range(1, n) if on_the_chest(buttondown, of, k)]))
    shirt = moved_on_texture(shirt, within(shirt, RIGHT_SLEEVE), (-0.5, 0.0))
    shirt = moved_on_texture(shirt, within(shirt, CUFF) & (np.abs(shirt.pos[shirt.idx].mean(1)[:, 0]) > 0.3), CUFF_BY)
    of, n = pieces(flannel)
    pockets = flannel.subset(np.isin(of, [k for k in range(1, n) if on_the_chest(flannel, of, k)]))
    return Prim.join([shirt, moved_on_texture(pockets, within(pockets, FLAP), FLAP_BY)])


def feet(p):
    """A pair of shoes as the left one and the right one."""
    left = p.pos[p.idx].mean(1)[:, 0] > 0
    return p.subset(left), p.subset(~left)


def lightup(athletic):
    """The running shoes, the wall of foam round each one's sole a light of its own."""
    parts = {"cloth": []}
    for shoe, side in zip(feet(athletic), "LR"):
        foam = within(shoe, (0.54, 0.815, 0.99, 0.905))
        parts["cloth"].append(shoe.subset(~foam))
        parts["Lobby_Sole_Lights_" + side] = [shoe.subset(foam)]
    return [(name, Prim.join(ps)) for name, ps in parts.items()]


# a clown shoe's toe: how much longer than the shoe's own it is, half its width, how far it is from its middle to its
# tip, and its height over the sole, metres
CLOWN_LONGER, CLOWN_WIDE, CLOWN_ROUND, CLOWN_HIGH = 0.085, 0.079, 0.088, 0.088
CLOWN_BULGE = np.radians(108)           # how far down a ball it is, from its top to the sole
CLOWN_SPLAY = np.tan(np.radians(7))     # both turned out, clear of each other
CLOWN_EDGE = 0.013                      # its triangles' longest edge there, to be round
CLOWN_CAP, CAP_LEAN = 0.045, 0.35       # how far behind its middle its yellow cap goes at the sole; less so higher up
CAP = (0.22, 0.93, 0.30, 0.98)          # where on the texture that is painted, all of it
# where the v2 shoes have their uppers, the walls of their soles and the undersides of those on their texture
UPPER, SOLE_WALL, SOLE = (0, 0.51, 0.525, 1), (0.54, 0.78, 0.99, 0.985), (0.54, 0.53, 0.75, 0.75)


class Toe:
    """The front of a shoe, as its own outline has it: which way out from its middle a point is, and how far of the
    way to the edge."""

    def __init__(self, shoe, ball):
        wall = shoe.pos[np.unique(shoe.idx[within(shoe, SOLE_WALL)])]
        self.ball, self.tip = ball, wall[:, 2].max()
        self.middle = self.tip - 0.48 * (self.tip - ball)
        near = wall[np.abs(wall[:, 2] - self.middle) < 0.02, 0]
        self.across = (near.min() + near.max()) / 2
        self.sides = []                 # its two sides behind the middle, and its rim round the tip
        for s in (-1, 1):
            q = wall[((wall[:, 0] - self.across) * s > 0) & (wall[:, 2] < self.middle + 0.02)]
            q = q[np.argsort(q[:, 2])]
            self.sides.append((q[:, 2], q[:, 0]))
        q = wall[wall[:, 2] > self.middle - 0.01]
        angle = np.arctan2(q[:, 2] - self.middle, q[:, 0] - self.across)
        order = np.argsort(angle)
        self.rim = angle[order], np.hypot(q[:, 0] - self.across, q[:, 2] - self.middle)[order]

    def at(self, x, z):
        lo, hi = (np.interp(np.minimum(z, self.middle), *e) for e in self.sides)
        ahead = z > self.middle
        way = np.where(ahead, np.arctan2(z - self.middle, x - self.across), np.where(x > (lo + hi) / 2, 0, np.pi))
        return way, np.where(ahead, np.hypot(x - self.across, z - self.middle) / np.interp(way, *self.rim),
                             np.abs(x - (lo + hi) / 2) / ((hi - lo) / 2))

    def blown_up(self, P, sole):
        """Points P of the shoe where they are on the clown's: those of the upper on the ball, as high up it as they
        were over the toes, those of the sole round its foot (sole: whether P are of that)."""
        x, y, z = P.T
        way, out = self.at(x, z)
        a, b = np.cos(way), np.sin(way)
        radius = 1 / np.hypot(a / CLOWN_WIDE, b / CLOWN_ROUND)
        foot = np.sin(CLOWN_BULGE)      # (how wide the ball is where it meets the sole, of its widest)
        if sole:
            high, reach = y, (radius * foot + 0.001 + 0.004 * (1 - smoothstep(0.002, 0.012, y))) * out
        else:
            welt = 0.0165               # (the upper's lowest points and the top of the sole's wall are under this)
            top = np.interp(z, [self.ball, self.middle, self.tip], [0.075, 0.056, 0.045])
            up = np.arctan2(np.clip((y - welt) / (top - welt), 0, 1), np.clip(out, 1e-3, 1)) / (np.pi / 2)
            down = CLOWN_BULGE * (1 - up)
            high = 0.012 + CLOWN_HIGH * (np.cos(down) - np.cos(CLOWN_BULGE)) / (1 - np.cos(CLOWN_BULGE))
            reach = radius * np.sin(down)
        new = np.stack([self.across + reach * a, high, np.minimum(z, self.middle) + reach * b], 1)
        new = P + (new - P) * smoothstep(self.ball, self.middle, z)[:, None]
        new[:, 2] += CLOWN_LONGER * np.clip((z - self.ball) / (self.middle - self.ball), 0, 1) ** 1.3
        return new


def clown(canvas, model):
    """The high-tops with their toes blown up: from the ball of the foot on they grow into a ball that lies on the
    sole, which grows to go round it. What is on the upper there (laces, eyelets) goes with it as it is."""
    done = []
    for shoe, side in zip(feet(canvas), ("Left", "Right")):
        toe = Toe(shoe, model.bone(side + "ToeBase")[2] - 0.045)
        front = shoe.pos[shoe.idx][:, :, 2].max(1) > toe.ball
        shoe = Prim.join([shoe.subset(~front), split(shoe.subset(front), CLOWN_EDGE)])
        of_sole, of_upper = within(shoe, SOLE_WALL, SOLE), within(shoe, UPPER)
        sole, upper, rest = (shoe.subset(t) for t in (of_sole, of_upper, ~of_sole & ~of_upper))
        blown = toe.blown_up(upper.pos, sole=False)
        parts = [sole.moved(toe.blown_up(sole.pos, sole=True)), upper.moved(blown),
                 rest.moved(rest.pos + carried(rest.pos, upper, blown - upper.pos))]
        # (the ball is as smooth as it is, whatever creases the toes had)
        k = smoothstep(toe.ball, toe.middle, upper.pos[:, 2])[:, None]
        parts[1].nrm = unit(parts[1].nrm * (1 - k) + surface_normals([upper], blown) * k)
        rest, cap = cut(parts[1], blown[:, 2] - toe.middle - CLOWN_LONGER + CLOWN_CAP - CAP_LEAN * blown[:, 1])
        lo, hi = cap.uv.min(0), cap.uv.max(0)
        parts[1:2] = [rest, cap.copy(uv=CAP[:2] + (cap.uv - lo) / (hi - lo) * np.subtract(CAP[2:], CAP[:2]))]
        for p in parts:
            p.pos[:, 0] += (1 if side == "Left" else -1) * CLOWN_SPLAY * np.maximum(p.pos[:, 2] - toe.ball, 0)
        done += parts
    return [("cloth", Prim.join(done))]


def carried(P, surface, by):
    """How far points P go with the surface (a Prim) nearest to them when its own points go by so much."""
    from mathutils import Vector
    tree, out = bvh([surface]), np.zeros_like(P)
    for i, q in enumerate(P):
        at, _, t, _ = tree.find_nearest(Vector(q))
        a, b, c = surface.pos[surface.idx[t]]
        share = np.linalg.lstsq(np.stack([a, b, c], 1), np.array(at), rcond=None)[0]
        out[i] = (share / share.sum()) @ by[surface.idx[t]]
    return out


def meshes(clothes, model, seat):
    """The prizes made from the clothes ({item: Prim}, the v2 models'): {item: [(what it is made of, Prim)]}.
    seat: lobby_wardrobe_v2.py's, which lays pockets on a shirt."""
    return {
        "shirt_mesh": mesh_shirt(clothes["shirt_crewtee"], clothes["shirt_buttondown"]),
        "shirt_sheriff": [("cloth", seat("shirt_sheriff",
                                         sheriff_shirt(clothes["shirt_buttondown"], clothes["shirt_flannel"])))],
        "pants_mesh": mesh_pants(clothes["pants_athleticjoggers"]),
        "shoes_lightup": lightup(clothes["shoes_athletic"]),
        "shoes_clown": clown(clothes["shoes_canvas"], model),
    }


# ================================================================== the paint
# colours (sRGB) as they come out on the cloth
def lin(hexes):
    return GF.srgb_to_linear(np.array([int(hexes[k:k + 2], 16) for k in (0, 2, 4)]) / 255.0)


def grid(size):
    """Each texel's place on a texture (u to the right, v down)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    return (xx + 0.5) / size, (yy + 0.5) / size


def on(u, v, u0, v0, u1, v1):
    return (u >= u0) & (u < u1) & (v >= v0) & (v < v1)


def mix(a, b, k):
    """a where k is 0, b where it is 1 (colours or numbers; k for each texel)."""
    k = np.clip(k, 0, 1)
    return a + (b - a) * (k[..., None] if np.ndim(a) == 3 else k)


def shade_of(c, where):
    """The weave and the stitching of a texture c (linear) as light and shade alone, 1 on average (where)."""
    grey = c @ np.array([0.2126, 0.7152, 0.0722])
    return grey / grey[where].mean()


# the western yoke's edge on a shirt's body, by how far round from the middle of the front (0) to that of the back
# (0.5): how far down the texture
YOKE = np.array([(0.00, 0.545), (0.018, 0.548), (0.085, 0.608), (0.14, 0.582), (0.20, 0.558), (0.26, 0.566),
                 (0.34, 0.606), (0.415, 0.580), (0.50, 0.632)])
YOKE_BROWN, SHIRT_TAN, PIPING = "5e3a20", "ab9668", "ece0c4"
PIPE = 0.0022                           # half as wide as the piping is, on the texture (a metre is about 1 there)


def paint_sheriff(c, n, r):
    """The button-down's textures (colour, normal map, roughness; sRGB 0..1) as the sheriff's shirt's. Returns
    them, how much of each texel is the fabric that a picked colour dyes, and where to take that one's colour."""
    u, v = grid(c.shape[0])
    L = GF.srgb_to_linear(c)
    body = v > 0.505
    size = c.shape[0]
    # (the cuffs' and the flaps' places are copied to where the meshes above look for them)
    for (u0, v0, u1, v1), (du, dv) in ((CUFF, CUFF_BY), (FLAP, FLAP_BY)):
        a, b, w, h = (int(round(q * size)) for q in (u0, v0, u1 - u0, v1 - v0))
        x, y = int(round((u0 + du) * size)), int(round((v0 + dv) * size))
        for m in (L, n, r):
            m[y:y + h, x:x + w] = m[b:b + h, a:a + w].copy()
    shade = shade_of(L, body)
    twill = 1.0 + 0.05 * np.sin(2 * np.pi * (u + v) * 170)
    # the yoke, and the piping along it
    d = np.minimum(u, 1 - u)
    edge = np.interp(d, YOKE[:, 0], YOKE[:, 1])
    slope = np.gradient(edge, axis=1) * size
    off = (v - edge) / np.sqrt(1 + slope ** 2)              # how far below the yoke's edge
    soft = 0.7 / size
    yoke = np.where(body, 1 - smoothstep(-soft, soft, off), 0)
    pipe = np.where(body, 1 - smoothstep(PIPE - soft, PIPE + soft, np.abs(off)), 0)
    shadow = np.where(body, np.exp(-np.maximum(off - PIPE, 0) / 0.0016) * (off > PIPE), 0)
    # brown cuffs and flaps, with piping round the flaps' edges, at the cuffs' tops and along the collar's edge
    cuff = on(u, v, CUFF[0] - 0.01, CUFF[1] + CUFF_BY[1] - 0.01, CUFF[2] + 0.01, CUFF[3] + CUFF_BY[1] + 0.01)
    x0, y0, x1, y1 = (a + b for a, b in zip(FLAP, FLAP_BY * 2))
    flap = on(u, v, x0 - 0.012, y0 - 0.012, x1 + 0.012, y1 + 0.012)
    yoke = np.where(cuff | flap, 1.0, yoke)
    inside = np.minimum.reduce([u - x0, x1 - u, v - y0, y1 - v])
    pipe = np.where(flap, 1 - smoothstep(0.006, 0.007, inside), pipe)
    pipe = np.where(cuff, 1 - smoothstep(0.003, 0.004, np.abs(v - (CUFF[3] + CUFF_BY[1] - 0.012))), pipe)
    pipe = np.where(on(u, v, 0, 0.094, 0.5, 0.112), smoothstep(0.0965, 0.0975, v), pipe)
    out = lin(SHIRT_TAN) * (shade * twill)[..., None]
    out = mix(out, lin(YOKE_BROWN) * (shade * twill)[..., None], yoke)
    out = out * (1 - 0.45 * shadow)[..., None]
    out = mix(out, lin(PIPING) * np.clip(shade, 0.8, 1.1)[..., None], pipe)
    fabric = (1 - np.clip(yoke + pipe, 0, 1)) * 1.0
    # pearl snaps: a dome of mother-of-pearl in a silver ring, where the button's own disc was
    snap = on(u, v, 0.80, 0, 1.01, 0.21)
    e = np.hypot(u - 0.9, v - 0.105) / 0.0825               # (0 its middle, 1 its rim)
    pearl = lin("f3ede2") * (1 + 0.06 * np.cos(7 * e + 40 * (u - 0.9) + 25 * (v - 0.105)))[..., None]
    ring = smoothstep(0.66, 0.70, e)
    out = np.where(snap[..., None], mix(pearl, np.broadcast_to(lin("b9bcc4"), pearl.shape), ring), out)
    fabric = np.where(snap, 0, fabric)
    r = np.where(snap, 0.22, np.where(yoke > 0.5, np.clip(r - 0.12, 0.3, 1), r))
    dome = np.stack([(u - 0.9) / 0.0825 * 0.35, -(v - 0.105) / 0.0825 * 0.35, np.ones_like(u)], 2)
    dome = np.where((e < 0.66)[..., None], dome, np.array([0.0, 0, 1]))
    dome = dome / np.linalg.norm(dome, axis=2, keepdims=True) * 0.5 + 0.5
    n = np.where(snap[..., None], dome, n)
    # (the piping stands up a little: its slopes, across the edge)
    bump = np.where(body & (np.abs(off) < 2 * PIPE), np.sin(np.clip(off / PIPE, -1, 1) * np.pi / 2), 0) * 0.5 * pipe
    n = n + np.stack([np.zeros_like(u), -0.5 * bump, np.zeros_like(u)], 2)
    return GF.linear_to_srgb(np.clip(out, 0, 1)), np.clip(n, 0, 1), r, fabric, body & (yoke < 0.01) & (pipe < 0.01) & (
        shadow < 0.05)


def nearest(L, *colours):
    """Which of colours (linear) each texel of L is nearest, by hue and by brightness."""
    q = np.sqrt(np.clip(L, 0, 1))
    return np.argmin(np.stack([((q - np.sqrt(k)) ** 2).sum(2) for k in colours]), axis=0)


def paint_lightup(c, n, r):
    """The running shoes' textures in black, their navy panels glossy with cyan stitches, their coral pink (the
    lights' two colours)."""
    u, v = grid(c.shape[0])
    L = GF.srgb_to_linear(c)
    pearl, navy, coral, white, dark = lin("cfd6e2"), lin("1f3769"), lin("ea5535"), lin("f1f3f7"), lin("24292f")
    kind = nearest(L, pearl, navy, coral, white, dark)
    grey = L @ np.array([0.2126, 0.7152, 0.0722])
    upper = on(u, v, 0, 0.51, 0.53, 1.01)
    tongue = on(u, v, 0.345, 0.225, 0.50, 0.51)
    lining = on(u, v, 0.50, 0.225, 0.64, 0.51)
    kind[lining] = 1
    mesh = (upper | tongue) & (kind != 1) & (kind != 2)
    out = L.copy()
    out[kind == 1] = (lin("14161b") * (grey / grey[kind == 1].mean())[..., None])[kind == 1]
    panel = on(u, v, 0, 0.225, 0.17, 0.51)                  # (their stitches: what is paler than the navy)
    stitch = np.where(panel, smoothstep(0.09, 0.22, grey), 0)
    out = mix(out, np.broadcast_to(lin("25d5e8"), out.shape), stitch)
    out[kind == 2] = (lin("ff4fa0") * (grey / grey[kind == 2].mean())[..., None])[kind == 2]
    shade = grey / grey[mesh].mean()
    graphite = lin("23262d")
    out = np.where(mesh[..., None], graphite * shade[..., None], out)
    r = np.where((kind == 1) & ~upper & ~lining, 0.28, r)
    return (GF.linear_to_srgb(np.clip(out, 0, 1)), n, r, np.where(mesh, 1.0, 0.0),
            upper & (v > 0.60) & (v < 0.87))


def paint_clown(c, n, r):
    """The high-tops' textures in red, their soles yellow, and all of it shiny; with a place for the yellow toe caps
    where their own were."""
    size = c.shape[0]
    u, v = grid(size)
    c, n, r = c.copy(), n.copy(), r.copy()
    # (the canvas beside those over them)
    y0, x0, x1, x2 = (int(k * size) for k in (0.832, 0.168, 0.265, 0.362))
    for m in (c, n, r):
        m[y0:, x0:x1], m[y0:, x1:x2] = m[y0:, :x1 - x0].copy(), m[y0:, x2:2 * x2 - x1].copy()
    L = GF.srgb_to_linear(c)
    grey = L @ np.array([0.2126, 0.7152, 0.0722])
    upper = on(u, v, 0, 0.51, 0.53, 1.01)
    canvas = upper | on(u, v, 0.17, 0.225, 0.50, 0.51)      # (and the eyelets' strips and the tongue)
    base = np.median(grey[upper])
    stitch = np.where(canvas, smoothstep(base * 2.2, base * 14, grey), 0)
    out = np.where(canvas[..., None], lin("b7281c") * np.clip(grey / base, 0.4, 1.6)[..., None], L)
    out = mix(out, np.broadcast_to(lin("fff6e2"), out.shape), stitch)
    # the wall of the sole: yellow for its cream, blue for its black line, its red one as it is; and the strip
    # behind the heel, the patch at the ankle and the lining
    yellow = lin("ffc81a")
    sole = on(u, v, 0.53, 0.755, 1.01, 1.01)
    kind = nearest(L, lin("efe6d8"), lin("1e2226"), lin("c3272f"), lin("74452b"))
    out = np.where((sole & (kind == 0))[..., None], yellow * np.clip(grey / 0.8, 0.8, 1.1)[..., None], out)
    out = np.where((sole & (kind == 1))[..., None], lin("1d4fc4"), out)
    out = np.where((sole & (kind == 3))[..., None], lin("d79a10"), out)
    dark = (kind == 1) & (v < 0.225)
    out = np.where(dark[..., None], lin("1d4fc4"), out)
    lining = on(u, v, 0.50, 0.225, 0.64, 0.51)
    out = np.where(lining[..., None], lin("ffd75a") * np.clip(grey / grey[lining].mean(), 0.7, 1.2)[..., None], out)
    cap = on(u, v, CAP[0] - 0.01, CAP[1] - 0.01, CAP[2] + 0.01, 1.01)
    out = np.where(cap[..., None], yellow, out)
    fabric = np.where(canvas & ~cap, 1 - np.clip(stitch * 1.15, 0, 1), 0.0)
    shiny = np.where(cap, 0.14, np.where(sole, 0.35, np.where(canvas, 0.34, r)))
    flat = np.array([0.5, 0.5, 1.0])
    n = np.where((upper & (stitch < 0.5))[..., None], mix(n, np.broadcast_to(flat, n.shape), 0.65 * np.ones_like(u)), n)
    n = np.where(cap[..., None], flat, n)
    return GF.linear_to_srgb(np.clip(out, 0, 1)), n, shiny, fabric, upper & (stitch < 0.01) & (v < 0.8)


# the prizes that have textures of their own: the v2 pieces whose material they have, and the textures they start
# from with what paints them
LIKE = {"shirt_sheriff": "Cloth_Shirt_02_ButtonDown", "shoes_lightup": "Cloth_Shoes_01_AthleticSneakers",
        "shoes_clown": "Cloth_Shoes_04_CanvasHighTops"}
PAINT = {"shirt_sheriff": ("shirt_02_button_down", paint_sheriff),
         "shoes_lightup": ("shoes_01_athletic_sneakers", paint_lightup),
         "shoes_clown": ("shoes_04_canvas_high_tops", paint_clown)}
