"""
The space alien's twenty patterns (Larsons-Multiplayer-Game: Unlockables.ALIENS, in that order: the n-th
is pet_alien_<n>.glb). Each paints the skin texel by texel from where the texel is on the body (P,
metres: Z up, the face towards -Y), which way it faces (N) and which part it is on (R: head, body,
arm, hand, leg, foot, stalk, bulb), and says what of it glows in the dark (an emission texture) and how
the skin shines. Every one gets the same little face (a smile, two nostrils) and glowing antenna tips.
"""

import math

import numpy as np

import lobby_pets as LP
from lobby_pets import fbm, mix, smoothstep, srgb, unit, value_noise, worley

TAU = 2 * math.pi


class Pattern:
    """One pattern: paint(P, N, R, body) -> (colour, glow or None); the antenna tips' colour (glowing),
    the eyes' iris (and whether it glows), and the skin's shine."""

    def __init__(self, name, paint, bulb, iris, eye_glow=False, rough=0.45, metal=0.0, glow=2.5, ao_floor=0.45):
        self.name, self.base, self.bulb = name, paint, bulb
        self.iris = tuple(srgb(iris))
        self.eye_glow = tuple(srgb(iris) * 0.45) if eye_glow else None
        self.rough, self.metal, self.glow, self.ao_floor = rough, metal, glow, ao_floor

    def paint(self, P, N, R, body):
        col, glow = self.base(P, N, R, body)
        glow = np.zeros_like(col) if glow is None else np.clip(glow, 0, 1)
        col, glow = face(P, N, body, col, glow)
        b = np.clip(R.get("bulb", 0) * 1.0, 0, 1)
        tip = srgb(self.bulb)
        col = mix(col, mix(tip, np.ones(3), 0.1), b[:, None])
        glow = mix(glow, tip * 0.7, b[:, None])
        return col, glow


# ====================================================================== helpers

def face(P, N, body, col, glow):
    """A small smile and two nostrils, darker than the skin round them (and never glowing)."""
    m = body.extras["mouth"]
    x = P[:, 0] - m[0]
    z = P[:, 2] - m[2]
    front = smoothstep(0.2, 0.6, -N[:, 1])
    w = 0.019
    curve = z - 0.0085 * (x / w) ** 2 + 0.002
    line = (1 - smoothstep(0.0011, 0.0021, np.abs(curve))) * (1 - smoothstep(w * 0.92, w * 1.04, np.abs(x)))
    nose = body.extras["nose"]
    dots = np.zeros(len(P))
    for s in (1, -1):
        d = np.hypot(P[:, 0] - nose[0] - s * 0.0062, (P[:, 2] - nose[2]) / 0.6)
        dots = np.maximum(dots, 1 - smoothstep(0.0016, 0.0026, d))
    k = np.clip((line + dots) * front * (P[:, 1] < m[1] + 0.02), 0, 1)
    lum = col @ np.array([0.3, 0.55, 0.15])
    # (on a dark skin the smile is lighter than it, on a light one darker)
    ink = np.where((lum < 0.25)[:, None], mix(col, np.ones(3), 0.45), col * 0.28)
    return mix(col, ink, k * 0.9), glow * (1 - k)[:, None]


def pct(v):
    """Values as their rank among all of them (0..1): a threshold then says how much of the skin is past it."""
    v = np.asarray(v, float)
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    return r / max(len(v) - 1, 1)


def ramp(t, stops):
    """A colour ramp: stops [(t, 'rrggbb'), ...] in order of t."""
    t = np.asarray(t, float)
    ts = np.array([s[0] for s in stops], float)
    cs = np.array([srgb(s[1]) for s in stops])
    return np.stack([np.interp(t, ts, cs[:, c]) for c in range(3)], axis=1)


def cycle(t, hexes):
    """Colours in a loop: t 0..1 goes once round them (and on round again)."""
    cs = [srgb(h) for h in hexes]
    stops = [(i / len(cs), cs[i]) for i in range(len(cs))] + [(1.0, cs[0])]
    t = np.asarray(t, float) % 1.0
    ts = np.array([s[0] for s in stops])
    cc = np.array([s[1] for s in stops])
    return np.stack([np.interp(t, ts, cc[:, c]) for c in range(3)], axis=1)


def hsv(h, s, v):
    h = (np.asarray(h, float) % 1.0) * 6
    s, v = np.broadcast_to(s, h.shape), np.broadcast_to(v, h.shape)
    i = np.floor(h).astype(int) % 6
    f = h - np.floor(h)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=1)


def rnd(ident, k=0):
    """A random number (0..1) for each cell id (worley's), a different one for each k."""
    return LP._RAND[(np.asarray(ident, np.int64) * 31 + k * 977 + 13) % 4096]


def rnd_int(i, k=0):
    """A random number (0..1) for each whole number i (a stripe's)."""
    return LP._RAND[(np.asarray(i, np.int64) * 7919 + k * 104729 + 4096 * 64) % 4096]


def warp(P, freq, amt, seed=0):
    return P + amt * np.stack([fbm(P, freq, 3, seed + i * 7) for i in range(3)], axis=1)


def around(P):
    """The angle round the upright axis (0 at the front, + to its left)."""
    return np.arctan2(P[:, 0], -P[:, 1])


def stars(P, freq, size, seed=0, keep=1.0, vary=0.6):
    """Points of light: a dot (radius `size` cells) at `keep` of the scattered points. (mask, cell ids)"""
    d1, _d2, ident = worley(P, freq, seed, jitter=0.9)
    r = size * (1 - vary + vary * rnd(ident, 5))
    return (1 - smoothstep(r * 0.45, r, d1)) * (rnd(ident, 6) < keep), ident


def worley_fp(P, freq, seed=0, jitter=0.9):
    """As worley, and the way from the nearest scattered point (cells)."""
    Q = np.asarray(P, float) * freq
    i = np.floor(Q).astype(np.int64)
    n = len(Q)
    d1, d2 = np.full(n, 9.0), np.full(n, 9.0)
    ident = np.zeros(n, np.int64)
    vec = np.zeros((n, 3))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = i + np.array([dx, dy, dz])
                h = LP._hash(c[:, 0], c[:, 1], c[:, 2], seed)
                dv = Q - (c + 0.5 + (LP._RVEC[h] - 0.5) * jitter)
                d = np.linalg.norm(dv, axis=1)
                closer = d < d1
                d2 = np.where(closer, d1, np.minimum(d2, d))
                ident = np.where(closer, h, ident)
                vec = np.where(closer[:, None], dv, vec)
                d1 = np.where(closer, d, d1)
    return d1, d2, ident, vec


def tangents(N):
    """Two directions along the skin at each point (across N)."""
    up = np.where((np.abs(N[:, 2]) < 0.9)[:, None], np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    t1 = np.cross(up, N)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-9)
    return t1, np.cross(N, t1)


def flat(v, N):
    """A way (one per point) laid along the skin: (along t1, along t2, how far)."""
    t1, t2 = tangents(N)
    a, b = np.einsum("ij,ij->i", v, t1), np.einsum("ij,ij->i", v, t2)
    return a, b, np.hypot(a, b)


def bands(phase, width, soft):
    """Stripes: 1 where phase's fraction is under width, softened by `soft` (of a stripe's repeat)."""
    t = phase - np.floor(phase)
    inside = np.minimum(t, width - t)
    outside = np.minimum(t - width, 1 - t)
    return np.where(t < width, smoothstep(-soft, soft, inside), 1 - smoothstep(-soft, soft, outside))


def plane_lines(P, N, cell, width, keep, seed):
    """Straight traces where the skin crosses the planes half way between grid points (every `cell`
    metres along each axis), each piece a cell long and drawn for `keep` of them: (traces, crossings)."""
    Q = P / cell
    lines = []
    for a in range(3):
        o = [b for b in range(3) if b != a]
        dist = np.abs(Q[:, a] - np.floor(Q[:, a]) - 0.5) * cell
        reach = width * np.sqrt(np.clip(1 - N[:, a] ** 2, 0.0, 1))
        ci = np.floor(Q[:, o]).astype(np.int64)
        on = LP._RAND[LP._hash(ci[:, 0], ci[:, 1], np.floor(Q[:, a]).astype(np.int64), seed + a)] < keep
        lines.append((1 - smoothstep(reach * 0.55, reach + 1e-9, dist)) * on)
    L = np.max(lines, axis=0)
    X = np.max([lines[0] * lines[1], lines[0] * lines[2], lines[1] * lines[2]], axis=0)
    return L, X


# ====================================================================== the patterns

def nebula(P, N, R, body):
    w = warp(P, 9, 0.025, seed=11)
    a = pct(fbm(w, 16, 4, seed=12))
    b = pct(fbm(w, 26, 3, seed=13))
    col = ramp(a, [(0.0, "0b0722"), (0.35, "1f0f4c"), (0.6, "47208a"), (0.8, "a33ccf"), (0.93, "ff76de"),
                   (1.0, "ffd3f5")])
    teal = smoothstep(0.72, 0.93, b) * (1 - smoothstep(0.82, 0.97, a))
    col = mix(col, srgb("39d6f2"), (teal * 0.8)[:, None])
    s1, _ = stars(P, 70, 0.17, seed=14, keep=0.4)
    s2, _ = stars(P, 160, 0.2, seed=15, keep=0.55)
    s = np.clip(s1 + 0.7 * s2, 0, 1)
    col = mix(col, np.ones(3), s[:, None])
    glow = col * (smoothstep(0.78, 1.0, a) * 0.5 + teal * 0.35)[:, None]
    return col, np.maximum(glow, s[:, None] * srgb("fff3ff"))


def aurora(P, N, R, body):
    z = P[:, 2]
    th = around(P)
    sky = ramp(z, [(0.0, "06111f"), (0.3, "0a2034"), (0.62, "101a3c")])
    streak = smoothstep(0.3, 0.85, 0.5 + 0.5 * fbm(P * np.array([1.0, 1.0, 0.07]), 85, 3, seed=21))
    lit = np.zeros(len(P))
    up = np.zeros(len(P))
    for i, (zc, amp) in enumerate(((0.05, 0.015), (0.2, 0.025), (0.39, 0.02), (0.5, 0.03))):
        edge = zc + amp * np.sin(th * 2 + i * 1.7) + 0.012 * fbm(P, 18, 2, seed=22 + i)
        h = z - edge
        curtain = smoothstep(-0.005, 0.004, h) * np.exp(-np.clip(h, 0, None) / 0.045)
        up = np.where(curtain > lit, np.clip(h / 0.07, 0, 1), up)
        lit = np.maximum(lit, curtain)
    I = lit * (0.3 + 0.7 * streak)
    light = ramp(up, [(0.0, "52ffa8"), (0.3, "2ee6c8"), (0.65, "7d6bff"), (1.0, "d75cff")])
    col = mix(sky, light, np.clip(I * 1.25, 0, 1)[:, None])
    return col, light * (np.clip(I, 0, 1) ** 1.3)[:, None]


def toxic_glow(P, N, R, body):
    m = pct(fbm(warp(P, 10, 0.02, 31), 22, 4, seed=32))
    col = ramp(m, [(0.0, "11240b"), (0.4, "2a5212"), (0.78, "4f8f17"), (1.0, "8fcf24")])
    d1, d2, ident = worley(P, 52, seed=33, jitter=0.85)
    r = 0.16 + 0.2 * rnd(ident, 1)
    on = rnd(ident, 2) < 0.55
    spot = (1 - smoothstep(r * 0.75, r, d1)) * on
    halo = (1 - smoothstep(r, r * 1.9, d1)) * on
    vein = (1 - smoothstep(0.0, 0.045, d2 - d1)) * smoothstep(0.6, 0.85, pct(fbm(P, 11, 2, seed=34)))
    neon = srgb("c8ff2e")
    col = mix(col, srgb("5fd81a"), (halo * 0.55)[:, None])
    col = mix(col, neon, np.clip(spot + vein * 0.75, 0, 1)[:, None])
    return col, neon * np.clip(spot + 0.3 * halo + 0.55 * vein, 0, 1)[:, None]


def spiral(P, N, c, axis, R0, twist=4.0, arms=2, seed=0):
    """A spiral galaxy face on along `axis` round c (radius R0 metres): (brightness of its arms, of its core,
    how far out: 0..1+)."""
    axis = unit(axis)
    u = unit(np.cross(axis, [0, 0, 1]) if abs(axis[2]) < 0.9 else np.cross(axis, [1, 0, 0]))
    v = np.cross(axis, u)
    d = P - np.asarray(c, float)
    a, b = d @ u, d @ v
    r = np.hypot(a, b) / R0
    phi = np.arctan2(b, a)
    lane = 0.75 + 0.25 * fbm(P, 60, 2, seed=seed)
    arm = (0.5 + 0.5 * np.cos(arms * (phi - twist * np.log(np.maximum(r, 1e-3))))) ** 2.5 * lane
    facing = smoothstep(-0.1, 0.45, N @ axis) * (d @ axis > -R0 * 0.6)
    fade = 1 - smoothstep(0.5, 1.0, r)
    core = np.exp(-(r / 0.17) ** 2) * facing
    return arm * fade * facing * (1 - core), core, r


def galaxy_swirl(P, N, R, body):
    col = ramp(pct(fbm(P, 9, 3, seed=41)), [(0.0, "05041a"), (0.7, "0b0a2e"), (1.0, "1a0f45")])
    glow = np.zeros_like(col)
    for c, axis, R0, seed in (((0, -0.06, 0.262), (0, -1, 0.05), 0.075, 42),
                              ((0, 0.06, 0.27), (0, 1, 0.1), 0.07, 43),
                              ((0, 0.06, 0.56), (0, 0.55, 0.85), 0.11, 44)):
        arm, core, r = spiral(P, N, c, axis, R0, seed=seed)
        tint = ramp(r, [(0.0, "fff1c9"), (0.25, "ff7ad8"), (0.6, "8a6bff"), (1.0, "3f7bff")])
        col = mix(col, tint, np.clip(arm * 1.4, 0, 1)[:, None])
        col = mix(col, srgb("fff6dc"), core[:, None])
        glow = np.maximum(glow, tint * (np.clip(arm, 0, 1) * 0.6)[:, None] + srgb("fff1c9") * core[:, None])
    s, _ = stars(P, 120, 0.2, seed=45, keep=0.5)
    col = mix(col, np.ones(3), s[:, None])
    return col, np.maximum(glow, s[:, None] * 0.9)


def neon_tiger(P, N, R, body):
    th = around(P)
    back = np.abs(th) / math.pi                      # 0 at the front, 1 at the back
    ph = P[:, 2] * 32 + 0.45 * fbm(P * np.array([1, 1, 0.6]), 9, 2, seed=51) + 0.16 * np.sin(th * 2)
    k = np.floor(ph)
    t = ph - k
    ph = ph + 0.12 * np.sin(th * (1.5 + 2 * rnd_int(k, 4)) + rnd_int(k, 5) * TAU)
    k = np.floor(ph)
    t = ph - k
    reach = 0.45 + 0.5 * rnd_int(k, 1)              # how far round from the back each comes
    taper = smoothstep(1 - reach - 0.05, 1 - reach + 0.3, back)
    w = (0.2 + 0.22 * rnd_int(k, 2)) * taper * (0.75 + 0.35 * np.sin(th * 2.3 + rnd_int(k, 6) * TAU))
    d = np.abs(t - 0.5) - w / 2
    # some fork towards their ends: two thin strokes instead of one
    fork = (rnd_int(k, 3) < 0.4) & (back < 0.55 + 0.25 * rnd_int(k, 7))
    d = np.where(fork, np.abs(np.abs(t - 0.5) - w * 0.36) - w * 0.17, d)
    stripe = 1 - smoothstep(-0.02, 0.015, d)
    edge = (1 - smoothstep(0.0, 0.07, np.abs(d))) * (taper > 0.05)
    col = ramp(pct(fbm(P, 14, 2, seed=52)), [(0.0, "0c0812"), (1.0, "1d0f26")])
    hot = ramp(t, [(0.0, "ff3fae"), (0.5, "ff8a1f"), (1.0, "ff3fae")])
    col = mix(col, srgb("ff2fa8"), (edge * 0.6)[:, None])
    col = mix(col, hot, stripe[:, None])
    return col, hot * stripe[:, None] + srgb("ff2fa8") * (edge * 0.35)[:, None]


def holographic(P, N, R, body):
    h = 0.55 * N[:, 0] + 0.3 * N[:, 2] - 0.25 * N[:, 1] + 1.1 * fbm(P, 9, 3, seed=61) + P[:, 2] * 2.2
    col = hsv(h, 0.34, 1.0)
    sheen = 0.5 + 0.5 * np.sin(TAU * (h * 2.0 + 0.2))
    col = mix(col, np.ones(3), (0.18 * sheen)[:, None])
    sp, _ = stars(P, 280, 0.24, seed=62, keep=0.45)
    col = mix(col, np.ones(3), (sp * 0.85)[:, None])
    return col, col * 0.1 + sp[:, None] * 0.55


def lava_lamp(P, N, R, body):
    f = pct(fbm(warp(P * np.array([1, 1, 0.55]), 6, 0.02, 71), 11, 3, seed=72))
    blob = smoothstep(0.6, 0.625, f)
    rim = np.clip(smoothstep(0.56, 0.6, f) - blob, 0, 1)
    base = ramp(P[:, 2], [(0.0, "2b0748"), (0.35, "5a0d63"), (0.6, "8c1468")])
    wax = ramp(f, [(0.6, "ff5a1a"), (0.75, "ffa02a"), (1.0, "ffe36a")])
    col = mix(base, srgb("ff3a5a"), (rim * 0.6)[:, None])
    col = mix(col, wax, blob[:, None])
    return col, wax * (blob * 0.75)[:, None] + srgb("ff3a5a") * (rim * 0.3)[:, None]


def tri(x):
    return 2 * np.abs(x - np.floor(x) - 0.5)


def electric_zebra(P, N, R, body):
    th = around(P)
    ph = P[:, 2] * 27 + 0.2 * np.sin(th * 2) + 0.08 * tri(th * 3.1 + P[:, 2] * 25) \
        + 0.45 * fbm(P * np.array([1, 1, 0.6]), 7, 2, seed=81)
    t = ph - np.floor(ph)
    w = 0.32 + 0.22 * rnd_int(np.floor(ph), 1) + 0.08 * np.sin(th * 3 + np.floor(ph))
    stripe = bands(ph, w, 0.012)
    d = np.minimum(np.abs(t - w), np.minimum(t, 1 - t))             # to the nearest edge (of a repeat)
    halo = (1 - smoothstep(0.0, 0.1, d)) * (1 - stripe)
    col = ramp(pct(fbm(P, 12, 2, seed=82)), [(0.0, "060a24"), (1.0, "0d1640")])
    col = mix(col, srgb("2fb6ff"), (halo * 0.7)[:, None])
    col = mix(col, srgb("e6fcff"), stripe[:, None])
    return col, srgb("c9f6ff") * stripe[:, None] + srgb("2fb6ff") * (halo * 0.6)[:, None]


def cosmic_leopard(P, N, R, body):
    col = ramp(pct(fbm(P, 8, 3, seed=91)), [(0.0, "4f2496"), (0.5, "7d35b3"), (1.0, "c854b0")])
    d1, d2, ident = worley(P * np.array([1, 1, 0.85]), 46, seed=92, jitter=0.8)
    r0 = 0.19 + 0.09 * rnd(ident, 1)
    rosette = rnd(ident, 3) < 0.72
    ring = smoothstep(r0, r0 + 0.04, d1) * (1 - smoothstep(r0 + 0.11, r0 + 0.15, d1))
    ring = ring * smoothstep(-0.15, 0.25, value_noise(P, 46 * 2.6, seed=93))
    inside = 1 - smoothstep(r0 - 0.03, r0 + 0.01, d1)
    dot = (~rosette) * (1 - smoothstep(0.1, 0.14, d1))
    col = mix(col, srgb("2ee6d6"), (inside * rosette * 0.85)[:, None])
    col = mix(col, srgb("12061f"), np.clip(ring * rosette + dot, 0, 1)[:, None])
    s, _ = stars(P, 150, 0.2, seed=94, keep=0.35)
    col = mix(col, np.ones(3), (s * (1 - inside * rosette))[:, None])
    return col, srgb("2ee6d6") * (inside * rosette * 0.45)[:, None] + s[:, None] * 0.7


def checker_pop(P, N, R, body):
    c = 0.036
    Q = (P - np.array([0.0, 0.0, 0.004])) / c
    i = np.floor(Q).astype(np.int64)
    f = Q - i
    h = LP._RAND[LP._hash(i[:, 0], i[:, 1], i[:, 2], 101)]
    col = np.where((i.sum(axis=1) % 2 == 0)[:, None], srgb("ff3fa4"), srgb("ffe53a"))
    col = np.where((h < 0.16)[:, None], srgb("2fd3ff"), col)
    col = np.where(((h > 0.92) & (i.sum(axis=1) % 2 == 1))[:, None], srgb("ffffff"), col)
    # black outlines where the skin crosses from one check to the next
    line = np.zeros(len(P))
    for a in range(3):
        dist = np.minimum(f[:, a], 1 - f[:, a]) * c
        reach = 0.0014 * np.sqrt(np.clip(1 - N[:, a] ** 2, 0, 1))
        line = np.maximum(line, 1 - smoothstep(reach * 0.6, reach + 1e-9, dist))
    return mix(col, srgb("15101c"), line[:, None]), None


def circuit(P, N, R, body):
    col = ramp(pct(fbm(P, 20, 3, seed=111)), [(0.0, "04140b"), (1.0, "0c2e1b")])
    L, X = plane_lines(P, N, 0.017, 0.0011, 0.45, seed=112)
    L2, _ = plane_lines(P + 0.0041, N, 0.0068, 0.0005, 0.25, seed=113)
    pad = np.clip(X * 3, 0, 1)
    trace = srgb("3cf7ff")
    col = mix(col, srgb("1f6b4a"), (L2 * 0.8)[:, None])
    col = mix(col, trace, L[:, None])
    col = mix(col, srgb("ffcf4d"), pad[:, None])
    return col, trace * (L * (1 - pad))[:, None] + srgb("ffcf4d") * (pad * 0.6)[:, None] \
        + srgb("1fd18a") * (L2 * 0.25)[:, None]


RAINBOW = ["ff3b3b", "ff9a2e", "ffe03a", "4fd85a", "3aa8ff", "5a5cff", "b45cff"]


def rainbow_bands(P, N, R, body):
    th = around(P)
    ph = P[:, 2] * 26 + 0.35 * np.sin(th + P[:, 2] * 9) + 0.12 * fbm(P, 8, 2, seed=121)
    k = np.floor(ph).astype(np.int64) % len(RAINBOW)
    t = ph - np.floor(ph)
    col = np.array([srgb(h) for h in RAINBOW])[k]
    nxt = np.array([srgb(h) for h in RAINBOW])[(k + 1) % len(RAINBOW)]
    col = mix(col, nxt, smoothstep(0.88, 1.0, t)[:, None])
    gap = 1 - smoothstep(0.0, 0.05, np.minimum(np.abs(t - 0.9), 1.0))
    return mix(col, np.ones(3), (gap * 0.75)[:, None]), None


def starfield(P, N, R, body):
    th = around(P)
    band = np.maximum(np.exp(-((P[:, 2] - 0.3 - 0.13 * np.sin(th + 0.6)) / 0.07) ** 2),
                      np.exp(-((P[:, 2] - 0.53 - 0.05 * np.sin(th + 2.2)) / 0.035) ** 2))
    milky = band * smoothstep(0.35, 0.95, pct(fbm(P, 18, 4, seed=131)))
    col = mix(srgb("04050e"), srgb("2c2f7a"), (milky * 0.9)[:, None])
    glow = srgb("4048a0") * (milky * 0.25)[:, None]
    tints = np.array([srgb(h) for h in ("ffffff", "cfe2ff", "fff1c8", "ffd6e8")])
    for freq, size, keep, seed, bright in ((45, 0.14, 0.6, 132, 1.0), (100, 0.18, 0.65, 133, 0.85),
                                           (220, 0.22, 0.6, 134, 0.6)):
        s, ident = stars(P, freq, size, seed=seed, keep=keep)
        if seed == 134:
            s = s * (0.35 + milky)
        c = tints[(rnd(ident, 7) * 4).astype(int) % 4]
        col = mix(col, c, np.clip(s, 0, 1)[:, None])
        glow = np.maximum(glow, c * (np.clip(s, 0, 1) * bright)[:, None])
    # the brightest stars twinkle: a little four-pointed cross
    d1, _d2, ident, v = worley_fp(P, 45, seed=132, jitter=0.9)
    a, b, _ = flat(v, N)
    big = (rnd(ident, 6) < 0.6) & (rnd(ident, 5) > 0.55)
    cross = np.maximum(np.exp(-np.abs(a) / 0.025) * np.exp(-np.abs(b) / 0.22),
                       np.exp(-np.abs(b) / 0.025) * np.exp(-np.abs(a) / 0.22)) * big
    col = mix(col, np.ones(3), np.clip(cross, 0, 1)[:, None])
    return col, np.maximum(glow, np.clip(cross, 0, 1)[:, None] * 0.9)


def plasma(P, N, R, body):
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    v = (np.sin(x * 42 + z * 11) + np.sin(y * 36 - z * 27) + np.sin((x + y + z) * 31)
         + np.sin(np.hypot(x * 1.3, z - 0.32) * 64)) / 4 + 0.25 * fbm(P, 8, 2, seed=141)
    col = cycle(v * 1.1, ["ff2fd0", "7a2fff", "2fe6ff", "2f5bff"])
    col = col * (0.75 + 0.25 * (0.5 + 0.5 * np.sin(v * TAU * 3)))[:, None]
    return col, col * 0.38


def coral_reef(P, N, R, body):
    col = ramp(pct(fbm(P, 10, 3, seed=151)), [(0.0, "e0584a"), (0.5, "ff7a66"), (1.0, "ff9f7c")])
    d1, d2, ident = worley(P, 90, seed=152, jitter=0.9)
    col = mix(col, srgb("ffd2ba"), ((1 - smoothstep(0.08, 0.34, d1)) * 0.55)[:, None])
    col = mix(col, srgb("b33a3c"), ((1 - smoothstep(0.0, 0.08, d2 - d1)) * 0.4)[:, None])
    f = pct(fbm(warp(P, 8, 0.02, 153), 14, 3, seed=154))
    teal = smoothstep(0.72, 0.745, f)
    tc = ramp(f, [(0.72, "1f9e96"), (1.0, "5fe0c8")])
    col = mix(col, tc, teal[:, None])
    g = pct(fbm(warp(P, 9, 0.02, 155), 15, 3, seed=156))
    fan = smoothstep(0.86, 0.88, g) * (1 - teal)
    col = mix(col, srgb("8a4fc4"), fan[:, None])
    dots, _ = stars(P, 120, 0.22, seed=157, keep=0.3)
    col = mix(col, srgb("ffe14a"), (dots * (1 - teal))[:, None])
    return col, None


def frostbite(P, N, R, body):
    col = ramp(pct(fbm(P, 12, 3, seed=161)), [(0.0, "9cd0f4"), (0.6, "c9e8ff"), (1.0, "eef9ff")])
    d1, d2, ident = worley(P, 58, seed=162, jitter=0.9)
    col = col * (0.92 + 0.12 * rnd(ident, 1))[:, None]
    e1 = 1 - smoothstep(0.0, 0.035, d2 - d1)
    e1 = e1 * smoothstep(0.35, 0.7, pct(fbm(P, 9, 2, seed=164)))
    f1, f2, _ = worley(P, 150, seed=163, jitter=0.9)
    e2 = (1 - smoothstep(0.0, 0.05, f2 - f1)) * 0.5
    col = mix(col, np.ones(3), np.clip(e1 + e2, 0, 1)[:, None])
    # the frost-bitten tips: hands, feet, the shins and the antennae deep blue
    ends = np.clip(R.get("hand", 0) + R.get("foot", 0) + R.get("stalk", 0)
                   + (1 - smoothstep(0.05, 0.11, P[:, 2])), 0, 1)
    col = mix(col, ramp(pct(fbm(P, 30, 2, seed=165)), [(0.0, "17327f"), (1.0, "3567cf")]), ends[:, None])
    sp, _ = stars(P, 240, 0.24, seed=166, keep=0.4)
    col = mix(col, np.ones(3), sp[:, None])
    return col, srgb("9ef0ff") * np.clip(e1 * 0.35 + sp * 0.6, 0, 1)[:, None]


def gold_leaf(P, N, R, body):
    d1, d2, ident = worley(P, 46, seed=171, jitter=0.9)
    shade = 0.82 + 0.3 * rnd(ident, 1)
    col = srgb("e0b043") * shade[:, None]
    col = mix(col, srgb("8a5a14"), ((1 - smoothstep(0.0, 0.05, d2 - d1)) * 0.65)[:, None])
    gone = smoothstep(0.955, 0.965, pct(fbm(warp(P, 9, 0.02, 172), 22, 4, seed=173)))
    col = mix(col, srgb("5a1a12"), gone[:, None])
    fl, _ = stars(P, 200, 0.3, seed=174, keep=0.35)
    col = mix(col, srgb("fff0a8"), (fl * (1 - gone))[:, None])
    return col, srgb("ffcf5a") * (0.06 * (1 - gone) + 0.25 * fl * (1 - gone))[:, None]


def ultra_camo(P, N, R, body):
    col = np.tile(srgb("17122b"), (len(P), 1))
    glow = np.zeros_like(col)
    for hexc, thr, seed in (("2bff88", 0.5, 181), ("ff2fb4", 0.58, 182), ("27e1ff", 0.66, 183),
                            ("ffe53a", 0.8, 184)):
        f = pct(fbm(warp(P, 7, 0.025, seed), 13, 3, seed + 50))
        m = smoothstep(thr, thr + 0.012, f)
        col = mix(col, srgb(hexc), m[:, None])
        glow = mix(glow, srgb(hexc) * 0.45, m[:, None])
    return col, glow


def candy_stripe(P, N, R, body):
    th = around(P)
    ph = th / TAU * 3 + P[:, 2] * 21
    t = ph - np.floor(ph)
    d = np.abs(t - 0.25)
    red = 1 - smoothstep(0.19, 0.2, d)
    pink = (1 - smoothstep(0.235, 0.245, d)) * (1 - red)
    col = mix(srgb("fff5f5"), srgb("ff8fb3"), pink[:, None])
    return mix(col, srgb("e3203a"), red[:, None]), None


def void_bloom(P, N, R, body):
    col = ramp(pct(fbm(warp(P, 6, 0.03, 201), 10, 4, seed=202)), [(0.0, "030106"), (0.65, "0c031c"),
                                                                  (1.0, "28094a")])
    d1, _d2, ident, v = worley_fp(P, 21, seed=203, jitter=0.75)
    a, b, rad = flat(v, N)
    ang = np.arctan2(b, a)
    size = 0.27 + 0.13 * rnd(ident, 1)
    npet = 5 + np.floor(rnd(ident, 2) * 3)
    turn = rnd(ident, 3) * TAU
    on = rnd(ident, 4) < 0.8
    pr = size * (0.42 + 0.58 * np.abs(np.cos(npet * (ang + turn) / 2)) ** 0.7)
    petal = (1 - smoothstep(pr * 0.9, pr, rad)) * on * (d1 < 0.75)
    core = (1 - smoothstep(size * 0.12, size * 0.19, rad)) * on * (d1 < 0.75)
    pc = ramp(rad / size, [(0.0, "ffd9ff"), (0.25, "ff4fd8"), (0.7, "a43bff"), (1.0, "5a1ab8")])
    col = mix(col, pc, petal[:, None])
    col = mix(col, srgb("fff0c0"), core[:, None])
    return col, pc * (petal * 0.8)[:, None] + srgb("fff0c0") * core[:, None]


# (name, paint, antenna tips, iris, iris glows, roughness, metal, glow strength): the game's order
PATTERNS = [
    Pattern("Nebula", nebula, "ff5ad8", "ff76de", True),
    Pattern("Aurora", aurora, "52ffa8", "52ffa8", True),
    Pattern("Toxic Glow", toxic_glow, "c8ff2e", "c8ff2e", True),
    Pattern("Galaxy Swirl", galaxy_swirl, "ffd45a", "8a8bff", True),
    Pattern("Neon Tiger", neon_tiger, "ff2fa8", "ff8a1f", True),
    Pattern("Holographic", holographic, "f2e8ff", "c4b4ff", False, rough=0.22, metal=0.35, glow=1.5),
    Pattern("Lava Lamp", lava_lamp, "ffe36a", "ffa02a", True),
    Pattern("Electric Zebra", electric_zebra, "e6fcff", "6ff3ff", True),
    Pattern("Cosmic Leopard", cosmic_leopard, "2ee6d6", "2ee6d6", True),
    Pattern("Checker Pop", checker_pop, "ffe53a", "2fd3ff", False, rough=0.3),
    Pattern("Circuit", circuit, "ff3b3b", "3cf7ff", True),
    Pattern("Rainbow Bands", rainbow_bands, "ffe03a", "b45cff", False, rough=0.35),
    Pattern("Starfield", starfield, "fff6d0", "9fc4ff", True),
    Pattern("Plasma", plasma, "2fe6ff", "ff2fd0", True),
    Pattern("Coral Reef", coral_reef, "ffe14a", "2bb3a8", False, rough=0.55),
    Pattern("Frostbite", frostbite, "e6fbff", "bff4ff", True, rough=0.3),
    Pattern("Gold Leaf", gold_leaf, "fff0a0", "ffcc4d", False, rough=0.32, metal=0.55),
    Pattern("Ultra Camo", ultra_camo, "ff2fb4", "2bff88", True),
    Pattern("Candy Stripe", candy_stripe, "ff3b5c", "ff4f7a", False, rough=0.22),
    Pattern("Void Bloom", void_bloom, "ff4fd8", "ff4fd8", True),
]
