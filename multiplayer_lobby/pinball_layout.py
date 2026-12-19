"""
The pinball tables' measures, shared by arcade_room.py (each cabinet and its playfield's walls, posts and
bumpers), arcade_art.py's pinball_art (each playfield's art round its inserts, its backglass) and
pinball_props.py (what moves and lights up on them) - as Larsons-Multiplayer-Game has them in its
pinball/Playfield (the playfield), pinball/PinballTable (the marks) and mp/PinballProps (the cabinet, the
inserts, the score). The two must agree: the ball bounces off the walls the game knows, where the room
draws them.

On a playfield: u across it to the right of its player, w up it from its foot (the drain, under the
apron), h straight out of it, in metres; it rises SLOPE degrees toward its back. The main area runs from
LEFT to RIGHT, the shooter lane right of it (its wall at LANE_WALL_U) to OUTER, the arch over the top a
half circle from LEFT round to OUTER.

(no Blender needed: plain numbers)
"""

import math

# ------------------------------------------------------------------ the playfield (pinball/Playfield)

SLOPE = 6.5
COS, SIN = math.cos(math.radians(SLOPE)), math.sin(math.radians(SLOPE))
BALL = 0.0135
LEFT, RIGHT, OUTER = -0.235, 0.235, 0.276
LANE_WALL_U, LANE_WALL_R = 0.238, 0.003
SHOOTER_U = (LANE_WALL_U + LANE_WALL_R + OUTER) / 2
LANE_TOP = 0.80
GATE = (LANE_WALL_U + LANE_WALL_R, 0.800, OUTER, 0.836)
LENGTH = 1.07
ARCH_U, ARCH_R = (LEFT + OUTER) / 2, (OUTER - LEFT) / 2
ARCH_W = LENGTH - ARCH_R
FOOT, DRAIN = -0.06, -0.035
PLUNGER_TIP, PULL_DIST = 0.020, 0.045
FLIPPER_U, FLIPPER_W, FLIPPER_L, FLIPPER_R0, FLIPPER_R1 = -0.088, 0.115, 0.072, 0.0125, 0.0065
FLIPPER_REST = -28.0
INLANE = (-0.198, 0.210, -0.100, 0.138)
GUIDE_U, GUIDE_W0, GUIDE_W1, GUIDE_R = -0.199, 0.210, 0.300, 0.004
JUT_U, JUT_W0, JUT_W1, JUT_FOOT = -0.212, 0.425, 0.352, 0.322
SLING = ((-0.160, 0.330), (-0.160, 0.227), (-0.1076, 0.1885))
SLING_POST = 0.006
BUMPERS = ((-0.105, 0.745), (0.045, 0.765), (-0.030, 0.648))
BUMPER_R = 0.032
LANE_GUIDES = (-0.105, -0.045, 0.015, 0.075)
LANE_W0, LANE_W1, LANE_SWITCH_W = 0.905, 0.965, 0.935
TARGET_U, BANK_U = -0.214, -0.219
TARGETS = ((0.452, 0.482), (0.487, 0.517), (0.522, 0.552))
STANDUP_U = 0.214
STANDUPS = ((0.468, 0.500), (0.508, 0.540))
SAUCER_U, SAUCER_W = 0.150, 0.590
LANE_LOW_W = 0.255
# the walls either side of the drop targets (a deflector over the bank, off the left wall) and of the standups
TARGET_WALLS = ((LEFT, 0.576), (TARGET_U, TARGETS[2][1] + 0.004), (TARGET_U, TARGETS[0][0] - 0.004), (LEFT, 0.430))
STANDUP_WALLS = ((RIGHT, 0.552), (STANDUP_U, STANDUPS[1][1] + 0.004), (STANDUP_U, STANDUPS[0][0] - 0.004),
                 (RIGHT, 0.452))

# ------------------------------------------------------------------ the cabinet (mp/PinballProps)

# its sides (outside, u), its middle, its front (w)
CAB_LEFT, CAB_RIGHT, CAB_FRONT = -0.315, 0.356, -0.175
CAB_MID = (CAB_LEFT + CAB_RIGHT) / 2
# the flipper buttons in its sides: how far out of them, how far up the table (w) and below the playfield (h)
BUTTON_OUT, BUTTON_W, BUTTON_H = 0.012, -0.10, -0.035
# the backbox's face (along the floor from the mark, toward the table's back); the score's digits on it (their
# middle's height over the mark, how tall and wide each is, how far apart), the first's u, the ball's digit's u
HEAD_ALONG, SCORE_RISE, DIGIT_H, DIGIT_W, DIGIT_STEP = 1.05, 0.31, 0.06, 0.034, 0.048
SCORE_U0, BALL_DIGIT_U = CAB_MID - 0.235, CAB_MID + 0.215
SCORE_DIGITS = 8

# ------------------------------------------------------------------ the inserts (mp/PinballProps)

INSERT_R = 0.011
LANE_LIGHTS = tuple(((LANE_GUIDES[i] + LANE_GUIDES[i + 1]) / 2, 0.885) for i in range(3))
MULT_LIGHTS = ((-0.069, 0.405), (-0.023, 0.405), (0.023, 0.405), (0.069, 0.405))
TARGET_LIGHTS = tuple((TARGET_U + 0.026, (a + b) / 2) for a, b in TARGETS)
STANDUP_LIGHTS = tuple((STANDUP_U - 0.026, (a + b) / 2) for a, b in STANDUPS)
LOCK_LIGHT = (SAUCER_U - 0.032, SAUCER_W - 0.052)
JACKPOT_LIGHT = (SAUCER_U - 0.085, SAUCER_W - 0.105)
EXTRA_LIGHT = (SAUCER_U + 0.012, SAUCER_W - 0.075)
AGAIN_LIGHT = (0.0, 0.052)
LOW_LIGHTS = (((LEFT + GUIDE_U) / 2, 0.232), ((GUIDE_U + SLING[1][0]) / 2, 0.232),
              (-(GUIDE_U + SLING[1][0]) / 2, 0.232), (-(LEFT + GUIDE_U) / 2, 0.232))

# ------------------------------------------------------------------ in the room (pinball/PinballTable)

# Each table faces +x (its player toward the right wall, so u is +z): its mark - the playfield's point between
# the flippers' feet (u = 0, w = 0), at the playfield's height there - at (MARK_X, MARK_Y, z) for each z in
# MARK_Z (the cabinets' middles 1.1 m apart); where its player stands, along the floor from the mark (STAND: in
# front of the cabinet, facing up the table)
MARK_X, MARK_Y = 13.62, 0.88
MARK_Z = tuple(round(z - CAB_MID, 4) for z in (-4.3, -3.2, -2.1))
STAND = -0.42
# the cabinet's back (along the floor from the mark: its body and the backbox reach this far toward the wall)
CAB_BACK = 1.30
# how far above the playfield the cabinet's sides (and the glass under their rails) reach
SIDE_TOP, GLASS_H = 0.072, 0.066

# the three tables' looks (pinball/Playfield.Theme): the name on the backglass and the panel, the main colour and
# the second (0..255)
THEMES = (
    ("Neon Nights", (255, 64, 190), (140, 64, 255)),
    ("Star Voyager", (51, 242, 255), (90, 128, 255)),
    ("Hot Rod", (255, 209, 38), (255, 90, 20)),
)


def along(w, h):
    """How far along the floor (toward the table's back) the playfield's point (w, h) is from the mark."""
    return w * COS - h * SIN


def rise(w, h):
    """How high over the mark the playfield's point (w, h) is."""
    return w * SIN + h * COS
