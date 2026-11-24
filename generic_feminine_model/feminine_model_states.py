"""
Every animation state of the feminine model's game sprites, in one table that
the Blender scripts (feminine_model_sprite_actions.py and feminine_model_moves.py
author them, feminine_model_cloth_bake.py bakes their cloth, the renderers
render them) and the pixel-art step (plain Python) all read.

A state is

  name      the file-name segment of its sheets, <name>_<elevation>_<direction>.png
  frames    its length at 30 fps
  loops     whether it repeats (otherwise it plays once and holds its last frame)
  stance    the weapon it is played with: "sword" (the wardrobe's own carry
            items - the sword and shield), "blade" (the wardrobe's own with no
            shield: the sword alone), "axe" (the two-handed battle axe), "bow",
            "crossbow", "staff" (the crystal staff), "wand", "mace" or "dagger"
            (the one-handed weapons); "free" - the hands are empty, nothing
            carried is drawn (the emotes and the pick-ups); "all" - played
            with whatever is in the hands, every carried item drawn in it
            (the dash and the roll: the weapon held in the fist)
  speed     metres per second the game moves the character at while it plays
            (locomotion), else 0
  fallback  the state the game shows instead where a character has no sheet
            for this one (a 512-pixel rendered set made before it existed)

Larson's Game reads the same table from its AnimState enum.
"""

FPS = 30

# name, frames, loops, stance, speed, fallback
TABLE = [
    # --- the first six: idle at rest, walk, run, sprint, jump, the sword's slash
    ("idle", 60, True, "sword", 0.0, None),
    ("walk", 28, True, "sword", 1.7, None),
    ("run", 20, True, "sword", 4.2, None),
    ("sprint", 16, True, "sword", 7.0, None),
    ("jump", 27, False, "sword", 0.0, None),
    ("attack", 18, False, "sword", 0.0, None),
    # --- crouching, with the sword and shield
    ("crouch_idle", 48, True, "sword", 0.0, "idle"),
    ("crouch_walk", 32, True, "sword", 0.9, "walk"),
    ("crouch_walk_fast", 24, True, "sword", 1.8, "walk"),
    # --- reaching down for something, standing and crouched (empty hands)
    ("pickup", 30, False, "free", 0.0, "idle"),
    ("crouch_pickup", 30, False, "free", 0.0, "crouch_idle"),
    # --- emotes (empty hands)
    ("emote_laugh", 48, False, "free", 0.0, "idle"),
    ("emote_cry", 60, False, "free", 0.0, "idle"),
    ("emote_surprise", 36, False, "free", 0.0, "idle"),
    ("emote_angry", 48, False, "free", 0.0, "idle"),
    # --- the sword (the light weapon) and the shield
    ("spin_attack", 24, False, "sword", 0.0, "attack"),
    ("parry", 18, False, "sword", 0.0, "attack"),
    ("shield_ready", 30, True, "sword", 0.0, "idle"),
    ("shield_bash", 20, False, "sword", 0.0, "attack"),
    # --- the two-handed battle axe (the heavy weapon)
    ("axe_idle", 48, True, "axe", 0.0, "idle"),
    ("axe_walk", 28, True, "axe", 1.7, "walk"),
    ("axe_run", 20, True, "axe", 4.2, "run"),
    ("axe_sprint", 16, True, "axe", 7.0, "sprint"),
    ("axe_crouch_idle", 48, True, "axe", 0.0, "crouch_idle"),
    ("axe_crouch_walk", 32, True, "axe", 0.9, "crouch_walk"),
    ("axe_attack", 24, False, "axe", 0.0, "attack"),
    ("axe_heavy_attack", 32, False, "axe", 0.0, "axe_attack"),
    ("axe_spin_attack", 30, False, "axe", 0.0, "axe_attack"),
    ("axe_crouch_attack", 24, False, "axe", 0.0, "axe_attack"),
    ("axe_parry", 18, False, "axe", 0.0, "parry"),
    ("axe_block", 30, True, "axe", 0.0, "axe_idle"),
    # --- the bow
    ("bow_idle", 48, True, "bow", 0.0, "idle"),
    ("bow_walk", 28, True, "bow", 1.7, "walk"),
    ("bow_run", 20, True, "bow", 4.2, "run"),
    ("bow_sprint", 16, True, "bow", 7.0, "sprint"),
    ("bow_crouch_idle", 48, True, "bow", 0.0, "crouch_idle"),
    ("bow_crouch_walk", 32, True, "bow", 0.9, "crouch_walk"),
    ("bow_draw", 24, False, "bow", 0.0, "bow_idle"),
    ("bow_fire", 18, False, "bow", 0.0, "bow_idle"),
    ("bow_crouch_draw", 24, False, "bow", 0.0, "bow_crouch_idle"),
    ("bow_crouch_fire", 18, False, "bow", 0.0, "bow_crouch_idle"),
    ("bow_parry", 18, False, "bow", 0.0, "parry"),
    ("bow_block", 30, True, "bow", 0.0, "bow_idle"),
    # --- the crossbow
    ("crossbow_idle", 48, True, "crossbow", 0.0, "idle"),
    ("crossbow_walk", 28, True, "crossbow", 1.7, "walk"),
    ("crossbow_run", 20, True, "crossbow", 4.2, "run"),
    ("crossbow_sprint", 16, True, "crossbow", 7.0, "sprint"),
    ("crossbow_crouch_idle", 48, True, "crossbow", 0.0, "crouch_idle"),
    ("crossbow_crouch_walk", 32, True, "crossbow", 0.9, "crouch_walk"),
    ("crossbow_fire", 30, False, "crossbow", 0.0, "crossbow_idle"),
    ("crossbow_crouch_fire", 30, False, "crossbow", 0.0, "crossbow_crouch_idle"),
    ("crossbow_parry", 18, False, "crossbow", 0.0, "parry"),
    ("crossbow_block", 30, True, "crossbow", 0.0, "crossbow_idle"),
    # --- the weapons' jumps (after the rest, so no other state moves on the timeline)
    ("axe_jump", 27, False, "axe", 0.0, "jump"),
    ("bow_jump", 27, False, "bow", 0.0, "jump"),
    ("crossbow_jump", 27, False, "crossbow", 0.0, "jump"),
    # --- the sword alone, no shield: the first version of the sword stance's
    # moves (their second version holds the shield up), kept as states of their
    # own - each action a copy of Sprite_<State>_v1 (feminine_model_blade.py)
    ("blade_idle", 60, True, "blade", 0.0, "idle"),
    ("blade_walk", 28, True, "blade", 1.7, "walk"),
    ("blade_run", 20, True, "blade", 4.2, "run"),
    ("blade_sprint", 16, True, "blade", 7.0, "sprint"),
    ("blade_jump", 27, False, "blade", 0.0, "jump"),
    ("blade_attack", 18, False, "blade", 0.0, "attack"),
    ("blade_crouch_idle", 48, True, "blade", 0.0, "crouch_idle"),
    ("blade_crouch_walk", 32, True, "blade", 0.9, "crouch_walk"),
    ("blade_crouch_walk_fast", 24, True, "blade", 1.8, "crouch_walk_fast"),
    ("blade_spin_attack", 24, False, "blade", 0.0, "spin_attack"),
    ("blade_parry", 18, False, "blade", 0.0, "parry"),
    # --- the crystal staff (feminine_model_staff.py), in the right hand - both
    # hands on it to fight: a thrust of the crystal (its attack), a two-handed
    # slam into the ground, a twirling spin, a low sweep, a parry and a guard
    ("staff_idle", 48, True, "staff", 0.0, "idle"),
    ("staff_walk", 28, True, "staff", 1.7, "walk"),
    ("staff_run", 20, True, "staff", 4.2, "run"),
    ("staff_sprint", 16, True, "staff", 7.0, "sprint"),
    ("staff_crouch_idle", 48, True, "staff", 0.0, "crouch_idle"),
    ("staff_crouch_walk", 32, True, "staff", 0.9, "crouch_walk"),
    ("staff_jump", 27, False, "staff", 0.0, "jump"),
    ("staff_attack", 24, False, "staff", 0.0, "attack"),
    ("staff_heavy_attack", 32, False, "staff", 0.0, "staff_attack"),
    ("staff_spin_attack", 30, False, "staff", 0.0, "staff_attack"),
    ("staff_crouch_attack", 24, False, "staff", 0.0, "staff_attack"),
    ("staff_parry", 18, False, "staff", 0.0, "parry"),
    ("staff_block", 30, True, "staff", 0.0, "staff_idle"),
    # --- the wand (feminine_model_one_handed.py), in the right hand: casts - a
    # flick at the enemy, a great cast with both hands, a casting turn, a flick
    # from the crouch, a ward thrown up and a ward held
    ("wand_idle", 48, True, "wand", 0.0, "idle"),
    ("wand_walk", 28, True, "wand", 1.7, "walk"),
    ("wand_run", 20, True, "wand", 4.2, "run"),
    ("wand_sprint", 16, True, "wand", 7.0, "sprint"),
    ("wand_crouch_idle", 48, True, "wand", 0.0, "crouch_idle"),
    ("wand_crouch_walk", 32, True, "wand", 0.9, "crouch_walk"),
    ("wand_jump", 27, False, "wand", 0.0, "jump"),
    ("wand_attack", 24, False, "wand", 0.0, "attack"),
    ("wand_heavy_attack", 32, False, "wand", 0.0, "wand_attack"),
    ("wand_spin_attack", 30, False, "wand", 0.0, "wand_attack"),
    ("wand_crouch_attack", 24, False, "wand", 0.0, "wand_attack"),
    ("wand_parry", 18, False, "wand", 0.0, "parry"),
    ("wand_block", 30, True, "wand", 0.0, "wand_idle"),
    # --- the mace (feminine_model_one_handed.py), in the right hand: an overhand
    # smash, a two-handed smash into the ground, a spin, a low sweep, a parry
    # with the haft and the haft held across in both hands
    ("mace_idle", 48, True, "mace", 0.0, "idle"),
    ("mace_walk", 28, True, "mace", 1.7, "walk"),
    ("mace_run", 20, True, "mace", 4.2, "run"),
    ("mace_sprint", 16, True, "mace", 7.0, "sprint"),
    ("mace_crouch_idle", 48, True, "mace", 0.0, "crouch_idle"),
    ("mace_crouch_walk", 32, True, "mace", 0.9, "crouch_walk"),
    ("mace_jump", 27, False, "mace", 0.0, "jump"),
    ("mace_attack", 24, False, "mace", 0.0, "attack"),
    ("mace_heavy_attack", 32, False, "mace", 0.0, "mace_attack"),
    ("mace_spin_attack", 30, False, "mace", 0.0, "mace_attack"),
    ("mace_crouch_attack", 24, False, "mace", 0.0, "mace_attack"),
    ("mace_parry", 18, False, "mace", 0.0, "parry"),
    ("mace_block", 30, True, "mace", 0.0, "mace_idle"),
    # --- the dagger (feminine_model_one_handed.py), in the right hand, the left
    # up as a guard: a thrust, a slash and a lunge, a spinning slash, a rising
    # stab from the crouch, a parry and a guard
    ("dagger_idle", 48, True, "dagger", 0.0, "idle"),
    ("dagger_walk", 28, True, "dagger", 1.7, "walk"),
    ("dagger_run", 20, True, "dagger", 4.2, "run"),
    ("dagger_sprint", 16, True, "dagger", 7.0, "sprint"),
    ("dagger_crouch_idle", 48, True, "dagger", 0.0, "crouch_idle"),
    ("dagger_crouch_walk", 32, True, "dagger", 0.9, "crouch_walk"),
    ("dagger_jump", 27, False, "dagger", 0.0, "jump"),
    ("dagger_attack", 24, False, "dagger", 0.0, "attack"),
    ("dagger_heavy_attack", 32, False, "dagger", 0.0, "dagger_attack"),
    ("dagger_spin_attack", 30, False, "dagger", 0.0, "dagger_attack"),
    ("dagger_crouch_attack", 24, False, "dagger", 0.0, "dagger_attack"),
    ("dagger_parry", 18, False, "dagger", 0.0, "parry"),
    ("dagger_block", 30, True, "dagger", 0.0, "dagger_idle"),
    # --- the dodges (feminine_model_dodge.py), played in every stance with
    # whatever is in her hands: the dash, a low burst forward with the arms swept
    # back, and the combat roll, a dive into a shoulder roll and up again - its
    # first DODGE_SHARED frames the dash's own, so the game can turn a dash into
    # a roll while the dodge key is held without a jump in the picture
    ("dash", 12, False, "all", 0.0, "sprint"),
    ("roll", 22, False, "all", 0.0, "dash"),
    # --- aiming up (feminine_model_aim_up.py): the ranged attacks again, the
    # shot leaving AIM_UP_DEGREES higher - each its source state's frames with
    # the upper body leant back from the waist (the T of the shoulders and the
    # arms kept, as an archer shoots uphill); the game plays one for a target
    # well above her
    ("bow_draw_up", 24, False, "bow", 0.0, "bow_draw"),
    ("bow_fire_up", 18, False, "bow", 0.0, "bow_fire"),
    ("crossbow_fire_up", 30, False, "crossbow", 0.0, "crossbow_fire"),
    ("staff_attack_up", 24, False, "staff", 0.0, "staff_attack"),
    ("wand_attack_up", 24, False, "wand", 0.0, "wand_attack"),
    # --- climbing (feminine_model_climb.py), empty hands: hand over hand and
    # foot over foot up a rock face, in place - the game carries her up it
    ("climb", 32, True, "free", 0.0, "idle"),
    # --- the top of a climb (feminine_model_ledge.py), empty hands: stepping up
    # over the lip from hanging by the hands, and stepping down over it to hang
    # by them (the same move the other way round) - in place, the game carrying
    # her along the move's PATH
    ("ledge_up", 36, False, "free", 0.0, "climb"),
    ("ledge_down", 36, False, "free", 0.0, "climb"),
    # --- riding (feminine_model_ride.py), empty hands on the reins: sitting the
    # saddled horse (creatures/animals.py's horse_saddled) at a stand and a
    # walk - one walk stride long, the hips going with it - and up off the seat,
    # leant forward over its neck at a gallop - one stride long. In place: the
    # game draws her over the horse, at its seat (ride.json), and moves them
    # both. She is cut against the horse (MOUNTED: its mesh a holdout), and
    # her clothes fall over it
    ("ride", 24, True, "free", 0.0, "crouch_idle"),
    ("ride_run", 18, True, "free", 0.0, "ride"),
    # --- the jump attack (feminine_model_jump_attack.py), played in every stance
    # with whatever is in her hands: a plunging strike from the air - the weapon
    # drawn up over her head, driven down as she falls (the game holds its
    # PLUNGE_HOLD frame while she drops) and struck into the ground as she lands
    # in a crouch, then up ready
    ("jump_attack", 24, False, "all", 0.0, "jump"),
    # --- swimming (feminine_model_swim.py), empty hands (the weapon stowed):
    # treading water upright, the breaststroke on the surface, the head up, and
    # under the water, lying flat - in place, the game moving her
    ("swim_idle", 32, True, "free", 0.0, "idle"),
    ("swim", 28, True, "free", 1.2, "swim_idle"),
    ("swim_under", 32, True, "free", 1.0, "swim"),
    # --- at rest (feminine_model_moves.py author_rest), empty hands: standing
    # easy, as someone waits - the weight on one leg and then the other, the
    # free knee soft, the arms hanging loose with the fingers half curled, two
    # slow breaths, a look off to the side and back, a blink. The main menu's
    # idle, the wardrobe's close-up and anyone's idle with nothing in hand
    ("rest", 90, True, "free", 0.0, "idle"),
    # --- in the air (feminine_model_air.py), played in every stance with whatever is
    # in her hands (after the rest, so no other state moves on the timeline): the
    # double jump - a tucked front flip off nothing, ending in the fall's first
    # pose - and the fall, a loop, the legs treading the air and the arms out
    # wide; in place, the game carrying the body up and down
    ("double_jump", 20, False, "all", 0.0, "jump"),
    ("fall", 20, True, "all", 0.0, "jump"),
    # --- felling a tree (feminine_model_chop.py), with the battle axe (after the air, so
    # no other state moves on the timeline): a woodcutter's blow into a standing trunk
    # straight ahead of her, nearly level at hip height - the axe drawn back over the
    # right shoulder, swung across, a beat with the bit in the wood, wrenched free and
    # back to the ready. The game plays it once a blow, again while the key is held
    ("axe_chop", 28, False, "axe", 0.0, "axe_attack"),
]
# the states played on the horse: rendered with it as a holdout, baked with it as a collider
MOUNTED = ("ride", "ride_run")

# the aim-up states and the state each is made from (feminine_model_aim_up.py)
AIM_UP = {r[0]: r[5] for r in TABLE if r[0].endswith("_up")}
AIM_UP_DEGREES = 40.0

FIRST_SIX = [r[0] for r in TABLE[:6]]
NEW = [r[0] for r in TABLE[6:]]
# The states re-authored by feminine_model_armed.py (the second version of every
# state with a weapon in hand - all but the bow's and the crossbow's parries and
# the axe's crouched sweep, whose first version was liked better, and the sword
# alone's, which are the first version, and the staff's and the one-handed
# weapons' and the dodges', made after them); their first versions are kept as
# Sprite_<State>_v1 (feminine_model_keep_v1.py)
KEPT_FIRST = ("bow_parry", "crossbow_parry", "axe_crouch_attack")
ONE_HANDED = ("wand", "mace", "dagger")
REDONE = [r[0] for r in TABLE if r[3] not in ("free", "blade", "staff", "all") + ONE_HANDED
          and r[0] not in KEPT_FIRST and r[0] not in AIM_UP]
# The crystal staff's states (feminine_model_staff.py, made after the rest: one version)
STAFF = [r[0] for r in TABLE if r[3] == "staff" and r[0] not in AIM_UP]
# The one-handed weapons' states (feminine_model_one_handed.py, made after the staff's: one version)
WAND = [r[0] for r in TABLE if r[3] == "wand" and r[0] not in AIM_UP]
MACE = [r[0] for r in TABLE if r[3] == "mace"]
DAGGER = [r[0] for r in TABLE if r[3] == "dagger"]
# The dodges (feminine_model_dodge.py, made after the one-handed weapons: one version)
DODGE = [r[0] for r in TABLE if r[3] == "all" and r[0] in ("dash", "roll")]
# the frames the roll shares with the dash: the push-off (the game decides
# dash or roll by then)
DODGE_SHARED = 5
# a stance's name for all its states (states=wand,mace on the command lines)
STANCE_STATES = {st: [r[0] for r in TABLE if r[3] == st and r[0] not in AIM_UP] for st in ("staff",) + ONE_HANDED}
STANCE_STATES["aim_up"] = list(AIM_UP)
# The sword alone's states: the first version of these sword-stance states
BLADE = {r[0]: r[0][len("blade_"):] for r in TABLE if r[3] == "blade"}
STATE = {r[0]: dict(frames=r[1], loops=r[2], stance=r[3], speed=r[4], fallback=r[5]) for r in TABLE}

# which carried items each stance draws (slot -> item); "sword" draws the wardrobe's own
STANCE_ITEMS = {
    "axe": {"carry_right": "battle_axe"},
    "bow": {"carry_left": "longbow"},
    "crossbow": {"carry_right": "crossbow"},
    "staff": {"carry_right": "crystal_staff"},
    "wand": {"carry_right": "wand"},
    "mace": {"carry_right": "mace"},
    "dagger": {"carry_right": "dagger"},
}


def frames(name):
    return STATE[name]["frames"]


def sheet_columns(n):
    """Frames per row of an n-frame sheet: the smallest divisor of n at least
    its square root, so the grid is full and about square."""
    for d in range(1, n + 1):
        if n % d == 0 and d * d >= n:
            return d
    return n


def timeline():
    """(name, frames, loops, start) for the NLA master timeline: the first six
    where they always were (1, 101, ..., 501), the conversation clips' range
    (701..1190) left to them, and every other state after them, each at the
    next multiple of ten with a ten-frame gap."""
    out = []
    starts = {"idle": 1, "walk": 101, "run": 201, "sprint": 301, "jump": 401, "attack": 501}
    nxt = 1301
    for name, n, loops, *_ in TABLE:
        if name in starts:
            s = starts[name]
        else:
            s = nxt
            nxt = ((s + n + 10 + 9) // 10) * 10 + 1
        out.append((name, n, loops, s))
    return out


def items_for(stance):
    """The carried items a stance's states are rendered for (slot/item keys),
    None for the wardrobe's own (the sword stance's every carried item - the
    sword alone's, every one but the shields; the dodges', every one)."""
    if stance == "free":
        return []
    if stance in ("sword", "blade", "all"):
        return None
    return [f"{slot}/{item}" for slot, item in STANCE_ITEMS[stance].items()]


def renders(key, state):
    """Whether item `key` (slot/item) is drawn in `state`: whatever is worn in
    every state; a carried item only in its stance's states - a stance's weapon
    in that stance's, the wardrobe's own (the sword, the shield) in the sword
    stance's, and in the sword alone's but for the shields; the one-handed
    weapons in their own stances' and the sword stance's - every carried
    item in the dodges' (played with whatever is in the hands), and nothing
    carried in the free states'."""
    slot, item = key.split("/", 1)
    if slot not in ("carry_left", "carry_right"):
        return True
    stance = STATE[state]["stance"]
    if stance == "all":
        return True
    own = next((s for s, m in STANCE_ITEMS.items() if m.get(slot) == item), None)
    if own is None and stance == "blade":
        return not item.endswith("shield")
    # the one-handed weapons are also held with a shield: in the sword
    # stance's states, in the sword's place (rendered cut against the round
    # shield: SHIELD_HAND, feminine_model_sprites.py)
    if own in ONE_HANDED and stance == "sword":
        return True
    return stance == (own or "sword")
