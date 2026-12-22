# Handoff: the generic masculine model

Notes for whoever (a person or a new Claude session) builds the generic
masculine model to match the feminine one. Read the [README](README.md) first
- steps 1–16 there are how the feminine model was made, script by script -
then this, then [`generic_feminine_model/tools/README.md`](generic_feminine_model/tools/README.md).

## The goal

Render **everything** on the generic masculine model - every wardrobe item,
dresses, makeup and the longer, more feminine hair styles included - in
**every animation state** (all 56 of `feminine_model_states.py`), as pixel
art in **128 × 128 and 64 × 64** frames, **right- and left-handed**, from the
same 24 views, for [Larson's Game](https://github.com/Larleeloo/Larsons-Game):
an identical mirror of what the feminine model has, plus what the game needs
to choose between the two bodies.

## Where things stand

* **The feminine model is finished**: `generic_feminine_model/generic_feminine_model.blend`
  (Git LFS) with 52 wardrobe items for 24 sprite slots, three weapons, 56
  states with their cloth baked (`cloth_cache/`, LFS), and every item's
  pixel art in Larson's Game's `assets/sprites/<slot>/<item>_px128/`,
  `_px64/`, `_px128_lh/`, `_px64_lh/` (about 1,344 sheets an item).
* **The masculine model is built** (2026-10-04), the other way round from
  the table below: her finished body is fitted to his shape and everything of
  hers moved onto it (`masculine_model_fit.py`, `masculine_model_transfer.py`;
  the README's *The original masculine model* says how), then her scripts, copied as
  `masculine_model_*.py`, authored his 56 states, weapons and clips on his
  rig - every hand on its grip, nothing out of reach. His working file is
  `generic_masculine_model/generic_masculine_model.blend`.
* **And it is all drawn** (2026-10-05): his cloth baked (`cloth_cache/`,
  56 states and the five clips), every item's pixel art in Larson's Game's
  `assets/sprites_masculine/` and his close-ups in
  `assets/closeups_masculine/`, each item compared with hers. Three things
  were mended on the way, in the scripts as well as his file or sheets: the
  brow and makeup decals are seated on his skin as hers are on hers
  (`masculine_model_transfer.py` - warped, a quarter of his eye makeup had
  sunk under his skin); his longbow shares the arrow's material as hers
  does (`masculine_model_weapons.py`); and an item that shows in none of the
  drawing's sample sheets takes its colours from all of them
  (`masculine_model_pixel_art.py` - his gold pendant, hidden under the
  flannel's collar in every sample, had been drawn grey). The README's *The original masculine model*
  says how to redo an item.
* **The game's side is done**: a sprites folder per body
  (`assets/sprites_masculine/`, `assets/closeups_masculine/`), chosen by the
  body a character wears; the bodies of every folder listed together in the
  Wardrobe.
* **The weapon moves' second version** (2026-10-06 to 10-08, the README's
  step 17): the 47 states with a weapon in hand re-authored for both bodies
  (the axe's crouched sweep kept its first version, and the sword alone -
  no shield - has 11 states of its own in the first version, `*_blade.py`)
  (`feminine_model_armed.py`, `masculine_model_armed.py`), the first kept as
  `Sprite_<State>_v1`, its caches in `cloth_cache_v1/` and its sheets in
  Larson's Game's `assets/animations_v1/` (F9 in the game switches between
  the two). **All of it is drawn**: both bodies' 240 caches baked and all
  55 items of each drawn in the new moves (459,072 sheets, each beside
  its kept first version). To make them again, run `WORK=$HOME/pixel_work_fem
  tools/restart.sh states=redone max=3 renders=2` in
  `generic_feminine_model/`, then `generic_masculine_model/restart.sh
  states=redone max=3 renders=2` - each picks up whatever cache, pass or
  sheet is not there, so run it again after a container restart. Two renders
  at a time, not three: the hair styles' renders grow past 4 GB, and three of
  them with a draw went over the container's ~13.4 GB, so the kernel kept
  killing them (a killed render loses the state it was on).
* **Branches.** This repository's default branch is
  `claude/dazzling-lamport-lq9qq6` (pull requests go there, not to a `main`);
  Larson's Game's is `main`. Start from the latest of both.

## What has to be built (and what carries over)

It is most of the project again. Following the README's steps:

| Feminine step | For him |
|---|---|
| 1–2 skin, rig set-up, springs | import the FBX into a working blend; the Mixamo bone names (`mixamorig:*`) are what every script expects; skin textures and materials; the hair and jiggle springs as wanted |
| 5–8 face | the eyes, mouths, noses, ears, eyebrows and makeup are **separate items cut to her face** (the face is rebuilt with cut-outs they fill) and the emotes' expressions need the **face rig** - his face needs the same treatment, or those items and the emote faces will not exist for him |
| 9 hair | eleven styles in fourteen colours, grown for her head: regrow / refit to his |
| 11 wardrobe | refit all 52 items to his body (a bralette, the laced dress and the briefs on a broader chest and hips; boots on bigger feet); re-weight them to his rig |
| 12 cloth | the five simulated garments (`Pants_ClothSim`, `Shirt_ClothSim`, `LacedShirt`, `LacedDress`, `Cape`): re-tune pins, colliders and the knee guard on the refitted garments; then bake all 56 states (~7 h on four cores for 50 states - the shirt against the jeans is the slow part) |
| 10, 16 animations | the scripts are procedural and measure the rig (`SA.Skel`, `Ctx`: hip height, leg and arm lengths), so they can be re-run; but **the hands' targets are tuned constants for her proportions** - the weapon grips (`AXE_PORT`, `BOW_LOW`, `XB_LOW`, `XB_CROUCH_GRIP`, the axe spin), the emotes' hand marks, the pick-up reach. Every author prints `hands miss the weapon / their marks by up to …`: get those to a few centimetres. `feminine_model_weapons.py` refits the weapons to the hands (`W.posed_grip`) |
| 13–14 passes and pixel art | same scripts, a **separate pass cache** for him; draw with the **same palette** (`palette=pixel_palette.json`) so their colours match; render his first six states before the rest (the drawing samples each item's colour labels from them) |

Much of the code is written for one model (`feminine_model_*.py` names,
object names like `tripo_node_bae24199`, the blend's file name). Decide early
whether to generalise the scripts (a model setting) or copy them as
`masculine_model_*.py`; `tools/` already takes `MODEL_DIR`, `PREFIX` and
`BLEND` settings for either.

## Decide these first

1. **How the game tells the bodies apart.** Every item needs a masculine set
   of sheets, so the game needs a body-type dimension it does not have: its
   `SpriteLibrary` finds a sheet by slot, item folder and style
   (`<item>`, `<item>_px128`, `_px64`, `_lh`), and the wardrobe has one body.
   Options: a body suffix in the folder (`hair/bob_m_px128`), or a sprites
   root per body (`assets/sprites/` and `assets/sprites_masculine/`), the
   wardrobe's body item choosing which. Settle it before rendering, since it
   decides where the sheets go.
2. **The face.** The full face rig and swappable features for him (needed for
   the face items and the emote expressions), or not.
3. **Cutscene close-ups** (step 15) for him too, or only the game sprites.
4. **His reference outfit** - each slot's first item, which every other layer
   is cut against (`feminine_model_sprites.REFERENCE`).
5. **The crouch walk's sword.** In hers the sword is held upright before the
   face (a guard). The user was offered pointing it forward and had not
   decided; for him it could be done either way from the start.

## Decided

Settled with the user on 2026-10-04:

1. **A sprites root per body.** His sheets go in Larson's Game's
   `assets/sprites_masculine/`, with the same slot and item folder names as
   hers in `assets/sprites/` (`hair/bob_px128/`, `shirt/laced_dress_px64_lh/`,
   ...); his body item is `body/masculine`. The wardrobe's body item chooses
   the root, so one `config/wardrobe.json` names the same items on either
   body. The pipeline writes there with `GAME=.../assets/sprites_masculine`;
   his close-ups go in `assets/closeups_masculine/` the same way.
2. **The full face**: his face rebuilt with cut-outs, the eyes, mouths, noses,
   ears, eyebrows and makeup cut to it as separate items, and the face rig
   with its expression poses (steps 5-8 for him).
3. **Close-ups too**, after the game sprites: his five conversation clips and
   their close-up layers.
4. **His reference outfit is hers**: `feminine_model_sprites.REFERENCE` as it
   is (flannel, jeans, bralette, ankle boots, long waves, sun hat, ...), so
   every layer of his is cut as hers is.
5. **The crouch walks' sword is held upright before the face**, a guard, as
   in hers.

And with them:

* **He is 1.80 m tall**, at her scale (1 unit = 1.70 m, so 1.059 units), so
  the camera, the weapons and every real size carry over unchanged.
* **The scripts are copied**, as `masculine_model_*.py` in
  `generic_masculine_model/`, and run through `tools/` with `MODEL_DIR`,
  `PREFIX=masculine_model` and `BLEND`; hers stay as they are.

## Running the long part

`generic_feminine_model/tools/pipeline.py` (with `restart.sh`) runs the cloth
bakes and every item's passes and drawing unattended, resuming from the files
after anything stops it; its README explains the memory limits, the order and
the dependencies (an item waits for what it is cut against and for its
left-handed twin). Check motion with `tools/preview.py` before baking, and the
drawn result with `tools/contact_sheet.py` and in the game.

## Lessons from the feminine run

* **The container restarts** - four times in two days - and stops every
  process. Make everything resumable (the bake's `resume`, the renderer's
  skip of saved views, the scheduler's reading of files), launch long jobs
  detached (`setsid nohup … < /dev/null &`), and commit and push finished
  work often. Scratch space does not carry over to a new session: what is
  needed again belongs in the repository.
* **Memory** (~14 GB limit): see the tools' README. Three heavy jobs, at most
  two of them renders.
* **Disk**: ~20 GB free after cleaning. The pass cache for 50 states was
  ~4 GB, the game's new sheets 283 MB (plus as much again in its `.git`),
  each commit of the blend another ~180 MB of LFS objects, the cloth caches
  ~0.5 GB.
* **Speed-ups already in the scripts**: the passes renderer reads the EXR in
  one numpy call, reduces 2 × 2 by strided adds, renders to `/dev/shm`, and
  no longer switches lights on and off per view (that rebuilt the scene each
  time); the drawing's 2 × 2 reduction is strided adds too. Both give the
  same output bit for bit.
* **What is drawn where** (`feminine_model_states.renders`): worn items in
  every state; the sword and shield only in the sword stance's; each weapon
  only in its stance's; nothing carried in the emotes and pick-ups.
* **The game's side** of a new state: `AnimState` (stance, speed, fallback),
  `Stance` (which state each move is), `Player` (the state machine) - and its
  tests (`./gradlew test --offline`). Screenshots: `xvfb-run ./gradlew run
  -Dlarsons.script="…"` (see its README); on a busy machine wait ~4 s after
  `state X` before `shot`, since the previous stack is held while sheets load.
* **Shell habits that bit**: `pgrep -f` matches the shell that runs it (filter
  `ps` output instead); chained `sleep`s are refused by the harness (wait with
  an `until` loop or a background job); the system `python3` has no numpy or
  Pillow.

## A suggested order

1. Settle the decisions above; plan the game change.
2. Import the FBX, set up the working blend, skin; build or adapt the face.
3. Refit the wardrobe and the hair; check them with `tools/preview.py`.
4. Author the first six and the 50 new states on his rig; tune the hand
   targets until the misses are small; preview every state.
5. Bake the cloth; render and draw with `tools/restart.sh`, first six first.
6. The game's body choice; verify every stance in the demo; docs; commit and
   push as you go.
