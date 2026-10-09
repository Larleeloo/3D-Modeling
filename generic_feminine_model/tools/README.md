# Tools for the long runs

Helpers for making and checking the game's pixel art, used to make the
feminine model's 56 states and kept here so the next model (the generic
masculine one) can use them. Everything runs with the **bpy module's Python**
(`/opt/bpy52/bin/python` in the cloud containers: Blender 5.2 as a Python
module, with numpy and Pillow; there is no `blender` binary, and the system
`python3` has neither numpy nor Pillow).

| Tool | What it does |
|---|---|
| `run_in_blender.sh BLEND MODULE LOG [args]` | opens `BLEND`, runs `MODULE.main()` with the args after `--` (as `blender -b ... --python ... -- args` would), logs to `LOG`, which ends with `=== DONE ===` and `exit <status>` |
| `preview.py` | Cycles contact sheets of states (the body in briefs, bralette and boots, one hair style, plus whatever objects you name) - to look at motion before baking or rendering anything; run through `run_in_blender.sh` |
| `pipeline.py status / bake / run` | the cloth bakes and every item's passes and drawing, unattended and resumable (see below) |
| `restart.sh [states=...]` | starts whichever of the bakes and the scheduler is not running, detached - run it after every container restart |
| `contact_sheet.py OUT SIZE CELLS` | stacks the drawn sheets of an outfit (Larson's Game's `config/wardrobe.json` by default) in the game's draw order: a state as the game will show it, or a picture for the docs |
| `ab_preview.py OUT [states=] [versions=v1,new] [views=] [zoom=] ...` | close-up Cycles contact sheets (`.png`) or side-by-side videos (`.mp4`, `.gif`) of states - with `versions=v1,new` a state's first version (`Sprite_<State>_v1`) beside its second, to compare; run through `run_in_blender.sh` |
| `armed_preview.py OUT states=... [as ab_preview]` | authors states with `<prefix>_armed.py` into the open file without saving it, then previews them: the loop for tuning a move |

```bash
T=generic_feminine_model/tools
# look at two states from two views, every fourth frame, with the axe
$T/run_in_blender.sh generic_feminine_model/generic_feminine_model.blend preview /tmp/pv.log \
    /tmp/pv.png states=axe_attack,axe_jump step=4 views=side:se,side:e show=BattleAxe
# where the pixel art stands; then start (or resume) it
/opt/bpy52/bin/python $T/pipeline.py status states=axe_jump,bow_jump
$T/restart.sh states=axe_jump,bow_jump
tail -f /tmp/pixel_work/logs/pipeline.log
# check the result as the game stacks it (frames from 0)
/opt/bpy52/bin/python $T/contact_sheet.py /tmp/jumps.png 128 axe_jump:middle_se:0,axe_jump:middle_se:11
```

## pipeline.py

`status` reports the cloth caches and, per item, drawn / rendered-and-waiting
/ to render. `bake` starts the cloth bakes the asked-for states still need,
split over up to four processes balanced by simulated frames (each skips the
caches that are already whole) and returns. `run` is the scheduler: it renders
each item's passes and draws its sheets, and finishes when everything asked
for is drawn.

It reads what is done from the files every time - the passes in the cache,
the sheets in Larson's Game, the `.pc2` caches - so nothing is lost to a
restart but the work in flight: a render loses the state it was on, a draw
resumes at the first state it had not finished, a bake redoes the garment
and state it was in.

Settings (environment): `MODEL_DIR` (the scripts, default the folder above
`tools/`), `PREFIX` (`feminine_model`), `BLEND`, `GAME` (Larson's Game's
`assets/sprites`, default beside this repository), `WORK` (logs,
`/tmp/pixel_work`), `CACHE` (the passes, `$WORK/pxcache`), `BPY`. Keep **one
cache per model**: the drawing samples each item's colour labels and variants
from its first six states' passes, so render those first and keep them.

What it knows, learned the hard way:

* **Memory.** The container's limit is about 14 GB and the kernel kills the
  biggest process beyond it (`dmesg | grep Killed`). A render holds the whole
  blend and grows to ~4 GB on the hair and the cloth; a draw to ~3.5 GB; a
  bake to ~2 GB. `max=3 renders=2` (the defaults) fits; four renders do not.
* **Dependencies.** An item is drawn once its passes, those of the items that
  can stand in front of it (`feminine_model_sprites.holdout_items`) and those
  of its **twin** are in: the left-handed sheets of `carry_right/sword` are
  drawn from `carry_left/sword`'s passes, the left hip's scabbard's from the
  right's (`feminine_model_pixel_art.twin`). The references (each slot's
  first item) and their twins are rendered first.
* **Grouping.** Items cut against the same things (the face's 19 parts: all
  against the body) are drawn up to six to a process, so those things load
  once; a group still waiting for some of its renders only takes a slot
  nothing else can use.
* **Cloth.** Anything that is a garment or is cut against one (the hair is,
  against the shirt) renders only once every bake of the asked-for states is
  whole - a missing cache renders the garment unsimulated, without an error.
* **The palette** is fixed: draws pass `palette=pixel_palette.json`. Without
  it the drawing builds a new palette from the items it sees, and the sheets
  drawn before would no longer match.
* **Pinned labels.** Every draw the scheduler starts passes `pin`: an item
  that already has sheets (in its `assets/animations_v1/` archive, asked
  first, or the game's folder) is drawn in the palette labels it has - the
  materials found now matched to the old ones (hair's strand buckets as they
  are, the rest within their colour channel by colour, and by coverage
  where that changed grossly) - and its
  `variants.json` is kept as the archive's. Without it, states drawn again
  (the second version of the weapon moves, `states=redone`) would get labels
  sampled from new poses that the sheets not drawn again (the emotes, the
  pick-ups, the parries) and the archived first version do not share. To
  give an item new labels on purpose, draw all its states with
  `feminine_model_pixel_art.py` without `pin`.

How long things take on four cores: the cloth of one 30-frame one-shot,
five garments, ~10 min (the flannel shirt against the jeans is most of it;
a loop simulates four cycles); a render of one item, one state, 18 views,
1–4 s a frame (the hair and the cloth the slow ones); a draw of one item,
one state, both sizes and hands, ~20-40 s. The 50 new states took ~7 hours
of cloth and ~1.5 days of renders and draws; the 47-48 weapon moves drawn again
(`states=redone`) ~5 hours of cloth and ~20-25 hours of renders and draws a
body, two renders at a time.
