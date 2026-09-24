# Tiefling Rogue – procedural Blender character (first pass)

> **Moved:** this is the Tiefling Rogue project, which used to be the whole
> repository. It now lives in `tiefling_rogue/`; every path below (`blender/`,
> `tools/`, `output/`, `reference/`) is relative to this folder, and terminal
> commands are run from here (`cd tiefling_rogue`). The IntelliJ run
> configurations are in `tiefling_rogue/.run/` and still work with the
> repository root opened as the project. The generic feminine model (the
> base for the game character) is in `../generic_feminine_model/`.

Python scripts that build the red-skinned tiefling rogue from the character
sheet in Blender, save it as a `.blend`, and render feedback screenshots
laid out like the reference sheet. You can run everything from IntelliJ IDEA
with the run configurations in `.run/` (i.e. `tiefling_rogue/.run/`), or from a terminal.

```
output/tiefling_rogue.blend          <- the model (generated)
output/screenshots/00_feedback_sheet.png   <- upload this for review
```

## What gets built

| Collection | Contents |
|---|---|
| `TieflingRogue/Body` | Body in a relaxed standing pose (voxel-fused lofted anatomy + procedural sculpt: hourglass torso with a natural S-curve spine, teardrop breasts with areolae and nipples, rounded glutes; baked skin textures, see below), eyes (sclera / iris / pupil slots), pointed ears, eyebrows, ridged horns, tail |
| `TieflingRogue/Hair` | `Hair`: ~23k strands of soft wavy hair (Blender hair curves) grouped into wavy locks; `HairBase`: mesh ribbons along the guide strands as a dense underlayer / mesh fallback; `HairCap`: scalp shell |
| `TieflingRogue/Clothing` | Laced crop top (with straps, lacing and a bow), shorts with fringed hems, belt with a brass O-ring buckle and tongue, tattered hip skirt, frilled arm bands, bracers / fingerless gloves, knee boots with folded cuffs, laces and soles |
| `Props` | Backpack (body, flap, pockets, bedroll, red cloth, straps, lantern), bedroll, spare belt with rings, coin purse and coins, satchel, map, belt pouch, lanterns, potion, dagger, drinking horn |
| `Reference` | 1.83 m grey mannequin for the scale shot (excluded from the view layer by default) |
| `ClothPatterns` | The un-simulated cloth patterns with live Cloth modifiers (excluded by default, see below) |
| `SimHelpers` | Low-resolution collision body used by the cloth simulations (hidden) |

Every garment and prop is a **separate object**. All clothing and all soft
props are made with **Blender cloth simulation**:

* **Clothing** starts as a pattern mesh placed just off the body – either a
  quad grid wrapped around a body axis (top, belt, skirt, arm bands, bracers,
  boot cuffs) or an offset shell of the body trimmed with planes (shorts, boot
  uppers). Each pattern gets pin groups (waistbands, strap tops, cuffs),
  shrink-to-fit and gravity, and is simulated against the body collision proxy
  and the layers underneath it (shorts → belt → skirt, boot → cuff). The last
  frame is applied; thickness and smoothing stay as live `Solidify` and
  `Subdivision` modifiers.
* **Soft props**: bags, pockets, pouches and bedrolls are closed meshes
  inflated with cloth *pressure* (the bedroll straps are colliders that pinch
  the roll); flaps, the red cloth and the map are sheets draped with pins and
  gravity; belts and straps are strips dropped onto the ground.
* Hard items (buckles, lanterns, dagger, horn, potion, coins, soles, laces)
  are modelled directly.

### Re-running a drape inside Blender
Each simulated object has a twin named `<name>_pattern` in the
`ClothPatterns` collection, with the same Cloth settings, pin group and a
`cloth_colliders` custom property listing what it collided with. To tweak a
drape: enable the collection (tick the checkbox in the Outliner), hide the
finished object, make sure the listed colliders are visible, adjust the cloth
settings and press play. Apply the modifier at the frame you like.

## Requirements

* **Blender 4.2 LTS or newer**, tested with 4.2 and 5.2 LTS (the current
  output is built with 5.2).
* Any Python 3.8+ interpreter for the launcher (`tools/blender_runner.py`
  only uses the standard library). The Blender scripts themselves run inside
  Blender's own Python.
* IntelliJ IDEA with the **Python** plugin for the run configurations (or
  PyCharm). The command line works without it.

## Running from IntelliJ

1. Open the repository folder as a project.
2. Make sure the project has a Python SDK (*File → Project Structure →
   SDKs/Modules*, any Python 3). The run configurations use the module SDK of
   the `3D-Modeling` module; if IntelliJ reports a missing module or
   interpreter, edit the configuration once and pick your interpreter.
3. Tell the launcher where Blender is (it also auto-detects standard installs):
   * set the environment variable `BLENDER_EXE`, **or**
   * create `tools/blender_path.txt` containing the full path, e.g.
     `C:\Program Files\Blender Foundation\Blender 4.2\blender.exe`
     or `/Applications/Blender.app/Contents/MacOS/Blender` (the file is git-ignored).
4. Run **0 Check Blender install** to confirm, then use the others in the
   *Tiefling character* folder of the run-configuration menu:

| Run configuration | What it does | Time (typical) |
|---|---|---|
| 1 Build character (.blend) | Builds everything and saves `output/tiefling_rogue.blend` | 4–8 min |
| 2 Render feedback screenshots | Renders all screenshots + contact sheets (EEVEE) | 2–6 min with a GPU |
| 3 Build + render (full quality) | 1 then 2 | |
| 4 Quick iteration | Low-resolution build + half-size renders | ~2 + 1 min |
| 5 Render screenshots (Workbench, fast) | Solid-colour renders, no GPU features needed | ~1 min |
| 6 Open .blend in Blender | Opens the result in the Blender UI | |
| 7 Capture hand edits | Asks for the path of your edited .blend and captures the edits (see *Your own edits in Blender*) | ~1 min |

## Running from a terminal

```bash
python tools/blender_runner.py check
python tools/blender_runner.py build            # --quick  --seed 7  --no-props
python tools/blender_runner.py render           # --engine eevee|workbench|cycles  --quick  --only face,details
python tools/blender_runner.py all
python tools/blender_runner.py open
# wrappers: tools/run.sh ... (macOS/Linux)  tools\run.bat ... (Windows)
```

Or call Blender directly:

```bash
blender --background --factory-startup --python blender/build_character.py -- --out output/tiefling_rogue.blend
blender --background --factory-startup --python blender/render_feedback.py -- --engine eevee
```

`--bpy` runs the scripts with the `bpy` pip module in the current
interpreter instead of a Blender install (`pip install bpy`; bpy 5.2 needs
Python 3.13, bpy 4.2 Python 3.11).

## Feedback screenshots

Written to `output/screenshots/`:

| File | Content |
|---|---|
| `00_feedback_sheet.png` | **Upload this.** Turnaround (front, left 3/4, side left, back, side right, right 3/4), face views, detail close-ups, gear & props, palette, silhouettes and scale reference – the same layout as the reference sheet |
| `01_clay_sheet.png` | Untextured clay renders of body/face forms |
| `02_details_sheet.png` | Larger detail close-ups (top, belt, skirt, bracer, arm band, boot, tail, horn, hair, hand) |
| `03_face_sheet.png` | Larger face views |
| `04_face_vs_reference.png` | Reference head crops next to the matching renders (only if the sheet is saved as `reference/character_sheet.png/.jpg/.webp`) |
| `05_body_sheet.png` | The body without clothing and hair: full turnaround plus torso close-ups (form, proportions, breasts) |
| `06_skin_sheet.png` | The baked skin: face, eye make-up, lips, stomach and back close-ups (no clothing / hair) and the three texture maps |
| `turn_*.png`, `face_*.png`, `detail_*.png`, `body_*.png`, `skin_*.png`, `props_*.png`, `silhouette_*.png`, `clay_*.png`, `scale_reference.png` | Individual renders |
| `manifest.json` | Camera angle of every image |

`output/build_report.json` lists every object with its vertex count.

To get `04_face_vs_reference.png`, save the character sheet as
`reference/character_sheet.webp` (or `.png` / `.jpg`); the crop boxes are
fractions of the sheet, so any resolution of the same sheet works.

For a review round, upload `00_feedback_sheet.png` (and any individual images
you want to comment on) together with your notes; the file names and
labels are stable between builds so comments can refer to them.

## Your own edits in Blender (hand edits)

You can sculpt or move things by hand in the built `.blend` and keep those
changes in every future build:

1. Build, then save your edited copy under a new name (e.g.
   `tiefling_rogue_edit_2.blend`). Do not rebuild before step 2 - the capture
   compares your copy with the build you started from.
2. Capture the edits:
   ```bash
   python tools/blender_runner.py capture --edited path/to/tiefling_rogue_edit_2.blend
   ```
   This writes `blender/assets/face_edit_<n>.npz` and prints the line to add to
   `HAND_EDITS` in `blender/charlib/config.py`.
3. Rebuild. The build re-applies every listed edit: sculpt changes of the body
   (as a displacement field, so they survive changes elsewhere on the body)
   and moved objects (ears, eyeballs). Brows, lashes and hair are built after
   the edits, so they follow them.

What is captured: vertex moves of meshes whose topology you did not change,
and object moves. Left/right object moves are averaged so both sides match
(`--no-symmetry` in `blender/capture_edits.py` keeps them as they are).
`face_edit_1` is the face edit made on the build from commit e5fe7aa.

## Where to tweak things

| File | Controls |
|---|---|
| `blender/charlib/config.py` | Palette, `LEG_STRETCH` (longer legs), `TORSO_LIFT` (torso raised against the head: shorter neck, longer legs), quality settings (`--quick`) |
| `blender/charlib/body.py` | Body proportions: cross-section tables for the torso incl. shoulders and neck base (`TORSO_TABLE`), arms (`ARM_STATIONS`), legs (`LEG_STATIONS`), feet, hands; pose (`SHOULDER`, `ARM_ABDUCTION`, `FOREARM_ABDUCTION`, `ELBOW_FLEX`, `ARM_BACK`) |
| `blender/charlib/skull.py` | Head and neck masses: cranium, forehead, lofted face mask (`FACE_MASK` widths/depths), muzzle, jaw line (`CHIN`, `JAW_ANGLE`, `RAMUS_TOP`), chin, neck and neck cords |
| `blender/charlib/sculpt.py` | Breasts (`BREAST_*`: position, direction, extents, projection; the shape is set in `breast_profile`), areolae and nipples (`AREOLA_R`, `NIPPLE_R`, `NIPPLE_H`), glutes (`GLUTE_*`), abdomen, back and spine groove, collarbones; arm and leg muscle forms and contour lines (`_limbs`) |
| `blender/charlib/head.py` | Facial features on top of the skull: eye size, spacing and tilt (`EYE_*`, `IRIS_R`, `ALMOND_*`, `CAT_TILT`), nose shape (`NOSE_PROFILE` projection, `NOSE_WIDTH`, `ALA` wings, `NOSE_*_Z`), lips (`MOUTH_*`, `lip_upper_border`, `lip_lower_border`), cheekbones, chin and jaw line, brows (`BROW_CTRL`), lashes, liner, lip gloss and skin painting, ears |
| `blender/charlib/horns_tail.py` | Horn and tail curves / thickness |
| `blender/charlib/hair.py` | Hairline, part, length, volume, waves (`WAVELENGTH`, `AMPLITUDE`, `WAVE_START_Z`, `GUIDES_PER_LOCK`), strand thickness; guide / strand counts are in `config.py` (`hair_clumps`, `hair_strands_per_guide`) |
| `blender/charlib/garments.py` | Every garment pattern and its cloth settings |
| `blender/charlib/cloth.py` | Cloth presets (leather, soft leather, fabric, paper) and the simulation runner |
| `blender/charlib/props.py` | Gear & props |
| `blender/charlib/skin_texture.py` | Baked skin textures: skin colours and make-up colours (`SKIN_*`, `LINER`, `SHADOW_*`, `BROW_POWDER`, `LIP*`), tone variation, pores and painted form shading (`_Skin.__call__`), warmer joints and areolae (`_Skin._body`), stomach definition (`_Skin._abdomen`), make-up, contour, blush and lips (`_Skin._face`), texture size and the head's texel density (`HEAD_TEXEL_SCALE`), UV charts (`_body_charts`) |
| `blender/charlib/materials.py` | Materials |
| `blender/charlib/edits.py`, `blender/assets/` | Captured hand edits and how they are re-applied (list in `config.HAND_EDITS`) |
| `blender/render_feedback.py` | Screenshot list, camera angles, sheet layout |

### Skin textures and colours in the .blend
The skin is **baked into image textures** on every build
(`charlib/skin_texture.py`): a 4096 px base colour, normal and roughness map
for the body (UV map `SkinUV`; the head has twice the texel density of the
body) and a 2048 px atlas for the ears and tail (`SkinParts_*`). They hold:

* skin tone variation, pores and fine unevenness, and lightly painted form
  shading (creases and occluded areas deeper and redder, broad forms warmer),
  as in the reference art; warmer knees, elbows and hands;
* make-up after the reference: smoky brown-rose eyeshadow with a deeper
  crease and outer corner, a winged liner and a soft lower liner, brow
  powder, blush over the cheekbones, contour and highlight;
* lips with a darker line, a lighter centre, fine vertical lip lines and a
  glossy roughness; areolae with small raised glands;
* the stomach: a centre line, the upper rectus segments and their soft outer
  borders, the iliac "V" lines, the lower ribs and obliques (colour and
  normal map).

The features are laid out on the body **before** the hand edits, so they move
with your sculpt exactly like vertex paint would. The images are **packed into
the .blend** (nothing to relink) and also written to `output/textures/` for
use elsewhere. `--quick` builds use 1024 px textures.

The file opens in **Material Preview**, which shows the textures; the iris /
pupil come from the procedural `Eye` shader. The **Solid** viewport shows
each material's viewport colour instead, so the lips (`Lips`), areolae
(`Areola`) and the iris and pupil (`Eye_Iris`, `Eye_Pupil`) have their own
material slots and show in Solid mode as well (set the Solid viewport's
colour to *Texture* to see the skin textures there too). The older
vertex-colour skin paint (`SkinColor`) is still on the mesh as a fallback.

## Known limitations of this first pass

* No armature, shape keys or facial rig yet, so the facial expressions and
  the action pose from the sheet are not produced; all views show the relaxed
  standing pose.
* The body is one voxel-fused mesh (~250k vertices, triangles/quads without
  animation topology); retopology would be a later step.
* The face is built procedurally (anatomical masses + displacement fields)
  and calibrated against measurements of the reference's front and profile
  views; `04_face_vs_reference.png` shows the current match. Expressions
  still need a facial rig / shape keys.
* Hair strands are Blender hair curves (render in EEVEE / Cycles / Workbench).
  For a game-style mesh-only version hide `Hair` and keep `HairBase`.
* Boots are closed-toe (the boot close-up on the sheet shows a closed toe).
