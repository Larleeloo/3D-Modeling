# Tiefling Rogue – procedural Blender character (first pass)

Python scripts that build the red-skinned tiefling rogue from the character
sheet in Blender, save it as a `.blend`, and render feedback screenshots
laid out like the reference sheet. You can run everything from IntelliJ IDEA
with the run configurations in `.run/`, or from a terminal.

```
output/tiefling_rogue.blend          <- the model (generated)
output/screenshots/00_feedback_sheet.png   <- upload this for review
```

## What gets built

| Collection | Contents |
|---|---|
| `TieflingRogue/Body` | Body (voxel-fused lofted anatomy + procedural sculpt, vertex-painted skin, lips on their own material slot), eyes (sclera / iris / pupil slots), pointed ears, eyebrows, ridged horns, tail |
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

* **Blender 4.2 LTS or newer** (developed and tested with 4.2; the scripts
  guard the API differences up to 5.x).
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
interpreter instead of a Blender install (`pip install bpy`; bpy 4.2 needs
Python 3.11).

## Feedback screenshots

Written to `output/screenshots/`:

| File | Content |
|---|---|
| `00_feedback_sheet.png` | **Upload this.** Turnaround (front, left 3/4, side left, back, side right, right 3/4), face views, detail close-ups, gear & props, palette, silhouettes and scale reference – the same layout as the reference sheet |
| `01_clay_sheet.png` | Untextured clay renders of body/face forms |
| `02_details_sheet.png` | Larger detail close-ups (top, belt, skirt, bracer, arm band, boot, tail, horn, hair, hand) |
| `03_face_sheet.png` | Larger face views |
| `04_face_vs_reference.png` | Reference head crops next to the matching renders (only if the sheet is saved as `reference/character_sheet.png/.jpg/.webp`) |
| `turn_*.png`, `face_*.png`, `detail_*.png`, `props_*.png`, `silhouette_*.png`, `clay_*.png`, `scale_reference.png` | Individual renders |
| `manifest.json` | Camera angle of every image |

`output/build_report.json` lists every object with its vertex count.

To get `04_face_vs_reference.png`, save the character sheet as
`reference/character_sheet.webp` (or `.png` / `.jpg`); the crop boxes are
fractions of the sheet, so any resolution of the same sheet works.

For a review round, upload `00_feedback_sheet.png` (and any individual images
you want to comment on) together with your notes; the file names and
labels are stable between builds so comments can refer to them.

## Where to tweak things

| File | Controls |
|---|---|
| `blender/charlib/config.py` | Palette, `LEG_STRETCH`, quality settings (`--quick`) |
| `blender/charlib/body.py` | Body proportions: cross-section tables for torso, arms, legs, feet, hands; pose (A-pose angles) |
| `blender/charlib/skull.py` | Head and neck masses: cranium, forehead, lofted face mask (`FACE_MASK` widths/depths), muzzle, jaw line (`CHIN`, `JAW_ANGLE`, `RAMUS_TOP`), chin, neck and neck cords |
| `blender/charlib/sculpt.py` | Breasts, glutes, abs, collarbones, knees (displacement kernels) |
| `blender/charlib/head.py` | Facial features on top of the skull: eye size, spacing and tilt (`EYE_*`, `IRIS_R`, `ALMOND_*`, `CAT_TILT`), nose shape (`NOSE_PROFILE` projection, `NOSE_WIDTH`, `ALA` wings, `NOSE_*_Z`), lips (`MOUTH_*`, `lip_upper_border`, `lip_lower_border`), cheekbones, chin and jaw line, brows (`BROW_CTRL`), lashes, liner, lip gloss and skin painting, ears |
| `blender/charlib/horns_tail.py` | Horn and tail curves / thickness |
| `blender/charlib/hair.py` | Hairline, part, length, volume, waves (`WAVELENGTH`, `AMPLITUDE`, `WAVE_START_Z`, `GUIDES_PER_LOCK`), strand thickness; guide / strand counts are in `config.py` (`hair_clumps`, `hair_strands_per_guide`) |
| `blender/charlib/garments.py` | Every garment pattern and its cloth settings |
| `blender/charlib/cloth.py` | Cloth presets (leather, soft leather, fabric, paper) and the simulation runner |
| `blender/charlib/props.py` | Gear & props |
| `blender/charlib/materials.py` | Materials |
| `blender/render_feedback.py` | Screenshot list, camera angles, sheet layout |

### Colours in the .blend
Everything is stored in the file; there are no external textures. The skin
colouring (lips, blush, eyeliner) is a vertex-colour attribute (`SkinColor`)
read by the `Skin` material, and the iris / pupil come from the procedural
`Eye` shader. The file opens in **Material Preview**, which shows all of it.
The **Solid** viewport shows each material's viewport colour instead, so the
lips (`Lips` material) and the iris and pupil (`Eye_Iris`, `Eye_Pupil`) have
their own material slots and show in Solid mode as well; the eyeliner and
blush only show in Material Preview / Rendered.

## Known limitations of this first pass

* No armature, shape keys or facial rig yet, so the facial expressions and
  the action pose from the sheet are not produced; all views are the A-pose.
* The body is one voxel-fused mesh (~250k vertices, triangles/quads without
  animation topology); retopology would be a later step.
* The face is built procedurally (anatomical masses + displacement fields)
  and calibrated against measurements of the reference's front and profile
  views; `04_face_vs_reference.png` shows the current match. Expressions
  still need a facial rig / shape keys.
* Hair strands are Blender hair curves (render in EEVEE / Cycles / Workbench).
  For a game-style mesh-only version hide `Hair` and keep `HairBase`.
* Boots are closed-toe (the boot close-up on the sheet shows a closed toe).
