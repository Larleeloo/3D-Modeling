# 3D-Modeling

Blender characters for a video game. The repository holds two separate
projects:

| Folder | What it is |
|---|---|
| [`generic_feminine_model/`](generic_feminine_model/) | **The game character base.** A rigged feminine model (Tripo mesh on a Mixamo rig) with a jump animation, a cloth-simulated shirt and pants, the Tiefling Rogue's hair, and swappable eyes. Variations of the character are built from this. |
| [`tiefling_rogue/`](tiefling_rogue/) | The earlier, fully procedural **Tiefling Rogue** character (build scripts, `.blend`, textures, feedback renders, IntelliJ run configurations). It has its own [README](tiefling_rogue/README.md). The feminine model borrows its hair from `tiefling_rogue/output/tiefling_rogue.blend`. |

## The feminine model (`generic_feminine_model/`)

The working file is **`feminine_model_jump_shirt_clothsim.blend`** (Blender
5.x). It contains:

* `tripo_node_bae24199` - the body, on `Armature.001` (Mixamo bones plus
  spring-baked hair chains, soft-tissue jiggle bones and the eye bones
  `eye.L` / `eye.R`), with the 65-frame jump action `Jump_Feminine`.
* `Shirt_ClothSim`, `Pants_ClothSim` - cloth-simulated clothes, skinned to the
  rig (the procedural `Shirt`, `Dress` and `Bralette` are alternatives, hidden).
* `Hair` (strand curves driven by the hidden `Hair_Strands_Rig` - keep it),
  `HairBase` (ribbon underlayer) and `Hair_Cap` - the Tiefling Rogue's hair.
* `Eyelids` - lid skin around the eyes (body material), and the collection
  **`Eyes`** with three eye variants:

  | Collection | Look |
  |---|---|
  | `Eyes_A_Hazel` | warm hazel iris, round pupil (default) |
  | `Eyes_B_IceBlue` | pale blue-grey iris, dark limbal ring, small pupil |
  | `Eyes_C_AmberSlit` | glowing amber iris, vertical slit pupil |

  Only one is active. To switch, tick its checkbox in the Outliner and untick
  the others, or run the `eye_variants.py` text in the Scripting workspace
  (`set_eye_variant("B")`). All variants share the eye bones and geometry;
  their textures are in [`eye_textures/`](generic_feminine_model/eye_textures/)
  (also packed into the .blend). Rotate `eye.L` / `eye.R` to aim the eyes.

### How the files are made

The scripts run inside Blender (`blender -b <in.blend> --factory-startup
--python <script> -- <args>`; each script's docstring has the exact line) and
only need what Blender ships with. In order:

| Step | Script | In → out |
|---|---|---|
| 1 | `feminine_model_skin_build.py` | skin textures (`skin_basecolor/roughness/bump.png`) for the body |
| 2 | `feminine_model_jump_build.py` | `feminine_model.blend` → `feminine_model_jump.blend`: PBR skin, lighting, jiggle bones, the jump, hair, dress / shirt fits |
| 3 | `feminine_model_shirt_clothsim.py` | `feminine_model_jump.blend` → `feminine_model_jump_shirt_clothsim.blend`: the cloth-simulated shirt |
| 4 | `feminine_model_face_hair_pants.py` | edits that file: flattens the lash rings round the eyes, replaces the hair with the Tiefling Rogue's, adds the cloth-simulated pants |
| 5 | `feminine_model_eyes.py` | edits that file: eyeballs with iris and pupil, rebuilt eyelids, eye bones, the three eye variants |

`feminine_model_limb_check.py` is a diagnostic (arm cross-sections over the
jump). The `*_preview.mp4` files and the `*.png` sheets show the results.

To add an eye variant, add an entry to `VARIANTS` in
`feminine_model_eyes.py` (iris colours, fibre and crypt amounts, pupil shape
and size, sclera tint, glow) and rerun step 5 on the working file - with the
eyes already in place it only rebuilds the variant sets.
