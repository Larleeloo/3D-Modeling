# 3D-Modeling

Blender characters for a video game.

| Folder | What it is |
|---|---|
| [`generic_feminine_model/`](generic_feminine_model/) | **The game character base.** A rigged feminine model (Tripo mesh on a Mixamo rig) with a jump animation, a cloth-simulated shirt and pants, six swappable hair styles in thirteen colours, a rigged face (expressions, a smile and a talking animation) and swappable facial features - eyes, mouths, noses, ears, eyebrows and makeup. Variations of the character are built from this. |

The earlier, fully procedural Tiefling Rogue character that the long hair came
from has been removed from the repository; it is still in the git history (last in
commit `b4fa1da`, folder `tiefling_rogue/`).

The `.blend` files are stored with [Git LFS](https://git-lfs.com/). Install it
(`git lfs install`) before cloning, or run `git lfs pull` in an existing clone,
to get the real files instead of small pointer files.

## The feminine model (`generic_feminine_model/`)

The working file is **`generic_feminine_model.blend`** (Blender 5.x): the
character with swappable facial features, a rigged, animated face and six hair
styles - see [Face variants and face rig](#face-variants-and-face-rig) and
[Hair styles](#hair-styles) below. It is built from
`feminine_model_jump_shirt_clothsim.blend`, which holds everything up to the
rebuilt face (one set of features, no face rig) and contains:

* `tripo_node_bae24199` - the body, on `Armature.001` (Mixamo bones plus
  spring-baked hair chains, soft-tissue jiggle bones, the eye bones
  `eye.L` / `eye.R` and the `jaw` bone), with the 65-frame jump action
  `Jump_Feminine`. Its face is rebuilt: smooth, mirror-symmetric (eyes,
  brows, nose, lips), with clean edge loops round the eyes and the mouth
  (material `Face_Skin`, textures in
  [`face_textures/`](generic_feminine_model/face_textures/), packed).
* `Shirt_ClothSim`, `Pants_ClothSim` - cloth-simulated clothes, skinned to the
  rig (the procedural `Shirt`, `Dress` and `Bralette` are alternatives, hidden).
* `Hair` (strand curves driven by the hidden `Hair_Strands_Rig` - keep it),
  `HairBase` (ribbon underlayer) and `Hair_Cap` - the Tiefling Rogue's hair
  (in `generic_feminine_model.blend` it is the hair style `Hair_A_LongWaves`).
* **The mouth opens**: the lips meet along a real slit and roll into a mouth
  pocket (material `Mouth_Inside`). Rotate the `jaw` bone about its local X
  axis to open it - positive opens, about 15-20 degrees is wide open.
* The collection **`Eyes`** with three eye variants:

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
| 4 | `feminine_model_face_hair_pants.py` | edits that file: flattens the lash rings round the eyes, replaces the hair with the Tiefling Rogue's, adds the cloth-simulated pants. The hair stage reads `tiefling_rogue.blend`, which is no longer in the repository - restore it from the history (see above) to rerun it |
| 5 | `feminine_model_eyes.py` | edits that file: eyeballs with iris and pupil, rebuilt eyelids, eye bones, the three eye variants |
| 6 | `feminine_model_face_rebuild.py` | edits that file (once): replaces the front of the face with clean, symmetric geometry (the lids of step 5 become part of it), re-seats the eyes as mirror images, adds the opening mouth and the `jaw` bone, mirrored face textures |
| 7 | `feminine_model_face_variants.py` | `feminine_model_jump_shirt_clothsim.blend` → **`generic_feminine_model.blend`**: the mouth, nose and ears become swappable parts with three variants each (plus teeth and tongue), new ears, three eyebrow and three makeup decals, the face texture without painted brows / liner / lipstick (textures in [`face_variants/`](generic_feminine_model/face_variants/)) |
| 8 | `feminine_model_face_rig.py` | edits that file (can be rerun): the face bones and their weights on every face object, the expression poses, the `Face_Smile` and `Face_Talk` animations |
| 9 | `feminine_model_hair_styles.py` | edits that file (can be rerun; `styles=B,C` rebuilds only those): moves the long hair into the collection `Hair_A_LongWaves` and adds five more hair styles, each in its own collection under `Hairstyles`, and thirteen hair colours for every style (`Hairstyles` > `HairColors`) |

`feminine_model_limb_check.py` is a diagnostic (arm cross-sections over the
jump). The `*_preview.mp4` files and the `*.png` sheets show the results
(`face_rebuild_before_after.png` for step 6, `face_variants.png` for step 7,
`face_expressions.png`, `face_smile_preview.mp4` and `face_talk_preview.mp4`
for step 8, `hair_styles.png` and `hair_colors.png` for step 9).

To add an eye variant, add an entry to `VARIANTS` in
`feminine_model_eyes.py` (iris colours, fibre and crypt amounts, pupil shape
and size, sclera tint, glow) and rerun step 5 on the working file - with the
eyes already in place it only rebuilds the variant sets.

### Face variants and face rig

In `generic_feminine_model.blend` every facial feature comes in three
variants, each in its own collection (one collection per group is ticked):

| Group | A | B | C |
|---|---|---|---|
| `Eyes` | Hazel | IceBlue | AmberSlit |
| `Mouths` | Full | Wide (wide, thinner lips) | Heart (small, pouty) |
| `Noses` | Straight | Button (short, upturned) | Aquiline (high bridge) |
| `Ears` | Round | Pointed (half-elf) | Elven (long, swept back) |
| `Eyebrows` | Arched | Soft (straighter, brown) | Thin (high arch) |
| `Makeup` | Noir (black liner and lips) | Rose (bronze liner, rose-gold shadow, blush, rose lips) | Plum (smoky plum shadow and lips) |

To switch, tick the variant's collection in the Outliner and untick the
others in its group, or run the `face_variants.py` text in the Scripting
workspace (`set_face_variant("mouth", "B")`, or edit its `LOOK` line). The
mouths, noses and ears are separate part objects that close the body's cut
exactly (same edge loop, weights and normals), so any combination is
seamless; each mouth has its own teeth and tongue. Eyebrows and makeup are
decal shells over the face. The lipstick is the lip colour of whichever mouth
is showing, and follows the makeup collection that is ticked (drivers on the
`Lipstick` node group).

The face rig (bones under `mixamorig:Head`):

| Bones | Use |
|---|---|
| `jaw` | rotate about local X: positive opens the mouth |
| `lip_up`, `lip_up.L/.R`, `lip_lo`, `lip_lo.L/.R` | upper and lower lip (the lower lip bones and `tongue` are children of `jaw`) |
| `lip_corner.L/.R` | mouth corners: smile, frown, wide, pucker |
| `cheek.L/.R`, `nostril.L/.R` | cheeks, nostrils |
| `brow_in`, `brow_mid`, `brow_out` `.L/.R` | eyebrows |
| `lid_up.L/.R`, `lid_lo.L/.R` | eyelids: rotate about local X (negative closes the upper lid, positive the lower); upper -58 and lower +10 degrees (`Pose_Blink`) shut the eye right into the corners |
| `eye.L/.R` | aim the eyes |

Apart from the jaw, the lids and the tongue, the face bones are moved
(location; local X = the character's right, Y = forward, Z = up). Every face
object - the body and all the variant parts, teeth, tongue and decals - is
weighted to them, so expressions work with any combination of variants.
Expression poses are stored as actions (`Pose_Smile`, `Pose_Blink`,
`Pose_Surprise`, `Pose_Sad`, `Pose_Angry`, the mouth shapes `Pose_AA`, `EE`,
`IH`, `OH`, `OO`, `MBP`, `FV`, `L`, ...; marked as assets for the Pose
Library). The two animations, `Face_Smile` (90 frames) and `Face_Talk`
(150 frames), sit in NLA tracks on `Armature.001` on top of the jump:
`Face_Smile` plays; mute it and unmute `Face_Talk` to see the talking.

### Hair styles

![The six hair styles](generic_feminine_model/hair_styles.png)

Every hair style is a collection under **`Hairstyles`**; tick one (and untick
the others), or run the `face_variants.py` text in the Scripting workspace
(`set_face_variant("hair", "C")`, or edit the `hair` entry of its `LOOK`
line). The long waves (`A`) are ticked.

| Collection | Look |
|---|---|
| `Hair_A_LongWaves` | the Tiefling Rogue's long, soft waves down the back (the hair the model already had) |
| `Hair_B_Bob` | jaw-length blunt bob with a full fringe cut just above the brows, ends turned under |
| `Hair_C_Ponytail` | everything combed back into a high ponytail with a red hair tie; the tail hangs between the shoulder blades |
| `Hair_D_Pixie` | short pixie: tapered nape and sides (ears showing), textured top, a long fringe swept across the forehead |
| `Hair_E_Braids` | centre parting, two three-strand plaits from behind the ears laid forward over the shoulders, tied at the ends |
| `Hair_F_Curls` | big, round, shoulder-length spiral ringlets with a side parting, framing the face |

Each style is built like the long hair: `Hair_<Style>` is the strands (a
Curves object whose points come from the hidden, skinned edge-chain mesh
`HairRig_<Style>` through a Geometry Nodes modifier - keep the rig mesh),
`HairBase_<Style>` a darker underlayer (not under the short pixie),
`HairCap_<Style>` a shell over the scalp that thins out at the hairline, and
`HairTie_*` the hair ties. Everything is skinned to `mixamorig:Head` and, where
the hair hangs free (the bob's ends, the ponytail's tail, the plaits, the
curls), to the spring-baked hair chains `hair_FL/FR/BL/BR_1..3`, so every style
moves with the jump. The ties use `Hair_Tie`.

The styles are generated by `feminine_model_hair_styles.py` (step 9): the
roots follow the long hair's hairline, and the hair is kept clear of the head,
ears, body and shirt. Each style is one `style_*` function holding its cut
lines, lengths, partings and volumes; change it and rerun the script
(`styles=B` rebuilds just the bob) to adjust that style.

### Hair colours

![Every hair style in the thirteen colours](generic_feminine_model/hair_colors.png)

Every hair style, the long waves included, comes in thirteen colours: five
natural, five dyed and three greens. Each colour is a collection in
**`Hairstyles` > `HairColors`**: tick one (and untick the others), or run the
`face_variants.py` text (`set_face_variant("hair_color", "11")`, or edit the
`hair_color` entry of its `LOOK` line). Colour and style are independent: the
ticked colour is used by whichever style is ticked. `01` Brown, the long
hair's original colour, is ticked.

| Collection | Colour |
|---|---|
| `HairColor_01_Brown` | natural: dark brown, lighter towards long ends (the long hair's original colour) |
| `HairColor_02_Black` | natural: soft black |
| `HairColor_03_Auburn` | natural: red-brown |
| `HairColor_04_Copper` | natural: ginger |
| `HairColor_05_HoneyBlonde` | natural: golden blonde |
| `HairColor_06_Platinum` | dyed: bleached, silvery platinum blonde |
| `HairColor_07_CherryRed` | dyed: vivid red |
| `HairColor_08_Pink` | dyed: bright rose pink |
| `HairColor_09_ElectricBlue` | dyed: bright blue |
| `HairColor_10_VioletOmbre` | dyed: dark roots fading to violet ends (a dip-dye, on every length of cut) |
| `HairColor_11_Emerald` | green: deep jewel green |
| `HairColor_12_Mint` | green: light mint |
| `HairColor_13_GreenOmbre` | green: dark roots fading to bright green ends |

The colour collections are empty; their checkboxes drive the `Hair_Dye` shader
group (the way the makeup collections drive the lipstick). Every strand
material (`Hair_Strands` for the long waves, `Hair_Strands_<Style>` for the
others) and the underlayer and scalp-cap material shared by all styles
(`Hair_Base`) read from it: a strand goes from a root colour to a middle and an
end colour. On the new styles that is measured from the root in absolute
length, so short cuts stay near the root colour and long lengths lighten; the
ombres, and the long waves (as their colour always did), measure along each
strand's own length instead. With `01` Brown the long waves look exactly as
before. To change or add a colour, edit the `HAIR_COLORS` table in
`feminine_model_hair_styles.py` and rerun it (`styles=` with nothing after it
updates only the colours, in a few seconds).
