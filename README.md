# 3D-Modeling

Blender models, nearly all of them made by scripts, for two games:

* **[Larson's Arcade](https://github.com/Larleeloo/Larsons-Multiplayer-Game)**, the
  multiplayer game. It is fully 3D and loads these models as they are (`.glb`).
* **[Larson's Game](https://github.com/Larleeloo/Larsons-Game)**, the earlier
  game. It draws pixel art, rendered from these models from 24 views.

### For Larson's Arcade

| Folder | What it is |
|---|---|
| [`feminine_model_v2/`](feminine_model_v2/) and [`masculine_model_v2/`](masculine_model_v2/) | **The character base.** Larson's own two bodies, about 1.70 m and 1.80 m, each with forty face variations, five shirts, five pairs of pants, five pairs of shoes and 25 animations. New characters, clothes and moves start from these - see [The v2 characters](#the-v2-characters-feminine_model_v2-masculine_model_v2). |
| [`multiplayer_lobby/`](multiplayer_lobby/) | **The multiplayer lobby** for [Larsons-Multiplayer-Game](https://github.com/Larleeloo/Larsons-Multiplayer-Game) (Larson's Arcade): the two characters, feminine and masculine, made from Larson's v2 models (`feminine_model_v2/`, `masculine_model_v2/`) with their faces' shapes, facial hair, animations, shirts, pants and shoes, and the rest of the earlier characters' wardrobe of optional cosmetics (hair, hats, glasses, jewellery, undershirts, underwear) carried over onto them; and a large retro arcade room, decorated, with one arcade cabinet model to texture later - all made by scripts, exported as .glb for the game and saved as .blend - see [The multiplayer lobby](#the-multiplayer-lobby-multiplayer_lobby). |

[`looter_shooter/`](looter_shooter/) is **the looter-shooter** planned for the
arcade's cabinet 3, in haunted graveyards and tombs: four target pictures, the
style guide and size limits its models follow, and the scripts that build them.
A tomb, a graveyard, two monsters, all seven types of gun, the powerups, the
grenades and the shop are in the arcade already, the rest is still being made -
see [its README](looter_shooter/README.md).

### For Larson's Game

| Folder | What it is |
|---|---|
| [`generic_feminine_model/`](generic_feminine_model/) | **The original feminine body**, the base of every character sprite in Larson's Game: a rigged model (Tripo mesh on a Mixamo rig) with a jump animation, a cloth-simulated shirt and pants, eleven swappable hair styles in fourteen colours, a rigged face (expressions, a smile and a talking animation) and swappable facial features - eyes (with an iris in every hair colour), mouths, noses, ears, eyebrows and makeup. It also carries the **game's 121 sprite states** (idle, walk, run, sprint, jump and attack; crouching, pick-ups, four emotes, the dash and the combat roll ([step 20](#the-dash-and-the-combat-roll-step-20)), the sword's spin, parry and shield moves, the sword held alone with no shield, and a battle axe's, a longbow's and a crossbow's own stances, each with its jump, the magic crystal staff's ([step 18](#the-crystal-staff-step-18)) and a wand's, a mace's and a dagger's ([step 19](#the-wand-the-mace-and-the-dagger-step-19)) - every state with a weapon in hand in a second, more natural version, the first kept to compare: [step 17](#the-weapon-moves-second-version-step-17)), **a wardrobe of 52 items for 24 sprite slots and the seven weapons** and the scripts that render them all as layered sprite sheets - and as recolourable, left- or right-handed pixel art - for [Larson's Game](https://github.com/Larleeloo/Larsons-Game) - see [Game sprites](#game-sprites-larsons-game). |
| [`generic_masculine_model/`](generic_masculine_model/) | **The original masculine body**, 1.80 m: a Mixamo character (`Walking (1).fbx`) with the original feminine model's finished body fitted to its shape, so everything made for that one - all 52 wardrobe items (the dresses, bralette and makeup included), the eleven hair styles, the face's parts and rig, the weapons - is on this one too, in the same 56 states and five conversation clips, drawn as pixel art into Larson's Game's `assets/sprites_masculine/` - see [The original masculine model](#the-original-masculine-model-generic_masculine_model). |
| [`items/ornate_treasure_chest/`](items/ornate_treasure_chest/) | **An ornate treasure chest** for Larson's Game, modelled in Blender by a script and drawn as 128-pixel pixel art from the game's 24 views - shut, opening, open and lit from inside, closing - with magical smoke swirling round it as layers of its own - see [The treasure chest](#the-treasure-chest-itemsornate_treasure_chest). |
| [`scenery/`](scenery/) | **Trees, grass and rocks** for Larson's Game: four animated trees (an oak, a pine, a birch, an autumn tree), three grass tufts blowing in the breeze and six rocks, each modelled in Blender by a script and drawn as pixel art in the game's 128 colours, the trees and grass stood up in the game as a cross of two cards like Minecraft's flowers - and the 512 x 512 ground tiles (grass, dirt, forest floor, gravel, flower meadow) - see [Trees, grass and rocks](#trees-grass-and-rocks-scenery). |
| [`creatures/`](creatures/) | **Critters and animals** for Larson's Game: the frog, cricket and dragonfly, and sixteen animals (horse, cow, bear, sheep, pig, dog, fox, cat, rabbit, squirrel, duck, goose, swan, butterfly, bee, iguana), modelled in code and drawn as 24-view pixel art - see [Little creatures](#little-creatures-creatures) and [Animals](#animals-creaturesanimalspy) - and the **enemies that are creatures of their own**: the wild boar, the buffalo, the Vérnees (a flying serpent) and ten Bortzal, see [Enemy creatures](#enemy-creatures-creaturesenemiespy). |
| [`buildings/`](buildings/) | **Buildings** for Larson's Game: a cottage, a town house, a log cabin, a windmill and a watermill, the castle's pieces (keep, wall, gatehouse, round and square towers, turret, spire), and [the city's fifty-three](#the-city-buildingscitypy) (terraces, a bank, a cathedral, a station, bridges, gas lamps), built in code from a kit and rendered from the 24 views as part, shade, texture place and depth, so the game colours and patterns every part; and twelve pieces of furniture for their insides - see [Buildings](#buildings-buildings). |
| [`items/item_spin_sprites.py`](items/item_spin_sprites.py) | **The weapons as turning 128-pixel items** for Larson's Game - the sword, battle axe, longbow, crossbow, crystal staff, wand, mace and dagger drawn as pixel art turning once round in 32 frames from the game's three heights, for an item lying in the world and its icon in the inventory, with which part of each is which so the game can recolour a weapon's tier - see [The turning items](#the-turning-items-itemsitem_spin_spritespy). |

The earlier, fully procedural Tiefling Rogue character that the long hair came
from has been removed from the repository; it is still in the git history (last in
commit `b4fa1da`, folder `tiefling_rogue/`).

### What still needs the two original bodies

The v2 bodies have taken over in Larson's Arcade, but `generic_feminine_model/`
and `generic_masculine_model/` are still read by:

* **Larson's Game's characters**: every sprite of theirs is drawn from the two
  `.blend` files and their `cloth_cache/` folders, by the scripts beside them;
* **the other models of Larson's Game** (`items/`, `scenery/`, `creatures/` and
  `buildings/`), which take the shared 128 colours from
  `generic_feminine_model/pixel_palette.json`. The turning items also use the
  scripts there (`feminine_model_pixel_art.py`, `feminine_model_one_handed.py`
  and `shield_shapes.py`);
* **`multiplayer_lobby/lobby_characters.py`** and `lobby_animations.py`, which
  make the earlier lobby characters in `export/v1/`. `lobby_characters_v2.py`
  carries parts of their wardrobe (hair, hats, glasses and so on) over onto the
  v2 bodies, and needs only the finished files in `export/v1/` for that.

If they are ever removed, keep the scripts and `pixel_palette.json`: the
`.blend` files and the baked cloth are what takes the space. Without those two,
Larson's Game's character sprites and the earlier lobby wardrobe cannot be made
again.

### Large files (Git LFS)

The `.blend` files and the baked cloth (`.pc2`) are stored with
[Git LFS](https://git-lfs.com/): install it (`git lfs install`) before cloning,
or run `git lfs pull` in an existing clone, to get the real files instead of
small pointer files. The two v2 `.blend` files are the exception, ordinary
files in git, and so is everything a game loads (`.glb`) or a page shows
(`.png`, `.jpg`). To clone without the LFS files, which are about 4.9 GB and
which the games do not need:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Larleeloo/3D-Modeling.git
git lfs pull --include="multiplayer_lobby/export/arcade_room.blend"   # later, one file at a time
```

**The LFS space is used up** (December 2026): GitHub still serves these files
but answers new ones with *"This repository exceeded its LFS budget"*, which
makes the whole push fail. A free account has 10 GB and every version ever
pushed counts, at least 15.7 GB so far, so deleting a file in a commit frees
nothing. Until the budget is raised in
[GitHub's billing settings](https://github.com/settings/billing/budgets), leave
new and changed `.blend` files out of commits. The scripts make them again, and
those that export for the arcade write the `.glb` the game needs beside them.

## The v2 characters (`feminine_model_v2/`, `masculine_model_v2/`)

Larson's own two characters, made from scratch by scripts and matched to each
other, are the base for every character in Larson's Arcade since December 2026.
Each folder holds the working file (`.blend`), the game-ready export (`.glb`),
the textures, the scripts and a sheet of pictures for every part, and each has
a README of its own with all the detail:
[the feminine one](feminine_model_v2/README.md) and
[the masculine one](masculine_model_v2/README.md).

| | Feminine | Masculine |
|---|---|---|
| Height | about 1.70 m | about 1.80 m |
| Body | 9,050 triangles | 8,938 triangles |
| The heaviest outfit, hair and long beard included | 24,862 triangles | 23,366 triangles |
| Everything in the file | 32 meshes, 59,190 triangles | 31 meshes, 56,742 triangles |
| Rig | 101 bones | 95 bones |

![The feminine v2 body from four sides](feminine_model_v2/renders/01_turnaround_clothed.png)

![The masculine v2 body from four sides](masculine_model_v2/renders/01_turnaround_clothed.png)

Both have:

* **a Mixamo-compatible rig** (`mixamorig:*`) with all five fingers, and a face
  rig on top: the jaw, tongue, eyes, lids, brows, lips, cheeks and nostrils. No
  point follows more than four bones;
* **forty face variations**, five each for the eyes' shape and colour, the
  mouth, brows, nose, jaw, ears and facial hair;
* **five shirts** (`Cloth_Shirt_01_CrewTee`, `02_ButtonDown`, `03_Hoodie`,
  `04_Flannel`, `05_Henley`), **five pairs of pants**
  (`Cloth_Pants_01_ClassicJeans`, `02_TailoredChinos`, `03_CargoPants`,
  `04_AthleticJoggers`, `05_CorduroyPants`) and **five pairs of shoes**
  (`Cloth_Shoes_01_AthleticSneakers`, `02_LeatherLoafers`, `03_LaceUpBoots`,
  `04_CanvasHighTops`, `05_BuckleSandals`), cut to each body and checked by
  `verify_glb.py` so that no skin shows through in any animation;
* **25 animations** at 30 frames a second: idle, walk, run, sprint, crouching,
  jumping, falling, sitting, talking and fifteen emotes;
* **three textures for every surface**: colour, normal and roughness, for the
  skin (2048 pixels), the hair and every garment (1024 pixels).

![The five shirts](feminine_model_v2/renders/12_shirts_showcase.png)

![The five pairs of pants](masculine_model_v2/renders/14_pants_showcase.png)

![The five pairs of shoes](masculine_model_v2/renders/16_footwear_showcase.png)

To build one again, and to check the result (triangles, bones, face variations,
and skin showing through the clothes in every animation):

```bash
blender --background --factory-startup --python feminine_model_v2/build_all.py -- --skip-renders
blender --background --factory-startup --python feminine_model_v2/verify_glb.py
```

The masculine body's commands are the same in its own folder. Clothes made for
these bodies follow the four steps in either README's *Zero-Clipping Policy*.
[`multiplayer_lobby/lobby_characters_v2.py`](#the-characters) turns the two
`.glb` files into the ones the game loads.

## The original feminine model (`generic_feminine_model/`)

This body and the original masculine one draw Larson's Game's characters.
Larson's Arcade uses [the v2 characters](#the-v2-characters-feminine_model_v2-masculine_model_v2).

The working file is **`generic_feminine_model.blend`** (Blender 5.x): the
character with swappable facial features, a rigged, animated face and eleven hair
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
  | `Eyes_D_Brown` ... `Eyes_Q_RoyalBlue` | an iris in each of the fourteen [hair colours](#hair-colours), for close-ups |

  ![The seventeen eye sets](generic_feminine_model/eye_colors.png)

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
| 5 | `feminine_model_eyes.py` | edits that file: eyeballs with iris and pupil, rebuilt eyelids, eye bones, the eye variants (rerun on a finished file it only adds the sets that are missing - the hair-colour irises `D`-`Q` are copies of set `A`'s eyeballs with their own iris; `variants=D,E` rebuilds those) |
| 6 | `feminine_model_face_rebuild.py` | edits that file (once): replaces the front of the face with clean, symmetric geometry (the lids of step 5 become part of it), re-seats the eyes as mirror images, adds the opening mouth and the `jaw` bone, mirrored face textures |
| 7 | `feminine_model_face_variants.py` | `feminine_model_jump_shirt_clothsim.blend` → **`generic_feminine_model.blend`**: the mouth, nose and ears become swappable parts with three variants each (plus teeth and tongue), new ears, three eyebrow and three makeup decals, the face texture without painted brows / liner / lipstick (textures in [`face_variants/`](generic_feminine_model/face_variants/)) |
| 8 | `feminine_model_face_rig.py` | edits that file (can be rerun): the face bones and their weights on every face object, the expression poses, the `Face_Smile` and `Face_Talk` animations |
| 9 | `feminine_model_hair_styles.py` | edits that file (can be rerun; `styles=B,C` rebuilds only those): moves the long hair into the collection `Hair_A_LongWaves` and adds ten more hair styles, each in its own collection under `Hairstyles`, and fourteen hair colours for every style (`Hairstyles` > `HairColors`). The two beanie styles need the beanie of step 11 |
| 10 | `feminine_model_sprite_actions.py` | edits that file (can be rerun - then step 17 again, which re-authors the first six; `states=walk,run` rebuilds only those): the game's six sprite actions `Sprite_Idle`, `Sprite_Walk`, `Sprite_Run`, `Sprite_Sprint`, `Sprite_Jump`, `Sprite_Attack`, laid on the NLA track `Sprite_States` - see [Game sprites](#game-sprites-larsons-game) |
| 11 | `feminine_model_wardrobe.py` | edits that file (can be rerun; `items=sword,cape` rebuilds only those): the collection `Wardrobe` - briefs, ankle boots, gloves, bangles on both wrists, hoop earrings, a necklace, a belt, two scabbards, a sun hat, a beanie, a laced shirt, a laced dress, a long mantle (a cape to the ankles) on its own swing bone, shields and swords for both hands, the body's nipples and the caps that close its face cuts |
| 12 | `feminine_model_cloth_bake.py` | edits that file (`garments=Cape states=walk` bakes only those): per-action cloth simulation of the shirt, the pants, the laced shirt, the dress and the mantle into [`cloth_cache/`](generic_feminine_model/cloth_cache/) (`.pc2`, Git LFS), played back by `Cloth_Cache` Mesh Cache modifiers |
| 13 | `feminine_model_sprites.py` | reads that file: renders every item as sprite sheets into Larson's Game's `assets/sprites/` (`items=hair/long_waves`, `states=`, `views=`, `samples=` narrow it down; `icon` renders the sword's pickup icon) |
| 14 | `feminine_model_pixel_passes.py`, then `feminine_model_pixel_art.py` | reads that file: renders the data the pixel art is drawn from into a cache, then draws every item as pixel art in 128 x 128 and 64 x 64 frames, in one 128-colour palette, right- and left-handed, with a `variants.json` of the colours it can be switched to, into `assets/sprites/<slot>/<item>_px128/`, `_px64/`, `_px128_lh/` and `_px64_lh/` - see [Pixel art](#pixel-art-step-14) |
| 15 | `feminine_model_conversation.py`, then `feminine_model_cloth_bake.py`, `feminine_model_pixel_passes.py ... closeup` and `feminine_model_pixel_art.py` | edits that file: five looping conversation clips (`listen`, `talk`, `explain`, `laugh`, `surprise`) for cutscenes; then their cloth, and every item that shows in a waist-up close-up drawn as close-up pixel-art layers into Larson's Game's `assets/closeups/` - see [Cutscene close-ups](#cutscene-close-ups-step-15) |
| 16 | `feminine_model_weapons.py`, `feminine_model_moves.py`, then steps 12 and 14 | edits that file (`feminine_model_moves.py` can be rerun - then step 17 again for the states it re-authors; the weapons script only on a file from before step 17, which it checks; `states=axe_walk` re-authors only those): the battle axe, longbow and crossbow from [`items/`](items/) fitted to the hands, and the 50 sprite states after the first six - crouching, pick-ups, emotes, the sword-and-shield moves and the three weapons' stances (their table is `feminine_model_states.py`); then their cloth and their pixel art - see [More states and the weapons](#more-states-and-the-weapons-step-16) |
| 17 | `feminine_model_keep_v1.py`, `feminine_model_armed.py`, then steps 12 and 14 (`pin`) | edits that file (can be rerun; `states=axe_attack` re-authors only those): **the second version of every state with a weapon in hand** - the first six and the sword's, the axe's, the bow's and the crossbow's (all but the bow's and the crossbow's parries and the axe's crouched sweep), 47 states - re-authored after how people who are good with these weapons move; the first versions kept as `Sprite_<State>_v1` for A/B comparisons; the axe and the crossbow on bones of their own; then `feminine_model_blade.py`: the sword alone's 11 states (`blade_*`, no shield: the first version of the sword stance's moves) and the axe's crouched sweep back to its first version - see [The weapon moves, second version](#the-weapon-moves-second-version-step-17) |
| 18 | `feminine_model_staff.py`, then steps 12 and 14 | edits that file (can be rerun; `states=staff_walk` re-authors only those): the magic crystal staff fitted to the right fist on its own bone and its 13 states - carried, used as a walking stick on the walk, a cast, a slam, a spin, a low sweep, a parry and a block - then their cloth and pixel art - see [The crystal staff](#the-crystal-staff-step-18) |
| 19 | `feminine_model_one_handed.py`, then steps 12 and 14 | edits that file (can be rerun; `states=wand_attack` re-authors only those, `weapons=mace` builds only that one): three one-handed weapons modelled here - a 30 cm wooden wand, a 63 cm flanged mace and a 40 cm dagger - skinned to the right fist, and their 13 states each (39) - then their cloth, their pixel art and their pickup icons - see [The wand, the mace and the dagger](#the-wand-the-mace-and-the-dagger-step-19) |
| 20 | `feminine_model_dodge.py`, then steps 12 and 14 | edits that file (can be rerun; `states=roll` re-authors only that): the dash and the combat roll, two states played in every stance with whatever is in her hands - then their cloth and pixel art - see [The dash and the combat roll](#the-dash-and-the-combat-roll-step-20) |
| 21 | `feminine_model_chop.py` (after `feminine_model_air.py`), then steps 12 and 14 (`states=axe_chop`) | edits that file (can be rerun): the felling chop, `axe_chop` (28 frames), a woodcutter's blow with the battle axe into a trunk in front of her - drawn back over the right shoulder, swung in nearly level at hip height (the bit strikes at frame 12, 0.24 m to her left and 1.24 m ahead: Larson's Game `world/Felling` stands her there), a beat in the wood, a wrench to free it; both feet planted so blow after blow reads as steady chopping. Built on the axe swing with its plane laid nearly level. `tools/chop_preview.py` previews it against a trunk at the bite. His copy: `generic_masculine_model/masculine_model_chop.py` |
| 22 | `feminine_model_shields.py` (shapes from `shield_shapes.py`), then steps 12 and 14 for the `carry_left/<shield>` items | edits that file (can be rerun; `items=buckler,kite_shield` rebuilds only those): eleven shields beside the round shield - buckler, wicker shield, targe, heater, kite, spiked, tower, gear, lantern, crystal aegis and mirror shield - each on the back of the left forearm where the round shield is, skinned to the forearm like it, so they are drawn in the round shield's states (the sword-and-shield stance's and the dodges'); a left-handed character's comes from the left hand's sheets turned round. The wand, the mace and the dagger also render in the sword stance's states, cut against the round shield (`SHIELD_HAND=1`), so Larson's Game can hold any one-handed weapon with a shield. Their pickups: `items/item_spin_sprites.py`. His copy: `generic_masculine_model/masculine_model_shields.py` |

[`generic_feminine_model/tools/`](generic_feminine_model/tools/) has the helpers for the long runs: a
runner for the scripts, quick previews of states, the unattended, resumable cloth / passes / drawing
pipeline and contact sheets of the drawn result (its README says how and why).

`feminine_model_limb_check.py` is a diagnostic (arm cross-sections over the
jump). The `*_preview.mp4` files and the `*.png` sheets show the results
(`face_rebuild_before_after.png` for step 6, `face_variants.png` for step 7,
`face_expressions.png`, `face_smile_preview.mp4` and `face_talk_preview.mp4`
for step 8, `eye_colors.png` for step 5, `hair_styles.png`, `hair_styles_short.png` and `hair_colors.png` for step 9,
`sprite_outfit.png` and `sprite_layers.png` for steps 10-13,
`pixel_art_compare.png`, `pixel_hair_styles_128.png`, `pixel_hair_styles_64.png`,
`pixel_colour_variants.png`, `pixel_new_items.png`, `pixel_left_handed.png` and
`pixel_palette.png` for step 14, `closeup_clips.png` for step 15,
`more_states.png` and `weapon_states.png` for step 16).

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

![The first six hair styles](generic_feminine_model/hair_styles.png)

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
| `Hair_G_CrewCut` | short and even all over, tapered at the nape and round the ears |
| `Hair_H_SidePart` | a short back and sides, the top a little longer and combed across from a deep side parting |
| `Hair_I_Undercut` | buzzed sides and back, the long top swept back |
| `Hair_J_BeanieLong` | long straight hair under the beanie (`Hat_B_Beanie`): parted in the middle, swept out to the temples, falling past the shoulders from under the cuff |
| `Hair_K_BeanieShort` | the crew cut under the beanie: the nape, sideburns and a little over the ears showing below the cuff |

![The five short and beanie styles](generic_feminine_model/hair_styles_short.png)

The last three and the crew cut are the shorter, more masculine cuts. The two
beanie styles are pressed in under the inner surface of the `Beanie` object
(build it first, step 11) and are meant to be worn with it; the sprite renders
cut the beanie against `Hair_J_BeanieLong`.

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

![Every hair style in the fourteen colours](generic_feminine_model/hair_colors.png)

Every hair style, the long waves included, comes in fourteen colours: five
natural, five dyed, three greens and royal blue. Each colour is a collection in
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
| `HairColor_14_RoyalBlue` | dyed: a deep, rich royal blue, darker and less electric than `09` |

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

## The original masculine model (`generic_masculine_model/`)

He is a Tripo mesh on a Mixamo rig, as she was before her face was rebuilt,
her parts cut and her wardrobe made. Rather than doing all of that again on
his mesh (her garments came from model files that are not in this
repository), her finished body is fitted to his shape, and everything made
for her is moved onto the fit - so he has every item, hair style, face part
and weapon she has, with the same topology, materials, colour channels and
weights, and her scripts animate and draw him. His working file is
**`generic_masculine_model.blend`** (Git LFS).

| Step | Script | What it does |
|---|---|---|
| 1 | `masculine_model_fit.py` | poses his rig into her T-pose (the palms' turn shared by arm, forearm and hand), scales him to 1.80 m on her scale (1 unit = 1.70 m: he is 1.059 units), re-joints her rig at his joints and fits her body and its default face parts to his surface: a non-rigid ICP (per-vertex affine transforms, the stiffness relaxed step by step) from her body skinned onto his joints, with landmarks on the face, his crumpled Tripo eyes and brows left out, a stiffness floor that keeps her clean face, the ears placed whole by ICP onto his, and the eyes carried round their eyeballs (scaled to his eye's width, the opening narrowed to his) |
| 2 | `masculine_model_transfer.py` | makes the working file from hers and the fit: the body and parts take their fitted places, the other ears, noses and mouths their default's fit plus their own shape, rigid pieces (swords, shields, scabbards, weapons, hoops, ties, the sun hat, bangles, teeth, eyes) move whole (scaled where they fit round him), the brows and makeup (decals just off the skin) lifted off his skin as they were off hers, everything else - garments, hair - is warped with the body and pushed out of his skin; the rig is re-jointed, the body renamed `tripo_node_f83c536a` |
| 3 | `masculine_model_sprite_actions.py`, `_weapons.py`, `_moves.py`, `_conversation.py` | his first six states, the weapons fitted to his fists, the 50 states after them and the five conversation clips - her scripts on his rig, with her rig conventions, springs and face poses through `masculine_model_rig.py` (her helpers pointed at his body, his chest, seat and belly springs stiffer and gentler) |
| 3b | `masculine_model_armed.py` (runs `masculine_model_keep_v1.py`), then `masculine_model_blade.py` | her step 17 on his rig: the second version of the 47 held-weapon states, his first ones kept as `Sprite_<State>_v1`, the axe and crossbow on their own bones - every hand reaches its grip on him; then the sword alone's 11 states and the axe's crouched sweep in their first version |
| 4 | `restart.sh` | her pipeline (`generic_feminine_model/tools/`) on his scripts: the cloth bakes into `cloth_cache/`, then every item's passes and drawing into Larson's Game's `assets/sprites_masculine/`, unattended and resumable - run it again after a container restart |

What he shares with her rather than copies: the states table
(`masculine_model_states.py` is hers, so both bodies have the same 56), the
128-colour palette (`pixel_palette.json`, so his colours match hers), the
hair colours, the reference outfit every layer is cut against, and the
crouch walks' sword held upright as a guard. What is his: his body's shape,
height and face, his rig's proportions (his legs a little shorter than her
long ones, his extra height in the torso and head), his hands on every grip,
and the close-up framing aimed 10 cm higher (1.60 m), as his eyes are. In
the game his sheets are a sprites folder of their own: a character wearing
`body/masculine` takes every item from `assets/sprites_masculine/` (see
that repository's `assets/sprites/README.md`, *Bodies*).

**All of it is drawn** (2026-10-05): all 52 wardrobe items (his body
among them) - the laced dress, the bralette, the makeup and the long hair
styles included - in all 56 states (the sword and shield in their
stance's), and the three weapons in theirs, from the 24 views, in 128- and
64-pixel frames, right- and left-handed, in her palette
(`assets/sprites_masculine/`); and the close-ups of everything a close-up
shows, in his five conversation clips (`assets/closeups_masculine/`).
Each item was compared with hers on contact sheets (his frames over hers,
in the game's layer order, across states and views). Where they differ it is
his shape: the long hair and curls lie wider on his broader shoulders, and
his eyes (the fit scales them to 0.86 of her width) carry a little less
eyeshadow and liner.

To redo one item (after changing it in his file), move its folder out of
the pass cache (`$HOME/pixel_work_masculine/pxcache/<slot>/<item>`) and its
four sheet folders out of `assets/sprites_masculine/<slot>/`, and run
`restart.sh` again: the pipeline renders and draws what is missing (move
only the sheet folders to draw it again from the same passes).

```bash
T=generic_feminine_model/tools; export MODEL_DIR=$PWD/generic_masculine_model
$T/run_in_blender.sh generic_feminine_model/generic_feminine_model.blend masculine_model_fit /tmp/fit.log /tmp/fit.npz
$T/run_in_blender.sh generic_feminine_model/generic_feminine_model.blend masculine_model_transfer /tmp/tr.log \
    /tmp/fit.npz $MODEL_DIR/generic_masculine_model.blend
B=$MODEL_DIR/generic_masculine_model.blend
for s in sprite_actions weapons moves conversation; do $T/run_in_blender.sh $B masculine_model_$s /tmp/$s.log $B; done
generic_masculine_model/restart.sh       # the cloth, then the pixel art
```

## Game sprites (Larson's Game)

[Larson's Game](https://github.com/Larleeloo/Larsons-Game) draws its characters
as stacks of pre-rendered sprite sheets - one sheet per item, per animation
state, per view (8 directions x 3 heights) - and its contract is in that repo's
[`assets/sprites/README.md`](https://github.com/Larleeloo/Larsons-Game/blob/main/assets/sprites/README.md).
Steps 10-13 above turn this model into such a stack: the rendered sheets are in
that repo under `assets/sprites/<slot>/<item>/`.

![The full outfit in every action, composited from the game's sheets](generic_feminine_model/sprite_outfit.png)

![The layers stacking up, one sprite slot after another](generic_feminine_model/sprite_layers.png)

### The actions (step 10)

Everything is authored **in place** on the existing rig, keyed on every frame,
at the game's 30 fps and ground speeds (the game moves the sprite; a planted
foot slides backwards at exactly the ground speed, so it stays still on the
ground in the game). The model is 1.0 unit tall and stands for a 1.70 m woman.

| Action | Frames | Loop | What it is |
|---|---|---|---|
| `Sprite_Idle` | 60 | yes | breathing, weight shifting from foot to foot, a glance round, a blink |
| `Sprite_Walk` | 28 | yes | 1.7 m/s: heel strike, the foot rolling flat, heel lift and toe-off; hips, spine and arms counter-rotating |
| `Sprite_Run` | 20 | yes | 4.2 m/s: midfoot strike, a flight phase, heel kick, pumping arms |
| `Sprite_Sprint` | 16 | yes | 7.0 m/s: high knees, a long flight, a 14-degree lean |
| `Sprite_Jump` | 27 | no | `Jump_Feminine` retimed to the game's jump physics (take-off at 20 %, landing at 82 % of the clip) with the flight's height taken out - the game lifts the sprite itself |
| `Sprite_Attack` | 18 | no | a right-handed diagonal sword slash with the shield arm raised, kept inside the 2.4 m sprite frame |

The legs are solved by an analytic two-bone IK per frame against a rolling foot
(toe up about the heel at heel strike, flat, heel up about the ball of the foot
with the toes kept flat); the pelvis height is solved under the reach of every
planted leg. The upper body is forward kinematics in the rest-pose body frame
(the convention of `feminine_model_jump_build.py`), the attack's sword arm is
IK aimed by the wrist and the blade's direction. Both hands keep one grip in
every action, so the sword stays in the fist. The hair chains and the jiggle
bones are re-baked per action with the jump build's springs, and the face
blinks in the idle and grimaces in the attack. The legs are carried a little
wide of the hips, so a sword at the side or on the hip clears the thighs; in
the jump the arms swing out and the fists turn so a blade in either hand
points forward and out, clear of the body; and the mantle's `cape_swing` bone
is keyed per action (see the wardrobe below). The script prints checks: how
far the planted soles are off the ground and how much they slide.

The actions sit on the NLA track `Sprite_States`, one after another - idle at
frame 1, walk at 101, run at 201, sprint at 301, jump at 401, attack at 501 -
so scrubbing the timeline shows them all. The earlier jump and face tracks are
still there, muted.

### The wardrobe (step 11)

Every sprite slot has at least one item. The slots the model already filled
keep their pieces; step 11 adds the rest, each in its own collection under
`Wardrobe`, all skinned to `Armature.001` (the first item of a slot is the one
the others are cut against, see [Rendering](#rendering-step-13)):

| Slot | Item (sprite folder) | Blender object(s) |
|---|---|---|
| body | `body/feminine` | `tripo_node_bae24199` (with nipples, below), `Body_Caps` (closes the nose, mouth and eye cuts) |
| underwear | `underwear/cotton_briefs` | `Briefs` |
| bra | `bra/leather_bralette` | `Bralette` |
| shoes | `shoes/leather_ankle_boots` | `AnkleBoots` |
| pants | `pants/denim_jeans` | `Pants_ClothSim` (cloth-simulated) |
| shirt | `shirt/plaid_flannel`, `shirt/laced_shirt`, `shirt/laced_dress` | `Shirt_ClothSim`; `LacedShirt` + `LacedShirt_Lace` (a plain linen shirt with long loose sleeves and a V at the throat laced with a leather cord); `LacedDress` + `LacedDress_Lace` (the same bodice and sleeves over a flared wool skirt to mid-calf with a band at the hem) - all cloth-simulated |
| belt | `belt/leather_belt` | `LeatherBelt` - at the jeans' waistband, a brass buckle in front |
| necklace | `necklace/gold_pendant` | `GoldNecklace` - a gold chain round the base of the neck with a drop pendant on the breastbone |
| gloves | `gloves/black_leather` | `Gloves` |
| wristwear | `wristwear/gold_bangle` | `GoldBangle` - right wrist |
| wristwear_left | `wristwear_left/gold_bangle` | `GoldBangle_L` - the same bangle on the left wrist |
| sheath | `sheath/sword_left_hip`, `sheath/sword_right_hip` | `Scabbard_LeftHip`, `Scabbard_RightHip` - a leather scabbard with brass fittings hung from the belt, its tip swung back so a stride clears it |
| ears | `ears/round`, `pointed`, `elven` | `Ears_Round`, ... |
| earrings | `earrings/gold_hoops` | `GoldHoops` |
| nose | `nose/straight`, `button`, `aquiline` | `Nose_Straight`, ... |
| eyes | `eyes/hazel`, `ice_blue`, `amber_slit` | `Eye_Hazel.L`, `Eye_Hazel.R`, ... |
| eyebrows | `eyebrows/arched`, `soft`, `thin` | `Brows_Arched`, ... (a slot of their own now; they used to be part of the body) |
| makeup | `makeup/noir`, `rose`, `plum` | `Makeup_Noir`, ... with their collections ticked |
| mouth | `mouth/full`, `wide`, `heart` | `Mouth_Full` with its teeth and tongue, ... |
| hair | `hair/long_waves`, `bob`, `ponytail`, `pixie`, `braids`, `curls`, `crew_cut`, `side_part`, `undercut`, `beanie_long`, `beanie_short` | `Hair_<Style>`, `HairBase_<Style>`, `HairCap_<Style>` and the ties |
| hat | `hat/straw_sun_hat`, `hat/beanie` | `SunHat`; `Beanie` - a knitted beanie with a folded, ribbed cuff and a little slouch at the back |
| other | `other/wool_mantle` | `Cape` (cloth-simulated) |
| carry_left | `carry_left/round_shield`, `carry_left/sword` | `RoundShield`; `Sword_L` - the sword in the left fist |
| carry_right | `carry_right/sword`, `carry_right/round_shield` | `Sword` - the game's pick-up sword (`items/sword/icon.png` is its pickup); `RoundShield_R` - the shield on the right forearm |

The fitted pieces (briefs, boots, gloves) are cut out of the body's own surface,
their edges relaxed onto clean curves, pushed off the skin and given thickness,
so they carry the body's exact skin weights; the boots are smoothed into an
envelope with a toe box. The rigid pieces are modelled in the frame of the bone
that carries them: the sword along the fist's grip (a hammer grip, the blade
leaning from the knuckle line towards the fingers), the shield on the back of
the forearm, the sun hat's crown fitted round the long waves. The left- and
right-hand versions of the sword, shield and bangle are the same piece built on
the other side's bones.

Fixes in this round:

* **Briefs** cut to cover properly: the waistband just below the hip bones
  (a little higher at the back), the leg openings following the crease of the
  thigh in front and the fold under the seat behind.
* **Nipples** on the base body, in its own skin tone: the mesh round each
  breast's apex is refined (new vertices are appended, so vertex order, weights
  and UVs are kept), a nipple and a faintly raised areola are shaped into it,
  and a point attribute `areola` shades that skin a deeper tone of the same
  colour.
* **The shield** sits nearly twice as far out from the forearm (its centre
  0.068 units, 12 cm, off the forearm bone, `SHIELD_OUT`), clear of the upper
  arm in every pose - which also fixes the parts that went missing from
  behind, where the arm (a holdout) cut through it.
* **The sword** clears the legs: the walk, run and sprint carry the legs a
  little wider (the hip adduction in `feminine_model_sprite_actions.py`), and
  the idle's stance with them.
* **The knees** no longer poke through the jeans at a run or sprint (see
  [Cloth](#cloth-step-12)).
* **The mantle** is a long cape: from a collar round the back of the neck
  down to just above the ankles (`CAPE_HEM`), widening as it falls
  (`CAPE_FLARE`) into a smooth panel that hangs from the shoulder blades,
  slopes a little out behind the legs (`CAPE_SLOPE`) and curves forward round
  her sides, more the lower it goes (`CAPE_ARC`, 27 cm at the hem), so it has
  width from the side instead of being a flat sheet seen edge-on. It
  hangs from a bone of its own, `cape_swing` (a child of `mixamorig:Spine2` at
  the back of the neck), which every action swings back as a run would stream
  it - 3 degrees at idle, 14 at a walk, 30 at a run, 42 at a sprint, up behind
  in the jump's flight - and the cloth follows it with a little lag and
  flutter, so it flows out behind instead of lying on the back. It used to be
  cut against the outfit's long hair and sun hat, which left its top missing
  under any other hair; it is now cut against the body alone, and the game
  draws it in the right place instead (see [Rendering](#rendering-step-13)).
* **The dress** no longer lets the legs through its skirt at a walk, run,
  sprint or jump: the skirt follows the thighs part way (`DRESS_LEG_FOLLOW`),
  is held to that shape more firmly, and is kept round the legs after the
  simulation (`SKIRT_GUARD`, see [Cloth](#cloth-step-12)).


### Cloth (step 12)

The shirt, the pants, the laced shirt, the dress and the mantle are simulated
for every action with Blender's cloth solver on top of their skinning: the
skinned shape is the solver's goal, and each vertex's pin weight says how
firmly it follows it (1 at the waistband, the yokes and the mantle's collar,
falling off to the hems and cuffs; the dress's skirt from 0.85 at the hips to
0.12-0.3 down to the hem, its shape following each thigh part way, so it goes
with the legs and settles instead of swinging on; the mantle follows its swinging bone at 0.5 below the collar down to
0.15 at the hem - any looser and it falls against the back, and each bounce of
the stride ratchets it up the shirt into a bundle). Loops are simulated for four cycles and
the sprite cycle is a crossfade of the last two, so it loops without a jolt;
one-shots start from a second of their first pose held still. A vertex may swing
away from its skinned place but not fly off (the deviation is clamped), and a
`Cloth_Guard` shrinkwrap keeps the shirts, the dress and the pants 3 mm outside
the skin (it comes after the subdivision, so it is the smoothed surface it keeps
out). At a sprint's high knee the kneecap folds its own skin inside out, which
the shrinkwrap cannot see, so the jeans' cache is also pushed out past the knees
along the leg bones' radial direction (`KNEE_GUARD`). The solver alone also
lets a striding leg through the dress's skirt, so its cache gets the same kind
of help (`SKIRT_GUARD`): in every frame each skirt vertex is moved out from the
hips' vertical axis until it is 1.5 cm beyond the furthest leg skin at its
height in its direction, so every ring of the skirt goes round both legs. The
direction is the vertex's skinned place's, not the cloth's own (a fold let in
between the legs would point anywhere and flip from frame to frame), the push
spreads to the neighbours so the skirt tents over a knee or a heel kicked up
behind, and it is eased over a frame either side. The mantle feels a light
wind from ahead (stronger the faster the state) for a little flutter. The
caches are in `cloth_cache/<object>_<state>.pc2`; the `Cloth_Cache` modifiers
point at the idle's, and the renderer points them at the state it draws.

### Rendering (step 13)

```bash
blender -b generic_feminine_model.blend --factory-startup \
    --python feminine_model_sprites.py -- /path/to/Larsons-Game/assets/sprites \
    [items=hair/long_waves] [states=walk] [samples=16] [threads=4] [frames=/tmp/frames]
blender -b generic_feminine_model.blend --factory-startup \
    --python feminine_model_sprites.py -- /path/to/Larsons-Game/assets/sprites icon
```

Larson's Game no longer ships or offers the 512-pixel renders (they were
taken out on 2026-11-15): it draws only the pixel-art styles (step 14), which
are drawn from the current file. Step 13 still renders any item at 512 pixels
from the current file, for a close look or a comparison, but its output
belongs in a folder of its own, not in the game's `assets/sprites`.

* **The contract's camera**: orthographic, the frame 2.4 m wide (2.4 / 1.70
  units) and aimed 0.9 m above the feet, 512 x 512 with a transparent film, from
  the side (0 degrees), at 45 degrees and from straight above, for the eight
  directions `s se e ne n nw w sw`.
* **Layers with holdouts**: an item is rendered with the objects it can be
  hidden behind set to *holdout* - transparent in the picture, still casting
  their shadows - so the game only has to draw the layers in slot order. Every
  layer is held out by the body; the garments by the body and, where one tucks
  into or slips under another, by that one too - the jeans by the boots, the
  shirt by the jeans, the bangle by the gloves - and by nothing worn over them
  (a shirt swapped for another leaves no holes in the layers above it); what
  hangs or is carried outside the clothes (hair, hat, shield, sword) by
  everything worn under it, in the outfit above. The mantle is the exception:
  it is cut against the body alone, and nothing is cut against it, because the
  game draws it out of slot order - under everything when she faces the camera
  (it hangs behind her), and otherwise over the clothes but under the hair, the
  hat and the carried items (long hair falls over it; short hair does not reach
  it). An item can be cut against
  another item of a slot than its first (`holdouts` in `ITEMS`: the beanie is
  cut against the long beanie hair, not the long waves), and the laced shirt
  and dress, which are never worn under the flannel, only against the body - as
  are the necklaces, which the game draws over any shirt: the gold pendant, cut
  against the flannel that covers its chain and drop, used to come out empty
  in every sheet and close-up. The caps over the face's cuts
  do not hold out the ears, nose, eyes and mouth that fill those cuts.
* **Lighting** is fixed to the camera, so every direction is lit alike: from the
  side and at 45 degrees a key from the upper left, a fill from the right, a rim
  from behind; from above a key down the view with four equal rims on the
  diagonals - which looks the same after a quarter turn, so only the `s` and
  `se` birds-eye views are rendered and the other six are those two turned
  (checked against true renders: the same to within render noise).
* **Cycles**, 16 samples with adaptive sampling and OpenImageDenoise, AgX. Each
  frame is rendered only inside the box the item covers in that view, which is
  what makes a nose or an earring cheap. A complete item is 3,042 renders (169
  frames x 18 views: 8 from the side, 8 at 45 degrees, 2 from above): on two CPU
  threads about 0.15 s a render for a face part, 0.3 s for the underwear,
  gloves or boots, 1.3-1.7 s for the body, jeans, shirt and hat and 2.4-3 s for
  the hair, mantle, shield and sword. The frames are kept in `_frames/` beside
  the output folder (or wherever `frames=` says; delete them afterwards) and
  frames already there are skipped, so an interrupted run picks up where it
  stopped. Without `items=` the script renders the outfit - the first item of every slot;
  `items=nose` renders every nose, `items=sword` just the sword.
* **Sheets**: each state's frames left to right, top to bottom, in a full grid
  (60 = 10 x 6, 28 = 7 x 4, 27 = 9 x 3, 20 = 5 x 4, 18 = 6 x 3, 16 = 4 x 4), the
  colour under full transparency zeroed and an entirely empty frame marked with
  one pixel of alpha 1/255 - the game drops trailing empty grid cells, and a
  layer's frame count must match the body's.

### Pixel art (step 14)

Every item is drawn as pixel art in 128 x 128 and 64 x 64 frames - the same
items, states, frame counts, views and framing as the 512-pixel set (the feet
87.5 % down a side frame), each size in a folder of its own beside the item,
`hat/beanie_px128/` and `hat/beanie_px64/`, with a `profile.json` that says
`"pixelArt": true` - and again for a left-handed character, in
`hat/beanie_px128_lh/` and `hat/beanie_px64_lh/`. Every folder has a
`variants.json` of the colours the item can be switched to in the game. In the
game, Pause -> Wardrobe -> Style switches the whole character between the
renders and the two pixel-art sizes, a swatch beside each item picks its
colour, and Hand makes the character left-handed.

![The outfit at 512, 128 and 64 pixels](generic_feminine_model/pixel_art_compare.png)

It is two steps, so the look can be changed without rendering again:

1. `feminine_model_pixel_passes.py` renders every frame once more - as data,
   not as a picture, at 256 x 256: which object each pixel shows (the item,
   something that can stand in front of it, or nothing), the surfaces' own
   colours (Cycles' diffuse and glossy colour passes - glossy is where metal
   keeps its colour), glow, normals, depth, and two AOVs the script adds to
   every material: which **colour channel** the surface belongs to and, for
   hair, **where it is along its strand** (the `Hair_Dye` group's inputs). One
   sample, no bounces, no lights; reduced to a 128 x 128 summary per sheet in
   a cache.
2. `feminine_model_pixel_art.py` draws the pixel art from that cache:
   * **Flat materials.** Each item's colours are grouped into its few
     materials (k-means over the item in every frame, per colour channel): the
     flannel is red and dark red, the sword steel, brass and leather. Every
     pixel takes its material's colour, at the material's own lightness and
     made more saturated - no texture noise, the same colours in every frame.
     A pixel-art eye is coloured whole, in its iris colour.
   * **Cel shading.** Three bands - light, mid, shadow - from one light at the
     upper left of the picture, the shadows leaning towards blue-violet and the
     light towards gold; the amber eyes' glow on top; lone pixels merged into
     their neighbours.
   * **Line art.** One pixel wide, on the item's own pixels, a dark shade of
     the colour it edges: round the silhouette, where the item passes in front
     of something farther away (an arm over the chest), and where a layer it is
     drawn over stands in front of it or against it - unless that layer has a
     line there already. So the face in front of the hair gets a line, an arm
     over the shirt keeps just its own, and no edge is drawn twice. Thin parts
     (a brim seen edge-on, a blade) and the face parts are not outlined.
   * **Colours that change.** Every material belongs to a channel: *own* (what
     the item's colour picks - a shirt's cloth, a mouth's lips, the hair, an
     earring's gold), *skin* (wherever skin shows: the body, ears, nose, round
     the lips) or *fixed* (teeth, soles, laces, the mantle's border, the belt,
     scabbards, sun hat, sword and shield). A channel can take any of the
     fourteen hair colours - jewellery gold or silver too - and the body's is
     the skin tone every layer follows. A material is moved to the colour,
     keeping how much lighter or darker, more or less saturated and which way
     off in hue it was from its channel's main material, so the flannel's
     check stays a check. Hair is drawn from where each pixel is along its
     strands, so every hair colour - roots, lengths, ends, dip-dyed ombres -
     comes out as the Blender hair colour does.
   * **Palette swaps.** A sheet is a palette PNG whose palette entries are the
     item's colour *labels* (one per material and band, one per material and
     line kind), coloured in the item's own colours; `variants.json` gives
     every label's colour in every option, so the game recolours an item by
     swapping its sheets' palette - one set of sheets for every colour.
   * **One palette.** 128 colours for everything - every item, every colour
     option, both sizes, both hands - 100 fills and 28 darks for the lines,
     clustered in OKLab from every shade of every material in every colour,
     weighted so a small gold earring gets colours of its own beside acres of
     skin and denim. In two rounds, so the hundreds of colour options cannot
     crowd out an item's own colours: 36 fills and 16 lines for the items' own
     colours first, then the other 64 fills shared out among the colour
     options, a few shades each (`families` in the `.json`). An option's colours
     snap only to its own shades or to the items' own colours, never to
     another option's, so no item's royal blue can come out as its electric
     blue. Colours are brought inside sRGB by lowering their chroma (lightness
     and hue kept) before any of this, so a vivid red stays red instead of
     clipping to pink: `pixel_palette.png`, `.gpl` (GIMP, Aseprite) and
     `.json`.
   * **Left-handed.** A left-handed character is the right-handed one in a
     mirror. Its sheets are drawn from the data of the mirrored direction,
     turned over (normals too, so the light still comes from the upper left),
     taken from the item's twin on the other side of the body: the sword in
     the left hand is the right-hand sword mirrored, the bangle on the left
     wrist the right one's, the scabbard on the left hip the right one's.

```bash
blender -b generic_feminine_model.blend --factory-startup \
    --python feminine_model_pixel_passes.py -- /tmp/pixel_cache [items=hat] [states=walk]
python feminine_model_pixel_art.py /tmp/pixel_cache /path/to/Larsons-Game/assets/sprites \
    [items=hat] [sizes=128,64] [hands=right,left] [states=walk] [palette=pixel_palette.json]
```

The drawing step needs numpy and Pillow (Blender's own Python has numpy). With
`palette=pixel_palette.json` it keeps the colours the other items were drawn
in, so one item can be redrawn on its own. On four CPU cores the passes took
about eight hours for all 52 items (four processes, split with `items=`; the
carried items and hats are the slowest, as they are cut against the whole
outfit, long hair and all, and the mantle for its size). Existing files are skipped, so a process that
stops picks up where it left off - which matters, as a heavy item can take a
process to 4 GB and four of them fill 14 GB. Drawing all 29,952 sheets took
about 40 minutes (four processes split with `states=` and `hands=`).

The hair styles and colours, the colours of the other items, the new items and
the left-handed character, at 128 pixels (idle, first frame, shown at twice the
size), and the palette:

![The hair styles in every colour](generic_feminine_model/pixel_hair_styles_128.png)
![The recolourable items in the fourteen colours](generic_feminine_model/pixel_colour_variants.png)
![The new items](generic_feminine_model/pixel_new_items.png)
![Right- and left-handed](generic_feminine_model/pixel_left_handed.png)
![The 128 colours](generic_feminine_model/pixel_palette.png)

### Cutscene close-ups (step 15)

Cutscenes in the game draw their characters close up - waist up, a face about
50 pixels tall in a 128-pixel frame instead of 12 - and still as layers, one
per item, so they can be dressed in anything and recoloured like the game
sprites: the player's own character can be in a cutscene.

`feminine_model_conversation.py` authors five looping conversation clips on
the rig, keyed into actions `Sprite_Listen`, `Sprite_Talk`, ... and registered
in `feminine_model_sprite_actions.py` (`CLIPS`), so the cloth bake and the
renderers take a clip as they take a state:

| Clip | Frames | |
|---|---|---|
| `listen` | 90 | attentive: breathing, two nods, a blink, a little smile |
| `talk` | 120 | speaking: mouth shapes, the right hand coming up open and beating with the words, brows lifting on the stresses |
| `explain` | 120 | both hands up shaping an idea, then palms down; nods and mouth shapes |
| `laugh` | 60 | an open smile, eyes narrowed, shoulders bouncing |
| `surprise` | 60 | brows up, mouth open, a lean back, a hand to the chest |

Every clip starts and ends on one quiet pose (arms down, head turned a few
degrees to the left, mouth closed), so a cutscene can cut from any to any as a
line starts. The legs stand as in the idle; the upper body is forward
kinematics with the hands turned palm up or palms together for the gestures;
the face is the face rig's poses (the mouth shapes `AA`, `EE`, `OH`, `MBP`, ...
in sequence, `Smile`, `SmileOpen`, `Surprise`, `Blink` and brow lifts); hair and
soft tissue are re-baked with their springs. `preview=DIR` renders quick
contact sheets of the clips for the two outfits in `CAST`.

They are rendered like the pixel art (step 14) with `closeup` - every item of
a slot that can show in the frame (`CLOSEUP_SLOTS`: body, bra, shirts,
necklace, gloves, both wrists, ears, earrings, noses, eyes, eyebrows, makeup,
mouths, hair, hats and the mantle), each cut against the outfit as the game
sprites are, from the one view a conversation needs (side, `se`: front-left
three-quarter; the game mirrors the character on the right of a two-shot),
framed 0.62 m wide and aimed 1.50 m up - into a cache of its own (the eyes,
brows and makeup cut against the nose as well as the body: the face's parts
fill cut-outs in it, and from three-quarters the far eye would show through
the nose's), whose `framing.json` tells the drawing step to write
`assets/closeups/<slot>/<item>_px128/<clip>_side_se.png` (and `_px64`) with the
close framing in `profile.json`. A face 50 pixels tall is drawn as one: an eye
keeps its white, with a dark line along its upper lid, instead of being a dot
of its iris colour as in a 12-pixel face.

```bash
blender -b generic_feminine_model.blend --python feminine_model_conversation.py -- generic_feminine_model.blend
blender -b generic_feminine_model.blend --python feminine_model_cloth_bake.py -- \
    garments=Pants_ClothSim,Shirt_ClothSim,LacedShirt,LacedDress,Cape states=listen,talk,explain,laugh,surprise \
    generic_feminine_model.blend
blender -b generic_feminine_model.blend --python feminine_model_pixel_passes.py -- /tmp/closeup_cache closeup
python feminine_model_pixel_art.py /tmp/closeup_cache /path/to/Larsons-Game/assets/closeups \
    palette=pixel_palette.json
```

A close-up renders fast - one view, the item filling the frame: about a
third of a second a frame, a few minutes a layer. The cloth is the slow part:
the flannel shirt's clips, colliding with the jeans, took over ten minutes
each.

![Close-ups: a face built up layer by layer (body, ears and nose, eyes, brows,
mouth, hair, shirt and pendant), then two characters through listen, talk,
explain, laugh and surprise - the second in other colours, any skin tone, and
mirrored as the game draws her on the right - in 128 and 64 pixels](generic_feminine_model/closeup_clips.png)


### More states and the weapons (step 16)

Beyond the first six, the character has **50 more states**, all authored the
same way - in place, keyed on every frame at 30 fps, the legs IK'd to rolling
feet, the springs re-baked, the face keyed - on the same NLA track, from frame
1301 on. Every state is in one table, `feminine_model_states.py`, which the
Blender scripts, the pixel-art step and Larson's Game (its `AnimState`) all
follow: its frames, whether it loops, its **stance** - what is in her hands
while it plays - the speed the game moves her at, and the state the game shows
instead where a character has no sheets for it (always one of the first six in
the end).

| Stance | What she holds | States (frames) |
|---|---|---|
| sword | the wardrobe's own carried items: the sword, the shield | `crouch_idle` (48), `crouch_walk` (32, 0.9 m/s), `crouch_walk_fast` (24, 1.8 m/s), `spin_attack` (24), `parry` (18), `shield_ready` (30, loops), `shield_bash` (20) |
| free | nothing: the hands are empty | `pickup` (30), `crouch_pickup` (30), `emote_laugh` (48), `emote_cry` (60), `emote_surprise` (36), `emote_angry` (48) |
| axe | the battle axe, in both hands | `axe_idle`, `axe_walk`, `axe_run`, `axe_sprint`, `axe_crouch_idle`, `axe_crouch_walk`, `axe_jump` (27), `axe_attack` (24), `axe_heavy_attack` (32), `axe_spin_attack` (30), `axe_crouch_attack` (24), `axe_parry` (18), `axe_block` (30, loops), `axe_chop` (28: felling a tree) |
| bow | the longbow in the left hand, the right on the string | `bow_idle`, `bow_walk`, `bow_run`, `bow_sprint`, `bow_crouch_idle`, `bow_crouch_walk`, `bow_jump` (27), `bow_draw` (24), `bow_fire` (18), `bow_crouch_draw`, `bow_crouch_fire`, `bow_parry` (18), `bow_block` (30, loops) |
| crossbow | the crossbow in both hands | `crossbow_idle`, `crossbow_walk`, `crossbow_run`, `crossbow_sprint`, `crossbow_crouch_idle`, `crossbow_crouch_walk`, `crossbow_jump` (27), `crossbow_fire` (30), `crossbow_crouch_fire` (30), `crossbow_parry` (18), `crossbow_block` (30, loops) |

Each stance's idle is 48 frames, its walk 28 (1.7 m/s), run 20 (4.2 m/s),
sprint 16 (7.0 m/s), crouch 48 and crouch walk 32 (0.9 m/s), at the first
six's speeds. What they are:

* **crouching** - the hips 15 cm down and the back leant 24-28 degrees; the
  walks are the first six's gait model lowered, shorter-stepped and wider, the
  arms close in with the sword low and the shield up in front;
* **the pick-ups** - standing, a step in and a bend at hips and knees, the left
  hand bracing on the thigh; crouched, a reach forward from the crouch: the
  right hand goes out open to an item hovering at knee height in front (where
  the game's items float), closes on it at half way, brings it up to look at;
* **the emotes** - a laugh (head thrown back, a hand on the belly, then doubled
  over slapping a thigh, the shoulders bouncing), a cry (head down, the hands
  over the face, the shoulders shaking with sobs, a wipe of the eyes), surprise
  (a start: a dip and a jolt back, both hands up open, a tremble), anger (fists
  clenched, a stamp, a fist shaken, the head shaking), each with its face;
* **the sword and shield** - a spin attack (a full turn, the blade held out
  flat, the mantle flung out), a parry (the blade swept across to catch a blow,
  the shield in), the shield held up in front, ready, and a shield bash (a step
  in behind it);
* **the battle axe** (the heavy weapon) - carried across the body in both
  fists; its attack (a diagonal chop from over the shoulder), a heavy attack (a
  great overhead blow, the body bent into it, the head into the ground), a spin
  attack (wound up to the left, a full turn with the axe held out flat at arm's
  length - the left hand lets go as it sweeps across and takes it again by the
  butt), a crouched attack (a low sweep), a parry with the haft and a block,
  the haft held up across;
* **the bow** - held low in the left hand; the draw (the right hand to the
  quiver at the hip, the arrow nocked, the bow raised and the string drawn to
  the jaw, held), the loose (the string snaps forward, the drawing hand flies
  back past the jaw, the bow comes down), the same crouched, a parry and a
  block with the bow held across in both hands like a staff;
* **the crossbow** - at the ready across the body; the shot (raised to the
  shoulder, aimed, the kick, lowered), crouched too, a parry and a block with
  it held up across;
* **the weapons' jumps** - the first six's jump frame for frame (the crouch,
  the take-off at 20 %, the landing at 82 %, the same 27 frames, so the game's
  jump physics fit them all), the weapon held through it: the axe and the
  crossbow in both hands, the bow in the left with the free right arm swinging
  for balance; it dips with the crouch, comes up as she leaves the ground and
  drops into the landing, and the mantle streams up behind her in the air.

The weapons are **`feminine_model_weapons.py`**: the files in
[`items/`](items/) scaled to their real sizes - a 95 cm axe, a 1.30 m recurve
bow with a 76 cm arrow, an 85 cm crossbow with a 32 cm bolt - and skinned 100 %
to the hand that carries them, like the sword. A weapon is animated, not the
hands: a state keys where the weapon's grip is, which way its haft (stock,
limbs) points and which way its edge (top, back) faces; the carrying hand is
put on the grip by IK and the other hand on the weapon's second grip (the
haft above or below, the fore-stock, the string). The bow's string has a
nocking point on a bone, `bow_string`, that slides back along the arrow as it
is drawn; the arrow (`bow_arrow`) slides with it and the crossbow's bolt
(`xbow_bolt`) is scaled to nothing once shot. `feminine_model_moves.py`
prints how far any hand misses its grip - a few centimetres at most, in the
widest swings.

The cloth is baked for every new state (step 12; a crouch's pants fold at the
knee, the mantle is flung out in the spins, each stance's walk sees the wind of
its speed), and the pixel art drawn (step 14) - every wardrobe item in every
new state, a carried item only in its own stance's states: the sword and the
shield in the sword stance's, a weapon in its stance's, nothing in the free
states'. The weapons' passes are cut only against what is worn (their other
hand is empty), and their colours are fixed. `feminine_model_sprites.py ...
icon icons=battle_axe,longbow,crossbow` renders their pickup icons.

The passes renderer is faster for it: the render's EXR is read in one numpy
call instead of a scanline at a time, the 2 x 2 reduction is four strided adds
instead of a sum over reshaped axes, the render file is in memory
(`/dev/shm`), compositing is off and the lights are no longer switched on and
off for every view - a visibility change that had Blender rebuild the render's
scene each time. The same passes, bit for bit, in two thirds of the time.

```bash
blender -b generic_feminine_model.blend --python feminine_model_weapons.py -- generic_feminine_model.blend
blender -b generic_feminine_model.blend --python feminine_model_moves.py -- generic_feminine_model.blend
blender -b generic_feminine_model.blend --python feminine_model_cloth_bake.py -- states=crouch_idle,axe_walk
blender -b generic_feminine_model.blend --python feminine_model_pixel_passes.py -- /tmp/pixel_cache \
    states=crouch_idle,axe_walk threads=1
python feminine_model_pixel_art.py /tmp/pixel_cache /path/to/Larsons-Game/assets/sprites \
    palette=pixel_palette.json states=crouch_idle,axe_walk
```

![The new states in 128-pixel pixel art, the first outfit stacked as the game draws it: crouching,
the pick-ups, the emotes, the sword's spin and parry, the shield up and the bash](generic_feminine_model/more_states.png)

![The weapons' stances: the battle axe's idle, walk, attacks, heavy blow, spin, crouched sweep and block;
the bow's idle, run, draw, loose, crouched draw and block; the crossbow's idle, sprint, shots, parry and
block](generic_feminine_model/weapon_states.png)

All of it is a lot of computing: about 4,500 frames of cloth - some seven
hours on four cores, the flannel shirt colliding with the jeans the slow part -
then 1,422 new frames of each of the 55 items from 18 views rendered into the
passes and drawn, about a day more, the hair the heaviest (a render of it
takes up to 4 GB: two at a time with a draw beside them fit in 16). The game
gained 222,528 sheets, 283 MB of palette PNGs.

### The weapon moves, second version (step 17)

Every state with something in the hands was animated again - the first six
(the sword stance's idle, walk, run, sprint, jump and attack) and the sword
and shield's crouches, spin, parry, guard and bash; the battle axe's,
the bow's and the crossbow's every state, but the bow's and the crossbow's
parries and the axe's crouched sweep (its first version was liked better):
47 states, `feminine_model_states.REDONE`. The first ones looked
stiff - weapons hugged to the chest, cramped elbows, strikes made with the
feet planted and nothing behind them, a blade flipped upright in front of the
face when running. The second version follows how people who are good with
these weapons move:

| Weapon | What the references say | What the states do now |
|---|---|---|
| sword and round shield | the shield is used actively, held out in front and turned to meet a blow, not hugged ([experimental archaeology with round shields](https://combatarchaeology.org/round-shields-and-martial-practices-of-the-viking-age/)); a cut starts in the hips, the shoulders and arm follow and the sword arrives last, landing as the stepping foot lands ([HEMA cutting mechanics](https://science-and-fiction.org/swordfighting/cuts.html), [Académie Duello](https://www.academieduello.com/?p=4434)) | at ease: the shield across the front, the point low at the right; the attack is a compact forehand slash - chambered at the right shoulder (not over the head), the left foot steps in, the hips drive, the arm straightens as the blade lands, the shield opens out of its way, the follow-through past the left hip; the parry a hanging parry above the right temple with half a step back; the shield guard rim-at-the-chin with the sword cocked high over it; the bash a step and a hip drive; the spin a full turn on the ball of the left foot, the right foot carried round |
| two-handed axe | the left hand stays at the knob, the right starts near the head and slides down the haft to meet it at the strike; the off hand brakes the swing so the head stays in front ([a primer on the axe](https://www.artofmanliness.com/skills/outdoors/a-primer-on-the-ax-how-to-use-an-ax-safely-and-effectively/), [Hurstwic](https://www.hurstwic.com/)) | held at a low ready, the head forward past the right hip; the attack lifts it over the right shoulder, cocked, and chops diagonally down to the lower left with a step, the right hand sliding down to the knob as it lands; the heavy blow heaves it over the head, rises onto the back foot and drops everything into a vertical chop to the ground; the crouched sweep goes on round past the left side with the whole body turning after it; the spin a full turn with the hands together at the knob |
| bow | the shot cycle: stance, set-up, draw, anchor, aim, release, follow-through ([archery biomechanics](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2025.1650300/pdf)); side-on to the target, the body "laid into the bow" ([English longbow technique](https://historyrise.com/article/the-techniques-of-shooting-and-shooting-accuracy-for-english-longbowmen/)) | carried upright in the hand in front of the left hip (no longer slung back over the shoulder), tilted forward when running; drawing, she turns side-on into a wide power stance with the feet turned out, the bow arm straight at the target, the string drawn to the corner of the mouth, the drawing elbow up and back; the loose sends the hand back along the jaw and the bow tips forward in the hand - held, then lowered |
| crossbow | the stock in the shoulder pocket with a cheek weld, the support hand on the fore-stock pressing it back into the shoulder, the firing elbow in close, the leading foot at the target ([crossbow shooting positions](https://steambow.at/en/blogs/news/crossbow-academy-pt-7-what-shooting-positions-work-with-a-crossbow)); carried with the bow end pointed safely down ([crossbow safety](https://www.deeranddeerhunting.com/?p=208331)), as a long gun at the [low ready](https://www.americanrifleman.org/content/the-low-ready-position) | carried at the low ready, the butt under the right arm and the bow end down in front; the shot comes up into the shoulder as she blades to the target, cheek on the stock, a breath held, a short kick that the stance soaks up, a held follow-through, lowered, and a new bolt laid in |
| on the move | the free arm swings, the arms that hold something carry it close and let it ride the steps | the gaits narrower (the feet nearer the line of travel), the free arm swinging, the weapon bouncing a little late; the jumps tuck the legs in the air |

And the user's own notes, all taken up: the bow carried differently and
drawn in a wider, toes-out power stance with the front arm extended and the
arrow drawn to the mouth; the sword's attack a proficient slash, not an
over-the-head chop; the axe's grip, attack and heavy attack redone and the
crouched attack given its follow-through; the crossbow after professional
shooting form.

How it is built - `feminine_model_armed.py`, on the machinery of
`feminine_model_moves.py` (the same rig conventions, foot model and leg IK,
springs, face poses and cloth):

* **keys** are monotone cubics (Fritsch-Carlson): no overshoot between keys,
  so a held pose holds and a strike accelerates into its key;
* **swings are arcs** (`Swing`): the hands go round a pivot (the shoulders) in
  a swing plane - or round a cone below the shoulders for a low sweep - the
  weapon cocked behind the arms and coming into line with them at the hit,
  its edge leading; in a level chest frame, so the arc stays in front of the
  body however far it leans into the blow;
* **natural arms** (`NaturalArms`): of every elbow position that reaches the
  grip, the arm IK keeps the one that least twists and bends the wrist (a
  T-pose's palm-down forearm is neutral), keeps the elbow down and out, near
  the keyed pole and near last frame's; a round haft lets the fist take it
  from any side, so its roll is searched too; the collar bone lifts as an arm
  goes up and rolls forward as it reaches across; the strapped shield's arm
  is solved for where the shield faces, with up to 40 degrees of forearm turn;
* **footwork**: steps lift and roll heel to toe; a spin pivots on the ball pad
  (the foot model turns about the ball joint, so the foot is shifted to keep
  the pad still) while the other foot is carried round off the ground and put
  down as the turn completes;
* **the axe and the crossbow ride bones of their own** (`axe_haft`,
  `xbow_stock`, the bolt's bone parented to the stock): they were skinned
  rigidly to the right fist, which made a sliding grip and a shouldered stock
  impossible on this rig's arms (shorter in proportion than a person's); their
  first versions get the bones keyed where the right fist held them, so they
  render exactly as before. So this step comes after steps 10 and 16: running
  them again writes the first version's moves back (run this one again after
  them), and running `feminine_model_weapons.py` again skins the weapons to
  the fist once more - which the bones made here cannot undo (every action is
  keyed in their frames), so this script then stops and says so;
* the face, the cape's swing and the springs are keyed as before.

**The sword alone.** The second version's sword-and-shield moves hold the
shield up; with no shield worn - the sword alone, or nothing in hand - that
arm was held up round nothing. So the first version of the sword stance's
moves is kept as states of their own, `blade_<state>` (idle, walk, run,
sprint, jump, attack, the three crouches, spin attack and parry; stance
`blade`), which Larson's Game plays whenever no shield is carried:
`feminine_model_blade.py` copies each `Sprite_<State>_v1` to
`Sprite_Blade_<state>` on the NLA track and their first-version cloth caches
to `cloth_cache/<garment>_blade_<state>.pc2`; their sheets are the archived
first version's (no rendering). It also puts the axe's crouched sweep back
to its first version (the second kept, off the track, as
`Sprite_Axe_crouch_attack_v2`).

**A/B.** `feminine_model_keep_v1.py` (run by the armed script itself) copies
every redone state's first action to `Sprite_<State>_v1` before the new one
is written; their cloth caches are in `cloth_cache_v1/`.
`tools/ab_preview.py ... versions=v1,new` renders the two side by side
(a contact sheet, or a video); [`animation_ab/`](generic_feminine_model/animation_ab/)
has a video per weapon. In Larson's Game the first version's sheets are kept
in `assets/animations_v1/` and **F9** (or Settings -> Animations) switches
between the two.

[![The weapon moves' first and second versions as the game draws them](generic_feminine_model/pixel_weapon_moves_ab.png)](generic_feminine_model/pixel_weapon_moves_ab.png)

*The game's 128-pixel sheets, first version over second (`tools/contact_sheet.py`):
the slash and the spin, the axe at the low ready, its attack, heavy attack and
crouched sweep; the bow carried in the hand, drawn to the mouth and loosed from
the wide stance; the crossbow at the ready and shouldered; the bow at the run.*

[![The same for the masculine model](generic_masculine_model/pixel_weapon_moves_ab.png)](generic_masculine_model/pixel_weapon_moves_ab.png)

*The same frames on the masculine model (`masculine_model_armed.py`).*

**Drawing again without changing a colour.** The pixel art samples each item's
materials from its first six states (`ItemColours.SAMPLES`) - which are
re-animated here - while its emotes', pick-ups' and the parries' sheets are
not drawn again. So the new sheets are drawn **pinned** (`pin`): an item that
has sheets already keeps its palette labels - the materials found now are
matched to the ones it had, the new sheets written with the existing palette
and its `variants.json` kept (the archived first version's, which the game
colours both versions with) - so the untouched sheets, the archived first
version and the new one all agree. The matching: hair's ten strand buckets
are the same materials whatever their colours; anything else is matched
within its colour channel (own, skin, fixed) on its colours (OKLab) and,
where that changed grossly, on how much of the item it covers - both counted
as drawn, once per item and hand (an eye's white is drawn in its iris's
colour, and the new poses light the iris differently: its coverage is what
stays the same); where a pose shows more materials than there were, the
extra ones take the old labels nearest them.

```bash
blender -b generic_feminine_model.blend --python feminine_model_armed.py -- generic_feminine_model.blend
blender -b generic_feminine_model.blend --python feminine_model_cloth_bake.py -- states=idle,axe_attack
python feminine_model_pixel_art.py /tmp/pixel_cache /path/to/Larsons-Game/assets/sprites \
    palette=pixel_palette.json states=idle,axe_attack pin
WORK=$HOME/pixel_work tools/restart.sh states=redone      # the lot: bakes, passes, drawing
```

### The crystal staff (step 18)

The **magic crystal staff** from [`items/magic crystal staff 3d model/`](items/magic%20crystal%20staff%203d%20model/)
is a weapon with a stance of its own, like the battle axe, the bow and the
crossbow: `feminine_model_staff.py` (and `masculine_model_staff.py`, the same
on his rig) fits it to the right fist - 1.50 m, the shaft held 1.00 m up from
the butt, just below the crystal's iron claw - on a bone of its own,
`staff_shaft`, and authors its **13 states** (`feminine_model_states.STAFF`,
the axe's set) on the machinery of step 17 (`feminine_model_armed.py`, whose
`Poser` now has a staff: one fist on the shaft, the other hand `slide` along
it and, where the arm cannot reach that far, as near to it as it reaches):

| State (frames) | What she does |
|---|---|
| `staff_idle` (48, loops) | at ease, the staff standing on the ground beside her right foot, the crystal by her head |
| `staff_walk` (28) | **used as a walking stick**: planted ahead as the left heel strikes, she walks past it while it stays put on the ground, then swings it forward to plant it again |
| `staff_run` (20), `staff_sprint` (16) | carried at the trail, slanted forward along the right side |
| `staff_crouch_idle` (48), `staff_crouch_walk` (32) | crouched, leaning on it, the butt on the ground ahead |
| `staff_jump` (27) | the first six's jump with the staff upright in the right hand |
| `staff_attack` (24) | the cast: brought down level, the left hand forward on the shaft, and the crystal driven straight out at the enemy's chest through the left hand, held a beat |
| `staff_heavy_attack` (32) | the slam: both hands on it, heaved up and back over the right shoulder, the crystal hanging behind, then driven down into the ground in front |
| `staff_spin_attack` (30) | a full turn on the ball of the left foot, both hands on the middle of the staff, swept round flat |
| `staff_crouch_attack` (24) | from the crouch, a low sweep at the shins, the body turning after it |
| `staff_parry` (18) | thrown up level over the head, the hands wide, to take a blow from above |
| `staff_block` (30, loops) | braced behind it, held across the body |

The blows start and end at rest, one-handed: the left hand comes onto the
shaft in the first frames and lets go in the last. Its material is
`Staff_Tex` (a fixed colour); it is drawn only in its own states, cut only
against what is worn (the other hand is empty), like the axe.

```bash
T=generic_feminine_model/tools
$T/run_in_blender.sh generic_feminine_model/generic_feminine_model.blend feminine_model_staff /tmp/staff.log \
    $PWD/generic_feminine_model/generic_feminine_model.blend
# a look at the moves before baking anything (module=staff authors them into the open file)
$T/run_in_blender.sh generic_feminine_model/generic_feminine_model.blend armed_preview /tmp/pv.log \
    /tmp/staff.png module=staff states=staff_walk,staff_attack step=3 views=side:se,side:e
WORK=$HOME/pixel_work $T/restart.sh states=staff         # the cloth, then the pixel art
generic_masculine_model/restart.sh states=staff          # his
```

### The wand, the mace and the dagger (step 19)

Three **one-handed weapons**, modelled in `feminine_model_one_handed.py` (and
`masculine_model_one_handed.py`, the same on his rig; there are no source
files for them) and skinned to the right hand, like the sword, each with a
stance of its own of **13 states** (`feminine_model_states.WAND`, `MACE` and
`DAGGER`, the axe's and the staff's set; `states=wand` names all of a stance's
states on the command lines). `Poser` in `feminine_model_armed.py` has them
(`Poser.one_hand`): the fist on the grip, turned freely to wherever the wrist
bends least (for the dagger, edge first), and the left hand on the haft for
the two-handed blows.

| Weapon | What it is | Materials (colour groups, in order) |
|---|---|---|
| wand | 30 cm of carved wood: a dark handle with three rings and a knob, a lighter shaft tapering to a pale tip | `Wand_Wood`, `Wand_Grip`, `Wand_Tip` |
| mace | 63 cm: a flanged iron head (six flanges and a point), an ash haft, a leather-wrapped grip, an iron knob | `Mace_Head`, `Mace_Haft`, `Mace_Grip` |
| dagger | 40 cm: a double-edged steel blade, an iron guard and pommel, a leather-wrapped grip, held point up | `Dagger_Blade`, `Dagger_Hilt`, `Dagger_Grip` |

| State (frames) | wand | mace | dagger |
|---|---|---|---|
| `_idle` (48, loops), `_walk` (28), `_run` (20), `_sprint` (16) | pointed ahead and down like a pen | hanging forward in the hand; over the shoulder at a run | point down by the thigh; at a run held in close |
| `_crouch_idle` (48), `_crouch_walk` (32) | crouched, the wand ready | crouched, the head resting forward | low, the left hand up as a guard |
| `_jump` (27) | the first six's jump with it in hand | | |
| `_attack` (24) | the cast: drawn back by the ear and flicked out at the enemy, held as the spell flies | an overhand smash | a quick thrust |
| `_heavy_attack` (32) | the great cast: drawn round over the head and thrust out with both hands | a two-handed smash into the ground | a slash and a lunging thrust |
| `_spin_attack` (30) | a casting turn | a spin with it flung out flat | a spinning slash |
| `_crouch_attack` (24) | a flick from the crouch | a low sweep at the knees | a rising stab from the crouch |
| `_parry` (18) | a ward swept up before the face | the haft over the head | a parry |
| `_block` (30, loops) | a ward held | the haft held across in both hands | a guard |

The materials are fixed colours (Larson's Game recolours them by tier, by
their order in `variants.json`: the first material's two colour groups, then
the second's and the third's). Each is drawn only in its own states, cut only
against what is worn, like the axe and the staff.

```bash
T=generic_feminine_model/tools
$T/run_in_blender.sh generic_feminine_model/generic_feminine_model.blend feminine_model_one_handed /tmp/oh.log \
    $PWD/generic_feminine_model/generic_feminine_model.blend
WORK=$HOME/pixel_work $T/restart.sh states=wand,mace,dagger   # the cloth, then the pixel art
generic_masculine_model/restart.sh states=wand,mace,dagger    # his
$T/run_in_blender.sh generic_feminine_model/generic_feminine_model.blend feminine_model_sprites /tmp/icons.log \
    /path/to/Larsons-Game/assets/sprites icon icons=wand,mace,dagger   # the pickup icons
```

### The dash and the combat roll (step 20)

Two **dodges** for Larson's Game (`feminine_model_dodge.py`, and
`masculine_model_dodge.py` on his rig), in a stance of their own, `all`:
played in every stance, so each is rendered with **every carried item** - the
sword and shield, the sword alone, the axe, the bow, the crossbow, the staff,
the wand, the mace and the dagger, the weapon kept in the fist (the axe, the
crossbow and the staff ride their bones, keyed from the right fist; the staff
taken at its balance). Both play in place; the game moves her.

| State (frames) | |
|---|---|
| `dash` (12) | she drops her weight and drives off the back foot - low and leant into it, the back leg straight behind, both arms swept back with the weapon trailing - glides, brakes on the back foot coming through and comes up ready (the game carries her ~3.5 m) |
| `roll` (22) | the dash's first `DODGE_SHARED` (5) frames - the push-off - then a dive into a tucked forward roll, chin down, knees to the chest, the weapon held across in front of the shins in both hands, once over onto her feet in a crouch and up ready (~4.7 m) |

The shared push-off is what lets the game decide late: the dodge key starts
the dash at once, and if it is still held when the five frames are over the
game switches to the roll at the same frame, with nothing in the picture
jumping. The roll's turn is the whole posed body turned rigidly about its
middle (the mean of points sampled off the body mesh) and set down so its
lowest point touches the ground, so she rolls over the ground rather than
through it. The cape blows back in both (`CAPE_WIND`).

```bash
T=generic_feminine_model/tools
$T/run_in_blender.sh generic_feminine_model/generic_feminine_model.blend feminine_model_dodge /tmp/dodge.log \
    $PWD/generic_feminine_model/generic_feminine_model.blend
WORK=$HOME/pixel_work $T/restart.sh states=dash,roll          # the cloth, then the pixel art (69 items)
generic_masculine_model/restart.sh states=dash,roll           # his
```

### Aiming up and climbing (step 21)

For the game's heights (its README's *Heights*): the ranged attacks again,
**aimed up** 40° at a target well above her - a flier, a dummy on a ledge -
and a **climb** (`feminine_model_aim_up.py`, `feminine_model_climb.py`, and
`masculine_model_aim_up.py`, `masculine_model_climb.py` on his rig).

| State (frames) | |
|---|---|
| `bow_draw_up` (24), `bow_fire_up` (18) | the draw, held at full draw, and the loose, aimed up |
| `crossbow_fire_up` (30) | the shot, the stock at the shoulder, aimed up |
| `staff_attack_up` (24), `wand_attack_up` (24) | the casts, the crystal thrust and the wand flicked up at the enemy |
| `climb` (32, loops) | empty hands, on a rock face in front of her: hand over hand and foot over foot, played in place (the game carries her up at ~0.82 m/s and holds the frame while she hangs still) |

Each aimed-up state is its level state's action frame for frame with the
upper body leant back from the waist - the spine's three bones turned by
their share of the angle - so the shoulders, the arms, the head and the
weapon turn with it and the shot leaves 40° higher: an archer shooting
uphill keeps the T of the shoulders and bends at the waist. The hips and the
feet stay as they were. The game picks them when the target is 20° and more
above her hands. The climb is built on the dodge's poser (both fists IK'd to
holds that slide down the face) and the armed poser's legs.

```bash
T=generic_feminine_model/tools
B=generic_feminine_model/generic_feminine_model.blend
$T/run_in_blender.sh $B feminine_model_aim_up /tmp/aim.log $PWD/$B      # check: how high each shot points
$T/run_in_blender.sh $B feminine_model_climb /tmp/climb.log $PWD/$B
WORK=$HOME/pixel_work $T/restart.sh states=aim_up,climb                  # the cloth, then the pixel art
```

### Stepping up and down over a ledge (step 22)

The top of a climb (`feminine_model_ledge.py`, and `masculine_model_ledge.py`
on his rig), both with empty hands:

| State (frames) | |
|---|---|
| `ledge_up` (36) | stepping up over the lip: from hanging by both hands on it she pulls herself up until her chest is over it, puts her hands down flat further in and presses up, swings her right foot up onto the top beside her right hand, stands up on it as the hands let go, and brings the left foot up beside it |
| `ledge_down` (36) | stepping down over it, `ledge_up` the other way round: standing at the lip with her back to the drop, she sinks onto her right leg as the left goes down onto the face, puts her hands on the top, takes the right foot down and lowers herself until she hangs by her hands |

Both play in place, and the game carries her along `PATH` - where the
ground under her middle is at each key frame, out from the lip and up from
the top: 1.6 m up and 0.65 m in, from hanging 0.3 m out from the rock to
standing 0.35 m behind the lip. `PATH` follows her hips, so she stays in the
sprite's frame, and Larson's Game keeps the same keys (`Player.LEDGE_PATH`)
and the same monotone cubic between them, so what is fixed in the world
stays fixed on screen: a hand on the lip, a foot on the top. The hands and
the feet are keyed where they are in the world (on the lip, on a hold on the
face, on the top) or, swinging, where they are on her, moved between their
keys in the world, and each frame put where that is from her; the rest is
the dodge's poser (both fists IK'd) and the armed poser's legs.
`ledge_down` is posed from `ledge_up`'s frames in reverse order, but its
cloth, hair and springs are simulated forwards like any state's.

```bash
$T/run_in_blender.sh $B feminine_model_ledge /tmp/ledge.log $PWD/$B
WORK=$HOME/pixel_work $T/restart.sh states=ledge_up,ledge_down          # the cloth, then the pixel art
```

### Riding (step 23)

Sitting the saddled horse (`feminine_model_ride.py`, and
`masculine_model_ride.py` on his rig), with empty hands on the reins:

| State (frames) | |
|---|---|
| `ride` (24) | sitting the saddle, upright, the reins in both fists low over the withers, the feet in the stirrups with the heels down, the knees turned out round the barrel, the hips going with the horse's walk - one stride of its `walk` sheet (0.8 s); the game plays it at a stand (held) and a walk |
| `ride_run` (18) | the gallop: up off the seat in the stirrups, leant forward over the neck, the hands pushed forward along it, the head up to look ahead - one stride of its `run` sheet (0.6 s), the hips rising and falling with it |

The saddled horse is in the scene as `Horse_Mount` (from `mount`'s npz), its
seat where her seat is, hidden except in these two states (`set_mount` in the
sprites script, called from `set_state`). There it is held out in front of
everything (`setup_visibility` adds it to the holdouts), so her far leg is
cut where the barrel hides it, and the sprite the game draws over the
horse's own is right from every view; and the cloth bake has it as a
collider for the garments that hang there (`cloth_bake.ON_MOUNT`: the shirts,
the laced dress, the cape), so a skirt falls over its sides and a cape over
its rump - streaming back at the gallop. The hips are set so the seat is
`SEAT_Z` up whatever the body's proportions, so one `SEAT_Z` serves both
bodies; both fists are IK'd to the reins and both feet put on the stirrups'
treads (the fists reach the reins to within 1.3 cm).

```bash
$T/run_in_blender.sh $B feminine_model_ride /tmp/ride.log $PWD/$B
WORK=$HOME/pixel_work $T/restart.sh states=ride,ride_run          # the cloth, then the pixel art
```

The saddle the game's player carries is a turning item of its own
(`items/item_spin_sprites.py`, `saddle`: the same tack, drawn off the horse;
its blanket recoloured in the game).

### At rest, and the wardrobe's close-ups (step 24)

`rest` (90 frames) is standing easy with empty hands - the main menu's
stance, the portrait's, and the stance of folk with nothing in their hands:
the weight on the left leg, then over to the right and back (the hips going
over the leg that bears them, the free knee soft, the shoulders tilting
against the hips), the arms hanging loose near the body with the fingers
half curled, two slow breaths, a look off to the left and a smaller one to
the right. It loops. `author_rest` in `feminine_model_moves.py` keys it (the
masculine rig the same, from `masculine_model_moves.py`), with cloth caches
of its own (`cloth_cache/*_rest.pc2`). Every item of both bodies has its
sheets (`rest_*.png`); the game falls back to `idle` where one is missing.

```bash
$T/run_in_blender.sh $B feminine_model_moves /tmp/rest.log $PWD/$B states=rest
WORK=$HOME/pixel_work $T/restart.sh states=rest                  # the cloth, then the pixel art
```

A packed render of six items at rest reached about 7.5 GB, so the scheduler
ran one body at a time with `rgroup=3` (`run_in_blender.sh` ends with
`exit 0` even when the kernel kills Blender for memory: the scheduler only
sees the passes missing and renders them again).

**The wardrobe's close-up** is the cutscene framing (step 15) of the rest,
from all eight sides, so the game's mirror can be turned round her face and
shoulders. Every close-up item but the gloves and wrists (below the frame at
rest), each 45 frames - every other frame of the rest (`step=2`), played at
half the rate in the game:

```bash
$T/run_in_blender.sh $B feminine_model_pixel_passes /tmp/cu.log /tmp/cu_cache closeup packed \
    states=rest views=side:s,side:se,side:e,side:ne,side:n,side:nw,side:w,side:sw step=2 items=body,hair
python feminine_model_pixel_art.py /tmp/cu_cache /path/to/Larsons-Game/assets/wardrobe_closeups \
    sizes=128 palette=pixel_palette.json items=hair      # a slot at a time: all at once runs out of memory
```

`packed` close-ups (when `views=` names several) share renders like the game
sprites, about half the time of one at a time; the hair and makeup, which
cannot share, are tiled in one row (`ONE_ROW`), as the rest of the body under
a close frame would otherwise reach down into the cell below it. The
masculine close-ups go to `assets/wardrobe_closeups_masculine/`; the game's
`tools/sprites/make_khorigale.py --closeups` draws the Khorigale's horns on
them.

## The treasure chest (`items/ornate_treasure_chest/`)

An ornate treasure chest for Larson's Game, at the character's scale (1.1 m
wide, 0.8 m to the top of its lid): dark planks under gold straps, gold
corner posts, rim and plinth on four ball feet, a stepped gold lock plate
with a ruby and a keyhole, an amethyst on each front post, ring handles on
its sides, a sapphire in a medallion on the arched lid, a row of glowing runes
along the front - and inside, a velvet lining and a heap of gold coins with a
ruby, an emerald and a sapphire on it.

![All 24 views - side, 45 degrees and top, the eight directions - shut (above) and open (below),
the smoke behind and in front as the game stacks them](items/ornate_treasure_chest/ornate_chest_views.png)

![The four states from the 45-degree south-east view: idle, the lid opening (a rattle, thrown back past
open, settling), standing open and lit, and the lid slamming shut](items/ornate_treasure_chest/ornate_chest_states.png)

`ornate_chest_sprites.py` is the whole of it - the model is built by the
script, so there is no `.blend` - in the same two steps as the character's
pixel art:

```bash
blender -b --factory-startup --python items/ornate_treasure_chest/ornate_chest_sprites.py -- \
    passes /tmp/chest_cache
python items/ornate_treasure_chest/ornate_chest_sprites.py draw /tmp/chest_cache \
    /path/to/Larsons-Game/assets/sprites/objects/ornate_chest [preview=chest_views.png] [views=middle_se]
```

(Blender's Python module works for the first step too: `pip install bpy`, then
`python ornate_chest_sprites.py passes /tmp/chest_cache`.)

1. **Passes** (Blender, about a minute on four cores): the chest is built from
   boxes, arched prisms, discs, rings and ellipsoids - 86 parts, each its
   own pass index, each with its material and whether it is inside the chest
   (lit when it opens), on the lid, a gem or a rune - and rendered, with the
   lid at every angle the animations use (30 of them), from the character's
   camera: orthographic, 2.4 m across, aimed 0.6 m above the ground, from the
   side, at 45 degrees and from above, for `s se e ne n nw w sw` (the way its
   lock faces). Each render is data, not a picture - which part each pixel
   shows, its depth and its camera-space normal - at 256 pixels, one sample,
   reduced to 128 by the majority of each 2 x 2 block.
2. **Draw** (numpy and Pillow, about three minutes): every frame drawn from
   that data as pixel art in the character's style -
   * **Cel shading** in four bands from one light at the upper left (the top
     band only on metal and gems), each material its own ramp of five colours
     (outline, shadow, mid, light, highlight).
   * **Line art** on the chest's own pixels: round its silhouette, where it
     passes in front of something well behind it, where wood meets a gold
     fitting (the wood side darkened), and a seam under each plank.
   * **Idle** (48 frames, looping): the runes pulse, a four-pointed glint runs
     over the gems in turn.
   * **Open** (20 frames): the lid rattles twice, is thrown back to 110
     degrees and settles at 104 (an ease-out with overshoot); the inside
     **lights up** as the lid clears the rim - the velvet and the coins
     switch to warm lit ramps, a glow wells up out of the opening and shafts
     of light rise from it, hidden behind whatever of the chest is in front of
     them.
   * **Opened** (48 frames, looping): standing open and lit, the shafts
     flickering, sparkles on the coins, the runes bright.
   * **Close** (16 frames): the lid falls faster and faster, bounces once,
     and the light goes.
   * **The smoke** (48 frames, looping - one turn round the chest): three
     wisps winding round it at about 0.86 m, rising and falling, each a ribbon
     of puffs that twists, billows (smaller puffs turning round it) and
     breaks up towards its tail, melted into one body of smoke (a metaball
     field), cel-shaded as a whole, thinner and more transparent at its edges,
     with sparkles carried along in it. It is drawn into two layers: the puffs
     farther than the chest's middle into `smoke_back` (the game draws it
     under the chest) and the nearer ones into `smoke_front` (over it), so it
     needs no holdout and plays on, without a jump, whatever the lid does;
     the game tints it with the chest's light.
   * **Sheets** are palette PNGs (partly transparent smoke and light kept as
     palette alpha), frames left to right then top to bottom in a full grid,
     an empty frame marked with one pixel of alpha 1/255 - the character's
     sheet contract - with a `profile.json` (2.4 m, 0.6 m, 24 fps, pixel
     art).

The game reads them as an **object**: `assets/sprites/objects/ornate_chest/`
with its layers `chest/`, `smoke_back/` and `smoke_front/` (see Larson's
Game's `assets/sprites/README.md`, "Objects"). The drawing step is
deterministic: run on the same cache it writes the same files.

## The flying strike dummy (`items/flying_dummy/`)

The game's training dummy (`items/attack_dummy/`) taken off its stake and
given a pair of burlap wings stretched over willow spars and a tail of straw
(`flying_dummy_sprites.py`, built in code like the dummy): the same
straw-stuffed burlap body and head, the target painted on its chest. It is
posed rather than rigged - the wings hinged at the shoulders - in a 16-frame
`fly` (flapping, bobbing), an 8-frame `swoop` (diving, the wings swept back,
fluttering), and its reactions struck on each side (front, back, left,
right): `hit` (12, knocked away, the wings flung up), `fall` (12, tumbling
over, the wings folding), `down` (1) and `rise` (18, righting itself and
beating back up). Its passes are rendered from the game's 24 views and drawn
in the 128-colour palette by the attack dummy's machinery, into the game's
`assets/sprites/objects/flying_dummy/` (2.4 m frames aimed 0.5 m up, 24 fps).

```bash
/opt/bpy52/bin/python items/flying_dummy/flying_dummy_sprites.py passes /tmp/flier_cache   # ~3,000 passes
python3 items/flying_dummy/flying_dummy_sprites.py draw /tmp/flier_cache \
    ../Larsons-Game/assets/sprites/objects/flying_dummy preview=items/flying_dummy/flying_dummy_views.png
```

<img src="items/flying_dummy/flying_dummy_views.png" width="60%" alt="The flying dummy from the game's views: a burlap body with a red target on its chest, flapping burlap wings, a straw tail">

## Trees, grass and rocks (`scenery/`)

The scenery of Larson's Game, drawn the way Minecraft draws its flowers and
ferns: one picture, rendered from the side, stood up twice in the world as two
cards crossing at right angles. The rocks are rendered the same way but stood
up as one card facing the camera (their profiles say `"facing": "camera"`): a
low, wide rock drawn as a cross is an X seen from above. Everything is in the
game's 128-colour palette
(`generic_feminine_model/pixel_palette.json`) and lit from the upper left like
the characters and the chest.

| Sprite | Frames | What it is |
|---|---|---|
| `oak_tree` | 48 of 128 x 128, 12 fps | a broadleaf oak about 4.4 m tall: a grooved trunk with a root flare and roots, four limbs forking into branches and twigs, a lumpy crown of leaf clumps; it sways in the wind and its leaves flutter. Drawn at twice the characters' pixel size (3.75 cm a pixel), so it stands well over them |
| `pine_tree` | 48 of 128 x 160, 12 fps | a Scots pine about 5.7 m tall: whorls of level branches shortening to the top, each with flat pads of needles - dark blue-green tiers lit on their upper sides |
| `birch_tree` | 48 of 128 x 160, 12 fps | a silver birch about 5.3 m tall: two slender white stems with dark lenticel dashes and a black foot, an airy oval crown of small yellow-green leaves |
| `autumn_tree` | 48 of 128 x 128, 12 fps | a broadleaf in autumn colour, 4.0 m tall: the oak's model from another seed, orange and gold |
| `grass_tuft_a`, `_b`, `_c` | 24 of 32 x 32, 12 fps | a short dense tuft, a tall wispy one, one with three seed heads - blowing in the breeze |
| `boulder`, `mossy_rock`, `stones` | 1 of 128 x 128 | a cracked boulder with lichen, a rock under a cushion of moss, four stones lying together |
| `standing_stone`, `sandstone_rock`, `flat_rock` | 1 of 128 x 128 | a tall blue-grey slate set upright, a flat-topped ochre sandstone block with its layers showing, a low granite slab under moss |
| `ground/grass.png` | 512 x 512 | the grass the floor is tiled with, 9.6 m a tile (the characters' pixel size), seamless |
| `ground/dirt.png`, `forest_floor.png`, `gravel.png`, `meadow.png` | 512 x 512 | the same size and scale: a trodden earth path; fallen leaves, needles, twigs and moss; packed stones; the grass thick with flowers. The game lays them over the grass on its paths, under its groves, round its rock beds and in open patches |

**The biomes'** (the game's nine biomes - plains, marsh, mountains, jungle,
savannah, ocean shore, river, waste and crystal - each sprite's profile naming
the biomes it grows in, `"biomes": [...]`; the crystals shine at night,
`"glow": "#RRGGBB"`; tall grass bends as she walks through it, `"bend": true`):

| Sprite | Frames | What it is |
|---|---|---|
| `willow_tree` | 48 of 128 x 128 | a weeping willow (marsh, river): a thick leaning trunk, eight limbs arching over under a low dome, long thin strands of narrow leaves hanging from them |
| `palm_tree` | 48 of 128 x 160 | a coconut palm (shore, jungle): a ringed trunk curving up, twelve long fronds arching out and down |
| `jungle_tree` | 48 of 128 x 192 | a jungle giant (jungle) 6.6 m tall: a straight trunk on buttress roots, an umbrella of dark leaves, lianas hanging |
| `acacia_tree` | 48 of 160 x 128 (6 m across) | a savannah acacia: a short trunk forking into three leaning stems under flat tables of small leaves |
| `dead_tree` | 48 of 128 x 160 | a dead tree (waste): a twisted grey trunk, bare crooked limbs, a few withered leaves |
| `snowy_pine` | 48 of 128 x 160 | the pine with snow on its pads (mountains) |
| `crystal_tree` | 48 of 128 x 160 | a birch of crystal (crystal): violet-white stems, a crown of blue crystal leaves, glowing at night |
| `great_oak` | 48 of 288 x 288 (10.8 m across) | an oak 10 m tall and 9.5 m across, as tall as the buildings round it |
| `tall_pine` | 48 of 272 x 368 (10.2 m across) | a pine 13 m tall |
| `tall_birch` | 48 of 192 x 304 (7.2 m across) | a silver birch 11 m tall |
| `tall_grass_a`, `_b`, `reeds`, `fern`, `wildflowers` | 24 of 64 x 64 | tall meadow grass (bends), reeds with bulrush heads (bend; marsh, river), a fern (jungle, plains), wildflowers (plains, jungle, marsh) |
| `dry_grass_tuft`, `tall_dry_grass`, `beach_grass`, `thorn_bush`, `crystal_grass` | 24 of 64 x 64 | the savannah's dry grass short and tall (bends), the shore's beach grass, the waste's black thorn bush, the crystal biome's crystal blades |
| `snow_boulder`, `river_stones`, `beach_rock`, `termite_mound` | 1 of 128 x 128 | a boulder capped with snow, rounded stones in a bed, a pale weathered shore rock, a savannah termite mound |
| `ash_spire`, `mossy_log` | 1 of 128 x 128 | a scorched spire of rock in the waste, a fallen log under moss (marsh, jungle, plains) |
| `crystal_cluster`, `crystal_spire`, `iridescent_rock` | 1 of 128 x 128 | a cluster of cyan crystals, a tall violet spire, a dark rock shot through with blue crystal - all glowing at night |
| `ground/sand.png`, `mud.png`, `snow.png`, `stone.png` | 512 x 512 | rippled sand with shells and pebbles; wet mud, puddles and footprints; snow drifts; bare cracked rock |
| `ground/jungle_floor.png`, `dry_grass.png`, `ash.png`, `crystal.png` | 512 x 512 | dark soil under leaf litter and sprouts; golden dry grass over red earth; grey ash in drifts with cinders and charred twigs; iridescent crystal ground, its grain shifting through violet, blue, mint and rose |

![The oak's wind loop](scenery/previews/oak_tree.gif)
![The three tufts in the breeze](scenery/previews/grass_tufts.gif)

![The trees: oak, pine, birch, autumn, the biomes' willow, palm, jungle giant, acacia, dead tree, snowy pine and crystal tree, and the tall great oak, pine and birch](scenery/previews/trees.png)
![The great oak's wind loop](scenery/previews/great_oak.gif)

![The pine's wind loop](scenery/previews/pine_tree.gif)
![The birch's wind loop](scenery/previews/birch_tree.gif)
![The autumn tree's wind loop](scenery/previews/autumn_tree.gif)

![The rocks](scenery/previews/rocks.png)

![The biomes' rocks: snow boulder, river stones, beach rock, termite mound, ash spire, mossy log, crystal cluster, crystal spire, iridescent rock](scenery/previews/biome_rocks.png)

![The biomes' plants: tall grass, reeds, fern, dry grass, tall dry grass, beach grass, thorn bush, crystal grass, wildflowers](scenery/previews/biome_plants.png)

![The ground tiles: grass, dirt, forest floor, gravel, meadow, sand, mud, snow, stone, jungle floor, dry grass, ash, crystal](scenery/previews/ground_textures.png)

![The ground seen from the game's camera, with a 1.7 m pole](scenery/previews/grass_ground_45.png)

Each sprite script works in the same two steps as the chest's (the models are
built by the scripts, so there are no `.blend` files), sharing
`scenery_common.py` (the palette, the side camera, the passes and the sheets):

```bash
/opt/bpy52/bin/python scenery/oak_tree_sprites.py passes /tmp/oak_cache        # Blender's Python module (pip install bpy)
/opt/bpy52/bin/python scenery/oak_tree_sprites.py draw /tmp/oak_cache \
    /path/to/Larsons-Game/assets/scenery [preview=scenery/previews]
# the same for grass_tuft_sprites.py and rock_sprites.py; tree_species.py does the pine, the birch,
# the autumn tree, the biomes' seven and the three tall trees, a folder of cache each (only=pine_tree,... for
# some of them)
python3 scenery/grass_ground.py /path/to/Larsons-Game/assets/scenery [seed=7] [preview=scenery/previews]
python3 scenery/ground_textures.py /path/to/Larsons-Game/assets/scenery [preview=scenery/previews]
```

The **tall trees** (`great_oak`, `tall_pine`, `tall_birch`) are the oak, the
pine and the birch grown 2 to 2.3 times as big (`grand()`): the whole
skeleton, its wood and its clumps scaled, the leaves a little bigger and more
of them, drawn at the same 3.75 cm a pixel as every other tree - not the small
tree blown up - so they stand as tall as the buildings and keep the art's
pixel. A frame of one takes 6-17 s in software Blender.

`tree_species.py` builds its trees on `oak_tree_sprites.py`'s: the same leaf
clumps round hidden cores, the same wind rig and the same drawing, each
species growing its own skeleton (the pine's whorls of needle pads, the
birch's two stems and hanging clumps, the willow's hanging strands - long thin
clumps with as many leaves as their length needs -, the palm's fronds, the
acacia's flat tables) and drawn with its own colours. The biomes' seven
render in about seven minutes on four CPU cores.

1. **Passes** (Blender): the model is built from numpy geometry and rendered
   from an orthographic camera looking level along +y, the frame's bottom
   edge the ground line and its middle column the plant's axis - data, not
   pictures: which part each pixel shows, its depth, a texture value, its
   shading normal and (tree, rocks) its ambient occlusion, at two or four
   times the size and reduced by the majority of each block. The tree and
   the tufts move every vertex per frame (the wind - all whole cycles over
   the loop, so it repeats without a jump) and render each frame.
2. **Draw** (numpy and Pillow): cel shading in four bands per material from
   the light and the occlusion, 1-px dark line art round the silhouette and
   where something passes in front of something well behind it, lone specks
   cleaned up, every pixel snapped to the palette; written as a palette PNG
   sheet (frames left to right, top to bottom, alpha 0 or 255 only) with a
   `profile.json` (frames, fps, the metres a frame spans, the radius the
   player cannot walk into, the ground shadow's radius). Each script's
   docstring describes its model and look in detail.

`grass_ground.py` and `ground_textures.py` need no Blender: they paint the
ground with numpy, every part of it wrapping round the edges so the tile has
no seam. The game reads
all of it from `assets/scenery/` (see Larson's Game's
`assets/scenery/README.md`).

### Foraging bushes (`scenery/forage_bushes.py`)

Seven bushes with something on them to pick, built on the tree pipeline
(`oak_tree_sprites.py`'s species, low and round: short stems, clumps of
leaves and a heart of them, the fruit out on the clumps' surface and swaying
with them): the **berry bush** (red), **bilberry** (blue), **sage** (purple
flower spikes), **sunfruit** (orange), **thornberry** (yellow, thorny),
**sea buckthorn** (orange clusters) and the **crystal bloom** (pink, glowing at
night). Each is drawn twice: as it grows, and **picked** - the same frames
with the fruit hidden - so the game can swap one for the other.

![The seven bushes, full and picked](scenery/previews/forage_bushes.png)

```bash
/opt/bpy52/bin/python scenery/forage_bushes.py passes /tmp/bush_cache [only=sage_bush]
/opt/bpy52/bin/python scenery/forage_bushes.py draw /tmp/bush_cache \
    /path/to/Larsons-Game/assets/scenery [preview=scenery/previews]
```

`<name>/profile.json` is a tuft's, 1.2 m across, with its biomes, its
`forage` (the item it gives, how many, how long it takes to grow back, its
picked sheet) and a `glow`; `<name>_picked/` names it `variantOf`. What they
give are four more turning pickups (`items/item_spin_sprites.py`:
`forage_berries`, `forage_sprig`, `forage_fruit`, `forage_bloom`), recoloured
per picking by the game.

## Little creatures (`creatures/`)

The Ambient milestone's critters - the **frog**, the **cricket** and the
**dragonfly** (fireflies are points of light in the game, with no sprite) -
modelled in code from ellipsoids, tubes and plates on a small skeleton, posed
per frame, and drawn as the character is: 24 views (8 directions x 3 camera
heights), cel-shaded pixel art in the 128-colour palette with line art.

![The frog's states from every direction](creatures/previews/frog.png)

`creatures/creature_sprites.py` is the pipeline any creature can use (the
animals below use it too): a `Creature` names its parts, materials and colour ramps,
its states and their frames, its frame (64 px over 1.2 m: the character's
1.875 cm a pixel) and its scale; `creatures/critters.py` holds the three.
They are modelled at life size and drawn at about twice it (`scale`), so they
read at the game camera's distance.

```bash
/opt/bpy52/bin/python creatures/critters.py passes /tmp/crit_cache [only=frog]
/opt/bpy52/bin/python creatures/critters.py draw /tmp/crit_cache \
    /path/to/Larsons-Game/assets/sprites/objects [preview=creatures/previews]
```

It writes each as an object sprite (as the chest and the flying dummy are):
`<name>/profile.json` and `<name>/body/<state>_<elevation>_<dir>.png` - the
frog's `idle`, `croak` and `hop`, the cricket's `idle`, `chirp` and `hop`, the
dragonfly's `fly`.

## Animals (`creatures/animals.py`)

The game's sixteen animals - **horse, cow, bear, sheep, pig, dog, fox, cat,
rabbit, squirrel, duck, goose, swan, butterfly, bee and iguana** - built the
critters' way: rigid parts (ellipsoids, tubes, plates) on a small skeleton,
posed frame by frame, and drawn by `creature_sprites.py` as cel-shaded pixel
art with line art in the 128-colour palette, from the 24 views (8 directions
x 3 camera heights), at the character's 1.875 cm a pixel.

![The horse's states from every direction](creatures/previews/horse.png)

| Kind | Animals | States |
|---|---|---|
| Four legs (`Quadruped`) | horse, cow, bear, sheep, pig, dog, fox, cat | `idle` (breathing, tail and ears going), `walk`, `run` (a gallop, or a bounding trot for the cat and the fox), `eat` (head down, grazing or sniffing) |
| Hoppers | rabbit, squirrel | `idle` (sitting up, nose and ears twitching), `hop`, `eat` |
| Birds (`Bird`) | duck, goose, swan | `idle`, `walk` (a waddle), `swim` (the game sinks it to its waterline), `fly`, `attack` (neck out, wings arched up, hissing), `eat` |
| Insects | butterfly, bee | `fly` |
| Lizard | iguana | `idle` (the head bobbing), `walk` (the body swinging) |
| Saddled (`SaddledHorse`) | horse_saddled | the horse's four, with its tack on: a red pad, the leather seat (pommel and cantle), the flaps, the girth, the stirrups on their leathers, the bridle and the reins - for the game to sit the rider on |

```bash
/opt/bpy52/bin/python creatures/animals.py passes /tmp/anim_cache [only=horse,cow] [threads=4]
/opt/bpy52/bin/python creatures/animals.py draw /tmp/anim_cache \
    /path/to/Larsons-Game/assets/sprites/objects [preview=creatures/previews]
```

Notes for changing one:

- Each `Creature` sets its frame (`res`), its `pivot`, its `scale` (the small
  ones are drawn larger than life so they read at the camera's distance: the
  rabbit 1.7x, the squirrel 1.8x, the duck and the cat 1.3x, the butterfly 5x,
  the bee 10x), its colour ramps (`[line, shadow, mid, light, glint]`) and
  its `light`. The animals are lit from the front and above (`FRONT_LIT`),
  towards the viewer; the critters keep the old light from behind.
- A pose gives each joint angles, or an absolute 4x4 matrix (the birds' folded
  wings); `blend(A, B, w)` slerps between two poses (the attack's raised wings).
  `between(a, b)` puts a part along a segment: local y is the segment, local
  z its top.
- The cache keeps a frame while the creature's `res`, `scale` and parts are
  the same, but not its meshes: after changing a mesh, delete
  `<cache>/<name>` before running `passes`.

![The saddled horse](creatures/previews/horse_saddled.png)

The saddled horse's tack is draped on its body: `SaddledHorse.surface` casts
a ray up through its barrel, chest, rump and belly and takes the highest hit,
so the pad and the flaps lie on it and the reins run from the bit, sagging,
to the pommel, moving with the head frame by frame. `mount` writes what the
rider needs:

```bash
python creatures/animals.py mount creatures/mount/horse_mount.npz /path/to/Larsons-Game/assets/sprites/objects
```

- `creatures/mount/horse_mount.npz`: the saddled horse standing, as one mesh
  (the thin straps left out), its seat and its stirrups - the holdout and the
  cloth's collider in the rider's scene ([Riding](#riding-step-23));
- `horse_saddled/ride.json` beside its sheets: the seat standing, the
  stirrups, and the seat's (y, z) in every frame of every state - the game
  stands the rider's sprite there, `SEAT_Z` (0.92 m) below the seat, so she
  rises and falls with its back.

## Enemy creatures (`creatures/enemies.py`)

The foes of Larson's Game that are not people in the character's sheets,
modelled and drawn as the animals are (rigid parts on a small skeleton,
posed frame by frame, 24 views, the game's 128 colours):

| Creature | What it is | States |
|---|---|---|
| `boar` | the wild boar: a pig's build, heavier in the shoulder, a ridge of bristles down its back, tusks | the animals' (idle, walk, run, eat, swim, lie, fall) |
| `buffalo` | a shaggy, humped buffalo with swept horns | the animals' |
| `vernees` | the Vérnees: a serpent of another world, five metres of it, that flies as a ribbon does | `fly` (the wave running down its body), `attack` (the head drawn back and thrown forward, jaws wide), `fall` (limp, rolling over) |
| `bortzal_m1` ... `m5`, `bortzal_f1` ... `f5` | the Bortzal: a mad scientist's brutes - hunched, long in the arm, big in the ear and the tusk, bolts in their necks - in five ragged outfits for each sex; outfits 2 and 4 carry a bow, the others a club | idle, walk, run, attack (the club brought down from overhead, or the bow drawn and loosed: the blow lands, the arrow leaves, at frame 4 of 7), hurt, fall |

```bash
/opt/bpy52/bin/python creatures/enemies.py passes /tmp/enemy_cache [only=boar,vernees] [threads=4]
/opt/bpy52/bin/python creatures/enemies.py draw /tmp/enemy_cache \
    /path/to/Larsons-Game/assets/sprites/objects [preview=creatures/previews]
```

Each one's `profile.json` has a `tint`: the game recolours the boar's and the
buffalo's coat, the Vérnees' skin (red, burgundy, mauve, grey-green, forest
green) and the Bortzal's (goblin yellow or ashy purple), and draws each
larger or smaller (a Bortzal from half a person's height to half as tall
again). The other peoples the game fights - Drurineans, Half Drurineans,
Khorigale, bandits and the Risen - are the characters' own sheets, dressed
and coloured by the game; a Khorigale's horns and tail are layers the game
draws onto those sheets itself (`tools/sprites/make_khorigale.py` in
Larsons-Game).

## Buildings (`buildings/`)

Twelve buildings for the game, each built in code from `buildings/kit.py`
(walls, gables, roofs - gabled, hipped, conical, pyramid -, doors, windows,
shutters, battlements, arrow slits, chimneys, a mill's sails and wheel) in
`buildings/buildings.py`: the **cottage**, the **town house** (timber
framed), the **log cabin**, the **windmill** and the **watermill**, and the
castle's pieces - the **keep**, a length of **castle wall**, the
**gatehouse**, the **round tower**, the **square tower**, the **turret** and
the **spire**. They are made 1.25 times bigger than modelled (`SCALE`), so a
door is well over the character's head, as buildings are in games.

![The cottage from every direction](buildings/previews/cottage.png)

They are rendered from the game's 24 views (8 directions x 3 camera heights)
at the scenery's pixel, 3.75 cm, but **not in colour**. Each pixel of a view
keeps which **part** it shows (walls, side walls, roof, trim, door, shutters,
windows, foundation, chimney, ...), how it is **shaded** (an outline, an inner
line, shadow, mid or light: lit from the upper left and in front), **where on
the part** it is (its texel, so a pattern lies on it square to the face) and
**how deep** it is. The game then colours every part with any of the 128
colours (six shades of the palette each) and lays any of the 20 patterns of
`buildings/textures.py` over it - brick, stone blocks, fieldstone, cobbles,
flagstones, plaster, clapboard, logs, timber, boards, floorboards, thatch,
slate, clay tiles, shingles, window panes, metal, woven reeds, checker,
smooth - and sorts it against the player pixel by pixel. The previews here
are each building as it comes.

```bash
/opt/bpy52/bin/python buildings/buildings.py passes /tmp/bld_cache [only=cottage,keep] [views=middle_s] [threads=4]
python buildings/buildings.py draw /tmp/bld_cache /path/to/Larsons-Game/assets/buildings [preview=buildings/previews]
python buildings/textures.py /path/to/Larsons-Game/assets/buildings/textures [preview=buildings/previews/textures.png]
```

`passes` renders each view's part ids, depth, normals, texture places and
light in Blender (twice the size, reduced) into the cache; `draw` works out
the line art and the shading, writes each view as RGBA (R part x 16 + shade,
G and B the texel, A the depth) beside a `profile.json` (its parts and their
colours and patterns as it comes, its views' sizes and ground points, its
footprint, its door, its turning part) and the preview. A mill's sails or
wheel are a strip of 8 frames beside each view.

To add a building: a `Building` subclass with `@register`, its parts
(`self.part(key, label, colour, pattern, glow=...)`, at most 15), its meshes
added to them, its `footprint` (`["box", cx, cy, w, d]` / `["circle", cx, cy,
r]`, what is solid) and its `door`; then `passes`, `draw`, and it is in the
game's palette.

![The patterns](buildings/previews/textures.png)

### Furniture

Twelve pieces of furniture for the buildings' insides, in the same file as
`Furniture` subclasses and drawn the same way (part, shade, texel, depth), at
**half the pixel** (1.875 cm, the character's own) and 1.1 times modelled, so
they read as furniture in a room: a **bed** (frame, blanket, sheet and
pillow), a **table**, a **chair** (its rush seat a part of its own), a
**bench**, a **stool**, a **bookshelf** (its books two parts, seeded), a
**cupboard** and a **wardrobe** (wood, doors, knobs), a **fireplace** (stone,
mantel, logs and its fire, `glow="always"`: lit day and night in the game), a
**counter**, a **barrel** (staves and hoops) and a **crate**. Their
`profile.json` says `"group": "furniture"`, which files them under the
editor's **Inside** in the game. The game builds the rooms they stand in -
walls, floors, stairs - itself, as boxes.

![The bed from every direction](buildings/previews/bed.png)
![The fireplace](buildings/previews/fireplace.png)

```bash
/opt/bpy52/bin/python buildings/buildings.py passes /tmp/bld_cache only=bed,table,chair,bench,stool,bookshelf threads=2
python buildings/buildings.py draw /tmp/bld_cache /path/to/Larsons-Game/assets/buildings only=bed,table,chair
```

A building's own `pixel`, `scale`, `jump` (how far a depth step is to be a
line) and `group` are class attributes, so a new piece of furniture is a
`Furniture` subclass with its parts, meshes and footprint.

### 3D models (`mesh`) and the furniture's shelves

```bash
python buildings/buildings.py mesh /path/to/Larsons-Game/assets/buildings [only=barrel,crate]
```

writes each kind's model as `mesh.bin` beside its `profile.json` (pure numpy,
no Blender): its faces, each corner's part and texel. The game draws a kind
with a `mesh.bin` as a 3D model, coloured and patterned part by part as the
views are. A class with `mesh_only = True` is only ever a model: `mesh` writes
its `profile.json` too (`"model": true`), and it has no views to render. The
barrel, the crate, the pot, the large pot and the **storage chest** are models
now (still opened, filled and broken in the game); so is the **water wheel**,
standing on its own on two piers, its wheel turning about its axle.

A piece of furniture's `shelf` files it in the editor: none for
**Furniture**, `"kitchen"` (**Kitchen, bath**), `"decor"`, `"plants"`,
`"farm"`, `"clutter"`. What there is:

| Shelf | Pieces |
|---|---|
| Furniture | side table, nightstand, armchair, settee, rocking chair, footstool, chest of drawers, writing desk, tall shelves, a shelf on a wall, coat rack |
| Kitchen, bath | iron stove, bread oven, sink and pump, butcher's block, pots and pans (wall), pantry shelves, plate rack (wall), bathtub, washstand, privy seat, towel rail, mirror |
| Decor | mounted deer, boar and bear heads, shield and swords, weapon rack (the game stands its weapons on the pegs), armour stand, vase of flowers |
| Plants | small potted plant, pot of flowers, cactus, fern in an urn, little tree in a tub, hanging planter, window box |
| Farm | hay bale, round bale, haystack, water trough, animal pen, fields of wheat, cabbages and pumpkins, scarecrow, chicken coop, beehive, hand cart |
| Clutter | books, plates and cups, bottles, sacks of grain, basket of apples, firewood, bucket, broom, farm tools, keg on a stand, pile of gems, bowl of berries, meat on a board |
| Town and buildings | stable, outhouse, wishing well, fountain, statue, notice board, stocks, market cross, stone flower bed, water wheel |

The row house's ground floor doors and windows are cut a little proud of its
base, so they show through it.

**The story's and the horde's props** are eight more models of the same kind
(`mesh_only`: the game draws them in 3D, a colour and a pattern to each
part): a **signpost** (a level's way out to the map), a **workbench** (the
crafting station), a **summoning station** (a brass drum with a great red
button on a stepped stone plinth ringed with glowing runes, where the
editor's foes come from), a **locked door** and an
**iron gate** (opened by a key of their name), and for the horde game a
**mystery box**, a **wall-buy** board and a boarded **barricade**:

```bash
python buildings/buildings.py mesh /path/to/Larsons-Game/assets/buildings \
    only=signpost,workbench,summon_station,locked_door,iron_gate,mystery_box,wall_buy,barricade
```

### The city (`buildings/city.py`)

![The city's 53 models, from the editor's City shelf](buildings/previews/city.png)

**Fifty-three more**, for steam-age London in the game's blend of steampunk
and the medieval, built from the same kit and registered beside the rest
(`buildings.py` makes them as always; group `"city"`, the editor's **City:
steam-age streets** shelf): brick terraces, stucco townhouses, tenements,
mansion flats with a turret, a half-timbered lodging house and a corner shop;
a bank, guildhall, post office, constabulary, fire station, theatre, museum
of curiosities, grand hotel, department store, covered market arcade, tea
room, tavern, apothecary and clockmaker's; a domed cathedral, a gothic chapel,
a great clock tower and a city gatehouse; a railway station, its iron and
glass train shed, a locomotive, its track, a steam omnibus and a steam
carriage; an ironworks foundry, printing works, tower brewery, gas holder,
pumping engine house, water tower, wharf warehouse, palm house, bandstand and
an airship's mooring tower; an **iron arch bridge** and a **bascule bridge**
with its towers, whose decks start low enough at either end to step onto
from the banks, and an embankment wall; and the street's furniture - pillar
boxes, telephone kiosks, police boxes, news stands, a cabmen's shelter,
street clocks, drinking fountains, advertising columns, bollards and iron
railings. Beside them, two **gas street lamps** (single and double), filed
with the lights. They are 3D models (`mesh_only`), each
part coloured and patterned in the game; their furniture inside comes from
the game (`level/Interiors.java`).

```bash
python buildings/buildings.py mesh /path/to/Larsons-Game/assets/buildings only=terrace_house,bank,...
python buildings/model_preview.py preview.png only=terrace_house,bank [cols=6] [size=360]
```

`model_preview.py` draws a contact sheet of the models with no Blender (each
face in its part's colour, lit from the upper left, lined where faces meet) -
near enough to the game's look to check a model's shape while building it.

## The turning items (`items/item_spin_sprites.py`)

The eight weapons the character holds - the sword, the battle axe, the
longbow, the crossbow, the crystal staff, the wand, the mace and the
dagger - as 128-pixel pixel art that
turns in place: how Larson's Game draws an item lying in the world (hovering
over its shadow in the halo of its rarity, in a beam of light when it has
just come out of a chest) and its icon in the inventory.

![Every fourth frame of each weapon's turn, from the side, at 45 degrees and
from above](items/item_spin_sprites.png)

The models are the ones in the character's hands, at their lengths in the
game: the battle axe (95 cm), the longbow (1.30 m, its loose arrow taken out
as the weapons script does), the crossbow (85 cm; its stock straightened along
its own axis, the prod up) and the crystal staff (1.50 m) from this folder,
the sword (66 cm) as `feminine_model_wardrobe.py` builds it, and the wand
(30 cm), the mace (63 cm) and the dagger (40 cm) as
`generic_feminine_model/feminine_model_one_handed.py` models them (`models=`
points at another copy of that folder, before it is merged here). Each stands
upright and turns about its long axis; from above, where an upright item would
be seen end on, it lies flat instead, a blade flat side up.

```bash
python items/item_spin_sprites.py passes /tmp/spin_cache [items=sword,battle_axe] \
    [models=/path/to/generic_feminine_model]
python items/item_spin_sprites.py draw /tmp/spin_cache \
    /path/to/Larsons-Game/assets/sprites/items [items=...] [preview=item_spin_sprites.png]
```

(`passes` needs Blender's Python module - `pip install bpy` - or `blender -b
--factory-startup --python items/item_spin_sprites.py -- passes ...`; `draw`
only numpy and Pillow.)

1. **Passes** (Blender): every frame of the turn
   from each height, orthographic, rendered at 256 pixels and reduced to 128
   by the majority of each 2 x 2 block - where on the item each pixel is (its
   rest position), its camera-space normal and its colour (the texture the
   upload's material samples, or a built weapon's flat colours), into a
   cache with the cameras; frames already in the cache are kept unless the
   item's line in `ITEMS` or its frame has changed.
2. **Draw** (seconds): each item's **parts** - handle, blade (an edge, a
   point, the staff's crystal, the mace's head), body (a bow's limbs, a
   crossbow's stock), prod, wood (the staff's and the wand's shaft), tip (the
   wand's), fittings (guard, pommel, bands, metal work) and string - picked by a rule per item from each pixel's colour and where
   it is on the item; each part keeps up to three shades of its own colour
   (k-means), each shade a material; **cel shading** in three bands and a
   glint (on metal and crystal) from the character art's light, with its
   shading of a colour (`feminine_model_pixel_art.py`); **line art** round
   the silhouette and where the item passes in front of itself, only where it
   is three pixels across, so a string or a slim limb keeps its colour; every
   colour snapped to the 128-colour palette (`pixel_palette.json`), hue
   counting double so a warm grey stays warm.

What it writes for each item, into `assets/sprites/items/<id>/spin_px128/`
beside the game's old `icon.png`:

| File | What it is |
|---|---|
| `spin_side.png`, `spin_middle.png`, `spin_top.png` | 32 frames each (8 x 4), one turn, from the side, 45 degrees and above - palette PNGs laid out like the character's pixel art: 0 transparent, 1 the empty-frame marker, then six labels per material (shadow, mid, light, glint, inner line, outer line) |
| `profile.json` | 128 x 128 frames, `frameWorldSize` (the frame's width in metres: the item turning in it with room round it for its halo), 10 fps (a turn in 3.2 s), the item's centre at the frame's centre |
| `variants.json` | its label count, as every pixel-art sheet has |
| `parts.json` | which material is which part - what the game recolours for a weapon's tier (a Sharper Axe's handle black, a Crystal Sword's blade pink-purple, a Perfect one all gold; Larson's Game's `sprite/TierLook`) |

To add an item (a piece of armour): give it a line in
`ITEMS` (its model, length and how it stands) and a rule in `PARTS` (its
parts and which pixel is which), then run both steps with `items=<id>`.

**The crafting pickups** are eight items built in the script itself
(`src="pickup"`), each one shape that the game recolours part by part into
the many goods of its kind:

| Item | What it is | Parts the game colours |
|---|---|---|
| `craft_potion` | a round-bellied flask with a glass neck and a cork - every potion | liquid, glass, cork |
| `craft_key` | an old door key, a stone set in its bow - the mysterious keys | metal, gem |
| `craft_egg` | a big speckled egg - the spawner eggs and the dragon's | shell, spots |
| `craft_orb` | a crystal ball in a brass stand of three claws | crystal, metal |
| `craft_horn` | a drinking horn, banded and capped in brass, on a leather strap | horn, metal, leather |
| `craft_rod` | a fishing rod with a wound grip, a brass reel, guide rings and its line | wood, metal, string, grip, float |
| `craft_fish` | a fish on its side - every catch | body, fins, eye |
| `craft_backpack` | a leather backpack with a buckled flap, a pocket and a bedroll - the satchel and the packs a shop sells | leather, cloth, metal, strap |

```bash
python items/item_spin_sprites.py passes /tmp/spin_cache \
    items=craft_potion,craft_key,craft_egg,craft_orb,craft_horn,craft_rod,craft_fish,craft_backpack
python items/item_spin_sprites.py draw /tmp/spin_cache /path/to/Larsons-Game/assets/sprites/items \
    items=craft_potion,craft_key,craft_egg,craft_orb,craft_horn,craft_rod,craft_fish,craft_backpack
```

## The multiplayer lobby (`multiplayer_lobby/`)

The 3D models of [Larsons-Multiplayer-Game](https://github.com/Larleeloo/Larsons-Multiplayer-Game)
(Larson's Arcade, a multiplayer lobby in a retro arcade): two characters to
play, a wardrobe for them, the arcade, the rooms and the pets of its prize
counter, and the casino behind the arcade's doorway. Every file is made by a script, run
in Blender 5.2 (or with Blender as a Python module), and lands in
`multiplayer_lobby/export/` as a `.glb` for the game - copied into the game's
`assets/models/` - and a `.blend` to open and change.

| Script | What it makes |
|---|---|
| `lobby_characters_v2.py` | `lobby_feminine.glb` / `.blend` and `lobby_masculine.glb` / `.blend`, and their clothes' textures in `export/wardrobe/`: the characters, from the v2 models, in the v2 shirts, pants and shoes, with the rest of the earlier wardrobe carried over onto them |
| `lobby_wardrobe_v2.py` | those clothes (`lobby_characters_v2.py` runs it): the v2 pieces made to be worn over one another, any with any, their textures made ready for a colour the player picks, and the socks and necklaces that go with them |
| `lobby_prizes_v2.py` | the five clothes of the arcade's prize counter, made again from the v2 pieces: the glowing mesh shirt and pants, the sheriff's shirt, the light-up sneakers and the clown shoes |
| `lobby_mesh.py` | what those three do to meshes: cut, join and smooth them, make their normals again, find what lies over what |
| `lobby_characters.py` | the earlier characters (v1), in `export/v1/`: mid-poly versions of the generic models, their animations and the wardrobe that `lobby_characters_v2.py` carries over |
| `lobby_animations.py` | the earlier characters' 16 animations, on either generic model's rig (`lobby_characters.py` runs it) |
| `lobby_textures.py` | the cloth textures in `textures/`: denim, jersey, fleece, rib, leather, canvas, rubber, knit, hair, the T-shirts' prints |
| `glb_finish.py` | the pass over every earlier character export: the lips baked into the face, the skin and brows made neutral so the game can tint them, what the game does not read left out, the images made smaller (and the .glb reader `lobby_characters_v2.py` uses, sparse morph targets too) |
| `arcade_room.py` | `arcade_room.glb` / `.blend` and `arcade_cabinet.glb` / `.blend`, and the rooms the prize counter unlocks, `arcade_theme_office.glb`, `arcade_theme_medieval.glb` and `arcade_theme_beach.glb` |
| `arcade_art.py` | the arcade's textures in `textures/` (`arcade_room.py` runs it), among them the air hockey table's surface (`arcade_hockey.png`: the air holes, the centre line and circle, each end's crease in its colour) and the claw machine's art (`arcade_claw.png`: the SKILL CRANE marquee round the clock's window, the desk with the joystick's and the button's rings, the coin panel, the pit's backdrop and the cabinet's sides, laid out in `ART.CLAW`'s regions) |
| `arcade_theme_art.py` | the prize counter's rooms' textures in `textures/` (`arcade_room.py` runs it) |
| `pinball_layout.py` | the pinball tables' measures, shared by `arcade_room.py`, `pinball_art.py` and `pinball_props.py` (plain numbers, as the game's `pinball/Playfield`, `pinball/PinballTable` and `mp/PinballProps` have them) |
| `pinball_art.py` | the pinball tables' art in `textures/` (`arcade_room.py` runs it): each table's playfield (`arcade_pinball_<n>.jpg`, 1024 x 2048, painted round the inserts the game lights) and its cabinet (`arcade_pinball_<n>_cab.jpg`: the backglass, the score panel, the side, the coin door and the apron's cards, laid out in `PINBALL_CAB`'s regions) |
| `casino_room.py` | `casino_room.glb` / `.blend`: the casino, its tables, slot machines, wheels, cage, bar and stage |
| `casino_art.py` | the casino's textures in `textures/` (`casino_room.py` runs it): the felts, the wheels, the slot machines' art, carpet, marble, damask, wood, the dome's sky, the paintings, and the deck of cards (`poker_cards.png`, 128 x 180 a card, for the felt's cards; and `poker_cards_large.png`, 256 x 360 a card, clear round the corners, for the game's poker screen, where a player's two cards and the board are drawn large). The cards are laid out as real ones are, so they read either way up: the rank and suit in the top-left corner and again upside down in the bottom-right, the pips where a real deck has them with the lower half's upside down, and the jacks, queens and kings double-headed (one half drawn, then turned round); the casino's loose cards (`casino_cards.png`) use the same faces. For roulette: the layout the game shows large to bet on (`roulette_layout.png`, cut from the table's own felt), each stool's chips (`roulette_chips.png`, eight colours) and the wheel's bowl seen from above (`roulette_bowl.png`), round the turning part's picture (`roulette_wheel.png`), for the big wheel the game shows while the ball spins. For the slot machines: the reels' symbols (`slot_symbols.png`: the 18 symbols the game's reels use, in its order - blank, seven, bar, double bar, triple bar, cherry, bell, lemon, plum, coin, diamond, star, horseshoe, clover, grapes, gold bar, crown, melon - four to a row, 320 x 216 a cell, on the reels' plain ivory, then a reel turning too fast to see, smeared so it runs round without a seam; the game's slot screen draws the same symbols), each theme's lit art (`slot_art_<k>.png`: the topper, the bezel round the three openings onto the reels with the five lines' numbered tabs down both sides in their colours, the belly glass with what pays - as the game pays it - and the cabinet's face) and the glass over the reels (`slot_glass.png`: clear in the middle, darker toward the top and the foot) |
| `casino_props.py` | `poker_props.glb` / `.blend`: what the game deals on the poker tables - the 52 cards and their back, the six chips (1 to 1K) and the dealer's button - and spins at the roulette tables - the wheel's turning part (`roulette_rotor`: the numbered wheel, its pockets between gold frets, the turret), the ball, the dolly set on the winning number and a chip in each stool's colour (`wheel_chip_0` to `_7`) - and turns in the slot machines: a reel's tile for each symbol (`slot_symbol_0` to `_17`, and `slot_blur` for a reel turning fast), one stop of the drum 0.2 m round the reel's axis (30 degrees of it, facing +z, from `slot_symbols.png`), which the game lays round each reel where the host's spin has it - and what is played with on the arcade's air hockey table: the puck (`hockey_puck`), a mallet (`hockey_mallet`, white, for the game to tint each end's colour; its knob's top 0.093 m up, where the game puts a player's palm) and one segment of the score board's digits (`hockey_segment`, which the game lights seven to a digit) - and the claw machine's moving parts and prizes, from `claw_props.py` - and the pinball tables' moving parts and lights, from `pinball_props.py` - each an object of its own |
| `pinball_props.py` | what moves and lights up on the pinball tables, for `casino_props.py` to put in `poker_props.glb`: the ball (`pinball_ball`), a flipper (`pinball_flipper`, its rubber's tint `rubber`), the plunger with its spring and knob (`pinball_plunger`, the knob's tint `knob`), a pop bumper's cap (`pinball_bumper_cap`, tint `cap`, flashed as it is hit), a drop target and a standup (`pinball_target`, `pinball_standup`, tint `target`), and an insert and an arrow (`pinball_insert`, `pinball_arrow`, tint `insert`, which the game lights in the table's colour) |
| `claw_props.py` | the claw machine's moving parts and its plush, for `casino_props.py` to put in `poker_props.glb`: the gantry's bridge, the carriage, the cable, the claw's hub and one of its three fingers (`crane_bridge`, `crane_carriage`, `crane_cable`, `crane_hub`, `crane_prong`), the claw's shadow, the joystick and the drop button (`crane_shadow`, `crane_stick`, `crane_button`, its tint `button` for the game to light), and eleven plush (`plush_<kind>`: a teddy bear with a bow tie, a puppy, a kitten, a bunny, a duck, a snail, a narwhal, a stegosaurus, a tiger, a space alien with glowing antennae, and the crowned golden bear), each sitting up facing +z round the ball the game rolls it as |
| `lobby_pets.py` | the pets, in `export/pets/`: `pet_<kind>_<n>.glb` / `.blend`, one a breed, colour or pattern (55 in all) - the shapes, coats, rig and clips every pet is made with |
| `pets_species.py` | each pet's breeds and colours (in the game's order: the n-th is `pet_<kind>_<n>`) and what makes each one itself |
| `pets_quadruped.py` | the four-legged body plan: the puppies, the kittens, the tiger and the stegosaurs |
| `pets_reptile.py`, `pets_snail.py`, `pets_narwhal.py`, `pets_alien.py` | the lizard, the snail, the narwhal and the space alien, each its own shape, rig and gaits |
| `pets_alien_coats.py` | the space alien's 20 patterns, painted onto one shape |

```bash
python multiplayer_lobby/lobby_characters_v2.py [feminine|masculine|both] [out_dir] [--no-blend]   # about half a minute a body
python multiplayer_lobby/lobby_characters.py [feminine|masculine|both] [out_dir] [--fast]   # the earlier ones, into export/v1/: 8-10 minutes a body
python multiplayer_lobby/arcade_room.py [out_dir] [--new-art]                               # a few seconds
python multiplayer_lobby/casino_room.py [out_dir]                                           # about a minute
python multiplayer_lobby/casino_props.py [out_dir]                                          # a few seconds
python multiplayer_lobby/lobby_pets.py <puppy|kitten|lizard|snail|tiger|narwhal|stegosaurus|alien ...|all> [only=0,3] [out=dir] [quick]
cp multiplayer_lobby/export/*.glb /path/to/Larsons-Multiplayer-Game/assets/models/
cp -r multiplayer_lobby/export/wardrobe /path/to/Larsons-Multiplayer-Game/assets/models/     # the clothes' textures
cp multiplayer_lobby/export/pets/*.glb /path/to/Larsons-Multiplayer-Game/assets/models/pets/
```

### The characters

Since December 2026 the characters are Larson's v2 models,
`feminine_model_v2/feminine_model_v2.glb` and
`masculine_model_v2/masculine_model_v2.glb`, which `lobby_characters_v2.py`
takes as they are:

* **the body** and its textures (the skin made neutral so the game can tint
  it, its shading kept; the natural colour kept in the file's extras), cut
  into regions by what the clothes cover so the game leaves out what is
  hidden, and the head (`body_head`) whole, with **the face's shapes**: the
  v2 morph targets, five each for the eyes (`EyeShape_01..05_*`), the nose
  (`Nose_*`), the mouth (`Mouth_*`), the jaw (`Jaw_*`, the game's chin) and
  the ears (`Ear_*`). The brows carry their own five (`Brow_*`), and the eyes,
  lashes, brows and facial hair the eye, mouth and jaw shapes too, so they
  follow the face. The game picks a shape by its name's prefix
  (`EyeShape_03_`), so the names after the number are the body's own;
* **the face's parts**: the eyes, one part per eye colour (`eyes_<colour>`:
  19 iris textures painted the way the v2 scripts paint theirs, the amber
  slit with a slit pupil), the brows, lashes, teeth and tongue;
* **the facial hair**: `facialhair_stubble`, `facialhair_shortbeard`,
  `facialhair_longbeard`, `facialhair_mustache` and `facialhair_goatee`, the
  v2 `FacialHair_01..05` objects;
* **each body's own hair and underwear**: `hair_longpart` (feminine) and
  `hair_shortpart` (masculine), each with its wisps; `underwear_fittedbriefs`
  and `undertop_bralette` (feminine), `underwear_boxerbriefs` (masculine);
* **the rig and its 25 animations**, the v2 files' own (their `Pose_*`
  actions left out);
* **the v2 clothes**: the five shirts (`shirt_crewtee`, `_buttondown`,
  `_hoodie`, `_flannel`, `_henley`), the five pairs of pants
  (`pants_classicjeans`, `_chinos`, `_cargo`, `_athleticjoggers`,
  `_corduroy`) and the five pairs of shoes (`shoes_athletic`, `_loafers`,
  `_laceup`, `_canvas`, `_sandals`), and the prize counter's five, made from
  them - see [their clothes](#their-clothes) below;
* **the rest of the earlier wardrobe, carried over** from
  `export/v1/lobby_<body>.glb`: the other hairstyles, the hats, glasses,
  earrings, watches, undershirts and underwear, moved onto the v2 rig - each
  bone's space mapped to the v2 bone's (the head by its extent), each
  garment's points kept to the skin they lay on (as far off it, turned as it
  turns, smoothed so the earlier body's shape does not come along, pushed out
  where the v2 body is fuller, any folds eased out), hats, glasses, earrings
  and watches moved whole, each side on its own - and given the v2 rig's
  joints. It is not made again for v2 yet, so some of it fits loosely.

About 205,000 triangles a file with the whole wardrobe in it, built in about
half a minute a body. (The two `.blend` files are still the ones from before
the v2 clothes, since [new ones cannot be stored yet](#large-files-git-lfs).
Without `--no-blend`, the script writes new ones beside the `.glb` files.)

#### Their clothes

The v2 clothes were each made to be seen on the bare body. In the arcade any of
them is worn with any other, over an undershirt, underwear and socks, in every
animation, so `lobby_wardrobe_v2.py` makes them ready for that and leaves their
shapes alone otherwise:

* **pockets** that were sunk in the cloth are laid on it, and a shirt's
  shoulders are kept under its collar;
* **hems**: a shirt's is let out over the waist of every pair of pants and
  moves with it, the pants' over boots, high-tops and socks;
* **what a piece hides** of the skin and of what is worn under it is cut into
  cells (`body~3`, `pants_cargo~1` ...), which the game leaves out while that
  piece is worn, so nothing comes through the cloth;
* **with them**: socks made again on the v2 feet to fit in the shoes, necklaces
  hung over each shirt or under its collar (`necklace_chain@shirt_hoodie` ...),
  and long hair let out over the shirts' backs and into the hoodie's hood.

**Their textures** are Larson's (`export/wardrobe/<item>_color.jpg`,
`_normal.jpg` and `_rough.jpg`, 1024 pixels), one set for both bodies: both
`.glb` files name them, and the game keeps one copy of each. A player can have a
piece in the colours it was made in or in a colour they pick, and a picked
colour dyes the main fabric and nothing else: the denim, not its orange
stitching. For that, the red of the roughness texture (which glTF leaves free)
says how much of the fabric's dye each point has, and the material's extras say
whose colour it takes (`tint`), what colour the fabric was made in
(`tint_natural`) and what a full red comes to (`tint_amount`). The game adds
`red * tint_amount * (picked - natural)`, in linear light, to the texture's
colour. In its own colour a piece is Larson's texture as it is.

**The prize counter's five** (`lobby_prizes_v2.py`) are made from the same
pieces: the mesh shirt from the crew tee and the button-down's sleeves, and the
mesh pants from the joggers, both as open nets with ribbed edges that glow; the
sheriff's shirt from the button-down with the flannel's pockets, a western yoke,
piping and pearl snaps; the light-up sneakers from the running shoes, the foam
of their soles the lights; and the clown shoes from the high-tops, their toes
blown up into two big shiny balls.

### The earlier characters (v1)

`lobby_characters.py` makes them into `export/v1/`, where
`lobby_characters_v2.py` reads their wardrobe: mid-poly versions of the
generic feminine and masculine models, on the same Mixamo rig with the same
proportions and UVs, so the generic models' animations carry straight over:

* **the body**: the generic model's skin with its nose, mouth and caps welded
  in, brought down to about half its triangles, then cut into regions
  (`body_head`, `body_chest`, `body_belly`, `body_hips`, `body_groin`, the arms,
  the legs, `body_feet` ...) so the game leaves out what clothes cover; the
  face's own parts (eyes, brows, teeth, tongue, ears) lighter;
* **the 16 animations**: idle, walk, run, sprint, crouch idle and walk, jump,
  fall, talk, and the emotes wave, laugh, cheer, surprise, cry, anger and
  dance. The idle, fall, talk and four of the emotes are the generic models'
  own actions; the gaits are made again with the generic models' own
  machinery (foot model, leg IK, springs) with the hands empty - the sprite
  states hold a weapon - and the wave, the cheer and the dance are new;
* **sitting** (`sit`, looping), for the casino's poker tables: on a seat 0.52 m
  high, the pelvis on its cushion, the feet flat on the floor under the knees,
  leaning in a little with both hands resting on the table's rail, 0.83 m high
  and 0.45 m ahead of the seat (the game puts a seated player on the chair's
  `SEAT_` marker); the hips are set back by the rig's own offset (the bodies
  stand about 0.23 m ahead of their origin), so the seat is under the pelvis;
* **the wardrobe**, 43 items in 12 slots, each a mesh named `<slot>_<style>`
  skinned to the rig: 9 hairstyles (the generic models' hair, rebuilt light),
  4 hats, 4 glasses, earrings, necklaces, a watch and a bangle, 6 tops, 2
  undershirts, 4 bottoms, briefs and boxers, 3 socks and 3 shoes. Clothes are
  made from the body's own surface, cut square to the bones (a sleeve ends in
  a straight hem) and lifted off the skin; shoes are each foot's last,
  remeshed, each shoe weighted only by its own foot. Each item's object says
  which body regions it `covers`, and each material which of the player's
  colours it takes (its `tint`).

About 120,000 triangles a file with the whole wardrobe in it; a player wears
a small part of it and the game draws only that.

### The arcade and its cabinet

**The room** is 30 x 20 metres and 4.2 high: 29 cabinets in rows, three
pinball tables, an air hockey table, a claw machine, a prize counter with its shelves of
plush, a token machine, a snack machine, a lit dance floor with its speakers and
a jukebox behind it (red lacquer and chrome, its arched crown lit, neon tubes up
its sides, a record behind its window; `USE_jukebox`, kind `jukebox`), a
mirror under a STYLE sign by the entrance, neon signs, posters, a patterned
carpet, the ceiling's panels and 25 lamps (as glTF point lights, with a
`range`). For the game it marks, with empties: `COL_*`, a solid box (the
empty's cube as scaled); `SPAWN_*`, where a player appears (`yaw` in
degrees); `CABINET_*`, where a cabinet stands; `USE_*`, something to walk up
to and use, with its `kind`, `label`, `radius` and `facing`; `SEAT_*`, where
a player stands to use it.

**The air hockey table** is played in Larson's Arcade (0.12.0), so it is
made to the game's numbers (`HOCKEY_*` in `arcade_room.py`, which the game's
`hockey/Rink` and `mp/HockeyProps` must agree with): a playing surface 2.08
by 1.12 metres inside the rails, 0.80 m up, painted with its air holes,
centre line and creases (`arcade_hockey.png`); cyan neon side rails, and at
each end a rail in that end's colour (red at -x, end 0; blue at +x, end 1)
split round its goal - a slot 0.30 m wide - with a dark chute under it for
the puck to drop into; a pedestal under each end; and, hung from the
ceiling over it, the score board: a black box with two dark glass windows
for the digits on each of its four faces and AIR HOCKEY along two of them,
where the game lights each score's segments in its end's colour. Its lamp is
one of the shell's, so a prize-counter room takes its place with the rest.
The game reads `USE_air_hockey` (kind `hockey`), in the middle of the
surface at its height, and `SEAT_air_hockey_0` and `_1`, where each end's
player stands, 1.42 m out from the middle, facing down the table. The puck
and the mallets are the game's own, from `poker_props.glb`.

**The claw machine** (SKILL CRANE) is played in Larson's Arcade (0.14.0), so
it too is made to the game's numbers (`CLAW_*` in `arcade_room.py`, which the
game's `crane/Crane` and `mp/CraneProps` must agree with): a candy-pink
cabinet by the doors, against the front wall, its pit 1.10 by 0.90 metres
with its floor 0.92 m up, behind clear glass on three sides (a dark glass of
its own, so the pit's lamp does not frost it) and a lit backdrop at the back;
the prize chute in the pit's front left corner, 0.25 m square, fenced 0.15 m
high and going down to the PRIZE door in the cabinet's front; the gantry's
rails along the pit's sides under its light panel; the desk out front, with
the joystick's boot and the drop button's bezel on it; the lit marquee over
the glass, with a dark window where the game lights the seconds left; and
the coin panel. The game reads `USE_claw` (kind `crane`) in the middle of the
pit's floor, at its height, and `SEAT_claw_0`, where its player stands, 0.95
m out from it, facing in. The claw, its gantry, the joystick, the button and
the plush are the game's own, from `poker_props.glb` (`claw_props.py`).

**The pinball tables** are played in Larson's Arcade (0.15.0): three of them
along the right wall, side by side and facing it, each with a look of its own -
Neon Nights (pink and violet: a synthwave sun over a neon grid), Star Voyager
(cyan and blue: a nebula, a ringed planet, a rocket) and Hot Rod (yellow and
orange: flames, a checkered flag). They are made to the game's numbers
(`pinball_layout.py`, which the game's `pinball/Playfield`, `pinball/PinballTable`
and `mp/PinballProps` must agree with): a playfield 0.51 m wide and 1.07 m long,
rising 6.5 degrees away from its player, 0.88 m up between the flippers; the walls
round it and the arch over its top, the shooter lane's wall and its gate, the
top lanes' guides, three pop bumpers' bases and bodies, the drop targets' bank
on the left and the standups' on the right, the saucer, the slingshots under
their coloured plastics, the in- and outlanes' guides and the apron over the
drain, all where the ball bounces off them in the game. Round it the cabinet:
its sides painted with the table's name, chrome rails, the lockdown bar, the
coin door, the plunger's plate and the flipper buttons in the sides, four
legs; under clear glass; and at its back the backbox, the lit backglass over
the score panel (dark windows where the game lights the score's digits) with
a neon line round it. Its art is `pinball_art.py`'s (`arcade_pinball_<n>.jpg`
and `_cab.jpg`). The game reads `USE_pinball_<n>` (kind `pinball`, the table's
name), on the playfield between the flippers' feet at its height, with the
playfield's measures (`slope`, `length`, `left`, `outer`, `flipper_u`,
`flipper_w`, `saucer_u`, `saucer_w`: the game's tests hold them to its own),
and `SEAT_pinball_<n>_0`, where its player stands, 0.42 m in front of the mark,
facing up the table. The three cabinets are one `COL_pinball` box. The ball,
the flippers, the plunger, the bumpers' caps, the targets and the lit inserts
are the game's own, from `poker_props.glb` (`pinball_props.py`).

By the prize counter stands **the casino's doorway**: a free-standing door frame
of mahogany between marble pilasters, gilt, with CASINO in lights on a marquee
over it (on both faces). Its posts and head are `COL_*` boxes and its opening
(1.7 m wide, 2.7 high) is empty; the empty `PORTAL_casino`, at the middle of its
sill, tells the game it is a doorway: `to` (`casino`), `yaw` (the way its front
faces, degrees: 0, +z, into the room), `width` and `height`. The game draws the
casino in the opening, from in front only, and walking through it from in front
comes out of the casino's entrance. It has no lamp of its own (the game lights
32 at once, and the castle room needs the rest).

**The cabinet** is one model, drawn wherever the room marks one: 1,376
triangles in 8 parts. Its look is two textures:

* `textures/arcade_cabinet_art.png` (2048 x 2048): the side, the marquee, the
  bezel round the screen, the control panel and the kick panel;
* `textures/arcade_cabinet_screen.png` (1024 x 768): the screen.

`textures/cabinet_template.png` is the art laid flat with each part outlined
and named on a 10 cm grid: paint over it (or over the art) and save it as
`arcade_cabinet_art.png`, then run `arcade_room.py` again. Art that is there
is kept; `--new-art` makes the placeholder art again (a synthwave side, a lit
marquee, an attract screen saying COMING SOON).

### The casino

`casino_room.py` makes **the casino**: a hall 34 x 27.8 metres and 6 high, in
its own coordinates (metres, y up, its entrance in the middle of the front wall,
toward +z), about 90,000 triangles. Red damask walls over mahogany wainscot,
marble columns, paintings in gilt frames and sconces; a coffered ceiling with a
painted sky in its dome and crystal chandeliers; a red carpet from the entrance
between velvet ropes to the marble plaza under the dome. To either side, the
slot machines, four banks of eight (five themes of art, lit toppers, stools;
each with three openings in its bezel onto a dark well, where the game turns its
reels, and the glass over them);
on the left two craps tables and the lounge bar along the wall (its back bar of
bottles under a gilt mirror); on the right two roulette tables (their wheels at
the players' left, the layout reading the right way round from the five stools) and
a grand piano with its lid up on a little stage with velvet drapes; in the back
corners the poker room's three Texas hold'em tables and four blackjack tables
(seven stools round each one's curve, one at each betting circle);
on the back wall the cashier's cage between the two big wheels (the Big Six).
The tables have their felts (`felt_poker.jpg`, `felt_blackjack.jpg`,
`felt_craps.jpg`, `felt_roulette.jpg`, `felt_wheel.jpg`), chips, cards and dice
laid out - except the poker tables, which keep only the dealer's tray of chips,
the blackjack tables, which keep only the dealer's chips, the shoe and the
discard holder, and the roulette tables, which keep none: the game deals their
cards, stacks their bets, turns the roulette wheels and rolls their balls itself, with
`casino_props.py`'s `poker_props.glb`
(its cards and the board's places printed on `felt_poker.jpg` match; the
roulette bowl's track and pockets are the heights the game rests the ball on),
and so are the slot machines' reels. The other games come later, in the game.

It marks what the game needs as the arcade does (`COL_*`, `USE_*`, lamps: 27,
under the game's 32), and:

* every `USE_*` is of kind `casino`: `poker_<n>`, `blackjack_<n>`, `craps_<n>`,
  `roulette_<n>`, `slots_<nn>`, `big_six_<n>`, `cashier`, `bar_<n>`, each
  labelled ("Texas hold'em table 2");
* `SEAT_poker_<n>_<k>`, each poker armchair (k 0 to 8, in order round the
  table from the dealer's place): on the floor at the chair's middle, with its `usable`
  (`poker_<n>`), `index` and `yaw` (the way a player sitting there faces);
  `SEAT_roulette_<n>_<k>` the same for each roulette stool (k 0 to 4, along
  the players' side), `SEAT_blackjack_<n>_<k>` for each blackjack stool (k 0
  to 6 round the curve from the dealer's left, "first base", the first dealt
  to), and `SEAT_slots_<nn>_0` for each slot machine's stool
  (0.77 m in front of the machine, facing it; its `USE_slots_<nn>` 0.95 m out);
* `PORTAL_arcade`, the middle of the entrance's sill: its `yaw` (180: its front
  faces into the hall), `width` and `height` (the arcade's doorway's), and `to`
  (`arcade`) - the other side of the arcade's `PORTAL_casino`;
* `ENV`, the light round it, as a prize-counter room's `THEME`: `sky`, `ground`,
  `fog`, `fog_density`, `clear`;
* no `SPAWN_*`: everyone arrives in the arcade.

Its lettering (CASHIER, LOUNGE BAR, THE BIG SIX, the felts' words) is set in
Liberation Serif, in `fonts/` with its licence (the SIL Open Font License,
`fonts/OFL.txt`).

### The pets

The prize counter's pets, which follow their owners round the lobby: puppies
and kittens in ten breeds each, a lizard in three colours, a snail in five, a
full-sized tiger, a tiny narwhal in three colours that swims through the air,
a tiny stegosaurus in three, and a space alien in twenty patterns (some glowing
in the dark). Each is mid-poly (about 10,000 triangles, 12,000 for the tiger
and the alien), with one skeleton and its clips: idle, walk, run, sprint, sit,
lie and jump, and for the puppies and kittens happy (being petted) and eat (a
treat).

Every pet is made in code the same way:

* **the shape**: solids put on its bones (ellipsoids, round cones, rounded
  boxes) blended smoothly into one surface - their distances sampled on a grid,
  the surface found by marching cubes, decimated to mid-poly and unwrapped;
* **the coat** (or shell, scales or pattern): painted texel by texel from where
  each texel is on the body and patterns of noise, spots and stripes, darkened
  in the creases by ambient occlusion from the same distance field;
* **the eyes**: glossy spheres of their own (almonds for the alien), painted
  with an iris, a pupil and a catchlight, which blink;
* **the rig and the clips**: bones where the solids were put, each vertex with
  the bones of the solids nearest it; the clips authored pose by pose at 30
  frames a second, the legs by inverse kinematics on the footfalls of each
  gait and the spine, head, ears and tail by curves on the cycle.

The armature's extras say what the game needs: `pet`, `variant` and `breed`,
the metres a second each gait covers (`walk_speed`, `run_speed`,
`sprint_speed`), its height (`size`) and, for the narwhal, how high it floats
(`hover`). A puppy takes about a minute to build, a snail about 12 seconds, all
twenty aliens about three minutes (the shape, rig and clips once, then each
pattern painted on). It needs numpy, scipy and scikit-image in Blender's Python.

<!-- Push test from Antigravity on 2026-12-10: confirms this repo is writable from a project chat. Safe to remove. -->
