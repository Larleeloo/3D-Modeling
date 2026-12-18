# Masculine Model v2 (`masculine_model_v2`)

A detailed **stylized (non-Pixar) game-ready masculine 3D character model** built 100% from scratch in Blender 4.0+ via reproducible procedural Python scripts. Built strictly under a **< 25,000 triangle active-outfit budget** (verified at **18,048 triangles** for core + 5 facial hair meshes, **19,306 triangles** worst-case active outfit with max facial hair + max detailed shirt, and **32,136 triangles** across all 21 exported meshes including all 5 toggleable shirts) matching the ~1.80 m athletic proportions of the repository's existing masculine character (`lobby_masculine.glb`) and designed in exact stylistic and technical parity with `feminine_model_v2`, featuring **scalp-blended textured short side-part hair with feathered hairline wisps**, **realistically proportioned irises with luminous sclera**, **symmetric athletic upper- and lower-body musculature**, **40 in-game toggleable seamless facial feature variations** (5 alternatives each for Eye Shapes/Positions, Eye Colors, Mouth Shapes, Eyebrows, Noses, Jawlines/Chins, Ears, and **Facial Hair** — clean-shaven by default and 100% expression-animation compatible!), **5 detailed toggleable 3D shirts** (`Wardrobe_Shirts`, zero-clipping across all 28 animation states), toggleable zero-clipping fitted athletic boxer-briefs (`Base_Boxers`), baked ~143k-tri high-poly normal/AO PBR maps, and a 95-bone Mixamo + expressive facial rig.

---

## Key Specifications

| Specification | Value |
|---|---|
| **Height (T-Pose)** | **1.7951 m** (matching existing repo model `lobby_masculine.glb` at `1.7871 m` / ~1.80 m spec) |
| **T-Pose Wingspan** | **1.5998 m** (`x: -0.7999 -> +0.7999 m`, matching `lobby_masculine.glb` at `1.6067 m`) |
| **Triangle Counts** | **18,048 tris** core + 5 facial hair (`< 25,000` PASS); **19,306 tris** max active outfit (Base + Hair + Boxers + Long Beard + Flannel, `< 25,000` PASS); **32,136 tris** across all 21 exported meshes (incl. **14,088 tris** across all 5 toggleable shirts) |
| **Primary Topology** | 100% pure quads on `Body` (**8,938 tris**, 4,481 verts, 0 tri faces, 0 ngons, 0 non-manifold edges, 0 boundary edges — watertight seamless athletic body, 32-col head, 5-finger hands, 5-toe feet, rounded 3D ears, deeply set eye sockets, and interior mouth pocket) and on all 5 `Cloth_Shirt_*` meshes (`tri_faces=0, ngons=0, non_manifold=0`) |
| **Art Style** | Handsome stylized game art matching `feminine_model_v2` (natural bare skin, clean-shaven by default, zero makeup, with 5 toggleable facial hair variants) |
| **Default Hairstyle** | Textured short side-part (`Hair` + feathered RGBA `Hair_Wisps`) — 100% BVH-snapped 64-column barber-tapered silhouette with left side-part, 5 crown-rooted diagonal swept fringe strands, neat short sideburns, clean over-ear arch (all 5 Ear variants visible), and tapered rounded nape |
| **Facial Customization** | **40 toggleable in-game facial alternatives** (8 categories × 5 natural options = **1,679,616** combinations): 25 `Body` Morph Targets, 5 synchronized `EyeShape` Morph Targets on `Eye_L`/`Eye_R`/`Eyelashes`, 10 `Eyebrows` Morph Targets, 6 native glTF 2.0 `KHR_materials_variants` Eye Colors, and **5 toggleable `FacialHair_*` meshes** (each carrying 10 synchronized `Jaw_*` + `Mouth_*` Morph Targets & mouth-slit-isolated skinning) |
| **Detailed Shirts (`Wardrobe_Shirts`)** | **5 anatomically tailored pure-quad 3D shirts** (shared 5-style catalog with `feminine_model_v2`; hidden by default in `.blend`, exported in `.glb`): `Cloth_Shirt_01_CrewTee` (**2,000 tris**), `Cloth_Shirt_02_ButtonDown` (**3,418 tris**), `Cloth_Shirt_03_Hoodie` (**3,268 tris**), `Cloth_Shirt_04_Flannel` (**3,422 tris**), `Cloth_Shirt_05_Henley` (**1,980 tris**) — each with 1 draw call, 1K procedural fabric PBR (`Albedo`/`Normal`/`Roughness`), sculpted collars/plackets/buttons/pockets/hood/drawstrings/cuffs, and **0 visible skin pokes across all 28 animations** |
| **Pose & Rig** | Upright **T-Pose**, **95 bones** total: **Mixamo-compatible skeleton** (`mixamorig:*` core, limbs, and full 5-finger hands), full repo-compatible **expressive facial rig** (`jaw`, `tongue`, `eye.L/.R`, `lid_up/lo.L/.R`, `brow_in/mid/out.L/.R`, `lip_up/lo/corner.*`, `cheek.*`, `nostril.*`), plus secondary chest & hair-fringe chains (`jig_breast.*`, `hair_*`) |
| **GPU Skinning** | Strict **≤ 4 bone influences per vertex**, normalized to `1.0`, zero inner-thigh / inter-finger / lid-to-brow cross-bleed, crisp upper/lower lip slit split (including on all 5 facial hair variants), and rigid-group single-point shell skinning on all 3D shirt buttons, grommets & aglets |
| **PBR Textures** | 2048×2048 Bare Skin (Albedo, Baked ~143k-tri High-Poly Tangent Normal, Roughness, Baked AO) with 2.15× head/face UV texel priority; 6× 1024×1024 Natural Eye Color Iris textures; 1024×1024 Hair PBR & Fine Matte Athletic Knit PBR; 1024×1024 Feathered RGBA `FacialHair_Stubble_PBR`; 1024×512 Feathered RGBA `Hair_Wisps` & 512×512 Feathered RGBA Eyebrow/Eyelash maps; **15× 1024×1024 procedural shirt PBR maps** (5 styles × Albedo/Normal/Roughness; **36 textures embedded in `.glb`**) |
| **Wardrobe Layer** | Toggleable `Wardrobe_Base` (`Base_Boxers`) and `Wardrobe_Shirts` (5 detailed shirts), Body-ring-aligned, inward-normal barycentric skin-weight-locked & multi-pose conformed for **0 visible skin clipping across all 28 body animations** (110 frames × 10 angles verified via `verify_glb.py`) |
| **Multiplayer Lobby Animations** | **All 25 game-ready clips at 30 fps** (9 core locomotion/crouch/air/casino-sit, 8 standard emotes & lip-synced talk, **6 unlockable prize-counter & voice-line emotes**, 2 pet interactions) with sole-rocking leg IK, 55/45 twist-distributed arm IK/FK, 5-finger articulated hand poses, expressive face/visemes & damped hair/chest springs |
| **Included Pose Actions** | `Pose_Neutral`, `Pose_Smile`, `Pose_Surprise`, `Pose_Angry`, `Pose_Blink`, `Pose_Idle_Natural`, `Pose_Walk_Stride` |

---

## 25 Multiplayer Lobby Animations Reference (30 FPS, `t0 = 0.0 s`)

Exported as individual named glTF 2.0 `animations` (exact names matching `Larsons-Multiplayer-Game`'s `Emote.java`, `Unlockables.java`, and `Avatar.java`) alongside the 7 `Pose_*` test actions. Authored natively in `lib/lobby_animations.py` with athletic masculine weight/stance styling, ground-locked sole-rocking leg IK, 55/45 twist-distributed arm IK/FK, 10 articulated 5-finger hand presets, expressive facial animations/visemes/blinks/gaze darts, and damped secondary fringe/chest springs. All 4 gait loops (`walk`, `run`, `sprint`, `crouch_walk`) are phase-locked (`phi=0` right strike, `phi=0.5` left strike) for artifact-free speed blending.

| Category | Clip Name | Frames (30 fps) | Playback | Highlights |
|---|---|---:|---|---|
| **Core Locomotion** | `idle` | 90 (3.00 s) | Loop | Grounded athletic contrapposto breathing, subtle weight shift, blinks & gaze darts |
| **Core Locomotion** | `walk` | 28 (0.93 s) | Loop | 1.7 m/s heel-to-toe roll, athletic stride & natural arm counter-swing |
| **Core Locomotion** | `run` | 20 (0.67 s) | Loop | 4.2 m/s athletic run with forward lean, knee drive & flight phase |
| **Core Locomotion** | `sprint` | 16 (0.53 s) | Loop | 7.0 m/s explosive full-drive sprint with deep lean & rear toe push-off |
| **Crouch & Air** | `crouch_idle` | 48 (1.60 s) | Loop | Grounded tactical crouch with subtle breathing & alert head scan |
| **Crouch & Air** | `crouch_walk` | 32 (1.07 s) | Loop | 0.9 m/s low-COG creeping stride with knees tracking cleanly over toes |
| **Crouch & Air** | `jump` | 27 (0.90 s) | One-shot | Anticipation dip, explosive takeoff stretch, athletic mid-air tuck & soft absorb landing |
| **Crouch & Air** | `fall` | 20 (0.67 s) | Loop | Counter-balancing flailing arms & cycling legs in freefall |
| **Casino Seating** | `sit` | 120 (4.00 s) | Loop | Seated on 0.52 m poker chair, forearms poised at 0.83 m rail, subtle table glances |
| **Conversation** | `talk` | 120 (4.00 s) | Loop | Expressive speech visemes (`AA/EE/IH/OH/OO/MBP/FV/L`), natural hand gestures & head nods |
| **Standard Emotes** | `emote_wave` | 66 (2.20 s) | One-shot | Warm friendly right-hand shoulder-height wave with smile |
| **Standard Emotes** | `emote_laugh` | 48 (1.60 s) | One-shot | Head thrown back into doubled-over belly laugh with chuckling shoulders |
| **Standard Emotes** | `emote_cheer` | 60 (2.00 s) | One-shot | Celebratory leap with V-victory arms & energetic fist pumps |
| **Standard Emotes** | `emote_surprise` | 36 (1.20 s) | One-shot | Startled flinch back, raised open hands clearing wide-eyed gasping face |
| **Standard Emotes** | `emote_cry` | 60 (2.00 s) | One-shot | Hunched sobbing posture with cupped hands over eyes & gentle eye-wipe |
| **Standard Emotes** | `emote_angry` | 48 (1.60 s) | One-shot | Heavy foot stomp, aggressive clenched stance & raised fist shake |
| **Standard Emotes** | `emote_dance` | 120 (4.00 s) | Loop | 120 BPM bouncy rhythm groove with hip sway, step-touch & expressive arms |
| **Unlockable (Prize)** | `emote_fingergun` | 66 (2.20 s) | One-shot | Cheeky articulated finger-gun point + wink, then blowing smoke off fingertip |
| **Unlockable (Prize)** | `emote_ballet` | 120 (4.00 s) | One-shot | 4th plié -> relevé en pointe double pirouette (IK 1st->5th halo, passé) -> reverence bow |
| **Unlockable (Prize)** | `emote_dap` | 72 (2.40 s) | One-shot | Friendly dap wind-up, slap-and-clasp pull, fist bump & explosion pull-back |
| **Unlockable (Voice)** | `emote_bruh` | 60 (2.00 s) | One-shot | Deadpan palm-to-forehead facepalm with slow exasperated head shake |
| **Unlockable (Voice)** | `emote_tacobell` | 60 (2.00 s) | One-shot | Overhead invisible bell-ringing pull into joyful forward double thumbs-up |
| **Unlockable (Voice)** | `emote_sixseven` | 66 (2.20 s) | One-shot | Alternating palm-up weighing hands ("6-7") with quizzical smirk & shoulder shrug |
| **Pet Interaction** | `emote_pet` | 78 (2.60 s) | One-shot | Balanced crouch-squat, left hand braced on thigh, right palm-down gentle petting strokes |
| **Pet Interaction** | `emote_feed` | 72 (2.40 s) | One-shot | Balanced crouch-squat offering treats in cupped palm-up right hand |

---

## 40 In-Game Toggleable Facial Variations Reference

All Morph Targets default to `0.0` (Base/Default look) and blend smoothly from `0.0` to `1.0` in Unity, Unreal, Godot, Three.js, or Blender. Eye Colors switch cleanly via glTF 2.0 `KHR_materials_variants` on `Eye_L` & `Eye_R` (Default: `EyeColor_00_ChestnutHazel`). Facial Hair variants are exported as 5 clean pure-quad toggleable meshes (hidden by default in `.blend`, ready to toggle `visible = true/false` at runtime) that carry synchronized `Jaw_*` and `Mouth_*` Morph Targets so every beard/mustache stays flush across all jawlines, mouth shapes, and live rig expressions (`Smile`, `Surprise`, `Angry`, `Blink`).

| Category | Mechanism / Target Meshes | 5 Toggleable Alternative Identifiers |
|---|---|---|
| **1. Eye Shapes / Positions** | Synchronized Morph Targets on `Body`, `Eye_L`, `Eye_R`, `Eyelashes`, `Eyebrows` | `EyeShape_01_HunterSharp`, `EyeShape_02_OpenExpressive`, `EyeShape_03_DeepHooded`, `EyeShape_04_WideBalanced`, `EyeShape_05_SoftWarm` |
| **2. Eye Colors** | Native glTF `KHR_materials_variants` on `Eye_L`, `Eye_R` *(Default: `EyeColor_00_ChestnutHazel`)* | `EyeColor_01_SapphireBlue`, `EyeColor_02_EmeraldGreen`, `EyeColor_03_HoneyAmber`, `EyeColor_04_DeepEspresso`, `EyeColor_05_SilverGrey` |
| **3. Mouth Shapes** | Slit-preserving Morph Targets on `Body` + all 5 `FacialHair_*` meshes | `Mouth_01_FullDefined`, `Mouth_02_ClassicSculpted`, `Mouth_03_WideConfident`, `Mouth_04_FirmTrim`, `Mouth_05_SoftRelaxed` |
| **4. Eyebrows** | BVH-snapped Morph Targets on `Eyebrows` | `Brow_01_StraightStrong`, `Brow_02_AngledDefined`, `Brow_03_ThickRugged`, `Brow_04_TrimClean`, `Brow_05_SoftArched` |
| **5. Noses** | Seamless Morph Targets on `Body` | `Nose_01_ClassicStraight`, `Nose_02_StrongAquiline`, `Nose_03_BroadAthletic`, `Nose_04_RefinedNarrow`, `Nose_05_ShortUpturned` |
| **6. Jawlines & Chins** | Seamless Morph Targets on `Body` + all 5 `FacialHair_*` meshes | `Jaw_01_ChiseledSquare`, `Jaw_02_StrongBroad`, `Jaw_03_TaperedAthletic`, `Jaw_04_SoftOval`, `Jaw_05_LongAngular` |
| **7. Ears** | Exact 3D Pinna Morph Targets on `Body` *(incl. Elven Ears)* | `Ear_01_PetiteTucked`, `Ear_02_FullSoftLobe`, `Ear_03_SlenderHigh`, `Ear_04_SubtleFlared`, `Ear_05_ElvenPointed` |
| **8. Facial Hair** | Toggleable skinned meshes in `Facial_Hair` *(Default: Clean-Shaven; 10 Jaw/Mouth sync morphs each)* | `FacialHair_01_Stubble`, `FacialHair_02_ShortBeard`, `FacialHair_03_LongBeard`, `FacialHair_04_Mustache`, `FacialHair_05_Goatee` |

### Quick In-Game Toggle Example (Three.js / glTF 2.0)

```javascript
// Toggle any Morph Target (automatically syncs Body, Eyes, Lashes, Brows, and all FacialHair_* meshes!):
function setFacialVariant(root, variantName, weight = 1.0) {
  root.traverse((obj) => {
    if (obj.isMesh && obj.morphTargetDictionary && variantName in obj.morphTargetDictionary) {
      obj.morphTargetInfluences[obj.morphTargetDictionary[variantName]] = weight;
    }
  });
}

// Toggle any of the 5 Facial Hair styles (pass null for default clean-shaven):
const FACIAL_HAIR_MESHES = [
  "FacialHair_01_Stubble",
  "FacialHair_02_ShortBeard",
  "FacialHair_03_LongBeard",
  "FacialHair_04_Mustache",
  "FacialHair_05_Goatee",
];
function setFacialHair(root, activeName = null) {
  root.traverse((obj) => {
    if (obj.isMesh && FACIAL_HAIR_MESHES.includes(obj.name)) {
      obj.visible = (obj.name === activeName);
    }
  });
}

// Switch Eye Color via standard glTF KHR_materials_variants:
// e.g., gltf.functions.selectVariant(gltf.scene, "EyeColor_01_SapphireBlue");

// Toggle any of the 5 Detailed Shirts (pass null for default shirtless + Base_Boxers):
const SHIRT_MESHES = [
  "Cloth_Shirt_01_CrewTee",
  "Cloth_Shirt_02_ButtonDown",
  "Cloth_Shirt_03_Hoodie",
  "Cloth_Shirt_04_Flannel",
  "Cloth_Shirt_05_Henley",
];
function setShirt(root, activeName = null) {
  root.traverse((obj) => {
    if (obj.isMesh && SHIRT_MESHES.includes(obj.name)) {
      obj.visible = (obj.name === activeName);
    }
  });
}
```

---

## 5 Detailed Toggleable Shirts (`Wardrobe_Shirts`)

Shared 5-shirt wardrobe catalog anatomically tailored to `masculine_model_v2`'s ~1.80 m broad athletic V-taper body (exact style parity with `feminine_model_v2`). Each shirt is 100% pure quads (`tri_faces=0, ngons=0, non_manifold=0`), uses a single draw call with dedicated 1024×1024 procedural PBR maps (`Albedo`, `Normal`, `Roughness`), clears the `Base_Boxers` waistband cleanly, is hidden by default in `.blend` (exported in `.glb`), and passes **0 visible skin pokes across all 28 body animations**.

| Mesh Name | Style | Triangles | Key 3D Details & Fabric PBR |
|---|---|---:|---|
| `Cloth_Shirt_01_CrewTee` | Crew-Neck Pocket Tee | 2,000 | Ribbed crew neckband, mitered 3D left-chest patch pocket, rolled short sleeve cuffs & drop hem; slate-teal combed jersey knit |
| `Cloth_Shirt_02_ButtonDown` | Oxford Button-Down | 3,418 | 3D collar stand + folded pointed collar, front placket with 7 sculpted 4-hole smoked-horn buttons, chest pocket, 5-loop elbow twist sleeves, barrel wrist cuffs + cuff buttons, curved shirttail; sky-blue Oxford basketweave |
| `Cloth_Shirt_03_Hoodie` | Pullover Fleece Hoodie | 3,268 | Sculpted 3D resting hood, twin silver grommets + cream braided 3D drawstrings with metal aglets, front kangaroo muff pocket, ribbed waist hem & cuffs; sage-olive brushed fleece |
| `Cloth_Shirt_04_Flannel` | Rolled-Sleeve Flannel | 3,422 | 3D camp/point collar, front button placket + 7 dark horn 3D buttons, twin buttoned chest flap pockets, 3/4 rolled forearm cuffs + cuff buttons, curved hem; crimson/navy/cream brushed tartan plaid |
| `Cloth_Shirt_05_Henley` | Ribbed Sleeveless Henley | 1,980 | Deep bound-piping armholes, 4-button 3D Henley front placket with sculpted tortoiseshell buttons, stitched shoulder seams & ribbed bottom hem; warm ivory vertical rib knit |

---

### Exact Per-Mesh Triangle, Morph & Skinning Breakdown (Verified via `verify_glb.py`)

| Mesh | Triangles | Max Bones / Vert | Morph Targets | Material |
|---|---:|---:|---:|---|
| `Body` (seamless athletic body + 32-col head + hands + feet + ears + mouth pocket) | 8,938 | 4 | 25 | `Skin_PBR` |
| `Cloth_Shirt_04_Flannel` *(toggleable in `Wardrobe_Shirts`; 0 clipping across 28 anims)* | 3,422 | 4 | 0 | `Shirt_04_Flannel_PBR` |
| `Cloth_Shirt_02_ButtonDown` *(toggleable in `Wardrobe_Shirts`; 0 clipping across 28 anims)* | 3,418 | 4 | 0 | `Shirt_02_ButtonDown_PBR` |
| `Cloth_Shirt_03_Hoodie` *(toggleable in `Wardrobe_Shirts`; 0 clipping across 28 anims)* | 3,268 | 4 | 0 | `Shirt_03_Hoodie_PBR` |
| `Hair` (64-col BVH-snapped tapered short side-part + 5 diagonal swept fringe strands) | 2,608 | 3 | 0 | `Hair_PBR` |
| `Cloth_Shirt_01_CrewTee` *(toggleable in `Wardrobe_Shirts`; 0 clipping across 28 anims)* | 2,000 | 4 | 0 | `Shirt_01_CrewTee_PBR` |
| `Cloth_Shirt_05_Henley` *(toggleable in `Wardrobe_Shirts`; 0 clipping across 28 anims)* | 1,980 | 4 | 0 | `Shirt_05_Henley_PBR` |
| `Base_Boxers` *(toggleable in `Wardrobe_Base`)* | 1,688 | 3 | 0 | `Wardrobe_Base_PBR` |
| `FacialHair_03_LongBeard` *(toggleable in `Facial_Hair`; 10 Jaw/Mouth sync morphs)* | 1,422 | 4 | 10 | `Hair_PBR` |
| `FacialHair_02_ShortBeard` *(toggleable in `Facial_Hair`; 10 Jaw/Mouth sync morphs)* | 792 | 4 | 10 | `Hair_PBR` |
| `Eye_L` + `Eye_R` (320 tris each; 6 KHR Eye Color variants) | 640 | 1 | 5 each | `Eye_PBR` (+ 5 KHR) |
| `FacialHair_05_Goatee` *(toggleable in `Facial_Hair`; 10 Jaw/Mouth sync morphs)* | 590 | 4 | 10 | `Hair_PBR` |
| `FacialHair_01_Stubble` *(toggleable in `Facial_Hair`; feathered RGBA + 10 sync morphs)* | 468 | 4 | 10 | `FacialHair_Stubble_PBR` |
| `FacialHair_04_Mustache` *(toggleable in `Facial_Hair`; 10 Jaw/Mouth sync morphs)* | 314 | 4 | 10 | `Hair_PBR` |
| `Hair_Wisps` (feathered RGBA forehead/sideburn/nape hairline blend) | 184 | 1 | 0 | `Hair_Wisps_PBR` |
| `Teeth_Upper` + `Teeth_Lower` (72 tris each) | 144 | 1 | 0 | `Teeth_PBR` |
| `Eyebrows` (feathered RGBA hair strokes; 5 EyeShape + 5 Brow styles) | 104 | 4 | 10 | `Eyebrows_PBR` |
| `Eyelashes` (subtle natural male lash rim; 5 EyeShape sync) | 80 | 3 | 5 | `Eyelashes_PBR` |
| `Tongue` | 76 | 1 | 0 | `Tongue_PBR` |
| **Core + 5 Facial Hair (16 Meshes)** | **18,048** | **≤ 4** | **40 Variants** | **Budget `< 25k` PASS** |
| **Max Active Outfit (Core + Hair + Boxers + Long Beard + Flannel)** | **19,306** | **≤ 4** | **40 Variants** | **Budget `< 25k` PASS** |
| **Grand Total (All 21 Exported Meshes, incl. 5 Toggleable Shirts)** | **32,136** | **≤ 4** | **40 Variants** | **glTF 2.0 PBR** |

---

## Zero-Clipping Policy for Existing & Future Clothing

> **Policy:** **No skin clipping is allowed through existing base clothing (`Base_Boxers`), any of the 5 `Cloth_Shirt_*` garments, or any future clothing authored for `masculine_model_v2` across any animation.** Every garment must preserve its tailored silhouette while stretching and moving organically with the v2 body in all locomotion, crouch, air, sit, and emote animations.

All new and future garments (`Base_*`, `Cloth_*`, `Outfit_*`, `Wardrobe_*`) must follow this 4-step pipeline:

1. **Clean Outer Shell & Metadata Tagging (`lib/wardrobe_base.py`, `lib/shirts_mesh.py`)**: Tag outer garment vertices with `cloth_outer` (`1.0` outer shell, `0.0` folded inner hem lip / 3D detail), pair every rolled inner hem vertex to its outer rim via `hem_pair`, tag sleeves/collars/hoods/details with `cloth_side` (`+1.0` left sleeve/leg, `-1.0` right sleeve/leg, `±0.5` armhole transition, `0.0` torso, `+2.0` collar, `+2.5` hood, `+3.0` surface-attached 3D detail), and assign unique `rigid_group` IDs to rigid hardware (3D buttons, grommets, aglets). Orient the outer shell strictly outward (`_orient_outer_shell_outward`, 0 non-contiguous outer seam edges).
2. **Anatomical Joint Alignment & Per-Side Sleeve Isolation**: Never hard-clamp inner-thigh or shoulder sleeves inside the body's rest geometry; instead project each leg/arm sleeve against its isolated left/right BVH. Align garment loop heights to `Body`'s crease rings across high-flexion concave joints (front inguinal crease, outer hip, knees, 5-loop twisting elbows, axilla) and bridge concave clefts (subclavicular hollow, sternum cleft, gluteal cleft) cleanly.
3. **Inward-Normal Raycast Barycentric Weight Transfer (`lib/rigging.py`)**: Skin via `_transfer_weights_from_body(..., region='torso' | 'lower_body')` or `_skin_shirt_meshes(...)`, which casts inward rays along pure outer-shell normals onto `Body` for exact clamped triangle-barycentric weights (`<= 4` bones/vert), isolates torso vs. left/right sleeve/leg weights, locks rolled inner hem lips to their paired outer rim weights, and locks every `rigid_group` hardware piece to a single surface anchor point.
4. **Multi-Pose Conformance & Automated GLB Verification**: Run `conform_garment_zero_clipping(...)` / `conform_shirts_zero_clipping(...)` across all animation extremes and verify via `verify_glb.py` — which automatically discovers all `Base_*`, `Cloth_*`, `Outfit_*`, and `Wardrobe_*` meshes in the exported `.glb` and asserts **0 visible skin pokes across all 28 body animations (110 frames × 10 camera angles)**.

---

## Directory Structure

```text
masculine_model_v2/
├── build_all.py             # Master reproducible Blender CLI build, bake, variants, shirts, rig, anims, export & render script
├── verify_glb.py            # Standalone glTF 2.0 (.glb) round-trip integrity, 40-variant, 5-shirt & 28-animation verifier
├── masculine_model_v2.blend # Packed Blender scene (organized collections, 40 facial variants, 5 shirts, 25 lobby clips + 7 poses)
├── masculine_model_v2.glb   # Game-engine-ready glTF 2.0 binary (Y-up, 36 PBR textures, Morphs + KHR + Facial Hair + 5 Shirts + 25 clips)
├── lib/
│   ├── proportions.py       # ~1.80 m athletic V-taper cross-sections, pectoral & masculine head landmark tables
│   ├── math_utils.py        # PCHIP splines (auto-ascending), superellipses, quad transitions, Taubin fairing
│   ├── body_mesh.py         # Seamless pure-quad 40-col torso, symmetric pectorals, 20-vert muscular legs, hands & feet
│   ├── head_mesh.py         # Seamless 32-col clean-shaven head, zero-clip eyes, balanced lips, ears, lashes, brows, teeth, tongue
│   ├── hair_mesh.py         # BVH-snapped 64-col textured short side-part, 5 crown-rooted diagonal fringe strands & Hair_Wisps
│   ├── facial_hair_mesh.py  # 5 pure-quad toggleable facial hair styles (Stubble, Short/Long Beard, Mustache, Goatee)
│   ├── face_variants.py     # All 40 toggleable facial variations (Morphs + KHR Eye Colors + Facial Hair & Jaw/Mouth sync)
│   ├── wardrobe_base.py     # Toggleable fitted athletic boxer-briefs + multi-pose zero-clipping garment conformer
│   ├── shirts_mesh.py       # 5 detailed pure-quad toggleable shirts (CrewTee, ButtonDown, Hoodie, Flannel, Henley)
│   ├── shirt_textures.py    # 15x 1024x1024 procedural fabric PBR maps (jersey, Oxford, fleece, tartan plaid, rib knit)
│   ├── uv_and_sculpt.py     # Anatomical UVs, ~143k-tri high-poly bake, 6 KHR Eye Color PBR maps & feathered RGBA/stubble maps
│   ├── rigging.py           # 95-bone Mixamo + Face Rig Armature, <=4-bone GPU skin weights (incl. facial hair & 5 shirts)
│   ├── lobby_animations.py  # Organic 30 fps animation engine authoring all 25 multiplayer lobby clips (IK/FK, hands, face, springs)
│   └── render_preview.py    # Cycles studio turnaround, portrait, expressions, 40-variant matrix, 25-clip & 5-shirt showcases
├── textures/                # Exported PNG PBR maps (2K skin + 6x1K eyes + 15x1K shirts + hair/wisps/stubble/wardrobe/brows/lashes)
└── renders/                 # 13 studio verification & showcase render sheets
```

---

## Outliner Collections (`.blend`)

- **`Rig`** — `Armature` (Mixamo `mixamorig:*` + full facial & secondary bone rig, carrying all 25 lobby clips + 7 `Pose_*` actions)
- **`Character_Body`** — `Body` (watertight seamless body + head + hands + feet + 25 facial morph targets)
- **`Face_Features`** — `Eye_L`, `Eye_R`, `Eyelashes`, `Eyebrows`, `Teeth_Upper`, `Teeth_Lower`, `Tongue`
- **`Hair`** — `Hair`, `Hair_Wisps` (BVH-snapped textured short side-part + feathered hairline wisps)
- **`Facial_Hair`** — `FacialHair_01_Stubble`, `FacialHair_02_ShortBeard`, `FacialHair_03_LongBeard`, `FacialHair_04_Mustache`, `FacialHair_05_Goatee` *(hidden by default in `.blend` for clean-shaven base; exported in `.glb`)*
- **`Wardrobe_Base`** — `Base_Boxers` *(toggle visibility in Outliner for clothed vs. bare anatomical character base)*
- **`Wardrobe_Shirts`** — `Cloth_Shirt_01_CrewTee`, `Cloth_Shirt_02_ButtonDown`, `Cloth_Shirt_03_Hoodie`, `Cloth_Shirt_04_Flannel`, `Cloth_Shirt_05_Henley` *(hidden by default in `.blend`; exported in `.glb` for runtime toggling)*
- **`Studio`** — 3-point circular DISK studio lighting & camera *(excluded from `.glb` export)*

---

## Rebuilding & Verifying from Scratch

Requires Blender 4.0+ with `numpy` and `Pillow` available to Blender's Python runtime.

```bash
# Full reproducible build (geometry -> 5 shirts -> ~143k bake -> 40 variants -> rig -> 25 clips -> .blend -> .glb -> 13 renders)
blender --background --factory-startup --python masculine_model_v2/build_all.py -- --samples 20

# Fast build without rendering showcase sheets
blender --background --factory-startup --python masculine_model_v2/build_all.py -- --skip-renders

# Verify exported glTF 2.0 binary (< 25k active tris, 21 meshes, 95 bones, <=4 bones/vert, 40 variants, 5 shirts & 0 clipping across 28 anims)
blender --background --factory-startup --python masculine_model_v2/verify_glb.py
```

---

## Verification Renders (`renders/`)

1. `01_turnaround_clothed.png` — Front, 3/4, Side, Back with textured short side-part Hair & fitted `Base_Boxers` (clean-shaven default)
2. `02_turnaround_bare.png` — Bare anatomical turnaround showcasing symmetric pectorals, abs/obliques, back/glutes & baked high-poly normal detail
3. `03_face_closeup.png` — Front, 3/4, Side, and Back portrait close-ups highlighting the short side-part hairline, neat sideburns, tapered nape & clean-shaven face
4. `04_expressions.png` — Base character facial rig showcase (`Neutral`, `Smile`, `Surprise`, `Angry`, `Blink`)
5. `05_poses_and_wireframe.png` — Full-body deformation tests (`Idle`, `Walk Stride`) + All-Quad Topology Wireframe overlays
6. `06_proportion_compare.png` — Side-by-side silhouette comparison against the original repository model (`lobby_masculine.glb`)
7. `07_facial_variants.png` — Complete 8×5 labeled visual matrix of all **40 toggleable facial feature alternatives** (including all 5 Facial Hair variants)
8. `08_variants_animated.png` — 5 mixed custom-face combinations covering all 40 variants (including all 5 Facial Hair styles) actively performing `Smile`, `Surprise`, `Angry`, and `Blink`
9. `09_facial_hair_showcase.png` — Dedicated 3×5 Facial Hair verification sheet: 3/4 Portrait (Neutral), Side Profile (jawline, sideburn & chest fit), and Open-Mouth `Surprise` jaw/lip rig deformation across all 5 styles
10. `10_lobby_animations_locomotion.png` — 2×5 showcase of all 10 core locomotion, crouch, air, casino sit & lip-synced talk clips (`idle`, `walk`, `run`, `sprint`, `crouch_idle`, `crouch_walk`, `jump`, `fall`, `sit`, `talk`)
11. `11_lobby_animations_emotes.png` — 3×5 showcase of all 15 lobby emotes: standard (`wave`, `laugh`, `cheer`, `surprise`, `cry`, `angry`, `dance`), unlockable prize-counter & voice-line (`fingergun`, `ballet`, `dap`, `bruh`, `tacobell`, `sixseven`), and pet interactions (`pet`, `feed`)
12. `12_shirts_showcase.png` — 3×5 showcase of all **5 detailed toggleable shirts** (`CrewTee`, `ButtonDown`, `Hoodie`, `Flannel`, `Henley`) in Front 3/4, Back 3/4, and Upper-Torso Detail Close-Up (collars, plackets, sculpted buttons, pockets, hood/drawstrings & cuffs)
13. `13_shirts_animations.png` — 5×5 extreme animation stress-test matrix proving zero clipping across all 5 shirts during `sprint`, `emote_cheer` (160° overhead), `emote_cry` (130° crossed elbows), `sit` (casino table rail), and `emote_pet` (deep crouch reach)
