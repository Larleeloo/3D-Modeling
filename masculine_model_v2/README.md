# Masculine Model v2 (`masculine_model_v2`)

A detailed **stylized (non-Pixar) game-ready masculine 3D character model** built 100% from scratch in Blender 4.0+ via reproducible procedural Python scripts. Built strictly under a **< 25,000 triangle active-outfit budget** (verified at **18,048 triangles** for core + 5 facial hair meshes, **23,366 triangles** worst-case active outfit with max facial hair + max detailed shirt + max detailed pants + max detailed footwear, and **56,742 triangles** across all 31 exported meshes including all 5 toggleable shirts, 5 toggleable pants, and 5 toggleable footwear pairs) matching the ~1.80 m athletic proportions of the repository's existing masculine character (`lobby_masculine.glb`) and designed in exact stylistic and technical parity with `feminine_model_v2`, featuring **scalp-blended textured short side-part hair with feathered hairline wisps**, **realistically proportioned irises with luminous sclera**, **symmetric athletic upper- and lower-body musculature**, **40 in-game toggleable seamless facial feature variations** (5 alternatives each for Eye Shapes/Positions, Eye Colors, Mouth Shapes, Eyebrows, Noses, Jawlines/Chins, Ears, and **Facial Hair** — clean-shaven by default and 100% expression-animation compatible!), **5 detailed toggleable 3D shirts** (`Wardrobe_Shirts`), **5 detailed toggleable 3D pants** (`Wardrobe_Pants`), and **5 detailed toggleable 3D footwear pairs** (`Wardrobe_Footwear`, zero-clipping across all 28 animation states), toggleable zero-clipping fitted athletic boxer-briefs (`Base_Boxers`), baked ~143k-tri high-poly normal/AO PBR maps, and a 95-bone Mixamo + expressive facial rig.

---

## Key Specifications

| Specification | Value |
|---|---|
| **Height (T-Pose)** | **1.7951 m** bare (`1.8098 m` incl. footwear outsoles, matching `lobby_masculine.glb` at ~1.80 m spec) |
| **T-Pose Wingspan** | **1.5998 m** (`x: -0.7999 -> +0.7999 m`, matching `lobby_masculine.glb` at `1.6067 m`) |
| **Triangle Counts** | **18,048 tris** core + 5 facial hair (`< 25,000` PASS); **23,366 tris** max active outfit (Core + Hair + Long Beard + Flannel + ClassicJeans + LaceUpBoots, `< 25,000` PASS); **56,742 tris** across all 31 exported meshes (incl. **14,088 tris** across 5 shirts, **13,126 tris** across 5 pants & **11,480 tris** across 5 footwear pairs) |
| **Primary Topology** | 100% pure quads on `Body` (**8,938 tris**, 4,481 verts, 0 tri faces, 0 ngons, 0 non-manifold edges, 0 boundary edges — watertight seamless athletic body, 32-col head, 5-finger hands, 5-toe feet, rounded 3D ears, deeply set eye sockets, and interior mouth pocket) and on all 5 `Cloth_Shirt_*`, 5 `Cloth_Pants_*` & 5 `Cloth_Shoes_*` meshes (`tri_faces=0, ngons=0, non_manifold=0`) |
| **Art Style** | Handsome stylized game art matching `feminine_model_v2` (natural bare skin, clean-shaven by default, zero makeup, with 5 toggleable facial hair variants) |
| **Default Hairstyle** | Textured short side-part (`Hair` + feathered RGBA `Hair_Wisps`) — 100% BVH-snapped 64-column barber-tapered silhouette with left side-part, 5 crown-rooted diagonal swept fringe strands, neat short sideburns, clean over-ear arch (all 5 Ear variants visible), and tapered rounded nape |
| **Facial Customization** | **40 toggleable in-game facial alternatives** (8 categories × 5 natural options = **1,679,616** combinations): 25 `Body` Morph Targets, 5 synchronized `EyeShape` Morph Targets on `Eye_L`/`Eye_R`/`Eyelashes`, 10 `Eyebrows` Morph Targets, 6 native glTF 2.0 `KHR_materials_variants` Eye Colors, and **5 toggleable `FacialHair_*` meshes** (each carrying 10 synchronized `Jaw_*` + `Mouth_*` Morph Targets & mouth-slit-isolated skinning) |
| **Detailed Shirts (`Wardrobe_Shirts`)** | **5 anatomically tailored pure-quad 3D shirts** (shared 5-style catalog with `feminine_model_v2`; hidden by default in `.blend`, exported in `.glb`): `Cloth_Shirt_01_CrewTee` (**2,000 tris**), `Cloth_Shirt_02_ButtonDown` (**3,418 tris**), `Cloth_Shirt_03_Hoodie` (**3,268 tris**), `Cloth_Shirt_04_Flannel` (**3,422 tris**), `Cloth_Shirt_05_Henley` (**1,980 tris**) — each with 1 draw call, 1K procedural fabric PBR (`Albedo`/`Normal`/`Roughness`), sculpted collars/plackets/buttons/pockets/hood/drawstrings/cuffs, and **0 visible skin pokes across all 28 animations** |
| **Detailed Pants (`Wardrobe_Pants`)** | **5 anatomically tailored pure-quad 3D pants** (shared 5-style catalog with `feminine_model_v2`; hidden by default in `.blend`, exported in `.glb`): `Cloth_Pants_01_ClassicJeans` (**2,876 tris**), `Cloth_Pants_02_TailoredChinos` (**2,550 tris**), `Cloth_Pants_03_CargoPants` (**2,706 tris**), `Cloth_Pants_04_AthleticJoggers` (**2,480 tris**), `Cloth_Pants_05_CorduroyPants` (**2,514 tris**) — each with 1 draw call, 1K procedural fabric PBR (`Albedo`/`Normal`/`Roughness`), shading-separated rolled hems/cuffs, sculpted waistbands/loops/flies/pockets/hardware, and **0 visible skin pokes across all 28 animations** |
| **Detailed Footwear (`Wardrobe_Footwear`)** | **5 anatomically tailored pure-quad 3D footwear pairs** (shared 5-style catalog with `feminine_model_v2`, built for masculine's broad 27.2 cm foot & 4.5° toe-out; hidden by default in `.blend`, exported in `.glb`): `Cloth_Shoes_01_AthleticSneakers` (**2,432 tris**), `Cloth_Shoes_02_LeatherLoafers` (**1,704 tris**), `Cloth_Shoes_03_LaceUpBoots` (**2,872 tris**), `Cloth_Shoes_04_CanvasHighTops` (**2,800 tris**), `Cloth_Shoes_05_BuckleSandals` (**1,672 tris**) — each with 1 draw call, 1K procedural PBR (`Albedo`/`Normal`/`Roughness`), shading-separated rolled collar linings, rigid hardware groups (eyelets, pin buckles, rivets, aglets, badges), clean pants-hem clearance, and **0 visible skin pokes across all 28 animations** |
| **Pose & Rig** | Upright **T-Pose**, **95 bones** total: **Mixamo-compatible skeleton** (`mixamorig:*` core, limbs, and full 5-finger hands), full repo-compatible **expressive facial rig** (`jaw`, `tongue`, `eye.L/.R`, `lid_up/lo.L/.R`, `brow_in/mid/out.L/.R`, `lip_up/lo/corner.*`, `cheek.*`, `nostril.*`), plus secondary chest & hair-fringe chains (`jig_breast.*`, `hair_*`) |
| **GPU Skinning** | Strict **≤ 4 bone influences per vertex** (`≤ 2` on all footwear), normalized to `1.0`, zero inner-thigh / inter-foot / inter-finger / lid-to-brow cross-bleed, crisp upper/lower lip slit split (including on all 5 facial hair variants), and rigid-group single-point shell skinning on all 3D garment/footwear buttons, snaps, rivets, eyelets, buckles, grommets & aglets |
| **PBR Textures** | 2048×2048 Bare Skin (Albedo, Baked ~143k-tri High-Poly Tangent Normal, Roughness, Baked AO) with 2.15× head/face UV texel priority; 6× 1024×1024 Natural Eye Color Iris textures; 1024×1024 Hair PBR & Fine Matte Athletic Knit PBR; 1024×1024 Feathered RGBA `FacialHair_Stubble_PBR`; 1024×512 Feathered RGBA `Hair_Wisps` & 512×512 Feathered RGBA Eyebrow/Eyelash maps; **15× 1024×1024 shirt PBR maps**, **15× 1024×1024 pants PBR maps** & **15× 1024×1024 footwear PBR maps** (5 styles each × Albedo/Normal/Roughness; **66 textures embedded in `.glb`**) |
| **Wardrobe Layer** | Toggleable `Wardrobe_Base` (`Base_Boxers`), `Wardrobe_Shirts` (5 detailed shirts), `Wardrobe_Pants` (5 detailed pants), and `Wardrobe_Footwear` (5 detailed footwear pairs), Body-ring-aligned, skin-weight-locked & multi-pose conformed (with 3D Inverse-LBS pants & footwear conformance) for **0 visible skin clipping across all 28 body animations** (115 frames × 10–12 angles verified via `verify_glb.py`) |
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

// Toggle any of the 5 Detailed Pants (pass null to show Base_Boxers):
const PANTS_MESHES = [
  "Cloth_Pants_01_ClassicJeans",
  "Cloth_Pants_02_TailoredChinos",
  "Cloth_Pants_03_CargoPants",
  "Cloth_Pants_04_AthleticJoggers",
  "Cloth_Pants_05_CorduroyPants",
];
function setPants(root, activeName = null, hideBoxersWhenWearingPants = true) {
  root.traverse((obj) => {
    if (!obj.isMesh) return;
    if (PANTS_MESHES.includes(obj.name)) {
      obj.visible = (obj.name === activeName);
    } else if (hideBoxersWhenWearingPants && obj.name === "Base_Boxers") {
      obj.visible = (activeName === null);
    }
  });
}

// Toggle any of the 5 Detailed Footwear styles (pass null for bare feet):
const FOOTWEAR_MESHES = [
  "Cloth_Shoes_01_AthleticSneakers",
  "Cloth_Shoes_02_LeatherLoafers",
  "Cloth_Shoes_03_LaceUpBoots",
  "Cloth_Shoes_04_CanvasHighTops",
  "Cloth_Shoes_05_BuckleSandals",
];
function setFootwear(root, activeName = null) {
  root.traverse((obj) => {
    if (obj.isMesh && FOOTWEAR_MESHES.includes(obj.name)) {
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

## 5 Detailed Toggleable Pants (`Wardrobe_Pants`)

Shared 5-pants wardrobe catalog individually built and anatomically tailored to `masculine_model_v2`'s ~1.80 m athletic lower body (exact style parity with `feminine_model_v2`). Each pair is 100% pure quads (`tri_faces=0, ngons=0, non_manifold=0`), uses a single draw call with dedicated 1024×1024 procedural PBR maps (`Albedo`, `Normal`, `Roughness`), features shading-separated rolled inner waistbands/hems (zero dark ankle bands), is hidden by default in `.blend` (exported in `.glb`), and passes **0 visible skin pokes across all 28 body animations** with a sleek bulge-free silhouette.

| Mesh Name | Style | Triangles | Key 3D Details & Fabric PBR |
|---|---|---:|---|
| `Cloth_Pants_01_ClassicJeans` | Classic 5-Pocket Jeans | 2,876 | Stepped waistband, 5 belt loops, J-fly + brass shank button, curved front scoop pockets + nested coin pocket + 4 copper rivets, back yoke + twin pointed rear patch pockets, shading-separated turned selvedge cuffs; indigo 3×1 selvedge denim |
| `Cloth_Pants_02_TailoredChinos` | Tailored Dress Chinos | 2,550 | Pressed front leg crease, extended waistband tab + smoked-horn button, 5 slim belt loops, angled side slash welts, twin buttoned rear jetted welts, crisp blind-stitched ankle hem; sandstone khaki cavalry twill |
| `Cloth_Pants_03_CargoPants` | Utility Cargo Pants | 2,706 | Structured waistband + gunmetal waist snap, 5 wide utility belt loops, twin forward-angled 3D outer-thigh bellows cargo pockets with overlapping flaps & 4 gunmetal snaps, twin snapped rear flap pockets; tactical charcoal ripstop grid |
| `Cloth_Pants_04_AthleticJoggers` | Athletic Fleece Joggers | 2,480 | 2×2 ribbed waist & tapered ankle cuffs, twin navy/cream side stripe, chrome grommets + braided cream 3D drawstrings with metal aglets, navy-trimmed angled side pockets, bloused gather above cuffs; heathered grey French terry |
| `Cloth_Pants_05_CorduroyPants` | Wide-Leg Corduroy Pants | 2,514 | Architectural wide-leg drape with medial calf clearance, subtle front pleats, walnut-horn button, 5 belt loops, angled vintage side-slash pockets + brass corner rivets, deep rear patch pockets; warm cognac 8-wale corduroy |

---

## 5 Detailed Toggleable Footwear (`Wardrobe_Footwear`)

Shared 5-footwear wardrobe catalog individually built on sculpted asymmetric anatomical lasts for `masculine_model_v2`'s ~1.80 m broad 27.2 cm foot & 4.5° toe-out (exact style parity with `feminine_model_v2`). Each pair is 100% pure quads (`tri_faces=0, ngons=0, non_manifold=0`), uses a single draw call with dedicated 1024×1024 procedural PBR maps (`Albedo`, `Normal`, `Roughness`), features shading-separated rolled inner collar linings, pairs cleanly with all 5 pants hems, is hidden by default in `.blend` (bare feet default; exported in `.glb`), and passes **0 visible skin pokes across all 28 body animations**.

| Mesh Name | Style | Triangles | Key 3D Details & Material PBR |
|---|---|---:|---|
| `Cloth_Shoes_01_AthleticSneakers` | Athletic Running Sneakers | 2,432 | Flared cushioned EVA midsole with coral accent stripe, dark rubber tread outsole, molded coral TPU heel stabilizer clip, cobalt-navy swept side wing overlays, padded collar & tongue, 3D eyestays, 5 pairs crossed flat laces + 3D bow + rigid aglets & woven heel pull-tab; pearl-white engineered athletic mesh |
| `Cloth_Shoes_02_LeatherLoafers` | Classic Penny Loafers | 1,704 | Structured masculine burnished dress last, stacked espresso heel block & arched waist shank, projecting stitched storm welt, raised 3D moccasin U-apron ridge, sculpted 3D penny-keeper saddle strap, notched vamp tongue, vertical heel backstay & rolled tan leather lining; oxblood full-grain calfskin |
| `Cloth_Shoes_03_LaceUpBoots` | Rugged Lace-Up Boots | 2,872 | Chunky commando lug outsole with sculpted 3D perimeter tread lugs & stacked block heel, amber-stitched storm welt, tailored mid-ankle shaft tucking neatly under pants cuffs, gusseted tongue & eyestays, woven rear pull-loop, 5 pairs rigid antique-brass eyelets, braided gold/brown round laces & tied 3D bow; distressed walnut oil-tanned pebbled leather |
| `Cloth_Shoes_04_CanvasHighTops` | Classic Canvas High-Tops | 2,800 | Flat vulcanized cream rubber cupsole & foxing tape with red/black double pinstripes, smooth glossy cream rubber shell toe cap, rigid rear rubber license-plate heel badge, tailored high-top shaft with 3D circular medial ankle patch medallion, heel tape, 5 pairs brushed silver eyelets, flat white crossed laces & tied 3D bow; charcoal-black 12oz duck canvas |
| `Cloth_Shoes_05_BuckleSandals` | Double-Buckle Sandals | 1,672 | Broad anatomical deep-cupped cork footbed cradling all 5 bare toes, ribbed chocolate rubber outsole, contoured taupe suede insole, thick beveled forefoot & instep straps with 4 rigid 3D antique-brass rectangular pin buckles, keepers & punched strap tails, Achilles heel-sling strap with twin brass anchor rivets; saddle-tan oiled veg-tan leather & natural cork |

---

### Exact Per-Mesh Triangle, Morph & Skinning Breakdown (Verified via `verify_glb.py`)

| Mesh | Triangles | Max Bones / Vert | Morph Targets | Material |
|---|---:|---:|---:|---|
| `Body` (seamless athletic body + 32-col head + hands + feet + ears + mouth pocket) | 8,938 | 4 | 25 | `Skin_PBR` |
| `Cloth_Shirt_04_Flannel` *(toggleable in `Wardrobe_Shirts`; 0 clipping across 28 anims)* | 3,422 | 4 | 0 | `Shirt_04_Flannel_PBR` |
| `Cloth_Shirt_02_ButtonDown` *(toggleable in `Wardrobe_Shirts`; 0 clipping across 28 anims)* | 3,418 | 4 | 0 | `Shirt_02_ButtonDown_PBR` |
| `Cloth_Shirt_03_Hoodie` *(toggleable in `Wardrobe_Shirts`; 0 clipping across 28 anims)* | 3,268 | 4 | 0 | `Shirt_03_Hoodie_PBR` |
| `Cloth_Pants_01_ClassicJeans` *(toggleable in `Wardrobe_Pants`; 0 clipping across 28 anims)* | 2,876 | 4 | 0 | `Pants_01_ClassicJeans_PBR` |
| `Cloth_Shoes_03_LaceUpBoots` *(toggleable in `Wardrobe_Footwear`; 0 clipping across 28 anims)* | 2,872 | 2 | 0 | `Shoes_03_LaceUpBoots_PBR` |
| `Cloth_Shoes_04_CanvasHighTops` *(toggleable in `Wardrobe_Footwear`; 0 clipping across 28 anims)* | 2,800 | 2 | 0 | `Shoes_04_CanvasHighTops_PBR` |
| `Cloth_Pants_03_CargoPants` *(toggleable in `Wardrobe_Pants`; 0 clipping across 28 anims)* | 2,706 | 4 | 0 | `Pants_03_CargoPants_PBR` |
| `Hair` (64-col BVH-snapped tapered short side-part + 5 diagonal swept fringe strands) | 2,608 | 3 | 0 | `Hair_PBR` |
| `Cloth_Pants_02_TailoredChinos` *(toggleable in `Wardrobe_Pants`; 0 clipping across 28 anims)* | 2,550 | 4 | 0 | `Pants_02_TailoredChinos_PBR` |
| `Cloth_Pants_05_CorduroyPants` *(toggleable in `Wardrobe_Pants`; 0 clipping across 28 anims)* | 2,514 | 4 | 0 | `Pants_05_CorduroyPants_PBR` |
| `Cloth_Pants_04_AthleticJoggers` *(toggleable in `Wardrobe_Pants`; 0 clipping across 28 anims)* | 2,480 | 4 | 0 | `Pants_04_AthleticJoggers_PBR` |
| `Cloth_Shoes_01_AthleticSneakers` *(toggleable in `Wardrobe_Footwear`; 0 clipping across 28 anims)* | 2,432 | 2 | 0 | `Shoes_01_AthleticSneakers_PBR` |
| `Cloth_Shirt_01_CrewTee` *(toggleable in `Wardrobe_Shirts`; 0 clipping across 28 anims)* | 2,000 | 4 | 0 | `Shirt_01_CrewTee_PBR` |
| `Cloth_Shirt_05_Henley` *(toggleable in `Wardrobe_Shirts`; 0 clipping across 28 anims)* | 1,980 | 4 | 0 | `Shirt_05_Henley_PBR` |
| `Cloth_Shoes_02_LeatherLoafers` *(toggleable in `Wardrobe_Footwear`; 0 clipping across 28 anims)* | 1,704 | 2 | 0 | `Shoes_02_LeatherLoafers_PBR` |
| `Base_Boxers` *(toggleable in `Wardrobe_Base`)* | 1,688 | 3 | 0 | `Wardrobe_Base_PBR` |
| `Cloth_Shoes_05_BuckleSandals` *(toggleable in `Wardrobe_Footwear`; 0 clipping across 28 anims)* | 1,672 | 2 | 0 | `Shoes_05_BuckleSandals_PBR` |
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
| **Max Active Outfit (Core + Hair + Long Beard + Flannel + ClassicJeans + LaceUpBoots)** | **23,366** | **≤ 4** | **40 Variants** | **Budget `< 25k` PASS** |
| **Grand Total (All 31 Exported Meshes, incl. 5 Shirts, 5 Pants & 5 Footwear)** | **56,742** | **≤ 4** | **40 Variants** | **glTF 2.0 PBR** |

---

## Zero-Clipping Policy for Existing & Future Clothing

> **Policy:** **No skin clipping is allowed through existing base clothing (`Base_Boxers`), any of the 5 `Cloth_Shirt_*` shirts, any of the 5 `Cloth_Pants_*` pants, any of the 5 `Cloth_Shoes_*` footwear pairs, or any future clothing authored for `masculine_model_v2` across any animation.** Every garment must preserve its tailored silhouette while stretching and moving organically with the v2 body in all locomotion, crouch, air, sit, and emote animations.

All new and future garments (`Base_*`, `Cloth_*`, `Outfit_*`, `Wardrobe_*`) must follow this 4-step pipeline:

1. **Clean Outer Shell & Metadata Tagging (`lib/wardrobe_base.py`, `lib/shirts_mesh.py`, `lib/pants_mesh.py`, `lib/footwear_mesh.py`)**: Tag outer garment vertices with `cloth_outer` (`1.0` outer shell, `0.0` folded inner hem/collar lip / 3D detail), pair every shading-separated rolled inner hem/collar vertex to its outer rim via `hem_pair`, tag sleeves/legs/shoes/collars/hoods/details with `cloth_side` (`+1.0` left, `-1.0` right, `±0.5` transition, `0.0` torso/pelvis, `+2.0` collar, `+2.5` hood, `±3.0`/`±3.1` surface-attached 3D detail), and assign unique `rigid_group` IDs to rigid hardware (3D buttons, snaps, rivets, eyelets, pin buckles, grommets, aglets, badges). Orient the outer shell strictly outward (`_orient_outer_shell_outward`, 0 non-contiguous outer seam edges).
2. **Anatomical Joint Alignment & Per-Side Limb Isolation**: Never hard-clamp inner-thigh or shoulder sleeves inside the body's rest geometry; instead project each leg/arm/foot against its isolated left/right BVH. Align garment loop heights to `Body`'s crease rings across high-flexion concave joints (front inguinal crease, outer hip, knees, 5-loop twisting elbows, axilla, ankle & `ToeBase` ball-of-foot bend lines) and bridge concave clefts cleanly.
3. **Region-Isolated & Body-Locked Weight Transfer (`lib/rigging.py`)**: Skin via `_transfer_weights_from_body(..., region='torso' | 'lower_body')`, `_skin_shirt_meshes(...)`, `_skin_pants_meshes(...)`, or `_skin_footwear_meshes(...)`, enforcing strict `<= 4` bones/vert (`<= 2` on footwear), left/right limb isolation, rolled inner hem/collar locking, and rigid-group single-point shell skinning on all metallic hardware.
4. **Multi-Pose & 3D Inverse-LBS Conformance + Automated GLB Verification**: Run `conform_garment_zero_clipping(...)`, `conform_shirts_zero_clipping(...)`, `conform_pants_zero_clipping(...)`, and `conform_footwear_zero_clipping(...)` across all animation extremes and verify via `verify_glb.py` — which automatically discovers all `Base_*`, `Cloth_*`, `Outfit_*`, and `Wardrobe_*` meshes in the exported `.glb` and asserts **0 visible skin pokes across all 28 body animations (115 frames × 10–12 camera angles)**.

---

## Directory Structure

```text
masculine_model_v2/
├── build_all.py             # Master reproducible Blender CLI build, bake, variants, shirts, pants, footwear, rig, anims, export & render script
├── verify_glb.py            # Standalone glTF 2.0 (.glb) round-trip integrity, 40-variant, 5-shirt, 5-pants, 5-footwear & 28-animation verifier
├── masculine_model_v2.blend # Packed Blender scene (organized collections, 40 facial variants, 5 shirts, 5 pants, 5 footwear, 25 lobby clips + 7 poses)
├── masculine_model_v2.glb   # Game-engine-ready glTF 2.0 binary (Y-up, 66 PBR textures, Morphs + KHR + Facial Hair + 5 Shirts + 5 Pants + 5 Footwear + 25 clips)
├── lib/
│   ├── proportions.py       # ~1.80 m athletic V-taper cross-sections, pectoral & masculine head landmark tables
│   ├── math_utils.py        # PCHIP splines (auto-ascending), superellipses, quad transitions, Taubin fairing
│   ├── body_mesh.py         # Seamless pure-quad 40-col torso, symmetric pectorals, 20-vert muscular legs, hands & feet
│   ├── head_mesh.py         # Seamless 32-col clean-shaven head, zero-clip eyes, balanced lips, ears, lashes, brows, teeth, tongue
│   ├── hair_mesh.py         # BVH-snapped 64-col textured short side-part, 5 crown-rooted diagonal fringe strands & Hair_Wisps
│   ├── facial_hair_mesh.py  # 5 pure-quad toggleable facial hair styles (Stubble, Short/Long Beard, Mustache, Goatee)
│   ├── face_variants.py     # All 40 toggleable facial variations (Morphs + KHR Eye Colors + Facial Hair & Jaw/Mouth sync)
│   ├── wardrobe_base.py     # Toggleable fitted athletic boxer-briefs + multi-pose & 3D Inverse-LBS zero-clipping garment/footwear conformers
│   ├── shirts_mesh.py       # 5 detailed pure-quad toggleable shirts (CrewTee, ButtonDown, Hoodie, Flannel, Henley)
│   ├── shirt_textures.py    # 15x 1024x1024 procedural fabric PBR maps (jersey, Oxford, fleece, tartan plaid, rib knit)
│   ├── pants_mesh.py        # 5 detailed pure-quad toggleable pants (ClassicJeans, TailoredChinos, CargoPants, AthleticJoggers, CorduroyPants)
│   ├── pants_textures.py    # 15x 1024x1024 procedural fabric PBR maps (selvedge denim, cavalry twill, ripstop, French terry, 8-wale corduroy)
│   ├── footwear_mesh.py     # 5 detailed pure-quad toggleable footwear pairs (AthleticSneakers, LeatherLoafers, LaceUpBoots, CanvasHighTops, BuckleSandals)
│   ├── footwear_textures.py # 15x 1024x1024 procedural footwear PBR maps (athletic mesh, oxblood calfskin, pebbled leather, duck canvas, cork/veg-tan)
│   ├── uv_and_sculpt.py     # Anatomical UVs, ~143k-tri high-poly bake, 6 KHR Eye Color PBR maps & feathered RGBA/stubble maps
│   ├── rigging.py           # 95-bone Mixamo + Face Rig Armature, <=4-bone GPU skin weights (incl. facial hair, 5 shirts, 5 pants & 5 footwear)
│   ├── lobby_animations.py  # Organic 30 fps animation engine authoring all 25 multiplayer lobby clips (IK/FK, hands, face, springs)
│   └── render_preview.py    # Cycles studio turnaround, portrait, expressions, 40-variant matrix, 25-clip, 5-shirt, 5-pants & 5-footwear showcases
├── textures/                # Exported PNG PBR maps (2K skin + 6x1K eyes + 15x1K shirts + 15x1K pants + 15x1K footwear + hair/wisps/stubble/wardrobe/brows/lashes)
└── renders/                 # 17 studio verification & showcase render sheets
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
- **`Wardrobe_Pants`** — `Cloth_Pants_01_ClassicJeans`, `Cloth_Pants_02_TailoredChinos`, `Cloth_Pants_03_CargoPants`, `Cloth_Pants_04_AthleticJoggers`, `Cloth_Pants_05_CorduroyPants` *(hidden by default in `.blend`; exported in `.glb` for runtime toggling)*
- **`Wardrobe_Footwear`** — `Cloth_Shoes_01_AthleticSneakers`, `Cloth_Shoes_02_LeatherLoafers`, `Cloth_Shoes_03_LaceUpBoots`, `Cloth_Shoes_04_CanvasHighTops`, `Cloth_Shoes_05_BuckleSandals` *(hidden by default in `.blend` for bare feet default; exported in `.glb` for runtime toggling)*
- **`Studio`** — 3-point circular DISK studio lighting & camera *(excluded from `.glb` export)*

---

## Rebuilding & Verifying from Scratch

Requires Blender 4.0+ with `numpy` and `Pillow` available to Blender's Python runtime.

```bash
# Full reproducible build (geometry -> 5 shirts -> 5 pants -> 5 footwear -> ~143k bake -> 40 variants -> rig -> 25 clips -> .blend -> .glb -> 17 renders)
blender --background --factory-startup --python masculine_model_v2/build_all.py -- --samples 20

# Fast build without rendering showcase sheets
blender --background --factory-startup --python masculine_model_v2/build_all.py -- --skip-renders

# Render only the 5 footwear showcase & animation sheets (16 & 17)
blender --background --factory-startup --python masculine_model_v2/build_all.py -- --footwear-only-renders --samples 14

# Verify exported glTF 2.0 binary (< 25k active tris, 31 meshes, 95 bones, <=4 bones/vert, 40 variants, 5 shirts, 5 pants, 5 footwear & 0 clipping across 28 anims)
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
14. `14_pants_showcase.png` — 3×5 showcase of all **5 detailed toggleable pants** (`ClassicJeans`, `TailoredChinos`, `CargoPants`, `AthleticJoggers`, `CorduroyPants`) in Front 3/4, Back 3/4, and Waist/Pockets/Hardware Detail Close-Up (belt loops, flies, buttons/snaps/rivets, cargo bellows, drawstrings, turned selvedge & ribbed cuffs)
15. `15_pants_animations.png` — 5×5 extreme lower-body animation stress-test matrix proving zero clipping across all 5 pants during `sprint`, `crouch_idle` (120° squat), `sit` (90° seated flexion), `emote_ballet` (high passé hip lift & twist), and `emote_pet` (deep asymmetric crouch-squat)
16. `16_footwear_showcase.png` — 3×5 showcase of all **5 detailed toggleable footwear pairs** (`AthleticSneakers`, `LeatherLoafers`, `LaceUpBoots`, `CanvasHighTops`, `BuckleSandals`) in Front 3/4 Close-Up, Side Profile (last silhouette, midsole/heel/welt & shaft fit), and Back 3/4 Close-Up (heel counters, pull-tabs, license-plate badges & Achilles sling)
17. `17_footwear_animations.png` — 5×5 extreme foot/ankle/toe animation stress-test matrix proving zero clipping across all 5 footwear pairs during `sprint` (57° ankle & 46° toe push-off), `crouch_walk` (55° deep ankle dorsiflexion), `sit` (seated heel poise), `emote_ballet` (49° en pointe plantarflexion & 48° toe bend), and `emote_pet` (deep crouch-squat 48° rear toe flex)
