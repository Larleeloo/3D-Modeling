# Masculine Model v2 (`masculine_model_v2`)

A detailed **stylized (non-Pixar) game-ready masculine 3D character model** built 100% from scratch in Blender 4.0+ via reproducible procedural Python scripts. Built strictly under a **< 25,000 triangle budget** (verified at **14,278 triangles** across all 11 meshes) matching the ~1.80 m athletic proportions of the repository's existing masculine character (`lobby_masculine.glb`) and designed in exact stylistic and technical parity with `feminine_model_v2`, featuring **scalp-blended textured short side-part hair with feathered hairline wisps**, **realistically proportioned irises with luminous sclera**, **symmetric athletic upper- and lower-body musculature**, **35 in-game toggleable seamless facial feature variations** (5 alternatives each for Eye Shapes/Positions, Eye Colors, Mouth Shapes, Eyebrows, Noses, Jawlines/Chins, and Ears — all clean-shaven and expression-animation compatible!), toggleable fitted athletic boxer-briefs (`Base_Boxers`), baked ~143k-tri high-poly normal/AO PBR maps, and a 95-bone Mixamo + expressive facial rig.

---

## Key Specifications

| Specification | Value |
|---|---|
| **Height (T-Pose)** | **1.7951 m** (matching existing repo model `lobby_masculine.glb` at `1.7871 m` / ~1.80 m spec) |
| **T-Pose Wingspan** | **1.5998 m** (`x: -0.7999 -> +0.7999 m`, matching `lobby_masculine.glb` at `1.6067 m`) |
| **Total Triangle Count** | **14,278 triangles** across all 11 meshes combined (strictly `< 25,000` tris budget; 35 facial variants add **0 extra triangles**) |
| **Primary Topology** | 100% pure quads on `Body` (**8,938 tris**, 4,481 verts, 0 tri faces, 0 ngons, 0 non-manifold edges, 0 boundary edges — watertight seamless athletic body, 32-col head, 5-finger hands, 5-toe feet, rounded 3D ears, deeply set eye sockets, and interior mouth pocket) |
| **Art Style** | Handsome, clean-shaven stylized game art matching `feminine_model_v2` (natural bare skin, zero facial hair, zero makeup) |
| **Default Hairstyle** | Textured short side-part (`Hair` + feathered RGBA `Hair_Wisps`) — 100% BVH-snapped 64-column barber-tapered silhouette with left side-part, 5 crown-rooted diagonal swept fringe strands, neat short sideburns, clean over-ear arch (all 5 Ear variants visible), and tapered rounded nape |
| **Facial Customization** | **35 toggleable in-game facial alternatives** (7 categories × 5 natural options = **279,936** combinations): 25 `Body` Morph Targets, 5 synchronized `EyeShape` Morph Targets on `Eye_L`/`Eye_R`/`Eyelashes`, 10 `Eyebrows` Morph Targets, and 6 native glTF 2.0 `KHR_materials_variants` Eye Colors |
| **Pose & Rig** | Upright **T-Pose**, **95 bones** total: **Mixamo-compatible skeleton** (`mixamorig:*` core, limbs, and full 5-finger hands), full repo-compatible **expressive facial rig** (`jaw`, `tongue`, `eye.L/.R`, `lid_up/lo.L/.R`, `brow_in/mid/out.L/.R`, `lip_up/lo/corner.*`, `cheek.*`, `nostril.*`), plus secondary chest & hair-fringe chains (`jig_breast.*`, `hair_*`) |
| **GPU Skinning** | Strict **≤ 4 bone influences per vertex**, normalized to `1.0`, zero inner-thigh / inter-finger / lid-to-brow cross-bleed, crisp upper/lower lip slit split |
| **PBR Textures** | 2048×2048 Bare Skin (Albedo, Baked ~143k-tri High-Poly Tangent Normal, Roughness, Baked AO) with 2.15× head/face UV texel priority; 6× 1024×1024 Natural Eye Color Iris textures; 1024×1024 Hair PBR & Fine Matte Athletic Knit PBR; 1024×512 Feathered RGBA `Hair_Wisps` & 512×512 Feathered RGBA Eyebrow/Eyelash maps (**20 textures embedded in `.glb`**) |
| **Wardrobe Layer** | Toggleable `Wardrobe_Base` collection (`Base_Boxers` fitted athletic boxer-briefs in matte charcoal-navy knit matching `feminine_model_v2`, leaving upper-body musculature visible), skin-weight-matched to `Body` with per-side thigh BVH & weight isolation |
| **Included Pose Actions** | `Pose_Neutral`, `Pose_Smile`, `Pose_Surprise`, `Pose_Angry`, `Pose_Blink`, `Pose_Idle_Natural`, `Pose_Walk_Stride` |

---

## 35 In-Game Toggleable Facial Variations Reference

All Morph Targets default to `0.0` (Base/Default look) and blend smoothly from `0.0` to `1.0` in Unity, Unreal, Godot, Three.js, or Blender. Eye Colors switch cleanly via glTF 2.0 `KHR_materials_variants` on `Eye_L` & `Eye_R` (Default: `EyeColor_00_ChestnutHazel`).

| Category | Mechanism / Target Meshes | 5 Toggleable Alternative Identifiers |
|---|---|---|
| **1. Eye Shapes / Positions** | Synchronized Morph Targets on `Body`, `Eye_L`, `Eye_R`, `Eyelashes`, `Eyebrows` | `EyeShape_01_HunterSharp`, `EyeShape_02_OpenExpressive`, `EyeShape_03_DeepHooded`, `EyeShape_04_WideBalanced`, `EyeShape_05_SoftWarm` |
| **2. Eye Colors** | Native glTF `KHR_materials_variants` on `Eye_L`, `Eye_R` *(Default: `EyeColor_00_ChestnutHazel`)* | `EyeColor_01_SapphireBlue`, `EyeColor_02_EmeraldGreen`, `EyeColor_03_HoneyAmber`, `EyeColor_04_DeepEspresso`, `EyeColor_05_SilverGrey` |
| **3. Mouth Shapes** | Slit-preserving Morph Targets on `Body` | `Mouth_01_FullDefined`, `Mouth_02_ClassicSculpted`, `Mouth_03_WideConfident`, `Mouth_04_FirmTrim`, `Mouth_05_SoftRelaxed` |
| **4. Eyebrows** | BVH-snapped Morph Targets on `Eyebrows` | `Brow_01_StraightStrong`, `Brow_02_AngledDefined`, `Brow_03_ThickRugged`, `Brow_04_TrimClean`, `Brow_05_SoftArched` |
| **5. Noses** | Seamless Morph Targets on `Body` | `Nose_01_ClassicStraight`, `Nose_02_StrongAquiline`, `Nose_03_BroadAthletic`, `Nose_04_RefinedNarrow`, `Nose_05_ShortUpturned` |
| **6. Jawlines & Chins** | Seamless Morph Targets on `Body` | `Jaw_01_ChiseledSquare`, `Jaw_02_StrongBroad`, `Jaw_03_TaperedAthletic`, `Jaw_04_SoftOval`, `Jaw_05_LongAngular` |
| **7. Ears** | Exact 3D Pinna Morph Targets on `Body` *(incl. Elven Ears)* | `Ear_01_PetiteTucked`, `Ear_02_FullSoftLobe`, `Ear_03_SlenderHigh`, `Ear_04_SubtleFlared`, `Ear_05_ElvenPointed` |

### Quick In-Game Toggle Example (Three.js / glTF 2.0)

```javascript
// Toggle any Morph Target (e.g. synchronized EyeShape across Body, Eye_L, Eye_R, Eyelashes, Eyebrows):
function setFacialVariant(root, variantName, weight = 1.0) {
  root.traverse((obj) => {
    if (obj.isMesh && obj.morphTargetDictionary && variantName in obj.morphTargetDictionary) {
      obj.morphTargetInfluences[obj.morphTargetDictionary[variantName]] = weight;
    }
  });
}

// Switch Eye Color via standard glTF KHR_materials_variants:
// e.g., gltf.functions.selectVariant(gltf.scene, "EyeColor_01_SapphireBlue");
```

---

### Exact Per-Mesh Triangle, Morph & Skinning Breakdown (Verified via `verify_glb.py`)

| Mesh | Triangles | Max Bones / Vert | Morph Targets | Material |
|---|---:|---:|---:|---|
| `Body` (seamless athletic body + 32-col head + hands + feet + ears + mouth pocket) | 8,938 | 4 | 25 | `Skin_PBR` |
| `Hair` (64-col BVH-snapped tapered short side-part + 5 diagonal swept fringe strands) | 2,608 | 3 | 0 | `Hair_PBR` |
| `Base_Boxers` *(toggleable in `Wardrobe_Base`)* | 1,504 | 3 | 0 | `Wardrobe_Base_PBR` |
| `Eye_L` + `Eye_R` (320 tris each; 6 KHR Eye Color variants) | 640 | 1 | 5 each | `Eye_PBR` (+ 5 KHR) |
| `Hair_Wisps` (feathered RGBA forehead/sideburn/nape hairline blend) | 184 | 1 | 0 | `Hair_Wisps_PBR` |
| `Teeth_Upper` + `Teeth_Lower` (72 tris each) | 144 | 1 | 0 | `Teeth_PBR` |
| `Eyebrows` (feathered RGBA hair strokes; 5 EyeShape + 5 Brow styles) | 104 | 4 | 10 | `Eyebrows_PBR` |
| `Eyelashes` (subtle natural male lash rim; 5 EyeShape sync) | 80 | 3 | 5 | `Eyelashes_PBR` |
| `Tongue` | 76 | 1 | 0 | `Tongue_PBR` |
| **Grand Total (All 11 Meshes)** | **14,278** | **≤ 4** | **35 Variants** | **glTF 2.0 PBR** |

---

## Directory Structure

```text
masculine_model_v2/
├── build_all.py             # Master reproducible Blender CLI build, bake, variants, rig, export & render script
├── verify_glb.py            # Standalone glTF 2.0 (.glb) round-trip integrity & 35-variant verifier
├── masculine_model_v2.blend # Packed Blender scene (organized collections, 35 facial variants, 7 pose actions)
├── masculine_model_v2.glb   # Game-engine-ready glTF 2.0 binary (Y-up, 20 embedded PBR textures, Morphs + KHR variants)
├── lib/
│   ├── proportions.py       # ~1.80 m athletic V-taper cross-sections, pectoral & masculine head landmark tables
│   ├── math_utils.py        # PCHIP splines (auto-ascending), superellipses, quad transitions, Taubin fairing
│   ├── body_mesh.py         # Seamless pure-quad 40-col torso, symmetric pectorals, 20-vert muscular legs, hands & feet
│   ├── head_mesh.py         # Seamless 32-col clean-shaven head, zero-clip eyes, balanced lips, ears, lashes, brows, teeth, tongue
│   ├── hair_mesh.py         # BVH-snapped 64-col textured short side-part, 5 crown-rooted diagonal fringe strands & Hair_Wisps
│   ├── face_variants.py     # All 35 toggleable facial variations (EyeShape, Mouth, Brow, Nose, Jaw, Ear + EyeColor API)
│   ├── wardrobe_base.py     # Toggleable fitted athletic boxer-briefs (per-side thigh BVH isolation & seamless gusset)
│   ├── uv_and_sculpt.py     # Anatomical UVs, ~143k-tri high-poly bake, 6 KHR Eye Color PBR maps & feathered RGBA maps
│   ├── rigging.py           # 95-bone Mixamo + Face Rig Armature, <=4-bone GPU skin weights, pose action library
│   └── render_preview.py    # Cycles studio turnaround, portrait, expressions, 35-variant matrix & animated combos renderer
├── textures/                # Exported PNG PBR maps (2K skin + 6x1K eye colors + hair/wisps/wardrobe + brow/lash RGBA)
└── renders/                 # 8 studio verification & showcase render sheets
```

---

## Outliner Collections (`.blend`)

- **`Rig`** — `Armature` (Mixamo `mixamorig:*` + full facial & secondary bone rig)
- **`Character_Body`** — `Body` (watertight seamless body + head + hands + feet + 25 facial morph targets)
- **`Face_Features`** — `Eye_L`, `Eye_R`, `Eyelashes`, `Eyebrows`, `Teeth_Upper`, `Teeth_Lower`, `Tongue`
- **`Hair`** — `Hair`, `Hair_Wisps` (BVH-snapped textured short side-part + feathered hairline wisps)
- **`Wardrobe_Base`** — `Base_Boxers` *(toggle visibility in Outliner for clothed vs. bare anatomical character base)*
- **`Studio`** — 3-point circular DISK studio lighting & camera *(excluded from `.glb` export)*

---

## Rebuilding & Verifying from Scratch

Requires Blender 4.0+ with `numpy` and `Pillow` available to Blender's Python runtime.

```bash
# Full reproducible build (geometry -> ~143k bake -> 35 facial variants -> rig -> .blend -> .glb -> 8 showcase renders)
blender --background --factory-startup --python masculine_model_v2/build_all.py -- --samples 20

# Fast build without rendering showcase sheets
blender --background --factory-startup --python masculine_model_v2/build_all.py -- --skip-renders

# Verify exported glTF 2.0 binary (< 25k tris, 11 meshes, 95 bones, <=4 bones/vert, all 35 facial variants)
blender --background --factory-startup --python masculine_model_v2/verify_glb.py
```

---

## Verification Renders (`renders/`)

1. `01_turnaround_clothed.png` — Front, 3/4, Side, Back with textured short side-part Hair & fitted `Base_Boxers`
2. `02_turnaround_bare.png` — Bare anatomical turnaround showcasing symmetric pectorals, abs/obliques, back/glutes & baked high-poly normal detail
3. `03_face_closeup.png` — Front, 3/4, Side, and Back portrait close-ups highlighting the short side-part hairline, neat sideburns, tapered nape & clean-shaven face
4. `04_expressions.png` — Base character facial rig showcase (`Neutral`, `Smile`, `Surprise`, `Angry`, `Blink`)
5. `05_poses_and_wireframe.png` — Full-body deformation tests (`Idle`, `Walk Stride`) + All-Quad Topology Wireframe overlays
6. `06_proportion_compare.png` — Side-by-side silhouette comparison against the original repository model (`lobby_masculine.glb`)
7. `07_facial_variants.png` — Complete 7×5 labeled visual matrix of all **35 toggleable facial feature alternatives**
8. `08_variants_animated.png` — 5 mixed custom-face combinations covering all 35 variants actively performing `Smile`, `Surprise`, `Angry`, and `Blink`
