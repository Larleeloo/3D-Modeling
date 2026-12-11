# Feminine Model v2.2 (`feminine_model_v2`)

A detailed **stylized (non-Pixar) game-ready feminine 3D character model** built 100% from scratch in Blender 4.0+ via reproducible procedural Python scripts. Built strictly under a **< 25,000 triangle budget** (verified at **20,192 triangles** across all 17 meshes, including all 5 toggleable facial hair variants; **16,606 triangles** bare-faced) matching the ~1.70 m hourglass proportions of the repository's existing feminine character, featuring **natural scalp-blended hair with feathered hairline wisps**, **realistically proportioned irises with luminous sclera**, a **soft natural anatomical teardrop bust**, **40 in-game toggleable seamless facial feature variations** (5 alternatives each for Eye Shapes/Positions, Eye Colors, Mouth Shapes, Eyebrows, Noses, Jawlines, Ears, and **Facial Hair** — bare-faced by default and 100% expression-animation compatible!), fitted toggleable base clothing, baked ~145k-tri high-poly normal/AO PBR maps, and a 101-bone Mixamo + expressive facial rig.

---

## Key Specifications (v2.2 Refined)

| Specification | Value |
|---|---|
| **Height (T-Pose)** | **1.6832 m** (matching existing repo model `lobby_feminine.glb` at ~1.70 m) |
| **T-Pose Wingspan** | **1.3997 m** (`x: -0.6999 -> +0.6998 m`) |
| **Total Triangle Count** | **20,192 triangles** across all 17 meshes combined (strictly `< 25,000` tris budget; **16,606** bare-faced base + **3,586** across all 5 toggleable facial hair meshes) |
| **Primary Topology** | 100% pure quads on `Body` (**9,050 tris**, 4,537 verts, 0 tri faces, 0 ngons, 0 non-manifold edges, 0 boundary edges — watertight seamless body, 32-col head, 5-finger hands, 5-toe feet, rounded 3D ears, deeply set eye sockets, and interior mouth pocket) |
| **Art Style** | Pretty bare-faced stylized game art (natural bare skin, bare-faced by default, zero makeup, with 5 toggleable facial hair variants) |
| **Facial Customization** | **40 toggleable in-game facial alternatives** (8 categories × 5 natural options = **1,679,616** combinations): 25 `Body` Morph Targets, 5 synchronized `EyeShape` Morph Targets on `Eye_L`/`Eye_R`/`Eyelashes`, 10 `Eyebrows` Morph Targets, 6 native glTF 2.0 `KHR_materials_variants` Eye Colors, and **5 toggleable `FacialHair_*` meshes** (each carrying 10 synchronized `Jaw_*` + `Mouth_*` Morph Targets & mouth-slit-isolated skinning) |
| **Pose & Rig** | Upright **T-Pose**, **101 bones** total: **Mixamo-compatible skeleton** (`mixamorig:*` core, limbs, and full 5-finger hands), full repo-compatible **expressive facial rig** (`jaw`, `tongue`, `eye.L/.R`, `lid_up/lo.L/.R`, `brow_in/mid/out.L/.R`, `lip_up/lo/corner.*`, `cheek.*`, `nostril.*`), plus secondary soft-tissue & hair chains (`jig_breast.*`, `hair_*`) |
| **GPU Skinning** | Strict **≤ 4 bone influences per vertex**, normalized to `1.0`, zero inner-thigh / inter-finger / lid-to-brow cross-bleed, crisp upper/lower lip slit split (including on all 5 facial hair variants) |
| **PBR Textures** | 2048×2048 Bare Skin (Albedo, Baked ~145k-tri High-Poly Tangent Normal, Roughness, Baked AO) with 2.15× head/face UV texel priority; 6× 1024×1024 Natural Eye Color Iris textures; 1024×1024 Hair PBR & Fine Matte Athletic Knit PBR; 1024×1024 Feathered RGBA `FacialHair_Stubble_PBR`; 1024×512 Feathered RGBA `Hair_Wisps` & 512×512 Feathered RGBA Eyebrow/Eyelash maps (**21 textures embedded in `.glb`**) |
| **Wardrobe Layer** | Toggleable `Wardrobe_Base` collection (`Base_Bralette` + `Base_Briefs`), skin-weight-matched to `Body` with torso-only strap BVH and pelvis-only groin gusset BVH |
| **Included Pose Actions** | `Pose_Neutral`, `Pose_Smile`, `Pose_Surprise`, `Pose_Angry`, `Pose_Blink`, `Pose_Idle_Natural`, `Pose_Walk_Stride` |

### Key v2.2 Refinements

- **Scalp-Blended Natural Hair (Zero Hat Silhouette)**: Re-engineered the 40-column crown dome into a sleek, close-fitting side-parted silhouette (`4.5–6.0 mm` front volume) with a curved oval forehead hairline tucked flush into the scalp (`-1.1 mm`), paired with a lightweight alpha-feathered `Hair_Wisps` baby-hair hairline mesh (`148 tris`), an organic scalp-root undertone, continuous behind-ear back cascade coverage, and 8 sleek feathered shoulder-draping curtain locks.
- **Realistic Iris-to-Eye-Slot Proportions**: Refined the 24.8 mm eyeballs and iris UV mapping (`~10.6 mm` iris inside a `24.2 mm × 10.4 mm` almond opening) with crisp circular limbal rings and bright natural off-white sclera clearly visible on both sides.
- **Natural Anatomical Teardrop Bust**: Resculpted breast geometry (`BREAST_X=0.069, BREAST_Z=1.252, BREAST_PROJECTION=0.065`) with a long gradual concave-to-straight upper chest slope (`t^1.48`), soft rounded teardrop lower pole, gentle gravity settle, and smooth crease-free inframammary contour, echoed seamlessly in `Base_Bralette`.
- **40 Seamless Toggleable Facial Variations (Including 5 Facial Hair Variants)**: Implemented all 8 categories × 5 natural alternatives via standard glTF 2.0 **Morph Targets**, native glTF 2.0 **`KHR_materials_variants`** for all 6 Eye Colors, and **5 pure-quad toggleable `FacialHair_*` meshes** (`Stubble`, `Short Beard`, `Long Beard`, `Mustache`, `Goatee`) with mouth-slit-isolated skinning and 10 synchronized `Jaw_*` + `Mouth_*` Morph Targets per mesh — 100% compatible with `Smile`, `Surprise`, `Angry`, and `Blink`.

---

## 40 In-Game Toggleable Facial Variations Reference

All Morph Targets default to `0.0` (Base/Default look) and blend smoothly from `0.0` to `1.0` in Unity, Unreal, Godot, Three.js, or Blender. Eye Colors switch cleanly via glTF 2.0 `KHR_materials_variants` on `Eye_L` & `Eye_R` (Default: `EyeColor_00_ChestnutHazel`). Facial Hair variants are exported as 5 clean pure-quad toggleable meshes (hidden by default in `.blend`, ready to toggle `visible = true/false` at runtime) that carry synchronized `Jaw_*` and `Mouth_*` Morph Targets so every beard/mustache stays flush across all jawlines, mouth shapes, and live rig expressions.

| Category | Mechanism / Target Meshes | 5 Toggleable Alternative Identifiers |
|---|---|---|
| **1. Eye Shapes / Positions** | Synchronized Morph Targets on `Body`, `Eye_L`, `Eye_R`, `Eyelashes`, `Eyebrows` | `EyeShape_01_AlmondUpturned`, `EyeShape_02_DoeRound`, `EyeShape_03_HoodedSultry`, `EyeShape_04_WideBright`, `EyeShape_05_SoftDownturned` |
| **2. Eye Colors** | Native glTF `KHR_materials_variants` on `Eye_L`, `Eye_R` *(Default: `EyeColor_00_ChestnutHazel`)* | `EyeColor_01_SapphireBlue`, `EyeColor_02_EmeraldGreen`, `EyeColor_03_HoneyAmber`, `EyeColor_04_DeepEspresso`, `EyeColor_05_SilverGrey` |
| **3. Mouth Shapes** | Slit-preserving Morph Targets on `Body` + all 5 `FacialHair_*` meshes | `Mouth_01_FullPlush`, `Mouth_02_HeartCupid`, `Mouth_03_WideWarm`, `Mouth_04_DelicateThin`, `Mouth_05_SoftPout` |
| **4. Eyebrows** | BVH-snapped Morph Targets on `Eyebrows` | `Brow_01_StraightNatural`, `Brow_02_HighDefinedArch`, `Brow_03_FullFeathered`, `Brow_04_SlenderDelicate`, `Brow_05_SoftRounded` |
| **5. Noses** | Seamless Morph Targets on `Body` | `Nose_01_ButtonUpturned`, `Nose_02_ClassicStraight`, `Nose_03_SoftRounded`, `Nose_04_SlenderSculpted`, `Nose_05_SubtleAquiline` |
| **6. Jawlines & Chins** | Seamless Morph Targets on `Body` + all 5 `FacialHair_*` meshes | `Jaw_01_DelicateVHeart`, `Jaw_02_SoftRoundOval`, `Jaw_03_SculptedAngular`, `Jaw_04_ClassicSquareSoft`, `Jaw_05_ElongatedGraceful` |
| **7. Ears** | Exact 3D Pinna Morph Targets on `Body` *(incl. Elven Ears)* | `Ear_01_PetiteTucked`, `Ear_02_FullSoftLobe`, `Ear_03_SlenderHigh`, `Ear_04_SubtleFlared`, `Ear_05_ElvenPointed` |
| **8. Facial Hair** | Toggleable skinned meshes in `Facial_Hair` *(Default: Bare-Faced; 10 Jaw/Mouth sync morphs each)* | `FacialHair_01_Stubble`, `FacialHair_02_ShortBeard`, `FacialHair_03_LongBeard`, `FacialHair_04_Mustache`, `FacialHair_05_Goatee` |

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

// Toggle any of the 5 Facial Hair styles (pass null for default bare-faced):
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
// e.g., gltf.functions.selectVariant(gltf.scene, "EyeColor_02_EmeraldGreen");
```

---

### Exact Per-Mesh Triangle, Morph & Skinning Breakdown (Verified via `verify_glb.py`)

| Mesh | Triangles | Max Bones / Vert | Morph Targets | Material |
|---|---:|---:|---:|---|
| `Body` (seamless body + 32-col head + hands + feet + ears + mouth pocket) | 9,050 | 4 | 25 | `Skin_PBR` |
| `Hair` (40-col crown-to-back cascade + 8 sculpted shoulder-draping locks) | 4,028 | 4 | 0 | `Hair_PBR` |
| `FacialHair_03_LongBeard` *(toggleable in `Facial_Hair`; 10 Jaw/Mouth sync morphs)* | 1,422 | 4 | 10 | `Hair_PBR` |
| `Base_Bralette` *(toggleable in `Wardrobe_Base`)* | 1,336 | 3 | 0 | `Wardrobe_Base_PBR` |
| `Base_Briefs` *(toggleable in `Wardrobe_Base`)* | 1,000 | 3 | 0 | `Wardrobe_Base_PBR` |
| `FacialHair_02_ShortBeard` *(toggleable in `Facial_Hair`; 10 Jaw/Mouth sync morphs)* | 792 | 4 | 10 | `Hair_PBR` |
| `Eye_L` + `Eye_R` (320 tris each; 6 KHR Eye Color variants) | 640 | 1 | 5 each | `Eye_PBR` (+ 5 KHR) |
| `FacialHair_05_Goatee` *(toggleable in `Facial_Hair`; 10 Jaw/Mouth sync morphs)* | 590 | 4 | 10 | `Hair_PBR` |
| `FacialHair_01_Stubble` *(toggleable in `Facial_Hair`; feathered RGBA + 10 sync morphs)* | 468 | 4 | 10 | `FacialHair_Stubble_PBR` |
| `FacialHair_04_Mustache` *(toggleable in `Facial_Hair`; 10 Jaw/Mouth sync morphs)* | 314 | 4 | 10 | `Hair_PBR` |
| `Hair_Wisps` (feathered RGBA forehead/temple baby-hair blend) | 148 | 1 | 0 | `Hair_Wisps_PBR` |
| `Teeth_Upper` + `Teeth_Lower` (72 tris each) | 144 | 1 | 0 | `Teeth_PBR` |
| `Eyebrows` (feathered RGBA hair strokes; 5 EyeShape + 5 Brow styles) | 104 | 4 | 10 | `Eyebrows_PBR` |
| `Eyelashes` (feathered RGBA individual lash fringe; 5 EyeShape sync) | 80 | 3 | 5 | `Eyelashes_PBR` |
| `Tongue` | 76 | 1 | 0 | `Tongue_PBR` |
| **Grand Total (All 17 Meshes)** | **20,192** | **≤ 4** | **40 Variants** | **glTF 2.0 PBR** |

---

## Directory Structure

```text
feminine_model_v2/
├── build_all.py             # Master reproducible Blender CLI build, bake, variants, rig, export & render script
├── verify_glb.py            # Standalone glTF 2.0 (.glb) round-trip integrity & 40-variant verifier
├── feminine_model_v2.blend  # Packed Blender scene (organized collections, 40 facial variants, 7 pose actions)
├── feminine_model_v2.glb    # Game-engine-ready glTF 2.0 binary (Y-up, 21 embedded PBR textures, Morphs + KHR + Facial Hair)
├── lib/
│   ├── proportions.py       # ~1.70 m anatomical cross-sections, natural teardrop bust & head landmark tables
│   ├── math_utils.py        # PCHIP splines (auto-ascending), superellipses, quad transitions, Taubin fairing
│   ├── body_mesh.py         # Seamless pure-quad 40-col torso, teardrop bust, 20-vert organic legs, hands & feet
│   ├── head_mesh.py         # Seamless 32-col bare-face head, zero-clip eyes (~10.6 mm iris), lips, ears, lashes, brows, teeth, tongue
│   ├── hair_mesh.py         # Scalp-blended side-parted crown cascade, 8 curtain/shoulder locks & feathered Hair_Wisps
│   ├── facial_hair_mesh.py  # 5 pure-quad toggleable facial hair styles (Stubble, Short/Long Beard, Mustache, Goatee)
│   ├── face_variants.py     # All 40 toggleable facial variations (Morphs + KHR Eye Colors + Facial Hair & Jaw/Mouth sync)
│   ├── wardrobe_base.py     # Toggleable athletic bralette (stitched straps) & briefs (pelvis-only BVH groin gusset)
│   ├── uv_and_sculpt.py     # Anatomical UVs, ~145k-tri high-poly bake, 6 KHR Eye Color PBR maps & feathered RGBA/stubble maps
│   ├── rigging.py           # 101-bone Mixamo + Face Rig Armature, <=4-bone GPU skin weights (incl. mouth-split facial hair)
│   └── render_preview.py    # Cycles studio turnaround, portrait, expressions, 40-variant matrix & facial hair showcase renderer
├── textures/                # Exported PNG PBR maps (2K skin + 6x1K eye colors + hair/wisps/stubble/wardrobe + brow/lash RGBA)
└── renders/                 # 9 studio verification & showcase render sheets
```

---

## Outliner Collections (`.blend`)

- **`Rig`** — `Armature` (Mixamo `mixamorig:*` + full facial & secondary bone rig)
- **`Character_Body`** — `Body` (watertight seamless body + head + hands + feet + 25 facial morph targets)
- **`Face_Features`** — `Eye_L`, `Eye_R`, `Eyelashes`, `Eyebrows`, `Teeth_Upper`, `Teeth_Lower`, `Tongue`
- **`Hair`** — `Hair`, `Hair_Wisps` (scalp-blended shoulder-flowing hair + feathered hairline baby-hair wisps)
- **`Facial_Hair`** — `FacialHair_01_Stubble`, `FacialHair_02_ShortBeard`, `FacialHair_03_LongBeard`, `FacialHair_04_Mustache`, `FacialHair_05_Goatee` *(hidden by default in `.blend` for bare-faced base; exported in `.glb`)*
- **`Wardrobe_Base`** — `Base_Bralette`, `Base_Briefs` *(toggle visibility in Outliner for clothed vs. bare character base)*
- **`Studio`** — 3-point circular DISK studio lighting & camera *(excluded from `.glb` export)*

---

## Rebuilding & Verifying from Scratch

Requires Blender 4.0+ with `numpy` and `Pillow` available to Blender's Python runtime.

```bash
# Full reproducible build (geometry -> ~145k bake -> 40 facial variants -> rig -> .blend -> .glb -> 9 showcase renders)
blender --background --factory-startup --python feminine_model_v2/build_all.py -- --samples 20

# Fast build without rendering showcase sheets
blender --background --factory-startup --python feminine_model_v2/build_all.py -- --skip-renders

# Verify exported glTF 2.0 binary (< 25k tris, 17 meshes, 101 bones, <=4 bones/vert, all 40 facial variants)
blender --background --factory-startup --python feminine_model_v2/verify_glb.py
```

---

## Verification Renders (`renders/`)

1. `01_turnaround_clothed.png` — Front, 3/4, Side, Back with scalp-blended Hair & fitted `Wardrobe_Base` (bare-faced default)
2. `02_turnaround_bare.png` — Bare anatomical turnaround showcasing natural teardrop bust, organic pelvis-to-leg curve & baked high-poly normal detail
3. `03_face_closeup.png` — Front, 3/4, Side, and Back portrait close-ups highlighting the scalp-blended hairline, smaller natural irises & bare makeup-free face
4. `04_expressions.png` — Base character facial rig showcase (`Neutral`, `Smile`, `Surprise`, `Angry`, `Blink`)
5. `05_poses_and_wireframe.png` — Full-body deformation tests (`Idle`, `Walk Stride`) + All-Quad Topology Wireframe overlays
6. `06_proportion_compare.png` — Side-by-side silhouette comparison against the original repository model (`lobby_feminine.glb`)
7. `07_facial_variants.png` — Complete 8×5 labeled visual matrix of all **40 toggleable facial feature alternatives** (including all 5 Facial Hair variants)
8. `08_variants_animated.png` — 5 mixed custom-face combinations covering all 40 variants (including all 5 Facial Hair styles) actively performing `Smile`, `Surprise`, `Angry`, and `Blink`
9. `09_facial_hair_showcase.png` — Dedicated 3×5 Facial Hair verification sheet: 3/4 Portrait (Neutral), Side Profile (jawline, sideburn & chest fit), and Open-Mouth `Surprise` jaw/lip rig deformation across all 5 styles
