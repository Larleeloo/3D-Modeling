# Feminine Model v2 (`feminine_model_v2`)

A brand-new, detailed **stylized (non-Pixar) game-ready feminine 3D character model** built 100% from scratch in Blender 4.0+ via reproducible procedural Python scripts. Designed to match the ~1.70 m hourglass proportions of the repository's existing feminine character while staying **strictly under 16,000 triangles**, with clean all-quad anatomical topology, baked high-poly normal & AO PBR maps, seamless sculpted stylized hair, toggleable base athletic layer, and a Mixamo-compatible + expressive facial rig.

---

## Key Specifications

| Specification | Value |
|---|---|
| **Height (T-Pose)** | **1.6995 m** (matching existing repo model `lobby_feminine.glb` at 1.6969 m) |
| **T-Pose Wingspan** | **1.3997 m** (`x: -0.6999 -> +0.6998 m`) |
| **Total Triangle Count** | **13,086 triangles** across all 11 meshes combined (strictly `< 16,000` tris budget) |
| **Primary Topology** | 100% pure quads on `Body` (7,422 tris, 0 tri faces, 0 ngons, 0 non-manifold edges, 0 boundary edges — watertight seamless body, head, 5-finger hands, 5-toe feet, 3D ears, eye sockets, and interior mouth pocket) |
| **Art Style** | Modern stylized game art (Overwatch / Final Fantasy / Valorant aesthetic — expressive non-Pixar proportions) |
| **Pose & Rig** | Upright **T-Pose**, **101 bones** total: **Mixamo-compatible skeleton** (`mixamorig:*` core, limbs, and full 5-finger hands), full repo-compatible **expressive facial rig** (`jaw`, `tongue`, `eye.L/.R`, `lid_up/lo.L/.R`, `brow_in/mid/out.L/.R`, `lip_up/lo/corner.*`, `cheek.*`, `nostril.*`), plus secondary soft-tissue & hair chains (`jig_breast.*`, `hair_*`) |
| **GPU Skinning** | Strict **≤ 4 bone influences per vertex**, normalized to `1.0`, zero inner-thigh / inter-finger cross-bleed |
| **PBR Textures** | 2048×2048 Skin (Albedo, Baked High-Poly Tangent Normal, Roughness, Baked AO) with 2.15× head/face UV texel priority; 1024×1024 Eye Iris, Hair PBR, and Base Athletic Knit PBR |
| **Wardrobe Layer** | Toggleable `Wardrobe_Base` collection (`Base_Bralette` + `Base_Briefs`), skin-weight-matched to `Body` |
| **Included Pose Actions** | `Pose_Neutral`, `Pose_Smile`, `Pose_Surprise`, `Pose_Angry`, `Pose_Blink`, `Pose_Idle_Natural`, `Pose_Walk_Stride` |

### Exact Per-Mesh Triangle & Skinning Breakdown (Verified via `verify_glb.py`)

| Mesh | Triangles | Max Bones / Vert | Material |
|---|---:|---:|---|
| `Body` (seamless body + head + hands + feet + ears + mouth pocket) | 7,422 | 4 | `Skin_PBR` |
| `Hair` (seamless crown-to-cascade + 7 sculpted framing locks) | 3,276 | 4 | `Hair_PBR` |
| `Base_Bralette` *(toggleable in `Wardrobe_Base`)* | 880 | 4 | `Wardrobe_Base_PBR` |
| `Base_Briefs` *(toggleable in `Wardrobe_Base`)* | 600 | 3 | `Wardrobe_Base_PBR` |
| `Eye_L` + `Eye_R` (256 tris each) | 512 | 1 | `Eye_PBR` |
| `Eyelashes` | 120 | 4 | `Eyelashes_PBR` |
| `Tongue` | 76 | 1 | `Tongue_PBR` |
| `Teeth_Upper` + `Teeth_Lower` (72 tris each) | 144 | 1 | `Teeth_PBR` |
| `Eyebrows` | 56 | 4 | `Eyebrows_PBR` |
| **Grand Total (All 11 Meshes)** | **13,086** | **≤ 4** | **glTF 2.0 PBR** |

---

## Directory Structure

```text
feminine_model_v2/
├── build_all.py             # Master reproducible Blender CLI build, bake, rig, export & render script
├── verify_glb.py            # Standalone glTF 2.0 (.glb) round-trip integrity verifier
├── feminine_model_v2.blend  # Packed Blender scene (organized collections, studio lighting, 7 pose actions)
├── feminine_model_v2.glb    # Game-engine-ready glTF 2.0 binary (Y-up, embedded PBR textures & skin)
├── lib/
│   ├── proportions.py       # 1.70 m anatomical cross-section & landmark proportion tables
│   ├── math_utils.py        # PCHIP splines, superellipses, quad transitions, Taubin fairing
│   ├── body_mesh.py         # Seamless pure-quad torso, breasts, limbs, 5-finger hands & 5-toe feet
│   ├── head_mesh.py         # Seamless all-quad expressive head, concentric eyes/lips, ears, eyes, lashes, brows, teeth, tongue
│   ├── hair_mesh.py         # Seamless crown-to-cascade stylized hair + sculpted face-framing locks
│   ├── wardrobe_base.py     # Toggleable athletic bralette & briefs with BVH clearance
│   ├── uv_and_sculpt.py     # Clean anatomical UV seams, ~118k-tri high-poly sculpt, Cycles Normal/AO bake & PBR maps
│   ├── rigging.py           # Mixamo + Face Rig Armature, <=4-bone GPU skin weights, pose action library
│   └── render_preview.py    # Cycles studio turnaround, portrait, expression, wireframe & comparison renderer
├── textures/                # Exported PNG PBR maps (2K skin + 1K eye, hair, wardrobe)
└── renders/                 # Verification & showcase render sheets
```

---

## Outliner Collections (`.blend`)

- **`Rig`** — `Armature` (Mixamo `mixamorig:*` + full facial & secondary bone rig)
- **`Character_Body`** — `Body` (watertight seamless body + head + hands + feet)
- **`Face_Features`** — `Eye_L`, `Eye_R`, `Eyelashes`, `Eyebrows`, `Teeth_Upper`, `Teeth_Lower`, `Tongue`
- **`Hair`** — `Hair` (seamless sculpted stylized layered hair)
- **`Wardrobe_Base`** — `Base_Bralette`, `Base_Briefs` *(toggle visibility in Outliner for clothed vs. bare character base)*
- **`Studio`** — 3-point studio lighting & camera *(excluded from `.glb` export)*

---

## Rebuilding & Verifying from Scratch

Requires Blender 4.0+ with `numpy` and `Pillow` available to Blender's Python runtime.

```bash
# Full reproducible build (geometry -> 118k high-poly normal/AO bake -> rig -> .blend -> .glb -> showcase renders)
blender --background --factory-startup --python feminine_model_v2/build_all.py

# Fast build without rendering showcase sheets
blender --background --factory-startup --python feminine_model_v2/build_all.py -- --skip-renders

# Verify exported glTF 2.0 binary (< 16,000 tris, all meshes, rig, <=4 bones/vert, world height)
blender --background --factory-startup --python feminine_model_v2/verify_glb.py
```

---

## Verification Renders (`renders/`)

1. `01_turnaround_clothed.png` — Front, 3/4, Side, Back with Hair & `Wardrobe_Base`
2. `02_turnaround_bare.png` — Bare anatomical turnaround showcasing clean silhouette & baked high-poly normal detail
3. `03_face_closeup.png` — Front, 3/4, Side, and Back hair/portrait close-ups
4. `04_expressions.png` — Facial rig showcase (`Neutral`, `Smile`, `Surprise`, `Angry`, `Blink`)
5. `05_poses_and_wireframe.png` — Full-body deformation tests (`Idle`, `Walk Stride`) + All-Quad Topology Wireframe overlays
6. `06_proportion_compare.png` — Side-by-side silhouette comparison against the original repository model (`lobby_feminine.glb`)
