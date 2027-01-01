# Supporting Information: ATMOS v0.1.1 Schema-Validated Headless Blender Cycles Figure Compiler and Model Context Protocol Engine for Periodic Inorganic Materials

Huiyeol Lee and Joonhee Kang*

*Data Intelligence Lab, Department of Nanoenergy Engineering, Pusan National University, Busan 46241, Republic of Korea*

*E-mail: j.kang@pusan.ac.kr*

---

## SECTION S1. OPTIONAL OPENGL 3.3 COMPANION AND GEOMETRIC PARITY VERIFICATION

### OpenGL 3.3 Viewport Implementation

The optional PySide6 desktop companion (`AtomicGLViewport` in `atmos_studio/qt_gui/gl_viewport.py`) renders atoms and bonds as GPU quadric ray-cast sphere and cylinder impostors^[S1,S2] with `4×` multisample anti-aliasing (`MSAA`) and screen-space edge attenuation inspired by molecular edge-cueing methods.^[S3] To maintain smooth navigation on large supercells, `ViewportScene` caches element and Wyckoff site color tables (`atom_rgb_f32`), packs bond instances in vectorized NumPy via `scipy.spatial.cKDTree` over generated periodic boundary ghost atoms (handling general triclinic cells), and updates GPU vertex buffer objects (`VBOs`) in place through `glBufferSubData` with a `1.25×` growth policy. During mouse drag, translucent depth sorting updates only when the view-direction dot product falls below `0.990`, and Adaptive Drag LOD simplifies bond cylinders whenever `atoms > 20,000` and `bonds > 50,000` simultaneously, restoring full geometry on mouse release.

### Automated 17-Scenario Geometric Parity Suite

Automated tests (`tests/test_viewport_cycles_parity.py`) compare OpenGL 3.3 framebuffer captures against Blender 5.2.3 LTS Cycles renders across 17 geometry, aspect-ratio, and camera-clipping scenarios. Foreground masks are thresholded at `max_rgb(|RGB_GL - RGB_bg|) > 8` for OpenGL (`RGB_bg = (14, 18, 22)` or `(255, 255, 255)`) and `alpha > 12` for Cycles. At `100%` display scaling (`devicePixelRatio = 1.0`), the OpenGL test harness captures a `2×` supersampled framebuffer object and box-filters to the target resolution to match Cycles' 16-sample box pixel filter on `0.06 Å` cell wireframes. Across all 16 non-empty scenarios, silhouette `IoU` spans `0.9733` (`0.97325` unrounded) to `0.9981` (`0.99814` unrounded) and centroid offsets span `0.01` to `0.4001 px`, while `near_clip_03` verifies concordant `0`-pixel near-plane culling (Figure S1, Table S1). All reported decimals in Tables S1 to S4 use standard half-away-from-zero rounding from the raw JSON artifacts.

**Figure S1.** Geometric alignment between the optional OpenGL 3.3 viewport and Blender 5.2.3 LTS Cycles (`paper/figures/fig2_gl_cycles_parity.png`). (a) OpenGL 3.3 and (b) Cycles renders of beveled `MnO6` coordination polyhedra (`IoU = 0.9904`, `err = 0.17 px`). (c) OpenGL 3.3 and (d) Cycles renders of the composite `CO/Pt(111)` scene (`IoU = 0.9897`, `err = 0.20 px`). (e) Silhouette `IoU` and centroid offset across 16 non-empty scenarios plus concordant zero-pixel culling in `near_clip_03` (hollow diamond).

**Table S1. Complete OpenGL 3.3 and Blender 5.2.3 LTS Cycles Geometric Parity Results (`paper/figures/parity_metrics.json`)**

| Test scenario | Resolution (px) | Silhouette `IoU` (gate >= 0.97) | Centroid offset (px, gate <= 1.5) | GL / Cycles foreground px |
|---|---|---|---|---|
| `atoms_ortho_cell` | 320 × 320 | 0.9733 | 0.18 | 7,821 / 7,965 |
| `atoms_bonds_nocell` | 320 × 320 | 0.9908 | 0.09 | 15,771 / 15,644 |
| `atoms_persp_fit` | 320 × 320 | 0.9910 | 0.12 | 4,758 / 4,739 |
| `persp_portrait_auto` | 240 × 400 | 0.9899 | 0.19 | 5,715 / 5,669 |
| `ortho_vertical_landscape` | 400 × 240 | 0.9906 | 0.23 | 5,846 / 5,807 |
| `portrait_tall_ortho` | 200 × 400 | 0.9862 | 0.06 | 3,731 / 3,741 |
| `polyhedra_atoms_on` | 320 × 320 | 0.9904 | 0.17 | 17,644 / 17,733 |
| `polyhedra_noatoms` | 320 × 320 | 0.9818 | 0.40 | 19,644 / 20,009 |
| `vectors_forces` | 320 × 320 | 0.9913 | 0.14 | 24,130 / 23,979 |
| `isosurfaces_noatoms` | 320 × 320 | 0.9979 | 0.01 | 29,106 / 29,098 |
| `co_pt111_composite` | 320 × 320 | 0.9897 | 0.20 | 15,781 / 15,819 |
| `persp_horizontal_portrait` | 240 × 400 | 0.9885 | 0.28 | 4,928 / 4,885 |
| `persp_24mm_square_offaxis` | 320 × 320 | 0.9853 | 0.05 | 24,562 / 24,208 |
| `bicolor_foreshortened_only` | 320 × 320 | 0.9922 | 0.25 | 46,390 / 46,027 |
| `near_clip_03` (0-px cull) | 200 × 200 | 1.0000 (empty) | 0.00 | 0 / 0 |
| `specimen_04_chgdiff_shipped_dof_720` | 720 × 720 | 0.9975 | 0.15 | 131,621 / 131,590 |
| `specimen_05_mlip_forces_720` | 720 × 720 | 0.9981 | 0.05 | 164,113 / 164,026 |

---

## SECTION S2. WORKSTATION SCALING, CYCLES DAEMON, AND CROSS-PACKAGE BENCHMARKS

### Experimental Environment and Protocol

Benchmark suites A, B, and C (`benchmarks/results.json`) were executed on Windows 11 (`Windows-10-10.0.26300-SP0`) with an AMD Ryzen 7 7800X3D CPU, `31.06 GiB` usable RAM (`32 GB` physical), NVIDIA GeForce RTX 5070 Ti GPU (`OpenGL 3.3.0`, Cycles `OPTIX`), Python 3.10.0, NumPy 2.2.6, SciPy 1.15.3, PySide6 6.12.0, ASE 3.29.0, Blender 5.2.3 LTS, and OVITO 3.16.0 (`uv` isolated environment) at commit `6284a49` (`git_dirty = false`). CPU and cold-render passes used `1` warmup and `5` timed repeats, warm daemon tests used `3` sessions (`27` cached orbit views), and dispersions report linear-interpolated interquartile range (`IQR = q75 - q25`).

**Figure S2.** Workstation performance benchmarks (`paper/figures/fig4_benchmarks.png`, `benchmarks/results.json`). (a) CPU scene conversion, bond detection, `ViewportScene` construction, and `BaTiO3` polyhedra extraction with IQR error bars and `N^1.05` fit (`N >= 864`, 5 points). (b) Pure-NumPy Marching Cubes latency on sparse multi-lobe and dense Schwarz-P analytic grids versus the `500 ms` `150^3` criterion. (c) Cycles `OPTIX` latency comparing cold CLI (`n = 5`) against warm daemon startup (`n = 3`) and cached camera orbits (`n = 27`, `15.52×` speedup). (d) Subprocess 10-orbit comparison across ATMOS OpenGL/Cycles, OVITO OpenGL/Tachyon, and ASE 2D `plot_atoms` (`TO` denotes timeout).

### Suite A: Internal Scaling, OpenGL Drag Rate, Polyhedra, and Marching Cubes

Across the five `cKDTree` FCC Cu scales (`864` to `108,000` atoms), `ViewportScene.from_neutral_dict` scales as `N^1.05` (Table S2). In `1280 × 800` OpenGL 3.3 orbit-drag runs (`swapInterval = 0`, `glFinish()`), Adaptive Drag LOD activates above `20,000` atoms and `50,000` bonds, sustaining `415.11 FPS` (`2.41 ms/frame`, `412.54 FPS` with LOD off) on `108,000` Cu atoms (`626,580` bonds) and `856.90 FPS` on a `4×5×2` periodic tiling (`107,160` atoms, `82,160` P–S bonds) of the `Li2S + PxSy` snapshot. Isolated `GL_TIME_ELAPSED` GPU medians (`0.19` to `1.53 ms` with LOD enabled, `0.14` to `1.02 ms` with LOD disabled) indicate that frame pacing is primarily bounded by Qt and driver submission overhead. Pure-NumPy Marching Cubes meshes `150^3` grids in `54.22 ms` (`multi_lobe`) and `186.35 ms` (`schwarz_p`), and `240^3` `schwarz_p` in `665.97 ms` (`586.50 MB` peak Python memory).

**Table S2. Suite A Internal Scaling Medians (`n = 5` Timed Repeats) for Scene Build, OpenGL Orbit Drag, Polyhedra, and Marching Cubes**

| System / grid | Size (`atoms / bonds` or `tris`) | Scene build (`ms`, IQR) | Pack / extract (`ms`, IQR) | Peak Py (`MB`) | Native GL drag (`FPS`, LOD) |
|---|---|---|---|---|---|
| FCC Cu (`1×1×1`) | 108 / 450 | 5.14 (0.64) | 0.08 (0.01) | 0.12 | 1,165.50 (off) |
| FCC Cu (`2×2×2`) | 864 / 4,356 | 1.43 (0.04) | 0.26 (0.00) | 0.98 | 499.50 (off) |
| FCC Cu (`3×3×3`) | 2,916 / 15,606 | 4.68 (0.76) | 1.74 (0.03) | 3.49 | 875.66 (off) |
| FCC Cu (`5×5×5`) | 13,500 / 75,690 | 23.99 (1.05) | 6.36 (0.30) | 16.83 | 458.93 (off) |
| FCC Cu (`6×6×6`) | 23,328 / 132,300 | 45.90 (1.31) | 13.79 (1.60) | 29.41 | 1,440.92 (on) |
| FCC Cu (`10×10×10`) | 108,000 / 626,580 | 213.73 (24.39) | 57.53 (2.86) | 139.25 | 415.11 (on) |
| Li-P-S synthetic (`4×5×2`) | 107,160 / 82,160 | 194.16 (33.11) | 11.01 (0.44) | 27.67 | 856.90 (on) |
| `BaTiO3` polyhedra (`4×4×4`) | 2,560 / 512 poly | 249.31 (97.41) | N/A | 2.88 | N/A |
| `BaTiO3` polyhedra (`6×6×6`) | 8,640 / 1,728 poly | 708.00 (21.03) | N/A | 9.60 | N/A |
| Marching Cubes (`150^3` multi-lobe) | 3.375M vox / 43,216 tris | N/A | 54.22 (3.43) | 105.28 | N/A |
| Marching Cubes (`150^3` Schwarz-P) | 3.375M vox / 334,288 tris | N/A | 186.35 (4.61) | 251.74 | N/A |
| Marching Cubes (`240^3` Schwarz-P) | 13.824M vox / 859,264 tris | N/A | 665.97 (17.46) | 586.50 | N/A |
| `04_co_pt111_chgdiff.cube` (dual) | 40×36×56 / 3,552 tris | 23.06 (1.33, total) | 3.93 (0.27) | 4.73 | N/A |

### Suite B: Persistent Cycles Daemon Reuse

On the composite `CO/Pt(111)` scene (`66` atoms, `64` polyhedra, `66` vectors, `2` isosurfaces, `960 × 720`, `16` `OPTIX` samples), cold CLI rendering takes `3,973.64 ms` per view (`n = 5`, `IQR 179.58 ms`, `3.47 GB` virtual commit). The warm daemon incurs `2,084.90 ms` startup (`n = 3`) and `1,235.35 ms` first BVH build (`3.75 GB` virtual commit in Suite B `blender_cycles.warm_daemon`, vs `4.19 GB` in the separate Suite C `CO/Pt(111)` `warm_10_orbit` sweep, with GPU VRAM not separately instrumented), after which orbits 1 to 9 drop to `256.01 ms` (`IQR 67.36 ms`, `n = 27` pooled across `n = 3` sessions with per-session medians `263.84`, `260.66`, and `250.73 ms`, giving `15.06×` to `15.85×` session-level speedup and `2,000`-resample bootstrap 95% CI `[13.82, 16.78]`, Table S3). Overall 10-view latency improves by `6.66×` in-daemon (`5.49×` timed from an outer subprocess including launch).

**Table S3. Suite B Persistent Cycles Daemon Latency Breakdown (`960 × 720`, `16` `OPTIX` Samples)**

| Stage | Sample count (`n`) | Median (`ms`) | IQR (`ms`) | Relative speedup vs cold CLI |
|---|---|---|---|---|
| Cold CLI single view | 5 | 3,973.64 | 179.58 | 1.00× |
| Warm daemon startup | 3 | 2,084.90 | 80.23 | N/A |
| Warm daemon first view (BVH + render) | 3 | 1,235.35 | 102.55 | 1.20× incl. startup (3,320.25 ms, 3.22× excl. startup) |
| Warm daemon cached orbits 1 to 9 | 27 (3 sessions) | 256.01 | 67.36 | 15.52× (95% CI `[13.82, 16.78]`) |

### Suite C: Cross-Package Outer-Subprocess Comparison

Four experimental conditions qualify Table S4. First, ATMOS Cycles uses RTX 5070 Ti `OPTIX` GPU raytracing (`16` samples, OIDN denoising), whereas OVITO's built-in Tachyon runs on CPU threads. Second, ATMOS Cu runs render up to `626,580` bond cylinders whereas OVITO and ASE Cu scripts render atoms only, and ASE `plot_atoms` outputs 2D projections without 3D polyhedra or isosurfaces (`45 s` cold timeout on `Cu 108k`). Third, `batoms` (2.4.0.1) failed to import inside Blender 5.2.3 LTS (`ModuleNotFoundError: No module named 'batoms.base'`) and POV-Ray (`povray`/`pvengine`) was absent from `PATH`, so neither was benchmarked. Fourth, `CO/Pt(111)` declarative JSONs (`169` lines `style.v1.json` + `18` lines `view.v1.json`) configure PBR materials, three-point lighting, DoF, and dual isosurfaces, whereas minimal OVITO (`11` Python LOC) and ASE (`8` Python LOC) scripts use default lights and flat projections. Render verification checks PNG readability and non-zero pixel variance without asserting perceptual equivalence across renderers.

**Table S4. Suite C Cross-Package Outer-Subprocess Comparison (`960 × 720`, Medians with IQR in Parentheses)**

| Scene (`atoms`) | Metric (`n`) | ATMOS GL (GPU) | OVITO GL (GPU) | ATMOS Cycles (`OPTIX` GPU) | OVITO Tachyon (CPU) | ASE 2D (`plot_atoms`) |
|---|---|---|---|---|---|---|
| `Cu` (`108`) | Cold (`n = 5`, s) | 2.69 (0.09) | **1.20** (0.07) | 3.88 (0.02) | **1.85** (0.21) | 1.48 (0.05) |
| | 10-orbit (`n = 3`, s) | 4.00 (0.04) | **3.10** (0.14) | **6.15** (0.21) | 6.25 (0.15) | 4.38 (0.16) |
| | Orbit 1 to 9 (`n = 27`, ms) | **92.07** (8.64) | 115.47 (64.00) | **167.26** (39.47) | 452.82 (41.34) | 268.88 (61.18) |
| `Cu` (`13,500`) | Cold (`n = 5`, s) | 2.90 (0.11) | **1.19** (0.15) | 4.47 (0.23) | **1.91** (0.01) | 21.80 (0.39) |
| | 10-orbit (`n = 3`, s) | 4.00 (0.03) | **2.60** (0.11) | **7.06** (0.12) | 10.09 (1.02) | TO (>180 s) |
| | Orbit 1 to 9 (`n = 27`, ms) | **82.79** (75.99) | 95.32 (10.72) | **232.19** (121.50) | 802.75 (140.23) | N/A |
| `Cu` (`108,000`) | Cold (`n = 5`, s) | 3.08 (0.10) | **1.43** (0.03) | 6.29 (0.10) | **2.35** (0.03) | TO (>45 s, `n = 1`) |
| | 10-orbit (`n = 3`, s) | 4.55 (0.31) | **2.57** (0.08) | **11.11** (0.33) | 13.46 (1.06) | N/A |
| | Orbit 1 to 9 (`n = 27`, ms) | **70.30** (79.30) | 93.67 (6.85) | **448.36** (111.62) | 1,184.78 (197.68) | N/A |
| `BaTiO3` (`2,560`) | Cold (`n = 5`, s) | 2.55 (0.02) | **1.06** (0.01) | 5.54 (0.03) | **1.86** (0.01) | 4.35 (0.02, 2D) |
| | 10-orbit (`n = 3`, s) | 3.69 (0.01) | **2.05** (0.06) | **9.37** (0.09) | 9.62 (0.17) | 33.52 (0.40, 2D) |
| | Orbit 1 to 9 (`n = 27`, ms) | 75.83 (38.45) | **68.33** (9.64) | **364.08** (35.57) | 822.01 (75.51) | 3,195.06 (49.94, 2D) |
| `CO/Pt(111)` (`66`) | Cold (`n = 5`, s) | 2.32 (0.01) | **1.07** (0.01) | 2.94 (0.06) | **1.46** (0.08) | 1.31 (0.01, 2D) |
| | 10-orbit (`n = 3`, s) | 3.16 (0.02) | **1.92** (0.02) | **5.20** (0.12) | 5.90 (0.11) | 3.36 (0.06, 2D) |
| | Orbit 1 to 9 (`n = 27`, ms) | **49.23** (7.15) | 53.97 (2.59) | **132.59** (9.66) | 444.39 (73.50) | 179.53 (26.79, 2D) |

---

## SECTION S3. COMPLETE 9-TOOL `atmos mcp` CATALOG AND LIVE JSON-RPC 2.0 TRANSCRIPTS

### Nine-Tool MCP Server Surface

Table S5 documents all nine tools exposed by `atmos mcp` (`13,010` compact JSON bytes, `~3,253` approximate tokens).

**Table S5. Complete Nine-Tool `atmos mcp` JSON-RPC 2.0 Surface (`v0.1.1`)**

| Tool | Primary purpose | Headless | Schema / validation behavior |
|---|---|---|---|
| `atmos_look` | 2×2 CPU contact sheet (`Top`, `Side`, `Iso`, `Focus`) + heuristic PBC preflight | Yes | Optional `.style.json`/`.view.json` save (v1.0) |
| `atmos_inspect` | Formula, cell, PBC, heuristic preflight, semantic CN/defect/dimer query, Research Profile | Yes | Read-only JSON summary (`gui_mode` exposed) |
| `atmos_patch` | One-line declarative style, view, project, and `@sel`/element patching | Yes | Closed `Schema v1.0` fail-fast + `difflib` hints |
| `atmos_compose` | Locked-camera multi-panel or Top+Side PNG/PDF composer (Pillow or warm Cycles) | Yes | Filters broken frames via `diagnose_structure` |
| `atmos_render` | Headless Blender Cycles publication PNG compiler with warm worker reuse | Yes | Flag-injection guard + `Schema v1.0` contracts |
| `atmos_validate` | Strict Draft 2020-12 validator for `.style.json`, `.view.json`, `.atmos.json` | Yes | Optional `--strict` SHA-256 source/style check |
| `atmos_edit` | Declarative genesis (`build_slab`, `build_molecule`, `pack`), L1 edits, builders, relax | Yes | Typed `ops: [{kind, params}]` (`wait_approval` opt-in) |
| `atmos_analyze` | Quantitative CN, RDF, a-CNA, MSD, displacement, NEB, geometry, work function | Yes | Deterministic NumPy/ASE JSON output |
| `atmos_gui` | Optional desktop companion lifecycle (`status`, `open`, `focus`, `close`) via `bridge.v2` | Status: Yes | Headless default, unsaved-edit & PID-token guards |

### Live Headless JSON-RPC 2.0 Transcripts

Full machine-readable JSONL transcripts (`paper/mcp_demo_transcripts/session_li2mno3.jsonl` and `session_co_pt111.jsonl`) and metadata (`demo_summary.json`) were recorded directly from unmodified `python -m atmos_studio.cli mcp` (`v0.1.1`) subprocesses launched by `paper/run_mcp_demos.py --repeats 3` inside an isolated temporary `HOME` directory on an idle RTX 5070 Ti (`2.0%` GPU utilization, `945 / 16,303 MiB` VRAM). Only the local repository checkout prefix is replaced with `<REPO_ROOT>` for supplement portability. Tool payloads are otherwise verbatim. Three back-to-back repeats were recorded, and Repeat 3 was selected as the median by combined refined render latency (`2,409.67 ms`, between Repeat 2 at `2,330.99 ms` and Repeat 1 at `2,538.97 ms`).

**Table S6. Step-by-Step Live JSON-RPC 2.0 Execution Log (`demo_summary.json`, Repeat 3 of 3 Median, `2027-01-01T08:25:11Z`)**

| Step | JSON-RPC method / tool | `Li2MnO3` (`C2/m`) latency & outcome | `CO/Pt(111)` (`.cube`) latency & outcome |
|---|---|---|---|
| 1 | `initialize` | `232.31 ms` (`serverInfo.version = "0.1.1"`) | `232.79 ms` (`serverInfo.version = "0.1.1"`) |
| 2 | `notifications/initialized` | Notification (no reply) | Notification (no reply) |
| 3 | `tools/list` | `0.23 ms` (`9` tools returned) | `0.20 ms` (`9` tools returned) |
| 4 | `atmos_gui(action="status")` | `1.73 ms` (`gui_alive = false`, `gui_mode = "headless"`) | `1.46 ms` (`gui_alive = false`, `gui_mode = "headless"`) |
| 5 | `atmos_inspect(check=True, include_semantics=True, query=...)` | `582.89 ms` (`Li336Mn234O798`, `1,368` atoms, `mode_cn = 6`, `0` O–O dimers, `234` Mn) | `350.39 ms` (`C1O1Pt64`, `66` atoms, `adsorbate = [64, 65]`, `status = "ok"`) |
| 6 | `atmos_render` (baseline, `default`, `48` spp) | `2,691.17 ms` (cold Cycles boot + render) | `2,734.62 ms` (cold Cycles boot + render) |
| 7 | `atmos_patch` (deliberate invalid probe) | `1.99 ms` (`isError = true`, fuzzy hint `'polyhedra.bevel_width'`) | `1.71 ms` (`isError = true`, `isovalue must be non-zero`) |
| 8 | `atmos_patch` (valid declarative refinement) | `6.75 ms` (`45` fields written, style SHA `92b7a9d9`, view SHA `3e2784b8`) | `6.43 ms` (`42` fields written, style SHA `bf3be96e`, view SHA `09839bf4`) |
| 9 | `atmos_validate(strict=True)` | `5.93 ms` (`ok = true` on style + view) | `5.88 ms` (`ok = true` on style + view) |
| 10 | `atmos_render` (refined, warm Cycles reuse) | `1,651.65 ms` (`96` spp, `1.63×` faster than cold `48`-spp baseline) | `758.02 ms` (`64` spp, `3.61×` faster than cold `48`-spp baseline) |

**Table S7. All Three Back-to-Back Clean-GPU Repeats (`paper/mcp_demo_transcripts/demo_summary.json`, RTX 5070 Ti `OPTIX`, `2.0%` Preflight GPU Util)**

| Repeat | `Li2MnO3` inspect / baseline / warm (`ms`) | `CO/Pt(111)` inspect / baseline / warm (`ms`) | Combined refined warm total (`ms`) | Selection |
|---|---|---|---|---|
| 1 | `3,155.47` / `8,037.23` / `1,745.78` | `359.15` / `2,731.58` / `793.19` | `2,538.97` | Cold OS disk/shader cache |
| 2 | `589.77` / `2,731.25` / `1,586.69` | `359.58` / `2,721.07` / `744.30` | `2,330.99` | Fastest |
| **3** | **`582.89` / `2,691.17` / `1,651.65`** | **`350.39` / `2,734.62` / `758.02`** | **`2,409.67`** | **Selected median (Table 2, Fig. 3)** |

Key verbatim JSON-RPC tool-call exchanges (redacted only at `<REPO_ROOT>`):

```json
// Session 1 (Li2MnO3) Step 7: Fail-fast typo rejection (1.99 ms)
{"request":{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"atmos_patch","arguments":{"patches":"polyhedra.bevel_wdith=0.032","style_path":"paper/mcp_demo_transcripts/artifacts/li2mno3_refined.style.json"}}},"response":{"jsonrpc":"2.0","id":6,"result":{"isError":true,"content":[{"type":"text","text":"PatchError: Unknown key 'polyhedra.bevel_wdith' in 'polyhedra.bevel_wdith=0.032' (did you mean 'polyhedra.bevel_width'?)."}]}}}

// Session 1 (Li2MnO3) Step 9: Strict Schema v1.0 validation gate (5.93 ms)
{"request":{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"atmos_validate","arguments":{"paths":["paper/mcp_demo_transcripts/artifacts/li2mno3_refined.style.json","paper/mcp_demo_transcripts/artifacts/li2mno3_refined.view.json"],"strict":true}}},"response":{"jsonrpc":"2.0","id":8,"result":{"content":[{"type":"text","text":"{\"ok\":true,\"results\":[{\"path\":\"<REPO_ROOT>\\\\paper\\\\mcp_demo_transcripts\\\\artifacts\\\\li2mno3_refined.style.json\",\"ok\":true},{\"path\":\"<REPO_ROOT>\\\\paper\\\\mcp_demo_transcripts\\\\artifacts\\\\li2mno3_refined.view.json\",\"ok\":true}]}"}],"isError":false}}}

// Session 2 (CO/Pt(111)) Step 7: Fail-fast physical threshold guard (1.71 ms)
{"request":{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"atmos_patch","arguments":{"patches":"isosurfaces.isovalue=0.0","style_path":"paper/mcp_demo_transcripts/artifacts/co_pt111_refined.style.json"}}},"response":{"jsonrpc":"2.0","id":6,"result":{"isError":true,"content":[{"type":"text","text":"PatchError: Patched style failed v1.0 validation: isosurfaces.isovalue: isovalue must be non-zero."}]}}}

// Session 2 (CO/Pt(111)) Step 10: Warm Cycles compilation (758.02 ms, 64 spp)
{"request":{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"atmos_render","arguments":{"path":"examples/dilab_specimens/04_co_pt111_chgdiff/04_co_pt111_chgdiff.cube","out":"paper/mcp_demo_transcripts/artifacts/co_pt111_after.png","style":"paper/mcp_demo_transcripts/artifacts/co_pt111_refined.style.json","view":"paper/mcp_demo_transcripts/artifacts/co_pt111_refined.view.json","samples":64,"resolution":[900,900],"background":"white"}}},"response":{"jsonrpc":"2.0","id":9,"result":{"content":[{"type":"text","text":"{\"status\":\"ok\",\"output\":\"<REPO_ROOT>\\\\paper\\\\mcp_demo_transcripts\\\\artifacts\\\\co_pt111_after.png\",\"elapsed_ms\":757.15}"}],"isError":false}}}
```

---

## SECTION S4. EXCLUSION NOTE ON ARCHIVED SYNTHETIC AGENT BENCHMARK

The repository retains an earlier exploratory benchmark (`benchmarks/agent_eval/`) that evaluated LLM prompting over 12 synthetic defect fixtures (`Track A`) and 4 figure-synthesis prompts (`Track B`). During pre-submission auditing, we withdrew `Track A` from quantitative manuscript claims because its ground-truth labels shared the same heuristic rules as `diagnose_structure()` (introducing circularity) and its harness called `run_look()` directly rather than exercising a live `atmos mcp` server. A transparency notice is preserved in `benchmarks/agent_eval/README.md`, and the main manuscript instead reports the reproducible live stdio `atmos mcp` compilation workflows in Section S3.

---

## SUPPORTING INFORMATION REFERENCES

(S1) Sigg, C.; Weyrich, T.; Botsch, M.; Groß, M. H. GPU-Based Ray-Casting of Quadratic Surfaces. In *Eurographics Symposium on Point-Based Graphics*; Eurographics Association: Aire-la-Ville, Switzerland, **2006**; pp 59–65. DOI: 10.2312/SPBG/SPBG06/059-065.

(S2) Mara, M.; McGuire, M. 2D Polyhedral Bounds of a Clipped, Perspective-Projected 3D Sphere. *J. Comput. Graph. Tech.* **2013**, *2* (2), 70–83. http://jcgt.org/published/0002/02/05/.

(S3) Tarini, M.; Cignoni, P.; Montani, C. Ambient Occlusion and Edge Cueing for Enhancing Real Time Molecular Visualization. *IEEE Trans. Vis. Comput. Graph.* **2006**, *12* (5), 1237–1244. DOI: 10.1109/TVCG.2006.115.
