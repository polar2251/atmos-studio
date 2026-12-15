# ATMOS Studio: Synchronized OpenGL 3.3 and Blender Cycles Visualization with Schema-Validated Scenes for Atomistic and Volumetric Data

Huiyeol Lee and Joonhee Kang*

*Data Intelligence Lab, Department of Nanoenergy Engineering, Pusan National University, Busan 46241, Republic of Korea*

*E-mail: j.kang@pusan.ac.kr*

**ABSTRACT:** Computational chemistry and materials modeling routinely require interactive inspection of large atomistic trajectories alongside path-traced rendering of coordination polyhedra, volumetric electron density differences, and per-atom force vectors. Interactive OpenGL viewers and offline raytracing scripts typically operate as separate tools, causing camera framing drift, unvalidated style parameters, and package breakages inside bundled renderer Python runtimes. ATMOS Studio v1.0.0 is an open-source workspace (MIT License, with Blender-runtime modules dual-licensed MIT or GPL-3.0-or-later) that couples a PySide6 and OpenGL 3.3 viewport with a persistent headless Blender Cycles daemon on Windows 10/11 and macOS, alongside a zero-Qt headless Python package verified on Linux CI. Style and camera configurations conform to closed `style.v1` and `view.v1` JSON schemas enforced by a dependency-free fail-fast validator (`atmos validate`). Per-atom arrow generation and vectorized Lorensen-Cline Marching Cubes run in pure NumPy, executing without `ase`, `PySide6`, or `scikit-image` inside Blender 5.2.3 LTS. Across 16 non-empty parity scenarios, OpenGL 3.3 and Cycles match geometrically with silhouette intersection-over-union (`IoU`) from 0.9732 to 0.9981 and centroid offsets of 0.01 to 0.40 px (0.4001 px maximum), plus concordant zero-pixel near-plane culling in a 17th clip test. Under a hash-locked workstation benchmark, ATMOS sustains 415.11 FPS during orbit drag of 108,000 Cu atoms (626,580 bonds), meshes 150^3 grids in 54.22 to 186.35 ms, and speeds sequential Cycles camera orbits by 15.52× (256.01 ms vs 3,973.64 ms cold CLI, 15.06× to 15.85× across n = 3 sessions). To support automated agentic workflows without commercial GUI dependencies, ATMOS adds headless `atmos look --auto --check` 2×2 physics-annotated contact sheets (104.42 ms median), a zero-dependency `atmos mcp` server exposing six declarative tools (`3,626` bytes, `~906` schema tokens, including one-line `atmos_patch` with fuzzy typo recovery, semantic coordination-number and defect queries in `atmos_inspect`, and locked-camera multi-panel figure composition in `atmos_compose`), and an AI-led Studio Agent panel without viewport overlay clutter (proactive local Structure Findings, interactive Guide Me proposal cards, side-by-side Reference Figure style cloning, bounded 3-round Auto-Director visual self-critique with single-step Undo, capped Research Profile memory with local preference learning, and bidirectional `@sel` plus `atmos watch` synchronization). In a pre-registered 144-trial agent benchmark, pairing `gemini-3.1-flash-lite` with the ATMOS visual loop raises structural defect detection F1 from `0.500` (imperative docs plus raw PNG) to `1.000` with `0.0%` clean false positives while reducing measured API tokens by `3.06×` (`3,131` vs `9,591`), and cuts publication-figure synthesis tokens by `2.47×` (`3,242` vs `7,997`) at `4/4` pass rate. Key limitations include single-workstation benchmarking, Windows and macOS desktop GUI CI scoping (with Linux CI covering headless CLI and MCP workflows), silhouette and centroid parity verification (excluding photometric shading), and partial frontier-model quota truncation in the agent benchmark.

---

## INTRODUCTION

In computational chemistry and materials science, atomic structures are commonly analyzed interactively in real-time viewers and then re-rendered in offline raytracers for manuscript figures. Scripting libraries such as the Atomic Simulation Environment (ASE)^[1] and `pymatgen`^[2] handle structure manipulation and output parsing for density functional theory (DFT) and machine-learning interatomic potentials (MLIPs). Interactive desktop viewers including VESTA 3,^[3] OVITO,^[4] Avogadro,^[5] VMD,^[6] UCSF ChimeraX,^[7] Jmol,^[8] and PyMOL^[9] provide hardware-accelerated exploration of crystals, volumetric grids, and trajectories, while path-traced rendering frequently relies on Blender Cycles^[10] via add-ons such as MolecularNodes^[11] and Beautiful Atoms (`batoms`).^[12]

Separating interactive exploration from offline path tracing introduces three practical difficulties. First, orthographic scale, perspective focal length, and depth-of-field offsets can diverge when viewpoints are recreated manually across programs. Second, imperative Python rendering scripts often mix geometry extraction, camera coordinates, and material parameters without schema checks, making saved presets brittle across edits. Third, embedded Python interpreters inside renderers such as Blender (Python 3.13.13 in Blender 5.2.3 LTS) exclude `ase`, `PySide6`, and `scikit-image`. Although packages can be installed via `pip` into Blender's user environment, compiled dependencies remain vulnerable to interpreter upgrades, as observed when PyPI `batoms` (2.4.0.1) fails to import under Blender 5.2.3 LTS.

ATMOS Studio v1.0.0 (`atmos-studio`) addresses these problems by coupling a PySide6 and OpenGL 3.3 viewport to a persistent headless Blender Cycles daemon through closed `style.v1` and `view.v1` JSON schemas, with pure-NumPy^[13] vector and Marching Cubes kernels that run identically in system Python and inside Blender's bundled Python on Windows 10/11 and macOS. As autonomous coding agents increasingly inspect DFT and MLIP structures through the Model Context Protocol (`MCP`),^[14] existing integrations such as `ovito-mcp`^[15] connect agents to a commercial OVITO Pro GUI session backed by a ~180 MB local documentation index and imperative Python script generation with raw screenshots. ATMOS implements a complementary open-source alternative: headless `atmos look --auto --check` contact sheets with deterministic periodic boundary condition (`PBC`) physics overlays and a zero-dependency `atmos mcp` stdio server driven by compact declarative schemas. Table 1 compares ATMOS v1.0.0 capabilities against widely used atomistic and Blender-based visualization tools.

**Table 1. Feature Comparison of ATMOS Studio v1.0.0 Against Established Atomistic Visualization Packages**

| Tool | Interactive GPU | Path tracing | Viewport-raytracer parity | Validated schema | `.cube` / `CHGCAR` | 3D vectors | Coord. polyhedra | Headless CLI | Agent / MCP | License |
|---|---|---|---|---|---|---|---|---|---|---|
| ATMOS v1.0.0 | OpenGL 3.3 | Blender Cycles (GPU/CPU) | Tested (`IoU >= 0.97`) | Closed JSON v1.0 (`atmos validate`) | Yes (pure NumPy) | Yes (GL + Cycles) | Yes (beveled + edges) | Yes (`atmos`) | Headless `atmos mcp` + `atmos look` (MIT) | MIT / MIT or GPL-3.0 |
| VESTA 3^[3] | OpenGL | External POV-Ray export | Manual export | Session `.vesta` (unvalidated) | Yes | Yes | Yes | Limited | None | Freeware (closed source) |
| OVITO^[4] | OpenGL | Tachyon (CPU) / OSPRay | Integrated viewport camera | Python API state | Grids / voxel meshes | Yes | Coordination / Voronoi | Yes (Python) | `ovito-mcp`^[15] (Pro GUI + 180 MB RAG) | GPL-3.0 (Basic) / Commercial (Pro) |
| VMD^[6] | OpenGL | Tachyon / TachyonL-OptiX | Integrated camera matrix | Tcl / Python state scripts | Yes | Velocity / custom arrows | No native crystal polyhedra | Yes (`-dispdev text`) | None | UIUC Open-Source |
| ChimeraX^[7] | OpenGL | Built-in / external | Integrated camera | `.cxc` command scripts | `.cube` / MRC / DX | Arrows via BILD | Molecular focus | Yes (`--nogui`) | None | Academic free / Commercial |
| MolecularNodes^[11] | Blender Viewport | Blender Cycles / EEVEE | Native Blender camera | Blender node trees | MRC / density grids | Attribute-driven (GN) | Geometry Nodes custom | Blender `--background` | None | GPL-3.0 |
| `batoms`^[12] | Blender Viewport | Blender Cycles / EEVEE | Native Blender camera | Python / Blender properties | `.cube` / `CHGCAR` | Vector properties | Yes (Blender mesh) | Blender `--background` | None | GPL-3.0 |

## ARCHITECTURE AND IMPLEMENTATION

### Four-Stage Pipeline and Blender Python Independence

Figure 1 outlines the four-stage ATMOS v1.0.0 pipeline. In Stage 1, `atmos_studio/convert.py` loads structures and trajectories via ASE (`CIF`, `POSCAR`/`CONTCAR`, `EXTXYZ`, `LAMMPS` data) alongside Gaussian `.cube` and VASP volumetric files (`CHGCAR`, `AECCAR*`, `LOCPOT`, `ELFCAR`). In Stage 2, dependency-light modules in `atmos_studio/core/` (`schema.py`, `vectors.py`, `isosurface.py`, `measurements.py`, `preview_worker.py`, `history.py`, and `agent_client.py`) serialize validated `style.v1` and `view.v1` contracts and a neutral scene representation without importing `ase`, `PySide6`, or `scikit-image`. In Stage 3, `ViewportScene` (`viewport3d.py`) and `AtomicGLViewport` (`qt_gui/gl_viewport.py`) synchronize with `scene_builder.py` inside Blender 4.x/5.x Cycles (`Principled BSDF`, three-point studio lighting, `AgX` tone mapping, and physical depth of field [`DoF`]) via a persistent inter-process communication (IPC) daemon (`--preview-server`). In Stage 4, users drive identical scenes from the desktop GUI, the `atmos` command-line interface (`CLI`), the Blender N-panel add-on, or an optional Studio Agent sharing `SKILL.md`. Because all math in `atmos_studio/core/` and `scene_builder.py` relies solely on the Python standard library and NumPy, Blender's embedded Python executes schema validation, arrow generation, and isosurface meshing without external package installation.

**Figure 1.** ATMOS Studio v1.0.0 four-stage architecture connecting ASE structure parsing and pure-NumPy volumetric extraction (Stage 1) through closed `style.v1`/`view.v1` JSON contracts and neutral scene representation (Stage 2) to synchronized OpenGL 3.3 and Blender 5.2.3 LTS Cycles engines (Stage 3) across desktop GUI, headless CLI, Blender add-on, and Studio Agent interfaces (Stage 4).

### OpenGL 3.3 Viewport Optimization and Geometric Parity

`AtomicGLViewport` renders atoms and bonds as GPU quadric ray-cast sphere and cylinder impostors^[16,17] with `4×` multisample anti-aliasing (`MSAA`) and screen-space normal/ambient-style edge attenuation inspired by molecular edge-cueing methods.^[18] To sustain interactive frame rates on large supercells of atoms and bonds, `ViewportScene` caches element and Wyckoff site color tables (`atom_rgb_f32`), packs bond instances in vectorized NumPy using a `scipy.spatial.cKDTree`^[19] neighbor search (with a pure-NumPy sparse `searchsorted` cell-list fallback when SciPy is absent inside Blender), and tracks monotonic `_radii_ver` and `_colors_ver` counters. Periodic boundary bonds are resolved over Cartesian coordinates using generated boundary ghost atoms, accommodating general triclinic cells where orthogonal-only `cKDTree(..., boxsize=...)` is inapplicable.

On the GPU side, `AtomicGLViewport` tracks granular `mark_dirty(atoms, bonds, lines, poly, glows)` flags and updates vertex buffer objects (VBOs) in place via `glBufferSubData` with a `1.25×` capacity growth policy. During mouse drag, translucent depth sorting updates only when the view-direction dot product drops below `0.990`, and an adaptive level-of-detail (`LOD`) mode simplifies bond cylinders whenever `atoms > 20,000` and `bonds > 50,000` simultaneously, restoring exact sorting and full cylinders upon mouse release.

Geometric parity between OpenGL 3.3 and Cycles is enforced in shared bounding and projection math. Both `ViewportScene._framing_points()` and `scene_builder.compute_framing_points()` compute identical world-space bounds across atoms, polyhedra, and volumetric meshes even when atomic spheres are hidden (`show_atoms=false`), synchronize `sensor_fit` (`AUTO`, `HORIZONTAL`, `VERTICAL`) mappings for `ORTHO` and `PERSP` cameras, and align `dof_focus_offset` along the camera axis. For automated verification at `100%` display scaling (`devicePixelRatio = 1.0`), the test harness captures a `2×` supersampled framebuffer object (`FBO`) and box-filters to the target size to match Cycles' 16-sample box pixel filter on `0.06 Å` cell wireframes.

### Strict Declarative Schema v1.0 and Validation

Scene appearance and camera viewpoints are stored as JSON documents pinned to `"schema_version": "1.0"` and `"additionalProperties": false` in `style.v1.schema.json` and `view.v1.schema.json`. The validator in `atmos_studio/core/schema.py` implements the Draft 2020-12 keyword subset required by both schemas using Python stdlib only and raises `SchemaValidationError` on unrecognized keys (with fuzzy typo suggestions), wrong types, malformed `#RRGGBB` colors, or physically invalid parameters such as negative radii, opacities outside `[0, 1]`, refractive indices below `1.0`, or zero isovalues (explicitly excluding zero-level contours to avoid degenerate surfaces). Legacy `v0.1` presets upgrade explicitly via `upgrade_legacy_dict()`, and `atmos validate --strict` gates headless pipelines.

### Per-Atom 3D Vectors and Volumetric Isosurfaces

`atmos_studio/core/vectors.py` constructs per-atom arrows from `forces`, `momenta`, `magmoms` (promoting 1D scalar moments to `[0, 0, m]` along `+Z`), `displacement`, and custom arrays while preserving vector orientations and magnitudes across supercell `repeat` and `crop_z` slicing. Cylindrical shafts and conical heads share exact dimensions across OpenGL and Cycles, supporting `tail` and `center` anchors, `min_norm` and `max_len` bounds, eight length normalization modes (`none`, `raw`, `unit`, `log`, `sqrt`, `median`, `max`, `percentile`), and five colormaps (`teal_burgundy`, `viridis`, `coolwarm`, `plasma`, `cividis`).

`atmos_studio/core/isosurface.py` implements pure-NumPy vectorized Lorensen-Cline Marching Cubes^[20] using the standard 256-entry edge and triangle lookup tables, linear edge interpolation, area-weighted vertex normals, and triclinic fractional-to-Cartesian coordinate and inverse-transpose normal transforms. By default (`_default_normalize_volume`), VASP `CHGCAR` and `AECCAR*` grids^[21] are divided by the unit cell volume `V_cell` to yield `e Å^-3`, whereas `LOCPOT` (`eV`) and `ELFCAR` (dimensionless) remain unscaled, and Gaussian `.cube` files remain in `e bohr^-3`. Because `1 e bohr^-3 = 6.748 e Å^-3`, users transferring `.style.json` thresholds between `.cube` and `CHGCAR` inputs must scale `isovalue` accordingly. Periodic wrapping is enabled automatically for `castep2cube` headers and VASP grids, while generic `.cube` files default to non-periodic grid bounds. Extracted triangle meshes (`vertices`, `normals`, `faces`) are transferred between processes in place of raw 3D arrays to keep IPC payloads compact, rendering two-sided translucent meshes in OpenGL and `Principled BSDF` surfaces with `Transparent Shadow` (`#2B8C9E` positive, `#A63A50` negative defaults) in Cycles. Note that classic 256-case lookup tables can exhibit face-ambiguity cracks on saddle voxels compared with Lewiner MC33 triangulations.

### Declarative Agent Visual-Loop and Zero-Dependency MCP Server

Four modules extend ATMOS for headless LLM and coding-agent workflows without requiring a running GUI or external documentation vector database. First, `atmos_studio/core/diagnostics.py` runs deterministic PBC-aware minimum-image geometry checks across triclinic cells (`27` periodic images) and reports structured defect flags: `CLASH` (`d < 0.65 × (r_cov,i + r_cov,j)`), `VACUUM_THIN` (periodic slab vacuum gap below `10.0 Å`), `WRAP_SPLIT` (bonded molecule split across a periodic boundary), `FLOATING_ATOM` (isolated atom nearest neighbor beyond `3.5 Å`), `ADSORBATE_BURIED` (non-metal adsorbate embedded inside a metal slab), and `FORCE_SPIKE` (`||F|| > 5.0 eV/Å`), plus cell and coordinate validity checks (`CELL_DEGENERATE`, `CELL_DISTORTED`, `NON_FINITE_COORD`) and a domain classification (`slab_adsorbate`, `slab`, `oxide_crystal`, `bulk_crystal`, `molecule`, or `volumetric`).

Second, `atmos_studio/core/look.py` implements `atmos look --auto --check`, rendering a headless `768 × 768 px` 2×2 contact sheet (`Top`, `Side`, `Isometric`, and `Auto-Focus` panels) via the CPU PIL renderer with `ViewportScene.project_point_px` overlays: burgundy rings on atomic clashes, slate-blue vertical vacuum brackets on the `Side` panel, teal focus pins on active adsorbates or defect sites, and a compact ~120-token JSON diagnostics summary. Passing `--sync-gui` or running `atmos watch <path> --check` writes an atomic `~/.atmos/live_sync.json` pointer that an opt-in `750 ms` `QTimer` in the open desktop studio follows for live human-in-the-loop viewing.

Third, `atmos_studio/core/patch.py` implements a stdlib-only declarative one-line patch engine (`atmos patch` and `atmos_patch`) supporting dotted schema keys (`bonds.radius=0.14`), view camera overrides (`view.preset=iso`), and element or selection selectors (`atom[Pt].color=#475569`, `@sel.style=ball-and-stick`) with strict v1.0 schema validation and single-line `difflib` fuzzy correction suggestions on typoed keys, enums, or tool arguments.

Fourth, `atmos_studio/mcp_server.py` exposes a zero-dependency JSON-RPC 2.0 `MCP`^[14] stdio server (`atmos mcp` / `atmos-mcp`, configurable via `atmos install-mcp`) with six declarative tools (`atmos_look`, `atmos_inspect`, `atmos_patch`, `atmos_compose`, `atmos_render`, and `atmos_validate`) whose combined JSON tool schema occupies `3,626` bytes (`~906` tokens). `atmos_inspect` optionally evaluates boolean PBC semantic atom queries (`atmos_studio/core/semantic_query.py`, supporting coordination numbers `cn<6`, `defect`, `top_layers`, `adsorbate`, `force>`, `magmom>`, and spatial `within(subquery, r)`), returns proactive structure findings, and reads the user's Research Profile (`atmos_studio/core/profile.py`). `atmos_compose` (`atmos compose`, `atmos_studio/core/composer.py`) scans folders or multi-frame trajectories, filters clashing or broken frames via `diagnose_structure`, selects informative key frames, locks one shared camera quaternion and orthographic scale across all panels, and stitches `(a)` through `(d)` 300 DPI PNG or PDF figures headlessly without Blender. All CLI arguments passed through `atmos_render` are validated against flag-injection rules before subprocess dispatch, and core `pyproject.toml` dependencies exclude `PySide6` and `PyOpenGL` (moved to optional `[gui]`/`[qt]` extras) so `pip install atmos-studio` runs headlessly on Linux HPC nodes (verified on `ubuntu-latest` CI in `55 s`). Alongside the server, the agent prompt skill (`skills/atmos/SKILL.md`) was distilled from `19,669` bytes (archived in `REFERENCE.md`) to under `5,120` UTF-8 bytes (`5,072` bytes) so coding agents keep structural inspection, semantic selection, composition, and rendering within a single lightweight context budget.

### Desktop Workspace, AI-Led Studio Director, and Research Profile Memory

The PySide6 desktop studio supports four top-bar modes (`View`, `Lighting`, `Selection`, `Agent`), a `Render` panel via the right-side split button, collapsible parameter accordions, six built-in showcase specimens, a draggable right-click `Favorites` toolbar, an `AtomContextPopover` for per-atom styling and point-light emitters, a `Ctrl+K` Command Palette, and `Auto`/`Dynamic`/`Fixed` trajectory rebonding. Rather than obstructing the 3D canvas with floating overlays, all AI-led interaction lives cleanly inside the right-side `Agent` tab, a structured `Research Profile & AI Memory` modal dialog, the CLI, and MCP (`atmos_studio/core/semantic_query.py`, `atmos_studio/core/profile.py`, `atmos_studio/core/director.py`, and `atmos_studio/core/spatial.py`). Loading a structure runs local PBC coordination-number, surface-layer, adsorbate, and force-spike analysis in under `50 ms` (zero LLM tokens) to populate clickable `Structure Findings` spotlight chips inside the `Agent` tab. Clicking `Guide Me` launches interactive `Grill-Me` proposal cards (`★ Recommended` with one-click `Accept Recommended`, plus dynamic AI-emitted `propose_choices` cards) tailored to the structure and the user's preferences. Users can attach or paste (`Ctrl+V`) a target Reference Figure so ATMOS stitches a side-by-side `[TARGET REFERENCE FIGURE | CURRENT ATMOS RENDER]` comparison image for vision-capable backends, and an optional `Auto-Director` loop inspects the updated viewport and PBC diagnostics for up to three bounded refinement rounds committed as a single `Ctrl+Z` undo step. A structured `Profile` form (`atmos profile`) stores research topic, target journal, default backdrop/palette/language, style notes, and standing instructions strictly capped at `<= 650` injected prompt characters, alongside local preference counters learned from `Guide Me`, `Keep`, `Undo Turn`, and render exports (with one-click `Reset Learned`). Silent `atmos watch` polling (`750 ms` `QTimer`, toggleable in the `...` menu) and reverse spatial feedback (`~/.atmos/spatial_selection.json`, automatic `Agent` tab `@sel` chip, and concise `Copy @sel` / `Ask AI` popover actions) link direct 3D selection to both embedded and external MCP agents. Scene, style, patch, compose, profile, watch, validation, batch-folder, dual-view, and render operations execute headlessly via `atmos` CLI commands. All local visualization, semantic queries, multi-panel composition, CLI, schema validation, and Cycles rendering workflows function independently without any cloud LLM API, whereas invoking the optional Studio Agent transmits user prompts and scene summaries to the selected provider and yields non-deterministic edits.

## RESULTS AND DISCUSSION

### Geometric Parity Between OpenGL 3.3 and Cycles

Automated tests (`tests/test_viewport_cycles_parity.py`) verify silhouette overlap (`IoU`) and centroid offset across 17 geometry and camera scenarios. Foreground silhouettes are thresholded at `max_rgb(|RGB_GL - RGB_bg|) > 8` for OpenGL (`RGB_bg = (14, 18, 22)` or `(255, 255, 255)`) and `alpha > 12` for Cycles. Figure 2 presents OpenGL 3.3 and Blender 5.2.3 Cycles renders alongside the full 17-case distribution, and Table 2 lists every scenario from the live verification run (`paper/figures/parity_metrics.json`). Note that `IoU` and centroid offset quantify geometric framing and projection alignment only, whereas OpenGL Blinn-Phong and Cycles path-traced materials differ visibly in Figure 2a,b.

**Figure 2.** Geometric alignment between OpenGL 3.3 and Blender 5.2.3 Cycles. (a) OpenGL 3.3 and (b) Cycles renders of `MnO6` coordination polyhedra with beveled edges and internal center bonds (`IoU = 0.9904`, `err = 0.17 px`). (c) OpenGL 3.3 and (d) Cycles renders of the composite `CO/Pt(111)` scene combining atoms, surface-split bicolor bonds, periodic cell, 3D force vectors, and dual volumetric isosurfaces (`IoU = 0.9897`, `err = 0.20 px`). (e) Silhouette `IoU` and centroid offset across 16 non-empty scenarios (`IoU = 0.9732` to `0.9981`, centroid error `0.01` to `0.40 px`) plus concordant zero-pixel near-plane culling in `near_clip_03` (hollow diamond).

**Table 2. Complete OpenGL 3.3 and Blender 5.2.3 Cycles Geometric Parity Results Across All 17 Test Scenarios**

| Test scenario | Resolution (px) | Silhouette `IoU` (gate >= 0.97) | Centroid offset (px, gate <= 1.5) | GL / Cycles foreground px |
|---|---|---|---|---|
| `atoms_ortho_cell` | 320 × 320 | 0.9732 | 0.18 | 7,821 / 7,965 |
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
| `persp_horizontal_portrait` | 240 × 400 | 0.9884 | 0.28 | 4,928 / 4,885 |
| `persp_24mm_square_offaxis` | 320 × 320 | 0.9853 | 0.05 | 24,562 / 24,208 |
| `bicolor_foreshortened_only` | 320 × 320 | 0.9922 | 0.25 | 46,390 / 46,027 |
| `near_clip_03` (0-px cull) | 200 × 200 | 1.0000 (empty) | 0.00 | 0 / 0 |
| `specimen_04_chgdiff_shipped_dof_720` | 720 × 720 | 0.9975 | 0.15 | 131,621 / 131,590 |
| `specimen_05_mlip_forces_720` | 720 × 720 | 0.9981 | 0.05 | 164,113 / 164,026 |

Across the 16 non-empty scenarios, silhouette `IoU` spans `0.97325` (`0.9732` rounded, varying up to `0.9735` across OpenGL driver runs due to sub-pixel boundary rasterization on `0.06 Å` wireframe edges) to `0.99814`, and centroid offsets span `0.01` to `0.4001 px`. In `near_clip_03`, an atom positioned at `z = 0.30` ahead of `clip_start = 0.50` is culled to `0` foreground pixels in both engines. Because `atoms_ortho_cell` relies on `2×` supersampled capture when `devicePixelRatio = 1.0` (`IoU` drops to `0.9562` without `2×` supersampling at `100%` Windows scaling), all 16 non-empty parity results confirm geometric alignment of framing, perspective distortion, and projected scene bounds up to `720 px`.

### Scientific Case Studies

Figure 3 shows four Cycles renders generated directly from schema-validated `.style.json` and `.view.json` pairs in `examples/dilab_specimens/`. Panel (a) depicts monoclinic `Li2MnO3` (`C2/m`)^[22] using Cordero covalent radii^[23] to define beveled `MnO6` coordination octahedra with metallic edges, Wyckoff site-differentiated `Li` colors (`Li_4h`, `Li_2c`, `Li_2b`), and `PERSP` DoF. Panel (b) renders `CO` adsorbed on a flat `(4×4)` four-layer `Pt(111)` slab using space-filling Pt radii (`1.38 Å`, matching Pt covalent/metallic scale alongside ball-and-stick `C = 0.40 Å` and `O = 0.38 Å` rather than Bondi main-group/transition-metal vdW tables^[24–26]), dual `±0.015 e bohr^-3` Marching Cubes charge-density difference lobes (`#2B8C9E` accumulation and `#A63A50` depletion), `Transparent Shadow`, and an `f/4.0` aperture focused on the adsorbate. Panel (c) overlays MLIP per-atom relaxation forces on `CO/Pt(111)` using `teal_burgundy` magnitude-mapped arrows with `tail` anchors, where fixed bottom slab layers carry no arrows because constrained atoms report zero force. Panel (d) renders a planar `Co-N4` graphene single-atom catalyst^[27] with a Co point light, radial optical halo, and surface-split bicolor bonds. Two additional built-in specimens, a disordered `Li2S + PxSy` MLIP synthesis snapshot^[28] and a five-frame `O/Ag(111)` nudged elastic band (`NEB`) trajectory, ship inside `Built-in Examples`.

**Figure 3.** Cycles renders generated directly from schema-validated ATMOS v1.0.0 specimens (`atmos render`, 1200 × 1200 px). (a) Monoclinic `Li2MnO3` (`C2/m`) with Wyckoff site colors and beveled `MnO6` polyhedra. (b) `CO/Pt(111)` differential charge density (`±0.015 e bohr^-3`) with dual translucent Marching Cubes lobes, `Transparent Shadow`, and `f/4.0` DoF. (c) `CO/Pt(111)` MLIP per-atom force arrows mapped with the `teal_burgundy` colormap (`tail` anchor). (d) Planar `Co-N4` graphene single-atom catalyst with a Co point light, radial halo, and surface-split bicolor bonds.

### Hash-Locked Scaling, OpenGL Orbit Rate, and Marching Cubes Performance

Benchmark suites A, B, and C were executed on Windows 11 build 26300 (`Windows-10-10.0.26300-SP0`) with an AMD Ryzen 7 7800X3D CPU, `31.06 GiB` usable RAM (`32 GB` physical), NVIDIA GeForce RTX 5070 Ti GPU (`OpenGL 3.3.0`, Cycles `OPTIX`), Python 3.10.0, NumPy 2.2.6, SciPy 1.15.3, PySide6 6.12.0, ASE 3.29.0, Blender 5.2.3 LTS, and OVITO 3.16.0 (`uv` isolated environment). Following an exploratory draft run at `14:50Z`, `benchmarks/protocol.json` was locked at `15:02Z` (`protocol_sha256: 9432b8a1`) and executed cleanly at commit `6284a49` (`git_dirty = false`) after finalizing the runner. CPU and cold-render passes used `1` warmup and `5` timed repeats, warm daemons used `3` sessions (`27` orbit views), and dispersions report linear-interpolated interquartile range (`IQR = q75 - q25`). All six engineering acceptance thresholds passed.

Figure 4a,b and Table 3 summarize Suite A internal scaling. For periodic FCC Cu, bond detection uses an all-pairs NumPy matrix below `400` atoms (`4.58 ms` at `108` atoms) and switches to `cKDTree` at larger sizes (`0.81 ms` at `864` atoms), producing the dip visible in Figure 4a. Across the five `cKDTree` Cu scales (`864` to `108,000` atoms), `ViewportScene.from_neutral_dict` scales as `N^1.05`, building `23,328` atoms (`132,300` bonds) in `45.90 ms` (`IQR 1.31 ms`, `bond_pack = 13.79 ms`) and `108,000` atoms (`626,580` bonds) in `213.73 ms` (`bond_pack = 57.53 ms`). In `1280 × 800` OpenGL 3.3 orbit-drag runs (`swapInterval = 0`, `glFinish()`), frame rates behave non-monotonically because Adaptive Drag LOD activates only above `20,000` atoms and `50,000` bonds: `23,328`-atom Cu skips bond cylinders during drag to reach `1,440.92 FPS` (`0.69 ms/frame` vs `997.01 FPS` with LOD off), whereas `864`-atom Cu renders full bonds at `499.50 FPS`. At `108,000` Cu atoms, orbit drag sustains `415.11 FPS` (`2.41 ms/frame` LOD on, `412.54 FPS` LOD off, and isolated `GL_TIME_ELAPSED` GPU medians `0.14` to `1.53 ms` indicate that frame pacing is limited primarily by Qt/driver submission overhead). A synthetic `4×5×2` periodic-box tiling (`107,160` atoms, `82,160` selective P-S bonds) of the `Li2S + PxSy` MD snapshot reaches `856.90 FPS`. By contrast, `BaTiO3` coordination polyhedra extraction scales superlinearly (`708.00 ms` at `8,640` atoms, `1,728` polyhedra), and dynamic per-frame trajectory rebonding incurs full `cKDTree` + VBO upload costs (`~386 ms` combined at `108k` atoms), so `>10^5`-atom interactivity applies strictly to static-topology atom and bond scenes.

**Figure 4.** Performance benchmarks (`benchmarks/results.json`). (a) CPU scene conversion, bond detection, `ViewportScene` construction, and `BaTiO3` polyhedra extraction with IQR error bars and `N^1.05` fit (`N >= 864`, 5 points). (b) Pure-NumPy Marching Cubes time on sparse multi-lobe and dense Schwarz-P analytic grids versus the `500 ms` `150^3` threshold. (c) Cycles `OPTIX` latency comparing cold CLI (`n = 5`) against warm daemon startup (`n = 3`) and cached camera orbits (`n = 27`, `15.52×` speedup). (d) Subprocess 10-orbit comparison across ATMOS OpenGL/Cycles, OVITO OpenGL/Tachyon, and ASE 2D `plot_atoms` (hollow markers denote 2D atoms-only output, and `TO` denotes timeout).

**Table 3. Suite A Internal Scaling Medians (n = 5 Timed Repeats) for Atomistic Scene Build, OpenGL Orbit Drag, Polyhedra, and Marching Cubes**

| System / grid | Size (`atoms / bonds` or `tris`) | Scene build (`ms`, IQR) | Pack / extract (`ms`, IQR) | Peak Py (`MB`) | Native GL drag (`FPS`, LOD) |
|---|---|---|---|---|---|
| FCC Cu (`1×1×1`) | 108 / 450 | 5.14 (0.64) | 0.08 (0.01) | 0.12 | 1,165.50 (off) |
| FCC Cu (`2×2×2`) | 864 / 4,356 | 1.43 (0.04) | 0.26 (0.00) | 0.98 | 499.50 (off) |
| FCC Cu (`3×3×3`) | 2,916 / 15,606 | 4.68 (0.76) | 1.74 (0.03) | 3.49 | 875.66 (off) |
| FCC Cu (`6×6×6`) | 23,328 / 132,300 | 45.90 (1.31) | 13.79 (1.60) | 29.41 | 1,440.92 (on) |
| FCC Cu (`10×10×10`) | 108,000 / 626,580 | 213.73 (24.39) | 57.53 (2.86) | 139.25 | 415.11 (on) |
| Li-P-S synthetic (`4×5×2`) | 107,160 / 82,160 | 194.16 (33.11) | 11.01 (0.44) | 27.67 | 856.90 (on) |
| `BaTiO3` polyhedra (`4×4×4`) | 2,560 / 512 poly | 249.31 (97.41) | -- | 2.88 | -- |
| `BaTiO3` polyhedra (`6×6×6`) | 8,640 / 1,728 poly | 708.00 (21.03) | -- | 9.60 | -- |
| Marching Cubes (`150^3` multi-lobe) | 3.375M vox / 43,216 tris | -- | 54.22 (3.43) | 105.28 | -- |
| Marching Cubes (`150^3` Schwarz-P) | 3.375M vox / 334,288 tris | -- | 186.35 (4.61) | 251.74 | -- |
| Marching Cubes (`240^3` Schwarz-P) | 13.824M vox / 859,264 tris | -- | 665.97 (17.46) | 586.50 | -- |
| `04_co_pt111_chgdiff.cube` (dual) | 40×36×56 / 3,552 tris | 23.06 (1.33, total) | 3.93 (0.27) | 4.73 | -- |

Pure-NumPy Marching Cubes extracts `150^3` (`3.375M` voxel) grids in `54.22 ms` (`multi_lobe`) and `186.35 ms` (`schwarz_p`), meeting the `500 ms` threshold without compiled C extensions, while the `40 × 36 × 56` `CO/Pt(111)` `.cube` file extracts dual lobes in `3.93 ms` (`23.06 ms` total with ASCII parsing). At `240^3`, `schwarz_p` requires `665.97 ms` and `586.50 MB` peak Python memory.

### Persistent Cycles Daemon and Cross-Package Benchmarks

Figure 4c measures the persistent `--preview-server` daemon in Suite B on a composite `CO/Pt(111)` scene (`66` atoms, `64` polyhedra, `66` vectors, `2` isosurfaces, `960 × 720`, `16` `OPTIX` samples). Cold CLI rendering takes `3,973.64 ms` per view (`n = 5`, `IQR 179.58 ms`, `3.47 GB` process virtual commit). The warm daemon incurs `2,084.90 ms` startup (`n = 3`) and `1,235.35 ms` for the first BVH build (`3.75–4.19 GB` virtual commit, while GPU VRAM was not instrumented), after which orbits 1 to 9 drop to `256.01 ms` (`IQR 67.36 ms`, `n = 27` pooled across `n = 3` sessions, with per-session medians `263.84`, `260.66`, and `250.73 ms`, giving `15.06×` to `15.85×` session-level speedup and `2,000`-resample percentile bootstrap 95% CI `[13.82, 16.78]`). Overall 10-view time drops by `6.66×` in-daemon (`5.49×` timed from an outer subprocess including launch).

**Table 4. Suite C Cross-Package Outer-Subprocess Comparison (`960 × 720`, Medians with IQR in Parentheses)**

| Scene (`atoms`) | Metric (`n`) | ATMOS GL (GPU) | OVITO GL (GPU) | ATMOS Cycles (`OPTIX` GPU) | OVITO Tachyon (CPU) | ASE 2D (`plot_atoms`) |
|---|---|---|---|---|---|---|
| `Cu` (`108`) | Cold (`n = 5`, s) | 2.69 (0.09) | **1.20** (0.07) | 3.88 (0.02) | **1.85** (0.21) | 1.48 (0.05) |
| | 10-orbit (`n = 3`, s) | 4.00 (0.04) | **3.10** (0.14) | **6.15** (0.21) | 6.25 (0.15) | 4.38 (0.16) |
| | Orbit 1 to 9 (`n = 27`, ms) | **92.07** (8.64) | 115.47 (64.00) | **167.26** (39.47) | 452.82 (41.34) | 268.88 (61.18) |
| `Cu` (`13,500`) | Cold (`n = 5`, s) | 2.90 (0.11) | **1.19** (0.15) | 4.47 (0.23) | **1.91** (0.01) | 21.80 (0.39) |
| | 10-orbit (`n = 3`, s) | 4.00 (0.03) | **2.60** (0.11) | **7.06** (0.12) | 10.09 (1.02) | TO (>180 s) |
| | Orbit 1 to 9 (`n = 27`, ms) | **82.79** (75.99) | 95.32 (10.72) | **232.19** (121.50) | 802.75 (140.23) | -- |
| `Cu` (`108,000`) | Cold (`n = 5`, s) | 3.08 (0.10) | **1.43** (0.03) | 6.29 (0.10) | **2.35** (0.03) | TO (>45 s, `n = 1`) |
| | 10-orbit (`n = 3`, s) | 4.55 (0.31) | **2.57** (0.08) | **11.11** (0.33) | 13.46 (1.06) | -- |
| | Orbit 1 to 9 (`n = 27`, ms) | **70.30** (79.30) | 93.67 (6.85) | **448.36** (111.62) | 1,184.78 (197.68) | -- |
| `BaTiO3` (`2,560`) | Cold (`n = 5`, s) | 2.55 (0.02) | **1.06** (0.01) | 5.54 (0.03) | **1.86** (0.01) | 4.35 (0.02, 2D) |
| | 10-orbit (`n = 3`, s) | 3.69 (0.01) | **2.05** (0.06) | **9.37** (0.09) | 9.62 (0.17) | 33.52 (0.40, 2D) |
| | Orbit 1 to 9 (`n = 27`, ms) | 75.83 (38.45) | **68.33** (9.64) | **364.08** (35.57) | 822.01 (75.51) | 3,195.06 (49.94, 2D) |
| `CO/Pt(111)` (`66`) | Cold (`n = 5`, s) | 2.32 (0.01) | **1.07** (0.01) | 2.94 (0.06) | **1.46** (0.08) | 1.31 (0.01, 2D) |
| | 10-orbit (`n = 3`, s) | 3.16 (0.02) | **1.92** (0.02) | **5.20** (0.12) | 5.90 (0.11) | 3.36 (0.06, 2D) |
| | Orbit 1 to 9 (`n = 27`, ms) | **49.23** (7.15) | 53.97 (2.59) | **132.59** (9.66) | 444.39 (73.50) | 179.53 (26.79, 2D) |

Four experimental conditions qualify Suite C comparisons (Figure 4d, Table 4). First, ATMOS Cycles uses RTX 5070 Ti `OPTIX` GPU path tracing (`16` samples, OIDN GPU denoising), whereas OVITO's built-in Tachyon engine runs on CPU threads. Second, ATMOS Cu runs render up to `626,580` bond cylinders while OVITO and ASE Cu runners render atoms only, and ASE `plot_atoms` outputs 2D projections without 3D polyhedra or isosurfaces (with a `45 s` cold timeout on `Cu 108k`). Third, `batoms` (2.4.0.1) failed in Blender 5.2.3 LTS (`ModuleNotFoundError: No module named 'batoms.base'`) and POV-Ray (`povray`/`pvengine`) was absent from `PATH`, so neither was benchmarked. Fourth, `CO/Pt(111)` declarative JSON files (`169` lines `style.v1.json` + `18` lines `view.v1.json`) specify PBR materials, three-point lighting, DoF, and dual isosurfaces, whereas the minimal OVITO (`11` Python LOC) and ASE (`8` Python LOC) scripts rely on default lights and flat projections.

Under these conditions, OVITO OpenGL outperforms ATMOS OpenGL on every single cold frame (`1.06–1.43 s` vs `2.32–3.08 s`) and every 10-orbit total (`1.92–3.10 s` vs `3.16–4.55 s`) because OVITO's C++ process initializes in `11.36` to `48.29 ms` compared with `1.39` to `2.04 s` for PySide6 and Qt. Similarly, OVITO CPU Tachyon outperforms ATMOS Cycles on every single cold frame (`1.46–2.35 s` vs `2.94–6.29 s`). On per-orbit GPU rasterization (`n = 3` sessions), ATMOS OpenGL (`49.23–92.07 ms`) is slightly faster than OVITO OpenGL (`53.97–115.47 ms`) on four of five scenes (all except `BaTiO3`), though differences are small relative to IQR variance (`up to 79.30 ms`). For 10-orbit raytracing, ATMOS Cycles (`OPTIX`) yields lower total times than CPU Tachyon across all five scenes (`Cu 13.5k` `7.06` vs `10.09 s`, `Cu 108k` `11.11` vs `13.46 s`, `CO/Pt(111)` `5.20` vs `5.90 s`, and narrowly on `Cu 108` `6.15` vs `6.25 s` and `BaTiO3` `9.37` vs `9.62 s`). Automated render checks verify PNG readability and non-zero pixel variance only, without claiming perceptual image equivalence across renderers.

### Agentic Visual-Loop Accuracy and Token Efficiency

To evaluate whether deterministic physics overlays and compact declarative schemas improve LLM accuracy and context efficiency over imperative documentation with raw viewport images, we ran a pre-registered 144-trial benchmark (`benchmarks/agent_eval/protocol.json`, `protocol_sha256: 60558fd2`) across three models (`gemini-3.1-flash-lite` lightweight API, `claude-haiku` lightweight CLI, and `claude-sonnet` frontier CLI) and three prompting conditions: `Blind` (coordinates and prompt only), `Imperative + Raw` (full `19,669`-byte `REFERENCE.md` plus an unannotated single-view `1024 × 1024` PNG, modeling the doc-heavy raw-screenshot pattern of imperative MCP tools^[15]), and `ATMOS Visual-Loop` (`4,956`-byte `SKILL.md`, `atmos look --auto --check` 2×2 contact sheet, and compact diagnostics JSON). Track A comprises `12` opaque filenames (`case_01` to `case_12`: `4` clean controls and `8` injected defect fixtures totaling `9` ground-truth defect codes across cross-boundary `CLASH` on `case_01`, intra-cell `CLASH`, `VACUUM_THIN`, `ADSORBATE_BURIED`, `FLOATING_ATOM`, `WRAP_SPLIT`, `FORCE_SPIKE`, and a dual `CLASH` plus `VACUUM_THIN` slab). Track B comprises `4` zero-hint publication figure synthesis tasks graded strictly by schema validation and parsed `atmos render` action equivalence. Across all 12 fixtures, headless `atmos look --auto --check` executed in `104.42 ms` median (`50.31` to `165.24 ms`), clearing the `300 ms` latency criterion (`KC-4`).

**Figure 5.** Empirical agentic visual-loop benchmark (`benchmarks/agent_eval/results.json`, `protocol_sha256: 60558fd2`). (a) Track A structural defect detection F1 across `12` opaque structures for `Blind`, `Imperative + Raw`, and `ATMOS Visual-Loop` conditions (hatched `0.80*` bar and `cap` markers indicate `claude-sonnet` trials truncated by a 5-hour Claude Pro usage cap after `5/12` `Imperative + Raw` runs). (b) Exact zero-overhead Gemini API measured tokens per task for `gemini-3.1-flash-lite`, showing `3.06×` reduction on Track A (`3,131` vs `9,591`) and `2.47×` reduction on Track B (`3,242` vs `7,997`). (c) Track B publication figure synthesis mean score across `4` zero-hint tasks.

**Table 5. Multi-Model Agentic Benchmark Results Across Track A (`n = 12` Defect Diagnosis) and Track B (`n = 4` Figure Synthesis, Where Asterisks Denote Claude Pro 5-Hour Usage Cap Truncation)**

| Model (tier) | Condition | Track A valid | Track A F1 (Exact %) | Clean FPR | Track A median tok | Track B pass (Score / tok) |
|---|---|---|---|---|---|---|
| `gemini-3.1-flash-lite` (Light) | `Blind` | 12/12 | 0.364 (50.0%) | 0.0% | 2,044 (API) | 0/4 (0.083 / 463) |
| `gemini-3.1-flash-lite` (Light) | `Imperative + Raw` | 12/12 | 0.500 (58.3%) | 0.0% | 9,591 (API) | 4/4 (1.000 / 7,997) |
| `gemini-3.1-flash-lite` (Light) | **`ATMOS Visual-Loop`** | 12/12 | **1.000 (100.0%)** | **0.0%** | **3,131** (API, `3.06×`) | **4/4 (1.000 / 3,242)** |
| `claude-haiku` (Light) | `Blind` | 12/12 | 0.889 (83.3%) | 0.0% | 10,606 (CLI) | 0/4 (0.208 / 7,340) |
| `claude-haiku` (Light) | `Imperative + Raw` | 12/12 | 0.889 (83.3%) | 0.0% | 157,747 (CLI) | 4/4 (1.000 / 154,478) |
| `claude-haiku` (Light) | **`ATMOS Visual-Loop`** | 12/12 | **0.947 (91.7%)** | **0.0%** | **109,986** (CLI, `1.43×`) | **4/4 (1.000 / 138,719)** |
| `claude-sonnet` (Frontier) | `Blind` | 12/12 | 1.000 (100.0%) | 0.0% | 8,489 (CLI) | 0/4 (0.392 / 6,369) |
| `claude-sonnet` (Frontier) | `Imperative + Raw` | 5/12* | 0.800 (80.0%)* | 0.0%* | 169,107* (CLI) | 0/4* (quota cap) |
| `claude-sonnet` (Frontier) | `ATMOS Visual-Loop` | 0/12* | -- (quota cap) | -- | -- | 0/4* (quota cap) |

Figure 5 and Table 5 summarize the empirical outcomes. On Track A, raw screenshots with verbose documentation barely aided lightweight models: `gemini-3.1-flash-lite` reached `F1 = 0.500` (`58.3%` exact) and `claude-haiku` remained flat at `0.889` (`83.3%` exact). Switching to `ATMOS Visual-Loop` lifted `gemini-3.1-flash-lite` to `F1 = 1.000` (`100.0%` exact, `0.0%` clean false positives) and `claude-haiku` to `F1 = 0.947` (`91.7%` exact, `0.0%` clean false positives). Using exact zero-overhead Gemini API `usageMetadata` (isolating prompt tokens from fixed Claude Code CLI harness cache), `ATMOS Visual-Loop` cut median tokens per Track A task by `3.06×` (`3,131` total median, with component medians of `2,025` text, `1,089` image, and `15` output vs `9,591` for `Imperative + Raw`), satisfying both the `>= 3.0×` token criterion (`KC-2`) and `<= 10%` false-positive criterion (`KC-3`). Even with fixed CLI harness caching included, `claude-haiku` showed a `1.43×` Track A token reduction (`109,986` vs `157,747`). On Track B, all `Blind` models failed (`0/4` pass, with `claude-sonnet` mean score `0.392`), whereas both lightweight models with `ATMOS Visual-Loop` achieved `4/4` (`1.000`), with `gemini-3.1-flash-lite` reducing measured tokens by `2.47×` (`3,242` vs `7,997`).

Two negative or partial outcomes are reported directly without re-running or filtering. First, `claude-sonnet` reached the Claude Pro 5-hour rolling usage limit after completing `12/12` Track A `Blind`, `4/4` Track B `Blind`, and `5/12` Track A `Imperative + Raw` (where it missed the periodic-boundary `CLASH` in `case_01`, scoring `F1 = 0.800`), leaving `0/12` Track A and `0/4` Track B `ATMOS Visual-Loop` frontier cells. Second, pre-registered criterion `KC-1` required every lightweight `ATMOS` model to exceed both `0.90` F1 and the best `Frontier Blind` F1 on Track A: both lightweight models exceeded `0.90` (`1.000` and `0.947`) and decisively surpassed `Frontier Blind` on Track B (`1.000` vs `0.392`), while `claude-sonnet Blind` tied `1.000` on Track A when supplied full atomic coordinates (`3` to `102` atoms) in text, yielding a partial `KC-1` result.

## LIMITATIONS AND CONCLUSIONS

Several constraints bound ATMOS Studio v1.0.0 in practice. Desktop OpenGL GUI CI checks cover Windows 10/11 and macOS (`windows-latest` and `macos-latest`), whereas Linux CI (`ubuntu-latest`) validates headless CLI, diagnostics, `atmos look`, `atmos patch`, `atmos mcp`, and wheel packaging without Qt or OpenGL. Apple has deprecated OpenGL (capped at 4.1) on macOS, and all performance benchmarks here reflect one high-end Windows workstation. Parity tests verify geometric alignment up to `720 px` at `devicePixelRatio = 1.0` with `2×` supersampling, leaving photometric color calibration and native HiDPI scaling untested. Coordination polyhedra extraction (`708 ms` at `8,640` atoms), dynamic per-frame trajectory rebonding, classic 256-case Marching Cubes saddle ambiguity, and non-normalized `.cube` vs volume-normalized `CHGCAR` isovalue units (`6.748×` factor) remain important user considerations. In the agentic benchmark, Track A (`n = 12`) and Track B (`n = 4`) cover synthetic DFT/MLIP diagnostics rather than multi-turn live trajectory edits, Claude CLI token totals include fixed harness prompt-cache overhead, and `claude-sonnet` tool conditions were truncated by a 5-hour rolling usage cap. Finally, while core visualization, `atmos look`, `atmos patch`, `atmos watch`, `atmos mcp`, and Blender Cycles rendering operate offline (with Blender 4.x/5.x user-installed externally and `OPTIX` proprietary to NVIDIA), optional LLM features rely on third-party model APIs.

ATMOS Studio v1.0.0 unifies OpenGL 3.3 exploration, Blender Cycles path tracing, schema-validated JSON presets, and headless agent visual inspection (`atmos look` and `atmos mcp`) into a single dependency-isolated pipeline. A figure framed and styled interactively in the viewport, or inspected deterministically by an autonomous agent, can be rendered in Cycles and reproduced later from its validated JSON files without manual camera reconstruction.

## DATA AND SOFTWARE AVAILABILITY

ATMOS Studio v1.0.0 source code, JSON schemas (`atmos_studio/schemas/`), curated showcase specimens (`examples/dilab_specimens/`), OpenGL-Cycles parity tests (`tests/test_viewport_cycles_parity.py`), performance benchmarks (`benchmarks/results/`, `benchmark_summary.json`), and the pre-registered agentic visual-loop benchmark (`benchmarks/agent_eval/`) are available at https://github.com/polar2251/atmos-studio (mirrored at https://github.com/dilab-pnu/atmos) under the MIT License, with Blender-runtime modules (`scene_builder.py` and `addon/atmos_studio/`) dual-licensed under `MIT OR GPL-3.0-or-later`. Citation metadata (`CITATION.cff` and `.zenodo.json`) is packaged with the `v1.0.0` release.

## AUTHOR INFORMATION

**Corresponding Author**
Joonhee Kang, Data Intelligence Lab, Department of Nanoenergy Engineering, Pusan National University, Busan 46241, Republic of Korea. E-mail: j.kang@pusan.ac.kr

**Author**
Huiyeol Lee, Data Intelligence Lab, Department of Nanoenergy Engineering, Pusan National University, Busan 46241, Republic of Korea.

**Notes**
The authors declare no competing financial interest.

## ACKNOWLEDGMENTS

The authors thank members of the Data Intelligence Lab at Pusan National University for feedback during software testing. This work received no external grant funding.

## REFERENCES

(1) Larsen, A. H.; Mortensen, J. J.; Blomqvist, J.; Castelli, I. E.; Christensen, R.; Dułak, M.; Friis, J.; Groves, M. N.; Hammer, B.; Hargus, C.; Hermes, E.; Jennings, P. C.; Jensen, P. B.; Kermode, J. R.; Kitchin, J. R.; Kolsbjerg, E. L.; Kubal, J.; Kaasbjerg, K.; Lysgaard, S.; Maronsson, J. B.; Maxson, T.; Olsen, T.; Pastewka, L.; Peterson, A. A.; Rostgaard, C.; Schiøtz, J.; Schütt, O.; Strange, M.; Thygesen, K. S.; Vegge, T.; Vilhelmsen, L. B.; Walter, M.; Zeng, Z.; Jacobsen, K. W. The atomic simulation environment—a Python library for working with atoms. *J. Phys.: Condens. Matter* **2017**, *29* (27), 273002. DOI: 10.1088/1361-648X/aa680e.

(2) Ong, S. P.; Richards, W. D.; Jain, A.; Hautier, G.; Kocher, M.; Cholia, S.; Gunter, D.; Chevrier, V. L.; Persson, K. A.; Ceder, G. Python Materials Genomics (pymatgen): A robust, open-source python library for materials analysis. *Comput. Mater. Sci.* **2013**, *68*, 314–319. DOI: 10.1016/j.commatsci.2012.10.028.

(3) Momma, K.; Izumi, F. VESTA 3 for three-dimensional visualization of crystal, volumetric and morphology data. *J. Appl. Crystallogr.* **2011**, *44* (6), 1272–1276. DOI: 10.1107/S0021889811038970.

(4) Stukowski, A. Visualization and analysis of atomistic simulation data with OVITO–the Open Visualization Tool. *Model. Simul. Mater. Sci. Eng.* **2010**, *18* (1), 015012. DOI: 10.1088/0965-0393/18/1/015012.

(5) Hanwell, M. D.; Curtis, D. E.; Lonie, D. C.; Vandermeersch, T.; Zurek, E.; Hutchison, G. R. Avogadro: an advanced semantic chemical editor, visualization, and analysis platform. *J. Cheminform.* **2012**, *4* (1), 17. DOI: 10.1186/1758-2946-4-17.

(6) Humphrey, W.; Dalke, A.; Schulten, K. VMD: Visual molecular dynamics. *J. Mol. Graphics* **1996**, *14* (1), 33–38. DOI: 10.1016/0263-7855(96)00018-5.

(7) Pettersen, E. F.; Goddard, T. D.; Huang, C. C.; Meng, E. C.; Couch, G. S.; Croll, T. I.; Morris, J. H.; Ferrin, T. E. UCSF ChimeraX: Structure visualization for researchers, educators, and developers. *Protein Sci.* **2021**, *30* (1), 70–82. DOI: 10.1002/pro.3943.

(8) Hanson, R. M. Jmol – a paradigm shift in crystallographic visualization. *J. Appl. Crystallogr.* **2010**, *43* (5), 1250–1260. DOI: 10.1107/S0021889810030256.

(9) Schrödinger, LLC. *The PyMOL Molecular Graphics System*; Schrödinger, LLC: New York, NY. http://www.pymol.org (accessed Dec 2026).

(10) Blender Online Community. *Blender - a 3D modelling and rendering package*; Blender Foundation, Blender Institute: Amsterdam. https://www.blender.org (accessed Dec 2026).

(11) Johnston, B.; et al. BradyAJohnston/MolecularNodes (v520.3.0); Zenodo, **2026**. DOI: 10.5281/zenodo.6540846.

(12) Wang, X. *Beautiful Atoms (batoms)*; GitHub. https://github.com/beautiful-atoms/beautiful-atoms (accessed Dec 2026).

(13) Harris, C. R.; Millman, K. J.; van der Walt, S. J.; Gommers, R.; Virtanen, P.; Cournapeau, D.; Wieser, E.; Taylor, J.; Berg, S.; Smith, N. J.; Kern, R.; Picus, M.; Hoyer, S.; van Kerkwijk, M. H.; Brett, M.; Haldane, A.; del Río, J. F.; Wiebe, M.; Peterson, P.; Gérard-Marchant, P.; Sheppard, K.; Reddy, T.; Weckesser, W.; Abbasi, H.; Gohlke, C.; Oliphant, T. E. Array programming with NumPy. *Nature* **2020**, *585* (7825), 357–362. DOI: 10.1038/s41586-020-2649-2.

(14) Anthropic. *Model Context Protocol Specification*. https://modelcontextprotocol.io (accessed Dec 2026).

(15) OVITO GmbH. *ovito-mcp: Model Context Protocol Server for OVITO Pro*; PyPI. https://pypi.org/project/ovito-mcp/ (accessed Dec 2026).

(16) Sigg, C.; Weyrich, T.; Botsch, M.; Groß, M. H. GPU-Based Ray-Casting of Quadratic Surfaces. In *Eurographics Symposium on Point-Based Graphics*; Eurographics Association: Aire-la-Ville, Switzerland, **2006**; pp 59–65. DOI: 10.2312/SPBG/SPBG06/059-065.

(17) Mara, M.; McGuire, M. 2D Polyhedral Bounds of a Clipped, Perspective-Projected 3D Sphere. *J. Comput. Graph. Tech.* **2013**, *2* (2), 70–83. http://jcgt.org/published/0002/02/05/.

(18) Tarini, M.; Cignoni, P.; Montani, C. Ambient Occlusion and Edge Cueing for Enhancing Real Time Molecular Visualization. *IEEE Trans. Vis. Comput. Graph.* **2006**, *12* (5), 1237–1244. DOI: 10.1109/TVCG.2006.115.

(19) Virtanen, P.; Gommers, R.; Oliphant, T. E.; Haberland, M.; Reddy, T.; Cournapeau, D.; Burovski, E.; Peterson, P.; Weckesser, W.; Bright, J.; van der Walt, S. J.; Brett, M.; Wilson, J.; Millman, K. J.; Mayorov, N.; Nelson, A. R. J.; Jones, E.; Kern, R.; Larson, E.; Carey, C. J.; Polat, İ.; Feng, Y.; Moore, E. W.; VanderPlas, J.; Laxalde, D.; Perktold, J.; Cimrman, R.; Henriksen, I.; Quintero, E. A.; Harris, C. R.; Archibald, A. M.; Ribeiro, A. H.; Pedregosa, F.; van Mulbregt, P.; et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nat. Methods* **2020**, *17* (3), 261–272. DOI: 10.1038/s41592-019-0686-2.

(20) Lorensen, W. E.; Cline, H. E. Marching cubes: A high resolution 3D surface construction algorithm. *ACM SIGGRAPH Comput. Graph.* **1987**, *21* (4), 163–169. DOI: 10.1145/37401.37422.

(21) Kresse, G.; Furthmüller, J. Efficient iterative schemes for ab initio total-energy calculations using a plane-wave basis set. *Phys. Rev. B* **1996**, *54* (16), 11169–11186. DOI: 10.1103/PhysRevB.54.11169.

(22) Son, M. G.; Shin, H.; Chun, H.; Kang, J. Unveiling the Local Strain-Induced Structural Degradation Mechanisms in Li Excess Manganese Cathodes. *Chem. Mater.* **2024**, *36* (22), 11065–11074. DOI: 10.1021/acs.chemmater.4c01879.

(23) Cordero, B.; Gómez, V.; Platero-Prats, A. E.; Revés, M.; Echeverría, J.; Cremades, E.; Barragán, F.; Álvarez, S. Covalent radii revisited. *Dalton Trans.* **2008**, (21), 2832–2838. DOI: 10.1039/b801115j.

(24) Bondi, A. van der Waals Volumes and Radii. *J. Phys. Chem.* **1964**, *68* (3), 441–451. DOI: 10.1021/j100785a001.

(25) Mantina, M.; Chamberlin, A. C.; Valero, R.; Cramer, C. J.; Truhlar, D. G. Consistent van der Waals Radii for the Whole Main Group. *J. Phys. Chem. A* **2009**, *113* (19), 5806–5812. DOI: 10.1021/jp8111556.

(26) Álvarez, S. A cartography of the van der Waals territories. *Dalton Trans.* **2013**, *42* (24), 8617–8636. DOI: 10.1039/c3dt50599e.

(27) Yang, Y.; Lee, S.; Kang, J. Unveiling the critical role of strain-induced local structure changes in Co–N4 single-atom catalysts for enhanced oxygen reduction and evolution reactions. *Nanoscale* **2026**, *18* (16), 8720–8730. DOI: 10.1039/d5nr04959h.

(28) Park, S.; Kang, J. Unveiling the atomic scale synthesis dynamics of lithium thiophosphate electrolytes via machine learning interatomic potentials. *Chem. Eng. J.* **2026**, *549*, 183130. DOI: 10.1016/j.cej.2026.183130.
