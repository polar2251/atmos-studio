# ATMOS v0.1.1: Schema-Validated Headless Blender Cycles Figure Compiler and Model Context Protocol Engine for Periodic Inorganic Materials

Huiyeol Lee and Joonhee Kang*

*Data Intelligence Lab, Department of Nanoenergy Engineering, Pusan National University, Busan 46241, Republic of Korea*

*E-mail: j.kang@pusan.ac.kr*

**ABSTRACT:** Computational materials and catalysis studies routinely generate periodic slabs, layered oxides, coordination polyhedra, volumetric charge-density differences, and per-atom force vectors that must be rendered reproducibly for publication. Existing viewers and Blender extensions often rely on interactive sessions, unvalidated imperative scripts, or compiled third-party dependencies (`ase`, `PySide6`, `scikit-image`) that break across Blender Python upgrades. ATMOS v0.1.1 (`atmos-studio`) is a schema-validated headless Blender Cycles figure compiler and Model Context Protocol (`MCP`) engine for periodic inorganic materials. It is released under the MIT License, with `scene_builder.py` dual-licensed MIT or GPL-3.0-or-later, and includes an optional PySide6 and OpenGL 3.3 desktop companion. Appearance, camera, and project files conform to closed Draft 2020-12 JSON schemas (`style.v1`, `view.v1`, `project.v1`) verified by a stdlib-only validator (`atmos validate --strict`). Vectorized Marching Cubes, coordination polyhedra, homonuclear dimer detection, and 3D arrow generation execute in pure NumPy inside Blender 5.2.3 LTS without external packages. A zero-dependency stdio server (`atmos mcp`, nine tools, `13,010` schema bytes, `SKILL.md` `4.57 kB`) runs headless by default. It pairs heuristic periodic boundary condition (`PBC`) preflight checks (`atmos look`) with validated scene patching (`atmos_patch`) and warm Cycles compilation (`atmos_render`). In live headless stdio sessions on a `Li2MnO3` cutout (`1,368` atoms) and `CO/Pt(111)` (`66` atoms, `40 × 36 × 56` grid), the server rejected a misspelled key and a degenerate zero isovalue in `1.7` to `2.0 ms`. It then patched and validated scenes in `12` to `13 ms` and compiled refined Cycles figures in `0.76` to `1.65 s`. Persistent Cycles IPC speeds cached sequential camera orbits by `15.52×` (`256.01 ms` vs `3,973.64 ms` cold CLI), and pure-NumPy Marching Cubes meshes `150^3` grids in `54.22` to `186.35 ms`. The optional OpenGL companion matches Cycles silhouettes (`IoU` `0.9733` to `0.9981`, centroid error `<= 0.4001 px`). Key limits include external Blender 4.x/5.x installation, classic 256-case Marching Cubes saddle ambiguity, heuristic preflight scope, single-workstation benchmarks, and qualitative MCP demonstrations.

---

## INTRODUCTION

Computational studies of heterogeneous catalysts, battery cathodes, and solid electrolytes combine structure generation libraries such as the Atomic Simulation Environment (ASE)^[1] and `pymatgen`^[2] with visualization tools including VESTA 3,^[3] OVITO,^[4] VMD,^[5] UCSF ChimeraX,^[6] and PyMOL.^[7] When path-traced figures are prepared for manuscripts, researchers frequently turn to Blender Cycles^[8] through extensions such as MolecularNodes^[9] and Beautiful Atoms (`batoms`).^[10]

Automating publication-grade figures for periodic inorganic materials exposes three recurring bottlenecks. First, imperative rendering scripts interleave geometry extraction, camera coordinates, and shading parameters without formal schema validation. Small edits or automated agent modifications can then fail late inside the renderer or silently alter framing. Second, Blender ships an embedded Python interpreter (Python 3.13.13 in Blender 5.2.3 LTS) that excludes `ase`, `PySide6`, and `scikit-image`. Installing compiled third-party wheels into Blender's user environment remains fragile across releases, as observed when PyPI `batoms` (2.4.0.1) fails to import under Blender 5.2.3 LTS. Third, autonomous coding agents increasingly interact with modeling software through the Model Context Protocol (`MCP`).^[11] Existing MCP servers serve different niches. OVITO Pro v3.16+ provides an official `ovito-mcp` bridge^[12] with local documentation retrieval, tied to a commercial live GUI session. Community headless servers such as `wjgoarxiv/ovito-mcp`^[13] target molecular dynamics trajectories under Tachyon or OSPRay. Biomolecular platforms including Molpylot (`molpylot-mcp`, 256 tools, free for noncommercial use),^[14] `chimerax-mcp`,^[15] `agentic-pymol`,^[16] and `vmd-mcp`^[17] focus on proteins and small molecules rather than periodic inorganic `CHGCAR` lobes, beveled coordination polyhedra, or closed-schema Cycles compilation.

ATMOS v0.1.1 (`atmos-studio`) targets these bottlenecks with a schema-validated headless Blender Cycles figure compiler and zero-dependency MCP engine for periodic inorganic materials. An optional PySide6 and OpenGL 3.3 desktop companion supports interactive use. Table 1 summarizes how ATMOS compares with established visualization packages and their MCP ecosystems based on primary documentation verified in December 2026.

**Table 1. Comparison of ATMOS v0.1.1 Against Atomistic Visualization Packages and Their MCP Ecosystems (Primary Sources Verified Dec 2026)**

| Package | Headless execution | No commercial GUI required | Periodic inorganic (`CHGCAR`, polyhedra, PBC) | Schema-validated Cycles | Agent / MCP ecosystem | License |
|---|---|---|---|---|---|---|
| ATMOS v0.1.1 | Native CLI + MCP (`ubuntu`/`macOS`/`Win`) | Yes (GUI opt-in companion) | Native (`CHGCAR`/`.cube`, beveled polyhedra, O–O dimers, PBC) | Closed JSON v1.0 (`atmos validate`) + Cycles | Official 9-tool headless `atmos mcp` + `atmos look` | MIT (`scene_builder.py`: MIT or GPL-3.0-or-later) |
| VESTA 3^[3] | Limited CLI export | Yes (freeware binary) | Native (`CHGCAR`, polyhedra, PBC) | External POV-Ray export (unvalidated `.vesta`) | Third-party local wrapper | Freeware (closed source) |
| OVITO^[4] | Yes (Python module) | Basic: Yes / Pro MCP: No | Grids, coordination, PBC (non-`CHGCAR` focus) | Tachyon / OSPRay (no Cycles schema) | Official `ovito-mcp`^[12] (Pro GUI) + community headless^[13] | GPL-3.0 (Basic) / Commercial (Pro) |
| VMD^[5] | Yes (`-dispdev text`) | Yes (academic free) | `.cube` / PBC (no native crystal polyhedra) | Tachyon / OptiX (Tcl/Python scripts) | Community `vmd-mcp`^[17] (MD focus) | UIUC academic free / Commercial |
| UCSF ChimeraX^[6] | Yes (`--nogui`) | Yes (noncommercial free) | `.cube`/MRC (biomolecular focus) | Built-in OpenGL (`.cxc` scripts) | Community `chimerax-mcp`^[15] (MIT, biomolecular) | Noncommercial free / Commercial |
| PyMOL^[7] | Yes (`-c` headless) | Open-source: Yes / Incentive: No | Biomolecular focus (limited periodic inorganic) | Built-in raytracer (`.pml` scripts) | Community `agentic-pymol`^[16] (MIT) | BSD-like (open) / Commercial (Incentive) |
| Molpylot^[14] | Yes (`molpylot-mcp` headless EGL) | Yes (noncommercial) | Biomolecular simulation (OpenMM/RDKit/Vina) | Built-in workspace renderer (no Cycles) | Official `molpylot-mcp` (256 typed tools) | PolyForm Strict 1.0.0 (noncommercial) |
| MolecularNodes^[9] | Blender `--background` | Yes | Structural biology / MD trajectories | Blender Cycles (Geometry Nodes, no JSON schema) | No official MCP server | GPL-3.0-or-later |
| `batoms`^[10] | Blender `--background` | Yes | Native (`CHGCAR`/`.cube`, polyhedra, PBC) | Blender Cycles (Python API, unvalidated) | No official MCP server | GPL-3.0 |

## ARCHITECTURE AND IMPLEMENTATION

### Four-Stage Compiler Pipeline and Embedded-Python Independence

Figure 1 outlines the four-stage compiler pipeline. Stage 1 (`convert.py`) loads structures and trajectories via ASE (`CIF`, `POSCAR`/`CONTCAR`, `EXTXYZ`, `LAMMPS` data) plus Gaussian `.cube` and VASP volumetric grids (`CHGCAR`, `AECCAR*`, `LOCPOT`, `ELFCAR`). Stage 2 (`atmos_studio/core/`) validates closed `style.v1`, `view.v1`, and `project.v1` JSON contracts and builds a neutral scene IR using only stdlib and NumPy.^[18] Stage 3 (`scene_builder.py`) compiles that IR inside Blender 4.x/5.2.3 LTS Cycles with `Principled BSDF` materials, three-point studio lighting, `AgX` tone mapping, and bokeh depth of field (`DoF`). It runs through cold CLI calls or a persistent IPC daemon (`--preview-server`), alongside the zero-dependency `atmos mcp` stdio server. Stage 4 writes 600 DPI PNGs, vector PDFs, `.blend` files (`atmos render --save-blend`), and validated JSON presets. The optional PySide6 and OpenGL 3.3 desktop companion stays synced through `bridge.v2` files.

**Figure 1.** ATMOS v0.1.1 four-stage architecture: periodic inorganic and pure-NumPy volumetric inputs (Stage 1), closed `Schema v1.0` contracts and Neutral Scene IR (Stage 2), headless Blender 5.2 LTS Cycles compiler and 9-tool `atmos mcp` engine (Stage 3), and publication outputs with an optional desktop companion (Stage 4).

Because every module run inside Blender imports only stdlib and NumPy, ATMOS requires no `pip` installs in Blender's embedded Python. Core `pyproject.toml` dependencies omit `PySide6` and `PyOpenGL` (optional `[gui]`/`[qt]` extras), so headless CLI and MCP workflows can run on Linux HPC nodes without GUI libraries (`ubuntu-latest` CI verified alongside `windows-latest` and `macos-latest`).

### Closed Schema v1.0, Periodic Inorganic Geometry, and Volumetric Kernels

Scene style and camera state conform to `style.v1.schema.json` and `view.v1.schema.json` pinned to `"schema_version": "1.0"` and `"additionalProperties": false`, while GUI workspace metadata and non-destructive edit journals are isolated inside `.atmos.json` (`project.v1`). The stdlib-only Draft 2020-12 validator in `atmos_studio/core/schema.py` raises `SchemaValidationError` on unknown keys (with `difflib` fuzzy typo suggestions), malformed `#RRGGBB` colors, negative radii, opacities outside `[0, 1]`, refractive indices below `1.0`, or zero isovalues. The same checks gate batch pipelines via `atmos validate --strict`.

Periodic inorganic geometry modules preserve crystallographic conventions across headless and interactive backends. Bond detection (`core/topology.py`, default `unified` preset with `scipy.spatial.cKDTree`^[19] and a pure-NumPy `searchsorted` cell-list fallback inside Blender) resolves general triclinic PBC bonds over boundary ghost atoms. Coordination polyhedra extract beveled faces, metallic edges, and optional internal center-ligand bonds using Cordero covalent radii.^[20] Homonuclear dimer detection (`core/dimers.py`) identifies peroxo and superoxo `O–O` (`<= 1.65 Å`) or `S–S` pairs under 27-image triclinic minimum-image conventions and renders multi-order bond segments or translucent envelopes. Per-atom 3D vectors (`core/vectors.py`) build identical shaft-and-cone arrows from `forces`, `magmoms`, `momenta`, or `displacement` across supercell `repeat` and `crop_z` operations with eight normalization modes and five academic colormaps.

Volumetric surfaces (`core/isosurface.py`) run vectorized pure-NumPy Lorensen-Cline Marching Cubes^[21] with linear edge interpolation, area-weighted vertex normals, and triclinic inverse-transpose normal transforms. By default, VASP `CHGCAR` and `AECCAR*` grids^[22] are divided by the unit cell volume `V_cell` to yield `e Å^-3`. The `LOCPOT` (`eV`), `ELFCAR` (dimensionless), and Gaussian `.cube` grids remain unscaled. Users transferring thresholds across formats must verify the source grid's physical units. Standard Gaussian atomic units convert as `1 e bohr^-3 = 6.748 e Å^-3`, whereas VASP-exported `.cube` headers may already store `e Å^-3`. Only the extracted triangle meshes (`vertices`, `normals`, `faces`) cross process boundaries, which avoids transferring raw 3D voxel grids. Cycles renders them as two-sided translucent `Principled BSDF` lobes with `Transparent Shadow`.

### Zero-Dependency Headless `atmos mcp` Engine and Heuristic Preflight Checks

`atmos_studio/mcp_server.py` implements a zero-dependency JSON-RPC 2.0 `MCP`^[11] stdio server (`atmos mcp`) exposing nine self-documenting tools (`13,010` compact JSON bytes, `~3,253` approximate schema tokens, listed in Table S5): `atmos_look`, `atmos_inspect`, `atmos_patch`, `atmos_compose`, `atmos_render`, `atmos_validate`, `atmos_edit`, `atmos_analyze`, and opt-in `atmos_gui`. A companion agent skill file (`skills/atmos/SKILL.md`, `4,573` bytes, within a `5,120` byte budget) summarizes workflows, and `REFERENCE.md` holds the full syntax.

Two design choices make headless agent operation predictable without a running GUI. First, `atmos_studio/core/diagnostics.py` provides deterministic **heuristic preflight checks**, exposed in `atmos_inspect` and `atmos_look --auto --check`. The latter renders a `768 × 768 px` CPU 2×2 contact sheet in `104.42 ms` median (`50.31` to `165.24 ms` across 12 structures in `benchmarks/agent_eval/results.json`). The checks flag geometric anomalies across 27 periodic images: `CLASH` (`d < 0.65 × (r_cov,i + r_cov,j)`), `VACUUM_THIN` (slab vacuum below `10.0 Å`), `WRAP_SPLIT`, `FLOATING_ATOM`, `ADSORBATE_BURIED`, `FORCE_SPIKE`, and cell degeneracy. `VACUUM_THIN` combines fractional `>= 0.25` and dominant absolute gap (`>= 5.5 Å` and `>= 1.5×` the second-largest gap) thresholds. This combination is designed to classify thick slabs while avoiding false positives on layered van der Waals crystals or uniform expanded galleries. `atmos_inspect` also evaluates boolean PBC semantic queries (`cn<6`, `adsorbate`, `dimer(O,1.65)`, `within(...)`) and returns structural findings. Second, `atmos_studio/core/patch.py` applies one-line declarative expressions (`bonds.radius=0.14`, `polyhedra.enabled=true`, `atom[Pt].color=#475569`) against closed `Schema v1.0` with fail-fast rejection and fuzzy typo hints before any Cycles process runs.

All MCP workflows remain headless by default. A persistent Research Profile (`atmos profile`) is stored in `~/.atmos/research_profile.json`, with project-local `.atmos-profile.json` overrides. It declares an explicit `gui_mode` (`auto`, `headless`, `on_request`, or `on_edit`) where `auto` resolves to `headless` by default and unrecognized local values fail closed to `headless`. Both `atmos_inspect(include_profile=True)` and `atmos_gui(action="status")` report this setting. Agents invoke `atmos_gui` only when a user explicitly asks to inspect or interact in 3D or when `gui_mode` permits.

### Optional Desktop Companion and Geometric Framing Parity

For interactive exploration, `AtomicStudioQtWindow` (`PySide6` + `OpenGL 3.3`) organizes `View | Edit | Render` tabs over a typed `SceneState` and five composed controllers. It renders atoms and bonds as quadric impostors with 11 valid `Schema v1.0` material finishes (two-row Finish Gallery: `Core` and `ATMOS`, eight finishes total, plus three non-gallery presets). It synchronizes with external coding agents via `~/.atmos/bridge/` (`atmos.bridge.v2`). The bridge carries per-document `@sel` selection, `Pause`/`Stop` control, `Split Compare` edit approval with `Ctrl+Z` Undo, and `atmos_gui` lifecycle commands guarded against unsaved edits and PID reuse. Shared framing math between `ViewportScene._framing_points()` and `scene_builder.compute_framing_points()` aligns `ORTHO`/`PERSP` projections, `sensor_fit`, and `dof_focus_offset` so figures framed interactively match headless Cycles output geometrically (Supporting Information Section S1).

## RESULTS AND DISCUSSION

### Publication Figure Compilation Across Periodic Inorganic Materials

Figure 2 presents four Cycles renders compiled directly from schema-validated `.style.json` and `.view.json` pairs shipped in `examples/dilab_specimens/` (`atmos render`, `1200 × 1200 px`, zero interactive post-processing). Panel (a) renders an O-terminated finite cutout of monoclinic `Li2MnO3` (`C2/m`, coordinates from Son et al.^[23]) with beveled `MnO6` coordination octahedra, metallic edge cylinders, Wyckoff site-differentiated Li colors (`Li_4h`, `Li_2c`, `Li_2b`), and perspective `f/3.2` DoF. Panel (b) renders `CO` adsorbed on an orthogonal `(4×4)` four-layer `Pt(111)` slab, pairing space-filling Pt radii (`1.38 Å`) with ball-and-stick `C` (`0.40 Å`) and `O` (`0.38 Å`). Dual `±0.015 e Å^-3` pure-NumPy Marching Cubes lobes show the differential charge density (`#2B8C9E` accumulation, `#A63A50` depletion). Units are stated in line 1 of the `.cube` header, with integrated `|Δρ| dV = 1.10 e`. The panel also uses `Transparent Shadow` and `f/4.0` DoF focused on `CO`. Panel (c) overlays MLIP relaxation forces on `CO/Pt(111)` via `teal_burgundy` magnitude-mapped `tail`-anchored arrows, leaving constrained bottom layers arrow-free because fixed atoms report zero force. Panel (d) depicts a planar `Co-N4` graphene single-atom catalyst^[24] with a Co point light, radial halo, and surface-split bicolor bonds. Two additional bundled specimens (a disordered `Li2S + PxSy` synthesis snapshot^[25] and a five-frame `O/Ag(111)` NEB trajectory) exercise trajectory and non-crystalline rendering.

**Figure 2.** Headless Blender 5.2.3 LTS Cycles renders compiled from schema-validated ATMOS v0.1.1 specimens (`atmos render`, `1200 × 1200 px`). (a) Monoclinic `Li2MnO3` (`C2/m`) cutout with Wyckoff site coloring and beveled `MnO6` octahedra. (b) `CO/Pt(111)` differential charge density (`±0.015 e Å^-3`) with dual translucent Marching Cubes lobes, `Transparent Shadow`, and `f/4.0` DoF. (c) `CO/Pt(111)` MLIP per-atom force vectors mapped with `teal_burgundy`. (d) Planar `Co-N4` graphene single-atom catalyst with a Co point light, radial halo, and surface-split bicolor bonds.

### Live Headless `atmos mcp` Compilation Workflows

To test end-to-end headless agent operation without mocks or a running GUI, we ran three back-to-back live JSON-RPC 2.0 stdio sessions (`paper/run_mcp_demos.py --repeats 3`) against unmodified `python -m atmos_studio.cli mcp` subprocesses on an idle GPU (`2.0%` utilization, `945 MiB` VRAM) and report the median repeat (Repeat 3 of 3, with all three repeats archived in Supporting Information Section S3). Both cases ran inside an isolated temporary `HOME` directory, on the O-terminated `Li2MnO3` cutout (`1,368` atoms, `Li336Mn234O798`, preserving complete surface `MnO6` octahedra) and `CO/Pt(111)` (`66` atoms, `C1O1Pt64`, `40 × 36 × 56` `.cube` grid). Each session began with the handshake (`serverInfo.version = "0.1.1"`) and `tools/list` (`9` tools), `atmos_gui(action="status")` (`gui_alive = false`, `gui_mode = "headless"`), and `atmos_inspect` with heuristic preflight and semantic queries. A baseline `atmos_render` (`default` style, `48` spp, `900 × 900 px`) preceded a deliberately invalid `atmos_patch` probe. A valid declarative `atmos_patch`, strict `atmos_validate(strict=True)`, and refined `atmos_render` (`96` spp for `Li2MnO3`, `64` spp for `CO/Pt(111)`) completed the sequence. Figure 3 shows the baseline and refined renders, Table 2 reports median-repeat timings, and Supporting Information Section S3 archives the `<REPO_ROOT>`-redacted JSON-RPC transcripts, SHA-256 checksums, and all three repeat runs.

**Figure 3.** Live headless stdio `atmos mcp` Cycles compilations (`paper/run_mcp_demos.py`, median of `n = 3` clean-GPU repeats, `gui_alive = false`). (a) Baseline `Li2MnO3` (`48` spp, `2.69 s`) vs (b) refined compile (`96` spp, `1.65 s` warm reuse) after `13 ms` `atmos_patch` + `atmos_validate` enabling beveled `MnO6` octahedra, five Wyckoff sites, and `f/3.2` DoF. (c) Baseline `CO/Pt(111)` `.cube` render (`48` spp, `2.73 s`) vs (d) refined compile (`64` spp, `0.76 s` warm reuse) after `12 ms` `atmos_patch` + `atmos_validate` enabling dual `±0.015 e Å^-3` Δρ lobes, `Transparent Shadow`, space-filling Pt, surface-split bonds, and `f/4.0` DoF.

**Table 2. Live Headless `atmos mcp` Session Summary (`paper/mcp_demo_transcripts/demo_summary.json`, Median of `n = 3` Repeats, RTX 5070 Ti `OPTIX`, Isolated `HOME`, `gui_alive = false`)**

| Session | Atoms / class | `atmos_inspect` (`ms`) | Baseline render (`48` spp, `s`) | Fail-fast schema guard (`ms`) | Valid `atmos_patch` + `validate` (`ms`) | Refined render (warm, `s`) |
|---|---|---|---|---|---|---|
| `Li2MnO3` (`C2/m`) | 1,368 (`oxide_crystal`) | 582.89 (`234` Mn, `0` O–O dimers) | 2.69 | 1.99 (`bevel_wdith` typo hint) | 6.75 + 5.93 (`45` fields) | 1.65 (`96` spp) |
| `CO/Pt(111)` (`.cube`) | 66 (`volumetric`) | 350.39 (`2` CO adsorbate atoms) | 2.73 | 1.71 (`isovalue = 0.0` rejected) | 6.43 + 5.88 (`42` fields) | 0.76 (`64` spp) |

Both sessions illustrate three compiler behaviors. First, `atmos_inspect` returned structured chemistry directly. For the `Li2MnO3` cutout, it reported `mode_cn = {Mn: 6, O: 6, Li: 6}`, `o_o_dimer_count = 0` with minimum `d(O–O) = 2.56 Å`, and `"Oxide polyhedra + 5 Wyckoff site classes"`. For `CO/Pt(111)`, it reported `adsorbate_indices = [64, 65]` and `"Adsorbate CO + isosurface (2 atoms)"`. Second, closed `Schema v1.0` rejected `polyhedra.bevel_wdith` (returning `did you mean 'polyhedra.bevel_width'?` in `1.99 ms`) and `isosurfaces.isovalue = 0.0` (`1.71 ms`) before launching Blender. Third, warm Cycles worker reuse inside `atmos_render` compiled higher-sample refined figures (`96` and `64` spp) `1.63×` and `3.61×` faster (computed from unrounded millisecond timings) than cold-boot `48`-spp baselines (`1.65 s` vs `2.69 s` and `0.76 s` vs `2.73 s`).

### Compiler Throughput and Optional Companion Parity Summary

Full workstation benchmarks (Windows 11, AMD Ryzen 7 7800X3D, NVIDIA RTX 5070 Ti `OPTIX`, Blender 5.2.3 LTS, OVITO 3.16.0) and all 17 OpenGL-Cycles geometric parity tests are detailed in Supporting Information Sections S1 and S2 (Figures S1 and S2, Tables S1 to S4). Three results summarize throughput and parity. First, pure-NumPy Marching Cubes extracts `150^3` (`3.375M`-voxel) analytic grids in `54.22 ms` (`multi_lobe`, `43,216` triangles) and `186.35 ms` (`schwarz_p`, `334,288` triangles). Dual-lobe extraction on the `40 × 36 × 56` `CO/Pt(111)` `.cube` grid takes `3.93 ms` (`23.06 ms` total including ASCII parsing). Second, the persistent Cycles daemon cuts cached sequential camera-orbit latency by `15.52×` relative to cold CLI invocation (`2,000`-resample bootstrap 95% CI `[13.82, 16.78]`). This test used a composite 66-atom `CO/Pt(111)` scene (`64` polyhedra, `66` vectors, `2` isosurfaces, `960 × 720`, `16` `OPTIX` samples). Median latency is `256.01 ms` across `n = 27` orbits in `n = 3` sessions vs `3,973.64 ms` cold CLI, and 10-view in-daemon totals are `6.66×` faster. In outer-subprocess cross-package comparisons (Table S4), OVITO's C++ runtime remains faster on single cold renders (`1.06–1.43 s` OpenGL and `1.46–2.35 s` CPU Tachyon vs `2.32–3.08 s` ATMOS OpenGL and `2.94–6.29 s` ATMOS Cycles). For 10-orbit raytraced sweeps, ATMOS Cycles `OPTIX` is faster than CPU Tachyon across all five tested scenes (`5.20–11.11 s` vs `5.90–13.46 s`). Third, the optional OpenGL 3.3 companion matches Cycles silhouettes across 16 non-empty geometric parity scenarios, with `IoU` from `0.9733` to `0.9981` and centroid error from `0.01` to `0.4001 px` (Table S1). A 17th near-plane clip test gave concordant `0`-pixel culling. The companion sustains `415.11 FPS` during orbit drag of `108,000` static FCC Cu atoms (`626,580` bonds, Table S2).

## LIMITATIONS AND CONCLUSIONS

Several practical boundaries constrain ATMOS v0.1.1. Path-traced compilation requires a user-installed Blender 4.x/5.x binary, and `OPTIX` acceleration depends on NVIDIA GPUs (with CPU fallback on headless nodes). Pure-NumPy Marching Cubes uses the classic 256-case Lorensen-Cline table, which can exhibit saddle-face ambiguity relative to Lewiner MC33 triangulations. Users sharing thresholds between volume-normalized `CHGCAR` (`e Å^-3`) and `.cube` files must verify grid header units. Coordination polyhedra extraction takes `708.00 ms` for `8,640` atoms (`1,728` polyhedra in `BaTiO3`). Dynamic per-frame rebonding incurs full neighbor-search and buffer upload costs (`~386 ms` at `108,000` atoms), which limits `>10^5`-atom interactivity in the optional companion to static-topology scenes. `diagnostics.py` provides geometric heuristic preflight checks rather than quantum-mechanical stability validation. OpenGL-Cycles parity tests verify geometric silhouette and centroid alignment up to `720 px` at `devicePixelRatio = 1.0` with `2×` supersampling, and photometric color calibration remains untested. Desktop GUI CI targets Windows and macOS (where Apple has deprecated OpenGL at 4.1), and Linux CI covers headless CLI and MCP workflows. All throughput data reflect one workstation. Finally, the live `atmos mcp` demonstrations are qualitative and cover end-to-end protocol execution, schema rejection, and warm compilation on two systems. A multi-model statistical LLM benchmark is outside their scope. An earlier exploratory synthetic benchmark is excluded here due to circular heuristic ground truth (Supporting Information Section S4).

ATMOS v0.1.1 unifies periodic inorganic geometry extraction, closed `Schema v1.0` validation, embedded-Python-independent Blender Cycles compilation, and a headless nine-tool `atmos mcp` server in one MIT-licensed pipeline with an optional OpenGL 3.3 companion. Structures inspected and patched by researchers or autonomous coding agents compile into reproducible publication figures without commercial GUI licenses or hand-written renderer scripts.

## DATA AND SOFTWARE AVAILABILITY

ATMOS v0.1.1 source code, Draft 2020-12 JSON schemas (`atmos_studio/schemas/`), curated showcase specimens (`examples/dilab_specimens/`), live MCP demonstration scripts and redacted transcripts (`paper/run_mcp_demos.py`, `paper/mcp_demo_transcripts/`), parity tests (`tests/test_viewport_cycles_parity.py`), and workstation benchmarks (`benchmarks/results.json`) are publicly available at https://github.com/polar2251/atmos-studio (mirrored at https://github.com/dilab-pnu/atmos) under the MIT License, with `scene_builder.py` dual-licensed under `MIT OR GPL-3.0-or-later`. Release citation metadata (`CITATION.cff` and `.zenodo.json`) ships with `v0.1.1`.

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

(5) Humphrey, W.; Dalke, A.; Schulten, K. VMD: Visual molecular dynamics. *J. Mol. Graphics* **1996**, *14* (1), 33–38. DOI: 10.1016/0263-7855(96)00018-5.

(6) Pettersen, E. F.; Goddard, T. D.; Huang, C. C.; Meng, E. C.; Couch, G. S.; Croll, T. I.; Morris, J. H.; Ferrin, T. E. UCSF ChimeraX: Structure visualization for researchers, educators, and developers. *Protein Sci.* **2021**, *30* (1), 70–82. DOI: 10.1002/pro.3943.

(7) Schrödinger, LLC. *The PyMOL Molecular Graphics System*; Schrödinger, LLC: New York, NY. http://www.pymol.org (accessed Dec 2026).

(8) Blender Online Community. *Blender - a 3D modelling and rendering package*; Blender Foundation, Blender Institute: Amsterdam. https://www.blender.org (accessed Dec 2026).

(9) Johnston, B.; et al. BradyAJohnston/MolecularNodes (v520.3.0); Zenodo, **2026**. DOI: 10.5281/zenodo.6540846.

(10) Wang, X. *Beautiful Atoms (batoms)*; GitHub. https://github.com/beautiful-atoms/beautiful-atoms (accessed Dec 2026).

(11) Anthropic. *Model Context Protocol Specification*. https://modelcontextprotocol.io (accessed Dec 2026).

(12) OVITO GmbH. *ovito-mcp: Model Context Protocol Server for OVITO Pro*; PyPI. https://pypi.org/project/ovito-mcp/ (accessed Dec 2026).

(13) *ovito-mcp: Headless Community MCP Server for OVITO*; GitHub. https://github.com/wjgoarxiv/ovito-mcp (accessed Dec 2026).

(14) Motta, S.; Ranaudo, A.; Callea, L.; Santini, G. Molpylot: a shared workspace for human–AI collaboration in molecular simulation. *bioRxiv* **2026**, 2026.11.24.768932. DOI: 10.64898/2026.11.24.768932 (accessed Dec 2026).

(15) Ma, H. *chimerax-mcp: Model Context Protocol Server for UCSF ChimeraX*; GitHub. https://github.com/mahynotch/chimerax-mcp (accessed Dec 2026).

(16) Arcadia Science. *agentic-pymol: Model Context Protocol Integration for PyMOL*; GitHub. https://github.com/Arcadia-Science/agentic-pymol (accessed Dec 2026).

(17) *vmd-mcp: Headless Model Context Protocol Server for VMD*; GitHub. https://github.com/Alierkn/vmd-mcp (accessed Dec 2026).

(18) Harris, C. R.; Millman, K. J.; van der Walt, S. J.; Gommers, R.; Virtanen, P.; Cournapeau, D.; Wieser, E.; Taylor, J.; Berg, S.; Smith, N. J.; Kern, R.; Picus, M.; Hoyer, S.; van Kerkwijk, M. H.; Brett, M.; Haldane, A.; del Río, J. F.; Wiebe, M.; Peterson, P.; Gérard-Marchant, P.; Sheppard, K.; Reddy, T.; Weckesser, W.; Abbasi, H.; Gohlke, C.; Oliphant, T. E. Array programming with NumPy. *Nature* **2020**, *585* (7825), 357–362. DOI: 10.1038/s41586-020-2649-2.

(19) Virtanen, P.; Gommers, R.; Oliphant, T. E.; Haberland, M.; Reddy, T.; Cournapeau, D.; Burovski, E.; Peterson, P.; Weckesser, W.; Bright, J.; van der Walt, S. J.; Brett, M.; Wilson, J.; Millman, K. J.; Mayorov, N.; Nelson, A. R. J.; Jones, E.; Kern, R.; Larson, E.; Carey, C. J.; Polat, İ.; Feng, Y.; Moore, E. W.; VanderPlas, J.; Laxalde, D.; Perktold, J.; Cimrman, R.; Henriksen, I.; Quintero, E. A.; Harris, C. R.; Archibald, A. M.; Ribeiro, A. H.; Pedregosa, F.; van Mulbregt, P.; et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nat. Methods* **2020**, *17* (3), 261–272. DOI: 10.1038/s41592-019-0686-2.

(20) Cordero, B.; Gómez, V.; Platero-Prats, A. E.; Revés, M.; Echeverría, J.; Cremades, E.; Barragán, F.; Álvarez, S. Covalent radii revisited. *Dalton Trans.* **2008**, (21), 2832–2838. DOI: 10.1039/b801115j.

(21) Lorensen, W. E.; Cline, H. E. Marching cubes: A high resolution 3D surface construction algorithm. *ACM SIGGRAPH Comput. Graph.* **1987**, *21* (4), 163–169. DOI: 10.1145/37401.37422.

(22) Kresse, G.; Furthmüller, J. Efficient iterative schemes for ab initio total-energy calculations using a plane-wave basis set. *Phys. Rev. B* **1996**, *54* (16), 11169–11186. DOI: 10.1103/PhysRevB.54.11169.

(23) Son, M. G.; Shin, H.; Chun, H.; Kang, J. Unveiling the Local Strain-Induced Structural Degradation Mechanisms in Li Excess Manganese Cathodes. *Chem. Mater.* **2024**, *36* (22), 11065–11074. DOI: 10.1021/acs.chemmater.4c01879.

(24) Yang, Y.; Lee, S.; Kang, J. Unveiling the critical role of strain-induced local structure changes in Co–N4 single-atom catalysts for enhanced oxygen reduction and evolution reactions. *Nanoscale* **2026**, *18* (16), 8720–8730. DOI: 10.1039/d5nr04959h.

(25) Park, S.; Kang, J. Unveiling the atomic scale synthesis dynamics of lithium thiophosphate electrolytes via machine learning interatomic potentials. *Chem. Eng. J.* **2026**, *549*, 183130. DOI: 10.1016/j.cej.2026.183130.
