# Changelog

All notable changes to **ATMOS (`atmos-studio`)** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - v1.0.0 Overhaul & Layer Workspace

### Added
- **User Layer Tabs & 12-Card Self-Contained Catalog (`#146`, S4)**: Refined inspector workspace to `View | Layer 1..4 | +` (`MAX_LAYER_TABS = 4`, recording `overflow_ids` to preserve non-UI execution of legacy 5–6 layer saves), consolidated `TOOL_CATALOG` from 27 micro-cards into **12 self-contained cards** (`Build 4 / Analyze 4 / Studio 4`) with `LEGACY_TOOL_KEY_ALIASES` preserving all 27 legacy keys, and unified L1+L2 non-destructive stack (`parent_uids_hash` / `allocated_uids`, execution-order pipeline transparency).
- **`4+4` Material Finishes Disclosure & `UX-1` Welcome Gating (S4)**: Refactored Finish Gallery into `4` primary spheres (`Studio`, `Clay`, `Metallic`, `Glossy`) plus an expandable `"ATMOS & Specialty (4)"` row (`ATMOS Frosted`, `ATMOS Haze`, `ATMOS Ink`, `ATMOS Signature`) and `3` non-gallery presets (`ATMOS Brushed`, `Chalk`, `Flat`), keeping all `11` finishes valid in `Schema v1.0`. Added `UX-1` Welcome gating with 1-click scratch entry pills (`Build Slab`, `Build Molecule`, `Solvent Box`) and in-place `EditJournal` wiring for `1->1` builders (`Slab Cleave`, `On Slab Vacuum Pack`, `Standardize`).
- **Floating Studio Agent Window (`#144`, S4–S5)**: Parented `StudioAgentWindow(self)` to the main window with a native dark titlebar (excluded from Cycles renders), set `Auto-Director` **OFF** by default, added per-tab `AgentSessionState` isolation, and sandboxed `claude -p --no-session-persistence --tools ""` (isolated temp dir `--tools Read` for images).
- **Lossless `.atmos.json`, `atmos patch`, `S1`/`M2`/`UX-3`/`A2` (S5)**:
  - Lossless `.atmos.json` (`atmos.project.v1`) persistence for `layer_workspace`, `cutaway`, `z_depth_fade`, and anchor-keyed `inline_atom_alphas` without widening closed `style.v1`/`view.v1` schemas, plus `atmos patch <file>.atmos.json` and `strict` MCP validation.
  - **`S1`**: Per-axis VASP Selective Dynamics `T/F` (`a/b/c`) toggles + Z-band freeze slider with compact 3D constraint badges.
  - **`M2`**: Expanded `atmos mcp` from 6 to **8 tools** (`atmos_look`, `atmos_inspect`, `atmos_patch`, `atmos_compose`, `atmos_render` with warm Cycles reuse, `atmos_validate`, `atmos_edit`, `atmos_analyze`; `4,713` schema bytes, `~1,178` tokens `< 1,350` budget) and added `QFileSystemWatcher` on `~/.atmos/bridge/<doc_id>.json` across atomic file replacements.
  - **`UX-3`**: Coupled `1.5 px` 2D plot playhead cursor synchronized with 3D trajectory frames (click-to-jump).
  - **`A2`**: Streaming trajectory & 360° turntable animation exporter (`ffmpeg` MP4 `24 fps`/`CRF 18` or Pillow GIF/APNG fallback, zero temp PNGs, locked global `color_by` range, even dimensions, camera restore).
- **Rendering & Scaling Upgrades (S2–S3)**:
  - OpenGL **WBOIT** translucency (GL 4.1 MRT / GL 3.3 2-subpass with clean offscreen fallback), Blender Cycles **Geometry Nodes** instancing (`<= 12` objects on 48k-atom scenes), `PERSP`/`VERTICAL` scalebar & label projection parity (`< 1 px`), and transparent-BG overlay contrast (`>= 4.5:1`).
  - Wired `FrameStore` lazy trajectory loading + `np.fromstring` LAMMPS block parsing + scrub throttling, `cKDTree` adsorbate geometry summary (`< 50 ms`), persistent `relax_worker --daemon`, and CLI `--plane` import guard.
- **Project Hygiene Docs**: Updated `docs/OVERVIEW.md`, `docs/GLOSSARY.md`, `docs/user-guide.md`, `docs/cli-and-schema.md`, `docs/architecture.md`, and `skills/atmos/*` (`5,103`-byte `SKILL.md` mirrored byte-identically to `atmos_studio/skills/atmos/*`).

### Changed & Removed
- **Blender Add-on, Legacy Schema v0.1 & Finish Alias Removal (S5)**: Removed the bundled Blender N-panel add-on (`atmos_studio/addon/`, `atmos install-addon`, and `scene_builder.py` 3-way import/fallback ladders while preserving `atmos render --save-blend`), removed `upgrade_legacy_dict` / `atmos validate --upgrade` and retired finish aliases (`atmos_porcelain`, `atmos_mist`, `atmos_satin`), and switched the default `BondRules` preset to `unified` (`chemical_v2` and opt-in `legacy_v1` preserved; uncustomized defaults match CLI/MCP style & oxide CN semantics).
- **Dead-Tree & Cold-Start Cleanup (S2–S4)**: Removed redundant root `addon/` and `styles/` duplicates (keeping `atmos_studio/{styles,skills}` as packaging SSOT), deleted `_get_trimmed_bond_segments`, `compute_vector_arrows`, `inspector_modules.py`, `_AtomListModel`, `_build_dev_tab`, and `atom_lights`, and cached stylesheet `ui_scale` to reduce cold startup from `4.18 s` to `~1.09 s`.

### Fixed
- **Physics, Units, PBC & I/O P0 Fixes (S1)**: Fixed `.cube` (`e/Bohr^3`) <-> `CHGCAR` (`e`) `BOHR_TO_ANGSTROM**3` scaling and `2048`-line chunked VASP grid parsing, periodic RDF supercell invariance & 2D slab normalization, 2D slab packing `_has_clash` z-preservation, triclinic `edit_tools.minimum_image` delegation to `core.pbc.mic`, non-periodic axis vacuum checks, LAMMPS `mol-id` / `initial_charges` / negative origin round-trip, ASE 3.22 `FixScaled`, and `chemical_v2` bond cutoffs.
- **Rendering, UI Focus, Lint & Global Review Hardening (S2–S5)**: Fixed `gl_viewport.py` `ORTHO` bond normal & headless `grab()` capture, warm Cycles `ORTHO` preset reset & `render_final` `seq` validation, CPU `Auto-Preview` OFF default (`>= 8 spp`), add-on `color_by_colors` replication, `QCheckBox` `✓` contrast, `QWidget` font cascade, `Tab` inspector shortcut scoped to viewport focus, `CollapsibleSection` narrow width (`<= 240 px`), `F821`/`F811`/`B023`/`B008`/`ISC004`/`S110` lint cleanups, plus global code-review hardening across `cli.py`, `viewport3d.py`, `convert.py`, `agent_client.py`, `relax_worker.py`, `render_controller.py`, `state_history.py`, `packer.py`, `edit_journal.py`, `pipeline.py`, `semantic_query.py`, `measurements.py`, `crystallography.py`, `topology.py`, `scene_builder.py`, and `analysis_controller.py`.

## [1.0.0] - 2026-12-09

### Added
- **Declarative Schema v1.0 & Fail-Fast Validator (`atmos validate`)**:
  - Added canonical JSON Schema Draft 2020-12 definitions in `atmos_studio/schemas/style.v1.schema.json` and `atmos_studio/schemas/view.v1.schema.json`.
  - Implemented zero-dependency strict validation in `atmos_studio/core/schema.py` (`SchemaValidationError`, `validate_style_dict`, `validate_view_dict`, `upgrade_legacy_dict`) rejecting unknown/typo keys, wrong types, and non-physical parameters.
  - Added `atmos validate <files...> [--kind auto|style|view] [--upgrade] [--strict]` CLI command.
- **3D Atomic Vector Field Arrows (`atmos_studio/core/vectors.py`)**:
  - Serializes per-atom 3D vector arrays (`forces`, `momenta`, `magmoms`, `displacement`, custom array keys) across supercell `repeat` and `crop_z` in `convert.py`.
  - Synchronized instanced shaft-plus-cone arrow rendering in OpenGL 3.3 and Blender Cycles with `scale`, `min_norm`, `max_len`, `normalization`, `anchor` (`tail` / `center`), single `#RRGGBB` color, and magnitude colormaps (`viridis`, `coolwarm`, `plasma`, `cividis`, `teal_burgundy`).
  - Added CLI flags (`--vectors`, `--vector-source`, `--vector-scale`, `--vector-color`, `--vector-colormap`, `--vector-anchor`, `--vector-normalization`, `--vector-min-norm`, `--vector-max-len`, `--vector-shaft-radius`, `--vector-head-radius`, `--vector-head-fraction`, `--vector-vmin`, `--vector-vmax`), `.style.json` `vectors` block, and View-tab `Vectors` collapsible section.
- **Volumetric Isosurfaces (`atmos_studio/core/isosurface.py`)**:
  - Implemented pure-NumPy vectorized Lorensen–Cline Marching Cubes (standard 256-case lookup table, linear edge interpolation, vertex normal averaging, triclinic fractional-to-Cartesian transform) with zero external heavy dependencies (runnable inside Blender's embedded Python).
  - Supports Gaussian `.cube`/`.cub` and VASP `CHGCAR`/`AECCAR*`/`LOCPOT`/`ELFCAR` grids (with `rho(r) = data / V_cell` volume normalization for `CHGCAR`).
  - Added two-sided depth-sorted translucent OpenGL rendering and Blender Cycles Principled BSDF with `Transparent Shadow`, dual `+/-` signed lobes (default `#2B8C9E` teal and `#A63A50` burgundy), CLI flags (`--isosurface`, `--isovalue`, `--iso-dual`, `--iso-alpha`, `--iso-pos-color`, `--iso-neg-color`, `--iso-style`, `--iso-source`, `--iso-format`, `--iso-stride`, `--iso-normalize-volume`), `.style.json` `isosurfaces` block, and View-tab `Isosurfaces` collapsible section.
- **Showcase Specimens & Agent Integration**:
  - Added `examples/dilab_specimens/04_co_pt111_chgdiff/` (66-atom `CO/Pt(111)` `(40x36x56)` `Δρ` `.cube`) and `examples/dilab_specimens/05_co_pt111_mlip_forces/` (`CO/Pt(111)` MLIP relaxation force vectors).
  - Updated `skills/atmos/SKILL.md`, `atmos_studio/skills/atmos/SKILL.md`, and Agent slash commands (`/vectors`, `/isosurface`, `/validate`).
  - Curated 6 Built-in Examples in `DocumentPillButton -> Built-in Examples` (`Li2MnO3 · Polyhedra`, `CO/Pt(111) · Δρ`, `CO/Pt(111) · Forces`, `Co-N4 SAC · Emitter`, `NEB Trajectory (5f)`, `Li-P-S MD · Synthesis`).
- **Reproducible Benchmarks & Documentation**:
  - Added protocol-locked benchmark suite (`benchmarks/protocol.json`, `benchmarks/benchmark_atmos.py`, `benchmarks/plot_benchmarks.py`) covering `10^2`–`10^5+` atom scaling, `120^3`–`240^3` Marching Cubes, warm Cycles daemon vs. cold CLI, and comparative external visualization baselines.
  - Added `docs/` (`docs/README.md`, `docs/user-guide.md`, `docs/cli-and-schema.md`, `docs/architecture.md`) and `CHANGELOG.md`.

### Changed
- **PySide6 + OpenGL 3.3 Core Unification & Modularization**:
  - Removed legacy Tkinter GUI (`atmos_studio/gui.py` and `--tk` CLI flag); unified desktop Studio solely on `PySide6 + OpenGL 3.3`.
  - Split `qt_gui/window.py` into five mixins (`ui_builders.py`, `scene_controller.py`, `render_controller.py`, `agent_controller.py`, `state_history.py`) plus a lean orchestrator.
- **60 Hz Viewport & UI Hot-Path Optimizations**:
  - Vectorized `ViewportScene.from_neutral_dict` element/site LUT caching and `_get_unified_bond_instances()` (`23,328`-atom FCC Cu in `45.90 ms`, bond pack `13.79 ms`).
  - Added granular `mark_dirty(...)`, `glBufferSubData` capacity-watermark VBO reuse, relaxed drag depth-sorting (`dot >= 0.990`), Adaptive Drag LOD (`>20k` atoms & `>50k` bonds -> `415.1 FPS` on `108,000`-atom Cu), trajectory bond mode (`Auto` / `Dynamic` / `Fixed`), and background-thread structure serialization for Cycles previews.
- **Desktop Studio UI & UX**:
  - Parameterized `build_dark_stylesheet(ui_scale)` (`0.90` / `1.00` / `1.15`, `Ctrl++` / `Ctrl+-` / `Ctrl+0`), top bar with 4 centered mode tabs (`View`, `Lighting`, `Selection`, `Agent`) + right-side `Render | ⌄` split button opening the 5th `Render` inspector page, `CollapsibleSection` accordions, hover atom tooltips, `Tab` fullscreen canvas toggle, customizable draggable right-click `Favorites` hotbar, `Selection`-tab coordinate table & `AtomContextPopover`, render-frame passepartout guide, and `QSettings("DILabPNU", "ATMOS")` persistence.
- **Platform Support & Package Metadata**:
  - Desktop GUI and CI target **Windows** (`windows-latest`, Python 3.10 & 3.12), **macOS** (`macos-latest`, Python 3.12), and **Linux headless** (`ubuntu-latest`, Python 3.12, zero Qt/OpenGL). (Note: the initial 2026-12-09 entry erroneously stated `ubuntu-latest` was dropped; `.github/workflows/ci.yml` includes `headless-linux` on `ubuntu-latest`.)
  - `AtomicStudioQtWindow` (`qt_gui/window.py`) now composes **17** mixin controllers (grown from the initial 5).
  - Bumped version to `1.0.0` across `pyproject.toml`, `atmos_studio/__init__.py`, Blender add-on (`atmos_studio/addon/atmos_studio/__init__.py`), `CITATION.cff`, `.zenodo.json`, and `plugin.json`.
  - All `v1.0.0` features (including Studio Agent, Batch Render, and Top+Side Dual-View) remain 100% open and free under the MIT license.

### Fixed
- Enforced `QSurfaceFormat` `4x MSAA` directly on `AtomicGLViewport.__init__` (`gl_viewport.py`) and in `tests/test_viewport_cycles_parity.py`, preventing `0x MSAA` parity regressions (`atoms_ortho_cell` restored from `IoU = 0.8792` to `IoU = 0.9732, cerr = 0.18 px` regardless of `QApplication` initialization order).
- Fixed undeclared `uKeyLightDir` uniform in `_POLY_FRAG`, synchronized `_framing_points` vs. `compute_framing_points` across OpenGL and Blender Cycles (`17/17` geometry/camera parity cases passing at `IoU = 0.9732–1.0000`, `cerr <= 0.40 px`), and resolved Win32 ConPTY console handle inheritance issues on GUI startup.

## [0.1.0] - 2026-12-01

### Added
- Initial release of ATMOS (`atmos-studio`) featuring ASE structure conversion, Blender Cycles rendering (`scene_builder.py`, `--preview-server` daemon), Blender N-panel add-on, PySide6 + OpenGL 3.3 desktop viewport, coordination polyhedra, atom light sources with radial glow halos, Bokeh depth of field, Studio Agent tab, and DI Lab specimens `01`–`03`.
