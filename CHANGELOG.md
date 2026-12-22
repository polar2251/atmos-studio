# Changelog

All notable changes to **ATMOS (`atmos-studio`)** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - v1.0.0 Branch Hygiene & Layer Workspace

### Added
- **User Layer Tabs & 27-Tool Scrollable Catalog (`#146`)**: Replaced fixed tabs with `View | Layer 1..6 | +` user Layer tabs, scrollable `ToolCatalogWidget`, unified L1+L2 non-destructive stack (`parent_uids_hash` / `allocated_uids`), Undo/Redo, and `.atmos.json` `disabled_layers` persistence.
- **Floating Studio Agent Window (`#144`)**: Detached movable/resizable/minimizable `StudioAgentWindow` excluded from Cycles renders, with refined dark-slate UI contrast.
- **Material Finishes Expansion**: Expanded to 11 finishes total — 8 gallery spheres (`Studio`, `Clay`, `Metallic`, `Glossy`, `ATMOS Frosted`, `ATMOS Haze`, `ATMOS Ink`, `ATMOS Signature`) plus 3 non-gallery presets (`ATMOS Brushed`, `Chalk`, `Flat`).
- **Project Hygiene Docs**: Added `docs/OVERVIEW.md` and `docs/GLOSSARY.md` synchronized with live metrics (`17` window mixins, `3,756`-byte `MCP_TOOLS` schema including `boundary` on `atmos_inspect`, `5,098`-byte `SKILL.md`, `~/.atmos/bridge/<doc_id>.json` primary bridge).

### Fixed
- **Global Code-Review Hardening**: Fixed `cli.py` `UnboundLocalError` on `--texture`, delegated `viewport3d.minimum_image_vector` to `core/pbc.mic` (hexagonal/triclinic MIC accuracy + singular Gram guard), `convert.py` `data.*` detection & double `type_map` remap, `compute_neb_profile` UID force alignment, `core/agent_client.py` `run_cli_raw` JSON rejection & subcommand/flag allowlist, Windows PowerShell env-var login launcher, API key redaction in `agent_client.py`/`agent_log.py`, `relax_worker.py` `weights_only=True`-first MACE inspect with explicit trust confirmation, `render_controller.py` locked `_preview_seq` & late-cancel/closeEvent safety, `state_history.py` `try...finally` `blockSignals` & `boundary_changed` camera restore, `packer.py` finite density/`None`/`next_uid` handling, `edit_journal.py` `velocities` & 3D `magmoms` invalidation, `pipeline.py` strict boolean `enabled`, `semantic_query.py` `origin: None`, `measurements.py` `Sequence` import & `cKDTree` neighbor scaling, `crystallography.py` `cKDTree`/chunked `analyze_polyhedra`, `topology.py` `n_img` cap 6 + warning, `scene_builder.py` `mat_bond_oi_*` warm rebuild guard, `gl_viewport.py` `_build_click_timer` cleanup & guarded `glBindFramebuffer`, `analysis_controller.py` `bond_rules` cache key & worker snapshots, `core/__init__.py` `_SLAB_BUILDER_EXPORTS` + `PLE0604`, and removal of unused legacy deck/visitor UI code.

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
  - Added protocol-locked benchmark suite (`benchmarks/protocol.json`, `benchmarks/benchmark_atmos.py`, `benchmarks/plot_benchmarks.py`) covering `10^2`–`10^5+` atom scaling, `120^3`–`240^3` Marching Cubes, warm Cycles daemon vs. cold CLI, and comparison against OVITO and ASE.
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
  - Bumped version to `1.0.0` across `pyproject.toml`, `atmos_studio/__init__.py`, Blender add-on (`addon/atmos_studio/__init__.py` & `atmos_studio/addon/atmos_studio/__init__.py`), `CITATION.cff`, `.zenodo.json`, and `plugin.json`.
  - All `v1.0.0` features (including Studio Agent, Batch Render, and Top+Side Dual-View) remain 100% open and free under the MIT license.

### Fixed
- Enforced `QSurfaceFormat` `4x MSAA` directly on `AtomicGLViewport.__init__` (`gl_viewport.py`) and in `tests/test_viewport_cycles_parity.py`, preventing `0x MSAA` parity regressions (`atoms_ortho_cell` restored from `IoU = 0.8792` to `IoU = 0.9732, cerr = 0.18 px` regardless of `QApplication` initialization order).
- Fixed undeclared `uKeyLightDir` uniform in `_POLY_FRAG`, synchronized `_framing_points` vs. `compute_framing_points` across OpenGL and Blender Cycles (`17/17` geometry/camera parity cases passing at `IoU = 0.9732–1.0000`, `cerr <= 0.40 px`), and resolved Win32 ConPTY console handle inheritance issues on GUI startup.

## [0.1.0] - 2026-12-01

### Added
- Initial release of ATMOS (`atmos-studio`) featuring ASE structure conversion, Blender Cycles rendering (`scene_builder.py`, `--preview-server` daemon), Blender N-panel add-on, PySide6 + OpenGL 3.3 desktop viewport, coordination polyhedra, atom light sources with radial glow halos, Bokeh depth of field, Studio Agent tab, and DI Lab specimens `01`–`03`.
