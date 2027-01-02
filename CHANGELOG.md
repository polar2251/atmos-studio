# Changelog

All notable changes to **ATMOS (`atmos-studio`)** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). ATMOS stays on the `0.x` track (shared with KANG-D3) until the `Schema v1.0` files and the 9-tool MCP surface are frozen.

## [Unreleased]

### Added
- **Release update notifications & `atmos update` (`core/update_checker.py`, `cli.py`, `mcp_server.py`, `qt_gui/`)**:
  - Non-blocking 24-hour cached GitHub Releases / PyPI version check (`~/.atmos/update_check.json` with 1-hour offline backoff; auto-disabled under `CI`, `ATMOS_NO_UPDATE_CHECK=1`, and test runners).
  - Surfaces concise notifications once per session in MCP tool replies (`update_notice`), interactive TTY CLI runs (`stderr` only, never `--json`), Desktop GUI top bar (`Update vX.Y.Z` pill + `Check for Updates...` menu), and standalone `atmos-review` shared drop-box bundles (`BUNDLE_VERSION`).
  - `atmos update [--check] [--no-skills] [--pip] [--json]` upgrades `atmos-studio` via `pip` or `uv` (protecting editable git checkouts by default and guiding standalone `.exe`/`.app` builds to GitHub Releases) and automatically refreshes already-installed agent skills (`atmos` and opt-in `atmos-review`).
- **Opt-in `atmos-review` dogfooding & shared review-bank skill (`skills/atmos-review/`, `atmos install-skill --with-review` / `--export-bundle`)**:
  - 2-track workflow (lightweight ATMOS-first dogfood logging + explicit deep audit, triage, and unused-feature tracking) backed by a zero-dependency stdlib CLI (`scripts/review_bank.py`) with exclusive lockfile atomic writes and UID-keyed sync.
  - Tracks 4-axis findings (`Bug`, `Missing`, `Improve`, `Unused`), canonical ATMOS feature usage counts (`Prune-Candidate` surfacing), auto-anonymized per-reviewer shared-drive drop-box logs (`reviews/<name>.md`), idempotent central hub `sync`, and standalone colleague install bundle export (`.zip` + `install.py`/`.ps1`/`.sh`).
- **CG → AA backmapping polymer & block-copolymer builder (`core/polymer_builder.py`)**:
  - Force-field-free 3-stage pipeline (1-bead-per-monomer soft-core CG packing/relaxation → exact geometric AA backmapping → 3-pass L-BFGS bond/angle/ring/steric relaxation, with pure-NumPy L-BFGS & cell-list fallbacks when SciPy is absent).
  - 9 built-in battery/materials monomers (`PE`, `PP`, `PIB`, `PS`, `PCHE`, `PTFE`, `PVDF`, `PEO`, `PAA`), block-copolymer DSL (e.g. `PS3-b-PIB20-b-PS3`), multi-species blends (`mol_id`, `mol_type`), tacticity (`atactic`/`isotactic`/`syndiotactic`), end-cap modes (`auto`/`H`/`F`), and `x_range`/`y_range`/`z_range` nanoribbon/droplet confinement.
  - Exposed via `build_polymer_box` (Python API), `build_polymer` op in MCP `atmos_edit`, and `atmos build polymer` CLI (`--list-monomers`, `--chain`, `--density`/`--box`, `--x-range`/`--y-range`/`--z-range`).
- **Interface & sandwich builders (Python API, MCP `atmos_edit`, `atmos build` CLI)**:
  - `packer.py`: optional `x_range` / `y_range` / `z_range` Cartesian subregion packing for nanoribbons and droplets in both the built-in periodic packer and external `packmol`.
  - `slab_builder.py`: `hydroxylate_slab` (tilted `-OH` capping on exposed oxide surface oxygens with farthest-point partial coverage, clash-avoiding azimuth scan, optional `strip_outer_metal` for charge-neutral Gibbsite terminations, and c-wrap handling) and `assemble_sandwich` (`bottom_slab + film + top_slab + vacuum` periodic assembly with mirrored top slab, `region`/`mol_id` tags, outer-layer constraints, and cross-region clearance check).
  - `atmos build {slab,hydroxylate,pack,sandwich}` headless CLI subcommands and `hydroxylate_slab` / `assemble_sandwich` ops in MCP `atmos_edit`.
- **Trajectory MP4 from MCP and CLI**: `atmos_compose(out="*.mp4")` and `atmos compose -o traj.mp4 [--fps N] [--stride N]` encode every (or every Nth) frame as H.264 with one locked camera, using the fast or Cycles engine.
- **Adsorbates by connectivity**: on oxides and other non-metallic substrates `look` / `inspect --check` now find molecules by covalent connectivity, so surface -OH stays with the slab. `geometry` gains `adsorbate_count`, `adsorbate_formula`, `adsorbate_indices_truncated` and, above 128 atoms, lossless `adsorbate_index_ranges`.
- **Confined sandwiches**: two slabs with molecules between them report `motif: "confined_sandwich"`, `bottom_slab_z_range`, `top_slab_z_range`, `confined_z_range` and `inter_slab_gap_A`. `system_class` stays `slab`.
- **`look` framing**: `--crop-z auto|none|BOT,TOP|ZMIN:ZMAX` (auto when c-axis vacuum exceeds 40% of the cell) and `--side-axis auto|a|b`. The caption and the `framing` JSON block still give the full cell height and vacuum.
- **`compose` inputs**: several files in one call (one panel each), `--type-map`, `--lammps-style`, `--crop-z`, `--align-z none|min|center|substrate` and `--align-bottom`. Alignment moves the camera only. Skipped files are listed with their reasons. A trajectory in a file list contributes its last frame.
- **MCP**: `type_map` / `lammps_style` on look, inspect, compose and render; `crop_z` and `side_axis` on look; `crop_z`, `align_z` and a `source` array on compose.
- **Display options for large molecular systems** on `look`, `compose`, `render` and their MCP tools: `--hide-h` (only H bonded to carbon; -OH and water stay), `--h-scale F`, `--color-by element|lammps_type|mol_id`, `--united-atom` and `--slice-z auto|none|ZMIN:ZMAX`. They change opacity, radius and color only, never the atoms; `--slice-z` also drops the coordination polyhedra of hidden atoms. `--legend` names LAMMPS types and molecules when they set the colors.
- **Sandwich cutaway**: the Top panel of `look` hides the upper slab of a confined sandwich and says so in its title. Use `--slice-z none` to keep it.
- `--unwrap-molecules` as an alias of `--unwrap`.
- **`compose`**: `--unwrap` / `--no-wrap`, a legend card shared by all panels when LAMMPS types set the colors (`--no-legend` removes it, `--legend` adds an element or molecule legend for other colorings), and a `[top slab hidden]` note in the caption when `--slice-z auto` hides a slab. The MCP tool takes `unwrap`, `no_wrap` and `legend`.
- **Diagnostics**: `HH_CONTACT` for non-bonded, non-geminal H-H pairs (warning below 1.5 Å when one H is on carbon, error below 1.0 Å for any pair), `OVERCOORDINATION` for hypervalent organic carbons (`deg > 4`) and carbon-bonded hydrogens (`deg > 1`) among pure non-metals, and `SLAB_WRAPS_PBC` when a slab crosses the cell face along c. `geometry` gains `slab_wraps_pbc_z`, `vacuum.center_frac` and `vacuum.slab_center_frac` (the value to use for VASP `DIPOL`).
- `recommended_render_argv` next to `recommended_render_cmd`.

### Changed
- **Smooth trajectory playback**: playback follows a wall clock (about 5 s per loop, 4–24 source frames per second, previously a fixed 350 ms per frame) and draws display-only in-between positions at screen rate. Selection, analysis and export still use the exact source frames.
- `imageio-ffmpeg` is now a runtime dependency, so MP4 export works without a separate ffmpeg installation.
- **`substrate_top_z`** is now the real top of the lower slab, including its -OH, for oxides and sandwiches. It used to be a height inside the slab, or the top of the upper slab. Metal slabs keep their previous values.
- `adsorbate_indices` lists up to 128 atoms (was 12 in `look`, 24 in `summarize_structure_geometry`), and is an empty list for a clean oxide.
- `look` crops tall vacuum and views slabs along their wider side by default; use `--crop-z none --side-axis a` for the previous framing.
- `compose` chooses the crop per panel instead of reusing the first panel's.

### Fixed
- **Polymer ring-piercing, phenyl planarity, QA guards, sandwich `mol_type`, and EXTXYZ `mol_id`**: replaced Stage-2 180-atom clearance window in `core/polymer_builder.py` with a global O(1) periodic spatial hash + 3D Möller-Trumbore ring-piercing rejection (all backbones placed before bulky rings), added first-order improper-volume planarity terms (`Ph`/`COOH`, phenyl RMSD `< 0.02 Å`) and `min_heavy_nb_a` / `max_bond_err_a` / `n_ring_piercings` QA guards, preserved `film["scalars"]["mol_type"]` in `assemble_sandwich` (`0` on slabs, `>=1` on film), and kept `mol_id` snake_case in `.extxyz` exports (mapping to `mol-id` only in the LAMMPS `.data` writer).
- Desktop MP4 export no longer switches to GIF when ffmpeg is missing from `PATH`.
- `--color-by lammps_type` and `--united-atom` leave a metal-containing substrate in its element colors, as `mol_id` already did, and the type legend counts only visible atoms.
- The Focus panel of `look` draws the atoms of a reported contact even when `--hide-h` or `--united-atom` hides them elsewhere.
- `substrate_top_z` is the surface layer, not the wrapped bottom layer, when a slab crosses the cell face along c.
- **Energy and forces no longer outlive an edit**: changing atoms, positions or the cell removes them, so exported `.extxyz` files cannot carry labels of the unedited structure. `make_supercell`, `--replicate` and GUI supercells multiply the energy by the number of copies; structures cut by a slice, a crop or a fractional boundary are exported without energy and forces, with a note.
- **Element slabs of general facets**: `build_slab` cut the wrong plane for facets without a dedicated ASE builder, such as Cu(211), Al(311), Fe(210) and Si(110). They now have the right plane, on the most compact surface cell. Rebuild slabs of these facets made with earlier versions.
- hcp (10-10) slabs no longer fail; `ny` is rounded up to an even number.
- `cleave_surface` reduces indices such as (222) to (111) instead of leaving out atoms, and says that its vacuum is added on each side.
- **Surfaces of polar and chiral crystals**: `cleave_surface` and custom-crystal slabs put the (h k l) side on top, also for negative indices such as (00-1), and no longer mirror the crystal for some indices or for left-handed cells. Saved projects keep the surfaces they were made with.
- "Fix bottom N layers" starts at the real bottom of a slab that crosses the cell face, and no longer treats closely spaced planes as one layer. `fix_bottom_layers` of `build_slab` counts the same layers as `layers`.
- Slabs without a third lattice vector (ASE `fcc111` without vacuum) keep their in-plane periodicity: an empty, non-periodic vector is added with a warning. Relaxation rejects such a cell when it is passed directly.
- The fast renderer no longer draws half a two-color bond next to a hidden atom; Cycles already left these out.
- `recommended_render_cmd` keeps every non-default input option (`--type-map`, `--lammps-style`, `--format`, `--replicate`, `--boundary`, `--index`, `--no-wrap`, `--unwrap`, `--dimers`, `--style`, `--crop-z`) and quotes them for the current shell.
- A LAMMPS type map no longer renumbers elements in files that already contain real elements (e.g. `8:H` turned oxygen into hydrogen in `.extxyz`), including dumps with an `element` column. It is ignored with a warning.
- Negative `--crop-z` margins reach Blender, and the GUI accepts the same crop forms as the CLI.
- The semantic query `adsorbate` returns the same atoms as `geometry` on oxides.

## [0.1.1] - 2027-01-01

### Added
- **Native macOS standalone packaging**: `atmos install-desktop --build-app --dmg` builds a signed Apple Silicon `AtmosStudio.app` bundle (with `.icns` conversion via `iconutil`, `Info.plist` Retina metadata, `-psn_` Finder argument stripping, and Desktop/`~/Applications` symlinks) and packages a drag-to-Applications `.dmg` (`#173`).
- **Release binaries workflow**: `.github/workflows/release-binaries.yml` builds and smoke-tests standalone Windows `.zip` and macOS `.dmg` archives on `v*` tag pushes and attaches `SHA256SUMS.txt` (`#174`).
- **Offline logo generator**: `tools/render_app_logo.py` renders `logo.png` (512 px) and multi-size `logo.ico` from the Cycles emblem (`#172`).

### Changed
- **Welcome emblem & Finish Gallery**: Pre-baked 96 Cycles RGBA frames across all 8 Finish Gallery finishes (`Ru–O–N–H` using ATMOS's default palette, balanced radii, and `bicolor_split="surface"`) with zero runtime Blender startup cost; replaced the collapsed `"ATMOS & Specialty (4)"` toggle with two always-visible 4-sphere rows (`Core` + `ATMOS`) (`#169`, `#170`, `#171`).
- **App icon**: Refreshed `logo.png` and `logo.ico` to the brighter Luminous Slate `Ru–O–N–H` Cycles render with clean straight-alpha edges (`#172`).
- **MCP demo transcripts & paper**: Re-recorded 3-run clean-GPU `atmos mcp` stdio sessions (`v0.1.1` `serverInfo.version`, median reported in main text and all 3 runs archived in SI), aligned manuscript `gui_mode` / vacuum threshold / license wording, and removed superseded draft manuscripts.

## [0.1.0] - 2027-01-01

First tagged public release. Earlier entries below describe untagged internal builds; their `1.0.0` and `0.1.0` labels were development names and were never published as releases.

### Added
- **Headless figure compiler**: `atmos render` compiles Blender Cycles figures from closed `Schema v1.0` contracts (`style.v1`, `view.v1`, `atmos.project.v1`) with a warm Cycles worker, periodic inorganic support (beveled polyhedra, homonuclear dimers, dual-sign `CHGCAR`/`.cube` isosurfaces, vector arrows, finishes, DOF), and `atmos validate` fail-fast checks.
- **9-tool `atmos mcp` server** (zero extra dependencies, stdio JSON-RPC 2.0): `atmos_look`, `atmos_inspect`, `atmos_patch`, `atmos_compose`, `atmos_render`, `atmos_validate`, `atmos_edit`, `atmos_analyze`, `atmos_gui`, with typed `atmos_edit` ops and typo hints (`#160`, `#161`).
- **Research Profile `gui_mode`** (`auto`, `headless`, `on_request`, `on_edit`; `auto` resolves to `headless`, invalid local values fail closed to `headless`) surfaced in `atmos profile`, `atmos_inspect(include_profile=True)`, and `atmos_gui(action="status")` (`#161`).
- **Optional PySide6 + OpenGL 3.3 companion**: slim 3-tab workspace, user layer tabs, Split Compare with bidirectional camera sync, data drawer, and `bridge.v2` live sync with the MCP server.
- **Paper assets**: JCIM manuscript, Supporting Information, 600 DPI figures, and live `atmos mcp` demo transcripts for `Li2MnO3` and `CO/Pt(111)` (`#162`–`#165`).

### Changed
- Thick-slab vacuum classification combines the fractional gap test with a dominant absolute gap test (`>= 5.5 Å` and `>= 1.5×` the second-largest gap), removing false negatives on thick slabs without flagging layered bulk (`#161`).
- Duplicate GUI bars removed, Split Compare viewports aligned, and the startup screen reduced to the empty canvas (`#158`, `#159`).

### Removed
- Bundled Blender N-panel add-on, legacy schema `v0.1` upgrade path, retired finish aliases, and the Tkinter GUI (`#155`).

### Fixed
- Split Compare snapshots keep the main viewport's DOF f-stop, focus point, exact framing, viewport quality, drag LOD, render-frame guide, and backdrop; undo and viewport rebuilds no longer drop the f-stop (`#166`).

## Internal build: Overhaul & Layer Workspace (2026-12, untagged)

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

## Internal build 2026-12-09 (labeled `1.0.0` during development, untagged)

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

## Internal prototype 2026-12-01 (labeled `0.1.0` during development, untagged)

### Added
- Initial internal prototype of ATMOS (`atmos-studio`) featuring ASE structure conversion, Blender Cycles rendering (`scene_builder.py`, `--preview-server` daemon), Blender N-panel add-on, PySide6 + OpenGL 3.3 desktop viewport, coordination polyhedra, atom light sources with radial glow halos, Bokeh depth of field, Studio Agent tab, and DI Lab specimens `01`–`03`.
