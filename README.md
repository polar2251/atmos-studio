<p align="center">
  <img src="atmos_studio/assets/logo.png" width="112" alt="ATMOS Icon">
</p>

<h1 align="center">ATMOS</h1>

<p align="center">
  <strong>Atomic Modeling Studio</strong> (<code>atmos-studio</code> v1.0.0) &mdash; 100% open-source scriptable atomic &amp; crystal structure studio combining a <strong>60 Hz-targeted PySide6 + OpenGL 3.3</strong> interactive viewport, a <strong>persistent headless Blender Cycles</strong> raytracing engine, <strong>3D atomic vector fields</strong>, <strong>pure-NumPy volumetric isosurfaces</strong>, strict <strong>v1.0 JSON schemas</strong>, and an embedded <strong>Studio Agent</strong>.<br>
  <sub>Maintained at <a href="https://github.com/polar2251/atmos-studio">polar2251/atmos-studio</a> &middot; DI Lab Organization Mirror: <a href="https://github.com/dilab-pnu/atmos">dilab-pnu/atmos</a></sub>
</p>

<p align="center">
  <a href="https://github.com/polar2251/atmos-studio/actions/workflows/ci.yml"><img src="https://github.com/polar2251/atmos-studio/actions/workflows/ci.yml/badge.svg" alt="CI Status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-1E7A56.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Version-1.0.0-356996.svg" alt="Version 1.0.0">
  <img src="https://img.shields.io/badge/Platforms-Windows%20%7C%20macOS%20%7C%20Linux%20(headless)-2B8C9E.svg" alt="Windows | macOS | Linux (headless)">
  <img src="https://img.shields.io/badge/Python-3.10%2B-356996.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Blender-4.x%20%7C%205.x-2B8C9E.svg" alt="Blender 4.x | 5.x">
</p>

<p align="center">
  <img src="examples/renders/fcc_cu_bulk.png" width="30%" alt="FCC Cu bulk">
  <img src="examples/renders/water_box.png" width="30%" alt="Periodic water box">
  <img src="examples/renders/co_on_pt111.png" width="30%" alt="CO on Pt(111) slab">
</p>

## Documentation

- **[Documentation Index](docs/README.md)** &middot; **[Desktop Studio User Guide](docs/user-guide.md)** &middot; **[CLI & Schema v1.0 Reference](docs/cli-and-schema.md)** &middot; **[Architecture & Benchmarks](docs/architecture.md)** &middot; **[Changelog](CHANGELOG.md)**

---

## Featured Specimens ([DI Lab @ PNU](https://dilab-pnu.github.io/))

The showcase presets in [`examples/dilab_specimens/`](examples/dilab_specimens/) produce deterministic Cycles renders and OpenGL 3.3 previews from validated `.style.json` + `.view.json` pairs:

<table>
  <tr>
    <td align="center" width="33%">
      <img src="examples/renders/specimen_01_li2mno3.png" width="100%" alt="Monoclinic Li2MnO3 (C2/m)"><br>
      <strong>01 · Li<sub>2</sub>MnO<sub>3</sub> (C2/m)</strong><br>
      <sub>Wyckoff <code>site_colors</code>, beveled <code>MnO<sub>6</sub></code> octahedra + edges, grazing rim lighting, <code>PERSP</code> DoF</sub>
    </td>
    <td align="center" width="33%">
      <img src="examples/renders/specimen_02_lips_md.png" width="100%" alt="Li2S + PxSy Reactive Melt Synthesis MD"><br>
      <strong>02 · Li<sub>2</sub>S + P<sub>x</sub>S<sub>y</sub> MD</strong><br>
      <sub>Site-differentiated S (<code>S_cryst</code>/<code>S_melt</code>), selective P–S bonds, shallow <code>PERSP</code> bokeh</sub>
    </td>
    <td align="center" width="33%">
      <img src="examples/renders/specimen_03_con4_sac.png" width="100%" alt="Planar Co-N4 Single-Atom Catalyst on Graphene"><br>
      <strong>03 · Co–N<sub>4</sub> / Graphene SAC</strong><br>
      <sub>Co point light + radial glow halo, <code>bicolor_split: "surface"</code>, <code>pair_radii</code>, pinpoint spot</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="examples/renders/specimen_04_co_pt111_chgdiff.png" width="76%" alt="CO/Pt(111) Differential Charge Density Isosurface"><br>
      <strong>04 · CO/Pt(111) &Delta;&rho; Isosurface</strong><br>
      <sub>Dual <code>&plusmn;0.015</code> e/Bohr<sup>3</sup> Marching Cubes lobes (<code>#2B8C9E</code> / <code>#A63A50</code>), <code>Transparent Shadow</code>, <code>PERSP</code> f/4.0 DoF</sub>
    </td>
    <td align="center" width="50%">
      <img src="examples/renders/specimen_05_co_pt111_mlip_forces.png" width="76%" alt="CO/Pt(111) MLIP 3D Force Vectors"><br>
      <strong>05 · CO/Pt(111) MLIP Force Vectors</strong><br>
      <sub>3D force arrows (<code>teal_burgundy</code>, <code>tail</code> anchor), hybrid VdW slab + Ball-and-Stick CO</sub>
    </td>
  </tr>
</table>

```bash
# Launch any specimen interactively in the Desktop GUI (companion .style.json & .view.json auto-load)
atmos gui examples/dilab_specimens/04_co_pt111_chgdiff/04_co_pt111_chgdiff.cube

# Or validate schemas and reproduce the Cycles figure headlessly
atmos validate --strict examples/dilab_specimens/05_co_pt111_mlip_forces/*.json
atmos render examples/dilab_specimens/05_co_pt111_mlip_forces/05_co_pt111_mlip_forces.extxyz \
  --style examples/dilab_specimens/05_co_pt111_mlip_forces/05_co_pt111_mlip_forces.style.json \
  --view examples/dilab_specimens/05_co_pt111_mlip_forces/05_co_pt111_mlip_forces.view.json \
  -o co_pt111_forces.png
```

---

## Core Capabilities (`v1.0.0` — 100% Open & Free)

- **60 Hz OpenGL 3.3 Viewport ↔ Blender Cycles Parity**: Instanced quadric sphere and cylinder impostors with `4x MSAA`, Adaptive Drag LOD (`>20k` atoms & `>50k` bonds), and a persistent warm Blender Cycles `--preview-server` daemon. Across 17 automated geometry, camera, vector, and isosurface tests (`tests/test_viewport_cycles_parity.py`), OpenGL and Cycles match with **IoU = 0.9732–1.0000** and **centroid error <= 0.40 px**.
- **Strict Declarative Schema v1.0 & `atmos validate`**: Closed JSON Schema Draft 2020-12 contracts (`style.v1.schema.json`, `view.v1.schema.json`) validated by a zero-dependency fail-fast validator (`atmos_studio/core/schema.py`, `atmos validate --strict`), with explicit `upgrade_legacy_dict` migration from `v0.1`.
- **3D Atomic Vector Field Arrows**: Serializes `forces`, `momenta`, `magmoms` (promoting scalars to `[0, 0, m]`), `displacement`, and custom arrays across supercell `repeat` and `crop_z`, rendering synchronized shaft-plus-cone arrows in OpenGL 3.3 and Blender Cycles with `tail`/`center` anchors, normalization modes, and academic colormaps (`teal_burgundy`, `viridis`, `coolwarm`, `plasma`, `cividis`).
- **Pure-NumPy Volumetric Isosurfaces**: Self-contained vectorized Lorensen–Cline Marching Cubes (`atmos_studio/core/isosurface.py`, zero `scikit-image` dependency so it runs inside Blender's embedded Python) supporting Gaussian `.cube`/`.cub` and VASP `CHGCAR`/`AECCAR*`/`LOCPOT`/`ELFCAR` (`rho(r) = data / V_cell` volume normalization), dual `+/-` translucent lobes, and Cycles `Transparent Shadow`.
- **Coordination Polyhedra, VdW Modes & Surface-Split Bonds**: Transition-metal coordination polyhedra (`--polyhedra`) with beveled faces, dark edges, and internal center bonds; global and per-atom **Van der Waals** (Cordero 2008 / Bondi–Mantina–Alvarez), **Ball and Stick**, and **Licorice** modes; surface finishes (**Studio**, **Chalk**, **Flat**, **Metallic**, **Glossy**); site-label overrides; and surface-split bicolor bonds.
- **Atom Light Sources, Radial Halo & Bokeh DOF**: Colored per-atom/element Cycles point lights with optical radial halos, focal plane locking (`PERSP` or `ORTHO`), `AgX` tone mapping, **Top + Side Dual-View** stitching, and **Batch Folder Render**.
- **Embedded Studio Agent, Headless Visual-Loop (`atmos look`), 1-Line `atmos patch`, Multi-Panel `atmos compose` & Zero-Dependency MCP (`atmos mcp`)**: Headless `atmos look --auto --check` renders a `768×768` 2×2 physics-annotated contact sheet (`Top`/`Side`/`Iso`/`Auto-Focus`, `104.4 ms` median) with deterministic PBC `CLASH`, `VACUUM_THIN`, `WRAP_SPLIT`, `FLOATING_ATOM`, `ADSORBATE_BURIED`, and `FORCE_SPIKE` overlays. `atmos patch` applies schema-validated 1-line style/view/atom edits with `difflib` fuzzy typo hints. `atmos compose` scans folders or trajectories, filters broken/clashing frames, locks one shared camera and scale across panels, and stitches `(a)–(d)` 300 DPI PNG/PDF figures without Blender. `atmos mcp` (`atmos-mcp`) serves 6 compact declarative tools (`atmos_look`, `atmos_inspect`, `atmos_patch`, `atmos_compose`, `atmos_render`, `atmos_validate`; `~906` schema tokens, zero external dependencies) over JSON-RPC 2.0 stdio for **Antigravity**, **Claude Code**, **Codex**, and **Cursor**, alongside `skills/atmos/SKILL.md` (`<= 5 KB`).
- **AI-Led Studio Director, Semantic Queries & Research Profile Memory (Zero Viewport Clutter)**: Rather than obstructing the 3D canvas with floating overlays, all AI-led capabilities live cleanly inside the right-side `Agent` tab, modal `Profile` dialog, CLI, and MCP: (1) local `< 50 ms` **Structure Findings** & boolean PBC **Semantic Query Engine** (`elem=Mn & cn<6`, `within(adsorbate, 2.8)`, `top_layers=2`, `force>0.2`), (2) **Guide Me** interactive **Grill-Me Proposal Cards** (`★ Recommended` + 1-click `Accept Recommended` + dynamic AI `propose_choices` cards), (3) **Reference Figure Style Cloner** (`Ref` button or `Ctrl+V` image paste stitching `[TARGET REFERENCE | CURRENT RENDER]`), (4) **Auto-Director** bounded 3-round visual self-critique with single-step `Ctrl+Z` undo, (5) strictly capped **Research Profile & Local Preference Learning** (`Profile` GUI form + `atmos profile`, `<= 650` prompt chars, `Keep ✓` / `Undo Turn` feedback, `Reset Learned`), and (6) silent `atmos watch` live sync + `AtomContextPopover` (`Ask AI` / `Copy @sel`) + `~/.atmos/spatial_selection.json` bridge.
- **Universal Format Support (`ASE -> JSON`)**: Reads `POSCAR`/`CONTCAR`/`.vasp`, `.cif`, `.xyz`/`.extxyz` (including multi-frame NEB/MD trajectories with `Auto`/`Dynamic`/`Fixed` trajectory bonding), LAMMPS `.data`/`.lmp` (`--type-map`), Gaussian `.cube`, VASP volumetric grids, and neutral `.json`.

---

## Requirements & Supported Platforms

- **Supported Platforms & CI**: **Windows 10/11** (`PySide6 + Desktop OpenGL 3.3`), **macOS** (`PySide6 + OpenGL 4.1 CoreProfile`), and **Linux headless** (`atmos look` / `patch` / `watch` / `mcp` / `validate` with zero Qt/OpenGL dependencies). GitHub Actions CI validates `ubuntu-latest` (headless, Python 3.12), `windows-latest` (Python 3.10 & 3.12), and `macos-latest` (Python 3.12).
- **Python**: `>= 3.10` with core headless deps `ase >= 3.22`, `numpy >= 1.22`, `pillow >= 9.0`; optional desktop GUI extras `[gui]` / `[qt]` add `PySide6 >= 6.6` and `PyOpenGL >= 3.1.7`.
- **Blender**: `4.x` or `5.x` (tested on Blender `5.2.3 LTS` with Cycles OptiX / CUDA / Apple Metal / CPU) — optional for interactive OpenGL 3.3 exploration, required for Cycles raytracing and `.blend` export.

## Installation

```bash
pip install git+https://github.com/polar2251/atmos-studio.git
# or from the DI Lab organization mirror:
pip install git+https://github.com/dilab-pnu/atmos.git
```

Or clone and install locally:

```bash
git clone https://github.com/polar2251/atmos-studio.git
cd atmos-studio
pip install .                # zero-Qt headless CLI + MCP (Linux/HPC/macOS/Windows)
pip install ".[gui]"         # full desktop GUI (PySide6 + OpenGL 3.3; alias: ".[qt]")
```

Blender is auto-detected on **Windows** (`Program Files\Blender Foundation\Blender*`, `%LOCALAPPDATA%`), **macOS** (`/Applications/Blender.app`), and `PATH`. Override with `BLENDER_EXE` or `--blender`:

```powershell
$env:BLENDER_EXE = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
```

### Standalone Windows `.exe` & Desktop Shortcuts

Build a self-contained windowless Windows bundle (`dist\AtmosStudio\AtmosStudio.exe`) and register Desktop + Start Menu shortcuts (`ATMOS.lnk`; requires `pip install pyinstaller`):

```bash
atmos install-desktop --build-exe
```

### Installing the Blender GUI Add-on

Install and enable the N-panel add-on (`View3D > Sidebar (N) > Atomic Studio`) into Blender (or export a `.zip` for manual installation):

```bash
atmos install-addon
atmos install-addon --zip atmos_studio.zip
```

---

## Desktop Studio (`atmos gui`)

```bash
atmos gui [optional_structure] [--style <name|style.json>] [--view <view.json>]
# or:
atmos-gui [optional_structure]
```

<p align="center">
  <img src="examples/renders/gui_welcome_screen.png" width="92%" alt="ATMOS Startup Welcome Screen">
</p>

### Live Studio Interface & Workflow

- **Top Bar (`TopModeBar` + `DocumentPillButton` + `Render | ⌄` Split Button)**:
  - **Left (`DocumentPillButton`)**: Displays active filename and atom count; opens **Open Structure File...** (`Ctrl+O`), **Recent Files**, **Built-in Examples** (6 curated showcase specimens), and `.view.json` / companion pack save actions.
  - **Center (`TopModeBar`)**: 4 centered editing tabs — **`View`**, **`Lighting`**, **`Selection`**, and **`Agent`**.
  - **Right**: Backdrop selector dots (**Dark**, **White**, **Transparent**), **Undo / Redo**, **Copy** (`Ctrl+C`), and the **`Render | ⌄`** split button. Clicking **`Render`** starts Cycles rendering (`Ctrl+R`); clicking the **`⌄`** chevron opens/closes the **5th inspector view (`Render`)**; right-clicking opens quick export actions (**Render High-Res PNG**, **Render Top + Side Panel**, **Batch Render Folder...**, **Open in Blender**, **Show Output Folder**, **Export Background**).
- **Inspector Tabs & `CollapsibleSection` Accordions**:
  - **`View`**: Atom style, scale, bonds, surface finish, structural overlays, and collapsible **`Slicing & Shading`**, **`Vectors`**, **`Isosurfaces`**, and **`Supercell`** sections.
  - **`Lighting`**: Key Light Hemisphere, sun/fill/rim lighting, camera presets (`ISO`, `Side`, `a/b/c`, `a*/b*/c*`), `ORTHO`/`PERSP` projection, and collapsible **`Bokeh (Depth of Field)`**.
  - **`Selection`**: 4-column **Cart/Frac** coordinate table with filter header, real-time distance/angle/dihedral/tilt measurements, opacity fade slider, collapsible **`Per-Atom Overrides`** and **`Atom Light Source`**, plus on-canvas **`AtomContextPopover`** when clicking atoms in Selection mode.
  - **`Agent`**: **Google Gemini**, **ChatGPT Codex CLI**, and **Claude Code CLI** integration with proactive **Structure Findings** (0-token local CN/defect/adsorbate spotlights), **Guide Me** proposal cards (`★ Recommended` + 1-click accept), **Reference Figure** (`Ref` / `Ctrl+V`) style cloning, **Auto-Director** (up to 3× visual self-critique with single-step Undo), capped **Research Profile & Local Preference Memory** (`Profile` dialog), `/` slash-command menu (`/guide`, `/profile`, `/query`, `/compose`, `/vectors`, `/isosurface`, etc.), and `@sel` selection bridge.
  - **`Render` Panel**: Built-in/custom `.style.json`, journal DPI presets (`nature_1col`, `nature_2col`, `acs_1col`, `acs_2col`), Cycles samples, Viewport Quality (`Low`/`Medium`/`High`), batch/dual-view export, and `Preferences` (`UI Scale` `90%`/`100%`/`115%`, `Adaptive Drag LOD`, optional `FPS` overlay persisted via `QSettings`).
- **Draggable Right-Click `Favorites` Hotbar**: Bottom translucent pill (`⋮⋮` drag grip + pinned camera/display/overlay toggles). Drag the grip to reposition; right-click the bar or any button to add, remove, reorder, or reset favorites.
- **Keyboard Shortcuts**: `Ctrl+O` Open, `Ctrl+K` / `Ctrl+Shift+P` Command Palette, `Ctrl+R` Render PNG, `Ctrl+C` Copy, `Ctrl+Z` / `Ctrl+Y` Undo/Redo, `R` Fit view, `Tab` Fullscreen canvas toggle (hide/show inspector), `Ctrl++` / `Ctrl+-` / `Ctrl+0` UI scale, `Esc` Clear selection, `F1` / `?` Shortcuts dialog.

---

## Headless CLI Usage

```bash
# Validate style and view JSON files against strict v1.0 schemas
atmos validate --strict examples/dilab_specimens/04_co_pt111_chgdiff/*.json

# Render volumetric charge density difference (.cube) with dual +/- lobes and Bokeh DOF
atmos render examples/dilab_specimens/04_co_pt111_chgdiff/04_co_pt111_chgdiff.cube \
  --isovalue 0.015 --iso-dual --iso-alpha 0.48 --focus-element C O --dof-fstop 4.0 \
  -o chgdiff.png

# Render 3D force vectors with teal_burgundy magnitude colormap
atmos render examples/dilab_specimens/05_co_pt111_mlip_forces/05_co_pt111_mlip_forces.extxyz \
  --vectors forces --vector-colormap teal_burgundy --vector-anchor tail -o mlip_forces.png

# Highlight adsorbate atoms (100,101) in Ball-and-Stick + Glossy over a VdW Pt(111) slab
atmos render examples/co_on_pt111.vasp --atom-style vdw \
  --atom-style-override 100,101=ball-and-stick --atom-material 100,101=glossy \
  --view side-oblique --crop-z auto -o co_hybrid.png

# Oxide crystal with automatic transition-metal polyhedra and dark composite background
atmos render examples/04_perovskite_BaTiO3_2x2x2.cif --polyhedra auto --background "#0F172A" -o batio3.png

# Inspect structure, vector keys, volumetric grid metadata, and PBC physics diagnostics as JSON
atmos inspect examples/dilab_specimens/04_co_pt111_chgdiff/04_co_pt111_chgdiff.cube --check --json

# Headless 2x2 physics-annotated contact sheet + compact ~120-token diagnostics JSON
atmos look examples/co_on_pt111.vasp --auto --check --json -o look.png
```

See **[docs/cli-and-schema.md](docs/cli-and-schema.md)** for the full flag and JSON Schema v1.0 reference.

---

## Built-in Examples & Specimen Packs

- **In-App Curated Showcase (`DocumentPillButton -> Built-in Examples`)**:
  1. `Li2MnO3 · Polyhedra` (`examples/dilab_specimens/01_li2mno3_c2m/`)
  2. `CO/Pt(111) · Δρ` (`examples/dilab_specimens/04_co_pt111_chgdiff/`)
  3. `CO/Pt(111) · Forces` (`examples/dilab_specimens/05_co_pt111_mlip_forces/`)
  4. `Co-N4 SAC · Emitter` (`examples/dilab_specimens/03_con4_graphene_sac/`)
  5. `NEB Trajectory (5f)` (`examples/05_neb_diffusion_5frames.xyz`)
  6. `Li-P-S MD · Synthesis` (`examples/dilab_specimens/02_lips_synthesis_md/`)
- **Additional Repository Examples**: `examples/fcc_cu_bulk.cif`, `examples/water_box.xyz`, `examples/co_on_pt111.vasp`, `examples/01`–`06` tutorials, and [`examples/dilab_specimens/README.md`](examples/dilab_specimens/README.md).

---

## External AI Agents, Headless MCP Server & Unified Skill (`Antigravity` · `Claude Code` · `Codex` · `Cursor`)

External coding agents and the embedded Studio `Agent` tab share the distilled [`skills/atmos/SKILL.md`](skills/atmos/SKILL.md) (`<= 5 KB`; full manual archived in [`skills/atmos/REFERENCE.md`](skills/atmos/REFERENCE.md)), the headless `atmos look --auto --check` contact sheet, 1-line `atmos patch`, and the zero-dependency JSON-RPC 2.0 `atmos mcp` stdio server (`5` tools: `atmos_look`, `atmos_inspect`, `atmos_patch`, `atmos_render`, `atmos_validate`; `3,009` bytes / `~752` schema tokens).

```bash
# Install the unified skill into detected agent runtimes
atmos install-skill
# Or via npx:
npx skills add polar2251/atmos-studio

# Print the MCP config snippet or register for a specific client (antigravity | claude | codex | cursor)
atmos install-mcp
atmos install-mcp --target antigravity
# Or start the stdio server directly:
atmos mcp
```

Manual MCP client config (`mcp_config.json` / `.mcp.json` / `cursor/mcp.json`):

```json
{
  "mcpServers": {
    "atmos": {
      "command": "atmos",
      "args": ["mcp"]
    }
  }
}
```

Pass `--sync-gui` to `atmos look` (or `"sync_gui": true` to `atmos_look`) to push atomic live-sync updates to an open `atmos gui` window.

---

## Performance Benchmarks (`v1.0.0`)

Measured under a pre-locked protocol ([`benchmarks/protocol.json`](benchmarks/protocol.json), `git_commit = 6284a49`, [`benchmarks/results/benchmark_summary.json`](benchmarks/results/benchmark_summary.json)) on Windows 11 (`AMD Ryzen 7 7800X3D`, `31.06 GiB` RAM, `NVIDIA GeForce RTX 5070 Ti`, Python `3.10.0`, NumPy `2.2.6`, SciPy `1.15.3`, PySide6 `6.12.0`, ASE `3.29.0`, Blender `5.2.3 LTS` `OPTIX`, OVITO `3.16.0` in an isolated `uv` environment; **6/6 Kill Criteria PASS**):

- **Atomistic CPU Scaling (`FCC Cu`, medians)**: `108` atoms (`450` bonds): `convert = 0.20 ms`, `from_neutral = 5.14 ms`, `bond_pack = 0.08 ms`; `23,328` atoms (`132,300` bonds): `convert = 14.76 ms`, `from_neutral = 45.90 ms`, `bond_pack = 13.79 ms`; `108,000` atoms (`626,580` bonds): `convert = 89.09 ms`, `from_neutral = 213.73 ms`, `bond_pack = 57.53 ms`.
- **Native OpenGL 3.3 Orbit Drag (`1280×800`, `glFinish()`)**: **`415.1 FPS`** (`2.41 ms/frame`) on `108,000`-atom Cu (`626,580` bonds, Adaptive Drag LOD ON; `412.5 FPS` LOD OFF) and **`856.9 FPS`** (`1.17 ms/frame`) on `107,160`-atom Li–P–S MD.
- **Pure-NumPy Marching Cubes (`extract_isosurface_mesh`)**: `150³` (`3.375M` voxels) extracts in **`54.22 ms`** (multi-lobe, `43,216` tris) and **`186.35 ms`** (dense Schwarz-P, `334,288` tris); `240³` completes in `240.28 ms` / `665.97 ms`.
- **Warm Cycles Daemon vs. Cold CLI** (`CO/Pt(111)` composite: `66` atoms, `64` polyhedra, `66` vectors, `2` isosurfaces, `960×720`, `16` samples, `OPTIX`, `mode="final"`): Cold CLI takes **`3,973.6 ms`** median; warm daemon orbits 1–9 (`n = 27`) drop to **`256.0 ms`** median (**`15.52×` per-orbit speedup**; `5.49×` 10-view outer subprocess speedup including startup).
- **Cross-Package Comparison (`960×720`)**: ATMOS OpenGL per-orbit medians (`49.23–92.07 ms`) are faster than OVITO OpenGL (`53.97–115.47 ms`) on 4 of 5 scenes; ATMOS Cycles GPU (`OPTIX`, `132.59–448.36 ms`) beats OVITO CPU Tachyon (`444.39–1,184.78 ms`) on 10-orbit totals for `Cu 13.5k` (`1.43×`), `Cu 108k` (`1.21×`), and `CO/Pt(111)` (`1.13×`). (`batoms 2.4.0.1` is incompatible with Blender 5.2.3 LTS and `povray` was absent from `PATH`, so both are omitted without extrapolation.)
- **Agentic Visual-Loop Benchmark ([`benchmarks/agent_eval/`](benchmarks/agent_eval/))**: Across 12 opaque DFT/MLIP defect fixtures and 4 zero-hint figure tasks (`protocol_sha256: 60558fd2`), headless `atmos look --auto --check` runs in **`104.42 ms`** median (`50.3–165.2 ms`). Pairing `gemini-3.1-flash-lite` with `ATMOS Visual-Loop` raises Track A defect F1 from `0.500` (verbose docs + raw PNG) to **`1.000`** (`0.0%` clean FPR) while cutting measured API tokens by **`3.06×`** (`3,131` vs `9,591`), and cuts Track B figure-synthesis tokens by **`2.47×`** (`3,242` vs `7,997`) at `4/4` pass; `claude-haiku` rises from `0.889` to **`0.947`** (`0.0%` FPR). (`claude-sonnet` tool runs were truncated by a 5-hour Claude Pro usage cap after `5/12` `imperative_raw` trials.)

See [`benchmarks/README.md`](benchmarks/README.md) and [`docs/architecture.md`](docs/architecture.md) for full tables and reproduction scripts.

---

## Citation

If you use **ATMOS** in a scientific publication, presentation, or figure preparation, please cite:

> H. Lee and J. Kang, *ATMOS: Atomic Modeling Studio for Scriptable Crystal and Atomistic Visualization*, Data Intelligence Lab, Pusan National University (2026), https://github.com/polar2251/atmos-studio (DI Lab mirror: https://github.com/dilab-pnu/atmos).

```bibtex
@software{lee2026atmos,
  author       = {Lee, Huiyeol and Kang, Joonhee},
  title        = {{ATMOS}: Atomic Modeling Studio for Scriptable Crystal and Atomistic Visualization},
  version      = {1.0.0},
  year         = {2026},
  organization = {Data Intelligence Lab, Pusan National University},
  url          = {https://github.com/polar2251/atmos-studio},
  note         = {Organization mirror: https://github.com/dilab-pnu/atmos}
}
```

Machine-readable metadata is provided in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).

---

## License

Released under the [MIT License](LICENSE).

- **Blender-runtime modules** (`atmos_studio/scene_builder.py` and `addon/atmos_studio/__init__.py`) are dual-licensed under **`MIT OR GPL-3.0-or-later`** to remain compatible with both MIT source reuse and external GPL Blender (`bpy`) execution.
- **Third-party runtime dependencies**: **PySide6** / **shiboken6** (GNU LGPL-3.0-only), **ASE** (GNU LGPL-2.1-or-later), **NumPy** & **PyOpenGL** (BSD-3-Clause), and **Pillow** (HPND / MIT-CMU). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for complete notices, source offer links, and LGPL relinking instructions.
- **Blender trademark notice**: *Blender* and the Blender logo are registered trademarks of the Blender Foundation; **ATMOS** is an independent project and is not affiliated with or endorsed by the Blender Foundation. Blender itself is invoked as a separate external user installation licensed under GNU GPL-3.0-or-later.
