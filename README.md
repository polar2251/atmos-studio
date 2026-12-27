<p align="center">
  <img src="atmos_studio/assets/logo.png" width="104" alt="ATMOS Icon">
</p>

<h1 align="center">ATMOS</h1>

<p align="center">
  <strong>Atomic Modeling Studio</strong> (<code>atmos-studio</code> v1.0.0)<br>
  Open-source scriptable atomic and crystal visualization built on PySide6, OpenGL 3.3, and headless Blender Cycles.<br>
  <sub>Maintained at <a href="https://github.com/polar2251/atmos-studio">polar2251/atmos-studio</a> &middot; DI Lab Mirror: <a href="https://github.com/dilab-pnu/atmos">dilab-pnu/atmos</a></sub>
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
  <img src="examples/renders/gui_studio_view.png" width="92%" alt="ATMOS Desktop Studio showing monoclinic Li2MnO3 with MnO6 polyhedra and live Cycles preview">
</p>

ATMOS turns DFT, MLIP, and MD structure files into reproducible publication figures. You inspect structures in an interactive OpenGL 3.3 viewport, save camera framing and styling as strict v1.0 JSON pairs (`.style.json` + `.view.json`), and render matched raytraced images through a warm headless Blender Cycles server. The same engine runs headlessly from the CLI and exposes a zero-dependency MCP server for coding agents on Linux, macOS, and Windows.

**Docs:** [Documentation Index](docs/README.md) &middot; [Desktop Studio Guide](docs/user-guide.md) &middot; [CLI & Schema v1.0](docs/cli-and-schema.md) &middot; [Architecture & Benchmarks](docs/architecture.md) &middot; [Changelog](CHANGELOG.md)

---

## Featured Specimens ([DI Lab @ PNU](https://dilab-pnu.github.io/))

Each pack in [`examples/dilab_specimens/`](examples/dilab_specimens/) pairs a structure or volumetric grid with validated `.style.json` and `.view.json` files that reproduce both the live OpenGL preview and the Cycles export.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="examples/renders/specimen_01_li2mno3.png" width="100%" alt="Monoclinic Li2MnO3 (C2/m)"><br>
      <strong>01 · Li<sub>2</sub>MnO<sub>3</sub> (C2/m)</strong><br>
      <sub>Wyckoff <code>site_colors</code>, beveled <code>MnO<sub>6</sub></code> octahedra, grazing rim light, <code>PERSP</code> DoF</sub>
    </td>
    <td align="center" width="33%">
      <img src="examples/renders/specimen_02_lips_md.png" width="100%" alt="Li2S + PxSy Reactive Melt Synthesis MD"><br>
      <strong>02 · Li<sub>2</sub>S + P<sub>x</sub>S<sub>y</sub> MD</strong><br>
      <sub>Site-differentiated S (<code>S_cryst</code>/<code>S_melt</code>), selective P-S bonds, shallow <code>PERSP</code> bokeh</sub>
    </td>
    <td align="center" width="33%">
      <img src="examples/renders/specimen_03_con4_sac.png" width="100%" alt="Planar Co-N4 Single-Atom Catalyst on Graphene"><br>
      <strong>03 · Co-N<sub>4</sub> / Graphene SAC</strong><br>
      <sub>Co point light + radial glow halo, <code>bicolor_split: "surface"</code>, <code>pair_radii</code>, pinpoint spot</sub>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="examples/renders/specimen_04_co_pt111_chgdiff.png" width="66%" alt="CO/Pt(111) Differential Charge Density Isosurface"><br>
      <strong>04 · CO/Pt(111) &Delta;&rho; Isosurface</strong><br>
      <sub>Dual <code>&plusmn;0.015</code> e/Bohr<sup>3</sup> Marching Cubes lobes (<code>#2B8C9E</code> / <code>#A63A50</code>), <code>Transparent Shadow</code>, <code>PERSP</code> f/4.0 DoF</sub>
    </td>
    <td align="center" width="50%">
      <img src="examples/renders/specimen_05_co_pt111_mlip_forces.png" width="66%" alt="CO/Pt(111) MLIP 3D Force Vectors"><br>
      <strong>05 · CO/Pt(111) MLIP Force Vectors</strong><br>
      <sub>3D force arrows (<code>teal_burgundy</code>, <code>tail</code> anchor), hybrid VdW slab + Ball-and-Stick CO</sub>
    </td>
  </tr>
</table>

```bash
# Open a specimen interactively (companion .style.json and .view.json load automatically)
atmos gui examples/dilab_specimens/04_co_pt111_chgdiff/04_co_pt111_chgdiff.cube

# Validate schemas and reproduce the Cycles figure headlessly
atmos validate --strict examples/dilab_specimens/05_co_pt111_mlip_forces/*.json
atmos render examples/dilab_specimens/05_co_pt111_mlip_forces/05_co_pt111_mlip_forces.extxyz \
  --style examples/dilab_specimens/05_co_pt111_mlip_forces/05_co_pt111_mlip_forces.style.json \
  --view examples/dilab_specimens/05_co_pt111_mlip_forces/05_co_pt111_mlip_forces.view.json \
  -o co_pt111_forces.png
```

---

## What ATMOS Does

| Area | Capabilities |
| :--- | :--- |
| **Viewport & Cycles Parity** | Instanced OpenGL 3.3 / 4.1 quadric spheres and cylinders (`4x MSAA`, **WBOIT** translucency, Adaptive Drag LOD above `20k` atoms and `50k` bonds) synced to a warm Blender Cycles `--preview-server` with **Geometry Nodes** instancing (`<= 12` Blender objects on 48k-atom scenes). Across 17 automated parity tests (`tests/test_viewport_cycles_parity.py`), OpenGL and Cycles match at **IoU = 0.9732–1.0000** and **centroid error <= 0.40 px** (`ORTHO`, `PERSP`, and `VERTICAL` sensor fit). |
| **Volumetric Grids & Vectors** | Pure-NumPy vectorized Marching Cubes (`atmos_studio/core/isosurface.py`, zero `scikit-image` dependency) for Gaussian `.cube`/`.cub` and VASP `CHGCAR`/`AECCAR*`/`LOCPOT`/`ELFCAR` (`rho(r) = data / V_cell`) with dual `+/-` translucent lobes and Cycles `Transparent Shadow`. Synchronized 3D arrows for `forces`, `magmoms` (scalars promoted to `[0, 0, m]`), `momenta`, `displacement`, and custom arrays with `tail`/`center` anchors and academic colormaps (`teal_burgundy`, `viridis`, `coolwarm`, `plasma`, `cividis`). |
| **Atomic Styling, Optics & Animation** | Global and per-atom Van der Waals (Cordero 2008 / Bondi-Mantina-Alvarez), Ball and Stick, and Licorice modes; transition-metal coordination polyhedra (`--polyhedra`) with beveled faces and edges; surface-split bicolor bonds; **`4+4` Finish Gallery** (`4` primary spheres `Studio`, `Clay`, `Metallic`, `Glossy` + expandable `"ATMOS & Specialty (4)"`: `ATMOS Frosted`, `ATMOS Haze`, `ATMOS Ink`, `ATMOS Signature`; `11` total including `ATMOS Brushed`, `Chalk`, `Flat`); colored per-atom point lights with radial halos; `PERSP`/`ORTHO` Bokeh DOF; `AgX` tone mapping; Top + Side stitching; batch folder rendering; and **streaming trajectory / 360° turntable animation export** (`ffmpeg` MP4 or Pillow GIF/APNG with locked global `color_by` bounds). |
| **Declarative Schema v1.0 & `.atmos.json`** | Closed JSON Schema Draft 2020-12 specs (`style.v1.schema.json`, `view.v1.schema.json`) checked by a zero-dependency validator (`atmos validate --strict`, keeping all `11` finishes valid), plus lossless `.atmos.json` project manifests (`edit_journal`, `layer_workspace`, `cutaway`, `z_depth_fade`, anchor-keyed `alphas`, `pipeline`, `color_by`, `probes`) and `upgrade_legacy_dict` migration from `v0.1`. |
| **Structure Formats & Builders** | Reads `POSCAR`/`CONTCAR`/`.vasp`, `.cif`, `.xyz`/`.extxyz` (streamed lazily via `FrameStore` with fast `np.fromstring` LAMMPS block parsing), LAMMPS `.data`/`.lmp` (`--type-map`, negative origin, `mol-id`, charges), Gaussian `.cube`, VASP volumetric grids, and neutral `.json`. Includes `Slab Cleave`, `Molecular & Solvent Builder`, warm `relax_worker --daemon` (ASE EMT / MACE / 1D PES scan), and per-axis VASP Selective Dynamics `T/F` + Z-band freeze. |
| **Headless CLI, Compose & MCP** | `atmos look --auto --check` renders a `768×768` 2×2 contact sheet (`Top`/`Side`/`Iso`/`Auto-Focus`, `104.4 ms` median, no Blender needed) with PBC checks (`CLASH`, `VACUUM_THIN`, `WRAP_SPLIT`, `FLOATING_ATOM`, `ADSORBATE_BURIED`, `FORCE_SPIKE`). `atmos patch` edits `.style.json`, `.view.json`, or `.atmos.json` in one line with fuzzy typo hints. `atmos compose` builds aligned `(a)-(d)` 300 DPI multi-panel figures. `atmos mcp` (`atmos-mcp`) exposes **8 JSON-RPC 2.0 tools** (`4,713` schema bytes, `~1,178` tokens `< 1,350` budget, zero external deps). |

---

## Desktop Studio (`atmos gui`)

Launch the desktop app directly or pass a structure file:

```bash
atmos gui [optional_structure] [--style <name|style.json>] [--view <view.json>]
# or
atmos-gui [optional_structure]
```

<p align="center">
  <img src="examples/renders/gui_welcome_screen.png" width="90%" alt="ATMOS Studio startup screen with Open Structure, Examples, and Recent files">
</p>

The top bar keeps document switching (`Open Structure`, `Recent Files`, 6 `Built-in Examples`, `.atmos.json` / `.view.json` / companion pack export), centered **`View | Layer 1..4 | +`** user Layer tabs (`MAX_LAYER_TABS = 4`, `overflow_ids` preserved), canvas backdrop swatches (`Dark`, `White`, `Transparent`), Undo/Redo, Copy, the floating **`Studio Agent`** toggle, and the `Render | ⌄` split button in one row. Clicking `Render` starts a Cycles export (`Ctrl+R`); clicking `⌄` opens the `Render & Export` settings panel (with `← Back` to return); right-clicking opens quick export actions (`Top + Side`, `Batch Render Folder...`, `Streaming Animation...`, `Open in Blender`, `Show Output Folder`, `Export Background`).

The inspector uses a core `View` tab plus user-customizable `Layer` tabs (`UX-1` Welcome gating disables scene-dependent right controls until a structure is loaded and offers 1-click `Build Slab` / `Build Molecule` / `Solvent Box` pills):

- **`View`**: Atom representation, scale, 2×2 structure toggles (`Atoms`, `Crystal Lattice`, `Lattice (a,b,c)`, `Polyhedra`), bond mode/color and H-bonds, figure overlays, **`4+4` Finish Gallery** (`4` primary spheres: `Studio`, `Clay`, `Metallic`, `Glossy`, plus expandable `"ATMOS & Specialty (4)"`: `ATMOS Frosted`, `ATMOS Haze`, `ATMOS Ink`, `ATMOS Signature`; all `11` finishes including `ATMOS Brushed`, `Chalk`, and `Flat` remain valid in `Schema v1.0`), CPU `Auto-Preview` **OFF** by default (`>= 8 spp` when enabled), and collapsible `Slicing & Shading`, `Vectors`, `Isosurfaces`, and `Supercell` / fractional `Boundary` drawers. Active drawers display compact status badges (`ON`, `forces`, `2×2×1`) on their headers.
- **`Layer 1..4` (`+` to add)**: Each Layer tab mounts tools from a single shared **`12`-card self-contained `TOOL_CATALOG`** (`Build 4 / Analyze 4 / Studio 4`; `LEGACY_TOOL_KEY_ALIASES` maps all `27` legacy keys), covering `Slab Builder`, `Molecular & Solvent Builder`, `Relax & 1D PES Scan` (warm `relax_worker --daemon`), `Cell, Supercell & Constraints` (including `S1` per-axis Selective Dynamics `T/F` + Z-band freeze + 3D constraint badges), `Crystallography & Planes`, `Bond Rules & Polyhedra`, `Volumetric Grids & Φ`, `Trajectory & Structure Analysis` (with `UX-3` coupled `1.5 px` 2D plot playhead), `Property Coloring & 3D Vectors`, `Focus, Cutaway & Atom Overrides`, `Annotations & Callouts`, and `Lighting, Camera & Cycles Export`, stacked cleanly in execution order with the unified non-destructive L1+L2 pipeline (`disabled_layers`, `layer_workspace`, `cutaway`, `z_depth_fade`, and anchor-keyed `alphas` persisted losslessly in `.atmos.json`).
- **Floating `Studio Agent` Window (`StudioAgentWindow(self)`)**: Parented to the main window with a dark titlebar, movable, resizable, and minimizable without obstructing the 3D canvas or appearing in Cycles renders; supports **Google Gemini**, **ChatGPT Codex CLI**, and sandboxed **Claude Code CLI** (`--no-session-persistence --tools ""`) with per-tab `AgentSessionState` isolation and `QFileSystemWatcher`-backed selection bridge (`~/.atmos/bridge/<doc_id>.json`).

<p align="center">
  <img src="examples/renders/gui_studio_agent.png" width="92%" alt="ATMOS Studio Agent tab with CO/Pt(111) charge density isosurface, pinned bond distances, Structure Findings, and AI Guide Me proposal card with Refine input">
</p>

Inside the `Agent` tab:
- **Structure Findings** runs locally in `< 50 ms` (0 tokens) using boolean PBC semantic queries (`elem=Mn & cn<6`, `within(adsorbate, 2.8)`, `top_layers=2`, `force>0.2`) to surface one-click active-site spotlights.
- **Guide Me** asks the connected AI to inspect your structure and current viewport and propose 3–4 tailored figure cards (falling back to local 0-token cards when signed out). If none of the options fit exactly, type a tweak in the bottom input box (for example, `#1 with calmer academic colors`) and click **Refine** to get revised cards before applying.
- **Reference Figure Cloning (`Ref` / `Ctrl+V`)** stitches `[TARGET REFERENCE | CURRENT RENDER]` so vision models match a target figure's palette, backdrop, finish, and framing.
- **Auto-Director (OFF by default)** when enabled runs up to 3 bounded visual critique rounds wrapped in one `Ctrl+Z` undo step, logging every session to `~/.atmos/logs/agent_YYYYMMDD.jsonl`.
- **Research Profile (`Profile`)** stores your research topic, target journal, language, and standing instructions (`<= 650` prompt chars total) alongside local preference habits (`Keep ✓` / `Undo Turn` / `Reset Learned`).

A draggable bottom `Favorites` pill (`⋮⋮` grip) pins frequently used camera and overlay toggles; right-click it to customize. Global defaults (`UI Scale` `90%`/`100%`/`115%`, `Viewport Quality` `Low`/`Medium`/`High`, `Blender Path`, `Adaptive Drag LOD`, optional `FPS` overlay) live in `Settings...` (`Ctrl+,`).

**Shortcuts:** `Ctrl+O` Open, `Ctrl+K` Command Palette, `Ctrl+R` Render PNG, `Ctrl+C` Copy, `Ctrl+Z` / `Ctrl+Y` Undo/Redo, `R` Fit view, `Tab` Hide/show inspector (viewport focus), `Ctrl++` / `Ctrl+-` / `Ctrl+0` UI scale, `Esc` Clear selection, `F1` Shortcuts.

---

## Requirements & Installation

- **Platforms:** Windows 10/11 (`PySide6 + Desktop OpenGL 3.3`), macOS (`PySide6 + OpenGL 4.1 CoreProfile`), and Linux headless (`atmos look`, `patch`, `compose`, `watch`, `mcp`, `validate` with zero Qt/OpenGL dependencies). GitHub Actions CI tests `ubuntu-latest` (headless, Python 3.12), `windows-latest` (Python 3.10 & 3.12), and `macos-latest` (Python 3.12).
- **Python:** `>= 3.10`. Core headless packages are `ase >= 3.22`, `numpy >= 1.22`, and `pillow >= 9.0`; optional `[gui]` (alias `[qt]`) adds `PySide6 >= 6.6` and `PyOpenGL >= 3.1.7`.
- **Blender:** `4.x` or `5.x` (tested on Blender `5.2.3 LTS` with OptiX, CUDA, Metal, and CPU). Required for Cycles rendering and `.blend` export; optional for OpenGL exploration and headless `atmos look` / `compose`.

```bash
pip install git+https://github.com/polar2251/atmos-studio.git
# or from the DI Lab mirror:
pip install git+https://github.com/dilab-pnu/atmos.git
```

Local clone install:

```bash
git clone https://github.com/polar2251/atmos-studio.git
cd atmos-studio
pip install .            # headless CLI + MCP (no Qt/OpenGL)
pip install ".[gui]"     # full desktop GUI (PySide6 + OpenGL 3.3)
```

Blender is auto-detected on Windows (`Program Files\Blender Foundation\Blender*`, `%LOCALAPPDATA%`), macOS (`/Applications/Blender.app`), and `PATH`. Override with `BLENDER_EXE`, `--blender`, or `Settings...`:

```powershell
$env:BLENDER_EXE = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
```

Optional packaging helpers:

```bash
# Build a standalone Windows executable (dist\AtmosStudio\AtmosStudio.exe) and register shortcuts (requires pyinstaller)
atmos install-desktop --build-exe

# Install the Blender N-panel add-on (View3D > Sidebar (N) > Atomic Studio) or export a zip
atmos install-addon
atmos install-addon --zip atmos_studio.zip
```

---

## Headless CLI & Physics Checks

```bash
# Headless 2x2 physics-annotated contact sheet + compact ~120-token diagnostics JSON (no Blender)
atmos look examples/co_on_pt111.vasp --auto --check --json -o look.png

# Inspect structure, vector arrays, volumetric grid metadata, and PBC diagnostics as JSON
atmos inspect examples/dilab_specimens/04_co_pt111_chgdiff/04_co_pt111_chgdiff.cube --check --json

# Render volumetric charge density difference (.cube) with dual +/- lobes and Bokeh DOF
atmos render examples/dilab_specimens/04_co_pt111_chgdiff/04_co_pt111_chgdiff.cube \
  --isovalue 0.015 --iso-dual --iso-alpha 0.48 --focus-element C O --dof-fstop 4.0 \
  -o chgdiff.png

# Render 3D force vectors with teal_burgundy colormap
atmos render examples/dilab_specimens/05_co_pt111_mlip_forces/05_co_pt111_mlip_forces.extxyz \
  --vectors forces --vector-colormap teal_burgundy --vector-anchor tail -o mlip_forces.png

# Hybrid Ball-and-Stick adsorbate (100,101) over a Space-Filling Pt(111) slab
atmos render examples/co_on_pt111.vasp --atom-style vdw \
  --atom-style-override 100,101=ball-and-stick --atom-material 100,101=glossy \
  --view side-oblique --crop-z auto -o co_hybrid.png

# Oxide crystal with automatic transition-metal polyhedra
atmos render examples/04_perovskite_BaTiO3_2x2x2.cif --polyhedra auto --background "#0F172A" -o batio3.png
```

<p align="center">
  <img src="examples/renders/cli_atmos_look.png" width="54%" alt="Headless atmos look 2x2 contact sheet for CO on Pt(111) showing Top, Side, Iso, and Auto-Focus panels with 0 physics issues">
</p>

Full flag tables and schema definitions are in **[docs/cli-and-schema.md](docs/cli-and-schema.md)**.

---

## External Coding Agents, MCP Server & Skill

External coding agents (**Antigravity**, **Claude Code**, **Codex**, **Cursor**) and the floating `Studio Agent` share the distilled skill [`skills/atmos/SKILL.md`](skills/atmos/SKILL.md) (`5,103` bytes `<= 5,120`; full reference in [`skills/atmos/REFERENCE.md`](skills/atmos/REFERENCE.md), `25,944` bytes) and the zero-dependency JSON-RPC 2.0 stdio server `atmos mcp` (`8` tools: `atmos_look`, `atmos_inspect`, `atmos_patch`, `atmos_compose`, `atmos_render` with warm Cycles reuse, `atmos_validate`, `atmos_edit`, `atmos_analyze`; `4,713` bytes, `~1,178` schema tokens `< 1,350` budget).

```bash
# Install the skill into detected agent runtimes
atmos install-skill
# or via npx:
npx skills add polar2251/atmos-studio

# Print or register MCP config (antigravity | claude | codex | cursor)
atmos install-mcp
atmos install-mcp --target antigravity
# or launch stdio server directly:
atmos mcp
```

Manual MCP configuration (`mcp_config.json` / `.mcp.json` / `cursor/mcp.json`):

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

Pass `--sync-gui` to `atmos look` (or `"sync_gui": true` in `atmos_look`) to push live-sync updates to an open `atmos gui` window via `atmos watch`, and read selected atom indices back from `~/.atmos/bridge/<doc_id>.json` (falling back to `~/.atmos/spatial_selection.json`).

---

## Built-in Examples & Specimen Packs

`Built-in Examples` in the top-left document menu loads 6 curated presets:

1. `Li2MnO3 · Polyhedra` (`examples/dilab_specimens/01_li2mno3_c2m/`)
2. `CO/Pt(111) · Δρ` (`examples/dilab_specimens/04_co_pt111_chgdiff/`)
3. `CO/Pt(111) · Forces` (`examples/dilab_specimens/05_co_pt111_mlip_forces/`)
4. `Co-N4 SAC · Emitter` (`examples/dilab_specimens/03_con4_graphene_sac/`)
5. `NEB Trajectory (5f)` (`examples/05_neb_diffusion_5frames.xyz`)
6. `Li-P-S MD · Synthesis` (`examples/dilab_specimens/02_lips_synthesis_md/`)

Additional tutorial files (`examples/fcc_cu_bulk.cif`, `examples/water_box.xyz`, `examples/co_on_pt111.vasp`, `examples/01`–`06`) are listed in [`examples/dilab_specimens/README.md`](examples/dilab_specimens/README.md).

---

## Performance Benchmarks (`v1.0.0`)

Measured under a pre-locked protocol ([`benchmarks/protocol.json`](benchmarks/protocol.json), `git_commit = 6284a49`, [`benchmarks/results/benchmark_summary.json`](benchmarks/results/benchmark_summary.json)) on Windows 11 (`AMD Ryzen 7 7800X3D`, `31.06 GiB` RAM, `NVIDIA GeForce RTX 5070 Ti`, Python `3.10.0`, NumPy `2.2.6`, SciPy `1.15.3`, PySide6 `6.12.0`, ASE `3.29.0`, Blender `5.2.3 LTS` `OPTIX`, and comparative baseline tools in an isolated `uv` environment; **6/6 Kill Criteria PASS**):

- **Atomistic CPU Scaling (`FCC Cu`, medians):** `108` atoms (`450` bonds): `convert = 0.20 ms`, `from_neutral = 5.14 ms`, `bond_pack = 0.08 ms`; `23,328` atoms (`132,300` bonds): `convert = 14.76 ms`, `from_neutral = 45.90 ms`, `bond_pack = 13.79 ms`; `108,000` atoms (`626,580` bonds): `convert = 89.09 ms`, `from_neutral = 213.73 ms`, `bond_pack = 57.53 ms`.
- **Native OpenGL 3.3 Orbit Drag (`1280×800`, `glFinish()`):** **`415.1 FPS`** (`2.41 ms/frame`) on `108,000`-atom Cu (`626,580` bonds, Adaptive Drag LOD ON; `412.5 FPS` LOD OFF) and **`856.9 FPS`** (`1.17 ms/frame`) on `107,160`-atom Li-P-S MD.
- **Pure-NumPy Marching Cubes (`extract_isosurface_mesh`):** `150³` (`3.375M` voxels) extracts in **`54.22 ms`** (multi-lobe, `43,216` tris) and **`186.35 ms`** (dense Schwarz-P, `334,288` tris); `240³` completes in `240.28 ms` / `665.97 ms`.
- **Warm Cycles Daemon vs. Cold CLI** (`CO/Pt(111)` composite: `66` atoms, `64` polyhedra, `66` vectors, `2` isosurfaces, `960×720`, `16` samples, `OPTIX`, `mode="final"`): Cold CLI takes **`3,973.6 ms`** median; warm daemon orbits 1–9 (`n = 27`) drop to **`256.0 ms`** median (**`15.52×`** per-orbit speedup; `5.49×` 10-view outer subprocess speedup including startup).
- **Cross-Package Comparison (`960×720`):** ATMOS OpenGL per-orbit medians (`49.23–92.07 ms`) are faster than the comparative OpenGL baseline (`53.97–115.47 ms`) on 4 of 5 scenes. ATMOS Cycles GPU (`OPTIX`, `132.59–448.36 ms`) beats the comparative CPU raytracer baseline (`444.39–1,184.78 ms`) on 10-orbit totals for `Cu 13.5k` (`1.43×`), `Cu 108k` (`1.21×`), and `CO/Pt(111)` (`1.13×`). (See [`benchmarks/results/benchmark_summary.json`](benchmarks/results/benchmark_summary.json) for full baseline tool versions; `batoms 2.4.0.1` is incompatible with Blender 5.2.3 LTS and `povray` was absent from `PATH`, so both are omitted without extrapolation.)
- **Agentic Visual-Loop Benchmark ([`benchmarks/agent_eval/`](benchmarks/agent_eval/)):** Across 12 opaque DFT/MLIP defect fixtures and 4 zero-hint figure tasks (`protocol_sha256: 60558fd2`), headless `atmos look --auto --check` runs in **`104.42 ms`** median (`50.3–165.2 ms`). Pairing `gemini-3.1-flash-lite` with `ATMOS Visual-Loop` raises Track A defect F1 from `0.500` (verbose docs + raw PNG) to **`1.000`** (`0.0%` clean FPR) while reducing measured API tokens by **`3.06×`** (`3,131` vs `9,591`), and cuts Track B figure-synthesis tokens by **`2.47×`** (`3,242` vs `7,997`) at `4/4` pass. `claude-haiku` rises from `0.889` to **`0.947`** (`0.0%` FPR). **Recorded overall gate status: `overall_status = "FAIL"`, `complete_runs = false`** — `claude-sonnet` tool runs were truncated by a 5-hour Claude Pro usage cap (`0/12` `atmos_visual_loop`, `5/12` `imperative_raw`), and `kc1_lightweight_atmos_f1.pass = false` because `claude-sonnet Blind` tied `1.000` on Track A (`kc2` `3.064×`, `kc3` `0.0%` FPR, and `kc4` `104.42 ms` passed).

Full tables and reproduction scripts are in [`benchmarks/README.md`](benchmarks/README.md) and [`docs/architecture.md`](docs/architecture.md).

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

Machine-readable citation files: [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).

---

## License

Released under the [MIT License](LICENSE).

- **Blender-runtime modules** (`atmos_studio/scene_builder.py` and `atmos_studio/addon/atmos_studio/__init__.py`) are dual-licensed under **`MIT OR GPL-3.0-or-later`** to remain compatible with both MIT source reuse and external GPL Blender (`bpy`) execution.
- **Third-party runtime dependencies:** PySide6 / shiboken6 (GNU LGPL-3.0-only), ASE (GNU LGPL-2.1-or-later), NumPy & PyOpenGL (BSD-3-Clause), and Pillow (HPND / MIT-CMU). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for complete notices, source offer links, and LGPL relinking instructions.
- **Blender trademark notice:** *Blender* and the Blender logo are registered trademarks of the Blender Foundation. ATMOS is an independent project and is not affiliated with or endorsed by the Blender Foundation. Blender is invoked as a separate external user installation licensed under GNU GPL-3.0-or-later.
