# ATMOS Desktop Studio User Guide

Launch the interactive desktop studio from any terminal:

```bash
atmos gui [optional_structure] [--style <name|style.json>] [--view <view.json>]
# or
atmos-gui [optional_structure]
```

On Windows, a standalone windowless bundle (`dist\AtmosStudio\AtmosStudio.exe`) can also be built and registered on the Desktop and Start Menu via `atmos install-desktop --build-exe`.

---

## 1. Studio Workspace Layout & Welcome Screen (`UX-1`)

ATMOS uses an Obsidian-Slate dark studio interface scaled via user-selectable UI scale presets (**Compact 90%**, **Standard 100%**, **Large 115%**; shortcuts `Ctrl++`, `Ctrl+-`, `Ctrl+0`, cached without redundant stylesheet re-polish for `~1.09 s` cold startup):

- **Welcome Screen (`UX-1` Gating)**: When no structure is loaded, scene-dependent right-hand controls stay gated while a calm Quick Start & MCP panel offers **Open Structure**, **Recent Files**, **Built-in Examples**, and 1-click **Copy MCP Config** so external coding agents can drive modeling directly.
- **Top Bar (`TopModeBar` + Actions)**:
  - **Left**: `ATMOS` brand mark and **`DocumentPillButton`** displaying the active filename and atom count. Clicking it opens the document menu containing **Open Structure File...** (`Ctrl+O`), **Recent Files**, **Built-in Examples** (6 curated showcase specimens), **Save Project (`.atmos.json`)...**, **Save View (`.view.json`)...**, and **Save Companion Pack (`.style` + `.view`)...**.
  - **Center (`TopModeBar`)**: Slim 3-tab companion switcher (**`View | Edit | Render`**).
  - **Right**: Backdrop selector dots (**Dark**, **White**, **Transparent**), **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`), **Copy** (`Ctrl+C`), and the **`Render | ⌄`** split button. Clicking **`Render`** triggers Cycles high-resolution rendering (`Ctrl+R`); clicking the **`⌄`** chevron opens the **`Render`** tab, while right-clicking either half opens quick export actions (**Render High-Res PNG**, **Render Top + Side Panel**, **Batch Render Folder...**, **Open in Blender**, **Show Output Folder**, and **Export Background**).
- **Center 3D Viewport (`AtomicGLViewport`), `MCP Live` Bar & Bottom Data Drawer (`Ctrl+J`)**:
  - Hardware-accelerated OpenGL 3.3 / 4.1 viewport (`WBOIT` translucent ordering, render-frame passepartout guide, optional live Cycles preview overlay, hover atom tooltip with `35 ms` debounce, draggable **Favorites** floating hotbar at the bottom, and toggleable HUD overlays: **Ref Axes**, **Scale Bar (Å)**, **Legend**, optional **FPS** indicator, and 3D Selective Dynamics constraint badges).
  - Transparent and White backdrops automatically render overlays with high-contrast dark ink on subtle backing pills (`>= 4.5:1` contrast).
  - **`MCP Live` Control Bar & `Split Compare` Gate**: A compact 1-line bar links external MCP agents (`atmos_edit` / `atmos_look` with `sync_gui=True`) to the open window with live **Pause / Stop** controls, operator **Note** handoff (`~/.atmos/bridge/control.json`), `@sel` atom feedback (`~/.atmos/bridge/<doc_id>.json` (`atmos.bridge.v2`)), and side-by-side **`Split Compare`** `Approve` / `Reject` review gates (`wait_approval=True`) wrapped in single-step `Ctrl+Z` Undo.
  - **Bottom Data Drawer (`Ctrl+J`)**: Starts collapsed as a compact `Atoms (N) · Probes (M)` bar and expands into a virtualized, query-filterable **Atoms** coordinate table (`tabular-nums`, **Cart / Frac** toggle, CN / Color-by columns) and live **Probes** measurement table.
  - Press **`Tab`** while the 3D viewport has focus to toggle the right inspector panel for full-canvas viewing (`Tab` focus navigation inside inputs, tables, and combos is preserved).
- **Right Inspector Panel**:
  - Displays the active **`View`**, **`Edit`**, or **`Render`** tab with responsive **`CollapsibleSection`** accordions (`<= 240 px` minimum width across platforms).

---

## 2. Built-in Examples (`DocumentPillButton -> Built-in Examples`)

The landing screen stays minimal; built-in showcase structures are accessed from the top-left `DocumentPillButton -> Built-in Examples` menu:

1. **Li2MnO3 · Polyhedra** (`01_li2mno3_c2m`) — Wyckoff `site_colors`, beveled `MnO6` coordination polyhedra with edges, grazing rim lighting, and `PERSP` depth of field.
2. **CO/Pt(111) · Δρ** (`04_co_pt111_chgdiff`) — `(40×36×56)` Gaussian `.cube` differential charge density with dual `±0.015` isosurfaces (`#2B8C9E` / `#A63A50`), `Transparent Shadow`, and `PERSP` f/4.0 Bokeh DOF.
3. **CO/Pt(111) · Forces** (`05_co_pt111_mlip_forces`) — Hybrid VdW `Pt(111)` slab with Ball-and-Stick `CO` and 3D MLIP relaxation force vectors (`teal_burgundy` colormap, `tail` anchor).
4. **Co-N4 SAC · Emitter** (`03_con4_graphene_sac`) — Planar `Co–N4` graphene single-atom catalyst with a Co point-light emitter, optical radial glow halo, and surface-split bicolor bonds.
5. **NEB Trajectory (5f)** (`05_neb_diffusion_5frames.xyz`) — 5-frame `O/Ag(111)` NEB diffusion trajectory demonstrating the trajectory scrub bar, coupled 2D plot playhead, and depth fog.
6. **Li-P-S MD · Synthesis** (`02_lips_synthesis_md`) — Amorphous `Li2S + PxSy` MD snapshot with site-differentiated sulfur (`S_cryst` / `S_melt`) and selective P–S bonds.

---

## 3. Slim 3-Tab Inspector (`View | Edit | Render`) & Lossless `.atmos.json`

### `View` Tab
- **Display Mode**: **Van der Waals** (Cordero 2008 / Bondi-Mantina-Alvarez space-filling), **Ball and Stick**, **Licorice**; global **Scale** multiplier, **Bond** mode (`table`, `auto`, `none`; default `BondRules` preset `unified`, with `chemical_v2` & opt-in `legacy_v1`) and color (`style`, `bicolor`, `single`), **`4+4` Finish Gallery** (`4` primary spheres: **Studio**, **Clay**, **Metallic**, **ATMOS Ink**, plus expandable **"ATMOS & Specialty (4) ▾"**: **ATMOS Signature**, **ATMOS Haze**, **ATMOS Frosted**, **Glossy**; all `11` finishes including **ATMOS Brushed**, **Chalk**, and **Flat** remain valid in `Schema v1.0`), and structural overlays (**Crystal Lattice**, **Polyhedra**, **Dimers**, **H-Bonds**, **Ref Axes**, **Scale Bar**, **Atom Labels**, **Legend**, **Auto Cycles Preview**—**OFF** by default on CPU-only hosts and `>= 8 spp` when enabled).
- **Quick Drawers**: Collapsible **`Slicing & Shading`** (cutaway, Z-depth fade, Trim Vacuum / custom Crop Z), **`Vectors`**, **`Isosurfaces`**, **`Lighting & Camera`**, and **`Supercell` / `Boundary`** drawers on `View` show compact status badges (`ON`, `forces`, `2×2×1`) on active headers.

### `Edit` Tab
- **Direct Editing & `EditJournal`**: Direct atom drag, translate, substitute, delete, and **`AtomContextPopover`** (`+Shell`, swatches, `Glow`, `Poly`, `Pin`), recorded non-destructively on `EditJournal` with UID lineage and `Ctrl+Z` / `Ctrl+Y` Undo/Redo.
- **Constraints & Export**: **`S1` per-axis Selective Dynamics `T/F` (`a/b/c` or `x/y/z`) toggles + `z <= z_cut` band freeze** (with compact `F F T` / `F F F` 3D constraint badges in the viewport), and lossless `.atmos.json` (`atmos.project.v1`) or structure export.

### Live External MCP Sync (`MCP Live` & `Split Compare`)
- **Zero-to-Structure Modeling & Quantitative Analysis via MCP**: Register ATMOS with external coding agents (`atmos install-mcp --target antigravity|claude|codex|cursor` and `atmos install-skill --target all`). Heavy structure building (`build_slab`, `build_molecule`, `pack`, `relax` via warm `relax_worker --daemon`) and analysis (`cn`, `rdf`, `acna`, `msd`, `displacement`, `neb`, `work_function`) run cleanly through `atmos_edit` and `atmos_analyze`.
- **`MCP Live` Control Loop**: Clicking atoms writes selection metadata to `~/.atmos/bridge/<doc_id>.json` (`atmos.bridge.v2`) (watched via `QFileSystemWatcher` across atomic replacements). The `MCP Live` bar writes `Pause` / `Stop` / `Note` signals to `~/.atmos/bridge/control.json` to halt the next agent op or in-flight `relax_worker`, and `wait_approval=True` opens a side-by-side **`Split Compare`** approval gate with 1-click **Approve** / **Reject**.
- **Research Profile (`atmos profile`)**: Stores research topic, target journal, default backdrop/palette/language, style notes, and standing instructions (`<= 650` prompt chars) read automatically by `atmos_inspect`.

### `Render` Panel & Streaming Animation Exporter (`A2`)
- Built-in/custom **Style** selection, journal DPI **Resolution** presets (`nature_1col`, `nature_2col`, `acs_1col`, `acs_2col`, custom `W × H`), Cycles **Samples**, Viewport Quality tier (`Low` / `Medium` / `High`), **Export Background** (`Transparent`, `White`, `Dark`, `#RRGGBB`), **Top + Side Dual-View**, **Batch Render Folder...**, `.blend` export, **Streaming Trajectory & 360° Turntable Animation Export** (`export_animation` to `ffmpeg` MP4 `24 fps`/`CRF 18` or automatic Pillow GIF/APNG fallback with zero temp PNGs, locked global `color_by` bounds, even frame dimensions, and automatic camera restore), and `Preferences` (`Adaptive Drag LOD`, `UI Scale`, `Show FPS Overlay` via `QSettings("DILabPNU", "ATMOS")`).

---

## 4. Customizable Floating Favorites Hotbar

The translucent pill at the bottom of the 3D viewport starts with camera quick buttons (`a`, `b`, `c`, `ISO`, `Side`, `Fit`) and a `⋮⋮` drag grip:

- **Drag** the `⋮⋮` grip to reposition the bar anywhere inside the viewport.
- **Right-click** the bar background, grip, or any button to toggle favorite actions (`Space/B&S`, `Cell`, `Poly`, `Vectors`, `Isosurface`, `H-Bonds`, `Bokeh`, `Fog`, `Axes`, `Scale`, `Labels`, `Legend`, `Copy`, `Render`, `Undo`, `Panel`), reorder items, or reset defaults/position. You can also access **Customize Favorites Toolbar...** from the viewport right-click context menu.

---

## 5. Trajectory Scrubbing & Keyboard Shortcuts

- **Trajectory Bar**: Automatically appears for multi-frame `.xyz`/`.extxyz`/trajectory files (loaded lazily via `FrameStore` with `np.fromstring` fast LAMMPS parsing and throttled polyhedra/H-bond recomputation during active scrubbing) with play/pause, frame slider, frame stepping, and **Bond Mode** (`Auto`, `Dynamic`, `Fixed`).
- **Mouse**: `Left-Drag` orbit, `Right-Drag` / `Middle-Drag` / `Shift+Left-Drag` pan, `Scroll` zoom, `Click` atom to select/measure.
- **Keyboard**: `Ctrl+O` Open, `Ctrl+J` Toggle Data Drawer (`Atoms` / `Probes`), `Ctrl+K` / `Ctrl+Shift+P` Command Palette, `Ctrl+R` Render PNG, `Ctrl+C` Copy image/text, `Ctrl+Z` / `Ctrl+Y` Undo/Redo, `R` Fit view, `Tab` Toggle inspector panel (when 3D viewport has focus), `Ctrl++` / `Ctrl+-` / `Ctrl+0` UI scale, `Esc` Clear selection / close popover, `F1` / `?` Shortcuts help.
