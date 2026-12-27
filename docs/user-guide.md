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

- **Welcome Screen (`UX-1` Gating)**: When no structure is loaded, scene-dependent right-hand controls remain disabled/collapsed and 1-click scratch entry pills (**Build Slab**, **Build Molecule**, **Solvent Box**) launch modeling directly alongside **Open Structure** and **Recent Files**.
- **Top Bar (`TopModeBar` + Actions)**:
  - **Left**: `ATMOS` brand mark and **`DocumentPillButton`** displaying the active filename and atom count. Clicking it opens the document menu containing **Open Structure File...** (`Ctrl+O`), **Recent Files**, **Built-in Examples** (6 curated showcase specimens), **Save Project (`.atmos.json`)...**, **Save View (`.view.json`)...**, and **Save Companion Pack (`.style` + `.view`)...**.
  - **Center (`TopModeBar`)**: **`View`** core tab plus user-named **`Layer 1..4`** tabs and **`+`** to add layers (`MAX_LAYER_TABS = 4`; legacy 5–6 layer `.atmos.json` files record `overflow_ids` and preserve non-UI execution of their `edit_journal`/`pipeline` items). Each Layer tab mounts cards from a single shared **`12`-card self-contained `TOOL_CATALOG`** (`Build 4 / Analyze 4 / Studio 4`; `LEGACY_TOOL_KEY_ALIASES` maps all 27 legacy keys) with a unified non-destructive L1+L2 pipeline stack showing actual execution order (`Stage 1: L1 Edits -> Stage 2: L2 Filters`) with `[Layer N]` badges.
  - **Right**: Backdrop selector dots (**Dark**, **White**, **Transparent**), **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`), **Copy** (`Ctrl+C`), floating **`Studio Agent`** toggle, and the **`Render | ⌄`** split button. Clicking **`Render`** triggers Cycles high-resolution rendering (`Ctrl+R`); clicking the **`⌄`** chevron opens or closes the **`Render`** panel, while right-clicking either half opens quick export actions (**Render High-Res PNG**, **Render Top + Side Panel**, **Batch Render Folder...**, **Open in Blender**, **Show Output Folder**, and **Export Background**).
- **Center 3D Viewport (`AtomicGLViewport`) & Bottom Data Drawer (`Ctrl+J`)**:
  - Hardware-accelerated OpenGL 3.3 / 4.1 viewport (`WBOIT` translucent ordering, render-frame passepartout guide, optional live Cycles preview overlay, hover atom tooltip with `35 ms` debounce, draggable **Favorites** floating hotbar at the bottom, and toggleable HUD overlays: **Ref Axes**, **Scale Bar (Å)**, **Legend**, optional **FPS** indicator, and 3D Selective Dynamics constraint badges).
  - Transparent and White backdrops automatically render overlays with high-contrast dark ink on subtle backing pills (`>= 4.5:1` contrast).
  - **Bottom Data Drawer (`Ctrl+J`)**: Starts collapsed as a compact `Atoms (N) · Probes (M)` bar and expands into a virtualized, query-filterable **Atoms** coordinate table (`tabular-nums`, **Cart / Frac** toggle, CN / Color-by columns) and live **Probes** measurement table.
  - Press **`Tab`** while the 3D viewport has focus to toggle the right inspector panel for full-canvas viewing (`Tab` focus navigation inside inputs, tables, and combos is preserved).
- **Right Inspector Panel & Floating `StudioAgentWindow(self)`**:
  - Displays the active **`View`**, **`Layer N`**, or **`Render`** page with responsive **`CollapsibleSection`** accordions (`<= 240 px` minimum width across platforms).
  - The **Studio Agent** runs in **`StudioAgentWindow(self)`**—parented to the main window with a native dark titlebar, movable, resizable, minimizable, and excluded from Cycles renders.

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

## 3. Inspector Tabs, 12-Card Catalog & Lossless `.atmos.json`

### `View` Tab
- **Display Mode**: **Van der Waals** (Cordero 2008 / Bondi-Mantina-Alvarez space-filling), **Ball and Stick**, **Licorice**; global **Scale** multiplier, **Bond** mode (`table`, `auto`, `none`) and color (`style`, `bicolor`, `single`), **`4+4` Finish Gallery** (`4` primary spheres: **Studio**, **Clay**, **Metallic**, **Glossy**, plus expandable **"ATMOS & Specialty (4) ▾"**: **ATMOS Frosted**, **ATMOS Haze**, **ATMOS Ink**, **ATMOS Signature**; all `11` finishes including **ATMOS Brushed**, **Chalk**, and **Flat** remain valid in `Schema v1.0`), and structural overlays (**Crystal Lattice**, **Polyhedra**, **H-Bonds**, **Ref Axes**, **Scale Bar**, **Atom Labels**, **Legend**, **Auto Cycles Preview**—**OFF** by default on CPU-only hosts and `>= 8 spp` when enabled).
- **Quick Drawers**: Collapsible **`Slicing & Shading`**, **`Vectors`**, **`Isosurfaces`**, and **`Supercell` / `Boundary`** drawers on `View` show compact status badges (`ON`, `forces`, `2×2×1`) on active headers.

### `Layer 1..4` Tabs (`12`-Card `TOOL_CATALOG`)
Each Layer tab mounts tools from the 12 self-contained cards across three categories:

- **Build (4)**:
  - **`Slab Builder`**: Element / custom bulk & surface cleavage (`1->1` `Slab Cleave` records in-place on `EditJournal` for the active tab).
  - **`Molecular & Solvent Builder`**: Fragments, adsorbates, solvent box packing (`On Slab Vacuum Pack` records in-place on `EditJournal`), Cap H, and SMILES → 3D.
  - **`Relax & 1D PES Scan`**: Declash, RDKit, ASE EMT, and MACE relaxation via the persistent `--daemon` `relax_worker` (clean cancel/timeout recovery and shutdown teardown) plus streaming 1D relaxed PES scans (which open a derived multi-frame trajectory tab).
  - **`Cell, Supercell & Constraints`**: Supercell, vacuum, `Standardize` (`EditJournal` in-place), **`S1` per-axis Selective Dynamics `T/F` (`a/b/c` or `x/y/z`) toggles + `z <= z_cut` band freeze slider** (with compact `F F T` / `F F F` 3D constraint badges in the viewport), and structure export.
- **Analyze (4)**:
  - **`Crystallography & Planes`**: Space group, Wyckoff orbits, and Miller lattice planes `(hkl)`.
  - **`Bond Rules & Polyhedra`**: Pair cutoffs, `chemical_v2` bond presets, and polyhedra distortion / BVS metrics.
  - **`Volumetric Grids & Φ`**: `.cube` / VASP `CHGCAR`/`AECCAR*`/`LOCPOT`/`ELFCAR` dual-lobe isosurfaces, 2D slices, and planar-average work function.
  - **`Trajectory & Structure Analysis`**: RDF, CN, a-CNA, Displacement, MSD, NEB, and 2-Doc Compare with **`UX-3` coupled `1.5 px` vertical plot playhead** synchronized with the 3D trajectory frame (click any curve point to jump frames).
- **Studio (4)**:
  - **`Property Coloring & 3D Vectors`**: Color by `z`, CN, force, or charge and configure 3D vector arrows (`forces`, `magmoms`, `momenta`, `displacement`, custom arrays).
  - **`Focus, Cutaway & Atom Overrides`**: Cutaway cross-section slice (`none`, `x`, `y`, `z`, `camera`), Z-depth fade, visibility, per-atom overrides (style, finish, color, alpha), and **`AtomContextPopover`** (`+Shell`, swatches, `Glow`, `Poly`, `Pin`). All `layer_workspace`, `cutaway`, `z_depth_fade`, and anchor-keyed `inline_atom_alphas` persist losslessly in `.atmos.json` (`atmos.project.v1`).
  - **`Annotations & Callouts`**: Local structure findings and persistent distance / angle / dihedral / tilt / caption annotations.
  - **`Lighting, Camera & Cycles Export`**: Interactive Key Light Hemisphere, fill/rim controls, camera presets (`ISO`, `Side`, `a`, `b`, `c`, `a*`, `b*`, `c*`), `ORTHO`/`PERSP` projection, Bokeh DOF, depth fog, and Cycles export.

### `StudioAgentWindow(self)` & Live External MCP Sync
- **Proactive Structure Findings (0 tokens, `< 50 ms`)**: Loading a structure runs PBC coordination-number, surface-layer, adsorbate, and force-spike analysis and surfaces clickable finding chips to highlight under-coordinated defects or active sites in 1 click.
- **Guide Me (`Grill-Me` Proposal Cards)**: Click **`Guide Me`** in the `STUDIO AGENT` header (or type `/guide`) to step through structure-aware decision cards (`★ Recommended` + 1-click `Accept Recommended`) biased by your Research Profile and locally learned visual habits.
- **Reference Figure Style Cloner (`Ref` / `Ctrl+V`)**: Click **`Ref`** or paste a screenshot (`Ctrl+V`) to attach a target reference figure; ATMOS stitches `[TARGET REFERENCE FIGURE | CURRENT ATMOS RENDER]` side-by-side in an isolated temp directory (`--tools Read`).
- **Auto-Director (OFF by default) & Per-Tab Isolation**: **`Auto-Director`** defaults to **OFF**; when enabled, Studio Agent runs up to 3 bounded visual critique rounds wrapped in 1 `Ctrl+Z` undo step. In-flight async turns bind to `(doc_id, session_token)` (`AgentSessionState`) so switching tabs mid-request never mutates another tab, and text-only `claude -p` runs sandboxed (`--no-session-persistence --tools ""` in an isolated temp directory).
- **Research Profile (`Profile`)**: Configure Research Topic, Target Journal, default Backdrop/Palette/Language, Visual Style Notes, and Standing Instructions (`<= 650` total prompt chars) with **`Reset Learned`**.
- **Headless External Agents (`atmos look`, `atmos patch`, `atmos compose`, `atmos watch`, `atmos mcp`)**: Register ATMOS with external coding agents (`atmos install-mcp --target antigravity|claude|codex|cursor` and `atmos install-skill --target all`). Clicking atoms writes selection metadata to `~/.atmos/bridge/<doc_id>.json` (watched via `QFileSystemWatcher` across atomic file replacements; fallback `~/.atmos/spatial_selection.json`).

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
