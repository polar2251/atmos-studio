# ATMOS Desktop Studio User Guide

Launch the interactive desktop studio from any terminal:

```bash
atmos gui [optional_structure] [--style <name|style.json>] [--view <view.json>]
# or
atmos-gui [optional_structure]
```

On Windows, a standalone windowless bundle (`dist\AtmosStudio\AtmosStudio.exe`) can also be built and registered on the Desktop and Start Menu via `atmos install-desktop --build-exe`.

---

## 1. Studio Workspace Layout

ATMOS uses an Obsidian-Slate dark studio interface scaled via user-selectable UI scale presets (**Compact 90%**, **Standard 100%**, **Large 115%**; shortcuts `Ctrl++`, `Ctrl+-`, `Ctrl+0`):

- **Top Bar (`TopModeBar` + Actions)**:
  - **Left**: `ATMOS` brand mark and **`DocumentPillButton`** displaying the active filename and atom count. Clicking it opens the document menu containing **Open Structure File...** (`Ctrl+O`), **Recent Files**, **Built-in Examples** (6 curated showcase specimens), **Save View (`.view.json`)...**, and **Save Companion Pack (`.style` + `.view`)...**.
  - **Center (`TopModeBar`)**: **`View`** core tab plus user-named **`Layer 1..6`** tabs and **`+`** to add layers (up to 6). Each Layer tab offers a scrollable 27-tool catalog (`ToolCatalogWidget`) with a unified non-destructive L1+L2 stack (`disabled_layers` saved in `.atmos.json`).
  - **Right**: Backdrop selector dots (**Dark**, **White**, **Transparent**), **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`), **Copy** (`Ctrl+C`), floating **`Studio Agent`** toggle, and the **`Render | ⌄`** split button. Clicking **`Render`** triggers Cycles high-resolution rendering (`Ctrl+R`); clicking the **`⌄`** chevron opens or closes the **`Render`** panel, while right-clicking either half opens quick export actions (**Render High-Res PNG**, **Render Top + Side Panel**, **Batch Render Folder...**, **Open in Blender**, **Show Output Folder**, and **Export Background**).
- **Center 3D Viewport (`AtomicGLViewport`)**:
  - Hardware-accelerated OpenGL 3.3 viewport with a subtle render-frame passepartout guide indicating the exact output aspect ratio, optional live Cycles preview overlay, hover atom tooltip (`35 ms` debounce, suppressed during drag), draggable **Favorites** floating hotbar at the bottom, and toggleable HUD overlays (**Ref Axes**, **Scale Bar (Å)**, **Legend**, optional **FPS** indicator).
  - Press **`Tab`** (when no text field has focus) to toggle the right inspector panel for full-canvas viewing.
- **Right Inspector Panel**:
  - Displays the active **`View`**, **`Layer N`**, or **`Render`** page with collapsible **`CollapsibleSection`** accordions. The **Studio Agent** runs in its own movable, resizable, minimizable floating **`StudioAgentWindow`** (excluded from Cycles renders).

---

## 2. Built-in Examples (`DocumentPillButton -> Built-in Examples`)

The landing screen stays minimal; built-in showcase structures are accessed from the top-left `DocumentPillButton -> Built-in Examples` menu:

1. **Li2MnO3 · Polyhedra** (`01_li2mno3_c2m`) — Wyckoff `site_colors`, beveled `MnO6` coordination polyhedra with edges, grazing rim lighting, and `PERSP` depth of field.
2. **CO/Pt(111) · Δρ** (`04_co_pt111_chgdiff`) — `(40×36×56)` Gaussian `.cube` differential charge density with dual `±0.015` isosurfaces (`#2B8C9E` / `#A63A50`), `Transparent Shadow`, and `PERSP` f/4.0 Bokeh DOF.
3. **CO/Pt(111) · Forces** (`05_co_pt111_mlip_forces`) — Hybrid VdW `Pt(111)` slab with Ball-and-Stick `CO` and 3D MLIP relaxation force vectors (`teal_burgundy` colormap, `tail` anchor).
4. **Co-N4 SAC · Emitter** (`03_con4_graphene_sac`) — Planar `Co–N4` graphene single-atom catalyst with a Co point-light emitter, optical radial glow halo, and surface-split bicolor bonds.
5. **NEB Trajectory (5f)** (`05_neb_diffusion_5frames.xyz`) — 5-frame `O/Ag(111)` NEB diffusion trajectory demonstrating the trajectory scrub bar and depth fog.
6. **Li-P-S MD · Synthesis** (`02_lips_synthesis_md`) — Amorphous `Li2S + PxSy` MD snapshot with site-differentiated sulfur (`S_cryst` / `S_melt`) and selective P–S bonds.

---

## 3. Inspector Tabs & Collapsible Sections

### `View` Tab
- **Display Mode**: **Van der Waals** (Cordero 2008 / Bondi-Mantina-Alvarez space-filling), **Ball and Stick**, **Licorice**; global **Scale** multiplier, **Bond** mode (`table`, `auto`, `none`) and color (`style`, `bicolor`, `single`), **Finish** sphere picker (**8 gallery spheres**: **Studio**, **Clay**, **Metallic**, **Glossy**, **ATMOS Frosted**, **ATMOS Haze**, **ATMOS Ink**, **ATMOS Signature**; 11 total including **ATMOS Brushed**, **Chalk**, and **Flat**), and structural overlays (**Crystal Lattice**, **Polyhedra**, **H-Bonds**, **Ref Axes**, **Scale Bar**, **Atom Labels**, **Legend**, **Auto Cycles Preview**).
- **`Slicing & Shading`**: Cross-section cutaway slice (`none`, `x`, `y`, `z`, `camera`) with depth fraction slider, **Z-Depth Fade**, **Z-Colormap** (`none`, `viridis`, `coolwarm`, `plasma`), and **Depth Fog**.
- **`Vectors`**: Select vector source (`none`, `forces`, `momenta`, `magmoms`, `displacement`, custom key), **Scale**, **Normalization** (`median`, `raw`, `unit`, `log`, `sqrt`, `max`, `percentile`), **Anchor** (`tail` outside atom radius or `center`), **Colormap** (`none`, `viridis`, `coolwarm`, `plasma`, `cividis`, `teal_burgundy`), fixed color, `min_norm`, `max_len`, and shaft/head geometry.
- **`Isosurfaces`**: Load `.cube` or VASP `CHGCAR`/`AECCAR*`/`LOCPOT`/`ELFCAR` grids (or toggle grid loaded with the structure), set contour **Isovalue**, toggle **Dual (+/-) Lobes**, adjust **Opacity**, choose **Pos / Neg** colors, shader finish (`translucent`, `glass`, `matte`, `glossy`, `flat`, `studio`), channel source, downsample stride, and `V_cell` normalization.
- **`Supercell`**: `Replicate (a, b, c)`, **Wrap PBC**, and **Crop Z** slab vacuum framing.

### `Lighting` Tab
- Interactive **Key Light Hemisphere** widget, sun energy/angle/softness, fill & rim controls, camera presets (`ISO`, `Side`, `a`, `b`, `c`, `a*`, `b*`, `c*`), projection toggle (`ORTHO` / `PERSP`), and **`Bokeh (Depth of Field)`** collapsible section (`Focus Selected`, focus plane offset, aperture f-stop / blur).

### `Selection` Tab
- Filterable 4-column **Atom Coordinate Table** (`Atom ▾`, `X (Å)`/`a`, `Y (Å)`/`b`, `Z (Å)`/`c` with **Cart / Frac** toggle and Excel-style element/site filter), real-time distance / angle / dihedral / tilt readout card, **Fade Selected / Unselected** opacity slider, **`Per-Atom Overrides`** collapsible section (style, material finish, custom color), and **`Atom Light Source`** collapsible section (colored point-light emitter, power, and radial optical halo).
- Clicking atoms in the 3D viewport is active in `Selection` mode and opens a compact **`AtomContextPopover`** near the atom (`+Shell`, 5 academic color swatches, `Glow`, `Poly`, `Pin`, close).

### `Agent` Tab, AI-Led Director & Live External MCP Sync
- **Proactive Structure Findings (0 tokens, `< 50 ms`)**: Loading a structure automatically runs PBC coordination-number, surface-layer, adsorbate, and force-spike analysis and surfaces top clickable finding chips right inside the `Agent` tab to highlight under-coordinated defects or active sites in 1 click.
- **Guide Me (`Grill-Me` Proposal Cards)**: Click **`Guide Me`** in the `STUDIO AGENT` header (or type `/guide`) to step through structure-aware decision cards (`★ Recommended` + 1-click `Accept Recommended`) biased by your Research Profile and locally learned visual habits. Dynamic AI-emitted `propose_choices` cards render inside the same clean `Agent` panel with zero floating viewport clutter.
- **Reference Figure Style Cloner (`Ref` / `Ctrl+V`)**: Click **`Ref`** or paste a screenshot (`Ctrl+V`) into the prompt input to attach a target reference figure; ATMOS stitches `[TARGET REFERENCE FIGURE | CURRENT ATMOS RENDER]` side-by-side so vision-capable backends reverse-engineer backdrop, palette, finish, polyhedra, and framing.
- **Auto-Director (Up to 3× Visual Self-Critique)**: With **`Auto-Director`** enabled, Studio Agent applies actions, captures a fresh viewport snapshot + PBC diagnostic check, and refines up to 3 rounds automatically—committed as **1 single `Ctrl+Z` undo step** and cancellable anytime via **`Stop`**. Use **`Keep ✓`** or **`Undo Turn`** to teach ATMOS your visual preferences locally.
- **Research Profile & Capped Standing Memory (`Profile`)**: Click **`Profile`** in the `Agent` header (or `...` → `Research Profile & Memory...`) to configure Research Topic, Target Journal, default Backdrop/Palette/Language, Visual Style Notes, and Standing Instructions in a structured GUI form with live character counters (capped at `<= 650` total prompt chars) and a **`Reset Learned`** button.
- **Headless External Agents (`atmos look`, `atmos patch`, `atmos compose`, `atmos watch`, `atmos mcp`)**: Register ATMOS with external coding agents (`atmos install-mcp --target antigravity|claude|codex|cursor` and `atmos install-skill --target all`). Clicking atoms writes structured selection metadata to `~/.atmos/bridge/<doc_id>.json` (with fallback to `~/.atmos/spatial_selection.json`, readable by `atmos_inspect(include_selection=true)`), attaches a compact `@sel` chip in Studio Agent, and exposes `Ask AI` and `Copy @sel` in `AtomContextPopover`. `atmos watch` / `--sync-gui` silently reloads an open `atmos gui` window every `750 ms` (toggleable in `...` → `Live Sync`).

### `Render` Panel (via `Render | ⌄` Split Button)
- Built-in/custom **Style** selection, journal DPI **Resolution** presets (`nature_1col`, `nature_2col`, `acs_1col`, `acs_2col`, custom `W × H`), Cycles **Samples**, Viewport Quality tier (`Low` / `Medium` / `High`), **Export Background** (`Transparent`, `White`, `Dark`, `#RRGGBB`), **Top + Side Dual-View**, **Batch Render Folder...**, `.blend` export, and Blender executable / `Preferences` settings (including **Adaptive Drag LOD**, **UI Scale**, and **Show FPS Overlay** persisted via `QSettings("DILabPNU", "ATMOS")`).

---

## 4. Customizable Floating Favorites Hotbar

The translucent pill at the bottom of the 3D viewport starts with camera quick buttons (`a`, `b`, `c`, `ISO`, `Side`, `Fit`) and a `⋮⋮` drag grip:

- **Drag** the `⋮⋮` grip to reposition the bar anywhere inside the viewport.
- **Right-click** the bar background, grip, or any button to toggle favorite actions (`Space/B&S`, `Cell`, `Poly`, `Vectors`, `Isosurface`, `H-Bonds`, `Bokeh`, `Fog`, `Axes`, `Scale`, `Labels`, `Legend`, `Copy`, `Render`, `Undo`, `Panel`), reorder items, or reset defaults/position. You can also access **Customize Favorites Toolbar...** from the viewport right-click context menu.

---

## 5. Trajectory Scrubbing & Keyboard Shortcuts

- **Trajectory Bar**: Automatically appears for multi-frame `.xyz`/`.extxyz`/trajectory files with play/pause, frame slider, frame stepping, and **Bond Mode** (`Auto`, `Dynamic`, `Fixed`). `Auto` recomputes bonds dynamically on every frame for `<= 3,000` atoms (or `<= 8 ms`) and defers rebonding until scrub release for larger trajectories.
- **Mouse**: `Left-Drag` orbit, `Right-Drag` / `Middle-Drag` / `Shift+Left-Drag` pan, `Scroll` zoom, `Click` atom in `Selection` tab to select/measure.
- **Keyboard**: `Ctrl+O` Open, `Ctrl+K` / `Ctrl+Shift+P` Command Palette, `Ctrl+R` Render PNG, `Ctrl+C` Copy image/text, `Ctrl+Z` / `Ctrl+Y` Undo/Redo, `R` Fit view, `Tab` Toggle inspector panel, `Ctrl++` / `Ctrl+-` / `Ctrl+0` UI scale, `Esc` Clear selection / close popover, `F1` / `?` Shortcuts help.
