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
  - **Center (`TopModeBar`)**: 4 editing mode tabs: **`View`**, **`Lighting`**, **`Selection`**, and **`Agent`**.
  - **Right**: Backdrop selector dots (**Dark**, **White**, **Transparent**), **Undo / Redo** (`Ctrl+Z` / `Ctrl+Y`), **Copy** (`Ctrl+C`), and the **`Render | ⌄`** split button. Clicking **`Render`** triggers Cycles high-resolution rendering (`Ctrl+R`); clicking the **`⌄`** chevron opens or closes the **5th inspector panel (`Render`)**, while right-clicking either half opens quick export actions (**Render High-Res PNG**, **Render Top + Side Panel**, **Batch Render Folder...**, **Open in Blender**, **Show Output Folder**, and **Export Background**).
- **Center 3D Viewport (`AtomicGLViewport`)**:
  - Hardware-accelerated OpenGL 3.3 viewport with a subtle render-frame passepartout guide indicating the exact output aspect ratio, optional live Cycles preview overlay, hover atom tooltip (`35 ms` debounce, suppressed during drag), draggable **Favorites** floating hotbar at the bottom, and toggleable HUD overlays (**Ref Axes**, **Scale Bar (Å)**, **Legend**, optional **FPS** indicator).
  - Press **`Tab`** (when no text field has focus) to toggle the right inspector panel for full-canvas viewing.
- **Right Inspector Panel**:
  - Displays the active inspector page (**`View`**, **`Lighting`**, **`Selection`**, **`Agent`**, or **`Render`**) with collapsible **`CollapsibleSection`** accordions to keep advanced controls organized.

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
- **Display Mode**: **Van der Waals** (Cordero 2008 / Bondi-Mantina-Alvarez space-filling), **Ball and Stick**, **Licorice**; global **Scale** multiplier, **Bond** mode (`table`, `auto`, `none`) and color (`style`, `bicolor`, `single`), **Finish** sphere picker (**Studio**, **Chalk**, **Flat**, **Metallic**, **Glossy**), and structural overlays (**Crystal Lattice**, **Polyhedra**, **H-Bonds**, **Ref Axes**, **Scale Bar**, **Atom Labels**, **Legend**, **Auto Cycles Preview**).
- **`Slicing & Shading`**: Cross-section cutaway slice (`none`, `x`, `y`, `z`, `camera`) with depth fraction slider, **Z-Depth Fade**, **Z-Colormap** (`none`, `viridis`, `coolwarm`, `plasma`), and **Depth Fog**.
- **`Vectors`**: Select vector source (`none`, `forces`, `momenta`, `magmoms`, `displacement`, custom key), **Scale**, **Normalization** (`median`, `raw`, `unit`, `log`, `sqrt`, `max`, `percentile`), **Anchor** (`tail` outside atom radius or `center`), **Colormap** (`none`, `viridis`, `coolwarm`, `plasma`, `cividis`, `teal_burgundy`), fixed color, `min_norm`, `max_len`, and shaft/head geometry.
- **`Isosurfaces`**: Load `.cube` or VASP `CHGCAR`/`AECCAR*`/`LOCPOT`/`ELFCAR` grids (or toggle grid loaded with the structure), set contour **Isovalue**, toggle **Dual (+/-) Lobes**, adjust **Opacity**, choose **Pos / Neg** colors, shader finish (`translucent`, `glass`, `matte`, `glossy`, `flat`, `studio`), channel source, downsample stride, and `V_cell` normalization.
- **`Supercell`**: `Replicate (a, b, c)`, **Wrap PBC**, and **Crop Z** slab vacuum framing.

### `Lighting` Tab
- Interactive **Key Light Hemisphere** widget, sun energy/angle/softness, fill & rim controls, camera presets (`ISO`, `Side`, `a`, `b`, `c`, `a*`, `b*`, `c*`), projection toggle (`ORTHO` / `PERSP`), and **`Bokeh (Depth of Field)`** collapsible section (`Focus Selected`, focus plane offset, aperture f-stop / blur).

### `Selection` Tab
- Filterable 4-column **Atom Coordinate Table** (`Atom ▾`, `X (Å)`/`a`, `Y (Å)`/`b`, `Z (Å)`/`c` with **Cart / Frac** toggle and Excel-style element/site filter), real-time distance / angle / dihedral / tilt readout card, **Fade Selected / Unselected** opacity slider, **`Per-Atom Overrides`** collapsible section (style, material finish, custom color), and **`Atom Light Source`** collapsible section (colored point-light emitter, power, and radial optical halo).
- Clicking atoms in the 3D viewport is active in `Selection` mode and opens a compact **`AtomContextPopover`** near the atom (`+Shell`, 5 academic color swatches, `Glow`, `Poly`, `Pin`, close).

### `Agent` Tab & Live External MCP Sync
- Natural-language scene editing powered by **Google Gemini**, **ChatGPT Codex CLI**, or **Claude Code CLI** with dynamic model discovery, optional viewport vision snapshot attachment, `/` slash-command menu (`/polyhedra`, `/vectors`, `/isosurface`, `/validate`, `/glow`, `/bokeh`, `/zoom`, `/studio`, `/bonds`, `/colors`, `/spotlight`, `/slab`, `/supercell`, `/backdrop`, `/journal`, `/render`, `/topside`, `/undo`, `/help`), `Up`/`Down` prompt history, and single-step `Ctrl+Z` undo/redo.
- **Headless External Agents (`atmos look`, `atmos patch`, `atmos watch` & `atmos mcp`)**: Register ATMOS with external coding agents (`atmos install-mcp --target antigravity|claude|codex|cursor` and `atmos install-skill --target all`). When an external agent invokes `atmos watch <file> --check`, `atmos look --sync-gui`, or MCP `atmos_look`/`atmos_patch(..., sync_gui=true)`, an open `atmos gui` session polls `~/.atmos/live_sync.json` every `750 ms` and displays the top-right `LiveWatchPill` (hidden by default until external sync arrives, or toggleable from `...` menu) to reload the synced scene automatically.
- **Spatial-Native Viewport Controls ("Cursor for Atoms")**:
  - **`Edit / AI` (`Ctrl+K`) Inline Command Bar**: Accessible from the bottom quick bar or `Ctrl+K`. Floating bar over the 3D canvas with natural-language prompts, 1-click quick chips (`Top View`, `Ball & Stick`, `Highlight @sel`, `White BG`, `Compare A/B/C`), patch-key autocomplete, and an automatic ~30-token `@sel` anchor for selected atoms. Executes 1-line `patch` commands locally in `< 5 ms` (e.g. `bonds.radius=0.14; @sel.color=#1E7A56`), routes natural language to the AI copilot, and keeps Command Palette available via `>` prefix or `Ctrl+Shift+P`.
  - **3D Ghost Diff (`Accept ↵` / `Reject Esc` / `Space`)**: Inline patches, inline AI edits, concurrent AI edits, and visual variants stage as a reversible 3D Ghost Diff with a clean viewport frame cue (zero per-atom clutter); hold `Space` (or click `Original`) to peek the true pre-diff baseline, press `Enter` to commit 1 clean undo step, or press `Esc`/`Ctrl+Z` to restore original.
  - **`A/B/C` (`Ctrl+Shift+V`) Visual Thumbnail Bar**: Accessible from the bottom quick bar or `Ctrl+Shift+V`. Renders three schema-v1.0 presets (`A: Studio`, `B: Publication`, `C: Spotlight`) on a background CPU thread (`~62 ms` median on `CO/Pt(111)`) for 1-click Ghost Diff comparison while preserving the original baseline across consecutive clicks.
  - **Reverse Spatial Feedback (`Ask AI` & `Copy @sel`)**: Clicking atoms writes structured selection metadata to `~/.atmos/spatial_selection.json` (readable by `atmos_inspect(include_selection=true)`) and attaches a compact `@sel` chip in the built-in `Agent` tab. In `AtomContextPopover`, `Ask AI` opens `Ctrl+K` with `@sel` attached, while `Copy @sel` copies a concise `@sel(...)` tag to the clipboard for external agents.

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
- **Keyboard**: `Ctrl+O` Open, `Ctrl+K` Inline Command Bar (`@sel` + 1-line patch / AI), `Ctrl+Shift+P` Command Palette, `Ctrl+Shift+V` A/B/C Visual Variants, `Ctrl+R` Render PNG, `Ctrl+C` Copy image/text, `Ctrl+Z` / `Ctrl+Y` Undo/Redo, `R` Fit view, `Tab` Toggle inspector panel, `Ctrl++` / `Ctrl+-` / `Ctrl+0` UI scale, `Enter` / `Esc` / `Space` Ghost Diff Accept / Reject / Original peek, `Esc` Clear selection / close popover, `F1` / `?` Shortcuts help.
