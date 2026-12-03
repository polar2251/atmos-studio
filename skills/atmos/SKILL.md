---
name: atmos
description: >-
  Use this skill for both external headless `atmos` CLI workflows
  (Antigravity, Claude Code, Codex) and the embedded Studio Agent inside
  ATMOS (Atomic Modeling Studio): inspecting structures, writing `.style.json` / `.view.json`,
  adjusting viewport representation, polyhedra, lighting, Bokeh DOF, and rendering
  publication figures.
---

# ATMOS — Unified CLI & Studio Agent Skill

`atmos` (`atmos-studio`) combines **ASE** (universal structure parsing, supercell replication, periodic wrapping) with **Blender Cycles** (`AgX` tone mapping, GPU/OptiX acceleration, coordination polyhedra, atom emitters with radial glow halos, Bokeh DOF) and a **60 Hz-targeted PySide6 + OpenGL 3.3** interactive desktop studio.

**One CLI powers both worlds**: external terminal agents and the embedded Studio `Agent` tab both express scene operations with `atmos` commands and `.style.json` / `.view.json` schemas.

---

## 1. Unified `atmos` CLI Reference

### `atmos inspect <input>`
Inspects `.cif`, `POSCAR`/`CONTCAR`/`.vasp`, `.xyz`/`.extxyz`, LAMMPS `.data`, or `.json` and prints formula, element counts, `site_label` values, lattice lengths/angles, Z bounds, and companion `.style.json` / `.view.json` paths (`--json`, `--replicate NX NY NZ`, `--type-map`, `--index`).

### `atmos render [input] [flags]`
| Flag | Values / Notes |
|---|---|
| `--style` | Built-in (`default`, `studio`, `matte`, `ball_and_stick`) or path to custom `.style.json`. |
| `--atom-style` | `vdw` (Bondi/Mantina/Alvarez Van der Waals space-filling, `bonds=none`), `ball-and-stick` (`table` bonds), `licorice` (`0.45x` + `table` bonds). |
| `--texture` | Surface finish: `studio`, `chalk`, `flat`, `metallic`, `glossy`. |
| `--atom-color SPEC [...]` | Override per-element or per-atom colors, e.g. `Pt=#D0D0E0 0,1=#FF5500` or `0-3=#AABBCC`. |
| `--atom-material SPEC [...]` | Override per-element or per-atom finish (`studio\|chalk\|flat\|metallic\|glossy`), e.g. `C=glossy 0=chalk`. |
| `--atom-style-override SPEC [...]` | Override per-element or per-atom display style (`vdw\|ball-and-stick\|licorice\|default`), e.g. `100,101=ball-and-stick`. Hybrid `vdw` + `ball-and-stick` keeps adsorbate–surface bonds while suppressing `vdw–vdw` bulk bonds. |
| `--radius-scale FLOAT` | Continuous sphere radius multiplier (`0.3..2.0`). |
| `--bonds` / `--bond-color` | Bonds: `table` \| `auto` \| `none` (`auto` detects metal–adsorbate coordination without custom `cutoffs`). Color: `style` \| `single` \| `bicolor`. |
| `--polyhedra` | `style` (follow JSON), `auto` (detect TM polyhedra excluding Group 1/2), `none`. |
| `--view` / `--fit-view` | `iso`, `side-oblique`, `a`, `b`, `c`, `a*`, `b*`, `c*`, or `.view.json`. `--fit-view` re-fits `view.json` framing to a new cell. |
| `--zoom FACTOR` | Magnification factor (`>1.0` zooms IN closer, `<1.0` zooms OUT). |
| `--orbit YAW PITCH` | Relative camera orbit in degrees (`[yaw_deg, pitch_deg]`). |
| `--center-element EL [...]` | Re-center camera target on specified element(s). |
| `--focus-element EL [...]` | Lock Bokeh depth-of-field focal plane on specified element(s). |
| `--dof-blur FLOAT` / `--dof-fstop F` | Enable Bokeh DOF with blur strength (`0.05..2.0`, e.g. `0.6`) or f-stop (`2.4`). |
| `--light-element EL [...]` | Turn element atom(s) into point light sources with radial optical halo. |
| `--light-color COL` / `--light-power P` / `--light-halo H` | Emitter color (`#RRGGBB` or `auto`), intensity (`0.2..3.0`), halo (`0.0..2.5`). |
| `--measure SPEC [...]` | Pin persistent distance (`i,j[=lbl]`), angle (`i,j,k[=lbl]`), or dihedral (`i,j,k,l[=lbl]`) annotation (0-based indices) on OpenGL & Cycles PNGs. |
| `--tilt SPEC [...]` | Pin bond tilt-angle callout from axis (`i,j[:x\|y\|z][=lbl]`, default `z`) on OpenGL & Cycles PNGs. |
| `--caption SPEC [...]` | Pin text description callout onto atom(s): `i[,j]=Caption text[@top-right][#RRGGBB]` (use `\n` for multi-line callouts). |
| `--palette NAME` | Element palette (`jmol`, `okabe_ito`, `tol_muted`) for colorblind-safe publication contrast. |
| `--legend` / `--depth-fog` | `--legend`: overlay element/site legend card on viewport & PNG; `--depth-fog`: atmospheric depth fade in OpenGL. |
| `--vectors MODE` / `--vector-scale S` | Overlay 3D arrows for atomic `forces` or `magmoms` (`none\|forces\|magmoms`, multiplier `S`). |
| `--slice MODE` / `--slice-depth D` | Cutaway cross-section slice (`none\|x\|y\|z\|camera`) and depth (`0.05..1.0` or `5..100`, default `0.5`). |
| `--z-depth-fade` / `--z-colormap MAP` | Fade subsurface Z layers gently / apply scientific Z-height colormap (`none\|viridis\|coolwarm\|plasma`). |
| `--replicate NX NY NZ` | Supercell replication along lattice vectors. |
| `--crop-z auto \| BOT,TOP` | Crop tall vacuum layers on slabs to `Z` margin (Å). |
| `--no-cell` / `--no-wrap` | Hide 12-edge unit cell wireframe / keep raw coordinates unwrapped. |
| `--background` | Final PNG background compositing: `transparent`, `white`, `dark`, or `#RRGGBB`. |
| `--resolution W H` / `--samples N` | Pixel dimensions (or `nature_1col`, `nature_2col`, `acs_1col`, `acs_2col`) and Cycles samples. |
| `--type-map` / `--format` / `--index` | LAMMPS type map (`"1:Al,2:C,3:H"`), ASE format, trajectory frame index. |
| `--out FILE.png` (`-o`) / `--save-blend FILE.blend` | Write Cycles PNG / `.blend` file. (Inside the Studio GUI, omitting `-o` updates the live 60fps OpenGL + Cycles preview without exporting a file.) |

### Other Subcommands
- `atmos convert <input> -o structure.json [--replicate NX NY NZ]`
- `atmos styles`
- `atmos gui [structure] [--style ...] [--view ...]` (auto-loads sibling `<stem>.style.json` & `<stem>.view.json`)
- `atmos install-skill [--target all|antigravity|claude|codex]`
- `atmos install-addon` | `atmos install-desktop --build-exe`

---

## 2. Companion `.style.json` & `.view.json` Schemas

- **`elements`**: `colors`, `site_colors` (priority over `colors` via `.extxyz` `site_label`), `radii`, `site_radii`, `radius_mode: "vdw"` (`VDW_RADII` Z=1–109, optional `vdw_radii` / `site_vdw_radii`), `radius_scale`.
- **`material`**: `roughness`, `metallic`, `specular`, `coat_weight`, `coat_roughness`, `subsurface_weight`, `ao_factor`, plus optional `"metal"` / `"nonmetal"` / `"by_element"` / `"by_site"` sub-dicts (`"studio"|"chalk"|"flat"|"metallic"|"glossy"`).
- **`bonds`**: `enabled`, `mode`, `color_mode`, `bicolor_split` (`"center"` or `"surface"`), `radius`, `pair_radii`, `single_color_pairs`, `cutoffs`, `skip_pbc`.
- **`polyhedra`**: `enabled`, `centers`, `ligands`, `cutoff`, `min_vertices`, `max_vertices`, `color`, `alpha`, `roughness`, `ior`, `coat_weight`, `bevel_width`, `inset_scale`, `edge_radius`, `edge_color`, `show_center_bonds`, `center_bond_radius`.
- **`light_sources`**: `[{"element"|"site_label"|"index": ..., "color": "#RRGGBB"|"auto", "intensity": float, "halo": float}]`.
- **`annotations`**: `[{"type": "distance"|"angle"|"tilt"|"dihedral"|"caption", "indices": [int, ...], "axis": "x"|"y"|"z", "label": "optional", "text": "caption text", "pos": "auto"|"top-right"|"top-left"|"bottom-right"|"bottom-left"}]` (also set via `--measure` / `--tilt` / `--caption` or Studio `Pin Measure` / `Pin Tilt` / `Add Caption`).
- **`lighting` & `render`**: `sun`, `fill`, `rim`, `extra_lights` (`AREA`/`SPOT`/`POINT`), `samples`, `view_transform: "AgX"`, `look`, `exposure`, `background`.
- **Headless `.view.json` framing**: Use `ViewportScene.from_neutral_dict(neutral, style=style)` + `fit_camera(...)` / `orbit` / `zoom` / `set_dof_focus_atom` -> `vp.to_view_dict(W, H)`.

---

## 3. Execution Modes (External CLI vs In-App Studio Agent)

### A. External Agents (Antigravity, Claude Code, Codex)
Run `atmos inspect` and `atmos render ...` directly in shell, writing `.style.json` / `.view.json` when fine-grained styling (`site_colors`, `polyhedra`, `bicolor_split: "surface"`, `extra_lights`, `annotations`) is needed.

### B. In-App Studio Agent (when `CURRENT STUDIO STATE (JSON)` is provided)
Respond with **ONLY one valid JSON object** (no markdown prose outside JSON):
```json
{
  "reply": "<concise answer in user language>",
  "cli": ["atmos render --radius-scale 1.3 --zoom 1.5 --focus-element O --dof-blur 0.7"],
  "style": {},
  "actions": []
}
```
- **Use `"geometry"` in `CURRENT STUDIO STATE (JSON)`**: Read exact 0-based `adsorbate_indices`, `substrate_top_z`, `nearest_adsorbate_substrate_contacts` (`indices`, `distance_A`), and `adsorbate_internal_bonds` (`indices`, `distance_A`, `tilt_from_z_deg`) instead of guessing atom IDs, bond lengths, or tilt angles.
- **`"cli"`** (preferred for rendering/camera/DOF/lights/annotations/display): List of `atmos render ...` commands executed live against the active Studio scene as **1 undoable (`Ctrl+Z`) step**. Omit the input structure path and `-o` to update the active open scene directly without reloading; include `-o out.png` to also save a High-Res PNG.
- **`"style"`** (optional): Partial `.style.json` dict merged live into the active Studio style (same schema as Section 2 — e.g. `polyhedra`, `bonds.bicolor_split`, `bonds.single_color_pairs`, `bonds.cutoffs`, `elements.site_colors`, `material`, `lighting`, `render.view_transform`, `annotations`).
- **`"actions"`** (optional UI-only helpers):
  - `select_atoms` (`mode: "all"|"clear"|"invert"|"spotlight"|"expand_shell"|"elements"|"sites"|"indices"|"z_range"`, `elements`, `sites`, `indices`, `cutoff`, `z_min`, `z_max`, `additive`)
  - `set_annotations` (`clear: bool`, `items: [{"type": "distance"|"angle"|"tilt"|"dihedral", "indices": [i, ...], "axis": "z", "label": "optional"}]`)
  - `set_opacity` (`opacity: 0.0..1.0` where `0.0` completely hides atoms with zero ghosting, `fade_selected`, `fade_unselected`, `show_selection_outline`)
  - `set_polyhedra`, `set_bonds_style`, `set_element_colors` (supports `colors`, `atom_colors`, `indices`, `elements`, `use_selected`, `color`, `reset`), `set_light_source`, `set_dof`, `set_camera` (supports `preset`, `orbit_deg`, `pan`, `zoom`, `fit`, `wrap`, `replicate`, `crop_z`, `save_bookmark: 1|2|3`, `recall_bookmark: 1|2|3`), `set_material` (supports `finish`, `by_element`, `atom_materials`, `indices`, `elements`, `use_selected`, `reset_atom_materials`), `set_lighting`, `set_render_settings`, `set_display` (supports `atom_style`, `scale`, `texture`, `bonds`, `bond_color`, `palette`, `z_depth_fade`, `slice_mode: "none"|"x"|"y"|"z"|"camera"`, `slice_depth: 0.05..1.0`, `z_colormap`, `poly_alpha: 0.1..0.9`, `show_atoms`, `show_cell`, `show_axes`, `show_cell_vectors`, `show_polyhedra`, `show_scale_bar`, `show_hbonds`, `show_labels`, `show_legend`, `depth_fog`, `vectors`, `vector_scale`, optional per-atom `indices`/`elements`/`sites`/`use_selected`, `reset_atom_styles`)
  - `step_trajectory` (`frame: "first"|"last"|"next"|"prev"|int`), `load_sample` (`"cu_bulk"|"water_box"|"co_pt111"|"ch3oh_cu111"|"hbond_ring"|"batio3_perovskite"|"mos2_hex"|"neb_diffusion"|"li2mno3_specimen"|"lips_md"|"con4_sac"|"fe_forces_mag"`), `undo`, `redo`, `copy_image`, `render_high_res`, `render_top_side`.
- **Backdrop & Save BG Rules**: The default viewport backdrop is `Dark` and the default export `Save BG` is `Transparent`. NEVER emit `--background`, `backdrop`, or `save_bg` unless the user explicitly asks to change the background/theme.
- **Shortcuts**: `Ctrl+O` Open, `Ctrl+R` Render PNG, `Ctrl+Z`/`Ctrl+Y` Undo/Redo, `Ctrl+K` Command Palette, `1/2/3` (`Shift+1/2/3`) Camera Bookmarks, `Ctrl+C` Copy image/text, `R` Fit, `Esc` Clear selection.

---

## 4. Domain Publication Recipes & Anti-Patterns
- **Cutaway Cross-Section Slice (e.g. cut half along Z/X/Y/camera)**:
  - Use `atmos render --slice z --slice-depth 0.5` (or `{"action": "set_display", "slice_mode": "z", "slice_depth": 0.5}`). Sliced atoms get exact `alpha=0.0` and are omitted from both OpenGL and Blender Cycles with zero ghost reflections.
- **Surface Adsorption Distance & Orientation (Hybrid Slab + Adsorbate)**:
  - Use `geometry.adsorbate_indices`, `geometry.nearest_adsorbate_substrate_contacts`, and `geometry.adsorbate_internal_bonds` to build a hybrid scene: matte/metallic `vdw` slab (suppresses bulk `M-M` bond clutter while retaining adsorbate–surface bonds), `ball-and-stick` adsorbate, `auto` bonds, hidden unit-cell cage when framed tightly, and pinned distance + tilt annotations.
  - Concrete example (when `Pt92–C100` and `C100–O101` come from `geometry`):
    `atmos render --atom-style vdw --atom-style-override 100,101=ball-and-stick --atom-material Pt=metallic C=glossy O=glossy --bonds auto --no-cell --view side-oblique --orbit 8 -6 --zoom 1.35 --measure 92,100=d(Pt-C) --tilt 100,101:z=CO tilt`
  - **Anti-patterns to avoid**: Do **not** draw unit-cell edges (`--no-cell`) across zoomed-in adsorption figures where cage bars bisect the molecule. Do **not** fade an entire multi-layer slab uniformly below `0.6` opacity (overlapping semitransparent spheres turn muddy); fade only deep subsurface layers if needed.
- **Oxide / Cathode Crystal (e.g. Li2MnO3)**: `atmos render struct.extxyz --atom-style ball-and-stick --polyhedra auto` + `"style": {"polyhedra": {"centers": ["Mn"], "ligands": ["O"], "coat_weight": 0.35, "edge_radius": 0.025, "inset_scale": 0.997}}` (+ `site_colors` if `unique_site_labels` exist).
- **Single-Atom Catalyst (e.g. Co-N4 / Graphene)**: `atmos render sac.extxyz --light-element Co --light-power 1.4 --light-halo 1.45 --focus-element Co --dof-blur 0.6` + `"style": {"bonds": {"bicolor_split": "surface", "single_color_pairs": ["C-C"]}}`.
- **Molecular Packing / Water (`H2O`)**: `atmos render water.xyz --atom-style vdw` for true space-filling van der Waals overlap (`O=1.52 Å, H=1.20 Å`), or `--atom-style ball-and-stick` for stick bonds.
- **Zoom & Bokeh on Target Element (e.g. Oxygen)**: `atmos render --radius-scale 1.35 --zoom 1.6 --center-element O --focus-element O --dof-blur 0.7`.
