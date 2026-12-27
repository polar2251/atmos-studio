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

`atmos` (`atmos-studio`) combines **ASE** (universal structure parsing, volumetric `.cube`/VASP grid loading, supercell replication, periodic wrapping) with **Blender Cycles** (`AgX` tone mapping, GPU/OptiX acceleration, coordination polyhedra, 3D vector arrows, dual-sign volumetric isosurfaces, atom emitters with radial glow halos, Bokeh DOF) and a **60 Hz-targeted PySide6 + OpenGL 3.3** interactive desktop studio.

**One CLI powers both worlds**: external terminal agents and the embedded Studio `Agent` tab both express scene operations with `atmos` commands and strict v1.0 `.style.json` / `.view.json` schemas.

---

## 1. Unified `atmos` CLI Reference

### `atmos inspect <input>`
Inspects `.cif`, `POSCAR`/`CONTCAR`/`.vasp`, `.xyz`/`.extxyz`, LAMMPS `.data`, `.json`, or volumetric files (`.cube`/`.cub`, `CHGCAR`, `AECCAR*`, `LOCPOT`, `ELFCAR`) and prints formula, element counts, `site_label` values, lattice lengths/angles, Z bounds, vector array keys, volumetric metadata (`grid_shape`, `value_range`, `voxel_size`, channels), and companion `.style.json` / `.view.json` paths (`--json`, `--replicate NX NY NZ`, `--type-map`, `--lammps-style`, `--index`).

### `atmos validate <files...> [--kind auto|style|view] [--upgrade] [--strict]`
Validates `.style.json` and `.view.json` files (or glob patterns) against strict v1.0 JSON Schemas (`schema_version: "1.0"` required; `--strict` is the default and is mutually exclusive with `--upgrade`, which upgrades legacy unversioned keys in memory before validating).

### `atmos render [input] [flags]`
| Flag | Values / Notes |
|---|---|
| `--style` | Built-in (`default`, `studio`, `matte`, `ball_and_stick`) or path to custom `.style.json`. |
| `--atom-style` | `vdw` (Bondi/Mantina/Alvarez Van der Waals space-filling, `bonds=none`), `ball-and-stick` (`table` bonds), `licorice` (`0.45x` + `table` bonds). |
| `--texture` | Surface finish. Core: `studio` (default), `clay`, `metallic`, `glossy`. ATMOS: `atmos_frosted`, `atmos_haze`, `atmos_ink`, `atmos_signature` (`atmos_brushed` on metals, `atmos_haze` on non-metals). Also `atmos_brushed`, `chalk`, `flat`. Earlier names map forward (`atmos_porcelain`→`clay`, `atmos_mist`→`atmos_haze`, `atmos_satin`→`atmos_brushed`). Saved as `style.material.finish` plus matching scalars (`style.v1`). |
| `--atom-color SPEC [...]` | Override per-element or per-atom colors, e.g. `Pt=#D0D0E0 0,1=#FF5500` or `0-3=#AABBCC`. |
| `--atom-material SPEC [...]` | Override per-element or per-atom finish (any `--texture` name), e.g. `Pt=atmos_brushed C=clay 0=atmos_ink`. |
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
| `--vectors MODE` / `--vector-source KEY` / `--vector-scale S` | Overlay 3D arrows (`none\|forces\|momenta\|magmoms\|displacement\|custom`), structure vector key, and length scale `S`. |
| `--vector-color COL` / `--vector-colormap MAP` | Fixed `#RRGGBB` color or magnitude colormap (`none\|viridis\|coolwarm\|plasma\|cividis\|teal_burgundy`). |
| `--vector-anchor MODE` / `--vector-normalization MODE` | Placement (`tail` outside sphere or `center` piercing atom); scaling (`none\|raw\|unit\|log\|sqrt\|median\|max\|percentile`). |
| `--vector-min-norm F` / `--vector-max-len F` | Filter vectors with `||v|| <= min_norm` and clamp rendered arrow length in Å. |
| `--vector-shaft-radius R` / `--vector-head-radius R` / `--vector-head-fraction F` | Arrow geometry radii (Å) and cone head length fraction (`0 < F < 1`). |
| `--vector-vmin F` / `--vector-vmax F` | Lower and upper magnitude bounds for `--vector-colormap`. |
| `--isosurface FILE` / `--isovalue VAL` | Load volumetric `.cube` / `CHGCAR` / `AECCAR*` / `LOCPOT` / `ELFCAR` (or `'none'`) and extract non-zero contour level `VAL`. |
| `--iso-dual` / `--no-iso-dual` | Extract both `+isovalue` and `-isovalue` lobes (or single signed lobe). |
| `--iso-alpha A` / `--iso-style ST` | Opacity in `[0.0, 1.0]` and surface shader (`translucent\|glass\|matte\|glossy\|flat\|studio`). |
| `--iso-pos-color COL` / `--iso-neg-color COL` | `#RRGGBB` colors for `+`/`-` lobes (defaults `#2B8C9E` teal, `#A63A50` burgundy). |
| `--iso-source CH` / `--iso-format FMT` | Volumetric channel (`total`, `spin`, `mag`, `diff`, `up`, `down`, `mx`, `my`, `mz`, `mo_1`) and format (`auto\|cube\|chgcar\|vasp\|locpot\|elfcar\|aeccar`). |
| `--iso-stride N` / `--iso-normalize-volume` / `--no-iso-normalize-volume` | Integer voxel downsample stride (`--iso-step` alias, `>= 1`) and optional division by `V_cell`. |
| `--slice MODE` / `--slice-depth D` | Cutaway cross-section slice (`none\|x\|y\|z\|camera`) and depth (`0.05..1.0` or `5..100`, default `0.5`). |
| `--z-depth-fade` / `--z-colormap MAP` | Fade subsurface Z layers gently / apply scientific Z-height colormap (`none\|viridis\|coolwarm\|plasma`). |
| `--replicate NX NY NZ` | Supercell replication along lattice vectors. |
| `--plane h,k,l[:offset[:#RRGGBB[:alpha]]]` | Repeatable Miller lattice plane (added to the style's `lattice_planes`), indexed against the unit cell and clipped to the `--replicate` / `--boundary` box. `offset` is in units of `d_hkl` (default `1`); negative indices work as-is (`--plane -1,1,0:0.5`); `(000)` is rejected. Needs a periodic 3D cell. |
| `--crop-z auto \| BOT,TOP` | Crop tall vacuum layers on slabs to `Z` margin (Å). |
| `--no-cell` / `--no-wrap` | Hide 12-edge unit cell wireframe / keep raw coordinates unwrapped. |
| `--background` | Final PNG background compositing: `transparent`, `white`, `dark`, or `#RRGGBB`. |
| `--resolution W H` / `--dpi N` / `--samples N` | Pixel dimensions (or `nature_1col`, `nature_2col`, `acs_1col`, `acs_2col`), DPI metadata, and Cycles samples. |
| `--type-map` / `--lammps-style` / `--format` / `--index` | LAMMPS type map (`"1:Al,2:C,3:H"`), LAMMPS atom style, ASE format, trajectory frame index. |
| `--out FILE.png` (`-o`) / `--save-blend FILE.blend` | Write Cycles PNG / `.blend` file. (Inside the Studio GUI, omitting `-o` updates the live 60fps OpenGL + Cycles preview without exporting a file.) |

### Other Subcommands & MCP Server (`atmos mcp`)
- `atmos look <input> [--auto] [--check] [--layout 2x2|single] [--size N] [--save-style s.json] [--save-view v.json] [--sync-gui] [--json]` — Headless `768×768` 2×2 contact sheet + deterministic PBC diagnostics (`CLASH`, `VACUUM_THIN`, `WRAP_SPLIT`, `FLOATING_ATOM`, `ADSORBATE_BURIED`, `FORCE_SPIKE`).
- `atmos patch <target.json> <expr...> [-o out.json] [--kind auto|style|view|project] [--selection IDX,IDX] [--input STRUCT] [--strict] [--sync-gui] [--json]` — 1-line declarative edits on `.style.json`, `.view.json`, or `.atmos.json` projects with fuzzy typo hints.
- `atmos compose <source> -o fig.(png|pdf) [--panels N] [--grid auto|2x2|1x4|1x2] [--top-side] [--title TEXT]` — Locked-camera journal multi-panel figure composer (no Blender required).
- `atmos profile [--topic ...] [--journal ...] [--instructions ...] [--reset-learned]` — Research Profile & learned preference memory (`<= 650` prompt chars).
- `atmos watch <input> [--style PATH] [--view PATH] [--check] [--interval SEC]` — Atomic live sync to open `atmos gui` (`~/.atmos/bridge/` & `~/.atmos/live_sync.json`).
- `atmos mcp` / `atmos-mcp` (`atmos install-mcp --target print|antigravity|claude|codex|cursor`) — Zero-dependency JSON-RPC 2.0 stdio server exposing **8 tools** (`4,713` schema bytes, `~1,178` tokens `< 1,350` budget):
  - `atmos_look`, `atmos_inspect` (supports `boundary`, `include_selection`, `include_semantics`, `include_profile`, `query`), `atmos_patch` (`.style.json`, `.view.json`, `.atmos.json`, `strict`), `atmos_compose`, `atmos_render` (reuses warm Cycles worker across calls), `atmos_validate` (`strict`), `atmos_edit` (`ops`: L1 edits + `BUILDER_ACTIONS` + `pack` + `relax` on structures or `.atmos.json`), and `atmos_analyze` (`kind`: `cn`, `rdf`, `acna`, `msd`, `displacement`, `neb`, `geometry`, `work_function`).
- `atmos convert <input> -o structure.json [--replicate NX NY NZ]`
- `atmos styles`
- `atmos gui [structure] [--style ...] [--view ...]` (auto-loads sibling `<stem>.style.json` & `<stem>.view.json` or `.atmos.json`)
- `atmos install-skill [--target all|antigravity|claude|codex]`
- `atmos install-addon` | `atmos install-desktop --build-exe`

---

## 2. Companion `.style.json`, `.view.json` & Lossless `.atmos.json` Contracts

All strict `.style.json` and `.view.json` files MUST include `"schema_version": "1.0"` and adhere to `additionalProperties: false`:

- **`elements`**: `colors`, `site_colors` (priority over `colors` via `.extxyz` `site_label`), `radii`, `site_radii`, `radius_mode: "vdw" | "covalent"` (`VDW_RADII` Z=1–109, optional `vdw_radii` / `site_vdw_radii`), `radius_scale`, `color_palette` (`"jmol"|"okabe_ito"|"tol_muted"`).
- **`material`**: `roughness`, `metallic`, `specular`, `coat_weight`, `coat_roughness`, `subsurface_weight`, `ao_factor`, optional named `"finish"` (any `--texture` name), plus optional `"metal"` / `"nonmetal"` profile dicts and `"by_element"` / `"by_site"` maps (finish name or profile dict; every profile dict accepts `"finish"`), e.g. `{"finish": "atmos_signature", "by_element": {"O": "atmos_ink"}}`.
- **`bonds`**: `enabled`, `mode`, `color_mode`, `color`, `bicolor_split` (`"center"` or `"surface"`), `radius`, `pair_radii`, `single_color_pairs`, `cutoffs`, `skip_pbc`.
- **`polyhedra`**: `enabled`, `centers`, `ligands`, `cutoff`, `min_vertices`, `max_vertices`, `color`, `colors`, `alpha`, `roughness`, `metallic`, `specular`, `ior`, `coat_weight`, `coat_roughness`, `bevel_width`, `bevel_segments`, `inset_scale`, `edge_radius`, `edge_color`, `edge_metallic`, `edge_roughness`, `show_center_bonds`, `center_bond_radius`.
- **`vectors`**: `enabled`, `mode`, `source`, `scale`, `color`, `colormap`, `anchor` (`"tail"|"center"`), `normalization`, `min_norm`, `max_len`, `shaft_radius`, `head_radius`, `head_fraction`, `vmin`, `vmax` (`null` or float with `vmax >= vmin`).
- **`isosurfaces`** (single spec object or array of spec objects): `enabled`, `file`, `source`, `format`, `isovalue`, `dual` (`signed_lobes` alias), `pos_color` (`color_pos`), `neg_color` (`color_neg`), `alpha`, `style` (`finish`), `stride` (`step`/`downsample`), `normalize_volume`, `two_sided`, `transparent_shadow`, `roughness`, `metallic`, `specular`, `ior`, `transmission_weight`.
- **`light_sources`**: `[{"element"|"site_label"|"index": ..., "color": "#RRGGBB"|"auto", "intensity": float, "halo": float}]`.
- **`annotations`**: `[{"kind": "distance"|"angle"|"tilt"|"dihedral"|"caption", "indices": [int, ...], "axis": "x"|"y"|"z"|"-z"|"c", "label": "optional", "text": "caption text", "pos": "auto"|"top"|"bottom"|"top-right"|"top-left"|"bottom-right"|"bottom-left", "color": "#RRGGBB", "offset_frac": float}]` (`"kind"` is canonical in v1.0; `--measure` / `--tilt` / `--caption` map here automatically).
- **`overlays`**: `{"axes": bool, "scale_bar": bool, "legend": bool, "labels": bool, "depth_fog": bool}`.
- **`lattice_planes`**: `[{"hkl": [h, k, l], "offset": float, "color": "#RRGGBB", "alpha": 0..1, "visible": bool, "label": str}]` (only `hkl` required; `offset` in units of `d_hkl`, default `1.0`; `(000)` is invalid).
- **`camera`, `cell`, `atom_mesh`, `lighting`, `world` & `render`**: top-level `world` (`color` RGB/RGBA float array `[r,g,b(,a)]` in `[0,1]`, `strength`), `lighting` (`sun`, `fill`, `rim`, `extra_lights` `AREA`/`SPOT`/`POINT`), `camera` (`type`, `lens`, `sensor_fit`, `dof`), `cell` (`enabled`, `radius`, `color`), `atom_mesh`, `render` (`samples`, `view_transform: "AgX"`, `look`, `exposure`, `background`).
- **`.view.json` (`view.v1`)**: `schema_version: "1.0"`, `camera_type` (`"ORTHO"|"PERSP"`), `sensor_fit` (`"AUTO"|"HORIZONTAL"|"VERTICAL"`), `sensor_width`, `sensor_height`, `ortho_scale`, `lens`, `location`, `rotation_quaternion`, `clip_start`, `clip_end`, `fit_to_scene`, `dof_enabled`, `dof_focus_distance`, `dof_focus_offset`, `dof_aperture`, `dof_fstop`, `dof_blades`, `resolution`, `preset`. Use `ViewportScene.from_neutral_dict(neutral, style=style)` + `fit_camera(...)` / `orbit` / `zoom` / `set_dof_focus(...)` -> `vp.to_view_dict(W, H)`.
- **Lossless `.atmos.json` (`atmos.project.v1`)**: Records `source` (path, SHA-256, fingerprint), `edit_journal`, `disabled_layers`, `expansion` (`replicate`, `boundary`, `pbc_mode`, `bond_rules`), `pipeline`, `color_by`, `probes`, and `presentation` (`style`/`style_ref`, `view`, `display` including `cutaway` and `z_depth_fade`, `render`, `atom_overrides` including anchor-keyed `alphas`, `backdrop`, `save_bg`, `overlays`, and `editor.layer_workspace`). Note: `style.v1.schema.json` and `view.v1.schema.json` remain closed Draft 2020-12 contracts.

---

## 3. Execution Modes (External CLI vs In-App Studio Agent)

### A. External Agents (Antigravity, Claude Code, Codex)
Run `atmos inspect`, `atmos look`, `atmos patch`, `atmos validate --strict`, and `atmos render` directly in shell (or via `atmos mcp` 8-tool JSON-RPC 2.0 stdio), writing `.style.json` / `.view.json` / `.atmos.json` when fine-grained styling (`site_colors`, `polyhedra`, `vectors`, `isosurfaces`, `bicolor_split: "surface"`, `extra_lights`, `annotations`) is needed.

### B. In-App Studio Agent & Desktop Workspace (`CURRENT STUDIO STATE (JSON)`)
- **Workspace**: Top bar presents `View | Layer 1..4 | +` (`MAX_LAYER_TABS = 4`; legacy 5–6 layer saves record `overflow_ids` and keep non-UI execution). Layer tabs mount `12` self-contained `TOOL_CATALOG` cards (`Build 4 / Analyze 4 / Studio 4`) with `LEGACY_TOOL_KEY_ALIASES` preserving all 27 legacy keys; Finish Gallery uses `4+4` disclosure while all `11` finishes remain valid. `Auto-Director` is **OFF** by default, `StudioAgentWindow(self)` is parented to the main window, and per-tab `AgentSessionState` isolates async turns. Constraints expose per-axis Selective Dynamics `T/F` + Z-band freeze with 3D badges; 2D plots couple a `1.5 px` playhead to 3D trajectory frames; and the streaming animation exporter writes trajectory/360° turntable MP4 (`ffmpeg`) or Pillow GIF/APNG with locked global `color_by` bounds.
- Respond with **ONLY one valid JSON object** (no markdown prose outside JSON):
```json
{
  "reply": "<concise answer in user language>",
  "cli": ["atmos render --radius-scale 1.3 --zoom 1.5 --focus-element O --dof-blur 0.7"],
  "style": {},
  "view": {},
  "actions": []
}
```
- **Use `"geometry"` in `CURRENT STUDIO STATE (JSON)`**: Read exact 0-based `adsorbate_indices`, `substrate_top_z`, `nearest_adsorbate_substrate_contacts` (`indices`, `distance_A`), and `adsorbate_internal_bonds` (`indices`, `distance_A`, `tilt_from_z_deg`) instead of guessing atom IDs, bond lengths, or tilt angles.
- **`"cli"`** (preferred for rendering/camera/DOF/lights/vectors/isosurfaces/annotations/display/validation): List of `atmos render ...` or `atmos validate ...` commands executed live against the active Studio scene as **1 undoable (`Ctrl+Z`) step**. Omit the input structure path and `-o` to update the active open scene directly without reloading; include `-o out.png` to also save a High-Res PNG.
- **`"style"`** / **`"view"`** (optional): Partial v1.0 `.style.json` / `.view.json` dicts merged live into the active Studio style/camera (same schema as Section 2 — e.g. `polyhedra`, `vectors`, `isosurfaces`, `bonds.bicolor_split`, `elements.site_colors`, `world`, `lighting`, `render.view_transform`, `annotations`).
- **`"actions"`** (optional UI-only helpers):
  - `select_atoms` (`mode: "all"|"clear"|"invert"|"spotlight"|"expand_shell"|"elements"|"sites"|"indices"|"z_range"`, `elements`, `sites`, `indices`, `cutoff`, `z_min`, `z_max`, `additive`)
  - `set_annotations` (`clear: bool`, `items: [{"kind": "distance"|"angle"|"tilt"|"dihedral"|"caption", "indices": [i, ...], "axis": "z", "label": "optional", "text": "...", "pos": "auto"}]`)
  - `set_opacity` (`opacity: 0.0..1.0` where `0.0` completely hides atoms with zero ghosting, `fade_selected`, `fade_unselected`, `show_selection_outline`)
  - `set_polyhedra`, `set_bonds_style`, `set_element_colors` (supports `colors`, `atom_colors`, `indices`, `elements`, `use_selected`, `color`, `reset`), `set_light_source`, `set_dof`, `set_camera` (supports `preset`, `orbit_deg`, `pan`, `zoom`, `fit`, `wrap`, `replicate`, `crop_z`, `save_bookmark: 1|2|3`, `recall_bookmark: 1|2|3`), `set_material` (supports `finish`, `by_element`, `atom_materials`, `indices`, `elements`, `use_selected`, `reset_atom_materials`), `set_lighting`, `set_render_settings`
  - `set_isosurface` (`enabled: bool`, `file`, `source`, `format`, `isovalue`, `dual`, `alpha`, `pos_color`, `neg_color`, `style`, `stride`, `normalize_volume`, `two_sided`, `transparent_shadow`)
  - `set_lattice_planes` (`planes: [{"hkl": [h, k, l], "offset", "color", "alpha", "visible", "label"}]` as in style `lattice_planes`, `replace: bool` default `true` (`false` appends), or `clear: true`), e.g. `{"action": "set_lattice_planes", "planes": [{"hkl": [1, 1, 1]}, {"hkl": [-1, 1, 0], "offset": 0.5}]}`
  - `align_view` (`uvw: [u, v, w]` lattice direction or `hkl: [h, k, l]` plane normal; fits the view and runs after other camera actions in the batch), e.g. `{"action": "align_view", "hkl": [1, 1, 1]}`
  - `set_display` (supports `atom_style`, `scale`, `texture`, `bonds`, `bond_color`, `palette`, `z_depth_fade`, `slice_mode: "none"|"x"|"y"|"z"|"camera"`, `slice_depth: 0.05..1.0`, `z_colormap`, `poly_alpha: 0.1..0.9`, `show_atoms`, `show_cell`, `show_axes`, `show_cell_vectors`, `show_polyhedra`, `show_scale_bar`, `show_hbonds`, `show_labels`, `show_legend`, `depth_fog`, `vectors`, `vector_source`, `vector_scale`, `vector_color`, `vector_colormap`, `vector_anchor`, `vector_normalization`, `vector_min_norm`, `vector_max_len`, `vector_shaft_radius`, `vector_head_radius`, `vector_head_fraction`, `vector_vmin`, `vector_vmax`, optional per-atom `indices`/`elements`/`sites`/`use_selected`, `reset_atom_styles`)
  - `step_trajectory` (`frame: "first"|"last"|"next"|"prev"|int`), `load_sample` (curated showcase keys: `"li2mno3_specimen"|"co_pt111_chgdiff"|"co_pt111_mlip_forces"|"con4_sac"|"neb_diffusion"|"cu_bulk"`, plus legacy aliases), `undo`, `redo`, `copy_image`, `render_high_res`, `render_top_side`.
  - `edit_structure` (`ops: [{"kind", "params"}]`): destructive unit-cell edits, staged as a ghost preview with a one-line diff (`+O +H · min dist 1.85 Å · CLASH 0 · fixed 18→18 · COPt36 → CO2Pt36`) and applied only when the user accepts (one journaled `Ctrl+Z` step). Kinds and params: `delete_atoms` (`uids`|`indices`), `substitute_element` (`uids`|`indices`, `element`), `add_atom` (`element`, `position` Å, `fractional`), `translate_atoms` (`uids`|`indices`, `delta`, `fractional`), `rotate_atoms` (`uids`|`indices`, `axis`, `angle_deg`, `center`), `set_fixed_atoms` (`uids`|`indices`, `fixed: true|false|[fa,fb,fc]`, `mode: "set"|"clear"`), `add_vacuum` (`axis: 0|1|2|"a"|"b"|"c"`, `vacuum` > 0 Å, `center`), `make_supercell` (`reps: [na,nb,nc]` or `matrix`), `cleave_surface` (`hkl`, `layers`, `vacuum`), `transform_cell` (`mode: "center"|"wrap"|"niggli"|"scale"`, `scale`, `scale_atoms`), plus molecular builders (`place_fragment`, `graft_fragment`, `adsorb_fragment`, `set_distance`, `set_angle`, `set_dihedral`, `declash`, `cap_hydrogens`). `indices` are 0-based unit-cell indices; multi-frame trajectories are refused.
- **Backdrop & Save BG Rules**: The default viewport backdrop is `Dark` and the default export `Save BG` is `Transparent`. NEVER emit `--background`, `backdrop`, or `save_bg` unless the user explicitly asks to change the background/theme.
- **Shortcuts**: `Ctrl+O` Open, `Ctrl+K` / `Ctrl+Shift+P` Command Palette, `Ctrl+R` Render PNG, `Ctrl+Z`/`Ctrl+Y` Undo/Redo, `1/2/3` (`Shift+1/2/3`) Camera Bookmarks, `Ctrl+C` Copy image/text, `R` Fit, `Esc` Clear selection.

---

## 4. Domain Publication Recipes & Anti-Patterns
- **Volumetric Differential Charge Density (`Δρ` `.cube` / `CHGCAR`)**:
  - `atmos render 04_co_pt111_chgdiff.cube --isosurface 04_co_pt111_chgdiff.cube --isovalue 0.015 --iso-dual --iso-pos-color "#2B8C9E" --iso-neg-color "#A63A50" --iso-alpha 0.48 --iso-style translucent --focus-element C --dof-blur 0.45`
  - Prefer calm academic dual-sign contrast (`#2B8C9E` teal / `#A63A50` burgundy) rather than garish Orange+Navy primaries. Keep `two_sided: true` and `transparent_shadow: true` for clean Cycles glass/translucent lobes.
- **MLIP / DFT 3D Force & Magnetic Vector Fields**:
  - `atmos render struct.extxyz --vectors forces --vector-source forces --vector-scale 1.35 --vector-normalization max --vector-anchor tail --vector-colormap teal_burgundy --vector-min-norm 0.05`
  - Use `--vector-anchor tail` so force arrows emerge cleanly outside atom spheres without z-fighting; use `--vector-anchor center` for collinear/spin magnetic moments (`--vectors magmoms`).
- **Cutaway Cross-Section Slice (e.g. cut half along Z/X/Y/camera)**:
  - Use `atmos render --slice z --slice-depth 0.5` (or `{"action": "set_display", "slice_mode": "z", "slice_depth": 0.5}`). Sliced atoms get exact `alpha=0.0` and are omitted from both OpenGL and Blender Cycles with zero ghost reflections.
- **Surface Adsorption Distance & Orientation (Hybrid Slab + Adsorbate)**:
  - Use `geometry.adsorbate_indices`, `geometry.nearest_adsorbate_substrate_contacts`, and `geometry.adsorbate_internal_bonds` to build a hybrid scene: matte/metallic `vdw` slab (suppresses bulk `M-M` bond clutter while retaining adsorbate–surface bonds), `ball-and-stick` adsorbate, `auto` bonds, hidden unit-cell cage when framed tightly, and pinned distance + tilt annotations.
  - Concrete example (when `Pt92–C100` and `C100–O101` come from `geometry`):
    `atmos render --atom-style vdw --atom-style-override 100,101=ball-and-stick --atom-material Pt=metallic C=glossy O=glossy --bonds auto --no-cell --view side-oblique --orbit 8 -6 --zoom 1.35 --measure 92,100=d(Pt-C) --tilt 100,101:z=CO tilt`
  - **Anti-patterns to avoid**: Do **not** draw unit-cell edges (`--no-cell`) across zoomed-in adsorption figures where cage bars bisect the molecule. Do **not** fade an entire multi-layer slab uniformly below `0.6` opacity (overlapping semitransparent spheres turn muddy); fade only deep subsurface layers if needed.
- **Oxide / Cathode Crystal (e.g. Li2MnO3)**: `atmos render struct.extxyz --atom-style ball-and-stick --polyhedra auto` + `"style": {"schema_version": "1.0", "polyhedra": {"centers": ["Mn"], "ligands": ["O"], "coat_weight": 0.35, "edge_radius": 0.025, "inset_scale": 0.997}}` (+ `site_colors` if `unique_site_labels` exist).
- **Single-Atom Catalyst (e.g. Co-N4 / Graphene)**: `atmos render sac.extxyz --light-element Co --light-power 1.4 --light-halo 1.45 --focus-element Co --dof-blur 0.6` + `"style": {"schema_version": "1.0", "bonds": {"bicolor_split": "surface", "single_color_pairs": ["C-C"]}}`.
- **Molecular Packing / Water (`H2O`)**: `atmos render water.xyz --atom-style vdw` for true space-filling van der Waals overlap (`O=1.52 Å, H=1.20 Å`), or `--atom-style ball-and-stick` for stick bonds.
- **Zoom & Bokeh on Target Element (e.g. Oxygen)**: `atmos render --radius-scale 1.35 --zoom 1.6 --center-element O --focus-element O --dof-blur 0.7`.
