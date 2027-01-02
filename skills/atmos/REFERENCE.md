---
name: atmos
description: >-
  Use this skill for headless `atmos` CLI and MCP workflows
  (Antigravity, Claude Code, Codex, Cursor) and the live GUI companion (`MCP Live`):
  inspecting structures, building/editing models, writing `.style.json` / `.view.json`,
  adjusting viewport representation, polyhedra, lighting, Bokeh DOF, and rendering
  publication figures.
---

# ATMOS — Unified CLI & MCP Reference

`atmos` (`atmos-studio`) combines **ASE** (universal structure parsing, volumetric `.cube`/VASP grid loading, supercell replication, periodic wrapping) with **Blender Cycles** (`AgX` tone mapping, GPU/OptiX acceleration, coordination polyhedra, 3D vector arrows, dual-sign volumetric isosurfaces, atom emitters with radial glow halos, Bokeh DOF) and a **60 Hz-targeted PySide6 + OpenGL 3.3** desktop companion (`View | Edit | Render` + `MCP Live`).

**One CLI/MCP core powers both headless and interactive workflows**: external terminal agents operate through `atmos` CLI commands, the 9-tool `atmos mcp` stdio server, and strict v1.0 `.style.json` / `.view.json` / `.atmos.json` contracts, with optional live sync to the open GUI.

---

## 1. Unified `atmos` CLI Reference

### `atmos inspect <input>`
Inspects `.cif`, `POSCAR`/`CONTCAR`/`.vasp`, `.xyz`/`.extxyz`, LAMMPS `.data`, `.json`, or volumetric files (`.cube`/`.cub`, `CHGCAR`, `AECCAR*`, `LOCPOT`, `ELFCAR`) and prints formula, element counts, `site_label` values, lattice lengths/angles, Z bounds, vector array keys, volumetric metadata (`grid_shape`, `value_range`, `voxel_size`, channels), and companion `.style.json` / `.view.json` paths (`--json`, `--replicate NX NY NZ`, `--type-map`, `--lammps-style`, `--index`).

### `atmos validate <files...> [--kind auto|style|view|project] [--strict]`
Validates `.style.json`, `.view.json`, and `.atmos.json` files (or glob patterns) against strict v1.0 JSON Schemas (`schema_version: "1.0"` required; `--strict` also fails on project SHA-256 changes).

### `atmos render [input] [flags]`
| Flag | Values / Notes |
|---|---|
| `--style` | Built-in (`default`, `studio`, `matte`, `ball_and_stick`) or path to custom `.style.json`. |
| `--atom-style` | `vdw` (Bondi/Mantina/Alvarez Van der Waals space-filling, `bonds=none`), `ball-and-stick` (`table` bonds), `licorice` (`0.45x` + `table` bonds). |
| `--texture` | Surface finish. Core: `studio` (default), `clay`, `metallic`, `glossy`. ATMOS: `atmos_frosted`, `atmos_haze`, `atmos_ink`, `atmos_signature` (`atmos_brushed` on metals, `atmos_haze` on non-metals). Also `atmos_brushed`, `chalk`, `flat`. Saved as `style.material.finish` plus matching scalars (`style.v1`). |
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
| `--crop-z auto \| none \| BOT,TOP \| ZMIN:ZMAX` | Camera crop along `z` (Å): margins around the atoms or an absolute window. Use `--crop-z=-1,2` for negative values. |
| `--hide-h`, `--h-scale F`, `--color-by element\|lammps_type\|mol_id`, `--united-atom`, `--slice-z auto\|none\|ZMIN:ZMAX` | Large molecular systems (also on `look` / `compose`): hide C-bonded H (keeps -OH), shrink H, color by LAMMPS type or molecule (metal-containing substrates keep element colors), CHx beads, hide a sandwich's upper slab or atoms outside a window. |
| `--no-cell` / `--no-wrap` | Hide 12-edge unit cell wireframe / keep raw coordinates unwrapped. |
| `--background` | Final PNG background compositing: `transparent`, `white`, `dark`, or `#RRGGBB`. |
| `--resolution W H` / `--dpi N` / `--samples N` | Pixel dimensions (or `nature_1col`, `nature_2col`, `acs_1col`, `acs_2col`), DPI metadata, and Cycles samples. |
| `--type-map` / `--lammps-style` / `--format` / `--index` | LAMMPS type map (`"1:Al,2:C,3:H"`), LAMMPS atom style, ASE format, trajectory frame index. |
| `--out FILE.png` (`-o`) / `--save-blend FILE.blend` | Write Cycles PNG / `.blend` file. (Inside the Studio GUI, omitting `-o` updates the live 60fps OpenGL + Cycles preview without exporting a file.) |

### Other Subcommands & MCP Server (`atmos mcp`)
- `atmos look <input> [--auto] [--check] [--layout 2x2|single] [--size N] [--crop-z auto|none|BOT,TOP|ZMIN:ZMAX] [--side-axis auto|a|b] [--type-map MAP] [--save-style s.json] [--save-view v.json] [--sync-gui] [--json]` — Headless `768×768` 2×2 contact sheet + deterministic PBC diagnostics (`CLASH`, `VACUUM_THIN`, `WRAP_SPLIT`, `FLOATING_ATOM`, `ADSORBATE_BURIED`, `FORCE_SPIKE`, `HH_CONTACT`, `SLAB_WRAPS_PBC`). `geometry` gives `vacuum.slab_center_frac` for VASP `DIPOL`, lists adsorbate molecules (`adsorbate_count`, `adsorbate_index_ranges` above 128 atoms) and `motif: "confined_sandwich"`; `recommended_render_cmd` repeats the loader flags.
- `atmos patch <target.json> <expr...> [-o out.json] [--kind auto|style|view|project] [--selection IDX,IDX] [--input STRUCT] [--strict] [--sync-gui] [--json]` — 1-line declarative edits on `.style.json`, `.view.json`, or `.atmos.json` projects with fuzzy typo hints.
- `atmos compose <trajectory> -o traj.mp4 [--fps N] [--stride N] [--engine cycles]` — Locked-camera H.264 trajectory video (MCP: `atmos_compose(out="traj.mp4", stride=5)`).
- `atmos compose <source...> -o fig.(png|pdf) [--panels N] [--grid auto|2x2|1x4|1x2] [--type-map MAP] [--unwrap] [--no-wrap] [--legend|--no-legend] [--crop-z ...] [--align-z none|min|center|substrate] [--align-bottom] [--top-side] [--title TEXT]` — Locked-camera journal multi-panel figure composer (no Blender required).
- `atmos build <slab|hydroxylate|pack|sandwich|polymer> ... -o out.extxyz [--json]` — Headless slab cleaving, surface `-OH` capping (`--strip-outer-metal`), `x/y/z`-subregion molecular packing, CG→AA 9-monomer block-copolymer melts/ribbons (`PE/PP/PIB/PS/PCHE/PTFE/PVDF/PEO/PAA`), and double-slab sandwich assembly (also in MCP `atmos_edit`: `build_slab`, `hydroxylate_slab`, `build_polymer`, `pack`, `assemble_sandwich`).
- `atmos profile [--topic ...] [--journal ...] [--gui-mode auto|headless|on_request|on_edit] [--instructions ...] [--reset-learned]` — Research Profile, explicit MCP GUI launch policy (`auto` resolves to `headless`), & learned preference memory (`<= 650` prompt chars).
- `atmos watch <input> [--style PATH] [--view PATH] [--check] [--interval SEC]` — Atomic live sync to open `atmos gui` (`~/.atmos/bridge/` & `~/.atmos/live_sync.json`).
- `atmos mcp` / `atmos-mcp` (`atmos install-mcp --target print|antigravity|claude|codex|cursor`) — Zero-dependency JSON-RPC 2.0 stdio server exposing **9 self-documenting tools** (`15,366` schema bytes, `~3,842` tokens, headless by default):
  - `atmos_look`, `atmos_inspect` (supports `boundary`, `include_selection`, `include_semantics`, `include_profile`, `query`), `atmos_patch` (`.style.json`, `.view.json`, `.atmos.json`, `strict`), `atmos_compose`, `atmos_render` (reuses warm Cycles worker across calls), `atmos_validate` (`strict`), `atmos_edit` (`ops`: L1 edits + `BUILDER_ACTIONS` + `build_slab` + `hydroxylate_slab` + `build_polymer` + `pack` + `assemble_sandwich` + `relax` on structures or `.atmos.json`), `atmos_analyze` (`kind`: `cn`, `rdf`, `acna`, `msd`, `displacement`, `neb`, `geometry`, `work_function`), and `atmos_gui` (`action`: `open`, `focus`, `close`, `status`; headless by default, honors `gui_mode` in Research Profile, single-instance focus/load, headless display guard, dirty-edit close protection with opt-in `force`).
- `atmos convert <input> -o structure.json [--replicate NX NY NZ]`
- `atmos styles`
- `atmos gui [structure] [--style ...] [--view ...]` (auto-loads sibling `<stem>.style.json` & `<stem>.view.json` or `.atmos.json`)
- `atmos install-skill [--target all|antigravity|claude|codex] [--with-review] [--export-bundle OUT.zip]`
- `atmos update [--check] [--no-skills] [--pip] [--target all|antigravity|claude|codex] [--with-review] [--json]` — Upgrades `atmos-studio` (`pip`/`uv`) and automatically re-syncs already-installed agent skills.
- `atmos install-desktop --build-exe`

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
- **Lossless `.atmos.json` (`atmos.project.v1`)**: Records `source` (path, SHA-256, fingerprint), `edit_journal`, `disabled_layers`, `expansion` (`replicate`, `boundary`, `pbc_mode`, `bond_rules`), `pipeline`, `color_by`, `probes`, and `presentation` (`style`/`style_ref`, `view`, `display` including `cutaway` and `z_depth_fade`, `render`, `atom_overrides` including anchor-keyed `alphas`, `backdrop`, `save_bg`, `overlays`, and `editor`). Note: `style.v1.schema.json` and `view.v1.schema.json` remain closed Draft 2020-12 contracts.

---

## 3. Execution Modes (External CLI, MCP Server & `MCP Live` Companion)

### A. External Agents (Antigravity, Claude Code, Codex, Cursor)
Run `atmos inspect`, `atmos look`, `atmos patch`, `atmos validate --strict`, and `atmos render` directly in shell, or connect to `atmos mcp` (9-tool JSON-RPC 2.0 stdio server, including `atmos_gui` for opening, focusing, inspecting, or cleanly closing the desktop window). Write `.style.json` / `.view.json` / `.atmos.json` when fine-grained styling (`site_colors`, `polyhedra`, `vectors`, `isosurfaces`, `bicolor_split: "surface"`, `extra_lights`, `annotations`, `lattice_planes`) is needed.

### B. Desktop GUI Companion (`View | Edit | Render` + `MCP Live`)
- **Slim 3-Tab Inspector**: Top bar presents `View | Edit | Render` plus Split Compare, keeping 3D inspection, direct atom manipulation/export, and Blender Cycles rendering fast while delegating complex structure building, crystallography/volumetric/analysis pipelines, and batch workflows to `atmos` CLI / `atmos mcp`.
- **`MCP Live` Bridge (`sync_gui`, `wait_approval`)**: Passing `sync_gui: true` to `atmos_edit`, `atmos_patch`, or `atmos_look` pushes live updates to an open `atmos gui` window via `~/.atmos/live_sync.json`, while the GUI writes pause, stop, and steering notes to `~/.atmos/bridge/control.json` (`bridge.v2`). When `wait_approval: true` is passed to `atmos_edit`, the GUI opens an interactive Split Compare approval gate (Accept / Reject) before committing destructive edits.
- **Zero-to-Structure Building (`atmos_edit`)**: `atmos_edit` supports optional `path` creation with `build_slab`, `build_molecule`, `pack`, `relax`, plus all L1 edits (`delete_atoms`, `substitute_element`, `add_atom`, `translate_atoms`, `rotate_atoms`, `set_fixed_atoms`, `add_vacuum`, `make_supercell`, `cleave_surface`, `transform_cell`) and molecular builders (`place_fragment`, `graft_fragment`, `adsorb_fragment`, `set_distance`, `set_angle`, `set_dihedral`, `declash`, `cap_hydrogens`). `build_slab` takes `vacuum` as the whole gap and `fix_bottom_layers` in the same units as `layers`; `cleave_surface` adds `vacuum` on each side and reduces `hkl` to coprime indices. Edits that change atoms or cell remove the source energy and forces (`make_supercell` scales the energy instead); `notes` says so.
- **Backdrop & Save BG Rules**: The default viewport backdrop is `Dark` and the default export `Save BG` is `Transparent`. Do not emit `--background`, `backdrop`, or `save_bg` unless explicitly requested.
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
  - Use `atmos render struct.cif --slice z --slice-depth 0.5`. Sliced atoms get exact `alpha=0.0` and are omitted from both OpenGL and Blender Cycles with zero ghost reflections.
- **Surface Adsorption Distance & Orientation (Hybrid Slab + Adsorbate)**:
  - Use `geometry.adsorbate_indices`, `geometry.nearest_adsorbate_substrate_contacts`, and `geometry.adsorbate_internal_bonds` to build a hybrid scene: matte/metallic `vdw` slab (suppresses bulk `M-M` bond clutter while retaining adsorbate–surface bonds), `ball-and-stick` adsorbate, `auto` bonds, hidden unit-cell cage when framed tightly, and pinned distance + tilt annotations.
  - Concrete example (when `Pt92–C100` and `C100–O101` come from `geometry`):
    `atmos render slab.vasp --atom-style vdw --atom-style-override "100,101=ball-and-stick" --atom-material Pt=metallic C=glossy O=glossy --bonds auto --no-cell --view side-oblique --orbit 8 -6 --zoom 1.35 --measure "92,100=d(Pt-C)" --tilt "100,101:z=CO tilt"`
  - **Anti-patterns to avoid**: Do **not** draw unit-cell edges (`--no-cell`) across zoomed-in adsorption figures where cage bars bisect the molecule. Do **not** fade an entire multi-layer slab uniformly below `0.6` opacity (overlapping semitransparent spheres turn muddy); fade only deep subsurface layers if needed.
- **Oxide / Cathode Crystal (e.g. Li2MnO3)**: `atmos render struct.extxyz --atom-style ball-and-stick --polyhedra auto` + `"style": {"schema_version": "1.0", "polyhedra": {"centers": ["Mn"], "ligands": ["O"], "coat_weight": 0.35, "edge_radius": 0.025, "inset_scale": 0.997}}` (+ `site_colors` if `unique_site_labels` exist).
- **Single-Atom Catalyst (e.g. Co-N4 / Graphene)**: `atmos render sac.extxyz --light-element Co --light-power 1.4 --light-halo 1.45 --focus-element Co --dof-blur 0.6` + `"style": {"schema_version": "1.0", "bonds": {"bicolor_split": "surface", "single_color_pairs": ["C-C"]}}`.
- **Molecular Packing / Water (`H2O`)**: `atmos render water.xyz --atom-style vdw` for true space-filling van der Waals overlap (`O=1.52 Å, H=1.20 Å`), or `--atom-style ball-and-stick` for stick bonds.
- **Zoom & Bokeh on Target Element (e.g. Oxygen)**: `atmos render struct.extxyz --radius-scale 1.35 --zoom 1.6 --center-element O --focus-element O --dof-blur 0.7`.
