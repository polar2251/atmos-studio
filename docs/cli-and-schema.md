# ATMOS CLI & Declarative Schema v1.0 Reference

All headless workflows, automated agent actions, and saved studio presets share the `atmos` CLI and the strict **v1.0 JSON Schema** contract.

---

## 1. CLI Subcommands

### `atmos render <input> [options]`
Converts an atomic structure or volumetric file via ASE/NumPy and renders a publication-grade image or `.blend` file using Blender Cycles (`--out` or `--save-blend` required).

| Category | Flags & Values |
|---|---|
| **Style & View** | `--style <default\|studio\|matte\|ball_and_stick\|path.json>`, `--view <iso\|side-oblique\|a\|b\|c\|a*\|b*\|c*\|view.json>`, `--fit-view` |
| **Output** | `-o, --out FILE.png`, `--save-blend FILE.blend`, `--resolution W H \| nature_1col \| nature_2col \| acs_1col \| acs_2col`, `--dpi N`, `--samples N`, `--background <transparent\|white\|dark\|#RRGGBB>`, `--blender PATH` |
| **Atoms & Materials** | `--atom-style <vdw\|ball-and-stick\|licorice>`, `--texture <studio\|clay\|metallic\|glossy\|atmos_frosted\|atmos_haze\|atmos_ink\|atmos_signature\|atmos_brushed\|chalk\|flat>`, `--radius-scale F`, `--palette <jmol\|okabe_ito\|tol_muted>`, `--atom-color SPEC...`, `--atom-material SPEC...`, `--atom-style-override SPEC...` |
| **Bonds & Polyhedra** | `--bonds <table\|auto\|none>`, `--bond-color <style\|single\|bicolor>`, `--polyhedra <style\|auto\|none>`, `--dimers SPEC` (e.g. `O`, `O:1.65`, `O:1.65:2`, `auto`, `none`), `--dimer-order <auto\|1\|2\|3>`, `--no-dimer-envelope`, `--dimer-distance`, `--no-cell` |
| **3D Vectors** | `--vectors <none\|forces\|momenta\|magmoms\|displacement\|custom>`, `--vector-source KEY`, `--vector-scale F`, `--vector-color #RRGGBB`, `--vector-colormap <none\|viridis\|coolwarm\|plasma\|cividis\|teal_burgundy>`, `--vector-anchor <tail\|center>`, `--vector-normalization <none\|raw\|unit\|log\|sqrt\|median\|max\|percentile>`, `--vector-min-norm F`, `--vector-max-len F`, `--vector-shaft-radius R`, `--vector-head-radius R`, `--vector-head-fraction F`, `--vector-vmin F`, `--vector-vmax F` |
| **Volumetric Isosurfaces** | `--isosurface FILE`, `--isovalue VAL`, `--iso-dual` / `--no-iso-dual`, `--iso-alpha A`, `--iso-pos-color #RRGGBB`, `--iso-neg-color #RRGGBB`, `--iso-style <translucent\|glass\|matte\|glossy\|flat\|studio>`, `--iso-source CH`, `--iso-format <auto\|cube\|chgcar\|vasp\|locpot\|elfcar\|aeccar>`, `--iso-stride N`, `--iso-normalize-volume` / `--no-iso-normalize-volume` |
| **Camera, DOF & Lights** | `--zoom F`, `--orbit YAW PITCH`, `--center-element EL...`, `--focus-element EL...`, `--dof-blur F`, `--dof-fstop F`, `--light-element EL...`, `--light-color COL`, `--light-power F`, `--light-halo F` |
| **Annotations & Slicing** | `--measure SPEC...`, `--tilt SPEC...`, `--caption SPEC...`, `--legend`, `--depth-fog`, `--slice <none\|x\|y\|z\|camera>`, `--slice-depth F`, `--z-depth-fade`, `--z-colormap <none\|viridis\|coolwarm\|plasma>` |
| **Molecular display** | `--hide-h`, `--h-scale F`, `--color-by element\|lammps_type\|mol_id`, `--united-atom`, `--slice-z auto\|none\|ZMIN:ZMAX` (opacity, radius and color only; `--hide-h` keeps -OH and water). `mol_id` uses the molecule IDs of LAMMPS data files and otherwise follows bonds, dump files included; only a metal-containing substrate keeps its element colors |
| **Structure / ASE** | `--replicate NX NY NZ`, `--boundary XMIN XMAX YMIN YMAX ZMIN ZMAX`, `--plane h,k,l[:off[:#HEX[:alpha]]]`, `--crop-z auto\|none\|BOT,TOP\|ZMIN:ZMAX`, `--no-wrap`, `--unwrap` (alias `--unwrap-molecules`), `--index IDX`, `--format FMT`, `--type-map MAP`, `--lammps-style ST` |

### `atmos validate <files...> [--kind auto|style|view|project] [--strict]`
Validates `.style.json`, `.view.json`, and `.atmos.json` project files (or glob patterns) against `style.v1.schema.json`, `view.v1.schema.json`, and `atmos.project.v1`.

- Requires `"schema_version": "1.0"`, rejects unknown/typo keys (`additionalProperties: false`), enforces exact types, enum values, hex color syntax (`^#[0-9A-Fa-f]{6}$`), and physical bounds (`radii > 0`, `alpha in [0, 1]`, `ior >= 1.0`, non-zero `isovalue`). For `.atmos.json`, `--strict` also fails on source or style SHA-256 changes.

```bash
atmos validate --strict examples/dilab_specimens/*/*.json
```

### `atmos look <input> [options]`
Headlessly renders a physics-annotated `768×768` 2×2 contact sheet (`Top`, `Side`, `Isometric`, `Auto-Focus`) and emits a compact ~120-token PBC physics diagnostics JSON (`CLASH`, `VACUUM_THIN`, `WRAP_SPLIT`, `FLOATING_ATOM`, `ADSORBATE_BURIED`, `FORCE_SPIKE`, `HH_CONTACT`, `SLAB_WRAPS_PBC`, `CELL_DEGENERATE`, `CELL_DISTORTED`, `NON_FINITE_COORD`).

| Flag | Description |
|---|---|
| `--auto` | Auto-classify domain (`slab_adsorbate`, `slab`, `oxide_crystal`, `bulk_crystal`, `molecule`, `volumetric`) and choose camera/style presets |
| `--check` | Run deterministic 27-image PBC physics diagnostics and draw clash/vacuum/focus overlays |
| `--layout <2x2\|single>` | 2×2 multi-view contact sheet (default) or single-panel render (`--view iso\|side-oblique\|a\|b\|c`) |
| `--size N` | Output image side length in pixels (`256`–`2048`, default `768`) |
| `--crop-z auto\|none\|BOT,TOP\|ZMIN:ZMAX` | Camera crop for the Side, Iso and single views (default `auto`: crops when c-axis vacuum exceeds 40% of the cell). `BOT,TOP` are margins around the atoms, `ZMIN:ZMAX` is an absolute window (Å); write `--crop-z=-1,2` for negative values |
| `--hide-h`, `--h-scale F`, `--color-by element\|lammps_type\|mol_id`, `--united-atom`, `--slice-z auto\|none\|ZMIN:ZMAX` | Display options for large molecular systems. `--slice-z auto` (default) hides a sandwich's upper slab in the Top panel (or `--layout single --view c`) only; a window applies to every panel |
| `--side-axis <auto\|a\|b>` | Viewing axis of the Side panel (default `auto`: the wider cross-section for slabs) |
| `--focus IDX...` | Explicit 0-based atom indices for the Auto-Focus zoom panel |
| `-o, --out FILE.png` | Output PNG path (defaults to `<stem>_look.png`) |
| `--save-style FILE` / `--save-view FILE` | Export schema-validated `.style.json` / `.view.json` sidecars |
| `--sync-gui` | Atomically write `~/.atmos/live_sync.json` so an open `atmos gui` window follows the scene |
| `--json` | Print compact structured diagnostics JSON to stdout |

### `atmos patch <target.json> <expr...> [options]`
Applies one or more declarative 1-line style, view, atom/element/`@sel`, or lossless `.atmos.json` project patches (e.g. `bonds.radius=0.14; atom[Pt].color=#475569; @sel.glow=true`) with strict v1.0 schema validation and single-line `difflib` fuzzy correction hints on unknown keys or enum values.
- Flags: `-o/--out PATH`, `--kind auto|style|view|project`, `--selection IDX,IDX`, `--input STRUCT`, `--strict`, `--sync-gui`, `--json`.

### `atmos compose <source...> [options]`
Scans a folder of structures, multi-frame trajectory, single structure, or several files (one panel each), filters clashing/broken frames via PBC diagnostics, selects key frames, locks one shared camera quaternion and orthographic scale across all panels, and stitches a publication-ready `(a)–(d)` 300 DPI PNG or PDF figure headlessly via CPU Pillow (`--engine fast`) or the shared warm Cycles service (`--engine cycles`).
- With an `.mp4` output it encodes the whole trajectory (or a folder of structures in name order) as H.264 video with one locked camera: `atmos compose md.extxyz -o md.mp4 --stride 5 --fps 24`. A LAMMPS dump without an `element` column needs `--type-map 1=Li,2=O`. Limits: 2400 frames (`fast`), 600 (`cycles`).
- Flags: `-o/--out FILE.(png|pdf|mp4)`, `--fps N`, `--stride N`, `--panels N`, `--grid auto|2x2|1x4|1x2`, `--style NAME|FILE.json`, `--engine fast|cycles`, `--samples N`, `--view PRESET`, `--dark`, `--no-filter`, `--top-side`, `--title TEXT`, `--type-map MAP`, `--lammps-style ST`, `--no-wrap`, `--unwrap` (alias `--unwrap-molecules`), `--crop-z auto|none|BOT,TOP|ZMIN:ZMAX`, `--align-z none|min|center|substrate` (camera only; default `none` keeps panels centered), `--align-bottom` (same as `--align-z min`), `--hide-h`, `--h-scale F`, `--color-by element|lammps_type|mol_id`, `--united-atom`, `--slice-z auto|none|ZMIN:ZMAX` (a hidden top slab is noted in the caption), `--legend` / `--no-legend` (one shared card, on by default when LAMMPS types set the colors), `--json`.

### `atmos build <slab|hydroxylate|pack|sandwich|polymer> [options]`
Headless interface, polymer, and sandwich structure builders (zero GUI, zero classical force-field topology required):
- `atmos build slab (--element SYM | --bulk FILE) [--hkl 1,1,1] [--layers N] [--nx N] [--ny N] [--min-size A] [--vacuum A] [--orthogonal] [--fix-bottom N] -o OUT [--json]`
- `atmos build hydroxylate INPUT -o OUT [--faces top|bottom|both] [--coverage 1.0] [--oh-bond 0.975] [--tilt 15] [--strip-outer-metal] [--json]`
- `atmos build pack [SLAB] --comp KEY:N [--box Lx,Ly,Lz] [--density RHO] [--x-range LO:HI] [--y-range LO:HI] [--z-range LO:HI] [--tol 2.0] -o OUT [--json]`
- `atmos build sandwich --bottom SLAB --film FILM [--top SLAB] [--no-mirror-top] [--clearance 3.0] [--vacuum 20.0] [--fix-outer-layers N] -o OUT [--json]`
- `atmos build polymer --chain DSL[:COUNT] [--box Lx,Ly,Lz | --density RHO] [--x-range LO:HI] [--y-range LO:HI] [--z-range LO:HI] [--tacticity atactic|isotactic|syndiotactic] [--end-cap auto|H|F] [--list-monomers] -o OUT [--json]`

### `atmos profile [options]`
Inspects or updates the persistent Research Profile (`~/.atmos/research_profile.json` or project-local `.atmos-profile.json`) and local learned visual preferences (strictly length-capped to `<= 650` prompt characters).
- Flags: `--topic TEXT`, `--journal TEXT`, `--backdrop auto|White|Dark|Transparent`, `--palette auto|jmol|okabe_ito|tol_muted`, `--notes TEXT`, `--lang auto|ko|en`, `--gui-mode auto|headless|on_request|on_edit`, `--instructions TEXT`, `--reset-learned`, `--project-dir DIR`, `--local`, `--json`.

### `atmos watch <input> [options]`
Polls a structure (and optional `--style` / `--view` files) using stdlib only and atomically streams live updates via `~/.atmos/live_sync.json` (and `~/.atmos/bridge/<doc_id>.json` (`atmos.bridge.v2`) watched via `QFileSystemWatcher` across atomic replacements) to an open ATMOS Studio GUI (silent background sync, toggleable via `...` → `Live Sync`).
- Flags: `--style PATH`, `--view PATH`, `--check` (run PBC diagnostics on each change), `--interval SEC`, `--sync-file PATH`, `--once`, `--json`.

### `atmos mcp` / `atmos-mcp` & `atmos install-mcp [--target print|antigravity|claude|codex|cursor] [--command BIN]`
- `atmos mcp` (also installed as `atmos-mcp`): Starts the zero-dependency JSON-RPC 2.0 Model Context Protocol (`MCP`) stdio server exposing **9 self-documenting declarative tools** (`15,366` schema bytes, `~3,842` tokens, headless by default):
  - `atmos_look`, `atmos_inspect` (with `boundary`, `query`, `include_semantics`, `include_profile`, `include_selection`), `atmos_patch` (`.style.json`, `.view.json`, `.atmos.json`, `strict`), `atmos_compose` (`style`, `engine`, `samples`), `atmos_render` (reuses the shared warm Blender Cycles service across repeated calls), `atmos_validate` (`strict`), `atmos_edit` (optional `path` zero-to-structure `build_slab`, `build_molecule`, `build_polymer`, `pack`, `hydroxylate_slab`, `assemble_sandwich`, `relax`, L1 `edit_journal` ops, `sync_gui`, and `wait_approval` Split Compare gating), `atmos_analyze` (`cn`, `rdf`, `acna`, `msd`, `displacement`, `neb`, `geometry`, `work_function`), and `atmos_gui` (`open`, `focus`, `close`, `status`; headless by default, surfaces Research Profile `gui_mode`, single-instance reuse, headless display check, and dirty-edit close protection).
- `atmos install-mcp [--target print|antigravity|claude|codex|cursor] [--command atmos-mcp]`: Prints the JSON config snippet (default `print`) or registers the MCP server for the selected coding agent.

### `atmos inspect <input> [--check] [--json] [--replicate NX NY NZ] [--type-map MAP]`
Prints chemical formula, atom counts, `site_label` tags, unit cell lengths/angles, Z bounds, available `vectors` keys, volumetric grid metadata (`grid_shape`, `value_range`, `voxel_size`, `channels`), detected companion `.style.json` / `.view.json` paths, and (with `--check`) deterministic PBC physics diagnostics.

### `atmos convert <input> -o <output.json> [--replicate NX NY NZ] [--boundary XMIN XMAX YMIN YMAX ZMIN ZMAX] [--no-wrap] [--unwrap] [--index IDX]`
Converts any ASE-supported structure (and embedded `forces`, `momenta`, `magmoms`, `displacement`, or volumetric grids) into ATMOS neutral JSON.

### `atmos styles`
Lists built-in style presets (`default`, `studio`, `matte`, `ball_and_stick`).

### `atmos install-desktop` / `atmos install-skill` / `atmos install-mcp` / `atmos update`
- `atmos install-desktop [--build-exe] [--no-desktop] [--no-start-menu]` — Builds the standalone `dist/AtmosStudio/AtmosStudio.exe` PyInstaller bundle (Windows) and/or creates Desktop and Start Menu shortcuts.
- `atmos install-skill [--target all|antigravity|claude|codex] [--dest DIR] [--with-review] [--export-bundle OUT.zip [--default-dropbox DIR|ssh://...] [--default-ssh-remote /abs/path [--default-ssh-host-hint HOST]]]` — Installs `skills/atmos/SKILL.md` (and `REFERENCE.md`) into detected AI agent runtimes (or `--dest`); pass `--with-review` to also install `atmos-review`, or `--export-bundle` (optionally with `--default-dropbox` and SSH auto-discovery hints) to package a standalone colleague installer zip.
- `atmos install-mcp [--target print|antigravity|claude|codex|cursor] [--command atmos-mcp]` — Prints or registers the zero-dependency `atmos mcp` stdio server with supported MCP clients.
- `atmos update [--check] [--no-skills] [--pip] [--target all|antigravity|claude|codex] [--with-review] [--json]` — Checks GitHub Releases / PyPI (24h cached in `~/.atmos/update_check.json`), upgrades `atmos-studio` via `pip` or `uv` (protecting editable git checkouts unless `--pip` is set, and directing standalone `.exe`/`.app` builds to the release page), and re-syncs all already-installed agent skills.

---

## 2. Declarative Schema v1.0 (`atmos_studio/schemas/`)

### `style.v1.schema.json`
Top-level keys (strictly closed; unknown keys raise `SchemaValidationError`):

- `schema_version` (**required**, const `"1.0"`), `name`, `description`
- `elements`: `colors`, `site_colors`, `color_fallback`, `color_palette` (`""`, `"jmol"`, `"okabe_ito"`, `"tol_muted"`), `radii`, `site_radii`, `vdw_radii`, `site_vdw_radii`, `radius_mode` (`""`, `"covalent"`, `"vdw"`), `radius_scale`, `radius_fallback`
- `material`: optional named `finish` (alias `preset`) plus global Principled BSDF parameters (`roughness`, `specular`, `metallic`, `subsurface_weight`, `subsurface_scale`, `coat_weight`, `coat_roughness`, `ao_factor`, `ao_distance`), `metal` / `nonmetal` profiles, `by_element`, `by_site`. `by_element` / `by_site` entries accept a finish name or a profile dict; every profile dict (including `metal` / `nonmetal`) accepts an optional `finish`.
  - Finish names (`finish_preset`): Core `studio` (default), `clay`, `metallic`, `glossy`; ATMOS `atmos_frosted`, `atmos_haze`, `atmos_ink`, `atmos_signature`; also `atmos_brushed`, `chalk`, `flat`.
  - `clay`, `atmos_frosted`, `atmos_haze`, `atmos_ink` and `atmos_brushed` select a procedural Cycles shader (speckled clay with bump grain, frosted glass transmission, Fresnel haze rim, ink silhouette, anisotropic brushed metal) that is mirrored in the OpenGL viewport. `atmos_signature` resolves per element class: `atmos_brushed` on metals, `atmos_haze` elsewhere.
  - The scalars are always written next to the name, so readers that ignore `finish` still get a close Principled approximation. Explicit scalars after the name override the finish's values.

  ```json
  "material": {"finish": "atmos_signature",
               "by_element": {"O": "atmos_ink"},
               "by_site": {"C_ads": {"finish": "atmos_frosted", "roughness": 0.3}}}
  ```
- `atom_mesh`: `segments`, `ring_count`, `smooth`
- `bonds`: `enabled`, `mode` (`table|auto|none`), `color_mode` (`single|bicolor`), `bicolor_split` (`center|surface`), `color`, `radius`, `roughness`, `specular`, `segments`, `smooth`, `skip_pbc`, `covalent_tolerance`, `cutoffs`, `pair_radii`, `single_color_pairs`
- `cell`: `enabled`, `color`, `radius`, `roughness`, `specular`, `segments`, `smooth`
- `polyhedra`: `enabled`, `centers`, `ligands`, `cutoff`, `min_vertices`, `max_vertices`, `color`, `colors`, `alpha`, `roughness`, `specular`, `metallic`, `coat_weight`, `coat_roughness`, `ior`, `bevel_width`, `bevel_segments`, `inset_scale`, `edge_radius`, `edge_color`, `edge_metallic`, `edge_roughness`, `show_center_bonds`, `center_bond_radius`
- `dimers`: `enabled`, `element`, `min_dist`, `cutoff`, `bond_order` (`1|2|3|"auto"`), `bond_radius`, `bond_color`, `atom_color`, `envelope`, `envelope_radius`, `envelope_color`, `envelope_alpha`, `show_distance` (for O–O peroxo/superoxo dimers and homonuclear pairs)
- `light_sources`: list of `{element, site_label, index, color, intensity, halo}`
- `camera`: `type` (`ORTHO|PERSP`), `distance`, `clip_start`, `clip_end`, `margin`, `default_preset`, `default_resolution`, `lens`, `sensor_fit`, `sensor_width`, `sensor_height`, `dof` (`enabled`, `focus_offset`, `focus_point`, `aperture`, `fstop`, `blades`)
- `lighting`: `sun`, `fill`, `rim`, `extra_lights`
- `world`: `color`, `strength`
- `render`: `engine`, `device_priority`, `metalrt`, `kernel_optimization_level`, `samples`, `use_denoising`, `denoising_prefilter`, `denoising_use_gpu`, `use_adaptive_sampling`, `adaptive_threshold`, `light_sampling_threshold`, `use_persistent_data`, `max_bounces`, `diffuse_bounces`, `glossy_bounces`, `transmission_bounces`, `transparent_max_bounces`, `film_transparent`, `file_format`, `color_mode`, `color_depth`, `view_transform`, `look`, `exposure`, `background`, `depth_fog`
- `overlays`: `legend`, `depth_fog`, `axes`, `scale_bar`, `labels`
- `annotations`: list of `{kind, indices, axis, label, text, pos, color, offset_frac}`
- `vectors`: `enabled`, `mode`, `source`, `scale`, `min_norm`, `max_len`, `normalization`, `anchor`, `color`, `colormap`, `vmin`, `vmax`, `shaft_radius`, `head_radius`, `head_fraction`
- `isosurfaces`: single `isosurface_spec` object or array (`enabled`, `file`, `source`, `format`, `isovalue`, `dual`, `signed_lobes`, `pos_color`, `neg_color`, `alpha`, `style`, `finish`, `roughness`, `metallic`, `specular`, `ior`, `transmission_weight`, `transparent_shadow`, `normalize_volume`, `two_sided`, `step`/`stride`/`downsample`)

### `view.v1.schema.json`
Top-level keys (strictly closed):
- `schema_version` (**required**, const `"1.0"`)
- `camera_type` (`ORTHO|PERSP`), `location` (`[x, y, z]`), `rotation_quaternion` (`[w, x, y, z]`), `preset`
- `ortho_scale`, `lens`, `sensor_fit` (`AUTO|HORIZONTAL|VERTICAL`), `sensor_width`, `sensor_height`, `clip_start`, `clip_end`, `resolution` (`[W, H]`), `fit_to_scene`
- `dof_enabled`, `dof_focus_distance`, `dof_focus_offset`, `dof_aperture`, `dof_fstop`, `dof_blades`

### Lossless `.atmos.json` (`atmos.project.v1`)
Project manifests store per-project GUI/workflow state without widening `style.v1.schema.json` or `view.v1.schema.json`:
- `schema_version` (`"atmos.project.v1"`), `source` (`path`, `sha256`, `fingerprint`, `frame_index`, `type_map`), `edit_journal`, `disabled_layers`, `expansion` (`replicate`, `boundary`, `pbc_mode`, `bond_rules` defaulting to `unified`), `pipeline`, `color_by`, `probes`, and `presentation` (`style`/`style_ref`, `view`, `display` including `cutaway` and `z_depth_fade`, `render`, `atom_overrides` including anchor-keyed `alphas`, `backdrop`, `save_bg`, `overlays`, and legacy `editor.layer_workspace` round-trip fields).

### Programmatic Validation in Python

```python
from atmos_studio.core.schema import SchemaValidationError, validate_style_dict

validated = validate_style_dict(user_dict)  # requires "schema_version": "1.0"; raises SchemaValidationError on invalid keys/types/values
```
