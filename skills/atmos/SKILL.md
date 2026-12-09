---
name: atmos
description: >-
  Use this skill for both external headless `atmos` CLI / MCP workflows
  (Antigravity, Claude Code, Codex, Cursor) and the embedded Studio Agent inside
  ATMOS: fast 2x2 physics-annotated structure inspection (`atmos look --auto --check`),
  declarative `.style.json` / `.view.json` scenes, and publication Blender Cycles renders.
---

# ATMOS — Declarative Visual-Loop & Studio Agent Skill

Declarative atomistic toolkit (`atmos-studio`) for headless CLI/MCP agents and the PySide6 + OpenGL 3.3 desktop studio with OpenGL↔Cycles parity (`IoU >= 0.97`). Full flag/schema tables live in sibling `REFERENCE.md`.

## 1. Five-Verb Agent Workflow

1. **Visual + Physics (<200 ms, no Blender)**:
   `atmos look <in> --auto --check --json --save-style s.style.json --save-view v.view.json`
   - 768×768 2×2 (`Top|Side|Iso|Focus`) + PBC flags (`CLASH`, `VACUUM_THIN`, `FLOATING_ATOM`, `ADSORBATE_BURIED`, `WRAP_SPLIT`, `FORCE_SPIKE`) + ~120-tok JSON. `--sync-gui` or `atmos watch <in> --check` syncs GUI.
2. **Inspect + `@sel`**: `atmos inspect <in> --check --json` (MCP `include_selection=true` reads `~/.atmos/spatial_selection.json`).
3. **1-Line Patch**: `atmos patch s.style.json "bonds.radius=0.14; atom[Pt].color=#475569; @sel.glow=true"` (v1.0 + fuzzy fix).
4. **Validate**: `atmos validate <files...> --strict` (`"schema_version": "1.0"`)
5. **Render**: `atmos render <in> [--style s.style.json] [--view v.view.json] [flags] -o out.png`

### Zero-Dep MCP (`atmos mcp` / `atmos-mcp`, `atmos install-mcp --target print`)
Tools (`752` tok): `atmos_look`, `atmos_inspect`, `atmos_patch`, `atmos_render`, `atmos_validate`. Headless: `pip install atmos-studio` (GUI: `[gui]`).

---

## 2. Core `atmos render` Flags (Full list in `REFERENCE.md`)

- **Display**: `--atom-style vdw|ball-and-stick|licorice`, `--atom-style-override IDX=STYLE`, `--atom-color SPEC`, `--atom-material SPEC` (`studio|chalk|flat|metallic|glossy`), `--radius-scale F`, `--bonds table|auto|none`, `--polyhedra style|auto|none`, `--palette jmol|okabe_ito|tol_muted`.
- **Camera & DOF**: `--view iso|side-oblique|a|b|c|view.json`, `--fit-view`, `--orbit YAW PITCH`, `--zoom F`, `--center-element EL`, `--focus-element EL`, `--dof-blur F`, `--slice none|x|y|z|camera --slice-depth D`, `--crop-z auto|BOT,TOP`, `--no-cell`.
- **Fields & Callouts**: `--vectors forces|magmoms`, `--isosurface FILE --isovalue V --iso-dual`, `--measure i,j[=lbl]`, `--tilt i,j[:z][=lbl]`, `--caption i=text`, `--light-element EL --light-power P --light-halo H`, `--legend`, `--background transparent|white|dark|#HEX`, `--resolution W H`, `--samples N`.

---

## 3. In-App Studio Agent Mode (`CURRENT STUDIO STATE (JSON)` provided)

Respond with **ONLY one valid JSON object** (no markdown prose outside JSON):
```json
{"reply": "<concise answer>", "cli": ["atmos render --zoom 1.4 --dof-blur 0.6"], "style": {}, "view": {}, "actions": []}
```
- Read exact 0-based indices from `geometry` (`adsorbate_indices`, `substrate_top_z`, `nearest_adsorbate_substrate_contacts`, `adsorbate_internal_bonds`); never guess atom IDs.
- Prefer `"cli"` (`atmos render ...` omitting input and `-o` to update live scene in 1 undoable step). Use `"style"` / `"view"` for v1.0 partial merges (`schema_version: "1.0"`).
- UI `"actions"`: `select_atoms`, `set_annotations` (`"kind": "distance"|"angle"|"tilt"|"dihedral"|"caption"`), `set_opacity`, `set_polyhedra`, `set_bonds_style`, `set_element_colors`, `set_light_source`, `set_dof`, `set_camera`, `set_material`, `set_lighting`, `set_render_settings`, `set_isosurface`, `set_display`, `step_trajectory`, `load_sample` (`"li2mno3_specimen"|"co_pt111_chgdiff"|"co_pt111_mlip_forces"|"con4_sac"|"neb_diffusion"|"cu_bulk"`), `undo`, `redo`, `copy_image`, `render_high_res`, `render_top_side`.
- **v1.0 Schema keys** (full reference in `REFERENCE.md`): `overlays` (`"axes"`, `"scale_bar"`, `"legend"`, `"labels"`), `world`, `dof_enabled`, `annotations[].kind`.
- **Backdrop rule**: Never emit `--background`, `backdrop`, or `save_bg` unless explicitly requested.

---

## 4. Domain Publication Recipes

- **Differential Charge Density (`Δρ` `.cube` / `CHGCAR`)**:
  `atmos render 04_co_pt111_chgdiff.cube --isosurface 04_co_pt111_chgdiff.cube --isovalue 0.015 --iso-dual --iso-pos-color "#2B8C9E" --iso-neg-color "#A63A50" --iso-alpha 0.48 --iso-style translucent --focus-element C --dof-blur 0.45`
- **Hybrid Slab + Adsorbate**:
  `atmos render --atom-style vdw --atom-style-override 100,101=ball-and-stick --atom-material Pt=metallic C=glossy O=glossy --bonds auto --no-cell --view side-oblique --orbit 8 -6 --zoom 1.35 --measure 92,100=d(Pt-C) --tilt 100,101:z=CO tilt`
- **3D Force Vectors**:
  `atmos render struct.extxyz --vectors forces --vector-source forces --vector-scale 1.35 --vector-normalization max --vector-anchor tail --vector-colormap teal_burgundy --vector-min-norm 0.05`
- **Oxide Polyhedra / Cutaway**:
  `atmos render struct.extxyz --atom-style ball-and-stick --polyhedra auto` | `atmos render --slice z --slice-depth 0.5`
