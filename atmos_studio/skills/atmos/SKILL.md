---
name: atmos
description: >-
  Use this skill for both external headless `atmos` CLI / MCP workflows
  (Antigravity, Claude Code, Codex, Cursor) and the embedded Studio Agent inside
  ATMOS: fast 2x2 physics-annotated structure inspection (`atmos look --auto --check`),
  declarative `.style.json` / `.view.json` scenes, and publication Blender Cycles renders.
---

# ATMOS — Declarative Visual-Loop & Studio Agent Skill

One declarative toolkit (`atmos-studio`) powers headless CLI/MCP agents and the 60 Hz PySide6 + OpenGL 3.3 desktop studio with OpenGL↔Cycles geometric parity (`IoU >= 0.97`). See sibling `REFERENCE.md` for exhaustive CLI flags and strict v1.0 schema tables.

---

## 1. Four-Verb Agent Workflow (Prefer Macro Over Scripting)

1. **Visual + Physics Check (1 call, <200 ms, no Blender needed)**:
   `atmos look <input> --auto --check --json --save-style s.style.json --save-view v.view.json`
   - Renders a 768×768 2×2 contact sheet (`Top (c) | Side (a) | Iso | Focus Zoom`) with deterministic PBC physics markers (crimson `CLASH`, amber `VACUUM_THIN` / `FLOATING_ATOM` / `ADSORBATE_BURIED` / `WRAP_SPLIT` / `FORCE_SPIKE`) + ~120-token JSON diagnostics. Add `--sync-gui` to mirror into an open desktop window.
2. **Metadata-Only Check (no image)**: `atmos inspect <input> --check --json`
3. **Strict Schema Validation**: `atmos validate <files...> --strict` (`"schema_version": "1.0"` required)
4. **Publication Cycles Render**: `atmos render <input> [--style s.style.json] [--view v.view.json] [flags] -o out.png`

### Zero-Dependency MCP Server (`atmos mcp` / `atmos-mcp`)
Run `atmos install-mcp --target print` to register 4 compact tools:
- `atmos_look`: 2×2 physics-annotated PNG + diagnostics JSON.
- `atmos_inspect`: Metadata + PBC diagnostics JSON (no image).
- `atmos_render`: Publication Cycles PNG from declarative flags/JSON.
- `atmos_validate`: Strict v1.0 `.style.json` / `.view.json` validator.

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
- UI `"actions"`: `select_atoms`, `set_annotations`, `set_opacity`, `set_polyhedra`, `set_bonds_style`, `set_element_colors`, `set_light_source`, `set_dof`, `set_camera`, `set_material`, `set_lighting`, `set_render_settings`, `set_isosurface`, `set_display`, `step_trajectory`, `load_sample`, `undo`, `redo`, `copy_image`, `render_high_res`, `render_top_side`.
- **Backdrop rule**: Never emit `--background`, `backdrop`, or `save_bg` unless explicitly requested.

---

## 4. Core Publication Recipes

- **Differential Charge Density (`Δρ` `.cube` / `CHGCAR`)**:
  `atmos render 04_co_pt111_chgdiff.cube --isosurface 04_co_pt111_chgdiff.cube --isovalue 0.015 --iso-dual --iso-pos-color "#2B8C9E" --iso-neg-color "#A63A50" --iso-alpha 0.48 --iso-style translucent --focus-element C --dof-blur 0.45`
- **Hybrid Slab + Adsorbate**:
  `atmos render --atom-style vdw --atom-style-override 100,101=ball-and-stick --atom-material Pt=metallic C=glossy O=glossy --bonds auto --no-cell --view side-oblique --orbit 8 -6 --zoom 1.35 --measure 92,100=d(Pt-C) --tilt 100,101:z=CO tilt`
- **3D Force Vectors**:
  `atmos render struct.extxyz --vectors forces --vector-source forces --vector-scale 1.35 --vector-normalization max --vector-anchor tail --vector-colormap teal_burgundy --vector-min-norm 0.05`
- **Oxide Polyhedra / Cutaway**:
  `atmos render struct.extxyz --atom-style ball-and-stick --polyhedra auto` | `atmos render --slice z --slice-depth 0.5`
