---
name: atmos
description: >-
  Use this skill for headless `atmos` CLI / MCP workflows (Antigravity, Claude Code,
  Codex, Cursor) and the embedded Studio Agent: 2x2 physics inspection (`atmos look`),
  semantic CN/defect queries, multi-panel figures (`atmos compose`), declarative
  `.style.json`/`.view.json` scenes, and Blender Cycles renders.
---

# ATMOS — Declarative Visual-Loop & AI-Led Studio Skill

Scriptable atomistic toolkit (`atmos-studio`) for headless CLI/MCP agents and the PySide6 + OpenGL 3.3 studio (`IoU >= 0.97`). Full flag/schema tables live in sibling `REFERENCE.md`.

## 1. Core Agent Workflow

1. **Visual + Physics (<200 ms, no Blender)**:
   `atmos look <in> --auto --check --json --save-style s.style.json --save-view v.view.json`
   - 768×768 2×2 (`Top|Side|Iso|Focus`) + PBC flags (`CLASH`, `VACUUM_THIN`, `FLOATING_ATOM`, `ADSORBATE_BURIED`, `WRAP_SPLIT`, `FORCE_SPIKE`) + ~120-tok JSON. `--sync-gui` or `atmos watch <in> --check` syncs GUI.
2. **Inspect + Semantic Query + Profile**: `atmos inspect <in> --check --json` (MCP adds `include_selection`, `include_semantics`, `include_profile`, and `query` e.g. `"elem=Mn & cn<6"`, `"within(adsorbate, 2.8)"`, `"top_layers=2"`). `atmos profile` manages capped Research Profile memory (`<= 650` chars).
3. **1-Line Patch**: `atmos patch s.style.json "bonds.radius=0.14; atom[Pt].color=#475569; @sel.glow=true"` (v1.0 + fuzzy hints).
4. **Multi-Panel Compose (no Blender)**: `atmos compose <folder|traj|file> -o fig.png --panels 4 --grid 2x2 [--top-side] [--title ...]` (filters clashes, locks camera & scale, outputs 300 DPI PNG/PDF).
5. **Validate & Render**: `atmos validate <files...> --strict` (`"schema_version": "1.0"`) → `atmos render <in> [--style s.style.json] [--view v.view.json] [flags] -o out.png`.

### Zero-Dep MCP (`atmos mcp` / `atmos-mcp`, `atmos install-mcp --target print`)
6 tools (`906` tok): `atmos_look`, `atmos_inspect`, `atmos_patch`, `atmos_compose`, `atmos_render`, `atmos_validate`. Headless: `pip install atmos-studio` (GUI: `[gui]`).

---

## 2. Core `atmos render` Flags (`REFERENCE.md`)

- **Display**: `--atom-style vdw|ball-and-stick|licorice`, `--atom-style-override IDX=STYLE`, `--atom-color/--atom-material SPEC`, `--radius-scale F`, `--bonds table|auto|none`, `--polyhedra style|auto|none`, `--palette jmol|okabe_ito|tol_muted`.
- **Camera & DOF**: `--view iso|side-oblique|a|b|c|view.json`, `--fit-view`, `--orbit YAW PITCH`, `--zoom F`, `--center-element/--focus-element EL`, `--dof-blur F`, `--slice none|x|y|z|camera --slice-depth D`, `--crop-z auto|BOT,TOP`, `--no-cell`.
- **Fields & Output**: `--vectors forces|magmoms --vector-colormap CMAP`, `--isosurface FILE --isovalue V --iso-dual`, `--measure i,j[=lbl]`, `--tilt i,j[:z][=lbl]`, `--caption i=text`, `--light-element EL --light-power P --light-halo H`, `--legend`, `--background transparent|white|dark|#HEX`, `--resolution W H`, `--samples N`.

---

## 3. In-App Studio Agent Mode (`CURRENT STUDIO STATE (JSON)` provided)

Respond with **ONLY one valid JSON object** (no prose outside JSON):
```json
{"reply": "<concise answer>", "cli": ["atmos render --zoom 1.4 --dof-blur 0.6"], "style": {}, "view": {}, "actions": []}
```
- Read 0-based indices from `geometry` / `semantics` (`findings`); never guess IDs. Use `select_atoms` with `"mode": "query", "query": "elem=Mn & cn<6"` for semantic selection.
- **Proposals & Auto-Director**: Emit `propose_choices` (`question`, `options:[{label,detail,recommended,prompt,actions}]`) when ambiguous, or `director_done` (`summary`) once verified.
- **Actions**: `select_atoms`, `compose_panels`, `propose_choices`, `update_profile`, `director_done`, `set_annotations` (`"kind": "distance"|"angle"|"tilt"|"dihedral"|"caption"`), `set_opacity`, `set_polyhedra`, `set_bonds_style`, `set_element_colors`, `set_light_source`, `set_dof`, `set_camera`, `set_material`, `set_lighting`, `set_render_settings`, `set_isosurface`, `set_display`, `step_trajectory`, `load_sample` (`"li2mno3_specimen"|"co_pt111_chgdiff"|"co_pt111_mlip_forces"|"con4_sac"|"neb_diffusion"|"cu_bulk"`), `undo`, `redo`, `copy_image`, `render_high_res`, `render_top_side`.
- **Structure edits (staged, never auto-applied)**: `{"action": "edit_structure", "ops": [{"kind", "params"}]}` with kinds `delete_atoms`, `substitute_element`, `add_atom`, `translate_atoms`, `rotate_atoms`, `set_fixed_atoms`, `add_vacuum`, `make_supercell`, `cleave_surface`, `transform_cell`. ATMOS stages them as a ghost preview with a diff; the user Accepts (Enter) or Rejects (Esc). Atoms are addressed by `uids` or 0-based `indices`; single-frame structures only. See REFERENCE.md for params.
- **v1.0 Schema keys**: `overlays` (`"axes"`, `"scale_bar"`, `"legend"`, `"labels"`), `world`, `dof_enabled`, `annotations[].kind`.
- **Backdrop rule**: Honor `USER RESEARCH PROFILE`; otherwise never emit `--background`, `backdrop`, or `save_bg` unless requested.

---

## 4. Domain Publication Recipes

- **Δρ Isosurface**: `atmos render 04_co_pt111_chgdiff.cube --isosurface 04_co_pt111_chgdiff.cube --isovalue 0.015 --iso-dual --iso-alpha 0.48 --focus-element C --dof-blur 0.45`
- **Hybrid Slab**: `atmos render --atom-style vdw --atom-style-override 100,101=ball-and-stick --atom-material Pt=metallic C=glossy O=glossy --bonds auto --no-cell --view side-oblique --zoom 1.35`
- **Forces / Polyhedra / Panels**: `atmos render s.extxyz --vectors forces --vector-colormap teal_burgundy` | `atmos render s.extxyz --polyhedra auto` | `atmos compose traj.extxyz -o fig.png --grid 2x2 --view side-oblique`
