---
name: atmos
description: >-
  Use this skill for headless `atmos` CLI / MCP workflows (Antigravity, Claude Code,
  Codex, Cursor) and the embedded Studio Agent: 2x2 physics inspection (`atmos look`),
  semantic CN/defect queries, multi-panel figures (`atmos compose`), declarative
  `.style.json`/`.view.json` scenes, and Blender Cycles renders.
---

# ATMOS — Declarative Visual-Loop & AI-Led Studio Skill

Atomistic toolkit (`atmos-studio`) for CLI/MCP and PySide6 + OpenGL 3.3 (`IoU >= 0.97`). Full docs: `REFERENCE.md`.

## 1. Core Agent Workflow

1. **Visual + Physics (<200 ms, no Blender)**:
   `atmos look <in> --auto --check --json --save-style s.style.json --save-view v.view.json`
   - 768×768 2×2 + PBC (`CLASH`, `VACUUM_THIN`, `FLOATING_ATOM`, `ADSORBATE_BURIED`, `WRAP_SPLIT`, `FORCE_SPIKE`) + ~120-tok JSON. `--sync-gui`/`atmos watch` syncs GUI (`~/.atmos/bridge/`).
2. **Inspect + Query + Profile**: `atmos inspect <in> --check --json` (MCP adds `boundary`, `include_selection`, `include_semantics`, `include_profile`, `query` e.g. `"elem=Mn & cn<6"`). `atmos profile` caps `<=650` chars.
3. **1-Line Patch**: `atmos patch <style|view|.atmos.json> "bonds.radius=0.14; atom[Pt].color=#475569; @sel.glow=true"` (v1.0 + fuzzy hints).
4. **Multi-Panel Compose**: `atmos compose <src> -o fig.png --panels 4 --grid 2x2 [--top-side]` (filters clashes, locks camera, 300 DPI PNG/PDF).
5. **Validate & Render**: `atmos validate <files...> --strict` (`"schema_version": "1.0"` or `.atmos.json`) → `atmos render <in> [--style s.style.json] [--view v.view.json] -o out.png`.

### Zero-Dep MCP (`atmos mcp` / `atmos-mcp`, `atmos install-mcp --target print`)
8 tools (`~1,178` tok): `atmos_look`, `atmos_inspect`, `atmos_patch`, `atmos_compose`, `atmos_render` (warm Cycles), `atmos_validate`, `atmos_edit` (L1/builder/pack/relax), `atmos_analyze` (`cn|rdf|acna|msd|displacement|neb|geometry|work_function`). Install: `atmos-studio` (`[gui]`).

---

## 2. Core `atmos render` Flags (`REFERENCE.md`)

- **Display**: `--atom-style vdw|ball-and-stick|licorice`, `--atom-style-override IDX=STYLE`, `--atom-color/--atom-material SPEC`, `--radius-scale F`, `--bonds table|auto|none`, `--polyhedra style|auto|none`, `--palette jmol|okabe_ito|tol_muted`.
- **Camera & DOF**: `--view iso|side-oblique|a|b|c|view.json`, `--fit-view`, `--orbit YAW PITCH`, `--zoom F`, `--center-element/--focus-element EL`, `--dof-blur F`, `--slice none|x|y|z|camera --slice-depth D`, `--crop-z auto|BOT,TOP`, `--no-cell`.
- **Fields & Output**: `--vectors forces|magmoms --vector-colormap CMAP`, `--isosurface FILE --isovalue V --iso-dual`, `--measure i,j[=lbl]`, `--tilt i,j[:z][=lbl]`, `--caption i=text`, `--light-element EL --light-power P --light-halo H`, `--legend`, `--background transparent|white|dark|#HEX`, `--resolution W H`, `--samples N`.

---

## 3. In-App Studio Agent Mode (`CURRENT STUDIO STATE (JSON)` provided)

Output **ONLY one JSON object**: `{"reply":"...","cli":["atmos render ..."],"style":{},"view":{},"actions":[]}`
- Read 0-based IDs from `geometry`/`semantics`; never guess. Use `select_atoms` (`"mode":"query"`) for semantic picks.
- **Proposals & Auto-Director (OFF by default)**: `propose_choices` (`question`, `options:[{label,detail,recommended,prompt}]`) or `director_done` (`summary`). Per-tab `AgentSessionState` isolates turns.
- **Studio & `.atmos.json`**: `View | Layer 1..4 | +` (`12` `TOOL_CATALOG` cards: Build/Analyze/Studio ×4; `4+4` finishes, `11` valid keys). `.atmos.json` saves `layer_workspace`, `cutaway`, `z_depth_fade`, anchor `alphas`.
- **Actions**: `select_atoms`, `compose_panels`, `propose_choices`, `update_profile`, `director_done`, `edit_structure` (ghost preview; `REFERENCE.md`), `set_annotations` (`"kind": "distance"|"angle"|"tilt"|"dihedral"|"caption"`), `set_opacity`, `set_polyhedra`, `set_bonds_style`, `set_element_colors`, `set_light_source`, `set_dof`, `set_camera`, `align_view`, `set_material`, `set_lighting`, `set_render_settings`, `set_isosurface`, `set_lattice_planes`, `set_display`, `step_trajectory`, `load_sample` (`"co_pt111_chgdiff"|"co_pt111_mlip_forces"|...`), `undo`, `redo`, `copy_image`, `render_high_res`, `render_top_side`.
- **v1.0 Keys & Backdrop**: `overlays` (`"axes"`, `"scale_bar"`, `"legend"`, `"labels"`), `world`, `dof_enabled`, `annotations[].kind`. Honor `USER RESEARCH PROFILE`; else skip `--background`/`backdrop`/`save_bg`.

---

## 4. Domain Publication Recipes

- **Δρ Isosurface**: `atmos render 04_co_pt111_chgdiff.cube --isosurface 04_co_pt111_chgdiff.cube --isovalue 0.015 --iso-dual --iso-alpha 0.48 --focus-element C --dof-blur 0.45`
- **Hybrid Slab**: `atmos render --atom-style vdw --atom-style-override 100,101=ball-and-stick --atom-material Pt=metallic C=glossy O=glossy --bonds auto --no-cell --view side-oblique --zoom 1.35`
- **Forces/Polyhedra/Panels**: `atmos render s.extxyz --vectors forces --vector-colormap teal_burgundy` | `atmos render s.extxyz --polyhedra auto` | `atmos compose traj.extxyz -o fig.png --grid 2x2 --view side-oblique`
