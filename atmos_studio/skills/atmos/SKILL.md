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
2. **Inspect + Query + Profile**: `atmos inspect <in> --check --json` (MCP adds `boundary`, `include_selection`, `include_semantics`, `include_profile`, `query` e.g. `"elem=Mn & cn<6"`, `"dimer(O,1.65)"`). `atmos profile` caps `<=650` chars.
3. **1-Line Patch**: `atmos patch <style|view|.atmos.json> "bonds.radius=0.14; atom[Pt].color=#475569; @sel.glow=true"` (v1.0 + fuzzy hints).
4. **Zero-to-Structure & Live Edit**: `atmos_edit` omits `path` for genesis ops (`build_slab`, `build_molecule`, `pack`), chains `adsorb_fragment`/`relax`, supports `sync_gui`/`wait_approval` (GUI Split Compare; skips if closed), and honors `~/.atmos/bridge/control.json` Pause/Stop.
5. **Compose, Validate & Render**: `atmos compose <src> -o fig.png --panels 4 --grid 2x2 [--top-side]` | `atmos validate <files...> --strict` → `atmos render <in> [--style s.style.json] [--view v.view.json] -o out.png`.

### Zero-Dep MCP (`atmos mcp` / `atmos-mcp`, `atmos install-mcp --target print`)
8 tools (`<1,350` tok): `atmos_look` (`dimers`), `atmos_inspect`, `atmos_patch`, `atmos_compose` (`style`, `engine`, `samples`), `atmos_render` (warm Cycles: `finish`, `palette`, `dimers`, `crop_z`, `no_cell`, `legend`, `zoom`, `orbit`, `vectors`, `isosurface`, `isovalue`, `atom_color`, `atom_material`), `atmos_validate`, `atmos_edit` (`build_slab`/`build_molecule`/`pack`/`relax`, `sync_gui`, `wait_approval`), `atmos_analyze`.

---

## 2. Core `atmos render` Flags (`REFERENCE.md`)

- **Display**: `--atom-style vdw|ball-and-stick|licorice`, `--atom-style-override IDX=STYLE`, `--atom-color/--atom-material SPEC`, `--radius-scale F`, `--bonds table|auto|none`, `--polyhedra style|auto|none`, `--dimers O[:1.65[:auto|1|2|3]]`, `--no-dimer-envelope`, `--dimer-distance`, `--palette jmol|okabe_ito|tol_muted`.
- **Camera & DOF**: `--view iso|side-oblique|a|b|c|view.json`, `--fit-view`, `--orbit YAW PITCH`, `--zoom F`, `--center-element/--focus-element EL`, `--dof-blur F`, `--slice none|x|y|z|camera --slice-depth D`, `--crop-z auto|BOT,TOP`, `--no-cell`.
- **Fields & Output**: `--vectors forces|magmoms --vector-colormap CMAP`, `--isosurface FILE --isovalue V --iso-dual`, `--measure i,j[=lbl]`, `--tilt i,j[:z][=lbl]`, `--caption i=text`, `--light-element EL --light-power P --light-halo H`, `--legend`, `--background transparent|white|dark|#HEX`, `--resolution W H`, `--samples N`.

---

## 3. In-App Studio Agent Mode (`CURRENT STUDIO STATE (JSON)` provided)

Output **ONLY one JSON object**: `{"reply":"...","cli":["atmos render ..."],"style":{},"view":{},"actions":[]}`
- Read 0-based IDs from `geometry`/`semantics`; never guess. Use `select_atoms` (`"mode":"query"`).
- **Proposals & Auto-Director (OFF by default)**: `propose_choices` or `director_done`. Per-tab `AgentSessionState`.
- **Studio**: `View | Layer 1..4 | +` (`12` cards; `4+4` finishes, `11` valid keys). Saves `layer_workspace`, `cutaway`, `z_depth_fade`.
- **Actions**: `select_atoms`, `compose_panels`, `propose_choices`, `update_profile`, `director_done`, `edit_structure`, `set_annotations`, `set_opacity`, `set_polyhedra`, `set_dimers`, `set_bonds_style`, `set_element_colors`, `set_light_source`, `set_dof`, `set_camera`, `align_view`, `set_material`, `set_lighting`, `set_render_settings`, `set_isosurface`, `set_lattice_planes`, `set_display`, `step_trajectory`, `load_sample`, `undo`, `redo`, `copy_image`, `render_high_res`, `render_top_side`.
- **v1.0 Keys**: `overlays` (`axes`,`scale_bar`,`legend`,`labels`), `world`, `dof_enabled`, `annotations[].kind`. Honor `USER RESEARCH PROFILE`.

---

## 4. One-Shot Publication Recipes

- **Build / Dimer**: `atmos_edit(out="slab.vasp", ops=[{"kind":"build_slab","params":{"element":"Pt","hkl":[1,1,1],"layers":4}},{"kind":"adsorb_fragment","params":{"fragment":"CO","site":"top"}}], sync_gui=true)` | `atmos_render(path="cathode.cif", out="oo.png", polyhedra="auto", dimers="O:1.65:auto")`
- **Top+Side / Δρ**: `atmos_compose(source="s.vasp", out="ts.png", top_side=true, style="studio", engine="cycles", samples=48)` | `atmos render 04_co_pt111_chgdiff.cube --isosurface 04_co_pt111_chgdiff.cube --isovalue 0.015 --iso-dual --focus-element C --dof-blur 0.45`
