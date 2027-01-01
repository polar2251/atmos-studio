# ATMOS Studio Glossary (`v0.1.0`)

Single canonical terminology reference for code, docs, plots, and manuscript prose.

## Canonical Terms

| Term | Definition |
|---|---|
| **ATMOS Studio** (`atmos-studio`) | Atomic Modeling Studio (`v0.1.0`), combining a slim 3-tab PySide6/OpenGL 3.3 companion viewport, Blender Cycles daemon, headless CLI, and 9-tool MCP server. |
| **Slim 3-tab companion** (`View \| Edit \| Render`) | Streamlined desktop inspector backed by `SceneState`, declarative `WIDGET_BINDINGS` (`qt_gui/scene_state.py`), and **5 composed controllers** (`qt_gui/controllers.py`) over `AtomicStudioQtWindow(QMainWindow)`. |
| **L1 + L2 non-destructive stack** | Unified pipeline combining L1 structural edits (`edit_journal.py`, UID lineage, Undo/Redo, per-axis Selective Dynamics `T/F` + Z-band freeze) and L2 view/analysis modifiers (`pipeline.py`), persisted losslessly in `.atmos.json`. |
| **`MCP Live` & `Split Compare` gate** | Real-time external-agent control loop (`qt_gui/mcp_live.py`, `qt_gui/agent_edit_gate.py`, `qt_gui/compare_controller.py`) with 1-line `Pause`/`Stop`/`Note` (`~/.atmos/bridge/control.json`), `@sel` feedback (`~/.atmos/bridge/<doc_id>.json` (`atmos.bridge.v2`)), and side-by-side `Approve`/`Reject` review for `atmos_edit(..., wait_approval=True)`. |
| **Material finishes (11 total)** | `4+4` Finish Gallery disclosure: `4` primary spheres (`Studio`, `Clay`, `Metallic`, `ATMOS Ink`) + expandable `"ATMOS & Specialty (4)"` row (`ATMOS Signature`, `ATMOS Haze`, `ATMOS Frosted`, `Glossy`) and `3` non-gallery presets (`ATMOS Brushed`, `Chalk`, `Flat`). All `11` keys remain valid in strict `Schema v1.0`. |
| **Unified `bridge.v2`** | Single bridge directory `~/.atmos/bridge/` carrying per-document `<doc_id>.json` (`schema_version: "atmos.bridge.v2"`, `@sel` selection state watched via `QFileSystemWatcher`), `control.json` (`Pause` / `Stop` / `Note`), `approval.json`, and `gui_cmd.json` / `gui_cmd_ack.json` (`atmos_gui`). |
| **Unified `BondRules` preset (`unified`)** | Default topology preset (`core/topology.py`) with `is_customized => is_unified` invariant, preserving `chemical_v2` and opt-in `legacy_v1`. |
| **Schema v1.0** | Closed Draft 2020-12 contracts (`style.v1.schema.json`, `view.v1.schema.json`) validated strictly by `atmos validate --strict` (no v0.1 upgrader). Project-only GUI state lives in `.atmos.json` (`atmos.project.v1`), patched via `atmos patch <file>.atmos.json`. |
| **Headless visual loop** | `atmos look --auto --check` (2×2 CPU contact sheet + heuristic PBC preflight checks) paired with `atmos mcp` (`9` self-documenting tools including `atmos_render`, `atmos_edit`, `atmos_analyze`, and opt-in `atmos_gui`, `13,010` schema bytes, `~3,253` tokens) and `skills/atmos/SKILL.md` (`4,573` bytes `<= 5,120`). |
| **Local archive** (`_archive/`) | Move-only archival directory ignored by git, accompanied by `MANIFEST.md` and broken-reference checks. |

## Deprecated / Replaced Terms (금지어 / 대체 대상)

| Avoid in user-facing UI/CLI/docs | Use instead |
|---|---|
| `"VESTA-style"` / `"OVITO-style"` / `"Avogadro-style"` (in user-facing CLI/UI/tooltips) | Describe the capability directly (e.g., `"fractional periodic boundary"`, `"Deep Analysis"`, `"Molecular Builder"`). Comparative citations remain acceptable in `paper/manuscript.md`. |
| `"4 tabs"` / `"Layer 1..4"` / `"Layer 1..6"` / `"27-tool catalog"` / `"12-card TOOL_CATALOG"` / `"StudioAgentWindow"` | Slim 3-tab companion (`View \| Edit \| Render`), `MCP Live` bar, and `Split Compare` gate |
| `"5 finishes"` (`Studio`, `Chalk`, `Flat`, `Metallic`, `Glossy`) | `4+4` Finish Gallery disclosure (`8` gallery finishes + `3` non-gallery finishes = `11` valid `Schema v1.0` keys) |
| `"17 mixins"` / `"5 mixins"` / `"6 mixins"` | `AtomicStudioQtWindow(QMainWindow)` with `SceneState` + **5 composed controllers** (`qt_gui/controllers.py`) |
| `"spatial_selection.json"` | Unified `~/.atmos/bridge/<doc_id>.json` (`atmos.bridge.v2`) (+ `control.json`) |
| `"install-addon"` / `"Blender N-panel addon"` / `"upgrade_legacy_dict"` | `atmos render --save-blend` and strict `Schema v1.0` |
| `"ubuntu-latest dropped"` | `ubuntu-latest` (headless Python 3.12) + `windows-latest` (3.10/3.12) + `macos-latest` (3.12) |
| `"6 MCP tools"` / `"8 MCP tools"` / `"3,626 bytes"` / `"3,756 bytes"` / `"4,713 bytes"` / `"5,138 bytes"` / `"5,556 bytes"` (for current `MCP_TOOLS`) | `9` self-documenting MCP tools (`atmos_look`, `atmos_inspect`, `atmos_patch`, `atmos_compose`, `atmos_render`, `atmos_validate`, `atmos_edit`, `atmos_analyze`, `atmos_gui`), `13,010` bytes (`~3,253` tokens, headless by default) |
| `"5,103 bytes"` / `"5,098 bytes"` / `"5,072 bytes"` / `"4,359 bytes"` / `"4,439 bytes"` (for current `SKILL.md`) | `4,573` bytes (`<= 5,120` budget) |
| `"100% pass"` / `"all kill criteria passed"` / `"agent_eval visual-loop accuracy"` (for `benchmarks/agent_eval/`) | Withdrawn from manuscript due to `diagnose_structure()` GT circularity and direct non-MCP `run_look()` call (`benchmarks/agent_eval/README.md`) |
| `v1.0` / `v2.0` / major bump | Stay on `0.x` (`0.MINOR.PATCH`) until the `Schema v1.0` files and the 9-tool MCP surface are frozen and the user approves a major bump; KANG-D3 follows the same `0.x` track |
