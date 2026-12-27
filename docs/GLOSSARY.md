# ATMOS Studio Glossary (`v1.0.0`)

Single canonical terminology reference for code, docs, plots, and manuscript prose.

## Canonical Terms

| Term | Definition |
|---|---|
| **ATMOS Studio** (`atmos-studio`) | Atomic Modeling Studio (`v1.0.0`), combining PySide6/OpenGL 3.3 viewport, Blender Cycles daemon, headless CLI, and MCP server. |
| **Layer tabs** (`View \| Layer 1..4 \| +`) | User-named inspector tabs (`MAX_LAYER_TABS = 4`). `View` holds core display/overlays; each `Layer` tab mounts self-contained cards from the `12`-card `TOOL_CATALOG` (`Build 4 / Analyze 4 / Studio 4`), with `LEGACY_TOOL_KEY_ALIASES` preserving all `27` legacy keys and `overflow_ids` preserving non-UI execution of legacy 5–6 layer saves. |
| **L1 + L2 non-destructive stack** | Unified pipeline combining L1 structural edits (`edit_journal.py`, UID lineage, Undo/Redo, per-axis Selective Dynamics `T/F` + Z-band freeze) and L2 view/analysis modifiers (`pipeline.py`). Lossless `.atmos.json` persists `disabled_layers`, `layer_workspace`, `cutaway`, `z_depth_fade`, and anchor-keyed `inline_atom_alphas`. |
| **Studio Agent** (`StudioAgentWindow(self)`) | Movable, resizable, minimizable window parented to the main window (dark titlebar, excluded from Cycles renders), with `Auto-Director` **OFF** by default, per-tab `AgentSessionState` isolation, and sandboxed `claude -p --no-session-persistence --tools ""` execution. |
| **Material finishes (11 total)** | `4+4` Finish Gallery disclosure: `4` primary spheres (`Studio`, `Clay`, `Metallic`, `Glossy`) + expandable `"ATMOS & Specialty (4)"` row (`ATMOS Frosted`, `ATMOS Haze`, `ATMOS Ink`, `ATMOS Signature`) and `3` non-gallery presets (`ATMOS Brushed`, `Chalk`, `Flat`). All `11` keys remain valid in `Schema v1.0`. |
| **Per-document selection bridge** | Primary path `~/.atmos/bridge/<doc_id>.json` (watched via `QFileSystemWatcher` across atomic replacements); fallback path `~/.atmos/spatial_selection.json`. |
| **Schema v1.0** | Closed Draft 2020-12 contracts (`style.v1.schema.json`, `view.v1.schema.json`) validated by `atmos validate --strict`. Project-only GUI state lives in `.atmos.json` (`atmos.project.v1`), patched via `atmos patch <file>.atmos.json`. |
| **Headless visual loop** | `atmos look --auto --check` (2×2 CPU contact sheet + PBC checks) paired with `atmos mcp` (`8` tools including `atmos_edit` & `atmos_analyze`, `4,713` schema bytes, `~1,178` tokens `< 1,350` budget) and `skills/atmos/SKILL.md` (`5,103` bytes). |
| **Local archive** (`_archive/`) | Move-only archival directory ignored by git, accompanied by `MANIFEST.md` and broken-reference checks. |

## Deprecated / Replaced Terms (금지어 / 대체 대상)

| Avoid in user-facing UI/CLI/docs | Use instead |
|---|---|
| `"VESTA-style"` / `"OVITO-style"` / `"Avogadro-style"` (in user-facing CLI/UI/tooltips) | Describe the capability directly (e.g., `"fractional periodic boundary"`, `"Deep Analysis"`, `"Molecular Builder"`). Comparative citations remain acceptable in `paper/manuscript.md`. |
| `"4 tabs"` / `"4 role tabs"` / `"Layer 1..6"` / `"27-tool catalog"` | `View \| Layer 1..4 \| +` with `12`-card self-contained `TOOL_CATALOG` (`LEGACY_TOOL_KEY_ALIASES` for 27 legacy keys) and owned `StudioAgentWindow(self)` |
| `"5 finishes"` (`Studio`, `Chalk`, `Flat`, `Metallic`, `Glossy`) | `4+4` Finish Gallery disclosure (`8` gallery finishes + `3` non-gallery finishes = `11` valid `Schema v1.0` keys) |
| `"5 mixins"` / `"6 mixins"` | 17 mixins (`AtomicStudioQtWindow` in `atmos_studio/qt_gui/window.py`) |
| `"ubuntu-latest dropped"` | `ubuntu-latest` (headless Python 3.12) + `windows-latest` (3.10/3.12) + `macos-latest` (3.12) |
| `"6 MCP tools"` / `"3,626 bytes"` / `"3,756 bytes"` / `"~906 tokens"` / `"~939 tokens"` (for `MCP_TOOLS`) | `8` MCP tools (`atmos_look`, `atmos_inspect`, `atmos_patch`, `atmos_compose`, `atmos_render`, `atmos_validate`, `atmos_edit`, `atmos_analyze`), `4,713` bytes (`~1,178` schema tokens, `< 1,350` budget) |
| `"5,098 bytes"` / `"5,096 bytes"` / `"5,072 bytes"` / `"4,956 bytes"` (for current `SKILL.md`) | `5,103` bytes (`<= 5,120` budget; keep benchmark-frozen historical `4,956` clearly marked if referencing the frozen `agent_eval` protocol) |
| `"100% pass"` / `"all kill criteria passed"` (for `benchmarks/agent_eval/`) | Honest partial status: `overall_status = "FAIL"`, `complete_runs = false`, `kc1` partial/false, `kc2–kc4` pass |
| `v2.0` / version bump before release | Keep `v1.0.0` until `develop -> main` release approval |
