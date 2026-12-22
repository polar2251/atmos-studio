# ATMOS Studio Glossary (`v1.0.0`)

Single canonical terminology reference for code, docs, plots, and manuscript prose.

## Canonical Terms

| Term | Definition |
|---|---|
| **ATMOS Studio** (`atmos-studio`) | Atomic Modeling Studio (`v1.0.0`), combining PySide6/OpenGL 3.3 viewport, Blender Cycles daemon, headless CLI, and MCP server. |
| **Layer tabs** (`View \| Layer 1..6 \| +`) | User-named inspector tabs introduced in PR #146. `View` holds core display/overlays; each `Layer` tab mounts chosen tools from the 27-item scrollable `ToolCatalogWidget`. |
| **L1 + L2 non-destructive stack** | Unified pipeline combining L1 structural edits (`edit_journal.py`, UID lineage, Undo/Redo) and L2 view/analysis modifiers (`pipeline.py`). Per-layer enable/disable persists in `.atmos.json` `disabled_layers`. |
| **Studio Agent** (`StudioAgentWindow`) | Movable, resizable, minimizable floating window for AI-assisted inspection and styling (excluded from Cycles renders). |
| **Material finishes (11 total)** | 8 gallery spheres (`Studio`, `Clay`, `Metallic`, `Glossy`, `ATMOS Frosted`, `ATMOS Haze`, `ATMOS Ink`, `ATMOS Signature`) and 3 non-gallery presets (`ATMOS Brushed`, `Chalk`, `Flat`). |
| **Per-document selection bridge** | Primary path `~/.atmos/bridge/<doc_id>.json`; fallback path `~/.atmos/spatial_selection.json`. |
| **Schema v1.0** | Closed Draft 2020-12 contracts (`style.v1.schema.json`, `view.v1.schema.json`) validated by `atmos validate --strict`. |
| **Headless visual loop** | `atmos look --auto --check` (2×2 CPU contact sheet + PBC checks) paired with `atmos mcp` (`3,756` bytes schema) and `skills/atmos/SKILL.md` (`5,098` bytes). |
| **Local archive** (`_archive/`) | Move-only archival directory ignored by git, accompanied by `MANIFEST.md` and broken-reference checks. |

## Deprecated / Replaced Terms (금지어 / 대체 대상)

| Avoid in user-facing UI/CLI/docs | Use instead |
|---|---|
| `"VESTA-style"` / `"OVITO-style"` / `"Avogadro-style"` (in user-facing CLI/UI/tooltips) | Describe the capability directly (e.g., `"fractional periodic boundary"`, `"Deep Analysis"`, `"Molecular Builder"`). Comparative citations remain acceptable in `paper/manuscript.md` and `README.md` benchmarks. |
| `"4 tabs"` / `"4 role tabs"` (`View \| Lighting \| Selection \| Agent`, `Scene \| Pipeline \| Build \| Analyze`) | `View \| Layer 1..6 \| +` with scrollable 27-tool catalog and floating `StudioAgentWindow` |
| `"5 finishes"` (`Studio`, `Chalk`, `Flat`, `Metallic`, `Glossy`) | 8 gallery finishes + 3 non-gallery finishes (11 total) |
| `"5 mixins"` / `"6 mixins"` | 17 mixins (`AtomicStudioQtWindow` in `atmos_studio/qt_gui/window.py`) |
| `"ubuntu-latest dropped"` | `ubuntu-latest` (headless Python 3.12) + `windows-latest` (3.10/3.12) + `macos-latest` (3.12) |
| `"3,626 bytes"` / `"~906 tokens"` (for `MCP_TOOLS`) | `3,756` bytes (`~939` schema tokens) after adding `boundary` to `atmos_inspect` |
| `"5,072 bytes"` / `"4,956 bytes"` (for current `SKILL.md`) | `5,098` bytes (keep benchmark-frozen historical `4,956` clearly marked if referencing the frozen `agent_eval` protocol) |
| `"100% pass"` / `"all kill criteria passed"` (for `benchmarks/agent_eval/`) | Honest partial status: `overall_status = "FAIL"`, `complete_runs = false`, `kc1` partial/false, `kc2–kc4` pass |
| `v2.0` / version bump before release | Keep `v1.0.0` until `develop -> main` release approval |
