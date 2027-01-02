# ATMOS Studio Overview (`v0.1.1`)

## Now

- **Version track:** `v0.1.1` (MIT License; Blender-runtime module `atmos_studio/scene_builder.py` dual-licensed `MIT OR GPL-3.0-or-later`).
- **Desktop GUI (`atmos gui`):** Slim 3-tab (`View | Edit | Render`) PySide6 + OpenGL 3.3/4.1 companion viewport (WBOIT translucency, `SPHERE_INSTANCE_FLOATS = 17`, `A2` streaming trajectory/turntable animation exporter, `S1` per-axis Selective Dynamics `T/F` + Z-band freeze + 3D badges) coupled to a warm Blender Cycles `--preview-server` daemon (Geometry Nodes instancing, CPU `Auto-Preview` OFF by default) and `MCP Live` real-time bridge (`Pause`/`Stop`, `Note`, `@sel`, and `Split Compare` approval gate with single-step `Ctrl+Z` Undo).
- **Materials & Topology:** Finish Gallery with two always-visible rows (`Core`: `Studio`, `Clay`, `Metallic`, `Glossy`; `ATMOS`: `ATMOS Frosted`, `ATMOS Haze`, `ATMOS Ink`, `ATMOS Signature`) plus `3` non-gallery presets (`ATMOS Brushed`, `Chalk`, `Flat`) — all `11` keys valid in strict `Schema v1.0`. Default `BondRules` topology preset is **`unified`** (`chemical_v2` and opt-in `legacy_v1` preserved).
- **Controller & Package architecture:** `AtomicStudioQtWindow(QMainWindow)` (`atmos_studio/qt_gui/window.py`) uses zero mixins, a typed `SceneState` dataclass + declarative `WIDGET_BINDINGS` (`qt_gui/scene_state.py`), and **5 composed controllers** (`qt_gui/controllers.py`). Unified rendering lives in `atmos_studio/render/` (lazy `__init__.py`, shared `WarmCyclesService`, `fast_pillow.py`), pure-NumPy camera/cell math lives in `atmos_studio/core/camera.py`, and `ruff check atmos_studio` passes with **0 errors**.
- **Headless CLI & MCP:** `atmos look`, `atmos inspect`, `atmos patch` (`.style.json`, `.view.json`, and `.atmos.json`), `atmos compose` (CPU Pillow + shared warm Cycles + MP4), `atmos build` (`slab`, `hydroxylate`, `pack`, `sandwich`, `polymer`), `atmos watch`, `atmos profile` (incl. explicit `--gui-mode auto|headless|on_request|on_edit`), `atmos validate`, `atmos render` (incl. `--save-blend`), `atmos convert`, `atmos styles`, and `atmos mcp` (`atmos-mcp`, **`9` self-documenting JSON-RPC 2.0 tools**, `15,366` schema bytes, `~3,842` tokens, headless by default). Core headless install pulls zero Qt/OpenGL dependencies.
- **Agent skill & bridge:** `skills/atmos/SKILL.md` (`4,720` bytes `<= 5,120`, mirrored byte-identically at `atmos_studio/skills/atmos/SKILL.md`) and `skills/atmos/REFERENCE.md` (`23,347` bytes, byte-identical mirror). Unified `bridge.v2` writes `~/.atmos/bridge/<doc_id>.json` (`atmos.bridge.v2`) (`@sel`, watched via `QFileSystemWatcher`), `~/.atmos/bridge/control.json` (`Pause` / `Stop` / `Note`), and `~/.atmos/bridge/gui_cmd.json` / `gui_cmd_ack.json` (`atmos_gui` open/focus/close handshake).
- **CI matrix:** `.github/workflows/ci.yml` runs `ubuntu-latest` (headless Python 3.12), `windows-latest` (Python 3.10 & 3.12), and `macos-latest` (Python 3.12). Pushes to `develop` run only the Ubuntu job, documentation-only changes run only the version-label check in `docs.yml`, and `tools/ci_run_tests.py` runs test modules in parallel.
- **Known honest limits:**
  - `benchmarks/agent_eval/`: Track A quantitative accuracy claims are **withdrawn from the manuscript** due to `diagnose_structure()` GT circularity and direct non-MCP `run_look()` invocation; files remain in the repository solely for audit transparency (`benchmarks/agent_eval/README.md`).
  - `paper/citation_audit.json`: `28/28` references verified, `0` discrepant, `12/117` claims verified against full text, `0` unsupported, `105/117` `claims_no_fulltext`.
  - Parity tests verify geometric framing (`IoU = 0.9732–1.0000`, centroid error `0.00–0.40 px`), not photometric shading.

## Canonical Entrypoints

| Area | Path |
|---|---|
| Desktop window, `SceneState` & 5 controllers | `atmos_studio/qt_gui/window.py`, `atmos_studio/qt_gui/scene_state.py`, `atmos_studio/qt_gui/controllers.py` |
| `MCP Live` bar & `Split Compare` gate | `atmos_studio/qt_gui/mcp_live.py`, `atmos_studio/qt_gui/agent_edit_gate.py`, `atmos_studio/qt_gui/compare_controller.py`, `atmos_studio/qt_gui/edit_controller.py` |
| Unified render service & Pillow renderer | `atmos_studio/render/{request,resolve,service,postprocess,fast_pillow}.py` |
| Lossless `.atmos.json` project engine | `atmos_studio/core/project.py` |
| Headless CLI | `atmos_studio/cli.py` |
| MCP stdio server (9 tools) | `atmos_studio/mcp_server.py` |
| Schema v1.0 & validator | `atmos_studio/schemas/style.v1.schema.json`, `atmos_studio/schemas/view.v1.schema.json`, `atmos_studio/core/schema.py` |
| Pure-NumPy camera / PBC / vectors / Marching Cubes | `atmos_studio/core/{camera,pbc,vectors,isosurface}.py` |
| Blender Cycles renderer | `atmos_studio/scene_builder.py` |
| Agent skill | `skills/atmos/SKILL.md`, `skills/atmos/REFERENCE.md` |
| Manuscript & audits | `paper/manuscript.md`, `paper/citation_audit.json` |
| Benchmarks | `benchmarks/results/benchmark_summary.json`, `benchmarks/agent_eval/results.json` |

## Documentation Map

- [User Guide](user-guide.md)
- [CLI & Schema v1.0 Reference](cli-and-schema.md)
- [Architecture, Parity & Benchmarks](architecture.md)
- [Glossary](GLOSSARY.md)
- [Changelog](../CHANGELOG.md)
