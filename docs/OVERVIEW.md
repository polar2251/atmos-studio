# ATMOS Studio Overview (`v1.0.0`)

## Now

- **Version track:** `v1.0.0` (MIT License; Blender-runtime modules `atmos_studio/scene_builder.py` and `atmos_studio/addon/atmos_studio/__init__.py` dual-licensed `MIT OR GPL-3.0-or-later`). Release merge `develop -> main` and `v1.0.0` tag are held until pre-release validation completes.
- **Desktop GUI (`atmos gui`):** PySide6 + OpenGL 3.3/4.1 viewport (WBOIT translucency, `1.09 s` cold start, `UX-1` Welcome gating, coupled `UX-3` 2D plot playhead, `A2` streaming trajectory/turntable animation exporter, `S1` per-axis Selective Dynamics `T/F` + Z-band freeze + 3D badges) coupled to a warm Blender Cycles `--preview-server` daemon (Geometry Nodes instancing, CPU `Auto-Preview` OFF by default) and warm `relax_worker --daemon`. Inspector uses `View | Layer 1..4 | +` user Layer tabs (`MAX_LAYER_TABS = 4` + `overflow_ids` preservation) with a `12`-card self-contained `TOOL_CATALOG` (`Build 4 / Analyze 4 / Studio 4` + `LEGACY_TOOL_KEY_ALIASES` for 27 legacy keys), unified non-destructive L1+L2 stack, and an owned `StudioAgentWindow(self)` (dark titlebar, `Auto-Director` **OFF** by default, per-tab `AgentSessionState` isolation, sandboxed `claude -p`).
- **Materials:** `4+4` Finish Gallery disclosure (`4` primary spheres: `Studio`, `Clay`, `Metallic`, `Glossy`; expandable `"ATMOS & Specialty (4)"` row: `ATMOS Frosted`, `ATMOS Haze`, `ATMOS Ink`, `ATMOS Signature`) plus `3` non-gallery presets (`ATMOS Brushed`, `Chalk`, `Flat`) — all `11` keys valid in `Schema v1.0`.
- **Controller architecture:** `AtomicStudioQtWindow` (`atmos_studio/qt_gui/window.py`) composes 17 mixins plus `QMainWindow`.
- **Headless CLI & MCP:** `atmos look`, `atmos inspect`, `atmos patch` (`.style.json`, `.view.json`, and `.atmos.json`), `atmos compose`, `atmos watch`, `atmos profile`, `atmos validate`, `atmos render`, `atmos convert`, `atmos styles`, and `atmos mcp` (`atmos-mcp`, `8` JSON-RPC 2.0 tools including `atmos_edit` and `atmos_analyze`, `4,713` schema bytes, `~1,178` tokens `< 1,350` budget, warm Cycles reuse). Core headless install pulls zero Qt/OpenGL dependencies.
- **Agent skill & bridge:** `skills/atmos/SKILL.md` (`5,103` bytes `<= 5,120`, mirrored byte-identically at `atmos_studio/skills/atmos/SKILL.md`) and `skills/atmos/REFERENCE.md` (`25,944` bytes). Selection bridge writes `~/.atmos/bridge/<doc_id>.json` primary (watched via `QFileSystemWatcher` across atomic replacements), falling back to `~/.atmos/spatial_selection.json`.
- **CI matrix:** `.github/workflows/ci.yml` runs `ubuntu-latest` (headless Python 3.12), `windows-latest` (Python 3.10 & 3.12), and `macos-latest` (Python 3.12).
- **Known honest limits:**
  - `benchmarks/agent_eval/results.json`: `overall_status = "FAIL"`, `complete_runs = false` (`claude-sonnet` truncated by Claude Pro 5-hour cap; `kc1_lightweight_atmos_f1.pass = false` because `claude-sonnet Blind` tied `1.000` on Track A while lightweight ATMOS reached `1.000` / `0.947`). `kc2` (`3.064×`), `kc3` (`0.0%` FPR), and `kc4` (`104.42 ms`) passed.
  - `paper/citation_audit.json`: `28/28` references verified, `0` discrepant, `12/117` claims verified against full text, `0` unsupported, `105/117` `claims_no_fulltext`.
  - Parity tests verify geometric framing (`IoU = 0.9732–1.0000`, centroid error `0.00–0.40 px`), not photometric shading.

## Canonical Entrypoints

| Area | Path |
|---|---|
| Desktop window & 17 mixins | `atmos_studio/qt_gui/window.py` |
| Layer tabs & 12-card catalog | `atmos_studio/qt_gui/layer_workspace.py`, `atmos_studio/qt_gui/ui_builders.py` |
| Floating Studio Agent | `atmos_studio/qt_gui/agent_controller.py`, `atmos_studio/core/agent_client.py` |
| Lossless `.atmos.json` project engine | `atmos_studio/core/project.py` |
| Headless CLI | `atmos_studio/cli.py` |
| MCP stdio server (8 tools) | `atmos_studio/mcp_server.py` |
| Schema v1.0 & validator | `atmos_studio/schemas/style.v1.schema.json`, `atmos_studio/schemas/view.v1.schema.json`, `atmos_studio/core/schema.py` |
| Pure-NumPy PBC / vectors / Marching Cubes | `atmos_studio/core/pbc.py`, `atmos_studio/core/vectors.py`, `atmos_studio/core/isosurface.py` |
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
