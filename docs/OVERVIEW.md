# ATMOS Studio Overview (`v1.0.0`)

## Now

- **Version track:** `v1.0.0` (MIT License; Blender-runtime modules `scene_builder.py` and `addon/atmos_studio/__init__.py` dual-licensed `MIT OR GPL-3.0-or-later`). Release merge `develop -> main` and `v1.0.0` tag are held until pre-release validation completes.
- **Desktop GUI (`atmos gui`):** PySide6 + OpenGL 3.3 viewport coupled to a warm Blender Cycles `--preview-server` daemon. Inspector uses `View | Layer 1..6 | +` user Layer tabs with a 27-tool scrollable catalog (`ToolCatalogWidget`), unified non-destructive L1+L2 stack, and a floating `StudioAgentWindow` (never overlays Cycles renders).
- **Materials:** 11 finishes total — 8 gallery spheres (`Studio`, `Clay`, `Metallic`, `Glossy`, `ATMOS Frosted`, `ATMOS Haze`, `ATMOS Ink`, `ATMOS Signature`) plus 3 non-gallery presets (`ATMOS Brushed`, `Chalk`, `Flat`).
- **Controller architecture:** `AtomicStudioQtWindow` (`atmos_studio/qt_gui/window.py`) composes 17 mixins plus `QMainWindow`.
- **Headless CLI & MCP:** `atmos look`, `atmos inspect`, `atmos patch`, `atmos compose`, `atmos watch`, `atmos profile`, `atmos validate`, `atmos render`, `atmos convert`, `atmos styles`, and `atmos mcp` (`atmos-mcp`, 6 JSON-RPC 2.0 tools, `3,756` schema bytes). Core headless install pulls zero Qt/OpenGL dependencies.
- **Agent skill & bridge:** `skills/atmos/SKILL.md` (`5,098` bytes, mirrored identically at `atmos_studio/skills/atmos/SKILL.md`) and `skills/atmos/REFERENCE.md` (`22,400` bytes). Selection bridge writes `~/.atmos/bridge/<doc_id>.json` primary, falling back to `~/.atmos/spatial_selection.json`.
- **CI matrix:** `.github/workflows/ci.yml` runs `ubuntu-latest` (headless Python 3.12), `windows-latest` (Python 3.10 & 3.12), and `macos-latest` (Python 3.12).
- **Known honest limits:**
  - `benchmarks/agent_eval/results.json`: `overall_status = "FAIL"`, `complete_runs = false` (`claude-sonnet` truncated by Claude Pro 5-hour cap; `kc1_lightweight_atmos_f1.pass = false` because `claude-sonnet Blind` tied `1.000` on Track A while lightweight ATMOS reached `1.000` / `0.947`). `kc2` (`3.064×`), `kc3` (`0.0%` FPR), and `kc4` (`104.42 ms`) passed.
  - `paper/citation_audit.json`: `28/28` references verified, `0` discrepant, `12/117` claims verified against full text, `0` unsupported, `105/117` `claims_no_fulltext`.
  - Parity tests verify geometric framing (`IoU = 0.9732–0.9981`, centroid error `0.01–0.40 px`), not photometric shading.

## Canonical Entrypoints

| Area | Path |
|---|---|
| Desktop window & 17 mixins | `atmos_studio/qt_gui/window.py` |
| Layer tabs & 27-tool catalog | `atmos_studio/qt_gui/layer_workspace.py`, `atmos_studio/qt_gui/ui_builders.py` |
| Floating Studio Agent | `atmos_studio/qt_gui/agent_controller.py`, `atmos_studio/core/agent_client.py` |
| Headless CLI | `atmos_studio/cli.py` |
| MCP stdio server | `atmos_studio/mcp_server.py` |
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
