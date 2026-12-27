# ATMOS Studio v1.0 Documentation

Welcome to the documentation for **ATMOS (`atmos-studio` v1.0.0)**, an open-source (MIT) atomistic and crystal structure visualization studio combining a real-time **PySide6 + OpenGL 3.3** interactive viewport with a synchronized **Blender Cycles** path-tracing engine.

## Documentation Map

| Guide | Contents |
|---|---|
| **[Overview](OVERVIEW.md)** | Current `v1.0.0` snapshot, canonical entrypoints, live metrics, and honest benchmark/audit limits. |
| **[Glossary](GLOSSARY.md)** | Single canonical terminology table and deprecated/replaced terms. |
| **[User Guide](user-guide.md)** | Desktop Studio layout (`View \| Layer 1..4 \| +`, `12`-card self-contained catalog, `4+4` finishes disclosure, owned `StudioAgentWindow(self)`, `Render \| ⌄`), `UX-1` Welcome screen, `S1` Selective Dynamics `T/F`, `UX-3` plot playhead, `A2` streaming animation export, `Built-in Examples`, `Favorites` hotbar, and shortcuts. |
| **[CLI & Schema v1.0 Reference](cli-and-schema.md)** | Complete `atmos` CLI reference (`render`, `inspect`, `look`, `patch`, `compose`, `profile`, `watch`, `convert`, `validate`, `styles`, `gui`, `mcp` 8-tool server, `install-mcp`, `install-addon`, `install-desktop`, `install-skill`), strict `style.v1.schema.json` / `view.v1.schema.json` contracts, and lossless `.atmos.json` manifests. |
| **[Architecture & Benchmarks](architecture.md)** | Core module design, `FrameStore` & warm `relax_worker --daemon`, vectorized OpenGL 3.3/4.1 WBOIT pipeline, pure-NumPy Marching Cubes, Cycles Geometry Nodes & `--preview-server` daemon, quantitative OpenGL-Cycles parity, and benchmark methodology. |

## Quick Start

```bash
# Install headless CLI + MCP (zero Qt/OpenGL, Linux/HPC/macOS/Windows)
pip install -e .

# Or install with the PySide6 + OpenGL 3.3 Desktop Studio GUI
pip install -e ".[gui]"

# Launch the Desktop Studio with companion .style.json/.view.json or .atmos.json auto-loading
atmos gui examples/dilab_specimens/04_co_pt111_chgdiff/04_co_pt111_chgdiff.cube

# Validate style/view JSON contracts strictly
atmos validate --strict examples/dilab_specimens/04_co_pt111_chgdiff/04_co_pt111_chgdiff.style.json

# Render headlessly in Blender Cycles
atmos render examples/dilab_specimens/05_co_pt111_mlip_forces/05_co_pt111_mlip_forces.extxyz \
  --style examples/dilab_specimens/05_co_pt111_mlip_forces/05_co_pt111_mlip_forces.style.json \
  --view examples/dilab_specimens/05_co_pt111_mlip_forces/05_co_pt111_mlip_forces.view.json \
  -o co_forces.png
```

## Supported Platforms

- **Desktop Studio & CI**: **Windows 10/11** (`PySide6 + Desktop OpenGL 3.3`), **macOS** (`PySide6 + OpenGL 4.1 CoreProfile`), and **Linux headless** (`ubuntu-latest` CI validating CLI, `look`, `patch`, `compose`, `watch`, `mcp`, and wheel packaging without Qt/OpenGL).
- **Blender Engine**: Optional for interactive OpenGL exploration; required (`Blender 4.x` or `5.x`) for Cycles raytracing, `.blend` export, and the Blender N-panel add-on (`atmos install-addon`).
- **License**: All `v1.0.0` features—including Studio Agent, Batch Render, and Top+Side Dual-View—are 100% open and free under the [MIT License](../LICENSE) (with dual `MIT OR GPL-3.0-or-later` licensing on Blender-runtime modules `atmos_studio/scene_builder.py` and `atmos_studio/addon/atmos_studio/__init__.py`).
