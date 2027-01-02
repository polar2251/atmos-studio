<p align="center">
  <img src="https://raw.githubusercontent.com/polar2251/atmos-studio/develop/atmos_studio/assets/logo.png" width="104" alt="ATMOS icon">
</p>

<h1 align="center">ATMOS</h1>

<p align="center">
  <strong>Atomic Modeling Studio</strong> · v0.1.1<br>
  Ask your AI agent for a figure of an atomic structure. ATMOS gives it the tools to inspect, edit, and render one.
</p>

<p align="center">
  <a href="https://pypi.org/project/atmos-studio/"><img src="https://img.shields.io/pypi/v/atmos-studio?label=PyPI&color=356996" alt="PyPI version"></a>
  <a href="https://github.com/polar2251/atmos-studio/actions/workflows/ci.yml"><img src="https://github.com/polar2251/atmos-studio/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-356996.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Blender-4.x%20%7C%205.x-2B8C9E.svg" alt="Blender 4.x | 5.x">
  <a href="https://github.com/polar2251/atmos-studio/blob/develop/LICENSE"><img src="https://img.shields.io/badge/License-MIT-1E7A56.svg" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#get-started">Get started</a> ·
  <a href="#what-to-ask-for">What to ask for</a> ·
  <a href="#mcp-tools">MCP tools</a> ·
  <a href="#command-line">Command line</a> ·
  <a href="#desktop-app-optional">Desktop app</a> ·
  <a href="#documentation">Documentation</a>
</p>

<table>
  <tr>
    <td align="center" width="50%"><img src="https://raw.githubusercontent.com/polar2251/atmos-studio/develop/examples/renders/mcp_li2mno3_before.png" width="100%" alt="Li2MnO3 rendered with default settings"><br><sub>Default render</sub></td>
    <td align="center" width="50%"><img src="https://raw.githubusercontent.com/polar2251/atmos-studio/develop/examples/renders/mcp_li2mno3_after.png" width="100%" alt="Li2MnO3 with MnO6 octahedra and site-colored Li"><br><sub>After one <code>atmos_patch</code> call: MnO<sub>6</sub> octahedra, Li colored by site</sub></td>
  </tr>
</table>

<p align="center"><sub>Li<sub>2</sub>MnO<sub>3</sub>, 1,368 atoms, rendered through the MCP server by a scripted client. The <a href="https://github.com/polar2251/atmos-studio/blob/develop/paper/mcp_demo_transcripts/session_li2mno3.jsonl">full session log</a> is in this repository.</sub></p>

## Get started

**1. Install**

```bash
pip install atmos-studio
```

**2. Connect your agent**

```bash
atmos install-mcp --target claude        # or cursor | antigravity
atmos install-mcp --target codex         # prints the lines to add to ~/.codex/config.toml
atmos install-skill                      # optional usage guide (Claude Code, Codex, Antigravity)
```

For any other MCP client, add this to its configuration:

```json
{ "mcpServers": { "atmos": { "command": "atmos-mcp", "args": [] } } }
```

**3. Restart the agent and ask for a figure**

Rendering needs a local [Blender](https://www.blender.org/download/) 4.x or 5.x. ATMOS looks in the usual install locations, or set `BLENDER_EXE`. Previews, checks, editing, and analysis work without Blender.

## What to ask for

> Check this POSCAR for problems, then render it on a white background with the MnO₆ octahedra visible.

> Build a four-layer Pt(111) slab, put CO on a top site, and show me a preview.

> Draw the charge density difference in this .cube file at ±0.015, in the file's own units.

> Make a 2×2 figure from this trajectory with the same camera in every panel.

The agent usually works in this order:

```mermaid
flowchart LR
    A["Inspect<br/>structure and checks"] --> B["Edit<br/>atoms or style"]
    B --> C["Validate<br/>settings"]
    C --> D["Render<br/>Blender Cycles"]
    C -. "typo or invalid value" .-> B
```

Figure settings are saved as two small JSON files, `.style.json` for colors, polyhedra, materials, and lighting, and `.view.json` for the camera. Both are checked against a fixed schema, so a misspelled setting is rejected with a suggestion instead of being ignored, and the same files reproduce the figure later.

<table>
  <tr>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/polar2251/atmos-studio/develop/examples/renders/specimen_03_con4_sac.png" width="100%" alt="Co-N4 single-atom catalyst on graphene"><br><sub>Co–N<sub>4</sub> site in graphene</sub></td>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/polar2251/atmos-studio/develop/examples/renders/specimen_04_co_pt111_chgdiff.png" width="100%" alt="CO/Pt(111) charge density difference"><br><sub>CO/Pt(111), charge density difference</sub></td>
    <td align="center" width="33%"><img src="https://raw.githubusercontent.com/polar2251/atmos-studio/develop/examples/renders/specimen_05_co_pt111_mlip_forces.png" width="100%" alt="CO/Pt(111) MLIP force vectors"><br><sub>CO/Pt(111), MLIP forces</sub></td>
  </tr>
</table>

Structure, style, and view files for these figures are in [`examples/dilab_specimens/`](https://github.com/polar2251/atmos-studio/tree/develop/examples/dilab_specimens).

**Input formats:** POSCAR/CONTCAR, CIF, XYZ/EXTXYZ (including trajectories), LAMMPS data, Gaussian `.cube`, and VASP `CHGCAR`/`LOCPOT`/`ELFCAR`.

## MCP tools

| Tool | What the agent uses it for |
| :--- | :--- |
| `atmos_look` | Preview four views on one sheet and check for clashes, thin vacuum, and split atoms |
| `atmos_inspect` | Read the formula, cell, coordination numbers, and adsorbates |
| `atmos_edit` | Build slabs and molecules, add or remove atoms, place adsorbates, relax |
| `atmos_patch` | Change style and camera settings |
| `atmos_validate` | Check `.style.json`, `.view.json`, and `.atmos.json` files |
| `atmos_render` | Render with Blender Cycles |
| `atmos_compose` | Combine structures into a multi-panel figure, or a trajectory into an MP4 |
| `atmos_analyze` | RDF, coordination, MSD, NEB profile, work function |
| `atmos_gui` | Open or close the desktop app |

The server runs without opening a window. Agents are instructed to open the desktop app only when you ask, or when `gui_mode` in `atmos profile` permits it.

## Command line

The same functions work from a shell, which suits batch jobs and servers. With a copy of this repository:

```bash
# Preview and structure checks, no Blender needed
atmos look examples/co_on_pt111.vasp --auto --check -o look.png

# Validate the settings, then render
cd examples/dilab_specimens/01_li2mno3_c2m
atmos validate --strict *.json
atmos render 01_li2mno3_c2m.extxyz --style 01_li2mno3_c2m.style.json --view 01_li2mno3_c2m.view.json -o li2mno3.png

# Change one setting
atmos patch 01_li2mno3_c2m.style.json "polyhedra.alpha=0.35" -o my.style.json
```

Run `atmos --help` for the full list of commands.

## Desktop app (optional)

Use the desktop app to rotate a structure yourself, or to compare an agent's edit side by side and approve it.

```bash
pip install "atmos-studio[gui]"
atmos gui structure.cif
```

<p align="center">
  <img src="https://raw.githubusercontent.com/polar2251/atmos-studio/develop/examples/renders/gui_desktop_overview.png" width="88%" alt="ATMOS desktop app showing Li2MnO3">
</p>

Standalone builds for Windows (`.zip`) and Apple Silicon macOS (`.dmg`) are available from [Releases](https://github.com/polar2251/atmos-studio/releases). The macOS app is not notarized, so run `xattr -cr /Applications/AtmosStudio.app` once after installing.

## Documentation

[User guide](https://github.com/polar2251/atmos-studio/blob/develop/docs/user-guide.md) · [CLI and schema](https://github.com/polar2251/atmos-studio/blob/develop/docs/cli-and-schema.md) · [Architecture](https://github.com/polar2251/atmos-studio/blob/develop/docs/architecture.md) · [Benchmarks](https://github.com/polar2251/atmos-studio/blob/develop/benchmarks/README.md) · [Changelog](https://github.com/polar2251/atmos-studio/blob/develop/CHANGELOG.md)

## Citation

```bibtex
@software{lee2027atmos,
  author       = {Lee, Huiyeol and Kang, Joonhee},
  title        = {{ATMOS}: Atomic Modeling Studio for Scriptable Crystal and Atomistic Visualization},
  version      = {0.1.1},
  year         = {2027},
  organization = {Data Intelligence Lab, Pusan National University},
  url          = {https://github.com/polar2251/atmos-studio},
  note         = {Organization mirror: https://github.com/dilab-pnu/atmos}
}
```

Also available as [`CITATION.cff`](https://github.com/polar2251/atmos-studio/blob/develop/CITATION.cff).

## License

MIT. `atmos_studio/scene_builder.py`, which runs inside Blender, is dual-licensed `MIT OR GPL-3.0-or-later`. Third-party notices are in [`THIRD_PARTY_NOTICES.md`](https://github.com/polar2251/atmos-studio/blob/develop/THIRD_PARTY_NOTICES.md). Blender is a trademark of the Blender Foundation, and ATMOS is not affiliated with it.
