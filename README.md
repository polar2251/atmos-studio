<p align="center">
  <img src="atmos_studio/assets/logo.png" width="96" alt="ATMOS icon">
</p>

<h1 align="center">ATMOS</h1>

<p align="center">
  <strong>Atomic Modeling Studio</strong> (<code>atmos-studio</code> v0.1.1)<br>
  Publication figures of crystals, slabs, and volumetric data from DFT, MLIP, and MD outputs, rendered headlessly with Blender Cycles.
</p>

<p align="center">
  <a href="https://github.com/polar2251/atmos-studio/actions/workflows/ci.yml"><img src="https://github.com/polar2251/atmos-studio/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-1E7A56.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-356996.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Blender-4.x%20%7C%205.x-2B8C9E.svg" alt="Blender 4.x | 5.x">
</p>

<table>
  <tr>
    <td align="center" width="33%"><img src="examples/renders/specimen_01_li2mno3.png" width="100%" alt="Li2MnO3 with MnO6 polyhedra"><br><sub>Li<sub>2</sub>MnO<sub>3</sub> (C2/m), Wyckoff site colors, MnO<sub>6</sub> octahedra</sub></td>
    <td align="center" width="33%"><img src="examples/renders/specimen_04_co_pt111_chgdiff.png" width="100%" alt="CO/Pt(111) charge density difference"><br><sub>CO/Pt(111) &Delta;&rho; isosurfaces (&plusmn;0.015 e &Aring;<sup>&minus;3</sup>)</sub></td>
    <td align="center" width="33%"><img src="examples/renders/specimen_05_co_pt111_mlip_forces.png" width="100%" alt="CO/Pt(111) MLIP force vectors"><br><sub>CO/Pt(111) MLIP force vectors</sub></td>
  </tr>
</table>

## What it does

You describe a figure with two small JSON files: `.style.json` (colors, polyhedra, isosurfaces, materials, lighting) and `.view.json` (camera). ATMOS checks both against a closed schema and then renders the structure in Blender Cycles without opening Blender.

- **Inputs**: POSCAR/CONTCAR, CIF, XYZ/EXTXYZ (including trajectories), LAMMPS data, Gaussian `.cube`, VASP `CHGCAR`/`LOCPOT`/`ELFCAR`.
- **Inorganic materials first**: coordination polyhedra, homonuclear dimers (for example O–O), dual-sign isosurfaces, per-atom vectors (forces, magnetic moments).
- **Fast preview without Blender**: `atmos look` draws a 2×2 contact sheet with basic structure checks (clashes, thin vacuum, atoms split across cell boundaries) in under a second.
- **Agent ready**: `atmos mcp` is a dependency-free MCP server with 9 tools, so Claude Code, Codex, Cursor, or Antigravity can inspect, edit, validate, and render structures directly.
- **Optional desktop app**: a PySide6 + OpenGL viewer for orbiting large structures, side-by-side comparison, and approving agent edits.

<p align="center">
  <img src="examples/renders/gui_desktop_overview.png" width="88%" alt="ATMOS desktop companion showing Li2MnO3 and the two-row Core and ATMOS Finish Gallery"><br>
  <sub>Optional desktop companion (<code>atmos gui</code>): real-time OpenGL viewport and the two-row <code>Core</code> + <code>ATMOS</code> Finish Gallery</sub>
</p>

## Install

```bash
pip install git+https://github.com/polar2251/atmos-studio.git          # CLI + MCP server
pip install "atmos-studio[gui] @ git+https://github.com/polar2251/atmos-studio.git"   # + desktop app
```

Cycles rendering needs a local Blender 4.x or 5.x. ATMOS finds it in the usual install locations or through `BLENDER_EXE`. Standalone desktop bundles (`AtmosStudio` `.zip` for Windows and `.dmg` for Apple Silicon macOS) are published under [Releases](https://github.com/polar2251/atmos-studio/releases); on macOS, clear the unsigned-app quarantine once with `xattr -cr /Applications/AtmosStudio.app` (or build locally via `atmos install-desktop --build-app --dmg`).

## Quick start

```bash
# 2x2 preview + structure checks (no Blender needed)
atmos look examples/co_on_pt111.vasp --auto --check -o look.png

# Render a bundled specimen with its validated style and view
cd examples/dilab_specimens/01_li2mno3_c2m
atmos validate --strict *.json
atmos render 01_li2mno3_c2m.extxyz --style 01_li2mno3_c2m.style.json --view 01_li2mno3_c2m.view.json -o li2mno3.png

# Change one setting without editing JSON by hand (typos get a suggestion)
atmos patch 01_li2mno3_c2m.style.json "polyhedra.alpha=0.35" -o my.style.json

# Open the desktop app
atmos gui 01_li2mno3_c2m.extxyz
```

Other commands: `inspect`, `compose` (multi-panel figures), `convert`, `watch`, `profile`, `styles`. Run `atmos <command> --help` for options.

## Use with coding agents

```bash
atmos install-mcp --target claude      # or codex | cursor | antigravity
atmos install-skill                    # short usage guide for the agent
```

Or add it by hand:

```json
{ "mcpServers": { "atmos": { "command": "atmos", "args": ["mcp"] } } }
```

| Tool | Purpose |
| :--- | :--- |
| `atmos_look` | 2×2 preview image and structure checks |
| `atmos_inspect` | Formula, coordination numbers, adsorbates, vacuum, diagnostics |
| `atmos_edit` | Build slabs and molecules, add or remove atoms, adsorb fragments, relax |
| `atmos_patch` / `atmos_validate` | Edit and check `.style.json` / `.view.json` |
| `atmos_render` / `atmos_compose` | Cycles render and multi-panel figures |
| `atmos_analyze` | RDF, CN, MSD, NEB profile, work function |
| `atmos_gui` | Open or close the desktop app when you want to look |

The server runs headless by default. The desktop app opens only when asked, following the `gui_mode` setting in `atmos profile`.

## Bundled examples

[`examples/dilab_specimens/`](examples/dilab_specimens/) holds five structure + style + view sets from DI Lab (PNU): Li<sub>2</sub>MnO<sub>3</sub>, a Li–P–S melt MD snapshot, a Co–N<sub>4</sub> single-atom catalyst, and two CO/Pt(111) cases (charge density difference, MLIP forces).

## Documentation

[User guide](docs/user-guide.md) · [CLI and schema](docs/cli-and-schema.md) · [Architecture and benchmarks](docs/architecture.md) · [Benchmarks](benchmarks/README.md) · [Changelog](CHANGELOG.md)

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

Also available as [`CITATION.cff`](CITATION.cff).

## License

MIT. `atmos_studio/scene_builder.py`, which runs inside Blender, is dual-licensed `MIT OR GPL-3.0-or-later`. Third-party notices are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Blender is a trademark of the Blender Foundation, and ATMOS is not affiliated with it.
