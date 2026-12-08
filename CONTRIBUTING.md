# Contributing to ATMOS

Thank you for contributing to **ATMOS (`atmos-studio`)**!

## Development Setup

```bash
git clone https://github.com/polar2251/atmos-studio.git
cd atmos-studio
python -m pip install --upgrade pip
pip install -e .
```

Blender 4.x or 5.x is optional for unit tests and the OpenGL 3.3 viewport, and required for headless Cycles path-tracing, OpenGL-Cycles pixel parity tests, and `.blend` export.

## Running the Test Suite

ATMOS tests use Python's standard-library `unittest` runner:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

To run the headless offscreen suite (matching Windows and macOS CI runners when no live GPU context is required):

```bash
QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -p "test_*.py" -v
```

Validate built-in styles and specimen packs against the v1.0 JSON schemas:

```bash
atmos validate --strict atmos_studio/styles/*.json examples/dilab_specimens/*/*.json
```

## Synchronized Mirrored Assets

ATMOS bundles self-contained copies of its built-in styles, Blender addon, and agent skill inside `atmos_studio/` so `pip install` works standalone:

- Root `styles/*.json` <-> `atmos_studio/styles/*.json`
- Root `addon/atmos_studio/*` <-> `atmos_studio/addon/atmos_studio/*`
- Root `skills/atmos/*` <-> `atmos_studio/skills/atmos/*`

Always update both copies together; `tests/test_convert_and_styles.py::TestAtmosStudio::test_packaged_styles_and_addon_match_root` and `tests/test_viewport_cycles_parity.py::TestViewportCyclesParity::test_skill_md_specimen_recipe_sync_and_paths` enforce byte-level parity.

## Reproducible Benchmarks

Run the quick CI benchmark check (no Blender required):

```bash
python benchmarks/benchmark_atmos.py --quick --no-blender
```

Run the full suite (including cold CLI vs. persistent warm Cycles daemon timings when Blender is installed):

```bash
python benchmarks/benchmark_atmos.py --out benchmarks/results.json --summary-out benchmarks/results/benchmark_summary.json
```

## Branches and Pull Requests

- Target the `develop` branch with concise topic branches (`feat/<topic>`, `fix/<topic>`, `perf/<topic>`, `bench/<topic>`, `docs/<topic>`).
- Continuous integration runs on **Windows** (`windows-latest`, Python 3.10 & 3.12) and **macOS** (`macos-latest`, Python 3.12).
- Keep pull requests focused, ensure all `unittest` checks pass, and do not commit large `.png`/`.blend`/trajectory binaries outside curated example assets.
