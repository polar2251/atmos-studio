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

ATMOS bundles self-contained copies of its agent skill inside `atmos_studio/` so `pip install` works standalone:

- Root `skills/atmos/*` <-> `atmos_studio/skills/atmos/*`
- Root `skills/atmos-review/*` <-> `atmos_studio/skills/atmos-review/*`

Always update both copies together; `tests/test_viewport_cycles_parity.py::TestViewportCyclesParity::test_skill_md_specimen_recipe_sync_and_paths` checks `skills/atmos/SKILL.md` and `tests/test_atmos_review_bank.py::TestAtmosReviewBank::test_package_mirrors_are_byte_identical` checks `skills/atmos-review/*`.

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
