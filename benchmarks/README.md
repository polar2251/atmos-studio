# ATMOS Studio v1.0 Reproducible Benchmarks

Pre-registered, falsification-driven benchmarks covering internal atomistic/volumetric/OpenGL scalability (**Suite A**), persistent Cycles daemon vs. cold CLI latency (**Suite B**), and fair cross-package comparison against OVITO and ASE (**Suite C**).

## Pre-Registered Protocol & Kill Criteria (`benchmarks/protocol.json`)

Protocol locked prior to final measurement (`protocol_locked_utc = 2026-12-08T14:10:00Z`, `protocol_sha256` recorded in `benchmarks/results.json`).

| Kill Criterion | Threshold | Measured Value | Status |
|---|---|---|---|
| `150^3` Marching Cubes (multi-lobe & dense Schwarz-P) | `<= 500.0 ms` | `70.46 ms` (multi-lobe), `193.39 ms` (Schwarz-P) | **PASS** |
| `23,328` Cu `ViewportScene.from_neutral_dict` | `<= 60.0 ms` | `53.16 ms` | **PASS** |
| `23,328` Cu unified bond packing (cache-cold) | `<= 25.0 ms` | `13.64 ms` | **PASS** |
| `108,000` Cu native OpenGL orbit drag (Adaptive LOD ON) | `>= 30.0 FPS` | `1,265.8 FPS` (`0.79 ms/frame`) | **PASS** |
| Warm Cycles daemon per-orbit speedup vs. Cold CLI (`mode="final"`) | `>= 2.0x` | `15.44x` (`250.6 ms` vs. `3,869.5 ms`) | **PASS** |
| Zero NaN / empty renders across Suites B and C | `0` failures | `0` failures | **PASS** |

## Reproduction Commands

1. **Quick CI smoke benchmark (no Blender, offscreen-safe):**

   ```bash
   python benchmarks/benchmark_atmos.py --quick --no-blender
   ```

2. **Optional isolated OVITO environment (never modifies base Python or `pyproject.toml`):**

   ```powershell
   $ovDir = Join-Path $env:TEMP "atmos_ovito_bench_venv"
   uv venv $ovDir --python python3.10
   uv pip install --python "$ovDir\Scripts\python.exe" ovito ase psutil pillow
   ```

3. **Full reproducible suite (`results.json` and `results/benchmark_summary.json`):**

   ```powershell
   python benchmarks/benchmark_atmos.py `
     --out benchmarks/results.json `
     --summary-out benchmarks/results/benchmark_summary.json `
     --ovito-python "$env:TEMP\atmos_ovito_bench_venv\Scripts\python.exe"
   ```

4. **Regenerate 7.0-in ACS double-column figure (`benchmarks/figures/benchmark_performance.{pdf,png}`):**

   ```bash
   python benchmarks/plot_benchmarks.py --input benchmarks/results.json --out-dir benchmarks/figures
   ```

---

## Reference Environment (`benchmarks/results.json`)

- **Run Timestamp**: `2026-12-08T14:50:58Z` (`git_commit = 8fe160a0036031bd661a103cf0173d4e3e60adb6`)
- **OS & Hardware**: Windows 11 (`Windows-10-10.0.26300-SP0`), `AMD Ryzen 7 7800X3D` (8 cores / 16 threads), `31.06 GiB` RAM, `NVIDIA GeForce RTX 5070 Ti` (`3.3.0 NVIDIA 610.88`, `OPTIX`)
- **Software**: Python `3.10.0`, NumPy `2.2.6`, SciPy `1.15.3`, PySide6 `6.12.0`, ASE `3.29.0`, Blender `5.2.3 LTS`, OVITO `3.16.0` (isolated `uv` venv)

---

## Suite A — Internal Scalability (`warmup >= 1`, `n = 5` repeats)

### A1. Atomistic CPU Pipeline (`examples/fcc_cu_bulk.cif`, 108 to 108,000 atoms)

| Supercell | Atoms | Bonds | Convert (ms) | Bonds (ms) | `from_neutral` (ms) | Bond Pack (ms) | Peak Py (MB) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x1x1 | 108 | 450 | 0.55 | 13.87 | 11.67 | 0.17 | 0.16 | 78.9 |
| 2x2x2 | 864 | 4,356 | 4.24 | 0.92 | 3.86 | 0.43 | 0.68 | 81.1 |
| 3x3x3 | 2,916 | 15,606 | 9.87 | 3.71 | 6.01 | 1.49 | 2.27 | 86.0 |
| 5x5x5 | 13,500 | 75,690 | 63.31 | 25.74 | 39.21 | 8.06 | 10.69 | 106.9 |
| 6x6x6 | 23,328 | 132,300 | 96.52 | 38.39 | 53.16 | 13.64 | 18.59 | 127.4 |
| 10x10x10 | 108,000 | 626,580 | 437.00 | 186.57 | 265.83 | 72.05 | 87.32 | 286.5 |

*Note*: At `N = 108` (`< 400` atoms), `_find_bonds` uses the pure-NumPy pairwise path (`13.87 ms`) whereas `N >= 400` dispatches to `scipy.spatial.cKDTree`, reducing `864` Cu bonding to `0.92 ms`. `bond_pack` clears `_unified_bond_core_cache` before every timed iteration.

### A2. Disordered MD Snapshot (`02_lips_synthesis_md.extxyz`, 2,679 to 107,160 atoms)

Because `02_lips_synthesis_md.extxyz` has `cell.rank == 0`, super-boxes `2x2x2` and `4x5x2` are constructed via deterministic bounding-box translation (`(max - min) + 3.0 A`) with selective `P-S` table bonding and Wyckoff `site_labels`:

| Tiling | Atoms | P-S Bonds | Convert (ms) | Bonds (ms) | `from_neutral` (ms) | Bond Pack (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 1x1x1 (native) | 2,679 | 2,054 | 10.57 | 2.90 | 12.73 | 0.40 |
| 2x2x2 (bbox) | 21,432 | 16,432 | 72.64 | 20.35 | 70.25 | 2.73 |
| 4x5x2 (bbox) | 107,160 | 82,160 | 465.97 | 101.58 | 329.66 | 10.76 |

### A3. Native Windows OpenGL 3.3 Orbit Drag (`1280x800`, `swapInterval=0`, `glFinish()`)

| Specimen | Atoms | Bonds | Upload (ms) | Drag LOD ON (ms / FPS) | Drag LOD OFF (ms / FPS) |
|---|---:|---:|---:|---|---|
| Cu 1x1x1 | 108 | 450 | 21.7 | 0.89 ms (1,123.6 FPS) | 0.88 ms (1,141.5 FPS) |
| Cu 5x5x5 | 13,500 | 75,690 | 22.0 | 1.12 ms (893.7 FPS) | 0.96 ms (1,042.8 FPS) |
| Cu 6x6x6 | 23,328 | 132,300 | 34.5 | 0.76 ms (1,321.0 FPS) | 1.15 ms (868.1 FPS) |
| Cu 10x10x10 | 108,000 | 626,580 | 220.4 | 0.79 ms (1,265.8 FPS) | 1.15 ms (868.8 FPS) |
| LiPS 1x1x1 | 2,679 | 2,054 | 7.2 | 1.09 ms (916.6 FPS) | 1.21 ms (823.7 FPS) |
| LiPS 4x5x2 | 107,160 | 82,160 | 47.7 | 1.19 ms (842.5 FPS) | 1.10 ms (909.9 FPS) |

### A4. Coordination Polyhedra (`04_perovskite_BaTiO3_2x2x2.cif`)

`1x1x1` (40 atoms, 8 polyhedra): `10.57 ms` | `2x2x2` (320, 64): `94.51 ms` | `3x3x3` (1,080, 216): `278.48 ms` | `4x4x4` (2,560, 512): `674.36 ms` | `6x6x6` (8,640, 1,728): `2,519.61 ms`.

### A5. Pure-NumPy Vectorized Marching Cubes (`extract_isosurface_mesh`)

| Grid | Multi-lobe (ms) | Multi-lobe Tris | Dense Schwarz-P (ms) | Schwarz-P Tris |
|---|---:|---:|---:|---:|
| `120^3` | 44.10 | 27,596 | 106.30 | 213,184 |
| `150^3` | **70.46** | 43,216 | **193.39** | 334,288 |
| `180^3` | 112.22 | 62,436 | 290.99 | 482,272 |
| `240^3` | 250.80 | 111,300 | 727.30 | 859,264 |

End-to-end `04_co_pt111_chgdiff.cube` (`40x36x56`, dual `+/- 0.015` e/Bohr^3, `3,552` tris): `parse = 23.37 ms`, `extract_dual = 4.73 ms`, `total = 28.67 ms`.

---

## Suite B — Warm Cycles Daemon (`--preview-server`) vs. Cold CLI

Composite CO/Pt(111) slab (`66` atoms, `64` Pt polyhedra, `66` MLIP force vectors, dual `+/-` volumetric isosurfaces, `960x720`, `16` Cycles samples, `OPTIX`, strictly matched `mode="final"` bounces/denoising):

| Mode | Latency (ms) | Notes |
|---|---:|---|
| Cold CLI (`python -m atmos_studio.cli render`, `n = 5`) | `3,869.5` (IQR `48.5`) | Fresh Python + Blender boot + scene build + Cycles BVH + PNG |
| Warm Daemon Startup (`--preview-server`) | `2,313.0` | One-time persistent Blender process initialization |
| Warm View 0 (`build + BVH + render`) | `1,141.5` | Initial geometry + Cycles BVH upload |
| Warm Orbits 1–9 (`mode="final"`, `n = 9`) | **`250.6`** (IQR `38.4`) | Camera-orbit BVH reuse (`15.44x` per-orbit speedup vs. Cold CLI) |
| 10-View Total (Warm measured vs. `10 x Cold` extrapolated) | `5,692.0` vs. `38,695.5` | `6.80x` end-to-end 10-view acceleration (`810.3 MB` peak RSS) |

---

## Suite C — Fair External Package Comparison (`960x720`, 10-Orbit Sequence)

All tools start from identical on-disk raw structure files (`.xyz` / `.cube`) and include structure loading, bond/polyhedra/isosurface preprocessing, rendering, and PNG write inside outer subprocess wall-clock timing (`n = 5` cold after 1 warmup; `n = 3` warm 10-orbit subprocesses).

| Scene | ATMOS GL Cold / 10-Orb (ms) | OVITO GL Cold / 10-Orb (ms) | ATMOS Cycles Cold / 10-Orb (ms) | OVITO Tachyon Cold / 10-Orb (ms) | ASE 2D Cold / 10-Orb (ms) |
|---|---:|---:|---:|---:|---:|
| Cu (108) | 3,852 / 5,209 | 1,351 / 2,473 | 4,016 / 6,783 | 1,746 / 6,653 | 2,091 / 9,436 |
| Cu (13,500) | 3,404 / 4,678 | 1,375 / 2,762 | 4,307 / 6,315 | 2,119 / 9,644 | 51,619 / `>180s` |
| Cu (108,000) | 6,600 / 7,587 | 1,564 / 2,715 | 8,395 / 16,204 | 2,592 / 15,416 | `>45s/f` / n/a |
| BaTiO3 (2,560, poly) | 5,033 / 6,506 | 1,525 / 2,668 | 8,124 / 14,185 | 2,771 / 15,199 | 12,376 / 113,457 |
| CO/Pt(111) `Delta-rho` | 4,424 / 5,579 | 1,442 / 2,634 | 4,060 / 8,428 | 1,970 / 9,310 | 2,099 / 7,897 |

### Honest Assessment & Documented Omissions

- **Where OVITO excels**: OVITO's compiled C++ core and single-process Python API win cold subprocess startup (`1.35–1.56 s` vs. `3.40–6.60 s` for Qt/OpenGL init) and 10-orbit raster-to-PNG export (`2.47–2.76 s` vs. `4.68–7.59 s`) across all 5 scenes.
- **Where ATMOS excels**: ATMOS combines strict JSON Schema v1.0 reproducibility (`style.v1` / `view.v1`) and 1:1 OpenGL-Cycles parity (verified separately in `tests/test_viewport_cycles_parity.py`) with GPU OPTIX path tracing whose persistent BVH daemon cuts per-orbit latency `15.44x` (beating CPU Tachyon on 10-orbit totals for `Cu 13.5k`, `BaTiO3`, and `CO/Pt(111)` while matching `Cu 108` and `Cu 108k` despite Blender startup overhead).
- **Where ASE fits**: `ase.visualize.plot.plot_atoms` is convenient for small 2D schematics (`< 300` atoms) without extra dependencies, but lacks 3D polyhedra/isosurface rendering and scales poorly via `matplotlib` `PatchCollection` (`51.6 s` cold at `13.5k`, `>45 s` timeout at `108k`). `ase_povray` is omitted because `povray`/`pvengine` is not installed on `PATH`.
- **`batoms` omission**: `batoms` is not installed in Blender 5.2.3 LTS (`ModuleNotFoundError: No module named 'batoms'`). In an isolated `uv`/Blender 5.2.3 LTS probe of PyPI `batoms==2.4.0.1`, importing `batoms` triggered `pip install` into user site-packages and failed with `ModuleNotFoundError: No module named 'batoms.base'` (`batoms/bspecies.py:3`). No benchmark numbers were fabricated or copied.
