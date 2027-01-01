# ATMOS Studio v0.1.0 Benchmarks

Protocol-driven benchmarks covering internal atomistic/volumetric/OpenGL scalability (**Suite A**), persistent Cycles daemon vs. cold CLI latency (**Suite B**), and cross-package comparison against OVITO and ASE (**Suite C**).

## Benchmark Protocol & Engineering Gates (`benchmarks/protocol.json`)

The benchmark protocol was frozen and SHA-256 hashed prior to the final run (`protocol_locked_utc = 2026-12-08T15:02:00Z`, `protocol_sha256 = 9432b8a192bf...` recorded in `benchmarks/results.json`), with one post-lock runner fix (`6284a49`, handling `peak_py_mb=None` when `tracemalloc` is disabled) preceding the final clean execution (`git_commit = 6284a49`). Note that an earlier exploratory run (`14:50Z`) under a prior draft protocol preceded this lock, and the numerical gates below serve as generous engineering bounds (`2.7–14x` above/below measured hardware throughput on the reference RTX 5070 Ti workstation).

All timed CPU and rendering passes execute with `tracemalloc` disabled; in-process `peak_py_mb` is collected in a separate untimed pass (`memory_pass_separate = true`), and subprocess commit/RSS peaks are tracked via Windows Job Objects (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`).

| Gate Criterion | Threshold | Measured Value | Status |
|---|---|---|---|
| `150^3` Marching Cubes (multi-lobe & dense Schwarz-P) | `<= 500.0 ms` | `54.22 ms` (multi-lobe), `186.34 ms` (Schwarz-P) | **PASS** |
| `23,328` Cu `ViewportScene.from_neutral_dict` | `<= 60.0 ms` | `45.90 ms` (IQR `1.31 ms`) | **PASS** |
| `23,328` Cu unified bond packing (cache-cold) | `<= 25.0 ms` | `13.79 ms` | **PASS** |
| `108,000` Cu native OpenGL orbit drag (Adaptive LOD ON) | `>= 30.0 FPS` | `415.1 FPS` (`2.41 ms/frame`, IQR `0.66 ms`) | **PASS** |
| Warm Cycles daemon per-orbit speedup vs. Cold CLI (`mode="final"`) | `>= 2.0x` | `15.52x` (`256.0 ms` vs. `3,973.6 ms`; `15.06x–15.85x` across `n=3` sessions) | **PASS** |
| Executed renders finite, non-empty, and error-free | `0` failures | `0` failures (`ASE` large-Cu timeouts exempted in `evaluate_kill_criteria`) | **PASS** |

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

- **Run Commit**: `git_commit = 6284a49f9c830a47e7c099b79f8e59594bd4494a`, `git_dirty = False` (checked at end of `run_benchmarks`)
- **OS & Hardware**: Windows 11 (`Windows-10-10.0.26300-SP0`), `AMD Ryzen 7 7800X3D` (8 cores / 16 threads), `31.06 GiB` RAM, `NVIDIA GeForce RTX 5070 Ti` (`3.3.0 NVIDIA 610.88`, `OPTIX`)
- **Software**: Python `3.10.0`, NumPy `2.2.6`, SciPy `1.15.3`, PySide6 `6.12.0`, ASE `3.29.0`, Blender `5.2.3 LTS`, OVITO `3.16.0` (isolated `uv` venv)

---

## Suite A — Internal Scalability (`warmup = 1`, `n = 5` repeats; medians reported)

### A1. Atomistic CPU Pipeline (`examples/fcc_cu_bulk.cif`, 108 to 108,000 atoms)

| Supercell | Atoms | Bonds | Convert (ms) | Bonds (ms) | `from_neutral` (ms, IQR) | Bond Pack (ms) | Peak Py (`from_neutral`, MB) | Cumul. Process Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x1x1 | 108 | 450 | 0.20 | 4.58 | 5.14 (0.64) | 0.08 | 0.12 | 79.9 |
| 2x2x2 | 864 | 4,356 | 0.69 | 0.81 | 1.43 (0.04) | 0.26 | 0.54 | 81.7 |
| 3x3x3 | 2,916 | 15,606 | 2.87 | 4.12 | 4.68 (0.76) | 1.74 | 1.82 | 86.5 |
| 5x5x5 | 13,500 | 75,690 | 8.99 | 19.93 | 23.99 (1.05) | 6.36 | 8.61 | 104.9 |
| 6x6x6 | 23,328 | 132,300 | 14.76 | 37.29 | 45.90 (1.31) | 13.79 | 14.99 | 126.8 |
| 10x10x10 | 108,000 | 626,580 | 89.09 | 176.01 | 213.73 (24.39) | 57.52 | 70.58 | 245.7 |

*Notes*:
- At `N = 108` (`< 400` atoms), `_find_bonds` routes through `_find_bonds_numpy` (`4.58 ms`), whereas `N >= 400` dispatches to `scipy.spatial.cKDTree`, dropping `864` Cu bonding to `0.81 ms`. `bond_pack` clears `_unified_bond_core_cache` before every timed iteration.
- `Peak Py` above is from the `from_neutral` pass (`bond_pack` peaks at `139.25 MB` for `108k` Cu). `Cumul. Process Peak RSS` is the OS high-water mark (`GetProcessMemoryInfo`), which monotonically carries prior peaks across sequential Suite A benchmarks rather than isolating single-call allocation.

### A2. Disordered MD Snapshot (`02_lips_synthesis_md.extxyz`, 2,679 to 107,160 atoms)

Because `02_lips_synthesis_md.extxyz` has `cell.rank == 0`, super-boxes `2x2x2` and `4x5x2` are constructed via deterministic bounding-box translation (`(max - min) + 3.0 A`) with selective `P-S` table bonding and Wyckoff `site_labels`:

| Tiling | Atoms | P-S Bonds | Convert (ms) | Bonds (ms) | `from_neutral` (ms, IQR) | Bond Pack (ms) | Peak Py (`from_neutral`, MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1x1x1 (native) | 2,679 | 2,054 | 1.69 | 2.10 | 4.24 (1.49) | 0.21 | 0.69 |
| 2x2x2 (bbox) | 21,432 | 16,432 | 18.88 | 18.94 | 34.56 (3.26) | 2.33 | 4.75 |
| 4x5x2 (bbox) | 107,160 | 82,160 | 104.16 | 107.93 | 194.16 (33.11) | 11.01 | 23.71 |

### A3. Native Windows OpenGL 3.3 Orbit Drag (`1280x800`, `swapInterval=0`, `glFinish()`)

| Specimen | Atoms | Bonds | Upload (ms) | LOD Active? | Drag LOD ON (ms / FPS) | Drag LOD OFF (ms / FPS) |
|---|---:|---:|---:|---|---|---|
| Cu 1x1x1 | 108 | 450 | 21.2 | No | 0.86 ms (1,165.5 FPS) | 0.82 ms (1,216.5 FPS) |
| Cu 2x2x2 | 864 | 4,356 | 6.7 | No | 2.00 ms (499.5 FPS) | 2.12 ms (471.7 FPS) |
| Cu 3x3x3 | 2,916 | 15,606 | 9.3 | No | 1.14 ms (875.7 FPS) | 1.51 ms (663.1 FPS) |
| Cu 5x5x5 | 13,500 | 75,690 | 26.8 | No | 2.18 ms (458.9 FPS) | 1.38 ms (724.6 FPS) |
| Cu 6x6x6 | 23,328 | 132,300 | 33.6 | **Yes** | 0.69 ms (1,440.9 FPS) | 1.00 ms (997.0 FPS) |
| Cu 10x10x10 | 108,000 | 626,580 | 172.0 | **Yes** | 2.41 ms (415.1 FPS) | 2.42 ms (412.5 FPS) |
| LiPS 1x1x1 | 2,679 | 2,054 | 10.9 | No | 1.13 ms (884.2 FPS) | 2.46 ms (406.7 FPS) |
| LiPS 2x2x2 | 21,432 | 16,432 | 14.4 | No | 2.75 ms (364.3 FPS) | 2.35 ms (425.0 FPS) |
| LiPS 4x5x2 | 107,160 | 82,160 | 46.3 | **Yes** | 1.17 ms (856.9 FPS) | 1.10 ms (910.8 FPS) |

*Note*: Adaptive Drag LOD activates (`drag_lod_active = True`) in 3 of 9 rows (`Cu 23k`, `Cu 108k`, `LiPS 107k`); the remaining 6 rows execute identical code paths in `LOD ON` and `LOD OFF`. On desktop `RTX 5070 Ti`, per-frame `glFinish()` wall-clock (`0.69–2.75 ms`) is bounded by Qt/driver submission rather than fragment fill. Auxiliary `GL_TIME_ELAPSED` queries (`gpu_timer_median_ms`, e.g. `0.231 ms` LOD ON vs `0.459 ms` LOD OFF at `Cu 108k`) were also recorded, but are not relied upon as primary metrics because the query wraps `QOpenGLWidget.repaint()` rather than isolated GPU draw calls (`0.137–1.531 ms` non-monotonically across rows).

### A4. Coordination Polyhedra (`04_perovskite_BaTiO3_2x2x2.cif`)

`1x1x1` (40 atoms, 8 polyhedra): `4.80 ms` | `2x2x2` (320, 64): `23.05 ms` | `3x3x3` (1,080, 216): `107.08 ms` | `4x4x4` (2,560, 512): `249.31 ms` (IQR `97.4 ms`, bimodal runs `~210` and `~307 ms`) | `6x6x6` (8,640, 1,728): `708.00 ms`.

### A5. Pure-NumPy Vectorized Marching Cubes (`extract_isosurface_mesh`)

| Grid | Multi-lobe (ms) | Multi-lobe Tris | Dense Schwarz-P (ms) | Schwarz-P Tris |
|---|---:|---:|---:|---:|
| `120^3` | 44.08 | 27,596 | 137.51 | 213,184 |
| `150^3` | **54.22** | 43,216 | **186.34** | 334,288 |
| `180^3` | 102.74 | 62,436 | 266.64 | 482,272 |
| `240^3` | 240.28 | 111,300 | 665.97 | 859,264 |

End-to-end `04_co_pt111_chgdiff.cube` (`40x36x56`, dual `+/- 0.015` e/Bohr^3, `3,552` tris): `total = 23.06 ms` (IQR `1.33 ms`). Stage-only medians measured in separate passes were `parse = 24.06 ms` (IQR `0.91 ms`) and `extract_dual = 3.93 ms` (IQR `0.27 ms`); because each timing is an independent 5-repeat median, `total` is non-additive with the isolated stage medians.

---

## Suite B — Warm Cycles Daemon (`--preview-server`) vs. Cold CLI

Composite CO/Pt(111) slab (`66` atoms, `64` Pt polyhedra, `66` MLIP force vectors, dual `+/-` volumetric isosurfaces, `960x720`, `16` Cycles samples, `OPTIX`, strictly matched `mode="final"` bounces/denoising):

| Mode | Latency (ms) | Memory (Python RSS / Job Commit) | Notes |
|---|---:|---:|---|
| Cold CLI (`python -m atmos_studio.cli render`, `n = 5`) | `3,973.6` (IQR `179.6`) | `48.6 MB` / `3,468.3 MB` | Fresh Python + Blender boot + scene build + Cycles BVH + PNG |
| Warm Daemon Startup (`n = 3` sessions) | `2,084.9` (IQR `80.2`) | — | One-time persistent Blender process initialization |
| Warm View 0 (`build + BVH + render`, `n = 3`) | `1,235.3` (IQR `102.6`) | — | Initial geometry + Cycles BVH upload |
| Warm Orbits 1–9 (`mode="final"`, `n = 27` views / `3` sessions) | **`256.0`** (IQR `67.4`) | — | Per-session medians: `263.8`, `260.7`, `250.7 ms` (`15.06x–15.85x`; pooled `15.52x`) |
| 10-View Total (In-daemon / Outer subprocess vs. `10 x Cold`) | `5,964.4` / `7,244.1` vs. `39,736.4` | `71.6 MB` / `3,747.9 MB` | `6.66x` in-daemon speedup; **`5.49x`** full outer-subprocess speedup |

*Note*: The `95%` bootstrap CI `[13.82, 16.78]` stored in `results.json` resamples the `27` pooled orbit frames and `5` cold CLI runs as independent observations; because frames within each session share a daemon state, the session-level `n = 3` range (`15.06x–15.85x`) is the conservative summary.

---

## Suite C — External Package Comparison (`960x720`, Cold 1-Frame vs. Warm 10-Orbit)

All tools start from identical on-disk raw structure files (`.xyz` / `.cube`) and include structure loading, applicable preprocessing, rendering, and PNG write inside **outer subprocess wall-clock timing**. Note the exact scope asymmetry between columns: **Cold** renders a single frame (`orbit_cameras[0]`, `n = 5` repeats after 1 warmup), whereas **10-Orb** executes all 10 camera-orbit views sequentially inside one persistent process (`n = 3` subprocess repeats unless footnoted).

| Scene | ATMOS GL Cold 1f / Warm 10-Orb (ms) | OVITO GL Cold 1f / Warm 10-Orb (ms) | ATMOS Cycles Cold 1f / Warm 10-Orb (ms) | OVITO Tachyon Cold 1f / Warm 10-Orb (ms) | ASE 2D Cold 1f / Warm 10-Orb (ms) |
|---|---:|---:|---:|---:|---:|
| Cu (108) | 2,692 / 3,996 | 1,201 / 3,104 | 3,885 / 6,153 | 1,855 / 6,250 | 1,479 / 4,384 |
| Cu (13,500) | 2,895 / 4,003 | 1,187 / 2,603 | 4,474 / 7,060 | 1,905 / 10,094 | 21,797 / `>180s`<sup>1</sup> |
| Cu (108,000) | 3,085 / 4,547 | 1,429 / 2,570 | 6,289 / 11,108 | 2,351 / 13,463 | `>45s/f`<sup>1</sup> / n/a |
| BaTiO3 (2,560, poly) | 2,551 / 3,692 | 1,062 / 2,047 | 5,539 / 9,374 | 1,859 / 9,621 | 4,348 / 33,516<sup>2</sup> |
| CO/Pt(111) `Delta-rho` | 2,318 / 3,165 | 1,069 / 1,924 | 2,944 / 5,202 | 1,459 / 5,898 | 1,314 / 3,362<sup>2</sup> |

<sup>1</sup> ASE `plot_atoms` uses reduced protocol caps on large Cu supercells: `cu_13500` warm (`warm_repeats = 1`) exceeded the `180 s` 10-orbit cap; `cu_108000` cold (`repeats = 1, global_warmup = 0`) exceeded the `45 s` cold cap (vs. `120 s` for other tools). Both ASE timeouts are explicitly exempted in `evaluate_kill_criteria`.
<sup>2</sup> ASE `plot_atoms` renders 2D atomic projections only and omits bonds across all scenes as well as 3D coordination polyhedra and volumetric isosurfaces on `BaTiO3` and `CO/Pt(111)`.

- **Peak Subprocess Memory (Windows Job Object Commit / Host RSS)**: `atmos_opengl` `1,232–1,267 MB` commit (`245–287 MB` RSS), `ovito_opengl` `925–1,260 MB` commit (`255–272 MB` RSS), `atmos_cycles` `3,403–4,762 MB` commit (`50–149 MB` Python RSS; Cycles runs in Blender child), `ovito_tachyon` `807–946 MB` commit (`158–286 MB` RSS), `ase_matplotlib` `1,110–1,267 MB` commit (`136–291 MB` RSS). Dedicated GPU VRAM allocation is not captured by Windows Job Object commit.
- **Declarative Compactness (`CO/Pt(111)`)**: ATMOS uses schema-validated `style.v1.json` (`169` JSON lines) + `view.v1.json` (`18` JSON lines) encoding full PBR materials, 3-point lighting, DoF, camera, and dual isosurfaces; OVITO uses `11` Python LOC (default lighting/materials); ASE uses `8` Python LOC (2D atoms only).

### Honest Assessment, Limitations & Documented Omissions

- **Where OVITO excels**:
  - **Single-frame ray tracing**: `OVITO Tachyon (CPU)` renders a single cold frame **2.0–3.0x faster** than `ATMOS Cycles` across all 5 scenes (`1.46–2.35 s` vs. `2.94–6.29 s`).
  - **OpenGL startup & 10-orbit raster totals**: `OVITO OpenGL` completes cold 1-frame renders (`1.06–1.43 s` vs. `2.32–3.09 s`) and 10-orbit raster sequences (`1.92–3.10 s` vs. `3.17–4.55 s`) faster than `ATMOS GL` across all 5 scenes. Decomposing setup+view-0 from orbit views 1–9 shows this gap comes from setup/initialization (`0.34–0.50 s` for OVITO vs. `1.46–2.15 s` for ATMOS), whereas ATMOS OpenGL's per-orbit render median (`49.2–92.1 ms`) is faster than OVITO OpenGL (`54.0–115.5 ms`) in 4 of 5 scenes (`Cu 108`, `Cu 13.5k`, `Cu 108k` [`70.3` vs `93.7 ms`], `CO/Pt(111)`).
- **Where ATMOS excels**:
  - **Multi-view GPU ray tracing**: Persistent Blender BVH reuse (`133–448 ms` per orbit across Suite C scenes) yields faster 10-orbit ray-traced totals than CPU Tachyon on `Cu 13.5k` (`1.43x`: `7,060` vs. `10,094 ms`), `Cu 108k` (`1.21x`: `11,108` vs. `13,463 ms`), and `CO/Pt(111)` (`1.13x`: `5,202` vs. `5,898 ms`), and statistical ties within IQR (`n = 3`) on `Cu 108` (`6,153` vs. `6,250 ms`) and `BaTiO3` (`9,374` vs. `9,621 ms`).
  - **Reproducible schema & GL-Cycles parity**: Declarative `style.v1` / `view.v1` JSON contracts with OpenGL-to-Cycles camera/lighting parity verified separately in `tests/test_viewport_cycles_parity.py`.
- **Scene Content, Hardware & Image-Quality Caveats**:
  - Suite C compares GPU-accelerated Cycles (`OPTIX` on `RTX 5070 Ti`, 16 samples + OIDN denoising) against CPU-only OVITO `TachyonRenderer` (`Ryzen 7 7800X3D`, default antialiasing and ambient occlusion). On CPU-only hosts without OPTIX, ATMOS Cycles runtimes will be substantially higher.
  - On `Cu` scenes (`108`, `13.5k`, `108k`), ATMOS (`styles/default.json`) constructs and renders bonds (up to `626,580` bonds at `108k`), whereas OVITO's `cu` runner and ASE `plot_atoms` draw atoms without bonds (`suite_c_runners.py`).
  - `verify_png_render()` verifies PNG integrity, exact resolution, non-zero pixel variance, and non-background coverage (`non_bg_frac`), NOT pixel-by-pixel or perceptual quality equivalence across engines.
- **ASE & `ase_povray`**: `ase.visualize.plot.plot_atoms` is convenient for small 2D schematics (`< 300` atoms) without extra dependencies, but omits bonds/3D polyhedra/isosurfaces and scales slowly via `matplotlib` `PatchCollection` (`21.8 s` cold at `13.5k`, `>45 s` timeout at `108k`). `ase_povray` is omitted because `povray`/`pvengine` is not installed on `PATH`.
- **`batoms` omission**: `batoms` is not installed in Blender 5.2.3 LTS (`ModuleNotFoundError: No module named 'batoms'`). In an isolated `uv`/Blender 5.2.3 LTS probe of PyPI `batoms==2.4.0.1`, importing `batoms` triggered `pip install` into user site-packages and failed with `ModuleNotFoundError: No module named 'batoms.base'` (`batoms/bspecies.py:3`).
