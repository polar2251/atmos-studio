# ATMOS Architecture, Parity & Benchmark Summary

## 1. Modular Package Architecture

ATMOS separates dependency-light scene math and validation from ASE I/O, desktop Qt/OpenGL, and Blender's embedded Python runtime:

```text
  Structures (.cif, POSCAR, .xyz, LAMMPS) + Grids (.cube, CHGCAR, LOCPOT, ELFCAR)
                                   │
                                   ▼
                 atmos_studio/convert.py  (ASE + grids -> Neutral JSON v1.0)
                                   │
           ┌───────────────────────┴───────────────────────┐
           ▼                                               ▼
atmos_studio/core/schema.py                     atmos_studio/core/
  style.v1 / view.v1 strict validation            vectors.py, isosurface.py (Pure NumPy)
  project.py (lossless .atmos.json)               measurements.py, frame_store.py
                                                  preview_worker.py, relax_worker.py (--daemon)
           └───────────────────────┬───────────────────────┘
                                   │
           ┌───────────────────────┴───────────────────────┐
           ▼                                               ▼
Interactive Viewport (PySide6 + OpenGL 3.3/4.1) Blender Cycles Engine
  viewport3d.py (LUTs, cKDTree bonds, vectors)    scene_builder.py (Geometry Nodes + --preview-server)
  qt_gui/gl_viewport.py (MSAA, WBOIT, Drag LOD)   Principled BSDF + AgX + Transparent Shadow
  qt_gui/window.py + 17 Mixin Controllers         atmos_studio/addon/atmos_studio/ (Blender N-panel)
```

### Key Design Properties
- **Blender Python Independence**: `scene_builder.py`, `core/schema.py`, `core/vectors.py`, and `core/isosurface.py` depend strictly on Python stdlib and NumPy, allowing Blender 4.x/5.x embedded Python (which lacks `ase`, `PySide6`, and `scikit-image`) to load neutral JSON scenes, build vector arrows, and extract Marching Cubes meshes natively. `scene_builder.py` instances bonds and vector arrows via **Blender Geometry Nodes** (reducing 48k-atom scenes to `<= 12` Blender objects).
- **17-Mixin Desktop Controller (`atmos_studio/qt_gui/`)**: `AtomicStudioQtWindow` (`window.py`) composes 17 mixins (`UiBuildersMixin`, `SceneControllerMixin`, `RenderControllerMixin`, `AgentControllerMixin`, `StateHistoryMixin`, `SpatialUxMixin`, `DataDrawerControllerMixin`, `ProjectControllerMixin`, `EditingControllerMixin`, `DocumentTabsMixin`, `AgentEditGateMixin`, `CrystallographyControllerMixin`, `VolumetricAnalysisControllerMixin`, `CompareControllerMixin`, `AgentSplitControllerMixin`, `MolBuilderControllerMixin`, `AnalysisControllerMixin`) over `QMainWindow`. Inspector tabs follow `View | Layer 1..4 | +` (`MAX_LAYER_TABS = 4`, `12`-card self-contained `TOOL_CATALOG` with `LEGACY_TOOL_KEY_ALIASES` for 27 legacy keys and `overflow_ids` preservation), cold-start QSS caching avoids redundant re-polish (`~1.09 s` startup), and Studio Agent runs in an owned `StudioAgentWindow(self)` (dark titlebar, `Auto-Director` OFF by default, per-tab `AgentSessionState` isolation, sandboxed `claude -p`). Per-document selection bridge writes `~/.atmos/bridge/<doc_id>.json` primary (watched via `QFileSystemWatcher`, fallback `~/.atmos/spatial_selection.json`).
- **60 Hz Interactive OpenGL 3.3 / 4.1 Pipeline**:
  - `ViewportScene.from_neutral_dict` caches element/site LUTs (`atom_rgb_f32`), `measurements.py` uses surface-connected adsorbate filtering + `scipy.spatial.cKDTree` (`< 50 ms`), and `FrameStore` streams multi-frame trajectories (`np.fromstring` fast LAMMPS block parsing + scrub throttling).
  - `AtomicGLViewport` enforces `4x MSAA` (`QSurfaceFormat`), uses granular `mark_dirty(atoms, bonds, lines, poly, glows)` VBO sub-data uploads (`1.25x` capacity growth), replaces CPU translucent depth sorting with **WBOIT** (GL 4.1 MRT / GL 3.3 2-subpass with clean offscreen fallback), couples `UX-3` 2D plot playheads (`< 0.5 ms`), streams `A2` trajectory/360° turntable animations without temp PNGs, and enables **Adaptive Drag LOD** above `20,000` atoms & `50,000` bonds.
- **Persistent Workers & Fast IPC**:
  - Warm Cycles `--preview-server` (`core/preview_worker.py`) validates `seq` completion tokens, resets `ORTHO` camera type cleanly on preset requests, and receives compact RGB/revision digest keys (`< 0.5 ms`, replacing per-drag `deepcopy` + JSON serialization); CPU-only hosts default `Auto-Preview` to **OFF** (`>= 8 spp` when enabled).
  - Warm `relax_worker --daemon` keeps MACE/EMT calculators resident across requests keyed by model/checkpoint metadata, with serialized pipe locking, cancel/timeout respawn, and shutdown cleanup.
- **Pure-NumPy Vectorized Marching Cubes (`core/isosurface.py`)**:
  - Implements the 256-entry Lorensen–Cline triangulation table, linear edge interpolation, vertex normal averaging, `2048`-line chunked VASP grid parsing, and explicit `unit_scaling` (`BOHR_TO_ANGSTROM**3` `.cube` vs `rho(r) = data / V_cell` for VASP `CHGCAR`).

---

## 2. Quantitative OpenGL–Cycles Geometric Parity

`tests/test_viewport_cycles_parity.py` compares live `AtomicGLViewport.grabFramebuffer()` outputs against headless Blender Cycles renders across **17 geometry, camera, and specimen cases** (atoms, bonds, unit cells, `ORTHO`/`PERSP` portrait & landscape `VERTICAL` sensor-fit aspect ratios, coordination polyhedra with and without atoms, 3D force vectors, dual volumetric isosurfaces, near-clipping, `04_co_pt111_chgdiff` DoF, and `05_co_pt111_mlip_forces`).

All **17/17** cases pass on native Windows OpenGL + Blender 5.2.3 LTS:
- **Silhouette IoU**: `0.9732 – 1.0000` (gate `>= 0.97`).
- **Centroid Error**: `0.00 – 0.40 px` (gate `<= 1.5 px`).

---

## 3. Verified PR-6 Benchmark Summary (`benchmarks/results/benchmark_summary.json`)

Measured under a pre-locked protocol (`protocol_sha256: 9432b8a1...`, `git_commit: 6284a49`) on Windows 11 (`AMD Ryzen 7 7800X3D`, `31.06 GiB` RAM, `NVIDIA GeForce RTX 5070 Ti`, Python `3.10.0`, NumPy `2.2.6`, SciPy `1.15.3`, PySide6 `6.12.0`, ASE `3.29.0`, Blender `5.2.3 LTS` `OPTIX`, and comparative baseline tools in an isolated `uv` environment). All **6/6 Kill Criteria** passed:

- **Atomistic CPU Scaling (`FCC Cu`, medians)**:
  - `108` atoms (`450` bonds): `convert = 0.20 ms`, `from_neutral = 5.14 ms`, `bond_pack = 0.08 ms`
  - `23,328` atoms (`132,300` bonds): `convert = 14.76 ms`, `from_neutral = 45.90 ms` (gate `<= 60 ms`), `bond_pack = 13.79 ms` (gate `<= 25 ms`)
  - `108,000` atoms (`626,580` bonds): `convert = 89.09 ms`, `from_neutral = 213.73 ms`, `bond_pack = 57.53 ms`
- **Native OpenGL 3.3 Orbit Drag (`1280×800`, `glFinish()`)**:
  - `108,000`-atom Cu (`626,580` bonds): **`415.1 FPS`** (`2.41 ms/frame`, gate `>= 30 FPS`) with Adaptive Drag LOD ON (`412.5 FPS` with LOD OFF).
  - `107,160`-atom disordered Li–P–S MD (`82,160` bonds): **`856.9 FPS`** (`1.17 ms/frame`).
- **Pure-NumPy Marching Cubes (`extract_isosurface_mesh`)**:
  - `150³` grid (`3.375M` voxels): **`54.22 ms`** (multi-lobe, `43,216` tris) and **`186.35 ms`** (dense Schwarz-P, `334,288` tris), well under the `500 ms` gate.
  - `240³` grid (`13.824M` voxels): `240.28 ms` (multi-lobe) / `665.97 ms` (Schwarz-P).
- **Warm Cycles Daemon vs. Cold CLI (`CO/Pt(111)` composite: atoms + 64 polyhedra + 66 vectors + 2 isosurfaces, `960×720`, `16` samples, `OPTIX`, `mode="final"`)**:
  - Cold CLI median: **`3,973.6 ms`**.
  - Warm daemon Orbits 1–9 median (`n = 27`): **`256.0 ms`** (**`15.52×` per-orbit speedup**; `5.49×` outer subprocess 10-view total speedup including daemon startup).
- **Cross-Package Comparison (`960×720`, outer subprocess wall-clock)**:
  - ATMOS OpenGL per-orbit medians (`49.23 – 92.07 ms`) outperformed the comparative OpenGL baseline (`53.97 – 115.47 ms`) in 4 of 5 benchmark scenes, while ATMOS Cycles (`132.59 – 448.36 ms`, GPU `OPTIX`) outperformed the comparative CPU raytracer baseline (`444.39 – 1,184.78 ms`) on 10-orbit totals for `Cu 13.5k` (`1.43×`), `Cu 108k` (`1.21×`), and `CO/Pt(111)` (`1.13×`). Full baseline details and environment versions are recorded in `benchmarks/results/benchmark_summary.json` (packages incompatible with Blender `5.2.3 LTS` or absent from `PATH` are recorded as unavailable without extrapolation).
