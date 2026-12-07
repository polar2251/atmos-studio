# 05 — CO / Pt(111) MLIP Relaxation Force Vectors

Showcase specimen of a 66-atom flat orthogonal `(4×4)` `CO/Pt(111)` relaxation geometry with extended XYZ (`extxyz`) per-atom MLIP force vectors (`eV/Å`).

## Highlights
- 3D vector field arrows mapped with the `teal_burgundy` academic colormap (`normalization: "max"`, `anchor: "tail"`, `min_norm: 0.02`)
- Physically realistic relaxation forces: larger vectors on `CO` and central atop `Pt`, symmetric radial relaxation on surrounding top-layer `Pt`, subtle third-layer forces, and zero vectors on frozen bottom two layers
- Surface-split bicolor bonds and orthographic `side-oblique` framing

## Quick Reproduce

### Option A — Desktop GUI
```bash
atmos gui 05_co_pt111_mlip_forces.extxyz
```

### Option B — Headless CLI
```bash
atmos validate --strict 05_co_pt111_mlip_forces.style.json 05_co_pt111_mlip_forces.view.json
atmos render 05_co_pt111_mlip_forces.extxyz --style 05_co_pt111_mlip_forces.style.json --view 05_co_pt111_mlip_forces.view.json -o co_pt111_mlip_forces.png
```
