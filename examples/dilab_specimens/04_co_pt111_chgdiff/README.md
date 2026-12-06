# 04 — CO / Pt(111) Differential Charge Density (Δρ)

Showcase specimen pairing a 38-atom `(3×3)` 4-layer `Pt(111)` slab + atop/bridge `CO` adsorbate with a compact `(32×32×64)` Gaussian `.cube` differential charge density grid.

## Highlights
- Dual `+/-` volumetric isosurfaces (`isovalue = ±0.015`, `#2B8C9E` teal accumulation / `#A63A50` burgundy depletion, two-sided translucent with `Transparent Shadow`)
- Surface-split bicolor bonds (`bicolor_split: "surface"`) and metallic Pt / glossy adsorbate materials
- Perspective camera (`PERSP`, `side-oblique`) with depth-of-field focused on the `CO` adsorbate (`f/4.0`)

## Quick Reproduce

### Option A — Desktop GUI
```bash
atmos gui 04_co_pt111_chgdiff.cube
```

### Option B — Headless CLI
```bash
atmos validate --strict 04_co_pt111_chgdiff.style.json 04_co_pt111_chgdiff.view.json
atmos render 04_co_pt111_chgdiff.cube --style 04_co_pt111_chgdiff.style.json --view 04_co_pt111_chgdiff.view.json -o co_pt111_chgdiff.png
```
