# DI Lab @ PNU — Reproducible ATMOS Specimen Packs

Deterministic **ATMOS** (`atmos-studio`, `v0.1+`) Cycles visualizations rendered from raw atomic coordinates reported in Data Intelligence Lab materials studies (featured on https://dilab-pnu.github.io/).

| Pack | Structure | Style Features | Literature Coordinate Source |
|---|---|---|---|
| `01_li2mno3_c2m` | `01_li2mno3_c2m.extxyz` (+ `01_li2mno3_unitcell.cif`) | Wyckoff `site_colors`, beveled `MnO6` polyhedra + edges, grazing rim strips, `PERSP` DoF | Son et al., *Chem. Mater.* **2024**, *36*, 11065–11074 |
| `02_lips_synthesis_md` | `02_lips_synthesis_md.extxyz` | Site labels (`Li`, `S_cryst`, `S_melt`, `P`), selective `P-S` bonds, `PERSP` DoF | Park & Kang, *Chem. Eng. J.* **2026**, *549*, 183130 |
| `03_con4_graphene_sac` | `03_con4_graphene_sac.extxyz` | Co emitter + radial glow underlay, `bicolor_split: "surface"`, `pair_radii`, `MetalPinSpot` | Yang et al., *Nanoscale* **2026**, *18*, 8720–8730 |
| `04_co_pt111_chgdiff` | `04_co_pt111_chgdiff.cube` | `(40×36×56)` differential charge density `Δρ(r)` dual `+/-` translucent isosurfaces, `PERSP` DoF | Showcase `CO/Pt(111)` specimen |
| `05_co_pt111_mlip_forces` | `05_co_pt111_mlip_forces.extxyz` | 3D MLIP relaxation force vectors (`teal_burgundy`), frozen bottom slab layers | Showcase `CO/Pt(111)` specimen |

## Render Any Pack
1. Install ATMOS: `pip install git+https://github.com/polar2251/atmos-studio.git` (or `pip install git+https://github.com/dilab-pnu/atmos.git`)
2. Open the Desktop GUI (`atmos gui`) and drag any `.extxyz` file onto the window (companion `.style.json` & `.view.json` are detected automatically), **or** run headless CLI:
   ```bash
   atmos render 01_li2mno3_c2m/01_li2mno3_c2m.extxyz --style 01_li2mno3_c2m/01_li2mno3_c2m.style.json --view 01_li2mno3_c2m/01_li2mno3_c2m.view.json --no-cell -o li2mno3_c2m.png
   ```
