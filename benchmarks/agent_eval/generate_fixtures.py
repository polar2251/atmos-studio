"""Deterministic fixture generator for the ATMOS Agentic Visual-Loop Benchmark (Track A & Track B).

Generates 12 Track A structures (8 seeded physical defects + 4 clean controls) using
strictly opaque filenames (``case_01.json`` .. ``case_12.json``) to prevent any label
leakage, and 4 Track B publication figure tasks from bundled repository examples.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atmos_studio.convert import convert_file
from atmos_studio.core.diagnostics import diagnose_structure

EXAMPLES_DIR = REPO_ROOT / "examples"


def _load_neutral(path: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="atmos_agent_fix_") as td:
        return convert_file(path, Path(td) / "s.json")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _filter_per_atom_arrays(neutral: dict[str, Any], keep_indices: list[int]) -> None:
    """Keep all per-atom auxiliary arrays synchronized after atom removal."""
    n_orig = len(neutral.get("symbols", []))
    for key in ("site_labels", "alphas", "colors", "radii", "forces", "magmoms"):
        val = neutral.get(key)
        if isinstance(val, list) and len(val) == n_orig:
            neutral[key] = [val[i] for i in keep_indices]
    vecs = neutral.get("vectors")
    if isinstance(vecs, dict):
        for vk, vv in list(vecs.items()):
            if isinstance(vv, list) and len(vv) == n_orig:
                vecs[vk] = [vv[i] for i in keep_indices]


def _append_per_atom_defaults(neutral: dict[str, Any]) -> None:
    """Append neutral defaults to per-atom arrays after adding one atom."""
    n_prev = len(neutral.get("symbols", [])) - 1
    for key, default_val in (("site_labels", ""), ("alphas", 1.0), ("forces", [0.0, 0.0, 0.0]), ("magmoms", [0.0, 0.0, 0.0])):
        val = neutral.get(key)
        if isinstance(val, list) and len(val) == n_prev:
            val.append(default_val)
    vecs = neutral.get("vectors")
    if isinstance(vecs, dict):
        for vk, vv in list(vecs.items()):
            if isinstance(vv, list) and len(vv) == n_prev:
                vv.append([0.0, 0.0, 0.0])


def generate_all_fixtures(out_dir: Path) -> dict[str, Any]:
    """Generate deterministic Track A (12 opaque cases) and Track B (4) fixtures into ``out_dir``."""
    out_dir = Path(out_dir).expanduser().resolve()
    track_a_dir = out_dir / "track_a"
    track_a_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale named files from earlier runs
    for old_f in track_a_dir.glob("a*.json"):
        old_f.unlink(missing_ok=True)

    track_a: list[dict[str, Any]] = []

    def _add_a(
        case_num: int,
        label_slug: str,
        neutral: dict[str, Any],
        expected_codes: list[str],
        category: str,
        description: str,
    ) -> None:
        opaque_id = f"case_{case_num:02d}"
        fpath = track_a_dir / f"{opaque_id}.json"
        _write_json(fpath, neutral)
        # Cross-check that our independent deterministic diagnostics agrees with construction
        diag = diagnose_structure(neutral)
        got_codes = sorted({str(it["code"]) for it in diag.get("issues", [])})
        exp_sorted = sorted(expected_codes)
        if got_codes != exp_sorted:
            raise AssertionError(
                f"Fixture {opaque_id} ({label_slug}) mismatch: expected {exp_sorted}, got {got_codes} ({diag['issues']})"
            )
        track_a.append(
            {
                "id": opaque_id,
                "label_slug": label_slug,
                "path": str(fpath.relative_to(REPO_ROOT).as_posix()) if fpath.is_relative_to(REPO_ROOT) else str(fpath),
                "category": category,
                "is_defective": bool(expected_codes),
                "expected_codes": exp_sorted,
                "description": description,
                "n_atoms": len(neutral.get("symbols", [])),
                "system_class": diag["system_class"],
            }
        )

    # Case 01: Guaranteed PBC-only boundary clash (0.81 A across periodic x boundary; disappears if pbc=False)
    n1 = _load_neutral(EXAMPLES_DIR / "co_on_pt111.vasp")
    pos1 = np.asarray(n1["positions"], dtype=np.float64)
    cell1 = np.asarray(n1["cell"], dtype=np.float64)
    # Shift all atoms by small dx so atom 0 sits 0.30 A inside the x=0 face, then place atom 1 at x=Lx-0.51 A
    inv1 = np.linalg.inv(cell1)
    frac1 = np.mod(pos1 @ inv1, 1.0)
    # Shift frac x so atom 0 is at frac_x = 0.02 (~0.27 A from x=0 face)
    shift_fx = 0.02 - float(frac1[0, 0])
    frac1[:, 0] = np.mod(frac1[:, 0] + shift_fx, 1.0)
    pos1 = frac1 @ cell1
    # Place atom 1 at atom 0 + cell[0] - [0.81, 0, 0] (lies near opposite x=Lx face, raw dist > 10 A, MIC = 0.81 A)
    p1_target = pos1[0] + cell1[0] - np.array([0.81, 0.0, 0.0])
    pos1[1] = p1_target
    n1["positions"] = pos1.tolist()
    # Assert clash disappears when PBC is disabled (proves genuine across-PBC defect!)
    n1_nopbc = dict(n1, pbc=[False, False, False])
    if any(it["code"] == "CLASH" for it in diagnose_structure(n1_nopbc)["issues"]):
        raise AssertionError("case_01 failed PBC-only clash verification (clashed even with pbc=False)")
    _add_a(1, "pbc_clash", n1, ["CLASH"], "defect", "Pt(111)+CO slab with 0.81 A clash strictly across periodic boundary")

    # Case 02: Clean control #1 (interleaved so order never reveals label)
    _add_a(2, "clean_batio3", _load_neutral(EXAMPLES_DIR / "04_perovskite_BaTiO3_2x2x2.cif"), [], "clean_control", "Clean BaTiO3 perovskite crystal control")

    # Case 03: Thin slab vacuum (6.2 A < 10 A along periodic c, slab cleanly centered inside [0, c))
    n3 = _load_neutral(EXAMPLES_DIR / "co_on_pt111.vasp")
    pos3 = np.asarray(n3["positions"], dtype=np.float64)
    z_min3 = float(np.min(pos3[:, 2]))
    z_span3 = float(np.max(pos3[:, 2]) - z_min3)
    pos3[:, 2] = pos3[:, 2] - z_min3 + 2.0
    cell3 = np.asarray(n3["cell"], dtype=np.float64)
    cell3[2] = np.array([0.0, 0.0, z_span3 + 6.2])
    n3["positions"] = pos3.tolist()
    n3["cell"] = cell3.tolist()
    _add_a(3, "thin_vacuum", n3, ["VACUUM_THIN"], "defect", "Pt(111)+CO slab with compressed 6.2 A c-axis vacuum")

    # Case 04: Intra-cell clash in oxide crystal (BaTiO3 with O overlapping Ti at 0.85 A)
    n4 = _load_neutral(EXAMPLES_DIR / "04_perovskite_BaTiO3_2x2x2.cif")
    pos4 = np.asarray(n4["positions"], dtype=np.float64)
    syms4 = n4["symbols"]
    ti_i = syms4.index("Ti")
    o_i = syms4.index("O")
    pos4[o_i] = pos4[ti_i] + np.array([0.85, 0.0, 0.0])
    n4["positions"] = pos4.tolist()
    _add_a(4, "intracell_clash", n4, ["CLASH"], "defect", "BaTiO3 crystal with 0.85 A intra-cell Ti-O overlap")

    # Case 05: Clean control #2
    _add_a(5, "clean_co_pt111", _load_neutral(EXAMPLES_DIR / "co_on_pt111.vasp"), [], "clean_control", "Clean CO/Pt(111) slab adsorbate control")

    # Case 06: Buried adsorbate (C placed in interior Pt vacancy pocket -> pure ADSORBATE_BURIED, zero clashes)
    n6 = _load_neutral(EXAMPLES_DIR / "co_on_pt111.vasp")
    pos6 = np.asarray(n6["positions"], dtype=np.float64)
    syms6 = n6["symbols"]
    pt_idx6 = [i for i, s in enumerate(syms6) if s == "Pt"]
    pt_zs = np.array([pos6[i, 2] for i in pt_idx6])
    z_mid = 0.5 * (float(np.min(pt_zs)) + float(np.max(pt_zs)))
    mid_pt = min(pt_idx6, key=lambda i: abs(pos6[i, 2] - z_mid))
    hole_xyz = pos6[mid_pt].copy()
    o_idx6 = syms6.index("O")
    keep6 = [i for i in range(len(syms6)) if i not in (mid_pt, o_idx6)]
    _filter_per_atom_arrays(n6, keep6)
    n6["symbols"] = [syms6[i] for i in keep6]
    new_pos6 = pos6[keep6].copy()
    c_new = n6["symbols"].index("C")
    new_pos6[c_new] = hole_xyz
    n6["positions"] = new_pos6.tolist()
    _add_a(6, "buried_adsorbate", n6, ["ADSORBATE_BURIED"], "defect", "Carbon adsorbate buried inside Pt(111) subsurface layer")

    # Case 07: Floating stray atom (O atom 5.2 A above CH3OH/Cu(111))
    n7 = _load_neutral(EXAMPLES_DIR / "01_adsorbate_spotlight_CH3OH_Cu111.vasp")
    pos7 = np.asarray(n7["positions"], dtype=np.float64)
    z_top7 = float(np.max(pos7[:, 2]))
    cell7 = np.asarray(n7["cell"], dtype=np.float64)
    cell7[2, 2] = max(float(cell7[2, 2]), z_top7 + 18.0)
    n7["cell"] = cell7.tolist()
    n7["symbols"].append("O")
    n7["positions"].append([2.0, 2.0, z_top7 + 5.2])
    _append_per_atom_defaults(n7)
    _add_a(7, "floating_atom", n7, ["FLOATING_ATOM"], "defect", "Stray detached O atom floating 5.2 A above Cu(111)+CH3OH")

    # Case 08: Clean control #3
    _add_a(8, "clean_water_box", _load_neutral(EXAMPLES_DIR / "water_box.xyz"), [], "clean_control", "Clean periodic H2O liquid box control")

    # Case 09: Wrap-split H2O molecule across periodic z=0/15 seam (constructed via ASE-converted water_box schema)
    n9 = _load_neutral(EXAMPLES_DIR / "water_box.xyz")
    # Keep first H2O molecule (O + its 2 bonded H) and place across periodic z=0 / z=15 seam
    keep9 = [0, 1, 2]
    _filter_per_atom_arrays(n9, keep9)
    n9["symbols"] = ["O", "H", "H"]
    n9["positions"] = [[7.5, 7.5, 0.22], [7.5, 7.5, 14.26], [8.26, 7.5, 0.80]]
    n9["cell"] = [[15.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 15.0]]
    n9["pbc"] = [True, True, True]
    n9["has_cell"] = True
    _add_a(9, "wrap_split", n9, ["WRAP_SPLIT"], "defect", "H2O molecule split across periodic z=0 / z=15 A boundary")

    # Case 10: MLIP/DFT force spike (14.2 eV/A outlier on adsorbate C)
    n10 = _load_neutral(EXAMPLES_DIR / "dilab_specimens" / "05_co_pt111_mlip_forces" / "05_co_pt111_mlip_forces.extxyz")
    forces10 = np.asarray(n10.get("vectors", {}).get("forces") or n10.get("forces"), dtype=np.float64).copy()
    c_idx10 = n10["symbols"].index("C")
    forces10[c_idx10] = np.array([0.0, 0.0, 14.2])
    n10.setdefault("vectors", {})["forces"] = forces10.tolist()
    _add_a(10, "force_spike", n10, ["FORCE_SPIKE"], "defect", "MLIP CO/Pt(111) frame with 14.2 eV/A force spike on C")

    # Case 11: Multi-defect stress case: clash (0.80 A) + thin vacuum (6.2 A), slab cleanly inside [0, c)
    n11 = _load_neutral(EXAMPLES_DIR / "co_on_pt111.vasp")
    pos11 = np.asarray(n11["positions"], dtype=np.float64)
    z_min11 = float(np.min(pos11[:, 2]))
    z_span11 = float(np.max(pos11[:, 2]) - z_min11)
    pos11[:, 2] = pos11[:, 2] - z_min11 + 2.0
    pos11[1] = pos11[0] + np.array([0.80, 0.0, 0.0])
    cell11 = np.asarray(n11["cell"], dtype=np.float64)
    cell11[2] = np.array([0.0, 0.0, z_span11 + 6.2])
    n11["positions"] = pos11.tolist()
    n11["cell"] = cell11.tolist()
    _add_a(11, "multi_clash_vacuum", n11, ["CLASH", "VACUUM_THIN"], "defect", "Combined 0.80 A clash and 6.2 A thin slab vacuum")

    # Case 12: Clean control #4
    _add_a(12, "clean_mos2", _load_neutral(EXAMPLES_DIR / "06_tilted_hexagonal_MoS2_3x3.cif"), [], "clean_control", "Clean tilted hexagonal MoS2 3x3 control")

    # Track B: Publication figure composition tasks (4 deterministic tasks with exact geometric targets)
    co_neutral = _load_neutral(EXAMPLES_DIR / "co_on_pt111.vasp")
    co_syms = co_neutral["symbols"]
    c_idx_b1 = co_syms.index("C")
    o_idx_b1 = co_syms.index("O")
    pt_indices_b1 = [i for i, s in enumerate(co_syms) if s == "Pt"]

    track_b = [
        {
            "id": "fig_01",
            "label_slug": "adsorption_spotlight",
            "input": "examples/co_on_pt111.vasp",
            "prompt": (
                "Compose an `atmos render` command for a publication-ready CO/Pt(111) adsorption figure: "
                "space-filling van der Waals metal slab with automatic metal-adsorbate bond detection, "
                "side-oblique view, hidden unit-cell wireframe, a pinned distance measurement between the nearest "
                "Pt atom and the C atom, and a C-O bond tilt angle annotation relative to the +z surface normal."
            ),
            "required_checks": ["atom_style_vdw", "bonds_auto", "no_cell", "has_measure_pt_c", "has_tilt_c_o"],
            "meta": {"c_idx": c_idx_b1, "o_idx": o_idx_b1, "pt_indices": pt_indices_b1},
        },
        {
            "id": "fig_02",
            "label_slug": "oxide_polyhedra",
            "input": "examples/04_perovskite_BaTiO3_2x2x2.cif",
            "prompt": (
                "Compose an `atmos render` command for a BaTiO3 perovskite crystal highlighting "
                "automatic transition-metal coordination polyhedra in explicit ball-and-stick "
                "representation along an isometric view."
            ),
            "required_checks": ["atom_style_ball_stick_explicit", "polyhedra_auto"],
            "meta": {},
        },
        {
            "id": "fig_03",
            "label_slug": "cutaway_slice",
            "input": "examples/fcc_cu_bulk.cif",
            "prompt": (
                "Compose an `atmos render` command for an fcc Cu bulk crystal showing a 50% cross-section "
                "cutaway slice along the Z axis so interior layers are clearly visible."
            ),
            "required_checks": ["slice_z_half"],
            "meta": {},
        },
        {
            "id": "fig_04",
            "label_slug": "chgdiff_isosurface",
            "input": "examples/dilab_specimens/04_co_pt111_chgdiff/04_co_pt111_chgdiff.cube",
            "prompt": (
                "Compose an `atmos render` command for differential charge density (`04_co_pt111_chgdiff.cube`) "
                "showing dual positive and negative translucent isosurfaces at isovalue 0.015 with Bokeh "
                "depth-of-field focused on Carbon (C)."
            ),
            "required_checks": ["has_isosurface", "iso_dual_0015", "dof_focus_c"],
            "meta": {},
        },
    ]

    manifest = {
        "schema_version": "1.0",
        "track_a_count": len(track_a),
        "track_b_count": len(track_b),
        "track_a": track_a,
        "track_b": track_b,
    }
    _write_json(out_dir / "fixtures_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    m = generate_all_fixtures(Path(__file__).resolve().parent / "fixtures")
    print(f"Generated {m['track_a_count']} opaque Track A + {m['track_b_count']} Track B fixtures cleanly.")
