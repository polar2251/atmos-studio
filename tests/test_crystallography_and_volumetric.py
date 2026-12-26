"""Slice 2A / S1: pure-core crystallography (symmetry, Wyckoff, planes, view directions, polyhedra)
and volumetric operations (2D slices, planar average, work function, grid arithmetic and writers)."""

from __future__ import annotations

from itertools import combinations
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from atmos_studio.core.crystallography import (
    IDEAL_TETRAHEDRAL_ANGLE,
    LATTICE_PLANE_PALETTE,
    POLYHEDRA_CSV_COLUMNS,
    _hull_volume_numpy,
    analyze_polyhedra,
    analyze_symmetry,
    camera_quat_for_axis,
    camera_quat_for_direction,
    crystal_system_from_number,
    d_spacing,
    direction_vector_cart,
    lattice_plane_polygon,
    normalize_lattice_planes,
    plane_normal_cart,
    polyhedra_to_csv,
    polyhedra_to_csv_rows,
    polyhedron_metrics_from_vectors,
    polyhedron_volume,
    standardize_structure,
)
from atmos_studio.core.isosurface import VolumetricGrid, load_volumetric_grid
from atmos_studio.core.topology import BondRules
from atmos_studio.core.volumetric_ops import (
    _colormap_rgb_u8,
    combine_volumetric_grids,
    compute_work_function,
    periodic_boxcar,
    planar_average,
    planar_average_to_csv,
    plane_lattice_basis,
    render_slice_rgba,
    slice_volumetric_2d,
    write_volumetric_grid,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CU_BULK = REPO_ROOT / "examples" / "fcc_cu_bulk.cif"
TRICLINIC = np.array([[5.0, 0.0, 0.0], [1.2, 6.0, 0.0], [0.8, 1.1, 7.0]])


# ---------------------------------------------------------------------------
# Structure builders
# ---------------------------------------------------------------------------


def _neutral(symbols: list[str], frac: np.ndarray, cell: np.ndarray, *, uid0: int = 100) -> dict:
    a = np.asarray(cell, dtype=float)
    pos = np.asarray(frac, dtype=float) @ a
    n = len(symbols)
    return {
        "symbols": list(symbols),
        "positions": pos.tolist(),
        "cell": a.tolist(),
        "pbc": [True, True, True],
        "has_cell": True,
        "uids": list(range(uid0, uid0 + n)),
    }


def _expand_sites(sites: list[tuple[str, tuple[float, float, float]]], ops: list[np.ndarray], centering: list[tuple[float, float, float]]) -> tuple[list[str], np.ndarray]:
    symbols: list[str] = []
    frac: list[np.ndarray] = []
    for sym, xyz in sites:
        orbit: list[np.ndarray] = []
        for rot in ops:
            for cen in centering:
                p = np.mod(rot @ np.asarray(xyz, dtype=float) + np.asarray(cen), 1.0)
                if all(np.linalg.norm((p - q) - np.round(p - q)) > 1e-6 for q in orbit):
                    orbit.append(p)
        symbols.extend([sym] * len(orbit))
        frac.extend(orbit)
    return symbols, np.asarray(frac)


def li2mno3_c2m() -> dict:
    """Li2MnO3 (C2/m, No. 12), Strobel & Lambert-Andron, J. Solid State Chem. 75 (1988) 90."""
    a, b, c, beta = 4.9292, 8.5315, 5.0251, math.radians(109.337)
    cell = np.array([[a, 0.0, 0.0], [0.0, b, 0.0], [c * math.cos(beta), 0.0, c * math.sin(beta)]])
    ops = [np.eye(3), np.diag([-1.0, 1.0, -1.0]), -np.eye(3), np.diag([1.0, -1.0, 1.0])]
    sites = [
        ("Li", (0.0, 0.5, 0.0)),  # 2b
        ("Li", (0.0, 0.0, 0.5)),  # 2c
        ("Li", (0.0, 0.6606, 0.5)),  # 4h
        ("Mn", (0.0, 0.16708, 0.0)),  # 4g
        ("O", (0.2189, 0.0, 0.2273)),  # 4i
        ("O", (0.2540, 0.32119, 0.2233)),  # 8j
    ]
    symbols, frac = _expand_sites(sites, ops, [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0)])
    return _neutral(symbols, frac, cell)


def rutile_tio2() -> dict:
    a, c, u = 4.594, 2.959, 0.3048
    frac = np.array([
        [0.0, 0.0, 0.0], [0.5, 0.5, 0.5],
        [u, u, 0.0], [-u, -u, 0.0], [0.5 + u, 0.5 - u, 0.5], [0.5 - u, 0.5 + u, 0.5],
    ])
    return _neutral(["Ti", "Ti", "O", "O", "O", "O"], np.mod(frac, 1.0), np.diag([a, a, c]))


def srtio3(shift: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict:
    a = 3.905
    frac = np.array([[0.5, 0.5, 0.5], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]]) + np.asarray(shift)
    return _neutral(["Sr", "Ti", "O", "O", "O"], np.mod(frac, 1.0), np.eye(3) * a, uid0=0)


def _cluster(center: str, ligand: str, vectors: np.ndarray, box: float = 14.0) -> dict:
    mid = np.full(3, box / 2.0)
    pos = np.vstack([mid, mid + np.asarray(vectors, dtype=float)])
    return {
        "symbols": [center] + [ligand] * len(vectors),
        "positions": pos.tolist(),
        "cell": (np.eye(3) * box).tolist(),
        "pbc": [True, True, True],
        "has_cell": True,
    }


OCTA = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
TETRA = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float) / math.sqrt(3.0)


def _make_grid(values: np.ndarray, cell: np.ndarray, *, fmt: str = "chgcar", normalized: bool = True, units: str | None = None,
               symbols: list[str] | None = None, positions: np.ndarray | None = None, origin=(0.0, 0.0, 0.0)) -> VolumetricGrid:
    cell = np.asarray(cell, dtype=float)
    n = np.asarray(values.shape, dtype=float)
    syms = symbols if symbols is not None else ["O", "Li", "O"]
    pos = positions if positions is not None else np.array([[0.1, 0.2, 0.3], [1.0, 1.5, 2.0], [2.2, 0.4, 3.1]])
    return VolumetricGrid(
        symbols=list(syms),
        positions=np.asarray(pos, dtype=float),
        cell=cell,
        pbc=(True, True, True),
        origin=np.asarray(origin, dtype=float),
        step_vecs=cell / n[:, None],
        data_blocks={"total": np.asarray(values, dtype=float)},
        default_channel="total",
        format=fmt,
        pbc_grid=(True, True, True),
        units=units or ("e/A^3" if normalized else "e"),
        volume_normalized=normalized,
        cell_volume=abs(float(np.linalg.det(cell))),
    )


def _analytic(frac: np.ndarray) -> np.ndarray:
    u, v, w = frac[..., 0], frac[..., 1], frac[..., 2]
    return np.cos(2 * np.pi * u) + 0.5 * np.sin(2 * np.pi * v) + 0.25 * np.cos(2 * np.pi * w)


def _analytic_grid(shape: tuple[int, int, int], cell: np.ndarray) -> VolumetricGrid:
    idx = np.stack(np.meshgrid(*[np.arange(n) / n for n in shape], indexing="ij"), axis=-1)
    return _make_grid(_analytic(idx), cell)


# ---------------------------------------------------------------------------
# Isolation
# ---------------------------------------------------------------------------


class TestPureCoreIsolation(unittest.TestCase):
    def test_modules_are_ui_free_and_lazy_about_spglib_and_ase(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, atmos_studio.core, atmos_studio.core.crystallography, atmos_studio.core.volumetric_ops\n"
                    "for prefix in ('spglib', 'ase', 'scipy', 'PySide6', 'shiboken6', 'OpenGL', 'bpy', 'tkinter', 'atmos_studio.qt_gui'):\n"
                    "    assert not any(m == prefix or m.startswith(prefix + '.') for m in sys.modules), prefix\n"
                    "print('S1_CORE_CLEAN_OK')"
                ),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("S1_CORE_CLEAN_OK", proc.stdout)

    def test_symmetry_analysis_does_not_pull_in_ase(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, json\n"
                    "from atmos_studio.core.crystallography import analyze_symmetry\n"
                    "s = {'symbols': ['Cu'], 'positions': [[0, 0, 0]], 'cell': [[0, 1.8, 1.8], [1.8, 0, 1.8], [1.8, 1.8, 0]], 'pbc': [True] * 3, 'has_cell': True}\n"
                    "info = analyze_symmetry(s)\n"
                    "assert 'spglib' in sys.modules and 'ase' not in sys.modules\n"
                    "print(info.number)"
                ),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "225")


# ---------------------------------------------------------------------------
# Symmetry and Wyckoff
# ---------------------------------------------------------------------------


class TestSymmetryAndWyckoff(unittest.TestCase):
    def test_li2mno3_space_group_and_wyckoff_sites(self) -> None:
        s = li2mno3_c2m()
        self.assertEqual(len(s["symbols"]), 24)
        info = analyze_symmetry(s, symprec=1e-3)
        self.assertEqual(info.number, 12)
        self.assertEqual(info.international, "C2/m")
        self.assertEqual(info.crystal_system, "monoclinic")
        self.assertEqual(info.pointgroup, "2/m")
        self.assertEqual(info.n_operations, 8)  # 4 point operations x C centring
        self.assertEqual(len(info.orbits), 6)
        self.assertEqual(sorted(o.multiplicity for o in info.orbits), [2, 2, 4, 4, 4, 8])
        self.assertEqual(sum(o.count for o in info.orbits), 24)

        by_el: dict[str, set[str]] = {}
        for o in info.orbits:
            by_el.setdefault(o.element, set()).add(o.wyckoff)
            self.assertEqual(o.label, f"{o.element}_{o.wyckoff}")
            self.assertEqual(o.count, o.multiplicity)  # the input is the conventional cell
        self.assertEqual(by_el["O"], {"4i", "8j"})
        # Literature setting: Li 2b, 2c, 4h and Mn 4g. Origin shifts of the C2/m Euclidean normalizer
        # ((0,1/2,0), (0,0,1/2), (0,1/2,1/2)) give the equivalent descriptions below.
        allowed = [
            ({"2b", "2c", "4h"}, {"4g"}),
            ({"2a", "2d", "4h"}, {"4g"}),
            ({"2a", "2d", "4g"}, {"4h"}),
            ({"2b", "2c", "4g"}, {"4h"}),
        ]
        self.assertIn((by_el["Li"], by_el["Mn"]), allowed)

        # Per-atom fields line up with the input order and uids
        self.assertEqual(info.uids, s["uids"])
        for i, sym in enumerate(s["symbols"]):
            self.assertTrue(info.site_labels[i].startswith(sym + "_"))
            self.assertEqual(info.site_labels[i], f"{sym}_{info.wyckoff_letters[i]}")
        o_8j = next(o for o in info.orbits if o.wyckoff == "8j")
        self.assertEqual(len(o_8j.member_uids), 8)
        self.assertTrue(set(o_8j.member_uids) <= set(s["uids"]))
        json.dumps(info.to_dict())  # JSON-safe

    def test_primitive_cell_keeps_conventional_multiplicities(self) -> None:
        prim = standardize_structure(li2mno3_c2m(), to_primitive=True, symprec=1e-3)
        self.assertEqual(len(prim["symbols"]), 12)
        info = analyze_symmetry(prim, symprec=1e-3)
        self.assertEqual(info.number, 12)
        self.assertEqual(sorted(o.multiplicity for o in info.orbits), [2, 2, 4, 4, 4, 8])
        self.assertEqual(sorted(o.count for o in info.orbits), [1, 1, 2, 2, 2, 4])

    def test_fcc_copper_supercell_from_cif(self) -> None:
        from atmos_studio.core.project import read_unit_frames

        unit = read_unit_frames(CU_BULK)[0]
        self.assertEqual(len(unit["symbols"]), 108)
        info = analyze_symmetry(unit)
        self.assertEqual(info.number, 225)
        self.assertEqual(info.international, "Fm-3m")
        self.assertEqual(info.crystal_system, "cubic")
        self.assertEqual(len(info.orbits), 1)
        self.assertIn(info.orbits[0].wyckoff, ("4a", "4b"))
        self.assertEqual(info.orbits[0].count, 108)
        self.assertEqual(len(set(info.site_labels)), 1)

    def test_rutile(self) -> None:
        info = analyze_symmetry(rutile_tio2())
        self.assertEqual(info.number, 136)
        self.assertEqual(info.international, "P4_2/mnm")
        self.assertEqual(info.crystal_system, "tetragonal")
        ti = {info.wyckoff_letters[i] for i in (0, 1)}
        ox = {info.wyckoff_letters[i] for i in range(2, 6)}
        self.assertIn((ti, ox), [({"2a"}, {"4f"}), ({"2b"}, {"4g"})])
        self.assertEqual(info.site_labels[0], f"Ti_{next(iter(ti))}")

    def test_duplicate_element_wyckoff_orbits_get_suffixes(self) -> None:
        # P4/mmm column of atoms on (0, 0, z): two distinct O orbits (0, 0, +-0.12) and (0, 0, +-0.31)
        # share Wyckoff 2g (or 2h if spglib places the origin at (1/2, 1/2, 0)).
        a, c = 4.0, 9.0
        frac = np.array([[0, 0, 0.5], [0, 0, 0.12], [0, 0, 0.88], [0, 0, 0.31], [0, 0, 0.69]])
        s = _neutral(["Ti", "O", "O", "O", "O"], frac, np.diag([a, a, c]), uid0=0)
        info = analyze_symmetry(s)
        self.assertEqual(info.number, 123)
        o_labels = sorted({info.site_labels[i] for i in range(1, 5)})
        self.assertEqual(len(o_labels), 2)
        wy = info.wyckoff_letters[1]
        self.assertIn(wy, ("2g", "2h"))
        self.assertEqual(o_labels, [f"O_{wy}_1", f"O_{wy}_2"])
        self.assertEqual(info.site_labels[1], info.site_labels[2])
        self.assertNotEqual(info.site_labels[1], info.site_labels[3])

    def test_standardize_round_trip_and_fresh_uids(self) -> None:
        for builder, number, n_conv, n_prim in ((li2mno3_c2m, 12, 24, 12), (rutile_tio2, 136, 6, 6)):
            src = builder()
            for to_prim, n_exp in ((False, n_conv), (True, n_prim)):
                out = standardize_structure(src, to_primitive=to_prim, symprec=1e-3)
                n = len(out["symbols"])
                self.assertEqual(n, n_exp)
                self.assertEqual(out["uids"], list(range(n)))
                self.assertEqual(out["next_uid"], n)
                self.assertEqual(out["image_shifts"], [[0, 0, 0]] * n)
                self.assertTrue(out["has_cell"])
                self.assertEqual(analyze_symmetry(out, symprec=1e-3).number, number)
                frac = np.asarray(out["positions"]) @ np.linalg.inv(np.asarray(out["cell"]))
                self.assertTrue(np.all(frac > -1e-9) and np.all(frac < 1.0 + 1e-9))
                self.assertEqual(sorted(set(out["symbols"])), sorted(set(src["symbols"])))

    def test_invalid_structures_raise_clean_errors(self) -> None:
        cu = {"symbols": ["Cu"], "positions": [[0, 0, 0]], "cell": (np.eye(3) * 3.6).tolist(), "pbc": [True] * 3, "has_cell": True}
        with self.assertRaisesRegex(ValueError, "has_cell"):
            analyze_symmetry({**cu, "has_cell": False})
        with self.assertRaisesRegex(ValueError, "pbc"):
            analyze_symmetry({**cu, "pbc": [False, False, False]})
        with self.assertRaisesRegex(ValueError, "no atoms"):
            analyze_symmetry({**cu, "symbols": [], "positions": []})
        with self.assertRaisesRegex(ValueError, "singular"):
            analyze_symmetry({**cu, "cell": [[1, 0, 0], [2, 0, 0], [0, 0, 1]]})
        with self.assertRaisesRegex(ValueError, "symprec"):
            analyze_symmetry(cu, symprec=0.0)
        with self.assertRaisesRegex(ValueError, "spglib"):
            # Two atoms closer than symprec
            analyze_symmetry({**cu, "symbols": ["Cu", "Cu"], "positions": [[0, 0, 0], [0.001, 0, 0]]}, symprec=0.1)
        slab = analyze_symmetry({**cu, "pbc": [True, True, False]})
        self.assertEqual(slab.number, 221)
        self.assertTrue(slab.warnings)

    def test_crystal_system_boundaries(self) -> None:
        expected = {1: "triclinic", 2: "triclinic", 3: "monoclinic", 15: "monoclinic", 16: "orthorhombic", 74: "orthorhombic",
                    75: "tetragonal", 142: "tetragonal", 143: "trigonal", 167: "trigonal", 168: "hexagonal", 194: "hexagonal",
                    195: "cubic", 230: "cubic"}
        for n, name in expected.items():
            self.assertEqual(crystal_system_from_number(n), name)
        with self.assertRaises(ValueError):
            crystal_system_from_number(231)


# ---------------------------------------------------------------------------
# Lattice planes and d-spacing
# ---------------------------------------------------------------------------


class TestLatticePlanes(unittest.TestCase):
    def test_cubic_d_spacings(self) -> None:
        a = 4.05
        cell = np.eye(3) * a
        for hkl in ((1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1), (-1, 1, 0)):
            self.assertAlmostEqual(d_spacing(cell, hkl), a / math.sqrt(sum(h * h for h in hkl)), places=12)

    def test_triclinic_d_spacing_matches_intercept_geometry(self) -> None:
        h, k, l = 1, 2, 3
        a_vec, b_vec, c_vec = TRICLINIC
        p1, p2, p3 = a_vec / h, b_vec / k, c_vec / l  # the plane h u + k v + l w = 1
        n = np.cross(p2 - p1, p3 - p1)
        n /= np.linalg.norm(n)
        self.assertAlmostEqual(d_spacing(TRICLINIC, (h, k, l)), abs(float(n @ p1)), places=12)
        g_star = np.linalg.inv(TRICLINIC @ TRICLINIC.T)  # metric-tensor route
        hv = np.array([h, k, l], dtype=float)
        self.assertAlmostEqual(d_spacing(TRICLINIC, (h, k, l)), 1.0 / math.sqrt(hv @ g_star @ hv), places=12)
        self.assertAlmostEqual(abs(float(plane_normal_cart(TRICLINIC, (h, k, l)) @ n)), 1.0, places=12)

    def test_rejects_zero_and_singular(self) -> None:
        with self.assertRaises(ValueError):
            d_spacing(np.eye(3), (0, 0, 0))
        with self.assertRaises(ValueError):
            d_spacing([[1, 0, 0], [0, 1, 0], [1, 1, 0]], (1, 0, 0))
        with self.assertRaises(ValueError):
            d_spacing(np.eye(3), (1.5, 0, 0))
        with self.assertRaises(ValueError):
            plane_normal_cart(np.eye(3), (True, 0, 0))

    def _check_polygon(self, cell, hkl, offset, verts, boundary=(0, 1, 0, 1, 0, 1)) -> None:
        frac = verts @ np.linalg.inv(cell)
        np.testing.assert_allclose(frac @ np.asarray(hkl, dtype=float), offset, atol=1e-9)
        lo, hi = np.asarray(boundary[0::2]), np.asarray(boundary[1::2])
        self.assertTrue(np.all(frac >= lo - 1e-9) and np.all(frac <= hi + 1e-9))
        nrm = plane_normal_cart(cell, hkl)
        c = verts.mean(axis=0)
        for i in range(len(verts)):  # counter-clockwise about +n
            cr = np.cross(verts[i] - c, verts[(i + 1) % len(verts)] - c)
            self.assertGreater(float(cr @ nrm), 0.0)

    def test_polygon_clipping(self) -> None:
        a = 4.0
        cell = np.eye(3) * a
        tri = lattice_plane_polygon(cell, (1, 1, 1), 0.5)
        self.assertEqual(tri.shape, (3, 3))
        self._check_polygon(cell, (1, 1, 1), 0.5, tri)
        hexa = lattice_plane_polygon(cell, (1, 1, 1), 1.5)
        self.assertEqual(hexa.shape, (6, 3))
        self._check_polygon(cell, (1, 1, 1), 1.5, hexa)
        corner_tri = lattice_plane_polygon(cell, (1, 1, 1), 1.0)  # corners hit by several edges
        self.assertEqual(corner_tri.shape, (3, 3))
        sq = lattice_plane_polygon(cell, (0, 0, 1), 0.5)
        self.assertEqual(sq.shape, (4, 3))
        self._check_polygon(cell, (0, 0, 1), 0.5, sq)
        face = lattice_plane_polygon(cell, (0, 0, 1), 0.0)  # plane on a cell face
        self.assertEqual(face.shape, (4, 3))
        for off in (0.0, 3.0, 3.5, -0.2):  # touches a single corner, or misses
            self.assertEqual(lattice_plane_polygon(cell, (1, 1, 1), off).shape, (0, 3))
        self.assertEqual(lattice_plane_polygon(cell, (1, 1, 0), 0.0).shape, (0, 3))  # grazes one edge
        big = (0, 2, 0, 2, 0, 2)
        mid_hex = lattice_plane_polygon(cell, (1, 1, 1), 3.0, boundary=big)
        self.assertEqual(mid_hex.shape, (6, 3))
        self._check_polygon(cell, (1, 1, 1), 3.0, mid_hex, boundary=big)
        wide = lattice_plane_polygon(cell, (0, 0, 1), 0.5, boundary=(-1, 2, -1, 2, 0, 1), origin=(1.0, 2.0, 3.0))
        self.assertEqual(wide.shape, (4, 3))
        ext = wide.max(axis=0) - wide.min(axis=0)
        np.testing.assert_allclose(ext[:2], [3 * a, 3 * a])
        np.testing.assert_allclose(wide[:, 2], 0.5 * a + 3.0)

    def test_triclinic_polygon_lies_at_offset_times_d(self) -> None:
        hkl, off = (1, -1, 2), 0.7
        verts = lattice_plane_polygon(TRICLINIC, hkl, off)
        self.assertGreaterEqual(len(verts), 3)
        self._check_polygon(TRICLINIC, hkl, off, verts)
        np.testing.assert_allclose(verts @ plane_normal_cart(TRICLINIC, hkl), off * d_spacing(TRICLINIC, hkl), atol=1e-9)

    def test_normalize_lattice_planes(self) -> None:
        self.assertEqual(normalize_lattice_planes(None), [])
        planes = normalize_lattice_planes([{"hkl": [1, 1, 1]}, {"hkl": (1, -1, 0), "offset": 0.5, "color": "#aabbcc", "alpha": 0.2, "visible": False, "label": " L "}])
        self.assertEqual(planes[0], {"hkl": [1, 1, 1], "offset": 1.0, "color": LATTICE_PLANE_PALETTE[0], "alpha": 0.45, "visible": True, "label": "(111)"})
        self.assertEqual(planes[1], {"hkl": [1, -1, 0], "offset": 0.5, "color": "#AABBCC", "alpha": 0.2, "visible": False, "label": "L"})
        self.assertEqual(normalize_lattice_planes([{"hkl": [10, 0, 1]}])[0]["label"], "(10 0 1)")
        for bad in (
            [{"hkl": [0, 0, 0]}],
            [{"hkl": [1, 0]}],
            [{"hkl": [True, 0, 0]}],
            [{"hkl": [1.5, 0, 0]}],
            [{"hkl": [1, 0, 0], "color": "teal"}],
            [{"hkl": [1, 0, 0], "alpha": 1.5}],
            [{"hkl": [1, 0, 0], "visible": 1}],
            [{"hkl": [1, 0, 0], "shade": 1}],
            [{"offset": 1.0}],
            {"hkl": [1, 0, 0]},
        ):
            with self.assertRaises(ValueError, msg=repr(bad)):
                normalize_lattice_planes(bad)
        json.dumps(planes)


# ---------------------------------------------------------------------------
# View directions
# ---------------------------------------------------------------------------


class TestViewDirections(unittest.TestCase):
    def _axes(self, q):
        from atmos_studio.viewport3d import quat_to_axes

        return quat_to_axes(q)

    def test_back_axis_alignment(self) -> None:
        cubic = np.eye(3) * 4.0
        for uvw, expected in (((1, 0, 0), [1, 0, 0]), ((1, 1, 0), [1, 1, 0]), ((1, 1, 1), [1, 1, 1])):
            q = camera_quat_for_axis(cubic, uvw, kind="uvw")
            _r, _u, back = self._axes(q)
            np.testing.assert_allclose(back, np.asarray(expected, dtype=float) / np.linalg.norm(expected), atol=1e-12)
        q = camera_quat_for_axis(cubic, (1, 1, 1), kind="hkl")
        np.testing.assert_allclose(self._axes(q)[2], np.ones(3) / math.sqrt(3.0), atol=1e-12)

    def test_triclinic_normal_differs_from_direction(self) -> None:
        q_dir = camera_quat_for_axis(TRICLINIC, (0, 0, 1), kind="uvw")
        q_nrm = camera_quat_for_axis(TRICLINIC, (0, 0, 1), kind="hkl")
        b_dir, b_nrm = self._axes(q_dir)[2], self._axes(q_nrm)[2]
        np.testing.assert_allclose(b_dir, direction_vector_cart(TRICLINIC, (0, 0, 1)), atol=1e-12)
        np.testing.assert_allclose(b_nrm, plane_normal_cart(TRICLINIC, (0, 0, 1)), atol=1e-12)
        np.testing.assert_allclose(b_nrm, [0, 0, 1], atol=1e-12)  # a, b lie in the xy plane
        self.assertGreater(math.degrees(math.acos(float(b_dir @ b_nrm))), 5.0)

    def test_matches_viewport_presets(self) -> None:
        from atmos_studio.viewport3d import preset_to_quat

        cases = {"a": ((1, 0, 0), "uvw"), "b": ((0, 1, 0), "uvw"), "c": ((0, 0, 1), "uvw"),
                 "a*": ((1, 0, 0), "hkl"), "b*": ((0, 1, 0), "hkl"), "c*": ((0, 0, 1), "hkl")}
        for cell in (TRICLINIC, np.diag([3.0, 4.0, 5.0])):
            for preset, (idx, kind) in cases.items():
                mine = self._axes(camera_quat_for_axis(cell, idx, kind=kind))
                ref = self._axes(preset_to_quat(preset, cell))
                for got, exp in zip(mine, ref):
                    np.testing.assert_allclose(got, exp, atol=1e-9, err_msg=preset)

    def test_orthonormal_right_handed_basis_and_view_json_round_trip(self) -> None:
        from atmos_studio.core.schema import validate_view_dict

        for vd in ([1, 2, 3], [0, 0, -1], [0.0, 0.0, 1.0], [-1, 0.2, 0]):
            q = camera_quat_for_direction(vd)
            right, up, back = self._axes(q)
            np.testing.assert_allclose(np.cross(right, up), back, atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=12)
            np.testing.assert_allclose(back, np.asarray(vd, dtype=float) / np.linalg.norm(vd), atol=1e-12)
        q = camera_quat_for_axis(TRICLINIC, (1, -1, 2), kind="hkl")
        view = validate_view_dict(json.loads(json.dumps({"schema_version": "1.0", "camera_type": "ORTHO", "rotation_quaternion": list(q)})))
        np.testing.assert_allclose(self._axes(tuple(view["rotation_quaternion"]))[2], plane_normal_cart(TRICLINIC, (1, -1, 2)), atol=1e-12)
        with self.assertRaises(ValueError):
            camera_quat_for_axis(TRICLINIC, (1, 0, 0), kind="zone")
        with self.assertRaises(ValueError):
            camera_quat_for_direction([0, 0, 0])


# ---------------------------------------------------------------------------
# Polyhedra
# ---------------------------------------------------------------------------


class TestPolyhedra(unittest.TestCase):
    def test_regular_octahedron(self) -> None:
        l = 2.0
        res = analyze_polyhedra(_cluster("Ti", "O", OCTA * l))
        self.assertEqual(len(res), 1)
        p = res[0]
        self.assertEqual((p.cn, p.shape_label, p.center_symbol), (6, "Octahedron", "Ti"))
        self.assertAlmostEqual(p.distortion_index, 0.0, places=12)
        self.assertAlmostEqual(p.volume, 4.0 / 3.0 * l**3, places=9)
        self.assertAlmostEqual(p.quadratic_elongation, 1.0, places=9)
        self.assertAlmostEqual(p.bond_angle_variance, 0.0, places=9)
        self.assertAlmostEqual(p.econ, 6.0, places=9)
        self.assertAlmostEqual(p.mean_bond_length, l, places=12)

    def test_regular_tetrahedron(self) -> None:
        l = 1.62
        p = analyze_polyhedra(_cluster("Si", "O", TETRA * l))[0]
        self.assertEqual((p.cn, p.shape_label), (4, "Tetrahedron"))
        self.assertAlmostEqual(p.distortion_index, 0.0, places=12)
        self.assertAlmostEqual(p.volume, 8.0 / (9.0 * math.sqrt(3.0)) * l**3, places=9)
        self.assertAlmostEqual(p.quadratic_elongation, 1.0, places=9)
        self.assertAlmostEqual(p.bond_angle_variance, 0.0, places=8)
        self.assertAlmostEqual(p.econ, 4.0, places=9)
        self.assertAlmostEqual(IDEAL_TETRAHEDRAL_ANGLE, 109.4712206, places=6)

    def test_jahn_teller_elongated_octahedron(self) -> None:
        eq, ax = 1.95, 2.30
        vecs = OCTA * np.array([eq, eq, eq, eq, ax, ax])[:, None]
        p = analyze_polyhedra(_cluster("Mn", "O", vecs))[0]
        lengths = np.array([eq] * 4 + [ax] * 2)
        mean = lengths.mean()
        self.assertAlmostEqual(p.distortion_index, float(np.mean(np.abs(lengths - mean)) / mean), places=12)
        self.assertGreater(p.distortion_index, 0.0)
        vol = 4.0 / 3.0 * eq * eq * ax
        self.assertAlmostEqual(p.volume, vol, places=9)
        l0 = (vol * 3.0 / 4.0) ** (1.0 / 3.0)
        self.assertAlmostEqual(p.quadratic_elongation, float(np.mean((lengths / l0) ** 2)), places=9)
        self.assertGreater(p.quadratic_elongation, 1.0)
        self.assertGreaterEqual(p.bond_angle_variance, 0.0)
        self.assertAlmostEqual(p.bond_angle_variance, 0.0, places=8)
        self.assertLess(p.econ, 6.0)
        self.assertGreater(p.econ, 4.0)
        self.assertAlmostEqual(p.min_bond_length, eq, places=12)
        self.assertAlmostEqual(p.max_bond_length, ax, places=12)

        # Unified per-pair window drops the long axial bonds -> square-planar CN 4
        rules = BondRules(pair_cutoffs={"Mn-O": [1.0, 2.1]})
        sq = analyze_polyhedra(_cluster("Mn", "O", vecs), bond_rules=rules)[0]
        self.assertEqual((sq.cn, sq.shape_label), (4, "Square planar"))
        self.assertIsNone(sq.quadratic_elongation)
        self.assertIsNone(sq.bond_angle_variance)
        self.assertEqual(sq.volume, 0.0)

    def test_distorted_tetrahedron_bond_angle_variance(self) -> None:
        vecs = TETRA * 1.6
        vecs[0] = vecs[0] + np.array([0.15, -0.05, 0.0])
        m = polyhedron_metrics_from_vectors(vecs)
        unit = vecs / np.linalg.norm(vecs, axis=1)[:, None]
        ang = [math.degrees(math.acos(float(unit[i] @ unit[j]))) for i, j in combinations(range(4), 2)]
        self.assertAlmostEqual(m["bond_angle_variance"], sum((t - IDEAL_TETRAHEDRAL_ANGLE) ** 2 for t in ang) / 5.0, places=9)
        self.assertGreater(m["quadratic_elongation"], 1.0)

    def test_periodic_boundary_spanning_octahedron(self) -> None:
        a = 3.905
        res = analyze_polyhedra(srtio3())
        self.assertEqual(len(res), 1)  # Sr (alkaline earth) is not a default center
        p = res[0]
        self.assertEqual((p.center_symbol, p.cn, p.center_uid), ("Ti", 6, 1))
        np.testing.assert_allclose(p.bond_lengths, [a / 2] * 6, atol=1e-12)
        self.assertAlmostEqual(p.volume, 4.0 / 3.0 * (a / 2) ** 3, places=9)
        self.assertEqual(sorted(p.ligand_uids), [2, 2, 3, 3, 4, 4])
        self.assertIn((-1, 0, 0), p.ligand_image_shifts)
        for k, uid in enumerate(p.ligand_uids):  # vectors are stored position + image shift - center
            o_pos = np.asarray(srtio3()["positions"][uid]) + np.asarray(p.ligand_image_shifts[k]) * a
            np.testing.assert_allclose(o_pos, np.asarray(p.ligand_vectors[k]), atol=1e-12)
        shifted = analyze_polyhedra(srtio3((0.37, 0.21, 0.11)))[0]
        self.assertAlmostEqual(shifted.volume, p.volume, places=9)
        self.assertAlmostEqual(shifted.econ, 6.0, places=9)

    def test_li2mno3_octahedra_are_symmetry_equivalent(self) -> None:
        res = analyze_polyhedra(li2mno3_c2m())
        self.assertEqual(len(res), 4)
        self.assertTrue(all(p.center_symbol == "Mn" and p.cn == 6 for p in res))
        for p in res[1:]:
            self.assertAlmostEqual(p.volume, res[0].volume, places=6)
            self.assertAlmostEqual(p.distortion_index, res[0].distortion_index, places=9)
        self.assertEqual(analyze_polyhedra(li2mno3_c2m(), center_elements=["Li"])[0].center_symbol, "Li")

    def test_hull_volume_paths_agree(self) -> None:
        cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
        self.assertAlmostEqual(_hull_volume_numpy(cube), 8.0, places=12)
        rng = np.random.default_rng(7)
        for pts in (OCTA * 2.0, TETRA * 1.7, cube * 1.3, rng.normal(size=(10, 3))):
            self.assertAlmostEqual(_hull_volume_numpy(pts), polyhedron_volume(pts), places=9)
        self.assertEqual(polyhedron_volume(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float)), 0.0)

    def test_csv_export(self) -> None:
        res = analyze_polyhedra(_cluster("Ti", "O", OCTA * 2.0)) + analyze_polyhedra(srtio3())
        rows = polyhedra_to_csv_rows(res)
        self.assertEqual(len(rows), 2)
        self.assertEqual(list(rows[0].keys()), list(POLYHEDRA_CSV_COLUMNS))
        self.assertEqual(rows[0]["ligands"], "O6")
        text = polyhedra_to_csv(res)
        self.assertEqual(text.splitlines()[0], ",".join(POLYHEDRA_CSV_COLUMNS))
        self.assertEqual(len(text.splitlines()), 3)
        json.dumps([p.to_dict() for p in res])

    def test_non_periodic_cluster_and_empty_inputs(self) -> None:
        mol = _cluster("Fe", "Cl", TETRA * 2.2)
        mol.update({"has_cell": False, "pbc": [False] * 3})
        p = analyze_polyhedra(mol)[0]
        self.assertEqual((p.cn, p.shape_label), (4, "Tetrahedron"))
        self.assertEqual(analyze_polyhedra({"symbols": [], "positions": []}), [])
        self.assertEqual(analyze_polyhedra(_cluster("Na", "O", OCTA * 2.4)), [])  # alkali centers are excluded


# ---------------------------------------------------------------------------
# Volumetric slices
# ---------------------------------------------------------------------------


class TestVolumetricSlices(unittest.TestCase):
    CELL = np.array([[5.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.8, 1.1, 7.0]])

    def test_axis_aligned_slice_reproduces_grid_planes(self) -> None:
        grid = _analytic_grid((20, 24, 28), self.CELL)
        data = grid.get_data()
        sl = slice_volumetric_2d(grid, axis="c", offset=7 / 28)
        self.assertEqual(sl.shape, (24, 20))
        np.testing.assert_allclose(sl.values, data[:, :, 7].T, atol=1e-12)
        self.assertEqual(sl.axis_labels, ("a", "b"))
        self.assertEqual(sl.hkl, (0, 0, 1))
        self.assertAlmostEqual(sl.d_spacing, 7.0, places=12)
        self.assertAlmostEqual(sl.width_a, 5.0)
        self.assertAlmostEqual(sl.height_a, 6.0)
        sl_a = slice_volumetric_2d(grid, axis=0, offset=1.0 + 3 / 20)  # offsets wrap into [0, 1)
        np.testing.assert_allclose(sl_a.values, data[3].T, atol=1e-12)
        self.assertEqual(sl_a.axis_labels, ("b", "c"))
        np.testing.assert_allclose(sl_a.values, _analytic(sl_a.sample_frac()), atol=1e-12)

    def test_oblique_111_slice_accuracy(self) -> None:
        grid = _analytic_grid((48, 48, 48), self.CELL)
        sl = slice_volumetric_2d(grid, hkl=(1, 1, 1), offset=0.8)
        frac = sl.sample_frac()
        np.testing.assert_allclose(frac.sum(axis=-1), 0.8, atol=1e-12)  # every sample on h.f = offset
        np.testing.assert_allclose(sl.values, _analytic(frac), atol=1e-2)
        self.assertAlmostEqual(sl.d_spacing, d_spacing(self.CELL, (1, 1, 1)), places=12)
        np.testing.assert_allclose(sl.origin_cart @ plane_normal_cart(self.CELL, (1, 1, 1)), 0.8 * sl.d_spacing, atol=1e-12)
        self.assertTrue(sl.axis_labels[0].startswith("[") and sl.axis_labels[1].startswith("["))
        self.assertGreater(float(np.cross(sl.basis_u_cart, sl.basis_v_cart) @ plane_normal_cart(self.CELL, (1, 1, 1))), 0.0)
        big = slice_volumetric_2d(grid, hkl=(1, 1, 1), resolution=(200, 200))
        self.assertEqual(big.shape, (200, 200))

    def test_plane_lattice_basis_is_primitive(self) -> None:
        for hkl in ((0, 0, 1), (1, 1, 1), (1, -2, 3), (2, 2, 0)):
            t1, t2 = plane_lattice_basis(TRICLINIC, hkl)
            self.assertEqual(int(np.dot(t1, hkl)), 0)
            self.assertEqual(int(np.dot(t2, hkl)), 0)
            area = float(np.linalg.norm(np.cross(t1 @ TRICLINIC, t2 @ TRICLINIC)))
            red = np.asarray(hkl) // math.gcd(math.gcd(abs(hkl[0]), abs(hkl[1])), abs(hkl[2]))
            vol = abs(float(np.linalg.det(TRICLINIC)))
            self.assertAlmostEqual(area, vol / d_spacing(TRICLINIC, red), places=9)

    def test_render_rgba(self) -> None:
        values = np.broadcast_to(np.arange(10, dtype=float)[None, None, :], (4, 6, 10)).copy()
        grid = _make_grid(values, np.eye(3) * 5.0)
        sl = slice_volumetric_2d(grid, axis="a")  # rows run along c -> values grow with the row index
        img = render_slice_rgba(sl, colormap="cividis")
        self.assertEqual(img.shape, (10, 6, 4))
        self.assertEqual(img.dtype, np.uint8)
        self.assertTrue(np.all(img[..., 3] == 255))
        np.testing.assert_array_equal(img[0, 0, :3], [254, 232, 56])  # top row = vmax
        np.testing.assert_array_equal(img[-1, 0, :3], [0, 34, 78])  # bottom row = vmin
        sym = render_slice_rgba(sl, colormap="coolwarm", vmin=-9.0, vmax=0.0, symmetric=True)
        np.testing.assert_array_equal(sym[-1, 0, :3], [221, 221, 221])  # value 0 is the diverging midpoint
        np.testing.assert_array_equal(_colormap_rgb_u8("viridis", np.array([0.0, 1.0])), [[68, 1, 84], [253, 231, 37]])
        with self.assertRaises(ValueError):
            render_slice_rgba(sl, colormap="jet")
        with self.assertRaises(ValueError):
            slice_volumetric_2d(grid, axis="a", hkl=(1, 0, 0))


# ---------------------------------------------------------------------------
# Planar average and work function
# ---------------------------------------------------------------------------


def _slab_potential(z: np.ndarray, slope: float = 0.0) -> np.ndarray:
    """Slab centred at z = 7 A (11 A thick, -10 eV well) in a 30 A cell; vacuum 4.85 eV centred at 22 A."""
    dzc = np.mod(z - 7.0 + 15.0, 30.0) - 15.0
    s = 0.5 * (np.tanh((dzc + 5.5) / 0.4) - np.tanh((dzc - 5.5) / 0.4))
    dv = np.mod(z - 22.0 + 15.0, 30.0) - 15.0
    vac = 4.85 + slope * dv
    return (1.0 - s) * vac + s * (-10.0 + 0.5 * np.cos(np.pi * z))


def _slab_structure() -> dict:
    return {
        "symbols": ["Pt"] * 5,
        "positions": [[0.0, 0.0, z] for z in (3.0, 5.0, 7.0, 9.0, 11.0)],
        "cell": [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 30.0]],
        "pbc": [True, True, True],
        "has_cell": True,
    }


def _locpot_grid(slope: float = 0.0) -> VolumetricGrid:
    cell = np.diag([6.0, 6.0, 30.0])
    z = np.arange(120) * 0.25
    u = np.arange(4) / 4
    # an in-plane modulation that averages out exactly over the plane
    data = _slab_potential(z)[None, None, :] if slope == 0.0 else _slab_potential(z, slope)[None, None, :]
    data = data + 0.3 * np.cos(2 * np.pi * u)[:, None, None] * np.ones((4, 4, 120))
    st = _slab_structure()
    return _make_grid(data, cell, fmt="locpot", normalized=False, units="eV", symbols=st["symbols"], positions=np.asarray(st["positions"]))


class TestPlanarAverageAndWorkFunction(unittest.TestCase):
    def test_planar_average_axis_and_height(self) -> None:
        cell = np.array([[5.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.8, 1.1, 7.0]])
        u = np.arange(8) / 8
        prof_z = np.sin(np.arange(56) / 56 * 2 * np.pi)
        data = prof_z[None, None, :] + np.cos(2 * np.pi * u)[:, None, None] * np.ones((8, 6, 56))
        prof = planar_average(_make_grid(data, cell), axis="c")
        np.testing.assert_allclose(prof.values, prof_z, atol=1e-12)
        self.assertAlmostEqual(prof.height_a, 7.0, places=12)
        np.testing.assert_allclose(prof.z_angstrom, np.arange(56) * 7.0 / 56, atol=1e-12)
        self.assertIsNone(prof.macro_values)

    def test_macroscopic_average_removes_one_period(self) -> None:
        n = 120
        z = np.arange(n) * 0.25  # H = 30 A
        vals = 1.5 + np.sin(2 * np.pi * z / 10.0)
        np.testing.assert_allclose(periodic_boxcar(vals, 40.0), 1.5, atol=1e-12)
        data = np.broadcast_to(vals[None, None, :], (2, 2, n)).copy()
        prof = planar_average(_make_grid(data, np.diag([3.0, 3.0, 30.0])), axis=2, macro_window_a=10.0)
        np.testing.assert_allclose(prof.macro_values, 1.5, atol=1e-12)
        np.testing.assert_allclose(periodic_boxcar(vals, 1.0), vals, atol=1e-12)  # one-sample window is the identity
        csv_lines = planar_average_to_csv(prof).splitlines()
        self.assertEqual(csv_lines[0], "z_angstrom,planar_average,macroscopic_average")
        self.assertEqual(len(csv_lines), n + 1)
        with self.assertRaises(ValueError):
            planar_average(_make_grid(data, np.diag([3.0, 3.0, 30.0])), macro_window_a=0.0)

    def test_work_function_from_written_locpot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = write_volumetric_grid(Path(td) / "LOCPOT", _locpot_grid())
            grid = load_volumetric_grid(path)
        self.assertEqual(grid.format, "locpot")
        prof = planar_average(grid, axis=2)
        self.assertEqual(prof.unit, "eV")
        wf = compute_work_function(prof, fermi_ev=-0.35, structure=_slab_structure())
        self.assertEqual(wf.method, "structure_gap")
        self.assertAlmostEqual(wf.vacuum_level_ev, 4.85, places=6)
        self.assertAlmostEqual(wf.work_function_ev, 5.20, places=6)
        self.assertLess(wf.vacuum_std_ev, 1e-6)
        self.assertAlmostEqual(wf.vacuum_gap_a, 22.0, places=9)
        self.assertAlmostEqual(wf.vacuum_region_a[0], 17.6, places=9)
        self.assertAlmostEqual(wf.vacuum_region_a[1], 26.4, places=9)
        self.assertEqual(wf.warnings, [])

        plateau = compute_work_function(prof, fermi_ev=-0.35)
        self.assertEqual(plateau.method, "plateau")
        self.assertAlmostEqual(plateau.vacuum_level_ev, 4.85, places=4)
        self.assertAlmostEqual(plateau.work_function_ev, 5.20, places=4)
        self.assertIsNone(compute_work_function(prof).work_function_ev)
        json.dumps(wf.to_dict())

    def test_sloped_vacuum_warns(self) -> None:
        prof = planar_average(_locpot_grid(slope=0.05), axis=2)
        wf = compute_work_function(prof, fermi_ev=-0.35, structure=_slab_structure())
        self.assertGreater(wf.vacuum_std_ev, 0.05)
        self.assertAlmostEqual(wf.vacuum_slope_ev_per_a, 0.05, places=3)
        self.assertAlmostEqual(wf.vacuum_level_ev, 4.85, places=6)
        self.assertTrue(any("dipole" in w for w in wf.warnings), wf.warnings)

    def test_non_ev_profile_is_flagged(self) -> None:
        data = np.broadcast_to(_slab_potential(np.arange(120) * 0.25)[None, None, :], (2, 2, 120)).copy()
        prof = planar_average(_make_grid(data, np.diag([6.0, 6.0, 30.0])), axis=2)
        wf = compute_work_function(prof, structure=_slab_structure())
        self.assertTrue(any("not 'eV'" in w for w in wf.warnings))


# ---------------------------------------------------------------------------
# Grid arithmetic and writers
# ---------------------------------------------------------------------------


class TestGridArithmeticAndWriters(unittest.TestCase):
    CELL = np.array([[4.2, 0.0, 0.0], [0.6, 5.1, 0.0], [0.3, -0.4, 6.3]])

    def _grids(self, shape=(5, 6, 7)):
        rng = np.random.default_rng(11)
        return [_make_grid(rng.normal(size=shape), self.CELL) for _ in range(3)]

    def test_combine_exact_and_errors(self) -> None:
        a, b, c = self._grids()
        out = combine_volumetric_grids([a, b, c], [1.0, -1.0, -1.0])
        np.testing.assert_array_equal(out.get_data(), a.get_data() - b.get_data() - c.get_data())
        self.assertEqual(out.symbols, a.symbols)
        self.assertTrue(out.volume_normalized)
        self.assertEqual(out.channels(), ["total"])
        self.assertEqual(out.metadata["weights"], [1.0, -1.0, -1.0])

        shifted = _make_grid(b.get_data(), self.CELL)
        shifted.origin = np.array([0.5, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "origin differs"):
            combine_volumetric_grids([a, shifted], [1.0, -1.0])

        # A raw (rho * V) grid is converted to grid 1's normalization
        vol = abs(float(np.linalg.det(self.CELL)))
        b_raw = _make_grid(b.get_data() * vol, self.CELL, normalized=False)
        np.testing.assert_allclose(combine_volumetric_grids([a, b_raw], [1, -1]).get_data(), a.get_data() - b.get_data(), atol=1e-12)

        small = _make_grid(np.zeros((4, 6, 7)), self.CELL)
        with self.assertRaisesRegex(ValueError, r"Grid 2 shape \(4, 6, 7\) does not match Grid 1 \(5, 6, 7\)"):
            combine_volumetric_grids([a, small], [1, -1])
        moved = _make_grid(np.zeros((5, 6, 7)), self.CELL + np.diag([0.01, 0.0, 0.0]))
        with self.assertRaisesRegex(ValueError, "Grid 3 cell differs"):
            combine_volumetric_grids([a, b, moved], [1, -1, -1])
        with self.assertRaises(ValueError):
            combine_volumetric_grids([a, b], [1.0])

    def test_s1_review_regressions(self) -> None:
        from atmos_studio.core.crystallography import _hull_volume_numpy

        # 1. Anisotropic 2x1x1 SrTiO3 supercell keeps single O_3d Wyckoff orbit (not split 1d+2d)
        a = 3.905
        cell = np.diag([2 * a, a, a])
        fracs = []
        syms = []
        for ix in (0, 1):
            fracs.append([(0.0 + ix) / 2, 0.0, 0.0]); syms.append("Sr")
            fracs.append([(0.5 + ix) / 2, 0.5, 0.5]); syms.append("Ti")
            fracs.append([(0.5 + ix) / 2, 0.5, 0.0]); syms.append("O")
            fracs.append([(0.5 + ix) / 2, 0.0, 0.5]); syms.append("O")
            fracs.append([(0.0 + ix) / 2, 0.5, 0.5]); syms.append("O")
        sto = {
            "symbols": syms,
            "positions": (np.asarray(fracs) @ cell).tolist(),
            "cell": cell.tolist(),
            "pbc": [True, True, True],
            "has_cell": True,
        }
        info = analyze_symmetry(sto)
        self.assertEqual(info.number, 221)
        o_orbits = [o for o in info.orbits if o.element == "O"]
        self.assertEqual(len(o_orbits), 1)
        self.assertEqual(o_orbits[0].multiplicity, 3)
        self.assertEqual(o_orbits[0].count, 6)

        # 2. Off-centered CN=6 octahedron drops 3 disjoint trans pairs (not 3 globally largest angles)
        octa = np.array([[2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 2], [0, 0, -2]], dtype=float)
        shifted_vecs = octa - np.array([0.9, 0.9, 0.0])
        m = polyhedron_metrics_from_vectors(shifted_vecs)
        unit_v = shifted_vecs / np.linalg.norm(shifted_vecs, axis=1)[:, None]
        cis_angles = [
            math.degrees(math.acos(max(-1.0, min(1.0, float(unit_v[i] @ unit_v[j])))))
            for i in range(6) for j in range(i + 1, 6)
            if (i, j) not in {(0, 1), (2, 3), (4, 5)}
        ]
        expected_bav = float(np.sum((np.asarray(cis_angles) - 90.0) ** 2) / 11.0)
        self.assertAlmostEqual(m["bond_angle_variance"], expected_bav, places=6)

        # 3. _hull_volume_numpy matches exact volume with face-interior & near-coplanar points
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
        face_centers = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
        self.assertAlmostEqual(_hull_volume_numpy(np.vstack([corners, face_centers])), 8.0, places=6)
        perturbed = np.vstack([corners, [[0.0, 0.0, 1.0 + 1.5e-7]]])
        self.assertAlmostEqual(_hull_volume_numpy(perturbed), 8.0, places=5)

        # 4. plane_lattice_basis is Gauss-reduced on skewed cells and instant on high-index (hkl)
        skew_cell = np.array([[1.0, 0.0, 0.0], [10.0, 1.0, 0.0], [0.0, 0.0, 5.0]])
        t1, t2 = plane_lattice_basis(skew_cell, (0, 0, 1))
        self.assertAlmostEqual(float(np.linalg.norm(t1 @ skew_cell)), 1.0, places=9)
        self.assertAlmostEqual(float(np.linalg.norm(t2 @ skew_cell)), 1.0, places=9)
        hi1, hi2 = plane_lattice_basis(np.eye(3), (50, 51, 53))
        self.assertEqual(int(hi1 @ np.array([50, 51, 53])), 0)
        self.assertEqual(int(hi2 @ np.array([50, 51, 53])), 0)

    def test_chgcar_round_trip(self) -> None:
        a, b, c = self._grids()
        diff = combine_volumetric_grids([a, b, c], [1, -1, -1])
        with tempfile.TemporaryDirectory() as td:
            path = write_volumetric_grid(Path(td) / "CHGCAR", diff)
            text = path.read_text(encoding="utf-8").splitlines()
            back = load_volumetric_grid(path)
        self.assertEqual(text[5].split(), ["O", "Li", "O"])
        self.assertEqual(text[6].split(), ["1", "1", "1"])
        self.assertEqual(back.format, "chgcar")
        self.assertTrue(back.volume_normalized)
        np.testing.assert_allclose(back.get_data(), diff.get_data(), rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(back.cell, self.CELL, atol=1e-10)
        np.testing.assert_allclose(back.positions, diff.positions, atol=1e-9)
        self.assertEqual(back.symbols, diff.symbols)
        # CHGCAR stores rho * V_cell
        dim_idx = next(i for i, line in enumerate(text) if line.split() == ["5", "6", "7"])
        first = float(text[dim_idx + 1].split()[0])
        vol = abs(float(np.linalg.det(self.CELL)))
        self.assertTrue(math.isclose(first, float(diff.get_data()[0, 0, 0]) * vol, rel_tol=1e-9), first)

    def test_cube_round_trip(self) -> None:
        for shape in ((5, 6, 7), (4, 4, 12)):  # rows not / exactly divisible by 6
            rng = np.random.default_rng(3)
            grid = _make_grid(rng.normal(size=shape), self.CELL, fmt="cube", normalized=False, units="a.u.", origin=(0.5, -0.25, 1.0))
            with tempfile.TemporaryDirectory() as td:
                path = write_volumetric_grid(Path(td) / "density.cube", grid)
                back = load_volumetric_grid(path)
            self.assertEqual(back.format, "cube")
            np.testing.assert_allclose(back.get_data(), grid.get_data(), rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(back.cell, self.CELL, atol=1e-9)
            np.testing.assert_allclose(back.origin, [0.5, -0.25, 1.0], atol=1e-9)
            np.testing.assert_allclose(back.positions, grid.positions, atol=1e-9)
            self.assertEqual(back.symbols, ["O", "Li", "O"])

    def test_structure_override_and_vasp_needs_atoms(self) -> None:
        a = self._grids()[0]
        st = {"symbols": ["Mn", "Mn"], "positions": [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], "cell": self.CELL.tolist(), "has_cell": True}
        with tempfile.TemporaryDirectory() as td:
            back = load_volumetric_grid(write_volumetric_grid(Path(td) / "CHGCAR", a, st))
            self.assertEqual(back.symbols, ["Mn", "Mn"])
            with self.assertRaisesRegex(ValueError, "cell differs"):
                write_volumetric_grid(Path(td) / "CHGCAR", a, {**st, "cell": (self.CELL * 1.1).tolist()})
            with self.assertRaisesRegex(ValueError, "at least one atom"):
                write_volumetric_grid(Path(td) / "LOCPOT", a, {"symbols": [], "positions": []})

    def test_atmos_cube_preserves_metadata_for_chgcar_and_locpot(self) -> None:
        # 1. CHGCAR -> .cube -> CHGCAR & chained arithmetic keep volume_normalized, units and pbc_grid
        cell = np.diag([5.0, 5.0, 5.0])  # V = 125 A^3
        vol = abs(float(np.linalg.det(cell)))
        g_a = _make_grid(np.full((4, 4, 4), 2.0), cell, fmt="chgcar", normalized=True, units="e/A^3")
        g_b = _make_grid(np.full((4, 4, 4), 0.5), cell, fmt="chgcar", normalized=True, units="e/A^3")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_b = write_volumetric_grid(tdp / "CHGCAR_B", g_b)
            step1 = combine_volumetric_grids([g_a, g_b], [1.0, -1.0])
            p_cube = write_volumetric_grid(tdp / "step1.cube", step1)
            reloaded = load_volumetric_grid(p_cube)
            self.assertTrue(reloaded.volume_normalized)
            self.assertEqual(reloaded.units, "e/A^3")
            self.assertEqual(reloaded.pbc_grid, (True, True, True))
            np.testing.assert_allclose(reloaded.get_data(), 1.5, atol=1e-9)
            # Explicit normalize_volume=True must not double-divide; False multiplies by V_cell
            reloaded_true = load_volumetric_grid(p_cube, normalize_volume=True)
            np.testing.assert_allclose(reloaded_true.get_data(), 1.5, atol=1e-9)
            reloaded_false = load_volumetric_grid(p_cube, normalize_volume=False)
            self.assertFalse(reloaded_false.volume_normalized)
            np.testing.assert_allclose(reloaded_false.get_data(), 1.5 * vol, rtol=1e-9)
            # Chained arithmetic (step1.cube - CHGCAR_B) must yield 1.5 - 0.5 = 1.0
            step2 = combine_volumetric_grids([reloaded, load_volumetric_grid(p_b)], [1.0, -1.0])
            np.testing.assert_allclose(step2.get_data(), 1.0, atol=1e-9)
            # .cube -> CHGCAR round-trip preserves density values
            back_chg = load_volumetric_grid(write_volumetric_grid(tdp / "CHGCAR_out", reloaded, fmt="chgcar"))
            np.testing.assert_allclose(back_chg.get_data(), 1.5, rtol=1e-9)

            # 2. LOCPOT -> .cube preserves units='eV' so work function raises no unit warning
            loc = _locpot_grid()
            p_loc_cube = write_volumetric_grid(tdp / "locpot_diff.cube", loc)
            loc_back = load_volumetric_grid(p_loc_cube)
            self.assertEqual(loc_back.units, "eV")
            self.assertFalse(loc_back.volume_normalized)
            self.assertEqual(loc_back.pbc_grid, (True, True, True))
            self.assertEqual(loc_back.to_summary_dict()["units"], "eV")
            prof = planar_average(loc_back, axis=2)
            self.assertEqual(prof.unit, "eV")
            wf = compute_work_function(prof, fermi_ev=-0.35, structure=_slab_structure())
            self.assertEqual(wf.warnings, [])
            self.assertAlmostEqual(wf.work_function_ev, 5.20, places=5)


# ---------------------------------------------------------------------------
# Schema and project integration
# ---------------------------------------------------------------------------

SLAB_POSCAR = """slab
1.0
8.0 0.0 0.0
0.0 8.0 0.0
0.0 0.0 20.0
Pt C O
4 1 1
Cartesian
0.0 0.0 10.0
4.0 0.0 10.0
0.0 4.0 10.0
4.0 4.0 10.0
2.0 2.0 12.0
2.0 2.0 13.15
"""


class TestSchemaAndProject(unittest.TestCase):
    def test_style_schema_accepts_and_rejects_lattice_planes(self) -> None:
        from atmos_studio.core.schema import SchemaValidationError, validate_dict, validate_style_dict

        planes = normalize_lattice_planes([{"hkl": [1, 1, 1]}, {"hkl": [0, 0, 1], "offset": 0.5}])
        style = {"schema_version": "1.0", "lattice_planes": planes}
        self.assertEqual(validate_style_dict(style)["lattice_planes"], planes)
        self.assertEqual(validate_dict({"schema_version": "1.0", "lattice_planes": []})["lattice_planes"], [])
        self.assertEqual(validate_style_dict({"schema_version": "1.0", "lattice_planes": [{"hkl": [1, 0, 0]}]})["lattice_planes"], [{"hkl": [1, 0, 0]}])
        for bad in (
            [{"hkl": [0, 0, 0]}],
            [{"hkl": [1.5, 0, 0]}],
            [{"hkl": [1, 0]}],
            [{"hkl": [1, 0, 0], "alpha": 1.5}],
            [{"hkl": [1, 0, 0], "color": "#12345"}],
            [{"hkl": [1, 0, 0], "tint": "#123456"}],
            [{"offset": 1.0}],
        ):
            with self.assertRaises(SchemaValidationError, msg=repr(bad)):
                validate_style_dict({"schema_version": "1.0", "lattice_planes": bad})

    def test_project_round_trip_and_empty_omitted(self) -> None:
        from atmos_studio.core.project import build_project_dict, evaluate_project, load_project, read_unit_frames, save_project

        planes = normalize_lattice_planes([{"hkl": [1, 1, 1], "offset": 0.5, "label": "(111) termination"}])
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = tdp / "slab.vasp"
            src.write_text(SLAB_POSCAR, encoding="utf-8")
            unit = read_unit_frames(src)[0]
            for name, style_planes in (("with.atmos.json", planes), ("empty.atmos.json", [])):
                ppath = tdp / name
                proj = build_project_dict(
                    project_path=ppath,
                    source_path=src,
                    unit_structure=unit,
                    presentation={"style": {"schema_version": "1.0", "lattice_planes": style_planes}},
                )
                save_project(ppath, proj)
                raw = json.loads(ppath.read_text(encoding="utf-8"))
                self.assertEqual(raw["presentation"]["style"]["lattice_planes"], style_planes)
                self.assertEqual(load_project(ppath)["presentation"]["style"]["lattice_planes"], style_planes)
                ev = evaluate_project(ppath)
                if style_planes:
                    self.assertEqual(ev.style["lattice_planes"], planes)
                else:
                    self.assertNotIn("lattice_planes", ev.style)


if __name__ == "__main__":
    unittest.main()
