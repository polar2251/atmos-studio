"""Black-box acceptance & regression tests for Carbon Council S1 physics, units, PBC, and I/O P0 fixes."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from atmos_studio.convert import (
    atoms_to_neutral_dict,
    export_structure_file,
    fixed_axes_constraints,
    fixed_axes_from_atoms,
    neutral_dict_to_atoms,
    read_structure,
)
from atmos_studio.core.analysis import compute_rdf
from atmos_studio.core.diagnostics import classify_system, diagnose_structure
from atmos_studio.core.edit_tools import minimum_image
from atmos_studio.core.isosurface import (
    BOHR_TO_ANGSTROM,
    VolumetricGrid,
    load_volumetric_grid,
    parse_cube_text,
    parse_vasp_grid_text,
)
from atmos_studio.core.packer import pack_into_structure
from atmos_studio.core.pbc import mic as pbc_mic
from atmos_studio.core.topology import CHEMICAL_V2, BondRules, compute_neighbor_lists
from atmos_studio.core.volumetric_ops import (
    combine_volumetric_grids,
    write_volumetric_grid,
)


def _make_cube_text(
    data: np.ndarray,
    cell: np.ndarray,
    *,
    symbols: tuple[str, ...] = ("Pt",),
    positions_ang: np.ndarray | None = None,
    origin_ang: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> str:
    """Construct a standard Gaussian .cube (atomic units: Bohr & e/Bohr^3, no ATMOS header)."""
    from atmos_studio.core.isosurface import _ATOMIC_SYMBOLS

    nx, ny, nz = data.shape
    b = 1.0 / BOHR_TO_ANGSTROM
    pos = np.zeros((len(symbols), 3), dtype=np.float64) if positions_ang is None else np.asarray(positions_ang, dtype=np.float64)
    lines = [
        "Gaussian cube test grid",
        "OUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z",
        f"{len(symbols):5d} {origin_ang[0] * b:18.12f} {origin_ang[1] * b:18.12f} {origin_ang[2] * b:18.12f}",
        f"{nx:5d} {cell[0, 0] / nx * b:18.12f} {cell[0, 1] / nx * b:18.12f} {cell[0, 2] / nx * b:18.12f}",
        f"{ny:5d} {cell[1, 0] / ny * b:18.12f} {cell[1, 1] / ny * b:18.12f} {cell[1, 2] / ny * b:18.12f}",
        f"{nz:5d} {cell[2, 0] / nz * b:18.12f} {cell[2, 1] / nz * b:18.12f} {cell[2, 2] / nz * b:18.12f}",
    ]
    for sym, p in zip(symbols, pos):
        z = _ATOMIC_SYMBOLS.index(sym)
        lines.append(f"{z:5d} {float(z):12.6f} {p[0] * b:18.12f} {p[1] * b:18.12f} {p[2] * b:18.12f}")
    flat = data.reshape(nx * ny, nz)
    for row in flat:
        for i in range(0, nz, 6):
            lines.append(" ".join(f"{v:.12E}" for v in row[i : i + 6]))
    return "\n".join(lines) + "\n"


def _make_chgcar_text(
    data_e: np.ndarray,
    cell: np.ndarray,
    *,
    symbols: tuple[str, ...] = ("Pt",),
    positions_frac: np.ndarray | None = None,
) -> str:
    """Construct a VASP5 CHGCAR string storing ``rho * V_cell`` in Fortran order."""
    nx, ny, nz = data_e.shape
    pos = np.zeros((len(symbols), 3), dtype=np.float64) if positions_frac is None else np.asarray(positions_frac, dtype=np.float64)
    species: list[str] = []
    counts: list[int] = []
    for s in symbols:
        if species and species[-1] == s:
            counts[-1] += 1
        else:
            species.append(s)
            counts.append(1)
    lines = [
        "Synthetic CHGCAR",
        "   1.0",
        *[f"  {row[0]:16.10f}  {row[1]:16.10f}  {row[2]:16.10f}" for row in cell],
        "   " + " ".join(species),
        "   " + " ".join(str(c) for c in counts),
        "Direct",
        *[f"  {p[0]:.8f}  {p[1]:.8f}  {p[2]:.8f}" for p in pos],
        "",
        f"  {nx}  {ny}  {nz}",
    ]
    flat = data_e.reshape(-1, order="F")
    for i in range(0, flat.size, 5):
        lines.append(" ".join(f"{v:.10E}" for v in flat[i : i + 5]))
    return "\n".join(lines) + "\n"


def _bcc_structure(a: float = 2.87, rep: int = 1, sym: str = "Fe") -> dict:
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float64)
    pts = [(basis + np.array([ix, iy, iz])) * a for ix in range(rep) for iy in range(rep) for iz in range(rep)]
    pos = np.vstack(pts)
    L = a * rep
    return {
        "symbols": [sym] * len(pos),
        "positions": pos.tolist(),
        "cell": [[L, 0.0, 0.0], [0.0, L, 0.0], [0.0, 0.0, L]],
        "pbc": [True, True, True],
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
        "uids": list(range(len(pos))),
    }


def _bruteforce_triclinic_mic(vec: np.ndarray, cell: np.ndarray, pbc: tuple[bool, bool, bool]) -> np.ndarray:
    """Exact integer lattice search reference over [-10, 10] shifts on periodic axes."""
    axes = [np.arange(-10, 11, dtype=np.float64) if p else np.zeros(1, dtype=np.float64) for p in pbc]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    cands = vec[None, :] - grid @ cell
    idx = int(np.argmin(np.einsum("ij,ij->i", cands, cands)))
    return cands[idx]


class TestCarbonCouncilS1Physics(unittest.TestCase):
    # 1. .cube (e/Bohr^3) <-> CHGCAR (e) unit accuracy & round-trip + grid arithmetic
    def test_cube_chgcar_unit_accuracy_and_grid_arithmetic(self) -> None:
        cell = np.diag([5.0, 5.0, 5.0])  # V_cell = 125 A^3
        v_cell = float(abs(np.linalg.det(cell)))
        bohr3 = BOHR_TO_ANGSTROM ** 3
        rho_ang = 0.25  # physical density in e/A^3

        # Standard Gaussian .cube stores e/Bohr^3 = (e/A^3) * BOHR_TO_ANGSTROM**3
        cube_raw_vals = np.full((4, 4, 4), rho_ang * bohr3, dtype=np.float64)
        cube_text = _make_cube_text(cube_raw_vals, cell, symbols=("Pt",), positions_ang=np.array([[2.5, 2.5, 2.5]]))
        g_cube_raw = parse_cube_text(cube_text, normalize_volume=False)
        self.assertEqual(g_cube_raw.metadata.get("unit_scaling"), "bohr_density")
        np.testing.assert_allclose(g_cube_raw.get_data(normalize_volume=False), rho_ang * bohr3, rtol=1e-9)
        np.testing.assert_allclose(g_cube_raw.get_data(normalize_volume=True), rho_ang, rtol=1e-9)

        g_cube_norm = parse_cube_text(cube_text, normalize_volume=True)
        self.assertTrue(g_cube_norm.volume_normalized)
        self.assertEqual(g_cube_norm.units, "e/A^3")
        np.testing.assert_allclose(g_cube_norm.get_data(), rho_ang, rtol=1e-9)

        # VASP CHGCAR stores e = (e/A^3) * V_cell
        chg_raw_vals = np.full((4, 4, 4), rho_ang * v_cell, dtype=np.float64)
        chg_text = _make_chgcar_text(chg_raw_vals, cell, symbols=("Pt",), positions_frac=np.array([[0.5, 0.5, 0.5]]))
        g_chg_norm = parse_vasp_grid_text(chg_text, fmt="chgcar", normalize_volume=True)
        g_chg_raw = parse_vasp_grid_text(chg_text, fmt="chgcar", normalize_volume=False)
        self.assertEqual(g_chg_norm.metadata.get("unit_scaling"), "vasp_charge_vol")
        np.testing.assert_allclose(g_chg_norm.get_data(), rho_ang, rtol=1e-9)
        np.testing.assert_allclose(g_chg_raw.get_data(), rho_ang * v_cell, rtol=1e-9)
        np.testing.assert_allclose(g_chg_raw.get_data(normalize_volume=True), rho_ang, rtol=1e-9)

        # Cross-format round-trip: Gaussian .cube -> CHGCAR -> .cube preserves e/A^3 & total electrons
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_chg_out = write_volumetric_grid(tdp / "CHGCAR_from_cube", g_cube_norm, fmt="chgcar")
            reloaded_chg = load_volumetric_grid(p_chg_out, fmt="chgcar", normalize_volume=True)
            np.testing.assert_allclose(reloaded_chg.get_data(), rho_ang, rtol=1e-9)
            reloaded_chg_e = load_volumetric_grid(p_chg_out, fmt="chgcar", normalize_volume=False)
            np.testing.assert_allclose(reloaded_chg_e.get_data(), rho_ang * v_cell, rtol=1e-9)

            p_cube_out = write_volumetric_grid(tdp / "from_chg.cube", g_chg_norm, fmt="cube")
            reloaded_cube = load_volumetric_grid(p_cube_out, fmt="cube")
            np.testing.assert_allclose(reloaded_cube.get_data(normalize_volume=True), rho_ang, rtol=1e-9)

            # Cross-format combine_volumetric_grids: Gaussian .cube (2*rho) - CHGCAR (rho) == rho
            g_cube_2x = parse_cube_text(
                _make_cube_text(cube_raw_vals * 2.0, cell, symbols=("Pt",), positions_ang=np.array([[2.5, 2.5, 2.5]])),
                normalize_volume=False,
            )
            diff_bohr_ref = combine_volumetric_grids([g_cube_2x, g_chg_norm], [1.0, -1.0])
            np.testing.assert_allclose(diff_bohr_ref.get_data(normalize_volume=False), rho_ang * bohr3, rtol=1e-9)
            np.testing.assert_allclose(diff_bohr_ref.get_data(normalize_volume=True), rho_ang, rtol=1e-9)

            diff_chg_ref = combine_volumetric_grids([g_chg_norm, g_cube_raw], [2.0, -1.0])
            np.testing.assert_allclose(diff_chg_ref.get_data(normalize_volume=True), rho_ang, rtol=1e-9)

            # Exercise VolumetricAnalysisControllerMixin.compute_grid_arithmetic when PySide6 is installed
            from atmos_studio.qt_gui import HAS_PYSIDE6

            if HAS_PYSIDE6:
                from atmos_studio.qt_gui.volumetric_controller import (
                    VolumetricAnalysisControllerMixin,
                )

                p_a = tdp / "A.cube"
                p_b = tdp / "CHGCAR_B"
                p_a.write_text(
                    _make_cube_text(cube_raw_vals * 2.0, cell, symbols=("Pt",), positions_ang=np.array([[2.5, 2.5, 2.5]])),
                    encoding="utf-8",
                )
                p_b.write_text(chg_text, encoding="utf-8")
                out_derived = tdp / "derived_delta.cube"

                class _FakeController:
                    def __init__(self) -> None:
                        self._structure_cache = {"symbols": ["Pt"], "positions": [[2.5, 2.5, 2.5]]}
                        self._volumetric_grid_cache: dict = {}
                        self._grid_arithmetic_result = None
                        self.volumetric_panel = mock.MagicMock()

                    def _derived_structure_path(self, _slug_txt: str, suffix: str = ".cube") -> Path:
                        return out_derived.with_suffix(suffix)

                    def _load_volumetric_grid_into_state(self, *_args, **_kwargs) -> bool:
                        return True

                    def _extract_isosurfaces_into_cache(self, **_kwargs) -> None:
                        return None

                    def _record_history_snapshot(self) -> None:
                        return None

                    def _request_blender_preview(self) -> None:
                        return None

                    def _sync_volumetric_panel(self) -> None:
                        return None

                    def _flash_status(self, *_args, **_kwargs) -> None:
                        return None

                host = _FakeController()
                host._volumetric_grid_for_path = VolumetricAnalysisControllerMixin._volumetric_grid_for_path.__get__(host)
                res_path = VolumetricAnalysisControllerMixin.compute_grid_arithmetic(
                    host, [p_a, p_b], [1.0, -1.0], label="delta"
                )
                self.assertTrue(res_path.is_file())
                res_grid = host._grid_arithmetic_result
                self.assertIsNotNone(res_grid)
                np.testing.assert_allclose(res_grid.get_data(normalize_volume=True), rho_ang, rtol=1e-9)

            # S1 regression: cube grid with units="eV" & empty metadata stays potential_or_scalar across combine/write
            pot_vals = np.full((4, 4, 4), -2.5, dtype=np.float64)
            step_vecs = np.vstack([cell[0] / 4.0, cell[1] / 4.0, cell[2] / 4.0])
            g_pot_a = VolumetricGrid(
                symbols=["Pt"],
                positions=np.array([[2.5, 2.5, 2.5]], dtype=np.float64),
                cell=cell,
                pbc=(True, True, True),
                origin=np.zeros(3, dtype=np.float64),
                step_vecs=step_vecs,
                data_blocks={"total": pot_vals},
                default_channel="total",
                format="cube",
                pbc_grid=(True, True, True),
                units="eV",
                volume_normalized=False,
                cell_volume=v_cell,
                metadata={},
            )
            g_pot_b = VolumetricGrid(
                symbols=["Pt"],
                positions=np.array([[2.5, 2.5, 2.5]], dtype=np.float64),
                cell=cell,
                pbc=(True, True, True),
                origin=np.zeros(3, dtype=np.float64),
                step_vecs=step_vecs,
                data_blocks={"total": np.full((4, 4, 4), -1.0, dtype=np.float64)},
                default_channel="total",
                format="cube",
                pbc_grid=(True, True, True),
                units="eV",
                volume_normalized=True,
                cell_volume=v_cell,
                metadata={},
            )
            np.testing.assert_allclose(g_pot_a.get_data(normalize_volume=True), -2.5, rtol=1e-12)
            comb_pot = combine_volumetric_grids([g_pot_a, g_pot_b], [1.0, -1.0])
            self.assertEqual(comb_pot.metadata.get("unit_scaling"), "potential_or_scalar")
            np.testing.assert_allclose(comb_pot.get_data(), -1.5, rtol=1e-12)
            p_pot_vasp = write_volumetric_grid(tdp / "CHGCAR_pot", g_pot_a, fmt="chgcar")
            reloaded_pot = load_volumetric_grid(p_pot_vasp, fmt="chgcar", normalize_volume=False)
            np.testing.assert_allclose(reloaded_pot.get_data(), -2.5, rtol=1e-9)

    # 2. Chunked CHGCAR parse speed (< 1.8 s for 180^3 synthetic grid) & vectorized .cube write
    def test_chunked_chgcar_parse_speed_and_vectorized_cube_write(self) -> None:
        n = 180
        n_vals = n * n * n  # 5,832,000 floats
        header = (
            "Synthetic 180^3 CHGCAR\n"
            "   1.0\n"
            "  10.0  0.0  0.0\n"
            "   0.0 10.0  0.0\n"
            "   0.0  0.0 10.0\n"
            "   Pt\n"
            "   1\n"
            "Direct\n"
            "  0.5  0.5  0.5\n"
            "\n"
            f"  {n}  {n}  {n}\n"
        )
        row_line = "  0.10000000000E+01  0.20000000000E+01  0.30000000000E+01  0.40000000000E+01  0.50000000000E+01\n"
        n_full_lines, rem = divmod(n_vals, 5)
        body_parts = [row_line * n_full_lines]
        if rem:
            body_parts.append(" ".join("0.10000000000E+01" for _ in range(rem)) + "\n")
        chgcar_text = header + "".join(body_parts)

        t0 = time.perf_counter()
        grid = parse_vasp_grid_text(chgcar_text, fmt="chgcar", normalize_volume=False)
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 1.8, f"180^3 chunked CHGCAR parse took {elapsed:.3f} s (>= 1.8 s)")
        arr = grid.get_data()
        self.assertEqual(arr.shape, (n, n, n))
        self.assertAlmostEqual(float(arr[0, 0, 0]), 1.0, places=9)
        self.assertAlmostEqual(float(arr[1, 0, 0]), 2.0, places=9)

        # Vectorized .cube write round-trip for both nz % 6 == 0 and nz % 6 != 0
        cell = np.diag([4.0, 4.0, 4.0])
        rng = np.random.default_rng(17)
        for shape in ((6, 6, 12), (5, 7, 10)):
            with self.subTest(shape=shape):
                data = rng.normal(size=shape)
                step_vecs = np.vstack([cell[0] / shape[0], cell[1] / shape[1], cell[2] / shape[2]])
                g_out = VolumetricGrid(
                    symbols=["Pt"],
                    positions=np.array([[2.0, 2.0, 2.0]], dtype=np.float64),
                    cell=cell,
                    pbc=(True, True, True),
                    origin=np.zeros(3, dtype=np.float64),
                    step_vecs=step_vecs,
                    data_blocks={"total": data},
                    default_channel="total",
                    format="cube",
                    pbc_grid=(True, True, True),
                    units="e/A^3",
                    volume_normalized=True,
                    cell_volume=float(abs(np.linalg.det(cell))),
                    metadata={"unit_scaling": "vasp_charge_vol", "atmos_meta": True},
                )
                with tempfile.TemporaryDirectory() as td:
                    out_p = write_volumetric_grid(Path(td) / "vec.cube", g_out, fmt="cube")
                    back = load_volumetric_grid(out_p)
                self.assertEqual(back.get_data().shape, shape)
                np.testing.assert_allclose(back.get_data(), data, rtol=1e-9, atol=1e-10)

    # 3. Periodic RDF size-invariance (2-atom BCC vs 5x5x5 250-atom) & 2D slab normalization
    def test_periodic_rdf_size_invariance_and_slab_normalization(self) -> None:
        unit = _bcc_structure(a=2.87, rep=1)
        supercell = _bcc_structure(a=2.87, rep=5)
        self.assertEqual(len(unit["symbols"]), 2)
        self.assertEqual(len(supercell["symbols"]), 250)

        rdf_unit = compute_rdf(unit, r_max=6.0, n_bins=120)
        rdf_super = compute_rdf(supercell, r_max=6.0, n_bins=120)

        self.assertTrue(rdf_unit.periodic)
        self.assertTrue(rdf_super.periodic)
        peak_unit = float(rdf_unit.r[int(np.argmax(rdf_unit.g_r))])
        peak_super = float(rdf_super.r[int(np.argmax(rdf_super.g_r))])
        self.assertAlmostEqual(peak_unit, peak_super, delta=1e-6)
        self.assertAlmostEqual(float(np.max(rdf_unit.g_r)), float(np.max(rdf_super.g_r)), delta=1e-6)
        np.testing.assert_allclose(rdf_unit.g_r, rdf_super.g_r, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(rdf_unit.coord_r, rdf_super.coord_r, rtol=1e-6, atol=1e-6)

        # 2D slab partial-PBC (pbc=[True, True, False]) normalization
        a_lat = 2.8
        slab_pos = np.array(
            [
                [ix * a_lat, iy * a_lat, iz * 2.4]
                for ix in range(3)
                for iy in range(3)
                for iz in range(2)
            ],
            dtype=np.float64,
        )
        slab_2d = {
            "symbols": ["Pt"] * len(slab_pos),
            "positions": slab_pos.tolist(),
            "cell": [[3 * a_lat, 0.0, 0.0], [0.0, 3 * a_lat, 0.0], [0.0, 0.0, 20.0]],
            "pbc": [True, True, False],
            "has_cell": True,
            "origin": [0.0, 0.0, 0.0],
        }
        rdf_slab = compute_rdf(slab_2d, r_max=6.0, n_bins=120)
        self.assertFalse(rdf_slab.periodic)
        self.assertTrue(np.all(np.isfinite(rdf_slab.g_r)))
        self.assertTrue(np.all(rdf_slab.g_r >= 0.0))
        self.assertGreater(float(np.max(rdf_slab.g_r)), 0.5)
        self.assertAlmostEqual(float(rdf_slab.coord_r[np.searchsorted(rdf_slab.r, 2.5)]), 1.0, delta=0.1)

    # 4. 2D slab (pbc=[True, True, False]) solvent packing (4/4 placed without dz=0 false clash)
    def test_2d_slab_solvent_packing_no_false_dz_clash(self) -> None:
        # Both orthogonal and sheared triclinic 2D slabs with pbc=[True, True, False]
        cells = {
            "ortho": np.array([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 22.0]]),
            "sheared_triclinic": np.array([[9.0, 0.0, 0.0], [4.5, 7.794228634, 0.0], [1.2, 0.8, 22.0]]),
        }
        for name, cell in cells.items():
            with self.subTest(cell=name):
                pts = []
                for ix in range(3):
                    for iy in range(3):
                        pts.append((ix + 0.1) / 3.0 * cell[0] + (iy + 0.1) / 3.0 * cell[1] + np.array([0.0, 0.0, 2.0]))
                slab = {
                    "symbols": ["Pt"] * len(pts),
                    "positions": np.vstack(pts).tolist(),
                    "cell": cell.tolist(),
                    "pbc": [True, True, False],
                    "has_cell": True,
                    "origin": [0.0, 0.0, 0.0],
                }
                res = pack_into_structure(
                    slab,
                    [("H2O", 4)],
                    z_min=6.0,
                    z_max=18.0,
                    tolerance=2.0,
                    seed=13,
                    use_packmol=False,
                )
                self.assertEqual(res.n_molecules_added, 4)
                self.assertEqual(len(res.structure["symbols"]), len(pts) + 12)
                mids = np.asarray(res.structure["scalars"]["mol_id"], dtype=np.int64)
                self.assertEqual(set(mids[len(pts) :]), {1, 2, 3, 4})

                # Check no inter-molecular clash under exact 2D PBC mic
                pos = np.asarray(res.structure["positions"], dtype=np.float64)
                for i in range(len(pts), len(pos)):
                    other_mask = mids[:i] != mids[i]
                    if not np.any(other_mask):
                        continue
                    disp = pbc_mic(pos[:i][other_mask] - pos[i], cell, (True, True, False))
                    d_min = float(np.min(np.linalg.norm(disp, axis=1)))
                    self.assertGreaterEqual(d_min, 1.99)

    # 5. Triclinic edit_tools.minimum_image (0 errors vs brute-force/core.pbc.mic & shape preservation)
    def test_triclinic_minimum_image_and_shape_preservation(self) -> None:
        rng = np.random.default_rng(2026)
        sheared_cells = [
            np.array([[10.0, 0.0, 0.0], [9.5, 3.2, 0.0], [0.0, 0.0, 14.0]], dtype=np.float64),
            np.array([[8.0, 2.0, 0.0], [6.5, 4.1, 1.5], [5.2, 3.4, 7.5]], dtype=np.float64),
            np.array([[6.0, 0.0, 0.0], [5.8, 2.0, 0.0], [4.0, 1.8, 12.0]], dtype=np.float64),
        ]
        for cell in sheared_cells:
            # Single 1D (3,) vector must return (1, 3)
            single = np.array([0.8, 0.9, 0.5]) @ cell
            out_single = minimum_image(single, cell)
            self.assertEqual(out_single.shape, (1, 3))
            ref_single = _bruteforce_triclinic_mic(single, cell, (True, True, True))
            self.assertAlmostEqual(float(np.linalg.norm(out_single[0])), float(np.linalg.norm(ref_single)), places=9)

            # Batch of random displacements across sheared cell
            frac_vecs = rng.uniform(-1.5, 1.5, size=(64, 3))
            vecs = frac_vecs @ cell
            for pbc in ((True, True, True), (True, True, False)):
                out_batch = minimum_image(vecs, cell, pbc=pbc)
                self.assertEqual(out_batch.shape, (64, 3))
                ref_pbc = pbc_mic(vecs, cell, pbc)
                np.testing.assert_allclose(out_batch, ref_pbc, atol=1e-9)
                for idx in range(len(vecs)):
                    ref_bf = _bruteforce_triclinic_mic(vecs[idx], cell, pbc)
                    self.assertLessEqual(
                        abs(float(np.linalg.norm(out_batch[idx])) - float(np.linalg.norm(ref_bf))),
                        1e-9,
                    )

    # 6. Non-periodic axis vacuum gate (diagnostics.diagnose_structure)
    def test_nonperiodic_axis_vacuum_gate(self) -> None:
        base_cell = [[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 12.0]]
        pts = np.array(
            [
                [ix * 3.0, iy * 3.0, iz * 2.2 + 2.0]
                for ix in range(3)
                for iy in range(3)
                for iz in range(3)
            ],
            dtype=np.float64,
        )
        # In-plane spacing is 3.0 A (< 4.5 A), while z-gap is 12 - 4.4 = 7.6 A (< min_vacuum_a=10 A).
        # With pbc=[False, False, False]: non-periodic molecule/cluster -> no VACUUM_THIN
        cluster = {
            "symbols": ["Pt"] * len(pts),
            "positions": pts.tolist(),
            "cell": base_cell,
            "pbc": [False, False, False],
            "has_cell": True,
        }
        diag_0d = diagnose_structure(cluster, min_vacuum_a=10.0)
        codes_0d = [it["code"] for it in diag_0d["issues"]]
        self.assertNotIn("VACUUM_THIN", codes_0d)
        self.assertNotIn("vacuum", diag_0d["geometry"])

        # With pbc=[True, True, False]: non-periodic z-axis -> VACUUM_THIN gated off
        slab_2d = dict(cluster, pbc=[True, True, False])
        diag_2d = diagnose_structure(slab_2d, min_vacuum_a=10.0)
        codes_2d = [it["code"] for it in diag_2d["issues"]]
        self.assertNotIn("VACUUM_THIN", codes_2d)
        self.assertNotIn("vacuum", diag_2d["geometry"])

        # Positive control: with pbc=[True, True, True], 7.6 A periodic gap < 10 A triggers VACUUM_THIN
        slab_3d = dict(cluster, pbc=[True, True, True])
        diag_3d = diagnose_structure(slab_3d, min_vacuum_a=10.0)
        codes_3d = [it["code"] for it in diag_3d["issues"]]
        self.assertIn("VACUUM_THIN", codes_3d)
        self.assertIn("vacuum", diag_3d["geometry"])

        # S1 regression: classify_system and diagnose_structure agree on 2D pbc=[True, True, False] slab_adsorbate
        slab_ads = {
            "symbols": ["Pt"] * len(pts) + ["C", "O"],
            "positions": pts.tolist() + [[1.5, 1.5, 8.0], [1.5, 1.5, 9.15]],
            "cell": base_cell,
            "pbc": [True, True, False],
            "has_cell": True,
        }
        self.assertEqual(classify_system(slab_ads), "slab_adsorbate")
        self.assertEqual(diagnose_structure(slab_ads)["system_class"], "slab_adsorbate")

    # 7. LAMMPS .data mol-id + initial_charges + negative (xlo, ylo, zlo) origin round-trip
    def test_lammps_data_mol_id_charges_and_negative_origin_roundtrip(self) -> None:
        lmp_text = (
            "LAMMPS water box with negative origin\n\n"
            "3 atoms\n"
            "2 atom types\n\n"
            "-5.0 15.0 xlo xhi\n"
            "-3.0 17.0 ylo yhi\n"
            "-2.5 17.5 zlo zhi\n\n"
            "Masses\n\n"
            "1 15.999\n"
            "2 1.008\n\n"
            "Atoms # full\n\n"
            "1 7 1 -0.834 -2.0 1.0 0.5\n"
            "2 7 2  0.417 -1.2 1.5 0.5\n"
            "3 7 2  0.417 -1.2 0.5 0.5\n"
        )
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            in_p = tdp / "water_neg.data"
            in_p.write_text(lmp_text, encoding="utf-8")

            atoms = read_structure(in_p, fmt="lammps-data", type_map="1:O,2:H", lammps_style="full")
            self.assertEqual(atoms.info.get("_atmos_origin"), [-5.0, -3.0, -2.5])

            neutral = atoms_to_neutral_dict(atoms, source=str(in_p), wrap=True)
            np.testing.assert_allclose(neutral["origin"], [-5.0, -3.0, -2.5], atol=1e-9)
            self.assertEqual(neutral["scalars"]["mol_id"], [7, 7, 7])
            np.testing.assert_allclose(neutral["scalars"]["charge"], [-0.834, 0.417, 0.417], atol=1e-6)
            # Negative coordinates inside [-5, 15] x [-3, 17] x [-2.5, 17.5] must stay unwrapped near origin
            np.testing.assert_allclose(neutral["positions"][0], [-2.0, 1.0, 0.5], atol=1e-6)

            out_p = tdp / "exported.data"
            summary = export_structure_file(out_p, neutral, scope="unit", fmt="lammps-data")
            self.assertEqual(summary["atom_count"], 3)

            atoms_back = read_structure(out_p, fmt="lammps-data", type_map="1:O,2:H", lammps_style="full")
            self.assertEqual(atoms_back.arrays["mol-id"].tolist(), [7, 7, 7])
            np.testing.assert_allclose(atoms_back.get_initial_charges(), [-0.834, 0.417, 0.417], atol=1e-6)
            expected_shifted = np.asarray(neutral["positions"], dtype=np.float64) - np.asarray(
                neutral["origin"], dtype=np.float64
            )
            np.testing.assert_allclose(atoms_back.positions, expected_shifted, atol=1e-6)
            neutral_back = atoms_to_neutral_dict(atoms_back, source=str(out_p), wrap=False)
            np.testing.assert_allclose(neutral_back["origin"], [0.0, 0.0, 0.0], atol=1e-9)
            np.testing.assert_allclose(neutral_back["positions"], expected_shifted, atol=1e-6)

            # Integer replication with wrap=True must wrap relative to non-zero origin (not [0, 0, 0])
            rep_neutral = atoms_to_neutral_dict(atoms, source=str(in_p), replicate=(2, 1, 1), wrap=True)
            np.testing.assert_allclose(rep_neutral["origin"], [-5.0, -3.0, -2.5], atol=1e-9)
            self.assertEqual(len(rep_neutral["positions"]), 6)
            np.testing.assert_allclose(rep_neutral["positions"][0], [-2.0, 1.0, 0.5], atol=1e-6)
            np.testing.assert_allclose(rep_neutral["positions"][3], [18.0, 1.0, 0.5], atol=1e-6)

            # Triclinic negative-tilt LAMMPS .data (xy < 0): origin is exact (xlo, ylo, zlo)
            tri_text = (
                "LAMMPS triclinic negative tilt\n\n"
                "2 atoms\n"
                "1 atom types\n\n"
                "-5.0 5.0 xlo xhi\n"
                "-3.0 7.0 ylo yhi\n"
                "0.0 12.0 zlo zhi\n"
                "-2.0 0.0 0.0 xy xz yz\n\n"
                "Masses\n\n"
                "1 195.084\n\n"
                "Atoms # atomic\n\n"
                "1 1 -4.0 -2.0 1.0\n"
                "2 1 -1.0  2.0 1.0\n"
            )
            tri_p = tdp / "tri_neg.data"
            tri_p.write_text(tri_text, encoding="utf-8")
            tri_atoms = read_structure(tri_p, fmt="lammps-data", type_map="1:Pt")
            self.assertEqual(tri_atoms.info.get("_atmos_origin"), [-5.0, -3.0, 0.0])
            tri_neutral = atoms_to_neutral_dict(tri_atoms, source=str(tri_p), wrap=True)
            np.testing.assert_allclose(tri_neutral["origin"], [-5.0, -3.0, 0.0], atol=1e-9)
            np.testing.assert_allclose(tri_neutral["positions"], [[-4.0, -2.0, 1.0], [-1.0, 2.0, 1.0]], atol=1e-6)
            tri_out = tdp / "tri_out.data"
            export_structure_file(tri_out, tri_neutral, scope="unit", fmt="lammps-data")
            tri_back = read_structure(tri_out, fmt="lammps-data", type_map="1:Pt")
            expected_tri_shifted = np.asarray(tri_neutral["positions"], dtype=np.float64) - np.asarray(
                tri_neutral["origin"], dtype=np.float64
            )
            np.testing.assert_allclose(tri_back.positions, expected_tri_shifted, atol=1e-6)

    # 8. ASE 3.22 multi-atom FixScaled mask (fixed_axes_constraints)
    def test_ase_322_multiatom_fix_scaled_mask(self) -> None:
        from ase import Atoms
        from ase.constraints import FixScaled

        cell = np.diag([8.0, 8.0, 16.0])
        fixed_axes = [
            [True, True, True],
            [True, True, False],
            [False, False, True],
            [True, True, False],
            [False, False, False],
        ]
        # Normal multi-atom FixScaled construction & round-trip
        cons = fixed_axes_constraints(fixed_axes, cell=cell)
        atoms = Atoms("Pt5", positions=[[0, 0, i * 2.0] for i in range(5)], cell=cell, pbc=True)
        atoms.set_constraint(cons)
        self.assertEqual(fixed_axes_from_atoms(atoms), fixed_axes)

        # Simulate ASE 3.22 scalar-only FixScaled(a=idx, ...) raising TypeError/ValueError on sequence idx
        real_fix_scaled = FixScaled

        def _ase322_fix_scaled(a, mask=(1, 1, 1), cell=None):
            if isinstance(a, (list, tuple, np.ndarray)):
                raise TypeError("ASE 3.22 scalar index required")
            return real_fix_scaled(a=a, mask=mask, cell=cell)

        with mock.patch("ase.constraints.FixScaled", side_effect=_ase322_fix_scaled):
            cons_322 = fixed_axes_constraints(fixed_axes, cell=cell)
        self.assertGreaterEqual(len(cons_322), 4)
        atoms_322 = Atoms("Pt5", positions=[[0, 0, i * 2.0] for i in range(5)], cell=cell, pbc=True)
        atoms_322.set_constraint(cons_322)
        self.assertEqual(fixed_axes_from_atoms(atoms_322), fixed_axes)

        # Full neutral_dict_to_atoms round-trip
        neutral = {
            "symbols": ["Pt"] * 5,
            "positions": [[0.0, 0.0, float(i * 2.0)] for i in range(5)],
            "cell": cell.tolist(),
            "pbc": [True, True, True],
            "has_cell": True,
            "fixed_axes": fixed_axes,
        }
        rebuilt = neutral_dict_to_atoms(neutral)
        self.assertEqual(fixed_axes_from_atoms(rebuilt), fixed_axes)

    # 9. chemical_v2 bond cutoff (M-M suppressed when anions present)
    def test_chemical_v2_bond_cutoff_suppresses_mm_with_anions(self) -> None:
        rules = BondRules(preset=CHEMICAL_V2)

        # Direct pair_range and cutoff_matrices checks
        self.assertEqual(rules.pair_range("Fe", "Fe", has_anions=True), (0.0, 0.0))
        lo_fe, hi_fe = rules.pair_range("Fe", "Fe", has_anions=False)
        self.assertEqual(lo_fe, 0.0)
        self.assertGreater(hi_fe, 2.5)

        _lo_mat, hi_mat = rules.cutoff_matrices(["Fe", "O"])
        self.assertEqual(float(hi_mat[0, 0]), 0.0)
        self.assertGreater(float(hi_mat[0, 1]), 1.8)
        self.assertLessEqual(float(hi_mat[0, 1]), 2.85)

        # Neighbor list integration: Fe-Fe at 2.5 A is suppressed when O is present, bonded when absent
        pos_oxide = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 1.4, 0.0]], dtype=np.float64)
        nbrs_oxide = compute_neighbor_lists(["Fe", "Fe", "O"], pos_oxide, rules=rules)
        self.assertNotIn(1, nbrs_oxide[0])
        self.assertNotIn(0, nbrs_oxide[1])
        self.assertIn(2, nbrs_oxide[0])
        self.assertIn(2, nbrs_oxide[1])

        nbrs_metal = compute_neighbor_lists(["Fe", "Fe"], pos_oxide[:2], rules=rules)
        self.assertEqual(nbrs_metal, [[1], [0]])


if __name__ == "__main__":
    unittest.main()
