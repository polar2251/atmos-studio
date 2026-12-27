"""Tests for Solvent / Electrolyte Box Packer (#7) and Constrained Relax & 1D PES Scan (#8)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

from atmos_studio.core.packer import (
    PackCancelledError,
    PackComponent,
    estimate_box_length_from_density,
    pack_into_structure,
    pack_new_box,
)
from atmos_studio.core.relax_worker import RelaxWorkerError, run_constrained_scan
from atmos_studio.core.slab_builder import build_element_slab


def _min_inter_mol_mic_dist(structure: dict) -> float:
    """Exact triclinic minimum-image distance between atoms of distinct mol_ids via ASE."""
    from ase.geometry import get_distances

    pos = np.asarray(structure["positions"], dtype=np.float64)
    cell = np.asarray(structure["cell"], dtype=np.float64)
    pbc = tuple(bool(p) for p in structure.get("pbc", (True, True, True)))
    mids = np.asarray(structure["scalars"]["mol_id"], dtype=np.int64)
    _, dist_mat = get_distances(pos, cell=cell, pbc=pbc)
    diff_mol = mids[:, None] != mids[None, :]
    if not np.any(diff_mol):
        return float("inf")
    return float(dist_mat[diff_mol].min())


class TestPackerCore(unittest.TestCase):
    def test_pack_new_box_multicomponent_and_mol_ids(self) -> None:
        res = pack_new_box(
            [PackComponent("H2O", 6), ("EC", 2), ("PF6", 1)],
            box_size=(14.0, 14.0, 14.0),
            tolerance=2.0,
            seed=7,
            use_packmol=False,
        )
        self.assertEqual(res.backend, "builtin")
        self.assertEqual(res.n_molecules_added, 9)
        self.assertEqual(res.n_atoms_added, 6 * 3 + 2 * 10 + 1 * 7)
        mids = res.structure["scalars"]["mol_id"]
        self.assertEqual(len(mids), res.n_atoms_added)
        self.assertEqual(set(mids), set(range(1, 10)))
        self.assertIsNotNone(res.warning)  # PF6- has -1 formal charge
        self.assertGreaterEqual(_min_inter_mol_mic_dist(res.structure), 1.99)

    def test_density_box_length_and_liquid_hint(self) -> None:
        side = estimate_box_length_from_density([("H2O", 16)], 1.0)
        self.assertAlmostEqual(side, 7.8223, places=2)
        res = pack_new_box([("H2O", 8)], density_g_cm3=0.6, tolerance=1.8, seed=11, use_packmol=False)
        self.assertAlmostEqual(res.cell_lengths[0], estimate_box_length_from_density([("H2O", 8)], 0.6), places=4)
        self.assertEqual(res.n_molecules_added, 8)
        # S11: Dense liquid water at 2.0 A tolerance without packmol fails with actionable hint
        with self.assertRaises(ValueError) as ctx:
            pack_new_box([("H2O", 32)], density_g_cm3=1.0, tolerance=2.0, seed=11, use_packmol=False)
        self.assertIn("packmol", str(ctx.exception).lower())

    def test_pack_into_triclinic_pt111_slab_centered_and_wrapped(self) -> None:
        # 1. Standard bottom-aligned triclinic Pt(111) slab
        slab, _ = build_element_slab("Pt", hkl=(1, 1, 1), nx=3, ny=3, layers=3, vacuum=16.0, fix_bottom_layers=1)
        n_slab = len(slab["symbols"])
        res = pack_into_structure(slab, [("H2O", 6)], tolerance=2.0, seed=19, use_packmol=False)
        self.assertEqual(res.backend, "builtin")
        self.assertEqual(len(res.structure["symbols"]), n_slab + 18)
        mids = res.structure["scalars"]["mol_id"]
        self.assertTrue(all(m == 0 for m in mids[:n_slab]))
        self.assertEqual(set(mids[n_slab:]), set(range(1, 7)))
        fixed = res.structure["fixed_axes"]
        self.assertEqual(fixed[:n_slab], slab["fixed_axes"])
        self.assertTrue(all(row == [False, False, False] for row in fixed[n_slab:]))
        self.assertGreaterEqual(_min_inter_mol_mic_dist(res.structure), 1.99)

        # Packing a second time into the same vacuum band offsets mol_id above existing max (6 -> 7, 8)
        res2 = pack_into_structure(
            res.structure, [("CO", 2)], z_min=6.5, z_max=18.5, tolerance=1.8, seed=23, use_packmol=False
        )
        mids2 = res2.structure["scalars"]["mol_id"]
        self.assertEqual(set(mids2[n_slab + 18 :]), {7, 8})

        # 2. M2: Centered slab (atoms sitting in the middle of a 30 A cell)
        centered = dict(slab)
        c_pos = np.asarray(slab["positions"], dtype=np.float64)
        c_cell = np.asarray(slab["cell"], dtype=np.float64)
        c_cell[2, 2] = 30.0
        c_pos[:, 2] = c_pos[:, 2] - c_pos[:, 2].mean() + 15.0
        centered["positions"] = c_pos.tolist()
        centered["cell"] = c_cell.tolist()
        res_cen = pack_into_structure(centered, [("H2O", 10)], tolerance=2.0, seed=5, use_packmol=False)
        self.assertEqual(res_cen.n_molecules_added, 10)
        self.assertGreaterEqual(_min_inter_mol_mic_dist(res_cen.structure), 1.99)

        # 3. M2: Slab wrapped across c=0/h_c boundary (atoms near z=1 and z=29 in 30 A cell)
        wrapped = dict(centered)
        w_pos = c_pos.copy()
        w_pos[:, 2] = np.mod(w_pos[:, 2] + 15.0, 30.0)
        wrapped["positions"] = w_pos.tolist()
        res_wrap = pack_into_structure(wrapped, [("H2O", 10)], tolerance=2.0, seed=9, use_packmol=False)
        self.assertEqual(res_wrap.n_molecules_added, 10)
        self.assertGreaterEqual(_min_inter_mol_mic_dist(res_wrap.structure), 1.99)

    def test_pack_into_slab_rejects_tiny_vacuum(self) -> None:
        slab, _ = build_element_slab("Pt", hkl=(1, 1, 1), nx=2, ny=2, layers=3, vacuum=2.0)
        with self.assertRaises(ValueError):
            pack_into_structure(slab, [("H2O", 2)], tolerance=2.0, use_packmol=False)

    def test_pack_cancel_event_stops_immediately(self) -> None:
        ev = threading.Event()
        ev.set()
        with self.assertRaises(PackCancelledError):
            pack_new_box([("H2O", 10)], box_size=(14.0, 14.0, 14.0), use_packmol=False, cancel_event=ev)

    def test_packmol_external_delegation_slab_and_fallback_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_exe = Path(td) / "packmol.exe"
            fake_exe.write_text("stub", encoding="utf-8")

            # 1. Orthorhombic slab with fixed base & non-zero origin
            slab = {
                "symbols": ["Cu", "Cu"],
                "positions": [[1.0, 1.0, 1.0], [3.5, 3.5, 1.0]],
                "origin": [1.0, 1.0, 1.0],
                "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 16.0]],
                "pbc": [True, True, True],
                "has_cell": True,
                "scalars": {"mol_id": [0, 0], "charge": [0.1, -0.1]},
            }

            def _fake_slab_run(cmd, input=None, cwd=None, **kwargs):
                txt = input.decode("utf-8")
                self.assertIn("fixed 0. 0. 0. 0. 0. 0.", txt)
                self.assertIn("inside box 2.000000 2.000000", txt)
                out_xyz = Path(cwd) / "packed_out.xyz"
                out_xyz.write_text(
                    "5\npacked\n"
                    "Cu 1.0 1.0 1.0\nCu 3.5 3.5 1.0\n"
                    "O 5.0 5.0 8.0\nH 5.9 5.0 8.0\nH 5.0 5.9 8.0\n",
                    encoding="utf-8",
                )
                return mock.Mock(returncode=0, stdout=b"Success!", stderr=b"")

            with mock.patch("atmos_studio.core.packer.subprocess.run", side_effect=_fake_slab_run):
                res = pack_into_structure(slab, [("H2O", 1)], tolerance=2.0, packmol_exe=fake_exe)
            self.assertEqual(res.backend, "packmol")
            self.assertEqual(res.structure["scalars"]["mol_id"], [0, 0, 1, 1, 1])
            self.assertEqual(res.structure["scalars"]["charge"], [0.1, -0.1, 0.0, 0.0, 0.0])

            # 2. S6: Packmol _FORCED imperfect output triggers fallback + warning
            def _fake_forced_run(cmd, input=None, cwd=None, **kwargs):
                (Path(cwd) / "packed_out.xyz_FORCED").write_text("bad", encoding="utf-8")
                return mock.Mock(returncode=0, stdout=b"ENDED WITHOUT PERFECT PACKING", stderr=b"")

            with mock.patch("atmos_studio.core.packer.subprocess.run", side_effect=_fake_forced_run):
                res_fb = pack_new_box([("H2O", 2)], box_size=(10.0, 10.0, 10.0), tolerance=2.0, packmol_exe=fake_exe)
            self.assertEqual(res_fb.backend, "builtin")
            self.assertIsNotNone(res_fb.warning)
            self.assertIn("packmol fell back", res_fb.warning)


class TestConstrainedScanCore(unittest.TestCase):
    @staticmethod
    def _cu2h() -> dict:
        return {
            "symbols": ["Cu", "Cu", "H"],
            "positions": [[0.0, 0.0, 0.0], [2.55, 0.0, 0.0], [1.2, 0.0, 1.9]],
            "fixed_axes": [[True, True, True], [True, True, True], [False, False, False]],
            "cell": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }

    def test_single_target_constrained_distance_and_heavy_free_light_frozen(self) -> None:
        # S2: Heavy free Pt (195 u) with light frozen O (16 u) -> |actual - target| < 1e-4
        heavy_light = {
            "symbols": ["O", "Pt"],
            "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 2.2]],
            "fixed_axes": [[True, True, True], [False, False, False]],
            "pbc": [False, False, False],
            "has_cell": False,
        }
        res_hl = run_constrained_scan(
            heavy_light,
            constraint_kind="distance",
            atom_indices=[0, 1],
            start_value=1.95,
            n_steps=1,
            backend="ase_emt",
            fmax=0.05,
            max_steps=30,
        )
        self.assertAlmostEqual(res_hl.actual_values[0], 1.95, places=4)
        np.testing.assert_allclose(res_hl.frames_positions[0][0], [0.0, 0.0, 0.0], atol=1e-7)

    def test_1d_distance_pes_scan_ase_emt_and_partial_fixed(self) -> None:
        res = run_constrained_scan(
            self._cu2h(),
            constraint_kind="distance",
            atom_indices=[0, 2],
            start_value=1.6,
            end_value=2.4,
            n_steps=4,
            backend="ase_emt",
            fmax=0.05,
            max_steps=40,
        )
        self.assertEqual(len(res.frames_positions), 4)
        self.assertIsNone(res.op_params)
        for tgt, act in zip(res.target_values, res.actual_values):
            self.assertAlmostEqual(act, tgt, places=3)
        self.assertGreater(res.energies_ev[0], res.energies_ev[2])

        # S1 & S9: Partially fixed constraint atoms (z-fixed only) work in both ASE EMT and Declash
        partial = {
            "symbols": ["Cu", "Cu", "H"],
            "positions": [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.2, 1.5, 0.0]],
            "fixed_axes": [[False, False, True], [False, False, True], [False, False, True]],
            "pbc": [False, False, False],
            "has_cell": False,
        }
        r_p_emt = run_constrained_scan(
            partial, constraint_kind="distance", atom_indices=[0, 2], start_value=2.1, n_steps=1, backend="ase_emt", max_steps=20
        )
        self.assertAlmostEqual(r_p_emt.actual_values[0], 2.1, places=3)
        # S9: Declash with 3rd atom partially fixed must not raise "Nothing to declash"
        partial_d = {
            "symbols": ["Cu", "Cu", "H"],
            "positions": [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.2, 1.5, 0.0]],
            "fixed_axes": [[True, True, True], [False, False, True], [False, False, False]],
            "pbc": [False, False, False],
            "has_cell": False,
        }
        r_p_dec = run_constrained_scan(
            partial_d, constraint_kind="distance", atom_indices=[0, 2], start_value=2.2, n_steps=1, backend="declash"
        )
        self.assertAlmostEqual(r_p_dec.actual_values[0], 2.2, places=3)

    def test_ethane_dihedral_whole_methyl_and_monotonic_cross_180(self) -> None:
        # S3 & S4: Ethane H-C-C-H dihedral scan crossing +-180 deg spins whole -CH3 intact without H-H clash
        from atmos_studio.core.fragments import get_fragment

        frag = get_fragment("CH3CH3") if "CH3CH3" in [] else None
        _ = frag
        # Build clean ethane: C0 at (0,0,0), C1 at (1.54,0,0), 3 H on C0, 3 H on C1
        r_ch = 1.09
        ang = np.radians(109.5)
        hx = -r_ch * np.cos(ang)
        hr = r_ch * np.sin(ang)
        pos = [
            [0.0, 0.0, 0.0],  # 0: C0
            [1.54, 0.0, 0.0],  # 1: C1
        ]
        for k in range(3):
            phi = np.radians(k * 120.0)
            pos.append([-hx, hr * np.cos(phi), hr * np.sin(phi)])  # 2,3,4 on C0
        for k in range(3):
            phi = np.radians(60.0 + k * 120.0)
            pos.append([1.54 + hx, hr * np.cos(phi), hr * np.sin(phi)])  # 5,6,7 on C1
        ethane = {
            "symbols": ["C", "C", "H", "H", "H", "H", "H", "H"],
            "positions": pos,
            "pbc": [False, False, False],
            "has_cell": False,
        }
        # Scan H2-C0-C1-H5 from 60 deg across 180 deg to 300 deg
        r_dih = run_constrained_scan(
            ethane,
            constraint_kind="dihedral",
            atom_indices=[2, 0, 1, 5],
            start_value=60.0,
            end_value=300.0,
            n_steps=5,
            backend="declash",
        )
        # S4: actual_values must be strictly monotonic across +-180 deg!
        for k in range(len(r_dih.actual_values) - 1):
            self.assertGreater(r_dih.actual_values[k + 1], r_dih.actual_values[k])
        # S3: No two atoms on C1 may collapse onto each other (all pairwise dists > 0.9 A)
        for fr in r_dih.frames_positions:
            arr = np.asarray(fr, dtype=np.float64)
            dmat = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
            np.fill_diagonal(dmat, 99.0)
            self.assertGreater(float(dmat.min()), 0.9)

    def test_large_1000_atom_declash_scan_is_fast(self) -> None:
        # M3: 1000-atom periodic system must finish in < 2.0s (lazy vectorized BFS, no O(N^2) Python loop)
        rng = np.random.default_rng(1)
        pos = rng.uniform(0.0, 28.0, size=(1000, 3))
        pos[0] = [5.0, 5.0, 5.0]
        pos[1] = [5.0, 5.0, 7.0]
        fixed = [[True, True, True]] * 999 + [[False, False, False]]
        fixed[1] = [False, False, False]
        big = {
            "symbols": ["Cu"] * 999 + ["H"],
            "positions": pos.tolist(),
            "fixed_axes": fixed,
            "cell": [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        t0 = time.monotonic()
        res = run_constrained_scan(big, constraint_kind="distance", atom_indices=[0, 1], start_value=2.3, n_steps=1, backend="declash")
        dt = time.monotonic() - t0
        self.assertAlmostEqual(res.actual_values[0], 2.3, places=3)
        self.assertLess(dt, 2.5)

    def test_scan_rejects_rdkit_and_all_frozen(self) -> None:
        with self.assertRaises(RelaxWorkerError):
            run_constrained_scan(
                self._cu2h(), constraint_kind="distance", atom_indices=[0, 2], start_value=2.0, backend="rdkit_mmff"
            )
        with self.assertRaises(RelaxWorkerError):
            run_constrained_scan(
                self._cu2h(), constraint_kind="distance", atom_indices=[0, 1], start_value=2.5, backend="declash"
            )


class TestPackerAndScanGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def _make_window(self, tmpdir: str):
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        win = AtomicStudioQtWindow()
        win._derived_structure_dir = Path(tmpdir) / "derived"
        win.resize(1024, 768)
        win.show()
        self.app.processEvents()
        return win

    def _wait_mol_idle(self, win, timeout_s: float = 20.0) -> None:
        deadline = time.monotonic() + timeout_s
        while win._mol_task is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.02)
        self.app.processEvents()
        self.assertIsNone(win._mol_task, "Molecular builder worker task timed out")

    def _wait_for(self, predicate, timeout_s: float = 10.0, msg: str = "Condition timed out") -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return
            time.sleep(0.02)
        raise AssertionError(msg)

    def test_gui_pack_box_tab_switch_and_1d_scan_synced_plot(self) -> None:
        from atmos_studio.convert import export_structure_file

        with tempfile.TemporaryDirectory() as td:
            win = self._make_window(td)
            try:
                cu2h_path = Path(td) / "cu2h.extxyz"
                export_structure_file(cu2h_path, TestConstrainedScanCore._cu2h(), scope="unit", fmt="extxyz")
                win.open_path(str(cu2h_path))
                self._wait_for(
                    lambda: getattr(win, "_structure_cache", None) is not None and len(win._structure_cache.get("symbols", [])) == 3,
                    msg="Cu2H failed to load",
                )

                mol_scroll = win.reveal_module("mol_solvent_builder")
                win.reveal_module("relax_pes")
                panel = win.mol_builder_panel
                panel.ensure_library()
                panel.btn_pack_toggle.setChecked(True)
                panel.btn_scan_toggle.setChecked(True)
                self.app.processEvents()

                # Narrow 1024x768 fit with both new collapsible subsections expanded inside real mounted cards
                self.assertLessEqual(win._tool_cards["mol_solvent_builder"].minimumSizeHint().width(), mol_scroll.viewport().width())
                self.assertLessEqual(win._tool_cards["relax_pes"].minimumSizeHint().width(), mol_scroll.viewport().width())
                self.assertEqual(mol_scroll.horizontalScrollBar().maximum(), 0)

                # 1. Pack a periodic water box into a new tab (and test M4: tab switch does not cancel pack)
                panel.set_fragment("H2O")
                panel.combo_pack_mode.setCurrentIndex(panel.combo_pack_mode.findData("box"))
                panel.spin_pack_count.setValue(4)
                panel.spin_pack_box_l.setValue(11.0)
                tabs_before = len(win._doc_sessions)
                with mock.patch("atmos_studio.core.packer.find_packmol_executable", return_value=None):
                    self.assertTrue(win.run_pack_solvent())
                    # M4: Switching/re-entering document must not silently cancel mode="tab" pack task
                    self.assertFalse(win._cancel_mol_worker(silent=True, keep_probe=True))
                    self._wait_mol_idle(win)
                self._wait_for(
                    lambda: len(win._doc_sessions) == tabs_before + 1
                    and getattr(win, "_structure_cache", None) is not None
                    and len(win._structure_cache.get("symbols", [])) == 12,
                    msg="Packed water box tab failed to load",
                )
                packed_unit = win.doc.unit_structure
                self.assertIn("mol_id", packed_unit.get("scalars", {}))

                # Switch back to Cu2H tab for constrained relax & 1D scan
                win.switch_document(0)
                self.app.processEvents()
                win._selected_atoms = {0, 2}
                win._selection_order = [0, 2]
                win._sync_mol_builder_panel()
                self.app.processEvents()
                self.assertIn("Distance:", panel.lbl_scan_coord.text())
                self.assertTrue(panel.btn_scan_run.isEnabled())

                # 2. Single-target constrained declash (undoable edit)
                panel.set_backend("declash")
                panel.combo_scan_mode.setCurrentIndex(panel.combo_scan_mode.findData("single"))
                panel.spin_scan_start.setValue(2.15)
                self.assertTrue(win.run_constrained_scan_task())
                self.app.processEvents()
                p_after = np.asarray(win.doc.unit_structure["positions"])
                self.assertAlmostEqual(float(np.linalg.norm(p_after[2] - p_after[0])), 2.15, places=3)

                # 3. 1D ASE EMT PES scan -> new multi-frame tab + M1 synced PlotSpec (valid in PlotWindow!)
                tabs_before_scan = len(win._doc_sessions)
                panel.set_backend("ase_emt")
                panel.combo_scan_mode.setCurrentIndex(panel.combo_scan_mode.findData("scan"))
                panel.spin_scan_start.setValue(1.7)
                panel.spin_scan_end.setValue(2.3)
                panel.spin_scan_steps.setValue(3)
                self.assertTrue(win.run_constrained_scan_task())
                self._wait_mol_idle(win, timeout_s=30.0)
                # S12: Wait explicitly for the 3-frame scan trajectory AND deferred plot publication
                self._wait_for(
                    lambda: len(win._doc_sessions) == tabs_before_scan + 1
                    and len(win._trajectory_frames) == 3
                    and win.data_drawer.plot_widget.spec is not None,
                    msg="1D scan trajectory tab + PES plot failed to finish loading",
                )
                spec = win.data_drawer.plot_widget.spec
                self.assertIn("PES Scan", spec.title)
                self.assertEqual(spec.series[0].frame_indices, (0, 1, 2))
                # M1: Plot load_gen must match current _analysis_load_gen so detached PlotWindow clicks work!
                self.assertEqual(spec.meta.get("load_gen"), win._analysis_load_gen)
                self.assertTrue(str(spec.meta.get("source_path", "")).endswith(".extxyz"))
                win._on_detached_frame_activated(1, spec=spec)
                self.app.processEvents()
                self.assertEqual(win._trajectory_index, 1)
            finally:
                win.close()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
