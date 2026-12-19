"""Slice 2C · S3: Molecular Builder GUI (fragments, adsorption, new tabs), Smart Cap H ghost preview,
inline geometry edits from the Probes table, Quick Clean & Relax and SMILES → 3D (offscreen Qt)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from atmos_studio.convert import structure_uids
from atmos_studio.core.edit_tools import display_indices_for_uids
from atmos_studio.core.fragments import get_fragment
from atmos_studio.core.relax_worker import RelaxResult, RelaxWorkerError, Smiles3DResult
from atmos_studio.qt_gui import HAS_PYSIDE6

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"
NEB = EXAMPLES / "05_neb_diffusion_5frames.xyz"
CTRL = "atmos_studio.qt_gui.mol_builder_controller"


def _process_until(app, predicate, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def _same_structure(a: dict, b: dict) -> bool:
    return (
        list(map(str, a["symbols"])) == list(map(str, b["symbols"]))
        and structure_uids(dict(a)) == structure_uids(dict(b))
        and np.array_equal(np.asarray(a["positions"], dtype=float), np.asarray(b["positions"], dtype=float))
    )


def _snapshot(unit: dict) -> dict:
    return {
        "symbols": list(unit["symbols"]),
        "positions": np.asarray(unit["positions"], dtype=float).copy(),
        "uids": list(structure_uids(dict(unit))),
    }


def _write_xyz(path: Path, symbols, positions) -> Path:
    lines = [str(len(symbols)), "test molecule"]
    lines += [f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(symbols, np.asarray(positions, dtype=float))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _fragment_xyz(path: Path, key: str) -> Path:
    frag = get_fragment(key)
    return _write_xyz(path, frag.symbols, frag.positions + 5.0)


def _c6_ring_xyz(path: Path) -> Path:
    pos = [[1.397 * math.cos(math.radians(60 * k)), 1.397 * math.sin(math.radians(60 * k)), 0.0] for k in range(6)]
    return _write_xyz(path, ["C"] * 6, np.asarray(pos) + 5.0)


def _pt111_poscar(path: Path) -> Path:
    from ase.build import fcc111
    import ase.io

    ase.io.write(str(path), fcc111("Pt", (2, 2, 3), vacuum=10.0), format="vasp")
    return path


def _ch3o_on_cu_poscar(path: Path) -> Path:
    """CH3O* without its H atoms: O 1.95 Å above a top Cu, C 1.42 Å above O."""
    from ase import Atom
    from ase.build import fcc111
    import ase.io

    slab = fcc111("Cu", (2, 2, 3), vacuum=10.0)
    top = int(np.argmax(slab.positions[:, 2]))
    p = slab.positions[top]
    slab.append(Atom("O", p + [0.0, 0.0, 1.95]))
    slab.append(Atom("C", p + [0.0, 0.0, 1.95 + 1.42]))
    ase.io.write(str(path), slab, format="vasp")
    return path


def _relax_result(uid: int, xyz, backend: str = "mace") -> RelaxResult:
    xyz = tuple(float(v) for v in xyz)
    return RelaxResult(
        backend=backend,
        uids=(uid,),
        positions=(xyz,),
        uid_positions={uid: xyz},
        moved_indices=(0,),
        steps=7,
        converged=True,
        energy_ev=-12.3456,
        max_force_ev_a=0.031,
        summary="MACE: moved 1 atom(s) in 7 step(s)",
        op_params={"uids": [uid], "positions": [list(xyz)], "source": f"relax_{backend}", "metadata": {"steps": 7}},
    )


def _ethanol_smiles() -> Smiles3DResult:
    frag = get_fragment("C2H5OH")
    pos = frag.positions - frag.positions.mean(axis=0)
    return Smiles3DResult(
        smiles="CCO",
        canonical_smiles="CCO",
        formula="C2H6O",
        symbols=tuple(frag.symbols),
        positions=tuple(tuple(map(float, p)) for p in pos),
        formal_charge=0,
        spin_multiplicity=1,
        warning=None,
        optimizer_used="mmff94",
        energy=1.0,
    )


def _pf6_smiles() -> Smiles3DResult:
    d = 1.60
    pos = [(0.0, 0.0, 0.0), (d, 0, 0), (-d, 0, 0), (0, d, 0), (0, -d, 0), (0, 0, d), (0, 0, -d)]
    return Smiles3DResult(
        smiles="F[P-](F)(F)(F)(F)F",
        canonical_smiles="F[P-](F)(F)(F)(F)F",
        formula="F6P",
        symbols=("P", "F", "F", "F", "F", "F", "F"),
        positions=tuple(tuple(map(float, p)) for p in pos),
        formal_charge=-1,
        spin_multiplicity=1,
        warning=None,  # the GUI falls back to fragment_charge_warning
        optimizer_used="uff",
        energy=None,
    )


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestMolecularBuilderPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_widths_combos_and_charge_warning(self) -> None:
        from PySide6.QtWidgets import QAbstractButton, QAbstractSpinBox, QComboBox, QLabel, QLineEdit

        from atmos_studio.qt_gui.mol_builder_widgets import MolecularBuilderPanel
        from atmos_studio.qt_gui.widgets import StyledComboBox

        panel = MolecularBuilderPanel()
        panel.ensure_library()
        self.assertGreater(len(panel.fragment_keys()), 40)
        combos = panel.findChildren(QComboBox)
        self.assertGreaterEqual(len(combos), 5)
        for combo in combos:
            self.assertIsInstance(combo, StyledComboBox)
            self.assertEqual(combo.sizeAdjustPolicy(), QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self.assertLess(combo.minimumSizeHint().width(), 250, combo.toolTip())
        self.assertLessEqual(panel.minimumSizeHint().width(), 240)
        for cls in (QLabel, QAbstractButton, QLineEdit, QAbstractSpinBox, QComboBox):
            for w in panel.findChildren(cls):
                self.assertLessEqual(w.minimumSizeHint().width(), 240, f"{type(w).__name__} {w.objectName()} {w.toolTip()}")

        self.assertTrue(panel.set_fragment("PF6-"))
        self.assertFalse(panel.lbl_charge_warning.isHidden())
        self.assertIn("-1", panel.charge_warning)
        self.assertTrue(panel.lbl_charge_warning.wordWrap())
        for key in ("BF4-", "TFSI-", "*OH"):
            panel.set_fragment(key)
            self.assertTrue(panel.charge_warning, key)
        panel.set_fragment("EC")
        self.assertTrue(panel.lbl_charge_warning.isHidden())
        self.assertEqual(panel.edit_smiles.placeholderText(), "SMILES, e.g. CCO or C1=CC=CC=C1")
        self.assertEqual(panel.spin_height.value(), 2.0)
        self.assertEqual((panel.spin_height.minimum(), panel.spin_height.maximum()), (0.5, 6.0))
        self.assertEqual((panel.spin_fmax.value(), panel.spin_steps.value()), (0.05, 80))
        self.assertTrue(panel.btn_cancel.isHidden())

        # Category + search filter; the combo text is "<key> · <formula> · <name>"
        panel.combo_category.setCurrentIndex(panel.combo_category.findData("electrolytes"))
        panel.edit_search.setText("carbonate")
        keys = panel.fragment_keys()
        self.assertIn("EC", keys)
        self.assertNotIn("CO", keys)
        self.assertTrue(panel.combo_fragment.currentText().startswith(f"{panel.current_fragment_key()} · "))

        # State: graft needs 1 selected atom, adsorb a cell, every edit is off with a block reason
        panel.set_state(block_reason="", n_selected=1, has_cell=False)
        self.assertTrue(panel.btn_graft.isEnabled())
        self.assertFalse(panel.btn_adsorb.isEnabled())
        panel.set_state(block_reason="", n_selected=2, has_cell=True)
        self.assertFalse(panel.btn_graft.isEnabled())
        self.assertTrue(panel.btn_adsorb.isEnabled())
        self.assertTrue(panel.btn_cap_h.isEnabled())
        panel.set_state(block_reason="Editing applies to a single structure (loaded 5 frames)", n_selected=2, has_cell=True)
        for b in (panel.btn_graft, panel.btn_place, panel.btn_adsorb, panel.btn_cap_h, panel.btn_run, panel.btn_smiles_insert):
            self.assertFalse(b.isEnabled())
            self.assertIn("5 frames", b.toolTip())
        self.assertTrue(panel.btn_new_tab.isEnabled())
        self.assertTrue(panel.btn_smiles_tab.isEnabled())
        panel.set_busy(True, "working")
        self.assertFalse(panel.btn_cancel.isHidden())
        panel.set_busy(False)
        self.assertTrue(panel.btn_cancel.isHidden())
        panel.deleteLater()

    def test_probe_value_cell_editing(self) -> None:
        from PySide6.QtCore import Qt

        from atmos_studio.qt_gui.data_drawer import PROBE_COL_VALUE, ProbeRow, ProbesTableModel, parse_probe_value

        self.assertEqual(parse_probe_value("1.25 Å"), 1.25)
        self.assertEqual(parse_probe_value("109.5°"), 109.5)
        self.assertEqual(parse_probe_value("120 deg"), 120.0)
        for bad in ("abc", "", "nan", "inf", "deg"):
            self.assertIsNone(parse_probe_value(bad), bad)

        model = ProbesTableModel()
        model.set_rows(
            [
                ProbeRow("p1", "C1–C2", "distance", "C1–C2", 1.5, "Å", False, "", [0, 1]),
                ProbeRow("p2", "C1–C2", "tilt (+z)", "C1–C2", 30.0, "°", False, "", [0, 1]),
                ProbeRow("p3", "C1–O2", "distance", "C1–O2", None, "Å", False, "", []),
            ]
        )
        got: list[tuple[str, float]] = []
        model.value_edited.connect(lambda pid, v: got.append((pid, v)))
        v1, v2, v3 = (model.index(r, PROBE_COL_VALUE) for r in range(3))
        self.assertTrue(model.flags(v1) & Qt.ItemFlag.ItemIsEditable)
        self.assertFalse(model.flags(v2) & Qt.ItemFlag.ItemIsEditable)
        self.assertFalse(model.flags(v3) & Qt.ItemFlag.ItemIsEditable)
        self.assertEqual(model.data(v1, Qt.ItemDataRole.EditRole), "1.500000")
        self.assertFalse(model.setData(v1, "not a number"))
        self.assertFalse(model.setData(v2, "10"))
        self.assertTrue(model.setData(v1, "1.62 Å"))
        _process_until(self.app, lambda: bool(got), 2.0)
        self.assertEqual(got, [("p1", 1.62)])


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestSlice2CMolecularGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_s2c_settings_")
        cls._orig_qs_format = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, cls._qs_tmp_dir.name)
        cls.app = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls) -> None:
        from PySide6.QtCore import QSettings

        from atmos_studio.qt_gui.state_history import _studio_qsettings

        qs = _studio_qsettings()
        qs.clear()
        qs.sync()
        QSettings.setDefaultFormat(cls._orig_qs_format)
        cls._qs_tmp_dir.cleanup()

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="atmos_s2c_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # -- helpers --

    def _window(self):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win.chk_auto_preview.setChecked(False)
        win._derived_structure_dir = self.tmp / "derived"
        self.addCleanup(self._close, win)
        return win

    def _wait_loaded(self, win, path: Path) -> None:
        self.assertTrue(
            _process_until(
                self.app,
                lambda: win._structure_cache is not None
                and win._vp_scene is not None
                and win._last_loaded_structure_path == str(path)
                and win._edit_base_path == str(path),
            ),
            f"{path.name} did not load",
        )

    def _open(self, path: Path):
        win = self._window()
        win.open_path(str(path))
        self._wait_loaded(win, path)
        win.viewport.resize(900, 640)
        return win

    @staticmethod
    def _close(win) -> None:
        win.confirm_unsaved_edits = False
        win.close()

    @staticmethod
    def _select(win, order: list[int]) -> None:
        win._selected_atoms = set(order)
        win._selection_order = list(order)
        win._sync_selection_and_alphas()

    def _add_probe(self, win, display_indices: list[int]):
        """Add a probe the way the drawer does (selection -> + Add, with an undo snapshot)."""
        self._select(win, display_indices)
        probe = win._on_drawer_add_probe()
        self.assertIsNotNone(probe)
        return probe

    @staticmethod
    def _display_of(win, unit_rows: list[int]) -> list[int]:
        uids = structure_uids(win.doc.unit_structure)
        out = []
        for r in unit_rows:
            hits = display_indices_for_uids(win._structure_cache, [uids[r]])
            out.append(int(hits[0]))
        return out

    # -- fragments --

    def test_place_new_tab_and_charge_warning(self) -> None:
        win = self._open(_fragment_xyz(self.tmp / "methanol.xyz", "CH3OH"))
        panel = win.mol_builder_panel
        panel.set_fragment("PF6-")
        self.assertFalse(panel.lbl_charge_warning.isHidden())

        pristine = _snapshot(win.doc.unit_structure)
        self.assertTrue(win.place_library_fragment("EC"))
        unit = win.doc.unit_structure
        self.assertEqual(len(unit["symbols"]), len(pristine["symbols"]) + len(get_fragment("EC").symbols))
        self.assertEqual([op.kind for op in win.doc.edit_journal], ["add_fragment"])
        pos = np.asarray(unit["positions"], dtype=float)
        n0 = len(pristine["symbols"])
        gaps = np.linalg.norm(pos[n0:, None, :] - pos[None, :n0, :], axis=2)
        self.assertGreater(float(gaps.min()), 1.8)  # placed in open space
        self.assertTrue(win.doc.dirty)
        win.undo()
        self.assertEqual(win.doc.edit_journal, [])
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))

        self.assertTrue(win.place_library_fragment("PF6-"))
        self.assertIn("formal charge of -1", win.lbl_status.text())
        win.undo()

        self.assertTrue(win.open_library_fragment_in_new_tab("EC"))
        self.assertEqual(len(win.open_documents), 2)
        self.assertTrue(
            _process_until(self.app, lambda: win._last_loaded_structure_path.endswith(".extxyz") and win._structure_cache is not None)
        )
        self.assertEqual(sorted(win._structure_cache["symbols"]), sorted(get_fragment("EC").symbols))
        self.assertTrue(Path(win._last_loaded_structure_path).parent == self.tmp / "derived")
        self._close(win)

    def test_graft_oh_replaces_terminal_h(self) -> None:
        win = self._open(_fragment_xyz(self.tmp / "methanol.xyz", "CH3OH"))
        unit = win.doc.unit_structure
        self.assertEqual(list(unit["symbols"]), ["O", "C", "H", "H", "H", "H"])
        pristine = _snapshot(unit)
        h_uid = structure_uids(unit)[3]
        self.assertFalse(win.graft_library_fragment("-OH"))  # nothing selected
        self._select(win, self._display_of(win, [3]))
        self.assertTrue(win.graft_library_fragment("-OH"))
        after = win.doc.unit_structure
        self.assertNotIn(h_uid, structure_uids(after))
        self.assertEqual(sorted(after["symbols"]), sorted(["O", "C", "H", "H", "H", "O", "H"]))
        self.assertEqual(len(win.doc.edit_journal), 1)
        win.undo()
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))
        self._close(win)

    def test_graft_on_benzene_h(self) -> None:
        win = self._open(_fragment_xyz(self.tmp / "benzene.xyz", "C6H6"))
        pristine = _snapshot(win.doc.unit_structure)
        h_row = list(win.doc.unit_structure["symbols"]).index("H")
        self.assertTrue(win.graft_library_fragment("-OH", target_index=h_row))
        self.assertEqual(sorted(win.doc.unit_structure["symbols"]).count("O"), 1)
        self.assertEqual(list(win.doc.unit_structure["symbols"]).count("H"), 6)  # 5 ring H + the hydroxyl H
        win.undo()
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))
        self._close(win)

    def test_adsorb_co_upright_on_pt111_fcc(self) -> None:
        win = self._open(_pt111_poscar(self.tmp / "pt111.vasp"))
        pristine = _snapshot(win.doc.unit_structure)
        win.mol_builder_panel.set_fragment("CO")
        self.assertTrue(win.mol_builder_panel.btn_adsorb.isEnabled())
        self.assertTrue(win.adsorb_library_fragment("CO", site_kind="fcc_hollow", height=1.3))
        unit = win.doc.unit_structure
        syms = list(unit["symbols"])
        self.assertEqual(syms[-2:], ["C", "O"])
        pos = np.asarray(unit["positions"], dtype=float)
        bond = pos[-1] - pos[-2]
        self.assertGreater(bond[2], 0.0)
        tilt = math.degrees(math.acos(bond[2] / np.linalg.norm(bond)))
        self.assertLess(tilt, 2.0)
        top = float(np.asarray(pristine["positions"])[:, 2].max())
        self.assertAlmostEqual(float(pos[-2, 2]) - top, 1.3, places=2)
        win.undo()
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))
        # Missing site kinds are refused with the reason
        self.assertFalse(win.adsorb_library_fragment("CO", site_kind="hollow"))
        self.assertIn("no hollow sites", win.lbl_status.text())
        self._close(win)

    def test_adsorb_needs_a_cell(self) -> None:
        win = self._open(_fragment_xyz(self.tmp / "methanol.xyz", "CH3OH"))
        self.assertFalse(win.mol_builder_panel.btn_adsorb.isEnabled())
        self.assertFalse(win.adsorb_library_fragment("CO"))
        self.assertEqual(win.doc.edit_journal, [])
        self._close(win)

    # -- Smart Cap H --

    def test_cap_h_on_ch3o_cu(self) -> None:
        win = self._open(_ch3o_on_cu_poscar(self.tmp / "ch3o_cu.vasp"))
        n = len(win.doc.unit_structure["symbols"])
        pristine = _snapshot(win.doc.unit_structure)
        o_disp, c_disp = self._display_of(win, [n - 2, n - 1])

        self._select(win, [o_disp])
        self.assertFalse(win.preview_cap_hydrogens())
        self.assertFalse(win.has_agent_edit_proposal)
        self.assertTrue(win.agent_edit_bar is None or win.agent_edit_bar.isHidden())
        self.assertIn("bonded to metal Cu", win.lbl_status.text())

        self._select(win, [c_disp])
        self.assertTrue(win.preview_cap_hydrogens())
        self.assertTrue(win.has_agent_edit_proposal)
        self.assertFalse(win.agent_edit_bar.isHidden())
        self.assertEqual(win.agent_edit_bar.lbl_tag.text(), "BUILDER PREVIEW")
        self.assertIn("Builder preview", win.lbl_status.text())
        self.assertEqual(win.doc.edit_journal, [])  # nothing applied before Accept
        self.assertTrue(win.accept_agent_edit_proposal())
        unit = win.doc.unit_structure
        self.assertEqual(list(unit["symbols"]).count("H"), 3)
        self.assertEqual([op.kind for op in win.doc.edit_journal], ["cap_hydrogens"])
        self.assertIn("Applied builder edit", win.lbl_status.text())
        win.undo()
        self.assertEqual(win.doc.edit_journal, [])
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))
        self._close(win)

    def test_cap_h_c6_skeleton_to_benzene(self) -> None:
        win = self._open(_c6_ring_xyz(self.tmp / "c6.xyz"))
        pristine = _snapshot(win.doc.unit_structure)
        self.assertFalse(win.preview_cap_hydrogens())  # nothing selected
        self._select(win, self._display_of(win, list(range(6))))
        self.assertTrue(win.preview_cap_hydrogens())
        self.assertIn("+6H", win.agent_edit_proposal.summary.replace(" ", ""))
        self.assertTrue(win.accept_agent_edit_proposal())
        syms = list(win.doc.unit_structure["symbols"])
        self.assertEqual((syms.count("C"), syms.count("H")), (6, 6))
        self.assertEqual(len(win.doc.edit_journal), 1)
        win.undo()
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))
        self._close(win)

    def test_cap_h_reject_and_agent_wording_unchanged(self) -> None:
        win = self._open(_c6_ring_xyz(self.tmp / "c6.xyz"))
        self._select(win, self._display_of(win, [0]))
        self.assertTrue(win.preview_cap_hydrogens())
        self.assertTrue(win.reject_agent_edit_proposal())
        self.assertIn("Builder edit rejected", win.lbl_status.text())
        self.assertEqual(win.doc.edit_journal, [])
        # A later Agent proposal keeps the Agent tag and wording
        win.stage_agent_edit_proposal([{"kind": "delete_atoms", "params": {"indices": [0]}}])
        self.assertEqual(win.agent_edit_bar.lbl_tag.text(), "AGENT EDIT")
        self.assertIn("Agent edit staged", win.lbl_status.text())
        win.reject_agent_edit_proposal()
        self._close(win)

    # -- Probes --

    def test_probe_value_edits_and_refusals(self) -> None:
        win = self._open(_fragment_xyz(self.tmp / "ethanol.xyz", "C2H5OH"))
        self.assertEqual(list(win.doc.unit_structure["symbols"][:3]), ["O", "C", "C"])
        disp = self._display_of(win, list(range(4)))
        pristine = _snapshot(win.doc.unit_structure)

        d = self._add_probe(win, [disp[1], disp[2]])
        self.assertTrue(win.edit_probe_value(d.id, 1.60))
        self.assertAlmostEqual(win.doc.evaluate(win.doc.find_probe(d.id)).value, 1.60, places=4)
        self.assertEqual([op.kind for op in win.doc.edit_journal], ["set_positions"])
        win.undo()
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))

        a = self._add_probe(win, [disp[0], disp[1], disp[2]])
        self.assertTrue(win.edit_probe_value(a.id, 115.0))
        self.assertAlmostEqual(win.doc.evaluate(win.doc.find_probe(a.id)).value, 115.0, places=3)
        win.undo()
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))

        t = self._add_probe(win, [disp[3], disp[0], disp[1], disp[2]])
        self.assertTrue(win.edit_probe_value(t.id, 60.0))
        self.assertAlmostEqual(win.doc.evaluate(win.doc.find_probe(t.id)).value, 60.0, places=3)
        self.assertEqual(len(win.doc.edit_journal), 1)
        win.undo()
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))

        # Drawer path: typing into the Value cell emits probe_value_edited (queued) -> edit_probe_value
        from atmos_studio.qt_gui.data_drawer import PROBE_COL_VALUE, PROBES_TAB

        drawer = win.data_drawer
        drawer.set_tab(PROBES_TAB)
        drawer.set_expanded(True)
        drawer.refresh_now()
        row = drawer.probes_model.row_for_probe(d.id)
        self.assertGreaterEqual(row, 0)
        self.assertTrue(drawer.probes_model.setData(drawer.probes_model.index(row, PROBE_COL_VALUE), "1.55 Å"))
        self.assertTrue(_process_until(self.app, lambda: len(win.doc.edit_journal) == 1, 3.0))
        self.assertAlmostEqual(win.doc.evaluate(win.doc.find_probe(d.id)).value, 1.55, places=4)
        win.undo()
        self.assertFalse(drawer.probes_model.setData(drawer.probes_model.index(row, PROBE_COL_VALUE), "abc"))
        self.app.processEvents()
        self.assertEqual(win.doc.edit_journal, [])

        # Non-numeric / non-finite / bool targets refuse cleanly without raising, and no-op edits commit nothing
        for bad in ("abc", None, True, float("nan"), float("inf")):
            self.assertFalse(win.edit_probe_value(d.id, bad))  # type: ignore[arg-type]
        self.assertEqual(win.doc.edit_journal, [])
        cur_d = win.doc.evaluate(win.doc.find_probe(d.id)).value
        self.assertFalse(win.edit_probe_value(d.id, cur_d))
        self.assertEqual(win.doc.edit_journal, [])
        self.assertTrue(win.edit_probe_value(t.id, 60.0))
        self.assertTrue(win.edit_probe_value(t.id, 180.0))
        self.assertEqual(len(win.doc.edit_journal), 2)
        self.assertFalse(win.edit_probe_value(t.id, -180.0))  # equivalent dihedral: no atom moves
        self.assertEqual(len(win.doc.edit_journal), 2)
        win.undo()
        win.undo()
        self._close(win)

    def test_probe_ring_bond_refused(self) -> None:
        win = self._open(_fragment_xyz(self.tmp / "benzene.xyz", "C6H6"))
        disp = self._display_of(win, [0, 1])
        probe = self._add_probe(win, disp)
        before = win.doc.evaluate(probe).value
        self.assertFalse(win.edit_probe_value(probe.id, 1.6))
        self.assertIn("ring", win.lbl_status.text())
        self.assertEqual(win.doc.edit_journal, [])
        self.assertAlmostEqual(win.doc.evaluate(probe).value, before, places=9)
        self._close(win)

    def test_multi_frame_refuses_builder_edits(self) -> None:
        win = self._open(NEB)
        panel = win.mol_builder_panel
        self.assertFalse(panel.btn_place.isEnabled())
        self.assertFalse(panel.btn_run.isEnabled())
        self.assertIn("frames", panel.btn_place.toolTip())
        probe = win.doc.add_probe(indices=[0, 1])
        self.assertFalse(win.edit_probe_value(probe.id, 2.5))
        self.assertIn("frames", win.lbl_status.text())
        self._select(win, [0])
        self.assertFalse(win.preview_cap_hydrogens())
        self.assertFalse(win.place_library_fragment("H2O"))
        self.assertFalse(win.run_mol_relax({"backend": "declash"}))
        self.assertEqual(win.doc.edit_journal, [])
        self._close(win)

    # -- Quick Clean & Relax --

    def test_in_process_declash_one_undo_step(self) -> None:
        pos = [[5.0, 5.0, 5.0], [5.6, 5.0, 5.0], [8.0, 5.0, 5.0]]
        win = self._open(_write_xyz(self.tmp / "clash.xyz", ["O", "O", "O"], pos))
        pristine = _snapshot(win.doc.unit_structure)
        seq = win._mol_req_seq
        self.assertTrue(win.run_mol_relax({"backend": "declash", "scope": "all"}))
        self.assertEqual(win._mol_req_seq, seq)  # declash runs on the GUI thread, no worker request
        self.assertFalse(win.mol_builder_panel.busy)
        self.assertEqual([op.kind for op in win.doc.edit_journal], ["set_positions"])
        self.assertEqual(win.doc.edit_journal[0].params["source"], "declash")
        p = np.asarray(win.doc.unit_structure["positions"], dtype=float)
        self.assertGreater(float(np.linalg.norm(p[1] - p[0])), 0.6)
        self.assertIn("Declash", win.mol_builder_panel.status_text)
        win.undo()
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))
        self._close(win)

    def _slow_relax(self, release: threading.Event, started: threading.Event, result: RelaxResult):
        def fake(structure, **kwargs):
            started.set()
            release.wait(5.0)  # deliberately ignores cancel_event: the GUI must drop the late reply itself
            return result

        return fake

    def test_relax_worker_cancel_stale_and_commit(self) -> None:
        win = self._open(_fragment_xyz(self.tmp / "methanol.xyz", "CH3OH"))
        panel = win.mol_builder_panel
        panel.set_backend("mace")
        unit = win.doc.unit_structure
        uid0 = structure_uids(unit)[0]
        target = np.asarray(unit["positions"][0], dtype=float) + [0.0, 0.0, 0.05]
        pristine = _snapshot(unit)

        # 1) Cancel: the document stays untouched even though the worker replies later
        release, started = threading.Event(), threading.Event()
        with mock.patch(f"{CTRL}.run_quick_relax", side_effect=self._slow_relax(release, started, _relax_result(uid0, target))):
            self.assertTrue(win.run_mol_relax())
            self.assertTrue(started.wait(3.0))
            self.assertTrue(panel.busy)
            self.assertFalse(panel.btn_cancel.isHidden())
            panel.btn_cancel.click()
            self.assertFalse(panel.busy)
            release.set()
            _process_until(self.app, lambda: False, 0.4)
        self.assertEqual(win.doc.edit_journal, [])
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))
        self.assertIn("Cancelled", panel.status_text)

        # 2) Stale: another edit lands while the worker runs -> the reply is dropped
        release, started = threading.Event(), threading.Event()
        with mock.patch(f"{CTRL}.run_quick_relax", side_effect=self._slow_relax(release, started, _relax_result(uid0, target))):
            self.assertTrue(win.run_mol_relax())
            self.assertTrue(started.wait(3.0))
            self.assertTrue(win.place_library_fragment("H2O"))
            release.set()
            self.assertTrue(_process_until(self.app, lambda: not panel.busy, 3.0))
        self.assertEqual([op.kind for op in win.doc.edit_journal], ["add_fragment"])
        self.assertIn("structure changed", panel.status_text)
        win.undo()

        # 3) Stale: a tab switch drops the reply (the tab being left cancels its worker)
        second = _fragment_xyz(self.tmp / "water.xyz", "H2O")
        self.assertTrue(win.open_in_new_tab(second))
        self._wait_loaded(win, second)
        self.assertTrue(win.switch_document(0))
        release, started = threading.Event(), threading.Event()
        with mock.patch(f"{CTRL}.run_quick_relax", side_effect=self._slow_relax(release, started, _relax_result(uid0, target))):
            self.assertTrue(win.run_mol_relax())
            self.assertTrue(started.wait(3.0))
            self.assertTrue(win.switch_document(1))
            release.set()
            _process_until(self.app, lambda: False, 0.4)
        self.assertEqual(win.doc.edit_journal, [])
        self.assertTrue(win.switch_document(0))
        self.assertEqual(win.doc.edit_journal, [])
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))

        # 4) Normal completion: one set_positions step with steps / converged / E / fmax reported
        with mock.patch(f"{CTRL}.run_quick_relax", return_value=_relax_result(uid0, target)) as fake:
            self.assertTrue(win.run_mol_relax({"fmax": 0.02, "max_steps": 50}))
            self.assertTrue(_process_until(self.app, lambda: len(win.doc.edit_journal) == 1, 3.0))
            kwargs = fake.call_args.kwargs
        self.assertEqual((kwargs["backend"], kwargs["fmax"], kwargs["max_steps"]), ("mace", 0.02, 50))
        self.assertIsNotNone(kwargs["cancel_event"])
        op = win.doc.edit_journal[0]
        self.assertEqual((op.kind, op.params["source"]), ("set_positions", "relax_mace"))
        np.testing.assert_allclose(np.asarray(win.doc.unit_structure["positions"][0], dtype=float), target)
        status = panel.status_text
        for part in ("7 step(s)", "converged", "E = -12.3456 eV", "max |F| = 0.031"):
            self.assertIn(part, status)
        win.undo()
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))

        # 5) Worker errors surface with their reason and leave the document alone
        err = RelaxWorkerError("MACE is not installed in this Python (pip install mace-torch)", error_kind="missing_backend")
        with mock.patch(f"{CTRL}.run_quick_relax", side_effect=err):
            self.assertTrue(win.run_mol_relax())
            self.assertTrue(_process_until(self.app, lambda: not panel.busy, 3.0))
        self.assertIn("Worker Python", panel.status_text)
        self.assertEqual(win.doc.edit_journal, [])

        # 6) Loading a different file in the same tab cancels a running relax worker and unlocks the panel
        other = _fragment_xyz(self.tmp / "ammonia.xyz", "NH3")
        release, started = threading.Event(), threading.Event()
        with mock.patch(f"{CTRL}.run_quick_relax", side_effect=self._slow_relax(release, started, _relax_result(uid0, target))):
            self.assertTrue(win.run_mol_relax())
            self.assertTrue(started.wait(3.0))
            self.assertTrue(panel.busy)
            win.open_path(str(other))
            self._wait_loaded(win, other)
            self.assertFalse(panel.busy)
            self.assertIsNone(win._mol_task)
            release.set()
            _process_until(self.app, lambda: False, 0.3)
        self.assertEqual(win.doc.edit_journal, [])
        self._close(win)

    def test_worker_python_setting_round_trip(self) -> None:
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        win = self._window()
        win.mol_builder_panel.edit_worker_python.setText(r"C:\envs\mlip\python.exe")
        win.mol_builder_panel.edit_worker_python.editingFinished.emit()
        self.assertEqual(win._mol_worker_python, r"C:\envs\mlip\python.exe")
        win._save_qsettings()
        self.assertEqual(_studio_qsettings().value("relax_worker_python"), r"C:\envs\mlip\python.exe")
        self._close(win)
        win2 = self._window()
        self.assertEqual(win2._mol_worker_python, r"C:\envs\mlip\python.exe")
        self.assertEqual(win2.mol_builder_panel.worker_python(), r"C:\envs\mlip\python.exe")
        win2._set_mol_worker_python("")
        win2._save_qsettings()
        self._close(win2)

    # -- SMILES → 3D --

    def test_smiles_insert_and_new_tab(self) -> None:
        win = self._open(_fragment_xyz(self.tmp / "methanol.xyz", "CH3OH"))
        panel = win.mol_builder_panel
        pristine = _snapshot(win.doc.unit_structure)
        n0 = len(pristine["symbols"])

        with mock.patch(f"{CTRL}.build_smiles_3d", return_value=_ethanol_smiles()) as fake:
            self.assertTrue(win.smiles_to_3d("CCO", mode="insert"))
            self.assertTrue(_process_until(self.app, lambda: len(win.doc.edit_journal) == 1, 3.0))
            self.assertEqual(fake.call_args.args[0], "CCO")
        unit = win.doc.unit_structure
        self.assertEqual(len(unit["symbols"]), n0 + 9)
        op = win.doc.edit_journal[0]
        self.assertEqual((op.kind, op.params["label"]), ("add_fragment", "C2H6O"))
        pos = np.asarray(unit["positions"], dtype=float)
        self.assertGreater(float(np.linalg.norm(pos[n0:, None] - pos[None, :n0], axis=2).min()), 1.8)
        win.undo()
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))

        with mock.patch(f"{CTRL}.build_smiles_3d", return_value=_pf6_smiles()):
            self.assertTrue(win.smiles_to_3d("[PF6-]", mode="insert"))
            self.assertTrue(_process_until(self.app, lambda: len(win.doc.edit_journal) == 1, 3.0))
        self.assertEqual(win.doc.edit_journal[0].params["formal_charge"], -1)
        self.assertIn("formal charge of -1", panel.status_text)
        win.undo()

        with mock.patch(f"{CTRL}.build_smiles_3d", return_value=_pf6_smiles()):
            self.assertTrue(win.smiles_to_3d("[PF6-]", mode="tab"))
            self.assertTrue(_process_until(self.app, lambda: len(win.open_documents) == 2, 3.0))
        self.assertTrue(
            _process_until(self.app, lambda: win._last_loaded_structure_path.endswith(".extxyz") and win._structure_cache is not None)
        )
        self.assertEqual(sorted(win._structure_cache["symbols"]), sorted(_pf6_smiles().symbols))
        self.assertIn("formal charge of -1", win.lbl_status.text() + panel.status_text)
        self._close(win)

    # -- layout, palette, lazy imports --

    def test_structure_lens_layout_and_palette(self) -> None:
        from PySide6.QtWidgets import QComboBox

        win = self._window()
        win.resize(1024, 768)
        win.show()
        self.app.processEvents()
        if not bool(getattr(win, "_inspector_open", True)):
            win.toggle_inspector(animate=False)
        win.tabs.setCurrentWidget(win.structure_scroll)
        self.app.processEvents()
        scroll = win.structure_scroll
        self.assertFalse(win.sec_mol_builder.is_expanded())
        self.assertLessEqual(scroll.widget().minimumSizeHint().width(), scroll.viewport().width())
        win.reveal_molecular_builder()
        self.app.processEvents()
        self.assertTrue(win.sec_mol_builder.is_expanded())
        self.assertLessEqual(scroll.widget().minimumSizeHint().width(), scroll.viewport().width())
        for combo in win.mol_builder_panel.findChildren(QComboBox):
            self.assertLess(combo.minimumSizeHint().width(), 250)

        labels = {e["label"] for e in win.build_command_palette_entries()}
        for want in (
            "Molecular Builder: Cap Hydrogens (Preview)",
            "Molecular Builder: Quick Declash",
            "Molecular Builder: Quick Relax",
            "Molecular Builder: SMILES to 3D",
        ):
            self.assertIn(want, labels)
        self.assertTrue(hasattr(win.tool_options_pill, "btn_cap_h"))
        self.assertTrue(hasattr(win.selection_context_card, "btn_cap_h"))
        self._close(win)

    def test_lazy_imports(self) -> None:
        code = (
            "import sys\n"
            "import atmos_studio.qt_gui, atmos_studio.qt_gui.mol_builder_controller, atmos_studio.qt_gui.mol_builder_widgets\n"
            "bad = ('ase', 'spglib', 'scipy', 'matplotlib', 'rdkit', 'torch', 'tkinter')\n"
            "hits = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in bad)]\n"
            "assert not hits, hits\n"
            "print('MOL_LAZY_OK')"
        )
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, env=env, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("MOL_LAZY_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
