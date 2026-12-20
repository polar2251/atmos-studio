"""Molecular Builder · MACE: model / head / advanced controls, saved local checkpoints (QSettings),
the missing-element guard and the fallback for removed MLIP backends (offscreen Qt)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from atmos_studio.convert import structure_uids
from atmos_studio.core.fragments import get_fragment
from atmos_studio.core.relax_worker import MACE_FOUNDATION_MODELS, MaceModelInfo, RelaxResult
from atmos_studio.qt_gui import HAS_PYSIDE6

CTRL = "atmos_studio.qt_gui.mol_builder_controller"
MACE_DEFAULTS = {"model": "mp:medium", "head": None, "device": "auto", "dtype": "auto", "cueq": "auto"}


def _process_until(app, predicate, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def _methanol_xyz(path: Path) -> Path:
    frag = get_fragment("CH3OH")
    lines = [str(len(frag.symbols)), "methanol"]
    lines += [f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(frag.symbols, frag.positions + 5.0)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _info(path: Path, *, heads=("pt_head", "pbe"), default_head="pbe", elements=("H", "C", "O")) -> MaceModelInfo:
    st = path.stat()
    return MaceModelInfo(
        path=str(path.resolve()),
        heads=tuple(heads),
        default_head=default_head,
        dtype="float32",
        r_max=5.0,
        elements=tuple(elements),
        mtime=st.st_mtime,
        size=st.st_size,
    )


def _relax_result(uid: int, xyz, metadata: dict) -> RelaxResult:
    xyz = tuple(float(v) for v in xyz)
    return RelaxResult(
        backend="mace",
        uids=(uid,),
        positions=(xyz,),
        uid_positions={uid: xyz},
        moved_indices=(0,),
        steps=5,
        converged=True,
        energy_ev=-10.0,
        max_force_ev_a=0.02,
        summary="MACE: moved 1 atom(s) in 5 step(s)",
        op_params={"uids": [uid], "positions": [list(xyz)], "source": "relax_mace", "metadata": dict(metadata)},
        metadata=dict(metadata),
    )


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestMacePanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def _panel(self):
        from atmos_studio.qt_gui.mol_builder_widgets import MolecularBuilderPanel

        panel = MolecularBuilderPanel()
        self.addCleanup(panel.deleteLater)
        return panel

    def test_backends_and_mace_visibility(self) -> None:
        panel = self._panel()
        keys = [panel.combo_backend.itemData(i) for i in range(panel.combo_backend.count())]
        self.assertEqual(keys, ["declash", "rdkit_mmff", "rdkit_uff", "ase_emt", "mace"])
        for key in ("declash", "rdkit_mmff", "rdkit_uff", "ase_emt"):
            self.assertTrue(panel.set_backend(key))
            self.assertTrue(panel.mace_box.isHidden(), key)
            self.assertFalse(set(MACE_DEFAULTS) & set(panel.relax_options()), key)
        self.assertTrue(panel.set_backend("mace"))
        self.assertFalse(panel.mace_box.isHidden())
        opts = panel.relax_options()
        self.assertEqual({k: opts[k] for k in MACE_DEFAULTS}, MACE_DEFAULTS)
        self.assertEqual((opts["backend"], opts["scope"]), ("mace", "all"))

        models = [panel.combo_mace_model.itemData(i) for i in range(len(MACE_FOUNDATION_MODELS))]
        self.assertEqual(models, [value for value, _label in MACE_FOUNDATION_MODELS])
        self.assertEqual(panel.combo_mace_model.currentText(), "MACE-MP-0 medium")
        self.assertTrue(panel.btn_mace_remove.isHidden())
        self.assertTrue(panel.head_box.isHidden())
        self.assertIn("trust", panel.btn_mace_browse.toolTip())

        # Advanced: collapsed by default, one compact block of Device / dtype / cuEq
        self.assertTrue(panel.mace_advanced_box.isHidden())
        panel.btn_mace_advanced.setChecked(True)
        self.assertFalse(panel.mace_advanced_box.isHidden())
        self.assertEqual(panel.btn_mace_advanced.text(), "Advanced ▾")
        panel.set_mace_advanced(device="cpu", dtype="float32", cueq="off")
        self.assertEqual({k: panel.mace_options()[k] for k in ("device", "dtype", "cueq")}, {"device": "cpu", "dtype": "float32", "cueq": "off"})
        panel.set_mace_advanced(device="tpu")  # unknown values fall back to auto
        self.assertEqual(panel.mace_options()["device"], "auto")

    def test_widths_stay_narrow_with_mace_open(self) -> None:
        from PySide6.QtWidgets import QAbstractButton, QComboBox, QSizePolicy

        from atmos_studio.qt_gui.widgets import StyledComboBox

        panel = self._panel()
        panel.set_backend("mace")
        panel.btn_mace_advanced.setChecked(True)
        panel.set_local_mace_models([("file:C:/models/a_very_long_fine_tuned_model_name_for_the_electrolyte.model", "electrolyte_ft (a_very_long_fine_tuned_model_name_for_the_electrolyte.model)")])
        panel.set_mace_heads(("pt_head", "pbe_very_long_head_name"), "pbe_very_long_head_name")
        panel.set_mace_info("a_very_long_fine_tuned_model_name_for_the_electrolyte.model · float32 · heads: pt_head, pbe · 12 elements")
        for combo in panel.findChildren(QComboBox):
            self.assertIsInstance(combo, StyledComboBox)
            self.assertEqual(combo.sizeAdjustPolicy(), QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self.assertLess(combo.minimumSizeHint().width(), 250, combo.toolTip())
        for w in panel.findChildren(QAbstractButton):
            self.assertLessEqual(w.minimumSizeHint().width(), 240, w.text())
        # Long file names wrap or clip: the info label gives up width instead of widening the lens
        self.assertEqual(panel.lbl_mace_info.sizePolicy().horizontalPolicy(), QSizePolicy.Policy.Ignored)
        self.assertLessEqual(panel.minimumSizeHint().width(), 240)
        self.assertNotIn("rgba(", panel.styleSheet())

    def test_local_models_heads_and_remove_button(self) -> None:
        panel = self._panel()
        panel.set_backend("mace")
        changes: list[str] = []
        removed: list[str] = []
        panel.mace_model_changed.connect(changes.append)
        panel.mace_remove_requested.connect(removed.append)
        n = panel.combo_mace_model.count()
        panel.set_local_mace_models([("file:C:/m/ft.model", "ft (ft.model)"), ("file:C:/m/old.pt", "old (old.pt) [missing]")], select="file:C:/m/ft.model")
        self.assertEqual(panel.combo_mace_model.count(), n + 3)  # separator + 2 local models
        self.assertEqual(panel.mace_model(), "file:C:/m/ft.model")
        self.assertEqual(changes, ["file:C:/m/ft.model"])
        self.assertFalse(panel.btn_mace_remove.isHidden())
        panel.btn_mace_remove.click()
        self.assertEqual(removed, ["file:C:/m/ft.model"])

        panel.set_mace_heads(("pt_head", "pbe"), "pbe")
        self.assertFalse(panel.head_box.isHidden())
        self.assertEqual(panel.mace_head(), "pbe")
        self.assertEqual(panel.relax_options()["head"], "pbe")
        panel.set_mace_heads(("Default",), "Default")
        self.assertTrue(panel.head_box.isHidden())
        self.assertIsNone(panel.mace_head())

        # Refilling keeps the choice; dropping the chosen model falls back to the default foundation model
        panel.set_local_mace_models([("file:C:/m/ft.model", "ft (ft.model)")])
        self.assertEqual(panel.mace_model(), "file:C:/m/ft.model")
        self.assertEqual(len(changes), 1)
        panel.set_local_mace_models([])
        self.assertEqual(panel.mace_model(), "mp:medium")
        self.assertEqual(panel.combo_mace_model.count(), n)
        self.assertEqual(changes[-1], "mp:medium")
        self.assertTrue(panel.btn_mace_remove.isHidden())

    def test_legacy_backend_maps_to_mace(self) -> None:
        panel = self._panel()
        for key in ("uma", "CHGNet", "sevennet", "orb"):
            panel.set_backend("declash")
            self.assertTrue(panel.set_backend(key), key)
            self.assertEqual(panel.backend(), "mace")
            self.assertIn(key.lower(), panel.status_text)
            self.assertIn("MACE", panel.status_text)
            self.assertEqual(panel.lbl_relax_status.property("warn"), "true")
        self.assertFalse(panel.set_backend("no_such_backend"))


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestMaceController(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_mace_settings_")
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
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        qs = _studio_qsettings()
        qs.clear()
        qs.sync()
        self._tmp = tempfile.TemporaryDirectory(prefix="atmos_mace_")
        self.tmp = Path(self._tmp.name)
        self.model = self.tmp / "mace_ft.model"
        self.model.write_bytes(b"fake checkpoint")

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

    def _open(self, path: Path):
        win = self._window()
        win.open_path(str(path))
        self.assertTrue(
            _process_until(self.app, lambda: win._structure_cache is not None and win._edit_base_path == str(path)),
            f"{path.name} did not load",
        )
        return win

    @staticmethod
    def _close(win) -> None:
        win.confirm_unsaved_edits = False
        win.close()

    def _add_model(self, win, info: MaceModelInfo) -> mock.MagicMock:
        with mock.patch(f"{CTRL}.inspect_mace_model", return_value=info) as fake:
            self.assertTrue(win.add_mace_model(str(self.model)))
            self.assertTrue(_process_until(self.app, lambda: not win.mol_builder_panel.busy, 3.0))
        return fake

    # -- tests --

    def test_add_inspect_persist_and_restore(self) -> None:
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        win = self._window()
        panel = win.mol_builder_panel
        panel.set_backend("mace")
        value = f"file:{self.model.resolve()}"

        fake = self._add_model(win, _info(self.model))
        fake.assert_called_once()
        self.assertEqual(fake.call_args.args[0], str(self.model.resolve()))
        self.assertEqual(panel.mace_model(), value)
        self.assertEqual(panel.combo_mace_model.currentText(), "mace_ft (mace_ft.model)")
        self.assertFalse(panel.head_box.isHidden())
        self.assertEqual(panel.mace_head(), "pbe")
        self.assertIn("mace_ft.model · float32 · heads: pt_head, pbe", panel.lbl_mace_info.text())
        self.assertIn("3 elements", panel.lbl_mace_info.text())
        self.assertIn("MACE model ready", panel.status_text)

        # Cached by (path, mtime, size): picking the same file again does not start the worker
        panel.set_mace_model("mp:small")
        self.assertTrue(panel.head_box.isHidden())
        with mock.patch(f"{CTRL}.inspect_mace_model") as again:
            self.assertTrue(win.add_mace_model(str(self.model)))
            again.assert_not_called()
        self.assertEqual(panel.mace_model(), value)
        self.assertIsNone(win._mol_task)

        panel.combo_mace_head.setCurrentIndex(panel.combo_mace_head.findData("pt_head"))
        panel.set_mace_advanced(device="cpu", dtype="float64", cueq="off")
        win._save_qsettings()
        saved = json.loads(str(_studio_qsettings().value("relax/mace_models")))
        self.assertEqual(len(saved), 1)
        self.assertEqual(
            {k: saved[0][k] for k in ("alias", "path", "heads", "default_head", "dtype", "r_max", "elements")},
            {"alias": "mace_ft", "path": str(self.model.resolve()), "heads": ["pt_head", "pbe"], "default_head": "pbe",
             "dtype": "float32", "r_max": 5.0, "elements": ["H", "C", "O"]},
        )
        self.assertEqual(set(saved[0]), {"alias", "path", "mtime", "size", "heads", "default_head", "dtype", "r_max", "elements", "last_used"})
        selection = json.loads(str(_studio_qsettings().value("relax/mace_selection")))
        self.assertEqual(selection, {"model": value, "head": "pt_head", "device": "cpu", "dtype": "float64", "cueq": "off"})
        self._close(win)

        win2 = self._window()
        panel2 = win2.mol_builder_panel
        self.assertEqual(panel2.mace_model(), value)
        self.assertEqual(panel2.mace_head(), "pt_head")
        self.assertEqual({k: panel2.mace_options()[k] for k in ("device", "dtype", "cueq")}, {"device": "cpu", "dtype": "float64", "cueq": "off"})

        self.assertTrue(win2.forget_mace_model(value))
        self.assertEqual(panel2.mace_model(), "mp:medium")
        self.assertEqual(win2._mace_models, [])
        self.assertTrue(panel2.head_box.isHidden())

    def test_missing_file_is_kept_and_warned(self) -> None:
        win = self._open(_methanol_xyz(self.tmp / "methanol.xyz"))
        panel = win.mol_builder_panel
        panel.set_backend("mace")
        self._add_model(win, _info(self.model))
        value = f"file:{self.model.resolve()}"
        panel.set_mace_model("mp:medium")
        self.model.unlink()
        win._refresh_mace_models()
        k = panel.combo_mace_model.findData(value)
        self.assertGreaterEqual(k, 0)
        self.assertTrue(panel.combo_mace_model.itemText(k).endswith("[missing]"))
        panel.combo_mace_model.setCurrentIndex(k)
        self.assertIn("missing on disk", panel.status_text)
        self.assertEqual(panel.lbl_relax_status.property("warn"), "true")
        self.assertTrue(panel.head_box.isHidden())
        with mock.patch(f"{CTRL}.run_quick_relax") as fake:
            self.assertFalse(win.run_mol_relax())
            fake.assert_not_called()
        self.assertIn("MACE model file is missing", panel.status_text)
        self.assertIsNone(win._mol_task)

        # Restoring a saved list whose file is gone does not crash either
        win._save_qsettings()
        self._close(win)
        win2 = self._window()
        self.assertEqual(win2.mol_builder_panel.mace_model(), value)
        self.assertIn("missing on disk", win2.mol_builder_panel.status_text)

    def test_unsupported_elements_never_start_the_worker(self) -> None:
        win = self._open(_methanol_xyz(self.tmp / "methanol.xyz"))
        panel = win.mol_builder_panel
        panel.set_backend("mace")
        self._add_model(win, _info(self.model, elements=("H", "O")))
        seq = win._mol_req_seq
        with mock.patch(f"{CTRL}.run_quick_relax") as fake:
            self.assertFalse(win.run_mol_relax())
            fake.assert_not_called()
        self.assertEqual(win._mol_req_seq, seq)
        self.assertIsNone(win._mol_task)
        self.assertIn("mace_ft.model does not support element(s): C", panel.status_text)
        self.assertEqual(panel.lbl_relax_status.property("warn"), "true")
        self.assertEqual(win.doc.edit_journal, [])

    def test_relax_forwards_mace_options_and_reports_the_model(self) -> None:
        win = self._open(_methanol_xyz(self.tmp / "methanol.xyz"))
        panel = win.mol_builder_panel
        panel.set_backend("mace")
        self._add_model(win, _info(self.model))
        panel.set_mace_advanced(device="cpu", dtype="float32", cueq="off")
        value = f"file:{self.model.resolve()}"
        unit = win.doc.unit_structure
        uid0 = structure_uids(unit)[0]
        target = np.asarray(unit["positions"][0], dtype=float) + [0.0, 0.0, 0.05]
        meta = {"model": value, "head": "pbe", "device": "cpu", "dtype": "float32", "cueq": "off"}
        with mock.patch(f"{CTRL}.run_quick_relax", return_value=_relax_result(uid0, target, meta)) as fake:
            self.assertTrue(win.run_mol_relax())
            self.assertTrue(_process_until(self.app, lambda: len(win.doc.edit_journal) == 1, 3.0))
        kwargs = fake.call_args.kwargs
        self.assertEqual(
            {k: kwargs[k] for k in ("backend", "model", "head", "device", "dtype", "cueq")},
            {"backend": "mace", "model": value, "head": "pbe", "device": "cpu", "dtype": "float32", "cueq": "off"},
        )
        self.assertIn("MACE (mace_ft.model, head pbe): 1 atom(s) moved", panel.status_text)
        self.assertEqual(win.doc.edit_journal[0].params["metadata"]["model"], value)

    def test_legacy_backend_request_runs_mace(self) -> None:
        win = self._open(_methanol_xyz(self.tmp / "methanol.xyz"))
        unit = win.doc.unit_structure
        uid0 = structure_uids(unit)[0]
        target = np.asarray(unit["positions"][0], dtype=float) + [0.0, 0.0, 0.05]
        self.assertEqual(win.mol_builder_panel.backend(), "declash")
        with mock.patch(f"{CTRL}.run_quick_relax", return_value=_relax_result(uid0, target, {"model": "mp:medium"})) as fake:
            self.assertTrue(win.run_mol_relax({"backend": "uma"}))
            self.assertTrue(_process_until(self.app, lambda: len(win.doc.edit_journal) == 1, 3.0))
        kwargs = fake.call_args.kwargs
        self.assertEqual((kwargs["backend"], kwargs["model"]), ("mace", "mp:medium"))
        self.assertIn("MACE (MACE-MP-0 medium)", win.mol_builder_panel.status_text)


if __name__ == "__main__":
    unittest.main()
