"""Slice 2A · S2: (hkl) lattice planes (OpenGL / Cycles parity), Structure-lens Symmetry & Wyckoff and
Lattice Planes sections, and crystallographic camera alignment ([uvw] / ⊥(hkl))."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from atmos_studio.convert import structure_uids
from atmos_studio.core.crystallography import (
    LATTICE_PLANE_PALETTE,
    camera_quat_for_axis,
    d_spacing,
    lattice_plane_polygon,
)
from atmos_studio.qt_gui import HAS_PYSIDE6
from atmos_studio.viewport3d import ViewportScene, _resolve_lattice_plane_meshes, build_lattice_plane_meshes

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"
CU108 = EXAMPLES / "fcc_cu_bulk.cif"  # 3x3x3 conventional fcc Cu (108 atoms), Fm-3m
CO_PT = EXAMPLES / "co_on_pt111.vasp"
NEB = EXAMPLES / "05_neb_diffusion_5frames.xyz"
HAS_SPGLIB = importlib.util.find_spec("spglib") is not None

A_CU = 3.615
CU_CELL = (np.eye(3) * A_CU).tolist()
CU_SITES = [("Cu", (0.0, 0.0, 0.0)), ("Cu", (0.0, 0.5, 0.5)), ("Cu", (0.5, 0.0, 0.5)), ("Cu", (0.5, 0.5, 0.0))]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_poscar(path: Path, cell, sites, title: str = "atmos slice2a test") -> Path:
    order = list(dict.fromkeys(el for el, _ in sites))
    lines = [title, "1.0"]
    lines += ["  " + " ".join(f"{float(x):.10f}" for x in row) for row in cell]
    lines.append(" ".join(order))
    lines.append(" ".join(str(sum(1 for e, _ in sites if e == el)) for el in order))
    lines.append("Direct")
    for el in order:
        lines += [" ".join(f"{float(v):.10f}" for v in f) for e, f in sites if e == el]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _li2mno3():
    """Synthetic C2/m Li2MnO3 (Z = 4, 24 atoms) from its six Wyckoff orbits (unique axis b)."""
    beta = np.radians(109.46)
    cell = [[4.93, 0.0, 0.0], [0.0, 8.53, 0.0], [5.03 * np.cos(beta), 0.0, 5.03 * np.sin(beta)]]
    asym = [
        ("Li", (0.0, 0.5, 0.0)),  # 2b
        ("Li", (0.0, 0.0, 0.5)),  # 2c
        ("Li", (0.0, 0.661, 0.5)),  # 4h
        ("Mn", (0.0, 0.167, 0.0)),  # 4g
        ("O", (0.219, 0.0, 0.227)),  # 4i
        ("O", (0.254, 0.321, 0.223)),  # 8j
    ]
    rots = [np.diag(d).astype(float) for d in ((1, 1, 1), (-1, 1, -1), (-1, -1, -1), (1, -1, 1))]
    shifts = [np.zeros(3), np.array([0.5, 0.5, 0.0])]
    sites: list[tuple[str, np.ndarray]] = []
    for el, p in asym:
        for rot in rots:
            for t in shifts:
                q = np.mod(rot @ np.asarray(p, dtype=float) + t, 1.0)
                q[np.isclose(q, 1.0, atol=1e-8)] = 0.0
                dup = any(
                    e == el and np.all(np.minimum(np.abs(q - s), 1.0 - np.abs(q - s)) < 1e-4) for e, s in sites
                )
                if not dup:
                    sites.append((el, q))
    return cell, sites


def _same_polygon(a, b, tol: float = 1e-6) -> bool:
    pa = np.asarray(a, dtype=float).reshape(-1, 3)
    pb = np.asarray(b, dtype=float).reshape(-1, 3)
    if pa.shape != pb.shape:
        return False
    return all(float(np.min(np.linalg.norm(pb - p, axis=1))) <= tol for p in pa)


def _same_cycle(a, b, tol: float = 1e-6) -> bool:
    """``b`` lists the vertices of ``a`` in the same cyclic order (any start vertex)."""
    pa = np.asarray(a, dtype=float).reshape(-1, 3)
    pb = np.asarray(b, dtype=float).reshape(-1, 3)
    if pa.shape != pb.shape or len(pa) == 0:
        return pa.shape == pb.shape
    start = int(np.argmin(np.linalg.norm(pb - pa[0], axis=1)))
    return bool(np.allclose(np.roll(pb, -start, axis=0), pa, atol=tol))


def _quat_close(a, b, tol: float = 1e-5) -> bool:
    qa = np.asarray(a, dtype=float)
    qb = np.asarray(b, dtype=float)
    return min(float(np.linalg.norm(qa - qb)), float(np.linalg.norm(qa + qb))) <= tol


def _process_until(app, predicate, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def _load_scene_builder():
    """Import ``scene_builder`` with stub ``bpy`` / ``mathutils`` (the Blender add-on module)."""
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.context = types.SimpleNamespace()  # type: ignore[attr-defined]
    fake_bpy.data = types.SimpleNamespace()  # type: ignore[attr-defined]
    fake_bpy.types = types.SimpleNamespace(  # type: ignore[attr-defined]
        Material=object, bpy_prop=object, Collection=object, Mesh=object, Object=object, Scene=object,
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Matrix = object  # type: ignore[attr-defined]
    fake_mathutils.Quaternion = object  # type: ignore[attr-defined]
    fake_mathutils.Vector = object  # type: ignore[attr-defined]
    with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils}):
        sys.modules.pop("atmos_studio.scene_builder", None)
        import atmos_studio.scene_builder as sb
    sys.modules.pop("atmos_studio.scene_builder", None)
    return sb


# ---------------------------------------------------------------------------
# Renderer-neutral geometry (no Qt)
# ---------------------------------------------------------------------------


class TestLatticePlaneGeometry(unittest.TestCase):
    def test_build_meshes_cubic(self) -> None:
        cell = np.asarray(CU_CELL)
        meshes = build_lattice_plane_meshes([{"hkl": [1, 1, 1]}], cell)
        self.assertEqual(len(meshes), 1)
        m = meshes[0]
        self.assertAlmostEqual(m["d_spacing"], A_CU / np.sqrt(3.0), places=9)
        self.assertEqual((m["offset"], m["color"], m["label"]), (1.0, LATTICE_PLANE_PALETTE[0], "(111)"))
        self.assertTrue(_same_polygon(m["vertices"], cell))  # through the a, b and c corners

        hexagon = build_lattice_plane_meshes([{"hkl": [1, 1, 1], "offset": 1.5}], cell)[0]
        self.assertEqual(len(hexagon["vertices"]), 6)
        self.assertEqual(build_lattice_plane_meshes([{"hkl": [1, 1, 1], "offset": 0.0}], cell)[0]["vertices"], [])
        shifted = build_lattice_plane_meshes(
            [{"hkl": [0, 0, 1], "offset": 2.0}], cell, origin=(1.0, 2.0, 3.0), boundary=(0, 2, 0, 1, 0, 3)
        )[0]["vertices"]
        self.assertEqual(len(shifted), 4)
        np.testing.assert_allclose(np.asarray(shifted)[:, 2], 3.0 + 2.0 * A_CU)
        with self.assertRaises(ValueError):
            build_lattice_plane_meshes([{"hkl": [0, 0, 0]}], cell)
        with self.assertRaises(ValueError):
            build_lattice_plane_meshes([{"hkl": [1, 0, 0], "bogus": 1}], cell)

    def test_viewport_scene_resolves_planes(self) -> None:
        cell = np.asarray(CU_CELL)
        struct = {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]], "has_cell": True, "cell": CU_CELL}
        scene = ViewportScene.from_neutral_dict(dict(struct), style={"lattice_planes": [{"hkl": [1, 1, 1]}]})
        self.assertEqual(len(scene.lattice_planes), 1)
        self.assertTrue(_same_polygon(scene.lattice_planes[0]["vertices"], cell))
        self.assertEqual(ViewportScene.from_neutral_dict(dict(struct), style={}).lattice_planes, [])

        # Precomputed GUI meshes win over style specs (unit-cell basis + displayed boundary box)
        pre = [{"hkl": [0, 0, 1], "vertices": [[0, 0, 1], [1, 0, 1], [1, 1, 1]], "color": "#8E3B52", "alpha": 0.3, "visible": False}]
        with_pre = ViewportScene.from_neutral_dict(
            dict(struct, lattice_planes=pre), style={"lattice_planes": [{"hkl": [1, 1, 1]}]}
        )
        self.assertEqual(len(with_pre.lattice_planes), 1)
        self.assertEqual(with_pre.lattice_planes[0]["hkl"], [0, 0, 1])
        self.assertFalse(with_pre.lattice_planes[0]["visible"])
        # Cell-less structures ignore style planes; a singular cell degrades to no planes
        self.assertEqual(
            _resolve_lattice_plane_meshes({}, {"lattice_planes": [{"hkl": [1, 1, 1]}]}, has_cell=False, cell_vecs=cell, origin=np.zeros(3)),
            [],
        )
        self.assertEqual(
            _resolve_lattice_plane_meshes({}, {"lattice_planes": [{"hkl": [1, 1, 1]}]}, has_cell=True, cell_vecs=np.zeros((3, 3)), origin=np.zeros(3)),
            [],
        )


class TestSceneBuilderLatticePlaneParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sb = _load_scene_builder()

    def test_palette_and_defaults_match_core(self) -> None:
        from atmos_studio.core.crystallography import DEFAULT_LATTICE_PLANE_ALPHA, DEFAULT_LATTICE_PLANE_OFFSET

        self.assertEqual(tuple(self.sb._LATTICE_PLANE_PALETTE_LOCAL), tuple(LATTICE_PLANE_PALETTE))
        self.assertEqual(self.sb._LATTICE_PLANE_DEFAULT_ALPHA, DEFAULT_LATTICE_PLANE_ALPHA)
        self.assertEqual(self.sb._LATTICE_PLANE_DEFAULT_OFFSET, DEFAULT_LATTICE_PLANE_OFFSET)

    def test_clip_matches_core_polygon(self) -> None:
        li_cell, _ = _li2mno3()
        hex_cell = [[3.0, 0.0, 0.0], [-1.5, 1.5 * np.sqrt(3.0), 0.0], [0.0, 0.0, 5.0]]
        cases = 0
        for cell in (CU_CELL, li_cell, hex_cell):
            for hkl in ([1, 1, 1], [1, 0, 0], [1, -1, 0], [0, 0, 1], [2, 1, -1], [-1, 1, 3]):
                for off in (-1.0, 0.0, 0.5, 1.0, 1.5, 2.25):
                    for bnd in (None, (0, 2, 0, 1, 0, 1), (-0.5, 1.5, -0.25, 1.0, 0.0, 2.0)):
                        origin = (0.4, -1.1, 2.0)
                        core = lattice_plane_polygon(cell, hkl, off, boundary=bnd, origin=origin)
                        local = self.sb.clip_lattice_plane_local(cell, hkl, off, boundary=bnd, origin=origin)
                        self.assertTrue(
                            _same_polygon(core, local), f"cell={cell} hkl={hkl} off={off} bnd={bnd}: {core} vs {local}"
                        )
                        if len(core) >= 3:
                            # Same winding (counter-clockwise seen from +n_hkl); the start vertex may rotate
                            self.assertTrue(_same_cycle(core, local), f"winding differs: {core} vs {local}")
                            cases += 1
        self.assertGreater(cases, 50)
        self.assertEqual(self.sb.clip_lattice_plane_local(np.zeros((3, 3)), [1, 1, 1]), [])
        self.assertEqual(self.sb.clip_lattice_plane_local(CU_CELL, [0, 0, 0]), [])

    def test_resolve_matches_viewport(self) -> None:
        struct = {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]], "has_cell": True, "cell": CU_CELL, "origin": [0.5, 0.0, 0.0]}
        style = {"lattice_planes": [{"hkl": [1, 1, 1], "offset": 1.5}, {"hkl": [0, 0, 1], "alpha": 0.2, "visible": False}]}
        sb_planes = self.sb.resolve_lattice_plane_meshes(dict(struct), style)
        vp_planes = _resolve_lattice_plane_meshes(
            dict(struct), style, has_cell=True, cell_vecs=np.asarray(CU_CELL), origin=np.asarray(struct["origin"])
        )
        self.assertEqual(len(sb_planes), 2)
        for a, b in zip(sb_planes, vp_planes):
            self.assertEqual((a["hkl"], a["color"], a["visible"]), (b["hkl"], b["color"], b["visible"]))
            self.assertAlmostEqual(a["alpha"], b["alpha"])
            self.assertTrue(_same_polygon(a["vertices"], b["vertices"]))
        self.assertEqual(len(sb_planes[0]["vertices"]), 6)

        # Precomputed meshes (GUI) pass straight through; cell-less structures get none from style
        pre = [{"hkl": [0, 0, 1], "vertices": [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], "color": "#5E7891"}]
        out = self.sb.resolve_lattice_plane_meshes(dict(struct, lattice_planes=pre), style)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["vertices"][2], (1.0, 1.0, 1.0))
        self.assertEqual(self.sb.resolve_lattice_plane_meshes(dict(struct, has_cell=False), style), [])
        self.assertEqual(self.sb.resolve_lattice_plane_meshes(dict(struct), {}), [])


class TestLazyImports(unittest.TestCase):
    @unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
    def test_qt_gui_import_keeps_heavy_deps_lazy(self) -> None:
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys\n"
                    "import atmos_studio.qt_gui, atmos_studio.qt_gui.window, atmos_studio.qt_gui.cryst_controller\n"
                    "import atmos_studio.qt_gui.cryst_widgets, atmos_studio.core.crystallography\n"
                    "bad = sorted({'ase', 'spglib', 'scipy'} & set(sys.modules))\n"
                    "assert not bad, bad\n"
                ),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])


# ---------------------------------------------------------------------------
# Studio GUI
# ---------------------------------------------------------------------------


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestSlice2ACrystallographyGui(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_s2a_test_settings_")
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
        self._tmp = tempfile.TemporaryDirectory(prefix="atmos_s2a_")
        self.tmp = Path(self._tmp.name)
        self.cu_conv = _write_poscar(self.tmp / "cu_conv.vasp", CU_CELL, CU_SITES, "fcc Cu conventional")
        li_cell, li_sites = _li2mno3()
        self.li2mno3 = _write_poscar(self.tmp / "li2mno3.vasp", li_cell, li_sites, "Li2MnO3 C2/m")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # -- helpers --

    def _window(self):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win.chk_auto_preview.setChecked(False)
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
        pop = getattr(win, "align_popover", None)
        if pop is not None:
            pop.close()
        win.close()

    def _set_rep_x(self, win, value: float) -> None:
        """Set the Boundary ``a`` max and wait for the debounced in-place reload (atom count changes)."""
        n0 = len(win._structure_cache["symbols"])
        win.spin_rep_x.setValue(float(value))
        self.assertTrue(
            _process_until(self.app, lambda: len(win._structure_cache["symbols"]) != n0),
            f"boundary a-max {value} did not reload ({len(win._structure_cache['symbols'])} atoms)",
        )
        self.app.processEvents()

    # -- Symmetry & Wyckoff --

    @unittest.skipUnless(HAS_SPGLIB, "spglib is not installed")
    def test_symmetry_badges_and_info_rows(self) -> None:
        win = self._open(CU108)
        try:
            panel = win.symmetry_panel
            self.assertEqual(win.sec_symmetry._badge_text, "Fm-3m (#225)")
            self.assertEqual(panel.lbl_space_group.text(), "Fm-3m (#225)")
            self.assertEqual(panel.lbl_crystal_system.text(), "Cubic")
            self.assertEqual(panel.lbl_point_group.text(), "m-3m")
            self.assertEqual(panel.table_wyckoff.rowCount(), 1)  # one 4a Cu orbit (108 atoms)
            self.assertEqual(panel.table_wyckoff.item(0, 2).text(), "108")
            self.assertTrue(panel.btn_primitive.isVisibleTo(panel))
            self.assertFalse(panel.lbl_note.isVisibleTo(panel))
            from PySide6.QtCore import Qt

            self.assertEqual(panel.table_wyckoff.horizontalScrollBarPolicy(), Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.assertLessEqual(panel.table_wyckoff.maximumHeight(), 180)
        finally:
            self._close(win)

        self.assertEqual(len(_li2mno3()[1]), 24)
        win = self._open(self.li2mno3)
        try:
            panel = win.symmetry_panel
            self.assertEqual(win.sec_symmetry._badge_text, "C2/m (#12)")
            self.assertEqual(panel.lbl_crystal_system.text(), "Monoclinic")
            self.assertEqual(panel.lbl_point_group.text(), "2/m")
            info = win._current_symmetry_info()
            self.assertIsNotNone(info)
            self.assertEqual(panel.table_wyckoff.rowCount(), 6)
            self.assertEqual(sorted(o.multiplicity for o in info.orbits), [2, 2, 4, 4, 4, 8])
            self.assertEqual(sorted(o.element for o in info.orbits), ["Li", "Li", "Li", "Mn", "O", "O"])
        finally:
            self._close(win)

    @unittest.skipUnless(HAS_SPGLIB, "spglib is not installed")
    def test_symprec_change_reanalyzes(self) -> None:
        # One Cu displaced by 0.03 Å: below the tolerance at 1e-1 Å (Fm-3m), above it at 1e-2 Å
        sites = list(CU_SITES)
        sites[1] = ("Cu", (0.03 / A_CU, 0.5, 0.5))
        path = _write_poscar(self.tmp / "cu_distorted.vasp", CU_CELL, sites)
        win = self._open(path)
        try:
            panel = win.symmetry_panel
            self.assertAlmostEqual(panel.symprec(), 1e-2)
            low = win._current_symmetry_info()
            self.assertIsNotNone(low)
            self.assertNotEqual(low.number, 225)
            idx = next(i for i in range(panel.combo_symprec.count()) if abs(panel.combo_symprec.itemData(i) - 0.1) < 1e-12)
            panel.combo_symprec.setCurrentIndex(idx)  # emits symprec_changed -> immediate re-analysis
            high = win._current_symmetry_info()
            self.assertIsNotNone(high)
            self.assertEqual(high.number, 225)
            self.assertEqual(win._symmetry_cache["symprec"], 0.1)
            self.assertEqual(win.sec_symmetry._badge_text, "Fm-3m (#225)")
            self.assertIn("Fm-3m (#225)", win.lbl_status.text())
        finally:
            self._close(win)

    @unittest.skipUnless(HAS_SPGLIB, "spglib is not installed")
    def test_wyckoff_row_selects_orbit_including_boundary_copies(self) -> None:
        win = self._open(self.li2mno3)
        try:
            info = win._current_symmetry_info()
            row = next(i for i, o in enumerate(info.orbits) if o.element == "Mn")
            members = set(info.orbits[row].member_uids)
            self.assertEqual(len(members), 4)

            def expected() -> set[int]:
                return {i for i, u in enumerate(structure_uids(win._structure_cache)) if int(u) in members}

            win.symmetry_panel.table_wyckoff.cellClicked.emit(row, 0)
            self.assertEqual(win._selected_atoms, expected())
            self.assertGreaterEqual(len(win._selected_atoms), 4)
            self.assertIn(info.orbits[row].label, win.lbl_status.text())

            # 2x1x1 boundary: every periodic copy of the orbit is selected
            self._set_rep_x(win, 2.0)
            win._selected_atoms = set()
            n_sel = win._on_wyckoff_orbit_selected(row)
            self.assertEqual(win._selected_atoms, expected())
            self.assertEqual(n_sel, len(expected()))
            self.assertGreaterEqual(n_sel, 8)
        finally:
            self._close(win)

    @unittest.skipUnless(HAS_SPGLIB, "spglib is not installed")
    def test_apply_wyckoff_labels_by_uid_and_undo(self) -> None:
        win = self._open(self.li2mno3)
        try:
            before = list(win._structure_cache.get("site_labels") or [])
            win._record_history_snapshot()
            info = win._current_symmetry_info()
            by_uid = {int(u): lab for u, lab in zip(info.uids, info.site_labels)}

            win.symmetry_panel.btn_apply_labels.click()
            labels = win._structure_cache["site_labels"]
            uids = structure_uids(win._structure_cache)
            self.assertEqual(labels, [by_uid[int(u)] for u in uids])
            self.assertEqual(len(set(labels)), 6)
            self.assertEqual(win.apply_wyckoff_site_labels(), 0)  # already applied: no extra undo step
            self.assertEqual(win._vp_scene.site_labels, labels)  # tooltips / site_colors read the scene labels

            win.undo()
            self.assertTrue(_process_until(self.app, lambda: not win._site_label_overrides))
            self.assertEqual(list(win._structure_cache.get("site_labels") or []), before)
            win.redo()
            self.assertTrue(_process_until(self.app, lambda: bool(win._site_label_overrides)))
            self.assertEqual(len(set(win._structure_cache["site_labels"])), 6)

            # Boundary copies follow their unit atom (by uid) after an in-place reload
            self._set_rep_x(win, 2.0)
            uids2 = structure_uids(win._structure_cache)
            self.assertGreater(len(uids2), len(uids))
            self.assertEqual(win._structure_cache["site_labels"], [by_uid[int(u)] for u in uids2])
        finally:
            self._close(win)

    @unittest.skipUnless(HAS_SPGLIB, "spglib is not installed")
    def test_to_primitive_and_conventional_open_new_tabs(self) -> None:
        win = self._open(CU108)
        try:
            win._derived_structure_dir = self.tmp / "derived"
            self.assertTrue(win.standardize_to_new_tab(True))
            prim = self.tmp / "derived" / "fcc_cu_bulk_primitive.vasp"
            self.assertTrue(prim.is_file())
            self._wait_loaded(win, prim)
            self.assertEqual((len(win.open_documents), win.active_document_index), (2, 1))
            self.assertEqual(len(win.doc.unit_structure["symbols"]), 1)

            self.assertTrue(win.switch_document(0))
            self.assertEqual(len(win.doc.unit_structure["symbols"]), 108)  # the source tab stays as it was
            win.symmetry_panel.btn_conventional.click()
            self.app.processEvents()
            self.assertEqual(len(win.open_documents), 2)  # S4: UI button runs in-place EditJournal
            self.assertEqual(len(win.doc.unit_structure["symbols"]), 4)
            self.assertEqual(win.sec_symmetry._badge_text, "Fm-3m (#225)")
            win.undo()
            self.app.processEvents()
            self.assertEqual(len(win.doc.unit_structure["symbols"]), 108)

            self.assertTrue(win.standardize_to_new_tab(False))
            conv = self.tmp / "derived" / "fcc_cu_bulk_conventional.vasp"
            self._wait_loaded(win, conv)
            self.assertEqual(len(win.open_documents), 3)
            self.assertEqual(len(win.doc.unit_structure["symbols"]), 4)
            self.assertEqual(win.sec_symmetry._badge_text, "Fm-3m (#225)")

            # Tab cap: a fourth document is refused with a status note
            self.assertFalse(win.standardize_to_new_tab(True))
            self.assertEqual(len(win.open_documents), 3)
            self.assertIn("Up to 3", win.lbl_status.text())
        finally:
            self._close(win)

    def test_unavailable_note_for_multiframe_and_cellless(self) -> None:
        from atmos_studio.qt_gui.cryst_widgets import UNAVAILABLE_NOTE

        win = self._open(NEB)
        try:
            panel = win.symmetry_panel
            self.assertTrue(panel.lbl_note.text().startswith(UNAVAILABLE_NOTE))
            self.assertEqual(win.sec_symmetry._badge_text, "")
            self.assertEqual(panel.table_wyckoff.rowCount(), 0)
            self.assertFalse(win.standardize_to_new_tab(True))
            self.assertEqual(len(win.open_documents), 1)
        finally:
            self._close(win)

        mol = self.tmp / "h2o.xyz"
        mol.write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n", encoding="utf-8")
        win = self._open(mol)
        try:
            self.assertEqual(win.symmetry_panel.lbl_note.text(), UNAVAILABLE_NOTE)
            self.assertIsNone(win._lattice_plane_basis())
            self.assertFalse(win.lattice_planes_panel.btn_add.isEnabled())
            self.assertFalse(win.add_lattice_plane([1, 1, 1]))
            self.assertEqual(win._lattice_planes, [])
            self.assertIsNone(win._show_align_popover(None))
            self.assertFalse(win.align_camera_to_axis([1, 1, 0]))
        finally:
            self._close(win)

    # -- Lattice planes --

    def test_lattice_planes_crud_style_scene_and_undo(self) -> None:
        win = self._open(self.cu_conv)
        try:
            panel = win.lattice_planes_panel
            sec = win.sec_lattice_planes
            cell = np.asarray(CU_CELL)
            self.assertEqual(panel.hkl(), [1, 1, 1])
            self.assertEqual(panel.lbl_d.text(), "d = 2.09 Å")
            panel.spin_l.setValue(0)
            self.assertEqual(panel.lbl_d.text(), f"d = {A_CU / np.sqrt(2.0):.2f} Å")
            panel.spin_l.setValue(1)
            self.assertNotIn("lattice_planes", win._resolve_style_dict())
            self.assertNotIn("lattice_planes", win._structure_cache)
            self.assertEqual(sec._badge_text, "")

            # Add (111) via the quick-add row
            panel.btn_add.click()
            self.assertEqual(len(win._lattice_planes), 1)
            plane = win._lattice_planes[0]
            self.assertEqual((plane["hkl"], plane["offset"], plane["color"]), ([1, 1, 1], 1.0, LATTICE_PLANE_PALETTE[0]))
            self.assertEqual(sec._badge_text, "1 plane")
            self.assertEqual(len(panel.rows), 1)
            self.assertEqual(panel.rows[0].lbl_title.text(), "(111) · 2.09 Å")
            self.assertEqual(win._resolve_style_dict()["lattice_planes"], win._lattice_planes)
            self.assertEqual(len(win._vp_scene.lattice_planes), 1)
            self.assertTrue(_same_polygon(win._vp_scene.lattice_planes[0]["vertices"], cell))
            self.assertAlmostEqual(win._structure_cache["lattice_planes"][0]["d_spacing"], A_CU / np.sqrt(3.0))
            win.viewport.grab()  # GL paint path with a translucent plane

            # Second plane takes the next palette color
            self.assertTrue(win.add_lattice_plane([0, 0, 1], 0.5))
            self.assertEqual(win._lattice_planes[1]["color"], LATTICE_PLANE_PALETTE[1])
            self.assertEqual(sec._badge_text, "2 planes")
            self.assertEqual(len(win._vp_scene.lattice_planes[1]["vertices"]), 4)

            # Toggle visibility / offset / opacity / color from the row widgets
            row = panel.rows[0]
            row.chk_visible.setChecked(False)
            self.assertFalse(win._lattice_planes[0]["visible"])
            self.assertFalse(win._vp_scene.lattice_planes[0]["visible"])
            self.assertFalse(win._resolve_style_dict()["lattice_planes"][0]["visible"])
            row.chk_visible.setChecked(True)
            row.spin_offset.setValue(1.5)
            self.assertEqual(win._lattice_planes[0]["offset"], 1.5)
            self.assertEqual(len(win._vp_scene.lattice_planes[0]["vertices"]), 6)
            row.spin_alpha.setValue(70)
            self.assertAlmostEqual(win._lattice_planes[0]["alpha"], 0.7)
            row.btn_color.click()
            self.assertEqual(win._lattice_planes[0]["color"], LATTICE_PLANE_PALETTE[1])
            win.viewport.grab()

            # Undo / redo walk the plane edits
            win.undo()
            self.assertEqual(win._lattice_planes[0]["color"], LATTICE_PLANE_PALETTE[0])
            win.undo()
            self.assertAlmostEqual(win._lattice_planes[0]["alpha"], 0.45)
            win.undo()
            self.assertEqual(win._lattice_planes[0]["offset"], 1.0)
            self.assertEqual(len(win._vp_scene.lattice_planes[0]["vertices"]), 3)
            self.assertEqual(panel.rows[0].spin_offset.value(), 1.0)
            win.redo()
            self.assertEqual(win._lattice_planes[0]["offset"], 1.5)

            # A 2x1x1 boundary keeps the unit-cell Miller basis and clips to the displayed box
            self._set_rep_x(win, 2.0)
            self.assertEqual(len(win._lattice_planes), 2)
            self.assertEqual(panel.lbl_d.text(), "d = 2.09 Å")
            want = lattice_plane_polygon(cell, [1, 1, 1], 1.5, boundary=(0, 2, 0, 1, 0, 1), origin=win._display_origin())
            self.assertTrue(_same_polygon(win._structure_cache["lattice_planes"][0]["vertices"], want))
            self._set_rep_x(win, 1.0)

            # Remove both: the style key and the scene planes disappear
            panel.rows[1].btn_remove.click()
            self.assertEqual(len(win._lattice_planes), 1)
            self.assertTrue(win.remove_lattice_plane(0))
            self.assertEqual(win._lattice_planes, [])
            self.assertNotIn("lattice_planes", win._resolve_style_dict())
            self.assertNotIn("lattice_planes", win._structure_cache)
            self.assertEqual(win._vp_scene.lattice_planes, [])
            self.assertEqual(sec._badge_text, "")
            self.assertTrue(panel.lbl_empty.isVisibleTo(panel))
            win.undo()
            self.assertEqual(len(win._lattice_planes), 1)
        finally:
            self._close(win)

    def test_lattice_planes_are_per_document_tab(self) -> None:
        win = self._open(self.cu_conv)
        try:
            self.assertTrue(win.add_lattice_plane([1, 1, 1]))
            self.assertTrue(win.open_in_new_tab(CO_PT))
            self._wait_loaded(win, CO_PT)
            self.assertEqual(win._lattice_planes, [])
            self.assertNotIn("lattice_planes", win._resolve_style_dict())
            self.assertEqual(win.sec_lattice_planes._badge_text, "")
            self.assertTrue(win.add_lattice_plane([0, 0, 1]))
            self.assertTrue(win.add_lattice_plane([1, 0, 0]))

            self.assertTrue(win.switch_document(0))
            self.assertTrue(_process_until(self.app, lambda: win._edit_base_path == str(self.cu_conv)))
            self.assertEqual([p["hkl"] for p in win._lattice_planes], [[1, 1, 1]])
            self.assertEqual(len(win._vp_scene.lattice_planes), 1)
            self.assertEqual(win.sec_lattice_planes._badge_text, "1 plane")
            self.assertTrue(win.switch_document(1))
            self.assertTrue(_process_until(self.app, lambda: win._edit_base_path == str(CO_PT)))
            self.assertEqual([p["hkl"] for p in win._lattice_planes], [[0, 0, 1], [1, 0, 0]])
            self.assertEqual(win.sec_lattice_planes._badge_text, "2 planes")
        finally:
            self._close(win)

    def test_gl_upload_includes_plane_faces_and_border(self) -> None:
        from atmos_studio.qt_gui import gl_viewport as glv_mod
        from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport

        class _FakeGL:
            GL_ARRAY_BUFFER = 0x8892
            GL_DYNAMIC_DRAW = 0x88E8
            GL_STATIC_DRAW = 0x88E4

            @staticmethod
            def glBindBuffer(_t: int, _v: int) -> None:
                return None

            @staticmethod
            def glBufferData(_t: int, _s: int, _d, _u: int) -> None:
                return None

            @staticmethod
            def glBufferSubData(_t: int, _o: int, _s: int, _d) -> None:
                return None

        square = [[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [2.0, 2.0, 1.0], [0.0, 2.0, 1.0]]
        base = {"symbols": ["Cu"], "positions": [[1.0, 1.0, 0.0]], "has_cell": False}

        def upload(planes) -> tuple[int, int]:
            vp = AtomicGLViewport()
            try:
                vp.set_scene(ViewportScene.from_neutral_dict(dict(base, lattice_planes=planes), style={}))
                vp._geom_dirty = False
                vp._dirty_atoms = vp._dirty_bonds = vp._dirty_lines = vp._dirty_poly = vp._dirty_glows = False
                with mock.patch.object(glv_mod, "gl", _FakeGL):
                    vp._gl_ready = True
                    vp._vbo_poly, vp._vbo_lines, vp._vbo_sphere = 11, 12, 13
                    vp.mark_dirty(poly=True, lines=True)
                    vp._upload_scene_buffers()
                    return int(vp._n_poly_verts), int(vp._n_line_verts)
            finally:
                vp._vbo_poly = vp._vbo_lines = vp._vbo_sphere = 0
                vp._vbo_poly_cap = vp._vbo_lines_cap = vp._vbo_sphere_cap = 0
                vp.deleteLater()

        poly0, line0 = upload([])
        poly1, line1 = upload([{"hkl": [0, 0, 1], "vertices": square, "color": "#2B8C9E", "alpha": 0.45}])
        self.assertEqual(poly1 - poly0, 6)  # quad -> two fan triangles in the translucent pass
        self.assertEqual(line1 - line0, 8)  # four border segments
        poly2, line2 = upload([{"hkl": [0, 0, 1], "vertices": square, "visible": False}])
        self.assertEqual((poly2, line2), (poly0, line0))

    # -- Camera alignment --

    def test_camera_align_uvw_hkl_undo_and_view_roundtrip(self) -> None:
        win = self._open(self.cu_conv)
        try:
            cell = win._lattice_plane_basis()
            np.testing.assert_allclose(cell, CU_CELL)
            win._record_history_snapshot()
            q0 = tuple(win._vp_scene.quat)

            self.assertTrue(win.align_camera_to_axis([1, 1, 0], "uvw"))
            self.assertTrue(_quat_close(win._vp_scene.quat, camera_quat_for_axis(cell, [1, 1, 0], kind="uvw")))
            self.assertEqual(win.lbl_status.text(), "Aligned along [110]")
            self.assertTrue(win._use_interactive_cam)

            # Popover path for ⊥(111)
            pop = win._show_align_popover(None)
            self.assertIsNotNone(pop)
            pop.set_request("hkl", [1, 1, 1])
            pop.btn_align.click()
            q111 = camera_quat_for_axis(cell, [1, 1, 1], kind="hkl")
            self.assertTrue(_quat_close(win._vp_scene.quat, q111))
            self.assertEqual(win.lbl_status.text(), f"Aligned ⊥(111) · d = {d_spacing(cell, [1, 1, 1]):.2f} Å")
            pop.set_request("uvw", [0, 0, 0])
            pop.btn_align.click()
            self.assertTrue(pop.lbl_error.isVisibleTo(pop))
            self.assertTrue(_quat_close(win._vp_scene.quat, q111))

            # Save View -> change camera -> Load View restores the orientation
            view_path = self.tmp / "aligned.view.json"
            view_path.write_text(json.dumps(win._vp_scene.to_view_dict(win._res_w, win._res_h)), encoding="utf-8")
            self.assertTrue(win.align_camera_to_axis([0, 0, 1], "uvw"))
            self.assertFalse(_quat_close(win._vp_scene.quat, q111))
            win._view_file_value = str(view_path)
            win._apply_loaded_view_state(str(view_path))
            win._apply_view_to_viewport(win._vp_scene)
            self.assertTrue(_quat_close(win._vp_scene.quat, q111))
            win._view_file_value = ""

            # Undo steps back through the alignments to the original camera
            win.undo()
            self.assertTrue(_quat_close(win._vp_scene.quat, q111, tol=1e-5))
            win.undo()
            self.assertTrue(_quat_close(win._vp_scene.quat, camera_quat_for_axis(cell, [1, 1, 0], kind="uvw"), tol=1e-5))
            win.undo()
            self.assertTrue(_quat_close(win._vp_scene.quat, q0, tol=1e-5))

            # ⊥ button on a plane row aligns to that plane's normal
            self.assertTrue(win.add_lattice_plane([1, 1, 0]))
            win.lattice_planes_panel.rows[0].btn_align.click()
            self.assertTrue(_quat_close(win._vp_scene.quat, camera_quat_for_axis(cell, [1, 1, 0], kind="hkl")))
            self.assertTrue(win.lbl_status.text().startswith("Aligned ⊥(110)"))
        finally:
            self._close(win)

    def test_command_palette_and_quickbar_entries(self) -> None:
        from atmos_studio.qt_gui.ui_builders import DEFAULT_FAVORITE_TOOLBAR_IDS, FAVORITE_TOOLBAR_CATALOG

        ids = [entry[0] for entry in FAVORITE_TOOLBAR_CATALOG]
        self.assertIn("cam_align", ids)
        self.assertNotIn("cam_align", DEFAULT_FAVORITE_TOOLBAR_IDS)
        win = self._open(self.cu_conv)
        try:
            win._reveal_crystallography_section("planes")
            self.assertTrue(win.sec_lattice_planes.is_expanded())
            win._reveal_crystallography_section("symmetry")
            self.assertTrue(win.sec_symmetry.is_expanded())
        finally:
            self._close(win)

    @unittest.skipUnless(HAS_SPGLIB, "spglib is not installed")
    def test_preview_cache_keys_reset_close_and_l1_edit_invalidation(self) -> None:
        win = self._open(self.li2mno3)
        try:
            key_kw = dict(
                base_style_path=Path("default.json"),
                style_mtime=0.0,
                r_scale=1.0,
                b_mode="style",
                b_col="style",
                show_cell=True,
                dark_cell=True,
                crop_z=None,
                fin_key="studio",
            )
            k0_geom, k0_scene = win._build_preview_cache_keys(**key_kw)
            self.assertTrue(win.add_lattice_plane([0, 0, 1], offset=0.5))
            k1_geom, k1_scene = win._build_preview_cache_keys(**key_kw)
            self.assertNotEqual(k0_geom, k1_geom)
            self.assertNotEqual(k0_scene, k1_scene)

            win.update_lattice_plane(0, {"alpha": 0.2})
            k2_geom, _ = win._build_preview_cache_keys(**key_kw)
            self.assertNotEqual(k1_geom, k2_geom)

            self.assertGreater(win.apply_wyckoff_site_labels(), 0)
            k3_geom, _ = win._build_preview_cache_keys(**key_kw)
            self.assertNotEqual(k2_geom, k3_geom)
            self.assertTrue(bool(win._structure_cache.get("site_labels")))

            # L1 edit clears stale Wyckoff overrides; undo restores them
            res = win._commit_edit("translate_atoms", {"uids": [0], "delta": [0.05, 0.0, 0.0]})
            self.assertIsNotNone(res)
            self.assertEqual(win._site_label_overrides, {})
            self.assertFalse(win._site_label_overlay_active)
            win.undo()
            self.assertTrue(bool(win._site_label_overrides))

            # reset_scene clears planes and site labels cleanly
            self.assertTrue(win.reset_scene())
            self.assertEqual(win._lattice_planes, [])
            self.assertEqual(win._site_label_overrides, {})
            self.assertFalse(win._site_label_overlay_active)
            self.assertFalse(win.sec_lattice_planes._badge_text)
            self.assertNotIn("site_labels", win._structure_cache)

            # close to Welcome screen clears crystallography state and panels
            self.assertTrue(win.add_lattice_plane([1, 1, 0]))
            self.assertGreater(win.apply_wyckoff_site_labels(), 0)
            win.confirm_unsaved_edits = False
            self.assertTrue(win.close_document())
            self.assertEqual(win._lattice_planes, [])
            self.assertEqual(win._site_label_overrides, {})
            self.assertFalse(win._site_label_overlay_active)
            self.assertEqual(win._symmetry_cache, {})
            self.assertEqual(len(win.lattice_planes_panel.rows), 0)
            self.assertFalse(win.sec_symmetry._badge_text)
        finally:
            self._close(win)

    def test_scene_builder_lattice_plane_hardening_and_cycles_guards(self) -> None:
        sb = _load_scene_builder()

        # Non-finite / malformed inputs fail gracefully
        self.assertEqual(sb.clip_lattice_plane_local(CU_CELL, [1, 1, 1], float("nan")), [])
        self.assertEqual(sb.clip_lattice_plane_local(CU_CELL, [float("inf"), 0, 0], 1.0), [])
        self.assertEqual(
            sb.resolve_lattice_plane_meshes(
                {"lattice_planes": [{"vertices": [[0, 0, 0], [1, 0, 0], [float("nan"), 1, 0]], "color": "bad"}]},
                {},
            ),
            [],
        )
        # Cycles bounce, material skip_prefixes, shadow & BLENDED guards present in scene_builder source
        sb_src = (Path(__file__).resolve().parents[1] / "atmos_studio" / "scene_builder.py").read_text(encoding="utf-8")
        self.assertIn('"mat_lplane_"', sb_src)
        self.assertIn('("iso_", "poly_", "lattice_plane_")', sb_src)
        self.assertIn('pl_obj.visible_shadow = False', sb_src)
        self.assertIn('pl_mat.surface_render_method = "BLENDED"', sb_src)

    def test_qa_regressions_nonint_hkl_popover_and_row_layout(self) -> None:
        win = self._open(self.cu_conv)
        try:
            win.resize(1024, 768)
            win.show()
            self.app.processEvents()

            # Non-integer hkl must be rejected (never silently truncated to int)
            self.assertFalse(win.add_lattice_plane([1.5, 0, 0]))
            self.assertEqual(win._lattice_planes, [])
            self.assertFalse(win.align_camera_to_axis([1.5, 0, 0], kind="hkl"))

            # _symmetry_unavailable_note handles numpy ndarray pbc=[False, False, False]
            unit_np_false = {
                "symbols": ["Cu"],
                "positions": [[0.0, 0.0, 0.0]],
                "cell": CU_CELL,
                "has_cell": True,
                "pbc": np.array([False, False, False]),
            }
            self.assertTrue(bool(win._symmetry_unavailable_note(unit_np_false)))

            # AlignAxisPopover clears stale error on spin edit and on reopen
            win._reveal_crystallography_section("planes")
            self.app.processEvents()
            pop = win._show_align_popover(win.lattice_planes_panel.btn_align_view)
            self.assertIsNotNone(pop)
            pop.set_request("hkl", [0, 0, 0])
            pop.btn_align.click()
            self.app.processEvents()
            self.assertTrue(pop.lbl_error.isVisibleTo(pop))
            pop.spins[0].setValue(1)
            self.assertFalse(pop.lbl_error.isVisibleTo(pop))
            pop.set_request("hkl", [0, 0, 0])
            pop.btn_align.click()
            self.assertTrue(pop.lbl_error.isVisibleTo(pop))
            pop.close()
            pop = win._show_align_popover(win.lattice_planes_panel.btn_align_view)
            self.assertFalse(pop.lbl_error.isVisibleTo(pop))
            pop.close()

            # _PlaneRow compact icon buttons stay <= 24px wide so title is not crushed
            self.assertTrue(win.add_lattice_plane([1, 1, 1], offset=1.0))
            self.app.processEvents()
            row = win.lattice_planes_panel.rows[0]
            self.assertLessEqual(row.btn_align.width(), 24)
            self.assertLessEqual(row.btn_remove.width(), 24)

            # WyckoffTable gives Frac column adequate width instead of starving it behind Wyckoff/Count headers
            if HAS_SPGLIB:
                win._reveal_crystallography_section("symmetry")
                self.app.processEvents()
                tbl = win.symmetry_panel.table_wyckoff
                self.assertGreaterEqual(tbl.columnWidth(3), 80)
        finally:
            self._close(win)


if __name__ == "__main__":
    unittest.main()
