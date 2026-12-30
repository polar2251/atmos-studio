"""Slice 2A · S3: Analyze-lens Polyhedra Distortion inspector and Volumetric Analysis (2D slice,
planar average / work function, grid arithmetic), lattice planes in projects and companion styles,
the headless ``--plane`` flag, and the Studio Agent ``set_lattice_planes`` / ``align_view`` actions."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from atmos_studio.cli import _attach_plane_values, build_parser, cmd_render
from atmos_studio.convert import structure_uids
from atmos_studio.core.agent_client import translate_cli_to_actions, validate_ai_actions_payload
from atmos_studio.core.crystallography import (
    LATTICE_PLANE_PALETTE,
    POLYHEDRA_CSV_COLUMNS,
    analyze_polyhedra,
    camera_quat_for_axis,
    lattice_plane_polygon,
    normalize_lattice_planes,
    parse_lattice_plane_arg,
)
from atmos_studio.core.isosurface import VolumetricGrid, load_volumetric_grid
from atmos_studio.core.volumetric_ops import write_volumetric_grid
from atmos_studio.qt_gui import HAS_PYSIDE6

REPO_ROOT = Path(__file__).resolve().parents[1]

A_CU = 3.615
CU_CELL = (np.eye(3) * A_CU).tolist()
CU_SITES = [("Cu", (0.0, 0.0, 0.0)), ("Cu", (0.0, 0.5, 0.5)), ("Cu", (0.5, 0.0, 0.5)), ("Cu", (0.5, 0.5, 0.0))]
A_NACL = 5.64
NACL_SITES = [
    ("Na", (0.0, 0.0, 0.0)), ("Na", (0.0, 0.5, 0.5)), ("Na", (0.5, 0.0, 0.5)), ("Na", (0.5, 0.5, 0.0)),
    ("Cl", (0.5, 0.0, 0.0)), ("Cl", (0.0, 0.5, 0.0)), ("Cl", (0.0, 0.0, 0.5)), ("Cl", (0.5, 0.5, 0.5)),
]
A_STO = 3.905
SLAB_CELL = np.diag([6.0, 6.0, 30.0])
SLAB_Z = (3.0, 5.0, 7.0, 9.0, 11.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_poscar(path: Path, cell, sites, title: str = "atmos slice2a s3 test") -> Path:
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
        ("Li", (0.0, 0.5, 0.0)),
        ("Li", (0.0, 0.0, 0.5)),
        ("Li", (0.0, 0.661, 0.5)),
        ("Mn", (0.0, 0.167, 0.0)),
        ("O", (0.219, 0.0, 0.227)),
        ("O", (0.254, 0.321, 0.223)),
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


def _srtio3() -> dict:
    cell = np.eye(3) * A_STO
    fracs = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)]
    return {
        "symbols": ["Sr", "Ti", "O", "O", "O"],
        "positions": (np.asarray(fracs) @ cell).tolist(),
        "cell": cell.tolist(),
        "pbc": [True, True, True],
        "has_cell": True,
    }


def _make_grid(values: np.ndarray, *, fmt: str = "cube", normalized: bool = False, units: str = "a.u.") -> VolumetricGrid:
    """A grid on the Pt slab cell with the slab atoms."""
    n = np.asarray(values.shape, dtype=float)
    return VolumetricGrid(
        symbols=["Pt"] * len(SLAB_Z),
        positions=np.array([[0.0, 0.0, z] for z in SLAB_Z]),
        cell=SLAB_CELL.copy(),
        pbc=(True, True, True),
        origin=np.zeros(3),
        step_vecs=SLAB_CELL / n[:, None],
        data_blocks={"total": np.asarray(values, dtype=float)},
        default_channel="total",
        format=fmt,
        pbc_grid=(True, True, True),
        units=units,
        volume_normalized=normalized,
        cell_volume=abs(float(np.linalg.det(SLAB_CELL))),
    )


def _slab_potential(z: np.ndarray, slope: float = 0.0) -> np.ndarray:
    """Slab centred at z = 7 A (11 A thick, -10 eV well) in a 30 A cell; vacuum 4.85 eV centred at 22 A."""
    dzc = np.mod(z - 7.0 + 15.0, 30.0) - 15.0
    s = 0.5 * (np.tanh((dzc + 5.5) / 0.4) - np.tanh((dzc - 5.5) / 0.4))
    dv = np.mod(z - 22.0 + 15.0, 30.0) - 15.0
    vac = 4.85 + slope * dv
    return (1.0 - s) * vac + s * (-10.0 + 0.5 * np.cos(np.pi * z))


def _locpot_grid(slope: float = 0.0) -> VolumetricGrid:
    z = np.arange(120) * 0.25
    u = np.arange(4) / 4
    # in-plane modulation that averages out exactly over the plane
    data = _slab_potential(z, slope)[None, None, :] + 0.3 * np.cos(2 * np.pi * u)[:, None, None] * np.ones((4, 4, 120))
    return _make_grid(data, fmt="locpot", normalized=False, units="eV")


def _frac_mesh(shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.meshgrid(*[np.arange(n) / n for n in shape], indexing="ij")


def _same_polygon(a, b, tol: float = 1e-6) -> bool:
    pa = np.asarray(a, dtype=float).reshape(-1, 3)
    pb = np.asarray(b, dtype=float).reshape(-1, 3)
    if pa.shape != pb.shape:
        return False
    return all(float(np.min(np.linalg.norm(pb - p, axis=1))) <= tol for p in pa)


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


def _distinct_colors(img, step: int = 5) -> int:
    return len({img.pixel(x, y) for x in range(0, img.width(), step) for y in range(0, img.height(), step)})


# ---------------------------------------------------------------------------
# --plane parsing, headless injection and the in-app CLI translator
# ---------------------------------------------------------------------------


class TestPlaneArgument(unittest.TestCase):
    def test_parse_lattice_plane_arg(self) -> None:
        self.assertEqual(parse_lattice_plane_arg("1,1,1"), {"hkl": [1, 1, 1]})
        self.assertEqual(
            parse_lattice_plane_arg(" -1, 1 ,0:0.5:#2b8c9e:0.4"),
            {"hkl": [-1, 1, 0], "offset": 0.5, "color": "#2b8c9e", "alpha": 0.4},
        )
        self.assertEqual(parse_lattice_plane_arg("+2,0,-1::#356996"), {"hkl": [2, 0, -1], "color": "#356996"})
        self.assertEqual(parse_lattice_plane_arg("0,0,1:::0.7"), {"hkl": [0, 0, 1], "alpha": 0.7})
        for bad in ("0,0,0", "1,1", "1,1,1,1", "a,b,c", "1.5,0,0", "1,1,1:x", "1,1,1:0.5:teal", "1,1,1:0.5:#2B8C9E:2",
                    "1,1,1:1:#2B8C9E:0.5:extra"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_lattice_plane_arg(bad)
        with self.assertRaisesRegex(ValueError, r"plane '0,0,0'"):
            parse_lattice_plane_arg("0,0,0")

    def test_attach_plane_values_keeps_negative_miller_indices(self) -> None:
        argv = ["render", "x.vasp", "--plane", "-1,1,0:0.5", "--plane", "1,1,1", "--zoom", "1.2"]
        self.assertEqual(
            _attach_plane_values(argv),
            ["render", "x.vasp", "--plane=-1,1,0:0.5", "--plane", "1,1,1", "--zoom", "1.2"],
        )
        self.assertEqual(_attach_plane_values(["render", "x", "--plane", "--zoom"]), ["render", "x", "--plane", "--zoom"])
        self.assertEqual(_attach_plane_values(["--", "--plane", "-1,1,0"]), ["--", "--plane", "-1,1,0"])

    def test_parser_accepts_repeated_planes_and_rejects_invalid(self) -> None:
        parser = build_parser()
        args = parser.parse_args(_attach_plane_values(["render", "x.vasp", "--plane", "-1,1,0:0.5", "--plane", "1,1,1"]))
        self.assertEqual(args.plane, [{"hkl": [-1, 1, 0], "offset": 0.5}, {"hkl": [1, 1, 1]}])
        self.assertIsNone(parser.parse_args(["render", "x.vasp"]).plane)
        for bad in ("0,0,0", "1,1", "1,1,1:0.5:#ZZZZZZ"):
            with self.subTest(bad=bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(["render", "x.vasp", f"--plane={bad}"])

    def test_translate_cli_plane_to_append_action(self) -> None:
        acts = translate_cli_to_actions("atmos render cu.vasp --plane -1,1,0:0.5 --plane=1,1,1::#2B8C9E --zoom 1.2")
        self.assertEqual(acts[0], {"action": "open_path", "path": "cu.vasp"})
        planes = [a for a in acts if a["action"] == "set_lattice_planes"]
        self.assertEqual(
            planes,
            [{
                "action": "set_lattice_planes",
                "planes": [{"hkl": [-1, 1, 0], "offset": 0.5}, {"hkl": [1, 1, 1], "color": "#2B8C9E"}],
                "replace": False,
            }],
        )
        self.assertNotIn("-1,1,0:0.5", json.dumps(acts[0]))
        validate_ai_actions_payload(planes)
        with self.assertRaises(ValueError):
            translate_cli_to_actions("atmos render cu.vasp --plane 0,0,0")


class TestRenderPlaneInjection(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="atmos_s3_cli_")
        self.tmp = Path(self._tmp.name)
        self.cu = _write_poscar(self.tmp / "cu_conv.vasp", CU_CELL, CU_SITES)
        self.out_png = self.tmp / "out.png"
        self.out_png.write_bytes(b"")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _render(self, extra: list[str]) -> tuple[dict, dict]:
        captured: dict[str, dict] = {}

        def _fake_blender_run(cmd, **_kwargs):
            for flag in ("--style", "--structure"):
                if flag in cmd:
                    captured[flag] = json.loads(Path(cmd[cmd.index(flag) + 1]).read_text(encoding="utf-8"))
            if "--out" in cmd:
                Path(cmd[cmd.index("--out") + 1]).write_bytes(b"PNG")
            return mock.Mock(returncode=0, stdout="", stderr="")

        argv = ["render", str(self.cu), "-o", str(self.out_png), "--blender", str(self.out_png), *extra]
        args = build_parser().parse_args(_attach_plane_values(argv))
        with mock.patch("atmos_studio.cli.subprocess.run", side_effect=_fake_blender_run):
            self.assertEqual(cmd_render(args), 0)
        return captured["--style"], captured["--structure"]

    def test_planes_reach_style_and_supercell_meshes(self) -> None:
        style, payload = self._render(
            ["--replicate", "2", "1", "1", "--plane", "1,1,1", "--plane", "-1,1,0:0.5:#2B8C9E:0.4"]
        )
        self.assertEqual(
            style["lattice_planes"],
            normalize_lattice_planes([{"hkl": [1, 1, 1]}, {"hkl": [-1, 1, 0], "offset": 0.5, "color": "#2B8C9E", "alpha": 0.4}]),
        )
        self.assertEqual(style["lattice_planes"][0]["color"], LATTICE_PLANE_PALETTE[0])
        meshes = payload["lattice_planes"]
        self.assertEqual([m["hkl"] for m in meshes], [[1, 1, 1], [-1, 1, 0]])
        # Miller indices refer to the unit cell; the planes are clipped to the 2x1x1 box
        box = (0.0, 2.0, 0.0, 1.0, 0.0, 1.0)
        for mesh, (hkl, off) in zip(meshes, (([1, 1, 1], 1.0), ([-1, 1, 0], 0.5))):
            want = lattice_plane_polygon(np.asarray(CU_CELL), hkl, off, boundary=box, origin=(0.0, 0.0, 0.0))
            self.assertTrue(_same_polygon(mesh["vertices"], want), (hkl, mesh["vertices"]))
        self.assertEqual(meshes[1]["color"], "#2B8C9E")
        self.assertAlmostEqual(meshes[1]["alpha"], 0.4)

    def test_cli_planes_append_to_style_planes(self) -> None:
        style_path = self.tmp / "planes.style.json"
        style_path.write_text(json.dumps({"lattice_planes": [{"hkl": [0, 0, 1], "offset": 0.5}]}), encoding="utf-8")
        style, payload = self._render(["--style", str(style_path), "--plane", "1,0,0"])
        self.assertEqual([p["hkl"] for p in style["lattice_planes"]], [[0, 0, 1], [1, 0, 0]])
        self.assertEqual(style["lattice_planes"][1]["color"], LATTICE_PLANE_PALETTE[1])
        self.assertEqual(len(payload["lattice_planes"]), 2)

    def test_plane_needs_periodic_cell(self) -> None:
        mol = self.tmp / "co.xyz"
        mol.write_text("2\nCO\nC 0 0 0\nO 0 0 1.13\n", encoding="utf-8")
        args = build_parser().parse_args(
            ["render", str(mol), "-o", str(self.out_png), "--blender", str(self.out_png), "--plane", "1,1,1"]
        )
        with mock.patch("atmos_studio.cli.subprocess.run") as run, self.assertRaisesRegex(ValueError, "periodic 3D cell"):
            cmd_render(args)
        run.assert_not_called()


class TestAgentActionValidation(unittest.TestCase):
    def test_set_lattice_planes_validation(self) -> None:
        ok = [
            {"action": "set_lattice_planes", "planes": [{"hkl": [1, 1, 1]}, {"hkl": [-1, 1, 0], "offset": 0.5}]},
            {"action": "set_lattice_planes", "planes": [{"hkl": [0, 0, 1]}], "replace": False},
            {"action": "set_lattice_planes", "clear": True},
        ]
        self.assertEqual(len(validate_ai_actions_payload(ok)), 3)
        for bad, pattern in (
            ({"action": "set_lattice_planes", "planes": [{"hkl": [0, 0, 0]}]}, "set_lattice_planes"),
            ({"action": "set_lattice_planes", "planes": [{"hkl": [1, 1, 1], "tilt": 3}]}, "unknown key"),
            ({"action": "set_lattice_planes"}, "planes"),
            ({"action": "set_lattice_planes", "planes": {"hkl": [1, 1, 1]}}, "planes"),
            ({"action": "set_lattice_planes", "planes": [], "replace": "yes"}, "replace"),
            ({"action": "set_lattice_planes", "clear": 1}, "clear"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, pattern):
                validate_ai_actions_payload([bad])

    def test_align_view_validation(self) -> None:
        self.assertEqual(
            len(validate_ai_actions_payload([{"action": "align_view", "uvw": [1, 1, 0.5]}, {"action": "align_view", "hkl": [1, -1, 1]}])),
            2,
        )
        for bad, pattern in (
            ({"action": "align_view"}, "exactly one"),
            ({"action": "align_view", "uvw": [1, 0, 0], "hkl": [1, 0, 0]}, "exactly one"),
            ({"action": "align_view", "uvw": [1, 0]}, "3-element"),
            ({"action": "align_view", "hkl": [1.5, 0, 0]}, "integers"),
            ({"action": "align_view", "uvw": [0, 0, 0]}, "all zero"),
            ({"action": "align_view", "uvw": [float("nan"), 0, 1]}, "Non-finite|align_view"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, pattern):
                validate_ai_actions_payload([bad])


class TestPolyhedronDisplayIndices(unittest.TestCase):
    def test_each_center_copy_takes_its_own_ligands(self) -> None:
        from atmos_studio.qt_gui.volumetric_controller import polyhedron_center_labels, polyhedron_display_indices

        unit = _srtio3()
        res = analyze_polyhedra(unit)
        self.assertEqual(len(res), 1)
        metrics = res[0]
        self.assertEqual(polyhedron_center_labels(unit, res), ["Ti1"])
        a = A_STO
        pos = [list(p) for p in unit["positions"]]
        uids = [0, 1, 2, 3, 4]
        # Boundary ghosts on the far faces complete the octahedron of the home Ti
        for uid, shift in ((2, (0, 0, a)), (3, (0, a, 0)), (4, (a, 0, 0))):
            pos.append((np.asarray(unit["positions"][uid]) + shift).tolist())
            uids.append(uid)
        decoy = len(pos)  # an O(uid 2) copy that is not bonded to the home Ti
        pos.append((np.asarray(unit["positions"][2]) + (a, 0, 0)).tolist())
        uids.append(2)
        disp = {"symbols": ["Sr", "Ti", "O", "O", "O", "O", "O", "O", "O"], "positions": pos, "uids": uids}
        picked = polyhedron_display_indices(disp, metrics)
        self.assertEqual(picked[0], 1)
        self.assertEqual(sorted(picked), [1, 2, 3, 4, 5, 6, 7])
        self.assertNotIn(decoy, picked)

        # A second Ti copy (one cell along a) claims the decoy as its own ligand
        disp2 = {
            "symbols": disp["symbols"] + ["Ti"],
            "positions": pos + [(np.asarray(unit["positions"][1]) + (a, 0, 0)).tolist()],
            "uids": uids + [1],
        }
        self.assertEqual(sorted(polyhedron_display_indices(disp2, metrics)), [1, 2, 3, 4, 5, 6, 7, 8, 9])


# ---------------------------------------------------------------------------
# Lazy imports
# ---------------------------------------------------------------------------


class TestLazyImports(unittest.TestCase):
    @unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
    def test_analyze_lens_modules_keep_heavy_deps_lazy(self) -> None:
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys\n"
                    "import atmos_studio.qt_gui, atmos_studio.qt_gui.window\n"
                    "import atmos_studio.qt_gui.volumetric_controller, atmos_studio.qt_gui.volumetric_widgets\n"
                    "import atmos_studio.core.volumetric_ops, atmos_studio.core.crystallography\n"
                    "bad = sorted({'ase', 'spglib', 'scipy', 'matplotlib', 'tkinter'} & set(sys.modules))\n"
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
# Pure views
# ---------------------------------------------------------------------------


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestVolumetricWidgets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_nice_ticks_and_labels(self) -> None:
        from atmos_studio.qt_gui.volumetric_widgets import format_tick, nice_ticks

        ticks = nice_ticks(0.0, 10.0)
        np.testing.assert_allclose(ticks, [0.0, 2.5, 5.0, 7.5, 10.0])
        self.assertEqual([format_tick(t, ticks) for t in ticks], ["0", "2.5", "5.0", "7.5", "10.0"])
        ticks = nice_ticks(-0.3, 0.3)
        np.testing.assert_allclose(ticks, [-0.2, 0.0, 0.2], atol=1e-12)
        self.assertEqual([format_tick(t, ticks) for t in ticks], ["-0.2", "0", "0.2"])
        ticks = nice_ticks(0.0, 30.0)
        self.assertEqual([format_tick(t, ticks) for t in ticks], ["0", "10", "20", "30"])
        self.assertEqual(nice_ticks(1.0, 1.0), [1.0])
        self.assertEqual(nice_ticks(float("nan"), 1.0), [])

    def test_panels_start_with_muted_notes_and_no_jet(self) -> None:
        from PySide6.QtCore import Qt

        from atmos_studio.qt_gui.volumetric_widgets import NO_GRID_NOTE, PolyhedraDistortionPanel, VolumetricAnalysisPanel

        poly = PolyhedraDistortionPanel()
        self.assertFalse(poly.table.isVisibleTo(poly))
        self.assertTrue(poly.lbl_note.isVisibleTo(poly))
        self.assertEqual(poly.table.horizontalScrollBarPolicy(), Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.assertEqual(poly.table.columnCount(), 8)
        self.assertEqual(
            [poly.table.horizontalHeaderItem(c).text() for c in range(8)],
            ["Center", "CN", "⟨l⟩ (Å)", "D", "⟨λ⟩", "σ²", "V (Å³)", "ECoN"],
        )
        vol = VolumetricAnalysisPanel()
        self.assertFalse(vol.has_grid())
        self.assertEqual(vol.lbl_note.text(), NO_GRID_NOTE)
        self.assertFalse(vol.seg_view.isVisibleTo(vol))
        cmaps = [vol.combo_colormap.itemData(i) for i in range(vol.combo_colormap.count())]
        self.assertNotIn("jet", cmaps)
        with self.assertRaises(ValueError):
            vol.set_slice_params(colormap="jet")
        with self.assertRaises(ValueError):
            vol.set_current_view("histogram")
        with self.assertRaises(ValueError):
            vol.slice_view.save_png(Path(tempfile.gettempdir()) / "atmos_s3_empty.png")

    def test_grid_arithmetic_dialog_presets(self) -> None:
        from atmos_studio.qt_gui.volumetric_widgets import GridArithmeticDialog

        dlg = GridArithmeticDialog("/data/AB/CHGCAR")
        try:
            self.assertEqual(dlg.preset_key(), "delta_rho")
            self.assertEqual(dlg.request(), {"paths": ["/data/AB/CHGCAR", "", ""], "weights": [1.0, -1.0, -1.0], "label": "delta_rho"})
            got: list[dict] = []
            dlg.compute_requested.connect(got.append)
            dlg.btn_compute.click()
            self.assertEqual(got, [])
            self.assertEqual(dlg.lbl_error.text(), "Choose a file for grid B, C")
            dlg.set_preset("a_minus_b")
            self.assertFalse(dlg.rows[2].isVisibleTo(dlg))
            self.assertFalse(dlg.rows[1].spin_weight.isEnabled())
            dlg.set_paths(["/data/AB/CHGCAR", "/data/A/CHGCAR"])
            dlg.btn_compute.click()
            self.assertEqual(got, [{"paths": ["/data/AB/CHGCAR", "/data/A/CHGCAR"], "weights": [1.0, -1.0], "label": "a_minus_b"}])
            dlg.set_weights([1.0, -0.5, 0.25])
            self.assertEqual(dlg.preset_key(), "custom")
            self.assertEqual(dlg.request()["weights"], [1.0, -0.5, 0.25])
            self.assertEqual(dlg.request()["label"], "combined")
            with self.assertRaises(ValueError):
                dlg.set_preset("a_times_b")
        finally:
            dlg.deleteLater()


# ---------------------------------------------------------------------------
# Studio GUI
# ---------------------------------------------------------------------------


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestSlice2AVolumetricGui(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_s3_test_settings_")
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
        self._tmp = tempfile.TemporaryDirectory(prefix="atmos_s3_")
        self.tmp = Path(self._tmp.name)
        li_cell, li_sites = _li2mno3()
        self.li2mno3 = _write_poscar(self.tmp / "li2mno3.vasp", li_cell, li_sites, "Li2MnO3 C2/m")
        self.nacl = _write_poscar(self.tmp / "nacl.vasp", (np.eye(3) * A_NACL).tolist(), NACL_SITES, "NaCl")
        self.cu_conv = _write_poscar(self.tmp / "cu_conv.vasp", CU_CELL, CU_SITES, "fcc Cu conventional")
        slab_sites = [("Pt", (0.0, 0.0, z / 30.0)) for z in SLAB_Z]
        self.slab = _write_poscar(self.tmp / "slab.vasp", SLAB_CELL.tolist(), slab_sites, "Pt slab")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # -- helpers --

    def _window(self):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win.chk_auto_preview.setChecked(False)
        win._derived_structure_dir = self.tmp / "derived"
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
        for name in ("grid_arithmetic_dialog", "align_popover"):
            dlg = getattr(win, name, None)
            if dlg is not None:
                dlg.close()
        win.close()

    def _load_grid(self, win, path: Path) -> None:
        self.assertTrue(win._load_volumetric_grid_into_state(str(path)))
        win._extract_isosurfaces_into_cache(refresh_vp=True)
        win._sync_volumetric_panel()

    # -- Polyhedra Distortion --

    def test_polyhedra_inspector_table_selection_and_csv(self) -> None:
        win = self._open(self.li2mno3)
        try:
            sec = win.sec_polyhedra_inspector
            panel = win.polyhedra_panel
            self.assertFalse(sec.is_expanded())
            sec.set_expanded(True)
            self.assertEqual(panel.table.rowCount(), 4)
            self.assertEqual(sec._badge_text, "4")
            self.assertTrue(panel.table.isVisibleTo(panel))
            self.assertFalse(panel.lbl_note.isVisibleTo(panel))
            labels = [panel.table.item(r, 0).text() for r in range(4)]
            self.assertEqual(sorted(labels), ["Mn1", "Mn2", "Mn3", "Mn4"])
            self.assertEqual({panel.table.item(r, 1).text() for r in range(4)}, {"6"})
            self.assertTrue(panel.lbl_summary.text().startswith("4 polyhedra"))
            results = win.polyhedra_results()
            self.assertTrue(all(m.center_symbol == "Mn" and int(m.cn) == 6 for m in results))
            self.assertEqual(panel.table.item(0, 2).text(), f"{results[0].mean_bond_length:.3f}")

            # Row click selects the center and its displayed ligands (every periodic copy)
            panel.table.cellClicked.emit(0, 0)
            m0 = results[0]
            uids = structure_uids(win._structure_cache)
            picked_uids = {uids[i] for i in win._selected_atoms}
            self.assertIn(int(m0.center_uid), picked_uids)
            self.assertTrue(picked_uids <= {int(m0.center_uid), *(int(u) for u in m0.ligand_uids)})
            self.assertGreater(len(picked_uids), 1)
            self.assertIn(labels[0], win.lbl_status.text())
            self.assertIn("CN 6", win.lbl_status.text())
            self.assertEqual(win.select_polyhedron(1), len(win._selected_atoms))
            self.assertIn(labels[1], win.lbl_status.text())
            self.assertEqual(win.select_polyhedron(99), 0)

            out = win.export_polyhedra_csv(self.tmp / "li2mno3_polyhedra.csv")
            lines = out.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], ",".join(POLYHEDRA_CSV_COLUMNS))
            self.assertEqual(len(lines), 5)
        finally:
            self._close(win)

    def test_polyhedra_inspector_empty_state(self) -> None:
        win = self._open(self.nacl)
        try:
            sec = win.sec_polyhedra_inspector
            panel = win.polyhedra_panel
            sec.set_expanded(True)
            self.assertEqual(win.polyhedra_results(), [])
            self.assertEqual(panel.table.rowCount(), 0)
            self.assertFalse(panel.table.isVisibleTo(panel))
            self.assertFalse(panel.btn_export_csv.isVisibleTo(panel))
            self.assertTrue(panel.lbl_note.isVisibleTo(panel))
            self.assertIn("No coordination polyhedra", panel.lbl_note.text())
            self.assertEqual(sec._badge_text, "")
            self.assertIsNone(win.export_polyhedra_csv(self.tmp / "none.csv"))
            self.assertFalse((self.tmp / "none.csv").exists())
        finally:
            self._close(win)

    # -- Volumetric Analysis: 2D slice --

    def test_volumetric_slice_axis_hkl_colormap_and_png(self) -> None:
        from PySide6.QtCore import QSize
        from PySide6.QtGui import QImage

        from atmos_studio.qt_gui.volumetric_widgets import SliceHeatmapView

        locpot = write_volumetric_grid(self.tmp / "LOCPOT", _locpot_grid())
        win = self._open(self.slab)
        try:
            panel = win.volumetric_panel
            sec = win.sec_volumetric_analysis
            self.assertFalse(panel.has_grid())
            self.assertTrue(panel.lbl_note.isVisibleTo(panel))
            self._load_grid(win, locpot)
            self.assertTrue(panel.has_grid())
            self.assertTrue(panel.lbl_grid.text().startswith("LOCPOT · 4×4×120"), panel.lbl_grid.text())
            self.assertEqual(sec._badge_text, "LOCPOT")
            self.assertIsNone(win._volumetric_slice)  # computed only once the section is open

            sec.set_expanded(True)
            self.assertEqual(panel.current_view(), "slice")
            sl = win._volumetric_slice
            self.assertIsNotNone(sl)
            self.assertEqual(tuple(sl.hkl), (0, 0, 1))
            self.assertAlmostEqual(sl.offset, 0.5)
            self.assertTrue(panel.slice_view.has_data())
            self.assertTrue(panel.btn_save_slice_png.isEnabled())

            # Axis slice through the slab: QPainter paints a non-blank heatmap
            panel.set_slice_params(axis="a", offset=0.0)
            win._refresh_volumetric_views()
            sl = win._volumetric_slice
            self.assertEqual(tuple(sl.hkl), (1, 0, 0))
            self.assertIn(sl.unit, panel.lbl_slice_info.text())
            blank = SliceHeatmapView().render_image(QSize(360, 240), 1.0)
            img = panel.slice_view.render_image(QSize(360, 240), 1.0)
            self.assertGreater(_distinct_colors(img), _distinct_colors(blank) + 10)
            panel.slice_view.resize(320, panel.slice_view.height())
            self.assertFalse(panel.slice_view.grab().isNull())

            # Miller (hkl) plane
            panel.set_slice_params(hkl=[1, 0, 1], offset=0.25)
            self.assertTrue(panel.hkl_row.isVisibleTo(panel))
            self.assertEqual(panel.slice_params()["hkl"], [1, 0, 1])
            self.assertIsNone(panel.slice_params()["axis"])
            win._refresh_volumetric_views()
            self.assertEqual(tuple(win._volumetric_slice.hkl), (1, 0, 1))
            self.assertAlmostEqual(win._volumetric_slice.offset, 0.25)
            self.assertAlmostEqual(panel.slider_slice_offset.value(), 250)

            # Colormap + symmetric ±max range
            panel.set_slice_params(axis="c", colormap="coolwarm", symmetric=True)
            win._refresh_volumetric_views()
            lo, hi = panel.slice_view._range
            self.assertAlmostEqual(lo, -hi)
            self.assertAlmostEqual(hi, max(abs(win._volumetric_slice.vmin), abs(win._volumetric_slice.vmax)))
            self.assertEqual(panel.slice_view._colormap, "coolwarm")

            out = win.save_volumetric_slice_png(self.tmp / "slab_slice")
            self.assertEqual(out, self.tmp / "slab_slice.png")
            saved = QImage(str(out))
            self.assertEqual((saved.width(), saved.height()), (1440, 960))
        finally:
            self._close(win)

    # -- Volumetric Analysis: planar average / work function --

    def test_planar_average_work_function_warnings_and_exports(self) -> None:
        from PySide6.QtCore import QSize
        from PySide6.QtGui import QImage

        from atmos_studio.qt_gui.volumetric_widgets import PlanarProfileView

        locpot = write_volumetric_grid(self.tmp / "LOCPOT", _locpot_grid())
        (self.tmp / "sloped").mkdir()
        sloped = write_volumetric_grid(self.tmp / "sloped" / "LOCPOT", _locpot_grid(slope=0.05))
        win = self._open(self.slab)
        try:
            panel = win.volumetric_panel
            self._load_grid(win, locpot)
            win.sec_volumetric_analysis.set_expanded(True)
            panel.set_current_view("planar")
            self.assertTrue(panel.page_planar.isVisibleTo(panel))
            self.assertFalse(panel.page_slice.isVisibleTo(panel))
            self.assertIsNotNone(win._planar_profile)
            self.assertIsNone(win._work_function.work_function_ev)  # no E_F yet
            self.assertIn("set E_F for Φ", panel.lbl_phi.text())

            panel.set_planar_params(axis="c", macro_window_a=2.0, fermi_ev=-0.35)
            self.assertEqual(panel.planar_params(), {"axis": "c", "macro_window_a": 2.0, "fermi_ev": -0.35})
            win._refresh_volumetric_views()
            prof, work = win._planar_profile, win._work_function
            self.assertEqual(len(prof.values), 120)
            self.assertIsNotNone(prof.macro_values)
            self.assertEqual(work.method, "structure_gap")
            self.assertAlmostEqual(work.vacuum_level_ev, 4.85, places=4)
            self.assertAlmostEqual(work.work_function_ev, 5.20, places=4)
            self.assertIn("Φ = 5.200 eV", panel.lbl_phi.text())
            self.assertIn("V_vac = 4.850 eV", panel.lbl_phi.text())
            self.assertIn("vacuum window", panel.lbl_phi.text())
            self.assertFalse(panel.lbl_warn.isVisibleTo(panel))

            blank = PlanarProfileView().render_image(QSize(360, 240), 1.0)
            img = panel.profile_view.render_image(QSize(360, 240), 1.0)
            self.assertGreater(_distinct_colors(img, 3), _distinct_colors(blank, 3) + 10)
            panel.profile_view.resize(320, panel.profile_view.height())
            self.assertFalse(panel.profile_view.grab().isNull())

            csv_out = win.export_planar_average_csv(self.tmp / "planar.csv")
            lines = csv_out.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], "z_angstrom,planar_average,macroscopic_average")
            self.assertEqual(len(lines), 121)
            png_out = win.save_planar_profile_png(self.tmp / "planar.png")
            self.assertEqual((QImage(str(png_out)).width(), QImage(str(png_out)).height()), (1440, 960))

            # A sloped vacuum (uncorrected dipole) raises a warning badge
            self._load_grid(win, sloped)
            self.assertTrue(panel.lbl_warn.isVisibleTo(panel))
            self.assertTrue(panel.lbl_warn.text().startswith("⚠"))
            self.assertIn("dipole", panel.lbl_warn_detail.text())
            self.assertIn("dipole", panel.lbl_warn.toolTip())
        finally:
            self._close(win)

    # -- Volumetric Analysis: grid arithmetic --

    def test_grid_arithmetic_delta_rho_dual_isosurfaces_save_and_undo(self) -> None:
        shape = (8, 8, 24)
        u, v, w = _frac_mesh(shape)
        delta = 0.1 * np.cos(2 * np.pi * u) * np.sin(2 * np.pi * w)
        rho_b = 0.3 + 0.0 * u
        rho_c = 0.05 * (1.0 + np.cos(2 * np.pi * v))
        grids_dir = self.tmp / "grids"
        grids_dir.mkdir()
        a_path = write_volumetric_grid(grids_dir / "AB.cube", _make_grid(delta + rho_b + rho_c))
        b_path = write_volumetric_grid(grids_dir / "A.cube", _make_grid(rho_b))
        c_path = write_volumetric_grid(grids_dir / "B.cube", _make_grid(rho_c))
        odd_path = write_volumetric_grid(grids_dir / "coarse.cube", _make_grid(np.zeros((8, 8, 20))))

        win = self._open(self.slab)
        try:
            panel = win.volumetric_panel
            self._load_grid(win, a_path)
            win._record_history_snapshot()
            self.assertFalse(panel.btn_save_arith.isEnabled())
            self.assertIsNone(win.save_grid_arithmetic_result(self.tmp / "nothing.cube"))

            # Mismatched mesh: the dialog stays open and shows the error
            dlg = win.open_grid_arithmetic_dialog()
            self.assertEqual(dlg.rows[0].path, str(a_path))
            dlg.set_preset("a_minus_b")
            dlg.set_paths([str(a_path), str(odd_path)])
            self.assertTrue(dlg.isVisible())
            dlg.btn_compute.click()
            self.assertTrue(dlg.isVisible())
            self.assertTrue(dlg.lbl_error.isVisibleTo(dlg))
            self.assertIn("shape", dlg.lbl_error.text())
            self.assertIsNone(win._grid_arithmetic_result)
            self.assertEqual(win._iso_file_path, str(a_path))

            dlg = win.open_grid_arithmetic_dialog()
            self.assertEqual(dlg.preset_key(), "delta_rho")
            dlg.set_paths([str(a_path), str(b_path), str(c_path)])
            dlg.btn_compute.click()
            self.assertFalse(dlg.isVisible())  # accepted

            out = Path(win._iso_file_path)
            self.assertEqual(out, self.tmp / "derived" / "slab_delta_rho.cube")
            self.assertTrue(out.is_file())
            # Inputs went through the .cube text format, so compare at its precision
            np.testing.assert_allclose(win._grid_arithmetic_result.get_data(), delta, atol=1e-8)
            self.assertEqual(win.combo_iso_lobes.currentText(), "+/- dual")
            self.assertTrue(win.chk_iso_enabled.isChecked())
            self.assertEqual({int(m["sign"]) for m in win._structure_cache["isosurfaces"]}, {1, -1})
            self.assertIn("slab_delta_rho.cube", panel.lbl_arith_result.text())
            self.assertTrue(panel.btn_save_arith.isEnabled())

            cube_out = win.save_grid_arithmetic_result(self.tmp / "delta_rho.cube")
            back = load_volumetric_grid(cube_out)
            self.assertEqual(back.format, "cube")
            np.testing.assert_allclose(back.get_data(), delta, atol=1e-8)
            (self.tmp / "vasp").mkdir()
            chg_out = win.save_grid_arithmetic_result(self.tmp / "vasp" / "CHGCAR")
            back = load_volumetric_grid(chg_out)
            self.assertEqual(back.format, "chgcar")
            self.assertEqual(back.symbols, ["Pt"] * len(SLAB_Z))
            data = back.get_data()
            np.testing.assert_allclose(data / np.max(np.abs(data)), delta / np.max(np.abs(delta)), atol=1e-6)

            # One undo step returns to grid A
            win.undo()
            self.assertEqual(win._iso_file_path, str(a_path))
        finally:
            self._close(win)

    # -- Lattice planes: companion style and project round trip --

    def test_lattice_planes_style_and_project_round_trip(self) -> None:
        raw = [{"hkl": [1, 1, 1], "offset": 0.5, "color": "#356996", "alpha": 0.6}, {"hkl": [-1, 1, 0]}]
        (self.tmp / "cu_conv.style.json").write_text(json.dumps({"lattice_planes": raw}), encoding="utf-8")
        want = normalize_lattice_planes(raw)
        win = self._open(self.cu_conv)
        win2 = None
        try:
            self.assertEqual(win._lattice_planes, want)
            self.assertEqual(win._lattice_planes[1]["color"], LATTICE_PLANE_PALETTE[1])
            self.assertEqual(len(win._vp_scene.lattice_planes), 2)
            self.assertEqual(win.sec_lattice_planes._badge_text, "2 planes")
            self.assertEqual(len(win.lattice_planes_panel.rows), 2)
            self.assertEqual(win._resolve_style_dict()["lattice_planes"], want)

            self.assertTrue(win.add_lattice_plane([0, 0, 1], 0.25))
            planes = [dict(p) for p in win._lattice_planes]
            proj = win.save_project_file(self.tmp / "planes")
            self.assertTrue(str(proj).endswith(".atmos.json"))
            self.assertIn('"lattice_planes"', Path(proj).read_text(encoding="utf-8"))

            win2 = self._window()
            win2.open_path(str(proj))
            self.assertTrue(
                _process_until(
                    self.app,
                    lambda: win2._project_path == Path(proj).resolve() and win2._vp_scene is not None,
                )
            )
            self.assertEqual(win2._lattice_planes, planes)
            self.assertEqual(len(win2._vp_scene.lattice_planes), 3)
            self.assertEqual(win2.sec_lattice_planes._badge_text, "3 planes")
        finally:
            if win2 is not None:
                self._close(win2)
            self._close(win)

    # -- Studio Agent --

    def test_agent_set_lattice_planes_and_align_view_with_undo(self) -> None:
        win = self._open(self.cu_conv)
        try:
            cell = np.asarray(CU_CELL)
            win._record_history_snapshot()
            q0 = tuple(win._vp_scene.quat)

            n = win.apply_ai_actions(
                [{"action": "set_lattice_planes", "planes": [{"hkl": [1, 1, 1]}, {"hkl": [0, 0, 1], "offset": 0.5}]}],
                trigger_preview=False,
            )
            self.assertEqual(n, 1)
            self.assertEqual([p["hkl"] for p in win._lattice_planes], [[1, 1, 1], [0, 0, 1]])
            self.assertEqual([p["color"] for p in win._lattice_planes], list(LATTICE_PLANE_PALETTE[:2]))
            self.assertEqual(len(win._vp_scene.lattice_planes), 2)
            self.assertEqual(win.sec_lattice_planes._badge_text, "2 planes")

            # Append (the in-app CLI translation of `--plane`) continues the palette
            win.apply_ai_actions([{"action": "cli", "cmd": "atmos render --plane -1,1,0"}], trigger_preview=False)
            self.assertEqual([p["hkl"] for p in win._lattice_planes], [[1, 1, 1], [0, 0, 1], [-1, 1, 0]])
            self.assertEqual(win._lattice_planes[2]["color"], LATTICE_PLANE_PALETTE[2])
            self.assertEqual(len(win.lattice_planes_panel.rows), 3)

            win.apply_ai_actions([{"action": "align_view", "uvw": [1, 1, 0]}], trigger_preview=False)
            q110 = camera_quat_for_axis(cell, [1, 1, 0], kind="uvw")
            self.assertTrue(_quat_close(win._vp_scene.quat, q110))
            self.assertEqual(win.lbl_status.text(), "Aligned along [110]")

            # align_view runs after the batch's camera preset, so it wins
            win.apply_ai_actions(
                [{"action": "set_camera", "preset": "a"}, {"action": "align_view", "hkl": [1, 1, 1]}],
                trigger_preview=False,
            )
            self.assertTrue(_quat_close(win._vp_scene.quat, camera_quat_for_axis(cell, [1, 1, 1], kind="hkl")))

            # Invalid planes are rejected before anything changes
            with self.assertRaises(ValueError):
                win.apply_ai_actions([{"action": "set_lattice_planes", "planes": [{"hkl": [0, 0, 0]}]}], trigger_preview=False)
            self.assertEqual(len(win._lattice_planes), 3)

            win.undo()
            self.assertTrue(_quat_close(win._vp_scene.quat, q110))
            win.undo()
            self.assertTrue(_quat_close(win._vp_scene.quat, q0))
            self.assertEqual(len(win._lattice_planes), 3)

            win.apply_ai_actions([{"action": "set_lattice_planes", "clear": True}], trigger_preview=False)
            self.assertEqual(win._lattice_planes, [])
            self.assertNotIn("lattice_planes", win._resolve_style_dict())
            self.assertEqual(win._vp_scene.lattice_planes, [])
            self.assertEqual(win.sec_lattice_planes._badge_text, "")

            win.undo()
            self.assertEqual(len(win._lattice_planes), 3)
            win.undo()
            self.assertEqual(len(win._lattice_planes), 2)
            win.undo()
            self.assertEqual(win._lattice_planes, [])
        finally:
            self._close(win)

    def test_s3_review_lifecycle_undo_close_polyhedra_and_molecule_guards(self) -> None:
        from atmos_studio.core.topology import BondRules

        locpot = write_volumetric_grid(self.tmp / "LOCPOT_s3_review", _locpot_grid())
        win = self._open(self.cu_conv)
        try:
            # 1. Loading a volumetric grid via _load_volumetric_grid_into_state syncs Volumetric Analysis automatically
            #    (no manual _sync_volumetric_panel() call needed)
            self.assertFalse(win.volumetric_panel.has_grid())
            self.assertTrue(win._load_volumetric_grid_into_state(str(locpot), enable_by_default=True))
            win._extract_isosurfaces_into_cache(refresh_vp=True)
            win._record_history_snapshot()
            self.assertTrue(win.volumetric_panel.has_grid())
            self.assertEqual(win.sec_volumetric_analysis._badge_text, "LOCPOT")

            # 2. Undo back to before attaching the grid clears _volumetric_grid and resets Volumetric Analysis
            win.undo()
            self.assertIsNone(win._volumetric_grid)
            self.assertEqual(win._iso_file_path, "")
            self.assertFalse(win.volumetric_panel.has_grid())
            self.assertEqual(win.sec_volumetric_analysis._badge_text, "")

            # 3. Redo restores _volumetric_grid & panel, then close_document clears everything on Welcome
            win.redo()
            self.assertIsNotNone(win._volumetric_grid)
            self.assertTrue(win.volumetric_panel.has_grid())
            win.confirm_unsaved_edits = False
            self.assertTrue(win.close_document())
            self.assertIsNone(win._volumetric_grid)
            self.assertEqual(win._iso_file_path, "")
            self.assertIsNone(win._grid_arithmetic_result)
            self.assertFalse(win.volumetric_panel.has_grid())
            self.assertEqual(win.sec_volumetric_analysis._badge_text, "")
            self.assertEqual(win.volumetric_panel.lbl_arith_result.text(), "")
        finally:
            self._close(win)

        # 4. polyhedra_results invalidates when bond_rules changes while collapsed
        win_lmo = self._open(self.li2mno3)
        try:
            r0 = win_lmo.polyhedra_results()
            self.assertGreater(len(r0), 0)
            win_lmo.sec_polyhedra_inspector.set_expanded(False, animate=False)
            win_lmo.chk_polyhedra.setChecked(False)
            # Tight cutoff so no Mn-O bonds exist under unified rules
            win_lmo.doc.set_bond_rules(BondRules(preset="unified", tolerance=0.1))
            r1 = win_lmo.polyhedra_results()
            self.assertEqual(len(r1), 0)
        finally:
            self._close(win_lmo)

        # 5. Studio Agent set_lattice_planes on a cell-less molecule does not add phantom planes
        mol = self.tmp / "co_mol.xyz"
        mol.write_text("2\nCO molecule\nC 0.0 0.0 0.0\nO 0.0 0.0 1.15\n", encoding="utf-8")
        win_mol = self._open(mol)
        try:
            win_mol.apply_ai_actions(
                [{"action": "set_lattice_planes", "planes": [{"hkl": [1, 1, 1]}]}],
                trigger_preview=False,
            )
            self.assertEqual(win_mol._lattice_planes, [])
            self.assertEqual(win_mol.sec_lattice_planes._badge_text, "")
        finally:
            self._close(win_mol)

    def test_s3_review_cli_unwrap_and_project_supercell_plane_basis(self) -> None:
        from atmos_studio.cli import _plane_box_for_payload
        from atmos_studio.convert import read_structure_frames
        from atmos_studio.core.project import (
            build_project_dict,
            evaluate_project,
            read_unit_frames,
            save_project,
            write_evaluated_inputs,
        )

        # Real convert.py scales cell by integer replicate even under unwrap=True; _plane_box_for_payload recovers unit cell
        unwrapped_super = read_structure_frames(self.cu_conv, replicate=(2, 2, 1), unwrap=True)[0]
        basis = _plane_box_for_payload(unwrapped_super, (2, 2, 1), None)
        self.assertIsNotNone(basis)
        np.testing.assert_allclose(basis[0], np.asarray(CU_CELL), atol=1e-9)
        self.assertEqual(basis[1], (0.0, 2.0, 0.0, 2.0, 0.0, 1.0))

        # Project with 2x2x1 replicate + lattice_planes evaluates JSON-serializable plane polygons against unit cell & box
        proj_path = self.tmp / "cu_super_planes.atmos.json"
        unit = read_unit_frames(self.cu_conv)[0]
        proj = build_project_dict(
            project_path=proj_path,
            source_path=self.cu_conv,
            unit_structure=unit,
            replicate=(2, 2, 1),
            presentation={"style": {"schema_version": "1.0", "lattice_planes": [{"hkl": [0, 0, 1], "offset": 0.5}]}},
        )
        save_project(proj_path, proj)
        ev = evaluate_project(proj_path)
        planes = ev.structure.get("lattice_planes") or []
        self.assertEqual(len(planes), 1)
        self.assertAlmostEqual(planes[0]["d_spacing"], A_CU, places=5)
        xs = [v[0] for v in planes[0]["vertices"]]
        zs = [v[2] for v in planes[0]["vertices"]]
        self.assertAlmostEqual(max(xs), 2.0 * A_CU, places=5)
        self.assertAlmostEqual(zs[0], 0.5 * A_CU, places=5)
        # Must serialize cleanly via write_evaluated_inputs (no raw numpy.ndarray)
        written = write_evaluated_inputs(ev, self.tmp / "eval_out")
        reloaded_struct = json.loads(written["structure"].read_text(encoding="utf-8"))
        self.assertEqual(len(reloaded_struct["lattice_planes"][0]["vertices"]), 4)

    def test_s3_review_custom_two_grid_dialog_and_empty_slice_guard(self) -> None:
        from atmos_studio.qt_gui.volumetric_widgets import GridArithmeticDialog, SliceHeatmapView

        dlg = GridArithmeticDialog("")
        try:
            dlg.set_weights([2.0, -1.0])
            dlg.set_paths(["a.cube", "b.cube"])
            req = dlg.request()
            self.assertEqual(req["paths"], ["a.cube", "b.cube"])
            self.assertEqual(req["weights"], [2.0, -1.0])
        finally:
            dlg.close()

        view = SliceHeatmapView()
        with self.assertRaises(ValueError):
            view.set_slice(None, np.zeros((0, 0, 4), dtype=np.uint8), vmin=0.0, vmax=1.0, colormap="viridis")


if __name__ == "__main__":
    unittest.main()
