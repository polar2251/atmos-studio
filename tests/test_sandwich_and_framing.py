"""Regression tests for polymer/oxide sandwiches: adsorbate detection, vacuum crop, compose and render commands."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shlex
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np

from atmos_studio.core.framing import (
    AUTO_CROP_MARGINS,
    auto_vacuum_crop,
    choose_side_axis,
    explicit_crop_margins,
    parse_crop_z,
)

TYPE_MAP = "1:Mg,2:O,3:C,4:H"
TYPE_OF = {"Mg": 1, "O": 2, "C": 3, "H": 4}


def _hydroxylated_slab(nx: int = 4, ny: int = 4, layers: int = 3, *, down: bool = False):
    """Rock-salt MgO(001) sheets with an -OH hydrogen on every outer oxygen."""
    from ase import Atoms

    a = 2.1
    syms, pos = [], []
    for k in range(layers):
        for i in range(2 * nx):
            for j in range(ny):
                syms.append("Mg" if (i + j + k) % 2 == 0 else "O")
                pos.append((i * a, j * a, k * a))
    z_out = 0.0 if down else (layers - 1) * a
    for s, p in list(zip(syms, pos)):
        if s == "O" and abs(p[2] - z_out) < 1e-6:
            syms.append("H")
            pos.append((p[0], p[1], p[2] + (-0.97 if down else 0.97)))
    return Atoms(syms, positions=pos), (2 * nx * a, ny * a)


def _molecule(x: float, y: float, z: float):
    from ase.build import molecule

    mol = molecule("trans-butane")
    mol.translate(np.array([x, y, z]) - mol.positions.mean(axis=0))
    return mol


def _neutral(atoms):
    return {
        "symbols": atoms.get_chemical_symbols(),
        "positions": atoms.positions.copy(),
        "cell": np.asarray(atoms.cell),
        "has_cell": True,
        "pbc": [True, True, True],
    }


def _slab_with_molecule(height: float = 40.0):
    slab, (lx, ly) = _hydroxylated_slab()
    atoms = slab + _molecule(lx / 2, ly / 2, 9.0)
    atoms.set_cell([lx, ly, height])
    atoms.pbc = True
    return atoms, len(slab)


def _sandwich(gap: float = 14.0, vacuum: float = 60.0, n_mol: int = 2, z0: float = 5.0):
    bottom, (lx, ly) = _hydroxylated_slab()
    top, _ = _hydroxylated_slab(down=True)
    z_top = 4.2 + gap
    top.translate((0.0, 0.0, z_top))
    atoms = bottom + top
    n_slab = len(atoms)
    for m in range(n_mol):
        atoms += _molecule(lx * (m + 0.5) / n_mol, ly / 2, 4.2 + gap / 2)
    atoms.translate((0.0, 0.0, z0))
    atoms.set_cell([lx, ly, z_top + 4.2 + vacuum])
    atoms.pbc = True
    return atoms, n_slab


def _write_lammps_hmr(path: Path, atoms) -> None:
    """LAMMPS data file with hydrogen mass repartitioning, so masses do not identify the elements."""
    mass = {1: 24.305, 2: 13.999, 3: 7.96, 4: 3.024}
    lx, ly, lz = np.diag(np.asarray(atoms.cell))
    lines = ["sandwich", "", f"{len(atoms)} atoms", "4 atom types", ""]
    lines += [f"0.0 {lx} xlo xhi", f"0.0 {ly} ylo yhi", f"0.0 {lz} zlo zhi", "", "Masses", ""]
    lines += [f"{t} {m}" for t, m in mass.items()]
    lines += ["", "Atoms # atomic", ""]
    for i, (s, p) in enumerate(zip(atoms.get_chemical_symbols(), atoms.positions), start=1):
        lines.append(f"{i} {TYPE_OF[s]} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class _TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="atmos sandwich ")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class AdsorbateDetectionTest(unittest.TestCase):
    def _geometry(self, atoms):
        from atmos_studio.core.diagnostics import diagnose_structure

        diag = diagnose_structure(_neutral(atoms))
        return diag, diag["geometry"]

    def test_molecule_on_hydroxylated_oxide_excludes_surface_oh(self) -> None:
        atoms, n_slab = _slab_with_molecule()
        diag, geom = self._geometry(atoms)
        self.assertEqual(geom["adsorbate_indices"], list(range(n_slab, len(atoms))))
        self.assertEqual((geom["adsorbate_count"], geom["adsorbate_formula"]), (14, "C4H10"))
        self.assertFalse(geom["adsorbate_indices_truncated"])
        self.assertNotIn("adsorbate_index_ranges", geom)
        self.assertAlmostEqual(geom["substrate_top_z"], 4.2 + 0.97, places=3)
        self.assertEqual(diag["system_class"], "slab")
        self.assertNotIn("motif", geom)

    def test_sandwich_motif_and_z_ranges(self) -> None:
        atoms, n_slab = _sandwich()
        diag, geom = self._geometry(atoms)
        self.assertEqual(diag["system_class"], "slab")
        self.assertEqual(geom["motif"], "confined_sandwich")
        self.assertEqual(geom["adsorbate_count"], len(atoms) - n_slab)
        np.testing.assert_allclose(geom["bottom_slab_z_range"], [5.0, 10.17], atol=2e-3)
        np.testing.assert_allclose(geom["top_slab_z_range"], [22.23, 27.4], atol=2e-3)
        self.assertAlmostEqual(geom["inter_slab_gap_A"], 22.23 - 10.17, places=2)
        self.assertAlmostEqual(geom["substrate_top_z"], 10.17, places=2)
        lo, hi = geom["confined_z_range"]
        self.assertTrue(10.17 < lo < hi < 22.23)

    def test_sandwich_wrapped_through_cell_boundary(self) -> None:
        atoms, n_slab = _sandwich()
        atoms.positions[:, 2] -= 7.0
        atoms.wrap()
        _diag, geom = self._geometry(atoms)
        self.assertEqual(geom["motif"], "confined_sandwich")
        self.assertEqual(geom["adsorbate_count"], len(atoms) - n_slab)
        self.assertAlmostEqual(geom["inter_slab_gap_A"], 22.23 - 10.17, places=2)
        # Reported where the surface atoms are drawn, so alignment can use it.
        self.assertAlmostEqual(geom["substrate_top_z"], 3.17, places=2)

    def test_substrate_top_of_a_slab_wrapped_through_the_cell_face(self) -> None:
        from ase.build import add_adsorbate, fcc111, molecule

        oxide, _ = _slab_with_molecule()
        metal = fcc111("Pt", (3, 3, 4), vacuum=10.0)
        metal_top = float(metal.positions[:, 2].max())
        add_adsorbate(metal, molecule("CO"), 1.9, "ontop", mol_index=1)
        metal.pbc = True
        for name, atoms, top, shift in (("oxide", oxide, 5.17, 3.0), ("metal", metal, metal_top, 12.0)):
            with self.subTest(name=name):
                atoms.positions[:, 2] -= shift
                atoms.wrap()
                _diag, geom = self._geometry(atoms)
                self.assertTrue(geom["slab_wraps_pbc_z"])
                self.assertGreater(geom["z_range"][1], 20.0)  # the bottom layer sits below the upper cell face
                self.assertAlmostEqual(geom["substrate_top_z"], top - shift, places=2)

    def test_long_adsorbate_list_is_capped_with_lossless_ranges(self) -> None:
        from atmos_studio.core.adsorbates import expand_adsorbate_indices

        slab, (lx, ly) = _hydroxylated_slab(12, 12)
        atoms = slab.copy()
        for k in range(12):
            atoms += _molecule(lx * (k % 4 + 0.5) / 4, ly * (k // 4 + 0.5) / 3, 9.0)
        atoms.set_cell([lx, ly, 40.0])
        _diag, geom = self._geometry(atoms)
        self.assertEqual(geom["adsorbate_count"], 168)
        self.assertTrue(geom["adsorbate_indices_truncated"])
        self.assertEqual(len(geom["adsorbate_indices"]), 128)
        self.assertEqual(geom["adsorbate_index_ranges"], [[len(slab), len(atoms) - 1]])
        self.assertEqual(expand_adsorbate_indices(geom), list(range(len(slab), len(atoms))))

    def test_clean_oxide_has_no_adsorbate_and_real_top(self) -> None:
        slab, (lx, ly) = _hydroxylated_slab()
        slab.set_cell([lx, ly, 30.0])
        _diag, geom = self._geometry(slab)
        self.assertEqual((geom["adsorbate_indices"], geom["adsorbate_count"]), ([], 0))
        self.assertAlmostEqual(geom["substrate_top_z"], 5.17, places=3)

    def test_carbon_free_molecules_bound_to_oxide_metal(self) -> None:
        from ase.build import molecule

        for name in ("H2O", "NH3", "NO", "CO"):
            with self.subTest(molecule=name):
                atoms, n_slab = self._bare_oxide_with(molecule(name))
                _diag, geom = self._geometry(atoms)
                self.assertEqual(geom["adsorbate_indices"], list(range(n_slab, len(atoms))))
                self.assertAlmostEqual(geom["substrate_top_z"], 4.2, places=3)

    @staticmethod
    def _bare_oxide_with(mol):
        slab, (lx, ly) = _hydroxylated_slab()
        slab = slab[[a.index for a in slab if a.symbol != "H"]]
        anchor = next(a for a in slab if a.symbol == "Mg" and a.z > 4.0)
        # Put the metal-binding atom (C in CO, N or O elsewhere) lowest.
        binder = next(i for el in ("C", "N", "O") for i, s in enumerate(mol.symbols) if s == el)
        if mol.positions[binder, 2] > mol.positions[:, 2].mean():
            mol.positions[:, 2] *= -1
        mol.translate(anchor.position + [0, 0, 2.2] - mol.positions[binder])
        atoms = slab + mol
        atoms.set_cell([lx, ly, 30.0])
        return atoms, len(slab)

    def test_open_boundary_along_c(self) -> None:
        atoms, n_slab = _sandwich()
        neutral = {**_neutral(atoms), "pbc": [True, True, False]}
        from atmos_studio.core.diagnostics import diagnose_structure

        geom = diagnose_structure(neutral)["geometry"]
        self.assertEqual(geom["motif"], "confined_sandwich")
        self.assertAlmostEqual(geom["substrate_top_z"], 10.17, places=2)
        margins, info = auto_vacuum_crop(neutral)
        self.assertEqual(margins, AUTO_CROP_MARGINS)
        self.assertAlmostEqual(info["gap_A"], 60.0, places=2)

    def test_thin_metal_slab_under_full_monolayer(self) -> None:
        from ase.build import add_adsorbate, fcc111, molecule

        for layers in (1, 2):
            with self.subTest(layers=layers):
                slab = fcc111("Pt", (2, 2, layers), vacuum=10.0)
                n_slab, top = len(slab), float(slab.positions[:, 2].max())
                for a in [a for a in slab if a.z > top - 0.1]:
                    add_adsorbate(slab, molecule("CO"), 1.85, tuple(a.position[:2]), mol_index=1)
                slab.pbc = True
                _diag, geom = self._geometry(slab)
                self.assertEqual(geom["adsorbate_indices"], list(range(n_slab, len(slab))))
                self.assertAlmostEqual(geom["substrate_top_z"], top, places=3)

    def test_carbonate_lattice_is_not_an_adsorbate(self) -> None:
        from ase.spacegroup import crystal

        calcite = crystal(
            ["Ca", "C", "O"], [(0, 0, 0), (0, 0, 0.25), (0.257, 0, 0.25)], spacegroup=167, cellpar=[4.99, 4.99, 17.06, 90, 90, 120]
        )
        _diag, geom = self._geometry(calcite)
        self.assertEqual(geom["adsorbate_count"], 0)

    def test_semantic_query_agrees_with_geometry(self) -> None:
        from atmos_studio.core.semantic_query import query_atoms

        atoms, n_slab = _slab_with_molecule()
        self.assertEqual(sorted(query_atoms(_neutral(atoms), "adsorbate")), list(range(n_slab, len(atoms))))

    def test_metal_slab_adsorbate_is_unchanged(self) -> None:
        from ase.build import add_adsorbate, fcc111, molecule

        slab = fcc111("Pt", (3, 3, 4), vacuum=10.0)
        n_slab = len(slab)
        top = float(slab.positions[:, 2].max())
        add_adsorbate(slab, molecule("CO"), 1.9, "ontop", mol_index=1)
        slab.pbc = True
        diag, geom = self._geometry(slab)
        self.assertEqual(diag["system_class"], "slab_adsorbate")
        self.assertEqual(geom["adsorbate_indices"], [n_slab, n_slab + 1])
        self.assertAlmostEqual(geom["substrate_top_z"], top, places=3)


class CropAndSideAxisTest(unittest.TestCase):
    def test_parse_crop_z(self) -> None:
        self.assertEqual(parse_crop_z(None).mode, "none")
        self.assertEqual(parse_crop_z("auto").mode, "auto")
        self.assertEqual(parse_crop_z("3").values, (3.0, 3.0))
        self.assertEqual(parse_crop_z("-1,2").values, (-1.0, 2.0))
        window = parse_crop_z("10:30")
        self.assertEqual((window.mode, window.values), ("window", (10.0, 30.0)))
        pos = [[0, 0, 12.0], [0, 0, 25.0]]
        self.assertEqual(explicit_crop_margins(window, pos), (2.0, 5.0))
        for bad in ("abc", "1,2,3", "5:5", "nan,1", "1:2:3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_crop_z(bad)
        with self.assertRaises(ValueError):
            explicit_crop_margins(parse_crop_z("-20,-20"), pos)

    def test_auto_crop_only_above_forty_percent_vacuum(self) -> None:
        tall, _ = _slab_with_molecule(height=40.0)
        margins, info = auto_vacuum_crop(_neutral(tall))
        self.assertEqual(margins, AUTO_CROP_MARGINS)
        self.assertAlmostEqual(info["cell_height_A"], 40.0, places=3)
        short, _ = _slab_with_molecule(height=16.0)
        margins, info = auto_vacuum_crop(_neutral(short))
        self.assertIsNone(margins)
        self.assertGreater(info["gap_A"], 5.5)

    def test_auto_crop_skipped_when_slab_wraps(self) -> None:
        atoms, _ = _slab_with_molecule()
        atoms.positions[:, 2] -= 3.0
        atoms.wrap()
        margins, info = auto_vacuum_crop(_neutral(atoms))
        self.assertIsNone(margins)
        self.assertIn("wraps", info["skipped"])

    def test_side_axis_picks_wider_cross_section(self) -> None:
        atoms, _ = _slab_with_molecule()  # a = 16.8, b = 8.4
        cell = np.asarray(atoms.cell)
        self.assertEqual(choose_side_axis(atoms.positions, cell), "b")
        swapped = atoms.positions[:, [1, 0, 2]]
        self.assertEqual(choose_side_axis(swapped, cell[[1, 0, 2]][:, [1, 0, 2]]), "a")


class RenderCommandTest(_TempDirCase):
    def test_quoting(self) -> None:
        from atmos_studio.core.render_cmd import build_render_argv, format_command

        argv = build_render_argv("my dir/s.data", "o.png", type_map="1:Al,2:O", crop_z="-1,2", index="0")
        self.assertIn("--crop-z=-1,2", argv)
        self.assertEqual(shlex.split(format_command(argv, windows=False)), argv)
        win = format_command(argv, windows=True)
        self.assertIn('"my dir/s.data"', win)
        self.assertIn('"1:Al,2:O"', win)

    def test_look_command_round_trips_to_the_same_structure(self) -> None:
        from atmos_studio.cli import build_parser
        from atmos_studio.core.look import run_look
        from atmos_studio.render.request import RenderRequest
        from atmos_studio.render.resolve import resolve_scene

        atoms, _ = _sandwich()
        src = self.dir / "hmr sandwich.data"
        _write_lammps_hmr(src, atoms)
        res = run_look(
            src, out_png=self.dir / "look.png", size=256, type_map=TYPE_MAP, lammps_style="atomic", replicate=(2, 1, 1)
        )
        argv = res["recommended_render_argv"]
        self.assertEqual(argv[:2], ["atmos", "render"])
        for flag in ("--type-map", "--lammps-style", "--replicate", "--crop-z"):
            self.assertIn(flag, argv)
        args = build_parser().parse_args(argv[1:])
        resolved = resolve_scene(RenderRequest.from_cli_namespace(args))
        self.assertEqual(sorted(resolved.payload["symbols"]), sorted(atoms.get_chemical_symbols() * 2))
        self.assertEqual(resolved.crop_z_str, "2.0,4.0")


class LookTest(_TempDirCase):
    def _look(self, atoms, **kwargs):
        from ase.io import write

        from atmos_studio.core.look import run_look

        src = self.dir / "s.extxyz"
        write(src, atoms)
        return run_look(src, out_png=self.dir / "s.png", size=256, **kwargs)

    def test_framing_reported_and_overridable(self) -> None:
        atoms, _ = _slab_with_molecule()
        auto = self._look(atoms)
        self.assertEqual(auto["framing"]["crop_z"], [2.0, 4.0])
        self.assertEqual(auto["framing"]["side_axis"], "b")
        self.assertAlmostEqual(auto["framing"]["cell_height_A"], 40.0, places=3)
        off = self._look(atoms, crop_z="none", side_axis="a")
        self.assertIsNone(off["framing"]["crop_z"])
        self.assertEqual(off["framing"]["side_axis"], "a")
        self.assertNotIn("--crop-z", off["recommended_render_argv"])
        with self.assertRaises(ValueError):
            self._look(atoms, side_axis="c")

    def test_cli_reports_bad_crop_without_traceback(self) -> None:
        from atmos_studio.cli import main

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["look", str(self.dir / "s.extxyz"), "--crop-z", "abc"])
        self.assertEqual(code, 2)
        self.assertIn("Invalid --crop-z", err.getvalue())

    def test_wrapped_slab_warns(self) -> None:
        atoms, _ = _slab_with_molecule()
        atoms.positions[:, 2] -= 3.0
        atoms.wrap()
        res = self._look(atoms)
        self.assertIsNone(res["framing"]["crop_z"])
        self.assertTrue(any("Vacuum crop skipped" in w for w in res.get("warnings", [])), res.get("warnings"))


class ComposeTest(_TempDirCase):
    def setUp(self) -> None:
        super().setUp()
        self.files = []
        for name, gap in (("thin", 12.0), ("thick", 20.0)):
            atoms, _ = _sandwich(gap=gap, z0=5.0 if name == "thin" else 8.0)
            path = self.dir / f"{name}.data"
            _write_lammps_hmr(path, atoms)
            self.files.append(path)

    def _cli(self, *argv: str) -> tuple[int, str, str]:
        from atmos_studio.cli import main

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["compose", *argv])
        return code, out.getvalue(), err.getvalue()

    def _targets(self, align_z: str) -> list[np.ndarray]:
        from atmos_studio.core import composer

        seen: list[np.ndarray] = []
        real = composer._render_locked_panel

        def spy(*args, **kwargs):
            seen.append(kwargs.get("target"))
            return real(*args, **kwargs)

        with mock.patch.object(composer, "_render_locked_panel", spy):
            composer.compose_multipanel_figure(
                self.files,
                out_path=self.dir / "c.png",
                n_panels=2,
                panel_size=(200, 200),
                view_preset="b",
                type_map=TYPE_MAP,
                lammps_style="atomic",
                align_z=align_z,
            )
        return seen

    def test_cli_accepts_several_files_with_one_panel_each(self) -> None:
        out = self.dir / "fig.png"
        code, text, err = self._cli(
            *map(str, self.files), "--type-map", TYPE_MAP, "--lammps-style", "atomic", "--align-bottom", "-o", str(out)
        )
        self.assertEqual(code, 0, err)
        self.assertIn("2-panel", text)
        self.assertTrue(out.is_file())

    def test_alignment_moves_only_the_camera(self) -> None:
        self.assertEqual(self._targets("none"), [None, None])
        low = [5.0, 8.0]
        targets = self._targets("min")
        self.assertAlmostEqual(low[0] - targets[0][2], low[1] - targets[1][2], places=5)
        # Both slabs are identical, so their real tops line up too.
        targets = self._targets("substrate")
        self.assertAlmostEqual(10.17 - targets[0][2], 13.17 - targets[1][2], places=2)

    def test_cycles_panels_get_the_same_target_as_pillow(self) -> None:
        from atmos_studio.core import composer

        seen: list[np.ndarray] = []

        def fake_cycles(*_args, **kwargs):
            seen.append(kwargs["target"])
            raise RuntimeError("stop before Blender")

        with (
            mock.patch.object(composer, "_open_compose_cycles_worker", return_value=(mock.MagicMock(), "blender")),
            mock.patch.object(composer, "_render_locked_panel_cycles", fake_cycles),
            self.assertRaisesRegex(RuntimeError, "stop before Blender"),
        ):
            composer.compose_multipanel_figure(
                self.files, self.dir / "cy.png", n_panels=2, panel_size=(200, 200), view_preset="b",
                type_map=TYPE_MAP, lammps_style="atomic", align_z="min", engine="cycles",
            )
        np.testing.assert_allclose(seen[0], self._targets("min")[0])

    def test_align_rejects_top_view(self) -> None:
        code, text, err = self._cli(
            *map(str, self.files), "--type-map", TYPE_MAP, "--view", "c", "--align-bottom", "-o", str(self.dir / "t.png")
        )
        self.assertNotEqual(code, 0)
        self.assertIn("points at the viewer", text + err)

    def test_file_list_uses_last_frame(self) -> None:
        from ase.build import molecule
        from ase.io import write

        from atmos_studio.core.composer import collect_panel_candidates

        src = self.dir / "t.xyz"
        write(src, [molecule("H2O"), molecule("CH4")])
        got = collect_panel_candidates([src, src])["accepted"]
        self.assertEqual([c["frame"] for c in got], [1, 1])
        self.assertIn("C", got[0]["neutral"]["symbols"])

    def test_align_substrate_needs_a_substrate(self) -> None:
        from ase.build import molecule
        from ase.io import write

        from atmos_studio.core.composer import compose_multipanel_figure

        src = self.dir / "mol.xyz"
        write(src, molecule("C6H6"))
        with self.assertRaisesRegex(ValueError, "needs a substrate"):
            compose_multipanel_figure(src, out_path=self.dir / "m.png", n_panels=1, align_z="substrate")

    def test_align_substrate_works_on_a_wrapped_slab(self) -> None:
        from atmos_studio.core.composer import _alignment_height, collect_panel_candidates

        atoms, _ = _slab_with_molecule()
        atoms.positions[:, 2] -= 3.0
        atoms.wrap()
        src = self.dir / "wrapped.data"
        _write_lammps_hmr(src, atoms)
        opts = ["--type-map", TYPE_MAP, "--lammps-style", "atomic", "--view", "b", "--align-z", "substrate"]
        code, _text, err = self._cli(str(src), str(self.files[0]), *opts, "-o", str(self.dir / "w.png"))
        self.assertEqual(code, 0, err)
        item = collect_panel_candidates([src], type_map=TYPE_MAP, lammps_style="atomic")["accepted"][0]
        self.assertAlmostEqual(_alignment_height("substrate", item), 2.17, places=2)

    def test_unwrap_and_no_wrap_load_like_look(self) -> None:
        from atmos_studio.convert import convert_file
        from atmos_studio.core.composer import collect_panel_candidates

        atoms, n_slab = _sandwich(n_mol=1)
        atoms.positions[:, 0] += atoms.cell[0, 0] / 2  # the molecule now straddles x = 0
        src = self.dir / "split.data"
        _write_lammps_hmr(src, atoms)
        loader = {"type_map": TYPE_MAP, "lammps_style": "atomic"}
        spans = {}
        for name, flags in (("wrap", {}), ("unwrap", {"unwrap": True}), ("no_wrap", {"no_wrap": True})):
            with self.subTest(mode=name):
                as_look = convert_file(src, self.dir / "s.json", wrap=not flags, unwrap=name == "unwrap", **loader)
                for source in (src, [src], self._folder_with(src)):
                    got = collect_panel_candidates(source, **loader, **flags)["accepted"][0]["neutral"]
                    np.testing.assert_allclose(got["positions"], as_look["positions"], atol=1e-9)
                spans[name] = float(np.ptp(np.asarray(as_look["positions"])[n_slab:, 0]))
        self.assertGreater(spans["wrap"], 10.0)
        self.assertLess(spans["unwrap"], 6.0)

    def _folder_with(self, src: Path) -> Path:
        folder = self.dir / "folder"
        folder.mkdir(exist_ok=True)
        (folder / src.name).write_bytes(src.read_bytes())
        return folder

    def test_cli_and_mcp_forward_wrap_and_legend_options(self) -> None:
        from atmos_studio import mcp_server

        names = ("unwrap", "no_wrap", "show_legend")
        src, out = str(self.files[0]), str(self.dir / "o.png")
        for flags, args, expected in (
            ([], {}, (False, False, None)),
            (["--unwrap-molecules", "--legend"], {"unwrap": True, "legend": True}, (True, False, True)),
            (["--unwrap"], {"unwrap": True}, (True, False, None)),
            (["--no-wrap", "--no-legend"], {"no_wrap": True, "legend": False}, (False, True, False)),
        ):
            with self.subTest(flags=flags):
                with mock.patch("atmos_studio.core.composer.compose_multipanel_figure") as composed:
                    composed.return_value = {"out_path": out, "panel_count": 1}
                    code, _text, err = self._cli(src, *flags, "-o", out)
                self.assertEqual(code, 0, err)
                self.assertEqual(tuple(composed.call_args.kwargs[k] for k in names), expected)
                with mock.patch.object(mcp_server, "compose_multipanel_figure", return_value={}) as composed:
                    mcp_server._tool_atmos_compose({"source": src, "out": out, **args})
                self.assertEqual(tuple(composed.call_args.kwargs[k] for k in names), expected)

                # --top-side / top_side=True also forwards unwrap, no_wrap, show_legend and bounds single-file scan
                fake_scan = {"accepted": [{"neutral": {"symbols": ["C"], "positions": [[0.0, 0.0, 0.0]]}}], "skipped": []}
                with (
                    mock.patch("atmos_studio.core.composer.collect_panel_candidates", return_value=fake_scan) as scan_m,
                    mock.patch("atmos_studio.core.composer.compose_top_side_figure", return_value={"out_path": out}) as top_m,
                ):
                    code_ts, _text_ts, err_ts = self._cli(src, "--top-side", *flags, "-o", out)
                self.assertEqual(code_ts, 0, err_ts)
                self.assertEqual(
                    (scan_m.call_args.kwargs["unwrap"], scan_m.call_args.kwargs["no_wrap"], top_m.call_args.kwargs["show_legend"]),
                    expected,
                )
                self.assertEqual(scan_m.call_args.kwargs["max_scan"], 1)
                with (
                    mock.patch("atmos_studio.core.composer.collect_panel_candidates", return_value=fake_scan) as scan_m,
                    mock.patch.object(mcp_server, "compose_top_side_figure", return_value={}) as top_m,
                ):
                    mcp_server._tool_atmos_compose({"source": src, "out": out, "top_side": True, **args})
                self.assertEqual(
                    (scan_m.call_args.kwargs["unwrap"], scan_m.call_args.kwargs["no_wrap"], top_m.call_args.kwargs["show_legend"]),
                    expected,
                )
                self.assertEqual(scan_m.call_args.kwargs["max_scan"], 1)

    def test_type_legend_and_hidden_slab_note(self) -> None:
        from PIL import Image, ImageDraw

        from atmos_studio.core.atom_display import CATEGORY_COLORS, AtomDisplay
        from atmos_studio.core.composer import (
            collect_panel_candidates,
            compose_multipanel_figure,
            compose_top_side_figure,
        )

        loader = {"type_map": TYPE_MAP, "lammps_style": "atomic"}
        display = AtomDisplay(color_by="lammps_type", hide_h=True, slice_z="auto")
        out = self.dir / "legend.png"
        written: list[str] = []
        real_text = ImageDraw.ImageDraw.text

        def spy(self, xy, text, *args, **kwargs):
            written.append(str(text))
            return real_text(self, xy, text, *args, **kwargs)

        def multi(**kwargs):
            return compose_multipanel_figure(
                self.files, out, panel_size=(200, 200), view_preset="c", **loader, **{"display": display, **kwargs}
            )

        one = collect_panel_candidates([self.files[0]], **loader)["accepted"][0]["neutral"]
        runs = (multi, lambda **kw: compose_top_side_figure(one, out, panel_size=(200, 200), **{"display": display, **kw}))
        for k, run in enumerate(runs):
            with self.subTest(run=k), mock.patch.object(ImageDraw.ImageDraw, "text", spy):
                written.clear()
                res = run()
                self.assertEqual(res["legend"], {"3": {"elements": ["C"], "color": CATEGORY_COLORS[2]}})
                self.assertIn("3 C", written)
                self.assertEqual(sum(t.endswith("[top slab hidden]") for t in written), 2)
                with Image.open(out) as img:
                    strip = np.asarray(img.convert("RGB"))[-60:]
                swatch = [int(CATEGORY_COLORS[2][i : i + 2], 16) for i in (1, 3, 5)]
                self.assertTrue((strip == swatch).all(axis=2).any())
                height = img.size[1]

                written.clear()
                self.assertNotIn("legend", run(show_legend=False))
                self.assertNotIn("3 C", written)
                with Image.open(out) as img:
                    self.assertLess(img.size[1], height)

                written.clear()
                self.assertNotIn("legend", run(display=None))
                self.assertFalse([t for t in written if "hidden" in t])

                # Non-type coloring with show_legend=True triggers in-panel element legend
                with mock.patch("atmos_studio.core.composer._render_locked_panel", wraps=__import__("atmos_studio.core.composer", fromlist=["_render_locked_panel"])._render_locked_panel) as r_spy:
                    res_el = run(display=None, show_legend=True)
                self.assertNotIn("legend", res_el)
                self.assertTrue(r_spy.call_args_list[0].kwargs["show_legend"])

        # Caption truncation adds '...' on narrow panel widths
        from atmos_studio.core.composer import _load_font, _panel_caption

        dummy_draw = ImageDraw.Draw(Image.new("RGB", (64, 32)))
        trunc = _panel_caption(dummy_draw, "very_long_panel_label_name", _load_font(15), 180, top_slab_hidden=True)
        self.assertIn("... [top slab hidden]", trunc)
        self.assertLess(len(trunc), len("very_long_panel_label_name [top slab hidden]"))

        # All-metal substrate with color_by='lammps_type' emits zero-colored warning in compose
        bare_slab = {
            "symbols": ["Pt", "Pt", "Pt", "Pt"],
            "positions": [[0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [0.0, 2.7, 0.0], [2.7, 2.7, 0.0]],
            "cell": [[5.4, 0.0, 0.0], [0.0, 5.4, 0.0], [0.0, 0.0, 15.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "scalars": {"type": [1, 1, 1, 1]},
        }
        res_warn = compose_top_side_figure(
            bare_slab,
            self.dir / "warn_slab.png",
            panel_size=(180, 180),
            display=AtomDisplay(color_by="lammps_type"),
        )
        self.assertNotIn("legend", res_warn)
        self.assertTrue(any("colored no visible atoms" in w for w in res_warn.get("warnings", [])))

    def test_type_legend_merges_panels_and_wraps_rows(self) -> None:
        from atmos_studio.core.composer import _load_font, _merge_type_legends, _type_legend_rows

        def info(**elements):
            return {"color_by": {"types": {k[1:]: {"element": e, "color": f"#{k[1:]:0>6}"} for k, e in elements.items()}}}

        merged = _merge_type_legends([info(t10="N", t4="C"), {}, info(t4="O", t5="C")])
        self.assertEqual([(k, v["elements"]) for k, v in merged.items()], [("4", ["C", "O"]), ("5", ["C"]), ("10", ["N"])])
        rows = _type_legend_rows(merged, _load_font(15), 150)
        self.assertGreater(len(rows), 1)
        self.assertEqual([label for row in rows for _c, label, _w in row], ["LAMMPS type", "4 C/O", "5 C", "10 N"])
        self.assertTrue(all(sum(w for _c, _l, w in row) <= 150 for row in rows))

    def test_skipped_files_are_listed_with_reasons(self) -> None:
        bad = self.dir / "broken.extxyz"
        bad.write_text("not a structure\n", encoding="utf-8")
        opts = ["--type-map", TYPE_MAP, "--lammps-style", "atomic", "-o", str(self.dir / "f.png")]
        code, text, err = self._cli(str(self.files[0]), str(bad), *opts)
        self.assertEqual(code, 0, err)
        self.assertRegex(text, r"(?m)^  broken: \S+")
        code, text, err = self._cli(str(bad), str(bad), *opts)
        self.assertNotEqual(code, 0)
        self.assertIn("broken: ", text + err)

    def test_top_side_rejects_several_sources(self) -> None:
        code, text, err = self._cli(*map(str, self.files), "--top-side", "-o", str(self.dir / "t.png"))
        self.assertNotEqual(code, 0)
        self.assertIn("single source", text + err)

    def test_mcp_accepts_source_array(self) -> None:
        from atmos_studio.mcp_server import _tool_atmos_compose

        out = self.dir / "mcp.png"
        _tool_atmos_compose(
            {
                "source": [str(f) for f in self.files],
                "out": str(out),
                "type_map": TYPE_MAP,
                "lammps_style": "atomic",
                "align_z": "min",
            }
        )
        self.assertTrue(out.is_file())


class TypeMapScopeTest(_TempDirCase):
    def test_type_map_is_ignored_for_files_with_real_elements(self) -> None:
        from ase.build import molecule
        from ase.io import write

        from atmos_studio.convert import read_structure_frames

        src = self.dir / "w.extxyz"
        write(src, molecule("H2O"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            frame = read_structure_frames(src, type_map="8:H,1:O")[0]
        self.assertEqual(sorted(frame["symbols"]), ["H", "H", "O"])
        self.assertTrue(any("Ignoring the LAMMPS type map" in str(w.message) for w in caught))

    def test_lammps_dump_is_still_remapped(self) -> None:
        from atmos_studio.convert import read_structure_frames

        src = self.dir / "t.lammpstrj"
        src.write_text(
            "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\n"
            "ITEM: ATOMS id type x y z\n1 1 1 1 1\n2 2 3 3 3\n",
            encoding="utf-8",
            newline="\n",  # ASE's dump signature does not match CRLF
        )
        for fmt in (None, "lammps-dump-text"):
            with self.subTest(fmt=fmt):
                frame = read_structure_frames(src, fmt=fmt, type_map="1:Al,2:O")[0]
                self.assertEqual(list(frame["symbols"]), ["Al", "O"])


    def test_dump_with_element_column_keeps_its_elements(self) -> None:
        from atmos_studio.convert import read_structure_frames

        src = self.dir / "e.lammpstrj"
        src.write_text(
            "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\n"
            "ITEM: ATOMS id type element x y z\n1 1 O 1 1 1\n2 2 H 2 1 1\n",
            encoding="utf-8",
            newline="\n",
        )
        with self.assertWarnsRegex(UserWarning, "already names its elements"):
            frame = read_structure_frames(src, type_map="1:O,2:H")[0]
        self.assertEqual(list(frame["symbols"]), ["O", "H"])


class McpArgumentTest(_TempDirCase):
    def test_look_and_inspect_take_a_type_map(self) -> None:
        from atmos_studio.mcp_server import _tool_atmos_inspect, _tool_atmos_look

        atoms, _ = _sandwich()
        src = self.dir / "s.data"
        _write_lammps_hmr(src, atoms)
        base = {"path": str(src), "type_map": TYPE_MAP, "lammps_style": "atomic"}
        for res in (
            _tool_atmos_look({**base, "out": str(self.dir / "l.png"), "size": 256}),
            _tool_atmos_inspect(dict(base)),
        ):
            text = json.dumps(res, default=str)
            self.assertIn("C8H20", text)  # adsorbate formula; masses alone would give N, Li and He

    def test_render_request_carries_loader_options_and_negative_crop(self) -> None:
        from atmos_studio.render.request import RenderRequest

        src = self.dir / "s.data"
        src.write_text("", encoding="utf-8")
        req = RenderRequest.from_mcp_args(
            {"path": str(src), "out": "o.png", "type_map": "1:Al", "lammps_style": "atomic", "crop_z": "-1,2"}
        )
        self.assertEqual((req.type_map, req.lammps_style, req.crop_z), ("1:Al", "atomic", "-1,2"))
        with self.assertRaises(ValueError):
            RenderRequest.from_mcp_args({"path": str(src), "out": "o.png", "crop_z": "--evil"})


if __name__ == "__main__":
    unittest.main()
