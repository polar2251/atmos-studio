"""Atom display options, sandwich cutaway, H-H contacts and periodic slab centers."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from atmos_studio.core.atom_display import CATEGORY_COLORS, AtomDisplay, apply_atom_display, top_slab_indices

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sandwich_and_framing import (
    TYPE_MAP,
    TYPE_OF,
    _neutral,
    _sandwich,
    _slab_with_molecule,
    _write_lammps_hmr,
)


def _codes(neutral) -> dict[str, dict]:
    from atmos_studio.core.diagnostics import diagnose_structure

    return {i["code"]: i for i in diagnose_structure(neutral)["issues"]}


class AtomDisplayTest(unittest.TestCase):
    def test_hide_h_keeps_surface_hydroxyl(self) -> None:
        atoms, n_slab = _slab_with_molecule()
        neutral = _neutral(atoms)
        out, info = apply_atom_display(neutral, AtomDisplay(hide_h=True))
        hidden = [i for i, a in enumerate(out["alphas"]) if a == 0.0]
        self.assertEqual(hidden, [i for i in range(n_slab, len(atoms)) if neutral["symbols"][i] == "H"])
        self.assertEqual(info["hidden_h"], 10)
        self.assertNotIn("alphas", neutral)  # the input is left untouched

    def test_h_scale_and_united_atom_radii(self) -> None:
        atoms, n_slab = _slab_with_molecule()
        neutral = _neutral(atoms)
        out, _ = apply_atom_display(neutral, AtomDisplay(h_scale=0.45))
        self.assertEqual({s: r for s, r in zip(neutral["symbols"], out["radius_scales"])}, {"Mg": 1, "O": 1, "C": 1, "H": 0.45})
        out, info = apply_atom_display(neutral, AtomDisplay(united_atom=True))
        self.assertEqual({r for s, r in zip(neutral["symbols"], out["radius_scales"]) if s == "C"}, {1.6})
        self.assertEqual(info["color_by"], {"mode": "mol_id", "source": "bonds", "molecules": 1})

    def test_united_atom_handles_methane(self) -> None:
        from ase.build import molecule

        m = molecule("CH4")
        neutral = {"symbols": m.get_chemical_symbols(), "positions": m.positions, "has_cell": False}
        out, info = apply_atom_display(neutral, AtomDisplay(united_atom=True))
        self.assertEqual((info["hidden_h"], out["radius_scales"][0]), (4, 1.6))

    def test_color_by_type_is_stable_across_files(self) -> None:
        a = {"symbols": ["C", "H"], "positions": [[0, 0, 0], [5, 0, 0]], "scalars": {"type": [4, 8]}}
        b = {"symbols": ["O", "H", "C"], "positions": [[0, 0, 0], [5, 0, 0], [9, 0, 0]], "scalars": {"type": [1, 8, 4]}}
        ca = apply_atom_display(a, AtomDisplay(color_by="lammps_type"))[0]["color_by_colors"]
        cb = apply_atom_display(b, AtomDisplay(color_by="lammps_type"))[0]["color_by_colors"]
        self.assertEqual(ca, cb[:0:-1])
        with self.assertRaisesRegex(ValueError, "needs LAMMPS atom types"):
            apply_atom_display({k: v for k, v in a.items() if k != "scalars"}, AtomDisplay(color_by="lammps_type"))

    def test_color_by_type_leaves_substrate_alone_and_lists_visible_types(self) -> None:
        from atmos_studio.core.look import _load_builtin_style
        from atmos_studio.viewport3d import ViewportScene, collect_legend_entries

        atoms, n_slab = _sandwich(n_mol=2)
        # Surface -OH and C-H hydrogens share type 4, as in the real force fields; the second molecule has its own C type.
        types = [TYPE_OF[s] for s in atoms.get_chemical_symbols()]
        types[n_slab + 14 :] = [5 if t == 3 else t for t in types[n_slab + 14 :]]
        neutral = {**_neutral(atoms), "scalars": {"type": types}}
        expected = [CATEGORY_COLORS[t - 1] for t in types[n_slab:]]
        for opts, counts in (
            (AtomDisplay(color_by="lammps_type"), {"3": 4, "4": 20, "5": 4}),
            (AtomDisplay(color_by="lammps_type", hide_h=True), {"3": 4, "5": 4}),
            (AtomDisplay(united_atom=True), {"3": 4, "5": 4}),
        ):
            with self.subTest(opts=opts):
                out, info = apply_atom_display(neutral, opts)
                self.assertEqual(set(out["color_by_colors"][:n_slab]), {None})
                self.assertEqual(out["color_by_colors"][n_slab:], expected)
                self.assertEqual({t: v["count"] for t, v in info["color_by"]["types"].items()}, counts)
                scene = ViewportScene.from_neutral_dict(out, style=_load_builtin_style("default"))
                typed = {e[0]: e[2] for e in collect_legend_entries(scene) if "(" in e[0]}
                self.assertEqual(sorted(typed.values()), sorted(counts.values()))

    def test_dissolved_metal_ions_are_not_a_substrate(self) -> None:
        from ase import Atoms
        from ase.build import molecule

        box = Atoms("Na2", positions=[[10, 10, 10], [10, 10, 20]], cell=[20, 20, 30], pbc=True)
        for z in (3.0, 27.0):
            water = molecule("H2O")
            water.translate([10, 10, z])
            box += water
        neutral = {**_neutral(box), "scalars": {"type": [1, 1] + [2, 3, 3] * 2}}
        out, info = apply_atom_display(neutral, AtomDisplay(color_by="lammps_type"))
        self.assertNotIn(None, out["color_by_colors"])
        self.assertEqual({t: v["count"] for t, v in info["color_by"]["types"].items()}, {"1": 2, "2": 2, "3": 4})

    def test_metal_slab_keeps_element_colors(self) -> None:
        from ase.build import fcc111

        slab = fcc111("Pt", (2, 2, 3), vacuum=10.0)
        neutral = {**_neutral(slab), "scalars": {"type": [1] * len(slab)}}
        out, info = apply_atom_display(neutral, AtomDisplay(color_by="lammps_type"))
        self.assertEqual((set(out["color_by_colors"]), info["color_by"]["types"]), ({None}, {}))

    def test_color_by_molecule_leaves_substrate_alone(self) -> None:
        atoms, n_slab = _sandwich(n_mol=2)
        for scalars, source in (({}, "bonds"), ({"mol_id": [1] * n_slab + [2] * 14 + [3] * 14}, "lammps_mol")):
            with self.subTest(source=source):
                out, info = apply_atom_display({**_neutral(atoms), "scalars": scalars}, AtomDisplay(color_by="mol_id"))
                colors = out["color_by_colors"]
                self.assertEqual(set(colors[:n_slab]), {None})
                self.assertEqual([len(set(colors[n_slab : n_slab + 14])), len(set(colors[n_slab + 14 :]))], [1, 1])
                self.assertNotEqual(colors[n_slab], colors[-1])
                self.assertEqual((info["color_by"]["source"], info["color_by"]["molecules"]), (source, 2))

    def test_mol_zero_atoms_are_separate_ions(self) -> None:
        ions = {"symbols": ["Cl", "Cl", "C", "O"], "positions": [[0, 0, 0], [9, 0, 0], [20, 0, 0], [21.1, 0, 0]]}
        _, info = apply_atom_display({**ions, "scalars": {"mol_id": [0, 0, 1, 1]}}, AtomDisplay(color_by="mol_id"))
        self.assertEqual(info["color_by"]["molecules"], 3)

    def test_ghost_overlay_is_left_alone(self) -> None:
        from atmos_studio.viewport3d import merge_ghost_structure

        atoms, n_slab = _slab_with_molecule()
        n = len(atoms)
        main = {**_neutral(atoms), "scalars": {"type": [1] * n_slab + [3] * 4 + [4] * 10, "mol_id": [1] * n_slab + [2] * 14}}
        merged = merge_ghost_structure(main, _neutral(atoms))
        before = merged["alphas"][n:], merged["radius_scales"][n:]
        for opts, source in (
            (AtomDisplay(color_by="lammps_type", hide_h=True), None),
            (AtomDisplay(united_atom=True), "lammps_mol"),
            (AtomDisplay(color_by="mol_id", slice_z="0:6"), "lammps_mol"),
        ):
            with self.subTest(opts=opts):
                out, info = apply_atom_display(merged, opts)
                self.assertEqual(out["color_by_colors"][n:], [None] * n)
                self.assertEqual((out["alphas"][n:], out["radius_scales"][n:]), before)
                self.assertEqual(info["color_by"].get("source"), source)

    def test_hide_h_after_boundary_cut(self) -> None:
        from atmos_studio.convert import transform_neutral_dict

        atoms, n_slab = _sandwich()
        whole = {**_neutral(atoms), "positions": atoms.positions.tolist(), "cell": np.asarray(atoms.cell).tolist()}
        whole["scalars"] = {"molecule_h": [int(i >= n_slab and s == "H") for i, s in enumerate(whole["symbols"])]}
        cut = transform_neutral_dict(whole, boundary=(0, 1.5, 0, 1.5, 0, 1))
        out, info = apply_atom_display(cut, AtomDisplay(hide_h=True))
        self.assertEqual([int(a == 0.0) for a in out["alphas"]], cut["scalars"]["molecule_h"])
        self.assertGreater(info["hidden_h"], 20)

    def test_legend_names_types_and_molecules(self) -> None:
        from atmos_studio.core.look import _load_builtin_style
        from atmos_studio.viewport3d import ViewportScene, collect_legend_entries

        data = {"symbols": ["C", "C", "H"], "positions": [[0, 0, 0], [5, 0, 0], [9, 0, 0]], "scalars": {"type": [4, 5, 8]}}
        for mode, expected in (("lammps_type", ["C (4)", "C (5)", "H (8)"]), ("mol_id", ["Mol 1", "Mol 2", "Mol 3"])):
            out, _ = apply_atom_display(data, AtomDisplay(color_by=mode))
            entries = collect_legend_entries(ViewportScene.from_neutral_dict(out, style=_load_builtin_style("default")))
            self.assertEqual([e[0] for e in entries], expected)
            self.assertEqual([e[1].upper() for e in entries], [c.upper() for c in out["color_by_colors"]])

    def test_slice_z(self) -> None:
        atoms, n_slab = _sandwich()
        neutral = _neutral(atoms)
        top = top_slab_indices(neutral)
        self.assertEqual(top.tolist(), list(range(n_slab // 2, n_slab)))
        out, info = apply_atom_display(neutral, AtomDisplay(slice_z="auto"))
        self.assertEqual(info["sliced_atoms"], len(top))
        self.assertEqual(np.flatnonzero(np.array(out["alphas"]) == 0.0).tolist(), top.tolist())
        out, _ = apply_atom_display(neutral, AtomDisplay(slice_z="0:10.5"))
        self.assertEqual(np.flatnonzero(np.array(out["alphas"]) > 0).tolist(), list(range(n_slab // 2)))
        with self.assertRaisesRegex(ValueError, "hides every atom"):
            apply_atom_display(neutral, AtomDisplay(slice_z="500:600"))

    def test_bad_options_are_rejected(self) -> None:
        for bad in ({"h_scale": 0.0}, {"h_scale": float("nan")}, {"color_by": "x"}, {"slice_z": "5"}, {"slice_z": "9:1"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                AtomDisplay(**bad)

    def test_hidden_atoms_take_their_bonds_with_them(self) -> None:
        from ase.build import molecule

        from atmos_studio.core.look import _load_builtin_style, _render_borderless_tile
        from atmos_studio.viewport3d import ViewportScene

        m = molecule("trans-butane")
        full = {"symbols": m.get_chemical_symbols(), "positions": m.positions.tolist(), "has_cell": False}
        carbons = [i for i, s in enumerate(full["symbols"]) if s == "C"]
        bare = {"symbols": ["C"] * 4, "positions": [full["positions"][i] for i in carbons], "has_cell": False}
        images = []
        for data in (apply_atom_display(full, AtomDisplay(hide_h=True))[0], bare):
            scene = ViewportScene.from_neutral_dict(data, style=_load_builtin_style("default"), show_axes=False)
            scene.fit_camera(aspect=1.0)
            scene.target, scene.ortho_scale = np.zeros(3), 7.0
            images.append(np.asarray(_render_borderless_tile(scene, 200, 200)[0].convert("RGB"), dtype=int))
        differing = np.count_nonzero(np.abs(images[0] - images[1]).max(axis=2) > 24)
        self.assertLess(differing, 40)


class DiagnosticsTest(unittest.TestCase):
    @staticmethod
    def _two_methanes(gap: float):
        """Two CH4 with one H of each pointing at the other, ``gap`` Angstrom apart."""
        from ase import Atoms

        t = 1.09 / np.sqrt(3) * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
        axis = np.ones(3) / np.sqrt(3)
        one = Atoms("CH4", positions=np.vstack([np.zeros(3), t]))
        two = Atoms("CH4", positions=np.vstack([np.zeros(3), -t]) + axis * (2 * 1.09 + gap))
        both = one + two
        return {"symbols": both.get_chemical_symbols(), "positions": both.positions, "has_cell": False}

    def test_hh_contact_severity(self) -> None:
        self.assertNotIn("HH_CONTACT", _codes(self._two_methanes(1.94)))
        warn = _codes(self._two_methanes(1.3))["HH_CONTACT"]
        self.assertEqual((warn["severity"], warn["pair_count"], sorted(warn["atoms"])), ("warn", 1, [1, 6]))
        for gap in (0.9, 0.7, 0.5, 0.41):  # also where the two H atoms are as close as in H2
            self.assertEqual(_codes(self._two_methanes(gap))["HH_CONTACT"]["severity"], "error")
        self.assertIn("CLASH", _codes(self._two_methanes(0.3)))

    def test_geminal_h2_and_water_are_not_contacts(self) -> None:
        from ase.build import molecule

        for name in ("CH4", "H2O", "H2", "C2H6", "NH3"):
            with self.subTest(name=name):
                m = molecule(name)
                self.assertNotIn(
                    "HH_CONTACT",
                    _codes({"symbols": m.get_chemical_symbols(), "positions": m.positions, "has_cell": False}),
                )

    def test_wrapped_slab_center(self) -> None:
        from atmos_studio.core.diagnostics import diagnose_structure

        atoms, _ = _slab_with_molecule(height=40.0)
        top = float(atoms.positions[:, 2].max())
        geom = diagnose_structure(_neutral(atoms))["geometry"]
        self.assertFalse(geom["slab_wraps_pbc_z"])
        self.assertAlmostEqual(geom["vacuum"]["slab_center_frac"], top / 2 / 40, places=3)
        atoms.positions[:, 2] -= 3.0
        atoms.wrap()
        neutral = _neutral(atoms)
        geom = diagnose_structure(neutral)["geometry"]
        self.assertTrue(geom["slab_wraps_pbc_z"])
        self.assertAlmostEqual(geom["vacuum"]["slab_center_frac"], (top / 2 - 3) / 40, places=3)
        self.assertIn("DIPOL", _codes(neutral)["SLAB_WRAPS_PBC"]["fix_hint"])

    def test_box_origin_and_face_tolerance(self) -> None:
        from atmos_studio.core.diagnostics import diagnose_structure

        atoms, _ = _slab_with_molecule(height=40.0)
        base = diagnose_structure(_neutral(atoms))["geometry"]
        moved = _neutral(atoms)
        moved["positions"] = moved["positions"] + [0, 0, -7.0]
        geom = diagnose_structure({**moved, "origin": [0, 0, -7.0]})["geometry"]
        self.assertFalse(geom["slab_wraps_pbc_z"])
        self.assertAlmostEqual(geom["vacuum"]["center_frac"], base["vacuum"]["center_frac"], places=3)
        jitter = _neutral(atoms)
        jitter["positions"] = jitter["positions"] + [0, 0, -1e-5]
        self.assertFalse(diagnose_structure(jitter)["geometry"]["slab_wraps_pbc_z"])


class CommandTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="atmos_display_")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.atoms, self.n_slab = _sandwich()
        self.src = self.dir / "s.data"
        _write_lammps_hmr(self.src, self.atoms)
        self.load = ["--type-map", TYPE_MAP, "--lammps-style", "atomic"]

    def _main(self, *argv: str) -> tuple[int, str, str]:
        from atmos_studio.cli import main

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_look_cutaway_and_render_round_trip(self) -> None:
        from atmos_studio.cli import build_parser
        from atmos_studio.render.request import RenderRequest
        from atmos_studio.render.resolve import resolve_scene

        opts = ["--hide-h", "--h-scale", "0.5", "--color-by", "lammps_type", "--unwrap-molecules"]
        code, text, err = self._main("look", str(self.src), *self.load, *opts, "--size", "256", "-o", str(self.dir / "l.png"), "--json")
        self.assertEqual(code, 0, err)
        res = json.loads(text)
        self.assertEqual(res["display"]["top_panel_hidden_atoms"], self.n_slab // 2)
        self.assertEqual(res["display"]["hidden_h"], 20)
        argv = res["recommended_render_argv"]
        self.assertNotIn("--slice-z", argv)  # the cutaway belongs to the Top panel only
        self.assertIn("--unwrap", argv)
        payload = resolve_scene(RenderRequest.from_cli_namespace(build_parser().parse_args(argv[1:]))).payload
        self.assertEqual(sum(a == 0.0 for a in payload["alphas"]), 20)
        # C and H of the molecules; the Mg, O and -OH of the slabs keep their element colors.
        self.assertEqual(set(payload["color_by_colors"]), {None, CATEGORY_COLORS[2], CATEGORY_COLORS[3]})
        self.assertEqual(list(res["display"]["color_by"]["types"]), ["3"])
        self.assertNotIn("focus_revealed_atoms", res["display"])  # the adsorbate fallback does not undo --hide-h

    def test_focus_reveals_hidden_contact_atoms(self) -> None:
        from ase import Atoms

        from atmos_studio.core import look

        pair = DiagnosticsTest._two_methanes(1.3)
        xyz = self.dir / "pair.xyz"
        Atoms(pair["symbols"], positions=pair["positions"]).write(str(xyz))
        tiles: list[tuple[np.ndarray, np.ndarray]] = []
        real = look._render_borderless_tile

        def spy(scene, *args):
            tiles.append((scene.atom_alphas.copy(), scene.radii.copy()))
            return real(scene, *args)

        for opts, shrink in ((AtomDisplay(hide_h=True), 1.0), (AtomDisplay(united_atom=True), 1.6)):
            with self.subTest(opts=opts), mock.patch.object(look, "_render_borderless_tile", spy):
                tiles.clear()
                res = look.run_look(xyz, out_png=self.dir / "pair.png", size=256, display=opts)
                self.assertEqual(res["display"]["focus_revealed_atoms"], [1, 6])
                for alphas, _radii in tiles[:3]:
                    self.assertEqual(np.flatnonzero(alphas > 0).tolist(), [0, 5])
                alphas, radii = tiles[3]
                self.assertEqual(np.flatnonzero(alphas > 0).tolist(), [0, 1, 5, 6])
                np.testing.assert_allclose(radii[[0, 5]] * shrink, tiles[2][1][[0, 5]])

    def test_single_top_view_hides_top_slab_and_says_so(self) -> None:
        opts = ["--layout", "single", "--view", "c", "--size", "256", "-o", str(self.dir / "l.png"), "--json"]
        code, text, err = self._main("look", str(self.src), *self.load, *opts)
        self.assertEqual(code, 0, err)
        res = json.loads(text)
        self.assertEqual(res["display"]["top_panel_hidden_atoms"], self.n_slab // 2)
        self.assertEqual(res["recommended_render_argv"][res["recommended_render_argv"].index("--slice-z") + 1], "auto")

    def test_bad_options_print_an_error(self) -> None:
        xyz = self.dir / "s.extxyz"
        self.atoms.write(str(xyz))
        for cmd in ("look", "render"):
            for opts in (["--h-scale", "9"], ["--slice-z", "5"], ["--color-by", "lammps_type"]):
                with self.subTest(cmd=cmd, opts=opts):
                    code, _, err = self._main(cmd, str(xyz), *opts, "-o", str(self.dir / "x.png"))
                    self.assertEqual(code, 2)
                    self.assertTrue(err.startswith("ERROR: "), err)

    def test_slice_drops_polyhedra_of_hidden_centers(self) -> None:
        from ase.spacegroup import crystal

        from atmos_studio.render.request import RenderRequest
        from atmos_studio.render.resolve import resolve_scene

        rutile = crystal(["Ti", "O"], [(0, 0, 0), (0.305, 0.305, 0)], spacegroup=136, cellpar=[4.594, 4.594, 2.959, 90, 90, 90])
        path = self.dir / "r.extxyz"
        (rutile * (2, 2, 4)).write(str(path))
        req = {"path": str(path), "out": "o.png", "polyhedra": "auto"}
        full = resolve_scene(RenderRequest.from_mcp_args(req)).payload["polyhedra"]
        cut = resolve_scene(RenderRequest.from_mcp_args({**req, "slice_z": "-1:5.5"})).payload["polyhedra"]
        self.assertTrue(any(p["center_pos"][2] > 5.5 for p in full))
        self.assertEqual(len(cut), sum(p["center_pos"][2] <= 5.5 for p in full))

    def test_project_look_and_render_carry_display(self) -> None:
        from atmos_studio.cli import build_parser
        from atmos_studio.convert import read_structure_frames
        from atmos_studio.core.project import build_project_dict, save_project
        from atmos_studio.render.request import RenderRequest
        from atmos_studio.render.resolve import resolve_scene

        xyz = self.dir / "p.extxyz"
        self.atoms.write(str(xyz))
        proj = self.dir / "p.atmos.json"
        unit = read_structure_frames(xyz)[0]
        save_project(proj, build_project_dict(project_path=proj, source_path=xyz, unit_structure=unit))
        code, text, err = self._main("look", str(proj), "--hide-h", "--size", "256", "-o", str(self.dir / "l.png"), "--json")
        self.assertEqual(code, 0, err)
        argv = json.loads(text)["recommended_render_argv"]
        self.assertIn("--hide-h", argv)
        payload = resolve_scene(RenderRequest.from_cli_namespace(build_parser().parse_args(argv[1:]))).payload
        self.assertEqual(sum(a == 0.0 for a in payload["alphas"]), 20)

    def test_help_does_not_load_numpy(self) -> None:
        import subprocess

        from atmos_studio.core.atom_display import COLOR_BY_MODES

        code = "import sys\nfrom atmos_studio.cli import build_parser\nbuild_parser().format_help()\nsys.exit('numpy' in sys.modules)"
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(subprocess.run([sys.executable, "-c", code], check=False, cwd=root, timeout=60).returncode, 0)
        from atmos_studio.cli import build_parser

        for mode in COLOR_BY_MODES:
            self.assertEqual(build_parser().parse_args(["render", "a.cif", "--color-by", mode]).color_by, mode)

    def test_look_slice_none_keeps_top_slab(self) -> None:
        code, text, err = self._main(
            "look", str(self.src), *self.load, "--slice-z", "none", "--size", "256", "-o", str(self.dir / "l.png"), "--json"
        )
        self.assertEqual(code, 0, err)
        self.assertNotIn("display", json.loads(text))

    def test_compose_reports_display_per_panel(self) -> None:
        code, text, err = self._main(
            "compose", str(self.src), str(self.src), *self.load, "--united-atom", "-o", str(self.dir / "c.png"), "--json"
        )
        self.assertEqual(code, 0, err)
        self.assertEqual([p["display"]["hidden_h"] for p in json.loads(text)["panels"]], [20, 20])

    def test_mcp_render_arguments(self) -> None:
        from atmos_studio.render.request import RenderRequest

        req = RenderRequest.from_mcp_args({"path": str(self.src), "out": "o.png", "hide_h": True, "slice_z": "0:9"})
        self.assertEqual(req.display, AtomDisplay(hide_h=True, slice_z="0:9"))
        with self.assertRaises(ValueError):
            RenderRequest.from_mcp_args({"path": str(self.src), "out": "o.png", "color_by": "nope"})

    def test_truncated_types_nonfinite_coords_and_single_partition_call(self) -> None:
        from atmos_studio.core import adsorbates
        from atmos_studio.core.atom_display import AtomDisplay, AtomDisplayError, apply_atom_display

        # Truncated scalars.type raises AtomDisplayError instead of IndexError
        truncated = {
            "symbols": ["C", "H", "O"],
            "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
            "scalars": {"type": [1]},
        }
        with self.assertRaises(AtomDisplayError):
            apply_atom_display(truncated, AtomDisplay(color_by="lammps_type"))

        # Non-finite coordinates with metal atoms do not crash _non_substrate_atoms
        nonfinite = {
            "symbols": ["Mg", "O", "C"],
            "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]],
            "scalars": {"type": [1, 2, 3]},
        }
        styled_nf, info_nf = apply_atom_display(nonfinite, AtomDisplay(color_by="lammps_type"))
        self.assertEqual(len(info_nf["color_by"]["types"]), 3)
        self.assertTrue(all(c is not None for c in styled_nf["color_by_colors"]))

        # slice_z='auto' + color_by='lammps_type' invokes partition_adsorbates only once
        from atmos_studio.convert import read_structure_frames

        frame = read_structure_frames(self.src, type_map="1:Al,2:O,3:C,4:H", lammps_style="atomic")[0]
        with mock.patch.object(adsorbates, "partition_adsorbates", wraps=adsorbates.partition_adsorbates) as spy:
            apply_atom_display(frame, AtomDisplay(color_by="lammps_type", slice_z="auto"))
        self.assertEqual(spy.call_count, 1)


if __name__ == "__main__":
    unittest.main()
