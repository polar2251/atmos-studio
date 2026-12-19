"""Subprocess relax worker: probe, declash, ASE EMT, SMILES → 3D, cancellation and isolation."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest import mock

import numpy as np

from atmos_studio.core import relax_worker as rw
from atmos_studio.core.relax_worker import RelaxWorkerError

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER = REPO_ROOT / "atmos_studio" / "core" / "relax_worker.py"
HEAVY_PREFIXES = ("PySide6", "shiboken6", "ase", "spglib", "scipy", "matplotlib", "rdkit", "torch", "tkinter", "atmos_studio.qt_gui")
HAS_ASE = importlib.util.find_spec("ase") is not None
HAS_RDKIT = importlib.util.find_spec("rdkit") is not None
PROBE_KEYS = {"declash", "rdkit", "ase", "ase_emt", "mace", "chgnet", "sevennet", "orb", "uma"}
C_C_LIMIT = 0.78 * 2 * 0.76  # declash target distance for a C-C pair (min_ratio x covalent radius sum)


def _molecule(symbols, positions, *, uids=None, fixed_axes=None, pbc=False, length=20.0):
    n = len(symbols)
    s = {
        "symbols": list(symbols),
        "positions": [[float(v) for v in p] for p in positions],
        "cell": [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]],
        "pbc": [pbc] * 3,
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
        "uids": list(range(n)) if uids is None else list(uids),
        "image_shifts": [[0, 0, 0] for _ in range(n)],
    }
    if fixed_axes is not None:
        s["fixed_axes"] = fixed_axes
    return s


def _overlap(**kw):
    """Two C atoms 0.6 Å apart (uids 10, 20) and a distant O (uid 30)."""
    return _molecule(["C", "C", "O"], [[5.0, 5.0, 5.0], [5.6, 5.0, 5.0], [12.0, 5.0, 5.0]], uids=[10, 20, 30], **kw)


def _snap(structure) -> str:
    return json.dumps(structure, sort_keys=True)


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}


def _run_worker(argv, payload, *, cwd=None, env=None):
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    proc = subprocess.run(argv, input=data, capture_output=True, cwd=cwd, env=env, timeout=120)
    lines = [ln for ln in proc.stdout.decode("utf-8", "replace").splitlines() if ln.strip()]
    reply = json.loads(lines[-1]) if lines else None
    return proc, reply


_BLOCK_IMPORTS = """
class _Block:
    def __init__(self, prefixes):
        self.prefixes = prefixes

    def find_spec(self, name, path=None, target=None):
        if any(name == p or name.startswith(p + ".") for p in self.prefixes):
            raise ModuleNotFoundError(f"No module named {{name!r}} (blocked by test)")
        return None


sys.meta_path.insert(0, _Block({blocked!r}))
"""


def _launcher(directory: Path, *, extra_path: str | None = None, blocked: tuple[str, ...] = ()) -> Path:
    """A script that runs the real worker after adjusting ``sys.path`` / blocking imports."""
    lines = ["import runpy", "import sys"]
    if extra_path:
        lines.append(f"sys.path.insert(0, {extra_path!r})")
    if blocked:
        lines.append(_BLOCK_IMPORTS.format(blocked=tuple(blocked)))
    lines += [
        "code = 0",
        "try:",
        f"    runpy.run_path({str(WORKER)!r}, run_name='__main__')",
        "except SystemExit as exc:",
        "    code = exc.code",
        "leaked = [m for m in sys.modules if m == 'atmos_studio' or m.startswith('atmos_studio.')]",
        f"assert not {bool(blocked)!r} or not leaked, leaked",
        "sys.exit(code)",
    ]
    path = directory / "launch_worker.py"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _stub(directory: Path, code: str) -> Path:
    path = directory / "stub_worker.py"
    path.write_text(textwrap.dedent(code), encoding="utf-8")
    return path


_FAKE_CHEM = '''
import numpy as np

# smiles -> (canonical, formal charge, radical electrons on atom 0, all symbols incl. H)
_LIBRARY = {
    "CCO": ("CCO", 0, 0, ["C", "C", "O", "H", "H", "H", "H", "H", "H"]),
    "F[P-](F)(F)(F)(F)F": ("F[P-](F)(F)(F)(F)F", -1, 0, ["P", "F", "F", "F", "F", "F", "F"]),
    "[CH3]": ("[CH3]", 0, 1, ["C", "H", "H", "H"]),
}


class _Atom:
    def __init__(self, symbol, radicals):
        self.symbol, self.radicals = symbol, radicals

    def GetSymbol(self):
        return self.symbol

    def GetNumRadicalElectrons(self):
        return self.radicals


class _Conformer:
    def __init__(self, positions):
        self.positions = np.asarray(positions, dtype=float)

    def GetPositions(self):
        return self.positions.copy()


class Mol:
    def __init__(self, canonical, charge, symbols, radicals):
        self.canonical, self.charge = canonical, charge
        self.atoms = [_Atom(s, radicals if k == 0 else 0) for k, s in enumerate(symbols)]
        self.conformer = None

    def GetAtoms(self):
        return list(self.atoms)

    def GetConformer(self):
        return self.conformer


def MolFromSmiles(smiles):
    print("fake RDKit chatter on stdout")
    entry = _LIBRARY.get(smiles)
    if entry is None:
        return None
    canonical, charge, radicals, symbols = entry
    return Mol(canonical, charge, [s for s in symbols if s != "H"], radicals)


def MolToSmiles(mol):
    return mol.canonical


def GetFormalCharge(mol):
    return mol.charge


def AddHs(mol):
    canonical, charge, radicals, symbols = next(e for e in _LIBRARY.values() if e[0] == mol.canonical)
    return Mol(canonical, charge, symbols, radicals)
'''

_FAKE_ALLCHEM = '''
import numpy as np

from rdkit.Chem import _Conformer


class _Params:
    randomSeed = -1
    useRandomCoords = False


class _ForceField:
    def CalcEnergy(self):
        return 12.5


def ETKDGv3():
    return _Params()


def EmbedMolecule(mol, params):
    rng = np.random.default_rng(params.randomSeed)
    mol.conformer = _Conformer(rng.normal(size=(len(mol.atoms), 3)) + 3.0)
    return 0


def MMFFHasAllMoleculeParams(mol):
    return mol.charge == 0  # the anion falls back to UFF


def MMFFOptimizeMolecule(mol, maxIters=200):
    return 0


def MMFFGetMoleculeProperties(mol):
    return object()


def MMFFGetMoleculeForceField(mol, props):
    return _ForceField()


def UFFHasAllMoleculeParams(mol):
    return True


def UFFOptimizeMolecule(mol, maxIters=200):
    return 0


def UFFGetMoleculeForceField(mol):
    return _ForceField()
'''


def _fake_rdkit_site(directory: Path) -> Path:
    site = directory / "fake_site"
    (site / "rdkit" / "Chem").mkdir(parents=True)
    (site / "rdkit" / "__init__.py").write_text('__version__ = "0.0-fake"\n', encoding="utf-8")
    (site / "rdkit" / "Chem" / "__init__.py").write_text(_FAKE_CHEM, encoding="utf-8")
    (site / "rdkit" / "Chem" / "AllChem.py").write_text(_FAKE_ALLCHEM, encoding="utf-8")
    return site


class _TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def use_script(self, path: Path):
        patcher = mock.patch.object(rw, "_worker_script", return_value=path)
        patcher.start()
        self.addCleanup(patcher.stop)


# ---- Probe and standalone execution ----


class TestProbe(_TempDirCase):
    def test_probe_lists_every_backend(self) -> None:
        probe = rw.probe_relax_backends()
        self.assertTrue(probe.python_executable)
        self.assertEqual(probe.python_version, ".".join(str(v) for v in sys.version_info[:3]))
        self.assertTrue(PROBE_KEYS <= set(probe.backends), sorted(probe.backends))
        for info in probe.backends.values():
            self.assertEqual(set(info), {"available", "version", "detail"})
        self.assertTrue(probe.available("declash"))
        self.assertEqual(probe.available("ase_emt"), HAS_ASE)
        self.assertEqual(probe.available("rdkit_mmff"), HAS_RDKIT)
        self.assertEqual(probe.smiles_to_3d, HAS_RDKIT)
        has_torch = importlib.util.find_spec("torch") is not None
        self.assertEqual(probe.available("mace"), importlib.util.find_spec("mace") is not None and HAS_ASE and has_torch)

    def test_plain_script_runs_outside_the_repo(self) -> None:
        proc, reply = _run_worker([sys.executable, str(WORKER)], {"command": "probe"}, cwd=self.tmp, env=_clean_env())
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        self.assertTrue(reply["ok"])
        self.assertTrue(PROBE_KEYS <= set(reply["backends"]))

    def test_module_mode_matches_script_mode(self) -> None:
        proc, reply = _run_worker([sys.executable, "-m", "atmos_studio.core.relax_worker"], {"command": "probe"}, cwd=REPO_ROOT)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        self.assertTrue(reply["ok"])
        self.assertEqual(set(reply["backends"]), set(rw.probe_relax_backends().backends))

    def test_worker_needs_no_atmos_studio(self) -> None:
        """An external venv without ATMOS (frozen build) can still probe and declash."""
        launcher = _launcher(self.tmp, blocked=("atmos_studio",))
        proc, reply = _run_worker([sys.executable, str(launcher)], {"command": "probe"}, cwd=self.tmp, env=_clean_env())
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        self.assertTrue(reply["ok"])

        s = _overlap()
        proc, reply = _run_worker([sys.executable, str(launcher)], {"command": "relax", "backend": "declash", "structure": s}, cwd=self.tmp, env=_clean_env())
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        self.assertTrue(reply["ok"], reply)
        in_process = rw.run_quick_relax(s)
        np.testing.assert_allclose(reply["positions"], in_process.positions, atol=1e-9)
        self.assertEqual(reply["moved_indices"], [0, 1])

    def test_invalid_json_and_unknown_command_get_structured_replies(self) -> None:
        proc, reply = _run_worker([sys.executable, str(WORKER)], b"not json", cwd=self.tmp)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual((reply["ok"], reply["error_kind"]), (False, "invalid_input"))
        with self.assertRaises(RelaxWorkerError) as ctx:
            rw.run_relax_worker({"command": "__import__('os').system('echo pwned')"})
        self.assertEqual(ctx.exception.error_kind, "invalid_input")


# ---- Declash ----


class TestDeclash(unittest.TestCase):
    def test_subprocess_matches_in_process_plan(self) -> None:
        from atmos_studio.core.molecular_builder import plan_declash

        s = _overlap()
        sub = rw.run_quick_relax(s, in_process_declash=False)
        local = rw.run_quick_relax(s)
        plan = plan_declash(s, max_steps=80)
        for res in (sub, local):
            self.assertEqual(res.backend, "declash")
            self.assertEqual(res.moved_indices, (0, 1))
            self.assertEqual(set(res.uid_positions), {10, 20})
            self.assertTrue(res.converged)
            self.assertIsNone(res.energy_ev)
            self.assertEqual(res.op_params["uids"], [10, 20])
            self.assertEqual(res.op_params["source"], "declash")
            self.assertEqual(res.op_params["metadata"]["backend"], "declash")
            json.dumps(res.op_params, allow_nan=False)
            gap = np.linalg.norm(np.subtract(res.positions[1], res.positions[0]))
            self.assertGreaterEqual(gap, C_C_LIMIT - 1e-6)
            self.assertEqual(res.positions[2], (12.0, 5.0, 5.0))
        np.testing.assert_allclose(sub.positions, local.positions, atol=1e-9)
        np.testing.assert_allclose([sub.uid_positions[u] for u in (10, 20)], [plan.uid_positions[u] for u in (10, 20)], atol=1e-9)

    def test_periodic_overlap_matches_in_process_plan(self) -> None:
        s = _molecule(["C", "C"], [[0.1, 3.0, 3.0], [5.8, 3.0, 3.0]], pbc=True, length=6.0)
        sub = rw.run_quick_relax(s, in_process_declash=False)
        local = rw.run_quick_relax(s)
        np.testing.assert_allclose(sub.positions, local.positions, atol=1e-9)
        dx = (sub.positions[0][0] - sub.positions[1][0]) % 6.0
        self.assertGreaterEqual(min(dx, 6.0 - dx), C_C_LIMIT - 1e-6)

    def test_fixed_atoms_and_subset_stay_put(self) -> None:
        free = [False, False, False]
        s = _overlap(fixed_axes=[[True, True, True], free, free])
        for in_process in (False, True):
            res = rw.run_quick_relax(s, in_process_declash=in_process)
            self.assertEqual(res.moved_indices, (1,))
            self.assertEqual(res.positions[0], (5.0, 5.0, 5.0))
            self.assertAlmostEqual(res.uid_positions[20][0], 5.0 + C_C_LIMIT, places=6)

            only = rw.run_quick_relax(_overlap(), indices=[0], in_process_declash=in_process)
            self.assertEqual(only.moved_indices, (0,))
            self.assertEqual(list(only.uid_positions), [10])

            with self.assertRaises(RelaxWorkerError) as ctx:
                rw.run_quick_relax(s, indices=[0], in_process_declash=in_process)
            self.assertEqual(ctx.exception.error_kind, "invalid_input")
            with self.assertRaises(RelaxWorkerError) as ctx:
                rw.run_quick_relax(s, indices=[7], in_process_declash=in_process)
            self.assertEqual(ctx.exception.error_kind, "invalid_input")

    def test_clean_structure_moves_nothing(self) -> None:
        s = _molecule(["C", "C"], [[5.0, 5.0, 5.0], [7.0, 5.0, 5.0]])
        res = rw.run_quick_relax(s, in_process_declash=False)
        self.assertEqual(res.moved_indices, ())
        self.assertIsNone(res.op_params)
        self.assertTrue(res.converged)

    def test_op_params_apply_to_document_and_undo_bit_identically(self) -> None:
        from atmos_studio.core.document import Document
        from atmos_studio.core.edit_journal import normalize_edit_params

        s = _overlap()
        doc = Document()
        doc.set_base_unit_structure(s)
        doc.set_structure(s)
        before = _snap(doc.unit_structure)
        res = rw.run_quick_relax(doc.unit_structure, in_process_declash=False)
        self.assertEqual(res.moved_indices, (0, 1))
        self.assertEqual(normalize_edit_params("set_positions", res.op_params)["uids"], res.op_params["uids"])
        self.assertIsNotNone(doc.apply_edit("set_positions", res.op_params))
        self.assertEqual(doc.edit_journal[-1].kind, "set_positions")
        out = doc.unit_structure
        for i in res.moved_indices:
            self.assertEqual(tuple(out["positions"][i]), res.positions[i])
        after = _snap(out)
        self.assertIsNotNone(doc.undo_edit())
        self.assertEqual(_snap(doc.unit_structure), before)
        self.assertIsNotNone(doc.redo_edit())
        self.assertEqual(_snap(doc.unit_structure), after)


# ---- ASE EMT ----


@unittest.skipUnless(HAS_ASE, "ase is not installed")
class TestAseEmt(unittest.TestCase):
    def _slab(self):
        from ase import Atom
        from ase.build import fcc111
        from ase.constraints import FixAtoms

        from atmos_studio.convert import atoms_to_neutral_dict

        slab = fcc111("Cu", size=(2, 2, 2), vacuum=6.0)
        bottom = [int(i) for i in np.flatnonzero(slab.positions[:, 2] < slab.positions[:, 2].mean())]
        top = slab.positions[int(np.argmax(slab.positions[:, 2]))]
        slab.append(Atom("Cu", top + np.array([0.7, 0.4, 2.3])))
        slab.set_constraint(FixAtoms(indices=bottom))
        return atoms_to_neutral_dict(slab, wrap=False), bottom, len(slab) - 1

    def test_relaxes_free_atoms_and_holds_fixed_ones(self) -> None:
        from atmos_studio.core.edit_journal import normalize_edit_params

        s, bottom, adatom = self._slab()
        start = np.asarray(s["positions"], dtype=float)
        events: list[dict] = []
        main = threading.get_ident()
        threads: set[int] = set()

        def on_progress(event: dict) -> None:
            threads.add(threading.get_ident())
            events.append(event)

        res = rw.run_quick_relax(s, backend="ase_emt", fmax=0.05, max_steps=300, on_progress=on_progress)
        out = np.asarray(res.positions)
        np.testing.assert_array_equal(out[bottom], start[bottom])
        self.assertTrue(res.converged, res.summary)
        self.assertTrue(math.isfinite(res.energy_ev))
        self.assertLessEqual(res.max_force_ev_a, 0.05)
        self.assertGreaterEqual(res.steps, 1)
        self.assertIn(adatom, res.moved_indices)
        self.assertFalse(set(bottom) & set(res.moved_indices))
        steps = [e for e in events if e["atmos_event"] == "step"]
        self.assertTrue(steps)
        self.assertTrue(any(e["atmos_event"] == "status" for e in events))
        self.assertEqual(threads, {main})
        meta = normalize_edit_params("set_positions", res.op_params)["metadata"]
        self.assertEqual((meta["backend"], meta["steps"], meta["converged"]), ("ase_emt", res.steps, True))
        self.assertAlmostEqual(meta["energy_ev"], res.energy_ev)
        self.assertEqual(res.op_params["source"], "relax_ase_emt")

    def test_subset_and_partial_axis_constraints(self) -> None:
        s, bottom, adatom = self._slab()
        start = np.asarray(s["positions"], dtype=float)
        only = rw.run_quick_relax(s, backend="ase_emt", indices=[adatom], max_steps=200)
        self.assertEqual(only.moved_indices, (adatom,))

        rows = [list(r) for r in s["fixed_axes"]]
        rows[adatom] = [False, False, True]  # fixed along c, which is the surface normal here
        partial = rw.run_quick_relax({**s, "fixed_axes": rows}, backend="ase_emt", max_steps=200)
        self.assertIn(adatom, partial.moved_indices)
        self.assertAlmostEqual(partial.positions[adatom][2], start[adatom, 2], places=9)


class TestBackendGuards(unittest.TestCase):
    def test_emt_rejects_unsupported_elements(self) -> None:
        s = _molecule(["Fe", "Fe"], [[5.0, 5.0, 5.0], [7.4, 5.0, 5.0]])
        with self.assertRaises(RelaxWorkerError) as ctx:
            rw.run_quick_relax(s, backend="ase_emt")
        self.assertEqual(ctx.exception.error_kind, "invalid_input")
        self.assertIn("Fe", str(ctx.exception))

    def test_rdkit_rejects_periodic_structures(self) -> None:
        s = _molecule(["C", "O"], [[1.0, 1.0, 1.0], [2.13, 1.0, 1.0]], pbc=True, length=5.0)
        for backend in ("rdkit_mmff", "rdkit_uff"):
            with self.assertRaises(RelaxWorkerError) as ctx:
                rw.run_quick_relax(s, backend=backend)
            self.assertEqual(ctx.exception.error_kind, "invalid_input")
            self.assertIn("periodic", str(ctx.exception))

    def test_allowlists_reject_before_launching(self) -> None:
        s = _overlap()
        bad = [
            {"backend": "__import__('os').system('echo pwned')"},
            {"backend": "ase_emt", "device": "tpu"},
            {"backend": "ase_emt", "optimizer": "fire"},
            {"backend": "uma", "task": "anything"},
            {"backend": "ase_emt", "fmax": 0.0},
            {"backend": "ase_emt", "max_steps": 0},
            {"backend": "mace", "model": "line\nbreak"},
            {"indices": []},
        ]
        with mock.patch.object(rw.subprocess, "Popen") as popen:
            for kwargs in bad:
                with self.assertRaises(RelaxWorkerError, msg=kwargs) as ctx:
                    rw.run_quick_relax(s, **kwargs)
                self.assertEqual(ctx.exception.error_kind, "invalid_input", kwargs)
            popen.assert_not_called()

    def test_worker_enforces_the_backend_allowlist_itself(self) -> None:
        with self.assertRaises(RelaxWorkerError) as ctx:
            rw.run_relax_worker({"command": "relax", "backend": "exec", "structure": _overlap()})
        self.assertEqual(ctx.exception.error_kind, "invalid_input")


# ---- SMILES → 3D ----


class TestSmilesWithFakeRdkit(_TempDirCase):
    """The real worker code against a minimal stand-in RDKit package (runs without RDKit)."""

    def setUp(self) -> None:
        super().setUp()
        self.use_script(_launcher(self.tmp, extra_path=str(_fake_rdkit_site(self.tmp))))

    def test_neutral_molecule(self) -> None:
        mol = rw.build_smiles_3d("CCO")
        self.assertEqual((mol.canonical_smiles, mol.formula, mol.formal_charge, mol.spin_multiplicity), ("CCO", "C2H6O", 0, 1))
        self.assertIsNone(mol.warning)
        self.assertEqual((mol.optimizer_used, mol.energy), ("mmff94", 12.5))
        self.assertEqual(len(mol.symbols), 9)
        np.testing.assert_allclose(np.mean(mol.positions, axis=0), 0.0, atol=1e-12)
        self.assertEqual(rw.build_smiles_3d("CCO").positions, mol.positions)
        self.assertNotEqual(rw.build_smiles_3d("CCO", seed=7).positions, mol.positions)
        self.assertEqual(rw.build_smiles_3d("CCO", optimize="none").optimizer_used, "none")

    def test_charged_and_open_shell_warnings(self) -> None:
        from atmos_studio.core.fragments import fragment_charge_warning

        anion = rw.build_smiles_3d("F[P-](F)(F)(F)(F)F")
        self.assertEqual((anion.formal_charge, anion.formula, anion.optimizer_used), (-1, "F6P", "uff"))
        self.assertEqual(anion.warning, fragment_charge_warning(-1).replace("this fragment", anion.canonical_smiles))
        radical = rw.build_smiles_3d("[CH3]")
        self.assertEqual(radical.spin_multiplicity, 2)
        self.assertEqual(radical.warning, fragment_charge_warning(0, 2).replace("this fragment", "[CH3]"))

    def test_invalid_smiles_and_options(self) -> None:
        for kwargs in ({"smiles": "not-a-smiles"}, {"smiles": "CCO", "optimize": "gaff"}, {"smiles": ""}):
            with self.assertRaises(RelaxWorkerError, msg=kwargs) as ctx:
                rw.build_smiles_3d(**kwargs)
            self.assertEqual(ctx.exception.error_kind, "invalid_input")


class TestSmilesWithoutRdkit(_TempDirCase):
    def test_missing_rdkit_is_reported(self) -> None:
        self.use_script(_launcher(self.tmp, blocked=("rdkit",)))
        with self.assertRaises(RelaxWorkerError) as ctx:
            rw.build_smiles_3d("CCO")
        self.assertEqual(ctx.exception.error_kind, "missing_backend")
        self.assertIn("pip install rdkit", str(ctx.exception))
        self.assertFalse(rw.probe_relax_backends().backends["rdkit"]["available"])


@unittest.skipUnless(HAS_RDKIT, "rdkit is not installed")
class TestRealRdkit(unittest.TestCase):
    def test_ethanol_and_hexafluorophosphate(self) -> None:
        from atmos_studio.core.fragments import fragment_charge_warning

        eth = rw.build_smiles_3d("CCO")
        self.assertEqual((eth.formula, eth.formal_charge, eth.spin_multiplicity, eth.warning), ("C2H6O", 0, 1, None))
        self.assertEqual(eth.optimizer_used, "mmff94")
        np.testing.assert_allclose(np.mean(eth.positions, axis=0), 0.0, atol=1e-9)
        anion = rw.build_smiles_3d("F[P-](F)(F)(F)(F)F")
        self.assertEqual((anion.formula, anion.formal_charge), ("F6P", -1))
        self.assertEqual(anion.warning, fragment_charge_warning(-1).replace("this fragment", anion.canonical_smiles))

    def test_mmff_relax_holds_fixed_atoms(self) -> None:
        eth = rw.build_smiles_3d("CCO")
        pos = np.asarray(eth.positions) + 10.0
        pos[5] += [0.25, -0.2, 0.15]  # distort one hydrogen
        free = [False, False, False]
        s = _molecule(eth.symbols, pos, fixed_axes=[[True, True, True]] + [free] * (len(pos) - 1))
        res = rw.run_quick_relax(s, backend="rdkit_mmff", fmax=0.05, max_steps=500)
        self.assertEqual(res.positions[0], tuple(float(v) for v in pos[0]))
        self.assertNotIn(0, res.moved_indices)
        self.assertIn(5, res.moved_indices)
        self.assertTrue(math.isfinite(res.energy_ev))
        self.assertEqual(res.op_params["source"], "relax_rdkit_mmff")


# ---- Subprocess control ----


class TestSubprocessControl(_TempDirCase):
    SLOW = "import sys, time\nsys.stdin.buffer.read()\ntime.sleep(30)\n"

    def test_cancel_kills_the_worker_quickly(self) -> None:
        self.use_script(_stub(self.tmp, self.SLOW))
        cancel = threading.Event()
        timer = threading.Timer(0.3, cancel.set)
        start = time.monotonic()
        timer.start()
        try:
            with self.assertRaises(RelaxWorkerError) as ctx:
                rw.run_relax_worker({"command": "probe"}, timeout_s=None, cancel_event=cancel)
        finally:
            timer.cancel()
        self.assertEqual(ctx.exception.error_kind, "cancelled")
        self.assertLess(time.monotonic() - start, 1.5)

    def test_preset_cancel_never_launches(self) -> None:
        cancel = threading.Event()
        cancel.set()
        with mock.patch.object(rw.subprocess, "Popen") as popen:
            for call in (lambda: rw.run_relax_worker({"command": "probe"}, cancel_event=cancel),
                         lambda: rw.run_quick_relax(_overlap(), cancel_event=cancel)):
                with self.assertRaises(RelaxWorkerError) as ctx:
                    call()
                self.assertEqual(ctx.exception.error_kind, "cancelled")
            popen.assert_not_called()

    def test_timeout_kills_the_worker(self) -> None:
        self.use_script(_stub(self.tmp, self.SLOW))
        start = time.monotonic()
        with self.assertRaises(RelaxWorkerError) as ctx:
            rw.run_relax_worker({"command": "probe"}, timeout_s=0.5)
        self.assertEqual(ctx.exception.error_kind, "timeout")
        self.assertLess(time.monotonic() - start, 3.0)

    def test_progress_lines_noise_and_reply(self) -> None:
        self.use_script(_stub(self.tmp, """
            import json, sys
            sys.stdin.buffer.read()
            for k in range(3):
                sys.stderr.write(json.dumps({"atmos_event": "step", "step": k}) + "\\n")
            sys.stderr.write("a plain warning line\\n")
            sys.stderr.write('{"not": "an event"}\\n')
            print("library noise on stdout")
            print(json.dumps({"ok": True, "value": 7}))
        """))
        events: list[dict] = []
        reply = rw.run_relax_worker({"command": "probe"}, on_progress=events.append)
        self.assertEqual(reply["value"], 7)
        self.assertEqual([e["step"] for e in events], [0, 1, 2])

    def test_crash_without_reply_reports_stderr(self) -> None:
        self.use_script(_stub(self.tmp, "import sys\nsys.stdin.buffer.read()\nsys.stderr.write('boom happened\\n')\nsys.exit(3)\n"))
        with self.assertRaises(RelaxWorkerError) as ctx:
            rw.run_relax_worker({"command": "probe"})
        self.assertEqual(ctx.exception.error_kind, "worker_failed")
        self.assertIn("boom happened", str(ctx.exception))
        self.assertIn("code 3", str(ctx.exception))


class TestResolvePython(_TempDirCase):
    def test_defaults_to_the_current_interpreter(self) -> None:
        self.assertEqual(rw.resolve_worker_python(), sys.executable)
        self.assertEqual(rw.resolve_worker_python(sys.executable), sys.executable)

    def test_missing_or_broken_interpreter_is_bad_python(self) -> None:
        missing = self.tmp / "no_env" / "python.exe"
        with self.assertRaises(RelaxWorkerError) as ctx:
            rw.resolve_worker_python(missing)
        self.assertEqual(ctx.exception.error_kind, "bad_python")
        with self.assertRaises(RelaxWorkerError) as ctx:
            rw.run_quick_relax(_overlap(), backend="ase_emt", python_exe=missing)
        self.assertEqual(ctx.exception.error_kind, "bad_python")

        not_python = self.tmp / "not_python.txt"
        not_python.write_text("plain text", encoding="utf-8")
        with self.assertRaises(RelaxWorkerError) as ctx:
            rw.run_relax_worker({"command": "probe"}, python_exe=not_python)
        self.assertEqual(ctx.exception.error_kind, "bad_python")

    def test_environment_folder_resolves_to_its_interpreter(self) -> None:
        env = self.tmp / "env"
        exe = env / ("python.exe" if os.name == "nt" else "bin/python")
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"")
        self.assertEqual(Path(rw.resolve_worker_python(env)), exe)

    def test_frozen_build_searches_path_and_never_returns_itself(self) -> None:
        other = str(self.tmp / "python.exe")
        with mock.patch.object(sys, "frozen", True, create=True):
            with mock.patch.object(rw.shutil, "which", return_value=other):
                self.assertEqual(rw.resolve_worker_python(), other)
            with mock.patch.object(rw.shutil, "which", return_value=sys.executable):
                with self.assertRaises(RelaxWorkerError) as ctx:
                    rw.resolve_worker_python()
                self.assertEqual(ctx.exception.error_kind, "bad_python")
                with self.assertRaises(RelaxWorkerError) as ctx:
                    rw.resolve_worker_python(sys.executable)
                self.assertEqual(ctx.exception.error_kind, "bad_python")

    def test_frozen_worker_script_uses_meipass_and_child_env_strips_meipass(self) -> None:
        mei = self.tmp / "meipass"
        bundled = mei / "atmos_studio" / "core" / "relax_worker.py"
        bundled.parent.mkdir(parents=True)
        bundled.write_text("# bundled\n", encoding="utf-8")
        conda = self.tmp / "conda_env"
        (conda / "conda-meta").mkdir(parents=True)
        (conda / "Library" / "bin").mkdir(parents=True)
        py = conda / "python.exe"
        py.write_bytes(b"")
        with (
            mock.patch.object(sys, "frozen", True, create=True),
            mock.patch.object(sys, "_MEIPASS", str(mei), create=True),
            mock.patch.object(rw, "__file__", str(mei / "atmos_studio" / "core" / "relax_worker.pyc")),
            mock.patch.dict(os.environ, {"PATH": f"{mei}{os.pathsep}C:\\Windows", "PYTHONPATH": "stale"}),
        ):
            self.assertEqual(rw._worker_script(), bundled)
            env = rw._child_env(str(py))
            self.assertEqual(env["PYTHONUTF8"], "1")
            self.assertNotIn("PYTHONPATH", env)
            self.assertNotIn(str(mei), env["PATH"])
            if os.name == "nt":
                self.assertIn(str(conda / "Library" / "bin"), env["PATH"])

    def test_host_validation_and_sheared_declash_shifts(self) -> None:
        import numpy as np

        with mock.patch.object(rw, "run_relax_worker") as spy:
            with self.assertRaises(RelaxWorkerError) as ctx:
                rw.build_smiles_3d("", optimize="mmff94")
            self.assertEqual(ctx.exception.error_kind, "invalid_input")
            with self.assertRaises(RelaxWorkerError) as ctx:
                rw.build_smiles_3d("CCO", optimize="bad_opt")
            self.assertEqual(ctx.exception.error_kind, "invalid_input")
            spy.assert_not_called()

        # Tilted 2D slab & sheared 3D cell must stay compact (9 and 27 shifts, not thousands)
        tilted = rw._Frame(
            symbols=["Pt"],
            positions=np.zeros((1, 3)),
            uids=[0],
            cell=np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [40.0, 40.0, 1.0]]),
            pbc=(True, True, False),
            fixed_axes=np.zeros((1, 3), dtype=bool),
        )
        _, shifts_2d = rw._image_shifts(tilted, 3.0, np)
        self.assertEqual(len(shifts_2d), 9)
        sheared = rw._Frame(
            symbols=["Pt"],
            positions=np.zeros((1, 3)),
            uids=[0],
            cell=np.array([[4.0, 0.0, 0.0], [20.0, 4.0, 0.0], [0.0, 20.0, 4.0]]),
            pbc=(True, True, True),
            fixed_axes=np.zeros((1, 3), dtype=bool),
        )
        _, shifts_3d = rw._image_shifts(sheared, 3.0, np)
        self.assertEqual(len(shifts_3d), 27)


# ---- Packaging and import isolation ----


class TestIsolation(unittest.TestCase):
    def test_importing_the_worker_loads_no_heavy_packages(self) -> None:
        code = (
            "import sys\n"
            "import atmos_studio.core.relax_worker as rw\n"
            "assert 'declash' in rw.RELAX_BACKENDS\n"
            f"heavy = {HEAVY_PREFIXES!r}\n"
            "bad = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in heavy)]\n"
            "assert not bad, bad\n"
            "print('RELAX_CLEAN_OK')"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("RELAX_CLEAN_OK", proc.stdout)

    def test_worker_source_imports_only_the_stdlib_at_top_level(self) -> None:
        import ast

        tree = ast.parse(WORKER.read_text(encoding="utf-8"))
        names = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
        self.assertTrue(names <= set(sys.stdlib_module_names) | {"__future__"}, sorted(names - set(sys.stdlib_module_names)))

    def test_core_package_exposes_relax_names_lazily(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, atmos_studio.core as core\n"
                "assert 'atmos_studio.core.relax_worker' not in sys.modules\n"
                "assert core.run_quick_relax.__module__ == 'atmos_studio.core.relax_worker'\n"
                "assert set(core.__all__) >= {'RELAX_BACKENDS', 'RelaxWorkerError', 'build_smiles_3d', 'resolve_worker_python'}\n"
                "print('LAZY_RELAX_OK')",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("LAZY_RELAX_OK", proc.stdout)

    def test_frozen_bundle_ships_the_worker_script(self) -> None:
        from atmos_studio import cli

        entries = cli._standalone_add_data_entries(cli.package_dir(), cli.package_root(), sep="::")
        self.assertTrue(any(Path(src).name == "relax_worker.py" and dst == "atmos_studio/core" for src, dst in (e.split("::", 1) for e in entries)))


if __name__ == "__main__":
    unittest.main()
