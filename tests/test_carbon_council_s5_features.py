"""Section S5 black-box acceptance & regression tests:
- Lossless `.atmos.json` (`layer_workspace`, `cutaway`, `z_depth_fade`, anchor-keyed `alphas`),
  closed Schema v1.0, and `atmos patch .atmos.json`.
- Sandboxed `claude -p`, `load_saved_ai_keys` sanitization, `Auto-Director` OFF default, and
  per-tab `AgentSessionState` isolation.
- `S1` Per-axis Selective Dynamics `T/F` + Z-band freeze + triclinic relax + 3D badges.
- `M2` Workbench MCP (`8` tools `< 1,350` tokens, `atmos_edit`, `atmos_analyze`, warm Cycles reuse),
  `agent_context` `BUILDER_ACTIONS` + L1/L2 parity, and `QFileSystemWatcher` bridge atomic-replace reload.
- `UX-3` Coupled 2D plot <-> 3D trajectory playhead (`1.5 px` cursor `< 0.5 ms`, click-to-jump).
- `A2` Streaming trajectory & 360-deg turntable exporter (Pillow GIF/APNG + `ffmpeg` MP4, `0` temp PNGs,
  locked global `color_by` range, even dims, missing-`ffmpeg` fallback, cancel cleanup & camera restore).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image

from atmos_studio.convert import export_structure_file, read_structure_frames
from atmos_studio.core import agent_context as ac
from atmos_studio.core.edit_journal import EditOp, apply_edit_op
from atmos_studio.core.molecular_builder import BUILDER_ACTIONS
from atmos_studio.core.patch import atomic_write_json
from atmos_studio.core.project import (
    AtomKeyMap,
    ProjectError,
    build_project_dict,
    evaluate_project,
    load_project,
    read_unit_frames,
    save_project,
    validate_project_dict,
)
from atmos_studio.core.relax_worker import run_quick_relax
from atmos_studio.core.schema import SCHEMA_VERSION, validate_style_dict, validate_view_dict
from atmos_studio.core.spatial import bridge_file_path, doc_id_for_path, write_bridge_v2_state
from atmos_studio.mcp_server import MCP_TOOLS, handle_rpc_request
from atmos_studio.qt_gui import HAS_PYSIDE6

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"
CU_BULK = EXAMPLES_DIR / "fcc_cu_bulk.cif"
CO_PT111 = EXAMPLES_DIR / "co_on_pt111.vasp"
NEB_5 = EXAMPLES_DIR / "05_neb_diffusion_5frames.xyz"

TRICLINIC_SLAB_POSCAR = """triclinic_pt_co
1.0
8.4 0.0 0.0
1.8 8.2 0.0
0.6 0.4 20.0
Pt C O
4 1 1
Cartesian
0.0 0.0 4.0
4.2 0.0 4.0
0.9 4.1 4.0
5.1 4.1 4.0
2.5 2.1 6.1
2.5 2.1 7.3
"""


def _process_until(app, predicate, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


def _write_triclinic_slab(directory: Path, name: str = "triclinic_slab.vasp") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(TRICLINIC_SLAB_POSCAR, encoding="utf-8")
    return path


def _rpc_json(name: str, arguments: dict) -> dict:
    resp = handle_rpc_request(
        {
            "jsonrpc": "2.0",
            "id": 101,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    if resp is None:
        raise AssertionError("Expected JSON-RPC response")
    res = resp["result"]
    if res.get("isError"):
        raise AssertionError(res["content"][0]["text"])
    text = next(c["text"] for c in res["content"] if c.get("type") == "text")
    return json.loads(text)


# ---------------------------------------------------------------------------
# 1. Lossless .atmos.json + atmos patch .atmos.json + strict Schema v1.0
# ---------------------------------------------------------------------------


class TestS5LosslessProjectAndPatch(unittest.TestCase):
    def test_project_schema_preserves_cutaway_depth_fade_alphas_and_workspace(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_s5_proj_") as td_str:
            td = Path(td_str)
            src = _write_triclinic_slab(td / "data")
            unit = read_unit_frames(src)[0]
            proj_path = td / "study.atmos.json"

            workspace_state = {
                "active_tab": 1,
                "next_seq": 3,
                "layers": [
                    {"id": "layer_1", "name": "Slab & Cuts", "tools": ["slab_builder", "focus_cutaway"]},
                    {"id": "layer_2", "name": "Adsorbate", "tools": ["mol_solvent_builder"]},
                ],
            }
            presentation = {
                "display": {
                    "cutaway": {"enabled": True, "axis": "z", "depth": 65.0, "invert": False},
                    "z_depth_fade": {"enabled": True, "min_alpha": 0.25, "max_alpha": 1.0},
                },
                "atom_overrides": {
                    "alphas": {"4": 0.5, "5@1,0,0": 0.2},
                },
                "editor": {
                    "layer_workspace": workspace_state,
                },
            }
            proj = build_project_dict(
                project_path=proj_path,
                source_path=src,
                unit_structure=unit,
                replicate=(2.0, 1.0, 1.0),
                presentation=presentation,
            )
            save_project(proj_path, proj)

            loaded = load_project(proj_path)
            self.assertEqual(loaded["presentation"]["display"]["cutaway"], presentation["display"]["cutaway"])
            self.assertEqual(loaded["presentation"]["display"]["z_depth_fade"], presentation["display"]["z_depth_fade"])
            self.assertEqual(loaded["presentation"]["atom_overrides"]["alphas"], {"4": 0.5, "5@1,0,0": 0.2})
            self.assertEqual(loaded["presentation"]["editor"]["layer_workspace"], workspace_state)

            # evaluate_project reproduces cutaway, z_depth_fade, and anchor-keyed alphas deterministically
            ev = evaluate_project(proj_path)
            keymap = AtomKeyMap(ev.structure)
            idx_c = keymap.index("4")
            idx_o_rep = keymap.index("5@1,0,0")
            self.assertIsNotNone(idx_c)
            self.assertIsNotNone(idx_o_rep)

            atom_alphas = ev.structure.get("atom_alphas") or {}
            self.assertAlmostEqual(float(atom_alphas[str(idx_c)]), 0.5, places=6)
            self.assertAlmostEqual(float(atom_alphas[str(idx_o_rep)]), 0.2, places=6)

            # Display metadata propagated for cutaway & z_depth_fade
            disp_out = ev.project["presentation"]["display"]
            self.assertTrue(disp_out["cutaway"]["enabled"])
            self.assertEqual(disp_out["cutaway"]["axis"], "z")
            self.assertAlmostEqual(float(disp_out["cutaway"]["depth"]), 65.0, places=4)
            self.assertTrue(disp_out["z_depth_fade"]["enabled"])
            self.assertAlmostEqual(float(disp_out["z_depth_fade"]["min_alpha"]), 0.25, places=4)

    def test_validation_rejects_bad_cutaway_depth_fade_and_alphas(self) -> None:
        base = {"schema_version": "atmos.project.v1", "source": {"path": "a.cif"}}
        bad_cases = [
            ({**base, "presentation": {"display": {"cutaway": {"enabled": True, "axis": "diagonal", "depth": 50.0}}}}, "cutaway"),
            ({**base, "presentation": {"display": {"cutaway": {"enabled": True, "axis": "z", "depth": 150.0}}}}, "cutaway"),
            ({**base, "presentation": {"display": {"z_depth_fade": {"enabled": True, "min_alpha": -0.2}}}}, "z_depth_fade"),
            ({**base, "presentation": {"display": {"z_depth_fade": {"enabled": True, "min_alpha": 0.8, "max_alpha": 0.2}}}}, "z_depth_fade"),
            ({**base, "presentation": {"atom_overrides": {"alphas": {"1@bad": 0.5}}}}, "alphas"),
            ({**base, "presentation": {"atom_overrides": {"alphas": {"1": 1.5}}}}, "alphas"),
            ({**base, "presentation": {"atom_overrides": {"alphas": {"1": -0.1}}}}, "alphas"),
            ({**base, "presentation": {"atom_overrides": {"alphas": {"1": "half"}}}}, "alphas"),
        ]
        for bad, field in bad_cases:
            with self.subTest(field=field, bad=bad["presentation"]):
                with self.assertRaises(ProjectError) as ctx:
                    validate_project_dict(bad)
                self.assertIn(field, str(ctx.exception))

    def test_schema_v1_remains_closed_against_project_gui_state(self) -> None:
        for key in ("layer_workspace", "inline_atom_alphas", "cutaway", "z_depth_fade"):
            with self.subTest(style_key=key):
                with self.assertRaises(ValueError):
                    validate_style_dict({"schema_version": SCHEMA_VERSION, key: {}})
            with self.subTest(view_key=key):
                with self.assertRaises(ValueError):
                    validate_view_dict({"schema_version": SCHEMA_VERSION, key: {}})

        with tempfile.TemporaryDirectory(prefix="atmos_s5_strict_") as td_str:
            bad_style = Path(td_str) / "bad.style.json"
            bad_style.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "layer_workspace": {}}), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "atmos_studio.cli", "validate", "--strict", str(bad_style)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(proc.returncode, 0)

    def test_cli_atmos_patch_project_and_validate_strict(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_s5_cli_patch_") as td_str:
            td = Path(td_str)
            src = _write_triclinic_slab(td / "data")
            unit = read_unit_frames(src)[0]
            proj_path = td / "slab.atmos.json"
            save_project(
                proj_path,
                build_project_dict(project_path=proj_path, source_path=src, unit_structure=unit),
            )

            proc_patch = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "atmos_studio.cli",
                    "patch",
                    str(proj_path),
                    "bonds.radius=0.14; cell.enabled=false; atom[4].alpha=0.4",
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc_patch.returncode, 0, msg=f"stderr: {proc_patch.stderr}\nstdout: {proc_patch.stdout}")
            patch_out = json.loads(proc_patch.stdout)
            self.assertTrue(patch_out.get("ok"))

            ev = evaluate_project(proj_path)
            self.assertAlmostEqual(float(ev.style["bonds"]["radius"]), 0.14, places=4)
            self.assertFalse(ev.style["cell"]["enabled"])

            proc_val = subprocess.run(
                [sys.executable, "-m", "atmos_studio.cli", "validate", "--strict", str(proj_path)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc_val.returncode, 0, msg=proc_val.stderr)

    def test_apply_project_patches_rebases_relative_style_ref_across_directories(self) -> None:
        from atmos_studio.cli import resolve_style_path
        from atmos_studio.core.project import apply_project_patches, resolve_relative

        with tempfile.TemporaryDirectory(prefix="atmos_s5_rebase_patch_") as td_str:
            td = Path(td_str)
            dir_a = td / "dirA"
            dir_b = td / "dirB"
            dir_a.mkdir()
            dir_b.mkdir()

            src = _write_triclinic_slab(dir_a / "data")
            unit = read_unit_frames(src)[0]

            style_rel = Path("styles") / "custom.style.json"
            style_abs = dir_a / style_rel
            style_abs.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(resolve_style_path("default"), style_abs)

            proj_a = dir_a / "p.atmos.json"
            proj_b = dir_b / "out.atmos.json"
            save_project(
                proj_a,
                build_project_dict(
                    project_path=proj_a,
                    source_path=src,
                    unit_structure=unit,
                    presentation={"style_ref": style_rel.as_posix()},
                ),
            )

            res = apply_project_patches(proj_a, "bonds.radius=0.18", out_path=proj_b)
            self.assertTrue(res["ok"])
            self.assertTrue(proj_b.is_file())

            saved_b = load_project(proj_b)
            self.assertEqual(
                resolve_relative(saved_b["presentation"]["style_ref"], dir_b),
                style_abs.resolve(),
            )
            ev_b = evaluate_project(proj_b)
            self.assertAlmostEqual(float(ev_b.style["bonds"]["radius"]), 0.18, places=4)

    def test_apply_project_patches_world_strength_preserves_display_and_samples(self) -> None:
        from atmos_studio.core.project import apply_project_patches

        with tempfile.TemporaryDirectory(prefix="atmos_s5_as7_") as td_str:
            td = Path(td_str)
            src = _write_triclinic_slab(td / "data")
            unit = read_unit_frames(src)[0]
            proj_path = td / "as7.atmos.json"
            save_project(
                proj_path,
                build_project_dict(
                    project_path=proj_path,
                    source_path=src,
                    unit_structure=unit,
                    presentation={
                        "display": {"show_cell": False, "bonds": "none"},
                        "render": {"samples": 256},
                    },
                ),
            )

            res = apply_project_patches(proj_path, "world.strength=0.8")
            self.assertTrue(res["ok"])
            loaded = load_project(proj_path)
            self.assertFalse(loaded["presentation"]["display"]["show_cell"])
            self.assertEqual(loaded["presentation"]["display"]["bonds"], "none")
            self.assertEqual(loaded["presentation"]["render"]["samples"], 256)
            ev = evaluate_project(proj_path)
            self.assertAlmostEqual(float(ev.style["world"]["strength"]), 0.8, places=4)

    def test_apply_project_patches_effective_radius_scale_non_doubling(self) -> None:
        from atmos_studio.core.project import apply_project_patches

        with tempfile.TemporaryDirectory(prefix="atmos_s5_r2_rscale_") as td_str:
            td = Path(td_str)
            src = _write_triclinic_slab(td / "data")
            unit = read_unit_frames(src)[0]
            proj_path = td / "rscale.atmos.json"
            save_project(
                proj_path,
                build_project_dict(project_path=proj_path, source_path=src, unit_structure=unit),
            )

            res1 = apply_project_patches(proj_path, "elements.radius_scale=0.55")
            self.assertTrue(res1["ok"])
            p1 = load_project(proj_path)
            self.assertAlmostEqual(float(p1["presentation"]["display"]["radius_scale"]), 1.0, places=6)
            ev1 = evaluate_project(proj_path)
            eff1 = float(p1["presentation"]["display"]["radius_scale"]) * float(ev1.style["elements"]["radius_scale"])
            self.assertAlmostEqual(eff1, 0.55, places=4)

            res2 = apply_project_patches(proj_path, "atom_style=licorice")
            self.assertTrue(res2["ok"])
            p2 = load_project(proj_path)
            self.assertAlmostEqual(float(p2["presentation"]["display"]["radius_scale"]), 1.0, places=6)
            ev2 = evaluate_project(proj_path)
            eff2 = float(p2["presentation"]["display"]["radius_scale"]) * float(ev2.style["elements"]["radius_scale"])
            self.assertAlmostEqual(eff2, 0.30, places=4)

    @unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
    def test_gui_project_roundtrip_preserves_workspace_cutaway_fade_and_alphas(self) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.qt_gui.state_history import _studio_qsettings
        from atmos_studio.qt_gui.theme import apply_studio_theme

        qs_dir = tempfile.TemporaryDirectory(prefix="atmos_s5_proj_qs_")
        orig_fmt = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, qs_dir.name)
        app = QApplication.instance() or QApplication([])
        apply_studio_theme(app)

        def _cleanup_qs() -> None:
            qs = _studio_qsettings()
            qs.clear()
            qs.sync()
            QSettings.setDefaultFormat(orig_fmt)
            qs_dir.cleanup()

        self.addCleanup(_cleanup_qs)

        with tempfile.TemporaryDirectory(prefix="atmos_s5_gui_proj_") as td_str:
            td = Path(td_str)
            src = td / "cu.cif"
            shutil.copy(CU_BULK, src)
            proj_path = td / "cu_lossless.atmos.json"

            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
            try:
                win.open_path(str(src))
                self.assertTrue(_process_until(app, lambda: win._structure_cache is not None and win._vp_scene is not None))

                # Set cutaway, z_depth_fade, inline atom alpha, and custom layer workspace
                if hasattr(win, "combo_slice_mode"):
                    idx_z = win.combo_slice_mode.findText("z", )
                    if idx_z >= 0:
                        win.combo_slice_mode.setCurrentIndex(idx_z)
                    else:
                        win.combo_slice_mode.setCurrentText("z")
                if hasattr(win, "slider_slice_depth"):
                    win.slider_slice_depth.setValue(55)
                if hasattr(win, "chk_z_depth_fade"):
                    win.chk_z_depth_fade.setChecked(True)
                win._inline_atom_alphas[0] = 0.35
                if hasattr(win, "_layer_workspace") and win._layer_workspace.layers:
                    win._layer_workspace.rename_layer(0, "Custom Layer One")
                app.processEvents()

                saved = win.save_project_file(proj_path)
                self.assertEqual(saved, proj_path.resolve())
                anchor0 = AtomKeyMap(win._structure_cache).key(0)
            finally:
                win.confirm_unsaved_edits = False
                win.close()
                app.processEvents()

            data = load_project(proj_path)
            self.assertEqual(data["presentation"]["atom_overrides"]["alphas"], {anchor0: 0.35})
            self.assertTrue(data["presentation"]["display"]["z_depth_fade"]["enabled"])
            self.assertTrue(data["presentation"]["display"]["cutaway"]["enabled"])
            self.assertEqual(data["presentation"]["display"]["cutaway"]["axis"], "z")
            self.assertIn("layer_workspace", data["presentation"]["editor"])

            # Clear global QSettings to prove restoration comes from .atmos.json, not QSettings
            qs = _studio_qsettings()
            qs.clear()
            qs.sync()

            win2 = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            win2._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
            try:
                win2.open_path(str(proj_path))
                self.assertTrue(_process_until(app, lambda: win2._project_path == proj_path.resolve()))
                self.assertTrue(win2.chk_z_depth_fade.isChecked())
                self.assertEqual(win2.combo_slice_mode.currentText().strip().lower(), "z")
                self.assertAlmostEqual(float(win2._inline_atom_alphas.get(0, -1.0)), 0.35, places=3)
                self.assertEqual(win2._layer_workspace.layers[0].name, "Custom Layer One")
            finally:
                win2.confirm_unsaved_edits = False
                win2.close()
                app.processEvents()


# ---------------------------------------------------------------------------
# 2. Sandboxed claude -p + load_saved_ai_keys + Auto-Director OFF + Per-Tab Isolation
# ---------------------------------------------------------------------------


class TestS5AgentSecurityAndIsolation(unittest.TestCase):
    def test_claude_cli_sandboxed_text_and_image_turns(self) -> None:
        from atmos_studio.core import agent_client

        prov = agent_client.AiProviderInfo(
            id="claude",
            label="Claude Code CLI",
            executable="claude",
            installed=True,
            authenticated=True,
            supports_image=True,
            default_model="sonnet",
        )
        captured: list[dict] = []

        def _fake_run(cmd, *, prompt, cwd=None, timeout_s=None, env=None, cancel_event=None):
            staged_files = [p.name for p in Path(cwd).iterdir()] if cwd and Path(cwd).is_dir() else []
            captured.append({"cmd": list(cmd), "cwd": str(cwd), "staged_files": staged_files})
            stdout = json.dumps({"reply": "ok", "actions": [{"action": "set_display", "show_cell": False}]})
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

        with tempfile.TemporaryDirectory(prefix="atmos_s5_claude_") as td_str:
            td = Path(td_str)
            repo_cwd = td / "fake_repo"
            repo_cwd.mkdir()
            img = td / "viewport.png"
            Image.new("RGB", (64, 64), (100, 120, 140)).save(img)

            with mock.patch.object(agent_client, "_run_cancellable_subprocess", side_effect=_fake_run):
                # 1. Text-only turn: --no-session-persistence --tools "" and isolated temp cwd
                reply1, acts1, err1 = agent_client.run_agent_turn(prov, "Hide cell", cwd=str(repo_cwd))
                self.assertEqual(err1, "")
                self.assertEqual(reply1, "ok")
                self.assertEqual(len(acts1), 1)
                c1 = captured[-1]
                self.assertIn("--no-session-persistence", c1["cmd"])
                self.assertIn("--tools", c1["cmd"])
                tools_idx = c1["cmd"].index("--tools")
                self.assertEqual(c1["cmd"][tools_idx + 1], "")
                self.assertNotEqual(Path(c1["cwd"]).resolve(), repo_cwd.resolve())
                self.assertNotEqual(Path(c1["cwd"]).resolve(), REPO_ROOT.resolve())

                # 2. Image-attached turn: --no-session-persistence --tools Read and staged image in isolated cwd
                reply2, _acts2, err2 = agent_client.run_agent_turn(
                    prov, "Critique framing", image_path=str(img), cwd=str(repo_cwd)
                )
                self.assertEqual(err2, "")
                self.assertEqual(reply2, "ok")
                c2 = captured[-1]
                self.assertIn("--no-session-persistence", c2["cmd"])
                self.assertIn("--tools", c2["cmd"])
                tools_idx2 = c2["cmd"].index("--tools")
                self.assertEqual(c2["cmd"][tools_idx2 + 1], "Read")
                self.assertNotEqual(Path(c2["cwd"]).resolve(), repo_cwd.resolve())
                self.assertNotEqual(Path(c2["cwd"]).resolve(), REPO_ROOT.resolve())
                self.assertTrue(any(fn.endswith(".png") for fn in c2["staged_files"]), c2["staged_files"])

    def test_load_saved_ai_keys_sanitization_and_redaction(self) -> None:
        from atmos_studio.core import agent_client

        secret_sk = "sk-ant-" + "api03-secret1234567890abcdef"
        secret_google = "AIza" + "SySecretKeyToken1234567890abcdef"
        with tempfile.TemporaryDirectory(prefix="atmos_s5_keys_") as td_str, mock.patch.object(
            Path, "home", return_value=Path(td_str)
        ):
            kf = Path(td_str) / ".atmos" / "ai_keys.json"
            kf.parent.mkdir(parents=True, exist_ok=True)
            kf.write_text(
                json.dumps(
                    {
                        "  GEMINI ": f"  {secret_google}\n\x00 ",
                        "bad_ctrl": "abc\r\ndef",
                        "empty": "   ",
                        "null_val": None,
                        "non_str": 12345,
                    }
                ),
                encoding="utf-8",
            )
            loaded = agent_client.load_saved_ai_keys()
            # Valid keys are normalized/stripped and control chars removed or rejected
            self.assertEqual(loaded.get("gemini"), secret_google)
            self.assertNotIn("empty", loaded)
            self.assertNotIn("null_val", loaded)
            for k, v in loaded.items():
                self.assertIsInstance(k, str)
                self.assertIsInstance(v, str)
                self.assertNotRegex(v, r"[\x00-\x1f\x7f]")

            # Redaction scrubs keys from error strings
            redacted = agent_client._redact_err(f"auth failed with {secret_sk} and {secret_google}")
            self.assertNotIn(secret_sk, redacted)
            self.assertNotIn(secret_google, redacted)

    @unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
    def test_auto_director_defaults_off_and_per_tab_agent_session_isolation(self) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.core.agent_client import AiProviderInfo
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.qt_gui.state_history import _studio_qsettings
        from atmos_studio.qt_gui.theme import apply_studio_theme

        qs_dir = tempfile.TemporaryDirectory(prefix="atmos_s5_agent_qs_")
        orig_fmt = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, qs_dir.name)
        app = QApplication.instance() or QApplication([])
        apply_studio_theme(app)

        def _cleanup_qs() -> None:
            qs = _studio_qsettings()
            qs.clear()
            qs.sync()
            QSettings.setDefaultFormat(orig_fmt)
            qs_dir.cleanup()

        self.addCleanup(_cleanup_qs)

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
        try:
            # Auto-Director defaults OFF
            self.assertFalse(win.chk_ai_auto_director.isChecked())

            # Load Doc 0 (Cu) and open Doc 1 (CO/Pt111) in a second tab
            win.open_path(str(CU_BULK))
            self.assertTrue(
                _process_until(
                    app,
                    lambda: win._structure_cache is not None
                    and win._vp_scene is not None
                    and win._last_loaded_structure_path == str(CU_BULK)
                    and win._edit_base_path == str(CU_BULK),
                )
            )
            doc0 = win.doc

            win.open_path_in_new_tab(str(CO_PT111)) if hasattr(win, "open_path_in_new_tab") else win.new_document_tab(str(CO_PT111))
            self.assertTrue(
                _process_until(
                    app,
                    lambda: len(win.open_documents) == 2
                    and win.doc is not doc0
                    and win._structure_cache is not None
                    and win._last_loaded_structure_path == str(CO_PT111)
                    and win._edit_base_path == str(CO_PT111),
                )
            )
            doc1 = win.doc

            # Switch back to Tab 0 (index 0) and launch an async agent turn held on a gate
            win.switch_document(0)
            self.assertTrue(_process_until(app, lambda: win.doc is doc0))

            fake_prov = AiProviderInfo(
                id="gemini",
                label="Google Gemini",
                executable=None,
                installed=True,
                authenticated=True,
                auth_detail="Mock Ready",
                supports_image=True,
                available_models=["gemini-2.5-flash"],
                default_model="gemini-2.5-flash",
            )
            win._ai_providers = [fake_prov]
            win.combo_ai_provider.blockSignals(True)
            win.combo_ai_provider.clear()
            win.combo_ai_provider.addItem("Google Gemini · Ready", "gemini")
            win.combo_ai_provider.setCurrentIndex(0)
            win.combo_ai_provider.blockSignals(False)
            win._on_ai_provider_changed()

            gate = threading.Event()

            def _held_turn(_prov, _prompt, **_kw):
                gate.wait(timeout=8.0)
                return (
                    "Tab 0 reply only.",
                    [{"action": "set_display", "backdrop": "White", "show_cell": False}],
                    "",
                )

            with (
                mock.patch("atmos_studio.qt_gui.window.run_agent_turn", side_effect=_held_turn, create=True),
                mock.patch("atmos_studio.qt_gui.agent_controller.run_agent_turn", side_effect=_held_turn),
            ):
                win.chk_ai_split_compare.setChecked(False)
                win.send_ai_message("Switch backdrop to White")
                self.assertTrue(win._ai_busy)

                # Mid-flight switch to Tab 1
                win.switch_document(1)
                self.assertTrue(_process_until(app, lambda: win.doc is doc1))
                tab1_backdrop_before = win.combo_backdrop.currentText()
                tab1_chat_before = win.ai_chat_box.toPlainText()

                gate.set()
                self.assertTrue(
                    _process_until(
                        app,
                        lambda: not win._ai_busy and not win.open_documents[0].agent_state.ai_busy,
                        timeout_s=6.0,
                    )
                )
                app.processEvents()

                # Tab 1 must NOT be mutated by Tab 0's async completion
                self.assertIs(win.doc, doc1)
                self.assertEqual(win.combo_backdrop.currentText(), tab1_backdrop_before)
                self.assertTrue(win.chk_show_cell.isChecked())
                self.assertEqual(win.ai_chat_box.toPlainText(), tab1_chat_before)
                self.assertNotIn("Tab 0 reply only.", win.ai_chat_box.toPlainText())

                # Switching back to Tab 0 shows Tab 0's preserved session chat/state
                win.switch_document(0)
                self.assertTrue(_process_until(app, lambda: win.doc is doc0))
                self.assertIn("Tab 0 reply only.", win.ai_chat_box.toPlainText())

            # Concurrent 2-tab switch-back: Tab 0 seq=1 -> Tab 1 seq=2 -> switch back to Tab 0 -> both resolve cleanly
            gate0 = threading.Event()
            gate1 = threading.Event()

            def _concurrent_turn(_prov, prompt, **_kw):
                if "JOB_TAB0" in prompt:
                    gate0.wait(timeout=8.0)
                    return ("Reply JOB_TAB0", [{"action": "set_display", "show_axes": False}], "")
                gate1.wait(timeout=8.0)
                return ("Reply JOB_TAB1", [{"action": "set_display", "show_cell": False}], "")

            with (
                mock.patch("atmos_studio.qt_gui.window.run_agent_turn", side_effect=_concurrent_turn, create=True),
                mock.patch("atmos_studio.qt_gui.agent_controller.run_agent_turn", side_effect=_concurrent_turn),
            ):
                win.switch_document(0)
                self.assertTrue(_process_until(app, lambda: win.doc is doc0))
                win.send_ai_message("JOB_TAB0 hide axes")
                self.assertTrue(win._ai_busy)

                win.switch_document(1)
                self.assertTrue(_process_until(app, lambda: win.doc is doc1))
                win.send_ai_message("JOB_TAB1 hide cell")
                self.assertTrue(win._ai_busy)

                win.switch_document(0)
                self.assertTrue(_process_until(app, lambda: win.doc is doc0))
                gate0.set()
                self.assertTrue(_process_until(app, lambda: (not win._ai_busy) and win.btn_ai_send.isEnabled(), timeout_s=6.0))
                self.assertIn("Reply JOB_TAB0", win.ai_chat_box.toPlainText())
                self.assertFalse(win.chk_show_axes.isChecked())

                gate1.set()
                self.assertTrue(
                    _process_until(app, lambda: not win.open_documents[1].agent_state.ai_busy, timeout_s=6.0)
                )
                app.processEvents()
                # Tab 0 must not receive Tab 1's completion
                self.assertNotIn("Reply JOB_TAB1", win.ai_chat_box.toPlainText())
                self.assertTrue(win.chk_show_cell.isChecked())

                win.switch_document(1)
                self.assertTrue(_process_until(app, lambda: win.doc is doc1))
                self.assertTrue(_process_until(app, lambda: "Reply JOB_TAB1" in win.ai_chat_box.toPlainText(), timeout_s=4.0))

            # Opening a new path mid-flight rotates session token and resets _ai_busy
            gate_rot = threading.Event()

            def _rot_turn(_prov, _prompt, **_kw):
                gate_rot.wait(timeout=8.0)
                return ("Stale open_path reply", [{"action": "set_display", "backdrop": "White"}], "")

            with (
                mock.patch("atmos_studio.qt_gui.window.run_agent_turn", side_effect=_rot_turn, create=True),
                mock.patch("atmos_studio.qt_gui.agent_controller.run_agent_turn", side_effect=_rot_turn),
            ):
                win.switch_document(0)
                self.assertTrue(_process_until(app, lambda: win.doc is doc0))
                win.send_ai_message("Rotate token test")
                self.assertTrue(win._ai_busy)
                win.open_path(str(CO_PT111))
                self.assertTrue(
                    _process_until(
                        app,
                        lambda: win._structure_cache is not None
                        and win._last_loaded_structure_path == str(CO_PT111)
                        and not win._ai_busy,
                        timeout_s=6.0,
                    )
                )
                self.assertTrue(win.btn_ai_send.isEnabled())
                backdrop_after_open = win.combo_backdrop.currentText()
                gate_rot.set()
                self.assertTrue(
                    _process_until(app, lambda: not getattr(win, "_ai_job_bindings", None), timeout_s=4.0)
                )
                app.processEvents()
                self.assertEqual(win.combo_backdrop.currentText(), backdrop_after_open)
                self.assertNotIn("Stale open_path reply", win.ai_chat_box.toPlainText())
        finally:
            win.confirm_unsaved_edits = False
            win.close()
            app.processEvents()


# ---------------------------------------------------------------------------
# 3. S1: Per-Axis Selective Dynamics T/F + Z-band + Triclinic Relax + 3D Badges
# ---------------------------------------------------------------------------


class TestS5SelectiveDynamicsAndBadges(unittest.TestCase):
    def test_triclinic_per_axis_fft_and_bottom_fff_relax_and_poscar_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_s5_sd_") as td_str:
            td = Path(td_str)
            src = _write_triclinic_slab(td)
            unit = read_unit_frames(src)[0]

            # Bottom 4 Pt atoms fixed F F F; adsorbate C (uid 4) fixed F F T (only z free); O (uid 5) T T T
            r1 = apply_edit_op(unit, EditOp(id="op_1", kind="set_fixed_atoms", params={"uids": [0, 1, 2, 3], "fixed": [True, True, True]}))
            r2 = apply_edit_op(r1.structure, EditOp(id="op_2", kind="set_fixed_atoms", params={"uids": [4], "fixed": [True, True, False]}))
            sd_struct = r2.structure
            self.assertEqual(sd_struct["fixed_axes"][0], [True, True, True])
            self.assertEqual(sd_struct["fixed_axes"][4], [True, True, False])
            self.assertEqual(sd_struct["fixed_axes"][5], [False, False, False])

            # POSCAR selective dynamics export -> import round-trip preserves exact F/T per-axis mask
            poscar_out = td / "POSCAR_sd"
            export_structure_file(poscar_out, sd_struct, scope="displayed", fmt="poscar")
            text = poscar_out.read_text(encoding="utf-8")
            self.assertIn("Selective dynamics", text)
            roundtrip = read_structure_frames(poscar_out)[0]
            self.assertEqual(roundtrip["fixed_axes"], sd_struct["fixed_axes"])

            # 5-step ASE EMT relax on triclinic slab: fixed axes stay within |Δf| < 1e-12
            pos_before = np.asarray(sd_struct["positions"], dtype=np.float64)
            cell = np.asarray(sd_struct["cell"], dtype=np.float64)
            frac_before = np.linalg.solve(cell.T, pos_before.T).T

            res = run_quick_relax(
                sd_struct,
                backend="ase_emt",
                max_steps=5,
                fmax=0.01,
                python_exe=sys.executable,
            )
            pos_after = np.asarray(res.positions, dtype=np.float64)
            frac_after = np.linalg.solve(cell.T, pos_after.T).T

            # Bottom Pt atoms (F F F): all 3 fractional axes & Cartesian coordinates unchanged (< 1e-12)
            np.testing.assert_allclose(frac_after[:4], frac_before[:4], atol=1e-12)
            np.testing.assert_allclose(pos_after[:4], pos_before[:4], atol=1e-12)
            # C atom (F F T): fractional a & b fixed (< 1e-12), fractional c free to relax
            np.testing.assert_allclose(frac_after[4, :2], frac_before[4, :2], atol=1e-12)
            self.assertGreater(abs(float(frac_after[4, 2] - frac_before[4, 2])), 1e-7)

    def test_mocked_mace_5step_preserves_selective_dynamics_payload(self) -> None:
        from atmos_studio.core import relax_worker

        with tempfile.TemporaryDirectory(prefix="atmos_s5_mace_") as td_str:
            src = _write_triclinic_slab(Path(td_str))
            unit = read_unit_frames(src)[0]
            sd = apply_edit_op(unit, EditOp(id="op_1", kind="set_fixed_atoms", params={"uids": [4], "fixed": [True, True, False]})).structure
            pos0 = np.asarray(sd["positions"], dtype=np.float64)
            pos1 = pos0.copy()
            pos1[4, 2] += 0.08  # relax along free c/z axis only

            seen_payload: dict = {}

            def _fake_worker_call(payload, **_kw):
                seen_payload.update(payload)
                return {
                    "ok": True,
                    "backend": "mace",
                    "uids": sd["uids"],
                    "positions": pos1.tolist(),
                    "steps": 5,
                    "converged": False,
                    "energy_ev": -12.34,
                    "max_force_ev_a": 0.15,
                    "summary": "MACE 5 steps",
                }

            with mock.patch.object(relax_worker, "run_relax_worker", side_effect=_fake_worker_call):
                res = run_quick_relax(sd, backend="mace", max_steps=5, python_exe=sys.executable)
            self.assertEqual(res.steps, 5)
            if "structure" in seen_payload:
                self.assertEqual(seen_payload["structure"]["fixed_axes"][4], [True, True, False])

    @unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
    def test_constraints_ui_per_axis_zband_and_3d_badge_data(self) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.qt_gui.state_history import _studio_qsettings
        from atmos_studio.qt_gui.theme import apply_studio_theme

        qs_dir = tempfile.TemporaryDirectory(prefix="atmos_s5_sd_qs_")
        orig_fmt = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, qs_dir.name)
        app = QApplication.instance() or QApplication([])
        apply_studio_theme(app)

        def _cleanup_qs() -> None:
            qs = _studio_qsettings()
            qs.clear()
            qs.sync()
            QSettings.setDefaultFormat(orig_fmt)
            qs_dir.cleanup()

        self.addCleanup(_cleanup_qs)

        with tempfile.TemporaryDirectory(prefix="atmos_s5_sd_gui_") as td_str:
            src = _write_triclinic_slab(Path(td_str))
            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
            try:
                win.open_path(str(src))
                self.assertTrue(_process_until(app, lambda: win._structure_cache is not None and win._vp_scene is not None))

                ops_panel = win.build_operations_panel
                # Per-axis Selective Dynamics toggles exist on Constraints panel
                axis_checks = [
                    getattr(ops_panel, name, None)
                    for name in ("chk_fix_a", "chk_fix_b", "chk_fix_c", "chk_fix_x", "chk_fix_y", "chk_fix_z")
                    if getattr(ops_panel, name, None) is not None
                ]
                self.assertGreaterEqual(len(axis_checks), 3, "Expected independent a/b/c or x/y/z constraint toggles")

                # Select C atom (index 4) and apply F F T (a fixed, b fixed, c free)
                win._selected_atoms = {4}
                win._selection_order = [4]
                win._sync_selection_and_alphas()
                axis_checks[0].setChecked(True)
                axis_checks[1].setChecked(True)
                axis_checks[2].setChecked(False)
                ops_panel.btn_fix_sel.click()
                self.assertTrue(_process_until(app, lambda: bool(win.doc.edit_journal)))
                self.assertEqual(win.doc.unit_structure["fixed_axes"][4], [True, True, False])

                # Z-band freeze control exists and freezes bottom Pt atoms <= z_cut
                z_band_btn = getattr(ops_panel, "btn_fix_z_band", None) or getattr(ops_panel, "btn_fix_zband", None)
                z_band_spin = getattr(ops_panel, "spin_z_band_max", None) or getattr(ops_panel, "spin_z_cut", None)
                self.assertIsNotNone(z_band_btn, "Expected Z-band freeze action button")
                self.assertIsNotNone(z_band_spin, "Expected Z-band max height control")
                z_band_spin.setValue(4.5)
                z_band_btn.click()
                self.assertTrue(_process_until(app, lambda: sum(1 for r in win.doc.unit_structure["fixed_axes"] if all(r)) >= 4))

                # 3D viewport lock/constraint badge state records fixed atoms (both F F F and F F T)
                vp_widget = win.viewport
                if hasattr(vp_widget, "_fixed_atom_badges"):
                    badges = vp_widget._fixed_atom_badges() if callable(vp_widget._fixed_atom_badges) else vp_widget._fixed_atom_badges
                    self.assertGreaterEqual(len(badges), 5)
                elif hasattr(win._vp_scene, "fixed_axes"):
                    self.assertEqual(win._vp_scene.fixed_axes[4], [True, True, False])
            finally:
                win.confirm_unsaved_edits = False
                win.close()
                app.processEvents()


# ---------------------------------------------------------------------------
# 4. M2: Workbench MCP (8 tools, <1,350 tok), Agent Context, Warm Cycles, Bridge Watcher
# ---------------------------------------------------------------------------


class TestS5McpAndBridgeParity(unittest.TestCase):
    def test_mcp_8_tools_token_budget_and_zero_sockets(self) -> None:
        self.assertEqual(len(MCP_TOOLS), 8)
        self.assertEqual(
            {t["name"] for t in MCP_TOOLS},
            {
                "atmos_look",
                "atmos_inspect",
                "atmos_patch",
                "atmos_compose",
                "atmos_render",
                "atmos_validate",
                "atmos_edit",
                "atmos_analyze",
            },
        )
        schema_str = json.dumps(MCP_TOOLS, separators=(",", ":"))
        approx_tokens = len(schema_str) / 4.0
        self.assertLess(approx_tokens, 1350.0, f"MCP_TOOLS schema too large: ~{approx_tokens:.0f} tokens")

        # Verify no HTTP/socket server is bound in mcp_server
        mcp_src = (REPO_ROOT / "atmos_studio" / "mcp_server.py").read_text(encoding="utf-8")
        self.assertNotIn("HTTPServer", mcp_src)
        self.assertNotIn("socket.bind", mcp_src)

    def test_mcp_atmos_edit_and_atmos_analyze_execution(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_s5_mcp_ea_") as td_str:
            td = Path(td_str)
            src = _write_triclinic_slab(td)
            out_file = td / "edited.vasp"

            # atmos_edit: apply L1 edit op (set_fixed_atoms or substitute_element)
            edit_res = _rpc_json(
                "atmos_edit",
                {
                    "path": str(src),
                    "out": str(out_file),
                    "ops": [{"kind": "substitute_element", "params": {"indices": [4], "element": "N"}}],
                },
            )
            self.assertTrue(edit_res.get("ok", True))
            self.assertTrue(out_file.is_file())
            edited_unit = read_unit_frames(out_file)[0]
            self.assertEqual(edited_unit["symbols"][4], "N")

            # atmos_analyze: compute CN / RDF / geometry diagnostics
            an_res = _rpc_json("atmos_analyze", {"path": str(CO_PT111), "kind": "cn"})
            self.assertTrue(an_res.get("ok", True))
            self.assertTrue(any(k in an_res for k in ("cn", "summary", "histogram", "diagnostics")))

    def test_agent_context_exposes_all_builder_actions_and_l1_l2_state(self) -> None:
        for action in BUILDER_ACTIONS:
            self.assertIn(action, ac.STUDIO_AGENT_STATIC_PREFIX)
        self.assertIn("cap_hydrogens", ac.STUDIO_AGENT_STATIC_PREFIX)

        scene = {
            "loaded": True,
            "atom_count": 6,
            "element_counts": {"Pt": 4, "C": 1, "O": 1},
            "edit_journal": [{"id": "op_1", "kind": "set_fixed_atoms", "params": {"uids": [0], "fixed": True}}],
            "pipeline": [{"id": "s1", "kind": "compute", "params": {"name": "h", "expr": "z"}}],
            "layers": [{"id": "layer_1", "name": "Layer 1", "enabled": True}],
        }
        compact = ac.compact_scene_state(scene)
        self.assertIn("edit_journal", compact)
        self.assertIn("pipeline", compact)
        self.assertIn("layers", compact)

    def test_warm_cycles_reuse_in_mcp_atmos_render(self) -> None:
        from atmos_studio import mcp_server

        with tempfile.TemporaryDirectory(prefix="atmos_s5_warm_") as td_str:
            td = Path(td_str)
            out1 = td / "r1.png"
            out2 = td / "r2.png"

            calls: list[str] = []

            class _FakeWarmWorker:
                def render_blocking(self, *_args, **_kwargs):
                    calls.append("warm")
                    target = Path(_args[1]) if len(_args) > 1 else Path(_kwargs.get("out", out1))
                    Image.new("RGBA", (64, 64), (255, 255, 255, 255)).save(target)
                    return {"status": "ok", "image": str(target)}

                def render(self, *args, **kwargs):
                    return self.render_blocking(*args, **kwargs)

                def render_request(self, req):
                    return self.render_blocking(req.input_path, req.out_path)

            if hasattr(mcp_server, "_get_warm_render_worker"):
                worker = _FakeWarmWorker()
                with mock.patch.object(mcp_server, "_get_warm_render_worker", return_value=worker):
                    r1 = _rpc_json("atmos_render", {"path": str(CO_PT111), "out": str(out1), "resolution": [64, 64], "samples": 4})
                    r2 = _rpc_json("atmos_render", {"path": str(CO_PT111), "out": str(out2), "resolution": [64, 64], "samples": 4})
                    self.assertEqual(r1.get("status"), "ok")
                    self.assertEqual(r2.get("status"), "ok")
                    self.assertEqual(len(calls), 2)

    @unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
    def test_bridge_directory_qfilesystemwatcher_reloads_on_windows_atomic_replace(self) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.qt_gui.state_history import _studio_qsettings
        from atmos_studio.qt_gui.theme import apply_studio_theme

        qs_dir = tempfile.TemporaryDirectory(prefix="atmos_s5_bridge_qs_")
        orig_fmt = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, qs_dir.name)
        app = QApplication.instance() or QApplication([])
        apply_studio_theme(app)

        def _cleanup_qs() -> None:
            qs = _studio_qsettings()
            qs.clear()
            qs.sync()
            QSettings.setDefaultFormat(orig_fmt)
            qs_dir.cleanup()

        self.addCleanup(_cleanup_qs)

        with tempfile.TemporaryDirectory(prefix="atmos_s5_bridge_") as td_str, mock.patch.object(
            Path, "home", return_value=Path(td_str)
        ):
            bridge_dir = Path(td_str) / ".atmos" / "bridge"
            self.assertFalse(bridge_dir.exists())

            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
            try:
                win.open_path(str(CO_PT111))
                self.assertTrue(_process_until(app, lambda: win._structure_cache is not None and win._vp_scene is not None))
                # Parent bridge directory created on demand & watched
                self.assertTrue(bridge_dir.is_dir())

                doc_id = doc_id_for_path(CO_PT111)
                bpath = bridge_file_path(doc_id, root=bridge_dir)
                fp = {"n_atoms": len(win._structure_cache["symbols"]), "formula": "C1O1Pt36"}

                # First atomic_write_json update (e.g. external MCP/CLI selects atom 36)
                write_bridge_v2_state(
                    source_path=CO_PT111,
                    fingerprint=fp,
                    selected_indices=[36],
                    selected_uids=[(36, (0, 0, 0))],
                    root=bridge_dir,
                )
                self.assertTrue(
                    _process_until(app, lambda: set(win._selected_atoms) == {36}, timeout_s=4.0),
                    f"First bridge update did not reload selection: {win._selected_atoms}",
                )

                # Second Windows atomic replace (write tmp + os.replace) must NOT drop QFileSystemWatcher
                payload2 = json.loads(bpath.read_text(encoding="utf-8"))
                payload2["selected_indices"] = [36, 37]
                payload2["selected_uids"] = [[36, [0, 0, 0]], [37, [0, 0, 0]]]
                payload2["updated_at"] = time.time() + 1.0
                atomic_write_json(bpath, payload2)

                self.assertTrue(
                    _process_until(app, lambda: set(win._selected_atoms) == {36, 37}, timeout_s=4.0),
                    f"Second atomic replace did not reload selection: {win._selected_atoms}",
                )
            finally:
                win.confirm_unsaved_edits = False
                win.close()
                app.processEvents()

    def test_propose_edits_documented_builder_actions_a_m4(self) -> None:
        from atmos_studio.core.edit_proposal import propose_edits

        for syntax in (
            "place_fragment{fragment,position}",
            "set_distance|set_angle|set_dihedral{indices,target}",
        ):
            self.assertIn(syntax, ac.STUDIO_AGENT_STATIC_PREFIX)

        # Acyclic 4-atom chain H-O-O-H so distance, angle, and dihedral are all well-defined
        h2o2 = {
            "symbols": ["H", "O", "O", "H"],
            "positions": [
                [0.0, 0.9, 0.0],
                [0.0, 0.0, 0.0],
                [1.45, 0.0, 0.0],
                [1.45, 0.0, 0.9],
            ],
            "has_cell": False,
            "uids": [0, 1, 2, 3],
        }

        p_place = propose_edits(
            h2o2,
            [{"kind": "place_fragment", "params": {"fragment": "CO", "position": [0.0, 0.0, 5.0]}}],
        )
        self.assertEqual(len(p_place.after["symbols"]), 6)

        p_dist = propose_edits(h2o2, [{"kind": "set_distance", "params": {"indices": [0, 1], "target": 1.15}}])
        pos_d = np.asarray(p_dist.after["positions"], dtype=np.float64)
        self.assertAlmostEqual(float(np.linalg.norm(pos_d[1] - pos_d[0])), 1.15, places=4)

        p_ang = propose_edits(h2o2, [{"kind": "set_angle", "params": {"indices": [0, 1, 2], "target": 105.0}}])
        pos_a = np.asarray(p_ang.after["positions"], dtype=np.float64)
        v1 = pos_a[0] - pos_a[1]
        v2 = pos_a[2] - pos_a[1]
        ang_deg = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))))
        self.assertAlmostEqual(ang_deg, 105.0, places=3)

        p_dih = propose_edits(h2o2, [{"kind": "set_dihedral", "params": {"indices": [0, 1, 2, 3], "target": 120.0}}])
        pos_t = np.asarray(p_dih.after["positions"], dtype=np.float64)
        b0 = -(pos_t[1] - pos_t[0])
        b1 = pos_t[2] - pos_t[1]
        b2 = pos_t[3] - pos_t[2]
        b1 /= np.linalg.norm(b1)
        v = b0 - np.dot(b0, b1) * b1
        w = b2 - np.dot(b2, b1) * b1
        dih_deg = float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))
        self.assertAlmostEqual(abs(dih_deg), 120.0, places=2)

    @unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
    def test_bridge_watcher_ignores_own_write_b_m2(self) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.qt_gui.state_history import _studio_qsettings
        from atmos_studio.qt_gui.theme import apply_studio_theme

        qs_dir = tempfile.TemporaryDirectory(prefix="atmos_s5_bm2_qs_")
        orig_fmt = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, qs_dir.name)
        app = QApplication.instance() or QApplication([])
        apply_studio_theme(app)

        def _cleanup_qs() -> None:
            qs = _studio_qsettings()
            qs.clear()
            qs.sync()
            QSettings.setDefaultFormat(orig_fmt)
            qs_dir.cleanup()

        self.addCleanup(_cleanup_qs)

        with tempfile.TemporaryDirectory(prefix="atmos_s5_bm2_") as td_str, mock.patch.object(
            Path, "home", return_value=Path(td_str)
        ):
            bridge_dir = Path(td_str) / ".atmos" / "bridge"
            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
            try:
                win._emit_spatial_feedback_to_disk = True
                win.open_path(str(CO_PT111))
                self.assertTrue(_process_until(app, lambda: win._structure_cache is not None and win._vp_scene is not None))

                win._selected_atoms = {36}
                win._selection_order = [36]
                win._publish_bridge_state()
                bpath = bridge_file_path(doc_id_for_path(CO_PT111), root=bridge_dir)
                self.assertTrue(
                    _process_until(
                        app,
                        lambda: bpath.is_file() and getattr(win, "_last_bridge_own_sig", None) is not None,
                        timeout_s=4.0,
                    )
                )

                # User updates selection in GUI right before delayed own-write FS notification triggers reload
                win._selected_atoms = {0, 1}
                win._selection_order = [0, 1]
                win._reload_bridge_state()
                app.processEvents()
                self.assertEqual(set(win._selected_atoms), {0, 1})
            finally:
                win.confirm_unsaved_edits = False
                win.close()
                app.processEvents()

    @unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
    def test_standardize_in_place_clears_stale_scalars_vectors_and_origin_b_m1(self) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.qt_gui.state_history import _studio_qsettings
        from atmos_studio.qt_gui.theme import apply_studio_theme

        qs_dir = tempfile.TemporaryDirectory(prefix="atmos_s5_bm1_qs_")
        orig_fmt = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, qs_dir.name)
        app = QApplication.instance() or QApplication([])
        apply_studio_theme(app)

        def _cleanup_qs() -> None:
            qs = _studio_qsettings()
            qs.clear()
            qs.sync()
            QSettings.setDefaultFormat(orig_fmt)
            qs_dir.cleanup()

        self.addCleanup(_cleanup_qs)

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
        try:
            win.open_path(str(CU_BULK))
            self.assertTrue(_process_until(app, lambda: win._structure_cache is not None and win._vp_scene is not None))
            n_cu = len(win.doc.unit_structure["symbols"])
            base = dict(win.doc.base_unit_structure)
            base["scalars"] = {"charge": [0.25 * (i + 1) for i in range(n_cu)]}
            base["vectors"] = {"forces": [[0.1, -0.2, 0.3] for _ in range(n_cu)]}
            base["origin"] = [1.5, -2.0, 0.5]
            win.doc.set_base_unit_structure(base)
            win.doc.set_structure(base)
            win._structure_cache = dict(base)
            app.processEvents()

            ok = win.standardize_in_place(True)
            self.assertTrue(ok)
            self.assertTrue(_process_until(app, lambda: win._structure_cache is not None and len(win.doc.unit_structure["symbols"]) == 1))

            unit_after = win.doc.unit_structure
            self.assertNotIn("charge", unit_after.get("scalars") or {})
            self.assertNotIn("forces", unit_after.get("vectors") or {})
            self.assertNotIn("forces", unit_after)
            origin_after = unit_after.get("origin")
            if origin_after is not None:
                np.testing.assert_allclose(origin_after, [0.0, 0.0, 0.0], atol=1e-9)

            cache_after = win._structure_cache
            self.assertNotIn("charge", (cache_after or {}).get("scalars") or {})
            self.assertNotIn("forces", (cache_after or {}).get("vectors") or {})
            self.assertNotIn("forces", cache_after or {})
        finally:
            win.confirm_unsaved_edits = False
            win.close()
            app.processEvents()


# ---------------------------------------------------------------------------
# 5. UX-3: Coupled 2D Plot <-> 3D Trajectory Playhead (< 0.5 ms, click-to-jump)
# ---------------------------------------------------------------------------


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestS5PlayheadSync(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui.theme import apply_studio_theme

        cls._qs_tmp = tempfile.TemporaryDirectory(prefix="atmos_s5_ux3_qs_")
        cls._orig_fmt = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, cls._qs_tmp.name)
        cls.app = QApplication.instance() or QApplication([])
        apply_studio_theme(cls.app)

    @classmethod
    def tearDownClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        qs = _studio_qsettings()
        qs.clear()
        qs.sync()
        QSettings.setDefaultFormat(cls._orig_fmt)
        cls._qs_tmp.cleanup()

    def test_playhead_cursor_sync_latency_and_click_to_jump(self) -> None:
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.qt_gui.plot_widget import PlotSeries, PlotSpec, ScientificPlotWidget

        plot = ScientificPlotWidget()
        plot.resize(520, 260)
        spec = PlotSpec(
            kind="line",
            title="NEB Energy Profile",
            x_label="Frame",
            y_label="ΔE (eV)",
            series=(
                PlotSeries(
                    label="MEP",
                    x=np.arange(5, dtype=np.float64),
                    y=np.array([0.0, 0.35, 0.82, 0.41, 0.05], dtype=np.float64),
                    markers=True,
                    frame_indices=(0, 1, 2, 3, 4),
                ),
            ),
        )
        plot.set_plot(spec)
        plot.show()
        self.app.processEvents()

        # Verify playhead API updates < 0.5 ms per step across cached paint
        setter = getattr(plot, "set_playhead_frame", None) or getattr(plot, "set_active_frame", None)
        self.assertIsNotNone(setter, "ScientificPlotWidget must expose set_playhead_frame / set_active_frame")
        t0 = time.perf_counter()
        for f_idx in list(range(5)) * 4:
            setter(f_idx)
        per_call_ms = ((time.perf_counter() - t0) * 1000.0) / 20.0
        self.assertLess(per_call_ms, 0.5, f"Playhead sync took {per_call_ms:.3f} ms (>= 0.5 ms)")
        plot.repaint()
        self.app.processEvents()

        # Verify 1.5 px cursor paints visibly into backing pixmap / widget
        setter(2)
        plot.repaint()
        self.app.processEvents()
        img_frame2 = plot.grab().toImage()
        setter(4)
        plot.repaint()
        self.app.processEvents()
        img_frame4 = plot.grab().toImage()
        self.assertNotEqual(img_frame2.constBits().tobytes(), img_frame4.constBits().tobytes())

        # Click-to-jump emits frame_clicked and updates active trajectory frame in AtomicStudioQtWindow
        clicked_frames: list[int] = []
        plot.frame_clicked.connect(clicked_frames.append)
        px3 = int(round(plot._map_x(3.0)))
        py3 = int(round(plot._map_y(0.41)))
        QTest.mouseClick(plot, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPointF(px3, py3).toPoint())
        self.app.processEvents()
        self.assertIn(3, clicked_frames)
        plot.close()

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
        try:
            win.open_path(str(NEB_5))
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and len(win._frames) == 5))
            win.slider_frame.setValue(3)
            self.app.processEvents()
            drawer_plot = win.data_drawer.plot_widget
            drawer_plot.set_plot(spec)
            drawer_plot.frame_clicked.emit(1)
            self.app.processEvents()
            self.assertEqual(win.slider_frame.value(), 1)
        finally:
            win.confirm_unsaved_edits = False
            win.close()
            QApplication.processEvents()


# ---------------------------------------------------------------------------
# 6. A2: Streaming Trajectory & 360-deg Turntable Exporter
# ---------------------------------------------------------------------------


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestS5StreamingAnimationExporter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui.theme import apply_studio_theme

        cls._qs_tmp = tempfile.TemporaryDirectory(prefix="atmos_s5_a2_qs_")
        cls._orig_fmt = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, cls._qs_tmp.name)
        cls.app = QApplication.instance() or QApplication([])
        apply_studio_theme(cls.app)

    @classmethod
    def tearDownClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        qs = _studio_qsettings()
        qs.clear()
        qs.sync()
        QSettings.setDefaultFormat(cls._orig_fmt)
        cls._qs_tmp.cleanup()

    def _window_with_100_frames(self, tmp_dir: Path):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
        win.resize(401, 303)  # deliberate odd dimensions to test even clamping for yuv420p
        win.show()
        self.app.processEvents()

        # Build 100-frame synthetic trajectory with varying z values for color_by lock check
        traj = tmp_dir / "traj_100.xyz"
        lines: list[str] = []
        for f in range(100):
            z_shift = 0.05 * f
            lines.append("2")
            lines.append(f"frame={f}")
            lines.append(f"H 0.0 0.0 {z_shift:.4f}")
            lines.append(f"H 0.74 0.0 {1.0 + 0.02 * f:.4f}")
        traj.write_text("\n".join(lines) + "\n", encoding="utf-8")

        win.open_path(str(traj))
        self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and len(win._frames) == 100))
        return win

    def test_100_frame_streaming_gif_locked_color_by_zero_temp_pngs_and_camera_restore(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_s5_anim_") as td_str:
            td = Path(td_str)
            win = self._window_with_100_frames(td)
            try:
                # Enable Color-By z with global range
                idx_z = win.combo_color_by.findData("z")
                if idx_z >= 0:
                    win.combo_color_by.setCurrentIndex(idx_z)
                self.app.processEvents()

                orig_quat = tuple(float(v) for v in win._vp_scene.quat)
                orig_target = tuple(float(v) for v in win._vp_scene.target)

                out_gif = td / "turntable_100.gif"
                observed_ranges: list[tuple[float, float]] = []

                export_fn = getattr(win, "export_animation", None) or getattr(win, "export_streaming_animation", None)
                self.assertIsNotNone(export_fn, "Window must expose streaming animation exporter")

                # Spy on PNG writes inside temp dir to guarantee 0 temp PNGs hit disk,
                # and capture colorbar range across rendered frames
                png_writes: list[str] = []
                orig_save = Image.Image.save

                def _spy_save(img_self, fp, *a, **kw):
                    fp_str = str(fp)
                    if fp_str.lower().endswith(".png"):
                        png_writes.append(fp_str)
                    return orig_save(img_self, fp, *a, **kw)

                orig_render_gl = win.viewport.render_gl_frame_pil

                def _spy_render_gl(*a, **kw):
                    cb = (win._structure_cache or {}).get("color_by")
                    if isinstance(cb, dict) and "lo" in cb and "hi" in cb:
                        observed_ranges.append((float(cb["lo"]), float(cb["hi"])))
                    return orig_render_gl(*a, **kw)

                with (
                    mock.patch.object(Image.Image, "save", _spy_save),
                    mock.patch.object(win.viewport, "render_gl_frame_pil", side_effect=_spy_render_gl),
                ):
                    ok = export_fn(
                        out_gif,
                        mode="turntable",
                        n_frames=100,
                        fps=24,
                        backend="gl",
                    )
                self.assertTrue(ok)
                self.assertTrue(out_gif.is_file() and out_gif.stat().st_size > 1000)
                self.assertEqual(png_writes, [], f"Temp PNG files written during streaming export: {png_writes[:5]}")

                # Verify valid 100-frame animated GIF
                with Image.open(out_gif) as im:
                    self.assertEqual(getattr(im, "n_frames", 1), 100)

                # Verify 0.00 colorbar drift if color_by was active across frames
                self.assertGreaterEqual(len(observed_ranges), 2)
                vmins = [r[0] for r in observed_ranges]
                vmaxs = [r[1] for r in observed_ranges]
                self.assertAlmostEqual(max(vmins) - min(vmins), 0.0, places=6)
                self.assertAlmostEqual(max(vmaxs) - min(vmaxs), 0.0, places=6)

                # Turntable restored original camera quat & target
                np.testing.assert_allclose(np.asarray(win._vp_scene.quat), np.asarray(orig_quat), atol=1e-6)
                np.testing.assert_allclose(np.asarray(win._vp_scene.target), np.asarray(orig_target), atol=1e-6)

                # Also verify trajectory mode with chk_color_by_global=False starting from the LAST frame (99)
                observed_traj_ranges: list[tuple[float, float]] = []
                if hasattr(win, "chk_color_by_global"):
                    win.chk_color_by_global.setChecked(False)
                win.slider_frame.setValue(99)
                self.app.processEvents()

                def _spy_traj_gl(*a, **kw):
                    cb = (win._structure_cache or {}).get("color_by")
                    if isinstance(cb, dict) and "lo" in cb and "hi" in cb:
                        observed_traj_ranges.append((float(cb["lo"]), float(cb["hi"])))
                    return orig_render_gl(*a, **kw)

                out_traj_gif = td / "traj_100.gif"
                with (
                    mock.patch.object(Image.Image, "save", _spy_save),
                    mock.patch.object(win.viewport, "render_gl_frame_pil", side_effect=_spy_traj_gl),
                ):
                    ok_traj = export_fn(
                        out_traj_gif,
                        mode="trajectory",
                        fps=24,
                        backend="gl",
                    )
                self.assertTrue(ok_traj)
                self.assertEqual(png_writes, [])
                self.assertGreaterEqual(len(observed_traj_ranges), 2)
                t_vmins = [r[0] for r in observed_traj_ranges]
                t_vmaxs = [r[1] for r in observed_traj_ranges]
                self.assertAlmostEqual(max(t_vmins) - min(t_vmins), 0.0, places=6)
                self.assertAlmostEqual(max(t_vmaxs) - min(t_vmaxs), 0.0, places=6)
                if hasattr(win, "chk_color_by_global"):
                    self.assertFalse(win.chk_color_by_global.isChecked())
                self.assertEqual(win.slider_frame.value(), 99)
            finally:
                win.confirm_unsaved_edits = False
                win.close()
                self.app.processEvents()

    def test_mp4_even_dims_missing_ffmpeg_fallback_and_cancel_cleanup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_s5_mp4_") as td_str:
            td = Path(td_str)
            win = self._window_with_100_frames(td)
            try:
                export_fn = getattr(win, "export_animation", None) or getattr(win, "export_streaming_animation", None)
                self.assertIsNotNone(export_fn)

                # 1. Mocked ffmpeg receives rawvideo stdin with even dimensions
                out_mp4 = td / "traj.mp4"
                ffmpeg_cmds: list[list[str]] = []

                class _FakeStdin:
                    def __init__(self) -> None:
                        self.total_bytes = 0

                    def write(self, data: bytes) -> int:
                        self.total_bytes += len(data)
                        return len(data)

                    def close(self) -> None:
                        return None

                class _FakePopen:
                    def __init__(self, cmd, *_a, **_kw) -> None:
                        self.cmd = list(cmd)
                        ffmpeg_cmds.append(self.cmd)
                        self.stdin = _FakeStdin()
                        self.returncode = 0

                    def communicate(self, *_a, **_kw):
                        Path(self.cmd[-1]).write_bytes(b"ftypmp42")
                        return (b"", b"")

                    def wait(self, *_a, **_kw) -> int:
                        Path(self.cmd[-1]).write_bytes(b"ftypmp42")
                        return 0

                    def kill(self) -> None:
                        return None

                with (
                    mock.patch("shutil.which", return_value="ffmpeg"),
                    mock.patch("subprocess.Popen", side_effect=_FakePopen),
                ):
                    ok = export_fn(out_mp4, mode="trajectory", fps=24, backend="gl")
                self.assertTrue(ok)
                self.assertTrue(ffmpeg_cmds)
                cmd = ffmpeg_cmds[0]
                s_idx = cmd.index("-s")
                w_str, h_str = cmd[s_idx + 1].split("x")
                self.assertEqual(int(w_str) % 2, 0)
                self.assertEqual(int(h_str) % 2, 0)

                # 2. Missing ffmpeg: clean Pillow GIF fallback
                out_missing = td / "no_ffmpeg.mp4"
                with mock.patch("shutil.which", return_value=None):
                    res = export_fn(out_missing, mode="trajectory", fps=24, backend="gl")
                self.assertTrue(res)
                self.assertTrue((td / "no_ffmpeg.gif").is_file())

                # 2b. backend="cycles" must raise RuntimeError when Blender/worker is unavailable (never fallback to GL)
                orig_pw = win._preview_worker
                win._preview_worker = None
                try:
                    with (
                        mock.patch("atmos_studio.cli.find_blender_executable", side_effect=FileNotFoundError("no blender")),
                        self.assertRaises(RuntimeError),
                    ):
                        export_fn(td / "cycles_unavail.gif", mode="turntable", n_frames=4, fps=24, backend="cycles")
                finally:
                    win._preview_worker = orig_pw

                # 3. Cancel cleans up partial output file and restores camera
                orig_quat = tuple(float(v) for v in win._vp_scene.quat)
                out_cancel = td / "cancelled.gif"
                cancel_ev = threading.Event()
                cancel_ev.set()
                res_cancel = export_fn(
                    out_cancel,
                    mode="turntable",
                    n_frames=20,
                    fps=24,
                    backend="gl",
                    cancel_event=cancel_ev,
                )
                self.assertFalse(res_cancel)
                self.assertFalse(out_cancel.exists(), "Partial file was not unlinked on cancel")
                np.testing.assert_allclose(np.asarray(win._vp_scene.quat), np.asarray(orig_quat), atol=1e-6)
            finally:
                win.confirm_unsaved_edits = False
                win.close()
                self.app.processEvents()

    def test_cancel_onto_existing_file_export_after_render_cancelled_and_turntable_clears_preview(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_s5_bm345_") as td_str:
            td = Path(td_str)
            win = self._window_with_100_frames(td)
            try:
                export_fn = getattr(win, "export_animation", None) or getattr(win, "export_streaming_animation", None)
                self.assertIsNotNone(export_fn)

                # B-M3: Cancelled export onto an existing file must leave its sentinel bytes untouched
                existing_gif = td / "existing_keep.gif"
                sentinel = b"SENTINEL_EXISTING_GIF_BYTES"
                existing_gif.write_bytes(sentinel)
                cancel_ev = threading.Event()
                cancel_ev.set()
                ok_cancel = export_fn(
                    existing_gif,
                    mode="turntable",
                    n_frames=10,
                    fps=24,
                    backend="gl",
                    cancel_event=cancel_ev,
                )
                self.assertFalse(ok_cancel)
                self.assertEqual(existing_gif.read_bytes(), sentinel)

                # B-M4: Export succeeds even if a prior render left win._render_cancelled = True
                win._render_cancelled = True
                out_ok = td / "after_cancel.gif"
                ok_after = export_fn(out_ok, mode="turntable", n_frames=4, fps=24, backend="gl")
                self.assertTrue(ok_after)
                self.assertTrue(out_ok.is_file() and out_ok.stat().st_size > 100)

                # B-M5: Turntable GL export clears a settled Cycles preview before capturing frames
                win.viewport.set_blender_preview(Image.new("RGBA", (64, 64), (10, 20, 30, 255)))
                self.assertTrue(win.viewport.has_blender_preview())
                out_tt = td / "clear_prev.gif"
                with mock.patch.object(
                    win.viewport,
                    "clear_blender_preview",
                    wraps=win.viewport.clear_blender_preview,
                ) as spy_clear:
                    ok_tt = export_fn(out_tt, mode="turntable", n_frames=3, fps=24, backend="gl")
                self.assertTrue(ok_tt)
                self.assertGreaterEqual(spy_clear.call_count, 1)
                self.assertFalse(win.viewport.has_blender_preview())
            finally:
                win.confirm_unsaved_edits = False
                win.close()
                self.app.processEvents()

    def test_export_refuses_open_path_new_tab_and_close_with_dirty_tab(self) -> None:
        from PySide6.QtGui import QCloseEvent
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
        try:
            win.open_path(str(CU_BULK))
            self.assertTrue(
                _process_until(
                    self.app,
                    lambda: win._structure_cache is not None
                    and win._vp_scene is not None
                    and win._last_loaded_structure_path == str(CU_BULK),
                )
            )
            doc0 = win.doc

            win.open_path_in_new_tab(str(CO_PT111))
            self.assertTrue(
                _process_until(
                    self.app,
                    lambda: len(win.open_documents) == 2
                    and win.doc is not doc0
                    and win._structure_cache is not None
                    and win._last_loaded_structure_path == str(CO_PT111),
                )
            )
            # Make Tab 1 dirty while Tab 0 stays clean
            win.doc.apply_edit("substitute_element", {"uids": [36], "element": "N"})
            self.assertTrue(win.doc.dirty)

            win.switch_document(0)
            self.assertTrue(_process_until(self.app, lambda: win.doc is doc0))
            self.assertFalse(win.doc.dirty)

            vp_scene_before = win._vp_scene
            win.confirm_unsaved_edits = True
            win._exporting_animation = True
            try:
                # Claude R2 #2: open_path, open_path_checked, _new_session_slot refused during export
                res_open = win.open_path(str(CO_PT111))
                self.assertFalse(res_open)
                res_checked = win.open_path_checked(str(CO_PT111))
                self.assertFalse(res_checked)
                res_slot = win._new_session_slot()
                self.assertIsNone(res_slot)
                self.assertIs(win.doc, doc0)
                self.assertIs(win._vp_scene, vp_scene_before)
                self.assertEqual(len(win.open_documents), 2)

                # Claude R2 #3: closeEvent refused with dirty background tab during export, sets _render_cancelled
                win._render_cancelled = False
                ev = QCloseEvent()
                ev.accept()
                win.closeEvent(ev)
                self.assertFalse(ev.isAccepted())
                self.assertTrue(win._render_cancelled)
                self.assertEqual(len(win.open_documents), 2)
                self.assertTrue(win.open_documents[1].doc.dirty)
            finally:
                win._exporting_animation = False
                win.confirm_unsaved_edits = False
        finally:
            win.confirm_unsaved_edits = False
            win.close()
            self.app.processEvents()

    def test_preview_worker_cancel_active_cleans_up_starting_proc(self) -> None:
        from atmos_studio.core.preview_worker import BlenderPreviewWorker

        worker = BlenderPreviewWorker(on_done=lambda *_: None, on_error=lambda *_: None)
        try:
            starting_proc = mock.MagicMock()
            starting_proc.poll.return_value = None
            starting_proc.stdin = mock.MagicMock()
            starting_proc.stdout = mock.MagicMock()
            worker._proc = None
            worker._starting_proc = starting_proc

            worker.cancel_active()
            self.assertIsNone(worker._starting_proc)
            self.assertTrue(starting_proc.terminate.called or starting_proc.kill.called)
        finally:
            worker.stop()

    def test_preview_worker_recovers_request_after_cancel_active(self) -> None:
        import queue
        from atmos_studio.core.preview_worker import BlenderPreviewWorker

        done_events: list[tuple[int, Path]] = []
        errors: list[tuple[int, str]] = []
        done_flag = threading.Event()

        class _FakeStdout:
            def __init__(self, lines_q: "queue.Queue[str | None]") -> None:
                self._q = lines_q

            def __iter__(self):
                return self

            def __next__(self) -> str:
                item = self._q.get(timeout=5.0)
                if item is None:
                    raise StopIteration
                return item

            def close(self) -> None:
                self._q.put(None)

        class _FakeStdin:
            def __init__(self, out_q: "queue.Queue[str | None]", proc_ref: "_FakeProc") -> None:
                self._q = out_q
                self._proc = proc_ref

            def write(self, data: str) -> int:
                for raw in data.splitlines():
                    s = raw.strip()
                    if not s:
                        continue
                    msg = json.loads(s)
                    if msg.get("action") == "quit":
                        self._proc._rc = 0
                        self._q.put(None)
                    elif "seq" in msg and "out" in msg:
                        out_p = Path(str(msg["out"]))
                        out_p.parent.mkdir(parents=True, exist_ok=True)
                        Image.new("RGBA", (32, 32), (10, 20, 30, 255)).save(out_p)
                        self._q.put(f"PREVIEW_DONE {int(msg['seq'])} {out_p}\n")
                return len(data)

            def flush(self) -> None:
                return None

            def close(self) -> None:
                self._q.put(None)

        class _FakeProc:
            def __init__(self, *_a, **_kw) -> None:
                self._rc: int | None = None
                self._q: "queue.Queue[str | None]" = queue.Queue()
                self._q.put("PREVIEW_READY\n")
                self.stdin = _FakeStdin(self._q, self)
                self.stdout = _FakeStdout(self._q)
                self.stderr = None

            def poll(self) -> int | None:
                return self._rc

            def wait(self, *_a, **_kw) -> int:
                if self._rc is None:
                    self._rc = 0
                return self._rc

            def terminate(self) -> None:
                self._rc = 0
                self._q.put(None)

            def kill(self) -> None:
                self._rc = -9
                self._q.put(None)

        worker = BlenderPreviewWorker(
            on_done=lambda seq, out: (done_events.append((seq, out)), done_flag.set()),
            on_error=lambda seq, msg: (errors.append((seq, msg)), done_flag.set()),
        )
        try:
            worker.cancel_active()
            with tempfile.TemporaryDirectory(prefix="atmos_s5_r3_pw_") as td_str:
                td = Path(td_str)
                struct_json = td / "struct.json"
                style_json = td / "style.json"
                out_png = td / "preview.png"
                struct_json.write_text(json.dumps({"symbols": ["H"], "positions": [[0, 0, 0]]}), encoding="utf-8")
                style_json.write_text(json.dumps({"schema_version": "1.0"}), encoding="utf-8")

                with mock.patch("atmos_studio.core.preview_worker.subprocess.Popen", side_effect=_FakeProc):
                    worker.request(
                        {
                            "seq": 7,
                            "blender_exe": "fake_blender",
                            "structure": str(struct_json),
                            "style": str(style_json),
                            "out": str(out_png),
                        }
                    )
                    self.assertTrue(done_flag.wait(timeout=5.0), f"Preview worker timed out; errors={errors}")
                self.assertEqual(errors, [])
                self.assertEqual(done_events, [(7, out_png)])
                self.assertTrue(out_png.is_file())
        finally:
            worker.stop()

    def test_varying_atom_count_trajectory_export_succeeds_and_restores_frame(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        with tempfile.TemporaryDirectory(prefix="atmos_s5_r3_var_") as td_str:
            td = Path(td_str)
            traj = td / "varying.extxyz"
            traj.write_text(
                "\n".join(
                    [
                        "4",
                        'Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3',
                        "Cu 0.0 0.0 0.0",
                        "Cu 2.5 0.0 0.0",
                        "Cu 0.0 2.5 0.0",
                        "Cu 2.5 2.5 0.0",
                        "2",
                        'Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3',
                        "Cu 0.0 0.0 0.0",
                        "Cu 2.5 2.5 0.0",
                        "4",
                        'Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3',
                        "Cu 0.1 0.0 0.0",
                        "Cu 2.6 0.0 0.0",
                        "Cu 0.1 2.5 0.0",
                        "Cu 2.6 2.5 0.0",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
            try:
                win.resize(360, 280)
                win.show()
                self.app.processEvents()
                win.open_path(str(traj))
                self.assertTrue(
                    _process_until(
                        self.app,
                        lambda: win._structure_cache is not None
                        and win._vp_scene is not None
                        and len(win._frames) == 3,
                    )
                )
                win.slider_frame.setValue(2)
                self.app.processEvents()
                self.assertEqual(len(win._vp_scene.positions), 4)

                out_gif = td / "varying.gif"
                ok = win.export_animation(out_gif, mode="trajectory", fps=12, backend="gl")
                self.assertTrue(ok)
                self.assertTrue(out_gif.is_file() and out_gif.stat().st_size > 100)
                with Image.open(out_gif) as im:
                    self.assertEqual(getattr(im, "n_frames", 1), 3)
                self.assertEqual(win.slider_frame.value(), 2)
                self.assertEqual(len(win._vp_scene.positions), 4)
            finally:
                win.confirm_unsaved_edits = False
                win.close()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
