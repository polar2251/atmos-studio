"""Phase 2 (S3) tests: AI zero-to-structure atmos_edit, MCP Live bridge/control/approval, and startup laziness."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from atmos_studio.core.relax_worker import RelaxWorkerError
from atmos_studio.core.spatial import (
    bridge_approval_path,
    bridge_dir,
    is_gui_alive,
    read_approval_state,
    read_bridge_control,
    resolve_approval_request,
    write_bridge_control,
    write_gui_heartbeat,
)
from atmos_studio.mcp_server import MCP_TOOLS, handle_rpc_request

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


def _call_mcp(name: str, arguments: dict) -> dict:
    resp = handle_rpc_request(
        {"jsonrpc": "2.0", "id": 300, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    )
    assert resp is not None
    return resp["result"]


class TestPhase2StartupAndSchema(unittest.TestCase):
    def test_core_lazy_import_skips_heavy_scientific_modules(self) -> None:
        code = (
            "import json, sys, time; "
            "t0 = time.perf_counter(); "
            "import atmos_studio.core; "
            "dt_ms = (time.perf_counter() - t0) * 1000.0; "
            "heavy = [m for m in ('numpy', 'ase', 'scipy', 'PIL') if m in sys.modules]; "
            "print(json.dumps({'dt_ms': round(dt_ms, 2), 'heavy': heavy}))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout.strip())
        self.assertEqual(data["heavy"], [], f"Heavy modules eagerly imported: {data['heavy']}")
        self.assertLess(float(data["dt_ms"]), 500.0, f"core import unexpectedly slow: {data['dt_ms']} ms")

    def test_mcp_schema_budget_and_atmos_edit_signature(self) -> None:
        self.assertEqual(len(MCP_TOOLS), 8)
        payload_bytes = json.dumps(MCP_TOOLS, separators=(",", ":")).encode("utf-8")
        approx_tokens = len(payload_bytes) / 4.0
        self.assertLess(approx_tokens, 1350.0, f"MCP_TOOLS schema exceeded 1350 tok: {approx_tokens:.1f}")
        edit_tool = next(t for t in MCP_TOOLS if t["name"] == "atmos_edit")
        self.assertEqual(edit_tool["inputSchema"]["required"], ["ops"])
        props = edit_tool["inputSchema"]["properties"]
        self.assertIn("sync_gui", props)
        self.assertIn("wait_approval", props)

    def test_lazy_file_sha256_skipped_without_bridge(self) -> None:
        co_path = (EXAMPLES_DIR / "co_on_pt111.vasp").resolve()
        with tempfile.TemporaryDirectory(prefix="atmos_lazy_sha_") as td, patch.object(Path, "home", return_value=Path(td)):
            style_p = str(Path(td) / "s.style.json")
            with patch("atmos_studio.core.project.file_sha256", side_effect=AssertionError("file_sha256 must stay lazy")):
                insp = _call_mcp("atmos_inspect", {"path": str(co_path), "check": False, "include_selection": True})
                self.assertFalse(insp["isError"], insp["content"][0]["text"])
                patched = _call_mcp(
                    "atmos_patch",
                    {"patches": "bonds.radius=0.14", "style_path": style_p, "input_path": str(co_path)},
                )
                self.assertFalse(patched["isError"], patched["content"][0]["text"])


class TestPhase2ZeroToStructureAndBridge(unittest.TestCase):
    def test_genesis_build_slab_element_and_adsorb(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_gen_slab_") as td, patch.object(Path, "home", return_value=Path(td)):
            out_vasp = Path(td) / "pt111_co.vasp"
            res = _call_mcp(
                "atmos_edit",
                {
                    "out": str(out_vasp),
                    "sync_gui": True,
                    "ops": [
                        {
                            "kind": "build_slab",
                            "params": {"element": "Pt", "hkl": [1, 1, 1], "layers": 3, "nx": 2, "ny": 2, "vacuum": 10.0},
                        },
                        {"kind": "adsorb_fragment", "params": {"fragment": "CO", "site": "top", "height": 2.0}},
                    ],
                },
            )
            self.assertFalse(res["isError"], res["content"][0]["text"])
            data = json.loads(res["content"][0]["text"])
            self.assertTrue(data["ok"])
            self.assertIsNone(data["input"])
            self.assertEqual(Path(data["output"]).resolve(), out_vasp.resolve())
            self.assertEqual(data["atom_count"], 14)
            self.assertTrue(data["sync_gui"])
            self.assertTrue(out_vasp.is_file())
            sync_file = Path(td) / ".atmos" / "live_sync.json"
            self.assertTrue(sync_file.is_file())
            sync_payload = json.loads(sync_file.read_text(encoding="utf-8"))
            self.assertEqual(Path(sync_payload["input"]).resolve(), out_vasp.resolve())

    def test_genesis_build_slab_custom_bulk_cleave(self) -> None:
        bulk_cif = (EXAMPLES_DIR / "fcc_cu_bulk.cif").resolve()
        with tempfile.TemporaryDirectory(prefix="atmos_gen_bulk_") as td, patch.object(Path, "home", return_value=Path(td)):
            out_vasp = Path(td) / "cu111.vasp"
            res = _call_mcp(
                "atmos_edit",
                {
                    "out": str(out_vasp),
                    "ops": [
                        {
                            "kind": "build_slab",
                            "params": {
                                "bulk_path": str(bulk_cif),
                                "hkl": [1, 1, 1],
                                "layers": 2,
                                "nx": 2,
                                "ny": 2,
                                "vacuum": 10.0,
                            },
                        }
                    ],
                },
            )
            self.assertFalse(res["isError"], res["content"][0]["text"])
            data = json.loads(res["content"][0]["text"])
            self.assertTrue(data["ok"])
            self.assertGreaterEqual(data["atom_count"], 4)
            self.assertTrue(out_vasp.is_file())

    def test_genesis_build_molecule_fragment_raw_and_smiles(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_gen_mol_") as td, patch.object(Path, "home", return_value=Path(td)):
            out_box = Path(td) / "h2o_box.json"
            res = _call_mcp(
                "atmos_edit",
                {
                    "out": str(out_box),
                    "ops": [{"kind": "build_molecule", "params": {"fragment": "H2O", "box": [10.0, 10.0, 10.0]}}],
                },
            )
            self.assertFalse(res["isError"], res["content"][0]["text"])
            loaded = json.loads(out_box.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["symbols"]), 3)
            self.assertTrue(loaded["has_cell"])
            self.assertEqual(loaded["cell"][0][0], 10.0)

            out_raw = Path(td) / "o2_raw.json"
            res_raw = _call_mcp(
                "atmos_edit",
                {
                    "out": str(out_raw),
                    "ops": [
                        {
                            "kind": "build_molecule",
                            "params": {"symbols": ["O", "O"], "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.21]]},
                        }
                    ],
                },
            )
            self.assertFalse(res_raw["isError"], res_raw["content"][0]["text"])
            raw_loaded = json.loads(out_raw.read_text(encoding="utf-8"))
            self.assertFalse(raw_loaded["has_cell"])
            self.assertEqual(raw_loaded["symbols"], ["O", "O"])

            # Non-finite coordinates are rejected explicitly
            res_nan = _call_mcp(
                "atmos_edit",
                {
                    "out": str(Path(td) / "bad_nan.json"),
                    "ops": [{"kind": "build_molecule", "params": {"symbols": ["O"], "positions": [[float("nan"), 0.0, 0.0]]}}],
                },
            )
            self.assertTrue(res_nan["isError"])
            self.assertIn("finite", res_nan["content"][0]["text"])

            # SMILES path (autospec=True enforces exact build_smiles_3d signature)
            out_smi = Path(td) / "ethanol.json"
            fake_mol = SimpleNamespace(
                symbols=["C", "O", "H"],
                positions=[[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [1.8, 0.9, 0.0]],
                formal_charge=0,
                spin_multiplicity=1,
                canonical_smiles="CCO",
            )
            with patch(
                "atmos_studio.core.relax_worker.build_smiles_3d",
                autospec=True,
                return_value=fake_mol,
            ) as mock_smi:
                res_smi = _call_mcp(
                    "atmos_edit",
                    {
                        "out": str(out_smi),
                        "ops": [{"kind": "build_molecule", "params": {"smiles": "CCO"}}],
                    },
                )
            self.assertFalse(res_smi["isError"], res_smi["content"][0]["text"])
            mock_smi.assert_called_once_with("CCO", optimize="mmff94")
            self.assertTrue(out_smi.is_file())

    def test_genesis_rejects_missing_path_for_non_genesis_op(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_gen_err_") as td, patch.object(Path, "home", return_value=Path(td)):
            res = _call_mcp(
                "atmos_edit",
                {"out": str(Path(td) / "x.vasp"), "ops": [{"kind": "delete_atoms", "params": {"uids": [0]}}]},
            )
            self.assertTrue(res["isError"])
            self.assertIn("genesis", res["content"][0]["text"])

    def test_control_json_pause_stop_and_mid_relax_cancel(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_ctrl_") as td, patch.object(Path, "home", return_value=Path(td)):
            out_p = Path(td) / "never_written.vasp"

            # Malformed selected_atoms entry must NOT drop active Pause/Stop flags (fail-closed)
            from atmos_studio.core.spatial import bridge_control_path

            ctrl_p = bridge_control_path()
            ctrl_p.parent.mkdir(parents=True, exist_ok=True)
            ctrl_p.write_text(
                json.dumps({"paused": True, "stop_requested": True, "note": "keep stop", "selected_atoms": ["bad", 4]}),
                encoding="utf-8",
            )
            parsed_ctrl = read_bridge_control()
            self.assertTrue(parsed_ctrl["paused"])
            self.assertTrue(parsed_ctrl["stop_requested"])
            self.assertEqual(parsed_ctrl["note"], "keep stop")
            self.assertEqual(parsed_ctrl["selected_atoms"], [4])

            # 1. Paused before op 0
            write_bridge_control(paused=True, note="hold before build", selected_atoms=[2, 3])
            res_pause = _call_mcp(
                "atmos_edit",
                {
                    "out": str(out_p),
                    "ops": [{"kind": "build_molecule", "params": {"fragment": "H2O"}}],
                },
            )
            self.assertFalse(res_pause["isError"])
            d_pause = json.loads(res_pause["content"][0]["text"])
            self.assertFalse(d_pause["ok"])
            self.assertTrue(d_pause["paused_by_user"])
            self.assertEqual(d_pause["stopped_at_op"], 0)
            self.assertEqual(d_pause["user_note"], "hold before build")
            self.assertEqual(d_pause["selected_atoms"], [2, 3])
            self.assertFalse(out_p.exists())

            # 2. One-shot stop_requested is acknowledged & cleared
            write_bridge_control(paused=False, stop_requested=True, note="stop now")
            res_stop = _call_mcp(
                "atmos_edit",
                {
                    "out": str(out_p),
                    "ops": [{"kind": "build_molecule", "params": {"fragment": "H2O"}}],
                },
            )
            d_stop = json.loads(res_stop["content"][0]["text"])
            self.assertTrue(d_stop["paused_by_user"])
            self.assertFalse(read_bridge_control()["stop_requested"])

            # 3. Mid-relax cancellation via cancel_event watcher
            def _slow_relax(_struct, *, backend="ase_emt", cancel_event=None, **_kw):
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if cancel_event is not None and cancel_event.is_set():
                        raise RelaxWorkerError("Cancelled by user", error_kind="cancelled")
                    time.sleep(0.02)
                raise AssertionError("cancel_event was never signaled")

            def _trigger_stop_soon() -> None:
                time.sleep(0.12)
                write_bridge_control(paused=False, stop_requested=True, note="abort relax")

            t = threading.Thread(target=_trigger_stop_soon, daemon=True)
            t.start()
            with patch("atmos_studio.core.relax_worker.run_quick_relax", side_effect=_slow_relax):
                t0 = time.monotonic()
                res_rel = _call_mcp(
                    "atmos_edit",
                    {
                        "out": str(out_p),
                        "ops": [
                            {"kind": "build_molecule", "params": {"fragment": "H2O"}},
                            {"kind": "relax", "params": {"backend": "ase_emt"}},
                        ],
                    },
                )
                elapsed = time.monotonic() - t0
            t.join(timeout=2.0)
            self.assertLess(elapsed, 2.0)
            d_rel = json.loads(res_rel["content"][0]["text"])
            self.assertFalse(d_rel["ok"])
            self.assertTrue(d_rel["paused_by_user"])
            self.assertEqual(d_rel["stopped_at_op"], 1)
            self.assertEqual(d_rel["ops_applied"], ["build_molecule"])
            self.assertEqual(d_rel["user_note"], "abort relax")
            self.assertFalse(out_p.exists())

    def test_wait_approval_no_gui_and_live_approve_reject_cleanup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_appr_") as td, patch.object(Path, "home", return_value=Path(td)):
            # 1. GUI closed -> non-blocking skipped_no_gui
            out_skip = Path(td) / "skip.json"
            res_skip = _call_mcp(
                "atmos_edit",
                {
                    "out": str(out_skip),
                    "wait_approval": True,
                    "ops": [{"kind": "build_molecule", "params": {"fragment": "H2O"}}],
                },
            )
            self.assertFalse(res_skip["isError"], res_skip["content"][0]["text"])
            d_skip = json.loads(res_skip["content"][0]["text"])
            self.assertTrue(d_skip["ok"])
            self.assertEqual(d_skip["approval"], "skipped_no_gui")
            self.assertTrue(out_skip.is_file())

            # 2. GUI alive -> approved -> writes output & cleans staging/approval files
            write_gui_heartbeat(pid=os.getpid())
            self.assertTrue(is_gui_alive())
            out_ok = Path(td) / "approved.json"

            def _resolve_soon(approve: bool, note: str) -> None:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    st = read_approval_state()
                    if isinstance(st, dict) and st.get("status") == "pending":
                        resolve_approval_request(str(st["req_id"]), approved=approve, note=note, selected_atoms=[0])
                        return
                    time.sleep(0.03)

            t_ok = threading.Thread(target=_resolve_soon, args=(True, "looks clean"), daemon=True)
            t_ok.start()
            res_ok = _call_mcp(
                "atmos_edit",
                {
                    "out": str(out_ok),
                    "wait_approval": True,
                    "ops": [{"kind": "build_molecule", "params": {"fragment": "H2O"}}],
                },
            )
            t_ok.join(timeout=2.0)
            d_ok = json.loads(res_ok["content"][0]["text"])
            self.assertTrue(d_ok["ok"])
            self.assertEqual(d_ok["approval"], "approved")
            self.assertEqual(d_ok["user_note"], "looks clean")
            self.assertTrue(out_ok.is_file())
            self.assertFalse(bridge_approval_path().exists())
            self.assertEqual(list(bridge_dir().glob("pending_*.json")), [])

            # 3. GUI alive -> rejected -> output untouched & staging cleaned
            out_rej = Path(td) / "rejected.json"
            t_rej = threading.Thread(target=_resolve_soon, args=(False, "shift CO higher"), daemon=True)
            t_rej.start()
            res_rej = _call_mcp(
                "atmos_edit",
                {
                    "out": str(out_rej),
                    "wait_approval": True,
                    "ops": [{"kind": "build_molecule", "params": {"fragment": "H2O"}}],
                },
            )
            t_rej.join(timeout=2.0)
            d_rej = json.loads(res_rej["content"][0]["text"])
            self.assertFalse(d_rej["ok"])
            self.assertEqual(d_rej["approval"], "rejected")
            self.assertEqual(d_rej["user_note"], "shift CO higher")
            self.assertFalse(out_rej.exists())
            self.assertFalse(bridge_approval_path().exists())
            self.assertEqual(list(bridge_dir().glob("pending_*.json")), [])


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 not installed (headless)")
class TestPhase2McpLiveQtOffscreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_mcp_live_bar_controls_and_split_compare_approval(self) -> None:
        from atmos_studio.core.spatial import gui_heartbeat_path, write_approval_request
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        co_path = (EXAMPLES_DIR / "co_on_pt111.vasp").resolve()
        with tempfile.TemporaryDirectory(prefix="atmos_qt_mcplive_") as td, patch.object(Path, "home", return_value=Path(td)):
            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            try:
                win.resize(1200, 760)
                win.show()
                from atmos_studio.convert import read_structure_frames

                base = read_structure_frames(co_path)[0]
                win._structure_cache = dict(base)
                win._base_structure_cache = dict(base)
                win.entry_input.setText(str(co_path))
                win.canvas_stack.setCurrentWidget(win.viewport)
                win._rebuild_viewport(reset_camera=True, trigger_preview=False, record_undo=True)
                self.app.processEvents()

                # MCP Live bar starts collapsed behind TopBar '● MCP' toggle badge
                self.assertTrue(win.mcp_live_bar.isHidden())
                self.assertFalse(win.btn_mcp_live.isChecked())

                # Non-interactive window must NOT auto-write gui_alive.json
                self.assertFalse(gui_heartbeat_path().exists())

                # Heartbeat write + clean removal on close
                win._refresh_mcp_heartbeat()
                self.assertTrue(gui_heartbeat_path().is_file())
                self.assertTrue(is_gui_alive())

                # Pause / Note / Stop controls auto-expand McpLiveBar and write control.json without clobbering stop_requested
                win._selected_atoms = {0, 1}
                win._selection_order = [0, 1]
                win.request_mcp_stop()
                self.assertFalse(win.mcp_live_bar.isHidden())
                self.assertTrue(read_bridge_control()["stop_requested"])

                win.mcp_live_bar.entry_mcp_note.setText("prefer bridge site")
                win.send_mcp_note()
                ctrl = read_bridge_control()
                self.assertEqual(ctrl["note"], "prefer bridge site")
                self.assertTrue(ctrl["stop_requested"])
                self.assertEqual(win.mcp_live_bar.entry_mcp_note.text(), "")

                self.assertTrue(win.toggle_mcp_pause(True))
                self.assertEqual(win.mcp_live_bar.lbl_state.text(), "AI Paused")
                self.assertTrue(read_bridge_control()["paused"])
                self.assertTrue(read_bridge_control()["stop_requested"])
                self.assertEqual(read_bridge_control()["selected_atoms"], [0, 1])

                # Explicit Resume clears stop_requested and paused and auto-collapses unpinned bar
                self.assertFalse(win.toggle_mcp_pause(False))
                self.assertFalse(read_bridge_control()["paused"])
                self.assertFalse(read_bridge_control()["stop_requested"])
                self.assertTrue(win.mcp_live_bar.isHidden())

                # bridge.v2 payload includes measurement & directive; default feedback does not write legacy spatial_selection.json
                win._emit_spatial_feedback_to_disk = True
                bp = win._bridge_payload()
                assert bp is not None
                self.assertTrue(bp["measurement"])
                self.assertIn("@sel(", bp["directive"])
                win.emit_reverse_spatial_feedback(copy_to_clipboard=False)
                self.assertFalse((Path(td) / ".atmos" / "spatial_selection.json").exists())

                # Pending approval auto-expands McpLiveBar & opens Split Compare without duplicate Apply button
                after_json = Path(td) / "after_stage.json"
                after_json.write_text(json.dumps(base), encoding="utf-8")
                write_approval_request(
                    "req_live_01",
                    summary="adsorb CO -> C1O1Pt12 (14 atoms)",
                    ops=["adsorb_fragment"],
                    before_path=co_path,
                    after_path=after_json,
                )
                win._poll_mcp_bridge()
                self.app.processEvents()
                self.assertFalse(win.mcp_live_bar.isHidden())
                self.assertFalse(win.mcp_live_bar.review_holder.isHidden())
                self.assertEqual(win.mcp_live_bar.lbl_state.text(), "Review Pending")
                self.assertTrue(win.is_compare_active())
                self.assertEqual(win.compare_mode, "mcp")
                self.assertTrue(win.compare_pane.btn_apply.isHidden())

                win.mcp_live_bar.btn_mcp_approve.click()
                self.app.processEvents()
                st = read_approval_state()
                assert st is not None
                self.assertEqual(st["status"], "approved")
                self.assertEqual(st["req_id"], "req_live_01")
                self.assertFalse(win.is_compare_active())
                self.assertTrue(win.mcp_live_bar.review_holder.isHidden())
                self.assertTrue(win.mcp_live_bar.isHidden())

                # Stop AI during a pending approval (unpinned, unpaused) must keep McpLiveBar expanded
                write_approval_request(
                    "req_live_stop",
                    summary="delete O -> Pt12",
                    ops=["delete_atoms"],
                    before_path=co_path,
                    after_path=after_json,
                )
                win._poll_mcp_bridge()
                self.app.processEvents()
                self.assertFalse(win.mcp_live_bar.isHidden())
                win.request_mcp_stop()
                self.app.processEvents()
                self.assertFalse(win.mcp_live_bar.isHidden())
                self.assertTrue(read_bridge_control()["stop_requested"])
                self.assertTrue(win.mcp_live_bar.review_holder.isHidden())
                win.toggle_mcp_pause(False)
                self.app.processEvents()

                # Second proposal: Reject resolves rejected & closes Split Compare; stale req_id never clobbers newer approval
                write_approval_request(
                    "req_live_02",
                    summary="translate O -> O1Pt12",
                    ops=["translate_atoms"],
                    before_path=co_path,
                    after_path=after_json,
                )
                win._poll_mcp_bridge()
                self.app.processEvents()
                self.assertTrue(win.reject_pending_mcp_edit())
                self.app.processEvents()
                st2 = read_approval_state()
                assert st2 is not None
                self.assertEqual(st2["status"], "rejected")
                self.assertEqual(st2["req_id"], "req_live_02")
                self.assertFalse(win.is_compare_active())

                # Stale approval guard: if req_live_03 is replaced by req_live_04 before click, req_live_04 stays untouched
                write_approval_request(
                    "req_live_03",
                    summary="stale req",
                    ops=["translate_atoms"],
                    before_path=co_path,
                    after_path=after_json,
                )
                win._poll_mcp_bridge()
                write_approval_request(
                    "req_live_04",
                    summary="newer req",
                    ops=["translate_atoms"],
                    before_path=co_path,
                    after_path=after_json,
                )
                self.assertFalse(win.approve_pending_mcp_edit())
                st4 = read_approval_state()
                assert st4 is not None
                self.assertEqual(st4["req_id"], "req_live_04")
                self.assertEqual(st4["status"], "pending")
            finally:
                win.close()
                self.app.processEvents()
            self.assertFalse(win._mcp_heartbeat_timer.isActive())
            self.assertFalse(win._mcp_approval_timer.isActive())
            self.assertFalse(gui_heartbeat_path().exists())


if __name__ == "__main__":
    unittest.main()
