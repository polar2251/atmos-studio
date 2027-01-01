"""Tests for ``atmos_gui`` MCP tool and bridge.v2 GUI lifecycle handshake (open, focus, close, status)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from atmos_studio.core.spatial import (
    _cmdline_is_atmos_gui,
    _pid_looks_like_atmos_gui,
    acquire_gui_launch_lock,
    bridge_gui_cmd_ack_path,
    bridge_gui_cmd_path,
    clear_gui_command,
    clear_gui_heartbeat,
    gui_heartbeat_path,
    is_gui_alive,
    load_bridge_v2_state,
    read_gui_command,
    read_gui_command_ack,
    read_gui_heartbeat,
    release_gui_launch_lock,
    wait_for_gui_command_ack,
    write_bridge_v2_state,
    write_gui_command,
    write_gui_command_ack,
    write_gui_heartbeat,
)
from atmos_studio.mcp_server import MCP_TOOLS, _has_gui_display, _resolve_gui_launch_command, handle_rpc_request

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


def _call_mcp(name: str, arguments: dict) -> dict:
    resp = handle_rpc_request(
        {
            "jsonrpc": "2.0",
            "id": 401,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    if resp is None or "result" not in resp:
        raise AssertionError(f"Unexpected MCP response: {resp}")
    return resp["result"]


def _wait_until(app, predicate, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


class TestGuiBridgeProtocol(unittest.TestCase):
    """Qt-free unit tests for gui_alive.json, gui_cmd.json, and gui_cmd_ack.json."""

    def test_enriched_heartbeat_and_system_file_exclusion(self) -> None:
        co = (EXAMPLES_DIR / "co_on_pt111.vasp").resolve()
        with tempfile.TemporaryDirectory(prefix="atmos_gui_hb_") as td:
            root = Path(td)
            write_gui_heartbeat(
                pid=os.getpid(),
                active_path=co,
                launched_by="mcp",
                open_documents=["co_on_pt111.vasp", "fcc_cu_bulk.cif"],
                dirty_documents=["co_on_pt111.vasp"],
                root=root,
            )
            hb = read_gui_heartbeat(root=root)
            self.assertIsNotNone(hb)
            assert hb is not None
            self.assertEqual(hb["pid"], os.getpid())
            self.assertEqual(hb["launched_by"], "mcp")
            self.assertEqual(hb["open_documents"], ["co_on_pt111.vasp", "fcc_cu_bulk.cif"])
            self.assertEqual(hb["dirty_documents"], ["co_on_pt111.vasp"])
            self.assertTrue(hb["has_unsaved_changes"])
            self.assertTrue(is_gui_alive(root=root))

            # gui_cmd.json & gui_cmd_ack.json must be ignored by per-document selection bridge scanning
            write_gui_command("req-1", "focus", path=co, target_pid=os.getpid(), root=root)
            write_gui_command_ack("req-1", status="ok", pid=os.getpid(), active_path=co, root=root)
            state, err = load_bridge_v2_state(co, root=root)
            self.assertIsNone(state)
            self.assertIsNone(err)

            # Writing a real document bridge still resolves cleanly alongside system files
            write_bridge_v2_state(source_path=co, selected_indices=[0, 1], root=root)
            state2, err2 = load_bridge_v2_state(co, root=root)
            self.assertIsNone(err2)
            self.assertIsNotNone(state2)
            assert state2 is not None
            self.assertEqual(state2["selected_indices"], [0, 1])

            clear_gui_heartbeat(pid=os.getpid(), root=root)
            self.assertIsNone(read_gui_heartbeat(root=root))
            self.assertFalse(is_gui_alive(root=root))

    def test_gui_command_ack_roundtrip_and_pid_safety(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_gui_cmd_") as td:
            root = Path(td)
            with self.assertRaises(ValueError):
                write_gui_command("bad", "destroy", root=root)

            write_gui_command("req-a", "close", force=False, target_pid=12345, root=root)
            cmd = read_gui_command(root=root)
            self.assertIsNotNone(cmd)
            assert cmd is not None
            self.assertEqual(cmd["req_id"], "req-a")
            self.assertEqual(cmd["action"], "close")
            self.assertFalse(cmd["force"])
            self.assertEqual(cmd["target_pid"], 12345)

            # Scoped clear ignores mismatched req_id and removes matching req_id
            clear_gui_command(req_id="other-id", root=root)
            self.assertTrue(bridge_gui_cmd_path(root=root).is_file())
            clear_gui_command(req_id="req-a", root=root)
            self.assertFalse(bridge_gui_cmd_path(root=root).is_file())

            write_gui_command_ack(
                "req-a",
                status="refused_unsaved",
                pid=os.getpid(),
                message="Unsaved edits",
                dirty_documents=["slab.vasp"],
                root=root,
            )
            ack = wait_for_gui_command_ack("req-a", timeout_s=0.5, root=root)
            self.assertEqual(ack["status"], "refused_unsaved")
            self.assertEqual(ack["dirty_documents"], ["slab.vasp"])
            self.assertIsNotNone(read_gui_command_ack(root=root))
            self.assertTrue(bridge_gui_cmd_ack_path(root=root).is_file())

            # Safety: current PID and invalid PIDs must never be verified for force termination
            self.assertFalse(_pid_looks_like_atmos_gui(os.getpid()))
            self.assertFalse(_pid_looks_like_atmos_gui(0))
            self.assertFalse(_pid_looks_like_atmos_gui(-1))

            # Cmdline classifier rejects unrelated python jobs or commands mentioning 'atmos' in filenames
            self.assertTrue(_cmdline_is_atmos_gui("python -m atmos_studio.cli gui"))
            self.assertTrue(_cmdline_is_atmos_gui("/usr/local/bin/atmos-gui structure.cif"))
            self.assertTrue(_cmdline_is_atmos_gui("C:\\Atmos\\AtmosStudio.exe"))
            self.assertFalse(_cmdline_is_atmos_gui("python train_model.py"))
            self.assertFalse(_cmdline_is_atmos_gui("vim atmos.md"))

            # Start-token mismatch must always reject PID reuse before termination
            with patch("atmos_studio.core.spatial._pid_is_alive", return_value=True), patch(
                "atmos_studio.core.spatial._pid_create_time", return_value="99999"
            ):
                self.assertFalse(_pid_looks_like_atmos_gui(54321, expected_start_token="11111"))

    def test_heartbeat_rejects_nonfinite_or_future_ts_and_wait_validates_bounds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_gui_hb_bad_") as td:
            root = Path(td)
            hb_path = gui_heartbeat_path(root=root)
            for bad_ts in ("NaN", "Infinity", "-Infinity", "0.0", str(time.time() + 3600.0)):
                hb_path.write_text(
                    f'{{"pid": {os.getpid()}, "ts": {bad_ts}, "launched_by": "mcp"}}',
                    encoding="utf-8",
                )
                self.assertIsNone(read_gui_heartbeat(root=root), f"Must reject ts={bad_ts}")
                self.assertFalse(is_gui_alive(root=root))

            with self.assertRaises(ValueError):
                wait_for_gui_command_ack("req", timeout_s=float("nan"), root=root)
            with self.assertRaises(ValueError):
                wait_for_gui_command_ack("req", poll_s=0.0, root=root)

            # Exclusive launch lock blocks a second concurrent launcher while owner PID is live
            lp = acquire_gui_launch_lock(root=root)
            self.assertIsNotNone(lp)
            self.assertIsNone(acquire_gui_launch_lock(root=root))
            release_gui_launch_lock(lp)
            lp2 = acquire_gui_launch_lock(root=root)
            self.assertIsNotNone(lp2)
            release_gui_launch_lock(lp2)


class TestAtmosGuiMcpTool(unittest.TestCase):
    """MCP ``atmos_gui`` tool unit tests (no live Qt window spawned)."""

    def test_schema_validation_and_unknown_args(self) -> None:
        tool = next((t for t in MCP_TOOLS if t["name"] == "atmos_gui"), None)
        self.assertIsNotNone(tool)
        assert tool is not None
        self.assertEqual(tool["inputSchema"]["required"], ["action"])
        self.assertIn("headless by default", tool["description"].lower())

        edit_tool = next(t for t in MCP_TOOLS if t["name"] == "atmos_edit")
        ops_item = edit_tool["inputSchema"]["properties"]["ops"]["items"]
        self.assertIn("kind", ops_item.get("properties", {}))
        self.assertIn("params", ops_item.get("properties", {}))
        self.assertEqual(ops_item.get("required"), ["kind"])

        bad_action = _call_mcp("atmos_gui", {"action": "reboot"})
        self.assertTrue(bad_action["isError"])

        bad_wait_bool = _call_mcp("atmos_gui", {"action": "status", "wait_s": True})
        self.assertTrue(bad_wait_bool["isError"])

        bad_wait_range = _call_mcp("atmos_gui", {"action": "status", "wait_s": 99.0})
        self.assertTrue(bad_wait_range["isError"])

        bad_path = _call_mcp("atmos_gui", {"action": "open", "path": "nonexistent_structure_xyz.vasp"})
        self.assertTrue(bad_path["isError"])

        bad_arg = _call_mcp("atmos_gui", {"action": "status", "forc": True})
        self.assertTrue(bad_arg["isError"])
        self.assertIn("force", bad_arg["content"][0]["text"])

        bad_style_json = _call_mcp("atmos_gui", {"action": "open", "style": "missing_style.style.json"})
        self.assertTrue(bad_style_json["isError"])

        bad_view_json = _call_mcp("atmos_gui", {"action": "open", "view": "missing_view.view.json"})
        self.assertTrue(bad_view_json["isError"])

    def test_launch_command_adds_gui_subcommand_for_cli_entrypoint(self) -> None:
        co = (EXAMPLES_DIR / "co_on_pt111.vasp").resolve()
        with patch("atmos_studio.cli._resolve_gui_exe", return_value=Path("/usr/local/bin/atmos-studio")):
            cmd = _resolve_gui_launch_command(path=co, style="studio", view="iso")
            self.assertEqual(cmd[:2], [str(Path("/usr/local/bin/atmos-studio")), "gui"])
            self.assertIn(str(co), cmd)
            self.assertIn("--style", cmd)
            self.assertIn("--view", cmd)
        with patch("atmos_studio.cli._resolve_gui_exe", return_value=Path("C:/Atmos/AtmosStudio.exe")):
            cmd2 = _resolve_gui_launch_command(path=co)
            self.assertEqual(cmd2, [str(Path("C:/Atmos/AtmosStudio.exe")), str(co)])

    def test_status_focus_and_close_when_not_running(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_mcp_gui_dead_") as td, patch.object(
            Path, "home", return_value=Path(td)
        ), patch.object(Path, "cwd", return_value=Path(td)):
            st = _call_mcp("atmos_gui", {"action": "status"})
            self.assertFalse(st["isError"])
            data = json.loads(st["content"][0]["text"])
            self.assertFalse(data["gui_alive"])
            self.assertEqual(data["gui_mode"], "headless")
            self.assertIsNone(data["pid"])
            self.assertEqual(data["open_documents"], [])

            # Local .atmos-profile.json gui_mode surfaces in atmos_gui(status)
            proj_dir = Path(td) / "interactive_study"
            proj_dir.mkdir()
            (proj_dir / ".atmos-profile.json").write_text('{"gui_mode":"on_edit"}', encoding="utf-8")
            sample = proj_dir / "s.xyz"
            sample.write_text("1\ntest\nPt 0 0 0\n", encoding="utf-8")
            st_local = _call_mcp("atmos_gui", {"action": "status", "path": str(sample)})
            self.assertFalse(st_local["isError"])
            self.assertEqual(json.loads(st_local["content"][0]["text"])["gui_mode"], "on_edit")

            foc = _call_mcp("atmos_gui", {"action": "focus"})
            self.assertFalse(foc["isError"])
            self.assertEqual(json.loads(foc["content"][0]["text"])["status"], "not_running")

            cl = _call_mcp("atmos_gui", {"action": "close"})
            self.assertFalse(cl["isError"])
            cl_data = json.loads(cl["content"][0]["text"])
            self.assertEqual(cl_data["status"], "not_running")
            self.assertFalse(cl_data["closed"])

    def test_open_rejects_headless_linux_without_display(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_mcp_gui_headless_") as td, patch.object(
            Path, "home", return_value=Path(td)
        ), patch.object(sys, "platform", "linux"), patch.dict(
            os.environ, {"DISPLAY": "", "WAYLAND_DISPLAY": "", "QT_QPA_PLATFORM": ""}, clear=False
        ):
            self.assertFalse(_has_gui_display())
            res = _call_mcp("atmos_gui", {"action": "open"})
            self.assertTrue(res["isError"])
            self.assertIn("DISPLAY", res["content"][0]["text"])

    def test_open_cold_launch_detached_and_heartbeat_ready(self) -> None:
        co = (EXAMPLES_DIR / "co_on_pt111.vasp").resolve()
        with tempfile.TemporaryDirectory(prefix="atmos_mcp_gui_launch_") as td, patch.object(
            Path, "home", return_value=Path(td)
        ):
            captured: dict[str, object] = {}

            def _fake_popen(cmd, **kwargs):
                captured["cmd"] = list(cmd)
                captured["kwargs"] = dict(kwargs)
                # Simulate the newly spawned GUI writing its heartbeat right after startup
                write_gui_heartbeat(
                    pid=os.getpid(),
                    active_path=co,
                    launched_by="mcp",
                    open_documents=[co.name],
                    dirty_documents=[],
                    pid_start_token="test-start",
                )
                proc = MagicMock()
                proc.pid = os.getpid()
                proc.poll.return_value = None
                return proc

            with patch("atmos_studio.mcp_server._has_gui_display", return_value=True), patch(
                "atmos_studio.mcp_server._resolve_gui_launch_command", return_value=["AtmosStudio.exe", str(co)]
            ), patch("atmos_studio.mcp_server.subprocess.Popen", side_effect=_fake_popen):
                res = _call_mcp("atmos_gui", {"action": "open", "path": str(co), "wait_s": 2.0})
                self.assertFalse(res["isError"], res["content"][0]["text"])
                data = json.loads(res["content"][0]["text"])
                self.assertEqual(data["status"], "opened")
                self.assertTrue(data["gui_alive"])
                self.assertTrue(data["launched"])
                self.assertEqual(data["launched_by"], "mcp")
                self.assertEqual(data["pid"], os.getpid())

                # Verify MCP stdio isolation and ATMOS_LAUNCHED_BY=mcp env marker
                kw = captured["kwargs"]
                assert isinstance(kw, dict)
                self.assertEqual(kw["stdin"], subprocess.DEVNULL)
                self.assertEqual(kw["stdout"], subprocess.DEVNULL)
                self.assertEqual(kw["stderr"], subprocess.DEVNULL)
                self.assertTrue(kw["close_fds"])
                self.assertEqual(kw["env"]["ATMOS_LAUNCHED_BY"], "mcp")

    def test_open_early_crash_raises_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_mcp_gui_crash_") as td, patch.object(
            Path, "home", return_value=Path(td)
        ):
            proc = MagicMock()
            proc.pid = 999999
            proc.poll.return_value = 1
            proc.returncode = 1
            with patch("atmos_studio.mcp_server._has_gui_display", return_value=True), patch(
                "atmos_studio.mcp_server._resolve_gui_launch_command", return_value=["AtmosStudio.exe"]
            ), patch("atmos_studio.mcp_server.subprocess.Popen", return_value=proc):
                res = _call_mcp("atmos_gui", {"action": "open", "wait_s": 1.0})
                self.assertTrue(res["isError"])
                self.assertIn("exited immediately", res["content"][0]["text"])

    def test_open_reuses_running_instance_without_spawning_duplicate(self) -> None:
        co = (EXAMPLES_DIR / "co_on_pt111.vasp").resolve()
        with tempfile.TemporaryDirectory(prefix="atmos_mcp_gui_reuse_") as td, patch.object(
            Path, "home", return_value=Path(td)
        ):
            write_gui_heartbeat(pid=os.getpid(), active_path=None, launched_by="user")

            def _fake_wait(req_id: str, **_kw):
                return {"req_id": req_id, "status": "ok", "pid": os.getpid(), "active_path": str(co)}

            with patch("atmos_studio.mcp_server.subprocess.Popen", side_effect=AssertionError("Must not spawn duplicate GUI")), patch(
                "atmos_studio.core.spatial.wait_for_gui_command_ack", side_effect=_fake_wait
            ):
                res = _call_mcp("atmos_gui", {"action": "open", "path": str(co), "wait_s": 1.0})
                self.assertFalse(res["isError"], res["content"][0]["text"])
                data = json.loads(res["content"][0]["text"])
                self.assertEqual(data["status"], "already_running")
                self.assertFalse(data["launched"])
                self.assertEqual(data["pid"], os.getpid())

                # wait_s=0.0 on running instance reports 'sent' (not false 'already_running' confirmation)
                res_async = _call_mcp("atmos_gui", {"action": "open", "path": str(co), "wait_s": 0.0})
                self.assertFalse(res_async["isError"])
                self.assertEqual(json.loads(res_async["content"][0]["text"])["status"], "sent")

    def test_open_waits_when_concurrent_launch_lock_held(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_mcp_gui_lock_") as td, patch.object(
            Path, "home", return_value=Path(td)
        ):
            lock_p = acquire_gui_launch_lock()
            self.assertIsNotNone(lock_p)
            try:
                with patch(
                    "atmos_studio.mcp_server.subprocess.Popen",
                    side_effect=AssertionError("Must not spawn while launch lock is held"),
                ):
                    res = _call_mcp("atmos_gui", {"action": "open", "wait_s": 0.0})
                    self.assertFalse(res["isError"])
                    data = json.loads(res["content"][0]["text"])
                    self.assertEqual(data["status"], "launching")
                    self.assertFalse(data["launched"])
            finally:
                release_gui_launch_lock(lock_p)

    def test_close_surfaces_error_ack_and_refused_busy_and_async_request(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_mcp_gui_err_") as td, patch.object(
            Path, "home", return_value=Path(td)
        ):
            fake_pid = 424243
            with patch("atmos_studio.core.spatial._pid_is_alive", return_value=True):
                write_gui_heartbeat(pid=fake_pid, launched_by="mcp", pid_start_token="tok-1")
                with patch(
                    "atmos_studio.core.spatial.wait_for_gui_command_ack",
                    return_value={"status": "error", "pid": fake_pid, "message": "Boom"},
                ):
                    res_err = _call_mcp("atmos_gui", {"action": "close", "force": False, "wait_s": 1.0})
                    self.assertFalse(res_err["isError"])
                    d_err = json.loads(res_err["content"][0]["text"])
                    self.assertEqual(d_err["status"], "error")
                    self.assertEqual(d_err["message"], "Boom")
                    self.assertFalse(d_err["closed"])

                with patch(
                    "atmos_studio.core.spatial.wait_for_gui_command_ack",
                    return_value={"status": "refused_busy", "pid": fake_pid, "message": "Exporting"},
                ):
                    res_busy = _call_mcp("atmos_gui", {"action": "close", "force": False, "wait_s": 1.0})
                    self.assertFalse(res_busy["isError"])
                    self.assertEqual(json.loads(res_busy["content"][0]["text"])["status"], "refused_busy")

                res_zero = _call_mcp("atmos_gui", {"action": "close", "wait_s": 0.0})
                self.assertFalse(res_zero["isError"])
                self.assertEqual(json.loads(res_zero["content"][0]["text"])["status"], "closing_requested")

    def test_close_refused_unsaved_and_force_terminate_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_mcp_gui_close_") as td, patch.object(
            Path, "home", return_value=Path(td)
        ):
            fake_pid = 424242
            with patch("atmos_studio.core.spatial._pid_is_alive", return_value=True):
                write_gui_heartbeat(
                    pid=fake_pid,
                    launched_by="user",
                    open_documents=["slab.vasp"],
                    dirty_documents=["slab.vasp"],
                )
                with patch(
                    "atmos_studio.core.spatial.wait_for_gui_command_ack",
                    return_value={
                        "status": "refused_unsaved",
                        "pid": fake_pid,
                        "dirty_documents": ["slab.vasp"],
                        "message": "Unsaved edits in slab.vasp",
                    },
                ):
                    res = _call_mcp("atmos_gui", {"action": "close", "force": False, "wait_s": 1.0})
                    self.assertFalse(res["isError"])
                    data = json.loads(res["content"][0]["text"])
                    self.assertEqual(data["status"], "refused_unsaved")
                    self.assertFalse(data["closed"])
                    self.assertEqual(data["dirty_documents"], ["slab.vasp"])

            # Force close fallback when GUI is unresponsive (timeout on graceful ack)
            alive_state = {"alive": True}

            def _alive_fn(pid: int) -> bool:
                return alive_state["alive"] if pid == fake_pid else False

            def _term_fn(pid: int) -> bool:
                if pid == fake_pid:
                    alive_state["alive"] = False
                    return True
                return False

            with patch("atmos_studio.core.spatial._pid_is_alive", side_effect=_alive_fn), patch(
                "atmos_studio.core.spatial._pid_looks_like_atmos_gui", return_value=True
            ), patch("atmos_studio.core.spatial._terminate_pid", side_effect=_term_fn), patch(
                "atmos_studio.core.spatial.wait_for_gui_command_ack",
                return_value={"status": "timeout", "pid": fake_pid},
            ):
                res2 = _call_mcp("atmos_gui", {"action": "close", "force": True, "wait_s": 0.2})
                self.assertFalse(res2["isError"], res2["content"][0]["text"])
                data2 = json.loads(res2["content"][0]["text"])
                self.assertEqual(data2["status"], "force_closed")
                self.assertTrue(data2["closed"])
                self.assertTrue(data2["forced"])
                self.assertIsNone(read_gui_heartbeat())


class TestAtmosGuiWindowEndToEnd(unittest.TestCase):
    """Real offscreen AtomicStudioQtWindow tests for gui_cmd open, focus, dirty guard, and clean close."""

    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_gui_window_handles_open_focus_unsaved_refusal_and_force_close(self) -> None:
        from PySide6.QtWidgets import QMessageBox
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        co = (EXAMPLES_DIR / "co_on_pt111.vasp").resolve()
        cu = (EXAMPLES_DIR / "fcc_cu_bulk.cif").resolve()

        with tempfile.TemporaryDirectory(prefix="atmos_gui_e2e_") as td, patch.object(
            Path, "home", return_value=Path(td)
        ), patch.dict(os.environ, {"ATMOS_LAUNCHED_BY": "mcp"}, clear=False):
            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            win.resize(1200, 800)
            win.show()
            self.app.processEvents()
            try:
                # 1. Enriched heartbeat reflects MCP origin and clean Welcome state
                win._refresh_mcp_heartbeat()
                hb = read_gui_heartbeat()
                self.assertIsNotNone(hb)
                assert hb is not None
                self.assertEqual(hb["launched_by"], "mcp")
                self.assertEqual(hb["open_documents"], [])
                self.assertFalse(hb["has_unsaved_changes"])

                # 2. Mismatched target_pid, stale ts, zero ts, and NaN ts commands are ignored
                write_gui_command("wrong-pid", "close", force=True, target_pid=os.getpid() + 99999)
                win._poll_mcp_gui_command()
                self.assertFalse(win._closing)
                clear_gui_command()

                for bad_id, bad_ts in (("stale-ts", str(time.time() - 120.0)), ("zero-ts", "0.0"), ("nan-ts", "NaN")):
                    bridge_gui_cmd_path().write_text(
                        f'{{"req_id":"{bad_id}","action":"close","force":true,"target_pid":{os.getpid()},"ts":{bad_ts}}}',
                        encoding="utf-8",
                    )
                    win._poll_mcp_gui_command()
                    self.assertFalse(win._closing, f"Must ignore command {bad_id}")
                    self.assertFalse(bridge_gui_cmd_path().is_file())

                # 3. Open first file via gui_cmd on Welcome screen
                write_gui_command("req-open-1", "open", path=co, target_pid=os.getpid())
                win._poll_mcp_gui_command()
                ack1 = read_gui_command_ack()
                self.assertIsNotNone(ack1)
                assert ack1 is not None
                self.assertEqual(ack1["req_id"], "req-open-1")
                self.assertEqual(ack1["status"], "ok")
                self.assertTrue(_wait_until(self.app, lambda: win._structure_cache is not None))

                # 4. Mark tab 0 dirty (in-place supercell) -> heartbeat reports unsaved edits
                win.build_operations_panel.btn_supercell.click()
                self.app.processEvents()
                self.assertTrue(win.doc.dirty)
                win._refresh_mcp_heartbeat()
                hb_dirty = read_gui_heartbeat()
                assert hb_dirty is not None
                self.assertTrue(hb_dirty["has_unsaved_changes"])
                self.assertIn("co_on_pt111.vasp", hb_dirty["dirty_documents"])

                # 5. Opening a second file opens a new tab with style/view forwarding without clobbering dirty tab 0
                style_p = str((REPO_ROOT / "atmos_studio" / "styles" / "default.json").resolve())
                with patch.object(win, "open_in_new_tab", wraps=win.open_in_new_tab) as spy_new_tab:
                    write_gui_command("req-open-2", "open", path=cu, style=style_p, target_pid=os.getpid())
                    win._poll_mcp_gui_command()
                    spy_new_tab.assert_called_once()
                    self.assertEqual(spy_new_tab.call_args.kwargs.get("style_override"), style_p)
                ack2 = read_gui_command_ack()
                assert ack2 is not None
                self.assertEqual(ack2["req_id"], "req-open-2")
                self.assertEqual(ack2["status"], "ok")
                self.assertTrue(_wait_until(self.app, lambda: len(win.open_documents) == 2 and win._structure_cache is not None))

                # 6. Pure focus on already-open clean tab 1 must NOT reload or clear disabled_layers
                win.doc.disabled_layers.add(2)
                write_gui_command("req-focus-tab", "focus", path=cu, target_pid=os.getpid())
                win._poll_mcp_gui_command()
                ack_ft = read_gui_command_ack()
                assert ack_ft is not None
                self.assertEqual(ack_ft["req_id"], "req-focus-tab")
                self.assertEqual(ack_ft["status"], "ok")
                self.assertIn(2, win.doc.disabled_layers)

                # 7. Reloading dirty tab 0 via open(force=False) refuses instead of silently returning ok
                write_gui_command("req-reload-dirty", "open", path=co, force=False, target_pid=os.getpid())
                win._poll_mcp_gui_command()
                ack_rd = read_gui_command_ack()
                assert ack_rd is not None
                self.assertEqual(ack_rd["req_id"], "req-reload-dirty")
                self.assertEqual(ack_rd["status"], "refused_unsaved")

                # 8. Tab-cap refusal when open_in_new_tab returns False while active tab (tab 0) is dirty
                neb = (EXAMPLES_DIR / "05_neb_diffusion_5frames.xyz").resolve()
                with patch.object(win, "open_in_new_tab", return_value=False):
                    write_gui_command("req-cap", "open", path=neb, force=False, target_pid=os.getpid())
                    win._poll_mcp_gui_command()
                    ack_cap = read_gui_command_ack()
                    assert ack_cap is not None
                    self.assertEqual(ack_cap["req_id"], "req-cap")
                    self.assertEqual(ack_cap["status"], "refused_unsaved")

                # 9. Animation export busy guard on close(force=False), pathless style override, and deferred closeEvent
                win._exporting_animation = True
                win._render_cancelled = False
                write_gui_command("req-busy-style", "open", style="studio", target_pid=os.getpid())
                win._poll_mcp_gui_command()
                ack_bs = read_gui_command_ack()
                assert ack_bs is not None
                self.assertEqual(ack_bs["req_id"], "req-busy-style")
                self.assertEqual(ack_bs["status"], "refused_busy")
                write_gui_command("req-busy-close", "close", force=False, target_pid=os.getpid())
                win._poll_mcp_gui_command()
                ack_bc = read_gui_command_ack()
                assert ack_bc is not None
                self.assertEqual(ack_bc["req_id"], "req-busy-close")
                self.assertEqual(ack_bc["status"], "refused_busy")
                # Even with _mcp_force_close=True, closeEvent defers teardown while _exporting_animation is True
                win._mcp_force_close = True
                win.close()
                self.assertFalse(win._closing)
                self.assertTrue(win._render_cancelled)
                win._mcp_force_close = False
                win._exporting_animation = False

                # 10. Focus command without path acks cleanly
                write_gui_command("req-focus", "focus", target_pid=os.getpid())
                win._poll_mcp_gui_command()
                ack_f = read_gui_command_ack()
                assert ack_f is not None
                self.assertEqual(ack_f["req_id"], "req-focus")
                self.assertEqual(ack_f["status"], "ok")

                # 11. Graceful close (force=False) refuses because tab 0 has unsaved edits — NO modal QMessageBox!
                with patch.object(QMessageBox, "question", side_effect=AssertionError("Must not pop blocking modal")):
                    write_gui_command("req-close-refuse", "close", force=False, target_pid=os.getpid())
                    win._poll_mcp_gui_command()
                    self.app.processEvents()
                    ack_r = read_gui_command_ack()
                    assert ack_r is not None
                    self.assertEqual(ack_r["req_id"], "req-close-refuse")
                    self.assertEqual(ack_r["status"], "refused_unsaved")
                    self.assertIn("co_on_pt111.vasp", ack_r["dirty_documents"])
                    self.assertFalse(win._closing)

                    # 12. Force close (force=True) acks 'closing', closes cleanly without modal, and clears heartbeat
                    write_gui_command("req-close-force", "close", force=True, target_pid=os.getpid())
                    win._poll_mcp_gui_command()
                    ack_c = read_gui_command_ack()
                    assert ack_c is not None
                    self.assertEqual(ack_c["req_id"], "req-close-force")
                    self.assertEqual(ack_c["status"], "closing")
                    self.assertTrue(_wait_until(self.app, lambda: win._closing, timeout_s=3.0))
                    self.assertIsNone(read_gui_heartbeat())
            finally:
                if not win._closing:
                    win._mcp_force_close = True
                    win.close()
                    self.app.processEvents()

    def test_gui_window_clean_close_without_force_exits_and_clears_heartbeat(self) -> None:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        with tempfile.TemporaryDirectory(prefix="atmos_gui_clean_close_") as td, patch.object(
            Path, "home", return_value=Path(td)
        ):
            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            win.show()
            self.app.processEvents()
            try:
                win._refresh_mcp_heartbeat()
                self.assertIsNotNone(read_gui_heartbeat())
                write_gui_command("req-clean-close", "close", force=False, target_pid=os.getpid())
                win._poll_mcp_gui_command()
                ack = read_gui_command_ack()
                assert ack is not None
                self.assertEqual(ack["req_id"], "req-clean-close")
                self.assertEqual(ack["status"], "closing")
                self.assertTrue(_wait_until(self.app, lambda: win._closing, timeout_s=3.0))
                self.assertIsNone(read_gui_heartbeat())
            finally:
                if not win._closing:
                    win._mcp_force_close = True
                    win.close()
                    self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
