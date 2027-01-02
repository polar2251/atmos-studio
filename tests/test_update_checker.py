"""Unit & integration tests for ATMOS release update notifications, `atmos update`, MCP/GUI hooks, and shared bundle version alerts."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any
import unittest
from unittest import mock
import urllib.error

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from atmos_studio import __version__ as ATMOS_VERSION
from atmos_studio.cli import main as atmos_cli_main
from atmos_studio.core.update_checker import (
    CACHE_TTL_SECONDS,
    GITHUB_RELEASES_URL,
    check_for_update,
    detect_install_kind,
    detect_installed_agent_skills,
    is_newer_version,
    load_update_cache,
    maybe_emit_cli_update_notice,
    parse_semver,
    peek_cached_update,
    save_update_cache,
    update_cache_path,
)
from atmos_studio.mcp_server import (
    MCP_TOOLS,
    _maybe_attach_mcp_update_notice,
    _reset_mcp_update_notice_for_tests,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REVIEW_SCRIPT = REPO_ROOT / "skills" / "atmos-review" / "scripts" / "review_bank.py"


class _FakeHttpResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *exc: Any) -> None:
        return None


class _FakeTtyStream(io.StringIO):
    def __init__(self, *, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


class TestUpdateChecker(unittest.TestCase):
    def test_semver_parsing_and_prerelease_rejection(self) -> None:
        self.assertEqual(parse_semver("0.1.2"), (0, 1, 2))
        self.assertEqual(parse_semver("v1.2.3"), (1, 2, 3))
        self.assertIsNone(parse_semver("0.1.2-rc1"))
        self.assertIsNone(parse_semver("0.1.2a1"))
        self.assertIsNone(parse_semver("invalid"))
        self.assertTrue(is_newer_version("v0.1.2", "0.1.1"))
        self.assertTrue(is_newer_version("0.2.0", "0.1.9"))
        self.assertFalse(is_newer_version("0.1.1", "0.1.1"))
        self.assertFalse(is_newer_version("0.1.0", "0.1.1"))
        self.assertFalse(is_newer_version("0.2.0-beta1", "0.1.1"))

    def test_unset_home_container_safety(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"ATMOS_UPDATE_CACHE": "", "ATMOS_FORCE_UPDATE_CHECK": "1"},
            clear=False,
        ), mock.patch("pathlib.Path.home", side_effect=RuntimeError("HOME unset")):
            self.assertIsNone(update_cache_path())
            self.assertEqual(
                detect_installed_agent_skills(),
                {"targets": [], "review_targets": [], "with_review": False, "any_installed": False},
            )
            self.assertEqual(load_update_cache(), {})
            save_update_cache({"latest_version": "9.9.9", "checked_at": time.time()})
            self.assertIsNone(peek_cached_update())
            tty_s = _FakeTtyStream(tty=True)
            self.assertIsNone(maybe_emit_cli_update_notice(stream=tty_s))
            self.assertEqual(tty_s.getvalue(), "")

    def test_cache_ttl_expiry_nan_recovery_url_sanitization_pypi_fallback_and_offline_backoff(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_upd_") as td:
            cache_p = Path(td) / "update_check.json"
            calls: list[str] = []

            def _fake_urlopen(req: Any, timeout: float = 1.8) -> _FakeHttpResponse:
                calls.append(req.full_url)
                return _FakeHttpResponse(
                    {
                        "tag_name": "v9.9.9",
                        "html_url": "https://evil.example/phishing",
                        "draft": False,
                        "prerelease": False,
                        "published_at": "2027-01-02T00:00:00Z",
                    }
                )

            with mock.patch.dict(
                os.environ,
                {"ATMOS_UPDATE_CACHE": str(cache_p), "ATMOS_FORCE_UPDATE_CHECK": "1"},
                clear=False,
            ), mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                r1 = check_for_update(current_version="0.1.1")
                self.assertTrue(r1["checked"])
                self.assertTrue(r1["update_available"])
                self.assertEqual(r1["latest_version"], "9.9.9")
                # Untrusted external URL must be sanitized to official GitHub releases URL
                self.assertEqual(r1["release_url"], GITHUB_RELEASES_URL)
                self.assertEqual(len(calls), 1)

                # Within 24h TTL: zero additional HTTP requests
                r2 = check_for_update(current_version="0.1.1")
                self.assertFalse(r2["checked"])
                self.assertTrue(r2["update_available"])
                self.assertEqual(len(calls), 1)

                # Dynamic comparison: after user upgrades to 9.9.9, cached 9.9.9 immediately reports up-to-date
                r_upgraded = check_for_update(current_version="9.9.9")
                self.assertFalse(r_upgraded["update_available"])
                p_upgraded = peek_cached_update(current_version="9.9.9")
                assert p_upgraded is not None
                self.assertFalse(p_upgraded["update_available"])

                # Expired TTL (> 24h) returns None on peek_cached_update and triggers fresh network fetch
                save_update_cache(
                    {
                        "latest_version": "9.9.0",
                        "release_url": GITHUB_RELEASES_URL,
                        "checked_at": time.time() - (CACHE_TTL_SECONDS + 120.0),
                        "error": False,
                    }
                )
                self.assertIsNone(peek_cached_update(current_version="0.1.1"))
                r_exp = check_for_update(current_version="0.1.1")
                self.assertTrue(r_exp["checked"])
                self.assertEqual(r_exp["latest_version"], "9.9.9")
                self.assertEqual(len(calls), 2)

                # NaN / future clock-skew timestamp recovers cleanly instead of caching forever
                cache_p.write_text('{"latest_version": "9.9.0", "checked_at": "NaN", "error": false}\n', encoding="utf-8")
                self.assertIsNone(peek_cached_update(current_version="0.1.1"))
                r_nan = check_for_update(current_version="0.1.1")
                self.assertTrue(r_nan["checked"])
                self.assertEqual(len(calls), 3)

                save_update_cache({"latest_version": "9.9.0", "checked_at": time.time() + 7200.0, "error": False})
                self.assertIsNone(peek_cached_update(current_version="0.1.1"))
                r_skew = check_for_update(current_version="0.1.1")
                self.assertTrue(r_skew["checked"])
                self.assertEqual(len(calls), 4)

            # GitHub 403 rate-limit OR prerelease/draft -> PyPI JSON fallback
            cache_pypi = Path(td) / "pypi_cache.json"

            def _gh_prerelease_pypi_ok(req: Any, timeout: float = 1.8) -> _FakeHttpResponse:
                if "api.github.com" in req.full_url:
                    return _FakeHttpResponse(
                        {"tag_name": "v9.9.9-rc1", "html_url": GITHUB_RELEASES_URL, "draft": False, "prerelease": True}
                    )
                return _FakeHttpResponse({"info": {"version": "9.9.8"}})

            with mock.patch.dict(
                os.environ,
                {"ATMOS_UPDATE_CACHE": str(cache_pypi), "ATMOS_FORCE_UPDATE_CHECK": "1"},
                clear=False,
            ), mock.patch("urllib.request.urlopen", side_effect=_gh_prerelease_pypi_ok):
                rp = check_for_update(current_version="0.1.1")
                self.assertTrue(rp["update_available"])
                self.assertEqual(rp["latest_version"], "9.9.8")
                self.assertEqual(rp["source"], "pypi")

            # Offline / yanked failure caches 1-hour negative backoff and suppresses stale `latest_version`
            cache_off = Path(td) / "offline_cache.json"
            cache_off.write_text(
                json.dumps({"latest_version": "9.9.9", "checked_at": 1.0, "error": False}),
                encoding="utf-8",
            )
            off_calls = 0

            def _always_offline(req: Any, timeout: float = 1.8) -> _FakeHttpResponse:
                nonlocal off_calls
                off_calls += 1
                raise urllib.error.URLError("network unreachable")

            with mock.patch.dict(
                os.environ,
                {"ATMOS_UPDATE_CACHE": str(cache_off), "ATMOS_FORCE_UPDATE_CHECK": "1"},
                clear=False,
            ), mock.patch("urllib.request.urlopen", side_effect=_always_offline):
                ro1 = check_for_update(current_version="0.1.1")
                self.assertFalse(ro1["update_available"])
                self.assertIsNone(ro1["latest_version"])
                first_call_count = off_calls
                self.assertGreaterEqual(first_call_count, 1)
                ro2 = check_for_update(current_version="0.1.1")
                self.assertFalse(ro2["update_available"])
                self.assertEqual(off_calls, first_call_count)

    def test_cli_tty_notice_json_suppression_and_mcp_one_shot_injection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_notice_") as td:
            cache_p = Path(td) / "cache.json"
            base_ts = time.time()
            with mock.patch.dict(
                os.environ,
                {"ATMOS_UPDATE_CACHE": str(cache_p), "ATMOS_FORCE_UPDATE_CHECK": "1"},
                clear=False,
            ):
                save_update_cache(
                    {
                        "latest_version": "9.9.9",
                        "release_url": GITHUB_RELEASES_URL,
                        "checked_at": base_ts,
                        "error": False,
                    }
                )

                # Non-TTY stderr receives zero output
                non_tty = _FakeTtyStream(tty=False)
                self.assertIsNone(maybe_emit_cli_update_notice(stream=non_tty, now_ts=base_ts + 5.0))
                self.assertEqual(non_tty.getvalue(), "")

                # Interactive TTY stderr prints once, then suppresses for 24h
                tty_s = _FakeTtyStream(tty=True)
                n1 = maybe_emit_cli_update_notice(stream=tty_s, now_ts=base_ts + 10.0)
                self.assertIsNotNone(n1)
                self.assertIn("v9.9.9", tty_s.getvalue())
                self.assertIsNone(maybe_emit_cli_update_notice(stream=tty_s, now_ts=base_ts + 500.0))

                # `atmos <cmd> --json` must NEVER write an update notice even on interactive TTY stderr
                save_update_cache(
                    {
                        "latest_version": "9.9.9",
                        "release_url": GITHUB_RELEASES_URL,
                        "checked_at": base_ts,
                        "error": False,
                    }
                )
                tty_err_json = _FakeTtyStream(tty=True)
                out_json = io.StringIO()
                with mock.patch("sys.stderr", tty_err_json), mock.patch("sys.stdout", out_json):
                    rc_j = atmos_cli_main(["build", "polymer", "--list-monomers", "--json"])
                self.assertEqual(rc_j, 0)
                self.assertEqual(tty_err_json.getvalue(), "")

                # Non-JSON `atmos styles` on interactive TTY emits the 1-line stderr notice without touching stdout
                tty_err_plain = _FakeTtyStream(tty=True)
                out_plain = io.StringIO()
                with mock.patch("sys.stderr", tty_err_plain), mock.patch("sys.stdout", out_plain):
                    rc_p = atmos_cli_main(["styles"])
                self.assertEqual(rc_p, 0)
                self.assertIn("v9.9.9", tty_err_plain.getvalue())
                self.assertNotIn("v9.9.9", out_plain.getvalue())

                # MCP attaches `update_notice` once per session into the JSON text block without changing MCP_TOOLS
                self.assertEqual(len(MCP_TOOLS), 9)
                _reset_mcp_update_notice_for_tests()
                try:
                    c1 = _maybe_attach_mcp_update_notice(
                        [{"type": "image", "data": "AA==", "mimeType": "image/png"}, {"type": "text", "text": '{"ok":true}'}]
                    )
                    self.assertEqual(len(c1), 2)
                    d1 = json.loads(c1[1]["text"])
                    self.assertTrue(d1["ok"])
                    self.assertIn("v9.9.9", d1["update_notice"])

                    # Second MCP call in the same session stays clean
                    c2 = _maybe_attach_mcp_update_notice([{"type": "text", "text": '{"ok":true}'}])
                    self.assertNotIn("update_notice", json.loads(c2[0]["text"]))
                finally:
                    _reset_mcp_update_notice_for_tests()

    def test_detect_skills_and_atmos_update_modes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_cmd_upd_") as td:
            tdp = Path(td)
            fake_home = tdp / "home"
            (fake_home / ".gemini" / "config" / "plugins" / "atmos-studio" / "skills" / "atmos").mkdir(parents=True)
            (fake_home / ".gemini" / "config" / "plugins" / "atmos-studio" / "skills" / "atmos" / "SKILL.md").write_text("x", encoding="utf-8")
            (fake_home / ".gemini" / "config" / "plugins" / "atmos-studio" / "skills" / "atmos-review").mkdir(parents=True)
            (fake_home / ".gemini" / "config" / "plugins" / "atmos-studio" / "skills" / "atmos-review" / "SKILL.md").write_text("x", encoding="utf-8")
            (fake_home / ".codex" / "skills" / "atmos").mkdir(parents=True)
            (fake_home / ".codex" / "skills" / "atmos" / "SKILL.md").write_text("x", encoding="utf-8")

            det = detect_installed_agent_skills(fake_home)
            self.assertEqual(det["targets"], ["antigravity", "codex"])
            self.assertEqual(det["review_targets"], ["antigravity"])
            self.assertTrue(det["with_review"])
            self.assertEqual(detect_install_kind(REPO_ROOT), "editable")
            self.assertEqual(detect_install_kind(tdp), "pip")

            cache_p = tdp / "upd_cache.json"

            def _fake_curr_resp(req: Any, timeout: float = 4.0) -> _FakeHttpResponse:
                return _FakeHttpResponse(
                    {"tag_name": f"v{ATMOS_VERSION}", "html_url": GITHUB_RELEASES_URL, "draft": False, "prerelease": False}
                )

            def _newer_resp(req: Any, timeout: float = 4.0) -> _FakeHttpResponse:
                return _FakeHttpResponse({"tag_name": "v9.9.9", "html_url": GITHUB_RELEASES_URL, "draft": False, "prerelease": False})

            # 1. `atmos update --check --json`
            buf = io.StringIO()
            with mock.patch.dict(os.environ, {"ATMOS_UPDATE_CACHE": str(cache_p)}, clear=False), mock.patch(
                "urllib.request.urlopen", side_effect=_fake_curr_resp
            ), mock.patch("sys.stdout", buf):
                rc = atmos_cli_main(["update", "--check", "--json"])
            self.assertEqual(rc, 0)
            chk = json.loads(buf.getvalue())
            self.assertEqual(chk["current_version"], ATMOS_VERSION)
            self.assertFalse(chk["update_available"])

            # 2. Frozen standalone binary mode makes zero pip calls
            buf_frz = io.StringIO()
            with mock.patch.dict(os.environ, {"ATMOS_UPDATE_CACHE": str(cache_p)}, clear=False), mock.patch(
                "urllib.request.urlopen", side_effect=_fake_curr_resp
            ), mock.patch.object(sys, "frozen", True, create=True), mock.patch("sys.stdout", buf_frz):
                rc_frz = atmos_cli_main(["update", "--json"])
            self.assertEqual(rc_frz, 0)
            self.assertEqual(json.loads(buf_frz.getvalue())["package_action"], "manual_installer")

            # 3. Default `editable` git checkout skips pip wheel overwrite while still syncing detected skills
            buf_ed = io.StringIO()
            ed_cmds: list[list[str]] = []

            def _fake_ed_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                ed_cmds.append(list(cmd))
                out = f"{ATMOS_VERSION}\n" if "-c" in cmd else ""
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

            with mock.patch.dict(os.environ, {"ATMOS_UPDATE_CACHE": str(cache_p)}, clear=False), mock.patch(
                "urllib.request.urlopen", side_effect=_newer_resp
            ), mock.patch("atmos_studio.cli.package_root", return_value=REPO_ROOT), mock.patch(
                "atmos_studio.core.update_checker.detect_installed_agent_skills", return_value=det
            ), mock.patch("subprocess.run", side_effect=_fake_ed_run), mock.patch("sys.stdout", buf_ed):
                rc_ed = atmos_cli_main(["update", "--json"])
            self.assertEqual(rc_ed, 0)
            ed_out = json.loads(buf_ed.getvalue())
            self.assertEqual(ed_out["package_action"], "skipped_editable")
            self.assertEqual(ed_out["skills_synced"], ["antigravity", "codex"])
            self.assertFalse(any("pip" in c for c in ed_cmds))
            self.assertTrue(any("--target" in c and "antigravity" in c and "--with-review" in c for c in ed_cmds))
            self.assertTrue(any("--target" in c and "codex" in c and "--with-review" not in c for c in ed_cmds))

            # 4. `atmos update --with-review` on an empty home directory installs all 3 default targets with review
            empty_det = detect_installed_agent_skills(tdp / "empty_home")
            buf_wr = io.StringIO()
            wr_cmds: list[list[str]] = []

            def _fake_wr_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                wr_cmds.append(list(cmd))
                out = f"{ATMOS_VERSION}\n" if "-c" in cmd else ""
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

            with mock.patch.dict(os.environ, {"ATMOS_UPDATE_CACHE": str(cache_p)}, clear=False), mock.patch(
                "urllib.request.urlopen", side_effect=_fake_curr_resp
            ), mock.patch("atmos_studio.cli.package_root", return_value=REPO_ROOT), mock.patch(
                "atmos_studio.core.update_checker.detect_installed_agent_skills", return_value=empty_det
            ), mock.patch("subprocess.run", side_effect=_fake_wr_run), mock.patch("sys.stdout", buf_wr):
                rc_wr = atmos_cli_main(["update", "--with-review", "--json"])
            self.assertEqual(rc_wr, 0)
            wr_out = json.loads(buf_wr.getvalue())
            self.assertEqual(wr_out["skills_synced"], ["antigravity", "claude", "codex"])
            for tgt in ("antigravity", "claude", "codex"):
                self.assertTrue(any("--target" in c and tgt in c and "--with-review" in c for c in wr_cmds))

            # 5. `uv` fallback when `pip` module is absent on a pip/uv-tool environment
            buf_uv = io.StringIO()
            ran_cmds: list[list[str]] = []

            def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                ran_cmds.append(list(cmd))
                out = f"{ATMOS_VERSION}\n" if "-c" in cmd else ""
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

            with mock.patch.dict(os.environ, {"ATMOS_UPDATE_CACHE": str(cache_p)}, clear=False), mock.patch(
                "urllib.request.urlopen", side_effect=_newer_resp
            ), mock.patch("atmos_studio.cli.package_root", return_value=tdp), mock.patch(
                "importlib.util.find_spec", return_value=None
            ), mock.patch("shutil.which", return_value="/usr/bin/uv"), mock.patch(
                "subprocess.run", side_effect=_fake_run
            ), mock.patch("sys.stdout", buf_uv):
                rc_uv = atmos_cli_main(["update", "--no-skills", "--json"])
            self.assertEqual(rc_uv, 0)
            self.assertEqual(json.loads(buf_uv.getvalue())["package_action"], "upgraded")
            self.assertTrue(any(c[:3] == ["uv", "pip", "install"] for c in ran_cmds))

            # 6. Neither `pip` nor `uv` available returns exit code 2 cleanly
            buf_no_mgr = io.StringIO()
            with mock.patch.dict(os.environ, {"ATMOS_UPDATE_CACHE": str(cache_p)}, clear=False), mock.patch(
                "urllib.request.urlopen", side_effect=_newer_resp
            ), mock.patch("atmos_studio.cli.package_root", return_value=tdp), mock.patch(
                "importlib.util.find_spec", return_value=None
            ), mock.patch("shutil.which", return_value=None), mock.patch("sys.stdout", buf_no_mgr):
                rc_no_mgr = atmos_cli_main(["update", "--no-skills", "--json"])
            self.assertEqual(rc_no_mgr, 2)
            self.assertFalse(json.loads(buf_no_mgr.getvalue())["ok"])

    def test_review_bank_shared_bundle_version_alert_fallbacks_and_draft_backoff(self) -> None:
        import importlib.util as _ilu

        spec = _ilu.spec_from_file_location("atmos_rb_upd_mod", REVIEW_SCRIPT)
        assert spec is not None and spec.loader is not None
        rb_mod = _ilu.module_from_spec(spec)
        sys.modules[spec.name] = rb_mod
        spec.loader.exec_module(rb_mod)

        with tempfile.TemporaryDirectory(prefix="atmos_rb_ver_") as td:
            tdp = Path(td)
            fake_home = tdp / "fake_home"
            shared_db = fake_home / "shared_dropbox"
            bundle_ar = shared_db / "bundle" / "atmos-review"
            bundle_ar.mkdir(parents=True)
            # BOM-prefixed BUNDLE_VERSION (Windows Set-Content UTF-8 BOM resilience)
            (bundle_ar / "BUNDLE_VERSION").write_bytes(b"\xef\xbb\xbf9.8.7\n")
            bank_p = tdp / "local_bank.md"
            cfg_p = tdp / "cfg.json"
            cache_p = tdp / "cache.json"
            cache_p.write_text(
                json.dumps(
                    {
                        "latest_version": ATMOS_VERSION,
                        "release_url": GITHUB_RELEASES_URL,
                        "checked_at": time.time(),
                        "error": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            env = dict(os.environ)
            env.pop("PYTHONIOENCODING", None)
            env.pop("ATMOS_NO_UPDATE_CHECK", None)
            env.update(
                {
                    "HOME": str(fake_home),
                    "USERPROFILE": str(fake_home),
                    "ATMOS_REVIEW_CONFIG": str(cfg_p),
                    "ATMOS_REVIEW_BANK": str(bank_p),
                    "ATMOS_REVIEW_DROPBOX": "",
                    "ATMOS_UPDATE_CACHE": str(cache_p),
                    "ATMOS_FORCE_UPDATE_CHECK": "1",
                    "CI": "",
                }
            )
            # 1. `log --dropbox "~/shared_dropbox"` tilde expansion + BOM BUNDLE_VERSION detection
            proc_log = subprocess.run(
                [
                    sys.executable,
                    str(REVIEW_SCRIPT),
                    "log",
                    "--dropbox",
                    "~/shared_dropbox",
                    "--reviewer",
                    "minsu",
                    "--workflow",
                    "look",
                    "--features",
                    "look",
                    "--json",
                ],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
            )
            self.assertEqual(proc_log.returncode, 0, proc_log.stderr)
            out_log = json.loads(proc_log.stdout)
            self.assertIn("v9.8.7", out_log.get("update_notice", ""))

            # 2. Fallback to `bundle/atmos-review/scripts/review_bank.py` regex when BUNDLE_VERSION is absent + `report --json`
            (bundle_ar / "BUNDLE_VERSION").unlink()
            (bundle_ar / "scripts").mkdir(parents=True)
            (bundle_ar / "scripts" / "review_bank.py").write_text('BUNDLE_VERSION = "9.8.6"\n', encoding="utf-8")
            env_rep = {**env, "ATMOS_REVIEW_DROPBOX": str(shared_db)}
            proc_rep = subprocess.run(
                [sys.executable, str(REVIEW_SCRIPT), "report", "--json"],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env_rep,
            )
            self.assertEqual(proc_rep.returncode, 0, proc_rep.stderr)
            out_rep = json.loads(proc_rep.stdout)
            self.assertIn("v9.8.6", out_rep.get("update_notice", ""))

            # 3. GitHub `draft: true` response caches a 1-hour negative backoff instead of hammering GitHub every call
            draft_cache = tdp / "draft_cache.json"
            draft_calls = 0

            def _draft_gh(req: Any, timeout: float = 1.5) -> _FakeHttpResponse:
                nonlocal draft_calls
                draft_calls += 1
                return _FakeHttpResponse({"tag_name": "v9.9.9", "draft": True, "prerelease": False})

            with mock.patch.dict(
                os.environ,
                {
                    "ATMOS_UPDATE_CACHE": str(draft_cache),
                    "ATMOS_FORCE_UPDATE_CHECK": "1",
                    "ATMOS_REVIEW_DROPBOX": "",
                    "ATMOS_REVIEW_CONFIG": str(cfg_p),
                },
                clear=False,
            ), mock.patch("urllib.request.urlopen", side_effect=_draft_gh):
                self.assertIsNone(rb_mod._check_bundle_and_release_update(None))
                self.assertEqual(draft_calls, 1)
                saved = json.loads(draft_cache.read_text(encoding="utf-8"))
                self.assertTrue(saved["error"])
                # Second call within 1h backoff makes zero HTTP requests
                self.assertIsNone(rb_mod._check_bundle_and_release_update(None))
                self.assertEqual(draft_calls, 1)

    def test_qt_gui_update_pill_and_dialog_branches(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication, QDialog, QLabel, QPushButton
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        _app = QApplication.instance() or QApplication([])
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            self.assertFalse(win.btn_update_available.isVisible())
            win._on_update_check_done(
                {"update_available": True, "latest_version": "0.2.0", "release_url": GITHUB_RELEASES_URL},
                manual=False,
            )
            self.assertFalse(win.btn_update_available.isHidden())
            self.assertEqual(win.btn_update_available.text(), "Update v0.2.0")

            win._on_update_check_done(
                {"update_available": False, "latest_version": ATMOS_VERSION, "release_url": GITHUB_RELEASES_URL},
                manual=False,
            )
            self.assertTrue(win.btn_update_available.isHidden())

            # Inspect `_show_update_dialog` widget tree across non-frozen, frozen, up-to-date, and HTML-error states
            captured: list[tuple[list[QLabel], list[str]]] = []
            opened_urls: list[str] = []

            class _CapturingDialog(QDialog):
                def exec(self) -> int:
                    labels = self.findChildren(QLabel)
                    btns = [b.text() for b in self.findChildren(QPushButton)]
                    for b in self.findChildren(QPushButton):
                        if b.text() in ("Open Release Page", "Download Installer"):
                            b.click()
                    captured.append((labels, btns))
                    return 0

            with mock.patch("atmos_studio.qt_gui.ui_builders.QDialog", _CapturingDialog), mock.patch(
                "webbrowser.open", side_effect=lambda u: opened_urls.append(u)
            ):
                # Branch A: update available (pip/editable) + untrusted release_url sanitized
                win._show_update_dialog(
                    {"update_available": True, "latest_version": "0.2.0", "release_url": "https://evil.example/x"}
                )
                # Branch B: update available (frozen standalone installer)
                with mock.patch("atmos_studio.core.update_checker.is_frozen_binary", return_value=True):
                    win._show_update_dialog(
                        {"update_available": True, "latest_version": "0.2.0", "release_url": GITHUB_RELEASES_URL}
                    )
                # Branch C: already up to date
                win._show_update_dialog(
                    {"update_available": False, "latest_version": ATMOS_VERSION, "release_url": GITHUB_RELEASES_URL}
                )
                # Branch D: error containing `<a href=...>` rendered strictly as PlainText
                win._show_update_dialog(
                    {"update_available": False, "latest_version": None, "error": '<a href="http://evil">err</a>'}
                )

            self.assertEqual(len(captured), 4)
            self.assertIn("Copy 'atmos update'", captured[0][1])
            self.assertIn("Open Release Page", captured[0][1])
            self.assertEqual(opened_urls[0], GITHUB_RELEASES_URL)
            self.assertIn("Download Installer", captured[1][1])
            self.assertNotIn("Copy 'atmos update'", captured[1][1])
            self.assertIn("up to date", captured[2][0][0].text())
            err_body_lbl = captured[3][0][1]
            self.assertEqual(err_body_lbl.textFormat(), Qt.TextFormat.PlainText)
            self.assertIn('<a href="http://evil">err</a>', err_body_lbl.text())
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
