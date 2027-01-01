"""Tests for macOS standalone .app bundle, .icns conversion, .dmg packaging, and shortcuts."""

from __future__ import annotations

import os
import plistlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from atmos_studio import __version__, cli, mcp_server


class TestMacOSPackaging(unittest.TestCase):
    def test_ensure_app_icon_icns_pillow_fallback_and_cache_refresh(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_home = td_path / "home"
            fake_pkg = td_path / "pkg"
            (fake_pkg / "assets").mkdir(parents=True)
            logo_png = fake_pkg / "assets" / "logo.png"
            Image.new("RGBA", (64, 64), (36, 143, 143, 255)).save(logo_png, format="PNG")

            with (
                mock.patch.object(cli.sys, "platform", "linux"),
                mock.patch("atmos_studio.cli.Path.home", return_value=fake_home),
                mock.patch("atmos_studio.cli.package_dir", return_value=fake_pkg),
            ):
                icns1 = cli.ensure_app_icon_icns()
                self.assertEqual(icns1, fake_home / ".atmos" / "atmos_studio.icns")
                self.assertEqual(icns1.read_bytes()[:4], b"icns")
                digest_file = icns1.with_name(icns1.name + ".sha256")
                first_digest = digest_file.read_text(encoding="utf-8").strip()
                first_mtime = icns1.stat().st_mtime_ns

                # Cache hit: untouched logo.png skips regeneration.
                with mock.patch("PIL.Image.open", side_effect=AssertionError("should use cached .icns")):
                    icns2 = cli.ensure_app_icon_icns()
                self.assertEqual(icns2, icns1)
                self.assertEqual(icns2.stat().st_mtime_ns, first_mtime)

                # Cache refresh: modified logo.png updates digest and regenerates .icns.
                Image.new("RGBA", (64, 64), (210, 68, 59, 255)).save(logo_png, format="PNG")
                icns3 = cli.ensure_app_icon_icns()
                self.assertEqual(icns3, icns1)
                self.assertNotEqual(digest_file.read_text(encoding="utf-8").strip(), first_digest)

    def test_ensure_app_icon_icns_uses_iconutil_on_darwin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "atmos_studio.icns"
            calls: list[list[str]] = []

            def _fake_run(cmd, **_kwargs):
                calls.append(list(cmd))
                o_idx = cmd.index("-o") + 1
                iconset = Path(cmd[cmd.index("icns") + 1])
                self.assertTrue((iconset / "icon_512x512@2x.png").is_file())
                self.assertTrue((iconset / "icon_16x16.png").is_file())
                Path(cmd[o_idx]).write_bytes(b"icns\x00\x00\x00\x08")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with (
                mock.patch.object(cli.sys, "platform", "darwin"),
                mock.patch("atmos_studio.cli.shutil.which", return_value="/usr/bin/iconutil"),
                mock.patch("atmos_studio.cli.subprocess.run", side_effect=_fake_run),
            ):
                icns = cli.ensure_app_icon_icns(target_path=out)
            self.assertEqual(icns, out)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], "/usr/bin/iconutil")
            self.assertEqual(icns.read_bytes()[:4], b"icns")

    def test_build_standalone_exe_on_darwin_stages_signs_preserves_symlinks_and_rolls_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fake_icns = td_path / "logo.icns"
            fake_icns.write_bytes(b"icns\x00\x00\x00\x08")
            dist_out = td_path / "out_dist"

            # Create fake examples/_debug_qa to verify include_debug_qa=False actually filters it.
            fake_root = td_path / "repo"
            fake_pkg = fake_root / "atmos_studio"
            (fake_pkg / "styles").mkdir(parents=True)
            (fake_root / "examples" / "_debug_qa").mkdir(parents=True)
            (fake_root / "examples" / "keep.cif").write_text("data_keep\n", encoding="utf-8")
            (fake_root / "examples" / "_debug_qa" / "skip.cif").write_text("data_skip\n", encoding="utf-8")

            # Existing prior bundle to confirm atomic preservation on codesign failure.
            prior_app = dist_out / "AtmosStudio.app"
            (prior_app / "Contents").mkdir(parents=True)
            (prior_app / "Contents" / "marker.txt").write_text("old-good", encoding="utf-8")

            captured_cmds: list[list[str]] = []
            captured_entry: list[str] = []
            copytree_kwargs: list[dict] = []
            orig_copytree = cli.shutil.copytree

            def _tracking_copytree(*args, **kwargs):
                copytree_kwargs.append(dict(kwargs))
                return orig_copytree(*args, **kwargs)

            def _fake_run_builder(fail_codesign: bool):
                def _fake_run(cmd, **_kwargs):
                    captured_cmds.append(list(cmd))
                    if "--distpath" in cmd:
                        distpath = Path(cmd[cmd.index("--distpath") + 1])
                        captured_entry.append(Path(cmd[-1]).read_text(encoding="utf-8"))
                        app = distpath / "AtmosStudio.app"
                        (app / "Contents" / "MacOS").mkdir(parents=True)
                        (app / "Contents" / "MacOS" / "AtmosStudio").write_bytes(b"#!/bin/sh\n")
                        with (app / "Contents" / "Info.plist").open("wb") as fh:
                            plistlib.dump({"CFBundleIdentifier": "kr.ac.pusan.dilab.atmos"}, fh)
                    elif cmd[0] == "/usr/bin/codesign" and fail_codesign:
                        raise cli.subprocess.CalledProcessError(1, cmd)
                    return mock.Mock(returncode=0)

                return _fake_run

            with (
                mock.patch.object(cli.sys, "platform", "darwin"),
                mock.patch("atmos_studio.cli.package_dir", return_value=fake_pkg),
                mock.patch("atmos_studio.cli.package_root", return_value=fake_root),
                mock.patch("atmos_studio.cli.ensure_app_icon_icns", return_value=fake_icns),
                mock.patch("atmos_studio.cli.shutil.which", side_effect=lambda n: "/usr/bin/codesign" if n == "codesign" else None),
                mock.patch("atmos_studio.cli.shutil.copytree", side_effect=_tracking_copytree),
                mock.patch("atmos_studio.cli.subprocess.run", side_effect=_fake_run_builder(fail_codesign=True)),
                self.assertRaises(cli.subprocess.CalledProcessError),
            ):
                cli.build_standalone_app(output_dir=dist_out, install_shortcuts=False, include_debug_qa=False)

            # Prior working bundle must remain intact after failed codesign.
            self.assertEqual((prior_app / "Contents" / "marker.txt").read_text(encoding="utf-8"), "old-good")

            captured_cmds.clear()
            captured_entry.clear()
            copytree_kwargs.clear()
            with (
                mock.patch.object(cli.sys, "platform", "darwin"),
                mock.patch("atmos_studio.cli.package_dir", return_value=fake_pkg),
                mock.patch("atmos_studio.cli.package_root", return_value=fake_root),
                mock.patch("atmos_studio.cli.ensure_app_icon_icns", return_value=fake_icns),
                mock.patch("atmos_studio.cli.shutil.which", side_effect=lambda n: "/usr/bin/codesign" if n == "codesign" else None),
                mock.patch("atmos_studio.cli.shutil.copytree", side_effect=_tracking_copytree),
                mock.patch("atmos_studio.cli.subprocess.run", side_effect=_fake_run_builder(fail_codesign=False)),
            ):
                built = cli.build_standalone_app(output_dir=dist_out, install_shortcuts=False, include_debug_qa=False)

            self.assertEqual(built, (dist_out / "AtmosStudio.app").resolve())
            self.assertTrue(copytree_kwargs and copytree_kwargs[0].get("symlinks") is True)
            pyi_cmd = captured_cmds[0]
            self.assertIn("--windowed", pyi_cmd)
            self.assertIn("--osx-bundle-identifier", pyi_cmd)
            self.assertIn("OpenGL.platform.darwin", pyi_cmd)
            self.assertNotIn("OpenGL.platform.win32", pyi_cmd)
            self.assertTrue(any("keep.cif" in tok for tok in pyi_cmd))
            self.assertTrue(all("skip.cif" not in tok and "_debug_qa" not in tok for tok in pyi_cmd))
            self.assertIn("-psn_", captured_entry[0])
            self.assertIn("if sys.platform == 'win32':", captured_entry[0])

            with (built / "Contents" / "Info.plist").open("rb") as fh:
                plist = plistlib.load(fh)
            self.assertEqual(plist["CFBundleDisplayName"], "ATMOS")
            self.assertEqual(plist["CFBundleShortVersionString"], __version__)
            self.assertTrue(plist["NSHighResolutionCapable"])

            self.assertEqual(len(captured_cmds), 2)
            self.assertEqual(captured_cmds[1][:4], ["/usr/bin/codesign", "--force", "--deep", "--sign"])

    def test_frozen_resolve_gui_exe_and_mcp_launch_command_on_darwin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app = Path(td) / "AtmosStudio.app"
            inner = app / "Contents" / "MacOS" / "AtmosStudio"
            inner.parent.mkdir(parents=True)
            inner.write_bytes(b"bin")
            with (app / "Contents" / "Info.plist").open("wb") as fh:
                plistlib.dump({"CFBundleExecutable": "AtmosStudio"}, fh)

            with (
                mock.patch.object(cli.sys, "platform", "darwin"),
                mock.patch.object(cli.sys, "frozen", True, create=True),
                mock.patch.object(cli.sys, "executable", str(inner)),
            ):
                self.assertEqual(cli._resolve_gui_exe(), app.resolve())

            with (
                mock.patch.object(mcp_server.sys, "platform", "darwin"),
                mock.patch("atmos_studio.cli._resolve_gui_exe", return_value=app.resolve()),
            ):
                cmd = mcp_server._resolve_gui_launch_command(path=Path("x.vasp"))
            self.assertEqual(cmd, [str(inner.resolve()), "x.vasp"])

    def test_build_macos_dmg_stages_applications_symlink_and_replaces_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            app = td_path / "AtmosStudio.app"
            (app / "Contents" / "MacOS").mkdir(parents=True)
            (app / "Contents" / "MacOS" / "AtmosStudio").write_bytes(b"bin")
            dmg_dest = td_path / "out.dmg"
            seen_symlinks: list[tuple[str, str]] = []

            def _fake_symlink(src: str, dst: str | Path) -> None:
                seen_symlinks.append((src, str(dst)))
                Path(dst).write_text(f"symlink->{src}", encoding="utf-8")

            def _fake_run(cmd, **_kwargs):
                self.assertEqual(cmd[0], "/usr/bin/hdiutil")
                self.assertEqual(cmd[1], "create")
                stage = Path(cmd[cmd.index("-srcfolder") + 1])
                self.assertTrue((stage / "AtmosStudio.app" / "Contents" / "MacOS" / "AtmosStudio").is_file())
                Path(cmd[-1]).write_bytes(b"fake-dmg-bytes")
                return mock.Mock(returncode=0)

            with (
                mock.patch.object(cli.sys, "platform", "darwin"),
                mock.patch("atmos_studio.cli.shutil.which", return_value="/usr/bin/hdiutil"),
                mock.patch("atmos_studio.cli.os.symlink", side_effect=_fake_symlink),
                mock.patch("atmos_studio.cli.subprocess.run", side_effect=_fake_run),
            ):
                result = cli.build_macos_dmg(app, dmg_path=dmg_dest)

            self.assertEqual(result, dmg_dest.resolve())
            self.assertEqual(result.read_bytes(), b"fake-dmg-bytes")
            self.assertTrue(any(src == "/Applications" for src, _ in seen_symlinks))

    def test_macos_shortcuts_create_symlinks_reject_non_app_and_protect_real_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            app = td_path / "AtmosStudio.app"
            app.mkdir()
            plain_script = td_path / "atmos-gui"
            plain_script.write_text("#!/bin/sh\n", encoding="utf-8")
            desk = td_path / "Desktop"
            apps = td_path / "Applications"

            created_links: list[tuple[str, str]] = []

            def _fake_symlink(src: str, dst: str | Path) -> None:
                created_links.append((src, str(dst)))
                Path(dst).write_text(src, encoding="utf-8")

            with (
                mock.patch.object(cli.sys, "platform", "darwin"),
                mock.patch("atmos_studio.cli.os.symlink", side_effect=_fake_symlink),
            ):
                out = cli.install_desktop_shortcut(desktop=True, start_menu=True, target_exe=app, desktop_dir=desk, start_menu_dir=apps)
            self.assertEqual(out, [desk / "ATMOS.app", apps / "AtmosStudio.app"])
            self.assertEqual(len(created_links), 2)

            with (
                mock.patch.object(cli.sys, "platform", "darwin"),
                self.assertRaises(FileNotFoundError),
            ):
                cli.install_desktop_shortcut(desktop=True, start_menu=False, target_exe=plain_script, desktop_dir=desk, start_menu_dir=apps)

            real_dir = td_path / "Desktop2" / "ATMOS.app"
            real_dir.mkdir(parents=True)
            with (
                mock.patch.object(cli.sys, "platform", "darwin"),
                self.assertRaises(FileExistsError),
            ):
                cli.install_desktop_shortcut(desktop=True, start_menu=False, target_exe=app, desktop_dir=real_dir.parent, start_menu_dir=apps)

    def test_cli_parser_accepts_build_app_and_dmg_flags(self) -> None:
        parser = cli.build_parser()
        ns = parser.parse_args(["install-desktop", "--build-app", "--dmg", "--no-debug-qa", "--no-desktop", "--no-start-menu"])
        self.assertTrue(ns.build_exe)
        self.assertTrue(ns.dmg)
        self.assertTrue(ns.no_debug_qa)
        self.assertTrue(ns.no_desktop)
        self.assertTrue(ns.no_start_menu)
        if os.name == "nt":
            self.assertEqual(cli.cmd_install_desktop(ns), 2)

    def test_qt_gui_prefers_logo_png_on_darwin_and_ico_elsewhere(self) -> None:
        from atmos_studio import qt_gui

        with mock.patch.object(qt_gui.sys, "platform", "darwin"):
            self.assertEqual(qt_gui._resolve_window_icon_path().name, "logo.png")
        with (
            mock.patch.object(qt_gui.sys, "platform", "win32"),
            mock.patch("atmos_studio.cli.ensure_app_icon", return_value=Path("atmos_studio.ico")) as m_ico,
        ):
            self.assertEqual(qt_gui._resolve_window_icon_path().name, "atmos_studio.ico")
            m_ico.assert_called_once()


if __name__ == "__main__":
    unittest.main()
