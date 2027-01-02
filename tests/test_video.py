"""MP4 export: real H.264 encoding, steady camera, periodic continuity, and clear failures."""

from __future__ import annotations

import io
import json
import re
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import numpy as np

from atmos_studio import cli, mcp_server
from atmos_studio.core import composer, video


def _write_traj(path: Path, n_frames: int = 6) -> Path:
    lines: list[str] = []
    for k in range(n_frames):
        # O drifts by 0.5 A per frame and the first Na vibrates across the x = 0 face.
        x_na = 0.1 if k % 2 else -0.1
        lines += [
            "3",
            'Lattice="8 0 0 0 8 0 0 0 8" Properties=species:S:1:pos:R:3 pbc="T T T"',
            f"Na {x_na} 1.0 1.0",
            f"O {2.0 + 0.5 * k} 4.0 4.0",
            "Na 6.0 6.0 6.0",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _probe(path: Path) -> str:
    res = subprocess.run(
        [video.find_ffmpeg(), "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, timeout=60,
    )  # fmt: skip
    return res.stderr


class VideoExportTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="atmos_video_")
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_mcp_writes_playable_h264_with_every_frame(self) -> None:
        src = _write_traj(self.dir / "md.xyz")
        out = self.dir / "한글 이름.mp4"
        content = mcp_server._tool_atmos_compose({"source": str(src), "out": str(out), "fps": 12})
        meta = json.loads(content[-1]["text"])
        self.assertEqual((meta["frames"], meta["fps"], meta["source_frames"]), (6, 12, 6))
        info = _probe(out)
        self.assertRegex(info, r"Video: h264.*yuv420p")
        self.assertIn("1280x960", info)
        self.assertEqual(re.findall(r"frame=\s*(\d+)", info)[-1], "6")
        data = out.read_bytes()
        self.assertLess(data.find(b"moov"), data.find(b"mdat"))  # starts playing before fully downloaded
        self.assertEqual([p.name for p in self.dir.glob(".*tmp*")], [])

    def test_camera_is_locked_and_stride_is_uniform(self) -> None:
        src = _write_traj(self.dir / "md.xyz", 7)
        seen: list[tuple[float, tuple[float, ...], float]] = []
        real = composer._render_locked_panel

        def _spy(frame, style, **kw):
            seen.append((frame["positions"][1][0], tuple(kw["target"]), kw["ortho_scale"]))
            return real(frame, style, **kw)

        with mock.patch.object(composer, "_render_locked_panel", side_effect=_spy):
            res = video.compose_trajectory_video(src, self.dir / "a.mp4", stride=3, size=(320, 240))
        self.assertEqual(res["frames"], 3)
        np.testing.assert_allclose([s[0] for s in seen], [2.0, 3.5, 5.0])
        self.assertEqual(len({s[1:] for s in seen}), 1)

    def test_atoms_do_not_jump_across_a_periodic_face(self) -> None:
        keep = video._ContinuousWrap()
        cell = [[8, 0, 0], [0, 8, 0], [0, 0, 8]]
        shown = [
            keep({"positions": [[x, 1.0, 1.0]], "cell": cell, "has_cell": True, "pbc": [True, True, False]})["positions"][0][0]
            for x in (0.1, 7.9, 0.1, 7.9)
        ]
        np.testing.assert_allclose(shown, [0.1, -0.1, 0.1, -0.1], atol=1e-9)
        # A diffusing atom is brought back once it is clearly outside the cell.
        keep = video._ContinuousWrap()
        path = [
            keep({"positions": [[x % 8.0, 1.0, 1.0]], "cell": cell, "has_cell": True})["positions"][0][0]
            for x in np.arange(6.0, 12.0, 0.5)
        ]
        self.assertLessEqual(max(path), 8.8)
        self.assertGreaterEqual(min(path), -0.8)
        self.assertEqual(sum(abs(b - a) > 4 for a, b in zip(path, path[1:])), 1)

    def test_every_atom_of_every_frame_is_in_the_picture(self) -> None:
        from atmos_studio.viewport3d import preset_to_quat, quat_to_axes

        style = composer._load_compose_default_style(None, "t")
        frames = []
        for k in range(60):
            z = 30.0 if k == 31 else 0.3 * k  # steady drift plus a one-frame excursion
            frames.append({"symbols": ["O", "H"], "positions": np.array([[0, 0, z], [0.9, 0, z]]), "has_cell": False})
        for view in ("a", "iso"):
            quat = preset_to_quat(view)
            target, width = video._locked_framing(frames, list(range(60)), style, quat, 4 / 3, None)
            right, up, _back = (np.asarray(v) for v in quat_to_axes(quat))
            rel = np.concatenate([f["positions"] for f in frames]) - target
            self.assertLess(np.abs(rel @ right).max(), width / 2)
            self.assertLess(np.abs(rel @ up).max(), width / 2 * 3 / 4)

    def test_cycles_frames_with_forces_are_json_ready(self) -> None:
        from PIL import Image

        src = self.dir / "f.xyz"
        head = 'Lattice="8 0 0 0 8 0 0 0 8" Properties=species:S:1:pos:R:3:forces:R:3 pbc="T T T"'
        src.write_text("".join(f"1\n{head}\nNa {k} 1 1 0.1 0.2 0.3\n" for k in range(1, 4)), encoding="utf-8")

        class _Worker:
            def render_panel_command(self, cmd, out, context="") -> None:
                json.loads(Path(cmd["structure"]).read_text(encoding="utf-8"))
                Image.new("RGBA", tuple(cmd["resolution"])).save(out)

        with mock.patch.object(composer, "_open_compose_cycles_worker", return_value=(_Worker(), "blender")):
            res = video.compose_trajectory_video(src, self.dir / "c.mp4", engine="cycles", size=(320, 240))
        self.assertEqual(res["frames"], 3)

    def test_folder_order_and_stride_cover_every_file(self) -> None:
        folder = self.dir / "neb"
        folder.mkdir()
        for k in range(12):
            (folder / f"s_{k}.xyz").write_text(f"1\n\nNa {k} 0 0\n", encoding="utf-8")
        frames = video._open_frames(folder, None)
        self.assertEqual([frames[i]["positions"][0][0] for i in range(0, 12, 3)], [0, 3, 6, 9])

    def test_lammps_types_need_a_map(self) -> None:
        dump = self.dir / "md.lammpstrj"
        dump.write_text(
            "".join(
                f"ITEM: TIMESTEP\n{k}\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n0 8\n0 8\n0 8\n"
                f"ITEM: ATOMS id type x y z\n1 1 {k} 1 1\n2 2 4 4 4\n"
                for k in range(3)
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "type_map"):
            video._open_frames(dump, None)
        self.assertEqual(list(video._open_frames(dump, "1=Li,2=O")[0]["symbols"]), ["Li", "O"])

    def test_finished_video_survives_a_locked_destination(self) -> None:
        from PIL import Image

        real = video.os.replace
        out = self.dir / "busy.mp4"

        def _locked(src, dst):
            if Path(dst) == out:
                raise PermissionError(13, "in use")
            real(src, dst)

        with mock.patch.object(video.os, "replace", side_effect=_locked), self.assertRaisesRegex(RuntimeError, "new video is"):
            video.encode_video(iter([Image.new("RGB", (64, 64))] * 3), out, fps=10)
        self.assertEqual(len(list(self.dir.glob("busy_*.mp4"))), 1)

    def test_missing_ffmpeg_fails_without_writing_another_format(self) -> None:
        src = _write_traj(self.dir / "md.xyz")
        with (
            mock.patch.object(video.shutil, "which", return_value=None),
            mock.patch.dict("sys.modules", {"imageio_ffmpeg": None}),
            self.assertRaisesRegex(RuntimeError, "pip install imageio-ffmpeg"),
        ):
            video.compose_trajectory_video(src, self.dir / "x.mp4")
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["md.xyz"])

    def test_failed_encode_keeps_the_previous_file(self) -> None:
        out = self.dir / "keep.mp4"
        out.write_bytes(b"previous")

        def _frames():
            from PIL import Image

            yield Image.new("RGB", (64, 64))
            raise RuntimeError("render failed")

        with self.assertRaisesRegex(RuntimeError, "render failed"):
            video.encode_video(_frames(), out, fps=10)
        self.assertEqual(out.read_bytes(), b"previous")
        self.assertEqual([p.name for p in self.dir.iterdir()], ["keep.mp4"])

    def test_invalid_requests_are_explained(self) -> None:
        one = _write_traj(self.dir / "one.xyz", 1)
        many = _write_traj(self.dir / "many.xyz", 6)
        with self.assertRaisesRegex(ValueError, "at least 2 frames"):
            video.compose_trajectory_video(one, self.dir / "x.mp4")
        with mock.patch.dict(video.MAX_FRAMES, {"fast": 2}), self.assertRaisesRegex(ValueError, "stride=3"):
            video.compose_trajectory_video(many, self.dir / "x.mp4")
        err = io.StringIO()
        with redirect_stderr(err):
            rc = cli.main(["compose", str(many), "-o", str(self.dir / "x.mp4"), "--top-side"])
        self.assertEqual(rc, 2)
        self.assertIn(".png or .pdf", err.getvalue())


if __name__ == "__main__":
    unittest.main()
