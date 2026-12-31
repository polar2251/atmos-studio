"""Split Compare: a second read-only viewport beside the main one, with bidirectional camera sync.

The main viewport never leaves ``canvas_stack``; ``compare_splitter`` holds ``canvas_stack`` on the
left and :class:`CompareViewportPane` on the right (hidden, 0 px, until a compare opens). The right
scene is any :class:`ViewportScene`: another open tab, a structure file, a snapshot of the current
view, or (S3) the Studio Agent's proposed result.

Camera sync uses relative targets. Each side keeps a baseline center recorded when the compare
opens (and refreshed when the left camera is re-fitted). Mirroring ``src -> dst`` copies rotation,
zoom and projection and moves ``dst.target`` by the same offset ``src`` has moved from its own
baseline. Identical scenes therefore share one target, and two structures with different origins
(bulk vs slab, file A vs file B) both stay centered while orbiting, panning and zooming together.
``_camera_syncing`` guards against the left -> right -> left echo.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFileDialog, QMenu, QSplitter, QVBoxLayout, QWidget

from atmos_studio.viewport3d import ViewportScene, quat_to_axes

from .compare_widgets import CompareHeaderRow, CompareLeftHeader, CompareViewportPane

COMPARE_MODES = ("file", "tab", "agent", "scene", "mcp")
_FOLLOW_MAIN_BACKDROP_MODES = ("file", "tab", "scene")
_NEEDS_STRUCTURE_NOTE = "Open a structure first to use Split Compare"


class CompareControllerMixin:
    """Window-side state and actions for the Split Compare pane."""

    _compare_active: bool = False
    _compare_mode: str = ""
    _compare_sync_enabled: bool = True
    _compare_user_sync_pref: bool = True
    _camera_syncing: bool = False
    _compare_left_base_target: np.ndarray | None = None
    _compare_right_base_target: np.ndarray | None = None
    _compare_backdrop_override: str | None = None
    _compare_source_session: Any = None
    _compare_vp_connected: bool = False

    # -- construction (called from ``_build_ui``) --

    def _build_compare_splitter(self, canvas_stack: QWidget) -> QWidget:
        """``[compare_header_row / [canvas_stack | compare_pane]]`` so both viewports share the exact same y & height."""
        container = QWidget()
        container.setObjectName("CompareContainer")
        c_lay = QVBoxLayout(container)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal, container)
        splitter.setObjectName("CompareSplitter")
        splitter.setHandleWidth(1)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(canvas_stack)
        pane = CompareViewportPane()
        pane.sync_toggled.connect(self.set_compare_sync)
        pane.close_requested.connect(self.close_compare)
        pane.apply_requested.connect(self._on_compare_apply_requested)
        splitter.addWidget(pane)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)

        left_header = CompareLeftHeader()
        right_header = pane.detach_header()
        header_row = CompareHeaderRow(left_header, right_header, splitter, pane, container)
        header_row.hide()

        c_lay.addWidget(header_row)
        c_lay.addWidget(splitter, 1)

        self.compare_container = container
        self.compare_header_row = header_row
        self.compare_left_header = left_header
        self.compare_splitter = splitter
        self.compare_pane = pane
        splitter.splitterMoved.connect(self._on_compare_splitter_moved)
        self.viewport.camera_changed.connect(self._sync_camera_left_to_right)
        return container

    def _sync_compare_header_alignment(self) -> None:
        row = getattr(self, "compare_header_row", None)
        if row is not None and hasattr(row, "sync_geometry"):
            row.sync_geometry()

    def _sync_compare_left_header_text(self) -> None:
        left_h = getattr(self, "compare_left_header", None)
        if left_h is None:
            return
        name = self._document_display_name() if hasattr(self, "_document_display_name") else "Current"
        detail = self._compare_detail_for(
            getattr(self, "_structure_cache", None),
            str(getattr(self, "_structure_summary", "") or ""),
            title_name=name,
        )
        left_h.set_header(name, detail)

    def _on_compare_splitter_moved(self, _pos: int = 0, _idx: int = 0) -> None:
        self._sync_compare_header_alignment()
        self._reposition_canvas_overlays()

    def _on_compare_apply_requested(self) -> bool:
        if self._compare_mode == "mcp" and hasattr(self, "approve_pending_mcp_edit"):
            return bool(self.approve_pending_mcp_edit())
        return False

    # -- queries --

    @property
    def compare_viewport(self) -> Any:
        """The right-hand viewport (``None`` until a compare was first opened)."""
        pane = getattr(self, "compare_pane", None)
        return pane.viewport if pane is not None else None

    def is_compare_active(self) -> bool:
        return bool(self._compare_active)

    @property
    def compare_mode(self) -> str:
        return str(self._compare_mode)

    @property
    def compare_sync_enabled(self) -> bool:
        return bool(self._compare_sync_enabled)

    # -- open / close --

    def open_compare_scene(
        self,
        scene: ViewportScene,
        *,
        title: str,
        detail: str = "",
        mode: str = "scene",
        show_apply: bool = False,
        show_open_tab: bool = False,
        thinking: bool = False,
        sync: bool | None = None,
        backdrop_mode: str | None = None,
        material_finish: str | None = None,
    ) -> bool:
        """Show ``scene`` in the right pane beside the main viewport (replacing any open compare).

        ``backdrop_mode`` pins the right backdrop and ``material_finish`` the right finish; by default
        both follow the main viewport. Returns ``False`` (with a status note) on the Welcome screen or
        for a non-scene argument.
        """
        if self._vp_scene is None or self.canvas_stack.currentWidget() is not self.viewport:
            self._flash_status(_NEEDS_STRUCTURE_NOTE, 3000)
            return False
        if not isinstance(scene, ViewportScene):
            self._flash_status("Split Compare needs a 3D scene to show", 3000)
            return False
        norm_mode = str(mode or "scene").strip().lower()
        if norm_mode not in COMPARE_MODES:
            norm_mode = "scene"
        pane = self.compare_pane
        vp = pane.ensure_viewport()
        self._sync_compare_viewport_prefs(vp)
        if not self._compare_vp_connected:
            vp.camera_changed.connect(self._sync_camera_right_to_left)
            vp.interaction_started.connect(self._on_compare_interaction_started)
            vp.camera_settled.connect(self._on_compare_camera_settled)
            self._compare_vp_connected = True
        self._compare_sync_enabled = self._compare_user_sync_pref if sync is None else bool(sync)

        override = str(backdrop_mode).strip().lower() if backdrop_mode else None
        self._compare_backdrop_override = override
        bd = override or self.backdrop_mode
        if bd == "image" and getattr(self, "_custom_bg_pil", None) is not None:
            vp.set_custom_bg_image(self._custom_bg_pil)
        scene.dark_backdrop = bd != "white"  # set before set_scene so software fallback picks the right backdrop
        vp.clear_blender_preview()
        vp.set_scene(
            scene,
            res_w=self._res_w,
            res_h=self._res_h,
            dark_backdrop=bd != "white",
            structure_summary="",
            material_finish=material_finish or self._current_finish_key(),
            backdrop_mode=bd,
        )
        scene.dark_backdrop = bool(vp.dark_backdrop)
        self._compare_left_base_target = np.array(self._vp_scene.target, dtype=np.float64)
        self._compare_right_base_target = np.array(scene.target, dtype=np.float64)
        self._compare_mode = norm_mode
        self._compare_source_session = None
        pane.set_header(str(title or "Compare"), detail, show_apply=show_apply, show_open_tab=show_open_tab, thinking=thinking)
        pane.set_sync_checked(self._compare_sync_enabled)
        self._sync_compare_left_header_text()
        was_active = self._compare_active
        self._compare_active = True
        if hasattr(self, "compare_header_row"):
            self.compare_header_row.show()
            pane.header.show()
        pane.show()
        if not was_active:
            total = max(2, sum(self.compare_splitter.sizes()) or self.compare_splitter.width())
            half = total // 2
            self.compare_splitter.setSizes([total - half, half])
        self._sync_compare_header_alignment()
        if self._compare_sync_enabled:
            self._sync_camera_left_to_right()
        self._sync_compare_button()
        self._reposition_canvas_overlays()
        QTimer.singleShot(
            0,
            self,
            lambda: None
            if getattr(self, "_closing", False)
            else (self._sync_compare_header_alignment(), self._reposition_canvas_overlays()),
        )
        return True

    def close_compare(self) -> None:
        """Hide the right pane, drop its scene and give the canvas its full width back."""
        pane = getattr(self, "compare_pane", None)
        was_active = self._compare_active
        self._compare_active = False
        self._compare_mode = ""
        self._compare_sync_enabled = self._compare_user_sync_pref
        self._compare_left_base_target = None
        self._compare_right_base_target = None
        self._compare_backdrop_override = None
        self._compare_source_session = None
        self._camera_syncing = False
        if pane is not None:
            if pane.viewport is not None:
                pane.viewport.clear_blender_preview()
                pane.viewport.set_scene(None)
            pane.set_header("Compare")
            pane.hide()
        if hasattr(self, "compare_header_row"):
            self.compare_header_row.hide()
        splitter = getattr(self, "compare_splitter", None)
        if splitter is not None and was_active:
            total = max(1, sum(splitter.sizes()) or splitter.width())
            splitter.setSizes([total, 0])
        self._sync_compare_button()
        if was_active:
            self._reposition_canvas_overlays()
            QTimer.singleShot(
                0, self, lambda: None if getattr(self, "_closing", False) else self._reposition_canvas_overlays()
            )

    def compare_with_tab(self, tab_index: int) -> bool:
        """Compare another open (already loaded) document tab against the active one."""
        sessions = list(getattr(self, "_doc_sessions", []))
        try:
            idx = int(tab_index)
        except (TypeError, ValueError):
            idx = -1
        if not 0 <= idx < len(sessions) or idx == self.active_document_index:
            self._flash_status("Pick another open tab to compare with", 3000)
            return False
        session = sessions[idx]
        if not session.frames:
            self._flash_status(f"{session.display_name()} has not finished loading", 3000)
            return False
        if self._vp_scene is None:
            self._flash_status(_NEEDS_STRUCTURE_NOTE, 3000)
            return False
        frame = session.frames[max(0, min(int(session.frame_index), len(session.frames) - 1))]
        scene = self._build_compare_scene(dict(frame), bond_rules=session.doc.bond_rules)
        name = session.display_name()
        ok = self.open_compare_scene(
            scene,
            title=f"Compare · {name}",
            detail=self._compare_detail_for(frame, session.summary, title_name=name),
            mode="tab",
        )
        if ok:
            self._compare_source_session = session
        return ok

    def compare_with_file(self, path: str | Path) -> bool:
        """Read frame 0 of a structure file and compare it against the active document."""
        if self._vp_scene is None:
            self._flash_status(_NEEDS_STRUCTURE_NOTE, 3000)
            return False
        p = Path(str(path)).expanduser()
        if not p.is_file():
            self._flash_status(f"Split Compare: file not found — {p.name or p}", 3600)
            return False
        from atmos_studio.convert import read_structure_frames

        try:
            frames = read_structure_frames(p)
        except Exception as exc:  # noqa: BLE001  # any reader failure (ASE, JSON, LAMMPS) is reported, not raised
            self._flash_status(f"Split Compare: could not read {p.name} ({exc})", 4200)
            return False
        if not frames or not frames[0].get("symbols"):
            self._flash_status(f"Split Compare: no atoms in {p.name}", 3600)
            return False
        scene = self._build_compare_scene(frames[0])
        return self.open_compare_scene(
            scene,
            title=f"Compare · {p.name}",
            detail=self._compare_detail_for(frames[0], ""),
            mode="file",
        )

    def compare_current_snapshot(self) -> bool:
        """Freeze the current structure and display state on the right; keep editing on the left."""
        if self._vp_scene is None or self._structure_cache is None:
            self._flash_status(_NEEDS_STRUCTURE_NOTE, 3000)
            return False
        scene = self._build_compare_scene(dict(self._structure_cache), bond_rules=self._active_bond_rules())
        self._copy_snapshot_view_state(self._vp_scene, scene)
        name = self._document_display_name() if hasattr(self, "_document_display_name") else "Current view"
        return self.open_compare_scene(
            scene,
            title=f"Snapshot · {name}",
            detail=self._compare_detail_for(self._structure_cache, ""),
            mode="scene",
        )

    def _browse_compare_file(self) -> bool:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Compare with Structure File",
            "",
            "Structure files (*.cif *.vasp *.xyz *.extxyz *.data *.lmp *.json *.cube *.cub POSCAR CONTCAR);;All files (*.*)",
        )
        if not path:
            return False
        return self.compare_with_file(path)

    # -- scene building --

    def _build_compare_scene(self, structure: dict[str, Any], *, bond_rules: Any = None) -> ViewportScene:
        """Right-hand scene with the current display style, framed with the left camera's rotation."""
        style = self._resolve_style_dict()
        r_scale, b_mode, b_col = self._effective_bonds_and_scale()
        scene = ViewportScene.from_neutral_dict(
            structure,
            style=style,
            radius_scale=r_scale,
            bonds_mode=b_mode,
            bond_color=b_col,
            show_cell=bool(self.chk_show_cell.isChecked()),
            show_atoms=bool(self.chk_show_atoms.isChecked()),
            show_labels=bool(self.chk_labels.isChecked()),
            show_axes=bool(self.chk_show_axes.isChecked()),
            axes_labels=True,
            dark_backdrop=self._is_dark_backdrop(),
            show_scale_bar=bool(self.chk_scale_bar.isChecked()),
            show_cell_vectors=bool(self.chk_cell_vectors.isChecked()),
            show_legend=bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
            depth_fog=bool(self.chk_depth_fog.isChecked()) if hasattr(self, "chk_depth_fog") else False,
            bond_rules=bond_rules if bond_rules is not None else self._active_bond_rules(),
        )
        aspect = float(self._res_w) / max(1.0, float(self._res_h))
        quat = self._vp_scene.quat if self._vp_scene is not None else None
        scene.fit_camera(quat=quat, aspect=aspect, crop_z=self._parse_crop_z_tuple())
        kl_az = getattr(self, "_key_light_azimuth", None)
        kl_el = getattr(self, "_key_light_elevation", None)
        if kl_az is not None and kl_el is not None:
            scene.key_light_azimuth = float(kl_az)
            scene.key_light_elevation = float(kl_el)
        return scene

    @staticmethod
    def _copy_snapshot_view_state(src: ViewportScene, dst: ViewportScene) -> None:
        """Copy live framing, DoF optics, key light, and overlay positions onto a Snapshot scene."""
        dst.quat = tuple(float(v) for v in src.quat)  # type: ignore[assignment]
        dst.target = np.array(src.target, dtype=np.float64)
        dst.ortho_scale = float(src.ortho_scale)
        dst.camera_type = str(src.camera_type)
        dst.camera_lens = float(src.camera_lens)
        dst.camera_sensor_fit = str(src.camera_sensor_fit)
        dst.camera_sensor_width = float(src.camera_sensor_width)
        dst.camera_sensor_height = float(src.camera_sensor_height)
        dst.camera_clip_start = float(src.camera_clip_start)
        dst.camera_location = None if src.camera_location is None else np.array(src.camera_location, dtype=np.float64)
        dst.dof_enabled = bool(src.dof_enabled)
        dst.dof_focus_offset = float(src.dof_focus_offset)
        dst.dof_aperture = float(src.dof_aperture)
        dst.dof_fstop = float(src.dof_fstop) if src.dof_fstop is not None else None
        dst.dof_focus_point = (
            (float(src.dof_focus_point[0]), float(src.dof_focus_point[1]), float(src.dof_focus_point[2]))
            if src.dof_focus_point is not None
            else None
        )
        dst.key_light_azimuth = float(src.key_light_azimuth) if src.key_light_azimuth is not None else None
        dst.key_light_elevation = float(src.key_light_elevation) if src.key_light_elevation is not None else None
        dst.axes_pos = (float(src.axes_pos[0]), float(src.axes_pos[1]))
        dst.legend_pos = (float(src.legend_pos[0]), float(src.legend_pos[1]))
        dst.colorbar_pos = (
            (float(src.colorbar_pos[0]), float(src.colorbar_pos[1]))
            if src.colorbar_pos is not None
            else None
        )

    def _sync_compare_viewport_prefs(self, vp: Any = None) -> None:
        """Mirror main viewport quality and display flags onto the compare viewport when present."""
        target = vp if vp is not None else self.compare_viewport
        main_vp = getattr(self, "viewport", None)
        if target is None or main_vp is None:
            return
        if hasattr(target, "set_viewport_quality"):
            target.set_viewport_quality(str(getattr(main_vp, "viewport_quality", "Medium")))
        if hasattr(target, "set_adaptive_drag_lod"):
            target.set_adaptive_drag_lod(bool(getattr(main_vp, "adaptive_drag_lod", True)))
        if hasattr(target, "set_show_render_frame"):
            target.set_show_render_frame(bool(getattr(main_vp, "show_render_frame", True)))

    @staticmethod
    def _compare_detail_for(structure: Any, summary: str, *, title_name: str = "") -> str:
        if summary:
            raw = str(summary).strip()
            parts = [seg.strip() for seg in re.split(r"\s*[|·]\s*", raw) if seg.strip()]
            name_low = str(title_name or "").strip().lower()
            if parts and name_low and (parts[0].lower() == name_low or Path(parts[0]).name.lower() == name_low):
                parts = parts[1:]
            if parts:
                return " · ".join(parts)
        syms = list(structure.get("symbols", [])) if isinstance(structure, dict) else []
        if not syms:
            return ""
        counts: dict[str, int] = {}
        for s in syms:
            counts[str(s)] = counts.get(str(s), 0) + 1
        formula = "".join(f"{el}{n if n > 1 else ''}" for el, n in counts.items())
        return f"{len(syms)} atoms · {formula}"

    # -- camera sync --

    def set_compare_sync(self, enabled: bool) -> None:
        """Turn camera sync on/off; turning it on snaps the right camera to the left one."""
        self._compare_user_sync_pref = bool(enabled)
        self._compare_sync_enabled = bool(enabled)
        pane = getattr(self, "compare_pane", None)
        if pane is not None:
            pane.set_sync_checked(self._compare_sync_enabled)
        if self._compare_sync_enabled:
            self._sync_camera_left_to_right()

    def toggle_compare_sync(self) -> None:
        self.set_compare_sync(not self._compare_sync_enabled)

    def _compare_sync_ready(self) -> bool:
        if not self._compare_active or not self._compare_sync_enabled or self._camera_syncing:
            return False
        vp = self.compare_viewport
        return (
            vp is not None
            and vp.scene is not None
            and self._vp_scene is not None
            and self._compare_left_base_target is not None
            and self._compare_right_base_target is not None
        )

    @staticmethod
    def _mirror_camera(src: ViewportScene, dst: ViewportScene, src_base: np.ndarray, dst_base: np.ndarray) -> bool:
        """Copy rotation, zoom and projection; offset ``dst.target`` like ``src`` moved from its base.

        Returns ``True`` when the projection type changed (the GL buffers then need a rebuild).
        """
        type_changed = str(dst.camera_type) != str(src.camera_type)
        dst.quat = tuple(float(v) for v in src.quat)  # type: ignore[assignment]
        dst.ortho_scale = float(src.ortho_scale)
        dst.camera_type = str(src.camera_type)
        dst.camera_lens = float(src.camera_lens)
        dst.camera_sensor_fit = str(src.camera_sensor_fit)
        dst.camera_sensor_width = float(src.camera_sensor_width)
        dst.camera_sensor_height = float(src.camera_sensor_height)
        dst.camera_clip_start = float(src.camera_clip_start)
        src_target = np.asarray(src.target, dtype=np.float64)
        new_target = np.asarray(dst_base, dtype=np.float64) + (src_target - np.asarray(src_base, dtype=np.float64))
        dst.target = new_target
        if src.camera_location is None:
            dst.camera_location = None
        else:
            dst.camera_location = np.asarray(src.camera_location, dtype=np.float64) - src_target + new_target
        if dst.dof_focus_point is not None:
            _, _, dst_back = quat_to_axes(dst.quat)
            dst.dof_focus_offset = float(
                np.dot(np.asarray(dst.dof_focus_point, dtype=np.float64) - dst.target, dst_back)
            )
        return type_changed

    @staticmethod
    def _redraw_mirrored(vp: Any, *, geometry: bool) -> None:
        if geometry:
            vp.mark_geometry_dirty()
        if getattr(vp, "_gl_failed", False) and hasattr(vp, "_refresh_fallback_pixmap"):
            vp._refresh_fallback_pixmap()
        vp.update()
        overlay = getattr(vp, "_overlay", None)
        if overlay is not None:
            overlay.update()

    def _sync_camera_left_to_right(self) -> None:
        """Mirror the main camera onto the compare viewport (no-op unless Compare + Sync are on)."""
        if not self._compare_sync_ready():
            return
        vp = self.compare_viewport
        self._camera_syncing = True
        try:
            changed = self._mirror_camera(
                self._vp_scene, vp.scene, self._compare_left_base_target, self._compare_right_base_target
            )
            vp.clear_blender_preview()
            self._redraw_mirrored(vp, geometry=changed)
        finally:
            self._camera_syncing = False

    def _sync_camera_right_to_left(self) -> None:
        """Mirror the compare camera onto the main viewport, as if the user moved the main camera."""
        if not self._compare_sync_ready():
            return
        vp = self.compare_viewport
        self._camera_syncing = True
        try:
            changed = self._mirror_camera(
                vp.scene, self._vp_scene, self._compare_right_base_target, self._compare_left_base_target
            )
            self._bump_preview_seq()
            self.viewport.clear_blender_preview()
            self._redraw_mirrored(self.viewport, geometry=changed)
            self._on_gl_camera_changed()
        finally:
            self._camera_syncing = False

    def _on_compare_interaction_started(self) -> None:
        vp = self.compare_viewport
        if vp is not None and vp.scene is not None and vp.scene.camera_type == "PERSP":
            vp.scene.camera_location = None  # orbit recomputes the location, as in the main viewport
        if self._compare_active and self._compare_sync_enabled:
            self._on_gl_interaction_started()

    def _on_compare_camera_settled(self) -> None:
        if self._compare_active and self._compare_sync_enabled and self._vp_scene is not None:
            self._on_gl_camera_settled()

    def _compare_note_left_refit(self, scene: ViewportScene) -> None:
        """The left camera was re-fitted (Fit, preset, view file): it becomes the new left baseline."""
        if not self._compare_active:
            return
        self._compare_left_base_target = np.array(scene.target, dtype=np.float64)
        if scene is self._vp_scene:
            self._sync_camera_left_to_right()

    # -- lifecycle hooks --

    def _sync_compare_backdrop(self, mode: str) -> None:
        """Follow the main backdrop in file / tab / snapshot compares (not when the scene pins its own)."""
        vp = self.compare_viewport
        if (
            not self._compare_active
            or vp is None
            or self._compare_backdrop_override is not None
            or self._compare_mode not in _FOLLOW_MAIN_BACKDROP_MODES
        ):
            return
        norm = str(mode or "dark").strip().lower()
        if norm == "image" and getattr(self, "_custom_bg_pil", None) is not None:
            vp.set_custom_bg_image(self._custom_bg_pil)
        vp.set_backdrop_mode(norm)

    def _on_compare_document_switched(self, *, active_changed: bool = True) -> None:
        """After a tab switch or close: drop a compare against the now-active / closed tab, else re-baseline left."""
        if not self._compare_active:
            return
        if self._compare_mode == "agent" and active_changed:
            self.close_compare()  # an Agent proposal belongs to the document it was computed on
            return
        src = self._compare_source_session
        sessions = list(getattr(self, "_doc_sessions", []))
        if src is not None:
            active = sessions[self.active_document_index] if 0 <= self.active_document_index < len(sessions) else None
            if all(s is not src for s in sessions) or src is active:
                self.close_compare()
                return
        if self._vp_scene is None:
            self.close_compare()
            return
        if not active_changed:
            return
        # Only re-baseline the left pane (new active document); keep the right pane's true center intact.
        self._compare_left_base_target = np.array(self._vp_scene.target, dtype=np.float64)
        self._sync_compare_left_header_text()
        self._sync_camera_left_to_right()

    def _teardown_compare(self) -> None:
        self._compare_active = False
        pane = getattr(self, "compare_pane", None)
        if pane is not None:
            pane.release_viewport()

    # -- top-bar button, menu and palette --

    def _sync_compare_button(self) -> None:
        btn = getattr(self, "btn_compare_split", None)
        if btn is None:
            return
        btn.blockSignals(True)
        try:
            btn.setChecked(bool(self._compare_active))
        finally:
            btn.blockSignals(False)
        btn.update()

    def _compare_tab_choices(self) -> list[tuple[int, str]]:
        sessions = list(getattr(self, "_doc_sessions", []))
        return [
            (k, s.display_name())
            for k, s in enumerate(sessions)
            if k != self.active_document_index and s.frames
        ]

    def build_compare_menu(self, parent: QWidget | None = None) -> QMenu:
        """The Split Compare menu shown by the top-bar button (rebuilt on every open)."""
        menu = QMenu(parent or self)
        has_structure = self._vp_scene is not None
        tabs = self._compare_tab_choices()
        if self._compare_active:
            act_sync = menu.addAction("Sync Camera")
            act_sync.setCheckable(True)
            act_sync.setChecked(self._compare_sync_enabled)
            act_sync.toggled.connect(self.set_compare_sync)
            menu.addSeparator()
        if tabs:
            sub = menu.addMenu("Compare with Open Tab")
            for k, name in tabs:
                act_tab = sub.addAction(name)
                act_tab.triggered.connect(lambda _c=False, k=k: self.compare_with_tab(k))
        act_file = menu.addAction("Compare with File...", self._browse_compare_file)
        act_file.setEnabled(has_structure)
        act_snap = menu.addAction("Compare Current View (Snapshot)", self.compare_current_snapshot)
        act_snap.setEnabled(has_structure)
        if self._compare_active:
            menu.addSeparator()
            menu.addAction("Close Split Compare\tEsc", self.close_compare)
        return menu

    def _show_compare_menu(self) -> None:
        self._sync_compare_button()  # a click toggles the checkable button; the menu decides
        btn = getattr(self, "btn_compare_split", None)
        menu = self.build_compare_menu(btn)
        pos = btn.mapToGlobal(btn.rect().bottomLeft()) if btn is not None else self.mapToGlobal(self.rect().center())
        menu.exec(pos)
        self._sync_compare_button()

    def _compare_with_tab_from_palette(self) -> bool:
        tabs = self._compare_tab_choices()
        if not tabs:
            self._flash_status("Open another structure in a new tab to compare tabs", 3200)
            return False
        return self.compare_with_tab(tabs[0][0])

    def _compare_palette_entries(self) -> list[dict[str, Any]]:
        return [
            {"id": "compare_file", "label": "Split Compare: Compare with File...", "category": "View", "shortcut": "", "keywords": "split compare side by side diff file structure two viewports", "callback": self._browse_compare_file},
            {"id": "compare_tab", "label": "Split Compare: Compare with Open Tab", "category": "View", "shortcut": "", "keywords": "split compare side by side document tab pristine doped slab bulk", "callback": self._compare_with_tab_from_palette},
            {"id": "compare_snapshot", "label": "Split Compare: Compare Current View (Snapshot)", "category": "View", "shortcut": "", "keywords": "split compare snapshot before after freeze", "callback": self.compare_current_snapshot},
            {"id": "compare_sync", "label": "Split Compare: Toggle Camera Sync", "category": "View", "shortcut": "", "keywords": "split compare camera sync link lock orbit", "callback": self.toggle_compare_sync},
            {"id": "compare_close", "label": "Split Compare: Close", "category": "View", "shortcut": "Esc", "keywords": "split compare close hide exit", "callback": self.close_compare},
        ]


__all__ = ["COMPARE_MODES", "CompareControllerMixin"]
