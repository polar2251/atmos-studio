"""Blender preview, high-resolution rendering, batch export, and clipboard mixin."""

from __future__ import annotations

from collections import deque
import copy
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import uuid

import numpy as np
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QSpinBox,
)

from atmos_studio.cli import find_blender_executable, resolve_style_path
from atmos_studio.finishes import identify_finish_from_material
from atmos_studio.core.color_by import hex_colors_to_rgb_u8
from atmos_studio.core import (
    BlenderPreviewWorker,
    build_render_cli_args,
    composite_rgba_background,
    compute_preview_resolution,
    copy_pil_image_to_clipboard,
    embed_png_dpi,
    extract_input_path,
    GuiRenderConfig,
    open_folder as _open_folder,
    resolve_batch_output_paths,
    validate_gui_config,
)
from atmos_studio.viewport3d import (
    compose_dual_view_panel,
    preset_to_quat,
    quat_from_axis_angle,
    quat_mul,
    quat_to_axes,
    render_annotations_overlay,
    render_atom_labels_and_selection_overlay,
    render_colorbar_overlay,
    render_emitter_glow_underlay,
    render_legend_overlay,
    render_reference_axes_overlay,
    render_scale_bar_overlay,
    ViewportScene,
)


def _win_attr(name: str, default: Any) -> Any:
    """Resolve *name* from ``atmos_studio.qt_gui.window`` at call time for mock.patch compatibility."""
    win_mod = sys.modules.get("atmos_studio.qt_gui.window")
    if win_mod is not None and hasattr(win_mod, name):
        return getattr(win_mod, name)
    return default


def composite_export_background(
    pil_rgba: Any,
    save_bg_mode: str = "transparent",
    custom_bg_image: Any = None,
) -> Any:
    """Apply user-selected export background (``transparent``, ``dark``, ``white``, ``#RRGGBB``, or custom image)."""
    mode = str(save_bg_mode or "transparent").strip().lower()
    if mode in ("image", "custom image...") and custom_bg_image is not None:
        from PIL import Image, ImageOps

        fg = pil_rgba.convert("RGBA")
        bg_src = (
            Image.open(custom_bg_image).convert("RGBA")
            if isinstance(custom_bg_image, (str, Path))
            else custom_bg_image.convert("RGBA")
        )
        bg = ImageOps.fit(bg_src, fg.size, method=Image.Resampling.LANCZOS).convert("RGBA")
        bg.alpha_composite(fg)
        return bg
    return composite_rgba_background(pil_rgba, save_bg_mode)


class RenderControllerMixin:
    """Blender preview, high-resolution render, dual-panel, and batch export mixin."""

    def _on_back_to_live_3d(self) -> None:
        self._review_active = False
        self._last_highres_render = None
        self.viewport.clear_blender_preview()
        self._sync_bottom_pills()
        self.viewport.update()

    def _on_shortcut_copy(self) -> None:
        if hasattr(self, "_copy_drawer_table_tsv") and self._copy_drawer_table_tsv():
            return
        fw = _win_attr("QApplication", QApplication).focusWidget()
        if isinstance(fw, QPlainTextEdit):
            if fw.textCursor().hasSelection():
                fw.copy()
                self._flash_status("Copied selected text to clipboard")
            return
        if isinstance(fw, QLineEdit):
            if fw.hasSelectedText():
                fw.copy()
                self._flash_status("Copied selected text to clipboard")
            return
        for box in (getattr(self, "ai_chat_box", None), getattr(self, "log_box", None)):
            if box is not None and box.isVisible() and box.textCursor().hasSelection():
                box.copy()
                self._flash_status("Copied selected text to clipboard")
                return
        self._on_copy_image()

    def _on_copy_image(self) -> None:
        rec = self._last_highres_render
        img = rec.get("final_img").copy() if (isinstance(rec, dict) and rec.get("final_img") is not None) else None
        if img is None and self._vp_scene is not None:
            img = self.viewport.render_snapshot_pil()
        if img is None:
            self._flash_status("Load a structure first to copy image")
            return
        if _win_attr("copy_pil_image_to_clipboard", copy_pil_image_to_clipboard)(img):
            self._flash_status("Copied image to clipboard")
        else:
            _win_attr("QMessageBox", QMessageBox).warning(self, "Copy Image", "Clipboard copy failed on this system.")

    def _recomposite_highres_overlay(self, label: str) -> None:
        self._record_history_snapshot()
        rec = self._last_highres_render
        if not isinstance(rec, dict) or self._vp_scene is None:
            return
        raw_img = rec.get("raw_img")
        target_path = rec.get("target_path")
        rs = rec.get("snap")
        if raw_img is None or not isinstance(target_path, Path) or not isinstance(rs, dict):
            return
        rvp = rs.get("vp")
        if rvp is not None:
            rvp.legend_pos = tuple(self._vp_scene.legend_pos)
            rvp.axes_pos = tuple(self._vp_scene.axes_pos)
            rvp.colorbar_pos = self._vp_scene.colorbar_pos
        try:
            self._composite_and_save_highres(raw_img, target_path, rs)
            self._flash_status(f"Updated {label} position & saved {target_path.name}")
        except Exception as exc:
            self._append_log(f"Re-composite warning: {exc}")

    def _pack_structure_rgb_u8(self, sc: dict[str, Any]) -> np.ndarray | None:
        """Return compact ``(N, 3) uint8`` RGB array for the active structure or ``color_by_colors``."""
        cb_cols = sc.get("color_by_colors")
        if isinstance(cb_cols, list) and cb_cols:
            return hex_colors_to_rgb_u8(cb_cols)
        vp = getattr(self, "_vp_scene", None)
        n_sym = len(sc.get("symbols", []) or [])
        if vp is not None and len(getattr(vp, "positions", ())) == n_sym and hasattr(vp, "pack_atom_rgb_u8"):
            return vp.pack_atom_rgb_u8()
        cols = sc.get("colors")
        if isinstance(cols, list) and len(cols) == n_sym and n_sym > 0:
            return hex_colors_to_rgb_u8(cols)
        return None

    def _compute_structure_digest(self, sc: dict[str, Any]) -> str:
        """Compute a fast deterministic revision digest for structure arrays without 1 MB JSON dumps."""
        struct_ver = int(getattr(self, "_structure_version", 0))
        edit_seq = int(getattr(self, "_struct_edit_seq", 0))
        h = hashlib.blake2b(digest_size=16)
        h.update(f"{struct_ver}:{edit_seq}:{int(bool(sc.get('show_cell_vectors', False)))}:".encode("utf-8"))

        cb_meta = sc.get("color_by")
        if cb_meta is not None:
            h.update(b"cbm:")
            h.update(json.dumps(cb_meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))

        cb_rgb_u8 = sc.get("color_by_rgb_u8")
        cb_cols = sc.get("color_by_colors")
        if isinstance(cb_rgb_u8, np.ndarray):
            h.update(b"cbr:")
            h.update(np.ascontiguousarray(cb_rgb_u8, dtype=np.uint8).tobytes())
        elif isinstance(cb_cols, np.ndarray):
            h.update(b"cbc:")
            h.update(np.ascontiguousarray(cb_cols).tobytes())
        elif isinstance(cb_cols, (list, tuple)) and len(cb_cols) > 0:
            h.update(b"cbc:")
            h.update("|".join("" if c is None else str(c) for c in cb_cols).encode("utf-8"))

        alphas = sc.get("alphas")
        if alphas is not None and len(alphas) > 0:
            h.update(b"a:")
            h.update(np.asarray(alphas, dtype=np.float32).tobytes())

        dashed = sc.get("dashed_bonds")
        if dashed is not None and len(dashed) > 0:
            h.update(b"d:")
            try:
                h.update(np.asarray(dashed, dtype=np.int32).tobytes())
            except (TypeError, ValueError):
                h.update(json.dumps(dashed, separators=(",", ":")).encode("utf-8"))

        polys = sc.get("polyhedra")
        if polys is not None and len(polys) > 0:
            h.update(f"p:{len(polys)}:".encode("utf-8"))
            h.update(
                "".join(
                    f"{p.get('center', '')}:{p.get('color', '')}:{p.get('alpha', '')};"
                    for p in polys
                    if isinstance(p, dict)
                ).encode("utf-8")
            )

        lights = sc.get("light_sources")
        if lights is not None and len(lights) > 0:
            geom_lights = [
                (lc.get("index"), lc.get("color"), lc.get("intensity"))
                for lc in lights
                if isinstance(lc, dict)
            ]
            if geom_lights:
                h.update(b"l:")
                h.update(repr(geom_lights).encode("utf-8"))

        planes = sc.get("lattice_planes")
        if planes is not None and len(planes) > 0:
            h.update(b"lp:")
            planes_list = planes.tolist() if isinstance(planes, np.ndarray) else planes
            h.update(json.dumps(planes_list, sort_keys=True, separators=(",", ":")).encode("utf-8"))

        slabels = sc.get("site_labels")
        if slabels is not None and len(slabels) > 0:
            h.update(b"sl:")
            h.update("\0".join(str(x) for x in slabels).encode("utf-8"))

        isos = sc.get("isosurfaces")
        if isos is not None and len(isos) > 0:
            iso_sig = [
                (
                    int(m.get("sign", 1)),
                    int(m.get("vertex_count", len(m.get("vertices", [])))),
                    int(m.get("face_count", len(m.get("faces", [])))),
                    str(m.get("color", "")),
                    round(float(m.get("alpha", 0.45)), 3),
                    str(m.get("style", "")),
                )
                for m in isos
                if isinstance(m, dict)
            ]
            if iso_sig:
                h.update(b"iso:")
                h.update(repr(iso_sig).encode("utf-8"))

        return h.hexdigest()

    def _build_preview_cache_keys(
        self,
        base_style_path: Path,
        style_mtime: float,
        r_scale: float,
        b_mode: str,
        b_col: str,
        show_cell: bool,
        dark_cell: bool,
        crop_z: str | None,
        fin_key: str,
    ) -> tuple[str, str]:
        """Build matching (geom_key, scene_key) cache identifiers via fast immutable revision digests."""
        sc = self._structure_cache or {}
        struct_digest = self._compute_structure_digest(sc)
        pal_val = self.combo_palette.currentText().strip().lower() if hasattr(self, "combo_palette") else "jmol"
        poly_alpha_val = int(self.slider_poly_alpha.value()) if hasattr(self, "slider_poly_alpha") else 36
        vec_cfg_val = self._current_vectors_cfg() if hasattr(self, "_current_vectors_cfg") else {}
        iso_cfg_val = self._current_isosurfaces_cfg() if hasattr(self, "_current_isosurfaces_cfg") else {}
        show_atoms_val = bool(self.chk_show_atoms.isChecked()) if hasattr(self, "chk_show_atoms") else True
        geom_payload = [
            struct_digest,
            str(base_style_path),
            style_mtime,
            sorted(self._custom_element_colors.items()),
            sorted(self._custom_atom_colors.items()),
            sorted(self._custom_atom_materials.items()),
            sorted(self._custom_atom_styles.items()),
            self.combo_atom_style.currentText(),
            pal_val,
            poly_alpha_val,
            vec_cfg_val,
            iso_cfg_val,
            b_mode,
            b_col,
            round(r_scale, 4),
            show_atoms_val,
            bool(show_cell),
            dark_cell,
            crop_z,
            self._ai_style_overrides,
            (
                self._active_bond_rules().to_dict()
                if hasattr(self, "_active_bond_rules")
                and self._active_bond_rules() is not None
                and self._active_bond_rules().is_unified
                else None
            ),
            (
                round(float(self._key_light_azimuth), 2) if self._key_light_azimuth is not None else None,
                round(float(self._key_light_elevation), 2) if self._key_light_elevation is not None else None,
            ),
        ]
        geom_bytes = json.dumps(geom_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        geom_key = hashlib.blake2b(geom_bytes, digest_size=16).hexdigest()
        scene_key = f"{geom_key}:{fin_key}"
        return geom_key, scene_key

    def _snapshot_structure_cache(self) -> dict[str, Any] | None:
        if self._structure_cache is None:
            return None
        snap = dict(self._structure_cache)
        if hasattr(self, "chk_show_atoms"):
            snap["show_atoms"] = bool(self.chk_show_atoms.isChecked())
        rules = self._active_bond_rules() if hasattr(self, "_active_bond_rules") else None
        if rules is not None and rules.is_unified:
            snap["bond_rules"] = rules.to_dict()
        else:
            snap.pop("bond_rules", None)
        for key in ("alphas", "colors", "color_by_colors", "dashed_bonds", "polyhedra", "site_labels"):
            val = snap.get(key)
            if isinstance(val, list):
                snap[key] = list(val)
            elif isinstance(val, np.ndarray):
                snap[key] = val.tolist()
        isos = snap.get("isosurfaces")
        if isinstance(isos, list):
            snap["isosurfaces"] = [dict(m) if isinstance(m, dict) else m for m in isos]
        vecs = snap.get("vectors")
        if isinstance(vecs, dict):
            snap["vectors"] = {
                k: (v.tolist() if isinstance(v, np.ndarray) else (list(v) if isinstance(v, list) else v))
                for k, v in vecs.items()
            }
        for key in (
            "light_sources",
            "atom_colors",
            "atom_materials",
            "atom_styles",
            "dof",
            "annotations",
            "lattice_planes",
        ):
            val = snap.get(key)
            if val is not None:
                snap[key] = copy.deepcopy(val)
        return snap

    def _request_blender_preview(self, *, stage_two: bool = False) -> None:
        if getattr(self, "_closing", False) or not self.chk_auto_preview.isChecked():
            return
        if self._structure_cache is None or self._vp_scene is None:
            return
        tmp_root = Path(self._preview_tmp_dir.name)
        if not tmp_root.is_dir():
            return
        blender_raw = self.entry_blender.text().strip()
        if not blender_raw:
            if self._blender_probe_failed:
                return
            try:
                blender_raw = str(_win_attr("find_blender_executable", find_blender_executable)())
                self._blender_probe_failed = False
                self.entry_blender.setText(blender_raw)
            except FileNotFoundError:
                self._blender_probe_failed = True
                return
        blender_path = Path(blender_raw).expanduser()
        if not blender_path.is_file():
            return

        seq = self._bump_preview_seq()
        slot = seq % 4
        struct_json = tmp_root / f"preview_structure_v{self._structure_version}.json"
        struct_token = (self._structure_version, self._struct_edit_seq)
        worker = self._preview_worker
        use_worker_state = (
            isinstance(worker, _win_attr("BlenderPreviewWorker", BlenderPreviewWorker))
            and hasattr(worker, "has_structure_token")
            and "request" not in getattr(worker, "__dict__", {})
        )
        if use_worker_state:
            need_struct_write = not worker.has_structure_token(str(struct_json), struct_token)
        else:
            need_struct_write = (
                self._written_struct_version != self._structure_version
                or self._queued_struct_token != struct_token
            )

        style_name = self.combo_style.currentText().strip() or "default"
        style_path = _win_attr("resolve_style_path", resolve_style_path)(style_name)
        style_mtime = style_path.stat().st_mtime if style_path.is_file() else 0.0
        eff_style_path = style_path
        fin_key = self._current_finish_key()
        dark_cell = self._is_dark_backdrop()
        is_vdw = self._is_vdw_atom_style()
        pal_val = self.combo_palette.currentText().strip().lower() if hasattr(self, "combo_palette") else "jmol"
        poly_a_mod = hasattr(self, "slider_poly_alpha") and (self.slider_poly_alpha.value() != 36 or self.chk_polyhedra.isChecked())
        dimer_mod = hasattr(self, "chk_dimers") and (
            bool(self.chk_dimers.isChecked()) or bool(getattr(self, "_loaded_style_had_dimers", False))
        )
        vec_mod = (
            (self._has_nondefault_vectors_ui() or bool(getattr(self, "_loaded_style_had_vectors", False)))
            if hasattr(self, "_has_nondefault_vectors_ui")
            else False
        )
        cell_override = bool(self._explicit_style_active and self.chk_show_cell.isChecked())
        key_light_mod = self._key_light_azimuth is not None and self._key_light_elevation is not None
        raw_st = self._resolve_raw_style_dict()
        fin_mod = fin_key != "studio" or (
            identify_finish_from_material(raw_st.get("material")) not in (None, "studio")
        )
        planes_mod = bool(getattr(self, "_lattice_planes", None)) or bool(raw_st.get("lattice_planes"))
        if self._custom_element_colors or self._ai_style_overrides or fin_mod or dark_cell or is_vdw or pal_val != "jmol" or poly_a_mod or dimer_mod or vec_mod or cell_override or key_light_mod or planes_mod:
            eff_style_path = tmp_root / f"preview_style_{slot}.json"
            st_tmp = tmp_root / f".tmp_style_{slot}.json"
            st_tmp.write_text(
                json.dumps(self._resolve_style_dict(for_dark_bg=dark_cell), separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(st_tmp, eff_style_path)

        from atmos_studio.qt_gui.gl_viewport import VIEWPORT_QUALITY_PRESETS, normalize_viewport_quality

        vq_key = normalize_viewport_quality(
            getattr(self.viewport, "viewport_quality", "Medium") if hasattr(self, "viewport") else "Medium"
        )
        vq_preset = VIEWPORT_QUALITY_PRESETS[vq_key]

        use_draft_stage = False
        self._preview_stage_two_pending = False
        max_side = int(vq_preset["preview_long_edge"])
        prev_w, prev_h = _win_attr("compute_preview_resolution", compute_preview_resolution)(self._res_w, self._res_h, max_side=max_side)
        user_spp = max(8, int(self.spin_samples.value()))
        target_spp = int(vq_preset["preview_dof_samples" if self._vp_scene.dof_enabled else "preview_samples"])
        prev_samples = max(8, min(max(8, target_spp), user_spp))
        preview_profile = {
            "max_bounces": int(vq_preset.get("preview_max_bounces", 2)),
            "diffuse_bounces": int(vq_preset.get("preview_diffuse_bounces", 1)),
            "glossy_bounces": int(vq_preset.get("preview_glossy_bounces", 1)),
            "transmission_bounces": int(vq_preset.get("preview_transmission_bounces", 2)),
            "transparent_max_bounces": int(vq_preset.get("preview_transparent_bounces", 6)),
            "translucent_bounces": int(vq_preset.get("preview_translucent_bounces", 12)),
            "adaptive_threshold": float(vq_preset.get("preview_adaptive_threshold", 0.06)),
            "denoising_prefilter": str(vq_preset.get("preview_denoising_prefilter", "FAST")),
        }
        view_arg: str | dict[str, Any] = self._vp_scene.to_view_dict(prev_w, prev_h)
        r_scale, b_mode, b_col = self._effective_bonds_and_scale()
        crop_z = "auto" if self._crop_z_mode == "auto" else (self._crop_z_custom if self._crop_z_mode == "custom" else None)

        geom_key, scene_key = self._build_preview_cache_keys(
            base_style_path=style_path,
            style_mtime=style_mtime,
            r_scale=r_scale,
            b_mode=b_mode,
            b_col=b_col,
            show_cell=bool(self.chk_show_cell.isChecked()),
            dark_cell=dark_cell,
            crop_z=crop_z,
            fin_key=fin_key,
        )

        out_png = tmp_root / f"preview_{slot}.png"
        if not self._busy:
            self.lbl_status.setText(
                "Rendering fast draft Blender preview..." if use_draft_stage else "Rendering fast Blender preview..."
            )
        payload: dict[str, Any] = {
            "action": "render",
            "seq": seq,
            "draft_fast": bool(use_draft_stage),
            "preview_profile": preview_profile,
            "blender_exe": str(blender_path),
            "geom_key": geom_key,
            "scene_key": scene_key,
            "structure": str(struct_json),
            "style": str(eff_style_path),
            "crop_z": crop_z,
            "resolution": [prev_w, prev_h],
            "samples": prev_samples,
            "bonds": None if b_mode == "style" else b_mode,
            "bond_color": None if b_col == "style" else b_col,
            "radius_scale": float(r_scale),
            "no_cell": not bool(self.chk_show_cell.isChecked()),
            "fit_view": False,
            "view": view_arg,
            "out": str(out_png),
        }
        if need_struct_write:
            snap = self._snapshot_structure_cache()
            if snap is not None:
                payload["structure_snapshot"] = snap
                payload["structure_token"] = struct_token
                payload["structure_keep_count"] = 4
                self._written_struct_version = self._structure_version
                self._queued_struct_token = struct_token
        self._preview_worker.request(payload)

    def _on_preview_status(self, seq: int, msg: str) -> None:
        # Keep background Cycles preview status lightweight (never spin an animated QProgressBar over QOpenGLWidget)
        if seq == self._preview_seq and not self._busy:
            self.lbl_status.setText(msg)

    def _on_preview_done(self, seq: int, out_png_str: str) -> None:
        if seq != self._preview_seq or self.viewport.is_interacting or not self.chk_auto_preview.isChecked():
            return
        png_path = Path(out_png_str)
        if not png_path.is_file():
            return
        try:
            from PIL import Image

            raw_img = Image.open(png_path).convert("RGBA")
            self._raw_preview_pil = raw_img
            pil_img = raw_img
            if self._vp_scene is not None and self._vp_scene.light_sources:
                pil_img = render_emitter_glow_underlay(raw_img.copy(), self._vp_scene, raw_img.width, raw_img.height)
            self.viewport.set_blender_preview(pil_img)
            if self._preview_stage_two_pending:
                self._preview_stage_two_pending = False
                if not self._busy:
                    self.lbl_status.setText("Draft preview ready — refining crisp settle pass...")
                self._request_blender_preview(stage_two=True)
            elif not self._busy:
                if hasattr(self, "render_progress"):
                    self.render_progress.hide()
                self.lbl_status.setText("Cycles preview ready")
        except Exception as exc:
            self._append_log(f"Preview decode warning: {exc}")

    def _on_preview_err(self, seq: int, msg: str) -> None:
        self._written_struct_version = -1
        self._queued_struct_token = None
        if seq == self._preview_seq:
            self._append_log(f"Preview error: {msg}")
            if not self._busy:
                if hasattr(self, "render_progress"):
                    self.render_progress.hide()
                self.lbl_status.setText("GL 3D active (Blender preview failed)")

    def _collect_config(self) -> GuiRenderConfig:
        r_scale, b_mode, b_col = self._effective_bonds_and_scale()
        rep, bnd = self._current_boundary_and_replicate()
        if self._structure_cache is not None and not self._structure_cache.get("has_cell", False):
            rep = (1, 1, 1)
            bnd = None
        return GuiRenderConfig(
            input_path=extract_input_path(self.entry_input.text()),
            output_path=self.entry_output.text().strip(),
            style=self.combo_style.currentText().strip() or "default",
            view_mode="file" if self._view_file_value else "preset",
            view_preset=self._view_preset_value,
            view_file=self._view_file_value,
            fit_view=False,
            type_map=self.entry_type_map.text().strip() if hasattr(self, "entry_type_map") else "",
            replicate=rep,
            boundary=bnd,
            wrap=bool(self.chk_wrap.isChecked()) and not bool(getattr(self, "chk_unwrap", None) and self.chk_unwrap.isChecked()),
            unwrap=bool(getattr(self, "chk_unwrap", None) and self.chk_unwrap.isChecked()),
            crop_z_mode=self._crop_z_mode,
            crop_z_custom=self.entry_crop_z.text().strip() or "2.0,4.0",
            bonds=b_mode,
            bond_color=b_col,
            radius_scale=r_scale,
            show_cell=bool(self.chk_show_cell.isChecked()),
            resolution=(self._res_w, self._res_h),
            samples=int(self.spin_samples.value()),
            blender_exe=self.entry_blender.text().strip(),
        )

    def _effective_cfg_for_cli(self, cfg: GuiRenderConfig) -> GuiRenderConfig:
        eff_input = cfg.input_path
        eff_rep = cfg.replicate
        eff_bnd = cfg.boundary
        eff_style = cfg.style
        fin_key = self._current_finish_key()
        save_dark_cell = self.save_bg_mode == "dark" or (self.save_bg_mode == "image" and self._is_dark_backdrop())
        pal_val = self.combo_palette.currentText().strip().lower() if hasattr(self, "combo_palette") else "jmol"
        poly_a_mod = hasattr(self, "slider_poly_alpha") and (self.slider_poly_alpha.value() != 36 or self.chk_polyhedra.isChecked())
        dimer_mod = hasattr(self, "chk_dimers") and (
            bool(self.chk_dimers.isChecked()) or bool(getattr(self, "_loaded_style_had_dimers", False))
        )
        vec_mod = (
            (self._has_nondefault_vectors_ui() or bool(getattr(self, "_loaded_style_had_vectors", False)))
            if hasattr(self, "_has_nondefault_vectors_ui")
            else False
        )
        iso_mod = (
            (self._has_nondefault_isosurfaces_ui() or bool(getattr(self, "_loaded_style_had_isosurfaces", False)))
            if hasattr(self, "_has_nondefault_isosurfaces_ui")
            else False
        )
        cell_override = bool(self._explicit_style_active and self.chk_show_cell.isChecked())
        key_light_mod = self._key_light_azimuth is not None and self._key_light_elevation is not None
        raw_st = self._resolve_raw_style_dict()
        fin_mod = fin_key != "studio" or (
            identify_finish_from_material(raw_st.get("material")) not in (None, "studio")
        )
        planes_mod = bool(getattr(self, "_lattice_planes", None)) or bool(raw_st.get("lattice_planes"))
        if self._custom_element_colors or self._ai_style_overrides or self._annotations or fin_mod or save_dark_cell or self._is_vdw_atom_style() or pal_val != "jmol" or poly_a_mod or dimer_mod or vec_mod or iso_mod or cell_override or key_light_mod or planes_mod:
            tmp_fd, tmp_name = tempfile.mkstemp(prefix="atomic_qt_style_", suffix=".json")
            os.close(tmp_fd)
            sp = Path(tmp_name)
            sp.write_text(json.dumps(self._resolve_style_dict(for_dark_bg=save_dark_cell), indent=2), encoding="utf-8")
            self._track_temp_view_file(sp)
            eff_style = str(sp)

        if self._structure_cache is not None:
            tmp_sfd, tmp_sname = tempfile.mkstemp(prefix="atomic_qt_struct_", suffix=".json")
            os.close(tmp_sfd)
            spath = Path(tmp_sname)
            struct_out = self._snapshot_structure_cache() or dict(self._structure_cache)
            spath.write_text(json.dumps(struct_out), encoding="utf-8")
            self._track_temp_view_file(spath)
            eff_input = str(spath)
            eff_rep = (1, 1, 1)
            eff_bnd = None

        if self._vp_scene is not None:
            vd = self._vp_scene.to_view_dict(cfg.resolution[0], cfg.resolution[1])
            tmp_vfd, tmp_vname = tempfile.mkstemp(prefix="atomic_qt_view_", suffix=".json")
            os.close(tmp_vfd)
            vp_path = Path(tmp_vname)
            vp_path.write_text(json.dumps(vd, indent=2), encoding="utf-8")
            self._track_temp_view_file(vp_path)
            v_mode, v_file = "file", str(vp_path)
        else:
            v_mode, v_file = cfg.view_mode, cfg.view_file

        return GuiRenderConfig(
            input_path=eff_input,
            output_path=cfg.output_path,
            style=eff_style,
            view_mode=v_mode,
            view_preset=cfg.view_preset,
            view_file=v_file,
            fit_view=False,
            type_map=cfg.type_map,
            replicate=eff_rep,
            boundary=eff_bnd,
            wrap=cfg.wrap if self._structure_cache is None else False,
            unwrap=cfg.unwrap if self._structure_cache is None else False,
            crop_z_mode=cfg.crop_z_mode,
            crop_z_custom=cfg.crop_z_custom,
            bonds=cfg.bonds,
            bond_color=cfg.bond_color,
            radius_scale=cfg.radius_scale,
            show_cell=cfg.show_cell,
            resolution=cfg.resolution,
            samples=cfg.samples,
            blender_exe=cfg.blender_exe,
            save_blend=cfg.save_blend,
        )

    def _popen_cli(self, cli_args: list[str]) -> subprocess.Popen[str]:
        cmd = [sys.executable, "-m", "atmos_studio.cli", *cli_args]
        kwargs: dict[str, Any] = {
            "stdout": _win_attr("subprocess", subprocess).PIPE,
            "stderr": _win_attr("subprocess", subprocess).STDOUT,
            "text": True,
            "bufsize": 1,
        }
        flags = getattr(_win_attr("subprocess", subprocess), "CREATE_NO_WINDOW", 0)
        if flags:
            kwargs["creationflags"] = flags
        return _win_attr("subprocess", subprocess).Popen(cmd, **kwargs)

    def _set_busy(self, busy: bool, status_text: str) -> None:
        self._busy = busy
        has_doc = self._structure_cache is not None
        self.btn_render.setEnabled(has_doc and not busy)
        if hasattr(self, "btn_studio_render_highres"):
            self.btn_studio_render_highres.setEnabled(has_doc and not busy)
        if hasattr(self, "btn_render_menu"):
            self.btn_render_menu.setEnabled(not busy)
        for act_attr in ("_act_render_png", "_act_render_panel", "_act_render_batch", "_act_export_animation", "_act_open_blender"):
            act_obj = getattr(self, act_attr, None)
            if act_obj is not None:
                act_obj.setEnabled(not busy)
        if busy:
            self._toast_timer.stop()
            self.lbl_status.setText(status_text)
            self.render_progress.setRange(0, 0)
            self.render_progress.show()
            self.btn_cancel_render.show()
            if hasattr(self, "status_toast"):
                self.status_toast.show()
                self._reposition_canvas_overlays()
        else:
            self.render_progress.hide()
            self.btn_cancel_render.hide()
            if status_text.strip():
                self._flash_status(status_text, 2600)
            elif hasattr(self, "status_toast"):
                self.status_toast.hide()

    def _on_cancel_render(self) -> None:
        self._render_cancelled = True
        self._written_struct_version = -1
        self._queued_struct_token = None
        proc = self._active_render_proc
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.kill()
            except Exception:
                pass
        if hasattr(self._preview_worker, "cancel_active"):
            try:
                self._preview_worker.cancel_active()
            except Exception:
                pass
        self._append_log("Render cancelled by user.")
        self.lbl_status.setText("Cancelling render...")

    def _ensure_blender_ready(self) -> str | None:
        raw = self.entry_blender.text().strip()
        if raw and Path(raw).expanduser().is_file():
            return str(Path(raw).expanduser())
        try:
            exe = str(_win_attr("find_blender_executable", find_blender_executable)())
            self.entry_blender.setText(exe)
            return exe
        except FileNotFoundError:
            _win_attr("QMessageBox", QMessageBox).warning(
                self,
                "Blender Not Found",
                "Could not locate Blender executable. Set the Blender path in the Render tab first.",
            )
            return None

    def _on_render(self) -> None:
        blender_ready_exe = self._ensure_blender_ready()
        if self._busy or blender_ready_exe is None:
            return
        try:
            cfg = self._collect_config()
            in_path = _win_attr("validate_gui_config", validate_gui_config)(cfg)
            cli_cfg = self._effective_cfg_for_cli(cfg)
        except Exception as exc:
            _win_attr("QMessageBox", QMessageBox).critical(self, "Invalid Configuration", str(exc))
            return

        out_png = Path(cfg.output_path).expanduser() if cfg.output_path.strip() else in_path.with_suffix(".png")
        self.entry_output.setText(str(out_png))
        tmp_raw_png = out_png.with_name(f".{out_png.stem}.atmos_tmp_{os.getpid()}.png")
        args = _win_attr("build_render_cli_args", build_render_cli_args)(cli_cfg, out_png=tmp_raw_png)
        if "--raw-rgba" not in args:
            args.append("--raw-rgba")
        snap_vp = None
        if self._vp_scene is not None:
            snap_vp = copy.copy(self._vp_scene)
            snap_vp.quat = tuple(self._vp_scene.quat)
            snap_vp.target = self._vp_scene.target.copy()
            snap_vp.axes_pos = tuple(self._vp_scene.axes_pos)
            snap_vp.legend_pos = tuple(self._vp_scene.legend_pos)
            snap_vp.colorbar_pos = self._vp_scene.colorbar_pos
            snap_vp.light_sources = [dict(lc) for lc in self._vp_scene.light_sources]
            snap_vp.selected_atoms = set(self._vp_scene.selected_atoms)
            snap_vp.selection_order = list(self._vp_scene.selection_order)
            snap_vp.annotations = copy.deepcopy(self._vp_scene.annotations)
        self._last_highres_render = None
        self._render_snap = {
            "final_path": out_png,
            "vp": snap_vp,
            "res_w": int(self._res_w),
            "res_h": int(self._res_h),
            "dpi": int(self._target_dpi),
            "save_bg": self.save_bg_mode,
            "custom_save_bg_image": self._custom_save_bg_pil if self._custom_save_bg_pil is not None else self._custom_bg_pil,
            "dark_backdrop": self._is_dark_backdrop(),
            "scale_bar": bool(self.chk_scale_bar.isChecked()),
            "show_axes": bool(self.chk_show_axes.isChecked()),
            "labels": bool(self.chk_labels.isChecked()),
            "show_legend": bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
            "sel_outline": bool(self._selected_atoms and self.chk_selection_outline.isChecked()),
        }
        self._task_start = time.monotonic()
        self._render_cancelled = False
        self._set_busy(True, "Running High-Res Cycles render...")
        self._append_log(f"$ atmos {' '.join(args)}")

        use_warm = (
            isinstance(self._preview_worker, _win_attr("BlenderPreviewWorker", BlenderPreviewWorker))
            and hasattr(self._preview_worker, "render_final")
            and not cli_cfg.save_blend
            and Path(cli_cfg.input_path).suffix.lower() == ".json"
            and all(abs(float(x) - 1.0) <= 1e-9 for x in cli_cfg.replicate)
            and cli_cfg.boundary is None
        )
        warm_payload: dict[str, Any] | None = None
        if use_warm:
            try:
                style_arg = str(_win_attr("resolve_style_path", resolve_style_path)(cli_cfg.style))
                base_style_path = _win_attr("resolve_style_path", resolve_style_path)(cfg.style)
                base_style_mtime = base_style_path.stat().st_mtime if base_style_path.is_file() else 0.0
                fin_key = self._current_finish_key()
                view_arg = cli_cfg.view_file if cli_cfg.view_mode == "file" else cli_cfg.view_preset
                crop_z_val = (
                    "auto"
                    if cli_cfg.crop_z_mode == "auto"
                    else (cli_cfg.crop_z_custom if cli_cfg.crop_z_mode == "custom" else None)
                )
                geom_key, scene_key = self._build_preview_cache_keys(
                    base_style_path=base_style_path,
                    style_mtime=base_style_mtime,
                    r_scale=float(cli_cfg.radius_scale),
                    b_mode=cli_cfg.bonds,
                    b_col=cli_cfg.bond_color,
                    show_cell=bool(cli_cfg.show_cell),
                    dark_cell=(self.save_bg_mode == "dark"),
                    crop_z=crop_z_val,
                    fin_key=fin_key,
                )
                warm_seq = self._bump_preview_seq()
                warm_payload = {
                    "action": "render",
                    "mode": "final",
                    "seq": warm_seq,
                    "blender_exe": blender_ready_exe,
                    "geom_key": geom_key,
                    "scene_key": scene_key,
                    "structure": str(Path(cli_cfg.input_path).resolve()),
                    "style": style_arg,
                    "crop_z": crop_z_val,
                    "resolution": [int(cli_cfg.resolution[0]), int(cli_cfg.resolution[1])],
                    "samples": int(cli_cfg.samples),
                    "bonds": None if cli_cfg.bonds == "style" else cli_cfg.bonds,
                    "bond_color": None if cli_cfg.bond_color == "style" else cli_cfg.bond_color,
                    "radius_scale": float(cli_cfg.radius_scale),
                    "no_cell": not bool(cli_cfg.show_cell),
                    "fit_view": bool(cli_cfg.fit_view),
                    "view": view_arg,
                    "out": str(tmp_raw_png.resolve()),
                }
            except Exception:
                warm_payload = None

        if warm_payload is not None:
            self._written_struct_version = -1
            self._queued_struct_token = None

        def worker() -> None:
            if warm_payload is not None:
                rc = self._preview_worker.render_final(
                    warm_payload,
                    on_log=lambda line: self._bridge.render_log.emit(line),
                )
                self._bridge.render_done.emit("render", int(rc), str(tmp_raw_png))
                return
            proc = self._popen_cli(args)
            self._active_render_proc = proc
            try:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    self._bridge.render_log.emit(raw_line.rstrip())
                rc = proc.wait()
            finally:
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                if self._active_render_proc is proc:
                    self._active_render_proc = None
            self._bridge.render_done.emit("render", int(rc), str(out_png))

        threading.Thread(target=worker, daemon=True).start()

    def _composite_and_save_highres(self, raw_img: Any, target_path: Path, rs: dict[str, Any]) -> None:
        """Composite High-Res PNG overlays, save to disk, and display clean unbaked preview."""
        rvp = rs.get("vp", self._vp_scene)
        r_w = int(rs.get("res_w", self._res_w))
        r_h = int(rs.get("res_h", self._res_h))
        r_dpi = int(rs.get("dpi", self._target_dpi))
        save_bg = str(rs.get("save_bg", self.save_bg_mode)).strip()
        sb_low = save_bg.lower()
        if sb_low == "dark":
            overlay_dark = True
        elif sb_low in ("white", "transparent"):
            overlay_dark = False
        elif sb_low == "image":
            c_img = rs.get("custom_save_bg_image")
            if c_img is not None:
                try:
                    from PIL import Image

                    src_im = Image.open(c_img) if isinstance(c_img, (str, Path)) else c_img
                    thumb = np.asarray(src_im.convert("RGB").resize((16, 16)), dtype=np.float32)
                    lum = float(np.mean(0.299 * thumb[:, :, 0] + 0.587 * thumb[:, :, 1] + 0.114 * thumb[:, :, 2]))
                    overlay_dark = lum < 150.0
                except Exception:
                    overlay_dark = bool(getattr(self.viewport, "_custom_bg_is_dark", True))
            else:
                overlay_dark = bool(getattr(self.viewport, "_custom_bg_is_dark", True))
        elif sb_low.startswith("#") and len(sb_low) == 7:
            try:
                r_h, g_h, b_h = int(sb_low[1:3], 16), int(sb_low[3:5], 16), int(sb_low[5:7], 16)
                overlay_dark = (0.299 * r_h + 0.587 * g_h + 0.114 * b_h) < 150.0
            except ValueError:
                overlay_dark = False
        else:
            overlay_dark = False

        preview_base = raw_img.copy()
        if rvp is not None and rvp.light_sources:
            preview_base = render_emitter_glow_underlay(preview_base, rvp, preview_base.width, preview_base.height)

        out_img = preview_base.copy()
        if rvp is not None:
            overlay = getattr(getattr(self, "viewport", None), "_overlay", None)
            if overlay is not None and hasattr(overlay, "paint_onto"):
                from PIL import Image

                export_vp = copy.copy(rvp)
                export_vp.show_scale_bar = bool(rs.get("scale_bar", self.chk_scale_bar.isChecked()))
                export_vp.show_axes = bool(rs.get("show_axes", self.chk_show_axes.isChecked()))
                export_vp.show_labels = bool(rs.get("labels", self.chk_labels.isChecked()))
                export_vp.show_legend = bool(rs.get("show_legend", False))
                export_vp.show_selection_highlight = bool(
                    rs.get("sel_outline", self._selected_atoms and self.chk_selection_outline.isChecked())
                )
                export_vp.axes_labels = True
                export_vp.dark_backdrop = overlay_dark
                rgba_img = out_img.convert("RGBA")
                ow, oh = rgba_img.size
                raw_bytes = rgba_img.tobytes("raw", "RGBA")
                qimg = QImage(raw_bytes, ow, oh, ow * 4, QImage.Format.Format_RGBA8888).copy()
                painter = QPainter(qimg)
                try:
                    overlay.paint_onto(
                        painter,
                        ow,
                        oh,
                        include_active_pixmap=False,
                        for_export=True,
                        scene_override=export_vp,
                        dark_bg_override=overlay_dark,
                        export_full_frame=True,
                    )
                finally:
                    painter.end()
                out_img = Image.frombytes("RGBA", (qimg.width(), qimg.height()), bytes(qimg.constBits()), "raw", "RGBA")
            else:
                if rs.get("scale_bar", self.chk_scale_bar.isChecked()):
                    render_scale_bar_overlay(out_img, rvp, r_w, r_h, dark_backdrop=overlay_dark, transparent_bg=(sb_low == "transparent"))
                if rs.get("show_axes", self.chk_show_axes.isChecked()):
                    cv = rvp.cell_vecs if rvp.has_cell else None
                    render_reference_axes_overlay(
                        out_img,
                        rvp.quat,
                        axes_pos=tuple(rvp.axes_pos),
                        show_labels=True,
                        dark_backdrop=overlay_dark,
                        cell_vecs=cv,
                        show_disc=False,
                    )
                draw_lbls = bool(rs.get("labels", self.chk_labels.isChecked()))
                draw_sel = bool(rs.get("sel_outline", self._selected_atoms and self.chk_selection_outline.isChecked()))
                if draw_lbls or draw_sel:
                    render_atom_labels_and_selection_overlay(
                        out_img,
                        rvp,
                        r_w,
                        r_h,
                        draw_labels=draw_lbls,
                        draw_selection=draw_sel,
                    )
                if getattr(rvp, "annotations", None):
                    render_annotations_overlay(out_img, rvp, r_w, r_h, dark_backdrop=overlay_dark)
                if bool(rs.get("show_legend", False)):
                    render_legend_overlay(
                        out_img,
                        rvp,
                        r_w,
                        r_h,
                        dark_backdrop=overlay_dark,
                        legend_pos=getattr(rvp, "legend_pos", (0.03, 0.03)),
                    )
                if getattr(rvp, "colormap_info", None) is not None:
                    cm_i = rvp.colormap_info
                    cm_title = str(cm_i[3]) if len(cm_i) >= 4 and cm_i[3] else "Z (Å)"
                    render_colorbar_overlay(
                        out_img,
                        str(cm_i[0]),
                        float(cm_i[1]),
                        float(cm_i[2]),
                        title=cm_title,
                        dark_backdrop=overlay_dark,
                        colorbar_pos=getattr(rvp, "colorbar_pos", None),
                    )
        final_img = _win_attr("composite_export_background", composite_export_background)(
            out_img,
            save_bg,
            custom_bg_image=rs.get("custom_save_bg_image"),
        )
        final_img.save(target_path, format="PNG", dpi=(r_dpi, r_dpi))
        self.viewport.set_blender_preview(preview_base, baked_overlays=False)
        self._last_highres_render = {
            "raw_img": raw_img,
            "final_img": final_img,
            "target_path": target_path,
            "snap": dict(rs),
        }

    def _bump_preview_seq(self) -> int:
        lock = getattr(self, "_preview_seq_lock", None)
        if lock is not None:
            with lock:
                self._preview_seq += 1
                return self._preview_seq
        self._preview_seq += 1
        return self._preview_seq

    def _track_temp_view_file(self, path: Path, *, max_keep: int = 32) -> None:
        self._temp_view_files.append(path)
        while len(self._temp_view_files) > max_keep:
            old = self._temp_view_files.pop(0)
            try:
                old.unlink(missing_ok=True)
            except OSError:
                pass

    def _on_render_done(self, mode: str, rc: int, target_str: str) -> None:
        elapsed = time.monotonic() - self._task_start
        target_path = Path(target_str)
        if self._render_cancelled:
            if mode == "render" and (self._render_snap or {}).get("final_path") is not None:
                try:
                    target_path.unlink(missing_ok=True)
                except OSError:
                    pass
                self._render_snap = None
            self._set_busy(False, f"Cancelled after {elapsed:.1f}s")
            return
        if rc != 0:
            if mode == "render" and (self._render_snap or {}).get("final_path") is not None:
                try:
                    target_path.unlink(missing_ok=True)
                except OSError:
                    pass
                self._render_snap = None
            self._set_busy(False, f"Render failed (exit {rc}) after {elapsed:.1f}s")
            _win_attr("QMessageBox", QMessageBox).critical(self, "Render Failed", f"Blender CLI exited with status {rc}. Open Log for details.")
            return
        if mode == "render":
            self._bump_preview_seq()
            rs = dict(self._render_snap or {})
            final_path = Path(rs.get("final_path", target_path))
            is_temp_raw = final_path != target_path
            r_w = int(rs.get("res_w", self._res_w))
            r_h = int(rs.get("res_h", self._res_h))
            r_dpi = int(rs.get("dpi", self._target_dpi))
            composed_ok = False
            if target_path.is_file():
                try:
                    from PIL import Image

                    raw_img = Image.open(target_path).convert("RGBA")
                    self._composite_and_save_highres(raw_img, final_path, rs)
                    composed_ok = True
                except Exception as exc:
                    self._append_log(f"Post-process warning: {exc}")
                    self._flash_status(f"Post-process warning: {exc}", 3600)
                finally:
                    if is_temp_raw:
                        try:
                            target_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    self._render_snap = None
            self._set_busy(False, f"Rendered {final_path.name} in {elapsed:.1f}s ({r_dpi} DPI)")
            if composed_ok and hasattr(self, "_record_user_preference_event"):
                try:
                    self._record_user_preference_event(
                        {
                            "backdrop": self.combo_backdrop.currentText() if hasattr(self, "combo_backdrop") else "",
                            "palette": self.combo_palette.currentText() if hasattr(self, "combo_palette") else "",
                            "texture": self.combo_texture.currentText() if hasattr(self, "combo_texture") else "",
                            "polyhedra": bool(self.chk_polyhedra.isChecked()) if hasattr(self, "chk_polyhedra") else False,
                        }
                    )
                except Exception:
                    pass
            if composed_ok and hasattr(self, "review_strip") and final_path.is_file():
                self.lbl_review_info.setText(
                    f'<span style="color:#8B98A5;">Saved </span>'
                    f'<span style="color:#EEF3F7; font-weight:600;">{html.escape(final_path.name)}</span>'
                    f'<span style="color:#8B98A5;"> &nbsp;·&nbsp; {r_w}×{r_h} &nbsp;·&nbsp; {r_dpi} DPI</span>'
                )
                self._review_active = True
                self._sync_bottom_pills()
        elif mode == "open_blender":
            self._set_busy(False, f"Opening {target_path.name} in Blender...")
            _win_attr("subprocess", subprocess).Popen([self._pending_blender_exe, str(target_path)])

    def _on_render_top_side_panel(self) -> None:
        if self._busy or self._ensure_blender_ready() is None:
            return
        try:
            cfg = self._collect_config()
            in_path = _win_attr("validate_gui_config", validate_gui_config)(cfg)
            cli_cfg = self._effective_cfg_for_cli(cfg)
        except Exception as exc:
            _win_attr("QMessageBox", QMessageBox).critical(self, "Invalid Configuration", str(exc))
            return

        base_out = Path(cfg.output_path).expanduser() if cfg.output_path.strip() else in_path.with_suffix(".png")
        panel_png = base_out.with_name(f"{base_out.stem}_panel.png")
        save_bg = self.save_bg_mode
        panel_custom_bg = self._custom_save_bg_pil if self._custom_save_bg_pil is not None else self._custom_bg_pil
        dark_bg = (
            bool(getattr(self.viewport, "_custom_bg_is_dark", True))
            if save_bg == "image"
            else (self._is_dark_backdrop() if save_bg == "transparent" else (save_bg != "white"))
        )
        transparent_panel = save_bg in ("transparent", "image")
        panel_struct = self._snapshot_structure_cache() if self._structure_cache is not None else None
        panel_style = self._resolve_style_dict(for_dark_bg=dark_bg) if panel_struct else None
        panel_crop_z = self._parse_crop_z_tuple()
        panel_scale_bar = bool(self.chk_scale_bar.isChecked())
        panel_show_axes = bool(self.chk_show_axes.isChecked())
        panel_labels = bool(self.chk_labels.isChecked())
        panel_show_legend = bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False
        panel_axes_pos = tuple(self._vp_scene.axes_pos) if self._vp_scene is not None else (0.12, 0.86)
        panel_colorbar_pos = self._vp_scene.colorbar_pos if self._vp_scene is not None else None
        panel_dpi = int(self._target_dpi)
        panel_blender_exe = str(self._ensure_blender_ready() or "")
        panel_geom_key = panel_scene_key = panel_style_arg = ""
        use_warm_panel = (
            isinstance(self._preview_worker, _win_attr("BlenderPreviewWorker", BlenderPreviewWorker))
            and hasattr(self._preview_worker, "render_final")
            and panel_struct is not None
            and bool(panel_blender_exe)
        )
        if use_warm_panel:
            try:
                base_style_path = _win_attr("resolve_style_path", resolve_style_path)(cfg.style)
                base_style_mtime = base_style_path.stat().st_mtime if base_style_path.is_file() else 0.0
                fin_key = self._current_finish_key()
                crop_z_val = (
                    "auto"
                    if cli_cfg.crop_z_mode == "auto"
                    else (cli_cfg.crop_z_custom if cli_cfg.crop_z_mode == "custom" else None)
                )
                panel_geom_key, panel_scene_key = self._build_preview_cache_keys(
                    base_style_path=base_style_path,
                    style_mtime=base_style_mtime,
                    r_scale=float(cli_cfg.radius_scale),
                    b_mode=cli_cfg.bonds,
                    b_col=cli_cfg.bond_color,
                    show_cell=bool(cli_cfg.show_cell),
                    dark_cell=(save_bg == "dark"),
                    crop_z=crop_z_val,
                    fin_key=fin_key,
                )
                panel_style_arg = str(_win_attr("resolve_style_path", resolve_style_path)(cli_cfg.style))
            except Exception:
                use_warm_panel = False

        if use_warm_panel:
            self._written_struct_version = -1
            self._queued_struct_token = None
        self._task_start = time.monotonic()
        self._render_cancelled = False
        self._set_busy(True, "Rendering Top + Side panel...")

        def worker() -> None:
            from PIL import Image

            with tempfile.TemporaryDirectory(prefix="atomic_qt_panel_") as tmp_dir:
                tmp_p = Path(tmp_dir)
                top_png, side_png = tmp_p / "top.png", tmp_p / "side.png"
                warm_struct_path = tmp_p / "panel_struct.json"
                if use_warm_panel and panel_struct is not None:
                    warm_struct_path.write_text(json.dumps(panel_struct, separators=(",", ":")), encoding="utf-8")
                crop_z_val = (
                    "auto"
                    if cli_cfg.crop_z_mode == "auto"
                    else (cli_cfg.crop_z_custom if cli_cfg.crop_z_mode == "custom" else None)
                )
                for preset, out_p in (("c", top_png), ("side-oblique", side_png)):
                    if self._render_cancelled:
                        self._bridge.panel_done.emit(1, str(panel_png), "Cancelled")
                        return
                    rc = 1
                    if use_warm_panel:
                        panel_seq = self._bump_preview_seq()
                        rc = self._preview_worker.render_final(
                            {
                                "action": "render",
                                "mode": "final",
                                "seq": panel_seq,
                                "blender_exe": panel_blender_exe,
                                "geom_key": panel_geom_key,
                                "scene_key": panel_scene_key,
                                "structure": str(warm_struct_path),
                                "style": panel_style_arg,
                                "crop_z": crop_z_val,
                                "resolution": [int(cli_cfg.resolution[0]), int(cli_cfg.resolution[1])],
                                "samples": int(cli_cfg.samples),
                                "bonds": None if cli_cfg.bonds == "style" else cli_cfg.bonds,
                                "bond_color": None if cli_cfg.bond_color == "style" else cli_cfg.bond_color,
                                "radius_scale": float(cli_cfg.radius_scale),
                                "no_cell": not bool(cli_cfg.show_cell),
                                "fit_view": True,
                                "view": preset,
                                "out": str(out_p.resolve()),
                            },
                            on_log=lambda line: self._bridge.render_log.emit(line),
                        )
                    if rc != 0 and not self._render_cancelled:
                        c = GuiRenderConfig(
                            input_path=cli_cfg.input_path,
                            output_path=str(out_p),
                            style=cli_cfg.style,
                            view_mode="preset",
                            view_preset=preset,
                            fit_view=True,
                            replicate=cli_cfg.replicate,
                            boundary=cli_cfg.boundary,
                            wrap=cli_cfg.wrap,
                            crop_z_mode=cli_cfg.crop_z_mode,
                            crop_z_custom=cli_cfg.crop_z_custom,
                            bonds=cli_cfg.bonds,
                            bond_color=cli_cfg.bond_color,
                            radius_scale=cli_cfg.radius_scale,
                            show_cell=cli_cfg.show_cell,
                            resolution=cli_cfg.resolution,
                            samples=cli_cfg.samples,
                            blender_exe=cli_cfg.blender_exe,
                        )
                        panel_args = _win_attr("build_render_cli_args", build_render_cli_args)(c, out_png=out_p)
                        if "--raw-rgba" not in panel_args:
                            panel_args.append("--raw-rgba")
                        proc = self._popen_cli(panel_args)
                        self._active_render_proc = proc
                        try:
                            assert proc.stdout is not None
                            for line in proc.stdout:
                                self._bridge.render_log.emit(line.rstrip())
                            rc = proc.wait()
                        finally:
                            if proc.stdout is not None:
                                try:
                                    proc.stdout.close()
                                except Exception:
                                    pass
                            if self._active_render_proc is proc:
                                self._active_render_proc = None
                    if rc != 0 or self._render_cancelled:
                        msg = "Cancelled" if self._render_cancelled else f"Panel render exited with status {rc}"
                        self._bridge.panel_done.emit(int(rc if rc != 0 else 1), str(panel_png), msg)
                        return
                top_img = Image.open(top_png).convert("RGBA")
                side_img = Image.open(side_png).convert("RGBA")
                need_panel_vp = (
                    panel_struct is not None
                    and panel_style is not None
                    and (
                        bool(panel_struct.get("light_sources"))
                        or bool(panel_struct.get("annotations"))
                        or bool(panel_style.get("annotations"))
                        or panel_scale_bar
                        or panel_show_axes
                        or panel_labels
                        or panel_show_legend
                        or bool(panel_struct.get("color_by_colors"))
                        or bool(panel_struct.get("color_by"))
                    )
                )
                if need_panel_vp and panel_struct is not None and panel_style is not None:
                    for preset, img in (("c", top_img), ("side-oblique", side_img)):
                        vp_p = ViewportScene.from_neutral_dict(
                            panel_struct,
                            style=panel_style,
                            radius_scale=cli_cfg.radius_scale,
                            bonds_mode="none",
                            bond_color=cli_cfg.bond_color,
                            show_cell=bool(cli_cfg.show_cell),
                            dark_backdrop=dark_bg,
                        )
                        cell = vp_p.cell_vecs if vp_p.has_cell else None
                        vp_p.fit_camera(
                            quat=preset_to_quat(preset, cell),
                            aspect=img.width / max(1, img.height),
                            crop_z=panel_crop_z,
                        )
                        if vp_p.light_sources:
                            img = render_emitter_glow_underlay(img, vp_p, img.width, img.height)
                        if panel_scale_bar:
                            render_scale_bar_overlay(
                                img,
                                vp_p.ortho_scale,
                                img.width,
                                img.height,
                                dark_backdrop=dark_bg,
                                vp=vp_p,
                                transparent_bg=transparent_panel,
                            )
                        if panel_show_axes:
                            render_reference_axes_overlay(
                                img,
                                vp_p.quat,
                                axes_pos=panel_axes_pos,
                                show_labels=True,
                                dark_backdrop=dark_bg,
                                cell_vecs=vp_p.cell_vecs if vp_p.has_cell else None,
                                show_disc=False,
                            )
                        if panel_labels:
                            render_atom_labels_and_selection_overlay(
                                img,
                                vp_p,
                                img.width,
                                img.height,
                                draw_labels=True,
                                draw_selection=False,
                            )
                        if getattr(vp_p, "annotations", None):
                            render_annotations_overlay(
                                img,
                                vp_p,
                                img.width,
                                img.height,
                                dark_backdrop=dark_bg,
                            )
                        if panel_show_legend:
                            render_legend_overlay(
                                img,
                                vp_p,
                                img.width,
                                img.height,
                                dark_backdrop=dark_bg,
                            )
                        if preset != "c" and getattr(vp_p, "colormap_info", None) is not None:
                            cm_i = vp_p.colormap_info
                            cm_title = str(cm_i[3]) if len(cm_i) >= 4 and cm_i[3] else "Z (Å)"
                            render_colorbar_overlay(
                                img,
                                str(cm_i[0]),
                                float(cm_i[1]),
                                float(cm_i[2]),
                                title=cm_title,
                                dark_backdrop=dark_bg,
                                colorbar_pos=panel_colorbar_pos,
                            )
                        if preset == "c":
                            top_img = img
                        else:
                            side_img = img
                panel_img = compose_dual_view_panel(
                    top_img,
                    side_img,
                    dark_backdrop=dark_bg,
                    transparent_bg=transparent_panel,
                )
                _win_attr("composite_export_background", composite_export_background)(panel_img, save_bg, custom_bg_image=panel_custom_bg).save(
                    panel_png,
                    format="PNG",
                    dpi=(panel_dpi, panel_dpi),
                )
                self._bridge.panel_done.emit(0, str(panel_png), "")

        threading.Thread(target=worker, daemon=True).start()

    def _on_panel_done(self, rc: int, panel_str: str, err: str) -> None:
        elapsed = time.monotonic() - self._task_start
        p = Path(panel_str)
        if rc != 0:
            self._pending_compose_notify_chat = False
            self._set_busy(False, f"Panel failed after {elapsed:.1f}s")
            _win_attr("QMessageBox", QMessageBox).critical(self, "Panel Render Failed", err)
            return
        self._set_busy(False, f"Saved panel {p.name} in {elapsed:.1f}s")
        if getattr(self, "_pending_compose_notify_chat", False):
            self._pending_compose_notify_chat = False
            if hasattr(self, "_log_agent_event"):
                self._log_agent_event("compose_panels", {"out_path": str(p), "elapsed_ms": int(elapsed * 1000)})
            if hasattr(self, "ai_chat_box"):
                self.ai_chat_box.appendPlainText(f"[Compose] Saved panel figure -> {p}")
        self._last_highres_render = None
        panel_loaded = False
        try:
            from PIL import Image

            panel_pil = Image.open(p).convert("RGBA")
            self.viewport.set_blender_preview(panel_pil, baked_overlays=True)
            self._last_highres_render = {"final_img": panel_pil, "target_path": p}
            panel_loaded = True
        except Exception as exc:
            self._append_log(f"Panel preview warning: {exc}")
        if panel_loaded and hasattr(self, "review_strip") and p.is_file():
            self.lbl_review_info.setText(
                f'<span style="color:#8B98A5;">Saved </span>'
                f'<span style="color:#EEF3F7; font-weight:600;">{html.escape(p.name)}</span>'
                f'<span style="color:#8B98A5;"> &nbsp;·&nbsp; Top+Side &nbsp;·&nbsp; {self._target_dpi} DPI</span>'
            )
            self._review_active = True
            self._sync_bottom_pills()

    def _on_batch_render(self) -> None:
        if self._busy or self._ensure_blender_ready() is None:
            return
        files, _ = _win_attr("QFileDialog", QFileDialog).getOpenFileNames(
            self,
            "Select Structure Files for Batch Render",
            "",
            "Structure files (*.cif *.vasp *.xyz *.extxyz *.data *.lmp *.json);;All files (*.*)",
        )
        if not files:
            return
        out_dir = _win_attr("QFileDialog", QFileDialog).getExistingDirectory(self, "Select Batch Output Folder")
        if not out_dir:
            return
        cfg = self._collect_config()
        in_paths = [Path(f) for f in files]
        out_paths = _win_attr("resolve_batch_output_paths", resolve_batch_output_paths)(in_paths, Path(out_dir))
        self._task_start = time.monotonic()
        self._render_cancelled = False
        self._set_busy(True, f"Batch rendering 0/{len(in_paths)}...")

        save_bg = self.save_bg_mode
        batch_custom_bg = self._custom_save_bg_pil if self._custom_save_bg_pil is not None else self._custom_bg_pil
        eff_style = cfg.style
        fin_key = self._current_finish_key()
        save_dark_cell = save_bg == "dark" or (save_bg == "image" and self._is_dark_backdrop())
        pal_val = self.combo_palette.currentText().strip().lower() if hasattr(self, "combo_palette") else "jmol"
        poly_a_mod = hasattr(self, "slider_poly_alpha") and (self.slider_poly_alpha.value() != 36 or self.chk_polyhedra.isChecked())
        dimer_mod = hasattr(self, "chk_dimers") and (
            bool(self.chk_dimers.isChecked()) or bool(getattr(self, "_loaded_style_had_dimers", False))
        )
        vec_mod = (
            (self._has_nondefault_vectors_ui() or bool(getattr(self, "_loaded_style_had_vectors", False)))
            if hasattr(self, "_has_nondefault_vectors_ui")
            else False
        )
        iso_mod = (
            (self._has_nondefault_isosurfaces_ui() or bool(getattr(self, "_loaded_style_had_isosurfaces", False)))
            if hasattr(self, "_has_nondefault_isosurfaces_ui")
            else False
        )
        cell_override = bool(self._explicit_style_active and self.chk_show_cell.isChecked())
        key_light_mod = self._key_light_azimuth is not None and self._key_light_elevation is not None
        raw_st = self._resolve_raw_style_dict()
        fin_mod = fin_key != "studio" or (
            identify_finish_from_material(raw_st.get("material")) not in (None, "studio")
        )
        planes_mod = bool(getattr(self, "_lattice_planes", None)) or bool(raw_st.get("lattice_planes"))
        if self._custom_element_colors or self._ai_style_overrides or self._annotations or fin_mod or save_dark_cell or self._is_vdw_atom_style() or pal_val != "jmol" or poly_a_mod or dimer_mod or vec_mod or iso_mod or cell_override or key_light_mod or planes_mod:
            st_p = Path(self._preview_tmp_dir.name) / "batch_style.json"
            st_p.write_text(json.dumps(self._resolve_style_dict(for_dark_bg=save_dark_cell), indent=2), encoding="utf-8")
            eff_style = str(st_p)

        use_warm_batch = (
            isinstance(self._preview_worker, _win_attr("BlenderPreviewWorker", BlenderPreviewWorker))
            and hasattr(self._preview_worker, "render_final")
            and bool(cfg.blender_exe)
        )
        batch_style_resolved = str(_win_attr("resolve_style_path", resolve_style_path)(eff_style)) if use_warm_batch else eff_style
        batch_view_arg: str | dict[str, Any] = cfg.view_file if cfg.view_mode == "file" else cfg.view_preset
        batch_crop_z = (
            "auto"
            if cfg.crop_z_mode == "auto"
            else (cfg.crop_z_custom if cfg.crop_z_mode == "custom" else None)
        )

        if use_warm_batch:
            self._written_struct_version = -1
            self._queued_struct_token = None

        batch_tmp_dir = Path(self._preview_tmp_dir.name)
        batch_target_dpi = int(self._target_dpi)

        def worker() -> None:
            from PIL import Image

            done_cnt = 0
            last_png = ""
            for b_idx, (inp, outp) in enumerate(zip(in_paths, out_paths)):
                if self._render_cancelled:
                    self._bridge.batch_done.emit(1, done_cnt, len(in_paths), last_png)
                    return
                rc = 1
                if use_warm_batch:
                    try:
                        from atmos_studio.convert import convert_file

                        b_json = batch_tmp_dir / f"batch_item_{b_idx}.json"
                        convert_file(
                            inp,
                            b_json,
                            type_map=cfg.type_map or None,
                            replicate=cfg.replicate,
                            wrap=cfg.wrap,
                            boundary=cfg.boundary,
                            unwrap=cfg.unwrap,
                        )
                        b_geom_key = f"batch:{inp.resolve()}:{b_idx}:{cfg.replicate}:{cfg.boundary}:{cfg.wrap}:{cfg.unwrap}:{eff_style}"
                        batch_seq = self._bump_preview_seq()
                        rc = self._preview_worker.render_final(
                            {
                                "action": "render",
                                "mode": "final",
                                "seq": batch_seq,
                                "blender_exe": cfg.blender_exe,
                                "geom_key": b_geom_key,
                                "scene_key": b_geom_key,
                                "structure": str(b_json),
                                "style": batch_style_resolved,
                                "crop_z": batch_crop_z,
                                "resolution": [int(cfg.resolution[0]), int(cfg.resolution[1])],
                                "samples": int(cfg.samples),
                                "bonds": None if cfg.bonds == "style" else cfg.bonds,
                                "bond_color": None if cfg.bond_color == "style" else cfg.bond_color,
                                "radius_scale": float(cfg.radius_scale),
                                "no_cell": not bool(cfg.show_cell),
                                "fit_view": False,
                                "view": batch_view_arg,
                                "out": str(outp.resolve()),
                            },
                            on_log=lambda line: self._bridge.render_log.emit(line),
                        )
                    except Exception:
                        rc = 1
                if rc != 0 and not self._render_cancelled:
                    c = GuiRenderConfig(
                        input_path=str(inp),
                        output_path=str(outp),
                        style=eff_style,
                        view_mode=cfg.view_mode,
                        view_preset=cfg.view_preset,
                        view_file=cfg.view_file,
                        type_map=cfg.type_map,
                        replicate=cfg.replicate,
                        boundary=cfg.boundary,
                        wrap=cfg.wrap,
                        unwrap=cfg.unwrap,
                        crop_z_mode=cfg.crop_z_mode,
                        crop_z_custom=cfg.crop_z_custom,
                        bonds=cfg.bonds,
                        bond_color=cfg.bond_color,
                        radius_scale=cfg.radius_scale,
                        show_cell=cfg.show_cell,
                        resolution=cfg.resolution,
                        samples=cfg.samples,
                        blender_exe=cfg.blender_exe,
                    )
                    batch_args = _win_attr("build_render_cli_args", build_render_cli_args)(c, out_png=outp)
                    if "--raw-rgba" not in batch_args:
                        batch_args.append("--raw-rgba")
                    proc = self._popen_cli(batch_args)
                    self._active_render_proc = proc
                    try:
                        assert proc.stdout is not None
                        for line in proc.stdout:
                            self._bridge.render_log.emit(line.rstrip())
                        rc = proc.wait()
                    finally:
                        if proc.stdout is not None:
                            try:
                                proc.stdout.close()
                            except Exception:
                                pass
                        if self._active_render_proc is proc:
                            self._active_render_proc = None
                if rc != 0 or self._render_cancelled:
                    self._bridge.batch_done.emit(int(rc if rc != 0 else 1), done_cnt, len(in_paths), last_png)
                    return
                if outp.is_file():
                    if save_bg != "transparent":
                        _win_attr("composite_export_background", composite_export_background)(Image.open(outp), save_bg, custom_bg_image=batch_custom_bg).save(
                            outp,
                            format="PNG",
                            dpi=(batch_target_dpi, batch_target_dpi),
                        )
                    else:
                        _win_attr("embed_png_dpi", embed_png_dpi)(outp, batch_target_dpi)
                done_cnt += 1
                last_png = str(outp)
            self._bridge.batch_done.emit(0, done_cnt, len(in_paths), last_png)

        threading.Thread(target=worker, daemon=True).start()

    def _on_batch_done(self, rc: int, done_cnt: int, total_cnt: int, last_png: str) -> None:
        elapsed = time.monotonic() - self._task_start
        if rc != 0:
            self._set_busy(False, f"Batch failed at {done_cnt + 1}/{total_cnt} after {elapsed:.1f}s")
            _win_attr("QMessageBox", QMessageBox).critical(self, "Batch Render Failed", f"Stopped after {done_cnt}/{total_cnt} files.")
            return
        self._set_busy(False, f"Batch rendered {done_cnt}/{total_cnt} PNGs in {elapsed:.1f}s")
        if last_png and Path(last_png).is_file():
            try:
                from PIL import Image

                self.viewport.set_blender_preview(Image.open(last_png).convert("RGBA"))
            except Exception:
                pass

    def _on_open_in_blender(self) -> None:
        if self._busy:
            return
        exe = self._ensure_blender_ready()
        if exe is None:
            return
        try:
            cfg = self._collect_config()
            in_path = _win_attr("validate_gui_config", validate_gui_config)(cfg)
            cli_cfg = self._effective_cfg_for_cli(cfg)
        except Exception as exc:
            _win_attr("QMessageBox", QMessageBox).critical(self, "Cannot Open in Blender", str(exc))
            return

        base = Path(cfg.output_path).expanduser() if cfg.output_path.strip() else in_path
        blend_path = base.with_suffix(".blend")
        args = _win_attr("build_render_cli_args", build_render_cli_args)(cli_cfg, out_png=None, save_blend=blend_path)
        self._pending_blender_exe = exe
        self._task_start = time.monotonic()
        self._render_cancelled = False
        self._set_busy(True, "Generating .blend scene...")

        def worker() -> None:
            proc = self._popen_cli(args)
            self._active_render_proc = proc
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    self._bridge.render_log.emit(line.rstrip())
                rc = proc.wait()
            finally:
                if self._active_render_proc is proc:
                    self._active_render_proc = None
            self._bridge.render_done.emit("open_blender", int(rc), str(blend_path))

        threading.Thread(target=worker, daemon=True).start()

    def _on_open_folder(self) -> None:
        target = self.entry_output.text().strip() or extract_input_path(self.entry_input.text())
        if not target:
            _win_attr("QMessageBox", QMessageBox).information(self, "Open Folder", "No input or output path selected yet.")
            return
        folder = Path(target).expanduser().resolve().parent
        if folder.is_dir():
            _win_attr("_open_folder", _open_folder)(folder)

    # -- A2: Streaming Trajectory & 360° Turntable Exporter --

    def export_animation(
        self,
        out_path: str | Path,
        *,
        mode: str = "trajectory",
        n_frames: int | None = None,
        fps: int = 24,
        crf: int = 18,
        backend: str = "gl",
        resolution: tuple[int, int] | None = None,
        samples: int | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> bool:
        """Stream trajectory or 360-degree turntable frames directly to MP4 (ffmpeg) or Pillow GIF/APNG."""
        from PIL import Image

        if self._structure_cache is None or self._vp_scene is None:
            self._flash_status("Load a structure first to export an animation", 3000)
            return False
        if getattr(self, "_exporting_animation", False):
            return False

        mode_key = str(mode or "trajectory").strip().lower()
        if mode_key not in ("trajectory", "turntable"):
            raise ValueError(f"Unsupported animation mode {mode!r}; expected 'trajectory' or 'turntable'")
        backend_key = str(backend or "gl").strip().lower()
        if backend_key not in ("gl", "cycles"):
            backend_key = "gl"

        self._render_cancelled = False
        orig_frame_idx = int(getattr(self, "_trajectory_index", 0))
        frames = getattr(self, "_trajectory_frames", None) or []
        if mode_key == "trajectory":
            if len(frames) > 1:
                total_frames = len(frames) if n_frames is None else max(1, min(len(frames), int(n_frames)))
                if total_frames == len(frames):
                    frame_indices = list(range(len(frames)))
                elif total_frames == 1:
                    frame_indices = [max(0, min(len(frames) - 1, orig_frame_idx))]
                else:
                    frame_indices = [int(round(v)) for v in np.linspace(0, len(frames) - 1, total_frames)]
            else:
                total_frames = 1
                frame_indices = [0]
        else:
            total_frames = max(1, int(n_frames if n_frames is not None else (len(frames) if len(frames) > 1 else 72)))
            frame_indices = [orig_frame_idx] * total_frames

        fps_i = max(1, int(fps))
        crf_i = max(0, min(51, int(crf)))
        out_p = Path(out_path).expanduser()
        ext = out_p.suffix.lower()
        is_video = ext in (".mp4", ".mov", ".mkv", ".webm")
        ffmpeg_exe = shutil.which("ffmpeg") if is_video else None
        if is_video and not ffmpeg_exe:
            actual_out = out_p.with_suffix(".gif")
            is_video = False
            ext = ".gif"
            if hasattr(self, "_flash_status"):
                self._flash_status("ffmpeg not found on PATH — falling back to animated GIF", 3600)
        else:
            actual_out = out_p
        actual_out.parent.mkdir(parents=True, exist_ok=True)
        out_tmp = actual_out.with_name(f".{actual_out.stem}.{uuid.uuid4().hex[:8]}.tmp{actual_out.suffix}")

        target_scene = self._vp_scene
        target_doc = getattr(self, "doc", None)
        orig_quat = tuple(float(v) for v in target_scene.quat)
        orig_target = target_scene.target.copy()
        orig_cam_loc = target_scene.camera_location.copy() if target_scene.camera_location is not None else None
        orig_cam_type = str(target_scene.camera_type)
        has_global_chk = hasattr(self, "chk_color_by_global")
        orig_global_checked = bool(self.chk_color_by_global.isChecked()) if has_global_chk else False
        has_auto_prev = hasattr(self, "chk_auto_preview")
        orig_auto_prev = bool(self.chk_auto_preview.isChecked()) if has_auto_prev else False

        def _is_cancelled() -> bool:
            return bool(
                getattr(self, "_render_cancelled", False)
                or (cancel_event is not None and cancel_event.is_set())
            )

        def _cleanup_partial() -> None:
            try:
                out_tmp.unlink(missing_ok=True)
            except OSError:
                pass

        cycles_worker: Any = None
        blender_exe_c = ""
        if backend_key == "cycles":
            cycles_worker = getattr(self, "_preview_worker", None)
            if cycles_worker is None or not hasattr(cycles_worker, "render_final"):
                raise RuntimeError("Cycles preview worker is unavailable for animation export")
            blender_raw = self.entry_blender.text().strip() if hasattr(self, "entry_blender") else ""
            if not blender_raw or not Path(blender_raw).expanduser().is_file():
                from atmos_studio import cli as _atmos_cli

                try:
                    blender_raw = str(_atmos_cli.find_blender_executable())
                except FileNotFoundError as exc:
                    raise RuntimeError("Blender executable not found for Cycles animation export") from exc
            blender_exe_c = str(Path(blender_raw).expanduser())

        self._exporting_animation = True
        has_tab_strip = hasattr(self, "doc_tab_strip")
        prev_tab_strip_enabled = bool(self.doc_tab_strip.isEnabled()) if has_tab_strip else True
        if has_tab_strip:
            self.doc_tab_strip.setEnabled(False)
        if hasattr(self, "_set_busy"):
            self._set_busy(True, f"Exporting {actual_out.name} (0/{total_frames})...")
        if hasattr(self, "render_progress"):
            self.render_progress.setRange(0, total_frames)
            self.render_progress.setValue(0)

        had_preview = bool(self.viewport.has_blender_preview()) if hasattr(self.viewport, "has_blender_preview") else False
        if mode_key == "turntable" and backend_key == "gl" and had_preview:
            self.viewport.clear_blender_preview()

        if has_auto_prev:
            self.chk_auto_preview.blockSignals(True)
            self.chk_auto_preview.setChecked(False)
            self.chk_auto_preview.blockSignals(False)

        # Lock global color_by [min, max] across [0..T-1] before frame 0 so colorbar never drifts
        cb_col = self._color_by_column() if hasattr(self, "_color_by_column") else "none"
        if cb_col != "none" and len(frames) > 1 and has_global_chk:
            self.chk_color_by_global.blockSignals(True)
            self.chk_color_by_global.setChecked(True)
            self.chk_color_by_global.blockSignals(False)
            if hasattr(self, "_color_by_global_range"):
                self._color_by_global_range(cb_col)
            if mode_key == "turntable":
                self._on_frame_slider_changed(orig_frame_idx)
                if getattr(self, "doc", None) is target_doc and self._vp_scene is not None:
                    target_scene = self._vp_scene

        cycles_ctx: dict[str, Any] | None = None
        cycles_tmp_obj: tempfile.TemporaryDirectory[str] | None = None
        proc: subprocess.Popen[bytes] | None = None
        stderr_thread: threading.Thread | None = None
        stderr_tail: deque[str] = deque(maxlen=32)
        pil_frames: list[Any] = []
        final_status = ""
        raise_exc: BaseException | None = None
        try:
            if backend_key == "cycles":
                cycles_tmp_obj = tempfile.TemporaryDirectory(prefix="atmos_anim_cycles_")
                ctmp = Path(cycles_tmp_obj.name)
                r_scale_c, b_mode_c, b_col_c = self._effective_bonds_and_scale()
                c_w, c_h = (int(resolution[0]), int(resolution[1])) if resolution is not None else (int(self._res_w), int(self._res_h))
                c_spp = max(1, int(samples if samples is not None else (self.spin_samples.value() if hasattr(self, "spin_samples") else 16)))
                c_style_path = ctmp / "anim_style.json"
                dark_save = self.save_bg_mode == "dark" or (self.save_bg_mode == "image" and self._is_dark_backdrop())
                c_style_path.write_text(json.dumps(self._resolve_style_dict(for_dark_bg=dark_save), separators=(",", ":")), encoding="utf-8")
                base_st = _win_attr("resolve_style_path", resolve_style_path)(
                    self.combo_style.currentText().strip() or "default"
                )
                base_st_mtime = base_st.stat().st_mtime if base_st.is_file() else 0.0
                crop_z_c = "auto" if self._crop_z_mode == "auto" else (self._crop_z_custom if self._crop_z_mode == "custom" else None)
                cycles_ctx = {
                    "worker": cycles_worker,
                    "blender_exe": blender_exe_c,
                    "tmp": ctmp,
                    "style_path": c_style_path,
                    "base_style_path": base_st,
                    "base_style_mtime": base_st_mtime,
                    "r_scale": float(r_scale_c),
                    "b_mode": b_mode_c,
                    "b_col": b_col_c,
                    "crop_z": crop_z_c,
                    "res": (max(16, c_w), max(16, c_h)),
                    "samples": c_spp,
                    "dark_cell": dark_save,
                    "fin_key": self._current_finish_key(),
                }
            if _is_cancelled():
                _cleanup_partial()
                final_status = "Animation export cancelled"
                return False

            def _report_progress(done_k: int) -> None:
                if hasattr(self, "render_progress"):
                    self.render_progress.setValue(done_k)
                if hasattr(self, "lbl_status"):
                    self.lbl_status.setText(f"Exporting {actual_out.name} ({done_k}/{total_frames})...")
                if progress_cb is not None:
                    progress_cb(done_k, total_frames)

            def _capture_rgba(step_idx: int) -> Any:
                nonlocal target_scene
                if self._vp_scene is not target_scene or getattr(self, "doc", None) is not target_doc:
                    raise RuntimeError("Active document changed during animation export")
                if mode_key == "trajectory" and len(frames) > 1:
                    f_idx = frame_indices[min(len(frame_indices) - 1, step_idx)]
                    if hasattr(self, "slider_frame"):
                        self.slider_frame.blockSignals(True)
                        self.slider_frame.setValue(f_idx)
                        self.slider_frame.blockSignals(False)
                    self._on_frame_slider_changed(f_idx)
                    if getattr(self, "doc", None) is target_doc and self._vp_scene is not None:
                        target_scene = self._vp_scene
                elif mode_key == "turntable":
                    angle_rad = (2.0 * math.pi * step_idx) / max(1, total_frames)
                    q_rot = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), angle_rad)
                    target_scene.quat = quat_mul(q_rot, orig_quat)
                    if orig_cam_loc is not None:
                        _, _, old_back = quat_to_axes(orig_quat)
                        dist = max(0.5, float(np.dot(orig_cam_loc - orig_target, old_back)))
                        target_scene._sync_camera_location_after_view_change(dist)
                    self.viewport.update()
                QApplication.processEvents()
                if self._vp_scene is not target_scene or getattr(self, "doc", None) is not target_doc:
                    raise RuntimeError("Active document changed during animation export")
                if cycles_ctx is not None:
                    ctmp_p: Path = cycles_ctx["tmp"]
                    c_struct_p = ctmp_p / "anim_struct.json"
                    if step_idx == 0 or mode_key == "trajectory":
                        snap_c = self._snapshot_structure_cache() or dict(self._structure_cache)
                        c_struct_p.write_text(json.dumps(snap_c, separators=(",", ":")), encoding="utf-8")
                    geom_k, scene_k = self._build_preview_cache_keys(
                        base_style_path=cycles_ctx["base_style_path"],
                        style_mtime=cycles_ctx["base_style_mtime"],
                        r_scale=cycles_ctx["r_scale"],
                        b_mode=cycles_ctx["b_mode"],
                        b_col=cycles_ctx["b_col"],
                        show_cell=bool(self.chk_show_cell.isChecked()),
                        dark_cell=cycles_ctx["dark_cell"],
                        crop_z=cycles_ctx["crop_z"],
                        fin_key=cycles_ctx["fin_key"],
                    )
                    cw_c, ch_c = cycles_ctx["res"]
                    c_out_p = ctmp_p / "cycles_frame.png"
                    c_seq = self._bump_preview_seq()
                    rc_c = cycles_ctx["worker"].render_final(
                        {
                            "action": "render",
                            "mode": "final",
                            "seq": c_seq,
                            "blender_exe": cycles_ctx["blender_exe"],
                            "geom_key": geom_k,
                            "scene_key": scene_k,
                            "structure": str(c_struct_p),
                            "style": str(cycles_ctx["style_path"]),
                            "crop_z": cycles_ctx["crop_z"],
                            "resolution": [cw_c, ch_c],
                            "samples": cycles_ctx["samples"],
                            "bonds": None if cycles_ctx["b_mode"] == "style" else cycles_ctx["b_mode"],
                            "bond_color": None if cycles_ctx["b_col"] == "style" else cycles_ctx["b_col"],
                            "radius_scale": cycles_ctx["r_scale"],
                            "no_cell": not bool(self.chk_show_cell.isChecked()),
                            "fit_view": False,
                            "view": target_scene.to_view_dict(cw_c, ch_c),
                            "out": str(c_out_p),
                        }
                    )
                    if rc_c != 0 or not c_out_p.is_file():
                        raise RuntimeError(f"Cycles render failed at frame {step_idx} (exit {rc_c})")
                    with Image.open(c_out_p) as cim:
                        raw_rgba = cim.convert("RGBA")
                    try:
                        c_out_p.unlink(missing_ok=True)
                    except OSError:
                        pass
                    return _win_attr("composite_export_background", composite_export_background)(
                        raw_rgba, self.save_bg_mode
                    )
                img = self.viewport.render_gl_frame_pil(size=resolution, include_overlays=True)
                if img is None:
                    raise RuntimeError("Failed to capture viewport frame for animation")
                return img.convert("RGBA")

            def _stream_ffmpeg(cmd: list[str], first_img: Any, *, even_size: tuple[int, int] | None = None) -> bool:
                nonlocal proc, stderr_thread
                popen_kw: dict[str, Any] = {
                    "stdin": subprocess.PIPE,
                    "stdout": subprocess.DEVNULL,
                    "stderr": subprocess.PIPE,
                }
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                if flags:
                    popen_kw["creationflags"] = flags
                proc = subprocess.Popen(cmd, **popen_kw)
                err_pipe = getattr(proc, "stderr", None)
                if err_pipe is not None:
                    def _drain_stderr(pipe=err_pipe, buf=stderr_tail) -> None:
                        try:
                            for raw_line in iter(pipe.readline, b""):
                                txt = raw_line.decode("utf-8", errors="replace").rstrip()
                                if txt:
                                    buf.append(txt)
                        except Exception:
                            pass
                        finally:
                            try:
                                pipe.close()
                            except Exception:
                                pass

                    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
                    stderr_thread.start()
                assert proc.stdin is not None
                proc.stdin.write(first_img.tobytes("raw", "RGBA"))
                _report_progress(1)
                for k in range(1, total_frames):
                    if _is_cancelled():
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
                        if stderr_thread is not None:
                            stderr_thread.join(timeout=1.5)
                        _cleanup_partial()
                        return False
                    img_k = _capture_rgba(k)
                    if even_size is not None and (img_k.width, img_k.height) != even_size:
                        img_k = img_k.resize(even_size, Image.Resampling.LANCZOS)
                    elif even_size is None and (img_k.width, img_k.height) != (first_img.width, first_img.height):
                        img_k = img_k.resize((first_img.width, first_img.height), Image.Resampling.LANCZOS)
                    proc.stdin.write(img_k.tobytes("raw", "RGBA"))
                    _report_progress(k + 1)
                proc.stdin.close()
                rc = proc.wait()
                if stderr_thread is not None:
                    stderr_thread.join(timeout=2.0)
                if rc != 0 or _is_cancelled():
                    if stderr_tail and hasattr(self, "_append_log"):
                        self._append_log("ffmpeg error: " + "\n".join(stderr_tail))
                    _cleanup_partial()
                    return False
                os.replace(out_tmp, actual_out)
                return True

            if is_video:
                img0 = _capture_rgba(0)
                if _is_cancelled():
                    _cleanup_partial()
                    final_status = "Animation export cancelled"
                    return False
                even_w = max(2, img0.width - (img0.width % 2))
                even_h = max(2, img0.height - (img0.height % 2))
                if (img0.width, img0.height) != (even_w, even_h):
                    img0 = img0.crop((0, 0, even_w, even_h))
                cmd = [
                    str(ffmpeg_exe),
                    "-nostats",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-vcodec",
                    "rawvideo",
                    "-pix_fmt",
                    "rgba",
                    "-s",
                    f"{even_w}x{even_h}",
                    "-r",
                    str(fps_i),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    str(crf_i),
                    "-pix_fmt",
                    "yuv420p",
                    str(out_tmp),
                ]
                ok_vid = _stream_ffmpeg(cmd, img0, even_size=(even_w, even_h))
                if not ok_vid:
                    final_status = "Animation export cancelled" if _is_cancelled() else f"Animation export failed ({actual_out.name})"
                    return False
                final_status = f"Exported {actual_out.name} ({total_frames} frames @ {fps_i} fps)"
                return True

            is_apng = ext in (".apng", ".png")
            img0 = _capture_rgba(0)
            if _is_cancelled():
                _cleanup_partial()
                final_status = "Animation export cancelled"
                return False
            est_bytes = int(img0.width) * int(img0.height) * 4 * int(total_frames)
            max_mem_bytes = int(1.5 * 1024 * 1024 * 1024)
            if est_bytes > max_mem_bytes:
                ffmpeg_gif_exe = None if is_apng else shutil.which("ffmpeg")
                if ffmpeg_gif_exe:
                    gif_cmd = [
                        str(ffmpeg_gif_exe),
                        "-nostats",
                        "-loglevel",
                        "error",
                        "-y",
                        "-f",
                        "rawvideo",
                        "-vcodec",
                        "rawvideo",
                        "-pix_fmt",
                        "rgba",
                        "-s",
                        f"{img0.width}x{img0.height}",
                        "-r",
                        str(fps_i),
                        "-i",
                        "-",
                        "-filter_complex",
                        "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
                        str(out_tmp),
                    ]
                    ok_gif = _stream_ffmpeg(gif_cmd, img0, even_size=None)
                    if not ok_gif:
                        final_status = "Animation export cancelled" if _is_cancelled() else f"Animation export failed ({actual_out.name})"
                        return False
                    final_status = f"Exported {actual_out.name} ({total_frames} frames @ {fps_i} fps)"
                    return True
                raise MemoryError(
                    f"Animation export requires ~{est_bytes / (1024**3):.2f} GiB in memory for {total_frames} frames "
                    f"at {img0.width}x{img0.height}; export MP4, reduce frames/resolution, or install ffmpeg."
                )

            pil_frames.append(img0 if is_apng else img0.convert("RGB").quantize(colors=256))
            _report_progress(1)
            for k in range(1, total_frames):
                if _is_cancelled():
                    _cleanup_partial()
                    final_status = "Animation export cancelled"
                    return False
                img_k = _capture_rgba(k)
                if is_apng:
                    pil_frames.append(img_k)
                else:
                    pil_frames.append(img_k.convert("RGB").quantize(colors=256))
                _report_progress(k + 1)
            if _is_cancelled() or not pil_frames:
                _cleanup_partial()
                final_status = "Animation export cancelled"
                return False
            dur_ms = max(10, int(round(1000.0 / fps_i)))
            save_kw: dict[str, Any] = {
                "save_all": True,
                "append_images": pil_frames[1:],
                "duration": dur_ms,
                "loop": 0,
            }
            if is_apng:
                save_kw["format"] = "PNG"
            else:
                save_kw["format"] = "GIF"
                save_kw["disposal"] = 2
            pil_frames[0].save(out_tmp, **save_kw)
            if _is_cancelled():
                _cleanup_partial()
                final_status = "Animation export cancelled"
                return False
            os.replace(out_tmp, actual_out)
            final_status = f"Exported {actual_out.name} ({total_frames} frames @ {fps_i} fps)"
            return True
        except MemoryError as exc:
            _cleanup_partial()
            raise_exc = RuntimeError(str(exc))
            final_status = f"Animation export failed: {exc}"
            if hasattr(self, "_append_log"):
                self._append_log(final_status)
            return False
        except Exception as exc:
            if proc is not None:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
                if stderr_thread is not None:
                    stderr_thread.join(timeout=1.5)
            _cleanup_partial()
            err_detail = str(exc)
            if stderr_tail:
                tail_txt = "\n".join(stderr_tail)
                if hasattr(self, "_append_log"):
                    self._append_log(f"ffmpeg error: {tail_txt}")
                err_detail = f"{err_detail} ({stderr_tail[-1]})"
            final_status = f"Animation export failed: {err_detail}"
            if hasattr(self, "_append_log"):
                self._append_log(final_status)
            return False
        finally:
            pil_frames.clear()
            _cleanup_partial()
            if cycles_tmp_obj is not None:
                try:
                    cycles_tmp_obj.cleanup()
                except OSError:
                    pass
            target_scene.quat = orig_quat
            target_scene.target = orig_target
            target_scene.camera_location = orig_cam_loc
            target_scene.camera_type = orig_cam_type
            if has_global_chk:
                self.chk_color_by_global.blockSignals(True)
                self.chk_color_by_global.setChecked(orig_global_checked)
                self.chk_color_by_global.blockSignals(False)
            if has_auto_prev:
                self.chk_auto_preview.blockSignals(True)
                self.chk_auto_preview.setChecked(orig_auto_prev)
                self.chk_auto_preview.blockSignals(False)
            self._exporting_animation = False
            if has_tab_strip:
                self.doc_tab_strip.setEnabled(prev_tab_strip_enabled)
            if hasattr(self, "_set_busy"):
                self._set_busy(False, final_status)
            elif final_status and hasattr(self, "_flash_status"):
                self._flash_status(final_status, 3400)
            need_frame_refresh = (
                self._vp_scene is target_scene
                and getattr(self, "doc", None) is target_doc
                and len(frames) > 1
                and (
                    int(getattr(self, "_trajectory_index", 0)) != orig_frame_idx
                    or (not orig_global_checked and cb_col != "none")
                )
            )
            if need_frame_refresh:
                if hasattr(self, "slider_frame"):
                    self.slider_frame.blockSignals(True)
                    self.slider_frame.setValue(orig_frame_idx)
                    self.slider_frame.blockSignals(False)
                self._on_frame_slider_changed(orig_frame_idx)
            if (
                had_preview
                and orig_auto_prev
                and self._vp_scene is target_scene
                and getattr(self, "doc", None) is target_doc
                and hasattr(self, "_request_blender_preview")
            ):
                self._request_blender_preview()
            self.viewport.update()
            self.viewport._overlay.update()
            if raise_exc is not None:
                raise raise_exc

    export_streaming_animation = export_animation

    def _on_export_animation(self) -> None:
        if self._busy or getattr(self, "_exporting_animation", False) or self._structure_cache is None or self._vp_scene is None:
            self._flash_status("Load a structure first to export an animation", 2600)
            return
        frames = getattr(self, "_trajectory_frames", None) or []
        has_traj = len(frames) > 1
        dlg = QDialog(self)
        dlg.setWindowTitle("Export Animation")
        form = QFormLayout(dlg)
        combo_mode = QComboBox(dlg)
        if has_traj:
            combo_mode.addItem("Trajectory Playback", "trajectory")
        combo_mode.addItem("360° Turntable", "turntable")
        spin_frames = QSpinBox(dlg)
        spin_frames.setRange(4, max(1200, len(frames) if has_traj else 1200))
        spin_frames.setValue(len(frames) if has_traj else 72)
        spin_fps = QSpinBox(dlg)
        spin_fps.setRange(1, 60)
        spin_fps.setValue(24)
        form.addRow("Mode", combo_mode)
        form.addRow("Frames", spin_frames)
        form.addRow("FPS", spin_fps)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, parent=dlg)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        mode = str(combo_mode.currentData() or "turntable")
        n_frames = int(spin_frames.value())
        fps = int(spin_fps.value())
        default_name = "trajectory.mp4" if mode == "trajectory" else "turntable.mp4"
        out_file, _ = _win_attr("QFileDialog", QFileDialog).getSaveFileName(
            self,
            "Export Animation",
            default_name,
            "MP4 Video (*.mp4);;Animated GIF (*.gif);;Animated PNG (*.apng)",
        )
        if not out_file:
            return
        out_p = Path(out_file).expanduser()
        if out_p.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm") and not shutil.which("ffmpeg"):
            fallback_gif = out_p.with_suffix(".gif")
            if fallback_gif.exists():
                ans = _win_attr("QMessageBox", QMessageBox).question(
                    self,
                    "Overwrite GIF?",
                    f"ffmpeg is not available on PATH; export will fall back to GIF.\n\nOverwrite existing {fallback_gif.name}?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if ans != QMessageBox.StandardButton.Yes:
                    return
        try:
            self.export_animation(
                out_file,
                mode=mode,
                n_frames=n_frames,
                fps=fps,
                backend="gl",
                progress_cb=lambda _done, _tot: QApplication.processEvents(),
            )
        except Exception as exc:
            _win_attr("QMessageBox", QMessageBox).critical(self, "Animation Export Failed", str(exc))
