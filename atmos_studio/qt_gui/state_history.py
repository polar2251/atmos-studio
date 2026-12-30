"""State persistence, session/settings serialization, and undo/redo history mixin."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from atmos_studio.core import (
    extract_input_path,
    JOURNAL_PRESETS,
    load_gui_session,
    save_gui_session,
    upgrade_legacy_dict,
    validate_style_dict,
    validate_view_dict,
)
from atmos_studio.core.document import probes_to_dicts
from atmos_studio.core.edit_journal import edit_ops_to_dicts
from atmos_studio.core.pipeline import pipeline_to_dicts
from atmos_studio.core.topology import BondRules
from atmos_studio.qt_gui.gl_viewport import is_headless_qpa, normalize_viewport_quality
from atmos_studio.viewport3d import normalize_overlay_pos
from atmos_studio.qt_gui.theme import normalize_ui_scale
from atmos_studio.qt_gui.widgets import DEFAULT_KEY_LIGHT_AZIMUTH, DEFAULT_KEY_LIGHT_ELEVATION


def _studio_qsettings() -> QSettings:
    """Return QSettings honoring QSettings.defaultFormat() (for IniFormat test isolation)."""
    return QSettings(
        QSettings.defaultFormat(),
        QSettings.Scope.UserScope,
        "DILabPNU",
        "ATMOS",
    )


def _win_attr(name: str, default: Any) -> Any:
    """Resolve *name* from ``atmos_studio.qt_gui.window`` at call time for mock.patch compatibility."""
    win_mod = sys.modules.get("atmos_studio.qt_gui.window")
    if win_mod is not None and hasattr(win_mod, name):
        return getattr(win_mod, name)
    return default


# Retained for module export compatibility (Examples moved to DocumentPillButton & Welcome screen)
ENABLE_DEV_TAB: bool = False


FACTORY_DEFAULTS: dict[str, Any] = {
    "ui_scale": 1.0,
    "viewport_quality": "Medium",
    "show_fps_overlay": False,
    "backdrop": "Dark",
    "save_bg": "Transparent",
    "atom_style": "Van der Waals",
    "texture": "Studio",
    "palette": "jmol",
    "resolution_preset": "1400×1400",
    "samples": 64,
    "show_cell": True,
    "show_axes": True,
    "show_scale_bar": True,
    "show_legend": False,
    "auto_preview": False,
    "show_selection_outline": True,
    "adaptive_drag_lod": True,
    "traj_bond_mode": "Auto",
}

_BLENDER_DEVICES_CACHE: dict[tuple[str, int], tuple[str, ...]] = {}


def detect_blender_devices(blender_exe: str | Path | None = None) -> list[str]:
    """Return available Cycles compute backends (``['CPU']`` on CPU-only or headless hosts)."""
    if os.environ.get("ATMOS_FORCE_CPU", "").strip().lower() in ("1", "true", "yes") or is_headless_qpa():
        return ["CPU"]
    if not blender_exe:
        return ["CPU"]
    try:
        p = Path(str(blender_exe)).expanduser()
        if not p.is_file():
            return ["CPU"]
        st = p.stat()
        # Tiny placeholder scripts/files created by unit tests are CPU-only stubs.
        if st.st_size < 65536:
            return ["CPU"]
        cache_key = (str(p.resolve()), int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))))
    except OSError:
        return ["CPU"]
    cached = _BLENDER_DEVICES_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    devices: list[str] = ["CPU"]
    if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        devices = ["METAL", "CPU"]
    else:
        nvsmi = shutil.which("nvidia-smi")
        if nvsmi:
            try:
                kwargs: dict[str, Any] = {"capture_output": True, "text": True, "timeout": 1.5}
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                if flags:
                    kwargs["creationflags"] = flags
                res = subprocess.run([nvsmi, "-L"], **kwargs)
                if res.returncode == 0 and "GPU " in (res.stdout or ""):
                    devices = ["OPTIX", "CUDA", "CPU"]
            except Exception:
                pass
    _BLENDER_DEVICES_CACHE[cache_key] = tuple(devices)
    return list(devices)


def _deep_merge_dict(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``src`` overrides into ``dst`` in place."""
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge_dict(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)
    return dst


class StateHistoryMixin:
    """Session, settings, companion pack, and undo/redo history mixin."""

    def _on_save_view_json(self) -> None:
        if self._vp_scene is None:
            self._flash_status("Load or drop a structure first to save view.json")
            return
        path, _ = _win_attr("QFileDialog", QFileDialog).getSaveFileName(self, "Save view.json", "view.json", "JSON files (*.json)")
        if not path:
            return
        payload = self._vp_scene.to_view_dict(self._res_w, self._res_h)
        try:
            Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            self._flash_status(f"Failed to save view: {exc}", 3600)
            _win_attr("QMessageBox", QMessageBox).warning(self, "Save view.json", f"Could not write {path}:\n{exc}")
            return
        self._view_file_value = path
        self._flash_status(f"Saved view -> {Path(path).name}")

    def _on_save_companion_pack(self) -> None:
        if self._vp_scene is None or self._structure_cache is None:
            self._flash_status("Load a structure first before saving a companion pack")
            return
        try:
            self.save_companion_pack()
        except OSError as exc:
            self._flash_status(f"Failed to save companion pack: {exc}", 3600)
            _win_attr("QMessageBox", QMessageBox).warning(self, "Save Companion Pack", f"Could not write companion files:\n{exc}")

    def save_companion_pack(self, out_dir: Path | None = None) -> tuple[Path, Path, str]:
        """Export paired ``<stem>.style.json`` and ``<stem>.view.json`` and copy CLI command."""
        if self._vp_scene is None or self._structure_cache is None:
            raise RuntimeError("Load a structure before saving a companion pack.")
        raw_inp = extract_input_path(self.entry_input.text()).strip()
        in_path = Path(raw_inp).expanduser() if raw_inp else Path("structure.cif")
        target_dir = Path(out_dir) if out_dir is not None else in_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        stem = in_path.stem or "structure"
        style_path = target_dir / f"{stem}.style.json"
        view_path = target_dir / f"{stem}.view.json"
        style_dict = validate_style_dict(
            upgrade_legacy_dict(self._resolve_style_dict(for_dark_bg=(self.save_bg_mode == "dark")), kind="style")
        )
        view_dict = validate_view_dict(self._vp_scene.to_view_dict(self._res_w, self._res_h))
        style_path.write_text(json.dumps(style_dict, indent=2, ensure_ascii=False), encoding="utf-8")
        view_path.write_text(json.dumps(view_dict, indent=2, ensure_ascii=False), encoding="utf-8")

        r_scale, b_mode, b_col = self._effective_bonds_and_scale()
        cmd_parts = [
            "atmos",
            "render",
            f'"{in_path}"',
            "--style",
            f'"{style_path}"',
            "--view",
            f'"{view_path}"',
            "--resolution",
            f"{self._res_w}x{self._res_h}",
            "--dpi",
            str(self._target_dpi),
            "--samples",
            str(int(self.spin_samples.value())),
        ]
        if hasattr(self, "_current_boundary_and_replicate"):
            rep, bnd = self._current_boundary_and_replicate()
            fmt_b = lambda v: str(int(round(v))) if abs(v - round(v)) <= 1e-6 else f"{v:g}"
            if bnd is not None:
                cmd_parts.extend(["--boundary", *(fmt_b(x) for x in bnd)])
            elif any(abs(v - 1.0) > 1e-6 for v in rep):
                cmd_parts.extend(["--replicate", *(fmt_b(x) for x in rep)])
        if hasattr(self, "chk_unwrap") and self.chk_unwrap.isChecked():
            cmd_parts.append("--unwrap")
        elif hasattr(self, "chk_wrap") and not self.chk_wrap.isChecked():
            cmd_parts.append("--no-wrap")
        if b_mode and b_mode != "style":
            cmd_parts.extend(["--bonds", b_mode])
        if b_col and b_col != "style":
            cmd_parts.extend(["--bond-color", b_col])
        if abs(r_scale - 1.0) > 1e-3:
            cmd_parts.extend(["--radius-scale", f"{r_scale:.2f}"])
        if not self.chk_show_cell.isChecked():
            cmd_parts.append("--no-cell")
        pal = self.combo_palette.currentText().strip().lower() if hasattr(self, "combo_palette") else "jmol"
        if pal and pal != "jmol":
            cmd_parts.extend(["--palette", pal])
        cli_cmd = " ".join(cmd_parts)
        cb = _win_attr("QApplication", QApplication).clipboard()
        if cb is not None:
            cb.setText(cli_cmd)
        self._flash_status(f"Saved pack {style_path.name} + {view_path.name} (CLI copied)")
        return style_path, view_path, cli_cmd

    def capture_settings_dict(self) -> dict[str, Any]:
        """Return editable interface & Studio default preferences."""
        bd_cur = self._user_backdrop_choice or self.combo_backdrop.currentText()
        if bd_cur not in ("Dark", "White", "Transparent"):
            bd_cur = "Dark"
        sb_cur = self.combo_save_bg.currentText()
        if sb_cur not in ("Transparent", "Dark", "White"):
            sb_cur = "Transparent"
        return {
            "ui_scale": normalize_ui_scale(getattr(self, "_ui_scale", 1.0)),
            "viewport_quality": normalize_viewport_quality(getattr(self.viewport, "viewport_quality", "Medium")) if hasattr(self, "viewport") else "Medium",
            "show_fps_overlay": bool(getattr(self.viewport, "show_fps_overlay", False)) if hasattr(self, "viewport") else False,
            "backdrop": bd_cur,
            "save_bg": sb_cur,
            "atom_style": self.combo_atom_style.currentText() if hasattr(self, "combo_atom_style") else _win_attr("FACTORY_DEFAULTS", FACTORY_DEFAULTS)["atom_style"],
            "texture": self.combo_texture.currentText(),
            "palette": self.combo_palette.currentText() if hasattr(self, "combo_palette") else _win_attr("FACTORY_DEFAULTS", FACTORY_DEFAULTS)["palette"],
            "resolution_preset": self.combo_resolution.currentText(),
            "samples": int(self.spin_samples.value()),
            "show_cell": bool(self.chk_show_cell.isChecked()) if hasattr(self, "chk_show_cell") else True,
            "show_axes": bool(self.chk_show_axes.isChecked()) if hasattr(self, "chk_show_axes") else True,
            "show_scale_bar": bool(self.chk_scale_bar.isChecked()) if hasattr(self, "chk_scale_bar") else True,
            "show_legend": bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
            "auto_preview": bool(self.chk_auto_preview.isChecked()),
            "show_selection_outline": bool(self.chk_selection_outline.isChecked()) if hasattr(self, "chk_selection_outline") else True,
            "adaptive_drag_lod": bool(getattr(self.viewport, "adaptive_drag_lod", True)) if hasattr(self, "viewport") else True,
            "traj_bond_mode": str(getattr(self, "_traj_bond_mode", _win_attr("FACTORY_DEFAULTS", FACTORY_DEFAULTS)["traj_bond_mode"])),
        }

    def apply_settings_dict(self, cfg: dict[str, Any], *, persist: bool = False) -> None:
        """Apply interface & Studio defaults to active controls, canvas, and optionally session file / QSettings."""
        if not isinstance(cfg, dict):
            return
        if "auto_preview" in cfg:
            self._auto_preview_explicit = True
        self.apply_session_dict(cfg)
        if self._structure_cache is not None:
            self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        if persist:
            if getattr(self, "_prompt_missing_blender", False):
                self.save_session_to()
            self._save_qsettings()
        self._flash_status("Settings applied")

    def capture_session_dict(self) -> dict[str, Any]:
        """Serialize persistent Studio UI preferences for cross-session continuity."""
        return {
            "version": 1,
            "ui_scale": normalize_ui_scale(getattr(self, "_ui_scale", 1.0)),
            "viewport_quality": normalize_viewport_quality(getattr(self.viewport, "viewport_quality", "Medium")) if hasattr(self, "viewport") else "Medium",
            "show_fps_overlay": bool(getattr(self.viewport, "show_fps_overlay", False)) if hasattr(self, "viewport") else False,
            "style": self.combo_style.currentText(),
            "atom_style": self.combo_atom_style.currentText() if hasattr(self, "combo_atom_style") else "Van der Waals",
            "texture": self.combo_texture.currentText(),
            "palette": self.combo_palette.currentText() if hasattr(self, "combo_palette") else "jmol",
            "backdrop": self._user_backdrop_choice or self.combo_backdrop.currentText(),
            "custom_bg_image": self._custom_bg_image_path,
            "save_bg": self.combo_save_bg.currentText(),
            "custom_save_bg_image": self._custom_save_bg_image_path,
            "resolution_preset": self.combo_resolution.currentText(),
            "samples": int(self.spin_samples.value()),
            "show_cell": bool(self.chk_show_cell.isChecked()) if hasattr(self, "chk_show_cell") else True,
            "show_axes": bool(self.chk_show_axes.isChecked()) if hasattr(self, "chk_show_axes") else True,
            "show_scale_bar": bool(self.chk_scale_bar.isChecked()) if hasattr(self, "chk_scale_bar") else True,
            "show_legend": bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
            "auto_preview": bool(self.chk_auto_preview.isChecked()),
            "show_selection_outline": bool(self.chk_selection_outline.isChecked()) if hasattr(self, "chk_selection_outline") else True,
            "adaptive_drag_lod": bool(getattr(self.viewport, "adaptive_drag_lod", True)) if hasattr(self, "viewport") else True,
            "traj_bond_mode": str(getattr(self, "_traj_bond_mode", _win_attr("FACTORY_DEFAULTS", FACTORY_DEFAULTS)["traj_bond_mode"])),
            "z_depth_fade": bool(self.chk_z_depth_fade.isChecked()) if hasattr(self, "chk_z_depth_fade") else False,
            "type_map": self.entry_type_map.text().strip() if hasattr(self, "entry_type_map") else "",
            "last_input": extract_input_path(self.entry_input.text()).strip(),
            "recent_files": list(self._recent_files[:8]),
            "camera_bookmarks": copy.deepcopy(self._camera_bookmarks),
        }

    def apply_session_dict(self, data: dict[str, Any]) -> None:
        """Restore Studio UI preferences from a session dict without failing on unknown keys."""
        if not isinstance(data, dict) or not data:
            return
        widgets = (
            self.combo_style,
            self.combo_atom_style,
            self.combo_texture,
            self.combo_palette,
            self.combo_backdrop,
            self.combo_save_bg,
            self.combo_resolution,
            self.spin_samples,
            self.chk_show_cell,
            self.chk_show_axes,
            self.chk_scale_bar,
            self.chk_show_legend,
            self.chk_auto_preview,
            self.chk_selection_outline,
            self.chk_z_depth_fade,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            if "ui_scale" in data and hasattr(self, "_apply_ui_scale"):
                self._apply_ui_scale(data["ui_scale"], persist=False)
            if "viewport_quality" in data and hasattr(self, "viewport") and hasattr(self.viewport, "set_viewport_quality"):
                self.viewport.set_viewport_quality(str(data["viewport_quality"]))
            if "show_fps_overlay" in data and hasattr(self, "viewport"):
                self.viewport.set_show_fps_overlay(bool(data["show_fps_overlay"]))
            st = str(data.get("style", "")).strip()
            if st and self.combo_style.findText(st) >= 0:
                self.combo_style.setCurrentText(st)
            ast = str(data.get("atom_style", "")).strip()
            if ast and self.combo_atom_style.findText(ast) >= 0:
                self.combo_atom_style.setCurrentText(ast)
                self.chk_show_atoms.blockSignals(True)
                self.chk_show_atoms.setChecked(True)
                self.chk_show_atoms.blockSignals(False)
                self.slider_scale.blockSignals(True)
                self.combo_bonds.blockSignals(True)
                if ast == "Van der Waals":
                    self.slider_scale.setValue(100)
                    self.lbl_scale.setText("1.00×")
                    self.combo_bonds.setCurrentText("none")
                elif ast == "Licorice":
                    self.slider_scale.setValue(45)
                    self.lbl_scale.setText("0.45×")
                    self.combo_bonds.setCurrentText("table")
                else:
                    self.slider_scale.setValue(100)
                    self.lbl_scale.setText("1.00×")
                    self.combo_bonds.setCurrentText("style")
                self.slider_scale.blockSignals(False)
                self.combo_bonds.blockSignals(False)
            tx = str(data.get("texture", "")).strip()
            if tx and self.combo_texture.findText(tx) >= 0:
                self.combo_texture.setCurrentText(tx)
            pal = str(data.get("palette", "")).strip()
            if pal and self.combo_palette.findText(pal) >= 0:
                self.combo_palette.setCurrentText(pal)
            cbg = str(data.get("custom_bg_image", "") or "").strip()
            if cbg and Path(cbg).is_file():
                self.set_custom_background_image(cbg, target="viewport")
            csbg = str(data.get("custom_save_bg_image", "") or "").strip()
            if csbg and Path(csbg).is_file():
                try:
                    from PIL import Image

                    self._custom_save_bg_image_path = csbg
                    self._custom_save_bg_pil = Image.open(csbg).convert("RGBA")
                except Exception:
                    pass
            bd = str(data.get("backdrop", "")).strip()
            if bd and self.combo_backdrop.findText(bd) >= 0:
                if bd.lower() != "custom image..." or self._custom_bg_pil is not None:
                    self._user_backdrop_choice = bd
                    self.combo_backdrop.setCurrentText(bd)
                    self.welcome_widget.set_backdrop_mode(self.backdrop_mode)
                    self.viewport.set_backdrop_mode(self.backdrop_mode)
            self._sync_backdrop_dots()
            sb = str(data.get("save_bg", "")).strip()
            if sb and self.combo_save_bg.findText(sb) >= 0:
                if sb.lower() != "custom image..." or self._custom_save_bg_pil is not None or self._custom_bg_pil is not None:
                    self.combo_save_bg.setCurrentText(sb)
            self._sync_save_bg_menu_checks()
            rp = str(data.get("resolution_preset", "")).strip()
            if rp and rp in JOURNAL_PRESETS and self.combo_resolution.findText(rp) >= 0:
                self.combo_resolution.setCurrentText(rp)
                w, h, dpi = JOURNAL_PRESETS[rp]
                self._res_w, self._res_h, self._target_dpi = w, h, dpi
            if "samples" in data:
                self.spin_samples.setValue(max(1, min(512, int(data["samples"]))))
            if "show_cell" in data:
                self.chk_show_cell.setChecked(bool(data["show_cell"]))
            if "show_axes" in data:
                self.chk_show_axes.setChecked(bool(data["show_axes"]))
            if "show_scale_bar" in data:
                self.chk_scale_bar.setChecked(bool(data["show_scale_bar"]))
            if "show_legend" in data:
                self.chk_show_legend.setChecked(bool(data["show_legend"]))
            if "auto_preview" in data:
                self.chk_auto_preview.setChecked(bool(data["auto_preview"]))
            if "show_selection_outline" in data:
                self.chk_selection_outline.setChecked(bool(data["show_selection_outline"]))
            if "z_depth_fade" in data:
                self.chk_z_depth_fade.setChecked(bool(data["z_depth_fade"]))
            if "adaptive_drag_lod" in data and hasattr(self, "viewport"):
                self.viewport.set_adaptive_drag_lod(bool(data["adaptive_drag_lod"]))
            if "traj_bond_mode" in data:
                tbm = str(data["traj_bond_mode"]).strip()
                if tbm in ("Auto", "Dynamic", "Fixed"):
                    self._traj_bond_mode = tbm
                    if hasattr(self, "combo_traj_bond_mode"):
                        self.combo_traj_bond_mode.blockSignals(True)
                        self.combo_traj_bond_mode.setCurrentText(tbm)
                        self.combo_traj_bond_mode.blockSignals(False)
            tm = str(data.get("type_map", "") or "").strip()
            if tm and hasattr(self, "entry_type_map"):
                self.entry_type_map.setText(tm)
            rec = data.get("recent_files")
            if isinstance(rec, list):
                for rp_item in reversed(rec[:8]):
                    if isinstance(rp_item, str) and rp_item.strip():
                        self._add_recent_file(rp_item.strip())
            bms = data.get("camera_bookmarks")
            if isinstance(bms, dict):
                cleaned_bms: dict[str, dict[str, Any]] = {}
                for k_bm, v_bm in bms.items():
                    if str(k_bm) in ("1", "2", "3") and isinstance(v_bm, dict):
                        cleaned_bms[str(k_bm)] = copy.deepcopy(v_bm)
                self._camera_bookmarks = cleaned_bms
                self._refresh_bookmark_buttons()
        finally:
            for w in widgets:
                w.blockSignals(False)
            if hasattr(self, "_sync_fade_segment_ui"):
                self._sync_fade_segment_ui()
            if hasattr(self, "combo_bond_color") and hasattr(self, "combo_bonds"):
                self.combo_bond_color.setEnabled(self.combo_bonds.currentText().strip().lower() != "none")
            if hasattr(self, "finish_gallery") and hasattr(self.finish_gallery, "sync_from_picker"):
                self.finish_gallery.sync_from_picker()
            if hasattr(self, "_sync_collapsible_badges"):
                self._sync_collapsible_badges()
        if hasattr(self, "_sync_favorite_toolbar_states"):
            self._sync_favorite_toolbar_states()

    def save_session_to(self, path: Path | None = None) -> bool:
        return _win_attr("save_gui_session", save_gui_session)(self.capture_session_dict(), path=path)

    def load_session_from(self, path: Path | None = None) -> dict[str, Any]:
        data = _win_attr("load_gui_session", load_gui_session)(path=path)
        if data:
            self.apply_session_dict(data)
        return data

    def _restore_startup_recent_files(self, path: Path | None = None) -> None:
        """Restore only recent_files on fresh app launch so stale per-scene visual edits never leak."""
        data = _win_attr("load_gui_session", load_gui_session)(path=path)
        if not isinstance(data, dict):
            return
        rec = data.get("recent_files")
        if isinstance(rec, list):
            for rp_item in reversed(rec[:8]):
                if isinstance(rp_item, str) and rp_item.strip():
                    self._add_recent_file(rp_item.strip())

    @staticmethod
    def _parse_qsettings_bool(val: Any, default: bool) -> bool:
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
        return bool(default)

    def _on_auto_preview_user_toggled(self, _checked: bool = False) -> None:
        self._auto_preview_explicit = True

    def _load_qsettings(self) -> None:
        if hasattr(self, "chk_auto_preview") and not getattr(self, "_auto_preview_signal_hooked", False):
            self._auto_preview_signal_hooked = True
            self.chk_auto_preview.toggled.connect(self._on_auto_preview_user_toggled)
        qs = _studio_qsettings()
        if qs.contains("auto_preview") and hasattr(self, "chk_auto_preview"):
            self._auto_preview_explicit = True
            self.chk_auto_preview.blockSignals(True)
            self.chk_auto_preview.setChecked(self._parse_qsettings_bool(qs.value("auto_preview"), False))
            self.chk_auto_preview.blockSignals(False)
        if qs.contains("ui_scale") and hasattr(self, "_apply_ui_scale"):
            self._apply_ui_scale(qs.value("ui_scale"), persist=False)
        if qs.contains("viewport_quality") and hasattr(self, "viewport") and hasattr(self.viewport, "set_viewport_quality"):
            self.viewport.set_viewport_quality(str(qs.value("viewport_quality", "Medium") or "Medium"))
        if qs.contains("adaptive_drag_lod") and hasattr(self, "viewport"):
            self.viewport.set_adaptive_drag_lod(self._parse_qsettings_bool(qs.value("adaptive_drag_lod"), True))
        if qs.contains("show_fps_overlay") and hasattr(self, "viewport"):
            self.viewport.set_show_fps_overlay(self._parse_qsettings_bool(qs.value("show_fps_overlay"), False))
        if qs.contains("show_render_frame") and hasattr(self, "viewport") and hasattr(self.viewport, "set_show_render_frame"):
            self.viewport.set_show_render_frame(self._parse_qsettings_bool(qs.value("show_render_frame"), True))
        if qs.contains("traj_bond_mode"):
            tbm = str(qs.value("traj_bond_mode", "Auto") or "Auto").strip()
            if tbm in ("Auto", "Dynamic", "Fixed"):
                self._traj_bond_mode = tbm
                if hasattr(self, "combo_traj_bond_mode"):
                    self.combo_traj_bond_mode.blockSignals(True)
                    self.combo_traj_bond_mode.setCurrentText(tbm)
                    self.combo_traj_bond_mode.blockSignals(False)
        if qs.contains("favorite_toolbar_ids") and hasattr(self, "set_favorite_toolbar_ids"):
            raw_fav = qs.value("favorite_toolbar_ids")
            fav_ids: list[str] | None = None
            if isinstance(raw_fav, (list, tuple)):
                fav_ids = [str(x).strip() for x in raw_fav if str(x).strip()]
            elif isinstance(raw_fav, str):
                s_val = raw_fav.strip()
                if s_val == "":
                    fav_ids = []
                else:
                    fav_ids = [part.strip() for part in s_val.split(",") if part.strip()]
            if fav_ids is not None:
                self.set_favorite_toolbar_ids(fav_ids, persist=False)
        if qs.contains("favorite_toolbar_pos"):
            raw_pos = str(qs.value("favorite_toolbar_pos") or "").strip()
            if raw_pos and "," in raw_pos:
                parts = raw_pos.split(",", 1)
                try:
                    u_v, v_v = float(parts[0]), float(parts[1])
                    if math.isfinite(u_v) and math.isfinite(v_v):
                        self._favorites_bar_pos = (max(0.0, min(1.0, u_v)), max(0.0, min(1.0, v_v)))
                except (TypeError, ValueError):
                    pass
            elif raw_pos == "":
                self._favorites_bar_pos = None
        if qs.contains("ai_account_expanded") and hasattr(self, "_set_ai_account_expanded"):
            self._set_ai_account_expanded(
                self._parse_qsettings_bool(qs.value("ai_account_expanded"), True),
                persist=False,
            )
        if hasattr(self, "_restore_agent_split_settings"):
            self._restore_agent_split_settings(qs)
        if hasattr(self, "_restore_mol_builder_settings"):
            self._restore_mol_builder_settings(qs)
        if hasattr(self, "_restore_inspector_layout_settings"):
            self._restore_inspector_layout_settings(qs)
            ws = getattr(self, "_layer_workspace", None)
            if ws is not None:
                from atmos_studio.qt_gui.layer_workspace import MAX_LAYER_TABS

                max_tabs = min(4, int(MAX_LAYER_TABS))
                if len(getattr(ws, "layers", ())) > max_tabs:
                    ws.layers = tuple(ws.layers[:max_tabs])
                    if hasattr(ws, "sync_next_seq"):
                        ws.sync_next_seq()
                    if hasattr(self, "doc"):
                        self.doc.disabled_layers = {l.id for l in ws.layers if not l.enabled}
                        if ws.layers:
                            self.doc.active_layer = ws.layers[0].id
                    if hasattr(self, "_apply_inspector_layout"):
                        self._apply_inspector_layout(persist=False)
        if qs.contains("inspector_width") and hasattr(self, "sidebar") and hasattr(self, "splitter"):
            try:
                raw_val = qs.value("inspector_width")
                if isinstance(raw_val, bool):
                    raise TypeError("bool is not a valid inspector_width")
                raw_iw = float(raw_val)
                if math.isfinite(raw_iw):
                    iw = int(round(raw_iw))
                    iw = max(self.sidebar.minimumWidth(), min(self.sidebar.maximumWidth(), iw))
                    self._last_inspector_width = iw
                    total = max(self.width(), 1024)
                    self.splitter.setSizes([max(1, total - iw), iw])
            except (TypeError, ValueError, OverflowError):
                pass

    def _save_qsettings(self) -> None:
        qs = _studio_qsettings()
        qs.setValue("ui_scale", normalize_ui_scale(getattr(self, "_ui_scale", 1.0)))
        qs.setValue(
            "viewport_quality",
            normalize_viewport_quality(getattr(self.viewport, "viewport_quality", "Medium")) if hasattr(self, "viewport") else "Medium",
        )
        qs.setValue(
            "adaptive_drag_lod",
            bool(getattr(self.viewport, "adaptive_drag_lod", True)) if hasattr(self, "viewport") else True,
        )
        qs.setValue("traj_bond_mode", str(getattr(self, "_traj_bond_mode", "Auto")))
        qs.setValue(
            "show_fps_overlay",
            bool(getattr(self.viewport, "show_fps_overlay", False)) if hasattr(self, "viewport") else False,
        )
        qs.setValue(
            "show_render_frame",
            bool(getattr(self.viewport, "show_render_frame", True)) if hasattr(self, "viewport") else True,
        )
        if getattr(self, "_auto_preview_explicit", False) and hasattr(self, "chk_auto_preview"):
            qs.setValue("auto_preview", bool(self.chk_auto_preview.isChecked()))
        iw = int(getattr(self, "_last_inspector_width", 336))
        if getattr(self, "_inspector_open", True) and hasattr(self, "sidebar") and self.sidebar.isVisible():
            iw = max(self.sidebar.minimumWidth(), min(self.sidebar.maximumWidth(), int(self.sidebar.width())))
            self._last_inspector_width = iw
        if hasattr(self, "_favorite_toolbar_ids"):
            qs.setValue("favorite_toolbar_ids", ",".join(str(x) for x in self._favorite_toolbar_ids))
        fav_pos = getattr(self, "_favorites_bar_pos", None)
        if isinstance(fav_pos, (tuple, list)) and len(fav_pos) == 2:
            qs.setValue("favorite_toolbar_pos", f"{float(fav_pos[0]):.4f},{float(fav_pos[1]):.4f}")
        else:
            qs.setValue("favorite_toolbar_pos", "")
        qs.setValue("ai_account_expanded", bool(getattr(self, "_ai_account_expanded", True)))
        if hasattr(self, "_save_agent_split_settings"):
            self._save_agent_split_settings(qs)
        if hasattr(self, "_save_mol_builder_settings"):
            self._save_mol_builder_settings(qs)
        if hasattr(self, "_save_inspector_layout_settings"):
            ws = getattr(self, "_layer_workspace", None)
            if ws is not None:
                from atmos_studio.qt_gui.layer_workspace import MAX_LAYER_TABS

                max_tabs = min(4, int(MAX_LAYER_TABS))
                if len(getattr(ws, "layers", ())) > max_tabs:
                    ws.layers = tuple(ws.layers[:max_tabs])
            self._save_inspector_layout_settings(qs)
        qs.setValue("inspector_width", iw)
        qs.sync()

    def _capture_undo_state(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "style": self.combo_style.currentText(),
            "texture": self.combo_texture.currentText(),
            "atom_style": self.combo_atom_style.currentText(),
            "palette": self.combo_palette.currentText() if hasattr(self, "combo_palette") else "jmol",
            "bonds": self.combo_bonds.currentText(),
            "bond_color": self.combo_bond_color.currentText(),
            "scale": int(self.slider_scale.value()),
            "show_atoms": bool(self.chk_show_atoms.isChecked()),
            "show_cell": bool(self.chk_show_cell.isChecked()),
            "show_axes": bool(self.chk_show_axes.isChecked()),
            "show_cell_vectors": bool(self.chk_cell_vectors.isChecked()),
            "show_polyhedra": bool(self.chk_polyhedra.isChecked()),
            "poly_alpha": int(self.slider_poly_alpha.value()) if hasattr(self, "slider_poly_alpha") else 36,
            "show_dimers": bool(self.chk_dimers.isChecked()) if hasattr(self, "chk_dimers") else False,
            "dimer_element": self.entry_dimer_element.text().strip() if hasattr(self, "entry_dimer_element") else "O",
            "dimer_cutoff": float(self.spin_dimer_cutoff.value()) if hasattr(self, "spin_dimer_cutoff") else 1.65,
            "dimer_order": self.combo_dimer_order.currentData() if hasattr(self, "combo_dimer_order") else "auto",
            "dimer_envelope": bool(self.chk_dimer_envelope.isChecked()) if hasattr(self, "chk_dimer_envelope") else True,
            "dimer_distance": bool(self.chk_dimer_distance.isChecked()) if hasattr(self, "chk_dimer_distance") else False,
            "show_scale_bar": bool(self.chk_scale_bar.isChecked()),
            "show_hbonds": bool(self.chk_hbonds.isChecked()),
            "show_labels": bool(self.chk_labels.isChecked()),
            "show_legend": bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
            "depth_fog": bool(self.chk_depth_fog.isChecked()) if hasattr(self, "chk_depth_fog") else False,
            "vectors": self.combo_vectors.currentText() if hasattr(self, "combo_vectors") else "none",
            "vector_scale": int(self.slider_vector_scale.value()) if hasattr(self, "slider_vector_scale") else 100,
            "vector_norm": self.combo_vector_norm.currentText() if hasattr(self, "combo_vector_norm") else "median",
            "vector_anchor": self.combo_vector_anchor.currentText() if hasattr(self, "combo_vector_anchor") else "tail",
            "vector_min_norm": float(self.spin_vector_min_norm.value()) if hasattr(self, "spin_vector_min_norm") else 0.001,
            "vector_max_len": float(self.spin_vector_max_len.value()) if hasattr(self, "spin_vector_max_len") else 3.5,
            "vector_shaft_radius": int(self.slider_vector_shaft_radius.value()) if hasattr(self, "slider_vector_shaft_radius") else 10,
            "vector_head_radius": int(self.slider_vector_head_radius.value()) if hasattr(self, "slider_vector_head_radius") else 20,
            "vector_head_fraction": int(self.slider_vector_head_fraction.value()) if hasattr(self, "slider_vector_head_fraction") else 28,
            "vector_color": str(getattr(self, "_vector_custom_color", "") or ""),
            "vector_exact_scale": getattr(self, "_vector_exact_scale", None),
            "vector_exact_min_norm": getattr(self, "_vector_exact_min_norm", None),
            "vector_exact_max_len": getattr(self, "_vector_exact_max_len", None),
            "vector_exact_shaft_radius": getattr(self, "_vector_exact_shaft_radius", None),
            "vector_exact_head_radius": getattr(self, "_vector_exact_head_radius", None),
            "vector_exact_head_fraction": getattr(self, "_vector_exact_head_fraction", None),
            "vector_colormap": self.combo_vector_colormap.currentText() if hasattr(self, "combo_vector_colormap") else "none",
            "vector_vmin": self.edit_vector_vmin.text().strip() if hasattr(self, "edit_vector_vmin") else "",
            "vector_vmax": self.edit_vector_vmax.text().strip() if hasattr(self, "edit_vector_vmax") else "",
            "z_depth_fade": bool(self.chk_z_depth_fade.isChecked()) if hasattr(self, "chk_z_depth_fade") else False,
            "slice_mode": self.combo_slice_mode.currentText() if hasattr(self, "combo_slice_mode") else "none",
            "slice_depth": int(self.slider_slice_depth.value()) if hasattr(self, "slider_slice_depth") else 100,
            "color_by": self._color_by_state(),
            "backdrop": self.combo_backdrop.currentText(),
            "save_bg": self.combo_save_bg.currentText(),
            "resolution": [int(self._res_w), int(self._res_h), int(self._target_dpi)],
            "resolution_preset": self.combo_resolution.currentText(),
            "samples": int(self.spin_samples.value()),
            "selected_atoms": sorted(self._selected_atoms),
            "selection_order": list(self._selection_order),
            "opacity": int(self.slider_opacity.value()),
            "fade_selected": bool(self.chk_fade_selected.isChecked()),
            "fade_unselected": bool(self.chk_fade_unselected.isChecked()),
            "show_selection_outline": bool(self.chk_selection_outline.isChecked()),
            "light_atoms": sorted(self._light_atom_indices),
            "style_light_entries": copy.deepcopy(getattr(self, "_style_light_entries", [])),
            "light_color": self._light_custom_color,
            "light_power": (
                int(self.slider_light_power.value())
                if hasattr(self, "slider_light_power")
                else int(getattr(self, "_light_power_fallback", 100))
            ),
            "light_halo": (
                int(self.slider_light_halo.value())
                if hasattr(self, "slider_light_halo")
                else int(getattr(self, "_light_halo_fallback", 100))
            ),
            "dof_enabled": bool(self.chk_dof.isChecked()),
            "dof_focus_slider": int(self.slider_dof_focus.value()),
            "dof_blur_slider": int(self.slider_dof_blur.value()),
            "dof_focus_atoms": sorted(self._dof_focus_atoms),
            "custom_element_colors": dict(self._custom_element_colors),
            "custom_atom_colors": {int(k): str(v) for k, v in self._custom_atom_colors.items()},
            "custom_atom_materials": {int(k): str(v) for k, v in self._custom_atom_materials.items()},
            "custom_atom_styles": {int(k): str(v) for k, v in self._custom_atom_styles.items()},
            "inline_atom_alphas": {int(k): float(v) for k, v in getattr(self, "_inline_atom_alphas", {}).items()},
            "inline_hidden_atoms": sorted(int(i) for i in getattr(self, "_inline_hidden_atoms", set())),
            "ai_style_overrides": copy.deepcopy(self._ai_style_overrides),
            "loaded_style_had_vectors": bool(getattr(self, "_loaded_style_had_vectors", False)),
            "loaded_style_had_dimers": bool(getattr(self, "_loaded_style_had_dimers", False)),
            "loaded_style_had_isosurfaces": bool(getattr(self, "_loaded_style_had_isosurfaces", False)),
            "iso_enabled": bool(self.chk_iso_enabled.isChecked()) if hasattr(self, "chk_iso_enabled") else False,
            "iso_file": str(getattr(self, "_iso_file_path", "") or ""),
            "iso_source": self.combo_iso_source.currentText() if hasattr(self, "combo_iso_source") else "total",
            "iso_lobes": self.combo_iso_lobes.currentText() if hasattr(self, "combo_iso_lobes") else "+ only",
            "iso_value": float(self.spin_iso_value.value()) if hasattr(self, "spin_iso_value") else 0.02,
            "iso_alpha": int(self.slider_iso_alpha.value()) if hasattr(self, "slider_iso_alpha") else 45,
            "iso_pos_color": str(getattr(self, "_iso_pos_color", "") or ""),
            "iso_neg_color": str(getattr(self, "_iso_neg_color", "") or ""),
            "iso_style": self.combo_iso_style.currentText() if hasattr(self, "combo_iso_style") else "translucent",
            "iso_stride": int(self.spin_iso_stride.value()) if hasattr(self, "spin_iso_stride") else 1,
            "iso_norm_vol": bool(self.chk_iso_norm_vol.isChecked()) if hasattr(self, "chk_iso_norm_vol") else True,
            "iso_style_extra": copy.deepcopy(getattr(self, "_iso_style_extra", {})),
            "annotations": copy.deepcopy(self._annotations),
            "probes": probes_to_dicts(self.doc.probes) if hasattr(self, "doc") else [],
            "pipeline": pipeline_to_dicts(self.doc.pipeline) if hasattr(self, "doc") else [],
            "key_light_azimuth": self._key_light_azimuth,
            "key_light_elevation": self._key_light_elevation,
            "boundary_bounds": [
                round(float(self.spin_rep_min_x.value()), 4) if hasattr(self, "spin_rep_min_x") else 0.0,
                round(float(self.spin_rep_x.value()), 4) if hasattr(self, "spin_rep_x") else 1.0,
                round(float(self.spin_rep_min_y.value()), 4) if hasattr(self, "spin_rep_min_y") else 0.0,
                round(float(self.spin_rep_y.value()), 4) if hasattr(self, "spin_rep_y") else 1.0,
                round(float(self.spin_rep_min_z.value()), 4) if hasattr(self, "spin_rep_min_z") else 0.0,
                round(float(self.spin_rep_z.value()), 4) if hasattr(self, "spin_rep_z") else 1.0,
            ],
            "wrap_pbc": bool(self.chk_wrap.isChecked()) if hasattr(self, "chk_wrap") else True,
            "unwrap_pbc": bool(self.chk_unwrap.isChecked()) if hasattr(self, "chk_unwrap") else False,
            "colorbar_pos": self._colorbar_pos_list(),
            "bond_rules": self.doc.bond_rules.to_dict() if hasattr(self, "doc") else None,
            "lattice_planes": copy.deepcopy(getattr(self, "_lattice_planes", [])),
            "site_label_overrides": {
                str(int(k)): str(v) for k, v in getattr(self, "_site_label_overrides", {}).items()
            },
        }
        if hasattr(self, "doc"):
            # Position in the L1 edit journal: undo/redo walks the Document's own edit stack to it
            journal = self.doc.edit_journal
            snap["edit_cursor"] = [len(journal), journal[-1].id if journal else ""]
            # Ops only (no structures): lets undo replay a journal whose ops left the Document's redo branch
            snap["edit_ops"] = edit_ops_to_dicts(journal)
            snap["disabled_layers"] = sorted(self.doc.disabled_layers)
        if self._vp_scene is not None:
            cam_d: dict[str, Any] = {
                "quat": [round(float(v), 6) for v in self._vp_scene.quat],
                "ortho_scale": round(float(self._vp_scene.ortho_scale), 6),
                "target": [round(float(v), 6) for v in self._vp_scene.target],
                "camera_type": str(self._vp_scene.camera_type or "ORTHO"),
                "camera_lens": round(float(self._vp_scene.camera_lens), 4),
                "dof_fstop": self._vp_scene.dof_fstop,
                "axes_pos": [round(float(v), 4) for v in self._vp_scene.axes_pos],
                "legend_pos": [round(float(v), 4) for v in self._vp_scene.legend_pos],
            }
            if self._vp_scene.camera_location is not None:
                cam_d["camera_location"] = [round(float(v), 6) for v in self._vp_scene.camera_location]
            snap["camera"] = cam_d
        return snap

    def _record_history_snapshot(self) -> None:
        if self._restoring_history or self._structure_cache is None:
            return
        self._history.push(self._capture_undo_state())

    def _apply_camera_snapshot(self, cam: dict[str, Any]) -> None:
        if self._vp_scene is None:
            return
        self._vp_scene.quat = tuple(float(v) for v in cam["quat"])  # type: ignore[assignment]
        self._vp_scene.ortho_scale = float(cam["ortho_scale"])
        self._vp_scene.target = np.asarray(cam["target"], dtype=np.float64)
        if "camera_type" in cam:
            self._vp_scene.camera_type = str(cam["camera_type"])
        if "camera_lens" in cam:
            self._vp_scene.camera_lens = float(cam["camera_lens"])
        if "dof_fstop" in cam:
            self._vp_scene.dof_fstop = cam["dof_fstop"]
        if isinstance(cam.get("axes_pos"), (list, tuple)) and len(cam["axes_pos"]) == 2:
            self._vp_scene.axes_pos = (float(cam["axes_pos"][0]), float(cam["axes_pos"][1]))
        if isinstance(cam.get("legend_pos"), (list, tuple)) and len(cam["legend_pos"]) == 2:
            self._vp_scene.legend_pos = (float(cam["legend_pos"][0]), float(cam["legend_pos"][1]))
        if isinstance(cam.get("colorbar_pos"), (list, tuple)) and len(cam["colorbar_pos"]) == 2:
            self._vp_scene.colorbar_pos = (float(cam["colorbar_pos"][0]), float(cam["colorbar_pos"][1]))
        if isinstance(cam.get("camera_location"), list) and len(cam["camera_location"]) == 3:
            self._vp_scene.camera_location = np.asarray(cam["camera_location"], dtype=np.float64)
        elif cam.get("camera_type") != "PERSP":
            self._vp_scene.camera_location = None
        self._use_interactive_cam = True
        if self._dof_focus_atoms:
            self._sync_dof_state(trigger_blender=False, clear_preview=False, redraw=False)
        if hasattr(self, "_sync_camera_left_to_right"):
            self._sync_camera_left_to_right()
        self.viewport.update()

    def _apply_undo_state(self, snap: dict[str, Any]) -> None:
        self._restoring_history = True
        try:
            widgets = (
                self.combo_style,
                self.combo_texture,
                self.combo_atom_style,
                self.combo_palette,
                self.combo_bonds,
                self.combo_bond_color,
                self.slider_scale,
                self.chk_show_atoms,
                self.chk_show_cell,
                self.chk_show_axes,
                self.chk_cell_vectors,
                self.chk_polyhedra,
                self.slider_poly_alpha,
                *(
                    [w for w in (
                        getattr(self, "chk_dimers", None),
                        getattr(self, "entry_dimer_element", None),
                        getattr(self, "spin_dimer_cutoff", None),
                        getattr(self, "combo_dimer_order", None),
                        getattr(self, "chk_dimer_envelope", None),
                        getattr(self, "chk_dimer_distance", None),
                    ) if w is not None]
                ),
                self.chk_scale_bar,
                self.chk_hbonds,
                self.chk_labels,
                self.chk_show_legend,
                self.chk_depth_fog,
                self.combo_vectors,
                self.slider_vector_scale,
                self.combo_vector_norm,
                self.combo_vector_anchor,
                self.spin_vector_min_norm,
                self.spin_vector_max_len,
                self.slider_vector_shaft_radius,
                self.slider_vector_head_radius,
                self.slider_vector_head_fraction,
                self.combo_vector_colormap,
                self.edit_vector_vmin,
                self.edit_vector_vmax,
                self.chk_z_depth_fade,
                self.combo_slice_mode,
                self.slider_slice_depth,
                self.combo_z_colormap,
                self.combo_color_by,
                self.combo_color_by_scope,
                self.chk_color_by_global,
                self.edit_color_by_min,
                self.edit_color_by_max,
                self.combo_resolution,
                self.spin_samples,
                self.combo_backdrop,
                self.combo_save_bg,
                self.slider_opacity,
                self.chk_fade_selected,
                self.chk_fade_unselected,
                self.chk_selection_outline,
                *(
                    [w for w in (
                        getattr(self, "slider_light_power", None),
                        getattr(self, "slider_light_halo", None),
                    ) if w is not None]
                ),
                self.chk_dof,
                self.slider_dof_focus,
                self.slider_dof_blur,
                *(
                    [w for w in (
                        getattr(self, "chk_iso_enabled", None),
                        getattr(self, "combo_iso_source", None),
                        getattr(self, "combo_iso_lobes", None),
                        getattr(self, "spin_iso_value", None),
                        getattr(self, "slider_iso_alpha", None),
                        getattr(self, "combo_iso_style", None),
                        getattr(self, "spin_iso_stride", None),
                        getattr(self, "chk_iso_norm_vol", None),
                    ) if w is not None]
                ),
            )
            for w in widgets:
                w.blockSignals(True)
            try:
                self.combo_style.setCurrentText(str(snap.get("style", "default")))
                self.combo_texture.setCurrentText(str(snap.get("texture", "Studio")))
                self.combo_atom_style.setCurrentText(str(snap.get("atom_style", "Van der Waals")))
                self.combo_palette.setCurrentText(str(snap.get("palette", "jmol")))
                self.combo_bonds.setCurrentText(str(snap.get("bonds", "none")))
                self.combo_bond_color.setCurrentText(str(snap.get("bond_color", "style")))
                self.slider_scale.setValue(int(snap.get("scale", 100)))
                self.lbl_scale.setText(f"{self.slider_scale.value() / 100.0:.2f}×")
                self.chk_show_atoms.setChecked(bool(snap.get("show_atoms", True)))
                self.chk_show_cell.setChecked(bool(snap.get("show_cell", True)))
                self.chk_show_axes.setChecked(bool(snap.get("show_axes", True)))
                self.chk_cell_vectors.setChecked(bool(snap.get("show_cell_vectors", False)))
                self.chk_polyhedra.setChecked(bool(snap.get("show_polyhedra", False)))
                self.slider_poly_alpha.setValue(int(snap.get("poly_alpha", 36)))
                self.lbl_poly_alpha.setText(f"{self.slider_poly_alpha.value()}%")
                if hasattr(self, "_apply_dimers_ui_dict"):
                    self._apply_dimers_ui_dict(
                        {
                            "enabled": bool(snap.get("show_dimers", False)),
                            "element": str(snap.get("dimer_element", "O") or "O"),
                            "cutoff": snap.get("dimer_cutoff", 1.65),
                            "bond_order": snap.get("dimer_order", "auto"),
                            "envelope": bool(snap.get("dimer_envelope", True)),
                            "show_distance": bool(snap.get("dimer_distance", False)),
                        }
                    )
                self.chk_scale_bar.setChecked(bool(snap.get("show_scale_bar", True)))
                self.chk_hbonds.setChecked(bool(snap.get("show_hbonds", False)))
                self.chk_labels.setChecked(bool(snap.get("show_labels", False)))
                self.chk_show_legend.setChecked(bool(snap.get("show_legend", False)))
                self.chk_depth_fog.setChecked(bool(snap.get("depth_fog", False)))
                vec_txt = str(snap.get("vectors", "none"))
                if self.combo_vectors.findText(vec_txt) < 0 and vec_txt:
                    self.combo_vectors.addItem(vec_txt)
                self.combo_vectors.setCurrentText(vec_txt)
                self._vector_exact_scale = snap.get("vector_exact_scale")
                self._vector_exact_min_norm = snap.get("vector_exact_min_norm")
                self._vector_exact_max_len = snap.get("vector_exact_max_len")
                self._vector_exact_shaft_radius = snap.get("vector_exact_shaft_radius")
                self._vector_exact_head_radius = snap.get("vector_exact_head_radius")
                self._vector_exact_head_fraction = snap.get("vector_exact_head_fraction")
                self.slider_vector_scale.setValue(int(snap.get("vector_scale", 100)))
                sc_disp = (
                    float(self._vector_exact_scale)
                    if self._vector_exact_scale is not None
                    else (self.slider_vector_scale.value() / 100.0)
                )
                self.lbl_vector_scale.setText(self._format_vector_scale_label(sc_disp) if hasattr(self, "_format_vector_scale_label") else f"{sc_disp:.2f}×")
                if hasattr(self, "combo_vector_norm"):
                    self.combo_vector_norm.setCurrentText(str(snap.get("vector_norm", "median")))
                if hasattr(self, "combo_vector_anchor"):
                    self.combo_vector_anchor.setCurrentText(str(snap.get("vector_anchor", "tail")))
                if hasattr(self, "spin_vector_min_norm"):
                    self.spin_vector_min_norm.setValue(float(snap.get("vector_min_norm", 0.001)))
                if hasattr(self, "spin_vector_max_len"):
                    self.spin_vector_max_len.setValue(float(snap.get("vector_max_len", 3.5)))
                if hasattr(self, "slider_vector_shaft_radius"):
                    sr = int(snap.get("vector_shaft_radius", 10))
                    self.slider_vector_shaft_radius.setValue(sr)
                    if self._vector_exact_shaft_radius is not None:
                        self.lbl_vector_shaft_radius.setText(
                            self._format_vector_radius_label(float(self._vector_exact_shaft_radius))
                            if hasattr(self, "_format_vector_radius_label")
                            else f"{float(self._vector_exact_shaft_radius):.2f} Å"
                        )
                    else:
                        self.lbl_vector_shaft_radius.setText("Auto")
                if hasattr(self, "slider_vector_head_radius"):
                    hr = int(snap.get("vector_head_radius", 20))
                    self.slider_vector_head_radius.setValue(hr)
                    if self._vector_exact_head_radius is not None:
                        self.lbl_vector_head_radius.setText(
                            self._format_vector_radius_label(float(self._vector_exact_head_radius))
                            if hasattr(self, "_format_vector_radius_label")
                            else f"{float(self._vector_exact_head_radius):.2f} Å"
                        )
                    else:
                        self.lbl_vector_head_radius.setText("Auto")
                if hasattr(self, "slider_vector_head_fraction"):
                    hf = int(snap.get("vector_head_fraction", 28))
                    self.slider_vector_head_fraction.setValue(hf)
                    if self._vector_exact_head_fraction is not None:
                        pct = float(self._vector_exact_head_fraction) * 100.0
                        self.lbl_vector_head_fraction.setText(
                            f"{int(round(pct))}%" if abs(pct - round(pct)) < 1e-4 else f"{pct:.3g}%"
                        )
                    else:
                        self.lbl_vector_head_fraction.setText(f"{hf}%")
                self._vector_custom_color = str(snap.get("vector_color", "") or "")
                if hasattr(self, "_refresh_vector_color_btn"):
                    self._refresh_vector_color_btn()
                if hasattr(self, "combo_vector_colormap"):
                    self.combo_vector_colormap.setCurrentText(str(snap.get("vector_colormap", "none")))
                if hasattr(self, "edit_vector_vmin"):
                    self.edit_vector_vmin.setText(str(snap.get("vector_vmin", "") or ""))
                if hasattr(self, "edit_vector_vmax"):
                    self.edit_vector_vmax.setText(str(snap.get("vector_vmax", "") or ""))
                self.chk_z_depth_fade.setChecked(bool(snap.get("z_depth_fade", False)))
                self.combo_slice_mode.setCurrentText(str(snap.get("slice_mode", "none")))
                self.slider_slice_depth.setValue(int(snap.get("slice_depth", 100)))
                self.lbl_slice_depth.setText(f"{self.slider_slice_depth.value()}%")
                if isinstance(snap.get("color_by"), dict):
                    self._set_color_by_state(snap["color_by"])
                else:
                    self._apply_legacy_z_colormap(str(snap.get("z_colormap", "none")))
                rp_val = str(snap.get("resolution_preset", "")).strip()
                if rp_val and self.combo_resolution.findText(rp_val) >= 0:
                    self.combo_resolution.setCurrentText(rp_val)
                res_vals = snap.get("resolution")
                if isinstance(res_vals, list) and len(res_vals) == 3:
                    self._res_w = max(16, int(res_vals[0]))
                    self._res_h = max(16, int(res_vals[1]))
                    self._target_dpi = max(72, int(res_vals[2]))
                if "samples" in snap:
                    self.spin_samples.setValue(max(1, min(512, int(snap["samples"]))))
                bd_val = snap.get("backdrop")
                if isinstance(bd_val, str) and self.combo_backdrop.findText(bd_val) >= 0:
                    if bd_val != "Custom Image..." or self._custom_bg_pil is not None:
                        self.combo_backdrop.setCurrentText(bd_val)
                    else:
                        self.combo_backdrop.setCurrentText("Dark")
                else:
                    self.combo_backdrop.setCurrentText("Dark" if snap.get("dark", True) else "White")
                self._user_backdrop_choice = self.combo_backdrop.currentText()
                sb_val = snap.get("save_bg")
                if isinstance(sb_val, str) and sb_val:
                    if self.combo_save_bg.findText(sb_val) < 0 and sb_val.startswith("#") and len(sb_val) == 7:
                        self.combo_save_bg.addItem(sb_val.upper())
                    if self.combo_save_bg.findText(sb_val) >= 0:
                        self.combo_save_bg.setCurrentText(sb_val)
                self.welcome_widget.set_backdrop_mode(self.backdrop_mode)
                self.viewport.set_backdrop_mode(self.backdrop_mode)
                if hasattr(self, "_sync_compare_backdrop"):
                    self._sync_compare_backdrop(self.backdrop_mode)
                self._sync_backdrop_dots()
                self._sync_save_bg_menu_checks()
                self.slider_opacity.setValue(int(snap.get("opacity", 30)))
                self.lbl_opacity.setText(f"{self.slider_opacity.value()}%")
                self.chk_fade_selected.setChecked(bool(snap.get("fade_selected", False)))
                self.chk_fade_unselected.setChecked(bool(snap.get("fade_unselected", False)))
                self.chk_selection_outline.setChecked(bool(snap.get("show_selection_outline", True)))
                lp_val = int(snap.get("light_power", 100))
                lh_val = int(snap.get("light_halo", 100))
                if hasattr(self, "slider_light_power"):
                    self.slider_light_power.setValue(lp_val)
                    if hasattr(self, "lbl_light_power"):
                        self.lbl_light_power.setText(f"{self.slider_light_power.value() / 100.0:.1f}×")
                else:
                    self._light_power_fallback = lp_val
                if hasattr(self, "slider_light_halo"):
                    self.slider_light_halo.setValue(lh_val)
                    if hasattr(self, "lbl_light_halo"):
                        self.lbl_light_halo.setText(f"{self.slider_light_halo.value()}%")
                else:
                    self._light_halo_fallback = lh_val
                self.chk_dof.setChecked(bool(snap.get("dof_enabled", False)))
                self.slider_dof_focus.setValue(int(snap.get("dof_focus_slider", 0)))
                self.slider_dof_blur.setValue(int(snap.get("dof_blur_slider", 60)))
                self.lbl_dof_blur.setText(f"{self.slider_dof_blur.value()}%")
            finally:
                for w in widgets:
                    w.blockSignals(False)
            if hasattr(self, "_sync_fade_segment_ui"):
                self._sync_fade_segment_ui()
            if hasattr(self, "combo_bond_color") and hasattr(self, "combo_bonds"):
                self.combo_bond_color.setEnabled(self.combo_bonds.currentText().strip().lower() != "none")
            if hasattr(self, "finish_gallery") and hasattr(self.finish_gallery, "sync_from_picker"):
                self.finish_gallery.sync_from_picker()

            self._selected_atoms = {int(i) for i in snap.get("selected_atoms", [])}
            self._selection_order = [int(i) for i in snap.get("selection_order", [])]
            self._light_atom_indices = {int(i) for i in snap.get("light_atoms", [])}
            if "style_light_entries" in snap and isinstance(snap.get("style_light_entries"), list):
                self._style_light_entries = copy.deepcopy(snap["style_light_entries"])
            self._light_custom_color = str(snap.get("light_color", ""))
            self._dof_focus_atoms = {int(i) for i in snap.get("dof_focus_atoms", [])}
            self._custom_element_colors = dict(snap.get("custom_element_colors", {}))
            self._custom_atom_colors = {int(k): str(v) for k, v in (snap.get("custom_atom_colors") or {}).items()}
            self._custom_atom_materials = {int(k): str(v) for k, v in (snap.get("custom_atom_materials") or {}).items()}
            self._custom_atom_styles = {int(k): str(v) for k, v in (snap.get("custom_atom_styles") or {}).items()}
            self._inline_atom_alphas = {int(k): float(v) for k, v in (snap.get("inline_atom_alphas") or {}).items()}
            self._inline_hidden_atoms = {int(i) for i in (snap.get("inline_hidden_atoms") or [])}
            raw_ai_ov = snap.get("ai_style_overrides")
            self._ai_style_overrides = copy.deepcopy(raw_ai_ov) if isinstance(raw_ai_ov, dict) else {}
            self._loaded_style_had_vectors = bool(snap.get("loaded_style_had_vectors", False))
            self._loaded_style_had_dimers = bool(snap.get("loaded_style_had_dimers", False))
            self._loaded_style_had_isosurfaces = bool(snap.get("loaded_style_had_isosurfaces", False))
            if hasattr(self, "chk_iso_enabled"):
                prev_iso_file = str(getattr(self, "_iso_file_path", "") or "")
                iso_file = str(snap.get("iso_file", "") or "")
                if iso_file != prev_iso_file:
                    self._grid_arithmetic_result = None
                    if hasattr(self, "volumetric_panel") and self.volumetric_panel is not None:
                        self.volumetric_panel.set_arithmetic_result("")
                if iso_file:
                    if (
                        iso_file != str(getattr(self, "_iso_file_path", "") or "")
                        or getattr(self, "_volumetric_grid", None) is None
                    ) and Path(iso_file).is_file():
                        self._load_volumetric_grid_into_state(iso_file, enable_by_default=False)
                else:
                    self._volumetric_grid = None
                    self._preextracted_isosurfaces = []
                    if hasattr(self, "combo_iso_source"):
                        self.combo_iso_source.blockSignals(True)
                        self.combo_iso_source.clear()
                        self.combo_iso_source.addItem("total")
                        self.combo_iso_source.blockSignals(False)
                    if hasattr(self, "_refresh_iso_ui_controls"):
                        self._refresh_iso_ui_controls()
                self._iso_file_path = iso_file
                self._iso_pos_color = str(snap.get("iso_pos_color", "") or "")
                self._iso_neg_color = str(snap.get("iso_neg_color", "") or "")
                self._iso_style_extra = copy.deepcopy(snap.get("iso_style_extra") or {})
                for w_iso in (
                    self.chk_iso_enabled,
                    self.combo_iso_source,
                    self.combo_iso_lobes,
                    self.spin_iso_value,
                    self.slider_iso_alpha,
                    self.combo_iso_style,
                    self.spin_iso_stride,
                    self.chk_iso_norm_vol,
                ):
                    w_iso.blockSignals(True)
                self.chk_iso_enabled.setChecked(bool(snap.get("iso_enabled", False)))
                iso_src = str(snap.get("iso_source", "total") or "total")
                if self.combo_iso_source.findText(iso_src) < 0:
                    self.combo_iso_source.addItem(iso_src)
                self.combo_iso_source.setCurrentText(iso_src)
                self.combo_iso_lobes.setCurrentText(str(snap.get("iso_lobes", "+ only")))
                self.spin_iso_value.setValue(float(snap.get("iso_value", 0.02)))
                ia = int(snap.get("iso_alpha", 45))
                self.slider_iso_alpha.setValue(ia)
                self.lbl_iso_alpha.setText(f"{ia}%")
                self.combo_iso_style.setCurrentText(str(snap.get("iso_style", "translucent")))
                self.spin_iso_stride.setValue(int(snap.get("iso_stride", 1)))
                self.chk_iso_norm_vol.setChecked(bool(snap.get("iso_norm_vol", True)))
                for w_iso in (
                    self.chk_iso_enabled,
                    self.combo_iso_source,
                    self.combo_iso_lobes,
                    self.spin_iso_value,
                    self.slider_iso_alpha,
                    self.combo_iso_style,
                    self.spin_iso_stride,
                    self.chk_iso_norm_vol,
                ):
                    w_iso.blockSignals(False)
                if hasattr(self, "_extract_isosurfaces_into_cache"):
                    self._extract_isosurfaces_into_cache(refresh_vp=False)
            raw_ann = snap.get("annotations")
            self._annotations = copy.deepcopy(raw_ann) if isinstance(raw_ann, list) else []
            if hasattr(self, "_restore_crystallography_state"):
                # Lattice planes + Wyckoff site-label overlay; the rebuild below re-applies them
                self._restore_crystallography_state(snap)
            if hasattr(self, "doc") and not getattr(self, "_agent_sandbox_active", False):
                self.doc.load_probes(snap.get("probes", []))
            kl_az = snap.get("key_light_azimuth")
            kl_el = snap.get("key_light_elevation")
            self._key_light_azimuth = float(kl_az) if kl_az is not None else None
            self._key_light_elevation = float(kl_el) if kl_el is not None else None
            self._sync_key_light_ui(
                self._key_light_azimuth if self._key_light_azimuth is not None else DEFAULT_KEY_LIGHT_AZIMUTH,
                self._key_light_elevation if self._key_light_elevation is not None else DEFAULT_KEY_LIGHT_ELEVATION,
            )
            boundary_changed = False
            raw_bnd = snap.get("boundary_bounds")
            if isinstance(raw_bnd, (list, tuple)) and len(raw_bnd) == 6:
                bnd_specs = (
                    ("spin_rep_min_x", float(raw_bnd[0])),
                    ("spin_rep_x", float(raw_bnd[1])),
                    ("spin_rep_min_y", float(raw_bnd[2])),
                    ("spin_rep_y", float(raw_bnd[3])),
                    ("spin_rep_min_z", float(raw_bnd[4])),
                    ("spin_rep_z", float(raw_bnd[5])),
                )
                for sp_name, target_v in bnd_specs:
                    sp = getattr(self, sp_name, None)
                    if sp is not None and abs(float(sp.value()) - target_v) > 1e-4:
                        boundary_changed = True
                        sp.blockSignals(True)
                        sp.setValue(target_v)
                        sp.blockSignals(False)
            if "wrap_pbc" in snap and hasattr(self, "chk_wrap"):
                want_wrap = bool(snap["wrap_pbc"])
                if bool(self.chk_wrap.isChecked()) != want_wrap:
                    boundary_changed = True
                    self.chk_wrap.blockSignals(True)
                    self.chk_wrap.setChecked(want_wrap)
                    self.chk_wrap.blockSignals(False)
            if "unwrap_pbc" in snap and hasattr(self, "chk_unwrap"):
                want_unwrap = bool(snap["unwrap_pbc"])
                if bool(self.chk_unwrap.isChecked()) != want_unwrap:
                    boundary_changed = True
                    self.chk_unwrap.blockSignals(True)
                    self.chk_unwrap.setChecked(want_unwrap)
                    self.chk_unwrap.blockSignals(False)
            if hasattr(self, "_sync_pbc_mode_segment_ui"):
                self._sync_pbc_mode_segment_ui()
            if "colorbar_pos" in snap:
                self._colorbar_pos = normalize_overlay_pos(snap["colorbar_pos"])
            if hasattr(self, "doc"):
                want_pipeline = snap.get("pipeline", [])
                if isinstance(want_pipeline, list) and want_pipeline != pipeline_to_dicts(self.doc.pipeline):
                    # Pipeline edits change the evaluated structure: re-inspect like a boundary change.
                    self.doc.set_pipeline(want_pipeline, strict=False)
                    boundary_changed = True
                    if hasattr(self, "_refresh_pipeline_panel"):
                        self._refresh_pipeline_panel()
                want_rules = snap.get("bond_rules")
                if isinstance(want_rules, dict) and want_rules != self.doc.bond_rules.to_dict():
                    # Bond rules change CN-based selections/columns as well as bonds and polyhedra.
                    try:
                        self.doc.set_bond_rules(BondRules.from_dict(want_rules))
                    except (TypeError, ValueError):
                        pass
                    else:
                        boundary_changed = True
                        if hasattr(self, "_sync_bond_rules_ui"):
                            self._sync_bond_rules_ui()
            self._refresh_atom_appearance_ui()
            if hasattr(self, "_refresh_light_source_ui"):
                self._refresh_light_source_ui()
            layers_changed = False
            if hasattr(self, "doc") and "disabled_layers" in snap:
                want_off = {str(x).strip() for x in (snap.get("disabled_layers") or []) if str(x or "").strip()}
                if want_off != set(self.doc.disabled_layers):
                    self.doc.disabled_layers = set(want_off)
                    self.doc._edit_stack.clear()
                    layers_changed = True
            edits_changed = hasattr(self, "_reconcile_edit_cursor") and self._reconcile_edit_cursor(
                snap.get("edit_cursor"), snap.get("edit_ops")
            )
            if layers_changed and hasattr(self, "doc"):
                if self.doc.base_unit_structure is not None and self.doc.edit_journal:
                    self.doc.set_edit_journal(self.doc.edit_journal, strict=False)
                    edits_changed = True
                else:
                    boundary_changed = True
            if hasattr(self, "_sync_layer_enabled_from_doc"):
                self._sync_layer_enabled_from_doc()
            def _restore_camera_and_overlays() -> None:
                cam = snap.get("camera")
                if isinstance(cam, dict):
                    self._apply_camera_snapshot(cam)

            if edits_changed:
                self._pending_history_camera = None
                # Synchronous re-expansion of the edited unit; it also picks up restored boundary/pipeline state
                self._skip_history_clear_on_next_inspect = True
                self._refresh_after_edit(from_history=True)
            elif boundary_changed and hasattr(self, "_schedule_inspect"):
                self._skip_history_clear_on_next_inspect = True
                cam_snap = snap.get("camera")
                self._pending_history_camera = copy.deepcopy(cam_snap) if isinstance(cam_snap, dict) else None
                _restore_camera_and_overlays()
                if hasattr(self, "_sync_collapsible_badges"):
                    self._sync_collapsible_badges()
                self._schedule_inspect()
                return
            else:
                self._pending_history_camera = None
                self._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)
            if hasattr(self, "_sync_collapsible_badges"):
                self._sync_collapsible_badges()
            _restore_camera_and_overlays()
            self._sync_selection_and_alphas(trigger_blender=True, sync_list=False)
        finally:
            self._restoring_history = False

    def undo(self) -> None:
        if not self._history.can_undo:
            self._flash_status("Nothing to undo")
            return
        snap = self._history.undo()
        if snap is not None:
            self._edit_history_note = ""
            self._apply_undo_state(snap)
            note = getattr(self, "_edit_history_note", "")
            self._flash_status(f"Undo applied · {note}" if note else "Undo applied")

    def redo(self) -> None:
        if not self._history.can_redo:
            self._flash_status("Nothing to redo")
            return
        snap = self._history.redo()
        if snap is not None:
            self._edit_history_note = ""
            self._apply_undo_state(snap)
            note = getattr(self, "_edit_history_note", "")
            self._flash_status(f"Redo applied · {note}" if note else "Redo applied")

    def apply_figure_recipe(self, recipe: dict[str, Any], trigger_preview: bool = True) -> None:
        """Apply a saved figure recipe dictionary (``recipe_version == 1``) onto the Qt UI."""
        if not isinstance(recipe, dict):
            return
        widgets = (
            self.combo_style,
            self.combo_texture,
            self.combo_bonds,
            self.combo_bond_color,
            self.slider_scale,
            self.chk_show_cell,
            self.chk_cell_vectors,
            self.chk_polyhedra,
            self.chk_labels,
            self.chk_show_axes,
            self.chk_scale_bar,
            self.chk_hbonds,
            self.combo_backdrop,
            self.combo_resolution,
            self.spin_samples,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            if "style" in recipe:
                self._select_style_value(str(recipe["style"]))
                self._explicit_style_active = True
            if "material_finish" in recipe:
                fin = str(recipe["material_finish"]).strip().title()
                idx_f = self.combo_texture.findText(fin)
                if idx_f >= 0:
                    self.combo_texture.setCurrentIndex(idx_f)
            if "bonds" in recipe:
                b_val = str(recipe["bonds"]).strip().lower()
                idx_b = self.combo_bonds.findText(b_val)
                if idx_b >= 0:
                    self.combo_bonds.setCurrentIndex(idx_b)
            if "bond_color" in recipe:
                bc_val = str(recipe["bond_color"]).strip().lower()
                idx_bc = self.combo_bond_color.findText(bc_val)
                if idx_bc >= 0:
                    self.combo_bond_color.setCurrentIndex(idx_bc)
            if "radius_scale" in recipe:
                rs = float(recipe["radius_scale"])
                self.slider_scale.setValue(max(25, min(200, int(round(rs * 100)))))
            if "show_cell" in recipe:
                self.chk_show_cell.setChecked(bool(recipe["show_cell"]))
            if "show_cell_vectors" in recipe:
                self.chk_cell_vectors.setChecked(bool(recipe["show_cell_vectors"]))
            if "show_polyhedra" in recipe:
                self.chk_polyhedra.setChecked(bool(recipe["show_polyhedra"]))
            if "show_labels" in recipe:
                self.chk_labels.setChecked(bool(recipe["show_labels"]))
            if "show_axes" in recipe:
                self.chk_show_axes.setChecked(bool(recipe["show_axes"]))
            if "show_scale_bar" in recipe:
                self.chk_scale_bar.setChecked(bool(recipe["show_scale_bar"]))
            if "show_hbonds" in recipe:
                self.chk_hbonds.setChecked(bool(recipe["show_hbonds"]))
            if "dark_backdrop" in recipe:
                bd_lbl = "Dark" if recipe["dark_backdrop"] else "White"
                self._user_backdrop_choice = bd_lbl
                self.combo_backdrop.setCurrentText(bd_lbl)
            if isinstance(recipe.get("custom_element_colors"), dict):
                self._custom_element_colors = {str(k): str(v) for k, v in recipe["custom_element_colors"].items()}
            if isinstance(recipe.get("resolution"), list) and len(recipe["resolution"]) == 2:
                self._res_w = max(16, int(recipe["resolution"][0]))
                self._res_h = max(16, int(recipe["resolution"][1]))
            if "samples" in recipe:
                self.spin_samples.setValue(max(1, min(512, int(recipe["samples"]))))
        finally:
            for w in widgets:
                w.blockSignals(False)
            if hasattr(self, "_sync_fade_segment_ui"):
                self._sync_fade_segment_ui()
            if hasattr(self, "combo_bond_color") and hasattr(self, "combo_bonds"):
                self.combo_bond_color.setEnabled(self.combo_bonds.currentText().strip().lower() != "none")
            if hasattr(self, "finish_gallery") and hasattr(self.finish_gallery, "sync_from_picker"):
                self.finish_gallery.sync_from_picker()
            if hasattr(self, "_sync_collapsible_badges"):
                self._sync_collapsible_badges()
        if hasattr(self, "_sync_favorite_toolbar_states"):
            self._sync_favorite_toolbar_states()

        if "dark_backdrop" in recipe:
            self.welcome_widget.set_backdrop_mode(self.backdrop_mode)
            self.viewport.set_backdrop_mode(self.backdrop_mode)
            if hasattr(self, "_sync_compare_backdrop"):
                self._sync_compare_backdrop(self.backdrop_mode)
            self._sync_backdrop_dots()

        if self._structure_cache is not None:
            self._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)
            cam = recipe.get("camera")
            if isinstance(cam, dict) and self._vp_scene is not None:
                q = cam.get("quat")
                if isinstance(q, list) and len(q) == 4:
                    self._vp_scene.quat = tuple(float(v) for v in q)  # type: ignore[assignment]
                if "ortho_scale" in cam:
                    self._vp_scene.ortho_scale = max(0.5, float(cam["ortho_scale"]))
                t = cam.get("target")
                if isinstance(t, list) and len(t) == 3:
                    self._vp_scene.target = np.asarray([float(v) for v in t], dtype=np.float64)
                self._use_interactive_cam = True
                self.viewport.mark_geometry_dirty()
                self.viewport.update()
                self.viewport._overlay.update()
                if hasattr(self, "_sync_camera_left_to_right"):
                    self._sync_camera_left_to_right()
            self._record_history_snapshot()
            if trigger_preview:
                self._request_blender_preview()
        self._flash_status("Applied figure recipe")
