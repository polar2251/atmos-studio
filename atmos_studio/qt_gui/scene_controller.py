"""Scene, viewport, camera, selection, lighting, DoF, and trajectory controller mixin."""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Sequence
import copy
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, ClassVar

import numpy as np
from PySide6.QtCore import QFileSystemWatcher, QPoint, Qt, QTimer
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QApplication,
    QColorDialog,
    QFileDialog,
    QInputDialog,
    QMenu,
    QPushButton,
)

from atmos_studio.cli import package_dir, resolve_style_path
from atmos_studio.convert import parse_type_map, remap_atom_values_by_uid, structure_uids, transform_neutral_dict, uid_index_mapper
from atmos_studio.core.crystallography import normalize_lattice_planes
from atmos_studio.core.color_by import (
    available_color_by_columns,
    color_by_values,
    ColorByResult,
    compute_property_colors,
    DIVERGING_COLORMAPS,
    global_color_by_range,
    normalize_scope,
    resolve_color_by_column,
)
from atmos_studio.core.edit_tools import EDIT_TOOLS, display_indices_for_uids
from atmos_studio.core.frame_store import _ATOMIC_SYMBOLS, _detect_format, FrameStore
from atmos_studio.core.pipeline import evaluate_pipeline_frames, pipeline_from_dicts, pipeline_to_dicts
from atmos_studio.core.playback import PlaybackClock, frame_step, playback_fps
from atmos_studio.core.project import is_project_path
from atmos_studio.core.topology import BondRules
from atmos_studio.core import (
    compute_adsorbate_spotlight_alphas,
    compute_atom_alphas,
    compute_depth_fade_alphas,
    compute_selection_measurement,
    DEFAULT_ISO_ALPHA,
    DEFAULT_ISO_NEG_COLOR,
    DEFAULT_ISO_POS_COLOR,
    DEFAULT_MAGMOM_COLOR,
    DEFAULT_VECTOR_COLOR,
    encode_isosurface_mesh_payload,
    extract_input_path,
    extract_isosurfaces_from_grid,
    find_neighbor_atoms,
    format_input_display,
    is_volumetric_file,
    JOURNAL_PRESETS,
    load_volumetric_grid,
    resolve_iso_style_params,
    resolve_vector_field_from_structure,
    SCHEMA_VERSION,
    SchemaValidationError,
    tile_isosurface_meshes,
    validate_style_dict,
    validate_view_dict,
)
from atmos_studio.elements import (
    bake_material_finish_names,
    normalize_atom_style_name,
    resolve_element_color,
    resolve_style_light_sources,
)
from atmos_studio.finishes import (
    DEFAULT_FINISH,
    FINISHES,
    apply_finish_to_material_dict,
    identify_finish_from_material,
    normalize_finish_key,
)
from atmos_studio.qt_gui.gl_viewport import is_headless_qpa, VIEWPORT_TOOLS
from atmos_studio.qt_gui.widgets import DEFAULT_KEY_LIGHT_AZIMUTH, DEFAULT_KEY_LIGHT_ELEVATION
from atmos_studio.viewport3d import (
    atom_label,
    compute_cell_parameters,
    compute_slice_mask,
    find_coordination_polyhedra,
    find_dashed_contacts,
    normalize_annotations_list,
    normalize_overlay_pos,
    preset_to_quat,
    quat_to_axes,
    render_emitter_glow_underlay,
    ViewportScene,
)
import atmos_studio.qt_gui.state_history as _state_history
from atmos_studio.qt_gui.state_history import _deep_merge_dict
from atmos_studio.qt_gui.ui_builders import _DEV_SAMPLE_PRESETS, _DEV_SAMPLE_SPECS, _LEGACY_SAMPLE_SPECS


def _win_attr(name: str, default: Any) -> Any:
    """Resolve *name* from ``atmos_studio.qt_gui.window`` at call time for mock.patch compatibility."""
    win_mod = sys.modules.get("atmos_studio.qt_gui.window")
    if win_mod is not None and hasattr(win_mod, name):
        return getattr(win_mod, name)
    return default


def _lammps_sym_type_map(type_map_txt: str | None) -> dict[int, str] | None:
    if not type_map_txt:
        return None
    z_map = parse_type_map(type_map_txt)
    if not z_map:
        return None
    return {
        int(tid): (_ATOMIC_SYMBOLS[int(z)] if 1 <= int(z) < len(_ATOMIC_SYMBOLS) else "X")
        for tid, z in z_map.items()
    }


class _LazyFrameSequence(Sequence):
    """Lazy frame view over a ``FrameStore`` applying wrap/boundary/pipeline on demand."""

    def __init__(
        self,
        store: FrameStore,
        *,
        replicate: tuple[float, float, float] = (1, 1, 1),
        boundary: Any = None,
        wrap: bool = True,
        pipeline_steps: list[Any] | None = None,
        bond_rules: Any = None,
        disabled_layers: frozenset[str] = frozenset(),
        cache_size: int = 16,
    ) -> None:
        self.store = store
        self.replicate = replicate
        self.boundary = boundary
        self.wrap = bool(wrap)
        self.pipeline_steps = list(pipeline_steps or ())
        self.bond_rules = bond_rules
        self.disabled_layers = disabled_layers
        self._cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._cache_size = max(2, int(cache_size))
        self._lock = threading.Lock()
        self.first_diagnostics: dict[str, str] = {}

    def __len__(self) -> int:
        return len(self.store)

    def frame_summary(self, index: int) -> Any:
        return self.store.frame_summary(index)

    def all_frame_summaries(self) -> list[Any]:
        return self.store.all_frame_summaries()

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        n = len(self.store)
        if index < 0:
            index += n
        if not (0 <= index < n):
            raise IndexError(f"Frame index {index} out of range")
        with self._lock:
            cached = self._cache.get(index)
            if cached is not None:
                self._cache.move_to_end(index)
                return cached
        unit = self.store[index]
        if self.pipeline_steps:
            frames_out, diag = evaluate_pipeline_frames(
                [unit],
                self.pipeline_steps,
                replicate=self.replicate,
                boundary=self.boundary,
                wrap=self.wrap,
                unwrap=False,
                bond_rules=self.bond_rules,
                disabled_layers=self.disabled_layers,
            )
            if index == 0 and not self.first_diagnostics:
                self.first_diagnostics = dict(diag)
            res = frames_out[0]
        else:
            res = transform_neutral_dict(
                unit,
                replicate=self.replicate,
                wrap=self.wrap,
                strict_nonperiodic_replicate=False,
                boundary=self.boundary,
                unwrap=False,
            )
        with self._lock:
            self._cache[index] = res
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return res


class SceneControllerMixin:
    """Structure inspection, viewport scene building, camera, selection, lighting, DoF, and trajectory mixin."""

    @property
    def _frames(self) -> Any:
        return getattr(self, "_trajectory_frames", [])

    def _ensure_bridge_watcher(self) -> None:
        """Watch ``~/.atmos/bridge/`` with debounce + Windows atomic-replace re-arming."""
        from atmos_studio.core.spatial import bridge_dir, bridge_file_path, doc_id_for_path

        bdir = bridge_dir()
        try:
            bdir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return
        watcher = self.__dict__.get("_bridge_watcher")
        if watcher is None:
            watcher = QFileSystemWatcher(self)
            watcher.directoryChanged.connect(self._on_bridge_fs_event)
            watcher.fileChanged.connect(self._on_bridge_fs_event)
            self.__dict__["_bridge_watcher"] = watcher
        timer = self.__dict__.get("_bridge_watch_timer")
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(45)
            timer.timeout.connect(self._reload_bridge_state)
            self.__dict__["_bridge_watch_timer"] = timer
        dir_str = str(bdir)
        if dir_str not in watcher.directories():
            watcher.addPath(dir_str)
        target = self._active_bridge_target_path()
        if target is not None:
            try:
                bfile = bridge_file_path(doc_id_for_path(target), root=bdir)
                if bfile.is_file() and str(bfile) not in watcher.files():
                    watcher.addPath(str(bfile))
            except (OSError, ValueError):
                pass

    def _active_bridge_target_path(self) -> Path | None:
        proj = getattr(self, "_project_path", None)
        if proj is not None:
            return Path(proj)
        raw = extract_input_path(self.entry_input.text()) if hasattr(self, "entry_input") else ""
        if not raw:
            return None
        return Path(raw).expanduser().resolve()

    def _on_bridge_fs_event(self, _changed_path: str = "") -> None:
        if getattr(self, "_closing", False):
            return
        self._ensure_bridge_watcher()
        timer = self.__dict__.get("_bridge_watch_timer")
        if timer is not None:
            timer.start()

    def _reload_bridge_state(self) -> None:
        if getattr(self, "_closing", False) or self._structure_cache is None:
            return
        if self.__dict__.get("_bridge_writing", False):
            return
        pub_timer = getattr(self, "_bridge_timer", None)
        if pub_timer is not None and pub_timer.isActive():
            return
        from atmos_studio.core.spatial import bridge_dir, load_bridge_v2_state

        self._ensure_bridge_watcher()
        target = self._active_bridge_target_path()
        if target is None:
            return
        state, err = load_bridge_v2_state(target, root=bridge_dir())
        if err or not isinstance(state, dict):
            return
        fp = state.get("fingerprint")
        n_disp = len(self._structure_cache.get("symbols") or ())
        unit = getattr(getattr(self, "doc", None), "unit_structure", None)
        n_unit = len(unit.get("symbols") or ()) if isinstance(unit, dict) else n_disp
        if isinstance(fp, dict) and "n_atoms" in fp:
            try:
                fp_n = int(fp["n_atoms"])
                if fp_n not in (n_disp, n_unit):
                    return
            except (TypeError, ValueError):
                return
        raw_sel = [int(i) for i in (state.get("selected_indices") or ()) if 0 <= int(i) < n_disp]
        f_idx = int(state.get("frame_index") or 0)
        sig = (round(float(state.get("updated_at") or 0.0), 6), tuple(raw_sel), f_idx)
        if sig in (self.__dict__.get("_last_bridge_applied_sig"), self.__dict__.get("_last_bridge_own_sig")):
            return
        self.__dict__["_last_bridge_applied_sig"] = sig

        frames = getattr(self, "_trajectory_frames", None) or []
        self.__dict__["_bridge_applying_external"] = True
        try:
            if len(frames) > 1 and 0 <= f_idx < len(frames) and f_idx != int(getattr(self, "_trajectory_index", 0)):
                self.slider_frame.setValue(f_idx)
            if set(raw_sel) != set(self._selected_atoms):
                self._selected_atoms = set(raw_sel)
                self._selection_order = list(raw_sel)
                self._sync_selection_and_alphas(trigger_blender=False, sync_list=True)
        finally:
            self.__dict__["_bridge_applying_external"] = False

    def _current_finish_key(self) -> str:
        """Canonical key of the scene-wide finish picked in the Finish Gallery (``studio`` if unknown)."""
        return normalize_finish_key(self.combo_texture.currentText()) or DEFAULT_FINISH

    def _select_finish(self, name: str, *, emit: bool = True) -> bool:
        """Pick a finish by key, label, or title; ``False`` when ``name`` is not a known finish."""
        idx = self.combo_texture.findText(str(name or ""))
        if idx < 0:
            return False
        if not emit:
            self.combo_texture.blockSignals(True)
        try:
            self.combo_texture.setCurrentIndex(idx)
        finally:
            if not emit:
                self.combo_texture.blockSignals(False)
        if hasattr(self, "finish_gallery"):
            self.finish_gallery.sync_from_picker()
        return True

    def _select_style_value(self, style_val: str) -> None:
        val = str(style_val or "").strip()
        if not val:
            return
        self.combo_style.blockSignals(True)
        try:
            if self.combo_style.findText(val) < 0:
                self.combo_style.addItem(val)
            self.combo_style.setCurrentText(val)
        finally:
            self.combo_style.blockSignals(False)

    def _on_style_combo_changed(self, *_args: Any) -> None:
        self._ai_style_overrides.clear()
        raw_st = self._resolve_raw_style_dict()
        syms = self._structure_cache.get("symbols", []) if self._structure_cache else []
        sl = self._structure_cache.get("site_labels") if self._structure_cache else None
        self._apply_loaded_style_state(raw_st, syms=syms, site_labels=sl, is_explicit_style=True)
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        if hasattr(self, "_sync_collapsible_badges"):
            self._sync_collapsible_badges()

    def _resolve_raw_style_dict(self) -> dict[str, Any]:
        try:
            sp = _win_attr("resolve_style_path", resolve_style_path)(self.combo_style.currentText().strip() or "default")
        except (OSError, ValueError):
            return {}
        if not sp.is_file():
            return {}
        mtime_ns = int(sp.stat().st_mtime_ns)
        ck = (str(sp), mtime_ns)
        base_data = self._style_file_cache.get(ck)
        if base_data is None:
            try:
                raw_data = json.loads(sp.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise SchemaValidationError(str(sp), f"Invalid JSON syntax: {exc}") from exc
            base_data = validate_style_dict(raw_data)
            self._style_file_cache[ck] = base_data
        return copy.deepcopy(base_data)

    def _apply_loaded_style_state(
        self,
        style_dict: dict[str, Any],
        syms: list[str] | None = None,
        site_labels: list[str] | None = None,
        is_explicit_style: bool = False,
    ) -> None:
        """Synchronize GUI controls (polyhedra, lights, cell, bonds, background, samples) from ``style_dict``."""
        if not isinstance(style_dict, dict):
            return
        baked_finish = identify_finish_from_material(style_dict.get("material"))
        if baked_finish:
            self._select_finish(baked_finish, emit=False)
        elif is_explicit_style:
            self._select_finish(DEFAULT_FINISH, emit=False)
        poly_cfg = style_dict.get("polyhedra")
        if isinstance(poly_cfg, dict):
            self.chk_polyhedra.blockSignals(True)
            self.chk_polyhedra.setChecked(bool(poly_cfg.get("enabled", False)))
            self.chk_polyhedra.blockSignals(False)
        elif is_explicit_style:
            self.chk_polyhedra.blockSignals(True)
            self.chk_polyhedra.setChecked(False)
            self.chk_polyhedra.blockSignals(False)

        dimers_cfg = style_dict.get("dimers")
        self._loaded_style_had_dimers = isinstance(dimers_cfg, dict)
        if isinstance(dimers_cfg, dict):
            self._apply_dimers_ui_dict(dimers_cfg)
        elif is_explicit_style:
            self._apply_dimers_ui_dict(
                {
                    "enabled": False,
                    "element": "O",
                    "cutoff": 1.65,
                    "bond_order": "auto",
                    "envelope": True,
                    "show_distance": False,
                }
            )

        if isinstance(style_dict.get("cell"), dict):
            self.chk_show_cell.blockSignals(True)
            self.chk_show_cell.setChecked(bool(style_dict["cell"].get("enabled", True)))
            self.chk_show_cell.blockSignals(False)

        if isinstance(style_dict.get("annotations"), list):
            if hasattr(self, "_unpin_all_probes"):
                self._unpin_all_probes()
            self._annotations = [dict(a) for a in style_dict["annotations"] if isinstance(a, dict)]

        # Planes are scene content like annotations: a style that lists them replaces the current
        # set, a style without the key keeps it (a new structure already starts with none).
        if isinstance(style_dict.get("lattice_planes"), list):
            try:
                self._lattice_planes = normalize_lattice_planes(style_dict["lattice_planes"])
            except ValueError as exc:
                self._lattice_planes = []
                self._flash_status(f"Ignored invalid style lattice_planes: {exc}", 4200)

        if is_explicit_style or isinstance(style_dict.get("polyhedra"), dict) or isinstance(style_dict.get("light_sources"), list):
            explicit_rmode = str((style_dict.get("elements") or {}).get("radius_mode", "") or "").strip().lower()
            self.combo_atom_style.blockSignals(True)
            self.combo_atom_style.setCurrentText("Van der Waals" if explicit_rmode == "vdw" else "Ball and Stick")
            self.combo_atom_style.blockSignals(False)
            bonds_cfg = style_dict.get("bonds", {}) if isinstance(style_dict.get("bonds"), dict) else {}
            b_enabled = bool(bonds_cfg.get("enabled", True)) and str(bonds_cfg.get("mode", "table")).lower() != "none"
            self.combo_bonds.blockSignals(True)
            self.combo_bonds.setCurrentText("style" if b_enabled else "none")
            self.combo_bonds.blockSignals(False)
            self.combo_bond_color.blockSignals(True)
            self.combo_bond_color.setCurrentText("style")
            self.combo_bond_color.blockSignals(False)
            self.slider_scale.blockSignals(True)
            self.slider_scale.setValue(100)
            self.lbl_scale.setText("1.00×")
            self.slider_scale.blockSignals(False)

        ren_cfg = style_dict.get("render", {}) if isinstance(style_dict.get("render"), dict) else {}
        if "samples" in ren_cfg and ren_cfg["samples"] is not None:
            self.spin_samples.blockSignals(True)
            try:
                self.spin_samples.setValue(max(1, min(512, int(ren_cfg["samples"]))))
            except (ValueError, TypeError, OverflowError):
                pass
            finally:
                self.spin_samples.blockSignals(False)

        # Preserve the user's chosen viewport backdrop (Dark by default) instead of
        # letting a companion .style.json render.background hijack the live canvas.
        pref = self._user_backdrop_choice or "Dark"
        if self.combo_backdrop.findText(pref) < 0:
            pref = "Dark"
        self.combo_backdrop.blockSignals(True)
        self.combo_backdrop.setCurrentText(pref)
        self.combo_backdrop.blockSignals(False)
        mode = self.backdrop_mode
        self.welcome_widget.set_backdrop_mode(mode)
        self.viewport.set_backdrop_mode(mode)

        ov_cfg = style_dict.get("overlays")
        if isinstance(ov_cfg, dict):
            ov_pairs: list[tuple[str, Any]] = [
                ("axes", self.chk_show_axes),
                ("show_axes", self.chk_show_axes),
                ("scale_bar", self.chk_scale_bar),
                ("show_scale_bar", self.chk_scale_bar),
                ("labels", self.chk_labels),
                ("show_labels", self.chk_labels),
            ]
            if hasattr(self, "chk_show_legend"):
                ov_pairs.extend([("legend", self.chk_show_legend), ("show_legend", self.chk_show_legend)])
            if hasattr(self, "chk_depth_fog"):
                ov_pairs.append(("depth_fog", self.chk_depth_fog))
            for key, chk in ov_pairs:
                if key in ov_cfg:
                    chk.blockSignals(True)
                    chk.setChecked(bool(ov_cfg[key]))
                    chk.blockSignals(False)
        if (
            hasattr(self, "chk_depth_fog")
            and "depth_fog" in ren_cfg
            and not (isinstance(ov_cfg, dict) and "depth_fog" in ov_cfg)
        ):
            self.chk_depth_fog.blockSignals(True)
            self.chk_depth_fog.setChecked(bool(ren_cfg["depth_fog"]))
            self.chk_depth_fog.blockSignals(False)

        if syms:
            resolved_lights = resolve_style_light_sources(
                symbols=syms,
                style=style_dict,
                existing_lights=None,
                site_labels=site_labels,
            )
            if resolved_lights:
                self._style_light_entries = list(resolved_lights)
                self._light_atom_indices = {int(e["index"]) for e in resolved_lights}
                first_col = str(resolved_lights[0].get("color", ""))
                self._light_custom_color = first_col if all(str(e.get("color", "")) == first_col for e in resolved_lights) else ""
                p_val = max(20, min(300, int(round(float(resolved_lights[0].get("intensity", 1.0)) * 100))))
                h_val = max(0, min(250, int(round(float(resolved_lights[0].get("halo", 1.0)) * 100))))
                self._light_power_fallback = p_val
                self._light_halo_fallback = h_val
                if hasattr(self, "slider_light_power"):
                    self.slider_light_power.blockSignals(True)
                    self.slider_light_power.setValue(p_val)
                    if hasattr(self, "lbl_light_power"):
                        self.lbl_light_power.setText(f"{p_val / 100.0:.1f}×")
                    self.slider_light_power.blockSignals(False)
                if hasattr(self, "slider_light_halo"):
                    self.slider_light_halo.blockSignals(True)
                    self.slider_light_halo.setValue(h_val)
                    if hasattr(self, "lbl_light_halo"):
                        self.lbl_light_halo.setText(f"{h_val}%")
                    self.slider_light_halo.blockSignals(False)
                self._refresh_light_source_ui()
            elif is_explicit_style:
                self._style_light_entries = []
                self._light_atom_indices.clear()
                self._light_custom_color = ""
                self._light_power_fallback = 100
                self._light_halo_fallback = 100
                self._refresh_light_source_ui()

        vec_cfg = style_dict.get("vectors")
        if is_explicit_style:
            self._loaded_style_had_vectors = isinstance(vec_cfg, dict)
        elif isinstance(vec_cfg, dict):
            self._loaded_style_had_vectors = True
        if isinstance(vec_cfg, dict):
            self._apply_vectors_style_dict(vec_cfg, partial=not is_explicit_style)
        elif is_explicit_style:
            self._apply_vectors_style_dict(None, partial=False)

        raw_iso_cfg = style_dict.get("isosurfaces")
        if isinstance(raw_iso_cfg, list):
            iso_specs = [s for s in raw_iso_cfg if isinstance(s, dict)]
            iso_cfg = next(
                (s for s in iso_specs if bool(s.get("enabled", True))),
                iso_specs[0] if iso_specs else None,
            )
        elif isinstance(raw_iso_cfg, dict):
            iso_cfg = raw_iso_cfg
        else:
            iso_cfg = None
        if is_explicit_style:
            self._loaded_style_had_isosurfaces = isinstance(iso_cfg, dict)
        elif isinstance(iso_cfg, dict):
            self._loaded_style_had_isosurfaces = True
        if isinstance(iso_cfg, dict):
            self._apply_isosurfaces_style_dict(iso_cfg, partial=not is_explicit_style)
        elif is_explicit_style:
            self._apply_isosurfaces_style_dict(None, partial=False)

    def _apply_loaded_view_state(self, view_path_str: str) -> None:
        """Sync GUI resolution, DOF controls, and PERSP overlay behavior from a ``view.json`` file."""
        vp_file = Path(view_path_str).expanduser()
        if not vp_file.is_file():
            return
        try:
            raw_vd = json.loads(vp_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SchemaValidationError(str(vp_file), f"Invalid JSON syntax: {exc}") from exc
        vd = validate_view_dict(raw_vd)
        res = vd.get("resolution")
        if isinstance(res, (list, tuple)) and len(res) == 2:
            self._res_w = max(16, int(res[0]))
            self._res_h = max(16, int(res[1]))
        if "dof_enabled" in vd:
            self.chk_dof.blockSignals(True)
            self.chk_dof.setChecked(bool(vd.get("dof_enabled", False)))
            self.chk_dof.blockSignals(False)
        if "dof_focus_offset" in vd:
            try:
                sv = max(-300, min(300, int(round(float(vd["dof_focus_offset"]) * 10.0))))
                self.slider_dof_focus.blockSignals(True)
                self.slider_dof_focus.setValue(sv)
                self.lbl_dof_focus.setText(f"{sv / 10.0:+.1f} Å")
                self.slider_dof_focus.blockSignals(False)
            except (ValueError, TypeError, OverflowError):
                self.slider_dof_focus.blockSignals(False)
        if "dof_aperture" in vd:
            try:
                bv = max(5, min(200, int(round(float(vd["dof_aperture"]) / 0.0012))))
                self.slider_dof_blur.blockSignals(True)
                self.slider_dof_blur.setValue(bv)
                self.lbl_dof_blur.setText(f"{bv}%")
                self.slider_dof_blur.blockSignals(False)
            except (ValueError, TypeError, OverflowError):
                self.slider_dof_blur.blockSignals(False)
        if str(vd.get("camera_type", "ORTHO")).upper() == "PERSP":
            raw_st = self._resolve_raw_style_dict()
            ov = raw_st.get("overlays") if isinstance(raw_st.get("overlays"), dict) else {}
            if "scale_bar" not in ov and "show_scale_bar" not in ov:
                self.chk_scale_bar.blockSignals(True)
                self.chk_scale_bar.setChecked(False)
                self.chk_scale_bar.blockSignals(False)

    def open_path(
        self,
        path_str: str,
        style_override: str | None = None,
        view_override: str | None = None,
    ) -> bool:
        if getattr(self, "_exporting_animation", False):
            self._flash_status("Finish or cancel the active animation export first", 2600)
            return False
        p = Path(extract_input_path(path_str)).expanduser()
        if hasattr(self, "open_project_path") and is_project_path(p):
            return bool(self.open_project_path(p))
        session = self._active_session() if hasattr(self, "_active_session") else None
        if session is not None:
            session.title = ""
        self.entry_input.setText(format_input_display(str(p)))
        if not self.entry_output.text().strip():
            self.entry_output.setText(str(p.with_suffix(".png")))
        is_lammps = p.suffix.lower() in (".lmp", ".data", ".lammps") or "dump" in p.name.lower()
        self.lammps_row_widget.setVisible(bool(is_lammps or self.entry_type_map.text().strip()))

        eff_style = str(style_override).strip() if style_override else ""
        if not eff_style:
            comp_style = p.parent / f"{p.stem}.style.json"
            if comp_style.is_file():
                eff_style = str(comp_style)
        self._pending_style_path = eff_style or None

        eff_view = str(view_override).strip() if view_override else ""
        if not eff_view:
            comp_view = p.parent / f"{p.stem}.view.json"
            if comp_view.is_file():
                eff_view = str(comp_view)
        self._pending_view_path = eff_view if eff_view else ""
        self._pending_dev_preset_actions = None
        self._active_dev_sample_key = ""
        self._refresh_dev_presets_card("")
        prev_loaded = str(getattr(self, "_last_loaded_structure_path", "") or "")
        is_new_file = bool(prev_loaded) and (prev_loaded != str(p))
        self._reset_display_on_next_inspect = is_new_file
        if is_new_file:
            for sp_name, def_v in (
                ("spin_rep_min_x", 0.0),
                ("spin_rep_min_y", 0.0),
                ("spin_rep_min_z", 0.0),
                ("spin_rep_x", 1.0),
                ("spin_rep_y", 1.0),
                ("spin_rep_z", 1.0),
            ):
                sp = getattr(self, sp_name, None)
                if sp is not None:
                    sp.blockSignals(True)
                    sp.setValue(def_v)
                    sp.blockSignals(False)
            if not getattr(self, "_opening_builtin_sample", False):
                self._set_pbc_mode_ui("wrap", trigger_inspect=False)
            # A dragged colorbar position belongs to the previous figure's layout.
            self._colorbar_pos = None
            if hasattr(self, "doc"):
                # Pipeline steps and bond rules describe one structure, like the boundary and probes
                self.doc.clear_pipeline()
                self.doc.set_bond_rules(BondRules())
                self._color_by_cn_cache = None
                self._color_by_range_cache = None
                if hasattr(self, "_sync_bond_rules_ui"):
                    self._sync_bond_rules_ui()
        if hasattr(self, "doc"):
            self.doc.disabled_layers.clear()
        if hasattr(self, "_project_restore_for"):
            restore = self._project_restore_for(p)
            if restore is not None:
                self._apply_project_expansion(restore)
        # An explicit open re-reads the source: the next inspect resets the L0 unit frame and the edit journal
        self._edit_source_fresh = True
        self._schedule_inspect()
        return True

    _PIPELINE_ACTIONS = frozenset(
        {
            "add_pipeline_step",
            "remove_pipeline_step",
            "toggle_pipeline_step",
            "update_pipeline_step",
            "move_pipeline_step",
            "clear_pipeline",
            "set_pipeline",
        }
    )

    _EDIT_LAYER_ACTIONS = frozenset(
        {
            "toggle_edit_layer",
            "move_edit_layer",
            "remove_edit_layer",
            "flatten_edit_layers",
            "set_layer_enabled",
            "merge_layer_into",
            "remove_layer_items",
        }
    )

    def apply_pipeline_action(self, action: str, /, **kwargs: Any) -> Any:
        """Apply an L1/L2 pipeline action through ``self.doc`` and re-evaluate."""
        if action in self._EDIT_LAYER_ACTIONS:
            if action not in ("set_layer_enabled", "merge_layer_into", "remove_layer_items"):
                reason = self._edit_block_reason() if hasattr(self, "_edit_block_reason") else ""
                if reason:
                    if hasattr(self, "_flash_status"):
                        self._flash_status(reason, 3200)
                    return None
            try:
                result = self.doc.dispatch(action, **kwargs)
            except ValueError as exc:
                if hasattr(self, "_flash_status"):
                    self._flash_status(str(exc), 3200)
                return None
            if self._structure_cache is not None:
                if self.doc.edit_journal or action in ("toggle_edit_layer", "move_edit_layer", "remove_edit_layer", "set_layer_enabled", "merge_layer_into", "remove_layer_items"):
                    if hasattr(self, "_refresh_after_edit") and self.doc.base_unit_structure is not None and self.doc.n_frames <= 1:
                        self._refresh_after_edit()
                    else:
                        self._schedule_inspect()
            return result
        if action not in self._PIPELINE_ACTIONS:
            raise ValueError(f"Not a pipeline action: {action!r}")
        before = pipeline_to_dicts(self.doc.pipeline)
        result = self.doc.dispatch(action, **kwargs)
        changed = pipeline_to_dicts(self.doc.pipeline) != before
        if changed and self._structure_cache is not None:
            self._schedule_inspect()
        elif changed:
            for step in self.doc.pipeline:
                if step.enabled and step.kind in ("compute", "select"):
                    self._offer_pipeline_output(step.kind, str(step.params["name"]))
        return result

    def _offer_pipeline_output(self, kind: str, name: str) -> None:
        """List a step's output before re-evaluation: compute → Color by column, select → ``@name`` scope."""
        if kind == "compute":
            combo = getattr(self, "combo_color_by", None)
            if combo is not None and combo.findData(name) < 0:
                prev = combo.blockSignals(True)
                combo.addItem(self._COLOR_BY_LABELS.get(name, name), name)
                combo.blockSignals(prev)
        elif kind == "select":
            combo = getattr(self, "combo_color_by_scope", None)
            scope = f"@{name}"
            if combo is not None and self._find_scope_index(combo, scope) < 0:
                prev = combo.blockSignals(True)
                combo.addItem(scope)
                combo.blockSignals(prev)

    def _lattice_plane_meshes_for_display(self) -> list[dict[str, Any]] | None:
        """World-space (hkl) plane polygons from loaded style/project ``lattice_planes``."""
        planes = getattr(self, "_lattice_planes", None)
        if not planes or self._structure_cache is None:
            return None
        from atmos_studio.viewport3d import build_lattice_plane_meshes

        unit = getattr(self.doc, "unit_structure", None) if hasattr(self, "doc") else None
        if not (isinstance(unit, dict) and unit.get("has_cell") and unit.get("cell") is not None):
            u_frames = getattr(self, "_unit_trajectory_frames", None)
            t_idx = int(getattr(self, "_trajectory_index", 0))
            if u_frames and 0 <= t_idx < len(u_frames):
                cand = u_frames[t_idx]
                if isinstance(cand, dict) and cand.get("has_cell") and cand.get("cell") is not None:
                    unit = cand
        src = unit if isinstance(unit, dict) and unit.get("has_cell") and unit.get("cell") is not None else self._structure_cache
        if not isinstance(src, dict) or not src.get("has_cell") or src.get("cell") is None:
            return []
        cell = np.asarray(src["cell"], dtype=np.float64)
        if cell.shape != (3, 3) or abs(float(np.linalg.det(cell))) < 1e-9:
            return []
        origin = np.asarray(self._structure_cache.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64)
        rep, bnd = self._current_boundary_and_replicate()
        box = bnd if bnd is not None else (0.0, float(rep[0]), 0.0, float(rep[1]), 0.0, float(rep[2]))
        try:
            return build_lattice_plane_meshes(planes, cell, origin=origin, boundary=box)
        except ValueError:
            return []

    def _apply_sample_preset(self, actions: list[dict[str, Any]]) -> None:
        """Apply built-in showcase display/camera/DOF presets without an embedded LLM controller."""
        if not actions or self._structure_cache is None:
            return
        from atmos_studio.elements import normalize_atom_style_name

        rebuilt_needed = False
        want_spotlight = False
        cam_preset: str | None = None
        cam_zoom: float | None = None
        for act in actions:
            if not isinstance(act, dict):
                continue
            kind = str(act.get("action") or "").strip().lower()
            if kind == "set_display":
                elems = act.get("elements")
                if isinstance(elems, list) and elems and act.get("atom_style"):
                    target_els = {str(e) for e in elems}
                    st_val = normalize_atom_style_name(str(act["atom_style"]))
                    for idx, sym in enumerate(self._structure_cache.get("symbols") or []):
                        if str(sym) in target_els:
                            self._custom_atom_styles[idx] = st_val
                    rebuilt_needed = True
                    continue
                for key, widget_attr in (
                    ("atom_style", "combo_atom_style"),
                    ("bonds", "combo_bonds"),
                    ("bond_color", "combo_bond_color"),
                    ("texture", "combo_texture"),
                    ("palette", "combo_palette"),
                    ("slice_mode", "combo_slice_mode"),
                    ("vectors", "combo_vectors"),
                ):
                    if key in act and hasattr(self, widget_attr):
                        w = getattr(self, widget_attr)
                        w.blockSignals(True)
                        w.setCurrentText(str(act[key]))
                        w.blockSignals(False)
                        rebuilt_needed = True
                for key, widget_attr in (
                    ("show_atoms", "chk_show_atoms"),
                    ("show_cell", "chk_show_cell"),
                    ("show_cell_vectors", "chk_cell_vectors"),
                    ("show_hbonds", "chk_hbonds"),
                    ("show_polyhedra", "chk_polyhedra"),
                    ("show_labels", "chk_labels"),
                    ("show_legend", "chk_show_legend"),
                    ("depth_fog", "chk_depth_fog"),
                    ("z_depth_fade", "chk_z_depth_fade"),
                ):
                    if key in act and hasattr(self, widget_attr):
                        w = getattr(self, widget_attr)
                        w.blockSignals(True)
                        w.setChecked(bool(act[key]))
                        w.blockSignals(False)
                        rebuilt_needed = True
                if "z_colormap" in act and hasattr(self, "_set_color_by_state"):
                    zc = str(act.get("z_colormap") or "").strip().lower()
                    if zc in ("", "none"):
                        self._set_color_by_state(dict(self._COLOR_BY_DEFAULT_STATE))
                    else:
                        self._set_color_by_state({**self._COLOR_BY_DEFAULT_STATE, "column": "z", "cmap": zc})
                    rebuilt_needed = True
                if "slice_depth" in act and hasattr(self, "slider_slice_depth"):
                    self.slider_slice_depth.blockSignals(True)
                    self.slider_slice_depth.setValue(int(round(float(act["slice_depth"]) * 100.0)))
                    self.slider_slice_depth.blockSignals(False)
                    rebuilt_needed = True
                if "poly_alpha" in act and hasattr(self, "slider_poly_alpha"):
                    self.slider_poly_alpha.blockSignals(True)
                    self.slider_poly_alpha.setValue(int(round(float(act["poly_alpha"]) * 100.0)))
                    self.slider_poly_alpha.blockSignals(False)
                    rebuilt_needed = True
                if "vector_scale" in act and hasattr(self, "slider_vector_scale"):
                    self.slider_vector_scale.blockSignals(True)
                    self.slider_vector_scale.setValue(int(round(float(act["vector_scale"]) * 100.0)))
                    self.slider_vector_scale.blockSignals(False)
                    rebuilt_needed = True
            elif kind == "set_polyhedra":
                if hasattr(self, "chk_polyhedra"):
                    self.chk_polyhedra.blockSignals(True)
                    self.chk_polyhedra.setChecked(bool(act.get("enabled", True)))
                    self.chk_polyhedra.blockSignals(False)
                if "alpha" in act and hasattr(self, "slider_poly_alpha"):
                    self.slider_poly_alpha.blockSignals(True)
                    self.slider_poly_alpha.setValue(int(round(float(act["alpha"]) * 100.0)))
                    self.slider_poly_alpha.blockSignals(False)
                rebuilt_needed = True
            elif kind == "set_camera":
                if act.get("preset"):
                    cam_preset = str(act["preset"])
                if act.get("zoom") is not None:
                    cam_zoom = float(act["zoom"])
            elif kind == "select_atoms" and str(act.get("mode") or "").lower() == "spotlight":
                want_spotlight = True
            elif kind == "set_dof":
                enabled = bool(act.get("enabled", False))
                if hasattr(self, "chk_dof"):
                    self.chk_dof.blockSignals(True)
                    self.chk_dof.setChecked(enabled)
                    self.chk_dof.blockSignals(False)
                if enabled and act.get("blur") is not None and hasattr(self, "slider_dof_blur"):
                    if self._vp_scene is not None and act.get("fstop") is None:
                        self._vp_scene.dof_fstop = None
                    self.slider_dof_blur.blockSignals(True)
                    self.slider_dof_blur.setValue(int(round(float(act["blur"]) * 100.0)))
                    self.slider_dof_blur.blockSignals(False)
                focus_els = act.get("focus_elements")
                if enabled and isinstance(focus_els, list) and focus_els:
                    wanted = {str(e) for e in focus_els}
                    self._dof_focus_atoms = {
                        i for i, sym in enumerate(self._structure_cache.get("symbols") or []) if str(sym) in wanted
                    }
                elif not enabled:
                    self._dof_focus_atoms.clear()
                rebuilt_needed = True
        if rebuilt_needed:
            self._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)
        if want_spotlight and self._structure_cache is not None:
            syms_sp = self._structure_cache.get("symbols", [])
            pos_sp = self._structure_cache.get("positions", [])
            focal, alphas = compute_adsorbate_spotlight_alphas(syms_sp, pos_sp, focal_indices=self._selected_atoms or None)
            self._selected_atoms = set(focal)
            self._selection_order = sorted(focal)
            self._sync_selection_and_alphas(trigger_blender=False, alphas_override=alphas)
        if cam_preset:
            self._view_preset_value = cam_preset
            self._view_file_value = ""
            self._use_interactive_cam = False
            if self._vp_scene is not None:
                self._apply_view_to_viewport(self._vp_scene)
                self._sync_dof_state(trigger_blender=False, clear_preview=True, redraw=False)
                self.viewport.clear_blender_preview()
                self.viewport.mark_geometry_dirty()
                self.viewport.update()
        if cam_zoom is not None and self._vp_scene is not None and cam_zoom > 0:
            self._vp_scene.ortho_scale = float(self._vp_scene.ortho_scale) / cam_zoom
            self._use_interactive_cam = True
            self.viewport.update()
        self._sync_collapsible_badges()
        self._history.clear()
        self._record_history_snapshot()
        if (
            not bool(getattr(self, "_edit_refresh_suppress_preview", False))
            and hasattr(self, "chk_auto_preview")
            and self.chk_auto_preview.isChecked()
        ):
            self._request_blender_preview()

    def load_builtin_sample(self, sample_key: str, *, apply_preset: bool = False) -> bool:
        """Load one of the built-in showcase structures cleanly from the Dev examples tab or Agent."""
        if not self._resolve_unsaved_edits("load a sample"):
            return False
        rel_map = {k: rel for k, _lbl, rel, _tip in (*_DEV_SAMPLE_SPECS, *_LEGACY_SAMPLE_SPECS) if rel}
        rel = rel_map.get(sample_key, "")
        target: Path | None = None
        if rel:
            cand_paths: list[Path] = []
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                cand_paths.append(Path(meipass) / "examples" / rel)
            exe_dir = Path(sys.executable).resolve().parent
            cand_paths.extend([
                exe_dir / "_internal" / "examples" / rel,
                exe_dir / "examples" / rel,
                _win_attr("package_dir", package_dir)().parent / "examples" / rel,
                Path.cwd() / "examples" / rel,
            ])
            target = next((p for p in cand_paths if p.is_file()), None)
        if target is None:
            fallback = {
                "cu_bulk": {
                    "symbols": ["Cu"] * 4,
                    "positions": [[0.0, 0.0, 0.0], [0.0, 1.8075, 1.8075], [1.8075, 0.0, 1.8075], [1.8075, 1.8075, 0.0]],
                    "cell": [[3.615, 0.0, 0.0], [0.0, 3.615, 0.0], [0.0, 0.0, 3.615]],
                    "pbc": [True, True, True],
                    "has_cell": True,
                    "origin": [0.0, 0.0, 0.0],
                },
                "water_box": {
                    "symbols": ["O", "H", "H"],
                    "positions": [[3.0, 3.0, 3.0], [3.757, 3.586, 3.0], [2.243, 3.586, 3.0]],
                    "cell": [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
                    "pbc": [True, True, True],
                    "has_cell": True,
                    "origin": [0.0, 0.0, 0.0],
                },
                "co_pt111": {
                    "symbols": ["Pt"] * 9 + ["C", "O"],
                    "positions": [
                        [0.0, 0.0, 0.0], [2.77, 0.0, 0.0], [5.54, 0.0, 0.0],
                        [1.385, 2.399, 0.0], [4.155, 2.399, 0.0], [6.925, 2.399, 0.0],
                        [2.77, 4.798, 0.0], [5.54, 4.798, 0.0], [8.31, 4.798, 0.0],
                        [4.155, 2.399, 1.85], [4.155, 2.399, 3.00],
                    ],
                    "cell": [[8.31, 0.0, 0.0], [4.155, 7.197, 0.0], [0.0, 0.0, 16.0]],
                    "pbc": [True, True, False],
                    "has_cell": True,
                    "origin": [0.0, 0.0, 0.0],
                },
                "fe_forces_mag": {
                    "symbols": ["Fe", "O", "O", "O", "O", "O", "O"],
                    "positions": [
                        [4.0, 4.0, 4.0],
                        [5.95, 4.0, 4.0], [2.05, 4.0, 4.0],
                        [4.0, 5.95, 4.0], [4.0, 2.05, 4.0],
                        [4.0, 4.0, 5.95], [4.0, 4.0, 2.05],
                    ],
                    "cell": [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
                    "pbc": [True, True, True],
                    "has_cell": True,
                    "origin": [0.0, 0.0, 0.0],
                    "forces": [
                        [0.0, 0.0, 0.4],
                        [1.2, 0.0, 0.15], [-1.2, 0.0, 0.15],
                        [0.0, 1.2, 0.15], [0.0, -1.2, 0.15],
                        [0.0, 0.0, 1.35], [0.0, 0.0, -1.05],
                    ],
                    "magmoms": [
                        [0.0, 0.0, 3.2],
                        [0.0, 0.0, -0.35], [0.0, 0.0, -0.35],
                        [0.0, 0.0, -0.35], [0.0, 0.0, -0.35],
                        [0.0, 0.0, 0.45], [0.0, 0.0, -0.45],
                    ],
                },
            }
            if sample_key not in fallback:
                self.lbl_status.setText(f"Sample file not found: {rel or sample_key}")
                return False
            out_json = Path(self._preview_tmp_dir.name) / f"sample_{sample_key}.json"
            out_json.write_text(json.dumps(fallback[sample_key]), encoding="utf-8")
            target = out_json

        for sp_name, def_v in (
            ("spin_rep_min_x", 0.0),
            ("spin_rep_min_y", 0.0),
            ("spin_rep_min_z", 0.0),
            ("spin_rep_x", 1.0),
            ("spin_rep_y", 1.0),
            ("spin_rep_z", 1.0),
        ):
            sp = getattr(self, sp_name, None)
            if sp is not None:
                sp.blockSignals(True)
                sp.setValue(def_v)
                sp.blockSignals(False)
        self._set_pbc_mode_ui("raw", trigger_inspect=False)

        self.entry_output.setText(str(target.with_suffix(".png")))
        self._opening_builtin_sample = True
        try:
            self.open_path(str(target))
        finally:
            self._opening_builtin_sample = False
        self._reset_display_on_next_inspect = True
        if apply_preset:
            preset_entry = _DEV_SAMPLE_PRESETS.get(sample_key)
            if preset_entry and isinstance(preset_entry.get("actions"), list):
                self._pending_dev_preset_actions = copy.deepcopy(preset_entry["actions"])
            self._active_dev_sample_key = sample_key
            self._refresh_dev_presets_card(sample_key)
        self.lbl_status.setText(f"Loading built-in sample: {target.name}")
        return True

    def _on_input_entered(self) -> None:
        raw = extract_input_path(self.entry_input.text())
        if raw:
            self.open_path_checked(raw)

    def _browse_input(self) -> None:
        path, _ = _win_attr("QFileDialog", QFileDialog).getOpenFileName(
            self,
            "Select Atomic Structure",
            "",
            "Structure files (*.cif *.vasp *.xyz *.extxyz *.data *.lmp *.json *.cube *.cub POSCAR CONTCAR CHGCAR* AECCAR* LOCPOT* ELFCAR*);;"
            "ATMOS projects (*.atmos.json);;All files (*.*)",
        )
        if path:
            from atmos_studio.core.project import is_project_path

            if not self._resolve_unsaved_edits("open another file"):
                return
            if not is_project_path(path):
                self.entry_output.setText(str(Path(path).with_suffix(".png")))
            self.open_path(path)

    def _export_structure_context(self) -> dict[str, Any]:
        """Describe the loaded structure for the Export Structure dialog (source, frame, defaults)."""
        from atmos_studio.convert import _source_supports_reread, default_lammps_specorder

        raw = extract_input_path(self.entry_input.text()) if hasattr(self, "entry_input") else ""
        src = Path(raw).expanduser() if raw else None
        frames = getattr(self, "_trajectory_frames", None) or []
        n_frames = len(frames)
        if n_frames > 1:
            frame_idx = max(0, min(n_frames - 1, int(getattr(self, "_trajectory_index", 0))))
        else:
            frame_idx = 0
        sc = self._structure_cache or {}
        syms = [str(s) for s in sc.get("symbols", [])]
        gs_raw = sc.get("ghost_start_index")
        if gs_raw is not None and 0 < int(gs_raw) <= len(syms):
            syms = syms[: int(gs_raw)]
        doc = getattr(self, "doc", None)
        n_edits = len(doc.edit_journal) if doc is not None else 0
        edited = bool(n_edits) and n_frames <= 1 and doc.unit_structure is not None
        unit_atoms = len(doc.unit_structure.get("symbols", []) or []) if edited else 0
        stem = src.stem if (src is not None and src.suffix) else (src.name if src is not None else "structure")
        if edited:
            stem = f"{stem}_edited"
        elif n_frames > 1:
            stem = f"{stem}_f{frame_idx + 1}"
        else:
            stem = f"{stem}_export"
        last_dir = str(getattr(self, "_last_export_dir", "") or "")
        if last_dir and Path(last_dir).is_dir():
            out_dir = Path(last_dir)
        elif src is not None and src.parent.is_dir() and package_dir().resolve() not in src.resolve().parents:
            out_dir = src.parent
        else:
            out_dir = Path.home()
        spec_syms = (
            [str(s) for s in (doc.unit_structure.get("symbols", []) or [])]
            if edited and doc is not None and doc.unit_structure is not None
            else syms
        )
        default_spec = default_lammps_specorder(spec_syms)
        type_map_txt = (
            (self.entry_type_map.text().strip() or None) if hasattr(self, "entry_type_map") else None
        )
        if type_map_txt:
            try:
                from ase.data import chemical_symbols
                from atmos_studio.convert import parse_type_map

                z_map = parse_type_map(type_map_txt)
                if z_map:
                    mapped = [chemical_symbols[z_map[t]] for t in sorted(z_map)]
                    if all(s in mapped for s in default_spec):
                        default_spec = mapped
            except (ValueError, TypeError, KeyError, IndexError):
                pass
        return {
            "source_path": str(src) if src is not None else "",
            "source_name": src.name if src is not None else "",
            "can_reread": _source_supports_reread(src),
            "edited": edited,
            "n_edits": n_edits if edited else 0,
            "unit_atom_count": unit_atoms,
            "frame_index": frame_idx,
            "n_frames": max(1, n_frames),
            "atom_count": len(syms),
            "specorder": default_spec,
            "stem": stem,
            "default_path": str(out_dir / f"{stem}.vasp"),
        }

    def export_structure(
        self,
        out_path: str | Path,
        *,
        fmt: str | None = None,
        scope: str = "source_frame",
        direct: bool = True,
        specorder: list[str] | None = None,
    ) -> dict[str, Any]:
        """Export the current frame (``source_frame``) or the displayed structure (``displayed``).

        Once the structure carries L1 edits (a cleaved slab tab always does), the ``source_frame``
        choice writes the edited unit cell (``scope="unit"``) from memory instead of re-reading the
        unedited file; per-atom ``fixed_axes`` become POSCAR Selective dynamics.
        """
        from atmos_studio.convert import export_structure_file

        if self._structure_cache is None:
            raise ValueError("Load a structure first")
        ctx = self._export_structure_context()
        out_p = Path(out_path).expanduser()
        src_p = Path(ctx["source_path"]) if ctx["source_path"] else None
        if src_p is not None and src_p.exists() and out_p.exists() and out_p.resolve() == src_p.resolve():
            raise ValueError(f"Refusing to overwrite the source file {src_p.name}; choose another name")
        type_map_txt = (
            (self.entry_type_map.text().strip() or None) if hasattr(self, "entry_type_map") else None
        )
        structure = self._structure_cache
        if scope == "source_frame" and ctx["edited"]:
            structure = self.doc.unit_structure
            scope = "unit"
        summary = export_structure_file(
            out_p,
            structure,
            source_path=src_p,
            frame_index=int(ctx["frame_index"]),
            scope=scope,
            fmt=fmt,
            direct=direct,
            specorder=specorder or None,
            type_map=type_map_txt,
        )
        self._last_export_summary = summary
        self._last_export_dir = str(out_p.parent)
        n_warn = len(summary.get("warnings") or [])
        warn_txt = f" · {n_warn} geometry warning{'s' if n_warn != 1 else ''}" if n_warn else ""
        self._flash_status(f"Exported {out_p.name} ({summary['atom_count']} atoms){warn_txt}", 4200)
        return summary

    def _browse_output(self) -> None:
        initial = self.entry_output.text().strip() or "render.png"
        path, selected_filter = _win_attr("QFileDialog", QFileDialog).getSaveFileName(
            self,
            "Save Output PNG",
            initial,
            "PNG - Transparent (*.png);;PNG - Dark Background (*.png);;PNG - White Background (*.png)",
        )
        if path:
            self.entry_output.setText(path)
            flt = str(selected_filter or "").lower()
            if "dark" in flt:
                self.combo_save_bg.setCurrentText("Dark")
            elif "white" in flt:
                self.combo_save_bg.setCurrentText("White")
            elif "transparent" in flt:
                self.combo_save_bg.setCurrentText("Transparent")

    def _on_blender_path_changed(self, text: str = "") -> None:
        self._blender_probe_failed = False
        self._auto_preview_device_resolved = False
        self._sync_blender_status_label(text)

    def _sync_blender_status_label(self, raw_path: str | None = None) -> None:
        txt = str(raw_path if raw_path is not None else (self.entry_blender.text() if hasattr(self, "entry_blender") else "")).strip()
        p = Path(txt).expanduser() if txt else None
        exists = bool(p is not None and p.is_file())
        if (
            exists
            and hasattr(self, "chk_auto_preview")
            and not getattr(self, "_auto_preview_explicit", False)
            and not getattr(self, "_auto_preview_device_resolved", False)
        ):
            devs = _win_attr("detect_blender_devices", _state_history.detect_blender_devices)(str(p))
            has_gpu = any(str(d).upper() != "CPU" for d in (devs or ())) and not is_headless_qpa()
            self._auto_preview_device_resolved = True
            self.chk_auto_preview.blockSignals(True)
            self.chk_auto_preview.setChecked(bool(has_gpu))
            self.chk_auto_preview.blockSignals(False)
        lbl = getattr(self, "lbl_blender_status", None)
        btn = getattr(self, "btn_browse_blender", None)
        if lbl is None:
            return
        if not txt:
            new_status = ""
            lbl.setText("Not configured")
            lbl.setToolTip("Blender executable not set (click Locate... or configure in Settings)")
            if btn is not None:
                btn.setText("Locate...")
        else:
            assert p is not None
            ver_tag = ""
            for part in reversed(p.parts):
                low = part.lower()
                if "blender" in low and any(ch.isdigit() for ch in low):
                    ver_tag = part
                    break
            if exists:
                lbl.setText(f"● {ver_tag or 'Blender'} · Ready")
                new_status = "ok"
            else:
                lbl.setText("Path not found")
                new_status = "warn"
            lbl.setToolTip(str(p))
            if btn is not None:
                btn.setText("Change...")
        if lbl.property("status") != new_status:
            lbl.setProperty("status", new_status)
            lbl.style().unpolish(lbl)
            lbl.style().polish(lbl)

    def _sync_loaded_document_state(self) -> None:
        """Keep top-bar export actions synced with whether a structure is currently loaded."""
        has_doc = self._structure_cache is not None
        busy = bool(getattr(self, "_busy", False))
        if hasattr(self, "btn_render"):
            self.btn_render.setEnabled(has_doc and not busy)
        if hasattr(self, "_act_export_animation"):
            self._act_export_animation.setEnabled(has_doc and not busy)
        if hasattr(self, "btn_studio_render_highres"):
            self.btn_studio_render_highres.setEnabled(has_doc and not busy)
        if hasattr(self, "_render_split_group"):
            want_dis = "false" if has_doc else "true"
            if self._render_split_group.property("disabled_state") != want_dis:
                self._render_split_group.setProperty("disabled_state", want_dis)
                self._render_split_group.style().unpolish(self._render_split_group)
                self._render_split_group.style().polish(self._render_split_group)
                if hasattr(self, "btn_render_menu"):
                    self.btn_render_menu.update()
        if hasattr(self, "btn_copy"):
            self.btn_copy.setEnabled(has_doc)
        if hasattr(self, "btn_reset_scene"):
            self.btn_reset_scene.setEnabled(has_doc)
        if hasattr(self, "_act_reset_scene"):
            self._act_reset_scene.setEnabled(has_doc)
        # UX-1 Welcome gating: switch View tab to calm Start/MCP panel when no structure is loaded
        if hasattr(self, "_view_tab_stack"):
            self._view_tab_stack.setCurrentIndex(0 if has_doc else 1)
        for w in getattr(self, "_view_scene_controls", ()):
            w.setEnabled(has_doc)
        if has_doc and hasattr(self, "combo_bond_color") and hasattr(self, "combo_bonds"):
            self.combo_bond_color.setEnabled(self.combo_bonds.currentText().strip().lower() != "none")
        for attr in (
            "sec_vectors",
            "sec_slicing",
            "sec_visibility_fade",
            "sec_per_atom",
            "sec_key_light",
            "sec_camera_shots",
            "sec_bokeh",
        ):
            w = getattr(self, attr, None)
            if w is not None:
                w.setEnabled(has_doc)
        if not has_doc and hasattr(self, "sec_supercell"):
            self.sec_supercell.set_expanded(False, animate=False)
        if hasattr(self, "_sync_selection_action_states"):
            self._sync_selection_action_states()
        if hasattr(self, "_sync_collapsible_badges"):
            self._sync_collapsible_badges()
        if hasattr(self, "_sync_tool_rail_visibility"):
            self._sync_tool_rail_visibility()
        if hasattr(self, "_sync_data_drawer_visibility"):
            self._sync_data_drawer_visibility()

    def _current_boundary_and_replicate(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float, float, float] | None]:
        """Return ``(replicate, boundary)`` from the Boundary/Supercell spinboxes."""
        mn_x = float(self.spin_rep_min_x.value()) if hasattr(self, "spin_rep_min_x") else 0.0
        mn_y = float(self.spin_rep_min_y.value()) if hasattr(self, "spin_rep_min_y") else 0.0
        mn_z = float(self.spin_rep_min_z.value()) if hasattr(self, "spin_rep_min_z") else 0.0
        mx_x = float(self.spin_rep_x.value()) if hasattr(self, "spin_rep_x") else 1.0
        mx_y = float(self.spin_rep_y.value()) if hasattr(self, "spin_rep_y") else 1.0
        mx_z = float(self.spin_rep_z.value()) if hasattr(self, "spin_rep_z") else 1.0
        if mx_x <= mn_x:
            mx_x = mn_x + 0.05
        if mx_y <= mn_y:
            mx_y = mn_y + 0.05
        if mx_z <= mn_z:
            mx_z = mn_z + 0.05
        if abs(mn_x) <= 1e-6 and abs(mn_y) <= 1e-6 and abs(mn_z) <= 1e-6:
            return ((mx_x, mx_y, mx_z), None)
        return (
            (max(0.05, mx_x - mn_x), max(0.05, mx_y - mn_y), max(0.05, mx_z - mn_z)),
            (mn_x, mx_x, mn_y, mx_y, mn_z, mx_z),
        )

    def _on_boundary_spin_changed(self, _val: float = 0.0) -> None:
        """Keep per-axis min < max while editing fractional boundaries and debounce reload."""
        sender = self.sender() if hasattr(self, "sender") else None
        pairs = (
            (getattr(self, "spin_rep_min_x", None), getattr(self, "spin_rep_x", None)),
            (getattr(self, "spin_rep_min_y", None), getattr(self, "spin_rep_y", None)),
            (getattr(self, "spin_rep_min_z", None), getattr(self, "spin_rep_z", None)),
        )
        for sp_min, sp_max in pairs:
            if sp_min is None or sp_max is None:
                continue
            lo = float(sp_min.value())
            hi = float(sp_max.value())
            if lo >= hi - 1e-4:
                if sender is sp_min:
                    sp_max.blockSignals(True)
                    sp_max.setValue(min(float(sp_max.maximum()), round(lo + 0.1, 2)))
                    sp_max.blockSignals(False)
                else:
                    sp_min.blockSignals(True)
                    sp_min.setValue(max(float(sp_min.minimum()), round(hi - 0.1, 2)))
                    sp_min.blockSignals(False)
        self._inspect_debounce.start()

    def _set_pbc_mode_ui(self, mode: str, *, trigger_inspect: bool = False) -> None:
        """Synchronize ``seg_pbc_mode`` and shadow ``chk_wrap``/``chk_unwrap`` without signal loops."""
        m = str(mode or "wrap").strip().lower()
        if m not in ("raw", "wrap", "unwrap"):
            m = "wrap"
        want_wrap = m == "wrap"
        want_unwrap = m == "unwrap"
        if hasattr(self, "chk_wrap"):
            self.chk_wrap.blockSignals(True)
            self.chk_wrap.setChecked(want_wrap)
            self.chk_wrap.blockSignals(False)
        if hasattr(self, "chk_unwrap"):
            self.chk_unwrap.blockSignals(True)
            self.chk_unwrap.setChecked(want_unwrap)
            self.chk_unwrap.blockSignals(False)
        if hasattr(self, "seg_pbc_mode"):
            self.seg_pbc_mode.blockSignals(True)
            self.seg_pbc_mode.setCurrentText(m)
            self.seg_pbc_mode.blockSignals(False)
        if trigger_inspect:
            self._schedule_inspect()

    def _sync_pbc_mode_segment_ui(self) -> None:
        unwrap_on = bool(hasattr(self, "chk_unwrap") and self.chk_unwrap.isChecked())
        wrap_on = bool(hasattr(self, "chk_wrap") and self.chk_wrap.isChecked())
        mode = "unwrap" if unwrap_on else ("wrap" if wrap_on else "raw")
        if hasattr(self, "seg_pbc_mode"):
            self.seg_pbc_mode.blockSignals(True)
            self.seg_pbc_mode.setCurrentText(mode)
            self.seg_pbc_mode.blockSignals(False)

    def _on_pbc_mode_segment_changed(self, mode: str) -> None:
        self._set_pbc_mode_ui(mode, trigger_inspect=True)

    def _on_wrap_shadow_toggled(self, checked: bool) -> None:
        if checked and hasattr(self, "chk_unwrap") and self.chk_unwrap.isChecked():
            self.chk_unwrap.blockSignals(True)
            self.chk_unwrap.setChecked(False)
            self.chk_unwrap.blockSignals(False)
        self._sync_pbc_mode_segment_ui()
        self._schedule_inspect()

    def _on_unwrap_shadow_toggled(self, checked: bool) -> None:
        if checked and hasattr(self, "chk_wrap") and self.chk_wrap.isChecked():
            self.chk_wrap.blockSignals(True)
            self.chk_wrap.setChecked(False)
            self.chk_wrap.blockSignals(False)
        self._sync_pbc_mode_segment_ui()
        self._schedule_inspect()

    def _on_reset_boundary(self) -> None:
        """Reset all periodic boundary limits to default [0.00, 1.00]."""
        for sp_name, def_v in (
            ("spin_rep_min_x", 0.0),
            ("spin_rep_min_y", 0.0),
            ("spin_rep_min_z", 0.0),
            ("spin_rep_x", 1.0),
            ("spin_rep_y", 1.0),
            ("spin_rep_z", 1.0),
        ):
            sp = getattr(self, sp_name, None)
            if sp is not None:
                sp.blockSignals(True)
                sp.setValue(def_v)
                sp.blockSignals(False)
        self._schedule_inspect()

    def _sync_collapsible_badges(self) -> None:
        """Update compact active status pills on all CollapsibleSection headers so hidden active states stay visible."""
        if hasattr(self, "sec_slicing"):
            tags: list[str] = []
            if hasattr(self, "combo_slice_mode") and self.combo_slice_mode.currentText().strip().lower() != "none":
                tags.append(f"Slice {self.combo_slice_mode.currentText().strip().upper()}")
            if hasattr(self, "combo_color_by") and self._color_by_column() != "none":
                tags.append(self.combo_color_by.currentText().strip())
            if hasattr(self, "chk_depth_fog") and self.chk_depth_fog.isChecked():
                tags.append("Fog")
            self.sec_slicing.set_active_badge(" · ".join(tags[:2]) if tags else None)

        if hasattr(self, "sec_vectors"):
            v_src = self.combo_vectors.currentText().strip() if hasattr(self, "combo_vectors") else "none"
            if v_src.lower() not in ("", "none"):
                self.sec_vectors.set_active_badge(v_src)
            else:
                sc = getattr(self, "_structure_cache", None)
                has_v = isinstance(sc, dict) and bool(sc.get("vectors"))
                self.sec_vectors.set_active_badge("Available" if has_v else None)

        if hasattr(self, "sec_isosurfaces"):
            iso_on = bool(hasattr(self, "chk_iso_enabled") and self.chk_iso_enabled.isChecked())
            has_grid = getattr(self, "_volumetric_grid", None) is not None or bool(getattr(self, "_preextracted_isosurfaces", None))
            if iso_on:
                self.sec_isosurfaces.set_active_badge("ON")
            elif has_grid:
                self.sec_isosurfaces.set_active_badge("Grid")
            else:
                self.sec_isosurfaces.set_active_badge(None)

        if hasattr(self, "sec_supercell"):
            rep, bnd = self._current_boundary_and_replicate()
            crop = self.combo_crop_z.currentText().strip().lower() if hasattr(self, "combo_crop_z") else "none"
            unwrap_on = bool(hasattr(self, "chk_unwrap") and self.chk_unwrap.isChecked())
            if bnd is not None:
                self.sec_supercell.set_active_badge("Boundary")
            elif any(abs(v - 1.0) > 1e-4 for v in rep):
                fmt_v = lambda v: str(int(round(v))) if abs(v - round(v)) <= 1e-4 else f"{v:g}"
                self.sec_supercell.set_active_badge(f"{fmt_v(rep[0])}×{fmt_v(rep[1])}×{fmt_v(rep[2])}")
            elif unwrap_on:
                self.sec_supercell.set_active_badge("Unwrap")
            elif crop != "none":
                self.sec_supercell.set_active_badge("Crop Z")
            else:
                self.sec_supercell.set_active_badge(None)

        if hasattr(self, "sec_bokeh"):
            self.sec_bokeh.set_active_badge("ON" if (hasattr(self, "chk_dof") and self.chk_dof.isChecked()) else None)

        if hasattr(self, "sec_per_atom"):
            n_ov = len(getattr(self, "_custom_atom_styles", {}) or {})
            n_ov += len(getattr(self, "_custom_atom_materials", {}) or {})
            n_ov += len(getattr(self, "_custom_atom_colors", {}) or {})
            self.sec_per_atom.set_active_badge("Active" if n_ov > 0 else None)

    def _browse_blender(self) -> None:
        path, _ = _win_attr("QFileDialog", QFileDialog).getOpenFileName(self, "Select Blender Executable", "", "Executable (*.exe *);;All files (*.*)")
        if path:
            self.entry_blender.setText(path)

    def _add_recent_file(self, path_str: str) -> None:
        norm = str(Path(path_str).expanduser())
        if norm in self._recent_files:
            self._recent_files.remove(norm)
        self._recent_files.insert(0, norm)
        self._recent_files = self._recent_files[:8]
        self._recent_menu.clear()
        for item_p in self._recent_files:
            act = QAction(Path(item_p).name, self)
            act.setToolTip(item_p)
            act.triggered.connect(lambda _ch=False, p=item_p: self.open_path_checked(p))
            self._recent_menu.addAction(act)
        if hasattr(self, "welcome_widget") and hasattr(self.welcome_widget, "set_recent_files"):
            self.welcome_widget.set_recent_files(self._recent_files)

    def _schedule_inspect(self) -> None:
        path = extract_input_path(self.entry_input.text())
        if not path:
            return
        self._inspect_seq += 1
        req_seq = self._inspect_seq
        if hasattr(self, "_toast_timer"):
            self._toast_timer.stop()
        if hasattr(self, "status_toast") and not self._busy:
            self.lbl_status.setText(f"Loading {Path(path).name}...")
            self.render_progress.setRange(0, 0)
            self.render_progress.show()
            self.btn_cancel_render.hide()
            self.status_toast.show()
            self.status_toast.raise_()
            self._reposition_canvas_overlays()
        rep, bnd = self._current_boundary_and_replicate()
        unwrap = bool(hasattr(self, "chk_unwrap") and self.chk_unwrap.isChecked())
        wrap = bool(self.chk_wrap.isChecked()) and (not unwrap)
        type_map_txt = self.entry_type_map.text().strip() or None if hasattr(self, "entry_type_map") else None
        doc = getattr(self, "doc", None)
        # Snapshot the pipeline on the GUI thread; an empty/all-disabled pipeline keeps the direct read path.
        pipeline_steps = pipeline_from_dicts(pipeline_to_dicts(doc.pipeline)) if doc is not None and doc.has_active_pipeline else []
        pipeline_rules = doc.bond_rules if doc is not None else None
        if not hasattr(self, "_pipeline_diag_by_seq"):
            self._pipeline_diag_by_seq = {}
        if not hasattr(self, "_pipeline_diag_lock"):
            self._pipeline_diag_lock = threading.Lock()
        diag_lock = self._pipeline_diag_lock
        if not hasattr(self, "_unit_frame_by_seq"):
            self._unit_frame_by_seq = {}
        # L1 edits: once the structure was edited, Boundary/Wrap/pipeline changes re-expand the edited unit
        # in memory instead of re-reading the file; a fresh open (or a new path) captures a new L0 unit frame.
        fresh_source = bool(getattr(self, "_edit_source_fresh", False))
        self._edit_source_fresh = False
        same_base = (
            doc is not None
            and doc.base_unit_structure is not None
            and str(getattr(self, "_edit_base_path", "")) == str(path)
            and str(getattr(self, "_edit_base_type_map", "")) == str(type_map_txt or "")
        )
        edited_unit = (
            doc.unit_structure
            if same_base and not fresh_source and doc.unit_structure is not doc.base_unit_structure
            else None
        )
        capture_unit = doc is not None and edited_unit is None and (fresh_source or not same_base)
        off_layers = frozenset(doc.disabled_layers) if doc is not None else frozenset()

        def worker() -> None:
            try:
                p = Path(path).expanduser()
                if edited_unit is not None:
                    frames, diag = evaluate_pipeline_frames(
                        [edited_unit],
                        pipeline_steps,
                        replicate=rep,
                        boundary=bnd,
                        wrap=wrap,
                        unwrap=unwrap,
                        bond_rules=pipeline_rules,
                        disabled_layers=off_layers,
                    )
                    with diag_lock:
                        self._pipeline_diag_by_seq[req_seq] = diag
                    self._bridge.inspect_done.emit(req_seq, path, self._inspect_summary(p.name, frames), frames, "")
                    return
                if not p.is_file():
                    self._bridge.inspect_done.emit(req_seq, path, f"File not found: {p.name}", None, "missing")
                    return
                from atmos_studio.convert import read_structure_frames

                frames: Any = None
                unit_frames: Any = None
                used_frame_store = False
                fmt = _detect_format(p)
                if fmt in ("lammps_dump", "xyz", "xdatcar") and not unwrap:
                    store = FrameStore(path=p, type_map=_lammps_sym_type_map(type_map_txt))
                    n_frames = len(store)
                    est_total_atoms = (
                        store.frame_summary(0).n_atoms * n_frames if n_frames > 0 else 0
                    )
                    use_lazy_store = n_frames > 1 and (
                        n_frames >= 16 or p.stat().st_size >= 65_536 or est_total_atoms >= 1000
                    )
                    if use_lazy_store:
                        used_frame_store = True
                        unit_frames = store
                        if pipeline_steps:
                            lazy_seq = _LazyFrameSequence(
                                store,
                                replicate=rep,
                                boundary=bnd,
                                wrap=wrap,
                                pipeline_steps=pipeline_steps,
                                bond_rules=pipeline_rules,
                                disabled_layers=off_layers,
                            )
                            _ = lazy_seq[0]
                            with diag_lock:
                                self._pipeline_diag_by_seq[req_seq] = dict(lazy_seq.first_diagnostics)
                            frames = lazy_seq
                        elif rep == (1, 1, 1) and bnd is None and not wrap:
                            frames = store
                        else:
                            frames = _LazyFrameSequence(store, replicate=rep, boundary=bnd, wrap=wrap)
                if not used_frame_store:
                    if pipeline_steps:
                        # Physics steps see the raw unit cell; Boundary/Wrap/Unwrap and view slices follow.
                        unit_frames = read_structure_frames(
                            p, type_map=type_map_txt, replicate=(1, 1, 1), wrap=False, boundary=None, unwrap=False
                        )
                        frames, diag = evaluate_pipeline_frames(
                            unit_frames,
                            pipeline_steps,
                            replicate=rep,
                            boundary=bnd,
                            wrap=wrap,
                            unwrap=unwrap,
                            bond_rules=pipeline_rules,
                            disabled_layers=off_layers,
                        )
                        with diag_lock:
                            self._pipeline_diag_by_seq[req_seq] = diag
                    else:
                        frames = read_structure_frames(
                            p,
                            type_map=type_map_txt,
                            replicate=rep,
                            wrap=wrap,
                            boundary=bnd,
                            unwrap=unwrap,
                        )
                    is_unexpanded = rep == (1, 1, 1) and bnd is None and not wrap and not unwrap
                    if unit_frames is None and is_unexpanded:
                        unit_frames = frames
                    elif unit_frames is None and (capture_unit or len(frames) > 1):
                        unit_frames = read_structure_frames(
                            p, type_map=type_map_txt, replicate=(1, 1, 1), wrap=False, boundary=None, unwrap=False
                        )
                if unit_frames is not None:
                    with diag_lock:
                        uf_store = getattr(self, "_unit_frames_by_seq", None)
                        if not isinstance(uf_store, dict):
                            uf_store = {}
                            self._unit_frames_by_seq = uf_store
                        uf_store[req_seq] = unit_frames
                if capture_unit:
                    # L0 unit frame for L1 edits; trajectories are not editable, so only single frames are kept
                    unit: dict[str, Any] | None = None
                    if len(frames) == 1 and unit_frames is not None:
                        unit = dict(unit_frames[0]) if len(unit_frames) == 1 else None
                    with diag_lock:
                        self._unit_frame_by_seq[req_seq] = (unit, len(frames))
                self._bridge.inspect_done.emit(req_seq, path, self._inspect_summary(p.name, frames), frames, "")
            except Exception as exc:  # noqa: BLE001  # background inspect worker surfaces reader errors to GUI
                self._bridge.inspect_done.emit(req_seq, path, f"Inspect error: {exc}", None, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    @staticmethod
    def _inspect_summary(name: str, frames: list[dict[str, Any]]) -> str:
        """``"file | N atoms (formula) | cell …"`` line shown in the document pill tooltip and status."""
        from collections import Counter

        if frames:
            f0 = frames[0]
            syms0 = f0.get("symbols", [])
            counts = Counter(syms0)
            formula = "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in counts.items()) or "empty"
            if bool(f0.get("has_cell", False)):
                a_l, b_l, c_l, al, be, ga = compute_cell_parameters(f0["cell"])
                cell_txt = f" | cell {a_l:.2f}×{b_l:.2f}×{c_l:.2f} Å ({al:.1f}°, {be:.1f}°, {ga:.1f}°)"
            else:
                cell_txt = " | non-periodic"
            summary = f"{name} | {len(syms0)} atoms ({formula}){cell_txt}"
        else:
            summary = f"{name} | 0 atoms"
        if len(frames) > 1:
            summary = f"{summary} | {len(frames)} frames"
        return summary

    def _ensure_viewport_mounted(self) -> None:
        if self.canvas_stack.indexOf(self.viewport) < 0:
            try:
                from atmos_studio.qt_gui import _GL_WARMUP_LOCK

                with _GL_WARMUP_LOCK:
                    pass
            except (ImportError, RuntimeError):
                pass
            self.canvas_stack.addWidget(self.viewport)

    def _reset_per_structure_display_state(self, *, reset_named_style: bool = False) -> None:
        """Reset per-structure visual controls so switching examples/files never bleeds state."""
        if hasattr(self, "_custom_element_colors"):
            self._custom_element_colors.clear()
        self._dof_fstop = None
        self._dof_focus_point = None

        chk_defaults = (
            ("chk_show_atoms", True),
            ("chk_show_cell", True),
            ("chk_cell_vectors", False),
            ("chk_polyhedra", False),
            ("chk_dimers", False),
            ("chk_dimer_envelope", True),
            ("chk_dimer_distance", False),
            ("chk_hbonds", False),
            ("chk_labels", False),
            ("chk_depth_fog", False),
            ("chk_z_depth_fade", False),
            ("chk_dof", False),
            ("chk_fade_selected", False),
            ("chk_fade_unselected", False),
        )
        for attr, val in chk_defaults:
            w = getattr(self, attr, None)
            if w is not None:
                w.blockSignals(True)
                w.setChecked(val)
                w.blockSignals(False)

        combo_defaults = (
            ("combo_slice_mode", "none"),
            ("combo_texture", "Studio"),
            ("combo_bonds", "style"),
            ("combo_bond_color", "style"),
            ("combo_atom_style", "Van der Waals"),
        )
        for attr, txt in combo_defaults:
            w = getattr(self, attr, None)
            if w is not None:
                w.blockSignals(True)
                if hasattr(w, "setCurrentText"):
                    w.setCurrentText(txt)
                w.blockSignals(False)
        self._set_color_by_state(dict(self._COLOR_BY_DEFAULT_STATE))

        if hasattr(self, "slider_scale"):
            self.slider_scale.blockSignals(True)
            self.slider_scale.setValue(100)
            self.slider_scale.blockSignals(False)
            if hasattr(self, "lbl_scale"):
                self.lbl_scale.setText("1.00×")
        if hasattr(self, "slider_opacity"):
            self.slider_opacity.blockSignals(True)
            self.slider_opacity.setValue(0)
            self.slider_opacity.blockSignals(False)
            if hasattr(self, "lbl_opacity"):
                self.lbl_opacity.setText("0%")
        if hasattr(self, "_sync_fade_segment_ui"):
            self._sync_fade_segment_ui()
        if hasattr(self, "slider_slice_depth"):
            self.slider_slice_depth.blockSignals(True)
            self.slider_slice_depth.setValue(100)
            self.slider_slice_depth.blockSignals(False)
            if hasattr(self, "lbl_slice_depth"):
                self.lbl_slice_depth.setText("100%")
        if hasattr(self, "slider_dof_blur"):
            self.slider_dof_blur.blockSignals(True)
            self.slider_dof_blur.setValue(50)
            self.slider_dof_blur.blockSignals(False)
            if hasattr(self, "lbl_dof_blur"):
                self.lbl_dof_blur.setText("50%")
        if hasattr(self, "slider_poly_alpha"):
            self.slider_poly_alpha.blockSignals(True)
            self.slider_poly_alpha.setValue(36)
            self.slider_poly_alpha.blockSignals(False)
            if hasattr(self, "lbl_poly_alpha"):
                self.lbl_poly_alpha.setText("36%")
        self._loaded_style_had_dimers = False
        self._apply_dimers_ui_dict(
            {"enabled": False, "element": "O", "cutoff": 1.65, "bond_order": "auto", "envelope": True, "show_distance": False}
        )
        if reset_named_style and hasattr(self, "combo_style"):
            self._select_style_value("default")
        if reset_named_style:
            self._res_w = 1200
            self._res_h = 1200
        if hasattr(self, "_sync_favorite_toolbar_states"):
            self._sync_favorite_toolbar_states()

    _DEFAULT_BOUNDARY = (
        ("spin_rep_min_x", 0.0),
        ("spin_rep_x", 1.0),
        ("spin_rep_min_y", 0.0),
        ("spin_rep_y", 1.0),
        ("spin_rep_min_z", 0.0),
        ("spin_rep_z", 1.0),
    )

    def reset_scene(self) -> bool:
        """Return the loaded scene to factory display defaults as one undoable step.

        Resets style, finish, palette, overlays, per-atom overrides, annotations, probes,
        boundary/PBC, crop, bond rules, the pipeline, backdrop, key light and camera. The
        structure file itself is untouched. Returns ``False`` when nothing is loaded.
        """
        if self._structure_cache is None:
            return False

        self._reset_per_structure_display_state()
        self._select_style_value("default")
        self._explicit_style_active = False
        self._select_finish(DEFAULT_FINISH, emit=False)
        for attr, txt in (("combo_palette", "jmol"), ("combo_atom_style", "Van der Waals")):
            w = getattr(self, attr, None)
            if w is not None:
                w.blockSignals(True)
                w.setCurrentText(txt)
                w.blockSignals(False)
        for attr, val in (
            ("chk_show_legend", False),
            ("chk_show_axes", True),
            ("chk_scale_bar", True),
            ("chk_selection_outline", True),
        ):
            w = getattr(self, attr, None)
            if w is not None:
                w.blockSignals(True)
                w.setChecked(val)
                w.blockSignals(False)
        if hasattr(self, "combo_bond_color") and hasattr(self, "combo_bonds"):
            self.combo_bond_color.setEnabled(self.combo_bonds.currentText().strip().lower() != "none")
        self._apply_vectors_style_dict(None, partial=False)
        if hasattr(self, "chk_iso_enabled"):
            self.chk_iso_enabled.blockSignals(True)
            self.chk_iso_enabled.setChecked(False)
            self.chk_iso_enabled.blockSignals(False)
            self._refresh_iso_ui_controls()
            self._extract_isosurfaces_into_cache(refresh_vp=False)

        self._selected_atoms.clear()
        self._selection_order.clear()
        self._custom_element_colors.clear()
        self._custom_atom_colors.clear()
        self._custom_atom_materials.clear()
        self._custom_atom_styles.clear()
        self._inline_atom_alphas = {}
        self._inline_hidden_atoms = set()
        self._light_atom_indices.clear()
        self._style_light_entries = []
        self._light_custom_color = ""
        self._dof_focus_atoms.clear()
        self._ai_style_overrides.clear()
        self._annotations.clear()
        self._lattice_planes = []
        self._site_label_overrides = {}
        self.doc.clear_probes()
        self._colorbar_pos = None

        self._key_light_azimuth = None
        self._key_light_elevation = None
        self._sync_key_light_ui(DEFAULT_KEY_LIGHT_AZIMUTH, DEFAULT_KEY_LIGHT_ELEVATION)

        if hasattr(self, "combo_backdrop"):
            self.combo_backdrop.blockSignals(True)
            self.combo_backdrop.setCurrentText("Dark")
            self.combo_backdrop.blockSignals(False)
            self._user_backdrop_choice = "Dark"
            self._apply_backdrop_mode("dark", record_undo=False, trigger_preview=False)

        structure_changed = False
        for sp_name, def_v in self._DEFAULT_BOUNDARY:
            sp = getattr(self, sp_name, None)
            if sp is not None and abs(float(sp.value()) - def_v) > 1e-6:
                structure_changed = True
                sp.blockSignals(True)
                sp.setValue(def_v)
                sp.blockSignals(False)
        pbc_was_wrap = bool(getattr(self, "chk_wrap", None) is None or self.chk_wrap.isChecked())
        pbc_was_unwrap = bool(getattr(self, "chk_unwrap", None) is not None and self.chk_unwrap.isChecked())
        if pbc_was_unwrap or not pbc_was_wrap:
            structure_changed = True
        self._set_pbc_mode_ui("wrap")
        self._crop_z_mode = "none"
        if hasattr(self, "chk_trim_vacuum"):
            self.chk_trim_vacuum.blockSignals(True)
            self.chk_trim_vacuum.setChecked(False)
            self.chk_trim_vacuum.blockSignals(False)
        if hasattr(self, "combo_crop_z"):
            self.combo_crop_z.blockSignals(True)
            self.combo_crop_z.setCurrentText("none")
            self.combo_crop_z.blockSignals(False)
            self.entry_crop_z.setEnabled(False)
        if self.doc.bond_rules.to_dict() != BondRules().to_dict():
            self.doc.set_bond_rules(BondRules())
            structure_changed = True
            if hasattr(self, "_sync_bond_rules_ui"):
                self._sync_bond_rules_ui()
        if self.doc.clear_pipeline():
            structure_changed = True

        self._view_preset_value = "iso"
        self._view_file_value = ""
        self._use_interactive_cam = False
        if self._vp_scene is not None:
            # A rebuild keeps the previous overlay anchors; put the axes and legend back at their defaults.
            self._vp_scene.axes_pos = (0.12, 0.86)
            self._vp_scene.legend_pos = (0.03, 0.03)
        self._refresh_atom_appearance_ui()
        self._refresh_light_source_ui()
        self._sync_collapsible_badges()

        if structure_changed:
            # Re-evaluate the source like a boundary edit; the rebuild on arrival records the one undo step.
            self._schedule_inspect()
        else:
            self._rebuild_viewport(reset_camera=True, trigger_preview=True, record_undo=True)
        self._flash_status("Scene reset to defaults (Ctrl+Z to undo)")
        return True

    def _remap_atom_state_by_uid(self, old_struct: dict[str, Any], new_struct: dict[str, Any]) -> None:
        """Carry selection, per-atom overrides, light pins, DoF focus and pins across a boundary/wrap change.

        Index-like state follows the same periodic copy (else the home copy); per-atom visual
        overrides reach every displayed copy of the atom (see ``remap_atom_values_by_uid``).
        """
        to_new = uid_index_mapper(old_struct, new_struct)

        def _map_list(idxs: Any) -> list[int]:
            out: list[int] = []
            seen: set[int] = set()
            for i in idxs:
                j = to_new(int(i))
                if j is not None and j not in seen:
                    seen.add(j)
                    out.append(j)
            return out

        sel_order = _map_list(self._selection_order)
        self._selected_atoms = set(_map_list(sorted(self._selected_atoms)))
        self._selection_order = [i for i in sel_order if i in self._selected_atoms]
        self._light_atom_indices = set(_map_list(sorted(self._light_atom_indices)))
        self._dof_focus_atoms = set(_map_list(sorted(self._dof_focus_atoms)))
        new_style_lights: list[dict[str, Any]] = []
        seen_light_idx: set[int] = set()
        for entry in self._style_light_entries:
            if "index" not in entry:
                new_style_lights.append(entry)
                continue
            j_light = to_new(int(entry["index"]))
            if j_light is not None and j_light not in seen_light_idx:
                seen_light_idx.add(j_light)
                new_style_lights.append({**entry, "index": j_light})
        self._style_light_entries = new_style_lights

        for attr in ("_custom_atom_colors", "_custom_atom_materials", "_custom_atom_styles", "_inline_atom_alphas"):
            vals = getattr(self, attr, None)
            if isinstance(vals, dict) and vals:
                setattr(self, attr, remap_atom_values_by_uid(old_struct, new_struct, vals))
        hidden = getattr(self, "_inline_hidden_atoms", None)
        if hidden:
            self._inline_hidden_atoms = set(remap_atom_values_by_uid(old_struct, new_struct, {i: True for i in hidden}))

        new_ann: list[dict[str, Any]] = []
        for ann in self._annotations:
            raw_idx = ann.get("indices") if isinstance(ann, dict) else None
            if not isinstance(raw_idx, (list, tuple)) or "probe_id" in ann:
                # Probe-linked annotations are re-resolved from their (uid, shift) anchors on rebuild
                new_ann.append(ann)
                continue
            mapped = [to_new(int(i)) for i in raw_idx]
            if any(j is None for j in mapped):
                continue
            if len(set(mapped)) != len(mapped):
                kind = str(ann.get("kind") or ann.get("type") or "").strip().lower()
                if kind not in ("caption", "note", "callout"):
                    continue  # a measurement between two copies that collapsed onto one atom
                mapped = list(dict.fromkeys(mapped))
            new_ann.append({**ann, "indices": mapped})
        self._annotations = new_ann

    def _clip_atom_state_to_count(self, n_atoms: int) -> None:
        """Drop per-atom state that points past ``n_atoms`` (state already indexed for the new structure)."""
        self._selected_atoms = {i for i in self._selected_atoms if 0 <= i < n_atoms}
        self._selection_order = [i for i in self._selection_order if i in self._selected_atoms]
        self._light_atom_indices = {i for i in self._light_atom_indices if 0 <= i < n_atoms}
        self._dof_focus_atoms = {i for i in self._dof_focus_atoms if 0 <= i < n_atoms}
        self._style_light_entries = [
            e for e in self._style_light_entries if "index" not in e or 0 <= int(e["index"]) < n_atoms
        ]
        for attr in ("_custom_atom_colors", "_custom_atom_materials", "_custom_atom_styles", "_inline_atom_alphas"):
            vals = getattr(self, attr, None)
            if isinstance(vals, dict):
                setattr(self, attr, {k: v for k, v in vals.items() if 0 <= int(k) < n_atoms})
        if isinstance(getattr(self, "_inline_hidden_atoms", None), set):
            self._inline_hidden_atoms = {i for i in self._inline_hidden_atoms if 0 <= i < n_atoms}
        self._annotations = [
            a
            for a in self._annotations
            if not isinstance(a, dict)
            or not isinstance(a.get("indices"), (list, tuple))
            or "probe_id" in a
            or all(0 <= int(i) < n_atoms for i in a["indices"])
        ]

    def _on_inspect_done(self, req_seq: int, req_path: str, summary: str, frames_obj: Any, err: str) -> None:
        diag_store = getattr(self, "_pipeline_diag_by_seq", None)
        diag_lock = getattr(self, "_pipeline_diag_lock", None)
        pipeline_diag: dict[str, str] | None = None
        if isinstance(diag_store, dict):
            if diag_lock is not None:
                with diag_lock:
                    pipeline_diag = diag_store.pop(req_seq, None)
                    for stale_seq in [k for k in list(diag_store) if k < self._inspect_seq]:
                        diag_store.pop(stale_seq, None)
            else:
                pipeline_diag = diag_store.pop(req_seq, None)
                for stale_seq in [k for k in list(diag_store) if k < self._inspect_seq]:
                    diag_store.pop(stale_seq, None)
        unit_store = getattr(self, "_unit_frame_by_seq", None)
        unit_capture: tuple[dict[str, Any] | None, int] | None = None
        unit_frames_capture: list[dict[str, Any]] | None = None
        if isinstance(unit_store, dict) and diag_lock is not None:
            with diag_lock:
                unit_capture = unit_store.pop(req_seq, None)
                for stale_seq in [k for k in list(unit_store) if k < self._inspect_seq]:
                    unit_store.pop(stale_seq, None)
                uf_store = getattr(self, "_unit_frames_by_seq", None)
                if isinstance(uf_store, dict):
                    unit_frames_capture = uf_store.pop(req_seq, None)
                    for stale_seq in [k for k in list(uf_store) if k < self._inspect_seq]:
                        uf_store.pop(stale_seq, None)
        edit_refresh = bool(getattr(self, "_edit_refresh_active", False))
        cur_path = extract_input_path(self.entry_input.text())
        if req_seq != self._inspect_seq or (cur_path and cur_path != req_path):
            return
        if hasattr(self, "doc"):
            self.doc.pipeline_diagnostics = dict(pipeline_diag or {})
        if err or not frames_obj:
            self._pending_dev_preset_actions = None
            if not self._busy and hasattr(self, "render_progress"):
                self.render_progress.hide()
            self._flash_status(summary, 3600)
            if hasattr(self, "_abort_project_restore"):
                self._abort_project_restore(summary or "The source structure could not be read.")
            if hasattr(self, "_on_document_load_failed"):
                self._on_document_load_failed()
            return

        frames: Any = (
            frames_obj
            if isinstance(frames_obj, (FrameStore, _LazyFrameSequence))
            else [dict(f) for f in frames_obj]
        )
        if unit_capture is not None and hasattr(self, "doc"):
            unit_frame, n_source_frames = unit_capture
            self.doc.n_frames = int(n_source_frames)
            self.doc.set_base_unit_structure(unit_frame if n_source_frames == 1 else None)
            self._edit_base_path = str(req_path)
            self._edit_base_type_map = str(self.entry_type_map.text().strip() if hasattr(self, "entry_type_map") else "")
            self._last_edit_summary = ""
            self._last_edit_clash = 0
            if n_source_frames > 1 and hasattr(self, "viewport") and self.viewport.active_tool in ("move", "build"):
                self.set_active_tool("select")
        self._structure_summary = summary
        self._raw_preview_pil = None
        self._elem_chips_sig = None
        self._scrubbing = False
        self._traj_rebond_pending = False
        self._traj_bonds_stale = False
        self._traj_poly_pending = False
        self._traj_hbonds_pending = False

        want_reset = bool(getattr(self, "_reset_display_on_next_inspect", False)) or bool(self._pending_dev_preset_actions)
        self._reset_display_on_next_inspect = False
        prev_loaded_path = str(getattr(self, "_last_loaded_structure_path", "") or "")
        in_place_transform = (
            bool(prev_loaded_path)
            and (prev_loaded_path == str(req_path))
            and (not want_reset)
            and (self._pending_style_path is None)
            and (not self._pending_view_path)
            and (self._structure_cache is not None)
        )
        prev_n_atoms = len(self._structure_cache.get("symbols", [])) if isinstance(self._structure_cache, dict) else -1
        prev_traj_idx = int(getattr(self, "_trajectory_index", 0)) if in_place_transform else 0
        target_traj_idx = max(0, min(prev_traj_idx, len(frames) - 1)) if frames else 0
        project_frame = self._project_frame_index(len(frames)) if hasattr(self, "_project_frame_index") else None
        if project_frame is not None:
            target_traj_idx = project_frame
        new_frame = frames[target_traj_idx] if frames else {}
        new_n_atoms = len(new_frame.get("symbols", [])) if new_frame else 0
        preserve_atom_indices = in_place_transform and (prev_n_atoms == new_n_atoms)
        prev_cam_quat = tuple(self._vp_scene.quat) if (in_place_transform and self._vp_scene is not None) else None
        prev_use_inter_cam = bool(getattr(self, "_use_interactive_cam", False)) if in_place_transform else False
        # An L1 edit keeps the camera exactly where it is, even when atoms were added or deleted
        keep_camera = preserve_atom_indices or (edit_refresh and in_place_transform)
        if edit_refresh and in_place_transform:
            prev_use_inter_cam = True

        skip_hist_clear = bool(getattr(self, "_skip_history_clear_on_next_inspect", False))
        self._skip_history_clear_on_next_inspect = False
        self._last_loaded_structure_path = str(req_path)
        if not in_place_transform or edit_refresh:
            self._analysis_load_gen = int(getattr(self, "_analysis_load_gen", 0)) + 1

        keep_atom_state = preserve_atom_indices
        if in_place_transform and frames and isinstance(self._structure_cache, dict):
            if skip_hist_clear:
                # Undo/redo already restored per-atom state indexed for the incoming structure
                self._clip_atom_state_to_count(new_n_atoms)
            else:
                self._remap_atom_state_by_uid(self._structure_cache, new_frame)
            keep_atom_state = True
        pending_sel_uids = getattr(self, "_pending_edit_selection_uids", None)
        self._pending_edit_selection_uids = None
        if pending_sel_uids is not None and keep_atom_state:
            sel_idx = display_indices_for_uids(new_frame, pending_sel_uids, home_only=True)
            self._selected_atoms = set(sel_idx)
            self._selection_order = list(sel_idx)

        if not keep_atom_state:
            self._selected_atoms.clear()
            self._selection_order.clear()
            self._light_atom_indices.clear()
            self._style_light_entries = []
            self._light_custom_color = ""
            self._annotations.clear()
            if hasattr(self, "doc"):
                self.doc.clear_probes()
            self._custom_atom_colors.clear()
            self._custom_atom_materials.clear()
            self._custom_atom_styles.clear()
            if hasattr(self, "_inline_atom_alphas"):
                self._inline_atom_alphas.clear()
            if hasattr(self, "_inline_hidden_atoms"):
                self._inline_hidden_atoms.clear()
            self._dof_focus_atoms.clear()

        if not in_place_transform:
            self._ai_style_overrides.clear()
            # A different structure (or tab): planes and the Wyckoff label overlay belong to the old one.
            # Tab switches and undo restore them right after through _apply_undo_state.
            self._lattice_planes = []
            self._site_label_overrides = {}
            self._loaded_style_had_vectors = False
            self._apply_vectors_style_dict(None, partial=False)
            self._loaded_style_had_dimers = False
            self._apply_dimers_ui_dict(
                {
                    "enabled": False,
                    "element": "O",
                    "cutoff": 1.65,
                    "bond_order": "auto",
                    "envelope": True,
                    "show_distance": False,
                }
            )
            self._loaded_style_had_isosurfaces = False
            self._volumetric_grid = None
            self._iso_file_path = ""
            self._iso_style_extra = {}
            self._preextracted_isosurfaces = []
            self._grid_arithmetic_result = None
            self._apply_isosurfaces_style_dict(None, partial=False)
            if want_reset:
                self._reset_per_structure_display_state(reset_named_style=bool(self._pending_dev_preset_actions))

        self._trajectory_frames = frames
        if unit_frames_capture is frames_obj:
            self._unit_trajectory_frames = frames
        elif unit_frames_capture is not None:
            self._unit_trajectory_frames = (
                unit_frames_capture
                if isinstance(unit_frames_capture, (FrameStore, _LazyFrameSequence))
                else [dict(f) for f in unit_frames_capture]
            )
        elif not isinstance(getattr(self, "_unit_trajectory_frames", None), (list, FrameStore, _LazyFrameSequence)) or len(getattr(self, "_unit_trajectory_frames", [])) != len(frames):
            self._unit_trajectory_frames = frames
        self._trajectory_index = target_traj_idx
        active_frame = dict(new_frame) if frames else {}
        self._base_structure_cache = dict(active_frame)
        self._structure_cache = dict(active_frame)
        self._refresh_atom_appearance_ui()
        self._refresh_light_source_ui()
        self._sync_dof_state(trigger_blender=False, clear_preview=False, redraw=False)
        raw_pre_isos = active_frame.get("isosurfaces")
        if isinstance(raw_pre_isos, list) and raw_pre_isos:
            self._preextracted_isosurfaces = copy.deepcopy(raw_pre_isos)
        self._refresh_vector_sources_combo()
        self._refresh_color_by_columns()
        self._structure_version += 1
        if not getattr(self, "_restoring_tab_session", False):
            sess_rev = self._active_session() if hasattr(self, "_active_session") else None
            if sess_rev is not None:
                sess_rev.struct_revision += 1
        self._written_struct_version = -1
        self._struct_edit_seq += 1
        self._queued_struct_token = None
        if not in_place_transform:
            self._use_interactive_cam = False
        else:
            self._use_interactive_cam = prev_use_inter_cam
        if not (in_place_transform or skip_hist_clear):
            self._history.clear()
        self._add_recent_file(req_path)

        pend_style = self._pending_style_path
        self._pending_style_path = None
        if not in_place_transform:
            if pend_style:
                self._select_style_value(pend_style)
                self._explicit_style_active = True
            else:
                cur_st = self.combo_style.currentText().strip() if hasattr(self, "combo_style") else ""
                if want_reset and (bool(self._pending_dev_preset_actions) or Path(cur_st).suffix.lower() == ".json"):
                    self._select_style_value("default")
                self._explicit_style_active = False

            raw_style = self._resolve_raw_style_dict()
            syms0 = self._structure_cache.get("symbols", [])
            sl0 = self._structure_cache.get("site_labels")
            if is_volumetric_file(req_path) or isinstance(self._structure_cache.get("volumetric"), dict):
                if is_volumetric_file(req_path):
                    self._load_volumetric_grid_into_state(req_path, enable_by_default=(raw_style.get("isosurfaces") is None))
            self._apply_loaded_style_state(
                raw_style,
                syms=syms0,
                site_labels=sl0,
                is_explicit_style=self._explicit_style_active,
            )
            if self._volumetric_grid is None and isinstance(raw_style.get("isosurfaces"), (dict, list)):
                st_iso = raw_style["isosurfaces"]
                if isinstance(st_iso, list):
                    st_specs = [s for s in st_iso if isinstance(s, dict)]
                    first_st = next((s for s in st_specs if bool(s.get("enabled", True))), st_specs[0] if st_specs else {})
                else:
                    first_st = st_iso if isinstance(st_iso, dict) else {}
                st_file = str((first_st or {}).get("file") or "").strip()
                if st_file:
                    cand_iso = Path(st_file).expanduser()
                    if not cand_iso.is_absolute():
                        cand_iso = Path(req_path).expanduser().parent / cand_iso
                    if cand_iso.is_file():
                        self._load_volumetric_grid_into_state(str(cand_iso), enable_by_default=bool(first_st.get("enabled", True)))
            if self._volumetric_grid is None and self._preextracted_isosurfaces and raw_style.get("isosurfaces") is None and hasattr(self, "chk_iso_enabled"):
                self.chk_iso_enabled.blockSignals(True)
                self.chk_iso_enabled.setChecked(True)
                self.chk_iso_enabled.blockSignals(False)
                self._refresh_iso_ui_controls()
        self._extract_isosurfaces_into_cache(refresh_vp=False)

        pend_view = self._pending_view_path
        self._pending_view_path = None
        if not in_place_transform:
            if pend_view == "":
                self._view_file_value = ""
            elif pend_view and Path(pend_view).expanduser().is_file():
                self._view_file_value = str(Path(pend_view).expanduser())
                self._apply_loaded_view_state(self._view_file_value)

        self._stop_traj_play()
        if len(frames) > 1:
            self.slider_frame.blockSignals(True)
            self.slider_frame.setRange(0, len(frames) - 1)
            self.slider_frame.setValue(self._trajectory_index)
            self.slider_frame.blockSignals(False)
            self.lbl_frame.setText(f"Frame {self._trajectory_index + 1}/{len(frames)}")
            self._set_traj_bar_visible(True)
        else:
            self._set_traj_bar_visible(False)
        if hasattr(self, "_refresh_drawer_frames"):
            self._refresh_drawer_frames()

        has_pending_preset = bool(self._pending_dev_preset_actions)
        self._rebuild_viewport(
            reset_camera=(not keep_camera),
            trigger_preview=(not has_pending_preset) and not bool(getattr(self, "_edit_refresh_suppress_preview", False)),
            record_undo=(not has_pending_preset) and (not skip_hist_clear) and not bool(getattr(self, "_edit_refresh_suppress_undo", False)),
        )
        pending_cam = getattr(self, "_pending_history_camera", None)
        if isinstance(pending_cam, dict) and self._vp_scene is not None and hasattr(self, "_apply_camera_snapshot"):
            self._pending_history_camera = None
            self._apply_camera_snapshot(pending_cam)
        elif (
            in_place_transform
            and (not keep_camera)
            and prev_use_inter_cam
            and prev_cam_quat is not None
            and self._vp_scene is not None
        ):
            # Boundary/supercell resized the atom count: keep user's viewing angle while fitting the new bounding box
            aspect = float(self._res_w) / max(1.0, float(self._res_h))
            self._vp_scene.fit_camera(quat=prev_cam_quat, aspect=aspect)
            self._use_interactive_cam = True
            self.viewport.update()
            if hasattr(self, "_compare_note_left_refit"):
                self._compare_note_left_refit(self._vp_scene)
        self._update_document_pill()
        self._sync_loaded_document_state()
        if not in_place_transform:
            # Data-driven contextual auto-expansion for volumetric grids and active vector fields
            if hasattr(self, "sec_isosurfaces") and hasattr(self, "chk_iso_enabled"):
                self.sec_isosurfaces.set_expanded(bool(self.chk_iso_enabled.isChecked()), animate=False)
            if hasattr(self, "sec_vectors") and hasattr(self, "combo_vectors"):
                vec_active = self.combo_vectors.currentText().strip().lower() not in ("", "none")
                self.sec_vectors.set_expanded(vec_active, animate=False)
        if hasattr(self, "combo_bond_color") and hasattr(self, "combo_bonds"):
            self.combo_bond_color.setEnabled(self.combo_bonds.currentText().strip().lower() != "none")
        self._sync_collapsible_badges()
        if hasattr(self, "_revalidate_agent_edit_proposal"):
            self._revalidate_agent_edit_proposal()
        pending_preset = self._pending_dev_preset_actions
        self._pending_dev_preset_actions = None
        if pending_preset:
            self._apply_sample_preset(pending_preset)
        pipeline_errors = [f"{sid} {msg}" for sid, msg in (pipeline_diag or {}).items() if msg.startswith("error:")]
        if pipeline_errors:
            self._last_error_message = "; ".join(pipeline_errors)
            self._flash_status(f"Pipeline step failed: {pipeline_errors[0]}", 4200)
        elif edit_refresh:
            pass  # the edit controller reports the edit's diagnostics instead of "Loaded"
        elif not self._busy:
            self._flash_status(f"Loaded {Path(req_path).name} (GL 3D ready)", 1800)
        else:
            self.lbl_status.setText(f"Loaded {Path(req_path).name} (GL 3D ready)")
        if getattr(self, "_pending_project_restore", None) is not None:
            self._finish_project_restore()
        self._ensure_bridge_watcher()

    @property
    def backdrop_mode(self) -> str:
        val = self.combo_backdrop.currentText().strip().lower()
        if val in ("custom image...", "image"):
            return "image"
        return val if val in ("dark", "white", "transparent") else "dark"

    @property
    def save_bg_mode(self) -> str:
        val = self.combo_save_bg.currentText().strip()
        low = val.lower()
        if low in ("custom image...", "image"):
            return "image"
        if low in ("transparent", "dark", "white"):
            return low
        if val.startswith("#") and len(val) == 7:
            return val
        return "transparent"

    def _is_vdw_atom_style(self) -> bool:
        return self.combo_atom_style.currentText().strip().lower() == "van der waals"

    def _is_dark_backdrop(self) -> bool:
        if self.backdrop_mode == "image":
            return bool(getattr(self.viewport, "_custom_bg_is_dark", True))
        return self.backdrop_mode != "white"

    def _resolve_style_dict(self, for_dark_bg: bool | None = None) -> dict[str, Any]:
        try:
            sp = _win_attr("resolve_style_path", resolve_style_path)(self.combo_style.currentText().strip() or "default")
        except (OSError, ValueError):
            sp = None
        if sp is not None and sp.is_file():
            mtime_ns = int(sp.stat().st_mtime_ns)
            ck = (str(sp), mtime_ns)
            base_data = self._style_file_cache.get(ck)
            if base_data is None:
                try:
                    raw_data = json.loads(sp.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise SchemaValidationError(str(sp), f"Invalid JSON syntax: {exc}") from exc
                base_data = validate_style_dict(raw_data)
                self._style_file_cache[ck] = base_data
            data = copy.deepcopy(base_data)
        else:
            data = {"schema_version": SCHEMA_VERSION}
        data.setdefault("schema_version", SCHEMA_VERSION)
        pal_name = self.combo_palette.currentText().strip().lower() if hasattr(self, "combo_palette") else "jmol"
        if pal_name and pal_name != "jmol":
            elems = data.setdefault("elements", {})
            elems["color_palette"] = pal_name
            elems.pop("colors", None)
            elems.pop("site_colors", None)
        if self._custom_element_colors:
            elems = data.setdefault("elements", {})
            cols = elems.setdefault("colors", {})
            cols.update(self._custom_element_colors)
        if hasattr(self, "slider_poly_alpha"):
            poly_a = round(self.slider_poly_alpha.value() / 100.0, 2)
            if abs(poly_a - 0.36) > 0.01 or self.chk_polyhedra.isChecked():
                poly_cfg = data.setdefault("polyhedra", {})
                if isinstance(poly_cfg, dict):
                    poly_cfg["alpha"] = poly_a
        fin = self._current_finish_key()
        if fin != DEFAULT_FINISH:
            data["material"] = apply_finish_to_material_dict(data.get("material"), fin)
        elif identify_finish_from_material(data.get("material")) not in (None, DEFAULT_FINISH):
            data["material"] = apply_finish_to_material_dict(data.get("material"), DEFAULT_FINISH, force=True)
        if self._ai_style_overrides:
            _deep_merge_dict(data, self._ai_style_overrides)
            bake_material_finish_names(data.get("material"))
        if pal_name and pal_name != "jmol" and isinstance(data.get("elements"), dict):
            data["elements"]["color_palette"] = pal_name
            if not self._custom_element_colors:
                data["elements"].pop("colors", None)
            data["elements"].pop("site_colors", None)
        ai_elems = self._ai_style_overrides.get("elements") if isinstance(self._ai_style_overrides.get("elements"), dict) else {}
        if self._is_vdw_atom_style() and "radius_mode" not in ai_elems:
            elems = data.setdefault("elements", {})
            elems["radius_mode"] = "vdw"
            if isinstance(ai_elems.get("radii"), dict):
                vdw_ov = elems.setdefault("vdw_radii", {})
                if isinstance(vdw_ov, dict):
                    vdw_ov.update(ai_elems["radii"])
            if isinstance(ai_elems.get("site_radii"), dict):
                svdw_ov = elems.setdefault("site_vdw_radii", {})
                if isinstance(svdw_ov, dict):
                    svdw_ov.update(ai_elems["site_radii"])
        # ``probe_id`` links an annotation to a drawer probe inside the window only (not part of style.v1)
        style_annotations = [
            {k: v for k, v in ann.items() if k != "probe_id"} if isinstance(ann, dict) else ann
            for ann in self._annotations
        ]
        if style_annotations:
            data["annotations"] = copy.deepcopy(style_annotations)
        else:
            data.pop("annotations", None)
        if hasattr(self, "chk_show_legend") and self.chk_show_legend.isChecked():
            data.setdefault("overlays", {})["legend"] = True
        if hasattr(self, "chk_depth_fog") and self.chk_depth_fog.isChecked():
            data.setdefault("overlays", {})["depth_fog"] = True
        if hasattr(self, "combo_vectors"):
            had_base_vectors = isinstance(data.get("vectors"), dict)
            if self._has_nondefault_vectors_ui() or had_base_vectors or bool(getattr(self, "_loaded_style_had_vectors", False)):
                vec_cfg = data.setdefault("vectors", {})
                if isinstance(vec_cfg, dict):
                    cur_v = self._current_vectors_cfg()
                    vec_cfg.update(cur_v)
                    if "color" not in cur_v:
                        vec_cfg.pop("color", None)
                    if "shaft_radius" not in cur_v:
                        vec_cfg.pop("shaft_radius", None)
                    if "head_radius" not in cur_v:
                        vec_cfg.pop("head_radius", None)
                    if "vmin" not in cur_v:
                        vec_cfg.pop("vmin", None)
                    if "vmax" not in cur_v:
                        vec_cfg.pop("vmax", None)
                    if "source" not in cur_v:
                        vec_cfg.pop("source", None)
        if hasattr(self, "chk_iso_enabled"):
            had_base_isos = "isosurfaces" in data
            if self._has_nondefault_isosurfaces_ui() or had_base_isos or bool(getattr(self, "_loaded_style_had_isosurfaces", False)):
                cur_iso = self._current_isosurfaces_cfg()
                if isinstance(data.get("isosurfaces"), list) and data["isosurfaces"]:
                    t_idx = next(
                        (i for i, item in enumerate(data["isosurfaces"]) if isinstance(item, dict) and bool(item.get("enabled", True))),
                        0,
                    )
                    first_i = dict(data["isosurfaces"][t_idx]) if isinstance(data["isosurfaces"][t_idx], dict) else {}
                    first_i.update(cur_iso)
                    first_i.pop("step", None)
                    first_i.pop("downsample", None)
                    if not cur_iso.get("file"):
                        first_i.pop("file", None)
                    data["isosurfaces"][t_idx] = first_i
                else:
                    iso_cfg = dict(data.get("isosurfaces")) if isinstance(data.get("isosurfaces"), dict) else {}
                    iso_cfg.update(cur_iso)
                    iso_cfg.pop("step", None)
                    iso_cfg.pop("downsample", None)
                    if not cur_iso.get("file"):
                        iso_cfg.pop("file", None)
                    data["isosurfaces"] = iso_cfg
        if hasattr(self, "chk_dimers"):
            had_base_dimers = isinstance(data.get("dimers"), dict)
            cur_d = self._current_dimers_ui_dict()
            if cur_d["enabled"] or had_base_dimers or bool(getattr(self, "_loaded_style_had_dimers", False)):
                merged_d = dict(data.get("dimers")) if isinstance(data.get("dimers"), dict) else {}
                merged_d.update(cur_d)
                eff_md = float(merged_d.get("min_dist", 0.85))
                if cur_d["cutoff"] <= eff_md:
                    merged_d["min_dist"] = round(max(0.05, min(eff_md, cur_d["cutoff"] - 0.05)), 3)
                data["dimers"] = merged_d
        if hasattr(self, "chk_show_cell"):
            data.setdefault("cell", {})["enabled"] = bool(self.chk_show_cell.isChecked())
        if self._key_light_azimuth is not None and self._key_light_elevation is not None:
            sun_cfg = data.setdefault("lighting", {}).setdefault("sun", {})
            if isinstance(sun_cfg, dict):
                sun_cfg["key_light_azimuth"] = round(float(self._key_light_azimuth), 2)
                sun_cfg["key_light_elevation"] = round(float(self._key_light_elevation), 2)
        use_dark_cell = self._is_dark_backdrop() if for_dark_bg is None else bool(for_dark_bg)
        if use_dark_cell:
            cell_cfg = data.setdefault("cell", {})
            cur_col = str(cell_cfg.get("color", "#111111")).strip().lstrip("#")
            if len(cur_col) == 6:
                try:
                    lum = (0.299 * int(cur_col[0:2], 16) + 0.587 * int(cur_col[2:4], 16) + 0.114 * int(cur_col[4:6], 16))
                    if lum < 75.0:
                        cell_cfg["color"] = "#CBD5E1"
                except ValueError:
                    pass
        planes = getattr(self, "_lattice_planes", None)
        if planes:
            data["lattice_planes"] = copy.deepcopy(planes)
        else:
            # The workspace owns the plane list (style files seed it in _apply_loaded_style_state);
            # an empty list means no planes
            data.pop("lattice_planes", None)
        return data

    def _current_dimers_ui_dict(self) -> dict[str, Any]:
        import re as _re

        raw_el = self.entry_dimer_element.text().strip() if hasattr(self, "entry_dimer_element") else "O"
        el = (raw_el[0].upper() + raw_el[1:].lower()) if raw_el and len(raw_el) <= 2 else "O"
        if not _re.match(r"^[A-Z][a-z]?$", el):
            el = "O"
        cutoff = float(self.spin_dimer_cutoff.value()) if hasattr(self, "spin_dimer_cutoff") else 1.65
        order_val: int | str = "auto"
        if hasattr(self, "combo_dimer_order"):
            raw_ord = self.combo_dimer_order.currentData()
            order_val = raw_ord if raw_ord in (1, 2, 3, "auto") else "auto"
        return {
            "enabled": bool(self.chk_dimers.isChecked()) if hasattr(self, "chk_dimers") else False,
            "element": el,
            "cutoff": round(max(0.2, min(4.0, cutoff)), 3),
            "bond_order": order_val,
            "envelope": bool(self.chk_dimer_envelope.isChecked()) if hasattr(self, "chk_dimer_envelope") else True,
            "show_distance": bool(self.chk_dimer_distance.isChecked()) if hasattr(self, "chk_dimer_distance") else False,
        }

    def _apply_dimers_ui_dict(self, cfg: dict[str, Any]) -> None:
        import re as _re

        if hasattr(self, "chk_dimers") and "enabled" in cfg:
            prev = self.chk_dimers.blockSignals(True)
            try:
                self.chk_dimers.setChecked(bool(cfg["enabled"]))
            finally:
                self.chk_dimers.blockSignals(prev)
        if hasattr(self, "entry_dimer_element") and cfg.get("element"):
            raw_el = str(cfg["element"]).strip()
            norm_el = (raw_el[0].upper() + raw_el[1:].lower()) if raw_el and len(raw_el) <= 2 else "O"
            if not _re.match(r"^[A-Z][a-z]?$", norm_el):
                norm_el = "O"
            prev = self.entry_dimer_element.blockSignals(True)
            try:
                self.entry_dimer_element.setText(norm_el)
            finally:
                self.entry_dimer_element.blockSignals(prev)
        if hasattr(self, "spin_dimer_cutoff") and cfg.get("cutoff") is not None:
            prev = self.spin_dimer_cutoff.blockSignals(True)
            try:
                self.spin_dimer_cutoff.setValue(max(0.2, min(4.0, float(cfg["cutoff"]))))
            except (TypeError, ValueError):
                pass
            finally:
                self.spin_dimer_cutoff.blockSignals(prev)
        if hasattr(self, "combo_dimer_order") and "bond_order" in cfg:
            target_ord = cfg["bond_order"]
            if not isinstance(target_ord, bool):
                if isinstance(target_ord, str) and target_ord.strip().isdigit():
                    target_ord = int(target_ord.strip())
                prev = self.combo_dimer_order.blockSignals(True)
                try:
                    for idx in range(self.combo_dimer_order.count()):
                        item_d = self.combo_dimer_order.itemData(idx)
                        if type(item_d) is type(target_ord) and item_d == target_ord:
                            self.combo_dimer_order.setCurrentIndex(idx)
                            break
                finally:
                    self.combo_dimer_order.blockSignals(prev)
        if hasattr(self, "chk_dimer_envelope") and "envelope" in cfg:
            prev = self.chk_dimer_envelope.blockSignals(True)
            try:
                self.chk_dimer_envelope.setChecked(bool(cfg["envelope"]))
            finally:
                self.chk_dimer_envelope.blockSignals(prev)
        if hasattr(self, "chk_dimer_distance") and "show_distance" in cfg:
            prev = self.chk_dimer_distance.blockSignals(True)
            try:
                self.chk_dimer_distance.setChecked(bool(cfg["show_distance"]))
            finally:
                self.chk_dimer_distance.blockSignals(prev)

    def _effective_bonds_and_scale(self) -> tuple[float, str, str]:
        return (
            self.slider_scale.value() / 100.0,
            self.combo_bonds.currentText().strip() or "style",
            self.combo_bond_color.currentText().strip() or "style",
        )

    def _parse_crop_z_tuple(self) -> tuple[float, float] | None:
        if self._crop_z_mode == "auto":
            return (2.0, 4.0)
        if self._crop_z_mode == "custom":
            from atmos_studio.core.framing import explicit_crop_margins, parse_crop_z

            positions = self._vp_scene.positions if self._vp_scene is not None else ()
            try:
                return explicit_crop_margins(parse_crop_z(self._crop_z_custom), positions)
            except ValueError:
                return None
        return None

    def _apply_view_to_viewport(self, vp: ViewportScene) -> None:
        self._end_traj_blend()  # frame the camera on exact positions
        aspect = self._res_w / max(1, self._res_h)
        crop_z = self._parse_crop_z_tuple()
        if self._view_file_value and Path(self._view_file_value).is_file():
            vp_file = Path(self._view_file_value)
            try:
                raw_vd = json.loads(vp_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise SchemaValidationError(str(vp_file), f"Invalid JSON syntax: {exc}") from exc
            vd = validate_view_dict(raw_vd)
            vp.apply_view_dict(vd, aspect=aspect, crop_z=crop_z)
        else:
            cell = vp.cell_vecs if vp.has_cell else None
            q = preset_to_quat(self._view_preset_value, cell)
            vp.fit_camera(quat=q, aspect=aspect, crop_z=crop_z)
        if hasattr(self, "_compare_note_left_refit"):
            # Split Compare: a re-fitted main camera is the new left baseline (mirrored when already shown)
            self._compare_note_left_refit(vp)

    def _apply_site_label_overrides(self) -> bool:
        """Overlay ``_site_label_overrides`` on the displayed ``site_labels``; True when they changed.

        Labels are matched by uid, so boundary copies follow their unit atom. Atoms without an
        override keep their source label (or their element symbol). The structure dict is replaced
        by a shallow copy on change so the Document and data drawer see a new revision.
        """
        sc = getattr(self, "_structure_cache", None)
        if not isinstance(sc, dict):
            return False
        overrides = getattr(self, "_site_label_overrides", None) or {}
        was_active = bool(getattr(self, "_site_label_overlay_active", False))
        if not overrides and not was_active:
            return False
        syms = [str(s) for s in (sc.get("symbols") or [])]
        n = len(syms)
        base = getattr(self, "_base_structure_cache", None)
        pristine = base.get("site_labels") if isinstance(base, dict) else None
        if not (isinstance(pristine, list) and len(pristine) == n):
            pristine = None
        if overrides:
            uids = structure_uids(sc)
            want: list[str] | None = [
                overrides.get(int(u)) or (str(pristine[i]) if pristine is not None and pristine[i] else syms[i])
                for i, u in enumerate(uids)
            ]
        else:
            want = [str(x) for x in pristine] if pristine is not None else None
        self._site_label_overlay_active = bool(overrides)
        cur = sc.get("site_labels")
        if want == cur or (want is None and "site_labels" not in sc):
            return False
        new_sc = dict(sc)
        if want is None:
            new_sc.pop("site_labels", None)
        else:
            new_sc["site_labels"] = want
        self._structure_cache = new_sc
        self._written_struct_version = -1
        return True

    def _refresh_structure_annotations(
        self, style: dict[str, Any]
    ) -> tuple[tuple[np.ndarray, np.ndarray] | None, tuple[Any, ...] | None]:
        if self._structure_cache is None:
            return None, None
        # Wyckoff site-label overlay first: Color by, site colors and tooltips read the labels below
        struct_mutated = bool(hasattr(self, "_apply_site_label_overrides") and self._apply_site_label_overrides())
        syms = self._structure_cache.get("symbols", [])
        pos = self._structure_cache.get("positions", [])
        n = len(syms)
        precomputed_bonds: tuple[np.ndarray, np.ndarray] | None = None
        cb_res = self._compute_color_by(self._structure_cache) if n > 0 and len(pos) == n else None
        cmap_info = self._color_by_colormap_info(cb_res)
        if self._store_color_by(self._structure_cache, cb_res):
            self._written_struct_version = -1
            struct_mutated = True

        dashed: list[list[int]] = []
        if self.chk_hbonds.isChecked() and n > 1 and len(pos) == n:
            from atmos_studio.viewport3d import _find_bonds

            bond_cfg = dict(style.get("bonds", {}))
            b_mode = self.combo_bonds.currentText()
            if b_mode != "style":
                bond_cfg["mode"] = b_mode
                bond_cfg["enabled"] = b_mode != "none"
            pos_arr = np.asarray(pos, dtype=np.float64)
            ghost_start = self._structure_cache.get("ghost_start_index")
            bi, bj = _find_bonds(
                syms,
                pos_arr,
                bond_cfg,
                ghost_start_index=int(ghost_start) if ghost_start is not None else None,
                bond_rules=self._active_bond_rules(),
            )
            precomputed_bonds = (bi, bj)
            hb_has_cell = bool(self._structure_cache.get("has_cell", False))
            for ia, ib in find_dashed_contacts(
                syms,
                pos_arr,
                bond_i=bi,
                bond_j=bj,
                mode="hbond",
                d_min=1.55,
                d_max=2.55,
                ghost_start_index=int(ghost_start) if ghost_start is not None else None,
                cell=self._structure_cache.get("cell") if hb_has_cell else None,
                pbc=self._structure_cache.get("pbc") if hb_has_cell else None,
            ):
                dashed.append([ia, ib])
        if self._structure_cache.get("dashed_bonds", []) != dashed:
            self._structure_cache["dashed_bonds"] = dashed
            self._written_struct_version = -1
            struct_mutated = True

        if self.chk_polyhedra.isChecked() and n >= 5 and len(pos) == n:
            polys = find_coordination_polyhedra(
                syms,
                pos,
                style=style,
                cell_vecs=self._structure_cache.get("cell") if self._structure_cache.get("has_cell") else None,
                pbc=self._structure_cache.get("pbc"),
                bond_rules=self._active_bond_rules(),
            )
            if self._structure_cache.get("polyhedra") != polys:
                self._structure_cache["polyhedra"] = polys
                self._written_struct_version = -1
                struct_mutated = True
        elif "polyhedra" in self._structure_cache:
            self._structure_cache.pop("polyhedra", None)
            self._written_struct_version = -1
            struct_mutated = True

        show_cvec = bool(self.chk_cell_vectors.isChecked())
        if bool(self._structure_cache.get("show_cell_vectors", False)) != show_cvec:
            if show_cvec:
                self._structure_cache["show_cell_vectors"] = True
            else:
                self._structure_cache.pop("show_cell_vectors", None)
            self._written_struct_version = -1
            struct_mutated = True

        lights = self._build_light_sources_list(style)
        if self._structure_cache.get("light_sources", []) != lights:
            if lights:
                self._structure_cache["light_sources"] = lights
            else:
                self._structure_cache.pop("light_sources", None)
            self._written_struct_version = -1
            struct_mutated = True

        for cache_key, src_map in (
            ("atom_colors", self._custom_atom_colors),
            ("atom_materials", self._custom_atom_materials),
            ("atom_styles", self._custom_atom_styles),
        ):
            clean_map = {str(k): str(v) for k, v in sorted(src_map.items()) if 0 <= int(k) < n and v}
            if clean_map:
                if self._structure_cache.get(cache_key) != clean_map:
                    self._structure_cache[cache_key] = clean_map
                    self._written_struct_version = -1
                    struct_mutated = True
            elif cache_key in self._structure_cache:
                self._structure_cache.pop(cache_key, None)
                self._written_struct_version = -1
                struct_mutated = True

        if hasattr(self, "_lattice_plane_meshes_for_display"):
            # World-space (hkl) polygons for OpenGL and Blender alike (unit-cell Miller basis, displayed box)
            plane_meshes = self._lattice_plane_meshes_for_display()
            if plane_meshes is not None:
                if self._structure_cache.get("lattice_planes") != plane_meshes:
                    self._structure_cache["lattice_planes"] = plane_meshes
                    self._written_struct_version = -1
                    struct_mutated = True
            elif "lattice_planes" in self._structure_cache:
                self._structure_cache.pop("lattice_planes", None)
                self._written_struct_version = -1
                struct_mutated = True
        if struct_mutated:
            self._struct_edit_seq += 1
        return precomputed_bonds, cmap_info

    def _rebuild_viewport(
        self,
        reset_camera: bool = False,
        trigger_preview: bool = False,
        record_undo: bool = True,
    ) -> None:
        if self._structure_cache is None:
            return
        if hasattr(self, "_sync_probe_annotations"):
            self._sync_probe_annotations()
        prev_cam = None
        prev_axes_pos = None
        prev_legend_pos = None
        if not reset_camera and self._vp_scene is not None:
            prev_axes_pos = tuple(self._vp_scene.axes_pos)
            prev_legend_pos = tuple(self._vp_scene.legend_pos)
            if self._use_interactive_cam:
                prev_cam = (
                    self._vp_scene.quat,
                    self._vp_scene.target.copy(),
                    self._vp_scene.ortho_scale,
                    self._vp_scene.camera_type,
                    self._vp_scene.camera_location.copy() if self._vp_scene.camera_location is not None else None,
                    float(self._vp_scene.camera_lens),
                    str(self._vp_scene.camera_sensor_fit),
                    float(self._vp_scene.camera_sensor_width),
                    float(self._vp_scene.camera_sensor_height),
                    float(self._vp_scene.camera_clip_start),
                    self._vp_scene.dof_fstop,
                    self._vp_scene.dof_focus_point,
                )

        style = self._resolve_style_dict()
        precomputed_bonds, cmap_info = self._refresh_structure_annotations(style)
        r_scale, b_mode, b_col = self._effective_bonds_and_scale()

        _t_vp0 = time.perf_counter()
        vp = ViewportScene.from_neutral_dict(
            self._structure_cache,
            style=style,
            radius_scale=r_scale,
            bonds_mode=b_mode,
            bond_color=b_col,
            show_cell=bool(self.chk_show_cell.isChecked()),
            show_atoms=bool(self.chk_show_atoms.isChecked()),
            show_labels=bool(self.chk_labels.isChecked()),
            show_axes=bool(self.chk_show_axes.isChecked()),
            axes_labels=True,
            axes_pos=prev_axes_pos if prev_axes_pos is not None else (0.12, 0.86),
            legend_pos=prev_legend_pos if prev_legend_pos is not None else (0.03, 0.03),
            dark_backdrop=self._is_dark_backdrop(),
            selected_atoms=set(self._selected_atoms),
            show_selection_highlight=bool(self.chk_selection_outline.isChecked()),
            show_scale_bar=bool(self.chk_scale_bar.isChecked()),
            show_measure_overlay=bool(self.chk_selection_outline.isChecked()),
            selection_order=list(self._selection_order),
            colormap_info=cmap_info,
            show_cell_vectors=bool(self.chk_cell_vectors.isChecked()),
            show_legend=bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
            depth_fog=bool(self.chk_depth_fog.isChecked()) if hasattr(self, "chk_depth_fog") else False,
            precomputed_bonds=precomputed_bonds,
            bond_rules=self._active_bond_rules(),
            colorbar_pos=getattr(self, "_colorbar_pos", None),
        )
        _vp_build_ms = (time.perf_counter() - _t_vp0) * 1000.0
        if b_mode == "none" and len(vp.bond_i) == 0:
            self._traj_last_rebond_ms = 0.0
        else:
            self._traj_last_rebond_ms = _vp_build_ms
        self._traj_rebond_pending = False
        self._traj_bonds_stale = False
        raw_rs = self._structure_cache.get("radius_scales")
        self._vp_radius_scales = list(raw_rs) if isinstance(raw_rs, list) else None
        if prev_cam is not None:
            (
                vp.quat,
                vp.target,
                vp.ortho_scale,
                vp.camera_type,
                vp.camera_location,
                vp.camera_lens,
                vp.camera_sensor_fit,
                vp.camera_sensor_width,
                vp.camera_sensor_height,
                vp.camera_clip_start,
                vp.dof_fstop,
                vp.dof_focus_point,
            ) = prev_cam
        else:
            self._apply_view_to_viewport(vp)
        self._vp_scene = vp
        self._vp_base_radii = vp.radii / max(1e-4, float(r_scale))
        if self._key_light_azimuth is not None and self._key_light_elevation is not None:
            vp.key_light_azimuth = float(self._key_light_azimuth)
            vp.key_light_elevation = float(self._key_light_elevation)
        if hasattr(self.combo_palette, "set_structure_symbols") and vp.symbols:
            self.combo_palette.set_structure_symbols(list(vp.symbols))
        self._sync_dof_state(trigger_blender=False, clear_preview=False, redraw=False)

        self._refresh_element_chips()
        self._sync_selection_and_alphas(trigger_blender=False, sync_list=False)
        self._update_measurement_label()
        self._ensure_viewport_mounted()
        self._bump_preview_seq()
        self._raw_preview_pil = None
        self._review_active = False
        self._last_highres_render = None
        self.viewport.clear_blender_preview()
        self.viewport.set_scene(
            vp,
            res_w=self._res_w,
            res_h=self._res_h,
            dark_backdrop=self._is_dark_backdrop(),
            structure_summary=self._structure_summary,
            material_finish=self._current_finish_key(),
            backdrop_mode=self.backdrop_mode,
        )
        if self.canvas_stack.currentWidget() is not self.viewport:
            self.canvas_stack.setCurrentWidget(self.viewport)
        if hasattr(self, "_sync_camera_left_to_right"):
            self._sync_camera_left_to_right()
        self._sync_bottom_pills()
        if hasattr(self, "_sync_favorite_toolbar_states"):
            self._sync_favorite_toolbar_states()
        if record_undo:
            self._record_history_snapshot()
        if hasattr(self, "_bump_scene_state_rev"):
            self._bump_scene_state_rev()
        if trigger_preview:
            self._request_blender_preview()

    def _sync_key_light_ui(self, az: float, el: float) -> None:
        if hasattr(self, "key_light_hemisphere"):
            self.key_light_hemisphere.set_angles(az, el, emit_signal=False)
        if hasattr(self, "spin_key_azimuth"):
            self.spin_key_azimuth.blockSignals(True)
            self.spin_key_azimuth.setValue(float(az))
            self.spin_key_azimuth.blockSignals(False)
        if hasattr(self, "spin_key_elevation"):
            self.spin_key_elevation.blockSignals(True)
            self.spin_key_elevation.setValue(float(el))
            self.spin_key_elevation.blockSignals(False)
        if hasattr(self.combo_texture, "set_light_direction"):
            self.combo_texture.set_light_direction(az, el)
        if hasattr(self, "finish_gallery") and hasattr(self.finish_gallery, "set_light_direction"):
            self.finish_gallery.set_light_direction(az, el)

    def _apply_key_light_live(self, az: float, el: float) -> None:
        self._key_light_azimuth = float(az) % 360.0
        self._key_light_elevation = max(5.0, min(89.0, float(el)))
        self._sync_key_light_ui(self._key_light_azimuth, self._key_light_elevation)
        if self._vp_scene is not None:
            self._vp_scene.key_light_azimuth = self._key_light_azimuth
            self._vp_scene.key_light_elevation = self._key_light_elevation
            self._bump_preview_seq()
            self._raw_preview_pil = None
            self._review_active = False
            self.viewport.clear_blender_preview()
            self._sync_bottom_pills()
            self.viewport.update()

    def _on_key_light_dragged(self, az: float, el: float) -> None:
        self._apply_key_light_live(az, el)

    def _on_key_light_committed(self, az: float, el: float) -> None:
        self._apply_key_light_live(az, el)
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_key_light_spin_changed(self, _val: float) -> None:
        az = float(self.spin_key_azimuth.value())
        el = float(self.spin_key_elevation.value())
        self._apply_key_light_live(az, el)

    def _on_key_light_spin_committed(self, _val: float) -> None:
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_key_light_reset(self) -> None:
        self._key_light_azimuth = None
        self._key_light_elevation = None
        self._sync_key_light_ui(DEFAULT_KEY_LIGHT_AZIMUTH, DEFAULT_KEY_LIGHT_ELEVATION)
        if self._vp_scene is not None:
            self._vp_scene.key_light_azimuth = None
            self._vp_scene.key_light_elevation = None
            self._bump_preview_seq()
            self._raw_preview_pil = None
            self._review_active = False
            self.viewport.clear_blender_preview()
            self._sync_bottom_pills()
            self.viewport.update()
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_atom_style_changed(self, style_text: str) -> None:
        self.chk_show_atoms.blockSignals(True)
        self.chk_show_atoms.setChecked(True)
        self.chk_show_atoms.blockSignals(False)

        self.slider_scale.blockSignals(True)
        self.combo_bonds.blockSignals(True)
        if style_text == "Van der Waals":
            self.slider_scale.setValue(100)
            self.lbl_scale.setText("1.00×")
            self.combo_bonds.setCurrentText("none")
        elif style_text == "Licorice":
            self.slider_scale.setValue(45)
            self.lbl_scale.setText("0.45×")
            self.combo_bonds.setCurrentText("table")
        else:
            self.slider_scale.setValue(100)
            self.lbl_scale.setText("1.00×")
            self.combo_bonds.setCurrentText("style")
        self.slider_scale.blockSignals(False)
        self.combo_bonds.blockSignals(False)
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)

    def _on_scale_slider_changed(self, val: int) -> None:
        self.lbl_scale.setText(f"{val / 100.0:.2f}×")
        if self._vp_scene is not None and self._vp_base_radii is not None and len(self._vp_base_radii) == len(self._vp_scene.radii):
            self._vp_scene.radii = self._vp_base_radii * (val / 100.0)
            self._vp_scene._unified_bond_cache_key = None
            self._bump_preview_seq()
            self._raw_preview_pil = None
            self.viewport.clear_blender_preview()
            has_vecs = self._is_vp_vectors_active()
            self.viewport.mark_dirty(
                atoms=True,
                bonds=bool(len(self._vp_scene.bond_i) > 0 or has_vecs),
                glows=bool(self._vp_scene.light_sources),
            )
            self.viewport.update()
        else:
            if self._structure_cache is None:
                return
            self._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)

    def _on_scale_slider_released(self) -> None:
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_overlay_toggle_changed(self, *_args: Any) -> None:
        if self._vp_scene is not None:
            self._vp_scene.show_axes = bool(self.chk_show_axes.isChecked())
            self._vp_scene.show_scale_bar = bool(self.chk_scale_bar.isChecked())
            if not self._vp_scene.show_axes:
                self.viewport._axes_hit_rect = None
            if not self._vp_scene.show_scale_bar:
                self.viewport._scale_bar_hit_rect = None
            self._vp_scene.show_labels = bool(self.chk_labels.isChecked())
            if hasattr(self, "chk_show_legend"):
                self._vp_scene.show_legend = bool(self.chk_show_legend.isChecked())
            if hasattr(self, "chk_depth_fog"):
                self._vp_scene.depth_fog = bool(self.chk_depth_fog.isChecked())
            self.viewport._overlay.update()
            self.viewport.update()
            if hasattr(self, "_reposition_canvas_overlays"):
                self._reposition_canvas_overlays()
            self._record_history_snapshot()

    def _on_annotation_moved(self) -> None:
        if self._vp_scene is not None:
            # Viewport annotations are normalized (no ``probe_id``); carry probe links over by identity key
            probe_links = {
                self._annotation_dedup_key(a): a["probe_id"]
                for a in self._annotations
                if isinstance(a, dict) and "probe_id" in a
            }
            moved = copy.deepcopy(getattr(self._vp_scene, "annotations", []))
            for ann in moved:
                pid = probe_links.get(self._annotation_dedup_key(ann)) if isinstance(ann, dict) else None
                if pid is not None:
                    ann["probe_id"] = pid
            self._annotations = moved
            self._record_history_snapshot()

    def _refresh_vector_sources_combo(self, *, preserve_existing: bool = False) -> None:
        if not hasattr(self, "combo_vectors"):
            return
        cur = self.combo_vectors.currentText().strip()
        std_items = ["none", "forces", "magmoms", "momenta", "displacement"]
        std_low = {s.lower() for s in std_items}
        custom_items: list[str] = []
        if preserve_existing:
            for i in range(self.combo_vectors.count()):
                ks = self.combo_vectors.itemText(i).strip()
                if ks and ks.lower() not in std_low and ks not in custom_items:
                    custom_items.append(ks)
        frames_to_scan: list[dict[str, Any]] = []
        if isinstance(self._structure_cache, dict):
            frames_to_scan.append(self._structure_cache)
        if not preserve_existing and isinstance(getattr(self, "_trajectory_frames", None), list):
            frames_to_scan.extend(f for f in self._trajectory_frames if isinstance(f, dict))
        for src_frame in frames_to_scan:
            nested = src_frame.get("vectors")
            if isinstance(nested, dict):
                for k in nested.keys():
                    ks = str(k).strip()
                    if ks and ks.lower() not in std_low and ks not in custom_items:
                        custom_items.append(ks)
        all_items = std_items + sorted(custom_items)
        self.combo_vectors.blockSignals(True)
        self.combo_vectors.clear()
        self.combo_vectors.addItems(all_items)
        if cur:
            idx = self.combo_vectors.findText(cur, Qt.MatchFlag.MatchFixedString)
            if idx >= 0:
                self.combo_vectors.setCurrentIndex(idx)
            else:
                self.combo_vectors.setCurrentIndex(0)
        self.combo_vectors.blockSignals(False)

    # ---- Color by Property ----

    _COLOR_BY_LABELS: ClassVar[dict[str, str]] = {"z": "Z Height", "cn": "CN", "fnorm": "|F| (Force)", "magmom": "Magmom"}
    _COLOR_BY_DEFAULT_STATE: ClassVar[dict[str, Any]] = {
        "column": "none",
        "cmap": "cividis",
        "scope": "all",
        "global_range": True,
        "vmin": "",
        "vmax": "",
    }

    def _color_by_column(self) -> str:
        combo = getattr(self, "combo_color_by", None)
        if combo is None:
            return "none"
        key = combo.currentData()
        return str(key) if key else "none"

    def _color_by_scope(self) -> str:
        """Current scope: ``all`` / ``selected`` / ``unselected`` or ``@<named selection>``."""
        combo = getattr(self, "combo_color_by_scope", None)
        if combo is None:
            return "all"
        return normalize_scope(combo.currentText())

    @staticmethod
    def _find_scope_index(combo: Any, text: str) -> int:
        # Built-in scopes match case-insensitively; selection names are case-sensitive.
        flags = Qt.MatchFlag.MatchFixedString
        if text.startswith("@"):
            flags |= Qt.MatchFlag.MatchCaseSensitive
        return combo.findText(text, flags)

    def _refresh_color_by_scopes(self) -> None:
        """List the loaded structure's named selections as ``@name`` scopes, keeping the current choice."""
        combo = getattr(self, "combo_color_by_scope", None)
        if combo is None:
            return
        struct = getattr(self, "_structure_cache", None)
        raw = struct.get("named_selections") if isinstance(struct, dict) else None
        names = [f"@{k}" for k in raw] if isinstance(raw, dict) else []
        cur = combo.currentText()
        if cur.startswith("@") and cur not in names:
            # Keep a chosen selection whose step is disabled so re-enabling restores the coloring.
            names.append(cur)
        existing = [combo.itemText(i) for i in range(combo.count())]
        base = [t for t in existing if not t.startswith("@")]
        if existing == base + names:
            return
        prev = combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItems(base + names)
            combo.setCurrentIndex(max(0, self._find_scope_index(combo, cur)))
        finally:
            combo.blockSignals(prev)

    def _color_by_state(self) -> dict[str, Any]:
        """Serializable Color-by-Property widget state (undo/redo, sessions, render cache key)."""
        if not hasattr(self, "combo_color_by"):
            return dict(self._COLOR_BY_DEFAULT_STATE)
        return {
            "column": self._color_by_column(),
            "cmap": self.combo_z_colormap.currentText().strip().lower(),
            "scope": self._color_by_scope(),
            "global_range": bool(self.chk_color_by_global.isChecked()),
            "vmin": self.edit_color_by_min.text().strip(),
            "vmax": self.edit_color_by_max.text().strip(),
        }

    def _set_color_by_state(self, state: dict[str, Any]) -> None:
        """Restore Color-by-Property widgets without emitting change signals."""
        if not hasattr(self, "combo_color_by"):
            return
        st = {**self._COLOR_BY_DEFAULT_STATE, **(state or {})}
        widgets = (
            self.combo_color_by,
            self.combo_z_colormap,
            self.combo_color_by_scope,
            self.chk_color_by_global,
            self.edit_color_by_min,
            self.edit_color_by_max,
        )
        prev = [w.blockSignals(True) for w in widgets]
        try:
            col = str(st["column"] or "none")
            idx = self.combo_color_by.findData(col)
            if idx < 0 and col != "none":
                self.combo_color_by.addItem(self._COLOR_BY_LABELS.get(col, col), col)
                idx = self.combo_color_by.findData(col)
            self.combo_color_by.setCurrentIndex(max(0, idx))
            cm_idx = self.combo_z_colormap.findText(str(st["cmap"]).strip().lower())
            if cm_idx >= 0:
                self.combo_z_colormap.setCurrentIndex(cm_idx)
            scope_txt = str(st["scope"] or "all").strip()
            sc_idx = self._find_scope_index(self.combo_color_by_scope, scope_txt)
            if sc_idx < 0 and scope_txt.startswith("@"):
                # Named selection not evaluated yet (e.g. restoring before re-inspect): keep the choice.
                self.combo_color_by_scope.addItem(scope_txt)
                sc_idx = self.combo_color_by_scope.count() - 1
            self.combo_color_by_scope.setCurrentIndex(max(0, sc_idx))
            self.chk_color_by_global.setChecked(bool(st["global_range"]))
            self.edit_color_by_min.setText(str(st["vmin"] or ""))
            self.edit_color_by_max.setText(str(st["vmax"] or ""))
        finally:
            for w, was_blocked in zip(widgets, prev):
                w.blockSignals(was_blocked)
        self._sync_color_by_controls_enabled()

    def _apply_legacy_z_colormap(self, cmap_name: str) -> None:
        """Map a legacy ``z_colormap`` value onto Color by Property (``none`` turns coloring off)."""
        name = str(cmap_name or "none").strip().lower()
        if name in ("", "none"):
            self._set_color_by_state({**self._color_by_state(), "column": "none"})
        elif hasattr(self, "combo_z_colormap") and self.combo_z_colormap.findText(name) >= 0:
            self._set_color_by_state({**self._color_by_state(), "column": "z", "cmap": name})

    def _refresh_color_by_columns(self) -> None:
        """Repopulate the column picker from the loaded structure, keeping the current column if still valid."""
        combo = getattr(self, "combo_color_by", None)
        if combo is None:
            return
        cur = self._color_by_column()
        self._color_by_range_cache = None  # new frames/structure: recompute the trajectory-wide range
        struct = getattr(self, "_structure_cache", None)
        cols = available_color_by_columns(struct) if isinstance(struct, dict) else []
        if not cols:
            cols = [resolve_color_by_column({}, "z"), resolve_color_by_column({}, "cn")]
        prev = combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem("None", "none")
            for c in cols:
                combo.addItem(self._COLOR_BY_LABELS.get(c.key, c.key), c.key)
            idx = combo.findData(cur)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
        finally:
            combo.blockSignals(prev)
        self._refresh_color_by_scopes()
        self._sync_color_by_controls_enabled()

    def _sync_color_by_controls_enabled(self) -> None:
        if not hasattr(self, "chk_color_by_global"):
            return
        active = self._color_by_column() != "none"
        for w in (self.combo_color_by_scope, self.edit_color_by_min, self.edit_color_by_max):
            w.setEnabled(active)
        frames = getattr(self, "_trajectory_frames", None)
        self.chk_color_by_global.setEnabled(
            active and isinstance(frames, (list, tuple, FrameStore, _LazyFrameSequence)) and len(frames) > 1
        )

    def _on_color_by_column_changed(self, *_args: Any) -> None:
        key = self._color_by_column()
        struct = getattr(self, "_structure_cache", None)
        if key != "none" and isinstance(struct, dict):
            try:
                signed = resolve_color_by_column(struct, key).signed
            except ValueError:
                signed = False
            cm = self.combo_z_colormap.currentText().strip().lower()
            # Signed quantities read best on a diverging map, magnitudes on a sequential one.
            target = "teal_burgundy" if signed and cm not in DIVERGING_COLORMAPS else (
                "cividis" if not signed and cm in DIVERGING_COLORMAPS else cm
            )
            if target != cm:
                prev = self.combo_z_colormap.blockSignals(True)
                self.combo_z_colormap.setCurrentText(target)
                self.combo_z_colormap.blockSignals(prev)
        self._sync_color_by_controls_enabled()
        self._on_display_control_changed()

    def _on_color_by_colormap_changed(self, *_args: Any) -> None:
        # Legacy Z-Colormap behavior: picking a colormap while coloring is off colors by Z height.
        if self._color_by_column() == "none":
            idx = self.combo_color_by.findData("z")
            if idx >= 0:
                prev = self.combo_color_by.blockSignals(True)
                self.combo_color_by.setCurrentIndex(idx)
                self.combo_color_by.blockSignals(prev)
            self._sync_color_by_controls_enabled()
        self._on_display_control_changed()

    def _color_by_cn_values(self, struct: dict[str, Any]) -> list[float] | None:
        """Coordination numbers of ``struct`` cached on (symbols, positions, cell, pbc, ghosts)."""
        syms = struct.get("symbols", [])
        pos = np.ascontiguousarray(np.asarray(struct.get("positions", []), dtype=np.float64))
        key = (
            hash(tuple(syms)),
            hash(pos.tobytes()),
            json.dumps(struct.get("cell") if struct.get("has_cell") else None, default=str),
            json.dumps(struct.get("pbc"), default=str),
            struct.get("ghost_start_index"),
            json.dumps(rules.to_dict() if (rules := self._active_bond_rules()) is not None else None, sort_keys=True),
        )
        cache = getattr(self, "_color_by_cn_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        vals = color_by_values(struct, "cn", bond_rules=rules).tolist()
        self._color_by_cn_cache = (key, vals)
        return vals

    def _color_by_global_range(self, column: str) -> tuple[float, float] | None:
        frames = getattr(self, "_trajectory_frames", None)
        if not (
            hasattr(self, "chk_color_by_global")
            and self.chk_color_by_global.isChecked()
            and isinstance(frames, (list, tuple, FrameStore, _LazyFrameSequence))
            and len(frames) > 1
        ):
            return None
        rules = self._active_bond_rules()
        rules_key = json.dumps(rules.to_dict() if rules is not None else None, sort_keys=True)
        cache = getattr(self, "_color_by_range_cache", None)
        if cache is not None and cache[0] is frames and cache[1] == (len(frames), column, rules_key):
            return cache[2]
        rng = global_color_by_range(frames, column, bond_rules=rules)
        self._color_by_range_cache = (frames, (len(frames), column, rules_key), rng)
        return rng

    def _active_bond_rules(self) -> BondRules | None:
        """The document's bond rules, shared by bonds, polyhedra, CN coloring and ``cn`` queries."""
        doc = getattr(self, "doc", None)
        return doc.bond_rules if doc is not None else None

    def _compute_color_by(self, struct: dict[str, Any]) -> ColorByResult | None:
        """Property colors for ``struct`` from the current widgets (``None`` when off or column absent)."""
        key = self._color_by_column()
        if key == "none" or not isinstance(struct, dict):
            return None
        scope = self._color_by_scope()
        # Recorded even when the column is absent so selection changes do not re-trigger rebuilds.
        self._color_by_colored_selection = (
            frozenset(self._selected_atoms) if scope in ("selected", "unselected") else None
        )
        try:
            col = resolve_color_by_column(struct, key)
        except ValueError:
            return None
        cn_vals = self._color_by_cn_values(struct) if col.key == "cn" else None
        try:
            values = color_by_values(struct, col.key, cn_values=cn_vals)
        except ValueError:
            return None
        try:
            res = compute_property_colors(
                struct,
                col.key,
                self.combo_z_colormap.currentText().strip().lower(),
                scope=scope,
                selected=self._selected_atoms,
                vmin=self._parse_optional_float(self.edit_color_by_min),
                vmax=self._parse_optional_float(self.edit_color_by_max),
                value_range=self._color_by_global_range(col.key),
                values=values,
            )
        except ValueError:
            if not scope.startswith("@"):
                raise
            # Scope names a selection this structure does not define (step disabled or removed).
            return None
        return res

    @staticmethod
    def _color_by_colormap_info(res: ColorByResult | None) -> tuple[str, float, float, str] | None:
        # No colorbar when the scope colors nothing (e.g. "Selected" with an empty selection).
        if res is None or not any(res.colors):
            return None
        return (res.cmap, res.lo, res.hi, res.column.title)

    @staticmethod
    def _store_color_by(struct: dict[str, Any], res: ColorByResult | None) -> bool:
        """Write (or clear) ``color_by_colors`` / ``color_by`` on ``struct``; return True if it changed."""
        if res is None:
            changed = "color_by_colors" in struct or "color_by" in struct
            struct.pop("color_by_colors", None)
            struct.pop("color_by", None)
            return changed
        meta = res.meta()
        if struct.get("color_by_colors") == res.colors and struct.get("color_by") == meta:
            return False
        struct["color_by_colors"] = res.colors
        struct["color_by"] = meta
        return True

    def _color_by_selection_stale(self) -> bool:
        """True when a ``selected``/``unselected`` scope was colored for a different selection."""
        if self._color_by_column() == "none" or not hasattr(self, "combo_color_by_scope"):
            return False
        if self._color_by_scope() not in ("selected", "unselected"):
            return False
        return getattr(self, "_color_by_colored_selection", None) != frozenset(self._selected_atoms)

    def _refresh_vector_color_btn(self) -> None:
        if not hasattr(self, "btn_vector_color"):
            return
        hx = str(getattr(self, "_vector_custom_color", "") or "").strip()
        if hx.startswith("#") and len(hx) == 7:
            self.btn_vector_color.setText(hx.upper())
            self.btn_vector_color.setStyleSheet(f"border-left: 6px solid {hx.upper()};")
        else:
            self.btn_vector_color.setText("Auto")
            self.btn_vector_color.setStyleSheet("")

    @staticmethod
    def _parse_optional_float(widget: Any) -> float | None:
        if widget is None:
            return None
        txt = str(widget.text() or "").strip()
        if not txt:
            return None
        try:
            val = float(txt)
        except ValueError:
            return None
        return val if np.isfinite(val) else None

    @staticmethod
    def _format_vector_scale_label(val: float) -> str:
        if abs(val - round(val, 2)) < 1e-6 and 0.01 <= val < 100.0:
            return f"{val:.2f}×"
        return f"{val:.4g}×"

    @staticmethod
    def _format_vector_radius_label(val: float) -> str:
        if abs(val - round(val, 2)) < 1e-6 and 0.01 <= val < 100.0:
            return f"{val:.2f} Å"
        return f"{val:.4g} Å"

    def _has_nondefault_vectors_ui(self) -> bool:
        if not hasattr(self, "combo_vectors"):
            return False
        if self.combo_vectors.currentText().strip().lower() != "none":
            return True
        ex_sc = getattr(self, "_vector_exact_scale", None)
        if ex_sc is not None:
            if abs(float(ex_sc) - 1.0) > 1e-12:
                return True
        elif hasattr(self, "slider_vector_scale") and self.slider_vector_scale.value() != 100:
            return True
        if hasattr(self, "combo_vector_norm") and self.combo_vector_norm.currentText().strip().lower() != "median":
            return True
        if hasattr(self, "combo_vector_anchor") and self.combo_vector_anchor.currentText().strip().lower() != "tail":
            return True
        ex_mn = getattr(self, "_vector_exact_min_norm", None)
        if ex_mn is not None:
            if abs(float(ex_mn) - 0.001) > 1e-12:
                return True
        elif hasattr(self, "spin_vector_min_norm") and abs(float(self.spin_vector_min_norm.value()) - 0.001) > 1e-4:
            return True
        ex_ml = getattr(self, "_vector_exact_max_len", None)
        if ex_ml is not None:
            if abs(float(ex_ml) - 3.5) > 1e-12:
                return True
        elif hasattr(self, "spin_vector_max_len") and abs(float(self.spin_vector_max_len.value()) - 3.5) > 1e-2:
            return True
        if getattr(self, "_vector_exact_shaft_radius", None) is not None:
            return True
        if getattr(self, "_vector_exact_head_radius", None) is not None:
            return True
        ex_hf = getattr(self, "_vector_exact_head_fraction", None)
        if ex_hf is not None:
            if abs(float(ex_hf) - 0.28) > 1e-12:
                return True
        elif hasattr(self, "slider_vector_head_fraction") and self.slider_vector_head_fraction.value() != 28:
            return True
        if str(getattr(self, "_vector_custom_color", "") or "").strip():
            return True
        if hasattr(self, "combo_vector_colormap") and self.combo_vector_colormap.currentText().strip().lower() != "none":
            return True
        if self._parse_optional_float(getattr(self, "edit_vector_vmin", None)) is not None:
            return True
        if self._parse_optional_float(getattr(self, "edit_vector_vmax", None)) is not None:
            return True
        return False

    def _current_vectors_cfg(self) -> dict[str, Any]:
        raw_src = self.combo_vectors.currentText().strip() if hasattr(self, "combo_vectors") else "none"
        low_src = raw_src.lower() or "none"
        ex_sc = getattr(self, "_vector_exact_scale", None)
        if ex_sc is not None:
            eff_scale = float(ex_sc)
        elif hasattr(self, "slider_vector_scale"):
            eff_scale = round(self.slider_vector_scale.value() / 100.0, 2)
        else:
            eff_scale = 1.0
        cfg: dict[str, Any] = {
            "enabled": low_src != "none",
            "scale": eff_scale,
        }
        if low_src in ("none", "forces", "magmoms", "momenta", "displacement"):
            cfg["mode"] = low_src
        else:
            cfg["mode"] = "custom"
            cfg["source"] = raw_src
        if hasattr(self, "combo_vector_norm"):
            cfg["normalization"] = self.combo_vector_norm.currentText().strip().lower() or "median"
        if hasattr(self, "combo_vector_anchor"):
            cfg["anchor"] = self.combo_vector_anchor.currentText().strip().lower() or "tail"
        ex_mn = getattr(self, "_vector_exact_min_norm", None)
        if ex_mn is not None:
            cfg["min_norm"] = float(ex_mn)
        elif hasattr(self, "spin_vector_min_norm"):
            cfg["min_norm"] = round(max(0.0, float(self.spin_vector_min_norm.value())), 4)
        ex_ml = getattr(self, "_vector_exact_max_len", None)
        if ex_ml is not None:
            cfg["max_len"] = float(ex_ml)
        elif hasattr(self, "spin_vector_max_len"):
            cfg["max_len"] = round(max(0.10, float(self.spin_vector_max_len.value())), 2)
        ex_sr = getattr(self, "_vector_exact_shaft_radius", None)
        if ex_sr is not None:
            cfg["shaft_radius"] = float(ex_sr)
        ex_hr = getattr(self, "_vector_exact_head_radius", None)
        if ex_hr is not None:
            cfg["head_radius"] = float(ex_hr)
        ex_hf = getattr(self, "_vector_exact_head_fraction", None)
        if ex_hf is not None:
            cfg["head_fraction"] = float(ex_hf)
        elif hasattr(self, "slider_vector_head_fraction"):
            cfg["head_fraction"] = round(max(0.05, min(0.95, self.slider_vector_head_fraction.value() / 100.0)), 2)
        hx = str(getattr(self, "_vector_custom_color", "") or "").strip()
        if hx.startswith("#") and len(hx) == 7:
            cfg["color"] = hx.upper()
        if hasattr(self, "combo_vector_colormap"):
            cfg["colormap"] = self.combo_vector_colormap.currentText().strip().lower() or "none"
        vmin = self._parse_optional_float(getattr(self, "edit_vector_vmin", None))
        vmax = self._parse_optional_float(getattr(self, "edit_vector_vmax", None))
        if vmin is not None and vmax is not None and vmax < vmin:
            vmax = vmin
            edit_vmax = getattr(self, "edit_vector_vmax", None)
            if edit_vmax is not None:
                edit_vmax.blockSignals(True)
                edit_vmax.setText(str(vmax))
                edit_vmax.blockSignals(False)
        if vmin is not None:
            cfg["vmin"] = float(vmin)
        if vmax is not None:
            cfg["vmax"] = float(vmax)
        return cfg

    def _apply_vectors_style_dict(self, vec_cfg: dict[str, Any] | None, *, partial: bool = False) -> None:
        if not hasattr(self, "combo_vectors"):
            return
        cfg = vec_cfg if isinstance(vec_cfg, dict) else {}
        widgets = [
            w
            for w in (
                self.combo_vectors,
                getattr(self, "slider_vector_scale", None),
                getattr(self, "combo_vector_norm", None),
                getattr(self, "combo_vector_anchor", None),
                getattr(self, "spin_vector_min_norm", None),
                getattr(self, "spin_vector_max_len", None),
                getattr(self, "slider_vector_shaft_radius", None),
                getattr(self, "slider_vector_head_radius", None),
                getattr(self, "slider_vector_head_fraction", None),
                getattr(self, "combo_vector_colormap", None),
                getattr(self, "edit_vector_vmin", None),
                getattr(self, "edit_vector_vmax", None),
            )
            if w is not None
        ]
        for w in widgets:
            w.blockSignals(True)
        try:
            if not partial or any(k in cfg for k in ("enabled", "mode", "source")):
                enabled = cfg.get("enabled")
                mode = str(cfg.get("mode", "none" if not partial else "") or "").strip().lower()
                source = str(cfg.get("source") or "").strip()
                if enabled is False or (enabled is None and mode == "none"):
                    target_sel = "none"
                elif source:
                    target_sel = source
                elif mode in ("forces", "momenta", "magmoms", "displacement"):
                    target_sel = mode
                elif mode == "custom":
                    nested_v = self._structure_cache.get("vectors") if isinstance(self._structure_cache, dict) else None
                    if isinstance(nested_v, dict) and nested_v:
                        target_sel = str(next(iter(nested_v.keys())))
                    else:
                        target_sel = "none"
                elif enabled is True and partial:
                    cur_txt = self.combo_vectors.currentText().strip()
                    if cur_txt and cur_txt.lower() != "none":
                        target_sel = cur_txt
                    else:
                        nested_v = self._structure_cache.get("vectors") if isinstance(self._structure_cache, dict) else None
                        target_sel = str(next(iter(nested_v.keys()))) if (isinstance(nested_v, dict) and nested_v) else "none"
                else:
                    target_sel = "none"
                idx = self.combo_vectors.findText(target_sel, Qt.MatchFlag.MatchFixedString)
                if idx < 0 and target_sel and target_sel.lower() != "none":
                    self.combo_vectors.addItem(target_sel)
                    idx = self.combo_vectors.findText(target_sel, Qt.MatchFlag.MatchFixedString)
                self.combo_vectors.setCurrentIndex(max(0, idx))

            if not partial or "scale" in cfg:
                if "scale" in cfg and cfg["scale"] is not None:
                    sc_f = max(1e-12, float(cfg["scale"]))
                    self._vector_exact_scale = sc_f
                    v_scale = max(20, min(300, int(round(max(0.2, min(3.0, sc_f)) * 100.0))))
                    self.slider_vector_scale.setValue(v_scale)
                    self.lbl_vector_scale.setText(self._format_vector_scale_label(sc_f))
                else:
                    self._vector_exact_scale = None
                    self.slider_vector_scale.setValue(100)
                    self.lbl_vector_scale.setText("1.00×")

            if hasattr(self, "combo_vector_norm") and (not partial or "normalization" in cfg):
                n_val = str(cfg.get("normalization", "median") or "median").strip().lower()
                ni = self.combo_vector_norm.findText(n_val, Qt.MatchFlag.MatchFixedString)
                self.combo_vector_norm.setCurrentIndex(max(0, ni))
            if hasattr(self, "combo_vector_anchor") and (not partial or "anchor" in cfg):
                a_val = str(cfg.get("anchor", "tail") or "tail").strip().lower()
                ai = self.combo_vector_anchor.findText(a_val, Qt.MatchFlag.MatchFixedString)
                self.combo_vector_anchor.setCurrentIndex(max(0, ai))
            if hasattr(self, "spin_vector_min_norm") and (not partial or "min_norm" in cfg):
                if "min_norm" in cfg and cfg["min_norm"] is not None:
                    mn_f = max(0.0, float(cfg["min_norm"]))
                    self._vector_exact_min_norm = mn_f
                    self.spin_vector_min_norm.setValue(max(0.0, min(100.0, mn_f)))
                else:
                    self._vector_exact_min_norm = None
                    self.spin_vector_min_norm.setValue(0.001)
            if hasattr(self, "spin_vector_max_len") and (not partial or "max_len" in cfg):
                if "max_len" in cfg and cfg["max_len"] is not None:
                    ml_f = max(1e-12, float(cfg["max_len"]))
                    self._vector_exact_max_len = ml_f
                    self.spin_vector_max_len.setValue(max(0.10, min(50.0, ml_f)))
                else:
                    self._vector_exact_max_len = None
                    self.spin_vector_max_len.setValue(3.5)
            if hasattr(self, "slider_vector_shaft_radius") and (not partial or "shaft_radius" in cfg):
                if "shaft_radius" in cfg and cfg["shaft_radius"] is not None:
                    sr_f = max(1e-6, float(cfg["shaft_radius"]))
                    self._vector_exact_shaft_radius = sr_f
                    sr = max(2, min(30, int(round(max(0.02, min(0.30, sr_f)) * 100.0))))
                    self.slider_vector_shaft_radius.setValue(sr)
                    self.lbl_vector_shaft_radius.setText(self._format_vector_radius_label(sr_f))
                else:
                    self._vector_exact_shaft_radius = None
                    self.slider_vector_shaft_radius.setValue(10)
                    self.lbl_vector_shaft_radius.setText("Auto")
            if hasattr(self, "slider_vector_head_radius") and (not partial or "head_radius" in cfg):
                if "head_radius" in cfg and cfg["head_radius"] is not None:
                    hr_f = max(1e-6, float(cfg["head_radius"]))
                    self._vector_exact_head_radius = hr_f
                    hr = max(4, min(60, int(round(max(0.04, min(0.60, hr_f)) * 100.0))))
                    self.slider_vector_head_radius.setValue(hr)
                    self.lbl_vector_head_radius.setText(self._format_vector_radius_label(hr_f))
                else:
                    self._vector_exact_head_radius = None
                    self.slider_vector_head_radius.setValue(20)
                    self.lbl_vector_head_radius.setText("Auto")
            if hasattr(self, "slider_vector_head_fraction") and (not partial or "head_fraction" in cfg):
                if "head_fraction" in cfg and cfg["head_fraction"] is not None:
                    hf_f = max(1e-9, min(1.0 - 1e-9, float(cfg["head_fraction"])))
                    self._vector_exact_head_fraction = hf_f
                    hf = max(10, min(60, int(round(max(0.10, min(0.60, hf_f)) * 100.0))))
                    self.slider_vector_head_fraction.setValue(hf)
                    pct = hf_f * 100.0
                    self.lbl_vector_head_fraction.setText(
                        f"{int(round(pct))}%" if abs(pct - round(pct)) < 1e-4 else f"{pct:.3g}%"
                    )
                else:
                    self._vector_exact_head_fraction = None
                    self.slider_vector_head_fraction.setValue(28)
                    self.lbl_vector_head_fraction.setText("28%")
            if not partial or "color" in cfg:
                raw_col = str(cfg.get("color", "") or "").strip().upper()
                self._vector_custom_color = raw_col if (raw_col.startswith("#") and len(raw_col) == 7) else ""
                self._refresh_vector_color_btn()
            if hasattr(self, "combo_vector_colormap") and (not partial or "colormap" in cfg):
                cm_val = str(cfg.get("colormap", "none") or "none").strip().lower()
                ci = self.combo_vector_colormap.findText(cm_val, Qt.MatchFlag.MatchFixedString)
                self.combo_vector_colormap.setCurrentIndex(max(0, ci))
            if hasattr(self, "edit_vector_vmin") and (not partial or "vmin" in cfg):
                vmin = cfg.get("vmin")
                self.edit_vector_vmin.setText("" if vmin is None else str(vmin))
            if hasattr(self, "edit_vector_vmax") and (not partial or "vmax" in cfg):
                vmax = cfg.get("vmax")
                self.edit_vector_vmax.setText("" if vmax is None else str(vmax))
        finally:
            for w in widgets:
                w.blockSignals(False)

    def _is_vp_vectors_active(self) -> bool:
        if self._vp_scene is None or getattr(self._vp_scene, "vectors", None) is None:
            return False
        if not bool(getattr(self._vp_scene, "vector_enabled", False)):
            return False
        vm = str(getattr(self._vp_scene, "vector_mode", "none") or "none").strip().lower()
        vs = str(getattr(self._vp_scene, "vector_source", "") or "").strip()
        return vm != "none" or bool(vs)

    def _mark_vector_dirty(self) -> None:
        self._bump_preview_seq()
        self._raw_preview_pil = None
        self.viewport.clear_blender_preview()
        if self._is_vp_vectors_active():
            self.viewport.mark_dirty(bonds=True, poly=True)
            self.viewport.update()

    def _on_vector_scale_changed(self, val: int) -> None:
        sc = round(max(1e-12, val / 100.0), 2)
        self._vector_exact_scale = sc
        self.lbl_vector_scale.setText(self._format_vector_scale_label(sc))
        if self._structure_cache is None:
            return
        if self._vp_scene is not None:
            self._vp_scene.vector_scale = max(1e-12, sc)
            self._mark_vector_dirty()

    def _on_vector_scale_entered(self, val: float) -> None:
        if not np.isfinite(val) or val <= 0.0:
            return
        sc = float(val)
        self._vector_exact_scale = sc
        self.slider_vector_scale.blockSignals(True)
        self.slider_vector_scale.setValue(max(20, min(300, int(round(max(0.2, min(3.0, sc)) * 100.0)))))
        self.slider_vector_scale.blockSignals(False)
        self.lbl_vector_scale.setText(self._format_vector_scale_label(sc))
        if self._structure_cache is not None and self._vp_scene is not None:
            self._vp_scene.vector_scale = sc
            self._mark_vector_dirty()
        self._on_vector_scale_released()

    def _on_vector_scale_reset(self) -> None:
        self._vector_exact_scale = None
        self.slider_vector_scale.blockSignals(True)
        self.slider_vector_scale.setValue(100)
        self.slider_vector_scale.blockSignals(False)
        self.lbl_vector_scale.setText("1.00×")
        if self._structure_cache is not None and self._vp_scene is not None:
            self._vp_scene.vector_scale = 1.0
            self._mark_vector_dirty()
        self._on_vector_scale_released()

    def _on_vector_shaft_radius_changed(self, val: int) -> None:
        r = round(max(0.01, val / 100.0), 2)
        self._vector_exact_shaft_radius = r
        self.lbl_vector_shaft_radius.setText(self._format_vector_radius_label(r))
        if self._structure_cache is None or self._vp_scene is None:
            return
        self._vp_scene.vector_shaft_radius = r
        self._mark_vector_dirty()

    def _on_vector_shaft_radius_entered(self, val: float) -> None:
        if not np.isfinite(val) or val <= 0.0:
            return
        r = float(val)
        self._vector_exact_shaft_radius = r
        self.slider_vector_shaft_radius.blockSignals(True)
        self.slider_vector_shaft_radius.setValue(max(2, min(30, int(round(max(0.02, min(0.30, r)) * 100.0)))))
        self.slider_vector_shaft_radius.blockSignals(False)
        self.lbl_vector_shaft_radius.setText(self._format_vector_radius_label(r))
        if self._structure_cache is not None and self._vp_scene is not None:
            self._vp_scene.vector_shaft_radius = r
            self._mark_vector_dirty()
        self._on_vector_scale_released()

    def _on_vector_shaft_radius_reset(self) -> None:
        self._vector_exact_shaft_radius = None
        self.slider_vector_shaft_radius.blockSignals(True)
        self.slider_vector_shaft_radius.setValue(10)
        self.slider_vector_shaft_radius.blockSignals(False)
        self.lbl_vector_shaft_radius.setText("Auto")
        if self._structure_cache is not None and self._vp_scene is not None:
            self._vp_scene.vector_shaft_radius = None
            self._mark_vector_dirty()
        self._on_vector_scale_released()

    def _on_vector_head_radius_changed(self, val: int) -> None:
        r = round(max(0.02, val / 100.0), 2)
        self._vector_exact_head_radius = r
        self.lbl_vector_head_radius.setText(self._format_vector_radius_label(r))
        if self._structure_cache is None or self._vp_scene is None:
            return
        self._vp_scene.vector_head_radius = r
        self._mark_vector_dirty()

    def _on_vector_head_radius_entered(self, val: float) -> None:
        if not np.isfinite(val) or val <= 0.0:
            return
        r = float(val)
        self._vector_exact_head_radius = r
        self.slider_vector_head_radius.blockSignals(True)
        self.slider_vector_head_radius.setValue(max(4, min(60, int(round(max(0.04, min(0.60, r)) * 100.0)))))
        self.slider_vector_head_radius.blockSignals(False)
        self.lbl_vector_head_radius.setText(self._format_vector_radius_label(r))
        if self._structure_cache is not None and self._vp_scene is not None:
            self._vp_scene.vector_head_radius = r
            self._mark_vector_dirty()
        self._on_vector_scale_released()

    def _on_vector_head_radius_reset(self) -> None:
        self._vector_exact_head_radius = None
        self.slider_vector_head_radius.blockSignals(True)
        self.slider_vector_head_radius.setValue(20)
        self.slider_vector_head_radius.blockSignals(False)
        self.lbl_vector_head_radius.setText("Auto")
        if self._structure_cache is not None and self._vp_scene is not None:
            self._vp_scene.vector_head_radius = None
            self._mark_vector_dirty()
        self._on_vector_scale_released()

    def _on_vector_head_fraction_changed(self, val: int) -> None:
        frac = round(max(0.05, min(0.95, val / 100.0)), 2)
        self._vector_exact_head_fraction = frac
        self.lbl_vector_head_fraction.setText(f"{val}%")
        if self._structure_cache is None or self._vp_scene is None:
            return
        self._vp_scene.vector_head_fraction = frac
        self._mark_vector_dirty()

    def _on_vector_head_fraction_entered(self, val: float) -> None:
        if not np.isfinite(val):
            return
        frac = float(val) if val <= 1.0 else float(val) / 100.0
        if not (0.0 < frac < 1.0):
            return
        self._vector_exact_head_fraction = frac
        self.slider_vector_head_fraction.blockSignals(True)
        self.slider_vector_head_fraction.setValue(max(10, min(60, int(round(max(0.10, min(0.60, frac)) * 100.0)))))
        self.slider_vector_head_fraction.blockSignals(False)
        pct = frac * 100.0
        self.lbl_vector_head_fraction.setText(
            f"{int(round(pct))}%" if abs(pct - round(pct)) < 1e-4 else f"{pct:.3g}%"
        )
        if self._structure_cache is not None and self._vp_scene is not None:
            self._vp_scene.vector_head_fraction = frac
            self._mark_vector_dirty()
        self._on_vector_scale_released()

    def _on_vector_head_fraction_reset(self) -> None:
        self._vector_exact_head_fraction = None
        self.slider_vector_head_fraction.blockSignals(True)
        self.slider_vector_head_fraction.setValue(28)
        self.slider_vector_head_fraction.blockSignals(False)
        self.lbl_vector_head_fraction.setText("28%")
        if self._structure_cache is not None and self._vp_scene is not None:
            self._vp_scene.vector_head_fraction = 0.28
            self._mark_vector_dirty()
        self._on_vector_scale_released()

    def _on_vector_min_norm_changed(self, val: float) -> None:
        self._vector_exact_min_norm = max(0.0, float(val))
        self._on_vector_geom_value_changed()

    def _on_vector_max_len_changed(self, val: float) -> None:
        self._vector_exact_max_len = max(1e-12, float(val))
        self._on_vector_geom_value_changed()

    def _on_vector_geom_value_changed(self, *_args: Any) -> None:
        if self._restoring_history or self._structure_cache is None:
            return
        if self._vp_scene is not None:
            ex_mn = getattr(self, "_vector_exact_min_norm", None)
            ex_ml = getattr(self, "_vector_exact_max_len", None)
            self._vp_scene.vector_min_norm = (
                float(ex_mn) if ex_mn is not None else max(0.0, float(self.spin_vector_min_norm.value()))
            )
            self._vp_scene.vector_max_len = (
                float(ex_ml) if ex_ml is not None else max(1e-12, float(self.spin_vector_max_len.value()))
            )
            self._mark_vector_dirty()
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_pick_vector_color(self) -> None:
        init_col = QColor(self._vector_custom_color or DEFAULT_VECTOR_COLOR)
        col = _win_attr("QColorDialog", QColorDialog).getColor(init_col, self, "Choose Vector Arrow Color")
        if not col.isValid():
            return
        self._vector_custom_color = col.name().upper()
        self._refresh_vector_color_btn()
        if self._vp_scene is not None:
            self._vp_scene.vector_color = self._vector_custom_color
            self._bump_preview_seq()
            self._raw_preview_pil = None
            self.viewport.clear_blender_preview()
            if self._is_vp_vectors_active():
                self.viewport.mark_dirty(bonds=True, poly=True)
                self.viewport.update()
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_reset_vector_color(self) -> None:
        if not self._vector_custom_color:
            return
        self._vector_custom_color = ""
        self._refresh_vector_color_btn()
        if self._vp_scene is not None:
            vm = str(getattr(self._vp_scene, "vector_mode", "none") or "none").strip().lower()
            vs = str(getattr(self._vp_scene, "vector_source", "") or "").strip().lower()
            self._vp_scene.vector_color = (
                DEFAULT_MAGMOM_COLOR if (vm == "magmoms" or vs in ("magmoms", "initial_magmoms")) else DEFAULT_VECTOR_COLOR
            )
            self._bump_preview_seq()
            self._raw_preview_pil = None
            self.viewport.clear_blender_preview()
            if self._is_vp_vectors_active():
                self.viewport.mark_dirty(bonds=True, poly=True)
                self.viewport.update()
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_vector_scale_released(self) -> None:
        self._record_history_snapshot()
        self._request_blender_preview()

    # ------------------------------------------------------------------
    # Volumetric Isosurfaces UI & fast in-place mesh / appearance sync
    # ------------------------------------------------------------------
    def _has_nondefault_isosurfaces_ui(self) -> bool:
        if not hasattr(self, "chk_iso_enabled"):
            return False
        if self.chk_iso_enabled.isChecked() or bool(getattr(self, "_iso_file_path", "").strip()):
            return True
        if getattr(self, "_volumetric_grid", None) is not None:
            return True
        if bool(getattr(self, "_iso_pos_color", "").strip()) or bool(getattr(self, "_iso_neg_color", "").strip()):
            return True
        if hasattr(self, "slider_iso_alpha") and self.slider_iso_alpha.value() != int(round(DEFAULT_ISO_ALPHA * 100)):
            return True
        if hasattr(self, "combo_iso_style") and self.combo_iso_style.currentText().strip().lower() != "translucent":
            return True
        if hasattr(self, "spin_iso_stride") and self.spin_iso_stride.value() != 1:
            return True
        return False

    def _current_isosurfaces_cfg(self) -> dict[str, Any]:
        enabled = bool(self.chk_iso_enabled.isChecked()) if hasattr(self, "chk_iso_enabled") else False
        iso_mag = float(self.spin_iso_value.value()) if hasattr(self, "spin_iso_value") else 0.02
        if iso_mag <= 0.0:
            iso_mag = 1e-5
        lobe_txt = self.combo_iso_lobes.currentText().strip() if hasattr(self, "combo_iso_lobes") else "+ only"
        dual = lobe_txt == "+/- dual"
        isovalue = -iso_mag if lobe_txt == "- only" else iso_mag
        alpha = round(max(0.0, min(1.0, (self.slider_iso_alpha.value() / 100.0) if hasattr(self, "slider_iso_alpha") else DEFAULT_ISO_ALPHA)), 2)
        pos_hex = str(getattr(self, "_iso_pos_color", "") or DEFAULT_ISO_POS_COLOR).strip().upper()
        neg_hex = str(getattr(self, "_iso_neg_color", "") or DEFAULT_ISO_NEG_COLOR).strip().upper()
        style_name = self.combo_iso_style.currentText().strip().lower() if hasattr(self, "combo_iso_style") else "translucent"
        stride = max(1, int(self.spin_iso_stride.value())) if hasattr(self, "spin_iso_stride") else 1
        src = self.combo_iso_source.currentText().strip() if hasattr(self, "combo_iso_source") else "total"
        cfg: dict[str, Any] = {
            "enabled": enabled,
            "isovalue": float(isovalue),
            "dual": dual,
            "pos_color": pos_hex,
            "neg_color": neg_hex,
            "alpha": float(alpha),
            "style": style_name or "translucent",
            "stride": stride,
            "transparent_shadow": bool(self._iso_style_extra.get("transparent_shadow", True)),
            "two_sided": bool(self._iso_style_extra.get("two_sided", True)),
        }
        if src:
            cfg["source"] = src
        if hasattr(self, "chk_iso_norm_vol"):
            cfg["normalize_volume"] = bool(self.chk_iso_norm_vol.isChecked())
        iso_file = str(getattr(self, "_iso_file_path", "") or "").strip()
        if iso_file:
            cfg["file"] = iso_file
        for opt_k in ("format", "roughness", "metallic", "specular", "ior", "transmission_weight"):
            if opt_k in self._iso_style_extra and self._iso_style_extra[opt_k] is not None:
                cfg[opt_k] = self._iso_style_extra[opt_k]
        return cfg

    def _refresh_iso_color_buttons(self) -> None:
        pos_hx = str(getattr(self, "_iso_pos_color", "") or DEFAULT_ISO_POS_COLOR).upper()
        neg_hx = str(getattr(self, "_iso_neg_color", "") or DEFAULT_ISO_NEG_COLOR).upper()
        if hasattr(self, "btn_iso_pos_color"):
            c_pos = QColor(pos_hx)
            fg_pos = "#0F1419" if (0.299 * c_pos.red() + 0.587 * c_pos.green() + 0.114 * c_pos.blue()) > 150 else "#F8FAFC"
            self.btn_iso_pos_color.setText(pos_hx)
            self.btn_iso_pos_color.setStyleSheet(f"background-color: {pos_hx}; color: {fg_pos}; font-weight: 600;")
        if hasattr(self, "btn_iso_neg_color"):
            c_neg = QColor(neg_hx)
            fg_neg = "#0F1419" if (0.299 * c_neg.red() + 0.587 * c_neg.green() + 0.114 * c_neg.blue()) > 150 else "#F8FAFC"
            self.btn_iso_neg_color.setText(neg_hx)
            self.btn_iso_neg_color.setStyleSheet(f"background-color: {neg_hx}; color: {fg_neg}; font-weight: 600;")

    def _refresh_iso_ui_controls(self) -> None:
        if not hasattr(self, "chk_iso_enabled"):
            return
        grid = getattr(self, "_volumetric_grid", None)
        has_grid = grid is not None
        has_meshes = bool(self._structure_cache and self._structure_cache.get("isosurfaces")) or bool(
            getattr(self, "_preextracted_isosurfaces", None)
        )
        self.chk_iso_enabled.setEnabled(has_grid or has_meshes)
        for w in (
            getattr(self, "combo_iso_source", None),
            getattr(self, "combo_iso_lobes", None),
            getattr(self, "spin_iso_value", None),
            getattr(self, "spin_iso_stride", None),
            getattr(self, "chk_iso_norm_vol", None),
        ):
            if w is not None:
                w.setEnabled(has_grid)
        for w in (
            getattr(self, "slider_iso_alpha", None),
            getattr(self, "btn_iso_pos_color", None),
            getattr(self, "btn_reset_iso_pos_color", None),
            getattr(self, "btn_iso_neg_color", None),
            getattr(self, "btn_reset_iso_neg_color", None),
            getattr(self, "combo_iso_style", None),
        ):
            if w is not None:
                w.setEnabled(has_grid or has_meshes)
        if hasattr(self, "combo_iso_lobes") and has_grid:
            lobe_mode = self.combo_iso_lobes.currentText().strip()
            neg_active = lobe_mode in ("- only", "+/- dual")
            self.btn_iso_neg_color.setEnabled(neg_active)
            self.btn_reset_iso_neg_color.setEnabled(neg_active)
        if grid is not None and hasattr(self, "lbl_iso_status"):
            ch = self.combo_iso_source.currentText().strip() if hasattr(self, "combo_iso_source") else grid.default_channel
            norm_v = bool(self.chk_iso_norm_vol.isChecked()) if hasattr(self, "chk_iso_norm_vol") else None
            try:
                summary = grid.to_summary_dict(channel=ch or None, normalize_volume=norm_v)
            except (TypeError, ValueError, KeyError):
                summary = grid.to_summary_dict()
            gs = summary.get("grid_shape") or [0, 0, 0]
            self.lbl_iso_status.setText(
                f"{str(summary.get('format', '?')).upper()} · {gs[0]}×{gs[1]}×{gs[2]} · {summary.get('units', '')}"
            )
            if hasattr(self, "lbl_iso_file"):
                fname = Path(self._iso_file_path or grid.source_path or "grid").name
                self.lbl_iso_file.setText(fname)
                self.lbl_iso_file.setToolTip(str(self._iso_file_path or grid.source_path or ""))
        elif not has_meshes:
            if hasattr(self, "lbl_iso_file"):
                self.lbl_iso_file.setText("No grid loaded")
                self.lbl_iso_file.setToolTip("")
            if hasattr(self, "lbl_iso_status"):
                self.lbl_iso_status.setText("Open .cube / CHGCAR or click Load...")
        self._refresh_iso_color_buttons()

    def _apply_isosurfaces_style_dict(self, iso_cfg: dict[str, Any] | None, *, partial: bool = False) -> None:
        if not hasattr(self, "chk_iso_enabled"):
            return
        cfg = iso_cfg if isinstance(iso_cfg, dict) else {}
        widgets = [
            w
            for w in (
                self.chk_iso_enabled,
                getattr(self, "combo_iso_source", None),
                getattr(self, "combo_iso_lobes", None),
                getattr(self, "spin_iso_value", None),
                getattr(self, "slider_iso_alpha", None),
                getattr(self, "combo_iso_style", None),
                getattr(self, "spin_iso_stride", None),
                getattr(self, "chk_iso_norm_vol", None),
            )
            if w is not None
        ]
        for w in widgets:
            w.blockSignals(True)
        try:
            if not partial:
                self._iso_style_extra = {}
            for k in ("format", "roughness", "metallic", "specular", "ior", "transmission_weight", "transparent_shadow", "two_sided"):
                if k in cfg:
                    self._iso_style_extra[k] = cfg[k]
            if not partial or "file" in cfg:
                f_str = str(cfg.get("file") or "").strip()
                if f_str:
                    self._iso_file_path = f_str
            if not partial or "enabled" in cfg:
                if not partial and not cfg:
                    self.chk_iso_enabled.setChecked(False)
                else:
                    self.chk_iso_enabled.setChecked(bool(cfg.get("enabled", True)))
            if hasattr(self, "combo_iso_source") and (not partial or "source" in cfg):
                src = str(cfg.get("source") or "").strip()
                if src:
                    idx = self.combo_iso_source.findText(src, Qt.MatchFlag.MatchFixedString)
                    if idx < 0:
                        self.combo_iso_source.addItem(src)
                        idx = self.combo_iso_source.findText(src, Qt.MatchFlag.MatchFixedString)
                    self.combo_iso_source.setCurrentIndex(max(0, idx))
            if not partial or "isovalue" in cfg or "dual" in cfg or "signed_lobes" in cfg:
                raw_iso = float(cfg.get("isovalue", 0.02)) if "isovalue" in cfg else float(self.spin_iso_value.value() if partial else 0.02)
                if "isovalue" in cfg and abs(raw_iso) > 1e-12:
                    self.spin_iso_value.setValue(max(1e-6, min(1e6, abs(raw_iso))))
                elif not partial:
                    self.spin_iso_value.setValue(0.02)
                is_dual = bool(cfg["dual"]) if "dual" in cfg else (bool(cfg["signed_lobes"]) if "signed_lobes" in cfg else (False if not partial else (self.combo_iso_lobes.currentText() == "+/- dual")))
                if is_dual:
                    self.combo_iso_lobes.setCurrentText("+/- dual")
                elif "isovalue" in cfg and raw_iso < 0.0:
                    self.combo_iso_lobes.setCurrentText("- only")
                else:
                    self.combo_iso_lobes.setCurrentText("+ only")
            if not partial or "alpha" in cfg:
                a_pct = int(round(max(0.05, min(1.0, float(cfg.get("alpha", DEFAULT_ISO_ALPHA)))) * 100.0))
                self.slider_iso_alpha.setValue(a_pct)
                self.lbl_iso_alpha.setText(f"{a_pct}%")
            if not partial or "pos_color" in cfg or "color_pos" in cfg:
                pcol = str(cfg.get("pos_color") or cfg.get("color_pos") or "").strip().upper()
                self._iso_pos_color = pcol if (pcol.startswith("#") and len(pcol) == 7) else ""
            if not partial or "neg_color" in cfg or "color_neg" in cfg:
                ncol = str(cfg.get("neg_color") or cfg.get("color_neg") or "").strip().upper()
                self._iso_neg_color = ncol if (ncol.startswith("#") and len(ncol) == 7) else ""
            if hasattr(self, "combo_iso_style") and (not partial or "style" in cfg or "finish" in cfg):
                st_v = str(cfg.get("style") or cfg.get("finish") or "translucent").strip().lower()
                si = self.combo_iso_style.findText(st_v, Qt.MatchFlag.MatchFixedString)
                self.combo_iso_style.setCurrentIndex(max(0, si))
            if hasattr(self, "spin_iso_stride") and (not partial or any(k in cfg for k in ("step", "stride", "downsample"))):
                step_val = next(
                    (cfg[k] for k in ("stride", "step", "downsample") if k in cfg and cfg[k] is not None),
                    1,
                )
                st_n = max(1, min(8, int(step_val)))
                self.spin_iso_stride.setValue(st_n)
            if hasattr(self, "chk_iso_norm_vol") and (not partial or "normalize_volume" in cfg):
                if "normalize_volume" in cfg:
                    self.chk_iso_norm_vol.setChecked(bool(cfg["normalize_volume"]))
                elif self._volumetric_grid is not None:
                    self.chk_iso_norm_vol.setChecked(bool(self._volumetric_grid.volume_normalized))
                else:
                    self.chk_iso_norm_vol.setChecked(True)
        finally:
            for w in widgets:
                w.blockSignals(False)
        self._refresh_iso_ui_controls()

    def _load_volumetric_grid_into_state(
        self,
        path_str: str,
        *,
        enable_by_default: bool = True,
        preloaded_grid: Any = None,
    ) -> bool:
        p = Path(path_str).expanduser()
        if preloaded_grid is None and not p.is_file():
            self._flash_status(f"Volumetric grid not found: {p.name}", 3200)
            return False
        if preloaded_grid is not None:
            grid = preloaded_grid
            if p.is_file():
                ck = (str(p.resolve()), str(p.stat().st_mtime_ns))
                self._volumetric_grid_cache[ck] = grid
                while len(self._volumetric_grid_cache) > 6:
                    self._volumetric_grid_cache.pop(next(iter(self._volumetric_grid_cache)))
        else:
            ck = (str(p.resolve()), str(p.stat().st_mtime_ns))
            grid = self._volumetric_grid_cache.get(ck)
            if grid is None:
                grid = load_volumetric_grid(p)
                self._volumetric_grid_cache[ck] = grid
                while len(self._volumetric_grid_cache) > 6:
                    self._volumetric_grid_cache.pop(next(iter(self._volumetric_grid_cache)))
            else:
                self._volumetric_grid_cache.pop(ck, None)
                self._volumetric_grid_cache[ck] = grid
        self._volumetric_grid = grid
        self._iso_file_path = str(p)
        if hasattr(self, "combo_iso_source"):
            self.combo_iso_source.blockSignals(True)
            self.combo_iso_source.clear()
            self.combo_iso_source.addItems(grid.channels() or ["total"])
            self.combo_iso_source.setCurrentText(grid.default_channel)
            self.combo_iso_source.blockSignals(False)
        if hasattr(self, "chk_iso_norm_vol"):
            self.chk_iso_norm_vol.blockSignals(True)
            self.chk_iso_norm_vol.setChecked(bool(grid.volume_normalized))
            self.chk_iso_norm_vol.blockSignals(False)
        summary = grid.to_summary_dict()
        sug = float(summary.get("suggested_isovalue", 0.02))
        if sug <= 1e-6:
            sug = 0.02
        if hasattr(self, "spin_iso_value"):
            self.spin_iso_value.blockSignals(True)
            self.spin_iso_value.setValue(max(1e-6, min(1e6, sug)))
            self.spin_iso_value.blockSignals(False)
        if hasattr(self, "combo_iso_lobes"):
            has_neg = float(summary.get("value_min", 0.0)) < -1e-6 * max(1.0, abs(float(summary.get("value_max", 0.0))))
            self.combo_iso_lobes.blockSignals(True)
            self.combo_iso_lobes.setCurrentText("+/- dual" if (summary.get("has_spin_diff") or has_neg) else "+ only")
            self.combo_iso_lobes.blockSignals(False)
        if hasattr(self, "chk_iso_enabled") and enable_by_default:
            self.chk_iso_enabled.blockSignals(True)
            self.chk_iso_enabled.setChecked(True)
            self.chk_iso_enabled.blockSignals(False)
        if self._structure_cache is not None:
            self._structure_cache["volumetric"] = summary
        self._refresh_iso_ui_controls()
        return True

    def _extract_isosurfaces_into_cache(self, *, refresh_vp: bool = True) -> None:
        if self._structure_cache is None or not hasattr(self, "chk_iso_enabled"):
            return
        grid = getattr(self, "_volumetric_grid", None)
        if grid is None:
            pre = list(getattr(self, "_preextracted_isosurfaces", None) or [])
            cur_list = self._structure_cache.get("isosurfaces")
            if not pre and isinstance(cur_list, list) and cur_list:
                pre = copy.deepcopy(cur_list)
                self._preextracted_isosurfaces = pre
            if not self.chk_iso_enabled.isChecked():
                if "isosurfaces" in self._structure_cache:
                    self._structure_cache["isosurfaces"] = []
                    self._written_struct_version = -1
                    self._struct_edit_seq += 1
                    if refresh_vp and self._vp_scene is not None:
                        self._vp_scene.isosurfaces = []
                        self._bump_preview_seq()
                        self._raw_preview_pil = None
                        self.viewport.clear_blender_preview()
                        self.viewport.mark_dirty(isos=True)
                        self.viewport.update()
                self._refresh_iso_ui_controls()
            elif pre:
                restored = copy.deepcopy(pre)
                self._structure_cache["isosurfaces"] = restored
                self._written_struct_version = -1
                self._struct_edit_seq += 1
                if refresh_vp and self._vp_scene is not None:
                    from atmos_studio.core import decode_isosurface_mesh_payload

                    self._vp_scene.isosurfaces = [decode_isosurface_mesh_payload(m) for m in restored]
                    self._bump_preview_seq()
                    self._raw_preview_pil = None
                    self.viewport.clear_blender_preview()
                    self.viewport.mark_dirty(isos=True)
                    self.viewport.update()
                self._refresh_iso_ui_controls()
            return
        cfg = self._current_isosurfaces_cfg()
        if not cfg.get("enabled", False):
            encoded: list[dict[str, Any]] = []
        else:
            raw_meshes = extract_isosurfaces_from_grid(grid, cfg)
            encoded = [encode_isosurface_mesh_payload(m) for m in raw_meshes]
            rep, bnd = self._current_boundary_and_replicate()
            if (bnd is not None or any(abs(v - 1.0) > 1e-6 for v in rep)) and bool(self._structure_cache.get("has_cell", False)):
                bnd_3d = (
                    ((bnd[0], bnd[1]), (bnd[2], bnd[3]), (bnd[4], bnd[5]))
                    if bnd is not None
                    else None
                )
                encoded = tile_isosurface_meshes(
                    encoded,
                    grid.cell,
                    replicate=rep,
                    boundary=bnd_3d,
                    origin=getattr(grid, "origin", None),
                )
        self._structure_cache["isosurfaces"] = encoded
        self._structure_cache["volumetric"] = grid.to_summary_dict(
            channel=cfg.get("source"),
            normalize_volume=cfg.get("normalize_volume"),
        )
        self._written_struct_version = -1
        self._struct_edit_seq += 1
        if refresh_vp and self._vp_scene is not None:
            from atmos_studio.core import decode_isosurface_mesh_payload

            self._vp_scene.isosurfaces = [decode_isosurface_mesh_payload(m) for m in encoded]
            self._bump_preview_seq()
            self._raw_preview_pil = None
            self.viewport.clear_blender_preview()
            self.viewport.mark_dirty(isos=True)
            self.viewport.update()
        self._refresh_iso_ui_controls()

    def _on_browse_iso_grid(self) -> None:
        path, _ = _win_attr("QFileDialog", QFileDialog).getOpenFileName(
            self,
            "Select Volumetric Grid",
            "",
            "Volumetric files (*.cube *.cub CHGCAR* CHG AECCAR* LOCPOT* ELFCAR* PARCHG*);;All files (*.*)",
        )
        if not path:
            return
        try:
            ok = self._load_volumetric_grid_into_state(path, enable_by_default=True)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            self._flash_status(f"Volumetric load error: {exc}", 3800)
            return
        if ok and self._structure_cache is not None:
            self._extract_isosurfaces_into_cache(refresh_vp=True)
            if hasattr(self, "_sync_collapsible_badges"):
                self._sync_collapsible_badges()
            self._record_history_snapshot()
            self._request_blender_preview()

    def _on_iso_value_spin_changed(self, *_args: Any) -> None:
        if self._restoring_history or self._structure_cache is None:
            return
        if hasattr(self, "_iso_reextract_timer"):
            self._iso_reextract_timer.start()

    def _on_iso_norm_vol_toggled(self, checked: bool) -> None:
        grid = getattr(self, "_volumetric_grid", None)
        if grid is not None and grid.cell_volume > 1e-12 and hasattr(self, "spin_iso_value"):
            cur_v = float(self.spin_iso_value.value())
            new_v = (cur_v / grid.cell_volume) if checked else (cur_v * grid.cell_volume)
            self.spin_iso_value.blockSignals(True)
            self.spin_iso_value.setValue(max(1e-6, min(1e6, new_v)))
            self.spin_iso_value.blockSignals(False)
        self._on_iso_params_changed()

    def _on_iso_params_changed(self, *_args: Any) -> None:
        if self._restoring_history or self._structure_cache is None:
            self._refresh_iso_ui_controls()
            self._sync_collapsible_badges()
            return
        self._extract_isosurfaces_into_cache(refresh_vp=True)
        self._sync_collapsible_badges()
        self._record_history_snapshot()
        self._request_blender_preview()

    def _apply_iso_appearance_in_place(self) -> None:
        if self._structure_cache is None:
            return
        cfg = self._current_isosurfaces_cfg()
        resolved = resolve_iso_style_params(cfg)
        for target_list in (
            self._structure_cache.get("isosurfaces"),
            getattr(self._vp_scene, "isosurfaces", None) if self._vp_scene is not None else None,
        ):
            if not isinstance(target_list, list):
                continue
            for item in target_list:
                if not isinstance(item, dict):
                    continue
                sign_i = int(item.get("sign", 1))
                item["color"] = resolved["pos_color"] if sign_i >= 0 else resolved["neg_color"]
                item["alpha"] = float(resolved["alpha"])
                for k_st in ("style", "roughness", "metallic", "specular", "ior", "transmission_weight", "coat_weight", "coat_roughness", "rim_strength", "alpha_scale"):
                    item[k_st] = resolved[k_st]
        self._written_struct_version = -1
        self._struct_edit_seq += 1
        self._bump_preview_seq()
        self._raw_preview_pil = None
        self.viewport.clear_blender_preview()
        if self._vp_scene is not None:
            self.viewport.mark_dirty(isos=True)
            self.viewport.update()

    def _on_iso_alpha_changed(self, val: int) -> None:
        self.lbl_iso_alpha.setText(f"{val}%")
        if self._structure_cache is None:
            return
        alpha_f = round(max(0.0, min(1.0, val / 100.0)), 2)
        changed = False
        isos_cache = self._structure_cache.get("isosurfaces")
        if isinstance(isos_cache, list):
            for im in isos_cache:
                if isinstance(im, dict) and im.get("alpha") != alpha_f:
                    im["alpha"] = alpha_f
                    changed = True
        if changed:
            self._written_struct_version = -1
            self._struct_edit_seq += 1
        if self._vp_scene is not None:
            for im in self._vp_scene.isosurfaces:
                if isinstance(im, dict):
                    im["alpha"] = alpha_f
            self._bump_preview_seq()
            self._raw_preview_pil = None
            self.viewport.clear_blender_preview()
            if self._vp_scene.isosurfaces:
                self.viewport.mark_dirty(isos=True)
                self.viewport.update()

    def _on_iso_alpha_released(self) -> None:
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_iso_alpha_entered(self, val: float) -> None:
        if not np.isfinite(val):
            return
        pct = max(5, min(100, int(round(val))))
        self.slider_iso_alpha.blockSignals(True)
        self.slider_iso_alpha.setValue(pct)
        self.slider_iso_alpha.blockSignals(False)
        self._on_iso_alpha_changed(pct)
        self._on_iso_alpha_released()

    def _on_iso_alpha_reset(self) -> None:
        pct = int(round(DEFAULT_ISO_ALPHA * 100))
        self.slider_iso_alpha.blockSignals(True)
        self.slider_iso_alpha.setValue(pct)
        self.slider_iso_alpha.blockSignals(False)
        self._on_iso_alpha_changed(pct)
        self._on_iso_alpha_released()

    def _on_iso_appearance_changed(self, *_args: Any) -> None:
        if self._restoring_history or self._structure_cache is None:
            return
        self._apply_iso_appearance_in_place()
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_pick_iso_pos_color(self) -> None:
        init_col = QColor(self._iso_pos_color or DEFAULT_ISO_POS_COLOR)
        col = _win_attr("QColorDialog", QColorDialog).getColor(init_col, self, "Choose Positive Isosurface Color")
        if not col.isValid():
            return
        self._iso_pos_color = col.name().upper()
        self._refresh_iso_color_buttons()
        self._on_iso_appearance_changed()

    def _on_reset_iso_pos_color(self) -> None:
        self._iso_pos_color = ""
        self._refresh_iso_color_buttons()
        self._on_iso_appearance_changed()

    def _on_pick_iso_neg_color(self) -> None:
        init_col = QColor(self._iso_neg_color or DEFAULT_ISO_NEG_COLOR)
        col = _win_attr("QColorDialog", QColorDialog).getColor(init_col, self, "Choose Negative Isosurface Color")
        if not col.isValid():
            return
        self._iso_neg_color = col.name().upper()
        self._refresh_iso_color_buttons()
        self._on_iso_appearance_changed()

    def _on_reset_iso_neg_color(self) -> None:
        self._iso_neg_color = ""
        self._refresh_iso_color_buttons()
        self._on_iso_appearance_changed()

    def _on_display_control_changed(self, *_args: Any) -> None:
        if hasattr(self, "combo_bond_color") and hasattr(self, "combo_bonds"):
            self.combo_bond_color.setEnabled(self.combo_bonds.currentText().strip().lower() != "none")
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        self._sync_collapsible_badges()

    def _on_slice_control_changed(self, *_args: Any) -> None:
        self._sync_selection_and_alphas(trigger_blender=True, sync_list=False)
        self._sync_collapsible_badges()
        self._record_history_snapshot()

    def _on_slice_depth_changed(self, val: int) -> None:
        self.lbl_slice_depth.setText(f"{val}%")
        self._sync_selection_and_alphas(trigger_blender=False, sync_list=False)

    def _on_slice_depth_released(self) -> None:
        self._sync_selection_and_alphas(trigger_blender=True, sync_list=False)
        self._record_history_snapshot()

    def _on_poly_alpha_changed(self, val: int) -> None:
        self.lbl_poly_alpha.setText(f"{val}%")
        if self._structure_cache is None:
            return
        alpha_f = round(val / 100.0, 2)
        changed = False
        polys_cache = self._structure_cache.get("polyhedra")
        if isinstance(polys_cache, list):
            for p in polys_cache:
                if isinstance(p, dict) and p.get("alpha") != alpha_f:
                    p["alpha"] = alpha_f
                    changed = True
        if changed:
            self._written_struct_version = -1
            self._struct_edit_seq += 1
        if self._vp_scene is not None:
            for p in self._vp_scene.polyhedra:
                if isinstance(p, dict):
                    p["alpha"] = alpha_f
            self._bump_preview_seq()
            self._raw_preview_pil = None
            self.viewport.clear_blender_preview()
            if self._vp_scene.polyhedra:
                self.viewport.mark_dirty(poly=True)
                self.viewport.update()

    def _on_poly_alpha_released(self) -> None:
        self._record_history_snapshot()
        self._request_blender_preview()

    def set_custom_background_image(self, image_path: str | Path, *, target: str = "both") -> bool:
        """Load a custom background image from ``image_path`` for the viewport and/or PNG export."""
        p = Path(image_path).expanduser()
        if not p.is_file():
            self._flash_status(f"Background image not found: {p.name}", 3200)
            return False
        try:
            from PIL import Image

            rgba = Image.open(p).convert("RGBA")
        except (OSError, ValueError) as exc:
            self._flash_status(f"Failed to load background image: {exc}", 3600)
            return False

        t_norm = str(target or "both").strip().lower()
        if t_norm in ("both", "viewport"):
            self._custom_bg_image_path = str(p)
            self._custom_bg_pil = rgba
            self.viewport.set_custom_bg_image(rgba)
            self.welcome_widget.set_custom_bg_pixmap(
                self.viewport._custom_bg_pixmap,
                is_dark=bool(self.viewport._custom_bg_is_dark),
            )
            if not self._custom_save_bg_image_path:
                self._custom_save_bg_image_path = str(p)
                self._custom_save_bg_pil = rgba
            self._user_backdrop_choice = "Custom Image..."
            self.combo_backdrop.blockSignals(True)
            self.combo_backdrop.setCurrentText("Custom Image...")
            self.combo_backdrop.blockSignals(False)
            self._apply_backdrop_mode("image", record_undo=True)
        if t_norm in ("both", "export"):
            self._custom_save_bg_image_path = str(p)
            self._custom_save_bg_pil = rgba
            self.combo_save_bg.blockSignals(True)
            self.combo_save_bg.setCurrentText("Custom Image...")
            self.combo_save_bg.blockSignals(False)
            self._sync_save_bg_menu_checks()
        self._flash_status(f"Custom background image loaded: {p.name}")
        return True

    def _browse_custom_bg_image(self, target: str) -> bool:
        start_dir = ""
        cur_p = self._custom_bg_image_path if target == "viewport" else (self._custom_save_bg_image_path or self._custom_bg_image_path)
        if cur_p:
            try:
                start_dir = str(Path(cur_p).parent)
            except (OSError, ValueError):
                start_dir = ""
        path, _ = _win_attr("QFileDialog", QFileDialog).getOpenFileName(
            self,
            "Select Custom Background Image",
            start_dir,
            "Image files (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff);;All files (*.*)",
        )
        if not path:
            return False
        return self.set_custom_background_image(path, target=target)

    def _sync_backdrop_dots(self) -> None:
        if not hasattr(self, "backdrop_dots"):
            return
        dot_map = {"dark": "Dark", "white": "White", "transparent": "Transparent"}
        mapped = dot_map.get(str(self.backdrop_mode or "dark").strip().lower(), "")
        if mapped:
            self.backdrop_dots.setCurrentText(mapped)
        else:
            self.backdrop_dots.clearSelection()

    def _apply_backdrop_mode(self, mode: str, *, record_undo: bool = True, trigger_preview: bool = True) -> None:
        self.welcome_widget.set_backdrop_mode(mode)
        self.viewport.set_backdrop_mode(mode)
        if hasattr(self, "_sync_compare_backdrop"):
            self._sync_compare_backdrop(mode)
        self._sync_backdrop_dots()
        if self._vp_scene is not None:
            self._vp_scene.dark_backdrop = self._is_dark_backdrop()
            self.viewport.dark_backdrop = self._is_dark_backdrop()
            need_preview = bool(trigger_preview and self.chk_show_cell.isChecked() and self._vp_scene.has_cell)
            self.viewport.mark_geometry_dirty()
            self.viewport.update()
            self.viewport._overlay.update()
            if record_undo:
                self._record_history_snapshot()
                if hasattr(self, "_bump_scene_state_rev"):
                    self._bump_scene_state_rev()
            if need_preview:
                self._bump_preview_seq()
                self._raw_preview_pil = None
                self.viewport.clear_blender_preview()
                self._request_blender_preview()

    def _on_backdrop_changed(self, text: str) -> None:
        raw = str(text or "Dark").strip()
        if raw.lower() == "custom image...":
            if self._custom_bg_pil is None:
                self._skip_next_bg_activated = True
                if not self._browse_custom_bg_image("viewport"):
                    fallback = self._user_backdrop_choice if self._user_backdrop_choice != "Custom Image..." else "Dark"
                    self.combo_backdrop.blockSignals(True)
                    self.combo_backdrop.setCurrentText(fallback)
                    self.combo_backdrop.blockSignals(False)
                    return
                return
            self._user_backdrop_choice = "Custom Image..."
            self._apply_backdrop_mode("image", record_undo=True)
            return
        self._user_backdrop_choice = raw
        if hasattr(self, "backdrop_dots"):
            self.backdrop_dots.setCurrentText(raw)
        mode = raw.lower()
        self._apply_backdrop_mode(mode, record_undo=True)

    def _on_backdrop_activated(self, _index: int) -> None:
        if self._skip_next_bg_activated:
            self._skip_next_bg_activated = False
            return
        if self.combo_backdrop.currentText().strip().lower() == "custom image...":
            self._browse_custom_bg_image("viewport")

    def _on_save_bg_changed(self, text: str) -> None:
        if str(text or "").strip().lower() == "custom image...":
            has_img = (self._custom_save_bg_pil is not None) or (self._custom_bg_pil is not None)
            if not has_img:
                self._skip_next_save_bg_activated = True
                if not self._browse_custom_bg_image("export"):
                    self.combo_save_bg.blockSignals(True)
                    self.combo_save_bg.setCurrentText("Transparent")
                    self.combo_save_bg.blockSignals(False)
        self._sync_save_bg_menu_checks()

    def _on_save_bg_activated(self, _index: int) -> None:
        if self._skip_next_save_bg_activated:
            self._skip_next_save_bg_activated = False
            return
        if self.combo_save_bg.currentText().strip().lower() == "custom image...":
            self._browse_custom_bg_image("export")

    def _on_trim_vacuum_toggled(self, checked: bool) -> None:
        mode = "auto" if checked else "none"
        self._crop_z_mode = mode
        if hasattr(self, "combo_crop_z"):
            self.combo_crop_z.blockSignals(True)
            self.combo_crop_z.setCurrentText(mode)
            self.combo_crop_z.blockSignals(False)
            if hasattr(self, "entry_crop_z"):
                self.entry_crop_z.setEnabled(False)
        self._use_interactive_cam = False
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)

    def _on_crop_z_changed(self, mode: str) -> None:
        self._crop_z_mode = mode
        if hasattr(self, "chk_trim_vacuum"):
            self.chk_trim_vacuum.blockSignals(True)
            self.chk_trim_vacuum.setChecked(mode == "auto")
            self.chk_trim_vacuum.blockSignals(False)
        self.entry_crop_z.setEnabled(mode == "custom")
        self._crop_z_custom = self.entry_crop_z.text().strip() or "2.0,4.0"
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)

    def _on_crop_z_custom_edited(self) -> None:
        self._crop_z_custom = self.entry_crop_z.text().strip() or "2.0,4.0"
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)

    def _on_res_preset_changed(self, preset_name: str) -> None:
        w, h, dpi = JOURNAL_PRESETS.get(preset_name, (1400, 1400, 300))
        self._set_resolution(w, h, dpi=dpi, trigger_preview=True)

    def _set_resolution(self, w: int, h: int, dpi: int = 300, trigger_preview: bool = True) -> None:
        self._res_w = max(16, int(w))
        self._res_h = max(16, int(h))
        self._target_dpi = max(72, int(dpi))
        if self._vp_scene is not None and not self._use_interactive_cam:
            self._apply_view_to_viewport(self._vp_scene)
        if self._vp_scene is not None:
            self.viewport.set_scene(
                self._vp_scene,
                res_w=self._res_w,
                res_h=self._res_h,
                dark_backdrop=self._is_dark_backdrop(),
                structure_summary=self._structure_summary,
                material_finish=self._current_finish_key(),
                backdrop_mode=self.backdrop_mode,
            )
            if trigger_preview:
                self._request_blender_preview()
        self.lbl_status.setText(f"Resolution {self._res_w}×{self._res_h} @ {self._target_dpi} DPI")

    def _pick_view_preset(self, preset: str) -> None:
        self._view_preset_value = preset
        self._view_file_value = ""
        self._use_interactive_cam = False
        if self._vp_scene is not None:
            self._apply_view_to_viewport(self._vp_scene)
            self._sync_dof_state(trigger_blender=False, clear_preview=True, redraw=False)
            self.viewport.clear_blender_preview()
            self.viewport.mark_geometry_dirty()
            self.viewport.update()
            self._record_history_snapshot()
            self._request_blender_preview()

    def _refresh_bookmark_buttons(self) -> None:
        if not hasattr(self, "btn_cam_bookmarks"):
            return
        for slot, btn in self.btn_cam_bookmarks.items():
            bm = self._camera_bookmarks.get(str(slot))
            saved = isinstance(bm, dict)
            btn.setText(f"Cam {slot} ●" if saved else f"+ Cam {slot}")
            want_saved = "true" if saved else "false"
            want_empty = "false" if saved else "true"
            if saved:
                btn.setToolTip(f"Click: recall Camera Bookmark {slot} · Shift+Click / Shift+{slot}: overwrite")
            else:
                btn.setToolTip(f"Empty slot — Click or Shift+{slot} to save current camera")
            if btn.property("preset_saved") != want_saved or btn.property("preset_empty") != want_empty:
                btn.setProperty("preset_saved", want_saved)
                btn.setProperty("preset_empty", want_empty)
                btn.style().unpolish(btn)
                btn.style().polish(btn)

    def save_camera_bookmark(self, slot: int) -> bool:
        """Save current viewport camera framing into bookmark ``slot`` (1..3)."""
        if self._vp_scene is None or slot not in (1, 2, 3):
            return False
        self._camera_bookmarks[str(slot)] = copy.deepcopy(self._vp_scene.to_view_dict(self._res_w, self._res_h))
        self._refresh_bookmark_buttons()
        self._flash_status(f"Saved Camera Bookmark {slot} (press {slot} to recall)")
        return True

    def recall_camera_bookmark(self, slot: int) -> bool:
        """Restore camera framing from bookmark ``slot`` (1..3) if saved."""
        bm = self._camera_bookmarks.get(str(slot))
        if self._vp_scene is None or not isinstance(bm, dict):
            return False
        self._use_interactive_cam = True
        aspect = float(self._res_w) / max(1.0, float(self._res_h))
        crop_z = self._parse_crop_z_tuple()
        self._vp_scene.apply_view_dict(bm, aspect=aspect, crop_z=crop_z, fit_override=False)
        if hasattr(self, "_sync_camera_left_to_right"):
            self._sync_camera_left_to_right()
        self._sync_dof_state(trigger_blender=False, clear_preview=True, redraw=False)
        self._review_active = False
        self.viewport.clear_blender_preview()
        self._sync_bottom_pills()
        self.viewport.mark_geometry_dirty()
        self.viewport.update()
        self.viewport._overlay.update()
        if hasattr(self, "_sync_camera_left_to_right"):
            self._sync_camera_left_to_right()
        self._record_history_snapshot()
        self._request_blender_preview()
        self._flash_status(f"Recalled Camera Bookmark {slot}")
        return True

    def _on_camera_bookmark_clicked(self, slot: int) -> None:
        mods = _win_attr("QApplication", QApplication).keyboardModifiers()
        if bool(mods & Qt.KeyboardModifier.ShiftModifier) or str(slot) not in self._camera_bookmarks:
            self.save_camera_bookmark(slot)
        else:
            self.recall_camera_bookmark(slot)

    def _on_fit_view(self) -> None:
        self._view_file_value = ""
        self._use_interactive_cam = False
        if self._vp_scene is not None:
            self._apply_view_to_viewport(self._vp_scene)
            self._sync_dof_state(trigger_blender=False, clear_preview=True, redraw=False)
            self._review_active = False
            self.viewport.clear_blender_preview()
            self._sync_bottom_pills()
            self.viewport.update()
            self._record_history_snapshot()
            self._request_blender_preview()

    def _on_gl_interaction_started(self) -> None:
        self._bump_preview_seq()
        self._use_interactive_cam = True
        self._review_active = False
        self._last_highres_render = None
        self._atom_popover_dismissed = True
        if hasattr(self, "atom_popover"):
            self.atom_popover.hide()
        if not getattr(self, "_busy", False):
            if hasattr(self, "render_progress"):
                self.render_progress.hide()
            if hasattr(self, "status_toast"):
                self.status_toast.hide()
        self._sync_bottom_pills()
        if self._vp_scene is not None and self._vp_scene.camera_type == "PERSP":
            # Keep PERSP projection and dof_fstop; clear fixed location so orbit recomputes loc dynamically
            self._vp_scene.camera_location = None

    def _on_gl_camera_changed(self) -> None:
        self._use_interactive_cam = True
        was_review = self._review_active
        self._review_active = False
        self._last_highres_render = None
        if was_review:
            self._sync_bottom_pills()
        if self._vp_scene is not None and (self._dof_focus_atoms or self._vp_scene.dof_focus_point is not None):
            self._sync_dof_state(trigger_blender=False, clear_preview=False, redraw=False)

    def _on_legend_moved(self) -> None:
        self._recomposite_highres_overlay("legend")

    def _on_colorbar_moved(self) -> None:
        """Keep the dragged colorbar anchor across viewport rebuilds, Undo and saved projects."""
        if self._vp_scene is not None:
            self._colorbar_pos = normalize_overlay_pos(self._vp_scene.colorbar_pos)
        self._recomposite_highres_overlay("colorbar")

    def _colorbar_pos_list(self) -> list[float] | None:
        """``[u, v]`` of the dragged colorbar, or ``None`` for the default right-middle anchor."""
        uv = normalize_overlay_pos(getattr(self, "_colorbar_pos", None))
        return [float(uv[0]), float(uv[1])] if uv is not None else None

    def apply_bond_rules(self, rules: BondRules | dict[str, Any]) -> bool:
        """Replace the document's bond rules and re-derive bonds, polyhedra and CN-based results.

        Bond rules also feed ``cn`` in pipeline ``select``/``compute`` expressions, so a change
        re-inspects the structure (one undo step) rather than only redrawing the viewport.
        Returns ``True`` when the rules changed. Invalid rules raise ``ValueError``.
        """
        new_rules = rules if isinstance(rules, BondRules) else BondRules.from_dict(rules)
        if new_rules.to_dict() == self.doc.bond_rules.to_dict():
            return False
        self.doc.set_bond_rules(new_rules)
        self._color_by_cn_cache = None
        self._color_by_range_cache = None
        self._analysis_mol_species_key = None
        if hasattr(self, "_sync_bond_rules_ui"):
            self._sync_bond_rules_ui()
        if self._structure_cache is not None:
            self._schedule_inspect()
        return True

    def _on_axes_moved(self) -> None:
        self._recomposite_highres_overlay("axes")
        if hasattr(self, "_reposition_canvas_overlays"):
            self._reposition_canvas_overlays()

    def _on_gl_camera_settled(self) -> None:
        self._use_interactive_cam = True
        self._record_history_snapshot()
        if hasattr(self, "_bump_scene_state_rev"):
            self._bump_scene_state_rev()
        self._request_blender_preview()

    def set_active_tool(self, tool: str) -> None:
        """Switch the viewport pointer tool (select / measure / move / build) and keep the ToolRail in sync.

        The viewport's ``active_tool`` is the single source of truth. The editing tools are refused
        (with a status note) while a multi-frame trajectory is loaded.
        """
        norm = str(tool or "").strip().lower()
        if norm not in VIEWPORT_TOOLS:
            return
        rail = getattr(self, "tool_rail", None)
        if norm in EDIT_TOOLS and hasattr(self, "_edit_block_reason"):
            reason = self._edit_block_reason()
            if reason:
                self._flash_status(reason, 3200)
                if rail is not None and hasattr(self, "viewport"):
                    rail.set_active_tool(self.viewport.active_tool)
                return
        if hasattr(self, "viewport"):
            self.viewport.set_active_tool(norm)
        if rail is not None:
            rail.set_active_tool(norm)
        if hasattr(self, "_sync_editing_state"):
            self._sync_editing_state()

    def _on_gl_atom_clicked(self, idx: int, mode: str | bool = "replace") -> None:
        """Apply a viewport atom click.

        ``mode``: ``"replace"`` (plain click), ``"add"`` (Shift), ``"toggle"`` (Ctrl) or ``"measure"``
        (Measure tool: append up to 4 atoms, a 5th click starts a new measurement). A bool is accepted
        as shorthand for ``"add"`` (True) / ``"replace"`` (False).
        """
        if isinstance(mode, bool):
            mode = "add" if mode else "replace"
        idx = int(idx)
        if mode == "toggle":
            if idx in self._selected_atoms:
                self._selected_atoms.discard(idx)
                self._selection_order = [i for i in self._selection_order if i != idx]
            else:
                self._selected_atoms.add(idx)
                if idx not in self._selection_order:
                    self._selection_order.append(idx)
        elif mode == "add":
            self._selected_atoms.add(idx)
            if idx not in self._selection_order:
                self._selection_order.append(idx)
        elif mode == "measure":
            order = [i for i in self._selection_order if i in self._selected_atoms]
            if len(order) != len(self._selected_atoms) or len(order) >= 4:
                order = []
            if idx in order:
                return
            order.append(idx)
            self._selection_order = order
            self._selected_atoms = set(order)
        else:
            self._selected_atoms = {idx}
            self._selection_order = [idx]
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()

    def _on_gl_atom_double_clicked(self, idx: int) -> None:
        """Select the bonded fragment (molecule) containing ``idx``."""
        if self._vp_scene is None:
            return
        frag = self._vp_scene.bonded_fragment(int(idx), visible_only=True)
        if not frag:
            return
        self._selected_atoms = set(frag)
        self._selection_order = [int(idx)] + sorted(frag - {int(idx)})
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()
        self._flash_status(f"Selected bonded fragment ({len(frag)} atom(s))")

    def _on_gl_empty_clicked(self) -> None:
        if self._selected_atoms or self._selection_order:
            self._clear_selection()
            self._record_history_snapshot()

    def _on_gl_box_selected(self, indices: list[int]) -> None:
        """Shift+drag box: add atoms whose projected centers fall inside the box to the selection."""
        new = [int(i) for i in indices if int(i) not in self._selected_atoms]
        if not new:
            return
        self._selected_atoms |= set(new)
        self._selection_order = [i for i in self._selection_order if i in self._selected_atoms] + new
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()
        self._flash_status(f"Box selected {len(new)} atom(s) · {len(self._selected_atoms)} total")

    def _focus_selected_atoms(self) -> None:
        """Frame the camera on the selected atoms (keeping rotation); fall back to Fit View with no selection."""
        if self._vp_scene is None:
            return
        if not self._selected_atoms:
            self._on_fit_view()
            return
        aspect = self._res_w / max(1, self._res_h)
        if not self._vp_scene.frame_atoms(self._selected_atoms, aspect=aspect):
            self._on_fit_view()
            return
        self._use_interactive_cam = True
        self._review_active = False
        self.viewport.clear_blender_preview()
        self._sync_dof_state(trigger_blender=False, clear_preview=True, redraw=False)
        self._sync_bottom_pills()
        self.viewport.update()
        self.viewport._overlay.update()
        if hasattr(self, "_sync_camera_left_to_right"):
            self._sync_camera_left_to_right()
        self._record_history_snapshot()
        self._request_blender_preview()

    def open_atom_popover(self) -> bool:
        """Explicitly open the floating Atom Quick Style popover for the active selection."""
        if not self._selected_atoms or self._vp_scene is None:
            return False
        self._atom_popover_dismissed = False
        self._reposition_atom_popover()
        pop = getattr(self, "atom_popover", None)
        return bool(pop is not None and not pop.isHidden())

    def toggle_atom_popover(self) -> bool:
        pop = getattr(self, "atom_popover", None)
        if pop is not None and not pop.isHidden():
            self._dismiss_atom_popover()
            return False
        return self.open_atom_popover()

    def _dismiss_atom_popover(self) -> None:
        self._atom_popover_dismissed = True
        if hasattr(self, "atom_popover"):
            self.atom_popover.hide()

    def _apply_sel_atom_color(self, hex_col: str) -> None:
        if self._structure_cache is None or not self._selected_atoms:
            return
        hx = str(hex_col).strip().upper()
        for idx in self._selected_atoms:
            self._custom_atom_colors[int(idx)] = hx
        self._refresh_atom_appearance_ui()
        self._rebuild_viewport(reset_camera=False, trigger_preview=True, record_undo=True)
        self._flash_status(f"Set color {hx} for {len(self._selected_atoms)} atom(s)")

    def _toggle_selected_glow(self) -> None:
        if self._structure_cache is None or not self._selected_atoms:
            return
        sel = set(self._selected_atoms)
        if sel.issubset(self._light_atom_indices):
            self._light_atom_indices -= sel
            msg = f"Removed glow from {len(sel)} atom(s)"
        else:
            merged = sorted(self._light_atom_indices | sel)[:16]
            self._light_atom_indices = set(merged)
            msg = f"Enabled glow on {len(self._light_atom_indices)} atom(s)"
        self._sync_light_sources(trigger_blender=True)
        self._record_history_snapshot()
        self._reposition_atom_popover()
        self._flash_status(msg)

    def _on_popover_pin_requested(self) -> None:
        if 2 <= len(self._selection_order) <= 4:
            self._on_pin_measure()
        else:
            self._on_pin_caption()

    def _refresh_element_chips(self) -> None:
        if not hasattr(self, "_elem_chips_layout"):
            return
        if self._structure_cache is None:
            while self._elem_chips_layout.count():
                child = self._elem_chips_layout.takeAt(0)
                w = child.widget() if child is not None else None
                if w is not None:
                    w.hide()
                    w.setParent(None)
                    w.deleteLater()
            self._elem_chip_buttons.clear()
            self._elem_chips_sig = None
            self._elem_chips_host.hide()
            return
        syms = self._structure_cache.get("symbols", [])
        seen: list[str] = []
        counts: dict[str, int] = {}
        for s in syms:
            st = str(s)
            if st not in counts:
                seen.append(st)
            counts[st] = counts.get(st, 0) + 1
        sig = tuple((el, counts[el]) for el in seen)
        if self._elem_chips_sig == sig and (not seen or len(self._elem_chip_buttons) > 0):
            return
        while self._elem_chips_layout.count():
            child = self._elem_chips_layout.takeAt(0)
            w = child.widget() if child is not None else None
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._elem_chip_buttons.clear()
        self._elem_chips_sig = sig
        if not seen:
            self._elem_chips_host.hide()
            return
        for idx, el in enumerate(seen[:8]):
            btn = QPushButton(f"{el} ({counts[el]})")
            btn.setProperty("compact", "true")
            btn.setToolTip(f"Select all {el} atoms (Ctrl+Click to add/toggle)")
            btn.clicked.connect(lambda _ch=False, elem=el: self._on_element_chip_clicked(elem))
            self._elem_chips_layout.addWidget(btn, idx // 3, idx % 3)
            self._elem_chip_buttons.append(btn)
        # Element filtering & quick-selection now live in the AtomCoordTable column-0 header dropdown
        self._elem_chips_host.hide()

    def _on_element_chip_clicked(self, element: str, additive: bool | None = None) -> None:
        if self._structure_cache is None:
            return
        syms = self._structure_cache.get("symbols", [])
        matches = {i for i, s in enumerate(syms) if str(s) == element}
        if not matches:
            return
        if additive is None:
            additive = bool(_win_attr("QApplication", QApplication).keyboardModifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
        if additive:
            if matches.issubset(self._selected_atoms):
                self._selected_atoms -= matches
            else:
                self._selected_atoms |= matches
            self._selection_order = [i for i in self._selection_order if i in self._selected_atoms] + sorted(self._selected_atoms - set(self._selection_order))
        else:
            self._selected_atoms = matches
            self._selection_order = sorted(matches)
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()
        self._flash_status(f"Selected {len(self._selected_atoms)} atom(s) via chip '{element}'")

    def _on_expand_shell(self) -> None:
        if self._structure_cache is None or not self._selected_atoms:
            self._flash_status("Select 1 or more seed atoms first to expand neighbor shell")
            return
        pos = self._structure_cache.get("positions", [])
        cutoff = float(self.spin_shell_cutoff.value()) if hasattr(self, "spin_shell_cutoff") else 3.2
        expanded = find_neighbor_atoms(pos, self._selected_atoms, cutoff_a=cutoff)
        self._selected_atoms = set(expanded)
        self._selection_order = [i for i in self._selection_order if i in expanded] + sorted(expanded - set(self._selection_order))
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()
        self._flash_status(f"Expanded shell ({cutoff:.1f} Å) -> {len(expanded)} atom(s)")

    def _on_opacity_changed(self, val: int) -> None:
        self.lbl_opacity.setText(f"{val}%")
        self._sync_selection_and_alphas(trigger_blender=False, sync_list=False)

    def _on_opacity_released(self) -> None:
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_selection_outline_toggled(self, checked: bool) -> None:
        if self._vp_scene is not None:
            self._vp_scene.show_selection_highlight = bool(checked)
            self._vp_scene.show_measure_overlay = bool(checked)
            self.viewport.mark_atoms_dirty()
            self.viewport.update()
            self.viewport._overlay.update()
            self._record_history_snapshot()

    def _sync_fade_segment_ui(self) -> None:
        sel_on = bool(hasattr(self, "chk_fade_selected") and self.chk_fade_selected.isChecked())
        unsel_on = bool(hasattr(self, "chk_fade_unselected") and self.chk_fade_unselected.isChecked())
        mode = "selected" if sel_on else ("unselected" if unsel_on else "off")
        if hasattr(self, "seg_fade_mode"):
            self.seg_fade_mode.blockSignals(True)
            self.seg_fade_mode.setCurrentText(mode)
            self.seg_fade_mode.blockSignals(False)
        if hasattr(self, "slider_opacity"):
            self.slider_opacity.setEnabled(mode != "off")

    def _on_fade_mode_segment_changed(self, mode: str) -> None:
        norm = str(mode or "off").strip().lower()
        want_sel = norm == "selected"
        want_unsel = norm == "unselected"
        self.chk_fade_selected.blockSignals(True)
        self.chk_fade_unselected.blockSignals(True)
        self.chk_fade_selected.setChecked(want_sel)
        self.chk_fade_unselected.setChecked(want_unsel)
        self.chk_fade_selected.blockSignals(False)
        self.chk_fade_unselected.blockSignals(False)
        if hasattr(self, "slider_opacity"):
            self.slider_opacity.setEnabled(norm != "off")
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()

    def _on_fade_selected_toggled(self, checked: bool) -> None:
        if checked and self.chk_fade_unselected.isChecked():
            self.chk_fade_unselected.blockSignals(True)
            self.chk_fade_unselected.setChecked(False)
            self.chk_fade_unselected.blockSignals(False)
        self._sync_fade_segment_ui()
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()

    def _on_fade_unselected_toggled(self, checked: bool) -> None:
        if checked and self.chk_fade_selected.isChecked():
            self.chk_fade_selected.blockSignals(True)
            self.chk_fade_selected.setChecked(False)
            self.chk_fade_selected.blockSignals(False)
        self._sync_fade_segment_ui()
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()

    def _sync_selection_action_states(self) -> None:
        """Enable/disable Selection tab actions and refine Pin button labels based on active selection count."""
        has_doc = self._structure_cache is not None
        n_sel = len(self._selected_atoms) if has_doc else 0
        n_ord = len(self._selection_order) if has_doc else 0
        n_ann = len(getattr(self, "_annotations", []) or [])
        for attr in ("btn_sel_all", "btn_sel_spot"):
            w = getattr(self, attr, None)
            if w is not None:
                w.setEnabled(has_doc)
        for attr in ("btn_sel_inv", "btn_sel_clr", "btn_expand_shell", "spin_shell_cutoff", "btn_pin_caption", "btn_set_light"):
            w = getattr(self, attr, None)
            if w is not None:
                w.setEnabled(n_sel > 0)
        if hasattr(self, "btn_pin_measure"):
            self.btn_pin_measure.setEnabled(n_ord in (2, 3, 4))
            lbl = {2: "Pin Distance", 3: "Pin Angle", 4: "Pin Dihedral"}.get(n_ord, "Pin Measure")
            self.btn_pin_measure.setText(lbl)
        if hasattr(self, "btn_pin_tilt"):
            self.btn_pin_tilt.setEnabled(n_ord == 2)
        if hasattr(self, "btn_clear_annotations"):
            self.btn_clear_annotations.setEnabled(n_ann > 0)

    def _update_measurement_label(self) -> None:
        if self._structure_cache is None:
            self.lbl_measurement.setText("")
            if hasattr(self, "viewport") and hasattr(self.viewport, "set_measurement_hud_text"):
                self.viewport.set_measurement_hud_text("")
            if hasattr(self, "lbl_scope"):
                self.lbl_scope.setText("Scope: Scene")
            if hasattr(self, "scope_banner"):
                self.scope_banner.hide()
            self._sync_selection_action_states()
            self._sync_bottom_pills()
            return
        syms = self._structure_cache.get("symbols", [])
        pos = self._structure_cache.get("positions", [])
        has_cell = bool(self._structure_cache.get("has_cell", False))
        cell_v = self._structure_cache.get("cell") if has_cell else None
        pbc_v = self._structure_cache.get("pbc") if has_cell else None
        n_ord = len(self._selection_order)
        if 1 <= n_ord <= 4:
            summary = compute_selection_measurement(syms, pos, self._selection_order, cell_vecs=cell_v, pbc=pbc_v)
            hud_text = summary
        else:
            summary = ""
            hud_text = ""
        self.lbl_measurement.setText(summary)
        if hasattr(self, "viewport") and hasattr(self.viewport, "set_measurement_hud_text"):
            self.viewport.set_measurement_hud_text(hud_text)
        n_sel = len(self._selected_atoms)
        if hasattr(self, "lbl_scope"):
            self.lbl_scope.setText(f"Scope: Selected ({n_sel})" if n_sel > 0 else "Scope: Scene")
        if hasattr(self, "scope_banner"):
            self.scope_banner.setVisible(n_sel > 0)
        self._sync_selection_action_states()
        self._sync_collapsible_badges()
        if hasattr(self, "selection_strip") and n_sel > 0:
            n_ord = len(self._selection_order)
            # The measured value lives only in the top-right measurement HUD; the strip carries count + actions.
            if n_ord in (2, 3, 4):
                pin_lbl = {2: "Pin Distance", 3: "Pin Angle", 4: "Pin Dihedral"}.get(n_ord, "Pin Measure")
                self.btn_strip_pin.setText(pin_lbl)
            self.lbl_sel_strip.setText(f'<span style="color:#EEF3F7; font-weight:600;">Selected ({n_sel})</span>')
            self.btn_strip_pin.setVisible(n_ord in (2, 3, 4))
        self._sync_bottom_pills()

    @staticmethod
    def _annotation_dedup_key(item: dict[str, Any]) -> tuple[str, tuple[int, ...], str]:
        kind = str(item.get("kind") or item.get("type") or "").strip().lower()
        idx_list = [int(i) for i in item.get("indices", [])]
        if kind == "caption":
            return ("caption", tuple(sorted(idx_list)), "")
        return (kind, tuple(idx_list), str(item.get("axis", "")))

    def _upsert_annotation(self, item: dict[str, Any]) -> None:
        key = self._annotation_dedup_key(item)
        for idx, existing in enumerate(self._annotations):
            if self._annotation_dedup_key(existing) == key:
                replaced = dict(item)
                if "probe_id" in existing and "probe_id" not in replaced:
                    replaced["probe_id"] = existing["probe_id"]
                self._annotations[idx] = replaced
                return
        self._annotations.append(dict(item))

    def _on_pin_measure(self) -> None:
        if self._structure_cache is None:
            return
        n_sel = len(self._selection_order)
        kind_map = {2: "distance", 3: "angle", 4: "dihedral"}
        kind = kind_map.get(n_sel)
        if kind is None:
            self._flash_status("Select 2–4 atoms first to pin distance, angle, or dihedral")
            return
        # Pinning registers a live probe (Data drawer > Probes) that owns the annotation
        if self._pin_measurement_probe(kind, list(self._selection_order)) is None:
            return
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        self._flash_status(f"Pinned {kind} annotation ({len(self._annotations)} total)")

    def _on_pin_tilt(self) -> None:
        if self._structure_cache is None or len(self._selection_order) != 2:
            self._flash_status("Select exactly 2 atoms first to pin tilt angle from +z")
            return
        if self._pin_measurement_probe("tilt", list(self._selection_order), axis="z") is None:
            return
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        self._flash_status(f"Pinned tilt annotation ({len(self._annotations)} total)")

    def _on_pin_caption(self, text_override: str | None = None, pos_override: str = "auto") -> None:
        if self._structure_cache is None:
            return
        indices = list(self._selection_order) if self._selection_order else sorted(self._selected_atoms)
        if not indices:
            self._flash_status("Select 1 or more atoms first to add a caption callout")
            return
        syms = self._structure_cache.get("symbols", [])
        n_at = len(syms)
        valid_idx = [int(i) for i in indices if 0 <= int(i) < n_at]
        if not valid_idx:
            return
        target_key = ("caption", tuple(sorted(valid_idx)), "")
        existing_txt = ""
        for ex in self._annotations:
            if self._annotation_dedup_key(ex) == target_key:
                existing_txt = str(ex.get("text") or ex.get("label") or "")
                break
        if text_override is None:
            atom_desc = ", ".join(atom_label(i, syms[i]) for i in valid_idx[:4])
            if len(valid_idx) > 4:
                atom_desc += f" (+{len(valid_idx) - 4})"
            txt, ok = _win_attr("QInputDialog", QInputDialog).getMultiLineText(
                self,
                "Add Atom Caption",
                f"Description callout for {atom_desc}:",
                existing_txt,
            )
            if not ok or not txt.strip():
                return
        else:
            txt = str(text_override).strip()
            if not txt:
                return
        spec = {"type": "caption", "indices": valid_idx, "text": txt.strip(), "pos": pos_override}
        norm = normalize_annotations_list([spec], n_at)
        if not norm:
            return
        self._upsert_annotation(norm[0])
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        self._flash_status(f"Pinned caption annotation ({len(self._annotations)} total)")

    def _build_viewport_context_menu(self, pos: QPoint) -> QMenu | None:
        if self._structure_cache is None or self._vp_scene is None:
            return None
        picked = self.viewport.pick_atom(pos.x(), pos.y())
        syms = self._structure_cache.get("symbols", [])
        menu = QMenu(self)
        if picked is not None and 0 <= picked < len(syms):
            lbl = atom_label(picked, syms[picked])

            def _caption_picked() -> None:
                if picked not in self._selected_atoms:
                    self._selected_atoms = {picked}
                    self._selection_order = [picked]
                    self._sync_selection_and_alphas(trigger_blender=False)
                self._on_pin_caption()

            def _style_picked() -> None:
                if picked not in self._selected_atoms:
                    self._selected_atoms = {picked}
                    self._selection_order = [picked]
                    self._sync_selection_and_alphas(trigger_blender=False)
                self.open_atom_popover()

            menu.addAction(f"Quick Style {lbl} (Color / Glow)...", _style_picked)
            menu.addAction(f"Add Caption to {lbl}...", _caption_picked)
            if len(self._selected_atoms) > 1 and picked in self._selected_atoms:
                menu.addAction(f"Add Caption to Selected ({len(self._selected_atoms)})...", lambda: self._on_pin_caption())
        elif self._selected_atoms:
            menu.addAction("Quick Style Selected (Color / Glow)...", self.open_atom_popover)
            menu.addAction(f"Add Caption to Selected ({len(self._selected_atoms)})...", lambda: self._on_pin_caption())
        if 2 <= len(self._selection_order) <= 4:
            menu.addAction("Pin Measure", self._on_pin_measure)
        if len(self._selection_order) == 2:
            menu.addAction("Pin Tilt (+z)", self._on_pin_tilt)
        if self._annotations:
            menu.addAction("Clear Pinned Annotations", self._on_clear_annotations)
        if not menu.isEmpty():
            menu.addSeparator()
        if hasattr(self, "chk_show_legend"):
            legend_on = bool(self.chk_show_legend.isChecked())
            menu.addAction(
                "Hide Legend" if legend_on else "Show Legend",
                lambda checked=False, nxt=not legend_on: self.chk_show_legend.setChecked(nxt),
            )
        if hasattr(self, "viewport") and hasattr(self.viewport, "show_render_frame"):
            rf_on = bool(self.viewport.show_render_frame)
            menu.addAction(
                "Hide Render Frame" if rf_on else "Show Render Frame",
                lambda checked=False, nxt=not rf_on: self._set_render_frame_visible(nxt),
            )
        menu.addAction("Copy Image", self._on_copy_image)
        menu.addAction("Fit View", self._on_fit_view)
        if hasattr(self, "_show_favorites_popover"):
            menu.addSeparator()
            menu.addAction(
                "Customize Favorites Toolbar...",
                lambda _c=False, p=pos: self._show_favorites_popover(self.viewport.mapToGlobal(p)),
            )
        elif hasattr(self, "_build_favorites_menu"):
            menu.addSeparator()
            fav_sub = self._build_favorites_menu()
            fav_sub.setTitle("Customize Favorites Toolbar...")
            menu.addMenu(fav_sub)
        return menu

    def _on_viewport_context_menu(self, pos: QPoint) -> None:
        menu = self._build_viewport_context_menu(pos)
        if menu is not None:
            menu.exec(self.viewport.mapToGlobal(pos))

    def _set_render_frame_visible(self, visible: bool) -> None:
        if hasattr(self, "viewport") and hasattr(self.viewport, "set_show_render_frame"):
            self.viewport.set_show_render_frame(bool(visible))
        if hasattr(self, "_sync_compare_viewport_prefs"):
            self._sync_compare_viewport_prefs()
        if hasattr(self, "_save_qsettings"):
            self._save_qsettings()
        self._flash_status("Render frame guide shown" if visible else "Render frame guide hidden")

    def _on_clear_annotations(self) -> None:
        if not self._annotations:
            self._flash_status("No pinned annotations to clear")
            return
        self._annotations.clear()
        if hasattr(self, "_unpin_all_probes"):
            self._unpin_all_probes()  # probes stay listed in the data drawer, just no longer pinned
        self._sync_selection_action_states()
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        self._flash_status("Cleared pinned annotations")

    def _sync_selection_and_alphas(
        self,
        trigger_blender: bool = False,
        sync_list: bool = True,
        alphas_override: list[float] | None = None,
    ) -> None:
        if self._structure_cache is None:
            return
        if self._color_by_selection_stale():
            # Selected/Unselected color-by scope follows the selection: recolor and sync in one pass.
            if alphas_override is None:
                self._rebuild_viewport(reset_camera=False, trigger_preview=trigger_blender, record_undo=False)
                return
            self._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)
        n = len(self._structure_cache.get("symbols", []))
        if alphas_override is not None:
            alphas = list(alphas_override)
        elif self.chk_fade_unselected.isChecked() and self._selected_atoms:
            alphas = compute_atom_alphas(
                n,
                self._selected_atoms,
                self.slider_opacity.value() / 100.0,
                invert=True,
            )
        elif self.chk_fade_selected.isChecked() and self._selected_atoms:
            alphas = compute_atom_alphas(
                n,
                self._selected_atoms,
                self.slider_opacity.value() / 100.0,
                invert=False,
            )
        else:
            alphas = [1.0] * n

        pos = self._structure_cache.get("positions", [])
        if alphas_override is None and hasattr(self, "chk_z_depth_fade") and self.chk_z_depth_fade.isChecked() and len(pos) == n and n > 0:
            z_alphas = compute_depth_fade_alphas(pos, min_alpha=0.25, max_alpha=1.0)
            alphas = [round(a * za, 3) for a, za in zip(alphas, z_alphas)]
        if hasattr(self, "combo_slice_mode"):
            s_mode = self.combo_slice_mode.currentText().strip().lower()
            if s_mode != "none" and len(pos) == n and n > 0:
                quat = self._vp_scene.quat if self._vp_scene is not None else (1.0, 0.0, 0.0, 0.0)
                has_cell = bool(self._structure_cache.get("has_cell", False))
                mask = compute_slice_mask(
                    pos,
                    mode=s_mode,
                    depth_fraction=float(self.slider_slice_depth.value()) / 100.0,
                    quat=quat,
                    cell_vecs=self._structure_cache.get("cell") if has_cell else None,
                    origin=self._structure_cache.get("origin") if has_cell else None,
                )
                alphas = [a if keep else 0.0 for a, keep in zip(alphas, mask)]
        if alphas_override is None:
            inline_alphas = getattr(self, "_inline_atom_alphas", None)
            if isinstance(inline_alphas, dict) and inline_alphas:
                for idx_a, a_val in inline_alphas.items():
                    if 0 <= int(idx_a) < n:
                        alphas[int(idx_a)] = max(0.0, min(1.0, float(a_val)))
            inline_hidden = getattr(self, "_inline_hidden_atoms", None)
            if isinstance(inline_hidden, set) and inline_hidden:
                for idx_h in inline_hidden:
                    if 0 <= int(idx_h) < n:
                        alphas[int(idx_h)] = 0.0

        alphas_changed = self._structure_cache.get("alphas") != alphas
        if alphas_changed:
            self._structure_cache["alphas"] = alphas
            self._written_struct_version = -1
            self._struct_edit_seq += 1

        if self._vp_scene is not None:
            self._vp_scene.selected_atoms = set(self._selected_atoms)
            self._vp_scene.selection_order = list(self._selection_order)
            self._vp_scene.atom_alphas = np.clip(np.asarray(alphas, dtype=np.float64), 0.0, 1.0)
            if alphas_changed:
                self._bump_preview_seq()
                self._raw_preview_pil = None
                self.viewport.clear_blender_preview()
            has_vecs = self._is_vp_vectors_active()
            self.viewport.mark_dirty(
                atoms=True,
                bonds=bool(alphas_changed and (len(self._vp_scene.bond_i) > 0 or has_vecs)),
                poly=bool(alphas_changed and has_vecs),
            )
            self.viewport.update()
            self.viewport._overlay.update()

        self._update_measurement_label()
        self._refresh_atom_appearance_ui()
        if hasattr(self, "_refresh_inline_sel_anchor"):
            self._refresh_inline_sel_anchor(reset_detach=False)
        if hasattr(self, "emit_reverse_spatial_feedback"):
            self.emit_reverse_spatial_feedback(copy_to_clipboard=False)
        if hasattr(self, "_bump_scene_state_rev"):
            self._bump_scene_state_rev()
        if hasattr(self, "_sync_document"):
            self._sync_document()
        if trigger_blender:
            self._request_blender_preview()

    def _select_all_atoms(self) -> None:
        if self._structure_cache is None:
            return
        n = len(self._structure_cache.get("symbols", []))
        self._selected_atoms = set(range(n))
        self._selection_order = list(range(n))
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()

    def _invert_selection(self) -> None:
        if self._structure_cache is None:
            return
        n = len(self._structure_cache.get("symbols", []))
        self._selected_atoms = set(range(n)) - self._selected_atoms
        self._selection_order = sorted(self._selected_atoms)
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()

    def _clear_selection(self) -> None:
        self._selected_atoms.clear()
        self._selection_order.clear()
        self._atom_popover_dismissed = True
        if hasattr(self, "atom_popover"):
            self.atom_popover.hide()
        self._sync_selection_and_alphas(trigger_blender=True)

    def _apply_spotlight(self) -> None:
        if self._structure_cache is None:
            return
        syms = self._structure_cache.get("symbols", [])
        pos = self._structure_cache.get("positions", [])
        focal, alphas = compute_adsorbate_spotlight_alphas(syms, pos, focal_indices=self._selected_atoms or None)
        self._selected_atoms = set(focal)
        self._selection_order = sorted(focal)
        self._sync_selection_and_alphas(trigger_blender=True, alphas_override=alphas)
        self._flash_status(f"Spotlight applied ({len(focal)} focal atoms)")

    def _build_light_sources_list(self, style: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if self._structure_cache is None or not self._light_atom_indices:
            return []
        syms = self._structure_cache.get("symbols", [])
        sl_list = self._structure_cache.get("site_labels")
        st = style if style is not None else self._resolve_style_dict()
        power = (
            round(self.slider_light_power.value() / 100.0, 3)
            if hasattr(self, "slider_light_power")
            else round(float(getattr(self, "_light_power_fallback", 100)) / 100.0, 3)
        )
        halo = (
            round(self.slider_light_halo.value() / 100.0, 3)
            if hasattr(self, "slider_light_halo")
            else round(float(getattr(self, "_light_halo_fallback", 100)) / 100.0, 3)
        )
        style_map = {int(e["index"]): e for e in self._style_light_entries if "index" in e}
        out: list[dict[str, Any]] = []
        for idx in sorted(self._light_atom_indices):
            if 0 <= idx < len(syms):
                sl = str(sl_list[idx]) if (isinstance(sl_list, list) and idx < len(sl_list) and sl_list[idx]) else None
                col = self._light_custom_color or str((style_map.get(idx) or {}).get("color") or resolve_element_color(str(syms[idx]), st, sl))
                out.append({"index": int(idx), "color": col, "intensity": power, "halo": halo})
        return out

    def _refresh_light_source_ui(self) -> None:
        if hasattr(self, "lbl_light_sources"):
            if self._structure_cache is not None and self._light_atom_indices:
                syms = self._structure_cache.get("symbols", [])
                labels = [atom_label(i, str(syms[i])) for i in sorted(self._light_atom_indices) if 0 <= i < len(syms)]
                self.lbl_light_sources.setText(f"Lights: {', '.join(labels)}" if labels else "Lights: None")
            else:
                self.lbl_light_sources.setText("Lights: None")
        if hasattr(self, "btn_light_color"):
            self.btn_light_color.setText(
                f"Color: {self._light_custom_color}" if self._light_custom_color else "Color: Auto"
            )

    def _sync_light_sources(self, trigger_blender: bool = False, clear_preview: bool = True) -> None:
        lights = self._build_light_sources_list()
        if self._structure_cache is not None and self._structure_cache.get("light_sources", []) != lights:
            if lights:
                self._structure_cache["light_sources"] = lights
            else:
                self._structure_cache.pop("light_sources", None)
            self._written_struct_version = -1
            self._struct_edit_seq += 1
        if self._vp_scene is not None:
            self._vp_scene.light_sources = list(lights)
            if clear_preview:
                self._bump_preview_seq()
                self._raw_preview_pil = None
                self.viewport.clear_blender_preview()
            self.viewport.mark_dirty(glows=True)
            self.viewport.update()
        self._refresh_light_source_ui()
        if trigger_blender:
            self._request_blender_preview()

    def _on_set_selected_as_light(self) -> None:
        if self._structure_cache is None or not self._selected_atoms:
            self._flash_status("Select 1 or more atoms first to set as light source")
            return
        chosen = sorted(self._selected_atoms)[:16]
        truncated = len(self._selected_atoms) > 16
        self._light_atom_indices = set(chosen)
        self._selected_atoms.clear()
        self._selection_order.clear()
        self._sync_selection_and_alphas(trigger_blender=False)
        self._sync_light_sources(trigger_blender=True)
        self._record_history_snapshot()
        msg = f"Atom light source set on {len(self._light_atom_indices)} atom(s)"
        if truncated:
            msg += " (capped at 16 max emitters)"
        self._flash_status(msg)

    def _on_clear_light_sources(self) -> None:
        if not self._light_atom_indices:
            return
        self._light_atom_indices.clear()
        self._sync_light_sources(trigger_blender=True)
        self._record_history_snapshot()
        self._flash_status("Cleared atom light sources")

    def _on_pick_light_color(self) -> None:
        init_col = QColor(self._light_custom_color or "#3B82F6")
        col = _win_attr("QColorDialog", QColorDialog).getColor(init_col, self, "Choose Atom Light Color")
        if col.isValid():
            self._light_custom_color = col.name().upper()
            self._sync_light_sources(trigger_blender=True)
            self._record_history_snapshot()

    def _on_reset_light_color(self) -> None:
        if not self._light_custom_color:
            return
        self._light_custom_color = ""
        self._sync_light_sources(trigger_blender=True)
        self._record_history_snapshot()

    def _refresh_atom_appearance_ui(self) -> None:
        if not hasattr(self, "combo_sel_atom_style"):
            return
        sel = sorted(self._selected_atoms)
        st_labels = {"": "Default", "vdw": "Space-Filling", "ball_stick": "Ball & Stick", "licorice": "Licorice"}
        mat_labels = {"": "Default", **{k: s.title for k, s in FINISHES.items()}}

        cur_st_lbl = "Default"
        cur_mat_lbl = "Default"
        cur_col_lbl = "Element Default"
        cur_col_ss = ""
        if sel:
            st_vals = {self._custom_atom_styles.get(i, "") for i in sel}
            if len(st_vals) == 1:
                cur_st_lbl = st_labels.get(next(iter(st_vals)), "Default")
            mat_vals = {normalize_finish_key(self._custom_atom_materials.get(i, "")) for i in sel}
            if len(mat_vals) == 1:
                cur_mat_lbl = mat_labels.get(next(iter(mat_vals)), "Default")
            col_vals = {self._custom_atom_colors.get(i, "") for i in sel}
            if len(col_vals) == 1:
                only_col = next(iter(col_vals))
                if only_col:
                    cur_col_lbl = only_col.upper()
                    cur_col_ss = f"border-left: 6px solid {cur_col_lbl};"

        for cb, txt in ((self.combo_sel_atom_style, cur_st_lbl), (self.combo_sel_atom_material, cur_mat_lbl)):
            cb.blockSignals(True)
            cb.setCurrentText(txt)
            cb.blockSignals(False)
        self.btn_sel_atom_color.setText(cur_col_lbl)
        self.btn_sel_atom_color.setStyleSheet(cur_col_ss)

        parts: list[str] = []
        if self._custom_atom_styles:
            parts.append(f"{len(self._custom_atom_styles)} style")
        if self._custom_atom_materials:
            parts.append(f"{len(self._custom_atom_materials)} material")
        if self._custom_atom_colors:
            parts.append(f"{len(self._custom_atom_colors)} color")
        if parts:
            self.lbl_atom_appearance.setText(f"Overrides: {', '.join(parts)}")
        else:
            self.lbl_atom_appearance.setText("Overrides: None (select atoms to customize)")

    def _on_sel_atom_style_changed(self, text: str) -> None:
        if self._restoring_history or self._structure_cache is None:
            return
        if not self._selected_atoms:
            self._flash_status("Select atoms first to apply per-atom Style")
            self._refresh_atom_appearance_ui()
            return
        norm = normalize_atom_style_name(text)
        for idx in self._selected_atoms:
            if norm:
                self._custom_atom_styles[int(idx)] = norm
            else:
                self._custom_atom_styles.pop(int(idx), None)
        self._refresh_atom_appearance_ui()
        self._rebuild_viewport(reset_camera=False, trigger_preview=True, record_undo=True)
        self._flash_status(f"Updated atom style ({text}) for {len(self._selected_atoms)} atom(s)")

    def _on_sel_atom_material_changed(self, text: str) -> None:
        if self._restoring_history or self._structure_cache is None:
            return
        if not self._selected_atoms:
            self._flash_status("Select atoms first to apply per-atom Material")
            self._refresh_atom_appearance_ui()
            return
        fin_key = normalize_finish_key(text)
        for idx in self._selected_atoms:
            if fin_key:
                self._custom_atom_materials[int(idx)] = fin_key
            else:
                self._custom_atom_materials.pop(int(idx), None)
        self._refresh_atom_appearance_ui()
        self._rebuild_viewport(reset_camera=False, trigger_preview=True, record_undo=True)
        self._flash_status(f"Updated atom material ({text}) for {len(self._selected_atoms)} atom(s)")

    def _on_pick_sel_atom_color(self) -> None:
        if self._structure_cache is None or not self._selected_atoms:
            self._flash_status("Select atoms first to pick a custom atom color")
            return
        first_idx = sorted(self._selected_atoms)[0]
        syms = self._structure_cache.get("symbols", [])
        sl_list = self._structure_cache.get("site_labels")
        sl = sl_list[first_idx] if isinstance(sl_list, list) and first_idx < len(sl_list) else None
        init_hex = self._custom_atom_colors.get(first_idx) or (
            resolve_element_color(syms[first_idx], self._resolve_style_dict(), sl or None)
            if first_idx < len(syms)
            else "#38BDF8"
        )
        col = _win_attr("QColorDialog", QColorDialog).getColor(QColor(init_hex), self, "Choose Selected Atom(s) Color")
        if not col.isValid():
            return
        hx = col.name().upper()
        for idx in self._selected_atoms:
            self._custom_atom_colors[int(idx)] = hx
        self._refresh_atom_appearance_ui()
        self._rebuild_viewport(reset_camera=False, trigger_preview=True, record_undo=True)
        self._flash_status(f"Set color {hx} for {len(self._selected_atoms)} atom(s)")

    def _on_reset_sel_atom_color(self) -> None:
        if not self._custom_atom_colors:
            return
        changed = False
        if self._selected_atoms:
            for idx in self._selected_atoms:
                if int(idx) in self._custom_atom_colors:
                    self._custom_atom_colors.pop(int(idx), None)
                    changed = True
        else:
            self._custom_atom_colors.clear()
            changed = True
        if changed:
            self._refresh_atom_appearance_ui()
            self._rebuild_viewport(reset_camera=False, trigger_preview=True, record_undo=True)
            self._flash_status("Reset custom atom color override(s)")

    def _on_clear_atom_appearance(self) -> None:
        changed = False
        if self._selected_atoms:
            for idx in self._selected_atoms:
                k = int(idx)
                for d in (self._custom_atom_styles, self._custom_atom_materials, self._custom_atom_colors):
                    if k in d:
                        d.pop(k, None)
                        changed = True
        else:
            if self._custom_atom_styles or self._custom_atom_materials or self._custom_atom_colors:
                self._custom_atom_styles.clear()
                self._custom_atom_materials.clear()
                self._custom_atom_colors.clear()
                changed = True
        if changed:
            self._refresh_atom_appearance_ui()
            self._rebuild_viewport(reset_camera=False, trigger_preview=True, record_undo=True)
            self._flash_status("Cleared per-atom appearance overrides")

    def _on_light_power_changed(self, val: int) -> None:
        if hasattr(self, "lbl_light_power"):
            self.lbl_light_power.setText(f"{val / 100.0:.1f}×")
        self._sync_light_sources(trigger_blender=False, clear_preview=bool(self._light_atom_indices))

    def _on_light_halo_changed(self, val: int) -> None:
        if hasattr(self, "lbl_light_halo"):
            self.lbl_light_halo.setText(f"{val}%")
        if not self._light_atom_indices:
            return
        if self._raw_preview_pil is not None and self._vp_scene is not None and not self.viewport.is_interacting:
            self._sync_light_sources(trigger_blender=False, clear_preview=False)
            comp = render_emitter_glow_underlay(
                self._raw_preview_pil.copy(),
                self._vp_scene,
                self._raw_preview_pil.width,
                self._raw_preview_pil.height,
            )
            self.viewport.set_blender_preview(comp)
        else:
            # Keep any in-flight Cycles preview request intact; _on_preview_done composites the latest halo.
            self._sync_light_sources(trigger_blender=False, clear_preview=False)

    def _on_light_slider_released(self) -> None:
        if self._light_atom_indices:
            self._request_blender_preview()
        self._record_history_snapshot()

    def _on_light_halo_released(self) -> None:
        if self._light_atom_indices and not self.viewport.has_blender_preview():
            self._request_blender_preview()
        self._record_history_snapshot()

    def _compute_dof_focus_point(self) -> list[float] | None:
        if self._structure_cache is None or not self._dof_focus_atoms:
            return None
        pos = self._structure_cache.get("positions", [])
        pts = [pos[i] for i in sorted(self._dof_focus_atoms) if 0 <= i < len(pos)]
        if not pts:
            return None
        mean_pt = np.mean(np.asarray(pts, dtype=np.float64), axis=0)
        return [float(mean_pt[0]), float(mean_pt[1]), float(mean_pt[2])]

    def _current_dof_aperture(self) -> float:
        return round(0.0012 * float(self.slider_dof_blur.value()), 5)

    def _sync_dof_state(
        self,
        trigger_blender: bool = False,
        clear_preview: bool = True,
        redraw: bool = True,
    ) -> None:
        fp = self._compute_dof_focus_point()
        if fp is None and self._vp_scene is not None and self._vp_scene.dof_focus_point is not None:
            fp = [float(v) for v in self._vp_scene.dof_focus_point]
        if self._vp_scene is not None and fp is not None:
            _, _, back = quat_to_axes(self._vp_scene.quat)
            offset = float(np.dot(np.asarray(fp, dtype=np.float64) - self._vp_scene.target, back))
            slider_val = max(-300, min(300, int(round(offset * 10.0))))
            self.slider_dof_focus.blockSignals(True)
            self.slider_dof_focus.setValue(slider_val)
            self.slider_dof_focus.blockSignals(False)
        else:
            offset = self.slider_dof_focus.value() / 10.0

        self.lbl_dof_focus.setText(f"{offset:+.1f} Å")
        if self._structure_cache is not None and self._dof_focus_atoms:
            syms = self._structure_cache.get("symbols", [])
            labels = [atom_label(i, str(syms[i])) for i in sorted(self._dof_focus_atoms) if 0 <= i < len(syms)]
            self.lbl_dof_target.setText(f"Focus: {', '.join(labels)} ({offset:+.1f} Å)")
        elif abs(offset) < 0.05:
            self.lbl_dof_target.setText("Focus Plane: Center (0.0 Å)")
        else:
            self.lbl_dof_target.setText(f"Focus Plane: {offset:+.1f} Å")

        enabled = bool(self.chk_dof.isChecked())
        aperture = self._current_dof_aperture()
        raw_fstop = getattr(self._vp_scene, "dof_fstop", None) if self._vp_scene is not None else None
        try:
            fstop_val = float(raw_fstop) if raw_fstop is not None else None
        except (TypeError, ValueError):
            fstop_val = None
        fstop = fstop_val if (fstop_val is not None and math.isfinite(fstop_val) and fstop_val > 0.0) else None
        if self._structure_cache is not None:
            if enabled:
                dof_dict: dict[str, Any] = {
                    "enabled": True,
                    "focus_offset": round(offset, 3),
                    "aperture": aperture,
                }
                if fstop is not None:
                    dof_dict["fstop"] = round(fstop, 6)
                if fp is not None:
                    dof_dict["focus_point"] = [round(v, 5) for v in fp]
                if self._structure_cache.get("dof") != dof_dict:
                    self._structure_cache["dof"] = dof_dict
                    self._written_struct_version = -1
                    self._struct_edit_seq += 1
            elif "dof" in self._structure_cache:
                self._structure_cache.pop("dof", None)
                self._written_struct_version = -1
                self._struct_edit_seq += 1

        if self._vp_scene is not None:
            self._vp_scene.dof_enabled = enabled
            self._vp_scene.dof_focus_offset = float(offset)
            self._vp_scene.dof_aperture = float(aperture)
            if clear_preview:
                self._bump_preview_seq()
                self._raw_preview_pil = None
                self.viewport.clear_blender_preview()
            if redraw:
                self.viewport.update()

        if trigger_blender:
            self._request_blender_preview()

    def _on_dof_toggled(self, _checked: bool) -> None:
        self._sync_dof_state(trigger_blender=True)
        self._sync_collapsible_badges()
        self._record_history_snapshot()

    def _on_dof_focus_selected(self) -> None:
        if self._structure_cache is None or not self._selected_atoms:
            self._flash_status("Select 1 or more atoms first to lock Bokeh focus")
            return
        self._dof_focus_atoms = set(self._selected_atoms)
        self._selected_atoms.clear()
        self._selection_order.clear()
        self._sync_selection_and_alphas(trigger_blender=False)
        if not self.chk_dof.isChecked():
            self.chk_dof.blockSignals(True)
            self.chk_dof.setChecked(True)
            self.chk_dof.blockSignals(False)
        self._sync_dof_state(trigger_blender=True)
        self._record_history_snapshot()
        self._flash_status(f"Bokeh focus locked on {len(self._dof_focus_atoms)} atom(s)")

    def _on_dof_focus_reset(self) -> None:
        self._dof_focus_atoms.clear()
        if self._vp_scene is not None:
            self._vp_scene.dof_focus_point = None
        self.slider_dof_focus.blockSignals(True)
        self.slider_dof_focus.setValue(0)
        self.slider_dof_focus.blockSignals(False)
        self._sync_dof_state(trigger_blender=True)
        self._record_history_snapshot()
        self._flash_status("Bokeh focus reset to structure center")

    def _on_dof_focus_slider_changed(self, _val: int) -> None:
        self._dof_focus_atoms.clear()
        if self._vp_scene is not None:
            self._vp_scene.dof_focus_point = None
        self._sync_dof_state(trigger_blender=False, clear_preview=bool(self.chk_dof.isChecked()))

    def _on_dof_blur_slider_changed(self, val: int) -> None:
        self.lbl_dof_blur.setText(f"{val}%")
        if self._vp_scene is not None:
            self._vp_scene.dof_fstop = None
        self._sync_dof_state(trigger_blender=False, clear_preview=bool(self.chk_dof.isChecked()))

    def _on_dof_slider_released(self) -> None:
        if self.chk_dof.isChecked():
            self._request_blender_preview()
        self._record_history_snapshot()

    def _step_frame(self, delta: int) -> None:
        if not self._trajectory_frames:
            return
        idx = max(0, min(len(self._trajectory_frames) - 1, self._trajectory_index + delta))
        if idx != self._trajectory_index:
            self.slider_frame.setValue(idx)
            self._request_blender_preview()

    def _is_traj_scrubbing(self) -> bool:
        slider_down = bool(hasattr(self, "slider_frame") and self.slider_frame.isSliderDown())
        return bool(getattr(self, "_scrubbing", False) or slider_down)

    def _on_frame_slider_pressed(self) -> None:
        self._scrubbing = True

    def _schedule_scrub_debounce_restore(self) -> None:
        timer = getattr(self, "_traj_scrub_debounce_timer", None)
        if timer is None:
            timer = QTimer(self)  # type: ignore[arg-type]
            timer.setSingleShot(True)
            timer.timeout.connect(self._on_traj_scrub_debounce)
            self._traj_scrub_debounce_timer = timer
        timer.start(120)

    def _on_traj_scrub_debounce(self) -> None:
        if hasattr(self, "slider_frame") and self.slider_frame.isSliderDown():
            return
        self._scrubbing = False
        if getattr(self, "_traj_rebond_pending", False):
            self._commit_pending_traj_rebond()
        if getattr(self, "_traj_poly_pending", False) or getattr(self, "_traj_hbonds_pending", False):
            self._commit_pending_traj_overlays()

    def _commit_pending_traj_overlays(self) -> None:
        poly_pending = bool(getattr(self, "_traj_poly_pending", False))
        hb_pending = bool(getattr(self, "_traj_hbonds_pending", False))
        self._traj_poly_pending = False
        self._traj_hbonds_pending = False
        if (not poly_pending and not hb_pending) or self._structure_cache is None or self._vp_scene is None:
            return
        vp = self._vp_scene
        frame = self._structure_cache
        syms = frame.get("symbols", [])
        pos = frame.get("positions", [])
        n = len(syms)
        if len(pos) != n or n != len(vp.positions):
            return
        dirty_lines = False
        dirty_poly = False
        if poly_pending:
            had_poly = bool(vp.polyhedra)
            if self.chk_polyhedra.isChecked() and n >= 5:
                style = self._resolve_style_dict()
                new_polys = find_coordination_polyhedra(
                    syms,
                    pos,
                    style=style,
                    cell_vecs=vp.cell_vecs if vp.has_cell else None,
                    pbc=frame.get("pbc"),
                    bond_rules=self._active_bond_rules(),
                )
                frame["polyhedra"] = new_polys
                vp.update_frame_positions(pos, rebond=False, new_polyhedra=new_polys)
                self._written_struct_version = -1
                self._struct_edit_seq += 1
                dirty_poly = True
                dirty_lines = True
            elif had_poly:
                frame.pop("polyhedra", None)
                vp.update_frame_positions(pos, rebond=False, new_polyhedra=[])
                self._written_struct_version = -1
                self._struct_edit_seq += 1
                dirty_poly = True
                dirty_lines = True
        if hb_pending:
            had_dashed = bool(vp.dashed_pairs)
            dashed_list: list[list[int]] = []
            if self.chk_hbonds.isChecked() and n > 1:
                dashed_list = [
                    [ia, ib]
                    for ia, ib in find_dashed_contacts(
                        syms,
                        vp.positions,
                        bond_i=vp.bond_i,
                        bond_j=vp.bond_j,
                        mode="hbond",
                        d_min=1.55,
                        d_max=2.55,
                        ghost_start_index=vp._ghost_start_index,
                        cell=vp.cell_vecs if vp.has_cell else None,
                        pbc=vp.pbc if vp.has_cell else None,
                    )
                ]
            if frame.get("dashed_bonds", []) != dashed_list:
                frame["dashed_bonds"] = dashed_list
                self._written_struct_version = -1
                self._struct_edit_seq += 1
            vp.dashed_pairs = [(p[0], p[1]) for p in dashed_list]
            if had_dashed or bool(vp.dashed_pairs):
                dirty_lines = True
        if dirty_lines or dirty_poly:
            self.viewport.mark_dirty(lines=dirty_lines, poly=dirty_poly)
            self.viewport.update()

    def _toggle_traj_play(self, playing: bool) -> None:
        if not hasattr(self, "_traj_play_timer"):
            return
        if playing and len(self._trajectory_frames) > 1:
            self.btn_play_traj.setText("Pause")
            n_frames = len(self._trajectory_frames)
            self._traj_clock = PlaybackClock(n_frames, self._trajectory_index, playback_fps(n_frames))
            self._traj_clock_index = self._trajectory_index
            self._traj_play_timer.start()
        else:
            self._traj_play_timer.stop()
            self._end_traj_blend()
            self._scrubbing = False
            self.btn_play_traj.setText("Play")
            if self.btn_play_traj.isChecked():
                self.btn_play_traj.blockSignals(True)
                self.btn_play_traj.setChecked(False)
                self.btn_play_traj.blockSignals(False)
            if self._traj_rebond_pending:
                self._commit_pending_traj_rebond()
            if getattr(self, "_traj_poly_pending", False) or getattr(self, "_traj_hbonds_pending", False):
                self._commit_pending_traj_overlays()
            if self._trajectory_frames:
                self._request_blender_preview()

    def _on_traj_bond_mode_changed(self, text: str) -> None:
        mode = str(text or "Auto").strip()
        if mode not in ("Auto", "Dynamic", "Fixed"):
            mode = "Auto"
        self._traj_bond_mode = mode
        if mode == "Fixed":
            self._traj_rebond_pending = False
        elif self._traj_rebond_pending or self._traj_bonds_stale:
            self._commit_pending_traj_rebond()

    def _commit_pending_traj_rebond(self) -> None:
        if (
            (not self._traj_rebond_pending and not self._traj_bonds_stale)
            or self._structure_cache is None
            or self._vp_scene is None
        ):
            self._traj_rebond_pending = False
            self._traj_bonds_stale = False
            return
        pos = self._structure_cache.get("positions", [])
        n = len(self._structure_cache.get("symbols", []))
        if len(pos) != n or n != len(self._vp_scene.positions):
            self._traj_rebond_pending = False
            self._traj_bonds_stale = False
            return
        had_bonds = len(self._vp_scene.bond_i) > 0
        t0 = time.perf_counter()
        self._vp_scene.update_frame_positions(
            pos,
            rebond=True,
            bond_cfg=self._vp_scene._bond_cfg,
        )
        self._traj_last_rebond_ms = (time.perf_counter() - t0) * 1000.0
        self._traj_rebond_pending = False
        self._traj_bonds_stale = False
        self._traj_hbonds_pending = False
        had_dashed = bool(self._vp_scene.dashed_pairs)
        dashed_list: list[list[int]] = []
        if self.chk_hbonds.isChecked() and n > 1:
            syms = self._structure_cache.get("symbols", [])
            dashed_list = [
                [ia, ib]
                for ia, ib in find_dashed_contacts(
                    syms,
                    self._vp_scene.positions,
                    bond_i=self._vp_scene.bond_i,
                    bond_j=self._vp_scene.bond_j,
                    mode="hbond",
                    d_min=1.55,
                    d_max=2.55,
                    ghost_start_index=self._vp_scene._ghost_start_index,
                    cell=self._vp_scene.cell_vecs if self._vp_scene.has_cell else None,
                    pbc=self._vp_scene.pbc if self._vp_scene.has_cell else None,
                )
            ]
        if self._structure_cache.get("dashed_bonds", []) != dashed_list:
            self._structure_cache["dashed_bonds"] = dashed_list
            self._written_struct_version = -1
            self._struct_edit_seq += 1
        self._vp_scene.dashed_pairs = [(p[0], p[1]) for p in dashed_list]
        has_vecs = self._is_vp_vectors_active()
        self.viewport.mark_dirty(
            bonds=bool(had_bonds or len(self._vp_scene.bond_i) > 0 or has_vecs),
            lines=bool(self.chk_hbonds.isChecked() or had_dashed),
        )
        self.viewport.update()

    def _on_frame_slider_released(self) -> None:
        timer = getattr(self, "_traj_scrub_debounce_timer", None)
        if timer is not None:
            timer.stop()
        self._scrubbing = False
        if self._traj_rebond_pending:
            self._commit_pending_traj_rebond()
        if getattr(self, "_traj_poly_pending", False) or getattr(self, "_traj_hbonds_pending", False):
            self._commit_pending_traj_overlays()
        if hasattr(self, "_sync_document") and self._structure_cache is not None:
            self._sync_document()  # scrubbing ended: the data drawer may compute CN again
        self._request_blender_preview()

    def _stop_traj_play(self) -> None:
        if hasattr(self, "_traj_play_timer"):
            self._traj_play_timer.stop()
        self._end_traj_blend()
        self._scrubbing = False
        if hasattr(self, "btn_play_traj"):
            self.btn_play_traj.blockSignals(True)
            self.btn_play_traj.setChecked(False)
            self.btn_play_traj.setText("Play")
            self.btn_play_traj.blockSignals(False)
        if getattr(self, "_traj_poly_pending", False) or getattr(self, "_traj_hbonds_pending", False):
            self._commit_pending_traj_overlays()
        if hasattr(self, "_sync_document") and self._structure_cache is not None:
            self._sync_document()  # playback ended: the data drawer may compute CN again

    def _tick_traj_play(self) -> None:
        """Show the frame due now; between source frames, draw display-only in-between positions."""
        n_frames = len(self._trajectory_frames)
        if n_frames <= 1:
            self._stop_traj_play()
            return
        clock = getattr(self, "_traj_clock", None)
        if clock is None or clock.n_frames != n_frames:
            clock = self._traj_clock = PlaybackClock(n_frames, self._trajectory_index, playback_fps(n_frames))
            self._traj_clock_index = self._trajectory_index
        if getattr(self, "_exporting_animation", False) or self._is_traj_scrubbing():
            self._end_traj_blend()
            clock.seek(self._trajectory_index)
            self._traj_clock_index = self._trajectory_index
            return
        if self._trajectory_index != getattr(self, "_traj_clock_index", self._trajectory_index):
            clock.seek(self._trajectory_index)  # the user picked another frame while playing
        idx, frac = clock.advance(time.perf_counter())
        self._traj_clock_index = idx
        if idx != self._trajectory_index:
            self._end_traj_blend(redraw=False)  # the frame change redraws
            self.slider_frame.setValue(idx)
            return
        self._draw_traj_blend(idx, frac)

    def _can_blend_traj(self) -> bool:
        """False while the view shows values or geometry computed from the exact source positions."""
        vp = self._vp_scene
        return bool(
            vp is not None
            and self._structure_cache is not None
            and not self.viewport._use_software_fallback()  # CPU drawing is too slow for extra images
            and not self._selected_atoms
            and not self._annotations
            and not vp.polyhedra
            and not vp.dashed_pairs
            and not vp.light_sources
            and not self._is_vp_vectors_active()
            and not self._dof_focus_atoms
        )

    def _draw_traj_blend(self, idx: int, frac: float) -> None:
        vp = self._vp_scene
        if not self._can_blend_traj() or idx + 1 >= len(self._trajectory_frames):
            self._end_traj_blend()
            return
        blend = getattr(self, "_traj_blend", None)
        if blend is None or blend[0] is not vp or blend[1] is not self._structure_cache:
            self._end_traj_blend()
            step = frame_step(self._structure_cache, self._trajectory_frames[idx + 1])
            if step is not None and (len(step[0]) != len(vp.positions) or (step[2] is not None and vp.lattice_planes)):
                step = None
            blend = self._traj_blend = (vp, self._structure_cache, step)
        step = blend[2]
        if step is None:
            return
        pos, disp, dcell = step
        cell = None if dcell is None else np.asarray(self._structure_cache["cell"], dtype=np.float64) + frac * dcell
        vp.update_frame_positions(pos + frac * disp, new_cell=cell)
        vp.source_positions = pos
        self.viewport.mark_dirty(atoms=True, bonds=len(vp.bond_i) > 0, lines=cell is not None)
        self.viewport.update()

    def _end_traj_blend(self, *, redraw: bool = True) -> None:
        """Put the exact source positions back after in-between drawing."""
        blend = getattr(self, "_traj_blend", None)
        self._traj_blend = None
        if blend is None or blend[2] is None:
            return
        vp, frame, (_pos, _disp, dcell) = blend
        vp.source_positions = None
        if vp is self._vp_scene and self._structure_cache is not None:
            frame = self._structure_cache  # an edit while playing may have replaced the frame
        if len(vp.positions) != len(frame.get("positions", [])):
            return
        vp.update_frame_positions(frame["positions"], new_cell=None if dcell is None else frame.get("cell"))
        if redraw and vp is self._vp_scene:
            self.viewport.mark_dirty(atoms=True, bonds=len(vp.bond_i) > 0, lines=dcell is not None)
            self.viewport.update()

    def _on_frame_slider_changed(self, idx: int) -> None:
        if not (0 <= idx < len(self._trajectory_frames)):
            return
        self._end_traj_blend(redraw=False)
        self._trajectory_index = idx
        prev_struct = self._structure_cache
        frame = dict(self._trajectory_frames[idx])
        self._structure_cache = frame
        syms = frame.get("symbols", [])
        pos = frame.get("positions", [])
        n = len(syms)
        uids_changed = isinstance(prev_struct, dict) and structure_uids(prev_struct) != structure_uids(frame)
        if uids_changed:
            self._remap_atom_state_by_uid(prev_struct, frame)
        else:
            self._selected_atoms = {i for i in self._selected_atoms if 0 <= i < n}
            self._selection_order = [i for i in self._selection_order if i in self._selected_atoms]
            self._light_atom_indices = {i for i in self._light_atom_indices if 0 <= i < n}
            self._dof_focus_atoms = {i for i in self._dof_focus_atoms if 0 <= i < n}
        self._structure_version += 1
        if not getattr(self, "_restoring_tab_session", False):
            sess_rev = self._active_session() if hasattr(self, "_active_session") else None
            if sess_rev is not None:
                sess_rev.struct_revision += 1
        self._written_struct_version = -1
        self._struct_edit_seq += 1
        self._queued_struct_token = None
        self.lbl_frame.setText(f"Frame {idx + 1}/{len(self._trajectory_frames)}")
        drawer = getattr(self, "data_drawer", None)
        if drawer is not None and hasattr(drawer, "set_current_frame"):
            drawer.set_current_frame(idx)

        vp = self._vp_scene
        if vp is not None and (n != len(vp.positions) or syms != vp.symbols or uids_changed):
            if hasattr(self, "_dismiss_atom_popover"):
                self._dismiss_atom_popover()
        can_fast_path = False
        gs_raw = frame.get("ghost_start_index")
        color_by_on = self._color_by_column() != "none"
        if not uids_changed and vp is not None and len(pos) == n and n == len(vp.positions) and syms == vp.symbols:
            raw_sl = frame.get("site_labels")
            sl_norm = [str(x) for x in raw_sl] if (isinstance(raw_sl, list) and len(raw_sl) == n) else [""] * n
            gs_norm = int(gs_raw) if gs_raw is not None else None
            raw_rs = frame.get("radius_scales")
            rs_norm = list(raw_rs) if isinstance(raw_rs, list) else None
            cb_scope_txt = self._color_by_scope()
            covers_all = color_by_on and cb_scope_txt == "all" and gs_norm is None
            has_frame_col_ov = (
                (not covers_all and isinstance(frame.get("colors"), list))
                or bool(frame.get("atom_colors"))
                or bool(frame.get("atom_materials"))
                or bool(frame.get("atom_styles"))
            )
            scope_membership_same = True
            if color_by_on and cb_scope_txt.startswith("@"):
                grp = cb_scope_txt[1:]
                prev_ns = (prev_struct.get("named_selections") or {}) if isinstance(prev_struct, dict) else {}
                cur_ns = frame.get("named_selections") or {}
                scope_membership_same = prev_ns.get(grp) == cur_ns.get(grp)
            has_planes = bool(getattr(self, "_lattice_planes", None))
            planes_box_same = True
            if has_planes:
                prev_cell = prev_struct.get("cell") if isinstance(prev_struct, dict) else None
                prev_orig = prev_struct.get("origin") if isinstance(prev_struct, dict) else None
                planes_box_same = (
                    frame.get("cell") == prev_cell
                    and frame.get("origin") == prev_orig
                    and bool(getattr(vp, "lattice_planes", None))
                )
            if (
                sl_norm == list(getattr(vp, "site_labels", [""] * n))
                and gs_norm == getattr(vp, "_ghost_start_index", None)
                and rs_norm == getattr(self, "_vp_radius_scales", None)
                and bool(frame.get("has_cell", True)) == bool(vp.has_cell)
                and not has_frame_col_ov
                and scope_membership_same
                and planes_box_same
            ):
                can_fast_path = True

        cb_res: ColorByResult | None = None
        if can_fast_path and color_by_on and n > 0:
            cb_res = self._compute_color_by(frame)
            # A frame lacking the column (e.g. no forces) must drop stale colors through a full rebuild.
            can_fast_path = cb_res is not None

        if not can_fast_path:
            self._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)
            return

        assert vp is not None
        self._bump_preview_seq()
        self._raw_preview_pil = None
        self._review_active = False
        self._last_highres_render = None
        self.viewport.clear_blender_preview()

        if self.chk_cell_vectors.isChecked():
            frame["show_cell_vectors"] = True
        if vp.light_sources:
            frame["light_sources"] = copy.deepcopy(vp.light_sources)
        if getattr(self, "_lattice_planes", None) and getattr(vp, "lattice_planes", None):
            frame["lattice_planes"] = copy.deepcopy(vp.lattice_planes)
        for cache_key, src_map in (
            ("atom_colors", self._custom_atom_colors),
            ("atom_materials", self._custom_atom_materials),
            ("atom_styles", self._custom_atom_styles),
        ):
            clean_map = {str(k): str(v) for k, v in sorted(src_map.items()) if 0 <= int(k) < n and v}
            if clean_map:
                frame[cache_key] = clean_map

        is_scrubbing = self._is_traj_scrubbing()
        mode = str(getattr(self, "_traj_bond_mode", "Auto") or "Auto")
        if mode == "Fixed":
            rebond = False
            self._traj_rebond_pending = False
        elif mode == "Dynamic":
            rebond = True
        else:
            is_scrub_or_play = bool(
                is_scrubbing
                or (hasattr(self, "_traj_play_timer") and self._traj_play_timer.isActive())
            )
            if is_scrub_or_play and n > 3000 and (self._traj_last_rebond_ms > 8.0 or self._traj_last_rebond_ms <= 0.0):
                rebond = False
                self._traj_rebond_pending = True
            else:
                rebond = True

        has_cell = bool(frame.get("has_cell", True))
        new_cell = frame.get("cell") if has_cell else None
        if has_cell and frame.get("origin") is not None:
            vp.origin = np.asarray(frame["origin"], dtype=np.float64)

        if hasattr(self, "combo_vectors"):
            self._refresh_vector_sources_combo(preserve_existing=True)
        vec_mode = str(getattr(vp, "vector_mode", "none") or "none").strip().lower()
        had_vecs = self._is_vp_vectors_active()
        new_vectors = None
        if bool(getattr(vp, "vector_enabled", False)) and (vec_mode != "none" or bool(getattr(vp, "vector_source", ""))):
            resolved_v, _ = resolve_vector_field_from_structure(frame, vp.vector_cfg(), n)
            if resolved_v is not None:
                new_vectors = resolved_v
            else:
                vp.vectors = None

        had_poly = bool(vp.polyhedra)
        new_polyhedra: list[dict[str, Any]] | None = None
        if self.chk_polyhedra.isChecked() and n >= 5:
            if is_scrubbing:
                self._traj_poly_pending = True
            else:
                style = self._resolve_style_dict()
                new_polyhedra = find_coordination_polyhedra(
                    syms,
                    pos,
                    style=style,
                    cell_vecs=new_cell,
                    pbc=frame.get("pbc"),
                    bond_rules=self._active_bond_rules(),
                )
                frame["polyhedra"] = new_polyhedra
                self._traj_poly_pending = False
        elif had_poly:
            new_polyhedra = []
            self._traj_poly_pending = False
        else:
            self._traj_poly_pending = False

        if cb_res is not None:
            self._store_color_by(frame, cb_res)
            # Explicit per-atom colors keep top priority; atoms outside the scope keep their current
            # base color (scope membership and ghost indices are unchanged on this path).
            ov_idx = {int(k) for k, v in self._custom_atom_colors.items() if v}
            vp_cols = list(vp.colors)
            for i_c, c_val in enumerate(cb_res.colors):
                if c_val is not None and i_c not in ov_idx:
                    vp_cols[i_c] = c_val
            vp.set_colors(vp_cols)
            vp.colormap_info = self._color_by_colormap_info(cb_res)

        had_bonds = len(vp.bond_i) > 0
        if rebond:
            t_rb0 = time.perf_counter()
            vp.update_frame_positions(
                pos,
                new_cell=new_cell,
                rebond=True,
                bond_cfg=vp._bond_cfg,
                new_vectors=new_vectors,
                new_polyhedra=new_polyhedra,
            )
            self._traj_last_rebond_ms = (time.perf_counter() - t_rb0) * 1000.0
            self._traj_rebond_pending = False
            self._traj_bonds_stale = False
        else:
            vp.update_frame_positions(
                pos,
                new_cell=new_cell,
                rebond=False,
                new_vectors=new_vectors,
                new_polyhedra=new_polyhedra,
            )
            self._traj_bonds_stale = True

        had_dashed = bool(vp.dashed_pairs)
        if self.chk_hbonds.isChecked() and n > 1:
            if is_scrubbing:
                self._traj_hbonds_pending = True
            else:
                dashed_list = [
                    [ia, ib]
                    for ia, ib in find_dashed_contacts(
                        syms,
                        vp.positions,
                        bond_i=vp.bond_i,
                        bond_j=vp.bond_j,
                        mode="hbond",
                        d_min=1.55,
                        d_max=2.55,
                        ghost_start_index=vp._ghost_start_index,
                        cell=vp.cell_vecs if vp.has_cell else None,
                        pbc=vp.pbc if vp.has_cell else None,
                    )
                ]
                frame["dashed_bonds"] = dashed_list
                vp.dashed_pairs = [(p[0], p[1]) for p in dashed_list]
                self._traj_hbonds_pending = False
        elif had_dashed:
            vp.dashed_pairs = []
            self._traj_hbonds_pending = False
        else:
            self._traj_hbonds_pending = False

        if (self._traj_poly_pending or self._traj_hbonds_pending) and getattr(self, "_scrubbing", False) and not self.slider_frame.isSliderDown():
            self._schedule_scrub_debounce_restore()

        if self._dof_focus_atoms or self.chk_dof.isChecked():
            self._sync_dof_state(trigger_blender=False, clear_preview=False, redraw=False)

        if hasattr(self, "_sync_probe_annotations") and self._sync_probe_annotations():
            # Pinned probes whose atoms moved to other indices (or vanished) in this frame
            vp.annotations = normalize_annotations_list(list(self._annotations), n)
        self._sync_selection_and_alphas(trigger_blender=False, sync_list=False)
        has_vecs = self._is_vp_vectors_active()
        self.viewport.mark_dirty(
            atoms=True,
            bonds=bool(had_bonds or len(vp.bond_i) > 0 or had_vecs or has_vecs),
            lines=bool(
                (new_cell is not None and vp.has_cell and len(vp.cell_edges) > 0)
                or had_dashed
                or bool(vp.dashed_pairs)
                or had_poly
                or bool(new_polyhedra)
            ),
            poly=bool(had_poly or bool(new_polyhedra) or had_vecs or has_vecs or (new_cell is not None and vp.show_cell_vectors)),
            glows=bool(vp.light_sources),
        )
        self.viewport.update()
        self.viewport._overlay.update()
        self._update_document_pill()

        chips_sig = tuple(Counter(str(s) for s in syms).items())
        if self._elem_chips_sig != chips_sig:
            self._refresh_element_chips()
