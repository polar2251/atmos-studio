"""Open and save ``.atmos.json`` projects in the desktop window and publish the per-document bridge.

Opening a project verifies its source file before anything in the window changes, then drives the
regular open/inspect path: the expansion, pipeline and frame are applied before the structure is
read, and the remaining state (style, view, color-by, probes, anchor-keyed atom overrides and the
GUI-only ``editor`` block) is restored once the evaluated structure is displayed.

Saving writes the effective style and view together with the canonical sections, so
``atmos render x.atmos.json`` reproduces the window headlessly.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import re
import sys
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog, QMessageBox

from atmos_studio.core import extract_input_path
from atmos_studio.core import project as project_core
from atmos_studio.core.color_by import ColorByConfig
from atmos_studio.core.document import AnchorIndex, probes_to_dicts
from atmos_studio.core.edit_journal import edit_ops_to_dicts
from atmos_studio.core.pipeline import pipeline_to_dicts
from atmos_studio.core.schema import upgrade_legacy_dict, validate_style_dict, validate_view_dict
from atmos_studio.core.topology import BondRules
from atmos_studio.finishes import DEFAULT_FINISH, FINISHES, identify_finish_from_material

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_BACKDROP_LABELS = {"dark": "Dark", "white": "White", "transparent": "Transparent", "image": "Custom Image..."}
_SAVE_BG_LABELS = {"transparent": "Transparent", "dark": "Dark", "white": "White", "image": "Custom Image..."}
_BRIDGE_DEBOUNCE_MS = 400

# Undo-snapshot keys that the manifest stores canonically (or that are transient); everything else in
# the snapshot is GUI-only widget state and goes to ``presentation.editor``.
_CANONICAL_SNAPSHOT_KEYS = frozenset(
    {
        "style",
        "camera",
        "resolution",
        "dof_enabled",
        "dof_focus_slider",
        "dof_blur_slider",
        "custom_element_colors",
        "ai_style_overrides",
        "texture",
        "atom_style",
        "palette",
        "pipeline",
        "edit_cursor",  # undo-timeline position in the L1 edit journal; never restored from an editor blob
        "edit_ops",  # the journal behind that position (undo replay only)
        "disabled_layers",  # canonical top-level disabled_layers in .atmos.json
        "probes",
        "color_by",
        "boundary_bounds",
        "wrap_pbc",
        "unwrap_pbc",
        "annotations",
        "custom_atom_colors",
        "custom_atom_materials",
        "custom_atom_styles",
        "light_atoms",
        "style_light_entries",
        "light_color",
        "dof_focus_atoms",
        "selected_atoms",
        "selection_order",
        "inline_atom_alphas",
        "inline_hidden_atoms",
        "z_depth_fade",
        "slice_mode",
        "slice_depth",
        "samples",
        "backdrop",
        "save_bg",
        "scale",
        "bonds",
        "bond_color",
        "show_cell",
        "show_cell_vectors",
        "show_hbonds",
        "show_polyhedra",
        "show_scale_bar",
        "show_axes",
        "show_legend",
        "show_labels",
        "colorbar_pos",
        "bond_rules",
        "lattice_planes",  # presentation.style.lattice_planes; the editor blob never overrides it
    }
)


def _win_attr(name: str, default: Any) -> Any:
    """Resolve *name* from ``atmos_studio.qt_gui.window`` at call time for mock.patch compatibility."""
    win_mod = sys.modules.get("atmos_studio.qt_gui.window")
    if win_mod is not None and hasattr(win_mod, name):
        return getattr(win_mod, name)
    return default


@dataclass
class ProjectRestore:
    """A verified project waiting for its source structure to finish loading."""

    path: Path
    project: dict[str, Any]
    source_path: Path
    style_ref: tuple[str, str] | None
    warnings: list[str] = field(default_factory=list)
    finish: str = DEFAULT_FINISH


@dataclass(frozen=True)
class SourceIdentity:
    """SHA-256 and per-frame fingerprints of a source file as read for projects."""

    sha256: str
    fingerprints: tuple[dict[str, Any], ...]

    def fingerprint(self, frame_index: int) -> dict[str, Any] | None:
        if not self.fingerprints:
            return None
        idx = max(0, min(int(frame_index), len(self.fingerprints) - 1))
        return dict(self.fingerprints[idx])


def _source_key(path: Path, type_map: str | None) -> tuple[str, int, int, str]:
    st = path.stat()
    return (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size), type_map or "")


def _style_ref_origin(project: dict[str, Any], project_path: Path) -> tuple[str, str] | None:
    """``("file", abs_path)`` or ``("name", builtin)`` for a project that references its style."""
    pres = project["presentation"]
    ref = pres.get("style_ref")
    if not ref or isinstance(pres.get("style"), dict):
        return None
    cand = project_core.resolve_relative(str(ref), project_core.project_dir(project_path))
    return ("file", str(cand)) if cand.is_file() else ("name", str(ref))


class ProjectControllerMixin:
    """``.atmos.json`` open / save and per-document bridge publishing."""

    _project_path: Path | None = None
    _project_style_ref: tuple[str, str] | None = None
    _pending_project_restore: ProjectRestore | None = None

    # -- source identity (SHA-256 + fingerprints), cached per file version --

    def _source_identity_lock(self) -> threading.Lock:
        lock = self.__dict__.get("_source_identity_lock_obj")
        if lock is None:
            lock = threading.Lock()
            self.__dict__["_source_identity_lock_obj"] = lock
        return lock

    def _source_identity(self, source_path: Path, type_map: str | None) -> SourceIdentity:
        lock = self._source_identity_lock()
        key = _source_key(source_path, type_map)
        with lock:
            cache: dict[tuple[str, int, int, str], SourceIdentity] = self.__dict__.setdefault("_source_identity_cache", {})
            ident = cache.get(key)
        if ident is None:
            frames = project_core.read_unit_frames(source_path, type_map)
            ident = SourceIdentity(
                sha256=project_core.file_sha256(source_path),
                fingerprints=tuple(project_core.structure_fingerprint(f) for f in frames),
            )
            with lock:
                cache = self.__dict__.setdefault("_source_identity_cache", {})
                cache[key] = ident
        return ident

    def _remember_source_identity(self, source_path: Path, type_map: str | None, unit_frames: list[dict[str, Any]]) -> None:
        ident = SourceIdentity(
            sha256=project_core.file_sha256(source_path),
            fingerprints=tuple(project_core.structure_fingerprint(f) for f in unit_frames),
        )
        key = _source_key(source_path, type_map)
        with self._source_identity_lock():
            cache: dict[tuple[str, int, int, str], SourceIdentity] = self.__dict__.setdefault("_source_identity_cache", {})
            cache[key] = ident

    def _current_source_path(self) -> Path | None:
        raw = extract_input_path(self.entry_input.text()) if hasattr(self, "entry_input") else ""
        return Path(raw).expanduser().resolve() if raw else None

    def _current_type_map(self) -> str | None:
        return (self.entry_type_map.text().strip() or None) if hasattr(self, "entry_type_map") else None

    def _current_pbc_mode(self) -> str:
        if hasattr(self, "chk_unwrap") and self.chk_unwrap.isChecked():
            return "unwrap"
        if hasattr(self, "chk_wrap") and self.chk_wrap.isChecked():
            return "wrap"
        return "raw"

    # -- open --

    def open_project_path(self, path: str | Path) -> bool:
        """Open a ``.atmos.json`` project; on a source/fingerprint problem show why and change nothing."""
        if getattr(self, "_exporting_animation", False):
            self._flash_status("Finish or cancel the active animation export first", 2600)
            return False
        ppath = Path(path).expanduser().resolve()
        try:
            project, source_path, unit_frames, warnings = project_core.check_project(ppath)
            style = project_core.project_style(project, ppath)
        except (ValueError, OSError) as exc:  # ProjectError is a ValueError; unreadable sources raise either
            self._flash_status(f"Could not open project {ppath.name}", 4200)
            _win_attr("QMessageBox", QMessageBox).critical(self, "Open Project", f"Could not open {ppath.name}:\n\n{exc}")
            if hasattr(self, "_on_document_load_failed"):
                self._on_document_load_failed()
            return False

        session = self._active_session() if hasattr(self, "_active_session") else None
        if session is not None:
            session.title = ""

        type_map = project["source"].get("type_map")
        self._remember_source_identity(source_path, type_map, unit_frames)
        style_file, view_file = self._write_project_presentation_files(ppath, style, project["presentation"].get("view"))
        restore = ProjectRestore(
            path=ppath,
            project=project,
            source_path=source_path,
            style_ref=_style_ref_origin(project, ppath),
            warnings=list(warnings),
            # The saved style already carries the baked finish; "studio" renders it unchanged.
            finish=identify_finish_from_material(style.get("material")) or DEFAULT_FINISH,
        )
        if hasattr(self, "entry_type_map"):
            self.entry_type_map.setText(type_map or "")
        self.entry_output.setText(str(ppath.with_name(f"{project_core.project_stem(ppath)}.png")))
        self._pending_project_restore = restore
        self.open_path(str(source_path), style_override=str(style_file), view_override=str(view_file) if view_file else None)
        return True

    def _write_project_presentation_files(
        self, project_path: Path, style: dict[str, Any], view: dict[str, Any] | None
    ) -> tuple[Path, Path | None]:
        """Effective style/view of an opened project as session files the style and view pickers can load."""
        seq = int(self.__dict__.get("_project_open_seq", 0)) + 1
        self._project_open_seq = seq
        out_dir = Path(self._preview_tmp_dir.name) / "projects" / str(seq)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = project_core.project_stem(project_path)
        style_file = out_dir / f"{stem}.style.json"
        style_file.write_text(json.dumps(style, indent=2, ensure_ascii=False), encoding="utf-8")
        view_file: Path | None = None
        if view is not None:
            view_file = out_dir / f"{stem}.view.json"
            view_file.write_text(json.dumps(view, indent=2, ensure_ascii=False), encoding="utf-8")
        return style_file, view_file

    def _project_restore_for(self, source_path: Path) -> ProjectRestore | None:
        """The pending restore when ``source_path`` is its source; any other open drops it and the project."""
        restore = self._pending_project_restore
        if restore is not None and restore.source_path == source_path.expanduser().resolve():
            return restore
        self._pending_project_restore = None
        self._project_path = None
        self._project_style_ref = None
        return None

    def _apply_project_expansion(self, restore: ProjectRestore) -> None:
        """Boundary/replicate, PBC mode, bond rules and pipeline, set before the source is read."""
        exp = restore.project["expansion"]
        rep = [float(v) for v in exp["replicate"]]
        bnd = exp["boundary"]
        bounds = [float(v) for v in bnd] if bnd is not None else [0.0, rep[0], 0.0, rep[1], 0.0, rep[2]]
        for name, value in zip(
            ("spin_rep_min_x", "spin_rep_x", "spin_rep_min_y", "spin_rep_y", "spin_rep_min_z", "spin_rep_z"), bounds
        ):
            spin = getattr(self, name, None)
            if spin is not None:
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)
        self._set_pbc_mode_ui(exp["pbc_mode"], trigger_inspect=False)
        if hasattr(self, "doc"):
            self.doc.disabled_layers = set(restore.project.get("disabled_layers") or ())
            self.doc.set_bond_rules(BondRules.from_dict(exp["bond_rules"]))
            self.doc.set_pipeline(restore.project["pipeline"], strict=True)
            if hasattr(self, "_sync_layer_enabled_from_doc"):
                self._sync_layer_enabled_from_doc()
            self._sync_bond_rules_ui()
            self._refresh_pipeline_panel()
        self._reset_display_on_next_inspect = True

    def _project_frame_index(self, n_frames: int) -> int | None:
        restore = self._pending_project_restore
        if restore is None or n_frames <= 0:
            return None
        try:
            return project_core.resolve_frame_index(int(restore.project["source"]["frame_index"]), n_frames)
        except ValueError:
            return max(0, min(n_frames - 1, int(restore.project["source"]["frame_index"])))

    def _abort_project_restore(self, reason: str) -> None:
        restore = self._pending_project_restore
        self._pending_project_restore = None
        if restore is None:
            return
        self._project_path = None
        self._project_style_ref = None
        _win_attr("QMessageBox", QMessageBox).critical(self, "Open Project", f"Could not open {restore.path.name}:\n\n{reason}")

    def _finish_project_restore(self) -> None:
        """Restore everything the expansion did not cover once the project's structure is displayed."""
        restore = self._pending_project_restore
        self._pending_project_restore = None
        if restore is None or self._structure_cache is None:
            return
        warnings = list(restore.warnings)
        if not self._restore_project_edit_journal(restore, warnings):
            return
        snap = self._project_restore_snapshot(restore, warnings)
        self._apply_undo_state(snap)
        lw_data = (restore.project.get("presentation") or {}).get("editor", {}).get("layer_workspace")
        if isinstance(lw_data, dict) and hasattr(self, "_layer_workspace"):
            from atmos_studio.qt_gui.layer_workspace import LayerWorkspaceState

            ws = LayerWorkspaceState.from_dict(lw_data)
            off = set(self.doc.disabled_layers) if hasattr(self, "doc") else set()
            for i in range(len(ws.layers)):
                ws.set_layer_enabled(i, ws.layers[i].id not in off)
            self._layer_workspace = ws
            if hasattr(self, "_sync_layer_enabled_from_doc"):
                self._sync_layer_enabled_from_doc()
            if hasattr(self, "_apply_inspector_layout"):
                self._apply_inspector_layout(persist=False)
            tab_idx = lw_data.get("active_tab")
            if isinstance(tab_idx, int) and not isinstance(tab_idx, bool) and hasattr(self, "tabs"):
                if 0 <= tab_idx < self.tabs.count() and self.tabs.isTabVisible(tab_idx):
                    self.tabs.setCurrentIndex(tab_idx)
        self._history.clear()
        self._record_history_snapshot()
        self._project_path = restore.path
        self._project_style_ref = restore.style_ref
        for msg in warnings:
            self._append_log(f"Project warning: {msg}")
        if hasattr(self, "_sync_document"):
            self._sync_document()
        note = f" ({len(warnings)} warning(s), see log)" if warnings else ""
        self._flash_status(f"Opened project {restore.path.name}{note}", 3600 if warnings else 2200)

    def _restore_project_edit_journal(self, restore: ProjectRestore, warnings: list[str]) -> bool:
        """Replay the project's L1 edits on the freshly read L0 frame and display the edited structure.

        Runs before the snapshot so anchor-keyed atom overrides resolve against the edited atoms.
        Returns False (project dropped, error shown) when the journal no longer replays.
        """
        journal = restore.project.get("edit_journal") or []
        if not journal:
            return True
        doc = self.doc
        if doc.n_frames > 1 or doc.base_unit_structure is None:
            # A trajectory source: edits target one frame, which the window cannot isolate yet
            warnings.append(
                f"edit_journal ({len(journal)} edit(s)) was not applied: the source holds {doc.n_frames} frames"
            )
            return True
        try:
            doc.set_base_unit_structure(doc.base_unit_structure, edit_journal=journal, strict=False)
        except ValueError as exc:
            self._project_path = None
            self._project_style_ref = None
            _win_attr("QMessageBox", QMessageBox).critical(
                self, "Open Project", f"Could not open {restore.path.name}:\n\nedit_journal: {exc}"
            )
            return False
        for oid, msg in doc.edit_diagnostics.items():
            if str(msg).startswith("error:"):
                warnings.append(f"edit layer {oid}: {msg}")
        self._last_edit_summary = f"Restored {len(doc.edit_journal)} edit(s) from {restore.path.name}"
        self._last_edit_clash = 0
        self._refresh_after_edit(from_history=True)
        return True

    def _project_restore_snapshot(self, restore: ProjectRestore, warnings: list[str]) -> dict[str, Any]:
        """Undo snapshot of the restored project: current state, then ``editor``, then canonical sections."""
        snap = self._capture_undo_state()
        project = restore.project
        pres = project["presentation"]
        for key, value in (pres.get("editor") or {}).items():
            if key == "camera" and pres.get("view") is None:
                snap["camera"] = copy.deepcopy(value)
                continue
            if key in _CANONICAL_SNAPSHOT_KEYS:
                continue
            if key in snap:
                snap[key] = copy.deepcopy(value)

        display = pres["display"]
        snap["scale"] = int(round(float(display["radius_scale"]) * 100.0))
        snap["bonds"] = display["bonds"]
        snap["bond_color"] = display["bond_color"]
        snap["show_cell"] = bool(display["show_cell"])
        snap["show_cell_vectors"] = bool(display["cell_vectors"])
        snap["show_hbonds"] = bool(display["hbonds"])
        snap["show_polyhedra"] = bool(display["polyhedra"])
        cut = display.get("cutaway") or {}
        if isinstance(cut, dict) and bool(cut.get("enabled", False)):
            snap["slice_mode"] = str(cut.get("axis", "z")).strip().lower()
            raw_d = float(cut.get("depth", 1.0))
            pct = int(round(raw_d if raw_d > 1.0 else raw_d * 100.0))
            snap["slice_depth"] = max(5, min(100, pct))
        else:
            snap["slice_mode"] = "none"
            snap["slice_depth"] = 100
        zf = display.get("z_depth_fade") or {}
        snap["z_depth_fade"] = bool(zf.get("enabled", False)) if isinstance(zf, dict) else bool(zf)
        overlays = pres["overlays"]
        snap["show_scale_bar"] = bool(overlays["scale_bar"])
        snap["show_axes"] = bool(overlays["axes"])
        snap["show_legend"] = bool(overlays["legend"])
        snap["show_labels"] = bool(overlays["labels"])
        cb_pos = overlays.get("colorbar_pos")
        snap["colorbar_pos"] = [float(cb_pos[0]), float(cb_pos[1])] if cb_pos is not None else None
        render = pres["render"]
        if "samples" in render:
            snap["samples"] = int(render["samples"])
        if "dpi" in render and isinstance(snap.get("resolution"), list) and len(snap["resolution"]) == 3:
            snap["resolution"] = [snap["resolution"][0], snap["resolution"][1], int(render["dpi"])]
        snap["backdrop"] = _BACKDROP_LABELS.get(pres["backdrop"], "Dark")
        save_bg = str(pres["save_bg"])
        snap["save_bg"] = _SAVE_BG_LABELS.get(save_bg, save_bg)

        cfg = ColorByConfig.from_dict(project["color_by"])
        snap["color_by"] = {
            **cfg.to_dict(),
            "vmin": "" if cfg.vmin is None else repr(float(cfg.vmin)),
            "vmax": "" if cfg.vmax is None else repr(float(cfg.vmax)),
        }
        snap["texture"] = FINISHES[restore.finish].title
        snap["probes"] = copy.deepcopy(project["probes"])
        snap["pipeline"] = pipeline_to_dicts(self.doc.pipeline) if hasattr(self, "doc") else []
        snap["selected_atoms"] = []
        snap["selection_order"] = []

        keymap = project_core.AtomKeyMap(self._structure_cache)
        overrides = pres["atom_overrides"]
        for name, snap_key in (("colors", "custom_atom_colors"), ("materials", "custom_atom_materials"), ("styles", "custom_atom_styles")):
            mapped, missing = keymap.indexed(overrides.get(name) or {})
            snap[snap_key] = {int(i): str(v) for i, v in mapped.items()}
            if missing:
                warnings.append(f"{len(missing)} per-atom {name[:-1]} override(s) refer to atoms not displayed ({', '.join(missing[:5])})")
        mapped_alphas, missing_alphas = keymap.indexed(overrides.get("alphas") or {})
        snap["inline_atom_alphas"] = {int(i): float(v) for i, v in mapped_alphas.items()}
        if missing_alphas:
            warnings.append(f"{len(missing_alphas)} per-atom alpha override(s) refer to atoms not displayed ({', '.join(missing_alphas[:5])})")
        light_entries: list[dict[str, Any]] = []
        for entry in overrides.get("lights") or []:
            j = keymap.index(entry["atom"])
            if j is None:
                warnings.append(f"Light source on atom {entry['atom']} is not displayed")
                continue
            light_entries.append({"index": int(j), "color": entry["color"], "intensity": entry["intensity"], "halo": entry["halo"]})
        snap["light_atoms"] = sorted(e["index"] for e in light_entries)
        snap["style_light_entries"] = light_entries
        snap["light_color"] = ""
        if light_entries:
            snap["light_power"] = max(20, min(300, int(round(float(light_entries[0]["intensity"]) * 100.0))))
            snap["light_halo"] = max(0, min(250, int(round(float(light_entries[0]["halo"]) * 100.0))))
        focus, missing_focus = keymap.indices_for(overrides.get("dof_focus") or [])
        snap["dof_focus_atoms"] = sorted(set(focus))
        if missing_focus:
            warnings.append(f"{len(missing_focus)} depth-of-field focus atom(s) are not displayed")
        return snap

    # -- save --

    def build_project_dict(self, project_path: str | Path | None = None) -> dict[str, Any]:
        """Validated ``atmos.project.v1`` manifest of the window's current state (no dialogs, no I/O but reads).

        ``project_path`` decides relative paths; it defaults to the open project or
        ``<source stem>.atmos.json`` next to the source.
        """
        if self._structure_cache is None:
            raise RuntimeError("Load a structure before saving a project.")
        source = self._current_source_path()
        if source is None or not source.is_file():
            raise FileNotFoundError(f"The loaded structure's source file is missing: {source}")
        target = Path(project_path).expanduser().resolve() if project_path is not None else (
            self._project_path or project_core.default_project_path(source).resolve()
        )
        type_map = self._current_type_map()
        ident = self._source_identity(source, type_map)
        frame_index = int(getattr(self, "_trajectory_index", 0))
        unit_fp = ident.fingerprint(frame_index)
        rep, bnd = self._current_boundary_and_replicate()
        doc = self.doc
        project = project_core.build_project_dict(
            project_path=target,
            source_path=source,
            unit_structure={"symbols": []},
            frame_index=frame_index,
            type_map=type_map,
            replicate=rep,
            boundary=bnd,
            pbc_mode=self._current_pbc_mode(),
            bond_rules=doc.bond_rules,
            pipeline=pipeline_to_dicts(doc.pipeline),
            color_by=ColorByConfig.from_dict(self._color_by_state()),
            probes=list(doc.probes),
            presentation=self._project_presentation(target),
            source_sha256=ident.sha256,
            edit_journal=edit_ops_to_dicts(doc.edit_journal),
            disabled_layers=sorted(doc.disabled_layers),
        )
        # The fingerprint pins the unedited L0 frame read from the source; edits live in edit_journal
        if unit_fp is not None:
            project["source"]["fingerprint"] = unit_fp
        return project_core.validate_project_dict(project)

    def _project_presentation(self, project_path: Path) -> dict[str, Any]:
        style = validate_style_dict(
            upgrade_legacy_dict(self._resolve_style_dict(for_dark_bg=(self.save_bg_mode == "dark")), kind="style")
        )
        pres: dict[str, Any] = {}
        self._store_project_style(pres, style, project_path)
        if self._vp_scene is not None:
            pres["view"] = validate_view_dict(self._vp_scene.to_view_dict(self._res_w, self._res_h))
        radius_scale, bonds, bond_color = self._effective_bonds_and_scale()
        s_mode = self.combo_slice_mode.currentText().strip().lower() if hasattr(self, "combo_slice_mode") else "none"
        s_depth = float(self.slider_slice_depth.value()) / 100.0 if hasattr(self, "slider_slice_depth") else 1.0
        cut_enabled = s_mode in ("x", "y", "z", "camera")
        zf_enabled = bool(self.chk_z_depth_fade.isChecked()) if hasattr(self, "chk_z_depth_fade") else False
        pres["display"] = {
            "radius_scale": float(radius_scale),
            "bonds": bonds if bonds in project_core.BOND_MODES else "style",
            "bond_color": bond_color if bond_color in project_core.BOND_COLOR_MODES else "style",
            "show_cell": bool(self.chk_show_cell.isChecked()),
            "cell_vectors": bool(self.chk_cell_vectors.isChecked()),
            "hbonds": bool(self.chk_hbonds.isChecked()),
            "polyhedra": bool(self.chk_polyhedra.isChecked()),
            "cutaway": {
                "enabled": cut_enabled,
                "axis": s_mode if cut_enabled else "z",
                "depth": max(0.05, min(1.0, s_depth)),
                "invert": False,
            },
            "z_depth_fade": {
                "enabled": zf_enabled,
                "min_alpha": 0.25,
                "max_alpha": 1.0,
            },
        }
        pres["render"] = {"samples": max(1, int(self.spin_samples.value())), "dpi": max(72, int(self._target_dpi))}
        pres["atom_overrides"] = self._project_atom_overrides()
        pres["backdrop"] = self.backdrop_mode
        pres["save_bg"] = self.save_bg_mode
        pres["overlays"] = {
            "scale_bar": bool(self.chk_scale_bar.isChecked()),
            "axes": bool(self.chk_show_axes.isChecked()),
            "legend": bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
            "labels": bool(self.chk_labels.isChecked()),
            "colorbar_pos": self._colorbar_pos_list(),
        }
        snap = self._capture_undo_state()
        editor_blob = json.loads(json.dumps({k: v for k, v in snap.items() if k not in _CANONICAL_SNAPSHOT_KEYS}))
        ws = getattr(self, "_layer_workspace", None)
        if ws is not None and hasattr(ws, "to_dict"):
            lw_dict = ws.to_dict()
            if hasattr(self, "tabs"):
                lw_dict["active_tab"] = int(self.tabs.currentIndex())
            editor_blob["layer_workspace"] = lw_dict
        pres["editor"] = editor_blob
        return pres

    def _store_project_style(self, pres: dict[str, Any], style: dict[str, Any], project_path: Path) -> None:
        """Inline style, or the opened project's ``style_ref`` plus the RFC 7396 diff to the current look."""
        origin = self._project_style_ref
        if origin is not None:
            kind, value = origin
            ref_text = project_core.portable_path(value, project_core.project_dir(project_path)) if kind == "file" else value
            try:
                ref_path = project_core.resolve_style_ref(ref_text, project_path)
                base = project_core.referenced_base_style({"presentation": {"style_ref": ref_text}}, project_path)
            except (ValueError, OSError) as exc:
                self._append_log(f"Project style reference {value} is unavailable ({exc}); saving the style inline")
            else:
                if base is not None:
                    pres["style_ref"] = ref_text
                    pres["style_ref_sha256"] = project_core.file_sha256(ref_path)
                    pres["style_overrides"] = project_core.rfc7396_diff(base, style)
                    return
        pres["style"] = style

    def _project_atom_overrides(self) -> dict[str, Any]:
        keymap = project_core.AtomKeyMap(self._structure_cache)
        colors = {i: c.upper() for i, c in self._custom_atom_colors.items() if _HEX_COLOR_RE.match(str(c))}
        lights = [
            {"atom": keymap.key(e["index"]), "color": str(e["color"]).upper(), "intensity": float(e["intensity"]), "halo": float(e["halo"])}
            for e in self._build_light_sources_list()
            if 0 <= int(e["index"]) < len(keymap) and _HEX_COLOR_RE.match(str(e["color"]))
        ]
        raw_alphas = getattr(self, "_inline_atom_alphas", None) or {}
        alphas = {
            int(i): round(max(0.0, min(1.0, float(v))), 4)
            for i, v in raw_alphas.items()
            if 0 <= int(i) < len(keymap)
        }
        return {
            "colors": keymap.keyed(colors),
            "materials": keymap.keyed({i: str(v) for i, v in self._custom_atom_materials.items() if str(v).strip()}),
            "styles": keymap.keyed({i: str(v) for i, v in self._custom_atom_styles.items() if str(v).strip()}),
            "alphas": keymap.keyed(alphas),
            "lights": lights,
            "dof_focus": keymap.keys_for(sorted(self._dof_focus_atoms)),
        }

    def save_project_file(self, path: str | Path) -> Path:
        """Write the current state to ``path`` (``.atmos.json`` is appended when missing) and adopt it."""
        target = Path(path).expanduser()
        name = target.name
        if not name.lower().endswith(project_core.PROJECT_SUFFIX):
            base = name[: -len(".json")] if name.lower().endswith(".json") else name
            target = target.with_name(base + project_core.PROJECT_SUFFIX)
        target = target.resolve()
        project = self.build_project_dict(target)
        out = project_core.save_project(target, project)
        if self._project_style_ref is not None and "style_ref" not in project["presentation"]:
            self._project_style_ref = None
        self._project_path = out
        self.doc.mark_saved()
        self._sync_editing_state()
        self._flash_status(f"Saved project {out.name}", 2200)
        self._schedule_bridge_publish()
        return out

    def save_project(self) -> Path | None:
        """``Ctrl+S``: save to the open project, or ask for a file the first time."""
        if self._structure_cache is None or self._vp_scene is None:
            self._flash_status("Load a structure first before saving a project")
            return None
        if self._project_path is None:
            return self.save_project_as()
        return self._save_project_reporting(self._project_path)

    def save_project_as(self) -> Path | None:
        """``Ctrl+Shift+S``: save the current state as a new ``.atmos.json`` project."""
        if self._structure_cache is None or self._vp_scene is None:
            self._flash_status("Load a structure first before saving a project")
            return None
        source = self._current_source_path()
        suggested = self._project_path or (project_core.default_project_path(source) if source is not None else Path("project.atmos.json"))
        session = self._active_session() if hasattr(self, "_active_session") else None
        out_png = self.entry_output.text().strip()
        if self._project_path is None and session is not None and session.title and out_png:
            # A derived document (cleaved slab) must not default onto the source structure's project file
            suggested = Path(out_png).with_name(Path(out_png).stem + project_core.PROJECT_SUFFIX)
        path, _ = _win_attr("QFileDialog", QFileDialog).getSaveFileName(
            self, "Save Project", str(suggested), "ATMOS projects (*.atmos.json);;All files (*.*)"
        )
        if not path:
            return None
        return self._save_project_reporting(Path(path))

    def _save_project_reporting(self, path: Path) -> Path | None:
        try:
            return self.save_project_file(path)
        except (ValueError, OSError, RuntimeError) as exc:  # ProjectError is a ValueError
            self._flash_status(f"Failed to save project: {exc}", 3600)
            _win_attr("QMessageBox", QMessageBox).warning(self, "Save Project", f"Could not save the project:\n\n{exc}")
            return None

    # -- per-document bridge for agents --

    def _schedule_bridge_publish(self) -> None:
        """Debounced, best-effort publication of the selection/probes for this document."""
        if self.__dict__.get("_bridge_applying_external", False):
            return
        if not getattr(self, "_emit_spatial_feedback_to_disk", False) or self._structure_cache is None:
            return
        timer = self.__dict__.get("_bridge_timer")
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(_BRIDGE_DEBOUNCE_MS)
            timer.timeout.connect(self._publish_bridge_state)
            self._bridge_timer = timer
        timer.start()

    def _bridge_payload(self) -> dict[str, Any] | None:
        source = self._current_source_path()
        if source is None or self._structure_cache is None:
            return None
        order = [i for i in self._selection_order if i in self._selected_atoms]
        selected = order + sorted(self._selected_atoms - set(order))
        index = AnchorIndex(self._structure_cache)
        n = len(index)
        selected = [i for i in selected if 0 <= i < n]
        manifest = self._project_path
        from atmos_studio.core.spatial import build_spatial_feedback

        fb = build_spatial_feedback(self._structure_cache, selected, source_path=str(source))
        return {
            "source_path": source,
            "manifest_path": manifest,
            "type_map": self._current_type_map(),
            "frame_index": int(getattr(self, "_trajectory_index", 0)),
            "selected_indices": selected,
            "selected_uids": [index.anchor(i) for i in selected],
            "probes": probes_to_dicts(self.doc.probes) if hasattr(self, "doc") else [],
            "pipeline_len": len(self.doc.pipeline) if hasattr(self, "doc") else 0,
            "measurement": str(fb.get("measurement") or ""),
            "directive": str(fb.get("directive") or ""),
        }

    def _publish_bridge_state(self) -> None:
        if getattr(self, "_closing", False):
            return
        try:
            payload = self._bridge_payload()
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            self._append_log(f"Bridge update skipped: {exc}")
            return
        if payload is None:
            return
        source: Path = payload["source_path"]
        try:
            key = _source_key(source, payload["type_map"])
        except OSError:
            return
        with self._source_identity_lock():
            cached = self.__dict__.get("_source_identity_cache", {}).get(key)
        seq = int(self.__dict__.get("_bridge_publish_seq", 0)) + 1
        self.__dict__["_bridge_publish_seq"] = seq
        if cached is not None:
            self.__dict__["_bridge_writing"] = True
            try:
                own_sig = self._write_bridge(payload, cached)
            finally:
                self.__dict__["_bridge_writing"] = False
            if own_sig is not None:
                self.__dict__["_last_bridge_own_sig"] = own_sig
                self.__dict__["_last_bridge_applied_sig"] = own_sig
            return

        def worker() -> None:
            try:
                ident = self._source_identity(source, payload["type_map"])
                if getattr(self, "_closing", False) or int(self.__dict__.get("_bridge_publish_seq", 0)) != seq:
                    return
                self.__dict__["_bridge_writing"] = True
                try:
                    own_sig = self._write_bridge(payload, ident)
                finally:
                    self.__dict__["_bridge_writing"] = False
                if own_sig is not None and int(self.__dict__.get("_bridge_publish_seq", 0)) == seq:
                    self.__dict__["_last_bridge_own_sig"] = own_sig
                    self.__dict__["_last_bridge_applied_sig"] = own_sig
            except (OSError, ValueError):
                pass  # best effort: agents fall back to explicit selections

        threading.Thread(target=worker, daemon=True).start()

    @staticmethod
    def _write_bridge(payload: dict[str, Any], ident: SourceIdentity) -> tuple[float, tuple[int, ...], int] | None:
        from atmos_studio.core.spatial import _read_bridge_file, write_bridge_v2_state

        try:
            target = write_bridge_v2_state(
                source_path=payload["source_path"],
                manifest_path=payload["manifest_path"],
                sha256=ident.sha256,
                fingerprint=ident.fingerprint(payload["frame_index"]),
                frame_index=payload["frame_index"],
                selected_indices=payload["selected_indices"],
                selected_uids=payload["selected_uids"],
                probes=payload["probes"],
                pipeline_len=payload["pipeline_len"],
                measurement=payload.get("measurement", ""),
                directive=payload.get("directive", ""),
            )
            written = _read_bridge_file(target)
            updated_at = float(written.get("updated_at") or 0.0) if isinstance(written, dict) else 0.0
            return (
                round(updated_at, 6),
                tuple(int(i) for i in payload["selected_indices"]),
                int(payload["frame_index"]),
            )
        except (OSError, ValueError):
            return None  # best effort: never interrupt the GUI for the agent bridge
