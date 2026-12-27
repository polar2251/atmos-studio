"""Main-window glue for Deep Analysis, interactive Plot brushing, Frames & Compare."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import threading
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QFileDialog

from atmos_studio.convert import structure_uids
from atmos_studio.core.edit_tools import display_indices_for_uids
from atmos_studio.core.frame_store import FrameStore, FrameSummary, _extract_energy, summarize_frame

from .analysis_widgets import AnalysisPanel
from .data_drawer import FRAMES_TAB, PLOT_TAB
from .plot_widget import SERIES_COLORS, BarBin, PlotSeries, PlotSpec, PlotWindow, ScientificPlotWidget
from .widgets import CollapsibleSection

_LOG = logging.getLogger(__name__)

_ACNA_COLORS: dict[int, str] = {
    0: "#7A8896",  # Other (cool gray)
    1: "#5CD2C8",  # FCC (teal)
    2: "#62B8D6",  # HCP (slate blue)
    3: "#C96F7A",  # BCC (burgundy)
    4: "#B68FD4",  # ICO (lavender)
}

# Threshold above which UI-triggered analyses offload to a background worker thread
_ASYNC_ATOM_THRESHOLD = 2000
_ASYNC_FRAME_THRESHOLD = 50


class _AnalysisWorkerBridge(QObject):
    """Marshals background analysis thread completions cleanly onto the Qt GUI thread."""

    finished = Signal(int, object, str)  # (seq, result_or_None, error_msg)


class AnalysisControllerMixin:
    """Slice 3 OVITO analysis panel, Data Drawer Plot/Frames sync, brushing, and 2-doc compare."""

    analysis_panel: AnalysisPanel | None = None
    sec_analysis_plots: CollapsibleSection | None = None

    def _build_analysis_plots_section(self) -> CollapsibleSection:
        sec = CollapsibleSection("Analysis & Plots", expanded=True)
        sec.setToolTip("RDF, CN histogram, adaptive CNA, displacement vectors, MSD, NEB barrier & 2-document comparison")
        panel = AnalysisPanel()
        panel.rdf_requested.connect(lambda opts: self.run_rdf_analysis(**opts, async_run=True))
        panel.cn_requested.connect(lambda el: self.run_cn_histogram(element=el or None))
        panel.acna_requested.connect(lambda color: self.run_acna_analysis(apply_color=color, async_run=True))
        panel.displacement_requested.connect(lambda opts: self.run_displacement_analysis(**opts))
        panel.msd_requested.connect(lambda opts: self.run_msd_analysis(**opts, async_run=True))
        panel.neb_requested.connect(lambda: self.run_neb_analysis())
        panel.compare_requested.connect(lambda opts: self.run_document_compare(**opts, async_run=True))
        panel.compare_split_requested.connect(lambda tgt: self._open_compare_target_split(tgt))
        sec.body_layout.addWidget(panel)
        self.analysis_panel = panel
        self.sec_analysis_plots = sec
        return sec

    # -- background worker helper (#10) --

    def _ensure_analysis_bridge(self) -> _AnalysisWorkerBridge:
        bridge = getattr(self, "_analysis_worker_bridge", None)
        if bridge is None:
            bridge = _AnalysisWorkerBridge(self if isinstance(self, QObject) else None)
            bridge.finished.connect(self._on_analysis_worker_done)
            self._analysis_worker_bridge = bridge
            self._analysis_callbacks: dict[int, Callable[[Any], None]] = {}
            self._analysis_seq = 0
        return bridge

    def _on_analysis_worker_done(self, seq: int, result: Any, err: str) -> None:
        callbacks = getattr(self, "_analysis_callbacks", {})
        entry = callbacks.pop(seq, None)
        if seq != int(getattr(self, "_analysis_seq", 0)) or entry is None:
            return  # Stale (user switched tabs or launched a newer analysis)
        cb, start_gen = entry
        if start_gen != int(getattr(self, "_analysis_load_gen", 0)):
            return  # Document reloaded or switched while background task was running
        if err:
            self._set_analysis_status(err, warn=True)
            return
        cb(result)

    def _run_analysis_task(
        self,
        label: str,
        fn: Callable[[], Any],
        on_result: Callable[[Any], Any],
        *,
        async_run: bool = False,
        work_atoms: int = 0,
        work_frames: int = 1,
        force_async: bool = False,
    ) -> Any:
        use_bg = bool(async_run) and (
            force_async or work_atoms >= _ASYNC_ATOM_THRESHOLD or work_frames >= _ASYNC_FRAME_THRESHOLD
        )
        if not use_bg:
            try:
                res = fn()
            except (ValueError, RuntimeError, OSError) as exc:
                self._set_analysis_status(f"{label} failed: {exc}", warn=True)
                return None
            except Exception as exc:
                _LOG.exception("Unexpected error during %s", label)
                self._set_analysis_status(f"{label} failed: {exc}", warn=True)
                return None
            return on_result(res)

        bridge = self._ensure_analysis_bridge()
        self._analysis_seq = int(getattr(self, "_analysis_seq", 0)) + 1
        seq = self._analysis_seq
        start_gen = int(getattr(self, "_analysis_load_gen", 0))
        self._analysis_callbacks[seq] = (on_result, start_gen)
        self._set_analysis_status(f"Computing {label}…")

        def _worker() -> None:
            try:
                res = fn()
                bridge.finished.emit(seq, res, "")
            except (ValueError, RuntimeError, OSError) as exc:
                bridge.finished.emit(seq, None, f"{label} failed: {exc}")
            except Exception as exc:
                _LOG.exception("Unexpected error during %s", label)
                bridge.finished.emit(seq, None, f"{label} failed: {exc}")

        threading.Thread(target=_worker, daemon=True).start()
        return None

    # -- unit structure & trajectory helpers (#1) --

    def _analysis_frames(self) -> Sequence[Mapping[str, Any]] | FrameStore:
        """Return pre-expansion unit-cell frames for the active document."""
        unit_frames = getattr(self, "_unit_trajectory_frames", None)
        if isinstance(unit_frames, FrameStore) and len(unit_frames) > 0:
            return unit_frames
        unit_store = getattr(unit_frames, "store", None)
        if (
            isinstance(unit_store, FrameStore)
            and not getattr(unit_frames, "pipeline_steps", None)
            and len(unit_store) > 0
        ):
            return unit_store
        if isinstance(unit_frames, (list, tuple)) and len(unit_frames) > 0:
            return unit_frames
        if unit_frames is not None and not isinstance(unit_frames, (str, bytes)) and len(unit_frames) > 0:
            return unit_frames
        frames = getattr(self, "_trajectory_frames", None) or []
        if isinstance(frames, FrameStore) and len(frames) > 0:
            return frames
        traj_store = getattr(frames, "store", None)
        if (
            isinstance(traj_store, FrameStore)
            and not getattr(frames, "pipeline_steps", None)
            and len(traj_store) > 0
        ):
            return traj_store
        if frames:
            return frames
        unit = self._analysis_unit_structure()
        return [unit] if unit is not None else []

    def _analysis_unit_structure(self) -> dict[str, Any] | None:
        """Return the active pre-expansion unit structure (current frame for trajectories)."""
        unit_frames = getattr(self, "_unit_trajectory_frames", None)
        if unit_frames is not None and len(unit_frames) > 1:
            idx = max(0, min(int(getattr(self, "_trajectory_index", 0)), len(unit_frames) - 1))
            fr = unit_frames[idx]
            if isinstance(fr, Mapping) and fr.get("symbols"):
                return dict(fr)
        traj = getattr(self, "_trajectory_frames", None) or []
        if len(traj) > 1:
            idx = max(0, min(int(getattr(self, "_trajectory_index", 0)), len(traj) - 1))
            fr = traj[idx]
            if isinstance(fr, Mapping) and fr.get("symbols"):
                return dict(fr)

        doc = getattr(self, "doc", None)
        if doc is not None and isinstance(doc.unit_structure, dict) and doc.unit_structure.get("symbols"):
            return doc.unit_structure
        if unit_frames is not None and len(unit_frames) == 1:
            fr0 = unit_frames[0]
            if isinstance(fr0, Mapping) and fr0.get("symbols"):
                return dict(fr0)
        base = getattr(self, "_base_structure_cache", None)
        if isinstance(base, dict) and base.get("symbols"):
            return base
        cur = getattr(self, "_structure_cache", None)
        return cur if isinstance(cur, dict) and cur.get("symbols") else None

    @staticmethod
    def _frames_cache_key(frames: Sequence[Mapping[str, Any]] | FrameStore) -> tuple[Any, ...]:
        n = len(frames)
        if n == 0:
            return (0,)
        if isinstance(frames, FrameStore):
            return ("store", id(frames), n)
        lazy_store = getattr(frames, "store", None)
        if isinstance(lazy_store, FrameStore):
            steps = getattr(frames, "pipeline_steps", None) or ()
            return ("lazy_store", id(lazy_store), id(frames), n, len(steps))
        # Fast O(F) key using dict identities + energy scalar presence (no array math)
        e_sig = tuple(_extract_energy(fr) for fr in frames)
        return ("list", id(frames), n, id(frames[0]), id(frames[-1]), e_sig)

    def _sync_analysis_module_state(self, *, force_summaries: bool = False) -> None:
        panel = getattr(self, "analysis_panel", None)
        unit = self._analysis_unit_structure()
        frames = self._analysis_frames()
        n_frames = len(frames)
        cur_idx = int(getattr(self, "_trajectory_index", 0))

        # Cached lightweight FrameSummaries (#6: never recompute forces norms on every click)
        cache = getattr(self, "_analysis_summaries_cache", None)
        key = self._frames_cache_key(frames)
        summaries_changed = force_summaries or cache is None or cache[0] != key
        if summaries_changed:
            if isinstance(frames, FrameStore) or hasattr(frames, "all_frame_summaries"):
                summaries = frames.all_frame_summaries()
            elif n_frames > 0:
                summaries = [summarize_frame(fr, i) for i, fr in enumerate(frames)]
            else:
                summaries = []
            self._analysis_summaries_cache = (key, summaries)
        else:
            summaries = cache[1]

        has_neb = n_frames >= 2 and all(s.energy is not None for s in summaries)

        drawer = getattr(self, "data_drawer", None)
        if drawer is not None:
            if summaries_changed and hasattr(drawer, "set_frame_summaries"):
                drawer.set_frame_summaries(summaries, current_index=cur_idx)
            elif hasattr(drawer, "set_current_frame"):
                drawer.set_current_frame(cur_idx)

        if panel is None:
            return
        panel.set_elements(unit.get("symbols", ()) if unit is not None else ())
        frames_for_mol = self._analysis_frames()
        doc_obj = getattr(self, "doc", None)
        bond_rules_sig = (
            json.dumps(doc_obj.bond_rules.to_dict(), sort_keys=True)
            if (doc_obj is not None and hasattr(doc_obj, "bond_rules") and doc_obj.bond_rules is not None)
            else ""
        )
        mol_cache_key = (int(getattr(self, "_analysis_load_gen", 0)), len(frames_for_mol), bond_rules_sig)
        if getattr(self, "_analysis_mol_species_key", None) != mol_cache_key:
            mol_species: list[tuple[str, int]] = []
            f0 = frames_for_mol[0] if len(frames_for_mol) > 0 else unit
            if f0 is not None:
                syms = f0.get("symbols") or ()
                scalars = f0.get("scalars") if isinstance(f0.get("scalars"), dict) else {}
                has_mol_col = any(k in scalars for k in ("mol_id", "mol", "mol-id"))
                if len(syms) > 0 and ((has_mol_col and len(syms) <= 50000) or len(syms) <= 2000):
                    try:
                        from atmos_studio.core.analysis import summarize_molecule_species

                        mol_species, _ = summarize_molecule_species(f0, bond_rules=self.doc.bond_rules)
                    except ValueError:
                        mol_species = []
            self._analysis_mol_species_key = mol_cache_key
            self._analysis_mol_species_cache = mol_species
        panel.set_molecule_species(getattr(self, "_analysis_mol_species_cache", ()))
        # Open sibling document tabs (#2: real _doc_sessions / _active_doc attributes)
        other_tabs: list[tuple[int, str]] = []
        sessions = getattr(self, "_doc_sessions", None) or []
        cur_tab = int(getattr(self, "_active_doc", 0))
        for idx, session in enumerate(sessions):
            if idx != cur_tab:
                other_tabs.append((idx, session.display_name()))
        panel.set_compare_targets(other_tabs)
        panel.set_context_state(has_structure=unit is not None, n_frames=n_frames, has_neb_energies=has_neb)
        self._sync_analysis_playhead(cur_idx)

    def _sync_analysis_playhead(self, frame_idx: int | None = None) -> None:
        """Keep the 2D plot playhead cursor synced with the active 3D trajectory frame."""
        idx = int(getattr(self, "_trajectory_index", 0)) if frame_idx is None else int(frame_idx)
        drawer = getattr(self, "data_drawer", None)
        if drawer is not None:
            pw = getattr(drawer, "plot_widget", None)
            if pw is not None and hasattr(pw, "set_playhead_frame"):
                pw.set_playhead_frame(idx)
        for pwin in getattr(self, "_plot_windows", ()) or ():
            if hasattr(pwin, "set_playhead_frame"):
                pwin.set_playhead_frame(idx)

    def _set_analysis_status(self, text: str, *, warn: bool = False) -> None:
        if self.analysis_panel is not None:
            self.analysis_panel.set_status(text, warn=warn)
        if hasattr(self, "_flash_status"):
            self._flash_status(text, 3200 if warn else 2400)

    def _capture_analysis_context(self) -> dict[str, Any]:
        """Snapshot monotonic load generation, frame index, and source path at analysis launch time."""
        return {
            "load_gen": int(getattr(self, "_analysis_load_gen", 0)),
            "frame_index": int(getattr(self, "_trajectory_index", 0)),
            "source_path": str(getattr(self, "_last_loaded_structure_path", "") or ""),
        }

    def _publish_plot(
        self,
        spec: PlotSpec,
        *,
        open_drawer: bool = True,
        track_revision: bool = True,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        ctx = dict(context) if context is not None else self._capture_analysis_context()
        spec.meta["load_gen"] = int(ctx["load_gen"])
        if ctx.get("source_path"):
            spec.meta["source_path"] = str(ctx["source_path"])
        if track_revision:
            spec.meta["frame_index"] = int(ctx["frame_index"])
        panel = getattr(self, "analysis_panel", None)
        pop_out = bool(panel is not None and panel.chk_open_in_window.isChecked())
        drawer = getattr(self, "data_drawer", None)
        if drawer is not None and hasattr(drawer, "set_plot"):
            drawer.set_plot(spec, open_drawer=(open_drawer and not pop_out))
        self._sync_analysis_playhead(int(ctx["frame_index"]))
        if pop_out:
            self.open_plot_in_window(spec, reuse_live=True)

    def open_plot_in_window(
        self,
        spec: PlotSpec | None = None,
        *,
        reuse_live: bool = False,
    ) -> PlotWindow | None:
        """Open *spec* (or the active drawer plot) in a separate resizable :class:`PlotWindow`."""
        target_spec = spec
        if target_spec is None:
            drawer = getattr(self, "data_drawer", None)
            if drawer is not None and hasattr(drawer, "plot_widget"):
                target_spec = drawer.plot_widget.spec
        if target_spec is None:
            self._set_analysis_status("No active plot to open in a window.", warn=True)
            return None

        windows: list[PlotWindow] = getattr(self, "_plot_windows", None)
        if windows is None:
            windows = []
            self._plot_windows = windows

        if reuse_live:
            live: PlotWindow | None = getattr(self, "_live_plot_window", None)
            if live is not None and live in windows:
                live.set_plot(target_spec)
                live.set_playhead_frame(int(getattr(self, "_trajectory_index", 0)))
                live.setWindowState(
                    (live.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive
                )
                live.show()
                live.raise_()
                live.activateWindow()
                return live

        win = PlotWindow(target_spec, parent=None)
        win.set_playhead_frame(int(getattr(self, "_trajectory_index", 0)))
        win.atoms_brushed.connect(lambda atoms, w=win: self._on_plot_atoms_brushed(atoms, spec=w.plot_widget.spec))
        win.frame_clicked.connect(lambda idx, w=win: self._on_detached_frame_activated(idx, spec=w.plot_widget.spec))
        win.export_requested.connect(lambda fmt, w=win: self._export_plot_widget(w.plot_widget, fmt))

        def _cleanup(_obj: Any = None, w: PlotWindow = win) -> None:
            if w in windows:
                windows.remove(w)
            if getattr(self, "_live_plot_window", None) is w:
                self._live_plot_window = None

        win.closed.connect(_cleanup)
        win.destroyed.connect(_cleanup)
        windows.append(win)
        if reuse_live:
            self._live_plot_window = win
        win.show()
        win.raise_()
        win.activateWindow()
        return win

    def _close_all_plot_windows(self) -> None:
        windows = list(getattr(self, "_plot_windows", None) or ())
        for w in windows:
            try:
                w.close()
            except RuntimeError:
                pass
        if hasattr(self, "_plot_windows"):
            self._plot_windows.clear()
        self._live_plot_window = None

    def _unit_to_display_indices(self, unit_indices: Sequence[int]) -> list[int]:
        """Map pre-expansion unit atom indices to matching displayed atom indices via ``uids``."""
        unit = self._analysis_unit_structure()
        disp = getattr(self, "_structure_cache", None)
        if not isinstance(disp, dict) or not disp.get("symbols"):
            return []
        n_disp = len(disp["symbols"])
        if unit is None or unit is disp or len(unit.get("symbols", [])) == n_disp:
            return [int(i) for i in unit_indices if 0 <= int(i) < n_disp]
        u_uids = structure_uids(unit)
        wanted = [u_uids[int(i)] for i in unit_indices if 0 <= int(i) < len(u_uids)]
        return display_indices_for_uids(disp, wanted, home_only=False)

    def _on_plot_atoms_brushed(self, unit_indices: list[int], *, spec: PlotSpec | None = None) -> None:
        """Interactive histogram brushing -> select matching atoms in the 3D viewport."""
        if spec is None:
            drawer = getattr(self, "data_drawer", None)
            spec = drawer.plot_widget.spec if (drawer is not None and hasattr(drawer, "plot_widget")) else None
        if spec is not None and "load_gen" in spec.meta:
            cur_gen = int(getattr(self, "_analysis_load_gen", 0))
            cur_frame = int(getattr(self, "_trajectory_index", 0))
            if (
                spec.meta.get("load_gen") != cur_gen
                or ("frame_index" in spec.meta and spec.meta.get("frame_index") != cur_frame)
            ):
                self._set_analysis_status("Plot is from an earlier structure/frame; recompute to brush.", warn=True)
                return
        disp_indices = self._unit_to_display_indices(unit_indices)
        if hasattr(self, "_apply_drawer_selection"):
            self._apply_drawer_selection(disp_indices)

    def _on_detached_frame_activated(self, frame_idx: int, *, spec: PlotSpec | None = None) -> None:
        if spec is not None and "load_gen" in spec.meta:
            if spec.meta.get("load_gen") != int(getattr(self, "_analysis_load_gen", 0)):
                self._set_analysis_status("Plot belongs to an earlier file or tab; switch back to jump frames.", warn=True)
                return
        self._on_drawer_frame_activated(frame_idx)

    def _on_drawer_frame_activated(self, frame_idx: int) -> None:
        frames = getattr(self, "_trajectory_frames", None) or []
        idx = int(frame_idx)
        if 0 <= idx < len(frames):
            if hasattr(self, "slider_frame"):
                self.slider_frame.setValue(idx)
            elif hasattr(self, "_set_trajectory_frame"):
                self._set_trajectory_frame(idx)

    def _default_plot_export_dir(self, source_path: str | None = None) -> Path:
        raw = str(source_path or getattr(self, "_last_loaded_structure_path", "") or "").strip()
        if raw:
            p = Path(raw)
            if p.parent.is_dir():
                return p.parent
        return Path.home()

    def _export_plot_widget(self, plot_widget: ScientificPlotWidget, fmt: str) -> None:
        if plot_widget.spec is None:
            return
        ext = fmt.lower()
        filters = {"csv": "CSV (*.csv)", "png": "PNG Image (*.png)", "svg": "SVG Vector (*.svg)"}
        src_hint = str(plot_widget.spec.meta.get("source_path") or "")
        default_path = str(self._default_plot_export_dir(src_hint) / f"atmos_plot.{ext}")
        dlg_parent = plot_widget.window() if plot_widget.window() is not None else self
        path, _ = QFileDialog.getSaveFileName(dlg_parent, f"Export Plot ({ext.upper()})", default_path, filters.get(ext, "All Files (*)"))
        if not path:
            return
        try:
            if ext == "csv":
                plot_widget.export_csv(path)
            elif ext == "png":
                plot_widget.export_png(path)
            elif ext == "svg":
                plot_widget.export_svg(path)
        except (ValueError, OSError) as exc:
            msg = f"Export failed: {exc}"
            self._set_analysis_status(msg, warn=True)
            if isinstance(dlg_parent, PlotWindow):
                dlg_parent.set_status_message(msg)
            return
        ok_msg = f"Saved plot → {Path(path).name}"
        self._set_analysis_status(ok_msg)
        if isinstance(dlg_parent, PlotWindow):
            dlg_parent.set_status_message(ok_msg)

    def _export_drawer_plot(self, fmt: str) -> None:
        drawer = getattr(self, "data_drawer", None)
        if drawer is None:
            return
        self._export_plot_widget(drawer.plot_widget, fmt)

    def _map_unit_array_to_display(
        self,
        unit: Mapping[str, Any],
        disp: Mapping[str, Any],
        values: Sequence[Any] | np.ndarray,
        *,
        is_vector: bool = False,
    ) -> list[Any] | None:
        """Map a per-unit-atom scalar or 3-vector array onto every displayed atom (including supercells/boundary)."""
        n_unit = len(unit.get("symbols") or ())
        n_disp = len(disp.get("symbols") or ())
        if n_disp == 0 or len(values) != n_unit:
            return None
        if n_disp == n_unit:
            u_uids = structure_uids(dict(unit))
            d_uids = structure_uids(dict(disp))
            if u_uids == d_uids:
                if is_vector:
                    return np.asarray(values, dtype=np.float64).tolist()
                return [float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v for v in values]

        u_uids = structure_uids(dict(unit))
        d_uids = structure_uids(dict(disp))
        uid_to_row = {u: idx for idx, u in enumerate(u_uids)}
        if is_vector:
            arr = np.asarray(values, dtype=np.float64).reshape(n_unit, 3)
            out_v: list[list[float]] = []
            for j, uid in enumerate(d_uids):
                r = uid_to_row.get(uid)
                if r is not None:
                    out_v.append([float(arr[r, 0]), float(arr[r, 1]), float(arr[r, 2])])
                else:
                    out_v.append([0.0, 0.0, 0.0])
            return out_v

        norm_s = [float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v for v in values]
        out_s: list[Any] = []
        for uid in d_uids:
            r = uid_to_row.get(uid)
            out_s.append(norm_s[r] if r is not None else float("nan"))
        return out_s

    def _inject_unit_scalar_and_vector(
        self,
        *,
        unit: Mapping[str, Any] | None = None,
        scalar_name: str | None = None,
        scalar_values: np.ndarray | Sequence[Any] | None = None,
        vector_name: str | None = None,
        vector_values: np.ndarray | None = None,
        force_rebuild: bool = False,
    ) -> None:
        """Copy-on-write attach computed arrays to displayed ``_structure_cache`` (never mutating unit/trajectory frames)."""
        unit_ref = unit if unit is not None else self._analysis_unit_structure()
        disp = getattr(self, "_structure_cache", None)
        if unit_ref is None or not isinstance(disp, dict) or not disp.get("symbols"):
            return

        new_disp = dict(disp)
        if scalar_name and scalar_values is not None:
            mapped_s = self._map_unit_array_to_display(unit_ref, disp, scalar_values, is_vector=False)
            if mapped_s is not None:
                old_sc = disp.get("scalars")
                new_sc = dict(old_sc) if isinstance(old_sc, Mapping) else {}
                new_sc[scalar_name] = mapped_s
                new_disp["scalars"] = new_sc

        if vector_name and vector_values is not None:
            mapped_v = self._map_unit_array_to_display(unit_ref, disp, vector_values, is_vector=True)
            if mapped_v is not None:
                new_disp[vector_name] = mapped_v
                old_vecs = disp.get("vectors")
                new_vecs = dict(old_vecs) if isinstance(old_vecs, Mapping) else {}
                new_vecs[vector_name] = [list(r) for r in mapped_v]
                new_disp["vectors"] = new_vecs

        # Copy-on-write replace _structure_cache so Document.set_structure bumps revision & trajectory frames stay clean (#4)
        self._structure_cache = new_disp
        if hasattr(self, "_structure_version"):
            self._structure_version = int(getattr(self, "_structure_version", 0)) + 1
        if hasattr(self, "_refresh_color_by_columns"):
            self._refresh_color_by_columns()
        if hasattr(self, "_refresh_vector_sources_combo"):
            self._refresh_vector_sources_combo()
        if hasattr(self, "_sync_document"):
            self._sync_document()
        if force_rebuild and hasattr(self, "_rebuild_viewport"):
            self._rebuild_viewport(reset_camera=False, record_undo=False)

    # -- 1. RDF --

    @staticmethod
    def _snapshot_struct_for_worker(struct: Mapping[str, Any]) -> dict[str, Any]:
        snap: dict[str, Any] = {}
        for k, v in struct.items():
            if isinstance(v, np.ndarray):
                snap[k] = v.copy()
            elif isinstance(v, dict):
                snap[k] = dict(v)
            elif isinstance(v, list):
                snap[k] = list(v)
            else:
                snap[k] = v
        return snap

    def run_rdf_analysis(
        self,
        *,
        pair: str | None = None,
        r_max: float = 6.0,
        n_bins: int = 120,
        async_run: bool = False,
    ) -> Any:
        from atmos_studio.core.analysis import compute_rdf

        unit = self._analysis_unit_structure()
        if unit is None:
            self._set_analysis_status("Load a structure to compute RDF.", warn=True)
            return None

        def _finish(res: Any) -> Any:
            pair_lbl = f"{res.pair[0]}–{res.pair[1]}" if res.pair else "All–All"
            spec = PlotSpec(
                kind="line",
                title=f"RDF g(r) · {pair_lbl}",
                subtitle=res.summary,
                x_label="Distance r (Å)",
                y_label="g(r)",
                series=(PlotSeries(label="g(r)", x=res.r, y=res.g_r, color=SERIES_COLORS[0]),),
                csv_header=("r_A", "g_r", "coord_r"),
                csv_rows=tuple((f"{rv:.6f}", f"{gv:.6f}", f"{cv:.6f}") for rv, gv, cv in zip(res.r, res.g_r, res.coord_r)),
            )
            self._publish_plot(spec)
            self._set_analysis_status(res.summary)
            return res

        frames_all = self._analysis_frames()
        n_traj = len(frames_all)
        if n_traj > 1:
            max_rdf_frames = 64
            step = max(1, (n_traj + max_rdf_frames - 1) // max_rdf_frames)
            sampled_frames = [self._snapshot_struct_for_worker(frames_all[i]) for i in range(0, n_traj, step)]
            return self._run_analysis_task(
                "RDF",
                lambda: compute_rdf(frames=sampled_frames, r_max=r_max, n_bins=n_bins, pair=pair or None),
                _finish,
                async_run=async_run,
                work_atoms=len(unit.get("symbols") or ()),
                work_frames=len(sampled_frames),
            )
        unit_snap = self._snapshot_struct_for_worker(unit)
        return self._run_analysis_task(
            "RDF",
            lambda: compute_rdf(unit_snap, r_max=r_max, n_bins=n_bins, pair=pair or None),
            _finish,
            async_run=async_run,
            work_atoms=len(unit_snap.get("symbols") or ()),
        )

    # -- 2. CN Histogram --

    def run_cn_histogram(self, *, element: str | None = None) -> Any:
        from atmos_studio.core.analysis import compute_cn_histogram

        unit = self._analysis_unit_structure()
        if unit is None:
            self._set_analysis_status("Load a structure to compute CN histogram.", warn=True)
            return None
        rules = getattr(getattr(self, "doc", None), "bond_rules", None)

        def _finish(res: Any) -> Any:
            bars = tuple(
                BarBin(label=f"CN={b}", value=float(c), atoms=res.bin_atoms.get(b, ()), color=SERIES_COLORS[0])
                for b, c in zip(res.bins, res.counts)
            )
            spec = PlotSpec(
                kind="bar",
                title=f"CN Histogram ({res.element or 'All'})",
                subtitle=f"{res.summary} · click/drag bars to select",
                x_label="Coordination Number",
                y_label="Atoms",
                bars=bars,
                csv_header=("cn", "count"),
                csv_rows=tuple((b, c) for b, c in zip(res.bins, res.counts)),
            )
            self._publish_plot(spec)
            self._set_analysis_status(res.summary)
            return res

        return self._run_analysis_task(
            "CN histogram",
            lambda: compute_cn_histogram(unit, bond_rules=rules, element=element or None),
            _finish,
            async_run=False,
        )

    # -- 3. Adaptive CNA --

    def run_acna_analysis(self, *, apply_color: bool = False, async_run: bool = False) -> Any:
        from atmos_studio.core.analysis import ACNA_LABELS, compute_acna

        unit = self._analysis_unit_structure()
        if unit is None:
            self._set_analysis_status("Load a structure to run a-CNA.", warn=True)
            return None

        def _finish(res: Any) -> Any:
            already_colored = (
                apply_color
                and hasattr(self, "combo_color_by")
                and self.combo_color_by.currentData() == "structure_type"
            )
            self._inject_unit_scalar_and_vector(
                unit=unit,
                scalar_name="structure_type",
                scalar_values=res.types,
                force_rebuild=already_colored,
            )
            if apply_color and hasattr(self, "combo_color_by"):
                idx = self.combo_color_by.findData("structure_type")
                if idx >= 0 and self.combo_color_by.currentIndex() != idx:
                    self.combo_color_by.setCurrentIndex(idx)
            bars = tuple(
                BarBin(
                    label=ACNA_LABELS[k],
                    value=float(res.counts[k]),
                    atoms=res.type_atoms[k],
                    color=_ACNA_COLORS[k],
                )
                for k in (1, 2, 3, 4, 0)
            )
            spec = PlotSpec(
                kind="bar",
                title="Adaptive CNA",
                subtitle=f"{res.summary} · click bars to select",
                x_label="Local Structure Type",
                y_label="Atoms",
                bars=bars,
                csv_header=("type_id", "label", "count", "fraction"),
                csv_rows=tuple((k, ACNA_LABELS[k], res.counts[k], f"{res.fractions[k]:.6f}") for k in (1, 2, 3, 4, 0)),
            )
            self._publish_plot(spec)
            self._set_analysis_status(res.summary)
            return res

        unit_snap = self._snapshot_struct_for_worker(unit)
        return self._run_analysis_task(
            "a-CNA",
            lambda: compute_acna(unit_snap),
            _finish,
            async_run=async_run,
            work_atoms=len(unit_snap.get("symbols") or ()),
        )

    # -- 4. Displacement Vectors --

    def run_displacement_analysis(
        self,
        *,
        ref_mode: str = "frame0",
        mic: bool = True,
        remove_com: bool = False,
    ) -> Any:
        from atmos_studio.core.analysis import compute_displacement

        frames = self._analysis_frames()
        if len(frames) < 2:
            self._set_analysis_status("Displacement requires a multi-frame trajectory.", warn=True)
            return None
        cur_idx = max(0, min(int(getattr(self, "_trajectory_index", 0)), len(frames) - 1))
        ref_idx = 0 if ref_mode == "frame0" else max(0, cur_idx - 1)
        if ref_idx == cur_idx:
            self._set_analysis_status("Scrub past Frame 0 to compute displacement against a reference frame.", warn=True)
            return None

        cur_unit = frames[cur_idx]
        ref_unit = frames[ref_idx]

        def _finish(res: Any) -> Any:
            already_disp = hasattr(self, "combo_vectors") and self.combo_vectors.currentText() == "displacement"
            self._inject_unit_scalar_and_vector(
                unit=cur_unit,
                scalar_name="disp_norm",
                scalar_values=res.magnitudes,
                vector_name="displacement",
                vector_values=res.vectors,
                force_rebuild=already_disp,
            )
            if hasattr(self, "combo_vectors") and self.combo_vectors.currentText() != "displacement":
                self.combo_vectors.setCurrentText("displacement")
            self._publish_displacement_histogram(
                res.magnitudes,
                title=f"Displacement |Δr| (F{cur_idx} vs F{ref_idx})",
                subtitle=res.summary,
            )
            self._set_analysis_status(res.summary)
            return res

        return self._run_analysis_task(
            "Displacement",
            lambda: compute_displacement(cur_unit, ref_unit, mic=mic, remove_com=remove_com),
            _finish,
            async_run=False,
        )

    def _publish_displacement_histogram(self, mags: np.ndarray, *, title: str, subtitle: str) -> None:
        if len(mags) == 0:
            return
        hi = max(float(np.max(mags)), 1e-6)
        n_bins = min(12, max(5, int(round(np.sqrt(len(mags))))))
        edges = np.linspace(0.0, hi * 1.001, n_bins + 1)
        bin_idx = np.clip(np.digitize(mags, edges) - 1, 0, n_bins - 1)
        bars: list[BarBin] = []
        rows: list[tuple[Any, ...]] = []
        for b in range(n_bins):
            atoms = tuple(np.flatnonzero(bin_idx == b).tolist())
            lbl = f"{edges[b]:.2f}"
            bars.append(BarBin(label=lbl, value=float(len(atoms)), atoms=atoms, color=SERIES_COLORS[1]))
            rows.append((f"{edges[b]:.4f}", f"{edges[b + 1]:.4f}", len(atoms)))
        self._publish_plot(
            PlotSpec(
                kind="bar",
                title=title,
                subtitle=f"{subtitle} · click/drag bars to select",
                x_label="|Δr| (Å)",
                y_label="Atoms",
                bars=tuple(bars),
                csv_header=("bin_min_A", "bin_max_A", "count"),
                csv_rows=tuple(rows),
            )
        )

    # -- 5. MSD & Diffusion --

    @staticmethod
    def _parse_msd_filter(
        element: str | None, filter_text: str | None, available_elements: set[str]
    ) -> tuple[str, list[str] | None, list[str] | None, list[int] | None, bool]:
        """Parse MSD combo + optional filter string into ``(group_by, elements, mol_formulas, mol_ids, use_selected)``."""
        sel_val = str(element or "").strip()
        ft = str(filter_text or "").strip()
        group_by = "element"
        elems: list[str] | None = None
        mol_formulas: list[str] | None = None
        mol_ids: list[int] | None = None
        use_selected = False

        if sel_val == "__selected__":
            use_selected = True
        elif sel_val == "__mol_all__":
            group_by = "molecule"
        elif sel_val == "__mol_selected__":
            group_by = "molecule"
            use_selected = True
        elif sel_val.startswith("mol_formula:"):
            group_by = "molecule"
            mol_formulas = [sel_val.split(":", 1)[1]]
        elif sel_val:
            elems = [sel_val]

        if ft:
            raw_tokens = [tok.strip() for tok in ft.replace(";", ",").split(",") if tok.strip()]
            parsed_mids: list[int] = []
            parsed_elems: list[str] = []
            parsed_forms: list[str] = []
            in_mol_id_mode = False
            for tok in raw_tokens:
                low = tok.lower()
                is_mol_prefix = low.startswith(("mol:", "mol_id:", "mol="))
                if is_mol_prefix:
                    in_mol_id_mode = True
                if is_mol_prefix or (in_mol_id_mode and all(ch.isdigit() or ch in ("-", " ") for ch in tok)):
                    spec = (tok.split(":", 1)[1] if ":" in tok else tok.split("=", 1)[1]) if is_mol_prefix else tok
                    for part in spec.split():
                        if "-" in part and not part.startswith("-"):
                            lo_s, hi_s = part.split("-", 1)
                            if lo_s.isdigit() and hi_s.isdigit():
                                lo_i, hi_i = int(lo_s), int(hi_s)
                                if lo_i <= hi_i and (hi_i - lo_i) <= 5000:
                                    parsed_mids.extend(range(lo_i, hi_i + 1))
                        elif part.lstrip("-").isdigit():
                            parsed_mids.append(int(part))
                elif group_by == "molecule" or any(ch.isdigit() for ch in tok):
                    parsed_forms.append(tok)
                elif tok in available_elements:
                    parsed_elems.append(tok)
                else:
                    parsed_forms.append(tok)
            if parsed_mids:
                group_by = "molecule"
                mol_ids = sorted(set(parsed_mids))
                mol_formulas = None
                elems = None
            elif parsed_forms:
                group_by = "molecule"
                # Keep single-atom element tokens (e.g. "Li, PF6") alongside multi-atom formulas
                mol_formulas = list(dict.fromkeys([*parsed_elems, *parsed_forms]))
                elems = None
            elif parsed_elems:
                group_by = "element"
                elems = parsed_elems
        return group_by, elems, mol_formulas, mol_ids, use_selected

    def _selected_frame0_indices(self, frame0: Mapping[str, Any]) -> list[int]:
        """Map active viewport selection to frame-0 unit atom indices (by uid when available)."""
        sel_uids = list(self._selected_unit_uids()) if hasattr(self, "_selected_unit_uids") else []
        if not sel_uids:
            return []
        f0_uids = frame0.get("uids")
        n0 = len(frame0.get("symbols") or ())
        if isinstance(f0_uids, (list, tuple, np.ndarray)) and len(f0_uids) == n0:
            u_to_i = {int(u): i for i, u in enumerate(f0_uids)}
            mapped = [u_to_i[int(u)] for u in sel_uids if int(u) in u_to_i]
            if mapped:
                return mapped
        return [int(i) for i in sel_uids if 0 <= int(i) < n0]

    def run_msd_analysis(
        self,
        *,
        element: str | None = None,
        filter_text: str | None = None,
        dt_fs: float = 1.0,
        remove_com: bool = True,
        async_run: bool = False,
    ) -> Any:
        from atmos_studio.core.analysis import compute_msd

        frames = self._analysis_frames()
        if len(frames) < 2:
            self._set_analysis_status("MSD requires at least 2 trajectory frames.", warn=True)
            return None
        f0 = frames[0]
        syms0 = [str(s) for s in (f0.get("symbols") or ())]
        n_atoms = len(syms0)
        group_by, elem_arg, mol_formulas, mol_ids, use_selected = self._parse_msd_filter(
            element, filter_text, set(syms0)
        )
        atom_indices: list[int] | None = None
        if use_selected:
            atom_indices = self._selected_frame0_indices(f0)
            if not atom_indices:
                self._set_analysis_status("Select atoms in the viewport first for Selected MSD.", warn=True)
                return None
        rules = self.doc.bond_rules

        def _finish(res: Any) -> Any:
            series: list[PlotSeries] = []
            header = ["time_ps", "total_msd_A2"]
            if len(res.by_element) > 1:
                series.append(PlotSeries(label="Total", x=res.time_ps, y=res.total_msd, color=SERIES_COLORS[0], dashed=True))
                for idx, (el, arr) in enumerate(res.by_element.items()):
                    c = SERIES_COLORS[(idx + 1) % len(SERIES_COLORS)]
                    series.append(PlotSeries(label=el, x=res.time_ps, y=arr, color=c))
                    header.append(f"{el}_msd_A2")
            else:
                el_lbl = next(iter(res.by_element.keys()), "Total")
                series.append(PlotSeries(label=el_lbl, x=res.time_ps, y=res.total_msd, color=SERIES_COLORS[0]))

            rows: list[tuple[Any, ...]] = []
            for k in range(len(res.time_ps)):
                r = [f"{res.time_ps[k]:.6f}", f"{res.total_msd[k]:.6f}"]
                if len(res.by_element) > 1:
                    for el in res.by_element:
                        r.append(f"{res.by_element[el][k]:.6f}")
                rows.append(tuple(r))

            top_el = next(iter(res.by_element.keys()), "Total") if len(res.by_element) == 1 else max(
                res.by_element, key=lambda e: res.diffusion_a2_per_ps[e], default="Total"
            )
            ann = f"D({top_el}) = {res.diffusion_cm2_per_s[top_el]:.2e} cm²/s"
            spec = PlotSpec(
                kind="line",
                title="Mean Squared Displacement (MSD)" if group_by == "element" else "Molecular COM MSD",
                subtitle=res.summary,
                x_label="Lag time t (ps)",
                y_label="MSD (Å²)",
                annotation=ann,
                series=tuple(series),
                csv_header=tuple(header),
                csv_rows=tuple(rows),
            )
            self._publish_plot(spec, track_revision=False)
            self._set_analysis_status(res.summary)
            return res

        lazy_store = getattr(frames, "store", None)
        if isinstance(frames, FrameStore):
            frames_snap: Sequence[Mapping[str, Any]] | FrameStore = frames
        elif isinstance(lazy_store, FrameStore) and not getattr(frames, "pipeline_steps", None):
            frames_snap = lazy_store
        else:
            frames_snap = [self._snapshot_struct_for_worker(fr) for fr in frames]
        return self._run_analysis_task(
            "MSD",
            lambda: compute_msd(
                frames_snap,
                elements=elem_arg,
                atom_indices=atom_indices,
                group_by=group_by,
                molecule_formulas=mol_formulas,
                mol_ids=mol_ids,
                bond_rules=rules,
                dt_fs=dt_fs,
                remove_com=remove_com,
            ),
            _finish,
            async_run=async_run,
            work_atoms=n_atoms,
            work_frames=len(frames_snap),
        )

    # -- 6. NEB Reaction Coordinate & Barrier --

    def run_neb_analysis(self) -> Any:
        from atmos_studio.core.analysis import compute_neb_profile

        frames = self._analysis_frames()
        if len(frames) < 2:
            self._set_analysis_status("NEB requires at least 2 trajectory images.", warn=True)
            return None

        def _finish(res: Any) -> Any:
            spec = PlotSpec(
                kind="line",
                title="NEB Energy Profile",
                subtitle=f"{res.summary} · click an image point to jump",
                x_label="Reaction coordinate s (Å)",
                y_label="ΔE (eV)",
                annotation=f"Ea = {res.forward_barrier:.3f} eV",
                series=(
                    PlotSeries(label="Spline", x=res.curve_s, y=res.curve_e, color=SERIES_COLORS[0]),
                    PlotSeries(
                        label="Images",
                        x=res.s_angstrom,
                        y=res.rel_energies,
                        color=SERIES_COLORS[3],
                        markers=True,
                        line=False,
                        frame_indices=tuple(int(i) for i in res.frame_indices),
                    ),
                ),
                csv_header=("image", "s_A", "s_norm", "energy_eV", "rel_energy_eV"),
                csv_rows=tuple(
                    (int(res.frame_indices[k]), f"{res.s_angstrom[k]:.6f}", f"{res.s_norm[k]:.6f}", f"{res.energies[k]:.6f}", f"{res.rel_energies[k]:.6f}")
                    for k in range(len(res.frame_indices))
                ),
            )
            self._publish_plot(spec, track_revision=False)
            self._set_analysis_status(res.summary)
            return res

        return self._run_analysis_task(
            "NEB profile",
            lambda: compute_neb_profile(frames),
            _finish,
            async_run=False,
        )

    # -- 7. 2-Document Quantitative Comparison (#2) --

    def _resolve_compare_target(self, target: Any) -> tuple[dict[str, Any] | None, str, int | None, str | None]:
        """Return ``(struct_b, label, tab_index_or_None, file_path_or_None)``."""
        if isinstance(target, int) and not isinstance(target, bool):
            sessions = getattr(self, "_doc_sessions", None) or []
            if 0 <= target < len(sessions):
                session = sessions[target]
                name = session.display_name()
                unit: dict[str, Any] | None = None
                if session.unit_frames:
                    fi = max(0, min(int(session.frame_index), len(session.unit_frames) - 1))
                    unit = dict(session.unit_frames[fi])
                elif session.doc.unit_structure is not None and session.doc.unit_structure.get("symbols"):
                    unit = dict(session.doc.unit_structure)
                elif session.frames:
                    fi = max(0, min(int(session.frame_index), len(session.frames) - 1))
                    unit = dict(session.frames[fi])
                if unit is None:
                    self._set_analysis_status(f"Tab '{name}' has no loaded structure to compare.", warn=True)
                    return None, name, target, None
                return unit, name, target, None
            self._set_analysis_status("Selected comparison tab is no longer open.", warn=True)
            return None, "", None, None

        path_str = str(target or "")
        if path_str == "__browse__" or not path_str:
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "Choose Comparison Structure",
                str(self._default_plot_export_dir()),
                "Structures (*.cif *.vasp *POSCAR* *CONTCAR* *.xyz *.extxyz *.lammpstrj *.data);;All Files (*)",
            )
            if not chosen:
                return None, "", None, None
            path_str = chosen
        p = Path(path_str)
        if not p.is_file():
            self._set_analysis_status(f"File not found: {path_str}", warn=True)
            return None, "", None, None
        from atmos_studio.convert import atoms_to_neutral_dict, read_structure

        atoms = read_structure(p)
        return atoms_to_neutral_dict(atoms, source=str(p), wrap=False), p.name, None, str(p)

    def run_document_compare(
        self,
        *,
        target: Any = "__browse__",
        kabsch: bool = False,
        async_run: bool = False,
    ) -> Any:
        from atmos_studio.core.analysis import compare_structures

        unit_a = self._analysis_unit_structure()
        if unit_a is None:
            self._set_analysis_status("Load a structure first to compare.", warn=True)
            return None

        # Resolve file dialog synchronously on GUI thread if needed; run compare cleanly
        try:
            unit_b, label_b, _tab_idx, _file_p = self._resolve_compare_target(target)
        except (ValueError, RuntimeError, OSError) as exc:
            self._set_analysis_status(f"Could not read comparison target: {exc}", warn=True)
            return None
        if unit_b is None:
            return None

        def _finish(res: Any) -> Any:
            already_disp = hasattr(self, "combo_vectors") and self.combo_vectors.currentText() == "displacement"
            self._inject_unit_scalar_and_vector(
                unit=unit_a,
                scalar_name="disp_norm",
                scalar_values=res.magnitudes,
                vector_name="displacement",
                vector_values=res.vectors,
                force_rebuild=already_disp,
            )
            if hasattr(self, "combo_vectors") and self.combo_vectors.currentText() != "displacement":
                self.combo_vectors.setCurrentText("displacement")
            self._publish_displacement_histogram(res.magnitudes, title=f"Compare Δr vs {label_b}", subtitle=res.summary)
            self._set_analysis_status(res.summary)
            return res

        unit_a_snap = self._snapshot_struct_for_worker(unit_a)
        unit_b_snap = self._snapshot_struct_for_worker(unit_b)
        return self._run_analysis_task(
            "Comparison",
            lambda: compare_structures(unit_a_snap, unit_b_snap, kabsch=kabsch, mic=True),
            _finish,
            async_run=async_run,
            work_atoms=len(unit_a_snap.get("symbols") or ()),
        )

    def _open_compare_target_split(self, target: Any) -> None:
        if isinstance(target, int) and not isinstance(target, bool) and hasattr(self, "compare_with_tab"):
            self.compare_with_tab(target)
            return
        if hasattr(self, "compare_with_file"):
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                "Compare Side-by-Side with File",
                str(self._default_plot_export_dir()),
                "Structures (*.cif *.vasp *POSCAR* *CONTCAR* *.xyz *.extxyz *.data);;All Files (*)",
            )
            if chosen:
                self.compare_with_file(chosen)
