"""Main-window glue for the bottom data drawer and the workbench :class:`Document`.

Keeps ``self.doc`` in sync with the displayed structure and selection, applies drawer requests
(table selection, probe add/pin/delete, CSV export) to the viewport and undo history, and keeps
pinned probes mirrored as viewport annotations tagged with ``probe_id``.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from PySide6.QtWidgets import QApplication, QFileDialog

from atmos_studio.core.color_by import ColorByConfig
from atmos_studio.core.document import (
    KIND_FOR_ATOM_COUNT,
    PROBE_EXPORT_HEADER,
    Probe,
    delimited_text,
    probe_annotation_spec,
)
from atmos_studio.qt_gui.data_drawer import ATOMS_TAB, BAR_HEIGHT, FRAMES_TAB, PROBES_TAB, DataDrawer, DrawerTableView

PROBE_ID_KEY = "probe_id"


def _win_attr(name: str, default: Any) -> Any:
    """Resolve *name* from ``atmos_studio.qt_gui.window`` at call time for mock.patch compatibility."""
    win_mod = sys.modules.get("atmos_studio.qt_gui.window")
    if win_mod is not None and hasattr(win_mod, name):
        return getattr(win_mod, name)
    return default


class DataDrawerControllerMixin:
    """Bottom data drawer (Atoms / Probes) and document synchronization mixin."""

    # -- construction & layout --

    def _build_data_drawer(self) -> DataDrawer:
        drawer = DataDrawer(self.doc)
        drawer.atoms_selected.connect(self._on_drawer_atoms_selected)
        drawer.select_filtered_requested.connect(self._on_drawer_select_filtered)
        drawer.export_requested.connect(lambda kind: self._export_drawer_csv(kind))
        drawer.probe_add_requested.connect(self._on_drawer_add_probe)
        drawer.probe_pin_toggled.connect(self._on_drawer_probe_pin_toggled)
        drawer.probe_delete_requested.connect(self._on_drawer_probe_delete)
        drawer.probes_clear_requested.connect(self._on_drawer_probes_clear)
        drawer.probe_activated.connect(self._on_drawer_probe_activated)
        drawer.frame_activated.connect(self._on_drawer_frame_activated)
        drawer.expanded_changed.connect(self._on_data_drawer_expanded_changed)
        drawer.hide()
        return drawer

    def _on_drawer_frame_activated(self, frame_idx: int) -> None:
        frames = getattr(self, "_trajectory_frames", None) or []
        idx = int(frame_idx)
        if 0 <= idx < len(frames):
            if hasattr(self, "slider_frame"):
                self.slider_frame.setValue(idx)
            elif hasattr(self, "_set_trajectory_frame"):
                self._set_trajectory_frame(idx)

    def _refresh_drawer_frames(self) -> None:
        """Populate the DataDrawer Frames table from ``self._trajectory_frames``."""
        drawer = getattr(self, "data_drawer", None)
        if drawer is None or not hasattr(drawer, "set_frame_summaries"):
            return
        frames = getattr(self, "_trajectory_frames", None)
        if not frames:
            drawer.set_frame_summaries([], current_index=0)
            return
        if hasattr(frames, "all_frame_summaries"):
            summaries = frames.all_frame_summaries()
        else:
            from atmos_studio.core.frame_store import summarize_frame

            summaries = [summarize_frame(fr, idx) for idx, fr in enumerate(frames)]
        cur_idx = int(getattr(self, "_trajectory_index", 0))
        drawer.set_frame_summaries(summaries, current_index=cur_idx)

    def _data_drawer_available(self) -> bool:
        return (
            self._structure_cache is not None
            and hasattr(self, "canvas_stack")
            and self.canvas_stack.currentWidget() is getattr(self, "viewport", None)
        )

    def _sync_data_drawer_visibility(self) -> None:
        drawer = getattr(self, "data_drawer", None)
        if drawer is None:
            return
        available = self._data_drawer_available()
        if available != drawer.isVisibleTo(self):
            drawer.setVisible(available)
        if available:
            self._sync_document()

    def toggle_data_drawer(self) -> None:
        drawer = getattr(self, "data_drawer", None)
        if drawer is None:
            return
        if not self._data_drawer_available():
            self._flash_status("Load a structure to open the data drawer")
            return
        drawer.set_expanded(not drawer.expanded)

    def _on_data_drawer_expanded_changed(self, expanded: bool) -> None:
        drawer = self.data_drawer
        splitter = getattr(self, "v_splitter", None)
        if splitter is None:
            return
        idx = splitter.indexOf(drawer)
        sizes = splitter.sizes()
        total = sum(sizes)
        if idx < 0 or len(sizes) <= idx or total <= 0:
            return  # not laid out yet; the drawer's min/max height constraints apply on first show
        if expanded:
            want = max(120, min(int(drawer.preferred_height), max(120, total // 2)))
        else:
            if sizes[idx] > 40:
                drawer.preferred_height = sizes[idx]
            want = drawer.collapsed_bar_height() if hasattr(drawer, "collapsed_bar_height") else BAR_HEIGHT
        others = [i for i in range(len(sizes)) if i != idx]
        main = others[0] if others else idx
        sizes[main] = max(0, sizes[main] + sizes[idx] - want)
        sizes[idx] = want
        splitter.setSizes(sizes)

    def _on_v_splitter_moved(self, _pos: int, _index: int) -> None:
        drawer = getattr(self, "data_drawer", None)
        if drawer is not None and drawer.expanded and drawer.height() > 40:
            drawer.preferred_height = drawer.height()

    # -- document sync --

    def _is_trajectory_playing(self) -> bool:
        timer = getattr(self, "_traj_play_timer", None)
        slider = getattr(self, "slider_frame", None)
        return bool((timer is not None and timer.isActive()) or (slider is not None and slider.isSliderDown()))

    def _sync_document(self) -> None:
        """Push the displayed structure, frame, selection and color-by settings into ``self.doc``."""
        doc = self.doc
        frames = getattr(self, "_trajectory_frames", None) or []
        doc.set_structure(
            self._structure_cache,
            frame_idx=int(getattr(self, "_trajectory_index", 0)),
            n_frames=len(frames),
            source_path=str(getattr(self, "_last_loaded_structure_path", "") or ""),
        )
        order = [i for i in self._selection_order if i in self._selected_atoms]
        doc.set_selection(order + sorted(self._selected_atoms - set(order)))
        if hasattr(self, "_color_by_state"):
            doc.color_by = ColorByConfig.from_dict(self._color_by_state())
        drawer = getattr(self, "data_drawer", None)
        if drawer is not None:
            if getattr(drawer, "_doc", None) is not doc and hasattr(drawer, "set_document"):
                drawer.set_document(doc)
            if drawer.isVisibleTo(self):
                drawer.schedule_refresh(playing=self._is_trajectory_playing())
        if hasattr(self, "_schedule_bridge_publish"):
            self._schedule_bridge_publish()
        if hasattr(self, "_sync_editing_state"):
            # Selection/structure changed: move gizmo, fixed markers, context card, dirty dot
            self._sync_editing_state()

    def _apply_drawer_selection(self, atoms: list[int]) -> None:
        n = len(self._structure_cache.get("symbols", [])) if self._structure_cache is not None else 0
        picked = [int(a) for a in atoms if 0 <= int(a) < n]
        picked_set = set(picked)
        self._selected_atoms = picked_set
        kept = [i for i in self._selection_order if i in picked_set]
        self._selection_order = kept + [i for i in picked if i not in kept]
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()

    def _on_drawer_atoms_selected(self, atoms: list[int]) -> None:
        if self._structure_cache is None:
            return
        self._apply_drawer_selection(list(atoms))

    def _on_drawer_select_filtered(self, atoms: list[int]) -> None:
        if self._structure_cache is None:
            return
        self._apply_drawer_selection(list(atoms))
        self._flash_status(f"Selected {len(self._selected_atoms)} filtered atom(s)")

    # -- probes ↔ annotations --

    def _sync_probe_annotations(self) -> bool:
        """Mirror pinned probes as annotations; returns True when ``self._annotations`` changed.

        Linked annotations follow their probe's current atoms (keeping offset/color/label edits),
        disappear when the probe is unpinned or deleted, and are left out while the probe's atoms
        are missing or coincide in the current view. A manual annotation measuring the same atoms
        is adopted instead of duplicated.
        """
        doc = self.doc
        pinned = {p.id: p for p in doc.probes if p.pinned}
        has_linked = any(isinstance(a, dict) and PROBE_ID_KEY in a for a in self._annotations)
        if not pinned and not has_linked:
            return False
        struct = self._structure_cache
        doc.set_structure(struct)
        index = doc.anchor_index
        changed = False
        out: list[Any] = []
        linked: set[str] = set()
        for ann in self._annotations:
            pid = ann.get(PROBE_ID_KEY) if isinstance(ann, dict) else None
            if pid is None:
                out.append(ann)
                continue
            probe = pinned.get(str(pid))
            spec = probe_annotation_spec(probe, struct, index=index) if probe is not None and pid not in linked else None
            if spec is None:
                changed = True
                continue
            new_ann = {**ann, "kind": spec["kind"], "indices": spec["indices"]}
            new_ann.pop("type", None)
            if "axis" in spec:
                new_ann["axis"] = spec["axis"]
            if probe is not None and probe.label:
                new_ann["label"] = probe.label
            elif probe is not None:
                new_ann.pop("label", None)
            changed = changed or new_ann != ann
            linked.add(str(pid))
            out.append(new_ann)
        for pid, probe in pinned.items():
            if pid in linked:
                continue
            spec = probe_annotation_spec(probe, struct, index=index)
            if spec is None:
                continue
            key = self._annotation_dedup_key(spec)
            adopted = False
            for k, ann in enumerate(out):
                if isinstance(ann, dict) and PROBE_ID_KEY not in ann and self._annotation_dedup_key(ann) == key:
                    out[k] = {**ann, PROBE_ID_KEY: pid}
                    adopted = True
                    break
            if not adopted:
                out.append(spec)
            changed = True
        if changed:
            self._annotations = out
        return changed

    def _unpin_all_probes(self) -> int:
        n = 0
        for probe in self.doc.probes:
            if probe.pinned:
                probe.pinned = False
                n += 1
        return n

    def _selection_for_probe(self) -> list[int]:
        order = [i for i in self._selection_order if i in self._selected_atoms]
        return order + sorted(self._selected_atoms - set(order))

    def _pin_measurement_probe(self, kind: str, indices: list[int], *, axis: str = "c") -> Probe | None:
        """Create (or reuse) a pinned probe for ``indices`` and add its annotation."""
        doc = self.doc
        doc.set_structure(self._structure_cache)
        anchors = doc.anchors_for(indices)
        probe = doc.find_matching_probe(kind, anchors, axis=axis)
        if probe is None:
            probe = doc.add_probe(kind, anchors=anchors, pinned=True, axis=axis)
        else:
            probe.pinned = True
        spec = probe_annotation_spec(probe, self._structure_cache, index=doc.anchor_index)
        if spec is None:
            return None
        self._upsert_annotation(spec)
        return probe

    def _on_drawer_add_probe(self, kind: str = "") -> Probe | None:
        if self._structure_cache is None:
            return None
        atoms = self._selection_for_probe()
        want = str(kind or "").strip().lower()
        if want == "tilt":
            if len(atoms) != 2:
                self._flash_status("Select exactly 2 atoms to add a tilt probe")
                return None
        else:
            want = KIND_FOR_ATOM_COUNT.get(len(atoms), "")
            if not want:
                self._flash_status("Select 2–4 atoms to add a distance, angle or dihedral probe")
                return None
        doc = self.doc
        doc.set_structure(self._structure_cache)
        anchors = doc.anchors_for(atoms)
        existing = doc.find_matching_probe(want, anchors, axis="c")
        drawer = getattr(self, "data_drawer", None)
        if existing is not None:
            if drawer is not None:
                drawer.set_tab(PROBES_TAB)
                drawer.select_probe_row(existing.id)
            self._flash_status(f"Probe {existing.id} already measures these atoms")
            return existing
        probe = doc.add_probe(want, anchors=anchors, axis="c")
        self._record_history_snapshot()
        self._sync_document()
        if drawer is not None:
            drawer.set_tab(PROBES_TAB)
            if not drawer.expanded and self._data_drawer_available():
                drawer.set_expanded(True)
            drawer.select_probe_row(probe.id)
        self._flash_status(doc.evaluate(probe).summary)
        return probe

    def _on_drawer_probe_pin_toggled(self, probe_id: str) -> None:
        probe = self.doc.find_probe(probe_id)
        if probe is None or self._structure_cache is None:
            return
        pinned = self.doc.set_probe_pinned(probe_id)
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        self._flash_status(f"{'Pinned' if pinned else 'Unpinned'} probe {probe.label or probe.id}")

    def _on_drawer_probe_delete(self, probe_id: str) -> None:
        probe = self.doc.remove_probe(probe_id)
        if probe is None or self._structure_cache is None:
            return
        if probe.pinned:
            self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        else:
            self._record_history_snapshot()
            self._sync_document()
        self._flash_status(f"Deleted probe {probe.label or probe.id}")

    def _on_drawer_probes_clear(self) -> None:
        if not self.doc.probes or self._structure_cache is None:
            return
        had_pinned = any(p.pinned for p in self.doc.probes)
        n = self.doc.clear_probes()
        if had_pinned:
            self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        else:
            self._record_history_snapshot()
            self._sync_document()
        self._flash_status(f"Cleared {n} probe(s)")

    def _on_drawer_probe_activated(self, probe_id: str) -> None:
        probe = self.doc.find_probe(probe_id)
        if probe is None or self._structure_cache is None:
            return
        res = self.doc.evaluate(probe)
        if not res.indices:
            self._flash_status(res.summary)
            return
        self._selected_atoms = set(res.indices)
        self._selection_order = list(res.indices)
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()

    # -- copy / export --

    def _drawer_table_with_focus(self) -> DrawerTableView | None:
        drawer = getattr(self, "data_drawer", None)
        if drawer is None or not drawer.expanded or not drawer.isVisibleTo(self):
            return None
        fw = _win_attr("QApplication", QApplication).focusWidget()
        if isinstance(fw, DrawerTableView) and fw in (drawer.atoms_view, drawer.probes_view, drawer.frames_view):
            return fw
        return None

    def _copy_drawer_table_tsv(self) -> bool:
        """Copy the focused drawer table as TSV; returns False when no drawer table has focus."""
        view = self._drawer_table_with_focus()
        if view is None:
            return False
        n_rows = view.copy_tsv_to_clipboard()
        self._flash_status(f"Copied {n_rows} row(s) as TSV")
        return True

    def _drawer_csv_text(self, kind: str) -> str:
        """CSV text of the Probes, Frames, or visible Atoms table."""
        self.doc.set_structure(self._structure_cache)
        if kind == PROBES_TAB:
            return delimited_text(PROBE_EXPORT_HEADER, self.doc.probe_export_rows(), ",")
        drawer = self.data_drawer
        if kind == FRAMES_TAB:
            rows = []
            for r in range(drawer.frames_model.rowCount()):
                s = drawer.frames_model.summary_at(r)
                if s is None:
                    continue
                la, lb, lc = s.cell_lengths if s.cell_lengths else ("", "", "")
                rows.append((s.index, s.n_atoms, s.energy if s.energy is not None else "", s.fmax if s.fmax is not None else "", s.volume if s.volume is not None else "", la, lb, lc))
            return delimited_text(("frame", "n_atoms", "energy_eV", "fmax_eV_A", "volume_A3", "a_A", "b_A", "c_A"), rows, ",")
        drawer.ensure_atoms_current()
        drawer.ensure_cn()
        return drawer.atoms_model.delimited_text(None, ",")

    def _export_drawer_csv(self, kind: str, path: str | None = None) -> str | None:
        """Write the Atoms, Probes, or Frames table as CSV; asks for a path when ``path`` is None."""
        if self._structure_cache is None:
            return None
        kind = kind if kind in (PROBES_TAB, FRAMES_TAB) else ATOMS_TAB
        if path is None:
            stem = Path(str(getattr(self, "_last_loaded_structure_path", "") or "structure")).stem or "structure"
            default = str(Path.home() / f"{stem}_{kind}.csv")
            path, _flt = _win_attr("QFileDialog", QFileDialog).getSaveFileName(
                self, f"Export {kind.capitalize()} CSV", default, "CSV files (*.csv)"
            )
            if not path:
                return None
        text = self._drawer_csv_text(kind)
        Path(path).write_text(text, encoding="utf-8", newline="")
        self._flash_status(f"Exported {kind} table to {Path(path).name}")
        return str(path)
