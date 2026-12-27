"""Main-window glue for direct structure editing in the viewport (``G`` Move, ``B`` Build).

Every edit goes through :meth:`Document.apply_edit` (one L1 journal op), then the edited unit
structure is re-expanded synchronously (L2a pipeline -> Boundary/Wrap -> L2b) through the same
``_on_inspect_done`` path a file load uses, so the viewport, data drawer, atom list, probes and
selection all follow by uid. The main undo timeline stores the journal length (``edit_cursor``)
and walks the Document's own edit stack, so structures are never deep-copied into snapshots.
"""

from __future__ import annotations

from pathlib import Path
import sys
import threading
from typing import Any
import weakref

import numpy as np
from PySide6.QtWidgets import QFileDialog

from atmos_studio.convert import structure_uids
from atmos_studio.core import extract_input_path
from atmos_studio.core.edit_journal import (
    EditDiagnostics,
    EditOp,
    EditResult,
    bottom_layer_uids,
    compact_formula,
    export_journal_as_ase_script,
    fixed_uids,
)
from atmos_studio.core.edit_tools import (
    EDIT_TOOLS,
    display_indices_for_uids,
    editing_chip_text,
    fixed_display_indices,
    gizmo_axes,
    nearest_atom_index,
    placement_on_atom,
    rotate_edit_params,
    selection_centroid,
    structure_cell,
    translate_edit_params,
    unit_point_from_display,
    unit_uids_for_display,
    unproject_ortho,
    unproject_persp,
)
from atmos_studio.core.pipeline import evaluate_pipeline_frames, pipeline_from_dicts, pipeline_to_dicts
from atmos_studio.viewport3d import quat_to_axes

from .edit_widgets import NO_EDITS_TIP, BuildOperationsPanel, EditingChip, SelectionContextCard, ToolOptionsPill


def _win_attr(name: str, default: Any) -> Any:
    """Resolve *name* from ``atmos_studio.qt_gui.window`` at call time for mock.patch compatibility."""
    win_mod = sys.modules.get("atmos_studio.qt_gui.window")
    if win_mod is not None and hasattr(win_mod, name):
        return getattr(win_mod, name)
    return default


_EDIT_KIND_LABELS: dict[str, str] = {
    "delete_atoms": "delete",
    "substitute_element": "substitute",
    "add_atom": "add atom",
    "translate_atoms": "move",
    "rotate_atoms": "rotate",
    "set_fixed_atoms": "fix/unfix",
    "add_vacuum": "vacuum",
    "make_supercell": "supercell",
    "cleave_surface": "cleave",
    "transform_cell": "cell transform",
    "add_fragment": "add fragment",
    "cap_hydrogens": "cap H",
    "set_positions": "set positions",
}


class EditingControllerMixin:
    """Viewport editing tools, the editing chrome, and L1 edit refresh/undo glue."""

    # -- construction --

    def _build_editing_chrome(self) -> None:
        """Create the EDITING chip and Tool Options pill over the viewport."""
        self._edit_gizmo_mode = "cartesian"
        self._last_edit_summary = ""
        self._last_edit_clash = 0
        self._pending_edit_selection_uids: list[int] | None = None
        self._edit_refresh_active = False
        self._edit_refresh_suppress_preview = False
        self._edit_history_note = ""

        self.editing_chip = EditingChip(self.viewport)
        self.editing_chip.undo_last_requested.connect(self._undo_last_edit)
        self.editing_chip.revert_all_requested.connect(self._revert_all_edits)
        self.editing_chip.export_script_requested.connect(self._on_export_edit_script)
        self.editing_chip.hide()

        pill = ToolOptionsPill(self.viewport)
        pill.gizmo_mode_changed.connect(self._on_gizmo_mode_changed)
        pill.move_requested.connect(self._on_move_requested)
        pill.rotate_requested.connect(self._on_rotate_requested)
        pill.element_changed.connect(lambda _sym: self._sync_editing_state())
        pill.element_rejected.connect(lambda text: self._flash_status(f"Unknown element '{text}'", 2800))
        pill.action_changed.connect(lambda _a: self._sync_editing_state())
        pill.element_focus_released.connect(lambda: self.viewport.setFocus())
        pill.cap_h_requested.connect(lambda: self.preview_cap_hydrogens())
        pill.fragment_requested.connect(lambda: self.reveal_molecular_builder())
        pill.hide()
        self.tool_options_pill = pill

        self.viewport.gizmo_drag_finished.connect(self._on_gizmo_drag_finished)
        self.viewport.gizmo_drag_started.connect(self._on_gizmo_drag_started)
        self.viewport.gizmo_drag_aborted.connect(self._on_gizmo_drag_aborted)
        self.viewport.build_clicked.connect(self._on_build_clicked)
        self.viewport.build_double_clicked.connect(self._on_build_double_clicked)

    def _build_selection_context_card(self) -> SelectionContextCard:
        card = SelectionContextCard()
        card.focus_requested.connect(self._focus_selected_atoms)
        card.substitute_requested.connect(lambda: self._substitute_selected())
        card.fix_requested.connect(self._toggle_fixed_selected)
        card.delete_requested.connect(self._delete_selected_atoms)
        card.cap_h_requested.connect(lambda: self.preview_cap_hydrogens())
        self.selection_context_card = card
        return card

    # -- guards & identity --

    def _edit_block_reason(self) -> str:
        """Why structure edits are unavailable right now ("" when they are allowed)."""
        if getattr(self, "_structure_cache", None) is None:
            return "Load a structure to edit it"
        frames = getattr(self, "_trajectory_frames", None) or []
        n_frames = max(len(frames), int(self.doc.n_frames or 1))
        if n_frames > 1:
            return f"Editing applies to a single structure (loaded {n_frames} frames)"
        path = extract_input_path(self.entry_input.text())
        if str(getattr(self, "_edit_base_path", "")) != path:
            return "The structure is still loading"
        if self.doc.unit_structure is None:
            return "This structure has no editable unit frame"
        return ""

    def _ordered_selection(self) -> list[int]:
        order = [i for i in self._selection_order if i in self._selected_atoms]
        return order + sorted(self._selected_atoms - set(order))

    def _uids_for_indices(self, indices: list[int]) -> list[int]:
        return unit_uids_for_display(self._structure_cache, indices, self.doc.unit_structure)

    def _selected_unit_uids(self) -> list[int]:
        return self._uids_for_indices(self._ordered_selection())

    # -- editing chrome --

    def _sync_editing_state(self) -> None:
        """Refresh the EDITING chip, Tool Options pill, viewport frame/gizmo/markers and dirty dot."""
        vp = getattr(self, "viewport", None)
        chip = getattr(self, "editing_chip", None)
        pill = getattr(self, "tool_options_pill", None)
        doc = getattr(self, "doc", None)
        if vp is None or chip is None or pill is None or doc is None:
            return
        tool = vp.active_tool
        if doc.n_frames > 1 and tool in EDIT_TOOLS:
            vp.cancel_gizmo_drag()
            vp.cancel_pending_build_click()
            self.set_active_tool("select")
            return
        on_vp = hasattr(self, "canvas_stack") and self.canvas_stack.currentWidget() is vp
        has_struct = getattr(self, "_structure_cache", None) is not None and on_vp
        edit_tool = tool in EDIT_TOOLS
        n_ops = len(doc.edit_journal)
        show_chip = has_struct and (edit_tool or n_ops > 0)
        show_pill = has_struct and edit_tool
        chip.set_state(
            editing_chip_text(tool if edit_tool else "", n_ops),
            self._last_edit_summary,
            warn=self._last_edit_clash > 0 and n_ops > 0,
            can_undo=doc.can_undo_edit or n_ops > 0,
            can_revert=n_ops > 0,
        )
        unit = doc.unit_structure
        cell = structure_cell(unit)
        if show_pill:
            pill.set_tool(tool)
            pill.set_lattice_available(cell is not None)
            pill.set_gizmo_mode(self._edit_gizmo_mode if cell is not None else "cartesian")
        relayout = chip.isHidden() == show_chip or pill.isHidden() == show_pill
        chip.setVisible(show_chip)
        pill.setVisible(show_pill)

        display = self._structure_cache
        fixed = fixed_display_indices(display, unit) if (has_struct and unit is not None) else []
        fixed_axes_map: dict[int, tuple[bool, bool, bool]] = {}
        if has_struct and unit is not None and fixed:
            u_fixed = unit.get("fixed_axes")
            u_uids = structure_uids(dict(unit))
            d_uids = structure_uids(dict(display)) if isinstance(display, dict) else []
            if isinstance(u_fixed, (list, tuple)) and len(u_fixed) == len(u_uids) and d_uids:
                uid_mask = {
                    int(u): (bool(r[0]), bool(r[1]), bool(r[2]))
                    for u, r in zip(u_uids, u_fixed)
                    if isinstance(r, (list, tuple)) and len(r) == 3 and any(bool(v) for v in r)
                }
                for di, du in enumerate(d_uids):
                    m = uid_mask.get(int(du))
                    if m is not None:
                        fixed_axes_map[di] = m
        vp.set_edit_layer(frame_visible=show_chip, fixed_indices=fixed, fixed_axes_map=fixed_axes_map)
        self._sync_move_gizmo(has_struct and tool == "move", cell)

        if hasattr(self, "btn_open") and hasattr(self.btn_open, "set_dirty"):
            self.btn_open.set_dirty(bool(doc.dirty) and self._structure_cache is not None)
        self._sync_selection_context_card()
        self._sync_build_operations()
        self._sync_mol_builder_panel()
        self._sync_document_tabs()
        if hasattr(self, "_refresh_pipeline_panel"):
            self._refresh_pipeline_panel()
        if relayout or show_chip or show_pill:
            self._reposition_edit_overlays()

    def _sync_move_gizmo(self, wanted: bool, cell: Any) -> None:
        vp = self.viewport
        scene = getattr(self, "_vp_scene", None)
        sel = self._ordered_selection()
        if not wanted or scene is None or not sel or self.doc.unit_structure is None:
            vp.clear_edit_gizmo()
            return
        positions = np.asarray(scene.positions, dtype=np.float64)
        center = selection_centroid(positions, sel)
        uids = self._uids_for_indices(sel)
        if center is None or not uids:
            vp.clear_edit_gizmo()
            return
        axes, labels, mode = gizmo_axes(self._edit_gizmo_mode, cell)
        lengths = np.linalg.norm(np.asarray(cell, dtype=np.float64), axis=1) if mode == "lattice" else None
        vp.set_edit_gizmo(
            center,
            axes,
            labels,
            preview_indices=display_indices_for_uids(self._structure_cache, uids),
            lattice_lengths=lengths,
        )

    def _sync_selection_context_card(self) -> None:
        card = getattr(self, "selection_context_card", None)
        if card is None:
            return
        sel = self._ordered_selection() if self._structure_cache is not None else []
        if not sel:
            card.set_context(0, "", element="C", all_fixed=False, n_fixed=0)
            return
        syms = self._structure_cache.get("symbols", [])
        formula = compact_formula([str(syms[i]) for i in sel if 0 <= i < len(syms)])
        uids = self._uids_for_indices(sel)
        unit = self.doc.unit_structure
        frozen = set(fixed_uids(unit)) if unit is not None else set()
        n_fixed = sum(1 for u in uids if u in frozen)
        card.set_context(
            len(sel),
            formula,
            element=self.tool_options_pill.element,
            all_fixed=bool(uids) and n_fixed == len(uids),
            n_fixed=n_fixed,
            edit_block=self._edit_block_reason() or ("" if uids else "The selection holds no editable atoms"),
        )

    def _reposition_edit_overlays(self) -> None:
        chip = getattr(self, "editing_chip", None)
        pill = getattr(self, "tool_options_pill", None)
        if chip is None or pill is None:
            return
        s = float(getattr(self, "_ui_scale", 1.0))
        margin = max(10, round(12 * s))
        vw = max(1, self.viewport.width())
        y = margin
        if not chip.isHidden():
            chip.adjustSize()
            chip.move(margin, y)
            chip.raise_()
            y += chip.height() + max(4, round(6 * s))
        if not pill.isHidden():
            hint = pill.sizeHint()
            pw = min(hint.width(), max(120, vw - 2 * margin))
            pill.setGeometry(margin, y, pw, hint.height())
            pill.raise_()
        self._reposition_agent_edit_bar()
        if hasattr(self, "_sync_document_tabs") and len(getattr(self, "_doc_sessions", [])) > 1:
            self._sync_document_tabs()
        # Keep an already-visible status_toast clear when ToolOptionsPill / EditingChip expands or moves
        toast = getattr(self, "status_toast", None)
        if (
            toast is not None
            and not toast.isHidden()
            and not getattr(self, "_repositioning_overlays_guard", False)
            and hasattr(self, "_reposition_canvas_overlays")
        ):
            self._repositioning_overlays_guard = True
            try:
                self._reposition_canvas_overlays()
            finally:
                self._repositioning_overlays_guard = False

    def edit_overlay_rect(self) -> tuple[int, int, int, int] | None:
        """``(x, y, w, h)`` covering visible edit overlays in viewport coordinates, or ``None``."""
        rects = [
            w.geometry()
            for w in (
                getattr(self, "editing_chip", None),
                getattr(self, "tool_options_pill", None),
                getattr(self, "agent_edit_bar", None),
            )
            if w is not None and not w.isHidden()
        ]
        if not rects:
            return None
        x0 = min(r.left() for r in rects)
        y0 = min(r.top() for r in rects)
        x1 = max(r.right() for r in rects)
        y1 = max(r.bottom() for r in rects)
        return x0, y0, x1 - x0 + 1, y1 - y0 + 1

    # -- tool interaction --

    def _on_gizmo_mode_changed(self, mode: str) -> None:
        self._edit_gizmo_mode = "lattice" if mode == "lattice" else "cartesian"
        self._sync_editing_state()

    def focus_build_element_picker(self) -> None:
        """Ctrl+E: switch to Build (when editing is allowed) and focus the element field."""
        if self.viewport.active_tool != "build":
            self.set_active_tool("build")
            if self.viewport.active_tool != "build":
                return
        self.tool_options_pill.focus_element_input()

    def _cancel_edit_interaction(self) -> bool:
        """Esc: abort a gizmo drag, else leave an edit tool for Select. True when something was handled."""
        vp = self.viewport
        if vp.cancel_gizmo_drag():
            self._flash_status("Move cancelled", 1600)
            self._sync_editing_state()
            return True
        if vp.active_tool in EDIT_TOOLS:
            vp.cancel_pending_build_click()
            self.set_active_tool("select")
            return True
        return False

    # -- commits --

    def _commit_edit(
        self,
        kind: str,
        params: dict[str, Any],
        *,
        select_uids: list[int] | None = None,
        select_added: bool = False,
    ) -> EditResult | None:
        """Apply one journal op, refresh everything downstream, and report its diagnostics."""
        reason = self._edit_block_reason()
        if reason:
            self._flash_status(reason, 3200)
            return None
        if hasattr(self, "active_layer_id"):
            self.doc.active_layer = self.active_layer_id()
        try:
            result = self.doc.apply_edit(kind, params)
        except ValueError as exc:
            msg = str(exc)
            ws = getattr(self, "_layer_workspace", None)
            if ws is not None and "is disabled" in msg:
                lid = self.doc.active_layer
                li = ws.index_of_layer_id(lid)
                if li is not None:
                    msg = f"{ws.layers[li].name} is muted (OFF); enable it before applying structure edits"
            self._flash_status(f"Edit not applied: {msg}", 4200)
            return None
        if select_added:
            select_uids = [int(u) for u in result.lineage.get("added_uids") or []]
        self._pending_edit_selection_uids = select_uids
        if getattr(self, "_site_label_overrides", None):
            self._site_label_overrides = {}
        self._note_edit(result.diagnostics, result.op)
        self._refresh_after_edit()
        self._flash_status(self._last_edit_summary, 4600 if self._last_edit_clash else 2800)
        return result

    def _note_edit(self, diag: EditDiagnostics | None, op: EditOp) -> None:
        label = _EDIT_KIND_LABELS.get(op.kind, op.kind)
        if diag is None:
            self._last_edit_summary = label
            self._last_edit_clash = 0
            return
        self._last_edit_clash = len(diag.clash_pairs)
        self._last_edit_summary = diag.summary or label

    def _refresh_after_edit(self, *, from_history: bool = False, record_undo: bool = True) -> None:
        """Re-expand the edited unit structure synchronously and rebuild every view of it.

        Runs the same L2a -> Boundary/Wrap -> L2b chain as a file inspect, then feeds the result
        through ``_on_inspect_done`` (in-place path: uid remap of selection and per-atom state,
        camera kept). ``from_history`` / ``record_undo=False`` skip recording a new undo snapshot.
        """
        doc = self.doc
        unit = doc.unit_structure
        if self._structure_cache is None or unit is None:
            return
        path = extract_input_path(self.entry_input.text())
        rep, bnd = self._current_boundary_and_replicate()
        unwrap = bool(hasattr(self, "chk_unwrap") and self.chk_unwrap.isChecked())
        wrap = bool(self.chk_wrap.isChecked()) and not unwrap
        off_layers = frozenset(doc.disabled_layers)
        steps = pipeline_from_dicts(pipeline_to_dicts(doc.pipeline)) if doc.has_active_pipeline else []
        frames, diag = evaluate_pipeline_frames(
            [unit],
            steps,
            replicate=rep,
            boundary=bnd,
            wrap=wrap,
            unwrap=unwrap,
            bond_rules=doc.bond_rules,
            disabled_layers=off_layers,
        )
        self._inspect_seq += 1
        seq = self._inspect_seq
        if not hasattr(self, "_pipeline_diag_lock"):
            self._pipeline_diag_lock = threading.Lock()
        if not hasattr(self, "_pipeline_diag_by_seq"):
            self._pipeline_diag_by_seq = {}
        with self._pipeline_diag_lock:
            self._pipeline_diag_by_seq[seq] = diag
        if not from_history:
            self._skip_history_clear_on_next_inspect = False
        self._edit_refresh_active = True
        self._edit_refresh_suppress_undo = not bool(record_undo)
        self._edit_refresh_suppress_preview = bool(from_history or not record_undo)
        try:
            self._on_inspect_done(seq, path, self._inspect_summary(Path(path).name, frames), frames, "")
        finally:
            self._edit_refresh_active = False
            self._edit_refresh_suppress_undo = False
            self._edit_refresh_suppress_preview = False
            self._pending_edit_selection_uids = None
        self._sync_editing_state()

    # -- unified undo --

    def _reconcile_edit_cursor(self, cursor: Any, ops: Any = None) -> bool:
        """Bring the Document's edit journal to the one stored in an undo snapshot.

        ``cursor`` is ``[journal length, last op id]``; ``ops`` the snapshot's journal as dicts. The
        Document's own edit stack is walked first (no structure copies); when the snapshot's ops are no
        longer on it (e.g. a chip "Undo Last Edit" followed by a new edit dropped the redo branch), the
        stored journal is replayed on the base unit. Returns True when the unit structure changed.
        """
        if not isinstance(cursor, (list, tuple)) or not cursor:
            return False
        try:
            target = max(0, int(cursor[0]))
        except (TypeError, ValueError):
            return False
        tail = str(cursor[1]) if len(cursor) > 1 else ""
        target_ids: list[str] | None = None
        if isinstance(ops, list) and len(ops) == target:
            target_ids = [str(o.get("id", "")) if isinstance(o, dict) else "" for o in ops]
        doc = self.doc

        def ids() -> list[str]:
            return [op.id for op in doc.edit_journal]

        def on_path() -> bool:
            cur = ids()
            if len(cur) > target:
                return False
            if target_ids is not None:
                return cur == target_ids[: len(cur)]
            return len(cur) < target or (cur[-1] if cur else "") == tail

        before = ids()
        before_dicts = [op.to_dict() for op in doc.edit_journal]
        changed: list[str] = []
        while doc.edit_journal and not on_path():
            op = doc.undo_edit()
            if op is None:
                break
            changed.append(_EDIT_KIND_LABELS.get(op.kind, op.kind))
        while len(doc.edit_journal) < target:
            op = doc.redo_edit()
            if op is None:
                break
            if target_ids is not None and op.id != target_ids[len(doc.edit_journal) - 1]:
                doc.undo_edit()  # a different branch: replay below instead
                break
            changed.append(_EDIT_KIND_LABELS.get(op.kind, op.kind))
        cur_dicts = [op.to_dict() for op in doc.edit_journal]
        if isinstance(ops, list) and cur_dicts != ops and doc.base_unit_structure is not None:
            try:
                doc.set_edit_journal(ops, strict=False)
                changed.append("journal replay")
            except ValueError as exc:
                self._flash_status(f"Could not restore that structure edit: {exc}", 4200)
        if [op.to_dict() for op in doc.edit_journal] == before_dicts:
            return False
        self._edit_history_note = ", ".join(changed[:3]) + (f" +{len(changed) - 3}" if len(changed) > 3 else "")
        self._last_edit_summary = f"Undo/redo · {self._edit_history_note}"
        self._last_edit_clash = 0
        return True

    def _undo_last_edit(self) -> None:
        """Chip menu: revert the latest edit as a new step on the main timeline (Ctrl+Z brings it back)."""
        op = self.doc.undo_edit()
        if op is None:
            if self.doc.edit_journal and self.doc.base_unit_structure is not None:
                op = self.doc.edit_journal[-1]
                try:
                    self.doc.set_edit_journal(self.doc.edit_journal[:-1], strict=False)
                except ValueError as exc:
                    self._flash_status(f"Could not revert edit: {exc}", 3600)
                    return
            else:
                self._flash_status("No structure edit to undo")
                return
        self._last_edit_summary = f"Reverted {_EDIT_KIND_LABELS.get(op.kind, op.kind)}"
        self._last_edit_clash = 0
        self._refresh_after_edit()
        self._flash_status(f"{self._last_edit_summary} (Ctrl+Z to restore)")

    def _revert_all_edits(self) -> None:
        """Chip menu: return to the loaded structure; undoable while the edit stack holds every op."""
        doc = self.doc
        n = len(doc.edit_journal)
        if n == 0:
            return
        while doc.edit_journal and doc.undo_edit() is not None:
            pass
        undoable = not doc.edit_journal
        if not undoable:
            doc.clear_edit_journal()  # older ops fell off the bounded edit stack
        self._last_edit_summary = f"Reverted {n} edit(s)"
        self._last_edit_clash = 0
        self._refresh_after_edit()
        self._flash_status(self._last_edit_summary + (" (Ctrl+Z to restore)" if undoable else ""), 3200)

    # -- Move --

    def _on_gizmo_drag_started(self) -> None:
        self._bump_preview_seq()  # drop any Cycles preview still in flight for the pre-drag geometry
        if hasattr(self, "atom_popover"):
            self.atom_popover.hide()

    def _on_gizmo_drag_aborted(self) -> None:
        # The drag cleared the Cycles preview; nothing was committed, so bring it back for the same geometry
        self._sync_editing_state()
        if hasattr(self, "_request_blender_preview"):
            self._request_blender_preview()

    def _on_gizmo_drag_finished(self, delta: Any) -> None:
        uids = self._selected_unit_uids()
        if not uids:
            return
        vec = np.asarray(delta, dtype=np.float64).reshape(3)
        self._commit_edit("translate_atoms", translate_edit_params(uids, vec.tolist()))

    def _on_move_requested(self, values: Any) -> None:
        uids = self._selected_unit_uids()
        if not uids:
            self._flash_status("Select atoms to move")
            return
        vals = [float(v) for v in values]
        if all(abs(v) < 1e-12 for v in vals):
            self._flash_status("Set a non-zero offset to move")
            return
        cell = structure_cell(self.doc.unit_structure)
        lattice = self._edit_gizmo_mode == "lattice" and cell is not None
        self._commit_edit("translate_atoms", translate_edit_params(uids, vals, lattice=lattice, cell=cell))

    def _on_rotate_requested(self, axis: str, angle_deg: float) -> None:
        uids = self._selected_unit_uids()
        if len(uids) < 2:
            self._flash_status("Select at least 2 atoms to rotate")
            return
        if abs(float(angle_deg)) < 1e-9:
            self._flash_status("Set a non-zero angle to rotate")
            return
        self._commit_edit("rotate_atoms", rotate_edit_params(uids, axis, angle_deg))

    # -- Build --

    def _on_build_clicked(self, idx: int, x: float, y: float) -> None:
        action = self.tool_options_pill.action
        element = self.tool_options_pill.element
        if idx < 0:
            if action == "add":
                self._build_add_in_space(x, y, element)
            elif self._selected_atoms:
                self._clear_selection()
                self._record_history_snapshot()
            return
        if action == "add":
            self._build_add_on_atom(idx, element)
        elif action == "substitute":
            self._substitute_indices([idx], element)
        elif action == "fix":
            self._toggle_fixed_indices([idx])
        elif action == "delete":
            self._delete_indices([idx])

    def _on_build_double_clicked(self, idx: int) -> None:
        self._substitute_indices([idx], self.tool_options_pill.element)

    def _build_add_on_atom(self, idx: int, element: str) -> EditResult | None:
        reason = self._edit_block_reason()
        if reason:
            self._flash_status(reason, 3200)
            return None
        unit = self.doc.unit_structure
        scene = getattr(self, "_vp_scene", None)
        uids = self._uids_for_indices([idx])
        if unit is None or scene is None or not uids:
            return None  # boundary ghost or out-of-range pick: nothing to bond to
        # Place in the unit cell, where periodic neighbours count through minimum images
        target = structure_uids(dict(unit)).index(uids[0])
        positions = np.asarray(unit.get("positions", []), dtype=np.float64).reshape(-1, 3)
        symbols = [str(s) for s in unit.get("symbols", [])]
        back = quat_to_axes(scene.quat)[2]
        try:
            unit_pos = placement_on_atom(positions, symbols, target, element, back, cell=structure_cell(unit))
        except ValueError as exc:
            self._flash_status(f"Cannot place {element}: {exc}", 3600)
            return None
        params = {"element": element, "position": [float(v) for v in unit_pos], "fractional": False}
        return self._commit_edit("add_atom", params, select_added=True)

    def _viewport_plane_point(self, x: float, y: float, plane_point: Any) -> np.ndarray | None:
        """World point under widget pixel ``(x, y)`` on the view-parallel plane through ``plane_point``."""
        vp = self.viewport
        scene = getattr(self, "_vp_scene", None)
        rect = vp.frame_rect()
        if scene is None or rect is None:
            return None
        fx0, fy0, fw, fh = rect
        right, up, back = quat_to_axes(scene.quat)
        sx, sy = float(x) - fx0, float(y) - fy0
        if str(scene.camera_type).upper() == "PERSP":
            cam_pos, focal_px = scene.get_persp_camera_params(fw, fh, vp.res_w, vp.res_h)
            return unproject_persp(
                sx, sy, fw, fh, cam_pos=cam_pos, right=right, up=up, back=back, focal_px=focal_px, plane_point=plane_point
            )
        ppa = scene.ortho_px_per_a(fw, fh, vp.res_w, vp.res_h)
        return unproject_ortho(
            sx, sy, fw, fh, target=scene.target, right=right, up=up, back=back, px_per_a=ppa, plane_point=plane_point
        )

    def _build_add_in_space(self, x: float, y: float, element: str) -> EditResult | None:
        reason = self._edit_block_reason()
        if reason:
            self._flash_status(reason, 3200)
            return None
        display = self._structure_cache
        unit = self.doc.unit_structure
        scene = getattr(self, "_vp_scene", None)
        if display is None or unit is None or scene is None:
            return None
        positions = np.asarray(display.get("positions", []), dtype=np.float64).reshape(-1, 3)
        if not len(positions):
            self._flash_status("Add atoms next to an existing atom")
            return None
        sel = self._ordered_selection()
        plane = selection_centroid(positions, sel) if sel else np.asarray(scene.target, dtype=np.float64)
        point = self._viewport_plane_point(x, y, plane)
        if point is None:
            self._flash_status("That point is behind the camera")
            return None
        ref = sel[0] if sel else nearest_atom_index(positions, point)
        try:
            unit_pos = unit_point_from_display(point, display, unit, int(ref))
        except ValueError as exc:
            self._flash_status(f"Cannot place {element}: {exc}", 3600)
            return None
        params = {"element": element, "position": [float(v) for v in unit_pos], "fractional": False}
        return self._commit_edit("add_atom", params, select_added=True)

    # -- selection edits (Build actions, context card, Del) --

    def _substitute_indices(self, indices: list[int], element: str) -> EditResult | None:
        uids = self._uids_for_indices(indices)
        if not uids:
            return None
        unit = self.doc.unit_structure
        lookup = dict(zip(structure_uids(dict(unit)), unit.get("symbols", []))) if unit is not None else {}
        if all(str(lookup.get(u, "")) == element for u in uids):
            self._flash_status(f"Already {element}")
            return None
        return self._commit_edit("substitute_element", {"uids": uids, "element": element})

    def _substitute_selected(self, element: str | None = None) -> EditResult | None:
        sel = self._ordered_selection()
        if not sel:
            self._flash_status("Select atoms to substitute")
            return None
        return self._substitute_indices(sel, element or self.tool_options_pill.element)

    def _toggle_fixed_indices(self, indices: list[int]) -> EditResult | None:
        reason = self._edit_block_reason()
        if reason:
            self._flash_status(reason, 3200)
            return None
        uids = self._uids_for_indices(indices)
        unit = self.doc.unit_structure
        if not uids or unit is None:
            return None
        frozen = set(fixed_uids(unit))
        if all(u in frozen for u in uids):
            return self._commit_edit("set_fixed_atoms", {"uids": uids, "mode": "clear"})
        return self._commit_edit("set_fixed_atoms", {"uids": uids, "fixed": [True, True, True], "mode": "set"})

    def _toggle_fixed_selected(self) -> EditResult | None:
        sel = self._ordered_selection()
        if not sel:
            self._flash_status("Select atoms to fix or unfix")
            return None
        return self._toggle_fixed_indices(sel)

    def _delete_indices(self, indices: list[int]) -> EditResult | None:
        reason = self._edit_block_reason()
        if reason:
            self._flash_status(reason, 3200)
            return None
        uids = self._uids_for_indices(indices)
        unit = self.doc.unit_structure
        if not uids or unit is None:
            return None
        if len(uids) >= len(unit.get("symbols", []) or []):
            self._flash_status("Keep at least one atom; deleting every atom is not supported")
            return None
        return self._commit_edit("delete_atoms", {"uids": uids})

    def _delete_selected_atoms(self) -> EditResult | None:
        sel = self._ordered_selection()
        if not sel:
            self._flash_status("Select atoms to delete")
            return None
        return self._delete_indices(sel)

    # -- Build Operations (Structure lens) --

    def _build_operations_panel(self) -> BuildOperationsPanel:
        panel = BuildOperationsPanel()
        self._slab_external_bulk: tuple[dict[str, Any], str] | None = None
        self._slab_active_doc_stamp: tuple[Any, int, str, str] | None = None
        panel.supercell_requested.connect(lambda p: self._commit_edit("make_supercell", dict(p)))
        panel.vacuum_requested.connect(lambda p: self._commit_edit("add_vacuum", dict(p)))
        panel.transform_requested.connect(lambda p: self._commit_edit("transform_cell", dict(p)))
        panel.cleave_requested.connect(lambda p: self._commit_edit("cleave_surface", dict(p)))
        panel.element_slab_requested.connect(lambda p: self.build_element_slab_to_new_tab(dict(p)))
        panel.bulk_cleave_requested.connect(lambda p: self.cleave_custom_bulk_to_new_tab(dict(p)))
        panel.bulk_analyze_active_requested.connect(lambda: self.analyze_bulk_for_slab())
        panel.bulk_browse_requested.connect(self.browse_bulk_for_slab)
        panel.bulk_custom_hkl_requested.connect(lambda hkl: self._on_bulk_custom_hkl(hkl))
        panel.slab_preview_requested.connect(self._on_slab_preview_requested)
        panel.fix_selected_requested.connect(lambda: self._set_selected_fixed(True))
        panel.unfix_selected_requested.connect(lambda: self._set_selected_fixed(False))
        panel.fix_bottom_requested.connect(self._fix_bottom_layers)
        panel.fix_z_band_requested.connect(self._fix_z_band)
        panel.clear_fixed_requested.connect(self._clear_all_fixed)
        panel.show_fixed_markers_toggled.connect(lambda on: self.viewport.set_show_fixed_markers(bool(on)))
        panel.export_script_requested.connect(self._on_export_edit_script)
        self.build_operations_panel = panel
        return panel

    def _current_slab_doc_stamp(self) -> tuple[Any, int, str, str] | None:
        if self._structure_cache is None:
            return None
        doc = self.doc
        tail = doc.edit_journal[-1].id if doc.edit_journal else ""
        return (weakref.ref(doc), len(doc.edit_journal), tail, str(getattr(self, "_edit_base_path", "")))

    @staticmethod
    def _same_slab_doc_stamp(
        a: tuple[Any, int, str, str] | None, b: tuple[Any, int, str, str] | None
    ) -> bool:
        if a is None or b is None:
            return a is b
        ref_a, len_a, tail_a, path_a = a
        ref_b, len_b, tail_b, path_b = b
        return ref_a() is not None and ref_a() is ref_b() and len_a == len_b and tail_a == tail_b and path_a == path_b

    def _sync_build_operations(self) -> None:
        panel = getattr(self, "build_operations_panel", None)
        if panel is None:
            return
        doc = self.doc
        unit = doc.unit_structure if self._structure_cache is not None else None
        reason = self._edit_block_reason()
        cur_stamp = self._current_slab_doc_stamp()
        if not self._same_slab_doc_stamp(cur_stamp, getattr(self, "_slab_active_doc_stamp", None)):
            self._slab_active_doc_stamp = cur_stamp
            if getattr(self, "_slab_external_bulk", None) is None:
                panel.slab_builder.set_bulk_analysis(None)
        panel.set_state(
            block_reason=reason,
            n_fixed=len(fixed_uids(unit)) if unit is not None else 0,
            n_selected=len(self._selected_unit_uids()) if not reason else 0,
            has_journal=bool(self._active_exportable_edit_ops()),
            has_cell=structure_cell(unit) is not None,
        )
        if unit is not None and unit.get("positions"):
            zs = np.asarray(unit["positions"], dtype=np.float64).reshape(-1, 3)[:, 2]
            if len(zs):
                panel.set_z_bounds(float(zs.min()), float(zs.max()))
        self._sync_edit_script_action()
        section = getattr(self, "sec_build_ops", None)
        if section is not None:
            n_ops = len(doc.edit_journal)
            section.set_active_badge(f"{n_ops} op{'' if n_ops == 1 else 's'}" if n_ops else "")

    # -- Slab Builder (Element Slab + Custom Bulk / Oxide) --

    def reveal_slab_builder(self, *, mode: str | None = None) -> None:
        """Reveal the Build tab and expand the Slab Builder section."""
        panel = getattr(self, "build_operations_panel", None)
        sec = getattr(panel, "sec_slab_builder", None) if panel is not None else getattr(self, "sec_build_ops", None)
        if hasattr(self, "reveal_module"):
            self.reveal_module("slab_builder", section=sec)
        if panel is not None:
            if hasattr(panel, "sec_slab_builder"):
                panel.sec_slab_builder.set_expanded(True, animate=False)
            if mode is not None:
                panel.slab_builder.set_mode(mode)
            elif getattr(self, "_structure_cache", None) is None:
                panel.slab_builder.set_mode("element")
            panel.slab_builder._schedule_preview()

    @staticmethod
    def _slab_slug(raw: str) -> str:
        clean = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in str(raw))
        clean = "_".join(part for part in clean.split("_") if part)
        return clean[:64] or "slab"

    def _open_derived_slab_tab(self, slug: str, structure: dict[str, Any], summary: str) -> Path | None:
        """Write a generated slab as VASP POSCAR (preserving Selective dynamics) and open it in a tab."""
        import contextlib
        from atmos_studio.convert import export_structure_file
        from .document_tabs import MAX_OPEN_DOCS

        if len(getattr(self, "_doc_sessions", [])) >= MAX_OPEN_DOCS and getattr(self, "_structure_cache", None) is not None:
            self._flash_status(f"Up to {MAX_OPEN_DOCS} documents can be open; close one to open a new slab tab", 4200)
            return None
        out_dir = Path(getattr(self, "_derived_structure_dir", None) or (Path.home() / ".atmos" / "derived")).expanduser()
        safe = self._slab_slug(slug)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{safe}.vasp"
            k = 2
            while path.exists():
                path = out_dir / f"{safe}_{k}.vasp"
                k += 1
            export_structure_file(path, structure, scope="unit", fmt="vasp")
        except (OSError, ValueError) as exc:
            self._flash_status(f"Could not write slab: {exc}", 4600)
            return None
        if not self.open_in_new_tab(path):
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
            return None
        self._flash_status(f"Built slab · {summary}", 4200)
        return path

    def _open_merged_layers_tab(self) -> Path | None:
        """Bake the active L1 layer stack into a standalone derived file and open it in a new tab."""
        import contextlib
        from atmos_studio.convert import export_structure_file
        from atmos_studio.core.edit_journal import compact_formula
        from .document_tabs import MAX_OPEN_DOCS

        doc = self.doc
        unit = doc.unit_structure
        if not doc.edit_journal or unit is None:
            return None
        if len(getattr(self, "_doc_sessions", [])) >= MAX_OPEN_DOCS and getattr(self, "_structure_cache", None) is not None:
            self._flash_status(f"Up to {MAX_OPEN_DOCS} documents can be open; close one to merge into a new tab", 4200)
            return None
        out_dir = Path(getattr(self, "_derived_structure_dir", None) or (Path.home() / ".atmos" / "derived")).expanduser()
        src = self._edit_script_source_path()
        stem = src.stem if src is not None else (compact_formula(unit.get("symbols") or []) or "merged")
        safe = self._slab_slug(f"{stem}_merged")
        has_cell = bool(unit.get("has_cell") and unit.get("cell") is not None)
        fmt, ext = ("vasp", ".vasp") if has_cell else ("extxyz", ".extxyz")
        n_active = len(self._active_exportable_edit_ops())
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{safe}{ext}"
            k = 2
            while path.exists():
                path = out_dir / f"{safe}_{k}{ext}"
                k += 1
            export_structure_file(path, unit, scope="unit", fmt=fmt)
        except (OSError, ValueError) as exc:
            self._flash_status(f"Could not write merged structure: {exc}", 4600)
            return None
        if not self.open_in_new_tab(path):
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
            return None
        self._flash_status(
            f"Merged {n_active} active edit{'s' if n_active != 1 else ''} into new tab ({path.name})",
            3600,
        )
        return path

    @staticmethod
    def _element_slab_kwargs(params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return str(params.get("element", "Pt")), {
            "hkl": tuple(int(v) for v in params.get("hkl", (1, 1, 1))),
            "a": params.get("a"),
            "c": params.get("c"),
            "nx": params.get("nx"),
            "ny": params.get("ny"),
            "min_size": params.get("min_size"),
            "layers": int(params.get("layers", 4)),
            "vacuum": float(params.get("vacuum", 12.0)),
            "orthogonal": bool(params.get("orthogonal", False)),
            "fix_bottom_layers": int(params.get("fix_bottom_layers", 0)),
        }

    @staticmethod
    def _bulk_cleave_kwargs(params: dict[str, Any]) -> dict[str, Any]:
        return {
            "hkl": tuple(int(v) for v in params.get("hkl", (1, 1, 1))),
            "layers": int(params.get("layers", 4)),
            "nx": params.get("nx"),
            "ny": params.get("ny"),
            "min_size": params.get("min_size"),
            "vacuum": float(params.get("vacuum", 10.0)),
            "termination_index": int(params.get("termination_index", 0)),
            "fix_bottom_layers": int(params.get("fix_bottom_layers", 0)),
        }

    def build_element_slab_to_new_tab(self, params: dict[str, Any]) -> Path | None:
        """Build a standard element slab with custom lattice constant / facet / size and open it."""
        from atmos_studio.core.slab_builder import build_element_slab

        elem, kw = self._element_slab_kwargs(params)
        try:
            struct, preview = build_element_slab(elem, **kw)
        except ValueError as exc:
            self._flash_status(f"Slab build failed: {exc}", 4600)
            return None
        hkl_tag = "".join(str(v) if v >= 0 else f"m{-v}" for v in preview.hkl)
        slug = f"{elem}_{hkl_tag}_{preview.nx}x{preview.ny}_{preview.layers}L"
        return self._open_derived_slab_tab(slug, struct, preview.summary)

    def _active_slab_bulk(self, *, use_external: bool = False) -> tuple[dict[str, Any] | None, str]:
        ext = getattr(self, "_slab_external_bulk", None)
        if use_external and ext is not None:
            return ext[0], ext[1]
        if self._structure_cache is None or self._edit_block_reason():
            return (ext[0], ext[1]) if ext is not None else (None, "")
        unit = self.doc.unit_structure
        if unit is None or structure_cell(unit) is None:
            return None, ""
        raw = extract_input_path(self.entry_input.text())
        return unit, (Path(raw).name if raw else "Active")

    def analyze_bulk_for_slab(self, path: str | Path | None = None):
        """Analyze active crystal or an external bulk/oxide file for BFDH facets & surface terminations."""
        from atmos_studio.core.slab_builder import analyze_bulk_facets

        panel = getattr(self, "build_operations_panel", None)
        min_size = float(panel.slab_builder.spin_bulk_min_size.value()) if panel is not None else 10.0
        external = path is not None
        if external:
            from atmos_studio.convert import atoms_to_neutral_dict, read_structure

            p = Path(path).expanduser()
            try:
                atoms = read_structure(p)
                bulk_struct = atoms_to_neutral_dict(atoms, wrap=False)
            except (OSError, ValueError, RuntimeError) as exc:
                self._flash_status(f"Could not read bulk file: {exc}", 4600)
                return None
            if structure_cell(bulk_struct) is None:
                self._flash_status("Selected file has no 3D periodic cell", 4200)
                return None
            source_label = p.name
        else:
            bulk_struct, source_label = self._active_slab_bulk(use_external=False)
            if bulk_struct is None:
                self._flash_status("Load a periodic crystal to analyze cleavage planes", 3600)
                return None
        try:
            res = analyze_bulk_facets(bulk_struct, max_index=1, min_size=min_size)
        except ValueError as exc:
            self._flash_status(f"Bulk analysis failed: {exc}", 4600)
            return None
        if external:
            self._slab_external_bulk = (bulk_struct, source_label)
        else:
            self._slab_external_bulk = None
            self._slab_active_doc_stamp = self._current_slab_doc_stamp()
        if panel is not None:
            panel.slab_builder.set_mode("bulk")
            panel.slab_builder.set_bulk_analysis(res, source_label=source_label, external=external)
        self._flash_status(
            f"Analyzed {res.formula} ({res.spacegroup_symbol} #{res.spacegroup_number}) · {len(res.facets)} facets",
            3600,
        )
        return res

    def browse_bulk_for_slab(self):
        """Open a file dialog to load a custom bulk/oxide crystal (.cif, POSCAR, etc.) for slab analysis."""
        path, _ = _win_attr("QFileDialog", QFileDialog).getOpenFileName(
            self,
            "Select Bulk Crystal / Oxide for Slab Analysis",
            "",
            "Crystal structures (*.cif *.vasp *.poscar *.contcar *.xyz *.extxyz *.xsf POSCAR CONTCAR);;All files (*.*)",
        )
        if not path:
            return None
        return self.analyze_bulk_for_slab(path)

    def _on_bulk_custom_hkl(self, hkl: Any) -> None:
        from atmos_studio.core.slab_builder import analyze_surface_terminations

        panel = getattr(self, "build_operations_panel", None)
        if panel is None:
            return
        use_ext = bool(panel.slab_builder._bulk_external_active)
        bulk, _ = self._active_slab_bulk(use_external=use_ext)
        if bulk is None:
            return
        try:
            terms = analyze_surface_terminations(bulk, tuple(int(v) for v in hkl))
        except ValueError:
            terms = ()
        panel.slab_builder.set_bulk_terminations(terms)

    def cleave_custom_bulk_to_new_tab(self, params: dict[str, Any]) -> Path | None:
        """Cleave active or external bulk/oxide with chosen termination, lateral size & bottom-layer fixing."""
        from atmos_studio.core.slab_builder import cleave_custom_bulk_slab

        use_ext = bool(params.get("use_external_bulk", False))
        bulk, source_label = self._active_slab_bulk(use_external=use_ext)
        if bulk is None:
            self._flash_status("Load or browse a periodic bulk crystal to cleave", 3600)
            return None
        try:
            struct, preview = cleave_custom_bulk_slab(bulk, **self._bulk_cleave_kwargs(params))
        except ValueError as exc:
            self._flash_status(f"Cleave failed: {exc}", 4600)
            return None
        stem = Path(source_label).stem if source_label else "bulk"
        hkl_tag = "".join(str(v) if v >= 0 else f"m{-v}" for v in preview.hkl)
        slug = f"{stem}_{hkl_tag}_{preview.nx}x{preview.ny}_{preview.layers}L"
        return self._open_derived_slab_tab(slug, struct, preview.summary)

    def _on_slab_preview_requested(self, mode: str, params: dict[str, Any]) -> None:
        from atmos_studio.core.slab_builder import build_element_slab, cleave_custom_bulk_slab

        panel = getattr(self, "build_operations_panel", None)
        if panel is None:
            return
        if mode == "element":
            elem, kw = self._element_slab_kwargs(params)
            try:
                _, preview = build_element_slab(elem, **kw)
            except ValueError as exc:
                panel.slab_builder.set_preview(None, error=str(exc))
                return
            panel.slab_builder.set_preview(preview)
            return

        bulk, _ = self._active_slab_bulk(use_external=bool(params.get("use_external_bulk", False)))
        if bulk is None:
            panel.slab_builder.set_preview(None)
            return
        try:
            _, preview = cleave_custom_bulk_slab(bulk, **self._bulk_cleave_kwargs(params))
        except ValueError as exc:
            panel.slab_builder.set_preview(None, error=str(exc))
            return
        panel.slab_builder.set_preview(preview)

    def _set_selected_fixed(self, fixed: bool) -> EditResult | None:
        uids = self._selected_unit_uids()
        if not uids:
            self._flash_status("Select atoms to fix" if fixed else "Select atoms to unfix")
            return None
        if fixed:
            panel = getattr(self, "build_operations_panel", None)
            mask = panel.fixed_axes_mask() if panel is not None and hasattr(panel, "fixed_axes_mask") else [True, True, True]
            if any(mask):
                return self._commit_edit("set_fixed_atoms", {"uids": uids, "fixed": list(mask), "mode": "set"})
            return self._commit_edit("set_fixed_atoms", {"uids": uids, "mode": "clear"})
        return self._commit_edit("set_fixed_atoms", {"uids": uids, "mode": "clear"})

    def _fix_z_band(self, z_cut: float) -> EditResult | None:
        reason = self._edit_block_reason()
        if reason:
            self._flash_status(reason, 3200)
            return None
        unit = self.doc.unit_structure
        if unit is None:
            return None
        pos = np.asarray(unit.get("positions", []), dtype=np.float64).reshape(-1, 3)
        uids = structure_uids(dict(unit))
        selected = [int(uids[i]) for i in range(min(len(pos), len(uids))) if float(pos[i, 2]) <= float(z_cut) + 1e-9]
        if not selected:
            self._flash_status(f"No atoms with z <= {float(z_cut):.2f} Å")
            return None
        return self._commit_edit("set_fixed_atoms", {"uids": selected, "fixed": [True, True, True], "mode": "set"})

    def _fix_bottom_layers(self, n_layers: int) -> EditResult | None:
        reason = self._edit_block_reason()
        if reason:
            self._flash_status(reason, 3200)
            return None
        unit = self.doc.unit_structure
        try:
            uids = bottom_layer_uids(unit, int(n_layers))
        except ValueError as exc:
            self._flash_status(f"Cannot pick bottom layers: {exc}", 3600)
            return None
        if not uids:
            self._flash_status("No atoms to fix")
            return None
        return self._commit_edit("set_fixed_atoms", {"uids": uids, "fixed": [True, True, True], "mode": "set"})

    def _clear_all_fixed(self) -> EditResult | None:
        unit = self.doc.unit_structure
        if unit is None or not fixed_uids(unit):
            self._flash_status("No fixed atoms")
            return None
        return self._commit_edit("set_fixed_atoms", {"uids": [], "mode": "clear"})

    # -- ASE script export --

    def _edit_script_source_path(self) -> Path | None:
        """Absolute L0 source file the journal replays on (``None`` when nothing is loaded)."""
        raw = str(getattr(self, "_edit_base_path", "") or "")
        return Path(raw).expanduser().resolve() if raw else None

    def _active_exportable_edit_ops(self) -> list[Any]:
        diags = getattr(self.doc, "edit_diagnostics", {}) or {}
        off_layers = getattr(self.doc, "disabled_layers", set()) or set()
        return [
            op
            for op in self.doc.edit_journal
            if op.enabled and op.layer not in off_layers and not str(diags.get(op.id, "")).startswith("error:")
        ]

    def _sync_edit_script_action(self) -> None:
        act = getattr(self, "_act_export_edit_script", None)
        if act is None:
            return
        has_ops = bool(self._active_exportable_edit_ops())
        act.setEnabled(has_ops)
        act.setToolTip("Write the active edit layers as a runnable ASE script" if has_ops else NO_EDITS_TIP)

    def export_edit_script(self, out_path: str | Path) -> Path:
        """Write the active edit layers as a standalone ASE script that rebuilds the edited structure."""
        active_ops = self._active_exportable_edit_ops()
        if not active_ops:
            raise ValueError(NO_EDITS_TIP)
        source = self._edit_script_source_path()
        out = Path(out_path).expanduser()
        if out.suffix.lower() != ".py":
            out = out.with_name(out.name + ".py")
        structure_out = out.with_name(f"{out.stem}_prepared.vasp")
        text = export_journal_as_ase_script(
            self.doc.edit_journal,
            source_path=str(source) if source is not None else "input.vasp",
            output_path=str(structure_out),
            diagnostics=self.doc.edit_diagnostics,
            disabled_layers=self.doc.disabled_layers,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        self._last_export_dir = str(out.parent)
        self._flash_status(f"Exported {out.name} ({len(active_ops)} edit{'s' if len(active_ops) != 1 else ''})", 3200)
        return out

    def _on_export_edit_script(self) -> Path | None:
        if not self._active_exportable_edit_ops():
            self._flash_status(NO_EDITS_TIP, 2800)
            return None
        source = self._edit_script_source_path()
        stem = source.stem if source is not None else "structure"
        last_dir = str(getattr(self, "_last_export_dir", "") or "")
        base = Path(last_dir) if last_dir and Path(last_dir).is_dir() else (source.parent if source is not None else Path.home())
        path, _ = _win_attr("QFileDialog", QFileDialog).getSaveFileName(
            self, "Export Edit Journal as ASE Script", str(base / f"{stem}_edits.py"), "Python scripts (*.py)"
        )
        if not path:
            return None
        try:
            return self.export_edit_script(path)
        except (ValueError, OSError) as exc:
            self._flash_status(f"Script export failed: {exc}", 4200)
            return None
