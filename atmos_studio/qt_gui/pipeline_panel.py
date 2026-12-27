"""Pipeline Stack for the Analyze lens: build, reorder, toggle and delete compute/select/slice steps.

The panel never edits the :class:`~atmos_studio.core.document.Document` itself. Every edit goes
through the ``dispatch(action, **kwargs)`` callable it is given (``MainWindow.apply_pipeline_action``
in the app), so one edit is one undo step and invalid steps are rejected before anything changes.
The owner calls :meth:`PipelineStackPanel.refresh` with the current steps and per-step diagnostics
after each edit and after each re-evaluation.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from atmos_studio.core.edit_journal import EditOp
from atmos_studio.core.pipeline import SLICE_AXES, STEP_STAGES, PipelineStep
from atmos_studio.qt_gui.widgets import SectionHeader, StyledComboBox, StyledDoubleSpinBox

STAGE_LABELS: dict[str, str] = {"l1": "Edit", "l2a": "Physics", "l2b": "View"}
STAGE_TOOLTIPS: dict[str, str] = {
    "l1": "Structure Edit layer (L1): non-destructively replayed on the Base Structure; toggle ON/OFF or Merge",
    "l2a": "Physics stage (L2a): evaluated on the unit cell before Boundary, Wrap and Unwrap",
    "l2b": "View stage (L2b): evaluated on the displayed atoms after Boundary, Wrap and Unwrap",
}
KIND_LABELS: dict[str, str] = {"compute": "Compute", "select": "Select", "slice": "Slice"}
SLICE_MODE_LABELS: tuple[tuple[str, str], ...] = (
    ("cart", "Cartesian axis"),
    ("hkl", "Miller plane (hkl)"),
    ("normal", "Plane normal"),
)

_ZERO_MATCH_RE = re.compile(r"^@\w+: 0 atoms$|^kept 0 of |: 0/\d+ finite")


def diagnostic_severity(text: str | None) -> str:
    """``"error"``, ``"warn"`` (nothing matched / kept / finite), ``"off"``, ``"ok"`` or ``"pending"``."""
    msg = str(text or "").strip()
    if not msg:
        return "pending"
    if msg.startswith("error:"):
        return "error"
    if msg == "disabled":
        return "off"
    if _ZERO_MATCH_RE.search(msg):
        return "warn"
    return "ok"


def _fmt(value: Any) -> str:
    return f"{float(value):g}"


def step_summary(step: PipelineStep) -> str:
    """One-line description of a step, e.g. ``z_rel = z - min(z)`` or ``z = 12.5 ± 2 Å``."""
    p = step.params
    if step.kind == "compute":
        return f"{p['name']} = {p['expr']}"
    if step.kind == "select":
        return f"@{p['name']} = {p['expr']}"
    mode = str(p.get("mode", ""))
    thick = p.get("thickness")
    half = f" ± {_fmt(float(thick) / 2.0)} Å" if thick is not None else ""
    if mode == "cart":
        center = "middle" if p.get("center") is None else f"{_fmt(p['center'])} Å"
        text = f"{p['axis']} = {center}{half}"
    elif mode == "hkl":
        hkl = " ".join(str(int(round(float(v)))) for v in p["hkl"])
        if p.get("offset_d") is not None:
            offset = f", offset {_fmt(p['offset_d'])} d"
        elif p.get("offset") is not None:
            offset = f", offset {_fmt(p['offset'])} Å"
        else:
            offset = ""
        text = f"({hkl}) plane{offset}{half if thick is not None else ', one d-spacing'}"
    else:
        normal = ", ".join(_fmt(v) for v in p["normal"])
        origin = p.get("origin")
        at = f" @ ({', '.join(_fmt(v) for v in origin)})" if origin is not None else ""
        text = f"normal [{normal}]{at}{half}"
    return f"outside {text}" if p.get("invert") else text


def parse_vector3(text: str, what: str) -> list[float]:
    """Parse ``"1 1 1"`` / ``"1, 1, 1"`` / ``"[0, 0, 1]"`` into three floats (``ValueError`` otherwise)."""
    parts = [t for t in re.split(r"[\s,;]+", str(text).strip().strip("[]()")) if t]
    if len(parts) != 3:
        raise ValueError(f"{what} needs three numbers, e.g. 0 0 1")
    try:
        return [float(t) for t in parts]
    except ValueError as exc:
        raise ValueError(f"{what} must be numbers, got {text.strip()!r}") from exc


def _parse_optional_float(text: str, what: str) -> float | None:
    raw = str(text).strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{what} must be a number, got {raw!r}") from exc


def edit_layer_summary(op: EditOp) -> str:
    """Concise one-line label for an L1 structure edit layer."""
    p = op.params
    k = op.kind
    if k == "delete_atoms":
        n = len(p.get("uids") or [])
        return f"Delete {n} atom{'s' if n != 1 else ''}"
    if k == "substitute_element":
        n = len(p.get("uids") or [])
        return f"Substitute {n} → {p.get('element', '?')}"
    if k == "add_atom":
        return f"Add {p.get('element', '?')} atom"
    if k == "translate_atoms":
        n = len(p.get("uids") or [])
        d = p.get("delta") or [0.0, 0.0, 0.0]
        return f"Move {n} atom{'s' if n != 1 else ''} ({d[0]:+.2f}, {d[1]:+.2f}, {d[2]:+.2f})"
    if k == "rotate_atoms":
        n = len(p.get("uids") or [])
        return f"Rotate {n} atom{'s' if n != 1 else ''} {float(p.get('angle_deg', 0.0)):g}°"
    if k == "set_fixed_atoms":
        mode = str(p.get("mode", "set"))
        uids = p.get("uids") or []
        if mode == "clear":
            return "Clear all fixed" if not uids else f"Unfix {len(uids)} atom{'s' if len(uids) != 1 else ''}"
        return f"Fix {len(uids)} atom{'s' if len(uids) != 1 else ''}"
    if k == "add_vacuum":
        ax = "abc"[int(p.get("axis", 2))]
        return f"Add Vacuum +{_fmt(p.get('vacuum', 0.0))} Å ({ax})"
    if k == "make_supercell":
        mat = p.get("matrix") or [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        if mat[0][1] == mat[0][2] == mat[1][0] == mat[1][2] == mat[2][0] == mat[2][1] == 0:
            return f"Supercell {mat[0][0]}×{mat[1][1]}×{mat[2][2]}"
        return "Supercell (3×3 matrix)"
    if k == "cleave_surface":
        hkl = "".join(str(int(v)) for v in (p.get("hkl") or [0, 0, 1]))
        return f"Cleave ({hkl}) · {int(p.get('layers', 1))}L"
    if k == "transform_cell":
        mode = str(p.get("mode", "")).capitalize()
        if mode == "Scale" and p.get("scale"):
            sc = p["scale"]
            return f"Scale Cell ×{_fmt(sc[0])}"
        return f"Cell {mode}"
    if k == "add_fragment":
        lbl = str(p.get("label") or p.get("fragment_key") or "Fragment").strip()
        n = len(p.get("symbols") or [])
        return f"Add {lbl} (+{n})"
    if k == "cap_hydrogens":
        n = len(p.get("positions") or [])
        return f"Cap +{n} H"
    if k == "set_positions":
        src = str(p.get("source") or "Relax").strip()
        n = len(p.get("uids") or [])
        return f"{src} ({n} atom{'s' if n != 1 else ''})"
    return k.replace("_", " ").capitalize()


class EditLayerRow(QFrame):
    """One non-destructive L1 Structure Edit layer: ON/OFF toggle, stage pill, summary, diagnostic, delete."""

    def __init__(self, op: EditOp, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PipelineStepRow")
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.op_id = op.id
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 5, 4, 5)
        outer.setSpacing(2)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(5)
        self.chk_enabled = QCheckBox(self)
        self.chk_enabled.setToolTip("Enable or disable this structure edit layer without losing it")
        self.lbl_stage = QLabel(STAGE_LABELS["l1"], self)
        self.lbl_stage.setObjectName("StagePill")
        self.lbl_stage.setProperty("stage", "l1")
        self.lbl_stage.setToolTip(STAGE_TOOLTIPS["l1"])
        self.lbl_summary = QLabel(self)
        self.lbl_summary.setObjectName("PipelineSummary")
        self.lbl_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_summary.setMinimumWidth(0)
        self.btn_up = QPushButton("▲", self)
        self.btn_down = QPushButton("▼", self)
        self.btn_delete = QPushButton("✕", self)
        for btn, tip in (
            (self.btn_up, "Move edit layer earlier"),
            (self.btn_down, "Move edit layer later"),
            (self.btn_delete, "Remove this edit layer and replay remaining layers"),
        ):
            btn.setProperty("pipeline_tool", "true")
            btn.setFixedSize(21, 21)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(tip)
        top.addWidget(self.chk_enabled)
        top.addWidget(self.lbl_stage)
        top.addWidget(self.lbl_summary, 1)
        top.addWidget(self.btn_up)
        top.addWidget(self.btn_down)
        top.addWidget(self.btn_delete)
        outer.addLayout(top)

        self.lbl_diag = QLabel(self)
        self.lbl_diag.setObjectName("PipelineDiag")
        self.lbl_diag.setWordWrap(True)
        self.lbl_diag.setMinimumWidth(0)
        self.lbl_diag.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        outer.addWidget(self.lbl_diag)
        self.update_op(op, "", is_first=True, is_last=True)

    @property
    def severity(self) -> str:
        return str(self.property("severity") or "ok")

    def update_op(
        self,
        op: EditOp,
        diagnostic: str,
        *,
        is_first: bool = True,
        is_last: bool = True,
        layer_tag: str = "",
        layer_off: bool = False,
    ) -> None:
        summary = edit_layer_summary(op)
        prefix = f"[{layer_tag}] " if layer_tag else ""
        self.lbl_summary.setText(f"{prefix}{summary}")
        self.lbl_summary.setToolTip(f"Edit layer {op.id} ({op.kind}): {summary}")
        self.chk_enabled.blockSignals(True)
        self.chk_enabled.setChecked(bool(op.enabled))
        self.chk_enabled.blockSignals(False)
        self.btn_up.setEnabled(not is_first)
        self.btn_down.setEnabled(not is_last)
        raw = str(diagnostic or "").strip()
        if not op.enabled:
            severity = "off"
            msg = "Disabled (skipped on replay)"
        elif layer_off or raw == "layer off":
            severity = "off"
            msg = "Layer muted (skipped on replay)"
        elif raw.startswith("error:"):
            severity = "error"
            msg = raw
        else:
            severity = "ok"
            msg = "Active"
        self.lbl_diag.setText(msg)
        self.lbl_diag.setToolTip(msg)
        self.lbl_diag.setVisible(severity != "ok")
        for w in (self, self.lbl_diag):
            if w.property("severity") != severity:
                w.setProperty("severity", severity)
                w.style().unpolish(w)
                w.style().polish(w)


class PipelineStepRow(QFrame):
    """One step: enabled toggle, stage pill, summary, live diagnostic, move up/down and delete."""

    def __init__(self, step: PipelineStep, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PipelineStepRow")
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.step_id = step.id
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 5, 4, 5)
        outer.setSpacing(2)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(5)
        self.chk_enabled = QCheckBox(self)
        self.chk_enabled.setToolTip("Enable or disable this step (disabled steps are kept but skipped)")
        self.lbl_stage = QLabel(STAGE_LABELS[step.stage], self)
        self.lbl_stage.setObjectName("StagePill")
        self.lbl_stage.setProperty("stage", step.stage)
        self.lbl_stage.setToolTip(STAGE_TOOLTIPS[step.stage])
        self.lbl_summary = QLabel(self)
        self.lbl_summary.setObjectName("PipelineSummary")
        self.lbl_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_summary.setMinimumWidth(0)
        self.btn_edit = QPushButton("✎", self)
        self.btn_up = QPushButton("▲", self)
        self.btn_down = QPushButton("▼", self)
        self.btn_delete = QPushButton("✕", self)
        for btn, tip in (
            (self.btn_edit, "Edit step"),
            (self.btn_up, "Move step up (evaluated earlier)"),
            (self.btn_down, "Move step down (evaluated later)"),
            (self.btn_delete, "Delete step"),
        ):
            btn.setProperty("pipeline_tool", "true")
            btn.setFixedSize(22, 22)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(tip)
        top.addWidget(self.chk_enabled)
        top.addWidget(self.lbl_stage)
        top.addWidget(self.lbl_summary, 1)
        top.addWidget(self.btn_edit)
        top.addWidget(self.btn_up)
        top.addWidget(self.btn_down)
        top.addWidget(self.btn_delete)
        outer.addLayout(top)

        self.lbl_diag = QLabel(self)
        self.lbl_diag.setObjectName("PipelineDiag")
        self.lbl_diag.setWordWrap(True)
        self.lbl_diag.setMinimumWidth(0)
        self.lbl_diag.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        outer.addWidget(self.lbl_diag)
        self.update_step(step, "", is_first=True, is_last=True)

    @property
    def severity(self) -> str:
        return str(self.property("severity") or "pending")

    def update_step(
        self,
        step: PipelineStep,
        diagnostic: str,
        *,
        is_first: bool,
        is_last: bool,
        evaluating: bool = False,
        layer_tag: str = "",
        layer_off: bool = False,
    ) -> None:
        summary = step_summary(step)
        kind = KIND_LABELS[step.kind]
        prefix = f"[{layer_tag}] " if layer_tag else ""
        self.lbl_summary.setText(f"{prefix}{kind}  {summary}")
        self.lbl_summary.setToolTip(f"{prefix}{kind} step {step.id}: {summary}")
        self.chk_enabled.blockSignals(True)
        self.chk_enabled.setChecked(step.enabled)
        self.chk_enabled.blockSignals(False)
        self.btn_up.setEnabled(not is_first)
        self.btn_down.setEnabled(not is_last)
        if not step.enabled:
            severity = "off"
            msg = "Disabled"
        elif layer_off:
            severity = "off"
            msg = "Layer muted (skipped)"
        else:
            severity = diagnostic_severity(diagnostic)
            msg = str(diagnostic or "").strip()
            if severity == "pending":
                msg = "Evaluating…" if evaluating else "Evaluates when a structure is loaded"
            elif severity == "off":
                msg = "Disabled"
            elif severity == "warn":
                msg = f"{msg} (nothing matched)"
        self.lbl_diag.setText(msg)
        self.lbl_diag.setToolTip(msg)
        for w in (self, self.lbl_diag):
            if w.property("severity") != severity:
                w.setProperty("severity", severity)
                w.style().unpolish(w)
                w.style().polish(w)


class PipelineStackPanel(QFrame):
    """Ordered list of pipeline steps plus inline editors for new compute, select and slice steps."""

    step_added = Signal(str, str)  # step kind, step id

    def __init__(self, dispatch: Callable[..., Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PipelineStack")
        self.setMinimumWidth(0)
        self._dispatch = dispatch
        self.rows: dict[str, PipelineStepRow] = {}
        self.edit_rows: dict[str, EditLayerRow] = {}
        self._steps_by_id: dict[str, PipelineStep] = {}
        self._editor_kind: str | None = None
        self._editing_step_id: str | None = None
        self._show_all_layers: bool = True
        self._last_refresh_args: tuple[Any, ...] | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(6)
        self.header = SectionHeader("Pipeline (L1 → L2)", self)
        self.header.setMinimumWidth(0)
        self.btn_scope_all = QPushButton("All Layers", self)
        self.btn_scope_all.setProperty("ghost", "true")
        self.btn_scope_all.setProperty("compact", "true")
        self.btn_scope_all.setCheckable(True)
        self.btn_scope_all.setChecked(True)
        self.btn_scope_all.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_scope_all.setToolTip("Toggle between Stage 1: L1 Edits → Stage 2: L2 Filters across all Layers or this Layer only")
        self.btn_scope_all.toggled.connect(self._on_scope_all_toggled)
        self.btn_scope_all.hide()
        self.lbl_count = QLabel("", self)
        self.lbl_count.setObjectName("MutedLabel")
        self.lbl_count.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_count.setMinimumWidth(0)
        self.lbl_count.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        hdr.addWidget(self.header)
        hdr.addWidget(self.btn_scope_all)
        hdr.addWidget(self.lbl_count, 1)
        lay.addLayout(hdr)

        # ---- L0 Base Structure + Merge L1 Layers row ----
        self.base_card = QFrame(self)
        self.base_card.setObjectName("PipelineStepRow")
        self.base_card.setMinimumWidth(0)
        self.base_card.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bc_lay = QHBoxLayout(self.base_card)
        bc_lay.setContentsMargins(7, 5, 6, 5)
        bc_lay.setSpacing(6)
        lbl_l0 = QLabel("Base", self.base_card)
        lbl_l0.setObjectName("StagePill")
        lbl_l0.setProperty("stage", "l0")
        self.lbl_base_structure = QLabel("No structure loaded", self.base_card)
        self.lbl_base_structure.setObjectName("PipelineSummary")
        self.lbl_base_structure.setMinimumWidth(0)
        self.lbl_base_structure.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.btn_flatten_layers = QPushButton("Merge", self.base_card)
        self.btn_flatten_layers.setProperty("compact", "true")
        self.btn_flatten_layers.setProperty("ghost", "true")
        self.btn_flatten_layers.setMinimumWidth(0)
        self.btn_flatten_layers.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_flatten_layers.setToolTip(
            "Bake all active L1 Structure Edit layers into a clean new document tab (preserves this tab's history)"
        )
        self.btn_flatten_layers.clicked.connect(lambda _c=False: self._run("flatten_edit_layers"))
        self.btn_flatten_layers.hide()
        bc_lay.addWidget(lbl_l0)
        bc_lay.addWidget(self.lbl_base_structure, 1)
        bc_lay.addWidget(self.btn_flatten_layers)
        lay.addWidget(self.base_card)

        # ---- Stage 1: L1 Structure Edits ----
        self.lbl_stage_l1 = QLabel("Stage 1 · L1 Edits", self)
        self.lbl_stage_l1.setObjectName("MutedLabel")
        self.lbl_stage_l1.hide()
        lay.addWidget(self.lbl_stage_l1)
        self.edit_rows_host = QWidget(self)
        self.edit_rows_layout = QVBoxLayout(self.edit_rows_host)
        self.edit_rows_layout.setContentsMargins(0, 0, 0, 0)
        self.edit_rows_layout.setSpacing(4)
        self.edit_rows_host.hide()
        lay.addWidget(self.edit_rows_host)

        add_row = QHBoxLayout()
        add_row.setContentsMargins(0, 0, 0, 0)
        add_row.setSpacing(4)
        self.btn_add_compute = QPushButton("+ Compute", self)
        self.btn_add_compute.setToolTip("Add a per-atom column from an expression, e.g. z_rel = z - min(z)")
        self.btn_add_select = QPushButton("+ Select", self)
        self.btn_add_select.setToolTip("Add a named selection from a query, e.g. @under = elem=O & cn<3")
        self.btn_add_slice = QPushButton("+ Slice", self)
        self.btn_add_slice.setToolTip("Keep only atoms inside a slab: Cartesian axis, Miller plane or plane normal")
        for btn, kind in ((self.btn_add_compute, "compute"), (self.btn_add_select, "select"), (self.btn_add_slice, "slice")):
            btn.setProperty("compact", "true")
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(lambda _c=False, k=kind: self.open_editor(k))
            add_row.addWidget(btn, 1)
        lay.addLayout(add_row)

        self.editor = QFrame(self)
        self.editor.setObjectName("PipelineEditor")
        ed_lay = QVBoxLayout(self.editor)
        ed_lay.setContentsMargins(8, 7, 8, 7)
        ed_lay.setSpacing(6)
        self.lbl_editor_title = QLabel("", self.editor)
        self.lbl_editor_title.setObjectName("SectionHeader")
        ed_lay.addWidget(self.lbl_editor_title)
        self.editor_stack = QStackedWidget(self.editor)
        self.editor_stack.addWidget(self._build_expression_form("compute"))
        self.editor_stack.addWidget(self._build_expression_form("select"))
        self.editor_stack.addWidget(self._build_slice_form())
        ed_lay.addWidget(self.editor_stack)
        self.lbl_editor_error = QLabel("", self.editor)
        self.lbl_editor_error.setObjectName("PipelineDiag")
        self.lbl_editor_error.setProperty("severity", "error")
        self.lbl_editor_error.setWordWrap(True)
        self.lbl_editor_error.setMinimumWidth(0)
        self.lbl_editor_error.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_editor_error.hide()
        ed_lay.addWidget(self.lbl_editor_error)
        btns = QHBoxLayout()
        btns.setContentsMargins(0, 0, 0, 0)
        btns.setSpacing(4)
        self.btn_editor_cancel = QPushButton("Cancel", self.editor)
        self.btn_editor_cancel.setProperty("compact", "true")
        self.btn_editor_cancel.setProperty("ghost", "true")
        self.btn_editor_cancel.clicked.connect(self.close_editor)
        self.btn_editor_apply = QPushButton("Add Step", self.editor)
        self.btn_editor_apply.setProperty("compact", "true")
        self.btn_editor_apply.setProperty("primary", "true")
        self.btn_editor_apply.clicked.connect(self.submit_editor)
        btns.addStretch(1)
        btns.addWidget(self.btn_editor_cancel)
        btns.addWidget(self.btn_editor_apply)
        ed_lay.addLayout(btns)
        self.editor.hide()
        lay.addWidget(self.editor)

        self.lbl_empty = QLabel(
            "No steps yet. Computed columns feed Color by, named selections become @scopes, "
            "and slices keep one slab of atoms.",
            self,
        )
        self.lbl_empty.setObjectName("MutedLabel")
        self.lbl_empty.setWordWrap(True)
        self.lbl_empty.setMinimumWidth(0)
        self.lbl_empty.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(self.lbl_empty)

        # ---- Stage 2: L2 Filters & Computed Properties ----
        self.lbl_stage_l2 = QLabel("Stage 2 · L2 Filters", self)
        self.lbl_stage_l2.setObjectName("MutedLabel")
        self.lbl_stage_l2.hide()
        lay.addWidget(self.lbl_stage_l2)
        self.rows_host = QWidget(self)
        self.rows_layout = QVBoxLayout(self.rows_host)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setSpacing(4)
        lay.addWidget(self.rows_host)
        self.refresh([], {})

    # -- editor forms --

    def _build_expression_form(self, kind: str) -> QWidget:
        form = QWidget(self.editor)
        grid = QGridLayout(form)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(1, 1)
        name = QLineEdit(form)
        expr = QLineEdit(form)
        for w in (name, expr):
            w.setMinimumWidth(0)
            w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            w.returnPressed.connect(self.submit_editor)
        if kind == "compute":
            name.setPlaceholderText("z_rel")
            name.setToolTip("Column name (letters, digits, underscore); appears in Color by")
            expr.setPlaceholderText("z - min(z)")
            expr.setToolTip(
                "Per-atom expression over x, y, z, fa/fb/fc, fnorm, cn, magmom, uid and earlier columns; "
                "functions: abs sqrt exp log clip where norm mean std min max"
            )
            self.edit_compute_name, self.edit_compute_expr = name, expr
        else:
            name.setPlaceholderText("under")
            name.setToolTip("Selection name; appears as @name in Color by scope and in later queries")
            expr.setPlaceholderText("elem=O & cn<3")
            expr.setToolTip("Atom query, e.g. elem=O & cn<3, z>10, within(@top, 3.0)")
            self.edit_select_name, self.edit_select_expr = name, expr
        lbl_name = QLabel("Name", form)
        lbl_name.setObjectName("MutedLabel")
        lbl_expr = QLabel("Expression" if kind == "compute" else "Query", form)
        lbl_expr.setObjectName("MutedLabel")
        grid.addWidget(lbl_name, 0, 0)
        grid.addWidget(name, 0, 1)
        grid.addWidget(lbl_expr, 1, 0)
        grid.addWidget(expr, 1, 1)
        return form

    def _build_slice_form(self) -> QWidget:
        form = QWidget(self.editor)
        grid = QGridLayout(form)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(1, 1)

        def label(text: str) -> QLabel:
            lbl = QLabel(text, form)
            lbl.setObjectName("MutedLabel")
            return lbl

        self.combo_slice_mode = StyledComboBox(form)
        self.combo_slice_mode.setSizeAdjustPolicy(StyledComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_slice_mode.setMinimumContentsLength(6)
        for key, text in SLICE_MODE_LABELS:
            self.combo_slice_mode.addItem(text, key)
        self.combo_slice_mode.setToolTip("How the slab is defined")
        self.combo_slice_mode.currentIndexChanged.connect(self._sync_slice_fields)
        self.combo_slice_axis = StyledComboBox(form)
        self.combo_slice_axis.setSizeAdjustPolicy(StyledComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_slice_axis.setMinimumContentsLength(4)
        self.combo_slice_axis.addItems(list(SLICE_AXES))
        self.combo_slice_axis.setCurrentText("z")
        self.combo_slice_axis.setToolTip("Cartesian axis normal to the slab")
        self.edit_slice_center = QLineEdit(form)
        self.edit_slice_center.setPlaceholderText("middle")
        self.edit_slice_center.setToolTip("Slab center along the axis in Å (blank = middle of the atoms)")
        self.edit_slice_hkl = QLineEdit("0 0 1", form)
        self.edit_slice_hkl.setToolTip("Integer Miller indices of the plane, e.g. 1 1 1")
        self.edit_slice_offset = QLineEdit(form)
        self.edit_slice_offset.setPlaceholderText("0")
        self.edit_slice_offset.setToolTip("Plane offset from the cell origin along its normal, in Å")
        self.edit_slice_normal = QLineEdit("0 0 1", form)
        self.edit_slice_normal.setToolTip("Plane normal vector (Cartesian), e.g. 1 1 0")
        self.edit_slice_origin = QLineEdit(form)
        self.edit_slice_origin.setPlaceholderText("cell origin")
        self.edit_slice_origin.setToolTip("A point on the plane in Å (blank = cell origin)")
        self.spin_slice_thickness = StyledDoubleSpinBox(form)
        self.spin_slice_thickness.setRange(0.0, 500.0)
        self.spin_slice_thickness.setDecimals(2)
        self.spin_slice_thickness.setSingleStep(0.5)
        self.spin_slice_thickness.setValue(4.0)
        self.spin_slice_thickness.setSuffix(" Å")
        self.spin_slice_thickness.setSpecialValueText("one d")
        self.spin_slice_thickness.setToolTip("Full slab width in Å (Miller planes: 0 = one d-spacing)")
        self.chk_slice_invert = QCheckBox("Invert (keep outside)", form)
        self.chk_slice_invert.setToolTip("Keep atoms outside the slab instead of inside")
        self.chk_slice_invert.setMinimumWidth(0)
        self.chk_slice_invert.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for w in (self.edit_slice_center, self.edit_slice_hkl, self.edit_slice_offset, self.edit_slice_normal, self.edit_slice_origin):
            w.setMinimumWidth(0)
            w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            w.returnPressed.connect(self.submit_editor)

        self._slice_rows: dict[str, list[QWidget]] = {}
        rows = (
            ("mode", "Plane", self.combo_slice_mode),
            ("axis", "Axis", self.combo_slice_axis),
            ("center", "Center", self.edit_slice_center),
            ("hkl", "hkl", self.edit_slice_hkl),
            ("offset", "Offset", self.edit_slice_offset),
            ("normal", "Normal", self.edit_slice_normal),
            ("origin", "Origin", self.edit_slice_origin),
            ("thickness", "Thickness", self.spin_slice_thickness),
        )
        for r, (key, text, widget) in enumerate(rows):
            lbl = label(text)
            grid.addWidget(lbl, r, 0)
            grid.addWidget(widget, r, 1)
            self._slice_rows[key] = [lbl, widget]
        grid.addWidget(self.chk_slice_invert, len(rows), 0, 1, 2)
        self._sync_slice_fields()
        return form

    def _slice_mode(self) -> str:
        return str(self.combo_slice_mode.currentData() or "cart")

    def _sync_slice_fields(self, *_args: Any) -> None:
        mode = self._slice_mode()
        visible = {
            "cart": {"mode", "axis", "center", "thickness"},
            "hkl": {"mode", "hkl", "offset", "thickness"},
            "normal": {"mode", "normal", "origin", "thickness"},
        }[mode]
        for key, widgets in self._slice_rows.items():
            for w in widgets:
                w.setVisible(key in visible)
        self.spin_slice_thickness.setMinimum(0.0 if mode == "hkl" else 0.01)
        if mode != "hkl" and self.spin_slice_thickness.value() < 0.01:
            self.spin_slice_thickness.setValue(4.0)

    def open_editor(self, kind: str) -> None:
        """Show the inline editor for a new ``compute`` / ``select`` / ``slice`` step."""
        if kind not in KIND_LABELS:
            raise ValueError(f"Unknown pipeline step kind {kind!r}")
        self._editing_step_id = None
        self._editor_kind = kind
        self.editor_stack.setCurrentIndex(("compute", "select", "slice").index(kind))
        stage = STAGE_LABELS[STEP_STAGES[kind]]
        self.lbl_editor_title.setText(f"New {KIND_LABELS[kind]} Step · {stage}")
        self.btn_editor_apply.setText("Add Step")
        self._show_editor_error("")
        self.editor.show()
        focus = {"compute": self.edit_compute_name, "select": self.edit_select_name, "slice": self.combo_slice_mode}[kind]
        focus.setFocus(Qt.FocusReason.OtherFocusReason)

    def open_editor_for_step(self, step: PipelineStep) -> None:
        """Pre-fill the inline editor with an existing step so it can be updated in place."""
        self.open_editor(step.kind)
        self._editing_step_id = step.id
        stage = STAGE_LABELS[step.stage]
        self.lbl_editor_title.setText(f"Edit {KIND_LABELS[step.kind]} Step · {stage}")
        self.btn_editor_apply.setText("Save Step")
        p = step.params
        if step.kind == "compute":
            self.edit_compute_name.setText(str(p.get("name", "")))
            self.edit_compute_expr.setText(str(p.get("expr", "")))
        elif step.kind == "select":
            self.edit_select_name.setText(str(p.get("name", "")))
            self.edit_select_expr.setText(str(p.get("expr", "")))
        else:
            mode = str(p.get("mode", "cart"))
            idx = self.combo_slice_mode.findData(mode)
            if idx >= 0:
                self.combo_slice_mode.setCurrentIndex(idx)
            self._sync_slice_fields()
            if mode == "cart":
                self.combo_slice_axis.setCurrentText(str(p.get("axis", "z")))
                self.edit_slice_center.setText("" if p.get("center") is None else _fmt(p["center"]))
                self.spin_slice_thickness.setValue(float(p.get("thickness", 4.0)))
            elif mode == "hkl":
                self.edit_slice_hkl.setText(" ".join(str(int(round(float(v)))) for v in p.get("hkl", [0, 0, 1])))
                if p.get("offset_d") is not None:
                    self.edit_slice_offset.setText(f"{_fmt(p['offset_d'])} d")
                elif p.get("offset") is not None:
                    self.edit_slice_offset.setText(_fmt(p["offset"]))
                else:
                    self.edit_slice_offset.setText("")
                self.spin_slice_thickness.setValue(0.0 if p.get("thickness") is None else float(p["thickness"]))
            else:
                self.edit_slice_normal.setText(" ".join(_fmt(v) for v in p.get("normal", [0, 0, 1])))
                orig = p.get("origin")
                self.edit_slice_origin.setText("" if orig is None else " ".join(_fmt(v) for v in orig))
                self.spin_slice_thickness.setValue(float(p.get("thickness", 4.0)))
            self.chk_slice_invert.setChecked(bool(p.get("invert", False)))

    def close_editor(self) -> None:
        self._editor_kind = None
        self._editing_step_id = None
        self._show_editor_error("")
        self.editor.hide()

    @property
    def editor_kind(self) -> str | None:
        return self._editor_kind

    def _show_editor_error(self, message: str) -> None:
        self.lbl_editor_error.setText(message)
        self.lbl_editor_error.setVisible(bool(message))

    def editor_params(self) -> dict[str, Any]:
        """Step params from the open editor (``ValueError`` for unparsable numbers)."""
        kind = self._editor_kind
        if kind == "compute":
            return {"name": self.edit_compute_name.text().strip(), "expr": self.edit_compute_expr.text().strip()}
        if kind == "select":
            return {"name": self.edit_select_name.text().strip(), "expr": self.edit_select_expr.text().strip()}
        if kind != "slice":
            raise ValueError("No pipeline step editor is open")
        mode = self._slice_mode()
        params: dict[str, Any] = {"mode": mode}
        thickness = float(self.spin_slice_thickness.value())
        if mode == "cart":
            params["axis"] = self.combo_slice_axis.currentText()
            center = _parse_optional_float(self.edit_slice_center.text(), "Slice center")
            if center is not None:
                params["center"] = center
            params["thickness"] = thickness
        elif mode == "hkl":
            params["hkl"] = parse_vector3(self.edit_slice_hkl.text(), "Miller indices")
            raw_off = self.edit_slice_offset.text().strip()
            if raw_off:
                if raw_off.lower().endswith("d"):
                    off_d = _parse_optional_float(raw_off[:-1], "Plane offset (d-spacings)")
                    if off_d is None:
                        raise ValueError(f"Plane offset (d-spacings) must be a number, got {raw_off!r}")
                    params["offset_d"] = off_d
                else:
                    params["offset"] = _parse_optional_float(raw_off, "Plane offset")
            if thickness > 0.0:
                params["thickness"] = thickness
        else:
            params["normal"] = parse_vector3(self.edit_slice_normal.text(), "Plane normal")
            if self.edit_slice_origin.text().strip():
                params["origin"] = parse_vector3(self.edit_slice_origin.text(), "Plane origin")
            params["thickness"] = thickness
        if self.chk_slice_invert.isChecked():
            params["invert"] = True
        return params

    def submit_editor(self) -> PipelineStep | None:
        """Add or update the edited step; on invalid input keep the editor open with an inline error."""
        kind = self._editor_kind
        if kind is None:
            return None
        editing_id = self._editing_step_id
        try:
            params = self.editor_params()
            if editing_id is not None:
                step = self._dispatch("update_pipeline_step", step_id=editing_id, params=params, replace=True)
            else:
                step = self._dispatch("add_pipeline_step", kind=kind, params=params)
        except ValueError as exc:
            self._show_editor_error(str(exc))
            return None
        if kind in ("compute", "select"):
            name_edit, expr_edit = (
                (self.edit_compute_name, self.edit_compute_expr) if kind == "compute" else (self.edit_select_name, self.edit_select_expr)
            )
            name_edit.clear()
            expr_edit.clear()
        self.close_editor()
        if editing_id is None:
            self.step_added.emit(kind, str(step.id))
        return step

    # -- step list --

    def _on_scope_all_toggled(self, show_all: bool) -> None:
        self._show_all_layers = bool(show_all)
        self.btn_scope_all.setText("All Layers" if show_all else "This Layer")
        if self._last_refresh_args is not None:
            steps, diagnostics, evaluating, edit_ops, edit_diagnostics, base_summary, layer_id, disabled_layers, layer_names, multi_layer = self._last_refresh_args
            self.refresh(
                steps,
                diagnostics,
                evaluating=evaluating,
                edit_ops=edit_ops,
                edit_diagnostics=edit_diagnostics,
                base_summary=base_summary,
                layer_id=layer_id,
                disabled_layers=disabled_layers,
                layer_names=layer_names,
                multi_layer=multi_layer,
            )

    def refresh(
        self,
        steps: Sequence[PipelineStep],
        diagnostics: Mapping[str, str],
        *,
        evaluating: bool = False,
        edit_ops: Sequence[EditOp] = (),
        edit_diagnostics: Mapping[str, str] | None = None,
        base_summary: str = "",
        layer_id: str | None = None,
        disabled_layers: Sequence[str] | set[str] | frozenset[str] | None = None,
        layer_names: Mapping[str, str] | None = None,
        multi_layer: bool = False,
    ) -> None:
        """Rebuild L1 edit layers and L2 modifier rows with their latest diagnostics."""
        all_ops = list(edit_ops)
        all_steps = list(steps)
        ediags = edit_diagnostics or {}
        off_layers = set(disabled_layers or ())
        lnames = layer_names or {}
        self._last_refresh_args = (
            all_steps,
            dict(diagnostics),
            evaluating,
            all_ops,
            dict(ediags),
            base_summary,
            layer_id,
            off_layers,
            dict(lnames),
            multi_layer,
        )
        self.btn_scope_all.setVisible(bool(multi_layer and layer_id))
        filter_lid = layer_id if (layer_id and multi_layer and not self._show_all_layers) else None

        ops = [o for o in all_ops if o.layer == filter_lid] if filter_lid else all_ops
        vis_steps = [s for s in all_steps if s.layer == filter_lid] if filter_lid else all_steps

        if base_summary:
            other_edits = len(all_ops) - len(ops)
            extra = f" · +{other_edits} in other layers" if (filter_lid and other_edits > 0) else ""
            self.lbl_base_structure.setText(f"{base_summary}{extra}")
            self.lbl_base_structure.setToolTip(f"{base_summary}{extra}")
        else:
            self.lbl_base_structure.setText("Base Structure" if evaluating else "No structure loaded")
        has_active_edits = any(
            o.enabled and o.layer not in off_layers and not str(ediags.get(o.id, "")).startswith("error:")
            for o in all_ops
        )
        self.btn_flatten_layers.setVisible(has_active_edits)

        keep_ops = {o.id for o in ops}
        for oid in [k for k in self.edit_rows if k not in keep_ops]:
            erow = self.edit_rows.pop(oid)
            self.edit_rows_layout.removeWidget(erow)
            erow.deleteLater()
        show_tags = bool(multi_layer and not filter_lid)
        for pos, op in enumerate(ops):
            erow = self.edit_rows.get(op.id)
            if erow is None:
                erow = EditLayerRow(op, self.edit_rows_host)
                self._wire_edit_row(erow)
                self.edit_rows[op.id] = erow
            self.edit_rows_layout.insertWidget(pos, erow)
            erow.update_op(
                op,
                str(ediags.get(op.id, "")),
                is_first=pos == 0,
                is_last=pos == len(ops) - 1,
                layer_tag=lnames.get(op.layer, op.layer) if show_tags else "",
                layer_off=op.layer in off_layers,
            )
        self.edit_rows_host.setVisible(bool(ops))
        self.lbl_stage_l1.setVisible(bool(ops))
        self.lbl_stage_l2.setVisible(bool(vis_steps))

        self._steps_by_id = {s.id: s for s in all_steps}
        keep = {s.id for s in vis_steps}
        if self._editing_step_id is not None and self._editing_step_id not in keep:
            self.close_editor()
        for sid in [k for k in self.rows if k not in keep]:
            row = self.rows.pop(sid)
            self.rows_layout.removeWidget(row)
            row.deleteLater()
        for pos, step in enumerate(vis_steps):
            row = self.rows.get(step.id)
            if row is None or row.lbl_stage.property("stage") != step.stage:
                if row is not None:
                    self.rows_layout.removeWidget(row)
                    row.deleteLater()
                row = PipelineStepRow(step, self.rows_host)
                self._wire_row(row)
                self.rows[step.id] = row
            self.rows_layout.insertWidget(pos, row)
            row.update_step(
                step,
                str(diagnostics.get(step.id, "")),
                is_first=pos == 0,
                is_last=pos == len(vis_steps) - 1,
                evaluating=evaluating,
                layer_tag=lnames.get(step.layer, step.layer) if show_tags else "",
                layer_off=step.layer in off_layers,
            )
        self.lbl_empty.setVisible(not vis_steps and not ops)
        self.rows_host.setVisible(bool(vis_steps))
        n_err = sum(1 for r in self.rows.values() if r.severity == "error") + sum(
            1 for r in self.edit_rows.values() if r.severity == "error"
        )
        total = len(ops) + len(vis_steps)
        if ops and vis_steps:
            count = f"{len(ops)} edit · {len(vis_steps)} mod"
        elif ops:
            count = f"{len(ops)} edit{'s' if len(ops) != 1 else ''}"
        elif vis_steps:
            count = f"{len(vis_steps)} step{'s' if len(vis_steps) != 1 else ''}"
        else:
            count = ""
        self.lbl_count.setText(f"{count} · {n_err} error{'s' if n_err != 1 else ''}" if n_err and total else count)

    def _wire_edit_row(self, row: EditLayerRow) -> None:
        oid = row.op_id
        row.chk_enabled.toggled.connect(lambda on, o=oid: self._run("toggle_edit_layer", op_id=o, enabled=bool(on)))
        row.btn_up.clicked.connect(lambda _c=False, o=oid: self._move_edit(o, -1))
        row.btn_down.clicked.connect(lambda _c=False, o=oid: self._move_edit(o, +1))
        row.btn_delete.clicked.connect(lambda _c=False, o=oid: self._run("remove_edit_layer", op_id=o))

    def _move_edit(self, op_id: str, delta: int) -> None:
        order = [self.edit_rows_layout.itemAt(i).widget() for i in range(self.edit_rows_layout.count())]
        vis_ids = [w.op_id for w in order if isinstance(w, EditLayerRow)]
        if op_id not in vis_ids:
            return
        pos = vis_ids.index(op_id)
        tgt_pos = max(0, min(len(vis_ids) - 1, pos + int(delta)))
        if tgt_pos == pos:
            return
        neighbor_id = vis_ids[tgt_pos]
        full_ops = self._last_refresh_args[3] if self._last_refresh_args is not None else ()
        full_ids = [op.id for op in full_ops]
        if op_id in full_ids and neighbor_id in full_ids:
            full_delta = full_ids.index(neighbor_id) - full_ids.index(op_id)
        else:
            full_delta = int(delta)
        self._run("move_edit_layer", op_id=op_id, delta=full_delta)

    def _wire_row(self, row: PipelineStepRow) -> None:
        sid = row.step_id
        row.chk_enabled.toggled.connect(lambda on, s=sid: self._run("toggle_pipeline_step", step_id=s, enabled=bool(on)))
        row.btn_edit.clicked.connect(lambda _c=False, s=sid: self._edit_step(s))
        row.btn_up.clicked.connect(lambda _c=False, s=sid: self._move(s, -1))
        row.btn_down.clicked.connect(lambda _c=False, s=sid: self._move(s, +1))
        row.btn_delete.clicked.connect(lambda _c=False, s=sid: self._run("remove_pipeline_step", step_id=s))

    def _edit_step(self, step_id: str) -> None:
        step = self._steps_by_id.get(step_id)
        if step is not None:
            self.open_editor_for_step(step)

    def _move(self, step_id: str, delta: int) -> None:
        order = [self.rows_layout.itemAt(i).widget() for i in range(self.rows_layout.count())]
        vis_ids = [w.step_id for w in order if isinstance(w, PipelineStepRow)]
        if step_id not in vis_ids:
            return
        pos = vis_ids.index(step_id)
        tgt_pos = max(0, min(len(vis_ids) - 1, pos + int(delta)))
        if tgt_pos == pos:
            return
        neighbor_id = vis_ids[tgt_pos]
        full_steps = self._last_refresh_args[0] if self._last_refresh_args is not None else ()
        full_ids = [s.id for s in full_steps]
        target_index = full_ids.index(neighbor_id) if neighbor_id in full_ids else tgt_pos
        self._run("move_pipeline_step", step_id=step_id, index=target_index)

    def _run(self, action: str, **kwargs: Any) -> None:
        self._dispatch(action, **kwargs)
