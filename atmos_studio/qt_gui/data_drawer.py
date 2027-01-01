"""Bottom data drawer: a virtualized per-atom table and a live probe (measurement) table.

The drawer reads a :class:`~atmos_studio.core.document.Document`; every mutation (selection,
probe add/pin/delete) is emitted as a signal so the main window applies it together with the
viewport, annotations and undo history.

Collapsed, the drawer is a 30 px bar (``Atoms (N) · Probes (M)``) that only updates its two
counts. Model rebuilds, coordination numbers and probe evaluation happen only while it is
expanded, coalesced to at most one refresh per ``REFRESH_INTERVAL_MS``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QItemSelection, QItemSelectionModel, QModelIndex, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from atmos_studio.convert import slice_neutral_dict
from atmos_studio.core.color_by import available_color_by_columns, color_by_values
from atmos_studio.core.document import (
    AnchorIndex,
    Document,
    delimited_text,
    format_probe_value,
    probe_atoms_text,
    probe_display_label,
)
from atmos_studio.core.frame_store import FrameSummary
from atmos_studio.core.semantic_query import compute_coordination_numbers, query_atoms
from atmos_studio.qt_gui.theme import PALETTE, apply_tabular_nums

_INVALID_INDEX = QModelIndex()
_DISPLAY_ROLE = int(Qt.ItemDataRole.DisplayRole)
_ALIGN_ROLE = int(Qt.ItemDataRole.TextAlignmentRole)
_USER_ROLE = int(Qt.ItemDataRole.UserRole)
_TOOLTIP_ROLE = int(Qt.ItemDataRole.ToolTipRole)
_ALIGN_LEFT = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
_ALIGN_RIGHT = int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

BAR_HEIGHT = 32
DEFAULT_EXPANDED_HEIGHT = 220
MIN_EXPANDED_HEIGHT = 120
ROW_HEIGHT = 25
REFRESH_INTERVAL_MS = 100
FILTER_DEBOUNCE_MS = 450
SELECTION_EMIT_MS = 60
_QT_MAX_HEIGHT = 16777215

ATOMS_TAB = "atoms"
PROBES_TAB = "probes"
FRAMES_TAB = "frames"
_DRAWER_TABS: tuple[str, ...] = (ATOMS_TAB, PROBES_TAB, FRAMES_TAB)


def real_atom_count(structure: dict[str, Any] | None) -> int:
    """Number of real atoms (ghost reference overlays start at ``ghost_start_index``)."""
    if not isinstance(structure, dict):
        return 0
    n = len(structure.get("symbols", []) or [])
    gs = structure.get("ghost_start_index")
    if gs is None:
        return n
    try:
        gs_i = int(gs)
    except (TypeError, ValueError):
        return n
    return gs_i if 0 < gs_i <= n else n


def real_atoms_structure(structure: dict[str, Any] | None) -> dict[str, Any] | None:
    """``structure`` without ghost overlay atoms (display indices of real atoms are unchanged)."""
    if not isinstance(structure, dict):
        return None
    n = len(structure.get("symbols", []) or [])
    m = real_atom_count(structure)
    if m == n:
        return structure
    mask = np.zeros(n, dtype=bool)
    mask[:m] = True
    out = slice_neutral_dict(structure, mask)
    out.pop("ghost_start_index", None)
    return out


# ---- Atoms table ----


@dataclass(frozen=True)
class AtomColumn:
    """One Atoms-table column: ``kind`` is ``"int"``, ``"text"`` or ``"float"``."""

    key: str
    title: str
    kind: str
    decimals: int = 4


_CART_COLUMNS = (AtomColumn("x", "X (Å)", "float"), AtomColumn("y", "Y (Å)", "float"), AtomColumn("z", "Z (Å)", "float"))
_FRAC_COLUMNS = (AtomColumn("a", "a", "float"), AtomColumn("b", "b", "float"), AtomColumn("c", "c", "float"))
_EXPORT_DECIMALS = 6


def _scalar_decimals(values: np.ndarray, default: int) -> int:
    finite = values[np.isfinite(values)]
    if finite.size and np.all(np.abs(finite - np.round(finite)) < 1e-9):
        return 0
    return default


class AtomsTableModel(QAbstractTableModel):
    """Virtualized per-atom table over NumPy columns.

    ``_visible`` maps table rows to display atom indices after filtering and sorting;
    ``_row_of`` is its inverse (``-1`` for filtered-out atoms).
    """

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.structure: dict[str, Any] | None = None
        self._n = 0
        self._text: dict[str, np.ndarray] = {}
        self._num: dict[str, np.ndarray] = {}
        self._extra_columns: list[AtomColumn] = []
        self._has_sites = False
        self._has_shifts = False
        self._has_frac = False
        self._cn_ready = False
        self._coord_mode = "cart"
        self._columns: list[AtomColumn] = []
        self._col_fast: list[tuple[bool, list[Any], str, int]] = []
        self._col_aligns: list[int] = []
        self._filter: np.ndarray | None = None
        self._sort_key: str | None = None
        self._sort_desc = False
        self._visible = np.zeros(0, dtype=np.int64)
        self._visible_list: list[int] = []
        self._row_of = np.zeros(0, dtype=np.int64)
        self._rebuild_columns()

    # -- data loading --

    def set_structure(self, structure: dict[str, Any] | None) -> None:
        """Load real (non-ghost) atoms of ``structure``; clears the filter and CN values."""
        self.beginResetModel()
        real = real_atoms_structure(structure)
        self.structure = real
        self._text = {}
        self._num = {}
        self._extra_columns = []
        self._filter = None
        self._cn_ready = False
        n = real_atom_count(real)
        self._n = n
        if real is not None and n:
            idx = AnchorIndex(real)
            self._num["uid"] = idx.uids[:n].astype(np.float64)
            self._text["elem"] = np.asarray(idx.symbols[:n], dtype=str)
            shifts = idx.image_shifts[:n]
            self._has_shifts = bool(np.any(shifts != 0))
            if self._has_shifts:
                self._text["shift"] = np.asarray(
                    ["" if not np.any(s) else f"[{s[0]},{s[1]},{s[2]}]" for s in shifts.tolist()], dtype=str
                )
            sites = real.get("site_labels")
            self._has_sites = isinstance(sites, list) and len(sites) >= n and any(str(s or "").strip() for s in sites[:n])
            if self._has_sites:
                self._text["site"] = np.asarray([str(s or "").strip() for s in sites[:n]], dtype=str)
            pos = np.asarray(real.get("positions", []), dtype=np.float64).reshape(-1, 3)[:n]
            for k, key in enumerate(("x", "y", "z")):
                self._num[key] = pos[:, k].copy()
            self._has_frac = False
            if real.get("has_cell") and real.get("cell") is not None:
                cell = np.asarray(real["cell"], dtype=np.float64).reshape(3, 3)
                det = float(np.linalg.det(cell))
                if math.isfinite(det) and abs(det) > 1e-8:
                    raw_origin = real.get("origin")
                    origin = np.zeros(3) if raw_origin is None else np.asarray(raw_origin, dtype=np.float64).reshape(3)
                    frac = (pos - origin) @ np.linalg.inv(cell)
                    for k, key in enumerate(("a", "b", "c")):
                        self._num[key] = frac[:, k].copy()
                    self._has_frac = True
            self._num["cn"] = np.full(n, np.nan, dtype=np.float64)
            for col in available_color_by_columns(real):
                if col.key in ("z", "cn"):
                    continue
                vals = color_by_values(real, col.key)
                key = f"prop:{col.key}"
                self._num[key] = vals
                default_dec = 3 if col.key == "magmom" else 4
                self._extra_columns.append(AtomColumn(key, col.title, "float", _scalar_decimals(vals, default_dec)))
        else:
            self._has_shifts = False
            self._has_sites = False
            self._has_frac = False
        if not self._has_frac:
            self._coord_mode = "cart"
        self._rebuild_columns()
        if self._sort_key is not None and self._sort_key not in self._text and self._sort_key not in self._num:
            self._sort_key = None
        self._recompute_visible()
        self.endResetModel()

    def set_cn(self, cn_values: Sequence[float] | None) -> None:
        """Fill the CN column (``None`` blanks it)."""
        if self._n == 0:
            return
        out = np.full(self._n, np.nan, dtype=np.float64)
        if cn_values is not None:
            vals = np.asarray(list(cn_values)[: self._n], dtype=np.float64)
            out[: len(vals)] = vals
        self._num["cn"] = out
        self._cn_ready = cn_values is not None
        col = self.column_index("cn")
        if col >= 0 and col < len(self._col_fast):
            self._col_fast[col] = (False, out.tolist(), "int", 4)
        if self._sort_key == "cn":
            self._relayout()
        elif col >= 0 and self.rowCount() > 0:
            self.dataChanged.emit(self.index(0, col), self.index(self.rowCount() - 1, col))

    @property
    def cn_ready(self) -> bool:
        return self._cn_ready

    @property
    def n_atoms(self) -> int:
        return self._n

    @property
    def has_fractional(self) -> bool:
        return self._has_frac

    # -- columns --

    def _rebuild_columns(self) -> None:
        cols = [AtomColumn("uid", "UID", "int"), AtomColumn("elem", "Elem", "text")]
        if self._has_sites:
            cols.append(AtomColumn("site", "Site", "text"))
        cols.extend(_FRAC_COLUMNS if self._coord_mode == "frac" else _CART_COLUMNS)
        cols.append(AtomColumn("cn", "CN", "int"))
        if self._has_shifts:
            cols.append(AtomColumn("shift", "Shift", "text"))
        cols.extend(self._extra_columns)
        self._columns = cols
        fast: list[tuple[bool, list[Any], str, int]] = []
        aligns: list[int] = []
        for col in cols:
            if col.key in self._text:
                fast.append((True, self._text[col.key].tolist(), col.kind, col.decimals))
            elif col.key in self._num:
                fast.append((False, self._num[col.key].tolist(), col.kind, col.decimals))
            else:
                fast.append((col.kind == "text", [], col.kind, col.decimals))
            aligns.append(_ALIGN_LEFT if col.kind == "text" else _ALIGN_RIGHT)
        self._col_fast = fast
        self._col_aligns = aligns

    @property
    def columns(self) -> list[AtomColumn]:
        return list(self._columns)

    def column_index(self, key: str) -> int:
        return next((i for i, c in enumerate(self._columns) if c.key == key), -1)

    def coord_mode(self) -> str:
        return self._coord_mode

    def set_coord_mode(self, mode: str) -> str:
        """Switch coordinates between ``"cart"`` (X/Y/Z, Å) and ``"frac"`` (a/b/c; needs a cell)."""
        want = "frac" if str(mode).strip().lower().startswith("frac") and self._has_frac else "cart"
        if want == self._coord_mode:
            return want
        old_keys = {c.key for c in (_FRAC_COLUMNS if self._coord_mode == "frac" else _CART_COLUMNS)}
        self._coord_mode = want
        self._rebuild_columns()
        if self._sort_key in old_keys:
            self._sort_key = None
            self._relayout()
        self.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, max(0, len(self._columns) - 1))
        if self.rowCount() > 0:
            self.dataChanged.emit(self.index(0, 0), self.index(self.rowCount() - 1, len(self._columns) - 1))
        return want

    # -- filter / sort / row mapping --

    def set_filter(self, atom_indices: Sequence[int] | None) -> None:
        """Show only ``atom_indices`` (``None`` shows every atom)."""
        if atom_indices is None:
            self._filter = None
        else:
            arr = np.asarray([int(i) for i in atom_indices if 0 <= int(i) < self._n], dtype=np.int64)
            self._filter = np.unique(arr)
        self.beginResetModel()
        self._recompute_visible()
        self.endResetModel()

    @property
    def filter_active(self) -> bool:
        return self._filter is not None

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:  # type: ignore[override]
        key = self._columns[column].key if 0 <= column < len(self._columns) else None
        self._sort_key = key
        self._sort_desc = order == Qt.SortOrder.DescendingOrder
        self._relayout()

    def sort_indicator(self) -> tuple[int, Qt.SortOrder]:
        order = Qt.SortOrder.DescendingOrder if self._sort_desc else Qt.SortOrder.AscendingOrder
        if self._sort_key is None:
            return (-1, order)
        col = self.column_index(self._sort_key)
        return (col, order)

    def _sorted(self, base: np.ndarray) -> np.ndarray:
        key = self._sort_key
        if key is None or base.size == 0:
            return base
        if key in self._text:
            vals = self._text[key][base]
            order = np.argsort(vals, kind="stable")
            if self._sort_desc:
                order = order[::-1]
            return base[order]
        vals_num = self._num[key][base]
        nan_mask = ~np.isfinite(vals_num)
        finite_pos = np.flatnonzero(~nan_mask)
        order = finite_pos[np.argsort(vals_num[finite_pos], kind="stable")]
        if self._sort_desc:
            order = order[::-1]
        # Missing values always sort last
        return np.concatenate([base[order], base[np.flatnonzero(nan_mask)]])

    def _recompute_visible(self) -> None:
        base = self._filter if self._filter is not None else np.arange(self._n, dtype=np.int64)
        self._visible = self._sorted(base)
        self._visible_list = self._visible.tolist()
        self._row_of = np.full(self._n, -1, dtype=np.int64)
        if self._visible.size:
            self._row_of[self._visible] = np.arange(self._visible.size, dtype=np.int64)

    def _relayout(self) -> None:
        """Re-sort while keeping persistent indexes (the view's selection) on the same atoms."""
        self.layoutAboutToBeChanged.emit()
        old = self.persistentIndexList()
        old_atoms = [int(self._visible[i.row()]) if 0 <= i.row() < self._visible.size else -1 for i in old]
        self._recompute_visible()
        new = [
            self.index(int(self._row_of[a]), i.column()) if a >= 0 and self._row_of[a] >= 0 else QModelIndex()
            for a, i in zip(old_atoms, old)
        ]
        self.changePersistentIndexList(old, new)
        self.layoutChanged.emit()

    def atom_index_for_row(self, row: int) -> int:
        return int(self._visible[row]) if 0 <= row < self._visible.size else -1

    def row_for_atom(self, atom_index: int) -> int:
        return int(self._row_of[atom_index]) if 0 <= atom_index < self._n else -1

    def visible_atom_indices(self) -> list[int]:
        return [int(i) for i in self._visible]

    # -- formatting --

    def _cell_text(self, atom: int, col: AtomColumn, *, decimals: int | None = None) -> str:
        if col.key in self._text:
            return str(self._text[col.key][atom])
        v = float(self._num[col.key][atom])
        if not math.isfinite(v):
            return ""
        if col.kind == "int":
            return str(int(round(v)))
        d = col.decimals if decimals is None else (0 if col.decimals == 0 else decimals)
        return f"{v:.{d}f}"

    def delimited_text(self, atom_indices: Sequence[int] | None = None, delimiter: str = ",") -> str:
        """CSV/TSV of ``atom_indices`` (default: visible rows in table order) with a header row."""
        atoms = self._visible_list if atom_indices is None else [int(a) for a in atom_indices]
        header = [c.title for c in self._columns]
        rows = [[self._cell_text(a, c, decimals=_EXPORT_DECIMALS) for c in self._columns] for a in atoms if 0 <= a < self._n]
        return delimited_text(header, rows, delimiter)

    # -- Qt model API --

    def rowCount(self, parent: QModelIndex = _INVALID_INDEX) -> int:  # type: ignore[override]
        return 0 if parent.isValid() else len(self._visible_list)

    def columnCount(self, parent: QModelIndex = _INVALID_INDEX) -> int:  # type: ignore[override]
        return 0 if parent.isValid() else len(self._columns)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = _DISPLAY_ROLE) -> Any:  # type: ignore[override]
        if orientation != Qt.Orientation.Horizontal or not 0 <= section < len(self._columns):
            return None
        col = self._columns[section]
        if role == _DISPLAY_ROLE:
            return col.title
        if role == _ALIGN_ROLE:
            return self._col_aligns[section]
        if role == _TOOLTIP_ROLE and col.key == "cn" and not self._cn_ready:
            return "Coordination numbers are computed while the Atoms tab is open"
        return None

    def data(self, index: QModelIndex, role: int = _DISPLAY_ROLE) -> Any:  # type: ignore[override]
        if not index.isValid():
            return None
        row, c = index.row(), index.column()
        vis = self._visible_list
        if not (0 <= row < len(vis) and 0 <= c < len(self._col_fast)):
            return None
        atom = vis[row]
        if role == _DISPLAY_ROLE:
            is_text, arr, kind, dec = self._col_fast[c]
            if is_text:
                return str(arr[atom])
            v = arr[atom]
            if not math.isfinite(v):
                return ""
            if kind == "int":
                return str(int(round(v)))
            return f"{v:.{dec}f}"
        if role == _ALIGN_ROLE:
            return self._col_aligns[c]
        if role == _USER_ROLE:
            return atom
        return None


# ---- Probes table ----


@dataclass
class ProbeRow:
    probe_id: str
    label: str
    kind: str
    atoms_text: str
    value: float | None
    unit: str
    pinned: bool
    summary: str
    indices: list[int]


PROBE_COL_LABEL, PROBE_COL_TYPE, PROBE_COL_ATOMS, PROBE_COL_VALUE, PROBE_COL_UNIT, PROBE_COL_PIN, PROBE_COL_DELETE = range(7)
_PROBE_HEADERS = ("Label", "Type", "Atoms", "Value", "Unit", "Pin", "")
# Probe kinds whose Value cell sets the geometry (double-click / Enter): one rigid side moves
EDITABLE_PROBE_KINDS: tuple[str, ...] = ("distance", "angle", "dihedral")
_VALUE_UNIT_CHARS = "Å°"


def parse_probe_value(text: Any) -> float | None:
    """Number typed into a probe Value cell (``"1.25 Å"``, ``"109.5°"``, ``"120 deg"``); ``None`` if not one."""
    s = str(text if text is not None else "").strip()
    for tail in ("degrees", "degree", "deg", "angstrom", "ang", "A"):
        if s.lower().endswith(tail.lower()) and len(s) > len(tail):
            s = s[: -len(tail)]
            break
    s = s.strip().strip(_VALUE_UNIT_CHARS).strip()
    try:
        value = float(s)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def probe_rows(doc: Document) -> list[ProbeRow]:
    idx = doc.anchor_index
    return [
        ProbeRow(
            probe_id=p.id,
            label=probe_display_label(p, idx),
            kind=p.kind if not (p.kind == "tilt" and p.axis == "z") else "tilt (+z)",
            atoms_text=probe_atoms_text(p, idx),
            value=res.value,
            unit=res.unit,
            pinned=p.pinned,
            summary=res.summary,
            indices=list(res.indices),
        )
        for p, res in doc.evaluate_all()
    ]


class ProbesTableModel(QAbstractTableModel):
    """Probe rows: Label, Type, Atoms, Value, Unit, Pin (checkbox) and a delete cell.

    The Value cell of a distance / angle / dihedral probe is editable: a new number is emitted as
    ``value_edited(probe_id, value)`` (queued, after the editor closed) for the window to apply as
    a geometry edit. The row itself is not changed here; the next refresh shows the outcome.
    """

    pin_toggled = Signal(str)
    value_edited = Signal(str, float)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._rows: list[ProbeRow] = []

    def set_rows(self, rows: list[ProbeRow]) -> None:
        if [r.probe_id for r in rows] == [r.probe_id for r in self._rows]:
            self._rows = rows
            if rows:
                self.dataChanged.emit(self.index(0, 0), self.index(len(rows) - 1, len(_PROBE_HEADERS) - 1))
            return
        self.beginResetModel()
        self._rows = rows
        self.endResetModel()

    def row_at(self, row: int) -> ProbeRow | None:
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def row_for_probe(self, probe_id: str) -> int:
        return next((i for i, r in enumerate(self._rows) if r.probe_id == probe_id), -1)

    def delimited_text(self, rows: Sequence[int] | None = None, delimiter: str = "\t") -> str:
        picked = range(len(self._rows)) if rows is None else [r for r in rows if 0 <= r < len(self._rows)]
        header = ["Label", "Type", "Atoms", "Value", "Unit", "Pinned"]
        body = [
            [
                self._rows[r].label,
                self._rows[r].kind,
                self._rows[r].atoms_text,
                format_probe_value(self._rows[r].value, self._rows[r].kind, precise=True),
                self._rows[r].unit,
                "yes" if self._rows[r].pinned else "no",
            ]
            for r in picked
        ]
        return delimited_text(header, body, delimiter)

    def rowCount(self, parent: QModelIndex = _INVALID_INDEX) -> int:  # type: ignore[override]
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent: QModelIndex = _INVALID_INDEX) -> int:  # type: ignore[override]
        return 0 if parent.isValid() else len(_PROBE_HEADERS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = int(Qt.ItemDataRole.DisplayRole)) -> Any:  # type: ignore[override]
        if orientation != Qt.Orientation.Horizontal or not 0 <= section < len(_PROBE_HEADERS):
            return None
        if role == int(Qt.ItemDataRole.DisplayRole):
            return _PROBE_HEADERS[section]
        if role == int(Qt.ItemDataRole.TextAlignmentRole):
            right = section == PROBE_COL_VALUE
            return int((Qt.AlignmentFlag.AlignRight if right else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter)
        return None

    def value_editable(self, row: int) -> bool:
        return False

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:  # type: ignore[override]
        base = super().flags(index)
        if index.isValid() and index.column() == PROBE_COL_PIN:
            return base | Qt.ItemFlag.ItemIsUserCheckable
        return base

    def data(self, index: QModelIndex, role: int = int(Qt.ItemDataRole.DisplayRole)) -> Any:  # type: ignore[override]
        if not index.isValid():
            return None
        r = self.row_at(index.row())
        if r is None:
            return None
        c = index.column()
        if role == int(Qt.ItemDataRole.DisplayRole):
            if c == PROBE_COL_LABEL:
                return r.label
            if c == PROBE_COL_TYPE:
                return r.kind
            if c == PROBE_COL_ATOMS:
                return r.atoms_text
            if c == PROBE_COL_VALUE:
                return format_probe_value(r.value, r.kind) or "—"
            if c == PROBE_COL_UNIT:
                return r.unit
            if c == PROBE_COL_DELETE:
                return "×"
            return None
        if role == int(Qt.ItemDataRole.EditRole) and c == PROBE_COL_VALUE:
            return format_probe_value(r.value, r.kind, precise=True)
        if role == int(Qt.ItemDataRole.CheckStateRole) and c == PROBE_COL_PIN:
            return Qt.CheckState.Checked if r.pinned else Qt.CheckState.Unchecked
        if role == int(Qt.ItemDataRole.TextAlignmentRole):
            if c == PROBE_COL_VALUE:
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if c == PROBE_COL_DELETE:
                return int(Qt.AlignmentFlag.AlignCenter)
            return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        if role == int(Qt.ItemDataRole.ForegroundRole):
            if c == PROBE_COL_DELETE:
                return QColor(PALETTE["danger"])
            if c == PROBE_COL_VALUE and r.value is None:
                return QColor(PALETTE["text_muted"])
        if role == int(Qt.ItemDataRole.ToolTipRole):
            if c == PROBE_COL_DELETE:
                return "Delete probe"
            if c == PROBE_COL_PIN:
                return "Pin as a viewport annotation"
            return r.summary
        return None

    def setData(self, index: QModelIndex, value: Any, role: int = int(Qt.ItemDataRole.EditRole)) -> bool:  # type: ignore[override]
        if index.isValid() and index.column() == PROBE_COL_VALUE and role == int(Qt.ItemDataRole.EditRole):
            return self._set_value(index, value)
        if not index.isValid() or index.column() != PROBE_COL_PIN or role != int(Qt.ItemDataRole.CheckStateRole):
            return False
        r = self.row_at(index.row())
        if r is None:
            return False
        want = value in (Qt.CheckState.Checked, Qt.CheckState.Checked.value)
        if want == r.pinned:
            return False
        r.pinned = want
        self.dataChanged.emit(index, index, [role])
        self.pin_toggled.emit(r.probe_id)
        return True

    def _set_value(self, index: QModelIndex, value: Any) -> bool:
        """Validate a typed Value; emit it once the delegate is done (a refresh may reset the model)."""
        if not self.value_editable(index.row()):
            return False
        r = self.row_at(index.row())
        target = parse_probe_value(value)
        if r is None or target is None:
            return False
        if r.value is not None and abs(target - float(r.value)) <= 1e-9:
            return False
        QTimer.singleShot(0, self, lambda pid=r.probe_id, v=float(target): self.value_edited.emit(pid, v))
        return True


# ---- Views & drawer widget ----


class DrawerTableView(QTableView):
    """Compact dark table; Ctrl+C copies the selected rows (or every row) as TSV with a header."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DataDrawerTable")
        apply_tabular_nums(self)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        vh = self.verticalHeader()
        vh.setVisible(False)
        vh.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        vh.setDefaultSectionSize(ROW_HEIGHT)
        vh.setMinimumSectionSize(ROW_HEIGHT - 2)
        hh = self.horizontalHeader()
        hh.setHighlightSections(False)
        hh.setMinimumSectionSize(36)
        hh.setDefaultSectionSize(84)
        hh.setStretchLastSection(True)

    def selected_rows(self) -> list[int]:
        sm = self.selectionModel()
        return sorted({i.row() for i in sm.selectedRows()}) if sm is not None else []

    def tsv_text(self) -> str:
        """Selected rows (else all rows) as TSV, in table order."""
        model = self.model()
        rows = self.selected_rows()
        if isinstance(model, AtomsTableModel):
            atoms = [model.atom_index_for_row(r) for r in rows] if rows else None
            return model.delimited_text(atoms, "\t")
        if isinstance(model, ProbesTableModel):
            return model.delimited_text(rows or None, "\t")
        if isinstance(model, FramesTableModel):
            return model.delimited_text(rows or None, "\t")
        return ""

    def copy_tsv_to_clipboard(self) -> int:
        """Copy :meth:`tsv_text` to the clipboard; returns the number of data rows copied."""
        text = self.tsv_text()
        if not text:
            return 0
        QApplication.clipboard().setText(text)
        return max(0, text.count("\n") - 1)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_tsv_to_clipboard()
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.state() != QAbstractItemView.State.EditingState:
            current = self.currentIndex()
            if current.isValid() and current.flags() & Qt.ItemFlag.ItemIsEditable and self.edit(current, QAbstractItemView.EditTrigger.EditKeyPressed, event):
                event.accept()
                return
        super().keyPressEvent(event)


class FramesTableModel(QAbstractTableModel):
    """Per-frame trajectory summary table (Frame, Atoms, Energy, ΔE, fmax, Volume, Cell)."""

    _HEADERS: tuple[str, ...] = ("Frame", "Atoms", "Energy (eV)", "ΔE (eV)", "fmax (eV/Å)", "Volume (Å³)", "a / b / c (Å)")

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._rows: list[FrameSummary] = []
        self._e0: float | None = None

    def set_summaries(self, summaries: Sequence[FrameSummary]) -> None:
        self.beginResetModel()
        self._rows = list(summaries)
        self._e0 = self._rows[0].energy if (self._rows and self._rows[0].energy is not None) else None
        self.endResetModel()

    def summary_at(self, row: int) -> FrameSummary | None:
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def delimited_text(self, rows: Sequence[int] | None = None, sep: str = "\t") -> str:
        """Return selected (or all) frame rows as delimited text with a header."""
        if not self._rows:
            return ""
        indices = list(range(len(self._rows))) if rows is None else [int(r) for r in rows if 0 <= int(r) < len(self._rows)]
        out_rows: list[list[str]] = []
        for r in indices:
            out_rows.append([str(self.data(self.index(r, c), Qt.ItemDataRole.DisplayRole) or "") for c in range(len(self._HEADERS))])
        return delimited_text(self._HEADERS, out_rows, sep)

    def rowCount(self, parent: QModelIndex = _INVALID_INDEX) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent: QModelIndex = _INVALID_INDEX) -> int:
        return 0 if parent.isValid() else len(self._HEADERS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal and 0 <= section < len(self._HEADERS):
            return self._HEADERS[section]
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or not (0 <= index.row() < len(self._rows)):
            return None
        s = self._rows[index.row()]
        col = index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            if col == 0:
                return str(s.index)
            if col == 1:
                return str(s.n_atoms)
            if col == 2:
                return "—" if s.energy is None else f"{s.energy:.4f}"
            if col == 3:
                return "—" if (s.energy is None or self._e0 is None) else f"{s.energy - self._e0:+.4f}"
            if col == 4:
                return "—" if s.fmax is None else f"{s.fmax:.4f}"
            if col == 5:
                return "—" if s.volume is None else f"{s.volume:.2f}"
            if col == 6:
                return "—" if s.cell_lengths is None else f"{s.cell_lengths[0]:.2f} / {s.cell_lengths[1]:.2f} / {s.cell_lengths[2]:.2f}"
        if role == Qt.ItemDataRole.TextAlignmentRole and col in (0, 1, 2, 3, 4, 5):
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None


def _small_button(text: str, tooltip: str = "", *, object_name: str = "DrawerAction") -> QPushButton:
    btn = QPushButton(text)
    btn.setObjectName(object_name)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    if tooltip:
        btn.setToolTip(tooltip)
    return btn


class DataDrawer(QFrame):
    """Collapsible bottom drawer with ``Atoms`` and ``Probes`` tabs bound to a :class:`Document`."""

    expanded_changed = Signal(bool)
    atoms_selected = Signal(list)
    select_filtered_requested = Signal(list)
    export_requested = Signal(str)
    probe_add_requested = Signal(str)
    probe_pin_toggled = Signal(str)
    probe_delete_requested = Signal(str)
    probes_clear_requested = Signal()
    probe_activated = Signal(str)
    frame_activated = Signal(int)  # frame index from Frames table double-click

    def __init__(self, document: Document, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DataDrawer")
        self._doc = document
        self._expanded = False
        self._tab = ATOMS_TAB
        self._playing = False
        self._syncing_selection = False
        self._applied_selection: tuple[int, ...] = ()
        self._atoms_revision = -1
        self._atoms_source_path: str | None = None
        self._cn_key: tuple[Any, ...] | None = None
        self._cn_data: dict[str, Any] | None = None
        self._cn_applied_key: tuple[Any, ...] | None = None
        self._filter_text = ""
        self._filter_error = ""
        self._frame_count = 1
        self._bar_height = BAR_HEIGHT
        self._traj_slot_widget: QWidget | None = None
        self._traj_optional_widget: QWidget | None = None
        self.preferred_height = DEFAULT_EXPANDED_HEIGHT

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(REFRESH_INTERVAL_MS)
        self._refresh_timer.timeout.connect(self.refresh_now)
        self._filter_timer = QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.setInterval(FILTER_DEBOUNCE_MS)
        self._filter_timer.timeout.connect(self.apply_filter)
        self._selection_timer = QTimer(self)
        self._selection_timer.setSingleShot(True)
        self._selection_timer.setInterval(SELECTION_EMIT_MS)
        self._selection_timer.timeout.connect(self.emit_table_selection)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_bar())
        self.body = QStackedWidget()
        self.body.setObjectName("DataDrawerBody")
        self.body.addWidget(self._build_atoms_page())
        self.body.addWidget(self._build_probes_page())
        self.body.addWidget(self._build_frames_page())
        root.addWidget(self.body, 1)
        self._apply_expanded_geometry()
        self._update_bar()

    def set_document(self, document: Document) -> None:
        """Rebind the drawer to another open :class:`Document` (multi-document tab switch/open/close)."""
        if self._doc is document:
            return
        self._refresh_timer.stop()
        self._filter_timer.stop()
        self._selection_timer.stop()
        self._doc = document
        self._atoms_revision = -1
        self._atoms_source_path = None
        self._cn_key = None
        self._cn_data = None
        self._cn_applied_key = None
        self._applied_selection = ()
        self._filter_text = ""
        self._filter_error = ""
        self._frame_count = 1
        if hasattr(self, "filter_edit"):
            prev = self.filter_edit.blockSignals(True)
            self.filter_edit.setText("")
            self.filter_edit.blockSignals(prev)
        if self.atoms_model.filter_active:
            self.atoms_model.set_filter(None)
        self._show_filter_error("")
        self._update_badge()
        self._update_bar()
        if self._expanded:
            self.refresh_now()

    # -- construction --

    def _build_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("DataDrawerBar")
        bar.setFixedHeight(self._bar_height)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(4, 0, 6, 0)
        lay.setSpacing(3)
        self._bar = bar
        self._bar_layout = lay
        self.btn_chevron = QToolButton()
        self.btn_chevron.setObjectName("DrawerChevron")
        self.btn_chevron.setAutoRaise(True)
        self.btn_chevron.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_chevron.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_chevron.clicked.connect(self.toggle_expanded)
        lay.addWidget(self.btn_chevron)
        self.pill_atoms = _small_button("Atoms (0)", "Per-atom table", object_name="DrawerTabPill")
        self.pill_probes = _small_button("Probes (0)", "Live distance / angle / dihedral / tilt probes", object_name="DrawerTabPill")
        self.pill_frames = _small_button("Frames (1)", "Trajectory frame energies, fmax & volume jump table", object_name="DrawerTabPill")
        self._pill_group = QButtonGroup(self)
        self._pill_group.setExclusive(True)
        self._tab_pills = {
            ATOMS_TAB: self.pill_atoms,
            PROBES_TAB: self.pill_probes,
            FRAMES_TAB: self.pill_frames,
        }
        for tab, pill in self._tab_pills.items():
            pill.setCheckable(True)
            self._pill_group.addButton(pill)
            pill.clicked.connect(lambda _c=False, t=tab: self._on_pill_clicked(t))
        self.pill_atoms.setChecked(True)
        self._frames_sep: QLabel | None = None
        for i, tab in enumerate(_DRAWER_TABS):
            if i > 0:
                sep = QLabel("·")
                sep.setObjectName("DrawerHint")
                lay.addWidget(sep)
                if tab == FRAMES_TAB:
                    self._frames_sep = sep
            lay.addWidget(self._tab_pills[tab])
        self._traj_sep = QFrame(bar)
        self._traj_sep.setFixedSize(1, 16)
        self._traj_sep.setStyleSheet("background: rgba(255, 255, 255, 0.12); border: none;")
        self._traj_sep.hide()
        lay.addWidget(self._traj_sep)
        self._bar_stretch = QWidget(bar)
        self._bar_stretch.setStyleSheet("background: transparent;")
        self._bar_stretch.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        lay.addWidget(self._bar_stretch, 1)
        self.lbl_hint = QLabel("Ctrl+J")
        self.lbl_hint.setObjectName("DrawerHint")
        self.lbl_hint.setToolTip("Toggle the data drawer")
        lay.addWidget(self.lbl_hint)
        return bar

    def collapsed_bar_height(self) -> int:
        return int(self._bar_height)

    def set_ui_scale(self, scale: float) -> None:
        from atmos_studio.qt_gui.theme import normalize_ui_scale

        s = normalize_ui_scale(scale)
        self._bar_height = BAR_HEIGHT if abs(s - 1.0) < 0.02 else max(BAR_HEIGHT, round(34 * s))
        if hasattr(self, "_bar") and self._bar is not None:
            self._bar.setFixedHeight(self._bar_height)
        self._apply_expanded_geometry()
        self._sync_inline_traj_density()

    def set_inline_traj_widget(self, widget: QWidget, *, optional_widget: QWidget | None = None) -> None:
        """Mount trajectory playback controls inline on the right half of the drawer bar."""
        if self._traj_slot_widget is widget:
            self._traj_optional_widget = optional_widget
            self._sync_inline_traj_density()
            return
        if self._traj_slot_widget is not None:
            self._bar_layout.removeWidget(self._traj_slot_widget)
        self._traj_slot_widget = widget
        self._traj_optional_widget = optional_widget
        widget.setParent(self._bar)
        idx = self._bar_layout.indexOf(self._bar_stretch)
        self._bar_layout.insertWidget(max(0, idx), widget, 1)
        self.set_inline_traj_visible(not widget.isHidden())

    def set_inline_traj_visible(self, visible: bool) -> None:
        vis = bool(visible)
        if self._traj_slot_widget is not None:
            self._traj_slot_widget.setVisible(vis)
        self._traj_sep.setVisible(vis)
        self._bar_stretch.setVisible(not vis)
        self.lbl_hint.setVisible(not vis)
        self._sync_inline_traj_density()

    def _sync_inline_traj_density(self) -> None:
        """Hide optional inline bond-mode combo when narrow widths would cramp the trajectory slider."""
        traj = self._traj_slot_widget
        opt = self._traj_optional_widget
        if traj is None or opt is None or traj.isHidden():
            return
        bar_w = int(self._bar.width()) if hasattr(self, "_bar") and self._bar is not None else int(self.width())
        if bar_w <= 0:
            return
        bar_lay = getattr(self, "_bar_layout", None)
        if bar_lay is not None:
            bm = bar_lay.contentsMargins()
            bsp = max(0, bar_lay.spacing())
            left_w = bm.left() + bm.right()
            n_bar = 0
            for i in range(bar_lay.count()):
                item = bar_lay.itemAt(i)
                w_it = item.widget() if item is not None else None
                if w_it is None or w_it.isHidden():
                    continue
                n_bar += 1
                if w_it is not traj:
                    left_w += max(0, int(item.sizeHint().width()))
            left_w += bsp * max(0, n_bar - 1)
        else:
            left_w = 18 + int(self.btn_chevron.sizeHint().width())
            for tab in _DRAWER_TABS:
                pill = self._tab_pills[tab]
                if not pill.isHidden():
                    left_w += int(pill.sizeHint().width()) + 14
        traj_lay = traj.layout()
        fixed_with_opt = 0
        if traj_lay is not None:
            m = traj_lay.contentsMargins()
            sp = max(0, traj_lay.spacing())
            fixed_with_opt += m.left() + m.right()
            n_items = 0
            for i in range(traj_lay.count()):
                item = traj_lay.itemAt(i)
                w_it = item.widget() if item is not None else None
                if w_it is None:
                    continue
                if w_it is opt:
                    opt_w = max(0, opt.minimumWidth(), int(opt.sizeHint().width()))
                    fixed_with_opt += min(opt_w, opt.maximumWidth())
                    n_items += 1
                elif not w_it.isHidden():
                    if traj_lay.stretch(i) == 0:
                        fixed_with_opt += max(0, int(item.sizeHint().width()))
                    n_items += 1
            fixed_with_opt += sp * max(0, n_items - 1)
        avail_slider_with_opt = bar_w - left_w - fixed_with_opt
        want_opt = avail_slider_with_opt >= 96
        if opt.isHidden() == want_opt:
            opt.setVisible(want_opt)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._sync_inline_traj_density()

    def _build_atoms_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(8, 4, 8, 6)
        v.setSpacing(4)
        tools = QHBoxLayout()
        tools.setSpacing(6)
        self.filter_edit = QLineEdit()
        self.filter_edit.setObjectName("DrawerFilter")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.setPlaceholderText("Filter atoms, e.g. elem=O & cn<3, z>10, within(sel, 3.0)")
        self.filter_edit.returnPressed.connect(self.apply_filter)
        self.filter_edit.textChanged.connect(lambda _t: self._filter_timer.start())
        tools.addWidget(self.filter_edit, 1)
        self.lbl_badge = QLabel("")
        self.lbl_badge.setObjectName("DrawerBadge")
        self.lbl_badge.hide()
        tools.addWidget(self.lbl_badge)
        self.btn_select_filtered = _small_button("Select Filtered", "Select the filtered atoms in the viewport")
        self.btn_select_filtered.setEnabled(False)
        self.btn_select_filtered.clicked.connect(self._on_select_filtered)
        tools.addWidget(self.btn_select_filtered)
        self.btn_cart = _small_button("Cart", "Cartesian X / Y / Z (Å)", object_name="DrawerSegment")
        self.btn_frac = _small_button("Frac", "Fractional a / b / c", object_name="DrawerSegment")
        self._coord_group = QButtonGroup(self)
        self._coord_group.setExclusive(True)
        for btn in (self.btn_cart, self.btn_frac):
            btn.setCheckable(True)
            self._coord_group.addButton(btn)
            tools.addWidget(btn)
        self.btn_cart.setChecked(True)
        self.btn_cart.clicked.connect(lambda _c=False: self.set_coord_mode("cart"))
        self.btn_frac.clicked.connect(lambda _c=False: self.set_coord_mode("frac"))
        self.btn_export_atoms = _small_button("Export CSV", "Export the visible rows as CSV")
        self.btn_export_atoms.clicked.connect(lambda _c=False: self.export_requested.emit(ATOMS_TAB))
        tools.addWidget(self.btn_export_atoms)
        v.addLayout(tools)
        self.lbl_filter_error = QLabel("")
        self.lbl_filter_error.setObjectName("DrawerError")
        self.lbl_filter_error.setWordWrap(True)
        self.lbl_filter_error.hide()
        v.addWidget(self.lbl_filter_error)
        self.atoms_model = AtomsTableModel(self)
        self.atoms_view = DrawerTableView()
        self.atoms_view.setModel(self.atoms_model)
        # No indicator before enabling sorting, so rows start in natural (display index) order
        self.atoms_view.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.atoms_view.setSortingEnabled(True)
        self.atoms_view.selectionModel().selectionChanged.connect(self._on_atoms_view_selection_changed)
        v.addWidget(self.atoms_view, 1)
        return page

    def _build_probes_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(8, 4, 8, 6)
        v.setSpacing(4)
        tools = QHBoxLayout()
        tools.setSpacing(6)
        self.btn_add_probe = _small_button("+ Add from Selection", "2 atoms: distance, 3: angle, 4: dihedral")
        self.btn_add_probe.clicked.connect(lambda _c=False: self.probe_add_requested.emit(""))
        tools.addWidget(self.btn_add_probe)
        self.btn_add_tilt = _small_button("+ Tilt (2 atoms)", "Angle of the bond from the cell c axis (+z without a cell)")
        self.btn_add_tilt.clicked.connect(lambda _c=False: self.probe_add_requested.emit("tilt"))
        tools.addWidget(self.btn_add_tilt)
        tools.addStretch(1)
        self.btn_export_probes = _small_button("Export CSV", "Export probe values of the current frame as CSV")
        self.btn_export_probes.clicked.connect(lambda _c=False: self.export_requested.emit(PROBES_TAB))
        tools.addWidget(self.btn_export_probes)
        self.btn_clear_probes = _small_button("Clear All", "Delete every probe")
        self.btn_clear_probes.clicked.connect(lambda _c=False: self.probes_clear_requested.emit())
        tools.addWidget(self.btn_clear_probes)
        v.addLayout(tools)
        self.probes_model = ProbesTableModel(self)
        self.probes_model.pin_toggled.connect(self.probe_pin_toggled.emit)
        self.probes_view = DrawerTableView()
        self.probes_view.setModel(self.probes_model)
        self.probes_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        hh = self.probes_view.horizontalHeader()
        hh.setStretchLastSection(False)
        hh.setSectionResizeMode(PROBE_COL_ATOMS, QHeaderView.ResizeMode.Stretch)
        for col, width in ((PROBE_COL_LABEL, 140), (PROBE_COL_TYPE, 78), (PROBE_COL_VALUE, 92), (PROBE_COL_UNIT, 54), (PROBE_COL_PIN, 48), (PROBE_COL_DELETE, 30)):
            hh.resizeSection(col, width)
        self.probes_view.clicked.connect(self._on_probe_clicked)
        v.addWidget(self.probes_view, 1)
        self.lbl_probes_empty = QLabel("Select 2–4 atoms in the viewport, then click “+ Add from Selection”.")
        self.lbl_probes_empty.setObjectName("DrawerHint")
        self.lbl_probes_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_probes_empty.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        v.addWidget(self.lbl_probes_empty, 1)
        return page

    def _build_frames_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(8, 4, 8, 6)
        v.setSpacing(4)
        tools = QHBoxLayout()
        tools.setSpacing(6)
        self.lbl_frames_hint = QLabel("Double-click a frame row to jump")
        self.lbl_frames_hint.setObjectName("DrawerHint")
        tools.addWidget(self.lbl_frames_hint, 1)
        self.btn_export_frames = _small_button("Export CSV", "Export frame summary table as CSV")
        self.btn_export_frames.clicked.connect(lambda _c=False: self.export_requested.emit(FRAMES_TAB))
        tools.addWidget(self.btn_export_frames)
        v.addLayout(tools)
        self.frames_model = FramesTableModel(self)
        self.frames_view = DrawerTableView()
        self.frames_view.setModel(self.frames_model)
        self.frames_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.frames_view.doubleClicked.connect(self._on_frame_row_double_clicked)
        v.addWidget(self.frames_view, 1)
        return page

    def set_frame_summaries(self, summaries: Sequence[FrameSummary], *, current_index: int = 0) -> None:
        self._frame_count = max(1, len(summaries))
        self.frames_model.set_summaries(summaries)
        self.btn_export_frames.setEnabled(bool(summaries))
        self.set_current_frame(current_index)
        self._update_bar()

    def set_current_frame(self, current_index: int) -> None:
        """Highlight *current_index* in the Frames table without resetting the model or scroll."""
        if 0 <= current_index < self.frames_model.rowCount():
            self.frames_view.selectRow(current_index)

    def _on_frame_row_double_clicked(self, index: QModelIndex) -> None:
        summary = self.frames_model.summary_at(index.row())
        if summary is not None:
            self.frame_activated.emit(summary.index)

    # -- expand / collapse --

    @property
    def expanded(self) -> bool:
        return self._expanded

    @property
    def current_tab(self) -> str:
        return self._tab

    def set_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self._apply_expanded_geometry()
        if expanded:
            self.refresh_now()
            if self._tab == ATOMS_TAB and self.filter_edit.text().strip() != self._filter_text:
                self.apply_filter()
        else:
            self._refresh_timer.stop()
            self._filter_timer.stop()
            self._selection_timer.stop()
        self.expanded_changed.emit(expanded)

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)

    def set_tab(self, tab: str) -> None:
        self._tab = tab if tab in _DRAWER_TABS else ATOMS_TAB
        self.body.setCurrentIndex(_DRAWER_TABS.index(self._tab))
        self._tab_pills[self._tab].setChecked(True)
        if self._expanded:
            self.refresh_now()

    def _on_pill_clicked(self, tab: str) -> None:
        if self._expanded and tab == self._tab:
            self.set_expanded(False)
            return
        self.set_tab(tab)
        self.set_expanded(True)

    def _apply_expanded_geometry(self) -> None:
        self.body.setVisible(self._expanded)
        bh = int(self._bar_height)
        if self._expanded:
            self.setMinimumHeight(MIN_EXPANDED_HEIGHT)
            self.setMaximumHeight(_QT_MAX_HEIGHT)
        else:
            self.setMinimumHeight(bh)
            self.setMaximumHeight(bh)
        self.btn_chevron.setArrowType(Qt.ArrowType.DownArrow if self._expanded else Qt.ArrowType.UpArrow)
        self.btn_chevron.setToolTip("Collapse data drawer (Ctrl+J)" if self._expanded else "Expand data drawer (Ctrl+J)")
        self.setProperty("expanded", "true" if self._expanded else "false")

    # -- refresh --

    def schedule_refresh(self, *, playing: bool = False) -> None:
        """Note a document change; collapsed drawers only update their counts."""
        self._playing = bool(playing)
        self._update_bar()
        if self._expanded and not self._refresh_timer.isActive():
            self._refresh_timer.start()

    def refresh_now(self) -> None:
        self._refresh_timer.stop()
        self._update_bar()
        if not self._expanded:
            return
        doc = self._doc
        if self._tab == ATOMS_TAB:
            self.ensure_atoms_current()
            if not self._playing:
                self.ensure_cn()
            self.apply_selection(doc.selection)
        rows = probe_rows(doc)
        self.probes_model.set_rows(rows)
        has_rows = bool(rows)
        self.probes_view.setVisible(has_rows)
        self.lbl_probes_empty.setVisible(not has_rows)
        self.btn_clear_probes.setEnabled(has_rows)
        self.btn_export_probes.setEnabled(has_rows)

    def ensure_atoms_current(self) -> None:
        """Reload the Atoms model when the document structure changed (re-running an active filter)."""
        if self._atoms_revision == self._doc.revision:
            return
        prev_src = self._atoms_source_path
        cur_src = self._doc.source_path
        self._atoms_source_path = cur_src
        if prev_src and cur_src and prev_src != cur_src and (self._filter_text or self.filter_edit.text()):
            self._filter_timer.stop()
            self._filter_text = ""
            self.filter_edit.blockSignals(True)
            self.filter_edit.setText("")
            self.filter_edit.blockSignals(False)
            self._show_filter_error("")
        self._atoms_revision = self._doc.revision
        self._selection_timer.stop()
        self.atoms_model.set_structure(self._doc.structure)
        self._sync_coord_buttons()
        self._sync_sort_indicator()
        if not self._playing:
            self.ensure_cn()
        if self._filter_text:
            if not (self._playing and "cn" in self._filter_text.lower() and self.cn_data() is None):
                self._run_filter(self._filter_text, quiet=True)
            else:
                self._update_badge()
        else:
            self._update_badge()

    def _sync_sort_indicator(self) -> None:
        col, order = self.atoms_model.sort_indicator()
        hdr = self.atoms_view.horizontalHeader()
        hdr.blockSignals(True)
        try:
            hdr.setSortIndicator(col, order)
        finally:
            hdr.blockSignals(False)

    def _update_bar(self) -> None:
        self.pill_atoms.setText(f"Atoms ({real_atom_count(self._doc.structure)})")
        self.pill_probes.setText(f"Probes ({len(self._doc.probes)})")
        n_fr = max(int(getattr(self._doc, "n_frames", 1) or 1), int(self._frame_count))
        self.pill_frames.setText(f"Frames ({n_fr})")
        has_multi = n_fr > 1
        self.pill_frames.setVisible(has_multi)
        if getattr(self, "_frames_sep", None) is not None:
            self._frames_sep.setVisible(has_multi)
        if not has_multi and self._tab == FRAMES_TAB:
            self.set_tab(ATOMS_TAB)
        self._sync_inline_traj_density()

    def _sync_coord_buttons(self) -> None:
        self.btn_frac.setEnabled(self.atoms_model.has_fractional)
        (self.btn_frac if self.atoms_model.coord_mode() == "frac" else self.btn_cart).setChecked(True)

    def set_coord_mode(self, mode: str) -> str:
        out = self.atoms_model.set_coord_mode(mode)
        self._sync_coord_buttons()
        self._sync_sort_indicator()
        return out

    # -- coordination numbers --

    def _cn_cache_key(self) -> tuple[Any, ...]:
        rules = self._doc.bond_rules.to_dict()
        return (self._atoms_revision, repr(sorted(rules.items())))

    def cn_data(self) -> dict[str, Any] | None:
        """Cached CN result for the current structure (``None`` until computed)."""
        return self._cn_data if self._cn_key == self._cn_cache_key() else None

    def ensure_cn(self) -> None:
        """Compute (or reuse) coordination numbers for the current structure and bond rules."""
        if self.atoms_model.n_atoms == 0:
            return
        key = self._cn_cache_key()
        if self._cn_key != key or self._cn_data is None:
            self._cn_data = compute_coordination_numbers(self.atoms_model.structure or {}, bond_rules=self._doc.bond_rules)
            self._cn_key = key
        if self._cn_applied_key != key:
            self.atoms_model.set_cn(self._cn_data.get("cn"))
            self._cn_applied_key = key

    # -- filter --

    def apply_filter(self) -> None:
        """Evaluate the filter box now (Enter or after the typing pause)."""
        self._filter_timer.stop()
        self._run_filter(self.filter_edit.text().strip(), quiet=False)

    def _run_filter(self, text: str, *, quiet: bool) -> None:
        if not text:
            self._filter_text = ""
            self._show_filter_error("")
            if self.atoms_model.filter_active:
                self.atoms_model.set_filter(None)
                self._reapply_selection()
            self._update_badge()
            return
        try:
            matches = query_atoms(
                self.atoms_model.structure,
                text,
                selected=self._doc.selection,
                cn_data=self.cn_data(),
                bond_rules=self._doc.bond_rules,
            )
        except ValueError as exc:
            self._show_filter_error(str(exc))
            self._update_badge()
            return
        self._filter_text = text
        self._show_filter_error("")
        self.atoms_model.set_filter(matches)
        self._reapply_selection()
        self._update_badge()

    def _show_filter_error(self, message: str) -> None:
        self._filter_error = message
        self.lbl_filter_error.setText(message)
        self.lbl_filter_error.setVisible(bool(message))
        self.filter_edit.setProperty("invalid", "true" if message else "false")
        self.filter_edit.style().unpolish(self.filter_edit)
        self.filter_edit.style().polish(self.filter_edit)

    @property
    def filter_error(self) -> str:
        return self._filter_error

    def _update_badge(self) -> None:
        active = self.atoms_model.filter_active
        self.lbl_badge.setVisible(active)
        self.btn_select_filtered.setEnabled(active and self.atoms_model.rowCount() > 0)
        if active:
            self.lbl_badge.setText(f"{self.atoms_model.rowCount()} / {self.atoms_model.n_atoms}")

    @property
    def badge_text(self) -> str:
        return self.lbl_badge.text() if self.atoms_model.filter_active else ""

    def _on_select_filtered(self) -> None:
        if self.atoms_model.filter_active:
            self.select_filtered_requested.emit(self.atoms_model.visible_atom_indices())

    # -- selection sync --

    def apply_selection(self, atom_indices: Sequence[int]) -> None:
        """Mirror the viewport selection into the Atoms table (no signals are emitted back)."""
        if self._selection_timer.isActive():
            return  # a table selection is about to be sent to the viewport; it wins
        sel = tuple(int(i) for i in atom_indices)
        changed = set(sel) != set(self._applied_selection)
        self._applied_selection = sel
        self._select_rows(sel)
        if changed and sel:
            first_row = next((r for r in (self.atoms_model.row_for_atom(a) for a in sel) if r >= 0), -1)
            if first_row >= 0:
                self.atoms_view.scrollTo(self.atoms_model.index(first_row, 0), QAbstractItemView.ScrollHint.EnsureVisible)

    def _reapply_selection(self) -> None:
        self._select_rows(self._applied_selection)

    def _select_rows(self, atoms: Sequence[int]) -> None:
        sm = self.atoms_view.selectionModel()
        rows = sorted(r for r in (self.atoms_model.row_for_atom(a) for a in atoms) if r >= 0)
        last_col = max(0, self.atoms_model.columnCount() - 1)
        sel = QItemSelection()
        start = prev = None
        for r in rows:
            if start is None:
                start = prev = r
            elif r == prev + 1:
                prev = r
            else:
                sel.select(self.atoms_model.index(start, 0), self.atoms_model.index(prev, last_col))
                start = prev = r
        if start is not None:
            sel.select(self.atoms_model.index(start, 0), self.atoms_model.index(prev, last_col))
        self._syncing_selection = True
        try:
            sm.select(sel, QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows)
        finally:
            self._syncing_selection = False

    def _on_atoms_view_selection_changed(self, *_args: Any) -> None:
        if self._syncing_selection:
            return
        self._selection_timer.start()

    def table_selected_atoms(self) -> list[int]:
        return [a for a in (self.atoms_model.atom_index_for_row(r) for r in self.atoms_view.selected_rows()) if a >= 0]

    def emit_table_selection(self) -> None:
        """Send the Atoms-table selection to the viewport now."""
        self._selection_timer.stop()
        atoms = self.table_selected_atoms()
        self._applied_selection = tuple(atoms)
        self.atoms_selected.emit(atoms)

    # -- probes --

    def _on_probe_clicked(self, index: QModelIndex) -> None:
        row = self.probes_model.row_at(index.row())
        if row is None or index.column() == PROBE_COL_PIN:
            return
        if index.column() == PROBE_COL_DELETE:
            self.probe_delete_requested.emit(row.probe_id)
            return
        self.probe_activated.emit(row.probe_id)

    def select_probe_row(self, probe_id: str) -> None:
        row = self.probes_model.row_for_probe(probe_id)
        if row >= 0:
            self.probes_view.selectRow(row)
            self.probes_view.scrollTo(self.probes_model.index(row, 0))

    def stop_timers(self) -> None:
        for tmr in (self._refresh_timer, self._filter_timer, self._selection_timer):
            tmr.stop()
