"""Qt-free workbench document: active structure, selection, bond rules, color-by settings, probes, pipeline and edits.

The L1 edit journal (:mod:`atmos_studio.core.edit_journal`) lives next to the displayed structure:
:attr:`Document.base_unit_structure` is the unexpanded source frame (L0), :attr:`Document.unit_structure`
the result of replaying :attr:`Document.edit_journal` on it. Probes whose atoms an edit deletes move to
:attr:`Document.orphaned_probes` and come back when undo restores those atoms. Without edits none of this
runs.

The analysis pipeline (:mod:`atmos_studio.core.pipeline`) is an ordered list of ``compute`` /
``select`` steps evaluated on the unit cell before Boundary/Wrap/Unwrap expansion and ``slice``
steps evaluated on the displayed structure. An empty pipeline costs nothing.

A :class:`Probe` is a live geometric measurement (distance, angle, dihedral or tilt) whose atoms are
anchored by ``(uid, image_shift)`` instead of display indices, so it keeps measuring the same atoms
when Boundary/Supercell, Wrap/Unwrap or the trajectory frame changes the displayed structure.

Anchors resolve against a structure in three steps: the exact ``(uid, shift)`` copy, else the home
copy ``(uid, (0, 0, 0))``, else the lowest-index copy of ``uid``. An anchor whose uid is absent makes
the probe value ``None``.

Distances and angles use the periodic minimum-image convention when the structure carries a cell,
matching the viewport measurement HUD and pinned annotations.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import io
import math
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

import numpy as np

from atmos_studio.convert import structure_image_shifts, structure_uids
from atmos_studio.core.color_by import ColorByConfig
from atmos_studio.core.edit_journal import (
    CommandUndoStack,
    DEFAULT_LAYER_ID,
    EditOp,
    EditResult,
    apply_edit_op,
    edit_ops_from_dicts,
    replay_edit_journal_with_diagnostics,
    require_single_frame,
)
from atmos_studio.core.pipeline import (
    PipelineResult,
    PipelineStep,
    evaluate_l2a,
    evaluate_l2b,
    pipeline_from_dicts,
    step_to_dict,
)
from atmos_studio.core.topology import BondRules

Shift = tuple[int, int, int]
AtomAnchor = tuple[int, Shift]

HOME_SHIFT: Shift = (0, 0, 0)
PROBE_ARITY: dict[str, int] = {"distance": 2, "angle": 3, "dihedral": 4, "tilt": 2}
PROBE_KINDS: tuple[str, ...] = tuple(PROBE_ARITY)
PROBE_UNITS: dict[str, str] = {"distance": "Å", "angle": "°", "dihedral": "°", "tilt": "°"}
KIND_FOR_ATOM_COUNT: dict[int, str] = {2: "distance", 3: "angle", 4: "dihedral"}
# Tilt reference axis: "c" = cell c axis (global +z when the structure has no cell), "z" = global +z
TILT_AXES: tuple[str, ...] = ("c", "z")
PROBE_EXPORT_HEADER: tuple[str, ...] = ("id", "label", "type", "atoms", "value", "unit", "pinned")

_EPS = 1e-9


# ---- Anchors ----


def normalize_anchor(raw: Any) -> AtomAnchor:
    """Coerce ``(uid, (ix, iy, iz))``, ``[uid, [ix, iy, iz]]`` or a bare uid into an anchor tuple."""
    if isinstance(raw, (int, np.integer)) and not isinstance(raw, bool):
        return (int(raw), HOME_SHIFT)
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        uid_raw, shift_raw = raw
        if isinstance(uid_raw, bool):
            raise ValueError(f"Invalid atom anchor {raw!r}")
        if isinstance(shift_raw, (list, tuple, np.ndarray)) and len(shift_raw) == 3:
            try:
                return (int(uid_raw), (int(shift_raw[0]), int(shift_raw[1]), int(shift_raw[2])))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid atom anchor {raw!r}") from exc
    raise ValueError(f"Atom anchor must be (uid, (ix, iy, iz)), got {raw!r}")


class AnchorIndex:
    """Two-way lookup between display indices and ``(uid, image_shift)`` anchors of one structure."""

    def __init__(self, structure: Mapping[str, Any] | None) -> None:
        payload = dict(structure) if isinstance(structure, Mapping) else {}
        self.symbols: list[str] = [str(s) for s in payload.get("symbols", []) or []]
        n = len(self.symbols)
        self.uids = np.asarray(structure_uids(payload), dtype=np.int64).reshape(n)
        shifts = structure_image_shifts(payload)
        self.image_shifts = (
            np.asarray(shifts, dtype=np.int64).reshape(n, 3) if n else np.zeros((0, 3), dtype=np.int64)
        )
        self._exact: dict[AtomAnchor, int] | None = None
        self._home: dict[int, int] = {}
        self._first: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.symbols)

    @property
    def has_images(self) -> bool:
        """True when any displayed atom is a periodic copy (non-zero image shift)."""
        return bool(self.image_shifts.size and np.any(self.image_shifts != 0))

    def anchor(self, index: int) -> AtomAnchor:
        i = int(index)
        if not 0 <= i < len(self.symbols):
            raise ValueError(f"Atom index {i} is out of range for {len(self.symbols)} atoms")
        s = self.image_shifts[i]
        return (int(self.uids[i]), (int(s[0]), int(s[1]), int(s[2])))

    def _build(self) -> dict[AtomAnchor, int]:
        exact: dict[AtomAnchor, int] = {}
        for j, (uid, s) in enumerate(zip(self.uids.tolist(), self.image_shifts.tolist())):
            key = (int(uid), (int(s[0]), int(s[1]), int(s[2])))
            exact.setdefault(key, j)
            self._first.setdefault(key[0], j)
            if key[1] == HOME_SHIFT:
                self._home.setdefault(key[0], j)
        self._exact = exact
        return exact

    def resolve(self, anchor: AtomAnchor) -> int | None:
        """Display index of ``anchor``: exact copy, else home copy, else first copy, else ``None``."""
        exact = self._exact if self._exact is not None else self._build()
        uid, shift = anchor
        j = exact.get((uid, shift))
        if j is None:
            j = self._home.get(uid)
        if j is None:
            j = self._first.get(uid)
        return j

    def anchor_text(self, anchor: AtomAnchor) -> str:
        """Compact ``Elem<uid>`` tag (``Pt59``), with ``[ix,iy,iz]`` appended for periodic copies."""
        uid, shift = anchor
        j = self.resolve(anchor)
        elem = self.symbols[j] if j is not None else "?"
        tag = f"{elem}{uid}"
        if shift != HOME_SHIFT:
            tag += f"[{shift[0]},{shift[1]},{shift[2]}]"
        return tag


# ---- Probes ----


@dataclass
class Probe:
    """A live measurement over 2-4 anchored atoms."""

    id: str
    kind: str
    atoms: list[AtomAnchor]
    pinned: bool = False
    label: str = ""
    axis: str = "c"

    def __post_init__(self) -> None:
        self.id = str(self.id or "").strip()
        if not self.id:
            raise ValueError("Probe id must be a non-empty string")
        self.kind = str(self.kind or "").strip().lower()
        if self.kind not in PROBE_ARITY:
            raise ValueError(f"Unknown probe kind {self.kind!r}; expected one of {PROBE_KINDS}")
        self.atoms = [normalize_anchor(a) for a in self.atoms]
        need = PROBE_ARITY[self.kind]
        if len(self.atoms) != need:
            raise ValueError(f"A {self.kind} probe needs {need} atoms, got {len(self.atoms)}")
        self.axis = str(self.axis or "c").strip().lower()
        if self.axis not in TILT_AXES:
            raise ValueError(f"Unknown tilt axis {self.axis!r}; expected one of {TILT_AXES}")
        self.pinned = bool(self.pinned)
        self.label = str(self.label or "").strip()

    @property
    def unit(self) -> str:
        return PROBE_UNITS[self.kind]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "atoms": [[uid, list(shift)] for uid, shift in self.atoms],
            "pinned": self.pinned,
            "label": self.label,
        }
        if self.kind == "tilt":
            out["axis"] = self.axis
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Probe":
        if not isinstance(data, Mapping):
            raise ValueError(f"Probe entry must be a mapping, got {type(data).__name__}")
        raw_atoms = data.get("atoms")
        if not isinstance(raw_atoms, (list, tuple)):
            raise ValueError("Probe entry needs an 'atoms' list")
        return cls(
            id=str(data.get("id") or ""),
            kind=str(data.get("kind") or data.get("type") or ""),
            atoms=list(raw_atoms),
            pinned=bool(data.get("pinned", False)),
            label=str(data.get("label") or ""),
            axis=str(data.get("axis") or "c"),
        )


class ProbeValue(NamedTuple):
    """Result of :func:`evaluate_probe` (unpacks as ``value, unit, indices, summary``)."""

    value: float | None
    unit: str
    indices: list[int]
    summary: str


def probes_to_dicts(probes: Iterable[Probe]) -> list[dict[str, Any]]:
    return [p.to_dict() for p in probes]


def probes_from_dicts(data: Any) -> list[Probe]:
    """Rebuild probes from :func:`probes_to_dicts` output; malformed or duplicate-id entries are skipped."""
    out: list[Probe] = []
    seen: set[str] = set()
    if not isinstance(data, (list, tuple)):
        return out
    for item in data:
        try:
            probe = Probe.from_dict(item)
        except (TypeError, ValueError):
            continue
        if probe.id in seen:
            continue
        seen.add(probe.id)
        out.append(probe)
    return out


def _cell_and_pbc(structure: Mapping[str, Any]) -> tuple[np.ndarray | None, Any]:
    if not structure.get("has_cell") or structure.get("cell") is None:
        return None, None
    try:
        cell = np.asarray(structure["cell"], dtype=np.float64).reshape(3, 3)
    except (TypeError, ValueError):
        return None, None
    if not np.all(np.isfinite(cell)):
        return None, None
    return cell, structure.get("pbc")


def _tilt_axis_vector(axis: str, cell: np.ndarray | None) -> np.ndarray:
    if axis == "c" and cell is not None:
        c_vec = cell[2]
        c_len = float(np.linalg.norm(c_vec))
        if math.isfinite(c_len) and c_len > _EPS:
            return c_vec / c_len
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _clipped_acos_deg(cos_v: float) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_v))))


def measure_geometry(
    kind: str,
    points: Sequence[Any],
    *,
    cell: Any = None,
    pbc: Any = None,
    axis: str = "c",
) -> float | None:
    """Measure ``kind`` over Cartesian ``points``; ``None`` for zero-length or collinear (undefined) geometry.

    ``distance`` in Å; ``angle`` (0..180), ``dihedral`` (signed, -180..180) and ``tilt`` (0..180) in degrees.
    Tilt is the angle of ``p1 - p0`` from the cell c axis (``axis="c"``, +z without a cell) or +z.
    """
    from atmos_studio.viewport3d import minimum_image_vector

    k = str(kind).strip().lower()
    if k not in PROBE_ARITY or len(points) != PROBE_ARITY[k]:
        raise ValueError(f"{kind!r} needs {PROBE_ARITY.get(k, '?')} points, got {len(points)}")
    pts = [np.asarray(p, dtype=np.float64).reshape(3) for p in points]
    if not all(np.all(np.isfinite(p)) for p in pts):
        return None
    cell_arr = None if cell is None else np.asarray(cell, dtype=np.float64).reshape(3, 3)
    if cell_arr is not None and not np.all(np.isfinite(cell_arr)):
        cell_arr = None

    def disp(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return minimum_image_vector(a, b, cell_arr, pbc)

    out: float | None
    if k == "distance":
        d = float(np.linalg.norm(disp(pts[0], pts[1])))
        out = d if d > _EPS else None
    elif k == "tilt":
        vec = disp(pts[0], pts[1])
        v_len = float(np.linalg.norm(vec))
        if v_len <= _EPS:
            return None
        out = _clipped_acos_deg(float(np.dot(vec, _tilt_axis_vector(axis, cell_arr)) / v_len))
    elif k == "angle":
        v1 = disp(pts[1], pts[0])
        v2 = disp(pts[1], pts[2])
        d1, d2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if d1 <= _EPS or d2 <= _EPS:
            return None
        out = _clipped_acos_deg(float(np.dot(v1, v2) / (d1 * d2)))
    else:
        b0 = disp(pts[1], pts[0])
        b1 = disp(pts[1], pts[2])
        b2 = disp(pts[2], pts[3])
        b1_len = float(np.linalg.norm(b1))
        if b1_len <= _EPS:
            return None
        b1_u = b1 / b1_len
        v = b0 - np.dot(b0, b1_u) * b1_u
        w = b2 - np.dot(b2, b1_u) * b1_u
        if float(np.linalg.norm(v)) <= _EPS or float(np.linalg.norm(w)) <= _EPS:
            return None
        out = math.degrees(math.atan2(float(np.dot(np.cross(b1_u, v), w)), float(np.dot(v, w))))
    return out if out is not None and math.isfinite(out) else None


def format_probe_value(value: float | None, kind: str, *, precise: bool = False) -> str:
    """Display text for a probe value (``""`` when undefined)."""
    if value is None or not math.isfinite(float(value)):
        return ""
    if precise:
        return f"{float(value):.6f}"
    return f"{float(value):.4f}" if kind == "distance" else f"{float(value):.2f}"


def probe_atoms_text(probe: Probe, index: AnchorIndex) -> str:
    """Compact atom list such as ``Pt59–C65``."""
    return "–".join(index.anchor_text(a) for a in probe.atoms)


def probe_display_label(probe: Probe, index: AnchorIndex) -> str:
    return probe.label or probe_atoms_text(probe, index)


def evaluate_probe(
    probe: Probe,
    structure: Mapping[str, Any] | None,
    *,
    index: AnchorIndex | None = None,
) -> ProbeValue:
    """Resolve ``probe`` against ``structure`` and measure it.

    ``indices`` holds the resolved display indices (empty when an anchor is missing or two anchors
    collapse onto the same displayed atom); ``value`` is ``None`` whenever the geometry is undefined.
    """
    unit = probe.unit
    if not isinstance(structure, Mapping):
        return ProbeValue(None, unit, [], f"{probe.label or probe.id}: no structure")
    idx = index if index is not None else AnchorIndex(structure)
    label = probe_display_label(probe, idx)
    resolved = [idx.resolve(a) for a in probe.atoms]
    missing = [a for a, j in zip(probe.atoms, resolved) if j is None]
    if missing:
        tags = ", ".join(f"uid {uid}" for uid, _ in missing)
        return ProbeValue(None, unit, [], f"{label}: missing {tags}")
    indices = [int(j) for j in resolved if j is not None]
    if len(set(indices)) != len(indices):
        return ProbeValue(None, unit, [], f"{label}: atoms coincide in this view")
    try:
        pos = np.asarray(structure.get("positions", []), dtype=np.float64).reshape(-1, 3)
    except (TypeError, ValueError):
        return ProbeValue(None, unit, [], f"{label}: invalid positions")
    if any(i >= len(pos) for i in indices):
        return ProbeValue(None, unit, [], f"{label}: positions out of range")
    cell, pbc = _cell_and_pbc(structure)
    value = measure_geometry(probe.kind, [pos[i] for i in indices], cell=cell, pbc=pbc, axis=probe.axis)
    if value is None:
        return ProbeValue(None, unit, indices, f"{label}: undefined (degenerate geometry)")
    return ProbeValue(value, unit, indices, f"{label}: {format_probe_value(value, probe.kind)} {unit}")


def probe_annotation_spec(probe: Probe, structure: Mapping[str, Any] | None, *, index: AnchorIndex | None = None) -> dict[str, Any] | None:
    """Viewport annotation dict for a pinned probe (``None`` while its atoms cannot be resolved)."""
    if not isinstance(structure, Mapping):
        return None
    idx = index if index is not None else AnchorIndex(structure)
    resolved = [idx.resolve(a) for a in probe.atoms]
    if any(j is None for j in resolved) or len(set(resolved)) != len(resolved):
        return None
    spec: dict[str, Any] = {"kind": probe.kind, "indices": [int(j) for j in resolved if j is not None], "probe_id": probe.id}
    if probe.kind == "tilt":
        cell, _ = _cell_and_pbc(structure)
        spec["axis"] = "c" if (probe.axis == "c" and cell is not None) else "z"
    if probe.label:
        spec["label"] = probe.label
    return spec


def delimited_text(header: Sequence[str], rows: Iterable[Sequence[Any]], delimiter: str = ",") -> str:
    """Format a header plus rows as CSV (``","``) or TSV (``"\\t"``) text."""
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
    writer.writerow(list(header))
    for row in rows:
        writer.writerow(["" if v is None else v for v in row])
    return buf.getvalue()


# ---- Document ----


@dataclass
class Document:
    """Scientific state of the active structure, independent of any GUI toolkit."""

    structure: dict[str, Any] | None = None
    source_atoms: Any = None
    source_path: str = ""
    frame_idx: int = 0
    n_frames: int = 0
    selection: list[int] = field(default_factory=list)
    bond_rules: BondRules = field(default_factory=BondRules)
    color_by: ColorByConfig = field(default_factory=ColorByConfig)
    probes: list[Probe] = field(default_factory=list)
    pipeline: list[PipelineStep] = field(default_factory=list)
    pipeline_diagnostics: dict[str, str] = field(default_factory=dict)
    revision: int = 0
    edit_journal: list[EditOp] = field(default_factory=list)
    edit_diagnostics: dict[str, str] = field(default_factory=dict)
    disabled_layers: set[str] = field(default_factory=set)
    active_layer: str = DEFAULT_LAYER_ID
    orphaned_probes: list[Probe] = field(default_factory=list)
    base_unit_structure: dict[str, Any] | None = None
    dirty: bool = False
    _index: AnchorIndex | None = field(default=None, init=False, repr=False, compare=False)
    _next_probe_number: int = field(default=1, init=False, repr=False, compare=False)
    _next_step_number: int = field(default=1, init=False, repr=False, compare=False)
    _unit_structure: dict[str, Any] | None = field(default=None, init=False, repr=False, compare=False)
    _edit_stack: CommandUndoStack = field(default_factory=CommandUndoStack, init=False, repr=False, compare=False)
    _next_op_number: int = field(default=1, init=False, repr=False, compare=False)

    # -- structure & identity --

    @property
    def n_atoms(self) -> int:
        return len(self.structure.get("symbols", []) or []) if isinstance(self.structure, dict) else 0

    @property
    def anchor_index(self) -> AnchorIndex:
        if self._index is None:
            self._index = AnchorIndex(self.structure)
        return self._index

    @property
    def uids(self) -> np.ndarray:
        return self.anchor_index.uids

    @property
    def image_shifts(self) -> np.ndarray:
        return self.anchor_index.image_shifts

    def set_structure(
        self,
        structure: dict[str, Any] | None,
        *,
        frame_idx: int | None = None,
        n_frames: int | None = None,
        source_path: str | None = None,
        source_atoms: Any = None,
    ) -> bool:
        """Make ``structure`` current; returns True (and bumps ``revision``) when it is a different object."""
        if frame_idx is not None:
            self.frame_idx = int(frame_idx)
        if n_frames is not None:
            self.n_frames = int(n_frames)
        if source_path is not None:
            self.source_path = str(source_path)
        if source_atoms is not None:
            self.source_atoms = source_atoms
        if structure is self.structure:
            return False
        self.structure = structure
        self._index = None
        self.revision += 1
        n = self.n_atoms
        self.selection = [i for i in self.selection if 0 <= i < n]
        return True

    @property
    def selected_uids(self) -> list[AtomAnchor]:
        """Anchors of the selected atoms, in selection order."""
        idx = self.anchor_index
        return [idx.anchor(i) for i in self.selection if 0 <= i < len(idx)]

    def set_selection(self, indices: Iterable[int]) -> list[int]:
        n = self.n_atoms
        out: list[int] = []
        seen: set[int] = set()
        for raw in indices:
            i = int(raw)
            if 0 <= i < n and i not in seen:
                seen.add(i)
                out.append(i)
        self.selection = out
        return out

    def anchors_for(self, indices: Sequence[int]) -> list[AtomAnchor]:
        idx = self.anchor_index
        return [idx.anchor(int(i)) for i in indices]

    # -- probes --

    def _new_probe_id(self) -> str:
        taken = {p.id for p in self.probes} | {p.id for p in self.orphaned_probes}
        while True:
            pid = f"p{self._next_probe_number}"
            self._next_probe_number += 1
            if pid not in taken:
                return pid

    def find_probe(self, probe_id: str) -> Probe | None:
        return next((p for p in self.probes if p.id == str(probe_id)), None)

    def find_matching_probe(self, kind: str, anchors: Sequence[AtomAnchor], axis: str = "c") -> Probe | None:
        """Existing probe measuring the same ``kind`` over the same anchors (reversed order counts too)."""
        k = str(kind).strip().lower()
        fwd = [normalize_anchor(a) for a in anchors]
        rev = list(reversed(fwd))
        for p in self.probes:
            if p.kind != k or (k == "tilt" and p.axis != axis):
                continue
            # Reversal leaves distance/angle/dihedral magnitude unchanged but flips the tilt direction.
            if p.atoms == fwd or (k != "tilt" and p.atoms == rev):
                return p
        return None

    def add_probe(
        self,
        kind: str | None = None,
        *,
        indices: Sequence[int] | None = None,
        anchors: Sequence[Any] | None = None,
        pinned: bool = False,
        label: str = "",
        axis: str = "c",
    ) -> Probe:
        """Add a probe over display ``indices`` (or explicit ``anchors``); ``kind=None`` infers it from 2/3/4 atoms."""
        if (indices is None) == (anchors is None):
            raise ValueError("add_probe needs exactly one of indices= or anchors=")
        if indices is not None:
            idx_list = [int(i) for i in indices]
            if len(set(idx_list)) != len(idx_list):
                raise ValueError("Probe atoms must be distinct")
            atoms = self.anchors_for(idx_list)
        else:
            atoms = [normalize_anchor(a) for a in anchors or ()]
        k = str(kind).strip().lower() if kind else KIND_FOR_ATOM_COUNT.get(len(atoms), "")
        if not k:
            raise ValueError(f"Cannot infer a probe kind for {len(atoms)} atoms (select 2-4)")
        probe = Probe(id=self._new_probe_id(), kind=k, atoms=atoms, pinned=pinned, label=label, axis=axis)
        self.probes.append(probe)
        return probe

    def remove_probe(self, probe_id: str) -> Probe | None:
        probe = self.find_probe(probe_id)
        if probe is not None:
            self.probes.remove(probe)
        return probe

    def set_probe_pinned(self, probe_id: str, pinned: bool | None = None) -> bool:
        """Pin/unpin a probe (``pinned=None`` toggles); returns the new state."""
        probe = self.find_probe(probe_id)
        if probe is None:
            raise ValueError(f"Unknown probe {probe_id!r}")
        probe.pinned = (not probe.pinned) if pinned is None else bool(pinned)
        return probe.pinned

    def set_probe_label(self, probe_id: str, label: str) -> Probe:
        probe = self.find_probe(probe_id)
        if probe is None:
            raise ValueError(f"Unknown probe {probe_id!r}")
        probe.label = str(label or "").strip()
        return probe

    def clear_probes(self) -> int:
        n = len(self.probes)
        self.probes.clear()
        self.orphaned_probes.clear()
        return n

    def load_probes(self, data: Any) -> list[Probe]:
        """Replace probes from serialized dicts (undo/redo, sessions)."""
        self.probes = probes_from_dicts(data)
        self.orphaned_probes.clear()
        nums = [int(p.id[1:]) for p in self.probes if p.id.startswith("p") and p.id[1:].isdigit()]
        self._next_probe_number = max([self._next_probe_number, *(n + 1 for n in nums)])
        return self.probes

    def evaluate(self, probe: Probe) -> ProbeValue:
        return evaluate_probe(probe, self.structure, index=self.anchor_index)

    def evaluate_all(self) -> list[tuple[Probe, ProbeValue]]:
        idx = self.anchor_index
        return [(p, evaluate_probe(p, self.structure, index=idx)) for p in self.probes]

    def probe_export_rows(self) -> list[list[str]]:
        """Rows matching :data:`PROBE_EXPORT_HEADER` for CSV export of the current frame."""
        idx = self.anchor_index
        rows: list[list[str]] = []
        for probe, res in self.evaluate_all():
            rows.append(
                [
                    probe.id,
                    probe_display_label(probe, idx),
                    probe.kind,
                    probe_atoms_text(probe, idx),
                    format_probe_value(res.value, probe.kind, precise=True),
                    res.unit,
                    "yes" if probe.pinned else "no",
                ]
            )
        return rows

    # -- pipeline --

    @property
    def has_active_pipeline(self) -> bool:
        """True when at least one pipeline step is enabled and its layer is active."""
        return any(s.enabled and s.layer not in self.disabled_layers for s in self.pipeline)

    def find_pipeline_step(self, step_id: str) -> PipelineStep | None:
        return next((s for s in self.pipeline if s.id == str(step_id)), None)

    def _require_step(self, step_id: str) -> PipelineStep:
        step = self.find_pipeline_step(step_id)
        if step is None:
            raise ValueError(f"Unknown pipeline step {step_id!r}")
        return step

    def _new_step_id(self) -> str:
        # The counter only advances once a step is inserted, so a rejected step does not use up an id
        taken = {s.id for s in self.pipeline}
        k = self._next_step_number
        while f"s{k}" in taken:
            k += 1
        return f"s{k}"

    def _sync_step_counter(self) -> None:
        nums = [int(s.id[1:]) for s in self.pipeline if s.id.startswith("s") and s.id[1:].isdigit()]
        self._next_step_number = max([self._next_step_number, *(n + 1 for n in nums)])

    def add_pipeline_step(
        self,
        kind: str,
        params: Mapping[str, Any] | None = None,
        *,
        enabled: bool = True,
        index: int | None = None,
        step_id: str | None = None,
        layer: str | None = None,
    ) -> PipelineStep:
        """Append (or insert at ``index``) a validated step; invalid params raise ``ValueError``."""
        sid = str(step_id).strip() if step_id else self._new_step_id()
        if self.find_pipeline_step(sid) is not None:
            raise ValueError(f"Pipeline step id {sid!r} already exists")
        step = PipelineStep(
            id=sid,
            kind=kind,
            enabled=enabled,
            params=dict(params or {}),
            layer=str(layer or self.active_layer or DEFAULT_LAYER_ID),
        )
        pos = len(self.pipeline) if index is None else max(0, min(int(index), len(self.pipeline)))
        self.pipeline.insert(pos, step)
        self._sync_step_counter()
        return step

    def remove_pipeline_step(self, step_id: str) -> PipelineStep | None:
        step = self.find_pipeline_step(step_id)
        if step is not None:
            self.pipeline.remove(step)
            self.pipeline_diagnostics.pop(step.id, None)
        return step

    def toggle_pipeline_step(self, step_id: str, enabled: bool | None = None) -> bool:
        """Enable/disable a step (``enabled=None`` toggles); returns the new state."""
        step = self._require_step(step_id)
        step.enabled = (not step.enabled) if enabled is None else bool(enabled)
        return step.enabled

    def update_pipeline_step(
        self,
        step_id: str,
        params: Mapping[str, Any] | None = None,
        *,
        enabled: bool | None = None,
        replace: bool = False,
    ) -> PipelineStep:
        """Merge ``params`` into a step (``replace=True`` swaps them); the step is unchanged if validation fails."""
        step = self._require_step(step_id)
        new_params = dict(params or {}) if replace else {**step.params, **dict(params or {})}
        updated = PipelineStep(
            id=step.id,
            kind=step.kind,
            enabled=step.enabled if enabled is None else bool(enabled),
            params=new_params,
            layer=step.layer,
        )
        self.pipeline[self.pipeline.index(step)] = updated
        return updated

    def move_pipeline_step(self, step_id: str, index: int) -> int:
        """Move a step to ``index`` (clamped to the list); returns its new position."""
        step = self._require_step(step_id)
        self.pipeline.remove(step)
        pos = max(0, min(int(index), len(self.pipeline)))
        self.pipeline.insert(pos, step)
        return pos

    def clear_pipeline(self) -> int:
        n = len(self.pipeline)
        self.pipeline.clear()
        self.pipeline_diagnostics.clear()
        return n

    def set_pipeline(self, steps: Iterable[PipelineStep | Mapping[str, Any]], *, strict: bool = True) -> list[PipelineStep]:
        """Replace the pipeline from steps or serialized dicts (``strict=False`` skips malformed entries)."""
        items = [step_to_dict(s) if isinstance(s, PipelineStep) else s for s in steps]
        self.pipeline = pipeline_from_dicts(items, strict=strict)
        self.pipeline_diagnostics = {k: v for k, v in self.pipeline_diagnostics.items() if self.find_pipeline_step(k)}
        self._sync_step_counter()
        return self.pipeline

    def evaluate_pipeline_l2a(self, unit_structure: Mapping[str, Any] | None, *, strict: bool = False) -> PipelineResult:
        """Run ``compute``/``select`` steps on an unexpanded structure using :attr:`bond_rules`."""
        res = evaluate_l2a(
            unit_structure,
            self.pipeline,
            bond_rules=self.bond_rules,
            strict=strict,
            disabled_layers=self.disabled_layers,
        )
        self.pipeline_diagnostics.update(res.step_diagnostics)
        return res

    def evaluate_pipeline_l2b(self, display_structure: Mapping[str, Any] | None, *, strict: bool = False) -> PipelineResult:
        """Run ``slice`` steps on a displayed (expanded) structure."""
        res = evaluate_l2b(display_structure, self.pipeline, strict=strict, disabled_layers=self.disabled_layers)
        self.pipeline_diagnostics.update(res.step_diagnostics)
        return res

    # -- L1 edits --

    @property
    def unit_structure(self) -> dict[str, Any] | None:
        """Unexpanded structure after the edit journal (the L0 frame itself while nothing was edited)."""
        return self._unit_structure if self._unit_structure is not None else self.base_unit_structure

    @property
    def can_undo_edit(self) -> bool:
        return self._edit_stack.can_undo

    @property
    def can_redo_edit(self) -> bool:
        return self._edit_stack.can_redo

    def _new_op_id(self) -> str:
        taken = {op.id for op in self.edit_journal}
        while f"op_{self._next_op_number}" in taken:
            self._next_op_number += 1
        return f"op_{self._next_op_number}"

    def _sync_op_counter(self) -> None:
        nums = [int(op.id[3:]) for op in self.edit_journal if op.id.startswith("op_") and op.id[3:].isdigit()]
        self._next_op_number = max([self._next_op_number, *(n + 1 for n in nums)])

    def _reconcile_probes(self) -> None:
        """Quarantine probes on atoms the unit structure lacks; bring back orphans whose atoms returned."""
        unit = self.unit_structure
        if not isinstance(unit, Mapping):
            return
        alive = set(structure_uids(dict(unit)))

        def resolvable(probe: Probe) -> bool:
            return all(uid in alive for uid, _shift in probe.atoms)

        order = {id(p): k for k, p in enumerate([*self.probes, *self.orphaned_probes])}

        def number(probe: Probe) -> tuple[int, int]:
            digits = probe.id[1:]
            return (int(digits) if probe.id.startswith("p") and digits.isdigit() else 1 << 30, order[id(probe)])

        live = [p for p in self.probes if resolvable(p)]
        returning = [p for p in self.orphaned_probes if resolvable(p)]
        self.orphaned_probes = [p for p in self.orphaned_probes if not resolvable(p)] + [
            p for p in self.probes if not resolvable(p)
        ]
        self.probes = sorted(live + returning, key=number) if returning else live

    def _journal_dirty_signature(self) -> tuple[list[dict[str, Any]], list[str]]:
        return ([op.to_dict() for op in self.edit_journal], sorted(self.disabled_layers))

    def _refresh_dirty_flag(self) -> None:
        saved = getattr(self, "_saved_journal_snapshot", None)
        if saved is None:
            self.dirty = True
            return
        saved_disabled = getattr(self, "_saved_disabled_layers", [])
        cur_ops, cur_disabled = self._journal_dirty_signature()
        self.dirty = (cur_ops != saved) or (cur_disabled != saved_disabled)

    def _commit_unit(self, previous: dict[str, Any] | None, structure: dict[str, Any] | None) -> None:
        # A displayed structure that *is* the unit structure (no expansion in between) follows the edit
        follow = self.structure is not None and self.structure is previous
        self._unit_structure = structure
        self._refresh_dirty_flag()
        self._reconcile_probes()
        if follow:
            self.set_structure(self.unit_structure)

    def set_base_unit_structure(
        self,
        structure: dict[str, Any] | None,
        *,
        edit_journal: Iterable[EditOp | Mapping[str, Any]] | None = None,
        strict: bool | None = None,
    ) -> dict[str, Any] | None:
        """Set the L0 unit frame and replay ``edit_journal`` on it (edit undo history is cleared)."""
        ops = edit_ops_from_dicts(list(edit_journal or []))
        replayed_unit: dict[str, Any] | None = None
        edit_diags: dict[str, str] = {}
        if ops:
            if structure is None:
                raise ValueError("An edit journal needs a unit structure to replay on")
            has_disabled = bool(self.disabled_layers) or any(not o.enabled for o in ops)
            use_strict = (not has_disabled) if strict is None else bool(strict)
            replayed_unit, ops, edit_diags = replay_edit_journal_with_diagnostics(
                structure, ops, strict=use_strict, disabled_layers=self.disabled_layers
            )
        self.base_unit_structure = structure
        self._edit_stack.clear()
        self._unit_structure = replayed_unit
        self.edit_journal = list(ops)
        self.edit_diagnostics = dict(edit_diags)
        self._saved_journal_snapshot = [op.to_dict() for op in self.edit_journal]
        self._saved_disabled_layers = sorted(self.disabled_layers)
        self.orphaned_probes.clear()
        self._sync_op_counter()
        self._reconcile_probes()
        self.dirty = False
        return self.unit_structure

    def apply_edit(
        self,
        kind: str,
        params: Mapping[str, Any] | None = None,
        *,
        op_id: str | None = None,
        layer: str | None = None,
    ) -> EditResult:
        """Apply one L1 edit to :attr:`unit_structure`, record it and make it undoable."""
        require_single_frame(self.n_frames)
        current = self.unit_structure
        if current is None:
            raise ValueError("No unit structure to edit; load a structure first")
        layer_id = str(layer or self.active_layer or DEFAULT_LAYER_ID).strip() or DEFAULT_LAYER_ID
        if layer_id in self.disabled_layers:
            raise ValueError(f"Layer {layer_id!r} is disabled; enable it before applying structure edits")
        op = EditOp(id=op_id or self._new_op_id(), kind=kind, params=dict(params or {}), layer=layer_id)
        if any(o.id == op.id for o in self.edit_journal):
            raise ValueError(f"Edit op id {op.id!r} already exists")
        result = apply_edit_op(current, op, undoable=True)
        assert result.command is not None
        self._edit_stack.push(result.command)
        self.edit_journal.append(result.op)
        self.edit_diagnostics[result.op.id] = "ok"
        self._sync_op_counter()
        self._commit_unit(current, result.structure)
        return result

    def undo_edit(self) -> EditOp | None:
        """Revert the latest edit; returns its op (``None`` when there is nothing to undo)."""
        current = self.unit_structure
        step = self._edit_stack.undo(current) if current is not None else None
        if step is None:
            return None
        structure, command = step
        if self.edit_journal and self.edit_journal[-1].id == command.op.id:
            self.edit_journal.pop()
            self.edit_diagnostics.pop(command.op.id, None)
        self._commit_unit(current, structure)
        return command.op

    def redo_edit(self) -> EditOp | None:
        """Re-apply the latest undone edit; returns its op (``None`` when there is nothing to redo)."""
        current = self.unit_structure
        step = self._edit_stack.redo(current) if current is not None else None
        if step is None:
            return None
        structure, command = step
        self.edit_journal.append(command.op)
        self.edit_diagnostics[command.op.id] = "ok" if command.op.enabled else "disabled"
        self._commit_unit(current, structure)
        return command.op

    def clear_edit_journal(self) -> int:
        """Drop every edit and return to the L0 frame; returns the number of edits removed."""
        n = len(self.edit_journal)
        previous = self.unit_structure
        self.edit_journal = []
        self.edit_diagnostics.clear()
        self._edit_stack.clear()
        self._commit_unit(previous, None)
        return n

    def set_edit_journal(self, ops: Iterable[EditOp | Mapping[str, Any]], *, strict: bool = True) -> list[EditOp]:
        """Replace the journal and replay it on :attr:`base_unit_structure` (edit undo history is cleared)."""
        journal = edit_ops_from_dicts(list(ops))
        if self.base_unit_structure is None:
            raise ValueError("No unit structure to replay the edit journal on")
        previous = self.unit_structure
        if journal:
            unit, recorded, diags = replay_edit_journal_with_diagnostics(
                self.base_unit_structure, journal, strict=strict, disabled_layers=self.disabled_layers
            )
        else:
            unit, recorded, diags = None, [], {}
        self.edit_journal = list(recorded)
        self.edit_diagnostics = dict(diags)
        self._edit_stack.clear()
        self._sync_op_counter()
        self._commit_unit(previous, unit)
        return self.edit_journal

    def toggle_edit_layer(self, op_id: str, enabled: bool | None = None) -> EditOp:
        """Non-destructively enable or disable one L1 edit layer and replay downstream layers."""
        require_single_frame(self.n_frames)
        if self.base_unit_structure is None:
            raise ValueError("No base structure loaded")
        target = str(op_id)
        idx = next((i for i, o in enumerate(self.edit_journal) if o.id == target), -1)
        if idx < 0:
            raise ValueError(f"Unknown edit layer {op_id!r}")
        cur_op = self.edit_journal[idx]
        want = (not cur_op.enabled) if enabled is None else bool(enabled)
        updated = [
            EditOp(id=o.id, kind=o.kind, params=dict(o.params), enabled=(want if i == idx else o.enabled), layer=o.layer)
            for i, o in enumerate(self.edit_journal)
        ]
        self.set_edit_journal(updated, strict=False)
        return self.edit_journal[idx]

    def move_edit_layer(self, op_id: str, delta: int) -> int:
        """Move an L1 edit op up or down in the journal and replay non-strictly."""
        require_single_frame(self.n_frames)
        if self.base_unit_structure is None:
            raise ValueError("No base structure loaded")
        target = str(op_id)
        idx = next((i for i, o in enumerate(self.edit_journal) if o.id == target), -1)
        if idx < 0:
            raise ValueError(f"Unknown edit layer {op_id!r}")
        new_idx = max(0, min(len(self.edit_journal) - 1, idx + int(delta)))
        if new_idx == idx:
            return idx
        reordered = list(self.edit_journal)
        op = reordered.pop(idx)
        reordered.insert(new_idx, op)
        self.set_edit_journal(reordered, strict=False)
        return new_idx

    def is_layer_enabled(self, layer_id: str) -> bool:
        return str(layer_id or DEFAULT_LAYER_ID) not in self.disabled_layers

    def set_layer_enabled(self, layer_id: str, enabled: bool) -> bool:
        """Enable or disable an entire Layer tab (L1 edits + L2 modifiers tagged with ``layer_id``)."""
        lid = str(layer_id or DEFAULT_LAYER_ID).strip() or DEFAULT_LAYER_ID
        want = bool(enabled)
        if want:
            self.disabled_layers.discard(lid)
        else:
            self.disabled_layers.add(lid)
        if self.edit_journal and self.base_unit_structure is not None:
            self.set_edit_journal(self.edit_journal, strict=False)
        else:
            self._refresh_dirty_flag()
        return want

    def merge_layer_into(self, src_layer: str, dst_layer: str) -> tuple[int, int]:
        """Reassign all L1 edits and L2 pipeline steps from ``src_layer`` into ``dst_layer``."""
        src = str(src_layer or "").strip()
        dst = str(dst_layer or DEFAULT_LAYER_ID).strip() or DEFAULT_LAYER_ID
        if not src or src == dst:
            return (0, 0)
        carry_mute = (src in self.disabled_layers) and (dst not in self.disabled_layers)
        n_edits = 0
        new_ops: list[EditOp] = []
        for o in self.edit_journal:
            if o.layer == src:
                n_edits += 1
                eff_en = False if carry_mute else o.enabled
                new_ops.append(EditOp(id=o.id, kind=o.kind, params=dict(o.params), enabled=eff_en, layer=dst))
            else:
                new_ops.append(o)
        n_steps = 0
        for i, s in enumerate(self.pipeline):
            if s.layer == src:
                n_steps += 1
                eff_en = False if carry_mute else s.enabled
                self.pipeline[i] = PipelineStep(id=s.id, kind=s.kind, enabled=eff_en, params=dict(s.params), layer=dst)
        self.disabled_layers.discard(src)
        if n_edits and self.base_unit_structure is not None:
            self.set_edit_journal(new_ops, strict=False)
        else:
            self.edit_journal = new_ops
            self._refresh_dirty_flag()
        return (n_edits, n_steps)

    def remove_layer_items(self, layer_id: str) -> tuple[int, int]:
        """Remove all L1 edits and L2 steps belonging to ``layer_id`` and replay remaining layers."""
        lid = str(layer_id or "").strip()
        if not lid:
            return (0, 0)
        rem_ops = [o for o in self.edit_journal if o.layer != lid]
        n_edits = len(self.edit_journal) - len(rem_ops)
        rem_steps = [s for s in self.pipeline if s.layer != lid]
        n_steps = len(self.pipeline) - len(rem_steps)
        self.pipeline = rem_steps
        self.pipeline_diagnostics = {k: v for k, v in self.pipeline_diagnostics.items() if self.find_pipeline_step(k)}
        self.disabled_layers.discard(lid)
        if n_edits and self.base_unit_structure is not None:
            self.set_edit_journal(rem_ops, strict=False)
        else:
            self.edit_journal = rem_ops
            self._refresh_dirty_flag()
        return (n_edits, n_steps)

    def remove_edit_layer(self, op_id: str) -> EditOp:
        """Remove one L1 edit layer from the stack and replay remaining layers."""
        require_single_frame(self.n_frames)
        if self.base_unit_structure is None:
            raise ValueError("No base structure loaded")
        target = str(op_id)
        removed = next((o for o in self.edit_journal if o.id == target), None)
        if removed is None:
            raise ValueError(f"Unknown edit layer {op_id!r}")
        remaining = [o for o in self.edit_journal if o.id != target]
        self.set_edit_journal(remaining, strict=False)
        return removed

    def flatten_edit_layers(self) -> int:
        """Merge active L1 edit layers cleanly into :attr:`base_unit_structure` and clear the layer stack."""
        n = len(self.edit_journal)
        if n == 0 or self.unit_structure is None:
            return 0
        merged = dict(self.unit_structure)
        previous = self.unit_structure
        self.base_unit_structure = merged
        self.edit_journal = []
        self.edit_diagnostics.clear()
        self.orphaned_probes.clear()
        self._edit_stack.clear()
        self.mark_unsaved()
        self._commit_unit(previous, None)
        return n

    def mark_saved(self) -> None:
        self._saved_journal_snapshot = [op.to_dict() for op in self.edit_journal]
        self._saved_disabled_layers = sorted(self.disabled_layers)
        self.dirty = False

    def mark_unsaved(self) -> None:
        """Flag a document that has never been saved (e.g. a slab cleaved into a new tab) as dirty
        until :meth:`mark_saved`, whatever its journal is undone back to."""
        self._saved_journal_snapshot = None
        self.dirty = True

    # -- settings --

    def set_bond_rules(self, rules: BondRules | Mapping[str, Any] | None = None, **kwargs: Any) -> BondRules:
        if isinstance(rules, BondRules):
            self.bond_rules = rules
        else:
            self.bond_rules = BondRules.from_dict({**dict(rules or {}), **kwargs})
        return self.bond_rules

    def set_color_by(self, config: ColorByConfig | Mapping[str, Any] | None = None, **kwargs: Any) -> ColorByConfig:
        if isinstance(config, ColorByConfig):
            self.color_by = config
        else:
            self.color_by = ColorByConfig.from_dict({**self.color_by.to_dict(), **dict(config or {}), **kwargs})
        return self.color_by

    # -- action dispatch --

    def _handlers(self) -> dict[str, Callable[..., Any]]:
        return {
            "set_structure": self.set_structure,
            "set_selection": self.set_selection,
            "set_color_by": self.set_color_by,
            "set_bond_rules": self.set_bond_rules,
            "add_probe": self.add_probe,
            "remove_probe": self.remove_probe,
            "toggle_probe_pin": self.set_probe_pinned,
            "set_probe_label": self.set_probe_label,
            "clear_probes": self.clear_probes,
            "load_probes": self.load_probes,
            "add_pipeline_step": self.add_pipeline_step,
            "remove_pipeline_step": self.remove_pipeline_step,
            "toggle_pipeline_step": self.toggle_pipeline_step,
            "update_pipeline_step": self.update_pipeline_step,
            "move_pipeline_step": self.move_pipeline_step,
            "clear_pipeline": self.clear_pipeline,
            "set_pipeline": self.set_pipeline,
            "set_base_unit_structure": self.set_base_unit_structure,
            "apply_edit": self.apply_edit,
            "undo_edit": self.undo_edit,
            "redo_edit": self.redo_edit,
            "clear_edit_journal": self.clear_edit_journal,
            "set_edit_journal": self.set_edit_journal,
            "toggle_edit_layer": self.toggle_edit_layer,
            "move_edit_layer": self.move_edit_layer,
            "remove_edit_layer": self.remove_edit_layer,
            "flatten_edit_layers": self.flatten_edit_layers,
            "set_layer_enabled": self.set_layer_enabled,
            "merge_layer_into": self.merge_layer_into,
            "remove_layer_items": self.remove_layer_items,
        }

    @property
    def actions(self) -> tuple[str, ...]:
        return tuple(self._handlers())

    def dispatch(self, action: str, /, **kwargs: Any) -> Any:
        """Run a named document action (see :attr:`actions`); unknown actions raise ``ValueError``."""
        handler = self._handlers().get(str(action))
        if handler is None:
            raise ValueError(f"Unknown document action {action!r}; expected one of {', '.join(self.actions)}")
        return handler(**kwargs)
