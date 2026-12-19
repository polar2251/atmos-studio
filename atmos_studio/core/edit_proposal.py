"""Staged L1 edits proposed by the Studio Agent (Qt-free).

An agent never edits the document directly: its ``edit_structure`` actions are evaluated here on a
copy of the unit structure, summarised as a one-line scientific diff and handed to the GUI as a
ghost preview. Only an explicit Accept replays :attr:`EditProposal.ops` through
``Document.apply_edit`` (journaled, undoable).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from atmos_studio.convert import structure_uids
from atmos_studio.core.edit_journal import (
    EDIT_KINDS,
    EditDiagnostics,
    EditOp,
    apply_edit_op,
    diagnose_edit,
    require_single_frame,
)
from atmos_studio.core.molecular_builder import BUILDER_ACTIONS, expand_builder_op

EDIT_ACTION = "edit_structure"
MOVE_EPSILON_A = 1e-4  # Å; smaller displacements do not count as a move
GHOST_MAX_MARKERS = 600  # preview markers drawn at most; the diff line still counts every atom
_CELL_KINDS = frozenset({"add_vacuum", "make_supercell", "cleave_surface", "transform_cell"})
_KIND_ALIASES = {"supercell": "make_supercell", "cleave": "cleave_surface", "vacuum": "add_vacuum"}


def _edit_kind(value: Any) -> str | None:
    kind = str(value or "").strip().lower()
    kind = _KIND_ALIASES.get(kind, kind)
    return kind if kind in EDIT_KINDS or kind in BUILDER_ACTIONS else None


def is_structure_edit_action(act: Any) -> bool:
    """True for an ``edit_structure`` action or an action named after an edit kind."""
    if not isinstance(act, Mapping):
        return False
    name = str(act.get("action") or "").strip().lower()
    return name == EDIT_ACTION or _edit_kind(name) is not None


def split_structure_edit_actions(
    actions: Sequence[Any] | None,
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Separate structure edits from the other agent actions.

    Accepted forms: ``{"action": "edit_structure", "ops": [{"kind", "params"}, ...]}``,
    ``{"action": "edit_structure", "kind": ..., "params": {...}}`` and a bare edit kind
    ``{"action": "add_atom", "params": {...}}`` (params may also sit at the top level).
    Returns ``(other_actions, edit_ops)`` with every op as ``{"kind", "params"}``; unknown edit
    kinds raise ``ValueError`` so a malformed request is reported instead of silently dropped.
    """
    others: list[Any] = []
    ops: list[dict[str, Any]] = []

    def take(item: Mapping[str, Any], where: str) -> None:
        kind = _edit_kind(item.get("kind") or item.get("action"))
        if kind is None:
            expected = ", ".join((*EDIT_KINDS, *BUILDER_ACTIONS))
            raise ValueError(f"{where}: unknown edit kind {item.get('kind')!r}; expected one of {expected}")
        params = item.get("params")
        if params is None:
            params = {k: v for k, v in item.items() if k not in ("action", "kind", "id")}
        if not isinstance(params, Mapping):
            raise ValueError(f"{where}: params must be an object")
        ops.append({"kind": kind, "params": dict(params)})

    for k, act in enumerate(actions or ()):
        if not isinstance(act, Mapping):
            others.append(act)
            continue
        name = str(act.get("action") or "").strip().lower()
        if name == EDIT_ACTION:
            batch = act.get("ops")
            if batch is None:
                take(act, f"actions[{k}]")
            elif isinstance(batch, (list, tuple)) and batch:
                for j, item in enumerate(batch):
                    if not isinstance(item, Mapping):
                        raise ValueError(f"actions[{k}].ops[{j}] must be an object")
                    take(item, f"actions[{k}].ops[{j}]")
            else:
                raise ValueError(f"actions[{k}].ops must be a non-empty list")
        elif _edit_kind(name) is not None:
            take(act, f"actions[{k}]")
        else:
            others.append(act)
    return others, ops


@dataclass
class EditProposal:
    """Result of evaluating agent edits on a copy; nothing here touches a document."""

    ops: list[EditOp]
    before: dict[str, Any]
    after: dict[str, Any]
    added_uids: list[int] = field(default_factory=list)
    deleted_uids: list[int] = field(default_factory=list)
    moved_uids: list[int] = field(default_factory=list)
    swapped_uids: list[int] = field(default_factory=list)  # element changed
    diagnostics: EditDiagnostics | None = None

    @property
    def summary(self) -> str:
        return self.diagnostics.summary if self.diagnostics is not None else ""

    @property
    def clash_count(self) -> int:
        return len(self.diagnostics.clash_pairs) if self.diagnostics is not None else 0


def composition_delta(before: Sequence[str], after: Sequence[str]) -> str:
    """``"+O +2H −Pt"``: element gains first, then losses, each in alphabetical order."""
    b, a = Counter(map(str, before)), Counter(map(str, after))
    gains = sorted((a - b).items())
    losses = sorted((b - a).items())
    parts = [f"+{n if n > 1 else ''}{el}" for el, n in gains]
    parts += [f"−{n if n > 1 else ''}{el}" for el, n in losses]
    return " ".join(parts)


def _positions(structure: Mapping[str, Any]) -> np.ndarray:
    raw = structure.get("positions")
    if raw is None:
        return np.zeros((0, 3), dtype=float)
    return np.asarray(raw, dtype=float).reshape(-1, 3)


def _resolve_indices(structure: Mapping[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """Map an agent's ``indices`` (0-based unit-cell atom indices) onto stable uids."""
    if "indices" not in params:
        return params
    if "uids" in params:
        raise ValueError("give either 'uids' or 'indices', not both")
    uids = structure_uids(dict(structure))
    raw = params.pop("indices")
    if not isinstance(raw, (list, tuple)):
        raw = [raw]
    picked: list[int] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"indices must be integers, got {v!r}")
        if not 0 <= int(v) < len(uids):
            raise ValueError(f"atom index {int(v)} is out of range (0..{len(uids) - 1})")
        picked.append(uids[int(v)])
    params["uids"] = picked
    return params


def propose_edits(
    unit: Mapping[str, Any],
    ops: Sequence[Mapping[str, Any]],
    *,
    n_frames: int = 1,
    bond_rules: Any = None,
) -> EditProposal:
    """Apply ``ops`` in order to a copy of ``unit`` and diff the outcome against it.

    Builder shorthands (``graft_fragment``, ``set_distance``, ``cap_hydrogens`` without positions, ...)
    are planned against the structure as it stands at that op and recorded as the journal op they
    expand to. Raises ``ValueError`` (naming the failing op) for multi-frame documents, empty
    requests or invalid params; ``unit`` is never modified.
    """
    require_single_frame(n_frames)
    if not ops:
        raise ValueError("No structure edits to evaluate")
    before = dict(unit)
    current: dict[str, Any] = before
    recorded: list[EditOp] = []
    for k, raw in enumerate(ops):
        kind = str(raw.get("kind") or "")
        try:
            params = dict(raw.get("params") or {})
            op_kind = kind
            if kind in BUILDER_ACTIONS or (kind == "cap_hydrogens" and params.get("positions") is None):
                op_kind, params = expand_builder_op(current, kind, params, bond_rules=bond_rules)
            params = _resolve_indices(current, params)
            res = apply_edit_op(current, EditOp(id=f"proposal_{k + 1}", kind=op_kind, params=params), diagnose=False)
        except ValueError as exc:
            raise ValueError(f"edit {k + 1} ({kind or '?'}): {exc}") from exc
        current = res.structure
        recorded.append(res.op)

    if len(current.get("symbols") or []) == 0:
        raise ValueError("Keep at least one atom; deleting every atom is not supported")

    uids_b = structure_uids(dict(before))
    uids_a = structure_uids(dict(current))
    set_b, set_a = set(uids_b), set(uids_a)
    added = [u for u in uids_a if u not in set_b]
    deleted = [u for u in uids_b if u not in set_a]
    pos_b = _positions(before)
    pos_a = _positions(current)
    sym_b = [str(s) for s in before.get("symbols", []) or []]
    sym_a = [str(s) for s in current.get("symbols", []) or []]
    row_b = {u: i for i, u in enumerate(uids_b)}
    moved: list[int] = []
    swapped: list[int] = []
    for j, u in enumerate(uids_a):
        i = row_b.get(u)
        if i is None:
            continue
        if float(np.linalg.norm(pos_a[j] - pos_b[i])) > MOVE_EPSILON_A:
            moved.append(u)
        if sym_a[j] != sym_b[i]:
            swapped.append(u)

    head = composition_delta(sym_b, sym_a)
    if not head:
        if moved:
            head = f"moved {len(moved)} atom{'s' if len(moved) != 1 else ''}"
        else:
            head = ", ".join(dict.fromkeys(op.kind.replace("_", " ") for op in recorded))
    if any(op.kind in _CELL_KINDS for op in recorded):
        scan: list[int] | None = None
    else:
        touched = set(added) | set(moved) | set(swapped)
        scan = [j for j, u in enumerate(uids_a) if u in touched]
    diagnostics = diagnose_edit(before, current, scan=scan, head=head)
    return EditProposal(
        ops=recorded,
        before=before,
        after=current,
        added_uids=added,
        deleted_uids=deleted,
        moved_uids=moved,
        swapped_uids=swapped,
        diagnostics=diagnostics,
    )


@dataclass
class GhostGeometry:
    """A proposal drawn over the displayed structure (display coordinates, all periodic copies)."""

    added: list[tuple[tuple[float, float, float], str]] = field(default_factory=list)
    deleted: list[int] = field(default_factory=list)  # displayed atom indices
    moved: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = field(default_factory=list)
    swapped: list[tuple[int, str]] = field(default_factory=list)  # displayed index, new element
    truncated: int = 0  # markers left out beyond ``max_markers``

    @property
    def empty(self) -> bool:
        return not (self.added or self.deleted or self.moved or self.swapped)


def ghost_geometry(
    proposal: EditProposal,
    display: Mapping[str, Any] | None,
    *,
    max_markers: int = GHOST_MAX_MARKERS,
) -> GhostGeometry:
    """Place a proposal's added, deleted, moved and substituted atoms in display space.

    Existing atoms are found through their uids (every periodic copy). An added atom is placed
    relative to its nearest pre-edit unit atom that is displayed:
    ``display_pos(ref) + (unit_pos(new) - unit_pos(ref))``, which carries wrap/origin shifts over.
    """
    from atmos_studio.core.edit_tools import display_indices_for_uids

    ghost = GhostGeometry()
    if not isinstance(display, Mapping):
        return ghost
    d_pos = _positions(display)
    d_uids = structure_uids(dict(display))
    before, after = proposal.before, proposal.after
    uids_b, uids_a = structure_uids(dict(before)), structure_uids(dict(after))
    pos_b, pos_a = _positions(before), _positions(after)
    row_b = {u: i for i, u in enumerate(uids_b)}
    row_a = {u: i for i, u in enumerate(uids_a)}
    sym_a = [str(s) for s in after.get("symbols", []) or []]
    budget = max(0, int(max_markers))

    def room() -> bool:
        used = len(ghost.added) + len(ghost.deleted) + len(ghost.moved) + len(ghost.swapped)
        return used < budget

    copies: dict[int, list[int]] = {}
    for i, u in enumerate(d_uids):
        copies.setdefault(int(u), []).append(i)

    for i in display_indices_for_uids(display, proposal.deleted_uids):
        if room():
            ghost.deleted.append(int(i))
        else:
            ghost.truncated += 1
    for u in proposal.moved_uids:
        delta = pos_a[row_a[u]] - pos_b[row_b[u]]
        for i in copies.get(int(u), []):
            if room():
                start = d_pos[i]
                ghost.moved.append((tuple(map(float, start)), tuple(map(float, start + delta))))
            else:
                ghost.truncated += 1
    for u in proposal.swapped_uids:
        for i in copies.get(int(u), []):
            if room():
                ghost.swapped.append((int(i), sym_a[row_a[u]]))
            else:
                ghost.truncated += 1

    if proposal.added_uids:
        homes = display_indices_for_uids(display, uids_b, home_only=True)
        ref_rows = np.array([row_b[int(d_uids[i])] for i in homes], dtype=int)
        ref_disp = d_pos[homes] if homes else np.zeros((0, 3))
        for u in proposal.added_uids:
            if not room():
                ghost.truncated += 1
                continue
            p = pos_a[row_a[u]]
            if len(ref_rows):
                k = int(np.argmin(((pos_b[ref_rows] - p) ** 2).sum(axis=1)))
                p = ref_disp[k] + (p - pos_b[ref_rows[k]])
            ghost.added.append((tuple(map(float, p)), sym_a[row_a[u]]))
    return ghost
