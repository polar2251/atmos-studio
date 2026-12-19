"""Main-window glue for the Molecular Builder: library fragments (graft / place / adsorb / new tab),
Smart Cap H previews, geometry edits typed into the Probes table, Quick Clean & Relax and SMILES → 3D.

Every structure change is one L1 journal op committed through ``_commit_edit`` (one Ctrl+Z step,
Selective dynamics respected, saved in ``.atmos.json`` and exported to the ASE script). Cap H is
staged on the review gate first (ghost preview + Accept / Reject). RDKit and the interatomic
potentials run in the ``relax_worker`` subprocess on a background thread; results come back through
a QObject signal bridge and are dropped when the document changed meanwhile (tab switch, reload,
another edit) or the request was cancelled.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QFileDialog

from atmos_studio.convert import structure_uids
from atmos_studio.core.edit_tools import structure_cell
from atmos_studio.core.fragments import Fragment, fragment_charge_warning, get_fragment
from atmos_studio.core.molecular_builder import (
    detect_surface_sites,
    plan_adsorbate_placement,
    plan_cap_hydrogens,
    plan_graft_fragment,
    plan_place_fragment,
    plan_set_angle,
    plan_set_dihedral,
    plan_set_distance,
)
from atmos_studio.core.relax_worker import (
    RELAX_BACKENDS,
    RelaxResult,
    RelaxWorkerError,
    Smiles3DResult,
    WorkerProbeResult,
    build_smiles_3d,
    probe_relax_backends,
    run_quick_relax,
)

from .data_drawer import EDITABLE_PROBE_KINDS
from .document_tabs import MAX_OPEN_DOCS
from .mol_builder_widgets import MolecularBuilderPanel
from .widgets import CollapsibleSection

WORKER_PYTHON_KEY = "relax_worker_python"
RELAX_TIMEOUT_S = 600.0
SMILES_TIMEOUT_S = 90.0
PROBE_TIMEOUT_S = 30.0
OPEN_SPACE_MARGIN = 2.0  # Å of clearance kept around an inserted molecule
_RELAX_PAYLOAD_KEYS = ("symbols", "positions", "uids", "cell", "pbc", "fixed_axes", "has_cell")
_PROBE_PLANNERS: dict[str, Callable[..., Any]] = {
    "distance": plan_set_distance,
    "angle": plan_set_angle,
    "dihedral": plan_set_dihedral,
}
_OPEN_DIRECTIONS = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0))


class _MolWorkerBridge(QObject):
    """Worker thread → GUI thread: ``progress(seq, event)`` and ``finished(seq, task, result, error)``."""

    progress = Signal(int, object)
    finished = Signal(int, str, object, object)


def _min_image_clearance(positions: np.ndarray, point: np.ndarray, cell: np.ndarray | None, pbc: list[bool]) -> float:
    """Distance (Å) from ``point`` to the nearest atom, exact reduced-basis minimum image."""
    if not len(positions):
        return float("inf")
    from atmos_studio.core.molecular_builder import _mic

    d = _mic(positions - point, cell, pbc)
    return float(np.linalg.norm(d, axis=1).min())


def _unit_arrays(unit: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, list[bool]]:
    raw = unit.get("positions")
    pos = np.asarray([] if raw is None else raw, dtype=np.float64).reshape(-1, 3)
    cell = structure_cell(unit)
    raw_pbc = unit.get("pbc")
    pbc = [bool(p) for p in raw_pbc] if isinstance(raw_pbc, (list, tuple, np.ndarray)) and len(raw_pbc) == 3 else [True] * 3
    return pos, cell, pbc if cell is not None else [False] * 3


def open_space_point(unit: dict[str, Any], radius: float) -> np.ndarray:
    """Where a molecule of ``radius`` Å (around its anchor) fits next to ``unit``.

    Tries just outside the structure along +z, +x, +y, −z, −x, −y, then the centroid; the first spot
    with ``radius + 2 Å`` of clearance (minimum image on periodic axes) wins, else the most open one.
    """
    pos, cell, pbc = _unit_arrays(unit)
    if not len(pos):
        return np.zeros(3)
    center = pos.mean(axis=0)
    rel = pos - center
    candidates = [center + np.asarray(d) * (float(np.max(rel @ np.asarray(d))) + radius + 2.5) for d in _OPEN_DIRECTIONS]
    candidates.append(center)
    need = radius + OPEN_SPACE_MARGIN
    best, best_clear = candidates[0], -1.0
    for c in candidates:
        clear = _min_image_clearance(pos, c, cell, pbc)
        if clear >= need:
            return c
        if clear > best_clear + 1e-6:
            best, best_clear = c, clear
    return best


def _fragment_radius(positions: Any) -> float:
    pts = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    return float(np.linalg.norm(pts, axis=1).max()) if len(pts) else 0.0


def _slug(text: str) -> str:
    return "".join(ch for ch in str(text) if ch.isalnum()) or "molecule"


def _worker_error_text(error: Any) -> str:
    kind = getattr(error, "error_kind", "")
    text = str(error) or type(error).__name__
    if kind == "missing_backend":
        return f"{text} — set Worker Python to an environment that has it"
    if kind == "bad_python":
        return f"Worker Python: {text}"
    return text


class MolBuilderControllerMixin:
    """Molecular Builder section, Cap H preview, Probes geometry edits and the background worker."""

    mol_builder_panel: MolecularBuilderPanel | None = None
    sec_mol_builder: CollapsibleSection | None = None

    # -- construction --

    def _init_mol_builder(self) -> None:
        self._mol_req_seq = 0
        self._mol_cancel_event: threading.Event | None = None
        self._mol_task: dict[str, Any] | None = None
        self._mol_worker_python = ""
        self._mol_worker_bridge = _MolWorkerBridge(self)
        self._mol_worker_bridge.progress.connect(self._on_mol_task_progress)
        self._mol_worker_bridge.finished.connect(self._on_mol_task_finished)

    def _build_mol_builder_section(self) -> CollapsibleSection:
        sec = CollapsibleSection("Molecular Builder", expanded=False)
        sec.setToolTip("Fragments and adsorbates, Smart Cap H, SMILES → 3D and quick relaxation (journaled, undoable)")
        panel = MolecularBuilderPanel()
        panel.graft_requested.connect(lambda key: self.graft_library_fragment(key))
        panel.place_requested.connect(lambda key: self.place_library_fragment(key))
        panel.new_tab_requested.connect(lambda key: self.open_library_fragment_in_new_tab(key))
        panel.adsorb_requested.connect(lambda key, site, h: self.adsorb_library_fragment(key, site_kind=site, height=h))
        panel.cap_h_requested.connect(lambda: self.preview_cap_hydrogens())
        panel.smiles_insert_requested.connect(lambda text: self.smiles_to_3d(text, mode="insert"))
        panel.smiles_tab_requested.connect(lambda text: self.smiles_to_3d(text, mode="tab"))
        panel.relax_requested.connect(lambda opts: self.run_mol_relax(opts))
        panel.cancel_requested.connect(lambda: self._cancel_mol_worker())
        panel.worker_browse_requested.connect(self._browse_worker_python)
        panel.worker_probe_requested.connect(lambda: self.probe_worker_python())
        panel.edit_worker_python.textChanged.connect(lambda text: self._set_mol_worker_python(text))
        panel.edit_worker_python.editingFinished.connect(lambda: self._set_mol_worker_python(panel.worker_python()))
        sec.body_layout.addWidget(panel)
        sec.toggled.connect(lambda expanded: expanded and self._sync_mol_builder_panel())
        self.mol_builder_panel = panel
        self.sec_mol_builder = sec
        return sec

    def reveal_molecular_builder(self, focus: str = "search") -> None:
        """Open the Structure lens on the Molecular Builder (``focus``: ``"search"`` or ``"smiles"``)."""
        sec = self.sec_mol_builder
        panel = self.mol_builder_panel
        scroll = getattr(self, "structure_scroll", None)
        if sec is None or panel is None or scroll is None:
            return
        if not bool(getattr(self, "_inspector_open", True)) and hasattr(self, "toggle_inspector"):
            self.toggle_inspector(animate=False)
        self.tabs.setCurrentWidget(scroll)
        sec.set_expanded(True, animate=False)
        panel.ensure_library()
        self._sync_mol_builder_panel()
        scroll.ensureWidgetVisible(sec)
        if focus == "smiles":
            panel.focus_smiles()
        else:
            panel.focus_search()

    def _sync_mol_builder_panel(self) -> None:
        panel = self.mol_builder_panel
        if panel is None:
            return
        state = getattr(self, "_mol_task", None)
        if state is not None and state.get("task") != "probe" and state.get("payload", {}).get("mode") != "tab":
            cur_base = str(getattr(self, "_edit_base_path", "") or "")
            if state.get("doc") is not self.doc or (cur_base and state.get("base_path") and cur_base != state["base_path"]):
                self._cancel_mol_worker(silent=True, keep_probe=True)
        reason = self._edit_block_reason()
        loaded = getattr(self, "_structure_cache", None) is not None
        n_sel = len(self._selected_atoms) if loaded else 0
        unit = self.doc.unit_structure if not reason else None
        panel.set_state(block_reason=reason, n_selected=n_sel, has_cell=unit is not None and structure_cell(unit) is not None)

    # -- helpers --

    def _display_to_unit_indices(self, indices: list[int]) -> list[int]:
        """Rows of ``doc.unit_structure`` behind displayed atoms (periodic copies collapse, order kept)."""
        unit = self.doc.unit_structure
        if unit is None or not indices:
            return []
        row = {int(u): i for i, u in enumerate(structure_uids(unit))}
        return [row[u] for u in self._uids_for_indices(list(indices)) if u in row]

    def _mol_status(self, text: str, *, warn: bool = False) -> None:
        if self.mol_builder_panel is not None:
            self.mol_builder_panel.set_status(text, warn=warn)

    def _mol_refuse(self, text: str, duration_ms: int = 3600) -> bool:
        self._flash_status(text, duration_ms)
        return False

    def _fragment_or_refuse(self, key: str) -> Fragment | None:
        try:
            return get_fragment(key)
        except ValueError as exc:
            self._flash_status(str(exc), 4200)
            return None

    def _commit_builder_op(self, kind: str, params: dict[str, Any], *, notes: list[str] | None = None) -> bool:
        """One journal op (one undo step) selecting the added atoms; ``notes`` (warnings) extend the toast."""
        result = self._commit_edit(kind, params, select_added=True)
        if result is None:
            self._mol_status("")
            return False
        extra = [n for n in (notes or []) if n]
        if extra:
            text = f"{self._last_edit_summary} · {'; '.join(extra)}"
            self._flash_status(text, 7000)
            self._mol_status("; ".join(extra), warn=True)
        else:
            self._mol_status("")
        return True

    @staticmethod
    def _clash_note(count: int) -> str:
        return f"{count} close contact(s) with existing atoms" if count else ""

    def _tab_capacity_note(self) -> str:
        if len(getattr(self, "_doc_sessions", [])) >= MAX_OPEN_DOCS and getattr(self, "_structure_cache", None) is not None:
            return f"Up to {MAX_OPEN_DOCS} documents can be open; close one to open a new tab"
        return ""

    def _open_molecule_tab(self, slug: str, symbols: list[str], positions: list[list[float]]) -> Path | None:
        """Write an isolated molecule as ``.extxyz`` in ``~/.atmos/derived`` and open it as a new tab."""
        import contextlib
        from atmos_studio.convert import export_structure_file

        structure = {"symbols": list(symbols), "positions": [list(map(float, p)) for p in positions], "pbc": [False] * 3, "has_cell": False}
        out_dir = Path(getattr(self, "_derived_structure_dir", None) or (Path.home() / ".atmos" / "derived")).expanduser()
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{slug}.extxyz"
            k = 2
            while path.exists():
                path = out_dir / f"{slug}_{k}.extxyz"
                k += 1
            export_structure_file(path, structure, scope="unit", fmt="extxyz")
        except (OSError, ValueError) as exc:
            self._flash_status(f"Could not write the molecule: {exc}", 4600)
            return None
        if not self.open_in_new_tab(path):
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
            return None
        return path

    # -- library fragments --

    def place_library_fragment(self, key: str, *, position: Any = None) -> bool:
        """Put ``key`` in open space next to the structure (or with its anchor at ``position``)."""
        reason = self._edit_block_reason()
        if reason:
            return self._mol_refuse(reason, 3200)
        frag = self._fragment_or_refuse(key)
        if frag is None:
            return False
        unit = self.doc.unit_structure
        if position is None:
            position = open_space_point(unit, _fragment_radius(frag.positions))
        try:
            plan = plan_place_fragment(unit, frag, position)
        except ValueError as exc:
            return self._mol_refuse(f"Could not place {frag.key}: {exc}", 4600)
        return self._commit_builder_op("add_fragment", plan.op_params, notes=[self._clash_note(plan.clash_count), plan.warning or ""])

    def graft_library_fragment(self, key: str, *, target_index: int | None = None) -> bool:
        """Bond ``key`` to one atom (unit index, default: the single selected atom); a terminal H is replaced."""
        reason = self._edit_block_reason()
        if reason:
            return self._mol_refuse(reason, 3200)
        frag = self._fragment_or_refuse(key)
        if frag is None:
            return False
        if target_index is None:
            sel = self._ordered_selection()
            if len(sel) != 1:
                return self._mol_refuse("Select exactly one atom to graft onto (a terminal H is replaced)")
            rows = self._display_to_unit_indices(sel)
            if not rows:
                return self._mol_refuse("The selected atom is not part of the editable structure")
            target_index = rows[0]
        try:
            plan = plan_graft_fragment(self.doc.unit_structure, int(target_index), frag, bond_rules=self.doc.bond_rules)
        except ValueError as exc:
            return self._mol_refuse(f"Could not graft {frag.key}: {exc}", 4600)
        return self._commit_builder_op("add_fragment", plan.op_params, notes=[self._clash_note(plan.clash_count), plan.warning or ""])

    def adsorb_library_fragment(self, key: str, *, site_kind: str = "top", height: float = 2.0, site_index: int | None = None) -> bool:
        """Adsorb ``key`` ``height`` Å above a ``site_kind`` site of the top surface (least crowded one by default)."""
        reason = self._edit_block_reason()
        if reason:
            return self._mol_refuse(reason, 3200)
        frag = self._fragment_or_refuse(key)
        if frag is None:
            return False
        unit = self.doc.unit_structure
        if structure_cell(unit) is None:
            return self._mol_refuse("Adsorption needs a periodic slab (a 3D cell with vacuum along c)")
        kind = str(site_kind or "top").strip().lower()
        try:
            sites = detect_surface_sites(unit, bond_rules=self.doc.bond_rules)
            matches = [s for s in sites if s.kind == kind]
            if not matches:
                present = ", ".join(dict.fromkeys(s.kind for s in sites)) or "none"
                raise ValueError(f"no {kind} sites on this surface (found: {present})")
            if site_index is not None:
                if not 0 <= int(site_index) < len(matches):
                    raise ValueError(f"site {site_index} is out of range (0..{len(matches) - 1} {kind} sites)")
                site = matches[int(site_index)]
            else:
                site = self._least_crowded_site(unit, matches, float(height))
            plan = plan_adsorbate_placement(unit, frag, site, height=float(height))
        except ValueError as exc:
            return self._mol_refuse(f"Could not adsorb {frag.key}: {exc}", 4600)
        return self._commit_builder_op("add_fragment", plan.op_params, notes=[self._clash_note(plan.clash_count), plan.warning or ""])

    @staticmethod
    def _least_crowded_site(unit: dict[str, Any], sites: list[Any], height: float) -> Any:
        """The site whose binding point (``height`` above it) is farthest from every atom; ties keep site order."""
        pos, cell, pbc = _unit_arrays(unit)
        best, best_clear = sites[0], -1.0
        for s in sites:
            probe = np.asarray(s.position, dtype=np.float64) + height * np.asarray(s.normal, dtype=np.float64)
            clear = _min_image_clearance(pos, probe, cell, pbc)
            if clear > best_clear + 1e-3:
                best, best_clear = s, clear
        return best

    def open_library_fragment_in_new_tab(self, key: str) -> bool:
        """Open ``key`` as a standalone molecule (``.extxyz`` in ``~/.atmos/derived``) in a new tab."""
        frag = self._fragment_or_refuse(key)
        if frag is None:
            return False
        cap = self._tab_capacity_note()
        if cap:
            return self._mol_refuse(cap, 4200)
        path = self._open_molecule_tab(f"frag_{_slug(frag.key)}", list(frag.symbols), frag.positions.tolist())
        if path is None:
            return False
        warning = fragment_charge_warning(frag)
        text = f"Opened {frag.key} ({frag.formula}) in a new tab · {path.name}"
        self._flash_status(f"{text} · {warning}" if warning else text, 7000 if warning else 4200)
        return True

    # -- Smart Cap H --

    def preview_cap_hydrogens(self, indices: list[int] | None = None) -> bool:
        """Stage H on the open valences of the selection (or unit ``indices``) as a ghost preview."""
        reason = self._edit_block_reason()
        if reason:
            return self._mol_refuse(reason, 3200)
        if indices is None:
            sel = self._ordered_selection()
            if not sel:
                return self._mol_refuse("Select the atoms to cap with H")
            rows = self._display_to_unit_indices(sel)
        else:
            rows = [int(i) for i in indices]
        rows = list(dict.fromkeys(rows))
        if not rows:
            return self._mol_refuse("The selection holds no editable atoms")
        try:
            plan = plan_cap_hydrogens(self.doc.unit_structure, rows, bond_rules=self.doc.bond_rules)
        except ValueError as exc:
            return self._mol_refuse(f"Cap H: {exc}", 4200)
        unit_symbols = self.doc.unit_structure.get("symbols") or []
        skip_items = [f"Skipped {unit_symbols[i]}: {why}" for i, why in plan.skipped.items() if 0 <= i < len(unit_symbols)]
        if len(skip_items) > 4:
            skipped = "; ".join(skip_items[:4]) + f" … (+{len(skip_items) - 4} more)"
        else:
            skipped = "; ".join(skip_items)
        if not plan.parent_uids:
            text = f"Cap H: {plan.summary}"
            self._mol_status(text, warn=True)
            return self._mol_refuse(text, 5200)
        try:
            self.stage_agent_edit_proposal([{"kind": "cap_hydrogens", "params": plan.op_params}], origin="builder")
        except ValueError as exc:
            return self._mol_refuse(f"Cap H not staged: {exc}", 4200)
        if skipped:
            # The gate keeps the toast hidden so the review bar stays readable: notes go to the status line
            self.lbl_status.setText(f"{self.lbl_status.text()} · {skipped}")
        self._mol_status(skipped, warn=bool(skipped))
        return True

    # -- Probes table: inline geometry edits --

    def edit_probe_value(self, probe_id: str, target_value: float) -> bool:
        """Set a distance / angle / dihedral probe to ``target_value`` (Å or degrees) as one undo step."""
        ok = False
        if isinstance(target_value, (bool, np.bool_)):
            self._mol_refuse(f"Target value must be a finite number, got {target_value!r}")
        else:
            try:
                value = float(target_value)
            except (TypeError, ValueError):
                self._mol_refuse(f"Target value must be a finite number, got {target_value!r}")
            else:
                if not math.isfinite(value):
                    self._mol_refuse(f"Target value must be a finite number, got {target_value!r}")
                else:
                    ok = self._apply_probe_value(str(probe_id), value)
        if not ok:
            drawer = getattr(self, "data_drawer", None)
            if drawer is not None:
                drawer.refresh_now()  # put the measured value back into the edited cell
        return ok

    def _apply_probe_value(self, probe_id: str, target: float) -> bool:
        reason = self._edit_block_reason()
        if reason:
            return self._mol_refuse(reason, 3600)
        probe = self.doc.find_probe(probe_id)
        if probe is None:
            return self._mol_refuse("That probe no longer exists")
        if probe.kind not in EDITABLE_PROBE_KINDS:
            return self._mol_refuse(f"A {probe.kind} probe only measures; it cannot set the geometry")
        unit = self.doc.unit_structure
        row_of = {int(u): i for i, u in enumerate(structure_uids(unit))}
        rows: list[int] = []
        for uid, _shift in probe.atoms:
            if int(uid) not in row_of:
                return self._mol_refuse(f"Atom uid {uid} of this probe is not in the editable structure")
            rows.append(row_of[int(uid)])
        if len(set(rows)) != len(rows):
            return self._mol_refuse(
                f"This {probe.kind} joins periodic images of the same atom, so no side can move alone", 4600
            )
        try:
            plan = _PROBE_PLANNERS[probe.kind](unit, *rows, target, bond_rules=self.doc.bond_rules)
        except ValueError as exc:
            return self._mol_refuse(str(exc), 5200)
        measured = self.doc.evaluate(probe).value
        if measured is not None:
            diff = abs(float(measured) - float(plan.before_value))
            if probe.kind == "dihedral":
                diff = min(diff, abs(360.0 - (diff % 360.0)))
            if diff > 1e-2:
                return self._mol_refuse(
                    f"This {probe.kind} spans a non-minimum-image periodic copy ({measured:.3f} vs unit {plan.before_value:.3f}); "
                    "edit atoms inside the unit cell",
                    5200,
                )
        if not plan.moved_indices or not plan.uid_positions:
            return self._mol_refuse(f"{plan.summary}: nothing to move")
        if self._commit_edit("set_positions", plan.op_params) is None:
            return False
        note = self._clash_note(plan.clash_count)
        self._flash_status(f"{plan.summary} · {note}" if note else plan.summary, 4600 if note else 2800)
        return True

    # -- Quick Clean & Relax --

    def run_mol_relax(self, options: dict[str, Any] | None = None) -> bool:
        """Relax with the panel's backend (``options`` override); Declash runs here, the rest in the worker."""
        if self._mol_task is not None:
            return self._mol_refuse("A worker task is already running; wait for it or click Cancel", 3200)
        reason = self._edit_block_reason()
        if reason:
            return self._mol_refuse(reason, 3200)
        panel = self.mol_builder_panel
        opts = dict(panel.relax_options() if panel is not None else {})
        opts.update(options or {})
        backend = str(opts.get("backend") or "declash")
        if backend not in RELAX_BACKENDS:
            return self._mol_refuse(f"Unknown relaxation backend {backend!r}")
        fmax = float(opts.get("fmax", 0.05))
        max_steps = int(opts.get("max_steps", 80))
        indices: list[int] | None = None
        if opts.get("scope") == "selected":
            indices = self._display_to_unit_indices(self._ordered_selection())
            if not indices:
                return self._mol_refuse("Select the atoms to relax (or set Scope to All free)")
        unit = self.doc.unit_structure
        label = RELAX_BACKENDS[backend]
        if backend == "declash":
            try:
                result = run_quick_relax(unit, backend="declash", max_steps=max_steps, indices=indices, in_process_declash=True)
            except RelaxWorkerError as exc:
                text = f"{label}: {_worker_error_text(exc)}"
                self._mol_status(text, warn=True)
                return self._mol_refuse(text, 4600)
            return self._commit_relax_result(result)
        structure = {k: copy.deepcopy(unit[k]) for k in _RELAX_PAYLOAD_KEYS if unit.get(k) is not None}
        python_exe = self._mol_worker_python or None

        def job(cancel: threading.Event, progress: Callable[[dict[str, Any]], None]) -> RelaxResult:
            return run_quick_relax(
                structure,
                backend=backend,
                fmax=fmax,
                max_steps=max_steps,
                indices=indices,
                python_exe=python_exe,
                timeout_s=RELAX_TIMEOUT_S,
                cancel_event=cancel,
                on_progress=progress,
                in_process_declash=True,
            )

        self._launch_mol_task("relax", job, f"{label}: starting the worker…", {"backend": backend})
        return True

    def _commit_relax_result(self, result: RelaxResult) -> bool:
        if result.op_params is None:
            text = result.summary or f"{RELAX_BACKENDS.get(result.backend, result.backend)}: no atom moved"
            self._mol_status(text)
            self._flash_status(text, 3200)
            return False
        if self._commit_edit("set_positions", result.op_params) is None:
            self._mol_status("")
            return False
        parts = [
            f"{RELAX_BACKENDS.get(result.backend, result.backend)}: {len(result.moved_indices)} atom(s) moved in {result.steps} step(s)",
            "converged" if result.converged else "not converged",
        ]
        if result.energy_ev is not None:
            parts.append(f"E = {result.energy_ev:.4f} eV")
        if result.max_force_ev_a is not None:
            parts.append(f"max |F| = {result.max_force_ev_a:.3f} eV/Å")
        text = " · ".join(parts)
        self._mol_status(text, warn=not result.converged)
        self._flash_status(text, 5200)
        return True

    # -- SMILES → 3D --

    def smiles_to_3d(self, smiles: str | None = None, *, mode: str = "insert") -> bool:
        """Embed ``smiles`` with RDKit in the worker, then insert it (``"insert"``) or open it (``"tab"``)."""
        if self._mol_task is not None:
            return self._mol_refuse("A worker task is already running; wait for it or click Cancel", 3200)
        panel = self.mol_builder_panel
        text = str(smiles if smiles is not None else (panel.smiles_text() if panel is not None else "")).strip()
        if not text:
            self.reveal_molecular_builder(focus="smiles")
            return self._mol_refuse("Type a SMILES string, e.g. CCO", 2800)
        if mode == "insert":
            reason = self._edit_block_reason()
            if reason:
                return self._mol_refuse(reason, 3200)
        elif mode == "tab":
            cap = self._tab_capacity_note()
            if cap:
                return self._mol_refuse(cap, 4200)
        else:
            raise ValueError(f"Unknown SMILES mode {mode!r}")
        python_exe = self._mol_worker_python or None

        def job(cancel: threading.Event, _progress: Callable[[dict[str, Any]], None]) -> Smiles3DResult:
            return build_smiles_3d(text, python_exe=python_exe, timeout_s=SMILES_TIMEOUT_S, cancel_event=cancel)

        self._launch_mol_task("smiles", job, f"Embedding {text} with RDKit…", {"mode": mode, "smiles": text})
        return True

    def _finish_smiles(self, state: dict[str, Any], res: Smiles3DResult) -> None:
        warning = res.warning or fragment_charge_warning(res.formal_charge, res.spin_multiplicity)
        if state["payload"].get("mode") == "tab":
            path = self._open_molecule_tab(f"smiles_{_slug(res.formula)}", list(res.symbols), [list(p) for p in res.positions])
            if path is None:
                self._mol_status("")
                return
            text = f"Opened {res.formula} ({res.canonical_smiles}) in a new tab · {path.name}"
            self._mol_status(warning or "", warn=bool(warning))
            self._flash_status(f"{text} · {warning}" if warning else text, 7000 if warning else 4200)
            return
        if not self._mol_state_current(state):
            text = f"{res.formula} not inserted: the structure changed while RDKit was running"
            self._mol_status(text, warn=True)
            self._flash_status(text, 4200)
            return
        local = np.asarray(res.positions, dtype=np.float64).reshape(-1, 3)
        center = open_space_point(self.doc.unit_structure, _fragment_radius(local))
        params = {
            "symbols": list(res.symbols),
            "positions": (local + center).tolist(),
            "label": res.formula,
            "formal_charge": int(res.formal_charge),
            "spin_multiplicity": int(res.spin_multiplicity),
        }
        self._commit_builder_op("add_fragment", params, notes=[warning or ""])

    # -- worker python --

    def _set_mol_worker_python(self, path: str) -> None:
        self._mol_worker_python = str(path or "").strip()
        panel = self.mol_builder_panel
        if panel is not None and panel.worker_python() != self._mol_worker_python:
            panel.set_worker_python(self._mol_worker_python)

    def _browse_worker_python(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Worker Python (RDKit / ASE / MLIP environment)", "", "Python (python.exe python python3*);;All files (*)"
        )
        if path:
            self._set_mol_worker_python(path)

    def probe_worker_python(self) -> bool:
        """List the relaxation backends the worker Python can run (no heavy import)."""
        if self._mol_task is not None:
            return self._mol_refuse("A worker task is already running; wait for it or click Cancel", 3200)
        python_exe = self._mol_worker_python or None

        def job(cancel: threading.Event, _progress: Callable[[dict[str, Any]], None]) -> WorkerProbeResult:
            return probe_relax_backends(python_exe=python_exe, timeout_s=PROBE_TIMEOUT_S, cancel_event=cancel)

        self._launch_mol_task("probe", job, "Probing the worker Python…")
        return True

    def _finish_worker_probe(self, res: WorkerProbeResult) -> None:
        have = [k for k in RELAX_BACKENDS if k != "declash" and res.available(k)]
        missing = [k for k in RELAX_BACKENDS if k != "declash" and not res.available(k)]
        text = f"Python {res.python_version}: " + (", ".join(RELAX_BACKENDS[k] for k in have) or "no optional backend")
        if missing:
            text += f" · missing {', '.join(RELAX_BACKENDS[k] for k in missing)}"
        self._mol_status(text)

    def _restore_mol_builder_settings(self, qs: Any) -> None:
        if qs.contains(WORKER_PYTHON_KEY):
            self._set_mol_worker_python(str(qs.value(WORKER_PYTHON_KEY) or ""))

    def _save_mol_builder_settings(self, qs: Any) -> None:
        qs.setValue(WORKER_PYTHON_KEY, self._mol_worker_python)

    # -- background tasks --

    def _mol_state_current(self, state: dict[str, Any]) -> bool:
        return state["doc"] is self.doc and state["signature"] == self._agent_edit_doc_signature()

    def _launch_mol_task(self, task: str, job: Callable[..., Any], label: str, payload: dict[str, Any] | None = None) -> int:
        """Run ``job(cancel_event, on_progress)`` on a thread; the reply is delivered on the GUI thread."""
        self._cancel_mol_worker(silent=True)
        self._mol_req_seq += 1
        seq = self._mol_req_seq
        cancel = threading.Event()
        self._mol_cancel_event = cancel
        self._mol_task = {
            "seq": seq,
            "task": task,
            "doc": self.doc,
            "base_path": str(getattr(self, "_edit_base_path", "") or ""),
            "signature": self._agent_edit_doc_signature(),
            "payload": dict(payload or {}),
        }
        bridge = self._mol_worker_bridge

        def emit_progress(event: dict[str, Any]) -> None:
            try:
                bridge.progress.emit(seq, dict(event))
            except RuntimeError:  # bridge deleted: the window closed while the worker ran
                pass

        def run() -> None:
            result: Any = None
            error: Any = None
            try:
                result = job(cancel, emit_progress)
            except Exception as exc:  # thread boundary: every failure is reported to the GUI, never swallowed
                error = exc
            try:
                bridge.finished.emit(seq, task, result, error)
            except RuntimeError:  # bridge deleted: the window closed while the worker ran
                pass

        threading.Thread(target=run, name=f"atmos-mol-{task}", daemon=True).start()
        if self.mol_builder_panel is not None:
            self.mol_builder_panel.set_busy(True, label)
        return seq

    def _on_mol_task_progress(self, seq: int, event: Any) -> None:
        state = self._mol_task
        if state is None or seq != state["seq"] or not isinstance(event, dict):
            return
        if event.get("atmos_event") == "step":
            backend = RELAX_BACKENDS.get(str(event.get("backend", "")), str(event.get("backend", "")))
            text = f"{backend}: step {event.get('step')}/{event.get('max_steps')}"
            if event.get("energy_ev") is not None:
                text += f" · E = {float(event['energy_ev']):.4f} eV"
            if event.get("max_force_ev_a") is not None:
                text += f" · max |F| = {float(event['max_force_ev_a']):.3f} eV/Å"
            self._mol_status(text)
        elif event.get("message"):
            self._mol_status(str(event["message"]))

    def _on_mol_task_finished(self, seq: int, task: str, result: Any, error: Any) -> None:
        state = self._mol_task
        if state is None or seq != state["seq"] or seq != self._mol_req_seq:
            return  # cancelled or superseded: the reply is stale
        self._mol_task = None
        self._mol_cancel_event = None
        if self.mol_builder_panel is not None:
            self.mol_builder_panel.set_busy(False)
        if error is not None:
            if getattr(error, "error_kind", "") == "cancelled":
                self._mol_status("Cancelled; the structure is unchanged")
                return
            text = _worker_error_text(error)
            self._mol_status(text, warn=True)
            self._flash_status(text, 6000)
            return
        if task == "relax":
            if not self._mol_state_current(state):
                text = "Relaxation result dropped: the structure changed while it ran"
                self._mol_status(text, warn=True)
                self._flash_status(text, 4200)
                return
            self._commit_relax_result(result)
        elif task == "smiles":
            self._finish_smiles(state, result)
        elif task == "probe":
            self._finish_worker_probe(result)

    def _cancel_mol_worker(self, *, silent: bool = False, keep_probe: bool = False) -> bool:
        """Stop the running worker request (its late reply is ignored); True when one was running."""
        state = getattr(self, "_mol_task", None)
        if state is None or (keep_probe and state["task"] == "probe"):
            return False
        if self._mol_cancel_event is not None:
            self._mol_cancel_event.set()
        self._mol_cancel_event = None
        self._mol_task = None
        self._mol_req_seq += 1
        panel = self.mol_builder_panel
        if panel is not None:
            panel.set_busy(False)
            panel.set_status("" if silent else "Cancelled; the structure is unchanged")
        if not silent:
            self._flash_status("Molecular Builder task cancelled; the structure is unchanged", 2800)
        return True

    # -- command palette --

    def _mol_builder_palette_entries(self) -> list[dict[str, Any]]:
        return [
            {"id": "mol_fragments", "label": "Molecular Builder: Fragment Library", "category": "Edit", "shortcut": "", "keywords": "molecule fragment adsorbate graft place electrolyte functional group library", "callback": lambda: self.reveal_molecular_builder("search")},
            {"id": "mol_cap_h", "label": "Molecular Builder: Cap Hydrogens (Preview)", "category": "Edit", "shortcut": "", "keywords": "cap hydrogen saturate valence add h passivate", "callback": lambda: self.preview_cap_hydrogens()},
            {"id": "mol_declash", "label": "Molecular Builder: Quick Declash", "category": "Edit", "shortcut": "", "keywords": "declash clean overlap clash push apart", "callback": lambda: self.run_mol_relax({"backend": "declash"})},
            {"id": "mol_relax", "label": "Molecular Builder: Quick Relax", "category": "Edit", "shortcut": "", "keywords": "relax optimize geometry mlip mace chgnet rdkit mmff uff emt", "callback": lambda: self.run_mol_relax()},
            {"id": "mol_smiles", "label": "Molecular Builder: SMILES to 3D", "category": "Edit", "shortcut": "", "keywords": "smiles rdkit 3d embed molecule build", "callback": lambda: self.reveal_molecular_builder("smiles")},
        ]


__all__ = ["MolBuilderControllerMixin", "open_space_point"]
