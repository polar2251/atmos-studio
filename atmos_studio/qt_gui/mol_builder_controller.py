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
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QFileDialog, QMessageBox, QPushButton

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
    DEFAULT_MACE_MODEL,
    RELAX_BACKENDS,
    SCAN_UNITS,
    MaceModelInfo,
    RelaxResult,
    RelaxWorkerDaemon,
    RelaxWorkerError,
    ScanResult,
    Smiles3DResult,
    WorkerProbeResult,
    build_smiles_3d,
    inspect_mace_model,
    mace_model_label,
    probe_relax_backends,
    run_constrained_scan,
    run_quick_relax,
)

from .data_drawer import EDITABLE_PROBE_KINDS
from .document_tabs import MAX_OPEN_DOCS
from .mol_builder_widgets import (
    LEGACY_MLIP_BACKENDS,
    MACE_FILE_FILTER,
    MACE_OPTION_KEYS,
    MolecularBuilderPanel,
    legacy_backend_note,
)
from .widgets import CollapsibleSection

WORKER_PYTHON_KEY = "relax_worker_python"
MACE_MODELS_KEY = "relax/mace_models"
MACE_SELECTION_KEY = "relax/mace_selection"
MAX_SAVED_MACE_MODELS = 12
RELAX_TIMEOUT_S = 600.0
SMILES_TIMEOUT_S = 90.0
PROBE_TIMEOUT_S = 30.0
INSPECT_TIMEOUT_S = 120.0
_DOC_FREE_TASKS = ("probe", "inspect")  # worker tasks that do not touch the open structure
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


def _path_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _mace_entry_text(entry: dict[str, Any]) -> str:
    """Combo text ``"<alias> (<file name>)"``, with ``[missing]`` when the file is gone."""
    name = Path(entry["path"]).name
    text = f"{entry.get('alias') or Path(name).stem} ({name})"
    return text if Path(entry["path"]).is_file() else f"{text} [missing]"


def _mace_summary(entry: dict[str, Any]) -> str:
    """``mace_ft.model · float32 · heads: pbe, pt_head · 4 elements``."""
    parts = [Path(entry["path"]).name]
    if entry.get("dtype"):
        parts.append(str(entry["dtype"]))
    heads = list(entry.get("heads") or [])
    if len(heads) > 1:
        parts.append(f"heads: {', '.join(heads)}")
    if entry.get("r_max"):
        parts.append(f"r_max {float(entry['r_max']):g} Å")
    if entry.get("elements"):
        parts.append(f"{len(entry['elements'])} elements")
    return " · ".join(parts)


def _mace_entry(info: MaceModelInfo, alias: str | None = None) -> dict[str, Any]:
    return {
        "alias": alias or Path(info.path).stem,
        "path": info.path,
        "mtime": info.mtime,
        "size": info.size,
        "heads": list(info.heads),
        "default_head": info.default_head,
        "dtype": info.dtype,
        "r_max": info.r_max,
        "elements": list(info.elements),
        "last_used": time.time(),
    }


def _file_stamp(path: str) -> tuple[float, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime, st.st_size


class MolBuilderControllerMixin:
    """Molecular Builder section, Cap H preview, Probes geometry edits and the background worker."""

    mol_builder_panel: MolecularBuilderPanel | None = None
    sec_mol_builder: CollapsibleSection | None = None
    btn_release_worker: QPushButton | None = None

    # -- construction --

    def _init_mol_builder(self) -> None:
        self._mol_req_seq = 0
        self._mol_cancel_event: threading.Event | None = None
        self._mol_task: dict[str, Any] | None = None
        self._mol_worker_python = ""
        self._mace_models: list[dict[str, Any]] = []  # saved local checkpoints, most recent first
        self._relax_daemon = RelaxWorkerDaemon()
        self._mol_worker_bridge = _MolWorkerBridge(self)
        self._mol_worker_bridge.progress.connect(self._on_mol_task_progress)
        self._mol_worker_bridge.finished.connect(self._on_mol_task_finished)
        self._mol_worker_bridge.destroyed.connect(lambda _obj=None, d=self._relax_daemon: d.shutdown())

    def _build_mol_builder_section(self) -> CollapsibleSection:
        # Container hosting the molecular/solvent & relax/scan sections inside the Build cards
        sec = CollapsibleSection("Molecular Builder", expanded=False)
        sec.header_btn.hide()
        sec.body.setObjectName("CardGroup")
        sec.body_layout.setContentsMargins(0, 0, 0, 0)
        sec.setToolTip("Fragments and adsorbates, Smart Cap H, SMILES → 3D and quick relaxation (journaled, undoable)")
        panel = MolecularBuilderPanel()
        panel.graft_requested.connect(lambda key: self.graft_library_fragment(key))
        panel.place_requested.connect(lambda key: self.place_library_fragment(key))
        panel.new_tab_requested.connect(lambda key: self.open_library_fragment_in_new_tab(key))
        panel.adsorb_requested.connect(lambda key, site, h: self.adsorb_library_fragment(key, site_kind=site, height=h))
        panel.slab_builder_requested.connect(lambda: self.reveal_slab_builder())
        panel.pack_requested.connect(lambda opts: self.run_pack_solvent(opts))
        panel.cap_h_requested.connect(lambda: self.preview_cap_hydrogens())
        panel.smiles_insert_requested.connect(lambda text: self.smiles_to_3d(text, mode="insert"))
        panel.smiles_tab_requested.connect(lambda text: self.smiles_to_3d(text, mode="tab"))
        panel.relax_requested.connect(lambda opts: self.run_mol_relax(opts))
        panel.scan_requested.connect(lambda opts: self.run_constrained_scan_task(opts))
        panel.cancel_requested.connect(lambda: self._cancel_mol_worker())
        panel.worker_browse_requested.connect(self._browse_worker_python)
        panel.worker_probe_requested.connect(lambda: self.probe_worker_python())
        panel.edit_worker_python.textChanged.connect(lambda text: self._set_mol_worker_python(text))
        panel.edit_worker_python.editingFinished.connect(lambda: self._set_mol_worker_python(panel.worker_python()))
        panel.mace_browse_requested.connect(self._browse_mace_model)
        panel.mace_model_changed.connect(lambda value: self._on_mace_model_selected(value))
        panel.mace_remove_requested.connect(lambda value: self.forget_mace_model(value))
        btn_rel = QPushButton("Release Worker Memory", panel)
        btn_rel.setProperty("ghost", "true")
        btn_rel.setProperty("compact", "true")
        btn_rel.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_rel.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_rel.setMinimumWidth(0)
        btn_rel.setToolTip("Unload the cached MACE / ASE calculator inside the warm worker to free RAM and GPU VRAM")
        btn_rel.clicked.connect(lambda: self.release_relax_worker())
        btn_rel.hide()
        panel.sec_mol_relax.body_layout.addWidget(btn_rel)
        self.btn_release_worker = btn_rel
        sec.body_layout.addWidget(panel)
        sec.toggled.connect(lambda expanded: expanded and self._sync_mol_builder_panel())
        self.mol_builder_panel = panel
        self.sec_mol_builder = sec
        return sec

    def reveal_molecular_builder(self, focus: str = "search") -> None:
        """Reveal the Build tab and focus the Molecular Builder search or SMILES input."""
        sec = self.sec_mol_builder
        panel = self.mol_builder_panel
        if sec is None or panel is None or not hasattr(self, "reveal_module"):
            return
        target_sec = (
            getattr(panel, "sec_mol_cap_smiles", sec)
            if focus == "smiles"
            else getattr(panel, "sec_mol_fragments", sec)
        )
        self.reveal_module("mol_builder", section=target_sec)
        sec.set_expanded(True, animate=False)
        panel.ensure_library()
        self._sync_mol_builder_panel()
        if focus == "smiles":
            panel.focus_smiles()
        else:
            panel.focus_search()

    def _sync_mol_builder_panel(self) -> None:
        panel = self.mol_builder_panel
        if panel is None:
            return
        state = getattr(self, "_mol_task", None)
        if state is not None and state.get("task") not in _DOC_FREE_TASKS and state.get("payload", {}).get("mode") != "tab":
            cur_base = str(getattr(self, "_edit_base_path", "") or "")
            if state.get("doc") is not self.doc or (cur_base and state.get("base_path") and cur_base != state["base_path"]):
                self._cancel_mol_worker(silent=True, keep_probe=True)
        reason = self._edit_block_reason()
        loaded = getattr(self, "_structure_cache", None) is not None
        n_sel = len(self._selected_atoms) if loaded else 0
        unit = self.doc.unit_structure if not reason else None
        panel.set_state(block_reason=reason, n_selected=n_sel, has_cell=unit is not None and structure_cell(unit) is not None)
        self._sync_scan_selection_display(unit)

    def _sync_scan_selection_display(self, unit: dict[str, Any] | None) -> None:
        panel = self.mol_builder_panel
        if panel is None:
            return
        if unit is None:
            panel.set_scan_selection(None)
            return
        rows = list(dict.fromkeys(self._display_to_unit_indices(self._ordered_selection())))
        kind_map = {2: "distance", 3: "angle", 4: "dihedral"}
        kind = kind_map.get(len(rows))
        if kind is None:
            panel.set_scan_selection(None)
            return
        # Fast O(1) measurement on only the 2-4 selected rows (avoids O(n) validation per click)
        raw_pos = unit.get("positions")
        syms = unit.get("symbols") or ()
        if raw_pos is None or any(not (0 <= i < len(raw_pos) and 0 <= i < len(syms)) for i in rows):
            panel.set_scan_selection(None)
            return
        sub_pos = np.asarray([raw_pos[i] for i in rows], dtype=np.float64)
        cell = structure_cell(unit)
        raw_pbc = unit.get("pbc")
        pbc = (
            (bool(raw_pbc[0]), bool(raw_pbc[1]), bool(raw_pbc[2]))
            if cell is not None and isinstance(raw_pbc, (list, tuple, np.ndarray)) and len(raw_pbc) == 3
            else ((True, True, True) if cell is not None else (False, False, False))
        )
        from atmos_studio.core.relax_worker import _Frame as _RwFrame, _measure_internal as _rw_measure

        sub_frame = _RwFrame(
            [str(syms[i]) for i in rows],
            sub_pos,
            cell,
            pbc,
            list(range(len(rows))),
            np.zeros((len(rows), 3), dtype=bool),
        )
        val = _rw_measure(sub_pos, sub_frame, kind, list(range(len(rows))), np)
        lbl = "–".join(f"{syms[i]}{i + 1}" for i in rows)
        panel.set_scan_selection(kind, lbl, val, atom_indices=tuple(rows))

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
                site = self._pick_adsorption_site(unit, matches, float(height))
            plan = plan_adsorbate_placement(unit, frag, site, height=float(height))
        except ValueError as exc:
            return self._mol_refuse(f"Could not adsorb {frag.key}: {exc}", 4600)
        return self._commit_builder_op("add_fragment", plan.op_params, notes=[self._clash_note(plan.clash_count), plan.warning or ""])

    def _pick_adsorption_site(self, unit: dict[str, Any], sites: list[Any], height: float) -> Any:
        """Prefer sites anchored on the user's selected substrate atom(s), else least crowded."""
        sel_uids = set(self._selected_unit_uids()) if hasattr(self, "_selected_unit_uids") else set()
        if sel_uids:
            uids = structure_uids(dict(unit))
            sel_idx = {i for i, u in enumerate(uids) if u in sel_uids}
            if sel_idx:
                exact = [s for s in sites if set(s.host_indices) == sel_idx]
                if exact:
                    return self._least_crowded_site(unit, exact, height)
                scored = [(len(set(s.host_indices) & sel_idx), s) for s in sites]
                best_overlap = max((n for n, _ in scored), default=0)
                if best_overlap > 0:
                    subset = [s for n, s in scored if n == best_overlap]
                    return self._least_crowded_site(unit, subset, height)
        return self._least_crowded_site(unit, sites, height)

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
        backend = str(opts.get("backend") or "declash").strip().lower()
        note = ""
        if backend in LEGACY_MLIP_BACKENDS:
            note, backend = legacy_backend_note(backend), "mace"
        if backend not in RELAX_BACKENDS:
            return self._mol_refuse(f"Unknown relaxation backend {backend!r}")
        mace_kwargs: dict[str, Any] = {}
        if backend == "mace":
            if panel is not None:
                opts = {**panel.mace_options(), **opts}  # a legacy request carries no MACE options
                explicit_model = (options or {}).get("model")
                if explicit_model and explicit_model != panel.mace_model() and "head" not in (options or {}):
                    opts.pop("head", None)
            mace_kwargs = {k: opts[k] for k in MACE_OPTION_KEYS if opts.get(k)}
            problem = self._mace_model_problem(str(mace_kwargs.get("model") or DEFAULT_MACE_MODEL))
            if problem:
                self._mol_status(problem, warn=True)
                return self._mol_refuse(problem, 5200)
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
        daemon = getattr(self, "_relax_daemon", None)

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
                daemon=daemon,
                **mace_kwargs,
            )

        start = f"{label}: starting the worker…"
        self._launch_mol_task("relax", job, f"{note} · {start}" if note else start, {"backend": backend, **mace_kwargs})
        return True

    def _mace_model_problem(self, model: str) -> str:
        """Why a local MACE checkpoint cannot relax the open structure ('' when it can, as far as known)."""
        if not model.startswith("file:"):
            return ""
        path = model.removeprefix("file:")
        if not Path(path).is_file():
            return f"MACE model file is missing: {path}"
        entry = self._saved_mace_model(path)
        stamp = _file_stamp(path)
        if entry is not None and stamp is not None and (entry.get("mtime"), entry.get("size")) != stamp:
            return f"{Path(path).name} changed on disk; re-select it to inspect and confirm trust before relaxing"
        supported = set((entry or {}).get("elements") or ())
        if not supported:
            return ""
        missing = sorted(set(map(str, self.doc.unit_structure.get("symbols") or ())) - supported)
        if missing:
            return f"{Path(path).name} does not support element(s): {', '.join(missing)}"
        return ""

    def _commit_relax_result(self, result: RelaxResult) -> bool:
        label = RELAX_BACKENDS.get(result.backend, result.backend)
        model = result.metadata.get("model")
        if result.backend == "mace" and model:
            head = result.metadata.get("head")
            label += f" ({mace_model_label(str(model))}{f', head {head}' if head else ''})"
        if result.op_params is None:
            text = result.summary or f"{label}: no atom moved"
            self._mol_status(text)
            self._flash_status(text, 3200)
            return False
        if self._commit_edit("set_positions", result.op_params) is None:
            self._mol_status("")
            return False
        parts = [
            f"{label}: {len(result.moved_indices)} atom(s) moved in {result.steps} step(s)",
            "converged" if result.converged else "not converged",
        ]
        cueq = str(result.metadata.get("cueq") or "")
        if cueq.startswith("off ("):
            parts.append(f"cuEq {cueq}")
        if result.energy_ev is not None:
            parts.append(f"E = {result.energy_ev:.4f} eV")
        if result.max_force_ev_a is not None:
            parts.append(f"max |F| = {result.max_force_ev_a:.3f} eV/Å")
        text = " · ".join(parts)
        self._mol_status(text, warn=not result.converged)
        self._flash_status(text, 5200)
        return True

    # -- Solvent / Electrolyte Box Packer --

    def run_pack_solvent(self, options: dict[str, Any] | None = None) -> bool:
        """Pack multi-component solvent / electrolyte into slab vacuum (in-place) or a new periodic box."""
        if self._mol_task is not None:
            return self._mol_refuse("A worker task is already running; wait for it or click Cancel", 3200)
        panel = self.mol_builder_panel
        opts = dict(panel.pack_options() if panel is not None else {})
        opts.update(options or {})
        mode = str(opts.get("mode") or "slab").strip().lower()
        components = list(opts.get("components") or ())
        if not components:
            return self._mol_refuse("Select or add at least one molecule species to pack", 3200)
        tol = float(opts.get("tolerance", 2.0))
        raw_seed = opts.get("seed")
        seed = int(raw_seed) if raw_seed is not None else int(time.time_ns() % 2_000_000_000)
        base_struct: dict[str, Any] | None = None
        if mode == "slab":
            reason = self._edit_block_reason()
            if reason:
                return self._mol_refuse(reason, 3200)
            unit = self.doc.unit_structure
            if unit is None or structure_cell(unit) is None:
                return self._mol_refuse("Slab vacuum packing needs a 3D periodic cell; switch to New Periodic Box", 4200)
            base_struct = copy.deepcopy(unit)
        elif mode == "box":
            cap = self._tab_capacity_note()
            if cap:
                return self._mol_refuse(cap, 4200)
        else:
            return self._mol_refuse(f"Unknown pack mode {mode!r}")

        def job(cancel: threading.Event, _progress: Callable[[dict[str, Any]], None]) -> Any:
            from atmos_studio.core.packer import pack_into_structure, pack_new_box

            if cancel.is_set():
                raise RelaxWorkerError("Cancelled", error_kind="cancelled")
            if mode == "slab" and base_struct is not None:
                return pack_into_structure(
                    base_struct,
                    components,
                    z_min=opts.get("z_min"),
                    z_max=opts.get("z_max"),
                    tolerance=tol,
                    seed=seed,
                    cancel_event=cancel,
                )
            box_l = float(opts.get("box_l", 15.0))
            return pack_new_box(
                components,
                box_size=(box_l, box_l, box_l),
                density_g_cm3=opts.get("density"),
                tolerance=tol,
                seed=seed,
                cancel_event=cancel,
            )

        spec_desc = ", ".join(f"{int(c)}×{k}" for k, c in components)
        payload: dict[str, Any] = {
            "mode": "edit" if mode == "slab" else "tab",
            "pack_mode": mode,
            "n_base": len(base_struct.get("symbols") or ()) if base_struct is not None else 0,
            "spec_desc": spec_desc,
        }
        self._launch_mol_task("pack", job, "Packing solvent / electrolyte…", payload)
        return True

    def _finish_pack(self, state: dict[str, Any], res: Any) -> None:
        if state["payload"].get("pack_mode") == "slab":
            if not self._mol_state_current(state):
                text = "Slab packing result dropped: the structure changed while it ran"
                self._mol_status(text, warn=True)
                self._flash_status(text, 4200)
                return
            n_base = int(state["payload"].get("n_base", 0))
            new_syms = [str(s) for s in (res.structure.get("symbols") or ())[n_base:]]
            new_pos = [list(map(float, p)) for p in (res.structure.get("positions") or ())[n_base:]]
            spec_desc = str(state["payload"].get("spec_desc") or "Solvent")
            if not new_syms:
                self._mol_status(res.summary, warn=bool(res.warning))
                self._flash_status(res.summary, 4200)
                return
            ok = self._commit_builder_op(
                "add_fragment",
                {
                    "symbols": new_syms,
                    "positions": new_pos,
                    "label": f"Pack {spec_desc}",
                },
                notes=[res.warning or ""],
            )
            if ok:
                self._mol_status(res.summary if not res.warning else f"{res.summary} · {res.warning}", warn=bool(res.warning))
                self._flash_status(res.summary, 5200)
            return

        from atmos_studio.convert import export_structure_file

        out_dir = Path(getattr(self, "_derived_structure_dir", None) or (Path.home() / ".atmos" / "derived")).expanduser()
        slug = "packed_slab" if "slab" in str(res.structure.get("source", "")) else "packed_box"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{slug}.extxyz"
            k = 2
            while path.exists():
                path = out_dir / f"{slug}_{k}.extxyz"
                k += 1
            export_structure_file(path, res.structure, scope="unit", fmt="extxyz")
        except (OSError, ValueError) as exc:
            msg = f"Could not write packed structure: {exc}"
            self._mol_status(msg, warn=True)
            self._flash_status(msg, 4600)
            return
        if not self.open_in_new_tab(path):
            msg = f"Tab limit reached; saved packed structure to {path}"
            self._mol_status(msg, warn=True)
            self._flash_status(msg, 6000)
            return
        text = res.summary if not res.warning else f"{res.summary} · {res.warning}"
        self._mol_status(text, warn=bool(res.warning))
        self._flash_status(text, 6200 if res.warning else 4600)

    # -- Constrained Relax & 1D PES Scan --

    def run_constrained_scan_task(self, options: dict[str, Any] | None = None, *, atom_indices: list[int] | None = None) -> bool:
        """Run single-target constrained relax (1 undo step) or 1D relaxed PES scan (new tab + interactive plot)."""
        if self._mol_task is not None:
            return self._mol_refuse("A worker task is already running; wait for it or click Cancel", 3200)
        reason = self._edit_block_reason()
        if reason:
            return self._mol_refuse(reason, 3200)
        rows = list(dict.fromkeys(atom_indices if atom_indices is not None else self._display_to_unit_indices(self._ordered_selection())))
        kind_map = {2: "distance", 3: "angle", 4: "dihedral"}
        kind = kind_map.get(len(rows))
        if kind is None:
            return self._mol_refuse("Select 2 (distance), 3 (angle), or 4 (dihedral) distinct atoms", 3600)
        panel = self.mol_builder_panel
        opts = dict(panel.scan_options() if panel is not None else {})
        opts.update(options or {})
        backend = str(opts.get("backend") or "declash").strip().lower()
        if backend in LEGACY_MLIP_BACKENDS:
            backend = "mace"
        if backend in ("rdkit_mmff", "rdkit_uff"):
            return self._mol_refuse("Constrained relax / 1D scan uses ASE constraints; choose MACE, ASE EMT, or Declash", 4600)
        if backend not in RELAX_BACKENDS:
            return self._mol_refuse(f"Unknown backend {backend!r}")
        n_steps = max(1, int(opts.get("n_steps", 1)))
        if n_steps >= 2:
            cap = self._tab_capacity_note()
            if cap:
                return self._mol_refuse(cap, 4200)
        mace_kwargs: dict[str, Any] = {}
        if backend == "mace":
            if panel is not None:
                opts = {**panel.mace_options(), **opts}
            mace_kwargs = {k: opts[k] for k in MACE_OPTION_KEYS if opts.get(k)}
            problem = self._mace_model_problem(str(mace_kwargs.get("model") or DEFAULT_MACE_MODEL))
            if problem:
                self._mol_status(problem, warn=True)
                return self._mol_refuse(problem, 5200)

        unit = self.doc.unit_structure
        start_val = float(opts.get("start_value", 2.0))
        end_val = float(opts.get("end_value", start_val))
        fmax = float(opts.get("fmax", 0.05))
        max_steps = int(opts.get("max_steps", 80))
        structure = {k: copy.deepcopy(unit[k]) for k in _RELAX_PAYLOAD_KEYS if unit.get(k) is not None}
        saved_scalars = copy.deepcopy(unit["scalars"]) if isinstance(unit.get("scalars"), dict) else None
        scan_timeout_s = max(RELAX_TIMEOUT_S, float(n_steps) * 120.0)

        if backend == "declash" and n_steps == 1:
            try:
                res = run_constrained_scan(
                    structure,
                    constraint_kind=kind,
                    atom_indices=rows,
                    start_value=start_val,
                    n_steps=1,
                    backend="declash",
                    max_steps=max_steps,
                    in_process_declash=True,
                )
            except RelaxWorkerError as exc:
                text = _worker_error_text(exc)
                self._mol_status(text, warn=True)
                return self._mol_refuse(text, 4600)
            self._finish_scan_single(res)
            return True

        python_exe = self._mol_worker_python or None
        daemon = getattr(self, "_relax_daemon", None)

        def job(cancel: threading.Event, progress: Callable[[dict[str, Any]], None]) -> ScanResult:
            return run_constrained_scan(
                structure,
                constraint_kind=kind,
                atom_indices=rows,
                start_value=start_val,
                end_value=end_val,
                n_steps=n_steps,
                backend=backend,
                fmax=fmax,
                max_steps=max_steps,
                python_exe=python_exe,
                timeout_s=scan_timeout_s,
                cancel_event=cancel,
                on_progress=progress,
                in_process_declash=True,
                daemon=daemon,
                **mace_kwargs,
            )

        lbl = RELAX_BACKENDS[backend]
        banner = f"Constrained {kind} ({lbl})…" if n_steps == 1 else f"1D {kind} scan ({n_steps} steps, {lbl})…"
        self._launch_mol_task(
            "scan",
            job,
            banner,
            {
                "n_steps": n_steps,
                "mode": "tab" if n_steps >= 2 else "edit",
                "structure": structure,
                "scalars": saved_scalars,
            },
        )
        return True

    def _finish_scan_single(self, res: ScanResult) -> bool:
        if res.op_params is None:
            self._mol_status(res.summary)
            self._flash_status(res.summary, 3600)
            return False
        if self._commit_edit("set_positions", res.op_params) is None:
            self._mol_status("")
            return False
        warn = not (res.converged[0] if res.converged else True)
        self._mol_status(res.summary, warn=warn)
        self._flash_status(res.summary, 5200)
        return True

    def _finish_scan(self, state: dict[str, Any], res: ScanResult) -> None:
        if len(res.frames_positions) <= 1:
            if not self._mol_state_current(state):
                text = "Constrained relax result dropped: the structure changed while it ran"
                self._mol_status(text, warn=True)
                self._flash_status(text, 4200)
                return
            self._finish_scan_single(res)
            return

        import ase.io
        from atmos_studio.convert import neutral_dict_to_atoms

        base = dict(state["payload"].get("structure") or {})
        saved_scalars = state["payload"].get("scalars")
        if isinstance(saved_scalars, dict):
            base["scalars"] = saved_scalars
        atoms_list: list[Any] = []
        for idx, frame_pos in enumerate(res.frames_positions):
            fr = dict(base)
            fr["positions"] = [list(p) for p in frame_pos]
            e_val = res.energies_ev[idx] if idx < len(res.energies_ev) else None
            if e_val is not None:
                fr["energy_ev"] = float(e_val)
            else:
                fr.pop("energy_ev", None)
            at = neutral_dict_to_atoms(fr)
            at.info["scan_kind"] = res.constraint_kind
            at.info["scan_target"] = float(res.target_values[idx])
            at.info["scan_actual"] = float(res.actual_values[idx])
            atoms_list.append(at)

        out_dir = Path(getattr(self, "_derived_structure_dir", None) or (Path.home() / ".atmos" / "derived")).expanduser()
        slug = f"scan_{res.constraint_kind}_{_slug('_'.join(res.atom_labels))}"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{slug}.extxyz"
            k = 2
            while path.exists():
                path = out_dir / f"{slug}_{k}.extxyz"
                k += 1
            ase.io.write(str(path), atoms_list, format="extxyz")
        except (OSError, ValueError) as exc:
            msg = f"Could not write 1D scan trajectory: {exc}"
            self._mol_status(msg, warn=True)
            self._flash_status(msg, 4600)
            return

        if not self.open_in_new_tab(path):
            msg = f"Tab limit reached; saved 1D scan trajectory to {path}"
            self._mol_status(msg, warn=True)
            self._flash_status(msg, 6000)
            return

        # M1: Defer PES plot publication until the new tab's async inspect finishes so load_gen & source_path match
        self._pending_scan_plot = (_path_key(str(path)), res)
        all_conv = all(res.converged)
        self._mol_status(res.summary, warn=not all_conv)
        self._flash_status(res.summary, 6000)

    def _publish_scan_pes_plot(self, res: ScanResult) -> None:
        if not hasattr(self, "_publish_plot"):
            return
        from .plot_widget import SERIES_COLORS, PlotSeries, PlotSpec

        xs = np.asarray(res.actual_values, dtype=np.float64)
        raw_es = [e for e in res.energies_ev if e is not None and math.isfinite(e)]
        has_e = len(raw_es) == len(res.actual_values) and len(raw_es) > 0
        if has_e:
            es = np.asarray(res.energies_ev, dtype=np.float64)
            e_min = float(np.min(es))
            rel_e = es - e_min
            y_label = "ΔE (eV)"
            ann = f"ΔE_max = {float(np.max(rel_e)):.3f} eV"
        else:
            es = np.zeros_like(xs)
            rel_e = np.zeros_like(xs)
            y_label = "ΔE (eV, N/A for Declash)"
            ann = "Geometry scan (Declash)"

        coord_label = "–".join(res.atom_labels)
        rows = tuple(
            (
                idx,
                f"{res.target_values[idx]:.6f}",
                f"{res.actual_values[idx]:.6f}",
                "" if res.energies_ev[idx] is None else f"{float(res.energies_ev[idx]):.6f}",
                f"{float(rel_e[idx]):.6f}",
                "" if res.max_forces_ev_a[idx] is None else f"{float(res.max_forces_ev_a[idx]):.4f}",
                bool(res.converged[idx]),
            )
            for idx in range(len(res.actual_values))
        )
        spec = PlotSpec(
            kind="line",
            title=f"Relaxed 1D PES Scan ({coord_label})",
            subtitle=f"{res.summary} · click any point to view geometry",
            x_label=f"{res.constraint_kind.title()} {coord_label} ({res.unit})",
            y_label=y_label,
            annotation=ann,
            series=(
                PlotSeries(
                    label="Relaxed PES",
                    x=xs,
                    y=rel_e,
                    color=SERIES_COLORS[0],
                    markers=True,
                    line=True,
                    frame_indices=tuple(range(len(res.actual_values))),
                ),
            ),
            csv_header=("step", "target", "actual", "energy_eV", "rel_energy_eV", "max_force_eV_A", "converged"),
            csv_rows=rows,
        )
        self._publish_plot(spec, track_revision=False)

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
        daemon = getattr(self, "_relax_daemon", None)

        def job(cancel: threading.Event, _progress: Callable[[dict[str, Any]], None]) -> Smiles3DResult:
            return build_smiles_3d(
                text,
                python_exe=python_exe,
                timeout_s=SMILES_TIMEOUT_S,
                cancel_event=cancel,
                daemon=daemon,
            )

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
        daemon = getattr(self, "_relax_daemon", None)

        def job(cancel: threading.Event, _progress: Callable[[dict[str, Any]], None]) -> WorkerProbeResult:
            return probe_relax_backends(
                python_exe=python_exe,
                timeout_s=PROBE_TIMEOUT_S,
                cancel_event=cancel,
                daemon=daemon,
            )

        self._launch_mol_task("probe", job, "Probing the worker Python…")
        return True

    def _finish_worker_probe(self, res: WorkerProbeResult) -> None:
        have = [k for k in RELAX_BACKENDS if k != "declash" and res.available(k)]
        missing = [k for k in RELAX_BACKENDS if k != "declash" and not res.available(k)]
        text = f"Python {res.python_version}: " + (", ".join(RELAX_BACKENDS[k] for k in have) or "no optional backend")
        if missing:
            text += f" · missing {', '.join(RELAX_BACKENDS[k] for k in missing)}"
        self._mol_status(text)

    # -- local MACE models --

    def _saved_mace_model(self, path: str) -> dict[str, Any] | None:
        key = _path_key(path)
        return next((e for e in self._mace_models if _path_key(e["path"]) == key), None)

    def _refresh_mace_models(self, select: str | None = None) -> None:
        panel = self.mol_builder_panel
        if panel is not None:
            items = [(f"file:{e['path']}", _mace_entry_text(e)) for e in self._mace_models]
            panel.set_local_mace_models(items, select=select)

    def _ask_trust_mace_checkpoint(self, path: str) -> bool:
        if not getattr(self, "_prompt_missing_blender", False):
            return False
        reply = QMessageBox.question(
            self,
            "Trust Local MACE Checkpoint?",
            f"Inspecting '{Path(path).name}' may need to unpickle a PyTorch checkpoint "
            "if safe weights-only loading fails. Only proceed for files you trust.\n\n"
            "Allow fallback unpickling if needed?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _browse_mace_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Trusted Local MACE Model", "", MACE_FILE_FILTER)
        if not path:
            return
        self.add_mace_model(path, trust_checkpoint=self._ask_trust_mace_checkpoint(path))

    def add_mace_model(self, path: str, *, trust_checkpoint: bool = False) -> bool:
        """Save a local MACE checkpoint and select it; its heads / elements are read once in the worker."""
        path = str(Path(path).expanduser().resolve())
        stamp = _file_stamp(path)
        if stamp is None:
            text = f"MACE model file not found: {path}"
            self._mol_status(text, warn=True)
            return self._mol_refuse(text, 4200)
        entry = self._saved_mace_model(path)
        if entry is not None and (entry.get("mtime"), entry.get("size")) == stamp:
            entry["last_used"] = time.time()
            self._mace_models = [entry] + [e for e in self._mace_models if e is not entry]
            self._refresh_mace_models(select=f"file:{entry['path']}")
            return True
        if self._mol_task is not None:
            return self._mol_refuse("A worker task is already running; wait for it or click Cancel", 3200)
        python_exe = self._mol_worker_python or None
        daemon = getattr(self, "_relax_daemon", None)

        def job(cancel: threading.Event, _progress: Callable[[dict[str, Any]], None]) -> MaceModelInfo:
            return inspect_mace_model(
                path,
                python_exe=python_exe,
                timeout_s=INSPECT_TIMEOUT_S,
                cancel_event=cancel,
                trust_checkpoint=trust_checkpoint,
                daemon=daemon,
            )

        self._launch_mol_task("inspect", job, "Inspecting MACE model…", {"path": path})
        return True

    def _finish_mace_inspect(self, info: MaceModelInfo) -> None:
        old = self._saved_mace_model(info.path)
        entry = _mace_entry(info, alias=(old or {}).get("alias"))
        rest = [e for e in self._mace_models if e is not old]
        self._mace_models = [entry] + rest[: MAX_SAVED_MACE_MODELS - 1]
        self._refresh_mace_models(select=f"file:{info.path}")
        self._mol_status(f"MACE model ready: {_mace_summary(entry)}")

    def _on_mace_model_selected(self, value: str) -> None:
        panel = self.mol_builder_panel
        if panel is None:
            return
        if self._mol_task is None:
            self._mol_status("")
        entry = self._saved_mace_model(value.removeprefix("file:")) if value.startswith("file:") else None
        if entry is None:
            panel.set_mace_heads(())
            panel.set_mace_info("")
            return
        stamp = _file_stamp(entry["path"])
        if stamp is None:
            panel.set_mace_heads(())
            panel.set_mace_info("")
            self._mol_status(f"{Path(entry['path']).name} is missing on disk; browse to it again or remove it (×)", warn=True)
            return
        if not getattr(self, "_restoring_mol_settings", False) and (entry.get("mtime"), entry.get("size")) != stamp and self._mol_task is None:
            self.add_mace_model(entry["path"], trust_checkpoint=self._ask_trust_mace_checkpoint(entry["path"]))  # the file changed since it was inspected
            return
        entry["last_used"] = time.time()
        panel.set_mace_heads(tuple(entry.get("heads") or ()), entry.get("default_head"))
        panel.set_mace_info(_mace_summary(entry))

    def forget_mace_model(self, value: str) -> bool:
        """Drop a saved local model from the list (the file is kept)."""
        entry = self._saved_mace_model(str(value).removeprefix("file:"))
        if entry is None:
            return False
        self._mace_models = [e for e in self._mace_models if e is not entry]
        self._refresh_mace_models(select=DEFAULT_MACE_MODEL)
        self._mol_status(f"Removed {Path(entry['path']).name} from the MACE model list")
        return True

    def _restore_mol_builder_settings(self, qs: Any) -> None:
        if qs.contains(WORKER_PYTHON_KEY):
            self._set_mol_worker_python(str(qs.value(WORKER_PYTHON_KEY) or ""))
        try:
            saved = json.loads(str(qs.value(MACE_MODELS_KEY) or "[]"))
            selection = json.loads(str(qs.value(MACE_SELECTION_KEY) or "{}"))
        except ValueError:
            saved, selection = [], {}
        if not isinstance(selection, dict):
            selection = {}
        self._mace_models = [e for e in saved if isinstance(e, dict) and isinstance(e.get("path"), str)][:MAX_SAVED_MACE_MODELS] if isinstance(saved, list) else []
        panel = self.mol_builder_panel
        if panel is None:
            return
        self._restoring_mol_settings = True
        try:
            panel.set_mace_advanced(device=selection.get("device"), dtype=selection.get("dtype"), cueq=selection.get("cueq"))
            self._refresh_mace_models(select=str(selection.get("model") or DEFAULT_MACE_MODEL))
            head = selection.get("head")
            if head and panel.combo_mace_head.findData(head) >= 0:
                panel.combo_mace_head.setCurrentIndex(panel.combo_mace_head.findData(head))
        finally:
            self._restoring_mol_settings = False

    def _save_mol_builder_settings(self, qs: Any) -> None:
        qs.setValue(WORKER_PYTHON_KEY, self._mol_worker_python)
        qs.setValue(MACE_MODELS_KEY, json.dumps(self._mace_models[:MAX_SAVED_MACE_MODELS]))
        if self.mol_builder_panel is not None:
            qs.setValue(MACE_SELECTION_KEY, json.dumps(self.mol_builder_panel.mace_options()))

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
        self._sync_release_worker_btn()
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
        elif event.get("atmos_event") == "scan_step":
            state.setdefault("streamed_steps", []).append(dict(event))
            idx = int(event.get("scan_index", 0)) + 1
            total = int(event.get("n_steps", 1))
            val = event.get("actual_value", event.get("target_value"))
            text = f"1D scan: step {idx}/{total}"
            if val is not None:
                text += f" ({float(val):.2f})"
            if event.get("energy_ev") is not None:
                text += f" · E = {float(event['energy_ev']):.4f} eV"
            if event.get("max_force_ev_a") is not None:
                text += f" · max |F| = {float(event['max_force_ev_a']):.3f} eV/Å"
            self._mol_status(text)
        elif event.get("message"):
            self._mol_status(str(event["message"]))

    def _sync_release_worker_btn(self) -> None:
        btn = getattr(self, "btn_release_worker", None)
        if btn is None:
            return
        daemon = getattr(self, "_relax_daemon", None)
        alive = bool(daemon is not None and daemon.is_alive())
        btn.setVisible(alive and self._mol_task is None)

    def release_relax_worker(self) -> bool:
        """Unload cached calculators in the warm worker daemon to free RAM / GPU VRAM."""
        if self._mol_task is not None:
            return self._mol_refuse("Cannot release worker memory while a task is running", 2800)
        daemon = getattr(self, "_relax_daemon", None)
        if daemon is None or not daemon.is_alive():
            self._sync_release_worker_btn()
            return False
        ok = bool(daemon.release())
        self._sync_release_worker_btn()
        msg = "Released warm worker calculator cache" if ok else "Worker cache already released"
        self._mol_status(msg)
        self._flash_status(msg, 2800)
        return ok

    def shutdown_relax_daemon(self) -> None:
        """Terminate the warm relax worker subprocess (called on window close)."""
        daemon = getattr(self, "_relax_daemon", None)
        if daemon is not None:
            daemon.shutdown()
        self._sync_release_worker_btn()

    def _on_mol_task_finished(self, seq: int, task: str, result: Any, error: Any) -> None:
        state = self._mol_task
        if state is None or seq != state["seq"] or seq != self._mol_req_seq:
            return  # cancelled or superseded: the reply is stale
        self._mol_task = None
        self._mol_cancel_event = None
        if self.mol_builder_panel is not None:
            self.mol_builder_panel.set_busy(False)
        self._sync_release_worker_btn()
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
        elif task == "pack":
            self._finish_pack(state, result)
        elif task == "scan":
            self._finish_scan(state, result)
        elif task == "probe":
            self._finish_worker_probe(result)
        elif task == "inspect":
            self._finish_mace_inspect(result)

    def _cancel_mol_worker(self, *, silent: bool = False, keep_probe: bool = False) -> bool:
        """Stop the running worker request (its late reply is ignored); True when one was running."""
        if getattr(self, "_closing", False):
            self.shutdown_relax_daemon()
        state = getattr(self, "_mol_task", None)
        if state is None:
            return False
        # M4: Switching tabs must not silently kill doc-free tasks or tab-spawning pack / 1D scan jobs
        if keep_probe and (state["task"] in _DOC_FREE_TASKS or state.get("payload", {}).get("mode") == "tab"):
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
        self._sync_release_worker_btn()
        if not silent:
            self._flash_status("Molecular Builder task cancelled; the structure is unchanged", 2800)
        return True

    # -- command palette --

    def _mol_builder_palette_entries(self) -> list[dict[str, Any]]:
        return [
            {"id": "mol_fragments", "label": "Molecular Builder: Fragment Library", "category": "Edit", "shortcut": "", "keywords": "molecule fragment adsorbate graft place electrolyte functional group library", "callback": lambda: self.reveal_molecular_builder("search")},
            {"id": "mol_cap_h", "label": "Molecular Builder: Cap Hydrogens (Preview)", "category": "Edit", "shortcut": "", "keywords": "cap hydrogen saturate valence add h passivate", "callback": lambda: self.preview_cap_hydrogens()},
            {"id": "mol_declash", "label": "Molecular Builder: Quick Declash", "category": "Edit", "shortcut": "", "keywords": "declash clean overlap clash push apart", "callback": lambda: self.run_mol_relax({"backend": "declash"})},
            {"id": "mol_relax", "label": "Molecular Builder: Quick Relax", "category": "Edit", "shortcut": "", "keywords": "relax optimize geometry mlip mace fine-tuned rdkit mmff uff emt", "callback": lambda: self.run_mol_relax()},
            {"id": "mol_pack", "label": "Molecular Builder: Pack Solvent / Box", "category": "Edit", "shortcut": "", "keywords": "packmol pack solvent electrolyte water box slab vacuum", "callback": lambda: self._reveal_pack_section()},
            {"id": "mol_scan", "label": "Molecular Builder: Constrained Relax & 1D Scan", "category": "Edit", "shortcut": "", "keywords": "xtb scan constrained relax pes distance angle dihedral fixinternals", "callback": lambda: self._reveal_scan_section()},
            {"id": "mol_smiles", "label": "Molecular Builder: SMILES to 3D", "category": "Edit", "shortcut": "", "keywords": "smiles rdkit 3d embed molecule build", "callback": lambda: self.reveal_molecular_builder("smiles")},
            {"id": "mol_release_worker", "label": "Molecular Builder: Release Worker Memory", "category": "Edit", "shortcut": "", "keywords": "release unload mace gpu vram worker daemon memory cache", "callback": lambda: self.release_relax_worker()},
        ]

    def _reveal_pack_section(self, *, mode: str | None = None) -> None:
        self.reveal_molecular_builder("search")
        if self.mol_builder_panel is not None:
            if mode is not None:
                idx = self.mol_builder_panel.combo_pack_mode.findData(mode)
                if idx >= 0:
                    self.mol_builder_panel.combo_pack_mode.setCurrentIndex(idx)
            self.mol_builder_panel.btn_pack_toggle.setChecked(True)

    def _reveal_scan_section(self) -> None:
        panel = self.mol_builder_panel
        if panel is not None and hasattr(self, "reveal_module"):
            self.reveal_module("relax_pes", section=panel.sec_mol_scan)
            panel.btn_scan_toggle.setChecked(True)


__all__ = ["MolBuilderControllerMixin", "open_space_point"]
