"""Main-window glue for Slice 2A crystallography: Symmetry & Wyckoff, (hkl) lattice planes and
crystallographic camera alignment.

State owned here (all captured by the undo snapshot, so it also follows document tabs):

- ``_lattice_planes``: normalized ``style.lattice_planes`` specs. ``_resolve_style_dict`` writes them
  into the style only when the list is non-empty, and ``_refresh_structure_annotations`` turns them
  into world-space polygons (``structure["lattice_planes"]``) that the OpenGL viewport and the
  Blender scene builder both draw, so the two renderers agree.
- ``_site_label_overrides``: ``{unit uid: label}`` from "Apply Wyckoff as Site Labels". A workspace
  overlay on the displayed ``site_labels`` (by uid, so every periodic copy follows) rather than an
  L1 edit: it never changes the saved or exported structure.

Miller indices always refer to the *unit* cell (``doc.unit_structure``), also when the display shows
an integer supercell or a fractional boundary; planes are clipped to the displayed fractional box.
spglib is only imported inside ``analyze_symmetry`` / ``standardize_structure`` calls.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PySide6.QtCore import QPoint

from atmos_studio.convert import structure_uids
from atmos_studio.core.crystallography import (
    DEFAULT_LATTICE_PLANE_ALPHA,
    DEFAULT_LATTICE_PLANE_OFFSET,
    LATTICE_PLANE_PALETTE,
    analyze_symmetry,
    camera_quat_for_axis,
    d_spacing,
    format_miller,
    miller_indices,
    normalize_lattice_planes,
    standardize_structure,
)
from atmos_studio.core.edit_tools import display_indices_for_uids, structure_cell
from atmos_studio.viewport3d import build_lattice_plane_meshes

from .cryst_widgets import (
    UNAVAILABLE_NOTE,
    AlignAxisPopover,
    LatticePlanesPanel,
    SymmetryWyckoffPanel,
)
from .document_tabs import MAX_OPEN_DOCS
from .widgets import CollapsibleSection

# Above this many unit atoms spglib only runs once the Symmetry section is expanded
SYMMETRY_EAGER_MAX_ATOMS = 2000
_PLANE_EDIT_KEYS = ("offset", "alpha", "color", "visible", "label")


class CrystallographyControllerMixin:
    """Structure-lens crystallography sections and camera alignment."""

    # -- construction --

    def _build_symmetry_section(self) -> CollapsibleSection:
        sec = CollapsibleSection("Symmetry & Wyckoff", expanded=False)
        sec.setToolTip("Space group, point group and Wyckoff orbits (spglib) of the unit cell")
        panel = SymmetryWyckoffPanel()
        panel.symprec_changed.connect(self._on_symprec_changed)
        panel.orbit_selected.connect(self._on_wyckoff_orbit_selected)
        panel.apply_labels_requested.connect(self.apply_wyckoff_site_labels)
        panel.standardize_requested.connect(lambda prim: self.standardize_in_place(bool(prim)))
        sec.body_layout.addWidget(panel)
        sec.toggled.connect(lambda expanded: expanded and self._sync_crystallography_panels())
        self.symmetry_panel = panel
        self.sec_symmetry = sec
        return sec

    def _build_lattice_planes_section(self) -> CollapsibleSection:
        sec = CollapsibleSection("Lattice Planes (hkl)", expanded=False)
        sec.setToolTip("Translucent (hkl) planes drawn in the viewport and in Blender renders")
        panel = LatticePlanesPanel()
        panel.add_requested.connect(lambda spec: self.add_lattice_plane(spec["hkl"], spec.get("offset")))
        panel.plane_changed.connect(self.update_lattice_plane)
        panel.remove_requested.connect(self.remove_lattice_plane)
        panel.align_requested.connect(self._align_to_lattice_plane)
        panel.align_popover_requested.connect(lambda: self._show_align_popover(panel.btn_align_view))
        sec.body_layout.addWidget(panel)
        self.lattice_planes_panel = panel
        self.sec_lattice_planes = sec
        return sec

    def _reveal_crystallography_section(self, which: str) -> None:
        """Command palette: reveal the Crystallography module on Symmetry or Lattice Planes."""
        sec = getattr(self, "sec_symmetry" if which == "symmetry" else "sec_lattice_planes", None)
        if sec is None or not hasattr(self, "reveal_module"):
            return
        self.reveal_module("crystallography", section=sec)
        self._sync_crystallography_panels()

    # -- cell & structure context --

    def _crystal_unit(self) -> dict[str, Any] | None:
        """Unit structure of a loaded single-frame document, else ``None``."""
        if getattr(self, "_structure_cache", None) is None:
            return None
        if len(getattr(self, "_trajectory_frames", None) or []) > 1:
            return None
        return self.doc.unit_structure

    def _lattice_plane_basis(self) -> np.ndarray | None:
        """Unit cell that Miller indices refer to (``None`` without a periodic 3D cell).

        Prefers ``doc.unit_structure``. Multi-frame documents have no unit frame: their display
        cell is divided by the integer replicate when the boundary was built with ``atoms.repeat``.
        """
        unit = self._crystal_unit()
        cell = structure_cell(unit) if unit is not None else None
        if cell is not None:
            return cell
        disp = structure_cell(getattr(self, "_structure_cache", None))
        if disp is None:
            return None
        rep, bnd = self._current_boundary_and_replicate()
        integer_rep = all(abs(r - round(r)) <= 1e-6 and round(r) >= 1 for r in rep)
        if bnd is None and integer_rep:
            return disp / np.asarray([round(r) for r in rep], dtype=np.float64)[:, None]
        return disp

    def _display_origin(self) -> list[float]:
        raw = (self._structure_cache or {}).get("origin")
        if isinstance(raw, (list, tuple)) and len(raw) == 3:
            try:
                vals = [float(v) for v in raw]
            except (TypeError, ValueError):
                return [0.0, 0.0, 0.0]
            if all(math.isfinite(v) for v in vals):
                return vals
        return [0.0, 0.0, 0.0]

    def _plane_box(self) -> tuple[float, float, float, float, float, float]:
        """Fractional box (unit-cell coordinates) the displayed atoms fill."""
        rep, bnd = self._current_boundary_and_replicate()
        if bnd is not None:
            return tuple(float(v) for v in bnd)  # type: ignore[return-value]
        return (0.0, float(rep[0]), 0.0, float(rep[1]), 0.0, float(rep[2]))

    def _lattice_plane_meshes_for_display(self) -> list[dict[str, Any]] | None:
        """World-space plane polygons for ``structure["lattice_planes"]``; ``None`` when there are no planes.

        An empty list (planes but no usable cell) still overrides any style fallback in the renderers.
        """
        planes = getattr(self, "_lattice_planes", None)
        if not planes or getattr(self, "_structure_cache", None) is None:
            return None
        cell = self._lattice_plane_basis()
        if cell is None:
            return []
        try:
            return build_lattice_plane_meshes(planes, cell, origin=self._display_origin(), boundary=self._plane_box())
        except ValueError:
            return []

    # -- panel sync --

    def _current_symprec(self) -> float:
        panel = getattr(self, "symmetry_panel", None)
        return panel.symprec() if panel is not None else 1e-2

    def _current_symmetry_info(self) -> Any:
        """Cached ``SymmetryInfo`` of the current unit at the current symprec (``None`` if stale/unavailable)."""
        cache = getattr(self, "_symmetry_cache", None) or {}
        unit = self._crystal_unit()
        if unit is None or cache.get("unit") is not unit or cache.get("symprec") != self._current_symprec():
            return None
        return cache.get("info")

    def _symmetry_unavailable_note(self, unit: dict[str, Any] | None) -> str:
        n_frames = len(getattr(self, "_trajectory_frames", None) or [])
        if getattr(self, "_structure_cache", None) is not None and n_frames > 1:
            return f"{UNAVAILABLE_NOTE} (single frame; {n_frames} frames loaded)"
        if unit is None or structure_cell(unit) is None:
            return UNAVAILABLE_NOTE
        pbc = unit.get("pbc", True)
        if isinstance(pbc, (bool, np.bool_)):
            if not bool(pbc):
                return UNAVAILABLE_NOTE
        elif isinstance(pbc, (list, tuple, np.ndarray)) and not any(bool(p) for p in pbc):
            return UNAVAILABLE_NOTE
        return ""

    def _refresh_symmetry(self, *, force: bool = False) -> None:
        panel = getattr(self, "symmetry_panel", None)
        sec = getattr(self, "sec_symmetry", None)
        if panel is None or sec is None:
            return
        unit = self._crystal_unit()
        note = self._symmetry_unavailable_note(unit)
        if note:
            self._symmetry_cache = {}
            panel.set_unavailable(note)
            sec.set_active_badge(None)
            return
        symprec = panel.symprec()
        cache = self._symmetry_cache if isinstance(getattr(self, "_symmetry_cache", None), dict) else {}
        if not force and cache.get("unit") is unit and cache.get("symprec") == symprec:
            return  # up to date; widgets already show it
        n_atoms = len(unit.get("symbols") or [])
        if n_atoms > SYMMETRY_EAGER_MAX_ATOMS and not sec.is_expanded() and not force:
            self._symmetry_cache = {}
            panel.set_unavailable(f"{n_atoms} atoms: expand this section to analyze the symmetry.")
            sec.set_active_badge(None)
            return
        info = None
        err = ""
        try:
            info = analyze_symmetry(unit, symprec=symprec)
        except ImportError:
            err = "Symmetry analysis needs spglib (pip install spglib)."
        except ValueError as exc:
            err = f"No symmetry found at symprec = {symprec:g} Å: {exc}"
        self._symmetry_cache = {"unit": unit, "symprec": symprec, "info": info}
        if info is None:
            panel.set_unavailable(err)
            sec.set_active_badge(None)
            return
        panel.set_info(info)
        sec.set_active_badge(f"{info.international} (#{int(info.number)})")

    def _sync_lattice_planes_panel(self) -> None:
        panel = getattr(self, "lattice_planes_panel", None)
        sec = getattr(self, "sec_lattice_planes", None)
        if panel is None or sec is None:
            return
        panel.set_cell(self._lattice_plane_basis())
        planes = list(getattr(self, "_lattice_planes", []) or [])
        panel.set_planes(planes)
        n = len(planes)
        sec.set_active_badge(f"{n} plane{'s' if n != 1 else ''}" if n else None)

    def _sync_crystallography_panels(self) -> None:
        """Refresh both sections (cheap when nothing changed: symmetry is cached per unit + symprec)."""
        self._refresh_symmetry()
        self._sync_lattice_planes_panel()

    # -- lattice planes --

    def _next_plane_color(self) -> str:
        used = {str(p.get("color", "")).upper() for p in self._lattice_planes}
        for col in LATTICE_PLANE_PALETTE:
            if col.upper() not in used:
                return col
        return LATTICE_PLANE_PALETTE[len(self._lattice_planes) % len(LATTICE_PLANE_PALETTE)]

    def _plane_d(self, hkl: Sequence[int]) -> float | None:
        cell = self._lattice_plane_basis()
        if cell is None:
            return None
        try:
            return d_spacing(cell, hkl)
        except ValueError:
            return None

    def _commit_lattice_planes(self, planes: list[dict[str, Any]], status: str = "") -> None:
        self._lattice_planes = planes
        if self._structure_cache is not None:
            # Rebuild recomputes structure["lattice_planes"], records one undo step and refreshes Blender
            self._rebuild_viewport(reset_camera=False, trigger_preview=True, record_undo=True)
        self._sync_lattice_planes_panel()
        if status:
            self._flash_status(status, 2600)

    def add_lattice_plane(
        self,
        hkl: Sequence[int],
        offset: float | None = None,
        *,
        color: str | None = None,
        alpha: float = DEFAULT_LATTICE_PLANE_ALPHA,
        visible: bool = True,
    ) -> bool:
        """Add an ``(hkl)`` plane (offset in units of d, next palette color by default)."""
        if self._lattice_plane_basis() is None:
            self._flash_status(UNAVAILABLE_NOTE, 3200)
            return False
        try:
            hkl_int = [int(v) for v in miller_indices(hkl, name="hkl")]
            spec = {
                "hkl": hkl_int,
                "offset": float(DEFAULT_LATTICE_PLANE_OFFSET if offset is None else offset),
                "color": color or self._next_plane_color(),
                "alpha": float(alpha),
                "visible": bool(visible),
            }
            planes = normalize_lattice_planes([*self._lattice_planes, spec])
        except (TypeError, ValueError) as exc:
            self._flash_status(f"Cannot add plane: {exc}", 3600)
            return False
        d_val = self._plane_d(spec["hkl"])
        tail = f" · d = {d_val:.2f} Å" if d_val is not None else ""
        self._commit_lattice_planes(planes, f"Added plane {format_miller(spec['hkl'])}{tail}")
        return True

    def update_lattice_plane(self, index: int, changes: dict[str, Any]) -> bool:
        """Merge ``changes`` (offset / alpha / color / visible / label) into plane ``index``."""
        idx = int(index)
        if not 0 <= idx < len(self._lattice_planes):
            return False
        merged = dict(self._lattice_planes[idx])
        merged.update({k: v for k, v in dict(changes).items() if k in _PLANE_EDIT_KEYS})
        planes = [dict(p) for p in self._lattice_planes]
        planes[idx] = merged
        try:
            planes = normalize_lattice_planes(planes)
        except ValueError as exc:
            self._flash_status(f"Invalid plane setting: {exc}", 3600)
            self._sync_lattice_planes_panel()
            return False
        if planes == self._lattice_planes:
            return False
        self._commit_lattice_planes(planes)
        return True

    def remove_lattice_plane(self, index: int) -> bool:
        idx = int(index)
        if not 0 <= idx < len(self._lattice_planes):
            return False
        gone = self._lattice_planes[idx]
        planes = [dict(p) for k, p in enumerate(self._lattice_planes) if k != idx]
        self._commit_lattice_planes(planes, f"Removed plane {gone.get('label') or format_miller(gone['hkl'])}")
        return True

    def set_lattice_planes(self, planes: Any) -> list[dict[str, Any]]:
        """Replace every plane (validated like ``style.lattice_planes``); raises ``ValueError`` on bad specs."""
        norm = normalize_lattice_planes(planes)
        if norm != self._lattice_planes:
            self._commit_lattice_planes(norm)
        return list(self._lattice_planes)

    def _align_to_lattice_plane(self, index: int) -> bool:
        idx = int(index)
        if not 0 <= idx < len(self._lattice_planes):
            return False
        return self.align_camera_to_axis(self._lattice_planes[idx]["hkl"], kind="hkl")

    # -- symmetry actions --

    def _on_symprec_changed(self, value: float) -> None:
        self._refresh_symmetry(force=True)
        info = self._current_symmetry_info()
        if info is not None:
            self._flash_status(f"symprec {value:g} Å · {info.international} (#{int(info.number)})", 2600)

    def _on_wyckoff_orbit_selected(self, row: int) -> int:
        """Select every displayed atom (all periodic copies) of orbit ``row``; returns the atom count."""
        info = self._current_symmetry_info()
        if info is None:
            # Stale cache (e.g. a reload replaced the unit object): re-analyze, which also refreshes the table
            self._refresh_symmetry(force=True)
            info = self._current_symmetry_info()
        if info is None or not 0 <= int(row) < len(info.orbits) or self._structure_cache is None:
            return 0
        orb = info.orbits[int(row)]
        indices = display_indices_for_uids(self._structure_cache, orb.member_uids)
        if not indices:
            self._flash_status(f"No displayed atoms belong to {orb.label}", 2600)
            return 0
        self._apply_drawer_selection(indices)
        n = len(indices)
        self._flash_status(f"Selected {n} atom{'s' if n != 1 else ''} of {orb.label} ({orb.wyckoff})", 2600)
        return n

    def apply_wyckoff_site_labels(self) -> int:
        """Label every unit atom by its Wyckoff orbit (by uid); one undo step. Returns the labelled count."""
        info = self._current_symmetry_info()
        if info is None:
            self._refresh_symmetry(force=True)
            info = self._current_symmetry_info()
        if info is None or self._structure_cache is None:
            self._flash_status(UNAVAILABLE_NOTE, 3200)
            return 0
        overrides = {int(uid): str(label) for uid, label in zip(info.uids, info.site_labels)}
        if overrides == self._site_label_overrides:
            self._flash_status("Wyckoff site labels are already applied", 2400)
            return 0
        self._site_label_overrides = overrides
        self._rebuild_viewport(reset_camera=False, trigger_preview=True, record_undo=True)
        n_orbits = len(info.orbits)
        self._flash_status(
            f"Applied {n_orbits} Wyckoff site label{'s' if n_orbits != 1 else ''} to {len(overrides)} atoms (Ctrl+Z undoes)",
            3200,
        )
        return len(overrides)

    def _apply_site_label_overrides(self) -> bool:
        """Overlay ``_site_label_overrides`` on the displayed ``site_labels``; True when they changed.

        Labels are matched by uid, so boundary copies follow their unit atom. Atoms without an
        override keep their source label (or their element symbol). The structure dict is replaced
        by a shallow copy on change so the Document and data drawer see a new revision.
        """
        sc = getattr(self, "_structure_cache", None)
        if not isinstance(sc, dict):
            return False
        overrides = getattr(self, "_site_label_overrides", None) or {}
        was_active = bool(getattr(self, "_site_label_overlay_active", False))
        if not overrides and not was_active:
            return False
        syms = [str(s) for s in (sc.get("symbols") or [])]
        n = len(syms)
        base = getattr(self, "_base_structure_cache", None)
        pristine = base.get("site_labels") if isinstance(base, dict) else None
        if not (isinstance(pristine, list) and len(pristine) == n):
            pristine = None
        if overrides:
            uids = structure_uids(sc)
            want: list[str] | None = [
                overrides.get(int(u)) or (str(pristine[i]) if pristine is not None and pristine[i] else syms[i])
                for i, u in enumerate(uids)
            ]
        else:
            want = [str(x) for x in pristine] if pristine is not None else None
        self._site_label_overlay_active = bool(overrides)
        cur = sc.get("site_labels")
        if want == cur or (want is None and "site_labels" not in sc):
            return False
        new_sc = dict(sc)
        if want is None:
            new_sc.pop("site_labels", None)
        else:
            new_sc["site_labels"] = want
        self._structure_cache = new_sc
        self._written_struct_version = -1
        return True

    def _derived_structure_path(self, kind: str, suffix: str = ".vasp") -> Path:
        """Fresh ``<source stem>_<kind><suffix>`` in ``~/.atmos/derived`` (numbered, never overwritten)."""
        src = str(getattr(self, "_last_loaded_structure_path", "") or "")
        stem = (Path(src).stem if src else "") or "structure"
        out_dir = getattr(self, "_derived_structure_dir", None) or (Path.home() / ".atmos" / "derived")
        out_dir = Path(out_dir).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{stem}_{kind}{suffix}"
        k = 2
        while path.exists():
            path = out_dir / f"{stem}_{kind}_{k}{suffix}"
            k += 1
        return path

    def standardize_in_place(self, to_primitive: bool) -> bool:
        """Apply spglib primitive / conventional standardization in-place via ``EditJournal`` (one Ctrl+Z step)."""
        from atmos_studio.core.edit_journal import fixed_uids

        kind = "primitive" if to_primitive else "conventional"
        unit = self._crystal_unit()
        note = self._symmetry_unavailable_note(unit)
        if note:
            self._flash_status(note, 3200)
            return False
        if hasattr(self, "_edit_block_reason"):
            reason = self._edit_block_reason()
            if reason:
                self._flash_status(reason, 3200)
                return False
        assert unit is not None
        symprec = self._current_symprec()
        try:
            std = standardize_structure(unit, to_primitive=bool(to_primitive), symprec=symprec)
        except ImportError:
            self._flash_status("Standardization needs spglib (pip install spglib)", 4200)
            return False
        except ValueError as exc:
            self._flash_status(f"Could not build the {kind} cell: {exc}", 4600)
            return False

        layer_id = self.active_layer_id() if hasattr(self, "active_layer_id") else self.doc.active_layer
        self.doc.active_layer = layer_id
        old_uids = structure_uids(dict(unit))
        old_syms = [str(s) for s in (unit.get("symbols") or [])]
        new_syms = [str(s) for s in (std.get("symbols") or [])]
        new_pos = [list(map(float, p)) for p in (std.get("positions") or [])]
        new_cell = [list(map(float, row)) for row in (std.get("cell") or [])]
        n_old, n_new = len(old_uids), len(new_syms)
        n_keep = min(n_old, n_new)

        before_len = len(self.doc.edit_journal)
        try:
            self.doc.apply_edit(
                "transform_cell",
                {"mode": "set_cell", "cell": new_cell, "scale_atoms": False},
                layer=layer_id,
            )
            if n_new < n_old:
                self.doc.apply_edit("delete_atoms", {"uids": old_uids[n_new:]}, layer=layer_id)
            kept_uids = old_uids[:n_keep]
            sub_groups: dict[str, list[int]] = {}
            for i in range(n_keep):
                if old_syms[i] != new_syms[i]:
                    sub_groups.setdefault(new_syms[i], []).append(kept_uids[i])
            for target_sym, sub_uids in sub_groups.items():
                self.doc.apply_edit(
                    "substitute_element",
                    {"uids": sub_uids, "element": target_sym},
                    layer=layer_id,
                )
            if kept_uids:
                self.doc.apply_edit(
                    "set_positions",
                    {"uids": kept_uids, "positions": new_pos[:n_keep], "source": f"standardize_{kind}"},
                    layer=layer_id,
                )
                if fixed_uids(unit):
                    self.doc.apply_edit("set_fixed_atoms", {"uids": kept_uids, "mode": "clear"}, layer=layer_id)
            if n_new > n_old:
                self.doc.apply_edit(
                    "add_fragment",
                    {
                        "symbols": new_syms[n_old:],
                        "positions": new_pos[n_old:],
                        "label": f"standardize_{kind}",
                    },
                    layer=layer_id,
                )
        except ValueError as exc:
            while len(self.doc.edit_journal) > before_len:
                if self.doc.undo_edit() is None:
                    break
            self._flash_status(f"Could not standardize in-place: {exc}", 4600)
            return False

        self._pending_edit_selection_uids = None
        if getattr(self, "_site_label_overrides", None):
            self._site_label_overrides = {}
        self._last_edit_summary = f"Standardized ({kind}, {n_new} atoms)"
        self._last_edit_clash = 0
        self._refresh_after_edit()
        self._flash_status(f"Standardized to {kind} cell ({n_new} atoms) · Ctrl+Z undoes", 4200)
        return True

    def standardize_to_new_tab(self, to_primitive: bool) -> bool:
        """Open the spglib primitive / conventional cell as a new document tab (POSCAR in ~/.atmos/derived)."""
        kind = "primitive" if to_primitive else "conventional"
        unit = self._crystal_unit()
        note = self._symmetry_unavailable_note(unit)
        if note:
            self._flash_status(note, 3200)
            return False
        if len(getattr(self, "_doc_sessions", [])) >= MAX_OPEN_DOCS:
            self._flash_status(f"Up to {MAX_OPEN_DOCS} documents can be open; close one to open the {kind} cell", 4200)
            return False
        symprec = self._current_symprec()
        try:
            std = standardize_structure(unit, to_primitive=bool(to_primitive), symprec=symprec)
        except ImportError:
            self._flash_status("Standardization needs spglib (pip install spglib)", 4200)
            return False
        except ValueError as exc:
            self._flash_status(f"Could not build the {kind} cell: {exc}", 4600)
            return False
        from atmos_studio.convert import export_structure_file

        try:
            path = self._derived_structure_path(kind)
            export_structure_file(path, std, scope="unit", fmt="poscar")
        except (OSError, ValueError) as exc:
            self._flash_status(f"Could not write the {kind} cell: {exc}", 4600)
            return False
        if not self.open_in_new_tab(path):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return False
        n = len(std["symbols"])
        self._flash_status(f"Opened the {kind} cell ({n} atoms) in a new tab · {path}", 5200)
        return True

    # -- undo / tabs --

    def _restore_crystallography_state(self, snap: dict[str, Any]) -> None:
        """Restore planes and the Wyckoff label overlay from an undo / tab snapshot (no rebuild)."""
        raw_planes = snap.get("lattice_planes")
        try:
            self._lattice_planes = normalize_lattice_planes(raw_planes) if isinstance(raw_planes, list) else []
        except ValueError:
            self._lattice_planes = []
        raw_ov = snap.get("site_label_overrides")
        overrides: dict[int, str] = {}
        if isinstance(raw_ov, dict):
            for k, v in raw_ov.items():
                try:
                    overrides[int(k)] = str(v)
                except (TypeError, ValueError):
                    continue
        self._site_label_overrides = overrides
        self._sync_lattice_planes_panel()

    # -- camera alignment --

    def _fit_camera_to_axis(self, indices: Sequence[int | float], kind: str = "uvw") -> str:
        """Point the camera along ``[uvw]`` or the ``(hkl)`` normal of the unit cell and fit the view.

        Returns the status text. Records no undo step and starts no preview (callers do), so the
        Studio Agent can fold it into one atomic action batch. Raises ``ValueError`` without a
        scene or periodic cell, or for a zero / malformed axis.
        """
        if self._vp_scene is None:
            raise ValueError("Load a structure to align the camera")
        cell = self._lattice_plane_basis()
        if cell is None:
            raise ValueError(UNAVAILABLE_NOTE)
        k = "hkl" if str(kind).strip().lower() in ("hkl", "plane", "normal") else "uvw"
        try:
            idx: list[int] | list[float] = (
                [int(v) for v in miller_indices(indices, name="hkl")] if k == "hkl" else [float(v) for v in indices]
            )
            quat = camera_quat_for_axis(cell, idx, kind=k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Cannot align: {exc}") from exc
        self._view_file_value = ""
        self._use_interactive_cam = True
        aspect = float(self._res_w) / max(1.0, float(self._res_h))
        self._vp_scene.fit_camera(quat=quat, aspect=aspect, crop_z=self._parse_crop_z_tuple())
        self._sync_dof_state(trigger_blender=False, clear_preview=True, redraw=False)
        self._review_active = False
        self.viewport.clear_blender_preview()
        self._sync_bottom_pills()
        self.viewport.mark_geometry_dirty()
        self.viewport.update()
        if hasattr(self.viewport, "_overlay") and self.viewport._overlay is not None:
            self.viewport._overlay.update()
        if hasattr(self, "_compare_note_left_refit"):
            self._compare_note_left_refit(self._vp_scene)  # Split Compare: refresh left baseline and mirror aligned camera
        if k == "hkl":
            return f"Aligned ⊥{format_miller(idx)} · d = {d_spacing(cell, idx):.2f} Å"
        if all(abs(float(v) - round(float(v))) <= 1e-6 for v in idx):
            label = format_miller([int(round(float(v))) for v in idx], "[]")
        else:
            label = "[" + " ".join(f"{float(v):g}" for v in idx) + "]"
        return f"Aligned along {label}"

    def align_camera_to_axis(self, indices: Sequence[int | float], kind: str = "uvw") -> bool:
        """Point the camera along ``[uvw]`` or the ``(hkl)`` normal of the unit cell, fit, one undo step."""
        try:
            status = self._fit_camera_to_axis(indices, kind)
        except ValueError as exc:
            self._flash_status(str(exc), 3400)
            return False
        self._record_history_snapshot()
        self._request_blender_preview()
        self._flash_status(status, 3000)
        return True

    def _show_align_popover(self, anchor: Any = None) -> AlignAxisPopover | None:
        if self._vp_scene is None or self._lattice_plane_basis() is None:
            self._flash_status(UNAVAILABLE_NOTE if self._vp_scene is not None else "Load a structure to align the camera", 3000)
            return None
        pop = getattr(self, "align_popover", None)
        if pop is None:
            pop = AlignAxisPopover(self)
            pop.align_requested.connect(lambda req: self.align_camera_to_axis(req["indices"], kind=req["kind"]))
            self.align_popover = pop
        if anchor is not None and anchor.isVisible():
            pos = anchor.mapToGlobal(QPoint(0, anchor.height() + 4))
        else:
            vp = self.viewport
            pos = vp.mapToGlobal(QPoint(max(8, vp.width() // 2 - 124), 48))
        pop.popup_at(pos)
        return pop
