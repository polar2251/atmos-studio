"""Main-window glue for the Analyze lens: Polyhedra Distortion Inspector and Volumetric Analysis
(2D slice, planar average / work function, grid arithmetic).

State owned here:

- ``_polyhedra_cache``: ``{"unit", "key", "results", "labels"}``, the ``analyze_polyhedra`` result of
  the current unit structure for the current bond rules and ``style.polyhedra`` centers / ligands /
  cutoff. Computed only while the section is expanded or polyhedra are displayed (badge count).
- ``_volumetric_view_state`` plus ``_volumetric_slice`` / ``_planar_profile`` / ``_work_function``:
  the last computed sub-view of ``_volumetric_grid`` (the grid the Isosurfaces section loaded).
  Computed only while the section is expanded, for the visible sub-view.
- ``_grid_arithmetic_result``: the last combined grid. It is also written to
  ``~/.atmos/derived/<stem>_<operation>.cube`` and loaded as the isosurface grid, so undo, document
  tabs and projects restore it through the regular ``iso_file`` path.

Pure views live in ``volumetric_widgets``; numerics in ``core.crystallography`` and
``core.volumetric_ops`` (NumPy only; SciPy is used lazily by the polyhedron volume when present).
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog

from atmos_studio.convert import structure_uids
from atmos_studio.core.crystallography import analyze_polyhedra, polyhedra_to_csv
from atmos_studio.core.isosurface import is_volumetric_file, load_volumetric_grid
from atmos_studio.core.volumetric_ops import (
    combine_volumetric_grids,
    compute_work_function,
    planar_average,
    planar_average_to_csv,
    render_slice_rgba,
    slice_volumetric_2d,
    write_volumetric_grid,
)

from .volumetric_widgets import (
    GridArithmeticDialog,
    PolyhedraDistortionPanel,
    VolumetricAnalysisPanel,
)
from .widgets import CollapsibleSection

# Above this many unit atoms the polyhedra only analyze once the section is expanded
POLYHEDRA_EAGER_MAX_ATOMS = 2000
# style["polyhedra"] keys that change which polyhedra exist (colors / alpha do not)
_POLYHEDRA_TOPOLOGY_KEYS = ("centers", "ligands", "cutoff", "min_vertices", "max_vertices")
# Samples per side of an (hkl) slice preview (axis slices use the native grid)
HKL_SLICE_SAMPLES = 256
VOLUMETRIC_REFRESH_MS = 60
# Displayed ligand copy must sit within this distance (Å) of center + bond vector
POLYHEDRON_MATCH_TOL = 0.05


def _win_attr(name: str, default: Any) -> Any:
    """Resolve *name* from ``atmos_studio.qt_gui.window`` at call time for mock.patch compatibility."""
    win_mod = sys.modules.get("atmos_studio.qt_gui.window")
    if win_mod is not None and hasattr(win_mod, name):
        return getattr(win_mod, name)
    return default


def polyhedron_center_labels(unit: Mapping[str, Any], results: Sequence[Any]) -> list[str]:
    """``Mn1``, ``Mn2``, ...: element + 1-based index among the unit atoms of that element."""
    counts: Counter[str] = Counter()
    ordinal: dict[int, int] = {}
    for i, sym in enumerate(str(s) for s in (unit.get("symbols") or [])):
        counts[sym] += 1
        ordinal[i] = counts[sym]
    return [f"{r.center_symbol}{ordinal.get(int(r.center_index), int(r.center_index) + 1)}" for r in results]


def polyhedron_display_indices(structure: dict[str, Any], metrics: Any, tol: float = POLYHEDRON_MATCH_TOL) -> list[int]:
    """Displayed atoms of one polyhedron in every periodic copy of its center.

    Each displayed copy of the center uid (supercell images, boundary ghosts) is paired with the
    displayed ligands of the right uid sitting at ``center + bond vector``, so a copy's selection
    is exactly its own polyhedron. Ligands outside the displayed box are skipped.
    """
    uids = structure_uids(structure)
    raw_pos = structure.get("positions")
    pos = np.asarray(raw_pos if raw_pos is not None else np.zeros((0, 3)), dtype=np.float64).reshape(-1, 3)
    n = min(len(uids), len(pos))
    center_uid = int(metrics.center_uid)
    want = {int(u) for u in metrics.ligand_uids}
    centers = [i for i in range(n) if uids[i] == center_uid]
    ligand_rows: dict[int, list[int]] = {}
    for i in range(n):
        if uids[i] in want:
            ligand_rows.setdefault(uids[i], []).append(i)
    picked = list(centers)
    seen = set(centers)
    bonds = [(int(u), np.asarray(v, dtype=np.float64)) for u, v in zip(metrics.ligand_uids, metrics.ligand_vectors)]
    for ci in centers:
        for luid, vec in bonds:
            target = pos[ci] + vec
            for j in ligand_rows.get(luid, ()):
                if j not in seen and float(np.linalg.norm(pos[j] - target)) <= tol:
                    picked.append(j)
                    seen.add(j)
    return picked


def volumetric_grid_summary(grid: Any) -> str:
    """``LOCPOT · 48×48×240`` (plus the channel count for spin-resolved grids)."""
    name = Path(str(grid.source_path)).name if str(getattr(grid, "source_path", "") or "") else str(grid.format).upper()
    shape = np.shape(grid.data_blocks[grid.default_channel])
    text = f"{name} · {'×'.join(str(int(s)) for s in shape)}"
    n_ch = len(grid.channels() or [])
    return text + (f" · {n_ch} channels" if n_ch > 1 else "")


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower() or "combined"


class VolumetricAnalysisControllerMixin:
    """Analyze-lens Polyhedra Distortion and Volumetric Analysis sections."""

    # -- construction --

    def _build_polyhedra_inspector_section(self) -> CollapsibleSection:
        sec = CollapsibleSection("Polyhedra Distortion", expanded=False)
        sec.setToolTip(
            "Coordination polyhedra of the unit cell: mean bond length, distortion index, quadratic elongation, "
            "bond-angle variance, volume and ECoN (uses the Topology Rules)"
        )
        panel = PolyhedraDistortionPanel()
        panel.polyhedron_selected.connect(self.select_polyhedron)
        panel.export_csv_requested.connect(lambda: self.export_polyhedra_csv())
        sec.body_layout.addWidget(panel)
        sec.toggled.connect(lambda expanded: expanded and self._refresh_polyhedra_inspector())
        self.polyhedra_panel = panel
        self.sec_polyhedra_inspector = sec
        return sec

    def _build_volumetric_analysis_section(self) -> CollapsibleSection:
        sec = CollapsibleSection("Volumetric Analysis", expanded=False)
        sec.setToolTip("2D slices, planar / macroscopic averages, work function and grid arithmetic of the loaded grid")
        panel = VolumetricAnalysisPanel()
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(VOLUMETRIC_REFRESH_MS)
        timer.timeout.connect(self._refresh_volumetric_views)
        self._volumetric_refresh_timer = timer
        panel.slice_changed.connect(timer.start)
        panel.planar_changed.connect(timer.start)
        panel.view_changed.connect(lambda _key: self._refresh_volumetric_views())
        panel.save_slice_png_requested.connect(lambda: self.save_volumetric_slice_png())
        panel.save_profile_png_requested.connect(lambda: self.save_planar_profile_png())
        panel.export_profile_csv_requested.connect(lambda: self.export_planar_average_csv())
        panel.arithmetic_requested.connect(self.open_grid_arithmetic_dialog)
        panel.save_arithmetic_requested.connect(lambda: self.save_grid_arithmetic_result())
        sec.body_layout.addWidget(panel)
        sec.toggled.connect(lambda expanded: expanded and self._sync_volumetric_panel())
        self.volumetric_panel = panel
        self.sec_volumetric_analysis = sec
        return sec

    def _reveal_analysis_section(self, which: str, view: str | None = None) -> None:
        """Command palette: open the Analyze lens on Polyhedra Distortion or Volumetric Analysis."""
        sec = getattr(self, "sec_polyhedra_inspector" if which == "polyhedra" else "sec_volumetric_analysis", None)
        scroll = getattr(self, "analyze_scroll", None)
        if sec is None or scroll is None:
            return
        if not bool(getattr(self, "_inspector_open", True)) and hasattr(self, "toggle_inspector"):
            self.toggle_inspector(animate=False)
        self.tabs.setCurrentWidget(scroll)
        if view is not None and which != "polyhedra":
            self.volumetric_panel.set_current_view(view)
        sec.set_expanded(True, animate=False)
        self._sync_analysis_panels()
        scroll.ensureWidgetVisible(sec)

    def _sync_analysis_panels(self) -> None:
        """Refresh both sections (cheap when nothing changed: results are cached per input)."""
        self._refresh_polyhedra_inspector()
        self._sync_volumetric_panel()

    # -- polyhedra --

    def _polyhedra_inputs(self) -> tuple[Any, dict[str, Any], str]:
        rules = self.doc.bond_rules
        style = self._resolve_style_dict()
        raw_cfg = style.get("polyhedra") if isinstance(style.get("polyhedra"), dict) else {}
        cfg = {k: raw_cfg[k] for k in _POLYHEDRA_TOPOLOGY_KEYS if k in raw_cfg}
        key = json.dumps({"rules": rules.to_dict() if rules is not None else None, "cfg": cfg}, sort_keys=True, default=str)
        return rules, cfg, key

    def _polyhedra_unavailable_note(self) -> str:
        n_frames = len(getattr(self, "_trajectory_frames", None) or [])
        if getattr(self, "_structure_cache", None) is not None and n_frames > 1:
            return f"Polyhedra are analyzed on a single frame ({n_frames} frames loaded)."
        return "Load a crystal structure to inspect its coordination polyhedra."

    def _refresh_polyhedra_inspector(self, *, force: bool = False) -> None:
        panel = getattr(self, "polyhedra_panel", None)
        sec = getattr(self, "sec_polyhedra_inspector", None)
        if panel is None or sec is None:
            return
        unit = self._crystal_unit()
        if unit is None:
            self._polyhedra_cache = {}
            panel.set_unavailable(self._polyhedra_unavailable_note())
            sec.set_active_badge(None)
            return
        cache = self._polyhedra_cache
        displayed = bool(hasattr(self, "chk_polyhedra") and self.chk_polyhedra.isChecked())
        rules, cfg, key = self._polyhedra_inputs()
        if not (force or sec.is_expanded() or displayed):
            if cache.get("unit") is not unit or cache.get("key") != key:
                sec.set_active_badge(None)
            return
        n_atoms = len(unit.get("symbols") or [])
        if n_atoms > POLYHEDRA_EAGER_MAX_ATOMS and not (force or sec.is_expanded()):
            if cache.get("unit") is not unit or cache.get("key") != key:
                panel.set_unavailable(f"{n_atoms} atoms: expand this section to analyze the polyhedra.")
                sec.set_active_badge(None)
            return
        if not force and cache.get("unit") is unit and cache.get("key") == key:
            return
        try:
            results = analyze_polyhedra(unit, bond_rules=rules, polyhedra_cfg=cfg)
        except ValueError as exc:
            self._polyhedra_cache = {"unit": unit, "key": key, "results": [], "labels": []}
            panel.set_unavailable(f"Polyhedra analysis failed: {exc}")
            sec.set_active_badge(None)
            return
        labels = polyhedron_center_labels(unit, results)
        self._polyhedra_cache = {"unit": unit, "key": key, "results": results, "labels": labels}
        panel.set_results(labels, results)
        sec.set_active_badge(str(len(results)) if results else None)

    def polyhedra_results(self) -> list[Any]:
        """Current ``PolyhedronMetrics`` list (analyzes now if the cache is stale)."""
        unit = self._crystal_unit()
        if unit is None:
            self._refresh_polyhedra_inspector(force=True)
            return []
        _rules, _cfg, key = self._polyhedra_inputs()
        if (
            self._polyhedra_cache.get("unit") is not unit
            or self._polyhedra_cache.get("key") != key
            or "results" not in self._polyhedra_cache
        ):
            self._refresh_polyhedra_inspector(force=True)
        return list(self._polyhedra_cache.get("results") or [])

    def select_polyhedron(self, row: int) -> int:
        """Select polyhedron ``row`` (center + ligands, every periodic copy); returns the atom count."""
        results = self.polyhedra_results()
        if self._structure_cache is None or not 0 <= int(row) < len(results):
            return 0
        m = results[int(row)]
        label = self._polyhedra_cache["labels"][int(row)]
        indices = polyhedron_display_indices(self._structure_cache, m)
        if not indices:
            self._flash_status(f"{label} is not displayed", 2600)
            return 0
        self._apply_drawer_selection(indices)
        lam = f" · ⟨λ⟩ {m.quadratic_elongation:.3f}" if m.quadratic_elongation is not None else ""
        self._flash_status(
            f"{label} {m.shape_label} · CN {int(m.cn)} · ⟨l⟩ {m.mean_bond_length:.3f} Å · D {m.distortion_index:.4f}"
            f"{lam} · V {m.volume:.2f} Å³ · {len(indices)} atoms selected",
            4200,
        )
        return len(indices)

    def _ask_save_path(self, title: str, default_name: str, file_filter: str) -> tuple[str, str]:
        start = str(Path(str(getattr(self, "_last_loaded_structure_path", "") or "")).parent / default_name)
        path, chosen = _win_attr("QFileDialog", QFileDialog).getSaveFileName(self, title, start, file_filter)
        return str(path or ""), str(chosen or "")

    def _source_stem(self) -> str:
        src = str(getattr(self, "_last_loaded_structure_path", "") or "")
        return (Path(src).stem if src else "") or "structure"

    def export_polyhedra_csv(self, path: str | Path | None = None) -> Path | None:
        results = self.polyhedra_results()
        if not results:
            self._flash_status("No coordination polyhedra to export", 2600)
            return None
        if path is None:
            path, _ = self._ask_save_path("Export Polyhedra Metrics", f"{self._source_stem()}_polyhedra.csv", "CSV (*.csv)")
            if not path:
                return None
        out = Path(path).expanduser()
        try:
            out.write_text(polyhedra_to_csv(results), encoding="utf-8")
        except OSError as exc:
            self._flash_status(f"Could not write {out.name}: {exc}", 4200)
            return None
        self._flash_status(f"Exported {len(results)} polyhedra · {out}", 3600)
        return out

    # -- volumetric: panel & views --

    def _volumetric_channel(self) -> str | None:
        grid = getattr(self, "_volumetric_grid", None)
        src = self.combo_iso_source.currentText().strip() if hasattr(self, "combo_iso_source") else ""
        return src if grid is not None and src in (grid.channels() or []) else None

    def _sync_volumetric_panel(self) -> None:
        panel = getattr(self, "volumetric_panel", None)
        sec = getattr(self, "sec_volumetric_analysis", None)
        if panel is None or sec is None:
            return
        grid = getattr(self, "_volumetric_grid", None)
        if grid is None:
            if panel.has_grid():
                panel.set_grid(None)
            self._volumetric_view_state = None
            self._volumetric_slice = None
            self._planar_profile = None
            self._work_function = None
            sec.set_active_badge(None)
            return
        panel.set_grid(volumetric_grid_summary(grid), tooltip=str(grid.source_path or ""))
        sec.set_active_badge(str(grid.format).upper())
        if sec.is_expanded():
            self._refresh_volumetric_views()

    def _refresh_volumetric_views(self, *, force: bool = False) -> None:
        """Compute the visible sub-view of the current grid (skipped when its inputs did not change)."""
        panel = getattr(self, "volumetric_panel", None)
        grid = getattr(self, "_volumetric_grid", None)
        if panel is None or grid is None:
            return
        view = panel.current_view()
        channel = self._volumetric_channel()
        if view == "slice":
            params = panel.slice_params()
        elif view == "planar":
            params = panel.planar_params()
        else:
            params = {}
        state = (grid, view, json.dumps(params, sort_keys=True), channel)
        prev = self._volumetric_view_state
        if not force and prev is not None and prev[0] is grid and prev[1:] == state[1:]:
            return
        self._volumetric_view_state = state
        if view == "slice":
            self._compute_volumetric_slice(grid, params, channel)
        elif view == "planar":
            self._compute_planar_average(grid, params, channel)

    def _compute_volumetric_slice(self, grid: Any, params: dict[str, Any], channel: str | None) -> None:
        panel = self.volumetric_panel
        try:
            sl = slice_volumetric_2d(
                grid,
                axis=params["axis"],
                hkl=params["hkl"],
                offset=params["offset"],
                channel=channel,
                resolution=HKL_SLICE_SAMPLES if params["hkl"] is not None else None,
            )
            rgba = render_slice_rgba(sl, colormap=params["colormap"], symmetric=params["symmetric"])
        except ValueError as exc:
            self._volumetric_slice = None
            panel.slice_view.clear(f"Cannot slice: {exc}")
            panel.set_slice_info("")
            return
        lo, hi = float(sl.vmin), float(sl.vmax)
        if params["symmetric"]:
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m
        panel.slice_view.set_slice(sl, rgba, vmin=lo, vmax=hi, colormap=params["colormap"])
        self._volumetric_slice = sl
        h, w = sl.shape
        panel.set_slice_info(f"{sl.plane_label} · min {sl.vmin:.4g} · max {sl.vmax:.4g} {sl.unit} · {w}×{h} samples")

    @staticmethod
    def _grid_atoms(grid: Any) -> dict[str, Any] | None:
        """The grid's own atoms (same cell), which locate the vacuum gap of a slab."""
        if not list(grid.symbols or []):
            return None
        return {"symbols": list(grid.symbols), "positions": grid.positions, "cell": grid.cell, "has_cell": True}

    def _compute_planar_average(self, grid: Any, params: dict[str, Any], channel: str | None) -> None:
        panel = self.volumetric_panel
        try:
            prof = planar_average(grid, axis=params["axis"], macro_window_a=params["macro_window_a"], channel=channel)
            work = compute_work_function(prof, fermi_ev=params["fermi_ev"], structure=self._grid_atoms(grid))
        except ValueError as exc:
            self._planar_profile = None
            self._work_function = None
            panel.profile_view.clear(f"Cannot average: {exc}")
            panel.set_planar_readout("", [])
            return
        self._planar_profile = prof
        self._work_function = work
        panel.profile_view.set_profile(prof, work, params["axis"])
        lo, hi = work.vacuum_region_a
        parts = [f"V_vac = {work.vacuum_level_ev:.3f} {prof.unit}"]
        if work.work_function_ev is not None:
            parts += [f"E_F = {work.fermi_ev:.3f} eV", f"Φ = {work.work_function_ev:.3f} eV"]
        else:
            parts.append("set E_F for Φ")
        window = f"vacuum window {lo:.1f}–{hi:.1f} Å of a {work.vacuum_gap_a:.1f} Å gap ({work.method.replace('_', ' ')})"
        panel.set_planar_readout(" · ".join(parts) + "\n" + window, work.warnings)

    # -- volumetric: exports --

    def save_volumetric_slice_png(self, path: str | Path | None = None) -> Path | None:
        view = self.volumetric_panel.slice_view
        if not view.has_data():
            self._flash_status("Compute a slice first", 2400)
            return None
        if path is None:
            path, _ = self._ask_save_path("Save Slice PNG", f"{self._source_stem()}_slice.png", "PNG image (*.png)")
            if not path:
                return None
        try:
            out = view.save_png(path)
        except (OSError, ValueError) as exc:
            self._flash_status(f"Could not save the slice: {exc}", 4200)
            return None
        self._flash_status(f"Saved slice · {out}", 3000)
        return out

    def save_planar_profile_png(self, path: str | Path | None = None) -> Path | None:
        view = self.volumetric_panel.profile_view
        if not view.has_data():
            self._flash_status("Compute a planar average first", 2400)
            return None
        if path is None:
            path, _ = self._ask_save_path("Save Planar Average PNG", f"{self._source_stem()}_planar.png", "PNG image (*.png)")
            if not path:
                return None
        try:
            out = view.save_png(path)
        except (OSError, ValueError) as exc:
            self._flash_status(f"Could not save the plot: {exc}", 4200)
            return None
        self._flash_status(f"Saved planar average plot · {out}", 3000)
        return out

    def export_planar_average_csv(self, path: str | Path | None = None) -> Path | None:
        prof = self._planar_profile
        if prof is None:
            self._flash_status("Compute a planar average first", 2400)
            return None
        if path is None:
            path, _ = self._ask_save_path("Export Planar Average", f"{self._source_stem()}_planar.csv", "CSV (*.csv)")
            if not path:
                return None
        out = Path(path).expanduser()
        try:
            out.write_text(planar_average_to_csv(prof), encoding="utf-8")
        except OSError as exc:
            self._flash_status(f"Could not write {out.name}: {exc}", 4200)
            return None
        self._flash_status(f"Exported planar average ({len(prof.values)} points) · {out}", 3000)
        return out

    # -- grid arithmetic --

    def _volumetric_grid_for_path(self, path: str | Path) -> Any:
        p = Path(path).expanduser()
        if not p.is_file():
            raise ValueError(f"Volumetric grid not found: {p}")
        ck = (str(p.resolve()), str(p.stat().st_mtime_ns))
        grid = self._volumetric_grid_cache.get(ck)
        if grid is None:
            grid = load_volumetric_grid(p)
            self._volumetric_grid_cache[ck] = grid
            while len(self._volumetric_grid_cache) > 6:
                self._volumetric_grid_cache.pop(next(iter(self._volumetric_grid_cache)))
        else:
            self._volumetric_grid_cache.pop(ck, None)
            self._volumetric_grid_cache[ck] = grid
        return grid

    def open_grid_arithmetic_dialog(self) -> GridArithmeticDialog:
        """Open the (window-modal) Grid Arithmetic dialog with grid A set to the current grid."""
        old = getattr(self, "grid_arithmetic_dialog", None)
        if old is not None:
            old.close()
            old.deleteLater()
        dlg = GridArithmeticDialog(str(getattr(self, "_iso_file_path", "") or ""), self)
        dlg.compute_requested.connect(self._on_grid_arithmetic_requested)
        self.grid_arithmetic_dialog = dlg
        dlg.open()
        return dlg

    def _on_grid_arithmetic_requested(self, req: dict[str, Any]) -> None:
        dlg = self.grid_arithmetic_dialog
        try:
            self.compute_grid_arithmetic(req["paths"], req["weights"], label=str(req.get("label") or "combined"))
        except (ValueError, OSError) as exc:
            dlg.show_error(str(exc))
            return
        dlg.accept()

    def compute_grid_arithmetic(self, paths: Sequence[str | Path], weights: Sequence[float], *, label: str = "delta_rho") -> Path:
        """``Σ wᵢ·gridᵢ`` written to ``~/.atmos/derived/<stem>_<label>.cube`` and shown as isosurfaces.

        One undo step. Raises ``ValueError`` (missing file, mismatched cell / mesh) or ``OSError``.
        """
        if self._structure_cache is None:
            raise ValueError("Load a structure before combining grids")
        if len(paths) < 2:
            raise ValueError("Pick at least two grids")
        grids = [self._volumetric_grid_for_path(p) for p in paths]
        combined = combine_volumetric_grids(grids, [float(w) for w in weights])
        out = self._derived_structure_path(_slug(label), suffix=".cube")
        try:
            write_volumetric_grid(out, combined)
            loaded = self._load_volumetric_grid_into_state(str(out), enable_by_default=True)
        except Exception:
            try:
                out.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        if not loaded:
            try:
                out.unlink(missing_ok=True)
            except OSError:
                pass
            raise OSError(f"Could not reload {out}")
        self._extract_isosurfaces_into_cache(refresh_vp=True)
        self._record_history_snapshot()
        self._request_blender_preview()
        self._grid_arithmetic_result = combined
        terms = " ".join(
            f"{'+' if w >= 0 and k else ('−' if w < 0 else '')}{abs(w):g}·{Path(str(p)).name}"
            for k, (w, p) in enumerate(zip(weights, paths))
        )
        data = combined.data_blocks[combined.default_channel]
        summary = f"{terms} → {out.name} · min {float(np.min(data)):.4g} · max {float(np.max(data)):.4g}"
        self.volumetric_panel.set_arithmetic_result(summary)
        if hasattr(self, "_sync_collapsible_badges"):
            self._sync_collapsible_badges()
        else:
            self._sync_volumetric_panel()
        self._flash_status(f"Grid arithmetic → {out.name} (± isosurfaces; Ctrl+Z undoes)", 4200)
        return out

    def save_grid_arithmetic_result(self, path: str | Path | None = None) -> Path | None:
        """Write the last combined grid as ``.cube`` or VASP ``CHGCAR`` (format from the name / filter)."""
        grid = self._grid_arithmetic_result
        if grid is None:
            self._flash_status("Run Grid Arithmetic first", 2400)
            return None
        fmt: str | None = None
        if path is None:
            path, chosen = self._ask_save_path(
                "Save Combined Grid",
                f"{self._source_stem()}_delta_rho.cube",
                "Gaussian cube (*.cube);;VASP CHGCAR (CHGCAR*)",
            )
            if not path:
                return None
            if chosen.startswith("VASP"):
                fmt = "chgcar"
                if Path(path).suffix.lower() in (".cube", ".cub"):
                    path = str(Path(path).with_suffix(""))
            elif chosen.startswith("Gaussian") and Path(path).suffix.lower() not in (".cube", ".cub"):
                path = f"{path}.cube"
        try:
            out = write_volumetric_grid(path, grid, fmt=fmt)
        except (OSError, ValueError) as exc:
            self._flash_status(f"Could not write the combined grid: {exc}", 4600)
            return None
        self._flash_status(f"Saved combined grid · {out}", 3200)
        return out
