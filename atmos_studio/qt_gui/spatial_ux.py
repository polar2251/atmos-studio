"""Lightweight, zero-overlay GUI <-> external MCP Agent bridge for ATMOS Studio.

Provides:
1. Live Watch Sync   - Background ``atmos watch`` / MCP ``live_sync.json`` auto-reload toggle
2. Spatial Selection - Per-document ``~/.atmos/bridge/<doc_id>.json`` publishing + concise ``Copy @sel``
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication

from atmos_studio.core import (
    atomic_write_json,
    build_selection_anchor,
    build_spatial_feedback,
    extract_input_path,
)


class SpatialUxMixin:
    """Zero-overlay controller mixin bridging the 3D viewport with embedded and external MCP agents."""

    def _init_spatial_ux_state(self) -> None:
        self._live_sync_enabled: bool = True
        self._last_spatial_feedback: dict[str, Any] | None = None
        self._emit_spatial_feedback_to_disk: bool = True
        self._inline_atom_alphas: dict[int, float] = {}
        self._inline_hidden_atoms: set[int] = set()
        self._scene_state_rev: int = 0

    def _bump_scene_state_rev(self) -> None:
        self._scene_state_rev = int(getattr(self, "_scene_state_rev", 0)) + 1

    # ---- Live Watch Sync (atmos watch / MCP) ----

    def toggle_live_sync_watch(self, enabled: bool | None = None) -> bool:
        self._live_sync_enabled = (not self._live_sync_enabled) if enabled is None else bool(enabled)
        if hasattr(self, "_act_toggle_live_sync"):
            self._act_toggle_live_sync.blockSignals(True)
            self._act_toggle_live_sync.setChecked(self._live_sync_enabled)
            self._act_toggle_live_sync.blockSignals(False)
        self._flash_status("Live Sync active" if self._live_sync_enabled else "Live Sync paused")
        return self._live_sync_enabled

    def _on_live_sync_external_applied(self, filename: str) -> None:
        self._flash_status(f"Live-synced: {filename}")

    # ---- Selection Anchor ----

    def _refresh_inline_sel_anchor(self, *, reset_detach: bool = False) -> dict[str, Any]:
        _ = reset_detach
        raw_in = extract_input_path(self.entry_input.text()).strip() if hasattr(self, "entry_input") else ""
        ordered = [i for i in self._selection_order if i in self._selected_atoms]
        for i in sorted(self._selected_atoms):
            if i not in ordered:
                ordered.append(i)
        return build_selection_anchor(self._structure_cache, ordered, source_path=raw_in or None)

    # ---- Reverse Spatial Feedback (GUI -> External MCP Agent) ----

    def emit_reverse_spatial_feedback(
        self,
        *,
        copy_to_clipboard: bool = False,
        note: str = "",
        target_path: Path | None = None,
    ) -> dict[str, Any]:
        """Persist structured selection feedback for external agents and optionally copy concise @sel tag."""
        raw_in = extract_input_path(self.entry_input.text()).strip() if hasattr(self, "entry_input") else ""
        ordered = [i for i in self._selection_order if i in self._selected_atoms]
        for i in sorted(self._selected_atoms):
            if i not in ordered:
                ordered.append(i)
        payload = build_spatial_feedback(self._structure_cache, ordered, source_path=raw_in or None, note=note)
        prev = self._last_spatial_feedback
        sig = (
            payload.get("file"),
            tuple(payload.get("indices") or ()),
            tuple(payload.get("centroid") or ()),
            payload.get("measurement"),
            payload.get("directive"),
        )
        prev_sig = (
            (
                prev.get("file"),
                tuple(prev.get("indices") or ()),
                tuple(prev.get("centroid") or ()),
                prev.get("measurement"),
                prev.get("directive"),
            )
            if isinstance(prev, dict)
            else None
        )
        self._last_spatial_feedback = payload
        if target_path is not None:
            try:
                atomic_write_json(target_path, payload)
            except OSError:
                pass
        elif self._emit_spatial_feedback_to_disk and sig != prev_sig and hasattr(self, "_schedule_bridge_publish"):
            self._schedule_bridge_publish()
        if copy_to_clipboard and payload.get("directive"):
            cb = QApplication.clipboard()
            if cb is not None:
                cb.setText(str(payload["directive"]))
            self._flash_status(f"Copied {payload['directive'][:56]}")
        return payload
