"""Lightweight, zero-overlay GUI <-> external/embedded Agent bridge for ATMOS Studio.

Provides:
1. Live Watch Sync   - Background ``atmos watch`` / MCP ``live_sync.json`` auto-reload toggle
2. Spatial Selection - Atomic ``~/.atmos/spatial_selection.json`` persistence + concise ``Copy @sel``
3. Agent Tab Focus   - One-click focus to the right-side ``Agent`` tab with ``@sel`` chip attached
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication

from atmos_studio.core import (
    build_selection_anchor,
    build_spatial_feedback,
    extract_input_path,
    write_spatial_selection,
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
        self._ai_req_state_rev: int = 0
        self._ai_req_selected_atoms: set[int] = set()
        self._ai_active_selected_atoms: set[int] | None = None
        self._agent_sel_detached: bool = False
        self._agent_sel_detached_sig: tuple[int, ...] | None = None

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

    # ---- Selection Anchor & Agent Tab Focus ----

    def _refresh_inline_sel_anchor(self, *, reset_detach: bool = False) -> dict[str, Any]:
        raw_in = extract_input_path(self.entry_input.text()).strip() if hasattr(self, "entry_input") else ""
        ordered = [i for i in self._selection_order if i in self._selected_atoms]
        for i in sorted(self._selected_atoms):
            if i not in ordered:
                ordered.append(i)
        anchor = build_selection_anchor(self._structure_cache, ordered, source_path=raw_in or None)
        if hasattr(self, "_sync_agent_sel_chip"):
            self._sync_agent_sel_chip(anchor, reset_detach=reset_detach)
        return anchor

    def _focus_agent_tab_with_selection(self) -> None:
        """Switch to the right-side Agent tab with current @sel chip attached and focus the prompt."""
        if not getattr(self, "_inspector_open", True) and hasattr(self, "toggle_inspector"):
            self.toggle_inspector(animate=False)
        if hasattr(self, "tabs") and hasattr(self, "tab_index"):
            self.tabs.setCurrentIndex(self.tab_index("agent"))
        self._refresh_inline_sel_anchor(reset_detach=True)
        if hasattr(self, "entry_ai_prompt"):
            self.entry_ai_prompt.setFocus()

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
        if (self._emit_spatial_feedback_to_disk and sig != prev_sig) or target_path is not None:
            try:
                write_spatial_selection(payload, target_path=target_path)
            except Exception:
                pass
        if copy_to_clipboard and payload.get("directive"):
            cb = QApplication.clipboard()
            if cb is not None:
                cb.setText(str(payload["directive"]))
            self._flash_status(f"Copied {payload['directive'][:56]}")
        return payload
