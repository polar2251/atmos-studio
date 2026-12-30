"""Studio Agent 2.0 x Split Compare (S3): vision gating, token badge and non-blocking proposal staging.

Vision / tokens
    ``combo_ai_vision_mode`` (Auto / Always / Off, paired with ``chk_ai_attach_view``) decides per turn
    whether a viewport snapshot is attached (:func:`needs_visual_snapshot`). Snapshots are downscaled to
    a 512 px long edge before they are saved. ``lbl_ai_token_budget`` shows the estimated prompt size.

Split staging
    A turn is staged in the right-hand Split Compare pane instead of being applied to the live scene
    when ``chk_ai_split_compare`` is on, or when the user orbits / clicks the left viewport while the
    Agent is still thinking. The proposed scene is computed by :meth:`_build_proposed_compare_scene`:

    * structure edits are evaluated with :func:`propose_edits` on the document's unit structure (the
      document is never touched) and re-expanded with the current boundary / wrap / pipeline;
    * studio actions run through the regular :meth:`apply_ai_actions` inside :meth:`_agent_sandbox`,
      against a deep copy of the scene and a copy of the structure cache, with every main-viewport
      mutator, history push, Blender preview and status toast muted. The window state is restored from
      a full undo snapshot before the sandbox returns, all within one synchronous call, so the left
      pane, its camera, the undo stack and ``doc`` are unchanged. Running the real action code keeps the
      preview identical to what ``Apply`` produces.

    ``Apply`` replays the staged actions (and structure edits) on the live document as one undo step;
    ``Open Tab`` opens the edited structure as a new document; ``×`` / ``Esc`` / ``Stop`` discard.
"""

from __future__ import annotations

import contextlib
import copy
from pathlib import Path
import time
from typing import Any, Iterator

import numpy as np
from PySide6.QtWidgets import QWidget

from atmos_studio.core.agent_context import VISION_MODES, summarize_action_diff

VISION_MODE_ITEMS: tuple[tuple[str, str], ...] = (("Auto", "auto"), ("Always", "always"), ("Off", "off"))
VISION_SNAPSHOT_MAX_EDGE = 512
STAGED_NOTE = "[Staged in Split Compare — click Apply or Discard]"
_QS_VISION_MODE = "ai_vision_mode"
_QS_SPLIT_COMPARE = "ai_split_compare"

# Actions that load files, render, walk history or re-inspect asynchronously cannot be previewed on a copy
UNSTAGEABLE_ACTION_KINDS = frozenset(
    {
        "open_path",
        "load_sample",
        "undo",
        "redo",
        "render_high_res",
        "render_top_side",
        "copy_image",
        "compose_panels",
        "step_trajectory",
        "cli",
        "run_cli_raw",
        "update_profile",
        "set_isosurface",
    }
)
_UNSTAGEABLE_CAMERA_KEYS = ("boundary", "replicate", "wrap", "unwrap", "save_bookmark", "view_file")
_CAMERA_ORIENTING_KEYS = (
    "preset",
    "fit",
    "crop_z",
    "orbit_deg",
    "pan",
    "zoom",
    "center_selected",
    "center_elements",
    "recall_bookmark",
)
_CAMERA_FIELDS = (
    "quat",
    "target",
    "ortho_scale",
    "camera_type",
    "camera_location",
    "camera_lens",
    "camera_sensor_fit",
    "camera_sensor_width",
    "camera_sensor_height",
    "camera_clip_start",
)
# Main-viewport methods muted inside the sandbox: the live viewport never sees the trial scene
_VIEWPORT_MUTATORS = (
    "set_scene",
    "clear_blender_preview",
    "set_blender_preview",
    "set_backdrop_mode",
    "set_custom_bg_image",
    "mark_dirty",
    "mark_geometry_dirty",
    "mark_atoms_dirty",
    "update",
    "set_measurement_hud_text",
    "set_active_tool",
    "set_show_render_frame",
    "set_ghost_preview",
    "clear_ghost_preview",
    "set_edit_layer",
    "set_edit_gizmo",
    "clear_edit_gizmo",
)
# Window side effects muted inside the sandbox
_WINDOW_SIDE_EFFECTS = (
    "_request_blender_preview",
    "_record_history_snapshot",
    "_flash_status",
    "_schedule_inspect",
    "save_camera_bookmark",
    "_report_agent_edit_request",
    "_bump_scene_state_rev",
    "_sync_document",
    "emit_reverse_spatial_feedback",
    "_schedule_bridge_publish",
    "_refresh_inline_sel_anchor",
    "_sync_editing_state",
    "_unpin_all_probes",
    "_sync_compare_backdrop",
)
# Plain window attributes that the action code touches but the undo snapshot does not carry
_SANDBOX_ATTRS = (
    "_vp_base_radii",
    "_vp_radius_scales",
    "_struct_edit_seq",
    "_written_struct_version",
    "_view_preset_value",
    "_view_file_value",
    "_use_interactive_cam",
    "_crop_z_mode",
    "_crop_z_custom",
    "_camera_bookmarks",
    "_scene_state_rev",
    "_preview_seq",
    "_raw_preview_pil",
    "_review_active",
    "_last_highres_render",
    "_user_backdrop_choice",
    "_cached_research_profile",
    "_traj_last_rebond_ms",
    "_traj_rebond_pending",
    "_traj_bonds_stale",
    "_pending_post_ai_compose",
    # Re-fit actions (align / preset) re-baseline Split Compare through _compare_note_left_refit
    "_compare_left_base_target",
    "_compare_right_base_target",
)
_MISSING = object()


def _action_kind(act: Any) -> str:
    if not isinstance(act, dict):
        return ""
    return str(act.get("action") or act.get("type") or act.get("op") or "").strip().lower()


def _expand_actions_for_staging(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand ``{"action": "cli", ...}`` entries so staging gates inspect the real translated actions."""
    expanded: list[dict[str, Any]] = []
    translate_cli = None
    for act in actions:
        if not isinstance(act, dict):
            continue
        if _action_kind(act) == "cli":
            if translate_cli is None:
                from atmos_studio.core.agent_client import translate_cli_to_actions

                translate_cli = translate_cli_to_actions
            sub = translate_cli(act.get("cmd") or act.get("args") or "")
            if sub:
                expanded.extend(item for item in sub if isinstance(item, dict))
            else:
                expanded.append(act)
        else:
            expanded.append(act)
    return expanded


def unstageable_action_kind(actions: list[dict[str, Any]]) -> str:
    """Name of the first action that cannot be previewed in Split Compare ('' when all can)."""
    for act in _expand_actions_for_staging(actions):
        kind = _action_kind(act)
        if kind in UNSTAGEABLE_ACTION_KINDS:
            return kind
        if kind == "set_camera" and any(k in act for k in _UNSTAGEABLE_CAMERA_KEYS):
            return "set_camera (boundary / wrap / bookmark)"
    return ""


def actions_reorient_camera(actions: list[dict[str, Any]]) -> bool:
    """True when the actions move the camera (preset, align, orbit, zoom, view JSON...)."""
    for act in _expand_actions_for_staging(actions):
        kind = _action_kind(act)
        if kind in ("align_view", "apply_view_json"):
            return True
        if kind == "set_camera" and any(k in act for k in _CAMERA_ORIENTING_KEYS):
            return True
    return False


def downscale_long_edge(img: Any, max_edge: int = VISION_SNAPSHOT_MAX_EDGE) -> Any:
    """Return ``img`` shrunk (LANCZOS, aspect kept) so ``max(w, h) <= max_edge``; smaller images pass through."""
    from PIL import Image

    w, h = img.size
    long_edge = max(int(w), int(h))
    if long_edge <= max_edge:
        return img
    scale = float(max_edge) / float(long_edge)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    if max(new_size) > max_edge:  # rounding guard
        new_size = (min(new_size[0], max_edge), min(new_size[1], max_edge))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def image_long_edge(path: str | None) -> int:
    """Long edge in pixels of an image file (0 when unreadable)."""
    if not path:
        return 0
    from PIL import Image

    try:
        with Image.open(path) as im:
            return int(max(im.size))
    except (OSError, ValueError):
        return 0


def clone_viewport_scene(scene: Any) -> Any:
    """Deep copy of a ``ViewportScene`` without its software-render sprite caches (rebuilt on demand)."""
    memo: dict[int, Any] = {}
    for name in ("_base_sprites", "_resized_sprites"):
        cache = getattr(scene, name, None)
        if cache is not None:
            memo[id(cache)] = {}
    return copy.deepcopy(scene, memo)


def format_token_badge(tokens: int, *, vision: bool) -> str:
    return f"~{int(tokens):,} tok · {'vision' if vision else 'text'}"


class AgentSplitControllerMixin:
    """Studio Agent 2.0 vision / token UI plus Split Compare staging of Agent proposals."""

    _ai_user_explored_while_busy: bool = False
    _staged_agent_compare: dict[str, Any] | None = None
    _agent_compare_struct_ver: int = -1
    _agent_sandbox_active: bool = False
    _agent_split_applying: bool = False
    _agent_frame_sig_connected: bool = False
    _ai_last_est_tokens: int = 0

    # -- settings / widgets --

    def ai_vision_mode(self) -> str:
        combo = getattr(self, "combo_ai_vision_mode", None)
        mode = str(combo.currentData() or "auto") if combo is not None else "auto"
        return mode if mode in VISION_MODES else "auto"

    def set_ai_vision_mode(self, mode: str, *, persist: bool = True) -> None:
        norm = str(mode or "").strip().lower()
        if norm not in VISION_MODES:
            norm = "auto"
        combo = getattr(self, "combo_ai_vision_mode", None)
        if combo is not None:
            idx = combo.findData(norm)
            if idx >= 0 and combo.currentIndex() != idx:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)
        chk = getattr(self, "chk_ai_attach_view", None)
        if chk is not None and chk.isChecked() != (norm != "off"):
            chk.blockSignals(True)
            chk.setChecked(norm != "off")
            chk.blockSignals(False)
        if persist:
            self._persist_agent_split_setting(_QS_VISION_MODE, norm)

    def _on_ai_vision_mode_changed(self, _idx: int = 0) -> None:
        self.set_ai_vision_mode(self.ai_vision_mode())

    def _on_ai_attach_view_toggled(self, checked: bool) -> None:
        if not checked:
            self.set_ai_vision_mode("off")
        elif self.ai_vision_mode() == "off":
            self.set_ai_vision_mode("auto")

    def _on_ai_split_compare_toggled(self, checked: bool) -> None:
        self._persist_agent_split_setting(_QS_SPLIT_COMPARE, bool(checked))

    @staticmethod
    def _persist_agent_split_setting(key: str, value: Any) -> None:
        from .state_history import _studio_qsettings

        qs = _studio_qsettings()
        qs.setValue(key, value)
        qs.sync()

    def _restore_agent_split_settings(self, qs: Any) -> None:
        """Called from ``_load_qsettings``: vision mode and the Split toggle (default Auto / off)."""
        if qs.contains(_QS_VISION_MODE):
            self.set_ai_vision_mode(str(qs.value(_QS_VISION_MODE) or "auto"), persist=False)
        chk = getattr(self, "chk_ai_split_compare", None)
        if chk is not None and qs.contains(_QS_SPLIT_COMPARE):
            chk.blockSignals(True)
            chk.setChecked(self._parse_qsettings_bool(qs.value(_QS_SPLIT_COMPARE), False))
            chk.blockSignals(False)

    def _save_agent_split_settings(self, qs: Any) -> None:
        qs.setValue(_QS_VISION_MODE, self.ai_vision_mode())
        chk = getattr(self, "chk_ai_split_compare", None)
        if chk is not None:
            qs.setValue(_QS_SPLIT_COMPARE, bool(chk.isChecked()))

    def _connect_agent_split_signals(self) -> None:
        """User exploration of the left viewport while the Agent runs opens the protective split."""
        vp = self.viewport
        vp.interaction_started.connect(self._on_agent_user_explored)
        vp.atom_clicked.connect(lambda *_a: self._on_agent_user_explored())
        vp.box_selected.connect(lambda *_a: self._on_agent_user_explored())
        vp.empty_clicked.connect(lambda *_a: self._on_agent_user_explored())
        self._ensure_agent_frame_signal()

    def _ensure_agent_frame_signal(self) -> None:
        """Connect ``slider_frame.valueChanged`` lazily (the slider is built after the viewport)."""
        if self._agent_frame_sig_connected:
            return
        slider = getattr(self, "slider_frame", None)
        if slider is not None:
            slider.valueChanged.connect(lambda _v: self._revalidate_staged_agent_compare())
            self._agent_frame_sig_connected = True

    # -- vision snapshot + token badge --

    def _save_agent_view_snapshot(self, out_path: Path) -> Path | None:
        snap_pil = self.viewport.render_snapshot_pil()
        if snap_pil is None:
            return None
        downscale_long_edge(snap_pil).save(out_path)
        return out_path

    def _update_ai_token_badge(self, tokens: int, *, vision: bool, image_desc: str = "") -> None:
        self._ai_last_est_tokens = int(tokens)
        lbl = getattr(self, "lbl_ai_token_budget", None)
        if lbl is None:
            return
        lbl.setText(format_token_badge(tokens, vision=vision))
        if vision:
            desc = image_desc or "text + 512 px viewport image"
            lbl.setToolTip(f"Estimated prompt size of the last Agent request ({desc})")
        else:
            lbl.setToolTip("Estimated prompt size of the last Agent request (text only; no image attached)")
        lbl.show()

    # -- split staging: entry points --

    def _agent_split_toggle_on(self) -> bool:
        chk = getattr(self, "chk_ai_split_compare", None)
        return bool(chk is not None and chk.isChecked())

    def _agent_split_staging_wanted(self) -> bool:
        return self._structure_cache is not None and (
            self._agent_split_toggle_on() or bool(self._ai_user_explored_while_busy)
        )

    def _open_agent_thinking_compare(self, *, replace_other: bool) -> bool:
        """Right pane = frozen copy of the current scene with the Thinking pill."""
        if self._vp_scene is None or self._structure_cache is None:
            return False
        if self.is_compare_active():
            if self.compare_mode == "agent" and self._staged_agent_compare is None:
                self.compare_pane.set_thinking(True)
                return True
            if self.compare_mode == "agent":
                # A new turn supersedes the proposal that was still waiting for Apply / Discard
                self._staged_agent_compare = None
                self.ai_chat_box.appendPlainText("[Previous staged proposal replaced by the new request]")
            elif not replace_other:
                return False
        scene = clone_viewport_scene(self._vp_scene)
        ok = self.open_compare_scene(
            scene,
            title="Agent",
            detail="Proposal appears here; keep exploring on the left",
            mode="agent",
            thinking=True,
            sync=True,
        )
        if ok:
            self._ensure_agent_frame_signal()
            self._agent_compare_struct_ver = int(self._structure_version)
        return ok

    def _on_agent_user_explored(self) -> None:
        if not self._ai_busy or self._agent_sandbox_active or getattr(self, "_restoring_history", False):
            return
        if getattr(self, "_ai_guide_proposal_seq", 0) == getattr(self, "_ai_req_seq", -1):
            return  # Guide Me card requests never touch the scene
        self._ai_user_explored_while_busy = True
        self._open_agent_thinking_compare(replace_other=False)

    def _close_agent_compare(self) -> None:
        self._staged_agent_compare = None
        if self.is_compare_active() and self.compare_mode == "agent":
            self.close_compare()

    def _cancel_agent_split_staging(self) -> None:
        """Stop / error: drop any staged proposal and the Thinking pane; the left pane stays as is."""
        self._ai_user_explored_while_busy = False
        self._close_agent_compare()

    def _on_agent_compare_closed(self) -> None:
        """``close_compare`` hook (× / Esc / menu) while the pane showed an Agent proposal."""
        staged = self._staged_agent_compare
        self._staged_agent_compare = None
        if staged is not None and not self._agent_split_applying:
            self._log_agent_event("user_feedback", {"outcome": "discarded", "staged": True})
            box = getattr(self, "ai_chat_box", None)
            if box is not None:
                box.appendPlainText("[Discarded Agent proposal — the scene is unchanged]")

    def _revalidate_staged_agent_compare(self) -> None:
        """After a structure (re)load or frame switch: an Agent pane computed on the old structure is closed."""
        if self._agent_split_applying or not self.is_compare_active() or self.compare_mode != "agent":
            return
        staged = self._staged_agent_compare
        ver_changed = int(self._structure_version) != int(self._agent_compare_struct_ver)
        if not ver_changed and (staged is None or not self._staged_agent_compare_is_stale(staged)):
            return
        had_staged = staged is not None
        self._staged_agent_compare = None
        self.close_compare()
        if had_staged:
            self._flash_status("The structure changed; the staged Agent proposal was dropped", 3600)
            box = getattr(self, "ai_chat_box", None)
            if box is not None:
                box.appendPlainText("[Staged Agent proposal dropped: the structure changed]")

    # -- split staging: response handling --

    def _stage_agent_response(
        self,
        seq: int,
        reply: str,
        raw_actions: list[Any],
        exec_actions: list[dict[str, Any]],
        edit_ops: list[dict[str, Any]],
        edit_error: str,
        proposal_card: dict[str, Any] | None,
        done_summary: str,
        stale_struct: bool,
        user_msg: str,
    ) -> bool:
        """Stage a reply in Split Compare. ``False`` = not staged; the caller applies it normally."""
        self._ai_user_explored_while_busy = False
        if stale_struct or (not exec_actions and not edit_ops):
            self._close_agent_compare()
            return False
        blocker = unstageable_action_kind(exec_actions)
        if blocker:
            self._close_agent_compare()
            self.ai_chat_box.appendPlainText(f"[Split Compare skipped: '{blocker}' cannot be previewed; applied directly]")
            return False

        if self._director_applied_total > 0 and self._structure_cache is not None:
            # Earlier Auto-Director rounds already changed the live scene: close them as one undo step
            self._record_history_snapshot()
            self._request_blender_preview()
            self.btn_ai_undo_turn.show()
        self._director_active = False
        self._pending_post_ai_compose = []

        err_note = ""
        built: dict[str, Any] | None = None
        try:
            built = self._build_proposed_compare_scene(exec_actions, edit_ops)
        except ValueError as exc:
            err_note = f"[Proposal not staged: {exc}]"
        except Exception as exc:  # action code raised mid-way; the sandbox already restored the scene
            err_note = f"[Action Error: {exc}]"

        if user_msg:
            self._ai_chat_history.append(("user", user_msg))
        self._ai_chat_history.append(("assistant", reply))
        if len(self._ai_chat_history) > 12:
            self._ai_chat_history = self._ai_chat_history[-12:]

        done_tag = f"\n[Verified: {done_summary}]" if done_summary else ""
        edit_note = f"\n[Structure edit not staged: {edit_error}]" if edit_error else ""
        if built is None or not built.get("changed"):
            self._close_agent_compare()
            note = err_note or "[Agent proposal had no visible changes]"
            self.ai_chat_box.appendPlainText(f"Agent: {reply}{done_tag}\n{note}{edit_note}")
            self.lbl_status.setText("Agent reply ready")
        else:
            diff_summary = summarize_action_diff([*exec_actions, *([{"action": "edit_structure", "ops": edit_ops}] if edit_ops else [])])
            proposal = built.get("proposal")
            if proposal is not None and proposal.summary:
                diff_summary = f"{diff_summary} · {proposal.summary}" if diff_summary else proposal.summary
            has_l1 = built.get("edited_unit") is not None
            ok = self.open_compare_scene(
                built["scene"],
                title="Proposed",
                detail=diff_summary,
                mode="agent",
                show_apply=True,
                show_open_tab=has_l1,
                thinking=False,
                sync=not built["camera_changed"],
                backdrop_mode=built.get("backdrop_override"),
                material_finish=built.get("finish"),
            )
            if ok:
                self._ensure_agent_frame_signal()
                self._agent_compare_struct_ver = int(self._structure_version)
                cur_sess = self._active_session() if hasattr(self, "_active_session") else None
                self._staged_agent_compare = {
                    "seq": int(seq),
                    "doc_id": cur_sess.doc_id if cur_sess is not None else "",
                    "session_token": cur_sess.agent_state.session_token if cur_sess is not None else "",
                    "actions": copy.deepcopy(exec_actions),
                    "edit_ops": copy.deepcopy(edit_ops),
                    "reply": str(reply or ""),
                    "struct_ver": int(self._structure_version),
                    "input": self.entry_input.text().strip(),
                    "doc_sig": self._agent_edit_doc_signature(),
                    "selected_atoms": set(getattr(self, "_ai_req_selected_atoms", set())),
                    "l1_edited_unit": built.get("edited_unit"),
                    "diff_summary": diff_summary,
                }
                self.ai_chat_box.appendPlainText(f"Agent: {reply}{done_tag}\n{STAGED_NOTE}{edit_note}")
                self.lbl_status.setText("Staged in Split Compare")
            else:
                self.ai_chat_box.appendPlainText(f"Agent: {reply}{done_tag}\n[Proposal could not be shown]{edit_note}")
        if proposal_card is not None:
            self._show_proposal_card(proposal_card, step_label="AI Proposal")
        self._log_agent_event(
            "ai_response",
            {
                "seq": seq,
                "round": int(self._director_round),
                "reply": str(reply or ""),
                "actions": raw_actions,
                "applied": 0,
                "staged": self._staged_agent_compare is not None,
                "has_proposal": proposal_card is not None,
                "error": err_note,
                "elapsed_ms": int((time.monotonic() - getattr(self, "_ai_req_started_at", time.monotonic())) * 1000),
            },
        )
        return True

    # -- proposed scene (never touches the live document, viewport or camera) --

    def _evaluate_edited_display(self, unit: dict[str, Any]) -> dict[str, Any]:
        """Expand an edited unit structure like ``_refresh_after_edit`` (boundary, wrap, pipeline)."""
        from atmos_studio.core.pipeline import evaluate_pipeline_frames, pipeline_from_dicts, pipeline_to_dicts

        doc = self.doc
        rep, bnd = self._current_boundary_and_replicate()
        unwrap = bool(hasattr(self, "chk_unwrap") and self.chk_unwrap.isChecked())
        wrap = bool(self.chk_wrap.isChecked()) and not unwrap
        steps = pipeline_from_dicts(pipeline_to_dicts(doc.pipeline)) if doc.has_active_pipeline else []
        frames, _diag = evaluate_pipeline_frames(
            [unit],
            steps,
            replicate=rep,
            boundary=bnd,
            wrap=wrap,
            unwrap=unwrap,
            bond_rules=doc.bond_rules,
            disabled_layers=frozenset(doc.disabled_layers),
        )
        if not frames:
            raise ValueError("the edited structure has no atoms to display")
        return dict(frames[0])

    def _build_proposed_compare_scene(
        self, actions: list[dict[str, Any]], edit_ops: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Evaluate ``actions`` (+ structure ``edit_ops``) on copies; returns the right-pane scene.

        Result keys: ``scene``, ``changed``, ``camera_changed``, ``backdrop_override``, ``finish``,
        ``proposal`` (``EditProposal`` or ``None``) and ``edited_unit``.
        """
        from atmos_studio.core.edit_proposal import propose_edits

        if self._vp_scene is None or self._structure_cache is None:
            raise ValueError("open a structure first")
        proposal = None
        edited_display: dict[str, Any] | None = None
        if edit_ops:
            reason = self._edit_block_reason()
            if reason:
                raise ValueError(reason)
            doc = self.doc
            proposal = propose_edits(doc.unit_structure, list(edit_ops), n_frames=int(doc.n_frames or 1), bond_rules=doc.bond_rules)
            edited_display = self._evaluate_edited_display(proposal.after)

        orig_scene = self._vp_scene
        orig_cache = self._structure_cache
        orig_bd = self.backdrop_mode
        orig_finish = self._current_finish_key()
        reorient = actions_reorient_camera(actions)
        req_sel = set(getattr(self, "_ai_req_selected_atoms", set()))
        applied = 0
        with self._agent_sandbox() as box:
            if edited_display is not None:
                self._selected_atoms = set(req_sel)
                if hasattr(self, "_remap_atom_state_by_uid"):
                    self._remap_atom_state_by_uid(orig_cache, edited_display)
                remapped_sel = set(self._selected_atoms)
                self._structure_cache = dict(edited_display)
                self._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)
            else:
                remapped_sel = set(req_sel)
            if actions:
                self._ai_active_selected_atoms = set(remapped_sel)
                try:
                    applied = int(self.apply_ai_actions(list(actions), record_undo=False, trigger_preview=False) or 0)
                finally:
                    self._ai_active_selected_atoms = None
            scene = self._vp_scene
            box["backdrop"] = self.backdrop_mode
            box["finish"] = self._current_finish_key()
        if scene is None:
            raise ValueError("no scene to compare")
        if not reorient:
            cell_changed = False
            if edited_display is not None:
                cell_changed = len(edited_display.get("symbols") or []) != len(orig_cache.get("symbols") or []) or not np.allclose(
                    np.asarray(edited_display.get("cell") or np.zeros((3, 3)), dtype=float),
                    np.asarray(orig_cache.get("cell") or np.zeros((3, 3)), dtype=float),
                    atol=1e-3,
                )
            for name in _CAMERA_FIELDS:
                val = getattr(orig_scene, name)
                setattr(scene, name, val.copy() if isinstance(val, np.ndarray) else val)
            if cell_changed:
                aspect = float(self._res_w) / max(1.0, float(self._res_h))
                scene.fit_camera(quat=orig_scene.quat, aspect=aspect)
        bd = str(box.get("backdrop") or orig_bd)
        finish = str(box.get("finish") or orig_finish)
        return {
            "scene": scene,
            "changed": bool(applied > 0 or proposal is not None),
            "camera_changed": bool(reorient),
            "backdrop_override": bd if bd != orig_bd else None,
            "finish": finish if finish != orig_finish else None,
            "proposal": proposal,
            "edited_unit": copy.deepcopy(proposal.after) if proposal is not None else None,
        }

    @contextlib.contextmanager
    def _agent_sandbox(self) -> Iterator[dict[str, Any]]:
        """Run studio actions on a throwaway scene + structure copy, then restore the window exactly.

        Inside the block ``self._vp_scene`` / ``self._structure_cache`` are copies, the main viewport's
        mutators and the window's history / preview / toast side effects are no-ops, and camera sync to
        the compare pane is paused. On exit the undo snapshot taken on entry is re-applied and the
        original scene and structure objects are put back.
        """
        snap = self._capture_undo_state()
        orig_cache = self._structure_cache
        orig_scene = self._vp_scene
        has_doc = hasattr(self, "doc") and self.doc is not None
        orig_doc_structure = getattr(self.doc, "structure", None) if has_doc else None
        orig_doc_index = getattr(self.doc, "_index", _MISSING) if has_doc else _MISSING
        orig_doc_revision = getattr(self.doc, "revision", _MISSING) if has_doc else _MISSING
        orig_doc_selection = list(getattr(self.doc, "selection", ())) if has_doc and hasattr(self.doc, "selection") else None
        orig_doc_probes = copy.deepcopy(getattr(self.doc, "probes", None)) if has_doc else None
        orig_doc_orphaned = copy.deepcopy(getattr(self.doc, "orphaned_probes", None)) if has_doc else None
        saved_attrs: dict[str, Any] = {}
        for name in _SANDBOX_ATTRS:
            val = getattr(self, name, _MISSING)
            # Containers are copied (the action code mutates some in place); arrays / images are replaced, not mutated
            saved_attrs[name] = copy.copy(val) if isinstance(val, (dict, list, set)) else val
        saved_widgets = self._sandbox_widget_state()
        prev_syncing = self._camera_syncing
        vp = self.viewport
        prev_vp_dict: dict[str, Any] = {}
        prev_win_dict: dict[str, Any] = {}
        box: dict[str, Any] = {}
        try:
            for name in _VIEWPORT_MUTATORS:
                if hasattr(vp, name):
                    prev_vp_dict[name] = vp.__dict__.get(name, _MISSING)
                    setattr(vp, name, lambda *_a, **_k: None)
            for name in _WINDOW_SIDE_EFFECTS:
                prev_win_dict[name] = self.__dict__.get(name, _MISSING)
                setattr(self, name, lambda *_a, **_k: None)
            self._camera_syncing = True
            self._agent_sandbox_active = True
            self._structure_cache = dict(orig_cache) if orig_cache is not None else None
            self._vp_scene = clone_viewport_scene(orig_scene) if orig_scene is not None else None
            yield box
        finally:
            try:
                # Restore through a fresh copy so the original structure dict is never written to
                self._structure_cache = dict(orig_cache) if orig_cache is not None else None
                self._apply_undo_state(snap)
            finally:
                self._structure_cache = orig_cache
                self._vp_scene = orig_scene
                if has_doc:
                    self.doc.structure = orig_doc_structure
                    if orig_doc_index is not _MISSING:
                        self.doc._index = orig_doc_index
                    if orig_doc_revision is not _MISSING:
                        self.doc.revision = orig_doc_revision
                    if orig_doc_selection is not None:
                        self.doc.selection = list(orig_doc_selection)
                    if orig_doc_probes is not None:
                        self.doc.probes = orig_doc_probes
                    if orig_doc_orphaned is not None:
                        self.doc.orphaned_probes = orig_doc_orphaned
                for name, val in saved_attrs.items():
                    if val is _MISSING:
                        self.__dict__.pop(name, None)
                    else:
                        setattr(self, name, val)
                self._restore_sandbox_widget_state(saved_widgets)
                for name, prev in prev_win_dict.items():
                    if prev is _MISSING:
                        self.__dict__.pop(name, None)
                    else:
                        self.__dict__[name] = prev
                for name, prev in prev_vp_dict.items():
                    if prev is _MISSING:
                        vp.__dict__.pop(name, None)
                    else:
                        vp.__dict__[name] = prev
                self._camera_syncing = prev_syncing
                self._agent_sandbox_active = False
                if hasattr(self, "_sync_lattice_planes_panel"):
                    self._sync_lattice_planes_panel()

    def _sandbox_widget_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for name in ("entry_output", "entry_crop_z"):
            w = getattr(self, name, None)
            if w is not None:
                state[name] = (w.text(), w.isEnabled())
        combo = getattr(self, "combo_crop_z", None)
        if combo is not None:
            state["combo_crop_z"] = combo.currentText()
        for cname in ("combo_save_bg", "combo_vectors"):
            cb = getattr(self, cname, None)
            if cb is not None:
                state[f"{cname}__items"] = (
                    [(cb.itemText(i), cb.itemData(i)) for i in range(cb.count())],
                    cb.currentIndex(),
                )
        lbl = getattr(self, "lbl_status", None)
        if lbl is not None:
            state["lbl_status"] = lbl.text()
        spin_shell = getattr(self, "spin_shell_cutoff", None)
        if spin_shell is not None:
            state["spin_shell_cutoff"] = float(spin_shell.value())
        return state

    def _restore_sandbox_widget_state(self, state: dict[str, Any]) -> None:
        for name, value in state.items():
            if name.endswith("__items"):
                cb = getattr(self, name[: -len("__items")], None)
                if cb is None:
                    continue
                items, cur_idx = value
                cb.blockSignals(True)
                try:
                    cur_items = [(cb.itemText(i), cb.itemData(i)) for i in range(cb.count())]
                    if cur_items != items:
                        cb.clear()
                        for txt, data in items:
                            cb.addItem(txt, data)
                    if 0 <= cur_idx < cb.count():
                        cb.setCurrentIndex(cur_idx)
                finally:
                    cb.blockSignals(False)
                continue
            w: QWidget | None = getattr(self, name, None)
            if w is None:
                continue
            w.blockSignals(True)
            try:
                if name == "combo_crop_z":
                    w.setCurrentText(str(value))
                    chk_tv = getattr(self, "chk_trim_vacuum", None)
                    if chk_tv is not None:
                        chk_tv.blockSignals(True)
                        try:
                            chk_tv.setChecked(str(value).strip().lower() == "auto")
                        finally:
                            chk_tv.blockSignals(False)
                elif name == "lbl_status":
                    w.setText(str(value))
                elif name == "spin_shell_cutoff":
                    w.setValue(float(value))
                else:
                    text, enabled = value
                    w.setText(str(text))
                    w.setEnabled(bool(enabled))
            finally:
                w.blockSignals(False)

    # -- decisions --

    def _staged_agent_compare_is_stale(self, staged: dict[str, Any]) -> bool:
        cur_sess = self._active_session() if hasattr(self, "_active_session") else None
        if cur_sess is not None:
            if staged.get("doc_id") and cur_sess.doc_id != staged.get("doc_id"):
                return True
            if staged.get("session_token") and cur_sess.agent_state.session_token != staged.get("session_token"):
                return True
        return (
            int(self._structure_version) != int(staged.get("struct_ver", -1))
            or self.entry_input.text().strip() != str(staged.get("input", ""))
            or self._agent_edit_doc_signature() != staged.get("doc_sig")
        )

    def _drop_stale_agent_compare(self) -> None:
        self._staged_agent_compare = None
        self._close_agent_compare()
        self._flash_status("The structure changed after staging; the Agent proposal was dropped", 4200)
        self.ai_chat_box.appendPlainText("[Staged Agent proposal dropped: the structure changed before Apply]")

    def apply_staged_agent_compare(self) -> bool:
        """Apply the staged proposal to the live document as one undo step and close the pane."""
        staged = self._staged_agent_compare
        if staged is None:
            return False
        if self._ai_busy:
            self._flash_status("Wait for the Agent to finish (or Stop it) before applying", 3200)
            return False
        if self._staged_agent_compare_is_stale(staged):
            self._drop_stale_agent_compare()
            return False
        actions = list(staged.get("actions") or [])
        edit_ops = list(staged.get("edit_ops") or [])
        if edit_ops:
            reason = self._edit_block_reason()
            if reason:
                self._flash_status(reason, 3200)
                return False
        self._staged_agent_compare = None
        self._agent_split_applying = True
        applied = 0
        edits_ok = False
        action_err = ""
        pre_sel = set(staged.get("selected_atoms") or set())
        pre_uids: set[str] | None = None
        if edit_ops and pre_sel and isinstance(self._structure_cache, dict):
            raw_uids = self._structure_cache.get("atom_uids")
            if isinstance(raw_uids, (list, tuple)):
                pre_uids = {str(raw_uids[i]) for i in pre_sel if 0 <= int(i) < len(raw_uids)}
        try:
            self.close_compare()
            if edit_ops:
                try:
                    self.stage_agent_edit_proposal(edit_ops)
                except ValueError as exc:
                    self._flash_status(f"Agent edit not applied: {exc}", 4200)
                    self.ai_chat_box.appendPlainText(f"[Structure edit not applied: {exc}]")
                else:
                    # Commit edits first so companion visual actions evaluate on the edited structure;
                    # defer the history push when visual actions follow so everything lands in 1 Undo step.
                    edits_ok = bool(self.accept_agent_edit_proposal(record_undo=not bool(actions)))
            if actions and (not edit_ops or edits_ok):
                if edit_ops:
                    post_uids = (self._structure_cache or {}).get("atom_uids") if isinstance(self._structure_cache, dict) else None
                    if pre_uids is not None and isinstance(post_uids, (list, tuple)):
                        target_sel = {idx for idx, u in enumerate(post_uids) if str(u) in pre_uids}
                    else:
                        target_sel = set(self._selected_atoms) if pre_sel else set()
                else:
                    target_sel = set(pre_sel)
                self._ai_active_selected_atoms = target_sel
                try:
                    applied = int(self.apply_ai_actions(actions, record_undo=True, trigger_preview=True) or 0)
                except Exception as exc:
                    action_err = str(exc)
                    self._flash_status(f"Agent action error: {exc}", 4200)
                    self.ai_chat_box.appendPlainText(f"[Action Error: {exc}]")
                finally:
                    self._ai_active_selected_atoms = None
                if edits_ok and applied == 0:
                    self._record_history_snapshot()
                    self._request_blender_preview()
        finally:
            self._agent_split_applying = False
        if applied == 0 and not edits_ok:
            if not action_err and not edit_ops:
                self._flash_status("Agent proposal made no changes", 2800)
            return False
        self._record_user_preference_event(
            {
                "director_outcome": "kept",
                "backdrop": self.combo_backdrop.currentText() if hasattr(self, "combo_backdrop") else "",
                "palette": self.combo_palette.currentText() if hasattr(self, "combo_palette") else "",
                "texture": self.combo_texture.currentText() if hasattr(self, "combo_texture") else "",
                "polyhedra": bool(self.chk_polyhedra.isChecked()) if hasattr(self, "chk_polyhedra") else False,
            }
        )
        self._log_agent_event("user_feedback", {"outcome": "kept", "staged": True, "applied": applied})
        self.btn_ai_undo_turn.show()
        self.ai_chat_box.appendPlainText(f"[Applied Agent proposal: {staged.get('diff_summary') or 'changes'} — Ctrl+Z to undo]")
        self._flash_status("Applied Agent proposal (Ctrl+Z undoes)", 2800)
        return True

    def open_staged_agent_in_new_tab(self) -> bool:
        """Open the proposed (edited) structure as a new document; the current tab stays untouched."""
        staged = self._staged_agent_compare
        unit = staged.get("l1_edited_unit") if staged is not None else None
        if unit is None:
            self._flash_status("Only proposals that edit the structure can open as a new tab", 3200)
            return False
        if self._ai_busy:
            self._flash_status("Wait for the Agent to finish (or Stop it) before opening a new tab", 3200)
            return False
        if self._staged_agent_compare_is_stale(staged):
            self._drop_stale_agent_compare()
            return False
        from .document_tabs import MAX_OPEN_DOCS

        if len(getattr(self, "_doc_sessions", [])) >= MAX_OPEN_DOCS:
            self._flash_status(f"Up to {MAX_OPEN_DOCS} documents can be open; close one to open the proposal", 4200)
            return False
        from atmos_studio.convert import export_structure_file

        try:
            raw_cell = unit.get("cell")
            has_3d_cell = False
            if unit.get("has_cell", True) and raw_cell is not None:
                arr_cell = np.asarray(raw_cell, dtype=float)
                has_3d_cell = arr_cell.shape == (3, 3) and int(np.linalg.matrix_rank(arr_cell)) == 3
            suffix, fmt = (".vasp", "poscar") if has_3d_cell else (".extxyz", "extxyz")
            path = self._derived_structure_path("proposed", suffix=suffix)
            export_structure_file(path, unit, scope="unit", fmt=fmt)
        except (OSError, ValueError) as exc:
            self._flash_status(f"Could not write the proposed structure: {exc}", 4600)
            return False
        self._staged_agent_compare = None
        self._agent_split_applying = True
        opened = False
        try:
            self.close_compare()
            opened = bool(self.open_in_new_tab(path))
        finally:
            self._agent_split_applying = False
            if not opened:
                with contextlib.suppress(OSError):
                    path.unlink(missing_ok=True)
        if not opened:
            return False
        self._log_agent_event("user_feedback", {"outcome": "opened_tab", "staged": True})
        self.ai_chat_box.appendPlainText(f"[Opened Agent proposal in a new tab · {path.name}]")
        self._flash_status(f"Opened the proposed structure in a new tab · {path}", 4200)
        return True

    def discard_staged_agent_compare(self) -> None:
        """Same as × / Esc on the Agent pane: drop the proposal, leave the scene as it is."""
        if self.is_compare_active() and self.compare_mode == "agent":
            self.close_compare()  # the close hook logs and notes the discard
        else:
            self._staged_agent_compare = None


__all__ = [
    "AgentSplitControllerMixin",
    "STAGED_NOTE",
    "UNSTAGEABLE_ACTION_KINDS",
    "VISION_MODE_ITEMS",
    "VISION_SNAPSHOT_MAX_EDGE",
    "actions_reorient_camera",
    "clone_viewport_scene",
    "downscale_long_edge",
    "format_token_badge",
    "image_long_edge",
    "unstageable_action_kind",
]
