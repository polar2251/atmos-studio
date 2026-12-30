"""Main PySide6 desktop window for ATMOS Studio."""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from typing import Any
import webbrowser

import numpy as np
from PySide6.QtCore import QEvent, QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QKeyEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QAbstractSpinBox,
    QApplication,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QInputDialog,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QTextEdit,
    QWidget,
)

from atmos_studio.cli import (
    _collect_style_files,
    find_blender_executable,
    package_dir,
    resolve_style_path,
)
from atmos_studio.core import (
    AiProviderInfo,
    BlenderPreviewWorker,
    build_ai_prompt,
    build_bug_report_payload,
    build_render_cli_args,
    check_provider_auth,
    clear_gemini_tier_cache,
    composite_rgba_background,
    compute_preview_resolution,
    copy_pil_image_to_clipboard,
    discover_ai_providers,
    embed_png_dpi,
    inspect_structure_summary,
    launch_provider_login,
    load_gui_session,
    load_saved_ai_keys,
    load_studio_agent_skill,
    open_folder as _open_folder,
    probe_providers_auth,
    resolve_batch_output_paths,
    run_agent_turn,
    save_ai_key,
    save_gui_session,
    translate_cli_to_actions,
    UndoHistory,
    validate_gui_config,
)
from atmos_studio.elements import classify_dropped_file
from atmos_studio.qt_gui.theme import apply_native_dark_titlebar, PALETTE
from atmos_studio.viewport3d import quat_to_axes, ViewportScene
from atmos_studio.qt_gui.state_history import (
    FACTORY_DEFAULTS,
    StateHistoryMixin,
    _deep_merge_dict,
)
from atmos_studio.qt_gui.render_controller import (
    RenderControllerMixin,
    composite_export_background,
)
from atmos_studio.qt_gui.ui_builders import (
    AGENT_SLASH_COMMANDS,
    ATMOS_BIBTEX,
    ATMOS_CITATION_TEXT,
    N_WELCOME_FRAMES,
    UiBuildersMixin,
    _CommandPaletteDialog,
    _CyclesEmblemCanvas,
    _DEV_DISPLAY_RESET,
    _DEV_SAMPLE_PRESETS,
    _DEV_SAMPLE_SPECS,
    _InstantEmblemCanvas,
    _PromptHistoryLineEdit,
    _WelcomeEmblemWidget,
    _WelcomeScreen,
)
from atmos_studio.core.document import Document
from atmos_studio.qt_gui.agent_controller import AgentControllerMixin
from atmos_studio.qt_gui.agent_edit_gate import AgentEditGateMixin
from atmos_studio.qt_gui.agent_split_controller import AgentSplitControllerMixin
from atmos_studio.qt_gui.compare_controller import CompareControllerMixin
from atmos_studio.qt_gui.cryst_controller import CrystallographyControllerMixin
from atmos_studio.qt_gui.volumetric_controller import VolumetricAnalysisControllerMixin
from atmos_studio.qt_gui.document_tabs import DocumentTabsMixin
from atmos_studio.qt_gui.drawer_controller import DataDrawerControllerMixin
from atmos_studio.qt_gui.edit_controller import EditingControllerMixin
from atmos_studio.qt_gui.mol_builder_controller import MolBuilderControllerMixin
from atmos_studio.qt_gui.analysis_controller import AnalysisControllerMixin
from atmos_studio.qt_gui.project_controller import ProjectControllerMixin
from atmos_studio.qt_gui.mcp_live import McpLiveControllerMixin
from atmos_studio.qt_gui.scene_controller import SceneControllerMixin
from atmos_studio.qt_gui.spatial_ux import SpatialUxMixin

_LOG = logging.getLogger(__name__)

__all__ = [
    "AGENT_SLASH_COMMANDS",
    "ATMOS_BIBTEX",
    "ATMOS_CITATION_TEXT",
    "AtomicStudioQtWindow",
    "FACTORY_DEFAULTS",
    "N_WELCOME_FRAMES",
    "composite_export_background",
]


class _WorkerBridge(QObject):
    """Thread-safe Qt signal relay for background inspect, preview, and render workers."""

    inspect_done = Signal(int, str, str, object, str)
    preview_done = Signal(int, str)
    preview_err = Signal(int, str)
    preview_status = Signal(int, str)
    render_log = Signal(str)
    render_done = Signal(str, int, str)
    panel_done = Signal(int, str, str)
    batch_done = Signal(int, int, int, str)
    welcome_cycles_ready = Signal(object)
    ai_done = Signal(int, str, object, str)
    ai_auth_done = Signal(int, object)


class AtomicStudioQtWindow(
    UiBuildersMixin,
    SceneControllerMixin,
    RenderControllerMixin,
    AgentControllerMixin,
    StateHistoryMixin,
    SpatialUxMixin,
    DataDrawerControllerMixin,
    ProjectControllerMixin,
    McpLiveControllerMixin,
    EditingControllerMixin,
    DocumentTabsMixin,
    AgentEditGateMixin,
    CrystallographyControllerMixin,
    VolumetricAnalysisControllerMixin,
    CompareControllerMixin,
    AgentSplitControllerMixin,
    MolBuilderControllerMixin,
    AnalysisControllerMixin,
    QMainWindow,
):
    """PySide6 + OpenGL 3.3 commercial desktop studio for ATMOS."""

    def __init__(
        self,
        initial_input: str | None = None,
        initial_style: str | None = None,
        initial_view: str | None = None,
        prompt_missing_blender: bool = False,
        enable_welcome_cycles: bool | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("ATMOS — Atomic Modeling Studio")
        self.setAcceptDrops(True)

        screen = QApplication.primaryScreen()
        if screen is not None:
            ag = screen.availableGeometry()
            w = min(1480, max(940, ag.width() - 32))
            h = min(920, max(640, ag.height() - 48))
        else:
            w, h = 1360, 860
        self.resize(w, h)
        self.setMinimumSize(880, 580)

        self._preview_tmp_dir = tempfile.TemporaryDirectory(prefix="atomic_qt_prev_")
        self._temp_view_files: list[Path] = []
        self._recent_files: list[str] = []

        self._structure_cache: dict[str, Any] | None = None
        self._base_structure_cache: dict[str, Any] | None = None
        self._trajectory_frames: list[dict[str, Any]] = []
        self._trajectory_index: int = 0
        self._structure_version: int = 0
        self._written_struct_version: int = -1
        self._struct_edit_seq: int = 0
        self._queued_struct_token: Any = None
        self._traj_bond_mode: str = str(FACTORY_DEFAULTS["traj_bond_mode"])
        self._traj_last_rebond_ms: float = 0.0
        self._traj_rebond_pending: bool = False
        self._traj_bonds_stale: bool = False
        self._elem_chips_sig: Any = None
        self._vp_radius_scales: list[float] | None = None
        self._structure_summary: str = ""

        self._vp_scene: ViewportScene | None = None
        self._vp_base_radii: np.ndarray | None = None
        self._last_highres_render: dict[str, Any] | None = None
        self._use_interactive_cam: bool = False
        self._selected_atoms: set[int] = set()
        self._selection_order: list[int] = []
        self._custom_element_colors: dict[str, str] = {}
        self._custom_atom_colors: dict[int, str] = {}
        self._custom_atom_materials: dict[int, str] = {}
        self._custom_atom_styles: dict[int, str] = {}
        self._custom_ai_models: dict[str, str] = {}
        self._added_ai_models: dict[str, list[str]] = {}
        self._light_atom_indices: set[int] = set()
        self._light_custom_color: str = ""
        self._vector_custom_color: str = ""
        self._pending_style_path: str | None = str(initial_style).strip() if initial_style else None
        self._pending_view_path: str | None = str(initial_view).strip() if initial_view else None
        self._style_light_entries: list[dict[str, Any]] = []
        self._explicit_style_active: bool = bool(initial_style)
        self._loaded_style_had_vectors: bool = False
        self._loaded_style_had_dimers: bool = False
        self._vector_exact_scale: float | None = None
        self._vector_exact_min_norm: float | None = None
        self._vector_exact_max_len: float | None = None
        self._vector_exact_shaft_radius: float | None = None
        self._vector_exact_head_radius: float | None = None
        self._vector_exact_head_fraction: float | None = None
        self._volumetric_grid_cache: dict[tuple[str, str], Any] = {}
        self._volumetric_grid: Any = None
        self._iso_file_path: str = ""
        self._iso_pos_color: str = ""
        self._iso_neg_color: str = ""
        self._loaded_style_had_isosurfaces: bool = False
        self._iso_style_extra: dict[str, Any] = {}
        self._preextracted_isosurfaces: list[dict[str, Any]] = []
        self._iso_reextract_timer = QTimer(self)
        self._iso_reextract_timer.setSingleShot(True)
        self._iso_reextract_timer.setInterval(65)
        self._iso_reextract_timer.timeout.connect(self._on_iso_params_changed)
        self._ai_style_overrides: dict[str, Any] = {}
        self._annotations: list[dict[str, Any]] = []
        # Slice 2A crystallography workspace state (undoable, per document tab)
        self._lattice_planes: list[dict[str, Any]] = []
        self._site_label_overrides: dict[int, str] = {}
        self._site_label_overlay_active: bool = False
        self._symmetry_cache: dict[str, Any] = {}
        self._derived_structure_dir: Path | None = None
        # Analyze-lens analysis caches (derived from the structure / grid; not undo state)
        self._polyhedra_cache: dict[str, Any] = {}
        self._volumetric_view_state: tuple[Any, ...] | None = None
        self._volumetric_slice: Any = None
        self._planar_profile: Any = None
        self._work_function: Any = None
        self._grid_arithmetic_result: Any = None
        # Dragged color_by colorbar anchor (normalized top-left), None = default right-middle
        self._colorbar_pos: tuple[float, float] | None = None
        # Scientific state (structure, selection, probes) shared with the data drawer
        self.doc = Document()
        self._camera_bookmarks: dict[str, dict[str, Any]] = {}
        self.dev_sample_buttons: dict[str, QPushButton] = {}
        self._pending_dev_preset_actions: list[dict[str, Any]] | None = None
        self._pending_ai_actions_after_inspect: list[dict[str, Any]] | None = None
        self._active_dev_sample_key: str = ""
        self._ai_providers: list[AiProviderInfo] = []
        self._ai_chat_history: list[tuple[str, str]] = []
        self._ai_req_seq: int = 0
        self._ai_busy: bool = False
        self._ai_cancel_event: threading.Event | None = None
        self._ai_req_struct_ver: int = 0
        self._ai_req_input: str = ""
        self._last_failed_ai_prompt: str = ""
        self._ai_alt_model_suggestion: str = ""
        self._ai_auth_seq: int = 0
        self._ai_auth_probed_once: bool = False
        self._ai_login_watch_id: int = 0
        self._ai_watching_provider_id: str = ""
        self._ai_ref_image_path: str = ""
        # S3 Split staging: user orbited / clicked the left viewport while the Agent was running
        self._ai_user_explored_while_busy: bool = False
        self._staged_agent_compare: dict[str, Any] | None = None
        self._director_active: bool = False
        self._director_round: int = 0
        self._director_goal: str = ""
        self._director_before_snap: dict[str, Any] | None = None
        self._director_applied_total: int = 0
        self._director_notes: list[str] = []
        self._guided_proposals_queue: list[dict[str, Any]] = []
        self._guided_choices_so_far: list[str] = []
        self._guided_actions_so_far: list[dict[str, Any]] = []
        self._guided_needs_ai: bool = False
        self._active_proposal_card: dict[str, Any] | None = None
        self._last_structure_semantics: dict[str, Any] | None = None
        if not prompt_missing_blender:
            from atmos_studio.core.profile import _normalize_profile

            self._cached_research_profile: dict[str, Any] | None = _normalize_profile(None)
        else:
            self._cached_research_profile = None
        self._last_error_message: str = ""
        self._dof_focus_atoms: set[int] = set()
        self._key_light_azimuth: float | None = None
        self._key_light_elevation: float | None = None
        self._dwm_applied: bool = False
        self._inspector_open: bool = True
        self._agent_panel_open: bool = False
        self._toggling_inspector: bool = False
        self._last_inspector_width: int = 336
        self._ui_scale: float = 1.0
        self._atom_popover_dismissed: bool = False
        self._show_atoms: bool = True
        self._style_file_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._raw_preview_pil: Any = None
        self._show_examples_tab: bool = False
        self._examples_tab_idx: int = -1
        self._user_backdrop_choice: str = "Dark"
        self._custom_bg_image_path: str = ""
        self._custom_save_bg_image_path: str = ""
        self._custom_bg_pil: Any = None
        self._custom_save_bg_pil: Any = None
        self._skip_next_bg_activated: bool = False
        self._skip_next_save_bg_activated: bool = False
        self._blender_probe_failed: bool = False
        self._render_snap: dict[str, Any] | None = None
        self._review_active: bool = False
        self._preview_stage_two_pending: bool = False
        self._key_preview_timer = QTimer(self)
        self._key_preview_timer.setSingleShot(True)
        self._key_preview_timer.setInterval(250)
        self._key_preview_timer.timeout.connect(self._request_blender_preview)
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._on_toast_timeout)
        self._closing: bool = False
        self._inspect_debounce = QTimer(self)
        self._inspect_debounce.setSingleShot(True)
        self._inspect_debounce.setInterval(140)
        self._inspect_debounce.timeout.connect(self._schedule_inspect)
        self._live_sync_mtime: float = 0.0
        self._live_sync_timer = QTimer(self)
        self._live_sync_timer.setInterval(750)
        self._live_sync_timer.timeout.connect(self._poll_live_sync)
        if prompt_missing_blender:
            try:
                from atmos_studio.core.look import live_sync_path

                lsp = live_sync_path()
                if lsp.is_file():
                    self._live_sync_mtime = float(lsp.stat().st_mtime)
            except Exception:
                pass
            self._live_sync_timer.start()

        self._history = UndoHistory(max_depth=50)
        self._restoring_history: bool = False

        self._inspect_seq: int = 0
        self._preview_seq: int = 0
        self._preview_seq_lock = threading.Lock()
        self._busy: bool = False
        self._render_cancelled: bool = False
        self._active_render_proc: subprocess.Popen[str] | None = None
        self._task_start: float = 0.0
        self._target_dpi: int = 300
        self._res_w: int = 1400
        self._res_h: int = 1400
        self._style_preset_value: str = "default"
        self._view_preset_value: str = "iso"
        self._view_file_value: str = ""
        self._crop_z_mode: str = "none"
        self._crop_z_custom: str = "2.0,4.0"
        self._pending_blender_exe: str = ""
        self._prompt_missing_blender = prompt_missing_blender
        # Interactive launches ask Save/Discard/Cancel before unsaved structure edits are dropped
        self.confirm_unsaved_edits = bool(prompt_missing_blender)
        self._init_spatial_ux_state()
        self._init_mcp_live_state()
        self._init_mol_builder()
        self._emit_spatial_feedback_to_disk = bool(prompt_missing_blender)
        if prompt_missing_blender:
            self._start_mcp_live_timers()

        self._bridge = _WorkerBridge(self)
        self._bridge.inspect_done.connect(self._on_inspect_done)
        self._bridge.preview_done.connect(self._on_preview_done)
        self._bridge.preview_err.connect(self._on_preview_err)
        self._bridge.preview_status.connect(self._on_preview_status)
        self._bridge.render_log.connect(self._append_log)
        self._bridge.render_done.connect(self._on_render_done)
        self._bridge.panel_done.connect(self._on_panel_done)
        self._bridge.batch_done.connect(self._on_batch_done)
        self._bridge.welcome_cycles_ready.connect(self._on_welcome_cycles_ready)
        self._bridge.ai_done.connect(self._on_ai_response_done)
        self._bridge.ai_auth_done.connect(self._on_ai_auth_probed)
        _ = enable_welcome_cycles  # retained kwarg compatibility for callers/tests

        self._preview_worker = BlenderPreviewWorker(
            on_done=lambda seq, out_p: self._bridge.preview_done.emit(int(seq), str(out_p)),
            on_error=lambda seq, msg: self._bridge.preview_err.emit(int(seq), str(msg)),
            on_status=lambda seq, msg: self._bridge.preview_status.emit(int(seq), str(msg)),
        )

        self._build_ui()
        self._bind_shortcuts()
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self._load_qsettings()
        self._detect_blender_initial()
        if hasattr(self, "_sync_blender_status_label"):
            self._sync_blender_status_label()
        if hasattr(self, "_refresh_bookmark_buttons"):
            self._refresh_bookmark_buttons()
        if hasattr(self, "_sync_loaded_document_state"):
            self._sync_loaded_document_state()
        if self._prompt_missing_blender:
            self._restore_startup_recent_files()

        if initial_input:
            self.open_path(initial_input, style_override=initial_style, view_override=initial_view)
        else:
            if initial_style:
                self._select_style_value(initial_style)
            if initial_view and Path(initial_view).expanduser().is_file():
                self._view_file_value = str(Path(initial_view).expanduser())
                self._apply_loaded_view_state(self._view_file_value)
        if self._prompt_missing_blender:
            QTimer.singleShot(150, self._probe_ai_auth_async)

    def _is_canvas_tab_target(self, widget: Any) -> bool:
        """True only when *widget* is the 3D viewport / welcome canvas (never sidebar controls or inputs)."""
        if widget is None:
            return False
        targets = tuple(
            w
            for w in (
                getattr(self, "viewport", None),
                getattr(self, "welcome_widget", None),
                getattr(self, "canvas_stack", None),
            )
            if w is not None
        )
        return any(widget is t for t in targets)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        etype = event.type()
        if etype == QEvent.Type.Wheel and isinstance(obj, (QAbstractSpinBox, QComboBox, QSlider)):
            if obj.window() is self or (isinstance(obj, QWidget) and self.isAncestorOf(obj)):
                # Block accidental wheel changes on spinboxes/combos/sliders and forward to enclosing scroll area
                parent = obj.parentWidget()
                while parent is not None:
                    if isinstance(parent, QAbstractScrollArea):
                        vp = parent.viewport()
                        if vp is not None:
                            QApplication.sendEvent(vp, event)
                        return True
                    parent = parent.parentWidget()
                event.accept()
                return True
        if etype in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            fw = QApplication.focusWidget()
            if (
                not getattr(self, "_closing", False)
                and not getattr(self, "_toggling_inspector", False)
                and isinstance(event, QKeyEvent)
                and event.key() == Qt.Key.Key_Tab
                and event.modifiers() == Qt.KeyboardModifier.NoModifier
                and isinstance(obj, QWidget)
                and obj.window() is self
                and self._is_canvas_tab_target(obj)
                and (fw is None or self._is_canvas_tab_target(fw))
                and not self._focus_is_text_input()
                and not self._is_text_input_widget(obj)
                and QApplication.activePopupWidget() is None
                and QApplication.activeModalWidget() is None
            ):
                event.accept()
                if etype == QEvent.Type.KeyPress:
                    self.toggle_full_canvas(animate=True)
                return True
        elif etype == QEvent.Type.Resize and obj in (
            getattr(self, "viewport", None),
            getattr(self, "canvas_stack", None),
        ):
            self._reposition_canvas_overlays()
        return super().eventFilter(obj, event)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if not self._dwm_applied:
            self._dwm_applied = True
            apply_native_dark_titlebar(self, PALETTE["panel"])
            if self._inspector_open and hasattr(self, "splitter") and hasattr(self, "sidebar"):
                total = max(1, sum(self.splitter.sizes()) or self.width())
                iw = max(self.sidebar.minimumWidth(), min(self.sidebar.maximumWidth(), int(self._last_inspector_width)))
                self.splitter.setSizes([max(1, total - iw), iw])
        self._clamp_inspector_splitter()
        self._reposition_canvas_overlays()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if hasattr(self, "btn_open"):
            self.btn_open.updateGeometry()
        if self.is_agent_panel_open():
            self._sync_agent_panel_layout()
        self._clamp_inspector_splitter()
        self._reposition_canvas_overlays()

    def _bind_shortcuts(self) -> None:
        seen_seqs: set[str] = set()

        def _add_shortcut(seq_or_key: Any, slot: Any) -> None:
            if isinstance(seq_or_key, QKeySequence.StandardKey):
                candidates = QKeySequence.keyBindings(seq_or_key) or [QKeySequence(seq_or_key)]
            elif isinstance(seq_or_key, QKeySequence):
                candidates = [seq_or_key]
            else:
                candidates = [QKeySequence(seq_or_key)]
            for seq in candidates:
                key_str = seq.toString(QKeySequence.SequenceFormat.PortableText).strip()
                if not key_str or key_str in seen_seqs:
                    continue
                seen_seqs.add(key_str)
                QShortcut(seq, self, slot)

        _add_shortcut(QKeySequence.StandardKey.Open, self._browse_input)
        _add_shortcut(QKeySequence.StandardKey.Undo, self.undo)
        _add_shortcut(QKeySequence.StandardKey.Redo, self.redo)
        _add_shortcut("Ctrl+Shift+Z", self.redo)
        _add_shortcut("Ctrl+R", self._on_render)
        _add_shortcut("Ctrl+C", self._on_shortcut_copy)
        _add_shortcut("Ctrl+Shift+E", self._on_export_structure)
        _add_shortcut("Ctrl+Shift+R", self.reset_scene)
        _add_shortcut("Ctrl+S", self.save_project)
        _add_shortcut("Ctrl+Shift+S", self.save_project_as)
        _add_shortcut("Ctrl+K", self.open_command_palette)
        _add_shortcut("Ctrl+Shift+P", self.open_command_palette)
        _add_shortcut("Ctrl+\\", lambda: self.toggle_inspector(animate=True))
        _add_shortcut("Ctrl+J", self.toggle_data_drawer)
        _add_shortcut("Ctrl+E", self.focus_build_element_picker)
        _add_shortcut("Ctrl+L", self.toggle_agent_panel)
        _add_shortcut("Ctrl+,", self._show_settings_dialog)
        _add_shortcut(Qt.Key.Key_F1, self._show_shortcuts_dialog)
        _add_shortcut(Qt.Key.Key_Escape, self._on_escape_shortcut)
        for zoom_in_seq in (
            QKeySequence.StandardKey.ZoomIn,
            "Ctrl++",
            "Ctrl+=",
            "Ctrl+Shift++",
            "Ctrl+Shift+=",
        ):
            _add_shortcut(zoom_in_seq, lambda: self._step_ui_scale(1))
        for zoom_out_seq in (QKeySequence.StandardKey.ZoomOut, "Ctrl+-"):
            _add_shortcut(zoom_out_seq, lambda: self._step_ui_scale(-1))
        _add_shortcut("Ctrl+0", lambda: self._apply_ui_scale(1.0, persist=True))

    @staticmethod
    def _is_text_input_widget(w: Any) -> bool:
        cur = w
        for _ in range(4):
            if cur is None:
                return False
            if isinstance(cur, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
                return True
            if isinstance(cur, QComboBox) and (cur.isEditable() or cur.lineEdit() is not None):
                return True
            cur = cur.parentWidget() if isinstance(cur, QWidget) else None
        return False

    def _focus_is_text_input(self) -> bool:
        return self._is_text_input_widget(QApplication.focusWidget())

    def _on_escape_shortcut(self) -> None:
        if self.has_agent_edit_proposal:
            self.reject_agent_edit_proposal()
            return
        fw = QApplication.focusWidget()
        pill = getattr(self, "tool_options_pill", None)
        entry_el = getattr(pill, "entry_element", None) if pill is not None else None
        if fw is not None and fw is entry_el:
            fw.clearFocus()
        elif self._focus_is_text_input():
            return
        if hasattr(self, "viewport") and self._cancel_edit_interaction():
            return
        if hasattr(self, "viewport") and hasattr(self.viewport, "cancel_box_select"):
            if self.viewport.cancel_box_select():
                return
        if self._selected_atoms or self._selection_order:
            self._clear_selection()
            self._record_history_snapshot()
            return
        if self.is_compare_active():
            self.close_compare()

    def _focus_allows_atom_delete(self) -> bool:
        """Allow Del/Backspace to delete atoms from the viewport or Atoms table, never from Probes/other tables."""
        from PySide6.QtWidgets import QAbstractItemView

        w = QApplication.focusWidget()
        if w is None:
            return True
        if self._is_text_input_widget(w):
            return False
        if isinstance(w, QAbstractItemView):
            atoms_views = [getattr(self, "list_atoms", None)]
            drawer = getattr(self, "data_drawer", None)
            if drawer is not None:
                atoms_views.append(getattr(drawer, "atoms_view", None))
            return any(v is not None and (w is v or v.isAncestorOf(w)) for v in atoms_views)
        return True

    def keyPressEvent(self, event: Any) -> None:
        mods = event.modifiers()
        key = event.key()
        has_cmd_mod = bool(
            mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier)
        )
        # Ctrl+A / Ctrl+I select-all / invert atoms; delivered here only when no focused widget consumed the key.
        if (
            mods == Qt.KeyboardModifier.ControlModifier
            and key in (Qt.Key.Key_A, Qt.Key.Key_I)
            and self._structure_cache is not None
            and not self._focus_is_text_input()
        ):
            if key == Qt.Key.Key_A:
                self._select_all_atoms()
            else:
                self._invert_selection()
            event.accept()
            return
        if not has_cmd_mod and not self._focus_is_text_input():
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.has_agent_edit_proposal:
                self.accept_agent_edit_proposal()
                event.accept()
                return
            if mods == Qt.KeyboardModifier.NoModifier and self._vp_scene is not None:
                if key == Qt.Key.Key_V:
                    self.set_active_tool("select")
                    event.accept()
                    return
                if key == Qt.Key.Key_M:
                    self.set_active_tool("measure")
                    event.accept()
                    return
                if key == Qt.Key.Key_G:
                    self.set_active_tool("move")
                    event.accept()
                    return
                if key == Qt.Key.Key_B:
                    self.set_active_tool("build")
                    event.accept()
                    return
                if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self._selected_atoms:
                    if self._focus_allows_atom_delete():
                        self._delete_selected_atoms()
                        event.accept()
                        return
                if key == Qt.Key.Key_F:
                    self._focus_selected_atoms()
                    event.accept()
                    return
            if (
                key == Qt.Key.Key_Tab
                and mods == Qt.KeyboardModifier.NoModifier
                and not getattr(self, "_toggling_inspector", False)
                and self._is_canvas_tab_target(QApplication.focusWidget())
                and QApplication.activePopupWidget() is None
                and QApplication.activeModalWidget() is None
            ):
                self.toggle_full_canvas(animate=True)
                event.accept()
                return
            if key == Qt.Key.Key_R:
                self._on_fit_view()
                event.accept()
                return
            if event.text() == "?":
                self._show_shortcuts_dialog()
                event.accept()
                return
            is_shift_key = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            bm_slot: int | None = None
            if key == Qt.Key.Key_1 or event.text() == "!":
                bm_slot = 1
            elif key == Qt.Key.Key_2 or event.text() == "@":
                bm_slot = 2
            elif key == Qt.Key.Key_3 or event.text() == "#":
                bm_slot = 3
            if bm_slot is not None and self._vp_scene is not None:
                if is_shift_key or str(bm_slot) not in self._camera_bookmarks:
                    self.save_camera_bookmark(bm_slot)
                else:
                    self.recall_camera_bookmark(bm_slot)
                event.accept()
                return
            if (
                key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down)
                and self._vp_scene is not None
                and self.canvas_stack.currentWidget() is self.viewport
            ):
                self._bump_preview_seq()
                self._use_interactive_cam = True
                self.viewport.clear_blender_preview()
                is_shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
                if is_shift:
                    step = max(0.25, float(self._vp_scene.ortho_scale) * 0.04)
                    dx = -step if key == Qt.Key.Key_Left else (step if key == Qt.Key.Key_Right else 0.0)
                    dy = step if key == Qt.Key.Key_Down else (-step if key == Qt.Key.Key_Up else 0.0)
                    old_tgt = self._vp_scene.target.copy()
                    self._vp_scene.pan(dx, dy)
                    if self._vp_scene.camera_location is not None:
                        self._vp_scene.camera_location = self._vp_scene.camera_location + (self._vp_scene.target - old_tgt)
                else:
                    ang = math.radians(5.0)
                    dyaw = -ang if key == Qt.Key.Key_Left else (ang if key == Qt.Key.Key_Right else 0.0)
                    dpitch = -ang if key == Qt.Key.Key_Up else (ang if key == Qt.Key.Key_Down else 0.0)
                    old_dist = None
                    if self._vp_scene.camera_location is not None:
                        _, _, old_b = quat_to_axes(self._vp_scene.quat)
                        old_dist = max(0.5, float(np.dot(self._vp_scene.camera_location - self._vp_scene.target, old_b)))
                    self._vp_scene.orbit(dyaw, dpitch)
                    if old_dist is not None:
                        _, _, new_b = quat_to_axes(self._vp_scene.quat)
                        self._vp_scene.camera_location = self._vp_scene.target + new_b * old_dist
                self.viewport.update()
                self.viewport._overlay.update()
                self._sync_camera_left_to_right()
                self._sync_dof_state(trigger_blender=False, clear_preview=False, redraw=False)
                self._key_preview_timer.start()
                event.accept()
                return
        super().keyPressEvent(event)

    def _detect_blender_initial(self) -> None:
        try:
            exe = str(find_blender_executable())
            self._blender_probe_failed = False
            self.entry_blender.setText(exe)
        except FileNotFoundError:
            self._blender_probe_failed = True
            if self._prompt_missing_blender:
                self.lbl_status.setText("Blender not auto-detected — OpenGL 3D works; set Blender path in Render tab for Cycles.")

    def changeEvent(self, event: Any) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            prov = self._current_ai_provider()
            need_recheck = bool(self._ai_watching_provider_id) or (
                self.is_tab_active("agent") and prov is not None and prov.installed and not prov.authenticated
            )
            if need_recheck:
                self._probe_ai_auth_async()

    def _on_welcome_cycles_ready(self, frame_paths: Any) -> None:
        if isinstance(frame_paths, list) and frame_paths:
            self.welcome_widget.upgrade_to_cycles_frames(frame_paths)

    def dragEnterEvent(self, event: Any) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: Any) -> None:
        urls = event.mimeData().urls()
        paths = [u.toLocalFile() for u in urls if u.isLocalFile()]
        struct_paths: list[Path] = []
        style_paths: list[Path] = []
        view_paths: list[Path] = []
        recipe_paths: list[Path] = []
        for raw in paths:
            p = Path(raw).expanduser()
            if not p.is_file():
                continue
            kind = classify_dropped_file(p)
            if kind == "view":
                view_paths.append(p)
            elif kind == "style":
                style_paths.append(p)
            elif kind == "recipe":
                recipe_paths.append(p)
            else:
                struct_paths.append(p)

        if struct_paths:
            if getattr(self, "_exporting_animation", False):
                self._flash_status("Finish or cancel the active animation export first", 2600)
                return
            if not self._resolve_unsaved_edits("open another file"):
                return
            sp_str = str(style_paths[-1]) if style_paths else None
            vp_str = str(view_paths[-1]) if view_paths else None
            self.entry_output.setText(str(struct_paths[-1].with_suffix(".png")))
            self.open_path(str(struct_paths[-1]), style_override=sp_str, view_override=vp_str)
            if recipe_paths:
                try:
                    rdata = json.loads(recipe_paths[-1].read_text(encoding="utf-8"))
                    self.apply_figure_recipe(rdata, trigger_preview=True)
                except Exception as exc:
                    self._append_log(f"Recipe warning: {exc}")
            return

        if recipe_paths:
            try:
                rdata = json.loads(recipe_paths[-1].read_text(encoding="utf-8"))
                self.apply_figure_recipe(rdata, trigger_preview=True)
            except Exception as exc:
                self._append_log(f"Recipe load failed: {exc}")
            return

        changed = False
        if style_paths:
            self._select_style_value(str(style_paths[-1]))
            self._explicit_style_active = True
            raw_st = self._resolve_raw_style_dict()
            syms = self._structure_cache.get("symbols", []) if self._structure_cache else []
            sl = self._structure_cache.get("site_labels") if self._structure_cache else None
            self._apply_loaded_style_state(raw_st, syms=syms, site_labels=sl, is_explicit_style=True)
            changed = True
        if view_paths:
            self._view_file_value = str(view_paths[-1])
            self._use_interactive_cam = False
            self._apply_loaded_view_state(self._view_file_value)
            changed = True
        if changed and self._structure_cache is not None:
            self._rebuild_viewport(reset_camera=not self._use_interactive_cam, trigger_preview=True)

    def _poll_live_sync(self) -> None:
        """Reload structure/style/view if external ``atmos watch``, ``atmos look --sync-gui``, or MCP updated the trigger."""
        if self._closing or self._busy or not getattr(self, "_live_sync_enabled", True):
            return
        try:
            from atmos_studio.core.look import live_sync_path

            lsp = live_sync_path()
            if not lsp.is_file():
                return
            mt = float(lsp.stat().st_mtime)
            if mt <= self._live_sync_mtime:
                return
            self._live_sync_mtime = mt
            payload = json.loads(lsp.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or int(payload.get("pid", -1)) == os.getpid():
                return
            in_p = str(payload.get("input") or "").strip()
            if in_p and Path(in_p).is_file():
                doc = getattr(self, "doc", None)
                if doc is not None and bool(getattr(doc, "dirty", False)) and self._structure_cache is not None:
                    self._flash_status(
                        f"Live Sync skipped ({Path(in_p).name}): save or discard unsaved edits first",
                        4500,
                    )
                    _LOG.info("Live Sync skipped for %s: active document has unsaved edits", in_p)
                    return
                st_p = payload.get("style")
                vw_p = payload.get("view")
                opened = self.open_path(
                    in_p,
                    style_override=str(st_p) if st_p and Path(str(st_p)).is_file() else None,
                    view_override=str(vw_p) if vw_p and Path(str(vw_p)).is_file() else None,
                )
                if opened is not False:
                    self._on_live_sync_external_applied(Path(in_p).name)
        except Exception as exc:
            _LOG.warning("Live Sync poll failed: %s", exc)

    def closeEvent(self, event: Any) -> None:
        if getattr(self, "_exporting_animation", False):
            self._render_cancelled = True
            self._flash_status("Cancelling animation export; close again once finished.", 3600)
            event.ignore()
            return
        if not self._closing and not self._confirm_close_all_documents():
            event.ignore()
            return
        self._closing = True
        app = QApplication.instance()
        if app is not None:
            try:
                app.removeEventFilter(self)
            except Exception:
                pass
        self._stop_mcp_live_timers()
        for tmr_attr in ("_key_preview_timer", "_inspect_debounce", "_iso_reextract_timer", "_traj_play_timer", "_inspector_anim", "_tab_fade_anim", "_live_sync_timer", "_bridge_timer"):
            tmr = getattr(self, tmr_attr, None)
            if tmr is not None:
                try:
                    tmr.stop()
                except Exception:
                    pass
        if hasattr(self, "data_drawer"):
            self.data_drawer.stop_timers()
        if hasattr(self, "_close_all_plot_windows"):
            self._close_all_plot_windows()
        agent_win = getattr(self, "agent_dock", None)
        if agent_win is not None:
            try:
                agent_win.hide()
            except RuntimeError:
                pass
        if self._prompt_missing_blender:
            self.save_session_to()
        if self._prompt_missing_blender or QSettings.defaultFormat() == QSettings.Format.IniFormat:
            try:
                self._save_qsettings()
            except Exception:
                pass
        self._ai_login_watch_id += 1
        self._ai_req_seq += 1
        self._render_cancelled = True
        if self._ai_cancel_event is not None:
            self._ai_cancel_event.set()
            self._ai_cancel_event = None
        self._cancel_mol_worker(silent=True)
        self._director_active = False
        if hasattr(self, "welcome_widget") and hasattr(self.welcome_widget, "_timer"):
            self.welcome_widget._timer.stop()
        if self._active_render_proc is not None and self._active_render_proc.poll() is None:
            try:
                self._active_render_proc.kill()
                self._active_render_proc.wait(timeout=2.0)
            except Exception:
                pass
        try:
            self._preview_worker.stop()
        except Exception:
            pass
        try:
            self._preview_tmp_dir.cleanup()
        except Exception:
            pass
        for tmp_p in self._temp_view_files:
            try:
                tmp_p.unlink(missing_ok=True)
            except Exception:
                pass
        try:
            self._teardown_compare()
        except Exception:
            pass
        if hasattr(self, "viewport") and self.viewport is not None:
            try:
                self.viewport.cleanup_gl()
                if self.viewport.parent() is None:
                    self.viewport.close()
            except Exception:
                pass
        super().closeEvent(event)
