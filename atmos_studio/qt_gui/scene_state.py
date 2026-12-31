"""Canonical desktop studio state container and declarative widget-undo bindings.

``SceneState`` consolidates the scattered ``AtomicStudioQtWindow._*`` visual, selection,
lighting, isosurface, annotation, and camera-export state fields into a single dataclass.
``install_scene_state_properties`` exposes backward-compatible ``_<field>`` properties on
the window class so existing controllers and tests read and write the single canonical
``win.scene_state`` instance without state duplication.

``WIDGET_BINDINGS`` maps standard sidebar controls (toggles, combo boxes, sliders, spinboxes,
line edits) declaratively to undo snapshot keys so adding a new control requires one binding
row instead of hand-wiring separate capture, block-signals, restore, and label-sync blocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable


@dataclass
class SceneState:
    """Single source of truth for per-window visual, selection, and export state."""

    # Structure & trajectory tracking
    traj_bond_mode: str = "Auto"
    traj_last_rebond_ms: float = 0.0
    traj_rebond_pending: bool = False
    traj_bonds_stale: bool = False
    elem_chips_sig: Any = None
    vp_radius_scales: list[float] | None = None
    structure_summary: str = ""

    # Viewport camera & framing
    use_interactive_cam: bool = False
    res_w: int = 1400
    res_h: int = 1400
    target_dpi: int = 300
    style_preset_value: str = "default"
    view_preset_value: str = "iso"
    view_file_value: str = ""
    crop_z_mode: str = "none"
    crop_z_custom: str = "2.0,4.0"

    # Selection & per-atom appearance overrides
    selected_atoms: set[int] = field(default_factory=set)
    selection_order: list[int] = field(default_factory=list)
    custom_element_colors: dict[str, str] = field(default_factory=dict)
    custom_atom_colors: dict[int, str] = field(default_factory=dict)
    custom_atom_materials: dict[int, str] = field(default_factory=dict)
    custom_atom_styles: dict[int, str] = field(default_factory=dict)
    inline_atom_alphas: dict[int, float] = field(default_factory=dict)
    inline_hidden_atoms: set[int] = field(default_factory=set)

    # Lights, vectors & DoF
    light_atom_indices: set[int] = field(default_factory=set)
    style_light_entries: list[dict[str, Any]] = field(default_factory=list)
    light_custom_color: str = ""
    vector_custom_color: str = ""
    dof_focus_atoms: set[int] = field(default_factory=set)
    key_light_azimuth: float | None = None
    key_light_elevation: float | None = None
    vector_exact_scale: float | None = None
    vector_exact_min_norm: float | None = None
    vector_exact_max_len: float | None = None
    vector_exact_shaft_radius: float | None = None
    vector_exact_head_radius: float | None = None
    vector_exact_head_fraction: float | None = None

    # Style / feature presence flags
    explicit_style_active: bool = False
    loaded_style_had_vectors: bool = False
    loaded_style_had_dimers: bool = False
    loaded_style_had_isosurfaces: bool = False
    ai_style_overrides: dict[str, Any] = field(default_factory=dict)

    # Volumetric / isosurface state
    iso_file_path: str = ""
    iso_pos_color: str = ""
    iso_neg_color: str = ""
    iso_style_extra: dict[str, Any] = field(default_factory=dict)
    preextracted_isosurfaces: list[dict[str, Any]] = field(default_factory=list)

    # Annotations, crystallography overlays & bookmarks
    annotations: list[dict[str, Any]] = field(default_factory=list)
    lattice_planes: list[dict[str, Any]] = field(default_factory=list)
    site_label_overrides: dict[int, str] = field(default_factory=dict)
    site_label_overlay_active: bool = False
    colorbar_pos: tuple[float, float] | None = None
    camera_bookmarks: dict[str, dict[str, Any]] = field(default_factory=dict)

    # Workspace & backdrop presentation
    inspector_open: bool = True
    toggling_inspector: bool = False
    last_inspector_width: int = 336
    ui_scale: float = 1.0
    atom_popover_dismissed: bool = False
    show_atoms: bool = True
    show_examples_tab: bool = False
    examples_tab_idx: int = -1
    user_backdrop_choice: str = "Dark"
    custom_bg_image_path: str = ""
    custom_save_bg_image_path: str = ""
    skip_next_bg_activated: bool = False
    skip_next_save_bg_activated: bool = False
    derived_structure_dir: Path | None = None


def _make_state_property(field_name: str) -> property:
    def _getter(self: Any) -> Any:
        return getattr(self.scene_state, field_name)

    def _setter(self: Any, value: Any) -> None:
        setattr(self.scene_state, field_name, value)

    return property(_getter, _setter, doc=f"Backed by ``self.scene_state.{field_name}``.")


def install_scene_state_properties(win_cls: type) -> list[str]:
    """Attach ``_<field>`` properties on *win_cls* backed by ``self.scene_state.<field>``."""
    installed: list[str] = []
    for f in fields(SceneState):
        attr = f"_{f.name}"
        if attr not in win_cls.__dict__:
            setattr(win_cls, attr, _make_state_property(f.name))
            installed.append(attr)
    return installed


@dataclass(frozen=True)
class WidgetBinding:
    """Declarative mapping between a Qt widget and an undo-snapshot key."""

    key: str
    widget_attr: str
    kind: str  # "bool" | "combo_text" | "int_slider" | "float_spin" | "line_edit"
    default: Any
    label_attr: str | None = None
    label_fmt: Callable[[Any], str] | None = None
    add_if_missing: bool = False
    clamp: tuple[int, int] | None = None
    optional_in_snap: bool = False


def _fmt_scale_x(val: int) -> str:
    return f"{int(val) / 100.0:.2f}×"


def _fmt_pct(val: int) -> str:
    return f"{int(val)}%"


WIDGET_BINDINGS: tuple[WidgetBinding, ...] = (
    WidgetBinding("style", "combo_style", "combo_text", "default"),
    WidgetBinding("texture", "combo_texture", "combo_text", "Studio"),
    WidgetBinding("atom_style", "combo_atom_style", "combo_text", "Van der Waals"),
    WidgetBinding("palette", "combo_palette", "combo_text", "jmol"),
    WidgetBinding("bonds", "combo_bonds", "combo_text", "none"),
    WidgetBinding("bond_color", "combo_bond_color", "combo_text", "style"),
    WidgetBinding("scale", "slider_scale", "int_slider", 100, label_attr="lbl_scale", label_fmt=_fmt_scale_x),
    WidgetBinding("show_atoms", "chk_show_atoms", "bool", True),
    WidgetBinding("show_cell", "chk_show_cell", "bool", True),
    WidgetBinding("show_axes", "chk_show_axes", "bool", True),
    WidgetBinding("show_cell_vectors", "chk_cell_vectors", "bool", False),
    WidgetBinding("show_polyhedra", "chk_polyhedra", "bool", False),
    WidgetBinding("poly_alpha", "slider_poly_alpha", "int_slider", 36, label_attr="lbl_poly_alpha", label_fmt=_fmt_pct),
    WidgetBinding("show_scale_bar", "chk_scale_bar", "bool", True),
    WidgetBinding("show_hbonds", "chk_hbonds", "bool", False),
    WidgetBinding("show_labels", "chk_labels", "bool", False),
    WidgetBinding("show_legend", "chk_show_legend", "bool", False),
    WidgetBinding("depth_fog", "chk_depth_fog", "bool", False),
    WidgetBinding("vectors", "combo_vectors", "combo_text", "none", add_if_missing=True),
    WidgetBinding("vector_norm", "combo_vector_norm", "combo_text", "median"),
    WidgetBinding("vector_anchor", "combo_vector_anchor", "combo_text", "tail"),
    WidgetBinding("vector_min_norm", "spin_vector_min_norm", "float_spin", 0.001),
    WidgetBinding("vector_max_len", "spin_vector_max_len", "float_spin", 3.5),
    WidgetBinding("vector_colormap", "combo_vector_colormap", "combo_text", "none"),
    WidgetBinding("vector_vmin", "edit_vector_vmin", "line_edit", ""),
    WidgetBinding("vector_vmax", "edit_vector_vmax", "line_edit", ""),
    WidgetBinding("z_depth_fade", "chk_z_depth_fade", "bool", False),
    WidgetBinding("slice_mode", "combo_slice_mode", "combo_text", "none"),
    WidgetBinding("slice_depth", "slider_slice_depth", "int_slider", 100, label_attr="lbl_slice_depth", label_fmt=_fmt_pct),
    WidgetBinding("samples", "spin_samples", "int_slider", 32, clamp=(1, 512), optional_in_snap=True),
    WidgetBinding("opacity", "slider_opacity", "int_slider", 30, label_attr="lbl_opacity", label_fmt=_fmt_pct),
    WidgetBinding("fade_selected", "chk_fade_selected", "bool", False),
    WidgetBinding("fade_unselected", "chk_fade_unselected", "bool", False),
    WidgetBinding("show_selection_outline", "chk_selection_outline", "bool", True),
    WidgetBinding("dof_enabled", "chk_dof", "bool", False),
    WidgetBinding("dof_focus_slider", "slider_dof_focus", "int_slider", 0),
    WidgetBinding("dof_blur_slider", "slider_dof_blur", "int_slider", 60, label_attr="lbl_dof_blur", label_fmt=_fmt_pct),
)


def collect_bound_widgets(win: Any, bindings: tuple[WidgetBinding, ...] = WIDGET_BINDINGS) -> list[Any]:
    """Return every present Qt widget referenced by *bindings* on *win*."""
    out: list[Any] = []
    for b in bindings:
        w = getattr(win, b.widget_attr, None)
        if w is not None:
            out.append(w)
    return out


def capture_widget_bindings(win: Any, bindings: tuple[WidgetBinding, ...] = WIDGET_BINDINGS) -> dict[str, Any]:
    """Read all declaratively bound widget values from *win* into an undo-snapshot dict."""
    snap: dict[str, Any] = {}
    for b in bindings:
        w = getattr(win, b.widget_attr, None)
        if w is None:
            snap[b.key] = b.default
            continue
        if b.kind == "bool":
            snap[b.key] = bool(w.isChecked())
        elif b.kind == "combo_text":
            snap[b.key] = w.currentText()
        elif b.kind == "int_slider":
            snap[b.key] = int(w.value())
        elif b.kind == "float_spin":
            snap[b.key] = float(w.value())
        elif b.kind == "line_edit":
            snap[b.key] = w.text().strip()
        else:
            raise ValueError(f"Unsupported WidgetBinding kind: {b.kind!r}")
    return snap


def apply_widget_bindings(
    win: Any,
    snap: dict[str, Any],
    bindings: tuple[WidgetBinding, ...] = WIDGET_BINDINGS,
) -> None:
    """Restore declaratively bound widgets (and companion value labels) from *snap*."""
    for b in bindings:
        if b.optional_in_snap and b.key not in snap:
            continue
        w = getattr(win, b.widget_attr, None)
        if w is None:
            continue
        raw = snap.get(b.key, b.default)
        if b.kind == "bool":
            w.setChecked(bool(raw))
        elif b.kind == "combo_text":
            txt = str(raw if raw is not None else b.default)
            if b.add_if_missing and txt and w.findText(txt) < 0:
                w.addItem(txt)
            w.setCurrentText(txt)
        elif b.kind == "int_slider":
            val = int(raw)
            if b.clamp is not None:
                val = max(b.clamp[0], min(b.clamp[1], val))
            w.setValue(val)
            if b.label_attr and b.label_fmt is not None:
                lbl = getattr(win, b.label_attr, None)
                if lbl is not None:
                    lbl.setText(b.label_fmt(w.value()))
        elif b.kind == "float_spin":
            w.setValue(float(raw))
        elif b.kind == "line_edit":
            w.setText(str(raw or ""))
        else:
            raise ValueError(f"Unsupported WidgetBinding kind: {b.kind!r}")


__all__ = [
    "SceneState",
    "WIDGET_BINDINGS",
    "WidgetBinding",
    "apply_widget_bindings",
    "capture_widget_bindings",
    "collect_bound_widgets",
    "install_scene_state_properties",
]
