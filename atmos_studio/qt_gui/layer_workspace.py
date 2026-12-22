"""Layer-based inspector workspace (`View | Layer 1 | Layer 2 | +`) with a scrollable full tool catalog.

Each Layer tab holds an independent, ordered stack of:
1. Applied L1 structure edits & L2 pipeline modifiers tagged with that Layer's id (toggleable per-item
   and per-Layer, reorderable, removable, and mergeable into another Layer or a new derived tab).
2. Fine-grained single-purpose tools picked in the user's desired order from ``TOOL_CATALOG`` via the
   scrollable ``ToolCatalogWidget`` (all tool titles visible at a glance).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Mapping, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

MAX_LAYER_TABS = 6
MAX_LAYER_NAME_CHARS = 18
LAYER_WORKSPACE_SETTINGS_KEY = "inspector/layer_workspace_v2"

TOP_BAR_VIEW_ID = 0
TOP_BAR_LAYER_IDS: tuple[int, ...] = tuple(range(1, 1 + MAX_LAYER_TABS))
TOP_BAR_ADD_LAYER_ID = -2


@dataclass(frozen=True)
class ToolSpec:
    """Metadata for one fine-grained tool or pipeline modifier in the scrollable full catalog."""

    key: str
    title: str
    summary: str
    category: str
    pipeline_kind: str | None = None  # "compute" | "select" | "slice" for instant modifier insertion


TOOL_CATEGORIES: tuple[str, ...] = (
    "Build & Structure",
    "Pipeline Modifiers",
    "Crystallography & Analysis",
    "Visual & Studio",
)

TOOL_CATALOG: tuple[ToolSpec, ...] = (
    # ---- Build & Structure ----
    ToolSpec("slab_builder", "Slab Builder", "Element / custom bulk & oxide surface cleavage", "Build & Structure"),
    ToolSpec("fragments", "Fragments & Adsorbates", "Graft, place & adsorb molecules onto surface sites", "Build & Structure"),
    ToolSpec("pack_box", "Pack Solvent / Box", "Fill slab vacuum or build periodic solvent/electrolyte box", "Build & Structure"),
    ToolSpec("cap_smiles", "Smart Cap H & SMILES → 3D", "Valence hydrogen capping & RDKit SMILES 3D builder", "Build & Structure"),
    ToolSpec("relax", "Quick Clean & Relax", "Declash, RDKit, ASE EMT & MACE geometry relaxation", "Build & Structure"),
    ToolSpec("pes_scan", "Lock & 1D PES Scan", "Constrained relax & 1D distance/angle/dihedral scan", "Build & Structure"),
    ToolSpec("supercell", "Make Supercell", "Unit-cell repeats or 3×3 integer transformation matrix", "Build & Structure"),
    ToolSpec("cell_transform", "Vacuum & Cell Transform", "Add vacuum, Center, Wrap, Niggli reduce & Scale cell", "Build & Structure"),
    ToolSpec("constraints", "Constraints (Fixed Atoms)", "Selective dynamics F F F for selected or bottom N layers", "Build & Structure"),
    ToolSpec("coordinates", "Coordinates & Export", "Cartesian/Fractional table, structure & ASE script export", "Build & Structure"),
    # ---- Pipeline Modifiers ----
    ToolSpec("mod_compute", "+ Compute Property", "Add per-atom expression column (e.g. z_rel = z - min(z))", "Pipeline Modifiers", pipeline_kind="compute"),
    ToolSpec("mod_select", "+ Select Expression", "Add named @scope query (e.g. @top = elem=Pt & z>10)", "Pipeline Modifiers", pipeline_kind="select"),
    ToolSpec("mod_slice", "+ Slice Slab", "Keep/invert Cartesian, Miller (hkl) or normal slab", "Pipeline Modifiers", pipeline_kind="slice"),
    ToolSpec("color_by", "Color by Property", "Color atoms by z, CN, force, charge or computed column", "Pipeline Modifiers"),
    ToolSpec("vectors", "3D Vectors", "Overlay force, magmom, momenta & displacement arrows", "Pipeline Modifiers"),
    # ---- Crystallography & Analysis ----
    ToolSpec("symmetry", "Symmetry & Wyckoff", "Space group, point group & Wyckoff site table", "Crystallography & Analysis"),
    ToolSpec("lattice_planes", "Lattice Planes (hkl)", "Miller lattice planes & d-spacing overlays", "Crystallography & Analysis"),
    ToolSpec("topology_bonds", "Bond Rules & Polyhedra", "Pair cutoffs, bond rules & polyhedra distortion/BVS", "Crystallography & Analysis"),
    ToolSpec("volumetric", "Volumetric Grids & Φ", "Isosurfaces, 2D slices & planar average work function", "Crystallography & Analysis"),
    ToolSpec("analysis_plots", "Analysis & Plots", "RDF, CN, a-CNA, Displacement, MSD, NEB & 2-Doc Compare", "Crystallography & Analysis"),
    # ---- Visual & Studio ----
    ToolSpec("cutaway", "Cutaway & Z-Depth Fade", "Cross-section cutaway slice & vertical depth fade", "Visual & Studio"),
    ToolSpec("visibility_fade", "Visibility & Opacity", "Fade/hide selected atoms or spotlight adsorbates", "Visual & Studio"),
    ToolSpec("per_atom", "Per-Atom Overrides", "Custom style, surface finish & color on selected atoms", "Visual & Studio"),
    ToolSpec("atom_lights", "Atom Light Emitters", "Optical colored point lights & radial glow halo", "Visual & Studio"),
    ToolSpec("annotations_findings", "Annotations & Findings", "Local structure findings & pinned measurement labels", "Visual & Studio"),
    ToolSpec("lighting_camera", "Lighting, Camera & Bokeh", "Key light hemisphere, depth fog, shots & Bokeh DoF", "Visual & Studio"),
    ToolSpec("render_export", "Render & Export (Cycles)", "Export BG, style, resolution & Cycles high-res render", "Visual & Studio"),
)

TOOL_BY_KEY: dict[str, ToolSpec] = {spec.key: spec for spec in TOOL_CATALOG}

# Legacy module keys & feature names -> fine-grained tool key (or "view" for the View core tab)
FEATURE_TO_TOOL: dict[str, str] = {
    "view": "view",
    "scene": "view",
    "display": "view",
    "appearance": "view",
    "boundary": "view",
    "pbc": "view",
    "select": "view",
    "selection": "view",
    # Build & Structure
    "slab": "slab_builder",
    "slab_builder": "slab_builder",
    "mol_builder": "fragments",
    "molecular_builder": "fragments",
    "fragments": "fragments",
    "adsorb": "fragments",
    "pack": "pack_box",
    "pack_box": "pack_box",
    "smiles": "cap_smiles",
    "cap_h": "cap_smiles",
    "cap_smiles": "cap_smiles",
    "relax": "relax",
    "mace": "relax",
    "scan": "pes_scan",
    "pes_scan": "pes_scan",
    "supercell": "supercell",
    "structure": "supercell",
    "structure_edit": "supercell",
    "build": "fragments",
    "build_ops": "supercell",
    "cell_transform": "cell_transform",
    "vacuum": "cell_transform",
    "constraints": "constraints",
    "fixed": "constraints",
    "coordinates": "coordinates",
    "export_structure": "coordinates",
    # Pipeline & Properties
    "pipeline": "color_by",
    "pipeline_properties": "color_by",
    "layers": "color_by",
    "modifiers": "color_by",
    "compute": "mod_compute",
    "mod_compute": "mod_compute",
    "mod_select": "mod_select",
    "mod_slice": "mod_slice",
    "color_by": "color_by",
    "vectors": "vectors",
    # Crystallography & Analysis
    "crystallography": "symmetry",
    "symmetry": "symmetry",
    "planes": "lattice_planes",
    "lattice_planes": "lattice_planes",
    "topology": "topology_bonds",
    "topology_polyhedra": "topology_bonds",
    "topology_bonds": "topology_bonds",
    "bond_rules": "topology_bonds",
    "polyhedra": "topology_bonds",
    "polyhedra_inspector": "topology_bonds",
    "volumetric": "volumetric",
    "isosurface": "volumetric",
    "isosurfaces": "volumetric",
    "volumetric_slice": "volumetric",
    "work_function": "volumetric",
    "analyze": "analysis_plots",
    "analysis": "analysis_plots",
    "analysis_plots": "analysis_plots",
    "rdf": "analysis_plots",
    "cn": "analysis_plots",
    "acna": "analysis_plots",
    "displacement": "analysis_plots",
    "msd": "analysis_plots",
    "neb": "analysis_plots",
    "compare": "analysis_plots",
    # Visual & Studio
    "appearance_overrides": "cutaway",
    "cutaway": "cutaway",
    "slicing": "cutaway",
    "visibility": "visibility_fade",
    "visibility_fade": "visibility_fade",
    "fade": "visibility_fade",
    "per_atom": "per_atom",
    "lights": "atom_lights",
    "atom_lights": "atom_lights",
    "annotations_findings": "annotations_findings",
    "findings": "annotations_findings",
    "annotations": "annotations_findings",
    "lighting": "lighting_camera",
    "lighting_camera": "lighting_camera",
    "camera": "lighting_camera",
    "bokeh": "lighting_camera",
    "studio": "render_export",
    "studio_render": "render_export",
    "render": "render_export",
    "render_export": "render_export",
    "export": "render_export",
}


def resolve_feature_tool(feature: Any) -> str:
    """Resolve a feature id, tool key, or legacy module name to ``'view'`` or a ``TOOL_BY_KEY`` entry."""
    key = str(feature or "").strip().lower()
    if key in TOOL_BY_KEY:
        return key
    return FEATURE_TO_TOOL.get(key, "view")


def _clean_layer_name(name: Any, fallback_index: int) -> str:
    text = " ".join(str(name or "").split()).strip()
    if not text:
        return f"Layer {fallback_index + 1}"
    return text[:MAX_LAYER_NAME_CHARS]


@dataclass(frozen=True)
class LayerConfig:
    """One user-managed Layer tab holding an ordered list of mounted fine-grained tools."""

    id: str
    name: str
    tools: tuple[str, ...] = ()
    enabled: bool = True


def _normalize_layers(raw_layers: Sequence[LayerConfig]) -> tuple[LayerConfig, ...]:
    seen_tools: set[str] = set()
    seen_ids: set[str] = set()
    cleaned: list[LayerConfig] = []
    for raw in raw_layers:
        if len(cleaned) >= MAX_LAYER_TABS:
            break
        lid = str(raw.id or "").strip()
        if not lid or lid in seen_ids:
            n = len(cleaned) + 1
            while f"layer_{n}" in seen_ids:
                n += 1
            lid = f"layer_{n}"
        seen_ids.add(lid)
        tools: list[str] = []
        for t in raw.tools:
            tk = str(t or "").strip()
            spec = TOOL_BY_KEY.get(tk)
            if spec is not None and spec.pipeline_kind is None and tk not in seen_tools:
                seen_tools.add(tk)
                tools.append(tk)
        cleaned.append(LayerConfig(lid, _clean_layer_name(raw.name, len(cleaned)), tuple(tools), bool(raw.enabled)))
    if not cleaned:
        cleaned.append(LayerConfig("layer_1", "Layer 1", (), True))
    return tuple(cleaned)


@dataclass
class LayerWorkspaceState:
    """Serializable state of user Layer tabs (`Layer 1`, `Layer 2`, ... up to ``MAX_LAYER_TABS``)."""

    layers: tuple[LayerConfig, ...] = (LayerConfig("layer_1", "Layer 1", (), True),)
    next_seq: int = 2

    def __post_init__(self) -> None:
        self.layers = _normalize_layers(self.layers)
        self.sync_next_seq()

    def sync_next_seq(self) -> None:
        max_num = 0
        for lyr in self.layers:
            if lyr.id.startswith("layer_") and lyr.id[6:].isdigit():
                max_num = max(max_num, int(lyr.id[6:]))
        self.next_seq = max(int(self.next_seq or 1), max_num + 1)

    def copy(self) -> "LayerWorkspaceState":
        return LayerWorkspaceState(layers=tuple(self.layers), next_seq=self.next_seq)

    def can_add_layer(self) -> bool:
        return len(self.layers) < MAX_LAYER_TABS

    def index_of_layer_id(self, layer_id: str) -> int | None:
        for idx, lyr in enumerate(self.layers):
            if lyr.id == layer_id:
                return idx
        return None

    def layer_index_of_tool(self, tool_key: str) -> int | None:
        for idx, lyr in enumerate(self.layers):
            if tool_key in lyr.tools:
                return idx
        return None

    def next_layer_id(self) -> str:
        taken = {lyr.id for lyr in self.layers}
        self.sync_next_seq()
        n = self.next_seq
        while f"layer_{n}" in taken:
            n += 1
        self.next_seq = n + 1
        return f"layer_{n}"

    def add_layer(self, name: str | None = None, tools: Sequence[str] = ()) -> int | None:
        if not self.can_add_layer():
            return None
        lid = self.next_layer_id()
        idx = len(self.layers)
        label = _clean_layer_name(name, idx)
        mounted = {t for lyr in self.layers for t in lyr.tools}
        valid: list[str] = []
        for t in tools:
            spec = TOOL_BY_KEY.get(str(t))
            if spec is not None and spec.pipeline_kind is None and spec.key not in mounted and spec.key not in valid:
                valid.append(spec.key)
        self.layers = self.layers + (LayerConfig(lid, label, tuple(valid), True),)
        return idx

    def remove_layer(self, layer_idx: int) -> LayerConfig | None:
        if len(self.layers) <= 1 or not (0 <= layer_idx < len(self.layers)):
            return None
        removed = self.layers[layer_idx]
        self.layers = tuple(lyr for i, lyr in enumerate(self.layers) if i != layer_idx)
        return removed

    def rename_layer(self, layer_idx: int, name: str) -> bool:
        if not (0 <= layer_idx < len(self.layers)):
            return False
        cur = self.layers[layer_idx]
        clean = _clean_layer_name(name, layer_idx)
        if clean == cur.name:
            return False
        self.layers = tuple(
            LayerConfig(l.id, clean, l.tools, l.enabled) if i == layer_idx else l
            for i, l in enumerate(self.layers)
        )
        return True

    def set_layer_enabled(self, layer_idx: int, enabled: bool) -> bool:
        if not (0 <= layer_idx < len(self.layers)):
            return False
        want = bool(enabled)
        cur = self.layers[layer_idx]
        if cur.enabled == want:
            return False
        self.layers = tuple(
            LayerConfig(l.id, l.name, l.tools, want) if i == layer_idx else l
            for i, l in enumerate(self.layers)
        )
        return True

    def add_tool(self, layer_idx: int, tool_key: str) -> tuple[bool, int | None]:
        """Append ``tool_key`` to ``layer_idx`` (moving it if mounted elsewhere); returns ``(changed, moved_from)``."""
        spec = TOOL_BY_KEY.get(str(tool_key or "").strip())
        if spec is None or spec.pipeline_kind is not None or not (0 <= layer_idx < len(self.layers)):
            return (False, None)
        moved_from = self.layer_index_of_tool(spec.key)
        if moved_from == layer_idx:
            return (False, None)
        new_layers: list[LayerConfig] = []
        for i, lyr in enumerate(self.layers):
            tools = tuple(t for t in lyr.tools if t != spec.key)
            if i == layer_idx:
                tools = tools + (spec.key,)
            new_layers.append(LayerConfig(lyr.id, lyr.name, tools, lyr.enabled))
        self.layers = tuple(new_layers)
        return (True, moved_from)

    def remove_tool(self, layer_idx: int, tool_key: str) -> bool:
        if not (0 <= layer_idx < len(self.layers)):
            return False
        cur = self.layers[layer_idx]
        if tool_key not in cur.tools:
            return False
        self.layers = tuple(
            LayerConfig(l.id, l.name, tuple(t for t in l.tools if t != tool_key), l.enabled) if i == layer_idx else l
            for i, l in enumerate(self.layers)
        )
        return True

    def move_tool(self, layer_idx: int, tool_key: str, delta: int) -> bool:
        if not (0 <= layer_idx < len(self.layers)):
            return False
        tools = list(self.layers[layer_idx].tools)
        if tool_key not in tools:
            return False
        pos = tools.index(tool_key)
        new_pos = max(0, min(len(tools) - 1, pos + int(delta)))
        if new_pos == pos:
            return False
        tools.insert(new_pos, tools.pop(pos))
        self.layers = tuple(
            LayerConfig(l.id, l.name, tuple(tools), l.enabled) if i == layer_idx else l
            for i, l in enumerate(self.layers)
        )
        return True

    def merge_tools(self, src_idx: int, dst_idx: int) -> bool:
        if src_idx == dst_idx or not (0 <= src_idx < len(self.layers)) or not (0 <= dst_idx < len(self.layers)):
            return False
        src_tools = self.layers[src_idx].tools
        dst_tools = list(self.layers[dst_idx].tools)
        for t in src_tools:
            if t not in dst_tools:
                dst_tools.append(t)
        self.layers = tuple(
            LayerConfig(l.id, l.name, tuple(dst_tools), l.enabled) if i == dst_idx else l
            for i, l in enumerate(self.layers)
            if i != src_idx
        )
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_seq": int(self.next_seq),
            "layers": [
                {"id": l.id, "name": l.name, "tools": list(l.tools)}
                for l in self.layers
            ],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "LayerWorkspaceState":
        if not isinstance(data, Mapping):
            return cls()
        raw_layers = data.get("layers")
        if not isinstance(raw_layers, list) or not raw_layers:
            return cls()
        parsed: list[LayerConfig] = []
        for idx, item in enumerate(raw_layers[:MAX_LAYER_TABS]):
            if not isinstance(item, Mapping):
                continue
            lid = str(item.get("id") or f"layer_{idx + 1}").strip()
            name = _clean_layer_name(item.get("name"), idx)
            raw_tools = item.get("tools")
            tools = tuple(str(t) for t in raw_tools) if isinstance(raw_tools, (list, tuple)) else ()
            parsed.append(LayerConfig(lid, name, tools, True))
        raw_seq = data.get("next_seq", 2)
        seq = int(raw_seq) if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) and raw_seq >= 1 else 2
        return cls(layers=tuple(parsed), next_seq=seq)


def load_layer_workspace(settings: Any) -> LayerWorkspaceState:
    if settings is None:
        return LayerWorkspaceState()
    raw = settings.value(LAYER_WORKSPACE_SETTINGS_KEY, "")
    if not raw:
        return LayerWorkspaceState()
    try:
        data = json.loads(str(raw))
    except (TypeError, ValueError):
        return LayerWorkspaceState()
    return LayerWorkspaceState.from_dict(data)


def save_layer_workspace(settings: Any, state: LayerWorkspaceState) -> None:
    if settings is None:
        return
    settings.setValue(LAYER_WORKSPACE_SETTINGS_KEY, json.dumps(state.to_dict(), ensure_ascii=False))


# ---- Scrollable Full Tool Catalog ----


class ToolCatalogWidget(QFrame):
    """Scrollable categorized list of every fine-grained tool title; click any item to add in order."""

    tool_selected = Signal(str)  # tool_key

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ToolCatalog")
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Maximum)
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(5)

        self.edit_search = QLineEdit(self)
        self.edit_search.setPlaceholderText("Filter all tools & modifiers...")
        self.edit_search.setClearButtonEnabled(True)
        self.edit_search.setProperty("compact", "true")
        self.edit_search.setMinimumWidth(0)
        self.edit_search.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.edit_search.textChanged.connect(self._apply_filter)
        root.addWidget(self.edit_search)

        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setMinimumHeight(190)
        self.scroll.setMaximumHeight(280)

        inner = QWidget(self.scroll)
        inner.setObjectName("TabScrollContent")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 2, 2)
        lay.setSpacing(2)

        self._cat_labels: dict[str, QLabel] = {}
        self._item_buttons: dict[str, tuple[ToolSpec, QPushButton]] = {}
        for cat in TOOL_CATEGORIES:
            lbl = QLabel(cat, inner)
            lbl.setObjectName("CatalogCategoryLabel")
            lbl.setMinimumWidth(0)
            lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            lay.addWidget(lbl)
            self._cat_labels[cat] = lbl
            for spec in TOOL_CATALOG:
                if spec.category != cat:
                    continue
                btn = QPushButton(spec.title.replace("&", "&&"), inner)
                btn.setObjectName("CatalogItemBtn")
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                btn.setMinimumWidth(0)
                btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
                btn.setToolTip(f"{spec.title} — {spec.summary}")
                btn.clicked.connect(lambda _c=False, k=spec.key: self.tool_selected.emit(k))
                lay.addWidget(btn)
                self._item_buttons[spec.key] = (spec, btn)
        lay.addStretch(1)
        self.scroll.setWidget(inner)
        root.addWidget(self.scroll)

    def refresh_badges(self, state: LayerWorkspaceState, current_layer_idx: int) -> None:
        """Annotate each tool title with its mount status (`✓` in current layer or `· Layer N` elsewhere)."""
        for key, (spec, btn) in self._item_buttons.items():
            owner = state.layer_index_of_tool(key)
            if spec.pipeline_kind is not None:
                label = spec.title
                mounted = "false"
            elif owner == current_layer_idx:
                label = f"{spec.title}   ✓"
                mounted = "here"
            elif owner is not None and 0 <= owner < len(state.layers):
                label = f"{spec.title}   · {state.layers[owner].name}"
                mounted = "elsewhere"
            else:
                label = spec.title
                mounted = "false"
            btn.setText(label.replace("&", "&&"))
            if btn.property("mounted") != mounted:
                btn.setProperty("mounted", mounted)
                btn.style().unpolish(btn)
                btn.style().polish(btn)

    def _apply_filter(self, text: str) -> None:
        q = str(text or "").strip().lower()
        cat_hits: dict[str, int] = {c: 0 for c in TOOL_CATEGORIES}
        for spec, btn in self._item_buttons.values():
            hit = (not q) or (q in spec.title.lower()) or (q in spec.summary.lower()) or (q in spec.category.lower()) or (q in spec.key.lower())
            btn.setVisible(hit)
            if hit:
                cat_hits[spec.category] = cat_hits.get(spec.category, 0) + 1
        for cat, lbl in self._cat_labels.items():
            lbl.setVisible(cat_hits.get(cat, 0) > 0)


# ---- Reorderable Tool Card inside a Layer Tab ----


class LayerToolCard(QFrame):
    """Collapsible, reorderable tool wrapper (`▲` `▼` `✕`) inside a Layer tab."""

    move_up_requested = Signal(str)
    move_down_requested = Signal(str)
    remove_requested = Signal(str)

    def __init__(self, spec: ToolSpec, body_widget: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("LayerToolCard")
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.tool_key = spec.key
        self.body_widget = body_widget
        self._expanded = True

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        hdr = QFrame(self)
        hdr.setObjectName("LayerToolHeader")
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(6, 3, 4, 3)
        hl.setSpacing(3)

        self.btn_toggle = QPushButton(f"▾  {spec.title}".replace("&", "&&"), hdr)
        self.btn_toggle.setObjectName("LayerToolTitleBtn")
        self.btn_toggle.setCheckable(True)
        self.btn_toggle.setChecked(True)
        self.btn_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_toggle.setMinimumWidth(0)
        self.btn_toggle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_toggle.setToolTip(f"{spec.title} — {spec.summary}")
        self.btn_toggle.clicked.connect(lambda checked: self.set_expanded(checked))

        self.btn_up = QPushButton("▲", hdr)
        self.btn_down = QPushButton("▼", hdr)
        self.btn_remove = QPushButton("✕", hdr)
        for btn, tip, sig in (
            (self.btn_up, "Move tool up in this layer", self.move_up_requested),
            (self.btn_down, "Move tool down in this layer", self.move_down_requested),
            (self.btn_remove, "Remove tool from this layer", self.remove_requested),
        ):
            btn.setProperty("pipeline_tool", "true")
            btn.setFixedSize(21, 21)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _c=False, s=sig, k=spec.key: s.emit(k))

        hl.addWidget(self.btn_toggle, 1)
        hl.addWidget(self.btn_up)
        hl.addWidget(self.btn_down)
        hl.addWidget(self.btn_remove)
        root.addWidget(hdr)

        self.body_host = QFrame(self)
        self.body_host.setObjectName("SurfaceCard")
        self.body_host.setMinimumWidth(0)
        self.body_host.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.body_layout = QVBoxLayout(self.body_host)
        self.body_layout.setContentsMargins(8, 8, 8, 8)
        self.body_layout.setSpacing(6)
        self.body_layout.addWidget(body_widget)
        body_widget.show()
        root.addWidget(self.body_host)
        self._title = spec.title

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self.btn_toggle.blockSignals(True)
        self.btn_toggle.setChecked(self._expanded)
        prefix = "▾  " if self._expanded else "▸  "
        self.btn_toggle.setText(f"{prefix}{self._title}".replace("&", "&&"))
        self.btn_toggle.blockSignals(False)
        self.body_host.setVisible(self._expanded)
        if hasattr(self.body_widget, "set_expanded") and hasattr(self.body_widget, "is_expanded"):
            if self.body_widget.is_expanded() != self._expanded:
                self.body_widget.set_expanded(self._expanded, animate=False)

    def is_expanded(self) -> bool:
        return self._expanded

    def set_order_bounds(self, *, is_first: bool, is_last: bool) -> None:
        self.btn_up.setEnabled(not is_first)
        self.btn_down.setEnabled(not is_last)


class LayerHeaderBar(QFrame):
    """Per-Layer header: Layer ON/OFF switch, active layer indicator, Merge -> Tab, and Layer actions menu."""

    enabled_toggled = Signal(bool)
    merge_to_tab_requested = Signal()
    menu_requested = Signal(object)  # anchor widget

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("LayerHeaderBar")
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(7, 5, 5, 5)
        lay.setSpacing(5)

        self.chk_layer_enabled = QCheckBox("Layer active", self)
        self.chk_layer_enabled.setChecked(True)
        self.chk_layer_enabled.setMinimumWidth(0)
        self.chk_layer_enabled.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.chk_layer_enabled.setToolTip(
            "Enable or disable all structure edits & modifiers in this Layer without losing them"
        )
        self.chk_layer_enabled.toggled.connect(self.enabled_toggled.emit)

        self.btn_merge_tab = QPushButton("Merge → Tab", self)
        self.btn_merge_tab.setProperty("compact", "true")
        self.btn_merge_tab.setProperty("ghost", "true")
        self.btn_merge_tab.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_merge_tab.setToolTip(
            "Bake all active enabled Layers into a clean new document tab (preserves original history)"
        )
        self.btn_merge_tab.clicked.connect(self.merge_to_tab_requested.emit)
        self.btn_merge_tab.hide()

        self.btn_menu = QPushButton("⋯", self)
        self.btn_menu.setProperty("pipeline_tool", "true")
        self.btn_menu.setFixedSize(24, 24)
        self.btn_menu.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_menu.setToolTip("Rename layer, merge into another layer, or remove layer")
        self.btn_menu.clicked.connect(lambda _c=False: self.menu_requested.emit(self.btn_menu))

        lay.addWidget(self.chk_layer_enabled, 1)
        lay.addWidget(self.btn_merge_tab)
        lay.addWidget(self.btn_menu)

    def configure(self, name: str, *, enabled: bool, has_any_edits: bool) -> None:
        safe = str(name).replace("&", "&&")
        self.chk_layer_enabled.blockSignals(True)
        self.chk_layer_enabled.setText(f"{safe} active" if enabled else f"{safe} (OFF)")
        self.chk_layer_enabled.setChecked(bool(enabled))
        self.chk_layer_enabled.blockSignals(False)
        self.btn_merge_tab.setVisible(bool(has_any_edits))
