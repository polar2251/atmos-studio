"""Modular inspector layout model, workspace presets, and configuration popovers.

The inspector has one fixed core tab (``View``) plus up to two user-named custom module tabs
(decks). Every tool module is built once at startup and reparented between a hidden parking widget,
active deck pages, and a single temporary visitor slot without breaking window attribute bindings.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable, Mapping, Sequence

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .theme import PALETTE
from .widgets import StyledComboBox

MAX_CUSTOM_DECKS = 4
MAX_DECK_NAME_CHARS = 18
DEFAULT_PRESET_KEY = "minimal"
LAYOUT_SETTINGS_KEY = "inspector/layout_v1"
CUSTOM_PRESETS_SETTINGS_KEY = "inspector/custom_presets_v1"

TOP_BAR_VIEW_ID = 0
TOP_BAR_DECK_IDS: tuple[int, ...] = tuple(range(1, 1 + MAX_CUSTOM_DECKS))
TOP_BAR_VISITOR_ID = 1 + MAX_CUSTOM_DECKS
TOP_BAR_ADD_DECK_ID = -2
TOP_BAR_OVERFLOW_ID = -3

# Fixed 4-role inspector architecture (OVITO-style vertical collapsible sections inside each role).
ROLE_TABS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "scene",
        "Scene",
        "Display, boundary, appearance overrides, annotations, lighting & Cycles render",
        ("appearance_overrides", "annotations_findings", "studio_render"),
    ),
    (
        "pipeline",
        "Pipeline",
        "Unified L1 Structure Edit + L2 Modifier Layer Stack, Color by Property & 3D Vectors",
        ("pipeline_properties",),
    ),
    (
        "build",
        "Build",
        "Fragments, adsorbates, box packer, relax & 1D PES scan, slab builder, supercell, constraints & export",
        ("mol_builder", "structure_edit"),
    ),
    (
        "analyze",
        "Analyze",
        "Crystallography & planes, bonds & polyhedra, volumetric grids & RDF/CN/a-CNA/MSD/NEB plots",
        ("crystallography", "topology_polyhedra", "volumetric", "analysis_plots"),
    ),
)
ROLE_TAB_KEYS: tuple[str, ...] = tuple(k for k, _lbl, _tip, _mods in ROLE_TABS)
ROLE_TAB_INDEX: dict[str, int] = {k: idx for idx, k in enumerate(ROLE_TAB_KEYS)}
MODULE_TO_ROLE_INDEX: dict[str, int] = {
    "view": 0,
    **{mod: idx for idx, (_k, _lbl, _tip, mods) in enumerate(ROLE_TABS) for mod in mods},
}


@dataclass(frozen=True)
class ModuleSpec:
    """Metadata for one mountable inspector module."""

    key: str
    title: str
    summary: str
    category: str


@dataclass(frozen=True)
class DeckConfig:
    """One user-named custom module tab holding an ordered tuple of module keys."""

    name: str
    modules: tuple[str, ...] = ()


@dataclass(frozen=True)
class PresetSpec:
    """Named inspector layout preset (0..2 custom decks)."""

    key: str
    title: str
    summary: str
    decks: tuple[DeckConfig, ...]
    builtin: bool = True


MODULE_CATALOG: tuple[ModuleSpec, ...] = (
    ModuleSpec(
        "crystallography",
        "Crystallography",
        "Symmetry, Wyckoff sites & Miller lattice planes (hkl)",
        "Structure",
    ),
    ModuleSpec(
        "topology_polyhedra",
        "Bonds & Polyhedra",
        "Bond rules, polyhedra opacity & distortion / BVS inspector",
        "Structure",
    ),
    ModuleSpec(
        "structure_edit",
        "Cell & Edit",
        "Supercell / slab / fix build ops, coordinates table & export",
        "Structure",
    ),
    ModuleSpec(
        "mol_builder",
        "Molecular Builder",
        "Fragments, adsorbates, Smart Cap H, SMILES → 3D & MACE relax",
        "Structure",
    ),
    ModuleSpec(
        "volumetric",
        "Volumetric Grids",
        "Charge-density isosurfaces, 2D slices & planar averages",
        "Analyze",
    ),
    ModuleSpec(
        "pipeline_properties",
        "Pipeline & Vectors",
        "Modifier pipeline stack, color by property & 3D vectors",
        "Analyze",
    ),
    ModuleSpec(
        "analysis_plots",
        "Analysis & Plots",
        "RDF, CN histogram, a-CNA, displacement, MSD, NEB & 2-doc Δr compare",
        "Analyze",
    ),
    ModuleSpec(
        "annotations_findings",
        "Annotations & Findings",
        "Local structure findings & pinned distance / angle / caption labels",
        "Analyze",
    ),
    ModuleSpec(
        "appearance_overrides",
        "Appearance & Cutaway",
        "Z-depth fade, cutaway slice, fade/opacity, per-atom overrides & lights",
        "Studio",
    ),
    ModuleSpec(
        "studio_render",
        "Lighting & Render",
        "Key light, camera shots, bokeh, backdrop/style & Cycles render",
        "Studio",
    ),
)

MODULE_BY_KEY: dict[str, ModuleSpec] = {spec.key: spec for spec in MODULE_CATALOG}

BUILTIN_PRESETS: tuple[PresetSpec, ...] = (
    PresetSpec(
        "minimal",
        "Minimal",
        "View core only — add up to 2 custom module tabs with +",
        decks=(),
    ),
    PresetSpec(
        "catalysis",
        "Catalysis & Surface",
        "Surface building, adsorbate / MACE relax, findings & volumetric grids",
        decks=(
            DeckConfig("Build", ("structure_edit", "mol_builder")),
            DeckConfig("Inspect", ("annotations_findings", "volumetric")),
        ),
    ),
    PresetSpec(
        "crystal",
        "Crystal & Battery",
        "Space groups, (hkl) planes, polyhedra distortion, grids & vectors",
        decks=(
            DeckConfig("Crystal", ("crystallography", "topology_polyhedra")),
            DeckConfig("Fields", ("volumetric", "pipeline_properties")),
        ),
    ),
    PresetSpec(
        "md_trajectory",
        "MD & Trajectory",
        "Pipeline modifiers, property coloring, vectors, RDF/CN/a-CNA/MSD & NEB",
        decks=(
            DeckConfig("Pipeline", ("pipeline_properties", "appearance_overrides")),
            DeckConfig("Analysis", ("analysis_plots", "annotations_findings")),
        ),
    ),
    PresetSpec(
        "publication",
        "Publication Studio",
        "Overrides, cutaway, annotations, lighting, camera shots & Cycles export",
        decks=(
            DeckConfig("Scene", ("appearance_overrides", "annotations_findings")),
            DeckConfig("Render", ("studio_render",)),
        ),
    ),
)

BUILTIN_PRESET_BY_KEY: dict[str, PresetSpec] = {p.key: p for p in BUILTIN_PRESETS}

# Feature / legacy lens key -> target module key (or "view" for the core tab).
FEATURE_TO_MODULE: dict[str, str] = {
    "view": "view",
    "display": "view",
    "appearance": "view",
    "boundary": "view",
    "pbc": "view",
    "supercell": "view",
    "select": "view",
    "selection": "view",
    "symmetry": "crystallography",
    "planes": "crystallography",
    "lattice_planes": "crystallography",
    "crystallography": "crystallography",
    "topology": "topology_polyhedra",
    "bond_rules": "topology_polyhedra",
    "polyhedra": "topology_polyhedra",
    "polyhedra_inspector": "topology_polyhedra",
    "topology_polyhedra": "topology_polyhedra",
    "structure": "structure_edit",
    "structure_edit": "structure_edit",
    "build": "structure_edit",
    "build_ops": "structure_edit",
    "coordinates": "structure_edit",
    "export_structure": "structure_edit",
    "mol_builder": "mol_builder",
    "molecular_builder": "mol_builder",
    "fragments": "mol_builder",
    "smiles": "mol_builder",
    "relax": "mol_builder",
    "mace": "mol_builder",
    "volumetric": "volumetric",
    "isosurface": "volumetric",
    "isosurfaces": "volumetric",
    "volumetric_slice": "volumetric",
    "work_function": "volumetric",
    "analyze": "analysis_plots",
    "pipeline": "pipeline_properties",
    "pipeline_properties": "pipeline_properties",
    "color_by": "pipeline_properties",
    "vectors": "pipeline_properties",
    "annotations_findings": "annotations_findings",
    "findings": "annotations_findings",
    "annotations": "annotations_findings",
    "appearance_overrides": "appearance_overrides",
    "cutaway": "appearance_overrides",
    "slicing": "appearance_overrides",
    "fade": "appearance_overrides",
    "visibility": "appearance_overrides",
    "per_atom": "appearance_overrides",
    "lights": "appearance_overrides",
    "atom_lights": "appearance_overrides",
    "studio": "studio_render",
    "studio_render": "studio_render",
    "lighting": "studio_render",
    "scene": "studio_render",
    "camera": "studio_render",
    "bokeh": "studio_render",
    "render": "studio_render",
    "export": "studio_render",
    "analysis_plots": "analysis_plots",
    "analysis": "analysis_plots",
    "rdf": "analysis_plots",
    "cn": "analysis_plots",
    "acna": "analysis_plots",
    "displacement": "analysis_plots",
    "msd": "analysis_plots",
    "neb": "analysis_plots",
    "compare": "analysis_plots",
}


def resolve_feature_module(feature: Any) -> str:
    """Resolve a feature id, module key, or legacy lens name to ``'view'`` or a module key."""
    key = str(feature or "").strip().lower()
    if key in MODULE_BY_KEY:
        return key
    return FEATURE_TO_MODULE.get(key, "view")


def _clean_deck_name(name: Any, fallback_index: int) -> str:
    text = " ".join(str(name or "").split()).strip()
    if not text:
        return f"Module {fallback_index + 1}"
    return text[:MAX_DECK_NAME_CHARS]


def _normalize_decks(raw_decks: Sequence[DeckConfig]) -> tuple[DeckConfig, ...]:
    seen: set[str] = set()
    cleaned: list[DeckConfig] = []
    for raw in raw_decks:
        if len(cleaned) >= MAX_CUSTOM_DECKS:
            break
        mods: list[str] = []
        for m in raw.modules:
            key = str(m or "").strip()
            if key in MODULE_BY_KEY and key not in seen:
                seen.add(key)
                mods.append(key)
        cleaned.append(DeckConfig(_clean_deck_name(raw.name, len(cleaned)), tuple(mods)))
    return tuple(cleaned)


@dataclass
class InspectorLayoutState:
    """Serializable state of the inspector's custom module tabs (0..2 decks)."""

    preset: str = DEFAULT_PRESET_KEY
    decks: tuple[DeckConfig, ...] = ()

    def __post_init__(self) -> None:
        self.preset = str(self.preset or DEFAULT_PRESET_KEY).strip() or DEFAULT_PRESET_KEY
        self.decks = _normalize_decks(self.decks)

    def copy(self) -> "InspectorLayoutState":
        return InspectorLayoutState(preset=self.preset, decks=tuple(self.decks))

    def deck_index_of(self, module_key: str) -> int | None:
        for idx, deck in enumerate(self.decks):
            if module_key in deck.modules:
                return idx
        return None

    def mounted_modules(self) -> set[str]:
        return {m for d in self.decks for m in d.modules}

    def can_add_deck(self) -> bool:
        return len(self.decks) < MAX_CUSTOM_DECKS

    def apply_preset(self, preset_key: str, custom_presets: Sequence[PresetSpec] = ()) -> bool:
        all_map: dict[str, PresetSpec] = {p.key: p for p in BUILTIN_PRESETS}
        for cp in custom_presets:
            all_map[cp.key] = cp
        spec = all_map.get(str(preset_key or "").strip())
        if spec is None:
            return False
        self.preset = spec.key
        self.decks = _normalize_decks(spec.decks)
        return True

    def add_deck(self, name: str | None = None, modules: Sequence[str] = ()) -> int | None:
        if not self.can_add_deck():
            return None
        existing_mods = self.mounted_modules()
        new_mods: list[str] = []
        for m in modules:
            if m in MODULE_BY_KEY and m not in existing_mods and m not in new_mods:
                new_mods.append(m)
        idx = len(self.decks)
        label = _clean_deck_name(name, idx)
        self.decks = self.decks + (DeckConfig(label, tuple(new_mods)),)
        self.preset = "custom"
        return idx

    def remove_deck(self, deck_idx: int) -> bool:
        if not (0 <= deck_idx < len(self.decks)):
            return False
        self.decks = tuple(d for i, d in enumerate(self.decks) if i != deck_idx)
        self.preset = DEFAULT_PRESET_KEY if not self.decks else "custom"
        return True

    def rename_deck(self, deck_idx: int, name: str) -> bool:
        if not (0 <= deck_idx < len(self.decks)):
            return False
        cleaned = _clean_deck_name(name, deck_idx)
        if cleaned == self.decks[deck_idx].name:
            return False
        decks = list(self.decks)
        decks[deck_idx] = DeckConfig(cleaned, decks[deck_idx].modules)
        self.decks = tuple(decks)
        self.preset = "custom"
        return True

    def add_module(self, deck_idx: int, module_key: str) -> tuple[bool, int | None]:
        """Mount *module_key* in *deck_idx*. Moves it if mounted in another deck.

        Returns ``(changed, moved_from_deck_idx)``.
        """
        if module_key not in MODULE_BY_KEY or not (0 <= deck_idx < len(self.decks)):
            return False, None
        prev_idx = self.deck_index_of(module_key)
        if prev_idx == deck_idx:
            return False, None
        decks = list(self.decks)
        if prev_idx is not None:
            prev_deck = decks[prev_idx]
            decks[prev_idx] = DeckConfig(prev_deck.name, tuple(m for m in prev_deck.modules if m != module_key))
        target = decks[deck_idx]
        decks[deck_idx] = DeckConfig(target.name, target.modules + (module_key,))
        self.decks = tuple(decks)
        self.preset = "custom"
        return True, prev_idx

    def remove_module(self, deck_idx: int, module_key: str) -> bool:
        if not (0 <= deck_idx < len(self.decks)):
            return False
        deck = self.decks[deck_idx]
        if module_key not in deck.modules:
            return False
        decks = list(self.decks)
        decks[deck_idx] = DeckConfig(deck.name, tuple(m for m in deck.modules if m != module_key))
        self.decks = tuple(decks)
        self.preset = "custom"
        return True

    def move_module(self, deck_idx: int, module_key: str, delta: int) -> bool:
        if not (0 <= deck_idx < len(self.decks)) or delta == 0:
            return False
        mods = list(self.decks[deck_idx].modules)
        if module_key not in mods:
            return False
        pos = mods.index(module_key)
        nxt = max(0, min(len(mods) - 1, pos + int(delta)))
        if nxt == pos:
            return False
        mods.insert(nxt, mods.pop(pos))
        decks = list(self.decks)
        decks[deck_idx] = DeckConfig(decks[deck_idx].name, tuple(mods))
        self.decks = tuple(decks)
        self.preset = "custom"
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "preset": self.preset,
            "decks": [{"name": d.name, "modules": list(d.modules)} for d in self.decks],
        }

    @classmethod
    def from_dict(cls, data: Any) -> "InspectorLayoutState":
        if not isinstance(data, Mapping):
            return cls(preset=DEFAULT_PRESET_KEY, decks=())
        raw_preset = str(data.get("preset") or DEFAULT_PRESET_KEY).strip() or DEFAULT_PRESET_KEY
        raw_decks = data.get("decks")
        if not isinstance(raw_decks, list):
            if raw_preset in BUILTIN_PRESET_BY_KEY:
                spec = BUILTIN_PRESET_BY_KEY[raw_preset]
                return cls(preset=spec.key, decks=spec.decks)
            return cls(preset=DEFAULT_PRESET_KEY, decks=())
        parsed: list[DeckConfig] = []
        for idx, item in enumerate(raw_decks[:MAX_CUSTOM_DECKS]):
            if not isinstance(item, Mapping):
                continue
            name = _clean_deck_name(item.get("name"), idx)
            mods_raw = item.get("modules")
            mods = tuple(str(m) for m in mods_raw) if isinstance(mods_raw, (list, tuple)) else ()
            parsed.append(DeckConfig(name, mods))
        return cls(preset=raw_preset, decks=tuple(parsed))


def module_choices_for_deck(state: InspectorLayoutState, deck_idx: int) -> tuple[list[ModuleSpec], list[tuple[ModuleSpec, str]]]:
    """Return ``(unmounted_specs, [(spec, other_deck_name), ...])`` eligible to mount in *deck_idx*."""
    unmounted: list[ModuleSpec] = []
    elsewhere: list[tuple[ModuleSpec, str]] = []
    for spec in MODULE_CATALOG:
        owner = state.deck_index_of(spec.key)
        if owner == deck_idx:
            continue
        if owner is None:
            unmounted.append(spec)
        else:
            elsewhere.append((spec, state.decks[owner].name))
    return unmounted, elsewhere


def serialize_custom_presets(presets: Sequence[PresetSpec]) -> str:
    payload = [
        {
            "key": p.key,
            "title": p.title,
            "decks": [{"name": d.name, "modules": list(d.modules)} for d in p.decks],
        }
        for p in presets
        if not p.builtin
    ]
    return json.dumps(payload, ensure_ascii=False)


def deserialize_custom_presets(raw: Any) -> list[PresetSpec]:
    if not raw:
        return []
    try:
        data = json.loads(str(raw)) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    out: list[PresetSpec] = []
    seen_keys: set[str] = set(BUILTIN_PRESET_BY_KEY.keys()) | {"custom"}
    for item in data:
        if not isinstance(item, Mapping):
            continue
        title = " ".join(str(item.get("title") or "").split()).strip()[:28]
        if not title:
            continue
        key = str(item.get("key") or f"user:{title.lower().replace(' ', '_')}").strip()
        if not key or not key.startswith("user:") or key in seen_keys:
            continue
        raw_decks = item.get("decks")
        decks: list[DeckConfig] = []
        if isinstance(raw_decks, list):
            for idx, d in enumerate(raw_decks[:MAX_CUSTOM_DECKS]):
                if not isinstance(d, Mapping):
                    continue
                mods_raw = d.get("modules")
                mods = tuple(str(m) for m in mods_raw) if isinstance(mods_raw, (list, tuple)) else ()
                decks.append(DeckConfig(_clean_deck_name(d.get("name"), idx), mods))
        seen_keys.add(key)
        out.append(PresetSpec(key=key, title=title, summary="Custom workspace preset", decks=_normalize_decks(decks), builtin=False))
    return out


def load_inspector_layout(settings: Any) -> InspectorLayoutState:
    if settings is None:
        return InspectorLayoutState()
    raw = settings.value(LAYOUT_SETTINGS_KEY, "")
    if not raw:
        return InspectorLayoutState()
    try:
        data = json.loads(str(raw))
    except (TypeError, ValueError):
        return InspectorLayoutState()
    return InspectorLayoutState.from_dict(data)


def save_inspector_layout(settings: Any, state: InspectorLayoutState) -> None:
    if settings is None:
        return
    settings.setValue(LAYOUT_SETTINGS_KEY, json.dumps(state.to_dict(), ensure_ascii=False))


def load_custom_presets(settings: Any) -> list[PresetSpec]:
    if settings is None:
        return []
    return deserialize_custom_presets(settings.value(CUSTOM_PRESETS_SETTINGS_KEY, ""))


def save_custom_presets(settings: Any, presets: Sequence[PresetSpec]) -> None:
    if settings is None:
        return
    settings.setValue(CUSTOM_PRESETS_SETTINGS_KEY, serialize_custom_presets(presets))


# ---- UI Widgets ----

_VISITOR_QSS = (
    f"QFrame#VisitorHeaderBar {{ background-color: {PALETTE['card']}; border: 1px solid {PALETTE['border_accent']}; border-radius: 7px; }}"
    f"QLabel#VisitorTitle {{ color: {PALETTE['accent_text']}; font-size: 11px; font-weight: 600; background: transparent; }}"
    f"QPushButton#VisitorBtn {{ background-color: {PALETTE['surface']}; color: {PALETTE['text']}; border: 1px solid {PALETTE['border_strong']}; border-radius: 5px; font-size: 11px; padding: 2px 7px; }}"
    f"QPushButton#VisitorBtn:hover {{ background-color: {PALETTE['surface_hover']}; border: 1px solid {PALETTE['hover_ring']}; }}"
    f"QPushButton#VisitorClose {{ background-color: transparent; color: {PALETTE['text_muted']}; border: 1px solid transparent; border-radius: 4px; font-size: 12px; padding: 0px; }}"
    f"QPushButton#VisitorClose:hover {{ background-color: {PALETTE['surface_hover']}; color: {PALETTE['text']}; }}"
)


class VisitorHeaderBar(QFrame):
    """Banner atop the temporary Visitor page offering one-click pinning into a deck or closing."""

    pin_to_deck_requested = Signal(int)  # 0 or 1, or -1 to create a new deck
    close_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("VisitorHeaderBar")
        self.setStyleSheet(_VISITOR_QSS)
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(5)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)
        self.lbl_title = QLabel("Temporary", self)
        self.lbl_title.setObjectName("VisitorTitle")
        self.lbl_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.btn_close = QPushButton("×", self)
        self.btn_close.setObjectName("VisitorClose")
        self.btn_close.setFixedSize(20, 20)
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.setToolTip("Close temporary module tab")
        self.btn_close.clicked.connect(self.close_requested.emit)
        top.addWidget(self.lbl_title, 1)
        top.addWidget(self.btn_close, 0)
        root.addLayout(top)

        self._btn_row = QHBoxLayout()
        self._btn_row.setContentsMargins(0, 0, 0, 0)
        self._btn_row.setSpacing(4)
        self._pin_buttons: list[QPushButton] = []
        root.addLayout(self._btn_row)

    def configure(self, module_title: str, deck_names: Sequence[str], can_add_deck: bool) -> None:
        self.lbl_title.setText(f"Temporary · {module_title}")
        while self._btn_row.count():
            item = self._btn_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._pin_buttons.clear()
        fm = QFontMetrics(self.font())
        for idx, name in enumerate(deck_names):
            full_lbl = f"Pin → {name}"
            btn = QPushButton(fm.elidedText(full_lbl, Qt.TextElideMode.ElideRight, 118).replace("&", "&&"), self)
            btn.setObjectName("VisitorBtn")
            btn.setToolTip(full_lbl)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(lambda _c=False, i=idx: self.pin_to_deck_requested.emit(i))
            self._btn_row.addWidget(btn, 1)
            self._pin_buttons.append(btn)
        if can_add_deck:
            btn_new = QPushButton("+ Pin as Tab", self)
            btn_new.setObjectName("VisitorBtn")
            btn_new.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_new.setMinimumWidth(0)
            btn_new.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn_new.clicked.connect(lambda _c=False: self.pin_to_deck_requested.emit(-1))
            self._btn_row.addWidget(btn_new, 1)
            self._pin_buttons.append(btn_new)


_MANAGER_QSS = (
    f"QFrame#ModuleManagerPopover {{ background-color: {PALETTE['panel']}; border: 1px solid {PALETTE['border_strong']}; border-radius: 10px; }}"
    f"QLabel#MmTitle {{ color: {PALETTE['text']}; font-size: 13px; font-weight: 600; background: transparent; }}"
    f"QLabel#MmSection {{ color: {PALETTE['text_muted']}; font-size: 11px; font-weight: 600; letter-spacing: 0.4px; background: transparent; }}"
    f"QLabel#MmHint {{ color: {PALETTE['text_muted']}; font-size: 11px; background: transparent; }}"
    f"QFrame#MmDeckCard {{ background-color: {PALETTE['well']}; border: 1px solid {PALETTE['border']}; border-radius: 7px; }}"
    f"QLineEdit#MmDeckName {{ background-color: {PALETTE['card']}; color: {PALETTE['text']}; border: 1px solid {PALETTE['border_strong']}; border-radius: 5px; padding: 2px 6px; font-size: 12px; font-weight: 600; }}"
    f"QLabel#MmModRow {{ color: {PALETTE['text']}; font-size: 12px; background: transparent; }}"
    f"QPushButton#MmIconBtn {{ background-color: transparent; color: {PALETTE['text_muted']}; border: 1px solid transparent; border-radius: 4px; font-size: 11px; padding: 0px; }}"
    f"QPushButton#MmIconBtn:hover {{ background-color: {PALETTE['surface_hover']}; border: 1px solid {PALETTE['hover_ring']}; color: {PALETTE['text']}; }}"
    f"QPushButton#MmIconBtn:disabled {{ color: {PALETTE['text_disabled']}; }}"
    f"QPushButton#MmBtn {{ background-color: {PALETTE['surface']}; color: {PALETTE['text']}; border: 1px solid {PALETTE['border_strong']}; border-radius: 6px; font-size: 11px; padding: 4px 8px; }}"
    f"QPushButton#MmBtn:hover {{ background-color: {PALETTE['surface_hover']}; border: 1px solid {PALETTE['hover_ring']}; }}"
    f"QPushButton#MmBtn:disabled {{ color: {PALETTE['text_disabled']}; }}"
    f"QPushButton#MmPrimary {{ background-color: {PALETTE['accent']}; color: {PALETTE['text']}; border: 1px solid {PALETTE['border_accent']}; border-radius: 6px; font-size: 11px; font-weight: 600; padding: 4px 10px; }}"
    f"QPushButton#MmPrimary:hover {{ background-color: {PALETTE['accent_hover']}; }}"
    f"QScrollArea#MmScroll {{ background: transparent; border: none; }}"
    f"QWidget#MmScrollBody {{ background: transparent; }}"
)


class ModuleManagerPopover(QFrame):
    """Popup for switching workspace presets and configuring the 0..2 custom module tabs."""

    def __init__(
        self,
        *,
        get_state: Callable[[], InspectorLayoutState],
        get_custom_presets: Callable[[], list[PresetSpec]],
        on_apply_preset: Callable[[str], None],
        on_save_preset: Callable[[str], None],
        on_delete_preset: Callable[[str], None],
        on_add_deck: Callable[[], None],
        on_remove_deck: Callable[[int], None],
        on_rename_deck: Callable[[int, str], None],
        on_add_module: Callable[[int, str], None],
        on_remove_module: Callable[[int, str], None],
        on_move_module: Callable[[int, str, int], None],
        on_reopen: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoMouseReplay, True)
        self._get_state = get_state
        self._get_custom_presets = get_custom_presets
        self._on_apply_preset = on_apply_preset
        self._on_save_preset = on_save_preset
        self._on_delete_preset = on_delete_preset
        self._on_add_deck = on_add_deck
        self._on_remove_deck = on_remove_deck
        self._on_rename_deck = on_rename_deck
        self._on_add_module = on_add_module
        self._on_remove_module = on_remove_module
        self._on_move_module = on_move_module
        self._on_reopen = on_reopen
        self._syncing = False

        self.setObjectName("ModuleManagerPopover")
        self.setFixedWidth(356)
        self.setStyleSheet(_MANAGER_QSS)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        lbl_t = QLabel("Inspector Modules & Presets", self)
        lbl_t.setObjectName("MmTitle")
        btn_x = QPushButton("×", self)
        btn_x.setObjectName("MmIconBtn")
        btn_x.setFixedSize(22, 22)
        btn_x.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_x.clicked.connect(self.close)
        hdr.addWidget(lbl_t, 1)
        hdr.addWidget(btn_x, 0)
        root.addLayout(hdr)

        lbl_p = QLabel("WORKSPACE PRESET", self)
        lbl_p.setObjectName("MmSection")
        root.addWidget(lbl_p)

        preset_row = QHBoxLayout()
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.setSpacing(4)
        self.combo_preset = StyledComboBox(self)
        self.combo_preset.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_preset.setMinimumContentsLength(10)
        self.combo_preset.currentIndexChanged.connect(self._handle_preset_changed)
        self.btn_save_preset = QPushButton("Save…", self)
        self.btn_save_preset.setObjectName("MmBtn")
        self.btn_save_preset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save_preset.setToolTip("Save the current module tabs as a named custom preset")
        self.btn_save_preset.clicked.connect(self._handle_save_preset)
        self.btn_del_preset = QPushButton("Del", self)
        self.btn_del_preset.setObjectName("MmBtn")
        self.btn_del_preset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_del_preset.setToolTip("Delete selected custom preset")
        self.btn_del_preset.clicked.connect(self._handle_delete_preset)
        preset_row.addWidget(self.combo_preset, 1)
        preset_row.addWidget(self.btn_save_preset, 0)
        preset_row.addWidget(self.btn_del_preset, 0)
        root.addLayout(preset_row)

        self.lbl_preset_summary = QLabel("", self)
        self.lbl_preset_summary.setObjectName("MmHint")
        self.lbl_preset_summary.setWordWrap(True)
        root.addWidget(self.lbl_preset_summary)

        deck_hdr = QHBoxLayout()
        deck_hdr.setContentsMargins(0, 2, 0, 0)
        self.lbl_decks_hdr = QLabel("CUSTOM MODULE TABS (0/2)", self)
        self.lbl_decks_hdr.setObjectName("MmSection")
        self.btn_add_deck = QPushButton("+ Add Tab", self)
        self.btn_add_deck.setObjectName("MmBtn")
        self.btn_add_deck.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add_deck.clicked.connect(self._handle_add_deck)
        deck_hdr.addWidget(self.lbl_decks_hdr, 1)
        deck_hdr.addWidget(self.btn_add_deck, 0)
        root.addLayout(deck_hdr)

        scroll = QScrollArea(self)
        scroll.setObjectName("MmScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMaximumHeight(310)
        self._decks_body = QWidget(scroll)
        self._decks_body.setObjectName("MmScrollBody")
        self._decks_layout = QVBoxLayout(self._decks_body)
        self._decks_layout.setContentsMargins(0, 0, 2, 0)
        self._decks_layout.setSpacing(6)
        scroll.setWidget(self._decks_body)
        root.addWidget(scroll)

        foot = QHBoxLayout()
        foot.setContentsMargins(0, 2, 0, 0)
        foot.setSpacing(6)
        self.btn_reset_minimal = QPushButton("Reset Minimal", self)
        self.btn_reset_minimal.setObjectName("MmBtn")
        self.btn_reset_minimal.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_minimal.clicked.connect(lambda: (self._on_apply_preset(DEFAULT_PRESET_KEY), self.refresh()))
        self.btn_done = QPushButton("Done", self)
        self.btn_done.setObjectName("MmPrimary")
        self.btn_done.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_done.clicked.connect(self.close)
        foot.addWidget(self.btn_reset_minimal)
        foot.addStretch(1)
        foot.addWidget(self.btn_done)
        root.addLayout(foot)

        self.refresh()

    def keyPressEvent(self, event: Any) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            event.accept()
            return
        super().keyPressEvent(event)

    def _all_presets(self) -> list[PresetSpec]:
        return list(BUILTIN_PRESETS) + list(self._get_custom_presets())

    def refresh(self) -> None:
        self._syncing = True
        try:
            state = self._get_state()
            presets = self._all_presets()
            preset_map = {p.key: p for p in presets}

            self.combo_preset.clear()
            for p in BUILTIN_PRESETS:
                self.combo_preset.addItem(p.title, p.key)
            customs = self._get_custom_presets()
            if customs:
                self.combo_preset.insertSeparator(self.combo_preset.count())
                for cp in customs:
                    self.combo_preset.addItem(f"★ {cp.title}", cp.key)
            if state.preset == "custom" or state.preset not in preset_map:
                self.combo_preset.insertSeparator(self.combo_preset.count())
                self.combo_preset.addItem("Custom (unsaved)", "custom")
                self.combo_preset.setCurrentIndex(self.combo_preset.count() - 1)
                self.lbl_preset_summary.setText("Modified layout — click Save… to keep as a reusable preset.")
                self.btn_del_preset.setEnabled(False)
            else:
                idx = self.combo_preset.findData(state.preset)
                if idx >= 0:
                    self.combo_preset.setCurrentIndex(idx)
                spec = preset_map[state.preset]
                self.lbl_preset_summary.setText(spec.summary)
                self.btn_del_preset.setEnabled(not spec.builtin)

            self.lbl_decks_hdr.setText(f"CUSTOM MODULE TABS ({len(state.decks)}/{MAX_CUSTOM_DECKS})")
            self.btn_add_deck.setEnabled(state.can_add_deck())

            while self._decks_layout.count():
                item = self._decks_layout.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()

            if not state.decks:
                empty = QLabel("No custom module tabs yet. Click '+ Add Tab' or choose a preset above.", self._decks_body)
                empty.setObjectName("MmHint")
                empty.setWordWrap(True)
                self._decks_layout.addWidget(empty)
            else:
                for d_idx, deck in enumerate(state.decks):
                    self._decks_layout.addWidget(self._build_deck_card(d_idx, deck, state))
            self._decks_layout.addStretch(1)
        finally:
            self._syncing = False
        self.adjustSize()

    def _build_deck_card(self, deck_idx: int, deck: DeckConfig, state: InspectorLayoutState) -> QFrame:
        card = QFrame(self._decks_body)
        card.setObjectName("MmDeckCard")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(8, 7, 8, 7)
        cl.setSpacing(5)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)
        edit_name = QLineEdit(deck.name, card)
        edit_name.setObjectName("MmDeckName")
        edit_name.setMaxLength(MAX_DECK_NAME_CHARS)
        edit_name.setPlaceholderText(f"Module {deck_idx + 1}")
        edit_name.editingFinished.connect(lambda i=deck_idx, e=edit_name: self._handle_rename_deck(i, e.text()))
        btn_rm_deck = QPushButton("×", card)
        btn_rm_deck.setObjectName("MmIconBtn")
        btn_rm_deck.setFixedSize(22, 22)
        btn_rm_deck.setToolTip("Close this custom module tab")
        btn_rm_deck.clicked.connect(lambda _c=False, i=deck_idx: (self._on_remove_deck(i), self.refresh()))
        top.addWidget(edit_name, 1)
        top.addWidget(btn_rm_deck, 0)
        cl.addLayout(top)

        if not deck.modules:
            lbl_e = QLabel("Empty tab — add modules below.", card)
            lbl_e.setObjectName("MmHint")
            cl.addWidget(lbl_e)
        else:
            for pos, mod_key in enumerate(deck.modules):
                spec = MODULE_BY_KEY.get(mod_key)
                if spec is None:
                    continue
                row = QHBoxLayout()
                row.setContentsMargins(2, 0, 0, 0)
                row.setSpacing(3)
                lbl = QLabel(spec.title, card)
                lbl.setObjectName("MmModRow")
                lbl.setToolTip(spec.summary)
                lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
                btn_up = QPushButton("↑", card)
                btn_up.setObjectName("MmIconBtn")
                btn_up.setFixedSize(20, 20)
                btn_up.setEnabled(pos > 0)
                btn_up.clicked.connect(lambda _c=False, i=deck_idx, k=mod_key: (self._on_move_module(i, k, -1), self.refresh()))
                btn_dn = QPushButton("↓", card)
                btn_dn.setObjectName("MmIconBtn")
                btn_dn.setFixedSize(20, 20)
                btn_dn.setEnabled(pos < len(deck.modules) - 1)
                btn_dn.clicked.connect(lambda _c=False, i=deck_idx, k=mod_key: (self._on_move_module(i, k, +1), self.refresh()))
                btn_del = QPushButton("×", card)
                btn_del.setObjectName("MmIconBtn")
                btn_del.setFixedSize(20, 20)
                btn_del.clicked.connect(lambda _c=False, i=deck_idx, k=mod_key: (self._on_remove_module(i, k), self.refresh()))
                row.addWidget(lbl, 1)
                row.addWidget(btn_up)
                row.addWidget(btn_dn)
                row.addWidget(btn_del)
                cl.addLayout(row)

        add_row = QHBoxLayout()
        add_row.setContentsMargins(0, 2, 0, 0)
        add_row.setSpacing(4)
        combo_add = StyledComboBox(card)
        combo_add.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo_add.setMinimumContentsLength(10)
        combo_add.addItem("+ Add module…", "")
        unmounted, elsewhere = module_choices_for_deck(state, deck_idx)
        for spec in unmounted:
            combo_add.addItem(spec.title, spec.key)
            combo_add.setItemData(combo_add.count() - 1, spec.summary, Qt.ItemDataRole.ToolTipRole)
        for spec, owner_name in elsewhere:
            combo_add.addItem(f"{spec.title} (in {owner_name})", spec.key)
            combo_add.setItemData(combo_add.count() - 1, spec.summary, Qt.ItemDataRole.ToolTipRole)
        combo_add.currentIndexChanged.connect(
            lambda _ix, i=deck_idx, cb=combo_add: self._handle_add_module_pick(i, cb)
        )
        add_row.addWidget(combo_add, 1)
        cl.addLayout(add_row)
        return card

    def _handle_preset_changed(self, _index: int) -> None:
        if self._syncing:
            return
        key = str(self.combo_preset.currentData() or "")
        if key and key != "custom":
            self._on_apply_preset(key)
            self.refresh()

    def _handle_save_preset(self) -> None:
        owner = self.parentWidget()
        reopen = self._on_reopen
        on_save = self._on_save_preset
        self.close()
        name, ok = QInputDialog.getText(owner, "Save Workspace Preset", "Preset name:")
        if ok and name.strip():
            on_save(name.strip())
        if callable(reopen):
            QTimer.singleShot(0, reopen)

    def _handle_delete_preset(self) -> None:
        key = str(self.combo_preset.currentData() or "")
        if key and key not in BUILTIN_PRESET_BY_KEY and key != "custom":
            self._on_delete_preset(key)
            self.refresh()

    def _handle_add_deck(self) -> None:
        self._on_add_deck()
        self.refresh()

    def _handle_rename_deck(self, deck_idx: int, text: str) -> None:
        if self._syncing:
            return
        self._on_rename_deck(deck_idx, text)
        QTimer.singleShot(0, self, self.refresh)

    def _handle_add_module_pick(self, deck_idx: int, combo: QComboBox) -> None:
        if self._syncing:
            return
        mod_key = str(combo.currentData() or "")
        if mod_key:
            self._on_add_module(deck_idx, mod_key)
            self.refresh()
