"""Modular inspector layout model and workspace presets (pure Python)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Mapping, Sequence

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


