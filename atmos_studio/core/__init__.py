"""UI-agnostic core business logic for ATMOS Studio."""

from atmos_studio.core.agent_log import (
    agent_log_dir,
    append_agent_log,
    current_agent_log_path,
    format_agent_log_text,
    read_recent_agent_logs,
)
from atmos_studio.core.agent_context import (
    STUDIO_AGENT_STATIC_PREFIX,
    VISION_MODES,
    build_compact_studio_prompt,
    compact_scene_state,
    estimate_prompt_tokens,
    needs_visual_snapshot,
    summarize_action_diff,
)
from atmos_studio.core.agent_client import (
    AiProviderInfo,
    build_ai_prompt,
    check_provider_auth,
    clear_gemini_tier_cache,
    discover_ai_providers,
    extract_recommended_alt_model,
    launch_provider_login,
    load_saved_ai_keys,
    load_studio_agent_skill,
    parse_ai_response,
    probe_providers_auth,
    run_agent_turn,
    save_ai_key,
    translate_cli_to_actions,
    validate_ai_actions_payload,
)
from atmos_studio.core.clipboard import copy_pil_image_to_clipboard, open_folder
from atmos_studio.core.config import (
    JOURNAL_PRESETS,
    MATERIAL_FINISH_PRESETS,
    REPORT_EMAIL,
    REPORT_GITHUB_ISSUES_URL,
    GuiRenderConfig,
    build_bug_report_payload,
    build_render_cli_args,
    composite_rgba_background,
    compute_preview_resolution,
    compute_state_diff_summary,
    embed_png_dpi,
    extract_input_path,
    format_input_display,
    gui_session_path,
    inspect_structure_summary,
    load_gui_session,
    parse_cycles_sample_progress,
    resolve_batch_output_paths,
    save_gui_session,
    select_path_strip_indices,
    validate_gui_config,
)
from atmos_studio.core.composer import (
    collect_panel_candidates,
    compose_multipanel_figure,
    compose_top_side_figure,
    select_key_panels,
)
from atmos_studio.core.diagnostics import classify_system, diagnose_structure
from atmos_studio.core.fragments import (
    CATEGORIES as FRAGMENT_CATEGORIES,
    Fragment,
    fragment_charge_warning,
    get_fragment,
    list_fragments,
)
from atmos_studio.core.director import (
    MAX_DIRECTOR_ROUNDS,
    build_director_critique_prompt,
    build_director_initial_prompt,
    build_guide_proposal_prompt,
    compose_side_by_side_comparison,
    parse_director_actions,
)
from atmos_studio.core.history import UndoHistory
from atmos_studio.core.look import (
    build_auto_style,
    live_sync_path,
    run_look,
    write_live_sync_trigger,
)
from atmos_studio.core.patch import (
    PatchError,
    apply_patch_expressions,
    atomic_write_json,
    format_fuzzy_hint,
    fuzzy_suggest,
    looks_like_patch_command,
    parse_patch_expressions,
)
from atmos_studio.core.measurements import (
    auto_detect_adsorbate_indices,
    compute_adsorbate_spotlight_alphas,
    compute_atom_alphas,
    compute_atom_radius_scales,
    compute_depth_fade_alphas,
    compute_selection_measurement,
    find_neighbor_atoms,
    parse_cli_annotation_specs,
    summarize_structure_geometry,
)
from atmos_studio.core.preview_worker import BlenderPreviewWorker
from atmos_studio.core.profile import (
    DEFAULT_RESEARCH_PROFILE,
    MAX_PROFILE_PROMPT_CHARS,
    _FIELD_MAX_CHARS as PROFILE_FIELD_MAX_CHARS,
    _normalize_profile as normalize_research_profile,
    format_profile_prompt_block,
    has_research_profile_content,
    load_research_profile,
    record_preference_event,
    research_profile_path,
    reset_learned_preferences,
    save_research_profile,
    summarize_learned_preferences,
)
from atmos_studio.core.schema import (
    SCHEMA_VERSION,
    SchemaValidationError,
    load_schema,
    upgrade_legacy_dict,
    validate_dict,
    validate_file,
    validate_style_dict,
    validate_view_dict,
)
from atmos_studio.core.semantic_query import (
    analyze_structure_semantics,
    build_guided_proposals,
    compute_coordination_numbers,
    query_atoms,
)
from atmos_studio.core.spatial import (
    build_selection_anchor,
    build_spatial_feedback,
    build_variant_presets,
    compute_changed_atom_indices,
    read_spatial_selection,
    spatial_selection_path,
    write_spatial_selection,
)
from atmos_studio.core.isosurface import (
    BOHR_TO_ANGSTROM,
    DEFAULT_ISO_ALPHA,
    DEFAULT_ISO_NEG_COLOR,
    DEFAULT_ISO_POS_COLOR,
    ISO_FORMATS,
    ISO_STYLES,
    ISO_STYLE_PRESETS,
    VolumetricGrid,
    apply_iso_spec_overrides,
    compute_two_sided_layer_alpha,
    decode_isosurface_mesh_payload,
    encode_isosurface_mesh_payload,
    extract_isosurface_mesh,
    extract_isosurfaces_from_grid,
    infer_volumetric_format,
    is_volumetric_file,
    load_volumetric_grid,
    parse_cube_text,
    parse_vasp_grid_text,
    resolve_effective_isovalue,
    resolve_iso_style_params,
    select_style_iso_specs,
    tile_isosurface_meshes,
)
from atmos_studio.core.vectors import (
    DEFAULT_MAGMOM_COLOR,
    DEFAULT_VECTOR_COLOR,
    VECTOR_ANCHORS,
    VECTOR_COLORMAPS,
    VECTOR_NORMALIZATIONS,
    VectorArrowSpec,
    coerce_vector_array_f64,
    compute_vector_arrows,
    compute_vector_arrows_spec,
    resolve_vector_field_from_structure,
    sample_colormap_hex,
)

# The molecular builder imports ``atmos_studio.convert``, which imports this package, so its names
# are resolved on first access instead of at package import.
_BUILDER_EXPORTS = frozenset({
    "BUILDER_ACTIONS",
    "SITE_KINDS",
    "CapHPlan",
    "FragmentPlan",
    "GeometryEditPlan",
    "SurfaceSite",
    "detect_surface_sites",
    "expand_builder_op",
    "plan_adsorbate_placement",
    "plan_cap_hydrogens",
    "plan_declash",
    "plan_graft_fragment",
    "plan_place_fragment",
    "plan_set_angle",
    "plan_set_dihedral",
    "plan_set_distance",
})
# The relax worker module is loaded on first use as well (it runs RDKit / MACE in a subprocess).
_RELAX_EXPORTS = frozenset({
    "MACE_FOUNDATION_MODELS",
    "MAX_SCAN_STEPS",
    "MLIP_BACKENDS",
    "RELAX_BACKENDS",
    "SCAN_ATOM_COUNTS",
    "SCAN_KINDS",
    "SCAN_UNITS",
    "MaceModelInfo",
    "RelaxResult",
    "RelaxWorkerError",
    "ScanResult",
    "Smiles3DResult",
    "WorkerProbeResult",
    "build_smiles_3d",
    "inspect_mace_model",
    "probe_relax_backends",
    "resolve_worker_python",
    "run_constrained_scan",
    "run_quick_relax",
})

_PACKER_EXPORTS = frozenset({
    "DEFAULT_TOLERANCE_A",
    "MAX_PACK_ATOMS",
    "PackCancelledError",
    "PackComponent",
    "PackResult",
    "estimate_box_length_from_density",
    "find_packmol_executable",
    "pack_into_structure",
    "pack_new_box",
})


_FRAME_STORE_EXPORTS = frozenset({
    "FrameStore",
    "FrameSummary",
    "summarize_frame",
    "unwrap_trajectory_positions",
})
_ANALYSIS_EXPORTS = frozenset({
    "ACNA_LABELS",
    "AcnaResult",
    "CnHistogramResult",
    "DisplacementResult",
    "MsdResult",
    "NebProfileResult",
    "RdfResult",
    "StructureCompareResult",
    "compare_structures",
    "compute_acna",
    "compute_cn_histogram",
    "compute_displacement",
    "compute_msd",
    "compute_neb_profile",
    "compute_rdf",
})
_SLAB_BUILDER_EXPORTS = frozenset({
    "BulkAnalysisResult",
    "ELEMENT_BULK_SPECS",
    "ElementBulkSpec",
    "FacetCandidate",
    "SlabPreview",
    "TerminationInfo",
    "analyze_bulk_facets",
    "analyze_surface_terminations",
    "build_element_slab",
    "cleave_custom_bulk_slab",
    "format_hkl_label",
    "suggest_lateral_repeats",
})


def __getattr__(name: str):
    if name in _BUILDER_EXPORTS:
        from atmos_studio.core import molecular_builder

        return getattr(molecular_builder, name)
    if name in _RELAX_EXPORTS:
        from atmos_studio.core import relax_worker

        return getattr(relax_worker, name)
    if name in _FRAME_STORE_EXPORTS:
        from atmos_studio.core import frame_store

        return getattr(frame_store, name)
    if name in _ANALYSIS_EXPORTS:
        from atmos_studio.core import analysis

        return getattr(analysis, name)
    if name in _SLAB_BUILDER_EXPORTS:
        from atmos_studio.core import slab_builder

        return getattr(slab_builder, name)
    if name in _PACKER_EXPORTS:
        from atmos_studio.core import packer

        return getattr(packer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "FRAGMENT_CATEGORIES",
    "Fragment",
    "fragment_charge_warning",
    "get_fragment",
    "list_fragments",
    "AiProviderInfo",
    "BOHR_TO_ANGSTROM",
    "BlenderPreviewWorker",
    "DEFAULT_ISO_ALPHA",
    "DEFAULT_ISO_NEG_COLOR",
    "DEFAULT_ISO_POS_COLOR",
    "DEFAULT_MAGMOM_COLOR",
    "DEFAULT_VECTOR_COLOR",
    "GuiRenderConfig",
    "ISO_FORMATS",
    "ISO_STYLES",
    "ISO_STYLE_PRESETS",
    "DEFAULT_RESEARCH_PROFILE",
    "JOURNAL_PRESETS",
    "MATERIAL_FINISH_PRESETS",
    "MAX_DIRECTOR_ROUNDS",
    "MAX_PROFILE_PROMPT_CHARS",
    "PROFILE_FIELD_MAX_CHARS",
    "PatchError",
    "REPORT_EMAIL",
    "REPORT_GITHUB_ISSUES_URL",
    "SCHEMA_VERSION",
    "STUDIO_AGENT_STATIC_PREFIX",
    "SchemaValidationError",
    "UndoHistory",
    "VECTOR_ANCHORS",
    "VECTOR_COLORMAPS",
    "VECTOR_NORMALIZATIONS",
    "VISION_MODES",
    "VectorArrowSpec",
    "VolumetricGrid",
    "analyze_structure_semantics",
    "apply_iso_spec_overrides",
    "apply_patch_expressions",
    "atomic_write_json",
    "auto_detect_adsorbate_indices",
    "build_ai_prompt",
    "build_auto_style",
    "build_bug_report_payload",
    "build_compact_studio_prompt",
    "build_director_critique_prompt",
    "build_director_initial_prompt",
    "build_guided_proposals",
    "build_render_cli_args",
    "build_selection_anchor",
    "build_spatial_feedback",
    "build_variant_presets",
    "check_provider_auth",
    "classify_system",
    "clear_gemini_tier_cache",
    "coerce_vector_array_f64",
    "collect_panel_candidates",
    "compact_scene_state",
    "compose_multipanel_figure",
    "compose_side_by_side_comparison",
    "compose_top_side_figure",
    "composite_rgba_background",
    "compute_adsorbate_spotlight_alphas",
    "compute_atom_alphas",
    "compute_atom_radius_scales",
    "compute_changed_atom_indices",
    "compute_coordination_numbers",
    "compute_depth_fade_alphas",
    "compute_preview_resolution",
    "compute_selection_measurement",
    "compute_state_diff_summary",
    "compute_two_sided_layer_alpha",
    "compute_vector_arrows",
    "compute_vector_arrows_spec",
    "copy_pil_image_to_clipboard",
    "decode_isosurface_mesh_payload",
    "diagnose_structure",
    "discover_ai_providers",
    "embed_png_dpi",
    "encode_isosurface_mesh_payload",
    "estimate_prompt_tokens",
    "extract_input_path",
    "extract_isosurface_mesh",
    "extract_isosurfaces_from_grid",
    "extract_recommended_alt_model",
    "find_neighbor_atoms",
    "format_fuzzy_hint",
    "format_input_display",
    "format_profile_prompt_block",
    "fuzzy_suggest",
    "has_research_profile_content",
    "live_sync_path",
    "load_research_profile",
    "looks_like_patch_command",
    "needs_visual_snapshot",
    "normalize_research_profile",
    "parse_director_actions",
    "parse_patch_expressions",
    "query_atoms",
    "record_preference_event",
    "research_profile_path",
    "reset_learned_preferences",
    "run_look",
    "save_research_profile",
    "select_key_panels",
    "summarize_action_diff",
    "summarize_learned_preferences",
    "write_live_sync_trigger",
    "write_spatial_selection",
    "gui_session_path",
    "infer_volumetric_format",
    "inspect_structure_summary",
    "is_volumetric_file",
    "launch_provider_login",
    "load_gui_session",
    "load_saved_ai_keys",
    "load_schema",
    "load_studio_agent_skill",
    "load_volumetric_grid",
    "open_folder",
    "parse_ai_response",
    "parse_cli_annotation_specs",
    "parse_cube_text",
    "parse_cycles_sample_progress",
    "parse_vasp_grid_text",
    "probe_providers_auth",
    "read_spatial_selection",
    "resolve_batch_output_paths",
    "resolve_effective_isovalue",
    "resolve_iso_style_params",
    "resolve_vector_field_from_structure",
    "run_agent_turn",
    "sample_colormap_hex",
    "save_ai_key",
    "save_gui_session",
    "select_path_strip_indices",
    "select_style_iso_specs",
    "spatial_selection_path",
    "summarize_structure_geometry",
    "tile_isosurface_meshes",
    "translate_cli_to_actions",
    "upgrade_legacy_dict",
    "validate_ai_actions_payload",
    "validate_dict",
    "validate_file",
    "validate_gui_config",
    "validate_style_dict",
    "validate_view_dict",
]
__all__.extend(
    sorted(
        _BUILDER_EXPORTS
        | _RELAX_EXPORTS
        | _PACKER_EXPORTS
        | _FRAME_STORE_EXPORTS
        | _ANALYSIS_EXPORTS
        | _SLAB_BUILDER_EXPORTS
    )
)
