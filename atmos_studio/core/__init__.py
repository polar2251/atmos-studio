"""UI-agnostic core business logic for ATMOS Studio (lazy-exported for fast CLI/MCP startup)."""

from __future__ import annotations

import importlib
from typing import Any

# Maps public attribute name -> (submodule_name, attr_name_in_submodule)
_LAZY_GROUPS: tuple[tuple[str, tuple[str | tuple[str, str], ...]], ...] = (
    (
        "agent_log",
        (
            "agent_log_dir",
            "append_agent_log",
            "current_agent_log_path",
            "format_agent_log_text",
            "read_recent_agent_logs",
        ),
    ),
    (
        "agent_context",
        (
            "STUDIO_AGENT_STATIC_PREFIX",
            "VISION_MODES",
            "build_compact_studio_prompt",
            "compact_scene_state",
            "estimate_prompt_tokens",
            "needs_visual_snapshot",
            "summarize_action_diff",
        ),
    ),
    (
        "agent_client",
        (
            "AiProviderInfo",
            "build_ai_prompt",
            "check_provider_auth",
            "clear_gemini_tier_cache",
            "discover_ai_providers",
            "extract_recommended_alt_model",
            "launch_provider_login",
            "load_saved_ai_keys",
            "load_studio_agent_skill",
            "parse_ai_response",
            "probe_providers_auth",
            "run_agent_turn",
            "save_ai_key",
            "translate_cli_to_actions",
            "validate_ai_actions_payload",
        ),
    ),
    ("clipboard", ("copy_pil_image_to_clipboard", "open_folder")),
    (
        "config",
        (
            "JOURNAL_PRESETS",
            "MATERIAL_FINISH_PRESETS",
            "REPORT_EMAIL",
            "REPORT_GITHUB_ISSUES_URL",
            "GuiRenderConfig",
            "build_bug_report_payload",
            "build_render_cli_args",
            "composite_rgba_background",
            "compute_preview_resolution",
            "compute_state_diff_summary",
            "embed_png_dpi",
            "extract_input_path",
            "format_input_display",
            "gui_session_path",
            "inspect_structure_summary",
            "load_gui_session",
            "parse_cycles_sample_progress",
            "resolve_batch_output_paths",
            "save_gui_session",
            "select_path_strip_indices",
            "validate_gui_config",
        ),
    ),
    (
        "composer",
        (
            "collect_panel_candidates",
            "compose_multipanel_figure",
            "compose_top_side_figure",
            "select_key_panels",
        ),
    ),
    ("diagnostics", ("classify_system", "diagnose_structure")),
    (
        "fragments",
        (
            ("FRAGMENT_CATEGORIES", "CATEGORIES"),
            "Fragment",
            "fragment_charge_warning",
            "get_fragment",
            "list_fragments",
        ),
    ),
    (
        "director",
        (
            "MAX_DIRECTOR_ROUNDS",
            "build_director_critique_prompt",
            "build_director_initial_prompt",
            "build_guide_proposal_prompt",
            "compose_side_by_side_comparison",
            "parse_director_actions",
        ),
    ),
    ("history", ("UndoHistory",)),
    ("look", ("build_auto_style", "live_sync_path", "run_look", "write_live_sync_trigger")),
    (
        "patch",
        (
            "PatchError",
            "apply_patch_expressions",
            "atomic_write_json",
            "format_fuzzy_hint",
            "fuzzy_suggest",
            "looks_like_patch_command",
            "parse_patch_expressions",
        ),
    ),
    (
        "measurements",
        (
            "auto_detect_adsorbate_indices",
            "compute_adsorbate_spotlight_alphas",
            "compute_atom_alphas",
            "compute_atom_radius_scales",
            "compute_depth_fade_alphas",
            "compute_selection_measurement",
            "find_neighbor_atoms",
            "parse_cli_annotation_specs",
            "summarize_structure_geometry",
        ),
    ),
    ("preview_worker", ("BlenderPreviewWorker",)),
    (
        "profile",
        (
            "DEFAULT_RESEARCH_PROFILE",
            "MAX_PROFILE_PROMPT_CHARS",
            ("PROFILE_FIELD_MAX_CHARS", "_FIELD_MAX_CHARS"),
            ("normalize_research_profile", "_normalize_profile"),
            "format_profile_prompt_block",
            "has_research_profile_content",
            "load_research_profile",
            "record_preference_event",
            "research_profile_path",
            "reset_learned_preferences",
            "save_research_profile",
            "summarize_learned_preferences",
        ),
    ),
    (
        "schema",
        (
            "SCHEMA_VERSION",
            "SchemaValidationError",
            "load_schema",
            "upgrade_legacy_dict",
            "validate_dict",
            "validate_file",
            "validate_style_dict",
            "validate_view_dict",
        ),
    ),
    (
        "semantic_query",
        (
            "analyze_structure_semantics",
            "build_guided_proposals",
            "compute_coordination_numbers",
            "query_atoms",
        ),
    ),
    (
        "spatial",
        (
            "BRIDGE_SCHEMA_VERSION",
            "acknowledge_bridge_stop",
            "bridge_approval_path",
            "bridge_control_path",
            "bridge_dir",
            "bridge_file_path",
            "build_selection_anchor",
            "build_spatial_feedback",
            "build_variant_presets",
            "clear_approval_state",
            "clear_gui_heartbeat",
            "compute_changed_atom_indices",
            "doc_id_for_path",
            "gui_heartbeat_path",
            "is_gui_alive",
            "load_bridge_v2_state",
            "read_approval_state",
            "read_bridge_control",
            "resolve_approval_request",
            "wait_for_approval",
            "write_approval_request",
            "write_bridge_control",
            "write_bridge_v2_state",
            "write_gui_heartbeat",
        ),
    ),
    (
        "isosurface",
        (
            "BOHR_TO_ANGSTROM",
            "DEFAULT_ISO_ALPHA",
            "DEFAULT_ISO_NEG_COLOR",
            "DEFAULT_ISO_POS_COLOR",
            "ISO_FORMATS",
            "ISO_STYLES",
            "ISO_STYLE_PRESETS",
            "VolumetricGrid",
            "apply_iso_spec_overrides",
            "compute_two_sided_layer_alpha",
            "decode_isosurface_mesh_payload",
            "encode_isosurface_mesh_payload",
            "extract_isosurface_mesh",
            "extract_isosurfaces_from_grid",
            "infer_volumetric_format",
            "is_volumetric_file",
            "load_volumetric_grid",
            "parse_cube_text",
            "parse_vasp_grid_text",
            "resolve_effective_isovalue",
            "resolve_iso_style_params",
            "select_style_iso_specs",
            "tile_isosurface_meshes",
        ),
    ),
    (
        "vectors",
        (
            "DEFAULT_MAGMOM_COLOR",
            "DEFAULT_VECTOR_COLOR",
            "VECTOR_ANCHORS",
            "VECTOR_COLORMAPS",
            "VECTOR_NORMALIZATIONS",
            "VectorArrowSpec",
            "coerce_vector_array_f64",
            "compute_vector_arrows_spec",
            "resolve_vector_field_from_structure",
            "sample_colormap_hex",
        ),
    ),
    (
        "molecular_builder",
        (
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
        ),
    ),
    (
        "relax_worker",
        (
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
        ),
    ),
    (
        "packer",
        (
            "DEFAULT_TOLERANCE_A",
            "MAX_PACK_ATOMS",
            "PackCancelledError",
            "PackComponent",
            "PackResult",
            "estimate_box_length_from_density",
            "find_packmol_executable",
            "pack_into_structure",
            "pack_new_box",
        ),
    ),
    ("frame_store", ("FrameStore", "FrameSummary", "summarize_frame", "unwrap_trajectory_positions")),
    (
        "analysis",
        (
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
        ),
    ),
    (
        "slab_builder",
        (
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
        ),
    ),
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {}
for _submod, _items in _LAZY_GROUPS:
    for _item in _items:
        if isinstance(_item, tuple):
            _pub, _src = _item
        else:
            _pub = _src = _item
        _LAZY_EXPORTS[_pub] = (_submod, _src)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        submod, attr = target
        mod = importlib.import_module(f"atmos_studio.core.{submod}")
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = sorted(_LAZY_EXPORTS)
