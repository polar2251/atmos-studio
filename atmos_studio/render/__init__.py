"""Unified rendering pipeline (RenderRequest -> ResolvedScene IR -> WarmCyclesService / cold CLI)."""

from __future__ import annotations

from atmos_studio.render.postprocess import postprocess_rendered_png
from atmos_studio.render.request import RenderRequest
from atmos_studio.render.resolve import ResolvedScene, resolve_scene, resolve_style_spec
from atmos_studio.render.service import (
    WarmCyclesService,
    get_shared_cycles_service,
    prepare_output_freshness,
    render_resolved_cold_cli,
    restore_output_mtime,
    shutdown_shared_cycles_service,
    verify_rendered_output,
)

__all__ = [
    "RenderRequest",
    "ResolvedScene",
    "WarmCyclesService",
    "get_shared_cycles_service",
    "postprocess_rendered_png",
    "prepare_output_freshness",
    "render_resolved_cold_cli",
    "resolve_scene",
    "resolve_style_spec",
    "restore_output_mtime",
    "shutdown_shared_cycles_service",
    "verify_rendered_output",
]
