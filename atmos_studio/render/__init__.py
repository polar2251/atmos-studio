"""Unified rendering pipeline (RenderRequest -> ResolvedScene IR -> WarmCyclesService / cold CLI / fast Pillow).

Exports are resolved lazily via ``__getattr__`` so importing ``atmos_studio.render.fast_pillow``
inside Blender's embedded Python never pulls ``ase`` or ``convert.py``.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "postprocess_rendered_png": ("atmos_studio.render.postprocess", "postprocess_rendered_png"),
    "RenderRequest": ("atmos_studio.render.request", "RenderRequest"),
    "ResolvedScene": ("atmos_studio.render.resolve", "ResolvedScene"),
    "resolve_scene": ("atmos_studio.render.resolve", "resolve_scene"),
    "resolve_style_spec": ("atmos_studio.render.resolve", "resolve_style_spec"),
    "WarmCyclesService": ("atmos_studio.render.service", "WarmCyclesService"),
    "get_shared_cycles_service": ("atmos_studio.render.service", "get_shared_cycles_service"),
    "prepare_output_freshness": ("atmos_studio.render.service", "prepare_output_freshness"),
    "render_resolved_cold_cli": ("atmos_studio.render.service", "render_resolved_cold_cli"),
    "restore_output_mtime": ("atmos_studio.render.service", "restore_output_mtime"),
    "shutdown_shared_cycles_service": ("atmos_studio.render.service", "shutdown_shared_cycles_service"),
    "verify_rendered_output": ("atmos_studio.render.service", "verify_rendered_output"),
    "render_viewport_scene_image": ("atmos_studio.render.fast_pillow", "render_viewport_scene_image"),
}

__all__ = [
    "RenderRequest",
    "ResolvedScene",
    "WarmCyclesService",
    "get_shared_cycles_service",
    "postprocess_rendered_png",
    "prepare_output_freshness",
    "render_resolved_cold_cli",
    "render_viewport_scene_image",
    "resolve_scene",
    "resolve_style_spec",
    "restore_output_mtime",
    "shutdown_shared_cycles_service",
    "verify_rendered_output",
]


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val
