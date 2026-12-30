# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""Pure Blender-Python scene builder and headless renderer.

Has zero dependency on ASE or external packages so it runs directly inside
Blender's embedded Python interpreter (both headless CLI and GUI addon).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import bpy
from mathutils import Matrix, Quaternion, Vector

_LOG = logging.getLogger(__name__)

_SCENE_BUILDER_DIR = Path(__file__).resolve().parent


def _load_local_sibling_module(mod_name: str, file_path: Path) -> Any:
    """Load a sibling module directly from ``file_path`` so stale addons never shadow it."""
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


if __package__:
    from .elements import (
        COVALENT_RADII,
        METAL_ELEMENTS,
        VIEW_PRESETS,
        normalize_atom_style_name,
        resolve_atom_material_kwargs,
        resolve_atom_radius_for_style,
        resolve_element_color,
        resolve_element_radius,
        resolve_per_atom_override,
        resolve_atom_color_source,
        resolve_style_light_sources,
        structure_color_by_colors,
        structure_colors_override_site,
    )
else:
    _elements_path = _SCENE_BUILDER_DIR / "elements.py"
    if _elements_path.is_file():
        _elements_mod = _load_local_sibling_module("_atmos_scene_elements", _elements_path)
    else:
        import atmos_studio.elements as _elements_mod  # type: ignore[no-redef]
    COVALENT_RADII = _elements_mod.COVALENT_RADII
    METAL_ELEMENTS = _elements_mod.METAL_ELEMENTS
    VIEW_PRESETS = _elements_mod.VIEW_PRESETS
    normalize_atom_style_name = _elements_mod.normalize_atom_style_name
    resolve_atom_material_kwargs = _elements_mod.resolve_atom_material_kwargs
    resolve_atom_radius_for_style = _elements_mod.resolve_atom_radius_for_style
    resolve_element_color = _elements_mod.resolve_element_color
    resolve_element_radius = _elements_mod.resolve_element_radius
    resolve_per_atom_override = _elements_mod.resolve_per_atom_override
    resolve_style_light_sources = _elements_mod.resolve_style_light_sources
    structure_colors_override_site = _elements_mod.structure_colors_override_site
    structure_color_by_colors = _elements_mod.structure_color_by_colors
    resolve_atom_color_source = _elements_mod.resolve_atom_color_source

if __package__:
    if (_SCENE_BUILDER_DIR / "core" / "schema.py").is_file():
        from .core.schema import (  # type: ignore[import-not-found,no-redef]
            SCHEMA_VERSION,
            SchemaValidationError,
            upgrade_legacy_dict,
            validate_style_dict,
            validate_view_dict,
        )
    else:
        from .schema import (  # type: ignore[import-not-found,no-redef]
            SCHEMA_VERSION,
            SchemaValidationError,
            upgrade_legacy_dict,
            validate_style_dict,
            validate_view_dict,
        )
else:
    _core_schema_path = _SCENE_BUILDER_DIR / "core" / "schema.py"
    _flat_schema_path = _SCENE_BUILDER_DIR / "schema.py"
    if _core_schema_path.is_file():
        _schema_mod = _load_local_sibling_module("_atmos_scene_schema", _core_schema_path)
    elif _flat_schema_path.is_file():
        _schema_mod = _load_local_sibling_module("_atmos_scene_schema", _flat_schema_path)
    else:
        import atmos_studio.core.schema as _schema_mod  # type: ignore[no-redef]
    SCHEMA_VERSION = _schema_mod.SCHEMA_VERSION
    SchemaValidationError = _schema_mod.SchemaValidationError
    upgrade_legacy_dict = _schema_mod.upgrade_legacy_dict
    validate_style_dict = _schema_mod.validate_style_dict
    validate_view_dict = _schema_mod.validate_view_dict

if __package__:
    if (_SCENE_BUILDER_DIR / "core" / "vectors.py").is_file():
        from .core.vectors import (  # type: ignore[import-not-found,no-redef]
            compute_vector_arrows_spec,
            resolve_vector_field_from_structure,
        )
    else:
        from .vectors import (  # type: ignore[import-not-found,no-redef]
            compute_vector_arrows_spec,
            resolve_vector_field_from_structure,
        )
else:
    _core_vec_path = _SCENE_BUILDER_DIR / "core" / "vectors.py"
    _flat_vec_path = _SCENE_BUILDER_DIR / "vectors.py"
    if _core_vec_path.is_file():
        _vec_mod = _load_local_sibling_module("_atmos_scene_vectors", _core_vec_path)
    elif _flat_vec_path.is_file():
        _vec_mod = _load_local_sibling_module("_atmos_scene_vectors", _flat_vec_path)
    else:
        import atmos_studio.core.vectors as _vec_mod  # type: ignore[no-redef]
    compute_vector_arrows_spec = _vec_mod.compute_vector_arrows_spec
    resolve_vector_field_from_structure = _vec_mod.resolve_vector_field_from_structure

if __package__:
    if (_SCENE_BUILDER_DIR / "core" / "isosurface.py").is_file():
        from .core.isosurface import (  # type: ignore[import-not-found,no-redef]
            DEFAULT_ISO_ALPHA,
            DEFAULT_ISO_NEG_COLOR,
            DEFAULT_ISO_POS_COLOR,
            apply_iso_spec_overrides,
            compute_two_sided_layer_alpha,
            decode_isosurface_mesh_payload,
            extract_isosurfaces_from_grid,
            load_volumetric_grid,
            select_style_iso_specs,
        )
    else:
        from .isosurface import (  # type: ignore[import-not-found,no-redef]
            DEFAULT_ISO_ALPHA,
            DEFAULT_ISO_NEG_COLOR,
            DEFAULT_ISO_POS_COLOR,
            apply_iso_spec_overrides,
            compute_two_sided_layer_alpha,
            decode_isosurface_mesh_payload,
            extract_isosurfaces_from_grid,
            load_volumetric_grid,
            select_style_iso_specs,
        )
else:
    _core_iso_path = _SCENE_BUILDER_DIR / "core" / "isosurface.py"
    _flat_iso_path = _SCENE_BUILDER_DIR / "isosurface.py"
    if _core_iso_path.is_file():
        _iso_mod = _load_local_sibling_module("_atmos_scene_isosurface", _core_iso_path)
    elif _flat_iso_path.is_file():
        _iso_mod = _load_local_sibling_module("_atmos_scene_isosurface", _flat_iso_path)
    else:
        import atmos_studio.core.isosurface as _iso_mod  # type: ignore[no-redef]
    DEFAULT_ISO_ALPHA = _iso_mod.DEFAULT_ISO_ALPHA
    DEFAULT_ISO_NEG_COLOR = _iso_mod.DEFAULT_ISO_NEG_COLOR
    DEFAULT_ISO_POS_COLOR = _iso_mod.DEFAULT_ISO_POS_COLOR
    apply_iso_spec_overrides = _iso_mod.apply_iso_spec_overrides
    compute_two_sided_layer_alpha = _iso_mod.compute_two_sided_layer_alpha
    decode_isosurface_mesh_payload = _iso_mod.decode_isosurface_mesh_payload
    extract_isosurfaces_from_grid = _iso_mod.extract_isosurfaces_from_grid
    load_volumetric_grid = _iso_mod.load_volumetric_grid
    select_style_iso_specs = _iso_mod.select_style_iso_specs

if __package__:
    if (_SCENE_BUILDER_DIR / "core" / "dimers.py").is_file():
        from .core.dimers import (  # type: ignore[import-not-found,no-redef]
            build_dimer_render_data,
            expand_multi_order_bond_segments,
        )
    else:
        from .dimers import (  # type: ignore[import-not-found,no-redef]
            build_dimer_render_data,
            expand_multi_order_bond_segments,
        )
else:
    _core_dim_path = _SCENE_BUILDER_DIR / "core" / "dimers.py"
    _flat_dim_path = _SCENE_BUILDER_DIR / "dimers.py"
    if _core_dim_path.is_file():
        _dim_mod = _load_local_sibling_module("_atmos_scene_dimers", _core_dim_path)
    elif _flat_dim_path.is_file():
        _dim_mod = _load_local_sibling_module("_atmos_scene_dimers", _flat_dim_path)
    else:
        import atmos_studio.core.dimers as _dim_mod  # type: ignore[no-redef]
    build_dimer_render_data = _dim_mod.build_dimer_render_data
    expand_multi_order_bond_segments = _dim_mod.expand_multi_order_bond_segments

COLLECTION_NAME = "ATMOS"


_SRGB_LINEAR_CACHE: dict[str, tuple[float, float, float, float]] = {}


def srgb_hex_to_linear_rgba(hex_color: str) -> tuple[float, float, float, float]:
    """Convert an sRGB hex string (``#RRGGBB``) to Blender linear RGBA."""
    cached = _SRGB_LINEAR_CACHE.get(hex_color)
    if cached is not None:
        return cached
    h = hex_color.lstrip("#")
    vals = []
    for i in (0, 2, 4):
        c = int(h[i : i + 2], 16) / 255.0
        lin = c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        vals.append(lin)
    res = (vals[0], vals[1], vals[2], 1.0)
    if len(_SRGB_LINEAR_CACHE) > 4096:
        _SRGB_LINEAR_CACHE.clear()
    _SRGB_LINEAR_CACHE[hex_color] = res
    return res


def _scale_srgb_hex(hex_color: str, factor: float) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return "#222222"
    r = max(0, min(255, int(round(int(h[0:2], 16) * factor))))
    g = max(0, min(255, int(round(int(h[2:4], 16) * factor))))
    b = max(0, min(255, int(round(int(h[4:6], 16) * factor))))
    return f"#{r:02X}{g:02X}{b:02X}"


def _parse_light_rgb(color_val: Any, default_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> tuple[float, float, float]:
    """Parse hex string or 3/4-element float sequence into a Blender linear light RGB tuple."""
    if isinstance(color_val, str) and color_val.strip():
        return srgb_hex_to_linear_rgba(color_val.strip())[:3]
    if isinstance(color_val, (list, tuple)) and len(color_val) >= 3:
        return (float(color_val[0]), float(color_val[1]), float(color_val[2]))
    return default_rgb


def make_material(
    name: str,
    hex_color: str,
    roughness: float = 0.35,
    specular: float = 0.4,
    metallic: float = 0.0,
    subsurface_weight: float = 0.0,
    subsurface_scale: float = 0.1,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.1,
    ao_factor: float = 0.0,
    ao_distance: float = 2.5,
    alpha: float = 1.0,
    emission_color: str | None = None,
    emission_strength: float = 0.0,
    ior: float | None = None,
    transmission_weight: float = 0.0,
    color_attribute: str | None = None,
    use_object_color: bool = False,
    shader_mode: str = "",
) -> bpy.types.Material:
    """Create a Principled BSDF material with optional metallic, SSS, clearcoat, IOR, and AO shading.

    ``color_attribute`` drives the base color from a per-instance ``INSTANCER`` attribute (linear RGBA,
    e.g. ``atom_rgba`` on Geometry Nodes points) instead of the constant ``hex_color``.
    ``use_object_color`` drives the base color from ``ShaderNodeObjectInfo -> Color`` (per-object
    ``obj.color`` in linear RGBA) so many colored bond cylinders can share one material.
    ``shader_mode`` (``"clay"``, ``"frosted"``, ``"haze"``, ``"ink"``, ``"brushed"``) adds the
    procedural node graph of that finish on top of the scalar inputs; see :func:`_build_finish_graph`.
    """
    mode = str(shader_mode or "")
    if mode not in _FINISH_GRAPH_MODES:
        mode = ""
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = nt.nodes.get("Material Output") or nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    rgba = srgb_hex_to_linear_rgba(hex_color)
    attr_color = None
    if color_attribute:
        attr_node = nt.nodes.new("ShaderNodeAttribute")
        attr_node.attribute_type = "INSTANCER"
        attr_node.attribute_name = str(color_attribute)
        attr_color = attr_node.outputs["Color"]
    elif use_object_color:
        oi_node = nt.nodes.new("ShaderNodeObjectInfo")
        attr_color = oi_node.outputs["Color"]

    # Finish graphs (``mode``) wire the base color themselves in _build_finish_graph below.
    if not mode and ao_factor > 0.0:
        ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao_node.samples = 8
        ao_node.inputs["Distance"].default_value = float(ao_distance)
        try:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            if hasattr(mix, "clamp_result"):
                mix.clamp_result = True
            mix.inputs[0].default_value = float(ao_factor)
            mix.inputs[6].default_value = rgba
            if attr_color is not None:
                nt.links.new(attr_color, mix.inputs[6])
            nt.links.new(ao_node.outputs["AO"], mix.inputs[7])
            nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        except Exception:
            mix_rgb = nt.nodes.new("ShaderNodeMixRGB")
            mix_rgb.blend_type = "MULTIPLY"
            mix_rgb.inputs["Fac"].default_value = float(ao_factor)
            mix_rgb.inputs["Color1"].default_value = rgba
            if attr_color is not None:
                nt.links.new(attr_color, mix_rgb.inputs["Color1"])
            nt.links.new(ao_node.outputs["AO"], mix_rgb.inputs["Color2"])
            nt.links.new(mix_rgb.outputs["Color"], bsdf.inputs["Base Color"])
    elif not mode:
        bsdf.inputs["Base Color"].default_value = rgba
        if attr_color is not None:
            nt.links.new(attr_color, bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = float(metallic)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular)
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = float(specular)
    if ior is not None and "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = float(ior)
    if transmission_weight > 0.0:
        if "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = float(transmission_weight)
        elif "Transmission" in bsdf.inputs:
            bsdf.inputs["Transmission"].default_value = float(transmission_weight)
    if subsurface_weight > 0.0:
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = float(subsurface_weight)
        elif "Subsurface" in bsdf.inputs:
            bsdf.inputs["Subsurface"].default_value = float(subsurface_weight)
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = float(subsurface_scale)
    if coat_weight > 0.0:
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
        elif "Clearcoat" in bsdf.inputs:
            bsdf.inputs["Clearcoat"].default_value = float(coat_weight)
        if "Coat Roughness" in bsdf.inputs:
            bsdf.inputs["Coat Roughness"].default_value = float(coat_roughness)
        elif "Clearcoat Roughness" in bsdf.inputs:
            bsdf.inputs["Clearcoat Roughness"].default_value = float(coat_roughness)
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = max(0.0, min(1.0, float(alpha)))
    if float(emission_strength) > 0.0 and emission_color:
        em_rgba = srgb_hex_to_linear_rgba(emission_color)
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = em_rgba
        elif "Emission" in bsdf.inputs:
            bsdf.inputs["Emission"].default_value = em_rgba
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = float(emission_strength)
    if mode:
        _build_finish_graph(
            nt,
            bsdf,
            mode,
            attr_color if attr_color is not None else rgba,
            ao_factor=float(ao_factor),
            ao_distance=float(ao_distance),
            keep_emission=float(emission_strength) > 0.0 and bool(emission_color),
            alpha=float(alpha),
        )
    mat["atmos_shader_mode"] = mode
    if float(alpha) < 0.995 and hasattr(mat, "blend_method"):
        try:
            mat.blend_method = "BLEND"
        except Exception as exc:
            _LOG.debug("Failed to set material blend_method='BLEND': %s", exc)
    return mat


# -- Procedural finish graphs ----------------------------------------------------------------------
# Each graph reads the base color from a socket (Geometry Nodes ``atom_rgba``, Object Info color) or a
# constant, so ``color_by`` and bicolor bonds work with every finish. Mirrors the OpenGL shader modes.

_FINISH_GRAPH_MODES: frozenset[str] = frozenset({"clay", "frosted", "haze", "ink", "brushed"})
_INK_HEX = "#0D121C"

_ColorLike = Any  # NodeSocket or RGBA tuple


def _set_bsdf_input(bsdf: Any, names: tuple[str, ...], value: Any) -> None:
    for name in names:
        if name in bsdf.inputs:
            bsdf.inputs[name].default_value = value
            return


def _link_or_set(nt: Any, value: _ColorLike, socket: Any) -> None:
    if isinstance(value, (tuple, list)):
        socket.default_value = tuple(value)
    elif isinstance(value, (int, float)):
        socket.default_value = value
    else:
        nt.links.new(value, socket)


def _color_op(nt: Any, blend: str, a: _ColorLike, b: _ColorLike, fac: Any = 1.0) -> Any:
    """``ShaderNodeMix`` (RGBA) ``mix(a, blend(a, b), fac)``; returns the color output socket."""
    node = nt.nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    node.blend_type = blend
    if hasattr(node, "clamp_result"):
        node.clamp_result = True
    _link_or_set(nt, fac, node.inputs[0])
    _link_or_set(nt, a, node.inputs[6])
    _link_or_set(nt, b, node.inputs[7])
    return node.outputs[2]


def _scale_offset(nt: Any, col: _ColorLike, scale: float, offset: float = 0.0) -> Any:
    """``col * scale + offset`` per channel."""
    out = _color_op(nt, "MULTIPLY", col, (scale, scale, scale, 1.0))
    if offset:
        out = _color_op(nt, "ADD", out, (offset, offset, offset, 1.0))
    return out


def _with_ao(nt: Any, col: Any, ao_factor: float, ao_distance: float) -> Any:
    """``col * mix(1, AO, ao_factor)`` from a Cycles Ambient Occlusion node."""
    if ao_factor <= 0.0:
        return col
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = float(ao_distance)
    return _color_op(nt, "MULTIPLY", col, ao.outputs["AO"], fac=float(ao_factor))


def _facing(nt: Any, blend: float) -> Any:
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = float(blend)
    return lw.outputs["Facing"]


def _math(nt: Any, op: str, a: Any, b: float) -> Any:
    node = nt.nodes.new("ShaderNodeMath")
    node.operation = op
    _link_or_set(nt, a, node.inputs[0])
    node.inputs[1].default_value = float(b)
    return node.outputs[0]


def _map_range(nt: Any, value: Any, from_min: float, from_max: float, to_min: float, to_max: float) -> Any:
    node = nt.nodes.new("ShaderNodeMapRange")
    node.clamp = True
    nt.links.new(value, node.inputs["Value"])
    node.inputs["From Min"].default_value = from_min
    node.inputs["From Max"].default_value = from_max
    node.inputs["To Min"].default_value = to_min
    node.inputs["To Max"].default_value = to_max
    return node.outputs["Result"]


def _normal_noise(nt: Any, scale: float, detail: float, roughness: float, stretch: tuple[float, float, float] | None = None) -> Any:
    """Noise ``Fac`` over object-space normals, so grain size is independent of atom radius."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vec = tc.outputs["Normal"]
    if stretch is not None:
        mapping = nt.nodes.new("ShaderNodeMapping")
        nt.links.new(vec, mapping.inputs["Vector"])
        mapping.inputs["Scale"].default_value = stretch
        vec = mapping.outputs["Vector"]
    noise = nt.nodes.new("ShaderNodeTexNoise")
    if hasattr(noise, "noise_dimensions"):
        noise.noise_dimensions = "3D"
    nt.links.new(vec, noise.inputs["Vector"])
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = detail
    noise.inputs["Roughness"].default_value = roughness
    return noise.outputs["Fac"]


def _bump(nt: Any, bsdf: Any, height: Any, strength: float, distance: float) -> None:
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = distance
    nt.links.new(height, bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def _build_finish_graph(
    nt: Any,
    bsdf: Any,
    mode: str,
    color: _ColorLike,
    *,
    ao_factor: float,
    ao_distance: float,
    keep_emission: bool = False,
    alpha: float = 1.0,
) -> None:
    """Wire the procedural graph of ``mode`` into ``bsdf`` (scalar inputs are already set)."""
    if mode == "frosted":
        fac = _facing(nt, 0.35)
        body = _color_op(nt, "MIX", _scale_offset(nt, color, 1.18, 0.08), _scale_offset(nt, color, 0.62), fac=fac)
        nt.links.new(_with_ao(nt, body, ao_factor, ao_distance), bsdf.inputs["Base Color"])
        _set_bsdf_input(bsdf, ("IOR",), 1.45)
        _set_bsdf_input(bsdf, ("Transmission Weight", "Transmission"), 0.78)
    elif mode == "haze":
        fac = _math(nt, "POWER", _facing(nt, 0.44), 2.2)
        rim = _scale_offset(nt, color, 0.35, 0.65)
        albedo = _color_op(nt, "MIX", _scale_offset(nt, color, 0.82), rim, fac=fac)
        nt.links.new(_with_ao(nt, albedo, ao_factor, ao_distance), bsdf.inputs["Base Color"])
        _set_bsdf_input(bsdf, ("Sheen Weight", "Sheen"), 1.0)
        _set_bsdf_input(bsdf, ("Sheen Roughness",), 0.45)
        if not keep_emission:
            em_col = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
            if em_col is not None and "Emission Strength" in bsdf.inputs:
                nt.links.new(rim, em_col)
                nt.links.new(_math(nt, "MULTIPLY", fac, 0.42), bsdf.inputs["Emission Strength"])
    elif mode == "clay":
        noise = _normal_noise(nt, 18.0, 10.0, 0.70)
        speck = _map_range(nt, noise, 0.25, 0.75, 0.78, 1.12)
        albedo = _color_op(nt, "MULTIPLY", color, speck)
        nt.links.new(_with_ao(nt, albedo, ao_factor, ao_distance), bsdf.inputs["Base Color"])
        nt.links.new(_map_range(nt, noise, 0.25, 0.75, 0.76, 0.96), bsdf.inputs["Roughness"])
        _bump(nt, bsdf, noise, 0.32, 0.06)
    elif mode == "ink":
        albedo = _scale_offset(nt, color, 1.10, 0.06)
        nt.links.new(_with_ao(nt, albedo, ao_factor, ao_distance), bsdf.inputs["Base Color"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        elems = ramp.color_ramp.elements
        elems[0].position = 0.56
        elems[0].color = (0.0, 0.0, 0.0, 1.0)
        elems[1].position = 0.66
        elems[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(_facing(nt, 0.44), ramp.inputs["Fac"])
        ink = nt.nodes.new("ShaderNodeEmission")
        ink.inputs["Color"].default_value = srgb_hex_to_linear_rgba(_INK_HEX)
        ink.inputs["Strength"].default_value = 1.0
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(ramp.outputs["Color"], mix_sh.inputs[0])
        out = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
        if out is not None:
            nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
            nt.links.new(ink.outputs["Emission"], mix_sh.inputs[2])
            if float(alpha) < 0.995:
                transp = nt.nodes.new("ShaderNodeBsdfTransparent")
                mix_a = nt.nodes.new("ShaderNodeMixShader")
                mix_a.inputs[0].default_value = max(0.0, min(1.0, float(alpha)))
                nt.links.new(transp.outputs["BSDF"], mix_a.inputs[1])
                nt.links.new(mix_sh.outputs["Shader"], mix_a.inputs[2])
                nt.links.new(mix_a.outputs["Shader"], out.inputs["Surface"])
            else:
                nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    elif mode == "brushed":
        noise = _normal_noise(nt, 9.0, 8.0, 0.60, stretch=(1.5, 1.5, 16.0))
        fac = _facing(nt, 0.30)
        tint = _color_op(nt, "MIX", color, _scale_offset(nt, color, 0.65, 0.35), fac=fac)
        nt.links.new(_with_ao(nt, tint, ao_factor, ao_distance), bsdf.inputs["Base Color"])
        nt.links.new(_map_range(nt, noise, 0.30, 0.70, 0.16, 0.34), bsdf.inputs["Roughness"])
        _set_bsdf_input(bsdf, ("Anisotropic",), 0.65)
        _bump(nt, bsdf, noise, 0.14, 0.03)


def _make_isosurface_material(
    name: str,
    hex_color: str,
    *,
    alpha: float = DEFAULT_ISO_ALPHA,
    style_name: str = "translucent",
    roughness: float = 0.35,
    metallic: float = 0.0,
    specular: float = 0.40,
    ior: float = 1.45,
    transmission_weight: float = 0.0,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.10,
    transparent_shadow: bool = True,
    two_sided: bool = True,
    alpha_scale: float = 1.0,
) -> bpy.types.Material:
    """Create a locale-safe Principled BSDF isosurface material with optional Transparent Shadow."""
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    rgba = srgb_hex_to_linear_rgba(hex_color)
    eff_alpha = compute_two_sided_layer_alpha(max(0.0, min(1.0, float(alpha))) * float(alpha_scale), two_sided=two_sided)

    if style_name == "flat":
        bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        bsdf.inputs["Roughness"].default_value = 1.0
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = 0.0
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.0
        elif "Specular" in bsdf.inputs:
            bsdf.inputs["Specular"].default_value = 0.0
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = rgba
        elif "Emission" in bsdf.inputs:
            bsdf.inputs["Emission"].default_value = rgba
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 1.0
    else:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = float(roughness)
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = float(metallic)
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = float(specular)
        elif "Specular" in bsdf.inputs:
            bsdf.inputs["Specular"].default_value = float(specular)
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = float(ior)
        if float(transmission_weight) > 0.0:
            if "Transmission Weight" in bsdf.inputs:
                bsdf.inputs["Transmission Weight"].default_value = float(transmission_weight)
            elif "Transmission" in bsdf.inputs:
                bsdf.inputs["Transmission"].default_value = float(transmission_weight)
        if float(coat_weight) > 0.0:
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
            elif "Clearcoat" in bsdf.inputs:
                bsdf.inputs["Clearcoat"].default_value = float(coat_weight)
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = float(coat_roughness)
            elif "Clearcoat Roughness" in bsdf.inputs:
                bsdf.inputs["Clearcoat Roughness"].default_value = float(coat_roughness)

    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = eff_alpha

    cur_socket = bsdf.outputs["BSDF"]
    if not two_sided:
        geom_node = nt.nodes.new("ShaderNodeNewGeometry")
        transp_back = nt.nodes.new("ShaderNodeBsdfTransparent")
        transp_back.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        mix_back = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(geom_node.outputs["Backfacing"], mix_back.inputs[0])
        nt.links.new(cur_socket, mix_back.inputs[1])
        nt.links.new(transp_back.outputs["BSDF"], mix_back.inputs[2])
        cur_socket = mix_back.outputs["Shader"]

    if transparent_shadow:
        lp_node = nt.nodes.new("ShaderNodeLightPath")
        transp_shadow = nt.nodes.new("ShaderNodeBsdfTransparent")
        transp_shadow.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        mix_shadow = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lp_node.outputs["Is Shadow Ray"], mix_shadow.inputs[0])
        nt.links.new(cur_socket, mix_shadow.inputs[1])
        nt.links.new(transp_shadow.outputs["BSDF"], mix_shadow.inputs[2])
        cur_socket = mix_shadow.outputs["Shader"]

    nt.links.new(cur_socket, out.inputs["Surface"])

    if eff_alpha < 0.995:
        if hasattr(mat, "surface_render_method"):
            try:
                mat.surface_render_method = "BLENDED"
            except Exception as exc:
                _LOG.debug("Failed to set surface_render_method='BLENDED': %s", exc)
        elif hasattr(mat, "blend_method"):
            try:
                mat.blend_method = "BLEND"
            except Exception as exc:
                _LOG.debug("Failed to set blend_method='BLEND': %s", exc)
    return mat


def _element_material_kwargs(
    elem: str,
    style: dict[str, Any],
    site_label: str | None = None,
    atom_override: Any = None,
) -> dict[str, Any]:
    """Resolve material shader parameters for an element (supporting metal/nonmetal, site, and per-atom overrides)."""
    return resolve_atom_material_kwargs(elem, style, site_label=site_label, atom_override=atom_override)


def _purge_unused_scene_datablocks(
    meshes: set[Any],
    materials: set[Any],
    lights: set[Any],
    cameras: set[Any],
) -> None:
    """Remove unused meshes, lights, cameras, node groups, then orphaned materials."""
    prefixes = (
        "proto_",
        "gn_pts_",
        "gn_atoms_",
        "gn_bonds_",
        "gn_dashed_",
        "gn_vec_",
        "gn_cell_",
        "bond_",
        "cell_",
        "poly_",
        "iso_",
        "cellvec_",
        "vec_arrow_",
        "mat_",
        "AtomicSun",
        "AtomicFill",
        "AtomicRim",
        "AtomicAtomLight",
        "OrthoCam",
        "GN_Atomic_",
        "GN_Bonds_",
        "GN_Vec_",
        "GN_Cell_",
    )

    def _batch_or_loop(pairs: list[tuple[Any, Any]]) -> None:
        if not pairs:
            return
        if hasattr(bpy.data, "batch_remove"):
            try:
                bpy.data.batch_remove(ids=[db for _, db in pairs])
                return
            except Exception as exc:
                _LOG.debug("bpy.data.batch_remove failed, falling back to per-item remove: %s", exc)
        for block_pool, db in pairs:
            try:
                block_pool.remove(db)
            except Exception as exc:
                _LOG.debug("Failed to remove datablock %r: %s", getattr(db, "name", db), exc)

    # Stage 1: Remove zero-user meshes/lights/cameras/node_groups first so material user counts drop to 0
    geom_pairs: list[tuple[Any, Any]] = []
    seen_geom: set[int] = set()
    pools_and_cands = [
        (bpy.data.meshes, meshes),
        (bpy.data.lights, lights),
        (bpy.data.cameras, cameras),
    ]
    if hasattr(bpy.data, "node_groups"):
        pools_and_cands.append((bpy.data.node_groups, set()))
    for block_pool, candidates in pools_and_cands:
        for db in list(candidates):
            if getattr(db, "users", 1) == 0 and id(db) not in seen_geom:
                seen_geom.add(id(db))
                geom_pairs.append((block_pool, db))
        for db in list(block_pool):
            if getattr(db, "users", 1) == 0 and db.name.startswith(prefixes) and id(db) not in seen_geom:
                seen_geom.add(id(db))
                geom_pairs.append((block_pool, db))
    _batch_or_loop(geom_pairs)

    # Stage 2: Now collect zero-user materials (including those just freed by removed meshes)
    mat_pairs: list[tuple[Any, Any]] = []
    seen_mat: set[int] = set()
    for db in list(materials):
        if getattr(db, "users", 1) == 0 and id(db) not in seen_mat:
            seen_mat.add(id(db))
            mat_pairs.append((bpy.data.materials, db))
    for db in list(bpy.data.materials):
        if getattr(db, "users", 1) == 0 and db.name.startswith(prefixes) and id(db) not in seen_mat:
            seen_mat.add(id(db))
            mat_pairs.append((bpy.data.materials, db))
    _batch_or_loop(mat_pairs)


def _ensure_collection(scene: bpy.types.Scene, clear_existing: bool) -> bpy.types.Collection:
    """Return the dedicated collection, removing previous objects and zero-user datablocks."""
    col = bpy.data.collections.get(COLLECTION_NAME)
    old_meshes: set[Any] = set()
    old_materials: set[Any] = set()
    old_lights: set[Any] = set()
    old_cameras: set[Any] = set()
    objs_to_remove: list[Any] = []
    seen_objs: set[int] = set()
    if col is not None and clear_existing:
        for obj in list(col.objects):
            data = getattr(obj, "data", None)
            if data is not None:
                obj_type = getattr(obj, "type", "")
                if obj_type == "MESH":
                    old_meshes.add(data)
                    for mat in getattr(data, "materials", ()):
                        if mat is not None:
                            old_materials.add(mat)
                elif obj_type == "LIGHT":
                    old_lights.add(data)
                elif obj_type == "CAMERA":
                    old_cameras.add(data)
            for slot in getattr(obj, "material_slots", ()):
                if getattr(slot, "material", None) is not None:
                    old_materials.add(slot.material)
            if id(obj) not in seen_objs:
                seen_objs.add(id(obj))
                objs_to_remove.append(obj)
    if clear_existing:
        # Remove Blender's default startup Cube/Light/Camera (which live in 'Collection')
        for default_name in ("Cube", "Light", "Camera"):
            obj = bpy.data.objects.get(default_name)
            if obj is not None and id(obj) not in seen_objs:
                seen_objs.add(id(obj))
                objs_to_remove.append(obj)
        if objs_to_remove:
            if hasattr(bpy.data, "batch_remove"):
                bpy.data.batch_remove(ids=objs_to_remove)
            else:
                for obj in objs_to_remove:
                    bpy.data.objects.remove(obj, do_unlink=True)
        _purge_unused_scene_datablocks(old_meshes, old_materials, old_lights, old_cameras)
    if col is None:
        col = bpy.data.collections.new(COLLECTION_NAME)
        scene.collection.children.link(col)
    return col


def _create_unit_cylinder_proto_mesh(
    name: str,
    segments: int,
    smooth: bool,
    mat: bpy.types.Material | None,
) -> bpy.types.Mesh:
    """Create a unit-radius, unit-depth Z-aligned cylinder prototype mesh for fast instancing."""
    import bmesh

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=1.0,
        radius2=1.0,
        depth=1.0,
    )
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        for poly in mesh.polygons:
            if abs(poly.normal.z) < 0.9:
                poly.use_smooth = True
    mesh.materials.append(mat)
    return mesh


def _create_unit_cone_proto_mesh(
    name: str,
    segments: int,
    smooth: bool,
    mat: bpy.types.Material | None,
) -> bpy.types.Mesh:
    """Create a unit-base-radius, unit-depth +Z cone prototype mesh centered on Z in [-0.5, +0.5]."""
    import bmesh

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=1.0,
        radius2=0.0,
        depth=1.0,
    )
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        for poly in mesh.polygons:
            if poly.normal.z > -0.5:
                poly.use_smooth = True
    mesh.materials.append(mat)
    return mesh


def _create_cylinder_mesh(
    p0: Vector,
    p1: Vector,
    radius: float,
    mat: bpy.types.Material,
    name: str,
    col: bpy.types.Collection,
    segments: int = 14,
    smooth: bool = True,
    proto_mesh: bpy.types.Mesh | None = None,
) -> bpy.types.Object | None:
    """Create a smooth cylinder connecting ``p0`` and ``p1``, instancing ``proto_mesh`` when given."""
    dv = p1 - p0
    length = dv.length
    if length < 1e-6:
        return None
    if proto_mesh is not None:
        obj = bpy.data.objects.new(name, proto_mesh)
        obj.location = (p0 + p1) * 0.5
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = dv.normalized().to_track_quat("Z", "Y")
        obj.scale = (radius, radius, length)
        col.objects.link(obj)
        return obj

    mesh = bpy.data.meshes.new(f"{name}_mesh")
    # Build unit cylinder along Z using bmesh for speed and zero bpy.ops overhead
    import bmesh

    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=length,
    )
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        for poly in mesh.polygons:
            poly.use_smooth = True
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = (p0 + p1) * 0.5
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = dv.normalized().to_track_quat("Z", "Y")
    col.objects.link(obj)
    return obj


def _create_uv_sphere_mesh(
    name: str,
    radius: float,
    segments: int,
    ring_count: int,
    smooth: bool,
    mat: bpy.types.Material,
) -> bpy.types.Mesh:
    """Create a prototype UV sphere mesh via bmesh for fast instancing."""
    import bmesh

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(
        bm,
        u_segments=segments,
        v_segments=ring_count,
        radius=radius,
    )
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        for poly in mesh.polygons:
            poly.use_smooth = True
    mesh.materials.append(mat)
    return mesh


def _parse_cutoffs(cutoffs_cfg: dict[str, Any]) -> dict[tuple[str, str], float]:
    """Normalize bond cutoff dictionary keys like ``'C-H'`` into symmetric pairs."""
    table: dict[tuple[str, str], float] = {}
    for key, val in cutoffs_cfg.items():
        parts = [p.strip() for p in str(key).replace("_", "-").split("-") if p.strip()]
        if len(parts) != 2:
            continue
        a, b = parts
        cutoff = float(val)
        table[(a, b)] = cutoff
        table[(b, a)] = cutoff
    return table


def _find_bonds_spatial(
    symbols: list[str],
    positions: list[Vector],
    bond_cfg: dict[str, Any],
    ghost_start_index: int | None = None,
    bond_rules: Any = None,
) -> list[tuple[int, int]]:
    """Find bonded atom index pairs using shared vectorized spatial cell-list search."""
    if len(symbols) < 2:
        return []
    try:
        import numpy as np
        from atmos_studio.core.topology import BondRules
        from atmos_studio.viewport3d import _find_bonds

        parsed_rules = (
            bond_rules
            if isinstance(bond_rules, BondRules)
            else (BondRules.from_dict(bond_rules) if isinstance(bond_rules, dict) else None)
        )
        pos_arr = np.asarray([(float(p.x), float(p.y), float(p.z)) for p in positions], dtype=np.float64)
        bi, bj = _find_bonds(
            symbols,
            pos_arr,
            bond_cfg,
            ghost_start_index=ghost_start_index,
            bond_rules=parsed_rules,
        )
        return list(zip(bi.tolist(), bj.tolist()))
    except ImportError as exc:
        _LOG.debug("viewport3d._find_bonds unavailable, using pure-Python spatial hash: %s", exc)
    mode = bond_cfg.get("mode", "table")
    if mode == "none" or not bond_cfg.get("enabled", True):
        return []
    use_unified_rules = (
        isinstance(bond_rules, dict)
        and (str(bond_rules.get("preset", "")).strip().lower() == "unified" or bool(bond_rules.get("pair_cutoffs")))
    )
    pair_windows: dict[tuple[str, str], tuple[float, float]] = {}
    unique_elems = sorted(set(symbols))
    max_cut = 0.0
    if use_unified_rules:
        tol = float(bond_rules.get("tolerance", 1.2))
        max_cap = bond_rules.get("max_cutoff")
        cap_f = float(max_cap) if max_cap is not None else None
        raw_pairs: dict[tuple[str, str], tuple[float, float]] = {}
        for k, v in dict(bond_rules.get("pair_cutoffs") or {}).items():
            parts = [p.strip().capitalize() for p in str(k).replace("_", "-").split("-") if p.strip()]
            if len(parts) != 2:
                continue
            if isinstance(v, (list, tuple)) and len(v) == 2:
                lo, hi = float(v[0]), float(v[1])
            else:
                lo, hi = 0.0, float(v)
            if hi > lo >= 0.0:
                raw_pairs[(parts[0], parts[1])] = (lo, hi)
                raw_pairs[(parts[1], parts[0])] = (lo, hi)
        for ei in unique_elems:
            for ej in unique_elems:
                if (ei, ej) in raw_pairs:
                    lo, hi = raw_pairs[(ei, ej)]
                else:
                    ri = COVALENT_RADII.get(ei, 0.75)
                    rj = COVALENT_RADII.get(ej, 0.75)
                    lo, hi = 0.0, (ri + rj) * tol
                    if cap_f is not None and hi > cap_f:
                        hi = cap_f
                if hi > lo >= 0.0:
                    pair_windows[(ei, ej)] = (lo, hi)
                    if hi > max_cut:
                        max_cut = hi
    else:
        table = _parse_cutoffs(bond_cfg.get("cutoffs", {}))
        tol = float(bond_cfg.get("covalent_tolerance", 1.2))
        for ei in unique_elems:
            for ej in unique_elems:
                if mode == "table":
                    c = table.get((ei, ej), 0.0)
                elif mode == "auto":
                    ri = COVALENT_RADII.get(ei, 0.75)
                    rj = COVALENT_RADII.get(ej, 0.75)
                    c = table.get((ei, ej), (ri + rj) * tol)
                else:
                    c = table.get((ei, ej), 0.0)
                if c > 0.0:
                    pair_windows[(ei, ej)] = (0.0, c)
                    if c > max_cut:
                        max_cut = c
    if max_cut <= 0.0:
        return []
    cell_size = max(max_cut, 0.5)
    grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for idx, pos in enumerate(positions):
        key = (math.floor(pos.x / cell_size), math.floor(pos.y / cell_size), math.floor(pos.z / cell_size))
        grid[key].append(idx)
    bonds: list[tuple[int, int]] = []
    for (gx, gy, gz), bucket in grid.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nbr_bucket = grid.get((gx + dx, gy + dy, gz + dz))
                    if not nbr_bucket:
                        continue
                    for i in bucket:
                        ei = symbols[i]
                        pi = positions[i]
                        for j in nbr_bucket:
                            if j <= i:
                                continue
                            if ghost_start_index is not None and 0 < ghost_start_index < len(symbols) and (i < ghost_start_index) != (j < ghost_start_index):
                                continue
                            win = pair_windows.get((ei, symbols[j]))
                            if win is not None:
                                dist = (positions[j] - pi).length
                                if win[0] <= dist <= win[1]:
                                    bonds.append((i, j))
    return bonds


def compute_cell_corners(origin: Vector, cell_vecs: list[Vector]) -> list[Vector]:
    """Compute the 8 corners of a (possibly triclinic) 3D periodic cell."""
    a, b, c = cell_vecs
    return [
        origin,
        origin + a,
        origin + a + b,
        origin + b,
        origin + c,
        origin + a + c,
        origin + a + b + c,
        origin + b + c,
    ]


# Keep in sync with ``core.crystallography`` (the staged Blender addon cannot import atmos_studio.core).
_LATTICE_PLANE_PALETTE_LOCAL: tuple[str, ...] = ("#2B8C9E", "#5E7891", "#8E3B52", "#B8873A")
_LATTICE_PLANE_DEFAULT_ALPHA = 0.45
_LATTICE_PLANE_DEFAULT_OFFSET = 1.0


def clip_lattice_plane_local(
    cell: Any,
    hkl: Any,
    offset: float = 1.0,
    *,
    boundary: Any = None,
    origin: Any = (0.0, 0.0, 0.0),
) -> list[tuple[float, float, float]]:
    """Self-contained NumPy twin of ``core.crystallography.lattice_plane_polygon``.

    Plane ``h*u + k*v + l*w = offset`` clipped to the fractional box ``boundary`` (default unit
    cell); returns ordered Cartesian vertices (``[]`` when the plane misses / grazes the box or
    the cell is singular).
    """
    import numpy as np

    try:
        a_mat = np.asarray(cell, dtype=np.float64).reshape(3, 3)
        h_raw = np.asarray(hkl, dtype=np.float64).reshape(3)
        off = float(offset)
        raw_b = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0) if boundary is None else tuple(float(x) for x in boundary)
        org = np.asarray(origin, dtype=np.float64).reshape(3)
    except (TypeError, ValueError):
        return []
    if (
        not np.all(np.isfinite(a_mat))
        or abs(float(np.linalg.det(a_mat))) <= 1e-9
        or not np.all(np.isfinite(h_raw))
        or not math.isfinite(off)
        or len(raw_b) != 6
        or not np.all(np.isfinite(org))
    ):
        return []
    h = np.rint(h_raw)
    if not np.any(h):
        return []
    lo = np.asarray(raw_b[0::2], dtype=np.float64)
    hi = np.asarray(raw_b[1::2], dtype=np.float64)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))) or np.any(hi <= lo):
        return []
    tol = 1e-9 * max(1.0, float(np.sum(np.abs(h) * np.maximum(np.abs(lo), np.abs(hi)))))

    frac_pts: list[Any] = []
    for ax in range(3):
        o1, o2 = (ax + 1) % 3, (ax + 2) % 3
        for s1 in (lo[o1], hi[o1]):
            for s2 in (lo[o2], hi[o2]):
                p0 = np.empty(3, dtype=np.float64)
                p0[ax], p0[o1], p0[o2] = lo[ax], s1, s2
                p1 = p0.copy()
                p1[ax] = hi[ax]
                e0 = float(h @ p0) - off
                e1 = float(h @ p1) - off
                if abs(e0) <= tol:
                    frac_pts.append(p0)
                if abs(e1) <= tol:
                    frac_pts.append(p1)
                if (e0 < -tol and e1 > tol) or (e0 > tol and e1 < -tol):
                    frac_pts.append(p0 + (e0 / (e0 - e1)) * (p1 - p0))
    if len(frac_pts) < 3:
        return []
    cart = np.asarray(frac_pts, dtype=np.float64) @ a_mat
    uniq: list[Any] = []
    for p in cart:
        if all(float(np.linalg.norm(p - q)) > 1e-6 for q in uniq):
            uniq.append(p)
    if len(uniq) < 3:
        return []
    pts = np.asarray(uniq, dtype=np.float64)
    g = h @ np.linalg.inv(a_mat).T
    g_norm = float(np.linalg.norm(g))
    if not math.isfinite(g_norm) or g_norm <= 1e-12:
        return []
    normal = g / g_norm
    centroid = pts.mean(axis=0)
    rel = pts - centroid
    rel_norms = np.linalg.norm(rel, axis=1)
    far = int(np.argmax(rel_norms))
    far_norm = float(rel_norms[far])
    if not math.isfinite(far_norm) or far_norm <= 1e-12:
        return []
    e1v = rel[far] / far_norm
    e2v = np.cross(normal, e1v)
    ordered = pts[np.argsort(np.arctan2(rel @ e2v, rel @ e1v), kind="stable")]
    area_vec = np.zeros(3, dtype=np.float64)
    for i in range(len(ordered)):
        area_vec += np.cross(ordered[i] - centroid, ordered[(i + 1) % len(ordered)] - centroid)
    if float(np.linalg.norm(area_vec)) <= 1e-10:
        return []
    return [(float(p[0]), float(p[1]), float(p[2])) for p in (ordered + org)]


def resolve_lattice_plane_meshes(structure: dict[str, Any], style: dict[str, Any]) -> list[dict[str, Any]]:
    """Lattice-plane polygons for Cycles, mirroring ``viewport3d._resolve_lattice_plane_meshes``.

    The Studio GUI precomputes ``structure["lattice_planes"]`` against the unit cell and the displayed
    boundary box (OpenGL parity); otherwise ``style["lattice_planes"]`` specs are clipped to the
    displayed cell box of ``structure``.
    """
    def _safe_hex(raw: Any, fallback: str) -> str:
        s = str(raw or "").strip().upper()
        if len(s) == 7 and s.startswith("#") and all(ch in "0123456789ABCDEF" for ch in s[1:]):
            return s
        return fallback

    pre = structure.get("lattice_planes")
    if isinstance(pre, list):
        out_pre: list[dict[str, Any]] = []
        for idx, item in enumerate(pre):
            if not isinstance(item, dict):
                continue
            verts = item.get("vertices") or []
            if not isinstance(verts, (list, tuple)) or len(verts) < 3:
                continue
            parsed_verts: list[tuple[float, float, float]] = []
            valid_verts = True
            for v in verts:
                if not isinstance(v, (list, tuple)) or len(v) != 3:
                    valid_verts = False
                    break
                try:
                    pt = (float(v[0]), float(v[1]), float(v[2]))
                except (TypeError, ValueError):
                    valid_verts = False
                    break
                if not all(math.isfinite(c) for c in pt):
                    valid_verts = False
                    break
                parsed_verts.append(pt)
            if not valid_verts:
                continue
            plane = dict(item)
            plane["color"] = _safe_hex(
                plane.get("color"), _LATTICE_PLANE_PALETTE_LOCAL[idx % len(_LATTICE_PLANE_PALETTE_LOCAL)]
            )
            try:
                raw_a = float(plane.get("alpha", _LATTICE_PLANE_DEFAULT_ALPHA))
            except (TypeError, ValueError):
                raw_a = _LATTICE_PLANE_DEFAULT_ALPHA
            plane["alpha"] = max(0.0, min(1.0, raw_a if math.isfinite(raw_a) else _LATTICE_PLANE_DEFAULT_ALPHA))
            plane["vertices"] = parsed_verts
            out_pre.append(plane)
        return out_pre
    specs = style.get("lattice_planes")
    if not isinstance(specs, list) or not specs or not bool(structure.get("has_cell", True)):
        return []
    cell = structure.get("cell")
    if not isinstance(cell, (list, tuple)) or len(cell) != 3:
        return []
    origin = structure.get("origin", [0.0, 0.0, 0.0])
    out: list[dict[str, Any]] = []
    for idx, spec in enumerate(specs):
        if not isinstance(spec, dict) or not isinstance(spec.get("hkl"), (list, tuple)) or len(spec["hkl"]) != 3:
            continue
        try:
            hkl = [int(round(float(v))) for v in spec["hkl"]]
            offset = float(spec.get("offset", _LATTICE_PLANE_DEFAULT_OFFSET))
            raw_a = float(spec.get("alpha", _LATTICE_PLANE_DEFAULT_ALPHA))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(offset) and math.isfinite(raw_a)):
            continue
        color = _safe_hex(spec.get("color"), _LATTICE_PLANE_PALETTE_LOCAL[idx % len(_LATTICE_PLANE_PALETTE_LOCAL)])
        out.append({
            "hkl": hkl,
            "offset": offset,
            "color": color,
            "alpha": max(0.0, min(1.0, raw_a)),
            "visible": bool(spec.get("visible", True)),
            "label": str(spec.get("label") or ""),
            "vertices": clip_lattice_plane_local(cell, hkl, offset, origin=origin),
        })
    return out


def _direction_to_quaternion(view_dir: Vector, up_hint: Vector | None = None) -> Quaternion:
    """Compute Blender camera orientation looking along ``-view_dir`` without pole singularities."""
    forward = (-view_dir).normalized()
    up = (up_hint if up_hint is not None else Vector((0.0, 0.0, 1.0))).normalized()
    if abs(forward.dot(up)) > 0.999:
        up = Vector((0.0, 1.0, 0.0)) if abs(forward.z) > 0.9 else Vector((0.0, 0.0, 1.0))
    right = forward.cross(up).normalized()
    cam_up = right.cross(forward).normalized()
    # Camera local axes in world space: +X = right, +Y = cam_up, +Z = -forward (= view_dir)
    rot_mat = Matrix((right, cam_up, -forward)).transposed()
    return rot_mat.to_quaternion()


def resolve_preset_orientation(
    preset: str,
    cell_vecs: list[Vector] | None = None,
) -> Quaternion:
    """Return camera quaternion for a named view preset (``iso``, ``side-oblique``, ``a/b/c``, ``a*/b*/c*``)."""
    name = preset.lower().strip()
    if name == "iso":
        az, el = math.radians(35.0), math.radians(20.0)
        view_dir = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
        return (-view_dir).to_track_quat("-Z", "Y")
    if name == "side-oblique":
        az, el = math.radians(25.0), math.radians(10.0)
        view_dir = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
        return (-view_dir).to_track_quat("-Z", "Y")
    a = cell_vecs[0] if cell_vecs and cell_vecs[0].length > 1e-6 else Vector((1.0, 0.0, 0.0))
    b = cell_vecs[1] if cell_vecs and cell_vecs[1].length > 1e-6 else Vector((0.0, 1.0, 0.0))
    c = cell_vecs[2] if cell_vecs and cell_vecs[2].length > 1e-6 else Vector((0.0, 0.0, 1.0))
    if name == "a":
        return _direction_to_quaternion(a.normalized(), c.normalized())
    if name == "b":
        return _direction_to_quaternion(b.normalized(), c.normalized())
    if name == "c":
        up_c = c.cross(a)
        return _direction_to_quaternion(c.normalized(), up_c.normalized() if up_c.length > 1e-6 else b.normalized())
    if name == "a*":
        na = b.cross(c)
        return _direction_to_quaternion((na if na.length > 1e-6 else a).normalized(), c.normalized())
    if name == "b*":
        nb = c.cross(a)
        return _direction_to_quaternion((nb if nb.length > 1e-6 else b).normalized(), c.normalized())
    if name == "c*":
        nc = a.cross(b)
        nc_v = (nc if nc.length > 1e-6 else c).normalized()
        up_nc = nc_v.cross(a)
        return _direction_to_quaternion(nc_v, up_nc.normalized() if up_nc.length > 1e-6 else b.normalized())
    raise ValueError(f"Unknown view preset {preset!r}. Expected one of {VIEW_PRESETS}.")


def _collect_extra_framing_vectors(
    polyhedra: list[dict[str, Any]] | None,
    isosurfaces: list[dict[str, Any]] | None,
) -> list[Vector]:
    extra: list[Vector] = []
    for coll in (polyhedra or (), isosurfaces or ()):
        for item in coll:
            if not isinstance(item, dict):
                continue
            verts = item.get("vertices")
            if verts is None:
                continue
            for v in verts:
                if len(v) >= 3:
                    extra.append(Vector((float(v[0]), float(v[1]), float(v[2]))))
    return extra


def compute_framing_points(
    positions: list[Vector],
    radii: list[float],
    has_cell: bool,
    origin: Vector,
    cell_vecs: list[Vector],
    crop_z: tuple[float, float] | None,
    *,
    show_atoms: bool = True,
    polyhedra: list[dict[str, Any]] | None = None,
    isosurfaces: list[dict[str, Any]] | None = None,
) -> tuple[Vector, list[Vector]]:
    """Compute target center and 8 bounding points for orthographic/perspective framing."""
    if has_cell:
        a, b, c = cell_vecs
        corners = compute_cell_corners(origin, cell_vecs)
        if crop_z is not None and show_atoms and positions:
            pad_bot, pad_top = crop_z
            zs = [p.z for p in positions]
            zmin = min(zs) - pad_bot
            zmax = max(zs) + pad_top
            base = [origin, origin + a, origin + a + b, origin + b]
            if abs(c.z) > 1e-6:
                t_min = (zmin - origin.z) / c.z
                t_max = (zmax - origin.z) / c.z
                pts_frame = [p + c * t_min for p in base] + [p + c * t_max for p in base]
            else:
                pts_frame = [Vector((p.x, p.y, zmin)) for p in base] + [Vector((p.x, p.y, zmax)) for p in base]
            target = sum(pts_frame, Vector((0.0, 0.0, 0.0))) * (1.0 / len(pts_frame))
            return target, pts_frame
        target = origin + 0.5 * (a + b + c)
        return target, list(corners)

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    if show_atoms and positions:
        xs.extend(p.x - r for p, r in zip(positions, radii))
        xs.extend(p.x + r for p, r in zip(positions, radii))
        ys.extend(p.y - r for p, r in zip(positions, radii))
        ys.extend(p.y + r for p, r in zip(positions, radii))
        if crop_z is not None:
            raw_zs = [p.z for p in positions]
            zs.extend([min(raw_zs) - crop_z[0], max(raw_zs) + crop_z[1]])
        else:
            zs.extend(p.z - r for p, r in zip(positions, radii))
            zs.extend(p.z + r for p, r in zip(positions, radii))
    for ev in _collect_extra_framing_vectors(polyhedra, isosurfaces):
        xs.append(ev.x)
        ys.append(ev.y)
        zs.append(ev.z)

    if not xs:
        return Vector((0.0, 0.0, 0.0)), [Vector((0.0, 0.0, 0.0))]

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    zmin, zmax = min(zs), max(zs)
    target = Vector((0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)))
    pts_frame = [
        Vector((px, py, pz))
        for px in (xmin, xmax)
        for py in (ymin, ymax)
        for pz in (zmin, zmax)
    ]
    return target, pts_frame


def fit_camera_to_points(
    cam_obj: bpy.types.Object,
    rot_quat: Quaternion,
    target: Vector,
    pts_frame: list[Vector],
    aspect: float,
    margin: float = 1.08,
    base_distance: float = 200.0,
    base_clip_end: float = 1000.0,
    *,
    atom_spheres: tuple[list[Vector], list[float]] | None = None,
    extra_points: list[Vector] | None = None,
    crop_z: tuple[float, float] | None = None,
) -> None:
    """Position camera along ``rot_quat`` looking at ``target`` and fit ORTHO scale or PERSP distance."""
    view_dir = (rot_quat @ Vector((0.0, 0.0, 1.0))).normalized()
    max_extent = max(((p - target).length for p in pts_frame), default=10.0)
    cam_rot_inv = rot_quat.inverted()
    xs_c, ys_c, zs_c = [], [], []
    for p in pts_frame:
        pc = cam_rot_inv @ (p - target)
        xs_c.append(abs(pc.x))
        ys_c.append(abs(pc.y))
        zs_c.append(pc.z)
    if atom_spheres is not None and crop_z is None:
        a_pos, a_rad = atom_spheres
        for p, r in zip(a_pos, a_rad):
            pc = cam_rot_inv @ (p - target)
            xs_c.append(abs(pc.x) + r)
            ys_c.append(abs(pc.y) + r)
            zs_c.append(pc.z + r)
            max_extent = max(max_extent, (p - target).length + r)
    if extra_points:
        for p in extra_points:
            pc = cam_rot_inv @ (p - target)
            xs_c.append(abs(pc.x))
            ys_c.append(abs(pc.y))
            zs_c.append(pc.z)
            max_extent = max(max_extent, (p - target).length)
    half_w = max(xs_c, default=0.5)
    half_h = max(ys_c, default=0.5)
    half_w = max(half_w, 0.5) * margin
    half_h = max(half_h, 0.5) * margin
    eff_aspect = max(0.05, float(aspect))
    sfit = str(cam_obj.data.sensor_fit).upper()
    is_vert = (sfit == "VERTICAL") or (sfit == "AUTO" and eff_aspect < 1.0)
    if is_vert:
        ortho_req = max(2.0 * half_h, 2.0 * half_w / eff_aspect)
    else:
        ortho_req = max(2.0 * half_w, 2.0 * half_h * eff_aspect)

    if str(cam_obj.data.type).upper() == "PERSP":
        lens = max(1.0, float(cam_obj.data.lens))
        sw = max(1.0, float(cam_obj.data.sensor_width))
        sh = max(1.0, float(cam_obj.data.sensor_height))
        sensor = sh if sfit == "VERTICAL" else sw
        if is_vert:
            dist_h = half_h * (2.0 * lens / sensor)
            dist_w = half_w * (2.0 * lens / (sensor * eff_aspect))
        else:
            dist_w = half_w * (2.0 * lens / sensor)
            dist_h = half_h * (2.0 * lens * eff_aspect / sensor)
        z_front = max(zs_c, default=0.0)
        dist = max(0.5, max(half_w, half_h, dist_w, dist_h) + z_front * 0.5)
        cam_obj.location = target + view_dir * dist
        cam_obj.rotation_mode = "QUATERNION"
        cam_obj.rotation_quaternion = rot_quat
        cam_obj.data.clip_start = 0.5
        cam_obj.data.clip_end = max(base_clip_end, dist + max_extent * 4.0)
        cam_obj.data.ortho_scale = ortho_req
        return

    dist = max(base_distance, max_extent * 4.0)
    cam_obj.location = target + view_dir * dist
    cam_obj.rotation_mode = "QUATERNION"
    cam_obj.rotation_quaternion = rot_quat
    cam_obj.data.clip_start = 1.0
    cam_obj.data.clip_end = max(base_clip_end, dist + max_extent * 4.0)
    cam_obj.data.ortho_scale = ortho_req


def _apply_camera_dof(
    cam_obj: bpy.types.Object,
    view: str | dict[str, Any],
    framing_data: dict[str, Any] | None = None,
    style: dict[str, Any] | None = None,
) -> None:
    """Configure Blender Cycles Depth-of-Field (Bokeh) on ``cam_obj`` (supports explicit ``dof_fstop``)."""
    dof = getattr(cam_obj.data, "dof", None)
    if dof is None:
        return

    dof_cfg = (framing_data or {}).get("dof") or ((style or {}).get("camera", {}) or {}).get("dof")
    if isinstance(view, dict) and "dof_enabled" in view:
        if not bool(view.get("dof_enabled")):
            dof.use_dof = False
            return
        cam_obj.rotation_mode = "QUATERNION"
        back = (cam_obj.rotation_quaternion @ Vector((0.0, 0.0, 1.0))).normalized()
        tgt = framing_data["target"] if (framing_data and "target" in framing_data) else Vector((0.0, 0.0, 0.0))
        cam_dist = float((cam_obj.location - tgt).dot(back))
        if "dof_focus_distance" in view and not bool(view.get("fit_to_scene", False)):
            d_focus = max(0.5, float(view["dof_focus_distance"]))
        elif "dof_focus_offset" in view:
            offset = float(view["dof_focus_offset"])
            d_focus = max(0.5, cam_dist - offset)
        elif isinstance(dof_cfg, dict):
            fp = dof_cfg.get("focus_point")
            if isinstance(fp, (list, tuple)) and len(fp) == 3:
                offset = float((Vector((float(fp[0]), float(fp[1]), float(fp[2]))) - tgt).dot(back))
            else:
                offset = float(dof_cfg.get("focus_offset", 0.0))
            d_focus = max(0.5, cam_dist - offset)
        else:
            d_focus = max(0.5, cam_dist)
        raw_ap = view.get("dof_aperture")
        if raw_ap is None and isinstance(dof_cfg, dict):
            raw_ap = dof_cfg.get("aperture")
        aperture = max(1e-4, float(raw_ap if raw_ap is not None else 0.072))
        dof.use_dof = True
        dof.focus_distance = d_focus
        raw_fstop = view.get("dof_fstop", view.get("fstop"))
        if raw_fstop is None and isinstance(dof_cfg, dict):
            raw_fstop = dof_cfg.get("fstop", dof_cfg.get("aperture_fstop"))
        if raw_fstop is not None and float(raw_fstop) > 0.0:
            dof.aperture_fstop = float(raw_fstop)
            cam_obj.data["atomic_dof_fstop"] = float(raw_fstop)
        else:
            dof.aperture_fstop = max(0.0005, 1.0 / (2.0 * aperture * d_focus))
        raw_blades = view.get("dof_blades")
        if raw_blades is None and isinstance(dof_cfg, dict):
            raw_blades = dof_cfg.get("blades")
        dof.aperture_blades = int(raw_blades if raw_blades is not None else 0)
        cam_obj.data["atomic_dof_aperture"] = float(aperture)
        cam_obj.data["atomic_dof_focus_offset"] = float(cam_dist - d_focus)
        return

    if isinstance(dof_cfg, dict) and bool(dof_cfg.get("enabled", False)):
        cam_obj.rotation_mode = "QUATERNION"
        back = (cam_obj.rotation_quaternion @ Vector((0.0, 0.0, 1.0))).normalized()
        tgt = framing_data["target"] if (framing_data and "target" in framing_data) else Vector((0.0, 0.0, 0.0))
        cam_dist = float((cam_obj.location - tgt).dot(back))
        fp = dof_cfg.get("focus_point")
        if isinstance(fp, (list, tuple)) and len(fp) == 3:
            offset = float((Vector((float(fp[0]), float(fp[1]), float(fp[2]))) - tgt).dot(back))
        else:
            offset = float(dof_cfg.get("focus_offset", 0.0))
        d_focus = max(0.5, cam_dist - offset)
        aperture = max(1e-4, float(dof_cfg.get("aperture", 0.072)))
        dof.use_dof = True
        dof.focus_distance = d_focus
        raw_fstop = dof_cfg.get("fstop", dof_cfg.get("aperture_fstop"))
        if raw_fstop is not None and float(raw_fstop) > 0.0:
            dof.aperture_fstop = float(raw_fstop)
            cam_obj.data["atomic_dof_fstop"] = float(raw_fstop)
        else:
            dof.aperture_fstop = max(0.0005, 1.0 / (2.0 * aperture * d_focus))
        dof.aperture_blades = int(dof_cfg.get("blades", 0))
        cam_obj.data["atomic_dof_aperture"] = float(aperture)
        cam_obj.data["atomic_dof_focus_offset"] = float(offset)
    else:
        dof.use_dof = False


def apply_camera_view(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    view: str | dict[str, Any],
    framing_data: dict[str, Any] | None = None,
    style: dict[str, Any] | None = None,
    fit_override: bool = False,
) -> None:
    """Apply either a named view preset or a loaded ``view.json`` dictionary (ORTHO or PERSP)."""
    cam_cfg = (style or {}).get("camera", {})
    margin = float(cam_cfg.get("margin", 1.08))
    base_dist = float(cam_cfg.get("distance", 200.0))
    base_clip_end = float(cam_cfg.get("clip_end", 1000.0))
    aspect = scene.render.resolution_x / max(1, scene.render.resolution_y)

    if isinstance(view, str):
        cam_obj.data.type = str(cam_cfg.get("type", "ORTHO")).upper()
        cam_obj.data.sensor_fit = str(cam_cfg.get("sensor_fit", "AUTO")).upper()
        cam_obj.data.sensor_width = float(cam_cfg.get("sensor_width", 36.0))
        cam_obj.data.sensor_height = float(cam_cfg.get("sensor_height", 24.0))
        cam_obj.data.lens = float(cam_cfg.get("lens", 50.0))
        cell_vecs = framing_data.get("cell_vecs") if framing_data else None
        rot_quat = resolve_preset_orientation(view, cell_vecs)
        if framing_data is not None:
            fit_camera_to_points(
                cam_obj=cam_obj,
                rot_quat=rot_quat,
                target=framing_data["target"],
                pts_frame=framing_data["pts_frame"],
                aspect=aspect,
                margin=margin,
                base_distance=base_dist,
                base_clip_end=base_clip_end,
                atom_spheres=framing_data.get("atom_spheres"),
                extra_points=framing_data.get("extra_points"),
                crop_z=framing_data.get("crop_z"),
            )
        else:
            cam_obj.rotation_mode = "QUATERNION"
            cam_obj.rotation_quaternion = rot_quat
        _apply_camera_dof(cam_obj, view, framing_data=framing_data, style=style)
        return

    # Dict view (from view.json)
    if "resolution" in view and len(view["resolution"]) == 2:
        scene.render.resolution_x = int(view["resolution"][0])
        scene.render.resolution_y = int(view["resolution"][1])
        aspect = scene.render.resolution_x / max(1, scene.render.resolution_y)

    cam_type = str(view.get("camera_type", cam_cfg.get("type", "ORTHO"))).upper()
    cam_obj.data.type = cam_type
    if "sensor_fit" in view or "sensor_fit" in cam_cfg:
        cam_obj.data.sensor_fit = str(view.get("sensor_fit", cam_cfg.get("sensor_fit", "AUTO"))).upper()
    if "sensor_width" in view or "sensor_width" in cam_cfg:
        cam_obj.data.sensor_width = float(view.get("sensor_width", cam_cfg.get("sensor_width", 36.0)))
    if "sensor_height" in view or "sensor_height" in cam_cfg:
        cam_obj.data.sensor_height = float(view.get("sensor_height", cam_cfg.get("sensor_height", 24.0)))
    if "lens" in view or "lens" in cam_cfg:
        cam_obj.data.lens = float(view.get("lens", cam_cfg.get("lens", 50.0)))

    if "rotation_quaternion" in view:
        q = view["rotation_quaternion"]
        rot_quat = Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3]))).normalized()
    elif "preset" in view:
        cell_vecs = framing_data.get("cell_vecs") if framing_data else None
        rot_quat = resolve_preset_orientation(str(view["preset"]), cell_vecs)
    else:
        raise ValueError("view.json must contain 'rotation_quaternion' or 'preset'.")

    fit_to_scene = fit_override or bool(view.get("fit_to_scene", False))
    if fit_to_scene and framing_data is not None:
        fit_camera_to_points(
            cam_obj=cam_obj,
            rot_quat=rot_quat,
            target=framing_data["target"],
            pts_frame=framing_data["pts_frame"],
            aspect=aspect,
            margin=margin,
            base_distance=base_dist,
            base_clip_end=base_clip_end,
            atom_spheres=framing_data.get("atom_spheres"),
            extra_points=framing_data.get("extra_points"),
            crop_z=framing_data.get("crop_z"),
        )
        _apply_camera_dof(cam_obj, view, framing_data=framing_data, style=style)
        return

    if "location" not in view:
        raise ValueError("Exact view.json requires 'location'.")
    if cam_type != "PERSP" and "ortho_scale" not in view:
        raise ValueError("Exact ORTHO view.json requires 'location' and 'ortho_scale'.")
    cam_obj.location = Vector(view["location"])
    cam_obj.rotation_mode = "QUATERNION"
    cam_obj.rotation_quaternion = rot_quat
    if "ortho_scale" in view:
        cam_obj.data.ortho_scale = float(view["ortho_scale"])
    cam_obj.data.clip_start = float(view.get("clip_start", cam_cfg.get("clip_start", 0.5 if cam_type == "PERSP" else 1.0)))
    cam_obj.data.clip_end = float(view.get("clip_end", cam_cfg.get("clip_end", 1000.0)))
    _apply_camera_dof(cam_obj, view, framing_data=framing_data, style=style)


def export_camera_view(scene: bpy.types.Scene, cam_obj: bpy.types.Object) -> dict[str, Any]:
    """Serialize the current camera transform, ortho_scale/lens, sensor, and DOF settings to dict."""
    cam_obj.rotation_mode = "QUATERNION"
    q = cam_obj.rotation_quaternion
    loc = cam_obj.location
    dof = getattr(cam_obj.data, "dof", None)
    out = {
        "schema_version": SCHEMA_VERSION,
        "camera_type": cam_obj.data.type,
        "location": [float(loc.x), float(loc.y), float(loc.z)],
        "rotation_quaternion": [float(q.w), float(q.x), float(q.y), float(q.z)],
        "ortho_scale": float(cam_obj.data.ortho_scale),
        "lens": float(cam_obj.data.lens),
        "sensor_fit": str(getattr(cam_obj.data, "sensor_fit", "AUTO")),
        "sensor_width": float(getattr(cam_obj.data, "sensor_width", 36.0)),
        "sensor_height": float(getattr(cam_obj.data, "sensor_height", 24.0)),
        "clip_start": float(cam_obj.data.clip_start),
        "clip_end": float(cam_obj.data.clip_end),
        "resolution": [int(scene.render.resolution_x), int(scene.render.resolution_y)],
        "fit_to_scene": False,
        "dof_enabled": bool(dof.use_dof) if dof is not None else False,
        "dof_focus_distance": float(dof.focus_distance) if dof is not None else 200.0,
        "dof_focus_offset": float(cam_obj.data.get("atomic_dof_focus_offset", 0.0)),
        "dof_aperture": float(cam_obj.data.get("atomic_dof_aperture", 0.072)),
        "dof_blades": int(dof.aperture_blades) if dof is not None else 0,
    }
    if dof is not None and bool(dof.use_dof):
        out["dof_fstop"] = float(dof.aperture_fstop)
    return out


def _configure_world_dome(world_nt: Any, bg: Any, wcol: tuple[float, float, float, float], *, use_dome: bool) -> None:
    """Wire a procedural softbox studio hemisphere dome into ``bg.inputs['Color']`` for Cycles."""
    bg.inputs["Color"].default_value = wcol
    nodes = getattr(world_nt, "nodes", None)
    links = getattr(world_nt, "links", None)
    if nodes is None or links is None or not hasattr(nodes, "new") or not hasattr(nodes, "remove"):
        return
    try:
        for node in list(nodes):
            if str(getattr(node, "name", "")).startswith("atmos_dome_"):
                nodes.remove(node)
        for link in list(links):
            if getattr(link, "to_socket", None) == bg.inputs["Color"]:
                links.remove(link)
        if not use_dome:
            return
        tc = nodes.new("ShaderNodeTexCoord")
        tc.name = "atmos_dome_tc"
        sep = nodes.new("ShaderNodeSeparateXYZ")
        sep.name = "atmos_dome_sep"
        mr = nodes.new("ShaderNodeMapRange")
        mr.name = "atmos_dome_map"
        mr.clamp = True
        mr.inputs["From Min"].default_value = -1.0
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 1.0
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.name = "atmos_dome_ramp"
        ramp.color_ramp.interpolation = "B_SPLINE"
        elems = ramp.color_ramp.elements
        elems[0].position = 0.0
        elems[0].color = (wcol[0] * 0.34, wcol[1] * 0.36, wcol[2] * 0.40, 1.0)
        elems[1].position = 0.88
        elems[1].color = (min(1.0, wcol[0] * 1.15), min(1.0, wcol[1] * 1.15), min(1.0, wcol[2] * 1.16), 1.0)
        mid = elems.new(0.50)
        mid.color = (wcol[0] * 0.90, wcol[1] * 0.91, wcol[2] * 0.93, 1.0)
        links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        links.new(sep.outputs["Z"], mr.inputs["Value"])
        links.new(mr.outputs["Result"], ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], bg.inputs["Color"])
    except Exception as exc:
        _LOG.debug("Procedural studio world dome unavailable, using flat world color: %s", exc)


def configure_render_and_world(scene: bpy.types.Scene, style: dict[str, Any]) -> None:
    """Apply Cycles device, adaptive sampling, bounce caps, denoising, and world settings."""
    render_cfg = style.get("render", {})
    scene.render.engine = render_cfg.get("engine", "CYCLES")

    if scene.render.engine == "CYCLES":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        gpu_ok = False
        active_backend = "CPU"
        raw_prio = list(render_cfg.get("device_priority", ["OPTIX", "CUDA", "METAL", "HIP", "ONEAPI", "CPU"]))
        if raw_prio == ["OPTIX", "CUDA", "CPU"]:
            raw_prio = ["OPTIX", "CUDA", "METAL", "HIP", "ONEAPI", "CPU"]
        if sys.platform == "darwin" and "METAL" in raw_prio:
            raw_prio = ["METAL"] + [b for b in raw_prio if b != "METAL"]
        for backend in raw_prio:
            if backend == "CPU":
                break
            try:
                prefs.compute_device_type = backend
                if hasattr(prefs, "refresh_devices"):
                    prefs.refresh_devices()
                else:
                    prefs.get_devices()
                devs = [d for d in prefs.devices if d.type == backend]
                if devs:
                    # Strictly isolate GPU rendering (especially critical on Apple Silicon unified memory).
                    for d in prefs.devices:
                        d.use = d.type == backend
                    if backend == "METAL":
                        if hasattr(prefs, "metalrt"):
                            try:
                                prefs.metalrt = str(render_cfg.get("metalrt", "AUTO")).upper()
                            except Exception as exc:
                                _LOG.debug("Failed to set METAL metalrt: %s", exc)
                        if hasattr(prefs, "kernel_optimization_level"):
                            try:
                                prefs.kernel_optimization_level = str(
                                    render_cfg.get("kernel_optimization_level", "FULL")
                                ).upper()
                            except Exception as exc:
                                _LOG.debug("Failed to set METAL kernel_optimization_level: %s", exc)
                    scene.cycles.device = "GPU"
                    gpu_ok = True
                    active_backend = backend
                    dev_names = ", ".join(getattr(d, "name", backend) for d in devs)
                    print(f"Using Cycles backend: {backend} ({dev_names})")
                    break
            except Exception as exc:
                _LOG.debug("Cycles backend %s unavailable: %s", backend, exc)
        if not gpu_ok:
            scene.cycles.device = "CPU"
            print("Using Cycles backend: CPU")

        _apply_production_cycles_settings(scene, style, active_backend=active_backend, include_scene_objects=False)

    scene.render.film_transparent = bool(render_cfg.get("film_transparent", True))
    scene.render.image_settings.file_format = render_cfg.get("file_format", "PNG")
    scene.render.image_settings.color_mode = render_cfg.get("color_mode", "RGBA")
    scene.render.image_settings.color_depth = str(render_cfg.get("color_depth", "8"))

    vs = getattr(scene, "view_settings", None)
    if vs is not None:
        vt = render_cfg.get("view_transform")
        if vt:
            try:
                vs.view_transform = str(vt)
            except Exception as exc:
                _LOG.debug("view_transform %r unavailable, trying Filmic: %s", vt, exc)
                try:
                    vs.view_transform = "Filmic"
                except Exception as exc2:
                    _LOG.debug("Filmic view_transform fallback unavailable: %s", exc2)
        look = render_cfg.get("look")
        if look:
            try:
                vs.look = str(look)
            except Exception as exc:
                _LOG.debug("Failed to set view_settings.look=%r: %s", look, exc)
        if "exposure" in render_cfg and render_cfg["exposure"] is not None:
            try:
                vs.exposure = float(render_cfg["exposure"])
            except Exception as exc:
                _LOG.debug("Failed to set view_settings.exposure: %s", exc)

    world_cfg = style.get("world", {})
    world = scene.world or bpy.data.worlds.new("AtomicWorld")
    scene.world = world
    if world.node_tree is None and hasattr(world, "use_nodes"):
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is None:
        bg = world.node_tree.nodes.new("ShaderNodeBackground")
        wout = world.node_tree.nodes.get("World Output") or world.node_tree.nodes.new("ShaderNodeOutputWorld")
        world.node_tree.links.new(bg.outputs["Background"], wout.inputs["Surface"])
    if bg is not None:
        raw_wcol = world_cfg.get("color", [0.90, 0.92, 0.95, 1.0])
        if len(raw_wcol) == 3:
            wcol = (float(raw_wcol[0]), float(raw_wcol[1]), float(raw_wcol[2]), 1.0)
        else:
            wcol = (float(raw_wcol[0]), float(raw_wcol[1]), float(raw_wcol[2]), float(raw_wcol[3]))
        _configure_world_dome(world.node_tree, bg, wcol, use_dome=(scene.render.engine == "CYCLES"))
        bg.inputs["Strength"].default_value = float(world_cfg.get("strength", 0.38))


def _create_configured_light(
    col: bpy.types.Collection,
    name: str,
    target: Vector,
    cfg: dict[str, Any],
    default_energy: float,
    default_size: float,
    default_az: float,
    default_el: float,
    default_dist: float,
) -> None:
    """Create an AREA / SPOT / POINT / SUN light with optional strip ``size_y``, ``offset``, and color."""
    ltype = str(cfg.get("type", "AREA")).upper()
    ldata = bpy.data.lights.new(name, type=ltype)
    ldata.energy = float(cfg.get("energy", default_energy))
    if "color" in cfg:
        ldata.color = _parse_light_rgb(cfg["color"])
    if ltype == "AREA":
        sx = float(cfg.get("size", cfg.get("size_x", default_size)))
        sy = cfg.get("size_y")
        if sy is not None:
            if hasattr(ldata, "shape"):
                ldata.shape = "RECTANGLE"
            ldata.size = sx
            ldata.size_y = float(sy)
        else:
            ldata.size = sx
    elif ltype == "SPOT":
        if "spot_size_deg" in cfg:
            ldata.spot_size = math.radians(float(cfg["spot_size_deg"]))
        if "spot_blend" in cfg:
            ldata.spot_blend = float(cfg["spot_blend"])
        if "shadow_soft_size" in cfg:
            ldata.shadow_soft_size = float(cfg["shadow_soft_size"])
    elif ltype in ("POINT", "SUN"):
        if "shadow_soft_size" in cfg and hasattr(ldata, "shadow_soft_size"):
            ldata.shadow_soft_size = float(cfg["shadow_soft_size"])
        if ltype == "SUN" and "angle_deg" in cfg and hasattr(ldata, "angle"):
            ldata.angle = math.radians(float(cfg["angle_deg"]))

    aim_at = Vector(cfg["target"]) if isinstance(cfg.get("target"), (list, tuple)) and len(cfg["target"]) == 3 else target
    lobj = bpy.data.objects.new(name, ldata)
    if isinstance(cfg.get("location"), (list, tuple)) and len(cfg["location"]) == 3:
        lobj.location = Vector(cfg["location"])
    elif isinstance(cfg.get("offset"), (list, tuple)) and len(cfg["offset"]) == 3:
        lobj.location = aim_at + Vector(cfg["offset"])
    else:
        az = math.radians(float(cfg.get("azimuth_deg", default_az)))
        el = math.radians(float(cfg.get("elevation_deg", default_el)))
        dist = float(cfg.get("distance", default_dist))
        ldir = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))).normalized()
        lobj.location = aim_at + ldir * dist

    if isinstance(cfg.get("rotation_deg"), (list, tuple)) and len(cfg["rotation_deg"]) == 3:
        lobj.rotation_euler = tuple(math.radians(float(a)) for a in cfg["rotation_deg"])
    else:
        to_target = aim_at - lobj.location
        if to_target.length > 1e-6:
            lobj.rotation_mode = "QUATERNION"
            lobj.rotation_quaternion = to_target.normalized().to_track_quat("-Z", "Y")
    col.objects.link(lobj)


def _orient_atomic_sun(
    sun_obj: bpy.types.Object,
    target: Vector,
    sun_cfg: dict[str, Any],
    cam_obj: bpy.types.Object | None = None,
) -> None:
    """Aim ``AtomicSun`` from camera-space Key Light Hemisphere angles or legacy offset/rotation."""
    az_raw = sun_cfg.get("key_light_azimuth")
    el_raw = sun_cfg.get("key_light_elevation")
    if az_raw is not None and el_raw is not None:
        el = math.radians(max(5.0, min(89.0, float(el_raw))))
        az = math.radians(float(az_raw))
        lx = math.cos(el) * math.cos(az)
        ly = math.cos(el) * math.sin(az)
        lz = math.sin(el)
        if cam_obj is not None:
            rot_m = (
                cam_obj.rotation_quaternion.to_matrix()
                if cam_obj.rotation_mode == "QUATERNION"
                else cam_obj.rotation_euler.to_matrix()
            )
            cam_right = Vector((rot_m[0][0], rot_m[1][0], rot_m[2][0])).normalized()
            cam_up = Vector((rot_m[0][1], rot_m[1][1], rot_m[2][1])).normalized()
            cam_back = Vector((rot_m[0][2], rot_m[1][2], rot_m[2][2])).normalized()
            world_dir = (cam_right * lx + cam_up * ly + cam_back * lz).normalized()
        else:
            world_dir = Vector((lx, ly, lz)).normalized()
        sun_obj.location = target + world_dir * 25.0
        sun_obj.rotation_mode = "QUATERNION"
        sun_obj.rotation_quaternion = (-world_dir).to_track_quat("-Z", "Y")
    elif isinstance(sun_cfg.get("offset"), (list, tuple)) and len(sun_cfg["offset"]) == 3:
        off = Vector(sun_cfg["offset"])
        sun_obj.location = target + off
        if off.length > 1e-6:
            sun_obj.rotation_mode = "QUATERNION"
            sun_obj.rotation_quaternion = (-off.normalized()).to_track_quat("-Z", "Y")
    else:
        rot_deg = sun_cfg.get("rotation_deg", [35.0, -20.0, 30.0])
        sun_obj.rotation_euler = tuple(math.radians(float(a)) for a in rot_deg)


def setup_lighting(
    col: bpy.types.Collection,
    target: Vector,
    style: dict[str, Any],
    cam_obj: bpy.types.Object | None = None,
) -> None:
    """Create Sun key light, Area fill, optional Rim light, and optional ``extra_lights`` aimed at ``target``."""
    light_cfg = style.get("lighting", {})
    sun_cfg = light_cfg.get("sun", {})
    if isinstance(sun_cfg, dict) and sun_cfg.get("enabled", True):
        sun_data = bpy.data.lights.new("AtomicSun", type="SUN")
        sun_data.energy = float(sun_cfg.get("energy", 3.0))
        if "color" in sun_cfg:
            sun_data.color = _parse_light_rgb(sun_cfg["color"])
        if "angle_deg" in sun_cfg and hasattr(sun_data, "angle"):
            sun_data.angle = math.radians(float(sun_cfg["angle_deg"]))
        sun_obj = bpy.data.objects.new("AtomicSun", sun_data)
        _orient_atomic_sun(sun_obj, target, sun_cfg, cam_obj=cam_obj)
        col.objects.link(sun_obj)

    fill_cfg = light_cfg.get("fill", {})
    if isinstance(fill_cfg, dict) and fill_cfg.get("enabled", True):
        _create_configured_light(
            col=col,
            name="AtomicFill",
            target=target,
            cfg=fill_cfg,
            default_energy=4000.0,
            default_size=40.0,
            default_az=-40.0,
            default_el=25.0,
            default_dist=45.0,
        )
    rim_cfg = light_cfg.get("rim")
    if isinstance(rim_cfg, dict) and rim_cfg.get("enabled", True):
        _create_configured_light(
            col=col,
            name="AtomicRim",
            target=target,
            cfg=rim_cfg,
            default_energy=2500.0,
            default_size=30.0,
            default_az=150.0,
            default_el=35.0,
            default_dist=42.0,
        )
    extra_lights = light_cfg.get("extra_lights", [])
    if isinstance(extra_lights, list):
        for idx_l, ecfg in enumerate(extra_lights):
            if not isinstance(ecfg, dict) or not ecfg.get("enabled", True):
                continue
            lname = str(ecfg.get("name") or f"AtomicExtraLight_{idx_l}")
            _create_configured_light(
                col=col,
                name=lname,
                target=target,
                cfg=ecfg,
                default_energy=1500.0,
                default_size=16.0,
                default_az=30.0,
                default_el=30.0,
                default_dist=25.0,
            )


GN_COLOR_ATTRIBUTE = "atom_rgba"
GN_RADIUS_ATTRIBUTE = "atom_radius"
GN_BOND_COLOR_ATTRIBUTE = "bond_rgba"
GN_VEC_COLOR_ATTRIBUTE = "vec_rgba"


def _ensure_gn_geometry_sockets(ng: Any) -> None:
    if hasattr(ng, "interface"):
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    else:
        ng.inputs.new("NodeSocketGeometry", "Geometry")
        ng.outputs.new("NodeSocketGeometry", "Geometry")


def _new_align_z_rotation_node(ng: Any) -> Any:
    try:
        n_rot = ng.nodes.new("FunctionNodeAlignRotationToVector")
    except RuntimeError:
        n_rot = ng.nodes.new("GeometryNodeAlignEulerToVector")
    n_rot.axis = "Z"
    if hasattr(n_rot, "pivot_axis"):
        n_rot.pivot_axis = "AUTO"
    return n_rot


def _create_geonodes_atom_instancer(
    group_name: str,
    proto_mesh: bpy.types.Mesh | None,
    coords: list[Vector],
    col: bpy.types.Collection,
    *,
    rgba: list[tuple[float, float, float, float]],
    radii: list[float],
    material: bpy.types.Material | None = None,
    segments: int = 24,
    ring_count: int = 12,
    smooth: bool = True,
) -> bpy.types.Object:
    """Instance unit spheres on points carrying per-point ``atom_rgba``/``atom_radius``.

    Uses built-in ``GeometryNodeMeshUVSphere`` + ``SetShadeSmooth`` + ``SetMaterial`` when
    ``material`` is provided (zero auxiliary ``gn_proto_*`` objects), falling back to
    ``ObjectInfo`` when a ``proto_mesh`` is passed.
    """
    import numpy as np

    n_pts = len(coords)
    pts_mesh = bpy.data.meshes.new(f"gn_pts_{group_name}")
    pts_mesh.vertices.add(n_pts)
    flat_co = np.asarray([(float(v.x), float(v.y), float(v.z)) for v in coords], dtype=np.float32).ravel()
    pts_mesh.vertices.foreach_set("co", flat_co)
    col_attr = pts_mesh.attributes.new(name=GN_COLOR_ATTRIBUTE, type="FLOAT_COLOR", domain="POINT")
    col_attr.data.foreach_set("color", np.asarray(rgba, dtype=np.float32).reshape(-1))
    rad_attr = pts_mesh.attributes.new(name=GN_RADIUS_ATTRIBUTE, type="FLOAT", domain="POINT")
    rad_attr.data.foreach_set("value", np.asarray(radii, dtype=np.float32).reshape(-1))
    pts_mesh.update()

    host_obj = bpy.data.objects.new(f"gn_atoms_{group_name}", pts_mesh)
    col.objects.link(host_obj)

    mod = host_obj.modifiers.new("AtomInstances", type="NODES")
    ng = bpy.data.node_groups.new(f"GN_Atomic_{group_name}", "GeometryNodeTree")
    _ensure_gn_geometry_sockets(ng)
    n_in = ng.nodes.new("NodeGroupInput")
    n_out = ng.nodes.new("NodeGroupOutput")

    inst_socket = None
    if material is not None:
        try:
            n_sph = ng.nodes.new("GeometryNodeMeshUVSphere")
            n_sph.inputs["Segments"].default_value = max(6, int(segments))
            n_sph.inputs["Rings"].default_value = max(4, int(ring_count))
            n_sph.inputs["Radius"].default_value = 1.0
            cur_geo = n_sph.outputs["Mesh"]
            if smooth:
                n_sm = ng.nodes.new("GeometryNodeSetShadeSmooth")
                n_sm.inputs["Shade Smooth"].default_value = True
                sm_in = n_sm.inputs.get("Mesh") or n_sm.inputs.get("Geometry")
                sm_out = n_sm.outputs.get("Mesh") or n_sm.outputs.get("Geometry")
                ng.links.new(cur_geo, sm_in)
                cur_geo = sm_out
            n_mat = ng.nodes.new("GeometryNodeSetMaterial")
            n_mat.inputs["Material"].default_value = material
            ng.links.new(cur_geo, n_mat.inputs["Geometry"])
            inst_socket = n_mat.outputs["Geometry"]
        except RuntimeError as exc:
            _LOG.debug("MeshUVSphere GN fallback to ObjectInfo: %s", exc)
            inst_socket = None

    if inst_socket is None:
        if proto_mesh is None:
            proto_mesh = _create_uv_sphere_mesh(
                name=f"proto_gn_{group_name}",
                radius=1.0,
                segments=segments,
                ring_count=ring_count,
                smooth=smooth,
                mat=material,  # type: ignore[arg-type]
            )
        proto_obj = bpy.data.objects.new(f"gn_proto_{group_name}", proto_mesh)
        proto_obj.hide_viewport = True
        proto_obj.hide_render = True
        col.objects.link(proto_obj)
        n_obj = ng.nodes.new("GeometryNodeObjectInfo")
        n_obj.inputs["Object"].default_value = proto_obj
        inst_socket = n_obj.outputs["Geometry"]

    n_rad = ng.nodes.new("GeometryNodeInputNamedAttribute")
    n_rad.data_type = "FLOAT"
    n_rad.inputs["Name"].default_value = GN_RADIUS_ATTRIBUTE
    n_inst = ng.nodes.new("GeometryNodeInstanceOnPoints")
    ng.links.new(n_in.outputs["Geometry"], n_inst.inputs["Points"])
    ng.links.new(inst_socket, n_inst.inputs["Instance"])
    ng.links.new(n_rad.outputs["Attribute"], n_inst.inputs["Scale"])
    ng.links.new(n_inst.outputs["Instances"], n_out.inputs["Geometry"])
    mod.node_group = ng
    return host_obj


def _create_geonodes_oriented_instancer(
    obj_name: str,
    group_prefix: str,
    primitive_kind: str,
    centers: Any,
    dirs: Any,
    scales: Any,
    col: bpy.types.Collection,
    *,
    material: bpy.types.Material,
    segments: int = 14,
    smooth: bool = True,
    rgba: Any = None,
    color_attr_name: str = GN_BOND_COLOR_ATTRIBUTE,
) -> bpy.types.Object:
    """Instance oriented unit cylinders or cones on points via Geometry Nodes (1 host object total).

    ``primitive_kind`` is ``"cylinder"`` (Z in ``[-0.5, 0.5]``, so ``centers`` are midpoints) or
    ``"cone"`` (Z in ``[0.0, 1.0]``, so ``centers`` are cone bases).
    """
    import numpy as np

    c_arr = np.asarray(centers, dtype=np.float32).reshape(-1, 3)
    d_arr = np.asarray(dirs, dtype=np.float32).reshape(-1, 3)
    s_arr = np.asarray(scales, dtype=np.float32).reshape(-1, 3)
    n_pts = len(c_arr)

    pts_mesh = bpy.data.meshes.new(f"gn_pts_{obj_name}")
    pts_mesh.vertices.add(n_pts)
    pts_mesh.vertices.foreach_set("co", np.ascontiguousarray(c_arr).ravel())
    dir_attr = pts_mesh.attributes.new(name="inst_dir", type="FLOAT_VECTOR", domain="POINT")
    dir_attr.data.foreach_set("vector", np.ascontiguousarray(d_arr).ravel())
    scl_attr = pts_mesh.attributes.new(name="inst_scale", type="FLOAT_VECTOR", domain="POINT")
    scl_attr.data.foreach_set("vector", np.ascontiguousarray(s_arr).ravel())
    if rgba is not None:
        col_attr = pts_mesh.attributes.new(name=color_attr_name, type="FLOAT_COLOR", domain="POINT")
        col_attr.data.foreach_set("color", np.ascontiguousarray(rgba, dtype=np.float32).reshape(-1))
    pts_mesh.update()

    host_obj = bpy.data.objects.new(obj_name, pts_mesh)
    col.objects.link(host_obj)

    mod = host_obj.modifiers.new("Instances", type="NODES")
    ng = bpy.data.node_groups.new(f"{group_prefix}_{obj_name}", "GeometryNodeTree")
    _ensure_gn_geometry_sockets(ng)
    n_in = ng.nodes.new("NodeGroupInput")
    n_out = ng.nodes.new("NodeGroupOutput")

    if primitive_kind == "cone":
        n_prim = ng.nodes.new("GeometryNodeMeshCone")
        n_prim.inputs["Vertices"].default_value = max(6, int(segments))
        n_prim.inputs["Radius Top"].default_value = 0.0
        n_prim.inputs["Radius Bottom"].default_value = 1.0
        n_prim.inputs["Depth"].default_value = 1.0
    else:
        n_prim = ng.nodes.new("GeometryNodeMeshCylinder")
        n_prim.inputs["Vertices"].default_value = max(6, int(segments))
        n_prim.inputs["Radius"].default_value = 1.0
        n_prim.inputs["Depth"].default_value = 1.0

    cur_geo = n_prim.outputs["Mesh"]
    if smooth:
        n_sm = ng.nodes.new("GeometryNodeSetShadeSmooth")
        n_sm.inputs["Shade Smooth"].default_value = True
        sm_in = n_sm.inputs.get("Mesh") or n_sm.inputs.get("Geometry")
        sm_out = n_sm.outputs.get("Mesh") or n_sm.outputs.get("Geometry")
        ng.links.new(cur_geo, sm_in)
        if "Side" in n_prim.outputs:
            ng.links.new(n_prim.outputs["Side"], n_sm.inputs["Selection"])
        cur_geo = sm_out

    n_mat = ng.nodes.new("GeometryNodeSetMaterial")
    n_mat.inputs["Material"].default_value = material
    ng.links.new(cur_geo, n_mat.inputs["Geometry"])

    n_dir = ng.nodes.new("GeometryNodeInputNamedAttribute")
    n_dir.data_type = "FLOAT_VECTOR"
    n_dir.inputs["Name"].default_value = "inst_dir"
    n_rot = _new_align_z_rotation_node(ng)
    n_scl = ng.nodes.new("GeometryNodeInputNamedAttribute")
    n_scl.data_type = "FLOAT_VECTOR"
    n_scl.inputs["Name"].default_value = "inst_scale"

    n_inst = ng.nodes.new("GeometryNodeInstanceOnPoints")
    ng.links.new(n_in.outputs["Geometry"], n_inst.inputs["Points"])
    ng.links.new(n_mat.outputs["Geometry"], n_inst.inputs["Instance"])
    ng.links.new(n_dir.outputs["Attribute"], n_rot.inputs["Vector"])
    ng.links.new(n_rot.outputs["Rotation"], n_inst.inputs["Rotation"])
    ng.links.new(n_scl.outputs["Attribute"], n_inst.inputs["Scale"])
    ng.links.new(n_inst.outputs["Instances"], n_out.inputs["Geometry"])
    mod.node_group = ng
    return host_obj


def build_scene(
    structure: dict[str, Any],
    style: dict[str, Any],
    view: str | dict[str, Any] = "iso",
    crop_z: tuple[float, float] | None = None,
    resolution: tuple[int, int] | None = None,
    bonds_mode_override: str | None = None,
    reset_factory: bool = True,
    fit_override: bool = False,
    radius_scale: float = 1.0,
    bond_color_override: str | None = None,
    show_cell_override: bool | None = None,
    use_geonodes: bool = True,
) -> dict[str, Any]:
    """Build atoms, bonds, cell wireframe, lighting, and camera from neutral structure JSON."""
    style = validate_style_dict(upgrade_legacy_dict(style or {}, kind="style"))
    if isinstance(view, dict):
        view = validate_view_dict(upgrade_legacy_dict(view, kind="view"))
    if reset_factory:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    scene = bpy.context.scene
    col = _ensure_collection(scene, clear_existing=not reset_factory)
    configure_render_and_world(scene, style)

    cam_cfg = style.get("camera", {})
    default_res = cam_cfg.get("default_resolution", [1400, 1400])
    res_x, res_y = resolution if resolution is not None else (int(default_res[0]), int(default_res[1]))
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y

    symbols: list[str] = list(structure["symbols"])
    positions = [Vector(p) for p in structure["positions"]]
    raw_sl = structure.get("site_labels")
    site_labels = (
        [str(x) for x in raw_sl]
        if isinstance(raw_sl, list) and len(raw_sl) == len(symbols)
        else [""] * len(symbols)
    )
    raw_alphas = structure.get("alphas")
    if isinstance(raw_alphas, list) and len(raw_alphas) == len(symbols):
        alphas = [max(0.0, min(1.0, float(a))) for a in raw_alphas]
    else:
        alphas = [1.0] * len(symbols)
    raw_r_scales = structure.get("radius_scales")
    if isinstance(raw_r_scales, list) and len(raw_r_scales) == len(symbols):
        r_scales = [max(0.15, min(3.0, float(s))) for s in raw_r_scales]
    else:
        r_scales = [1.0] * len(symbols)
    has_cell = bool(structure.get("has_cell", True))
    show_atoms = bool(structure.get("show_atoms", True))
    origin = Vector(structure.get("origin", [0.0, 0.0, 0.0]))
    cell_vecs = [Vector(v) for v in structure.get("cell", [[0, 0, 0], [0, 0, 0], [0, 0, 0]])]

    # Atom meshes instanced per (element, alpha, radius, color) supporting site_colors & site_radii
    elem_cfg = style.get("elements", {})
    eff_radius_scale = float(elem_cfg.get("radius_scale", 1.0)) * float(radius_scale)
    site_colors_cfg = elem_cfg.get("site_colors", {})
    if not isinstance(site_colors_cfg, dict):
        site_colors_cfg = {}
    mesh_cfg = style.get("atom_mesh", {})
    segments = int(mesh_cfg.get("segments", 24))
    ring_count = int(mesh_cfg.get("ring_count", 12))
    smooth = bool(mesh_cfg.get("smooth", True))

    n_atoms = len(symbols)
    raw_colors = structure.get("colors")
    use_custom_cols = isinstance(raw_colors, list) and len(raw_colors) == n_atoms
    raw_atom_cols = structure.get("atom_colors")
    raw_atom_mats = structure.get("atom_materials")
    raw_atom_styles = structure.get("atom_styles")

    atom_colors: list[str] = []
    atom_mat_overrides: list[Any] = []
    atom_style_overrides: list[str] = []
    analysis_cols = use_custom_cols and structure_colors_override_site(structure)
    color_by_cols = structure_color_by_colors(structure)
    for i, sym in enumerate(symbols):
        sl = site_labels[i]
        col_src = resolve_atom_color_source(
            i,
            sl,
            atom_colors=raw_atom_cols,
            colors=raw_colors if use_custom_cols else None,
            site_colors=site_colors_cfg,
            analysis_colors=analysis_cols,
            n_atoms=n_atoms,
            color_by_colors=color_by_cols,
        )
        atom_colors.append(col_src if col_src is not None else resolve_element_color(sym, style, sl or None))
        atom_mat_overrides.append(resolve_per_atom_override(raw_atom_mats, i, n_atoms))
        atom_style_overrides.append(normalize_atom_style_name(resolve_per_atom_override(raw_atom_styles, i, n_atoms)))

    atom_radii: list[float] = [
        resolve_atom_radius_for_style(sym, style, st_ov or None, sl or None) * eff_radius_scale * r_val
        for sym, sl, st_ov, r_val in zip(symbols, site_labels, atom_style_overrides, r_scales)
    ]

    raw_pbc_sb = structure.get("pbc", [True, True, True])
    pbc_sb = (
        bool(raw_pbc_sb[0]) if len(raw_pbc_sb) > 0 else True,
        bool(raw_pbc_sb[1]) if len(raw_pbc_sb) > 1 else True,
        bool(raw_pbc_sb[2]) if len(raw_pbc_sb) > 2 else True,
    )
    ghost_start_sb = structure.get("ghost_start_index")
    ghost_start_sb_idx = int(ghost_start_sb) if ghost_start_sb is not None else None
    dimer_data = build_dimer_render_data(
        symbols,
        [[float(p.x), float(p.y), float(p.z)] for p in positions],
        atom_radii,
        style.get("dimers"),
        cell=[[float(v.x), float(v.y), float(v.z)] for v in cell_vecs] if has_cell else None,
        pbc=pbc_sb,
        ghost_start_index=ghost_start_sb_idx,
    )
    dimer_pair_set: set[tuple[int, int]] = dimer_data["pair_set"] if dimer_data["enabled"] else set()
    dimer_bond_specs: list[tuple[int, int, int, float, str]] = (
        list(dimer_data["bond_specs"]) if dimer_data["enabled"] else []
    )
    if dimer_data["enabled"] and dimer_data["atom_color"] and dimer_data["atom_indices"]:
        d_hex_ov = str(dimer_data["atom_color"])
        for d_idx in dimer_data["atom_indices"]:
            if 0 <= d_idx < n_atoms:
                atom_colors[d_idx] = d_hex_ov

    atom_mat_kwargs_list: list[dict[str, Any]] = [
        _element_material_kwargs(sym, style, site_label=sl or None, atom_override=mat_ov or None)
        for sym, sl, mat_ov in zip(symbols, site_labels, atom_mat_overrides)
    ]
    # Cache signature: rounded scalars plus ``shader_mode``, so finish splits never share a material.
    atom_mat_sigs: list[tuple[tuple[str, Any], ...]] = [
        tuple((k, round(v, 4) if isinstance(v, float) else v) for k, v in sorted(kw.items()))
        for kw in atom_mat_kwargs_list
    ]
    has_any_mat_override = any(bool(m) for m in atom_mat_overrides)
    if scene.render.engine == "CYCLES" and any(kw.get("shader_mode") == "frosted" for kw in atom_mat_kwargs_list):
        # Frosted finishes transmit light; refracted paths need a few extra bounces to stay bright.
        c_frost = scene.cycles
        c_frost.max_bounces = max(int(c_frost.max_bounces), 8)
        c_frost.transmission_bounces = max(int(c_frost.transmission_bounces), 8)
        c_frost.transparent_max_bounces = max(int(c_frost.transparent_max_bounces), 8)

    # Per-color materials / proto spheres are created on demand: the per-object path (and bonds that
    # reuse atom materials) need them, while the Geometry Nodes path shares one material per finish.
    proto_meshes: dict[tuple[str, float, float, str, tuple[tuple[str, float], ...]], bpy.types.Mesh] = {}
    elem_materials: dict[tuple[str, float, str, tuple[tuple[str, float], ...]], bpy.types.Material] = {}
    mat_variant_idx: dict[tuple[str, float, str], int] = {}

    def _atom_material(i: int) -> bpy.types.Material:
        sym, a_val, col_h, mat_sig = symbols[i], round(alphas[i], 3), atom_colors[i], atom_mat_sigs[i]
        mkey = (sym, a_val, col_h, mat_sig)
        mat = elem_materials.get(mkey)
        if mat is None:
            base_k = (sym, a_val, col_h)
            v_idx = mat_variant_idx.get(base_k, 0)
            mat_variant_idx[base_k] = v_idx + 1
            suffix = "" if v_idx == 0 else f"_v{v_idx}"
            mat = make_material(
                f"mat_{sym}_{col_h.lstrip('#')}_{int(round(a_val * 1000))}{suffix}",
                col_h,
                alpha=a_val,
                **atom_mat_kwargs_list[i],
            )
            mat["atomic_element"] = sym
            if has_any_mat_override:
                mat["atomic_has_override"] = 1
            elem_materials[mkey] = mat
        return mat

    def _atom_proto(i: int) -> bpy.types.Mesh:
        sym, a_val, col_h = symbols[i], round(alphas[i], 3), atom_colors[i]
        rad_val = round(atom_radii[i], 4)
        pkey = (sym, a_val, rad_val, col_h, atom_mat_sigs[i])
        mesh = proto_meshes.get(pkey)
        if mesh is None:
            mesh = _create_uv_sphere_mesh(
                name=f"proto_{sym}_{col_h.lstrip('#')}_{int(round(a_val * 1000))}_{int(round(rad_val * 10000))}_{len(proto_meshes)}",
                radius=rad_val,
                segments=segments,
                ring_count=ring_count,
                smooth=smooth,
                mat=_atom_material(i),
            )
            proto_meshes[pkey] = mesh
        return mesh

    use_gn_atoms = bool(show_atoms and use_geonodes and n_atoms > 100 and hasattr(bpy.types, "GeometryNodeTree"))
    if not use_gn_atoms:
        for i in range(n_atoms):
            _atom_material(i)
        for i in range(n_atoms):
            _atom_proto(i)

    resolved_lights = resolve_style_light_sources(
        symbols=symbols,
        style=style,
        existing_lights=structure.get("light_sources"),
        site_labels=site_labels,
        atom_colors=atom_colors,
    )
    emitter_map: dict[int, dict[str, Any]] = {int(entry["index"]): entry for entry in resolved_lights}

    if use_gn_atoms:
        # One host + one material per (element, alpha, finish) for <= 4 elements, or per (alpha, finish)
        # when > 4 elements so large multi-element scenes stay <= 12 objects; color & radius ride on attributes.
        n_unique_elems = len(set(symbols))
        group_by_elem = n_unique_elems <= 4
        grouped_idx: dict[tuple[Any, ...], list[int]] = defaultdict(list)
        emitter_indices: list[int] = []
        for idx in range(n_atoms):
            if alphas[idx] <= 0.005:
                continue
            if idx in emitter_map:
                emitter_indices.append(idx)
                continue
            gkey = (
                (symbols[idx], round(alphas[idx], 3), atom_mat_sigs[idx])
                if group_by_elem
                else ("all", round(alphas[idx], 3), atom_mat_sigs[idx])
            )
            grouped_idx[gkey].append(idx)
        for g_idx, ((elem_tag, a_val, _), members) in enumerate(grouped_idx.items()):
            first = members[0]
            gname = f"{g_idx}_{elem_tag}_{int(round(a_val * 1000))}"
            g_mat = make_material(
                f"mat_{elem_tag}_gn{g_idx}_{int(round(a_val * 1000))}",
                atom_colors[first],
                alpha=a_val,
                color_attribute=GN_COLOR_ATTRIBUTE,
                **atom_mat_kwargs_list[first],
            )
            if group_by_elem:
                g_mat["atomic_element"] = elem_tag
            else:
                g_mat["atomic_multi_element"] = 1
            if has_any_mat_override:
                g_mat["atomic_has_override"] = 1
            _create_geonodes_atom_instancer(
                group_name=gname,
                proto_mesh=None,
                coords=[positions[i] for i in members],
                col=col,
                rgba=[srgb_hex_to_linear_rgba(atom_colors[i])[:3] + (a_val,) for i in members],
                radii=[float(atom_radii[i]) for i in members],
                material=g_mat,
                segments=segments,
                ring_count=ring_count,
                smooth=smooth,
            )
        for idx in emitter_indices:
            obj = bpy.data.objects.new(f"atom_{idx}_{symbols[idx]}", _atom_proto(idx))
            obj.location = positions[idx]
            col.objects.link(obj)
    elif show_atoms:
        for idx, (elem, pos, a_raw) in enumerate(zip(symbols, positions, alphas)):
            if a_raw <= 0.005:
                continue
            obj = bpy.data.objects.new(f"atom_{idx}_{elem}", _atom_proto(idx))
            obj.location = pos
            col.objects.link(obj)

    if show_atoms and emitter_map:
        for l_idx, lcfg in sorted(emitter_map.items()):
            if alphas[l_idx] <= 0.005:
                continue
            elem = symbols[l_idx]
            pos = positions[l_idx]
            a_val = round(alphas[l_idx], 3)
            atom_col = atom_colors[l_idx]
            l_hex = str(lcfg.get("color") or "").strip()
            if not l_hex or l_hex.lower() == "auto":
                l_hex = atom_col
            l_int = max(0.05, float(lcfg.get("intensity", 1.0)))

            # Upgrade emitter sphere material with subtle internal emission and disable shadow casting
            atom_obj = bpy.data.objects.get(f"atom_{l_idx}_{elem}")
            rad = atom_radii[l_idx]
            if atom_obj is not None:
                mat_kwargs = _element_material_kwargs(elem, style)
                em_mat = make_material(
                    f"mat_emitter_{l_idx}_{elem}_{l_hex.lstrip('#')}",
                    atom_col,
                    alpha=a_val,
                    emission_color=l_hex,
                    emission_strength=0.35 * l_int,
                    **mat_kwargs,
                )
                em_mat["atomic_element"] = elem
                em_mesh = _create_uv_sphere_mesh(
                    name=f"proto_emitter_{l_idx}_{elem}",
                    radius=rad,
                    segments=segments,
                    ring_count=ring_count,
                    smooth=smooth,
                    mat=em_mat,
                )
                atom_obj.data = em_mesh
                if hasattr(atom_obj, "visible_shadow"):
                    atom_obj.visible_shadow = False

            ldata = bpy.data.lights.new(f"AtomicAtomLight_{l_idx}", type="POINT")
            ldata.color = srgb_hex_to_linear_rgba(l_hex)[:3]
            ldata.energy = 120.0 * l_int
            ldata.shadow_soft_size = max(0.25, rad * 1.15)
            lobj = bpy.data.objects.new(f"AtomicAtomLight_{l_idx}", ldata)
            lobj.location = pos
            col.objects.link(lobj)

    # Bonds (single-color or bicolor split cylinders, supporting bicolor_split='surface', pair_radii & single_color_pairs)
    global_atom_style = "vdw" if str(elem_cfg.get("radius_mode", "") or "").strip().lower() == "vdw" else "ball_stick"
    eff_atom_styles = [ov or global_atom_style for ov in atom_style_overrides]
    has_non_vdw_override = any(ov in ("ball_stick", "licorice") for ov in atom_style_overrides)

    bond_cfg = dict(style.get("bonds", {}))
    if bonds_mode_override is not None and bonds_mode_override != "style":
        bond_cfg["mode"] = bonds_mode_override
        bond_cfg["enabled"] = bonds_mode_override != "none"
    if (not bond_cfg.get("enabled", True) or str(bond_cfg.get("mode", "")).strip().lower() == "none") and has_non_vdw_override:
        bond_cfg["enabled"] = True
        bond_cfg["mode"] = "auto"
    bond_pairs = _find_bonds_spatial(
        symbols,
        positions,
        bond_cfg,
        ghost_start_index=ghost_start_sb_idx,
        bond_rules=structure.get("bond_rules"),
    )
    if dimer_pair_set and bond_pairs:
        bond_pairs = [(i, j) for (i, j) in bond_pairs if (min(i, j), max(i, j)) not in dimer_pair_set]
    has_any_style_override = any(atom_style_overrides)
    if has_any_style_override and any(st == "vdw" for st in eff_atom_styles):
        bond_pairs = [
            (i, j) for (i, j) in bond_pairs if not (eff_atom_styles[i] == "vdw" and eff_atom_styles[j] == "vdw")
        ]
    elif (not has_any_style_override) and global_atom_style == "vdw":
        explicit_vdw_bonds = (
            (bonds_mode_override is not None and bonds_mode_override not in ("", "style", "none"))
            or (
                bonds_mode_override in (None, "", "style")
                and bool(bond_cfg.get("enabled", True))
                and str(bond_cfg.get("mode", "none")).strip().lower() in ("auto", "table")
            )
        )
        if not explicit_vdw_bonds:
            bond_pairs = []
    b_rad = float(bond_cfg.get("radius", 0.12))
    b_seg = int(bond_cfg.get("segments", 14))
    b_smooth = bool(bond_cfg.get("smooth", True))
    bicolor_split = str(bond_cfg.get("bicolor_split", "center")).strip().lower()
    pair_radii: dict[tuple[str, str], float] = {}
    if isinstance(bond_cfg.get("pair_radii"), dict):
        for k, v in bond_cfg["pair_radii"].items():
            parts = [p.strip() for p in str(k).replace("_", "-").split("-") if p.strip()]
            if len(parts) == 2:
                pair_radii[(parts[0], parts[1])] = float(v)
                pair_radii[(parts[1], parts[0])] = float(v)
    pair_orders: dict[tuple[str, str], int] = {}
    if isinstance(bond_cfg.get("pair_orders"), dict):
        for k, v in bond_cfg["pair_orders"].items():
            parts = [p.strip() for p in str(k).replace("_", "-").split("-") if p.strip()]
            if len(parts) == 2:
                try:
                    ov = max(1, min(3, int(v)))
                except (TypeError, ValueError):
                    continue
                pair_orders[(parts[0], parts[1])] = ov
                pair_orders[(parts[1], parts[0])] = ov
    single_color_pairs: set[tuple[str, str]] = set()
    single_pair_colors: dict[tuple[str, str], str] = {}
    raw_scp = bond_cfg.get("single_color_pairs", [])
    if isinstance(raw_scp, dict):
        for k, v in raw_scp.items():
            parts = [p.strip() for p in str(k).replace("_", "-").split("-") if p.strip()]
            if len(parts) == 2:
                single_color_pairs.add((parts[0], parts[1]))
                single_color_pairs.add((parts[1], parts[0]))
                if v:
                    single_pair_colors[(parts[0], parts[1])] = str(v)
                    single_pair_colors[(parts[1], parts[0])] = str(v)
    elif isinstance(raw_scp, (list, tuple, set)):
        for k in raw_scp:
            parts = [p.strip() for p in str(k).replace("_", "-").split("-") if p.strip()]
            if len(parts) == 2:
                single_color_pairs.add((parts[0], parts[1]))
                single_color_pairs.add((parts[1], parts[0]))

    use_gn_bonds = bool(
        show_atoms
        and bond_pairs
        and use_geonodes
        and (n_atoms > 100 or len(bond_pairs) > 100)
        and hasattr(bpy.types, "GeometryNodeTree")
    )
    if show_atoms and bond_pairs and use_gn_bonds:
        color_mode = (
            bond_color_override
            if bond_color_override and bond_color_override != "style"
            else str(bond_cfg.get("color_mode", "single"))
        )
        default_bcol = str(bond_cfg.get("color", "#9CA3AF"))
        bond_rough = float(bond_cfg.get("roughness", 0.45))
        bond_spec = float(bond_cfg.get("specular", 0.25))
        single_mat_kw: dict[str, Any] = {"roughness": bond_rough, "specular": bond_spec}
        single_mat_sig = (("roughness", round(bond_rough, 4)), ("specular", round(bond_spec, 4)))

        # Group segments by (alpha, material_sig) so all bonds share 1 (or few) GN hosts
        seg_groups: dict[tuple[Any, ...], tuple[dict[str, Any], set[str], list[tuple[float, float, float]], list[tuple[float, float, float]], list[tuple[float, float, float]], list[tuple[float, float, float, float]]]] = {}

        def _add_gn_bond_seg(
            mkey: tuple[Any, ...],
            mkw: dict[str, Any],
            elem_rep: str,
            p0: Vector,
            p1: Vector,
            rad: float,
            col_hex: str,
            b_alpha: float,
        ) -> None:
            dv = p1 - p0
            length = dv.length
            if length < 1e-6:
                return
            grp = seg_groups.get(mkey)
            if grp is None:
                grp = (mkw, set(), [], [], [], [])
                seg_groups[mkey] = grp
            if elem_rep:
                grp[1].add(elem_rep)
            mid = (p0 + p1) * 0.5
            d_hat = dv * (1.0 / length)
            grp[2].append((float(mid.x), float(mid.y), float(mid.z)))
            grp[3].append((float(d_hat.x), float(d_hat.y), float(d_hat.z)))
            grp[4].append((float(rad), float(rad), float(length)))
            grp[5].append(srgb_hex_to_linear_rgba(col_hex)[:3] + (b_alpha,))

        def _add_gn_bond_ordered(
            mkey: tuple[Any, ...],
            mkw: dict[str, Any],
            elem_rep: str,
            p0: Vector,
            p1: Vector,
            rad: float,
            col_hex: str,
            b_alpha: float,
            order: int,
        ) -> None:
            if order <= 1:
                _add_gn_bond_seg(mkey, mkw, elem_rep, p0, p1, rad, col_hex, b_alpha)
                return
            for sp0, sp1, srad in expand_multi_order_bond_segments(
                (p0.x, p0.y, p0.z), (p1.x, p1.y, p1.z), rad, order
            ):
                _add_gn_bond_seg(mkey, mkw, elem_rep, Vector(sp0.tolist()), Vector(sp1.tolist()), float(srad), col_hex, b_alpha)

        if color_mode == "bicolor":
            for i, j in bond_pairs:
                if alphas[i] <= 0.005 or alphas[j] <= 0.005:
                    continue
                pi, pj = positions[i], positions[j]
                ei, ej = symbols[i], symbols[j]
                eff_rad = pair_radii.get((ei, ej), b_rad)
                eff_ord = pair_orders.get((ei, ej), 1)
                if (ei, ej) in single_color_pairs:
                    explicit_hex = single_pair_colors.get((ei, ej))
                    b_alpha = round(min(alphas[i], alphas[j]), 3)
                    if explicit_hex:
                        _add_gn_bond_ordered(("single", b_alpha, single_mat_sig), single_mat_kw, "", pi, pj, eff_rad, explicit_hex, b_alpha, eff_ord)
                    elif ei == ej and atom_colors[i] == atom_colors[j] and atom_mat_sigs[i] == atom_mat_sigs[j]:
                        ai_val = round(alphas[i], 3)
                        _add_gn_bond_ordered(("atom", ai_val, atom_mat_sigs[i]), atom_mat_kwargs_list[i], ei, pi, pj, eff_rad, atom_colors[i], ai_val, eff_ord)
                    else:
                        _add_gn_bond_ordered(("single", b_alpha, single_mat_sig), single_mat_kw, "", pi, pj, eff_rad, default_bcol, b_alpha, eff_ord)
                    continue

                if bicolor_split == "surface":
                    d_len = max(1e-6, (pj - pi).length)
                    t_split = max(0.22, min(0.78, (d_len + atom_radii[i] - atom_radii[j]) / (2.0 * d_len)))
                    pm = pi * (1.0 - t_split) + pj * t_split
                else:
                    pm = (pi + pj) * 0.5
                ai_val = round(alphas[i], 3)
                aj_val = round(alphas[j], 3)
                if eff_ord <= 1:
                    _add_gn_bond_seg(("atom", ai_val, atom_mat_sigs[i]), atom_mat_kwargs_list[i], ei, pi, pm, eff_rad, atom_colors[i], ai_val)
                    _add_gn_bond_seg(("atom", aj_val, atom_mat_sigs[j]), atom_mat_kwargs_list[j], ej, pm, pj, eff_rad, atom_colors[j], aj_val)
                else:
                    for sp0, sp1, srad in expand_multi_order_bond_segments(
                        (pi.x, pi.y, pi.z), (pj.x, pj.y, pj.z), eff_rad, eff_ord
                    ):
                        va, vb = Vector(sp0.tolist()), Vector(sp1.tolist())
                        t_mid = (pm - pi).length / max(1e-6, (pj - pi).length)
                        vm = va * (1.0 - t_mid) + vb * t_mid
                        _add_gn_bond_seg(("atom", ai_val, atom_mat_sigs[i]), atom_mat_kwargs_list[i], ei, va, vm, float(srad), atom_colors[i], ai_val)
                        _add_gn_bond_seg(("atom", aj_val, atom_mat_sigs[j]), atom_mat_kwargs_list[j], ej, vm, vb, float(srad), atom_colors[j], aj_val)
        else:
            for i, j in bond_pairs:
                if alphas[i] <= 0.005 or alphas[j] <= 0.005:
                    continue
                b_alpha = round(min(alphas[i], alphas[j]), 3)
                eff_rad = pair_radii.get((symbols[i], symbols[j]), b_rad)
                eff_ord = pair_orders.get((symbols[i], symbols[j]), 1)
                _add_gn_bond_ordered(("single", b_alpha, single_mat_sig), single_mat_kw, "", positions[i], positions[j], eff_rad, default_bcol, b_alpha, eff_ord)

        for bg_idx, (mkey, (mkw, elems_seen, b_centers, b_dirs, b_scales, b_rgba)) in enumerate(seg_groups.items()):
            b_alpha = float(mkey[1])
            is_atom_bond = mkey[0] == "atom"
            b_mat_name = (
                f"mat_gn_bond_{bg_idx}_{int(round(b_alpha * 1000))}"
                if is_atom_bond
                else f"mat_gn_single_bond_{bg_idx}_{int(round(b_alpha * 1000))}"
            )
            b_mat = make_material(
                b_mat_name,
                "#FFFFFF",
                alpha=b_alpha,
                color_attribute=GN_BOND_COLOR_ATTRIBUTE,
                **mkw,
            )
            if is_atom_bond and elems_seen:
                if len(elems_seen) == 1:
                    # Single-element bicolor bond group can safely update in place
                    b_mat["atomic_element"] = next(iter(elems_seen))
                else:
                    # Multi-element merged bond group must rebuild if material style changes (e.g. metal split)
                    b_mat["atomic_multi_element"] = 1
            if has_any_mat_override:
                b_mat["atomic_has_override"] = 1
            _create_geonodes_oriented_instancer(
                obj_name=f"gn_bonds_{bg_idx}",
                group_prefix="GN_Bonds",
                primitive_kind="cylinder",
                centers=b_centers,
                dirs=b_dirs,
                scales=b_scales,
                col=col,
                material=b_mat,
                segments=b_seg,
                smooth=b_smooth,
                rgba=b_rgba,
                color_attr_name=GN_BOND_COLOR_ATTRIBUTE,
            )
    elif show_atoms and bond_pairs:
        color_mode = (
            bond_color_override
            if bond_color_override and bond_color_override != "style"
            else str(bond_cfg.get("color_mode", "single"))
        )
        bond_proto_meshes: dict[str, bpy.types.Mesh] = {}
        custom_single_mats: dict[tuple[str, float], bpy.types.Material] = {}

        def _get_bond_proto(mat: bpy.types.Material) -> bpy.types.Mesh:
            pm = bond_proto_meshes.get(mat.name)
            if pm is None:
                pm = _create_unit_cylinder_proto_mesh(
                    name=f"proto_bond_{mat.name}",
                    segments=b_seg,
                    smooth=b_smooth,
                    mat=mat,
                )
                bond_proto_meshes[mat.name] = pm
            return pm

        def _get_single_mat(col_hex: str, b_alpha: float) -> bpy.types.Material:
            key = (col_hex, b_alpha)
            bm = custom_single_mats.get(key)
            if bm is None:
                bm = make_material(
                    f"mat_bond_{col_hex.lstrip('#')}_{int(round(b_alpha * 1000))}",
                    col_hex,
                    roughness=float(bond_cfg.get("roughness", 0.45)),
                    specular=float(bond_cfg.get("specular", 0.25)),
                    alpha=b_alpha,
                )
                custom_single_mats[key] = bm
            return bm

        if color_mode == "bicolor":
            obj_bond_mats: dict[tuple[str, float, tuple[tuple[str, float], ...]], bpy.types.Material] = {}

            def _get_bicolor_bond_mat(idx_a: int) -> tuple[bpy.types.Material, tuple[float, float, float, float] | None]:
                if not use_gn_atoms:
                    return _atom_material(idx_a), None
                sym_a = symbols[idx_a]
                a_val = round(alphas[idx_a], 3)
                sig_a = atom_mat_sigs[idx_a]
                bkey = (sym_a, a_val, sig_a)
                bmat_s = obj_bond_mats.get(bkey)
                if bmat_s is None:
                    bmat_s = make_material(
                        f"mat_bond_oi_{sym_a}_{len(obj_bond_mats)}_{int(round(a_val * 1000))}",
                        atom_colors[idx_a],
                        alpha=a_val,
                        use_object_color=True,
                        **atom_mat_kwargs_list[idx_a],
                    )
                    bmat_s["atomic_element"] = sym_a
                    if has_any_mat_override:
                        bmat_s["atomic_has_override"] = 1
                    obj_bond_mats[bkey] = bmat_s
                return bmat_s, srgb_hex_to_linear_rgba(atom_colors[idx_a])[:3] + (a_val,)

            for i, j in bond_pairs:
                if alphas[i] <= 0.005 or alphas[j] <= 0.005:
                    continue
                pi, pj = positions[i], positions[j]
                ei, ej = symbols[i], symbols[j]
                eff_rad = pair_radii.get((ei, ej), b_rad)
                eff_ord = pair_orders.get((ei, ej), 1)
                if (ei, ej) in single_color_pairs:
                    explicit_hex = single_pair_colors.get((ei, ej))
                    obj_col: tuple[float, float, float, float] | None = None
                    if explicit_hex:
                        bmat = _get_single_mat(explicit_hex, round(min(alphas[i], alphas[j]), 3))
                    elif ei == ej and atom_colors[i] == atom_colors[j] and atom_mat_sigs[i] == atom_mat_sigs[j]:
                        bmat, obj_col = _get_bicolor_bond_mat(i)
                    else:
                        bmat = _get_single_mat(str(bond_cfg.get("color", "#9CA3AF")), round(min(alphas[i], alphas[j]), 3))
                    segs_scp = expand_multi_order_bond_segments(
                        (pi.x, pi.y, pi.z), (pj.x, pj.y, pj.z), eff_rad, eff_ord
                    )
                    for s_i, (sp0, sp1, srad) in enumerate(segs_scp):
                        suf = "" if len(segs_scp) == 1 else f"_m{s_i}"
                        b_obj = _create_cylinder_mesh(
                            Vector(sp0.tolist()),
                            Vector(sp1.tolist()),
                            float(srad),
                            bmat,
                            f"bond_{i}_{j}{suf}",
                            col,
                            segments=b_seg,
                            smooth=b_smooth,
                            proto_mesh=_get_bond_proto(bmat),
                        )
                        if b_obj is not None and obj_col is not None:
                            b_obj.color = obj_col
                    continue

                if bicolor_split == "surface":
                    d_len = max(1e-6, (pj - pi).length)
                    t_split = max(0.22, min(0.78, (d_len + atom_radii[i] - atom_radii[j]) / (2.0 * d_len)))
                    pm = pi * (1.0 - t_split) + pj * t_split
                else:
                    t_split = 0.5
                    pm = (pi + pj) * 0.5
                mat_i, col_i = _get_bicolor_bond_mat(i)
                mat_j, col_j = _get_bicolor_bond_mat(j)
                segs_bc = expand_multi_order_bond_segments(
                    (pi.x, pi.y, pi.z), (pj.x, pj.y, pj.z), eff_rad, eff_ord
                )
                for s_i, (sp0, sp1, srad) in enumerate(segs_bc):
                    va, vb = Vector(sp0.tolist()), Vector(sp1.tolist())
                    vm = pm if len(segs_bc) == 1 else (va * (1.0 - t_split) + vb * t_split)
                    suf = "" if len(segs_bc) == 1 else f"_m{s_i}"
                    obj_a = _create_cylinder_mesh(
                        va,
                        vm,
                        float(srad),
                        mat_i,
                        f"bond_{i}_{j}{suf}_a",
                        col,
                        segments=b_seg,
                        smooth=b_smooth,
                        proto_mesh=_get_bond_proto(mat_i),
                    )
                    if obj_a is not None and col_i is not None:
                        obj_a.color = col_i
                    obj_b = _create_cylinder_mesh(
                        vm,
                        vb,
                        float(srad),
                        mat_j,
                        f"bond_{i}_{j}{suf}_b",
                        col,
                        segments=b_seg,
                        smooth=b_smooth,
                        proto_mesh=_get_bond_proto(mat_j),
                    )
                    if obj_b is not None and col_j is not None:
                        obj_b.color = col_j
        else:
            default_bcol = str(bond_cfg.get("color", "#9CA3AF"))
            for i, j in bond_pairs:
                if alphas[i] <= 0.005 or alphas[j] <= 0.005:
                    continue
                b_alpha = round(min(alphas[i], alphas[j]), 3)
                eff_rad = pair_radii.get((symbols[i], symbols[j]), b_rad)
                eff_ord = pair_orders.get((symbols[i], symbols[j]), 1)
                bond_mat = _get_single_mat(default_bcol, b_alpha)
                pi, pj = positions[i], positions[j]
                segs_s = expand_multi_order_bond_segments(
                    (pi.x, pi.y, pi.z), (pj.x, pj.y, pj.z), eff_rad, eff_ord
                )
                for s_i, (sp0, sp1, srad) in enumerate(segs_s):
                    suf = "" if len(segs_s) == 1 else f"_m{s_i}"
                    _create_cylinder_mesh(
                        Vector(sp0.tolist()),
                        Vector(sp1.tolist()),
                        float(srad),
                        bond_mat,
                        f"bond_{i}_{j}{suf}",
                        col,
                        segments=b_seg,
                        smooth=b_smooth,
                        proto_mesh=_get_bond_proto(bond_mat),
                    )

    # Independent homonuclear dimer bonds (drawn even when general bonds.enabled=False)
    if show_atoms and dimer_bond_specs:
        dimer_bond_mats: dict[tuple[str, float], bpy.types.Material] = {}
        dimer_bond_protos: dict[str, bpy.types.Mesh] = {}
        for d_i, d_j, d_ord, d_rad, d_hex in dimer_bond_specs:
            if not (0 <= d_i < n_atoms and 0 <= d_j < n_atoms):
                continue
            if alphas[d_i] <= 0.005 or alphas[d_j] <= 0.005:
                continue
            d_alpha = round(min(alphas[d_i], alphas[d_j]), 3)
            eff_hex = d_hex or atom_colors[d_i]
            dm_key = (eff_hex, d_alpha)
            dm_mat = dimer_bond_mats.get(dm_key)
            if dm_mat is None:
                dm_mat = make_material(
                    f"mat_dimer_bond_{eff_hex.lstrip('#')}_{int(round(d_alpha * 1000))}",
                    eff_hex,
                    roughness=0.32,
                    specular=0.45,
                    alpha=d_alpha,
                )
                dimer_bond_mats[dm_key] = dm_mat
            dm_proto = dimer_bond_protos.get(dm_mat.name)
            if dm_proto is None:
                dm_proto = _create_unit_cylinder_proto_mesh(
                    name=f"proto_{dm_mat.name}",
                    segments=max(16, b_seg),
                    smooth=True,
                    mat=dm_mat,
                )
                dimer_bond_protos[dm_mat.name] = dm_proto
            pi_d, pj_d = positions[d_i], positions[d_j]
            d_segs = expand_multi_order_bond_segments(
                (pi_d.x, pi_d.y, pi_d.z), (pj_d.x, pj_d.y, pj_d.z), float(d_rad), int(d_ord)
            )
            for s_i, (sp0, sp1, srad) in enumerate(d_segs):
                _create_cylinder_mesh(
                    Vector(sp0.tolist()),
                    Vector(sp1.tolist()),
                    float(srad),
                    dm_mat,
                    f"dimer_bond_{d_i}_{d_j}_{s_i}",
                    col,
                    segments=max(16, b_seg),
                    smooth=True,
                    proto_mesh=dm_proto,
                )

    raw_dashed = structure.get("dashed_bonds", [])
    if show_atoms and isinstance(raw_dashed, list) and raw_dashed:
        dashed_hex = str(structure.get("dashed_color", "#38BDF8"))
        dashed_mat = make_material("mat_dashed_contact", dashed_hex, roughness=0.35, specular=0.2, alpha=0.9)
        d_rad = max(0.03, b_rad * 0.52)
        n_dashes = 4
        use_gn_dashed = bool(use_geonodes and (n_atoms > 100 or len(raw_dashed) > 50) and hasattr(bpy.types, "GeometryNodeTree"))
        d_centers: list[tuple[float, float, float]] = []
        d_dirs: list[tuple[float, float, float]] = []
        d_scales: list[tuple[float, float, float]] = []
        for pair in raw_dashed:
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                continue
            i_idx, j_idx = int(pair[0]), int(pair[1])
            if not (0 <= i_idx < len(positions) and 0 <= j_idx < len(positions)):
                continue
            if alphas[i_idx] <= 0.005 or alphas[j_idx] <= 0.005:
                continue
            p0, p1 = positions[i_idx], positions[j_idx]
            dv = p1 - p0
            if dv.length < 1e-4:
                continue
            for seg_i in range(n_dashes):
                t0 = (seg_i + 0.12) / n_dashes
                t1 = (seg_i + 0.65) / n_dashes
                sp0 = p0 + dv * t0
                sp1 = p0 + dv * t1
                if use_gn_dashed:
                    sdv = sp1 - sp0
                    slen = sdv.length
                    if slen >= 1e-6:
                        smid = (sp0 + sp1) * 0.5
                        sdhat = sdv * (1.0 / slen)
                        d_centers.append((float(smid.x), float(smid.y), float(smid.z)))
                        d_dirs.append((float(sdhat.x), float(sdhat.y), float(sdhat.z)))
                        d_scales.append((d_rad, d_rad, slen))
                else:
                    _create_cylinder_mesh(
                        sp0,
                        sp1,
                        d_rad,
                        dashed_mat,
                        f"dashed_{i_idx}_{j_idx}_{seg_i}",
                        col,
                        segments=10,
                        smooth=True,
                    )
        if use_gn_dashed and d_centers:
            _create_geonodes_oriented_instancer(
                obj_name="gn_dashed_0",
                group_prefix="GN_Bonds",
                primitive_kind="cylinder",
                centers=d_centers,
                dirs=d_dirs,
                scales=d_scales,
                col=col,
                material=dashed_mat,
                segments=10,
                smooth=True,
                rgba=None,
            )

    # Periodic cell wireframe (supports general triclinic vectors)
    cell_cfg = style.get("cell", {})
    cell_enabled = cell_cfg.get("enabled", True) if show_cell_override is None else bool(show_cell_override)
    if has_cell and cell_enabled:
        box_mat = make_material(
            "mat_cell",
            str(cell_cfg.get("color", "#111111")),
            roughness=float(cell_cfg.get("roughness", 0.5)),
            specular=float(cell_cfg.get("specular", 0.1)),
        )
        c_rad = float(cell_cfg.get("radius", 0.06))
        c_seg = int(cell_cfg.get("segments", 14))
        c_smooth = bool(cell_cfg.get("smooth", True))
        corners = compute_cell_corners(origin, cell_vecs)
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        if use_geonodes and n_atoms > 100 and hasattr(bpy.types, "GeometryNodeTree"):
            c_centers: list[tuple[float, float, float]] = []
            c_dirs: list[tuple[float, float, float]] = []
            c_scales: list[tuple[float, float, float]] = []
            for a_idx, b_idx in edges:
                ep0, ep1 = corners[a_idx], corners[b_idx]
                edv = ep1 - ep0
                elen = edv.length
                if elen >= 1e-6:
                    emid = (ep0 + ep1) * 0.5
                    edhat = edv * (1.0 / elen)
                    c_centers.append((float(emid.x), float(emid.y), float(emid.z)))
                    c_dirs.append((float(edhat.x), float(edhat.y), float(edhat.z)))
                    c_scales.append((c_rad, c_rad, elen))
            if c_centers:
                _create_geonodes_oriented_instancer(
                    obj_name="gn_cell_box",
                    group_prefix="GN_Cell",
                    primitive_kind="cylinder",
                    centers=c_centers,
                    dirs=c_dirs,
                    scales=c_scales,
                    col=col,
                    material=box_mat,
                    segments=c_seg,
                    smooth=c_smooth,
                    rgba=None,
                )
        else:
            for idx, (a_idx, b_idx) in enumerate(edges):
                _create_cylinder_mesh(
                    corners[a_idx],
                    corners[b_idx],
                    c_rad,
                    box_mat,
                    f"cell_{idx}",
                    col,
                    segments=c_seg,
                    smooth=c_smooth,
                )

        if bool(structure.get("show_cell_vectors", False)):
            vec_specs = (
                ("a", cell_vecs[0], "#EF4444"),
                ("b", cell_vecs[1], "#22C55E"),
                ("c", cell_vecs[2], "#3B82F6"),
            )
            import bmesh

            v_rad = max(0.08, c_rad * 1.65)
            for v_lbl, v_vec, v_hex in vec_specs:
                v_len = v_vec.length
                if v_len < 1e-4:
                    continue
                tip_len = min(0.42 * v_len, 2.8)
                v_dir = v_vec.normalized()
                shaft_end = origin + v_dir * max(0.2, tip_len - 0.35)
                cone_tip = origin + v_dir * tip_len
                v_mat = make_material(f"mat_cellvec_{v_lbl}", v_hex, roughness=0.35, specular=0.25)
                _create_cylinder_mesh(origin, shaft_end, v_rad, v_mat, f"cellvec_{v_lbl}_shaft", col, segments=14, smooth=True)
                cone_mesh = bpy.data.meshes.new(f"cellvec_{v_lbl}_head_mesh")
                bm_c = bmesh.new()
                bmesh.ops.create_cone(
                    bm_c,
                    cap_ends=True,
                    cap_tris=False,
                    segments=14,
                    radius1=v_rad * 2.2,
                    radius2=0.0,
                    depth=0.45,
                )
                bm_c.to_mesh(cone_mesh)
                bm_c.free()
                cone_mesh.materials.append(v_mat)
                c_obj = bpy.data.objects.new(f"cellvec_{v_lbl}_head", cone_mesh)
                c_obj.location = (shaft_end + cone_tip) * 0.5
                c_obj.rotation_mode = "QUATERNION"
                c_obj.rotation_quaternion = v_dir.to_track_quat("Z", "Y")
                col.objects.link(c_obj)

    raw_poly = structure.get("polyhedra", [])
    if isinstance(raw_poly, list) and raw_poly:
        poly_cfg = style.get("polyhedra", {})
        if not isinstance(poly_cfg, dict):
            poly_cfg = {}
        poly_mats: dict[tuple[Any, ...], bpy.types.Material] = {}
        edge_mats: dict[tuple[str, float, float], bpy.types.Material] = {}
        edge_protos: dict[str, bpy.types.Mesh] = {}
        for p_idx, poly in enumerate(raw_poly):
            verts = poly.get("vertices", [])
            faces = poly.get("faces", [])
            if len(verts) < 4 or not faces:
                continue
            p_hex = str(poly.get("color", poly_cfg.get("color", "#38BDF8")))
            p_alpha = round(max(0.05, min(0.95, float(poly.get("alpha", poly_cfg.get("alpha", 0.36))))), 3)
            p_rough = round(float(poly.get("roughness", poly_cfg.get("roughness", 0.25))), 4)
            p_coat = round(float(poly.get("coat_weight", poly_cfg.get("coat_weight", 0.0))), 4)
            p_coat_r = round(float(poly.get("coat_roughness", poly_cfg.get("coat_roughness", 0.1))), 4)
            p_spec = round(float(poly.get("specular", poly_cfg.get("specular", 0.4))), 4)
            p_met = round(float(poly.get("metallic", poly_cfg.get("metallic", 0.0))), 4)
            raw_ior = poly.get("ior", poly_cfg.get("ior"))
            p_ior = round(float(raw_ior), 4) if raw_ior is not None else None
            mat_key = (p_hex, p_alpha, p_rough, p_coat, p_coat_r, p_spec, p_met, p_ior)
            p_mat = poly_mats.get(mat_key)
            if p_mat is None:
                p_mat = make_material(
                    f"mat_poly_{len(poly_mats)}_{p_hex.lstrip('#')}_{int(p_alpha * 1000)}",
                    p_hex,
                    roughness=p_rough,
                    specular=p_spec,
                    metallic=p_met,
                    coat_weight=p_coat,
                    coat_roughness=p_coat_r,
                    ior=p_ior,
                    alpha=p_alpha,
                )
                poly_mats[mat_key] = p_mat

            v_vecs = [Vector((float(v[0]), float(v[1]), float(v[2]))) for v in verts]
            centroid = sum(v_vecs, Vector((0.0, 0.0, 0.0))) * (1.0 / len(v_vecs))
            inset_scale = max(0.8, min(1.0, float(poly.get("inset_scale", poly_cfg.get("inset_scale", 0.997)))))
            if abs(inset_scale - 1.0) > 1e-6:
                face_verts = [tuple(centroid + (v - centroid) * inset_scale) for v in v_vecs]
            else:
                face_verts = [tuple(v) for v in v_vecs]

            pmesh = bpy.data.meshes.new(f"poly_{p_idx}_mesh")
            pmesh.from_pydata(face_verts, [], [tuple(int(i) for i in f) for f in faces])
            for pg in pmesh.polygons:
                pg.use_smooth = False
            pmesh.update()
            pmesh.materials.append(p_mat)
            p_obj = bpy.data.objects.new(f"poly_{p_idx}", pmesh)
            bevel_w = float(poly.get("bevel_width", poly_cfg.get("bevel_width", 0.0)))
            if bevel_w > 0.0:
                bev = p_obj.modifiers.new("PolyBevel", type="BEVEL")
                bev.width = bevel_w
                bev.segments = int(poly.get("bevel_segments", poly_cfg.get("bevel_segments", 3)))
                if hasattr(bev, "limit_method"):
                    bev.limit_method = "ANGLE"
                    bev.angle_limit = math.radians(15.0)
                if hasattr(bev, "harden_normals"):
                    bev.harden_normals = False
            col.objects.link(p_obj)

            edge_rad = float(poly.get("edge_radius", poly_cfg.get("edge_radius", 0.035)))
            show_c_bonds = bool(poly.get("show_center_bonds", poly_cfg.get("show_center_bonds", False)))
            edges = poly.get("edges", [])
            if (edges and edge_rad > 0.0) or show_c_bonds:
                e_hex = str(poly.get("edge_color", poly_cfg.get("edge_color", "")) or "").strip()
                if not e_hex:
                    e_hex = _scale_srgb_hex(p_hex, 0.45)
                e_met = round(float(poly.get("edge_metallic", poly_cfg.get("edge_metallic", 0.20))), 4)
                e_rough = round(float(poly.get("edge_roughness", poly_cfg.get("edge_roughness", 0.22))), 4)
                emat = edge_mats.get((e_hex, e_met, e_rough))
                if emat is None:
                    emat = make_material(
                        f"mat_polyedge_{len(edge_mats)}_{e_hex.lstrip('#')}",
                        e_hex,
                        roughness=e_rough,
                        metallic=e_met,
                        specular=0.5,
                        coat_weight=0.25,
                    )
                    edge_mats[(e_hex, e_met, e_rough)] = emat
                e_proto = edge_protos.get(emat.name)
                if e_proto is None:
                    e_proto = _create_unit_cylinder_proto_mesh(f"proto_{emat.name}", segments=14, smooth=True, mat=emat)
                    edge_protos[emat.name] = e_proto
                if edges and edge_rad > 0.0:
                    for e_i, e in enumerate(edges):
                        if len(e) == 2:
                            ea, eb = int(e[0]), int(e[1])
                            if 0 <= ea < len(v_vecs) and 0 <= eb < len(v_vecs):
                                _create_cylinder_mesh(
                                    v_vecs[ea],
                                    v_vecs[eb],
                                    edge_rad,
                                    emat,
                                    f"poly_{p_idx}_edge_{e_i}",
                                    col,
                                    segments=14,
                                    smooth=True,
                                    proto_mesh=e_proto,
                                )
                if show_c_bonds:
                    raw_cp = poly.get("center_pos")
                    if isinstance(raw_cp, (list, tuple)) and len(raw_cp) == 3:
                        c_pos = Vector((float(raw_cp[0]), float(raw_cp[1]), float(raw_cp[2])))
                    elif isinstance(poly.get("center"), int) and 0 <= int(poly["center"]) < len(positions):
                        c_pos = positions[int(poly["center"])]
                    else:
                        c_pos = centroid
                    cb_rad = float(poly.get("center_bond_radius", poly_cfg.get("center_bond_radius", edge_rad if edge_rad > 0.0 else 0.035)))
                    if cb_rad > 0.0:
                        for v_i, v_co in enumerate(v_vecs):
                            _create_cylinder_mesh(
                                c_pos,
                                v_co,
                                cb_rad,
                                emat,
                                f"poly_{p_idx}_cb_{v_i}",
                                col,
                                segments=14,
                                smooth=True,
                                proto_mesh=e_proto,
                            )

    # (hkl) lattice planes: flat double-sided translucent polygons + subtle darker border rods
    plane_items = [
        p for p in resolve_lattice_plane_meshes(structure, style)
        if bool(p.get("visible", True)) and len(p.get("vertices") or []) >= 3
    ]
    if plane_items:
        plane_mats: dict[tuple[str, float], bpy.types.Material] = {}
        plane_edge_mats: dict[str, bpy.types.Material] = {}
        plane_edge_protos: dict[str, bpy.types.Mesh] = {}
        for pl_idx, plane in enumerate(plane_items):
            pl_hex = str(plane.get("color") or _LATTICE_PLANE_PALETTE_LOCAL[0]).upper()
            pl_alpha = round(max(0.0, min(1.0, float(plane.get("alpha", _LATTICE_PLANE_DEFAULT_ALPHA)))), 3)
            if pl_alpha < 0.005:
                continue
            pl_mat = plane_mats.get((pl_hex, pl_alpha))
            if pl_mat is None:
                pl_mat = make_material(
                    f"mat_lplane_{len(plane_mats)}_{pl_hex.lstrip('#')}_{int(round(pl_alpha * 1000))}",
                    pl_hex,
                    roughness=0.42,
                    specular=0.25,
                    metallic=0.0,
                    alpha=pl_alpha,
                )
                if hasattr(pl_mat, "use_backface_culling"):
                    pl_mat.use_backface_culling = False
                if hasattr(pl_mat, "show_transparent_back"):
                    pl_mat.show_transparent_back = False
                if hasattr(pl_mat, "surface_render_method"):
                    pl_mat.surface_render_method = "BLENDED"
                plane_mats[(pl_hex, pl_alpha)] = pl_mat
            pl_verts = [tuple(float(c) for c in v) for v in plane["vertices"]]
            pl_mesh = bpy.data.meshes.new(f"lattice_plane_{pl_idx}_mesh")
            pl_mesh.from_pydata(pl_verts, [], [tuple(range(len(pl_verts)))])
            for pg in pl_mesh.polygons:
                pg.use_smooth = False
            pl_mesh.update()
            pl_mesh.materials.append(pl_mat)
            pl_obj = bpy.data.objects.new(f"lattice_plane_{pl_idx}", pl_mesh)
            if hasattr(pl_obj, "visible_shadow"):
                pl_obj.visible_shadow = False
            col.objects.link(pl_obj)

            pl_edge_hex = _scale_srgb_hex(pl_hex, 0.62)
            pl_emat = plane_edge_mats.get(pl_edge_hex)
            if pl_emat is None:
                pl_emat = make_material(
                    f"mat_lplane_edge_{len(plane_edge_mats)}_{pl_edge_hex.lstrip('#')}",
                    pl_edge_hex,
                    roughness=0.35,
                    specular=0.3,
                )
                plane_edge_mats[pl_edge_hex] = pl_emat
                plane_edge_protos[pl_edge_hex] = _create_unit_cylinder_proto_mesh(
                    f"proto_{pl_emat.name}", segments=10, smooth=True, mat=pl_emat
                )
            pl_vecs = [Vector(v) for v in pl_verts]
            for e_i in range(len(pl_vecs)):
                edge_obj = _create_cylinder_mesh(
                    pl_vecs[e_i],
                    pl_vecs[(e_i + 1) % len(pl_vecs)],
                    0.018,
                    pl_emat,
                    f"lattice_plane_{pl_idx}_edge_{e_i}",
                    col,
                    segments=10,
                    smooth=True,
                    proto_mesh=plane_edge_protos[pl_edge_hex],
                )
                if edge_obj is not None and hasattr(edge_obj, "visible_shadow"):
                    edge_obj.visible_shadow = False
        if scene.render.engine == "CYCLES":
            scene.cycles.transparent_max_bounces = max(int(scene.cycles.transparent_max_bounces), 12)

    # 3D atomic vector field arrows (unified math + instanced shaft & cone prototypes)
    raw_vec_cfg = style.get("vectors", {})
    vec_cfg = dict(raw_vec_cfg) if isinstance(raw_vec_cfg, dict) else {}
    if "mode" not in vec_cfg:
        legacy_mode = structure.get("vector_mode", structure.get("vectors_mode"))
        if legacy_mode is not None and str(legacy_mode).strip():
            vec_cfg["mode"] = str(legacy_mode).strip().lower()
    if bool(structure.get("show_atoms", True)):
        raw_vecs, _vec_key = resolve_vector_field_from_structure(structure, vec_cfg, len(positions))
        if raw_vecs is not None:
            if _vec_key and "source" not in vec_cfg:
                vec_cfg["source"] = _vec_key
            vec_spec = compute_vector_arrows_spec(
                [tuple(p) for p in positions],
                raw_vecs,
                atom_radii,
                cfg=vec_cfg,
                alphas=alphas,
                bond_radius=b_rad,
            )
            if len(vec_spec.starts) > 0:
                use_gn_vectors = bool(
                    use_geonodes
                    and (n_atoms > 100 or len(vec_spec.starts) > 50)
                    and hasattr(bpy.types, "GeometryNodeTree")
                )
                if use_gn_vectors:
                    import numpy as np

                    v_rgba = np.asarray(
                        [srgb_hex_to_linear_rgba(hx) for hx in vec_spec.hex_colors],
                        dtype=np.float32,
                    )
                    v_dirs = np.asarray(vec_spec.dirs, dtype=np.float32)
                    v_starts = np.asarray(vec_spec.starts, dtype=np.float32)
                    v_bases = np.asarray(vec_spec.bases, dtype=np.float32)
                    v_shaft_len = np.asarray(vec_spec.shaft_lens, dtype=np.float32)
                    v_head_len = np.asarray(vec_spec.head_lens, dtype=np.float32)
                    v_shaft_rad = np.asarray(vec_spec.shaft_radii, dtype=np.float32)
                    v_head_rad = np.asarray(vec_spec.head_radii, dtype=np.float32)

                    shaft_mask = v_shaft_len > 1e-6
                    if np.any(shaft_mask):
                        vs_mat = make_material(
                            "mat_gn_vec_shafts",
                            "#FFFFFF",
                            roughness=0.28,
                            metallic=0.10,
                            specular=0.45,
                            color_attribute=GN_VEC_COLOR_ATTRIBUTE,
                        )
                        vs_centers = 0.5 * (v_starts[shaft_mask] + v_bases[shaft_mask])
                        vs_scales = np.column_stack((v_shaft_rad[shaft_mask], v_shaft_rad[shaft_mask], v_shaft_len[shaft_mask]))
                        _create_geonodes_oriented_instancer(
                            obj_name="gn_vec_shafts",
                            group_prefix="GN_Vec",
                            primitive_kind="cylinder",
                            centers=vs_centers,
                            dirs=v_dirs[shaft_mask],
                            scales=vs_scales,
                            col=col,
                            material=vs_mat,
                            segments=16,
                            smooth=True,
                            rgba=v_rgba[shaft_mask],
                            color_attr_name=GN_VEC_COLOR_ATTRIBUTE,
                        )

                    head_mask = v_head_len > 1e-6
                    if np.any(head_mask):
                        vh_mat = make_material(
                            "mat_gn_vec_heads",
                            "#FFFFFF",
                            roughness=0.28,
                            metallic=0.10,
                            specular=0.45,
                            color_attribute=GN_VEC_COLOR_ATTRIBUTE,
                        )
                        vh_scales = np.column_stack((v_head_rad[head_mask], v_head_rad[head_mask], v_head_len[head_mask]))
                        _create_geonodes_oriented_instancer(
                            obj_name="gn_vec_heads",
                            group_prefix="GN_Vec",
                            primitive_kind="cone",
                            centers=v_bases[head_mask],
                            dirs=v_dirs[head_mask],
                            scales=vh_scales,
                            col=col,
                            material=vh_mat,
                            segments=16,
                            smooth=True,
                            rgba=v_rgba[head_mask],
                            color_attr_name=GN_VEC_COLOR_ATTRIBUTE,
                        )
                else:
                    vec_mats: dict[str, bpy.types.Material] = {}
                    shaft_proto = _create_unit_cylinder_proto_mesh("proto_vec_arrow_shaft", segments=16, smooth=True, mat=None)
                    head_proto = _create_unit_cone_proto_mesh("proto_vec_arrow_head", segments=16, smooth=True, mat=None)
                    for v_idx in range(len(vec_spec.starts)):
                        hx = vec_spec.hex_colors[v_idx]
                        vec_mat = vec_mats.get(hx)
                        if vec_mat is None:
                            vec_mat = make_material(
                                f"mat_vec_arrow_{hx.lstrip('#')}",
                                hx,
                                roughness=0.28,
                                metallic=0.10,
                                specular=0.45,
                            )
                            vec_mats[hx] = vec_mat

                        start_pt = Vector((float(vec_spec.starts[v_idx, 0]), float(vec_spec.starts[v_idx, 1]), float(vec_spec.starts[v_idx, 2])))
                        base_pt = Vector((float(vec_spec.bases[v_idx, 0]), float(vec_spec.bases[v_idx, 1]), float(vec_spec.bases[v_idx, 2])))
                        tip_pt = Vector((float(vec_spec.tips[v_idx, 0]), float(vec_spec.tips[v_idx, 1]), float(vec_spec.tips[v_idx, 2])))
                        v_dir = Vector((float(vec_spec.dirs[v_idx, 0]), float(vec_spec.dirs[v_idx, 1]), float(vec_spec.dirs[v_idx, 2]))).normalized()
                        q_rot = v_dir.to_track_quat("Z", "Y")
                        shaft_rad = float(vec_spec.shaft_radii[v_idx])
                        head_rad = float(vec_spec.head_radii[v_idx])
                        shaft_len = float(vec_spec.shaft_lens[v_idx])
                        head_len = float(vec_spec.head_lens[v_idx])

                        vs_obj = bpy.data.objects.new(f"vec_arrow_shaft_{v_idx}", shaft_proto)
                        vs_obj.material_slots[0].link = "OBJECT"
                        vs_obj.material_slots[0].material = vec_mat
                        vs_obj.location = (start_pt + base_pt) * 0.5
                        vs_obj.rotation_mode = "QUATERNION"
                        vs_obj.rotation_quaternion = q_rot
                        vs_obj.scale = (shaft_rad, shaft_rad, shaft_len)
                        col.objects.link(vs_obj)

                        vh_obj = bpy.data.objects.new(f"vec_arrow_head_{v_idx}", head_proto)
                        vh_obj.material_slots[0].link = "OBJECT"
                        vh_obj.material_slots[0].material = vec_mat
                        vh_obj.location = (base_pt + tip_pt) * 0.5
                        vh_obj.rotation_mode = "QUATERNION"
                        vh_obj.rotation_quaternion = q_rot
                        vh_obj.scale = (head_rad, head_rad, head_len)
                        col.objects.link(vh_obj)

    # Volumetric isosurfaces (pre-extracted neutral meshes and/or on-demand style.isosurfaces extraction)
    iso_items: list[dict[str, Any]] = []
    raw_struct_isos = structure.get("isosurfaces")
    style_iso_enabled, style_iso_specs, enabled_iso_specs = select_style_iso_specs(style.get("isosurfaces"))
    if isinstance(raw_struct_isos, list) and raw_struct_isos:
        if style_iso_enabled:
            for raw_im in raw_struct_isos:
                if not isinstance(raw_im, dict):
                    continue
                dec_im = decode_isosurface_mesh_payload(raw_im)
                if enabled_iso_specs:
                    apply_iso_spec_overrides(dec_im, style_iso_specs, enabled_iso_specs, include_rim=False)
                iso_items.append(dec_im)
    elif style_iso_specs:
        grid_cache: dict[tuple[str, str, bool | None], Any] = {}
        for sp in style_iso_specs:
            if not bool(sp.get("enabled", True)):
                continue
            sp_file = str(sp.get("file") or "").strip()
            if not sp_file:
                continue
            sp_fmt = str(sp.get("format") or "auto").strip().lower()
            sp_norm = sp.get("normalize_volume")
            ck = (sp_file, sp_fmt, sp_norm if sp_norm is None else bool(sp_norm))
            grid = grid_cache.get(ck)
            if grid is None:
                grid = load_volumetric_grid(sp_file, fmt=sp_fmt, normalize_volume=sp_norm)
                grid_cache[ck] = grid
            iso_items.extend(extract_isosurfaces_from_grid(grid, sp))

    # Append dimer translucent capsule envelopes outside volumetric style_iso_enabled.
    if dimer_data["enabled"] and dimer_data["capsules"]:
        iso_items.extend(dimer_data["capsules"])

    if iso_items:
        iso_mats: dict[tuple[Any, ...], bpy.types.Material] = {}
        for i_idx, iso_m in enumerate(iso_items):
            verts = iso_m.get("vertices")
            faces = iso_m.get("faces")
            if verts is None or faces is None or len(verts) < 3 or len(faces) == 0:
                continue
            norms = iso_m.get("normals")
            sign_i = int(iso_m.get("sign", 1))
            def_hex = DEFAULT_ISO_POS_COLOR if sign_i >= 0 else DEFAULT_ISO_NEG_COLOR
            i_hex = str(iso_m.get("color", def_hex))
            i_alpha = round(max(0.0, min(1.0, float(iso_m.get("alpha", DEFAULT_ISO_ALPHA)))), 3)
            if i_alpha < 0.005:
                continue
            i_style = str(iso_m.get("style", "translucent")).strip().lower()
            i_rough = round(float(iso_m.get("roughness", 0.35)), 4)
            i_met = round(float(iso_m.get("metallic", 0.0)), 4)
            i_spec = round(float(iso_m.get("specular", 0.40)), 4)
            i_ior = round(float(iso_m.get("ior", 1.45)), 4)
            i_trans = round(float(iso_m.get("transmission_weight", 0.0)), 4)
            i_coat = round(float(iso_m.get("coat_weight", 0.0)), 4)
            i_coat_r = round(float(iso_m.get("coat_roughness", 0.10)), 4)
            i_tshadow = bool(iso_m.get("transparent_shadow", True))
            i_twosided = bool(iso_m.get("two_sided", True))
            i_ascale = round(float(iso_m.get("alpha_scale", 1.0)), 4)

            mat_k = (i_hex, i_alpha, i_style, i_rough, i_met, i_spec, i_ior, i_trans, i_coat, i_coat_r, i_tshadow, i_twosided, i_ascale)
            imat = iso_mats.get(mat_k)
            if imat is None:
                imat = _make_isosurface_material(
                    f"mat_iso_{len(iso_mats)}_{i_hex.lstrip('#')}_{int(round(i_alpha * 1000))}",
                    i_hex,
                    alpha=i_alpha,
                    style_name=i_style,
                    roughness=i_rough,
                    metallic=i_met,
                    specular=i_spec,
                    ior=i_ior,
                    transmission_weight=i_trans,
                    coat_weight=i_coat,
                    coat_roughness=i_coat_r,
                    transparent_shadow=i_tshadow,
                    two_sided=i_twosided,
                    alpha_scale=i_ascale,
                )
                iso_mats[mat_k] = imat

            imesh = bpy.data.meshes.new(f"iso_{i_idx}_mesh")
            imesh.from_pydata(verts.tolist(), [], faces.tolist())
            if len(imesh.polygons) > 0:
                imesh.polygons.foreach_set("use_smooth", [True] * len(imesh.polygons))
            imesh.update()
            if norms is not None and len(norms) == len(verts) and hasattr(imesh, "normals_split_custom_set_from_vertices"):
                try:
                    imesh.normals_split_custom_set_from_vertices(norms.tolist())
                except Exception as exc:
                    _LOG.debug("Failed to apply custom vertex normals to isosurface %d: %s", i_idx, exc)
            imesh.materials.append(imat)
            sign_lbl = "pos" if sign_i >= 0 else "neg"
            iobj = bpy.data.objects.new(f"iso_{i_idx}_{sign_lbl}", imesh)
            if i_style == "flat":
                for vis_attr in ("visible_diffuse", "visible_glossy", "visible_transmission"):
                    if hasattr(iobj, vis_attr):
                        setattr(iobj, vis_attr, False)
            col.objects.link(iobj)

        if scene.render.engine == "CYCLES":
            scene.cycles.transparent_max_bounces = max(int(scene.cycles.transparent_max_bounces), 16)

    # Framing & camera
    poly_list = raw_poly if isinstance(raw_poly, list) else []
    target, pts_frame = compute_framing_points(
        positions=positions,
        radii=atom_radii,
        has_cell=has_cell,
        origin=origin,
        cell_vecs=cell_vecs,
        crop_z=crop_z,
        show_atoms=show_atoms,
        polyhedra=poly_list,
        isosurfaces=iso_items,
    )
    extra_pts = _collect_extra_framing_vectors(poly_list, iso_items) if has_cell else []
    framing_data = {
        "target": target,
        "pts_frame": pts_frame,
        "atom_spheres": (positions, atom_radii) if (has_cell and show_atoms and positions) else None,
        "extra_points": extra_pts or None,
        "crop_z": crop_z,
        "cell_vecs": cell_vecs if has_cell else None,
        "n_atoms": len(symbols) if show_atoms else 0,
        "n_bonds": len(bond_pairs) if show_atoms else 0,
        "dof": structure.get("dof"),
    }

    cam_data = bpy.data.cameras.new("OrthoCam")
    cam_data.type = str(cam_cfg.get("type", "ORTHO"))
    cam_obj = bpy.data.objects.new("OrthoCam", cam_data)
    col.objects.link(cam_obj)
    scene.camera = cam_obj

    apply_camera_view(
        scene=scene,
        cam_obj=cam_obj,
        view=view,
        framing_data=framing_data,
        style=style,
        fit_override=fit_override,
    )
    setup_lighting(col, target=target, style=style, cam_obj=cam_obj)
    # Reconcile production Cycles bounce caps once polyhedra/isosurface/dimer meshes exist in bpy.data.objects.
    _apply_final_cycles_settings(scene, style)
    return framing_data


def _parse_crop_z(val: str | None) -> tuple[float, float] | None:
    if not val or val.lower() == "none":
        return None
    if val.lower() == "auto":
        return (2.0, 4.0)
    parts = [float(x.strip()) for x in val.split(",")]
    if len(parts) == 1:
        return (parts[0], parts[0])
    if len(parts) == 2:
        return (parts[0], parts[1])
    raise ValueError(f"Invalid --crop-z value: {val!r}")


def _resolve_view_arg(view_val: str | dict[str, Any]) -> str | dict[str, Any]:
    if isinstance(view_val, dict):
        return validate_view_dict(upgrade_legacy_dict(view_val, kind="view"))
    view_str = str(view_val)
    if view_str.lower() in VIEW_PRESETS:
        return view_str.lower()
    view_path = Path(view_str)
    if view_path.is_file():
        return validate_view_dict(upgrade_legacy_dict(json.loads(view_path.read_text(encoding="utf-8")), kind="view"))
    raise FileNotFoundError(f"Unknown preset or missing view file: {view_str}")


def _style_has_translucent_shells(style: dict[str, Any], *, include_scene_objects: bool = False) -> bool:
    """True when polyhedra, isosurfaces, dimer envelopes, or translucent scene meshes are active."""
    poly_enabled = (
        bool((style.get("polyhedra") or {}).get("enabled", False))
        if isinstance(style, dict) and isinstance(style.get("polyhedra"), dict)
        else False
    )
    raw_iso_st = style.get("isosurfaces") if isinstance(style, dict) else None
    if isinstance(raw_iso_st, list):
        iso_enabled = any(isinstance(x, dict) and bool(x.get("enabled", True)) for x in raw_iso_st)
    elif isinstance(raw_iso_st, dict):
        iso_enabled = bool(raw_iso_st.get("enabled", True))
    else:
        iso_enabled = False
    dim_cfg_st = style.get("dimers") if isinstance(style, dict) else None
    dimer_env = (
        isinstance(dim_cfg_st, dict)
        and bool(dim_cfg_st.get("enabled", False))
        and bool(dim_cfg_st.get("envelope", True))
    )
    has_objs = (
        any(o.name.startswith(("iso_", "poly_", "lattice_plane_")) for o in bpy.data.objects)
        if include_scene_objects
        else False
    )
    return poly_enabled or iso_enabled or dimer_env or has_objs


def _apply_production_cycles_settings(
    scene: bpy.types.Scene,
    style: dict[str, Any],
    *,
    active_backend: str | None = None,
    include_scene_objects: bool = False,
) -> None:
    """Single source of truth for production Cycles quality settings (cold & warm parity)."""
    render_cfg = style.get("render", {}) if isinstance(style, dict) else {}
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = bool(render_cfg.get("use_persistent_data", True))
    if scene.render.engine != "CYCLES":
        return
    c = scene.cycles
    c.samples = int(render_cfg.get("samples", 64))
    c.use_denoising = bool(render_cfg.get("use_denoising", True))
    if hasattr(c, "denoising_prefilter"):
        try:
            c.denoising_prefilter = str(render_cfg.get("denoising_prefilter", "FAST"))
        except Exception as exc:
            _LOG.debug("Failed to set denoising_prefilter: %s", exc)
    if hasattr(c, "use_adaptive_sampling"):
        c.use_adaptive_sampling = bool(render_cfg.get("use_adaptive_sampling", True))
    if hasattr(c, "adaptive_threshold"):
        c.adaptive_threshold = float(render_cfg.get("adaptive_threshold", 0.015))
    if hasattr(c, "filter_width"):
        c.filter_width = float(render_cfg.get("filter_width", 1.5))
    has_translucent_shells = _style_has_translucent_shells(style, include_scene_objects=include_scene_objects)
    c.max_bounces = int(render_cfg.get("max_bounces", 10 if has_translucent_shells else 4))
    c.diffuse_bounces = int(render_cfg.get("diffuse_bounces", 4 if has_translucent_shells else 2))
    c.glossy_bounces = int(render_cfg.get("glossy_bounces", 4 if has_translucent_shells else 2))
    c.transmission_bounces = int(render_cfg.get("transmission_bounces", 8 if has_translucent_shells else 3))
    c.transparent_max_bounces = int(render_cfg.get("transparent_max_bounces", 16 if has_translucent_shells else 6))
    raw_mat = style.get("material") if isinstance(style, dict) else None
    mat_cfg = raw_mat if isinstance(raw_mat, dict) else {}
    bpy_materials = getattr(getattr(bpy, "data", None), "materials", ()) or ()
    has_frosted = (
        include_scene_objects
        and any(isinstance(m, dict) and m.get("atmos_shader_mode") == "frosted" or (hasattr(m, "get") and m.get("atmos_shader_mode") == "frosted") for m in bpy_materials)
    ) or str(mat_cfg.get("shader_mode") or mat_cfg.get("finish") or "").strip().lower() in ("frosted", "atmos_frosted")
    if has_frosted:
        c.max_bounces = max(int(c.max_bounces), 8)
        c.transmission_bounces = max(int(c.transmission_bounces), 8)
        c.transparent_max_bounces = max(int(c.transparent_max_bounces), 8)
    if hasattr(c, "light_sampling_threshold"):
        c.light_sampling_threshold = float(render_cfg.get("light_sampling_threshold", 0.02))
    if hasattr(c, "caustics_reflective"):
        c.caustics_reflective = False
    if hasattr(c, "caustics_refractive"):
        c.caustics_refractive = False
    if hasattr(c, "denoising_use_gpu"):
        try:
            if "denoising_use_gpu" in render_cfg:
                c.denoising_use_gpu = bool(render_cfg["denoising_use_gpu"])
            elif active_backend is not None:
                # Apple Silicon AMX/Accelerate CPU OIDN avoids headless Metal MPS init stalls.
                c.denoising_use_gpu = bool(c.device == "GPU" and active_backend != "METAL")
            elif sys.platform == "darwin":
                c.denoising_use_gpu = False
        except Exception as exc:
            _LOG.debug("Failed to set denoising_use_gpu: %s", exc)


def _apply_final_cycles_settings(scene: bpy.types.Scene, style: dict[str, Any]) -> None:
    """Restore full production Cycles quality settings on a warm or freshly built scene."""
    _apply_production_cycles_settings(scene, style, active_backend=None, include_scene_objects=True)


def _apply_fast_preview_cycles_settings(
    scene: bpy.types.Scene,
    preview_profile: dict[str, Any] | None = None,
) -> None:
    """Tune Cycles bounce caps, adaptive sampling, and AA filter for fast crisp previews."""
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True
    if hasattr(scene.render, "image_settings") and hasattr(scene.render.image_settings, "compression"):
        scene.render.image_settings.compression = 0
    if scene.render.engine != "CYCLES":
        return
    prof = preview_profile if isinstance(preview_profile, dict) else {}
    c = scene.cycles
    c.max_bounces = int(prof.get("max_bounces", 2))
    c.diffuse_bounces = int(prof.get("diffuse_bounces", 1))
    c.glossy_bounces = int(prof.get("glossy_bounces", 1))
    c.transmission_bounces = int(prof.get("transmission_bounces", 2))
    base_trans = int(prof.get("transparent_max_bounces", 4))
    has_translucent = any(o.name.startswith(("iso_", "poly_", "lattice_plane_")) for o in bpy.data.objects)
    c.transparent_max_bounces = (
        max(base_trans, int(prof.get("translucent_bounces", 12))) if has_translucent else base_trans
    )
    if any(m.get("atmos_shader_mode") == "frosted" for m in bpy.data.materials):
        # Frosted spheres refract light: enter + exit needs at least a few transmission bounces.
        c.max_bounces = max(int(c.max_bounces), 4)
        c.transmission_bounces = max(int(c.transmission_bounces), 4)
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.use_denoising = True
    c.use_adaptive_sampling = True
    c.adaptive_threshold = float(prof.get("adaptive_threshold", 0.06))
    c.filter_width = 1.1
    prefilter = str(prof.get("denoising_prefilter", "NONE")).upper()
    if hasattr(c, "denoising_prefilter"):
        try:
            c.denoising_prefilter = prefilter
        except Exception as exc:
            _LOG.debug("Preview denoising_prefilter=%r unsupported, falling back to FAST: %s", prefilter, exc)
            try:
                c.denoising_prefilter = "FAST"
            except Exception as exc2:
                _LOG.debug("Preview denoising_prefilter='FAST' fallback failed: %s", exc2)
    if sys.platform == "darwin" and hasattr(c, "denoising_use_gpu"):
        try:
            c.denoising_use_gpu = False
        except Exception as exc:
            _LOG.debug("Failed to disable preview denoising_use_gpu on macOS: %s", exc)


def _update_scene_materials_in_place(scene: bpy.types.Scene, style: dict[str, Any]) -> bool:
    """Update Principled BSDF & world background in place; return False if full node rebuild is needed."""
    mat_cfg = style.get("material", {})
    if isinstance(mat_cfg, dict) and (mat_cfg.get("by_element") or mat_cfg.get("by_site")):
        return False
    raw_iso_st = style.get("isosurfaces")
    iso_specs_st = (
        raw_iso_st
        if isinstance(raw_iso_st, list)
        else ([raw_iso_st] if isinstance(raw_iso_st, dict) else [])
    )
    dimers_cfg_st = style.get("dimers")
    if (isinstance(dimers_cfg_st, dict) and bool(dimers_cfg_st.get("enabled", False))) or any(
        m.name.startswith("mat_dimer_") for m in bpy.data.materials
    ):
        return False
    if any(isinstance(x, dict) and bool(x.get("enabled", True)) for x in iso_specs_st) or any(
        m.name.startswith(("mat_iso_", "mat_bond_oi_")) for m in bpy.data.materials
    ):
        return False
    skip_prefixes = (
        "mat_bond_",
        "mat_gn_single_bond_",
        "mat_gn_vec_",
        "mat_cell",
        "mat_cellvec_",
        "mat_poly_",
        "mat_iso_",
        "mat_lplane_",
        "mat_dashed_",
        "mat_arrow_",
        "mat_vec_arrow",
    )
    atom_mats = [m for m in bpy.data.materials if m.name.startswith("mat_") and not m.name.startswith(skip_prefixes)]
    if not atom_mats or any(
        m.get("atomic_has_override") or m.get("atmos_shader_mode") or m.get("atomic_multi_element")
        for m in atom_mats
    ):
        return False

    for mat in atom_mats:
        elem = str(mat.get("atomic_element") or "")
        if not elem:
            parts = mat.name.split("_")
            if parts[1:2] == ["emitter"] and len(parts) >= 4:
                elem = parts[3]
            elif len(parts) >= 4:
                elem = parts[1]
            else:
                continue
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            return False
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf is None:
            return False
        kw = _element_material_kwargs(elem, style)
        if kw.get("shader_mode"):
            return False  # A procedural finish graph needs a full material rebuild.
        bsdf.inputs["Roughness"].default_value = kw["roughness"]
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = kw["metallic"]
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = kw["specular"]
        elif "Specular" in bsdf.inputs:
            bsdf.inputs["Specular"].default_value = kw["specular"]
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = kw["subsurface_weight"]
        elif "Subsurface" in bsdf.inputs:
            bsdf.inputs["Subsurface"].default_value = kw["subsurface_weight"]
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = kw["subsurface_scale"]
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = kw["coat_weight"]
        elif "Clearcoat" in bsdf.inputs:
            bsdf.inputs["Clearcoat"].default_value = kw["coat_weight"]
        if "Coat Roughness" in bsdf.inputs:
            bsdf.inputs["Coat Roughness"].default_value = kw["coat_roughness"]
        elif "Clearcoat Roughness" in bsdf.inputs:
            bsdf.inputs["Clearcoat Roughness"].default_value = kw["coat_roughness"]

        ao_nodes = [n for n in nt.nodes if getattr(n, "type", "") == "AMBIENT_OCCLUSION"]
        if kw["ao_factor"] > 0.0 and not ao_nodes:
            return False
        for ao_n in ao_nodes:
            if "Distance" in ao_n.inputs:
                ao_n.inputs["Distance"].default_value = kw["ao_distance"]
        for n in nt.nodes:
            ntype = getattr(n, "type", "")
            if ntype in ("MIX", "MIX_RGB"):
                n.inputs[0].default_value = kw["ao_factor"]

    def _sync_view_settings(scene_obj: bpy.types.Scene, st: dict[str, Any]) -> None:
        render_cfg = st.get("render", {})
        vs = getattr(scene_obj, "view_settings", None)
        if vs is None:
            return
        vt = render_cfg.get("view_transform")
        if vt:
            try:
                vs.view_transform = str(vt)
            except Exception as exc:
                _LOG.debug("Failed to set view_transform=%r in place: %s", vt, exc)
        look = render_cfg.get("look")
        if look:
            try:
                vs.look = str(look)
            except Exception as exc:
                _LOG.debug("Failed to set look=%r in place: %s", look, exc)
        if "exposure" in render_cfg and render_cfg["exposure"] is not None:
            try:
                vs.exposure = float(render_cfg["exposure"])
            except Exception as exc:
                _LOG.debug("Failed to set exposure in place: %s", exc)

    _sync_view_settings(scene, style)

    world_cfg = style.get("world", {})
    if scene.world is not None and scene.world.node_tree is not None:
        bg = scene.world.node_tree.nodes.get("Background")
        if bg is not None:
            raw_wcol = world_cfg.get("color", [0.90, 0.92, 0.95, 1.0])
            if len(raw_wcol) == 3:
                wcol = (float(raw_wcol[0]), float(raw_wcol[1]), float(raw_wcol[2]), 1.0)
            else:
                wcol = (float(raw_wcol[0]), float(raw_wcol[1]), float(raw_wcol[2]), float(raw_wcol[3]))
            _configure_world_dome(scene.world.node_tree, bg, wcol, use_dome=(scene.render.engine == "CYCLES"))
            bg.inputs["Strength"].default_value = float(world_cfg.get("strength", 0.38))
    return True


def run_preview_server() -> None:
    """Keep Blender warm and render preview PNGs on demand from JSON-line commands on stdin."""
    current_scene_key: str | None = None
    current_geom_key: str | None = None
    cached_framing: dict[str, Any] | None = None
    first_build = True
    print("PREVIEW_READY", flush=True)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        seq: Any = "?"
        out_path: Path | None = None
        pre_fresh: tuple[int, int] | None = None

        def _restore_local_mtime() -> None:
            if out_path is None or pre_fresh is None or not out_path.is_file():
                return
            try:
                st_cur = out_path.stat()
                cur_ns = int(getattr(st_cur, "st_mtime_ns", int(st_cur.st_mtime * 1e9)))
                if cur_ns == pre_fresh[1]:
                    os.utime(out_path, ns=(int(getattr(st_cur, "st_atime_ns", pre_fresh[0])), pre_fresh[0]))
            except OSError:
                pass

        try:
            cmd = json.loads(line)
            action = cmd.get("action")
            if action == "quit":
                break
            if action != "render":
                continue

            seq = cmd["seq"]
            is_final = str(cmd.get("mode", "preview")).lower() == "final"
            draft_fast = bool(cmd.get("draft_fast", False))
            scene_key = str(cmd["scene_key"])
            geom_key = str(cmd.get("geom_key") or scene_key)
            style = validate_style_dict(
                upgrade_legacy_dict(json.loads(Path(cmd["style"]).read_text(encoding="utf-8")), kind="style")
            )
            if cmd.get("samples") is not None:
                style.setdefault("render", {})["samples"] = int(cmd["samples"])
            res = tuple(int(x) for x in cmd["resolution"])
            view_arg = _resolve_view_arg(cmd["view"])

            reused_geom = (
                current_scene_key is not None
                and current_geom_key == geom_key
                and (scene_key == current_scene_key or _update_scene_materials_in_place(bpy.context.scene, style))
            )
            if not reused_geom:
                structure = json.loads(Path(cmd["structure"]).read_text(encoding="utf-8"))
                raw_crop_z = cmd.get("crop_z")
                parsed_crop_z = (
                    (float(raw_crop_z[0]), float(raw_crop_z[1]))
                    if isinstance(raw_crop_z, (list, tuple)) and len(raw_crop_z) == 2
                    else _parse_crop_z(raw_crop_z)
                )
                cached_framing = build_scene(
                    structure=structure,
                    style=style,
                    view=view_arg,
                    crop_z=parsed_crop_z,
                    resolution=res,
                    bonds_mode_override=cmd.get("bonds"),
                    reset_factory=first_build,
                    fit_override=bool(cmd.get("fit_view", False)),
                    radius_scale=float(cmd.get("radius_scale", 1.0)),
                    bond_color_override=cmd.get("bond_color"),
                    show_cell_override=False if cmd.get("no_cell", False) else None,
                )
                first_build = False
                scene = bpy.context.scene
            else:
                scene = bpy.context.scene
                scene.render.resolution_x = res[0]
                scene.render.resolution_y = res[1]
                scene.render.resolution_percentage = 100
                apply_camera_view(
                    scene=scene,
                    cam_obj=scene.camera,
                    view=view_arg,
                    framing_data=cached_framing,
                    style=style,
                    fit_override=bool(cmd.get("fit_view", False)),
                )
                sun_obj = bpy.data.objects.get("AtomicSun")
                sun_cfg = (style.get("lighting") or {}).get("sun") if isinstance(style.get("lighting"), dict) else None
                if sun_obj is not None and isinstance(sun_cfg, dict) and sun_cfg.get("key_light_azimuth") is not None:
                    _orient_atomic_sun(sun_obj, Vector(cached_framing["target"]), sun_cfg, cam_obj=scene.camera)

            if not is_final:
                prof = cmd.get("preview_profile")
                if not isinstance(prof, dict) and draft_fast:
                    prof = {
                        "max_bounces": 2,
                        "diffuse_bounces": 1,
                        "glossy_bounces": 1,
                        "transmission_bounces": 2,
                        "transparent_max_bounces": 4,
                        "translucent_bounces": 16,
                        "adaptive_threshold": 0.06,
                        "denoising_prefilter": "NONE",
                    }
                _apply_fast_preview_cycles_settings(scene, preview_profile=prof if isinstance(prof, dict) else None)
            else:
                if hasattr(scene.render, "image_settings") and hasattr(scene.render.image_settings, "compression"):
                    scene.render.image_settings.compression = 15
                _apply_final_cycles_settings(scene, style)

            if cmd.get("samples") is not None and scene.render.engine == "CYCLES":
                scene.cycles.samples = int(cmd["samples"])
            current_scene_key = scene_key
            current_geom_key = geom_key

            out_path = Path(cmd["out"])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            caller_checked = bool(cmd.get("caller_checked_freshness", False))
            if not caller_checked and out_path.is_file():
                try:
                    st_pre = out_path.stat()
                    orig_ns = int(getattr(st_pre, "st_mtime_ns", int(st_pre.st_mtime * 1e9)))
                    shifted = max(0, orig_ns - 2_000_000_000)
                    os.utime(out_path, ns=(int(getattr(st_pre, "st_atime_ns", orig_ns)), shifted))
                    after_ns = int(getattr(out_path.stat(), "st_mtime_ns", shifted))
                    pre_fresh = (orig_ns, after_ns)
                except OSError:
                    pre_fresh = None
            bpy.context.scene.render.filepath = str(out_path.resolve())
            bpy.ops.render.render(write_still=True)
            if not out_path.is_file() or out_path.stat().st_size <= 0:
                _restore_local_mtime()
                raise RuntimeError(f"Blender render did not produce a non-empty file: {out_path}")
            if pre_fresh is not None:
                cur_ns = int(getattr(out_path.stat(), "st_mtime_ns", int(out_path.stat().st_mtime * 1e9)))
                if cur_ns <= pre_fresh[1]:
                    _restore_local_mtime()
                    raise RuntimeError(f"Blender render left pre-existing output stale: {out_path}")
            print(f"PREVIEW_DONE {seq} {out_path}", flush=True)
        except Exception as exc:
            _restore_local_mtime()
            current_scene_key = None
            current_geom_key = None
            cached_framing = None
            msg = " ".join(str(exc).splitlines())
            print(f"PREVIEW_ERR {seq} {msg}", flush=True)


def main() -> None:
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("Expected '--' followed by render arguments.")
    args_list = argv[argv.index("--") + 1 :]

    parser = argparse.ArgumentParser(description="Render neutral structure JSON inside Blender.")
    parser.add_argument("--structure", type=Path, default=None)
    parser.add_argument("--style", type=Path, default=None)
    parser.add_argument("--preview-server", action="store_true", help="Read JSON preview render commands on stdin")
    parser.add_argument("--view", default="iso", help="Preset name or path to view.json")
    parser.add_argument("--out", type=Path, default=None, help="Output PNG path")
    parser.add_argument("--save-blend", type=Path, default=None, help="Optional output .blend path")
    parser.add_argument("--crop-z", default=None, help="auto or bot,top margin in Angstrom")
    parser.add_argument("--resolution", nargs=2, type=int, default=None, metavar=("W", "H"))
    parser.add_argument("--samples", type=int, default=None, help="Override Cycles sample count")
    parser.add_argument("--bonds", choices=["table", "auto", "none"], default=None)
    parser.add_argument("--bond-color", choices=["style", "single", "bicolor"], default=None)
    parser.add_argument("--radius-scale", type=float, default=1.0, help="Scale factor for atom sphere radii")
    parser.add_argument("--no-cell", action="store_true", help="Hide periodic cell wireframe")
    parser.add_argument("--fit-view", action="store_true", help="Re-fit view.json orientation to structure")
    args = parser.parse_args(args_list)

    if args.preview_server:
        run_preview_server()
        return

    if args.structure is None or args.style is None:
        parser.error("--structure and --style are required unless --preview-server is set.")

    structure = json.loads(args.structure.read_text(encoding="utf-8"))
    style = validate_style_dict(
        upgrade_legacy_dict(json.loads(args.style.read_text(encoding="utf-8")), kind="style")
    )
    if args.samples is not None:
        style.setdefault("render", {})["samples"] = int(args.samples)

    view_arg = _resolve_view_arg(args.view)

    build_scene(
        structure=structure,
        style=style,
        view=view_arg,
        crop_z=_parse_crop_z(args.crop_z),
        resolution=tuple(args.resolution) if args.resolution else None,
        bonds_mode_override=args.bonds,
        reset_factory=True,
        fit_override=args.fit_view,
        radius_scale=float(args.radius_scale),
        bond_color_override=args.bond_color,
        show_cell_override=False if args.no_cell else None,
        use_geonodes=(args.save_blend is None),
    )

    if args.save_blend is not None:
        args.save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save_blend.resolve()))
        print(f"Saved blend -> {args.save_blend}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        bpy.context.scene.render.filepath = str(args.out.resolve())
        bpy.ops.render.render(write_still=True)
        print(f"Rendered -> {args.out}")


if __name__ == "__main__":
    main()
