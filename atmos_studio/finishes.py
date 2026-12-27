"""Surface finish registry shared by Cycles styles, the OpenGL viewport, and the Finish Gallery.

Each finish carries the nine scalar ``style.v1`` material keys plus a ``shader_mode`` that selects a
procedural shader (Cycles node graph and the matching OpenGL / NumPy shading). Finish names are part
of the ``style.v1`` ``finish_preset`` enum, so a style can store ``"material": {"finish": "atmos_haze"}``
directly; the scalars are written alongside so older readers still get a close approximation.

The Finish Gallery shows eight finishes (four ATMOS, four Core). ``atmos_brushed`` (the metal half
of ``atmos_signature``), ``chalk`` and ``flat`` stay available to styles, the CLI and per-atom
overrides without a gallery sphere.

Pure stdlib so Blender's embedded Python can load it next to ``elements.py``; NumPy is imported
lazily and only by the preview helpers.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

MATERIAL_KEYS: tuple[str, ...] = (
    "roughness",
    "specular",
    "metallic",
    "subsurface_weight",
    "subsurface_scale",
    "coat_weight",
    "coat_roughness",
    "ao_factor",
    "ao_distance",
)

# Procedural shader modes; the integer ids are packed into the GL sphere instances.
SHADER_MODES: tuple[str, ...] = ("", "clay", "frosted", "haze", "ink", "brushed")
SHADER_MODE_IDS: Mapping[str, int] = MappingProxyType({m: i for i, m in enumerate(SHADER_MODES)})

DEFAULT_FINISH = "studio"
MATCH_TOLERANCE = 1e-3


@dataclass(frozen=True)
class FinishSpec:
    """One named surface finish.

    ``params`` holds all nine material scalars. A pairing finish (``metal`` and ``nonmetal`` set)
    assigns another finish to each element class; its ``params`` / ``shader_mode`` are the
    non-metal fallback.
    """

    key: str
    label: str
    title: str
    full_name: str
    description: str
    group: str
    params: Mapping[str, float]
    shader_mode: str = ""
    metal: str | None = None
    nonmetal: str | None = None
    in_gallery: bool = True

    @property
    def is_pairing(self) -> bool:
        return self.metal is not None and self.nonmetal is not None

    @property
    def tooltip(self) -> str:
        head = self.title if self.full_name == self.title else f"{self.title} ({self.full_name})"
        return f"{head}\n{self.description}"


def _params(
    roughness: float,
    specular: float,
    metallic: float,
    subsurface_weight: float = 0.0,
    subsurface_scale: float = 0.08,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.03,
    ao_factor: float = 0.0,
    ao_distance: float = 0.9,
) -> Mapping[str, float]:
    return MappingProxyType(
        {
            "roughness": roughness,
            "specular": specular,
            "metallic": metallic,
            "subsurface_weight": subsurface_weight,
            "subsurface_scale": subsurface_scale,
            "coat_weight": coat_weight,
            "coat_roughness": coat_roughness,
            "ao_factor": ao_factor,
            "ao_distance": ao_distance,
        }
    )


_HAZE = _params(0.72, 0.14, 0.0, ao_factor=0.35, ao_distance=1.0)

_SPECS: tuple[FinishSpec, ...] = (
    # Core gallery row ("studio" stays index 0)
    FinishSpec(
        "studio", "Studio", "Studio", "Studio",
        "Balanced dielectric; keeps the style's own material.", "core",
        _params(0.35, 0.40, 0.0),
    ),
    FinishSpec(
        "clay", "Clay", "Clay", "Clay",
        "Speckled matte clay with fine bump grain and deep contact occlusion.", "core",
        _params(0.86, 0.16, 0.0, subsurface_weight=0.10, subsurface_scale=0.06, ao_factor=0.58, ao_distance=1.35),
        shader_mode="clay",
    ),
    FinishSpec(
        "metallic", "Metallic", "Metallic", "Metallic",
        "Polished metal with a light clear coat.", "core",
        _params(0.18, 0.85, 0.80, coat_weight=0.25, ao_factor=0.20),
    ),
    FinishSpec(
        "glossy", "Glossy", "Glossy", "Glossy",
        "Lacquered surface with a strong clear coat.", "core",
        _params(0.08, 0.90, 0.08, coat_weight=0.70, coat_roughness=0.05, ao_factor=0.10),
    ),
    # ATMOS gallery row
    FinishSpec(
        "atmos_frosted", "Frosted", "ATMOS Frosted", "Frosted Glass",
        "Translucent frosted glass: lifted inner core, deeper colored rim, sharp glassy coat.", "atmos",
        _params(0.22, 0.65, 0.0, coat_weight=0.55, coat_roughness=0.04, ao_factor=0.15, ao_distance=0.9),
        shader_mode="frosted",
    ),
    FinishSpec(
        "atmos_haze", "Haze", "ATMOS Haze", "Atmospheric Haze",
        "Velvety core with a luminous atmospheric Fresnel rim; reads on light and dark backdrops.", "atmos",
        _HAZE,
        shader_mode="haze",
    ),
    FinishSpec(
        "atmos_ink", "Ink", "ATMOS Ink", "Ink Contour",
        "Soft editorial matte with a crisp dark ink silhouette.", "atmos",
        _params(0.80, 0.12, 0.0, ao_factor=0.28, ao_distance=1.0),
        shader_mode="ink",
    ),
    FinishSpec(
        "atmos_signature", "Signature", "ATMOS Signature", "Atmospheric Signature",
        "Brushed alloy on metals + Haze on non-metals and adsorbates.", "atmos",
        _HAZE,
        shader_mode="haze",
        metal="atmos_brushed",
        nonmetal="atmos_haze",
    ),
    # Available to styles, the CLI and per-atom overrides; no gallery sphere
    FinishSpec(
        "atmos_brushed", "Brushed", "ATMOS Brushed", "Brushed Alloy",
        "Micro-brushed anodized alloy with a stretched highlight.", "atmos",
        _params(0.24, 0.70, 0.92, coat_weight=0.18, coat_roughness=0.08, ao_factor=0.35, ao_distance=1.0),
        shader_mode="brushed",
        in_gallery=False,
    ),
    FinishSpec(
        "chalk", "Chalk", "Chalk", "Chalk",
        "Rough matte surface with soft contact occlusion.", "core",
        _params(0.88, 0.12, 0.0, ao_factor=0.35),
        in_gallery=False,
    ),
    FinishSpec(
        "flat", "Flat", "Flat", "Flat",
        "Diagram shading without highlights.", "core",
        _params(1.0, 0.0, 0.0),
        in_gallery=False,
    ),
)

FINISHES: Mapping[str, FinishSpec] = MappingProxyType({s.key: s for s in _SPECS})
FINISH_KEYS: tuple[str, ...] = tuple(FINISHES)
GALLERY_FINISH_KEYS: tuple[str, ...] = tuple(s.key for s in _SPECS if s.in_gallery)

# ``style.v1`` ``$defs.finish_preset`` enum: every registered finish.
SCHEMA_FINISH_PRESETS: frozenset[str] = frozenset(FINISH_KEYS)

# Earlier ATMOS finish names, resolved to the finish that replaced each one.
LEGACY_FINISH_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "atmos_porcelain": "clay",
        "porcelain": "clay",
        "atmospheric_porcelain": "clay",
        "atmos_mist": "atmos_haze",
        "mist": "atmos_haze",
        "atmospheric_mist": "atmos_haze",
        "atmos_satin": "atmos_brushed",
        "satin": "atmos_brushed",
        "atmospheric_satin": "atmos_brushed",
    }
)


def _compact(text: str) -> str:
    return "_".join(str(text).replace("-", " ").replace("_", " ").lower().split())


def _build_aliases() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for spec in _SPECS:
        for alias in (spec.key, _compact(spec.label), _compact(spec.title), _compact(spec.full_name)):
            aliases.setdefault(alias, spec.key)
    for alias, key in LEGACY_FINISH_ALIASES.items():
        aliases.setdefault(alias, key)
    return aliases


_ALIASES: Mapping[str, str] = MappingProxyType(_build_aliases())


def normalize_finish_key(name: Any) -> str:
    """Return the canonical finish key for a key, label, or title (case-insensitive); ``""`` if unknown.

    ``"atmos_haze"``, ``"Haze"``, ``"ATMOS Haze"``, ``"Atmospheric Haze"`` and
    ``"ATMOS Haze (Atmospheric Haze)"`` all map to ``"atmos_haze"``; earlier names
    (``"atmos_porcelain"``, ``"atmos_mist"``, ``"atmos_satin"``) map to their replacements.
    """
    raw = str(name or "")
    if "(" in raw:
        raw = raw.split("(", 1)[0]
    return _ALIASES.get(_compact(raw), "")


def _require_key(finish_key: Any) -> str:
    key = normalize_finish_key(finish_key)
    if not key:
        raise KeyError(f"Unknown finish {finish_key!r}; expected one of {', '.join(FINISH_KEYS)}")
    return key


def resolve_finish_spec(finish_key: Any, *, is_metal: bool | None = None) -> FinishSpec:
    """Spec of a finish; a pairing finish resolves to its metal / non-metal finish when ``is_metal`` is set.

    Raises ``KeyError`` for an unknown finish.
    """
    spec = FINISHES[_require_key(finish_key)]
    if spec.is_pairing and is_metal is not None:
        spec = FINISHES[spec.metal if is_metal else spec.nonmetal]  # type: ignore[index]
    return spec


def finish_params(finish_key: Any, *, is_metal: bool | None = None) -> dict[str, float]:
    """All nine material scalars of a finish; pairing finishes resolve by element class."""
    return dict(resolve_finish_spec(finish_key, is_metal=is_metal).params)


def finish_shader_mode(finish_key: Any, *, is_metal: bool | None = None) -> str:
    """Procedural shader mode of a finish (``""`` for plain Principled BSDF)."""
    return resolve_finish_spec(finish_key, is_metal=is_metal).shader_mode


def shader_mode_id(mode: Any) -> int:
    """Integer id of a shader mode for GL packing; unknown modes fall back to ``0`` (standard)."""
    return SHADER_MODE_IDS.get(str(mode or ""), 0)


def _profile_with_name(finish_key: str) -> dict[str, Any]:
    return {**FINISHES[finish_key].params, "finish": finish_key}


def _normalize_profile_names(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of a ``material_profile`` with finish names canonicalized and unknown names removed."""
    out = dict(profile)
    for name_key in ("preset", "finish"):
        if name_key in out:
            key = normalize_finish_key(out[name_key])
            if key:
                out[name_key] = key
            else:
                out.pop(name_key)
    return out


def apply_finish_to_material_dict(
    mat: Mapping[str, Any] | None,
    finish_key: str,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Return a copy of a ``style['material']`` dict with ``finish_key`` applied.

    Any finish other than ``studio`` stores its name in ``material.finish`` and writes the nine
    scalars to the base and to existing ``metal`` / ``nonmetal`` profiles; a pairing finish replaces
    both profiles with its named metal and non-metal finishes. ``studio`` keeps the style's own
    material unless ``force=True`` (used when reverting a finish back to ``studio``), which drops the
    finish name and resets the scalars. Finish names are canonicalized so the result validates as
    ``style.v1``. Raises ``KeyError`` for an unknown finish.
    """
    key = _require_key(finish_key)
    out: dict[str, Any] = copy.deepcopy(dict(mat)) if isinstance(mat, Mapping) else {}
    spec = FINISHES[key]
    if key != DEFAULT_FINISH or force:
        out.pop("preset", None)
        out.pop("finish", None)
        out.update(spec.params)
        if key != DEFAULT_FINISH:
            out["finish"] = key
        if spec.is_pairing:
            out["metal"] = _profile_with_name(spec.metal)  # type: ignore[arg-type]
            out["nonmetal"] = _profile_with_name(spec.nonmetal)  # type: ignore[arg-type]
        else:
            for sub in ("metal", "nonmetal"):
                if isinstance(out.get(sub), Mapping):
                    out[sub] = dict(spec.params)
    for name_key in ("preset", "finish"):
        if name_key in out:
            norm = normalize_finish_key(out[name_key])
            if norm:
                out[name_key] = norm
            else:
                out.pop(name_key)
    for sub in ("metal", "nonmetal"):
        if isinstance(out.get(sub), Mapping):
            out[sub] = _normalize_profile_names(out[sub])
    return out


def _matches(values: Any, params: Mapping[str, float], tol: float) -> bool:
    if not isinstance(values, Mapping):
        return False
    for k, v in params.items():
        got = values.get(k)
        if isinstance(got, bool) or not isinstance(got, (int, float)) or not (abs(float(got) - v) <= tol):
            return False
    return True


def _explicit_finish_name(mat: Mapping[str, Any]) -> str:
    for name_key in ("finish", "preset"):
        key = normalize_finish_key(mat.get(name_key)) if mat.get(name_key) else ""
        if key:
            return key
    return ""


def identify_finish_from_material(mat: Any, tol: float = MATCH_TOLERANCE) -> str | None:
    """Finish key a ``style['material']`` dict carries, else ``None``.

    An explicit ``finish`` / ``preset`` name wins. Older files without a name are matched by their
    baked scalars (within ``tol``): pairing finishes need matching ``metal`` and ``nonmetal``
    profiles; uniform finishes need any present profile to carry the same values as the base.
    """
    if not isinstance(mat, Mapping):
        return None
    named = _explicit_finish_name(mat)
    if named:
        return named
    for spec in sorted(_SPECS, key=lambda s: not s.is_pairing):
        if not _matches(mat, spec.params, tol):
            continue
        if spec.is_pairing:
            if _matches(mat.get("metal"), FINISHES[spec.metal].params, tol) and _matches(  # type: ignore[index]
                mat.get("nonmetal"), FINISHES[spec.nonmetal].params, tol  # type: ignore[index]
            ):
                return spec.key
            continue
        if all(_matches(mat[sub], spec.params, tol) for sub in ("metal", "nonmetal") if sub in mat):
            return spec.key
    return None


# -- Finish Gallery preview -----------------------------------------------------------------------
# Same lighting model as the OpenGL sphere fragment shader (``gl_viewport._SPHERE_FRAG``).

PREVIEW_BASE_RGB: tuple[float, float, float] = (0.60, 0.66, 0.72)
PREVIEW_METAL_RGB: tuple[float, float, float] = (0.74, 0.62, 0.48)
PREVIEW_NONMETAL_RGB: tuple[float, float, float] = (0.66, 0.30, 0.34)
INK_RGB: tuple[float, float, float] = (0.051, 0.071, 0.110)  # #0D121C


def render_finish_preview(
    finish_key: str,
    size: int,
    light_dir: tuple[float, float, float] = (-0.46, 0.64, 0.61),
    base_rgb: tuple[float, float, float] | None = None,
    dark_backdrop: bool = True,
) -> Any:
    """Analytic shaded sphere as a ``(size, size, 4)`` ``uint8`` RGBA array (premultiplied-free).

    ``light_dir`` is the camera-space key light (right, up, toward viewer). Pairing finishes render
    a split sphere: metal finish on the left half (bronze), non-metal finish on the right (crimson).
    """
    import numpy as np

    spec = FINISHES[_require_key(finish_key)]
    n = max(4, int(size))
    coords = (np.arange(n, dtype=np.float64) + 0.5) / n * 2.0 - 1.0
    x = coords[None, :].repeat(n, axis=0)
    y = -coords[:, None].repeat(n, axis=1)
    r2 = x * x + y * y
    r = np.sqrt(r2)
    nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

    if spec.is_pairing:
        left = x < 0.0
        metal_s = FINISHES[spec.metal]  # type: ignore[index]
        nonmetal_s = FINISHES[spec.nonmetal]  # type: ignore[index]
        params = {k: np.where(left, metal_s.params[k], nonmetal_s.params[k]) for k in MATERIAL_KEYS}
        modes = np.where(left, shader_mode_id(metal_s.shader_mode), shader_mode_id(nonmetal_s.shader_mode))
        base = np.where(left[..., None], np.asarray(PREVIEW_METAL_RGB), np.asarray(PREVIEW_NONMETAL_RGB))
    else:
        params = {k: np.full((n, n), float(spec.params[k])) for k in MATERIAL_KEYS}
        modes = np.full((n, n), shader_mode_id(spec.shader_mode))
        base = np.broadcast_to(np.asarray(base_rgb or PREVIEW_BASE_RGB, dtype=np.float64), (n, n, 3))

    rgb = shade_finish_numpy(
        np.stack([x, y, nz], axis=-1),
        base,
        metallic=params["metallic"],
        roughness=params["roughness"],
        coat_weight=params["coat_weight"],
        coat_roughness=params["coat_roughness"],
        subsurface_weight=params["subsurface_weight"],
        ao_factor=params["ao_factor"],
        light_dir=light_dir,
        dark_backdrop=dark_backdrop,
        shader_mode=modes,
    )
    if spec.is_pairing:
        seam = np.abs(x) <= (1.01 / n)
        rgb = np.where(seam[..., None], rgb * 0.55, rgb)
    aa = 1.5 / n
    alpha = np.clip((1.0 - r) / aa + 0.5, 0.0, 1.0)
    out = np.empty((n, n, 4), dtype=np.uint8)
    out[..., :3] = np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    out[..., 3] = np.clip(alpha * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    return out


def _smoothstep(e0: float, e1: float, x: Any) -> Any:
    import numpy as np

    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _hash13(p: Any) -> Any:
    """Port of the GLSL ``_hash13`` (Dave Hoskins' hash without sine)."""
    import numpy as np

    q = p * 0.1031
    q = q - np.floor(q)
    q = q + np.sum(q * (q[..., ::-1] + 31.32), axis=-1, keepdims=True)
    h = (q[..., 0] + q[..., 1]) * q[..., 2]
    return h - np.floor(h)


def _value_noise(p: Any) -> Any:
    """Port of the GLSL ``_vnoise``: smooth trilinear value noise in ``0..1``."""
    import numpy as np

    i = np.floor(p)
    f = p - i
    u = f * f * (3.0 - 2.0 * f)

    def corner(dx: float, dy: float, dz: float) -> Any:
        return _hash13(i + np.asarray([dx, dy, dz]))

    x00 = corner(0, 0, 0) + (corner(1, 0, 0) - corner(0, 0, 0)) * u[..., 0]
    x10 = corner(0, 1, 0) + (corner(1, 1, 0) - corner(0, 1, 0)) * u[..., 0]
    x01 = corner(0, 0, 1) + (corner(1, 0, 1) - corner(0, 0, 1)) * u[..., 0]
    x11 = corner(0, 1, 1) + (corner(1, 1, 1) - corner(0, 1, 1)) * u[..., 0]
    y0 = x00 + (x10 - x00) * u[..., 1]
    y1 = x01 + (x11 - x01) * u[..., 1]
    return y0 + (y1 - y0) * u[..., 2]


def shade_finish_numpy(
    normals: Any,
    base_rgb: Any,
    *,
    metallic: Any,
    roughness: Any,
    coat_weight: Any,
    coat_roughness: Any,
    subsurface_weight: Any,
    ao_factor: Any,
    light_dir: tuple[float, float, float],
    dark_backdrop: bool = True,
    shader_mode: Any = 0,
) -> Any:
    """NumPy port of the OpenGL sphere lighting (view vector ``(0, 0, 1)``); returns RGB in 0..1.

    ``shader_mode`` takes the integer ids of :data:`SHADER_MODES` (scalar or per-pixel array).
    """
    import numpy as np

    N = np.asarray(normals, dtype=np.float64)
    base = np.asarray(base_rgb, dtype=np.float64)
    nz = np.clip(N[..., 2], 0.0, 1.0)
    lk = np.asarray(light_dir, dtype=np.float64)
    lk = lk / max(1e-9, float(np.linalg.norm(lk)))
    lf = np.asarray([-lk[0] * 0.85, -lk[1] * 0.45, max(0.35, lk[2])])
    lf = lf / float(np.linalg.norm(lf))
    v = np.asarray([0.0, 0.0, 1.0])

    metal = np.clip(metallic, 0.0, 1.0)
    rough = np.clip(roughness, 0.06, 1.0)
    coat_w = np.clip(coat_weight, 0.0, 1.0)
    coat_r = np.clip(coat_roughness, 0.03, 1.0)
    sss_w = np.clip(subsurface_weight, 0.0, 1.0)
    ao_f = np.clip(ao_factor, 0.0, 1.0)
    flat = _smoothstep(0.95, 1.0, rough)

    ndl_key = N @ lk
    ndl_fill = N @ lf
    wrap = 0.5 * sss_w
    diff_key = np.clip((ndl_key + wrap) / (1.0 + wrap), 0.0, 1.0)
    diff_fill = np.clip((ndl_fill + wrap) / (1.0 + wrap), 0.0, 1.0)

    h_key = (lk + v) / max(1e-9, float(np.linalg.norm(lk + v)))
    h_fill = (lf + v) / max(1e-9, float(np.linalg.norm(lf + v)))
    nh_key = np.maximum(N @ h_key, 0.0)
    nh_fill = np.maximum(N @ h_fill, 0.0)
    spec_pow = 96.0 + (12.0 - 96.0) * rough * rough
    spec_scale = (1.0 - flat) * (0.68 + (0.05 - 0.68) * _smoothstep(0.06, 0.88, rough))
    spec_key = nh_key ** spec_pow * spec_scale
    spec_fill = nh_fill ** (spec_pow * 0.45) * 0.24 * spec_scale

    edge = 1.0 - nz
    f_coat = 0.04 + 0.96 * (edge ** 5 + (edge * edge - edge ** 5) * coat_r)
    coat_pow = np.clip(2.0 / (coat_r * coat_r) - 2.0, 2.0, 1024.0)
    coat_norm = (coat_pow + 8.0) / (8.0 * math.pi)
    coat_spec = coat_w * 0.04 * coat_norm * (
        nh_key ** coat_pow * np.maximum(ndl_key, 0.0) + 0.24 * nh_fill ** coat_pow * np.maximum(ndl_fill, 0.0)
    )

    hemi_ao = 0.72 + 0.28 * _smoothstep(-0.3, 0.95, nz)
    contact = 1.0 - ao_f * 0.6 * (1.0 - _smoothstep(0.0, 0.8, nz))
    diff_scale = 1.0 - 0.56 * metal * 0.85
    shaded = base * ((0.28 * contact + 0.64 * diff_key + 0.22 * diff_fill) * hemi_ao * diff_scale)[..., None]
    flat_col = base * (0.76 + 0.24 * diff_key)[..., None]
    diffuse = shaded + (flat_col - shaded) * flat[..., None]
    spec_tint = 1.0 + (base - 1.0) * (metal * 0.78)[..., None]
    lit = (diffuse + spec_tint * (spec_key + spec_fill)[..., None]) * (1.0 - coat_w * f_coat)[..., None]
    lit = lit + coat_spec[..., None]

    env = base * 0.45 if dark_backdrop else np.broadcast_to(np.asarray([0.16, 0.20, 0.26]), base.shape)
    base_rim = (
        edge ** 3 * 0.35 * (1.0 - flat)
        * (1.0 - 0.8 * _smoothstep(0.5, 0.9, rough))
        * (1.0 + 0.45 * (1.0 - _smoothstep(0.06, 0.15, rough)))
    )
    haze = coat_w * (f_coat - 0.04) * 0.9
    lit = lit + env * base_rim[..., None] + np.asarray([0.70, 0.74, 0.80]) * haze[..., None]

    mode = np.broadcast_to(np.asarray(shader_mode, dtype=np.int64), nz.shape)
    if np.any(mode > 0):
        lit = _apply_shader_modes(
            lit, mode, N, base, nz=nz, ndl_key=ndl_key, diff_key=diff_key, diff_fill=diff_fill,
            h_key=h_key, spec_key=spec_key, spec_fill=spec_fill, coat_spec=coat_spec, haze=haze,
            hemi_ao=hemi_ao, contact=contact, ao_f=ao_f, env=env, base_rim=base_rim,
            dark_backdrop=bool(dark_backdrop),
        )
    return np.clip(lit, 0.0, 1.0)


def _apply_shader_modes(
    lit: Any,
    mode: Any,
    N: Any,
    base: Any,
    *,
    nz: Any,
    ndl_key: Any,
    diff_key: Any,
    diff_fill: Any,
    h_key: Any,
    spec_key: Any,
    spec_fill: Any,
    coat_spec: Any,
    haze: Any,
    hemi_ao: Any,
    contact: Any,
    ao_f: Any,
    env: Any,
    base_rim: Any,
    dark_backdrop: bool = True,
) -> Any:
    """Per-mode shading; mirrors the ``shaderMode`` branches of ``gl_viewport._SPHERE_FRAG``."""
    import numpy as np

    def col(a: Any) -> Any:
        return np.asarray(a)[..., None]

    out = np.array(lit, dtype=np.float64, copy=True)
    facing = np.clip(nz, 0.0, 1.0)

    m = mode == SHADER_MODE_IDS["clay"]
    if np.any(m):
        g = _value_noise(N * 9.0) * 0.65 + _value_noise(N * 23.0) * 0.35
        albedo = base * col(0.84 + 0.24 * g)
        crevice = 1.0 - ao_f * 0.95 * (1.0 - _smoothstep(0.0, 0.85, nz))
        d_key = np.clip(diff_key + (g - 0.5) * 0.10, 0.0, 1.0)
        clay = albedo * col((0.26 * crevice + 0.66 * d_key + 0.18 * diff_fill) * hemi_ao * crevice) + col(spec_key * 0.35)
        out = np.where(m[..., None], clay, out)

    m = mode == SHADER_MODE_IDS["frosted"]
    if np.any(m):
        fac = 1.0 - facing ** 0.70
        core = np.minimum(base * 1.18 + 0.08, 1.0)
        body = core + (base * 0.62 - core) * col(fac)
        glow = (1.0 - fac) * (0.30 + 0.25 * _smoothstep(-0.4, 0.6, -ndl_key))
        frosted = (
            body * col(0.50 + 0.30 * diff_key + 0.12 * diff_fill)
            + core * col(glow * 0.35)
            + col(coat_spec * 1.4 + spec_key * 0.6)
            + np.asarray([0.70, 0.74, 0.80]) * col(haze)
        )
        out = np.where(m[..., None], frosted, out)

    m = mode == SHADER_MODE_IDS["haze"]
    if np.any(m):
        fac = (1.0 - facing ** 0.88) ** 2.2
        core = base * 0.82
        if dark_backdrop:
            rim = base * 0.35 + 0.65
            albedo = (core + (rim - core) * col(fac)) * col(contact)
            hz = albedo * col((0.30 + 0.60 * diff_key + 0.20 * diff_fill) * hemi_ao) + rim * col(fac * 0.42)
        else:
            # Light/white/transparent backdrop: attenuate bright Fresnel lift so silhouette edge stays crisp
            rim = base * 0.46 + 0.14
            edge_shade = 1.0 - 0.32 * fac
            albedo = (core + (rim - core) * col(fac * 0.72)) * col(contact * edge_shade)
            hz = albedo * col((0.30 + 0.60 * diff_key + 0.20 * diff_fill) * hemi_ao) + rim * col(fac * 0.08)
        out = np.where(m[..., None], hz, out)

    m = mode == SHADER_MODE_IDS["ink"]
    if np.any(m):
        albedo = np.minimum(base * 1.10 + 0.06, 1.0)
        fac = 1.0 - facing ** 0.88
        matte = albedo * col(0.42 * contact + 0.52 * diff_key + 0.14 * diff_fill)
        t = col(_smoothstep(0.56, 0.66, fac))
        ink = matte + (np.asarray(INK_RGB) - matte) * t
        out = np.where(m[..., None], ink, out)

    m = mode == SHADER_MODE_IDS["brushed"]
    if np.any(m):
        fac = 1.0 - facing ** 0.60
        grain = _value_noise(N * np.asarray([4.5, 48.0, 4.5]))
        tint = (base + (base * 0.65 + 0.35 - base) * col(fac)) * col(0.94 + 0.10 * grain)
        up = np.asarray([0.0, 1.0, 0.0])
        t_vec = np.cross(np.broadcast_to(up, N.shape), N) + np.asarray([1e-4, 0.0, 0.0])
        t_vec = t_vec / np.maximum(np.linalg.norm(t_vec, axis=-1, keepdims=True), 1e-9)
        b_vec = np.cross(N, t_vec)
        hn = np.maximum(N @ h_key, 0.05)
        ht = (t_vec @ h_key) / 0.42
        hb = (b_vec @ h_key) / 0.09
        aniso = np.exp(-(ht * ht + hb * hb) / (hn * hn)) * np.maximum(ndl_key, 0.0)
        spec_tint = 1.0 + (tint - 1.0) * 0.78
        brushed = (
            tint * col((0.18 * contact + 0.30 * diff_key + 0.10 * diff_fill) * hemi_ao)
            + spec_tint * col(aniso * 0.95 + spec_fill)
            + col(coat_spec)
            + env * col(base_rim)
        )
        out = np.where(m[..., None], brushed, out)
    return out
