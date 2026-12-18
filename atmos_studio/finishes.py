"""Surface finish registry shared by Cycles styles, the OpenGL viewport, and the Finish Gallery.

Every finish bakes into the nine scalar ``style.v1`` material keys, plus ``metal`` / ``nonmetal``
profiles for pairing finishes, so exported styles always validate against the frozen schema.

Pure stdlib so Blender's embedded Python can load it next to ``elements.py``; NumPy is imported
lazily and only by :func:`render_finish_preview`.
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

# Closed ``$defs.finish_preset`` enum of ``style.v1``; other finishes must be baked to scalars.
SCHEMA_FINISH_PRESETS: frozenset[str] = frozenset({"studio", "chalk", "flat", "metallic", "glossy"})

DEFAULT_FINISH = "studio"
MATCH_TOLERANCE = 1e-3


@dataclass(frozen=True)
class FinishSpec:
    """One named surface finish.

    ``params`` holds all nine material scalars. A pairing finish (``metal`` and ``nonmetal`` set)
    assigns another finish to each element class; its ``params`` are the non-metal fallback.
    """

    key: str
    label: str
    title: str
    full_name: str
    description: str
    group: str
    params: Mapping[str, float]
    metal: str | None = None
    nonmetal: str | None = None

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


_PORCELAIN = _params(0.45, 0.35, 0.0, subsurface_weight=0.15, coat_weight=0.55, coat_roughness=0.04, ao_factor=0.25)

_SPECS: tuple[FinishSpec, ...] = (
    FinishSpec(
        "studio", "Studio", "Studio", "Studio",
        "Balanced dielectric; keeps the style's own material.", "classic",
        _params(0.35, 0.40, 0.0),
    ),
    FinishSpec(
        "chalk", "Chalk", "Chalk", "Chalk",
        "Rough matte surface with soft contact occlusion.", "classic",
        _params(0.88, 0.12, 0.0, ao_factor=0.35),
    ),
    FinishSpec(
        "flat", "Flat", "Flat", "Flat",
        "Diagram shading without highlights.", "classic",
        _params(1.0, 0.0, 0.0),
    ),
    FinishSpec(
        "metallic", "Metallic", "Metallic", "Metallic",
        "Polished metal with a light clear coat.", "classic",
        _params(0.18, 0.85, 0.80, coat_weight=0.25, ao_factor=0.20),
    ),
    FinishSpec(
        "glossy", "Glossy", "Glossy", "Glossy",
        "Lacquered surface with a strong clear coat.", "classic",
        _params(0.08, 0.90, 0.08, coat_weight=0.70, coat_roughness=0.05, ao_factor=0.10),
    ),
    FinishSpec(
        "atmos_porcelain", "Porcelain", "ATMOS Porcelain", "Atmospheric Porcelain",
        "Soft ceramic base under a sharp clear glaze, shallow subsurface, crisp contact occlusion.", "atmos",
        _PORCELAIN,
    ),
    FinishSpec(
        "atmos_mist", "Mist", "ATMOS Mist", "Atmospheric Mist",
        "Frosted rough coat with a milky Fresnel edge and no subsurface.", "atmos",
        _params(0.75, 0.15, 0.0, coat_weight=0.45, coat_roughness=0.55, ao_factor=0.10, ao_distance=1.2),
    ),
    FinishSpec(
        "atmos_satin", "Satin", "ATMOS Satin", "Atmospheric Satin",
        "Brushed alloy with readable mid-tone curvature and no mirror blowout.", "atmos",
        _params(0.32, 0.50, 0.85, ao_factor=0.25),
    ),
    FinishSpec(
        "atmos_signature", "Signature", "ATMOS Signature", "Atmospheric Signature",
        "Satin metal + Porcelain nonmetal.", "atmos",
        _PORCELAIN,
        metal="atmos_satin",
        nonmetal="atmos_porcelain",
    ),
)

# Ordered registry; classic finishes keep their historical indices 0..4 ("studio" first).
FINISHES: Mapping[str, FinishSpec] = MappingProxyType({s.key: s for s in _SPECS})
FINISH_KEYS: tuple[str, ...] = tuple(FINISHES)


def _compact(text: str) -> str:
    return "_".join(str(text).replace("-", " ").replace("_", " ").lower().split())


def _build_aliases() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for spec in _SPECS:
        label = _compact(spec.label)
        for alias in (spec.key, label, _compact(spec.title), _compact(spec.full_name)):
            aliases.setdefault(alias, spec.key)
    return aliases


_ALIASES: Mapping[str, str] = MappingProxyType(_build_aliases())


def normalize_finish_key(name: Any) -> str:
    """Return the canonical finish key for a key, label, or title (case-insensitive); ``""`` if unknown.

    ``"atmos_porcelain"``, ``"Porcelain"``, ``"ATMOS Porcelain"``, ``"Atmospheric Porcelain"`` and
    ``"ATMOS Porcelain (Atmospheric Porcelain)"`` all map to ``"atmos_porcelain"``.
    """
    raw = str(name or "")
    if "(" in raw:
        raw = raw.split("(", 1)[0]
    return _ALIASES.get(_compact(raw), "")


def finish_params(finish_key: str, *, is_metal: bool | None = None) -> dict[str, float]:
    """All nine material scalars of a finish; pairing finishes resolve by element class.

    Raises ``KeyError`` for an unknown finish.
    """
    key = normalize_finish_key(finish_key)
    if not key:
        raise KeyError(f"Unknown finish {finish_key!r}; expected one of {', '.join(FINISH_KEYS)}")
    spec = FINISHES[key]
    if spec.is_pairing and is_metal is not None:
        spec = FINISHES[spec.metal if is_metal else spec.nonmetal]  # type: ignore[index]
    return dict(spec.params)


def _clean_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Copy of a ``material_profile`` with any finish name outside the schema enum removed."""
    out = dict(profile)
    for name_key in ("preset", "finish"):
        if name_key in out and out[name_key] not in SCHEMA_FINISH_PRESETS:
            out.pop(name_key)
    return out


def apply_finish_to_material_dict(
    mat: Mapping[str, Any] | None,
    finish_key: str,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Return a copy of a ``style['material']`` dict with ``finish_key`` baked in.

    ``studio`` keeps the style's own material unless ``force=True`` (used when reverting a baked
    finish back to ``studio``). Any other finish writes the nine scalars to the base and to
    existing ``metal`` / ``nonmetal`` profiles; a pairing finish replaces both profiles with its
    metal and non-metal finishes. Finish names the schema does not allow are dropped, so the
    result always validates as ``style.v1``. Raises ``KeyError`` for an unknown finish.
    """
    key = normalize_finish_key(finish_key)
    if not key:
        raise KeyError(f"Unknown finish {finish_key!r}; expected one of {', '.join(FINISH_KEYS)}")
    out: dict[str, Any] = copy.deepcopy(dict(mat)) if isinstance(mat, Mapping) else {}
    out.pop("preset", None)
    out.pop("finish", None)
    spec = FINISHES[key]
    if key != DEFAULT_FINISH or force:
        out.update(spec.params)
        if spec.is_pairing:
            out["metal"] = dict(FINISHES[spec.metal].params)  # type: ignore[index]
            out["nonmetal"] = dict(FINISHES[spec.nonmetal].params)  # type: ignore[index]
        else:
            for sub in ("metal", "nonmetal"):
                if isinstance(out.get(sub), Mapping):
                    out[sub] = dict(spec.params)
    for sub in ("metal", "nonmetal"):
        if isinstance(out.get(sub), Mapping):
            out[sub] = _clean_profile(out[sub])
    return out


def _matches(values: Any, params: Mapping[str, float], tol: float) -> bool:
    if not isinstance(values, Mapping):
        return False
    for k, v in params.items():
        got = values.get(k)
        if isinstance(got, bool) or not isinstance(got, (int, float)) or not (abs(float(got) - v) <= tol):
            return False
    return True


def identify_finish_from_material(mat: Any, tol: float = MATCH_TOLERANCE) -> str | None:
    """Finish key whose baked values ``mat`` carries (within ``tol``), else ``None``.

    Pairing finishes need matching ``metal`` and ``nonmetal`` profiles; uniform finishes need any
    present profile to carry the same values as the base.
    """
    if not isinstance(mat, Mapping):
        return None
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
PREVIEW_METAL_RGB: tuple[float, float, float] = (0.74, 0.66, 0.55)
PREVIEW_CERAMIC_RGB: tuple[float, float, float] = (0.82, 0.86, 0.90)


def render_finish_preview(
    finish_key: str,
    size: int,
    light_dir: tuple[float, float, float] = (-0.46, 0.64, 0.61),
    base_rgb: tuple[float, float, float] | None = None,
    dark_backdrop: bool = True,
) -> Any:
    """Analytic shaded sphere as a ``(size, size, 4)`` ``uint8`` RGBA array (premultiplied-free).

    ``light_dir`` is the camera-space key light (right, up, toward viewer). Pairing finishes render
    a split sphere: metal finish on the left half, non-metal finish on the right half.
    """
    import numpy as np

    key = normalize_finish_key(finish_key)
    if not key:
        raise KeyError(f"Unknown finish {finish_key!r}")
    spec = FINISHES[key]
    n = max(4, int(size))
    coords = (np.arange(n, dtype=np.float64) + 0.5) / n * 2.0 - 1.0
    x = coords[None, :].repeat(n, axis=0)
    y = -coords[:, None].repeat(n, axis=1)
    r2 = x * x + y * y
    r = np.sqrt(r2)
    nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

    if spec.is_pairing:
        left = x < 0.0
        metal_p = FINISHES[spec.metal].params  # type: ignore[index]
        ceramic_p = FINISHES[spec.nonmetal].params  # type: ignore[index]
        params = {k: np.where(left, metal_p[k], ceramic_p[k]) for k in MATERIAL_KEYS}
        base = np.where(left[..., None], np.asarray(PREVIEW_METAL_RGB), np.asarray(PREVIEW_CERAMIC_RGB))
    else:
        params = {k: np.full((n, n), float(spec.params[k])) for k in MATERIAL_KEYS}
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
) -> Any:
    """NumPy port of the OpenGL sphere lighting (view vector ``(0, 0, 1)``); returns linear RGB in 0..1+."""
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
    spec = nh_key ** spec_pow * spec_scale + nh_fill ** (spec_pow * 0.45) * 0.24 * spec_scale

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
    lit = (diffuse + spec_tint * spec[..., None]) * (1.0 - coat_w * f_coat)[..., None]
    lit = lit + coat_spec[..., None]

    env = base * 0.45 if dark_backdrop else np.broadcast_to(np.asarray([0.16, 0.20, 0.26]), base.shape)
    base_rim = (
        edge ** 3 * 0.35 * (1.0 - flat)
        * (1.0 - 0.8 * _smoothstep(0.5, 0.9, rough))
        * (1.0 + 0.45 * (1.0 - _smoothstep(0.06, 0.15, rough)))
    )
    haze = coat_w * (f_coat - 0.04) * 0.9
    lit = lit + env * base_rim[..., None] + np.asarray([0.70, 0.74, 0.80]) * haze[..., None]
    return np.clip(lit, 0.0, 1.0)
