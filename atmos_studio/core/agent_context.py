"""Studio Agent 2.0 context compression: cache-stable prefix, diff-only scene state, vision gating.

Pure standard-library module (no Qt, ASE, NumPy, PIL or Blender at import time) so it can be
loaded and unit-tested in isolation from the GUI.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

# Kept byte-identical across turns and structures: it must stay the first block of every
# compact prompt so provider-side prompt caching (Anthropic / OpenAI / Gemini) can reuse it.
STUDIO_AGENT_STATIC_PREFIX = """You are the ATMOS Studio Agent. Output ONE JSON object, nothing else:
{"reply":"<short, in the user's language>","actions":[...]}

RULES
- Minimal-diff: change ONLY what was asked; never touch backdrop/save_bg, DoF, bonds, materials, lighting or camera, nor add distance/angle annotations, unless asked or in USER RESEARCH PROFILE.
- STATE = non-defaults only; absent = factory default (atom_style="Van der Waals", backdrop="Dark", save_bg="Transparent", bonds="style", show_cell=true, show_axes=true, camera.preset="iso").
- Atom indices are 0-based (El[i]); read them from STATE, never invent IDs.
- "selected"/"these" atoms -> use_selected:true. Ambiguous -> propose_choices.
- Put all structure edits in ONE edit_structure (user accepts a preview).

ACTIONS (fields optional)
select_atoms{mode:all|clear|invert|elements|sites|indices|query,query:"elem=Mn & cn<6",elements,sites,indices}
set_display{atom_style:"Van der Waals"|"Ball and Stick"|"Licorice",indices|use_selected,scale,bonds:none|style|table|auto,palette,show_cell|show_axes|show_polyhedra|show_labels|show_legend:bool,slice_mode,vectors:none|forces|magmoms,backdrop}
set_element_colors{colors:{El:"#RRGGBB"},color+use_selected|indices,reset}
set_material{finish:studio|metallic|glossy|clay|chalk|flat|atmos_signature,elements|use_selected}
set_polyhedra{enabled,centers,ligands,color,alpha}
set_bonds_style{mode,color_mode,color,radius,cutoffs:{"A-B":d}}
set_opacity{opacity:0-1,fade_selected,fade_unselected,show_selection_outline}
set_light_source{elements|use_selected,power,halo,clear}
set_dof{enabled,focus_selected,blur}
set_camera{preset:iso|side-oblique|a|b|c,orbit_deg:[yaw,pitch],zoom,fit,replicate}
align_view{uvw:[u,v,w]}|{hkl:[h,k,l]}
set_lattice_planes{planes:[{hkl,offset,color,alpha}],replace(false=append),clear}
set_annotations{items:[{kind:distance|angle|tilt|caption,indices,text}],clear}
set_isosurface{enabled,isovalue,dual,alpha}
set_lighting{sun_energy,fill_energy,rim_energy}
set_render_settings{resolution:nature_1col|acs_2col|...,samples}
edit_structure{ops:[{kind,params}]}: delete_atoms{indices} substitute_element{indices,element} add_atom{element,position} translate_atoms{indices,delta} rotate_atoms{indices,axis,angle_deg} set_fixed_atoms{indices,fixed} add_vacuum{axis,vacuum} make_supercell{reps} cleave_surface{hkl,layers,vacuum} transform_cell{mode} place_fragment{fragment,position} graft_fragment|adsorb_fragment{fragment} set_distance|set_angle|set_dihedral{indices,target} declash|cap_hydrogens{indices}
propose_choices{question,options:[{label,detail,recommended,prompt}]} director_done{summary} update_profile{research_topic,target_journal} compose_panels{source,n_panels,grid} step_trajectory{frame} load_sample{sample:cu_bulk|li2mno3_specimen|co_pt111_chgdiff|co_pt111_mlip_forces|con4_sac|neb_diffusion} undo redo

Domain Publication Recipes (figures only): charge density->dual isosurface; slab+adsorbate->VdW slab, Ball and Stick adsorbate, side-oblique; forces->vectors forces, vector_colormap teal_burgundy."""

_OUTPUT_REMINDER = "Reply with the JSON object only."

# Factory defaults of the Studio controls (mirrors ``reset_scene`` / widget construction).
_DISPLAY_DEFAULTS: dict[str, Any] = {
    "style": "default",
    "atom_style": "Van der Waals",
    "texture": "Studio",
    "palette": "jmol",
    "scale": 1.0,
    "bonds": "style",
    "bond_color": "style",
    "show_atoms": True,
    "show_cell": True,
    "show_axes": True,
    "show_cell_vectors": False,
    "show_polyhedra": False,
    "poly_alpha_pct": 36,
    "show_scale_bar": True,
    "show_hbonds": False,
    "show_labels": False,
    "show_legend": False,
    "z_depth_fade": False,
    "slice_mode": "none",
    "slice_depth_pct": 100,
    "z_colormap": "none",
    "color_by": {"column": "none", "cmap": "cividis", "scope": "all", "global_range": True, "vmin": "", "vmax": ""},
    "depth_fog": False,
    "vectors": "none",
    "vector_scale": 1.0,
    "vector_normalization": "median",
    "vector_anchor": "tail",
    "vector_colormap": "none",
    "vector_color": "auto",
    "vector_min_norm": 0.001,
    "vector_max_len": 3.5,
    "vector_shaft_radius": "auto",
    "vector_head_radius": "auto",
    "vector_head_fraction": 0.28,
    "backdrop": "Dark",
    "save_bg": "Transparent",
}
_CAMERA_DEFAULTS: dict[str, Any] = {"preset": "iso", "crop_z": "none", "camera_type": "ORTHO", "bookmarks": [], "wrap": True}
# ortho_scale tracks every scroll of the live viewport; zoom actions are relative, so it is not agent state.
_CAMERA_TRANSIENT_KEYS = frozenset({"ortho_scale"})
_RENDER_DEFAULTS: dict[str, Any] = {"resolution": [1400, 1400], "samples": 64}
# Sections whose parameters are inert until their gate field is truthy; omitted entirely otherwise.
_GATED_SECTION_DEFAULTS: dict[str, tuple[str, dict[str, Any]]] = {
    "dof": ("enabled", {"focus_offset": 0.0, "blur_pct": 50, "focus_atoms": []}),
    "light_sources": ("indices", {"power": 1.0, "halo": 1.0, "color": "auto"}),
    "isosurfaces": (
        "enabled",
        {
            "dual": False,
            "style": "translucent",
            "stride": 1,
            "transparent_shadow": True,
            "two_sided": True,
            "source": "total",
            "normalize_volume": False,
        },
    ),
}
_DIFFED_SECTIONS: dict[str, dict[str, Any]] = {"camera": _CAMERA_DEFAULTS, "render": _RENDER_DEFAULTS}
_PROFILE_KEY = "research_profile_block"
_ATOM_LABEL_TAIL_RE = re.compile(r"\d+$")


def _is_empty(value: Any) -> bool:
    return value is None or value is False or (isinstance(value, (str, list, tuple, dict, set)) and len(value) == 0)


def _is_seq(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            sv = _sanitize_json_value(v)
            if sv is not None or v is None:
                out[str(k)] = sv
        return out
    if _is_seq(value):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, set):
        return [_sanitize_json_value(v) for v in sorted(value, key=str)]
    return value


def _equals_default(value: Any, default: Any) -> bool:
    if isinstance(value, bool) or isinstance(default, bool):
        return isinstance(value, bool) and isinstance(default, bool) and value == default
    if isinstance(value, (int, float)) and isinstance(default, (int, float)):
        fv, fd = float(value), float(default)
        return math.isfinite(fv) and math.isfinite(fd) and math.isclose(fv, fd, rel_tol=0.0, abs_tol=1e-9)
    if isinstance(value, str) and isinstance(default, str):
        return value.strip().casefold() == default.strip().casefold()
    if _is_seq(value) and _is_seq(default):
        return len(value) == len(default) and all(_equals_default(v, d) for v, d in zip(value, default))
    return value == default


def _diff_against(section: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only entries that differ from ``defaults``; nested dicts are diffed recursively."""
    out: dict[str, Any] = {}
    for key, value in section.items():
        if key not in defaults:
            if not _is_empty(value):
                out[key] = value
            continue
        default = defaults[key]
        if isinstance(value, Mapping) and isinstance(default, Mapping):
            sub = _diff_against(value, default)
            if sub:
                out[key] = sub
        elif not _equals_default(value, default):
            out[key] = value
    return out


def _compact_display(display: Mapping[str, Any]) -> dict[str, Any]:
    disp = dict(display)
    vec_val = disp.get("vectors")
    if vec_val is None or str(vec_val).strip().lower() in ("", "none"):
        disp.pop("vectors", None)
        for key in [k for k in disp if k.startswith("vector_")]:
            del disp[key]
    slice_val = disp.get("slice_mode")
    if slice_val is None or str(slice_val).strip().lower() in ("", "none"):
        disp.pop("slice_mode", None)
        disp.pop("slice_depth_pct", None)
    if not disp.get("show_polyhedra"):
        disp.pop("poly_alpha_pct", None)
    if str(disp.get("bonds", "style") or "style").strip().lower() == "none":
        disp.pop("bond_color", None)
    color_by = disp.get("color_by")
    if color_by is None or (
        isinstance(color_by, Mapping) and str(color_by.get("column") or "none").strip().lower() in ("", "none")
    ):
        disp.pop("color_by", None)
    return _diff_against(disp, _DISPLAY_DEFAULTS)


def _atom_ref(label: Any, idx: Any) -> str:
    element = _ATOM_LABEL_TAIL_RE.sub("", str(label or "")) or "?"
    return f"{element}[{idx}]"


def _compact_geometry(geometry: Mapping[str, Any]) -> dict[str, Any]:
    """Replace 1-based atom labels with explicit 0-based ``El[i]`` refs and short keys."""
    out: dict[str, Any] = {}
    for key, value in geometry.items():
        if key == "nearest_adsorbate_substrate_contacts" and _is_seq(value):
            contacts = []
            for c in value:
                if not isinstance(c, Mapping):
                    continue
                a_idx, s_idx = c.get("adsorbate_idx"), c.get("substrate_idx")
                if a_idx is None or s_idx is None:
                    continue
                contacts.append({
                    "pair": f"{_atom_ref(c.get('adsorbate'), a_idx)}-{_atom_ref(c.get('substrate'), s_idx)}",
                    "d": c.get("distance_A"),
                })
            if contacts:
                out["ads_sub_contacts"] = contacts
        elif key == "adsorbate_internal_bonds" and _is_seq(value):
            bonds = []
            for b in value:
                if not isinstance(b, Mapping):
                    continue
                labels = str(b.get("pair", "")).split("-")
                raw_idx = b.get("indices")
                idx = list(raw_idx) if _is_seq(raw_idx) else []
                if len(labels) == 2 and len(idx) == 2:
                    pair = f"{_atom_ref(labels[0], idx[0])}-{_atom_ref(labels[1], idx[1])}"
                else:
                    pair = str(b.get("pair", ""))
                bonds.append({"pair": pair, "d": b.get("distance_A"), "tilt_z": b.get("tilt_from_z_deg")})
            if bonds:
                out["ads_bonds"] = bonds
        elif key in ("edit_journal", "pipeline", "layers", "disabled_layers"):
            if _is_seq(value) and len(value) > 0:
                out[key] = list(value)
        elif key == "layer_workspace":
            if isinstance(value, Mapping) and value.get("layers"):
                out[key] = dict(value)
        elif not _is_empty(value):
            out[key] = value
    return out


def _compact_semantics(semantics: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    system_class = str(semantics.get("system_class") or "").strip()
    raw_findings = semantics.get("findings")
    if isinstance(raw_findings, str):
        findings = [raw_findings.strip()] if raw_findings.strip() else []
    elif _is_seq(raw_findings):
        findings = [str(f).strip() for f in raw_findings if str(f).strip()]
    else:
        findings = []
    if system_class:
        out["system_class"] = system_class
    summary = semantics.get("summary")
    if isinstance(summary, Mapping):
        tokens = {
            k: v
            for k, v in summary.items()
            if not _is_empty(v)
            and not (k == "sys_class" and str(v) == system_class)
            and not (k == "top_finding" and str(v).strip() in findings)
        }
        if tokens:
            out["summary"] = tokens
    elif not _is_empty(summary):
        out["summary"] = summary
    if findings:
        out["findings"] = findings
    for key, value in semantics.items():
        if key not in ("system_class", "summary", "findings") and not _is_empty(value):
            out[key] = value
    return out


_STRUCTURED_SECTION_KEYS = frozenset({"display", "geometry", "semantics", *_GATED_SECTION_DEFAULTS, *_DIFFED_SECTIONS})


def compact_scene_state(scene_context: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a diff-only copy of ``build_ai_scene_summary()`` for the Studio Agent prompt.

    Identity facts (atom/element counts, sites, selection, geometry, semantics, symmetry,
    planes, volumetric data, annotations) are kept whenever non-empty. ``display``, ``camera``
    and ``render`` keep only fields that differ from the Studio factory defaults; ``dof``,
    ``light_sources`` and ``isosurfaces`` are dropped entirely while switched off, because their
    parameters have no effect then. The research profile block is removed (it has its own
    prompt section). Unknown keys pass through when non-empty, so new state is never lost.
    """
    if not isinstance(scene_context, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key, value in scene_context.items():
        if key == _PROFILE_KEY:
            continue
        if key == "loaded":
            if value is False:
                out[key] = False
        elif key == "atom_count":
            out[key] = value
        elif key == "selected_atoms":
            if isinstance(value, Mapping):
                raw_cnt = value.get("count")
                raw_idx = value.get("indices")
                idx_list = list(raw_idx) if _is_seq(raw_idx) else []
                try:
                    cnt = int(raw_cnt) if raw_cnt is not None else len(idx_list)
                except (TypeError, ValueError):
                    cnt = len(idx_list)
                if cnt > 0:
                    entry = dict(value)
                    entry["count"] = cnt
                    out[key] = entry
        elif key in _STRUCTURED_SECTION_KEYS:
            if not isinstance(value, Mapping):
                continue
            if key == "display":
                sub = _compact_display(value)
            elif key == "geometry":
                sub = _compact_geometry(value)
            elif key == "semantics":
                sub = _compact_semantics(value)
            elif key in _GATED_SECTION_DEFAULTS:
                gate, defaults = _GATED_SECTION_DEFAULTS[key]
                sub = (
                    {gate: value[gate], **_diff_against({k: v for k, v in value.items() if k != gate}, defaults)}
                    if not _is_empty(value.get(gate))
                    else {}
                )
            else:
                live = {k: v for k, v in value.items() if not (key == "camera" and k in _CAMERA_TRANSIENT_KEYS)}
                sub = _diff_against(live, _DIFFED_SECTIONS[key])
            if sub:
                out[key] = sub
        elif key in ("edit_journal", "pipeline", "layers", "disabled_layers"):
            if _is_seq(value) and len(value) > 0:
                out[key] = list(value)
        elif key == "layer_workspace":
            if isinstance(value, Mapping) and value.get("layers"):
                out[key] = dict(value)
        elif not _is_empty(value):
            out[key] = value
    return _sanitize_json_value(out)


VISION_MODES = ("auto", "always", "off")

_VISUAL_CUES_KO = (
    "어때",
    "어떻게 보",
    "예쁘",
    "예뻐",
    "이쁘",
    "이뻐",
    "깔끔",
    "보기 좋",
    "보기좋",
    "세련",
    "고급스럽",
    "고급스러",
    "다듬",
    "구도",
    "가려",
    "가림",
    "겹쳐",
    "잘 보이",
    "잘 보여",
    "안 보이",
    "안보이",
    "안 보여",
    "안보여",
    "어색",
    "논문",
    "저널",
    "출판",
    "피규어",
    "피겨",
    "미적",
    "심미",
    "느낌",
    "분위기",
    "퀄리티",
    "렌더 품질",
    "레퍼런스",
    "참고 이미지",
    "스타일 맞",
    "스타일 따라",
    "평가해",
    "비평",
    "화면 확인",
    "뷰 확인",
    "결과 확인",
)
_VISUAL_CUES_KO_RE = re.compile(r"그림(?!자)")
_VISUAL_CUES_EN_RE = re.compile(
    r"\b(?:figures?|publication|publish|journal|paper|framing|frame it|composition|occlu\w*|overlap\w*|"
    r"looks?\s+(?:good|better|nice|nicer|off|cluttered|busy|weird)|looks like|how does it look|aesthetic\w*|"
    r"polish\w*|beautif\w*|pretty|prettier|nicer|clean(?:er)? up|cleaner|clutter\w*|critique|"
    r"inspect (?:the )?view|check (?:the )?view|what do you see|screenshot|"
    r"reference\s+(?:image|fig(?:ure)?|style|photo|render|panel)|clone (?:the )?style|"
    r"match (?:the |this |that )?style|render quality|hard to see|can'?t see|more visible|hidden behind)\b",
    re.IGNORECASE,
)


def needs_visual_snapshot(
    user_message: str,
    *,
    mode: str = "auto",
    has_ref_image: bool = False,
    auto_director: bool = False,
) -> bool:
    """Decide whether this turn should attach a viewport snapshot.

    ``"always"`` and ``"off"`` are unconditional for the viewport capture (a user-attached
    reference image is sent by the caller independently). ``"auto"`` captures only for
    reference-image comparisons, Auto-Director rounds, or visual/aesthetic/framing requests;
    deterministic command, edit, selection and crystallography turns stay text-only.
    """
    norm_mode = str(mode or "").strip().lower()
    if norm_mode not in VISION_MODES:
        raise ValueError(f"Unknown vision mode {mode!r}; expected one of {VISION_MODES}.")
    if norm_mode == "always":
        return True
    if norm_mode == "off":
        return False
    if has_ref_image or auto_director:
        return True
    text = str(user_message or "")
    if any(cue in text for cue in _VISUAL_CUES_KO) or _VISUAL_CUES_KO_RE.search(text) is not None:
        return True
    return _VISUAL_CUES_EN_RE.search(text) is not None


_HISTORY_TURNS = 6
_HISTORY_CHAR_CAP = {"assistant": 240, "user": 400}
_PROFILE_CHAR_CAP = 650


def _clip(text: str, limit: int) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def build_compact_studio_prompt(
    user_message: str,
    scene_context: Mapping[str, Any] | None,
    history: Sequence[tuple[str, str]] | None = None,
    profile_block: str = "",
) -> str:
    """Assemble the low-token Studio Agent prompt.

    Order: static prefix (byte-identical every turn) -> optional research profile -> diff-only
    STATE JSON -> last 6 conversation turns (long messages clipped) -> user request.
    """
    ctx = dict(scene_context) if isinstance(scene_context, Mapping) else {}
    profile = str(profile_block or ctx.get(_PROFILE_KEY) or "").strip()
    if len(profile) > _PROFILE_CHAR_CAP:
        profile = profile[: _PROFILE_CHAR_CAP - 1].rstrip() + "…"
    parts: list[str] = [STUDIO_AGENT_STATIC_PREFIX]
    if profile:
        parts.extend(["", profile])
    state_json = json.dumps(compact_scene_state(ctx), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    parts.extend(["", "STATE (non-defaults only):", state_json])
    if _is_seq(history):
        valid_turns: list[tuple[str, str]] = []
        for item in history:
            if _is_seq(item) and len(item) == 2:
                valid_turns.append((str(item[0]), str(item[1])))
        if valid_turns:
            parts.extend(["", "RECENT CONVERSATION:"])
            for role, msg in valid_turns[-_HISTORY_TURNS:]:
                role_key = role.strip().lower()
                parts.append(f"{role_key.upper()}: {_clip(msg, _HISTORY_CHAR_CAP.get(role_key, 400))}")
    parts.extend(["", f"USER REQUEST: {user_message}", _OUTPUT_REMINDER])
    return "\n".join(parts)


_IMAGE_TOKENS_AT_512 = 280
_MIN_IMAGE_TOKENS = 70


def _is_cjk(code: int) -> bool:
    return (
        0xAC00 <= code <= 0xD7A3  # Hangul syllables
        or 0x1100 <= code <= 0x11FF  # Hangul Jamo
        or 0x3130 <= code <= 0x318F  # Hangul compatibility Jamo
        or 0x3040 <= code <= 0x30FF  # Hiragana / Katakana
        or 0x3400 <= code <= 0x4DBF  # CJK extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK unified ideographs
        or 0xFF00 <= code <= 0xFFEF  # Fullwidth forms
    )


def estimate_prompt_tokens(prompt_text: str, *, has_image: bool = False, image_long_edge: int = 512) -> int:
    """Deterministic provider-agnostic token estimate for the UI badge and telemetry.

    ASCII ~4 chars/token, CJK ~1 token/char, other non-ASCII ~2 chars/token; an image adds
    ~280 tokens at a 512 px long edge, scaling with pixel area.
    """
    ascii_n = cjk_n = other_n = 0
    for ch in str(prompt_text or ""):
        code = ord(ch)
        if code < 128:
            ascii_n += 1
        elif _is_cjk(code):
            cjk_n += 1
        else:
            other_n += 1
    tokens = math.ceil(ascii_n / 4) + cjk_n + math.ceil(other_n / 2)
    if has_image:
        try:
            raw_edge = float(image_long_edge)
            edge = max(1, int(raw_edge)) if math.isfinite(raw_edge) else 512
        except (TypeError, ValueError, OverflowError):
            edge = 512
        tokens += max(_MIN_IMAGE_TOKENS, round(_IMAGE_TOKENS_AT_512 * (edge / 512.0) ** 2))
    return tokens


_ACTION_SUMMARY_MAX_CHARS = 96
_BARE_EDIT_KINDS = frozenset({
    "delete_atoms",
    "substitute_element",
    "add_atom",
    "translate_atoms",
    "rotate_atoms",
    "set_fixed_atoms",
    "add_vacuum",
    "make_supercell",
    "cleave_surface",
    "transform_cell",
    "add_fragment",
    "cap_hydrogens",
    "set_positions",
    "place_fragment",
    "graft_fragment",
    "adsorb_fragment",
    "set_distance",
    "set_angle",
    "set_dihedral",
    "declash",
})


def _as_list(value: Any) -> list[Any]:
    if _is_seq(value):
        return list(value)
    if isinstance(value, set):
        return sorted(value, key=str)
    return []


def _fmt_triplet(vec: Any) -> str:
    if not _is_seq(vec):
        return str(vec)
    try:
        parts: list[str] = []
        for v in vec:
            fv = float(v)
            if not math.isfinite(fv):
                return str(vec)
            parts.append(str(int(fv)) if fv.is_integer() else f"{fv:g}")
        return "".join(parts)
    except (TypeError, ValueError, OverflowError):
        return str(vec)


def _fmt_names(values: Any, limit: int = 3) -> str:
    if isinstance(values, str):
        s = values.strip()
        return s if s else ""
    names = [str(v) for v in _as_list(values) if str(v).strip()]
    return ",".join(names[:limit]) + ("…" if len(names) > limit else "")


def _summarize_display(act: Mapping[str, Any]) -> str:
    bits: list[str] = []
    if act.get("atom_style"):
        bits.append(str(act["atom_style"]).strip().lower().replace(" ", "-"))
    for key, value in act.items():
        if key.startswith("show_") and isinstance(value, bool):
            bits.append(f"{key[5:].replace('_', ' ')} {'on' if value else 'off'}")
    for key in ("bonds", "palette", "vectors", "slice_mode", "backdrop", "save_bg"):
        if key in act:
            bits.append(f"{key.replace('_mode', '')} {act[key]}")
    if "scale" in act:
        bits.append(f"scale {act['scale']}")
    return " ".join(bits[:3]) or "display"


def _summarize_selection(act: Mapping[str, Any]) -> str:
    mode = str(act.get("mode") or "").strip().lower()
    if mode in ("all", "clear", "invert", "spotlight", "expand_shell"):
        return "selection " + mode.replace("_", " ")
    if mode == "query" or (not mode and act.get("query")):
        return f"select '{act.get('query', '')}'"
    if act.get("elements"):
        nm = _fmt_names(act["elements"])
        return ("select " + nm).strip()
    if act.get("sites"):
        nm = _fmt_names(act["sites"])
        return ("select " + nm).strip()
    idx = _as_list(act.get("indices"))
    if idx:
        return f"select {len(idx)} atoms"
    if mode == "z_range":
        return "select z-range"
    return "select"


def _summarize_planes(act: Mapping[str, Any]) -> str:
    if act.get("clear"):
        return "clear planes"
    planes = [p for p in _as_list(act.get("planes")) if isinstance(p, Mapping)]
    if not planes:
        return "planes"
    hkls = ",".join(f"({_fmt_triplet(p.get('hkl', ()))})" for p in planes[:3]) + ("…" if len(planes) > 3 else "")
    noun = "plane" if len(planes) == 1 else "planes"
    return f"+{len(planes)} {noun} {hkls}".rstrip()


def _summarize_align(act: Mapping[str, Any]) -> str:
    if act.get("uvw") is not None:
        return f"align [{_fmt_triplet(act['uvw'])}]"
    if act.get("hkl") is not None:
        return f"align ⊥({_fmt_triplet(act['hkl'])})"
    return "align"


def _summarize_edit(act: Mapping[str, Any], *, bare_kind: str = "") -> str:
    if bare_kind:
        return f"L1 edit: {bare_kind}"
    kinds = [str(op.get("kind", "?")) for op in _as_list(act.get("ops")) if isinstance(op, Mapping)]
    if not kinds and act.get("kind"):
        kinds = [str(act["kind"])]
    return "L1 edit: " + " + ".join(kinds) if kinds else "L1 edit"


def _summarize_camera(act: Mapping[str, Any]) -> str:
    bits: list[str] = []
    if act.get("preset"):
        bits.append(f"view {act['preset']}")
    if act.get("zoom") is not None:
        bits.append(f"zoom ×{act['zoom']}")
    if act.get("orbit_deg") is not None:
        bits.append("orbit")
    if act.get("fit"):
        bits.append("fit")
    rep = _as_list(act.get("replicate"))
    if rep:
        bits.append("replicate " + "×".join(str(v) for v in rep))
    return " ".join(bits) or "camera"


def _summarize_toggle(name: str, act: Mapping[str, Any], gate: str = "enabled") -> str:
    if gate in act:
        return f"{name} {'on' if act[gate] else 'off'}"
    return name


def _summarize_annotations(act: Mapping[str, Any]) -> str:
    raw_items = act.get("items") if act.get("items") is not None else act.get("annotations")
    items = [i for i in _as_list(raw_items) if isinstance(i, Mapping)]
    if act.get("clear") and not items:
        return "clear annotations"
    if not items:
        return "annotations"
    kinds = sorted({str(i.get("kind", "?")) for i in items})
    return f"+{len(items)} annotation{'s' if len(items) != 1 else ''} ({','.join(kinds)})"


def _summarize_one(act: Mapping[str, Any]) -> str:
    kind = str(act.get("action") or act.get("type") or act.get("op") or "").strip().lower()
    if kind == "set_display":
        return _summarize_display(act)
    if kind == "select_atoms":
        return _summarize_selection(act)
    if kind == "set_lattice_planes":
        return _summarize_planes(act)
    if kind == "align_view":
        return _summarize_align(act)
    if kind == "edit_structure":
        return _summarize_edit(act)
    if kind in _BARE_EDIT_KINDS:
        return _summarize_edit(act, bare_kind=kind)
    if kind == "set_camera":
        return _summarize_camera(act)
    if kind == "set_annotations":
        return _summarize_annotations(act)
    if kind == "set_polyhedra":
        if act.get("enabled") is False:
            return "polyhedra off"
        return ("polyhedra " + _fmt_names(act.get("centers"))).strip()
    if kind == "set_element_colors":
        if act.get("reset"):
            return "reset colors"
        c_map = act.get("colors") if isinstance(act.get("colors"), Mapping) else {}
        s_map = act.get("site_colors") if isinstance(act.get("site_colors"), Mapping) else {}
        targets = list(c_map.keys()) or list(s_map.keys())
        return "color " + (_fmt_names(targets) if targets else "selection")
    if kind == "set_material":
        return f"finish {act['finish']}" if act.get("finish") else "material"
    if kind == "set_opacity" and act.get("opacity") is not None:
        try:
            op = float(act["opacity"])
            if not math.isfinite(op):
                return "opacity"
            pct = round(op * 100.0) if 0.0 <= op <= 1.0 else round(op)
            return f"opacity {pct}%"
        except (TypeError, ValueError, OverflowError):
            return "opacity"
    if kind == "set_light_source":
        return "clear glow" if act.get("clear") else "glow " + (_fmt_names(act.get("elements")) or "atoms")
    if kind == "set_dof":
        return _summarize_toggle("DoF", act)
    if kind == "set_isosurface":
        return _summarize_toggle("isosurface", act)
    if kind == "set_bonds_style":
        return f"bonds {act['mode']}" if act.get("mode") else "bond style"
    if kind == "propose_choices":
        return f"{len(_as_list(act.get('options')))} choices"
    if kind == "director_done":
        return "done"
    if kind == "cli":
        cmd = str(act.get("cmd") or "").strip().split()
        sub = cmd[1] if len(cmd) >= 2 and cmd[0] == "atmos" else (cmd[0] if cmd else "")
        return f"cli {sub}".strip()
    if kind == "run_cli_raw":
        argv = [str(x) for x in _as_list(act.get("argv")) if str(x).strip()]
        return f"cli {argv[0]}" if argv else "cli"
    return kind.replace("_", " ") if kind else ""


def summarize_action_diff(actions: Sequence[Mapping[str, Any]] | None, *, max_chars: int = _ACTION_SUMMARY_MAX_CHARS) -> str:
    """One-line human summary of a proposed action batch (Split Compare right-pane header)."""
    phrases = [p for p in (_summarize_one(a) for a in _as_list(actions) if isinstance(a, Mapping)) if p]
    if not phrases:
        return "no changes"
    line = " · ".join(phrases)
    limit = max(8, int(max_chars))
    if len(line) <= limit:
        return line
    cut = line[: limit - 1]
    sep_pos = cut.rfind(" · ")
    if sep_pos >= max(8, limit // 2):
        return cut[:sep_pos].rstrip() + "…"
    sp_pos = cut.rfind(" ")
    if sp_pos >= max(8, limit // 2):
        return cut[:sp_pos].rstrip(" ·") + "…"
    return cut.rstrip(" ·") + "…"


__all__ = [
    "STUDIO_AGENT_STATIC_PREFIX",
    "VISION_MODES",
    "build_compact_studio_prompt",
    "compact_scene_state",
    "estimate_prompt_tokens",
    "needs_visual_snapshot",
    "summarize_action_diff",
]
