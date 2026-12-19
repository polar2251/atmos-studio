"""Autonomous Visual Auto-Director & Reference-Figure Style Cloner helpers (Qt-free).

Provides:
- Side-by-side ``[Reference Figure | Current Render]`` comparison composer for single-image VLM backends
- Structured Reference-Style reverse-engineering & visual self-critique prompts (hard-capped at 3 rounds)
- Action parser separating executable Studio actions from ``director_done`` and ``propose_choices`` cards
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # Blender's embedded Python omits Pillow; image helpers require host CPython.
    Image = ImageDraw = ImageFont = None  # type: ignore[assignment]

from atmos_studio.core.profile import format_profile_prompt_block

MAX_DIRECTOR_ROUNDS: int = 3


def _load_font(size: int) -> Any:
    for fn in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(fn, size)
        except Exception:
            continue
    return ImageFont.load_default()


def compose_side_by_side_comparison(
    ref_img_path: str | Path,
    current_img_path: str | Path,
    out_path: str | Path,
    *,
    max_panel_px: int = 440,
) -> Path:
    """Stitch ``[Reference Figure | Current ATMOS Render]`` into one image for VLM visual critique."""
    with Image.open(Path(ref_img_path)) as ref_raw:
        ref_im = ref_raw.convert("RGB")
    with Image.open(Path(current_img_path)) as cur_raw:
        cur_im = cur_raw.convert("RGB")

    def _fit(im: Image.Image) -> Image.Image:
        im2 = im.copy()
        im2.thumbnail((max_panel_px, max_panel_px), Image.Resampling.LANCZOS)
        return im2

    r_fit = _fit(ref_im)
    c_fit = _fit(cur_im)
    pad = 12
    hdr_h = 26
    w = r_fit.width + c_fit.width + 3 * pad
    h = max(r_fit.height, c_fit.height) + hdr_h + 2 * pad

    canvas = Image.new("RGB", (w, h), (22, 27, 34))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(14)

    draw.text((pad, 6), "TARGET REFERENCE FIGURE", fill=(153, 236, 239), font=font)
    canvas.paste(r_fit, (pad, hdr_h + pad // 2))

    x2 = pad * 2 + r_fit.width
    draw.text((x2, 6), "CURRENT ATMOS RENDER", fill=(226, 232, 240), font=font)
    canvas.paste(c_fit, (x2, hdr_h + pad // 2))

    dest = Path(out_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, format="PNG")
    return dest


def build_director_initial_prompt(
    user_goal: str,
    *,
    has_ref_image: bool = False,
    profile: dict[str, Any] | None = None,
    semantics_summary: dict[str, Any] | None = None,
    auto_director_enabled: bool = True,
) -> str:
    """Wrap a user goal with Research Profile memory, semantic findings, and Reference-Style rubric."""
    blocks: list[str] = []
    prof_block = format_profile_prompt_block(profile)
    if prof_block:
        blocks.append(prof_block)
    if isinstance(semantics_summary, dict) and semantics_summary:
        blocks.append(f"STRUCTURE SEMANTICS: {semantics_summary}")
    if has_ref_image:
        blocks.append(
            "REFERENCE FIGURE STYLE CLONING MODE:\n"
            "The attached image shows TARGET REFERENCE FIGURE (left) vs CURRENT ATMOS RENDER (right).\n"
            "Reverse-engineer the Reference Figure's backdrop (White/Dark/Transparent), element palette/hex colors, "
            "surface finish (Studio/Clay/Metallic/Glossy or ATMOS Frosted/Haze/Ink/Signature), atom style (Van der Waals / Ball and Stick / Licorice), "
            "polyhedra visibility/alpha/color, bond thickness, depth fog, and camera framing into valid ATMOS actions."
        )
    if auto_director_enabled:
        blocks.append(
            "AUTO-DIRECTOR MODE (max 3 rounds): Apply the cleanest high-impact live GUI JSON actions now. "
            "Do NOT emit 'cli', 'open_path', or 'render_high_res' unless the user explicitly asks to open another file or export a final PNG. "
            "If the goal is genuinely ambiguous (e.g. multiple valid scientific focuses or layouts), you may instead emit "
            '{"action": "propose_choices", "question": "...", "options": [{"label": "...", "recommended": true, "prompt": "..."}]} '
            "to let the user pick in 1 click. Otherwise apply actions directly; you will receive the updated render for visual verification."
        )
    blocks.append(f"USER GOAL: {str(user_goal or '').strip()}")
    return "\n\n".join(blocks)


def _contains_hangul(text: str) -> bool:
    return any("\uac00" <= ch <= "\ud7a3" or "\u3131" <= ch <= "\u318e" for ch in str(text or ""))


def build_guide_proposal_prompt(
    *,
    semantics_summary: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    selected_count: int = 0,
    prev_card: dict[str, Any] | None = None,
    user_feedback: str = "",
) -> str:
    """Build an LLM prompt that returns a single tailored ``propose_choices`` card (initial or iteratively refined)."""
    prof = profile if isinstance(profile, dict) else {}
    lang_pref = str(prof.get("language") or "auto").strip().lower()
    fb = str(user_feedback or "").strip()
    use_korean = (lang_pref == "ko") or (lang_pref == "auto" and _contains_hangul(fb))

    blocks: list[str] = []
    prof_block = format_profile_prompt_block(prof)
    if prof_block:
        blocks.append(prof_block)

    if isinstance(semantics_summary, dict) and semantics_summary:
        compact_sem = {
            "sys_class": semantics_summary.get("sys_class", ""),
            "formula": semantics_summary.get("formula", ""),
            "n_atoms": semantics_summary.get("n_atoms", 0),
            "findings": [
                {
                    "id": f.get("id", ""),
                    "title": f.get("title", ""),
                    "detail": f.get("detail", ""),
                }
                for f in (semantics_summary.get("findings") or [])[:4]
                if isinstance(f, dict)
            ],
        }
        blocks.append(f"STRUCTURE SEMANTICS: {compact_sem}")

    if selected_count > 0:
        blocks.append(f"CURRENT SELECTION: {int(selected_count)} atom(s) selected in the 3D viewport.")

    lang_rule = (
        "LANGUAGE: Write 'question', every option's 'label', 'detail', and 'prompt' in natural Korean."
        if use_korean
        else "LANGUAGE: Write 'question', every option's 'label', 'detail', and 'prompt' in concise English."
    )

    schema_rule = (
        "OUTPUT CONTRACT (STRICT):\n"
        "Return ONLY ONE action in the JSON actions array: `propose_choices` (do NOT modify the scene yet, "
        "do NOT emit set_display/set_camera/render actions at the top level).\n"
        "Format:\n"
        '[{"action": "propose_choices", "question": "<1 short question>", "options": [\n'
        '  {"id": "opt_1", "label": "<concise headline <= 46 chars>", '
        '"detail": "<1-line concrete visual/scientific rationale <= 92 chars>", '
        '"recommended": true, "send_to_ai": true, '
        '"prompt": "<specific executable figure goal when user clicks this card>"}\n'
        "]}]\n"
        "- Provide 3 to 4 genuinely distinct, structure-specific options (mark the single best option recommended: true).\n"
        "- Keep palette recommendations calm and publication-grade (avoid simultaneous orange+navy primary pairs).\n"
        f"- {lang_rule}"
    )

    if fb:
        prev_lines: list[str] = []
        if isinstance(prev_card, dict):
            prev_q = str(prev_card.get("question") or "").strip()
            if prev_q:
                prev_lines.append(f"Previous question: {prev_q}")
            for i, o in enumerate(prev_card.get("options") or [], start=1):
                if not isinstance(o, dict):
                    continue
                lbl = str(o.get("label") or "").strip()
                det = str(o.get("detail") or "").strip()
                star = " [recommended]" if o.get("recommended") else ""
                prev_lines.append(f"{i}. {lbl}{star}" + (f" — {det}" if det else ""))
        prev_block = "\n".join(prev_lines) if prev_lines else "(no prior card)"
        blocks.append(
            "GUIDE ME CARD REFINEMENT MODE:\n"
            "The user did not pick directly from the previous proposal card and requested a tailored revision.\n"
            f"PREVIOUS PROPOSAL CARD:\n{prev_block}\n\n"
            f"USER FEEDBACK: {fb}\n\n"
            "Incorporate the user's feedback directly (e.g., if they reference '1번' / 'Option 1' and ask for better colors, "
            "keep Option 1's scientific focus/layout and propose 3-4 concrete color/material/framing variations with explicit palette choices).\n"
            + schema_rule
        )
    else:
        blocks.append(
            "GUIDE ME INITIAL PROPOSAL MODE:\n"
            "Inspect the attached current 3D viewport image and STRUCTURE SEMANTICS.\n"
            "Propose 3 to 4 concrete, publication-worthy visualization directions tailored specifically to THIS structure "
            "(e.g., active site/adsorbate spotlight + measurement pins, dual isosurface/force vector emphasis, "
            "polyhedral crystal view, cutaway slice, or Top+Side panel composition).\n"
            + schema_rule
        )

    return "\n\n".join(blocks)


def build_director_critique_prompt(
    user_goal: str,
    *,
    round_idx: int,
    max_rounds: int = MAX_DIRECTOR_ROUNDS,
    prev_diff: str = "",
    diagnostics: dict[str, Any] | None = None,
    has_ref_image: bool = False,
    profile: dict[str, Any] | None = None,
) -> str:
    """Build concise round 2..N visual self-critique prompt for Auto-Director."""
    blocks: list[str] = []
    prof_block = format_profile_prompt_block(profile)
    if prof_block:
        blocks.append(prof_block)

    diag_line = ""
    if isinstance(diagnostics, dict) and diagnostics:
        diag_line = f"Physics status={diagnostics.get('status', 'ok')}, issues={len(diagnostics.get('issues') or [])}."

    ref_note = (
        "Compare CURRENT ATMOS RENDER (right) directly against TARGET REFERENCE FIGURE (left): "
        "check backdrop, palette/colors, polyhedra translucency, finish, and framing. "
        if has_ref_image
        else "Inspect the updated CURRENT ATMOS RENDER for occlusion of focal sites, framing/clipping, contrast, and legibility. "
    )

    blocks.append(
        f"AUTO-DIRECTOR VISUAL VERIFICATION (Round {round_idx}/{max_rounds}):\n"
        f"Original goal: {str(user_goal or '').strip()}\n"
        f"Previous round changes: {prev_diff or 'none'}. {diag_line}\n"
        f"{ref_note}\n"
        'If the figure already satisfies the goal cleanly, return ONLY [{"action": "director_done", "summary": "<1-line verdict>"}].\n'
        "Otherwise return ONLY the targeted live GUI JSON refinement actions (no 'cli', 'open_path', or 'render_high_res') needed to fix the remaining visual issue(s)."
    )
    return "\n\n".join(blocks)


def parse_director_actions(actions: Sequence[dict[str, Any]] | None) -> dict[str, Any]:
    """Split AI actions into executable studio actions, ``director_done`` signal, ``propose_choices`` cards,
    and L1 structure edits (``edit_ops``), which are only ever staged for review, never applied.

    A malformed structure edit leaves ``edit_ops`` empty and sets ``edit_error``.
    """
    from atmos_studio.core.edit_proposal import is_structure_edit_action, split_structure_edit_actions

    exec_actions: list[dict[str, Any]] = []
    proposal_card: dict[str, Any] | None = None
    done_flag = False
    done_summary = ""
    edit_error = ""
    try:
        remaining, edit_ops = split_structure_edit_actions(actions)
    except ValueError as exc:
        edit_error = str(exc)
        remaining, edit_ops = [a for a in actions or () if not is_structure_edit_action(a)], []

    for act in remaining:
        if not isinstance(act, dict):
            continue
        kind = str(act.get("action") or "").strip().lower()
        if kind == "director_done":
            done_flag = True
            done_summary = str(act.get("summary") or "").strip()
        elif kind == "propose_choices":
            opts_raw = act.get("options")
            if isinstance(opts_raw, list) and opts_raw:
                clean_opts: list[dict[str, Any]] = []
                for idx, o in enumerate(opts_raw[:5]):
                    if isinstance(o, dict) and str(o.get("label") or "").strip():
                        clean_opts.append(
                            {
                                "id": str(o.get("id") or f"opt_{idx}"),
                                "label": str(o["label"]).strip(),
                                "detail": str(o.get("detail") or "").strip(),
                                "recommended": bool(o.get("recommended", idx == 0)),
                                "prompt": str(o.get("prompt") or o["label"]).strip(),
                                "actions": list(o["actions"]) if isinstance(o.get("actions"), list) else [],
                                "send_to_ai": bool(o.get("send_to_ai", False)),
                            }
                        )
                if clean_opts:
                    proposal_card = {
                        "id": str(act.get("id") or "ai_proposal"),
                        "question": str(act.get("question") or "Choose how to proceed:").strip(),
                        "options": clean_opts,
                    }
        else:
            exec_actions.append(act)

    return {
        "exec_actions": exec_actions,
        "done": done_flag,
        "done_summary": done_summary,
        "proposal_card": proposal_card,
        "edit_ops": edit_ops,
        "edit_error": edit_error,
    }
