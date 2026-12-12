"""Autonomous Visual Auto-Director & Reference-Figure Style Cloner helpers (Qt-free).

Provides:
- Side-by-side ``[Reference Figure | Current Render]`` comparison composer for single-image VLM backends
- Structured Reference-Style reverse-engineering & visual self-critique prompts (hard-capped at 3 rounds)
- Action parser separating executable Studio actions from ``director_done`` and ``propose_choices`` cards
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont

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
            "surface finish (Studio/Chalk/Flat/Metallic/Glossy), atom style (Van der Waals / Ball and Stick / Licorice), "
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
    """Split AI actions into executable studio actions, ``director_done`` signal, and ``propose_choices`` cards."""
    exec_actions: list[dict[str, Any]] = []
    proposal_card: dict[str, Any] | None = None
    done_flag = False
    done_summary = ""

    for act in actions or ():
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
    }
