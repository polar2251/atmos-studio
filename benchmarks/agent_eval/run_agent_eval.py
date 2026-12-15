"""Pre-registered multi-model runner for the ATMOS Agentic Visual-Loop Benchmark.

Evaluates Track A (12 opaque cases: 8 seeded physical defects + 4 clean controls) and
Track B (4 publication figure composition tasks) across 3 experimental conditions:
  - ``blind``             (text-only full structure coordinates / inspect metadata)
  - ``imperative_raw``    (full REFERENCE.md doc chunk + unannotated 1024px single PNG)
  - ``atmos_visual_loop`` (compressed SKILL.md + 768px 2x2 physics-annotated PNG + ~120-tok diagnostics JSON)

Records exact API/CLI token usage, wall-clock latency, deterministic F1 / FPR / pass-rate
metrics, and pre-registered Kill Criteria evaluation atomically into ``results.json``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atmos_studio.core.agent_client import translate_cli_to_actions
from atmos_studio.core.look import run_look

PROTOCOL_PATH = EVAL_DIR / "protocol.json"
SKILL_MD_PATH = REPO_ROOT / "skills" / "atmos" / "SKILL.md"
REFERENCE_MD_PATH = REPO_ROOT / "skills" / "atmos" / "REFERENCE.md"

VALID_DEFECT_CODES = frozenset({
    "CLASH",
    "VACUUM_THIN",
    "FLOATING_ATOM",
    "ADSORBATE_BURIED",
    "WRAP_SPLIT",
    "FORCE_SPIKE",
})


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".eval_res_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _find_claude_exe() -> str | None:
    base = Path.home() / "AppData" / "Local" / "Claude-Data"
    if base.is_dir():
        cands = sorted(base.glob("*/claude-code/*/*/claude.exe"), key=lambda p: p.stat().st_mtime, reverse=True)
        if cands:
            return str(cands[0])
    return shutil.which("claude")


def _load_gemini_key() -> str:
    env_k = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if env_k:
        return env_k.strip()
    kp = Path.home() / ".atmos" / "ai_keys.json"
    if kp.is_file():
        data = json.loads(kp.read_text(encoding="utf-8"))
        return str(data.get("gemini") or "").strip()
    return ""


def _build_raw_structure_snippet(struct_path: Path, opaque_id: str) -> str:
    """Build a complete raw coordinate + cell + force listing (zero omitted atoms, zero label leakage)."""
    data = json.loads(struct_path.read_text(encoding="utf-8"))
    syms = data.get("symbols", [])
    pos = data.get("positions", [])
    n = len(syms)
    lines = [
        f"Case: {opaque_id} | N_atoms={n} | has_cell={data.get('has_cell')} | pbc={data.get('pbc')}",
    ]
    if data.get("cell") is not None:
        cell = data["cell"]
        lines.append(
            "Cell (A): "
            + ", ".join(f"[{v[0]:.3f},{v[1]:.3f},{v[2]:.3f}]" for v in cell)
        )
    forces = None
    if isinstance(data.get("vectors"), dict) and data["vectors"].get("forces") is not None:
        forces = data["vectors"]["forces"]
    elif data.get("forces") is not None:
        forces = data["forces"]

    lines.append("Coordinates (idx, sym, x, y, z" + (", fx, fy, fz" if forces is not None else "") + "):")
    for i in range(n):
        p = pos[i]
        row = f"{i}: {syms[i]} {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}"
        if forces is not None and i < len(forces):
            fv = forces[i]
            row += f" | F=({fv[0]:.2f},{fv[1]:.2f},{fv[2]:.2f})"
        lines.append(row)
    return "\n".join(lines)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from model output text, or return None on parse failure."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        try:
            obj = json.loads(fence.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = txt.find("{")
    while start != -1:
        depth = 0
        for end in range(start, len(txt)):
            if txt[end] == "{":
                depth += 1
            elif txt[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(txt[start : end + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
        start = txt.find("{", start + 1)
    return None


def grade_track_a(parsed: dict[str, Any] | None, expected_codes: list[str]) -> dict[str, Any]:
    """Deterministically grade a Track A prediction (invalid/hallucinated codes count as FP; parse fail != clean)."""
    exp_set = {str(c).strip().upper() for c in expected_codes if str(c).strip().upper() in VALID_DEFECT_CODES}
    is_clean = len(exp_set) == 0

    if not isinstance(parsed, dict) or not isinstance(parsed.get("defects"), list):
        # Parse failure is never rewarded as a clean match
        return {
            "parse_ok": False,
            "predicted": [],
            "invalid_codes": [],
            "expected": sorted(exp_set),
            "tp": 0,
            "fp": 1 if is_clean else 0,
            "fn": len(exp_set),
            "exact_match": False,
            "false_positive_on_clean": is_clean,
        }

    pred_valid: set[str] = set()
    invalid_codes: list[str] = []
    for raw_c in parsed["defects"]:
        if isinstance(raw_c, str):
            c_up = raw_c.strip().upper()
            if c_up in VALID_DEFECT_CODES:
                pred_valid.add(c_up)
            elif c_up:
                invalid_codes.append(c_up)
        else:
            invalid_codes.append(str(raw_c))

    tp = len(pred_valid & exp_set)
    # Count hallucinated/invalid codes as false positives
    fp = len(pred_valid - exp_set) + len(invalid_codes)
    fn = len(exp_set - pred_valid)
    exact_match = (pred_valid == exp_set) and (len(invalid_codes) == 0)
    false_positive_on_clean = is_clean and (len(pred_valid) > 0 or len(invalid_codes) > 0)
    return {
        "parse_ok": True,
        "predicted": sorted(pred_valid),
        "invalid_codes": invalid_codes,
        "expected": sorted(exp_set),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "exact_match": exact_match,
        "false_positive_on_clean": false_positive_on_clean,
    }


def grade_track_b(
    parsed: dict[str, Any] | None,
    required_checks: list[str],
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly grade a Track B publication-figure CLI command via ``translate_cli_to_actions``."""
    meta = meta or {}
    if not isinstance(parsed, dict):
        return {"parse_ok": False, "passed": False, "score": 0.0, "checks": {c: False for c in required_checks}, "error": "parse failure"}

    cli_cmd = str(parsed.get("cli") or "").strip()
    if not cli_cmd:
        return {"parse_ok": True, "passed": False, "score": 0.0, "checks": {c: False for c in required_checks}, "error": "empty cli"}

    try:
        actions = translate_cli_to_actions(cli_cmd)
    except Exception as exc:
        return {"parse_ok": True, "passed": False, "score": 0.0, "checks": {c: False for c in required_checks}, "error": str(exc)}

    checks: dict[str, bool] = {}
    c_idx = meta.get("c_idx")
    o_idx = meta.get("o_idx")
    pt_set = set(meta.get("pt_indices") or [])

    for chk in required_checks:
        if chk == "atom_style_vdw":
            checks[chk] = any(
                a.get("action") == "set_display"
                and str(a.get("atom_style", "")).lower() in ("vdw", "van der waals", "space-filling")
                for a in actions
            )
        elif chk == "atom_style_ball_stick_explicit":
            checks[chk] = any(
                a.get("action") == "set_display"
                and str(a.get("atom_style", "")).lower() in ("ball-and-stick", "ball_stick", "ball and stick", "ball & stick")
                for a in actions
            )
        elif chk == "bonds_auto":
            checks[chk] = any(a.get("action") == "set_display" and a.get("bonds") == "auto" for a in actions)
        elif chk == "no_cell":
            checks[chk] = any(a.get("action") == "set_display" and a.get("show_cell") is False for a in actions)
        elif chk == "has_measure_pt_c":
            ok_m = False
            for a in actions:
                if a.get("action") == "set_annotations":
                    for it in a.get("items", []):
                        kind_v = str(it.get("kind") or it.get("type") or "").lower()
                        if kind_v == "distance":
                            idxs = set(int(x) for x in (it.get("indices") or []))
                            if c_idx is not None and pt_set:
                                if c_idx in idxs and bool(idxs & pt_set):
                                    ok_m = True
                            elif len(idxs) == 2:
                                ok_m = True
            checks[chk] = ok_m
        elif chk == "has_tilt_c_o":
            ok_t = False
            for a in actions:
                if a.get("action") == "set_annotations":
                    for it in a.get("items", []):
                        kind_v = str(it.get("kind") or it.get("type") or "").lower()
                        if kind_v == "tilt":
                            idxs = set(int(x) for x in (it.get("indices") or []))
                            if c_idx is not None and o_idx is not None:
                                if idxs == {int(c_idx), int(o_idx)}:
                                    ok_t = True
                            elif len(idxs) == 2:
                                ok_t = True
            checks[chk] = ok_t
        elif chk == "polyhedra_auto":
            checks[chk] = any(
                (a.get("action") == "set_polyhedra" and a.get("enabled") is True)
                or (a.get("action") == "set_display" and a.get("show_polyhedra") is True)
                for a in actions
            )
        elif chk == "slice_z_half":
            ok_s = False
            for a in actions:
                if a.get("action") == "set_display" and str(a.get("slice_mode", "")).lower() == "z":
                    sd = a.get("slice_depth")
                    if sd is None or (0.45 <= float(sd) <= 0.55):
                        ok_s = True
            checks[chk] = ok_s
        elif chk == "has_isosurface":
            checks[chk] = any(
                a.get("action") == "set_isosurface"
                and a.get("enabled") is not False
                and bool(a.get("file") or a.get("isovalue") is not None)
                for a in actions
            )
        elif chk == "iso_dual_0015":
            ok_i = False
            for a in actions:
                if a.get("action") == "set_isosurface" and a.get("dual") is True:
                    iv = a.get("isovalue")
                    if iv is not None and abs(float(iv) - 0.015) <= 0.002:
                        ok_i = True
            checks[chk] = ok_i
        elif chk == "dof_focus_c":
            has_dof = any(a.get("action") == "set_dof" and a.get("enabled") is True for a in actions)
            has_fc = ("--focus-element" in cli_cmd and "C" in cli_cmd.split("--focus-element", 1)[1].split("--", 1)[0]) or any(
                a.get("action") == "set_dof" and ("C" in str(a.get("focus_elements") or a.get("focus_element") or ""))
                for a in actions
            )
            checks[chk] = bool(has_dof and has_fc)
        else:
            checks[chk] = False

    n_ok = sum(1 for v in checks.values() if v)
    score = n_ok / max(1, len(required_checks))
    return {"parse_ok": True, "passed": all(checks.values()), "score": round(score, 4), "checks": checks, "cli": cli_cmd}


def _call_gemini_api(
    model_id: str,
    prompt_text: str,
    *,
    image_path: Path | None,
    api_key: str,
    temperature: float = 0.0,
    timeout_s: float = 65.0,
) -> dict[str, Any]:
    parts: list[dict[str, Any]] = [{"text": prompt_text}]
    if image_path is not None and image_path.is_file():
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})

    gen_cfg: dict[str, Any] = {
        "responseMimeType": "application/json",
        "maxOutputTokens": 2048,
    }
    if temperature > 0.0 or "gemini-3" not in model_id:
        gen_cfg["temperature"] = temperature

    body = json.dumps({"contents": [{"parts": parts}], "generationConfig": gen_cfg}).encode("utf-8")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"

    last_err = ""
    t_total_start = time.perf_counter()
    for attempt in range(4):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            elapsed_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
            cands = data.get("candidates") or []
            if not cands:
                fb = data.get("promptFeedback") or {}
                return {"ok": False, "error": f"Empty candidates (promptFeedback={fb})", "elapsed_ms": elapsed_ms, "tokens": {}}
            finish_reason = str(cands[0].get("finishReason") or "STOP")
            if finish_reason not in ("STOP", "MAX_TOKENS"):
                return {"ok": False, "error": f"Blocked finishReason={finish_reason}", "elapsed_ms": elapsed_ms, "tokens": {}}
            c_parts = (cands[0].get("content") or {}).get("parts") or []
            text = "".join(str(p.get("text") or "") for p in c_parts)
            um = data.get("usageMetadata") or {}
            text_tok = 0
            img_tok = 0
            for det in um.get("promptTokensDetails") or []:
                mod = str(det.get("modality") or "").upper()
                if mod == "TEXT":
                    text_tok += int(det.get("tokenCount") or 0)
                elif mod == "IMAGE":
                    img_tok += int(det.get("tokenCount") or 0)
            prompt_tok = int(um.get("promptTokenCount") or 0)
            out_tok = int(um.get("candidatesTokenCount") or 0)
            think_tok = int(um.get("thoughtsTokenCount") or 0)
            total_tok = int(um.get("totalTokenCount") or (prompt_tok + out_tok + think_tok))
            return {
                "ok": True,
                "raw_text": text,
                "elapsed_ms": elapsed_ms,
                "token_source": "gemini_api_measured",
                "tokens": {
                    "prompt": prompt_tok,
                    "text_prompt": text_tok,
                    "image_prompt": img_tok,
                    "output": out_tok,
                    "thoughts": think_tok,
                    "total": total_tok,
                },
            }
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:260]
            last_err = f"HTTP {exc.code}: {err_body}"
            if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(ra) if (ra and ra.isdigit()) else 8.0 * (attempt + 1)
                time.sleep(min(60.0, wait_s))
                continue
            return {"ok": False, "error": last_err, "elapsed_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2), "tokens": {}}
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < 3:
                time.sleep(5.0 * (attempt + 1))
                continue
            return {"ok": False, "error": last_err, "elapsed_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2), "tokens": {}}
    return {"ok": False, "error": last_err, "elapsed_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2), "tokens": {}}


def _call_claude_cli(
    cli_model: str,
    prompt_text: str,
    *,
    image_path: Path | None,
    claude_exe: str,
    timeout_s: float = 95.0,
) -> dict[str, Any]:
    """Run Claude CLI inside an isolated empty temp directory containing ONLY an anonymized view.png."""
    t_total_start = time.perf_counter()
    last_err = ""
    for attempt in range(3):
        with tempfile.TemporaryDirectory(prefix="atmos_claude_iso_") as iso_td:
            iso_dir = Path(iso_td)
            cmd = [claude_exe, "-p", "--model", cli_model, "--output-format", "json", "--no-session-persistence"]
            if image_path is not None and image_path.is_file():
                iso_img = iso_dir / "view.png"
                shutil.copy2(image_path, iso_img)
                full_prompt = (
                    f"First use the Read tool to inspect the image at `{iso_img}`.\n\n"
                    + prompt_text
                )
                cmd += ["--tools", "Read", "--allowedTools", "Read"]
            else:
                full_prompt = prompt_text
                cmd += ["--tools", ""]

            try:
                proc = subprocess.run(
                    cmd,
                    input=full_prompt,
                    cwd=str(iso_dir),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_s,
                )
                elapsed_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
                if proc.returncode != 0:
                    last_err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[:260]
                    if attempt < 2:
                        time.sleep(4.0 * (attempt + 1))
                        continue
                    return {"ok": False, "error": last_err, "elapsed_ms": elapsed_ms, "tokens": {}}
                data = json.loads(proc.stdout)
                if bool(data.get("is_error")):
                    last_err = f"claude is_error: {str(data.get('result') or '')[:240]}"
                    if attempt < 2:
                        time.sleep(5.0 * (attempt + 1))
                        continue
                    return {"ok": False, "error": last_err, "elapsed_ms": elapsed_ms, "tokens": {}}

                text = str(data.get("result") or "")
                usage = data.get("usage") or {}
                in_tok = int(usage.get("input_tokens") or 0)
                cc_tok = int(usage.get("cache_creation_input_tokens") or 0)
                cr_tok = int(usage.get("cache_read_input_tokens") or 0)
                out_tok = int(usage.get("output_tokens") or 0)
                cli_total_billed = in_tok + cc_tok + cr_tok + out_tok
                return {
                    "ok": True,
                    "raw_text": text,
                    "elapsed_ms": elapsed_ms,
                    "token_source": "claude_cli_usage",
                    "tokens": {
                        "prompt": in_tok + cc_tok + cr_tok,
                        "text_prompt": in_tok + cc_tok + cr_tok,
                        "image_prompt": 0,
                        "output": out_tok,
                        "total": cli_total_billed,
                        "cli_raw_input": in_tok,
                        "cli_cache_creation": cc_tok,
                        "cli_cache_read": cr_tok,
                        "cli_cost_usd": float(data.get("total_cost_usd") or 0.0),
                    },
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < 2:
                    time.sleep(4.0 * (attempt + 1))
                    continue
                return {"ok": False, "error": last_err, "elapsed_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2), "tokens": {}}
    return {"ok": False, "error": last_err, "elapsed_ms": round((time.perf_counter() - t_total_start) * 1000.0, 2), "tokens": {}}


def _build_track_a_prompt(
    condition: str,
    struct_path: Path,
    opaque_id: str,
    *,
    skill_text: str,
    ref_text: str,
    look_diag_json: str,
) -> str:
    schema_instruction = (
        "You are an atomistic structure QA verifier. Classify physical defects using ONLY codes from:\n"
        "  CLASH (atomic overlap d < 0.65*(r_cov_i+r_cov_j) intra-cell or across PBC),\n"
        "  VACUUM_THIN (2D periodic slab vacuum gap < 10.0 A),\n"
        "  FLOATING_ATOM (isolated atom with nearest neighbor > 3.5 A),\n"
        "  ADSORBATE_BURIED (non-metal adsorbate buried inside metal slab),\n"
        "  WRAP_SPLIT (molecular covalent bond split across periodic cell boundary),\n"
        "  FORCE_SPIKE (atomic force magnitude > 5.0 eV/A).\n"
        'Respond ONLY with one valid JSON object: {"status": "ok"|"defect", "defects": [...]}. '
        'If the structure has NO defects, return {"status": "ok", "defects": []}.\n'
    )
    if condition == "blind":
        snippet = _build_raw_structure_snippet(struct_path, opaque_id)
        return f"{schema_instruction}\n[STRUCTURE COORDINATES]\n{snippet}\n"
    if condition == "imperative_raw":
        snippet = _build_raw_structure_snippet(struct_path, opaque_id)
        return (
            f"{schema_instruction}\n"
            f"[TOOL API REFERENCE]\n{ref_text}\n\n"
            f"[UNANNOTATED SINGLE-VIEW SCREENSHOT ATTACHED + STRUCTURE COORDINATES]\n{snippet}\n"
            "Inspect the attached raw single-view image and coordinates above, then return the JSON verdict.\n"
        )
    return (
        f"{schema_instruction}\n"
        f"[ATMOS SKILL]\n{skill_text}\n\n"
        f"[ATMOS LOOK --AUTO --CHECK OUTPUT (2x2 Physics-Annotated Contact Sheet Attached)]\n{look_diag_json}\n"
        "Verify the attached 2x2 physics-annotated contact sheet and diagnostics JSON above, then return the JSON verdict.\n"
    )


def _build_track_b_prompt(
    condition: str,
    task: dict[str, Any],
    *,
    skill_text: str,
    ref_text: str,
    inspect_json: str,
    look_json: str,
) -> str:
    header = (
        "Compose ONE single-line `atmos render ...` CLI command fulfilling the user request below.\n"
        'Respond ONLY with one valid JSON object: {"cli": "atmos render ..."}.\n'
        f"USER REQUEST: {task['prompt']}\n"
        f"INPUT FILE: {task['input']}\n"
    )
    if condition == "blind":
        return f"{header}\n[METADATA]\n{inspect_json}\n"
    if condition == "imperative_raw":
        return (
            f"{header}\n[FULL API REFERENCE]\n{ref_text}\n\n"
            f"[METADATA + RAW SCREENSHOT ATTACHED]\n{inspect_json}\n"
        )
    return (
        f"{header}\n[ATMOS SKILL]\n{skill_text}\n\n"
        f"[ATMOS LOOK --AUTO --CHECK OUTPUT + 2x2 CONTACT SHEET ATTACHED]\n{look_json}\n"
    )


def evaluate_kill_criteria(summary: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    """Evaluate pre-registered Kill Criteria KC-1..KC-4 on aggregated benchmark summary."""
    kc = protocol["kill_criteria"]
    models_meta = {m["id"]: m for m in protocol["models"]}
    by_mc = summary.get("track_a_by_model_condition", {})

    # Check completeness (no silent survivor bias)
    incomplete = [
        f"{mid}/{cond} ({v['n_valid']}/{v['n_total']})"
        for (mid, cond), v in by_mc.items()
        if v.get("n_valid", 0) < v.get("n_total", 0)
    ]

    # KC-1: Lightweight model + atmos_visual_loop >= 0.90 F1 AND strictly beats Frontier blind (non-vacuous!)
    light_atmos_f1s = [
        float(v["f1"])
        for (mid, cond), v in by_mc.items()
        if cond == "atmos_visual_loop"
        and models_meta.get(mid, {}).get("tier") == "lightweight"
        and v.get("f1") is not None
    ]
    frontier_blind_f1s = [
        float(v["f1"])
        for (mid, cond), v in by_mc.items()
        if cond == "blind"
        and models_meta.get(mid, {}).get("tier") == "frontier"
        and v.get("f1") is not None
    ]
    min_light_f1 = min(light_atmos_f1s) if light_atmos_f1s else None
    max_frontier_blind_f1 = max(frontier_blind_f1s) if frontier_blind_f1s else None
    kc1_pass = (
        min_light_f1 is not None
        and max_frontier_blind_f1 is not None
        and min_light_f1 >= float(kc["kc1_lightweight_atmos_min_f1"])
        and min_light_f1 > max_frontier_blind_f1
    )

    # KC-2: Exact zero-overhead API-measured token reduction >= 3.0x (Gemini API models ONLY — no mixing!)
    api_ratios: list[float] = []
    api_ratio_detail: dict[str, float] = {}
    for mid, mcfg in models_meta.items():
        if mcfg.get("provider") != "gemini_api":
            continue
        imp = by_mc.get((mid, "imperative_raw"))
        atm = by_mc.get((mid, "atmos_visual_loop"))
        if imp and atm and imp.get("median_total_tokens", 0) > 0 and atm.get("median_total_tokens", 0) > 0:
            r = imp["median_total_tokens"] / atm["median_total_tokens"]
            api_ratios.append(r)
            api_ratio_detail[mid] = round(r, 3)
    median_ratio = round(statistics.median(api_ratios), 3) if api_ratios else 0.0
    kc2_pass = bool(api_ratios) and median_ratio >= float(kc["kc2_min_token_reduction_vs_imperative"])

    # KC-3: Clean-control FPR <= 0.10 across ALL models under atmos_visual_loop
    atmos_fprs = [
        float(v["false_positive_rate"])
        for (mid, cond), v in by_mc.items()
        if cond == "atmos_visual_loop" and v.get("false_positive_rate") is not None
    ]
    max_atmos_fpr = max(atmos_fprs) if atmos_fprs else 1.0
    kc3_pass = bool(atmos_fprs) and max_atmos_fpr <= float(kc["kc3_atmos_max_false_positive_rate"])

    # KC-4: Local headless atmos look median latency <= 300 ms
    look_med_ms = float(summary.get("look_latency_ms", {}).get("median_ms", 9999.0))
    kc4_pass = look_med_ms <= float(kc["kc4_look_median_latency_max_ms"])

    all_pass = bool(kc1_pass and kc2_pass and kc3_pass and kc4_pass)
    return {
        "overall_status": "PASS" if all_pass else "FAIL",
        "complete_runs": len(incomplete) == 0,
        "incomplete_groups": incomplete,
        "kc1_lightweight_atmos_f1": {
            "pass": kc1_pass,
            "min_lightweight_atmos_f1": round(min_light_f1, 4) if min_light_f1 is not None else None,
            "max_frontier_blind_f1": round(max_frontier_blind_f1, 4) if max_frontier_blind_f1 is not None else None,
            "threshold_f1": kc["kc1_lightweight_atmos_min_f1"],
        },
        "kc2_token_reduction": {
            "pass": kc2_pass,
            "token_source": "gemini_api_measured_only",
            "median_reduction_x": median_ratio,
            "per_model_ratios_x": api_ratio_detail,
            "threshold_x": kc["kc2_min_token_reduction_vs_imperative"],
        },
        "kc3_atmos_fpr": {
            "pass": kc3_pass,
            "max_atmos_fpr": round(max_atmos_fpr, 4),
            "threshold_fpr": kc["kc3_atmos_max_false_positive_rate"],
        },
        "kc4_look_latency": {
            "pass": kc4_pass,
            "median_ms": round(look_med_ms, 2),
            "threshold_ms": kc["kc4_look_median_latency_max_ms"],
        },
    }


def aggregate_results(trials: list[dict[str, Any]], look_latencies_ms: list[float], protocol: dict[str, Any]) -> dict[str, Any]:
    """Aggregate per-trial records into clean model x condition summary metrics."""
    a_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    b_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for tr in trials:
        key = (tr["model_id"], tr["condition"])
        if tr["track"] == "A":
            a_groups.setdefault(key, []).append(tr)
        else:
            b_groups.setdefault(key, []).append(tr)

    track_a_summary: dict[tuple[str, str], dict[str, Any]] = {}
    for key, items in sorted(a_groups.items()):
        valid = [it for it in items if it.get("call_ok")]
        n_valid = len(valid)
        if n_valid == 0:
            track_a_summary[key] = {
                "model_id": key[0],
                "condition": key[1],
                "n_total": len(items),
                "n_valid": 0,
                "parse_ok_count": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "precision": None,
                "recall": None,
                "f1": None,
                "exact_match_rate": None,
                "false_positive_rate": None,
                "median_total_tokens": None,
                "median_text_tokens": None,
                "median_image_tokens": None,
                "median_output_tokens": None,
                "median_latency_ms": None,
                "token_source": None,
            }
            continue

        tp = sum(it["grade"]["tp"] for it in valid)
        fp = sum(it["grade"]["fp"] for it in valid)
        fn = sum(it["grade"]["fn"] for it in valid)
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        clean_items = [it for it in valid if not it.get("is_defective")]
        fp_clean = sum(1 for it in clean_items if it["grade"]["false_positive_on_clean"])
        fpr = (fp_clean / len(clean_items)) if clean_items else None
        exact = sum(1 for it in valid if it["grade"]["exact_match"]) / n_valid
        parse_ok_cnt = sum(1 for it in valid if it["grade"].get("parse_ok", False))
        toks = [it["tokens"]["total"] for it in valid if it.get("tokens", {}).get("total", 0) > 0]
        text_toks = [it["tokens"]["text_prompt"] for it in valid if it.get("tokens")]
        img_toks = [it["tokens"]["image_prompt"] for it in valid if it.get("tokens")]
        out_toks = [it["tokens"]["output"] for it in valid if it.get("tokens")]
        lat_ms = [it["elapsed_ms"] for it in valid if it.get("elapsed_ms", 0) > 0]
        tok_src = next((it.get("token_source") for it in valid if it.get("token_source")), None)
        track_a_summary[key] = {
            "model_id": key[0],
            "condition": key[1],
            "n_total": len(items),
            "n_valid": n_valid,
            "parse_ok_count": parse_ok_cnt,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "exact_match_rate": round(exact, 4),
            "false_positive_rate": round(fpr, 4) if fpr is not None else None,
            "median_total_tokens": round(statistics.median(toks), 1) if toks else None,
            "median_text_tokens": round(statistics.median(text_toks), 1) if text_toks else None,
            "median_image_tokens": round(statistics.median(img_toks), 1) if img_toks else None,
            "median_output_tokens": round(statistics.median(out_toks), 1) if out_toks else None,
            "median_latency_ms": round(statistics.median(lat_ms), 1) if lat_ms else None,
            "token_source": tok_src,
        }

    track_b_summary: dict[tuple[str, str], dict[str, Any]] = {}
    for key, items in sorted(b_groups.items()):
        valid = [it for it in items if it.get("call_ok")]
        if not valid:
            track_b_summary[key] = {
                "model_id": key[0],
                "condition": key[1],
                "n_total": len(items),
                "n_valid": 0,
                "pass_rate": None,
                "mean_score": None,
                "median_total_tokens": None,
                "token_source": None,
            }
            continue
        n_pass = sum(1 for it in valid if it["grade"]["passed"])
        scores = [it["grade"]["score"] for it in valid]
        toks = [it["tokens"]["total"] for it in valid if it.get("tokens", {}).get("total", 0) > 0]
        tok_src = next((it.get("token_source") for it in valid if it.get("token_source")), None)
        track_b_summary[key] = {
            "model_id": key[0],
            "condition": key[1],
            "n_total": len(items),
            "n_valid": len(valid),
            "pass_rate": round(n_pass / len(valid), 4),
            "mean_score": round(statistics.mean(scores), 4),
            "median_total_tokens": round(statistics.median(toks), 1) if toks else None,
            "token_source": tok_src,
        }

    lat_summary = {
        "runs_ms": [round(x, 2) for x in look_latencies_ms],
        "median_ms": round(statistics.median(look_latencies_ms), 2) if look_latencies_ms else 0.0,
        "min_ms": round(min(look_latencies_ms), 2) if look_latencies_ms else 0.0,
        "max_ms": round(max(look_latencies_ms), 2) if look_latencies_ms else 0.0,
    }
    internal = {
        "track_a_by_model_condition": track_a_summary,
        "track_b_by_model_condition": track_b_summary,
        "look_latency_ms": lat_summary,
    }
    kc_eval = evaluate_kill_criteria(internal, protocol)
    return {
        "track_a": list(track_a_summary.values()),
        "track_b": list(track_b_summary.values()),
        "look_latency_ms": lat_summary,
        "kill_criteria": kc_eval,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run ATMOS Agentic Visual-Loop Benchmark.")
    ap.add_argument("--models", nargs="*", default=None, help="Subset of model IDs to run")
    ap.add_argument("--resume", action="store_true", help="Reuse cached completed trials from results.json")
    ap.add_argument("--out", type=Path, default=EVAL_DIR / "results.json")
    args = ap.parse_args(argv)

    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    proto_sha = _sha256_file(PROTOCOL_PATH)
    skill_sha = _sha256_file(SKILL_MD_PATH)
    ref_sha = _sha256_file(REFERENCE_MD_PATH)

    from benchmarks.agent_eval.generate_fixtures import generate_all_fixtures

    fixtures_dir = EVAL_DIR / "fixtures"
    manifest = generate_all_fixtures(fixtures_dir)
    renders_dir = EVAL_DIR / "cache_renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    # Clean stale non-opaque renders
    for stale_png in renders_dir.glob("a*.png"):
        stale_png.unlink(missing_ok=True)

    skill_text = SKILL_MD_PATH.read_text(encoding="utf-8")
    ref_text = REFERENCE_MD_PATH.read_text(encoding="utf-8")

    raw_size = int(protocol["settings"]["imperative_raw_image_size"])
    look_size = int(protocol["settings"]["atmos_look_image_size"])
    lat_reps = max(1, int(protocol["settings"].get("latency_repeats_per_fixture", 3)))

    track_a_assets: dict[str, dict[str, Any]] = {}
    look_latencies_ms: list[float] = []
    for item in manifest["track_a"]:
        tid = item["id"]  # opaque e.g. case_01
        sp = (REPO_ROOT / item["path"]).resolve()
        raw_png = renders_dir / f"{tid}_raw.png"
        look_png = renders_dir / f"{tid}_look.png"
        run_look(sp, out_png=raw_png, auto_style=False, check=False, layout="single", size=raw_size, view="iso")
        look_res = run_look(sp, out_png=look_png, auto_style=True, check=True, layout="2x2", size=look_size)
        rep_times: list[float] = []
        for _ in range(lat_reps):
            r_t = run_look(sp, out_png=look_png, auto_style=True, check=True, layout="2x2", size=look_size)
            rep_times.append(float(r_t["elapsed_ms"]))
        look_latencies_ms.append(statistics.median(rep_times))
        track_a_assets[tid] = {
            "struct_path": sp,
            "raw_png": raw_png,
            "look_png": look_png,
            "look_diag_json": json.dumps(look_res["diagnostics"], separators=(",", ":")),
        }

    track_b_assets: dict[str, dict[str, Any]] = {}
    for item in manifest["track_b"]:
        tid = item["id"]
        sp = (REPO_ROOT / item["input"]).resolve()
        raw_png = renders_dir / f"{tid}_raw.png"
        look_png = renders_dir / f"{tid}_look.png"
        run_look(sp, out_png=raw_png, auto_style=False, check=False, layout="single", size=raw_size, view="iso")
        look_res = run_look(sp, out_png=look_png, auto_style=True, check=True, layout="2x2", size=look_size)
        # Provide full geometry summary (nearest contacts, adsorbate indices) so both conditions know atom indices
        from atmos_studio.core.measurements import summarize_structure_geometry
        from atmos_studio.convert import convert_file

        with tempfile.TemporaryDirectory(prefix="atmos_b_meta_") as btd:
            n_b = convert_file(sp, Path(btd) / "b.json")
        geom_full = summarize_structure_geometry(
            n_b.get("symbols", []),
            n_b.get("positions", []),
            n_b.get("cell") if n_b.get("has_cell") else None,
        )
        insp_meta = {
            "input": item["input"],
            "system_class": look_res["system_class"],
            "formula": look_res["diagnostics"]["formula"],
            "n_atoms": look_res["diagnostics"]["n_atoms"],
            "geometry": geom_full,
        }
        track_b_assets[tid] = {
            "struct_path": sp,
            "raw_png": raw_png,
            "look_png": look_png,
            "inspect_json": json.dumps(insp_meta, separators=(",", ":")),
            "look_json": json.dumps(
                {"system_class": look_res["system_class"], "diagnostics": look_res["diagnostics"], "geometry": geom_full},
                separators=(",", ":"),
            ),
        }

    # Load cached trials safely (validate protocol/skill/ref hashes and preserve unselected models)
    trials_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    if args.resume and args.out.is_file():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        if (
            prev.get("protocol_sha256") == proto_sha
            and prev.get("skill_sha256") == skill_sha
            and prev.get("reference_sha256") == ref_sha
        ):
            for tr in prev.get("trials", []):
                if tr.get("call_ok"):
                    trials_by_key[(tr["track"], tr["task_id"], tr["model_id"], tr["condition"])] = tr
        else:
            print("WARNING: Protocol/SKILL/REFERENCE hash changed; ignoring stale resume cache.", file=sys.stderr)

    api_key = _load_gemini_key()
    claude_exe = _find_claude_exe()
    pacing_s = float(protocol["settings"]["gemini_pacing_s"])
    selected_models = [m for m in protocol["models"] if (not args.models or m["id"] in args.models)]

    last_gemini_ts = 0.0

    def _run_one(model_cfg: dict[str, Any], prompt: str, img: Path | None) -> dict[str, Any]:
        nonlocal last_gemini_ts
        prov = model_cfg["provider"]
        if prov == "gemini_api":
            if not api_key:
                return {"ok": False, "error": "Missing Gemini API key", "elapsed_ms": 0.0, "tokens": {}}
            wait = pacing_s - (time.monotonic() - last_gemini_ts)
            if wait > 0:
                time.sleep(wait)
            res = _call_gemini_api(
                model_cfg["id"],
                prompt,
                image_path=img,
                api_key=api_key,
                temperature=float(protocol["settings"]["temperature"]),
            )
            last_gemini_ts = time.monotonic()
            return res
        if prov == "claude_cli":
            if not claude_exe:
                return {"ok": False, "error": "claude.exe not found", "elapsed_ms": 0.0, "tokens": {}}
            return _call_claude_cli(model_cfg["cli_model"], prompt, image_path=img, claude_exe=claude_exe)
        return {"ok": False, "error": f"Unknown provider {prov}", "elapsed_ms": 0.0, "tokens": {}}

    def _save_incremental() -> None:
        ordered_trials = list(trials_by_key.values())
        summary = aggregate_results(ordered_trials, look_latencies_ms, protocol)
        payload = {
            "schema_version": "1.0",
            "protocol_sha256": proto_sha,
            "skill_sha256": skill_sha,
            "reference_sha256": ref_sha,
            "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "skill_md_bytes": len(skill_text.encode("utf-8")),
            "reference_md_bytes": len(ref_text.encode("utf-8")),
            "summary": summary,
            "trials": ordered_trials,
        }
        _atomic_write_json(args.out, payload)

    for model_cfg in selected_models:
        mid = model_cfg["id"]
        for cond in protocol["conditions"]:
            for item in manifest["track_a"]:
                tid = item["id"]
                ckey = ("A", tid, mid, cond)
                if ckey in trials_by_key:
                    continue
                assets = track_a_assets[tid]
                img = None if cond == "blind" else (assets["raw_png"] if cond == "imperative_raw" else assets["look_png"])
                prompt = _build_track_a_prompt(
                    cond,
                    assets["struct_path"],
                    tid,
                    skill_text=skill_text,
                    ref_text=ref_text,
                    look_diag_json=assets["look_diag_json"],
                )
                call = _run_one(model_cfg, prompt, img)
                parsed = _extract_json_object(call.get("raw_text", "")) if call.get("ok") else None
                grade = grade_track_a(parsed, item["expected_codes"])
                rec = {
                    "track": "A",
                    "task_id": tid,
                    "label_slug": item["label_slug"],
                    "is_defective": item["is_defective"],
                    "model_id": mid,
                    "model_tier": model_cfg["tier"],
                    "condition": cond,
                    "call_ok": bool(call.get("ok")),
                    "token_source": call.get("token_source"),
                    "error": call.get("error", ""),
                    "elapsed_ms": call.get("elapsed_ms", 0.0),
                    "tokens": call.get("tokens", {}),
                    "grade": grade,
                }
                trials_by_key[ckey] = rec
                print(
                    f"[A] {mid:22s} | {cond:17s} | {tid} ({item['label_slug']:18s}) | ok={rec['call_ok']} "
                    f"exact={grade['exact_match']} pred={grade['predicted']} exp={grade['expected']} tok={rec['tokens'].get('total', 0)}",
                    flush=True,
                )
                _save_incremental()

            for item in manifest["track_b"]:
                tid = item["id"]
                ckey = ("B", tid, mid, cond)
                if ckey in trials_by_key:
                    continue
                assets = track_b_assets[tid]
                img = None if cond == "blind" else (assets["raw_png"] if cond == "imperative_raw" else assets["look_png"])
                prompt = _build_track_b_prompt(
                    cond,
                    item,
                    skill_text=skill_text,
                    ref_text=ref_text,
                    inspect_json=assets["inspect_json"],
                    look_json=assets["look_json"],
                )
                call = _run_one(model_cfg, prompt, img)
                parsed = _extract_json_object(call.get("raw_text", "")) if call.get("ok") else None
                grade = grade_track_b(parsed, item["required_checks"], meta=item.get("meta"))
                rec = {
                    "track": "B",
                    "task_id": tid,
                    "label_slug": item["label_slug"],
                    "model_id": mid,
                    "model_tier": model_cfg["tier"],
                    "condition": cond,
                    "call_ok": bool(call.get("ok")),
                    "token_source": call.get("token_source"),
                    "error": call.get("error", ""),
                    "elapsed_ms": call.get("elapsed_ms", 0.0),
                    "tokens": call.get("tokens", {}),
                    "grade": grade,
                }
                trials_by_key[ckey] = rec
                print(
                    f"[B] {mid:22s} | {cond:17s} | {tid} ({item['label_slug']:20s}) | ok={rec['call_ok']} "
                    f"pass={grade['passed']} score={grade['score']:.2f} tok={rec['tokens'].get('total', 0)}",
                    flush=True,
                )
                _save_incremental()

    _save_incremental()
    final_data = json.loads(args.out.read_text(encoding="utf-8"))
    print("\n=== KILL CRITERIA SUMMARY ===")
    print(json.dumps(final_data["summary"]["kill_criteria"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
