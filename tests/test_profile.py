"""Unit tests for Research Profile memory, length caps, local overrides, and preference learning."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from atmos_studio.core.profile import (
    MAX_PROFILE_PROMPT_CHARS,
    _FIELD_MAX_CHARS,
    _normalize_profile,
    effective_gui_mode,
    format_profile_prompt_block,
    has_research_profile_content,
    load_research_profile,
    record_preference_event,
    reset_learned_preferences,
    save_research_profile,
    summarize_learned_preferences,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestResearchProfile(unittest.TestCase):
    def test_length_caps_and_prompt_budget(self) -> None:
        raw = {
            "research_topic": "Battery " * 50,
            "target_journal": "Nature Materials " * 20,
            "preferred_backdrop": "white",
            "preferred_palette": "tol_muted",
            "preferred_style_notes": "Clean translucent polyhedra " * 40,
            "language": "ko",
            "custom_instructions": "Keep scale bar crisp and focus active site " * 40,
        }
        norm = _normalize_profile(raw)
        for field, cap in _FIELD_MAX_CHARS.items():
            self.assertLessEqual(len(norm[field]), cap, f"{field} exceeded {cap}")
        self.assertEqual(norm["preferred_backdrop"], "White")
        self.assertEqual(norm["preferred_palette"], "tol_muted")
        self.assertEqual(norm["language"], "ko")

        block = format_profile_prompt_block(norm)
        self.assertTrue(has_research_profile_content(norm))
        self.assertLessEqual(len(block), MAX_PROFILE_PROMPT_CHARS)
        self.assertIn("USER RESEARCH PROFILE", block)

    def test_global_plus_local_override_and_preference_learning(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_prof_") as td:
            td_p = Path(td)
            global_p = td_p / "global_profile.json"
            proj_dir = td_p / "study_a"
            proj_dir.mkdir()
            local_p = proj_dir / ".atmos-profile.json"

            save_research_profile(
                {
                    "research_topic": "Layered oxide cathodes",
                    "target_journal": "Nature Materials",
                    "preferred_backdrop": "White",
                    "language": "ko",
                },
                target_path=global_p,
            )
            save_research_profile(
                {"target_journal": "ACS Catalysis", "preferred_palette": "okabe_ito"},
                target_path=local_p,
            )

            merged = load_research_profile(global_path=global_p, project_dir=proj_dir)
            self.assertEqual(merged["research_topic"], "Layered oxide cathodes")
            self.assertEqual(merged["target_journal"], "ACS Catalysis")
            self.assertEqual(merged["preferred_backdrop"], "White")
            self.assertEqual(merged["preferred_palette"], "okabe_ito")

            # Record preference events and verify learned summary
            for _ in range(3):
                record_preference_event(
                    {"backdrop": "Dark", "palette": "tol_muted", "polyhedra": True, "director_outcome": "kept"},
                    target_path=global_p,
                )
            reloaded = load_research_profile(global_path=global_p)
            learned = summarize_learned_preferences(reloaded)
            self.assertTrue(learned["has_data"])
            self.assertEqual(learned["preferred"]["backdrop"], "Dark")
            self.assertEqual(learned["preferred"]["palette"], "tol_muted")
            self.assertEqual(learned["preferred"]["polyhedra"], "on")
            self.assertIn("backdrop=Dark", learned["summary_line"])

            # Reset clears learned stats while keeping explicit fields
            after_reset = reset_learned_preferences(target_path=global_p)
            self.assertEqual(after_reset["research_topic"], "Layered oxide cathodes")
            self.assertFalse(summarize_learned_preferences(after_reset)["has_data"])

    def test_cli_profile_local_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_prof_cli_") as td:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "atmos_studio.cli",
                    "profile",
                    "--project-dir",
                    td,
                    "--local",
                    "--topic",
                    "Pt(111) electrocatalysis",
                    "--journal",
                    "JACS",
                    "--lang",
                    "ko",
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout)
            self.assertEqual(out["profile"]["research_topic"], "Pt(111) electrocatalysis")
            self.assertTrue((Path(td) / ".atmos-profile.json").is_file())

    def test_gui_mode_defaults_inheritance_and_cli_override(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_prof_gui_") as td:
            td_p = Path(td)
            global_p = td_p / "global_profile.json"
            proj_dir = td_p / "batch_folder"
            proj_dir.mkdir()
            local_p = proj_dir / ".atmos-profile.json"

            # Default auto resolves to headless; has_research_profile_content ignores auto
            default_prof = load_research_profile(global_path=global_p)
            self.assertEqual(effective_gui_mode(default_prof), "headless")
            self.assertFalse(has_research_profile_content({"gui_mode": "auto"}))
            self.assertTrue(has_research_profile_content({"gui_mode": "headless"}))

            # on_request and invalid global value normalization
            self.assertEqual(effective_gui_mode(_normalize_profile({"gui_mode": "on_request"})), "on_request")
            self.assertIn(
                "Preferred GUI launch mode: on_request",
                format_profile_prompt_block(_normalize_profile({"gui_mode": "on_request"})),
            )
            bad_norm = _normalize_profile({"gui_mode": "always"})
            self.assertEqual(bad_norm["gui_mode"], "auto")
            self.assertEqual(effective_gui_mode(bad_norm), "headless")

            # Global on_edit is preserved when local profile leaves gui_mode at default auto
            save_research_profile({"gui_mode": "on_edit"}, target_path=global_p)
            save_research_profile({"target_journal": "JCIM"}, target_path=local_p)
            merged = load_research_profile(global_path=global_p, project_dir=proj_dir)
            self.assertEqual(effective_gui_mode(merged), "on_edit")
            self.assertIn("Preferred GUI launch mode: on_edit", format_profile_prompt_block(merged))

            # Invalid explicit local gui_mode fails closed to headless (never falls open to global on_edit)
            bad_local_dir = td_p / "typo_folder"
            bad_local_dir.mkdir()
            (bad_local_dir / ".atmos-profile.json").write_text('{"gui_mode":"off"}', encoding="utf-8")
            with self.assertLogs("atmos_studio.core.profile", level="WARNING"):
                merged_bad = load_research_profile(global_path=global_p, project_dir=bad_local_dir)
            self.assertEqual(merged_bad["gui_mode"], "headless")
            self.assertEqual(effective_gui_mode(merged_bad), "headless")

            # Explicit local headless overrides global on_edit while preserving sibling local fields
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "atmos_studio.cli",
                    "profile",
                    "--project-dir",
                    str(proj_dir),
                    "--local",
                    "--gui-mode",
                    "headless",
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            cli_payload = json.loads(proc.stdout)
            self.assertEqual(cli_payload["profile"]["gui_mode"], "headless")
            merged2 = load_research_profile(global_path=global_p, project_dir=proj_dir)
            self.assertEqual(merged2["gui_mode"], "headless")
            self.assertEqual(merged2["target_journal"], "JCIM")
            self.assertEqual(effective_gui_mode(merged2), "headless")

            # Plain-text CLI output also prints GUI mode
            proc_txt = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "atmos_studio.cli",
                    "profile",
                    "--project-dir",
                    str(proj_dir),
                    "--local",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(proc_txt.returncode, 0, proc_txt.stderr)
            self.assertIn("GUI mode:", proc_txt.stdout)
            self.assertIn("headless", proc_txt.stdout)


if __name__ == "__main__":
    unittest.main()
