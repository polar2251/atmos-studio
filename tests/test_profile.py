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
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout)
            self.assertEqual(out["profile"]["research_topic"], "Pt(111) electrocatalysis")
            self.assertTrue((Path(td) / ".atmos-profile.json").is_file())


if __name__ == "__main__":
    unittest.main()
