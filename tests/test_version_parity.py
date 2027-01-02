"""Release metadata must report one version everywhere (package, pyproject, plugin, citation, Zenodo)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import unittest

from atmos_studio import __version__

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestVersionParity(unittest.TestCase):
    def test_release_metadata_matches_package_version(self) -> None:
        self.assertRegex(__version__, r"^\d+\.\d+\.\d+$")
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, flags=re.MULTILINE)
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), __version__)
        plugin = json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(plugin["version"], __version__)
        zenodo = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
        self.assertEqual(zenodo["version"], __version__)
        cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        m_cff = re.search(r'^version:\s*"([^"]+)"', cff, flags=re.MULTILINE)
        self.assertIsNotNone(m_cff)
        self.assertEqual(m_cff.group(1), __version__)
        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertIn(f"## [{__version__}]", changelog)
        for rel_doc in ("README.md", "docs/README.md", "docs/OVERVIEW.md", "docs/GLOSSARY.md"):
            head = (REPO_ROOT / rel_doc).read_text(encoding="utf-8").splitlines()[:12]
            self.assertIn(f"v{__version__}", "\n".join(head), f"{rel_doc} header missing v{__version__}")
        rb_src = (REPO_ROOT / "skills" / "atmos-review" / "scripts" / "review_bank.py").read_text(encoding="utf-8")
        m_rb = re.search(r'^BUNDLE_VERSION\s*=\s*"([^"]+)"', rb_src, flags=re.MULTILINE)
        assert m_rb is not None
        self.assertEqual(m_rb.group(1), __version__)


if __name__ == "__main__":
    unittest.main()
