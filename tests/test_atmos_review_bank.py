"""Unit & integration tests for the opt-in `atmos-review` skill, `review_bank.py` CLI, colleague bundle, and `--with-review` install."""

from __future__ import annotations

from datetime import date, timedelta
import getpass
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
REVIEW_SCRIPT = REPO_ROOT / "skills" / "atmos-review" / "scripts" / "review_bank.py"


def _load_review_bank_module():
    spec = importlib.util.spec_from_file_location("atmos_review_bank_mod", REVIEW_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestAtmosReviewBank(unittest.TestCase):
    def _run_cli(self, *args: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.pop("PYTHONIOENCODING", None)
        env.pop("ATMOS_REVIEWER", None)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [sys.executable, str(REVIEW_SCRIPT), *args],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
        )

    def test_package_mirrors_are_byte_identical(self) -> None:
        for rel in ("SKILL.md", "scripts/review_bank.py", "agents/openai.yaml"):
            src = REPO_ROOT / "skills" / "atmos-review" / rel
            dst = REPO_ROOT / "atmos_studio" / "skills" / "atmos-review" / rel
            self.assertTrue(src.is_file(), f"Missing {src}")
            self.assertTrue(dst.is_file(), f"Missing mirror {dst}")
            self.assertEqual(src.read_bytes(), dst.read_bytes(), f"Mirror drift: {rel}")

    def test_init_log_resolve_dedup_pipes_unicode_and_prune_candidates(self) -> None:
        rb = _load_review_bank_module()
        today = date.today()
        d0 = (today - timedelta(days=12)).isoformat()
        d1 = (today - timedelta(days=11)).isoformat()

        with tempfile.TemporaryDirectory(prefix="atmos_rb_") as td:
            tdp = Path(td)
            bank_p = tdp / "ATMOS_INDEX.md"
            cfg_p = tdp / "review_config.json"
            env = {"ATMOS_REVIEW_CONFIG": str(cfg_p), "ATMOS_REVIEW_BANK": "", "ATMOS_REVIEW_DROPBOX": ""}

            # Non-bank existing file must NOT be overwritten (fail-closed)
            notes_p = tdp / "notes.md"
            notes_p.write_text("# My personal notes\nDo not wipe me!\n", encoding="utf-8")
            r_refuse = self._run_cli("init", "--bank", str(notes_p), env_extra=env)
            self.assertEqual(r_refuse.returncode, 2)
            self.assertIn("Do not wipe me!", notes_p.read_text(encoding="utf-8"))

            r_init = self._run_cli("init", "--bank", str(bank_p), "--json", env_extra=env)
            self.assertEqual(r_init.returncode, 0, r_init.stderr)
            self.assertEqual(json.loads(r_init.stdout)["features"], len(rb.CANONICAL_FEATURES))

            # Literal pipes (`\|`), backslashes (`\`), Unicode `Å`/`—`, natural feature names & repeated features
            r_log1 = self._run_cli(
                "log",
                "--bank",
                str(bank_p),
                "--reviewer",
                "huiyeol",
                "--date",
                d0,
                "--context",
                r"Parafilm P2 — C:\temp\a\|b",
                "--workflow",
                "build",
                "--features",
                "polymer,atmos build polymer --density 0.8,sandwich,atmos look --check,compose",
                "--summary",
                r"max |r - r0| = 0.03 Å — path a\|b",
                "--finding",
                r"Bug|Must|polymer_builder|max \|r - r0\| > 0.12 Å on PCHE_PIB",
                "--finding",
                "Missing|Should|polymer_builder|Orthorhombic PE_crys lamella builder",
                "--finding",
                "Unused|Nice|watch|atmos watch unused in headless HPC workflow|Prune-Candidate|keep under observation",
                "--json",
                env_extra=env,
            )
            self.assertEqual(r_log1.returncode, 0, r_log1.stderr)
            d1_out = json.loads(r_log1.stdout)
            self.assertEqual(d1_out["ab_id"], "AB-01")
            self.assertTrue(d1_out["uid"].startswith("s_"))
            self.assertEqual(d1_out["af_ids"], ["AF-01", "AF-02", "AF-03"])
            # Repeated/aliased features deduped & mapped to canonical names (no custom rows)
            self.assertEqual(d1_out["features_logged"], ["build polymer", "build sandwich", "look", "compose"])
            self.assertNotIn("unknown_features", d1_out)

            parsed1 = rb.parse_bank_markdown(bank_p.read_text(encoding="utf-8"))
            self.assertEqual(parsed1.features["build polymer"].uses, 1)
            self.assertEqual(parsed1.sessions[0].summary, r"max |r - r0| = 0.03 Å — path a\|b")
            self.assertEqual(parsed1.findings[0].summary, "max |r - r0| > 0.12 Å on PCHE_PIB")

            # Reject compact non-hyphenated YYYYMMDD consistently across Python 3.10–3.13
            r_compact = self._run_cli(
                "log", "--bank", str(bank_p), "--workflow", "build", "--date", d1.replace("-", ""), env_extra=env
            )
            self.assertEqual(r_compact.returncode, 2)

            # Explicit Fixed status updates finding & records resolution date; piped UTF-8 output with Å/— works
            r_log2 = self._run_cli(
                "log",
                "--bank",
                str(bank_p),
                "--reviewer",
                "huiyeol",
                "--date",
                d1,
                "--workflow",
                "build",
                "--features",
                "build polymer",
                "--finding",
                r"Bug|Should|polymer_builder|max \|r - r0\| > 0.12 Å on PCHE_PIB|Fixed|PR #191",
                "--json",
                env_extra=env,
            )
            self.assertEqual(r_log2.returncode, 0, r_log2.stderr)
            parsed2 = rb.parse_bank_markdown(bank_p.read_text(encoding="utf-8"))
            self.assertEqual(parsed2.sessions[1].date_str, d1)
            self.assertEqual(len(parsed2.findings), 3)
            self.assertEqual(parsed2.findings[0].count, 2)
            self.assertEqual(parsed2.findings[0].priority, "Must")
            self.assertEqual(parsed2.findings[0].status, "Fixed")
            self.assertIn(d1, parsed2.findings[0].resolution)

            # Log 8 more clean recent sessions (total=10) -> 0-use features become Prune-Candidate (date-relative!)
            for idx in range(8):
                di = (today - timedelta(days=10 - idx)).isoformat()
                r_c = self._run_cli(
                    "log",
                    "--bank",
                    str(bank_p),
                    "--reviewer",
                    "huiyeol",
                    "--date",
                    di,
                    "--workflow",
                    "look",
                    "--features",
                    "look",
                    "--json",
                    env_extra=env,
                )
                self.assertEqual(r_c.returncode, 0, r_c.stderr)

            r_rep = self._run_cli("report", "--bank", str(bank_p), "--json", env_extra=env)
            self.assertEqual(r_rep.returncode, 0, r_rep.stderr)
            rep = json.loads(r_rep.stdout)
            self.assertEqual(rep["total_sessions"], 10)
            self.assertEqual(rep["fixed_count"], 1)
            self.assertEqual(len(rep["open_findings"]), 1)
            self.assertEqual(rep["open_findings"][0]["af_id"], "AF-02")
            self.assertIn("resolution", rep["open_findings"][0])
            self.assertEqual(len(rep["unused_findings"]), 1)
            self.assertEqual(rep["unused_findings"][0]["af_id"], "AF-03")
            self.assertIn("watch", rep["prune_candidates"])
            self.assertNotIn("look", rep["prune_candidates"])
            self.assertNotIn("build polymer", rep["prune_candidates"])

            # Explicit 90-day idle rule verified deterministically via ref_date
            parsed3 = rb.parse_bank_markdown(bank_p.read_text(encoding="utf-8"))
            parsed3.recompute_feature_statuses(ref_date=today + timedelta(days=120))
            self.assertEqual(parsed3.features["build polymer"].status, "Prune-Candidate")

    def test_dropbox_uid_sync_unicode_reviewers_anonymization_and_fault_isolation(self) -> None:
        today_s = date.today().isoformat()
        with tempfile.TemporaryDirectory(prefix="atmos_rb_sync_") as td:
            tdp = Path(td)
            hub_p = tdp / "hub" / "ATMOS_INDEX.md"
            dropbox = tdp / "onedrive_shared"
            dropbox.mkdir()
            cfg_p = tdp / "review_config.json"
            env = {"ATMOS_REVIEW_CONFIG": str(cfg_p), "ATMOS_REVIEW_BANK": "", "ATMOS_REVIEW_DROPBOX": ""}

            # 1. Maintainer logs with --also-dropbox, then syncs -> MUST NOT double-count own session!
            r_self = self._run_cli(
                "log",
                "--bank",
                str(hub_p),
                "--dropbox",
                str(dropbox),
                "--also-dropbox",
                "--reviewer",
                "huiyeol",
                "--date",
                today_s,
                "--workflow",
                "render",
                "--features",
                "render",
                "--json",
                env_extra=env,
            )
            self.assertEqual(r_self.returncode, 0, r_self.stderr)
            r_sync_self = self._run_cli("sync", "--bank", str(hub_p), "--dropbox", str(dropbox), "--json", env_extra=env)
            self.assertEqual(r_sync_self.returncode, 0, r_sync_self.stderr)
            ds_self = json.loads(r_sync_self.stdout)
            self.assertEqual(ds_self["new_sessions"], 0)
            self.assertEqual(ds_self["skipped_sessions"], 1)

            # 2. Non-ASCII Korean reviewers get distinct files (reviews/민수.md vs reviews/지연.md)
            #    and Windows paths with spaces / lowercase / escaped backslashes / D:\ / /scratch are all redacted
            mate1_bank = tdp / "mate1" / "review-bank.md"
            r_m1_local = self._run_cli(
                "log",
                "--bank",
                str(mate1_bank),
                "--reviewer",
                "민수",
                "--date",
                today_s,
                "--workflow",
                "look",
                "--features",
                "look",
                "--summary",
                "Local-only session before export",
                "--json",
                env_extra=env,
            )
            self.assertEqual(r_m1_local.returncode, 0, r_m1_local.stderr)

            r_m1 = self._run_cli(
                "log",
                "--bank",
                str(mate1_bank),
                "--dropbox",
                str(dropbox),
                "--also-dropbox",
                "--reviewer",
                "민수",
                "--date",
                today_s,
                "--context",
                r"C:\Users\minsu\OneDrive - PNU\unpublished\cat.cif",
                "--workflow",
                "mcp",
                "--features",
                "atmos_look,atmos_render",
                "--summary",
                r"c:\users\minsu\a.cif and C:\\Users\\minsu\\b.cif and D:\secret\x.vasp and /scratch/minsu/y.xyz minsu@lab.edu",
                "--finding",
                r"Improve|Should|render|Auto-crop clips -OH on C:\Users\minsu\OneDrive - PNU\slab.vasp",
                "--json",
                env_extra=env,
            )
            self.assertEqual(r_m1.returncode, 0, r_m1.stderr)
            db_m1 = Path(json.loads(r_m1.stdout)["dropbox_file"])
            self.assertEqual(db_m1.name, "민수.md")
            db_text = db_m1.read_text(encoding="utf-8")
            for leaked in ("OneDrive - PNU", "unpublished", "minsu@lab.edu", r"D:\secret", "/scratch/minsu", r"c:\users"):
                self.assertNotIn(leaked, db_text, f"Privacy leak: {leaked}")

            # 3. Export --to-dropbox merges by UID (adds the earlier local-only session without duplicating the synced one!)
            r_exp_db = self._run_cli(
                "export",
                "--bank",
                str(mate1_bank),
                "--dropbox",
                str(dropbox),
                "--to-dropbox",
                "--reviewer",
                "민수",
                "--json",
                env_extra=env,
            )
            self.assertEqual(r_exp_db.returncode, 0, r_exp_db.stderr)
            d_exp_db = json.loads(r_exp_db.stdout)
            self.assertEqual(d_exp_db["new_sessions"], 1)
            self.assertEqual(d_exp_db["skipped_sessions"], 1)

            # 4. Second Korean reviewer + OneDrive conflict copy of 민수.md
            mate2_bank = tdp / "mate2" / "review-bank.md"
            r_m2 = self._run_cli(
                "log",
                "--bank",
                str(mate2_bank),
                "--dropbox",
                str(dropbox),
                "--also-dropbox",
                "--reviewer",
                "지연",
                "--date",
                today_s,
                "--workflow",
                "compose",
                "--features",
                "compose,atmos_look",
                "--finding",
                "Bug|Must|compose|Legend overlaps title on 1x4 grid",
                "--json",
                env_extra=env,
            )
            self.assertEqual(r_m2.returncode, 0, r_m2.stderr)
            self.assertEqual(Path(json.loads(r_m2.stdout)["dropbox_file"]).name, "지연.md")
            # Cloud conflict copy must NOT cause duplicate sessions
            (dropbox / "reviews" / "민수-LAPTOP.md").write_text(db_m1.read_text(encoding="utf-8"), encoding="utf-8")

            # 5. One corrupt file in dropbox must NOT block valid colleagues; sync merges valid files and exits 1
            (dropbox / "reviews" / "corrupt.md").write_text("# broken\nnot a bank\n", encoding="utf-8")
            rs = self._run_cli("sync", "--bank", str(hub_p), "--dropbox", str(dropbox), "--json", env_extra=env)
            self.assertEqual(rs.returncode, 1)
            ds = json.loads(rs.stdout)
            self.assertEqual(ds["new_sessions"], 3)  # 민수 (2) + 지연 (1); conflict copy & self skipped!
            self.assertEqual(len(ds["errors"]), 1)
            self.assertIn("corrupt.md", ds["errors"][0]["file"])

            # Remove corrupt file -> re-sync is 100% idempotent (0 new, exit 0)
            (dropbox / "reviews" / "corrupt.md").unlink()
            rs2 = self._run_cli("sync", "--bank", str(hub_p), "--dropbox", str(dropbox), "--json", env_extra=env)
            self.assertEqual(rs2.returncode, 0, rs2.stderr)
            self.assertEqual(json.loads(rs2.stdout)["new_sessions"], 0)

            # 6. Implicit OS username anonymized to `anonymous` AND redacted from free text when exporting
            os_login = ""
            try:
                os_login = getpass.getuser().strip()
            except (KeyError, OSError):
                os_login = ""
            anon_bank = tdp / "anon.md"
            self._run_cli(
                "log",
                "--bank",
                str(anon_bank),
                "--workflow",
                "look",
                "--features",
                "look",
                "--summary",
                f"Run by {os_login or 'devuser'} on slab",
                env_extra=env,
            )
            r_anon = self._run_cli("export", "--bank", str(anon_bank), "--anonymize", env_extra=env)
            self.assertEqual(r_anon.returncode, 0, r_anon.stderr)
            self.assertIn("`anonymous`", r_anon.stdout)
            if len(os_login) >= 2 and os_login.lower() != "anonymous":
                self.assertNotIn(os_login, r_anon.stdout)
            # Explicit --reviewer on export remaps login-authored rows and still redacts OS login
            r_anon_remapped = self._run_cli(
                "export", "--bank", str(anon_bank), "--anonymize", "--reviewer", "colleague_alpha", env_extra=env
            )
            self.assertEqual(r_anon_remapped.returncode, 0, r_anon_remapped.stderr)
            self.assertIn("`colleague_alpha`", r_anon_remapped.stdout)
            if len(os_login) >= 2 and os_login.lower() != "colleague_alpha":
                self.assertNotIn(os_login, r_anon_remapped.stdout)

            # 6b. Drop-box writes without explicit reviewer fail closed (exit 2)
            r_no_rev_log = self._run_cli(
                "log",
                "--bank",
                str(tdp / "norev.md"),
                "--dropbox",
                str(dropbox),
                "--also-dropbox",
                "--workflow",
                "look",
                env_extra=env,
            )
            self.assertEqual(r_no_rev_log.returncode, 2)
            r_no_rev_exp = self._run_cli(
                "export",
                "--bank",
                str(anon_bank),
                "--dropbox",
                str(dropbox),
                "--to-dropbox",
                env_extra=env,
            )
            self.assertEqual(r_no_rev_exp.returncode, 2)

            # 7. --also-dropbox with missing dropbox dir fails BEFORE writing local bank (no partial duplicate!)
            fresh_local = tdp / "no_partial.md"
            r_missing_db = self._run_cli(
                "log",
                "--bank",
                str(fresh_local),
                "--dropbox",
                str(tdp / "nonexistent_onedrive"),
                "--also-dropbox",
                "--reviewer",
                "tester",
                "--workflow",
                "look",
                env_extra=env,
            )
            self.assertEqual(r_missing_db.returncode, 2)
            self.assertFalse(fresh_local.exists())

            # 7b. Late drop-box write failure saves local bank, prints recovery command, and exits 1
            late_local = tdp / "late_local.md"
            (dropbox / "reviews" / "blocked_mate.md").mkdir(parents=True, exist_ok=True)
            r_late_fail = self._run_cli(
                "log",
                "--bank",
                str(late_local),
                "--dropbox",
                str(dropbox),
                "--also-dropbox",
                "--reviewer",
                "blocked_mate",
                "--workflow",
                "look",
                "--json",
                env_extra=env,
            )
            self.assertEqual(r_late_fail.returncode, 1)
            late_d = json.loads(r_late_fail.stdout)
            self.assertFalse(late_d["ok"])
            self.assertEqual(late_d["ab_id"], "AB-01")
            self.assertIn("export --to-dropbox", late_d["recovery"])
            self.assertTrue(late_local.is_file())

            # 7c. Missing bank fails closed on report and export (exit 2)
            self.assertEqual(self._run_cli("report", "--bank", str(tdp / "missing_bank.md"), env_extra=env).returncode, 2)
            self.assertEqual(self._run_cli("export", "--bank", str(tdp / "missing_bank.md"), env_extra=env).returncode, 2)

            # 8. Corrupt review_config.json fails closed instead of silently wiping settings
            bad_cfg = tdp / "bad_config.json"
            bad_cfg.write_text("{not valid json", encoding="utf-8")
            r_bad_cfg = self._run_cli("config", env_extra={"ATMOS_REVIEW_CONFIG": str(bad_cfg)})
            self.assertEqual(r_bad_cfg.returncode, 2)

            # 9. Invalid date / finding / empty explicit reviewer fail closed
            self.assertEqual(
                self._run_cli("log", "--bank", str(hub_p), "--workflow", "look", "--date", "bad", env_extra=env).returncode,
                2,
            )
            self.assertEqual(
                self._run_cli(
                    "log", "--bank", str(hub_p), "--workflow", "look", "--finding", "Bogus|Must|x|y", env_extra=env
                ).returncode,
                2,
            )
            self.assertEqual(
                self._run_cli("log", "--bank", str(hub_p), "--workflow", "look", "--reviewer", "...", env_extra=env).returncode,
                2,
            )

    def test_anonymize_paths_unicode_line_seps_transactional_sync_and_triage_protection(self) -> None:
        rb = _load_review_bank_module()
        today_s = date.today().isoformat()

        # 1. Cross-platform path & email anonymization without corrupting scientific evidence (`0.12 eV/atom`)
        cases = [
            (
                r"C:\x\slab.vasp clips -OH at 0.12 eV/atom",
                ("slab.vasp", r"C:\x"),
                ("clips -OH at 0.12 eV/atom",),
            ),
            (
                r"C:\x\slab.vasp at 0.12 eV/atom",
                ("slab.vasp", r"C:\x"),
                ("at 0.12 eV/atom",),
            ),
            (
                "/Users/minsu/OneDrive - PNU/work clips -OH at 0.12 eV/atom",
                ("OneDrive - PNU", "/Users/minsu"),
                ("clips -OH at 0.12 eV/atom",),
            ),
            (
                "/Users/x/Library/CloudStorage/GoogleDrive-x@gmail.com/My Drive/unpublished/cat.cif failed",
                ("GoogleDrive", "x@gmail.com", "My Drive", "unpublished", "cat.cif"),
                ("failed",),
            ),
            (
                r"File C:\data\my secret.cif and \\server\share\dir\file.xyz and \\server\share ok",
                ("my secret.cif", "server", "share", "file.xyz"),
                ("File ", " ok"),
            ),
            (
                r"Facet C:\work\Al2O3(0001)\unpublished.cif and /home/minsu/Pt(111)/secret.cif and C:\Users\minsu/unpublished/cat.cif ok",
                ("Al2O3(0001)", "unpublished.cif", "Pt(111)", "secret.cif", "unpublished/cat.cif"),
                ("Facet ", " ok"),
            ),
            (
                "HPC /lustre/minsu/a.xyz /work/u/b.cif /project/p/c.vasp /root/k.txt ~/Parafilm/slab.cif done",
                ("/lustre", "/work", "/project", "/root", "~/Parafilm", "slab.cif"),
                ("HPC ", " done"),
            ),
            (
                "Paths /home01/u/run /data/exp /gpfs/work /c/Users/minsu/a.cif (C:\\Users\\minsu\\work_dir) done",
                ("/home01", "/data/exp", "/gpfs/work", "/c/Users", "work_dir"),
                ("(", ")", "done"),
            ),
            (
                "minsu@gmail.com으로 전달 및 minsu@pusan.ac.kr로 공유",
                ("minsu@gmail.com", "minsu@pusan.ac.kr", ".kr로"),
                ("<EMAIL>으로 전달 및 <EMAIL>로 공유",),
            ),
        ]
        for raw, forbidden, preserved in cases:
            cleaned = rb.anonymize_text(raw)
            for leak in forbidden:
                self.assertNotIn(leak, cleaned, f"Leaked {leak!r} in {cleaned!r} from {raw!r}")
            for keep in preserved:
                self.assertIn(keep, cleaned, f"Over-redacted {keep!r} in {cleaned!r} from {raw!r}")
        # Korean-particle-suffixed OS login redaction
        self.assertEqual(rb.anonymize_text("minsu가 실행함 (xminsu 유지)", redact_usernames=("minsu",)), "<USER>가 실행함 (xminsu 유지)")

        # 1b. End-to-end UNC path inside CLI --finding survives parser AND redacts in dropbox;
        #     corrupt config fails BEFORE writing even with explicit --bank and --reviewer;
        #     auto-summary does not slice emails in half; free-text workflow/status/custom features anonymize;
        #     lock respects timeout even with clock-skewed mtime; config --dropbox= clears value.
        with tempfile.TemporaryDirectory(prefix="atmos_rb_r3_") as td0:
            td0p = Path(td0)
            db0 = td0p / "db"
            db0.mkdir()
            cfg0 = td0p / "cfg.json"
            env0 = {"ATMOS_REVIEW_CONFIG": str(cfg0), "ATMOS_REVIEW_BANK": "", "ATMOS_REVIEW_DROPBOX": ""}
            b0 = td0p / "local.md"
            r_unc = self._run_cli(
                "log",
                "--bank",
                str(b0),
                "--dropbox",
                str(db0),
                "--also-dropbox",
                "--reviewer",
                "minsu",
                "--date",
                today_s,
                "--workflow",
                "look:~/secret/wf",
                "--status",
                "Blocked by minsu@lab.edu로",
                "--features",
                "look",
                "--finding",
                r"Bug|Must|look|crash on \\labnas\unpublished\cat.cif contact very_long_prefix_here_minsu@lab.edu",
                "--json",
                env_extra=env0,
            )
            self.assertEqual(r_unc.returncode, 0, r_unc.stderr)
            local_b0 = rb.parse_bank_markdown(b0.read_text(encoding="utf-8"))
            self.assertIn(r"\\labnas\unpublished\cat.cif", local_b0.findings[0].summary)
            db0_text = (db0 / "reviews" / "minsu.md").read_text(encoding="utf-8")
            for leak in ("labnas", "unpublished", "cat.cif", "minsu@lab.edu", "~/secret"):
                self.assertNotIn(leak, db0_text, f"Drop-box leaked {leak!r}")
            # Subsequent export --anonymize also leaves zero half-sliced email in auto-summary
            r_exp0 = self._run_cli("export", "--bank", str(b0), "--anonymize", "--reviewer", "minsu", env_extra=env0)
            self.assertEqual(r_exp0.returncode, 0, r_exp0.stderr)
            self.assertNotIn("minsu@lab", r_exp0.stdout)

            # Corrupt config fails BEFORE writing explicit --bank/--reviewer (no duplicate risk)
            bad_cfg0 = td0p / "bad_cfg.json"
            bad_cfg0.write_text("{broken", encoding="utf-8")
            untouched_bank = td0p / "never_created.md"
            r_corrupt_pre = self._run_cli(
                "log",
                "--bank",
                str(untouched_bank),
                "--reviewer",
                "minsu",
                "--workflow",
                "look",
                env_extra={"ATMOS_REVIEW_CONFIG": str(bad_cfg0), "ATMOS_REVIEW_BANK": "", "ATMOS_REVIEW_DROPBOX": ""},
            )
            self.assertEqual(r_corrupt_pre.returncode, 2)
            self.assertFalse(untouched_bank.exists())

            # config --dropbox= clears dropbox cleanly (PowerShell 5.1 safe)
            self.assertEqual(self._run_cli("config", "--dropbox", str(db0), env_extra=env0).returncode, 0)
            self.assertEqual(self._run_cli("config", "--dropbox=", env_extra=env0).returncode, 0)
            self.assertIsNone(json.loads(self._run_cli("config", "--json", env_extra=env0).stdout)["dropbox"])

            # _bank_lock respects timeout_s without busy-spinning even on clock-skewed old mtime + fresh token timestamp
            import time as _time

            lock_target = td0p / "locked.md"
            lock_file = td0p / ".locked.md.lock"
            lock_file.write_text(f"99999:tok:{_time.time():.6f}\n", encoding="ascii")
            old_t = _time.time() - 3600.0
            os.utime(lock_file, (old_t, old_t))
            with self.assertRaises(TimeoutError):
                with rb._bank_lock(lock_target, timeout_s=0.12, stale_s=60.0):
                    pass

        # 2. Unicode line separators (\u2028, \v) never split Markdown table rows
        with tempfile.TemporaryDirectory(prefix="atmos_rb_edge_") as td:
            tdp = Path(td)
            cfg_p = tdp / "cfg.json"
            env = {"ATMOS_REVIEW_CONFIG": str(cfg_p), "ATMOS_REVIEW_BANK": "", "ATMOS_REVIEW_DROPBOX": ""}
            hub_p = tdp / "hub.md"

            r_sep = self._run_cli(
                "log",
                "--bank",
                str(hub_p),
                "--reviewer",
                "huiyeol",
                "--date",
                today_s,
                "--workflow",
                "look",
                "--features",
                "look",
                "--summary",
                "Line1\u2028Line2\vLine3",
                "--finding",
                "Bug|Must|look|Clips top slab",
                "--json",
                env_extra=env,
            )
            self.assertEqual(r_sep.returncode, 0, r_sep.stderr)
            parsed = rb.parse_bank_markdown(hub_p.read_text(encoding="utf-8"))
            self.assertEqual(len(parsed.sessions), 1)
            self.assertEqual(parsed.sessions[0].summary, "Line1 Line2 Line3")

            # 3. Transactional sync: mid-file error (empty finding summary) must NOT leak partial session UID into hub
            bad_remote = tdp / "bad_remote.md"
            bad_md = rb.render_bank_markdown(rb.ReviewBank())
            bad_md = bad_md.replace(
                "| :-: | :-: | :-: | :-: | :--- | :-: | :--- | :--- | :-: |\n",
                f"| :-: | :-: | :-: | :-: | :--- | :-: | :--- | :--- | :-: |\n"
                f"| `AB-01` | `s_trans00001` | {today_s} | `minsu` | ctx | `look` | `look` | sum | Reviewed |\n",
            ).replace(
                "| :-: | :-: | :-: | :-: | :-: | :--- | :--- | :--- | :--- |\n",
                "| :-: | :-: | :-: | :-: | :-: | :--- | :--- | :--- | :--- |\n"
                "| `AF-01` | `Bug` | `Must` | `Open` | 1 | `look` |  | `AB-01` |  |\n",
            )
            bad_remote.write_text(bad_md, encoding="utf-8")
            r_tx_fail = self._run_cli("sync", "--bank", str(hub_p), "--file", str(bad_remote), "--json", env_extra=env)
            self.assertEqual(r_tx_fail.returncode, 1)
            self.assertEqual(json.loads(r_tx_fail.stdout)["new_sessions"], 0)
            self.assertEqual(len(rb.parse_bank_markdown(hub_p.read_text(encoding="utf-8")).sessions), 1)

            # Fix the empty finding summary -> re-sync imports BOTH session and finding cleanly
            fixed_md = bad_md.replace(
                "| `AF-01` | `Bug` | `Must` | `Open` | 1 | `look` |  | `AB-01` |  |",
                "| `AF-01` | `Bug` | `Must` | `Wontfix` | 1 | `look` | Clips top slab | `AB-01` | remote ignored |",
            )
            bad_remote.write_text(fixed_md, encoding="utf-8")
            r_tx_ok = self._run_cli("sync", "--bank", str(hub_p), "--file", str(bad_remote), "--json", env_extra=env)
            self.assertEqual(r_tx_ok.returncode, 0, r_tx_ok.stderr)
            d_tx_ok = json.loads(r_tx_ok.stdout)
            self.assertEqual(d_tx_ok["new_sessions"], 1)
            self.assertEqual(d_tx_ok["findings_merged"], 1)

            # 4. Sync triage protection: remote Wontfix must NOT close Open hub finding AF-01
            hub_after = rb.parse_bank_markdown(hub_p.read_text(encoding="utf-8"))
            self.assertEqual(hub_after.findings[0].status, "Open")
            self.assertEqual(hub_after.findings[0].count, 2)

            # 5. Re-resolving a reopened finding replaces stale [YYYY-MM-DD] prefix with today's date
            hub_after.findings[0].status = "Open"
            hub_after.findings[0].resolution = "[2025-01-01] old fix"
            rb.save_bank(hub_p, hub_after)
            r_res = self._run_cli(
                "resolve", "--bank", str(hub_p), "--af-id", "AF-01", "--status", "Fixed", "--note", "PR #200", "--json", env_extra=env
            )
            self.assertEqual(r_res.returncode, 0, r_res.stderr)
            res_out = json.loads(r_res.stdout)
            self.assertEqual(res_out["resolution"], f"[{today_s}] PR #200")
            self.assertNotIn("2025-01-01", res_out["resolution"])

    def test_colleague_bundle_export_and_one_click_install(self) -> None:
        from atmos_studio.cli import main as atmos_cli_main

        rb = _load_review_bank_module()
        with tempfile.TemporaryDirectory(prefix="atmos_bundle_") as td:
            tdp = Path(td)
            zip_p = tdp / "atmos-review-bundle.zip"
            shared_dir = tdp / "shared_drive"
            shared_dir.mkdir()
            fake_home = tdp / "colleague_home"
            cfg_p = tdp / "colleague_cfg.json"

            # Conflicting CLI flags fail closed with exit 2
            self.assertEqual(atmos_cli_main(["install-skill", "--default-dropbox", str(shared_dir)]), 2)
            self.assertEqual(atmos_cli_main(["install-skill", "--export-bundle", str(zip_p), "--dest", str(tdp / "d")]), 2)
            self.assertEqual(atmos_cli_main(["install-skill", "--export-bundle", str(zip_p), "--with-review"]), 2)
            self.assertEqual(atmos_cli_main(["install-skill", "--export-bundle", str(zip_p), "--target", "codex"]), 2)

            # Export bundle via `atmos install-skill --export-bundle`
            rc = atmos_cli_main(["install-skill", "--export-bundle", str(zip_p), "--default-dropbox", str(shared_dir)])
            self.assertEqual(rc, 0)
            self.assertTrue(zip_p.is_file())

            with zipfile.ZipFile(zip_p, "r") as zf:
                names = set(zf.namelist())
                for req in (
                    "atmos-review/SKILL.md",
                    "atmos-review/scripts/review_bank.py",
                    "atmos-review/agents/openai.yaml",
                    "install.py",
                    "install.ps1",
                    "install.sh",
                    "README.md",
                ):
                    self.assertIn(req, names)
                # Executable bits set on POSIX scripts inside zip
                self.assertEqual((zf.getinfo("install.sh").external_attr >> 16) & 0o777, 0o755)
                self.assertEqual((zf.getinfo("install.py").external_attr >> 16) & 0o777, 0o755)
                # Maintainer home path collapsed to portable ~/...
                inst_src = zf.read("install.py").decode("utf-8")
                if shared_dir.resolve().is_relative_to(Path.home().resolve()):
                    self.assertIn('"~/', inst_src)
                unpack_dir = tdp / "unpacked"
                zf.extractall(unpack_dir)

            # Run bundled install.py without PYTHONIOENCODING (tests UTF-8 reconfigure + Antigravity plugin.json)
            env = dict(os.environ)
            env.pop("PYTHONIOENCODING", None)
            env.pop("ATMOS_REVIEWER", None)
            env["ATMOS_REVIEW_CONFIG"] = str(cfg_p)
            env["ATMOS_REVIEW_BANK"] = ""
            env["ATMOS_REVIEW_DROPBOX"] = ""
            proc = subprocess.run(
                [sys.executable, str(unpack_dir / "install.py"), "--home", str(fake_home), "--reviewer", "민수"],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            ag_plug = fake_home / ".gemini" / "config" / "plugins" / "atmos-studio"
            self.assertTrue((ag_plug / "plugin.json").is_file())
            self.assertTrue((ag_plug / "skills" / "atmos-review" / "SKILL.md").is_file())
            self.assertTrue((fake_home / ".claude" / "skills" / "atmos-review" / "scripts" / "review_bank.py").is_file())
            self.assertTrue((fake_home / ".codex" / "skills" / "atmos-review" / "agents" / "openai.yaml").is_file())
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            self.assertEqual(cfg["reviewer"], "민수")
            self.assertEqual(Path(cfg["dropbox"]), shared_dir.resolve())

            # Missing DEFAULT_DROPBOX warns without failing AND still saves --reviewer
            zip_missing_db = tdp / "bundle_missing_db.zip"
            rb.export_colleague_bundle(zip_missing_db, default_dropbox="~/nonexistent_atmos_shared_xyz_999")
            unpack2 = tdp / "unpacked2"
            with zipfile.ZipFile(zip_missing_db, "r") as zf:
                zf.extractall(unpack2)
            cfg_p2 = tdp / "cfg2.json"
            env2 = dict(env, ATMOS_REVIEW_CONFIG=str(cfg_p2))
            proc2 = subprocess.run(
                [sys.executable, str(unpack2 / "install.py"), "--home", str(tdp / "home2"), "--reviewer", "지연"],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env2,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stderr)
            self.assertIn("NOTE: Default drop-box", proc2.stderr)
            cfg2 = json.loads(cfg_p2.read_text(encoding="utf-8"))
            self.assertEqual(cfg2["reviewer"], "지연")
            self.assertNotIn("dropbox", cfg2)

            # Source skill_dir lacking agents/openai.yaml falls back to embedded default YAML
            bare_src = tdp / "bare_skill"
            (bare_src / "scripts").mkdir(parents=True)
            shutil.copy2(REPO_ROOT / "skills" / "atmos-review" / "SKILL.md", bare_src / "SKILL.md")
            shutil.copy2(REVIEW_SCRIPT, bare_src / "scripts" / "review_bank.py")
            zip_fallback = tdp / "bundle_fallback.zip"
            rb.export_colleague_bundle(zip_fallback, skill_dir=bare_src)
            with zipfile.ZipFile(zip_fallback, "r") as zf:
                self.assertIn("atmos-review/agents/openai.yaml", zf.namelist())
                self.assertIn("ATMOS Review", zf.read("atmos-review/agents/openai.yaml").decode("utf-8"))

            # Marker-gated sibling drop-box auto-detection (SMB / Mac Studio shared folder without --dropbox)
            # Precedence: explicit --dropbox > sibling marker > DEFAULT_DROPBOX
            shared_root = tdp / "lab_share" / "Atmos_Review"
            (shared_root / "reviews").mkdir(parents=True)
            (shared_root / "reviews" / ".atmos-review-dropbox").write_text("atmos-review-dropbox\n", encoding="utf-8")
            with zipfile.ZipFile(zip_p, "r") as zf:
                zf.extractall(shared_root / "bundle")
            # 1) Sibling marker overrides DEFAULT_DROPBOX (`shared_dir`)
            cfg_auto = tdp / "cfg_auto.json"
            proc_auto = subprocess.run(
                [sys.executable, str(shared_root / "bundle" / "install.py"), "--home", str(tdp / "home_auto"), "--reviewer", "minsu"],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=dict(env, ATMOS_REVIEW_CONFIG=str(cfg_auto)),
            )
            self.assertEqual(proc_auto.returncode, 0, proc_auto.stderr)
            self.assertEqual(Path(json.loads(cfg_auto.read_text(encoding="utf-8"))["dropbox"]), shared_root.resolve())

            # 2) Explicit --dropbox overrides sibling marker
            explicit_db = tdp / "explicit_override_db"
            explicit_db.mkdir()
            cfg_override = tdp / "cfg_override.json"
            proc_ovr = subprocess.run(
                [
                    sys.executable,
                    str(shared_root / "bundle" / "install.py"),
                    "--home",
                    str(tdp / "home_ovr"),
                    "--reviewer",
                    "minsu",
                    "--dropbox",
                    str(explicit_db),
                ],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=dict(env, ATMOS_REVIEW_CONFIG=str(cfg_override)),
            )
            self.assertEqual(proc_ovr.returncode, 0, proc_ovr.stderr)
            self.assertEqual(Path(json.loads(cfg_override.read_text(encoding="utf-8"))["dropbox"]), explicit_db.resolve())
            self.assertTrue((explicit_db / "reviews" / ".atmos-review-dropbox").is_file())

            # 3) Unmarked sibling reviews/ folder must NOT be auto-detected as drop-box
            unrelated_root = tdp / "unrelated_parent"
            (unrelated_root / "reviews").mkdir(parents=True)
            with zipfile.ZipFile(zip_fallback, "r") as zf:
                zf.extractall(unrelated_root / "bundle")
            cfg_unmarked = tdp / "cfg_unmarked.json"
            proc_unmarked = subprocess.run(
                [sys.executable, str(unrelated_root / "bundle" / "install.py"), "--home", str(tdp / "home_unmarked"), "--reviewer", "minsu"],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=dict(env, ATMOS_REVIEW_CONFIG=str(cfg_unmarked)),
            )
            self.assertEqual(proc_unmarked.returncode, 0, proc_unmarked.stderr)
            self.assertNotIn("dropbox", json.loads(cfg_unmarked.read_text(encoding="utf-8")))

            # 3b) Flat drop-box (`<dir>/*.md` without `reviews/`) is preserved across `config --dropbox` + `sync`
            flat_db = tdp / "flat_dropbox"
            flat_db.mkdir()
            rb_flat = rb.ReviewBank()
            rb_flat.sessions.append(
                rb.SessionRow(
                    ab_id="AB-01",
                    uid="s_flat000001",
                    date_str=date.today().isoformat(),
                    reviewer="minsu",
                    context="flat_ctx",
                    workflow="look",
                    features=["look"],
                    summary="flat dropbox entry",
                )
            )
            rb.save_bank(flat_db / "minsu.md", rb_flat)
            cfg_flat = tdp / "cfg_flat.json"
            hub_flat = tdp / "hub_flat.md"
            env_flat = {"ATMOS_REVIEW_CONFIG": str(cfg_flat), "ATMOS_REVIEW_BANK": "", "ATMOS_REVIEW_DROPBOX": ""}
            self.assertEqual(self._run_cli("config", "--dropbox", str(flat_db), env_extra=env_flat).returncode, 0)
            self.assertFalse((flat_db / "reviews").exists())
            r_flat_sync = self._run_cli("sync", "--bank", str(hub_flat), "--json", env_extra=env_flat)
            self.assertEqual(r_flat_sync.returncode, 0, r_flat_sync.stderr)
            self.assertEqual(json.loads(r_flat_sync.stdout)["new_sessions"], 1)

            # 4) install.sh discovery order, pure LF bytes, error message, and bash syntax check
            sh_bytes = (shared_root / "bundle" / "install.sh").read_bytes()
            self.assertNotIn(b"\r", sh_bytes)
            sh_text = sh_bytes.decode("utf-8")
            self.assertIn('PATH_PY="$(command -v python3 || true)"', sh_text)
            self.assertLess(sh_text.index('"$PATH_PY" != "/usr/bin/python3"'), sh_text.index("/opt/homebrew/bin/python3"))
            self.assertLess(sh_text.index("/opt/homebrew/bin/python3"), sh_text.index("/usr/local/bin/python3"))
            self.assertIn("/opt/homebrew/bin/python3, /usr/local/bin/python3", sh_text)
            bash_bin = shutil.which("bash")
            if bash_bin:
                proc_sh_syn = subprocess.run(
                    [bash_bin, "-n"],
                    input=sh_bytes,
                    check=False,
                    capture_output=True,
                )
                self.assertEqual(proc_sh_syn.returncode, 0, proc_sh_syn.stderr.decode("utf-8", errors="replace"))

            # Windows PowerShell wrapper install.ps1 works from a parent working directory via $PSScriptRoot
            if sys.platform == "win32" and shutil.which("powershell"):
                cfg_ps = tdp / "cfg_ps.json"
                env_ps = dict(env, ATMOS_REVIEW_CONFIG=str(cfg_ps))
                proc_ps = subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-File",
                        str(unpack_dir / "install.ps1"),
                        "-Target",
                        "codex",
                        "-Reviewer",
                        "minsu",
                        "-Dropbox",
                        str(shared_dir),
                        "-HomeDir",
                        str(tdp / "home_ps"),
                    ],
                    cwd=str(tdp),
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    env=env_ps,
                )
                self.assertEqual(proc_ps.returncode, 0, proc_ps.stderr)
                self.assertTrue((tdp / "home_ps" / ".codex" / "skills" / "atmos-review" / "SKILL.md").is_file())

    def test_install_agent_skills_with_review_opt_in(self) -> None:
        from atmos_studio.cli import build_parser, install_agent_skills

        parser = build_parser()
        args = parser.parse_args(["install-skill", "--target", "all", "--with-review"])
        self.assertTrue(args.with_review)

        with tempfile.TemporaryDirectory(prefix="atmos_inst_rev_") as td:
            fake_home = Path(td) / "home"
            # Default (with_review=False) does NOT install atmos-review
            install_agent_skills(target="all", home_dir=fake_home, with_review=False)
            self.assertFalse((fake_home / ".gemini" / "config" / "plugins" / "atmos-studio" / "skills" / "atmos-review").exists())
            self.assertFalse((fake_home / ".claude" / "skills" / "atmos-review").exists())
            self.assertFalse((fake_home / ".codex" / "skills" / "atmos-review").exists())

            # Opt-in (with_review=True) installs atmos-review + scripts/review_bank.py everywhere
            install_agent_skills(target="all", home_dir=fake_home, with_review=True)
            ag_rev = fake_home / ".gemini" / "config" / "plugins" / "atmos-studio" / "skills" / "atmos-review"
            cl_rev = fake_home / ".claude" / "skills" / "atmos-review"
            cx_rev = fake_home / ".codex" / "skills" / "atmos-review"
            for d in (ag_rev, cl_rev, cx_rev):
                self.assertTrue((d / "SKILL.md").is_file(), f"Missing SKILL.md in {d}")
                self.assertTrue((d / "scripts" / "review_bank.py").is_file(), f"Missing review_bank.py in {d}")
            self.assertTrue((cx_rev / "agents" / "openai.yaml").is_file())

            custom_dest = Path(td) / "custom"
            install_agent_skills(dest_dir=custom_dest, with_review=True)
            self.assertTrue((custom_dest / "atmos-review" / "SKILL.md").is_file())
            self.assertTrue((custom_dest / "atmos-review" / "scripts" / "review_bank.py").is_file())


if __name__ == "__main__":
    unittest.main()
