"""Unit tests for UI-agnostic atmos_studio.core modules."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import unittest

from atmos_studio import core


class TestCoreModules(unittest.TestCase):
    def test_core_import_is_ui_and_ase_free(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, atmos_studio.core\n"
                    "for prefix in ('tkinter', 'PySide6', 'OpenGL', 'atmos_studio.qt_gui', 'atmos_studio.gui', 'ase'):\n"
                    "    assert not any(m == prefix or m.startswith(prefix + '.') for m in sys.modules), prefix\n"
                    "print('CORE_CLEAN_OK')"
                ),
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("CORE_CLEAN_OK", proc.stdout)

    def test_undo_history_lifecycle_and_dedup(self) -> None:
        h = core.UndoHistory(max_depth=3)
        self.assertFalse(h.can_undo)
        self.assertFalse(h.can_redo)
        self.assertIsNone(h.current())

        self.assertTrue(h.push({"step": 1, "nested": [10]}))
        # Consecutive duplicate ignored
        self.assertFalse(h.push({"step": 1, "nested": [10]}))
        # Mutating caller dict does not mutate stored snapshot
        d2 = {"step": 2, "nested": [20]}
        self.assertTrue(h.push(d2))
        d2["nested"].append(999)
        self.assertEqual(h.current(), {"step": 2, "nested": [20]})

        self.assertTrue(h.push({"step": 3}))
        self.assertTrue(h.push({"step": 4}))
        # Bounded at max_depth=3 (states 2, 3, 4 kept)
        self.assertEqual(len(h), 3)

        self.assertEqual(h.undo(), {"step": 3})
        self.assertEqual(h.undo(), {"step": 2, "nested": [20]})
        self.assertFalse(h.can_undo)
        self.assertTrue(h.can_redo)

        # Pushing after undo truncates forward redo branch
        self.assertTrue(h.push({"step": 99}))
        self.assertFalse(h.can_redo)
        self.assertEqual(h.current(), {"step": 99})
        self.assertEqual(h.undo(), {"step": 2, "nested": [20]})
        self.assertEqual(h.redo(), {"step": 99})

        h.clear()
        self.assertEqual(len(h), 0)
        self.assertIsNone(h.current())

    def test_journal_presets_and_embed_png_dpi(self) -> None:
        import tempfile
        from PIL import Image

        self.assertEqual(core.JOURNAL_PRESETS["Nature 1-Col (300 DPI)"], (1051, 1051, 300))
        self.assertEqual(core.JOURNAL_PRESETS["ACS 1-Col (600 DPI)"], (1950, 1950, 600))
        self.assertEqual(core.JOURNAL_PRESETS["ACS 2-Col (600 DPI)"], (4200, 2400, 600))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "out.png"
            Image.new("RGBA", (32, 32), (20, 40, 60, 255)).save(p)
            self.assertTrue(core.embed_png_dpi(p, 600))
            with Image.open(p) as im:
                dpi_x, dpi_y = im.info.get("dpi", (0, 0))
                self.assertAlmostEqual(dpi_x, 600, places=0)
                self.assertAlmostEqual(dpi_y, 600, places=0)

    def test_core_public_exports_and_all_integrity(self) -> None:
        self.assertGreater(len(core.__all__), 0)
        for sym in core.__all__:
            self.assertTrue(hasattr(core, sym), msg=f"Missing symbol in core for __all__ entry {sym}")
            self.assertIsNotNone(getattr(core, sym), msg=f"None export in core for {sym}")

        expected_shared = (
            "BlenderPreviewWorker",
            "GuiRenderConfig",
            "JOURNAL_PRESETS",
            "MATERIAL_FINISH_PRESETS",
            "UndoHistory",
            "auto_detect_adsorbate_indices",
            "build_render_cli_args",
            "compute_adsorbate_spotlight_alphas",
            "compute_atom_alphas",
            "compute_atom_radius_scales",
            "compute_depth_fade_alphas",
            "compute_preview_resolution",
            "compute_selection_measurement",
            "copy_pil_image_to_clipboard",
            "embed_png_dpi",
            "extract_input_path",
            "find_neighbor_atoms",
            "format_input_display",
            "inspect_structure_summary",
            "open_folder",
            "resolve_batch_output_paths",
            "select_path_strip_indices",
            "validate_gui_config",
        )
        for sym in expected_shared:
            self.assertIn(sym, core.__all__, msg=f"Missing {sym} from core.__all__")
            self.assertTrue(hasattr(core, sym), msg=f"Missing {sym} on atmos_studio.core")

    def test_agent_client_prompt_parser_and_provider_discovery(self) -> None:
        fenced = (
            "Sure, enabling polyhedra.\n"
            "```json\n"
            '{"reply": "Enabled Mn polyhedra.", "actions": [{"type": "set_polyhedra", "enabled": true, "centers": ["Mn"]}]}\n'
            "```\n"
        )
        reply1, acts1 = core.parse_ai_response(fenced)
        self.assertEqual(reply1, "Enabled Mn polyhedra.")
        self.assertEqual(len(acts1), 1)
        self.assertEqual(acts1[0]["action"], "set_polyhedra")
        self.assertTrue(acts1[0]["enabled"])

        wrapped = (
            'Here is the update {"reply": "Set {white} backdrop.", '
            '"actions": [{"action": "set_display", "backdrop": "White"}]} Done!'
        )
        reply2, acts2 = core.parse_ai_response(wrapped)
        self.assertEqual(reply2, "Set {white} backdrop.")
        self.assertEqual(acts2, [{"action": "set_display", "backdrop": "White"}])

        plain_reply, plain_acts = core.parse_ai_response("This structure has 12 atoms in C2/m symmetry.")
        self.assertEqual(plain_reply, "This structure has 12 atoms in C2/m symmetry.")
        self.assertEqual(plain_acts, [])

        skill_txt = core.load_studio_agent_skill()
        self.assertIn("set_polyhedra", skill_txt)
        self.assertIn("set_light_source", skill_txt)
        self.assertIn("set_material", skill_txt)
        self.assertIn("set_lighting", skill_txt)

        think_wrapped = (
            "<think>\nLet's reason with {internal} braces...\n</think>\n"
            'Prose {ignored}\n{"reply": "Cleaned!", "actions": [{"action": "set_material", "roughness": 0.2,},],}'
        )
        reply3, acts3 = core.parse_ai_response(think_wrapped)
        self.assertEqual(reply3, "Cleaned!")
        self.assertEqual(acts3, [{"action": "set_material", "roughness": 0.2}])

        prompt = core.build_ai_prompt(
            "Highlight Li_4h blue",
            {"atom_count": 4, "unique_site_labels": ["Li_4h"]},
            history=[("user", "Hello"), ("assistant", "Hi")],
        )
        self.assertIn("Highlight Li_4h blue", prompt)
        self.assertIn("Li_4h", prompt)
        self.assertIn("USER: Hello", prompt)
        self.assertIn("Domain Publication Recipes", prompt)
        self.assertFalse(prompt.startswith("---"))

        providers = core.discover_ai_providers(probe_auth=False)
        self.assertEqual([p.id for p in providers], ["gemini", "codex", "claude"])
        free_map = {p.id: p.free_tier for p in providers}
        self.assertEqual(
            free_map,
            {"gemini": True, "codex": False, "claude": False},
        )
        self.assertEqual(providers[0].label, "Google Gemini · Free / Pro / Ultra")
        self.assertNotIn("recommended", providers[0].label.lower())
        self.assertIn("free / pro / ultra", providers[0].quota_hint.lower())
        self.assertTrue(all(p.quota_hint for p in providers))
        claude_p = next(p for p in providers if p.id == "claude")
        self.assertEqual(claude_p.login_cmd[1:], ["auth", "login"])

    def test_ai_provider_auth_status_checks(self) -> None:
        import tempfile
        from types import SimpleNamespace
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            with mock.patch("pathlib.Path.home", return_value=fake_home):
                self.assertEqual(core.load_saved_ai_keys(), {})
                core.save_ai_key("gemini", "AIzaFakeKey123")
                self.assertEqual(core.load_saved_ai_keys(), {"gemini": "AIzaFakeKey123"})
                with mock.patch.dict("os.environ", {}, clear=False):
                    gem_p = core.AiProviderInfo(id="gemini", label="Gemini", installed=True, auth_kind="hybrid")
                    self.assertTrue(core.check_provider_auth(gem_p)[0])
                core.save_ai_key("gemini", "")
                self.assertEqual(core.load_saved_ai_keys(), {})

        codex_p = core.AiProviderInfo(id="codex", label="Codex", executable="codex", installed=True)
        with mock.patch("atmos_studio.core.agent_client.subprocess.run") as m_run:
            m_run.return_value = SimpleNamespace(returncode=0, stdout="Logged in using ChatGPT\n", stderr="")
            ok, detail = core.check_provider_auth(codex_p)
            self.assertTrue(ok)
            self.assertEqual(detail, "Logged in using ChatGPT")

            m_run.return_value = SimpleNamespace(returncode=1, stdout="", stderr="Not logged in\n")
            with mock.patch("pathlib.Path.is_file", return_value=False):
                ok2, detail2 = core.check_provider_auth(codex_p)
                self.assertFalse(ok2)
                self.assertEqual(detail2, "Not signed in")

        claude_p = core.AiProviderInfo(id="claude", label="Claude", executable="claude", installed=True)
        with mock.patch("atmos_studio.core.agent_client.subprocess.run") as m_run:
            m_run.return_value = SimpleNamespace(
                returncode=0,
                stdout='{"loggedIn": true, "authMethod": "claude.ai"}',
                stderr="",
            )
            ok3, detail3 = core.check_provider_auth(claude_p)
            self.assertTrue(ok3)
            self.assertIn("claude.ai", detail3)

            m_run.return_value = SimpleNamespace(returncode=0, stdout='{"reply":"ok","actions":[]}', stderr="")
            rep, acts, err = core.run_agent_turn(claude_p, "Test prompt", model="sonnet")
            self.assertEqual(rep, "ok")
            self.assertEqual(acts, [])
            self.assertEqual(err, "")
            cmd_used = m_run.call_args.args[0]
            self.assertEqual(cmd_used[1:], ["-p", "--no-session-persistence", "--tools", "", "--model", "sonnet"])
            self.assertEqual(m_run.call_args.kwargs.get("input"), "Test prompt")

    def test_translate_cli_to_actions_and_unified_response(self) -> None:
        import atmos_studio

        self.assertEqual(atmos_studio.__version__, "1.0.0")
        cli_actions = core.translate_cli_to_actions(
            "atmos render --atom-style ball-and-stick --radius-scale 1.35 "
            "--zoom 1.5 --orbit 15 -10 --focus-element O --dof-blur 0.75 "
            "--light-element O --light-power 1.4 --light-halo 1.25 --polyhedra auto"
        )
        kinds = [a["action"] for a in cli_actions]
        self.assertIn("set_display", kinds)
        self.assertIn("set_polyhedra", kinds)
        self.assertIn("set_camera", kinds)
        self.assertIn("set_light_source", kinds)
        self.assertIn("set_dof", kinds)
        cam_a = next(a for a in cli_actions if a["action"] == "set_camera")
        self.assertAlmostEqual(cam_a["zoom"], 1.5)
        self.assertEqual(cam_a["orbit_deg"], [15.0, -10.0])
        dof_a = next(a for a in cli_actions if a["action"] == "set_dof")
        self.assertTrue(dof_a["enabled"])
        self.assertEqual(dof_a["focus_elements"], ["O"])
        self.assertAlmostEqual(dof_a["blur"], 0.75)

        rep, acts = core.parse_ai_response(
            '{"reply": "Updated via CLI", '
            '"cli": ["atmos render --zoom 1.4 --focus-element O --dof-blur 0.6"], '
            '"style": {"bonds": {"bicolor_split": "surface"}}, '
            '"actions": [{"action": "select_atoms", "mode": "elements", "elements": ["O"]}]}'
        )
        self.assertEqual(rep, "Updated via CLI")
        act_kinds = [a["action"] for a in acts]
        self.assertIn("set_camera", act_kinds)
        self.assertIn("set_dof", act_kinds)
        self.assertIn("apply_style_json", act_kinds)
        self.assertIn("select_atoms", act_kinds)

        bash_rep, bash_acts = core.parse_ai_response(
            "```bash\natmos render --radius-scale 1.4 --focus-element O --dof-blur 0.8\n```"
        )
        self.assertTrue(any(a["action"] == "set_display" and a.get("scale") == 1.4 for a in bash_acts))
        self.assertTrue(any(a["action"] == "set_dof" and a.get("focus_elements") == ["O"] for a in bash_acts))
        self.assertIn("atmos render", bash_rep)

    def test_dynamic_ai_model_discovery_and_per_atom_cli_translation(self) -> None:
        import json
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            codex_dir = fake_home / ".codex"
            codex_dir.mkdir(parents=True)
            (codex_dir / "config.toml").write_text('model = "gpt-6.2-astra"\n', encoding="utf-8")
            (codex_dir / "models_cache.json").write_text(
                json.dumps({
                    "models": [
                        {"slug": "gpt-6-luna", "visibility": "list", "priority": 3},
                        {"slug": "gpt-6.1-sol", "visibility": "list", "priority": 2},
                        {"slug": "gpt-6.2-sol", "visibility": "list", "priority": 1},
                        {"slug": "hidden-model", "visibility": "hide", "priority": 0},
                    ]
                }),
                encoding="utf-8",
            )
            claude_dir = fake_home / ".claude"
            claude_dir.mkdir(parents=True)
            (claude_dir / "settings.json").write_text(
                json.dumps({"model": "opus", "modelSettings": {"claude-sonnet-4-6": {}, "haiku": {}}}),
                encoding="utf-8",
            )
            from atmos_studio.core import agent_client as ai_cop

            with mock.patch("pathlib.Path.home", return_value=fake_home):
                codex_mods, codex_extra = ai_cop._discover_codex_model_groups()
                claude_mods, claude_extra = ai_cop._discover_claude_model_groups()

            self.assertEqual(codex_mods, ["gpt-6.2-sol", "gpt-6.2-astra"])
            self.assertIn("gpt-6-luna", codex_extra)
            self.assertIn("auto", codex_extra)
            self.assertNotIn("gpt-6.1-sol", codex_mods + codex_extra)
            self.assertNotIn("hidden-model", codex_mods + codex_extra)
            self.assertEqual(claude_mods, ["sonnet", "opus"])
            self.assertIn("claude-sonnet-4-6", claude_extra)
            self.assertIn("auto", claude_extra)
            self.assertNotIn("haiku", claude_mods + claude_extra)

        per_atom_acts = core.translate_cli_to_actions(
            "atmos render --texture glossy --atom-color 0=#22AAFF Pt=#CCCCCC "
            "--atom-material 0=glossy C=chalk --atom-style-override 0,1=ball-and-stick"
        )
        self.assertTrue(any(a["action"] == "set_display" and a.get("texture") == "Glossy" for a in per_atom_acts))
        self.assertTrue(
            any(a["action"] == "set_element_colors" and a.get("atom_colors", {}).get("0") == "#22AAFF" for a in per_atom_acts)
        )
        self.assertTrue(
            any(a["action"] == "set_material" and a.get("atom_materials", {}).get("0") == "glossy" for a in per_atom_acts)
        )
        self.assertTrue(
            any(a["action"] == "set_display" and a.get("indices") == [0, 1] and a.get("atom_style") == "Ball and Stick" for a in per_atom_acts)
        )

    def test_benchmark_script_quick_mode(self) -> None:
        from benchmarks.benchmark_atmos import run_benchmarks

        res = run_benchmarks(quick=True, include_blender=False)
        self.assertEqual(res["mode"], "quick")
        self.assertIsNone(res["blender_cycles"])
        atomistic = res["atomistic_scaling"]
        self.assertEqual([r["n_atoms"] for r in atomistic], [32, 256])
        for row in atomistic:
            self.assertGreater(row["n_bonds"], 0)
            self.assertGreater(row["convert_ms"], 0.0)
            self.assertGreater(row["bonds_ms"], 0.0)
            self.assertGreater(row["viewport_scene_ms"], 0.0)
        polyhedra = res["polyhedra_scaling"]
        self.assertEqual(len(polyhedra), 1)
        self.assertEqual(polyhedra[0]["n_atoms"], 40)
        self.assertEqual(polyhedra[0]["n_polyhedra"], 8)
        self.assertGreater(polyhedra[0]["polyhedra_ms"], 0.0)

    def test_gemini_free_tier_filters_paid_and_non_chat_models(self) -> None:
        import io
        import json
        import urllib.error
        from unittest import mock
        from atmos_studio.core import agent_client as ai_cop

        providers = core.discover_ai_providers(probe_auth=False)
        gem_prov = next(p for p in providers if p.id == "gemini")
        self.assertEqual(gem_prov.available_models, ["gemini-flash-latest", "gemini-4-hydrogen"])
        for paid_id in ("gemini-4-argon", "gemini-4-carbon", "gemini-4-neon", "gemini-3.1-pro-preview"):
            self.assertNotIn(paid_id, gem_prov.available_models + gem_prov.extra_models)
        self.assertIn("gemini-3.8-flash", gem_prov.extra_models)
        self.assertIn("gemini-3.7-flash", gem_prov.extra_models)
        self.assertIn("gemini-flash-lite-latest", gem_prov.extra_models)

        sample_catalog = {
            "models": [
                {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-2.5-flash-image", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3-flash-preview", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.1-pro-preview", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.1-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.5-transcribe", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.6-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.7-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-3.8-flash", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-4-hydrogen", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-4-argon", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-4-carbon", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-4-neon", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-pro-latest", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-flash-latest", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-flash-lite-latest", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-omni-flash-preview", "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/gemini-2.5-computer-use-preview-10-2025", "supportedGenerationMethods": ["generateContent"]},
            ]
        }

        class _FakeResp:
            def __init__(self, payload: dict, status: int = 200) -> None:
                self._data = json.dumps(payload).encode("utf-8")
                self.status = status

            def read(self) -> bytes:
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def _make_urlopen(*, sentinel_free: bool):
            def _fake_urlopen(req, timeout=5):
                url = req.full_url
                if url.endswith("/v1beta/models"):
                    return _FakeResp(sample_catalog)
                if ":generateContent" in url:
                    if sentinel_free:
                        err_payload = {
                            "error": {
                                "code": 429,
                                "message": "Metric: generate_content_free_tier_input_token_count, limit: 0",
                            }
                        }
                        raise urllib.error.HTTPError(
                            url,
                            429,
                            "Too Many Requests",
                            hdrs=None,
                            fp=io.BytesIO(json.dumps(err_payload).encode("utf-8")),
                        )
                    return _FakeResp({"candidates": [{"content": {"parts": [{"text": '{"reply":"ok","actions":[]}'}]}}]})
                raise AssertionError(f"Unexpected URL: {url}")

            return _fake_urlopen

        # 1. Free-tier API key: strictly 2 latest primary free models + extra free models
        core.clear_gemini_tier_cache()
        gem_free = core.AiProviderInfo(id="gemini", label="Gemini", installed=True, auth_kind="hybrid")
        with mock.patch("atmos_studio.core.agent_client._resolve_provider_api_key", return_value="AIzaFreeKey"), \
             mock.patch("atmos_studio.core.agent_client.urllib.request.urlopen", side_effect=_make_urlopen(sentinel_free=True)):
            ok, detail = core.check_provider_auth(gem_free)
        self.assertTrue(ok)
        self.assertIn("Free tier", detail)
        self.assertTrue(gem_free.free_tier)
        self.assertEqual(gem_free.default_model, "gemini-flash-latest")
        self.assertEqual(gem_free.available_models, ["gemini-flash-latest", "gemini-4-hydrogen"])
        for expected_extra in ("gemini-3.8-flash", "gemini-3.7-flash", "gemini-flash-lite-latest"):
            self.assertIn(expected_extra, gem_free.extra_models)
        combined_free = gem_free.available_models + gem_free.extra_models
        for excluded in (
            "gemini-4-argon",
            "gemini-4-carbon",
            "gemini-4-neon",
            "gemini-3.1-pro-preview",
            "gemini-pro-latest",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3-flash-preview",
            "gemini-2.5-flash",
            "gemini-2.5-flash-image",
            "gemini-3.5-transcribe",
            "gemini-omni-flash-preview",
            "gemini-2.5-computer-use-preview-10-2025",
        ):
            self.assertNotIn(excluded, combined_free)

        # 2. Paid-tier API key: 2 latest primary (Fast + Accurate) + paid/extra models hidden in extra_models
        core.clear_gemini_tier_cache()
        gem_paid = core.AiProviderInfo(id="gemini", label="Gemini", installed=True, auth_kind="hybrid")
        with mock.patch("atmos_studio.core.agent_client._resolve_provider_api_key", return_value="AIzaPaidKey"), \
             mock.patch("atmos_studio.core.agent_client.urllib.request.urlopen", side_effect=_make_urlopen(sentinel_free=False)):
            ok_p, detail_p = core.check_provider_auth(gem_paid)
        self.assertTrue(ok_p)
        self.assertIn("Paid tier", detail_p)
        self.assertFalse(gem_paid.free_tier)
        self.assertEqual(gem_paid.available_models, ["gemini-4-hydrogen", "gemini-4-neon"])
        for expected_paid_extra in ("gemini-4-carbon", "gemini-4-argon", "gemini-3.8-flash", "gemini-3.7-flash", "gemini-pro-latest", "gemini-flash-latest"):
            self.assertIn(expected_paid_extra, gem_paid.extra_models)
        combined_paid = gem_paid.available_models + gem_paid.extra_models
        for excluded_old in ("gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-pro-preview", "gemini-2.5-flash", "gemini-3.5-transcribe"):
            self.assertNotIn(excluded_old, combined_paid)

        # 3. Direct call to a paid model returning Free Tier limit: 0 gives an actionable message
        with mock.patch("atmos_studio.core.agent_client._resolve_provider_api_key", return_value="AIzaFreeKey"), \
             mock.patch("atmos_studio.core.agent_client.urllib.request.urlopen", side_effect=_make_urlopen(sentinel_free=True)):
            _, _, err_msg = core.run_agent_turn(gem_free, "Color C grey", model="gemini-4-argon")
        self.assertIn("Free Tier", err_msg)
        self.assertIn("gemini-4-argon", err_msg)
        self.assertIn("gemini-flash-latest", err_msg)
        core.clear_gemini_tier_cache()
        self.assertTrue(ai_cop._is_gemini_free_tier_model("gemini-4-hydrogen"))

    def test_gemini_errors_notify_and_recommend_model_switch_without_auto_fallback(self) -> None:
        import io
        import json
        import urllib.error
        from unittest import mock

        gem = core.AiProviderInfo(id="gemini", label="Gemini", installed=True, free_tier=True, auth_kind="hybrid")
        core.clear_gemini_tier_cache()

        # 1. HTTP 503 makes exactly 1 request (zero auto-fallback) and recommends switching models
        calls_503: list[str] = []

        def _urlopen_503(req, timeout=5):
            calls_503.append(req.full_url)
            raise urllib.error.HTTPError(
                req.full_url,
                503,
                "Service Unavailable",
                hdrs=None,
                fp=io.BytesIO(b'{"error":{"code":503,"status":"UNAVAILABLE"}}'),
            )

        with mock.patch("atmos_studio.core.agent_client._resolve_provider_api_key", return_value="AIzaFreeKey"), \
             mock.patch("atmos_studio.core.agent_client.urllib.request.urlopen", side_effect=_urlopen_503):
            rep1, acts1, err1 = core.run_agent_turn(gem, "Hello", model="gemini-4-hydrogen")
        self.assertEqual(rep1, "")
        self.assertEqual(acts1, [])
        self.assertEqual(len(calls_503), 1)
        self.assertIn("gemini-4-hydrogen", err1)
        self.assertIn("HTTP 503", err1)
        self.assertIn("switch", err1.lower())
        self.assertIn("gemini-flash-latest", err1)
        self.assertIn("Extra models...", err1)

        # 2. Timeout makes exactly 1 request and recommends switching models
        calls_timeout: list[str] = []

        def _urlopen_timeout(req, timeout=5):
            calls_timeout.append(req.full_url)
            raise TimeoutError("The read operation timed out")

        with mock.patch("atmos_studio.core.agent_client._resolve_provider_api_key", return_value="AIzaFreeKey"), \
             mock.patch("atmos_studio.core.agent_client.urllib.request.urlopen", side_effect=_urlopen_timeout):
            _, _, err2 = core.run_agent_turn(gem, "Hello", model="gemini-3.8-flash")
        self.assertEqual(len(calls_timeout), 1)
        self.assertIn("gemini-3.8-flash", err2)
        self.assertIn("timed out", err2.lower())
        self.assertIn("switch", err2.lower())

        # 3. 429 Free Tier limit: 0 makes exactly 1 request and guides switching to a free model
        calls_429: list[str] = []

        def _urlopen_429(req, timeout=5):
            calls_429.append(req.full_url)
            err_payload = {"error": {"code": 429, "message": "Metric: generate_content_free_tier_input_token_count, limit: 0"}}
            raise urllib.error.HTTPError(
                req.full_url,
                429,
                "Too Many Requests",
                hdrs=None,
                fp=io.BytesIO(json.dumps(err_payload).encode("utf-8")),
            )

        with mock.patch("atmos_studio.core.agent_client._resolve_provider_api_key", return_value="AIzaFreeKey"), \
             mock.patch("atmos_studio.core.agent_client.urllib.request.urlopen", side_effect=_urlopen_429):
            _, _, err3 = core.run_agent_turn(gem, "Hello", model="gemini-4-argon")
        self.assertEqual(len(calls_429), 1)
        self.assertIn("Free Tier", err3)
        self.assertIn("gemini-4-argon", err3)
        self.assertIn("gemini-flash-latest", err3)

    def test_bug_report_payload_builder_and_key_redaction(self) -> None:
        self.assertEqual(core.REPORT_EMAIL, "yeol.research@gmail.com")
        payload = core.build_bug_report_payload(
            category="AI Agent / Model Issue",
            summary="Gemini 503 with key AIzaSySecretToken1234567890",
            details="Also tested sk-projSecretToken9876543210abcdef",
            diagnostics={"atmos_version": "1.0.0", "last_error": "HTTP 503"},
            include_diagnostics=True,
        )
        self.assertEqual(payload["recipient"], "yeol.research@gmail.com")
        self.assertTrue(payload["mailto_url"].startswith("mailto:yeol.research@gmail.com?"))
        self.assertIn("mail.google.com/mail/", payload["gmail_url"])
        self.assertIn("yeol.research%40gmail.com", payload["gmail_url"])
        self.assertTrue(payload["github_issue_url"].startswith("https://github.com/polar2251/atmos-studio/issues/new?"))
        self.assertNotIn("AIzaSySecretToken1234567890", payload["body"])
        self.assertNotIn("sk-projSecretToken9876543210abcdef", payload["body"])
        self.assertNotIn("AIzaSySecretToken1234567890", payload["subject"])
        self.assertIn("[REDACTED_KEY]", payload["body"])
        self.assertIn("Environment Diagnostics", payload["body"])
        self.assertIn("HTTP 503", payload["body"])

        payload_no_diag = core.build_bug_report_payload(
            category="Bug Report",
            summary="No diag test",
            details="Details",
            diagnostics={"atmos_version": "1.0.0"},
            include_diagnostics=False,
        )
        self.assertNotIn("Environment Diagnostics", payload_no_diag["body"])

    def test_structure_geometry_summary_and_annotation_cli_translation(self) -> None:
        from atmos_studio.convert import read_structure_frames

        co_vasp = Path(__file__).resolve().parent.parent / "examples" / "co_on_pt111.vasp"
        self.assertTrue(co_vasp.is_file())
        payload = read_structure_frames(co_vasp)[0]
        geom = core.summarize_structure_geometry(
            payload["symbols"],
            payload["positions"],
            payload.get("cell"),
        )
        self.assertEqual(geom["adsorbate_indices"], [100, 101])
        self.assertEqual(geom["adsorbate_elements"], ["C", "O"])
        contacts = geom["nearest_adsorbate_substrate_contacts"]
        self.assertGreaterEqual(len(contacts), 1)
        self.assertEqual(contacts[0]["substrate_idx"], 92)
        self.assertEqual(contacts[0]["adsorbate_idx"], 100)
        self.assertAlmostEqual(float(contacts[0]["distance_A"]), 1.85, delta=0.05)

        intra = geom["adsorbate_internal_bonds"]
        self.assertGreaterEqual(len(intra), 1)
        self.assertAlmostEqual(float(intra[0]["distance_A"]), 1.15, delta=0.05)
        self.assertAlmostEqual(float(intra[0]["tilt_from_z_deg"]), 0.0, delta=0.2)

        parsed = core.parse_cli_annotation_specs(
            measure_specs=["92,100=d(Pt-C)", "92,100,101", "91,92,100,101=dihed"],
            tilt_specs=["100,101:z=CO tilt"],
        )
        self.assertEqual(len(parsed), 4)
        self.assertEqual(parsed[0], {"type": "distance", "indices": [92, 100], "label": "d(Pt-C)"})
        self.assertEqual(parsed[1], {"type": "angle", "indices": [92, 100, 101]})
        self.assertEqual(parsed[2], {"type": "dihedral", "indices": [91, 92, 100, 101], "label": "dihed"})
        self.assertEqual(parsed[3], {"type": "tilt", "indices": [100, 101], "axis": "z", "label": "CO tilt"})

        actions = core.translate_cli_to_actions(
            "atmos render --atom-style vdw --bonds auto --no-cell --measure 92,100=d(Pt-C) --tilt 100,101:z=CO"
        )
        ann_acts = [a for a in actions if a.get("action") == "set_annotations"]
        self.assertEqual(len(ann_acts), 1)
        self.assertEqual(len(ann_acts[0]["items"]), 2)
        self.assertEqual(ann_acts[0]["items"][0]["type"], "distance")
        self.assertEqual(ann_acts[0]["items"][1]["type"], "tilt")

    def test_fast_png_phys_dpi_chunk_and_preview_worker_keys(self) -> None:
        import json
        import tempfile
        from PIL import Image
        import numpy as np

        from atmos_studio.core.config import embed_png_dpi
        from atmos_studio.core.preview_worker import BlenderPreviewWorker

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.png"
            arr = np.full((24, 24, 4), 180, dtype=np.uint8)
            Image.fromarray(arr, mode="RGBA").save(p)

            self.assertTrue(embed_png_dpi(p, 600))
            with Image.open(p) as im600:
                dpi_x, dpi_y = im600.info["dpi"]
                self.assertAlmostEqual(dpi_x, 600.0, delta=1.0)
                self.assertAlmostEqual(dpi_y, 600.0, delta=1.0)
                self.assertTrue(np.array_equal(np.asarray(im600), arr))

            # Overwriting existing pHYs chunk with 300 DPI works cleanly
            self.assertTrue(embed_png_dpi(p, 300))
            with Image.open(p) as im300:
                dpi_x, dpi_y = im300.info["dpi"]
                self.assertAlmostEqual(dpi_x, 300.0, delta=1.0)
                self.assertAlmostEqual(dpi_y, 300.0, delta=1.0)

        import io as _io

        class _FakeProc:
            def __init__(self) -> None:
                self.stdin = _io.StringIO()
                self.stdout = _io.StringIO("PREVIEW_DONE 7 out.png\n")
                self.stderr = _io.StringIO()

            def poll(self) -> None:
                return None

            def kill(self) -> None:
                pass

            def wait(self, timeout: float = 0) -> int:
                return 0

        fake_proc = _FakeProc()
        worker = BlenderPreviewWorker(on_done=lambda *_: None, on_error=lambda *_: None)
        worker._ensure_proc = lambda _exe: fake_proc  # type: ignore[method-assign]
        rc = worker.render_final(
            {
                "seq": 7,
                "blender_exe": "blender",
                "geom_key": "gk-123",
                "scene_key": "sk-123",
            }
        )
        self.assertEqual(rc, 0)
        sent_line = fake_proc.stdin.getvalue().strip()
        sent = json.loads(sent_line)
        self.assertEqual(sent["mode"], "final")
        self.assertEqual(sent["geom_key"], "gk-123")
        self.assertEqual(sent["scene_key"], "sk-123")

    def test_caption_specs_palette_cli_and_pbc_minimum_image(self) -> None:
        import numpy as np
        from atmos_studio.viewport3d import minimum_image_vector

        # 1. PBC minimum-image distance across cell boundary (x=0.2 and x=9.8 in 10 A box -> 0.400 A)
        cell = np.diag([10.0, 10.0, 10.0])
        dv = minimum_image_vector([0.2, 5.0, 5.0], [9.8, 5.0, 5.0], cell, (True, True, True))
        self.assertAlmostEqual(float(np.linalg.norm(dv)), 0.4, places=4)
        meas = core.compute_selection_measurement(
            ["O", "H"],
            [[0.2, 5.0, 5.0], [9.8, 5.0, 5.0]],
            [0, 1],
            cell_vecs=cell,
            pbc=(True, True, True),
        )
        self.assertIn("0.400 Å", meas)

        # 2. Caption specs parsing + multi-line + @pos + #color + AI CLI translation
        parsed = core.parse_cli_annotation_specs(
            caption_specs=[
                "0=Active site",
                "1,2=CO bridge\\nbond@top-right#E69F00",
            ]
        )
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0], {"type": "caption", "indices": [0], "text": "Active site"})
        self.assertEqual(
            parsed[1],
            {
                "type": "caption",
                "indices": [1, 2],
                "text": "CO bridge\nbond",
                "pos": "top-right",
                "color": "#E69F00",
            },
        )

        acts = core.translate_cli_to_actions(
            'atmos render --palette okabe_ito --caption "100,101=CO adsorbate@top-right"'
        )
        self.assertTrue(
            any(a.get("action") == "apply_style_json" and a["style"]["elements"]["color_palette"] == "okabe_ito" for a in acts)
        )
        ann_acts = [a for a in acts if a.get("action") == "set_annotations"]
        self.assertEqual(len(ann_acts), 1)
        self.assertEqual(ann_acts[0]["items"][0]["type"], "caption")
        self.assertEqual(ann_acts[0]["items"][0]["indices"], [100, 101])

    def test_session_progress_diff_and_agent_cancel_retry(self) -> None:
        import json
        import tempfile
        import threading
        import time
        from pathlib import Path
        from unittest import mock

        # 1. Atomic GUI session load/save + corrupt recovery
        with tempfile.TemporaryDirectory() as tmpdir:
            s_path = Path(tmpdir) / "gui_session.json"
            self.assertEqual(core.load_gui_session(s_path), {})
            payload = {"version": 1, "style": "studio", "palette": "okabe_ito", "samples": 128}
            self.assertTrue(core.save_gui_session(payload, s_path))
            self.assertEqual(core.load_gui_session(s_path), payload)
            s_path.write_text("{corrupt", encoding="utf-8")
            self.assertEqual(core.load_gui_session(s_path), {})

        # 2. Cycles Sample X/Y log progress parser
        self.assertEqual(core.parse_cycles_sample_progress("Fra:1 Mem:42M | Sample 12/64"), (12, 64))
        self.assertEqual(core.parse_cycles_sample_progress("Rendering Done | Sample 64/64"), (64, 64))
        self.assertIsNone(core.parse_cycles_sample_progress("Scene BVH build 00:00.42"))
        self.assertIsNone(core.parse_cycles_sample_progress("Sample 99/10"))

        # 3. State diff summary
        diff_txt = core.compute_state_diff_summary(
            {"style": "default", "bonds": "none", "annotations": [], "samples": 64},
            {"style": "studio", "bonds": "auto", "annotations": [{"kind": "caption"}], "samples": 128},
        )
        self.assertIn("style: default→studio", diff_txt)
        self.assertIn("bonds: none→auto", diff_txt)
        self.assertIn("annotations: 0→1", diff_txt)

        # 4. Alternative recommended model parser & cooperative cancel_event
        err_msg = (
            "Model 'gemini-4-hydrogen' hit rate limit (HTTP 429). "
            "Please switch to another model (recommended: gemini-flash-latest, gemini-4-argon)."
        )
        self.assertEqual(core.extract_recommended_alt_model(err_msg), "gemini-flash-latest")
        self.assertIsNone(core.extract_recommended_alt_model("Generic network error"))

        fake_prov = core.AiProviderInfo(
            id="claude",
            label="Claude Code CLI",
            installed=True,
            authenticated=True,
            auth_kind="cli",
            executable="claude",
            default_model="sonnet",
        )
        ev = threading.Event()
        ev.set()
        reply, acts, err = core.run_agent_turn(fake_prov, "Hello", cancel_event=ev)
        self.assertEqual((reply, acts), ("", []))
        self.assertIn("Cancelled", err)

        ev_poll = threading.Event()
        fake_proc = mock.MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.returncode = 1
        fake_proc.communicate.side_effect = lambda **_kw: (time.sleep(0.4), ("", ""))[1]
        with mock.patch("subprocess.Popen", return_value=fake_proc):
            t = threading.Timer(0.06, ev_poll.set)
            t.start()
            try:
                _r, _a, err2 = core.run_agent_turn(fake_prov, "Make metallic", cancel_event=ev_poll)
            finally:
                t.cancel()
        self.assertIn("Cancelled", err2)

    def test_ai_slice_zfade_zcmap_wrap_translation_and_zero_opacity(self) -> None:
        from atmos_studio import core

        self.assertEqual(core.compute_atom_alphas(3, {0}, 0.0, False), [0.0, 1.0, 1.0])
        acts = core.translate_cli_to_actions(
            "atmos render --slice z --slice-depth 0.5 --z-depth-fade --z-colormap viridis --no-wrap"
        )
        self.assertTrue(
            any(
                a.get("action") == "set_display"
                and a.get("slice_mode") == "z"
                and abs(float(a.get("slice_depth", 0.0)) - 0.5) < 1e-6
                for a in acts
            )
        )
        self.assertTrue(any(a.get("action") == "set_display" and a.get("z_depth_fade") is True for a in acts))
        self.assertTrue(any(a.get("action") == "set_display" and a.get("z_colormap") == "viridis" for a in acts))
        self.assertTrue(any(a.get("action") == "set_camera" and a.get("wrap") is False for a in acts))

    def test_preview_worker_async_structure_snapshot_and_coalescing(self) -> None:
        import json
        import os
        import queue
        import tempfile
        import threading
        import time as _time
        from atmos_studio.core.preview_worker import BlenderPreviewWorker

        class _FakeStdin:
            def __init__(self, out_q: queue.Queue[str | None]) -> None:
                self._buf = ""
                self.lines: list[str] = []
                self._out_q = out_q

            def write(self, data: str) -> int:
                self._buf += data
                while "\n" in self._buf:
                    line, self._buf = self._buf.split("\n", 1)
                    if not line.strip():
                        continue
                    self.lines.append(line)
                    cmd = json.loads(line)
                    if cmd.get("action") == "quit":
                        self._out_q.put(None)
                    elif cmd.get("action") == "render":
                        self._out_q.put(f"PREVIEW_DONE {cmd['seq']} {cmd.get('out', 'out.png')}\n")
                return len(data)

            def flush(self) -> None:
                pass

            def close(self) -> None:
                self._out_q.put(None)

        class _FakeStdout:
            def __init__(self, out_q: queue.Queue[str | None]) -> None:
                self._out_q = out_q

            def __iter__(self) -> _FakeStdout:
                return self

            def __next__(self) -> str:
                item = self._out_q.get(timeout=3.0)
                if item is None:
                    raise StopIteration
                return item

            def close(self) -> None:
                pass

        class _FakeProc:
            def __init__(self) -> None:
                q: queue.Queue[str | None] = queue.Queue()
                self.stdin = _FakeStdin(q)
                self.stdout = _FakeStdout(q)
                self.stderr = _FakeStdout(queue.Queue())

            def poll(self) -> None:
                return None

            def kill(self) -> None:
                pass

            def wait(self, timeout: float = 0) -> int:
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Pre-populate 4 old structure files to test pruning keep_count=4
            for old_v in range(1, 5):
                old_p = tmp_dir / f"preview_structure_v{old_v}.json"
                old_p.write_text("{}", encoding="utf-8")
                os.utime(old_p, (1_700_000_000 + old_v, 1_700_000_000 + old_v))

            struct_path = tmp_dir / "preview_structure_v5.json"
            done_seqs: list[int] = []
            errs: list[str] = []
            ensure_entered = threading.Event()
            release_ensure = threading.Event()
            fake_proc = _FakeProc()

            worker = BlenderPreviewWorker(
                on_done=lambda seq, _p: done_seqs.append(seq),
                on_error=lambda _seq, msg: errs.append(msg),
            )

            def _blocking_ensure(_exe: str) -> _FakeProc:
                ensure_entered.set()
                release_ensure.wait(timeout=3.0)
                return fake_proc

            worker._ensure_proc = _blocking_ensure  # type: ignore[method-assign]
            try:
                # 1. Queue request 0 to block _loop inside _ensure_proc
                worker.request(
                    {
                        "action": "render",
                        "seq": 1,
                        "blender_exe": "blender",
                        "structure": str(tmp_dir / "preview_structure_v4.json"),
                        "out": str(tmp_dir / "out1.png"),
                    }
                )
                self.assertTrue(ensure_entered.wait(timeout=2.0))

                # 2. While _loop is busy, queue req 2 WITH structure_snapshot, then req 3 for SAME path WITHOUT snapshot
                snap = {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]], "alphas": [1.0]}
                worker.request(
                    {
                        "action": "render",
                        "seq": 2,
                        "blender_exe": "blender",
                        "structure": str(struct_path),
                        "structure_snapshot": snap,
                        "structure_token": (5, 1),
                        "structure_keep_count": 4,
                        "out": str(tmp_dir / "out2.png"),
                    }
                )
                worker.request(
                    {
                        "action": "render",
                        "seq": 3,
                        "blender_exe": "blender",
                        "structure": str(struct_path),
                        "out": str(tmp_dir / "out3.png"),
                    }
                )
                release_ensure.set()

                deadline = _time.monotonic() + 3.0
                while len(done_seqs) < 2 and _time.monotonic() < deadline:
                    _time.sleep(0.01)

                self.assertEqual(errs, [])
                self.assertIn(3, done_seqs)
                self.assertNotIn(2, done_seqs)
                self.assertTrue(struct_path.is_file())
                self.assertEqual(json.loads(struct_path.read_text(encoding="utf-8")), snap)
                self.assertEqual(list(tmp_dir.glob(".tmp_*")), [])
                self.assertEqual(len(list(tmp_dir.glob("preview_structure_v*.json"))), 4)
                self.assertFalse((tmp_dir / "preview_structure_v1.json").exists())

                sent_cmds = [json.loads(ln) for ln in fake_proc.stdin.lines]
                for sc in sent_cmds:
                    for forbidden in ("blender_exe", "structure_snapshot", "structure_token", "structure_keep_count"):
                        self.assertNotIn(forbidden, sc)
            finally:
                release_ensure.set()
                worker.stop()

    def test_preview_worker_has_structure_token_cancel_render_final_and_prepare_failure(self) -> None:
        import json
        import queue
        import tempfile
        import threading
        import time as _time
        from atmos_studio.core.preview_worker import BlenderPreviewWorker

        class _FakeStdin:
            def __init__(self, out_q: queue.Queue[str | None]) -> None:
                self._buf = ""
                self._out_q = out_q

            def write(self, data: str) -> int:
                self._buf += data
                while "\n" in self._buf:
                    line, self._buf = self._buf.split("\n", 1)
                    if not line.strip():
                        continue
                    cmd = json.loads(line)
                    if cmd.get("action") == "quit":
                        self._out_q.put(None)
                    elif cmd.get("action") == "render":
                        self._out_q.put(f"PREVIEW_DONE {cmd['seq']} {cmd.get('out', 'out.png')}\n")
                return len(data)

            def flush(self) -> None:
                pass

            def close(self) -> None:
                self._out_q.put(None)

        class _FakeStdout:
            def __init__(self, out_q: queue.Queue[str | None]) -> None:
                self._out_q = out_q

            def __iter__(self) -> _FakeStdout:
                return self

            def __next__(self) -> str:
                item = self._out_q.get(timeout=3.0)
                if item is None:
                    raise StopIteration
                return item

            def close(self) -> None:
                pass

        class _FakeProc:
            def __init__(self) -> None:
                q: queue.Queue[str | None] = queue.Queue()
                self.stdin = _FakeStdin(q)
                self.stdout = _FakeStdout(q)
                self.stderr = _FakeStdout(queue.Queue())

            def poll(self) -> None:
                return None

            def kill(self) -> None:
                pass

            def wait(self, timeout: float = 0) -> int:
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            done_seqs: list[int] = []
            errs: list[tuple[int, str]] = []
            ensure_entered = threading.Event()
            release_ensure = threading.Event()
            allow_block = True

            worker = BlenderPreviewWorker(
                on_done=lambda seq, _p: done_seqs.append(seq),
                on_error=lambda seq, msg: errs.append((seq, msg)),
            )

            def _ensure(_exe: str) -> _FakeProc:
                if allow_block:
                    ensure_entered.set()
                    release_ensure.wait(timeout=3.0)
                return _FakeProc()

            worker._ensure_proc = _ensure  # type: ignore[method-assign]
            try:
                # Block _loop inside _ensure_proc
                worker.request(
                    {
                        "action": "render",
                        "seq": 1,
                        "blender_exe": "blender",
                        "structure": str(tmp_dir / "preview_structure_v1.json"),
                        "out": str(tmp_dir / "out1.png"),
                    }
                )
                self.assertTrue(ensure_entered.wait(timeout=2.0))

                # 1. cancel_active() clears unwritten pending snapshot -> has_structure_token becomes False
                p2 = tmp_dir / "preview_structure_v2.json"
                tok2 = (2, 1)
                self.assertFalse(worker.has_structure_token(str(p2), tok2))
                worker.request(
                    {
                        "action": "render",
                        "seq": 2,
                        "blender_exe": "blender",
                        "structure": str(p2),
                        "structure_snapshot": {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]]},
                        "structure_token": tok2,
                        "out": str(tmp_dir / "out2.png"),
                    }
                )
                self.assertTrue(worker.has_structure_token(str(p2), tok2))
                worker.cancel_active()
                self.assertFalse(p2.exists())
                self.assertFalse(worker.has_structure_token(str(p2), tok2))

                # 2. Allow worker to write v2, verify has_structure_token True, and False if deleted
                allow_block = False
                release_ensure.set()
                worker.request(
                    {
                        "action": "render",
                        "seq": 3,
                        "blender_exe": "blender",
                        "structure": str(p2),
                        "structure_snapshot": {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]]},
                        "structure_token": tok2,
                        "out": str(tmp_dir / "out3.png"),
                    }
                )
                deadline = _time.monotonic() + 3.0
                while 3 not in done_seqs and _time.monotonic() < deadline:
                    _time.sleep(0.01)
                self.assertIn(3, done_seqs)
                self.assertTrue(p2.is_file())
                self.assertTrue(worker.has_structure_token(str(p2), tok2))
                p2.unlink()
                self.assertFalse(worker.has_structure_token(str(p2), tok2))

                # 3. render_final() preemption clears unwritten pending snapshot -> has_structure_token False
                ensure_entered.clear()
                release_ensure.clear()
                allow_block = True
                worker.request(
                    {
                        "action": "render",
                        "seq": 4,
                        "blender_exe": "blender",
                        "structure": str(tmp_dir / "preview_structure_v1.json"),
                        "out": str(tmp_dir / "out4.png"),
                    }
                )
                self.assertTrue(ensure_entered.wait(timeout=2.0))
                p3 = tmp_dir / "preview_structure_v3.json"
                tok3 = (3, 0)
                worker.request(
                    {
                        "action": "render",
                        "seq": 5,
                        "blender_exe": "blender",
                        "structure": str(p3),
                        "structure_snapshot": {"symbols": ["Pt"], "positions": [[0.0, 0.0, 0.0]]},
                        "structure_token": tok3,
                        "out": str(tmp_dir / "out5.png"),
                    }
                )
                self.assertTrue(worker.has_structure_token(str(p3), tok3))
                release_ensure.set()
                allow_block = False
                rc = worker.render_final(
                    {
                        "seq": 6,
                        "blender_exe": "blender",
                        "structure": str(tmp_dir / "final_struct.json"),
                        "out": str(tmp_dir / "final.png"),
                    }
                )
                self.assertEqual(rc, 0)
                self.assertFalse(p3.exists())
                self.assertFalse(worker.has_structure_token(str(p3), tok3))

                # 4. _prepare_structure_file() failure leaves has_structure_token False and cleans .tmp files
                p4 = tmp_dir / "preview_structure_v4.json"
                tok4 = (4, 0)
                errs.clear()
                worker.request(
                    {
                        "action": "render",
                        "seq": 7,
                        "blender_exe": "blender",
                        "structure": str(p4),
                        "structure_snapshot": {"bad": object()},
                        "structure_token": tok4,
                        "out": str(tmp_dir / "out7.png"),
                    }
                )
                deadline = _time.monotonic() + 3.0
                while not errs and _time.monotonic() < deadline:
                    _time.sleep(0.01)
                self.assertTrue(errs)
                self.assertFalse(p4.exists())
                self.assertFalse(worker.has_structure_token(str(p4), tok4))
                self.assertEqual(list(tmp_dir.glob(".tmp_*")), [])
            finally:
                release_ensure.set()
                worker.stop()

    def test_skill_parity_validate_cli_and_slash_commands(self) -> None:
        import hashlib
        from pathlib import Path
        from atmos_studio import core

        root = Path(__file__).resolve().parents[1]
        root_skill = root / "skills" / "atmos" / "SKILL.md"
        pkg_skill = root / "atmos_studio" / "skills" / "atmos" / "SKILL.md"
        self.assertTrue(root_skill.is_file())
        self.assertTrue(pkg_skill.is_file())
        h1 = hashlib.sha256(root_skill.read_bytes()).hexdigest()
        h2 = hashlib.sha256(pkg_skill.read_bytes()).hexdigest()
        self.assertEqual(h1, h2, "Root and packaged SKILL.md must be byte-identical")

        skill_txt = root_skill.read_text(encoding="utf-8")
        for needle in (
            "atmos validate",
            '"schema_version": "1.0"',
            '"kind"',
            '"axes"',
            '"scale_bar"',
            '"legend"',
            '"labels"',
            "dof_enabled",
            "world",
            "--vectors",
            "--vector-colormap",
            "--isosurface",
            "--iso-dual",
            "set_isosurface",
            "co_pt111_chgdiff",
            "co_pt111_mlip_forces",
        ):
            self.assertIn(needle, skill_txt)

        # translate_cli_to_actions handles atmos validate cleanly via run_cli_raw
        self.assertEqual(
            core.translate_cli_to_actions("atmos validate --strict foo.style.json"),
            [{"action": "run_cli_raw", "argv": ["validate", "--strict", "foo.style.json"]}],
        )

        # _FALLBACK_SKILL_TEXT reflects v1.0 schema and curated 6 sample keys
        from atmos_studio.core import agent_client
        self.assertIn("atmos validate", agent_client._FALLBACK_SKILL_TEXT)
        self.assertIn("co_pt111_chgdiff", agent_client._FALLBACK_SKILL_TEXT)
        self.assertIn("co_pt111_mlip_forces", agent_client._FALLBACK_SKILL_TEXT)
        self.assertIn('"kind"', agent_client._FALLBACK_SKILL_TEXT)

        # AGENT_SLASH_COMMANDS exposes /vectors, /isosurface, /validate (when PySide6 GUI extra is installed)
        import importlib.util

        if importlib.util.find_spec("PySide6") is not None:
            from atmos_studio.qt_gui.ui_builders import AGENT_SLASH_COMMANDS
            cmds = {c: (d, t) for c, d, t in AGENT_SLASH_COMMANDS}
            for k in ("/vectors", "/isosurface", "/validate"):
                self.assertIn(k, cmds)
                self.assertTrue(bool(cmds[k][0].strip()))
                self.assertTrue(bool(cmds[k][1].strip()))


if __name__ == "__main__":
    unittest.main()
