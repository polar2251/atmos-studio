"""AI copilot controller mixin for ATMOS Studio."""

from __future__ import annotations

import copy
from dataclasses import replace as _dc_replace
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
import webbrowser

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from atmos_studio.cli import package_dir
from atmos_studio.core import (
    AiProviderInfo,
    agent_log_dir,
    analyze_structure_semantics,
    append_agent_log,
    build_ai_prompt,
    build_director_critique_prompt,
    build_director_initial_prompt,
    build_guide_proposal_prompt,
    build_guided_proposals,
    check_provider_auth,
    clear_gemini_tier_cache,
    compose_multipanel_figure,
    compose_side_by_side_comparison,
    compose_top_side_figure,
    compute_adsorbate_spotlight_alphas,
    compute_state_diff_summary,
    current_agent_log_path,
    diagnose_structure,
    discover_ai_providers,
    extract_input_path,
    extract_recommended_alt_model,
    find_neighbor_atoms,
    format_agent_log_text,
    format_profile_prompt_block,
    JOURNAL_PRESETS,
    launch_provider_login,
    load_research_profile,
    load_saved_ai_keys,
    load_studio_agent_skill,
    MAX_DIRECTOR_ROUNDS,
    normalize_research_profile,
    open_folder,
    parse_director_actions,
    probe_providers_auth,
    query_atoms,
    read_recent_agent_logs,
    record_preference_event,
    run_agent_turn,
    save_ai_key,
    save_research_profile,
    summarize_structure_geometry,
    translate_cli_to_actions,
    upgrade_legacy_dict,
    validate_ai_actions_payload,
    validate_style_dict,
    validate_view_dict,
)
from atmos_studio.core.agent_context import estimate_prompt_tokens, needs_visual_snapshot
from atmos_studio.core.color_by import normalize_scope
from atmos_studio.core.crystallography import normalize_lattice_planes
from atmos_studio.core.edit_proposal import is_structure_edit_action, split_structure_edit_actions
from atmos_studio.elements import (
    normalize_atom_style_name,
    resolve_style_light_sources,
)
from atmos_studio.finishes import normalize_finish_key
from atmos_studio.viewport3d import normalize_annotations_list
from atmos_studio.qt_gui.agent_split_controller import image_long_edge
from atmos_studio.qt_gui.state_history import _deep_merge_dict
from atmos_studio.qt_gui.widgets import WrappingChoiceButton


def _win_attr(name: str, default: Any) -> Any:
    """Resolve *name* from ``atmos_studio.qt_gui.window`` at call time for mock.patch compatibility."""
    win_mod = sys.modules.get("atmos_studio.qt_gui.window")
    if win_mod is not None and hasattr(win_mod, name):
        return getattr(win_mod, name)
    return default


class AgentControllerMixin:
    """AI copilot provider discovery, auth probing, prompt execution, and action application mixin."""

    @staticmethod
    def _format_ai_provider_item(prov: AiProviderInfo) -> str:
        if not prov.installed:
            return f"{prov.label} · Not installed"
        if prov.authenticated:
            return f"{prov.label} · Ready"
        if prov.auth_kind == "hybrid" and not prov.executable:
            return f"{prov.label} · Key needed"
        if prov.auth_kind == "hybrid":
            return f"{prov.label} · Key / Sign in"
        return f"{prov.label} · Sign in"

    def _current_ai_provider(self) -> AiProviderInfo | None:
        idx = self.combo_ai_provider.currentIndex() if hasattr(self, "combo_ai_provider") else -1
        if 0 <= idx < len(self._ai_providers):
            return self._ai_providers[idx]
        return None

    def _refresh_ai_providers(self) -> None:
        prev_id = self._current_ai_provider().id if self._current_ai_provider() is not None else ""
        prev_auth = {p.id: (p.authenticated, p.auth_detail, list(p.available_models), p.default_model) for p in self._ai_providers}
        self._ai_providers = _win_attr("discover_ai_providers", discover_ai_providers)(probe_auth=False)
        for p in self._ai_providers:
            if p.installed and p.id in prev_auth and not p.authenticated:
                p.authenticated, p.auth_detail, prev_models, prev_def = prev_auth[p.id]
                if prev_models:
                    p.available_models = prev_models
                if prev_def:
                    p.default_model = prev_def

        self.combo_ai_provider.blockSignals(True)
        self.combo_ai_provider.clear()
        chosen_idx = 0
        first_auth = -1
        first_installed = -1
        for idx, prov in enumerate(self._ai_providers):
            self.combo_ai_provider.addItem(self._format_ai_provider_item(prov), prov.id)
            if prov.authenticated and first_auth < 0:
                first_auth = idx
            if prov.installed and first_installed < 0:
                first_installed = idx
            if prev_id and prov.id == prev_id:
                chosen_idx = idx
        if not prev_id:
            chosen_idx = first_auth if first_auth >= 0 else (first_installed if first_installed >= 0 else 0)
        self.combo_ai_provider.setCurrentIndex(chosen_idx)
        self.combo_ai_provider.blockSignals(False)
        self._on_ai_provider_changed()

    @staticmethod
    def _set_ai_status_state(lbl: QLabel, state: str = "") -> None:
        lbl.setProperty("status", state)
        st = lbl.style()
        if st is not None:
            st.unpolish(lbl)
            st.polish(lbl)

    def _on_ai_refresh_clicked(self) -> None:
        _win_attr("clear_gemini_tier_cache", clear_gemini_tier_cache)()
        self._set_ai_status_state(self.lbl_ai_status, "")
        self.lbl_ai_status.setText("Checking subscription status...")
        self._refresh_ai_providers()
        self._probe_ai_auth_async()

    def _probe_ai_auth_async(self) -> None:
        self._ai_auth_probed_once = True
        self._ai_auth_seq += 1
        seq = self._ai_auth_seq
        provs_snap = [
            _dc_replace(
                p,
                available_models=list(p.available_models),
                extra_models=list(p.extra_models),
                login_cmd=list(p.login_cmd),
            )
            for p in self._ai_providers
        ]

        def worker() -> None:
            res = _win_attr("probe_providers_auth", probe_providers_auth)(provs_snap)
            payload = {
                p.id: (
                    res[p.id][0],
                    res[p.id][1],
                    list(p.available_models),
                    p.default_model,
                    p.free_tier,
                    list(p.extra_models),
                )
                for p in provs_snap
                if p.id in res
            }
            self._bridge.ai_auth_done.emit(seq, payload)

        threading.Thread(target=worker, daemon=True).start()

    def _on_ai_auth_probed(self, seq: int, results_obj: Any) -> None:
        if seq != self._ai_auth_seq or not isinstance(results_obj, dict):
            return
        cur_before = self._current_ai_provider()
        cur_id_before = cur_before.id if cur_before is not None else ""
        first_auth = -1
        self.combo_ai_provider.blockSignals(True)
        for idx, prov in enumerate(self._ai_providers):
            if prov.id in results_obj:
                val = results_obj[prov.id]
                if isinstance(val, (tuple, list)) and len(val) >= 4:
                    ok, detail, mods, def_m = val[0], val[1], val[2], val[3]
                    if isinstance(mods, list) and mods:
                        prov.available_models = [str(m) for m in mods]
                    if def_m:
                        prov.default_model = str(def_m)
                    if len(val) >= 5:
                        prov.free_tier = bool(val[4])
                    if len(val) >= 6 and isinstance(val[5], list):
                        prov.extra_models = [str(m) for m in val[5]]
                else:
                    ok, detail = val[0], val[1]
                prov.authenticated = bool(ok)
                prov.auth_detail = str(detail or "")
            self.combo_ai_provider.setItemText(idx, self._format_ai_provider_item(prov))
            if prov.authenticated and first_auth < 0:
                first_auth = idx
        if first_auth >= 0 and cur_before is not None and (not cur_before.installed or not cur_before.authenticated):
            self.combo_ai_provider.setCurrentIndex(first_auth)
        self.combo_ai_provider.blockSignals(False)

        if self._ai_watching_provider_id and self._ai_watching_provider_id in results_obj:
            watched_ok = bool(results_obj[self._ai_watching_provider_id][0])
            if watched_ok:
                watched_label = next(
                    (p.label for p in self._ai_providers if p.id == self._ai_watching_provider_id),
                    self._ai_watching_provider_id,
                )
                self._ai_login_watch_id += 1
                self._ai_watching_provider_id = ""
                if hasattr(self, "ai_chat_box"):
                    self.ai_chat_box.appendPlainText(f"[System] Ready with {watched_label}!")
                self.lbl_status.setText(f"Connected: {watched_label}")
        elif cur_id_before:
            # Keep previously active item if it is already installed & authenticated
            if cur_before is not None and cur_before.authenticated:
                for idx, prov in enumerate(self._ai_providers):
                    if prov.id == cur_id_before:
                        self.combo_ai_provider.setCurrentIndex(idx)
                        break

        self._on_ai_provider_changed()

    def _visible_models_for_provider(self, prov: AiProviderInfo) -> list[str]:
        """Combine curated primary models with any user-selected extra/custom models."""
        models = list(prov.available_models) or ([prov.default_model] if prov.default_model else ["auto"])
        paid_tokens = ("-pro", "pro-", "ultra", "-argon", "-carbon", "-neon", "deep-research")
        for extra_m in self._added_ai_models.get(prov.id, []):
            em = str(extra_m or "").strip()
            if not em or em in models:
                continue
            if prov.id == "gemini" and prov.free_tier and any(tok in em.lower() for tok in paid_tokens):
                continue
            models.append(em)
        custom_m = self._custom_ai_models.get(prov.id, "").strip()
        if custom_m and custom_m not in models:
            if not (prov.id == "gemini" and prov.free_tier and any(tok in custom_m.lower() for tok in paid_tokens)):
                models.append(custom_m)
        return models

    def _on_ai_provider_changed(self, *_args: Any) -> None:
        prov = self._current_ai_provider()
        if hasattr(self, "combo_ai_model"):
            prev_model = self.combo_ai_model.currentText().strip()
            self.combo_ai_model.blockSignals(True)
            self.combo_ai_model.clear()
            if prov is not None:
                models = self._visible_models_for_provider(prov)
                for m in models:
                    self.combo_ai_model.addItem(m)
                self.combo_ai_model.addItem("Extra models...")
                if prev_model and prev_model in models:
                    self.combo_ai_model.setCurrentText(prev_model)
                elif prov.default_model and prov.default_model in models:
                    self.combo_ai_model.setCurrentText(prov.default_model)
                else:
                    self.combo_ai_model.setCurrentIndex(0)
                self._custom_ai_models[f"_last:{prov.id}"] = self.combo_ai_model.currentText()
            self.combo_ai_model.blockSignals(False)

        if prov is None:
            self.combo_ai_provider.setToolTip("Select Studio Agent backend")
            self._set_ai_status_state(self.lbl_ai_status, "")
            self.lbl_ai_status.setText("No backend configured.")
            self.btn_ai_login.show()
            self.btn_ai_login.setEnabled(False)
            self.btn_ai_key.hide()
            self._update_ai_account_summary()
            return
        self.combo_ai_provider.setToolTip(prov.quota_hint or "Select Studio Agent backend")
        if not prov.installed:
            self.btn_ai_key.hide()
            self.btn_ai_login.show()
            self.btn_ai_login.setEnabled(False)
            self.btn_ai_login.setText("Sign In")
            self._set_ai_status_state(self.lbl_ai_status, "")
            self.lbl_ai_status.setText(f"{prov.install_hint}\n{prov.quota_hint}".strip())
        elif prov.authenticated:
            self.btn_ai_login.hide()
            self.btn_ai_key.setVisible(prov.auth_kind in ("api_key", "hybrid"))
            detail = prov.auth_detail or "Ready"
            vision = " · Vision ON" if prov.supports_image else ""
            self._set_ai_status_state(self.lbl_ai_status, "ok")
            self.lbl_ai_status.setText(f"● {detail}{vision}\n{prov.quota_hint}".strip())
        else:
            self.btn_ai_key.hide()
            self.btn_ai_login.show()
            self.btn_ai_login.setEnabled(True)
            if prov.auth_kind == "hybrid" and not prov.executable:
                self.btn_ai_login.setText("Free Key")
            elif prov.auth_kind == "hybrid" and prov.executable:
                self.btn_ai_login.setText("Key / Login")
            else:
                self.btn_ai_login.setText("Sign In")
            self._set_ai_status_state(self.lbl_ai_status, "")
            if prov.free_tier:
                msg_top = prov.auth_detail or "Recommended free model ($0) — click button above to connect."
                self.lbl_ai_status.setText(f"{msg_top}\n{prov.quota_hint}".strip())
            else:
                self.lbl_ai_status.setText((prov.quota_hint or prov.install_hint).strip())
        self._update_ai_account_summary()

    def _update_ai_account_summary(self) -> None:
        lbl = getattr(self, "lbl_ai_account_summary", None)
        if lbl is None:
            return
        prov = self._current_ai_provider()
        model = self.combo_ai_model.currentText().strip() if hasattr(self, "combo_ai_model") else ""
        if model == "Extra models...":
            model = ""
        if prov is None:
            lbl.setText("Not configured")
            self._set_ai_status_state(lbl, "")
            return
        if prov.authenticated:
            text = f"● {model}" if model else f"● {prov.label}"
            lbl.setText(text)
            lbl.setToolTip(f"{prov.label} ({model or prov.default_model}) — Ready")
            self._set_ai_status_state(lbl, "ok")
        else:
            lbl.setText("Sign in needed")
            lbl.setToolTip(f"{prov.label} — Click to expand Account and sign in")
            self._set_ai_status_state(lbl, "warn")

    def _set_ai_account_expanded(self, expanded: bool, *, persist: bool = True) -> None:
        exp = bool(expanded)
        self._ai_account_expanded = exp
        hdr = getattr(self, "lbl_ai_account_hdr", None)
        if hdr is not None:
            hdr.setText("▾  Account" if exp else "▸  Account")
        body = getattr(self, "ai_account_body", None)
        if body is not None:
            body.setVisible(exp)
        card_lay = getattr(self, "_ai_account_card_layout", None)
        if card_lay is not None:
            card_lay.setSpacing(6 if exp else 0)
            card_lay.setContentsMargins(6, 8 if exp else 5, 6, 8 if exp else 5)
        self._update_ai_account_summary()
        lbl_sum = getattr(self, "lbl_ai_account_summary", None)
        if lbl_sum is not None:
            lbl_sum.setVisible(not exp)
        if persist and hasattr(self, "_save_qsettings"):
            self._save_qsettings()

    def _add_extra_models_for_provider(
        self,
        prov: AiProviderInfo,
        checked_extras: list[str],
        custom_id: str = "",
        prev_val: str = "",
    ) -> None:
        """Persist checked extra models + optional custom ID and update ``combo_ai_model``."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in list(checked_extras) + ([custom_id] if custom_id else []):
            s = str(item or "").strip()
            if s and s not in prov.available_models and s not in seen:
                seen.add(s)
                cleaned.append(s)
        self._added_ai_models[prov.id] = cleaned
        if custom_id:
            self._custom_ai_models[prov.id] = custom_id
        target = custom_id or (cleaned[0] if cleaned else "") or prev_val or prov.default_model
        self.combo_ai_model.blockSignals(True)
        self.combo_ai_model.clear()
        models = self._visible_models_for_provider(prov)
        for m in models:
            self.combo_ai_model.addItem(m)
        self.combo_ai_model.addItem("Extra models...")
        if target and target in models:
            self.combo_ai_model.setCurrentText(target)
        elif models:
            self.combo_ai_model.setCurrentIndex(0)
        self._custom_ai_models[f"_last:{prov.id}"] = self.combo_ai_model.currentText()
        self.combo_ai_model.blockSignals(False)
        self._update_ai_account_summary()

    def _open_extra_models_dialog(self, prov: AiProviderInfo, prev_val: str) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Extra Models ({prov.id})")
        dlg.resize(400, 320)
        v = QVBoxLayout(dlg)
        v.setSpacing(8)

        desc = QLabel(
            f"Primary recommended models ({', '.join(prov.available_models)}) stay pinned above.\n"
            "Check any hidden models below to add them to the dropdown, or enter a custom model ID:"
        )
        desc.setWordWrap(True)
        v.addWidget(desc)

        if prov.id == "gemini" and prov.free_tier:
            tier_lbl = QLabel("Free tier active — showing additional free-tier Gemini models only.")
            tier_lbl.setObjectName("MutedLabel")
            tier_lbl.setWordWrap(True)
            v.addWidget(tier_lbl)

        list_w = QListWidget()
        current_added = set(self._added_ai_models.get(prov.id, []))
        extra_pool: list[str] = []
        for m in list(prov.extra_models) + self._added_ai_models.get(prov.id, []):
            ms = str(m or "").strip()
            if ms and ms not in prov.available_models and ms not in extra_pool:
                extra_pool.append(ms)
        if not extra_pool:
            empty_item = QListWidgetItem("(No hidden extra models discovered for this provider)")
            empty_item.setFlags(Qt.ItemFlag.NoItemFlags)
            list_w.addItem(empty_item)
        else:
            for m in extra_pool:
                it = QListWidgetItem(m)
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(Qt.CheckState.Checked if m in current_added else Qt.CheckState.Unchecked)
                list_w.addItem(it)
        v.addWidget(list_w, 1)

        custom_entry = QLineEdit()
        custom_entry.setPlaceholderText("Or enter a custom model ID (e.g. gemini-3.8-flash-exp)...")
        custom_entry.setText(self._custom_ai_models.get(prov.id, ""))
        v.addWidget(custom_entry)

        btn_row = QHBoxLayout()
        btn_cancel = QPushButton("Cancel")
        btn_apply = QPushButton("Apply")
        btn_apply.setObjectName("PrimaryButton")
        btn_cancel.clicked.connect(dlg.reject)
        btn_apply.clicked.connect(dlg.accept)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_apply)
        v.addLayout(btn_row)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            checked: list[str] = []
            for row_i in range(list_w.count()):
                it = list_w.item(row_i)
                if (it.flags() & Qt.ItemFlag.ItemIsUserCheckable) and it.checkState() == Qt.CheckState.Checked:
                    checked.append(it.text().strip())
            custom_id = custom_entry.text().strip()
            if not custom_id:
                self._custom_ai_models.pop(prov.id, None)
            self._add_extra_models_for_provider(prov, checked, custom_id=custom_id, prev_val=prev_val)
        else:
            self.combo_ai_model.blockSignals(True)
            self.combo_ai_model.setCurrentText(prev_val)
            self.combo_ai_model.blockSignals(False)

    def _on_ai_model_changed(self, text: str) -> None:
        prov = self._current_ai_provider()
        if prov is None:
            return
        sel = str(text or "").strip()
        if sel != "Extra models...":
            if sel:
                self._custom_ai_models[f"_last:{prov.id}"] = sel
            self._update_ai_account_summary()
            return
        prev_val = self._custom_ai_models.get(f"_last:{prov.id}") or prov.default_model or (
            prov.available_models[0] if prov.available_models else "auto"
        )
        self._open_extra_models_dialog(prov, prev_val)

    def _start_ai_login_watch(self, provider: AiProviderInfo) -> None:
        self._ai_login_watch_id += 1
        wid = self._ai_login_watch_id
        self._ai_watching_provider_id = provider.id
        seq_snap = self._ai_auth_seq

        def watcher() -> None:
            for _ in range(45):
                time.sleep(2.0)
                if wid != self._ai_login_watch_id:
                    return
                ok, detail = _win_attr("check_provider_auth", check_provider_auth)(provider, timeout_s=3.5)
                if wid != self._ai_login_watch_id:
                    return
                if ok:
                    self._bridge.ai_auth_done.emit(
                        self._ai_auth_seq or seq_snap,
                        {
                            provider.id: (
                                True,
                                detail,
                                list(provider.available_models),
                                provider.default_model,
                                provider.free_tier,
                                list(provider.extra_models),
                            )
                        },
                    )
                    return

        threading.Thread(target=watcher, daemon=True).start()

    def _prompt_free_api_key_dialog(self, prov: AiProviderInfo) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle(f"{prov.label} — Free Setup ($0)")
        dlg.resize(460, 220)
        v = QVBoxLayout(dlg)
        v.setSpacing(8)
        info = QLabel(
            f"Create a 100% free key (no credit card required) at:\n{prov.key_url}\n"
            "Keys are stored only locally in ~/.atmos/ai_keys.json (avoid free tiers for confidential structures)."
        )
        info.setWordWrap(True)
        v.addWidget(info)

        btn_row1 = QHBoxLayout()
        btn_open = QPushButton("1. Open Free Key Page in Browser")
        btn_open.clicked.connect(lambda: _win_attr("webbrowser", webbrowser).open(prov.key_url))
        btn_row1.addWidget(btn_open)
        if prov.auth_kind == "hybrid" and prov.executable:
            btn_cli = QPushButton("Or Sign In via CLI")
            btn_cli.clicked.connect(lambda: (_win_attr("launch_provider_login", launch_provider_login)(prov), self._start_ai_login_watch(prov), dlg.accept()))
            btn_row1.addWidget(btn_cli)
        v.addLayout(btn_row1)

        entry = QLineEdit()
        entry.setEchoMode(QLineEdit.EchoMode.Password)
        entry.setPlaceholderText("Paste your free API key here...")
        existing = _win_attr("load_saved_ai_keys", load_saved_ai_keys)().get(prov.id, "")
        if existing:
            entry.setText(existing)
        v.addWidget(entry)

        btn_row2 = QHBoxLayout()
        btn_save = QPushButton("Save Free Key")
        btn_save.setObjectName("PrimaryButton")
        btn_clear = QPushButton("Clear")
        btn_cancel = QPushButton("Cancel")

        def _do_save() -> None:
            _win_attr("save_ai_key", save_ai_key)(prov.id, entry.text().strip())
            dlg.accept()
            self._probe_ai_auth_async()

        def _do_clear() -> None:
            _win_attr("save_ai_key", save_ai_key)(prov.id, "")
            dlg.accept()
            self._probe_ai_auth_async()

        btn_save.clicked.connect(_do_save)
        btn_clear.clicked.connect(_do_clear)
        btn_cancel.clicked.connect(dlg.reject)
        btn_row2.addWidget(btn_clear)
        btn_row2.addStretch(1)
        btn_row2.addWidget(btn_cancel)
        btn_row2.addWidget(btn_save)
        v.addLayout(btn_row2)
        dlg.exec()

    def _on_ai_key_clicked(self) -> None:
        prov = self._current_ai_provider()
        if prov is not None and prov.key_url:
            self._prompt_free_api_key_dialog(prov)

    def _show_agent_skill_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Studio Agent Skill (SKILL.md)")
        dlg.resize(680, 520)
        v = QVBoxLayout(dlg)
        txt = QPlainTextEdit()
        txt.setReadOnly(True)
        txt.setPlainText(_win_attr("load_studio_agent_skill", load_studio_agent_skill)())
        v.addWidget(txt, 1)
        btn_ok = QPushButton("Close")
        btn_ok.clicked.connect(dlg.accept)
        v.addWidget(btn_ok, alignment=Qt.AlignmentFlag.AlignRight)
        dlg.exec()

    def _on_ai_login_clicked(self) -> None:
        prov = self._current_ai_provider()
        if prov is None:
            return
        if prov.auth_kind in ("api_key", "hybrid") and prov.key_url:
            self._prompt_free_api_key_dialog(prov)
            return
        if not prov.installed:
            _win_attr("QMessageBox", QMessageBox).information(self, "Agent Subscription Setup", prov.install_hint)
            return
        launched = _win_attr("launch_provider_login", launch_provider_login)(prov)
        if launched:
            self.ai_chat_box.appendPlainText(
                f"[System] Opened sign-in window for {prov.label}. Checking status automatically..."
            )
            self.lbl_status.setText(f"Waiting for {prov.id} sign-in...")
            self._start_ai_login_watch(prov)
        else:
            self.lbl_status.setText(f"Could not launch login for {prov.label}")

    def build_ai_scene_summary(self) -> dict[str, Any]:
        """Return compact JSON-serializable state snapshot for the AI assistant."""
        syms = self._structure_cache.get("symbols", []) if self._structure_cache else []
        counts: dict[str, int] = {}
        for s in syms:
            counts[str(s)] = counts.get(str(s), 0) + 1
        sl_list = self._structure_cache.get("site_labels") if self._structure_cache else None
        unique_sites: list[str] = []
        if isinstance(sl_list, list):
            seen_s: set[str] = set()
            for lbl in sl_list:
                t = str(lbl or "").strip()
                if t and t not in seen_s:
                    seen_s.add(t)
                    unique_sites.append(t)
                    if len(unique_sites) >= 24:
                        break
        pos = self._structure_cache.get("positions", []) if self._structure_cache else []
        cell = (
            self._structure_cache.get("cell")
            if (self._structure_cache and self._structure_cache.get("has_cell"))
            else None
        )
        geom_summary = summarize_structure_geometry(syms, pos, cell) if syms else {}
        resolved_style = self._resolve_style_dict() if self._structure_cache else {}
        bond_cutoffs = dict(((resolved_style.get("bonds") or {}).get("cutoffs") or {}))
        cam_info: dict[str, Any] = {
            "preset": self._view_preset_value,
            "crop_z": self._crop_z_mode,
        }
        if self._vp_scene is not None:
            cam_info["camera_type"] = self._vp_scene.camera_type
            cam_info["ortho_scale"] = round(float(self._vp_scene.ortho_scale), 3)
        sem_obj = getattr(self, "_last_structure_semantics", None)
        if sem_obj is None and self._structure_cache is not None:
            try:
                sem_obj = analyze_structure_semantics(
                    self._structure_cache,
                    bond_rules=self._active_bond_rules() if hasattr(self, "_active_bond_rules") else None,
                )
                self._last_structure_semantics = sem_obj
            except Exception:
                sem_obj = None
        sem_compact = (
            {
                "system_class": sem_obj.get("sys_class", ""),
                "summary": sem_obj.get("summary_tokens", {}),
                "findings": [f.get("title", "") for f in sem_obj.get("findings", [])[:4]],
            }
            if isinstance(sem_obj, dict)
            else {}
        )
        prof_block = ""
        try:
            prof = self._load_active_research_profile()
            prof_block = format_profile_prompt_block(prof)
        except Exception:
            prof_block = ""
        cryst_ctx = self._agent_crystallography_context()
        return {
            **cryst_ctx,
            "loaded": self._structure_cache is not None,
            "summary": self._structure_summary,
            "atom_count": len(syms),
            "element_counts": counts,
            "unique_site_labels": unique_sites,
            "selected_atoms": {"count": len(self._selected_atoms), "indices": sorted(self._selected_atoms)[:16]},
            "geometry": geom_summary,
            "semantics": sem_compact,
            "research_profile_block": prof_block,
            "annotations": list(self._annotations),
            "has_forces": bool(self._structure_cache.get("forces")),
            "has_magmoms": bool(self._structure_cache.get("magmoms")),
            "vector_keys": sorted(str(k) for k in (self._structure_cache.get("vectors") or {}).keys())
            if isinstance(self._structure_cache.get("vectors"), dict)
            else [],
            "volumetric": copy.deepcopy(self._structure_cache.get("volumetric"))
            if isinstance(self._structure_cache.get("volumetric"), dict)
            else None,
            "isosurfaces": self._current_isosurfaces_cfg() if hasattr(self, "_current_isosurfaces_cfg") else {"enabled": False},
            "bond_cutoffs": bond_cutoffs,
            "display": {
                "style": self.combo_style.currentText(),
                "atom_style": self.combo_atom_style.currentText(),
                "texture": self.combo_texture.currentText(),
                "palette": self.combo_palette.currentText() if hasattr(self, "combo_palette") else "jmol",
                "scale": round(self.slider_scale.value() / 100.0, 2),
                "bonds": self.combo_bonds.currentText(),
                "bond_color": self.combo_bond_color.currentText(),
                "show_atoms": bool(self.chk_show_atoms.isChecked()),
                "show_cell": bool(self.chk_show_cell.isChecked()),
                "show_axes": bool(self.chk_show_axes.isChecked()),
                "show_cell_vectors": bool(self.chk_cell_vectors.isChecked()),
                "show_polyhedra": bool(self.chk_polyhedra.isChecked()),
                "poly_alpha_pct": int(self.slider_poly_alpha.value()) if hasattr(self, "slider_poly_alpha") else 36,
                "show_scale_bar": bool(self.chk_scale_bar.isChecked()),
                "show_hbonds": bool(self.chk_hbonds.isChecked()),
                "show_labels": bool(self.chk_labels.isChecked()),
                "show_legend": bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
                "z_depth_fade": bool(self.chk_z_depth_fade.isChecked()) if hasattr(self, "chk_z_depth_fade") else False,
                "slice_mode": self.combo_slice_mode.currentText() if hasattr(self, "combo_slice_mode") else "none",
                "slice_depth_pct": int(self.slider_slice_depth.value()) if hasattr(self, "slider_slice_depth") else 100,
                "z_colormap": (
                    self.combo_z_colormap.currentText()
                    if hasattr(self, "combo_z_colormap") and self._color_by_column() == "z"
                    else "none"
                ),
                "color_by": self._color_by_state(),
                "depth_fog": bool(self.chk_depth_fog.isChecked()) if hasattr(self, "chk_depth_fog") else False,
                "vectors": self.combo_vectors.currentText() if hasattr(self, "combo_vectors") else "none",
                "vector_scale": (
                    float(self._vector_exact_scale)
                    if getattr(self, "_vector_exact_scale", None) is not None
                    else (round(self.slider_vector_scale.value() / 100.0, 2) if hasattr(self, "slider_vector_scale") else 1.0)
                ),
                "vector_normalization": self.combo_vector_norm.currentText() if hasattr(self, "combo_vector_norm") else "median",
                "vector_anchor": self.combo_vector_anchor.currentText() if hasattr(self, "combo_vector_anchor") else "tail",
                "vector_colormap": self.combo_vector_colormap.currentText() if hasattr(self, "combo_vector_colormap") else "none",
                "vector_color": str(getattr(self, "_vector_custom_color", "") or "auto"),
                "vector_min_norm": (
                    float(self._vector_exact_min_norm)
                    if getattr(self, "_vector_exact_min_norm", None) is not None
                    else (float(self.spin_vector_min_norm.value()) if hasattr(self, "spin_vector_min_norm") else 0.001)
                ),
                "vector_max_len": (
                    float(self._vector_exact_max_len)
                    if getattr(self, "_vector_exact_max_len", None) is not None
                    else (float(self.spin_vector_max_len.value()) if hasattr(self, "spin_vector_max_len") else 3.5)
                ),
                "vector_shaft_radius": (
                    float(self._vector_exact_shaft_radius)
                    if getattr(self, "_vector_exact_shaft_radius", None) is not None
                    else "auto"
                ),
                "vector_head_radius": (
                    float(self._vector_exact_head_radius)
                    if getattr(self, "_vector_exact_head_radius", None) is not None
                    else "auto"
                ),
                "vector_head_fraction": (
                    float(self._vector_exact_head_fraction)
                    if getattr(self, "_vector_exact_head_fraction", None) is not None
                    else (round(self.slider_vector_head_fraction.value() / 100.0, 2) if hasattr(self, "slider_vector_head_fraction") else 0.28)
                ),
                "backdrop": self.combo_backdrop.currentText(),
                "save_bg": self.combo_save_bg.currentText(),
            },
            "light_sources": {
                "indices": sorted(self._light_atom_indices),
                "power": (
                    round(self.slider_light_power.value() / 100.0, 2)
                    if hasattr(self, "slider_light_power")
                    else round(float(getattr(self, "_light_power_fallback", 100)) / 100.0, 2)
                ),
                "halo": (
                    round(self.slider_light_halo.value() / 100.0, 2)
                    if hasattr(self, "slider_light_halo")
                    else round(float(getattr(self, "_light_halo_fallback", 100)) / 100.0, 2)
                ),
                "color": self._light_custom_color or "auto",
            },
            "dof": {
                "enabled": bool(self.chk_dof.isChecked()),
                "focus_offset": round(self.slider_dof_focus.value() / 10.0, 2),
                "blur_pct": int(self.slider_dof_blur.value()),
                "focus_atoms": sorted(self._dof_focus_atoms)[:16],
            },
            "camera": {
                **cam_info,
                "bookmarks": sorted(self._camera_bookmarks.keys()),
                "wrap": bool(self.chk_wrap.isChecked()),
            },
            "render": {
                "resolution": [self._res_w, self._res_h],
                "samples": int(self.spin_samples.value()),
            },
        }

    def _agent_crystallography_context(self) -> dict[str, Any]:
        """Lattice planes and the *cached* space group (spglib is never run just for the prompt)."""
        ctx: dict[str, Any] = {}
        planes = list(getattr(self, "_lattice_planes", None) or [])
        if planes:
            ctx["lattice_planes"] = copy.deepcopy(planes)
        info = self._current_symmetry_info() if hasattr(self, "_current_symmetry_info") else None
        if info is not None:
            ctx["symmetry"] = {
                "space_group": f"{info.international} (#{int(info.number)})",
                "orbits": len(info.orbits),
            }
        return ctx

    def _sync_agent_sel_chip(self, anchor: dict[str, Any] | None, *, reset_detach: bool = False) -> None:
        if reset_detach:
            self._agent_sel_detached = False
            self._agent_sel_detached_sig = None
        row = getattr(self, "ai_sel_chip_frame", None)
        btn = getattr(self, "btn_ai_sel_chip", None)
        if row is None or btn is None:
            return
        has_sel = bool(anchor and int(anchor.get("count", 0)) > 0)
        if not has_sel:
            self._agent_sel_detached = False
            self._agent_sel_detached_sig = None
            row.hide()
            return
        cur_sig = tuple(sorted(int(i) for i in (anchor.get("indices") or ())))
        if getattr(self, "_agent_sel_detached", False):
            if cur_sig != getattr(self, "_agent_sel_detached_sig", None):
                self._agent_sel_detached = False
                self._agent_sel_detached_sig = None
            else:
                row.hide()
                return
        raw_pill = str(anchor.get("pill_text") or "@sel").strip()
        disp_pill = raw_pill if len(raw_pill) <= 36 else (raw_pill[:35].rstrip() + "…")
        btn.setText(disp_pill)
        btn.setToolTip(
            f"{raw_pill}\n"
            "Selected atoms are automatically sent to Studio Agent as context (click to copy compact @sel tag)"
        )
        row.show()

    def _detach_agent_sel_chip(self) -> None:
        self._agent_sel_detached = True
        self._agent_sel_detached_sig = tuple(sorted(int(i) for i in getattr(self, "_selected_atoms", ())))
        row = getattr(self, "ai_sel_chip_frame", None)
        if row is not None:
            row.hide()

    def _load_active_research_profile(self) -> dict[str, Any]:
        cached = getattr(self, "_cached_research_profile", None)
        if not getattr(self, "_prompt_missing_blender", False) and isinstance(cached, dict):
            return cached
        in_p_raw = extract_input_path(self.entry_input.text()) if hasattr(self, "entry_input") else ""
        proj_dir = Path(in_p_raw).expanduser().parent if in_p_raw else None
        prof = load_research_profile(project_dir=proj_dir)
        self._cached_research_profile = prof
        return prof

    def _record_user_preference_event(self, event: dict[str, Any]) -> None:
        if not isinstance(event, dict) or not event:
            return
        if not getattr(self, "_prompt_missing_blender", False):
            return
        try:
            self._cached_research_profile = record_preference_event(event)
        except Exception:
            pass

    def _log_agent_event(self, event_type: str, payload: dict[str, Any] | None = None) -> None:
        """Persist a Studio Agent activity record to ``~/.atmos/logs/agent_YYYYMMDD.jsonl``."""
        if not getattr(self, "_prompt_missing_blender", False):
            return
        data = dict(payload or {})
        if "file" not in data:
            in_p = extract_input_path(self.entry_input.text()) if hasattr(self, "entry_input") else ""
            if in_p:
                data["file"] = Path(in_p).name
        if "atom_count" not in data and isinstance(self._structure_cache, dict):
            data["atom_count"] = len(self._structure_cache.get("symbols") or [])
        append_agent_log(event_type, data)

    def _show_agent_log_dialog(self) -> None:
        """Open a clean dialog inspecting recent Studio Agent JSONL logs & folder path."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Studio Agent Log")
        dlg.setMinimumSize(520, 420)
        dlg.resize(640, 520)
        v = QVBoxLayout(dlg)
        v.setContentsMargins(12, 12, 12, 12)
        v.setSpacing(8)

        log_path = current_agent_log_path()
        hdr = QLabel(f"Daily JSONL log file: {log_path}")
        hdr.setObjectName("MutedLabel")
        hdr.setWordWrap(True)
        hdr.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(hdr)

        viewer = QPlainTextEdit(dlg)
        viewer.setReadOnly(True)
        viewer.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        entries = read_recent_agent_logs(limit=80)
        viewer.setPlainText(format_agent_log_text(entries))
        v.addWidget(viewer, 1)

        btn_row = QHBoxLayout()
        btn_open_dir = QPushButton("Open Log Folder")
        btn_open_dir.clicked.connect(lambda: open_folder(agent_log_dir()))
        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(
            lambda: viewer.setPlainText(format_agent_log_text(read_recent_agent_logs(limit=80)))
        )
        btn_close = QPushButton("Close")
        btn_close.setProperty("primary", "true")
        btn_close.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_open_dir)
        btn_row.addWidget(btn_refresh)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_close)
        v.addLayout(btn_row)
        dlg.exec()

    def _refresh_agent_findings(self) -> None:
        """Scan loaded structure locally (<50 ms, 0 tokens) and populate 1-click Structure Findings chips."""
        self._pending_post_ai_compose = []
        card = getattr(self, "ai_findings_card", None)
        lay = getattr(self, "ai_findings_list_layout", None)
        if card is None or lay is None:
            return
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._ai_finding_buttons = []
        self._ai_finding_step_buttons = []
        if self._structure_cache is None:
            self._last_structure_semantics = None
            card.hide()
            return
        try:
            prof_lang = str(self._load_active_research_profile().get("language") or "auto").strip().lower()
            sem = analyze_structure_semantics(
                self._structure_cache,
                language=prof_lang,
                bond_rules=self._active_bond_rules() if hasattr(self, "_active_bond_rules") else None,
            )
        except Exception:
            self._last_structure_semantics = None
            card.hide()
            return
        self._last_structure_semantics = sem
        findings = sem.get("findings") or []
        if hasattr(self, "lbl_ai_findings_sys"):
            raw_cls = str(sem.get("sys_class", "") or "").replace("_", " ").strip()
            self.lbl_ai_findings_sys.setText(raw_cls.title() if raw_cls else "")
        if not findings:
            card.hide()
            return
        for finding in findings[:3]:
            title_txt = str(finding["title"]).strip()
            tip_txt = f"{finding['title']}\n{finding.get('detail', '')}\nQuery: {finding.get('query', '')}\nClick to highlight in 3D"
            btn = WrappingChoiceButton(title_txt, "", tooltip=tip_txt, trailing_glyph="›")
            btn.setProperty("finding_chip", "true")
            btn.clicked.connect(lambda _c=False, f=dict(finding): self._apply_finding_spotlight(f))
            row = QWidget()
            row_l = QHBoxLayout(row)
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(4)
            row_l.addWidget(btn, 1)
            if str(finding.get("query") or "").strip() and hasattr(self, "_add_finding_select_step"):
                btn_step = QPushButton("+ Select Step")
                btn_step.setProperty("compact", "true")
                btn_step.setProperty("pipeline_tool", "true")
                btn_step.setToolTip(f"Keep this finding as a named pipeline selection\nQuery: {finding.get('query', '')}")
                btn_step.clicked.connect(lambda _c=False, f=dict(finding): self._add_finding_select_step(f))
                row_l.addWidget(btn_step, 0, Qt.AlignmentFlag.AlignTop)
                self._ai_finding_step_buttons.append(btn_step)
            lay.addWidget(row)
            self._ai_finding_buttons.append(btn)
        card.show()

    def _apply_finding_spotlight(self, finding: dict[str, Any]) -> None:
        if self._structure_cache is None:
            return
        acts = finding.get("actions")
        if isinstance(acts, list) and acts:
            self._log_agent_event(
                "finding_click",
                {
                    "finding_id": finding.get("id", ""),
                    "title": finding.get("title", ""),
                    "actions": acts,
                },
            )
            self.apply_ai_actions(acts, record_undo=True, trigger_preview=True)
            self._flash_status(f"Highlighted: {finding.get('title', 'finding')}", 2200)

    def _start_local_guided_proposals(self) -> None:
        """Fallback local 0-token Guide Me cards when AI is not signed in or temporarily unavailable."""
        prof = self._load_active_research_profile()
        cards = build_guided_proposals(
            self._structure_cache,
            semantics=self._last_structure_semantics,
            profile=prof,
            selected=sorted(self._selected_atoms),
        )
        self._guided_proposals_queue = list(cards)
        self._guided_choices_so_far = []
        self._guided_actions_so_far = []
        self._guided_needs_ai = False
        if not self._guided_proposals_queue:
            self._dismiss_proposal_card()
            return
        first = self._guided_proposals_queue.pop(0)
        total = 1 + len(self._guided_proposals_queue)
        self._show_proposal_card(first, step_label=f"Guide Me · Step 1/{total}")

    def _start_guided_grill_me(self, *, prefer_ai: bool = True) -> None:
        """Start AI-generated Guide Me proposal cards (with automatic local fallback when signed out)."""
        if self._structure_cache is None:
            self._flash_status("Load a structure first to use Guide Me", 2200)
            return
        if hasattr(self, "toggle_agent_panel"):
            self.toggle_agent_panel(True)
        dock = getattr(self, "agent_dock", None)
        if dock is not None and hasattr(dock, "set_compact") and dock.is_compact:
            dock.set_compact(False)
        prov = self._current_ai_provider()
        if prefer_ai and prov is not None and prov.authenticated and not self._ai_busy:
            self._request_ai_guide_proposal(feedback="", prev_card=None)
            return
        self._start_local_guided_proposals()

    def _show_proposal_loading_state(self, *, is_refine: bool = False) -> None:
        frame = getattr(self, "ai_proposal_card", None)
        if frame is None:
            return
        is_ko = str(self._load_active_research_profile().get("language") or "auto").strip().lower() == "ko"
        if hasattr(self, "lbl_proposal_title"):
            self.lbl_proposal_title.setText(
                ("Guide Me · 카드 재구성" if is_refine else "Guide Me · AI 분석")
                if is_ko
                else ("Guide Me · Refining" if is_refine else "Guide Me · AI Proposal")
            )
        if hasattr(self, "lbl_proposal_question"):
            self.lbl_proposal_question.setText(
                ("요청을 반영해 새 선택 카드를 만들고 있습니다..." if is_refine else "현재 구조와 뷰포트를 분석해 맞춤 카드를 제안하는 중...")
                if is_ko
                else ("Revising proposal cards from your feedback..." if is_refine else "Analyzing structure & viewport for tailored proposals...")
            )
        if hasattr(self, "lbl_proposal_loading"):
            self.lbl_proposal_loading.setText(
                "잠시만 기다려 주세요 (× 버튼으로 취소 가능)" if is_ko else "Waiting for AI response (click × to cancel)"
            )
            self.lbl_proposal_loading.show()
        for btn in getattr(self, "_proposal_option_buttons", []):
            btn.setEnabled(False)
        if hasattr(self, "entry_proposal_custom"):
            self.entry_proposal_custom.setEnabled(False)
        if hasattr(self, "btn_proposal_refine"):
            self.btn_proposal_refine.setEnabled(False)
        if hasattr(self, "btn_proposal_accept_rec"):
            self.btn_proposal_accept_rec.setVisible(False)
        if hasattr(self, "ai_chat_box"):
            self.ai_chat_box.setMinimumHeight(64)
            self.ai_chat_box.setMaximumHeight(88)
        frame.show()
        if hasattr(self, "ai_scroll") and self.ai_scroll is not None:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(30, lambda f=frame: self.ai_scroll.ensureWidgetVisible(f, 0, 16))

    def _request_ai_guide_proposal(
        self,
        *,
        feedback: str = "",
        prev_card: dict[str, Any] | None = None,
    ) -> None:
        """Ask the connected AI provider to generate or refine a tailored ``propose_choices`` card."""
        if self._structure_cache is None or self._ai_busy:
            return
        prov = self._current_ai_provider()
        if prov is None or not prov.authenticated:
            is_ko = str(self._load_active_research_profile().get("language") or "auto").strip().lower() == "ko"
            if hasattr(self, "_set_ai_account_expanded"):
                self._set_ai_account_expanded(True, persist=False)
            self._flash_status(
                "AI 카드 재제안을 사용하려면 Account에서 먼저 로그인해 주세요."
                if is_ko
                else "Sign in under Account to ask AI for custom card revisions.",
                3000,
            )
            return
        prof = self._load_active_research_profile()
        sem = self._last_structure_semantics
        if not isinstance(sem, dict):
            try:
                sem = analyze_structure_semantics(
                    self._structure_cache,
                    selected=sorted(self._selected_atoms),
                    language=str(prof.get("language") or "auto"),
                    bond_rules=self._active_bond_rules() if hasattr(self, "_active_bond_rules") else None,
                )
                self._last_structure_semantics = sem
            except Exception:
                sem = None
        fb_clean = str(feedback or "").strip()
        guide_prompt = build_guide_proposal_prompt(
            semantics_summary=sem,
            profile=prof,
            selected_count=len(self._selected_atoms),
            prev_card=prev_card,
            user_feedback=fb_clean,
        )
        self._guided_proposals_queue = []
        self._guided_choices_so_far = []
        self._guided_actions_so_far = []
        self._guided_needs_ai = True
        self._ai_guide_is_refinement = bool(fb_clean)
        self._ai_guide_prev_card = copy.deepcopy(prev_card) if isinstance(prev_card, dict) else None
        self._show_proposal_loading_state(is_refine=bool(fb_clean))
        self._log_agent_event(
            "guide_me_refine" if fb_clean else "guide_me_ai_request",
            {
                "feedback": fb_clean,
                "had_prev_card": isinstance(prev_card, dict),
            },
        )
        display_msg = f"[Guide] {fb_clean}" if fb_clean else "[Guide] Propose tailored figure options"
        self.send_ai_message(
            display_msg,
            _director_round=1,
            _director_prompt_override=guide_prompt,
            _director_goal_override=fb_clean or "Guide Me proposal",
            _proposal_only=True,
        )

    def _on_proposal_custom_submit(self) -> None:
        if not hasattr(self, "entry_proposal_custom"):
            return
        txt = self.entry_proposal_custom.text().strip()
        if not txt or self._ai_busy:
            return
        self.entry_proposal_custom.setText("")
        prev = getattr(self, "_active_proposal_card", None)
        self._request_ai_guide_proposal(feedback=txt, prev_card=prev)

    def _show_proposal_card(self, card: dict[str, Any], *, step_label: str = "") -> None:
        frame = getattr(self, "ai_proposal_card", None)
        lay = getattr(self, "proposal_options_layout", None)
        if frame is None or lay is None:
            return
        dock = getattr(self, "agent_dock", None)
        if dock is not None and hasattr(dock, "set_compact") and getattr(dock, "is_compact", False):
            dock.set_compact(False)
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._proposal_option_buttons = []
        self._active_proposal_card = dict(card)
        is_ko = str(self._load_active_research_profile().get("language") or "auto").strip().lower() == "ko"
        title = step_label or str(card.get("title") or "AI Proposal")
        if hasattr(self, "lbl_proposal_title"):
            self.lbl_proposal_title.setText(title)
        if hasattr(self, "lbl_proposal_question"):
            self.lbl_proposal_question.setText(str(card.get("question") or "Choose how to proceed:"))
        if hasattr(self, "lbl_proposal_loading"):
            self.lbl_proposal_loading.hide()
        opts = [o for o in (card.get("options") or []) if isinstance(o, dict)]
        for idx_o, opt in enumerate(opts):
            is_rec = bool(opt.get("recommended", False))
            prefix = f"★ {idx_o + 1}. " if is_rec else f"{idx_o + 1}. "
            title_txt = f"{prefix}{opt.get('label', 'Option')}"
            detail = str(opt.get("detail") or "").strip()
            full_tip = f"{title_txt}\n{detail}" if detail else title_txt
            btn = WrappingChoiceButton(title_txt, detail, tooltip=full_tip)
            btn.setProperty("proposal_opt", "true")
            if is_rec:
                btn.setProperty("proposal_rec", "true")
            btn.clicked.connect(lambda _c=False, o=dict(opt): self._on_proposal_option_clicked(o))
            lay.addWidget(btn)
            self._proposal_option_buttons.append(btn)
        if hasattr(self, "entry_proposal_custom"):
            self.entry_proposal_custom.setEnabled(True)
            self.entry_proposal_custom.setPlaceholderText(
                "예: 1번에 다른 색..." if is_ko else "Or tweak (e.g. #1 colors)..."
            )
        if hasattr(self, "btn_proposal_refine"):
            self.btn_proposal_refine.setEnabled(True)
            self.btn_proposal_refine.setText("재제안" if is_ko else "Refine")
        if hasattr(self, "btn_proposal_accept_rec"):
            has_rec = any(bool(o.get("recommended", False)) for o in opts) or bool(opts)
            self.btn_proposal_accept_rec.setVisible(has_rec)
        if hasattr(self, "ai_chat_box"):
            self.ai_chat_box.setMinimumHeight(64)
            self.ai_chat_box.setMaximumHeight(88)
        frame.show()
        if hasattr(self, "ai_scroll") and self.ai_scroll is not None:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(30, lambda f=frame: self.ai_scroll.ensureWidgetVisible(f, 0, 16))

    def _dismiss_proposal_card(self) -> None:
        if getattr(self, "_ai_guide_proposal_seq", 0) and getattr(self, "_ai_busy", False):
            self._on_ai_stop_clicked()
        self._ai_guide_proposal_seq = 0
        self._ai_guide_is_refinement = False
        self._ai_guide_prev_card = None
        self._active_proposal_card = None
        self._guided_proposals_queue = []
        self._guided_choices_so_far = []
        self._guided_actions_so_far = []
        self._guided_needs_ai = False
        frame = getattr(self, "ai_proposal_card", None)
        if frame is not None:
            frame.hide()
        if hasattr(self, "ai_chat_box"):
            self.ai_chat_box.setMinimumHeight(165)
            self.ai_chat_box.setMaximumHeight(16777215)

    def _on_proposal_accept_recommended(self) -> None:
        card = getattr(self, "_active_proposal_card", None)
        if not isinstance(card, dict):
            return
        opts = [o for o in (card.get("options") or []) if isinstance(o, dict)]
        if not opts:
            self._dismiss_proposal_card()
            return
        chosen = next((o for o in opts if o.get("recommended")), opts[0])
        self._on_proposal_option_clicked(chosen)

    def _on_proposal_option_clicked(self, opt: dict[str, Any]) -> None:
        card = getattr(self, "_active_proposal_card", None) or {}
        card_id = str(card.get("id") or "").strip().lower()
        opt_id = str(opt.get("id") or "").strip()
        if opt_id:
            if "focus" in card_id:
                self._record_user_preference_event({"proposal_focus": opt_id})
            elif "style" in card_id:
                self._record_user_preference_event({"proposal_style": opt_id})
            elif "output" in card_id:
                self._record_user_preference_event({"proposal_output": opt_id})
        if opt.get("requires_ref_image") and not getattr(self, "_ai_ref_image_path", ""):
            self._on_browse_ref_image()
        if opt.get("send_to_ai") or opt.get("requires_ref_image"):
            self._guided_needs_ai = True
        compose_mode = str(opt.get("compose_mode") or "").strip().lower()
        if compose_mode == "top_side":
            self._guided_actions_so_far.append({"action": "compose_panels", "source": "current_top_side"})
        elif compose_mode == "multipanel":
            in_p_cur = extract_input_path(self.entry_input.text()) if hasattr(self, "entry_input") else ""
            if len(getattr(self, "_trajectory_frames", [])) > 1 and in_p_cur:
                self._guided_actions_so_far.append({"action": "compose_panels", "source": in_p_cur, "n_panels": 4, "grid": "2x2"})
            else:
                folder = _win_attr("QFileDialog", QFileDialog).getExistingDirectory(
                    self, "Select Structure Folder for Multi-Panel Figure"
                )
                if folder:
                    self._guided_actions_so_far.append({"action": "compose_panels", "source": folder, "n_panels": 4, "grid": "2x2"})
        immediate_acts = opt.get("actions")
        if isinstance(immediate_acts, list) and immediate_acts:
            self._guided_actions_so_far.extend(copy.deepcopy(immediate_acts))
        label_str = str(opt.get("label") or "").strip()
        self._log_agent_event(
            "guide_me_choice",
            {
                "step": card_id or "proposal",
                "option": opt_id or label_str,
                "label": label_str,
                "compose_mode": compose_mode,
                "actions": immediate_acts if isinstance(immediate_acts, list) else [],
            },
        )
        prompt_piece = str(opt.get("prompt") or opt.get("prompt_hint") or label_str).strip()
        if prompt_piece:
            self._guided_choices_so_far.append(prompt_piece)

        # If we have queued local Guide Me steps, advance to the next card
        if self._guided_proposals_queue:
            nxt = self._guided_proposals_queue.pop(0)
            done_n = len(self._guided_choices_so_far) + 1
            total_n = done_n + len(self._guided_proposals_queue)
            self._show_proposal_card(nxt, step_label=f"Guide Me · Step {done_n}/{total_n}")
            return

        # Final step reached: apply deterministic immediate actions immediately (instant feedback)
        acts_to_apply = list(self._guided_actions_so_far)
        choices_summary = "; ".join(self._guided_choices_so_far)
        wants_ai = bool(
            getattr(self, "_guided_needs_ai", False)
            or opt.get("send_to_ai")
            or (not acts_to_apply and bool(choices_summary or prompt_piece))
        )
        self._dismiss_proposal_card()

        prov = self._current_ai_provider()
        will_send_ai = bool(wants_ai and prov is not None and prov.authenticated and not self._ai_busy)
        deferred_compose_acts: list[dict[str, Any]] = []
        if will_send_ai:
            immediate_non_compose: list[dict[str, Any]] = []
            for a_item in acts_to_apply:
                if str(a_item.get("action") or "").strip().lower() == "compose_panels":
                    deferred_compose_acts.append(a_item)
                else:
                    immediate_non_compose.append(a_item)
            acts_to_apply = immediate_non_compose
        self._pending_post_ai_compose = list(deferred_compose_acts)

        if acts_to_apply:
            try:
                before_g = self._capture_undo_state() if self._structure_cache is not None else None
                applied_g = self.apply_ai_actions(acts_to_apply, record_undo=True, trigger_preview=not will_send_ai)
                after_g = self._capture_undo_state() if self._structure_cache is not None else None
                diff_g = compute_state_diff_summary(before_g, after_g) if (before_g and after_g) else ""
                self._log_agent_event(
                    "actions_applied",
                    {
                        "source": "guide_me",
                        "prompt": choices_summary,
                        "applied": applied_g,
                        "diff": diff_g,
                        "actions": acts_to_apply,
                    },
                )
                is_ko = str(self._load_active_research_profile().get("language") or "auto").strip().lower() == "ko"
                if is_ko:
                    self.ai_chat_box.appendPlainText(f"\n[Guide Me] 적용 완료: {choices_summary}")
                else:
                    self.ai_chat_box.appendPlainText(f"\n[Guide Me] Applied: {choices_summary}")
                self.btn_ai_keep_turn.show()
                self.btn_ai_undo_turn.show()
                self._flash_status("Applied Guide Me proposal (Ctrl+Z to undo)", 2400)
            except Exception as exc:
                self._pending_post_ai_compose = []
                self._log_agent_event(
                    "error",
                    {"source": "guide_me", "prompt": choices_summary, "error": str(exc), "actions": acts_to_apply},
                )
                self.ai_chat_box.appendPlainText(f"\n[Guide Me Error] {exc}")
            if will_send_ai:
                is_ko = str(self._load_active_research_profile().get("language") or "auto").strip().lower() == "ko"
                if is_ko:
                    self.send_ai_message(f"선택한 기준으로 이 그림을 다듬어줘 (한국어로 답변): {choices_summary}")
                else:
                    self.send_ai_message(f"Refine this figure based on my choices: {choices_summary}")
            return

        if will_send_ai and (choices_summary or prompt_piece):
            is_ko = str(self._load_active_research_profile().get("language") or "auto").strip().lower() == "ko"
            if is_ko:
                self.send_ai_message(f"선택한 기준으로 이 그림을 다듬어줘 (한국어로 답변): {choices_summary or prompt_piece}")
            else:
                self.send_ai_message(choices_summary or prompt_piece)
            return

        if prompt_piece:
            self.send_ai_message(choices_summary or prompt_piece)

    def _set_ai_ref_image(self, path_str: str) -> None:
        p = Path(str(path_str or "")).expanduser()
        if not p.is_file():
            return
        self._ai_ref_image_path = str(p.resolve())
        if hasattr(self, "lbl_ai_ref_img"):
            self.lbl_ai_ref_img.setText(f"Ref: {p.name}")
            self.lbl_ai_ref_img.setToolTip(str(p.resolve()))
        if hasattr(self, "ai_ref_img_frame"):
            self.ai_ref_img_frame.show()
        self._flash_status(f"Attached reference figure: {p.name}", 2200)

    def _clear_ai_ref_image(self) -> None:
        self._ai_ref_image_path = ""
        if hasattr(self, "ai_ref_img_frame"):
            self.ai_ref_img_frame.hide()

    def _on_browse_ref_image(self) -> None:
        fn, _ = _win_attr("QFileDialog", QFileDialog).getOpenFileName(
            self,
            "Select Reference Figure Image",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if fn:
            self._set_ai_ref_image(fn)

    def _on_ai_ref_image_pasted(self, img_obj: Any) -> None:
        try:
            ref_out = Path(self._preview_tmp_dir.name) / f"ref_paste_{int(time.time() * 1000)}.png"
            if hasattr(img_obj, "save") and img_obj.save(str(ref_out), "PNG"):
                self._set_ai_ref_image(str(ref_out))
        except Exception as exc:
            self._flash_status(f"Could not attach pasted image: {exc}", 2400)

    def _capture_agent_visual_image(
        self, prompt_text: str = "", round_num: int = 1, req_seq: int = 0
    ) -> tuple[str | None, bool]:
        """Capture viewport snapshot, or stitch [Reference | Current] when a Reference Figure is attached.

        The vision mode (Auto / Always / Off) decides whether the viewport is captured at all; Auto
        keeps deterministic command turns text-only. A captured snapshot is downscaled to a 512 px long
        edge. An explicitly attached Reference Figure is always sent. Returns
        ``(image_path, is_side_by_side_ref)``.
        """
        prov = self._current_ai_provider()
        if prov is None or not prov.supports_image:
            return (None, False)
        ref_path = str(getattr(self, "_ai_ref_image_path", "") or "").strip()
        has_ref = bool(ref_path) and Path(ref_path).is_file()
        want_view = self._vp_scene is not None and needs_visual_snapshot(
            str(prompt_text or ""),
            mode=self.ai_vision_mode() if hasattr(self, "ai_vision_mode") else "auto",
            has_ref_image=has_ref,
            auto_director=bool(self._director_active and int(round_num) > 1),
        )
        snap_out: Path | None = None
        if want_view:
            try:
                snap_out = self._save_agent_view_snapshot(
                    Path(self._preview_tmp_dir.name) / f"ai_view_s{req_seq}_r{round_num}.png"
                )
            except Exception:
                snap_out = None
        if has_ref:
            if snap_out is not None and snap_out.is_file():
                try:
                    stitched = Path(self._preview_tmp_dir.name) / f"ai_ref_compare_s{req_seq}_r{round_num}.png"
                    compose_side_by_side_comparison(ref_path, snap_out, stitched)
                    return (str(stitched), True)
                except Exception:
                    return (str(snap_out), False)
            return (ref_path, False)
        return (str(snap_out) if snap_out is not None else None, False)

    def _on_ai_send_clicked(self) -> None:
        dock = getattr(self, "agent_dock", None)
        if dock is not None and hasattr(dock, "set_compact") and dock.is_compact:
            dock.set_compact(False)
        self.send_ai_message(self.entry_ai_prompt.text())

    def send_ai_message(
        self,
        prompt_text: str,
        *,
        _director_round: int = 1,
        _director_prompt_override: str | None = None,
        _director_goal_override: str | None = None,
        _proposal_only: bool = False,
    ) -> None:
        msg = str(prompt_text or "").strip()
        if not msg or self._ai_busy:
            return
        prov = self._current_ai_provider()
        if prov is None:
            return
        is_round_one = _director_round <= 1
        if is_round_one:
            if not _proposal_only:
                if self.entry_ai_prompt.text().strip() == msg:
                    self.entry_ai_prompt.setText("")
                self.entry_ai_prompt.record_prompt(msg)
                if self._prompt_missing_blender:
                    try:
                        hist_p = Path.home() / ".atmos" / "agent_history.json"
                        hist_p.parent.mkdir(parents=True, exist_ok=True)
                        hist_p.write_text(json.dumps(self.entry_ai_prompt._history[-50:], ensure_ascii=False), encoding="utf-8")
                    except Exception:
                        pass
                self.ai_chat_box.appendPlainText(f"\nYou: {msg}")
                self._dismiss_proposal_card()
            elif getattr(self, "_ai_guide_is_refinement", False):
                self.ai_chat_box.appendPlainText(f"\nYou: {msg}")
            self._director_round = 1
            self._director_goal = _director_goal_override or msg
            self._director_before_snap = self._capture_undo_state() if self._structure_cache is not None else None
            self._director_applied_total = 0
            self._director_notes = []
            self._director_active = False if _proposal_only else bool(
                hasattr(self, "chk_ai_auto_director") and self.chk_ai_auto_director.isChecked()
            )
            self._ai_user_explored_while_busy = False
            split_staging = (
                not _proposal_only
                and self._structure_cache is not None
                and hasattr(self, "_agent_split_toggle_on")
                and self._agent_split_toggle_on()
            )
            if split_staging:
                # One clean proposal turn into the right pane instead of 3 rounds over the live scene
                self._director_active = False
            elif not _proposal_only and hasattr(self, "_close_agent_compare"):
                self._close_agent_compare()
        else:
            self._director_round = int(_director_round)
            split_staging = False

        self._ai_req_seq += 1
        seq = self._ai_req_seq
        self._ai_guide_proposal_seq = seq if _proposal_only else 0
        img_path, is_side_by_side = self._capture_agent_visual_image(
            prompt_text=msg, round_num=self._director_round, req_seq=seq
        )
        scene_ctx = self.build_ai_scene_summary()
        sel_detached = bool(getattr(self, "_agent_sel_detached", False))
        req_sel = set() if sel_detached else set(self._selected_atoms)
        if sel_detached:
            scene_ctx["selected_atoms"] = {"count": 0, "indices": []}

        if _director_prompt_override is not None:
            effective_msg = _director_prompt_override
        elif self._director_active or is_side_by_side:
            effective_msg = build_director_initial_prompt(
                msg,
                has_ref_image=is_side_by_side,
                auto_director_enabled=self._director_active,
            )
        else:
            effective_msg = msg

        full_prompt = _win_attr("build_ai_prompt", build_ai_prompt)(effective_msg, scene_ctx, self._ai_chat_history)
        img_edge = image_long_edge(img_path) if img_path else 0
        est_tokens = estimate_prompt_tokens(full_prompt, has_image=bool(img_path), image_long_edge=img_edge or 512)
        vision_mode = self.ai_vision_mode() if hasattr(self, "ai_vision_mode") else "auto"
        if hasattr(self, "_update_ai_token_badge"):
            ref_path = str(getattr(self, "_ai_ref_image_path", "") or "").strip()
            has_ref_only = bool(img_path) and not is_side_by_side and bool(ref_path) and img_path == ref_path
            img_desc = (
                "text + reference + 512 px viewport image"
                if is_side_by_side
                else ("text + reference image" if has_ref_only else "text + 512 px viewport image")
            )
            self._update_ai_token_badge(est_tokens, vision=bool(img_path), image_desc=img_desc)
        self._pending_ai_user_msg = self._director_goal if is_round_one else ""
        self._ai_req_struct_ver = int(self._structure_version)
        self._ai_req_state_rev = int(getattr(self, "_scene_state_rev", 0))
        self._ai_req_selected_atoms = set(req_sel)
        self._ai_req_input = self.entry_input.text().strip()
        cancel_ev = threading.Event()
        self._ai_cancel_event = cancel_ev
        self._ai_busy = True
        self._ai_active_tab_seq = seq
        active_sess = self._active_session() if hasattr(self, "_active_session") else None
        job_doc_id = active_sess.doc_id if active_sess is not None else ""
        job_token = active_sess.agent_state.session_token if active_sess is not None else ""
        if active_sess is not None:
            active_sess.agent_state.ai_busy = True
            active_sess.agent_state.active_seq = seq
            active_sess.agent_state.cancel_event = cancel_ev
        bindings = getattr(self, "_ai_job_bindings", None)
        if not isinstance(bindings, dict):
            bindings = {}
            self._ai_job_bindings = bindings
        bindings[seq] = {
            "doc_id": job_doc_id,
            "session_token": job_token,
            "cancel_event": cancel_ev,
            "user_msg": self._pending_ai_user_msg,
            "proposal_only": bool(_proposal_only),
            "director_round": int(self._director_round),
            "req_struct_rev": (int(active_sess.struct_revision) if active_sess is not None else int(self._structure_version)),
            "req_state_rev": int(getattr(self, "_scene_state_rev", 0)),
            "req_selected_atoms": set(req_sel),
            "req_input": self.entry_input.text().strip(),
        }
        self.btn_ai_send.setEnabled(False)
        self.btn_ai_send.setText(f"R{self._director_round}..." if self._director_active else "...")
        self.btn_ai_stop.show()
        self.btn_ai_retry_alt.hide()
        if hasattr(self, "btn_ai_keep_turn"):
            self.btn_ai_keep_turn.hide()
        chosen_model = self.combo_ai_model.currentText().strip() if hasattr(self, "combo_ai_model") else ""
        if chosen_model in ("Extra models...", "Custom model..."):
            chosen_model = self._custom_ai_models.get(f"_last:{prov.id}", "").strip() or (prov.default_model or "")
        r_tag = f" [Round {self._director_round}/{MAX_DIRECTOR_ROUNDS}]" if self._director_active else ""
        self.lbl_status.setText(f"Asking {prov.id} ({chosen_model or 'auto'}){r_tag}...")
        if split_staging and hasattr(self, "_open_agent_thinking_compare"):
            self._open_agent_thinking_compare(replace_other=True)
        self._ai_req_started_at = time.monotonic()
        self._log_agent_event(
            "user_prompt",
            {
                "seq": seq,
                "round": int(self._director_round),
                "provider": prov.id,
                "model": chosen_model or prov.default_model,
                "auto_director": bool(self._director_active),
                "has_image": bool(img_path),
                "has_ref": bool(is_side_by_side),
                "vision_mode": vision_mode,
                "est_tokens": int(est_tokens),
                "split_staging": bool(split_staging),
                "prompt": msg,
            },
        )

        def worker() -> None:
            reply, actions, err = _win_attr("run_agent_turn", run_agent_turn)(
                prov,
                full_prompt,
                image_path=img_path,
                cwd=str(Path.cwd()),
                model=chosen_model or None,
                cancel_event=cancel_ev,
            )
            self._bridge.ai_done.emit(seq, reply, actions, err)

        threading.Thread(target=worker, daemon=True).start()

    def _on_ai_stop_clicked(self) -> None:
        if not self._ai_busy:
            return
        active_sess = self._active_session() if hasattr(self, "_active_session") else None
        stop_seq = int(
            getattr(self, "_ai_active_tab_seq", 0)
            or (active_sess.agent_state.active_seq if active_sess is not None else 0)
            or self._ai_req_seq
        )
        bindings = getattr(self, "_ai_job_bindings", None)
        stopped_binding = bindings.get(stop_seq) if isinstance(bindings, dict) else None
        ev_to_set = (
            self._ai_cancel_event
            or (stopped_binding.get("cancel_event") if isinstance(stopped_binding, dict) else None)
            or (active_sess.agent_state.cancel_event if active_sess is not None else None)
        )
        if ev_to_set is not None:
            ev_to_set.set()
        self._ai_req_seq += 1
        self._ai_cancel_event = None
        self._ai_active_tab_seq = 0
        self._ai_busy = False
        if active_sess is not None:
            active_sess.agent_state.ai_busy = False
            active_sess.agent_state.active_seq = 0
            active_sess.agent_state.cancel_event = None
        had_partial = self._director_active and self._director_applied_total > 0
        self._director_active = False
        self._pending_post_ai_compose = []
        if hasattr(self, "_cancel_agent_split_staging"):
            self._cancel_agent_split_staging()
        if had_partial and self._structure_cache is not None:
            self._record_history_snapshot()
            self._request_blender_preview()
            self.btn_ai_undo_turn.show()
        self.btn_ai_send.setEnabled(True)
        self.btn_ai_send.setText("Send")
        self.btn_ai_stop.hide()
        self.ai_chat_box.appendPlainText("[Agent request cancelled]")
        self.lbl_status.setText("Agent request cancelled")

    def _on_ai_retry_alt_clicked(self) -> None:
        alt = self._ai_alt_model_suggestion.strip()
        prompt = self._last_failed_ai_prompt.strip()
        if not alt or not prompt or self._ai_busy:
            return
        self.btn_ai_retry_alt.hide()
        if self.combo_ai_model.findText(alt) < 0:
            self.combo_ai_model.insertItem(0, alt)
        self.combo_ai_model.setCurrentText(alt)
        self.send_ai_message(prompt)

    def _on_ai_keep_turn_clicked(self) -> None:
        self._record_user_preference_event(
            {
                "director_outcome": "kept",
                "backdrop": self.combo_backdrop.currentText() if hasattr(self, "combo_backdrop") else "",
                "palette": self.combo_palette.currentText() if hasattr(self, "combo_palette") else "",
                "texture": self.combo_texture.currentText() if hasattr(self, "combo_texture") else "",
                "polyhedra": bool(self.chk_polyhedra.isChecked()) if hasattr(self, "chk_polyhedra") else False,
            }
        )
        self._log_agent_event("user_feedback", {"outcome": "kept"})
        if hasattr(self, "btn_ai_keep_turn"):
            self.btn_ai_keep_turn.hide()
        self._flash_status("Saved preference to local Research Profile memory", 2000)

    def _on_ai_undo_turn_clicked(self) -> None:
        self._record_user_preference_event({"director_outcome": "undone"})
        self._log_agent_event("user_feedback", {"outcome": "undone"})
        self.undo()
        self.btn_ai_undo_turn.hide()
        if hasattr(self, "btn_ai_keep_turn"):
            self.btn_ai_keep_turn.hide()

    def _on_ai_response_done(self, seq: int, reply: str, actions_obj: Any, err: str) -> None:
        bindings = getattr(self, "_ai_job_bindings", None)
        binding = bindings.pop(seq, None) if isinstance(bindings, dict) else None
        cur_sess = self._active_session() if hasattr(self, "_active_session") else None
        cur_doc_id = cur_sess.doc_id if cur_sess is not None else ""
        cur_token = cur_sess.agent_state.session_token if cur_sess is not None else ""
        if binding is not None:
            if binding["cancel_event"].is_set():
                for s in getattr(self, "_doc_sessions", ()) or ():
                    if (
                        s.doc_id == binding["doc_id"]
                        and s.agent_state.session_token == binding["session_token"]
                        and int(getattr(s.agent_state, "active_seq", 0)) == int(seq)
                    ):
                        s.agent_state.ai_busy = False
                        s.agent_state.active_seq = 0
                        s.agent_state.cancel_event = None
                        break
                return
            if binding["doc_id"] != cur_doc_id or binding["session_token"] != cur_token:
                owner = next(
                    (
                        s
                        for s in (getattr(self, "_doc_sessions", ()) or ())
                        if s.doc_id == binding["doc_id"] and s.agent_state.session_token == binding["session_token"]
                    ),
                    None,
                )
                if owner is not None:
                    st = owner.agent_state
                    st.ai_busy = False
                    st.active_seq = 0
                    st.cancel_event = None
                    st.director_active = False
                    if err:
                        st.pending_chat_lines.append(f"[Error] {err}")
                    else:
                        u_msg = str(binding.get("user_msg") or "")
                        if u_msg:
                            st.chat_history.append(("user", u_msg))
                        st.chat_history.append(("assistant", reply))
                        if len(st.chat_history) > 12:
                            st.chat_history = st.chat_history[-12:]
                        raw_bg = actions_obj if isinstance(actions_obj, list) else []
                        parsed_bg = parse_director_actions(raw_bg)
                        done_bg = str(parsed_bg.get("done_summary") or "").strip()
                        done_tag_bg = f"\n[Verified: {done_bg}]" if done_bg else ""
                        bg_note = (
                            "\n[Background reply arrived while viewing another tab; scene left unchanged]"
                            if (parsed_bg["exec_actions"] or parsed_bg["edit_ops"])
                            else ""
                        )
                        if not binding.get("proposal_only"):
                            st.pending_chat_lines.append(f"Agent: {reply}{done_tag_bg}{bg_note}")
                        if parsed_bg["proposal_card"] is not None:
                            st.proposal_card = copy.deepcopy(parsed_bg["proposal_card"])
                return
            tab_seq = int(
                getattr(self, "_ai_active_tab_seq", 0)
                or (cur_sess.agent_state.active_seq if cur_sess is not None else 0)
            )
            if tab_seq and seq != tab_seq:
                return
        else:
            if seq != self._ai_req_seq:
                return
            if self._ai_cancel_event is not None and self._ai_cancel_event.is_set():
                return
        self._ai_cancel_event = None
        self._ai_active_tab_seq = 0
        self._ai_busy = False
        if cur_sess is not None:
            cur_sess.agent_state.ai_busy = False
            cur_sess.agent_state.active_seq = 0
            cur_sess.agent_state.cancel_event = None
        self.btn_ai_send.setEnabled(True)
        self.btn_ai_send.setText("Send")
        self.btn_ai_stop.hide()
        if err:
            was_partial = self._director_active and self._director_applied_total > 0
            self._director_active = False
            self._pending_post_ai_compose = []
            if hasattr(self, "_cancel_agent_split_staging"):
                self._cancel_agent_split_staging()
            if was_partial and self._structure_cache is not None:
                self._record_history_snapshot()
                self._request_blender_preview()
                self.btn_ai_undo_turn.show()
            self._last_error_message = str(err)
            err_low = str(err).lower()
            prov = self._current_ai_provider()
            if prov is not None and ("not signed in" in err_low or "sign in" in err_low or "login" in err_low):
                prov.authenticated = False
                prov.auth_detail = "Not signed in"
                idx = self.combo_ai_provider.currentIndex()
                if idx >= 0:
                    self.combo_ai_provider.setItemText(idx, self._format_ai_provider_item(prov))
                self._on_ai_provider_changed()
            alt_model = extract_recommended_alt_model(str(err))
            user_msg = getattr(self, "_pending_ai_user_msg", "") or getattr(self, "_director_goal", "")
            if alt_model and user_msg:
                self._ai_alt_model_suggestion = alt_model
                self._last_failed_ai_prompt = user_msg
                alt_disp = f"{alt_model[:19]}..." if len(alt_model) > 22 else alt_model
                self.btn_ai_retry_alt.setText(f"Retry with {alt_disp}")
                self.btn_ai_retry_alt.setToolTip(f"Switch to {alt_model} and re-send the failed prompt")
                self.btn_ai_retry_alt.show()
            else:
                self._ai_alt_model_suggestion = ""
                self.btn_ai_retry_alt.hide()
            self._log_agent_event(
                "ai_response",
                {
                    "seq": seq,
                    "round": int(self._director_round),
                    "provider": prov.id if prov is not None else "",
                    "error": str(err),
                    "elapsed_ms": int((time.monotonic() - getattr(self, "_ai_req_started_at", time.monotonic())) * 1000),
                },
            )
            self.ai_chat_box.appendPlainText(f"[Error] {err}")
            self.lbl_status.setText(f"Agent error: {err[:80]}")
            if seq == getattr(self, "_ai_guide_proposal_seq", 0):
                was_refine = bool(getattr(self, "_ai_guide_is_refinement", False))
                prev_c = getattr(self, "_ai_guide_prev_card", None)
                self._ai_guide_proposal_seq = 0
                self._ai_guide_is_refinement = False
                self._ai_guide_prev_card = None
                if was_refine and isinstance(prev_c, dict):
                    self._show_proposal_card(prev_c, step_label="Guide Me · AI Proposal")
                else:
                    self._start_local_guided_proposals()
                    self._flash_status("AI unavailable — showing local Guide cards", 2600)
            return
        prov = self._current_ai_provider()
        if prov is not None and not prov.authenticated:
            prov.authenticated = True
            prov.auth_detail = "Connected"
            idx = self.combo_ai_provider.currentIndex()
            if idx >= 0:
                self.combo_ai_provider.setItemText(idx, self._format_ai_provider_item(prov))
            self._on_ai_provider_changed()
        self._ai_alt_model_suggestion = ""
        self.btn_ai_retry_alt.hide()
        raw_actions = actions_obj if isinstance(actions_obj, list) else []
        parsed_dir = parse_director_actions(raw_actions)
        exec_actions = parsed_dir["exec_actions"]
        proposal_card = parsed_dir["proposal_card"]
        director_done = bool(parsed_dir["done"])
        done_summary = str(parsed_dir.get("done_summary") or "").strip()
        # Structure edits are never applied here: they are staged for an explicit Accept below
        edit_ops = list(parsed_dir.get("edit_ops") or [])
        edit_error = str(parsed_dir.get("edit_error") or "")

        if seq == getattr(self, "_ai_guide_proposal_seq", 0):
            was_refine = bool(getattr(self, "_ai_guide_is_refinement", False))
            prev_c = getattr(self, "_ai_guide_prev_card", None)
            self._ai_guide_proposal_seq = 0
            self._ai_guide_is_refinement = False
            self._ai_guide_prev_card = None
            self._director_active = False
            self._log_agent_event(
                "guide_me_ai_response",
                {
                    "seq": seq,
                    "is_refinement": was_refine,
                    "has_proposal": proposal_card is not None,
                    "reply": str(reply or ""),
                    "elapsed_ms": int((time.monotonic() - getattr(self, "_ai_req_started_at", time.monotonic())) * 1000),
                },
            )
            if proposal_card is not None:
                lbl_step = "Guide Me · Refined" if was_refine else "Guide Me · AI Proposal"
                self._show_proposal_card(proposal_card, step_label=lbl_step)
                if reply and was_refine:
                    self.ai_chat_box.appendPlainText(f"Agent: {reply}")
                self.lbl_status.setText("Guide Me proposals ready")
            elif was_refine and isinstance(prev_c, dict):
                self._show_proposal_card(prev_c, step_label="Guide Me · AI Proposal")
                if reply:
                    self.ai_chat_box.appendPlainText(f"Agent: {reply}")
                self.lbl_status.setText("AI did not return revised options — kept previous card")
            else:
                self._start_local_guided_proposals()
                self._flash_status("AI returned no card — showing local Guide cards", 2400)
            return

        if binding is not None:
            user_msg = str(binding.get("user_msg") or "")
            req_struct_rev = int(binding.get("req_struct_rev", 0))
            cur_struct_rev = int(cur_sess.struct_revision) if cur_sess is not None else int(self._structure_version)
            req_input = str(binding.get("req_input") or "")
            req_state_rev = int(binding.get("req_state_rev", 0))
            req_sel_atoms = set(binding.get("req_selected_atoms") or set())
        else:
            user_msg = getattr(self, "_pending_ai_user_msg", "")
            req_struct_rev = int(self._ai_req_struct_ver)
            cur_struct_rev = int(self._structure_version)
            req_input = self._ai_req_input
            req_state_rev = int(getattr(self, "_ai_req_state_rev", 0))
            req_sel_atoms = set(getattr(self, "_ai_req_selected_atoms", set()))
        stale_struct = (
            cur_struct_rev != req_struct_rev
            or self.entry_input.text().strip() != req_input
        )
        concurrent_edit = (
            not stale_struct
            and int(getattr(self, "_scene_state_rev", 0)) != req_state_rev
        )

        # Split staging (toggle on, or the user explored while waiting): propose on the right, never overwrite the left
        if hasattr(self, "_agent_split_staging_wanted") and self._agent_split_staging_wanted():
            if self._stage_agent_response(
                seq,
                reply,
                raw_actions,
                exec_actions,
                edit_ops,
                edit_error,
                proposal_card,
                done_summary,
                stale_struct,
                user_msg,
            ):
                return

        _NON_CONTINUABLE_ACTIONS = {
            "open_path",
            "load_sample",
            "undo",
            "redo",
            "render_high_res",
            "render_top_side",
            "compose_panels",
        }
        has_terminal_action = any(
            str(a.get("action") or a.get("type") or a.get("op") or "").strip().lower() in _NON_CONTINUABLE_ACTIONS
            for a in exec_actions
            if isinstance(a, dict)
        )

        will_continue = (
            bool(self._director_active)
            and not stale_struct
            and not director_done
            and proposal_card is None
            and bool(exec_actions)
            and not has_terminal_action
            and not edit_ops
            and not edit_error
            and self._director_round < MAX_DIRECTOR_ROUNDS
            and prov is not None
            and prov.supports_image
            and self._vp_scene is not None
        )

        action_err_note = ""
        if stale_struct and exec_actions:
            applied = 0
            diff_note = "\n[Skipped stale actions: structure changed while Agent was running]"
            will_continue = False
        else:
            before_snap = self._director_before_snap if self._director_before_snap is not None else self._capture_undo_state()
            self._ai_active_selected_atoms = set(req_sel_atoms)
            try:
                # Defer undo snapshot & heavy Blender preview until final round so entire Director run is 1 Undo step!
                applied = self.apply_ai_actions(
                    exec_actions,
                    record_undo=(not will_continue) and (self._director_applied_total == 0),
                    trigger_preview=(not will_continue),
                )
            except Exception as exc:
                applied = 0
                will_continue = False
                self._director_active = False
                action_err_note = f"\n[Action Error: {exc}]"
            finally:
                self._ai_active_selected_atoms = None
            if applied == 0:
                will_continue = False
            self._director_applied_total += applied
            if not will_continue and self._director_applied_total > 0 and self._structure_cache is not None:
                if self._director_round > 1:
                    self._record_history_snapshot()
                if applied == 0:
                    # Deferred Cycles preview from earlier round must still fire on director_done / 0-op stop
                    self._request_blender_preview()
            if not will_continue and self._director_applied_total > 0:
                after_snap = self._capture_undo_state()
                diff_txt = compute_state_diff_summary(before_snap, after_snap)
                if concurrent_edit and self._director_round <= 1:
                    diff_note = (
                        f"\n[Notice: Scene changed while Agent was thinking — Diff: {diff_txt}; "
                        "click Undo Turn or Ctrl+Z to restore your edits]"
                    )
                else:
                    r_info = f" · {self._director_round} rounds" if self._director_round > 1 else ""
                    diff_note = f"\n[Diff{r_info}: {diff_txt} — Ctrl+Z or Undo Turn]"
                self.btn_ai_undo_turn.show()
                if hasattr(self, "btn_ai_keep_turn"):
                    self.btn_ai_keep_turn.show()
            else:
                diff_note = ""

        self._log_agent_event(
            "ai_response",
            {
                "seq": seq,
                "round": int(self._director_round),
                "provider": prov.id if prov is not None else "",
                "model": self.combo_ai_model.currentText().strip() if hasattr(self, "combo_ai_model") else "",
                "reply": str(reply or ""),
                "actions": raw_actions,
                "applied": applied,
                "director_done": director_done,
                "has_proposal": proposal_card is not None,
                "diff": diff_note.strip(),
                "error": action_err_note.strip(),
                "elapsed_ms": int((time.monotonic() - getattr(self, "_ai_req_started_at", time.monotonic())) * 1000),
            },
        )
        if user_msg:
            self._ai_chat_history.append(("user", user_msg))
        self._ai_chat_history.append(("assistant", reply))
        if len(self._ai_chat_history) > 12:
            self._ai_chat_history = self._ai_chat_history[-12:]

        if will_continue:
            self._director_notes.append(f"R{self._director_round}: {reply[:140]}")
            self.ai_chat_box.appendPlainText(f"Agent (Round {self._director_round}): {reply}\n[Auto-Director inspecting updated viewport...]")
            diag_dict: dict[str, Any] | None = None
            if self._structure_cache is not None:
                try:
                    diag_dict = diagnose_structure(self._structure_cache)
                except Exception:
                    diag_dict = None
            next_r = self._director_round + 1
            has_sbs_ref = bool(
                getattr(self, "_ai_ref_image_path", "")
                and Path(self._ai_ref_image_path).is_file()
                and self.chk_ai_attach_view.isChecked()
                and self._vp_scene is not None
                and prov is not None
                and prov.supports_image
            )
            critique_prompt = build_director_critique_prompt(
                self._director_goal,
                round_idx=next_r,
                prev_diff="; ".join(self._director_notes),
                diagnostics=diag_dict,
                has_ref_image=has_sbs_ref,
            )
            self.send_ai_message(
                self._director_goal,
                _director_round=next_r,
                _director_prompt_override=critique_prompt,
                _director_goal_override=self._director_goal,
            )
            return

        self._director_active = False
        done_tag = f"\n[Verified: {done_summary}]" if done_summary else ""
        self.ai_chat_box.appendPlainText(f"Agent: {reply}{done_tag}{diff_note}{action_err_note}")
        if proposal_card is not None:
            self._show_proposal_card(proposal_card, step_label="AI Proposal")
        else:
            post_compose = list(getattr(self, "_pending_post_ai_compose", []) or [])
            self._pending_post_ai_compose = []
            if post_compose and not stale_struct and self._structure_cache is not None:
                for cmp_act in post_compose:
                    self._run_compose_panels_action(cmp_act)
        self.lbl_status.setText(
            f"Agent applied {self._director_applied_total} studio change(s)"
            if self._director_applied_total > 0
            else "Agent reply ready"
        )
        if edit_ops or edit_error:
            self._report_agent_edit_request(edit_ops, edit_error, stale=stale_struct)

    @staticmethod
    def _set_combo_case_insensitive(combo: QComboBox, target_text: str) -> bool:
        low = str(target_text or "").strip().lower()
        for idx in range(combo.count()):
            if combo.itemText(idx).strip().lower() == low:
                combo.setCurrentIndex(idx)
                return True
        return False

    def _resolve_action_target_atoms(self, act: dict[str, Any]) -> tuple[bool, set[int]]:
        """Return ``(has_explicit_target, matching_indices)`` for per-atom Studio Agent actions."""
        has_target = any(k in act for k in ("indices", "elements", "sites", "use_selected"))
        if not has_target or self._structure_cache is None:
            return has_target, set()
        syms = self._structure_cache.get("symbols", [])
        sl_list = self._structure_cache.get("site_labels")
        n = len(syms)
        targets: set[int] = set()
        active_sel = (
            self._ai_active_selected_atoms
            if getattr(self, "_ai_active_selected_atoms", None) is not None
            else self._selected_atoms
        )
        if act.get("use_selected") and active_sel:
            targets |= {int(i) for i in active_sel if 0 <= int(i) < n}
        if isinstance(act.get("indices"), list):
            for raw_i in act["indices"]:
                try:
                    idx_v = int(raw_i)
                    if 0 <= idx_v < n:
                        targets.add(idx_v)
                except Exception:
                    pass
        if isinstance(act.get("elements"), list):
            el_set = {str(e).strip() for e in act["elements"]}
            targets |= {i for i, s in enumerate(syms) if str(s) in el_set}
        if isinstance(act.get("sites"), list) and isinstance(sl_list, list):
            s_set = {str(x).strip() for x in act["sites"]}
            targets |= {i for i in range(min(n, len(sl_list))) if str(sl_list[i] or "").strip() in s_set}
        return True, targets

    _VECTOR_SET_DISPLAY_KEYS: tuple[str, ...] = (
        "vectors",
        "vector_source",
        "vector_scale",
        "vector_norm",
        "vector_normalization",
        "vector_anchor",
        "vector_colormap",
        "vector_color",
        "vector_min_norm",
        "vector_max_len",
        "vector_shaft_radius",
        "vector_head_radius",
        "vector_head_fraction",
        "vector_vmin",
        "vector_vmax",
    )
    _VECTOR_OPTIONAL_KEYS: tuple[str, ...] = ("vmin", "vmax", "color", "shaft_radius", "head_radius", "source")

    def _resolve_open_path_action(self, act: dict[str, Any]) -> tuple[Path | None, bool]:
        """Resolve ``open_path`` target and return ``(candidate_path, is_noop)``."""
        raw_p = str(act.get("path") or "").strip()
        cand = Path(raw_p).expanduser() if raw_p else None
        if cand is not None and not cand.is_file():
            for base_ex in (
                _win_attr("package_dir", package_dir)().parent / "examples",
                Path.cwd() / "examples",
                _win_attr("package_dir", package_dir)().parent,
            ):
                if (base_ex / raw_p).is_file():
                    cand = base_ex / raw_p
                    break
        if cand is None or not cand.is_file():
            return None, True
        cur_raw = extract_input_path(self.entry_input.text())
        if self._structure_cache is not None and cur_raw and not act.get("style") and not act.get("view"):
            cur_abs = os.path.normcase(os.path.abspath(str(Path(cur_raw).expanduser())))
            cand_abs = os.path.normcase(os.path.abspath(str(cand)))
            same_path = cur_abs == cand_abs
            if not same_path:
                try:
                    same_path = Path(cur_raw).expanduser().resolve() == cand.resolve()
                except Exception:
                    same_path = False
            if same_path:
                return cand, True
        return cand, False

    def _resolve_sample_file_path(self, sample_key: str) -> Path | None:
        from atmos_studio.qt_gui import ui_builders as _ub

        all_specs = tuple(getattr(_ub, "_DEV_SAMPLE_SPECS", ())) + tuple(getattr(_ub, "_LEGACY_SAMPLE_SPECS", ()))
        rel = next((r for k, _lbl, r, _tip in all_specs if k == sample_key and r), "")
        if not rel:
            return None
        cand_paths: list[Path] = []
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            cand_paths.append(Path(meipass) / "examples" / rel)
        exe_dir = Path(sys.executable).resolve().parent
        cand_paths.extend([
            exe_dir / "_internal" / "examples" / rel,
            exe_dir / "examples" / rel,
            _win_attr("package_dir", package_dir)().parent / "examples" / rel,
            Path.cwd() / "examples" / rel,
        ])
        return next((p for p in cand_paths if p.is_file()), None)

    def _resolve_isosurface_file_path(self, iso_file_req: str, base_input_path: str = "") -> Path:
        raw_req = str(iso_file_req or "").strip()
        cand = Path(raw_req).expanduser()
        if cand.is_absolute():
            if not cand.is_file():
                raise FileNotFoundError(f"Isosurface grid file not found: {cand}")
            return cand
        candidates: list[Path] = []
        if base_input_path:
            candidates.append(Path(base_input_path).expanduser().parent / cand)
        candidates.append(cand)
        pkg_root = _win_attr("package_dir", package_dir)().parent
        candidates.extend([
            pkg_root / "examples" / cand,
            Path.cwd() / "examples" / cand,
            pkg_root / cand,
        ])
        for c in candidates:
            if c.is_file():
                return c
        primary = candidates[0] if candidates else cand
        raise FileNotFoundError(f"Isosurface grid file not found: {primary}")

    @classmethod
    def _sync_vectors_dict_from_live(cls, dst_vec: dict[str, Any], live_vec: dict[str, Any]) -> None:
        """Synchronize simulated/override ``vectors`` dict with live UI values and cleared Auto fields."""
        for k, v in live_vec.items():
            dst_vec[k] = v
        for opt_k in cls._VECTOR_OPTIONAL_KEYS:
            if opt_k not in live_vec:
                dst_vec.pop(opt_k, None)

    def _simulate_set_display_vectors(self, pre_act: dict[str, Any], target_v: dict[str, Any]) -> None:
        """Apply simulated ``set_display`` vector property updates matching live execution."""
        has_vec_arg = "vectors" in pre_act and pre_act.get("vectors") is not None
        has_vec_src = "vector_source" in pre_act and str(pre_act.get("vector_source") or "").strip() != ""
        if has_vec_src or has_vec_arg:
            if has_vec_arg and str(pre_act.get("vectors") or "").strip().lower() == "none":
                vt = "none"
            elif has_vec_src:
                vt = str(pre_act.get("vector_source") or "").strip()
            else:
                vt = str(pre_act.get("vectors") or "").strip()
                if vt.lower() == "custom":
                    nested_v = self._structure_cache.get("vectors") if isinstance(self._structure_cache, dict) else None
                    vt = str(next(iter(nested_v.keys()))).strip() if (isinstance(nested_v, dict) and nested_v) else "none"
            if vt:
                low_vt = vt.lower()
                target_v["enabled"] = low_vt != "none"
                if low_vt in ("none", "forces", "magmoms", "momenta", "displacement"):
                    target_v["mode"] = low_vt
                    target_v.pop("source", None)
                else:
                    target_v["mode"] = "custom"
                    target_v["source"] = vt
        if "vector_scale" in pre_act:
            target_v["scale"] = max(1e-12, float(pre_act["vector_scale"]))
        if "vector_norm" in pre_act or "vector_normalization" in pre_act:
            vn = str(pre_act.get("vector_normalization", pre_act.get("vector_norm", "median"))).strip().lower()
            if vn in ("none", "raw", "unit", "log", "sqrt", "median", "max", "percentile"):
                target_v["normalization"] = vn
        if "vector_anchor" in pre_act:
            va = str(pre_act["vector_anchor"]).strip().lower()
            if va in ("tail", "center"):
                target_v["anchor"] = va
        if "vector_colormap" in pre_act:
            vcmap = str(pre_act["vector_colormap"]).strip().lower()
            if vcmap in ("none", "viridis", "coolwarm", "plasma", "cividis", "teal_burgundy"):
                target_v["colormap"] = vcmap
        if "vector_color" in pre_act:
            vc_str = str(pre_act["vector_color"] or "").strip().upper()
            if vc_str.startswith("#") and len(vc_str) == 7:
                target_v["color"] = vc_str
            else:
                target_v.pop("color", None)
        if "vector_min_norm" in pre_act:
            target_v["min_norm"] = max(0.0, float(pre_act["vector_min_norm"]))
        if "vector_max_len" in pre_act:
            target_v["max_len"] = max(1e-12, float(pre_act["vector_max_len"]))
        if "vector_shaft_radius" in pre_act:
            raw_sr = pre_act["vector_shaft_radius"]
            if raw_sr is None or (isinstance(raw_sr, str) and raw_sr.strip().lower() == "auto"):
                target_v.pop("shaft_radius", None)
            else:
                target_v["shaft_radius"] = max(1e-6, float(raw_sr))
        if "vector_head_radius" in pre_act:
            raw_hr = pre_act["vector_head_radius"]
            if raw_hr is None or (isinstance(raw_hr, str) and raw_hr.strip().lower() == "auto"):
                target_v.pop("head_radius", None)
            else:
                target_v["head_radius"] = max(1e-6, float(raw_hr))
        if "vector_head_fraction" in pre_act:
            target_v["head_fraction"] = max(1e-9, min(1.0 - 1e-9, float(pre_act["vector_head_fraction"])))
        for k_ov, k_act in (("vmin", "vector_vmin"), ("vmax", "vector_vmax")):
            if k_act not in pre_act:
                continue
            av = pre_act[k_act]
            is_auto = av is None or (isinstance(av, str) and av.strip().lower() == "auto")
            if is_auto:
                target_v.pop(k_ov, None)
            else:
                target_v[k_ov] = float(av)
        if target_v.get("vmin") is not None and target_v.get("vmax") is not None and float(target_v["vmax"]) < float(target_v["vmin"]):
            target_v["vmax"] = target_v["vmin"]

    def apply_ai_actions(
        self,
        actions: list[dict[str, Any]],
        *,
        record_undo: bool = True,
        trigger_preview: bool = True,
    ) -> int:
        """Apply validated AI studio action objects atomically as a single undoable step."""
        if not actions:
            return 0

        raw_list: list[dict[str, Any]] = []
        for item in actions:
            if not isinstance(item, dict):
                continue
            item_kind = str(item.get("action") or item.get("type") or item.get("op") or "").strip().lower()
            if item_kind == "cli":
                raw_list.extend(_win_attr("translate_cli_to_actions", translate_cli_to_actions)(item.get("cmd") or item.get("args") or ""))
            else:
                raw_list.append(item)

        # Structure edits (presets, proposal-card options, bridge calls) go through the review gate,
        # staged AFTER companion visual actions validate & execute so the viewport/radii are current and atomic.
        edit_ops: list[dict[str, Any]] = []
        edit_err = ""
        try:
            raw_list, edit_ops = split_structure_edit_actions(raw_list)
        except ValueError as exc:
            edit_err = str(exc)
            raw_list = [it for it in raw_list if not is_structure_edit_action(it)]
        if not raw_list:
            if edit_ops or edit_err:
                self._report_agent_edit_request(edit_ops, error=edit_err)
            return 0

        # Up-front validation before mutating ANY UI widget, history, or scene state
        raw_list = validate_ai_actions_payload(raw_list)
        sim_overrides = copy.deepcopy(self._ai_style_overrides)
        cur_v_live = (
            self._current_vectors_cfg()
            if (self._structure_cache is not None and hasattr(self, "combo_vectors"))
            else None
        )
        if isinstance(sim_overrides.get("vectors"), dict) and cur_v_live is not None:
            self._sync_vectors_dict_from_live(sim_overrides["vectors"], cur_v_live)
        sim_effective: dict[str, Any] | None = (
            copy.deepcopy(self._resolve_style_dict()) if self._structure_cache is not None else None
        )
        sim_input_path = extract_input_path(self.entry_input.text())
        for pre_act in raw_list:
            pre_kind = str(pre_act.get("action") or pre_act.get("type") or pre_act.get("op") or "").strip().lower()
            if pre_kind == "open_path":
                cand_open, is_noop = self._resolve_open_path_action(pre_act)
                if cand_open is not None:
                    sim_input_path = str(cand_open)
                if not is_noop:
                    sim_overrides = {}
                    sim_effective = None
            elif pre_kind == "load_sample":
                sim_overrides = {}
                sim_effective = None
                samp_path = self._resolve_sample_file_path(str(pre_act.get("sample") or "").strip())
                sim_input_path = str(samp_path) if samp_path is not None else ""
            elif pre_kind == "set_display":
                if any(vk in pre_act for vk in self._VECTOR_SET_DISPLAY_KEYS):
                    if not isinstance(sim_overrides.get("vectors"), dict):
                        sim_overrides["vectors"] = {}
                    self._simulate_set_display_vectors(pre_act, sim_overrides["vectors"])
                    if isinstance(sim_effective, dict):
                        if not isinstance(sim_effective.get("vectors"), dict):
                            sim_effective["vectors"] = (
                                copy.deepcopy(cur_v_live)
                                if cur_v_live is not None
                                else {"enabled": False, "mode": "none"}
                            )
                        self._simulate_set_display_vectors(pre_act, sim_effective["vectors"])
            elif pre_kind == "apply_style_json":
                st_d = pre_act.get("style")
                if isinstance(st_d, dict) and st_d:
                    st_norm = validate_style_dict(upgrade_legacy_dict(st_d, kind="style"))
                    _deep_merge_dict(sim_overrides, st_norm)
                    validate_style_dict(upgrade_legacy_dict(sim_overrides, kind="style"))
                    if sim_effective is not None:
                        _deep_merge_dict(sim_effective, st_norm)
                        validate_style_dict(upgrade_legacy_dict(sim_effective, kind="style"))
            elif pre_kind == "apply_view_json":
                vw_d = pre_act.get("view")
                if isinstance(vw_d, dict):
                    validate_view_dict(upgrade_legacy_dict(vw_d, kind="view"))
            elif pre_kind == "set_isosurface":
                iso_file_req = str(pre_act.get("file") or "").strip()
                if iso_file_req:
                    self._resolve_isosurface_file_path(iso_file_req, base_input_path=sim_input_path)
            elif pre_kind == "select_atoms" and self._structure_cache is not None:
                q_pre = str(pre_act.get("query") or "").strip()
                if q_pre:
                    query_atoms(self._structure_cache, q_pre, selected=self._selected_atoms)

        if len(self._history) == 0 and self._structure_cache is not None:
            self._record_history_snapshot()

        applied = 0
        need_rebuild = False
        need_cam_reset = False
        need_sync_alphas = False
        need_sync_lights = False
        need_sync_dof = False
        pending_render = False
        pending_top_side = False
        pending_copy = False
        pending_compose_actions: list[dict[str, Any]] = []
        pending_raw_cli: list[list[str]] = []
        spotlight_alphas: list[float] | None = None
        post_orbit: tuple[float, float] | None = None
        post_pan: tuple[float, float] | None = None
        post_zoom: float | None = None
        post_center_target: np.ndarray | None = None
        post_view_dict: dict[str, Any] | None = None
        post_align: tuple[str, list[float]] | None = None
        post_save_bookmarks: list[int] = []

        widgets = (
            self.combo_style,
            self.combo_texture,
            self.combo_atom_style,
            self.combo_palette,
            self.combo_bonds,
            self.combo_bond_color,
            self.slider_scale,
            self.chk_show_atoms,
            self.chk_show_cell,
            self.chk_show_axes,
            self.chk_cell_vectors,
            self.chk_polyhedra,
            self.slider_poly_alpha,
            *(
                [w for w in (
                    getattr(self, "chk_dimers", None),
                    getattr(self, "entry_dimer_element", None),
                    getattr(self, "spin_dimer_cutoff", None),
                    getattr(self, "combo_dimer_order", None),
                    getattr(self, "chk_dimer_envelope", None),
                    getattr(self, "chk_dimer_distance", None),
                ) if w is not None]
            ),
            self.chk_scale_bar,
            self.chk_hbonds,
            self.chk_labels,
            self.chk_show_legend,
            self.chk_depth_fog,
            self.chk_z_depth_fade,
            self.combo_slice_mode,
            self.slider_slice_depth,
            self.combo_z_colormap,
            getattr(self, "combo_color_by", self.combo_z_colormap),
            getattr(self, "combo_color_by_scope", self.combo_z_colormap),
            getattr(self, "chk_color_by_global", self.combo_z_colormap),
            getattr(self, "edit_color_by_min", self.combo_z_colormap),
            getattr(self, "edit_color_by_max", self.combo_z_colormap),
            self.combo_vectors,
            self.slider_vector_scale,
            getattr(self, "combo_vector_norm", self.combo_vectors),
            getattr(self, "combo_vector_anchor", self.combo_vectors),
            getattr(self, "spin_vector_min_norm", self.combo_vectors),
            getattr(self, "spin_vector_max_len", self.combo_vectors),
            getattr(self, "slider_vector_shaft_radius", self.combo_vectors),
            getattr(self, "slider_vector_head_radius", self.combo_vectors),
            getattr(self, "slider_vector_head_fraction", self.combo_vectors),
            getattr(self, "combo_vector_colormap", self.combo_vectors),
            getattr(self, "edit_vector_vmin", self.combo_vectors),
            getattr(self, "edit_vector_vmax", self.combo_vectors),
            self.combo_backdrop,
            self.combo_save_bg,
            self.slider_opacity,
            self.chk_fade_selected,
            self.chk_fade_unselected,
            self.chk_selection_outline,
            *(
                [w for w in (
                    getattr(self, "slider_light_power", None),
                    getattr(self, "slider_light_halo", None),
                ) if w is not None]
            ),
            self.chk_dof,
            self.slider_dof_focus,
            self.slider_dof_blur,
            self.spin_samples,
            self.chk_wrap,
            self.combo_crop_z,
            *(
                [w for w in (
                    getattr(self, "chk_iso_enabled", None),
                    getattr(self, "combo_iso_source", None),
                    getattr(self, "combo_iso_lobes", None),
                    getattr(self, "spin_iso_value", None),
                    getattr(self, "slider_iso_alpha", None),
                    getattr(self, "combo_iso_style", None),
                    getattr(self, "spin_iso_stride", None),
                    getattr(self, "chk_iso_norm_vol", None),
                ) if w is not None]
            ),
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            for act_idx, act in enumerate(raw_list):
                if not isinstance(act, dict):
                    continue
                kind = str(act.get("action") or act.get("type") or act.get("op") or "").strip().lower()
                if not kind:
                    continue

                if kind == "open_path":
                    cand, is_noop = self._resolve_open_path_action(act)
                    if is_noop or cand is None:
                        continue
                    for w in widgets:
                        w.blockSignals(False)
                    if not self._resolve_unsaved_edits("open another file"):
                        return applied
                    trailing = copy.deepcopy(raw_list[act_idx + 1 :])
                    self.open_path(str(cand), style_override=act.get("style"), view_override=act.get("view"))
                    if trailing:
                        self._pending_ai_actions_after_inspect = trailing
                    return applied + 1

                if kind == "run_cli_raw":
                    try:
                        checked = validate_ai_actions_payload([act])
                    except ValueError as exc:
                        self._bridge.render_log.emit(f"Blocked unsafe CLI action: {exc}")
                        continue
                    argv = [str(x) for x in (checked[0].get("argv") or []) if str(x).strip()] if checked else []
                    if argv:
                        pending_raw_cli.append(argv)
                        applied += 1
                    continue

                if kind == "apply_style_json":
                    st_dict = act.get("style")
                    if isinstance(st_dict, dict) and st_dict:
                        st_dict = validate_style_dict(upgrade_legacy_dict(st_dict, kind="style"))
                        _deep_merge_dict(self._ai_style_overrides, st_dict)
                        # _lattice_planes owns the plane list (seeded below); keep no stale copy in the overrides
                        self._ai_style_overrides.pop("lattice_planes", None)
                        syms_s = self._structure_cache.get("symbols", []) if self._structure_cache else []
                        sl_s = self._structure_cache.get("site_labels") if self._structure_cache else None
                        self._apply_loaded_style_state(st_dict, syms=syms_s, site_labels=sl_s, is_explicit_style=False)
                        for w in widgets:
                            w.blockSignals(True)
                        if "light_sources" in st_dict and isinstance(st_dict["light_sources"], list) and self._structure_cache is not None:
                            cols_s = self._structure_cache.get("colors")
                            resolved_lt = resolve_style_light_sources(
                                syms_s,
                                {"light_sources": st_dict["light_sources"], **st_dict},
                                site_labels=sl_s if isinstance(sl_s, list) else None,
                                atom_colors=cols_s if isinstance(cols_s, list) else None,
                            )
                            self._style_light_entries = resolved_lt
                            self._light_atom_indices.update(int(lc["index"]) for lc in resolved_lt)
                            need_sync_lights = True
                        need_rebuild = True
                        applied += 1
                    continue

                if kind == "apply_view_json":
                    if isinstance(act.get("view"), dict):
                        post_view_dict = validate_view_dict(upgrade_legacy_dict(act["view"], kind="view"))
                        need_rebuild = True
                        applied += 1
                    continue

                if kind == "set_isosurface":
                    if hasattr(self, "_apply_isosurfaces_style_dict"):
                        iso_file_req = str(act.get("file") or "").strip()
                        if iso_file_req:
                            cand_iso = self._resolve_isosurface_file_path(
                                iso_file_req,
                                base_input_path=extract_input_path(self.entry_input.text()),
                            )
                            self._load_volumetric_grid_into_state(str(cand_iso), enable_by_default=bool(act.get("enabled", True)))
                            for w in widgets:
                                w.blockSignals(True)
                        self._apply_isosurfaces_style_dict(act, partial=True)
                        for w in widgets:
                            w.blockSignals(True)
                        if self._structure_cache is not None and hasattr(self, "_extract_isosurfaces_into_cache"):
                            self._extract_isosurfaces_into_cache(refresh_vp=False)
                        self._loaded_style_had_isosurfaces = True
                        need_rebuild = True
                    applied += 1
                    continue

                if kind == "undo":
                    for w in widgets:
                        w.blockSignals(False)
                    self.undo()
                    return applied + 1
                if kind == "redo":
                    for w in widgets:
                        w.blockSignals(False)
                    self.redo()
                    return applied + 1
                if kind == "load_sample":
                    samp = str(act.get("sample", "cu_bulk")).strip()
                    for w in widgets:
                        w.blockSignals(False)
                    trailing = copy.deepcopy(raw_list[act_idx + 1 :])
                    started = self.load_builtin_sample(samp)
                    if started and trailing:
                        self._pending_ai_actions_after_inspect = trailing
                    return applied + (1 if started else 0)
                if kind == "render_high_res":
                    pending_render = True
                    applied += 1
                    continue
                if kind == "render_top_side":
                    pending_top_side = True
                    applied += 1
                    continue
                if kind == "copy_image":
                    pending_copy = True
                    applied += 1
                    continue
                if kind == "step_trajectory":
                    if self._trajectory_frames:
                        raw_f = act.get("frame", "next")
                        n_f = len(self._trajectory_frames)
                        cur_f = self._trajectory_index
                        if str(raw_f).lower() == "first":
                            tgt = 0
                        elif str(raw_f).lower() == "last":
                            tgt = n_f - 1
                        elif str(raw_f).lower() == "next":
                            tgt = min(n_f - 1, cur_f + 1)
                        elif str(raw_f).lower() == "prev":
                            tgt = max(0, cur_f - 1)
                        else:
                            tgt = max(0, min(n_f - 1, int(raw_f)))
                        for w in widgets:
                            w.blockSignals(False)
                        self.slider_frame.setValue(tgt)
                        return applied + 1
                    applied += 1
                    continue

                if kind == "set_display":
                    if act.get("reset_atom_styles"):
                        self._custom_atom_styles.clear()
                    n_sc_disp = len(self._structure_cache.get("symbols", [])) if self._structure_cache else None
                    raw_st_ov = act.get("atom_style_overrides") or act.get("atom_styles")
                    if isinstance(raw_st_ov, dict):
                        for k_i, v_st in raw_st_ov.items():
                            try:
                                idx_k = int(k_i)
                            except (TypeError, ValueError):
                                continue
                            if n_sc_disp is None or 0 <= idx_k < n_sc_disp:
                                norm_st = normalize_atom_style_name(v_st)
                                if norm_st:
                                    self._custom_atom_styles[idx_k] = norm_st
                                else:
                                    self._custom_atom_styles.pop(idx_k, None)
                    raw_mat_ov = act.get("atom_material_overrides") or act.get("atom_materials")
                    if isinstance(raw_mat_ov, dict):
                        for k_i, v_m in raw_mat_ov.items():
                            try:
                                idx_k = int(k_i)
                            except (TypeError, ValueError):
                                continue
                            if n_sc_disp is None or 0 <= idx_k < n_sc_disp:
                                m_key = normalize_finish_key(v_m)
                                if m_key:
                                    self._custom_atom_materials[idx_k] = m_key
                                else:
                                    self._custom_atom_materials.pop(idx_k, None)
                    raw_col_ov = act.get("atom_color_overrides") or act.get("atom_colors")
                    if isinstance(raw_col_ov, dict):
                        for k_i, v_c in raw_col_ov.items():
                            try:
                                idx_k = int(k_i)
                            except (TypeError, ValueError):
                                continue
                            if n_sc_disp is None or 0 <= idx_k < n_sc_disp:
                                hx_c = str(v_c or "").strip()
                                if hx_c and hx_c.lower() != "default":
                                    self._custom_atom_colors[idx_k] = hx_c.upper()
                                else:
                                    self._custom_atom_colors.pop(idx_k, None)
                    has_st_target, st_targets = self._resolve_action_target_atoms(act)
                    if "atom_style" in act:
                        if has_st_target:
                            norm_st = normalize_atom_style_name(act["atom_style"])
                            for idx_t in st_targets:
                                if norm_st:
                                    self._custom_atom_styles[idx_t] = norm_st
                                else:
                                    self._custom_atom_styles.pop(idx_t, None)
                        elif self._set_combo_case_insensitive(self.combo_atom_style, str(act["atom_style"])):
                            as_low = self.combo_atom_style.currentText().lower()
                            if "scale" not in act:
                                sv = 45 if "licorice" in as_low else 100
                                self.slider_scale.setValue(sv)
                                self.lbl_scale.setText(f"{sv / 100.0:.2f}×")
                            if "bonds" not in act:
                                self.combo_bonds.setCurrentText("none" if "van der waals" in as_low else ("table" if "licorice" in as_low else "style"))
                    if "texture" in act:
                        self._select_finish(str(act["texture"]))
                    if "scale" in act:
                        sc_atom = max(0.3, min(2.0, float(act["scale"])))
                        sv = max(30, min(200, int(round(sc_atom * 100.0))))
                        self.slider_scale.setValue(sv)
                        self.lbl_scale.setText(f"{sv / 100.0:.2f}×")
                    if "bonds" in act:
                        self._set_combo_case_insensitive(self.combo_bonds, str(act["bonds"]))
                    if "bond_color" in act:
                        self._set_combo_case_insensitive(self.combo_bond_color, str(act["bond_color"]))
                    for k, chk in (
                        ("show_atoms", self.chk_show_atoms),
                        ("show_cell", self.chk_show_cell),
                        ("show_axes", self.chk_show_axes),
                        ("show_cell_vectors", self.chk_cell_vectors),
                        ("show_polyhedra", self.chk_polyhedra),
                        ("show_scale_bar", self.chk_scale_bar),
                        ("show_hbonds", self.chk_hbonds),
                        ("show_labels", self.chk_labels),
                        ("show_legend", self.chk_show_legend),
                        ("depth_fog", self.chk_depth_fog),
                    ):
                        if k in act:
                            chk.setChecked(bool(act[k]))
                    has_vec_src = "vector_source" in act and str(act.get("vector_source") or "").strip() != ""
                    has_vec_arg = "vectors" in act and act.get("vectors") is not None
                    if (has_vec_src or has_vec_arg) and hasattr(self, "combo_vectors"):
                        if has_vec_arg and str(act.get("vectors") or "").strip().lower() == "none":
                            vt = "none"
                        elif has_vec_src:
                            vt = str(act.get("vector_source") or "").strip()
                        else:
                            vt = str(act.get("vectors") or "").strip()
                            if vt.lower() == "custom":
                                nested_v = self._structure_cache.get("vectors") if isinstance(self._structure_cache, dict) else None
                                if isinstance(nested_v, dict) and nested_v:
                                    vt = str(next(iter(nested_v.keys()))).strip()
                                else:
                                    vt = "none"
                        if vt:
                            if not self._set_combo_case_insensitive(self.combo_vectors, vt):
                                self.combo_vectors.addItem(vt)
                                self.combo_vectors.setCurrentText(vt)
                    if "vector_scale" in act and hasattr(self, "slider_vector_scale"):
                        sc_f = max(1e-12, float(act["vector_scale"]))
                        self._vector_exact_scale = sc_f
                        vs = max(20, min(300, int(round(max(0.2, min(3.0, sc_f)) * 100.0))))
                        self.slider_vector_scale.setValue(vs)
                        self.lbl_vector_scale.setText(self._format_vector_scale_label(sc_f) if hasattr(self, "_format_vector_scale_label") else f"{sc_f:.2f}×")
                    if "vector_norm" in act or "vector_normalization" in act:
                        vn = str(act.get("vector_normalization", act.get("vector_norm", "median"))).strip().lower()
                        if hasattr(self, "combo_vector_norm"):
                            self._set_combo_case_insensitive(self.combo_vector_norm, vn)
                    if "vector_anchor" in act and hasattr(self, "combo_vector_anchor"):
                        self._set_combo_case_insensitive(self.combo_vector_anchor, str(act["vector_anchor"]).strip().lower())
                    if "vector_colormap" in act and hasattr(self, "combo_vector_colormap"):
                        self._set_combo_case_insensitive(self.combo_vector_colormap, str(act["vector_colormap"]).strip().lower())
                    if "vector_color" in act:
                        vc_str = str(act["vector_color"] or "").strip().upper()
                        self._vector_custom_color = vc_str if (vc_str.startswith("#") and len(vc_str) == 7) else ""
                        if isinstance(self._ai_style_overrides.get("vectors"), dict):
                            if self._vector_custom_color:
                                self._ai_style_overrides["vectors"]["color"] = self._vector_custom_color
                            else:
                                self._ai_style_overrides["vectors"].pop("color", None)
                        if hasattr(self, "_refresh_vector_color_btn"):
                            self._refresh_vector_color_btn()
                    if "vector_min_norm" in act and hasattr(self, "spin_vector_min_norm"):
                        mn_f = max(0.0, float(act["vector_min_norm"]))
                        self._vector_exact_min_norm = mn_f
                        self.spin_vector_min_norm.setValue(max(0.0, min(100.0, mn_f)))
                    if "vector_max_len" in act and hasattr(self, "spin_vector_max_len"):
                        ml_f = max(1e-12, float(act["vector_max_len"]))
                        self._vector_exact_max_len = ml_f
                        self.spin_vector_max_len.setValue(max(0.10, min(50.0, ml_f)))
                    if "vector_shaft_radius" in act and hasattr(self, "slider_vector_shaft_radius"):
                        raw_sr = act["vector_shaft_radius"]
                        if raw_sr is None or (isinstance(raw_sr, str) and raw_sr.strip().lower() == "auto"):
                            self._vector_exact_shaft_radius = None
                            self.slider_vector_shaft_radius.setValue(10)
                            self.lbl_vector_shaft_radius.setText("Auto")
                            if isinstance(self._ai_style_overrides.get("vectors"), dict):
                                self._ai_style_overrides["vectors"].pop("shaft_radius", None)
                        else:
                            sr_f = max(1e-6, float(raw_sr))
                            self._vector_exact_shaft_radius = sr_f
                            sr = max(2, min(30, int(round(max(0.02, min(0.30, sr_f)) * 100.0))))
                            self.slider_vector_shaft_radius.setValue(sr)
                            self.lbl_vector_shaft_radius.setText(self._format_vector_radius_label(sr_f) if hasattr(self, "_format_vector_radius_label") else f"{sr_f:.2f} Å")
                    if "vector_head_radius" in act and hasattr(self, "slider_vector_head_radius"):
                        raw_hr = act["vector_head_radius"]
                        if raw_hr is None or (isinstance(raw_hr, str) and raw_hr.strip().lower() == "auto"):
                            self._vector_exact_head_radius = None
                            self.slider_vector_head_radius.setValue(20)
                            self.lbl_vector_head_radius.setText("Auto")
                            if isinstance(self._ai_style_overrides.get("vectors"), dict):
                                self._ai_style_overrides["vectors"].pop("head_radius", None)
                        else:
                            hr_f = max(1e-6, float(raw_hr))
                            self._vector_exact_head_radius = hr_f
                            hr = max(4, min(60, int(round(max(0.04, min(0.60, hr_f)) * 100.0))))
                            self.slider_vector_head_radius.setValue(hr)
                            self.lbl_vector_head_radius.setText(self._format_vector_radius_label(hr_f) if hasattr(self, "_format_vector_radius_label") else f"{hr_f:.2f} Å")
                    if "vector_head_fraction" in act and hasattr(self, "slider_vector_head_fraction"):
                        hf_f = max(1e-9, min(1.0 - 1e-9, float(act["vector_head_fraction"])))
                        self._vector_exact_head_fraction = hf_f
                        hf = max(10, min(60, int(round(max(0.10, min(0.60, hf_f)) * 100.0))))
                        self.slider_vector_head_fraction.setValue(hf)
                        pct = hf_f * 100.0
                        self.lbl_vector_head_fraction.setText(f"{int(round(pct))}%" if abs(pct - round(pct)) < 1e-4 else f"{pct:.3g}%")
                    if "vector_vmin" in act and hasattr(self, "edit_vector_vmin"):
                        vv = act["vector_vmin"]
                        is_auto = vv is None or (isinstance(vv, str) and vv.strip().lower() == "auto")
                        self.edit_vector_vmin.setText("" if is_auto else str(vv))
                        if is_auto and isinstance(self._ai_style_overrides.get("vectors"), dict):
                            self._ai_style_overrides["vectors"].pop("vmin", None)
                    if "vector_vmax" in act and hasattr(self, "edit_vector_vmax"):
                        vv = act["vector_vmax"]
                        is_auto = vv is None or (isinstance(vv, str) and vv.strip().lower() == "auto")
                        self.edit_vector_vmax.setText("" if is_auto else str(vv))
                        if is_auto and isinstance(self._ai_style_overrides.get("vectors"), dict):
                            self._ai_style_overrides["vectors"].pop("vmax", None)
                    if any(vk in act for vk in self._VECTOR_SET_DISPLAY_KEYS) and hasattr(self, "combo_vectors"):
                        cur_v_after = self._current_vectors_cfg()
                        if isinstance(self._ai_style_overrides.get("vectors"), dict):
                            self._sync_vectors_dict_from_live(self._ai_style_overrides["vectors"], cur_v_after)
                    if "palette" in act and hasattr(self, "combo_palette"):
                        pal_val = str(act["palette"]).strip().lower()
                        if self._set_combo_case_insensitive(self.combo_palette, pal_val):
                            if isinstance(self._ai_style_overrides.get("elements"), dict):
                                self._ai_style_overrides["elements"].pop("color_palette", None)
                    if "z_depth_fade" in act and hasattr(self, "chk_z_depth_fade"):
                        self.chk_z_depth_fade.setChecked(bool(act["z_depth_fade"]))
                        need_sync_alphas = True
                    slice_val = act.get("slice_mode", act.get("slice"))
                    if slice_val is not None and hasattr(self, "combo_slice_mode"):
                        sm = str(slice_val).strip().lower()
                        if self._set_combo_case_insensitive(self.combo_slice_mode, sm):
                            need_sync_alphas = True
                    if "slice_depth" in act and hasattr(self, "slider_slice_depth"):
                        raw_sd = float(act["slice_depth"])
                        sd_val = max(5.0, min(100.0, raw_sd * 100.0 if raw_sd <= 1.0 else raw_sd))
                        sd_pct = max(5, min(100, int(round(sd_val))))
                        self.slider_slice_depth.setValue(sd_pct)
                        self.lbl_slice_depth.setText(f"{sd_pct}%")
                        need_sync_alphas = True
                    if "z_colormap" in act and hasattr(self, "combo_z_colormap"):
                        # Legacy key: a colormap name colors by Z height, "none" turns property coloring off.
                        self._apply_legacy_z_colormap(str(act["z_colormap"]))
                    cb_act = act.get("color_by")
                    if hasattr(self, "combo_color_by") and (
                        cb_act is not None or any(k in act for k in ("color_by_colormap", "color_by_scope"))
                    ):
                        cb_state = self._color_by_state()
                        col_changed = False
                        if isinstance(cb_act, dict):
                            cb_state.update({k: v for k, v in cb_act.items() if k in cb_state})
                            col_changed = "column" in cb_act
                        elif cb_act is not None:
                            cb_state["column"] = str(cb_act).strip() or "none"
                            col_changed = True
                        if "color_by_colormap" in act:
                            cb_state["cmap"] = str(act["color_by_colormap"]).strip().lower()
                        elif col_changed and cb_state["column"].lower() != "none" and self._structure_cache is not None:
                            try:
                                from atmos_studio.core.color_by import DIVERGING_COLORMAPS, resolve_color_by_column

                                col_info = resolve_color_by_column(self._structure_cache, cb_state["column"])
                                cb_state["column"] = col_info.key
                                if col_info.signed and cb_state["cmap"] not in DIVERGING_COLORMAPS:
                                    cb_state["cmap"] = "teal_burgundy"
                            except ValueError:
                                pass
                        if "color_by_scope" in act:
                            cb_state["scope"] = normalize_scope(act["color_by_scope"])
                        self._set_color_by_state(cb_state)
                    if "poly_alpha" in act and hasattr(self, "slider_poly_alpha"):
                        raw_pa = float(act["poly_alpha"])
                        pa_val = max(10.0, min(90.0, raw_pa * 100.0 if raw_pa <= 1.0 else raw_pa))
                        pa_pct = max(10, min(90, int(round(pa_val))))
                        self.slider_poly_alpha.setValue(pa_pct)
                        self.lbl_poly_alpha.setText(f"{pa_pct}%")
                    if "backdrop" in act and self._set_combo_case_insensitive(self.combo_backdrop, str(act["backdrop"])):
                        self._user_backdrop_choice = self.combo_backdrop.currentText()
                        mode = self.backdrop_mode
                        self.welcome_widget.set_backdrop_mode(mode)
                        self.viewport.set_backdrop_mode(mode)
                        if hasattr(self, "_sync_compare_backdrop"):
                            self._sync_compare_backdrop(mode)
                    if "save_bg" in act:
                        sb = str(act["save_bg"]).strip()
                        if not self._set_combo_case_insensitive(self.combo_save_bg, sb) and sb.startswith("#") and len(sb) == 7:
                            self.combo_save_bg.addItem(sb.upper())
                            self.combo_save_bg.setCurrentText(sb.upper())
                    need_rebuild = True
                    applied += 1

                elif kind == "set_element_colors":
                    if act.get("reset"):
                        self._custom_element_colors.clear()
                        self._custom_atom_colors.clear()
                        if isinstance(self._ai_style_overrides.get("elements"), dict):
                            self._ai_style_overrides["elements"].clear()
                    active_sel = (
                        self._ai_active_selected_atoms
                        if getattr(self, "_ai_active_selected_atoms", None) is not None
                        else self._selected_atoms
                    )
                    n_sc = len(self._structure_cache.get("symbols", [])) if self._structure_cache else None
                    raw_ac = act.get("atom_colors")
                    has_c_target, c_targets = self._resolve_action_target_atoms(act)
                    cols = act.get("colors")
                    if isinstance(cols, dict):
                        sel_alias_keys = {"selected", "@sel", "selection", "selected_atoms", "all_selected", "선택", "선택원자", "선택된원자"}
                        raw_prompt = str(getattr(self, "_pending_ai_user_msg", "") or "").strip()
                        # Strip auto-prepended Ctrl+K anchor `@sel[...]` before testing user intent
                        user_prompt_clean = re.sub(r"^\s*@sel\[[^\]]*\]\s*", "", raw_prompt).lower()
                        excl_or_global_tokens = (
                            "빼고", "말고", "제외", "except", "other than", "unselected", "not selected",
                            "without selected", "all ", "모든", "전체",
                        )
                        prompt_targets_sel = (
                            any(tok in user_prompt_clean for tok in ("@sel", "선택", "selected", "this atom", "these atoms"))
                            and not any(tok in user_prompt_clean for tok in excl_or_global_tokens)
                        )
                        syms_sc = self._structure_cache.get("symbols", []) if isinstance(self._structure_cache, dict) else []
                        sel_syms = {str(syms_sc[int(i)]) for i in active_sel if 0 <= int(i) < len(syms_sc)}
                        uniq_hexes = {str(v).strip().upper() for v in cols.values() if str(v or "").strip()}
                        cols_keys_match_sel = bool(cols) and all(
                            (str(k).strip() in sel_syms) or (str(k).strip().lower().replace(" ", "") in sel_alias_keys)
                            for k in cols.keys()
                        )
                        route_all_cols_to_sel = bool(
                            active_sel
                            and not raw_ac
                            and not has_c_target
                            and prompt_targets_sel
                            and len(uniq_hexes) == 1
                            and cols_keys_match_sel
                        )
                        if route_all_cols_to_sel:
                            hx_sel = next(iter(uniq_hexes))
                            for idx_s in active_sel:
                                if n_sc is None or 0 <= int(idx_s) < n_sc:
                                    self._custom_atom_colors[int(idx_s)] = hx_sel
                        else:
                            for el, hx in cols.items():
                                el_key = str(el).strip()
                                if el_key.lower().replace(" ", "") in sel_alias_keys:
                                    if active_sel:
                                        for idx_s in active_sel:
                                            if n_sc is None or 0 <= int(idx_s) < n_sc:
                                                self._custom_atom_colors[int(idx_s)] = str(hx).strip().upper()
                                else:
                                    self._custom_element_colors[el_key] = str(hx)
                    if isinstance(raw_ac, dict):
                        for k_i, hx in raw_ac.items():
                            try:
                                idx_k = int(k_i)
                            except Exception:
                                continue
                            if n_sc is None or 0 <= idx_k < n_sc:
                                if hx:
                                    self._custom_atom_colors[idx_k] = str(hx).strip().upper()
                                else:
                                    self._custom_atom_colors.pop(idx_k, None)
                    if has_c_target and "color" in act:
                        hx_t = str(act["color"] or "").strip()
                        for idx_t in c_targets:
                            if hx_t and hx_t.lower() != "default":
                                self._custom_atom_colors[idx_t] = hx_t.upper()
                            else:
                                self._custom_atom_colors.pop(idx_t, None)
                    elem_ov = self._ai_style_overrides.setdefault("elements", {})
                    for sub_k in ("site_colors", "radii", "site_radii"):
                        if isinstance(act.get(sub_k), dict):
                            dst_sub = elem_ov.setdefault(sub_k, {})
                            for k2, v2 in act[sub_k].items():
                                dst_sub[str(k2)] = v2
                    need_rebuild = True
                    applied += 1

                elif kind == "set_polyhedra":
                    enabled = bool(act.get("enabled", True))
                    self.chk_polyhedra.setChecked(enabled)
                    poly_keys = (
                        "enabled", "centers", "ligands", "cutoff", "min_vertices", "max_vertices",
                        "color", "alpha", "roughness", "coat_weight", "coat_roughness", "ior", "specular",
                        "edge_radius", "edge_color", "edge_metallic", "edge_roughness",
                        "show_center_bonds", "center_bond_radius", "bevel_width", "inset_scale",
                    )
                    poly_ov = self._ai_style_overrides.setdefault("polyhedra", {})
                    poly_ov["enabled"] = enabled
                    for k in poly_keys:
                        if k in act:
                            poly_ov[k] = copy.deepcopy(act[k])
                    if "alpha" in act and hasattr(self, "slider_poly_alpha"):
                        raw_pa = float(act["alpha"])
                        pa_val = max(10.0, min(90.0, raw_pa * 100.0 if raw_pa <= 1.0 else raw_pa))
                        pa_pct = max(10, min(90, int(round(pa_val))))
                        self.slider_poly_alpha.setValue(pa_pct)
                        self.lbl_poly_alpha.setText(f"{pa_pct}%")
                    need_rebuild = True
                    applied += 1

                elif kind == "set_dimers":
                    from atmos_studio.core.dimers import normalize_dimers_config

                    enabled = bool(act.get("enabled", True))
                    dimer_keys = (
                        "enabled", "element", "min_dist", "cutoff", "bond_order", "bond_radius",
                        "bond_color", "atom_color", "envelope", "envelope_radius", "envelope_color",
                        "envelope_alpha", "show_distance",
                    )
                    cand_d = dict(self._ai_style_overrides.get("dimers")) if isinstance(self._ai_style_overrides.get("dimers"), dict) else {}
                    cand_d["enabled"] = enabled
                    for k in dimer_keys:
                        if k in act:
                            cand_d[k] = copy.deepcopy(act[k])
                    validated_d = normalize_dimers_config(cand_d)
                    self._ai_style_overrides["dimers"] = validated_d
                    if hasattr(self, "_apply_dimers_ui_dict"):
                        self._apply_dimers_ui_dict(validated_d)
                    need_rebuild = True
                    applied += 1

                elif kind == "set_bonds_style":
                    if "mode" in act:
                        self._set_combo_case_insensitive(self.combo_bonds, str(act["mode"]))
                    if "color_mode" in act:
                        self._set_combo_case_insensitive(self.combo_bond_color, str(act["color_mode"]))
                    bond_ov = self._ai_style_overrides.setdefault("bonds", {})
                    for k in ("mode", "color_mode", "color", "radius", "bicolor_split", "pair_radii", "single_color_pairs", "cutoffs"):
                        if k in act:
                            bond_ov[k] = copy.deepcopy(act[k])
                    need_rebuild = True
                    applied += 1

                elif kind == "set_annotations" and self._structure_cache is not None:
                    if bool(act.get("clear", False)):
                        self._annotations.clear()
                        if hasattr(self, "_unpin_all_probes"):
                            self._unpin_all_probes()
                    raw_items = act.get("items") or act.get("annotations") or []
                    if isinstance(raw_items, list):
                        n_at = len(self._structure_cache.get("symbols", []))
                        for item in normalize_annotations_list(raw_items, n_at):
                            self._upsert_annotation(item)
                    need_rebuild = True
                    applied += 1

                elif kind == "select_atoms" and self._structure_cache is not None:
                    syms = self._structure_cache.get("symbols", [])
                    pos = self._structure_cache.get("positions", [])
                    sl_list = self._structure_cache.get("site_labels")
                    n = len(syms)
                    mode = str(act.get("mode", "elements")).strip().lower()
                    additive = bool(act.get("additive", False))
                    chosen: set[int] = set(self._selected_atoms) if additive else set()
                    if mode == "all":
                        chosen = set(range(n))
                    elif mode == "clear":
                        chosen.clear()
                    elif mode == "invert":
                        chosen = set(range(n)) - set(self._selected_atoms)
                    elif mode == "spotlight":
                        focal, sp_al = compute_adsorbate_spotlight_alphas(syms, pos, focal_indices=self._selected_atoms or None)
                        chosen = set(focal)
                        spotlight_alphas = sp_al
                    elif mode == "expand_shell":
                        cutoff_val = max(0.5, min(15.0, float(act.get("cutoff", self.spin_shell_cutoff.value()))))
                        self.spin_shell_cutoff.setValue(cutoff_val)
                        seeds = set(self._selected_atoms)
                        if not seeds and isinstance(act.get("indices"), list):
                            seeds = {int(i) for i in act["indices"] if 0 <= int(i) < n}
                        chosen = find_neighbor_atoms(pos, seeds, cutoff_a=cutoff_val)
                    elif mode == "elements":
                        el_set = {str(e).strip() for e in (act.get("elements") or [])}
                        chosen |= {i for i, s in enumerate(syms) if str(s) in el_set}
                    elif mode == "sites" and isinstance(sl_list, list):
                        s_set = {str(x).strip() for x in (act.get("sites") or [])}
                        chosen |= {i for i in range(min(n, len(sl_list))) if str(sl_list[i] or "").strip() in s_set}
                    elif mode == "indices":
                        chosen |= {int(i) for i in (act.get("indices") or []) if 0 <= int(i) < n}
                    elif mode == "z_range":
                        zmin = float(act.get("z_min", -1e9))
                        zmax = float(act.get("z_max", 1e9))
                        chosen |= {i for i, xyz in enumerate(pos) if zmin <= float(xyz[2]) <= zmax}
                    elif mode == "query" or act.get("query"):
                        q_str = str(act.get("query") or "").strip()
                        if q_str:
                            active_sel = (
                                self._ai_active_selected_atoms
                                if getattr(self, "_ai_active_selected_atoms", None) is not None
                                else self._selected_atoms
                            )
                            chosen |= set(query_atoms(self._structure_cache, q_str, selected=active_sel))
                    self._selected_atoms = chosen
                    self._selection_order = sorted(chosen)
                    need_sync_alphas = True
                    applied += 1

                elif kind == "compose_panels":
                    # Defer until AFTER _rebuild_viewport, _sync_selection_and_alphas, and _sync_light_sources finish!
                    pending_compose_actions.append(dict(act))
                    applied += 1

                elif kind == "update_profile":
                    prof = dict(self._load_active_research_profile())
                    for pk in (
                        "research_topic",
                        "target_journal",
                        "preferred_backdrop",
                        "preferred_palette",
                        "preferred_style_notes",
                        "language",
                        "custom_instructions",
                    ):
                        if pk in act and act[pk] is not None:
                            prof[pk] = str(act[pk])
                    prof = normalize_research_profile(prof)
                    self._cached_research_profile = prof
                    if getattr(self, "_prompt_missing_blender", False):
                        save_research_profile(prof)
                    self._flash_status("Updated Research Profile memory", 2200)
                    applied += 1

                elif kind == "set_opacity":
                    if "opacity" in act:
                        raw_op = float(act["opacity"])
                        op_val = max(0.0, min(100.0, raw_op * 100.0 if raw_op <= 1.0 else raw_op))
                        op_pct = max(0, min(100, int(round(op_val))))
                        self.slider_opacity.setValue(op_pct)
                        self.lbl_opacity.setText(f"{op_pct}%")
                    if "fade_selected" in act:
                        self.chk_fade_selected.setChecked(bool(act["fade_selected"]))
                    if "fade_unselected" in act:
                        self.chk_fade_unselected.setChecked(bool(act["fade_unselected"]))
                    if "show_selection_outline" in act:
                        self.chk_selection_outline.setChecked(bool(act["show_selection_outline"]))
                    need_sync_alphas = True
                    applied += 1

                elif kind == "set_light_source":
                    if act.get("clear"):
                        self._light_atom_indices.clear()
                        self._light_custom_color = ""
                    elif self._structure_cache is not None:
                        syms = self._structure_cache.get("symbols", [])
                        sl_list = self._structure_cache.get("site_labels")
                        n = len(syms)
                        targets: set[int] = set()
                        if act.get("use_selected"):
                            targets |= set(self._selected_atoms)
                        if isinstance(act.get("elements"), list):
                            el_set = {str(e).strip() for e in act["elements"]}
                            targets |= {i for i, s in enumerate(syms) if str(s) in el_set}
                        if isinstance(act.get("sites"), list) and isinstance(sl_list, list):
                            s_set = {str(x).strip() for x in act["sites"]}
                            targets |= {i for i in range(min(n, len(sl_list))) if str(sl_list[i] or "").strip() in s_set}
                        if isinstance(act.get("indices"), list):
                            targets |= {int(i) for i in act["indices"] if 0 <= int(i) < n}
                        if targets:
                            self._light_atom_indices = set(sorted(targets)[:16])
                    if "color" in act:
                        col_val = str(act["color"] or "").strip()
                        self._light_custom_color = "" if col_val.lower() in ("", "auto") else col_val.upper()
                    if "power" in act:
                        p_val = max(0.2, min(3.0, float(act["power"])))
                        pv = max(20, min(300, int(round(p_val * 100.0))))
                        if hasattr(self, "slider_light_power"):
                            self.slider_light_power.setValue(pv)
                            if hasattr(self, "lbl_light_power"):
                                self.lbl_light_power.setText(f"{pv / 100.0:.1f}×")
                        else:
                            self._light_power_fallback = pv
                    if "halo" in act:
                        raw_h = float(act["halo"])
                        h_val = max(0.0, min(250.0, raw_h * 100.0 if raw_h <= 3.0 else raw_h))
                        hv = max(0, min(250, int(round(h_val))))
                        if hasattr(self, "slider_light_halo"):
                            self.slider_light_halo.setValue(hv)
                            if hasattr(self, "lbl_light_halo"):
                                self.lbl_light_halo.setText(f"{hv}%")
                        else:
                            self._light_halo_fallback = hv
                    need_sync_lights = True
                    need_rebuild = True
                    applied += 1

                elif kind == "set_dof":
                    if "enabled" in act:
                        self.chk_dof.setChecked(bool(act["enabled"]))
                    if act.get("focus_selected") and self._selected_atoms:
                        self._dof_focus_atoms = set(self._selected_atoms)
                        self.chk_dof.setChecked(True)
                    elif isinstance(act.get("focus_elements"), list) and self._structure_cache is not None:
                        el_set = {str(e).strip() for e in act["focus_elements"]}
                        syms = self._structure_cache.get("symbols", [])
                        hits = {i for i, s in enumerate(syms) if str(s) in el_set}
                        if hits:
                            self._dof_focus_atoms = hits
                            self.chk_dof.setChecked(True)
                    if "focus_offset" in act:
                        self._dof_focus_atoms.clear()
                        fo_val = max(-30.0, min(30.0, float(act["focus_offset"])))
                        sv = max(-300, min(300, int(round(fo_val * 10.0))))
                        self.slider_dof_focus.setValue(sv)
                    if "blur" in act:
                        raw_b = float(act["blur"])
                        b_val = max(5.0, min(200.0, raw_b * 100.0 if raw_b <= 2.5 else raw_b))
                        bv = max(5, min(200, int(round(b_val))))
                        self.slider_dof_blur.setValue(bv)
                        self.lbl_dof_blur.setText(f"{bv}%")
                    need_sync_dof = True
                    applied += 1

                elif kind == "set_lattice_planes":
                    if act.get("clear"):
                        new_planes: list[dict[str, Any]] = []
                    elif act.get("replace", True):
                        new_planes = normalize_lattice_planes(act.get("planes"))
                    else:
                        # Appended planes without a color continue the palette after the current ones
                        new_planes = normalize_lattice_planes([*self._lattice_planes, *act.get("planes")])
                    if new_planes and self._lattice_plane_basis() is None:
                        self._flash_status("Lattice planes need a periodic 3D crystal cell.", 3200)
                        continue
                    if new_planes != self._lattice_planes:
                        self._lattice_planes = new_planes
                        self._sync_lattice_planes_panel()
                        need_rebuild = True
                    applied += 1

                elif kind == "align_view":
                    # Applied after the rebuild below so it also wins over presets in the same batch
                    align_key = "hkl" if act.get("hkl") is not None else "uvw"
                    post_align = (align_key, [float(v) for v in act[align_key]])
                    applied += 1

                elif kind == "set_camera":
                    if "preset" in act:
                        self._view_preset_value = str(act["preset"]).strip()
                        self._view_file_value = ""
                        self._use_interactive_cam = False
                        need_cam_reset = True
                        need_rebuild = True
                    if "view_file" in act and str(act["view_file"]).strip():
                        vf = Path(str(act["view_file"]).strip()).expanduser()
                        if vf.is_file():
                            self._view_file_value = str(vf)
                            self._use_interactive_cam = False
                            self._apply_loaded_view_state(self._view_file_value)
                            for w in widgets:
                                w.blockSignals(True)
                            need_cam_reset = True
                            need_rebuild = True
                    if act.get("fit"):
                        self._view_file_value = ""
                        self._use_interactive_cam = False
                        need_cam_reset = True
                        need_rebuild = True
                    if "crop_z" in act:
                        cz = str(act["crop_z"]).strip()
                        cz_low = cz.lower()
                        if cz_low in ("none", "auto"):
                            self._crop_z_mode = cz_low
                            self.combo_crop_z.setCurrentText(cz_low)
                            self.entry_crop_z.setEnabled(False)
                        else:
                            self._crop_z_mode = "custom"
                            self._crop_z_custom = cz
                            self.combo_crop_z.setCurrentText("custom")
                            self.entry_crop_z.setText(cz)
                            self.entry_crop_z.setEnabled(True)
                        need_cam_reset = True
                        need_rebuild = True
                    if isinstance(act.get("orbit_deg"), (list, tuple)) and len(act["orbit_deg"]) == 2:
                        post_orbit = (math.radians(float(act["orbit_deg"][0])), math.radians(float(act["orbit_deg"][1])))
                    if isinstance(act.get("pan"), (list, tuple)) and len(act["pan"]) == 2:
                        post_pan = (float(act["pan"][0]), float(act["pan"][1]))
                    if "zoom" in act:
                        post_zoom = float(act["zoom"])
                    if act.get("center_selected") and self._selected_atoms and self._structure_cache is not None:
                        pos = self._structure_cache.get("positions", [])
                        pts = [pos[i] for i in sorted(self._selected_atoms) if 0 <= i < len(pos)]
                        if pts:
                            post_center_target = np.mean(np.asarray(pts, dtype=np.float64), axis=0)
                    elif isinstance(act.get("center_elements"), list) and self._structure_cache is not None:
                        el_set = {str(e).strip() for e in act["center_elements"]}
                        syms = self._structure_cache.get("symbols", [])
                        pos = self._structure_cache.get("positions", [])
                        pts = [pos[i] for i, s in enumerate(syms) if str(s) in el_set and i < len(pos)]
                        if pts:
                            post_center_target = np.mean(np.asarray(pts, dtype=np.float64), axis=0)
                    if isinstance(act.get("boundary"), (list, tuple)) and len(act["boundary"]) == 6:
                        bvals = [max(-20.0, min(20.0, float(v))) for v in act["boundary"]]
                        for sp_min, sp_max, lo_v, hi_v in (
                            (getattr(self, "spin_rep_min_x", None), self.spin_rep_x, bvals[0], bvals[1]),
                            (getattr(self, "spin_rep_min_y", None), self.spin_rep_y, bvals[2], bvals[3]),
                            (getattr(self, "spin_rep_min_z", None), self.spin_rep_z, bvals[4], bvals[5]),
                        ):
                            if hi_v <= lo_v:
                                hi_v = lo_v + 0.1
                            if sp_min is not None:
                                sp_min.blockSignals(True)
                                sp_min.setValue(lo_v)
                                sp_min.blockSignals(False)
                            sp_max.blockSignals(True)
                            sp_max.setValue(hi_v)
                            sp_max.blockSignals(False)
                        self._schedule_inspect()
                    elif isinstance(act.get("replicate"), (list, tuple)) and len(act["replicate"]) == 3:
                        for sp_min in (
                            getattr(self, "spin_rep_min_x", None),
                            getattr(self, "spin_rep_min_y", None),
                            getattr(self, "spin_rep_min_z", None),
                        ):
                            if sp_min is not None:
                                sp_min.blockSignals(True)
                                sp_min.setValue(0.0)
                                sp_min.blockSignals(False)
                        for sp, rv in zip((self.spin_rep_x, self.spin_rep_y, self.spin_rep_z), act["replicate"]):
                            sp.blockSignals(True)
                            sp.setValue(max(0.05, min(20.0, float(rv))))
                            sp.blockSignals(False)
                        self._schedule_inspect()
                    if "unwrap" in act:
                        want_u = bool(act["unwrap"])
                        if hasattr(self, "_set_pbc_mode_ui"):
                            self._set_pbc_mode_ui("unwrap" if want_u else ("wrap" if bool(act.get("wrap", True)) else "raw"), trigger_inspect=True)
                    elif "wrap" in act:
                        if hasattr(self, "_set_pbc_mode_ui"):
                            self._set_pbc_mode_ui("wrap" if bool(act["wrap"]) else "raw", trigger_inspect=True)
                        else:
                            self.chk_wrap.setChecked(bool(act["wrap"]))
                            self._schedule_inspect()
                    if "recall_bookmark" in act:
                        try:
                            slot_r = int(act["recall_bookmark"])
                        except Exception:
                            slot_r = 0
                        bm_d = self._camera_bookmarks.get(str(slot_r))
                        if isinstance(bm_d, dict):
                            post_view_dict = copy.deepcopy(bm_d)
                    if "save_bookmark" in act:
                        try:
                            slot_s = int(act["save_bookmark"])
                        except Exception:
                            slot_s = 0
                        if slot_s in (1, 2, 3):
                            post_save_bookmarks.append(slot_s)
                    applied += 1

                elif kind == "set_material":
                    if act.get("reset_atom_materials"):
                        self._custom_atom_materials.clear()
                        need_rebuild = True
                    mat_ov = self._ai_style_overrides.setdefault("material", {})
                    for mk in ("roughness", "metallic", "specular", "coat_weight", "subsurface_weight", "ao_factor", "metal", "nonmetal", "by_element", "by_site"):
                        if mk in act:
                            mat_ov[mk] = copy.deepcopy(act[mk])
                            need_rebuild = True
                    raw_am = act.get("atom_materials")
                    if isinstance(raw_am, dict):
                        n_sc = len(self._structure_cache.get("symbols", [])) if self._structure_cache else None
                        for k_i, m_val in raw_am.items():
                            try:
                                idx_k = int(k_i)
                            except Exception:
                                continue
                            if n_sc is None or 0 <= idx_k < n_sc:
                                m_key = normalize_finish_key(m_val)
                                if m_key:
                                    self._custom_atom_materials[idx_k] = m_key
                                else:
                                    self._custom_atom_materials.pop(idx_k, None)
                                need_rebuild = True
                    has_m_target, m_targets = self._resolve_action_target_atoms(act)
                    fin_spec = str(act.get("finish") or act.get("preset") or act.get("material") or "").strip().lower()
                    if fin_spec:
                        fin_key = normalize_finish_key(fin_spec)
                        if has_m_target:
                            for idx_t in m_targets:
                                if fin_key:
                                    self._custom_atom_materials[idx_t] = fin_key
                                elif fin_spec in ("default", "reset", "clear"):
                                    self._custom_atom_materials.pop(idx_t, None)
                            need_rebuild = True
                        elif self._select_finish(fin_spec):
                            need_rebuild = True
                    applied += 1

                elif kind == "set_lighting":
                    lt_ov = self._ai_style_overrides.setdefault("lighting", {})
                    for lk in ("background_strength", "background_color", "extra_lights", "sun", "fill", "rim"):
                        if lk in act:
                            lt_ov[lk] = copy.deepcopy(act[lk])
                            need_rebuild = True
                    for shortcut_k, target_light in (("sun_energy", "sun"), ("fill_energy", "fill"), ("rim_energy", "rim")):
                        if shortcut_k in act:
                            sub = lt_ov.setdefault(target_light, {})
                            if isinstance(sub, dict):
                                sub["energy"] = float(act[shortcut_k])
                            need_rebuild = True
                    applied += 1

                elif kind == "set_render_settings":
                    if "style" in act:
                        self._select_style_value(str(act["style"]))
                        raw_st = self._resolve_raw_style_dict()
                        syms_s = self._structure_cache.get("symbols", []) if self._structure_cache else []
                        sl_s = self._structure_cache.get("site_labels") if self._structure_cache else None
                        self._apply_loaded_style_state(raw_st, syms=syms_s, site_labels=sl_s, is_explicit_style=True)
                        for w in widgets:
                            w.blockSignals(True)
                        need_rebuild = True
                    if "output_path" in act and str(act["output_path"] or "").strip():
                        self.entry_output.setText(str(act["output_path"]).strip())
                    if "resolution" in act:
                        r_raw = str(act["resolution"]).strip().lower()
                        r_map = {
                            "nature_1col": "Nature 1-Col (300 DPI)",
                            "nature_2col": "Nature 2-Col (300 DPI)",
                            "acs_1col": "ACS 1-Col (600 DPI)",
                            "acs_2col": "ACS 2-Col (600 DPI)",
                        }
                        if r_raw in r_map:
                            pname = r_map[r_raw]
                            self.combo_resolution.setCurrentText(pname)
                            rw, rh, rdpi = JOURNAL_PRESETS[pname]
                            self._res_w, self._res_h, self._target_dpi = rw, rh, rdpi
                        elif "x" in r_raw:
                            parts = [p.strip() for p in r_raw.split("x", 1)]
                            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                                self._res_w = max(16, int(parts[0]))
                                self._res_h = max(16, int(parts[1]))
                        need_rebuild = True
                    if "samples" in act:
                        self.spin_samples.setValue(max(1, min(512, int(act["samples"]))))
                    ren_ov = self._ai_style_overrides.setdefault("render", {})
                    for rk in ("view_transform", "look", "exposure"):
                        if rk in act:
                            ren_ov[rk] = act[rk]
                            need_rebuild = True
                    applied += 1
        finally:
            for w in widgets:
                w.blockSignals(False)

        if self._structure_cache is not None:
            if need_rebuild or need_cam_reset:
                self._rebuild_viewport(reset_camera=need_cam_reset, trigger_preview=False, record_undo=False)
            if self._vp_scene is not None and post_view_dict is not None:
                self._vp_scene.apply_view_dict(
                    post_view_dict,
                    aspect=self._res_w / max(1, self._res_h),
                    crop_z=self._parse_crop_z_tuple(),
                )
                self._use_interactive_cam = True
                self.viewport.mark_geometry_dirty()
                self.viewport.update()
                if hasattr(self, "_sync_camera_left_to_right"):
                    self._sync_camera_left_to_right()
            if post_align is not None:
                try:
                    self._flash_status(self._fit_camera_to_axis(post_align[1], kind=post_align[0]), 3000)
                except ValueError as exc:
                    self._flash_status(str(exc), 3400)
            if self._vp_scene is not None and (
                post_orbit is not None or post_pan is not None or post_zoom is not None or post_center_target is not None
            ):
                self._use_interactive_cam = True
                if post_center_target is not None:
                    self._vp_scene.target = post_center_target.copy()
                if post_orbit is not None:
                    self._vp_scene.orbit(post_orbit[0], post_orbit[1])
                if post_pan is not None:
                    self._vp_scene.pan(post_pan[0], post_pan[1])
                if post_zoom is not None and post_zoom > 0:
                    self._vp_scene.zoom(1.0 / post_zoom)
                self.viewport.mark_geometry_dirty()
                self.viewport.update()
                if hasattr(self, "_sync_camera_left_to_right"):
                    self._sync_camera_left_to_right()
            for bm_slot in post_save_bookmarks:
                self.save_camera_bookmark(bm_slot)
            if need_sync_lights and hasattr(self, "_sync_light_sources"):
                self._sync_light_sources(trigger_blender=False, clear_preview=True)
            if need_sync_alphas:
                self._sync_selection_and_alphas(trigger_blender=False, alphas_override=spotlight_alphas)
            if need_sync_dof:
                self._sync_dof_state(trigger_blender=False, clear_preview=True)
            if hasattr(self, "_sync_collapsible_badges"):
                self._sync_collapsible_badges()
            if record_undo:
                self._record_history_snapshot()
            if trigger_preview and not pending_top_side and not pending_render and not pending_compose_actions:
                self._request_blender_preview()

        for cli_argv in pending_raw_cli:
            def _run_raw(argv_tokens: list[str] = cli_argv) -> None:
                try:
                    proc = self._popen_cli(argv_tokens)
                    if proc.stdout is not None:
                        for ln in proc.stdout:
                            self._bridge.render_log.emit(ln.rstrip())
                    proc.wait()
                except Exception as exc:
                    self._bridge.render_log.emit(f"CLI error: {exc}")

            threading.Thread(target=_run_raw, daemon=True).start()

        if pending_copy and self._vp_scene is not None:
            self._on_copy_image()
        if pending_compose_actions and self._structure_cache is not None:
            for cmp_act in pending_compose_actions:
                self._run_compose_panels_action(cmp_act)
        elif pending_top_side and self._structure_cache is not None:
            self._on_render_top_side_panel()
        elif pending_render and self._structure_cache is not None:
            self._on_render()
        if edit_ops or edit_err:
            self._report_agent_edit_request(edit_ops, error=edit_err)
        return applied

    def _run_compose_panels_action(self, act: dict[str, Any]) -> None:
        """Execute a Top+Side or Multi-Panel compose action after scene sync, asynchronously with live preview."""
        if self._structure_cache is None or getattr(self, "_busy", False):
            return
        src_spec = str(act.get("source") or "current_top_side").strip()
        in_p_str = extract_input_path(self.entry_input.text()) if hasattr(self, "entry_input") else ""
        out_spec = str(act.get("out") or "").strip()
        dark_bg = bool(act.get("dark", self._is_dark_backdrop()))
        title_txt = str(act.get("title") or "").strip()
        is_top_side = src_spec.lower() in ("current_top_side", "top_side")

        # Unified GUI Top+Side: when Blender is ready and no explicit headless output path override is requested,
        # use the async high-res Cycles Top+Side pipeline which renders in the background and shows live review_strip!
        blender_exe = self.entry_blender.text().strip() if hasattr(self, "entry_blender") else ""
        has_blender = bool(blender_exe and Path(blender_exe).expanduser().is_file())
        if is_top_side and not out_spec and has_blender and getattr(self, "_prompt_missing_blender", False):
            self._pending_compose_notify_chat = True
            self._on_render_top_side_panel()
            return

        style_cur = self._resolve_style_dict(for_dark_bg=dark_bg)
        r_scale = round(self.slider_scale.value() / 100.0, 2) if hasattr(self, "slider_scale") else 1.0
        show_sb = bool(self.chk_scale_bar.isChecked()) if hasattr(self, "chk_scale_bar") else True
        show_ax = bool(self.chk_show_axes.isChecked()) if hasattr(self, "chk_show_axes") else True
        show_leg = bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False
        struct_snap = copy.deepcopy(self._structure_cache)

        if is_top_side:
            out_p = Path(out_spec).expanduser() if out_spec else (
                Path(in_p_str).with_name(f"{Path(in_p_str).stem}_top_side.png")
                if in_p_str
                else Path(self._preview_tmp_dir.name) / "composed_top_side.png"
            )
            self._task_start = time.monotonic()
            self._pending_compose_notify_chat = True
            self._set_busy(True, "Composing Top + Side figure...")

            def _worker_ts() -> None:
                try:
                    res_cmp = compose_top_side_figure(
                        struct_snap,
                        out_path=out_p,
                        style=style_cur,
                        dark_backdrop=dark_bg,
                        title=title_txt or None,
                        radius_scale=r_scale,
                        show_scale_bar=show_sb,
                        show_axes=show_ax,
                        show_legend=show_leg,
                    )
                    self._bridge.panel_done.emit(0, str(res_cmp["out_path"]), "")
                except Exception as exc:
                    self._bridge.panel_done.emit(1, str(out_p), str(exc))

            threading.Thread(target=_worker_ts, daemon=True).start()
            return

        src_raw_resolved = src_spec if (src_spec and src_spec.lower() != "current") else in_p_str
        if not src_raw_resolved:
            return
        src_p = Path(src_raw_resolved).expanduser()
        if not src_p.exists():
            return
        out_p = Path(out_spec).expanduser() if out_spec else (
            (src_p.parent if src_p.is_file() else src_p) / f"{src_p.stem}_panels.png"
        )
        grid_arg = str(act.get("grid") or "auto").strip().lower()
        n_panels_val = int(act.get("n_panels", 4) or 4)
        view_val = str(act.get("view") or self._view_preset_value or "iso")
        self._task_start = time.monotonic()
        self._pending_compose_notify_chat = True
        self._set_busy(True, "Composing multi-panel figure...")

        def _worker_mp() -> None:
            try:
                res_cmp = compose_multipanel_figure(
                    src_p,
                    out_path=out_p,
                    n_panels=n_panels_val,
                    grid=None if grid_arg == "auto" else grid_arg,
                    style=style_cur,
                    view_preset=view_val,
                    dark_backdrop=dark_bg,
                    title=title_txt or None,
                    radius_scale=r_scale,
                    show_scale_bar=show_sb,
                    show_axes=show_ax,
                    show_legend=show_leg,
                )
                self._bridge.panel_done.emit(0, str(res_cmp["out_path"]), "")
            except Exception as exc:
                self._bridge.panel_done.emit(1, str(out_p), str(exc))

        threading.Thread(target=_worker_mp, daemon=True).start()
