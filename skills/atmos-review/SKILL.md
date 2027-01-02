---
name: atmos-review
description: >-
  Use when dogfooding ATMOS during structure building, visualization, or rendering to log
  bugs, missing capabilities, UX friction, or unused features into an ATMOS review bank,
  when asked for "atmos 리뷰", "atmos 리뷰뱅크", "안 쓰는 기능", "동료 배포 번들", or when
  exporting/syncing colleague reviews from a shared folder into the central ledger. Not for
  routine ATMOS rendering commands alone (use atmos) or general code/PR diff review (use code-review).
---

# ATMOS Review Bank & Dogfooding Skill

Turns atomistic structure building, inspection, and rendering dogfood sessions into structured product feedback backed by a persistent Markdown Review Bank (`ATMOS_INDEX.md` or `~/.atmos/review-bank.md`) and a zero-dependency CLI (`scripts/review_bank.py`).

`<skill>` refers to this skill's directory. Always invoke the bundled helper with an explicit interpreter (`python` on Windows, `python3` on macOS/Linux) on a single line so commands run identically in PowerShell, bash, and zsh.

---

## 1. Two-Track Workflow

### Track 1 — Lightweight Dogfooding Log (ATMOS-First)
Applies whenever `atmos-review` is active during a dogfooding session (or when a user opts into ATMOS-first structure building, inspection, composition, or rendering):
1. **Try ATMOS first** (`atmos build`, `atmos look --check`, `atmos compose`, `atmos render`, `atmos inspect`, or MCP `atmos_*`) before falling back to raw ASE/Python scripts.
2. **Log in 1 single-line command at task end**—whether ATMOS succeeded cleanly (needed so the unused-feature tracker stays accurate) or hit friction/fallback:
   ```text
   python "<skill>/scripts/review_bank.py" log --context "<system>" --workflow "<build|look|compose|render|inspect|mcp|gui>" --features "<canonical-features>" --summary "<1-line outcome>" --finding "Bug|Must|polymer_builder|Concrete failing input & symptom"
   ```
   - Omit `--finding` on clean runs so only session + feature usage counters increment. Escape literal pipes inside finding text as `\|`.
   - **Canonical `--features` names**: `build slab`, `build hydroxylate`, `build pack`, `build sandwich`, `build polymer`, `look`, `inspect`, `compose`, `render`, `patch`, `validate`, `watch`, `profile`, `convert`, `styles`, `gui`, `mcp:atmos_look`, `mcp:atmos_inspect`, `mcp:atmos_patch`, `mcp:atmos_compose`, `mcp:atmos_render`, `mcp:atmos_validate`, `mcp:atmos_edit`, `mcp:atmos_analyze`, `mcp:atmos_gui`.
   - **Colleague shared drop-box**: run `review_bank.py config --json` once; if `dropbox` is configured on a colleague machine (where `bank` is the default `~/.atmos/review-bank.md`), **always append `--also-dropbox`** (requires an explicit `--reviewer` handle) so an anonymized copy with the same session UID lands in `<dropbox>/reviews/<handle>.md`. On the maintainer hub, omit `--also-dropbox` and run `sync` instead.
3. **Keep research responses unobtrusive**: append at most a 1-line footer (`atmos-review: AB-XX 기록 (<features>)`).

### Track 2 — Deep Audit, Hub Sync & Triage
Triggered explicitly (*"atmos 리뷰"*, *"atmos로 만들어보고 감사"*, *"atmos 리뷰뱅크 정리/동기화"*, *"안 쓰는 기능 찾아줘"*, *"동료 배포 번들 내보내기"*):

1. **Deep Dogfood Audit**:
   - Run the requested ATMOS build/visual/render pipeline on real structures.
   - Verify concrete invariants: covalent bond deviations (`|r - r0|`), non-bonded heavy-atom & `H···H` clearances, organic carbon/hydrogen valence (`deg(C) <= 4`, zero ring piercings), ring planarity, scalar/constraint preservation (`mol_id`, `mol_type`, `region`, `fixed_axes`), and rendered PNG visual fidelity.
   - Log every verified defect or gap via `review_bank.py log` and delete temporary scratch directories if requested.
2. **Hub Sync & Triage**:
   - **Hub only**: if a shared drop-box is configured, run `sync` first; for solo setups without a drop-box, skip `sync` and run `report` directly:
     ```text
     python "<skill>/scripts/review_bank.py" sync --json
     python "<skill>/scripts/review_bank.py" report --json
     ```
   - Emit the **REQUIRED** report in this exact order:
     1. **Summary**: total sessions, reviewer count, Open vs Unused/Prune vs Fixed counts, newly synced colleague files (and any failed file errors).
     2. **Prioritized Open Backlog (`Must` -> `Should` -> `Nice`)**: `Bug`, `Missing`, `Improve` items from `open_findings` with `AF-*` ID, count, component, summary, and `resolution`/workaround.
     3. **Unused & Prune Candidates**: both `unused_findings` (`Unused` axis / `Prune-Candidate` status) and `prune_candidates` features (`uses == 0` across `>= 10` sessions or `> 90` days idle across `>= 5` sessions), plus current `zero_use_features` count.
     4. **Next Atmos PR Slice**: 1–2 concrete PR recommendations ready for `develop`.
3. **Mark Fixed Items After Merging**:
   ```text
   python "<skill>/scripts/review_bank.py" resolve --af-id AF-01 --status Fixed --note "PR #191 (2fe6db4)"
   ```

---

## 2. Four-Axis Taxonomy & Evidence Rule

Every `--finding` uses `Axis|Priority|Component|Summary[|Status[|Resolution]]` (escape literal pipes with `\|`):
- **`Bug`**: wrong geometry/physics, crash, silent metadata loss, or missed diagnostic check.
- **`Missing`**: capability absent in ATMOS that forced dropping back to raw ASE/Python or another tool.
- **`Improve`**: working output with clear usability, ergonomics, speed, or visual-quality friction.
- **`Unused`**: redundant flag, dead subcommand, or superseded workflow candidate for pruning.

**No evidence, no finding**: cite the exact command/input and observed failure or workaround; never pad the bank with speculative wishlist items.

---

## 3. Multi-User Setup & Colleague Bundle Export

Paths resolve in order: CLI flag -> env (`ATMOS_REVIEW_BANK`, `ATMOS_REVIEW_DROPBOX`, `ATMOS_REVIEWER`) -> `~/.atmos/review_config.json` -> default `~/.atmos/review-bank.md`.

- **Maintainer (Central Hub, 1-time)**:
  ```text
  python "<skill>/scripts/review_bank.py" config --bank "/path/to/ATMOS_INDEX.md" --dropbox "/path/to/shared-drive/atmos-reviews" --reviewer "<your-handle>"
  ```
- **Export Standalone Colleague Bundle (`.zip` + 1-click `install.py`/`.ps1`/`.sh`)**:
  ```text
  python "<skill>/scripts/review_bank.py" export-bundle -o atmos-review-bundle.zip --default-dropbox "~/OneDrive/atmos-reviews"
  ```
  *(Or via ATMOS CLI: `atmos install-skill --export-bundle atmos-review-bundle.zip`.)* Colleagues unzip and run `powershell -ExecutionPolicy Bypass -File install.ps1 -Reviewer "<handle>" -Dropbox "<shared-folder>"` on Windows, or `bash install.sh --reviewer "<handle>" --dropbox "<shared-folder>"` / `python3 install.py ...` on macOS/Linux (works without upgrading ATMOS). If unpacked directly inside `<shared-folder>/bundle/` next to `reviews/.atmos-review-dropbox` (auto-created by `config --dropbox`), `--dropbox` is auto-detected across OSes and mount paths.
- **SSH drop-box (when no local/SMB mount is available)**: `--dropbox` also accepts `ssh://[user@]host[:port]/abs/remote/path` (uses `BatchMode=yes` over the colleague's existing SSH setup). Bundles exported with `--default-ssh-remote /abs/path [--default-ssh-host-hint <hostname>]` automatically match the colleague's `~/.ssh/config` alias (without reading or printing keys); if auto-discovery cannot find an alias, ask the user once for their SSH host alias and run `review_bank.py config --dropbox "ssh://<alias><remote-path>"`.
- **Sharing without a drop-box**: set `--reviewer <handle>` (otherwise anonymized export uses `anonymous` and redacts the OS login), then run `python "<skill>/scripts/review_bank.py" export --anonymize --out review_export.md` and send the file.

---

## 4. Do Not Skip

| Excuse | Reality |
| :--- | :--- |
| "ATMOS worked fine with zero bugs in this dogfood session, so skip `review_bank.py log`" | Skipping clean dogfood runs starves §3 usage counts and falsely marks active features as `Prune-Candidate`. |
| "Point every labmate's `--bank` at one shared `ATMOS_INDEX.md` on OneDrive" | Simultaneous edits fork cloud-synced files; each reviewer writes only `reviews/<handle>.md` and the hub runs `sync` (deduped by session UID). |
| "Copy raw local Windows/Linux paths or unpublished coordinates into the shared drop-box" | Leaks private workspace/user data; always use `--also-dropbox` or `export --anonymize` before sharing. |
| "Edit the Markdown table by hand during a busy session" | Breaks UID links, pipe escaping, or `uses` tallies; use `review_bank.py log/resolve/sync` for lockfile-guarded atomic updates. |
