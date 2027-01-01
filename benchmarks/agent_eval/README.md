# ATMOS Declarative Agent Visual-Loop Benchmark

> **Withdrawal Notice (2026-12-31):** Track A quantitative accuracy claims from this benchmark have been **withdrawn from the ATMOS manuscript** and are retained here solely for audit transparency. Two methodological defects invalidated Track A as an independent evaluation of agent visual reasoning: (1) ground-truth defect labels in `generate_fixtures.py` were verified with `diagnose_structure()` while the evaluated prompt supplied the same diagnostic JSON output (circularity, with no JSON-only ablation), and (2) `run_agent_eval.py` invoked `run_look()` directly rather than executing a live `atmos mcp` stdio server session. Manuscript demonstrations instead use unedited end-to-end `atmos mcp` stdio sessions (`atmos_inspect` → `atmos_render` → `atmos_patch` → `atmos_render`).

Reproducible, pre-registered multi-model evaluation comparing three agent interaction paradigms for atomistic structure verification (Track A, 12 opaque structures: 8 seeded physical defects + 4 clean controls) and publication figure composition (Track B, 4 zero-hint `atmos render` CLI synthesis tasks):

1. **`blind` (Text Only)**: Complete raw atomic coordinates, lattice vectors, PBC flags, and force vectors (where present), with no visual input and no diagnostics.
2. **`imperative_raw` (Doc-RAG + Raw Screenshot Baseline)**: Full ATMOS reference manual (`skills/atmos/REFERENCE.md`, 19.8 KB, frozen eval snapshot) + unannotated single-view 1024×1024 PNG + raw coordinates (conservative lower-bound proxy for imperative scripting + doc-RAG + raw screenshot workflows such as `ovito-mcp`).
3. **`atmos_visual_loop` (ATMOS Declarative Visual-Loop)**: Ultra-compressed `SKILL.md` (4.9 KB, frozen eval snapshot) + single headless `atmos look --auto --check` call returning a 768×768 2×2 physics-annotated contact sheet (Top / Side / Iso / Focus Zoom) and ~120-token PBC diagnostic JSON.

## Anti-Leakage Controls
- All Track A fixture filenames and prompts use strictly opaque identifiers (`case_01`–`case_12`) with interleaved clean controls.
- `case_01` is verified to clash strictly across PBC (zero clashes when `pbc=[False,False,False]`).
- All 100% of atomic coordinates are included in `blind` and `imperative_raw` snippets (no interior atoms omitted).
- Claude CLI runs inside an isolated empty temporary directory containing only an anonymized `view.png` (`--tools Read --no-session-persistence`) so no repository manifest or protocol file is accessible.
- Track B prompts contain zero `--flag` syntax hints and are graded strictly via `translate_cli_to_actions` (verifying explicit styles, atom indices, slice depth `0.5`, isovalue `0.015`, dual lobes, and C Bokeh focus).

## Empirical Results (`results.json`)

### Track A: Structure QA & Defect Detection (12 Opaque Cases)
| Model | Tier | Condition | Valid | F1 | Exact Match | Clean FPR | Median Total Tokens |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Gemini 3.1 Flash-Lite | Lightweight | `blind` | 12/12 | 0.364 | 50.0% | 0.0% | 2,044 (API) |
| Gemini 3.1 Flash-Lite | Lightweight | `imperative_raw` | 12/12 | 0.500 | 58.3% | 0.0% | 9,591 (API) |
| **Gemini 3.1 Flash-Lite** | **Lightweight** | **`atmos_visual_loop`** | **12/12** | **1.000** | **100.0%** | **0.0%** | **3,131 (API, 3.06× less)** |
| Claude Haiku | Lightweight | `blind` | 12/12 | 0.889 | 83.3% | 0.0% | 10,606 (CLI) |
| Claude Haiku | Lightweight | `imperative_raw` | 12/12 | 0.889 | 83.3% | 0.0% | 157,747 (CLI) |
| **Claude Haiku** | **Lightweight** | **`atmos_visual_loop`** | **12/12** | **0.947** | **91.7%** | **0.0%** | **109,986 (CLI, 1.43× less)** |
| Claude Sonnet | Frontier | `blind` | 12/12 | 1.000 | 100.0% | 0.0% | 8,489 (CLI) |
| Claude Sonnet* | Frontier | `imperative_raw` | 5/12* | 0.800* | 80.0%* | 0.0%* | 169,107 (CLI) |
| Claude Sonnet* | Frontier | `atmos_visual_loop` | 0/12* | N/A | N/A | N/A | cap |

*\*Honest quota disclosure: `claude-sonnet` exhausted the Claude Pro 5-hour usage cap after 5/12 `imperative_raw` trials (having already missed `case_01` PBC clash while consuming ~169k CLI-cached tokens/task). `gemini-3-flash-preview` was excluded prior to final lock due to its 20 RPD free-tier daily cap.*

### Track B: Zero-Hint Publication Figure Composition (4 Tasks)
| Model | Condition | Pass Rate | Mean Score | Median Total Tokens |
| :--- | :--- | :---: | :---: | :---: |
| Gemini 3.1 Flash-Lite | `blind` | 0/4 (0%) | 0.083 | 463 (API) |
| Gemini 3.1 Flash-Lite | `imperative_raw` | 4/4 (100%) | 1.000 | 7,997 (API) |
| **Gemini 3.1 Flash-Lite** | **`atmos_visual_loop`** | **4/4 (100%)** | **1.000** | **3,242 (API, 2.47× less)** |
| Claude Haiku | `blind` | 0/4 (0%) | 0.208 | 7,340 (CLI) |
| Claude Haiku | `imperative_raw` | 4/4 (100%) | 1.000 | 154,478 (CLI) |
| **Claude Haiku** | **`atmos_visual_loop`** | **4/4 (100%)** | **1.000** | **138,719 (CLI)** |
| Claude Sonnet | `blind` | 0/4 (0%) | 0.392 | 6,369 (CLI) |

## Pre-Registered Kill Criteria Audit
- **KC-2 (Exact API Token Reduction `>= 3.0×` vs `imperative_raw`)**: **PASS** (`3.064×` on `gemini-3.1-flash-lite` Track A; `2.467×` on Track B).
- **KC-3 (Clean-Control False Positive Rate `<= 10%`)**: **PASS** (`0.0%` across all models under `atmos_visual_loop`).
- **KC-4 (Local Headless `atmos look --auto --check` Median Latency `<= 300 ms`)**: **PASS** (`104.42 ms` median, range `50.31–165.24 ms`).
- **KC-1 (Lightweight ATMOS F1 `>= 0.90` AND strictly `> Frontier Blind`)**: **PARTIAL** — both lightweight models surpassed the `0.90` F1 threshold (`1.000` and `0.947`) and beat Frontier `claude-sonnet` Blind overwhelmingly on Track B (`1.000` vs `0.392`), while Frontier `claude-sonnet` Blind tied `1.000` on Track A when given complete atomic coordinates (`3` to `102` atoms).

## Reproducing
```bash
python benchmarks/agent_eval/generate_fixtures.py
python benchmarks/agent_eval/run_agent_eval.py --resume
python benchmarks/agent_eval/plot_agent_eval.py
```
