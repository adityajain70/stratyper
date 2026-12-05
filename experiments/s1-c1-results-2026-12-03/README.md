# S1 (Pattern-Aware Sampling) & C1 (Bounded Row-Context CTD): Full NYC-E / NYC-CG Results

Completed: **2026-12-03** (America/New_York) on code commit `f9acfbabfe0824769b65b6cf207e543075760f49` (`codex/row-context-discovery`, built on top of `d49a7f8` PR #2).

All 10 full-collection runs (`B0`, `B0_budget`, `R1_budget`, `S1_budget`, `C1` × `NYC-E`, `NYC-CG`) reused the verified 2026-11-22 embedding caches (`paraphrase-mpnet-base-v2`, SHA-256 verified, zero embedding recomputations) and were evaluated under the shared, method-blind all-column LLM judge (`scripts/evaluate_sampling.py`, `gpt-4.1-mini-2025-04-14`, temperature `0`, seed `42`, 20 distinct value samples + 3 context rows).

No API keys, credentials, raw datasets, or large raw logs/pickles are committed here. Full per-column predictions, raw logs, and evaluation JSONL caches remain stored in private NYU storage.

---

## Key Findings

1. **Modification 2 (`C1`: Bounded Row-Context CTD) wins consistently on BOTH collections**, passing the pre-registered practical gate (`>= +2pp` all-column hit rate without losing micro precision or coverage):
   - **NYC-E** (`B0` → `C1`): All-column hit rate **76.88% → 79.00% (+2.11pp)**, micro precision **80.94% → 83.17% (+2.23pp)**, macro precision **86.38% → 88.81% (+2.43pp)**, annotated hit rate **91.13% → 93.70% (+2.57pp)**, and unique discovered types dropped **335 → 290 (-13.4%)**.
   - **NYC-CG** (`B0` → `C1`): All-column hit rate **53.92% → 56.43% (+2.51pp)**, micro precision **66.04% → 67.68% (+1.64pp)**, macro precision **77.53% → 80.29% (+2.76pp)**, annotated hit rate **84.71% → 88.60% (+3.89pp)**.
   - **Downstream CCTA savings**: Although `C1` adds ~31% CTD input tokens on NYC-CG (`413k → 539k`), cleaner Stage-1 discoveries **reduced Stage-2 CCTA calls** on both collections (NYC-E: `750 → 673`; NYC-CG: `1,160 → 964`, `-19.2%` mini input tokens).
2. **Modification 1 (`S1_budget`: Pattern-Aware Sampling) shows strong collection-dependent effects**:
   - The controlled sample-budget wrapper itself (`B0` → `B0_budget`) substantially improved **NYC-CG** micro precision (**66.04% → 76.70%, +10.66pp**) and reduced unique types (`235 → 211`) by preventing legacy typed-value sample overflow.
   - Comparing `S1_budget` against its causal reference `B0_budget`:
     - On **NYC-E** (numeric-heavy), `S1_budget` improved micro precision (**80.80% → 83.21%, +2.41pp**) and all-column hit rate (**76.80% → 77.47%, +0.67pp**), though uniform random control `R1_budget` achieved the highest overall score among sampling arms on NYC-E (`86.01%` micro prec, `79.14%` all-col hit rate).
     - On **NYC-CG** (textual-heavy), `S1_budget` slightly improved **numeric** columns (`84.98% → 86.66%` micro prec), but **dropped on textual columns** (`72.82% → 61.41%` micro prec, `-11.41pp`; overall all-column hit rate `55.71% → 51.81%`, `-3.91pp`), consistent with exact-length character patterns (`Aaaaaa`) over-fragmenting heterogeneous free-text strings.

---

## Results Summary

### NYC-E (`3,409` eligible columns: `1,978` numeric, `1,431` textual — `0 / 14,466` unresolved judgments)

| Arm | Causal Ref | Coverage | Micro Prec | Macro Prec | Hit (Annotated) | Hit (All) | Unique Types |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0` | Historical `B_orig` | 0.8436 | 0.8094 | 0.8638 | 0.9113 | 0.7688 | 335 |
| `C1` | **`B0`** | 0.8431 | **0.8317** | **0.8881** | **0.9370** | **0.7900** | **290** |
| `B0_budget` | `B0` | 0.8369 | 0.8080 | 0.8671 | 0.9176 | 0.7680 | 329 |
| `S1_budget` | **`B0_budget`** | 0.8436 | 0.8321 | 0.8742 | 0.9183 | 0.7747 | 343 |
| `R1_budget` | `B0_budget` | **0.8480** | **0.8601** | **0.9026** | 0.9332 | **0.7914** | 346 |

### NYC-CG (`3,071` eligible columns: `1,382` numeric, `1,689` textual — `4 / 10,534` unresolved pairs, 1 per arm on `DSNY_Sections.csv :: multipolygon` due to OpenAI 500 server error; lower bounds reported below, upper bounds differ by `<= 0.0005`)

| Arm | Causal Ref | Coverage | Micro Prec | Macro Prec | Hit (Annotated) | Hit (All) | Unique Types |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0` | Historical `B_orig` | 0.6366 | 0.6604 | 0.7753 | 0.8471 | 0.5392 | 235 |
| `C1` | **`B0`** | 0.6369 | 0.6768 | 0.8029 | **0.8860** | **0.5643** | 241 |
| `B0_budget` | `B0` | **0.6408** | **0.7670** | **0.8224** | 0.8694 | 0.5571 | **211** |
| `S1_budget` | **`B0_budget`** | 0.6356 | 0.6905 | 0.7739 | 0.8151 | 0.5181 | 235 |
| `R1_budget` | `B0_budget` | 0.6275 | 0.7545 | 0.8088 | 0.8516 | 0.5344 | 224 |

Full numeric/textual breakdowns are in [metrics_summary.csv](metrics_summary.csv) and [results.json](results.json).

---

## Token Usage & Warm-Cache Runtime

| Collection | Arm | `gpt-4.1` In | `gpt-4.1` Out | `gpt-4.1-mini` In | `gpt-4.1-mini` Out | Warm Wall Time (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| NYC-E | `B0`* | 1,235,790 | 20,633 | 849,754 | 23,076 | 2,115.2 |
| NYC-E | `B0_budget` | 719,315 | 11,515 | 732,839 | 18,755 | 1,921.0 |
| NYC-E | `R1_budget` | 754,916 | 11,499 | 711,338 | 19,309 | 1,823.4 |
| NYC-E | `S1_budget` | 767,155 | 12,297 | 728,800 | 20,279 | 1,853.9 |
| NYC-E | `C1` | 861,547 | 12,823 | 663,001 | 20,049 | 2,020.8 |
| NYC-CG | `B0` | 413,047 | 6,572 | 1,412,866 | 17,985 | 1,784.1 |
| NYC-CG | `B0_budget` | 406,281 | 6,941 | 1,229,483 | 18,010 | 1,504.6 |
| NYC-CG | `R1_budget` | 513,567 | 6,566 | 1,248,753 | 17,836 | 1,532.2 |
| NYC-CG | `S1_budget` | 425,259 | 6,096 | 1,226,228 | 15,510 | 1,490.3 |
| NYC-CG | `C1`† | 539,246 | 7,468 | 1,142,114 | 16,950 | 1,640.0 |

\* `NYC-E B0` logs include one partial Stage-1 attempt interrupted by credit exhaustion before resuming with a fresh API key; completed single-run CTD tokens match the 2026-11-22 baseline (~807k).  
† `NYC-CG C1` was executed with `--max-api-calls 4500 --max-prompt-bytes 350000` because NYC-CG contains a baseline 244 KB geometry cluster prompt (an earlier aborted attempt at the 64 KB default guard was archived locally).

---

## Included Files

- `README.md` — this summary report.
- `metrics_summary.csv` — all 30 evaluation rows (`collection × arm × [all, numeric, textual]`).
- `usage_and_timings.csv` — per-arm token counts and warm-cache wall-clock seconds.
- `results.json` — complete structured metrics, pilot summaries, judge totals, phase timings, and unresolved error metadata.
