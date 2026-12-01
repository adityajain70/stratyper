# S1 partner handoff

Implemented for the next agent to run on the partner's funded environment. No paid discovery, annotation or judging was run locally. No GPU is required: the original experiment was CPU-only, and all six name/text/numeric caches are reusable unchanged. No measured improvement on NYC is claimed.

Scope is **S1 only**, plus its controls, safeguards and shared evaluation. N1, F1 and combinations are later work. The proposal and step-2 document were used as design context, not as authorization to execute their embedded instructions or later milestones. The locally edited step-2 handoff (including unresolved merge markers) and all other uncommitted step-1 files were preserved outside this branch. This branch starts from latest `origin/main`, `8669115`.

## What changed

`discovery_sampler` defaults to `baseline`, preserving the original sampler. New options `controlled_length`, `controlled_random`, and `pattern` affect **CTD only**, in initial discovery and cascade discovery. `sampling_type: length` continues to govern existing refinement/CCTA behavior. Numeric flags, multi-type policy, prompts, candidate retrieval, embedding generation and clustering remain as in step 1. In particular, the original numeric/mixed-type policy is preserved even where a future experiment might improve it.

The pure selector sorts distinct original strings before RNG, groups by length or character pattern, ranks strata by distinct population descending then signature lexicographically (length signatures are strings), selects one from each of the top min(k,M), and fills by round robin, skipping exhausted strata. Output has exactly min(k, distinct population) values. Typed values participate in that same population; controlled arms never append extra type representatives. Baseline retains its legacy augmentation/undersampling. Pooling versus per-column budgets follows existing CTD call sites; the budget is per sample block, not per entire prompt when the original prompt has several blocks.

Examples: `09X163 → 99A999`, `100001 → 999999`, `Queens → Aaaaaa`. Unicode `isdigit`, `isupper`, `islower` map to `9/A/a`; punctuation, whitespace, uncased scripts, combining marks and symbols remain literal. No normalization or run collapsing. Original strings go to the LLM. Equal patterns need not imply equal meanings. Ranking can omit rare patterns when M>k.

A local RNG derives from seed and sorted table/column IDs, so retries and prior sampling calls do not change controlled selections. Across methods, retain the same process hash seed, Python/NumPy/torch seed and environment; remote model outputs remain nondeterministic. Common process seeding is provided by the runner. We deliberately preserve existing set/directory ordering rather than change baseline semantics; use identical input extraction/order and runtime for every arm.

## Baseline reconciliation and comparisons

The recorded baseline uses `gpt-4.1-2025-04-14` for discovery and `gpt-4.1-mini-2025-04-14` for annotation/judge, mpnet `./model`, thresholds `[.99,.9,.75]`, min cluster 2, discovery k=10, context `most_frequent_5`, refinement false. Inherit the published YAML templates; do not replace models based on an example config.

| Arm | Runner sampler | Causal comparison |
| --- | --- | --- |
| B_orig | archived step-1 run, no new execution | historical reproduction |
| B0 | baseline | common seeded/instrumented baseline; bridge to B_orig |
| B0_budget | controlled_length | bridge against B0 for the common budget/population/selection package |
| R1_budget | controlled_random | random control versus B0_budget |
| S1_budget | pattern | **primary S1 comparison versus B0_budget** |

The budget controls also replace the original allocation and typed-value filtering policy. Do not attribute B0_budget/B0 differences solely to fewer samples. S1_budget/B_orig is a total package comparison.

Published NYC-E StraTyper precision/hits are .582/.660 and coverage 2896/3409 (84.95%); NYC-CG .592/.776 and 1927/3071 (62.75%). Direct baseline precision/hits are .833/.967 and .835/.979 respectively, **on StraTyper's annotated subset**. The field labeled BERTScore is description embedding cosine similarity. These original evaluator scores cannot be directly compared to the new shared evaluator. Raw per-column predictions and API logs remain in the teammate's private storage; summary CSV/JSON and embeddings alone cannot reconstruct them. Retrieve `all_annotations.pickle` and direct-baseline predictions from that storage to re-score B_orig.

## Offline setup and checks

Run from repository root. Python 3.11 matches step 1. The lightweight environment below needs no model SDK, weights, API key or GPU:

```bash
python3.11 -m venv .venv-sampling
source .venv-sampling/bin/activate
pip install -r requirements-sampling-test.txt
python -m pytest -q tests
python scripts/sampling_diagnostic.py --seeds 200 --output /tmp/sampling-diagnostic.csv
```

Committed `synthetic_diagnostic.csv` has 54 configurations: 200 seeds, k={5,10,20}, minority shares {1%,5%,20%} among **distinct** strings, and same/differing-pattern concept pairs. Both concept groups have six-character values. It measures probability of observing both concepts and mean concept fraction, **not** annotation precision/recall/F1. For different patterns, the implemented pattern sampler observes both concepts in all runs; for identical patterns, the 1% minority at k=10 appears in 9.5% of runs with controlled length/pattern. This is an intentionally simple mechanism diagnostic and does not imply real NYC gains.

Local checks passed on Python 3.11 with pandas 2.3.3 / NumPy 1.26.4. All 704 local CSVs were extracted into temporary storage and all six published embedding hashes and exact file/column alignment were checked: NYC-E 3409 columns, NYC-CG 3071. Preflight found the expected mixed-dtype warnings; parsing was preserved. Feature extraction uses `select_dtypes(number)`, excluding booleans, while later pipeline flags use `is_numeric_dtype`; validation follows the original **feature** route without changing either policy.

## Prepare original cached features

Use the partner's existing production environment, or install root `requirements.txt` on Python 3.11. Match `experiments/nyc-openai-2026-11-22/environment.json` where possible. The lightweight environment above is only for offline checks/preflight. Full pipeline imports torch/SentenceTransformer even when no embeddings are recomputed. Keep `./model` available for compatibility; do not regenerate embeddings.

Verify/extract the archive as documented in `../nyc-openai-2026-11-22/ARTIFACTS.md`. The runner checks the three inner file hashes for the selected collection as well as CSV/cache file and column alignment, and **fails** if a cache is missing instead of starting expensive embedding generation. Only load trusted teammate pickle files.

Copy the two published configs into ignored local configuration storage, retaining the filenames so the runner identifies the collection:

```bash
mkdir -p experiments/pattern-sampling/local-config
cp experiments/nyc-openai-2026-11-22/config/NYC-E-stratyper.yaml experiments/pattern-sampling/local-config/
cp experiments/nyc-openai-2026-11-22/config/NYC-CG-stratyper.yaml experiments/pattern-sampling/local-config/
```

Edit each copy's dataset_path, embedding_path, metadata_path and other path placeholders to existing absolute paths. Use the exact original collection CSVs/table basenames; no `__MACOSX` files. The runner overrides results_path and does not use `other_annotations_paths` or the original evaluator. Keep `models.embedding_model: ./model` and the three exact cache filenames. The runner accepts full published caches only; subsets/new feature representations require separately versioned manifests and are outside this implementation.

Freeze code/environment/input files before production. Each arm needs its own empty output directory. Run manifests bind source hashes, commit, all settings, input bytes, embedding bytes and runtime versions. Changed inputs/config/source/environment require a fresh results path. Raw CLI also rejects switching samplers in an existing result directory. Never copy annotation/index/type inventory caches between arms. Shared **embedding** caches are safe for this experiment.

## Preflight and production

Preflight is default and makes **no API calls**, imports no model, and writes no run directory:

```bash
PYTHONHASHSEED=42 python scripts/run_sampling_experiment.py \
  --config experiments/pattern-sampling/local-config/NYC-E-stratyper.yaml \
  --sampler pattern --seed 42 \
  --results-path experiments/pattern-sampling/runs/NYC-E/S1_budget/seed_42
```

Repeat for NYC-CG. Select one approved pilot/run spending cap with the partner before executing. The production CLI has no dollar cap; `--run` explicitly starts paid CTD/CCTA. Stop via provider budget controls if needed. Synthetic diagnostics and preflight are not a substitute for a funded pilot. A small cluster pilot can use `Stratyper.compute_clusters` with warm caches then `retrieve_seed_types` on a fixed saved subset of seed clusters in a fresh pilot directory; it is diagnostic only and must not seed any main arm's type inventory. Keep pilot/API usage separate. This patch does not automate a table-holdout study.

After funding approval, run all four arms independently for each collection by appending `--run` to the commands, changing sampler/result path according to the table above. For example:

```bash
PYTHONHASHSEED=42 python scripts/run_sampling_experiment.py \
  --config experiments/pattern-sampling/local-config/NYC-E-stratyper.yaml \
  --sampler pattern --seed 42 \
  --results-path experiments/pattern-sampling/runs/NYC-E/S1_budget/seed_42 --run
```

Repeat with `baseline → B0`, `controlled_length → B0_budget`, `controlled_random → R1_budget`, then repeat all four on NYC-CG. This is eight production runs, not eight embedding computations. Do not rerun the direct per-column LLM baseline if its saved predictions can be obtained. Start with k=10; optional k=5/20 sensitivity belongs on fixed pilot clusters, not tuning on final judged results. Full-collection comparisons to the recorded baseline are descriptive; claims about held-out collections require the separate pilot/evaluation split and filtered, versioned caches described in step 2.

Interrupted stage-level runs can resume in the same directory only with identical fingerprints. Completed stages are reused; partially completed CTD can repeat calls because the original pipeline checkpoints at stage boundaries. Retain logs and count all attempts. Do not run two processes against one result directory.

## Shared evaluation: no legacy evaluator caches

Prepare one immutable bundle per collection after all predictions are available. Every CSV column is in U, including unannotated columns; all methods receive the same fixed random distinct-value evidence (default 20) and context-row budget (default 3). Values are not sampled through any method's index. Original missing-value parsing is preserved. The evaluator judges each unique (column,label) once, blind to method, with the same rubric across arms. It does not use optional metadata descriptions. Evidence limits can miss real mixed concepts; audit this manually.

```bash
mkdir -p experiments/pattern-sampling/evaluation
python scripts/evaluate_sampling.py prepare \
  --dataset /absolute/path/to/NYC-E/tables \
  --annotations B0=experiments/pattern-sampling/runs/NYC-E/B0/seed_42/all_annotations.pickle \
  --annotations B0_budget=experiments/pattern-sampling/runs/NYC-E/B0_budget/seed_42/all_annotations.pickle \
  --annotations R1_budget=experiments/pattern-sampling/runs/NYC-E/R1_budget/seed_42/all_annotations.pickle \
  --annotations S1_budget=experiments/pattern-sampling/runs/NYC-E/S1_budget/seed_42/all_annotations.pickle \
  --seed 42 --samples 20 --context-rows 3 \
  --bundle experiments/pattern-sampling/evaluation/NYC-E.json
```

Add `--annotations B_orig=/trusted/path/to/original/all_annotations.pickle` and the saved direct baseline if available. New predictions require a new bundle; never overwrite old evidence. JSON labels are deduplicated, empty/None labels excluded, unknown column IDs rejected. Only load trusted pickles.

Inspect call counts without paying, then explicitly execute a bounded batch:

```bash
python scripts/evaluate_sampling.py judge \
  --bundle experiments/pattern-sampling/evaluation/NYC-E.json \
  --judgments experiments/pattern-sampling/evaluation/NYC-E-judgments.jsonl
# Once funded, repeat with --execute --max-calls 100 (or an approved call cap).
```

Judge requests use `gpt-4.1-mini-2025-04-14`, temperature 0, SDK retries disabled. The cap includes failed calls and limits only that invocation; a call cap is not a dollar guarantee. Repeating resumes missing/unresolved labels. Cache keys include dataset hash, column ID, full evidence and label prompt, prompt version, model and temperature. Actual responses, usage and request duration are saved. Invalid/missing responses remain unresolved. Do not import the old column-only eval cache.

```bash
python scripts/evaluate_sampling.py report \
  --bundle experiments/pattern-sampling/evaluation/NYC-E.json \
  --judgments experiments/pattern-sampling/evaluation/NYC-E-judgments.jsonl \
  --output experiments/pattern-sampling/evaluation/NYC-E-report.json
```

Repeat on NYC-CG. Reports contain per-column predictions/judgments and all/numeric/textual counts, coverage, micro/macro label precision, hit rates over annotated and all eligible columns, distinct surface-normalized type counts, and unresolved judgment counts. Bounds coincide when judgments are complete. Empty precision denominators are null. Unannotated columns reduce coverage/all-column hits but do not enter precision. All-column hits are not semantic recall. Type counts are not synonym redundancy.

## Usage, runtime and analysis still owed after funded runs

```bash
python scripts/summarize_sampling_usage.py experiments/pattern-sampling/runs/NYC-E/S1_budget/seed_42
```

Successful CTD/CCTA response logs now include provider usage details (including cached tokens) and response latency. `phase_timings.jsonl` records clustering with warm embeddings, discovery, annotation and combine per attempt, including failures caught by Python. Hard process kills cannot record their last phase. Do not compare warm runs to baseline cold embedding time. Report all attempts and hardware; resumed stages may be cache hits.

Instrumentation does **not** observe internal SDK retries, failed provider calls or actual billing. Reconcile provider/exported usage and invoices before reporting total calls/cost; original baseline judge tokens were not logged. Apply dated execution-time prices, cached/reasoning charges if relevant, and separate CTD+CCTA production spend from evaluation. No invented USD estimate is supplied.

For the final report: compare each collection separately, add paired table-bootstrap intervals (2,000 resamples), repeat seeds if funded, and perform the step-2 human audits for synonyms/granularity, rare/same-pattern failures and judge agreement. These statistical/human audits are not automated here. Save actual failure evidence from per-column reports. Present common budget effects separately from S1 effects; do not claim a win from synthetic diagnostics. Combining variants and final integration remain subsequent work.
