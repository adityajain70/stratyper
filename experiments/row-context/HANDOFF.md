# Modification 2 / C1: partner runbook

C1 adds bounded sample rows to Stage-1 column type discovery (CTD), including discovery in later cascade iterations. It is an **independent ablation**, not the combination with Modification 1's pattern sampler. Baseline value sampling, embeddings, clustering, candidate retrieval, numeric/multi-type policies, CCTA and judge evidence stay fixed. No NYC quality improvement or paid experimental result is claimed in this PR.

This branch starts from `d49a7f8`, the merge of Modification 1 (PR #2). Finish any in-progress Modification 1 run in its frozen checkout/environment **before merging this PR**: run fingerprints include commit/source hashes, so upgrading midway intentionally prevents resuming those runs with changed code. Existing output directories and caches must not be overwritten. The original local workspace's uncommitted files were preserved in a separate checkout.

## Implemented design

- `--row-context off` is the default. Existing S1 commands/default prompts remain compatible; no RNG calls or prompt text are added when off.
- `--row-context representative` appends one JSON evidence section to each CTD prompt. Each row records the exact table filename, zero-based physical row position, target column, and actual cells from that same row. Sibling columns are explicitly context, not annotation targets. There are no invented joins across tables.
- Defaults: **3 rows total per prompt across all tables**, **4 columns per row including one target**, **80 characters per nonnull cell**, and **1600 UTF-8 bytes for the entire added section**, including instructions, filenames, headers and JSON. The byte cap is exact; it is not a token-count estimate or dollar cap. Smaller `--context-rows 2` is available for a pre-registered pilot sensitivity.
- Group duplicate table references, shuffle sorted table/target identities with a local seeded RNG, and rotate tables and target columns. For each target, prefer rows with a nonnull target and more populated selected cells; ties use original row position. Siblings are nearest columns by physical position, with left-first ties. A physical row is included at most once per table. This is a deterministic completeness heuristic, **not** a claim that the rows represent every semantic concept or minority format.
- Cell truncation uses `…`; nulls are JSON null. Identifiers and headers are preserved exactly. Rows that cannot fit are omitted rather than clipping JSON/identities or expanding the budget. Fewer than three rows, or an empty section, are possible for sparse/empty data or long headers. For large clusters the budget may omit tables or target columns. CTD logs record settings, actual rows, represented tables, byte count, truncation and budget omissions for auditing.
- The primary C1 setting uses **`--sampler baseline`**, preserving original length sampling. `--sampler pattern` plus rows is a later S1+C1 combination, not the standalone Modification 2 experiment.

## Comparison matrix and reusing earlier work

| Arm | Sampler | Row context | Purpose |
| --- | --- | --- | --- |
| B0 / C1_B0 | baseline | off | C1's causal reference |
| C1 | baseline | representative | standalone Modification 2 |
| S1_budget | pattern | off | earlier Modification 1, compare to B0_budget as documented there |
| S1+C1 | pattern | representative | later integration only |

If the partner completed S1's **B0** (not B0_budget), reuse its predictions as the C1 reference after checking identical CSVs/parsing, embedding bytes, thresholds, models/temperatures, seed, value budget and header context. This patch's rows-off regression tests verify unchanged prompt content, including with the legacy sampler. Record the different code revisions and operational retry controls. Re-score predictions under the same shared evaluator; do not compare new scores directly with the original subset-only result CSV. If B0 is missing or settings differ, run a fresh C1_B0 with rows off; **do not rerun an equivalent baseline merely to create another directory**. Inference is nondeterministic, so a single run is not a multi-seed conclusion.

The original B_orig predictions and direct baseline are in the teammate's private storage, not in the published cache ZIP. Published embeddings contain no annotations. Only embeddings can be freely shared between experiment directories; never seed C1 with another arm's type inventories, index or annotations. Downstream CCTA inputs may change as a consequence of C1 discoveries; its algorithm/prompt remains unchanged.

## Setup and no-cost checks

Use the Modification 1 environment and original local config copies named `NYC-E-stratyper.yaml` / `NYC-CG-stratyper.yaml`. All original paths/models/settings remain applicable. Keep `models.embedding_model: ./model` and the exact three cache filenames per collection. The runner verifies all published file hashes and CSV/cache alignment and refuses missing caches rather than recomputing them. Full pipeline imports still require the production dependencies (including CPU torch/SentenceTransformer); no GPU is needed.

Offline tests, previews and preflight need only the existing lightweight environment:

```bash
python3.11 -m venv .venv-sampling
source .venv-sampling/bin/activate
pip install -r requirements-sampling-test.txt
python -m pytest -q tests
python scripts/preview_row_context.py \
  --config experiments/pattern-sampling/local-config/NYC-E-stratyper.yaml --limit 30
```

Repeat previews for NYC-CG. The default preview chooses seeded table/column pairs, **not actual discovery clusters**. To inspect real initial pilot clusters, pass `--clusters /absolute/path/to/pilot_clusters.json`. `--output /tmp/context-preview.json` saves raw evidence locally with exclusive creation; avoid committing values/prompts. This tool never imports a model/SDK or contacts a provider.

Preflight makes no API calls and writes no run directory:

```bash
PYTHONHASHSEED=42 python scripts/run_sampling_experiment.py \
  --config experiments/pattern-sampling/local-config/NYC-E-stratyper.yaml \
  --sampler baseline --row-context representative --seed 42 \
  --results-path experiments/row-context/runs/NYC-E/C1/seed_42
```

Repeat for NYC-CG. Default sizing settings can be made explicit with `--context-rows 3 --context-columns 4 --context-cell-chars 80 --context-max-bytes 1600`. Freeze them after the pilot, before inspecting final judged results. Changing scientific settings/source/input/environment requires a fresh output directory.

## Cost guard and funded pilot

No live calls were made during implementation. `--run` starts paid execution. **Through this runner, C1 and pilot execution require an explicit positive `--max-api-calls`.** This is a cumulative limit on application-level API requests across **both CTD and CCTA**, including malformed-response retries, empty-choice retries and failed requests. The guard disables SDK automatic retries and reserves each call in `api_requests.jsonl` before transport. Reservations survive restarts; a process interruption may consume a reservation even if the provider never received the request. Only one process may use a run directory at a time.

With the guard enabled, requests whose entire serialized message list exceeds `--max-prompt-bytes` (default 64000 UTF-8 bytes) are rejected before transport. This guard applies to production CTD and CCTA, independently of the smaller added-context cap. It never trims existing baseline samples/prompts or changes models, decoding parameters or output limits. A prompt/call limit stops the run with an error and `run_status.json` marks it incomplete; it does not silently skip a column or produce a complete-run comparison. No new maximum output length is imposed, so **these limits are not a guaranteed dollar cap**: set a provider-side spending limit too, and use actual usage and execution-date prices. Judge calls have their own separate cap in the shared evaluator.

Start with a small, funded pilot on **the same fixed initial clusters in both arms**. `--pilot-clusters 3` picks at most three clusters from the tightest threshold, using a seeded shuffle of sorted cluster identities. It runs CTD only, with no cascading/CCTA and no shared production inventory. The following is an example **request cap, not spending authorization**:

```bash
PYTHONHASHSEED=42 python scripts/run_sampling_experiment.py \
  --config experiments/pattern-sampling/local-config/NYC-E-stratyper.yaml \
  --sampler baseline --row-context representative --seed 42 \
  --pilot-clusters 3 --max-api-calls 6 \
  --results-path experiments/row-context/runs/NYC-E/pilot_C1/seed_42 --run
```

Repeat with `--row-context off` and `pilot_B0`, then for NYC-CG. Each run saves `pilot_clusters.json`, `pilot_annotations.pickle`, `pilot_summary.json`, prompt/usage logs, phase timings and the request ledger. Pilots do **not** create production `all_annotations.pickle`; `run_status.json` identifies their scope as `pilot_seed_clusters`. Audit the rows and actual input/output token usage to estimate the main budget. Do not copy pilot discoveries into main runs or call pilot results full-collection findings. This implementation does not create a table-holdout study.

## Main runs after funding approval

Switch back to the complete production environment with `OPENAI_API_KEY` set. Set `APPROVED_CALL_CAP` to a positive integer agreed with the partner after the pilot; do not copy an arbitrarily large allowance. It includes CTD plus CCTA and applies to that one run directory:

```bash
PYTHONHASHSEED=42 python scripts/run_sampling_experiment.py \
  --config experiments/pattern-sampling/local-config/NYC-E-stratyper.yaml \
  --sampler baseline --row-context representative --seed 42 \
  --max-api-calls "$APPROVED_CALL_CAP" \
  --results-path experiments/row-context/runs/NYC-E/C1/seed_42 --run
```

Repeat for NYC-CG. If an equivalent B0 is unavailable, use the same command with `--row-context off` and a fresh `C1_B0/seed_42` result path. Keep the same prompt-size guard/environment. No `--pilot-clusters` in main runs. Check `run_status.json` has `scope: full_collection`, `complete: true`, and `all_annotations.pickle` exists before evaluating.

If a cap is hit, investigate logs before raising it. A newly approved `--max-api-calls` is a **new cumulative ceiling**, not an additional allowance; raising that operational ceiling is permitted with the same fingerprint. Changing the prompt-size guard or context settings requires fresh results. The original pipeline checkpoints at stage boundaries: restarting incomplete CTD can repeat previously paid calls. A cap is a brake, not a fine-grained scheduler; repeated small increases during CTD can waste money. Complete stages are reusable in the same frozen run. Retain every attempt's ledger and timings. Hard kills may leave status as running, which is still incomplete.

## Shared evaluation and reporting

Use `scripts/evaluate_sampling.py` from Modification 1 unchanged. Create a **new immutable bundle per collection** containing B0 and C1 predictions (and optionally the completed S1 arms), with the same dataset, seed 42, evidence samples 20, context rows 3, judge model and rubric. **The judge's evidence does not expand for C1.** The judge must remain blind to methods and assess the union of predicted column/label pairs with the same evidence for every method.

```bash
mkdir -p experiments/row-context/evaluation
python scripts/evaluate_sampling.py prepare \
  --dataset /absolute/path/to/NYC-E/tables \
  --annotations B0=/absolute/path/to/completed/B0/all_annotations.pickle \
  --annotations C1=experiments/row-context/runs/NYC-E/C1/seed_42/all_annotations.pickle \
  --seed 42 --samples 20 --context-rows 3 \
  --bundle experiments/row-context/evaluation/NYC-E.json
python scripts/evaluate_sampling.py judge \
  --bundle experiments/row-context/evaluation/NYC-E.json \
  --judgments experiments/row-context/evaluation/NYC-E-judgments.jsonl
```

The last command counts pending calls without paying. Once funded, append `--execute --max-calls <approved_batch_size>`. You may **copy** the compatible S1 shared-evaluator JSONL cache into this new judgments path first to reuse identical evidence/label judgments and pay only for new pairs; cache keys validate dataset, evidence, label, prompt version, model and decoding. Preserve the old file. Never import the original column-only `eval_dict.pickle` cache. Malformed/missing judgments stay unresolved.

```bash
python scripts/evaluate_sampling.py report \
  --bundle experiments/row-context/evaluation/NYC-E.json \
  --judgments experiments/row-context/evaluation/NYC-E-judgments.jsonl \
  --output experiments/row-context/evaluation/NYC-E-report.json
python scripts/summarize_sampling_usage.py experiments/row-context/runs/NYC-E/C1/seed_42
```

Repeat for NYC-CG. Report correctness, nonempty coverage, all-column hit rate, type counts, CTD/CCTA usage and warm-cache production time separately by collection. `api_requests.jsonl` adds request reservations, failures and provider usage to the existing successful-response logs; reconcile actual provider billing before claiming USD. The usage summarizer automatically prefers the guarded ledger when present, avoiding double counting the successful-response logs. It reports failed and unresolved reservations separately; do not sum usage from both sources. Production and judging costs remain separate. Audit sibling-concept leakage, missed rare concepts, sparse context, omissions from large clusters, changed numeric-code interpretation and synonym redundancy. Human audits/bootstrap intervals remain later analysis, as documented for S1. Combination experiments follow only after independent effects are measured.

## Local validation

`validation.json` records the offline checks and CPU versions. Full input/cache preflight passed for NYC-E (373 tables / 3409 columns) and NYC-CG (331 / 3071), with all six published hashes verified and zero embedding recomputations. Seeded 30-table previews per collection test sizing only. Tests cover rows-off prompt equivalence, multi-table/multi-target selection, nulls, Unicode, truncation, strict byte/row/column limits, initial/cascade routing, cache guards, pilot isolation, fail-before-transport caps and persistent failure accounting. Full live dependency/model import, paid CTD/CCTA/judging and effectiveness evaluation remain for the partner environment.
