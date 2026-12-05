#!/usr/bin/env python3
"""Preflight by default. Explicit --run starts potentially paid CTD/CCTA."""
import argparse
import hashlib
import json
import importlib.metadata
import platform
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from discovery_sampling import SAMPLERS
from discovery_context import context_options


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(config):
    """Hash every CSV and all algorithm settings; shared embedding bytes too."""
    tables = sorted(Path(config['dataset_path']).glob('*.csv'))
    if not tables:
        raise ValueError('No CSV tables found')
    inputs = {p.name: digest(p) for p in tables}
    cache_dir = Path(config['embedding_path'])
    caches = {}
    for kind in ('name', 'value', 'num_value'):
        filename = f'column_{kind}_embeddings_{config["models"]["embedding_model"]}.pickle'.replace('/', '_')
        p = cache_dir / filename
        if not p.is_file():
            raise ValueError(f'Missing saved embedding cache: {p}; refusing recomputation')
        caches[filename] = digest(p)
    versions = {}
    for package in ('pandas', 'numpy', 'sentence-transformers', 'torch', 'openai', 'PyYAML'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {'config': json.loads(json.dumps(config)), 'dataset_files': inputs, 'embedding_files': caches,
            'runtime': {'python': platform.python_version(), 'packages': versions},
            'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'source_files': {str(p.relative_to(ROOT)): digest(p) for p in
                             sorted((ROOT / 'src').glob('*.py')) + [Path(__file__)]},
            'runner_version': 1}


def validate_cache_columns(config):
    """Only load trusted teammate caches. Check exact file/column alignment."""
    import pandas as pd
    from constants import NAN_VALUES
    names, values, numbers = [pickle.loads((Path(config['embedding_path']) /
        f'column_{kind}_embeddings_{config["models"]["embedding_model"]}.pickle'.replace('/', '_')).read_bytes())
        for kind in ('name', 'value', 'num_value')]
    expected = {}
    for p in sorted(Path(config['dataset_path']).glob('*.csv')):
        df = pd.read_csv(p, na_values=NAN_VALUES)
        expected[p.name] = set(df.columns)
        if set(names.get(p.name, {})) != set(df.columns):
            raise ValueError(f'Name cache columns differ from CSV: {p.name}')
        if set(values.get(p.name, {})) | set(numbers.get(p.name, {})) != set(df.columns):
            raise ValueError(f'Value cache columns differ from CSV: {p.name}')
        for col in df:
            # Feature extraction uses select_dtypes(number), which excludes booleans.
            cache = numbers if col in df.select_dtypes(include=['number']).columns else values
            if col not in cache.get(p.name, {}):
                raise ValueError(f'Numeric/text cache routing mismatch: {p.name}/{col}')
    if set(names) != set(expected) or (set(values) | set(numbers)) - set(expected):
        raise ValueError('Cached table names differ from input collection')
    return sum(map(len, expected.values()))


def reserve_run(out, identity):
    """Resume exactly the same experiment; never adopt old annotation caches."""
    manifest = out / 'run_manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError('Run fingerprint differs; choose a fresh results_path')
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError('Nonempty results directory without matching manifest')
        out.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(identity, indent=2, sort_keys=True) + '\n')


def main():
    import yaml
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--sampler', choices=SAMPLERS, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--results-path', required=True)
    p.add_argument('--run', action='store_true')
    p.add_argument('--row-context', choices=('off', 'representative'), default='off')
    p.add_argument('--context-rows', type=int, default=3, help='Total extra CTD rows per prompt, across all tables')
    p.add_argument('--context-columns', type=int, default=4, help='Columns per context row, including its target')
    p.add_argument('--context-cell-chars', type=int, default=80)
    p.add_argument('--context-max-bytes', type=int, default=1600, help='Entire added UTF-8 section, including headers/JSON')
    p.add_argument('--pilot-clusters', type=int, help='Only discover types on N fixed initial seed clusters; no cascading/CCTA')
    p.add_argument('--max-api-calls', type=int, help='Persistent total CTD+CCTA request cap; required to run C1')
    p.add_argument('--max-prompt-bytes', type=int, default=64000, help='Reject oversized requests before transport when call guard enabled')
    a = p.parse_args()
    if os.environ.get('PYTHONHASHSEED') != str(a.seed):
        raise SystemExit(f'Set PYTHONHASHSEED={a.seed} before starting Python')
    row_options = context_options(dict(mode=a.row_context, rows=a.context_rows, columns=a.context_columns,
                                       cell_chars=a.context_cell_chars, max_bytes=a.context_max_bytes))
    if (a.max_api_calls is not None and a.max_api_calls <= 0) or a.max_prompt_bytes <= 0:
        raise ValueError('API limits must be positive')
    if a.pilot_clusters is not None and a.pilot_clusters <= 0:
        raise ValueError('pilot-clusters must be positive')
    if a.run and (a.row_context != 'off' or a.pilot_clusters is not None) and a.max_api_calls is None:
        raise ValueError('C1 execution requires an explicit --max-api-calls cap')
    config = yaml.safe_load(Path(a.config).read_text())
    config.update(discovery_sampler=a.sampler, random_seed=a.seed,
                  results_path=str(Path(a.results_path).resolve()))
    if a.row_context != 'off':
        config['discovery_row_context'] = row_options
    elif config.get('discovery_row_context'):
        # CLI is authoritative: --row-context off means the paired control.
        config.pop('discovery_row_context')
    config.pop('pilot_clusters', None)
    config.pop('api_guard', None)
    if a.pilot_clusters is not None:
        config['pilot_clusters'] = a.pilot_clusters
    if a.max_api_calls is not None:
        # Call admission changes operational limits, not prompts or decoding.
        # Raising this cumulative ceiling may resume the SAME scientific run.
        config['api_guard'] = dict(max_prompt_bytes=a.max_prompt_bytes)
    if config['sampling_type'] != 'length' or config.get('ccta_refinement', False):
        raise ValueError('Discovery ablations require baseline length and refinement disabled')
    if config['number_of_samples_ctd'] < 0:
        raise ValueError('Negative CTD sample budget')
    identity = fingerprint(config)
    identity['eligible_columns'] = validate_cache_columns(config)
    # Verify distributed caches against their published per-file hashes.
    published = json.loads((ROOT / 'experiments/nyc-openai-2026-11-22/embedding-manifest.json').read_text())
    collection = Path(a.config).name.split('-stratyper')[0]
    expected = {Path(row['path']).name: row['sha256'] for row in published['files']
                if row['path'].startswith(collection + '/')}
    if not expected or identity['embedding_files'] != expected:
        raise ValueError('Caches differ from published collection hashes; use the original config template name')
    print(json.dumps({'sampler': a.sampler, 'eligible_columns': identity['eligible_columns'],
                      'fingerprint': hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                      'paid_execution': a.run, 'row_context': row_options,
                      'max_api_calls': a.max_api_calls, 'pilot_clusters': a.pilot_clusters}, indent=2))
    if not a.run:
        return
    out = Path(config['results_path'])
    reserve_run(out, identity)
    random.seed(a.seed)
    import numpy as np
    np.random.seed(a.seed)
    import torch
    torch.manual_seed(a.seed)
    from stratyper import Stratyper
    api_budget = None
    if a.max_api_calls is not None:
        from api_budget import ApiBudget
        import llm_inference
        api_budget = ApiBudget(out / 'api_requests.jsonl', a.max_api_calls, a.max_prompt_bytes)
        original_get_client = llm_inference.get_client
        llm_inference.get_client = lambda provider: api_budget.wrap(original_get_client(provider), provider)
    s = Stratyper(dataset_path=config['dataset_path'], respath=str(out),
        metadata_path=config.get('metadata_path'), other_annotations_paths=None,
        thresholds={k: config[k] for k in ('name_clusters', 'value_clusters')},
        number_of_samples_ctd=config['number_of_samples_ctd'],
        number_of_samples_ccta=config['number_of_samples_ccta'],
        number_of_rows_ccta=config['number_of_rows_ccta'],
        number_of_rows_judge=config['number_of_samples_judge'],
        min_cluster_size=config['min_cluster_size'], sampling_type=config['sampling_type'],
        providers=config['providers'], models=config['models'], temperatures=config['temperatures'],
        context=config['context'], ccta_refinement=False,
        discovery_sampler=a.sampler, discovery_seed=a.seed, discovery_row_context=row_options)
    scope = 'pilot_seed_clusters' if a.pilot_clusters is not None else 'full_collection'
    def save_status(state, complete=False, phase=None):
        (out / 'run_status.json').write_text(json.dumps(dict(state=state, complete=complete,
                                                           scope=scope, phase=phase)) + '\n')

    def pilot_discovery():
        from llm_inference import retrieve_seed_types
        first = (config['name_clusters'][0], config['value_clusters'][0])
        clusters = sorted([sorted(c) for c in s.clusters_combined[first]])
        random.Random(a.seed).shuffle(clusters)
        clusters = clusters[:a.pilot_clusters]
        if not clusters:
            raise ValueError('No initial seed clusters available for pilot')
        (out / 'pilot_clusters.json').write_text(json.dumps(clusters, indent=2) + '\n')
        result = retrieve_seed_types(config['dataset_path'], str(out / 'logs_ctd.jsonl'), clusters,
            api_ctd=config['providers']['ctd'], model_ctd=config['models']['ctd'],
            num_samples=config['number_of_samples_ctd'], context=config['context'],
            temperature=config['temperatures']['ctd'], sampling=config['sampling_type'],
            discovery_sampler=a.sampler, discovery_seed=a.seed, row_context=row_options)
        with (out / 'pilot_annotations.pickle').open('wb') as f:
            pickle.dump(result[3], f)
        (out / 'pilot_summary.json').write_text(json.dumps(dict(clusters=len(clusters),
            input_tokens=result[-2], output_tokens=result[-1],
            note='Pilot CTD only. No production all_annotations or main type inventory.')) + '\n')

    save_status('running')
    times = {}
    operations = [('cluster_warm_cache', lambda: s.compute_clusters(config['embedding_path'], recompute=False))]
    if a.pilot_clusters is not None:
        operations.append(('pilot_discovery', pilot_discovery))
    else:
        operations.extend([('discovery', s.column_type_discovery), ('annotation', s.closed_cta),
                           ('combine', s.combine_annotations)])
    for phase, operation in operations:
        if api_budget is not None:
            api_budget.phase = phase
        start = time.perf_counter()
        status = 'completed'
        try:
            operation()
        except BaseException:
            status = 'interrupted_or_failed'
            save_status(status, phase=phase)
            raise
        finally:
            times[phase] = time.perf_counter() - start
            with (out / 'phase_timings.jsonl').open('a') as f:
                f.write(json.dumps({'phase': phase, 'seconds': times[phase], 'status': status,
                                    'note': 'per attempt; resumed stages may be cache hits'}) + '\n')
    if a.pilot_clusters is None:
        s.get_token_usage(include_ccta=True)
        s.get_coverage()
    save_status('completed', complete=True)


if __name__ == '__main__':
    main()
