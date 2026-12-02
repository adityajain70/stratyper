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
    a = p.parse_args()
    if os.environ.get('PYTHONHASHSEED') != str(a.seed):
        raise SystemExit(f'Set PYTHONHASHSEED={a.seed} before starting Python')
    config = yaml.safe_load(Path(a.config).read_text())
    config.update(discovery_sampler=a.sampler, random_seed=a.seed,
                  results_path=str(Path(a.results_path).resolve()))
    if config['sampling_type'] != 'length' or config.get('ccta_refinement', False):
        raise ValueError('Main S1 matrix requires baseline length and refinement disabled')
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
                      'paid_execution': a.run}, indent=2))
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
        discovery_sampler=a.sampler, discovery_seed=a.seed)
    times = {}
    for phase, operation in (
        ('cluster_warm_cache', lambda: s.compute_clusters(config['embedding_path'], recompute=False)),
        ('discovery', s.column_type_discovery), ('annotation', s.closed_cta),
        ('combine', s.combine_annotations)):
        start = time.perf_counter()
        status = 'completed'
        try:
            operation()
        except BaseException:
            status = 'interrupted_or_failed'
            raise
        finally:
            times[phase] = time.perf_counter() - start
            with (out / 'phase_timings.jsonl').open('a') as f:
                f.write(json.dumps({'phase': phase, 'seconds': times[phase], 'status': status,
                                    'note': 'per attempt; resumed stages may be cache hits'}) + '\n')
    s.get_token_usage(include_ccta=True)
    s.get_coverage()


if __name__ == '__main__':
    main()
