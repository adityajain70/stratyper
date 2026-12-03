#!/usr/bin/env python3
"""Offline row-context sizing; no models, embeddings, SDK imports or API calls."""
import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from discovery_context import build_row_context


def main():
    import pandas as pd
    import yaml
    from constants import NAN_VALUES
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--clusters', help='Optional JSON list of real clusters, each a list of [filename,column] pairs')
    p.add_argument('--limit', type=int, default=30)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--context-rows', type=int, default=3)
    p.add_argument('--context-columns', type=int, default=4)
    p.add_argument('--context-cell-chars', type=int, default=80)
    p.add_argument('--context-max-bytes', type=int, default=1600)
    p.add_argument('--output', help='Write local audit evidence; may contain table values. Otherwise print sizing only.')
    a = p.parse_args()
    if a.limit <= 0:
        raise ValueError('limit must be positive')
    config = yaml.safe_load(Path(a.config).read_text())
    data = Path(config['dataset_path']).resolve()
    rng = random.Random(a.seed)
    if a.clusters:
        clusters = json.loads(Path(a.clusters).read_text())[:a.limit]
        source = 'saved real clusters'
    else:
        paths = sorted(data.glob('*.csv'))
        rng.shuffle(paths)
        clusters = []
        for path in paths[:a.limit]:
            columns = pd.read_csv(path, nrows=0).columns.tolist()
            if columns:
                clusters.append([[path.name, rng.choice(columns)]])
        source = 'seeded table/column previews, not actual discovery clusters'
    audits = []
    for cluster in clusters:
        cache = {}
        for filename, col in cluster:
            path = (data / filename).resolve()
            if path.parent != data or path.suffix != '.csv':
                raise ValueError('Cluster filename must identify a CSV in dataset_path')
            if filename not in cache:
                cache[filename] = pd.read_csv(path, na_values=NAN_VALUES)
        _, audit = build_row_context([cache[f] for f,c in cluster], [c for f,c in cluster], cluster,
            dict(mode='representative', rows=a.context_rows, columns=a.context_columns,
                 cell_chars=a.context_cell_chars, max_bytes=a.context_max_bytes), a.seed)
        audits.append(audit)
    summary = {'source': source, 'prompts': len(audits), 'seed': a.seed,
               'max_added_bytes': max((r['bytes'] for r in audits), default=0),
               'mean_added_bytes': sum(r['bytes'] for r in audits)/len(audits) if audits else None,
               'rows_rendered': sum(len(r['rows']) for r in audits),
               'prompts_without_context': sum(not r['rows'] for r in audits),
               'candidates_omitted_for_budget': sum(r['omitted_for_budget'] for r in audits),
               'truncated_cells': sum(r['truncated_cells'] for r in audits),
               'paid_calls': 0}
    print(json.dumps(summary, indent=2))
    if a.output:
        with Path(a.output).open('x') as f:
            json.dump({'summary': summary, 'audits': audits}, f, indent=2, ensure_ascii=False)
            f.write('\n')


if __name__ == '__main__':
    main()
