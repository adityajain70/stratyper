#!/usr/bin/env python3
"""Synthetic concept exposure, not semantic annotation accuracy."""
import argparse
import csv
from pathlib import Path
import random
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from discovery_sampling import select_values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, default=200)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if a.seeds < 100:
        raise ValueError('Use at least 100 seeds')
    rows = []
    for case in ('different_pattern', 'same_pattern'):
        for share in (0.01, 0.05, 0.20):
            minority = int(1000 * share)
            # Exactly 1000 distinct equal-length values; no row-frequency weighting.
            concepts = {f'A{i:05d}': 0 for i in range(1000 - minority)}
            concepts.update({f'{"B" if case == "same_pattern" else "b"}{i:05d}': 1
                             for i in range(minority)})
            for k in (5, 10, 20):
                for method in ('controlled_length', 'controlled_random', 'pattern'):
                    fractions = [len({concepts[v] for v in select_values(concepts, k, random.Random(seed), method)}) / 2
                                 for seed in range(a.seeds)]
                    rows.append(dict(case=case, minority_unique_share=share, budget=k, sampler=method,
                                     seeds=a.seeds, probability_all_concepts=sum(f == 1 for f in fractions) / len(fractions),
                                     mean_concept_fraction=sum(fractions) / len(fractions)))
    with open(a.output, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
