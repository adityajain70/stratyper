#!/usr/bin/env python3
"""Summarize guarded requests or legacy successful responses; no guessed prices."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def summarize_ledger(path):
    reservations = {}
    outcomes = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row['event'] == 'reserved':
            reservations[row['request_id']] = row
        else:
            outcomes[row['request_id']] = row
    totals = defaultdict(lambda: dict(reserved_requests=0, returned_responses=0, failed_requests=0,
        unresolved_requests=0, missing_usage=0, input_tokens=0, output_tokens=0, cached_input_tokens=0))
    for identity, request in reservations.items():
        entry = totals[f'{request["phase"]}/{request["model"]}']
        entry['reserved_requests'] += 1
        outcome = outcomes.get(identity)
        if outcome is None:
            entry['unresolved_requests'] += 1
            continue
        if outcome['event'] == 'failed':
            entry['failed_requests'] += 1
            continue
        entry['returned_responses'] += 1
        usage = outcome.get('usage')
        if not usage:
            entry['missing_usage'] += 1
            continue
        entry['input_tokens'] += usage.get('prompt_tokens', 0)
        entry['output_tokens'] += usage.get('completion_tokens', 0)
        entry['cached_input_tokens'] += (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0)
    return {'source': 'guarded API ledger; successful-response logs excluded to avoid double counting',
            'by_phase_and_model': dict(totals), 'production_usd': None,
            'limitations': 'Failed/unresolved requests may be billable without recorded usage. Reconcile provider billing and execution-date prices. Judge is separate.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_directory')
    a = p.parse_args()
    directory = Path(a.run_directory)
    if not directory.is_dir():
        raise ValueError('Run directory does not exist')
    if (directory / 'api_requests.jsonl').exists():
        print(json.dumps(summarize_ledger(directory / 'api_requests.jsonl'), indent=2))
        return
    totals = defaultdict(lambda: dict(logged_responses=0, missing_usage=0, input_tokens=0,
                                    output_tokens=0, cached_input_tokens=0, response_seconds=0))
    for log in sorted(Path(a.run_directory).glob('logs*.jsonl')):
        for line in log.read_text().splitlines():
            row = json.loads(line)
            entry = totals[f'{log.name}/{row["model"]}']
            entry['logged_responses'] += 1
            usage = row.get('usage')
            if not usage:
                entry['missing_usage'] += 1
                continue
            entry['input_tokens'] += usage.get('prompt_tokens', 0)
            entry['output_tokens'] += usage.get('completion_tokens', 0)
            entry['cached_input_tokens'] += (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0)
            entry['response_seconds'] += row.get('latency_seconds', 0)
    print(json.dumps({'by_log_and_model': dict(totals), 'production_usd': None,
        'limitations': 'Successful responses only. SDK retries, failed requests and provider billing must be reconciled externally. Use execution-date prices. Judge is separate.'}, indent=2))


if __name__ == '__main__':
    main()
