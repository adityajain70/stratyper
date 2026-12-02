#!/usr/bin/env python3
"""Summarize logged successful CTD/CCTA responses; no guessed dollar prices."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_directory')
    a = p.parse_args()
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
