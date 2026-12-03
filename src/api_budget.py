"""Persistent, fail-closed API-call admission for an experiment's single process."""
import json
import os
from pathlib import Path
import time


class BudgetExceeded(RuntimeError):
    pass


class ApiBudget:
    def __init__(self, ledger, max_calls, max_prompt_bytes=64000):
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
               for v in (max_calls, max_prompt_bytes)):
            raise ValueError('API limits must be positive')
        self.ledger = Path(ledger)
        self.max_calls = max_calls
        self.max_prompt_bytes = max_prompt_bytes
        self.phase = 'unassigned'
        self.used = 0
        if self.ledger.exists():
            # Refuse malformed/truncated ledgers rather than silently reset spend.
            for line in self.ledger.read_text().splitlines():
                entry = json.loads(line)
                if entry.get('event') not in ('reserved', 'failed', 'returned'):
                    raise ValueError('Unknown API ledger event; refusing to reset budget')
                request_id = entry.get('request_id')
                if entry['event'] == 'reserved':
                    if request_id != self.used + 1:
                        raise ValueError('Nonsequential API ledger reservations')
                    self.used += 1
                elif not isinstance(request_id, int) or not 1 <= request_id <= self.used:
                    raise ValueError('API ledger outcome lacks a matching reservation')

    def append(self, entry):
        with self.ledger.open('a') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def wrap(self, client, provider):
        # SDK retries would bypass admission and spend more than the call cap.
        client = client.with_options(max_retries=0)
        budget = self
        class Completions:
            def create(self, **kwargs):
                size = len(json.dumps(kwargs.get('messages', []), ensure_ascii=False).encode('utf-8'))
                if size > budget.max_prompt_bytes:
                    raise BudgetExceeded(f'Prompt is {size} bytes; cap is {budget.max_prompt_bytes}. No request sent.')
                if budget.used >= budget.max_calls:
                    raise BudgetExceeded(f'API call limit {budget.max_calls} reached. No request sent.')
                budget.used += 1
                request_id = budget.used
                # Reserve before transport so crashes/failures still count on resume.
                budget.append(dict(event='reserved', request_id=request_id, phase=budget.phase,
                                   provider=provider, model=kwargs.get('model'), prompt_bytes=size,
                                   max_calls=budget.max_calls, max_prompt_bytes=budget.max_prompt_bytes))
                start = time.perf_counter()
                try:
                    response = client.chat.completions.create(**kwargs)
                except BaseException as exc:
                    budget.append(dict(event='failed', request_id=request_id, error=type(exc).__name__,
                                       seconds=time.perf_counter() - start))
                    raise
                usage = getattr(response, 'usage', None)
                budget.append(dict(event='returned', request_id=request_id,
                                   seconds=time.perf_counter() - start,
                                   usage=usage.model_dump() if usage else None))
                return response
        class Chat:
            completions = Completions()
        class Wrapped:
            chat = Chat()
        return Wrapped()
