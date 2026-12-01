"""Dependency-free, budget-controlled discovery selectors (S1, version 1)."""
from collections import defaultdict
import hashlib
import random

SAMPLERS = ('baseline', 'controlled_length', 'controlled_random', 'pattern')


def character_pattern(value):
    """Unicode digits/cased letters map to 9/A/a; all other codepoints survive.

    No normalization, separator removal, or repeated-symbol collapsing. Uncased
    scripts, combining marks, whitespace and symbols remain literal.
    """
    return ''.join('9' if c.isdigit() else 'A' if c.isupper() else
                   'a' if c.islower() else c for c in value)


def select_values(values, k, rng, method='pattern'):
    """Select unique original strings, with deterministic ordering before RNG.

    Rank strata by distinct population descending, then signature as text
    (including length signatures). Exhaustively round-robin the top k strata.
    Typed values participate normally; callers must not append representatives.
    """
    if method not in SAMPLERS[1:]:
        raise ValueError(f'Unsupported controlled sampler: {method}')
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError('sample budget must be a nonnegative integer')
    population = set(values)
    if any(not isinstance(v, str) for v in population):
        raise TypeError('selector expects original strings')
    population = sorted(population)
    target = min(k, len(population))
    if not target:
        return []
    if method == 'controlled_random':
        return rng.sample(population, target)
    strata = defaultdict(list)
    for value in population:
        signature = str(len(value)) if method == 'controlled_length' else character_pattern(value)
        strata[signature].append(value)
    signatures = sorted(strata, key=lambda s: (-len(strata[s]), s))[:target]
    result = []
    while len(result) < target:
        for signature in signatures:
            members = strata[signature]
            if members:
                result.append(members.pop(rng.randrange(len(members))))
                if len(result) == target:
                    break
    return result


def sampling_rng(seed, column_ids):
    """A prompt-local RNG unaffected by retries or preceding sampling calls."""
    identity = repr((seed, sorted(tuple(c) for c in column_ids))).encode('utf-8')
    return random.Random(int.from_bytes(hashlib.sha256(identity).digest(), 'big'))


def discovery_values_to_text(dfs, columns, column_ids, method, k, seed):
    # Match the original pandas cleaning exactly: drop nulls, then stringify.
    values = [v for df, col in zip(dfs, columns)
              for v in df[col].dropna().astype(str)]
    return ' | '.join(select_values(values, k, sampling_rng(seed, column_ids), method))
