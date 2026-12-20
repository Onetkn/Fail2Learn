"""Replay a complete development log without running the model."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from alignment import parse
from credit import MODES, compute, grouped


def load(path):
    rows = []
    for i, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines()):
        r = json.loads(line)
        if 'response' in r and 'completion_ids' not in r:  # Original pilot
            r.update(prompt_id=r['pair'], group_id=r['pair'], draw_id=i % 4,
                     truth=r['trace'], decoded_text=r['response'], truncated=False)
        r.update(parse(r['decoded_text'], r['truth'], r['truncated']))
        rows.append(r)
    if not rows:
        raise ValueError('empty log')
    return rows


def rate(n, d):
    return n / d if d else None


def diagnose(rows, seed=42):
    groups = list(grouped(rows))
    wrong = [g for g in groups if not any(r['final'] for r in g)]
    ids = all('completion_ids' in r for r in rows)
    aligned = sum(all(r.get('aligned') for r in g) for g in groups) if ids else None
    reasons = Counter(r.get('alignment_error') or r['invalid_reason'] for r in rows
                      if r.get('alignment_error') or not r['valid'])
    errors = Counter(str(r['first_error'] or 'exact') for r in rows if r['valid'])
    report = dict(groups=len(groups), samples=len(rows), all_wrong=len(wrong),
                  valid=mean(int(r['valid']) for r in rows), final=mean(r['final'] for r in rows),
                  exact=mean(r['exact'] for r in rows), first_error=errors, reasons=reasons,
                  aligned_groups=aligned, aligned_rate=aligned / len(groups) if ids else None,
                  token_evidence=ids, modes={})
    for mode in MODES:
        step_count = 0
        for g in wrong:
            c = compute(g, mode, seed, steps_only=True)
            step_count += int(bool(c.steps.any() or c.scalar.any()))
        stats = dict(pre_alignment_active=step_count, pre_alignment_rate=rate(step_count, len(wrong)),
                     recovered=None, recovery_rate=None)
        if ids:
            nonzero = positions = active = recovered = 0
            scale = 0.
            branches = Counter()
            for g in groups:
                c = compute(g, mode, seed)
                branches[c.branch] += 1
                nz = sum(int(t.count_nonzero()) for t in c.tokens)
                nonzero += nz
                positions += sum(len(t) for t in c.tokens)
                scale += sum(t.abs().sum().item() for t in c.tokens)
                active += int(nz > 0)
                recovered += int(nz > 0 and not any(r['final'] for r in g))
            stats.update(recovered=recovered, recovery_rate=rate(recovered, len(wrong)),
                         added_group_rate=recovered / len(groups), active_groups=active,
                         nonzero=nonzero, tokens=positions, nonzero_rate=rate(nonzero, positions),
                         mean_abs_adv=rate(scale, positions), branches=branches)
        report['modes'][mode] = stats
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('log')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    print(json.dumps(diagnose(load(args.log), args.seed), indent=2))
