"""Pair-level bootstrap of B minus A, in percentage points."""
import json
import random
import sys
from pathlib import Path
from statistics import mean
from task import evaluate, score


def read(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        key = (row['pair'],row['op'])
        assert key not in result
        result[key] = {**row, **score(row['response'],row['trace'])}
    return result


def compare(a, b, rounds=2000):
    assert a.keys() == b.keys() and a
    assert all((a[k]['prompt'],a[k]['trace']) == (b[k]['prompt'],b[k]['trace']) for k in a)
    pairs = sorted({k[0] for k in a})
    by_pair = [[evaluate([arm[p,'<'], arm[p,'<=']]) for arm in (a,b)] for p in pairs]
    for m in ['valid', 'final', 'exact', 'pair_acc']:
        d = [100*(y[m]-x[m]) for x,y in by_pair]
        rng = random.Random(2026)
        samples = sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(rounds))
        print(f'{m:10s} {mean(d):+6.2f} pp   95% CI [{samples[int(.025*rounds)]:+.2f}, '
              f'{samples[int(.975*rounds)-1]:+.2f}]')


if __name__ == '__main__':
    for split in ('test','long'):
        print(split, 'second minus first')
        compare(*(read(Path(d)/f'{split}.jsonl') for d in sys.argv[1:3]))
