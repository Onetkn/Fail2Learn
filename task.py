"""Synthetic code execution. Only data from the bounded generator defines labels."""
import json
import random
from statistics import mean

G = 4
MODEL = 'Qwen/Qwen2.5-Coder-7B-Instruct'
MODES = ('binary', 'fallback', 'dense')


def make_data():
    rng = random.Random(20261220)
    seen, data = set(), {}
    for split, size in [('train', 2048), ('dev', 64), ('test', 256), ('long', 128)]:
        rows = data[split] = []
        for i in range(size):
            while True:
                n = rng.choice([7, 8] if split == 'long' else [3, 4, 5])
                values = rng.sample(range(1, 10), n)
                cutoff = rng.choice(values[:-1])
                initial = rng.randrange(10)
                plus = rng.choice([True, False])
                key = tuple(values), cutoff, initial, plus
                if key not in seen:
                    seen.add(key)
                    break
            sign1, sign2 = ('+', '-') if plus else ('-', '+')
            for le in ([False, True] if split in ('test', 'long') else [rng.choice([False, True])]):
                op = '<=' if le else '<'
                code = (f's = {initial}\nfor x in {values}:\n    if x {op} {cutoff}:\n'
                        f'        s {sign1}= x\n    else:\n        s {sign2}= x\n    print(s)')
                s, trace = initial, []
                for x in values:
                    match = x < cutoff or (le and x == cutoff)
                    s += x if match == plus else -x
                    trace.append(s)
                prompt = (f'Simulate this Python program. Return all {n} printed integers in order '
                          'as a single JSON array, including the last one. No markdown or explanation.\n'
                          'Example format for three outputs: [2, -1, 4]\n\n' + code)
                rows.append(dict(pair=f'{split}-{i}', op=op, code=code, question=prompt, trace=trace))
    return data


def score(text, truth):
    """Invalid responses always get zero. Do not run any model-generated code."""
    try:
        arr = json.loads(text) if len(text) < 512 else None
    except (ValueError, RecursionError):
        arr = None
    ok = isinstance(arr, list) and len(arr) == len(truth) and all(type(x) is int for x in arr)
    if not ok:
        return dict(valid=0, final=0, partial=0., exact=0)
    matches = [int(x == y) for x, y in zip(arr, truth)]
    return dict(valid=1, final=matches[-1], partial=mean(matches[:-1]), exact=int(all(matches)))


def rewards(group, mode):
    final = [s['final'] for s in group]
    if mode == 'binary' or (mode == 'fallback' and any(final)):
        return final
    if mode == 'fallback':
        return [s['partial'] for s in group]
    if mode == 'dense':
        return [0.75*s['final'] + 0.25*s['partial'] for s in group]
    raise ValueError(mode)


def summarize(groups):
    wrong = [g for g in groups if not any(s['final'] for s in g)]
    rescued = [g for g in wrong if len(set(rewards(g, 'fallback'))) > 1]
    return dict(groups=len(groups), valid=mean(s['valid'] for g in groups for s in g),
                sampled_accuracy=mean(s['final'] for g in groups for s in g),
                all_wrong=len(wrong), recovered=len(rescued),
                recovered_all_valid=sum(all(s['valid'] for s in g) for g in rescued),
                **{'active_'+m: mean(len(set(rewards(g, m))) > 1 for g in groups) for m in MODES})


def evaluate(rows):
    pairs = {}
    for row in rows:
        pairs.setdefault(row['pair'], {})[row['op']] = row['final']
    assert all(set(m) == {'<', '<='} for m in pairs.values())
    return dict(n=len(rows), **{k: mean(r[k] for r in rows) for k in ['valid','final','partial','exact']},
                pair_acc=mean(min(m.values()) for m in pairs.values()))


if __name__ == '__main__':
    data = make_data()
    print({k:len(v) for k,v in data.items()})
    for row in data['test'][:2]:
        print(row['code'], row['trace'], sep='\n')
    texts = ['[1,2,0]', '[1,8,0]', '[7,8,0]', '[1,2,4]']
    group = [score(t, [1,2,3]) for t in texts]
    print('Illustrative only:', {m: rewards(group, m) for m in MODES})
