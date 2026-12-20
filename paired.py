"""Compare frozen greedy evaluations by program pair. No model execution."""
import argparse
import json
import random
from pathlib import Path
from statistics import mean

from alignment import parse
from task import evaluate


def read_eval(folder):
    meta = json.loads((folder/'args.json').read_text(encoding='utf-8'))
    split = meta['dataset']
    if (meta['action'] != 'eval' or split not in ('test', 'long') or
            meta['generation']['do_sample']):
        raise ValueError('expected held-out greedy evaluation')
    result = {}
    for line in (folder/f'{split}.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        key = (row['pair_id'], row['op'])
        if (key in result or row['model_version'] != meta['model_version'] or
                not key[0] or row['draw_id'] != 0):
            raise ValueError('duplicate or inconsistent evaluation record')
        metrics = parse(row['decoded_text'], row['truth'], row['truncated'])
        result[key] = dict(row, pair=key[0], **metrics)
    if len(result) != meta['size']:
        raise ValueError('incomplete evaluation')
    return meta, result


def compare(a, b, rounds=2000):
    ma, ra = a
    mb, rb = b
    for field in ('model_version', 'dataset', 'dataset_hash', 'generation', 'dtype', 'attention'):
        if ma[field] != mb[field]:
            raise ValueError('mismatched ' + field)
    if not ra or ra.keys() != rb.keys():
        raise ValueError('mismatched prompts')
    for k in ra:
        if any(ra[k][x] != rb[k][x] for x in ('prompt_ids', 'truth', 'prompt_id')):
            raise ValueError('mismatched tasks')
    pairs = sorted({p for p, op in ra})
    if {(p, op) for p in pairs for op in ('<','<=')} != set(ra):
        raise ValueError('incomplete pairs')
    paired = [[evaluate([r[p,'<'], r[p,'<=']]) for r in (ra,rb)] for p in pairs]
    result = dict(split=ma['dataset'], pairs=len(pairs), rounds=rounds)
    for metric in ('pair_acc', 'valid', 'final', 'exact'):
        diff = [100*(y[metric]-x[metric]) for x,y in paired]
        rng = random.Random(2026)
        boot = sorted(sum(rng.choices(diff, k=len(diff)))/len(diff) for _ in range(rounds))
        result[metric] = dict(delta_pp=mean(diff), ci95_pp=[boot[int(.025*rounds)],
                                                          boot[int(.975*rounds)-1]])
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Second arm minus first, in percentage points.')
    p.add_argument('first', type=Path)
    p.add_argument('second', type=Path)
    args = p.parse_args()
    print(json.dumps(compare(read_eval(args.first), read_eval(args.second)), indent=2))
