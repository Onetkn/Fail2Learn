"""Reproduce the startup summary from the offline JSONL records. No CUDA needed."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch

from credit import assign, compute, grouped
from diagnose import diagnose, load

RUNS = ['pilot-01', 'pilot-02', 'base-dev', 'smoke-01', 'reload-01', 'timing-01',
        'timing-dev', 'check-binary', 'check-trace_scalar', 'check-step', 'check-step_shuffle']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(root):
    reference = None
    base = None
    results = []
    for key in RUNS:
        folder = root/key
        args, report = read(folder/'args.json'), read(folder/'summary.json')
        mode, seed = args['action'], args['seed']
        train = args['dataset'] == 'train'
        rows = load(folder/('rollouts.jsonl' if train else 'dev.jsonl'))
        assert all(r['model_version'] == args['model_version'] for r in rows)
        metrics = {k: mean(int(r[k]) for r in rows) for k in ('valid','final','exact')}
        extra = {}
        if mode == 'pilot' or train:
            diff = 0
            for group in grouped(rows):
                a = compute(group, 'step', seed)
                b = compute(group, 'first_error', seed)
                diff += any(not torch.equal(x,y) for x,y in zip(a.tokens,b.tokens))
            metrics['e3_e4_weight_diff_groups'] = diff
        if train:
            steps = [json.loads(l) for l in (folder/'steps.jsonl').read_text().splitlines()]
            assert len(steps) == report['steps'] == args['steps']
            assert len(rows) == len(steps)*args['prompts']*args['group_size']
            before = [r['token_adv'] for r in rows]
            assign(rows, mode, seed)
            assert before == [r['token_adv'] for r in rows]
            first = [(r['prompt_ids'],r['draw_id'],r['completion_ids']) for r in rows if r['step']==1]
            if reference is None:
                reference = first
            assert first == reference, 'first-step draws differ across runs'
            assert sum(len(r['completion_ids']) for r in rows) == report['cumulative_tokens']
            assert steps[0]['max_param_delta'] > 0
            assert all(s['ratio_max_deviation']==0 for s in steps)
            assert all(s['grad_norm'] > 0 for s in steps)
            replay = diagnose(rows, seed)
            assert replay['modes'][mode]['recovered'] == sum(s['recovered'] for s in steps)
            extra = dict(steps=len(steps), mean_step_s=report['mean_seconds'],
                         grad_steps=report['updates_with_gradient'], all_wrong=replay['all_wrong'],
                         recovered=replay['modes'][mode]['recovered'], recovery_mode=mode)
        elif mode == 'pilot':
            assert diagnose(rows, seed) == report
            extra = dict(all_wrong=report['all_wrong'], recovered=report['modes']['first_error']['recovered'],
                         recovery_mode='first_error')
        else:
            assert report == dict(n=len(rows), **metrics)
            ids = [(r['prompt_ids'], r['truth']) for r in rows]
            if base is None:
                base = ids
            assert ids == base
        results.append(dict(run=key, action=mode, seed=seed, split=args['dataset'],
                            prompt_style=args.get('prompt_style','original'), n=len(rows),
                            **metrics, tokens=sum(len(r['completion_ids']) for r in rows),
                            init_s=args['initialization_seconds'], run_s=args['seconds'],
                            peak_gib=args['peak_gib'], **extra))
    return results


if __name__ == '__main__':
    for line in Path('results/adapters.sha256').read_text().splitlines():
        expected, path = line.split()
        if Path(path).exists():
            with Path(path).open('rb') as f:
                assert hashlib.file_digest(f, 'sha256').hexdigest() == expected, path
    results = verify(Path('runs'))
    with Path('results/summary.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in results for k in row)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    print('Verified', len(results), 'startup runs, including shared first-step draws.')
