"""Audit frozen training and score the complete experiment from local records only."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch

from alignment import parse
from credit import assign, compute, grouped
from endpoints import ROOT, literal_score, names, read, reference, sha
from experiment import digest
from extra import numeric_advantages
from paired import read_eval
from task import make_data

DEST = Path('results/final')
M = ('pair_acc', 'final', 'exact', 'valid', 'first', 'boundary', 'same_answer', 'same_final')
SEEDS = (42,43,44)


def records(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def table(name, rows):
    with (DEST/name).open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def boot(values, repetitions=10000):
    """The resampling unit is a program pair (a sample on CRUX), never a training seed."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, len(v), size=(repetitions, len(v)), dtype=np.int32)
    # Reuse the same resamples for all columns, keeping memory use bounded.
    means = np.stack([v[:,i][idx].mean(1) for i in range(v.shape[1])], axis=1)
    return np.quantile(means, [.025,.975], axis=0)


def expected_order(data, seed):
    return random.Random(seed).sample(data, len(data))[:960]


def train_report(name, protocol, dataset):
    run = ROOT/name
    args = read(run/'args.json')
    report = read(run/'summary.json')
    steps = records(run/'steps.jsonl')
    seed, arm = args['seed'], args['action']
    assert name == f'{arm}-{seed}' and args['model_version'] == protocol['version']
    assert args['prompt_style']=='plain' and args['dataset_hash']==digest(dataset)
    assert (args['prompts'],args['steps'],args['micro'],args['lr']) == (8,120,32,5e-6)
    assert args['dtype']=='bfloat16' and args['attention']=='sdpa'
    dependencies = ['task.py','alignment.py','trainer.py','credit.py','diagnose.py','experiment.py']
    if arm in ('trace_numeric','sft'):
        dependencies.append('extra.py')
    for dep in dependencies:
        assert sha(Path(dep)) == args['code_hashes'][dep], (name,dep)
    assert len(steps)==report['steps']==120
    assert [r['step'] for r in steps]==list(range(1,121))
    assert all(np.isfinite(s['grad_norm']) and np.isfinite(s['loss']) for s in steps)
    sft = arm=='sft'
    rows = records(run/('targets.jsonl' if sft else 'rollouts.jsonl'))
    n = 1 if sft else 4
    assert len(rows)==n*960
    expected = expected_order(dataset,seed)
    for i,r in enumerate(rows):
        src = expected[i//n]
        assert (r['prompt_id'],r['truth']) == (src['pair']+'/'+src['op'],src['trace'])
        assert r['step']==i//(n*8)+1 and r['draw_id']==i%n
        assert r['model_version']==protocol['version'] and src['code'] in r['prompt']
        assert len(r['completion_ids'])==len(r['token_adv']) and 0<len(r['completion_ids'])<=64
        for k,v in parse(r['decoded_text'],r['truth'],r['truncated']).items():
            assert r[k]==v, (name,i,k)
        if sft:
            assert r['exact'] and r['decoded_text']==json.dumps(src['trace'])
    total = sum(len(r['completion_ids']) for r in rows)
    assert total==steps[-1]['cumulative_tokens']==report['cumulative_tokens']
    grad = sum(s['grad_norm']>0 for s in steps)
    assert grad==report['updates_with_gradient']
    common = dict(arm=name, prompts=960, rows=len(rows), steps=len(steps), grad_steps=grad,
                  mean_grad=mean(s['grad_norm'] for s in steps), tokens=total, init_s=args['initialization_seconds'],
                  train_s=args['seconds'], peak_gib=args['peak_gib'], token_source='target' if sft else 'sampled',
                  prompt_order_hash=digest([r['prompt_ids'] for r in rows[::n]]))
    if sft:
        return common
    cfg = args['generation']
    assert all(cfg[k]==v for k,v in protocol['train']['generation'].items())
    assert cfg['do_sample'] and cfg['num_return_sequences']==4
    old = [r['token_adv'] for r in rows]
    if arm=='trace_numeric':
        numeric_advantages(rows,seed)
    else:
        assign(rows,arm,seed)
    assert old==[r['token_adv'] for r in rows], name
    groups = list(grouped(rows))
    assert len(groups)==960
    all_wrong = [g for g in groups if not any(r['final'] for r in g)]
    strict = [g for g in all_wrong if all(r['aligned'] for r in g)]
    rescued = [g for g in all_wrong if any(any(r['token_adv']) for r in g)]
    assert len(rescued)==sum(s['recovered'] for s in steps)
    assert len(all_wrong)==sum(s['all_wrong'] for s in steps)
    assert all(s['ratio_max_deviation']==0. for s in steps)
    nonzero = sum(a!=0 for r in rows for a in r['token_adv'])
    assert nonzero==sum(s['nonzero'] for s in steps)
    added = [abs(a) for g in rescued for r in g for a in r['token_adv'] if a]
    counter = Counter()
    for g in strict:
        if arm!='first_error':
            break
        a,b = compute(g,'step',seed), compute(g,'first_error',seed)
        counter['different_groups'] += int(not torch.equal(a.steps,b.steps))
        counter['active_e3'] += int(bool(a.steps.any()))
        for k in range(b.steps.size(1)):
            counter[f'column{k+1}']+=int(b.steps[:,k].count_nonzero())
        assert not b.steps[:,-1].any()
    return dict(**common, initial_sample_hash=digest([r['completion_ids'] for r in rows[:32]]),
                valid=mean(int(r['valid']) for r in rows), aligned_groups=sum(all(r['aligned'] for r in g) for g in groups),
                all_wrong=len(all_wrong), eligible_wrong=len(strict), recovered=len(rescued),
                recovery_rate=len(rescued)/len(all_wrong) if all_wrong else None, added_per_group=len(rescued)/len(groups),
                nonzero=nonzero, nonzero_rate=nonzero/total, added_tokens=len(added),
                mean_abs_adv=sum(abs(a) for r in rows for a in r['token_adv'])/total,
                **counter)


def train_audit(protocol, partial=False):
    dataset = make_data()['train']
    out = []
    for name in names(protocol)[1:]:
        if partial and not (ROOT/name/'summary.json').exists():
            continue
        row = train_report(name,protocol,dataset)
        print(name, 'grad', row['grad_steps'], 'recovered', row.get('recovered'), flush=True)
        out.append(row)
    for seed in SEEDS:
        shared = [r for r in out if r['arm'].endswith('-'+str(seed))]
        assert len({r['prompt_order_hash'] for r in shared})<=1
        assert len({r['initial_sample_hash'] for r in shared if 'initial_sample_hash' in r})<=1
    table('training.csv',out)
    return out


def checkpoint_check(meta, name, protocol):
    assert meta['arm']==name and meta['model_version']==protocol['version']
    if name!='base':
        adapter = ROOT/name/'adapter'/'adapter_model.safetensors'
        if adapter.is_file():
            assert meta['adapter_sha256']==sha(adapter)
        else:
            entries = read_manifest()
            assert meta['adapter_sha256']==entries[adapter.as_posix()]
    else:
        assert meta['adapter_sha256'] is None


def check_source(suite):
    env = read(ROOT/suite/'environment.json')
    assert env['protocol_sha']==sha(ROOT/'protocol.json')
    assert env['source_sha']==sha(Path('endpoints.py'))


def read_manifest():
    lines = (ROOT/'manifest.sha256').read_text(encoding='utf-8').splitlines()
    return {path:h for h,path in (line.split('  ',1) for line in lines)}


def results_for_split(name, split, protocol, dataset):
    folder = ROOT/'synthetic'/f'{name}-{split}'
    meta, rows = read_eval(folder)
    checkpoint_check(meta,name,protocol)
    assert meta['dataset_hash']==digest(dataset) and meta['size']==len(dataset)
    assert meta['prompts']==96 and meta['generation']['max_new_tokens']==64
    keys = [(r['pair'],r['op']) for r in dataset]
    assert set(keys)==set(rows)
    for key,r in zip(keys,dataset):
        assert rows[key]['truth']==r['trace'] and r['code'] in rows[key]['prompt']
    pairs = []
    details = []
    for i in range(0,len(keys),2):
        a,b = rows[keys[i]],rows[keys[i+1]]
        assert a['pair']==b['pair'] and (a['op'],b['op'])==('<','<=')
        k = next(j for j,(x,y) in enumerate(zip(a['truth'],b['truth'])) if x!=y)
        def right(r,idx):
            return r['valid'] and r['parsed'][idx]==r['truth'][idx]
        both = a['valid'] and b['valid']
        values = [a['final']*b['final'], *[(int(a[m])+int(b[m]))/2 for m in ('final','exact','valid')],
                  (right(a,0)+right(b,0))/2, (right(a,k)+right(b,k))/2,
                  both and a['parsed']==b['parsed'], both and a['parsed'][-1]==b['parsed'][-1]]
        pairs.append(values)
        details.append(dict(arm=name,split=split,pair=a['pair'],boundary_step=k+1,
                            **dict(zip(M,values))))
    mat = np.array(pairs,dtype=float)
    summary = read(folder/'summary.json')
    for j,m in enumerate(M[:4]):
        assert summary[m]==mat[:,j].mean()
    keyhash = digest([(rows[key]['prompt_ids'],rows[key]['truth']) for key in keys])
    return mat, details, (keyhash,digest(meta['generation'])),meta


def comparison(label, split, a, b, metrics=M):
    # Arrays have shape [matched seeds, pairs, metrics].
    assert a.shape==b.shape and a.ndim==3
    diff = (a-b).mean(axis=0)*100
    ci = boot(diff)
    for j,m in enumerate(metrics):
        yield dict(split=split,contrast=label,metric=m,n_pairs=a.shape[1],n_seeds=a.shape[0],
                   delta_pp=diff[:,j].mean(),lo_pp=ci[0,j],hi_pp=ci[1,j],
                   wins=int((a[:,:,j]>b[:,:,j]).sum()), losses=int((a[:,:,j]<b[:,:,j]).sum()))


def endpoints(protocol):
    check_source('synthetic')
    data = make_data()
    totals, detail, effects, timing = [],[],[],[]
    for split in ('test','long'):
        values, check = {}, set()
        for name in names(protocol):
            mat, rows, fingerprint, meta = results_for_split(name,split,protocol,data[split])
            check.add(fingerprint)
            values[name] = mat
            detail.extend(rows)
            totals.append(dict(arm=name,split=split,pairs=len(mat),pair_count=int(mat[:,0].sum()),
                               final_count=int(mat[:,1].sum()*2),exact_count=int(mat[:,2].sum()*2),
                               **dict(zip(M,mat.mean(axis=0)))))
            timing.append(dict(arm=name,split=split,seconds=meta['seconds'],load_s=meta['adapter_load_s'],
                               peak_gib=meta['peak_gib']))
        assert len(check)==1
        for control in ['binary','trace_scalar','step','step_shuffle','trace_numeric','sft','base']:
            seeds = SEEDS if control in ('binary','trace_scalar') else (42,)
            a = np.stack([values[f'first_error-{s}'] for s in seeds])
            b = np.stack([values[f'{control}-{s}' if control!='base' else 'base'] for s in seeds])
            for j,s in enumerate(seeds):
                effects.extend(comparison(f'E4-{control}@{s}',split,a[j:j+1],b[j:j+1]))
            if len(seeds)>1:
                effects.extend(comparison(f'E4-{control}@mean',split,a,b))
        for arm in ['binary','first_error','trace_scalar']:
            a = np.stack([values[f'{arm}-{s}'] for s in SEEDS])
            effects.extend(comparison(f'{arm}-base@mean',split,a,np.stack([values['base']]*3)))
            totals.append(dict(arm=arm+'-mean',split=split,pairs=a.shape[1],
                               **dict(zip(M,a.mean(axis=(0,1))))))
        effects.extend(comparison('sft-base@42',split,values['sft-42'][None],values['base'][None]))
    table('summary.csv',totals)
    table('by_pair.csv',detail)
    table('comparisons.csv',effects)
    table('eval_time.csv',timing)
    return totals,effects


def crux(protocol):
    check_source('crux')
    data, template = reference(protocol)
    totals, effects, values, fingerprints = [],[],{},set()
    for name in protocol['crux']['models']:
        folder = ROOT/'crux'/f'{name}-crux'
        meta = read(folder/'args.json')
        checkpoint_check(meta,name,protocol)
        fingerprints.add(digest(meta['generation']))
        rows = records(folder/'crux.jsonl')
        assert len(rows)==len(data) and meta['dataset_hash']==digest(data)
        for r,src in zip(rows,data):
            assert r['id']==src['id']
            prompt = template.format(code=src['code'], input=src['input'])
            assert hashlib.sha256(prompt.encode()).hexdigest()==r['prompt_sha']
            assert literal_score(r['raw'],src)==(r['prediction'],r['literal'],r['correct'])
        count = sum(r['correct'] for r in rows)
        assert count == read(folder/'summary.json')['correct']
        totals.append(dict(arm=name,correct=count,n=len(rows),literal_acc=count/len(rows),
                           literal_count=sum(r['literal'] for r in rows),hit_limit=sum(r['hit_limit'] for r in rows),
                           seconds=meta['seconds'],peak_gib=meta['peak_gib']))
        values[name] = np.array([r['correct'] for r in rows],dtype=float)[None,:,None]
    assert len(fingerprints)==1
    for name in values:
        if name!='first_error-42':
            effects.extend(comparison('E4-'+name,'crux',values['first_error-42'],values[name],('literal_acc',)))
    table('external.csv',totals)
    table('external_deltas.csv',effects)
    return totals


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['all','training','partial','synthetic','crux'], default='all',nargs='?')
    args=p.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    protocol=read(ROOT/'protocol.json')
    if args.stage in ('training','partial','all'):
        train_audit(protocol, args.stage=='partial')
    if args.stage in ('all','synthetic'):
        _, effects=endpoints(protocol)
        for r in effects:
            if r['metric']=='pair_acc' and r['contrast']=='E4-binary@mean':
                print(r)
    if args.stage in ('all','crux'):
        print(crux(protocol))
