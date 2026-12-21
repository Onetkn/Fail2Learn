"""Recompute rewards on every actual draw. Verify the cold starts and order within seed."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse, random
from stage2.records import records,weight_sha
import torch
from stage2.data import ROOT,load,read,lines,sha,meta
from stage2.metrics import table,advantage,replay
from credit import grouped
from task import make_data
from alignment import parse
from experiment import digest
from stage2.analyze import PLAN,DEST

def inspect_job(name,raw_only=False):
    a,seed=name.split('-')
    seed=int(seed)
    f=ROOT/'jobs'/name
    args=read(f/'args.json')
    result=read(f/'summary.json')
    fingerprint=weight_sha if raw_only else sha
    weight=fingerprint(f/'adapter/adapter_model.safetensors')
    assert result['sha256']==weight and args['plan']==sha(ROOT/'plan.json')
    if name=='S0-42':
        assert weight==PLAN['old']['sft-42']
        return dict(model=name,source='prior',sha256=weight),[],None
    initial=args['script']!=sha(ROOT/'train.py')
    if initial:assert seed==42 or (seed==43 and a in ('S0','S1'))
    locked=read(ROOT/('lock_initial.json' if initial else 'lock.json'))
    assert args['model_version']==PLAN['model'] and args['script']==locked['code']['stage2/train.py']
    assert (a,seed)==(args['arm'],args['seed'])
    batch=args['prompts']
    count=args['steps']
    assert (count,batch,result['steps'])==(120,8,120)
    is_sft=a[0]=='S'
    if a!='S0':
        assert args['initial_sha256']==fingerprint(ROOT/'jobs'/f'S0-{seed}'/'adapter/adapter_model.safetensors')
    assert args['initial_sha256']!=weight
    data=make_data()['train'] if a=='S0' else load('newtrain')
    order=random.Random(seed).sample(data,len(data))[:count*batch]
    assert args['data_sha256']==digest(data) and args['order_sha256']==digest([x['pair'] for x in order])
    if not raw_only:
        state=torch.load(f/'state.pt',weights_only=True,map_location='cpu')
        assert state['step']==120 and state['optimizer']['state'] and len(state['cuda_rng'])>0
        assert all(int(x['step'])==120 for x in state['optimizer']['state'].values())
        del state
    stats=list(lines(f/'steps.jsonl'))
    assert [r['step'] for r in stats]==list(range(1,count+1))
    records=list(lines(f/'draws.jsonl'))
    assert len(records)==len(order)*args['draws']
    for j,r in enumerate(records):
        q=order[j//args['draws']]
        assert q['pair']+'/'+q['op']==r['prompt_id'] and q['trace']==r['truth'] and q['code'] in r['prompt']
        assert r['step']==1+j//(batch*args['draws']) and r['s0']==meta(q)['init']
        assert r['draw_id']==j%args['draws'] and r['model_version']==PLAN['model']
        check=parse(r['decoded_text'],r['truth'],r['truncated'])
        assert all(check[k]==r[k] for k in check)
        assert len(r['token_adv'])==len(r['completion_ids']) and r['prompt_ids']
    assert result['train_actions']==sum(len(r['completion_ids']) for r in records)
    assert result['train_prefix']==sum(len(r['prompt_ids']) for r in records)
    summary=dict(model=name,source='phase2',sha256=weight,initial=args['initial_sha256'],order=args['order_sha256'],
                 prompts=len(order),draws=args['draws'],responses=len(records),init_s=args['init_s'],
                 **{k:v for k,v in result.items() if k!='sha256'})
    counts=Counter()
    cols=defaultdict(Counter)
    if is_sft:
        assert all(r['exact'] and all(v==1 for v in r['token_adv']) for r in records)
    else:
        assert (stats[0]['max_param_delta']>0)==(stats[0]['grad_norm']>0)
        if stats[0]['grad_norm']==0:
            assert not any(any(r['token_adv']) for r in records[:32])
        if name=='R1-43':
            failed=ROOT/'compute/failed-R1-43/draws.jsonl'
            if failed.exists():assert list(lines(failed))==records[:32]
        for g in grouped(records):
            c=advantage(g,a,seed)
            for j,r in enumerate(g):
                assert r['branch']==c.branch and r['token_adv']==c.tokens[j].tolist()
                assert r['step_adv']==c.steps[j].tolist()
            if a=='R1':
                counts['groups']+=1
                counts['wrong']+=int(not any(r['final'] for r in g))
                counts['eligible']+=int(not any(r['final'] for r in g) and all(r['aligned'] for r in g))
            else:replay(g,a,seed,counts,cols)
        summary['batch1']=digest([r['completion_ids'] for r in records[:32]])
        summary.update(counts)
    column=[dict(model=name,length=l,position=k,**v,per1000=v['active']*1000/v['digits'] if v['digits'] else None)
            for (l,k),v in sorted(cols.items())]
    return summary,column,[r['prompt_ids'] for r in records[::args['draws']]]
def audit(raw_only=False):
    if raw_only:records('verify')
    for p,h in read(ROOT/'lock.json')['code'].items():assert sha(p)==h,p
    wall=list(lines(ROOT/'compute/timing.jsonl'))
    table(DEST/'wall.csv',wall)
    times={r['job']:r['wall_s'] for r in wall if r['status']==0}
    rows=[]
    columns=[]
    for seed in PLAN['seeds']:
        matched=[]
        for a in PLAN['jobs']:
            name=f'{a}-{seed}'
            r,c,order=inspect_job(name,raw_only)
            if a!='S0':matched.append(order)
            rows.append(dict(**r,wall_s=times.get(name)))
            columns.extend(c)
            print(name,'checked',flush=True)
        assert all(m==matched[0] for m in matched)
        batches=[r['batch1'] for r in rows if r['model'].endswith(str(seed)) and r['model'].startswith('R')]
        assert len(batches)==4 and len(set(batches))==1
    table(DEST/'training.csv',rows)
    table(DEST/'online_columns.csv',columns)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--records-only',action='store_true',help='Skip reading weights and optimizer tensors, check their recorded identities only')
    audit(p.parse_args().records_only)
