"""Recheck every decoded answer, pair by program, and bootstrap over distinct programs."""
from collections import defaultdict,Counter
import csv, json, argparse,random
import numpy as np
from alignment import parse
from stage2.records import weight_sha
from stage2.data import ROOT,sha,load,read,lines
from stage2.metrics import pair,table

DEST=ROOT/'tables'
PLAN=read(ROOT/'plan.json')
def div(x,y):return x/y if y else None
def metrics(rows):
    n=len(rows)
    def count(k):return sum(r[k] for r in rows)
    return dict(observations=n,unique=len({r['id'] for r in rows}),hits=count('hit'),pair_acc=count('hit')/n,
                single=count('singles')/(2*n),exact=count('exact')/(2*n),exact_pair=count('both_exact')/n,
                format=count('valid')/(2*n),coverage=count('covered')/n,same=count('same')/n,
                change=count('change')/n,both=count('edge')/n,both_valid=div(count('edge'),count('covered')),
                change_valid=div(count('change'),count('covered')),state=count('state')/(10*n),
                local=count('local')/(10*n),local_valid=div(count('local'),5*count('valid')),
                post=count('post_ok'),post_n=count('post_n'),post_rate=div(count('post_ok'),count('post_n')),
                post_share=count('post_n')/(10*n),post_per_slot=count('post_ok')/(10*n))
def simulate(a,b):
    """Identical resampling indices within comparisons, paired by program."""
    assert len(a)==len(b)
    mat=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    delta=mat.mean(0)
    assert delta.ndim==1
    rng=np.random.default_rng(20261221)
    boot=np.concatenate([delta[rng.integers(0,len(delta),(250,len(delta)))].mean(1) for _ in range(40)])
    l,h=np.percentile(boot,[2.5,97.5])
    return dict(n=len(delta),diff_pp=delta.mean()*100,lo_pp=l*100,hi_pp=h*100,
                wins=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum()))
def rewrite(main,swap):
    cnt={'pair':Counter(),'prompt':Counter()}
    for a,b in zip(main,swap,strict=True):
        assert a['id']==b['id'] and a['truth']==b['truth']
        for unit,j in [('pair',None),('prompt',0),('prompt',1)]:
            valid=lambda r: r['covered'] if j is None else r['pred'][j] is not None
            correct=lambda r: r['hit'] if j is None else (valid(r) and r['pred'][j][-1]==r['truth'][j][-1])
            prediction=lambda r:r['pred'] if j is None else r['pred'][j]
            same=valid(a) and valid(b) and prediction(a)==prediction(b)
            x,y=bool(correct(a)),bool(correct(b))
            d=cnt[unit]
            d['n']+=1
            d['both']+=int(x and y)
            d['main_only']+=int(x and not y)
            d['swap_only']+=int(y and not x)
            d['neither_same']+=int(not x and not y and same)
            d['neither_other']+=int(not x and not y and not same)
            d['same_trace']+=int(same)
    for unit,d in cnt.items():
        assert sum(d[k] for k in ('both','main_only','swap_only','neither_same','neither_other'))==d['n']
        yield dict(unit=unit,**d,**{k+'_rate':v/d['n'] for k,v in d.items() if k!='n'})
def normalized(name):
    return name.split('-') if '-' in name else (name,'base')
def read_eval(name,part,qs,times):
    d=ROOT/('dev' if part=='dev' else 'sealed')/name
    args=read(d/'args.json')
    assert args['name']==name and args['plan']==sha(ROOT/'plan.json') and args['base']==PLAN['model']
    assert args['script']==sha(ROOT/'evaluate.py') and not args['config']['do_sample']
    if name.startswith('E') and name!='E0':
        a,s=normalized(name)
        key={'E1':'binary','E2':'trace_scalar','E3':'step','E4':'first_error'}[a]+'-'+s
        assert args['sha256']==PLAN['old'][key]
    elif name!='E0':
        assert args['sha256']==weight_sha(ROOT/'jobs'/name/'adapter/adapter_model.safetensors')
    else:assert args['sha256'] is None
    info=read(d/'summary.json')['parts'][part]
    path=d/(part+'.jsonl')
    assert sha(path)==info['sha256'] and info['n']==len(qs)
    times.append(dict(model=name,split=part,**info))
    records=list(lines(path))
    for q,r in zip(qs,records,strict=True):
        assert q['code'] in r['prompt'] and r['pair_id']==q['pair'] and r['prompt_id']==q['pair']+'/'+q['op']
        assert r['truth']==q['trace'] and r['model_version']==args['base'] and r['completion_ids']
        decoded=parse(r['decoded_text'],q['trace'],r['truncated'])
        assert all(r[k]==v for k,v in decoded.items())
    rows=[pair(qs[i:i+2],records[i:i+2]) for i in range(0,len(records),2)]
    assert len({r['id'] for r in rows})==len(qs)//2
    return rows

def main():
    times=[]
    summary=[]
    small=[]
    effects=[]
    rewrites=[]
    buf={}
    for part in ['dev',*PLAN['sealed']]:
        qs=load(part)
        allrows=defaultdict(dict)
        for name in PLAN['models']:
            arm,seed=normalized(name)
            rows=read_eval(name,part,qs,times)
            allrows[arm][seed]=rows
            if part=='main':buf[name]=rows
            if part=='swap':
                for z in rewrite(buf[name],rows):rewrites.append(dict(arm=arm,seed=seed,**z))
            summary.append(dict(part=part,arm=arm,seed=seed,**metrics(rows)))
        table(DEST/(part+'-pairs.csv'),(dict(arm=a,seed=s,**r) for a,p in allrows.items() for s,l in p.items() for r in l))
        for arm,entries in allrows.items():
            combined=sum(entries.values(),[])
            summary.append(dict(part=part,arm=arm,seed='pool',**metrics(combined)))
            for seed,rs in [('pool',combined),*entries.items()]:
                for dim in ['length','rank','position','direction','cell']:
                    cells=defaultdict(list)
                    for r in rs:
                        val=(r['position'],r['rank'],r['direction']) if dim=='cell' else r[dim]
                        cells[val].append(r)
                    for k,v in cells.items():small.append(dict(part=part,arm=arm,seed=seed,group=dim,level=k,**metrics(v)))
        for comp in [PLAN['primary'],*PLAN['secondary']]:
            a,b=comp.split(' (')[0].split(' - ')
            seeds=sorted(set(allrows[a]) & set(allrows[b]))
            for s in seeds:
                assert [r['id'] for r in allrows[a][s]]==[r['id'] for r in allrows[b][s]]
            for metric,scale in [('hit',1),('local',10),('edge',1),('singles',2),('exact',2)]:
                def vec(arm):
                    return np.array([[r[metric] for r in allrows[arm][s]] for s in seeds])/scale
                for s,x,y in [('pool',vec(a),vec(b)),*((s,[x],[y]) for s,x,y in zip(seeds,vec(a),vec(b)) if metric=='hit')]:
                    effects.append(dict(part=part,contrast=comp,seed=s,metric=metric,
                                        left=np.mean(x),right=np.mean(y),**simulate(x,y)))
        print('checked',part,len(qs),flush=True)
    for a in sorted({r['arm'] for r in rewrites}):
        for unit in ['pair','prompt']:
            rs=[r for r in rewrites if r['unit']==unit and r['arm']==a]
            pooled={k:sum(r[k] for r in rs) for k in rs[0] if k not in ('arm','seed','unit') and not k.endswith('_rate')}
            rewrites.append(dict(arm=a,seed='pool',unit=unit,**pooled,**{k+'_rate':v/pooled['n'] for k,v in pooled.items() if k!='n'}))
    for name,rows in [('summary',summary),('strata',small),('effects',effects),('rewrite',rewrites),('evaluation',times)]:
        table(DEST/(name+'.csv'),rows)
if __name__=='__main__':main()
