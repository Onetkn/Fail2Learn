"""Phase 1 replay. Parse canonical program metadata from the trusted generator."""
from stage2.data import ROOT,meta,read,lines,sha
from stage2.metrics import pair,replay,table
from task import make_data
from experiment import digest
from credit import grouped
from collections import Counter,defaultdict
from pathlib import Path

def grouped_stats(rows):
    grouped=defaultdict(Counter)
    for r in rows:
        for dim in ['all','length','position','band','rank','direction','joint']:
            val='all' if dim=='all' else (str((r['length'],r['position'],r['rank'],r['direction'])) if dim=='joint' else str(r[dim]))
            d=grouped[r['split'],r['arm'],r['seed'],dim,val]
            d['pairs']+=1
            d['steps']+=2*r['length']
            for k in ['hit','singles','exact','valid','covered','change','edge','same','local','state','post_n','post_ok']:
                d[k]+=r[k]
    for (part,a,s,d,v),c in sorted(grouped.items()):
        yield dict(split=part,arm=a,seed=s,dimension=d,level=v,**c)
def main():
    f=Path('formal')
    out=ROOT/'offline'
    data=make_data()
    protocol=read(f/'protocol.json')
    version=protocol['version']
    pairs=[]
    for d in sorted((f/'synthetic').iterdir()):
        if not d.is_dir():continue
        info=read(d/'args.json')
        part=info['dataset']
        qs=data[part]
        assert digest(qs)==info['dataset_hash'] and info['prompt_style']=='plain' and info['model_version']==version
        assert not info['generation']['do_sample']
        arm=info['arm']
        name,seed=arm.rsplit('-',1) if arm!='base' else ('base','-')
        rows=list(lines(d/(part+'.jsonl')))
        assert len(rows)==len(qs)
        for r,q in zip(rows,qs):
            assert r['pair_id']==q['pair'] and r['op']==q['op'] and r['truth']==q['trace'] and q['code'] in r['prompt']
            assert r['model_version']==version and r['completion_ids'] and r['prompt_ids']
        for j in range(0,len(qs),2):
            pairs.append(dict(arm=name,seed=seed,split=part,**pair(qs[j:j+2],rows[j:j+2])))
    assert len(pairs)==14*384
    table(out/'pairs.csv',pairs)
    table(out/'strata.csv',grouped_stats(pairs))
    for name,hits in [('binary',[8,3,2]),('first_error',[24,9,0])]:
        for band,n,hit in zip(['min','inner','max'],[65,116,75],hits):
            rows=[r for r in pairs if r['split']=='test' and r['band']==band and r['arm']==name]
            assert len(rows)==3*n and len({r['id'] for r in rows})==n and sum(r['hit'] for r in rows)==hit
    src={q['pair']+'/'+q['op']:q for q in data['train']}
    reports=[]
    columns=[]
    for seed in (42,43,44):
        d=f/f'first_error-{seed}'
        a=read(d/'args.json')
        assert a['dataset_hash']==digest(data['train']) and a['model_version']==version and a['seed']==seed
        assert a['prompt_style']=='plain' and a['group_size']==4 and a['steps']==120
        draws=list(lines(d/'rollouts.jsonl'))
        assert len(draws)==3840
        for r in draws:
            q=src[r['prompt_id']]
            assert r['truth']==q['trace'] and q['code'] in r['prompt'] and r['model_version']==version
            assert len(r['token_adv'])==len(r['completion_ids'])>0 and r['prompt_ids']
            r['s0']=meta(q)['init']
        for arm in ['R3','R4','R6']:
            stats=Counter()
            cols=defaultdict(Counter)
            for g in grouped(draws):replay(g,arm,seed,stats,cols,validate=(arm=='R4'))
            assert stats['groups']==960
            print(seed,arm,stats['rescued'],stats['last_rescued'],stats['post_signal'],flush=True)
            reports.append(dict(source='first_error',seed=seed,rule=arm.replace('R','E'),**stats))
            for (n,k),c in sorted(cols.items()):
                columns.append(dict(seed=seed,rule=arm.replace('R','E'),length=n,position=k,**c,
                                  per1000=1000*c['active']/c['digits'] if c['digits'] else None))
    assert sum(r['rescued'] for r in reports if r['rule']=='E4')==788
    assert sum(r['active'] for r in columns if r['rule']=='E4')==4649
    table(out/'replay.csv',reports)
    table(out/'columns.csv',columns)
if __name__=='__main__':main()
