"""Diagnostics and E6. Only arithmetic on integers, never run the model's text."""
import csv
from collections import Counter
from pathlib import Path
from stage2.data import meta

def table(p,rows):
    rows=list(rows)
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def diff(a,s0):
    return [x-y for x,y in zip(a,[s0]+a[:-1])]
def score(s,y,s0):
    valid=isinstance(y,list) and len(y)==len(s) and all(type(v) is int for v in y)
    if not valid:return [False]*len(s),[False]*len(s),[False]*len(s)
    state=[a==b for a,b in zip(s,y)]
    local=[a==b for a,b in zip(diff(s,s0),diff(y,s0))]
    first=state.index(False) if not all(state) else len(s)
    return state,local,[t>first for t in range(len(s))]
def pair(q,r):
    m=meta(q[0])
    assert meta(q[1])==m
    k=m['position']-1
    t=[row['trace'] for row in q]
    assert k==next(j for j,(a,b) in enumerate(zip(*t)) if a!=b)
    y=[row['parsed'] if row['valid'] else None for row in r]
    ok=all(a is not None for a in y)
    s0=m['init']
    st,lc,po=map(list,zip(*(score(a,b,s0) for a,b in zip(t,y))))
    change=ok and (diff(y[1],s0)[k]-diff(y[0],s0)[k]==diff(t[1],s0)[k]-diff(t[0],s0)[k])
    def bits(a):return ''.join(str(int(b)) for b in a)
    return dict(id=q[0]['pair'],**m,hit=int(all(a[-1] for a in st)),singles=sum(a[-1] for a in st),
                exact=sum(all(a) for a in st),both_exact=int(all(all(a) for a in st)),
                valid=sum(v is not None for v in y),covered=int(ok),same=int(ok and y[0][-1]==y[1][-1]),
                change=int(change),edge=int(all(a[k] for a in lc)),local=sum(map(sum,lc)),state=sum(map(sum,st)),
                post_n=sum(map(sum,po)),post_ok=sum(x and z for a,b in zip(lc,po) for x,z in zip(a,b)),
                state_bits='/'.join(map(bits,st)),local_bits='/'.join(map(bits,lc)),truth=t,pred=y)

def advantage(g,arm,seed):
    from credit import compute,zscore
    import torch
    if arm!='R6':return compute(g,dict(R1='binary',R3='step',R4='first_error')[arm],seed)
    c=compute(g,'step',seed)
    if c.branch!='step':return c
    c.branch='transition'
    mat=torch.tensor([score(r['truth'],r['parsed'],r['s0'])[1] for r in g])
    for k in range(mat.size(1)):
        c.steps[:,k]=zscore(mat[:,k])
    for i,r in enumerate(g):
        idx=torch.tensor(r['token_steps'])
        c.tokens[i]=torch.where(idx>=0,c.steps[i,idx],0.)
    return c

def assign(rows,arm,seed):
    from credit import grouped
    for g in grouped(rows):
        c=advantage(g,arm,seed)
        for i,r in enumerate(g):
            r.update(branch=c.branch,scalar_adv=c.scalar[i].item(),step_mask=c.mask[i].tolist(),
                     step_adv=c.steps[i].tolist(),token_adv=c.tokens[i].tolist())

def replay(g,arm,seed,stats,cols,*,validate=False):
    """One shared all-wrong group. Stats count positions or draws, never gradient norms."""
    stats['groups']+=1
    if any(r['final'] for r in g):return
    stats['wrong']+=1
    c=advantage(g,arm,seed)
    if validate:
        for i,r in enumerate(g):
            assert c.tokens[i].tolist()==r['token_adv']
    if c.branch not in ('transition','step','first_error'):return
    stats['eligible']+=1
    n=len(g[0]['truth'])
    steps=c.steps.tolist()
    keep=c.mask.tolist()
    stats['rescued']+=int(any(any(a) for a in steps))
    stats['last_rescued']+=int(any(a[-1] for a in steps))
    metrics=[score(r['truth'],r['parsed'],r['s0']) for r in g]
    post_signal=False
    for k in range(n):
        v=cols[n,k+1]
        v['groups']+=1
        v['varied']+=int(any(a[k] for a in steps))
        tail=[]
        for i,r in enumerate(g):
            if not keep[i][k]:continue
            st,lc,post=metrics[i]
            w=steps[i][k]
            nt=r['token_steps'].count(k)
            assert nt>0
            v['draws']+=1
            v['digits']+=nt
            v['active']+=nt*int(w!=0)
            stats['slots']+=1
            stats['positive']+=int(w>0)
            stats['drift']+=int(not st[k] and lc[k])
            stats['drift_positive']+=int(not st[k] and w>0)
            stats['state_ok']+=int(st[k])
            stats['conflict']+=int(st[k] and not lc[k])
            back=k>0 and not st[k-1] and st[k]
            stats['back']+=int(back)
            stats['back_negative']+=int(back and w<0)
            if k==n-1:
                stats['last_n']+=1
                stats['last_pos']+=int(lc[k] and w>0)
            if post[k]:tail.append(lc[k])
        v['post_varied']+=int(len(set(tail))>1)
        post_signal |= len(set(tail))>1
    stats['post_signal']+=int(post_signal)
