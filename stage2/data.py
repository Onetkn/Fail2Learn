"""Balanced independent programs. No eval or exec is used on predictions."""
from pathlib import Path
import hashlib, json, random, re
from collections import Counter
from task import make_data

ROOT=Path('stage2')
D=ROOT/'data'
SEED=21261221
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def lines(p):
    with Path(p).open(encoding='utf8') as stream:
        for line in stream: yield json.loads(line)
def write(p,data):
    Path(p).write_bytes((json.dumps(data,indent=2,ensure_ascii=False)+'\n').encode())
def meta(row):
    a=row['code'].splitlines()
    init=int(a[0].split('=')[1])
    xs=json.loads(a[1].split(' in ')[1][:-1])
    c=int(a[2].split()[-1][:-1])
    pos=xs.index(c)+1
    sign=(a[3].strip()=='s += x') ^ (row['op'] in ('>','>='))
    rank=sorted(xs).index(c)+1
    return dict(init=init,xs=xs,c=c,position=pos,length=len(xs),rank=rank,
                band='min' if rank==1 else 'max' if rank==len(xs) else 'inner',direction='+' if sign else '-')
def key(r):
    m=meta(r)
    return tuple(m['xs']),m['c'],m['init'],m['direction']
def example(pair,xs,c,start,plus,le,swap=False):
    op=('>' if le else '>=') if swap else ('<=' if le else '<')
    a,b=('+','-') if plus!=swap else ('-','+')
    code=(f's = {start}\nfor x in {xs}:\n    if x {op} {c}:\n'
          f'        s {a}= x\n    else:\n        s {b}= x\n    print(s)')
    s=start
    trace=[]
    for x in xs:
        yes={'<':x<c,'<=':x<=c,'>':x>c,'>=':x>=c}[op]
        s+=x if (a if yes else b)=='+' else -x
        trace.append(s)
    return dict(pair=pair,op=op,code=code,trace=trace)
def build():
    rng=random.Random(SEED)
    old=make_data()
    seen={key(r) for part in old.values() for r in part}
    assert len(seen)==2496
    parts={}
    for part,ranks,n in [('newtrain',[2,3,4],32),('dev',[2,3,4],5),('main',[2,3,4],40),
                         ('minimum',[1],20),('maximum',[5],20)]:
        cases=[]
        for pos in range(5):
            for rank in ranks:
                for plus in [True,False]:
                    for j in range(n):
                        while True:
                            xs=sorted(rng.sample(range(1,10),5))
                            c=xs.pop(rank-1)
                            rng.shuffle(xs)
                            xs.insert(pos,c)
                            s=rng.randrange(10)
                            k=tuple(xs),c,s,'+' if plus else '-'
                            if k not in seen:break
                        seen.add(k)
                        cases.append((xs,c,s,plus,j%2==1))
        rng.shuffle(cases)
        rs=parts[part]=[]
        if part=='main':parts['swap']=[]
        for i,(xs,c,s,plus,pick) in enumerate(cases):
            pid=f'{part}-{i:04}'
            for le in ([pick] if part=='newtrain' else [False,True]):
                r=example(pid,xs,c,s,plus,le)
                rs.append(r)
                if part=='main':
                    inv=example(pid,xs,c,s,plus,le,True)
                    assert inv['trace']==r['trace']
                    parts['swap'].append(inv)
    return parts
def load(part):
    p=D/(part+'.jsonl')
    if sha(p)!=read(D/'manifest.json')['splits'][part]['sha256']:raise ValueError('split mismatch')
    return list(lines(p))
def generate_files():
    D.mkdir(exist_ok=True)
    manifest=dict(seed=SEED,old_programs_excluded=2496,generator_sha=sha(__file__),splits={})
    for part,rows in build().items():
        p=D/(part+'.jsonl')
        b=''.join(json.dumps(r)+'\n' for r in rows).encode()
        if p.exists() and p.read_bytes()!=b: raise FileExistsError(p)
        p.write_bytes(b)
        m=[meta(r) for r in rows[::1 if part=='newtrain' else 2]]
        cells=Counter(f"{x['position']}/{x['rank']}/{x['direction']}" for x in m)
        manifest['splits'][part]=dict(n=len(rows),programs=len(m),sha256=sha(p),cells=dict(sorted(cells.items())))
        print(part,len(rows),len(cells),set(cells.values()))
    write(D/'manifest.json',manifest)
if __name__=='__main__':generate_files()
