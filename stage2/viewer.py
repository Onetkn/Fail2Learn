"""Make a self-contained offline viewer from validated paired results, no remote requests."""
import ast,csv,json
from stage2.data import ROOT,read,load
from pathlib import Path

def render(out=ROOT/'review.html',folder=ROOT/'tables'):
    data={}
    for part in ('main','swap'):
        rows=load(part)
        data[part]=dict(programs=[[q['code'],r['code'],q['trace'],r['trace']] for q,r in zip(rows[::2],rows[1::2])],pred={})
        with (folder/(part+'-pairs.csv')).open(encoding='utf8') as f:
            for r in csv.DictReader(f):
                name=r['arm']+('-'+r['seed'] if r['seed']!='base' else '')
                entry=data[part]['pred'].setdefault(name,[])
                assert r['id']==f'main-{len(entry):04}'
                pred=ast.literal_eval(r['pred'])
                assert len(pred)==2 and all(y is None or (len(y)==5 and all(type(i) is int for i in y)) for y in pred)
                # Strings retain every digit; JS compares transitions using BigInt.
                entry.append([list(map(str,y)) if y else None for y in pred])
        assert all(len(v)==1200 for v in data[part]['pred'].values())
        assert list(data[part]['pred'])==read(ROOT/'plan.json')['models']
    assert all(a[2:]==b[2:] for a,b in zip(data['main']['programs'],data['swap']['programs']))
    source=(ROOT/'viewer.template.html').read_text(encoding='utf8')
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    out.write_bytes(source.replace('/* DATA */',payload).encode())
if __name__=='__main__':render()
