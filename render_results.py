"""Build the offline companion to REPORT.md from verified result tables."""
import csv
import json
from pathlib import Path
from task import make_data

OUT=Path('results/final')


def table(name):
    with (OUT/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def render():
    source = make_data()
    data = {}
    for split in ['test','long']:
        pairs = []
        for i in range(0,len(source[split]),2):
            a,b = source[split][i:i+2]
            pairs.append(dict(pair=a['pair'],code=a['code'],gold=[a['trace'],b['trace']],pred={}))
        for seed in (42,43,44):
            for mode in ('binary','trace_scalar','first_error'):
                path=Path('formal/synthetic')/f'{mode}-{seed}-{split}'/f'{split}.jsonl'
                rows=[json.loads(l) for l in path.read_text(encoding='utf-8').splitlines()]
                for i,p in enumerate(pairs):
                    a,b=rows[i*2:i*2+2]
                    assert a['pair_id']==b['pair_id']==p['pair']
                    assert a['op']=='<' and b['op']=='<='
                    p['pred'][f'{mode}-{seed}']=[a['parsed'],b['parsed']]
        data[split]=pairs
    effects=[r for r in table('comparisons.csv')
             if r['contrast']=='E4-binary@mean' and r['metric'] in ('pair_acc','final','exact','first')]
    payload=json.dumps(dict(examples=data,effects=effects),ensure_ascii=False,separators=(',',':'))
    template=Path('explorer.template.html').read_text(encoding='utf-8')
    page=template.replace('/*DATA*/',payload.replace('<','\\u003c'))
    (OUT/'explorer.html').write_text(page,encoding='utf-8')


if __name__=='__main__':
    render()
