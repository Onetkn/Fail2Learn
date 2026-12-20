"""Convert measured process times into explicit rate scenarios, not AutoDL billing records."""
import argparse
from pathlib import Path
import json
import csv

ROOT=Path('formal')


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rate',type=float,default=6.,help='assumed CNY per hour')
    args=parser.parse_args()
    rows=[]
    for p in sorted(ROOT.glob('*-4[234]/args.json')):
        i=read(p)
        rows.append(dict(phase='training',arm=p.parent.name,init=i['initialization_seconds'],run=i['seconds']))
    assert len(rows)==13
    for task,n in [('synthetic',28),('crux',5)]:
        root=ROOT/task
        rows.append(dict(phase=task,arm='shared_model',init=read(root/'environment.json')['init_s'],run=0))
        paths=sorted(root.glob('*/args.json'))
        assert len(paths)==n
        for p in paths:
            i=read(p)
            rows.append(dict(phase=task,arm=p.parent.name,init=i['adapter_load_s'],run=i['seconds']))
    for r in rows:
        r.update(seconds=r['init']+r['run'],rate_cny_per_hour=args.rate)
        r['estimate_cny']=r['seconds']*args.rate/3600
    path=Path('results/final/costs.csv')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for phase in ['training','synthetic','crux','total']:
        seconds=sum(r['seconds'] for r in rows if phase=='total' or r['phase']==phase)
        print(phase, round(seconds,2),'seconds / scenario CNY',round(seconds*args.rate/3600,3))


if __name__=='__main__':
    main()
