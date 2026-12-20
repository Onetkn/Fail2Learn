"""Replay the exact same E4 samples under different reward definitions. No model updates."""
import argparse
import numpy as np
from credit import grouped, compute, MODES
from research import ROOT, DEST, records, table, SEEDS


def metrics(rows,seed):
    groups = list(grouped(rows))
    wrong = [g for g in groups if not any(r['final'] for r in g)]
    strict = [g for g in wrong if all(r['aligned'] for r in g)]
    assert len(groups)==960
    summary = []
    for mode in (*MODES,'trace_numeric'):
        recovered = nz = formatting = 0
        magnitude = 0.
        per_step = np.zeros(5,dtype=int)
        total = sum(len(r['completion_ids']) for g in wrong for r in g)
        for group in strict:
            c = compute(group,'trace_scalar' if mode=='trace_numeric' else mode,seed)
            active = False
            for row,t in zip(group,c.tokens):
                for k,a in zip(row['token_steps'],t.tolist()):
                    if not a or (mode=='trace_numeric' and k<0):
                        continue
                    active = True
                    nz += 1
                    magnitude += abs(a)
                    if k<0:
                        formatting += 1
                    else:
                        per_step[k]+=1
            recovered += active
        assert nz==formatting+sum(per_step)
        summary.append(dict(source=f'first_error-{seed}',mode=mode,all_wrong=len(wrong),
                            eligible=len(strict),recovered=recovered,rate=recovered/len(wrong),
                            denominator_tokens=total,nonzero=nz,formatting=formatting,
                            numeric=nz-formatting,abs_sum=magnitude,
                            **{f'step{i+1}':int(n) for i,n in enumerate(per_step)}))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    report=[]
    for seed in SEEDS:
        src=ROOT/f'first_error-{seed}'
        if args.partial and not (src/'summary.json').exists():
            continue
        report.extend(metrics(records(src/'rollouts.jsonl'),seed))
    table('same_batch.csv',report)
