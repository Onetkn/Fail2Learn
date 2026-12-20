"""Post-hoc diagnostics; this script never affects the frozen model or primary analysis."""
from collections import Counter
import json
import re

import numpy as np

from research import DEST, ROOT, SEEDS, boot, records, table
from task import make_data


def signs(diffs):
    """Paired two-sided sensitivity calculation. Flip the three seeds together within pair."""
    counts = {0: 1}
    for v in diffs:
        if not v:
            continue
        updated = Counter()
        for value, n in counts.items():
            updated[value + int(v)] += n
            updated[value - int(v)] += n
        counts = updated
    observed = abs(sum(diffs))
    return sum(n for t, n in counts.items() if abs(t) >= observed)/sum(counts.values())


def info(src):
    numbers = json.loads(re.search(r'in (\[.*\])', src['code'])[1])
    cut = int(re.search(r'if x < (\d+)', src['code'])[1])
    position = 'min' if cut == min(numbers) else 'max' if cut == max(numbers) else 'middle'
    return position, len(numbers)


def analyze():
    data = make_data()
    groups, diffs, profiles, examples = [], [], [], []
    cases = {'test':[8,27,38,59], 'long':[3,11,77]}
    for split in ('test','long'):
        rows = data[split]
        strata = [info(src) for src in rows[::2]]
        parts = {'all':list(range(len(strata)))}
        for label in ('min','middle','max'):
            parts[label] = [j for j,(pos,_) in enumerate(strata) if pos==label]
        parts['non_min'] = [j for j,(pos,_) in enumerate(strata) if pos!='min']
        for length in sorted({n for _,n in strata}):
            parts[f'length_{length}'] = [j for j,(_,n) in enumerate(strata) if n==length]
        methods = {}
        for arm in ('binary','first_error','trace_scalar','sft'):
            seeds = SEEDS if arm!='sft' else [42]
            runs = []
            for seed in seeds:
                path = ROOT/'synthetic'/f'{arm}-{seed}-{split}'/f'{split}.jsonl'
                output = records(path)
                assert len(output)==len(rows)
                for r,src in zip(output,rows):
                    assert (r['pair_id'],r['op'],r['truth'])==(src['pair'],src['op'],src['trace'])
                if seed==42:
                    for j in cases[split]:
                        for i in (2*j,2*j+1):
                            r = output[i]
                            examples.append(dict(arm=arm,seed=seed,split=split,pair=r['pair_id'],
                                          op=r['op'],source=str(path.as_posix()),line=i+1,
                                          code=rows[i]['code'],truth=r['truth'],response=r['decoded_text'],
                                          invalid=r['invalid_reason'],first_error=r['first_error'],
                                          final=r['final'],exact=r['exact']))
                runs.append(output)
            for step in range(1, max(n for _,n in strata)+1):
                rr = [r for run in runs for r in run if len(r['truth'])>=step]
                profiles.append(dict(split=split,arm=arm,step=step,n=len(rr),
                                     invalid=sum(not r['valid'] for r in rr),
                                     first_error=sum(r['first_error']==step for r in rr),
                                     correct=sum(r['valid'] and r['parsed'][step-1]==r['truth'][step-1] for r in rr),
                                     prefix_correct=sum(r['valid'] and r['parsed'][:step]==r['truth'][:step] for r in rr)))
            success = np.array([[a['final']*b['final'] for a,b in zip(run[::2],run[1::2])] for run in runs])
            methods[arm]=success
            for label,idx in parts.items():
                pairs = [(run[2*i],run[2*i+1]) for run in runs for i in idx]
                n = len(pairs)
                counts = sum(x['final']*y['final'] for x,y in pairs)
                assert counts==success[:,idx].sum()
                groups.append(dict(split=split,arm=arm,stratum=label,seeds=len(seeds),distinct_pairs=len(idx),
                                   seed_pair_count=n,pair_correct=counts,pair_acc=counts/n,
                                   strict_lt=sum(x['final'] for x,y in pairs),
                                   inclusive_le=sum(y['final'] for x,y in pairs),
                                   both_exact=sum(x['exact']*y['exact'] for x,y in pairs),
                                   invalid_answers=sum((not x['valid'])+(not y['valid']) for x,y in pairs)))
        for label,idx in parts.items():
            d=(methods['first_error'][:,idx]-methods['binary'][:,idx]).sum(axis=0)
            delta=100*d/len(SEEDS)
            ci=boot(delta[:,None])[:,0]
            diffs.append(dict(split=split,stratum=label,distinct_pairs=len(idx),net_count=int(d.sum()),
                              pos=int((d>0).sum()),neg=int((d<0).sum()),ties=int((d==0).sum()),
                              delta_pp=delta.mean(),lo_pp=ci[0],hi_pp=ci[1],
                              sign_flip_two_sided=signs(d.tolist()) if label=='all' else None))
    table('subgroups.csv',groups)
    table('sensitivity.csv',diffs)
    table('step_profile.csv',profiles)
    with (DEST/'examples.jsonl').open('w',encoding='utf-8',newline='\n') as fp:
        for row in examples:
            print(json.dumps(row,ensure_ascii=False),file=fp)


if __name__=='__main__':
    analyze()
