"""Post-hoc diagnostics only. Uses the locked, already scored endpoints."""
from collections import defaultdict
from statistics import mean
import csv
from stage2.analyze import DEST,simulate
from stage2.metrics import table

def readrows(name):
    with (DEST/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))

def main():
    outputs=[]
    gaps=[]
    shapes=[]
    for part in ['main','swap','minimum','maximum']:
        groups=defaultdict(dict)
        for r in readrows(part+'-pairs'):
            groups[r['arm'],r['seed']][r['id']]=r
        for a,b in [('E4','E1'),('R4','S1'),('R4','R1'),('R4','R3'),('R6','R3'),('R6','R4')]:
            for seed in ('42','43','44','pool'):
                l=[(groups[a,s][p],groups[b,s][p]) for s in (('42','43','44') if seed=='pool' else [seed]) for p in groups[a,s]]
                for x,y in l:assert x['truth']==y['truth'] and x['id']==y['id']
                better=[(x,y) for x,y in l if int(x['local'])>int(y['local'])]
                worse=[(x,y) for x,y in better if int(x['hit'])<int(y['hit'])]
                outputs.append(dict(part=part,left=a,right=b,seed=seed,n=len(l),local_better=len(better),
                    pair_worse=sum(int(x['hit'])<int(y['hit']) for x,y in l),
                    better_local_but_lost=len(worse),share_all=len(worse)/len(l),
                    share_local_wins=len(worse)/len(better) if better else None,
                    example_ids=' '.join(x['seed']+'/'+x['id'] for x,y in worse[:5])))
            if part=='main':
                for title,pos in [('early','1234'),('last','5')]:
                    def mat(arm):
                        return [[int(r['hit']) for r in groups[arm,s].values() if r['position'] in pos] for s in ['42','43','44']]
                    x,y=mat(a),mat(b)
                    gaps.append(dict(position=title,contrast=a+' - '+b,left_hits=sum(map(sum,x)),
                      right_hits=sum(map(sum,y)),opportunities=sum(map(len,x)),**simulate(x,y)))
        for (arm,seed),rs in groups.items():
            for step in range(1,6):
                cells=[(row,side) for row in rs.values() for side in [0,1]]
                for relation in ['all','before','boundary','after']:
                    selected=[(row,side) for row,side in cells if relation=='all' or ('before' if step<int(row['position']) else 'after' if step>int(row['position']) else 'boundary')==relation]
                    if not selected:continue
                    def successes(field):return sum(int(r[field].split('/')[side][step-1]) for r,side in selected)
                    shapes.append(dict(part=part,arm=arm,seed=seed,step=step,relative=relation,n=len(selected),
                      local=successes('local_bits'),state=successes('state_bits')))
    table(DEST/'discordance.csv',outputs)
    table(DEST/'last_position.csv',gaps)
    table(DEST/'step_profile.csv',shapes)
    runs=readrows('training')
    costs=[]
    for arm in ['S0','S1','R1','R4','R3','R6']:
        selected=[r for r in runs if r['model'].startswith(arm+'-') and r['source']=='phase2']
        def total(k):return sum(int(r[k] or 0) for r in selected)
        fields='prompts responses sampled train_actions train_prefix verifier nonzero_steps wrong eligible rescued last_rescued last_n last_pos positive drift drift_positive state_ok conflict back back_negative'.split()
        totals={k:total(k) for k in fields}
        def average(k):return mean(float(r[k]) for r in selected)
        costs.append(dict(arm=arm,n_runs=len(selected),mean_wall=average('wall_s'),mean_train=average('train_s'),
                          mean_sample_seconds=average('generation_s'),mean_update_seconds=average('update_s'),
                          peak_gib=max(float(r['peak_gib']) for r in selected),**totals))
    table(DEST/'by_method.csv',costs)
if __name__=='__main__':main()
