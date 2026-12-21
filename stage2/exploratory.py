"""Descriptive follow-up after opening the evaluation. Not a change to the registered primary comparison."""
from collections import defaultdict
from stage2.supplement import readrows
from stage2.analyze import DEST,simulate
from stage2.metrics import table
import numpy as np

def main():
    comparisons=[]
    profiles=[]
    for part in ['main','swap','minimum','maximum']:
        groups=defaultdict(list)
        for r in readrows(part+'-pairs'):groups[r['arm'],r['seed']].append(r)
        for a,b in [('R6','S1'),('R6','R4')]:
            for k,scale in [('hit',1),('edge',1),('singles',2),('local',10),('exact',2)]:
                def mat(arm):
                    return np.asarray([[int(r[k]) for r in groups[arm,str(s)]] for s in [42,43,44]])/scale
                x,y=mat(a),mat(b)
                for seed in ['42','43','44']:
                    assert [r['id'] for r in groups[a,seed]]==[r['id'] for r in groups[b,seed]]
                comparisons.append(dict(part=part,contrast=a+' - '+b,metric=k,left=x.mean(),right=y.mean(),
                                        **simulate(x,y)))
        for a in ['E1','E4','S0','S1','R1','R3','R4','R6']:
            rows=sum([groups[a,str(s)] for s in [42,43,44]],[])
            bins=defaultdict(lambda:[0,0,0])
            for r in rows:
                pos=int(r['position'])
                for st,lc in zip(r['state_bits'].split('/'),r['local_bits'].split('/')):
                    for step,(state,local) in enumerate(zip(st,lc),1):
                        for key in [str(step),'before' if step<pos else 'after' if step>pos else 'equal']:
                            v=bins[key]
                            v[0]+=1
                            v[1]+=int(state)
                            v[2]+=int(local)
            for k,(n,state,local) in sorted(bins.items()):
                profiles.append(dict(part=part,arm=a,subset=k,n=n,state=state,local=local,
                                     state_acc=state/n,local_acc=local/n))
    table(DEST/'exploratory.csv',comparisons)
    table(DEST/'phase_profile.csv',profiles)
if __name__=='__main__':main()
