"""Direct standardization across lengths and positions for the shared Phase 1 draws."""
from collections import Counter,defaultdict
import csv
from stage2.data import ROOT
from stage2.metrics import table

def main():
    d=ROOT/'offline'
    bycell=defaultdict(Counter)
    with (d/'columns.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            bycell[r['rule'],int(r['length']),int(r['position'])].update(
                {k:int(r[k]) for k in ('groups','varied','draws','digits','active','post_varied')})
    cells=[]
    aggregate=[]
    for rule in ['E3','E4','E6']:
        rate=0
        den=num=0
        for size in [3,4,5]:
            for k in range(1,size+1):
                c=bycell[rule,size,k]
                assert c['digits']>0
                density=c['active']*1000/c['digits']
                weight=1/(3*size)
                cells.append(dict(rule=rule,length=size,position=k,**c,per_1000=density,common_weight=weight))
                rate+=density*weight
                num+=c['active']
                den+=c['digits']
        aggregate.append(dict(rule=rule,active=num,digits=den,per_1000=1000*num/den,standardized=rate))
    table(d/'pooled_cells.csv',cells)
    table(d/'normalization.csv',aggregate)
    results=[]
    with (d/'pairs.csv').open(encoding='utf8') as f:
        groups=defaultdict(Counter)
        for r in csv.DictReader(f):
            for s in [r['seed'],'pool']:
                v=groups[r['arm'],s,r['split']]
                v['n']+=1
                v['all_slots']+=2*int(r['length'])
                v['valid_slots']+=int(r['valid'])*int(r['length'])
                v.update({k:int(r[k]) for k in ('covered','hit','local','state','post_n','post_ok','change','edge')})
        for (a,s,p),v in sorted(groups.items()):
            def rate(k,d):return v[k]/v[d] if v[d] else None
            results.append(dict(arm=a,seed=s,split=p,**v,pair=rate('hit','n'),coverage=rate('covered','n'),
                 local_valid=rate('local','valid_slots'),local_all=rate('local','all_slots'),
                 post_rate=rate('post_ok','post_n'),post_share=rate('post_n','all_slots'),
                 post_per_slot=rate('post_ok','all_slots'),both=rate('edge','n'),both_valid=rate('edge','covered'),
                 contrast=rate('change','n'),contrast_valid=rate('change','covered')))
    table(d/'coverage.csv',results)
if __name__=='__main__':main()
