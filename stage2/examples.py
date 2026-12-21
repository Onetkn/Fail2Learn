"""Find the first observed examples satisfying each named, auditable error condition."""
import csv,ast
from stage2.data import ROOT,write,lines,read,meta,load
from stage2.metrics import score,diff
from stage2.analyze import DEST

def main():
    questions={q['pair']+'/'+q['op']:q for q in load('newtrain')}
    cases=[]
    for seed in [42,43,44]:
        name=f'R6-{seed}'
        found=set()
        for num,r in enumerate(lines(ROOT/'jobs'/name/'draws.jsonl'),1):
            if r['branch']!='transition':continue
            st,lc,post=score(r['truth'],r['parsed'],r['s0'])
            for k,w in enumerate(r['step_adv']):
                condition=None
                if k==4 and not st[k] and lc[k] and w>0:condition='last_wrong_reward'
                if k>0 and not st[k-1] and st[k] and w<0:condition='corrected_penalty'
                if not condition or condition in found:continue
                found.add(condition)
                cases.append(dict(model=name,case=condition,line=num,group=r['group_id'],draw=r['draw_id'],
                       question=r['prompt_id'],code=questions[r['prompt_id']]['code'],position=k+1,
                       init=r['s0'],expected=r['truth'],parsed=r['parsed'],expected_deltas=diff(r['truth'],r['s0']),
                       actual_deltas=diff(r['parsed'],r['s0']),advantage=r['step_adv']))
            if len(found)==2:break
    write(DEST/'risk_examples.json',cases)
    sets={}
    for part in ['main','swap']:
        with (DEST/(part+'-pairs.csv')).open(encoding='utf8') as f:
            sets[part]={(r['arm'],r['seed'],r['id']):r for r in csv.DictReader(f)}
    observations=[]
    for left,right,part,label in [('R6','R3','main','local_win_pair_loss'),('R4','S1','main','sft_wins'),
              ('R4','R1','main','process_wins'),('S1','S1','swap','equivalent_rewrite_loses')]:
        for (a,s,i),r in sets['main'].items():
            if a!=left:continue
            other=sets[part][right,s,i]
            if label=='local_win_pair_loss' and int(other['local'])>=int(r['local']):continue
            if (r['hit'],other['hit'])!=(('1','0') if label in ['process_wins','equivalent_rewrite_loses'] else ('0','1')):continue
            observations.append(dict(tag=label,id=i,seed=s,truth=ast.literal_eval(r['truth']),initial=r['init'],
                    left=left,right=right,right_part=part,left_out=ast.literal_eval(r['pred']),
                    right_out=ast.literal_eval(other['pred']),left_delta_correct=r['local'],right_delta_correct=other['local']))
            break
    write(DEST/'evaluation_examples.json',observations)
if __name__=='__main__':main()
