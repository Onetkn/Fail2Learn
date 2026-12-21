import unittest
from stage2.metrics import pair,score,advantage
from stage2.data import build,meta,key
from task import make_data
from collections import Counter

class TestStudy(unittest.TestCase):
    def check_score(self,pred,st,lc,post):
        result=score([2,5,9],pred,0)
        self.assertEqual([''.join(str(int(v)) for v in a) for a in result],[st,lc,post])
    def test_drift(self):self.check_score([2,6,10],'100','101','001')
    def test_corrected(self):self.check_score([2,6,9],'101','100','001')
    def test_shift(self):self.check_score([3,6,10],'000','011','011')
    def test_test8(self):
        q=make_data()['test'][16:18]
        self.assertEqual([a['trace'] for a in q],[[6,13,16,20],[2,9,12,16]])
        r=pair(q,[dict(valid=1,parsed=q[0]['trace'])]*2)
        self.assertEqual((r['change'],r['edge'],r['local_bits']),(0,0,'1111/0111'))
    def test_boundary_accident_and_invalid(self):
        q=make_data()['test'][16:18]
        r=pair(q,[dict(valid=1,parsed=[v+1 for v in a['trace']]) for a in q])
        self.assertEqual((r['change'],r['edge']),(1,0))
        r=pair(q,[dict(valid=0,parsed=None)]*2)
        self.assertEqual((r['hit'],r['covered'],r['local'],r['same']),(0,0,0,0))
    def test_data(self):
        parts=build()
        seen={key(r) for s in make_data().values() for r in s}
        for part,rs in parts.items():
            if part=='swap':
                for q,r in zip(parts['main'],rs):
                    self.assertEqual((key(q),q['trace']),(key(r),r['trace']))
                    self.assertEqual(r['op'],{'<':'>=','<=':'>'}[q['op']])
                continue
            counter=Counter()
            for r in rs[::1 if part=='newtrain' else 2]:
                self.assertNotIn(key(r),seen)
                seen.add(key(r))
                m=meta(r)
                counter[m['position'],m['rank'],m['direction']]+=1
                self.assertEqual(len(set(m['xs'])),5)
                if part in ['main','newtrain','dev']:
                    self.assertIn(m['rank'],[2,3,4])
                    for op in ['<','<=']:
                        self.assertEqual(len({(x<m['c'] or (op=='<=' and x==m['c'])) for x in m['xs']}),2)
            if part=='main':self.assertEqual((len(counter),set(counter.values())),(30,{40}))
    def test_e6(self):
        g=[dict(draw_id=i,group_id='a',truth=[2,5,9],s0=0,parsed=y,final=0,valid=1,truncated=False,
                aligned=True,completion_ids=[1,2,3,4],token_steps=[0,1,2,-1])
           for i,y in enumerate([[3,6,10],[2,6,11],[3,5,11],[1,4,8]])]
        c=advantage(g,'R6',42)
        self.assertTrue(c.tokens[0][2]>0 and c.tokens[2][1]<0)
        self.assertTrue(all(t[-1]==0 for t in c.tokens))
        self.assertTrue(all(t[2]==0 for t in advantage(g,'R3',42).tokens))
        g[1]['aligned']=False
        self.assertEqual(advantage(g,'R6',42).branch,'unaligned')
        g[1]['final']=1
        self.assertEqual(advantage(g,'R6',42).branch,'binary')
