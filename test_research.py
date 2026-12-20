import unittest

import numpy as np
import torch

from credit import assign
from endpoints import literal_score, names, read, ROOT
from experiment import messages
from extra import numeric_advantages
from research import boot, comparison
from strata import signs, info
from test_credit import fixture, GOLD


class TestFormal(unittest.TestCase):
    def test_sensitivity_by_pair(self):
        self.assertEqual(signs([3, 3, 3, 0, 0]), .25)
        self.assertEqual(signs([1,-1]), 1.)
        self.assertEqual(signs([0]*10), 1.)

    def test_strata(self):
        for cutoff, expected in [(1,'min'),(2,'middle'),(8,'max')]:
            row = dict(code=f'for x in [8, 2, 1, 7]:\n    if x < {cutoff}:')
            self.assertEqual(info(row), (expected,4))

    def test_prompt_independent_of_truth(self):
        src = {'code':'print(1)'}
        self.assertEqual(messages(src,'plain'),messages(dict(src,trace=[42],pair='secret'),'plain'))
        p = read(ROOT/'protocol.json')
        self.assertEqual(len(names(p)),14)
        self.assertEqual(len(set(names(p))),14)

    def test_numeric_masks_only_fallback(self):
        g = fixture()
        assign(g,'trace_scalar',42)
        full = [r['token_adv'] for r in g]
        numeric_advantages(g,42)
        self.assertTrue(any(any(r['token_adv']) for r in g))
        self.assertTrue(any(a!=r['token_adv'] for a,r in zip(full,g)))
        for r,a in zip(g,full):
            self.assertEqual(r['token_adv'],[v if k>=0 else 0 for v,k in zip(a,r['token_steps'])])
        for g in (fixture(GOLD[:3]+['[7,7,9]']),fixture(GOLD[:3]+['abc'])):
            assign(g,'binary',42)
            old=[r['token_adv'] for r in g]
            numeric_advantages(g,42)
            self.assertEqual([r['token_adv'] for r in g],old)

    def test_external_literals(self):
        row={'input':'3','output':'[1,2]'}
        self.assertEqual(literal_score('assert f(3) == [1, 2]\n[/ANSWER]\nother',row)[1:],(True,True))
        self.assertEqual(literal_score('(1,2)',row)[1:],(True,False))
        for text in ('f(3)','x + x','[1,2', 'open("file")',''):
            self.assertFalse(literal_score(text,row)[1])

    def test_matched_resampling(self):
        a=np.array([[[1],[1],[0]],[[0],[1],[0]]], dtype=float)
        b=np.array([[[0],[1],[0]],[[1],[1],[0]]], dtype=float)
        r=list(comparison('fixed','toy',a,b,('pair_acc',)))[0]
        self.assertEqual((r['delta_pp'],r['lo_pp'],r['hi_pp']),(0.,0.,0.))
        self.assertEqual((r['wins'],r['losses']),(1,1))
        self.assertTrue((boot(np.ones((8,1)))==1).all())

    def test_supervised_direction(self):
        # At ratio=1 the scalar unit-advantage action gradient equals NLL's.
        from trainer import losses
        x=torch.randn(2,4,requires_grad=True)
        mask=torch.tensor([[True,True,False,False],[True,True,True,True]])
        a=losses(x,x.detach(),torch.ones_like(x),mask)[0].mean()
        b=-((x*mask).sum(1)/mask.sum(1)).mean()
        torch.testing.assert_close(torch.autograd.grad(a,x)[0],torch.autograd.grad(b,x)[0])


if __name__ == '__main__':
    unittest.main()
