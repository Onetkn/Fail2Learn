import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import torch

from alignment import annotate, map_offsets, parse
from credit import MODES, assign, compute, grouped, zscore
from diagnose import diagnose, load
from trainer import action_logp, losses, pack


GOLD = ['[2,5,8]', '[2,6,10]', '[2,4,8]', '[3,6,10]']


class CharTokenizer:
    is_fast = True

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))

    def __call__(self, text, **kwargs):
        from types import SimpleNamespace
        return SimpleNamespace(input_ids=list(map(ord, text)),
                               offset_mapping=[(j, j+1) for j in range(len(text))])


def fixture(texts=GOLD, truth=None, gid='a'):
    truth = truth or [2, 5, 9]
    return [dict(group_id=gid, prompt_id=gid, prompt_ids=[1, 2], draw_id=j, truth=truth,
                 **annotate(CharTokenizer(), list(map(ord, t)) + [3, 0, 0], [3], truth))
            for j, t in enumerate(texts)]


class TestCredit(unittest.TestCase):
    def test_gold(self):
        g = fixture()
        self.assertEqual([r['first_error'] for r in g], [3, 2, 2, 1])
        binary, scalar, step, first, _ = [compute(g, m) for m in MODES]
        self.assertTrue(all(t.count_nonzero() == 0 for t in binary.tokens))
        torch.testing.assert_close(scalar.scalar, torch.tensor([1.414, 0., 0., -1.414]),
                                   rtol=0, atol=.001)
        self.assertEqual(first.mask.int().tolist(), [[1,1,1], [1,1,0], [1,1,0], [1,0,0]])
        torch.testing.assert_close(first.steps, torch.tensor([[.577, 1.414, 0], [.577, -.707, 0],
                                    [.577, -.707, 0], [-1.732, 0, 0]]), rtol=0, atol=.001)
        self.assertFalse(torch.equal(step.steps, first.steps))
        self.assertEqual(diagnose(g)['modes']['first_error']['recovered'], 1)
        self.assertEqual(first.tokens[0][-1], 0)

    def test_shuffle(self):
        g = fixture(GOLD[:3] + ['[3,5,10]'])
        state = random.getstate()
        step, first, shuffled = [compute(g, m) for m in MODES[2:]]
        self.assertEqual(state, random.getstate())
        self.assertGreater(step.steps[3, 1], 0)
        self.assertEqual(first.steps[3, 1], 0)
        self.assertTrue(torch.equal(first.mask, shuffled.mask))
        for c in (step, first, shuffled):
            self.assertTrue(c.steps.isfinite().all())
            self.assertTrue((c.steps.sum(0).abs() < 1e-6).all())
            self.assertFalse(c.steps[~c.mask].any())
            self.assertFalse(c.steps[:, -1].any())
        for k, keep in enumerate(first.mask.T):
            self.assertTrue(torch.equal(first.steps[keep,k].sort().values,
                                        shuffled.steps[keep,k].sort().values))

    def test_common_gate(self):
        self.assertFalse(zscore(torch.tensor([1.])).any())
        for group in (fixture(['[0,0,9]']*4), fixture(GOLD[:3] + ['[2,5,9]']),
                      fixture(['bad']*3 + ['[2,5,9]']), fixture(['bad']*3 + [GOLD[0]])):
            expected = compute(group, 'binary')
            for m in MODES:
                c = compute(group, m)
                for a, b in zip(expected.tokens, c.tokens):
                    torch.testing.assert_close(a, b)
        self.assertIsNone(diagnose(fixture(['[0,0,9]']*4))['modes']['step']['recovery_rate'])
        same = fixture(['[0,5,8]', '[0,6,8]']*2)
        self.assertFalse(compute(same, 'first_error').steps.any())
        self.assertTrue(compute(same, 'step').steps.any())

    def test_alignment_and_truncation(self):
        g = fixture(['[ -12, 5, 8]'] + GOLD[1:], truth=[-12,5,9])
        self.assertEqual(g[0]['step_lengths'], [3,1,1])
        a = compute(g, 'first_error').tokens[0]
        self.assertTrue((a[2:5] == a[2]).all() and a[2] > 0)
        self.assertEqual(a[0], 0)
        for offsets in ([(1,4)], [(1,2)]):
            with self.assertRaises(ValueError):
                map_offsets('[2,5]', offsets, 2)
        g[0]['aligned'] = False
        self.assertEqual(compute(g, 'step').branch, 'unaligned')
        g[0].update(annotate(CharTokenizer(), list(map(ord, '[-12,5,9]')), [3], g[0]['truth']))
        self.assertEqual(g[0]['invalid_reason'], 'truncated')
        self.assertFalse(g[0]['final'])
        for m in MODES[1:]:
            self.assertEqual(compute(g, m).branch, 'invalid_or_truncated')
        for t in ('[true,2]', '[1,2.0]', '[1]', '[1,2] [1]', '{}', 'a[1,2]', '[-01,2]'):
            self.assertFalse(parse(t, [1,2])['valid'])

    def test_groups(self):
        rows = fixture() + fixture(['[1,2,3,4]', '[1,0,3,4]']*2, [1,2,3,5], 'b')
        assign(rows, 'first_error', 42)
        expected = {(r['group_id'], r['draw_id']): r.pop('token_adv') for r in rows}
        random.Random(5).shuffle(rows)
        assign(rows, 'first_error', 42)
        for r in rows:
            self.assertEqual(expected[r['group_id'], r['draw_id']], r['token_adv'])
        bad = fixture()
        for k, v in [('truth', [2,5,2]), ('prompt_id', 'b'), ('draw_id', 2), ('group_id', 7)]:
            with self.assertRaises(ValueError):
                list(grouped([dict(bad[0], **{k:v})] + bad[1:]))

    def test_legacy(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'dev.jsonl'
            p.write_text('\n'.join(json.dumps(dict(pair='a', trace=[2,5,9], response=s))
                                   for s in GOLD))
            report = diagnose(load(p))
            self.assertEqual(report['modes']['first_error']['pre_alignment_active'], 1)
            self.assertIsNone(report['modes']['first_error']['recovered'])
            self.assertFalse(report['token_evidence'])


class TestLoss(unittest.TestCase):
    def test_causal_shift_padding(self):
        rows = [dict(prompt_ids=[4,3], completion_ids=[2,0], token_adv=[1.,0.]),
                dict(prompt_ids=[3], completion_ids=[1], token_adv=[-1.])]
        x, acts, mask, adv = pack(rows, 0, 'cpu')
        self.assertEqual(x['position_ids'].tolist(), [[0,1,2,3], [0,0,1,1]])
        self.assertEqual(x['attention_mask'].tolist(), [[1,1,1,1],[0,1,1,0]])
        logits = torch.zeros(2,4,5)
        logits[0,1,2] = logits[0,2,0] = logits[1,1,1] = 30.
        logp = action_logp(logits.requires_grad_(), acts)
        self.assertTrue((logp[mask].abs() < 1e-5).all())
        self.assertEqual(mask.tolist(), [[True,True],[True,False]])
        self.assertEqual(adv[1,1], 0)

    def test_gradient_and_microbatch(self):
        x = torch.zeros(3, 4, requires_grad=True)
        adv = torch.tensor([[1.,-1.,0.,2.]]*3, requires_grad=True)
        old = torch.zeros_like(x, requires_grad=True)
        mask = torch.tensor([[True,True,True,False]]*3)
        l, ratio = losses(x, old, adv, mask)
        self.assertTrue((ratio == 1).all())
        l.mean().backward()
        self.assertIsNone(old.grad)
        self.assertIsNone(adv.grad)
        ref = x.grad.clone()
        torch.testing.assert_close(ref[0], torch.tensor([-1/9,1/9,0.,0.]))
        x.grad = None
        for sl in (slice(0,2), slice(2,3)):
            (losses(x[sl],old[sl],adv[sl],mask[sl])[0].sum()/3).backward()
        torch.testing.assert_close(x.grad, ref)


if __name__ == '__main__':
    unittest.main()
