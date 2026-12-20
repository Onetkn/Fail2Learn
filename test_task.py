import contextlib
import io
import json
import random
import unittest
from task import evaluate, make_data, score, summarize
from run import group_rewards
from compare import compare


class TestTrace(unittest.TestCase):
    def test_oracle(self):
        # Only run the fixed program template created in memory by make_data().
        # No model response, disk input or arbitrary user code enters this check.
        data = make_data()
        self.assertEqual(data, make_data())
        seen = set()
        for name, rows in data.items():
            for r in rows:
                output = []
                exec(r['code'], {'__builtins__': {}, 'print': output.append})
                self.assertEqual(output, r['trace'])
                key = r['code'].replace('<=','<')
                if name not in ('test','long') or r['op'] == '<':
                    self.assertNotIn(key, seen)
                    seen.add(key)
            if name in ('test','long'):
                for a,b in zip(rows[::2],rows[1::2]):
                    self.assertEqual(a['code'].replace(' < ',' <= '), b['code'])
                    self.assertNotEqual(a['trace'][-1],b['trace'][-1])

    def test_parser(self):
        for t in ('[true,2,3]', '[1,2,3.0]', 'abc [1,2,3]', '[1,2,3,4]', '[1,3]', '1', '{}'):
            self.assertEqual(score(t,[1,2,3])['valid'],0)
        self.assertEqual(score('[1,2,0]',[1,2,3])['partial'],1.)
        self.assertEqual(score('[0,0,3]',[1,2,3])['partial'],0.)

    def test_rewards(self):
        items = ['[1,2,0]', '[1,8,0]', '[7,8,0]', '[1,2,4]']
        texts = items + items[:3] + ['[1,2,3]'] + ['[0,0,3]']*4 + ['invalid']*4
        def arm(mode):
            logs = []
            vals = group_rewards(texts, [[1,2,3]]*16, [i//4 for i in range(16)], mode,
                                 random.Random(42),logs.append)
            self.assertEqual(logs[0]['all_wrong'],2)
            self.assertEqual(logs[0]['recovered'],1)
            self.assertEqual(logs[0]['active_binary'],0.25)
            self.assertEqual(logs[0]['active_fallback'],0.5)
            return vals
        a, b, c = map(arm,['binary','fallback','shuffle'])
        self.assertEqual(a[:4],[0]*4)
        self.assertEqual(b[:4],[1,.5,0,1])
        self.assertEqual(a[4:],b[4:])
        self.assertEqual(sorted(c[:4]),sorted(b[:4]))
        self.assertEqual(c[4:],b[4:])
        self.assertEqual(arm('dense')[0],0.25)
        with self.assertRaises(AssertionError):
            group_rewards(items, [[1,2,3]]*4, [0,0,1,1], 'binary', None, None)

    def test_metrics(self):
        rows = make_data()['test'][:4]
        for i,r in enumerate(rows):
            r['prompt'] = r['question']
            r.update(score(json.dumps(r['trace']) if i else 'invalid', r['trace']))
        summary = evaluate(rows)
        self.assertEqual(summary['final'],.75)
        self.assertEqual(summary['pair_acc'],.5)
        a = {(r['pair'],r['op']):r for r in rows}
        with contextlib.redirect_stdout(io.StringIO()) as f:
            compare(a,a,100)
        self.assertEqual(f.getvalue().count('+0.00 pp'),4)


if __name__ == '__main__':
    unittest.main()
