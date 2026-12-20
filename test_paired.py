import copy
import json
from pathlib import Path
import tempfile
import unittest

from paired import compare, read_eval


class TestPaired(unittest.TestCase):
    def fixture(self, folder, truncated=False):
        meta = dict(action='eval', dataset='test', model_version='fixture', size=4,
                    generation={'do_sample':False}, dtype='fp32', attention='sdpa', dataset_hash='a')
        rows = [dict(pair_id=str(k//2), op=('<','<=')[k%2], prompt_id=k, prompt_ids=[k,7],
                     draw_id=0, truth=[1,k], decoded_text=json.dumps([1,k]),
                     truncated=(k==0 and truncated), model_version='fixture') for k in range(4)]
        (folder/'args.json').write_text(json.dumps(meta))
        (folder/'test.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
        return read_eval(folder)

    def test_pair_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.fixture(Path(tmp), True)
            b = self.fixture(Path(tmp))
            result = compare(a, b)
            self.assertEqual(result['pair_acc']['delta_pp'], 50.)
            self.assertEqual(result['pair_acc']['ci95_pp'], [0.,100.])
            self.assertEqual(result['final']['delta_pp'], 25.)
            self.assertEqual(compare(a, a)['pair_acc']['ci95_pp'], [0.,0.])
            for key in ('generation', 'dataset_hash', 'model_version'):
                bad = copy.deepcopy(b)
                bad[0][key] = None
                with self.assertRaises(ValueError):
                    compare(a, bad)
            b[1]['0','<']['truth'] = [3, 4]
            with self.assertRaises(ValueError):
                compare(a, b)
