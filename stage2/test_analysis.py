from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile
from stage2.archive import verify
from stage2.data import sha
from stage2.analyze import metrics,rewrite,simulate
import hashlib
from stage2.metrics import pair
from stage2.data import load

class TestEvaluation(TestCase):
    def test_inference_unit(self):
        x=simulate([[0,1],[1,1],[1,0]],[[1,0],[1,1],[0,1]])
        self.assertEqual((x['n'],x['ties'],x['lo_pp'],x['hi_pp']),(2,2,0.,0.))
    def test_invalid_and_denominators(self):
        q=load('main')[:2]
        yes=dict(parsed=q[0]['trace'],valid=True)
        a=pair(q,[yes,dict(parsed=None,valid=False)])
        b=pair(q,[dict(parsed=x['trace'],valid=True) for x in q])
        m=metrics([a,b])
        self.assertEqual((m['local'],m['local_valid'],m['coverage'],m['pair_acc']),(.75,1.,.5,.5))
        result=list(rewrite([a],[b]))
        self.assertEqual((result[0]['swap_only'],result[1]['both'],result[1]['swap_only']),(1,1,1))
    def test_archive_roundtrip(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            p=root/'job.zip'
            member='stage2/jobs/S1-42/args.json'
            with ZipFile(p,'w') as z:z.writestr(member,b'{}')
            spec=dict(name=p.name,sha256=sha(p),files={member:hashlib.sha256(b'{}').hexdigest()})
            verify(p,spec,True,root)
            self.assertEqual((root/member).read_bytes(),b'{}')
            (root/member).write_bytes(b'local edit')
            with self.assertRaises(FileExistsError):verify(p,spec,True,root)
            with self.assertRaises(ValueError):verify(p,dict(spec,sha256='wrong'))
            with ZipFile(p,'w') as z:z.writestr('../outside',b'xxx')
            with self.assertRaises(ValueError):
                verify(p,dict(name=p.name,sha256=sha(p),files={'../outside':hashlib.sha256(b'xxx').hexdigest()}),True,root)
    def test_frozen_inputs(self):
        from stage2.data import read
        lock=read('stage2/lock.json')
        self.assertEqual(lock['plan_sha'],sha('stage2/plan.json'))
        for f,h in lock['code'].items():self.assertEqual(sha(f),h)
        self.assertEqual(read('stage2/plan.json')['data_manifest'],sha('stage2/data/manifest.json'))
        for part in read('stage2/data/manifest.json')['splits']:load(part)
