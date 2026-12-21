"""Upload only finalized, verified archive pairs from the local mirror."""
import time,subprocess
from stage2.archive import EXPORT,upload,TAG
from stage2.data import ROOT,read,write,sha

def main():
    published=set()
    while True:
        complete=ROOT/'complete.json'
        items=[read(p) for p in sorted(EXPORT.glob('*.json'))]
        pending=[a for a in items if a['name'] not in published]
        if pending:
            try:upload(TAG,pending,EXPORT)
            except subprocess.CalledProcessError:
                print('GitHub connection failed. Retrying checked files.',flush=True)
                time.sleep(40)
                continue
            published.update(a['name'] for a in pending)
            print('GitHub',len(published),flush=True)
        if complete.exists() and len(published)==len(read(complete)['archives']):
            assert read(complete)['archives']=={p.name:sha(p) for p in EXPORT.glob('*.json')}
            write('checkpoints/'+TAG+'.json',items)
            print('Local and GitHub manifests complete',flush=True)
            return
        time.sleep(18)
if __name__=='__main__':main()
