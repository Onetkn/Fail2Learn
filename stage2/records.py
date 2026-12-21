"""Portable evidence set, independently verified against per-asset release manifests."""
import argparse,zipfile,hashlib
from functools import lru_cache
from pathlib import Path
from stage2.data import sha,read,ROOT
from stage2.archive import TAG
ARCHIVE=ROOT/'observations.zip'

@lru_cache(maxsize=1)
def expected():
    data=read(Path('checkpoints')/(TAG+'.json'))
    if len(data)!=77:raise ValueError('missing jobs')
    files={}
    for item in data:
        for name,h in item['files'].items():
            if name in files or not name.startswith(('stage2/compute/','stage2/dev/','stage2/jobs/','stage2/sealed/')):
                raise ValueError(name)
            if not Path(name).resolve().is_relative_to(ROOT.resolve()):raise ValueError(name)
            files[name]=h
    return files

def weight_sha(p):
    """A missing weight can be identified from the manifest, never claimed as read."""
    if p.is_file():return sha(p)
    return expected()[p.as_posix()]

def records(action):
    files={k:h for k,h in expected().items() if not k.endswith(('.safetensors','.pt'))}
    if action=='create':
        with zipfile.ZipFile(ARCHIVE,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for name,h in sorted(files.items()):
                if sha(name)!=h:raise ValueError(name)
                z.writestr(zipfile.ZipInfo(name),Path(name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    with zipfile.ZipFile(ARCHIVE) as z:
        if sorted(files)!=sorted(z.namelist()):raise ValueError('unexpected archive content')
        for name,h in files.items():
            b=z.read(name)
            if hashlib.sha256(b).hexdigest()!=h:raise ValueError(name)
            p=Path(name)
            if p.is_file():
                if sha(p)!=h:raise FileExistsError(p)
            elif action=='restore':
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f:f.write(b)
            else:raise FileNotFoundError(p)
    print(len(files),'raw evidence files verified. Weights and optimizer states are separate.',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['create','restore','verify'])
    records(p.parse_args().action)
