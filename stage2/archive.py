"""Versioned, checksummed archives. Upload from a trusted workstation, not the GPU."""
import argparse,hashlib,json,subprocess,zipfile,re
from pathlib import Path
from stage2.data import ROOT,sha,read,write
EXPORT=ROOT/'exports'
REPO='Onetkn/Fail2Learn'
TAG='phase2-h800-v1'

def package(d):
    EXPORT.mkdir(exist_ok=True)
    target=EXPORT/f'{d.parent.name}-{d.name}.zip'
    if target.with_suffix('.json').exists():
        assert sha(target)==read(target.with_suffix('.json'))['sha256']
        return
    files={p.as_posix():sha(p) for p in sorted(d.rglob('*')) if p.is_file()}
    tmp=target.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in files:z.write(p,p)
    tmp.replace(target)
    item=dict(name=target.name,bytes=target.stat().st_size,sha256=sha(target),files=files)
    write(tmp,item)
    tmp.replace(target.with_suffix('.json'))
    print('BACKUP',target.name,item['bytes'],flush=True)

def verify(archive,item,restore=False,root=Path('.')):
    if archive.name!=item['name'] or sha(archive)!=item['sha256']:raise ValueError(archive)
    base=root.resolve()
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist())!=sorted(item['files']):raise ValueError('inventory mismatch')
        for p,h in item['files'].items():
            dest=(root/p).resolve()
            if not dest.is_relative_to(base) or not p.startswith(('stage2/','formal/','runs/')):
                raise ValueError(p)
            b=z.read(p)
            if hashlib.sha256(b).hexdigest()!=h:raise ValueError(p)
            if restore:
                if dest.is_file():
                    if sha(dest)!=h:raise FileExistsError(dest)
                else:
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with dest.open('xb') as f:f.write(b)

def gh(*args):
    return subprocess.check_output(['gh',*args,'-R',REPO],text=True,encoding='utf8')
def upload(tag,items,path):
    # Only release to this private repo. Never replace assets with different bytes.
    if subprocess.check_output(['gh','repo','view',REPO,'--json','visibility','--jq','.visibility'],text=True).strip()!='PRIVATE':
        raise RuntimeError('unexpected visibility')
    def index():return {a['name']:a['digest'] for a in json.loads(gh('release','view',tag,'--json','assets'))['assets']}
    seen=index()
    for a in items:
        name=a['name']
        f=path/name
        verify(f,a)
        if name not in seen:gh('release','upload',tag,str(f))
        elif seen[name]!='sha256:'+a['sha256']:raise FileExistsError(name)
    seen=index()
    for a in items:
        if seen.get(a['name'])!='sha256:'+a['sha256']:raise ValueError(a['name'])
    print('Verified GitHub assets',len(items),flush=True)
def restore(tag,pattern):
    path=EXPORT/tag
    path.mkdir(exist_ok=True,parents=True)
    manifest=read(Path('checkpoints')/(tag+'.json'))
    chosen=[a for a in manifest if re.fullmatch(pattern,a['name'])]
    if not chosen:raise ValueError('no matching checkpoint')
    for a in chosen:
        f=path/a['name']
        if not f.is_file():gh('release','download',tag,'--pattern',a['name'],'--dir',str(path))
        verify(f,a,True)
        print('Restored',f.name,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['restore','upload'])
    p.add_argument('--tag',choices=['h800-study-v1',TAG],default=TAG)
    p.add_argument('--match',default='.*')
    args=p.parse_args()
    if args.action=='restore':restore(args.tag,args.match)
    elif args.tag==TAG:
        items=[read(p) for p in sorted(EXPORT.glob('*.json')) if re.fullmatch(args.match,p.with_suffix('.zip').name)]
        if not items:raise ValueError('no items')
        upload(TAG,items,EXPORT)
    else:p.error('previous release is frozen')
