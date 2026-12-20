"""Archive formal evidence separately from the large LoRA checkpoints, verify backups."""
import argparse
import hashlib
from pathlib import Path
import json
from zipfile import ZIP_DEFLATED,ZipFile

R = Path('formal')
M = R/'manifest.sha256'
Z = R/'records.zip'


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def paths(training_only):
    protocol = json.loads((R/'protocol.json').read_text(encoding='utf-8'))
    roots = [R/f'{arm}-{seed}' for seed,arms in protocol['train']['seeds'].items() for arm in arms]
    for run in roots:
        assert (run/'adapter'/'adapter_model.safetensors').is_file()
        assert json.loads((run/'summary.json').read_text())['steps']==120
    if not training_only:
        for mode, count in [('synthetic',2*(len(roots)+1)),('crux',len(protocol['crux']['models']))]:
            suite=R/mode
            assert len(list(suite.glob('*/summary.json')))==count
            roots.append(suite)
    return sorted(p for folder in roots for p in folder.rglob('*') if p.is_file())


def create(training_only):
    fs = paths(training_only)
    if training_only:
        out=R/'trained.sha256'
    else:
        with ZipFile(Z,'w',compression=ZIP_DEFLATED,compresslevel=4) as archive:
            for path in fs:
                if path.suffix in ('.json','.jsonl'):
                    archive.write(path, path.as_posix())
        fs.append(Z)
        out=M
    out.write_bytes(''.join(f'{digest(p)}  {p.as_posix()}\n' for p in fs).encode())
    print('Hashed',len(fs),'files',out)


def verify(training_only, records_only=False):
    path=R/'trained.sha256' if training_only else M
    rows=[line.split('  ',1) for line in path.read_text().splitlines()]
    expected={fname:h for h,fname in rows}
    if records_only:
        required = {p for p in expected if p.endswith(('.json','.jsonl'))}
        expected = {k:v for k,v in expected.items() if k in required or k==Z.as_posix()}
    else:
        required = {p.as_posix() for p in paths(training_only)}
    if not training_only:
        required.add(Z.as_posix())
    assert required==set(expected), required.symmetric_difference(expected)
    for name in sorted(required):
        if digest(Path(name))!=expected[name]:
            raise ValueError('hash mismatch '+name)
    if not training_only:
        with ZipFile(Z) as archive:
            assert {p for p in required if p.endswith(('.json','.jsonl'))}==set(archive.namelist())
            for name in archive.namelist():
                assert hashlib.sha256(archive.read(name)).hexdigest()==expected[name]
    print('All',len(required),'files matched, including',len([n for n in required if n.endswith('.safetensors')]),'adapters')


def restore():
    """Rebuild only the raw data files in a code-only checkout. Never overwrite edits."""
    lines = M.read_text(encoding='utf-8').splitlines()
    expected = {f:h for h,f in (row.split('  ',1) for row in lines)}
    if digest(Z) != expected[Z.as_posix()]:
        raise ValueError('unexpected evidence archive')
    root = R.resolve()
    with ZipFile(Z) as archive:
        paths = {f for f in expected if f.endswith(('.json','.jsonl'))}
        if set(archive.namelist()) != paths:
            raise ValueError('unexpected archive members')
        for name in sorted(paths):
            target = Path(name)
            if not target.resolve().is_relative_to(root):
                raise ValueError(name)
            if target.exists():
                if digest(target)!=expected[name]:
                    raise FileExistsError('local record differs: '+name)
                continue
            data = archive.read(name)
            if hashlib.sha256(data).hexdigest()!=expected[name]:
                raise ValueError('record digest mismatch: '+name)
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as fp:
                fp.write(data)
    verify(False, records_only=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['create','verify','restore'])
    p.add_argument('--training-only',action='store_true')
    p.add_argument('--records-only',action='store_true')
    args=p.parse_args()
    if args.records_only and (args.action!='verify' or args.training_only):
        p.error('use verify --records-only')
    if args.action=='restore':
        if args.training_only:
            p.error('restore always restores the full record set')
        restore()
    elif args.action=='verify':
        verify(args.training_only, args.records_only)
    else:
        create(args.training_only)
