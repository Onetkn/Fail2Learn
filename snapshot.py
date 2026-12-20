"""Fetch or verify exactly the public ModelScope files listed in the run manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess

BASE = 'https://modelscope.cn/models/Qwen/Qwen2.5-Coder-7B-Instruct/resolve/master/'
MANIFEST = Path(__file__).parent/'results'/'modelscope-files.json'


def verify(folder, fetch=False):
    files = json.loads(MANIFEST.read_text(encoding='utf-8'))['Data']['Files']
    def check(item):
        name = item['Path']
        if name == '.gitattributes':
            return
        if not name or Path(name).name != name or name.startswith('.'):
            raise ValueError(name)
        path = folder/name
        target = path
        if fetch and not path.exists():
            target = folder/(name+'.download')
            subprocess.run(['curl', '-fsSL', '--retry', '5', '-C', '-',
                            BASE + name, '-o', str(target)], check=True)
        if target.stat().st_size != item['Size']:
            raise ValueError('Size mismatch: '+name)
        with target.open('rb') as f:
            sha = hashlib.file_digest(f, 'sha256').hexdigest()
        if sha != item['Sha256']:
            raise ValueError('Hash mismatch: '+name)
        if target != path:
            target.rename(path)
        print(sha, name, flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check, files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=os.environ.get('MODEL'))
    parser.add_argument('--fetch', action='store_true')
    args = parser.parse_args()
    if not args.model:
        parser.error('provide --model or set MODEL')
    folder = Path(args.model)
    if args.fetch:
        folder.mkdir(parents=True, exist_ok=True)
    verify(folder, args.fetch)
