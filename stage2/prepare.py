"""Stage the 11 original adapters from a restored workspace without modifying Phase 1."""
from pathlib import Path
import shutil
from stage2.data import ROOT,read,sha

def main():
    need=read(ROOT/'plan.json')['old']
    manifest={k:v for item in read('checkpoints/h800-study-v1.json') for k,v in item['files'].items()}
    for name,h in need.items():
        folder=Path('formal')/name/'adapter'
        assert manifest[(folder/'adapter_model.safetensors').as_posix()]==h
        for file in ['adapter_model.safetensors','adapter_config.json','README.md']:
            p=folder/file
            dest=ROOT/'input'/p
            if sha(p)!=manifest[p.as_posix()]:raise ValueError(p)
            if not dest.is_file():
                dest.parent.mkdir(parents=True,exist_ok=True)
                with p.open('rb') as src, dest.open('xb') as out:shutil.copyfileobj(src,out)
            if sha(dest)!=sha(p):raise FileExistsError(dest)
        print('verified',folder)
if __name__=='__main__':main()
