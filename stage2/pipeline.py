"""Sequential one-GPU pipeline. Every trained adapter and evaluation is packaged separately."""
import os,sys,subprocess,time,shutil
from pathlib import Path
from stage2.data import ROOT,sha,read,write
from stage2.archive import package,EXPORT
from experiment import append
J=ROOT/'jobs'
L=ROOT/'compute'
def run(label,*args):
    start=time.time()
    with (L/(label+'.log')).open('a',encoding='utf8') as f:
        status=subprocess.call([sys.executable,'-u',*args],stdout=f,stderr=subprocess.STDOUT)
    append(L/'timing.jsonl',[dict(job=label,begin=start,end=time.time(),wall_s=time.time()-start,status=status)])
    if status:raise RuntimeError(f'{label}, see {L}/{label}.log')
def prepare(plan):
    a=J/'S0-42'
    src=ROOT/'input/formal/sft-42/adapter'
    if sha(src/'adapter_model.safetensors')!=plan['old']['sft-42']:raise ValueError('S0-42')
    if not (a/'summary.json').is_file():
        shutil.copytree(src,a/'adapter',dirs_exist_ok=True)
        write(a/'args.json',dict(source='formal/sft-42',seed=42,reused=True,plan=sha(ROOT/'plan.json')))
        write(a/'summary.json',dict(sha256=sha(a/'adapter/adapter_model.safetensors'),reused=True))
    package(a)
def main():
    L.mkdir(exist_ok=True)
    J.mkdir(exist_ok=True)
    plan=read(ROOT/'plan.json')
    assert sha(ROOT/'plan.json')==read(ROOT/'lock.json')['plan_sha']
    for p,h in read(ROOT/'lock.json')['code'].items():assert sha(p)==h,p
    # The other cold starts are independent of the previous H800's SFT files.
    have_42=(ROOT/'input/formal/sft-42/adapter/adapter_model.safetensors').is_file()
    for seed in (plan['seeds'] if have_42 else [43,44,42]):
        if seed==42:prepare(plan)
        for arm in plan['jobs']:
            label=f'{arm}-{seed}'
            out=J/label
            if not (out/'summary.json').is_file():
                print(time.ctime(),label,flush=True)
                run(label,'-m','stage2.train',arm,str(seed))
            assert sha(out/'adapter/adapter_model.safetensors')==read(out/'summary.json')['sha256']
            package(out)
    for mode in ['dev','sealed']:
        print(time.ctime(),mode,flush=True)
        run(mode,'-m','stage2.evaluate',mode)
        for name in plan['models']:package(ROOT/mode/name)
    print('GPU_DONE',time.ctime(),flush=True)
    package(L)
    write(ROOT/'complete.json',dict(archives={f.name:sha(f) for f in sorted(EXPORT.glob('*.json'))},
                                    time=time.time(),plan=sha(ROOT/'plan.json')))
if __name__=='__main__':main()
