"""One greedy pass, fixed batches, no decoding of held-out data during training."""
import argparse,os,time
from pathlib import Path
import torch,peft,transformers as tr
from stage2.data import ROOT,load,read,write,sha
from experiment import generate,append,model_version,generation,tick,peak
from stage2.metrics import pair

J=ROOT/'jobs'
OLD={'E1':'binary','E2':'trace_scalar','E3':'step','E4':'first_error'}
def adapter(name):
    if name=='E0':return None
    arm,seed=name.split('-')
    if arm in OLD:
        return ROOT/'input'/'formal'/f'{OLD[arm]}-{seed}'/'adapter'
    return J/name/'adapter'
def evaluate(suite):
    plan=read(ROOT/'plan.json')
    assert sha(ROOT/'data/manifest.json')==plan['data_manifest']
    held=suite=='sealed'
    parts=plan['sealed'] if held else ['dev']
    models=plan['models']
    dest=ROOT/suite
    dest.mkdir(exist_ok=True)
    if held:
        for name in models:
            assert (ROOT/'dev'/name/'summary.json').exists()
        assert read(ROOT/'lock.json')['plan_sha']==sha(ROOT/'plan.json')
        for f,d in read(ROOT/'lock.json')['code'].items():assert sha(f)==d,f
    if all((dest/name/'summary.json').exists() for name in models):return
    start=tick()
    base=Path(os.environ['MODEL'])
    version=model_version(base)
    assert version==plan['model']
    tr.set_seed(42)
    tok=tr.AutoTokenizer.from_pretrained(base,padding_side='left',local_files_only=True)
    model=tr.AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16,device_map={'':0},
                local_files_only=True,attn_implementation='sdpa')
    cfg=generation(tok,False,model.generation_config.eos_token_id)
    size=plan['batch']
    datasets={p:load(p) for p in parts}
    print('loaded',suite,tick()-start,flush=True)
    for name in models:
        out=dest/name
        if (out/'summary.json').exists():continue
        t=tick()
        src=adapter(name)
        h=None
        if src:
            h=sha(src/'adapter_model.safetensors')
            if name.startswith('E'):
                assert h==plan['old'][src.parent.name]
            else:assert h==read(src.parent/'summary.json')['sha256']
            if isinstance(model,peft.PeftModel):
                model.load_adapter(str(src),adapter_name=name,is_trainable=False)
                model.set_adapter(name)
            else:
                model=peft.PeftModel.from_pretrained(model,str(src),adapter_name=name,is_trainable=False)
            assert model.active_adapter==name
        else:assert not isinstance(model,peft.PeftModel)
        model.eval()
        out.mkdir(exist_ok=True)
        write(out/'args.json',dict(name=name,sha256=h,base=version,plan=sha(ROOT/'plan.json'),script=sha(__file__),
             seed=42,prompts=size,parts=parts,config=cfg.to_dict()))
        results={}
        for part,qs in datasets.items():
            torch.cuda.reset_peak_memory_stats()
            tt=tick()
            path=out/(part+'.jsonl')
            completed=0
            if path.exists():
                # A restart can reuse complete batches. Never change pre-existing predictions.
                from stage2.data import lines
                existing=list(lines(path))
                completed=len(existing)
                assert completed==len(qs) or completed%size==0
                for q,r in zip(qs,existing,strict=False):
                    assert q['pair']==r['pair_id'] and q['op']==r['op'] and q['trace']==r['truth']
            tokens=0
            for j in range(completed,len(qs),size):
                batch=qs[j:j+size]
                rows=generate(model,tok,cfg,batch,0,version)
                for q,r in zip(batch,rows,strict=True):
                    r['pair_id']=q['pair']
                    tokens+=len(r['completion_ids'])
                append(path,rows)
            results[part]=dict(n=len(qs),new_tokens=tokens,prior_rows=completed,seconds=tick()-tt,
                               peak_gib=peak(),sha256=sha(path))
        write(out/'summary.json',dict(parts=results,total_s=tick()-t))
        print('DONE',suite,name,round(tick()-t,2),flush=True)
        from stage2.archive import package
        package(out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('suite',choices=['dev','sealed'])
    evaluate(p.parse_args().suite)
