"""One endpoint per invocation. Reuse the original tokenization, actors and update."""
from pathlib import Path
import argparse, json, os, random, platform, time
import torch
import transformers as tr
import peft
from task import make_data
from experiment import append, digest, generate, generation, model_version, tick, peak
from extra import teachers,supervise
from trainer import update
from stage2.data import load,sha,read,meta,write,ROOT
from stage2.metrics import assign

J=ROOT/'jobs'
def launch(arm,seed):
    begin=tick()
    protocol=read(ROOT/'plan.json')
    assert seed in protocol['seeds'] and arm in protocol['jobs']
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    tr.set_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    out=J/f'{arm}-{seed}'
    base=Path(os.environ['MODEL'])
    version=model_version(base)
    assert version==protocol['model']
    assert sha(ROOT/'data/manifest.json')==protocol['data_manifest']
    cfg_sft=arm in ('S0','S1')
    data=make_data()['train'] if arm=='S0' else load('newtrain')
    batch=protocol['prompts']
    steps=protocol['steps']
    order=random.Random(seed).sample(data,len(data))[:batch*steps]
    assert len(order)==batch*steps
    tok=tr.AutoTokenizer.from_pretrained(base,padding_side='left',local_files_only=True)
    init=tr.AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16,device_map={'':0},
               local_files_only=True,attn_implementation='sdpa')
    cfg=generation(tok,True,init.generation_config.eos_token_id)
    starting=None
    if arm=='S0':
        assert seed!=42
        conf=peft.LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,bias='none',task_type='CAUSAL_LM',
                             target_modules=['q_proj','k_proj','v_proj','o_proj'])
        model=peft.get_peft_model(init,conf)
    else:
        src=J/f'S0-{seed}'/'adapter'
        starting=sha(src/'adapter_model.safetensors')
        assert read(src.parent/'summary.json')['sha256']==starting
        model=peft.PeftModel.from_pretrained(init,str(src),is_trainable=True)
    params=[p for p in model.parameters() if p.requires_grad]
    assert len(params)>0 and all('lora_' in n for n,p in model.named_parameters() if p.requires_grad)
    opt=torch.optim.AdamW(params,lr=5e-6,weight_decay=0.)
    assert not opt.state
    out.mkdir(parents=True,exist_ok=False)
    metadata=dict(arm=arm,seed=seed,steps=steps,prompts=batch,draws=1 if cfg_sft else 4,micro=32,
       model_version=version,initial_sha256=starting,order_sha256=digest([q['pair'] for q in order]),
       data_sha256=digest(data),plan=sha(ROOT/'plan.json'),generation=None if cfg_sft else cfg.to_dict(),
       torch=torch.__version__,transformers=tr.__version__,peft=peft.__version__,gpu=torch.cuda.get_device_name(),
       python=platform.python_version(),optimizer='AdamW',lr=5e-6,weight_decay=0.,params=sum(p.numel() for p in params),
       script=sha(__file__),init_s=tick()-begin)
    write(out/'args.json',metadata)
    start=tick()
    allstats=[]
    for step in range(1,steps+1):
        batchrows=order[(step-1)*batch:step*batch]
        t=tick()
        if cfg_sft:
            rows=teachers(tok,batchrows,step,version)
        else:
            rows=generate(model,tok,cfg,batchrows,step,version)
        tgen=tick()
        for r,q in zip(rows,[q for q in batchrows for _ in range(metadata['draws'])]):
            assert r['truth']==q['trace']
            r['s0']=meta(q)['init']
        if not cfg_sft:assign(rows,arm,seed)
        append(out/'draws.jsonl',rows)
        tokens=sum(len(r['completion_ids']) for r in rows)
        prefix=sum(len(r['prompt_ids']) for r in rows)
        random.Random(seed+step).shuffle(rows)
        tf=tick()
        grad=supervise(model,opt,rows,tok.pad_token_id) if cfg_sft else update(model,opt,rows,32,tok.pad_token_id)
        stop=tick()
        if step==1:
            # An all-tied first RL batch legitimately produces a zero update.
            assert grad['grad_norm']>0 if cfg_sft else ((grad['grad_norm']>0)==(grad['max_param_delta']>0))
        stats=dict(step=step,seconds=stop-t,generation_s=0. if cfg_sft else tgen-t,
                   update_s=stop-tf,train_prefix=prefix,train_actions=tokens,sampled=0 if cfg_sft else tokens,
                   verifier=0 if cfg_sft else len(rows),peak_gib=peak(),**grad)
        allstats.append(stats)
        append(out/'steps.jsonl',[stats])
        if step==1 or step%10==0:print(arm,seed,stats,flush=True)
    tstop=tick()
    model.save_pretrained(out/'adapter',safe_serialization=True)
    torch.save(dict(step=steps,optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),random_state=random.getstate()),out/'state.pt')
    result={k:sum(a[k] for a in allstats) for k in ['generation_s','update_s','train_actions','train_prefix','sampled','verifier']}
    result.update(steps=steps,train_s=tstop-start,total_s=tick()-begin,peak_gib=peak(),
                 nonzero_steps=sum(a['grad_norm']>0 for a in allstats),sha256=sha(out/'adapter/adapter_model.safetensors'))
    assert result['sha256']!=starting
    write(out/'summary.json',result)
    print('DONE',arm,seed,result,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm')
    parser.add_argument('seed',type=int)
    args=parser.parse_args()
    launch(args.arm,args.seed)
