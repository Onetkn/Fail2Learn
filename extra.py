"""Matched numeric-only scalar ablation and teacher-forced SFT control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
from statistics import mean

import torch

from alignment import annotate
from credit import assign, grouped
from diagnose import diagnose
from experiment import (append, digest, generate, generation, messages, model_version,
                        peak, save, tick)
from task import make_data
from trainer import action_logp, pack, update


def numeric_advantages(records, seed):
    assign(records, 'trace_scalar', seed)
    for r in records:
        if r['branch'] == 'trace_scalar':
            r['branch'] = 'trace_numeric'
            r['token_adv'] = [a if k >= 0 else 0.
                              for a, k in zip(r['token_adv'], r['token_steps'])]


def teachers(tok, batch, step, version):
    rows = []
    for row in batch:
        prompt = tok.apply_chat_template(messages(row, 'plain'), tokenize=False,
                                         add_generation_prompt=True)
        pid = row['pair'] + '/' + row['op']
        target = tok.encode(json.dumps(row['trace']), add_special_tokens=False) + [tok.eos_token_id]
        rec = annotate(tok, target, [tok.eos_token_id], row['trace'])
        assert rec['exact'] and rec['aligned']
        rows.append(dict(prompt=prompt, prompt_ids=tok.encode(prompt, add_special_tokens=False),
                         group_id=f'{step}/{pid}', prompt_id=pid, op=row['op'], draw_id=0,
                         pair_id=None, step=step, model_version=version, truth=row['trace'],
                         token_adv=[1.]*len(target), **rec))
    return rows


def supervise(model, opt, rows, pad):
    model.eval()
    opt.zero_grad(set_to_none=True)
    x, actions, mask, _ = pack(rows, pad, model.device)
    logits = model(**x, logits_to_keep=actions.shape[1]+1, use_cache=False).logits
    logp = action_logp(logits, actions)
    loss = -((logp*mask).sum(1)/mask.sum(1)).mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                          1., error_if_nonfinite=True)
    opt.step()
    return dict(loss=loss.item(), grad_norm=norm.item())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['sft', 'trace_numeric'])
    p.add_argument('--model', default=os.environ.get('MODEL'))
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=120)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--prompts', type=int, default=8)
    p.add_argument('--micro', type=int, default=32)
    args = p.parse_args()
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        p.error('requires one BF16 GPU')
    start = tick()
    import peft
    import transformers as tr
    tr.set_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    sft = args.action == 'sft'
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    data = make_data()['train']
    version = model_version(Path(args.model))
    tok = tr.AutoTokenizer.from_pretrained(args.model, padding_side='left', local_files_only=True)
    base = tr.AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                    attn_implementation='sdpa', local_files_only=True, device_map={'': 0})
    cfg = generation(tok, True, base.generation_config.eos_token_id)
    lora = peft.LoraConfig(r=16, lora_alpha=32, lora_dropout=0., bias='none',
                           task_type='CAUSAL_LM', target_modules=['q_proj','k_proj','v_proj','o_proj'])
    model = peft.get_peft_model(base, lora)
    info = dict(**vars(args), model_version=version, dataset_hash=digest(data),
                dataset='train', size=len(data), data_seed=20261220, prompt_style='plain',
                dtype='bfloat16', attention='sdpa', lr=5e-6, group_size=1 if sft else 4,
                gpu=torch.cuda.get_device_name(), python=platform.python_version(),
                torch=torch.__version__, cuda=torch.version.cuda, transformers=tr.__version__,
                peft=peft.__version__, generation=None if sft else cfg.to_dict(),
                code_hashes={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                             for f in sorted(Path(__file__).parent.glob('*.py'))},
                initialization_seconds=tick()-start)
    save(out/'args.json', info)
    start = tick()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-6,
                            weight_decay=0.)
    order, stats, total = [], [], 0
    rng = random.Random(args.seed)
    for step in range(1, args.steps+1):
        t = tick()
        if len(order) < args.prompts:
            order = rng.sample(data, len(data))
        batch, order = order[:args.prompts], order[args.prompts:]
        if sft:
            rows = teachers(tok, batch, step, version)
            data_stats = {}
        else:
            rows = generate(model, tok, cfg, batch, step, version)
            numeric_advantages(rows, args.seed)
            summary = diagnose(rows, args.seed)
            recovered = sum(not any(r['final'] for r in g) and any(any(r['token_adv']) for r in g)
                            for g in grouped(rows))
            data_stats = dict(valid=summary['valid'], final=summary['final'],
                              aligned_groups=summary['aligned_groups'], all_wrong=summary['all_wrong'],
                              recovered=recovered, nonzero=sum(a!=0 for r in rows for a in r['token_adv']))
        append(out/('targets.jsonl' if sft else 'rollouts.jsonl'), rows)
        tokens = sum(len(r['completion_ids']) for r in rows)
        total += tokens
        random.Random(args.seed+step).shuffle(rows)
        grad = (supervise(model, opt, rows, tok.pad_token_id) if sft else
                update(model, opt, rows, args.micro, tok.pad_token_id))
        row = dict(step=step, tokens=tokens, cumulative_tokens=total, seconds=tick()-t,
                   peak_gib=peak(), **grad, **data_stats)
        stats.append(row)
        append(out/'steps.jsonl', [row])
        print(json.dumps(row), flush=True)
    model.save_pretrained(out/'adapter', safe_serialization=True)
    info.update(seconds=tick()-start, peak_gib=peak())
    save(out/'args.json', info)
    save(out/'summary.json', dict(steps=args.steps, mean_seconds=mean(r['seconds'] for r in stats),
                                  cumulative_tokens=total,
                                  updates_with_gradient=sum(r['grad_norm']>0 for r in stats)))


if __name__ == '__main__':
    main()
