"""One process per GPU. Run independent arms, never split a group across workers."""
import argparse
import json
import os
import random
import time
from pathlib import Path

from task import G, MODEL, MODES, evaluate, make_data, rewards, score, summarize


def group_rewards(completions, trace, pair, mode, rng, log):
    assert len(completions) == len(trace) == len(pair) and len(pair) % G == 0
    groups, result = [], []
    for i in range(0, len(pair), G):
        assert len(set(pair[i:i+G])) == 1, 'Expected contiguous rollouts for the same prompt'
        group = [score(t, y) for t, y in zip(completions[i:i+G], trace[i:i+G])]
        groups.append(group)
        vals = rewards(group, 'fallback' if mode == 'shuffle' else mode)
        if mode == 'shuffle' and not any(s['final'] for s in group):
            rng.shuffle(vals)
        result.extend(vals)
    log(summarize(groups))
    return result


def train(args, model, tok, data, out):
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer
    rng = random.Random(args.seed)
    def reward_fn(completions, trace, pair, **kwargs):
        with (out / 'groups.jsonl').open('a') as fp:
            return group_rewards(completions, trace, pair, args.mode, rng,
                                 lambda d: print(json.dumps(d), file=fp))
    config = GRPOConfig(
        output_dir=str(out), seed=args.seed, data_seed=args.seed, report_to='none',
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        per_device_train_batch_size=4, gradient_accumulation_steps=args.prompts,
        max_prompt_length=512, max_completion_length=64, num_generations=G,
        temperature=1.0, top_p=1.0, top_k=0, beta=0., num_iterations=1,
        loss_type='grpo', scale_rewards='group', learning_rate=5e-6,
        lr_scheduler_type='constant', max_steps=args.steps, logging_steps=1,
        save_strategy='no', remove_unused_columns=False, use_vllm=False)
    dataset = Dataset.from_list([{k:r[k] for k in ['prompt','trace','pair']} for r in data['train']])
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0., bias='none',
                      task_type='CAUSAL_LM', target_modules=['q_proj','k_proj','v_proj','o_proj'])
    trainer = GRPOTrainer(model=model, processing_class=tok, args=config, train_dataset=dataset,
                          reward_funcs=reward_fn, peft_config=lora)
    trainer.train()
    trainer.save_model(str(out/'adapter'))
    trainer.state.save_to_json(str(out/'history.json'))


def inference(args, model, tok, data, out):
    import torch
    from transformers import GenerationConfig
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    pilot = args.mode == 'pilot'
    draws = G if pilot else 1
    cfg = GenerationConfig(do_sample=pilot, max_new_tokens=64, num_return_sequences=draws,
                           pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                           **(dict(temperature=1., top_k=0, top_p=1.) if pilot else {}))
    for split in (['dev'] if pilot else ['test', 'long']):
        rows = data[split]
        records, groups = [], []
        for i in range(0, len(rows), args.batch):
            chunk = rows[i:i+args.batch]
            x = tok([r['prompt'] for r in chunk], padding=True, return_tensors='pt',
                    add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                y = model.generate(**x, generation_config=cfg)
            texts = tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
            for j, row in enumerate(chunk):
                group = []
                for t in texts[j*draws:(j+1)*draws]:
                    s = score(t, row['trace'])
                    group.append(s)
                    records.append({**row, 'response':t, **s})
                groups.append(group)
        with (out/f'{split}.jsonl').open('w') as fp:
            for record in records:
                print(json.dumps(record), file=fp)
        metrics = summarize(groups) if pilot else evaluate(records)
        print(split, metrics, flush=True)
        (out/f'{split}.json').write_text(json.dumps(metrics, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['pilot', 'eval', *MODES, 'shuffle'])
    p.add_argument('--model', default=MODEL)
    p.add_argument('--adapter')
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=120)
    p.add_argument('--prompts', type=int, default=8)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        p.error('Use one independent process per GPU, no torchrun.')
    if args.adapter and args.mode not in ('eval','pilot'):
        p.error('Adapter loading is for evaluation only.')
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        p.error('Set CUDA_VISIBLE_DEVICES to exactly one BF16-capable GPU.')
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(args.model, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    data = make_data()
    for rows in data.values():
        for row in rows:
            row['prompt'] = tok.apply_chat_template([{'role':'user','content':row['question']}],
                                                    tokenize=False, add_generation_prompt=True)
            assert len(tok.encode(row['prompt'], add_special_tokens=False)) < 512
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation='sdpa').to('cuda')
    info = dict(**vars(args), torch=torch.__version__, transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(), revision=getattr(model.config, '_commit_hash', None))
    (out/'args.json').write_text(json.dumps(info, indent=2))
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if args.mode in ('pilot','eval'):
        inference(args, model, tok, data, out)
    else:
        train(args, model, tok, data, out)
    torch.cuda.synchronize()
    info.update(seconds=time.perf_counter()-start, peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
    (out/'args.json').write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == '__main__':
    main()
