"""Single-GPU Fail2Learn. Only the explicit 'eval' action sees a held-out split."""
import argparse
import hashlib
import json
import os
import platform
import random
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from alignment import annotate
from credit import MODES, assign
from diagnose import diagnose
from task import G, evaluate, make_data
from trainer import update


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def append(path, rows):
    with path.open('a', encoding='utf-8') as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def model_version(path):
    # Require a local snapshot. Hash the metadata and the model file inventory.
    files = sorted(p for p in path.iterdir() if p.suffix in ('.json', '.safetensors', '.txt'))
    return digest({p.name: p.stat().st_size if p.suffix == '.safetensors'
                   else hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def generation(tok, sample, end_ids):
    from transformers import GenerationConfig
    return GenerationConfig(do_sample=sample, num_return_sequences=G if sample else 1,
                            eos_token_id=end_ids, pad_token_id=tok.pad_token_id,
                            max_new_tokens=64, use_cache=True, repetition_penalty=1.,
                            **(dict(top_k=0, top_p=1., temperature=1.) if sample else {}))


def messages(row, style):
    if style == 'original':
        return [dict(role='user', content=row['question'])]
    if style != 'plain':
        raise ValueError(style)
    system = ('You are a Python interpreter. Reply only with a bare list of integers. '
              'Start your answer with [ and end with ]. Never use backticks or prose.')
    request = ('Execute the following Python code. Track s through each iteration.\n\n'
               + row['code'] + '\n\nReturn every printed value in order in a single list. '
               'Example of the required format: [2, -1, 4]. Output the list alone.')
    return [dict(role='system', content=system), dict(role='user', content=request)]


@torch.inference_mode()
def generate(model, tok, cfg, rows, step, version, style='plain'):
    model.eval()
    prompts = [tok.apply_chat_template(messages(r, style),
                                        tokenize=False, add_generation_prompt=True) for r in rows]
    x = tok(prompts, add_special_tokens=False, padding=True,
            return_tensors='pt').to(model.device)
    width = x.input_ids.shape[1]
    if width > 512:
        raise ValueError('prompt exceeds 512 tokens')
    out = model.generate(**x, generation_config=cfg, use_model_defaults=False)
    generated = out[:, width:].tolist()
    draws = cfg.num_return_sequences
    assert len(generated) == len(rows) * draws
    records = []
    for i, row in enumerate(rows):
        prompt_ids = x.input_ids[i][x.attention_mask[i].bool()].tolist()
        for j in range(draws):
            ids = generated[i*draws+j]
            pid = row['pair'] + '/' + row['op']
            records.append(dict(prompt_id=pid, group_id=f'{step}/{pid}', draw_id=j, step=step,
                                pair_id=row['pair'] if not cfg.do_sample and
                                row['pair'].startswith(('test-', 'long-')) else None,
                                op=row['op'], prompt=prompts[i], prompt_ids=prompt_ids,
                                truth=row['trace'], model_version=version,
                                **annotate(tok, ids, cfg.eos_token_id, row['trace'])))
    return records


def tick():
    torch.cuda.synchronize()
    return perf_counter()


def peak():
    return torch.cuda.max_memory_allocated() / 2**30


def train(args, out, model, tok, cfg, data, version):
    rng = random.Random(args.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-6, weight_decay=0.)
    total = 0
    stats = []
    order = []
    for step in range(1, args.steps+1):
        t = tick()
        if len(order) < args.prompts:
            order = rng.sample(data, len(data))
        batch, order = order[:args.prompts], order[args.prompts:]
        records = generate(model, tok, cfg, batch, step, version, args.prompt_style)
        sampled = tick()
        assign(records, args.action, args.seed)
        summary = diagnose(records, args.seed)
        metrics = summary['modes'][args.action]
        total += metrics['tokens']
        append(out/'rollouts.jsonl', records)
        random.Random(args.seed + step).shuffle(records)
        grad = update(model, opt, records, args.micro, tok.pad_token_id)
        stop = tick()
        info = dict(step=step, seconds=stop-t, generation_seconds=sampled-t,
                    peak_gib=peak(), cumulative_tokens=total, valid=summary['valid'],
                    final=summary['final'], all_wrong=summary['all_wrong'],
                    aligned_groups=summary['aligned_groups'], **metrics, **grad)
        stats.append(info)
        append(out/'steps.jsonl', [info])
        print(json.dumps(info), flush=True)
    model.save_pretrained(out/'adapter', safe_serialization=True)
    return dict(steps=len(stats), mean_seconds=mean(r['seconds'] for r in stats),
                cumulative_tokens=total, updates_with_gradient=sum(r['grad_norm'] > 0 for r in stats))


def infer(args, out, model, tok, cfg, data, version, split):
    rows = []
    for i in range(0, len(data), args.prompts):
        chunk = generate(model, tok, cfg, data[i:i+args.prompts], 0, version, args.prompt_style)
        append(out/f'{split}.jsonl', chunk)
        rows.extend(chunk)
        print(f'{split}: {len(rows)} responses', flush=True)
    if args.action == 'pilot':
        return diagnose(rows, args.seed)
    if split == 'dev':
        return dict(n=len(rows), **{k: mean(int(r[k]) for r in rows)
                                    for k in ['valid', 'final', 'exact']})
    return evaluate([dict(r, pair=r['pair_id']) for r in rows])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['pilot', 'dev', 'eval', *MODES])
    p.add_argument('--model', default=os.environ.get('MODEL'))
    p.add_argument('--out', required=True)
    p.add_argument('--adapter')
    p.add_argument('--prompt-style', choices=['plain', 'original'], default='plain')
    p.add_argument('--split', choices=['test', 'long'])
    p.add_argument('--prompts', type=int, default=8)
    p.add_argument('--steps', type=int, default=2)
    p.add_argument('--micro', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    training = args.action in MODES
    if (args.action == 'eval') != bool(args.split):
        p.error('eval requires --split test or --split long. No other action takes --split.')
    if training and args.adapter:
        p.error('adapter is for evaluation only')
    if not args.model or not Path(args.model).is_dir():
        p.error('set MODEL or --model to a local snapshot directory')
    if not 0 < args.prompts <= 2048 or min(args.steps, args.micro) < 1:
        p.error('invalid step count or batch size')
    if (os.environ.get('WORLD_SIZE', '1') != '1' or torch.cuda.device_count() != 1 or
            not torch.cuda.is_bf16_supported()):
        p.error('select one BF16 GPU')
    start = tick()
    import transformers
    import peft
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import LoraConfig, PeftModel, get_peft_model
    set_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    split = 'train' if training else args.split or 'dev'
    version = model_version(Path(args.model))
    info = dict(**vars(args), dataset=split, data_seed=20261220, model_version=version,
                gpu=torch.cuda.get_device_name(), python=platform.python_version(),
                torch=torch.__version__, cuda=torch.version.cuda,
                transformers=transformers.__version__, peft=peft.__version__,
                dtype='bfloat16', attention='sdpa', lr=5e-6, beta=0., group_size=G,
                code_hashes={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                             for f in sorted(Path(__file__).parent.glob('*.py'))})
    save(out/'args.json', info)
    data = make_data()[split]
    info.update(dataset_hash=digest(data), size=len(data))
    tok = AutoTokenizer.from_pretrained(args.model, padding_side='left', local_files_only=True)
    if not tok.is_fast or tok.pad_token_id is None:
        p.error('expected fast Qwen tokenizer with padding')
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                attn_implementation='sdpa', local_files_only=True, device_map={'': 0})
    ends = model.generation_config.eos_token_id
    if not isinstance(ends, list):
        ends = [ends]
    cfg = generation(tok, training or args.action == 'pilot', ends)
    info['generation'] = cfg.to_dict()
    if training:
        lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0., bias='none',
                          task_type='CAUSAL_LM', target_modules=['q_proj','k_proj','v_proj','o_proj'])
        model = get_peft_model(model, lora)
        model.print_trainable_parameters()
    elif args.adapter:
        parent = Path(args.adapter).parent/'args.json'
        if parent.exists() and json.loads(parent.read_text())['model_version'] != version:
            raise ValueError('adapter trained on a different snapshot')
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    info['initialization_seconds'] = tick() - start
    save(out/'args.json', info)
    t = tick()
    if training:
        result = train(args, out, model, tok, cfg, data, version)
    else:
        result = infer(args, out, model, tok, cfg, data, version, split)
    info.update(seconds=tick()-t, peak_gib=peak())
    save(out/'args.json', info)
    save(out/'summary.json', result)
    print(json.dumps(result, indent=2), flush=True)
    print(f"init={info['initialization_seconds']:.2f}s run={info['seconds']:.2f}s "
          f"peak={info['peak_gib']:.2f}GiB", flush=True)


if __name__ == '__main__':
    main()
