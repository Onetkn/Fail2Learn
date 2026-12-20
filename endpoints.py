"""Frozen final checkpoints only. Synthetic greedy evaluation and CRUXEval-O proxy."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import os
from statistics import mean
from types import SimpleNamespace

import torch

from experiment import digest, generation, infer, model_version, peak, save, tick, append
from task import make_data


ROOT = Path('formal')
STOP = '[/ANSWER]'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def names(protocol):
    return ['base'] + [f'{mode}-{seed}' for seed, arms in protocol['train']['seeds'].items()
                       for mode in arms]


def reference(protocol):
    path = ROOT/'reference'/'cruxeval.jsonl'
    template = ROOT/'reference'/'direct.txt'
    if sha(path) != protocol['crux']['sha256'] or sha(template) != (
            'a6d1853d8a720e81543bc910e95f3c8a24c1ade83439764968a1d89bc00ffb09'):
        raise ValueError('public dataset or prompt mismatch')
    data = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
    assert [r['id'] for r in data] == [f'sample_{j}' for j in range(800)]
    for r in data:
        ast.literal_eval(r['output'])
    return data, template.read_text(encoding='utf-8')


def literal_score(text, row):
    # Official direct prompt postprocessing, then equality on literal values only.
    # Never evaluate generated statements or source programs.
    ans = text.split(STOP, 1)[0].strip()
    if '==' in ans:
        ans = ans.split('==')[1].strip()
    if not ans or len(ans) > 4096 or f"f({row['input']})" in ans:
        return ans, False, False
    try:
        value = ast.literal_eval(ans)
        return ans, True, bool(value == ast.literal_eval(row['output']))
    except (ValueError, SyntaxError, TypeError, RecursionError, OverflowError):
        return ans, False, False


@torch.inference_mode()
def external(model, tok, cfg, rows, template, out, batch):
    prompts = [template.format(code=r['code'], input=r['input']) for r in rows]
    # Similar length inputs reduce padding. No reference outputs used for ordering.
    order = sorted(range(len(rows)), key=lambda j: len(prompts[j]))
    results = [None]*len(rows)
    for start in range(0,len(order),batch):
        indices = order[start:start+batch]
        x = tok([prompts[i] for i in indices], padding=True, return_tensors='pt',
                add_special_tokens=False).to(model.device)
        y = model.generate(**x, generation_config=cfg, use_model_defaults=False,
                           tokenizer=tok)[:, x.input_ids.shape[1]:].tolist()
        for j, seq in zip(indices,y):
            # The generator pads completed sequences, including after its stop string.
            stop_at = next((k for k, t in enumerate(seq) if t in cfg.eos_token_id), len(seq))
            ids = seq[:stop_at]
            text = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            ans, valid, correct = literal_score(text, rows[j])
            results[j] = dict(id=rows[j]['id'], prompt_sha=hashlib.sha256(prompts[j].encode()).hexdigest(),
                              raw=text, prediction=ans, literal=valid, correct=correct,
                              completion_ids=ids, hit_limit=stop_at==cfg.max_new_tokens and STOP not in text)
        print('crux', out.name, start+len(indices), flush=True)
    append(out/'crux.jsonl', results)
    return dict(n=len(results), correct=sum(r['correct'] for r in results),
                literal_accuracy=mean(int(r['correct']) for r in results),
                literal_count=sum(r['literal'] for r in results),
                hit_limit=sum(r['hit_limit'] for r in results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('suite',choices=['synthetic','crux'])
    args = p.parse_args()
    start = tick()
    import peft
    import transformers as tr
    tr.set_seed(42)
    protocol = read(ROOT/'protocol.json')
    path = Path(os.environ['MODEL'])
    version = model_version(path)
    assert protocol['version']==version
    tok = tr.AutoTokenizer.from_pretrained(path, padding_side='left', local_files_only=True)
    model = tr.AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True,
                                                  device_map={'':0}, attn_implementation='sdpa')
    cfg = generation(tok, False, model.generation_config.eos_token_id)
    public = args.suite == 'crux'
    if public:
        rows, template = reference(protocol)
        data = {'crux': rows}
        cfg.max_new_tokens = protocol['crux']['max_new_tokens']
        cfg.stop_strings = [STOP]
        arms = protocol['crux']['models']
        batch = 64
    else:
        generated = make_data()
        data = {split:generated[split] for split in protocol['eval']['datasets']}
        arms = names(protocol)
        batch = protocol['eval']['prompts']
    assert arms[0]=='base'
    initialization = tick()-start
    folder = ROOT/args.suite
    folder.mkdir(exist_ok=True)
    save(folder/'environment.json',dict(init_s=initialization, torch=torch.__version__,
           transformers=tr.__version__, peft=peft.__version__, source_sha=sha(Path(__file__)),
           protocol_sha=sha(ROOT/'protocol.json'), gpu=torch.cuda.get_device_name()))
    for name in arms:
        if all((folder/f'{name}-{part}'/'summary.json').exists() for part in data):
            continue
        t = tick()
        fingerprint = None
        if name!='base':
            run = ROOT/name
            info = read(run/'args.json')
            assert info['model_version']==version and info['prompt_style']=='plain'
            assert info['steps']==read(run/'summary.json')['steps']==120
            assert name==f"{info['action']}-{info['seed']}"
            fingerprint = sha(run/'adapter'/'adapter_model.safetensors')
            if isinstance(model, peft.PeftModel):
                model.load_adapter(str(run/'adapter'), adapter_name=name, is_trainable=False)
                model.set_adapter(name)
            else:
                model = peft.PeftModel.from_pretrained(model, str(run/'adapter'),
                                                        adapter_name=name, is_trainable=False)
            assert model.active_adapter==name
        model.eval()
        load_s = tick()-t
        for split, dataset in data.items():
            out = folder/f'{name}-{split}'
            if (out/'summary.json').exists():
                continue
            out.mkdir()
            print('START', out, flush=True)
            torch.cuda.reset_peak_memory_stats()
            meta = dict(action='eval', arm=name, model_version=version, dataset=split,
                        dataset_hash=digest(dataset), size=len(dataset), prompts=batch,
                        generation=cfg.to_dict(), dtype='bfloat16', attention='sdpa',
                        adapter_sha256=fingerprint, prompt_style='direct' if public else 'plain')
            save(out/'args.json', meta)
            now = tick()
            if public:
                result = external(model, tok, cfg, dataset, template, out, batch)
            else:
                a = SimpleNamespace(action='eval', prompts=batch, prompt_style='plain')
                result = infer(a, out, model, tok, cfg, dataset, version, split)
            meta.update(seconds=tick()-now, adapter_load_s=load_s, peak_gib=peak())
            load_s = 0.
            save(out/'args.json', meta)
            save(out/'summary.json', result)
            print('DONE', out, result, flush=True)


if __name__ == '__main__':
    main()
