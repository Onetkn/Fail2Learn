"""Isolated plumbing check. Uses Qwen tokenizer, synthetic actions and tiny random weights."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM, set_seed

from alignment import annotate
from credit import assign
from experiment import generate, generation
from task import make_data
from trainer import action_logp, pack, update


def main():
    set_seed(42)
    path = Path(os.environ['MODEL'])
    tok = AutoTokenizer.from_pretrained(path, padding_side='left', local_files_only=True)
    eos = tok.eos_token_id
    pad = tok.pad_token_id
    prompts = ['First prompt', 'Other']
    for side in ('left', 'right'):
        x = tok(prompts, padding=True, padding_side=side, return_tensors='pt',
                add_special_tokens=False)
        for p, ids, mask in zip(prompts, x.input_ids, x.attention_mask):
            assert ids[mask.bool()].tolist() == tok.encode(p, add_special_tokens=False)
    rows = []
    for j, text in enumerate(['[ -12, 5, 8]', '[-12,6,10]', '[-12,4,8]', '[3,6,10]']):
        ids = tok.encode(text, add_special_tokens=False)
        truth = [-12, 5, 9]
        r = annotate(tok, ids + [eos, pad, pad], [eos, pad], truth)
        assert r['aligned'] and r['completion_ids'] == ids + [eos]
        rows.append(dict(group_id='fixture', prompt_id='fixture', draw_id=j,
                         truth=truth, prompt_ids=tok.encode(prompts[0]), **r))
    assign(rows, 'first_error', 42)
    assert rows[0]['step_lengths'][0] >= 2
    print('Synthetic actions / real tokenizer / zero-based step / -1 = formatting')
    print('draw\tid\tpiece\toffset\tstep\tkeep\tadv')
    for r in rows:
        for i, idx in enumerate(r['completion_ids']):
            k = r['token_steps'][i]
            keep = k >= 0 and r['step_mask'][k]
            a = r['token_adv'][i]
            if not keep:
                assert a == 0
            print(r['draw_id'], idx, repr(tok.convert_ids_to_tokens(idx)), r['offsets'][i],
                  k, int(keep), f'{a:.4f}', sep='\t')
    config = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         eos_token_id=eos, pad_token_id=pad, attention_dropout=0.)
    base = Qwen2ForCausalLM(config).to('cuda', dtype=torch.bfloat16)
    original = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.,
                           task_type='CAUSAL_LM', target_modules=['q_proj','k_proj','v_proj','o_proj']))
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-6)
    cfg = generation(tok, True, [eos, pad])
    cfg.max_new_tokens = 4
    probe = generate(model, tok, cfg, make_data()['dev'][:2], 0, 'tiny-random')
    assert len(probe) == 8 and all(0 < len(r['completion_ids']) <= 4 for r in probe)
    print('Random tiny Qwen, synthetic gold rows only. Excluded from model metrics.')
    for step in (1, 2):
        result = update(model, opt, rows, 3, pad)
        print(json.dumps(dict(step=step, **result)))
        assert result['ratio_max_deviation'] == 0 and result['grad_norm'] > 0
        if step == 1:
            assert result['max_param_delta'] > 0
    x, acts, _, _ = pack(rows, pad, 'cuda')
    with TemporaryDirectory() as tmp, torch.inference_mode():
        model.save_pretrained(tmp, save_embedding_layers=False)
        a = action_logp(model(**x).logits, acts)
        fresh = Qwen2ForCausalLM(config).to('cuda', dtype=torch.bfloat16)
        fresh.load_state_dict(original)
        reloaded = PeftModel.from_pretrained(fresh, tmp).eval()
        for name, param in model.named_parameters():
            if 'lora_' in name:
                torch.testing.assert_close(param, reloaded.get_parameter(name), rtol=0, atol=0)
        b = action_logp(reloaded(**x).logits, acts)
        torch.testing.assert_close(a, b)
        print('Reload max log probability delta', (a - b).abs().max().item())


if __name__ == '__main__':
    main()
