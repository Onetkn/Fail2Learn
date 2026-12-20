"""Synchronous on-policy LoRA update. No TRL internals, no replay buffer."""
import torch
from torch.nn.utils.rnn import pad_sequence


def pack(rows, pad, device):
    # Left-pad prompts, right-pad actions. Never infer a mask from a token id.
    def padded(key, value, side='right'):
        return pad_sequence([torch.tensor(r[key]) for r in rows], batch_first=True,
                            padding_value=value, padding_side=side).to(device)
    p = padded('prompt_ids', pad, 'left')
    actions = padded('completion_ids', pad)
    adv = padded('token_adv', 0.).float()
    if any(len(r['token_adv']) != len(r['completion_ids']) for r in rows):
        raise ValueError('token advantage length mismatch')
    plens = torch.tensor([len(r['prompt_ids']) for r in rows], device=device)
    lens = torch.tensor([len(r['completion_ids']) for r in rows], device=device)
    pmask = torch.arange(p.size(1), device=device) >= (p.size(1) - plens[:, None])
    mask = torch.arange(actions.size(1), device=device) < lens[:, None]
    ids = torch.cat([p, actions], 1)
    attention = torch.cat([pmask, mask], 1).long()
    pos = (attention.cumsum(-1) - 1).clamp_min(0)
    return dict(input_ids=ids, attention_mask=attention, position_ids=pos), actions, mask, adv


def action_logp(logits, actions):
    # The last prompt position predicts actions[:, 0].
    pred = logits[:, -actions.size(1)-1:-1].float()
    return pred.gather(-1, actions.unsqueeze(-1)).squeeze(-1) - pred.logsumexp(-1)


def losses(logp, old, adv, mask):
    ratio = (logp - old.detach()).exp()
    a = adv.detach()
    terms = -torch.minimum(ratio * a, ratio.clamp(.8, 1.2) * a)
    return (terms * mask).sum(-1) / mask.sum(-1).clamp_min(1), ratio


def update(model, opt, rows, micro, pad):
    # Dropout stays off. eval() still allows gradients. Do not step between chunks.
    model.eval()
    opt.zero_grad(set_to_none=True)
    params = [p for p in model.parameters() if p.requires_grad]
    device = params[0].device
    total, max_dev = torch.zeros(2, device=device).unbind()
    for start in range(0, len(rows), micro):
        batch = rows[start:start+micro]
        inputs, actions, mask, adv = pack(batch, pad, device)
        logits = model(**inputs, logits_to_keep=actions.size(1)+1, use_cache=False).logits
        logp = action_logp(logits, actions)
        per_row, ratio = losses(logp, logp.detach(), adv, mask)
        loss = per_row.sum() / len(rows)
        loss.backward()
        total = total + loss.detach()
        max_dev = torch.maximum(max_dev, (ratio.detach() - 1).abs().max())
        del logits, logp, per_row, ratio, loss
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    # Measure the largest per-element change across all LoRA parameters on step one.
    first = not opt.state
    before = [p.detach().clone() for p in params] if first else []
    opt.step()
    result = dict(loss=total.item(), ratio_max_deviation=max_dev.item(), grad_norm=norm.item())
    if first:
        result['max_param_delta'] = torch.stack([(p.detach() - b).abs().max()
                                                 for p, b in zip(params, before)]).max().item()
    return result
