"""One group at a time. All masks and statistics are computed on CPU in fp32."""
from dataclasses import dataclass
import random
import torch

MODES = ('binary', 'trace_scalar', 'step', 'first_error', 'step_shuffle')


def zscore(x):
    x = x.float()
    if x.numel() < 2 or x.min() == x.max():
        return torch.zeros_like(x)
    return (x - x.mean()) / (x.std(correction=0) + 1e-8)


@dataclass
class Credit:
    branch: str
    scalar: torch.Tensor
    mask: torch.Tensor
    steps: torch.Tensor
    tokens: list


def check_group(rows, g=4):
    if len(rows) != g or sorted(r['draw_id'] for r in rows) != list(range(g)):
        raise ValueError('incomplete or duplicate draws')
    for r in rows:
        for key in ('prompt_id', 'group_id', 'truth', 'prompt_ids', 'model_version'):
            if r.get(key) != rows[0].get(key):
                raise ValueError('mixed ' + key)
    if len(rows[0]['truth']) < 2:
        raise ValueError('expected at least two steps')


def compute(rows, mode, seed=42, *, steps_only=False):
    """rows in draw order. steps_only is for diagnostics without real token IDs."""
    check_group(rows)
    if mode not in MODES:
        raise ValueError(mode)
    truth = torch.tensor(rows[0]['truth'])
    final = torch.tensor([r['final'] for r in rows])
    mask = torch.zeros((len(rows), len(truth)), dtype=torch.bool)
    steps = torch.zeros_like(mask, dtype=torch.float32)
    scalar = zscore(final)
    if mode == 'binary' or final.any():
        branch = 'binary'
    elif not all(r['valid'] and not r['truncated'] for r in rows):
        branch = 'invalid_or_truncated'
    elif not steps_only and not all(r['aligned'] for r in rows):
        branch = 'unaligned'
    else:
        branch = mode
        # Compare Python integers first so even a huge JSON integer cannot overflow int64.
        match = torch.tensor([[a == b for a, b in zip(r['parsed'], rows[0]['truth'])]
                              for r in rows])
        if mode == 'trace_scalar':
            scalar = zscore(match[:, :-1].float().mean(1))
        else:
            mask[:] = True
            if mode != 'step':
                mask[:, 1:] = match[:, :-1].int().cumprod(1).bool()
            rng = random.Random(f"{seed}/{rows[0]['group_id']}")
            for k in range(len(truth)):
                keep = mask[:, k]
                vals = zscore(match[keep, k])
                if mode == 'step_shuffle':
                    vals = vals[rng.sample(range(len(vals)), len(vals))]
                steps[keep, k] = vals

    tokens = []
    if not steps_only:
        for j, r in enumerate(rows):
            n = len(r['completion_ids'])
            if branch in ('step', 'first_error', 'step_shuffle'):
                idx = torch.tensor(r['token_steps'])
                if len(idx) != n or set(idx.tolist()) - {-1} != set(range(len(truth))):
                    raise ValueError('incomplete alignment')
                tokens.append(torch.where(idx >= 0, steps[j, idx], 0.))
            else:
                tokens.append(scalar[j].expand(n))
    return Credit(branch, scalar, mask, steps, tokens)


def grouped(rows):
    buckets = {}
    for r in rows:
        buckets.setdefault(r['group_id'], []).append(r)
    for group in buckets.values():
        check_group(group)
        yield sorted(group, key=lambda r: r['draw_id'])


def assign(rows, mode, seed):
    """Attach advantages to the correct actions before arbitrary shuffling or slicing."""
    for group in grouped(rows):
        c = compute(group, mode, seed)
        for j, r in enumerate(group):
            r.update(branch=c.branch, scalar_adv=c.scalar[j].item(),
                     step_mask=c.mask[j].tolist(), step_adv=c.steps[j].tolist(),
                     token_adv=c.tokens[j].tolist())
