"""Strict integer arrays and exact alignment to the original sampled actions."""
import json
import re

INTEGER = re.compile(r'-?[0-9]+')


def parse(text, truth, truncated=False):
    reason = None
    arr = None
    if truncated:
        reason = 'truncated'
    elif len(text) >= 512:
        reason = 'too_long'
    else:
        try:
            arr = json.loads(text)
        except (ValueError, RecursionError):
            reason = 'invalid_json'
        else:
            if not isinstance(arr, list) or any(type(x) is not int for x in arr):
                reason = 'not_integer_array'
            elif len(arr) != len(truth):
                reason = 'wrong_length'
    if reason:
        arr = None
    matches = [a == b for a, b in zip(arr or [], truth)]
    first = next((k + 1 for k, ok in enumerate(matches) if not ok), None)
    return dict(parsed=arr, valid=reason is None, invalid_reason=reason,
                final=int(bool(matches) and matches[-1]), exact=int(bool(matches) and all(matches)),
                partial=sum(matches[:-1]) / max(1, len(truth) - 1), first_error=first)


def completion(ids, eos):
    """Cut after the first sampled EOS, even when the pad id is also an EOS."""
    end = next((j for j, i in enumerate(ids) if i in eos), None)
    return (ids, True) if end is None else (ids[:end + 1], False)


def map_offsets(text, offsets, n):
    spans = [m.span() for m in INTEGER.finditer(text)]
    if len(spans) != n:
        raise ValueError('span_count')
    steps, covered = [], set()
    for start, stop in offsets:
        if not 0 <= start < stop <= len(text):
            raise ValueError('bad_offset')
        hits = [k for k, (a, b) in enumerate(spans) if start < b and a < stop]
        if len(hits) > 1:
            raise ValueError('multiple_numbers')
        steps.append(hits[0] if hits else -1)
        covered.update(range(start, stop))
    if any(i not in covered for a, b in spans for i in range(a, b)):
        raise ValueError('incomplete_number')
    return steps


def align(tok, text, body, n):
    if not tok.is_fast:
        raise ValueError('slow_tokenizer')
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc.input_ids) != body:
        raise ValueError('id_mismatch')
    steps = map_offsets(text, enc.offset_mapping, n)
    return steps, enc.offset_mapping


def annotate(tok, ids, eos, truth):
    ids, truncated = completion(ids, eos)
    body = ids if truncated else ids[:-1]
    text = tok.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    row = dict(completion_ids=ids, truncated=truncated, decoded_text=text,
               **parse(text, truth, truncated))
    reason = row['invalid_reason']
    if reason is None:
        try:
            steps, offsets = align(tok, text, body, len(truth))
        except ValueError as exc:
            reason = str(exc)
        else:
            # Keep EOS as an action even though it has no integer span.
            row.update(token_steps=steps + [-1], offsets=offsets + [None],
                       step_lengths=[steps.count(k) for k in range(len(truth))])
    row.update(aligned=reason is None, alignment_error=reason)
    return row
