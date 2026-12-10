#!/usr/bin/env python3
"""Synthetic long-context needle retrieval check for Ergo (ergofront); stdlib only."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
spec = importlib.util.spec_from_file_location('bench_ergo', Path(__file__).resolve().parent / 'bench-ergo.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

VOCAB = (
    'forest river mountain stone blue red green winter summer spring north south east west '
    'house road water earth light night tree garden bird cloud rain lake sea wind moon sun '
    'book paper table chair gold silver black white field hill'
).split()


def build_prompt(words, count, expected, run_tag):
    return (
        f'Retrieval check {run_tag}-L8R4. Read the background and locate the record.\n'
        + ' '.join(words[: count // 2])
        + f'\nRecord L8R4 has verification code {expected}.\n'
        + ' '.join(words[count // 2 : count])
        + '\nWhat is the verification code for record L8R4? Reply with only its eight digits.'
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', default='http://127.0.0.1:8910')
    p.add_argument('--model', default='')
    p.add_argument('--api-key', default=os.environ.get('ERGO_API_KEY', ''))
    p.add_argument('--target-tokens', type=int, default=131072)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--no-dspark', action='store_true')
    opts = p.parse_args()

    out = opts.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'context-smoke.json').exists():
        p.error('Result already exists')

    url = opts.url.rstrip('/')
    with bench.request(url, '/v1/models', api_key=opts.api_key) as r:
        models = json.load(r)
    model_info = models['data'][0]
    model_id = opts.model or model_info['id']
    max_model_len = int(model_info.get('max_model_len', 1048576))
    target = min(opts.target_tokens, max_model_len - 1024)
    assert target > 1024

    args = SimpleNamespace(
        url=url,
        model=model_id,
        api_key=opts.api_key,
        timeout=opts.timeout,
        output_dir=out,
        temperature=0.0,
        top_p=None,
        no_dspark=opts.no_dspark,
    )

    rng = random.Random(20261210)
    run_tag = uuid.uuid4().hex[:8]
    expected = '72619384'

    # Calibrate tokens-per-word using a 1,000-word probe so we don't depend on /v1/tokenize.
    probe_words = rng.choices(VOCAB, k=1000)
    probe = bench.stream(
        args,
        'calibrate-1000w',
        f'{run_tag}-cal\n' + ' '.join(probe_words) + '\nReply only OK.',
        4,
        thinking=False,
    )
    if probe['error']:
        raise RuntimeError(f"Calibration probe failed: {probe['error']}")
    probe_ptok = (probe['usage'] or {}).get('prompt_tokens')
    if probe_ptok and probe_ptok > 100:
        tok_per_word = (probe_ptok - 32) / 1000.0
    else:
        tok_per_word = 1.05
    n_words = max(1000, int((target - 64) / tok_per_word))

    words = rng.choices(VOCAB, k=n_words)
    prompt = build_prompt(words, n_words, expected, run_tag)
    bench.save(
        out / 'request-info.json',
        dict(
            model=model_id,
            max_model_len=max_model_len,
            target_tokens=target,
            estimated_words=n_words,
            calibrated_tok_per_word=tok_per_word,
            expected=expected,
            needle_depth_approx=0.5,
            max_tokens=32,
            note='Synthetic random-word needle retrieval check (cold prefix via unique run_tag).',
        ),
    )
    print(f'START context smoke: target~{target} tokens ({n_words} words), 32 output budget', flush=True)
    row = bench.stream(args, 'context-smoke', prompt, 32, thinking=False)
    row['grade'] = dict(
        expected=expected,
        got=row['content'].strip(),
        passed=row['error'] is None and row['finish_reason'] == 'stop' and row['content'].strip() == expected,
    )
    actual_ptok = (row.get('usage') or {}).get('prompt_tokens')
    if actual_ptok and row['ttft_s']:
        row['client_effective_prefill_tok_s'] = actual_ptok / row['ttft_s']
    bench.save(out / 'context-smoke.json', row)
    print('RESULT', row['grade'], 'prompt_tokens=', actual_ptok, 'prefill_tok_s=', row.get('client_effective_prefill_tok_s'), flush=True)


if __name__ == '__main__':
    main()
