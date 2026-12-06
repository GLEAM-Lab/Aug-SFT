"""Score a split with a hosted OpenAI-compatible judge, same prompt and parser.

The prompt comes from experiments.codecritic_scoring.build_messages and the
record from prediction_record, so the output is interchangeable with the local
judges' prediction files and the analysis scripts read it unchanged.

Credentials are read from an env file at run time and never written anywhere.
Decoding is greedy (temperature 0) with the same 256-token budget as the
local judges.

Usage:
  python -m experiments.scripts.run_api_judge --env-file judge.env \
      --input data/.../test_identifier_rows.jsonl --output results/.../x.jsonl \
      --method deepseek_api_seedna --workers 8
"""

import argparse
import concurrent.futures as cf
import json
import os
import sys
import threading
import time

from openai import OpenAI

from experiments.codecritic_scoring import (build_messages, prediction_record,
                                            read_jsonl)


def load_env(path):
    out = {}
    with open(os.path.expanduser(path), encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env-file', required=True)
    ap.add_argument('--prefix', default='JUDGE')
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--method', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--max-tokens', type=int, default=256)
    args = ap.parse_args()

    env = load_env(args.env_file)
    client = OpenAI(api_key=env[args.prefix + '_API_KEY'],
                    base_url=env[args.prefix + '_BASE_URL'])
    model = env[args.prefix + '_MODEL']

    rows = read_jsonl(args.input)
    if args.limit:
        rows = rows[:args.limit]
    done = set()
    if os.path.exists(args.output):
        for line in open(args.output, encoding='utf-8'):
            try:
                done.add(json.loads(line)['instance_id'])
            except (ValueError, KeyError):
                pass
    todo = [r for r in rows if r['instance_id'] not in done]
    print('%s: %d rows, %d done, %d to go, model %s'
          % (os.path.basename(args.input), len(rows), len(done), len(todo), model),
          flush=True)

    lock = threading.Lock()

    def one(row):
        for attempt in range(6):
            try:
                resp = client.chat.completions.create(
                    model=model, messages=build_messages(row), temperature=0,
                    max_tokens=args.max_tokens,
                    extra_body={'enable_thinking': False})
                text = resp.choices[0].message.content or ''
                ptok = resp.usage.prompt_tokens if resp.usage else 0
                return prediction_record(row, method=args.method,
                                         raw_prediction=text,
                                         prompt_tokens=ptok,
                                         input_truncated=False)
            except Exception as exc:  # rate limits and transient errors
                wait = 2 ** attempt
                print('  retry %s in %ds: %s' % (row['instance_id'], wait,
                                                 str(exc)[:120]), flush=True)
                time.sleep(wait)
        # Never drop a row: family splits join predictions to inputs by
        # position, so a gap would shift every later row. An empty output
        # parses as invalid and counts as wrong, as for the local judges.
        return prediction_record(row, method=args.method, raw_prediction='',
                                 prompt_tokens=0, input_truncated=False)

    n = 0
    with open(args.output, 'a', encoding='utf-8') as out, \
            cf.ThreadPoolExecutor(args.workers) as pool:
        for rec in pool.map(one, todo):
            if rec is None:
                continue
            with lock:
                out.write(json.dumps(rec, ensure_ascii=False) + '\n')
                out.flush()
            n += 1
            if n % 50 == 0:
                print('  %d/%d' % (n, len(todo)), flush=True)
    print('wrote %d records' % n, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
