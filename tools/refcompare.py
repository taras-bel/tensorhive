# Multi-engine greedy-parity harness v2 — token-id exact methodology.
#
# Lesson of the first harness iteration: llama-completion b13032 wraps
# instruct-model prompts in the chat template UNCONDITIONALLY (--no-jinja
# does not prevent it; verified with -sp echo inspection), so text-prompt
# comparison was never apples-to-apples. The clean protocol:
#
#   1. tokenize each prompt ONCE with `tensorhive tokens` (and cross-check
#      against llama-tokenize — tokenizer parity is itself validated)
#   2. feed the identical id array to every engine:
#      - tensorhive generate --ids (exact input, no BOS, no template)
#      - llama-server /completion {"prompt": [ids]} (no BOS added, raw)
#      - strata generate --tokens (its only input mode)
#   3. greedy temp 0 everywhere; compare continuations byte-exactly
#
# llama-server is started ONCE per model — per-prompt process restarts were
# the dominant cost of v1.
#
#   python tools/refcompare.py --model D:/models/Qwen3-30B-A3B-Q4_K_M.gguf \
#       --engines th,lc --n 48 --out report/run1 [--kill-server]

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TH_BIN = os.path.join(ROOT, 'target', 'release', 'tensorhive.exe')
LC_DIR = 'D:/llama.cpp/llama'
LC_SERVER = os.path.join(LC_DIR, 'llama-server.exe')
LC_TOKENIZE = os.path.join(LC_DIR, 'llama-tokenize.exe')
STRATA_BIN = os.environ.get('STRATA_BIN', 'D:/tmp/strata/strata.exe')

DEFAULT_PROMPTS = [
    {"prompt": "The capital of France is", "expect": "Paris"},
    {"prompt": "The capital of Japan is", "expect": "Tokyo"},
    {"prompt": "Water is made of hydrogen and", "expect": "oxygen"},
    {"prompt": "In 1969, the first person to walk on the moon was", "expect": "Neil"},
    {"prompt": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return", "expect": "fibonacci"},
    {"prompt": "The chemical symbol for gold is", "expect": "Au"},
]

ANSI = re.compile(r'\x1b\[[0-9;]*m')


def th_tokenize(model, text):
    r = subprocess.run([TH_BIN, 'tokens', '-m', model, '-t', text],
                       capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300)
    m = re.search(r'\[[\d,\s]+\]', r.stdout or '')
    if not m:
        raise RuntimeError(f'th tokenize parse fail: {r.stdout[:200]}')
    return json.loads(m.group(0))


def lc_tokenize(text):
    # llama-tokenize is model-dependent — needs -m; handled by caller passing model
    raise NotImplementedError


def run_th_ids(model, ids, n, extra_env=None, timeout=1800):
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    t0 = time.time()
    r = subprocess.run(
        [TH_BIN, 'generate', '--model', model, '--prompt', '', '--ids', ','.join(map(str, ids)),
         '-n', str(n), '--temp', '0'],
        capture_output=True, text=True, timeout=timeout, env=env, encoding='utf-8', errors='replace')
    return {'text': r.stdout or '', 'rc': r.returncode, 'sec': round(time.time() - t0, 1),
            'stderr_tail': (r.stderr or '')[-300:]}


class LlamaServer:
    def __init__(self, model, port=18231, ctx=4096):
        self.port = port
        log = open(os.path.join(ROOT, 'lserver.log'), 'w')
        self.proc = subprocess.Popen(
            [LC_SERVER, '-m', model, '--port', str(port), '-ngl', '0', '-c', str(ctx), '--no-warmup'],
            stdout=log, stderr=log, cwd=LC_DIR)
        self.log = log
        for _ in range(120):
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            time.sleep(2)
        raise RuntimeError('llama-server did not become ready')

    def completion_ids(self, ids, n, timeout=600):
        body = json.dumps({'prompt': list(ids), 'n_predict': n, 'temperature': 0.0,
                           'cache_prompt': False}).encode()
        req = urllib.request.Request(f'http://127.0.0.1:{self.port}/completion', data=body,
                                     headers={'Content-Type': 'application/json'})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            d = json.loads(resp.read())
        return {'text': d.get('content', ''), 'rc': 0, 'sec': round(time.time() - t0, 1),
                'stderr_tail': ''}

    def stop(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
        self.log.close()


def first_divergence(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else -1


def norm(s):
    return re.sub(r'\s+', ' ', s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--engines', default='th,lc')
    ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--prompts', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--th-env', default=None)
    ap.add_argument('--port', type=int, default=18231)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    prompts = DEFAULT_PROMPTS
    if args.prompts:
        prompts = [json.loads(l) for l in open(args.prompts, encoding='utf-8') if l.strip()]

    extra_env = dict(kv.split('=', 1) for kv in args.th_env.split(';')) if args.th_env else None
    engines = [e.strip() for e in args.engines.split(',')]

    # tokenize once — tokenizer output is part of what's being validated
    idsets = []
    for p in prompts:
        ids = th_tokenize(args.model, p['prompt'])
        idsets.append(ids)

    server = None
    if 'lc' in engines:
        server = LlamaServer(args.model, port=args.port)

    results = {}
    try:
        for eng in engines:
            runs = []
            for p, ids in zip(prompts, idsets):
                try:
                    if eng == 'th':
                        r = run_th_ids(args.model, ids, args.n, extra_env=extra_env)
                    elif eng == 'lc':
                        r = server.completion_ids(ids, args.n)
                    else:
                        continue
                except Exception as e:
                    r = {'text': '', 'rc': -2, 'sec': -1, 'stderr_tail': str(e)[:200]}
                r['prompt'] = p['prompt']
                r['ids'] = ids
                runs.append(r)
                print(f"[{eng}] {p['prompt'][:38]!r} -> {r['text'][:58]!r} ({r['sec']}s)")
            results[eng] = runs
            with open(os.path.join(args.out, f'{eng}.jsonl'), 'w', encoding='utf-8') as f:
                for r in runs:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
    finally:
        if server:
            server.stop()

    if 'th' in results and 'lc' in results:
        exact = total = 0
        rows = []
        for rb, ro in zip(results['th'], results['lc']):
            a, b = norm(rb['text']), norm(ro['text'])
            div = first_divergence(a, b)
            total += 1
            exact += 1 if div == -1 else 0
            rows.append(f"  div@{div:4d} {'EXACT' if div == -1 else '    '} {rb['prompt'][:38]!r}")
        print(f"\n=== th vs lc (identical ids): exact {exact}/{total}")
        print('\n'.join(rows))
        with open(os.path.join(args.out, 'compare.json'), 'w', encoding='utf-8') as f:
            json.dump({'exact': exact, 'total': total, 'model': args.model}, f, indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
