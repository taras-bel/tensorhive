# Full-functionality determinism sweep: performance features must NEVER
# change greedy output. Any byte difference between configs is a correctness
# bug in the tiering/cache/prefetch paths — there is no legitimate mechanism
# for cache sizing or prefetch policy to alter results.
#
# Semantics-changing knobs are EXCLUDED by design: TENSORHIVE_TOPK_DECODE
# (top-1 vs top-2 routing), kv_int8 (precision), slicing envs (ablation
# measurement harness). Those are separate validation axes, not invariants.
#
#   python tools/invariant.py --model D:/models/dolphin-mixtral-8x22b-q2k-local/dolphin-2.9.2-mixtral-8x22b-Q2_K.gguf \
#       --n 16 --out report/inv1

import argparse
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TH_BIN = os.path.join(ROOT, 'target', 'release', 'tensorhive.exe')

DEFAULT_PROMPTS = [
    "The capital of France is",
    "Water is made of hydrogen and",
    "In 1969, the first person to walk on the moon was",
]

# performance-only configuration matrix: each entry is env additions
CONFIGS = [
    ('baseline', {}),
    ('gpu-cache-small', {'TENSORHIVE_EXPERT_GPU_MB': '512'}),
    ('gpu-cache-large', {'TENSORHIVE_EXPERT_GPU_MB': '12288'}),
    ('ram-cache-small', {'TENSORHIVE_EXPERT_RAM_MB': '1024'}),
    ('prefetch-off', {'TENSORHIVE_PREFETCH': '0'}),
]


def th_tokenize(model, text):
    r = subprocess.run([TH_BIN, 'tokens', '-m', model, '-t', text],
                       capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300)
    m = re.search(r'\[[\d,\s]+\]', r.stdout or '')
    return json.loads(m.group(0))


def run(model, ids, n, env_add, timeout=3600):
    env = dict(os.environ)
    env.update(env_add)
    t0 = time.time()
    r = subprocess.run(
        [TH_BIN, 'generate', '--model', model, '--prompt', '', '--ids', ','.join(map(str, ids)),
         '-n', str(n), '--temp', '0'],
        capture_output=True, text=True, timeout=timeout, env=env, encoding='utf-8', errors='replace')
    return {'text': r.stdout or '', 'rc': r.returncode, 'sec': round(time.time() - t0, 1),
            'stderr_tail': (r.stderr or '')[-200:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--n', type=int, default=16)
    ap.add_argument('--out', required=True)
    ap.add_argument('--prompts', default=None)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    prompts = DEFAULT_PROMPTS
    if args.prompts:
        prompts = [json.loads(l)['prompt'] for l in open(args.prompts, encoding='utf-8') if l.strip()]

    idsets = [th_tokenize(args.model, p) for p in prompts]
    report = {}
    for cname, env_add in CONFIGS:
        runs = []
        for p, ids in zip(prompts, idsets):
            try:
                r = run(args.model, ids, args.n, env_add)
            except subprocess.TimeoutExpired:
                r = {'text': '', 'rc': -2, 'sec': -1, 'stderr_tail': 'timeout'}
            r['prompt'] = p[:40]
            runs.append(r)
            print(f"[{cname}] {p[:30]!r} -> {r['text'][:50]!r} ({r['sec']}s rc={r['rc']})", flush=True)
        report[cname] = runs

    # invariance check: every config must byte-match baseline per prompt
    base = report['baseline']
    total = pass_n = 0
    fails = []
    for cname in report:
        if cname == 'baseline':
            continue
        for i, (rb, rc) in enumerate(zip(base, report[cname])):
            total += 1
            if rb['text'] == rc['text'] and rb['rc'] == 0:
                pass_n += 1
            else:
                fails.append({'config': cname, 'prompt': rb['prompt'],
                              'baseline': rb['text'][:80], 'got': rc['text'][:80]})
    print(f"\n=== INVARIANT: {pass_n}/{total} byte-identical to baseline")
    for f in fails:
        print(f"  FAIL [{f['config']}] {f['prompt']!r}\n    base: {f['baseline']!r}\n    got:  {f['got']!r}")
    with open(os.path.join(args.out, 'invariant.json'), 'w', encoding='utf-8') as fh:
        json.dump({'pass': pass_n, 'total': total, 'fails': fails,
                   'configs': {k: [{kk: r[kk] for kk in ('prompt', 'text', 'sec', 'rc')} for r in v]
                               for k, v in report.items()}}, fh, ensure_ascii=False, indent=1)
    return 0 if pass_n == total else 1


if __name__ == '__main__':
    sys.exit(main())
