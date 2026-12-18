#!/usr/bin/env python3
"""Analysis of the experiment series: doseresp.jsonl + comptest.jsonl.
Dose law: mean KL vs substitution density (deconly = 1/1, n2 = 1/2, n4 = 1/4,
ball = blanket incl. prompt). Compensation: plain vs comp mean KL."""
import json, sys, os
from collections import defaultdict

d = sys.argv[1] if len(sys.argv) > 1 else '.'

def load(name):
    rows = defaultdict(list)
    path = os.path.join(d, name)
    if not os.path.exists(path):
        return rows
    for line in open(path):
        r = json.loads(line)
        rows[r['cfg']].append(r)
    return rows

print('=== DOSE-RESPONSE (teacher-forced KL по плотности подмен в decode) ===')
dr = load('doseresp.jsonl')
order = ['ball', 'deconly', 'n2', 'n4']
label = {'ball': 'blanket incl prompt (1/1)', 'deconly': 'decode-only 1/1', 'n2': 'decode-only 1/2', 'n4': 'decode-only 1/4'}
res = {}
for cfg in order:
    rows = dr.get(cfg, [])
    if not rows:
        continue
    kl = sorted(r['kl'] for r in rows)
    mean = sum(kl) / len(kl)
    res[cfg] = mean
    agree = sum(r['agree'] for r in rows) / len(rows)
    print(f"{label[cfg]:>28}: n={len(rows)} mean KL {mean:.4f} med {kl[len(kl)//2]:.4f} max {kl[-1]:.3f} agree {agree:.2f}")
if 'deconly' in res and 'n2' in res and 'n4' in res:
    print(f"\nпроверка линейного закона: n2/deconly = {res['n2']/max(res['deconly'],1e-9):.2f} (ожидание 0.50), "
          f"n4/deconly = {res['n4']/max(res['deconly'],1e-9):.2f} (ожидание 0.25)")
if 'ball' in res and 'deconly' in res:
    print(f"вклад подмены в промпте: ball/deconly = {res['ball']/max(res['deconly'],1e-9):.2f} (во сколько раз дороже с промптом)")

print()
print('=== MEAN-ABLATION COMPENSATION ===')
ct = load('comptest.jsonl')
for cfg in ['plain', 'comp']:
    rows = ct.get(cfg, [])
    if not rows:
        continue
    kl = sorted(r['kl'] for r in rows)
    mean = sum(kl) / len(kl)
    agree = sum(r['agree'] for r in rows) / len(rows)
    print(f"{cfg:>6}: n={len(rows)} mean KL {mean:.4f} med {kl[len(kl)//2]:.4f} max {kl[-1]:.3f} agree {agree:.2f}")
if 'plain' in ct and 'comp' in ct and ct['plain'] and ct['comp']:
    pm = sum(r['kl'] for r in ct['plain']) / len(ct['plain'])
    cm = sum(r['kl'] for r in ct['comp']) / len(ct['comp'])
    print(f"\nкомпенсация снижает средний KL в {pm/max(cm,1e-9):.2f}x")
    # per-position pairing
    pp = {r['pos']: r['kl'] for r in ct['plain']}
    cc = {r['pos']: r['kl'] for r in ct['comp']}
    ratios = [pp[p] / max(cc[p], 1e-9) for p in pp if p in cc and cc[p] > 1e-4]
    if ratios:
        ratios.sort()
        print(f"per-position ratio med {ratios[len(ratios)//2]:.2f} (n={len(ratios)})")

print()
print('=== ONPOLICY (эксперимент c) ===')
path = os.path.join(d, 'onpolicy.jsonl')
if os.path.exists(path):
    rows = [json.loads(l) for l in open(path)]
    pos = [r for r in rows if r.get('type') == 'pos']
    summ = [r for r in rows if r.get('type') == 'summary']
    if pos:
        pos = [r for r in pos if r.get('nll_s') is not None and r.get('kl_onpol') is not None]
    if pos:
        # split before/after divergence
        divr = summ[0]['first_divergence_row'] if summ else -1
        kl = [r['kl_onpol'] for r in pos]
        print(f"on-policy KL: mean {sum(kl)/len(kl):.4f} med {sorted(kl)[len(kl)//2]:.4f} max {max(kl):.3f}")
        print(f"NLL means: student {sum(r['nll_s'] for r in pos)/len(pos):.3f} | teacher-greedy {sum(r['nll_t'] for r in pos)/len(pos):.3f} | samples {sum(r['nll_s1'] for r in pos)/len(pos):.3f}/{sum(r['nll_s2'] for r in pos)/len(pos):.3f}")
        # how many student positions have NLL inside the sample band?
        inside = sum(1 for r in pos if min(r['nll_s1'], r['nll_s2']) - 1.0 <= r['nll_s'] <= max(r['nll_s1'], r['nll_s2']) + 1.0)
        print(f"student NLL внутри sample-полосы ±1: {inside}/{len(pos)}")
        print(f"первая дивергенция на строке {divr}")
        if divr and divr > 0:
            pre = [r['kl_onpol'] for r in pos if r['pos'] < 44 + divr]
            post = [r['kl_onpol'] for r in pos if r['pos'] >= 44 + divr]
            if pre and post:
                print(f"on-policy KL до дивергенции {sum(pre)/len(pre):.4f} после {sum(post)/len(post):.4f}")
