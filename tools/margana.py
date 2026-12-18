#!/usr/bin/env python3
"""Analysis of margprobe.jsonl:
(a) flip probability vs teacher margin — existence and width of the
    moderate-margin band where substitution decides outcomes;
(b) decay profile I(d) of an isolated single-position substitution —
    causal pollution reach in time."""
import json, sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else 'margprobe.jsonl'
blanket, probes = [], defaultdict(list)
for line in open(path):
    r = json.loads(line)
    if r.get('type') == 'blanket':
        blanket.append(r)
    elif r.get('type') == 'probe':
        probes[r['s']].append(r)

def q2(v):
    return round(v, 2)

# ---------- (a) margin structure ----------
print('=' * 70)
print('(a) FLIP VS MARGIN — структура уязвимости (blanket, teacher-forced)')
print('=' * 70)
blanket.sort(key=lambda r: r['margin_t'])
ms = [r['margin_t'] for r in blanket]
if ms:
    print(f'margin_t распределение: min {min(ms):.2f}  p25 {ms[len(ms)//4]:.2f}  '
          f'med {ms[len(ms)//2]:.2f}  p75 {ms[3*len(ms)//4]:.2f}  max {max(ms):.2f}')

buckets = [(0.0, 2.0), (2.0, 5.0), (5.0, 9.0), (9.0, 14.0), (14.0, 1e9)]
print(f'\n{"margin_t bucket":>18} | {"n":>4} | {"flip-rate":>9} | {"mean |dmargin|":>13} | {"mean KL":>8}')
for lo, hi in buckets:
    rows = [r for r in blanket if lo <= r['margin_t'] < hi]
    if not rows:
        continue
    flips = sum(1 - r['agree'] for r in rows)
    dm = sum(abs(r['dmargin']) for r in rows) / len(rows)
    kl = sum(r['kl'] for r in rows) / len(rows)
    print(f'{lo:>8.1f}-{hi if hi < 1e8 else 999:>6.1f} | {len(rows):>4} | {flips/len(rows):>9.2f} | {dm:>13.3f} | {kl:>8.4f}')

print(f'\n--- квадрантный разбор (маржа x flip) ---')
for lo, hi, name in [(0.0, 5.0, 'малый margin (<5)'), (5.0, 14.0, 'средний margin (5-14)'), (14.0, 1e9, 'большой margin (>14)')]:
    rows = [r for r in blanket if lo <= r['margin_t'] < hi]
    if not rows:
        continue
    f = [r for r in rows if not r['agree']]
    nf = [r for r in rows if r['agree']]
    print(f'{name}: n={len(rows)}  flip={len(f)}  noflip={len(nf)}')
    for tag, grp in (('  flip', f), ('  noflip', nf)):
        if grp:
            dmm = sum(abs(r['dmargin']) for r in grp) / len(grp)
            klm = sum(r['kl'] for r in grp) / len(grp)
            print(f'{tag}: mean |dmargin| {dmm:.3f}  mean KL {klm:.4f}  '
                  f'margins {[q2(r["margin_t"]) for r in grp[:6]]}')

# ---------- (b) pollution decay ----------
print()
print('=' * 70)
print('(b) I(d) — затухание влияния ОДНОЙ подмены на позиции s')
print('=' * 70)
for s in sorted(probes):
    rows = sorted(probes[s], key=lambda r: r['d'])
    print(f'\nprobe s={s}: (d: dmargin/kl/cos)')
    print('  ' + '  '.join(f"{r['d']}:{r['dmargin']:+.2f}/{r['kl']:.3f}/{r['cos']:.2f}" for r in rows[:14]))

# pooled decay profile
byd = defaultdict(list)
for s, rows in probes.items():
    for r in rows:
        if r['d'] > 0:  # d=0 is the perturbation itself
            byd[r['d']].append(r)
print(f'\n--- pooled decay (d>0, среднее по {len(probes)} пробам) ---')
print(f'{"d":>3} | {"mean |dmargin|":>14} | {"mean KL":>8} | {"mean 1-cos":>10} | {"n":>3}')
for d in sorted(byd):
    rows = byd[d]
    dm = sum(abs(r['dmargin']) for r in rows) / len(rows)
    kl = sum(r['kl'] for r in rows) / len(rows)
    oc = sum(1 - r['cos'] for r in rows) / len(rows)
    print(f'{d:>3} | {dm:>14.3f} | {kl:>8.4f} | {oc:>10.5f} | {len(rows):>3}')

# reference: blanket dmargin for comparison scale
if blanket:
    bdm = sum(abs(r['dmargin']) for r in blanket) / len(blanket)
    print(f'\nreference: mean |dmargin| в blanket-режиме (все позиции подменены) = {bdm:.3f}')
