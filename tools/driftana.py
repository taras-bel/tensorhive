#!/usr/bin/env python3
"""Drift-trajectory analysis (docs/LEARNED-CONTROLLER-RU.md).

Reads drift.jsonl and answers, per config/mode:
  - the full K(t) curve and dK(t) = K(t)-K(t-1) increments
  - shape evidence: saturation (late increments ~0), linear growth
    (constant positive increments), threshold jump (sudden onset),
    non-monotonic recovery
  - blanket-vs-known reproduction: teacher-forced mean KL vs the 2.65
    sliceeval measurement
  - hidden cosine vs KL coupling
Usage: python tools/driftana.py drift.jsonl
"""
import json, sys, collections

rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else 'drift.jsonl')]
series = collections.defaultdict(list)
for r in rows:
    series[(r['cfg'], r['mode'])].append(r)
for k in series:
    series[k].sort(key=lambda r: r['pos'])

def shape(kls):
    """crude shape evidence over the trajectory"""
    if len(kls) < 8:
        return 'too-short'
    n = len(kls)
    q1 = sum(kls[:n//4]) / (n//4)
    q4 = sum(kls[3*n//4:]) / (n - 3*n//4)
    inc = [kls[i+1] - kls[i] for i in range(len(kls)-1)]
    pos_inc = sum(1 for x in inc if x > 0) / len(inc)
    late_inc = inc[len(inc)//2:]
    late_mean = sum(late_inc) / len(late_inc) if late_inc else 0.0
    # max jump vs median level
    jumps = sorted(inc, reverse=True)
    notes = []
    if q4 > 2 * q1 and q1 > 1e-9:
        notes.append(f'growth x{q4/q1:.1f} q1->q4')
    if abs(late_mean) < 0.01 * max(q4, 1e-9):
        notes.append('late increments ~0 (saturation?)')
    elif late_mean > 0:
        notes.append(f'still growing late +{late_mean:.4f}/pos')
    if jumps[0] > 3 * (sum(abs(x) for x in inc)/len(inc)):
        notes.append(f'max jump {jumps[0]:.3f} (threshold event?)')
    notes.append(f'pos-increments {pos_inc*100:.0f}%')
    return '; '.join(notes)

print(f'{"config":9s} {"mode":4s} {"mean_kl":>8s} {"med":>7s} {"p90":>7s} {"max":>7s} {"agree":>6s} {"cos_end":>8s}  shape')
for (cfgname, mode), rs in sorted(series.items()):
    kls = [r['kl'] for r in rs]
    agr = sum(r['agree'] for r in rs) / len(rs)
    cos = [r['cos'] for r in rs]
    skl = sorted(kls)
    print(f'{cfgname:9s} {mode:4s} {sum(kls)/len(kls):8.4f} {skl[len(kls)//2]:7.4f} {skl[len(kls)*9//10]:7.4f} {max(kls):7.3f} {agr*100:5.0f}% {sum(cos)/len(cos):8.5f}  {shape(kls)}')

# reproduction checkpoint
if ('blanket', 'B') in series:
    kls = [r['kl'] for r in series[('blanket', 'B')]]
    print(f'\nreproduction check: blanket teacher-forced mean KL {sum(kls)/len(kls):.3f} vs sliceeval 2.65-2.82')

# trajectory detail for key configs
for key in sorted(series):
    rs = series[key]
    pts = ' '.join(f"{r['pos']}:{r['kl']:.2f}" for r in rs[::4])
    print(f'{key[0]}/{key[1]} every4: {pts}')
