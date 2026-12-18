#!/usr/bin/env python3
"""R1 label extraction (docs/LEARNED-CONTROLLER-RU.md, section R1).

Turns r0out.jsonl oracle measurements into controller training labels:
for each position, the cheapest action whose KL stays under the budget;
ties broken by smaller KL. The first controller variant has 9 classes:
8 single experts + the original pair (always admissible as the safe
fallback -- the abstention from simplification).

Cost model per action: single expert = 1 unit, pair = 2 units (expert
MAC at the layer; downstream routing is unaffected). The "original pair"
class costs 2 and always has KL ~ 0, so it is the label when no single
passes the budget.

Features exported per position (all causal, knowable BEFORE the routing
decision is final): the router probability vector itself, its top-1/top-2
margin, entropy, and the top-1 expert id. These are the inputs a cheap
controller may use; hidden-state features (z) are the later upgrade.

Usage: python tools/r1labels.py r0out.jsonl [--budget 0.002]
"""
import json, sys, math

budget = 0.002
if '--budget' in sys.argv:
    budget = float(sys.argv[sys.argv.index('--budget') + 1])
path = sys.argv[1]

rows = [json.loads(l) for l in open(path)]
out = []
label_dist = {}
for r in rows:
    p = r['p']
    order = r['order']
    singles = r['singles']
    # cheapest admissible: single with KL < budget, minimal KL first
    cands = [(kl, e) for e, kl in enumerate(singles) if kl < budget]
    if cands:
        cands.sort()
        label = cands[0][1]          # single-expert class 0..7
        label_kind = 'single'
        oracle_kl = cands[0][0]
        cost = 1
    else:
        label = 8                     # original pair fallback class
        label_kind = 'pair'
        oracle_kl = r['ctrl']
        cost = 2
    sp = sorted(p, reverse=True)
    margin = sp[0] - sp[1]
    entropy = -sum(x * math.log(x) for x in p if x > 0)
    top1 = order[0]
    greedy_kl = singles[top1]
    out.append({
        'pos': r['pos'], 'label': label, 'kind': label_kind, 'cost': cost,
        'oracle_kl': oracle_kl, 'greedy_kl': greedy_kl,
        'margin': margin, 'entropy': entropy, 'top1': top1, 'p': p,
    })
    label_dist[label] = label_dist.get(label, 0) + 1

n = len(out)
oracle_cost = sum(o['cost'] for o in out) / n
greedy_cost = 1.0   # greedy always picks top-1 single = cost 1, but...
# careful: greedy TOP-1 SINGLE always costs 1; the interesting comparison is
# greedy-single vs oracle. teacher baseline costs 2.
sw = sum(1 for o in out if o['kind'] == 'single') / n
print(f'positions {n} budget {budget}')
print(f'oracle: switchable-to-single {sw*100:.0f}%  mean cost {oracle_cost:.2f} (teacher 2.0 -> MAC saving {(2-oracle_cost)/2*100:.0f}% of layer expert work)')
print(f'label distribution: {dict(sorted(label_dist.items()))}  (8 = original pair fallback)')
gk = [o['greedy_kl'] for o in out]
ok = [o['oracle_kl'] for o in out if o['kind'] == 'single']
print(f"greedy top1-single KL mean {sum(gk)/n:.5f}  max {max(gk):.5f}   | oracle-single KL mean {sum(ok)/max(1,len(ok)):.5f}")
bad = sum(1 for k in gk if k >= budget)
print(f'greedy top-1 single VIOLATES budget at {bad}/{n} positions ({bad/n*100:.0f}%) -> the controller selection gap to close')
with open('r1labels.jsonl', 'w') as f:
    for o in out:
        f.write(json.dumps(o) + '\n')
print('labels in r1labels.jsonl')
