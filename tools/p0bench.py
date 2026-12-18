#!/usr/bin/env python3
"""P0 controller bench (docs/LEARNED-CONTROLLER-RU.md, section P0).

Simple prediction policies for expert routing, scored online-honestly on
TENSORHIVE_ROUTE_LOG2 v2 traces: prediction is computed from past observations
only, then scored, and only then the history is updated with the target.

Usage:
  python tools/p0bench.py TEST.trace [TRAIN.trace] [--skipd N]

  TEST/TRAIN  v2 trace files; TRAIN seeds the frozen frequency and frozen
              markov tables (cross-trace generalization, .pop-style persistence)
  --skipd N   exclude the first N decode positions from scoring (warmup).
              P events are always scored: in production the tables are
              persistent, so a cold-start during prefill is not the regime
              we are measuring.

Metrics per policy per mode: rec = fraction of demanded experts covered by
the prediction set (m=2); k = len(demand) per event, so traces recorded with
TENSORHIVE_TOPK_DECODE=1 (k=1 on D events) measure top-1 demand coverage --
a lower-demand regime than production top-2. cov-all = all demanded experts
covered. Events with no prediction count as zero-hit (production truth).

Horizon analysis: markov-h predicts layer l right after layer l-h of the same
token is routed. h=1 is the tightest online horizon; h=2/4 give the prefetch
lead time the physics of a 109MB expert transfer demands (2-8ms).
"""
import sys, collections

def load(path):
    events, meta = [], {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith('#thtr2'):
            for kv in line.split()[1:]:
                k, v = kv.split('=')
                meta[k] = int(v)
            continue
        if line.startswith('#'):
            continue
        mode, pos, layer, ids = line.split()
        events.append((mode, int(pos), int(layer), tuple(int(x) for x in ids.split(','))))
    return meta, events

def topm(counter, m):
    return set(e for e, _ in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:m])

class Stat:
    def __init__(self):
        self.ev = self.hits = self.cover2 = self.unpred = 0
    def rec(self, pred, dem):
        k = len(set(dem))
        if not pred:
            # no prediction emitted: in production this means no warming,
            # i.e. zero coverage -- count it as a scored zero-hit event.
            self.unpred += 1
            pred = set()
        hits = len(set(dem) & pred)
        self.ev += 1
        self.hits += hits
        self.demanded += k
        self.coverall += 1 if hits == k else 0
    def __init__(self):
        self.ev = self.hits = self.coverall = self.unpred = self.demanded = 0
    def fmt(self):
        if not self.ev:
            return 'n/a                       '
        return f'rec={self.hits/self.demanded:.3f} cov-all={self.coverall/self.ev:.3f} unpred={self.unpred}'

def evaluate(events, skipd=0, seed_freq=None, seed_markov=None):
    # policies: name -> mode -> Stat
    S = collections.defaultdict(lambda: collections.defaultdict(Stat))
    freq_online = collections.defaultdict(collections.Counter)
    markov_on = {h: collections.defaultdict(collections.Counter) for h in (1, 2, 4)}
    oracle = collections.defaultdict(collections.Counter)
    for mode, pos, layer, dem in events:
        for e in set(dem):
            oracle[layer][e] += 1
    # frozen tables seeded from train trace (expert ints, plain)
    frozen_freq = {}
    if seed_freq:
        fc = collections.defaultdict(collections.Counter)
        for layer, e in seed_freq:
            fc[layer][e] += 1
        frozen_freq = {l: topm(c, 2) for l, c in fc.items()}
    frozen_mk = collections.defaultdict(collections.Counter)
    if seed_markov:
        for (sl, se), (tl, te) in seed_markov:
            frozen_mk[(sl, se)][te] += 1  # per target layer implicit: tl = sl+1 always
    # per-token routing memory, keyed (mode,pos) to avoid P/D collision
    seen = collections.defaultdict(dict)     # (mode,pos) -> layer -> demanded
    prevtok = {}                             # layer -> demanded of previous decode token
    lastmodepos = None
    for mode, pos, layer, dem in events:
        key = (mode, pos)
        if lastmodepos != key and mode == 'D':
            # entering a new decode token: shift routing memory for repeat policy
            prevtok = dict(seen.get((mode, pos - 1), {})) if (mode, pos - 1) in seen else prevtok
        lastmodepos = key
        scored = not (mode == 'D' and pos < skipd)
        demset = set(dem)
        if scored:
            def rec(name, pred):
                S[name][mode].rec(pred, demset)
            # frequency online
            rec('freq-online', topm(freq_online[layer], 2))
            if seed_freq is not None:
                rec('freq-frozen', frozen_freq.get(layer, set()))
            # repeat previous decode token, same layer
            rec('repeat', set(prevtok.get(layer, ())))
            # oracle frequency ceiling (uses the future -- unreachable)
            rec('oracle-freq', topm(oracle[layer], 2))
            # markov horizons: predict layer l right after layer l-h of THIS token
            for h in (1, 2, 4):
                src = seen[key].get(layer - h) if layer >= h else None
                pred = None
                if src:
                    agg = collections.Counter()
                    for se in set(src):
                        agg.update(markov_on[h].get((layer - h, se), {}))
                    pred = topm(agg, 2)
                rec(f'markov-{h}', pred)
            # frozen markov h=1 seeded cross-trace
            if seed_markov is not None:
                src = seen[key].get(layer - 1) if layer >= 1 else None
                pred = None
                if src:
                    agg = collections.Counter()
                    for se in set(src):
                        agg.update(frozen_mk.get((layer - 1, se), {}))
                    pred = topm(agg, 2)
                rec('mk1-frozen', pred)
        # ---- update state AFTER scoring
        for e in set(dem):
            freq_online[layer][e] += 1
        for h in (1, 2, 4):
            sl = layer - h
            if sl >= 0:
                src = seen[key].get(sl)
                if src:
                    for se in set(src):
                        for e in set(dem):
                            markov_on[h][(sl, se)][e] += 1
        seen[key][layer] = dem
    return S

def seed_from(events):
    freq, mk = [], []
    seen = collections.defaultdict(dict)
    for mode, pos, layer, dem in events:
        key = (mode, pos)
        for e in set(dem):
            freq.append((layer, e))
        if layer >= 1:
            src = seen[key].get(layer - 1)
            if src:
                for se in set(src):
                    for e in set(dem):
                        mk.append(((layer - 1, se), (layer, e)))
        seen[key][layer] = dem
    return freq, mk

def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    skipd = 20
    if '--skipd' in sys.argv:
        skipd = int(sys.argv[sys.argv.index('--skipd') + 1])
    meta, events = load(args[0])
    seed_freq = seed_mk = None
    if len(args) > 1:
        _, tev = load(args[1])
        seed_freq, seed_mk = seed_from(tev)
    S = evaluate(events, skipd, seed_freq, seed_mk)
    print(f'test={args[0].split("/")[-1]} events={len(events)} skipd={skipd} seed={"yes" if seed_freq else "no"}')
    order = ['freq-frozen', 'freq-online', 'repeat', 'mk1-frozen', 'markov-1', 'markov-2', 'markov-4', 'oracle-freq']
    for name in order:
        if name not in S:
            continue
        print(f'  {name:12s}', end='')
        for mode in ('P', 'D'):
            print(f'  {mode}:{S[name][mode].fmt()}', end='')
        print()

if __name__ == '__main__':
    main()
