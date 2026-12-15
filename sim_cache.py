#!/usr/bin/env python3
"""Offline expert-cache simulator: reads route_log.txt (pos layer e1,e2 per line),
simulates cache hit rates for various budgets and policies."""
import sys, collections

def load(path="route_log.txt"):
    rows = []
    for line in open(path):
        p = line.split()
        if len(p) >= 3:
            rows.append((int(p[0]), int(p[1]), [int(x) for x in p[2].split(",")]))
    return rows

def stats(rows):
    freq = collections.Counter()
    layers = collections.defaultdict(collections.Counter)
    distinct_per_layer = collections.defaultdict(set)
    for pos, l, es in rows:
        for e in es:
            freq[(l, e)] += 1
            layers[l][e] += 1
            distinct_per_layer[l].add(e)
    total_events = sum(freq.values())
    distinct = len(freq)
    print(f"events {total_events} distinct (layer,expert) {distinct} of 448 ({100*distinct/448:.0f}%)")
    # mass concentration: sorted by frequency, cumulative coverage
    counts = sorted(freq.values(), reverse=True)
    cum = 0; cover = []
    for i, c in enumerate(counts):
        cum += c
        if (i+1) in (56, 112, 168, 224, 280, 336, 448) or i == len(counts)-1:
            cover.append((i+1, 100.0*cum/total_events))
    print("mass coverage: " + " ".join(f"{n}hot={c:.0f}%" for n, c in cover))
    # per-layer: how many of 8 experts ever used, top-3 mass share
    shares = []
    for l in sorted(layers):
        tot = sum(layers[l].values())
        top = sorted(layers[l].values(), reverse=True)
        shares.append((sum(top[:3])/tot, len(layers[l])))
    avg3 = sum(s for s, _ in shares)/len(shares)
    print(f"per-layer top-3-of-8 mass share avg {100*avg3:.0f}%  (min {100*min(s for s,_ in shares):.0f}% max {100*max(s for s,_ in shares):.0f}%)")

def sim_lru(rows, cap):
    cache = collections.OrderedDict()
    hits = miss = 0
    for pos, l, es in rows:
        for e in es:
            k = (l, e)
            if k in cache:
                hits += 1
                cache.move_to_end(k)
            else:
                miss += 1
                cache[k] = 1
                if len(cache) > cap:
                    cache.popitem(last=False)
    return hits/(hits+miss)

def sim_lfu(rows, cap, decay_every=0):
    cache = {}
    freq = collections.Counter()
    hits = miss = 0
    t = 0
    for pos, l, es in rows:
        for e in es:
            k = (l, e)
            freq[k] += 1
            t += 1
            if k in cache:
                hits += 1
                cache[k] += 1
            else:
                miss += 1
                if len(cache) < cap:
                    cache[k] = freq[k]
                else:
                    vk, vv = min(cache.items(), key=lambda kv: kv[1])
                    if freq[k] > vv:
                        del cache[vk]
                        cache[k] = freq[k]
            if decay_every and t % decay_every == 0:
                for kk in cache: cache[kk] *= 0.7
    return hits/(hits+miss)

if __name__ == "__main__":
    rows = load(sys.argv[1] if len(sys.argv) > 1 else "route_log.txt")
    print(f"loaded {len(rows)} layer-events, positions {rows[0][0]}..{rows[-1][0]}")
    stats(rows)
    print("\nsimulated hit rates (expert = ~100MB, Q2_K):")
    for cap, gb in [(90, 9), (134, 13.4), (168, 16.8), (180, 18), (224, 22.4)]:
        lru = sim_lru(rows, cap)
        lfu = sim_lfu(rows, cap)
        lfud = sim_lfu(rows, cap, decay_every=448)
        print(f"  cap {cap:4d} experts ({gb:5.1f} GB): LRU {100*lru:.0f}%  LFU {100*lfu:.0f}%  LFU-decay {100*lfud:.0f}%")
