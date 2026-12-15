import sys, collections

def load(path="route_log.txt"):
    rows = []
    for line in open(path):
        p = line.split()
        if len(p) >= 3:
            rows.append((int(p[0]), int(p[1]), [int(x) for x in p[2].split(",")]))
    return rows

def sim(rows, cap, policy="lfu", warmup_pos=None, decay=0):
    cache = {}
    freq = collections.Counter()
    hits = miss = evictions = 0
    mhits = mmiss = 0  # measured (post-warmup)
    t = 0
    wpos = warmup_pos if warmup_pos is not None else -1
    for pos, l, es in rows:
        for e in es:
            k = (l, e)
            freq[k] += 1
            t += 1
            hit = k in cache
            if hit:
                hits += 1
                cache[k] = cache[k][0] + 1, t
            else:
                miss += 1
                admit = len(cache) < cap
                if not admit:
                    if policy == "lfu":
                        vk, (vv, _) = min(cache.items(), key=lambda kv: kv[1][0])
                        if freq[k] > vv:
                            del cache[vk]; evictions += 1; admit = True
                    else:  # lru
                        vk, _ = min(cache.items(), key=lambda kv: kv[1][1])
                        del cache[vk]; evictions += 1; admit = True
                if admit:
                    cache[k] = (freq[k], t)
                # else: not admitted (lfu rejection) — counts as miss without churn
            if pos > wpos:
                if hit: mhits += 1
                else: mmiss += 1
            if decay and t % decay == 0:
                for kk in cache: cache[kk] = (cache[kk][0] * 0.7, cache[kk][1])
    npos = rows[-1][0] - rows[0][0] + 1
    return hits/(hits+miss), mhits/max(1,(mhits+mmiss)), evictions/npos

rows = load()
maxpos = rows[-1][0]
half = maxpos // 2
print(f"positions 0..{maxpos}; steady-state measured on pos {half+1}..{maxpos}")
print(f"{'cap':>5} {'policy':>9} {'hit-all':>8} {'hit-steady':>10} {'evict/token':>11}")
for cap in [134, 168, 180, 224]:
    for policy in ["lfu", "lru"]:
        a, s, ev = sim(rows, cap, policy, warmup_pos=half)
        print(f"{cap:>5} {policy:>9} {100*a:>7.0f}% {100*s:>9.0f}% {ev:>10.1f}")
    a, s, ev = sim(rows, cap, "lfu", warmup_pos=half, decay=448)
    print(f"{cap:>5} lfu-decay {100*a:>7.0f}% {100*s:>9.0f}% {ev:>10.1f}")
